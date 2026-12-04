// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
// ============================================================================
// q4_moe_lnord.cu — H512 LNORD Trellis MoE Kernels (K=4 / K=6 / K=8)
//   - Token-shared input H512 rotation (1x per token, shared across 8 experts!)
//   - Exact YASAKANI LNORD trellis bit-decode + INT8 TC mma.m16n8k32
//   - Direct eid indirection for M=1, expert-grouped TC reuse for M=8 & Prefill
// ============================================================================
#include "q4_moe_lnord.cuh"
#include "q4_quant_dev.cuh"
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace yskn_q4 {

cudaError_t Q4MoeLnordWorkspace::allocate(int max_tokens, int H, int I) {
  free_all();
  max_T = max_tokens;
  const size_t max_pairs = static_cast<size_t>(max_tokens) * kTopK;
  const size_t max_slots = static_cast<size_t>(max_tokens) * (kTopK + 1);  // +1 slot for fused Shared Expert!
  auto alloc = [](auto** p, size_t bytes) -> cudaError_t {
    return cudaMalloc(reinterpret_cast<void**>(p), std::max<size_t>(bytes, 256));
  };
  cudaError_t e = cudaSuccess;
  if ((e = alloc(&d_gcount,    sizeof(int32_t))) != cudaSuccess) goto fail;
  if ((e = alloc(&d_gexp,      kE * sizeof(int32_t))) != cudaSuccess) goto fail;
  if ((e = alloc(&d_goff,      (kE + 1) * sizeof(int32_t))) != cudaSuccess) goto fail;
  if ((e = alloc(&d_gpairs,    max_pairs * sizeof(int32_t))) != cudaSuccess) goto fail;
  if ((e = alloc(&d_cnt,       kE * sizeof(int32_t))) != cudaSuccess) goto fail;
  if ((e = alloc(&d_wpos,      kE * sizeof(int32_t))) != cudaSuccess) goto fail;
  if ((e = alloc(&d_qx_in,     static_cast<size_t>(max_tokens) * H * sizeof(int8_t))) != cudaSuccess) goto fail;
  if ((e = alloc(&d_alpha_in,  static_cast<size_t>(max_tokens) * (H / 512) * sizeof(float))) != cudaSuccess) goto fail;
  if ((e = alloc(&d_gu_rot,    max_slots * (2 * I) * sizeof(float))) != cudaSuccess) goto fail;
  if ((e = alloc(&d_qx_act,    max_slots * I * sizeof(int8_t))) != cudaSuccess) goto fail;
  if ((e = alloc(&d_alpha_act, max_slots * (I / 512) * sizeof(float))) != cudaSuccess) goto fail;
  if ((e = alloc(&d_pair_out,  max_slots * H * sizeof(float))) != cudaSuccess) goto fail;
  return cudaSuccess;
fail:
  free_all();
  return e;
}

void Q4MoeLnordWorkspace::free_all() {
  auto freep = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
  freep(d_gcount); freep(d_gexp); freep(d_goff); freep(d_gpairs);
  freep(d_cnt); freep(d_wpos);
  freep(d_qx_in); freep(d_alpha_in); freep(d_gu_rot);
  freep(d_qx_act); freep(d_alpha_act); freep(d_pair_out);
  max_T = 0;
}

namespace {

constexpr float LNO_K512 = 0.044194173824159216f;  // 1 / sqrt(512)

__device__ __forceinline__ uint4 lno_ldcs_u4(const uint4* p) {
  return q4_ldl2pf_u4(p);
}

__device__ __forceinline__ float lno_round_f16(float f) {
  return __half2float(__float2half_rn(f));
}

// Register-only in-warp 512-point Sylvester Walsh-Hadamard Transform (16 elems/lane, 0 SMEM, 0 sync!)
__device__ __forceinline__ void lno_wfwht512(float (&x)[16]) {
  const int lane = threadIdx.x & 31;
  #pragma unroll
  for (int h = 1; h < 32; h <<= 1) {
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      const float q = __shfl_xor_sync(0xffffffffu, x[i], h);
      x[i] = (lane & h) ? __fsub_rn(q, x[i]) : __fadd_rn(x[i], q);
    }
  }
  #pragma unroll
  for (int k = 1; k < 16; k <<= 1) {
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      if (!(i & k)) {
        const float a = x[i], b = x[i | k];
        x[i]     = __fadd_rn(a, b);
        x[i | k] = __fsub_rn(a, b);
      }
    }
  }
}

// Quantize in-warp rotated 512-vec to INT8 [-127, 127] + FP32 scale `alpha` (matching a8_prologue.cuh!)
__device__ __forceinline__ void lno_wa8_tail(float (&x)[16], int8_t* qx, float* alpha) {
  lno_wfwht512(x);
  const int lane = threadIdx.x & 31;
  unsigned mx = 0u;
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    x[i] = lno_round_f16(__fmul_rn(x[i], LNO_K512));
    mx = max(mx, __float_as_uint(fabsf(x[i])));
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  }
  const float al = __fdiv_rn(__uint_as_float(mx), 127.0f);
  if (lane == 0) *alpha = al;
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    const float r = (al > 0.0f) ? __fdiv_rn(x[i], al) : 0.0f;
    int q = __float2int_rn(r);
    q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
    qx[lane + 32 * i] = static_cast<int8_t>(q);
  }
}

// Exact bit-field extraction & INT8 TC mma.m16n8k32 matching `rel_061/repo/src/lnord.cu`!
template <int K>
__device__ __forceinline__ unsigned lno_field(const unsigned* w, int i) {
  constexpr int FB = 4 * K;
  const int bit = FB * i, wi = bit >> 5, sh = bit & 31;
  unsigned v = w[wi] >> sh;
  if (sh + FB > 32) v |= w[wi + 1] << (32 - sh);
  if constexpr (FB >= 32) return v;
  else return v & ((1u << FB) - 1u);
}

__device__ __forceinline__ void lno_mma_s8(int* d, const unsigned* a, uint2 b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y));
#else
  (void)d; (void)a; (void)b;
#endif
}

// ============================================================================
// Packer: row-major trellis code stream [E, N, Kc/256, 4*K] -> LNORD `lno`
// Exact same mapping as `repack.cu` + `lnord.cu::lnord_build_kernel`!
// ============================================================================
template <int K>
__global__ void k_q4_lnord_pack_row(
    const uint32_t* __restrict__ row_words, int E, int N, int Kc, uint4* __restrict__ out) {
  constexpr int NU = K / 2;
  const int G  = Kc / 512;
  const int KS = Kc / 256;
  const int ntiles = N / 16;
  const long long per_e = static_cast<long long>(ntiles) * G * 2 * 32;
  const long long id    = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (id >= static_cast<long long>(E) * per_e) return;

  const int e = static_cast<int>(id / per_e);
  long long rem = id % per_e;
  const int lane = static_cast<int>(rem & 31); rem >>= 5;
  const int blk  = static_cast<int>(rem & 1);  rem >>= 1;
  const int g    = static_cast<int>(rem % G);
  const int tile16 = static_cast<int>(rem / G);
  const int gi  = lane >> 2;
  const int tig = lane & 3;
  const int ks  = 2 * g + blk;
  const int wps = 4 * K;

  const uint32_t* ew = row_words + static_cast<size_t>(e) * N * KS * wps;
  unsigned w[2 * K];
  #pragma unroll
  for (int rr = 0; rr < 2; ++rr) {
    const int row = tile16 * 16 + gi + 8 * rr;
    const uint32_t* seqp = ew + (static_cast<size_t>(row) * KS + ks) * wps;
    #pragma unroll
    for (int k = 0; k < K; ++k) {
      w[rr * K + k] = seqp[K * tig + k];
    }
  }
  const size_t e_lno_stride = static_cast<size_t>(ntiles) * G * 2 * NU * 32;
  uint4* o = out + static_cast<size_t>(e) * e_lno_stride
                 + ((static_cast<size_t>(tile16) * G + g) * 2 + blk) * NU * 32 + lane;
  #pragma unroll
  for (int u = 0; u < NU; ++u) {
    o[32 * u] = make_uint4(w[4 * u], w[4 * u + 1], w[4 * u + 2], w[4 * u + 3]);
  }
}

// ============================================================================
// Stage 0: Token-Shared Input H512 Rotation + INT8 Group-512 Quantization
//   Executed STRICTLY ONCE per token, shared across all 8 active experts!
//   Grid: (T), Block: 128 (4 warps = 4 blocks of 512 for H=2048!)
//   NOTE: Mutable `x` MUST use q4_ldca_f32 (never __ldg!) for Blackwell PDL safety!
// ============================================================================
template <bool UsePDL>
__global__ void __launch_bounds__(128)
k_q4_lnord_rot_in_a8(
    const float* x,                       // [T, 2048] (mutable!)
    const int8_t* __restrict__ sg_in,     // [2048] (+1/-1)
    int8_t* __restrict__ qx,              // [T, 2048]
    float* __restrict__ alpha) {          // [T, 4]
  const int t    = static_cast<int>(blockIdx.x);
  const int g    = threadIdx.x >> 5;      // 0..3
  const int lane = threadIdx.x & 31;      // 0..31
  const float*  xp = x + static_cast<size_t>(t) * 2048 + g * 512;
  const int8_t* sp = sg_in + g * 512;

  float sv[16];
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    sv[i] = static_cast<float>(__ldg(sp + lane + 32 * i));
  }
  if constexpr (UsePDL) q4_pdl_wait();

  float v[16];
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int c = lane + 32 * i;
    v[i] = __fmul_rn(q4_ldca_f32(xp + c), sv[i]);
  }
  lno_wa8_tail(v, qx + static_cast<size_t>(t) * 2048 + g * 512,
                  alpha + static_cast<size_t>(t) * 4 + g);
  if constexpr (UsePDL) q4_pdl_trigger();
}

// ============================================================================
// Expert Groupers (identical lightweight CUDA-Graph-safe design)
// ============================================================================
__global__ void __launch_bounds__(256)
k_lno_group_small(
    const uint32_t* __restrict__ eid, int n_pairs,
    int32_t* __restrict__ gcount, int32_t* __restrict__ gexp,
    int32_t* __restrict__ goff, int32_t* __restrict__ gpairs) {
  __shared__ uint16_t s_eid[512];
  __shared__ int32_t  s_poff[8], s_eoff[8];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  for (int i = tid; i < n_pairs; i += 256) s_eid[i] = static_cast<uint16_t>(eid[i]);
  __syncthreads();
  int32_t cnt = 0;
  for (int i = 0; i < n_pairs; ++i) cnt += (s_eid[i] == static_cast<uint16_t>(tid)) ? 1 : 0;
  const int32_t act = (cnt > 0) ? 1 : 0;
  int32_t pin = cnt, ein = act;
  #pragma unroll
  for (int off = 1; off <= 16; off <<= 1) {
    const int32_t up = __shfl_up_sync(0xffffffffu, pin, off);
    const int32_t ue = __shfl_up_sync(0xffffffffu, ein, off);
    if (lane >= off) { pin += up; ein += ue; }
  }
  if (lane == 31) { s_poff[warp] = pin; s_eoff[warp] = ein; }
  __syncthreads();
  int32_t pbase = 0, ebase = 0;
  #pragma unroll
  for (int w = 0; w < 8; ++w) if (w < warp) { pbase += s_poff[w]; ebase += s_eoff[w]; }
  const int32_t p0 = pbase + (pin - cnt), e0 = ebase + (ein - act);
  if (act) {
    gexp[e0] = tid; goff[e0] = p0;
    int32_t wp = p0;
    for (int i = 0; i < n_pairs; ++i) if (s_eid[i] == static_cast<uint16_t>(tid)) gpairs[wp++] = i;
  }
  if (tid == 255) { const int32_t u = ebase + ein; goff[u] = pbase + pin; *gcount = u; }
}

__global__ void __launch_bounds__(256)
k_lno_group_hist(const uint32_t* __restrict__ eid, int n_pairs, int32_t* __restrict__ d_cnt) {
  __shared__ int32_t s_cnt[256];
  const int tid = threadIdx.x;
  s_cnt[tid] = 0; __syncthreads();
  const int i = static_cast<int>(blockIdx.x) * 256 + tid;
  if (i < n_pairs) atomicAdd(&s_cnt[eid[i] & 255u], 1);
  __syncthreads();
  if (s_cnt[tid] > 0) atomicAdd(&d_cnt[tid], s_cnt[tid]);
}

__global__ void __launch_bounds__(256)
k_lno_group_scan(const int32_t* __restrict__ d_cnt, int32_t* __restrict__ gcount,
                 int32_t* __restrict__ gexp, int32_t* __restrict__ goff, int32_t* __restrict__ d_wpos) {
  __shared__ int32_t s_poff[8], s_eoff[8];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int32_t cnt = d_cnt[tid], act = (cnt > 0) ? 1 : 0;
  int32_t pin = cnt, ein = act;
  #pragma unroll
  for (int off = 1; off <= 16; off <<= 1) {
    const int32_t up = __shfl_up_sync(0xffffffffu, pin, off);
    const int32_t ue = __shfl_up_sync(0xffffffffu, ein, off);
    if (lane >= off) { pin += up; ein += ue; }
  }
  if (lane == 31) { s_poff[warp] = pin; s_eoff[warp] = ein; }
  __syncthreads();
  int32_t pbase = 0, ebase = 0;
  #pragma unroll
  for (int w = 0; w < 8; ++w) if (w < warp) { pbase += s_poff[w]; ebase += s_eoff[w]; }
  const int32_t p0 = pbase + (pin - cnt), e0 = ebase + (ein - act);
  d_wpos[tid] = p0;
  if (act) { gexp[e0] = tid; goff[e0] = p0; }
  if (tid == 255) { const int32_t u = ebase + ein; goff[u] = pbase + pin; *gcount = u; }
}

__global__ void __launch_bounds__(256)
k_lno_group_scatter(const uint32_t* __restrict__ eid, int n_pairs,
                    int32_t* __restrict__ d_wpos, int32_t* __restrict__ gpairs) {
  const int i = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
  if (i < n_pairs) {
    const int pos = atomicAdd(&d_wpos[eid[i] & 255u], 1);
    gpairs[pos] = i;
  }
}

// ============================================================================
// Core LNORD Trellis Decode + INT8 TC `m16n8k32` Device Engine
//   Works for M=1 direct `eid` indirection (NB=1) AND grouped expert reuse (NB=1..4)!
// ============================================================================

// M == 1 Direct `eid` Indirection LNORD Kernel (zero grouping overhead, Blackwell PDL coherent!)
//   - W13 (N=1024): UW = 4 warps (128 thr = 64 rows/CTA) -> Grid = (16, 8) = 128 CTAs (1.00 wave!)
//   - W2  (N=2048): UW = 8 warps (256 thr = 128 rows/CTA) -> Grid = (16, 8) = 128 CTAs (1.00 wave, 4x less LUT copy!)
//   - Pre-loads static LUT into SMEM BEFORE q4_pdl_wait(), reads mutable eid/qx/alpha/ew via q4_ldca_*!
template <int K, int UW, bool IsW2, bool UsePDL>
__global__ void __launch_bounds__(UW * 32, UW >= 8 ? 4 : 8)
k_q4_moe_lnord_m1(
    const uint4* __restrict__ lno_all,
    const uint16_t* __restrict__ lut8_all, int lut_stride,
    const float* __restrict__ tau_all,
    const uint32_t* eid,                 // [8] (mutable!)
    const float* ew,                     // [8] (mutable, used when IsW2)
    const int8_t* qx,                    // W13: [1, 2048] (shared!); W2: [8, 512] (mutable!)
    const float* alpha,                  // W13: [1, 4] (shared!);    W2: [8, 1] (mutable!)
    float* __restrict__ out,             // W13: [8, 1024];           W2: [8, 2048]
    int N, int Kc) {
  constexpr int NU = K / 2;
  constexpr int T_C = 12 - K;
  constexpr int TS  = 3 * K - 12;
  constexpr unsigned PM = (1u << (2 * K)) - 1u;
  constexpr unsigned TM = (1u << T_C) - 1u;

  __shared__ __align__(16) uint16_t s_lut[4096];

  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gi   = lane >> 2;
  const int tig  = lane & 3;
  const int slot = static_cast<int>(blockIdx.y);
  const int tile = static_cast<int>(blockIdx.x) * UW + warp;
  const int ntiles = N >> 4;
  const int G      = Kc >> 9;
  const int nblk   = 2 * G;

  // Shared LUT (lut_stride == 0) is static -> load BEFORE PDL wait to overlap with upstream!
  if (lut_stride == 0) {
    for (int i = tid; i < 512; i += UW * 32) {
      reinterpret_cast<uint4*>(s_lut)[i] = __ldg(reinterpret_cast<const uint4*>(lut8_all) + i);
    }
    __syncthreads();
  }

  // For W2, eid/ew were already written 2+ kernels ago (by route_256), so prefetch W2 weights BEFORE PDL wait!
  // For W13, wait BEFORE reading eid/qx/alpha.
  uint32_t e = 0u;
  const size_t e_lno_stride = static_cast<size_t>(ntiles) * G * 2 * NU * 32;
  const uint4* sp = nullptr;
  uint4 nx[NU];

  if constexpr (IsW2) {
    e = UsePDL ? q4_ldcg_u32(eid + slot) : q4_ldca_u32(eid + slot);
    if (lut_stride != 0) {
      const uint16_t* lut_src = lut8_all + static_cast<size_t>(e) * lut_stride;
      for (int i = tid; i < 512; i += UW * 32) {
        reinterpret_cast<uint4*>(s_lut)[i] = __ldg(reinterpret_cast<const uint4*>(lut_src) + i);
      }
      __syncthreads();
    }
    sp = lno_all + static_cast<size_t>(e) * e_lno_stride
                 + static_cast<size_t>(tile) * G * 2 * NU * 32 + lane;
    if (tile < ntiles) {
      #pragma unroll
      for (int u = 0; u < NU; ++u) nx[u] = lno_ldcs_u4(sp + 32 * u);
    }
    if constexpr (UsePDL) q4_pdl_wait();
  } else {
    if constexpr (UsePDL) q4_pdl_wait();
    e = q4_ldca_u32(eid + slot);
    if (lut_stride != 0) {
      const uint16_t* lut_src = lut8_all + static_cast<size_t>(e) * lut_stride;
      for (int i = tid; i < 512; i += UW * 32) {
        reinterpret_cast<uint4*>(s_lut)[i] = __ldg(reinterpret_cast<const uint4*>(lut_src) + i);
      }
      __syncthreads();
    }
    sp = lno_all + static_cast<size_t>(e) * e_lno_stride
                 + static_cast<size_t>(tile) * G * 2 * NU * 32 + lane;
    if (tile < ntiles) {
      #pragma unroll
      for (int u = 0; u < NU; ++u) nx[u] = lno_ldcs_u4(sp + 32 * u);
    }
  }
  if (tile >= ntiles) return;

  const int8_t* qx_row = IsW2 ? (qx + static_cast<size_t>(slot) * Kc) : qx;
  const float*  al_row = IsW2 ? (alpha + static_cast<size_t>(slot) * G) : alpha;
  const int src = (lane & ~3) | ((tig + 3) & 3);

  float pacc0 = 0.0f, pacc2 = 0.0f;
  int d[4] = {0, 0, 0, 0};

  auto pair_a = [&](unsigned p, unsigned q) -> unsigned {
    const unsigned W = q | (p << T_C);
    return static_cast<unsigned>(s_lut[W & 0xFFFu]) |
           (static_cast<unsigned>(s_lut[(W >> K) & 0xFFFu]) << 16);
  };

  for (int bi = 0; bi < nblk; ++bi) {
    const int g   = bi >> 1;
    const int blk = bi & 1;
    unsigned w[4 * NU];
    #pragma unroll
    for (int u = 0; u < NU; ++u) {
      w[4 * u + 0] = nx[u].x; w[4 * u + 1] = nx[u].y;
      w[4 * u + 2] = nx[u].z; w[4 * u + 3] = nx[u].w;
    }
    if (bi + 1 < nblk) {
      const uint4* sp_nxt = sp + static_cast<size_t>(bi + 1) * (NU * 32);
      #pragma unroll
      for (int u = 0; u < NU; ++u) nx[u] = lno_ldcs_u4(sp_nxt + 32 * u);
    }

    const uint4* xp = (gi == 0) ? reinterpret_cast<const uint4*>(
        qx_row + static_cast<size_t>(g) * 512 + blk * 256 + 64 * tig) : nullptr;
    uint4 xb = make_uint4(0u, 0u, 0u, 0u);

    const unsigned carry_e = (w[K - 1] >> (32 - T_C)) | ((w[2 * K - 1] >> (32 - T_C)) << T_C);
    const unsigned nbv = __shfl_sync(0xffffffffu, carry_e, src);
    unsigned q0 = tig ? (nbv & TM) : 0u;
    unsigned q1 = tig ? (nbv >> T_C) : 0u;

    #pragma unroll
    for (int m = 0; m < 8; ++m) {
      const unsigned f0  = lno_field<K>(w, m);
      const unsigned f1  = lno_field<K>(w + K, m);
      const unsigned p10 = f0 & PM, p20 = f0 >> (2 * K);
      const unsigned p11 = f1 & PM, p21 = f1 >> (2 * K);
      unsigned A[4];
      A[0] = pair_a(p10, q0);
      A[2] = pair_a(p20, p10 >> TS);
      A[1] = pair_a(p11, q1);
      A[3] = pair_a(p21, p11 >> TS);
      q0 = p20 >> TS;
      q1 = p21 >> TS;

      if ((m & 1) == 0) xb = xp ? q4_ldca_u4(xp + (m >> 1)) : make_uint4(0u, 0u, 0u, 0u);
      lno_mma_s8(d, A, (m & 1) ? make_uint2(xb.z, xb.w) : make_uint2(xb.x, xb.y));
    }

    if (blk == 1) {
      if (tig == 0) {
        const float a0 = q4_ldca_f32(al_row + g);
        pacc0 = __fadd_rn(pacc0, __fmul_rn(a0, static_cast<float>(d[0])));
        pacc2 = __fadd_rn(pacc2, __fmul_rn(a0, static_cast<float>(d[2])));
      }
      d[0] = d[1] = d[2] = d[3] = 0;
    }
  }

  if (tig == 0) {
    const int n0 = tile * 16 + gi;
    const int n1 = n0 + 8;
    const float* tau_e = tau_all + static_cast<size_t>(e) * N;
    float s0 = __ldg(tau_e + n0);
    float s1 = __ldg(tau_e + n1);
    if constexpr (IsW2) {
      const float w_slot = q4_ldca_f32(ew + slot);
      s0 = __fmul_rn(s0, w_slot);
      s1 = __fmul_rn(s1, w_slot);
    }
    float* dst = out + static_cast<size_t>(slot) * N;
    dst[n0] = __fmul_rn(pacc0, s0);
    dst[n1] = __fmul_rn(pacc2, s1);
  }
  if constexpr (UsePDL) q4_pdl_trigger();
}

// Grouped Expert LNORD Kernel (M >= 2: M=8 DFlash2 Verify with MT=8, Prefill with MT=32!)
//   - Reads & decodes each active expert's trellis codes STRICTLY ONCE per MT-pair tile!
//   - At M=8 verify, every active expert has cnt <= 8 -> 1 SINGLE tile -> 1x weight read!
template <int K, int MT, int UW, bool IsW2>
__global__ void __launch_bounds__(UW * 32, MT > 8 ? 3 : 6)
k_q4_moe_lnord_grouped(
    const uint4* __restrict__ lno_all,
    const uint16_t* __restrict__ lut8_all, int lut_stride,
    const float* __restrict__ tau_all,
    const float* ew,                     // [T*8] (mutable, used when IsW2)
    const int32_t* gcount,
    const int32_t* gexp,
    const int32_t* goff,
    const int32_t* gpairs,
    const int8_t* qx,                    // W13: [T, 2048]; W2: [T*8, 512] (mutable!)
    const float* alpha,                  // W13: [T, 4];    W2: [T*8, 1] (mutable!)
    float* __restrict__ out,             // W13: [T*8, 1024]; W2: [T*8, 2048]
    int N, int Kc, int K_top) {
  const int ue = static_cast<int>(blockIdx.y);
  if (ue >= *gcount) return;

  constexpr int NU  = K / 2;
  constexpr int T_C = 12 - K;
  constexpr int TS  = 3 * K - 12;
  constexpr unsigned PM = (1u << (2 * K)) - 1u;
  constexpr unsigned TM = (1u << T_C) - 1u;
  constexpr int NB = MT / 8;

  __shared__ __align__(16) uint16_t s_lut[4096];
  __shared__ int32_t s_pair[MT];
  __shared__ int32_t s_row[MT];
  __shared__ float   s_ew[MT];

  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gi   = lane >> 2;
  const int tig  = lane & 3;
  const int tile = static_cast<int>(blockIdx.x) * UW + warp;
  const int ntiles = N >> 4;
  const int G      = Kc >> 9;
  const int nblk   = 2 * G;

  const int e  = gexp[ue];
  const int pb = goff[ue];
  const int pe = goff[ue + 1];

  const uint16_t* lut_src = lut8_all + static_cast<size_t>(e) * lut_stride;
  for (int i = tid; i < 512; i += UW * 32) {
    reinterpret_cast<uint4*>(s_lut)[i] = __ldg(reinterpret_cast<const uint4*>(lut_src) + i);
  }
  __syncthreads();

  const size_t e_lno_stride = static_cast<size_t>(ntiles) * G * 2 * NU * 32;
  const uint4* sp = lno_all + static_cast<size_t>(e) * e_lno_stride
                            + static_cast<size_t>(tile < ntiles ? tile : 0) * G * 2 * NU * 32 + lane;
  const float* tau_e = tau_all + static_cast<size_t>(e) * N;
  const int src = (lane & ~3) | ((tig + 3) & 3);

  auto pair_a = [&](unsigned p, unsigned q) -> unsigned {
    const unsigned W = q | (p << T_C);
    return static_cast<unsigned>(s_lut[W & 0xFFFu]) |
           (static_cast<unsigned>(s_lut[(W >> K) & 0xFFFu]) << 16);
  };

  for (int g0 = pb; g0 < pe; g0 += MT) {
    const int ng = min(MT, pe - g0);
    for (int i = tid; i < MT; i += UW * 32) {
      if (i < ng) {
        const int pr = gpairs[g0 + i];
        s_pair[i] = pr;
        s_row[i]  = IsW2 ? pr : (pr / K_top);
        if constexpr (IsW2) s_ew[i] = q4_ldca_f32(ew + pr);
      } else {
        s_pair[i] = 0; s_row[i] = 0; if constexpr (IsW2) s_ew[i] = 0.0f;
      }
    }
    __syncthreads();

    if (tile < ntiles) {
      uint4 nx[NU];
      #pragma unroll
      for (int u = 0; u < NU; ++u) nx[u] = lno_ldcs_u4(sp + 32 * u);

      float pacc[NB][4];
      int   d[NB][4];
      #pragma unroll
      for (int nb = 0; nb < NB; ++nb) {
        pacc[nb][0] = pacc[nb][1] = pacc[nb][2] = pacc[nb][3] = 0.0f;
        d[nb][0] = d[nb][1] = d[nb][2] = d[nb][3] = 0;
      }

      for (int bi = 0; bi < nblk; ++bi) {
        const int grp = bi >> 1;
        const int blk = bi & 1;
        unsigned w[4 * NU];
        #pragma unroll
        for (int u = 0; u < NU; ++u) {
          w[4 * u + 0] = nx[u].x; w[4 * u + 1] = nx[u].y;
          w[4 * u + 2] = nx[u].z; w[4 * u + 3] = nx[u].w;
        }
        if (bi + 1 < nblk) {
          const uint4* sp_nxt = sp + static_cast<size_t>(bi + 1) * (NU * 32);
          #pragma unroll
          for (int u = 0; u < NU; ++u) nx[u] = lno_ldcs_u4(sp_nxt + 32 * u);
        }

        const uint4* xp[NB];
        uint4 xb[NB];
        #pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
          const int pi = gi + 8 * nb;
          xp[nb] = (pi < ng) ? reinterpret_cast<const uint4*>(
              qx + static_cast<size_t>(s_row[pi]) * Kc + static_cast<size_t>(grp) * 512 + blk * 256 + 64 * tig)
              : nullptr;
        }

        const unsigned carry_e = (w[K - 1] >> (32 - T_C)) | ((w[2 * K - 1] >> (32 - T_C)) << T_C);
        const unsigned nbv = __shfl_sync(0xffffffffu, carry_e, src);
        unsigned q0 = tig ? (nbv & TM) : 0u;
        unsigned q1 = tig ? (nbv >> T_C) : 0u;

        #pragma unroll
        for (int m = 0; m < 8; ++m) {
          const unsigned f0  = lno_field<K>(w, m);
          const unsigned f1  = lno_field<K>(w + K, m);
          const unsigned p10 = f0 & PM, p20 = f0 >> (2 * K);
          const unsigned p11 = f1 & PM, p21 = f1 >> (2 * K);
          unsigned A[4];
          A[0] = pair_a(p10, q0);
          A[2] = pair_a(p20, p10 >> TS);
          A[1] = pair_a(p11, q1);
          A[3] = pair_a(p21, p11 >> TS);
          q0 = p20 >> TS;
          q1 = p21 >> TS;

          #pragma unroll
          for (int nb = 0; nb < NB; ++nb) {
            if ((m & 1) == 0) xb[nb] = xp[nb] ? q4_ldca_u4(xp[nb] + (m >> 1)) : make_uint4(0u, 0u, 0u, 0u);
            const uint4& v = xb[nb];
            lno_mma_s8(d[nb], A, (m & 1) ? make_uint2(v.z, v.w) : make_uint2(v.x, v.y));
          }
        }

        if (blk == 1) {
          #pragma unroll
          for (int nb = 0; nb < NB; ++nb) {
            const int p0 = 8 * nb + 2 * tig;
            const int p1 = p0 + 1;
            if (p0 < ng) {
              const float a0 = q4_ldca_f32(alpha + static_cast<size_t>(s_row[p0]) * G + grp);
              pacc[nb][0] = __fadd_rn(pacc[nb][0], __fmul_rn(a0, static_cast<float>(d[nb][0])));
              pacc[nb][2] = __fadd_rn(pacc[nb][2], __fmul_rn(a0, static_cast<float>(d[nb][2])));
            }
            if (p1 < ng) {
              const float a1 = q4_ldca_f32(alpha + static_cast<size_t>(s_row[p1]) * G + grp);
              pacc[nb][1] = __fadd_rn(pacc[nb][1], __fmul_rn(a1, static_cast<float>(d[nb][1])));
              pacc[nb][3] = __fadd_rn(pacc[nb][3], __fmul_rn(a1, static_cast<float>(d[nb][3])));
            }
            d[nb][0] = d[nb][1] = d[nb][2] = d[nb][3] = 0;
          }
        }
      }

      const int n0 = tile * 16 + gi;
      const int n1 = n0 + 8;
      const float t0 = __ldg(tau_e + n0);
      const float t1 = __ldg(tau_e + n1);
      #pragma unroll
      for (int nb = 0; nb < NB; ++nb) {
        const int p0 = 8 * nb + 2 * tig;
        const int p1 = p0 + 1;
        if (p0 < ng) {
          const float mul = IsW2 ? s_ew[p0] : 1.0f;
          float* dst = out + static_cast<size_t>(s_pair[p0]) * N;
          dst[n0] = __fmul_rn(pacc[nb][0], __fmul_rn(t0, mul));
          dst[n1] = __fmul_rn(pacc[nb][2], __fmul_rn(t1, mul));
        }
        if (p1 < ng) {
          const float mul = IsW2 ? s_ew[p1] : 1.0f;
          float* dst = out + static_cast<size_t>(s_pair[p1]) * N;
          dst[n0] = __fmul_rn(pacc[nb][1], __fmul_rn(t0, mul));
          dst[n1] = __fmul_rn(pacc[nb][3], __fmul_rn(t1, mul));
        }
      }
    }
    __syncthreads();
  }
}

// ============================================================================
// Stage 2: Fused In-Warp (Optional Inv-H512) + SwiGLU + W2 Input H512 + INT8 Quant
//   1 warp = 1 routed pair (512 gate + 512 up -> 512 rotated INT8 act), 0 SMEM, 0 sync!
// ============================================================================
template <bool UsePDL>
__global__ void __launch_bounds__(128)
k_q4_moe_lnord_swiglu_rot(
    const float* gu_rot,                  // [n_pairs, 1024] (mutable!)
    const int8_t* __restrict__ sg_out_g,  // [512] or nullptr
    const int8_t* __restrict__ sg_out_u,  // [512] or nullptr
    const int8_t* __restrict__ sg_in_w2,  // [512]
    int8_t* __restrict__ qx_act,          // [n_pairs, 512]
    float* __restrict__ alpha_act,        // [n_pairs, 1]
    int n_pairs) {
  const int pair = static_cast<int>(blockIdx.x) * 4 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (pair >= n_pairs) return;

  if constexpr (UsePDL) q4_pdl_wait();

  const float* gp = gu_rot + static_cast<size_t>(pair) * 1024;
  const float* up = gp + 512;
  float g[16], u[16];
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int c = lane + 32 * i;
    g[i] = q4_ldca_f32(gp + c);
    u[i] = q4_ldca_f32(up + c);
  }
  if (sg_out_g) {
    lno_wfwht512(g);
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      const int c = lane + 32 * i;
      g[i] = __fmul_rn(__fmul_rn(g[i], LNO_K512), static_cast<float>(__ldg(sg_out_g + c)));
    }
  }
  if (sg_out_u) {
    lno_wfwht512(u);
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      const int c = lane + 32 * i;
      u[i] = __fmul_rn(__fmul_rn(u[i], LNO_K512), static_cast<float>(__ldg(sg_out_u + c)));
    }
  }

  float a[16];
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int c = lane + 32 * i;
    const float sv = __fdiv_rn(g[i], __fadd_rn(1.0f, expf(-g[i])));
    const float act = __fmul_rn(sv, u[i]);
    a[i] = __fmul_rn(act, static_cast<float>(__ldg(sg_in_w2 + c)));
  }
  lno_wa8_tail(a, qx_act + static_cast<size_t>(pair) * 512, alpha_act + pair);
  if constexpr (UsePDL) q4_pdl_trigger();
}

// ============================================================================
// Stage 3b: Fused 8-Slot Combine + Shared Output Inv-H512 (ONCE per token!)
//   Exploits linearity: sum_k w_k (D_out H512 z_k) == D_out H512 (sum_k w_k z_k)!
//   Grid: (T), Block: 128 (4 warps = 4 blocks of 512 for H=2048!)
// ============================================================================
template <bool UsePDL>
__global__ void __launch_bounds__(128)
k_q4_moe_lnord_combine_rot_out(
    const float* pair_out,                 // [T, 8, 2048] (mutable!)
    const int8_t* __restrict__ sg_out_w2,  // [2048] or nullptr
    float* __restrict__ out) {             // [T, 2048]
  const int t    = static_cast<int>(blockIdx.x);
  const int g    = threadIdx.x >> 5;       // 0..3
  const int lane = threadIdx.x & 31;
  const float* pbase = pair_out + static_cast<size_t>(t) * 8 * 2048 + g * 512;

  if constexpr (UsePDL) q4_pdl_wait();

  float z[16];
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int c = lane + 32 * i;
    float s = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) s = __fadd_rn(s, q4_ldca_f32(pbase + static_cast<size_t>(k) * 2048 + c));
    z[i] = s;
  }

  if (sg_out_w2) {
    lno_wfwht512(z);
    const int8_t* sp = sg_out_w2 + g * 512;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      const int c = lane + 32 * i;
      z[i] = __fmul_rn(__fmul_rn(z[i], LNO_K512), static_cast<float>(__ldg(sp + c)));
    }
  }

  float* dst = out + static_cast<size_t>(t) * 2048 + g * 512;
  #pragma unroll
  for (int i = 0; i < 16; ++i) dst[lane + 32 * i] = z[i];
  if constexpr (UsePDL) q4_pdl_trigger();
}

template <int KB>
__device__ __forceinline__ void lno_tile_m1_body(
    const uint4* sp, const uint4* nx_init,
    const uint16_t* s_lut, const int8_t* qx_row, const float* al_row,
    int G, float& pacc0, float& pacc2, int g_beg = 0) {
  constexpr int NU  = KB / 2;
  constexpr int T_C = 12 - KB;
  constexpr int TS  = 3 * KB - 12;
  constexpr unsigned PM = (1u << (2 * KB)) - 1u;
  constexpr unsigned TM = (1u << T_C) - 1u;

  const int lane = threadIdx.x & 31;
  const int gi   = lane >> 2;
  const int tig  = lane & 3;
  const int src  = (lane & ~3) | ((tig + 3) & 3);
  const int nblk = 2 * G;

  uint4 nx[NU];
  #pragma unroll
  for (int u = 0; u < NU; ++u) nx[u] = nx_init[u];

  pacc0 = 0.0f;
  pacc2 = 0.0f;
  int d[4] = {0, 0, 0, 0};

  auto pair_a = [&](unsigned p, unsigned q) -> unsigned {
    const unsigned W = q | (p << T_C);
    return static_cast<unsigned>(s_lut[W & 0xFFFu]) |
           (static_cast<unsigned>(s_lut[(W >> KB) & 0xFFFu]) << 16);
  };

  for (int bi = 0; bi < nblk; ++bi) {
    const int g   = g_beg + (bi >> 1);
    const int blk = bi & 1;
    unsigned w[4 * NU];
    #pragma unroll
    for (int u = 0; u < NU; ++u) {
      w[4 * u + 0] = nx[u].x; w[4 * u + 1] = nx[u].y;
      w[4 * u + 2] = nx[u].z; w[4 * u + 3] = nx[u].w;
    }
    if (bi + 1 < nblk) {
      const uint4* sp_nxt = sp + static_cast<size_t>(bi + 1) * (NU * 32);
      #pragma unroll
      for (int u = 0; u < NU; ++u) nx[u] = lno_ldcs_u4(sp_nxt + 32 * u);
    }

    const uint4* xp = (gi == 0) ? reinterpret_cast<const uint4*>(
        qx_row + static_cast<size_t>(g) * 512 + blk * 256 + 64 * tig) : nullptr;
    uint4 xb = make_uint4(0u, 0u, 0u, 0u);

    const unsigned carry_e = (w[KB - 1] >> (32 - T_C)) | ((w[2 * KB - 1] >> (32 - T_C)) << T_C);
    const unsigned nbv = __shfl_sync(0xffffffffu, carry_e, src);
    unsigned q0 = tig ? (nbv & TM) : 0u;
    unsigned q1 = tig ? (nbv >> T_C) : 0u;

    #pragma unroll
    for (int m = 0; m < 8; ++m) {
      const unsigned f0  = lno_field<KB>(w, m);
      const unsigned f1  = lno_field<KB>(w + KB, m);
      const unsigned p10 = f0 & PM, p20 = f0 >> (2 * KB);
      const unsigned p11 = f1 & PM, p21 = f1 >> (2 * KB);
      unsigned A[4];
      A[0] = pair_a(p10, q0);
      A[2] = pair_a(p20, p10 >> TS);
      A[1] = pair_a(p11, q1);
      A[3] = pair_a(p21, p11 >> TS);
      q0 = p20 >> TS;
      q1 = p21 >> TS;

      if ((m & 1) == 0) xb = xp ? q4_ldca_u4(xp + (m >> 1)) : make_uint4(0u, 0u, 0u, 0u);
      lno_mma_s8(d, A, (m & 1) ? make_uint2(xb.z, xb.w) : make_uint2(xb.x, xb.y));
    }

    if (blk == 1) {
      if (tig == 0) {
        const float a0 = q4_ldca_f32(al_row + g);
        pacc0 = __fadd_rn(pacc0, __fmul_rn(a0, static_cast<float>(d[0])));
        pacc2 = __fadd_rn(pacc2, __fmul_rn(a0, static_cast<float>(d[2])));
      }
      d[0] = d[1] = d[2] = d[3] = 0;
    }
  }
}

// ---- Single-Wave Split-K=2 M=1 Fused-9 W13 (128 routed CTAs + 16 shared CTAs = 144 CTAs <= 170 SMs!) ----
//   Block = 256 thr (8 warps = 4 tiles x 2 K-splits): 2x LUT load, 2x warps/SM, 2x shorter serial K loop!
template <int K_MOE, int K_SH, bool UsePDL>
__global__ void __launch_bounds__(256, 3)
k_q4_moe_lnord_w13_m1_1w(
    const uint4* __restrict__ w13_lno, const uint16_t* __restrict__ w13_lut8, int lut_stride,
    const float* __restrict__ w13_tau,
    const uint4* __restrict__ sh_lno, const uint16_t* __restrict__ sh_lut8,
    const float* __restrict__ sh_tau,
    const uint32_t* eid, const int8_t* qx, const float* alpha,
    float* __restrict__ out_gu) {
  __shared__ __align__(16) uint16_t s_lut[4096];
  __shared__ float s_part[4][16];
  const int bid    = static_cast<int>(blockIdx.x);
  const int tid    = threadIdx.x;
  const int warp   = tid >> 5;
  const int warp_t = warp >> 1;  // 0..3 tile within CTA
  const int ks     = warp & 1;   // 0..1 K-split (g=0..1 vs g=2..3)
  const int lane   = tid & 31;
  const int gi     = lane >> 2;
  const int tig    = lane & 3;
  const int g_beg  = ks * 2;

  if constexpr (K_SH > 0) {
    if (bid >= 128) {
      constexpr int NU_S = K_SH / 2;
      const int tile = (bid - 128) * 4 + warp_t;
      for (int i = tid; i < 512; i += 256) {
        reinterpret_cast<uint4*>(s_lut)[i] = __ldg(reinterpret_cast<const uint4*>(sh_lut8) + i);
      }
      const uint4* sp = sh_lno + (static_cast<size_t>(tile) * 4 + g_beg) * 2 * NU_S * 32 + lane;
      uint4 nx[NU_S];
      #pragma unroll
      for (int u = 0; u < NU_S; ++u) nx[u] = lno_ldcs_u4(sp + 32 * u);
      __syncthreads();
      if constexpr (UsePDL) q4_pdl_wait();

      float pacc0, pacc2;
      lno_tile_m1_body<K_SH>(sp, nx, s_lut, qx, alpha, 2, pacc0, pacc2, g_beg);
      if (ks == 1 && tig == 0) {
        s_part[warp_t][gi]     = pacc0;
        s_part[warp_t][gi + 8] = pacc2;
      }
      __syncthreads();
      if (ks == 0 && tig == 0) {
        const int n0 = tile * 16 + gi;
        const int n1 = n0 + 8;
        float* dst = out_gu + 8ull * 1024;
        dst[n0] = __fmul_rn(__fadd_rn(pacc0, s_part[warp_t][gi]),     __ldg(sh_tau + n0));
        dst[n1] = __fmul_rn(__fadd_rn(pacc2, s_part[warp_t][gi + 8]), __ldg(sh_tau + n1));
      }
      if constexpr (UsePDL) q4_pdl_trigger();
      return;
    }
  }

  constexpr int NU = K_MOE / 2;
  const int slot = bid >> 4;
  const int tile = (bid & 15) * 4 + warp_t;
  if (lut_stride == 0) {
    for (int i = tid; i < 512; i += 256) {
      reinterpret_cast<uint4*>(s_lut)[i] = __ldg(reinterpret_cast<const uint4*>(w13_lut8) + i);
    }
    __syncthreads();
  }
  if constexpr (UsePDL) q4_pdl_wait();

  const uint32_t e = q4_ldca_u32(eid + slot);
  if (lut_stride != 0) {
    const uint16_t* lut_src = w13_lut8 + static_cast<size_t>(e) * lut_stride;
    for (int i = tid; i < 512; i += 256) {
      reinterpret_cast<uint4*>(s_lut)[i] = __ldg(reinterpret_cast<const uint4*>(lut_src) + i);
    }
    __syncthreads();
  }
  const size_t e_stride = 64ull * 4 * 2 * NU * 32;
  const uint4* sp = w13_lno + static_cast<size_t>(e) * e_stride +
                    (static_cast<size_t>(tile) * 4 + g_beg) * 2 * NU * 32 + lane;
  uint4 nx[NU];
  #pragma unroll
  for (int u = 0; u < NU; ++u) nx[u] = lno_ldcs_u4(sp + 32 * u);

  float pacc0, pacc2;
  lno_tile_m1_body<K_MOE>(sp, nx, s_lut, qx, alpha, 2, pacc0, pacc2, g_beg);
  if (ks == 1 && tig == 0) {
    s_part[warp_t][gi]     = pacc0;
    s_part[warp_t][gi + 8] = pacc2;
  }
  __syncthreads();
  if (ks == 0 && tig == 0) {
    const int n0 = tile * 16 + gi;
    const int n1 = n0 + 8;
    const float* tau_e = w13_tau + static_cast<size_t>(e) * 1024;
    float* dst = out_gu + static_cast<size_t>(slot) * 1024;
    dst[n0] = __fmul_rn(__fadd_rn(pacc0, s_part[warp_t][gi]),     __ldg(tau_e + n0));
    dst[n1] = __fmul_rn(__fadd_rn(pacc2, s_part[warp_t][gi + 8]), __ldg(tau_e + n1));
  }
  if constexpr (UsePDL) q4_pdl_trigger();
}

// ---- Single-CTA M=1 SwiGLU + W2 rot_in for ALL 8 or 9 slots (1 CTA x 256/288 thr!) ----
template <int N_SLOTS, bool UsePDL>
__global__ void __launch_bounds__(N_SLOTS * 32, 2)
k_q4_moe_lnord_swiglu_rot_m1(
    const float* gu_rot,
    const int8_t* __restrict__ sg_out_g, const int8_t* __restrict__ sg_out_u,
    const int8_t* __restrict__ sg_in_w2,
    int8_t* __restrict__ qx_act, float* __restrict__ alpha_act) {
  const int slot = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  float sg_g[16], sg_u[16], sg_in[16];
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int c = lane + 32 * i;
    sg_g[i]  = sg_out_g ? static_cast<float>(__ldg(sg_out_g + c)) : 1.0f;
    sg_u[i]  = sg_out_u ? static_cast<float>(__ldg(sg_out_u + c)) : 1.0f;
    sg_in[i] = static_cast<float>(__ldg(sg_in_w2 + c));
  }
  if constexpr (UsePDL) q4_pdl_wait();

  const float* gp = gu_rot + static_cast<size_t>(slot) * 1024;
  const float* up = gp + 512;
  float g[16], u[16];
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int c = lane + 32 * i;
    g[i] = q4_ldca_f32(gp + c);
    u[i] = q4_ldca_f32(up + c);
  }
  if (sg_out_g) {
    lno_wfwht512(g);
    #pragma unroll
    for (int i = 0; i < 16; ++i) g[i] = __fmul_rn(__fmul_rn(g[i], LNO_K512), sg_g[i]);
  }
  if (sg_out_u) {
    lno_wfwht512(u);
    #pragma unroll
    for (int i = 0; i < 16; ++i) u[i] = __fmul_rn(__fmul_rn(u[i], LNO_K512), sg_u[i]);
  }
  float a[16];
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    const float sv = __fdiv_rn(g[i], __fadd_rn(1.0f, expf(-g[i])));
    a[i] = __fmul_rn(__fmul_rn(sv, u[i]), sg_in[i]);
  }
  lno_wa8_tail(a, qx_act + static_cast<size_t>(slot) * 512, alpha_act + slot);
  if constexpr (UsePDL) q4_pdl_trigger();
}

// ---- Single-Wave M=1 Fused-9 W2 (128 routed CTAs + 16 shared CTAs = 144 CTAs <= 170 SMs!) ----
//   Block = 256 thr (8 warps = 128 rows/CTA -> 16 CTAs/expert). Preloads LUT + eid + W2 BEFORE PDL wait!
template <int K_MOE, int K_SH, bool UsePDL>
__global__ void __launch_bounds__(256, 3)
k_q4_moe_lnord_w2_m1_1w(
    const uint4* __restrict__ w2_lno, const uint16_t* __restrict__ w2_lut8, int lut_stride,
    const float* __restrict__ w2_tau,
    const uint4* __restrict__ sh_lno, const uint16_t* __restrict__ sh_lut8,
    const float* __restrict__ sh_tau, const float* sh_g,
    const uint32_t* eid, const float* ew,
    const int8_t* qx_act, const float* alpha_act,
    float* __restrict__ out_pair) {
  __shared__ __align__(16) uint16_t s_lut[4096];
  const int bid  = static_cast<int>(blockIdx.x);
  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gi   = lane >> 2;
  const int tig  = lane & 3;

  if constexpr (K_SH > 0) {
    if (bid >= 128) {
      constexpr int NU_S = K_SH / 2;
      const int tile = (bid - 128) * 8 + warp;
      for (int i = tid; i < 512; i += 256) {
        reinterpret_cast<uint4*>(s_lut)[i] = __ldg(reinterpret_cast<const uint4*>(sh_lut8) + i);
      }
      const float w_slot = UsePDL ? q4_ldcg_f32(sh_g) : q4_ldca_f32(sh_g);
      const uint4* sp = sh_lno + static_cast<size_t>(tile) * 2 * NU_S * 32 + lane;
      uint4 nx[NU_S];
      #pragma unroll
      for (int u = 0; u < NU_S; ++u) nx[u] = lno_ldcs_u4(sp + 32 * u);
      __syncthreads();
      if constexpr (UsePDL) q4_pdl_wait();

      float pacc0, pacc2;
      lno_tile_m1_body<K_SH>(sp, nx, s_lut, qx_act + 8ull * 512, alpha_act + 8, 1, pacc0, pacc2);
      if (tig == 0) {
        const int n0 = tile * 16 + gi;
        const int n1 = n0 + 8;
        float* dst = out_pair + 8ull * 2048;
        dst[n0] = __fmul_rn(pacc0, __fmul_rn(__ldg(sh_tau + n0), w_slot));
        dst[n1] = __fmul_rn(pacc2, __fmul_rn(__ldg(sh_tau + n1), w_slot));
      }
      if constexpr (UsePDL) q4_pdl_trigger();
      return;
    }
  }

  constexpr int NU = K_MOE / 2;
  const int slot = bid >> 4;
  const int tile = (bid & 15) * 8 + warp;
  // eid & ew were written 2 kernels ago (by route_256) -> L2-coherent ldcg prefetch BEFORE PDL wait!
  const uint32_t e   = UsePDL ? q4_ldcg_u32(eid + slot) : q4_ldca_u32(eid + slot);
  const float w_slot = UsePDL ? q4_ldcg_f32(ew + slot)  : q4_ldca_f32(ew + slot);
  const uint16_t* lut_src = (lut_stride == 0) ? w2_lut8 : (w2_lut8 + static_cast<size_t>(e) * lut_stride);
  for (int i = tid; i < 512; i += 256) {
    reinterpret_cast<uint4*>(s_lut)[i] = __ldg(reinterpret_cast<const uint4*>(lut_src) + i);
  }
  const size_t e_stride = 128ull * 2 * NU * 32;
  const uint4* sp = w2_lno + static_cast<size_t>(e) * e_stride + static_cast<size_t>(tile) * 2 * NU * 32 + lane;
  uint4 nx[NU];
  #pragma unroll
  for (int u = 0; u < NU; ++u) nx[u] = lno_ldcs_u4(sp + 32 * u);
  __syncthreads();
  if constexpr (UsePDL) q4_pdl_wait();

  float pacc0, pacc2;
  lno_tile_m1_body<K_MOE>(sp, nx, s_lut, qx_act + static_cast<size_t>(slot) * 512, alpha_act + slot, 1, pacc0, pacc2);
  if (tig == 0) {
    const int n0 = tile * 16 + gi;
    const int n1 = n0 + 8;
    const float* tau_e = w2_tau + static_cast<size_t>(e) * 2048;
    float* dst = out_pair + static_cast<size_t>(slot) * 2048;
    dst[n0] = __fmul_rn(pacc0, __fmul_rn(__ldg(tau_e + n0), w_slot));
    dst[n1] = __fmul_rn(pacc2, __fmul_rn(__ldg(tau_e + n1), w_slot));
  }
  if constexpr (UsePDL) q4_pdl_trigger();
}

// ---- Fused 4-CTA Zero-Barrier Combine (8/9 slots) + Inv-H512 + MLP HC_combine + Next Attn HC_norm! ----
//   Grid: dim3(4 streams, T), Block: 128 (4 warps = 4 H512 blocks of 512).
//   Eliminates d_y_[2048] DRAM round-trip, combine_rot_out, sh_down_rotout_gate_add, AND mlp HC_comb!
template <int N_SLOTS, bool UsePDL>
__global__ void __launch_bounds__(128, 4)
k_q4_moe_lnord_combine_hc_norm(
    const float* pair_out,                 // [T, N_SLOTS, 2048] (mutable!)
    const int8_t* __restrict__ sg_out_w2,  // [2048] or nullptr
    float* H, const float* inj4, const float* __restrict__ next_w1p,
    float* __restrict__ Hn_next, __half* __restrict__ Hn_h_next,
    int32_t* __restrict__ Hn_qx_next, float* __restrict__ Hn_xsc_next, float eps) {
  __shared__ float s_ss[4];
  __shared__ float s_hn[2048];
  const int s    = static_cast<int>(blockIdx.x);  // 0..3
  const int t    = static_cast<int>(blockIdx.y);
  const int tid  = threadIdx.x;
  const int g    = tid >> 5;                      // 0..3
  const int lane = tid & 31;

  const int8_t* sp = sg_out_w2 ? (sg_out_w2 + g * 512) : nullptr;
  const float* wp  = next_w1p ? (next_w1p + static_cast<size_t>(s) * 2048 + g * 512) : nullptr;
  float* hs        = H + (static_cast<size_t>(t) * 4 + s) * 2048 + g * 512;
  const float alpha = UsePDL ? q4_ldcg_f32(inj4 + static_cast<size_t>(t) * 4 + s)
                             : q4_ldca_f32(inj4 + static_cast<size_t>(t) * 4 + s);
  float sgv[16], hv[16], wv[16];
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int c = lane + 32 * i;
    sgv[i] = sp ? static_cast<float>(__ldg(sp + c)) : 1.0f;
    hv[i]  = UsePDL ? q4_ldcg_f32(hs + c) : q4_ldca_f32(hs + c);
    wv[i]  = wp ? __ldg(wp + c) : 0.0f;
  }
  if constexpr (UsePDL) q4_pdl_wait();

  const float* pbase = pair_out + static_cast<size_t>(t) * N_SLOTS * 2048 + g * 512;
  float z[16];
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int c = lane + 32 * i;
    float sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < N_SLOTS; ++k) {
      sum = __fadd_rn(sum, q4_ldca_f32(pbase + static_cast<size_t>(k) * 2048 + c));
    }
    z[i] = sum;
  }
  if (sp) {
    lno_wfwht512(z);
    #pragma unroll
    for (int i = 0; i < 16; ++i) z[i] = __fmul_rn(__fmul_rn(z[i], LNO_K512), sgv[i]);
  }

  float ss = 0.0f;
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int c = lane + 32 * i;
    const float h_new = fmaf(alpha, z[i], hv[i]);
    hs[c] = h_new;
    hv[i] = h_new;
    ss = fmaf(h_new, h_new, ss);
  }
  if (!Hn_next) {
    if constexpr (UsePDL) q4_pdl_trigger();
    return;
  }

  ss = q4_warp_sum(ss);
  if (lane == 0) s_ss[g] = ss;
  __syncthreads();
  const float tot = s_ss[0] + s_ss[1] + s_ss[2] + s_ss[3];
  const float r   = rsqrtf(tot * (1.0f / 2048.0f) + eps);

  float* dst = Hn_next + (static_cast<size_t>(t) * 4 + s) * 2048 + g * 512;
  __half* dst_h = Hn_h_next ? (Hn_h_next + (static_cast<size_t>(t) * 4 + s) * 2048 + g * 512) : nullptr;
  const bool need_q8 = (Hn_qx_next != nullptr && Hn_xsc_next != nullptr);
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int c = lane + 32 * i;
    const float hn = hv[i] * r * wv[i];
    dst[c] = hn;
    if (dst_h) dst_h[c] = __float2half_rn(hn);
    if (need_q8) s_hn[g * 512 + c] = hn;
  }
  if (need_q8) {
    __syncthreads();
    int32_t* dst_qx = Hn_qx_next + (static_cast<size_t>(t) * 4 + s) * 512;
    float* dst_xsc  = Hn_xsc_next + (static_cast<size_t>(t) * 4 + s) * 64;
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
      const int b_loc = g * 16 + k;
      const float hn = s_hn[b_loc * 32 + lane];
      const float am = q4_warp_max(fabsf(hn));
      const float sc = am * (1.0f / 127.0f);
      const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
      const int qi = max(-127, min(127, __float2int_rn(hn * inv)));
      const uint32_t q0 = static_cast<uint32_t>(qi) & 0xFFu;
      const uint32_t q1 = __shfl_down_sync(0xffffffffu, q0, 1);
      const uint32_t q2 = __shfl_down_sync(0xffffffffu, q0, 2);
      const uint32_t q3 = __shfl_down_sync(0xffffffffu, q0, 3);
      if ((lane & 3) == 0) dst_qx[b_loc * 8 + (lane >> 2)] = static_cast<int32_t>(q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
      if (lane == 0) dst_xsc[b_loc] = sc;
    }
  }
  if constexpr (UsePDL) q4_pdl_trigger();
}

// ---- 170-CTA Persistent Fused-9 Grouped LNORD Kernel for M=2..32 (esp. M=8 DFlash2 Verify!) ----
//   - Loads 8 KiB s_lut ONCE per CTA (170 copies vs 2,550 -> 15x less SMEM LUT traffic!)
//   - Eliminates 100% of empty ue >= gcount CTAs!
//   - Runs Shared Expert (slot 8, all T tokens in 1 TC pass!) concurrently on CTAs 154..169!
template <int K_BITS>
__device__ __forceinline__ void lno_tile_mt8_body(
    const uint4* sp, const uint16_t* s_lut,
    const int8_t* qx, const float* alpha,
    const int32_t* s_row, int ng, int Kc, int G,
    float (&pacc)[4]) {
  constexpr int NU  = K_BITS / 2;
  constexpr int T_C = 12 - K_BITS;
  constexpr int TS  = 3 * K_BITS - 12;
  constexpr unsigned PM = (1u << (2 * K_BITS)) - 1u;
  constexpr unsigned TM = (1u << T_C) - 1u;

  const int lane = threadIdx.x & 31;
  const int gi   = lane >> 2;
  const int tig  = lane & 3;
  const int src  = (lane & ~3) | ((tig + 3) & 3);
  const int nblk = 2 * G;

  uint4 nx[NU];
  #pragma unroll
  for (int u = 0; u < NU; ++u) nx[u] = lno_ldcs_u4(sp + 32 * u);

  pacc[0] = pacc[1] = pacc[2] = pacc[3] = 0.0f;
  int d[4] = {0, 0, 0, 0};

  auto pair_a = [&](unsigned p, unsigned q) -> unsigned {
    const unsigned W = q | (p << T_C);
    return static_cast<unsigned>(s_lut[W & 0xFFFu]) |
           (static_cast<unsigned>(s_lut[(W >> K_BITS) & 0xFFFu]) << 16);
  };

  for (int bi = 0; bi < nblk; ++bi) {
    const int grp = bi >> 1;
    const int blk = bi & 1;
    unsigned w[4 * NU];
    #pragma unroll
    for (int u = 0; u < NU; ++u) {
      w[4 * u + 0] = nx[u].x; w[4 * u + 1] = nx[u].y;
      w[4 * u + 2] = nx[u].z; w[4 * u + 3] = nx[u].w;
    }
    if (bi + 1 < nblk) {
      const uint4* sp_nxt = sp + static_cast<size_t>(bi + 1) * (NU * 32);
      #pragma unroll
      for (int u = 0; u < NU; ++u) nx[u] = lno_ldcs_u4(sp_nxt + 32 * u);
    }

    const uint4* xp = (gi < ng) ? reinterpret_cast<const uint4*>(
        qx + static_cast<size_t>(s_row[gi]) * Kc + static_cast<size_t>(grp) * 512 + blk * 256 + 64 * tig) : nullptr;
    uint4 xb = make_uint4(0u, 0u, 0u, 0u);

    const unsigned carry_e = (w[K_BITS - 1] >> (32 - T_C)) | ((w[2 * K_BITS - 1] >> (32 - T_C)) << T_C);
    const unsigned nbv = __shfl_sync(0xffffffffu, carry_e, src);
    unsigned q0 = tig ? (nbv & TM) : 0u;
    unsigned q1 = tig ? (nbv >> T_C) : 0u;

    #pragma unroll
    for (int m = 0; m < 8; ++m) {
      const unsigned f0  = lno_field<K_BITS>(w, m);
      const unsigned f1  = lno_field<K_BITS>(w + K_BITS, m);
      const unsigned p10 = f0 & PM, p20 = f0 >> (2 * K_BITS);
      const unsigned p11 = f1 & PM, p21 = f1 >> (2 * K_BITS);
      unsigned A[4];
      A[0] = pair_a(p10, q0);
      A[2] = pair_a(p20, p10 >> TS);
      A[1] = pair_a(p11, q1);
      A[3] = pair_a(p21, p11 >> TS);
      q0 = p20 >> TS;
      q1 = p21 >> TS;

      if ((m & 1) == 0) xb = xp ? q4_ldca_u4(xp + (m >> 1)) : make_uint4(0u, 0u, 0u, 0u);
      lno_mma_s8(d, A, (m & 1) ? make_uint2(xb.z, xb.w) : make_uint2(xb.x, xb.y));
    }

    if (blk == 1) {
      const int p0 = 2 * tig;
      const int p1 = p0 + 1;
      if (p0 < ng) {
        const float a0 = q4_ldca_f32(alpha + static_cast<size_t>(s_row[p0]) * G + grp);
        pacc[0] = __fadd_rn(pacc[0], __fmul_rn(a0, static_cast<float>(d[0])));
        pacc[2] = __fadd_rn(pacc[2], __fmul_rn(a0, static_cast<float>(d[2])));
      }
      if (p1 < ng) {
        const float a1 = q4_ldca_f32(alpha + static_cast<size_t>(s_row[p1]) * G + grp);
        pacc[1] = __fadd_rn(pacc[1], __fmul_rn(a1, static_cast<float>(d[1])));
        pacc[3] = __fadd_rn(pacc[3], __fmul_rn(a1, static_cast<float>(d[3])));
      }
      d[0] = d[1] = d[2] = d[3] = 0;
    }
  }
}

template <int K_MOE, int K_SH, bool IsW2>
__global__ void __launch_bounds__(IsW2 ? 256 : 128, IsW2 ? 2 : 4)
k_q4_moe_lnord_grouped_persist(
    const uint4* __restrict__ lno_all, const uint16_t* __restrict__ lut8_all, int lut_stride,
    const float* __restrict__ tau_all,
    const uint4* __restrict__ sh_lno, const uint16_t* __restrict__ sh_lut8,
    const float* __restrict__ sh_tau, const float* sh_g,
    const float* ew,
    const int32_t* gcount, const int32_t* gexp, const int32_t* goff, const int32_t* gpairs,
    const int8_t* qx, const float* alpha,
    float* __restrict__ out, int T, int K_top) {
  constexpr int UW = IsW2 ? 8 : 4;
  constexpr int N  = IsW2 ? 2048 : 1024;
  constexpr int Kc = IsW2 ? 512  : 2048;
  constexpr int G  = Kc / 512;
  constexpr int NT = N / 16;   // 64 for W13, 128 for W2; NT / UW == 16 for BOTH!

  __shared__ __align__(16) uint16_t s_lut[4096];
  __shared__ int32_t s_slot[8];
  __shared__ int32_t s_row[8];
  __shared__ float   s_ew[8];

  const int bid  = static_cast<int>(blockIdx.x);
  const int gdim = static_cast<int>(gridDim.x);
  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gi   = lane >> 2;
  const int tig  = lane & 3;
  constexpr int sh_works = (K_SH > 0) ? 16 : 0;

  const int n_u = q4_ldca_i32(gcount);
  const int total_work = sh_works + n_u * 16;
  if (bid >= total_work) return;

  // Unified work queue: work 0..15 = Shared Expert (0% idle SMs!), work 16.. = Routed Experts!
  // 510 CTAs (3 CTAs/SM = 12 warps/SM) for W13, 340 CTAs (2 CTAs/SM = 16 warps/SM) for W2!
  bool has_moe_lut = false;
  if constexpr (K_SH > 0) {
    if (bid < 16) {
      constexpr int NU_S = K_SH / 2;
      const int tile = bid * UW + warp;
      for (int i = tid; i < 512; i += UW * 32) {
        reinterpret_cast<uint4*>(s_lut)[i] = __ldg(reinterpret_cast<const uint4*>(sh_lut8) + i);
      }
      __syncthreads();
      const uint4* sp = sh_lno + static_cast<size_t>(tile) * G * 2 * NU_S * 32 + lane;
      const int n0 = tile * 16 + gi;
      const int n1 = n0 + 8;
      const float t0 = __ldg(sh_tau + n0);
      const float t1 = __ldg(sh_tau + n1);

      for (int t0_i = 0; t0_i < T; t0_i += 8) {
        const int mt = min(8, T - t0_i);
        if (tid < 8) {
          const int tok = t0_i + tid;
          s_slot[tid] = (tid < mt) ? (tok * 9 + 8) : 0;
          s_row[tid]  = (tid < mt) ? (IsW2 ? (tok * 9 + 8) : tok) : 0;
          s_ew[tid]   = (IsW2 && tid < mt) ? q4_ldca_f32(sh_g + tok) : 1.0f;
        }
        __syncthreads();
        float pacc[4];
        lno_tile_mt8_body<K_SH>(sp, s_lut, qx, alpha, s_row, mt, Kc, G, pacc);
        const int p0 = 2 * tig, p1 = p0 + 1;
        if (p0 < mt) {
          const float m0 = IsW2 ? s_ew[p0] : 1.0f;
          float* dst = out + static_cast<size_t>(s_slot[p0]) * N;
          dst[n0] = __fmul_rn(pacc[0], __fmul_rn(t0, m0));
          dst[n1] = __fmul_rn(pacc[2], __fmul_rn(t1, m0));
        }
        if (p1 < mt) {
          const float m1 = IsW2 ? s_ew[p1] : 1.0f;
          float* dst = out + static_cast<size_t>(s_slot[p1]) * N;
          dst[n0] = __fmul_rn(pacc[1], __fmul_rn(t0, m1));
          dst[n1] = __fmul_rn(pacc[3], __fmul_rn(t1, m1));
        }
        if (t0_i + 8 < T) __syncthreads();
      }
      if (bid + gdim >= total_work) return;
      has_moe_lut = (lut_stride == 0 && K_SH == K_MOE && sh_lut8 == lut8_all);
      if (!has_moe_lut && lut_stride == 0) __syncthreads();
    }
  }

  constexpr int NU = K_MOE / 2;
  if (lut_stride == 0 && !has_moe_lut) {
    for (int i = tid; i < 512; i += UW * 32) {
      reinterpret_cast<uint4*>(s_lut)[i] = __ldg(reinterpret_cast<const uint4*>(lut8_all) + i);
    }
    __syncthreads();
  }

  const size_t e_stride = static_cast<size_t>(NT) * G * 2 * NU * 32;
  const int first_work = (K_SH > 0 && bid < 16) ? (bid + gdim) : bid;

  for (int work = first_work; work < total_work; work += gdim) {
    const int rw   = work - sh_works;
    const int ue   = rw >> 4;
    const int tile = (rw & 15) * UW + warp;
    const int e    = q4_ldca_i32(gexp + ue);
    const int pb   = q4_ldca_i32(goff + ue);
    const int pe   = q4_ldca_i32(goff + ue + 1);
    if (lut_stride != 0) {
      const uint16_t* lut_src = lut8_all + static_cast<size_t>(e) * lut_stride;
      for (int i = tid; i < 512; i += UW * 32) {
        reinterpret_cast<uint4*>(s_lut)[i] = __ldg(reinterpret_cast<const uint4*>(lut_src) + i);
      }
      __syncthreads();
    }
    const uint4* sp = lno_all + static_cast<size_t>(e) * e_stride + static_cast<size_t>(tile) * G * 2 * NU * 32 + lane;
    const float* tau_e = tau_all + static_cast<size_t>(e) * N;
    const int n0 = tile * 16 + gi;
    const int n1 = n0 + 8;
    const float t0 = __ldg(tau_e + n0);
    const float t1 = __ldg(tau_e + n1);

    for (int g0 = pb; g0 < pe; g0 += 8) {
      const int ng = min(8, pe - g0);
      if (tid < 8) {
        if (tid < ng) {
          const int pr  = q4_ldca_i32(gpairs + g0 + tid);
          const int tok = pr / K_top;
          const int sl  = (K_SH > 0) ? (tok * 9 + (pr - tok * K_top)) : pr;
          s_slot[tid] = sl;
          s_row[tid]  = IsW2 ? sl : tok;
          s_ew[tid]   = IsW2 ? q4_ldca_f32(ew + pr) : 1.0f;
        } else {
          s_slot[tid] = 0; s_row[tid] = 0; s_ew[tid] = 0.0f;
        }
      }
      __syncthreads();

      float pacc[4];
      lno_tile_mt8_body<K_MOE>(sp, s_lut, qx, alpha, s_row, ng, Kc, G, pacc);
      const int p0 = 2 * tig, p1 = p0 + 1;
      if (p0 < ng) {
        const float m0 = IsW2 ? s_ew[p0] : 1.0f;
        float* dst = out + static_cast<size_t>(s_slot[p0]) * N;
        dst[n0] = __fmul_rn(pacc[0], __fmul_rn(t0, m0));
        dst[n1] = __fmul_rn(pacc[2], __fmul_rn(t1, m0));
      }
      if (p1 < ng) {
        const float m1 = IsW2 ? s_ew[p1] : 1.0f;
        float* dst = out + static_cast<size_t>(s_slot[p1]) * N;
        dst[n0] = __fmul_rn(pacc[1], __fmul_rn(t0, m1));
        dst[n1] = __fmul_rn(pacc[3], __fmul_rn(t1, m1));
      }
      if (g0 + 8 < pe || work + gdim < total_work) __syncthreads();
    }
  }
}

template <int K_MOE, int K_SH>
void dispatch_lnord_fused_pair(
    const float* x, const uint32_t* d_eid, const float* d_ew,
    const Q4MoeLnordWeights& W, const Q4MoeLnordShared* sh, const Q4MoeLnordHcDesc* hc,
    float* out_opt, int T, int K_top, bool pre_rotated_in,
    Q4MoeLnordWorkspace& ws, cudaStream_t s) {
  constexpr bool HAS_SH = (K_SH > 0);
  constexpr int N_SLOTS = HAS_SH ? 9 : 8;
  const uint4* sh_gu_lno    = HAS_SH ? sh->gu_lno    : nullptr;
  const uint16_t* sh_gu_lut = HAS_SH ? sh->gu_lut8   : nullptr;
  const float* sh_gu_tau    = HAS_SH ? sh->gu_tau    : nullptr;
  const uint4* sh_dn_lno    = HAS_SH ? sh->down_lno  : nullptr;
  const uint16_t* sh_dn_lut = HAS_SH ? sh->down_lut8 : nullptr;
  const float* sh_dn_tau    = HAS_SH ? sh->down_tau  : nullptr;
  const float* sh_g         = HAS_SH ? sh->sh_g      : nullptr;

  if (T == 1) {
    const int ctas_1w = HAS_SH ? 144 : 128;
    const bool pdl16 = q4_pdl_enabled(16);
    if (pdl16) {
      if (!pre_rotated_in) {
        q4_launch_pdl<16>(dim3(1), dim3(128), 0, s, k_q4_lnord_rot_in_a8<true>,
                          x, W.sg_in_w13, ws.d_qx_in, ws.d_alpha_in);
      }
      q4_launch_pdl<16>(dim3(ctas_1w), dim3(256), 0, s,
                        k_q4_moe_lnord_w13_m1_1w<K_MOE, K_SH, true>,
                        W.w13_lno, W.w13_lut8, W.w13_lut_stride, W.w13_tau,
                        sh_gu_lno, sh_gu_lut, sh_gu_tau, d_eid, ws.d_qx_in, ws.d_alpha_in, ws.d_gu_rot);
      q4_launch_pdl<16>(dim3(1), dim3(N_SLOTS * 32), 0, s,
                        k_q4_moe_lnord_swiglu_rot_m1<N_SLOTS, true>,
                        ws.d_gu_rot, W.sg_out_g, W.sg_out_u, W.sg_in_w2, ws.d_qx_act, ws.d_alpha_act);
      q4_launch_pdl<16>(dim3(ctas_1w), dim3(256), 0, s,
                        k_q4_moe_lnord_w2_m1_1w<K_MOE, K_SH, true>,
                        W.w2_lno, W.w2_lut8, W.w2_lut_stride, W.w2_tau,
                        sh_dn_lno, sh_dn_lut, sh_dn_tau, sh_g, d_eid, d_ew, ws.d_qx_act, ws.d_alpha_act, ws.d_pair_out);
      if (hc != nullptr) {
        q4_launch_pdl<16>(dim3(4, 1), dim3(128), 0, s,
                          k_q4_moe_lnord_combine_hc_norm<N_SLOTS, true>,
                          ws.d_pair_out, W.sg_out_w2, hc->H, hc->inj4, hc->next_w1p,
                          hc->Hn_next, hc->Hn_h_next, hc->Hn_qx_next, hc->Hn_xsc_next, hc->eps);
      } else {
        q4_launch_pdl<16>(dim3(1), dim3(128), 0, s,
                          k_q4_moe_lnord_combine_rot_out<true>,
                          ws.d_pair_out, W.sg_out_w2, out_opt);
      }
    } else {
      if (!pre_rotated_in) {
        k_q4_lnord_rot_in_a8<false><<<1, 128, 0, s>>>(x, W.sg_in_w13, ws.d_qx_in, ws.d_alpha_in);
      }
      k_q4_moe_lnord_w13_m1_1w<K_MOE, K_SH, false><<<ctas_1w, 256, 0, s>>>(
          W.w13_lno, W.w13_lut8, W.w13_lut_stride, W.w13_tau,
          sh_gu_lno, sh_gu_lut, sh_gu_tau, d_eid, ws.d_qx_in, ws.d_alpha_in, ws.d_gu_rot);
      k_q4_moe_lnord_swiglu_rot_m1<N_SLOTS, false><<<1, N_SLOTS * 32, 0, s>>>(
          ws.d_gu_rot, W.sg_out_g, W.sg_out_u, W.sg_in_w2, ws.d_qx_act, ws.d_alpha_act);
      k_q4_moe_lnord_w2_m1_1w<K_MOE, K_SH, false><<<ctas_1w, 256, 0, s>>>(
          W.w2_lno, W.w2_lut8, W.w2_lut_stride, W.w2_tau,
          sh_dn_lno, sh_dn_lut, sh_dn_tau, sh_g, d_eid, d_ew, ws.d_qx_act, ws.d_alpha_act, ws.d_pair_out);
      if (hc != nullptr) {
        k_q4_moe_lnord_combine_hc_norm<N_SLOTS, false><<<dim3(4, 1), 128, 0, s>>>(
            ws.d_pair_out, W.sg_out_w2, hc->H, hc->inj4, hc->next_w1p,
            hc->Hn_next, hc->Hn_h_next, hc->Hn_qx_next, hc->Hn_xsc_next, hc->eps);
      } else {
        k_q4_moe_lnord_combine_rot_out<false><<<1, 128, 0, s>>>(ws.d_pair_out, W.sg_out_w2, out_opt);
      }
    }
    return;
  }

  const int n_pairs = T * K_top;
  if (!pre_rotated_in) {
    k_q4_lnord_rot_in_a8<false><<<T, 128, 0, s>>>(x, W.sg_in_w13, ws.d_qx_in, ws.d_alpha_in);
  }
  if (n_pairs <= 512) {
    k_lno_group_small<<<1, 256, 0, s>>>(d_eid, n_pairs, ws.d_gcount, ws.d_gexp, ws.d_goff, ws.d_gpairs);
  } else {
    cudaMemsetAsync(ws.d_cnt, 0, 256 * sizeof(int32_t), s);
    k_lno_group_hist<<<(n_pairs + 255) / 256, 256, 0, s>>>(d_eid, n_pairs, ws.d_cnt);
    k_lno_group_scan<<<1, 256, 0, s>>>(ws.d_cnt, ws.d_gcount, ws.d_gexp, ws.d_goff, ws.d_wpos);
    k_lno_group_scatter<<<(n_pairs + 255) / 256, 256, 0, s>>>(d_eid, n_pairs, ws.d_wpos, ws.d_gpairs);
  }

  if (T <= 32) {
    const int n_slots_tot = T * N_SLOTS;
    k_q4_moe_lnord_grouped_persist<K_MOE, K_SH, false><<<510, 128, 0, s>>>(
        W.w13_lno, W.w13_lut8, W.w13_lut_stride, W.w13_tau,
        sh_gu_lno, sh_gu_lut, sh_gu_tau, nullptr, nullptr,
        ws.d_gcount, ws.d_gexp, ws.d_goff, ws.d_gpairs,
        ws.d_qx_in, ws.d_alpha_in, ws.d_gu_rot, T, K_top);
    k_q4_moe_lnord_swiglu_rot<false><<<(n_slots_tot + 3) / 4, 128, 0, s>>>(
        ws.d_gu_rot, W.sg_out_g, W.sg_out_u, W.sg_in_w2, ws.d_qx_act, ws.d_alpha_act, n_slots_tot);
    k_q4_moe_lnord_grouped_persist<K_MOE, K_SH, true><<<340, 256, 0, s>>>(
        W.w2_lno, W.w2_lut8, W.w2_lut_stride, W.w2_tau,
        sh_dn_lno, sh_dn_lut, sh_dn_tau, sh_g, d_ew,
        ws.d_gcount, ws.d_gexp, ws.d_goff, ws.d_gpairs,
        ws.d_qx_act, ws.d_alpha_act, ws.d_pair_out, T, K_top);
    if (hc != nullptr) {
      k_q4_moe_lnord_combine_hc_norm<N_SLOTS, false><<<dim3(4, T), 128, 0, s>>>(
          ws.d_pair_out, W.sg_out_w2, hc->H, hc->inj4, hc->next_w1p,
          hc->Hn_next, hc->Hn_h_next, hc->Hn_qx_next, hc->Hn_xsc_next, hc->eps);
    } else {
      k_q4_moe_lnord_combine_rot_out<false><<<T, 128, 0, s>>>(ws.d_pair_out, W.sg_out_w2, out_opt);
    }
    return;
  }

  // T > 32 (Long Prefill): MT=32 grouped TC GEMM for routed experts
  const int max_u = std::min(W.E, n_pairs);
  constexpr int UW = 4;
  k_q4_moe_lnord_grouped<K_MOE, 32, UW, false><<<dim3((2 * W.I / 16) / UW, max_u), UW * 32, 0, s>>>(
      W.w13_lno, W.w13_lut8, W.w13_lut_stride, W.w13_tau, nullptr,
      ws.d_gcount, ws.d_gexp, ws.d_goff, ws.d_gpairs,
      ws.d_qx_in, ws.d_alpha_in, ws.d_gu_rot, 2 * W.I, W.H, K_top);
  k_q4_moe_lnord_swiglu_rot<false><<<(n_pairs + 3) / 4, 128, 0, s>>>(
      ws.d_gu_rot, W.sg_out_g, W.sg_out_u, W.sg_in_w2, ws.d_qx_act, ws.d_alpha_act, n_pairs);
  k_q4_moe_lnord_grouped<K_MOE, 32, UW, true><<<dim3((W.H / 16) / UW, max_u), UW * 32, 0, s>>>(
      W.w2_lno, W.w2_lut8, W.w2_lut_stride, W.w2_tau, d_ew,
      ws.d_gcount, ws.d_gexp, ws.d_goff, ws.d_gpairs,
      ws.d_qx_act, ws.d_alpha_act, ws.d_pair_out, W.H, W.I, K_top);
  k_q4_moe_lnord_combine_rot_out<false><<<T, 128, 0, s>>>(ws.d_pair_out, W.sg_out_w2, out_opt);
}

}  // namespace

void launch_q4_lnord_pack_from_row(
    const uint32_t* d_row_words, int E, int N, int Kc, int K, uint4* d_lno_out, cudaStream_t s) {
  const long long total = static_cast<long long>(E) * (N / 16) * (Kc / 512) * 2 * 32;
  const unsigned nb = static_cast<unsigned>((total + 255) / 256);
  switch (K) {
    case 4: k_q4_lnord_pack_row<4><<<nb, 256, 0, s>>>(d_row_words, E, N, Kc, d_lno_out); break;
    case 6: k_q4_lnord_pack_row<6><<<nb, 256, 0, s>>>(d_row_words, E, N, Kc, d_lno_out); break;
    case 8: k_q4_lnord_pack_row<8><<<nb, 256, 0, s>>>(d_row_words, E, N, Kc, d_lno_out); break;
    default: throw std::runtime_error("launch_q4_lnord_pack_from_row: K must be 4, 6, or 8");
  }
}

void launch_q4_moe_lnord_fused9(
    const float* x, const uint32_t* d_eid, const float* d_ew,
    const Q4MoeLnordWeights& W, const Q4MoeLnordShared* sh_opt, const Q4MoeLnordHcDesc* hc_opt,
    float* out_opt, int T, int K_top, bool pre_rotated_in,
    Q4MoeLnordWorkspace& ws, cudaStream_t s) {
  if (W.H != 2048 || W.I != 512 || K_top != 8) {
    throw std::runtime_error("q4_moe_lnord requires Qwen4-35B-A3B shape H=2048, I=512, K_top=8");
  }
  if (T <= 0) return;
  const int k_sh = (sh_opt && sh_opt->enabled && T <= 32) ? sh_opt->K_sh : 0;
  const Q4MoeLnordShared* sh_use = (k_sh > 0) ? sh_opt : nullptr;
  const Q4MoeLnordHcDesc* hc_use = (T <= 32) ? hc_opt : nullptr;

  if (W.K == 8) {
    if (k_sh == 8)      dispatch_lnord_fused_pair<8, 8>(x, d_eid, d_ew, W, sh_use, hc_use, out_opt, T, K_top, pre_rotated_in, ws, s);
    else if (k_sh == 6) dispatch_lnord_fused_pair<8, 6>(x, d_eid, d_ew, W, sh_use, hc_use, out_opt, T, K_top, pre_rotated_in, ws, s);
    else                dispatch_lnord_fused_pair<8, 0>(x, d_eid, d_ew, W, nullptr, hc_use, out_opt, T, K_top, pre_rotated_in, ws, s);
  } else if (W.K == 6) {
    if (k_sh == 8)      dispatch_lnord_fused_pair<6, 8>(x, d_eid, d_ew, W, sh_use, hc_use, out_opt, T, K_top, pre_rotated_in, ws, s);
    else if (k_sh == 6) dispatch_lnord_fused_pair<6, 6>(x, d_eid, d_ew, W, sh_use, hc_use, out_opt, T, K_top, pre_rotated_in, ws, s);
    else                dispatch_lnord_fused_pair<6, 0>(x, d_eid, d_ew, W, nullptr, hc_use, out_opt, T, K_top, pre_rotated_in, ws, s);
  } else if (W.K == 4) {
    if (k_sh == 6)      dispatch_lnord_fused_pair<4, 6>(x, d_eid, d_ew, W, sh_use, hc_use, out_opt, T, K_top, pre_rotated_in, ws, s);
    else if (k_sh == 8) dispatch_lnord_fused_pair<4, 8>(x, d_eid, d_ew, W, sh_use, hc_use, out_opt, T, K_top, pre_rotated_in, ws, s);
    else                dispatch_lnord_fused_pair<4, 0>(x, d_eid, d_ew, W, nullptr, hc_use, out_opt, T, K_top, pre_rotated_in, ws, s);
  } else {
    throw std::runtime_error("launch_q4_moe_lnord_fused9: K must be 4, 6, or 8");
  }
}

void launch_q4_moe_lnord(
    const float* x, const uint32_t* d_eid, const float* d_ew,
    const Q4MoeLnordWeights& W, float* out, int T, int K_top,
    Q4MoeLnordWorkspace& ws, cudaStream_t s) {
  launch_q4_moe_lnord_fused9(x, d_eid, d_ew, W, nullptr, nullptr, out, T, K_top, false, ws, s);
}

}  // namespace yskn_q4
