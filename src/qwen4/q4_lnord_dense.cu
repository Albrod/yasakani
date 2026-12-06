// SPDX-License-Identifier: Apache-2.0
// YASAKANI Qwen4-35B-A3B Native LNORD Dense Core (K=4/6/8) + DT_LNORD_ROW Embed + DT_MXFP8 HC
#include "q4_lnord_dense.cuh"
#include "q4_quant_dev.cuh"
#ifndef Q4_IS_HIP
#if defined(__HIP_PLATFORM_AMD__) || defined(YSKN_HIP) || defined(__HIPCC__)
#define Q4_IS_HIP 1
#else
#define Q4_IS_HIP 0
#endif
#endif
#ifndef Q4_NO_PTX
#if Q4_IS_HIP || defined(YSKN_FORCE_AMD_SIM_PATH)
#define Q4_NO_PTX 1
#else
#define Q4_NO_PTX 0
#endif
#endif
#ifndef Q4_PORTABLE_BF16
#if Q4_IS_HIP || defined(YSKN_FORCE_SM70_PATH) || defined(YSKN_FORCE_AMD_SIM_PATH) || \
    (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800))
#define Q4_PORTABLE_BF16 1
#else
#define Q4_PORTABLE_BF16 0
#endif
#endif
#ifndef Q4_HAS_SM80
#if !Q4_NO_PTX && !defined(YSKN_FORCE_SM70_PATH) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
#define Q4_HAS_SM80 1
#else
#define Q4_HAS_SM80 0
#endif
#endif
#ifndef Q4_HAS_SM90
#if !Q4_NO_PTX && !defined(YSKN_FORCE_SM70_PATH) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
#define Q4_HAS_SM90 1
#else
#define Q4_HAS_SM90 0
#endif
#endif
#ifndef Q4_HAS_SM120
#if !Q4_NO_PTX && !defined(YSKN_FORCE_SM70_PATH) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
#define Q4_HAS_SM120 1
#else
#define Q4_HAS_SM120 0
#endif
#endif
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <type_traits>

namespace yskn_q4 {
namespace {

constexpr float LNO_D_K512 = 0.044194173824159216f;  // 1 / sqrt(512)

__device__ __forceinline__ uint4 lnod_ldl2ef_u4(const uint4* p) {
#if Q4_HAS_SM90
  uint4 r;
  asm volatile(
      "{\n\t"
      ".reg .b64 p;\n\t"
      "createpolicy.fractional.L2::evict_first.b64 p, 1.0;\n\t"
      "ld.global.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4], p;\n\t"
      "}"
      : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
#else
  return __ldg(p);
#endif
}

__device__ __forceinline__ uint4 lnod_ldl2pf_u4(const uint4* p) {
#if Q4_HAS_SM90
  return q4_ldl2pf_u4(p);
#else
  return __ldg(p);
#endif
}

__device__ __forceinline__ float lnod_ldca_f32(const float* p) {
#if !Q4_NO_PTX
  return q4_ldca_f32(p);
#else
  return *p;
#endif
}

__device__ __forceinline__ float4 lnod_ldca_f4(const float4* p) {
#if !Q4_NO_PTX
  return q4_ldca_f4(p);
#else
  return *p;
#endif
}

__device__ __forceinline__ uint4 lnod_ldca_u4(const uint4* p) {
#if !Q4_NO_PTX
  return q4_ldca_u4(p);
#else
  return *p;
#endif
}

__device__ __forceinline__ float lnod_ldcg_f32(const float* p) {
#if !Q4_NO_PTX
  return q4_ldcg_f32(p);
#elif Q4_IS_HIP
  return __hip_atomic_load(const_cast<float*>(p), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
  return __ldcg(p);
#endif
}

__device__ __forceinline__ float4 lnod_ldcg_f4(const float4* p) {
#if !Q4_NO_PTX
  return q4_ldcg_f4(p);
#elif Q4_IS_HIP
  const float* fp = reinterpret_cast<const float*>(p);
  return make_float4(
      __hip_atomic_load(const_cast<float*>(fp + 0), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT),
      __hip_atomic_load(const_cast<float*>(fp + 1), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT),
      __hip_atomic_load(const_cast<float*>(fp + 2), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT),
      __hip_atomic_load(const_cast<float*>(fp + 3), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
#else
  return __ldcg(p);
#endif
}

__device__ __forceinline__ void lnod_pdl_wait() {
#if Q4_HAS_SM90
  q4_pdl_wait();
#endif
}

__device__ __forceinline__ void lnod_pdl_trigger() {
#if Q4_HAS_SM90
  q4_pdl_trigger();
#endif
}

inline bool lnod_pdl_enabled(int domain_bit) {
#if Q4_IS_HIP || defined(YSKN_FORCE_SM70_PATH) || defined(YSKN_FORCE_AMD_SIM_PATH)
  (void)domain_bit;
  return false;
#else
  return q4_pdl_enabled(domain_bit);
#endif
}

template <int DomainBit = 0, typename KernelFn, typename... Args>
inline void lnod_launch_pdl(dim3 grid, dim3 block, size_t smem, cudaStream_t s, KernelFn fn, Args... args) {
#if Q4_IS_HIP || defined(YSKN_FORCE_SM70_PATH) || defined(YSKN_FORCE_AMD_SIM_PATH)
  fn<<<grid, block, smem, s>>>(args...);
#else
  q4_launch_pdl<DomainBit>(grid, block, smem, s, fn, args...);
#endif
}

__device__ __forceinline__ float4 lnod_fwht512_4w(
    float4 xv, float (&s_fwht)[4][128], int w, int lane) {
  float v0 = xv.x, v1 = xv.y, v2 = xv.z, v3 = xv.w;
  // Exact bit-order FWHT512: bit 0 -> bit 1 (in-reg) -> bits 2..6 (in-warp) -> bits 7..8 (SMEM contiguous float4)
  const float t0 = __fadd_rn(v0, v1), t1 = __fsub_rn(v0, v1);
  const float t2 = __fadd_rn(v2, v3), t3 = __fsub_rn(v2, v3);
  v0 = __fadd_rn(t0, t2); v2 = __fsub_rn(t0, t2);
  v1 = __fadd_rn(t1, t3); v3 = __fsub_rn(t1, t3);

  #pragma unroll
  for (int step = 1; step < 32; step <<= 1) {
    const float q0 = __shfl_xor_sync(0xffffffffu, v0, step);
    const float q1 = __shfl_xor_sync(0xffffffffu, v1, step);
    const float q2 = __shfl_xor_sync(0xffffffffu, v2, step);
    const float q3 = __shfl_xor_sync(0xffffffffu, v3, step);
    v0 = (lane & step) ? __fsub_rn(q0, v0) : __fadd_rn(v0, q0);
    v1 = (lane & step) ? __fsub_rn(q1, v1) : __fadd_rn(v1, q1);
    v2 = (lane & step) ? __fsub_rn(q2, v2) : __fadd_rn(v2, q2);
    v3 = (lane & step) ? __fsub_rn(q3, v3) : __fadd_rn(v3, q3);
  }
  reinterpret_cast<float4*>(s_fwht[w])[lane] = make_float4(v0, v1, v2, v3);
  __syncthreads();

  const float4 f0 = reinterpret_cast<const float4*>(s_fwht[0])[lane];
  const float4 f1 = reinterpret_cast<const float4*>(s_fwht[1])[lane];
  const float4 f2 = reinterpret_cast<const float4*>(s_fwht[2])[lane];
  const float4 f3 = reinterpret_cast<const float4*>(s_fwht[3])[lane];
  auto fwht78 = [&](float a0, float a1, float a2, float a3) -> float {
    const float lo = (w & 1) ? __fsub_rn(a0, a1) : __fadd_rn(a0, a1);
    const float hi = (w & 1) ? __fsub_rn(a2, a3) : __fadd_rn(a2, a3);
    return (w & 2) ? __fsub_rn(lo, hi) : __fadd_rn(lo, hi);
  };
  return make_float4(fwht78(f0.x, f1.x, f2.x, f3.x),
                     fwht78(f0.y, f1.y, f2.y, f3.y),
                     fwht78(f0.z, f1.z, f2.z, f3.z),
                     fwht78(f0.w, f1.w, f2.w, f3.w));
}

__device__ __forceinline__ float4 lnod_unpack_sg4(uint32_t sg4) {
  return make_float4(
      static_cast<float>(static_cast<int8_t>(sg4 & 0xFFu)),
      static_cast<float>(static_cast<int8_t>((sg4 >> 8) & 0xFFu)),
      static_cast<float>(static_cast<int8_t>((sg4 >> 16) & 0xFFu)),
      static_cast<float>(static_cast<int8_t>((sg4 >> 24) & 0xFFu)));
}

__device__ __forceinline__ float lnod_round_f16(float f) {
  return __half2float(__float2half_rn(f));
}

__device__ __forceinline__ void lnod_wfwht512(float (&x)[16]) {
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

template <int K>
__device__ __forceinline__ unsigned lnod_field(const unsigned* w, int i) {
  constexpr int FB = 4 * K;
  const int bit = FB * i, wi = bit >> 5, sh = bit & 31;
  unsigned v = w[wi] >> sh;
  if (sh + FB > 32) v |= w[wi + 1] << (32 - sh);
  if constexpr (FB >= 32) return v;
  else return v & ((1u << FB) - 1u);
}

template <bool N1 = false>
__device__ __forceinline__ void lnod_mma_s8(int* d, const unsigned* a, uint2 b) {
#if Q4_HAS_SM80
#if defined(YSKN_HIP_RDNA4)
  { int _d[4] = {d[0], d[1], d[2], d[3]}; const unsigned _a[4] = {a[0], a[1], a[2], a[3]}; yskn_hip::mma_s8s8_wmma(_d, _a, b.x, b.y); d[0] = _d[0]; d[1] = _d[1]; d[2] = _d[2]; d[3] = _d[3]; }
#else
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y));
#endif
#else
  const int tig = static_cast<int>(threadIdx.x) & 3;
  constexpr int kN = N1 ? 1 : 8;
  #pragma unroll
  for (int n = 0; n < kN; ++n) {
    const int src_b = (n << 2) | tig;
    const int bx = static_cast<int>(__shfl_sync(0xffffffffu, b.x, src_b));
    const int by = static_cast<int>(__shfl_sync(0xffffffffu, b.y, src_b));
    int p0 = __dp4a(static_cast<int>(a[0]), bx, __dp4a(static_cast<int>(a[2]), by, 0));
    int p1 = __dp4a(static_cast<int>(a[1]), bx, __dp4a(static_cast<int>(a[3]), by, 0));
    p0 += __shfl_xor_sync(0xffffffffu, p0, 1);
    p0 += __shfl_xor_sync(0xffffffffu, p0, 2);
    p1 += __shfl_xor_sync(0xffffffffu, p1, 1);
    p1 += __shfl_xor_sync(0xffffffffu, p1, 2);
    if (tig == (n >> 1)) {
      if ((n & 1) == 0) { d[0] += p0; d[2] += p1; }
      else              { d[1] += p0; d[3] += p1; }
    }
  }
#endif
}

__global__ void k_f16_to_tau(const uint16_t* __restrict__ sc, float gamma, float* __restrict__ tau, size_t n) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    tau[i] = __half2float(__ushort_as_half(sc[i])) * gamma;
  }
}

// Decode 1 sequence of 256 weights (128 steps x 2 weights) from row_words[4*K] into FP32 array `out[256]`
// Executed by a single lane for 2 sequences -> actually 1 warp per 512-block: lane 0 decodes seq0/seq1 into SMEM,
// then all 32 lanes run in-warp FWHT-512! (Only 256 steps total = ~1 us!)
template <int K>
__global__ void k_lnord_embed_broadcast(
    const uint32_t* __restrict__ row_words, const uint16_t* __restrict__ sc_f16,
    const uint16_t* __restrict__ lut_f16, const int8_t* __restrict__ sg_in,
    const int32_t* d_ids, float* __restrict__ d_H) {
  __shared__ float s_buf[512];
  const int g = blockIdx.x;     // 0..3 (4 blocks of 512 = 2048)
  const int t = blockIdx.y;
  const int lane = threadIdx.x; // 0..31
  const int id = d_ids[t];
  const float row_sc = __half2float(__ushort_as_half(__ldg(sc_f16 + id)));

  // Lanes 0 and 1 decode the two 256-weight sequences (ks = 2*g, 2*g+1) in parallel!
  if (lane < 2) {
    constexpr int wps = 4 * K;
    const int ks = 2 * g + lane;
    const uint32_t* seqp = row_words + (size_t(id) * 8 + ks) * wps;
    unsigned st = 0u;
    const unsigned kmask = (1u << K) - 1u;
    for (int j = 0; j < 128; ++j) {
      const int bit = j * K;
      const int wi = bit >> 5;
      const int sh = bit & 31;
      unsigned sym = seqp[wi] >> sh;
      if (sh + K > 32) sym |= seqp[wi + 1] << (32 - sh);
      sym &= kmask;
      st = ((st >> K) | (sym << (12 - K))) & 0xFFFu;
      const uint16_t h0 = __ldg(lut_f16 + st * 2 + 0);
      const uint16_t h1 = __ldg(lut_f16 + st * 2 + 1);
      s_buf[lane * 256 + 2 * j + 0] = __half2float(__ushort_as_half(h0)) * row_sc;
      s_buf[lane * 256 + 2 * j + 1] = __half2float(__ushort_as_half(h1)) * row_sc;
    }
  }
  __syncthreads();

  // Apply inv-H512 (W = M @ H512 @ D_in) in-warp!
  float v[16];
  #pragma unroll
  for (int i = 0; i < 16; ++i) v[i] = s_buf[lane + 32 * i];
  lnod_wfwht512(v);
  const int8_t* sp = sg_in + g * 512;
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int c = g * 512 + lane + 32 * i;
    const float val = __fmul_rn(__fmul_rn(v[i], LNO_D_K512), float(__ldg(sp + lane + 32 * i)));
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
      d_H[(size_t(t) * 4 + s) * 2048 + c] = val;
    }
  }
}

// Generic Input H512 Rotation + INT8 Group-512 Quantize for ANY Kc = G * 512
__global__ void __launch_bounds__(128) k_lnord_rot_in_gen(
    const float* x, const int8_t* __restrict__ sg_in,
    int8_t* __restrict__ qx, float* __restrict__ alpha, int Kc) {
  const int G = Kc >> 9;
  const int g = blockIdx.x * 4 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const int t = blockIdx.y;
  if (g >= G) return;

  const float* xp = x + size_t(t) * Kc + size_t(g) * 512;
  const int8_t* sp = sg_in + size_t(g) * 512;
  float v[16];
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int c = lane + 32 * i;
    v[i] = __fmul_rn(lnod_ldca_f32(xp + c), float(__ldg(sp + c)));
  }
  lnod_wfwht512(v);
  unsigned mx = 0u;
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    v[i] = lnod_round_f16(__fmul_rn(v[i], LNO_D_K512));
    mx = max(mx, __float_as_uint(fabsf(v[i])));
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  const float al = __fdiv_rn(__uint_as_float(mx), 127.0f);
  if (lane == 0) alpha[size_t(t) * G + g] = al;
  int8_t* dst = qx + size_t(t) * Kc + size_t(g) * 512;
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    const float r = (al > 0.0f) ? __fdiv_rn(v[i], al) : 0.0f;
    int q = __float2int_rn(r);
    q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
    dst[lane + 32 * i] = static_cast<int8_t>(q);
  }
}

// Generic Output inv-H512 In-Place (4-Warp Cooperative float4 BIT-EXACT FWHT512 + full Blackwell PDL!)
//   Grid: dim3(G_out, T), Block: 128 thr (4 warps = 1 H512 block -> 4x fewer LSU ops & shuffles!)
template <bool UsePDL>
__global__ void __launch_bounds__(128, 8) k_lnord_rot_out_inplace(
    float* y, const int8_t* __restrict__ sg_out, int N) {
  __shared__ __align__(16) float s_fwht[4][128];
  const int g    = static_cast<int>(blockIdx.x);
  const int t    = static_cast<int>(blockIdx.y);
  const int tid  = threadIdx.x;
  const int w    = tid >> 5;
  const int lane = tid & 31;

  const uint32_t sg4 = __ldg(reinterpret_cast<const uint32_t*>(sg_out + size_t(g) * 512) + tid);
  const float4 sgv = lnod_unpack_sg4(sg4);
  if constexpr (UsePDL) lnod_pdl_wait();

  float4* yp4 = reinterpret_cast<float4*>(y + size_t(t) * N + size_t(g) * 512);
  const float4 v = lnod_fwht512_4w(lnod_ldca_f4(yp4 + tid), s_fwht, w, lane);
  if constexpr (UsePDL) lnod_pdl_trigger();
  yp4[tid] = make_float4(
      __fmul_rn(__fmul_rn(v.x, LNO_D_K512), sgv.x),
      __fmul_rn(__fmul_rn(v.y, LNO_D_K512), sgv.y),
      __fmul_rn(__fmul_rn(v.z, LNO_D_K512), sgv.z),
      __fmul_rn(__fmul_rn(v.w, LNO_D_K512), sgv.w));
}

// Fused 88-CTA PDL Kernel (T=1): CTAs 0..23 = 4-warp float4 rot_out(qkvz[12288]), CTAs 24..87 = BF16 gdn.ab[64, 2048]!
//   Runs gdn.ab 100% concurrently with qkvz rot_out in 1 single wave on 170 SMs!
template <bool UsePDL>
__global__ void __launch_bounds__(128, 6) k_lnord_rot_out_gdn_ab(
    float* qkvz, const int8_t* __restrict__ sg_out_12288,
    const uint16_t* __restrict__ w_ab_bf16, const float* x_2048, float* __restrict__ ab_out) {
  __shared__ __align__(16) float s_fwht[4][128];
  const int bid  = static_cast<int>(blockIdx.x);
  const int t    = static_cast<int>(blockIdx.y);
  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  if (bid < 24) {
    const int g = bid;  // 0..23
    const uint32_t sg4 = __ldg(reinterpret_cast<const uint32_t*>(sg_out_12288 + size_t(g) * 512) + tid);
    const float4 sgv = lnod_unpack_sg4(sg4);
    if constexpr (UsePDL) lnod_pdl_wait();

    float4* yp4 = reinterpret_cast<float4*>(qkvz + size_t(t) * 12288 + size_t(g) * 512);
    const float4 v = lnod_fwht512_4w(lnod_ldca_f4(yp4 + tid), s_fwht, warp, lane);
    if constexpr (UsePDL) lnod_pdl_trigger();
    yp4[tid] = make_float4(
        __fmul_rn(__fmul_rn(v.x, LNO_D_K512), sgv.x),
        __fmul_rn(__fmul_rn(v.y, LNO_D_K512), sgv.y),
        __fmul_rn(__fmul_rn(v.z, LNO_D_K512), sgv.z),
        __fmul_rn(__fmul_rn(v.w, LNO_D_K512), sgv.w));
    return;
  }

  // CTAs 24..87 = 64 rows of gdn.ab [64, 2048] BF16 (x_2048 was written 2 kernels ago by HC_up!)
  const int row = bid - 24;
  const uint4* wp = reinterpret_cast<const uint4*>(w_ab_bf16 + size_t(row) * 2048);
  const uint4 w0 = lnod_ldl2ef_u4(wp + tid);
  const uint4 w1 = lnod_ldl2ef_u4(wp + tid + 128);
  const float4* xp = reinterpret_cast<const float4*>(x_2048 + size_t(t) * 2048);
  auto dot8 = [](uint4 wv, float4 x0, float4 x1) {
    return __uint_as_float(wv.x << 16) * x0.x + __uint_as_float(wv.x & 0xFFFF0000u) * x0.y +
           __uint_as_float(wv.y << 16) * x0.z + __uint_as_float(wv.y & 0xFFFF0000u) * x0.w +
           __uint_as_float(wv.z << 16) * x1.x + __uint_as_float(wv.z & 0xFFFF0000u) * x1.y +
           __uint_as_float(wv.w << 16) * x1.z + __uint_as_float(wv.w & 0xFFFF0000u) * x1.w;
  };
  float acc = dot8(w0, UsePDL ? lnod_ldcg_f4(xp + 2 * tid) : lnod_ldca_f4(xp + 2 * tid),
                       UsePDL ? lnod_ldcg_f4(xp + 2 * tid + 1) : lnod_ldca_f4(xp + 2 * tid + 1)) +
              dot8(w1, UsePDL ? lnod_ldcg_f4(xp + 2 * (tid + 128)) : lnod_ldca_f4(xp + 2 * (tid + 128)),
                       UsePDL ? lnod_ldcg_f4(xp + 2 * (tid + 128) + 1) : lnod_ldca_f4(xp + 2 * (tid + 128) + 1));
  acc = q4_warp_sum(acc);
  if (lane == 0) s_fwht[warp][0] = acc;
  __syncthreads();
  if (tid == 0) ab_out[size_t(t) * 64 + row] = s_fwht[0][0] + s_fwht[1][0] + s_fwht[2][0] + s_fwht[3][0];
  if constexpr (UsePDL) lnod_pdl_trigger();
}

// Shared 1x-read 8-token-reuse FP32-exact BF16 row helper for gdn.ab [64, 2048] (100% bit-exact with T=1!)
//   - 64 CTAs (1 CTA/row) x 128 thr: loads 2 uint4s (16 BF16 weights)/thread ONCE into registers, reuses across T<=8!
template <bool UsePDL>
__device__ __forceinline__ void lnod_gdn_ab_row_reuse_m8(
    const uint16_t* __restrict__ w_ab_bf16, const float* x_2048, float* __restrict__ ab_out,
    int row, int T, float (&s_red)[4][8]) {
  const int tid  = threadIdx.x;  // 0..127
  const int warp = tid >> 5;     // 0..3
  const int lane = tid & 31;     // 0..31
  const uint4* wp = reinterpret_cast<const uint4*>(w_ab_bf16 + size_t(row) * 2048);
  const uint4 w0 = lnod_ldl2ef_u4(wp + tid);
  const uint4 w1 = lnod_ldl2ef_u4(wp + tid + 128);
  // Unpack all 16 BF16 weights to FP32 ONCE before T<=8 loop (eliminates 112 shift/mask ops/thr, 0-ULP exact!)
  const float w00 = __uint_as_float(w0.x << 16), w01 = __uint_as_float(w0.x & 0xFFFF0000u);
  const float w02 = __uint_as_float(w0.y << 16), w03 = __uint_as_float(w0.y & 0xFFFF0000u);
  const float w04 = __uint_as_float(w0.z << 16), w05 = __uint_as_float(w0.z & 0xFFFF0000u);
  const float w06 = __uint_as_float(w0.w << 16), w07 = __uint_as_float(w0.w & 0xFFFF0000u);
  const float w10 = __uint_as_float(w1.x << 16), w11 = __uint_as_float(w1.x & 0xFFFF0000u);
  const float w12 = __uint_as_float(w1.y << 16), w13 = __uint_as_float(w1.y & 0xFFFF0000u);
  const float w14 = __uint_as_float(w1.z << 16), w15 = __uint_as_float(w1.z & 0xFFFF0000u);
  const float w16 = __uint_as_float(w1.w << 16), w17 = __uint_as_float(w1.w & 0xFFFF0000u);
  #pragma unroll
  for (int t = 0; t < 8; ++t) {
    if (t < T) {
      const float4* xp = reinterpret_cast<const float4*>(x_2048 + size_t(t) * 2048);
      // x_2048 was written 2 kernels ago by HC_pre -> coherent L1-cached q4_ldca_f4 avoids 4 MB L2 thrash!
      const float4 x0 = lnod_ldca_f4(xp + 2 * tid);
      const float4 x1 = lnod_ldca_f4(xp + 2 * tid + 1);
      const float4 x2 = lnod_ldca_f4(xp + 2 * (tid + 128));
      const float4 x3 = lnod_ldca_f4(xp + 2 * (tid + 128) + 1);
      const float d0 = w00 * x0.x + w01 * x0.y + w02 * x0.z + w03 * x0.w +
                       w04 * x1.x + w05 * x1.y + w06 * x1.z + w07 * x1.w;
      const float d1 = w10 * x2.x + w11 * x2.y + w12 * x2.z + w13 * x2.w +
                       w14 * x3.x + w15 * x3.y + w16 * x3.z + w17 * x3.w;
      float acc = q4_warp_sum(d0 + d1);
      if (lane == 0) s_red[warp][t] = acc;
    }
  }
  __syncthreads();
  if (tid < T) {
    ab_out[size_t(tid) * 64 + row] = s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid];
  }
}

// Fused M=2..8 PDL Kernel: CTAs 0..12*T-1 = 4-warp float4 rot_out(qkvz[T,12288]) (2 H512/CTA -> 96+64=160 CTAs = 1 wave!),
//                          CTAs 12*T..12*T+63 = 64-CTA 1x-read FP32-exact gdn.ab!
template <bool UsePDL>
__global__ void __launch_bounds__(128, 8) k_lnord_rot_out_gdn_ab_reuse_m8(
    float* qkvz, const int8_t* __restrict__ sg_out_12288,
    const uint16_t* __restrict__ w_ab_bf16, const float* x_2048, float* __restrict__ ab_out, int T) {
  __shared__ __align__(16) union {
    float fwht[4][128];
    float red[4][8];
  } sm;
  const int bid   = static_cast<int>(blockIdx.x);
  const int n_rot = 12 * T;

  if (bid < n_rot) {
    const int t    = bid / 12;
    const int b12  = bid - t * 12;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g0   = b12 * 2;
    const int g1   = g0 + 1;
    // Prefetch BOTH H512 blocks' int8 signs (2x uint32_t) BEFORE PDL wait!
    const float4 sg0 = lnod_unpack_sg4(__ldg(reinterpret_cast<const uint32_t*>(sg_out_12288 + size_t(g0) * 512) + tid));
    const float4 sg1 = lnod_unpack_sg4(__ldg(reinterpret_cast<const uint32_t*>(sg_out_12288 + size_t(g1) * 512) + tid));
    if constexpr (UsePDL) lnod_pdl_wait();

    float4* yp0 = reinterpret_cast<float4*>(qkvz + size_t(t) * 12288 + size_t(g0) * 512);
    float4* yp1 = reinterpret_cast<float4*>(qkvz + size_t(t) * 12288 + size_t(g1) * 512);
    const float4 x1 = lnod_ldca_f4(yp1 + tid);
    const float4 v0 = lnod_fwht512_4w(lnod_ldca_f4(yp0 + tid), sm.fwht, warp, lane);
    yp0[tid] = make_float4(
        __fmul_rn(__fmul_rn(v0.x, LNO_D_K512), sg0.x),
        __fmul_rn(__fmul_rn(v0.y, LNO_D_K512), sg0.y),
        __fmul_rn(__fmul_rn(v0.z, LNO_D_K512), sg0.z),
        __fmul_rn(__fmul_rn(v0.w, LNO_D_K512), sg0.w));
    __syncthreads();
    const float4 v1 = lnod_fwht512_4w(x1, sm.fwht, warp, lane);
    if constexpr (UsePDL) lnod_pdl_trigger();
    yp1[tid] = make_float4(
        __fmul_rn(__fmul_rn(v1.x, LNO_D_K512), sg1.x),
        __fmul_rn(__fmul_rn(v1.y, LNO_D_K512), sg1.y),
        __fmul_rn(__fmul_rn(v1.z, LNO_D_K512), sg1.z),
        __fmul_rn(__fmul_rn(v1.w, LNO_D_K512), sg1.w));
    return;
  }

  // CTAs 12*T .. 12*T+63: compute gdn.ab BEFORE q4_pdl_wait() (x_2048 already ready from HC_pre!),
  // then wait for gdn.qkvz before firing q4_pdl_trigger() so gdn.conv never races ahead of gdn.qkvz!
  lnod_gdn_ab_row_reuse_m8<UsePDL>(w_ab_bf16, x_2048, ab_out, bid - n_rot, T, sm.red);
  if constexpr (UsePDL) {
    lnod_pdl_wait();
    lnod_pdl_trigger();
  }
}

// Standalone 64-CTA 1x-read 8-token-reuse FP32-exact gdn.ab [64, 2048] for T=2..8 (p1_max32 & non-LNORD!)
template <bool UsePDL>
__global__ void __launch_bounds__(128, 8) k_gdn_ab_bf16_reuse_m8(
    const uint16_t* __restrict__ w_ab_bf16, const float* x_2048, float* __restrict__ ab_out, int T) {
  __shared__ float s_red[4][8];
  lnod_gdn_ab_row_reuse_m8<UsePDL>(w_ab_bf16, x_2048, ab_out, static_cast<int>(blockIdx.x), T, s_red);
  if constexpr (UsePDL) {
    lnod_pdl_wait();
    lnod_pdl_trigger();
  }
}

// Fused 512-Thread float4 (Zero GPU Spin Barrier!) H512 rot_out(y_rot[T, 2048]) + HC_combine + Next HC_norm (+ Zero-SMEM Q8)!
//   Grid: dim3(4 streams, T), Block: 512 thr (16 warps = 4 H512 blocks x 4 warps/block)
//   - 4x fewer LSU ops (LDG.128/STG.128/STG.64), 4x fewer shuffles, REG cut 96 -> ~44, EARLY q4_pdl_trigger() after rsqrtf()!
template <bool NeedQ8, bool UsePDL>
__global__ void __launch_bounds__(512, 2) k_lnord_rot_out_hc_combine_norm(
    const float* y_rot, const int8_t* __restrict__ sg_out,
    float* H, const float* inj4, const float* __restrict__ next_w1p,
    float* __restrict__ Hn_next, __half* __restrict__ Hn_h_next,
    int32_t* __restrict__ Hn_qx_next, float* __restrict__ Hn_xsc_next, float eps) {
  __shared__ __align__(16) float s_fwht[4][4][128];  // 8 KiB
  __shared__ float s_ss[16];
  const int s     = static_cast<int>(blockIdx.x);   // 0..3 stream
  const int t     = static_cast<int>(blockIdx.y);
  const int tid   = threadIdx.x;                    // 0..511 (512 * float4 = 2048 floats!)
  const int warp  = tid >> 5;                       // 0..15
  const int g     = tid >> 7;                       // 0..3 H512 block
  const int w     = warp & 3;                       // 0..3 warp inside H512 block g
  const int lane  = tid & 31;                       // 0..31
  const size_t base4 = (size_t(t) * 4 + s) * 512;

  // Prefetch static sg_out (u32) & next_w1p (float4) + L2-coherent H (float4) & inj4 BEFORE PDL wait!
  const uint32_t sg4 = __ldg(reinterpret_cast<const uint32_t*>(sg_out) + tid);
  const float4 sgv   = lnod_unpack_sg4(sg4);
  float4* h4         = reinterpret_cast<float4*>(H) + base4;
  float4 hv          = UsePDL ? lnod_ldcg_f4(h4 + tid) : lnod_ldca_f4(h4 + tid);
  const float alpha  = UsePDL ? lnod_ldcg_f32(inj4 + size_t(t) * 4 + s) : lnod_ldca_f32(inj4 + size_t(t) * 4 + s);
  const float4 wv    = next_w1p ? __ldg(reinterpret_cast<const float4*>(next_w1p + size_t(s) * 2048) + tid)
                                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

  if constexpr (UsePDL) lnod_pdl_wait();

  const float4 y_in = lnod_ldca_f4(reinterpret_cast<const float4*>(y_rot + size_t(t) * 2048) + tid);
  const float4 v    = lnod_fwht512_4w(y_in, s_fwht[g], w, lane);

  hv.x = fmaf(alpha, __fmul_rn(__fmul_rn(v.x, LNO_D_K512), sgv.x), hv.x);
  hv.y = fmaf(alpha, __fmul_rn(__fmul_rn(v.y, LNO_D_K512), sgv.y), hv.y);
  hv.z = fmaf(alpha, __fmul_rn(__fmul_rn(v.z, LNO_D_K512), sgv.z), hv.z);
  hv.w = fmaf(alpha, __fmul_rn(__fmul_rn(v.w, LNO_D_K512), sgv.w), hv.w);
  h4[tid] = hv;

  if (!Hn_next) {
    if constexpr (UsePDL) lnod_pdl_trigger();
    return;
  }

  // 0-ULP BIT-EXACT RMSNorm sum-of-squares matching v0.6.4 (reuses already-allocated s_fwht SMEM, ~20 ns!)
  __syncthreads();
  reinterpret_cast<float4*>(s_fwht[g][w])[lane] = hv;
  __syncthreads();
  if (w == 0) {
    const float* sh = &s_fwht[g][0][0];
    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      const float x = sh[lane + 32 * i];
      ss = fmaf(x, x, ss);
    }
    ss = q4_warp_sum(ss);
    if (lane == 0) s_ss[g] = ss;
  }
  __syncthreads();
  const float tot = s_ss[0] + s_ss[1] + s_ss[2] + s_ss[3];
  const float r = rsqrtf(tot * (1.0f / 2048.0f) + eps);
  // Early PDL trigger so next HC_pre launches & prefetches Wd/W_inj concurrently with Hn stores!
  if constexpr (UsePDL) lnod_pdl_trigger();

  const float4 hn = make_float4(hv.x * r * wv.x, hv.y * r * wv.y, hv.z * r * wv.z, hv.w * r * wv.w);
  reinterpret_cast<float4*>(Hn_next)[base4 + tid] = hn;
  if (Hn_h_next) {
    const __half2 h0 = __float22half2_rn(make_float2(hn.x, hn.y));
    const __half2 h1 = __float22half2_rn(make_float2(hn.z, hn.w));
    uint2 pk;
    memcpy(&pk.x, &h0, 4);
    memcpy(&pk.y, &h1, 4);
    reinterpret_cast<uint2*>(Hn_h_next)[base4 + tid] = pk;
  }
  if constexpr (NeedQ8) {
    const int sub   = lane >> 3;
    const int slane = lane & 7;
    float am = fmaxf(fmaxf(fabsf(hn.x), fabsf(hn.y)), fmaxf(fabsf(hn.z), fabsf(hn.w)));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    const float sc  = am * (1.0f / 127.0f);
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    const uint32_t q0 = uint32_t(max(-127, min(127, __float2int_rn(hn.x * inv)))) & 0xFFu;
    const uint32_t q1 = uint32_t(max(-127, min(127, __float2int_rn(hn.y * inv)))) & 0xFFu;
    const uint32_t q2 = uint32_t(max(-127, min(127, __float2int_rn(hn.z * inv)))) & 0xFFu;
    const uint32_t q3 = uint32_t(max(-127, min(127, __float2int_rn(hn.w * inv)))) & 0xFFu;
    int32_t* dst_qx = Hn_qx_next + (size_t(t) * 4 + s) * 512;
    float* dst_xsc  = Hn_xsc_next + (size_t(t) * 4 + s) * 64;
    dst_qx[tid] = int32_t(q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
    if (slane == 0) dst_xsc[warp * 4 + sub] = sc;
  }
}

// Fused 1-Warp Shared Expert Middle Stage: rot_out(sh_gu[T, 1024]) + SwiGLU + rot_in_a8(sh_down)!
//   Replaces rot_out_inplace + shared_swiglu + rot_in_gen (3 kernels -> 1 kernel, saves 80 launches/tok!)
template <bool UsePDL>
__global__ void __launch_bounds__(32) k_lnord_sh_gu_swiglu_rotin(
    const float* sh_gu_rot, const int8_t* __restrict__ sg_out_gu,
    const int8_t* __restrict__ sg_in_down,
    int8_t* __restrict__ d_qx_act, float* __restrict__ d_al_act) {
  const int t = blockIdx.x;
  const int lane = threadIdx.x;
  float sg_g[16], sg_u[16], sg_in[16];
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int c = lane + 32 * i;
    sg_g[i] = sg_out_gu ? float(__ldg(sg_out_gu + c)) : 1.0f;
    sg_u[i] = sg_out_gu ? float(__ldg(sg_out_gu + 512 + c)) : 1.0f;
    sg_in[i] = float(__ldg(sg_in_down + c));
  }
  if constexpr (UsePDL) lnod_pdl_wait();

  const float* gp = sh_gu_rot + size_t(t) * 1024;
  const float* up = gp + 512;
  float g[16], u[16];
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int c = lane + 32 * i;
    g[i] = lnod_ldca_f32(gp + c);
    u[i] = lnod_ldca_f32(up + c);
  }
  if (sg_out_gu) {
    lnod_wfwht512(g);
    lnod_wfwht512(u);
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      g[i] = __fmul_rn(__fmul_rn(g[i], LNO_D_K512), sg_g[i]);
      u[i] = __fmul_rn(__fmul_rn(u[i], LNO_D_K512), sg_u[i]);
    }
  }
  float a[16];
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    const float sv = __fdiv_rn(g[i], __fadd_rn(1.0f, expf(-g[i])));
    a[i] = __fmul_rn(__fmul_rn(sv, u[i]), sg_in[i]);
  }
  lnod_wfwht512(a);
  unsigned mx = 0u;
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    a[i] = lnod_round_f16(__fmul_rn(a[i], LNO_D_K512));
    mx = max(mx, __float_as_uint(fabsf(a[i])));
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  const float al = __fdiv_rn(__uint_as_float(mx), 127.0f);
  if (lane == 0) d_al_act[t] = al;
  int8_t* dst = d_qx_act + size_t(t) * 512;
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    const float r = (al > 0.0f) ? __fdiv_rn(a[i], al) : 0.0f;
    int q = __float2int_rn(r);
    q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
    dst[lane + 32 * i] = static_cast<int8_t>(q);
  }
  if constexpr (UsePDL) lnod_pdl_trigger();
}

// Fused 4-Warp Shared Expert Epilogue: rot_out(sh_out_rot[T, 2048]) + moe_out += sh_g[t] * sh_out!
//   Replaces rot_out_inplace + shared_gate_add_pre (2 kernels -> 1 kernel, saves 40 launches/tok!)
template <bool UsePDL>
__global__ void __launch_bounds__(128) k_lnord_sh_down_rotout_gate_add(
    const float* sh_out_rot, const int8_t* __restrict__ sg_out_down,
    const float* sh_g, float* __restrict__ moe_out) {
  const int t = blockIdx.x;
  const int g = threadIdx.x >> 5;  // 0..3
  const int lane = threadIdx.x & 31;
  const int8_t* sp = sg_out_down ? (sg_out_down + g * 512) : nullptr;
  float sgv[16];
  #pragma unroll
  for (int i = 0; i < 16; ++i) sgv[i] = sp ? float(__ldg(sp + lane + 32 * i)) : 1.0f;
  const float gate = UsePDL ? lnod_ldcg_f32(sh_g + t) : lnod_ldca_f32(sh_g + t);
  if constexpr (UsePDL) lnod_pdl_wait();

  const float* yp = sh_out_rot + size_t(t) * 2048 + g * 512;
  float v[16];
  #pragma unroll
  for (int i = 0; i < 16; ++i) v[i] = lnod_ldca_f32(yp + lane + 32 * i);
  if (sp) {
    lnod_wfwht512(v);
    #pragma unroll
    for (int i = 0; i < 16; ++i) v[i] = __fmul_rn(__fmul_rn(v[i], LNO_D_K512), sgv[i]);
  }
  float* dst = moe_out + size_t(t) * 2048 + g * 512;
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int c = lane + 32 * i;
    dst[c] = fmaf(gate, v[i], lnod_ldca_f32(dst + c));
  }
  if constexpr (UsePDL) lnod_pdl_trigger();
}

// Dense LNORD INT8 TC GEMV (T == 1) & Batched GEMM (MT = 8 tokens/tile -> 8x weight reuse!)
template <int K, int MT, int UW>
__global__ void __launch_bounds__(UW * 32, 6) k_lnord_dense_tc(
    const uint4* __restrict__ lno, const uint16_t* __restrict__ lut8, const float* __restrict__ tau,
    const int8_t* qx, const float* alpha, float* __restrict__ out,
    int N, int Kc, int T, bool add_direct) {
  constexpr int NU = K / 2;
  constexpr int T_C = 12 - K;
  constexpr int TS = 3 * K - 12;
  constexpr unsigned PM = (1u << (2 * K)) - 1u;
  constexpr unsigned TM = (1u << T_C) - 1u;

  __shared__ uint16_t s_lut[4096];
  for (int i = threadIdx.x; i < 512; i += UW * 32) {
    reinterpret_cast<uint4*>(s_lut)[i] = __ldg(reinterpret_cast<const uint4*>(lut8) + i);
  }
  __syncthreads();

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int gi = lane >> 2;
  const int tig = lane & 3;
  const int ntiles = N >> 4;
  const int tile = blockIdx.x * UW + warp;
  const int t0 = blockIdx.y * MT;
  if (tile >= ntiles || t0 >= T) return;
  const int mt = min(MT, T - t0);

  const int G = Kc >> 9;
  const int nblk = G * 2;
  const uint4* sp = lno + size_t(tile) * nblk * (NU * 32) + lane;
  const int src = (lane & ~3) | ((tig + 3) & 3);

  uint4 nx[NU];
  #pragma unroll
  for (int u = 0; u < NU; ++u) nx[u] = lnod_ldl2pf_u4(sp + 32 * u);

  float pacc0[MT], pacc2[MT];
  #pragma unroll
  for (int m = 0; m < MT; ++m) { pacc0[m] = 0.0f; pacc2[m] = 0.0f; }

  int d[4] = {0, 0, 0, 0};

  auto pair_a = [&](unsigned p, unsigned q) -> unsigned {
    const unsigned W = q | (p << T_C);
    return static_cast<unsigned>(s_lut[W & 0xFFFu]) |
           (static_cast<unsigned>(s_lut[(W >> K) & 0xFFFu]) << 16);
  };

  for (int bi = 0; bi < nblk; ++bi) {
    const int g = bi >> 1;
    const int blk = bi & 1;
    unsigned w[4 * NU];
    #pragma unroll
    for (int u = 0; u < NU; ++u) {
      w[4 * u + 0] = nx[u].x; w[4 * u + 1] = nx[u].y;
      w[4 * u + 2] = nx[u].z; w[4 * u + 3] = nx[u].w;
    }
    if (bi + 1 < nblk) {
      const uint4* sp_nxt = sp + size_t(bi + 1) * (NU * 32);
      #pragma unroll
      for (int u = 0; u < NU; ++u) nx[u] = lnod_ldl2pf_u4(sp_nxt + 32 * u);
    }

    const unsigned carry_e = (w[K - 1] >> (32 - T_C)) | ((w[2 * K - 1] >> (32 - T_C)) << T_C);
    const unsigned nbv = __shfl_sync(0xffffffffu, carry_e, src);
    unsigned q0 = tig ? (nbv & TM) : 0u;
    unsigned q1 = tig ? (nbv >> T_C) : 0u;

    if constexpr (MT == 1) {
      const uint4* xp = (gi == 0) ? reinterpret_cast<const uint4*>(
          qx + size_t(t0) * Kc + size_t(g) * 512 + blk * 256 + 64 * tig) : nullptr;
      uint4 xb = make_uint4(0u, 0u, 0u, 0u);
      #pragma unroll
      for (int m = 0; m < 8; ++m) {
        const unsigned f0 = lnod_field<K>(w, m);
        const unsigned f1 = lnod_field<K>(w + K, m);
        const unsigned p10 = f0 & PM, p20 = f0 >> (2 * K);
        const unsigned p11 = f1 & PM, p21 = f1 >> (2 * K);
        unsigned A[4];
        A[0] = pair_a(p10, q0);
        A[2] = pair_a(p20, p10 >> TS);
        A[1] = pair_a(p11, q1);
        A[3] = pair_a(p21, p11 >> TS);
        q0 = p20 >> TS; q1 = p21 >> TS;
        if ((m & 1) == 0) xb = xp ? lnod_ldca_u4(xp + (m >> 1)) : make_uint4(0u, 0u, 0u, 0u);
        lnod_mma_s8<true>(d, A, (m & 1) ? make_uint2(xb.z, xb.w) : make_uint2(xb.x, xb.y));
      }
      if (blk == 1) {
        if (tig == 0) {
          const float a0 = lnod_ldca_f32(alpha + size_t(t0) * G + g);
          pacc0[0] = __fadd_rn(pacc0[0], __fmul_rn(a0, static_cast<float>(d[0])));
          pacc2[0] = __fadd_rn(pacc2[0], __fmul_rn(a0, static_cast<float>(d[2])));
        }
        d[0] = d[1] = d[2] = d[3] = 0;
      }
    } else {
      // MT == 8: single m16n8k32 computes ALL 8 tokens in ONE Tensor Core instruction!
      // B matrix has 8 columns = tokens t0 + (gi) (each lane with gi=0..7 loads token t0 + gi!)
      const bool tok_ok = (gi < mt);
      const uint4* xp = tok_ok ? reinterpret_cast<const uint4*>(
          qx + size_t(t0 + gi) * Kc + size_t(g) * 512 + blk * 256 + 64 * tig) : nullptr;
      uint4 xb = make_uint4(0u, 0u, 0u, 0u);
      #pragma unroll
      for (int m = 0; m < 8; ++m) {
        const unsigned f0 = lnod_field<K>(w, m);
        const unsigned f1 = lnod_field<K>(w + K, m);
        const unsigned p10 = f0 & PM, p20 = f0 >> (2 * K);
        const unsigned p11 = f1 & PM, p21 = f1 >> (2 * K);
        unsigned A[4];
        A[0] = pair_a(p10, q0);
        A[2] = pair_a(p20, p10 >> TS);
        A[1] = pair_a(p11, q1);
        A[3] = pair_a(p21, p11 >> TS);
        q0 = p20 >> TS; q1 = p21 >> TS;
        if ((m & 1) == 0) xb = xp ? lnod_ldca_u4(xp + (m >> 1)) : make_uint4(0u, 0u, 0u, 0u);
        lnod_mma_s8<false>(d, A, (m & 1) ? make_uint2(xb.z, xb.w) : make_uint2(xb.x, xb.y));
      }
      if (blk == 1) {
        // In m16n8k32 C-fragment: lane (gi, tig) holds rows (gi, gi+8) for columns (2*tig, 2*tig+1)!
        const int c0 = 2 * tig;
        const int c1 = c0 + 1;
        if (c0 < mt) {
          const float a0 = lnod_ldca_f32(alpha + size_t(t0 + c0) * G + g);
          pacc0[0] = __fadd_rn(pacc0[0], __fmul_rn(a0, static_cast<float>(d[0])));
          pacc2[0] = __fadd_rn(pacc2[0], __fmul_rn(a0, static_cast<float>(d[2])));
        }
        if (c1 < mt) {
          const float a1 = lnod_ldca_f32(alpha + size_t(t0 + c1) * G + g);
          pacc0[1] = __fadd_rn(pacc0[1], __fmul_rn(a1, static_cast<float>(d[1])));
          pacc2[1] = __fadd_rn(pacc2[1], __fmul_rn(a1, static_cast<float>(d[3])));
        }
        d[0] = d[1] = d[2] = d[3] = 0;
      }
    }
  }

  const int n0 = tile * 16 + gi;
  const int n1 = n0 + 8;
  const float s0 = __ldg(tau + n0);
  const float s1 = __ldg(tau + n1);
  if constexpr (MT == 1) {
    if (tig == 0) {
      const float v0 = __fmul_rn(pacc0[0], s0);
      const float v1 = __fmul_rn(pacc2[0], s1);
      float* dst = out + size_t(t0) * N;
      dst[n0] = add_direct ? (dst[n0] + v0) : v0;
      dst[n1] = add_direct ? (dst[n1] + v1) : v1;
    }
  } else {
    const int c0 = 2 * tig;
    const int c1 = c0 + 1;
    if (c0 < mt) {
      const float v0 = __fmul_rn(pacc0[0], s0);
      const float v1 = __fmul_rn(pacc2[0], s1);
      float* dst = out + size_t(t0 + c0) * N;
      dst[n0] = add_direct ? (dst[n0] + v0) : v0;
      dst[n1] = add_direct ? (dst[n1] + v1) : v1;
    }
    if (c1 < mt) {
      const float v0 = __fmul_rn(pacc0[1], s0);
      const float v1 = __fmul_rn(pacc2[1], s1);
      float* dst = out + size_t(t0 + c1) * N;
      dst[n0] = add_direct ? (dst[n0] + v0) : v0;
      dst[n1] = add_direct ? (dst[n1] + v1) : v1;
    }
  }
}

// Round 4 Prefill Dense LNORD INT8 TC GEMM (MT=32 or MT=64 tokens/CTA -> 4x-8x weight & s_lut reuse!)
//   - Bank-conflict-free XOR-swizzled `uint2 s_qx_u2[MT][32]` (0 padding, 0 bank conflicts on LDS.64!)
//   - s_lut[4096] (8 KiB) copied ONCE per CTA across all MT tokens x 64 output rows!
template <int K, int MT, int UW>
__global__ void __launch_bounds__(UW * 32, MT >= 64 ? 3 : 4) k_lnord_dense_tc_prefill(
    const uint4* __restrict__ lno, const uint16_t* __restrict__ lut8, const float* __restrict__ tau,
    const int8_t* __restrict__ qx, const float* __restrict__ alpha, float* __restrict__ out,
    int N, int Kc, int T, bool add_direct) {
  constexpr int NU  = K / 2;
  constexpr int T_C = 12 - K;
  constexpr int TS  = 3 * K - 12;
  constexpr unsigned PM = (1u << (2 * K)) - 1u;
  constexpr unsigned TM = (1u << T_C) - 1u;
  constexpr int NB  = MT / 8;

  __shared__ __align__(16) uint16_t s_lut[4096];
  __shared__ __align__(16) uint2    s_qx_u2[MT][32];
  __shared__ float                  s_alpha[MT];

  const int t0 = static_cast<int>(blockIdx.y) * MT;
  if (t0 >= T) return;
  const int mt = min(MT, T - t0);

  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gi   = lane >> 2;
  const int tig  = lane & 3;
  const int c0   = 2 * tig;

  for (int i = tid; i < 512; i += UW * 32) {
    reinterpret_cast<uint4*>(s_lut)[i] = __ldg(reinterpret_cast<const uint4*>(lut8) + i);
  }
  __syncthreads();

  const int ntiles = N >> 4;
  const int tile   = static_cast<int>(blockIdx.x) * UW + warp;
  const bool tile_ok = (tile < ntiles);
  const int G      = Kc >> 9;
  const int nblk   = G * 2;
  const int qx_u4_stride = Kc >> 4;
  const uint4* qx_u4 = reinterpret_cast<const uint4*>(qx);
  const uint4* sp    = lno + size_t(tile_ok ? tile : 0) * nblk * (NU * 32) + lane;
  const int src      = (lane & ~3) | ((tig + 3) & 3);

  float pacc[NB][4];
  int   d[NB][4];
  #pragma unroll
  for (int nb = 0; nb < NB; ++nb) {
    pacc[nb][0] = pacc[nb][1] = pacc[nb][2] = pacc[nb][3] = 0.0f;
    d[nb][0] = d[nb][1] = d[nb][2] = d[nb][3] = 0;
  }

  auto pair_a = [&](unsigned p, unsigned q) -> unsigned {
    const unsigned W = q | (p << T_C);
    return static_cast<unsigned>(s_lut[W & 0xFFFu]) |
           (static_cast<unsigned>(s_lut[(W >> K) & 0xFFFu]) << 16);
  };

  for (int bi = 0; bi < nblk; ++bi) {
    const int g   = bi >> 1;
    const int blk = bi & 1;

    // Cooperatively stage MT x 256B qx into bank-conflict-free s_qx_u2[MT][32]
    #pragma unroll
    for (int i = tid; i < MT * 16; i += UW * 32) {
      const int tok     = i >> 4;
      const int q_orig  = i & 15;
      const int tig_src = q_orig >> 2;
      const int mh_src  = q_orig & 3;
      const int swz     = (tok & 3) << 2;
      const uint4 v = (tok < mt)
          ? lnod_ldca_u4(qx_u4 + size_t(t0 + tok) * qx_u4_stride + size_t(bi) * 16 + q_orig)
          : make_uint4(0u, 0u, 0u, 0u);
      const int u2_lo = ((2 * mh_src + 0) << 2) | tig_src;
      const int u2_hi = ((2 * mh_src + 1) << 2) | tig_src;
      s_qx_u2[tok][u2_lo ^ swz] = make_uint2(v.x, v.y);
      s_qx_u2[tok][u2_hi ^ swz] = make_uint2(v.z, v.w);
    }
    if (blk == 1 && tid < MT) {
      s_alpha[tid] = (tid < mt) ? lnod_ldca_f32(alpha + size_t(t0 + tid) * G + g) : 0.0f;
    }
    __syncthreads();

    if (tile_ok) {
      const uint4* sp_cur = sp + size_t(bi) * (NU * 32);
      unsigned w[4 * NU];
      #pragma unroll
      for (int u = 0; u < NU; ++u) {
        const uint4 v = lnod_ldl2pf_u4(sp_cur + 32 * u);
        w[4 * u + 0] = v.x; w[4 * u + 1] = v.y;
        w[4 * u + 2] = v.z; w[4 * u + 3] = v.w;
      }

      const unsigned carry_e = (w[K - 1] >> (32 - T_C)) | ((w[2 * K - 1] >> (32 - T_C)) << T_C);
      const unsigned nbv = __shfl_sync(0xffffffffu, carry_e, src);
      unsigned q0 = tig ? (nbv & TM) : 0u;
      unsigned q1 = tig ? (nbv >> T_C) : 0u;

      const int swz_g = (gi & 3) << 2;
      #pragma unroll
      for (int m = 0; m < 8; ++m) {
        const unsigned f0  = lnod_field<K>(w, m);
        const unsigned f1  = lnod_field<K>(w + K, m);
        const unsigned p10 = f0 & PM, p20 = f0 >> (2 * K);
        const unsigned p11 = f1 & PM, p21 = f1 >> (2 * K);
        unsigned A[4];
        A[0] = pair_a(p10, q0);
        A[2] = pair_a(p20, p10 >> TS);
        A[1] = pair_a(p11, q1);
        A[3] = pair_a(p21, p11 >> TS);
        q0 = p20 >> TS; q1 = p21 >> TS;

        const int u2_idx = ((m << 2) | tig) ^ swz_g;
        #pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
          lnod_mma_s8(d[nb], A, s_qx_u2[nb * 8 + gi][u2_idx]);
        }
      }

      if (blk == 1) {
        #pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
          const int p0 = 8 * nb + c0;
          const int p1 = p0 + 1;
          if (p0 < mt) {
            const float a0 = s_alpha[p0];
            pacc[nb][0] = __fadd_rn(pacc[nb][0], __fmul_rn(a0, static_cast<float>(d[nb][0])));
            pacc[nb][2] = __fadd_rn(pacc[nb][2], __fmul_rn(a0, static_cast<float>(d[nb][2])));
          }
          if (p1 < mt) {
            const float a1 = s_alpha[p1];
            pacc[nb][1] = __fadd_rn(pacc[nb][1], __fmul_rn(a1, static_cast<float>(d[nb][1])));
            pacc[nb][3] = __fadd_rn(pacc[nb][3], __fmul_rn(a1, static_cast<float>(d[nb][3])));
          }
          d[nb][0] = d[nb][1] = d[nb][2] = d[nb][3] = 0;
        }
      }
    }
    __syncthreads();
  }

  if (tile_ok) {
    const int n0 = tile * 16 + gi;
    const int n1 = n0 + 8;
    const float s0 = __ldg(tau + n0);
    const float s1 = __ldg(tau + n1);
    #pragma unroll
    for (int nb = 0; nb < NB; ++nb) {
      const int p0 = 8 * nb + c0;
      const int p1 = p0 + 1;
      if (p0 < mt) {
        const float v0 = __fmul_rn(pacc[nb][0], s0);
        const float v1 = __fmul_rn(pacc[nb][2], s1);
        float* dst = out + size_t(t0 + p0) * N;
        dst[n0] = add_direct ? (dst[n0] + v0) : v0;
        dst[n1] = add_direct ? (dst[n1] + v1) : v1;
      }
      if (p1 < mt) {
        const float v0 = __fmul_rn(pacc[nb][1], s0);
        const float v1 = __fmul_rn(pacc[nb][3], s1);
        float* dst = out + size_t(t0 + p1) * N;
        dst[n0] = add_direct ? (dst[n0] + v0) : v0;
        dst[n1] = add_direct ? (dst[n1] + v1) : v1;
      }
    }
  }
}

// ---- Optional DT_MXFP8 (E4M3FN + UE8M0 per 32) HC Kernels ----
__device__ __forceinline__ float ue8m0_to_f32(uint8_t e) {
  return __uint_as_float((e == 0u) ? 0x00400000u : (uint32_t(e) << 23));
}

__device__ __forceinline__ float mxfp8_dot32(uint4 wa, uint4 wb, uint8_t e, const float* x32) {
  const float sc = ue8m0_to_f32(e);
  uint32_t words[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
  float acc = 0.0f;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    const uint32_t w = words[i];
    acc += q4_e4m3_f32(uint8_t(w & 0xFFu)) * x32[4 * i + 0];
    acc += q4_e4m3_f32(uint8_t((w >> 8) & 0xFFu)) * x32[4 * i + 1];
    acc += q4_e4m3_f32(uint8_t((w >> 16) & 0xFFu)) * x32[4 * i + 2];
    acc += q4_e4m3_f32(uint8_t((w >> 24) & 0xFFu)) * x32[4 * i + 3];
  }
  return acc * sc;
}

__global__ void __launch_bounds__(128) k_hc_down_inj_mxfp8(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ E,
    const uint16_t* __restrict__ W_inj, const float* Hn,
    float* __restrict__ lo_out, __half* __restrict__ lo_h_out, float* __restrict__ inj_out) {
  __shared__ float s_red[4];
  const int t = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const float* Hn_row = Hn + size_t(t) * 8192;

  if (blockIdx.x >= 256) {
    const int r = blockIdx.x - 256;
    const uint4* wp = reinterpret_cast<const uint4*>(W_inj + size_t(r) * 8192);
    const float4* xp = reinterpret_cast<const float4*>(Hn_row);
    float acc = 0.0f;
    for (int i = tid; i < 1024; i += 128) {
      const uint4 wv = lnod_ldl2pf_u4(wp + i);
      const float4 x0 = lnod_ldca_f4(xp + 2 * i + 0);
      const float4 x1 = lnod_ldca_f4(xp + 2 * i + 1);
      acc += __uint_as_float(wv.x << 16) * x0.x + __uint_as_float(wv.x & 0xFFFF0000u) * x0.y +
             __uint_as_float(wv.y << 16) * x0.z + __uint_as_float(wv.y & 0xFFFF0000u) * x0.w +
             __uint_as_float(wv.z << 16) * x1.x + __uint_as_float(wv.z & 0xFFFF0000u) * x1.y +
             __uint_as_float(wv.w << 16) * x1.z + __uint_as_float(wv.w & 0xFFFF0000u) * x1.w;
    }
    acc = q4_warp_sum(acc);
    if (lane == 0) s_red[warp] = acc;
    __syncthreads();
    if (tid == 0) {
      const float v = (s_red[0] + s_red[1] + s_red[2] + s_red[3]) * 0.25f;
      inj_out[size_t(t) * 4 + r] = 2.0f / (1.0f + expf(-v));
    }
    return;
  }

  const int row = blockIdx.x;
  const int b0 = warp * 32 + lane;
  const int b1 = b0 + 128;
  const uint4* wp = reinterpret_cast<const uint4*>(W + size_t(row) * 8192);
  const uint8_t* ep = E + size_t(row) * 256;
  float acc = mxfp8_dot32(lnod_ldl2pf_u4(wp + b0 * 2 + 0), lnod_ldl2pf_u4(wp + b0 * 2 + 1), __ldg(ep + b0), Hn_row + b0 * 32) +
              mxfp8_dot32(lnod_ldl2pf_u4(wp + b1 * 2 + 0), lnod_ldl2pf_u4(wp + b1 * 2 + 1), __ldg(ep + b1), Hn_row + b1 * 32);
  acc = q4_warp_sum(acc);
  if (lane == 0) s_red[warp] = acc;
  __syncthreads();
  if (tid == 0) {
    const float v = (s_red[0] + s_red[1] + s_red[2] + s_red[3]) * 0.25f;
    const float act = v / (1.0f + expf(-v));
    lo_out[size_t(t) * 256 + row] = act;
    if (lo_h_out) lo_h_out[size_t(t) * 256 + row] = __float2half_rn(act);
  }
}

__global__ void __launch_bounds__(128) k_hc_up_mix_mean_mxfp8(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ E,
    const float* Hn, const float* lo256, float* __restrict__ x_out, __half* __restrict__ x_h_out) {
  __shared__ float s_lo[256];
  const int t = blockIdx.y;
  const int tid = threadIdx.x;
  s_lo[tid] = lo256[size_t(t) * 256 + tid];
  s_lo[tid + 128] = lo256[size_t(t) * 256 + tid + 128];
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int c = blockIdx.x * 4 + warp;
  const int stream = lane >> 3;
  const int sub = lane & 7;
  const int row = stream * 2048 + c;
  const uint4* wp = reinterpret_cast<const uint4*>(W + size_t(row) * 256);
  float val = mxfp8_dot32(lnod_ldl2pf_u4(wp + sub * 2 + 0), lnod_ldl2pf_u4(wp + sub * 2 + 1),
                          __ldg(E + size_t(row) * 8 + sub), s_lo + sub * 32);
  val += __shfl_xor_sync(0xffffffffu, val, 4);
  val += __shfl_xor_sync(0xffffffffu, val, 2);
  val += __shfl_xor_sync(0xffffffffu, val, 1);
  float term = (sub == 0) ? ((1.0f / (1.0f + expf(-val))) * lnod_ldca_f32(Hn + (size_t(t) * 4 + stream) * 2048 + c)) : 0.0f;
  term += __shfl_xor_sync(0xffffffffu, term, 16);
  term += __shfl_xor_sync(0xffffffffu, term, 8);
  if (lane == 0) {
    const float o = term * 0.25f;
    x_out[size_t(t) * 2048 + c] = o;
    if (x_h_out) x_h_out[size_t(t) * 2048 + c] = __float2half_rn(o);
  }
}

__global__ void k_qsa_concat_qkv_idx(const float* __restrict__ qkv, const float* __restrict__ idx,
                                     float* __restrict__ out, int T) {
  const int c4 = blockIdx.x * blockDim.x + threadIdx.x;  // 0..2463 (9856 / 4 = 2464)
  const int t = blockIdx.y;
  if (c4 >= 2464 || t >= T) return;
  float4 v;
  if (c4 < 2304) {
    v = reinterpret_cast<const float4*>(qkv + size_t(t) * 9216)[c4];
  } else {
    v = reinterpret_cast<const float4*>(idx + size_t(t) * 640)[c4 - 2304];
  }
  reinterpret_cast<float4*>(out + size_t(t) * 9856)[c4] = v;
}

}  // namespace

void launch_q4_f16_to_tau(const uint16_t* sc_f16, float gamma_K, float* tau_out,
                          size_t count, cudaStream_t s) {
  const int blks = static_cast<int>((count + 255) / 256);
  k_f16_to_tau<<<blks, 256, 0, s>>>(sc_f16, gamma_K, tau_out, count);
}

void launch_q4_lnord_embed_broadcast(
    const uint32_t* row_words, const uint16_t* sc_f16, const uint16_t* lut_f16,
    const int8_t* sg_in_2048, int K,
    const int32_t* d_ids, float* d_H, int T, cudaStream_t s) {
  if (K == 4) k_lnord_embed_broadcast<4><<<dim3(4, T), 32, 0, s>>>(row_words, sc_f16, lut_f16, sg_in_2048, d_ids, d_H);
  else if (K == 6) k_lnord_embed_broadcast<6><<<dim3(4, T), 32, 0, s>>>(row_words, sc_f16, lut_f16, sg_in_2048, d_ids, d_H);
  else if (K == 8) k_lnord_embed_broadcast<8><<<dim3(4, T), 32, 0, s>>>(row_words, sc_f16, lut_f16, sg_in_2048, d_ids, d_H);
  else throw std::runtime_error("Unsupported LNORD embed K");
}

void launch_q4_lnord_dense_linear_prepped(
    const uint4* lno, const uint16_t* lut8, const float* tau,
    const int8_t* sg_out_opt, int K,
    const int8_t* d_qx, const float* d_alpha, float* y, int N, int Kc, int T,
    bool add, cudaStream_t s) {
  const int ntiles = N >> 4;
  constexpr int UW = 4;
  const bool add_direct = add && (sg_out_opt == nullptr);
  if (T == 1) {
    const dim3 g((ntiles + UW - 1) / UW, 1);
    if (K == 4) k_lnord_dense_tc<4, 1, UW><<<g, UW * 32, 0, s>>>(lno, lut8, tau, d_qx, d_alpha, y, N, Kc, 1, add_direct);
    else if (K == 6) k_lnord_dense_tc<6, 1, UW><<<g, UW * 32, 0, s>>>(lno, lut8, tau, d_qx, d_alpha, y, N, Kc, 1, add_direct);
    else if (K == 8) k_lnord_dense_tc<8, 1, UW><<<g, UW * 32, 0, s>>>(lno, lut8, tau, d_qx, d_alpha, y, N, Kc, 1, add_direct);
    else throw std::runtime_error("Unsupported LNORD K");
  } else if (T >= 64 && N >= 2048) {
    const dim3 g((ntiles + UW - 1) / UW, (T + 63) / 64);
    if (K == 4) k_lnord_dense_tc_prefill<4, 64, UW><<<g, UW * 32, 0, s>>>(lno, lut8, tau, d_qx, d_alpha, y, N, Kc, T, add_direct);
    else if (K == 6) k_lnord_dense_tc_prefill<6, 64, UW><<<g, UW * 32, 0, s>>>(lno, lut8, tau, d_qx, d_alpha, y, N, Kc, T, add_direct);
    else if (K == 8) k_lnord_dense_tc_prefill<8, 64, UW><<<g, UW * 32, 0, s>>>(lno, lut8, tau, d_qx, d_alpha, y, N, Kc, T, add_direct);
    else throw std::runtime_error("Unsupported LNORD K");
  } else if (T >= 16) {
    const dim3 g((ntiles + UW - 1) / UW, (T + 31) / 32);
    if (K == 4) k_lnord_dense_tc_prefill<4, 32, UW><<<g, UW * 32, 0, s>>>(lno, lut8, tau, d_qx, d_alpha, y, N, Kc, T, add_direct);
    else if (K == 6) k_lnord_dense_tc_prefill<6, 32, UW><<<g, UW * 32, 0, s>>>(lno, lut8, tau, d_qx, d_alpha, y, N, Kc, T, add_direct);
    else if (K == 8) k_lnord_dense_tc_prefill<8, 32, UW><<<g, UW * 32, 0, s>>>(lno, lut8, tau, d_qx, d_alpha, y, N, Kc, T, add_direct);
    else throw std::runtime_error("Unsupported LNORD K");
  } else {
    const dim3 g((ntiles + UW - 1) / UW, (T + 7) / 8);
    if (K == 4) k_lnord_dense_tc<4, 8, UW><<<g, UW * 32, 0, s>>>(lno, lut8, tau, d_qx, d_alpha, y, N, Kc, T, add_direct);
    else if (K == 6) k_lnord_dense_tc<6, 8, UW><<<g, UW * 32, 0, s>>>(lno, lut8, tau, d_qx, d_alpha, y, N, Kc, T, add_direct);
    else if (K == 8) k_lnord_dense_tc<8, 8, UW><<<g, UW * 32, 0, s>>>(lno, lut8, tau, d_qx, d_alpha, y, N, Kc, T, add_direct);
    else throw std::runtime_error("Unsupported LNORD K");
  }
  if (sg_out_opt != nullptr) {
    const int G_out = N >> 9;
    k_lnord_rot_out_inplace<false><<<dim3(G_out, T), 128, 0, s>>>(y, sg_out_opt, N);
  }
}

void launch_q4_lnord_dense_linear(
    const uint4* lno, const uint16_t* lut8, const float* tau,
    const int8_t* sg_in, const int8_t* sg_out_opt, int K,
    const float* x, float* y, int N, int Kc, int T,
    int8_t* d_qx_tmp, float* d_alpha_tmp, bool add, cudaStream_t s) {
  const int G_in = Kc >> 9;
  k_lnord_rot_in_gen<<<dim3((G_in + 3) / 4, T), 128, 0, s>>>(x, sg_in, d_qx_tmp, d_alpha_tmp, Kc);
  launch_q4_lnord_dense_linear_prepped(lno, lut8, tau, sg_out_opt, K, d_qx_tmp, d_alpha_tmp, y, N, Kc, T, add, s);
}

void launch_q4_lnord_rot_out_inplace(
    float* y, const int8_t* sg_out, int N, int T, cudaStream_t s) {
  if (!sg_out) return;
  const int G_out = N >> 9;
  if (T <= 8 && lnod_pdl_enabled(8)) {
    lnod_launch_pdl<8>(dim3(G_out, T), dim3(128), 0, s, k_lnord_rot_out_inplace<true>, y, sg_out, N);
  } else {
    k_lnord_rot_out_inplace<false><<<dim3(G_out, T), 128, 0, s>>>(y, sg_out, N);
  }
}

void launch_q4_lnord_rot_out_gdn_ab(
    float* qkvz_12288, const int8_t* sg_out_12288,
    const uint16_t* w_ab_bf16, const float* x_2048, float* ab_out_64,
    int T, cudaStream_t s) {
  if (T >= 2 && T <= 8) {
    const int n_ctas = 12 * T + 64;
    if (lnod_pdl_enabled(8)) {
      lnod_launch_pdl<8>(dim3(n_ctas), dim3(128), 0, s, k_lnord_rot_out_gdn_ab_reuse_m8<true>,
                         qkvz_12288, sg_out_12288, w_ab_bf16, x_2048, ab_out_64, T);
    } else {
      k_lnord_rot_out_gdn_ab_reuse_m8<false><<<n_ctas, 128, 0, s>>>(
          qkvz_12288, sg_out_12288, w_ab_bf16, x_2048, ab_out_64, T);
    }
  } else if (T == 1 && lnod_pdl_enabled(8)) {
    lnod_launch_pdl<8>(dim3(88, 1), dim3(128), 0, s, k_lnord_rot_out_gdn_ab<true>,
                       qkvz_12288, sg_out_12288, w_ab_bf16, x_2048, ab_out_64);
  } else {
    k_lnord_rot_out_gdn_ab<false><<<dim3(88, T), 128, 0, s>>>(
        qkvz_12288, sg_out_12288, w_ab_bf16, x_2048, ab_out_64);
  }
}

void launch_q4_gdn_ab_bf16_tc_m8(
    const uint16_t* w_ab_bf16, const float* x_2048, float* ab_out_64,
    int T, cudaStream_t s) {
  if (T <= 8 && lnod_pdl_enabled(8)) {
    lnod_launch_pdl<8>(dim3(64), dim3(128), 0, s, k_gdn_ab_bf16_reuse_m8<true>, w_ab_bf16, x_2048, ab_out_64, T);
  } else {
    k_gdn_ab_bf16_reuse_m8<false><<<64, 128, 0, s>>>(w_ab_bf16, x_2048, ab_out_64, T);
  }
}

void launch_q4_lnord_rot_out_hc_combine_norm(
    const float* y_rot, const int8_t* sg_out,
    float* H, const float* inj4, const float* next_w1p,
    float* Hn_next, __half* Hn_h_next, int32_t* Hn_qx_next, float* Hn_xsc_next,
    int T, float eps, cudaStream_t s) {
  const bool need_q8 = (Hn_qx_next != nullptr && Hn_xsc_next != nullptr);
  const bool use_pdl = (T <= 8 && lnod_pdl_enabled(1));
  if (need_q8) {
    if (use_pdl) {
      lnod_launch_pdl<1>(dim3(4, T), dim3(512), 0, s, k_lnord_rot_out_hc_combine_norm<true, true>,
                         y_rot, sg_out, H, inj4, next_w1p, Hn_next, Hn_h_next, Hn_qx_next, Hn_xsc_next, eps);
    } else {
      k_lnord_rot_out_hc_combine_norm<true, false><<<dim3(4, T), 512, 0, s>>>(
          y_rot, sg_out, H, inj4, next_w1p, Hn_next, Hn_h_next, Hn_qx_next, Hn_xsc_next, eps);
    }
  } else {
    if (use_pdl) {
      lnod_launch_pdl<1>(dim3(4, T), dim3(512), 0, s, k_lnord_rot_out_hc_combine_norm<false, true>,
                         y_rot, sg_out, H, inj4, next_w1p, Hn_next, Hn_h_next, Hn_qx_next, Hn_xsc_next, eps);
    } else {
      k_lnord_rot_out_hc_combine_norm<false, false><<<dim3(4, T), 512, 0, s>>>(
          y_rot, sg_out, H, inj4, next_w1p, Hn_next, Hn_h_next, Hn_qx_next, Hn_xsc_next, eps);
    }
  }
}

void launch_q4_lnord_sh_gu_swiglu_rotin(
    const float* sh_gu_rot, const int8_t* sg_out_gu_1024, const int8_t* sg_in_down_512,
    int8_t* d_qx_act, float* d_al_act, int T, cudaStream_t s) {
  if (T == 1 && lnod_pdl_enabled(16)) {
    lnod_launch_pdl<16>(dim3(1), dim3(32), 0, s, k_lnord_sh_gu_swiglu_rotin<true>,
                        sh_gu_rot, sg_out_gu_1024, sg_in_down_512, d_qx_act, d_al_act);
  } else {
    k_lnord_sh_gu_swiglu_rotin<false><<<T, 32, 0, s>>>(
        sh_gu_rot, sg_out_gu_1024, sg_in_down_512, d_qx_act, d_al_act);
  }
}

void launch_q4_lnord_sh_down_rotout_gate_add(
    const float* sh_out_rot, const int8_t* sg_out_down_2048,
    const float* sh_g, float* moe_out, int T, cudaStream_t s) {
  if (T == 1 && lnod_pdl_enabled(16)) {
    lnod_launch_pdl<16>(dim3(1), dim3(128), 0, s, k_lnord_sh_down_rotout_gate_add<true>,
                        sh_out_rot, sg_out_down_2048, sh_g, moe_out);
  } else {
    k_lnord_sh_down_rotout_gate_add<false><<<T, 128, 0, s>>>(
        sh_out_rot, sg_out_down_2048, sh_g, moe_out);
  }
}

void launch_q4_hc_down_inj_mxfp8(
    const uint8_t* w_e4m3, const uint8_t* s_ue8m0, const uint16_t* w_inj_bf16_opt,
    const float* Hn, float* lo_out, __half* lo_h_out, float* inj_out_opt, int T, cudaStream_t s) {
  const int gx = 256 + (w_inj_bf16_opt ? 4 : 0);
  k_hc_down_inj_mxfp8<<<dim3(gx, T), 128, 0, s>>>(w_e4m3, s_ue8m0, w_inj_bf16_opt, Hn, lo_out, lo_h_out, inj_out_opt);
}

void launch_q4_hc_up_mix_mean_mxfp8(
    const uint8_t* w_e4m3, const uint8_t* s_ue8m0, const float* Hn, const float* lo256,
    float* x_out, __half* x_h_out, int T, cudaStream_t s) {
  k_hc_up_mix_mean_mxfp8<<<dim3(512, T), 128, 0, s>>>(w_e4m3, s_ue8m0, Hn, lo256, x_out, x_h_out);
}

void launch_q4_qsa_concat_qkv_idx(const float* qkv_9216, const float* idx_640,
                                  float* out_9856, int T, cudaStream_t s) {
  k_qsa_concat_qkv_idx<<<dim3((2464 + 255) / 256, T), 256, 0, s>>>(qkv_9216, idx_640, out_9856, T);
}

}  // namespace yskn_q4
