// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KVX-Gosset Tensor Core Attention Kernel for YASAKANI
// ============================================================================
// q35_atx_kvx.cu -- Warp-Split Double-Buffered Tensor Core Attention (`vsp`)
//                   for KVX-Gosset (136 B/vec & 104 B/vec) with Full `omega`-Tree
//                   (`WITH_WK` / `atx_pv_anc_kvx`), XOR-Swizzled `STS.128` E8
//                   Unpack, PDL Overlap & 1..64-Row Bit-Exact Width Invariance.
// ============================================================================

#include "pdl.cuh"
#include "q35.hpp"
#include "gpu_caps.hpp"
#include "volta_compat.cuh"
#include "prefill_mode.hpp"
#include "yasakani_kvx.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <mma.h>
#if defined(YSKN_HIP_RDNA4)
#include "hip/rdna4/rdna4_helpers.cuh"
#endif
#include <cmath>
#include <stdexcept>
#include <type_traits>

namespace yskn {

using namespace yskn_kvx;

namespace {

constexpr int   KVX_ATX_KT    = 32;
constexpr int   KVX_VSP_TL    = 256; // XOR-swizzled 256-bf16 row stride -> 0 bank conflicts!
constexpr float KVX_ATX_LOG2E = 1.4426950408889634f;

template <int RB>
constexpr size_t kvx_vsp_smem_bytes() {
  return (size_t)2 * 2 * KVX_ATX_KT * KVX_VSP_TL * sizeof(uint16_t) +
         (size_t)2 * KVX_ATX_KT * RB +
         (size_t)2 * KVX_ATX_KT * 4 * sizeof(uint16_t);
}

__device__ __forceinline__ void kvx_atx_mma_bf16(float* c, const unsigned* a, unsigned b0, unsigned b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  (void)c; (void)a; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ void kvx_ldm4(unsigned* r, const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const unsigned s = (unsigned)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
#else
  (void)p; r[0] = r[1] = r[2] = r[3] = 0u;
#endif
}

__device__ __forceinline__ void kvx_ldm4t(unsigned* r, const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const unsigned s = (unsigned)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
#else
  (void)p; r[0] = r[1] = r[2] = r[3] = 0u;
#endif
}

__device__ __forceinline__ void kvx_cp16(void* smem, const void* gmem) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
               :: "r"((unsigned)__cvta_generic_to_shared(smem)), "l"(gmem));
#else
  *reinterpret_cast<uint4*>(smem) = *reinterpret_cast<const uint4*>(gmem);
#endif
}

__device__ __forceinline__ void kvx_cp8(void* smem, const void* gmem) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n"
               :: "r"((unsigned)__cvta_generic_to_shared(smem)), "l"(gmem));
#else
  *reinterpret_cast<uint2*>(smem) = *reinterpret_cast<const uint2*>(gmem);
#endif
}

__device__ __forceinline__ void kvx_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;\n" ::);
#endif
}
template <int N>
__device__ __forceinline__ void kvx_waitn() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#endif
}

__device__ __forceinline__ unsigned kvx_pack_bf16x2(float lo, float hi) {
  return yskn_f2bf2_rne(lo, hi);
}

__device__ __forceinline__ float kvx_bf_lo(unsigned w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float kvx_bf_hi(unsigned w) { return __uint_as_float(w & 0xffff0000u); }

// Fast 8-dim E8 group -> `uint4` (8 x bf16, scale-fused) register decoder!
// 2,048 independent E8 tasks per tile -> all 128..384 CTA threads stay 100% utilized!
__device__ __forceinline__ uint4 kvx_decode_chunk8_bf16_u4(
    const uint8_t* src_b, int bits, uint16_t sb, int g) {
  if (bits == 0) return make_uint4(0u, 0u, 0u, 0u);
  const float sc = kvx_bf16_bits_to_f32(sb);
  const float nb = __fmul_rn(-8388736.0f, sc);
  KvxUint2 pair;
  if (bits == 4) {
    pair = kvx_e8_unpack_b4_s8x8(reinterpret_cast<const uint32_t*>(src_b)[g]);
  } else if (bits == 6) {
    pair = kvx_e8_unpack_b6_s8x8(
        reinterpret_cast<const uint32_t*>(src_b)[g],
        reinterpret_cast<const uint16_t*>(src_b + 32)[g]);
  } else if (bits == 2) {
    pair = kvx_e8_unpack_b2_s8x8(reinterpret_cast<const uint16_t*>(src_b)[g]);
  } else {
    const uint2 raw8 = reinterpret_cast<const uint2*>(src_b)[g];
    pair = {raw8.x, raw8.y};
  }
  uint32_t u0, u1, u2, u3;
  kvx_s8x4_bf16_scaled(pair.x, sc, nb, u0, u1);
  kvx_s8x4_bf16_scaled(pair.y, sc, nb, u2, u3);
  return make_uint4(u0, u1, u2, u3);
}

__device__ __forceinline__ void kvx_split_bounds(
    int len, int S, int split, int thr, bool has_ring, int& lo_out, int& hi_out) {
  if (split >= S) { lo_out = len; hi_out = len; return; }
  if (!has_ring || thr >= len) {
    const int per = (len + S - 1) / S;
    lo_out = split * per;
    hi_out = min(len, lo_out + per);
    return;
  }
  // Ring tail [thr, len) reads BF16 (1024 B/row vs 272 B/row RotG4 = 3.76x).
  // Weight ring rows by W = 4 (>> 2, zero division) so the tail spreads across
  // ~4 splits instead of choking 1 straggler CTA! Pure function of (len, S, thr, split).
  const int comp_n = thr;
  const int ring_n = len - thr;
  const int w_tot  = comp_n + (ring_n << 2);
  const int w_per  = (w_tot + S - 1) / S;
  auto w_to_k = [&](int w) -> int {
    if (w <= comp_n) return w;
    return min(len, comp_n + ((w - comp_n) >> 2));
  };
  lo_out = w_to_k(split * w_per);
  hi_out = (split + 1 == S) ? len : w_to_k((split + 1) * w_per);
}

// Omega-tree (`wk`) multi-branch speculative V ancestor patcher for KVX-Gosset!
__device__ __forceinline__ float4 atx_pv_anc_kvx(
    float4 o_in,
    unsigned pa0, unsigned pa1, unsigned pa2, unsigned pa3,
    unsigned b0, unsigned b1,
    const uint8_t* vp_h, const uint16_t* vps_h, int row_stride, KvxProfile v_prof,
    const uint16_t* vsink_h, int sink_n,
    const uint16_t* vring_h, int ring_cap, int phase_thr,
    int base, int k0_kk, int dim, int tig,
    unsigned sig0, unsigned sig1, unsigned m0_init, unsigned m1_init) {
  const unsigned pa[4] = {pa0, pa1, pa2, pa3};
  float res[4] = {o_in.x, o_in.y, o_in.z, o_in.w};
  kvx_atx_mma_bf16(res, pa, b0, b1);

  unsigned r0 = m0_init, r1 = m1_init;
  while (r0 | r1) {
    const int src = __ffs(r0 ? r0 : r1) - 1;
    const unsigned gsig = __shfl_sync(0xffffffffu, r0 ? sig0 : sig1, src);
    const int gmend = base + (int)(gsig >> 8), ganc = (int)(gsig & 0xffu);
    const int ga0 = ganc & 0xf, ga1 = ganc >> 4;
    unsigned ba0 = b0, ba1 = b1;

    auto patch1 = [&](int arow, int akey) {
      if (arow && akey >= k0_kk && akey < k0_kk + 16) {
        const size_t apos = (size_t)(base + arow);
#ifdef KVX_ROTG4
        unsigned vb;
        if (sink_n > 0 && vsink_h != nullptr && akey < sink_n) {
          vb = (unsigned)vsink_h[apos * 256 + dim];
        } else if (vring_h != nullptr && akey >= phase_thr) {
          vb = (unsigned)vring_h[(size_t)((int)apos % ring_cap) * 256 + dim];
        } else {
          const float val = rotg4_decode_single_elem(
              vp_h + apos * (size_t)row_stride, vps_h + apos * 4, dim);
          vb = (unsigned)kvx_f32_to_bf16_bits(val);
        }
        (void)v_prof;
#else
        (void)vsink_h; (void)sink_n; (void)vring_h; (void)ring_cap; (void)phase_thr;
        const float val = kvx_decode_single_elem(
            vp_h + apos * (size_t)row_stride, vps_h + apos * 4, v_prof, dim);
        const unsigned vb = (unsigned)kvx_f32_to_bf16_bits(val);
#endif
        const int kl = akey - k0_kk;
        if (kl == 2 * tig)               ba0 = (ba0 & 0xffff0000u) | vb;
        else if (kl == 2 * tig + 1)      ba0 = (ba0 & 0x0000ffffu) | (vb << 16);
        else if (kl == 8 + 2 * tig)      ba1 = (ba1 & 0xffff0000u) | vb;
        else if (kl == 8 + 2 * tig + 1)  ba1 = (ba1 & 0x0000ffffu) | (vb << 16);
      }
    };
    patch1(ga0, gmend);
    patch1(ga1, gmend + 1);

    float og[4] = {o_in.x, o_in.y, o_in.z, o_in.w};
    kvx_atx_mma_bf16(og, pa, ba0, ba1);
    if (sig0 == gsig) { res[0] = og[0]; res[1] = og[1]; }
    if (sig1 == gsig) { res[2] = og[2]; res[3] = og[3]; }
    r0 &= ~__ballot_sync(0xffffffffu, sig0 == gsig);
    r1 &= ~__ballot_sync(0xffffffffu, sig1 == gsig);
  }
  return make_float4(res[0], res[1], res[2], res[3]);
}

} // namespace

#if !defined(KVX_ROTG4) && !defined(YSKN_ROTG4_MS_TU)
// ============================================================================
// Warp-Split Double-Buffered KVX Tensor Core Attention Kernel (`q35_atx_kvx_vsp_kernel`)
//   - `<1, 4>` (128 threads, M <= 2):  4 warps/tile -> 32 acc regs/thread!
//   - `<3, 4>` (384 threads, M <= 8):  4 warps/tile -> 32 acc regs/thread!
//   - `<6, 2>` (384 threads, M >  8):  2 warps/tile -> 64 acc regs/thread, 16 tokens/CTA!
//   - 100% bit-exact invariant across WPT = 2 & 4 and M = 1..64!
// ============================================================================
template <int RT, int WPT, int ROW_BYTES = 128, bool WITH_WK = true>
__global__ void __launch_bounds__(RT * WPT * 32, 1)
q35_atx_kvx_vsp_kernel(Q35AtxKvxArgs U) {
  constexpr int TPC = (16 * RT) / 6;
  constexpr int JW  = 4 / WPT;
  constexpr int NB  = 32 / WPT;
  constexpr int TL  = KVX_VSP_TL;
  constexpr int G   = Q35_NH / Q35_KVH;
  constexpr int D   = Q35_HD;
  constexpr int VEC16_PER_ROW = ROW_BYTES / 16;

  extern __shared__ __align__(16) uint16_t usm[];
  __shared__ int    s_lo, s_hi, s_tmin, s_tmax;
  __shared__ float2 x_mx[RT][4][32], x_sm[RT][4][32];
  __shared__ uint2  x_pf[RT][4][32];

  const Q35AttnArgs& A = U.a;
  const int t0    = blockIdx.x * TPC;
  const int split = blockIdx.y;
  const int kvh   = blockIdx.z;
  const int warp  = threadIdx.x >> 5;
  const int lane  = threadIdx.x & 31;
  const int tile  = warp / WPT;
  const int part  = warp % WPT;
  const int gi    = lane >> 2;
  const int tig   = lane & 3;

  const bool early = A.early != 0;
  if (!early) { pdl_wait(); pdl_trigger(); }
  const int base = *A.d_pos;
  const int M    = A.M;

  const KvxProfile k_prof = U.d_k_prof ? (KvxProfile)__ldg(U.d_k_prof + kvh) : KVX_PROF_6442;
  const KvxProfile v_prof = U.d_v_prof ? (KvxProfile)__ldg(U.d_v_prof + kvh) : KVX_PROF_6442;
  int k_bits[4], k_offs[4], v_bits[4], v_offs[4];
  kvx_profile_layout(k_prof, k_bits, k_offs);
  kvx_profile_layout(v_prof, v_bits, v_offs);
#ifdef KVX_ROTG4
  const int kp_end = 8;
  const int np_end = 16;
#else
  const int kp_end = (k_bits[3] == 0) ? 6 : 8;
  const int np_end = (v_bits[3] == 0) ? 12 : 16;
#endif

  int  tk[2], hd[2], lo_all[2], ph_all[2], own[2], len[2], loc_thr[2];
  bool self_all[2], vrow_all[2];
  uint32_t anc_pack = 0u;
  bool need = false;

  #pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int i = 16 * tile + gi + 8 * h;
    tk[h]   = t0 + i / G;
    hd[h]   = kvh * G + i % G;
    vrow_all[h] = (i < G * TPC) && (tk[h] < M);
    const int dp = vrow_all[h] ? ((WITH_WK && U.wk) ? (int)U.wk[tk[h]] : tk[h]) : -1;
    len[h]  = vrow_all[h] ? (base + dp + 1) : 0;
    own[h]  = base + tk[h];
    const int S = (A.splits_short > 0 && len[h] < A.long_len) ? A.splits_short : A.splits;
    need |= vrow_all[h] && (split < S);
#ifdef KVX_ROTG4
    const bool has_ring = (U.local_shift > 0 && U.kring != nullptr);
    if (vrow_all[h] && has_ring) {
      const int qb = (len[h] - 1) >> U.local_shift;
      loc_thr[h] = (qb > 1) ? ((qb - 1) << U.local_shift) : 0;
    } else {
      loc_thr[h] = 0x7fffffff;
    }
#else
    const bool has_ring = false;
    loc_thr[h] = 0x7fffffff;
#endif
    int hi = 0;
    kvx_split_bounds(len[h], S, split, loc_thr[h], has_ring, lo_all[h], hi);
    ph_all[h] = max(lo_all[h], min(hi, len[h] - 1));
    self_all[h] = vrow_all[h] && (lo_all[h] <= len[h] - 1) && (len[h] - 1 < hi);
  }

  if constexpr (WITH_WK) {
    if (U.wk && U.wk[48] == 2) {
      const uint32_t a0  = vrow_all[0] ? (uint32_t)U.wk[112 + tk[0]] : 0u;
      const uint32_t a1  = vrow_all[1] ? (uint32_t)U.wk[112 + tk[1]] : 0u;
      const uint32_t m0o = vrow_all[0] ? ((uint32_t)U.wk[96 + tk[0]] & 31u) : 0u;
      const uint32_t m1o = vrow_all[1] ? ((uint32_t)U.wk[96 + tk[1]] & 31u) : 0u;
      anc_pack = a0 | (a1 << 8) | (m0o << 16) | (m1o << 21)
               | (__any_sync(0xffffffffu, (a0 | a1) != 0u) ? 0x80000000u : 0u);
    }
  }

  if (!__syncthreads_or(need)) {
    if (early) { pdl_wait(); pdl_trigger(); }
    return;
  }

  if (threadIdx.x == 0) { s_tmin = 0x7fffffff; s_tmax = 0; }
  __syncthreads();
#ifdef KVX_ROTG4
  if (U.local_shift > 0 && U.kring != nullptr) {
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
      if (vrow_all[h]) {
        atomicMin(&s_tmin, loc_thr[h]);
        atomicMax(&s_tmax, loc_thr[h]);
      }
    }
  } else if (threadIdx.x == 0) {
    s_tmin = 0x7fffffff; s_tmax = 0x7fffffff;
  }
#else
  if (threadIdx.x == 0) { s_tmin = 0x7fffffff; s_tmax = 0x7fffffff; }
#endif
  __syncthreads();
  const int tmin_cta = s_tmin;
  const int tmax_cta = s_tmax;
  const int n_phases = (tmin_cta == tmax_cta) ? 1 : 2;

  uint16_t* const kt_b  = usm; // [2][2 * 32 * 256] = 65,536 B
  uint8_t*  const s_pay = reinterpret_cast<uint8_t*>(usm + 2 * 2 * KVX_ATX_KT * TL);
  uint16_t* const s_scl = reinterpret_cast<uint16_t*>(s_pay + (size_t)2 * KVX_ATX_KT * ROW_BYTES);

  const uint8_t*  const kp_h  = U.kp       + (size_t)kvh * A.max_ctx * ROW_BYTES;
  const uint8_t*  const vp_h  = U.vp       + (size_t)kvh * A.max_ctx * ROW_BYTES;
  const uint16_t* const kps_h = U.kps_bf16 + (size_t)kvh * A.max_ctx * 4;
  const uint16_t* const vps_h = U.vps_bf16 + (size_t)kvh * A.max_ctx * 4;
  const uint16_t* const ksink_h = U.ksink ? (U.ksink + (size_t)kvh * U.sink_cap * D) : nullptr;
  const uint16_t* const vsink_h = U.vsink ? (U.vsink + (size_t)kvh * U.sink_cap * D) : nullptr;
  const uint16_t* const kring_h = U.kring ? (U.kring + (size_t)kvh * U.ring_cap * D) : nullptr;
  const uint16_t* const vring_h = U.vring ? (U.vring + (size_t)kvh * U.ring_cap * D) : nullptr;

  unsigned qa[16][4];
  for (int phase = 0; phase < n_phases; ++phase) {
    const int phase_thr = (phase == 0) ? tmin_cta : tmax_cta;
    const bool early_p  = early && (phase == 0);
    bool vrow[2], self_[2];
    int  lo[2], ph[2];
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
      vrow[h]  = (n_phases == 1) ? vrow_all[h] : (vrow_all[h] && (loc_thr[h] == phase_thr));
      self_[h] = self_all[h] && vrow[h];
      lo[h]    = vrow[h] ? lo_all[h] : 0;
      ph[h]    = vrow[h] ? ph_all[h] : 0;
    }

    if (threadIdx.x == 0) { s_lo = 0x7fffffff; s_hi = 0; }
    __syncthreads();
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
      if (vrow[h] && ph[h] > lo[h]) {
        atomicMin(&s_lo, lo[h]);
        atomicMax(&s_hi, ph[h]);
      }
    }
    __syncthreads();

    const int klo    = s_lo;
    const int khi    = s_hi;
    const int tbeg   = (khi > klo) ? (klo / KVX_ATX_KT) * KVX_ATX_KT : 0;
    const int ntiles = (khi > klo) ? (khi - tbeg + KVX_ATX_KT - 1) / KVX_ATX_KT : 0;

    auto tile_is_ring = [&](int t_idx) -> bool {
#ifdef KVX_ROTG4
      if (kring_h == nullptr) return false;
      const int k0 = tbeg + t_idx * KVX_ATX_KT;
      return (k0 >= phase_thr) && (U.sink_n == 0 || k0 >= U.sink_n);
#else
      (void)t_idx;
      return false;
#endif
    };

    auto load_ring_tile = [&](int b, int t_idx, int pt) {
#ifdef KVX_ROTG4
      uint16_t* const kb = kt_b + (size_t)b * 2 * KVX_ATX_KT * TL;
      const int k0 = tbeg + t_idx * KVX_ATX_KT;
      const int r0 = k0 % U.ring_cap;
      auto mine = [&](int kidx) { return pt == 0 || (pt == 1 ? kidx < base : kidx >= base); };
      for (int idx = threadIdx.x; idx < 2 * KVX_ATX_KT * 32; idx += blockDim.x) {
        const int kv   = idx >> 10;
        const int key  = (idx >> 5) & 31;
        const int c    = idx & 31;
        const int kidx = k0 + key;
        uint16_t* const dst = kb + (size_t)(kv * KVX_ATX_KT + key) * TL + 8 * (c ^ (key & 7));
        if (kidx >= klo && kidx < khi) {
          if (mine(kidx)) {
            const uint16_t* src = (kv ? vring_h : kring_h) + (size_t)(r0 + key) * D + 8 * c;
            kvx_cp16(dst, src);
          }
        } else if (pt != 2) {
          *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
      }
#else
      (void)b; (void)t_idx; (void)pt;
#endif
    };

    auto load_tile = [&](int t, int pt) {
      const int k0 = tbeg + t * KVX_ATX_KT;
#ifdef KVX_ROTG4
      if (kring_h != nullptr && k0 >= phase_thr) return;
#endif
      auto mine = [&](int kidx) { return pt == 0 || (pt == 1 ? kidx < base : kidx >= base); };
      for (int c = threadIdx.x; c < 2 * KVX_ATX_KT * VEC16_PER_ROW; c += blockDim.x) {
        const int kv  = c / (KVX_ATX_KT * VEC16_PER_ROW);
        const int rem = c - kv * (KVX_ATX_KT * VEC16_PER_ROW);
        const int key = rem / VEC16_PER_ROW;
        const int v16 = rem - key * VEC16_PER_ROW;
        uint8_t* const dst = s_pay + (size_t)(kv * KVX_ATX_KT + key) * ROW_BYTES + v16 * 16;
        const int kidx = k0 + key;
        if (kidx >= klo && kidx < khi) {
          if (mine(kidx)) kvx_cp16(dst, (kv ? vp_h : kp_h) + (size_t)kidx * ROW_BYTES + v16 * 16);
        } else if (pt != 2) {
          *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      for (int c = threadIdx.x; c < 2 * KVX_ATX_KT; c += blockDim.x) {
        const int kv   = c / KVX_ATX_KT;
        const int key  = c % KVX_ATX_KT;
        const int kidx = k0 + key;
        uint16_t* const dst = s_scl + (kv * KVX_ATX_KT + key) * 4;
        if (kidx >= klo && kidx < khi) {
          if (mine(kidx)) kvx_cp8(dst, (kv ? vps_h : kps_h) + (size_t)kidx * 4);
        } else if (pt != 2) {
          *reinterpret_cast<uint2*>(dst) = make_uint2(0u, 0u);
        }
      }
    };

    auto convert_own = [&](int b, int t_tile) {
      uint16_t* const kb = kt_b + (size_t)b * 2 * KVX_ATX_KT * TL;
#ifdef KVX_ROTG4
      const int k0 = tbeg + t_tile * KVX_ATX_KT;
      const int r0 = (kring_h != nullptr) ? (k0 % U.ring_cap) : 0;
      for (int idx = threadIdx.x; idx < 2 * KVX_ATX_KT * 32; idx += blockDim.x) {
        const int kv   = idx >> 10;
        const int key  = (idx >> 5) & 31;
        const int c    = idx & 31;
        const int kidx = k0 + key;
        uint4 u4;
        if (U.sink_n > 0 && kidx < U.sink_n) {
          if (kidx >= klo && kidx < khi) {
            u4 = *reinterpret_cast<const uint4*>((kv ? vsink_h : ksink_h) + (size_t)kidx * D + 8 * c);
          } else {
            u4 = make_uint4(0u, 0u, 0u, 0u);
          }
        } else if (kring_h != nullptr && kidx >= phase_thr) {
          if (kidx >= klo && kidx < khi) {
            u4 = *reinterpret_cast<const uint4*>((kv ? vring_h : kring_h) + (size_t)(r0 + key) * D + 8 * c);
          } else {
            u4 = make_uint4(0u, 0u, 0u, 0u);
          }
        } else {
          const uint32_t w32 = reinterpret_cast<const uint32_t*>(
              s_pay + (size_t)(kv * KVX_ATX_KT + key) * ROW_BYTES)[c];
          const uint16_t* sc_ptr = s_scl + (kv * KVX_ATX_KT + key) * 4;
          u4 = rotg4_decode_chunk8_bf16_u4_poly(w32, sc_ptr, c >> 2);
        }
        uint16_t* const row = kb + (size_t)(kv * KVX_ATX_KT + key) * TL;
        *reinterpret_cast<uint4*>(row + 8 * (c ^ (key & 7))) = u4;
      }
#else
      (void)t_tile;
      for (int idx = threadIdx.x; idx < 2 * KVX_ATX_KT * 32; idx += blockDim.x) {
        const int kv   = idx >> 10;
        const int key  = (idx >> 5) & 31;
        const int c    = idx & 31;
        const int band = c >> 3;
        const int g    = c & 7;
        const int bits = kv ? v_bits[band] : k_bits[band];
        const int boff = kv ? v_offs[band] : k_offs[band];
        const uint8_t* src_b = s_pay + (size_t)(kv * KVX_ATX_KT + key) * ROW_BYTES + boff;
        const uint16_t sb    = s_scl[(kv * KVX_ATX_KT + key) * 4 + band];
        const uint4 u4 = kvx_decode_chunk8_bf16_u4(src_b, bits, sb, g);
        uint16_t* const row = kb + (size_t)(kv * KVX_ATX_KT + key) * TL;
        *reinterpret_cast<uint4*>(row + 8 * (c ^ (key & 7))) = u4;
      }
#endif
    };

    const bool t0_ring = (0 < ntiles) && tile_is_ring(0);
    if (0 < ntiles) {
      if (t0_ring) load_ring_tile(0, 0, early_p ? 1 : 0);
      else load_tile(0, early_p ? 1 : 0);
    }
    kvx_commit();
    if (early_p) {
      pdl_wait(); pdl_trigger();
      if (0 < ntiles) {
        if (t0_ring) load_ring_tile(0, 0, 2);
        else load_tile(0, 2);
      }
      kvx_commit();
    }

    if (phase == 0) {
      const unsigned* q0 = reinterpret_cast<const unsigned*>(
          A.q16 + ((size_t)(vrow_all[0] ? tk[0] : 0) * Q35_NH + hd[0]) * D);
      const unsigned* q1 = reinterpret_cast<const unsigned*>(
          A.q16 + ((size_t)(vrow_all[1] ? tk[1] : 0) * Q35_NH + hd[1]) * D);
      #pragma unroll
      for (int ks = 0; ks < 16; ++ks) {
        qa[ks][0] = vrow_all[0] ? q0[ks * 8 + tig]     : 0u;
        qa[ks][1] = vrow_all[1] ? q1[ks * 8 + tig]     : 0u;
        qa[ks][2] = vrow_all[0] ? q0[ks * 8 + 4 + tig] : 0u;
        qa[ks][3] = vrow_all[1] ? q1[ks * 8 + 4 + tig] : 0u;
      }
    }

    bool cur_ring_in_flight  = false;
    bool next_ring_in_flight = false;
    if (0 < ntiles) {
      kvx_waitn<0>();
      if (!t0_ring) {
        __syncthreads();
        convert_own(0, 0);
      }
      if (1 < ntiles) {
        if (tile_is_ring(1)) {
          load_ring_tile(1, 1, 0);
          kvx_commit();
          next_ring_in_flight = true;
        } else {
          if (!t0_ring) __syncthreads();
          load_tile(1, 0);
          kvx_commit();
        }
      }
    }

  const bool busy = __any_sync(0xffffffffu, vrow[0] || vrow[1]);
  float o[NB][4];
  #pragma unroll
  for (int n = 0; n < NB; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
  float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
  float s[JW][4], c0 = 1.f, c1 = 1.f;

  for (int t = 0; t <= ntiles; ++t) {
    __syncthreads();

    // 1. PV MMA for tile `t - 1` (reads `kt_b[(t - 1) & 1]`)
    if (busy && t >= 1) {
      float r0s = 0.f, r1s = 0.f;
      #pragma unroll
      for (int jj = 0; jj < 4; ++jj) {
        const float2 q = x_sm[tile][jj][lane];
        r0s += q.x; r1s += q.y;
      }
      r0s += __shfl_xor_sync(0xffffffffu, r0s, 1);
      r0s += __shfl_xor_sync(0xffffffffu, r0s, 2);
      r1s += __shfl_xor_sync(0xffffffffu, r1s, 1);
      r1s += __shfl_xor_sync(0xffffffffu, r1s, 2);
      l0 = l0 * c0 + r0s;
      l1 = l1 * c1 + r1s;
      if (__any_sync(0xffffffffu, c0 != 1.f || c1 != 1.f)) {
        #pragma unroll
        for (int n = 0; n < NB; ++n) {
          o[n][0] *= c0; o[n][1] *= c0;
          o[n][2] *= c1; o[n][3] *= c1;
        }
      }

      const uint16_t* const vs = kt_b + (size_t)((t - 1) & 1) * 2 * KVX_ATX_KT * TL + KVX_ATX_KT * TL;
      const int kt0_prev = tbeg + (t - 1) * KVX_ATX_KT;
      const bool pv_tile_anc = WITH_WK && ((anc_pack & 0x80000000u) != 0u) && (kt0_prev + KVX_ATX_KT > base);

      #pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        const uint2 pA = x_pf[tile][2 * kk][lane];
        const uint2 pB = x_pf[tile][2 * kk + 1][lane];
        const unsigned pa[4] = {pA.x, pA.y, pB.x, pB.y};

        unsigned sig0 = 0u, sig1 = 0u, m0_init = 0u, m1_init = 0u;
        const int k0_kk = kt0_prev + 16 * kk;
        if constexpr (WITH_WK) {
          if (pv_tile_anc) {
            auto mk_sig = [&](int h) -> unsigned {
              const int ah = (int)((anc_pack >> (8 * h)) & 0xffu);
              if (!ah) return 0u;
              const int mo = (int)((anc_pack >> (16 + 5 * h)) & 31u);
              const int mh = base + mo;
              const bool h0 = (ah & 0xf) && mh >= lo[h] && mh < ph[h] && mh >= k0_kk && mh < k0_kk + 16;
              const bool h1 = (ah >> 4)  && (mh + 1) >= lo[h] && (mh + 1) < ph[h] && (mh + 1) >= k0_kk && (mh + 1) < k0_kk + 16;
              return (h0 || h1) ? (((unsigned)mo << 8) | (unsigned)ah) : 0u;
            };
            sig0 = mk_sig(0); sig1 = mk_sig(1);
            m0_init = __ballot_sync(0xffffffffu, sig0 != 0u);
            m1_init = __ballot_sync(0xffffffffu, sig1 != 0u);
          }
        }

        #pragma unroll
        for (int q = 0; q < NB / 2; ++q) {
          const int np = (NB / 2) * part + q;
          if (np < np_end) {
            unsigned bb[4];
            const int r = 16 * kk + ((lane >> 3) & 1) * 8 + (lane & 7);
            const int c = 2 * np + (lane >> 4);
            kvx_ldm4t(bb, vs + r * TL + 8 * (c ^ (r & 7)));
            if constexpr (!WITH_WK) {
              kvx_atx_mma_bf16(o[2 * q],     pa, bb[0], bb[1]);
              kvx_atx_mma_bf16(o[2 * q + 1], pa, bb[2], bb[3]);
            } else if ((m0_init | m1_init) == 0u) {
              kvx_atx_mma_bf16(o[2 * q],     pa, bb[0], bb[1]);
              kvx_atx_mma_bf16(o[2 * q + 1], pa, bb[2], bb[3]);
            } else {
              float4 r0 = atx_pv_anc_kvx(
                  make_float4(o[2 * q][0], o[2 * q][1], o[2 * q][2], o[2 * q][3]),
                  pa[0], pa[1], pa[2], pa[3], bb[0], bb[1],
                  vp_h, vps_h, ROW_BYTES, v_prof, vsink_h, U.sink_n, vring_h, U.ring_cap, phase_thr,
                  base, k0_kk, 16 * np + gi, tig,
                  sig0, sig1, m0_init, m1_init);
              o[2 * q][0] = r0.x; o[2 * q][1] = r0.y; o[2 * q][2] = r0.z; o[2 * q][3] = r0.w;

              float4 r1 = atx_pv_anc_kvx(
                  make_float4(o[2 * q + 1][0], o[2 * q + 1][1], o[2 * q + 1][2], o[2 * q + 1][3]),
                  pa[0], pa[1], pa[2], pa[3], bb[2], bb[3],
                  vp_h, vps_h, ROW_BYTES, v_prof, vsink_h, U.sink_n, vring_h, U.ring_cap, phase_thr,
                  base, k0_kk, 16 * np + 8 + gi, tig,
                  sig0, sig1, m0_init, m1_init);
              o[2 * q + 1][0] = r1.x; o[2 * q + 1][1] = r1.y; o[2 * q + 1][2] = r1.z; o[2 * q + 1][3] = r1.w;
            }
          }
        }
      }
    }

    if (t == ntiles) break;

    // 2. QK^T MMA for tile `t` (reads `kt_b[t & 1]`)
    const int b = t & 1;
    if (cur_ring_in_flight) {
      kvx_waitn<0>();
      __syncthreads();
      cur_ring_in_flight = false;
      if (t + 1 < ntiles && tile_is_ring(t + 1)) {
        load_ring_tile(b ^ 1, t + 1, 0);
        kvx_commit();
        next_ring_in_flight = true;
      }
    }
    if (busy) {
      const uint16_t* const ks = kt_b + (size_t)b * 2 * KVX_ATX_KT * TL;
      const int kt0 = tbeg + t * KVX_ATX_KT;
      float anc_sc[2][2];
      const bool qk_tile_anc = WITH_WK && ((anc_pack & 0x80000000u) != 0u) && (kt0 + KVX_ATX_KT > base);

      if constexpr (WITH_WK) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
          anc_sc[h][0] = -__int_as_float(0x7f800000u);
          anc_sc[h][1] = -__int_as_float(0x7f800000u);
        }
        if (qk_tile_anc) {
          const int wlo = kt0 + 8 * JW * part, whi = wlo + 8 * JW;
          int arow_in[2][2];
          #pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int ah = (int)((anc_pack >> (8 * h)) & 0xffu);
            const int mh = base + (int)((anc_pack >> (16 + 5 * h)) & 31u);
            #pragma unroll
            for (int ai = 0; ai < 2; ++ai) {
              const int arow = (ai == 0) ? (ah & 0xf) : (ah >> 4);
              const int akey = mh + ai;
              arow_in[h][ai] = (arow && akey >= lo[h] && akey < ph[h] && akey >= wlo && akey < whi) ? arow : 0;
            }
          }
          unsigned rem = __ballot_sync(0xffffffffu,
              (arow_in[0][0] | arow_in[0][1] | arow_in[1][0] | arow_in[1][1]) != 0);
          while (rem) {
            const int src = __ffs(rem) - 1;
            const int loc_r = arow_in[0][0] ? arow_in[0][0]
                            : (arow_in[0][1] ? arow_in[0][1]
                            : (arow_in[1][0] ? arow_in[1][0] : arow_in[1][1]));
            const int garow = __shfl_sync(0xffffffffu, loc_r, src);
            const size_t apos = (size_t)(base + garow);
            const uint8_t*  arow_pay = kp_h  + apos * ROW_BYTES;
            const uint16_t* arow_scl = kps_h + apos * 4;
#ifdef KVX_ROTG4
            const int gakey = base + (int)U.wk[garow];
            const bool use_ksink = (U.sink_n > 0) && (ksink_h != nullptr) && (gakey < U.sink_n);
            const bool use_kring = (!use_ksink) && (kring_h != nullptr) && (gakey >= phase_thr);
            const uint16_t* arow_sk = use_ksink ? (ksink_h + apos * D)
                                                : (use_kring ? (kring_h + (size_t)((int)apos % U.ring_cap) * D) : nullptr);
            auto load_k2 = [&](int d) -> unsigned {
              if (arow_sk != nullptr) return (unsigned)arow_sk[d] | ((unsigned)arow_sk[d + 1] << 16);
              return kvx_pack_bf16x2(rotg4_decode_single_elem(arow_pay, arow_scl, d),
                                     rotg4_decode_single_elem(arow_pay, arow_scl, d + 1));
            };
#endif
            float sa[4] = {0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (int kp = 0; kp < 8; ++kp) {
              if (kp < kp_end) {
                unsigned ba[4];
                const int d0 = 32 * kp + 2 * tig;
#ifdef KVX_ROTG4
                ba[0] = load_k2(d0 + 0);
                ba[1] = load_k2(d0 + 8);
                ba[2] = load_k2(d0 + 16);
                ba[3] = load_k2(d0 + 24);
#else
                ba[0] = kvx_pack_bf16x2(kvx_decode_single_elem(arow_pay, arow_scl, k_prof, d0 + 0),
                                        kvx_decode_single_elem(arow_pay, arow_scl, k_prof, d0 + 1));
                ba[1] = kvx_pack_bf16x2(kvx_decode_single_elem(arow_pay, arow_scl, k_prof, d0 + 8),
                                        kvx_decode_single_elem(arow_pay, arow_scl, k_prof, d0 + 9));
                ba[2] = kvx_pack_bf16x2(kvx_decode_single_elem(arow_pay, arow_scl, k_prof, d0 + 16),
                                        kvx_decode_single_elem(arow_pay, arow_scl, k_prof, d0 + 17));
                ba[3] = kvx_pack_bf16x2(kvx_decode_single_elem(arow_pay, arow_scl, k_prof, d0 + 24),
                                        kvx_decode_single_elem(arow_pay, arow_scl, k_prof, d0 + 25));
#endif
                kvx_atx_mma_bf16(sa, qa[2 * kp],     ba[0], ba[1]);
                kvx_atx_mma_bf16(sa, qa[2 * kp + 1], ba[2], ba[3]);
              }
            }
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
              const float sh = (h ? sa[2] : sa[0]) * 0.0625f;
              #pragma unroll
              for (int ai = 0; ai < 2; ++ai) {
                if (arow_in[h][ai] == garow) { anc_sc[h][ai] = sh; arow_in[h][ai] = 0; }
              }
            }
            rem = __ballot_sync(0xffffffffu,
                (arow_in[0][0] | arow_in[0][1] | arow_in[1][0] | arow_in[1][1]) != 0);
          }
        }
      }

      #pragma unroll
      for (int w = 0; w < JW; ++w) {
        const int j = JW * part + w;
        s[w][0] = s[w][1] = s[w][2] = s[w][3] = 0.f;
        #pragma unroll
        for (int kp = 0; kp < 8; ++kp) {
          if (kp < kp_end) {
            unsigned bb[4];
            const int r = 8 * j + (lane & 7);
            const int c = 4 * kp + (lane >> 3);
            kvx_ldm4(bb, ks + r * TL + 8 * (c ^ (r & 7)));
            kvx_atx_mma_bf16(s[w], qa[2 * kp],     bb[0], bb[1]);
            kvx_atx_mma_bf16(s[w], qa[2 * kp + 1], bb[2], bb[3]);
          }
        }
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
          const int kk = 8 * j + 2 * tig + (c & 1), key = kt0 + kk, h = c >> 1;
          float v = s[w][c] * 0.0625f;
          if (key >= lo[h] && key < ph[h]) {
            if constexpr (WITH_WK) {
              if (qk_tile_anc) {
                const int mh = base + (int)((anc_pack >> (16 + 5 * h)) & 31u);
                if (key >= mh) v = (key == mh) ? anc_sc[h][0] : anc_sc[h][1];
              }
            }
          } else {
            v = -__int_as_float(0x7f800000u);
          }
          s[w][c] = v;
        }
        x_mx[tile][j][lane] = make_float2(fmaxf(s[w][0], s[w][1]), fmaxf(s[w][2], s[w][3]));
      }
    }

    __syncthreads();

    if (!next_ring_in_flight && t + 1 < ntiles && tile_is_ring(t + 1)) {
      load_ring_tile(b ^ 1, t + 1, 0);
      kvx_commit();
      next_ring_in_flight = true;
    }

    // 3. Online Softmax for tile `t` (bit-exact across WPT = 2 & 4!)
    if (busy) {
      float x0 = m0, x1 = m1;
      #pragma unroll
      for (int jj = 0; jj < 4; ++jj) {
        const float2 q = x_mx[tile][jj][lane];
        x0 = fmaxf(x0, q.x);
        x1 = fmaxf(x1, q.y);
      }
      x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 1));
      x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 2));
      x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 1));
      x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 2));
      c0 = exp2f((m0 - x0) * KVX_ATX_LOG2E);
      c1 = exp2f((m1 - x1) * KVX_ATX_LOG2E);
      m0 = x0; m1 = x1;
      const float y0 = x0 * KVX_ATX_LOG2E, y1 = x1 * KVX_ATX_LOG2E;
      #pragma unroll
      for (int w = 0; w < JW; ++w) {
        const int j = JW * part + w;
        s[w][0] = exp2f(s[w][0] * KVX_ATX_LOG2E - y0);
        s[w][1] = exp2f(s[w][1] * KVX_ATX_LOG2E - y0);
        s[w][2] = exp2f(s[w][2] * KVX_ATX_LOG2E - y1);
        s[w][3] = exp2f(s[w][3] * KVX_ATX_LOG2E - y1);
        x_sm[tile][j][lane] = make_float2(s[w][0] + s[w][1], s[w][2] + s[w][3]);
        x_pf[tile][j][lane] = make_uint2(
            kvx_pack_bf16x2(s[w][0], s[w][1]),
            kvx_pack_bf16x2(s[w][2], s[w][3]));
      }
    }

    // 4. Unpack tile `t + 1` into `kt_b[b ^ 1]` & prefetch tile `t + 2` (CTA-barrier-guarded!)
    if (t + 1 < ntiles) {
      if (next_ring_in_flight) {
        cur_ring_in_flight  = true;
        next_ring_in_flight = false;
      } else {
        kvx_waitn<0>();
        __syncthreads();
        convert_own(b ^ 1, t + 1);
        if (t + 2 < ntiles && !tile_is_ring(t + 2)) {
          __syncthreads();
          load_tile(t + 2, 0);
          kvx_commit();
        }
      }
    }
  }

  // 5. Exact causal diagonal `self_[h]` (`own[h]`) handling (identical rounding for M = 1..64!)
  if (busy) {
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
      const bool sf = self_[h];
      float pt = 0.f;
      if (sf) {
        const size_t row = (size_t)own[h];
        const uint8_t*  kr_pay = kp_h  + row * ROW_BYTES;
        const uint16_t* kr_scl = kps_h + row * 4;
#ifdef KVX_ROTG4
        const int self_log = len[h] - 1;
        const bool use_ks_sink = (U.sink_n > 0) && (ksink_h != nullptr) && (self_log < U.sink_n);
        const bool use_ks_ring = (!use_ks_sink) && (kring_h != nullptr) && (self_log >= phase_thr);
        const bool use_ks = use_ks_sink || use_ks_ring;
        const uint16_t* kr_sk = use_ks_sink ? (ksink_h + row * D)
                                            : (use_ks_ring ? (kring_h + (size_t)((int)row % U.ring_cap) * D) : nullptr);
#endif
        for (int kq = 0; kq < 16; ++kq) {
          const unsigned qlo = qa[kq][h], qhi = qa[kq][2 + h];
          const int d0 = 16 * kq + 2 * tig;
#ifdef KVX_ROTG4
          const float k0 = use_ks ? kvx_bf16_bits_to_f32(kr_sk[d0 + 0]) : rotg4_decode_single_elem(kr_pay, kr_scl, d0 + 0);
          const float k1 = use_ks ? kvx_bf16_bits_to_f32(kr_sk[d0 + 1]) : rotg4_decode_single_elem(kr_pay, kr_scl, d0 + 1);
          const float k2 = use_ks ? kvx_bf16_bits_to_f32(kr_sk[d0 + 8]) : rotg4_decode_single_elem(kr_pay, kr_scl, d0 + 8);
          const float k3 = use_ks ? kvx_bf16_bits_to_f32(kr_sk[d0 + 9]) : rotg4_decode_single_elem(kr_pay, kr_scl, d0 + 9);
#else
          const float k0 = kvx_decode_single_elem(kr_pay, kr_scl, k_prof, d0 + 0);
          const float k1 = kvx_decode_single_elem(kr_pay, kr_scl, k_prof, d0 + 1);
          const float k2 = kvx_decode_single_elem(kr_pay, kr_scl, k_prof, d0 + 8);
          const float k3 = kvx_decode_single_elem(kr_pay, kr_scl, k_prof, d0 + 9);
#endif
          pt = __fadd_rn(pt, __fmul_rn(kvx_bf_lo(qlo), k0));
          pt = __fadd_rn(pt, __fmul_rn(kvx_bf_hi(qlo), k1));
          pt = __fadd_rn(pt, __fmul_rn(kvx_bf_lo(qhi), k2));
          pt = __fadd_rn(pt, __fmul_rn(kvx_bf_hi(qhi), k3));
        }
      }
      pt = __fadd_rn(pt, __shfl_xor_sync(0xffffffffu, pt, 1));
      pt = __fadd_rn(pt, __shfl_xor_sync(0xffffffffu, pt, 2));
      if (sf) {
        const float sc = pt * 0.0625f;
        float& m = h ? m1 : m0;
        float& l = h ? l1 : l0;
        const float mn = fmaxf(m, sc);
        const float c  = exp2f((m - mn)  * KVX_ATX_LOG2E);
        const float p  = exp2f((sc - mn) * KVX_ATX_LOG2E);
        m = mn;
        l = l * c + p;
        const size_t row = (size_t)own[h];
        const uint8_t*  vr_pay = vp_h  + row * ROW_BYTES;
        const uint16_t* vr_scl = vps_h + row * 4;
#ifdef KVX_ROTG4
        const int self_log_v = len[h] - 1;
        const bool use_vs_sink = (U.sink_n > 0) && (vsink_h != nullptr) && (self_log_v < U.sink_n);
        const bool use_vs_ring = (!use_vs_sink) && (vring_h != nullptr) && (self_log_v >= phase_thr);
        const bool use_vs = use_vs_sink || use_vs_ring;
        const uint16_t* vr_sk = use_vs_sink ? (vsink_h + row * D)
                                            : (use_vs_ring ? (vring_h + (size_t)((int)row % U.ring_cap) * D) : nullptr);
#endif
        #pragma unroll
        for (int n = 0; n < NB; ++n) {
          const int d0 = 8 * (NB * part + n) + 2 * tig;
#ifdef KVX_ROTG4
          const float v0 = use_vs ? kvx_bf16_bits_to_f32(vr_sk[d0 + 0]) : rotg4_decode_single_elem(vr_pay, vr_scl, d0 + 0);
          const float v1 = use_vs ? kvx_bf16_bits_to_f32(vr_sk[d0 + 1]) : rotg4_decode_single_elem(vr_pay, vr_scl, d0 + 1);
#else
          const float v0 = kvx_decode_single_elem(vr_pay, vr_scl, v_prof, d0 + 0);
          const float v1 = kvx_decode_single_elem(vr_pay, vr_scl, v_prof, d0 + 1);
#endif
          o[n][2 * h + 0] = o[n][2 * h + 0] * c + p * v0;
          o[n][2 * h + 1] = o[n][2 * h + 1] * c + p * v1;
        }
      }
    }
  }

  // 6. Write partial outputs `pm`, `pl`, `pacc` for `q35_combine_kernel`
  #pragma unroll
  for (int h = 0; h < 2; ++h) {
    if (!vrow[h]) continue;
    const size_t pidx = ((size_t)tk[h] * A.splits + split) * Q35_NH + hd[h];
    if (tig == 0 && part == 0) {
      A.pm[pidx] = h ? m1 : m0;
      A.pl[pidx] = h ? l1 : l0;
    }
    float* const pa = A.pacc + pidx * D + 2 * tig;
    #pragma unroll
    for (int n = 0; n < NB; ++n) {
      *reinterpret_cast<float2*>(pa + 8 * (NB * part + n)) =
          make_float2(o[n][2 * h], o[n][2 * h + 1]);
    }
  }
  if (phase + 1 < n_phases) { kvx_waitn<0>(); __syncthreads(); }
  } // end phase loop
}

// Three-stage compressed prefetch, double-buffered decoded tiles.
// WPT=1 keeps softmax exchange in registers; math matches the vsp path.
template <int RT, int NST, int ROW_BYTES = 128, bool WITH_WK = true>
__global__ void __launch_bounds__(RT * 32, 1)
q35_atx_kvx_kernel(Q35AtxKvxArgs U) {
  constexpr int WPT = 1;
  constexpr int TPC = (16 * RT) / 6;
  constexpr int JW  = 4 / WPT;
  constexpr int NB  = 32 / WPT;
  constexpr int TL  = KVX_VSP_TL;
  constexpr int G   = Q35_NH / Q35_KVH;
  constexpr int D   = Q35_HD;
  constexpr int VEC16_PER_ROW = ROW_BYTES / 16;

  extern __shared__ __align__(16) uint16_t usm[];
  __shared__ int    s_lo, s_hi, s_tmin, s_tmax;
  float2 x_mx[4], x_sm[4];
  uint2 x_pf[4];

  const Q35AttnArgs& A = U.a;
  const int t0    = blockIdx.x * TPC;
  const int split = blockIdx.y;
  const int kvh   = blockIdx.z;
  const int warp  = threadIdx.x >> 5;
  const int lane  = threadIdx.x & 31;
  const int tile  = warp / WPT;
  const int part  = warp % WPT;
  const int gi    = lane >> 2;
  const int tig   = lane & 3;

  const bool early = A.early != 0;
  if (!early) { pdl_wait(); pdl_trigger(); }
  const int base = *A.d_pos;
  const int M    = A.M;

  const KvxProfile k_prof = U.d_k_prof ? (KvxProfile)__ldg(U.d_k_prof + kvh) : KVX_PROF_6442;
  const KvxProfile v_prof = U.d_v_prof ? (KvxProfile)__ldg(U.d_v_prof + kvh) : KVX_PROF_6442;
  int k_bits[4], k_offs[4], v_bits[4], v_offs[4];
  kvx_profile_layout(k_prof, k_bits, k_offs);
  kvx_profile_layout(v_prof, v_bits, v_offs);
#ifdef KVX_ROTG4
  const int kp_end = 8;
  const int np_end = 16;
#else
  const int kp_end = (k_bits[3] == 0) ? 6 : 8;
  const int np_end = (v_bits[3] == 0) ? 12 : 16;
#endif

  int  tk[2], hd[2], lo_all[2], ph_all[2], own[2], len[2], loc_thr[2];
  bool self_all[2], vrow_all[2];
  uint32_t anc_pack = 0u;
  bool need = false;

  #pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int i = 16 * tile + gi + 8 * h;
    tk[h]   = t0 + i / G;
    hd[h]   = kvh * G + i % G;
    vrow_all[h] = (i < G * TPC) && (tk[h] < M);
    const int dp = vrow_all[h] ? ((WITH_WK && U.wk) ? (int)U.wk[tk[h]] : tk[h]) : -1;
    len[h]  = vrow_all[h] ? (base + dp + 1) : 0;
    own[h]  = base + tk[h];
    const int S = (A.splits_short > 0 && len[h] < A.long_len) ? A.splits_short : A.splits;
    need |= vrow_all[h] && (split < S);
#ifdef KVX_ROTG4
    const bool has_ring = (U.local_shift > 0 && U.kring != nullptr);
    if (vrow_all[h] && has_ring) {
      const int qb = (len[h] - 1) >> U.local_shift;
      loc_thr[h] = (qb > 1) ? ((qb - 1) << U.local_shift) : 0;
    } else {
      loc_thr[h] = 0x7fffffff;
    }
#else
    const bool has_ring = false;
    loc_thr[h] = 0x7fffffff;
#endif
    int hi = 0;
    kvx_split_bounds(len[h], S, split, loc_thr[h], has_ring, lo_all[h], hi);
    ph_all[h] = max(lo_all[h], min(hi, len[h] - 1));
    self_all[h] = vrow_all[h] && (lo_all[h] <= len[h] - 1) && (len[h] - 1 < hi);
  }

  if constexpr (WITH_WK) {
    if (U.wk && U.wk[48] == 2) {
      const uint32_t a0  = vrow_all[0] ? (uint32_t)U.wk[112 + tk[0]] : 0u;
      const uint32_t a1  = vrow_all[1] ? (uint32_t)U.wk[112 + tk[1]] : 0u;
      const uint32_t m0o = vrow_all[0] ? ((uint32_t)U.wk[96 + tk[0]] & 31u) : 0u;
      const uint32_t m1o = vrow_all[1] ? ((uint32_t)U.wk[96 + tk[1]] & 31u) : 0u;
      anc_pack = a0 | (a1 << 8) | (m0o << 16) | (m1o << 21)
               | (__any_sync(0xffffffffu, (a0 | a1) != 0u) ? 0x80000000u : 0u);
    }
  }

  if (!__syncthreads_or(need)) {
    if (early) { pdl_wait(); pdl_trigger(); }
    return;
  }

  if (threadIdx.x == 0) { s_tmin = 0x7fffffff; s_tmax = 0; }
  __syncthreads();
#ifdef KVX_ROTG4
  if (U.local_shift > 0 && U.kring != nullptr) {
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
      if (vrow_all[h]) {
        atomicMin(&s_tmin, loc_thr[h]);
        atomicMax(&s_tmax, loc_thr[h]);
      }
    }
  } else if (threadIdx.x == 0) {
    s_tmin = 0x7fffffff; s_tmax = 0x7fffffff;
  }
#else
  if (threadIdx.x == 0) { s_tmin = 0x7fffffff; s_tmax = 0x7fffffff; }
#endif
  __syncthreads();
  const int tmin_cta = s_tmin;
  const int tmax_cta = s_tmax;
  const int n_phases = (tmin_cta == tmax_cta) ? 1 : 2;

  uint16_t* const kt_b  = usm; // [2][2 * 32 * 256] = 65,536 B
  uint8_t*  const s_pay = reinterpret_cast<uint8_t*>(usm + 2 * 2 * KVX_ATX_KT * TL);
  uint16_t* const s_scl = reinterpret_cast<uint16_t*>(s_pay + (size_t)NST * 2 * KVX_ATX_KT * ROW_BYTES);

  const uint8_t*  const kp_h  = U.kp       + (size_t)kvh * A.max_ctx * ROW_BYTES;
  const uint8_t*  const vp_h  = U.vp       + (size_t)kvh * A.max_ctx * ROW_BYTES;
  const uint16_t* const kps_h = U.kps_bf16 + (size_t)kvh * A.max_ctx * 4;
  const uint16_t* const vps_h = U.vps_bf16 + (size_t)kvh * A.max_ctx * 4;
  const uint16_t* const ksink_h = U.ksink ? (U.ksink + (size_t)kvh * U.sink_cap * D) : nullptr;
  const uint16_t* const vsink_h = U.vsink ? (U.vsink + (size_t)kvh * U.sink_cap * D) : nullptr;
  const uint16_t* const kring_h = U.kring ? (U.kring + (size_t)kvh * U.ring_cap * D) : nullptr;
  const uint16_t* const vring_h = U.vring ? (U.vring + (size_t)kvh * U.ring_cap * D) : nullptr;

  if (early) { pdl_wait(); pdl_trigger(); }

  unsigned qa[16][4];
  {
    const unsigned* q0 = reinterpret_cast<const unsigned*>(
        A.q16 + ((size_t)(vrow_all[0] ? tk[0] : 0) * Q35_NH + hd[0]) * D);
    const unsigned* q1 = reinterpret_cast<const unsigned*>(
        A.q16 + ((size_t)(vrow_all[1] ? tk[1] : 0) * Q35_NH + hd[1]) * D);
    #pragma unroll
    for (int ks = 0; ks < 16; ++ks) {
      qa[ks][0] = vrow_all[0] ? q0[ks * 8 + tig]     : 0u;
      qa[ks][1] = vrow_all[1] ? q1[ks * 8 + tig]     : 0u;
      qa[ks][2] = vrow_all[0] ? q0[ks * 8 + 4 + tig] : 0u;
      qa[ks][3] = vrow_all[1] ? q1[ks * 8 + 4 + tig] : 0u;
    }
  }

  for (int phase = 0; phase < n_phases; ++phase) {
    const int phase_thr = (phase == 0) ? tmin_cta : tmax_cta;
    bool vrow[2], self_[2];
    int  lo[2], ph[2];
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
      vrow[h]  = (n_phases == 1) ? vrow_all[h] : (vrow_all[h] && (loc_thr[h] == phase_thr));
      self_[h] = self_all[h] && vrow[h];
      lo[h]    = vrow[h] ? lo_all[h] : 0;
      ph[h]    = vrow[h] ? ph_all[h] : 0;
    }

    if (threadIdx.x == 0) { s_lo = 0x7fffffff; s_hi = 0; }
    __syncthreads();
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
      if (vrow[h] && ph[h] > lo[h]) {
        atomicMin(&s_lo, lo[h]);
        atomicMax(&s_hi, ph[h]);
      }
    }
    __syncthreads();

    const int klo    = s_lo;
    const int khi    = s_hi;
    const int tbeg   = (khi > klo) ? (klo / KVX_ATX_KT) * KVX_ATX_KT : 0;
    const int ntiles = (khi > klo) ? (khi - tbeg + KVX_ATX_KT - 1) / KVX_ATX_KT : 0;

    auto load_tile = [&](int t, int pt) {
      const int k0 = tbeg + t * KVX_ATX_KT;
#ifdef KVX_ROTG4
      if (kring_h != nullptr && k0 >= phase_thr) return;
#endif
      uint8_t* const pay = s_pay + (size_t)(t % NST) * 2 * KVX_ATX_KT * ROW_BYTES;
      uint16_t* const scl = s_scl + (size_t)(t % NST) * 2 * KVX_ATX_KT * 4;
      auto mine = [&](int kidx) { return pt == 0 || (pt == 1 ? kidx < base : kidx >= base); };
      for (int c = threadIdx.x; c < 2 * KVX_ATX_KT * VEC16_PER_ROW; c += blockDim.x) {
        const int kv  = c / (KVX_ATX_KT * VEC16_PER_ROW);
        const int rem = c - kv * (KVX_ATX_KT * VEC16_PER_ROW);
        const int key = rem / VEC16_PER_ROW;
        const int v16 = rem - key * VEC16_PER_ROW;
        uint8_t* const dst = pay + (size_t)(kv * KVX_ATX_KT + key) * ROW_BYTES + v16 * 16;
        const int kidx = k0 + key;
        if (kidx >= klo && kidx < khi) {
          if (mine(kidx)) kvx_cp16(dst, (kv ? vp_h : kp_h) + (size_t)kidx * ROW_BYTES + v16 * 16);
        } else if (pt != 2) {
          *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      for (int c = threadIdx.x; c < 2 * KVX_ATX_KT; c += blockDim.x) {
        const int kv   = c / KVX_ATX_KT;
        const int key  = c % KVX_ATX_KT;
        const int kidx = k0 + key;
        uint16_t* const dst = scl + (kv * KVX_ATX_KT + key) * 4;
        if (kidx >= klo && kidx < khi) {
          if (mine(kidx)) kvx_cp8(dst, (kv ? vps_h : kps_h) + (size_t)kidx * 4);
        } else if (pt != 2) {
          *reinterpret_cast<uint2*>(dst) = make_uint2(0u, 0u);
        }
      }
    };

    auto convert_own = [&](int b, int t) {
      const uint8_t* const pay = s_pay + (size_t)(t % NST) * 2 * KVX_ATX_KT * ROW_BYTES;
      const uint16_t* const scl = s_scl + (size_t)(t % NST) * 2 * KVX_ATX_KT * 4;
      uint16_t* const kb = kt_b + (size_t)b * 2 * KVX_ATX_KT * TL;
#ifdef KVX_ROTG4
      const int k0 = tbeg + t * KVX_ATX_KT;
      const int r0 = (kring_h != nullptr) ? (k0 % U.ring_cap) : 0;
      for (int idx = threadIdx.x; idx < 2 * KVX_ATX_KT * 32; idx += blockDim.x) {
        const int kv   = idx >> 10;
        const int key  = (idx >> 5) & 31;
        const int c    = idx & 31;
        const int kidx = k0 + key;
        uint4 u4;
        if (U.sink_n > 0 && kidx < U.sink_n) {
          if (kidx >= klo && kidx < khi) {
            u4 = *reinterpret_cast<const uint4*>((kv ? vsink_h : ksink_h) + (size_t)kidx * D + 8 * c);
          } else {
            u4 = make_uint4(0u, 0u, 0u, 0u);
          }
        } else if (kring_h != nullptr && kidx >= phase_thr) {
          if (kidx >= klo && kidx < khi) {
            u4 = *reinterpret_cast<const uint4*>((kv ? vring_h : kring_h) + (size_t)(r0 + key) * D + 8 * c);
          } else {
            u4 = make_uint4(0u, 0u, 0u, 0u);
          }
        } else {
          const uint32_t w32 = reinterpret_cast<const uint32_t*>(
              pay + (size_t)(kv * KVX_ATX_KT + key) * ROW_BYTES)[c];
          const uint16_t* sc_ptr = scl + (kv * KVX_ATX_KT + key) * 4;
          u4 = rotg4_decode_chunk8_bf16_u4_poly(w32, sc_ptr, c >> 2);
        }
        uint16_t* const row = kb + (size_t)(kv * KVX_ATX_KT + key) * TL;
        *reinterpret_cast<uint4*>(row + 8 * (c ^ (key & 7))) = u4;
      }
#else
      for (int idx = threadIdx.x; idx < 2 * KVX_ATX_KT * 32; idx += blockDim.x) {
        const int kv   = idx >> 10;
        const int key  = (idx >> 5) & 31;
        const int c    = idx & 31;
        const int band = c >> 3;
        const int g    = c & 7;
        const int bits = kv ? v_bits[band] : k_bits[band];
        const int boff = kv ? v_offs[band] : k_offs[band];
        const uint8_t* src_b = pay + (size_t)(kv * KVX_ATX_KT + key) * ROW_BYTES + boff;
        const uint16_t sb    = scl[(kv * KVX_ATX_KT + key) * 4 + band];
        const uint4 u4 = kvx_decode_chunk8_bf16_u4(src_b, bits, sb, g);
        uint16_t* const row = kb + (size_t)(kv * KVX_ATX_KT + key) * TL;
        *reinterpret_cast<uint4*>(row + 8 * (c ^ (key & 7))) = u4;
      }
#endif
    };

    for (int t = 0; t < min(ntiles, NST - 1); ++t) {
      load_tile(t, 0);
      kvx_commit();
    }

    if (0 < ntiles) {
      if (ntiles > 1) kvx_waitn<NST - 2>();
      else kvx_waitn<0>();
      __syncthreads();
      convert_own(0, 0);
      __syncthreads();
      if (NST - 1 < ntiles) {
        load_tile(NST - 1, 0);
        kvx_commit();
      }
    }

  const bool busy = __any_sync(0xffffffffu, vrow[0] || vrow[1]);
  float o[NB][4];
  #pragma unroll
  for (int n = 0; n < NB; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
  float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
  float s[JW][4], c0 = 1.f, c1 = 1.f;

  for (int t = 0; t <= ntiles; ++t) {
    __syncthreads();

    // 1. PV MMA for tile `t - 1` (reads `kt_b[(t - 1) & 1]`)
    if (busy && t >= 1) {
      float r0s = 0.f, r1s = 0.f;
      #pragma unroll
      for (int jj = 0; jj < 4; ++jj) {
        const float2 q = x_sm[jj];
        r0s += q.x; r1s += q.y;
      }
      r0s += __shfl_xor_sync(0xffffffffu, r0s, 1);
      r0s += __shfl_xor_sync(0xffffffffu, r0s, 2);
      r1s += __shfl_xor_sync(0xffffffffu, r1s, 1);
      r1s += __shfl_xor_sync(0xffffffffu, r1s, 2);
      l0 = l0 * c0 + r0s;
      l1 = l1 * c1 + r1s;
      if (__any_sync(0xffffffffu, c0 != 1.f || c1 != 1.f)) {
        #pragma unroll
        for (int n = 0; n < NB; ++n) {
          o[n][0] *= c0; o[n][1] *= c0;
          o[n][2] *= c1; o[n][3] *= c1;
        }
      }

      const uint16_t* const vs = kt_b + (size_t)((t - 1) & 1) * 2 * KVX_ATX_KT * TL + KVX_ATX_KT * TL;
      const int kt0_prev = tbeg + (t - 1) * KVX_ATX_KT;
      const bool pv_tile_anc = WITH_WK && ((anc_pack & 0x80000000u) != 0u) && (kt0_prev + KVX_ATX_KT > base);

      #pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        const uint2 pA = x_pf[2 * kk];
        const uint2 pB = x_pf[2 * kk + 1];
        const unsigned pa[4] = {pA.x, pA.y, pB.x, pB.y};

        unsigned sig0 = 0u, sig1 = 0u, m0_init = 0u, m1_init = 0u;
        const int k0_kk = kt0_prev + 16 * kk;
        if constexpr (WITH_WK) {
          if (pv_tile_anc) {
            auto mk_sig = [&](int h) -> unsigned {
              const int ah = (int)((anc_pack >> (8 * h)) & 0xffu);
              if (!ah) return 0u;
              const int mo = (int)((anc_pack >> (16 + 5 * h)) & 31u);
              const int mh = base + mo;
              const bool h0 = (ah & 0xf) && mh >= lo[h] && mh < ph[h] && mh >= k0_kk && mh < k0_kk + 16;
              const bool h1 = (ah >> 4)  && (mh + 1) >= lo[h] && (mh + 1) < ph[h] && (mh + 1) >= k0_kk && (mh + 1) < k0_kk + 16;
              return (h0 || h1) ? (((unsigned)mo << 8) | (unsigned)ah) : 0u;
            };
            sig0 = mk_sig(0); sig1 = mk_sig(1);
            m0_init = __ballot_sync(0xffffffffu, sig0 != 0u);
            m1_init = __ballot_sync(0xffffffffu, sig1 != 0u);
          }
        }

        #pragma unroll
        for (int q = 0; q < NB / 2; ++q) {
          const int np = (NB / 2) * part + q;
          if (np < np_end) {
            unsigned bb[4];
            const int r = 16 * kk + ((lane >> 3) & 1) * 8 + (lane & 7);
            const int c = 2 * np + (lane >> 4);
            kvx_ldm4t(bb, vs + r * TL + 8 * (c ^ (r & 7)));
            if constexpr (!WITH_WK) {
              kvx_atx_mma_bf16(o[2 * q],     pa, bb[0], bb[1]);
              kvx_atx_mma_bf16(o[2 * q + 1], pa, bb[2], bb[3]);
            } else if ((m0_init | m1_init) == 0u) {
              kvx_atx_mma_bf16(o[2 * q],     pa, bb[0], bb[1]);
              kvx_atx_mma_bf16(o[2 * q + 1], pa, bb[2], bb[3]);
            } else {
              float4 r0 = atx_pv_anc_kvx(
                  make_float4(o[2 * q][0], o[2 * q][1], o[2 * q][2], o[2 * q][3]),
                  pa[0], pa[1], pa[2], pa[3], bb[0], bb[1],
                  vp_h, vps_h, ROW_BYTES, v_prof, vsink_h, U.sink_n, vring_h, U.ring_cap, phase_thr,
                  base, k0_kk, 16 * np + gi, tig,
                  sig0, sig1, m0_init, m1_init);
              o[2 * q][0] = r0.x; o[2 * q][1] = r0.y; o[2 * q][2] = r0.z; o[2 * q][3] = r0.w;

              float4 r1 = atx_pv_anc_kvx(
                  make_float4(o[2 * q + 1][0], o[2 * q + 1][1], o[2 * q + 1][2], o[2 * q + 1][3]),
                  pa[0], pa[1], pa[2], pa[3], bb[2], bb[3],
                  vp_h, vps_h, ROW_BYTES, v_prof, vsink_h, U.sink_n, vring_h, U.ring_cap, phase_thr,
                  base, k0_kk, 16 * np + 8 + gi, tig,
                  sig0, sig1, m0_init, m1_init);
              o[2 * q + 1][0] = r1.x; o[2 * q + 1][1] = r1.y; o[2 * q + 1][2] = r1.z; o[2 * q + 1][3] = r1.w;
            }
          }
        }
      }
    }

    if (t == ntiles) break;

    // 2. QK^T MMA for tile `t` (reads `kt_b[t & 1]`)
    const int b = t & 1;
    if (busy) {
      const uint16_t* const ks = kt_b + (size_t)b * 2 * KVX_ATX_KT * TL;
      const int kt0 = tbeg + t * KVX_ATX_KT;
      float anc_sc[2][2];
      const bool qk_tile_anc = WITH_WK && ((anc_pack & 0x80000000u) != 0u) && (kt0 + KVX_ATX_KT > base);

      if constexpr (WITH_WK) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
          anc_sc[h][0] = -__int_as_float(0x7f800000u);
          anc_sc[h][1] = -__int_as_float(0x7f800000u);
        }
        if (qk_tile_anc) {
          const int wlo = kt0 + 8 * JW * part, whi = wlo + 8 * JW;
          int arow_in[2][2];
          #pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int ah = (int)((anc_pack >> (8 * h)) & 0xffu);
            const int mh = base + (int)((anc_pack >> (16 + 5 * h)) & 31u);
            #pragma unroll
            for (int ai = 0; ai < 2; ++ai) {
              const int arow = (ai == 0) ? (ah & 0xf) : (ah >> 4);
              const int akey = mh + ai;
              arow_in[h][ai] = (arow && akey >= lo[h] && akey < ph[h] && akey >= wlo && akey < whi) ? arow : 0;
            }
          }
          unsigned rem = __ballot_sync(0xffffffffu,
              (arow_in[0][0] | arow_in[0][1] | arow_in[1][0] | arow_in[1][1]) != 0);
          while (rem) {
            const int src = __ffs(rem) - 1;
            const int loc_r = arow_in[0][0] ? arow_in[0][0]
                            : (arow_in[0][1] ? arow_in[0][1]
                            : (arow_in[1][0] ? arow_in[1][0] : arow_in[1][1]));
            const int garow = __shfl_sync(0xffffffffu, loc_r, src);
            const size_t apos = (size_t)(base + garow);
            const uint8_t*  arow_pay = kp_h  + apos * ROW_BYTES;
            const uint16_t* arow_scl = kps_h + apos * 4;
#ifdef KVX_ROTG4
            const int gakey = base + (int)U.wk[garow];
            const bool use_ksink = (U.sink_n > 0) && (ksink_h != nullptr) && (gakey < U.sink_n);
            const bool use_kring = (!use_ksink) && (kring_h != nullptr) && (gakey >= phase_thr);
            const uint16_t* arow_sk = use_ksink ? (ksink_h + apos * D)
                                                : (use_kring ? (kring_h + (size_t)((int)apos % U.ring_cap) * D) : nullptr);
            auto load_k2 = [&](int d) -> unsigned {
              if (arow_sk != nullptr) return (unsigned)arow_sk[d] | ((unsigned)arow_sk[d + 1] << 16);
              return kvx_pack_bf16x2(rotg4_decode_single_elem(arow_pay, arow_scl, d),
                                     rotg4_decode_single_elem(arow_pay, arow_scl, d + 1));
            };
#endif
            float sa[4] = {0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (int kp = 0; kp < 8; ++kp) {
              if (kp < kp_end) {
                unsigned ba[4];
                const int d0 = 32 * kp + 2 * tig;
#ifdef KVX_ROTG4
                ba[0] = load_k2(d0 + 0);
                ba[1] = load_k2(d0 + 8);
                ba[2] = load_k2(d0 + 16);
                ba[3] = load_k2(d0 + 24);
#else
                ba[0] = kvx_pack_bf16x2(kvx_decode_single_elem(arow_pay, arow_scl, k_prof, d0 + 0),
                                        kvx_decode_single_elem(arow_pay, arow_scl, k_prof, d0 + 1));
                ba[1] = kvx_pack_bf16x2(kvx_decode_single_elem(arow_pay, arow_scl, k_prof, d0 + 8),
                                        kvx_decode_single_elem(arow_pay, arow_scl, k_prof, d0 + 9));
                ba[2] = kvx_pack_bf16x2(kvx_decode_single_elem(arow_pay, arow_scl, k_prof, d0 + 16),
                                        kvx_decode_single_elem(arow_pay, arow_scl, k_prof, d0 + 17));
                ba[3] = kvx_pack_bf16x2(kvx_decode_single_elem(arow_pay, arow_scl, k_prof, d0 + 24),
                                        kvx_decode_single_elem(arow_pay, arow_scl, k_prof, d0 + 25));
#endif
                kvx_atx_mma_bf16(sa, qa[2 * kp],     ba[0], ba[1]);
                kvx_atx_mma_bf16(sa, qa[2 * kp + 1], ba[2], ba[3]);
              }
            }
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
              const float sh = (h ? sa[2] : sa[0]) * 0.0625f;
              #pragma unroll
              for (int ai = 0; ai < 2; ++ai) {
                if (arow_in[h][ai] == garow) { anc_sc[h][ai] = sh; arow_in[h][ai] = 0; }
              }
            }
            rem = __ballot_sync(0xffffffffu,
                (arow_in[0][0] | arow_in[0][1] | arow_in[1][0] | arow_in[1][1]) != 0);
          }
        }
      }

      #pragma unroll
      for (int w = 0; w < JW; ++w) {
        const int j = JW * part + w;
        s[w][0] = s[w][1] = s[w][2] = s[w][3] = 0.f;
        #pragma unroll
        for (int kp = 0; kp < 8; ++kp) {
          if (kp < kp_end) {
            unsigned bb[4];
            const int r = 8 * j + (lane & 7);
            const int c = 4 * kp + (lane >> 3);
            kvx_ldm4(bb, ks + r * TL + 8 * (c ^ (r & 7)));
            kvx_atx_mma_bf16(s[w], qa[2 * kp],     bb[0], bb[1]);
            kvx_atx_mma_bf16(s[w], qa[2 * kp + 1], bb[2], bb[3]);
          }
        }
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
          const int kk = 8 * j + 2 * tig + (c & 1), key = kt0 + kk, h = c >> 1;
          float v = s[w][c] * 0.0625f;
          if (key >= lo[h] && key < ph[h]) {
            if constexpr (WITH_WK) {
              if (qk_tile_anc) {
                const int mh = base + (int)((anc_pack >> (16 + 5 * h)) & 31u);
                if (key >= mh) v = (key == mh) ? anc_sc[h][0] : anc_sc[h][1];
              }
            }
          } else {
            v = -__int_as_float(0x7f800000u);
          }
          s[w][c] = v;
        }
        x_mx[j] = make_float2(fmaxf(s[w][0], s[w][1]), fmaxf(s[w][2], s[w][3]));
      }
    }

    __syncthreads();

    // 3. Online Softmax for tile `t` (bit-exact across WPT = 2 & 4!)
    if (busy) {
      float x0 = m0, x1 = m1;
      #pragma unroll
      for (int jj = 0; jj < 4; ++jj) {
        const float2 q = x_mx[jj];
        x0 = fmaxf(x0, q.x);
        x1 = fmaxf(x1, q.y);
      }
      x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 1));
      x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 2));
      x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 1));
      x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 2));
      c0 = exp2f((m0 - x0) * KVX_ATX_LOG2E);
      c1 = exp2f((m1 - x1) * KVX_ATX_LOG2E);
      m0 = x0; m1 = x1;
      const float y0 = x0 * KVX_ATX_LOG2E, y1 = x1 * KVX_ATX_LOG2E;
      #pragma unroll
      for (int w = 0; w < JW; ++w) {
        const int j = JW * part + w;
        s[w][0] = exp2f(s[w][0] * KVX_ATX_LOG2E - y0);
        s[w][1] = exp2f(s[w][1] * KVX_ATX_LOG2E - y0);
        s[w][2] = exp2f(s[w][2] * KVX_ATX_LOG2E - y1);
        s[w][3] = exp2f(s[w][3] * KVX_ATX_LOG2E - y1);
        x_sm[j] = make_float2(s[w][0] + s[w][1], s[w][2] + s[w][3]);
        x_pf[j] = make_uint2(
            kvx_pack_bf16x2(s[w][0], s[w][1]),
            kvx_pack_bf16x2(s[w][2], s[w][3]));
      }
    }

    // Decode next tile while the subsequent compressed tile remains in flight.
    // Barriers protect cross-warp raw and decoded shared-memory reuse.
    if (t + 1 < ntiles) {
      if (t + 2 < ntiles) kvx_waitn<NST - 2>();
      else kvx_waitn<0>();
      __syncthreads();
      convert_own(b ^ 1, t + 1);
      __syncthreads();
      if (t + NST < ntiles) {
        load_tile(t + NST, 0);
        kvx_commit();
      }
    }
  }

  // 5. Exact causal diagonal `self_[h]` (`own[h]`) handling (identical rounding for M = 1..64!)
  if (busy) {
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
      const bool sf = self_[h];
      float pt = 0.f;
      if (sf) {
        const size_t row = (size_t)own[h];
        const uint8_t*  kr_pay = kp_h  + row * ROW_BYTES;
        const uint16_t* kr_scl = kps_h + row * 4;
#ifdef KVX_ROTG4
        const int self_log = len[h] - 1;
        const bool use_ks_sink = (U.sink_n > 0) && (ksink_h != nullptr) && (self_log < U.sink_n);
        const bool use_ks_ring = (!use_ks_sink) && (kring_h != nullptr) && (self_log >= phase_thr);
        const bool use_ks = use_ks_sink || use_ks_ring;
        const uint16_t* kr_sk = use_ks_sink ? (ksink_h + row * D)
                                            : (use_ks_ring ? (kring_h + (size_t)((int)row % U.ring_cap) * D) : nullptr);
#endif
        for (int kq = 0; kq < 16; ++kq) {
          const unsigned qlo = qa[kq][h], qhi = qa[kq][2 + h];
          const int d0 = 16 * kq + 2 * tig;
#ifdef KVX_ROTG4
          const float k0 = use_ks ? kvx_bf16_bits_to_f32(kr_sk[d0 + 0]) : rotg4_decode_single_elem(kr_pay, kr_scl, d0 + 0);
          const float k1 = use_ks ? kvx_bf16_bits_to_f32(kr_sk[d0 + 1]) : rotg4_decode_single_elem(kr_pay, kr_scl, d0 + 1);
          const float k2 = use_ks ? kvx_bf16_bits_to_f32(kr_sk[d0 + 8]) : rotg4_decode_single_elem(kr_pay, kr_scl, d0 + 8);
          const float k3 = use_ks ? kvx_bf16_bits_to_f32(kr_sk[d0 + 9]) : rotg4_decode_single_elem(kr_pay, kr_scl, d0 + 9);
#else
          const float k0 = kvx_decode_single_elem(kr_pay, kr_scl, k_prof, d0 + 0);
          const float k1 = kvx_decode_single_elem(kr_pay, kr_scl, k_prof, d0 + 1);
          const float k2 = kvx_decode_single_elem(kr_pay, kr_scl, k_prof, d0 + 8);
          const float k3 = kvx_decode_single_elem(kr_pay, kr_scl, k_prof, d0 + 9);
#endif
          pt = __fadd_rn(pt, __fmul_rn(kvx_bf_lo(qlo), k0));
          pt = __fadd_rn(pt, __fmul_rn(kvx_bf_hi(qlo), k1));
          pt = __fadd_rn(pt, __fmul_rn(kvx_bf_lo(qhi), k2));
          pt = __fadd_rn(pt, __fmul_rn(kvx_bf_hi(qhi), k3));
        }
      }
      pt = __fadd_rn(pt, __shfl_xor_sync(0xffffffffu, pt, 1));
      pt = __fadd_rn(pt, __shfl_xor_sync(0xffffffffu, pt, 2));
      if (sf) {
        const float sc = pt * 0.0625f;
        float& m = h ? m1 : m0;
        float& l = h ? l1 : l0;
        const float mn = fmaxf(m, sc);
        const float c  = exp2f((m - mn)  * KVX_ATX_LOG2E);
        const float p  = exp2f((sc - mn) * KVX_ATX_LOG2E);
        m = mn;
        l = l * c + p;
        const size_t row = (size_t)own[h];
        const uint8_t*  vr_pay = vp_h  + row * ROW_BYTES;
        const uint16_t* vr_scl = vps_h + row * 4;
#ifdef KVX_ROTG4
        const int self_log_v = len[h] - 1;
        const bool use_vs_sink = (U.sink_n > 0) && (vsink_h != nullptr) && (self_log_v < U.sink_n);
        const bool use_vs_ring = (!use_vs_sink) && (vring_h != nullptr) && (self_log_v >= phase_thr);
        const bool use_vs = use_vs_sink || use_vs_ring;
        const uint16_t* vr_sk = use_vs_sink ? (vsink_h + row * D)
                                            : (use_vs_ring ? (vring_h + (size_t)((int)row % U.ring_cap) * D) : nullptr);
#endif
        #pragma unroll
        for (int n = 0; n < NB; ++n) {
          const int d0 = 8 * (NB * part + n) + 2 * tig;
#ifdef KVX_ROTG4
          const float v0 = use_vs ? kvx_bf16_bits_to_f32(vr_sk[d0 + 0]) : rotg4_decode_single_elem(vr_pay, vr_scl, d0 + 0);
          const float v1 = use_vs ? kvx_bf16_bits_to_f32(vr_sk[d0 + 1]) : rotg4_decode_single_elem(vr_pay, vr_scl, d0 + 1);
#else
          const float v0 = kvx_decode_single_elem(vr_pay, vr_scl, v_prof, d0 + 0);
          const float v1 = kvx_decode_single_elem(vr_pay, vr_scl, v_prof, d0 + 1);
#endif
          o[n][2 * h + 0] = o[n][2 * h + 0] * c + p * v0;
          o[n][2 * h + 1] = o[n][2 * h + 1] * c + p * v1;
        }
      }
    }
  }

  // 6. Write partial outputs `pm`, `pl`, `pacc` for `q35_combine_kernel`
  #pragma unroll
  for (int h = 0; h < 2; ++h) {
    if (!vrow[h]) continue;
    const size_t pidx = ((size_t)tk[h] * A.splits + split) * Q35_NH + hd[h];
    if (tig == 0 && part == 0) {
      A.pm[pidx] = h ? m1 : m0;
      A.pl[pidx] = h ? l1 : l0;
    }
    float* const pa = A.pacc + pidx * D + 2 * tig;
    #pragma unroll
    for (int n = 0; n < NB; ++n) {
      *reinterpret_cast<float2*>(pa + 8 * (NB * part + n)) =
          make_float2(o[n][2 * h], o[n][2 * h + 1]);
    }
  }
  if (phase + 1 < n_phases) { kvx_waitn<0>(); __syncthreads(); }
  } // end phase loop
}

#endif // !KVX_ROTG4 && !YSKN_ROTG4_MS_TU

#ifdef KVX_ROTG4
#include "q35_atx_rotg4.cuh"
#include "q35_atx_rotg4_fa2.cuh"
#include "q35_atx_rotg4_volta.cuh"
#endif

#ifndef YSKN_ROTG4_MS_TU
void init_q35_atx_kvx_attrs() {
#ifdef KVX_ROTG4
  if (gpu_volta_path()) {
    init_q35_rotg4_volta_attrs();
    return;
  }
  init_q35_atx_rotg4_attrs();
  init_q35_atx_rotg4_fa2_attrs();
#else
  auto set_vsp = [](auto nw_tag, auto vsp_tag, auto rb_tag, auto wk_tag) {
    constexpr int  NW  = decltype(nw_tag)::value;
    constexpr int  VSP = decltype(vsp_tag)::value;
    constexpr int  RB  = decltype(rb_tag)::value;
    constexpr bool WK  = decltype(wk_tag)::value;
    constexpr size_t smem_bytes = kvx_vsp_smem_bytes<RB>();
    cudaFuncSetAttribute(q35_atx_kvx_vsp_kernel<NW, VSP, RB, WK>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes);
  };
  auto set_pf = [](auto rb_tag, auto wk_tag) {
    constexpr int  RB  = decltype(rb_tag)::value;
    constexpr bool WK  = decltype(wk_tag)::value;
    constexpr size_t smem_bytes =
        2 * 2 * KVX_ATX_KT * 256 * sizeof(uint16_t) +
        (size_t)3 * 2 * KVX_ATX_KT * RB +
        (size_t)3 * 2 * KVX_ATX_KT * 4 * sizeof(uint16_t);
    cudaFuncSetAttribute(q35_atx_kvx_kernel<6, 3, RB, WK>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes);
  };
  auto set_all_nw = [&](auto rb_tag, auto wk_tag) {
    set_vsp(std::integral_constant<int, 1>{}, std::integral_constant<int, 4>{}, rb_tag, wk_tag);
    set_vsp(std::integral_constant<int, 3>{}, std::integral_constant<int, 4>{}, rb_tag, wk_tag);
    set_vsp(std::integral_constant<int, 6>{}, std::integral_constant<int, 2>{}, rb_tag, wk_tag);
    set_pf(rb_tag, wk_tag);
  };
  set_all_nw(std::integral_constant<int, 96>{},  std::false_type{});
  set_all_nw(std::integral_constant<int, 96>{},  std::true_type{});
  set_all_nw(std::integral_constant<int, 128>{}, std::false_type{});
  set_all_nw(std::integral_constant<int, 128>{}, std::true_type{});
#endif
}

static bool dispatch_q35_atx_kvx_impl(const Q35AtxKvxArgs& U, cudaStream_t st, bool allow_head_first) {
#ifdef KVX_ROTG4
  if (gpu_volta_path()) return launch_q35_atx_rotg4_volta(U, st);
  return launch_q35_atx_rotg4_impl(U, st, allow_head_first);
#else
  (void)allow_head_first;
  const int  M       = U.a.M;
  const bool with_wk = (U.wk != nullptr);

  auto dispatch_vsp = [&](auto nw_tag, auto vsp_tag, auto rb_tag, auto wk_tag) {
    constexpr int  NW  = decltype(nw_tag)::value;
    constexpr int  VSP = decltype(vsp_tag)::value;
    constexpr int  RB  = decltype(rb_tag)::value;
    constexpr bool WK  = decltype(wk_tag)::value;
    constexpr int  TPC = (NW == 1) ? 2 : ((NW == 3) ? 8 : 16);
    constexpr size_t smem_bytes = kvx_vsp_smem_bytes<RB>();
    auto kern = q35_atx_kvx_vsp_kernel<NW, VSP, RB, WK>;
    const dim3 grid((M + TPC - 1) / TPC, U.a.splits, Q35_KVH);
    const dim3 block(NW * VSP * 32);
    launch_k(kern, grid, block, smem_bytes, st, U);
  };

  auto dispatch_pf = [&](auto rb_tag, auto wk_tag) {
    constexpr int  RB  = decltype(rb_tag)::value;
    constexpr bool WK  = decltype(wk_tag)::value;
    constexpr size_t smem_bytes =
        2 * 2 * KVX_ATX_KT * 256 * sizeof(uint16_t) +
        (size_t)3 * 2 * KVX_ATX_KT * RB +
        (size_t)3 * 2 * KVX_ATX_KT * 4 * sizeof(uint16_t);
    auto kern = q35_atx_kvx_kernel<6, 3, RB, WK>;
    const dim3 grid((M + 15) / 16, U.a.splits, Q35_KVH);
    const dim3 block(6 * 32);
    launch_k(kern, grid, block, smem_bytes, st, U);
  };

  auto dispatch_m = [&](auto rb_tag, auto wk_tag) {
    if (M <= 2)       dispatch_vsp(std::integral_constant<int, 1>{}, std::integral_constant<int, 4>{}, rb_tag, wk_tag);
    else if (M <= 8)  dispatch_vsp(std::integral_constant<int, 3>{}, std::integral_constant<int, 4>{}, rb_tag, wk_tag);
    else if (M <= 16) dispatch_vsp(std::integral_constant<int, 6>{}, std::integral_constant<int, 2>{}, rb_tag, wk_tag);
    else              dispatch_pf(rb_tag, wk_tag);
  };

  if (U.row_stride == 96) {
    if (with_wk) dispatch_m(std::integral_constant<int, 96>{}, std::true_type{});
    else         dispatch_m(std::integral_constant<int, 96>{}, std::false_type{});
  } else {
    if (with_wk) dispatch_m(std::integral_constant<int, 128>{}, std::true_type{});
    else         dispatch_m(std::integral_constant<int, 128>{}, std::false_type{});
  }
  return false;
#endif
}

void launch_q35_atx_kvx(const Q35AtxKvxArgs& U, cudaStream_t st) {
  dispatch_q35_atx_kvx_impl(U, st, false);
}

bool launch_q35_prefill_atx_kvx(const Q35AtxKvxArgs& U, cudaStream_t st) {
  return dispatch_q35_atx_kvx_impl(U, st, q35_prefill_v2());
}

inline void kvx_append_wk_copy(
    std::vector<WkCopy>& tab, uint8_t* kp, uint8_t* vp, uint16_t* kps, uint16_t* vps,
    int n_kvh, int max_ctx, int row_stride_bytes) {
  for (int h = 0; h < n_kvh; ++h) {
    tab.push_back({(unsigned long long)(kp  + (size_t)h * max_ctx * row_stride_bytes), row_stride_bytes, 0});
    tab.push_back({(unsigned long long)(vp  + (size_t)h * max_ctx * row_stride_bytes), row_stride_bytes, 0});
    tab.push_back({(unsigned long long)(kps + (size_t)h * max_ctx * 4), 8, 0});
    tab.push_back({(unsigned long long)(vps + (size_t)h * max_ctx * 4), 8, 0});
  }
}

#ifdef KVX_ROTG4
__global__ void __launch_bounds__(32) rotg4_ring_commit_kernel(
    const uint16_t* __restrict__ pf_k, const uint16_t* __restrict__ pf_v,
    uint16_t* __restrict__ dst_k, uint16_t* __restrict__ dst_v,
    const int* __restrict__ d_base_s, int src_off, int pf_cap, int ring_cap, int dst_pos_off, int kvh_n) {
  pdl_wait(); pdl_trigger();
  const int t   = blockIdx.x;
  const int kv  = blockIdx.y / kvh_n;
  const int kvh = blockIdx.y % kvh_n;
  const int c   = threadIdx.x; // 0..31 -> 32 x uint4 = 512 bytes = 256 bf16
  const int dst_slot = (*d_base_s + dst_pos_off + t) % ring_cap;
  const uint16_t* src = (kv ? pf_v : pf_k) + ((size_t)kvh * pf_cap + (src_off + t)) * Q35_HD;
  uint16_t*       dst = (kv ? dst_v : dst_k) + ((size_t)kvh * ring_cap + dst_slot) * Q35_HD;
  reinterpret_cast<uint4*>(dst)[c] = reinterpret_cast<const uint4*>(src)[c];
}

void launch_rotg4_ring_commit(
    const uint16_t* pf_k, const uint16_t* pf_v,
    uint16_t* dst_k, uint16_t* dst_v,
    const int* d_base_s, int src_off, int n_rows, int pf_cap, int ring_cap, cudaStream_t st, int dst_pos_off, int kvh_n) {
  if (n_rows <= 0 || ring_cap <= 0 || !pf_k || !dst_k) return;
  launch_k(rotg4_ring_commit_kernel, dim3(n_rows, 2 * kvh_n), dim3(32), 0, st,
           pf_k, pf_v, dst_k, dst_v, d_base_s, src_off, pf_cap, ring_cap, dst_pos_off, kvh_n);
}
#endif
#endif // !YSKN_ROTG4_MS_TU

} // namespace yskn
