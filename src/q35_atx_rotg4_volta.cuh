#if defined(YSKN_HIP_RDNA4)   // AMD RDNA 4 (gfx1200 / gfx1201): the version written for its 64 KiB LDS and WMMA layout
#include "hip/rdna4/q35_atx_rotg4_volta.cuh"
#else
// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
// ============================================================================
// q35_atx_rotg4_volta.cuh — Native Volta (sm_70) RotG4 4-bit Attention Kernels
//
// Zero-PTX (no sm_80+ mma/ldmatrix/cp.async/bf16), zero-spill, V100-optimized:
//   1. q35_atx_rotg4_volta_decode_kernel<WITH_WK> (M <= 2):
//        - 192 thr (6 warps = 6 GQA heads), 34.8 KB SMEM -> 2 CTAs/SM on V100
//        - Cooperative RotG4 -> half2 decode once per tile, bank-conflict-free
//        - Full sink + ring + WITH_WK omega-tree + self_ + TP=2 support
//   2. q35_atx_rotg4_volta_wmma_kernel<WITH_WK> (M = 3..64):
//        - 192 thr (6 warps = 3 M-tiles x 2 D-halves), 52.3 KB SMEM
//        - Native nvcuda::wmma FP16->FP32 (HMMA.884 on V100) for QK^T & PV
//        - Architecture-independent SMEM tile handoff (sm_70 & sm_120 identical)
//        - Full sink + ring + multi-phase loc_thr + WITH_WK + self_ + TP=2
//   3. q35_fa_volta_rotg4_kernel (M >= 128 Prefill FA2):
//        - 384 thr (12 warps = 6 M-tiles x 2 D-halves), 86.0 KB dynamic SMEM (<= 96 KB)
//        - Native nvcuda::wmma FP16->FP32 + fused WHT256/gate/WHT512/INT8 epilogue
//        - Full sink + ring + pf_kring/pf_vring + causal + TP=2 support
// ============================================================================
#pragma once

#if defined(KVX_ROTG4) && !defined(YSKN_ROTG4_MS_TU)

namespace {

__device__ __forceinline__ __half2 r4_v_bf2_to_h2(unsigned bf2) {
  float lo = __uint_as_float(bf2 << 16);
  float hi = __uint_as_float(bf2 & 0xFFFF0000u);
  lo = fminf(fmaxf(lo, -65504.0f), 65504.0f);
  hi = fminf(fmaxf(hi, -65504.0f), 65504.0f);
  return __floats2half2_rn(lo, hi);
}

__device__ __forceinline__ void r4_v_init_tables(uint32_t* plut_h2, __half2* s_rg) {
  for (int idx = threadIdx.x; idx < 512; idx += blockDim.x) {
    const int mode = idx >> 8;
    const int byte = idx & 255;
    const uint16_t* tbl = mode ? R4_M4_BF16 : R4_G4_BF16;
    const float lo = yskn_kvx::kvx_bf16_bits_to_f32(tbl[byte & 15]);
    const float hi = yskn_kvx::kvx_bf16_bits_to_f32(tbl[byte >> 4]);
    const __half2 h2 = __floats2half2_rn(lo, hi);
    uint32_t bits;
    memcpy(&bits, &h2, 4);
    plut_h2[idx] = bits;
  }
  for (int i = threadIdx.x; i < 64; i += blockDim.x) {
    // Exact power-of-2 scale r_g / 64.0f keeps max |val| = 15 * 63/64 = 14.765 in FP16
    const float f = static_cast<float>(i) * 0.015625f;
    s_rg[i] = __floats2half2_rn(f, f);
  }
}

__device__ __forceinline__ float r4_v_scale_base(uint64_t pk, float extra_mul) {
  return r4_scale_base(pk, extra_mul * 64.0f);
}

__device__ __forceinline__ __half2 r4_v_hmul2_u32(uint32_t plut_bits, __half2 rg_h2) {
  __half2 a;
  memcpy(&a, &plut_bits, 4);
  return __hmul2(a, rg_h2);
}

__device__ __forceinline__ float r4_v_decode_elem_h(
    const uint8_t* pay, const uint16_t scl[4], int dim,
    const uint32_t* plut_h2, const __half2* s_rg) {
  uint64_t pk;
  memcpy(&pk, scl, 8);
  const float base = r4_v_scale_base(pk, 1.0f);
  if (base == 0.0f) return 0.0f;
  const uint32_t rg = (uint32_t)((pk >> (16 + 6 * (dim >> 5))) & 63ull);
  if (rg == 0u) return 0.0f;
  const int mode = (int)((pk >> 15) & 1ull);
  const __half2 v2 = r4_v_hmul2_u32(plut_h2[(mode << 8) | pay[dim >> 1]], s_rg[rg]);
  const float2 f2 = __half22float2(v2);
  return __fmul_rn((dim & 1) ? f2.y : f2.x, base);
}

// Helper: decode a single physical KV row `phys` (logical key `kidx`) into 128 half2s
// at `dst_h2[0..127]`, returning the per-row FP32 scale (`extra_mul` for BF16/RotG4).
// Called cooperatively or by a single thread/warp; here per-lane (32 threads/row) or per-thread (128 half2s).
__device__ __forceinline__ float r4_v_row_scale_check(
    int kidx, int klo, int khi, int sink_n, int phase_thr,
    const uint16_t* sink_h, const uint16_t* ring_h,
    const uint16_t* scl_h, size_t phys, float extra_mul) {
  if (kidx < klo || kidx >= khi) return 0.0f;
  const bool in_sink = (sink_n > 0 && sink_h != nullptr && kidx < sink_n);
  const bool in_ring = (!in_sink && ring_h != nullptr && kidx >= phase_thr);
  if (in_sink || in_ring) return extra_mul;
  uint64_t pk;
  memcpy(&pk, scl_h + phys * 4, 8);
  return r4_v_scale_base(pk, extra_mul);
}

// ============================================================================
// Kernel 1: Volta Decode RotG4 Attention (`M <= 2`)
//   Grid:  (M, splits, kvh_n)
//   Block: 192 threads = 6 warps (1 warp per GQA query head h = 0..5)
//   SMEM:  35,328 B (34.5 KB) -> 2 CTAs/SM on V100 (96 KB SMEM)
// ============================================================================
template <bool WITH_WK>
__global__ void __launch_bounds__(192, 2)
q35_atx_rotg4_volta_decode_kernel(Q35AtxKvxArgs U) {
  constexpr int G = Q35_NH / Q35_KVH; // 6
  constexpr int D = R4_D;             // 256
  constexpr int D2 = D / 2;           // 128 half2

  __shared__ __align__(16) __half2 sK[R4_KT][D2]; // 16,384 B
  __shared__ __align__(16) __half2 sV[R4_KT][D2]; // 16,384 B
  __shared__ __align__(16) uint32_t plut_h2[512]; //  2,048 B
  __shared__ __align__(16) __half2 s_rg[64];      //    256 B
  __shared__ float s_ksc[R4_KT];                  //    128 B
  __shared__ float s_vsc[R4_KT];                  //    128 B

  const Q35AttnArgs& A = U.a;
  const int tk    = (int)blockIdx.x;
  const int split = (int)blockIdx.y;
  const int kvh   = (int)blockIdx.z;
  const int tid   = (int)threadIdx.x;
  const int warp  = tid >> 5;  // 0..5 = head within GQA group
  const int lane  = tid & 31;  // 0..31 -> dims 2*(lane + 32*j) + {0,1}

  if (tk >= A.M) return;

  const int base = *A.d_pos;
  const int dp   = (WITH_WK && U.wk) ? (int)U.wk[tk] : tk;
  const int len  = base + dp + 1;
  const int own  = base + tk;
  const int S    = (A.splits_short > 0 && len < A.long_len) ? A.splits_short : A.splits;
  if (split >= S) return;

  const bool has_ring = (U.local_shift > 0 && U.kring != nullptr);
  int loc_thr = 0x7fffffff;
  if (has_ring) {
    const int qb = (len - 1) >> U.local_shift;
    loc_thr = (qb > 1) ? ((qb - 1) << U.local_shift) : 0;
  }
  int lo = 0, hi = 0;
  kvx_split_bounds(len, S, split, loc_thr, has_ring, lo, hi);
  const int ph = max(lo, min(hi, len - 1));
  const bool self_ = (lo <= len - 1) && (len - 1 < hi);

  // Ancestor override (same for all 6 GQA heads of this single token `tk`!)
  int anc_mh = 0x7fffffff, anc_r0 = 0, anc_r1 = 0;
  if constexpr (WITH_WK) {
    if (U.wk && U.wk[48] == 2) {
      const uint32_t ah = (uint32_t)U.wk[112 + tk];
      if (ah) {
        anc_mh = base + ((int)U.wk[96 + tk] & 31);
        anc_r0 = (int)(ah & 0xfu);
        anc_r1 = (int)(ah >> 4);
      }
    }
  }

  r4_v_init_tables(plut_h2, s_rg);
  __syncthreads();

  const int nh = (A.tp == 2) ? (Q35_NH / 2) : Q35_NH;
  const int hd = kvh * G + warp;
  const uint32_t* const q_bf2 = reinterpret_cast<const uint32_t*>(
      A.q16 + ((size_t)tk * nh + hd) * D);
  __half2 q_h2[4];
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    q_h2[j] = r4_v_bf2_to_h2(__ldg(q_bf2 + lane + 32 * j));
  }

  const size_t kvh_off_pay  = (size_t)kvh * A.max_ctx * R4_PB;
  const size_t kvh_off_scl  = (size_t)kvh * A.max_ctx * 4;
  const size_t kvh_off_sink = (size_t)kvh * U.sink_cap * D;
  const size_t kvh_off_ring = (size_t)kvh * U.ring_cap * D;
  const uint8_t*  const kp_h    = U.kp       + kvh_off_pay;
  const uint8_t*  const vp_h    = U.vp       + kvh_off_pay;
  const uint16_t* const kps_h   = U.kps_bf16 + kvh_off_scl;
  const uint16_t* const vps_h   = U.vps_bf16 + kvh_off_scl;
  const uint16_t* const ksink_h = U.ksink ? (U.ksink + kvh_off_sink) : nullptr;
  const uint16_t* const vsink_h = U.vsink ? (U.vsink + kvh_off_sink) : nullptr;
  const uint16_t* const kring_h = U.kring ? (U.kring + kvh_off_ring) : nullptr;
  const uint16_t* const vring_h = U.vring ? (U.vring + kvh_off_ring) : nullptr;

  float o[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float m = -1e30f;
  float l = 0.0f;

  const int tbeg   = (ph > lo) ? (lo / R4_KT) * R4_KT : 0;
  const int ntiles = (ph > lo) ? (ph - tbeg + R4_KT - 1) / R4_KT : 0;

  for (int t = 0; t < ntiles; ++t) {
    const int kt0 = tbeg + t * R4_KT;

    // 1. Cooperative decode of 32 K + 32 V rows into bank-conflict-free sK / sV
    for (int idx = tid; idx < R4_KT * 32; idx += 192) {
      const int key  = idx >> 5;
      const int c    = idx & 31; // 4 half2s = 8 dims = 4 RotG4 bytes
      const int kidx = kt0 + key;
      if (kidx < lo || kidx >= ph) {
        const __half2 z = __floats2half2_rn(0.f, 0.f);
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
          sK[key][4 * c + b] = z;
          sV[key][4 * c + b] = z;
        }
        if (c == 0) { s_ksc[key] = 0.0f; s_vsc[key] = 0.0f; }
        continue;
      }
      int phys = kidx;
      if constexpr (WITH_WK) {
        if (kidx == anc_mh && anc_r0) phys = base + anc_r0;
        else if (kidx == anc_mh + 1 && anc_r1) phys = base + anc_r1;
      }
      const bool in_ksink = (U.sink_n > 0 && ksink_h != nullptr && kidx < U.sink_n);
      const bool in_kring = (!in_ksink && kring_h != nullptr && kidx >= loc_thr);
      if (in_ksink || in_kring) {
        const uint16_t* const src = in_ksink
            ? (ksink_h + (size_t)phys * D + 8 * c)
            : (kring_h + (size_t)(phys % U.ring_cap) * D + 8 * c);
        const uint4 u4 = __ldg(reinterpret_cast<const uint4*>(src));
        sK[key][4 * c + 0] = r4_v_bf2_to_h2(u4.x);
        sK[key][4 * c + 1] = r4_v_bf2_to_h2(u4.y);
        sK[key][4 * c + 2] = r4_v_bf2_to_h2(u4.z);
        sK[key][4 * c + 3] = r4_v_bf2_to_h2(u4.w);
        if (c == 0) s_ksc[key] = 0.0625f;
      } else {
        uint64_t pk;
        memcpy(&pk, kps_h + (size_t)phys * 4, 8);
        const uint32_t* const tab = plut_h2 + (((pk >> 15) & 1u) << 8);
        const __half2 rg_h2 = s_rg[(pk >> (16 + 6 * (c >> 2))) & 63ull];
        const uint32_t w32 = __ldg(reinterpret_cast<const uint32_t*>(kp_h + (size_t)phys * R4_PB) + c);
        sK[key][4 * c + 0] = r4_v_hmul2_u32(tab[ w32        & 0xFFu], rg_h2);
        sK[key][4 * c + 1] = r4_v_hmul2_u32(tab[(w32 >>  8) & 0xFFu], rg_h2);
        sK[key][4 * c + 2] = r4_v_hmul2_u32(tab[(w32 >> 16) & 0xFFu], rg_h2);
        sK[key][4 * c + 3] = r4_v_hmul2_u32(tab[(w32 >> 24) & 0xFFu], rg_h2);
        if (c == 0) s_ksc[key] = r4_v_scale_base(pk, 0.0625f);
      }

      const bool in_vsink = (U.sink_n > 0 && vsink_h != nullptr && kidx < U.sink_n);
      const bool in_vring = (!in_vsink && vring_h != nullptr && kidx >= loc_thr);
      if (in_vsink || in_vring) {
        const uint16_t* const src = in_vsink
            ? (vsink_h + (size_t)phys * D + 8 * c)
            : (vring_h + (size_t)(phys % U.ring_cap) * D + 8 * c);
        const uint4 u4 = __ldg(reinterpret_cast<const uint4*>(src));
        sV[key][4 * c + 0] = r4_v_bf2_to_h2(u4.x);
        sV[key][4 * c + 1] = r4_v_bf2_to_h2(u4.y);
        sV[key][4 * c + 2] = r4_v_bf2_to_h2(u4.z);
        sV[key][4 * c + 3] = r4_v_bf2_to_h2(u4.w);
        if (c == 0) s_vsc[key] = 1.0f;
      } else {
        uint64_t pk;
        memcpy(&pk, vps_h + (size_t)phys * 4, 8);
        const uint32_t* const tab = plut_h2 + (((pk >> 15) & 1u) << 8);
        const __half2 rg_h2 = s_rg[(pk >> (16 + 6 * (c >> 2))) & 63ull];
        const uint32_t w32 = __ldg(reinterpret_cast<const uint32_t*>(vp_h + (size_t)phys * R4_PB) + c);
        sV[key][4 * c + 0] = r4_v_hmul2_u32(tab[ w32        & 0xFFu], rg_h2);
        sV[key][4 * c + 1] = r4_v_hmul2_u32(tab[(w32 >>  8) & 0xFFu], rg_h2);
        sV[key][4 * c + 2] = r4_v_hmul2_u32(tab[(w32 >> 16) & 0xFFu], rg_h2);
        sV[key][4 * c + 3] = r4_v_hmul2_u32(tab[(w32 >> 24) & 0xFFu], rg_h2);
        if (c == 0) s_vsc[key] = r4_v_scale_base(pk, 1.0f);
      }
    }
    __syncthreads();

    // 2. QK^T for all 32 keys (native half2 HMUL2 + FP32 accumulation -> lane k holds score k)
    float my_sc = -__int_as_float(0x7f800000u);
    #pragma unroll
    for (int k = 0; k < R4_KT; ++k) {
      const int kidx = kt0 + k;
      if (kidx >= lo && kidx < ph) {
        const float2 p0 = __half22float2(__hmul2(q_h2[0], sK[k][lane]));
        const float2 p1 = __half22float2(__hmul2(q_h2[1], sK[k][lane + 32]));
        const float2 p2 = __half22float2(__hmul2(q_h2[2], sK[k][lane + 64]));
        const float2 p3 = __half22float2(__hmul2(q_h2[3], sK[k][lane + 96]));
        float dot = (p0.x + p0.y) + (p1.x + p1.y) + (p2.x + p2.y) + (p3.x + p3.y);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          dot += __shfl_xor_sync(0xffffffffu, dot, off);
        }
        if (lane == k) my_sc = __fmul_rn(dot, s_ksc[k]);
      }
    }

    // 3. Tile online softmax (1 rescale of o[0..7] per 32 keys!)
    float mx = my_sc;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    const float mn = fmaxf(m, mx);
    const float c  = exp2f((m - mn) * R4_LOG2E);
    const float p  = exp2f(my_sc * R4_LOG2E - mn * R4_LOG2E);
    float rsum = p;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) rsum += __shfl_xor_sync(0xffffffffu, rsum, off);
    m = mn;
    l = l * c + rsum;
    if (c != 1.0f) {
      #pragma unroll
      for (int i = 0; i < 8; ++i) o[i] *= c;
    }

    // 4. PV accumulate (bank-conflict-free sV reads, FP32 FMA)
    const float pv_lane = __fmul_rn(p, s_vsc[lane]);
    #pragma unroll
    for (int k = 0; k < R4_KT; ++k) {
      const float pv = __shfl_sync(0xffffffffu, pv_lane, k);
      if (pv != 0.0f) {
        const float2 v0 = __half22float2(sV[k][lane]);
        const float2 v1 = __half22float2(sV[k][lane + 32]);
        const float2 v2 = __half22float2(sV[k][lane + 64]);
        const float2 v3 = __half22float2(sV[k][lane + 96]);
        o[0] = fmaf(pv, v0.x, o[0]); o[1] = fmaf(pv, v0.y, o[1]);
        o[2] = fmaf(pv, v1.x, o[2]); o[3] = fmaf(pv, v1.y, o[3]);
        o[4] = fmaf(pv, v2.x, o[4]); o[5] = fmaf(pv, v2.y, o[5]);
        o[6] = fmaf(pv, v3.x, o[6]); o[7] = fmaf(pv, v3.y, o[7]);
      }
    }
    __syncthreads();
  }

  // 5. Exact causal diagonal `self_`
  if (self_) {
    const size_t row = (size_t)own;
    const int self_log = len - 1;
    const bool use_ks_sink = (U.sink_n > 0) && (ksink_h != nullptr) && (self_log < U.sink_n);
    const bool use_ks_ring = (!use_ks_sink) && (kring_h != nullptr) && (self_log >= loc_thr);
    const bool use_ks = use_ks_sink || use_ks_ring;
    const uint16_t* const kr_sk = use_ks_sink
        ? (ksink_h + row * D)
        : (use_ks_ring ? (kring_h + (size_t)((int)row % U.ring_cap) * D) : nullptr);
    const uint8_t*  const kr_pay = kp_h  + row * R4_PB;
    const uint16_t* const kr_scl = kps_h + row * 4;

    float pt = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int d0 = 2 * (lane + 32 * j);
      const float2 qf = __half22float2(q_h2[j]);
      const float k0 = use_ks ? yskn_kvx::kvx_bf16_bits_to_f32(kr_sk[d0 + 0])
                              : r4_v_decode_elem_h(kr_pay, kr_scl, d0 + 0, plut_h2, s_rg);
      const float k1 = use_ks ? yskn_kvx::kvx_bf16_bits_to_f32(kr_sk[d0 + 1])
                              : r4_v_decode_elem_h(kr_pay, kr_scl, d0 + 1, plut_h2, s_rg);
      pt = fmaf(qf.x, k0, pt);
      pt = fmaf(qf.y, k1, pt);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) pt += __shfl_xor_sync(0xffffffffu, pt, off);

    const float sc = pt * 0.0625f;
    const float mn = fmaxf(m, sc);
    const float c  = exp2f((m - mn) * R4_LOG2E);
    const float p  = exp2f((sc - mn) * R4_LOG2E);
    m = mn;
    l = l * c + p;

    const bool use_vs_sink = (U.sink_n > 0) && (vsink_h != nullptr) && (self_log < U.sink_n);
    const bool use_vs_ring = (!use_vs_sink) && (vring_h != nullptr) && (self_log >= loc_thr);
    const bool use_vs = use_vs_sink || use_vs_ring;
    const uint16_t* const vr_sk = use_vs_sink
        ? (vsink_h + row * D)
        : (use_vs_ring ? (vring_h + (size_t)((int)row % U.ring_cap) * D) : nullptr);
    const uint8_t*  const vr_pay = vp_h  + row * R4_PB;
    const uint16_t* const vr_scl = vps_h + row * 4;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int d0 = 2 * (lane + 32 * j);
      const float v0 = use_vs ? yskn_kvx::kvx_bf16_bits_to_f32(vr_sk[d0 + 0])
                              : r4_v_decode_elem_h(vr_pay, vr_scl, d0 + 0, plut_h2, s_rg);
      const float v1 = use_vs ? yskn_kvx::kvx_bf16_bits_to_f32(vr_sk[d0 + 1])
                              : r4_v_decode_elem_h(vr_pay, vr_scl, d0 + 1, plut_h2, s_rg);
      o[2 * j + 0] = o[2 * j + 0] * c + p * v0;
      o[2 * j + 1] = o[2 * j + 1] * c + p * v1;
    }
  }

  // 6. Write partials consumed by `launch_q35_combine`
  const size_t pidx = ((size_t)tk * A.splits + split) * nh + hd;
  if (lane == 0) {
    A.pm[pidx] = m;
    A.pl[pidx] = l;
  }
  float* const pa = A.pacc + pidx * D;
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int d0 = 2 * (lane + 32 * j);
    *reinterpret_cast<float2*>(pa + d0) = make_float2(o[2 * j + 0], o[2 * j + 1]);
  }
}

// ============================================================================
// Kernel 2: Volta WMMA RotG4 Attention (`M = 3..64`, Spec Decode / Chunk Prefill)
//   Grid:  ((M + 7) / 8, splits, kvh_n)
//   Block: 192 threads = 6 warps (3 M-tiles of 16 Q-rows x 2 D-halves of 128 dims)
//   SMEM:  54,272 B (53.0 KB <= 96 KB V100 & <= 64 KB AMD LDS)
// ============================================================================
constexpr size_t r4_volta_wmma_smem() {
  return (size_t)48 * R4_D * sizeof(half)       // sQ   [48][256] = 24,576 B
       + (size_t)R4_KT * R4_D * sizeof(half)    // sKV  [32][256] = 16,384 B (K then V)
       + (size_t)48 * R4_KT * sizeof(float)     // sS_f [48][32]  =  6,144 B (aliases s_ep[6][256]!)
       + (size_t)48 * R4_KT * sizeof(half)      // sP_h [48][32]  =  3,072 B
       + (size_t)512 * sizeof(uint32_t)         // plut [512]     =  2,048 B
       + (size_t)64 * sizeof(__half2)           // s_rg [64]      =    256 B
       + (size_t)2 * R4_KT * sizeof(float)      // s_ksc, s_vsc   =    256 B
       + (size_t)4 * 48 * sizeof(float);        // s_m,s_l,s_c,s_pm =  768 B
} // = 53,504 B (52.25 KB)

#if defined(__HIP_PLATFORM_AMD__)
static_assert(r4_volta_wmma_smem() + 16 <= 65536, "Volta WMMA RotG4 LDS exceeds AMD 64 KiB limit");
#else
static_assert(r4_volta_wmma_smem() + 16 <= 98304, "Volta WMMA RotG4 SMEM exceeds V100 96 KiB limit");
#endif

template <bool WITH_WK>
__global__ void __launch_bounds__(192, 1)
q35_atx_rotg4_volta_wmma_kernel(Q35AtxKvxArgs U) {
  using namespace nvcuda;
  constexpr int TPC = 8;
  constexpr int BM  = 48; // 8 tokens x 6 GQA heads = 3 M-tiles of 16
  constexpr int G   = Q35_NH / Q35_KVH; // 6
  constexpr int D   = R4_D;             // 256

  extern __shared__ __align__(16) uint8_t sm_dyn[];
  __shared__ int s_lo, s_hi, s_tmin, s_tmax;

  half*     const sQ      = reinterpret_cast<half*>(sm_dyn);
  half*     const sKV     = sQ + BM * D;
  float*    const sS_f    = reinterpret_cast<float*>(sKV + R4_KT * D);
  half*     const sP_h    = reinterpret_cast<half*>(sS_f + BM * R4_KT);
  uint32_t* const plut_h2 = reinterpret_cast<uint32_t*>(sP_h + BM * R4_KT);
  __half2*  const s_rg    = reinterpret_cast<__half2*>(plut_h2 + 512);
  float*    const s_ksc   = reinterpret_cast<float*>(s_rg + 64);
  float*    const s_vsc   = s_ksc + R4_KT;
  float*    const s_m     = s_vsc + R4_KT;
  float*    const s_l     = s_m + BM;
  float*    const s_c     = s_l + BM;
  float*    const s_pm    = s_c + BM;
  // s_ep[6][256] aliases sS_f[48][32] (exact same 6,144 B!) during PV!
  float*    const s_ep    = sS_f;

  const Q35AttnArgs& A = U.a;
  const int t0    = (int)blockIdx.x * TPC;
  const int split = (int)blockIdx.y;
  const int kvh   = (int)blockIdx.z;
  const int tid   = (int)threadIdx.x;
  const int warp  = tid >> 5;   // 0..5
  const int lane  = tid & 31;   // 0..31
  const int tile  = warp >> 1;  // 0..2 (M-tile of 16 Q-rows)
  const int part  = warp & 1;   // 0..1 (D-half of 128 dims; or K-half of 16 keys)
  const int base  = *A.d_pos;
  const int nh    = (A.tp == 2) ? (Q35_NH / 2) : Q35_NH;

  r4_v_init_tables(plut_h2, s_rg);

  auto row_info = [&](int r) -> R4Row {
    R4Row rv{};
    rv.tk = t0 + r / G;
    rv.hd = kvh * G + (r % G);
    rv.v  = (r < BM) && (rv.tk < A.M);
    const int dp = rv.v ? ((WITH_WK && U.wk) ? (int)U.wk[rv.tk] : rv.tk) : -1;
    rv.len = rv.v ? (base + dp + 1) : 0;
    rv.own = base + rv.tk;
    const int S = (A.splits_short > 0 && rv.len < A.long_len) ? A.splits_short : A.splits;
    rv.act = rv.v && (split < S);
    const bool has_ring = (U.local_shift > 0 && U.kring != nullptr);
    if (rv.v && has_ring) {
      const int qb = (rv.len - 1) >> U.local_shift;
      rv.loc_thr = (qb > 1) ? ((qb - 1) << U.local_shift) : 0;
    } else {
      rv.loc_thr = 0x7fffffff;
    }
    int hi = 0;
    kvx_split_bounds(rv.len, S, split, rv.loc_thr, has_ring, rv.lo, hi);
    rv.ph    = max(rv.lo, min(hi, rv.len - 1));
    rv.self_ = rv.v && (rv.lo <= rv.len - 1) && (rv.len - 1 < hi);
    return rv;
  };

  // Check if any row in this CTA is active for this split
  bool any_act = false;
  if (tid < BM) {
    const R4Row rr = row_info(tid);
    any_act = rr.act;
  }
  if (!__syncthreads_or(any_act)) return;

  // Determine ring threshold phases (1 or 2)
  if (tid == 0) { s_tmin = 0x7fffffff; s_tmax = 0; }
  __syncthreads();
  if (U.local_shift > 0 && U.kring != nullptr) {
    if (tid < BM) {
      const R4Row rr = row_info(tid);
      if (rr.v) { atomicMin(&s_tmin, rr.loc_thr); atomicMax(&s_tmax, rr.loc_thr); }
    }
  } else if (tid == 0) {
    s_tmin = 0x7fffffff; s_tmax = 0x7fffffff;
  }
  __syncthreads();
  const int tmin_cta = s_tmin;
  const int tmax_cta = s_tmax;
  const int n_phases = (tmin_cta == tmax_cta) ? 1 : 2;

  // Load all 48 Q-rows ONCE into sQ[48][256] as half
  for (int idx = tid; idx < BM * 32; idx += 192) {
    const int r = idx >> 5;
    const int c = idx & 31;
    const int tk = t0 + r / G;
    const int hd = kvh * G + (r % G);
    __half2* const dst = reinterpret_cast<__half2*>(sQ + (size_t)r * D + 8 * c);
    if (tk < A.M) {
      const uint4 q4 = __ldg(reinterpret_cast<const uint4*>(
          A.q16 + ((size_t)tk * nh + hd) * D + 8 * c));
      dst[0] = r4_v_bf2_to_h2(q4.x);
      dst[1] = r4_v_bf2_to_h2(q4.y);
      dst[2] = r4_v_bf2_to_h2(q4.z);
      dst[3] = r4_v_bf2_to_h2(q4.w);
    } else {
      const __half2 z = __floats2half2_rn(0.f, 0.f);
      dst[0] = z; dst[1] = z; dst[2] = z; dst[3] = z;
    }
  }

  const size_t kvh_off_pay  = (size_t)kvh * A.max_ctx * R4_PB;
  const size_t kvh_off_scl  = (size_t)kvh * A.max_ctx * 4;
  const size_t kvh_off_sink = (size_t)kvh * U.sink_cap * D;
  const size_t kvh_off_ring = (size_t)kvh * U.ring_cap * D;
  const uint8_t*  const kp_h    = U.kp       + kvh_off_pay;
  const uint8_t*  const vp_h    = U.vp       + kvh_off_pay;
  const uint16_t* const kps_h   = U.kps_bf16 + kvh_off_scl;
  const uint16_t* const vps_h   = U.vps_bf16 + kvh_off_scl;
  const uint16_t* const ksink_h = U.ksink ? (U.ksink + kvh_off_sink) : nullptr;
  const uint16_t* const vsink_h = U.vsink ? (U.vsink + kvh_off_sink) : nullptr;
  const uint16_t* const kring_h = U.kring ? (U.kring + kvh_off_ring) : nullptr;
  const uint16_t* const vring_h = U.vring ? (U.vring + kvh_off_ring) : nullptr;

  const bool has_wk_anc = WITH_WK && (U.wk != nullptr) && (U.wk[48] == 2);

  for (int phase = 0; phase < n_phases; ++phase) {
    const int phase_thr = (phase == 0) ? tmin_cta : tmax_cta;
    if (tid == 0) { s_lo = 0x7fffffff; s_hi = 0; }
    if (tid < BM) { s_m[tid] = -1e30f; s_l[tid] = 0.0f; s_c[tid] = 1.0f; s_pm[tid] = 0.0f; }
    __syncthreads();
    if (tid < BM) {
      const R4Row rr = row_info(tid);
      if (rr.v && (n_phases == 1 || rr.loc_thr == phase_thr) && rr.ph > rr.lo) {
        atomicMin(&s_lo, rr.lo);
        atomicMax(&s_hi, rr.ph);
      }
    }
    __syncthreads();

    const int klo    = s_lo;
    const int khi    = s_hi;
    const int tbeg   = (khi > klo) ? (klo / R4_KT) * R4_KT : 0;
    const int ntiles = (khi > klo) ? (khi - tbeg + R4_KT - 1) / R4_KT : 0;

    // 8 col blocks of 16 dims = 128 dims/warp; 8 entries/lane per col block
    float o[8][8];
    #pragma unroll
    for (int n = 0; n < 8; ++n)
      #pragma unroll
      for (int k = 0; k < 8; ++k) o[n][k] = 0.0f;

    auto decode_kv_tile = [&](int kv, int kt0) {
      const uint8_t*  const p_h    = kv ? vp_h    : kp_h;
      const uint16_t* const scl_h  = kv ? vps_h   : kps_h;
      const uint16_t* const sink_h = kv ? vsink_h : ksink_h;
      const uint16_t* const ring_h = kv ? vring_h : kring_h;
      float*          const out_sc = kv ? s_vsc   : s_ksc;
      const float           emul   = kv ? 1.0f    : 0.0625f;
      for (int idx = tid; idx < R4_KT * 32; idx += 192) {
        const int key  = idx >> 5;
        const int c    = idx & 31;
        const int kidx = kt0 + key;
        __half2* const dst = reinterpret_cast<__half2*>(sKV + (size_t)key * D + 8 * c);
        if (kidx < klo || kidx >= khi) {
          const __half2 z = __floats2half2_rn(0.f, 0.f);
          dst[0] = z; dst[1] = z; dst[2] = z; dst[3] = z;
          if (c == 0) out_sc[key] = 0.0f;
          continue;
        }
        const bool in_sink = (U.sink_n > 0 && sink_h != nullptr && kidx < U.sink_n);
        const bool in_ring = (!in_sink && ring_h != nullptr && kidx >= phase_thr);
        if (in_sink || in_ring) {
          const uint16_t* const src = in_sink
              ? (sink_h + (size_t)kidx * D + 8 * c)
              : (ring_h + (size_t)(kidx % U.ring_cap) * D + 8 * c);
          const uint4 u4 = __ldg(reinterpret_cast<const uint4*>(src));
          dst[0] = r4_v_bf2_to_h2(u4.x);
          dst[1] = r4_v_bf2_to_h2(u4.y);
          dst[2] = r4_v_bf2_to_h2(u4.z);
          dst[3] = r4_v_bf2_to_h2(u4.w);
          if (c == 0) out_sc[key] = emul;
        } else {
          uint64_t pk;
          memcpy(&pk, scl_h + (size_t)kidx * 4, 8);
          const uint32_t* const tab = plut_h2 + (((pk >> 15) & 1u) << 8);
          const __half2 rg_h2 = s_rg[(pk >> (16 + 6 * (c >> 2))) & 63ull];
          const uint32_t w32 = __ldg(reinterpret_cast<const uint32_t*>(p_h + (size_t)kidx * R4_PB) + c);
          dst[0] = r4_v_hmul2_u32(tab[ w32        & 0xFFu], rg_h2);
          dst[1] = r4_v_hmul2_u32(tab[(w32 >>  8) & 0xFFu], rg_h2);
          dst[2] = r4_v_hmul2_u32(tab[(w32 >> 16) & 0xFFu], rg_h2);
          dst[3] = r4_v_hmul2_u32(tab[(w32 >> 24) & 0xFFu], rg_h2);
          if (c == 0) out_sc[key] = r4_v_scale_base(pk, emul);
        }
      }
    };

    for (int t = 0; t < ntiles; ++t) {
      const int kt0 = tbeg + t * R4_KT;

      // 1. Decode K(t) -> sKV[32][256]
      decode_kv_tile(0, kt0);
      __syncthreads();

      // 2. QK^T via WMMA FP16->FP32: warp (tile, part) computes 16 Q-rows x 16 K-keys
      {
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_frag;
        wmma::fill_fragment(s_frag, 0.0f);
        #pragma unroll 4
        for (int dk = 0; dk < D; dk += 16) {
          wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> qf;
          wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> kf;
          wmma::load_matrix_sync(qf, sQ  + (size_t)(16 * tile) * D + dk, D);
          wmma::load_matrix_sync(kf, sKV + (size_t)(16 * part) * D + dk, D);
          wmma::mma_sync(s_frag, qf, kf, s_frag);
        }
        wmma::store_matrix_sync(sS_f + (size_t)(16 * tile) * R4_KT + 16 * part,
                                s_frag, R4_KT, wmma::mem_row_major);
      }
      __syncthreads();

      // 3. Decode V(t) -> sKV[32][256] (sKV is no longer needed for K!)
      decode_kv_tile(1, kt0);
      __syncthreads();

      // 4. Online Softmax across 48 rows (each of 6 warps handles 8 rows, 32 lanes = 32 keys!)
      //    Also handles WITH_WK anchor score override & saves anchor weights in regs if needed.
      float anc_p[8][2];
      int   anc_row[8][2];
      int   anc_key[8][2];
      if constexpr (WITH_WK) {
        #pragma unroll
        for (int rr = 0; rr < 8; ++rr) {
          anc_p[rr][0] = anc_p[rr][1] = 0.0f;
          anc_row[rr][0] = anc_row[rr][1] = 0;
          anc_key[rr][0] = anc_key[rr][1] = -1;
        }
      }
      const bool tile_may_anc = has_wk_anc && (kt0 + R4_KT > base);

      for (int rr = 0; rr < 8; ++rr) {
        const int r = 8 * warp + rr;
        const R4Row ri = row_info(r);
        const bool vr = ri.v && (n_phases == 1 || ri.loc_thr == phase_thr);
        if (!vr) {
          sP_h[(size_t)r * R4_KT + lane] = __float2half(0.0f);
          if (lane == 0) { s_c[r] = 1.0f; s_pm[r] = 0.0f; }
          continue;
        }
        const int kidx = kt0 + lane;
        float sc = -__int_as_float(0x7f800000u);
        if (kidx >= ri.lo && kidx < ri.ph) {
          sc = __fmul_rn(sS_f[(size_t)r * R4_KT + lane], s_ksc[lane]);
        }

        // Exact WITH_WK anchor score replacement (at most 2 keys in the tail tile!)
        int my_a0 = 0, my_a1 = 0, my_mh = 0x7fffffff;
        if constexpr (WITH_WK) {
          if (tile_may_anc) {
            const uint32_t ah = (uint32_t)U.wk[112 + ri.tk];
            if (ah) {
              my_mh = base + ((int)U.wk[96 + ri.tk] & 31);
              my_a0 = (int)(ah & 0xfu);
              my_a1 = (int)(ah >> 4);
              for (int ai = 0; ai < 2; ++ai) {
                const int arow = (ai == 0) ? my_a0 : my_a1;
                const int akey = my_mh + ai;
                if (arow && akey >= ri.lo && akey < ri.ph && akey >= kt0 && akey < kt0 + R4_KT) {
                  const size_t apos = (size_t)(base + arow);
                  const bool use_ks = (U.sink_n > 0 && ksink_h != nullptr && akey < U.sink_n);
                  const bool use_kr = (!use_ks && kring_h != nullptr && akey >= phase_thr);
                  const uint16_t* const kbf = use_ks
                      ? (ksink_h + apos * D)
                      : (use_kr ? (kring_h + (size_t)((int)apos % U.ring_cap) * D) : nullptr);
                  const uint8_t*  const apay = kp_h  + apos * R4_PB;
                  const uint16_t* const ascl = kps_h + apos * 4;
                  float dot = 0.0f;
                  #pragma unroll
                  for (int j = 0; j < 8; ++j) {
                    const int d = lane + 32 * j;
                    const float qv = __half2float(sQ[(size_t)r * D + d]);
                    const float kv = (use_ks || use_kr)
                        ? yskn_kvx::kvx_bf16_bits_to_f32(kbf[d])
                        : r4_v_decode_elem_h(apay, ascl, d, plut_h2, s_rg);
                    dot = fmaf(qv, kv, dot);
                  }
                  #pragma unroll
                  for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
                  if (lane == akey - kt0) sc = dot * 0.0625f;
                  anc_row[rr][ai] = arow;
                  anc_key[rr][ai] = akey;
                }
              }
            }
          }
        }

        float mx = sc;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
        const float m_old = s_m[r];
        const float mn = fmaxf(m_old, mx);
        const float c  = exp2f((m_old - mn) * R4_LOG2E);
        const float p  = exp2f(sc * R4_LOG2E - mn * R4_LOG2E);
        float rsum = p;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) rsum += __shfl_xor_sync(0xffffffffu, rsum, off);

        float pv = __fmul_rn(p, s_vsc[lane]);
        if constexpr (WITH_WK) {
          if (anc_row[rr][0] && kidx == anc_key[rr][0]) { anc_p[rr][0] = p; pv = 0.0f; }
          if (anc_row[rr][1] && kidx == anc_key[rr][1]) { anc_p[rr][1] = p; pv = 0.0f; }
          // Broadcast anchor p across warp so lane can also save or we store to sP_h=0 and handle below
          if (anc_row[rr][0]) anc_p[rr][0] = __shfl_sync(0xffffffffu, anc_p[rr][0], anc_key[rr][0] - kt0);
          if (anc_row[rr][1]) anc_p[rr][1] = __shfl_sync(0xffffffffu, anc_p[rr][1], anc_key[rr][1] - kt0);
        }
        float pm = pv;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) pm = fmaxf(pm, __shfl_xor_sync(0xffffffffu, pm, off));
        const float pinv = (pm > 0.0f) ? __fdiv_rn(1.0f, pm) : 0.0f;
        sP_h[(size_t)r * R4_KT + lane] = __float2half_rn(__fmul_rn(pv, pinv));
        if (lane == 0) {
          s_m[r]  = mn;
          s_l[r]  = s_l[r] * c + rsum;
          s_c[r]  = c;
          s_pm[r] = pm;
        }
      }
      __syncthreads();

      // 5. PV via WMMA FP16->FP32: warp (tile, part) owns 16 Q-rows x 128 dims (8 col blocks)
      //    s_ep[warp][256] aliases sS_f (6,144 B total for all 6 warps!) -> zero extra SMEM!
      float* const my_ep = s_ep + (size_t)warp * 256;
      #pragma unroll 1
      for (int n = 0; n < 8; ++n) {
        const int d_col = 128 * part + 16 * n;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> pv_frag;
        wmma::fill_fragment(pv_frag, 0.0f);
        #pragma unroll
        for (int kk = 0; kk < R4_KT; kk += 16) {
          wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> pf;
          wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> vf;
          wmma::load_matrix_sync(pf, sP_h + (size_t)(16 * tile) * R4_KT + kk, R4_KT);
          wmma::load_matrix_sync(vf, sKV  + (size_t)kk * D + d_col, D);
          wmma::mma_sync(pv_frag, pf, vf, pv_frag);
        }
        wmma::store_matrix_sync(my_ep, pv_frag, 16, wmma::mem_row_major);
        __syncwarp();
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
          const int idx = k * 32 + lane;
          const int r   = 16 * tile + (idx >> 4);
          o[n][k] = fmaf(s_pm[r], my_ep[idx], o[n][k] * s_c[r]);
        }
        __syncwarp();
      }

      // 6. Exact WITH_WK anchor V accumulation (only on tail tile when anchor present!)
      if constexpr (WITH_WK) {
        if (tile_may_anc) {
          // Use s_ep[0..47] via s_m? No, compute directly per owned row (16*tile + (idx>>4))!
          // Wait: anc_p was computed in warp-by-8-row order, so write anc_p into sP_h (now free!)
          // after syncing, or store anc info cleanly:
          __syncthreads();
          float* const s_anc_p = sS_f; // 48 * 2 floats = 384 B
          int*   const s_anc_r = reinterpret_cast<int*>(s_anc_p + BM * 2);
          int*   const s_anc_k = s_anc_r + BM * 2;
          if (lane == 0) {
            for (int rr = 0; rr < 8; ++rr) {
              const int r = 8 * warp + rr;
              s_anc_p[2 * r + 0] = anc_p[rr][0];
              s_anc_p[2 * r + 1] = anc_p[rr][1];
              s_anc_r[2 * r + 0] = anc_row[rr][0];
              s_anc_r[2 * r + 1] = anc_row[rr][1];
              s_anc_k[2 * r + 0] = anc_key[rr][0];
              s_anc_k[2 * r + 1] = anc_key[rr][1];
            }
          }
          __syncthreads();
          #pragma unroll
          for (int k = 0; k < 8; ++k) {
            const int idx = k * 32 + lane;
            const int r   = 16 * tile + (idx >> 4);
            const int c16 = idx & 15;
            for (int ai = 0; ai < 2; ++ai) {
              const int arow = s_anc_r[2 * r + ai];
              if (!arow) continue;
              const float ap = s_anc_p[2 * r + ai];
              if (ap == 0.0f) continue;
              const int akey = s_anc_k[2 * r + ai];
              const size_t apos = (size_t)(base + arow);
              const bool use_vs = (U.sink_n > 0 && vsink_h != nullptr && akey < U.sink_n);
              const bool use_vr = (!use_vs && vring_h != nullptr && akey >= phase_thr);
              const uint16_t* const vbf = use_vs
                  ? (vsink_h + apos * D)
                  : (use_vr ? (vring_h + (size_t)((int)apos % U.ring_cap) * D) : nullptr);
              const uint8_t*  const vpay = vp_h  + apos * R4_PB;
              const uint16_t* const vscl = vps_h + apos * 4;
              #pragma unroll
              for (int n = 0; n < 8; ++n) {
                const int d = 128 * part + 16 * n + c16;
                const float vv = (use_vs || use_vr)
                    ? yskn_kvx::kvx_bf16_bits_to_f32(vbf[d])
                    : r4_v_decode_elem_h(vpay, vscl, d, plut_h2, s_rg);
                o[n][k] = fmaf(ap, vv, o[n][k]);
              }
            }
          }
        }
      }
      __syncthreads();
    } // end KV tiles

    // 7. Exact causal diagonal `self_` (computed cooperatively by warps 0..5 across 48 rows)
    //    Store `self_c[48]` and `self_p[48]` in `s_c` and `s_pm` so both D-halves apply identically!
    for (int rr = 0; rr < 8; ++rr) {
      const int r = 8 * warp + rr;
      const R4Row ri = row_info(r);
      const bool sf = ri.v && (n_phases == 1 || ri.loc_thr == phase_thr) && ri.self_;
      if (!sf) {
        if (lane == 0) { s_c[r] = 1.0f; s_pm[r] = 0.0f; }
        continue;
      }
      const size_t row = (size_t)ri.own;
      const int self_log = ri.len - 1;
      const bool use_ks_sink = (U.sink_n > 0) && (ksink_h != nullptr) && (self_log < U.sink_n);
      const bool use_ks_ring = (!use_ks_sink) && (kring_h != nullptr) && (self_log >= phase_thr);
      const bool use_ks = use_ks_sink || use_ks_ring;
      const uint16_t* const kr_sk = use_ks_sink
          ? (ksink_h + row * D)
          : (use_ks_ring ? (kring_h + (size_t)((int)row % U.ring_cap) * D) : nullptr);
      const uint8_t*  const kr_pay = kp_h  + row * R4_PB;
      const uint16_t* const kr_scl = kps_h + row * 4;
      float pt = 0.0f;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int d = lane + 32 * j;
        const float qv = __half2float(sQ[(size_t)r * D + d]);
        const float kv = use_ks ? yskn_kvx::kvx_bf16_bits_to_f32(kr_sk[d])
                                : r4_v_decode_elem_h(kr_pay, kr_scl, d, plut_h2, s_rg);
        pt = fmaf(qv, kv, pt);
      }
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) pt += __shfl_xor_sync(0xffffffffu, pt, off);
      if (lane == 0) {
        const float sc = pt * 0.0625f;
        const float m_old = s_m[r];
        const float mn = fmaxf(m_old, sc);
        const float c  = exp2f((m_old - mn) * R4_LOG2E);
        const float p  = exp2f((sc - mn) * R4_LOG2E);
        s_m[r]  = mn;
        s_l[r]  = s_l[r] * c + p;
        s_c[r]  = c;
        s_pm[r] = p;
      }
    }
    __syncthreads();

    // 8. Apply `self_` V update + write partials to A.pm, A.pl, A.pacc
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int idx = k * 32 + lane;
      const int r   = 16 * tile + (idx >> 4);
      const int c16 = idx & 15;
      const R4Row ri = row_info(r);
      const bool vr = ri.v && (n_phases == 1 || ri.loc_thr == phase_thr);
      if (!vr) continue;

      const float c_sf = s_c[r];
      const float p_sf = s_pm[r];
      const bool sf = ri.self_;
      const size_t row = (size_t)ri.own;
      const int self_log = ri.len - 1;
      const bool use_vs_sink = sf && (U.sink_n > 0) && (vsink_h != nullptr) && (self_log < U.sink_n);
      const bool use_vs_ring = sf && (!use_vs_sink) && (vring_h != nullptr) && (self_log >= phase_thr);
      const bool use_vs = use_vs_sink || use_vs_ring;
      const uint16_t* const vr_sk = use_vs_sink
          ? (vsink_h + row * D)
          : (use_vs_ring ? (vring_h + (size_t)((int)row % U.ring_cap) * D) : nullptr);
      const uint8_t*  const vr_pay = vp_h  + row * R4_PB;
      const uint16_t* const vr_scl = vps_h + row * 4;

      const size_t pidx = ((size_t)ri.tk * A.splits + split) * nh + ri.hd;
      if (part == 0 && c16 == 0) {
        A.pm[pidx] = s_m[r];
        A.pl[pidx] = s_l[r];
      }
      float* const pa = A.pacc + pidx * D;
      #pragma unroll
      for (int n = 0; n < 8; ++n) {
        const int d = 128 * part + 16 * n + c16;
        float ov = o[n][k];
        if (sf) {
          const float vv = use_vs ? yskn_kvx::kvx_bf16_bits_to_f32(vr_sk[d])
                                  : r4_v_decode_elem_h(vr_pay, vr_scl, d, plut_h2, s_rg);
          ov = ov * c_sf + p_sf * vv;
        }
        pa[d] = ov;
      }
    }
    if (phase + 1 < n_phases) __syncthreads();
  }
}

// ============================================================================
// Kernel 3: Volta Prefill FA2 RotG4 Attention (`M >= 128`, Fused Epilogue!)
//   CUDA V100: Grid ((M+15)/16, 1, kvh_n), Block 384 (12 warps), 88,080 B SMEM (<= 96 KiB)
//   AMD HIP:   Grid ((M+ 7)/ 8, 1, kvh_n), Block 192 ( 6 warps), 53,520 B LDS  (<= 64 KiB)
// ============================================================================
#if defined(__HIP_PLATFORM_AMD__)
constexpr int R4_VFA2_BQ      = 8;              // 8 tokens/CTA -> 48 Q-rows
constexpr int R4_VFA2_BM      = R4_VFA2_BQ * 6; // 48 (3 M-tiles x 2 D-halves = 6 Wave32 waves)
constexpr int R4_VFA2_NT      = 192;
constexpr int R4_VFA2_EP_TOKS = 2;              // 4 epilogue passes x 2 tokens = 8 tokens
#else
constexpr int R4_VFA2_BQ      = R4_FA2_BQ;      // 16 tokens/CTA -> 96 Q-rows
constexpr int R4_VFA2_BM      = R4_FA2_BM;      // 96 (6 M-tiles x 2 D-halves = 12 warps)
constexpr int R4_VFA2_NT      = 384;
constexpr int R4_VFA2_EP_TOKS = 4;              // 4 epilogue passes x 4 tokens = 16 tokens
#endif
constexpr int R4_VFA2_EP_ROWS = R4_VFA2_EP_TOKS * 6; // 12 (AMD) / 24 (CUDA)

constexpr size_t r4_volta_fa2_smem() {
  return (size_t)R4_VFA2_BM * R4_D * sizeof(half)        // sQ   [48|96][256] = 24,576 | 49,152 B
       + (size_t)R4_FA2_BN16 * R4_D * sizeof(half)       // sKV  [32][256]    = 16,384 B
       + (size_t)R4_VFA2_BM * R4_FA2_BN16 * sizeof(float) // sS_f [48|96][32] =  6,144 | 12,288 B (aliases s_ep!)
       + (size_t)R4_VFA2_BM * R4_FA2_BN16 * sizeof(half)  // sP_h [48|96][32] =  3,072 |  6,144 B
       + (size_t)512 * sizeof(uint32_t)                  // plut [512]        =  2,048 B
       + (size_t)64 * sizeof(__half2)                    // s_rg [64]         =    256 B
       + (size_t)2 * R4_FA2_BN16 * sizeof(float)         // s_ksc, s_vsc      =    256 B
       + (size_t)4 * R4_VFA2_BM * sizeof(float)          // s_m,s_l,s_c,s_pm  =    768 |  1,536 B
       + (size_t)4 * sizeof(int);                        // s_meta [4]        =     16 B
} // = 53,520 B (52.27 KiB <= 64 KiB AMD LDS) | 88,080 B (86.02 KiB <= 96 KiB V100 SMEM)

#if defined(__HIP_PLATFORM_AMD__)
static_assert(r4_volta_fa2_smem() <= 65536, "Volta FA2 RotG4 LDS exceeds AMD 64 KiB limit");
#else
static_assert(r4_volta_fa2_smem() <= 98304, "Volta FA2 RotG4 SMEM exceeds V100 96 KiB limit");
#endif
static_assert((size_t)(R4_VFA2_NT / 32) * 256 == (size_t)R4_VFA2_BM * R4_FA2_BN16,
              "Volta FA2 s_ep does not match sS_f");
static_assert((size_t)R4_VFA2_EP_ROWS * R4_D * sizeof(float) <=
              r4_volta_fa2_smem() - (size_t)3 * R4_VFA2_BM * sizeof(float) - (size_t)4 * sizeof(int),
              "Volta FA2 s_out overlaps s_l");

__global__ void __launch_bounds__(R4_VFA2_NT, 1)
q35_fa_volta_rotg4_kernel(Q35PfFa2Args A) {
  using namespace nvcuda;
  constexpr int BM = R4_VFA2_BM;  // 48 (AMD) / 96 (CUDA)
  constexpr int BN = R4_FA2_BN16; // 32
  constexpr int G  = Q35_NH / Q35_KVH; // 6
  constexpr int D  = R4_D;             // 256

  extern __shared__ __align__(16) uint8_t sm_dyn[];
  half*     const sQ      = reinterpret_cast<half*>(sm_dyn);
  half*     const sKV     = sQ + BM * D;
  float*    const sS_f    = reinterpret_cast<float*>(sKV + BN * D);
  half*     const sP_h    = reinterpret_cast<half*>(sS_f + BM * BN);
  uint32_t* const plut_h2 = reinterpret_cast<uint32_t*>(sP_h + BM * BN);
  __half2*  const s_rg    = reinterpret_cast<__half2*>(plut_h2 + 512);
  float*    const s_ksc   = reinterpret_cast<float*>(s_rg + 64);
  float*    const s_vsc   = s_ksc + BN;
  float*    const s_m     = s_vsc + BN;
  float*    const s_l     = s_m + BM;
  float*    const s_c     = s_l + BM;
  float*    const s_pm    = s_c + BM;
  int*      const s_meta  = reinterpret_cast<int*>(s_pm + BM);
  float*    const s_ep    = sS_f; // 6*256 (AMD) / 12*256 (CUDA) floats

  const int tid   = (int)threadIdx.x;
  const int warp  = tid >> 5;   // 0..5 (AMD) / 0..11 (CUDA)
  const int lane  = tid & 31;   // 0..31
  const int tile  = warp >> 1;  // 0..2 (AMD) / 0..5 (CUDA) (M-tile of 16 Q-rows)
  const int part  = warp & 1;   // 0..1 (D-half of 128 dims; or K-half of 16 keys)
  const int q_blk = (int)gridDim.x - 1 - (int)blockIdx.x;
  const int t0    = q_blk * R4_VFA2_BQ;
  const int kvh   = (int)blockIdx.z;
  const int nh    = (A.tp == 2) ? (Q35_NH / 2) : Q35_NH;

  r4_v_init_tables(plut_h2, s_rg);
  const bool has_ring = (A.local_shift > 0 && (A.kring != nullptr || A.pf_kring != nullptr));
  if (tid == 0) {
    const int base   = *A.d_pos;
    const int tk_max = min(t0 + R4_VFA2_BQ - 1, A.M - 1);
    const int khi_v  = base + tk_max + 1;
    const int ntil_v = (khi_v + BN - 1) / BN;
    int lt_v = 0x7fffffff;
    if (has_ring) {
      const int qb = (base + t0) >> A.local_shift;
      lt_v = (qb > 1) ? ((qb - 1) << A.local_shift) : 0;
    }
    s_meta[0] = base;
    s_meta[1] = khi_v;
    s_meta[2] = ntil_v;
    s_meta[3] = lt_v;
  }
  if (tid < BM) {
    s_m[tid]  = -1e30f;
    s_l[tid]  = 0.0f;
    s_c[tid]  = 1.0f;
    s_pm[tid] = 0.0f;
  }

  // Load all BM Q-rows ONCE into sQ[BM][256] as half
  for (int idx = tid; idx < BM * 32; idx += R4_VFA2_NT) {
    const int r  = idx >> 5;
    const int c  = idx & 31;
    const int tk = t0 + r / G;
    const int hd = kvh * G + (r % G);
    __half2* const dst = reinterpret_cast<__half2*>(sQ + (size_t)r * D + 8 * c);
    if (tk < A.M) {
      const uint4 q4 = __ldg(reinterpret_cast<const uint4*>(
          A.q16 + ((size_t)tk * nh + hd) * D + 8 * c));
      dst[0] = r4_v_bf2_to_h2(q4.x);
      dst[1] = r4_v_bf2_to_h2(q4.y);
      dst[2] = r4_v_bf2_to_h2(q4.z);
      dst[3] = r4_v_bf2_to_h2(q4.w);
    } else {
      const __half2 z = __floats2half2_rn(0.f, 0.f);
      dst[0] = z; dst[1] = z; dst[2] = z; dst[3] = z;
    }
  }
  __syncthreads();

  const int base_l = s_meta[0];
  const int khi_l  = s_meta[1];
  const int ntiles = s_meta[2];
  const int lt_l   = s_meta[3];

  const uint8_t*  const kp_h  = A.kp       + (size_t)kvh * A.max_ctx * R4_PB;
  const uint8_t*  const vp_h  = A.vp       + (size_t)kvh * A.max_ctx * R4_PB;
  const uint16_t* const kps_h = A.kps_bf16 + (size_t)kvh * A.max_ctx * 4;
  const uint16_t* const vps_h = A.vps_bf16 + (size_t)kvh * A.max_ctx * 4;

  auto decode_kv_fa = [&](int kv, int k0) {
    const uint8_t*  const p_h    = kv ? vp_h     : kp_h;
    const uint16_t* const scl_h  = kv ? vps_h    : kps_h;
    const uint16_t* const sink_b = kv ? A.vsink  : A.ksink;
    const uint16_t* const ring_b = kv ? A.vring  : A.kring;
    const uint16_t* const pfr_b  = kv ? A.pf_vring : A.pf_kring;
    float*          const out_sc = kv ? s_vsc    : s_ksc;
    const float           emul   = kv ? 1.0f     : 0.0625f;

    for (int idx = tid; idx < BN * 32; idx += R4_VFA2_NT) {
      const int key  = idx >> 5;
      const int c    = idx & 31;
      const int kidx = k0 + key;
      __half2* const dst = reinterpret_cast<__half2*>(sKV + (size_t)key * D + 8 * c);
      if (kidx >= khi_l) {
        const __half2 z = __floats2half2_rn(0.f, 0.f);
        dst[0] = z; dst[1] = z; dst[2] = z; dst[3] = z;
        if (c == 0) out_sc[key] = 0.0f;
        continue;
      }
      const bool in_sink = (A.sink_n > 0 && sink_b != nullptr && kidx < A.sink_n);
      const bool in_ring = (!in_sink && has_ring && kidx >= lt_l);
      if (in_sink || in_ring) {
        const uint16_t* const src = in_sink
            ? (sink_b + ((size_t)kvh * A.sink_cap + kidx) * D + 8 * c)
            : ((pfr_b != nullptr && kidx >= base_l)
                   ? (pfr_b + ((size_t)kvh * A.pf_cap + (kidx - base_l)) * D + 8 * c)
                   : (ring_b + ((size_t)kvh * A.ring_cap + (kidx % A.ring_cap)) * D + 8 * c));
        const uint4 u4 = __ldg(reinterpret_cast<const uint4*>(src));
        dst[0] = r4_v_bf2_to_h2(u4.x);
        dst[1] = r4_v_bf2_to_h2(u4.y);
        dst[2] = r4_v_bf2_to_h2(u4.z);
        dst[3] = r4_v_bf2_to_h2(u4.w);
        if (c == 0) out_sc[key] = emul;
      } else {
        uint64_t pk;
        memcpy(&pk, scl_h + (size_t)kidx * 4, 8);
        const uint32_t* const tab = plut_h2 + (((pk >> 15) & 1u) << 8);
        const __half2 rg_h2 = s_rg[(pk >> (16 + 6 * (c >> 2))) & 63ull];
        const uint32_t w32 = __ldg(reinterpret_cast<const uint32_t*>(p_h + (size_t)kidx * R4_PB) + c);
        dst[0] = r4_v_hmul2_u32(tab[ w32        & 0xFFu], rg_h2);
        dst[1] = r4_v_hmul2_u32(tab[(w32 >>  8) & 0xFFu], rg_h2);
        dst[2] = r4_v_hmul2_u32(tab[(w32 >> 16) & 0xFFu], rg_h2);
        dst[3] = r4_v_hmul2_u32(tab[(w32 >> 24) & 0xFFu], rg_h2);
        if (c == 0) out_sc[key] = r4_v_scale_base(pk, emul);
      }
    }
  };

  float o[8][8];
  #pragma unroll
  for (int n = 0; n < 8; ++n)
    #pragma unroll
    for (int k = 0; k < 8; ++k) o[n][k] = 0.0f;

  for (int t = 0; t < ntiles; ++t) {
    const int k0 = t * BN;

    // 1. Decode K(t) -> sKV[32][256]
    decode_kv_fa(0, k0);
    __syncthreads();

    // 2. QK^T via WMMA FP16->FP32
    {
      wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_frag;
      wmma::fill_fragment(s_frag, 0.0f);
      #pragma unroll 4
      for (int dk = 0; dk < D; dk += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> qf;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> kf;
        wmma::load_matrix_sync(qf, sQ  + (size_t)(16 * tile) * D + dk, D);
        wmma::load_matrix_sync(kf, sKV + (size_t)(16 * part) * D + dk, D);
        wmma::mma_sync(s_frag, qf, kf, s_frag);
      }
      wmma::store_matrix_sync(sS_f + (size_t)(16 * tile) * BN + 16 * part,
                              s_frag, BN, wmma::mem_row_major);
    }
    __syncthreads();

    // 3. Decode V(t) -> sKV[32][256]
    decode_kv_fa(1, k0);
    __syncthreads();

    // 4. Online Softmax across 96 rows (12 warps x 8 rows/warp, 32 lanes = 32 keys!)
    for (int rr = 0; rr < 8; ++rr) {
      const int r    = 8 * warp + rr;
      const int tk   = t0 + r / G;
      const int qend = (tk < A.M) ? (base_l + tk + 1) : 0;
      const int kidx = k0 + lane;
      const float sc = (kidx < qend)
          ? __fmul_rn(sS_f[(size_t)r * BN + lane], s_ksc[lane])
          : -__int_as_float(0x7f800000u);
      float mx = sc;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
      const float m_old = s_m[r];
      const float mn = fmaxf(m_old, mx);
      const float c  = exp2f((m_old - mn) * R4_LOG2E);
      const float p  = exp2f(sc * R4_LOG2E - mn * R4_LOG2E);
      float rsum = p;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) rsum += __shfl_xor_sync(0xffffffffu, rsum, off);
      const float pv = __fmul_rn(p, s_vsc[lane]);
      float pm = pv;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) pm = fmaxf(pm, __shfl_xor_sync(0xffffffffu, pm, off));
      const float pinv = (pm > 0.0f) ? __fdiv_rn(1.0f, pm) : 0.0f;
      sP_h[(size_t)r * BN + lane] = __float2half_rn(__fmul_rn(pv, pinv));
      if (lane == 0) {
        s_m[r]  = mn;
        s_l[r]  = s_l[r] * c + rsum;
        s_c[r]  = c;
        s_pm[r] = pm;
      }
    }
    __syncthreads();

    // 5. PV via WMMA FP16->FP32 (s_ep[12][256] aliases sS_f!)
    float* const my_ep = s_ep + (size_t)warp * 256;
    #pragma unroll
    for (int n = 0; n < 8; ++n) {
      const int d_col = 128 * part + 16 * n;
      wmma::fragment<wmma::accumulator, 16, 16, 16, float> pv_frag;
      wmma::fill_fragment(pv_frag, 0.0f);
      #pragma unroll
      for (int kk = 0; kk < BN; kk += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> pf;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> vf;
        wmma::load_matrix_sync(pf, sP_h + (size_t)(16 * tile) * BN + kk, BN);
        wmma::load_matrix_sync(vf, sKV  + (size_t)kk * D + d_col, D);
        wmma::mma_sync(pv_frag, pf, vf, pv_frag);
      }
      wmma::store_matrix_sync(my_ep, pv_frag, 16, wmma::mem_row_major);
      __syncwarp();
      #pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int idx = k * 32 + lane;
        const int r   = 16 * tile + (idx >> 4);
        o[n][k] = fmaf(s_pm[r], my_ep[idx], o[n][k] * s_c[r]);
      }
      __syncwarp();
    }
    __syncthreads();
  } // end KV loop

  // 6. Fused Combine + WHT256 + wo_gain/mu_v_raw + Gate + WHT512 + INT8 Quant Epilogue
  //    Reuse sm_dyn[0..R4_VFA2_EP_ROWS*256*4) as s_out; s_l sits near the tail (checked by static_assert above).
  float* const s_out = reinterpret_cast<float*>(sm_dyn); // [12|24][256] = 12,288 | 24,576 B

  #pragma unroll 1
  for (int pass = 0; pass < 4; ++pass) {
    const int r_lo = R4_VFA2_EP_ROWS * pass;
    const int r_hi = r_lo + R4_VFA2_EP_ROWS;
    __syncthreads();
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int idx = k * 32 + lane;
      const int r   = 16 * tile + (idx >> 4);
      const int c16 = idx & 15;
      if (r >= r_lo && r < r_hi) {
        const int tk = t0 + r / G;
        if (tk < A.M) {
          const float lr = s_l[r];
          float* const dst = s_out + (size_t)(r - r_lo) * D + 128 * part + c16;
          #pragma unroll
          for (int n = 0; n < 8; ++n) {
            dst[16 * n] = __fdiv_rn(o[n][k], lr);
          }
        }
      }
    }
    __syncthreads();

    const int w_tok  = warp / 3;  // 0..1 (AMD) / 0..3 (CUDA)
    const int pair_i = warp % 3;  // 0..2
    const int tk     = t0 + R4_VFA2_EP_TOKS * pass + w_tok;
    if (tk < A.M) {
      const int rl0   = 6 * w_tok + 2 * pair_i;
      const int head0 = kvh * G + 2 * pair_i;
      const int head1 = head0 + 1;
      const int blk   = kvh * 3 + pair_i;

      float x[16];
      const float* const p0 = s_out + (size_t)rl0 * D;
      const float* const p1 = s_out + (size_t)(rl0 + 1) * D;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        x[j]     = p0[lane + 32 * j];
        x[8 + j] = p1[lane + 32 * j];
      }

      // 256-pt WHT on head0 & head1
      #pragma unroll
      for (int st = 1; st < 32; st <<= 1) {
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
          const float other = __shfl_xor_sync(0xffffffffu, x[j], st);
          x[j] = (lane & st) ? __fadd_rn(other, -x[j]) : __fadd_rn(x[j], other);
        }
      }
      #pragma unroll
      for (int hb = 1; hb < 8; hb <<= 1) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          if (!(j & hb)) {
            const float a0 = x[j], b0 = x[j | hb];
            x[j] = __fadd_rn(a0, b0); x[j | hb] = __fadd_rn(a0, -b0);
            const float a1 = x[8 + j], b1 = x[8 + (j | hb)];
            x[8 + j] = __fadd_rn(a1, b1); x[8 + (j | hb)] = __fadd_rn(a1, -b1);
          }
        }
      }

      // Restore wo_gain + mu_v_raw, gate16 sigmoid, multiply sg_in
      const float*    const wo_p = A.d_wo_gain  + (size_t)kvh * D;
      const float*    const mv_p = A.d_mu_v_raw + (size_t)kvh * D;
      const int8_t*   const si_p = A.sg_in      + (size_t)blk * 512;
      const uint16_t* const g0_p = A.gate16     + ((size_t)tk * nh + head0) * D;
      const uint16_t* const g1_p = A.gate16     + ((size_t)tk * nh + head1) * D;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int d = lane + 32 * j;
        const float wo = __ldg(wo_p + d);
        const float mv = __ldg(mv_p + d);
        float y0 = r4_fa2_rbf(__fadd_rn(__fmul_rn(__fmul_rn(x[j], 0.0625f), wo), mv));
        const float sg0 = r4_fa2_rbf(r4_fa2_sigmoid(r4_fa2_bf2f(__ldg(g0_p + d))));
        y0 = r4_fa2_rbf(__fmul_rn(y0, sg0));
        x[j] = __fmul_rn(y0, (float)__ldg(si_p + d));

        float y1 = r4_fa2_rbf(__fadd_rn(__fmul_rn(__fmul_rn(x[8 + j], 0.0625f), wo), mv));
        const float sg1 = r4_fa2_rbf(r4_fa2_sigmoid(r4_fa2_bf2f(__ldg(g1_p + d))));
        y1 = r4_fa2_rbf(__fmul_rn(y1, sg1));
        x[8 + j] = __fmul_rn(y1, (float)__ldg(si_p + 256 + d));
      }

      // 512-pt WHT + round_f16 + INT8 group-512 quantization
      #pragma unroll
      for (int st = 1; st < 32; st <<= 1) {
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
          const float q = __shfl_xor_sync(0xffffffffu, x[j], st);
          x[j] = (lane & st) ? (q - x[j]) : (x[j] + q);
        }
      }
      #pragma unroll
      for (int hb = 1; hb < 16; hb <<= 1) {
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
          if (!(j & hb)) {
            const float a = x[j], b = x[j | hb];
            x[j] = a + b; x[j | hb] = a - b;
          }
        }
      }
      unsigned mx = 0u;
      #pragma unroll
      for (int j = 0; j < 16; ++j) {
        x[j] = r4_fa2_round_f16(__fmul_rn(x[j], R4_FA2_K512));
        mx = max(mx, __float_as_uint(fabsf(x[j])));
      }
      #pragma unroll
      for (int o2 = 16; o2; o2 >>= 1) mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, o2));
      const float al = __fdiv_rn(__uint_as_float(mx), 127.f);
      if (lane == 0) A.alpha[(size_t)tk * (nh * D / 512) + blk] = al;
      int8_t* const qx_dst = A.qx + (size_t)tk * (nh * D) + blk * 512;
      #pragma unroll
      for (int j = 0; j < 16; ++j) {
        const float r = (al > 0.f) ? __fdiv_rn(x[j], al) : 0.f;
        int q = __float2int_rn(r);
        q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
        qx_dst[lane + 32 * j] = (int8_t)q;
      }
    }
  }
}

static int g_volta_rotg4_ready[32] = {
  -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
  -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
};

static void init_q35_rotg4_volta_attrs() {
  const int dev = q35_cur_dev();
  constexpr int sm_wmma = (int)r4_volta_wmma_smem();
  constexpr int sm_fa2  = (int)r4_volta_fa2_smem();
  bool ok = true;
  ok &= (cudaFuncSetAttribute((const void*)q35_atx_rotg4_volta_wmma_kernel<false>,
                              cudaFuncAttributeMaxDynamicSharedMemorySize, sm_wmma) == cudaSuccess);
  ok &= (cudaFuncSetAttribute((const void*)q35_atx_rotg4_volta_wmma_kernel<true>,
                              cudaFuncAttributeMaxDynamicSharedMemorySize, sm_wmma) == cudaSuccess);
  ok &= (cudaFuncSetAttribute((const void*)q35_fa_volta_rotg4_kernel,
                              cudaFuncAttributeMaxDynamicSharedMemorySize, sm_fa2) == cudaSuccess);
  g_volta_rotg4_ready[dev] = ok ? 1 : 0;
}

static bool launch_q35_atx_rotg4_volta(const Q35AtxKvxArgs& U, cudaStream_t st) {
  const int dev = q35_cur_dev();
  if (g_volta_rotg4_ready[dev] < 0) init_q35_rotg4_volta_attrs();
  const int M     = U.a.M;
  const int sp    = U.a.splits;
  const int kvh_n = (U.a.tp == 2) ? (Q35_KVH / 2) : Q35_KVH;
  const bool with_wk = (U.wk != nullptr);
  // Use the WMMA path for all M = 1..64 when dynamic SMEM is available so M <= 2 matches
  // M = 3..64 bit-for-bit (decode_kernel uses FP16 __hmul2 QK and FP32 PV, which diverges on
  // widecheck M = 2 and the 2-row tails of M = 17 / 33). Keep decode_kernel as fallback.
  if (M <= 2 && g_volta_rotg4_ready[dev] != 1) {
    const dim3 grid(M, sp, kvh_n);
    if (with_wk) launch_k(q35_atx_rotg4_volta_decode_kernel<true>,  grid, dim3(192), 0, st, U);
    else         launch_k(q35_atx_rotg4_volta_decode_kernel<false>, grid, dim3(192), 0, st, U);
  } else {
    constexpr size_t sm_wmma = r4_volta_wmma_smem();
    const dim3 grid((M + 7) / 8, sp, kvh_n);
    if (with_wk) launch_k(q35_atx_rotg4_volta_wmma_kernel<true>,  grid, dim3(192), sm_wmma, st, U);
    else         launch_k(q35_atx_rotg4_volta_wmma_kernel<false>, grid, dim3(192), sm_wmma, st, U);
  }
  return false; // standard combine layout (not head_first)
}

} // anonymous namespace

static bool launch_q35_pf_fa2_rotg4_volta(const Q35PfFa2Args& A, cudaStream_t st) {
  const int dev = q35_cur_dev();
  if (g_volta_rotg4_ready[dev] < 0) init_q35_rotg4_volta_attrs();
  if (g_volta_rotg4_ready[dev] != 1) return false;
  const int kvh_n = (A.tp == 2) ? (Q35_KVH / 2) : Q35_KVH;
  const dim3 grid((A.M + R4_VFA2_BQ - 1) / R4_VFA2_BQ, 1, kvh_n);
  launch_k(q35_fa_volta_rotg4_kernel, grid, dim3(R4_VFA2_NT), r4_volta_fa2_smem(), st, A);
  return true;
}

#endif // KVX_ROTG4 && !YSKN_ROTG4_MS_TU
#endif  // YSKN_HIP_RDNA4
