// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
// RDNA 4 (gfx1200 / gfx1201) version of src/q35_atx_rotg4_volta.cuh, used instead of it when YSKN_HIP_RDNA4 is defined (CMakeLists.txt):
// decode attention and the FA2 prefill attention resized for 64 KiB of LDS (16 waves, swizzled K / V tiles,
// queries kept in WMMA registers, no scratch spills).
// The arithmetic order of a row is fixed (prefill logits are bit-identical run to run); the text below is the original description.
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
#if defined(__HIP_PLATFORM_AMD__)
constexpr size_t R4_WMMA_VT_HALFS = (size_t)R4_D * 32 + 8 * (R4_D / 16); // 8,320 halfs (16,640 B)
constexpr size_t r4_volta_wmma_smem() {
  return (size_t)48 * R4_D * sizeof(half)          // sQ   [48][256] (swizzled)      = 24,576 B
       + R4_WMMA_VT_HALFS * sizeof(half)           // sKV  [32][256] / sVt           = 16,640 B
       + (size_t)48 * R4_KT * sizeof(float)        // sS_f [48][32] (aliases sP_h!)  =  6,144 B
       + (size_t)512 * sizeof(uint32_t)            // plut [512]                     =  2,048 B
       + (size_t)64 * sizeof(__half2)              // s_rg [64]                      =    256 B
       + (size_t)2 * R4_KT * sizeof(float)         // s_ksc, s_vsc                   =    256 B
       + (size_t)4 * 48 * sizeof(float);           // s_m,s_l,s_c,s_pm               =    768 B
} // = 50,688 B (49.50 KiB <= 64 KiB LDS)

template <bool WITH_WK>
__global__ void __launch_bounds__(384, 1)
q35_atx_rotg4_volta_wmma_kernel(Q35AtxKvxArgs U) {
  using namespace nvcuda;
  constexpr int TPC = 8;
  constexpr int BM  = 48; // 8 tokens x 6 GQA heads = 3 M-tiles of 16
  constexpr int NT  = 384; // 12 warps = 3 M-tiles x 4 D-quarters of 64 dims
  constexpr int G   = Q35_NH / Q35_KVH; // 6
  constexpr int D   = R4_D;             // 256

  extern __shared__ __align__(16) uint8_t sm_dyn[];
  __shared__ int s_lo, s_hi, s_tmin, s_tmax;

  half*     const sQ      = reinterpret_cast<half*>(sm_dyn);
  half*     const sKV     = sQ + BM * D;
  float*    const sS_f    = reinterpret_cast<float*>(sKV + R4_WMMA_VT_HALFS);
  uint32_t* const plut_h2 = reinterpret_cast<uint32_t*>(sS_f + BM * R4_KT);
  __half2*  const s_rg    = reinterpret_cast<__half2*>(plut_h2 + 512);
  float*    const s_ksc   = reinterpret_cast<float*>(s_rg + 64);
  float*    const s_vsc   = s_ksc + R4_KT;
  float*    const s_m     = s_vsc + R4_KT;
  float*    const s_l     = s_m + BM;
  float*    const s_c     = s_l + BM;
  float*    const s_pm    = s_c + BM;

  const Q35AttnArgs& A = U.a;
  const int t0    = (int)blockIdx.x * TPC;
  const int split = (int)blockIdx.y;
  const int kvh   = (int)blockIdx.z;
  const int tid   = (int)threadIdx.x;
  const int warp  = tid >> 5;   // 0..11
  const int lane  = tid & 31;   // 0..31
  const int tile  = warp >> 2;  // 0..2 (M-tile of 16 Q-rows)
  const int part  = warp & 3;   // 0..3 (D-quarter of 64 dims; parts 0,1 compute QK^T K-halves)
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

  auto load_sq_f = [&](int r, int d) -> float {
    return __half2float(sQ[(size_t)r * D + 8 * ((d >> 3) ^ (r & 7)) + (d & 7)]);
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

  // Load all 48 Q-rows ONCE into 16-byte XOR-swizzled sQ[48][256]
  for (int idx = tid; idx < BM * 32; idx += NT) {
    const int r = idx >> 5;
    const int c = idx & 31;
    const int tk = t0 + r / G;
    const int hd = kvh * G + (r % G);
    __half2* const dst = reinterpret_cast<__half2*>(sQ + (size_t)r * D + 8 * (c ^ (r & 7)));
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

    // 4 col blocks of 16 dims = 64 dims/warp; 8 rows/lane in native WMMA accumulator layout (32 VGPRs, ZERO spills!)
    float o[4][8];
    #pragma unroll
    for (int n = 0; n < 4; ++n)
      #pragma unroll
      for (int i = 0; i < 8; ++i) o[n][i] = 0.0f;

    auto decode_k_tile = [&](int kt0) {
      #pragma unroll 1
      for (int idx = tid; idx < R4_KT * 32; idx += NT) {
        const int key  = idx >> 5;
        const int c    = idx & 31;
        const int kidx = kt0 + key;
        __half2* const dst = reinterpret_cast<__half2*>(sKV + (size_t)key * D + 8 * (c ^ (key & 7)));
        if (kidx < klo || kidx >= khi) {
          const __half2 z = __floats2half2_rn(0.f, 0.f);
          dst[0] = z; dst[1] = z; dst[2] = z; dst[3] = z;
          if (c == 0) s_ksc[key] = 0.0f;
          continue;
        }
        const bool in_sink = (U.sink_n > 0 && ksink_h != nullptr && kidx < U.sink_n);
        const bool in_ring = (!in_sink && kring_h != nullptr && kidx >= phase_thr);
        if (in_sink || in_ring) {
          const uint16_t* const src = in_sink
              ? (ksink_h + (size_t)kidx * D + 8 * c)
              : (kring_h + (size_t)(kidx % U.ring_cap) * D + 8 * c);
          const uint4 u4 = __ldg(reinterpret_cast<const uint4*>(src));
          dst[0] = r4_v_bf2_to_h2(u4.x);
          dst[1] = r4_v_bf2_to_h2(u4.y);
          dst[2] = r4_v_bf2_to_h2(u4.z);
          dst[3] = r4_v_bf2_to_h2(u4.w);
          if (c == 0) s_ksc[key] = 0.0625f;
        } else {
          uint64_t pk;
          memcpy(&pk, kps_h + (size_t)kidx * 4, 8);
          const uint32_t* const tab = plut_h2 + (((pk >> 15) & 1u) << 8);
          const __half2 rg_h2 = s_rg[(pk >> (16 + 6 * (c >> 2))) & 63ull];
          const uint32_t w32 = __ldg(reinterpret_cast<const uint32_t*>(kp_h + (size_t)kidx * R4_PB) + c);
          dst[0] = r4_v_hmul2_u32(tab[ w32        & 0xFFu], rg_h2);
          dst[1] = r4_v_hmul2_u32(tab[(w32 >>  8) & 0xFFu], rg_h2);
          dst[2] = r4_v_hmul2_u32(tab[(w32 >> 16) & 0xFFu], rg_h2);
          dst[3] = r4_v_hmul2_u32(tab[(w32 >> 24) & 0xFFu], rg_h2);
          if (c == 0) s_ksc[key] = r4_v_scale_base(pk, 0.0625f);
        }
      }
      // Precompute s_vsc[0..31] before Barrier 1 -> lets decode_v_tile and Softmax fuse with ZERO barrier between them!
      if (tid < R4_KT) {
        const int kidx = kt0 + tid;
        if (kidx < klo || kidx >= khi) {
          s_vsc[tid] = 0.0f;
        } else {
          const bool in_sink = (U.sink_n > 0 && vsink_h != nullptr && kidx < U.sink_n);
          const bool in_ring = (!in_sink && vring_h != nullptr && kidx >= phase_thr);
          if (in_sink || in_ring) {
            s_vsc[tid] = 1.0f;
          } else {
            uint64_t pk;
            memcpy(&pk, vps_h + (size_t)kidx * 4, 8);
            s_vsc[tid] = r4_v_scale_base(pk, 1.0f);
          }
        }
      }
    };

    auto decode_v_tile = [&](int kt0) {
      // Paired-key coalesced V decode -> 4x 32-bit transposed stores into swizzled sVt (warps 0..7 active on it=2, zero intra-warp divergence)
      #pragma unroll 1
      for (int idx = tid; idx < R4_KT * 32; idx += NT) {
        const int k_pair = idx >> 6;
        const int c      = (idx >> 1) & 31;
        const int kp     = idx & 1;
        const int key    = (k_pair << 1) | kp;
        const int kidx   = kt0 + key;
        uint32_t u0 = 0u, u1 = 0u, u2 = 0u, u3 = 0u;
        if (kidx >= klo && kidx < khi) {
          const bool in_sink = (U.sink_n > 0 && vsink_h != nullptr && kidx < U.sink_n);
          const bool in_ring = (!in_sink && vring_h != nullptr && kidx >= phase_thr);
          __half2 h0, h1, h2, h3;
          if (in_sink || in_ring) {
            const uint16_t* const src = in_sink
                ? (vsink_h + (size_t)kidx * D + 8 * c)
                : (vring_h + (size_t)(kidx % U.ring_cap) * D + 8 * c);
            const uint4 u4 = __ldg(reinterpret_cast<const uint4*>(src));
            h0 = r4_v_bf2_to_h2(u4.x); h1 = r4_v_bf2_to_h2(u4.y);
            h2 = r4_v_bf2_to_h2(u4.z); h3 = r4_v_bf2_to_h2(u4.w);
          } else {
            uint64_t pk;
            memcpy(&pk, vps_h + (size_t)kidx * 4, 8);
            const uint32_t* const tab = plut_h2 + (((pk >> 15) & 1u) << 8);
            const __half2 rg_h2 = s_rg[(pk >> (16 + 6 * (c >> 2))) & 63ull];
            const uint32_t w32 = __ldg(reinterpret_cast<const uint32_t*>(vp_h + (size_t)kidx * R4_PB) + c);
            h0 = r4_v_hmul2_u32(tab[ w32        & 0xFFu], rg_h2);
            h1 = r4_v_hmul2_u32(tab[(w32 >>  8) & 0xFFu], rg_h2);
            h2 = r4_v_hmul2_u32(tab[(w32 >> 16) & 0xFFu], rg_h2);
            h3 = r4_v_hmul2_u32(tab[(w32 >> 24) & 0xFFu], rg_h2);
          }
          memcpy(&u0, &h0, 4); memcpy(&u1, &h1, 4);
          memcpy(&u2, &h2, 4); memcpy(&u3, &h3, 4);
        }
        auto st_vpair = [&](uint32_t u, int i) {
          const uint32_t peer = __shfl_xor_sync(0xffffffffu, u, 1);
          const uint32_t packed = kp ? ((peer >> 16) | (u & 0xFFFF0000u)) : ((u & 0xFFFFu) | (peer << 16));
          const int d = 8 * c + 2 * i + kp;
          const int k_phys = (k_pair << 1) ^ (((d >> 1) & 3) << 3);
          *reinterpret_cast<uint32_t*>(sKV + (size_t)d * 32 + 8 * (d >> 4) + k_phys) = packed;
        };
        st_vpair(u0, 0); st_vpair(u1, 1); st_vpair(u2, 2); st_vpair(u3, 3);
      }
    };

    for (int t = 0; t < ntiles; ++t) {
      const int kt0 = tbeg + t * R4_KT;

      // 1. Decode K(t) -> swizzled sKV[32][256] + precompute s_vsc[0..31]
      decode_k_tile(kt0);
      __syncthreads();

      // 2. QK^T via WMMA FP16->FP32 (warps 0..5 spread across all 4 SIMDs, exact sequential dk=0..240 -> 100% bit-identical!)
      if (warp < 6) {
        const int q_tile = warp >> 1;
        const int k_tile = warp & 1;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_frag;
        wmma::fill_fragment(s_frag, 0.0f);
        const int qr = 16 * q_tile + (lane & 15);
        const int kr = 16 * k_tile + (lane & 15);
        const int lh = lane >> 4;
        const half* const sq_row = sQ  + (size_t)qr * D;
        const half* const sk_row = sKV + (size_t)kr * D;
        const int qsw = qr & 7;
        const int ksw = kr & 7;
        #pragma unroll 4
        for (int dk = 0; dk < D; dk += 16) {
          wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> qf;
          wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> kf;
          const int c8 = (dk >> 3) + lh;
          qf.v = *reinterpret_cast<const wmma::yskn_h8*>(sq_row + 8 * (c8 ^ qsw));
          kf.v = *reinterpret_cast<const wmma::yskn_h8*>(sk_row + 8 * (c8 ^ ksw));
          wmma::mma_sync(s_frag, qf, kf, s_frag);
        }
        wmma::store_matrix_sync(sS_f + (size_t)(16 * q_tile) * R4_KT + 16 * k_tile,
                                s_frag, R4_KT, wmma::mem_row_major);
      }
      __syncthreads();

      // 3+4 FUSED: decode_v_tile writes ONLY sKV (sVt); Softmax reads sS_f/s_ksc/s_vsc and writes swizzled P in-place into sS_f!
      decode_v_tile(kt0);

      float anc_p[WITH_WK ? 4 : 1][2];
      int   anc_row[WITH_WK ? 4 : 1][2];
      int   anc_key[WITH_WK ? 4 : 1][2];
      if constexpr (WITH_WK) {
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
          anc_p[rr][0] = anc_p[rr][1] = 0.0f;
          anc_row[rr][0] = anc_row[rr][1] = 0;
          anc_key[rr][0] = anc_key[rr][1] = -1;
        }
      }
      const bool tile_may_anc = has_wk_anc && (kt0 + R4_KT > base);
      const int p_c8 = lane >> 3;
      const int p_e8 = lane & 7;

      #pragma unroll 1
      for (int rr = 0; rr < 4; ++rr) {
        const int r = 4 * warp + rr;
        const R4Row ri = row_info(r);
        const bool vr = ri.v && (n_phases == 1 || ri.loc_thr == phase_thr);
        if (!vr) {
          asm volatile("" ::: "memory");
          half* const sp_row = reinterpret_cast<half*>(sS_f + (size_t)r * R4_KT);
          sp_row[8 * (p_c8 ^ (r & 7)) + p_e8] = __float2half(0.0f);
          if (lane == 0) { s_c[r] = 1.0f; s_pm[r] = 0.0f; }
          continue;
        }
        const int kidx = kt0 + lane;
        float sc = -__int_as_float(0x7f800000u);
        if (kidx >= ri.lo && kidx < ri.ph) {
          sc = __fmul_rn(sS_f[(size_t)r * R4_KT + lane], s_ksc[lane]);
        }

        if constexpr (WITH_WK) {
          if (tile_may_anc) {
            const uint32_t ah = (uint32_t)U.wk[112 + ri.tk];
            if (ah) {
              const int my_mh = base + ((int)U.wk[96 + ri.tk] & 31);
              const int my_a0 = (int)(ah & 0xfu);
              const int my_a1 = (int)(ah >> 4);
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
                  #pragma unroll 1
                  for (int j = 0; j < 8; ++j) {
                    const int d = lane + 32 * j;
                    const float qv = load_sq_f(r, d);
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
          if (anc_row[rr][0]) anc_p[rr][0] = __shfl_sync(0xffffffffu, anc_p[rr][0], anc_key[rr][0] - kt0);
          if (anc_row[rr][1]) anc_p[rr][1] = __shfl_sync(0xffffffffu, anc_p[rr][1], anc_key[rr][1] - kt0);
        }
        float pm = pv;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) pm = fmaxf(pm, __shfl_xor_sync(0xffffffffu, pm, off));
        const float pinv = (pm > 0.0f) ? __fdiv_rn(1.0f, pm) : 0.0f;
        const half ph_v = __float2half_rn(__fmul_rn(pv, pinv));
        asm volatile("" ::: "memory");
        half* const sp_row = reinterpret_cast<half*>(sS_f + (size_t)r * R4_KT);
        sp_row[8 * (p_c8 ^ (r & 7)) + p_e8] = ph_v;
        if (lane == 0) {
          s_m[r]  = mn;
          s_l[r]  = s_l[r] * c + rsum;
          s_c[r]  = c;
          s_pm[r] = pm;
        }
      }
      __syncthreads();

      // 5. PV via WMMA FP16->FP32 directly in accumulator registers (ZERO s_ep LDS, ZERO __syncwarp!)
      float pm_r[8], c_r[8];
      const int l15    = lane & 15;
      const int lh     = lane >> 4;
      const int lh8    = 8 * lh;
      const int r_base = 16 * tile + lh8;
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        pm_r[i] = s_pm[r_base + i];
        c_r[i]  = s_c[r_base + i];
      }
      const half* const sp_row = reinterpret_cast<const half*>(sS_f + (size_t)(16 * tile + l15) * R4_KT);
      const int psw = l15 & 7;
      wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> pf0, pf1;
      pf0.v = *reinterpret_cast<const wmma::yskn_h8*>(sp_row + 8 * ((0 + lh) ^ psw));
      pf1.v = *reinterpret_cast<const wmma::yskn_h8*>(sp_row + 8 * ((2 + lh) ^ psw));
      const int vsw = ((l15 >> 1) & 3) << 3;
      #pragma unroll
      for (int n = 0; n < 4; ++n) {
        const int d_col = 64 * part + 16 * n;
        const int vd    = d_col + l15;
        const half* const sv_row = sKV + (size_t)vd * 32 + 8 * (vd >> 4);
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> pv_frag;
        wmma::fill_fragment(pv_frag, 0.0f);
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> vf0, vf1;
        vf0.v = *reinterpret_cast<const wmma::yskn_h8*>(sv_row + (lh8 ^ vsw));
        vf1.v = *reinterpret_cast<const wmma::yskn_h8*>(sv_row + ((16 + lh8) ^ vsw));
        wmma::mma_sync(pv_frag, pf0, vf0, pv_frag);
        wmma::mma_sync(pv_frag, pf1, vf1, pv_frag);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
          o[n][i] = fmaf(pm_r[i], pv_frag.v[i], o[n][i] * c_r[i]);
        }
      }

      // 6. Exact WITH_WK anchor V accumulation (only on tail tile when anchor present!)
      if constexpr (WITH_WK) {
        if (tile_may_anc) {
          __syncthreads();
          float* const s_anc_p = sS_f; // 48 * 2 floats = 384 B (sS_f is free after PV!)
          int*   const s_anc_r = reinterpret_cast<int*>(s_anc_p + BM * 2);
          int*   const s_anc_k = s_anc_r + BM * 2;
          if (lane == 0) {
            for (int rr = 0; rr < 4; ++rr) {
              const int r = 4 * warp + rr;
              s_anc_p[2 * r + 0] = anc_p[rr][0];
              s_anc_p[2 * r + 1] = anc_p[rr][1];
              s_anc_r[2 * r + 0] = anc_row[rr][0];
              s_anc_r[2 * r + 1] = anc_row[rr][1];
              s_anc_k[2 * r + 0] = anc_key[rr][0];
              s_anc_k[2 * r + 1] = anc_key[rr][1];
            }
          }
          __syncthreads();
          #pragma unroll 1
          for (int i = 0; i < 8; ++i) {
            const int r = r_base + i;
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
              for (int n = 0; n < 4; ++n) {
                const int d = 64 * part + 16 * n + l15;
                const float vv = (use_vs || use_vr)
                    ? yskn_kvx::kvx_bf16_bits_to_f32(vbf[d])
                    : r4_v_decode_elem_h(vpay, vscl, d, plut_h2, s_rg);
                o[n][i] = fmaf(ap, vv, o[n][i]);
              }
            }
          }
        }
      }
      __syncthreads();
    } // end KV tiles

    // 7. Exact causal diagonal `self_` (12 warps x 4 rows/warp across 48 rows)
    #pragma unroll 1
    for (int rr = 0; rr < 4; ++rr) {
      const int r = 4 * warp + rr;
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
      #pragma unroll 1
      for (int j = 0; j < 8; ++j) {
        const int d = lane + 32 * j;
        const float qv = load_sq_f(r, d);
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

    // 8. Apply `self_` V update + write partials to A.pm, A.pl, A.pacc (100% coalesced 64B stores)
    const int r_base_ep = 16 * tile + 8 * (lane >> 4);
    const int c16_ep    = lane & 15;
    #pragma unroll 1
    for (int i = 0; i < 8; ++i) {
      const int r = r_base_ep + i;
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
      if (part == 0 && c16_ep == 0) {
        A.pm[pidx] = s_m[r];
        A.pl[pidx] = s_l[r];
      }
      float* const pa = A.pacc + pidx * D;
      #pragma unroll
      for (int n = 0; n < 4; ++n) {
        const int d = 64 * part + 16 * n + c16_ep;
        float ov = o[n][i];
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
#else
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
#endif

// ============================================================================
#if defined(__HIP_PLATFORM_AMD__)
constexpr int R4V_BQ = 21, R4V_BM = 128, R4V_NT = 512;  // 21 tokens (126 active -> 128 padded rows = 8 M-tiles), 16 warps (8 M-tiles x 2 D-halves), Q in registers!
constexpr size_t R4_VT_HALFS = (size_t)R4_D * 32 + 8 * (R4_D / 16); // 8,320 halfs (16,640 B): 32-half swizzled rows + 8-half pad per 16 rows
constexpr size_t r4_volta_fa2_smem() {
  return R4_VT_HALFS * sizeof(half)                         // sKV  [32][256] / sVt                = 16,640 B
       + (size_t)2 * R4V_BM * R4_FA2_BN16 * sizeof(float)   // sS_f [2][128][32] (0 aliases sP_h!) = 32,768 B
       + (size_t)512 * sizeof(uint32_t)                     // plut [512]                          =  2,048 B
       + (size_t)2 * R4_FA2_BN16 * sizeof(float)            // s_ksc, s_vsc                        =    256 B
       + (size_t)4 * R4V_BM * sizeof(float)                 // s_m, s_l, s_c, s_pm                 =  2,048 B
       + (size_t)4 * sizeof(int);                           // s_meta [4]                          =     16 B
}  // = 53,776 B (52.52 KiB <= 64 KiB LDS -> 2 CTAs/WGP = 16 waves/CU!)
#define r4_volta_fa2_smem r4_volta_fa2_smem_cuda   // the 16-token version below stays for reference only
#endif
constexpr size_t r4_volta_fa2_smem() {
  return (size_t)R4_FA2_BM * R4_D * sizeof(half)       // sQ   [96][256] = 49,152 B
       + (size_t)R4_FA2_BN16 * R4_D * sizeof(half)     // sKV  [32][256] = 16,384 B
       + (size_t)R4_FA2_BM * R4_FA2_BN16 * sizeof(float) // sS_f [96][32] = 12,288 B (aliases s_ep[12][256]!)
       + (size_t)R4_FA2_BM * R4_FA2_BN16 * sizeof(half)  // sP_h [96][32] =  6,144 B
       + (size_t)512 * sizeof(uint32_t)                // plut [512]     =  2,048 B
       + (size_t)64 * sizeof(__half2)                  // s_rg [64]      =    256 B
       + (size_t)2 * R4_FA2_BN16 * sizeof(float)       // s_ksc, s_vsc   =    256 B
       + (size_t)4 * R4_FA2_BM * sizeof(float)         // s_m,s_l,s_c,s_pm = 1,536 B
       + (size_t)4 * sizeof(int);                      // s_meta [4]     =     16 B
} // = 88,080 B (86.02 KB <= 98,304 B V100 limit!)

#if defined(__HIP_PLATFORM_AMD__)
#undef r4_volta_fa2_smem
__global__ __attribute__((amdgpu_flat_work_group_size(R4V_NT, R4V_NT), amdgpu_waves_per_eu(8)))
void
#else
__global__ void __launch_bounds__(384, 1)
#endif
q35_fa_volta_rotg4_kernel(Q35PfFa2Args A) {
  using namespace nvcuda;
#if defined(__HIP_PLATFORM_AMD__)
  constexpr int BM = R4V_BM, BQ = R4V_BQ, NT = R4V_NT;   // 48 rows (8 tokens x 6 GQA heads), 6 warps
#else
  constexpr int BM = R4_FA2_BM, BQ = R4_FA2_BQ, NT = 384;   // 96 (16 tokens x 6 GQA heads)
#endif
  constexpr int BN = R4_FA2_BN16; // 32
  constexpr int G  = Q35_NH / Q35_KVH; // 6
  constexpr int D  = R4_D;             // 256

  extern __shared__ __align__(16) uint8_t sm_dyn[];
#if defined(__HIP_PLATFORM_AMD__)
  half*     const sKV     = reinterpret_cast<half*>(sm_dyn);
  float*    const sS_f    = reinterpret_cast<float*>(sKV + R4_VT_HALFS);
  uint32_t* const plut_h2 = reinterpret_cast<uint32_t*>(sS_f + 2 * BM * BN);
  float*    const s_ksc   = reinterpret_cast<float*>(plut_h2 + 512);
  float*    const s_vsc   = s_ksc + BN;
  float*    const s_m     = s_vsc + BN;
  float*    const s_l     = s_m + BM;
  float*    const s_c     = s_l + BM;
  float*    const s_pm    = s_c + BM;
  int*      const s_meta  = reinterpret_cast<int*>(s_pm + BM);
#else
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
  float*    const s_ep    = sS_f; // 12 * 256 floats = 12,288 B
#endif

  const int tid   = (int)threadIdx.x;
  const int warp  = tid >> 5;   // 0..15 (AMD) / 0..11 (CUDA)
  const int lane  = tid & 31;   // 0..31
#if defined(__HIP_PLATFORM_AMD__)
  const int tile  = warp >> 1;  // 0..7 (M-tile of 16 Q-rows)
  const int part  = warp & 1;   // 0..1 (D-half of 128 dims)
#else
  const int tile  = warp >> 1;  // 0..5 (M-tile of 16 Q-rows)
  const int part  = warp & 1;   // 0..1 (D-half of 128 dims; or K-half of 16 keys)
#endif
  const int q_blk = (int)gridDim.x - 1 - (int)blockIdx.x;
  const int t0    = q_blk * BQ;
  const int kvh   = (int)blockIdx.z;
  const int nh    = (A.tp == 2) ? (Q35_NH / 2) : Q35_NH;

#if defined(__HIP_PLATFORM_AMD__)
  {
    const int mode = tid >> 8;
    const int byte = tid & 255;
    const uint16_t* tbl = mode ? R4_M4_BF16 : R4_G4_BF16;
    const float lo = yskn_kvx::kvx_bf16_bits_to_f32(tbl[byte & 15]);
    const float hi = yskn_kvx::kvx_bf16_bits_to_f32(tbl[byte >> 4]);
    const __half2 h2 = __floats2half2_rn(lo, hi);
    uint32_t bits;
    memcpy(&bits, &h2, 4);
    plut_h2[tid] = bits;
  }
#else
  r4_v_init_tables(plut_h2, s_rg);
#endif
  const bool has_ring = (A.local_shift > 0 && (A.kring != nullptr || A.pf_kring != nullptr));
  if (tid == 0) {
    const int base   = *A.d_pos;
    const int tk_max = min(t0 + BQ - 1, A.M - 1);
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

#if defined(__HIP_PLATFORM_AMD__)
  // Load Q directly into persistent WMMA registers (qf_reg[8] = 16 rows x 128 dims per warp -> 0 B sQ LDS!)
  wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> qf_reg[8];
  {
    const int r  = 16 * tile + (lane & 15);
    const int lh = lane >> 4;
    const int tk = t0 + r / G;
    const int hd = kvh * G + (r % G);
    const bool r_ok = (r < BQ * G) && (tk < A.M);
    const uint16_t* const q_row = r_ok ? (A.q16 + ((size_t)tk * nh + hd) * D + 128 * part + 8 * lh) : nullptr;
    #pragma unroll
    for (int dk_i = 0; dk_i < 8; ++dk_i) {
      __half2 h2[4];
      if (r_ok) {
        const uint4 q4 = __ldg(reinterpret_cast<const uint4*>(q_row + 16 * dk_i));
        h2[0] = r4_v_bf2_to_h2(q4.x);
        h2[1] = r4_v_bf2_to_h2(q4.y);
        h2[2] = r4_v_bf2_to_h2(q4.z);
        h2[3] = r4_v_bf2_to_h2(q4.w);
      } else {
        const __half2 z = __floats2half2_rn(0.f, 0.f);
        h2[0] = z; h2[1] = z; h2[2] = z; h2[3] = z;
      }
      memcpy(&qf_reg[dk_i].v, h2, 16);
    }
  }
#else
  // Load all Q-rows ONCE into sQ[BM][256] as half
  for (int idx = tid; idx < BM * 32; idx += NT) {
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
#endif
  __syncthreads();

  const int base_l = s_meta[0];
  const int khi_l  = s_meta[1];
  const int ntiles = s_meta[2];
  const int lt_l   = s_meta[3];

  const uint8_t*  const kp_h  = A.kp       + (size_t)kvh * A.max_ctx * R4_PB;
  const uint8_t*  const vp_h  = A.vp       + (size_t)kvh * A.max_ctx * R4_PB;
  const uint16_t* const kps_h = A.kps_bf16 + (size_t)kvh * A.max_ctx * 4;
  const uint16_t* const vps_h = A.vps_bf16 + (size_t)kvh * A.max_ctx * 4;

#if defined(__HIP_PLATFORM_AMD__)
  static_assert((BN * 32) % NT == 0, "BN*32 must divide NT evenly");
  constexpr int NIT = (BN * 32) / NT;             // exact 2 items per thread (512 thr -> 1024 items)
  uint32_t pw[NIT];                               // single live prefetch slot (K or V): 2 VGPRs
  uint2    ppk[NIT];                              // single live scale slot (K or V): 4 VGPRs

  const int rg_sh = 16 + 6 * (lane >> 2);
  auto rg_h2_alu = [&](uint64_t pk) -> __half2 {
    const uint32_t rg = static_cast<uint32_t>((pk >> rg_sh) & 63ull);
    const __half h = __float2half_rn(static_cast<float>(rg) * 0.015625f);
    return __halves2half2(h, h);
  };

  auto fetch_kv = [&](int kv, int k0) {
    const uint8_t*  const p_h   = kv ? vp_h  : kp_h;
    const uint16_t* const scl_h = kv ? vps_h : kps_h;
    const bool full_tile = (k0 + BN <= khi_l);
    // K: key = warp + 16*it, c = lane (128 B coalesced + scalar sc broadcast)
    // V: key = 2*warp + it,  c = lane (128 B coalesced + scalar sc broadcast + zero-shfl register pairing!)
    #pragma unroll
    for (int it = 0; it < NIT; ++it) {
      const int key  = kv ? (2 * warp + it) : (warp + 16 * it);
      const int kidx = k0 + key;
      uint32_t w = 0u; uint2 sc = make_uint2(0u, 0u);
      if (full_tile || kidx < khi_l) {
        w  = __ldg(reinterpret_cast<const uint32_t*>(p_h + (size_t)kidx * R4_PB) + lane);
        sc = __ldg(reinterpret_cast<const uint2*>(scl_h + (size_t)kidx * 4));
      }
      pw[it] = w; ppk[it] = sc;
    }
  };

  constexpr float KSC_LOG2E = 0.0625f * R4_LOG2E;
  auto decode_k_fa = [&](int k0, bool fast_tile) {
    if (fast_tile) {
      #pragma unroll
      for (int it = 0; it < NIT; ++it) {
        const int key = warp + 16 * it;
        const uint64_t pk = (uint64_t)ppk[it].x | ((uint64_t)ppk[it].y << 32);
        const uint32_t* const tab = plut_h2 + (((ppk[it].x >> 15) & 1u) << 8);
        const __half2 rg_h2 = rg_h2_alu(pk);
        const uint32_t w32 = pw[it];
        const __half2 h0 = r4_v_hmul2_u32(tab[ w32        & 0xFFu], rg_h2);
        const __half2 h1 = r4_v_hmul2_u32(tab[(w32 >>  8) & 0xFFu], rg_h2);
        const __half2 h2 = r4_v_hmul2_u32(tab[(w32 >> 16) & 0xFFu], rg_h2);
        const __half2 h3 = r4_v_hmul2_u32(tab[(w32 >> 24) & 0xFFu], rg_h2);
        uint4 out4;
        memcpy(&out4.x, &h0, 4); memcpy(&out4.y, &h1, 4);
        memcpy(&out4.z, &h2, 4); memcpy(&out4.w, &h3, 4);
        *reinterpret_cast<uint4*>(sKV + (size_t)key * D + 8 * (lane ^ (key & 7))) = out4;
        if (lane == 0) s_ksc[key] = r4_v_scale_base(pk, KSC_LOG2E);
      }
      return;
    }
    #pragma unroll
    for (int it = 0; it < NIT; ++it) {
      const int key  = warp + 16 * it;
      const int kidx = k0 + key;
      uint4* const dst4 = reinterpret_cast<uint4*>(sKV + (size_t)key * D + 8 * (lane ^ (key & 7)));
      if (kidx >= khi_l) {
        *dst4 = make_uint4(0u, 0u, 0u, 0u);
        if (lane == 0) s_ksc[key] = 0.0f;
        continue;
      }
      const bool in_sink = (A.sink_n > 0 && A.ksink != nullptr && kidx < A.sink_n);
      const bool in_ring = (!in_sink && has_ring && kidx >= lt_l);
      __half2 h0, h1, h2, h3;
      if (in_sink || in_ring) {
        const uint16_t* const src = in_sink
            ? (A.ksink + ((size_t)kvh * A.sink_cap + kidx) * D + 8 * lane)
            : ((A.pf_kring != nullptr && kidx >= base_l)
                   ? (A.pf_kring + ((size_t)kvh * A.pf_cap + (kidx - base_l)) * D + 8 * lane)
                   : (A.kring + ((size_t)kvh * A.ring_cap + (kidx % A.ring_cap)) * D + 8 * lane));
        const uint4 u4 = __ldg(reinterpret_cast<const uint4*>(src));
        h0 = r4_v_bf2_to_h2(u4.x); h1 = r4_v_bf2_to_h2(u4.y);
        h2 = r4_v_bf2_to_h2(u4.z); h3 = r4_v_bf2_to_h2(u4.w);
        if (lane == 0) s_ksc[key] = KSC_LOG2E;
      } else {
        const uint64_t pk = (uint64_t)ppk[it].x | ((uint64_t)ppk[it].y << 32);
        const uint32_t* const tab = plut_h2 + (((ppk[it].x >> 15) & 1u) << 8);
        const __half2 rg_h2 = rg_h2_alu(pk);
        const uint32_t w32 = pw[it];
        h0 = r4_v_hmul2_u32(tab[ w32        & 0xFFu], rg_h2);
        h1 = r4_v_hmul2_u32(tab[(w32 >>  8) & 0xFFu], rg_h2);
        h2 = r4_v_hmul2_u32(tab[(w32 >> 16) & 0xFFu], rg_h2);
        h3 = r4_v_hmul2_u32(tab[(w32 >> 24) & 0xFFu], rg_h2);
        if (lane == 0) s_ksc[key] = r4_v_scale_base(pk, KSC_LOG2E);
      }
      uint4 out4;
      memcpy(&out4.x, &h0, 4); memcpy(&out4.y, &h1, 4);
      memcpy(&out4.z, &h2, 4); memcpy(&out4.w, &h3, 4);
      *dst4 = out4;
    }
  };

  auto compute_vsc = [&](int k0, bool fast_tile) {
    if (lane != 0) return;
    if (fast_tile) {
      const uint64_t pk0 = (uint64_t)ppk[0].x | ((uint64_t)ppk[0].y << 32);
      const uint64_t pk1 = (uint64_t)ppk[1].x | ((uint64_t)ppk[1].y << 32);
      s_vsc[2 * warp]     = r4_v_scale_base(pk0, 1.0f);
      s_vsc[2 * warp + 1] = r4_v_scale_base(pk1, 1.0f);
      return;
    }
    #pragma unroll
    for (int it = 0; it < NIT; ++it) {
      const int key  = 2 * warp + it;
      const int kidx = k0 + key;
      if (kidx >= khi_l) {
        s_vsc[key] = 0.0f;
      } else {
        const bool in_sink = (A.sink_n > 0 && A.vsink != nullptr && kidx < A.sink_n);
        const bool in_ring = (!in_sink && has_ring && kidx >= lt_l);
        if (in_sink || in_ring) {
          s_vsc[key] = 1.0f;
        } else {
          const uint64_t pk = (uint64_t)ppk[it].x | ((uint64_t)ppk[it].y << 32);
          s_vsc[key] = r4_v_scale_base(pk, 1.0f);
        }
      }
    }
  };

  half* const v_base = sKV + (size_t)(8 * lane) * 32 + 8 * (lane >> 1);
  auto decode_v_fa = [&](int k0, bool fast_tile) {
    uint32_t vu[2][4];
    if (fast_tile) {
      #pragma unroll
      for (int it = 0; it < NIT; ++it) {
        const uint64_t pk = (uint64_t)ppk[it].x | ((uint64_t)ppk[it].y << 32);
        const uint32_t* const tab = plut_h2 + (((ppk[it].x >> 15) & 1u) << 8);
        const __half2 rg_h2 = rg_h2_alu(pk);
        const uint32_t w32 = pw[it];
        const __half2 h0 = r4_v_hmul2_u32(tab[ w32        & 0xFFu], rg_h2);
        const __half2 h1 = r4_v_hmul2_u32(tab[(w32 >>  8) & 0xFFu], rg_h2);
        const __half2 h2 = r4_v_hmul2_u32(tab[(w32 >> 16) & 0xFFu], rg_h2);
        const __half2 h3 = r4_v_hmul2_u32(tab[(w32 >> 24) & 0xFFu], rg_h2);
        memcpy(&vu[it][0], &h0, 4); memcpy(&vu[it][1], &h1, 4);
        memcpy(&vu[it][2], &h2, 4); memcpy(&vu[it][3], &h3, 4);
      }
    } else {
      #pragma unroll
      for (int it = 0; it < NIT; ++it) {
        const int key  = 2 * warp + it;
        const int kidx = k0 + key;
        vu[it][0] = vu[it][1] = vu[it][2] = vu[it][3] = 0u;
        if (kidx < khi_l) {
          const bool in_sink = (A.sink_n > 0 && A.vsink != nullptr && kidx < A.sink_n);
          const bool in_ring = (!in_sink && has_ring && kidx >= lt_l);
          __half2 h0, h1, h2, h3;
          if (in_sink || in_ring) {
            const uint16_t* const src = in_sink
                ? (A.vsink + ((size_t)kvh * A.sink_cap + kidx) * D + 8 * lane)
                : ((A.pf_vring != nullptr && kidx >= base_l)
                       ? (A.pf_vring + ((size_t)kvh * A.pf_cap + (kidx - base_l)) * D + 8 * lane)
                       : (A.vring + ((size_t)kvh * A.ring_cap + (kidx % A.ring_cap)) * D + 8 * lane));
            const uint4 u4 = __ldg(reinterpret_cast<const uint4*>(src));
            h0 = r4_v_bf2_to_h2(u4.x); h1 = r4_v_bf2_to_h2(u4.y);
            h2 = r4_v_bf2_to_h2(u4.z); h3 = r4_v_bf2_to_h2(u4.w);
          } else {
            const uint64_t pk = (uint64_t)ppk[it].x | ((uint64_t)ppk[it].y << 32);
            const uint32_t* const tab = plut_h2 + (((ppk[it].x >> 15) & 1u) << 8);
            const __half2 rg_h2 = rg_h2_alu(pk);
            const uint32_t w32 = pw[it];
            h0 = r4_v_hmul2_u32(tab[ w32        & 0xFFu], rg_h2);
            h1 = r4_v_hmul2_u32(tab[(w32 >>  8) & 0xFFu], rg_h2);
            h2 = r4_v_hmul2_u32(tab[(w32 >> 16) & 0xFFu], rg_h2);
            h3 = r4_v_hmul2_u32(tab[(w32 >> 24) & 0xFFu], rg_h2);
          }
          memcpy(&vu[it][0], &h0, 4); memcpy(&vu[it][1], &h1, 4);
          memcpy(&vu[it][2], &h2, 4); memcpy(&vu[it][3], &h3, 4);
        }
      }
    }
    // Zero-shuffle in-register even/odd key pairing into swizzled sVt!
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t ev = vu[0][i], od = vu[1][i];
      const int k_phys = (warp << 1) ^ (i << 3);
      *reinterpret_cast<uint32_t*>(v_base + (2 * i + 0) * 32 + k_phys) = (ev & 0xFFFFu) | (od << 16);
      *reinterpret_cast<uint32_t*>(v_base + (2 * i + 1) * 32 + k_phys) = (ev >> 16) | (od & 0xFFFF0000u);
    }
  };

  float o[8][8];
  #pragma unroll
  for (int n = 0; n < 8; ++n)
    #pragma unroll
    for (int k = 0; k < 8; ++k) o[n][k] = 0.0f;

  fetch_kv(0, 0);
  for (int t = 0; t < ntiles; ++t) {
    const int k0 = t * BN;
    const bool fast_tile = (k0 >= A.sink_n) && (!has_ring || k0 + BN <= lt_l) && (k0 + BN <= khi_l);
    const bool no_causal = (k0 + BN <= base_l + t0);

    // 1. Decode K(t) -> swizzled sKV[32][256], then reuse single prefetch slot for V(t) (overlaps with QK^T!)
    decode_k_fa(k0, fast_tile);
    fetch_kv(1, k0);
    __syncthreads();

    // 2. QK^T via WMMA FP16->FP32: ALL 16 warps active, Q in registers, k_tile=0 then k_tile=1 (saves 12 VGPRs!)
    {
      const int lr  = lane & 15;
      const int lh  = lane >> 4;
      const int ksw = lr & 7;
      const int p16 = 16 * part;
      float* const sS_dst = sS_f + (size_t)(part * BM + 16 * tile) * BN;
      #pragma unroll
      for (int kt = 0; kt < 2; ++kt) {
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_frag;
        wmma::fill_fragment(s_frag, 0.0f);
        const half* const sk_row = sKV + (size_t)(16 * kt + lr) * D;
        #pragma unroll
        for (int dk_i = 0; dk_i < 8; ++dk_i) {
          const int c8 = p16 + 2 * dk_i + lh;
          wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> kf;
          kf.v = *reinterpret_cast<const wmma::yskn_h8*>(sk_row + 8 * (c8 ^ ksw));
          wmma::mma_sync(s_frag, qf_reg[dk_i], kf, s_frag);
        }
        wmma::store_matrix_sync(sS_dst + 16 * kt, s_frag, BN, wmma::mem_row_major);
        __builtin_amdgcn_sched_barrier(0);
      }
    }
    // Precompute s_vsc[0..31] from V(t) scales BEFORE Barrier 2 -> zero barrier between decode_v_fa and Softmax!
    compute_vsc(k0, fast_tile);
    __syncthreads();

    // 3+4 FUSED (ZERO barrier between decode_v_fa and Softmax!):
    //   decode_v_fa consumes V(t) -> sVt; then single prefetch slot loads K(t+1) (overlaps with Softmax + PV!)
    decode_v_fa(k0, fast_tile);
    if (t + 1 < ntiles) fetch_kv(0, k0 + BN);

    const int p_c8 = lane >> 3;
    const int p_e8 = lane & 7;
    const float ksc_l = s_ksc[lane];
    const float vsc_l = s_vsc[lane];
    const int kidx = k0 + lane;
    #pragma unroll 1
    for (int rr = 0; rr < 8; ++rr) {
      const int r    = 8 * warp + rr;
      const int tk   = t0 + r / G;
      const int qend = (r < BQ * G && tk < A.M) ? (base_l + tk + 1) : 0;
      const bool ok  = no_causal ? (qend > 0) : (kidx < qend);
      const float dot = __fadd_rn(sS_f[(size_t)r * BN + lane], sS_f[(size_t)(BM + r) * BN + lane]);
      const float sc = ok
          ? __fmul_rn(dot, ksc_l)
          : -__int_as_float(0x7f800000u);
      float mx = sc;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
      const float m_old = s_m[r];
      const float mn = fmaxf(m_old, mx);
      const float c  = exp2f(m_old - mn);
      const float p  = exp2f(sc - mn);
      float rsum = p;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) rsum += __shfl_xor_sync(0xffffffffu, rsum, off);
      const float pv = __fmul_rn(p, vsc_l);
      float pm = pv;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) pm = fmaxf(pm, __shfl_xor_sync(0xffffffffu, pm, off));
      const float pinv = (pm > 0.0f) ? __builtin_amdgcn_rcpf(pm) : 0.0f;
      const half ph_v = __float2half_rn(__fmul_rn(pv, pinv));
      asm volatile("" ::: "memory");
      half* const sp_row = reinterpret_cast<half*>(sS_f + (size_t)r * BN);
      sp_row[8 * (p_c8 ^ (r & 7)) + p_e8] = ph_v;
      if (lane == 0) {
        s_m[r]  = mn;
        s_l[r]  = s_l[r] * c + rsum;
        s_c[r]  = c;
        s_pm[r] = pm;
      }
    }
    __syncthreads();

    // 5. PV via WMMA FP16->FP32: apply c_r rescale first (fast-skipped when c==1, frees 8 VGPRs before pm_r/WMMA!)
    const int l15    = lane & 15;
    const int lh     = lane >> 4;
    const int lh8    = 8 * lh;
    const int r_base = 16 * tile + lh8;
    {
      float c_r[8];
      bool any_rescale = false;
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        c_r[i] = s_c[r_base + i];
        any_rescale |= (c_r[i] != 1.0f);
      }
      if (__any_sync(0xffffffffu, any_rescale)) {
        #pragma unroll
        for (int n = 0; n < 8; ++n)
          #pragma unroll
          for (int i = 0; i < 8; ++i) o[n][i] = __fmul_rn(o[n][i], c_r[i]);
      }
    }
    __builtin_amdgcn_sched_barrier(0);
    float pm_r[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) pm_r[i] = s_pm[r_base + i];
    const half* const sp_row = reinterpret_cast<const half*>(sS_f + (size_t)(16 * tile + l15) * BN);
    const int psw = l15 & 7;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> pf0, pf1;
    pf0.v = *reinterpret_cast<const wmma::yskn_h8*>(sp_row + 8 * ((0 + lh) ^ psw));
    pf1.v = *reinterpret_cast<const wmma::yskn_h8*>(sp_row + 8 * ((2 + lh) ^ psw));
    const int vsw = ((l15 >> 1) & 3) << 3;
    __builtin_amdgcn_sched_barrier(0);
    #pragma unroll
    for (int n = 0; n < 8; ++n) {
      const int d_col = 128 * part + 16 * n;
      const int vd    = d_col + l15;
      const half* const sv_row = sKV + (size_t)vd * 32 + 8 * (vd >> 4);
      wmma::fragment<wmma::accumulator, 16, 16, 16, float> pv_frag;
      wmma::fill_fragment(pv_frag, 0.0f);
      wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> vf0, vf1;
      vf0.v = *reinterpret_cast<const wmma::yskn_h8*>(sv_row + (lh8 ^ vsw));
      vf1.v = *reinterpret_cast<const wmma::yskn_h8*>(sv_row + ((16 + lh8) ^ vsw));
      wmma::mma_sync(pv_frag, pf0, vf0, pv_frag);
      wmma::mma_sync(pv_frag, pf1, vf1, pv_frag);
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        o[n][i] = fmaf(pm_r[i], pv_frag.v[i], o[n][i]);
      }
      __builtin_amdgcn_sched_barrier(0);
    }
    __syncthreads();
  } // end KV loop

  // 6. Fused Combine + WHT256 + wo_gain/mu_v_raw + Gate + WHT512 + INT8 Quant Epilogue
  //    5 passes of up to 5 tokens (30 rows = 15 head pairs); s_out (30,720 B) sits well below s_l (52,224 B)!
  float* const s_out = reinterpret_cast<float*>(sm_dyn); // [30][256] = 30,720 B <= 53,776 B
  const int r_base_ep = 16 * tile + 8 * (lane >> 4);
  const int c16_ep    = lane & 15;
  constexpr int EP_PASSES = (BQ + 4) / 5; // 5 passes for BQ=21

  #pragma unroll 1
  for (int pass = 0; pass < EP_PASSES; ++pass) {
    const int r_lo = 30 * pass;
    const int r_hi = min(r_lo + 30, BQ * G);
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int r = r_base_ep + i;
      if (r >= r_lo && r < r_hi) {
        const int tk = t0 + r / G;
        if (tk < A.M) {
          const float lr = s_l[r];
          float* const dst = s_out + (size_t)(r - r_lo) * D + 128 * part + c16_ep;
          #pragma unroll
          for (int n = 0; n < 8; ++n) {
            dst[16 * n] = __fdiv_rn(o[n][i], lr);
          }
        }
      }
    }
    __syncthreads();

    if (warp < 15) {
      const int w_tok      = warp / 3;  // 0..4
      const int pair_i     = warp % 3;  // 0..2
      const int tok_in_blk = 5 * pass + w_tok;
      const int tk         = t0 + tok_in_blk;
      if (tok_in_blk < BQ && tk < A.M) {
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
#else
  auto decode_kv_fa = [&](int kv, int k0) {
    const uint8_t*  const p_h    = kv ? vp_h     : kp_h;
    const uint16_t* const scl_h  = kv ? vps_h    : kps_h;
    const uint16_t* const sink_b = kv ? A.vsink  : A.ksink;
    const uint16_t* const ring_b = kv ? A.vring  : A.kring;
    const uint16_t* const pfr_b  = kv ? A.pf_vring : A.pf_kring;
    float*          const out_sc = kv ? s_vsc    : s_ksc;
    const float           emul   = kv ? 1.0f     : 0.0625f;

    for (int idx = tid; idx < BN * 32; idx += NT) {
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
  float* const s_out = reinterpret_cast<float*>(sm_dyn); // [24][256] = 24,576 B

  #pragma unroll 1
  for (int pass = 0; pass < 4; ++pass) {
    const int r_lo = 6 * (NT / 96) * pass;
    const int r_hi = r_lo + 6 * (NT / 96);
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

    const int w_tok  = warp / 3;  // 0..3
    const int pair_i = warp % 3;  // 0..2
    const int tk     = t0 + (NT / 96) * pass + w_tok;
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
#endif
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
  ok &= (hipFuncSetAttribute(reinterpret_cast<const void*>((const void*)q35_atx_rotg4_volta_wmma_kernel<false>),
                              hipFuncAttributeMaxDynamicSharedMemorySize, sm_wmma) == hipSuccess);
  ok &= (hipFuncSetAttribute(reinterpret_cast<const void*>((const void*)q35_atx_rotg4_volta_wmma_kernel<true>),
                              hipFuncAttributeMaxDynamicSharedMemorySize, sm_wmma) == hipSuccess);
  ok &= (hipFuncSetAttribute(reinterpret_cast<const void*>((const void*)q35_fa_volta_rotg4_kernel),
                              hipFuncAttributeMaxDynamicSharedMemorySize, sm_fa2) == hipSuccess);
  g_volta_rotg4_ready[dev] = ok ? 1 : 0;
}

static bool launch_q35_atx_rotg4_volta(const Q35AtxKvxArgs& U, hipStream_t st) {
  const int dev = q35_cur_dev();
  if (g_volta_rotg4_ready[dev] < 0) init_q35_rotg4_volta_attrs();
  const int M     = U.a.M;
  const int sp    = U.a.splits;
  const int kvh_n = (U.a.tp == 2) ? (Q35_KVH / 2) : Q35_KVH;
  const bool with_wk = (U.wk != nullptr);
  if (M <= 2) {
    const dim3 grid(M, sp, kvh_n);
    if (with_wk) launch_k(q35_atx_rotg4_volta_decode_kernel<true>,  grid, dim3(192), 0, st, U);
    else         launch_k(q35_atx_rotg4_volta_decode_kernel<false>, grid, dim3(192), 0, st, U);
  } else {
    constexpr size_t sm_wmma = r4_volta_wmma_smem();
    const dim3 grid((M + 7) / 8, sp, kvh_n);
#if defined(__HIP_PLATFORM_AMD__)
    constexpr int wmma_nt = 384;
#else
    constexpr int wmma_nt = 192;
#endif
    if (with_wk) launch_k(q35_atx_rotg4_volta_wmma_kernel<true>,  grid, dim3(wmma_nt), sm_wmma, st, U);
    else         launch_k(q35_atx_rotg4_volta_wmma_kernel<false>, grid, dim3(wmma_nt), sm_wmma, st, U);
  }
  return false; // standard combine layout (not head_first)
}

} // anonymous namespace

static bool launch_q35_pf_fa2_rotg4_volta(const Q35PfFa2Args& A, hipStream_t st) {
  const int dev = q35_cur_dev();
  if (g_volta_rotg4_ready[dev] < 0) init_q35_rotg4_volta_attrs();
  if (g_volta_rotg4_ready[dev] != 1) return false;
  const int kvh_n = (A.tp == 2) ? (Q35_KVH / 2) : Q35_KVH;
#if defined(__HIP_PLATFORM_AMD__)
  const dim3 grid((A.M + R4V_BQ - 1) / R4V_BQ, 1, kvh_n);
  launch_k(q35_fa_volta_rotg4_kernel, grid, dim3(R4V_NT), r4_volta_fa2_smem(), st, A);
#else
  const dim3 grid((A.M + R4_FA2_BQ - 1) / R4_FA2_BQ, 1, kvh_n);
  launch_k(q35_fa_volta_rotg4_kernel, grid, dim3(384), r4_volta_fa2_smem(), st, A);
#endif
  return true;
}

#endif // KVX_ROTG4 && !YSKN_ROTG4_MS_TU
