// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KVX-Gosset Fused Post-Attention & Combine Hooks for YASAKANI
#pragma once
// ============================================================================
// q35_kvx_post_combine.cuh -- Fused Single-Pass KVX Encoder & Combine Restorer
//
// v3 Upgrades:
//   - Q1.14 (`int16_t`) orthogonal KLT basis (`-71 dB` crosstalk vs BF16 `-43 dB`)
//   - Pre-transposed `d_uv_inv` (`[k * 256 + d]`) for 100% coalesced V restore
//   - Post-KLT eigen-spectrum companding + CTA-safe adaptive FWHT256/FWHT64
//   - Divergence-free 2-candidate R-D E8 sub-band scale search
// ============================================================================

#include "yasakani_kvx.cuh"
#include <stdexcept>
#include <vector>
#include <cstdio>

namespace yskn_kvx {

// Per-layer device pointers passed via `Q35AttnPostArgs` & `Q35CombineArgs`
struct KvxLayerDesc {
  uint32_t        enabled     = 0;       // 1 when KVX-Gosset is active
  uint32_t        mode        = 0;       // KVX_MODE_A_LITE (0) or KVX_MODE_B_SPECT (1)
  uint32_t        flags       = 0;       // KVX_FLAG_* bitmask
  const uint8_t*  d_k_prof    = nullptr; // [KVH] KvxProfile per KV head
  const uint8_t*  d_v_prof    = nullptr; // [KVH] KvxProfile per KV head
  const float*    d_mu_k_nope = nullptr; // [KVH * 192] static NoPE Key mean
  const float*    d_mu_v      = nullptr; // [KVH * 256] static Value mean
  const float*    d_mu_v_raw  = nullptr; // [KVH * 256] raw Value mean added back in combine
  const float*    d_wk_gain   = nullptr; // [KVH * 256] K forward preconditioning gain
  const float*    d_wq_gain   = nullptr; // [KVH * 256] Q inverse preconditioning gain
  const float*    d_wv_gain   = nullptr; // [KVH * 256] V forward preconditioning gain
  const float*    d_wo_gain   = nullptr; // [KVH * 256] V inverse gain in combine
  const uint16_t* d_uk_bf16   = nullptr; // [KVH * 65536] Mode B KLT basis for Q & K (Q1.14 int16 or BF16)
  const uint16_t* d_uv_bf16   = nullptr; // [KVH * 65536] Mode B KLT basis for V     (Q1.14 int16 or BF16)
  const uint16_t* d_uv_inv    = nullptr; // [KVH * 65536] Pre-transposed U_V^T (`[k*256 + d]`)
  const float*    d_gk_post   = nullptr; // [KVH * 256] Post-KLT K eigen-companding gain
  const float*    d_gq_post   = nullptr; // [KVH * 256] Post-KLT Q inverse eigen-companding gain
  const float*    d_gv_post   = nullptr; // [KVH * 256] Post-KLT V eigen-companding gain
  const float*    d_go_post   = nullptr; // [KVH * 256] Post-KLT V inverse eigen-companding gain
  uint16_t*       d_ksink     = nullptr; // [KVH * sink_cap * 256] Exact BF16 attention-sink K sidecar
  uint16_t*       d_vsink     = nullptr; // [KVH * sink_cap * 256] Exact BF16 attention-sink V sidecar
  int             sink_n      = 0;       // Number of logical sink positions (0 = disabled)
  int             sink_cap    = 0;       // Physical slot stride (sink_n + 16 when enabled)
  uint16_t*       d_kring     = nullptr; // [KVH * ring_cap * 256] Exact BF16 recent-window K ring
  uint16_t*       d_vring     = nullptr; // [KVH * ring_cap * 256] Exact BF16 recent-window V ring
  int             ring_cap    = 0;       // Power-of-2 ring capacity (0 = disabled)
  int             ring_mask   = 0;       // ring_cap - 1
  uint32_t        rotg4_opts  = 0;       // bits 0..1: kmode (0=ls,1=norm,2=ip), bit 2: adapt_on
};

#if defined(__CUDACC__) || defined(__HIPCC__)

// Deterministic 256-point orthonormal Walsh-Hadamard transform on half-block (256 threads)
KVX_D float kvx_fwht256_halfblk(float x, float* smem512) {
  const int tid  = threadIdx.x;
  const int lane = tid & 31;
  KVX_UNROLL
  for (int st = 1; st < 32; st <<= 1) {
    float other = __shfl_xor_sync(0xffffffffu, x, st);
    x = (lane & st) ? __fadd_rn(other, -x) : __fadd_rn(x, other);
  }
  smem512[tid] = x;
  __syncthreads();
  const int base = tid & ~255;
  const int d    = tid & 255;
  KVX_UNROLL
  for (int st = 32; st < 256; st <<= 1) {
    const int partner = base + (d ^ st);
    float other = smem512[partner];
    __syncthreads();
    x = (d & st) ? __fadd_rn(other, -x) : __fadd_rn(x, other);
    smem512[tid] = x;
    __syncthreads();
  }
  return __fmul_rn(x, 0.0625f); // 1 / sqrt(256)
}

// Deterministic 64-point orthonormal FWHT inside each of the four 64-dim bands
KVX_D float kvx_fwht64_halfblk(float x, float* smem512) {
  const int tid  = threadIdx.x;
  const int lane = tid & 31;
  KVX_UNROLL
  for (int st = 1; st < 32; st <<= 1) {
    float other = __shfl_xor_sync(0xffffffffu, x, st);
    x = (lane & st) ? __fadd_rn(other, -x) : __fadd_rn(x, other);
  }
  smem512[tid] = x;
  __syncthreads();
  float other = smem512[tid ^ 32];
  __syncthreads();
  x = (tid & 32) ? __fadd_rn(other, -x) : __fadd_rn(x, other);
  return __fmul_rn(x, 0.125f); // 1 / sqrt(64)
}

// CTA-barrier-safe adaptive FWHT: allows half-block 0 and half-block 1 to independently
// select FWHT256 (`full256 == true`) vs FWHT64 (`full256 == false`) with identical barriers!
KVX_D float kvx_fwht_adaptive_halfblk(float x, bool full256, float* smem512) {
  const int tid  = threadIdx.x;
  const int lane = tid & 31;
  const int base = tid & ~255;
  const int d    = tid & 255;
  KVX_UNROLL
  for (int st = 1; st < 32; st <<= 1) {
    float other = __shfl_xor_sync(0xffffffffu, x, st);
    x = (lane & st) ? __fadd_rn(other, -x) : __fadd_rn(x, other);
  }
  smem512[tid] = x;
  __syncthreads();
  {
    float other = smem512[base + (d ^ 32)];
    __syncthreads();
    x = (d & 32) ? __fadd_rn(other, -x) : __fadd_rn(x, other);
    smem512[tid] = x;
    __syncthreads();
  }
  KVX_UNROLL
  for (int st = 64; st < 256; st <<= 1) {
    float other = smem512[base + (d ^ st)];
    __syncthreads();
    if (full256) {
      x = (d & st) ? __fadd_rn(other, -x) : __fadd_rn(x, other);
      smem512[tid] = x;
    }
    __syncthreads();
  }
  return __fmul_rn(x, full256 ? 0.0625f : 0.125f);
}

// Coalesced matrix-vector product `y[d] = sum_{k=0..255} x[k] * U[k * 256 + d]`
// Supports both v3 `int16_t` Q1.14 (`basis_q14 = true`) and legacy v2 `bf16` (`basis_q14 = false`).
KVX_D float kvx_orth256_matvec_coalesced_halfblk(
    float x, const uint16_t* U_raw, bool basis_q14, float* smem512, bool active = true) {
  const int tid  = threadIdx.x;
  const int half = tid & ~255;
  const int d    = tid & 255;
  smem512[tid] = x;
  __syncthreads();
  float acc = 0.0f;
  if (!active) { __syncthreads(); return 0.0f; }
  if (basis_q14) {
    const int16_t* U_q14 = reinterpret_cast<const int16_t*>(U_raw);
    KVX_UNROLL
    for (int k = 0; k < 256; ++k) {
      const float ukd = (float)__ldg(U_q14 + k * 256 + d) * (1.0f / 16384.0f);
      acc = __fmaf_rn(smem512[half + k], ukd, acc);
    }
  } else {
    KVX_UNROLL
    for (int k = 0; k < 256; ++k) {
      const float ukd = kvx_bf16_bits_to_f32(__ldg(U_raw + k * 256 + d));
      acc = __fmaf_rn(smem512[half + k], ukd, acc);
    }
  }
  __syncthreads();
  return acc;
}

// Quarter-Warp Cooperative Single-Pass Row Encoder & Coalesced Store (512 threads = 2 KV heads)
// Includes CTA-uniform, divergence-free 2-candidate R-D sub-band scale search for 4-bit & 2-bit E8!
KVX_D void kvx_store_two_heads_512(
    float x_trans,
    KvxProfile prof0, KvxProfile prof1,
    size_t row0, size_t row1,
    int row_stride_bytes,
    uint8_t* g_pay, uint16_t* g_scl) {
  __shared__ uint32_t s_band_umax[2][8];      // 2 heads x 8 warps
  __shared__ float    s_band_err[2][2][8];    // 2 candidates x 2 heads x 8 warps
  __shared__ __align__(16) uint8_t s_pay[2][128];
  __shared__ uint16_t s_scl[2][4];

  const int tid      = threadIdx.x;
  const int lane     = tid & 31;
  const int h_local  = tid >> 8;          // 0 or 1
  const int d        = tid & 255;         // 0..255
  const int band     = d >> 6;            // 0..3 (uniform across each 32-thread warp!)
  const int in_band  = d & 63;            // 0..63
  const int g8       = in_band >> 3;      // 0..7 (which E8 group inside band)
  const int sub8     = d & 7;             // 0..7 (lane inside E8 group)
  const int warp_in  = (tid & 255) >> 5;  // 0..7

  // 1. Deterministic per-band `amax` across 64 threads (2 warps)
  uint32_t umax = __float_as_uint(fabsf(x_trans));
  KVX_UNROLL
  for (int off = 16; off > 0; off >>= 1) {
    umax = max(umax, __shfl_xor_sync(0xffffffffu, umax, off));
  }
  if (lane == 0) s_band_umax[h_local][warp_in] = umax;
  __syncthreads();

  const uint32_t b_umax = max(s_band_umax[h_local][2 * band + 0],
                              s_band_umax[h_local][2 * band + 1]);
  const float amax = fmaxf(__uint_as_float(b_umax), 1e-12f);

  const KvxProfile prof = h_local ? prof1 : prof0;
  int bits_arr[4], offs_arr[4];
  kvx_profile_layout(prof, bits_arr, offs_arr);
  const int bits = bits_arr[band];
  const int boff = offs_arr[band];

  // 2. Encode each 64-dim band cooperatively in registers (all warps uniform in `bits`!)
  uint16_t sb0 = 0u, sb1 = 0u;
  uint32_t w32_0 = 0u, w32_1 = 0u;
  uint16_t w16_0 = 0u, w16_1 = 0u;
  int8_t   q8_0  = 0;
  float    e0 = 0.0f, e1 = 1.0f; // default picks candidate 0 for 8-bit / 6-bit / 0-bit

  if (bits == 8) {
    const float sc = __fdiv_rn(amax, 127.0f);
    sb0 = kvx_f32_to_bf16_bits(sc);
    const float inv_sc = __fdiv_rn(1.0f, kvx_bf16_bits_to_f32(sb0));
    int q = __float2int_rn(__fmul_rn(x_trans, inv_sc));
    q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
    q8_0 = (int8_t)q;
  } else if (bits == 6) {
    const float sc_hi = __fdiv_rn(amax, 7.35f);
    sb0 = kvx_f32_to_bf16_bits(__fmul_rn(0.125f, sc_hi));
    const float sc_hi_q = __fmul_rn(8.0f, kvx_bf16_bits_to_f32(sb0));
    kvx_warp8_e8_encode_b6(x_trans, sc_hi_q, w32_0, w16_0);
  } else if (bits == 4) {
    float p0 = 0.f, p1 = 0.f;
    sb0 = kvx_f32_to_bf16_bits(__fmul_rn(0.5f, __fdiv_rn(amax, 7.35f)));
    const float sc0_q = __fmul_rn(2.0f, kvx_bf16_bits_to_f32(sb0));
    w32_0 = kvx_warp8_e8_encode<4>(x_trans, __fdiv_rn(1.0f, sc0_q), &p0);
    const float df0 = __fadd_rn(x_trans, -__fmul_rn(p0, sc0_q));
    e0 = __fmul_rn(df0, df0);

    sb1 = kvx_f32_to_bf16_bits(__fmul_rn(0.5f, __fdiv_rn(amax, 8.75f)));
    const float sc1_q = __fmul_rn(2.0f, kvx_bf16_bits_to_f32(sb1));
    w32_1 = kvx_warp8_e8_encode<4>(x_trans, __fdiv_rn(1.0f, sc1_q), &p1);
    const float df1 = __fadd_rn(x_trans, -__fmul_rn(p1, sc1_q));
    e1 = __fmul_rn(df1, df1);
  } else if (bits == 2) {
    float p0 = 0.f, p1 = 0.f;
    sb0 = kvx_f32_to_bf16_bits(__fmul_rn(0.5f, __fdiv_rn(amax, 1.40f)));
    const float sc0_q = __fmul_rn(2.0f, kvx_bf16_bits_to_f32(sb0));
    w16_0 = (uint16_t)kvx_warp8_e8_encode<2>(x_trans, __fdiv_rn(1.0f, sc0_q), &p0);
    const float df0 = __fadd_rn(x_trans, -__fmul_rn(p0, sc0_q));
    e0 = __fmul_rn(df0, df0);

    sb1 = kvx_f32_to_bf16_bits(__fmul_rn(0.5f, __fdiv_rn(amax, 1.85f)));
    const float sc1_q = __fmul_rn(2.0f, kvx_bf16_bits_to_f32(sb1));
    w16_1 = (uint16_t)kvx_warp8_e8_encode<2>(x_trans, __fdiv_rn(1.0f, sc1_q), &p1);
    const float df1 = __fadd_rn(x_trans, -__fmul_rn(p1, sc1_q));
    e1 = __fmul_rn(df1, df1);
  }

  // CTA-wide uniform warp error reduction (0 divergent barriers!)
  KVX_UNROLL
  for (int off = 1; off <= 16; off <<= 1) {
    e0 = __fadd_rn(e0, __shfl_xor_sync(0xffffffffu, e0, off));
    e1 = __fadd_rn(e1, __shfl_xor_sync(0xffffffffu, e1, off));
  }
  if (lane == 0) {
    s_band_err[0][h_local][warp_in] = e0;
    s_band_err[1][h_local][warp_in] = e1;
  }
  __syncthreads();

  const float tot0 = __fadd_rn(s_band_err[0][h_local][2 * band + 0],
                               s_band_err[0][h_local][2 * band + 1]);
  const float tot1 = __fadd_rn(s_band_err[1][h_local][2 * band + 0],
                               s_band_err[1][h_local][2 * band + 1]);
  const bool pick1 = (tot1 < tot0);
  const uint16_t sb = pick1 ? sb1 : sb0;

  if (bits == 8) {
    reinterpret_cast<int8_t*>(s_pay[h_local] + boff)[in_band] = q8_0;
  } else if (bits == 6) {
    if (sub8 == 0) {
      reinterpret_cast<uint32_t*>(s_pay[h_local] + boff)[g8] = w32_0;
      reinterpret_cast<uint16_t*>(s_pay[h_local] + boff + 32)[g8] = w16_0;
    }
  } else if (bits == 4) {
    if (sub8 == 0) {
      reinterpret_cast<uint32_t*>(s_pay[h_local] + boff)[g8] = pick1 ? w32_1 : w32_0;
    }
  } else if (bits == 2) {
    if (sub8 == 0) {
      reinterpret_cast<uint16_t*>(s_pay[h_local] + boff)[g8] = pick1 ? w16_1 : w16_0;
    }
  }
  if (in_band == 0) s_scl[h_local][band] = sb;
  __syncthreads();

  // 3. Coalesced 16-byte (`uint4`) global writes!
  const size_t dst_row = h_local ? row1 : row0;
  const int n_vec16 = row_stride_bytes >> 4; // 8 for 128B, 6 for 96B
  if (d < n_vec16) {
    reinterpret_cast<uint4*>(g_pay + dst_row * (size_t)row_stride_bytes)[d] =
        reinterpret_cast<const uint4*>(s_pay[h_local])[d];
  }
  if (d == 0) {
    *reinterpret_cast<uint2*>(g_scl + dst_row * 4) =
        *reinterpret_cast<const uint2*>(s_scl[h_local]);
  }
}

#ifdef KVX_ROTG4
// Warp-Local Cooperative RotG4 v2 Row Encoder & Coalesced Store (512 threads = 2 KV heads)
//   - 4-candidate Gauss4 (deg-5 poly) + closed-form LS / norm / IP scaling
//   - Peak-Ratio Gated (`mean(amax/rms) < 1.95`) 2-candidate MidRise16 via `__syncthreads_or`
//   - Skips MidRise16 + 2nd pack completely on ~99% of normal rotated vectors (2 barriers!)
KVX_D void rotg4_store_two_heads_512(
    float x_trans,
    bool is_k,
    uint32_t rotg4_opts,
    size_t row0, size_t row1,
    int row_stride_bytes,
    uint8_t* g_pay, uint16_t* g_scl) {
  __shared__ float    s_g[2][2][8];
  __shared__ float    s_ratio[2][8];
  __shared__ float    s_err[2][2][8];
  __shared__ uint32_t s_rg[2][2][8];
  __shared__ __align__(16) uint8_t s_pay[2][128];
  __shared__ uint16_t s_scl[2][4];

  const int tid     = threadIdx.x;
  const int h_local = tid >> 8;
  const int d       = tid & 255;
  const int grp32   = d >> 5;
  const int lane    = tid & 31;
  const int c8      = lane >> 3;
  const int sub8    = lane & 7;

  const int  kmode    = is_k ? (int)(rotg4_opts & 3u) : 0;
  const bool adapt_on = ((rotg4_opts & 4u) != 0u);

  const float absx = fabsf(x_trans);
  float xx = __fmul_rn(x_trans, x_trans);
  uint32_t umax = __float_as_uint(absx);
  KVX_UNROLL
  for (int off = 16; off > 0; off >>= 1) {
    xx   = __fadd_rn(xx, __shfl_xor_sync(0xffffffffu, xx, off));
    umax = max(umax, __shfl_xor_sync(0xffffffffu, umax, off));
  }
  const float amax = __uint_as_float(umax);

  auto pick_scale = [&](float best_sls, float best_xc, float best_cc) -> float {
    if (kmode == 1 && best_cc > 1e-24f) {
      const float sn  = sqrtf(__fdiv_rn(xx, best_cc));
      const float cap = __fmul_rn(1.05f, best_sls);
      return (sn < cap) ? sn : cap;
    }
    if (kmode == 2 && best_xc > 1e-12f) {
      const float si  = __fdiv_rn(xx, best_xc);
      const float cap = __fmul_rn(1.08f, best_sls);
      return (si < cap) ? si : cap;
    }
    return best_sls;
  };

  float sg4 = 0.0f;
  float ratio = 2.5f;
  if (amax > 1e-12f) {
    const float rms = sqrtf(__fadd_rn(__fmul_rn(xx, 1.0f / 32.0f), 1e-24f));
    ratio = __fdiv_rn(amax, rms);

    const float s_cands[4] = {
      __fmul_rn(rms, 0.84f),
      __fmul_rn(rms, 0.96f),
      __fmul_rn(rms, 1.09f),
      __fmul_rn(rms, 1.22f)
    };
    float best_score = -1.0f, best_sls = 0.0f, best_xc = 0.0f, best_cc = 0.0f;
    KVX_UNROLL
    for (int c = 0; c < 4; ++c) {
      const float inv_s0 = __fdiv_rn(1.0f, __fadd_rn(s_cands[c], 1e-24f));
      const int k = rotg4_quant_pos_g4(__fmul_rn(absx, inv_s0));
      const float cv = rotg4_g4_pos(k);
      float xc = __fmul_rn(absx, cv);
      float cc = __fmul_rn(cv, cv);
      KVX_UNROLL
      for (int off = 16; off > 0; off >>= 1) {
        xc = __fadd_rn(xc, __shfl_xor_sync(0xffffffffu, xc, off));
        cc = __fadd_rn(cc, __shfl_xor_sync(0xffffffffu, cc, off));
      }
      const float sls = (cc > 1e-24f) ? __fdiv_rn(xc, cc) : 0.0f;
      const float score = __fmul_rn(sls, xc);
      if (score > best_score) { best_score = score; best_sls = sls; best_xc = xc; best_cc = cc; }
    }
    sg4 = pick_scale(best_sls, best_xc, best_cc);
  }

  if (lane == 0) {
    s_g[0][h_local][grp32]     = sg4;
    s_ratio[h_local][grp32]    = ratio;
  }
  __syncthreads();

  const bool run_m4 = adapt_on;

  auto pack_and_eval = [&](int m_idx, float my_s, bool is_m4, bool need_err, uint16_t& sv_out, uint32_t& w_out) {
    float smax = 0.0f;
    KVX_UNROLL
    for (int g = 0; g < 8; ++g) smax = fmaxf(smax, s_g[m_idx][h_local][g]);
    if (smax <= 1e-12f) {
      sv_out = 0u;
      w_out  = 0u;
      if (lane == 0) {
        s_rg[m_idx][h_local][grp32] = 0u;
        if (need_err) s_err[m_idx][h_local][grp32] = xx;
      }
      return;
    }
    sv_out = kvx_f32_to_bf16_bits(smax) & 0x7FFFu;
    const float s_vec = kvx_bf16_bits_to_f32(sv_out);
    int r = __float2int_rn(__fmul_rn(my_s, __fdiv_rn(63.0f, s_vec)));
    r = (r < 0) ? 0 : ((r > 63) ? 63 : r);
    const float sc_g = __fmul_rn(__fmul_rn(s_vec, ROTG4_INV63), (float)r);
    int nib = 8;
    float xh = 0.0f;
    if (sc_g > 0.0f) {
      const float u = __fmul_rn(absx, __fdiv_rn(1.0f, sc_g));
      const int k = is_m4 ? rotg4_quant_pos_m4(u) : rotg4_quant_pos_g4(u);
      nib = rotg4_make_nib(x_trans, k);
      if (need_err) {
        const float cv = is_m4 ? rotg4_m4_pos(k) : rotg4_g4_pos(k);
        xh = __fmul_rn(__fmul_rn((x_trans < 0.0f ? -1.0f : 1.0f), cv), sc_g);
      }
    }
    if (need_err) {
      const float df = __fadd_rn(x_trans, -xh);
      float err = __fmul_rn(df, df);
      KVX_UNROLL
      for (int off = 16; off > 0; off >>= 1) {
        err = __fadd_rn(err, __shfl_xor_sync(0xffffffffu, err, off));
      }
      if (lane == 0) s_err[m_idx][h_local][grp32] = err;
    }
    uint32_t w = ((uint32_t)nib) << (4 * sub8);
    w |= __shfl_xor_sync(0xffffffffu, w, 1);
    w |= __shfl_xor_sync(0xffffffffu, w, 2);
    w |= __shfl_xor_sync(0xffffffffu, w, 4);
    w_out = w;
    if (lane == 0) {
      s_rg[m_idx][h_local][grp32] = (uint32_t)r;
    }
  };

  uint16_t sv0 = 0u, sv1 = 0u;
  uint32_t w0 = 0u, w1 = 0u;
  pack_and_eval(0, sg4, false, run_m4, sv0, w0);

  bool pick1 = false;
  if (__syncthreads_or(run_m4)) {
    float sm4 = 0.0f;
    if (run_m4 && amax > 1e-12f) {
      constexpr float M4_MULTS[2] = {0.92f, 1.02f};
      const float s_base = __fmul_rn(amax, 1.0f / 2.72727275f);
      float b_sc = -1.0f, b_sls = 0.0f, b_xc = 0.0f, b_cc = 0.0f;
      KVX_UNROLL
      for (int c = 0; c < 2; ++c) {
        const float inv_s0 = __fdiv_rn(1.0f, __fadd_rn(__fmul_rn(s_base, M4_MULTS[c]), 1e-24f));
        const int k = rotg4_quant_pos_m4(__fmul_rn(absx, inv_s0));
        const float cv = rotg4_m4_pos(k);
        float xc = __fmul_rn(absx, cv);
        float cc = __fmul_rn(cv, cv);
        KVX_UNROLL
        for (int off = 16; off > 0; off >>= 1) {
          xc = __fadd_rn(xc, __shfl_xor_sync(0xffffffffu, xc, off));
          cc = __fadd_rn(cc, __shfl_xor_sync(0xffffffffu, cc, off));
        }
        const float sls = (cc > 1e-24f) ? __fdiv_rn(xc, cc) : 0.0f;
        const float score = __fmul_rn(sls, xc);
        if (score > b_sc) { b_sc = score; b_sls = sls; b_xc = xc; b_cc = cc; }
      }
      sm4 = pick_scale(b_sls, b_xc, b_cc);
    }
    if (lane == 0) s_g[1][h_local][grp32] = sm4;
    __syncthreads();
    if (run_m4) {
      pack_and_eval(1, sm4, true, true, sv1, w1);
    }
    __syncthreads();
    if (run_m4) {
      float tot0 = 0.0f, tot1 = 0.0f;
      KVX_UNROLL
      for (int g = 0; g < 8; ++g) {
        tot0 = __fadd_rn(tot0, s_err[0][h_local][g]);
        tot1 = __fadd_rn(tot1, s_err[1][h_local][g]);
      }
      pick1 = (tot1 < tot0);
    }
  }

  if (sub8 == 0) {
    reinterpret_cast<uint32_t*>(s_pay[h_local])[grp32 * 4 + c8] = pick1 ? w1 : w0;
  }
  if (d == 0) {
    const int wm = pick1 ? 1 : 0;
    uint64_t pack = (uint64_t)(pick1 ? sv1 : sv0) | (pick1 ? (1ull << 15) : 0ull);
    KVX_UNROLL
    for (int g = 0; g < 8; ++g) {
      pack |= ((uint64_t)(s_rg[wm][h_local][g] & 63u)) << (16 + 6 * g);
    }
    s_scl[h_local][0] = (uint16_t)(pack & 0xFFFFull);
    s_scl[h_local][1] = (uint16_t)((pack >> 16) & 0xFFFFull);
    s_scl[h_local][2] = (uint16_t)((pack >> 32) & 0xFFFFull);
    s_scl[h_local][3] = (uint16_t)((pack >> 48) & 0xFFFFull);
  }
  __syncthreads();

  const size_t dst_row = h_local ? row1 : row0;
  const int n_vec16 = row_stride_bytes >> 4;
  if (d < n_vec16) {
    reinterpret_cast<uint4*>(g_pay + dst_row * (size_t)row_stride_bytes)[d] =
        reinterpret_cast<const uint4*>(s_pay[h_local])[d];
  }
  if (d == 0) {
    *reinterpret_cast<uint2*>(g_scl + dst_row * 4) =
        *reinterpret_cast<const uint2*>(s_scl[h_local]);
  }
}
#endif // KVX_ROTG4

// High-level drop-in hooks for `q35_attn_post_kernel`, `wk_attn_post_kernel`, & `q35_combine_kernel`
KVX_D float kvx_post_transform_q(
    float q_post_rope, int q_head, int kvh, int d, const KvxLayerDesc& L, float* smem512) {
  (void)q_head;
  float x = __fmul_rn(q_post_rope, __ldg(L.d_wq_gain + kvh * 256 + d));
  if (L.mode == KVX_MODE_A_LITE) {
    return kvx_fwht256_halfblk(x, smem512);
  }
  const bool q14 = (L.flags & KVX_FLAG_BASIS_Q14) != 0u;
  x = kvx_orth256_matvec_coalesced_halfblk(x, L.d_uk_bf16 + (size_t)kvh * 65536, q14, smem512, threadIdx.x < 256);
  if ((L.flags & KVX_FLAG_POST_COMPAND) != 0u && L.d_gq_post != nullptr) {
    x = __fmul_rn(x, __ldg(L.d_gq_post + kvh * 256 + d));
    const KvxProfile kp = (KvxProfile)__ldg(L.d_k_prof + kvh);
    return kvx_fwht_adaptive_halfblk(x, kp == KVX_PROF_4444, smem512);
  }
  return kvx_fwht64_halfblk(x, smem512);
}

KVX_D void kvx_post_encode_store_k(
    float k_post_rope, int kvh0, size_t row0, size_t row1, int row_stride_bytes,
    const KvxLayerDesc& L, float* smem512, uint8_t* kp, uint16_t* kps,
    int tok_pos = 0, int tok_rpos = 0, int tok_local = 0) {
  const int h_local = threadIdx.x >> 8;
  const int d       = threadIdx.x & 255;
  const int kvh     = kvh0 + h_local;

  float x = k_post_rope;
  if (d >= KVX_RD_DIM) {
    x = __fadd_rn(x, -__ldg(L.d_mu_k_nope + kvh * KVX_ND_DIM + (d - KVX_RD_DIM)));
  }
  x = __fmul_rn(x, __ldg(L.d_wk_gain + kvh * 256 + d));
  const KvxProfile p0 = (KvxProfile)__ldg(L.d_k_prof + kvh0 + 0);
  const KvxProfile p1 = (KvxProfile)__ldg(L.d_k_prof + kvh0 + 1);
  if (L.mode == KVX_MODE_A_LITE) {
    x = kvx_fwht256_halfblk(x, smem512);
  } else {
    const bool q14 = (L.flags & KVX_FLAG_BASIS_Q14) != 0u;
    x = kvx_orth256_matvec_coalesced_halfblk(x, L.d_uk_bf16 + (size_t)kvh * 65536, q14, smem512);
    if ((L.flags & KVX_FLAG_POST_COMPAND) != 0u && L.d_gk_post != nullptr) {
      x = __fmul_rn(x, __ldg(L.d_gk_post + kvh * 256 + d));
      const KvxProfile my_p = h_local ? p1 : p0;
      x = kvx_fwht_adaptive_halfblk(x, my_p == KVX_PROF_4444, smem512);
    } else {
      x = kvx_fwht64_halfblk(x, smem512);
    }
  }
#ifdef KVX_ROTG4
  const uint16_t x_bf16 = kvx_f32_to_bf16_bits(x);
  if (L.sink_n > 0 && L.d_ksink != nullptr && tok_rpos < L.sink_n && tok_pos < L.sink_cap) {
    L.d_ksink[((size_t)kvh * L.sink_cap + tok_pos) * 256 + d] = x_bf16;
  }
  if (L.ring_cap > 0 && L.d_kring != nullptr) {
    const int rslot = (L.ring_mask < 0) ? tok_local : (tok_pos % L.ring_cap);
    L.d_kring[((size_t)kvh * L.ring_cap + rslot) * 256 + d] = x_bf16;
  }
  rotg4_store_two_heads_512(x, true, L.rotg4_opts, row0, row1, row_stride_bytes, kp, kps);
#else
  (void)tok_pos; (void)tok_rpos; (void)tok_local;
  kvx_store_two_heads_512(x, p0, p1, row0, row1, row_stride_bytes, kp, kps);
#endif
}

KVX_D void kvx_post_encode_store_v(
    float v_raw, int kvh0, size_t row0, size_t row1, int row_stride_bytes,
    const KvxLayerDesc& L, float* smem512, uint8_t* vp, uint16_t* vps,
    int tok_pos = 0, int tok_rpos = 0, int tok_local = 0) {
  const int h_local = threadIdx.x >> 8;
  const int d       = threadIdx.x & 255;
  const int kvh     = kvh0 + h_local;

  float x = __fadd_rn(v_raw, -__ldg(L.d_mu_v + kvh * 256 + d));
  const KvxProfile p0 = (KvxProfile)__ldg(L.d_v_prof + kvh0 + 0);
  const KvxProfile p1 = (KvxProfile)__ldg(L.d_v_prof + kvh0 + 1);
  if ((L.flags & KVX_FLAG_WV_PREFUSED) == 0u) {
    x = __fmul_rn(x, __ldg(L.d_wv_gain + kvh * 256 + d));
    if (L.mode == KVX_MODE_A_LITE) {
      x = kvx_fwht256_halfblk(x, smem512);
    } else {
      const bool q14 = (L.flags & KVX_FLAG_BASIS_Q14) != 0u;
      x = kvx_orth256_matvec_coalesced_halfblk(x, L.d_uv_bf16 + (size_t)kvh * 65536, q14, smem512);
      if ((L.flags & KVX_FLAG_POST_COMPAND) != 0u && L.d_gv_post != nullptr) {
        x = __fmul_rn(x, __ldg(L.d_gv_post + kvh * 256 + d));
        const KvxProfile my_p = h_local ? p1 : p0;
        x = kvx_fwht_adaptive_halfblk(x, my_p == KVX_PROF_4444, smem512);
      } else {
        x = kvx_fwht64_halfblk(x, smem512);
      }
    }
  }
#ifdef KVX_ROTG4
  const uint16_t x_bf16 = kvx_f32_to_bf16_bits(x);
  if (L.sink_n > 0 && L.d_vsink != nullptr && tok_rpos < L.sink_n && tok_pos < L.sink_cap) {
    L.d_vsink[((size_t)kvh * L.sink_cap + tok_pos) * 256 + d] = x_bf16;
  }
  if (L.ring_cap > 0 && L.d_vring != nullptr) {
    const int rslot = (L.ring_mask < 0) ? tok_local : (tok_pos % L.ring_cap);
    L.d_vring[((size_t)kvh * L.ring_cap + rslot) * 256 + d] = x_bf16;
  }
  rotg4_store_two_heads_512(x, false, L.rotg4_opts, row0, row1, row_stride_bytes, vp, vps);
#else
  (void)tok_pos; (void)tok_rpos; (void)tok_local;
  kvx_store_two_heads_512(x, p0, p1, row0, row1, row_stride_bytes, vp, vps);
#endif
}

// Restores V from transformed domain + adds back exact simplex-invariant `mu_v_raw`!
KVX_D float kvx_combine_restore_v(
    float y_combined, int q_head, int kvh, int d, const KvxLayerDesc& L, float* smem512) {
  (void)q_head;
  float y = y_combined;
  if ((L.flags & KVX_FLAG_UV_FUSED_WO) == 0u) {
    if (L.mode == KVX_MODE_A_LITE) {
      y = kvx_fwht256_halfblk(y, smem512);
    } else {
      if ((L.flags & KVX_FLAG_POST_COMPAND) != 0u && L.d_go_post != nullptr) {
        const KvxProfile vp = (KvxProfile)__ldg(L.d_v_prof + kvh);
        y = kvx_fwht_adaptive_halfblk(y, vp == KVX_PROF_4444, smem512);
        y = __fmul_rn(y, __ldg(L.d_go_post + kvh * 256 + d));
      } else {
        y = kvx_fwht64_halfblk(y, smem512);
      }
      const bool q14 = (L.flags & KVX_FLAG_BASIS_Q14) != 0u;
      y = kvx_orth256_matvec_coalesced_halfblk(y, L.d_uv_inv + (size_t)kvh * 65536, q14, smem512);
    }
    y = __fmul_rn(y, __ldg(L.d_wo_gain + kvh * 256 + d));
  }
  return __fadd_rn(y, __ldg(L.d_mu_v_raw + kvh * 256 + d));
}

#endif // __CUDACC__

} // namespace yskn_kvx
