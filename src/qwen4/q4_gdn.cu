// SPDX-License-Identifier: Apache-2.0
// YASAKANI Qwen4-35B-A3B v5-PDL Gated DeltaNet (GDN) Kernels (128B-Coalesced S + Full Blackwell PDL)
#include "q4_kernels.cuh"
#include "q4_quant_dev.cuh"
#include "q4_gdn_chunk64.cuh"
#include <cmath>
#include <stdexcept>

namespace yskn_q4 {
namespace {

// Step 1: 161-CTA 0-Barrier Warp-Shuffle Conv1d(k=4, 8192ch) + SiLU + L2-norm Q/K + beta/g + Fused qkvz8 Save (PDL!)
//   - CTAs 0..15  : Q (16 heads, 1 warp/head, float4, 0 barriers!)
//   - CTAs 16..31 : K (16 heads, 1 warp/head, float4, 0 barriers!)
//   - CTAs 32..159: V (128 CTAs x 32 channels = 4096 ch, 128B coalesced, 0 barriers!)
//   - CTA  160    : ab (32 heads = 1 full warp, 0 idle threads!)
//   - Total = 161 CTAs <= 170 SMs (1 single wave!), ZERO SMEM, ZERO __syncthreads()!
template <bool UsePDL, bool WriteState = true>
__global__ void __launch_bounds__(32, 16) k_gdn_conv_l2_ab_pdl(
    const float* qkvz,  // [T, 12288] (mutable! MUST NOT be __restrict__ -> avoids LDG.E.CONSTANT on Blackwell PDL)
    const float* ab,    // [T, 64] (mutable!)
    const float* __restrict__ cw,    // [8192, 4]
    float* state,                    // [8192, 3] (mutable across steps!)
    const float* __restrict__ A_log, const float* __restrict__ dt_bias,
    float* __restrict__ q_out, float* __restrict__ k_out, float* __restrict__ v_out,
    float* __restrict__ beta_out, float* __restrict__ g_out,
    float* __restrict__ qkvz8_save_opt, int T) {
  const int blk  = static_cast<int>(blockIdx.x);
  const int lane = threadIdx.x;  // 0..31

  if (blk == 160) {
    const float a_exp = -expf(__ldg(A_log + lane));
    const float dtb   = __ldg(dt_bias + lane);
    if constexpr (UsePDL) q4_pdl_wait();
    for (int t = 0; t < T; ++t) {
      const float a = q4_ldca_f32(ab + size_t(t) * 64 + lane);
      const float b = q4_ldca_f32(ab + size_t(t) * 64 + 32 + lane);
      beta_out[size_t(t) * 32 + lane] = 1.0f / (1.0f + expf(-b));
      const float x = a + dtb;
      const float sp = (x > 20.0f) ? x : log1pf(expf(x));
      g_out[size_t(t) * 32 + lane] = a_exp * sp;
    }
    if constexpr (UsePDL) q4_pdl_trigger();
    return;
  }

  if (blk < 32) {
    // Q (blk 0..15) or K (blk 16..31): 1 warp = 1 head (128 dims = 32 lanes x float4!)
    const bool is_q = (blk < 16);
    const int head = is_q ? blk : (blk - 16);
    const float qscale = is_q ? 0.08838834764831845f : 1.0f;
    float* dst_base = is_q ? q_out : k_out;
    const int c0 = blk * 128 + lane * 4;

    // Prefetch conv weights (4 x float4) & conv_state (3 x float4 = 12 contiguous floats!) BEFORE PDL wait!
    const float4* cw4 = reinterpret_cast<const float4*>(cw) + c0;
    const float4 w0 = __ldg(cw4 + 0);
    const float4 w1 = __ldg(cw4 + 1);
    const float4 w2 = __ldg(cw4 + 2);
    const float4 w3 = __ldg(cw4 + 3);
    float4* sp4 = reinterpret_cast<float4*>(state + size_t(c0) * 3);
    const float4 st0 = UsePDL ? q4_ldcg_f4(sp4 + 0) : q4_ldca_f4(sp4 + 0);
    const float4 st1 = UsePDL ? q4_ldcg_f4(sp4 + 1) : q4_ldca_f4(sp4 + 1);
    const float4 st2 = UsePDL ? q4_ldcg_f4(sp4 + 2) : q4_ldca_f4(sp4 + 2);
    float s00 = st0.x, s01 = st0.y, s02 = st0.z;
    float s10 = st0.w, s11 = st1.x, s12 = st1.y;
    float s20 = st1.z, s21 = st1.w, s22 = st2.x;
    float s30 = st2.y, s31 = st2.z, s32 = st2.w;

    if constexpr (UsePDL) q4_pdl_wait();

    for (int t = 0; t < T; ++t) {
      const float4 xv = q4_ldca_f4(reinterpret_cast<const float4*>(qkvz + size_t(t) * 12288 + c0));
      if (qkvz8_save_opt) {
        reinterpret_cast<float4*>(qkvz8_save_opt + size_t(t) * 8192 + c0)[0] = xv;
      }
      const float y0 = fmaf(w0.w, xv.x, fmaf(w0.z, s02, fmaf(w0.y, s01, w0.x * s00)));
      const float y1 = fmaf(w1.w, xv.y, fmaf(w1.z, s12, fmaf(w1.y, s11, w1.x * s10)));
      const float y2 = fmaf(w2.w, xv.z, fmaf(w2.z, s22, fmaf(w2.y, s21, w2.x * s20)));
      const float y3 = fmaf(w3.w, xv.w, fmaf(w3.z, s32, fmaf(w3.y, s31, w3.x * s30)));
      s00 = s01; s01 = s02; s02 = xv.x;
      s10 = s11; s11 = s12; s12 = xv.y;
      s20 = s21; s21 = s22; s22 = xv.z;
      s30 = s31; s31 = s32; s32 = xv.w;
      const float a0 = y0 / (1.0f + expf(-y0));
      const float a1 = y1 / (1.0f + expf(-y1));
      const float a2 = y2 / (1.0f + expf(-y2));
      const float a3 = y3 / (1.0f + expf(-y3));
      const float ss = q4_warp_sum(fmaf(a3, a3, fmaf(a2, a2, fmaf(a1, a1, a0 * a0))));
      const float inv = rsqrtf(ss + 1e-6f) * qscale;
      reinterpret_cast<float4*>(dst_base + (size_t(t) * 16 + head) * 128 + lane * 4)[0] =
          make_float4(a0 * inv, a1 * inv, a2 * inv, a3 * inv);
    }
    if constexpr (WriteState) {
      sp4[0] = make_float4(s00, s01, s02, s10);
      sp4[1] = make_float4(s11, s12, s20, s21);
      sp4[2] = make_float4(s22, s30, s31, s32);
    }
    if constexpr (UsePDL) q4_pdl_trigger();
    return;
  }

  // V (blk 32..159): 128 CTAs x 32 lanes = 4096 channels (128B coalesced, 0 barriers!)
  const int v_ch = (blk - 32) * 32 + lane;
  const int c    = 4096 + v_ch;
  const float4 wv = __ldg(reinterpret_cast<const float4*>(cw) + c);
  float* sp = state + size_t(c) * 3;
  float s0 = UsePDL ? q4_ldcg_f32(sp + 0) : q4_ldca_f32(sp + 0);
  float s1 = UsePDL ? q4_ldcg_f32(sp + 1) : q4_ldca_f32(sp + 1);
  float s2 = UsePDL ? q4_ldcg_f32(sp + 2) : q4_ldca_f32(sp + 2);

  if constexpr (UsePDL) q4_pdl_wait();

  for (int t = 0; t < T; ++t) {
    const float x = q4_ldca_f32(qkvz + size_t(t) * 12288 + c);
    if (qkvz8_save_opt) qkvz8_save_opt[size_t(t) * 8192 + c] = x;
    const float y = fmaf(wv.w, x, fmaf(wv.z, s2, fmaf(wv.y, s1, wv.x * s0)));
    v_out[size_t(t) * 4096 + v_ch] = y / (1.0f + expf(-y));
    s0 = s1; s1 = s2; s2 = x;
  }
  if constexpr (WriteState) {
    sp[0] = s0; sp[1] = s1; sp[2] = s2;
  }
  if constexpr (UsePDL) q4_pdl_trigger();
}

// Step 2a: M=1 128-CTA x 256-Thread 128B-Coalesced L2-Hot Recurrent Delta Rule (NO stcs!)
//   - Full 128B cache-line coalesced reads & L2-writeback stores keep 60 MiB S_pool HOT in RTX 5090 96 MiB L2!
//   - Only 1 token -> 2 barriers total; 4x fewer memory transactions per LDG/STG than 32B-sector layout!
template <bool UsePDL, bool WriteState = true>
__global__ void __launch_bounds__(256, 3) k_gdn_state_m1_128b_pdl(
    const float* q, const float* k, const float* v,
    const float* beta, const float* g,
    float* S, float* __restrict__ core) {
  __shared__ __align__(16) float s_k[128];
  __shared__ __align__(16) float s_q[128];
  __shared__ __align__(16) float s_v[32];
  __shared__ float s_kv[8][32];
  __shared__ float s_out[8][32];

  const int h   = static_cast<int>(blockIdx.x);        // 0..31 (V head)
  const int kh  = h >> 1;                              // 0..15 (QK head)
  const int vc0 = static_cast<int>(blockIdx.y) * 32;   // 0, 32, 64, 96
  const int tid = threadIdx.x;                         // 0..255
  const int rg  = tid >> 5;                            // 0..7 (8 K-row groups of 16)
  const int col = tid & 31;                            // 0..31 (32 contiguous V-cols = full 128B cache line!)

  // 128B-coalesced L2-cached cg loads of S BEFORE PDL wait (NO L2::256B overfetch!)
  float sreg[16];
  float* S_h = S + size_t(h) * 128 * 128 + vc0;
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    sreg[i] = q4_ldcg_f32(S_h + (rg * 16 + i) * 128 + col);
  }

  if constexpr (UsePDL) q4_pdl_wait();

  if (tid < 32) {
    reinterpret_cast<float4*>(s_k)[tid] = q4_ldca_f4(reinterpret_cast<const float4*>(k + size_t(kh) * 128) + tid);
    reinterpret_cast<float4*>(s_q)[tid] = q4_ldca_f4(reinterpret_cast<const float4*>(q + size_t(kh) * 128) + tid);
  } else if (tid < 40) {
    reinterpret_cast<float4*>(s_v)[tid - 32] = q4_ldca_f4(reinterpret_cast<const float4*>(v + size_t(h) * 128 + vc0) + (tid - 32));
  }
  __syncthreads();

  const float dec = expf(q4_ldca_f32(g + h));
  const float bt  = q4_ldca_f32(beta + h);

  float kv_p = 0.0f;
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    sreg[i] *= dec;
    kv_p = fmaf(sreg[i], s_k[rg * 16 + i], kv_p);
  }
  s_kv[rg][col] = kv_p;
  __syncthreads();

  const float kv_mem =
      ((s_kv[0][col] + s_kv[1][col]) + (s_kv[2][col] + s_kv[3][col])) +
      ((s_kv[4][col] + s_kv[5][col]) + (s_kv[6][col] + s_kv[7][col]));
  const float delta = (s_v[col] - kv_mem) * bt;

  float o_p = 0.0f;
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    const float kr = s_k[rg * 16 + i];
    sreg[i] = fmaf(kr, delta, sreg[i]);
    o_p = fmaf(sreg[i], s_q[rg * 16 + i], o_p);
  }
  s_out[rg][col] = o_p;
  __syncthreads();

  if (rg == 0) {
    const float ot =
        ((s_out[0][col] + s_out[1][col]) + (s_out[2][col] + s_out[3][col])) +
        ((s_out[4][col] + s_out[5][col]) + (s_out[6][col] + s_out[7][col]));
    core[size_t(h) * 128 + vc0 + col] = ot;
  }

  // Trigger GDN_norm_gate BEFORE draining 2.0 MB S writeback!
  if constexpr (UsePDL) q4_pdl_trigger();

  if constexpr (WriteState) {
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      S_h[(rg * 16 + i) * 128 + col] = sreg[i];  // L2-writeback (NO stcs!) keeps 60 MiB S_pool hot in L2!
    }
  }
}

// Step 2b: M=2..8 256-CTA (dim3(32, 8)) x 64-Thread Zero-Barrier Warp-Owned Recurrent Delta Rule!
//   - 2 warps/CTA (16 V-cols/CTA), 1 warp = 4 K-quarters x 8 contiguous V-cols (32B sector, 0 overfetch!)
//   - Each lane holds float sreg[32] (32 K-rows) -> 0 spills, 100% warp-shuffle K-reduce (0 barriers in loop!)
//   - L2-cached q4_ldcg_f32 loads & normal L2-writeback stores keep 60 MiB S_pool HOT in RTX 5090 96 MiB L2!
//   - BIT-EXACT reduction order across T=1 decode, T<=8 verify, and commit_all30!
template <int T_MAX, bool UsePDL, bool WriteState>
__global__ void __launch_bounds__(64, 8) k_gdn_state_warp_owned_pdl(
    const float* q, const float* k, const float* v,
    const float* beta, const float* g,
    float* S, float* __restrict__ core, int T) {
  __shared__ __align__(16) float s_k[T_MAX][128];
  __shared__ __align__(16) float s_q[T_MAX][128];
  __shared__ __align__(16) float s_v[T_MAX][16];
  __shared__ float s_dec[T_MAX];
  __shared__ float s_bt[T_MAX];

  const int h      = static_cast<int>(blockIdx.x);        // 0..31 (V head)
  const int kh     = h >> 1;                              // 0..15 (QK head)
  const int vc0    = static_cast<int>(blockIdx.y) * 16;   // 0, 16, ..., 112
  const int tid    = threadIdx.x;                         // 0..63
  const int warp   = tid >> 5;                            // 0..1
  const int lane   = tid & 31;                            // 0..31
  const int kq     = lane >> 3;                           // 0..3 (4 K-quarters of 32)
  const int k_base = kq * 32;
  const int v_off  = warp * 8 + (lane & 7);               // 0..15

  // Preload 32 K-rows of S BEFORE PDL wait (L2-cached cg, NO L2::256B overfetch, NO L1 thrash!)
  float sreg[32];
  float* S_h = S + size_t(h) * 128 * 128 + vc0 + v_off;
  #pragma unroll
  for (int i = 0; i < 32; ++i) {
    sreg[i] = q4_ldcg_f32(S_h + (k_base + i) * 128);
  }

  if constexpr (UsePDL) q4_pdl_wait();

  // 1-Barrier float4 preload of ALL T <= T_MAX tokens into SMEM!
  for (int i4 = tid; i4 < T * 32; i4 += 64) {
    const int t  = i4 >> 5;
    const int d4 = i4 & 31;
    reinterpret_cast<float4*>(s_k[t])[d4] =
        q4_ldca_f4(reinterpret_cast<const float4*>(k + (size_t(t) * 16 + kh) * 128) + d4);
    reinterpret_cast<float4*>(s_q[t])[d4] =
        q4_ldca_f4(reinterpret_cast<const float4*>(q + (size_t(t) * 16 + kh) * 128) + d4);
  }
  for (int i4 = tid; i4 < T * 4; i4 += 64) {
    const int t  = i4 >> 2;
    const int c4 = i4 & 3;
    reinterpret_cast<float4*>(s_v[t])[c4] =
        q4_ldca_f4(reinterpret_cast<const float4*>(v + (size_t(t) * 32 + h) * 128 + vc0) + c4);
  }
  if (tid < T) {
    s_dec[tid] = expf(q4_ldca_f32(g + size_t(tid) * 32 + h));
    s_bt[tid]  = q4_ldca_f32(beta + size_t(tid) * 32 + h);
  }
  __syncthreads();

  for (int t = 0; t < T; ++t) {
    const float dec = s_dec[t];
    const float bt  = s_bt[t];
    const float* kt = s_k[t] + k_base;
    const float* qt = s_q[t] + k_base;

    float kv_lo = 0.0f, kv_hi = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      sreg[i] *= dec;
      kv_lo = fmaf(sreg[i], kt[i], kv_lo);
    }
    #pragma unroll
    for (int i = 16; i < 32; ++i) {
      sreg[i] *= dec;
      kv_hi = fmaf(sreg[i], kt[i], kv_hi);
    }
    float kv_p = kv_lo + kv_hi;
    kv_p += __shfl_xor_sync(0xffffffffu, kv_p, 8);
    kv_p += __shfl_xor_sync(0xffffffffu, kv_p, 16);
    const float delta = (s_v[t][v_off] - kv_p) * bt;

    float o_lo = 0.0f, o_hi = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      sreg[i] = fmaf(kt[i], delta, sreg[i]);
      o_lo = fmaf(sreg[i], qt[i], o_lo);
    }
    #pragma unroll
    for (int i = 16; i < 32; ++i) {
      sreg[i] = fmaf(kt[i], delta, sreg[i]);
      o_hi = fmaf(sreg[i], qt[i], o_hi);
    }
    float o_p = o_lo + o_hi;
    o_p += __shfl_xor_sync(0xffffffffu, o_p, 8);
    o_p += __shfl_xor_sync(0xffffffffu, o_p, 16);

    if (kq == 0) {
      core[(size_t(t) * 32 + h) * 128 + vc0 + v_off] = o_p;
    }
  }

  // Trigger GDN_norm_gate BEFORE draining S writeback! (core[] is already written above)
  if constexpr (UsePDL) q4_pdl_trigger();

  if constexpr (WriteState) {
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
      S_h[(k_base + i) * 128] = sreg[i];  // L2-writeback (NO stcs!) keeps 60 MiB S_pool hot in L2!
    }
  }
}

// Generic T > 8 fallback (e.g. 9 <= T < 64) using identical 4-quarter warp-owned math
template <bool WriteState = true>
__global__ void __launch_bounds__(64, 8) k_gdn_state_generic_t(
    const float* q, const float* k, const float* v,
    const float* beta, const float* g,
    float* S, float* __restrict__ core, int T) {
  __shared__ __align__(16) float s_k[128];
  __shared__ __align__(16) float s_q[128];
  __shared__ __align__(16) float s_v[16];

  const int h      = static_cast<int>(blockIdx.x);
  const int kh     = h >> 1;
  const int vc0    = static_cast<int>(blockIdx.y) * 16;
  const int tid    = threadIdx.x;
  const int warp   = tid >> 5;
  const int lane   = tid & 31;
  const int kq     = lane >> 3;
  const int k_base = kq * 32;
  const int v_off  = warp * 8 + (lane & 7);

  float sreg[32];
  float* S_h = S + size_t(h) * 128 * 128 + vc0 + v_off;
  #pragma unroll
  for (int i = 0; i < 32; ++i) {
    sreg[i] = q4_ldcg_f32(S_h + (k_base + i) * 128);
  }

  for (int t = 0; t < T; ++t) {
    if (tid < 32) {
      reinterpret_cast<float4*>(s_k)[tid] =
          q4_ldca_f4(reinterpret_cast<const float4*>(k + (size_t(t) * 16 + kh) * 128) + tid);
      reinterpret_cast<float4*>(s_q)[tid] =
          q4_ldca_f4(reinterpret_cast<const float4*>(q + (size_t(t) * 16 + kh) * 128) + tid);
    } else if (tid < 36) {
      reinterpret_cast<float4*>(s_v)[tid - 32] =
          q4_ldca_f4(reinterpret_cast<const float4*>(v + (size_t(t) * 32 + h) * 128 + vc0) + (tid - 32));
    }
    __syncthreads();

    const float dec = expf(q4_ldca_f32(g + size_t(t) * 32 + h));
    const float bt  = q4_ldca_f32(beta + size_t(t) * 32 + h);
    const float* kt = s_k + k_base;
    const float* qt = s_q + k_base;

    float kv_lo = 0.0f, kv_hi = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      sreg[i] *= dec;
      kv_lo = fmaf(sreg[i], kt[i], kv_lo);
    }
    #pragma unroll
    for (int i = 16; i < 32; ++i) {
      sreg[i] *= dec;
      kv_hi = fmaf(sreg[i], kt[i], kv_hi);
    }
    float kv_p = kv_lo + kv_hi;
    kv_p += __shfl_xor_sync(0xffffffffu, kv_p, 8);
    kv_p += __shfl_xor_sync(0xffffffffu, kv_p, 16);
    const float delta = (s_v[v_off] - kv_p) * bt;

    float o_lo = 0.0f, o_hi = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      sreg[i] = fmaf(kt[i], delta, sreg[i]);
      o_lo = fmaf(sreg[i], qt[i], o_lo);
    }
    #pragma unroll
    for (int i = 16; i < 32; ++i) {
      sreg[i] = fmaf(kt[i], delta, sreg[i]);
      o_hi = fmaf(sreg[i], qt[i], o_hi);
    }
    float o_p = o_lo + o_hi;
    o_p += __shfl_xor_sync(0xffffffffu, o_p, 8);
    o_p += __shfl_xor_sync(0xffffffffu, o_p, 16);

    if (kq == 0) {
      core[(size_t(t) * 32 + h) * 128 + vc0 + v_off] = o_p;
    }
    if (t + 1 < T) __syncthreads();
  }

  if constexpr (WriteState) {
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
      S_h[(k_base + i) * 128] = sreg[i];
    }
  }
}

// Step 3b: 100%-Active 4-Warp Cooperative GDN Norm+Gate + BIT-EXACT LNORD H512 rot_in_a8 (PDL!)
//   - ALL 4 warps (128 threads) stay 100% active during FWHT512 (bits 0..1 in-reg, bits 2..6 in-warp, bits 7..8 SMEM),
//     absmax, exact __fdiv_rn, and coalesced 128B INT8 stores! (Fixes 75% idle threads!)
template <bool UsePDL>
__global__ void __launch_bounds__(128, 6) k_gdn_norm_gate_lnord_rot_pdl(
    const float* core, const float* qkvz, const float* __restrict__ raw_w,
    const int8_t* __restrict__ sg_in, int8_t* __restrict__ qx_out, float* __restrict__ alpha_out, float eps) {
  __shared__ __align__(16) float s_512[4][128];
  __shared__ unsigned s_mx[4];
  const int g    = static_cast<int>(blockIdx.x);   // 0..7 (each block = 4 heads = 512 dims)
  const int t    = static_cast<int>(blockIdx.y);
  const int tid  = threadIdx.x;                    // 0..127
  const int w    = tid >> 5;                       // 0..3
  const int lane = tid & 31;                       // 0..31
  const int h    = g * 4 + w;                      // 0..31

  const size_t base4  = (size_t(t) * 32 + h) * 32 + lane;
  const size_t z4_idx = size_t(t) * 3072 + 2048 + size_t(h) * 32 + lane;
  const float4 rw = __ldg(reinterpret_cast<const float4*>(raw_w) + lane);
  const float4 zv = UsePDL ? q4_ldcg_f4(reinterpret_cast<const float4*>(qkvz) + z4_idx)
                           : q4_ldca_f4(reinterpret_cast<const float4*>(qkvz) + z4_idx);
  const float4 sg = make_float4(
      rw.x / (1.0f + expf(-zv.x)),
      rw.y / (1.0f + expf(-zv.y)),
      rw.z / (1.0f + expf(-zv.z)),
      rw.w / (1.0f + expf(-zv.w)));
  const int8_t* sp = sg_in + g * 512 + w * 128 + lane * 4;
  const float sgi0 = static_cast<float>(__ldg(sp + 0));
  const float sgi1 = static_cast<float>(__ldg(sp + 1));
  const float sgi2 = static_cast<float>(__ldg(sp + 2));
  const float sgi3 = static_cast<float>(__ldg(sp + 3));

  if constexpr (UsePDL) q4_pdl_wait();

  const float4 xv = q4_ldca_f4(reinterpret_cast<const float4*>(core) + base4);
  const float ss = q4_warp_sum(xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w);
  const float r  = rsqrtf(ss * (1.0f / 128.0f) + eps);

  // Multiply by gate + sg_in, then EXACT bit-order FWHT512 (bits 0,1 in-reg -> bits 2..6 in-warp -> bits 7,8 SMEM!)
  float v0 = __fmul_rn(xv.x * r * sg.x, sgi0);
  float v1 = __fmul_rn(xv.y * r * sg.y, sgi1);
  float v2 = __fmul_rn(xv.z * r * sg.z, sgi2);
  float v3 = __fmul_rn(xv.w * r * sg.w, sgi3);

  // Bit 0
  const float t0 = __fadd_rn(v0, v1), t1 = __fsub_rn(v0, v1);
  const float t2 = __fadd_rn(v2, v3), t3 = __fsub_rn(v2, v3);
  // Bit 1
  v0 = __fadd_rn(t0, t2); v2 = __fsub_rn(t0, t2);
  v1 = __fadd_rn(t1, t3); v3 = __fsub_rn(t1, t3);

  // Bits 2..6 (4x fewer shuffles than 1-warp version!)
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
  reinterpret_cast<float4*>(s_512[w])[lane] = make_float4(v0, v1, v2, v3);
  __syncthreads();

  // Bits 7 & 8 across all 4 warps (ALL 128 threads active, 0 bank conflicts!)
  const float a0 = s_512[0][tid], a1 = s_512[1][tid], a2 = s_512[2][tid], a3 = s_512[3][tid];
  const float b0 = __fadd_rn(a0, a1), b1 = __fsub_rn(a0, a1);
  const float b2 = __fadd_rn(a2, a3), b3 = __fsub_rn(a2, a3);
  const float c0 = __half2float(__float2half_rn(__fmul_rn(__fadd_rn(b0, b2), 0.044194173824159216f)));
  const float c1 = __half2float(__float2half_rn(__fmul_rn(__fadd_rn(b1, b3), 0.044194173824159216f)));
  const float c2 = __half2float(__float2half_rn(__fmul_rn(__fsub_rn(b0, b2), 0.044194173824159216f)));
  const float c3 = __half2float(__float2half_rn(__fmul_rn(__fsub_rn(b1, b3), 0.044194173824159216f)));

  unsigned mx = max(max(__float_as_uint(fabsf(c0)), __float_as_uint(fabsf(c1))),
                    max(__float_as_uint(fabsf(c2)), __float_as_uint(fabsf(c3))));
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  if (lane == 0) s_mx[w] = mx;
  __syncthreads();

  const unsigned tot_mx = max(max(s_mx[0], s_mx[1]), max(s_mx[2], s_mx[3]));
  const float al = __fdiv_rn(__uint_as_float(tot_mx), 127.0f);
  if (tid == 0) alpha_out[size_t(t) * 8 + g] = al;

  auto q_el = [&](float x) -> int8_t {
    const float ratio = (al > 0.0f) ? __fdiv_rn(x, al) : 0.0f;
    int qi = __float2int_rn(ratio);
    qi = (qi < -127) ? -127 : ((qi > 127) ? 127 : qi);
    return static_cast<int8_t>(qi);
  };
  int8_t* dst = qx_out + size_t(t) * 4096 + g * 512;
  dst[0 * 128 + tid] = q_el(c0);
  dst[1 * 128 + tid] = q_el(c1);
  dst[2 * 128 + tid] = q_el(c2);
  dst[3 * 128 + tid] = q_el(c3);
  if constexpr (UsePDL) q4_pdl_trigger();
}

// Step 3c: Fused GDN Norm+Gate + Per-32 Q8_32 Quant (ZERO SMEM, ZERO SYNC, 8-lane sub-warp max -> -30 launches!)
template <bool UsePDL>
__global__ void __launch_bounds__(32, 12) k_gdn_norm_gate_q8_pdl(
    const float* core, const float* qkvz, const float* __restrict__ raw_w,
    int32_t* __restrict__ qx_out, float* __restrict__ xsc_out, float eps) {
  const int h = blockIdx.x;
  const int t = blockIdx.y;
  const int lane = threadIdx.x;  // 0..31 -> 4 contiguous floats = 1/8 of a Q8_32 block!
  const size_t base4  = (size_t(t) * 32 + h) * 32 + lane;
  const size_t z4_idx = size_t(t) * 3072 + 2048 + size_t(h) * 32 + lane;

  const float4 rw = __ldg(reinterpret_cast<const float4*>(raw_w) + lane);
  const float4 zv = UsePDL ? q4_ldcg_f4(reinterpret_cast<const float4*>(qkvz) + z4_idx)
                           : reinterpret_cast<const float4*>(qkvz)[z4_idx];
  const float4 sg = make_float4(
      rw.x / (1.0f + expf(-zv.x)),
      rw.y / (1.0f + expf(-zv.y)),
      rw.z / (1.0f + expf(-zv.z)),
      rw.w / (1.0f + expf(-zv.w)));

  if constexpr (UsePDL) q4_pdl_wait();

  const float4 xv = q4_ldca_f4(reinterpret_cast<const float4*>(core) + base4);
  const float ss = q4_warp_sum(xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w);
  const float r  = rsqrtf(ss * (1.0f / 128.0f) + eps);
  const float y0 = xv.x * r * sg.x;
  const float y1 = xv.y * r * sg.y;
  const float y2 = xv.z * r * sg.z;
  const float y3 = xv.w * r * sg.w;

  // 8-lane sub-warp max (lanes 0..7, 8..15, 16..23, 24..31 = 4 Q8_32 blocks of 32 floats!)
  float am = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
  am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
  am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
  am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
  const float sc  = am * (1.0f / 127.0f);
  const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  const uint32_t q0 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(y0 * inv)))) & 0xFFu;
  const uint32_t q1 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(y1 * inv)))) & 0xFFu;
  const uint32_t q2 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(y2 * inv)))) & 0xFFu;
  const uint32_t q3 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(y3 * inv)))) & 0xFFu;
  qx_out[base4] = static_cast<int32_t>(q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
  if ((lane & 7) == 0) {
    xsc_out[(size_t(t) * 32 + h) * 4 + (lane >> 3)] = sc;
  }
  if constexpr (UsePDL) q4_pdl_trigger();
}

// Step 3: 0-SMEM 0-SYNC 1-Warp-Per-Head float4 Qwen4MoeTextRMSNormGated(core, z, raw_w, sigmoid)!
// Grid: (32 heads, T), Block: 32 threads (1 warp/head, 4 floats/lane = 128 dims!)
template <bool UsePDL>
__global__ void __launch_bounds__(32, 12) k_gdn_norm_sigmoid_gate_pdl(
    const float* core, const float* qkvz, const float* __restrict__ raw_w,
    float* __restrict__ out, __half* __restrict__ out_h, float eps) {
  const int h = blockIdx.x;
  const int t = blockIdx.y;
  const int lane = threadIdx.x;  // 0..31 -> dims [lane*4 .. lane*4+3]
  const size_t base4 = (size_t(t) * 32 + h) * 32 + lane;
  const size_t z4_idx = size_t(t) * 3072 + 2048 + size_t(h) * 32 + lane;

  // Prefetch raw_w (static) and z (L2-coherent ldcg from qkvz written 2 kernels ago!) BEFORE PDL wait!
  const float4 rw = __ldg(reinterpret_cast<const float4*>(raw_w) + lane);
  const float4 zv = UsePDL ? q4_ldcg_f4(reinterpret_cast<const float4*>(qkvz) + z4_idx)
                           : reinterpret_cast<const float4*>(qkvz)[z4_idx];
  const float4 sg = make_float4(
      rw.x / (1.0f + expf(-zv.x)),
      rw.y / (1.0f + expf(-zv.y)),
      rw.z / (1.0f + expf(-zv.z)),
      rw.w / (1.0f + expf(-zv.w)));

  if constexpr (UsePDL) q4_pdl_wait();

  const float4 xv = q4_ldca_f4(reinterpret_cast<const float4*>(core) + base4);
  float ss = xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
  ss = q4_warp_sum(ss);
  const float r = rsqrtf(ss * (1.0f / 128.0f) + eps);
  const float4 yv = make_float4(xv.x * r * sg.x, xv.y * r * sg.y, xv.z * r * sg.z, xv.w * r * sg.w);
  reinterpret_cast<float4*>(out)[base4] = yv;
  if (out_h) {
    const __half2 h0 = __float22half2_rn(make_float2(yv.x, yv.y));
    const __half2 h1 = __float22half2_rn(make_float2(yv.z, yv.w));
    uint2 pk;
    memcpy(&pk.x, &h0, 4);
    memcpy(&pk.y, &h1, 4);
    reinterpret_cast<uint2*>(out_h)[base4] = pk;
  }
  if constexpr (UsePDL) q4_pdl_trigger();
}

}  // namespace

void launch_q4_gdn_conv_l2_ab(
    const float* qkvz, const float* ab, const float* conv_w, float* conv_state,
    const float* A_log, const float* dt_bias,
    float* q_out, float* k_out, float* v_out, float* beta_out, float* g_out,
    int T, cudaStream_t s, bool write_state, float* qkvz8_save_opt) {
  const bool use_pdl = (T <= 8 && q4_pdl_enabled(2));
  if (!write_state) {
    if (use_pdl) {
      q4_launch_pdl<2>(dim3(161), dim3(32), 0, s, k_gdn_conv_l2_ab_pdl<true, false>,
                       qkvz, ab, conv_w, conv_state, A_log, dt_bias,
                       q_out, k_out, v_out, beta_out, g_out, qkvz8_save_opt, T);
    } else {
      k_gdn_conv_l2_ab_pdl<false, false><<<161, 32, 0, s>>>(
          qkvz, ab, conv_w, conv_state, A_log, dt_bias,
          q_out, k_out, v_out, beta_out, g_out, qkvz8_save_opt, T);
    }
    return;
  }
  if (use_pdl) {
    q4_launch_pdl<2>(dim3(161), dim3(32), 0, s, k_gdn_conv_l2_ab_pdl<true, true>,
                     qkvz, ab, conv_w, conv_state, A_log, dt_bias,
                     q_out, k_out, v_out, beta_out, g_out, qkvz8_save_opt, T);
  } else {
    k_gdn_conv_l2_ab_pdl<false, true><<<161, 32, 0, s>>>(
        qkvz, ab, conv_w, conv_state, A_log, dt_bias,
        q_out, k_out, v_out, beta_out, g_out, qkvz8_save_opt, T);
  }
}

void launch_q4_gdn_state(
    const float* q, const float* k, const float* v, const float* beta, const float* g,
    float* S_state, float* core_out, int T, cudaStream_t s, bool write_state) {
  const bool use_pdl = (T <= 8 && q4_pdl_enabled(2));
  if (!write_state) {
    if (T == 1) {
      if (use_pdl) q4_launch_pdl<2>(dim3(32, 4), dim3(256), 0, s, k_gdn_state_m1_128b_pdl<true, false>, q, k, v, beta, g, S_state, core_out);
      else k_gdn_state_m1_128b_pdl<false, false><<<dim3(32, 4), 256, 0, s>>>(q, k, v, beta, g, S_state, core_out);
    } else if (T <= 8) {
      if (use_pdl) q4_launch_pdl<2>(dim3(32, 8), dim3(64), 0, s, k_gdn_state_warp_owned_pdl<8, true, false>, q, k, v, beta, g, S_state, core_out, T);
      else k_gdn_state_warp_owned_pdl<8, false, false><<<dim3(32, 8), 64, 0, s>>>(q, k, v, beta, g, S_state, core_out, T);
    } else {
      k_gdn_state_generic_t<false><<<dim3(32, 8), 64, 0, s>>>(q, k, v, beta, g, S_state, core_out, T);
    }
    return;
  }
  if (T == 1) {
    if (use_pdl) q4_launch_pdl<2>(dim3(32, 4), dim3(256), 0, s, k_gdn_state_m1_128b_pdl<true, true>, q, k, v, beta, g, S_state, core_out);
    else k_gdn_state_m1_128b_pdl<false, true><<<dim3(32, 4), 256, 0, s>>>(q, k, v, beta, g, S_state, core_out);
  } else if (T <= 8) {
    if (use_pdl) q4_launch_pdl<2>(dim3(32, 8), dim3(64), 0, s, k_gdn_state_warp_owned_pdl<8, true, true>, q, k, v, beta, g, S_state, core_out, T);
    else k_gdn_state_warp_owned_pdl<8, false, true><<<dim3(32, 8), 64, 0, s>>>(q, k, v, beta, g, S_state, core_out, T);
  } else {
    k_gdn_state_generic_t<true><<<dim3(32, 8), 64, 0, s>>>(q, k, v, beta, g, S_state, core_out, T);
  }
}

void launch_q4_gdn_norm_gate(
    const float* core, const float* qkvz_12288, const float* raw_norm_w,
    float* out4096, __half* out4096_h, int T, float eps, cudaStream_t s) {
  if (T <= 8 && q4_pdl_enabled(2)) {
    q4_launch_pdl<2>(dim3(32, T), dim3(32), 0, s, k_gdn_norm_sigmoid_gate_pdl<true>,
                     core, qkvz_12288, raw_norm_w, out4096, out4096_h, eps);
  } else {
    k_gdn_norm_sigmoid_gate_pdl<false><<<dim3(32, T), 32, 0, s>>>(core, qkvz_12288, raw_norm_w, out4096, out4096_h, eps);
  }
}

void launch_q4_gdn_norm_gate_lnord_rot(
    const float* core, const float* qkvz_12288, const float* raw_norm_w,
    const int8_t* sg_in_4096, int8_t* qx_out, float* alpha_out, int T, float eps, cudaStream_t s) {
  if (T <= 8 && q4_pdl_enabled(2)) {
    q4_launch_pdl<2>(dim3(8, T), dim3(128), 0, s, k_gdn_norm_gate_lnord_rot_pdl<true>,
                     core, qkvz_12288, raw_norm_w, sg_in_4096, qx_out, alpha_out, eps);
  } else {
    k_gdn_norm_gate_lnord_rot_pdl<false><<<dim3(8, T), 128, 0, s>>>(
        core, qkvz_12288, raw_norm_w, sg_in_4096, qx_out, alpha_out, eps);
  }
}

void launch_q4_gdn_norm_gate_q8(
    const float* core, const float* qkvz_12288, const float* raw_norm_w,
    int32_t* qx_out, float* xsc_out, int T, float eps, cudaStream_t s) {
  if (T <= 8 && q4_pdl_enabled(2)) {
    q4_launch_pdl<2>(dim3(32, T), dim3(32), 0, s, k_gdn_norm_gate_q8_pdl<true>,
                     core, qkvz_12288, raw_norm_w, qx_out, xsc_out, eps);
  } else {
    k_gdn_norm_gate_q8_pdl<false><<<dim3(32, T), 32, 0, s>>>(
        core, qkvz_12288, raw_norm_w, qx_out, xsc_out, eps);
  }
}

struct Q4GdnChunkHandle {
  Q4GdnChunkWorkspace ws;
};

Q4GdnChunkHandle* q4_gdn_chunk_create(int max_chunks) {
  auto* h = new Q4GdnChunkHandle();
  if (h->ws.allocate(max_chunks) != cudaSuccess) {
    delete h;
    throw std::runtime_error("q4_gdn_chunk_create: cudaMalloc failed");
  }
  return h;
}

void q4_gdn_chunk_destroy(Q4GdnChunkHandle* h) {
  if (!h) return;
  h->ws.free_all();
  delete h;
}

void launch_q4_gdn_prefill_chunk64(
    const float* qkvz, const float* ab, const float* conv_w, float* conv_state,
    const float* A_log, const float* dt_bias,
    float* q_buf, float* k_buf, float* v_buf, float* z_buf, float* beta_buf, float* g_buf,
    float* S_state, float* core_out, int T, Q4GdnChunkHandle* wy_handle, cudaStream_t s) {
  launch_q4_gdn_conv_prep_fast(qkvz, ab, conv_w, conv_state, A_log, dt_bias,
                               q_buf, k_buf, v_buf, z_buf, beta_buf, g_buf, T, s);
  launch_q4_gdn_state_chunk64(q_buf, k_buf, v_buf, beta_buf, g_buf, S_state, core_out,
                              T, wy_handle->ws, s, /*force_min_chunk_T=*/64, /*max_l2_chunks=*/8);
}

namespace {
__global__ void k_gdn_save_qkvz8(const float* __restrict__ qkvz, float* __restrict__ dst, int T) {
  const int c4 = blockIdx.x * blockDim.x + threadIdx.x;  // 0..2047 (2048 float4 = 8192 floats)
  const int t = blockIdx.y;
  if (c4 >= 2048 || t >= T) return;
  reinterpret_cast<float4*>(dst + size_t(t) * 8192)[c4] =
      reinterpret_cast<const float4*>(qkvz + size_t(t) * 12288)[c4];
}

__global__ void k_gdn_conv_rollback(const float* __restrict__ orig_st, const float* __restrict__ qkvz8,
                                    float* __restrict__ conv_st, int n_commit) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= 8192) return;
  const float* o = orig_st + size_t(c) * 3;
  float* d = conv_st + size_t(c) * 3;
  auto pick = [&](int k) -> float {
    const int r = n_commit - 3 + k;  // index into qkvz8 (if >= 0) else into orig_st[3 + r]
    if (r >= 0) return qkvz8[size_t(r) * 8192 + c];
    return o[3 + r];
  };
  const float s0 = pick(0), s1 = pick(1), s2 = pick(2);
  d[0] = s0; d[1] = s1; d[2] = s2;
}
// (L2-writeback loads/stores keep 60 MiB S_pool hot in RTX 5090's 96 MB L2 cache.)

// 1-Kernel All-30-Layer Device-Parameterized GDN S Commit (128B-Coalesced, BIT-EXACT w/ M=1 & M=8 Verify!):
//   - dim3(32, 4, n_gdn) x 256 thr = 3,840 CTAs (full 128B-coalesced L2-hot reads & stores, NO stcs!)
//   - Exact binary tree ((0+1)+(2+3))+((4+5)+(6+7)) matches both k_gdn_state_m1_128b_pdl & k_gdn_state_warp_owned_pdl!
__global__ void __launch_bounds__(256, 3) k_gdn_commit_all30(
    const float* k8_pool, const float* v8_pool,
    const float* b8_pool, const float* g8_pool,
    float* S_pool, const int32_t* d_n_commit) {
  __shared__ __align__(16) float s_k[8][128];
  __shared__ __align__(16) float s_v[8][32];
  __shared__ float s_dec[8];
  __shared__ float s_bt[8];
  __shared__ float s_kv[8][32];

  const int n_commit = min(8, q4_ldca_i32(d_n_commit));
  if (n_commit <= 0) return;

  const int h     = static_cast<int>(blockIdx.x);       // 0..31 (V head)
  const int kh    = h >> 1;                             // 0..15 (QK head)
  const int vc0   = static_cast<int>(blockIdx.y) * 32;  // 0, 32, 64, 96
  const int g_idx = static_cast<int>(blockIdx.z);       // 0..n_gdn-1
  const int tid   = threadIdx.x;                        // 0..255
  const int rg    = tid >> 5;                           // 0..7
  const int col   = tid & 31;                           // 0..31 (128B cache line!)

  float* S_h = S_pool + size_t(g_idx) * 32ull * 128 * 128 + size_t(h) * 128 * 128 + vc0;
  const float* k_g = k8_pool + size_t(g_idx) * 8ull * 2048;
  const float* v_g = v8_pool + size_t(g_idx) * 8ull * 4096;
  const float* b_g = b8_pool + size_t(g_idx) * 8ull * 32;
  const float* g_g = g8_pool + size_t(g_idx) * 8ull * 32;

  float sreg[16];
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    sreg[i] = q4_ldcg_f32(S_h + (rg * 16 + i) * 128 + col);
  }

  for (int i4 = tid; i4 < n_commit * 32; i4 += 256) {
    const int t  = i4 >> 5;
    const int d4 = i4 & 31;
    reinterpret_cast<float4*>(s_k[t])[d4] =
        q4_ldca_f4(reinterpret_cast<const float4*>(k_g + (size_t(t) * 16 + kh) * 128) + d4);
  }
  for (int i4 = tid; i4 < n_commit * 8; i4 += 256) {
    const int t  = i4 >> 3;
    const int c4 = i4 & 7;
    reinterpret_cast<float4*>(s_v[t])[c4] =
        q4_ldca_f4(reinterpret_cast<const float4*>(v_g + (size_t(t) * 32 + h) * 128 + vc0) + c4);
  }
  if (tid < n_commit) {
    s_dec[tid] = expf(q4_ldca_f32(g_g + size_t(tid) * 32 + h));
    s_bt[tid]  = q4_ldca_f32(b_g + size_t(tid) * 32 + h);
  }
  __syncthreads();

  for (int t = 0; t < n_commit; ++t) {
    const float dec = s_dec[t];
    const float bt  = s_bt[t];
    const float* kt = s_k[t] + rg * 16;

    float kv_p = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      sreg[i] *= dec;
      kv_p = fmaf(sreg[i], kt[i], kv_p);
    }
    s_kv[rg][col] = kv_p;
    __syncthreads();

    const float kv_mem =
        ((s_kv[0][col] + s_kv[1][col]) + (s_kv[2][col] + s_kv[3][col])) +
        ((s_kv[4][col] + s_kv[5][col]) + (s_kv[6][col] + s_kv[7][col]));
    const float delta = (s_v[t][col] - kv_mem) * bt;

    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      sreg[i] = fmaf(kt[i], delta, sreg[i]);
    }
    if (t + 1 < n_commit) __syncthreads();
  }

  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    S_h[(rg * 16 + i) * 128 + col] = sreg[i];
  }
}

// 1-Kernel All-30-Layer In-Place GDN Conv Commit (replaces 2.8 MB snap + 30x launches!)
__global__ void __launch_bounds__(256) k_gdn_conv_commit_all30(
    const float* qkvz8_pool, float* __restrict__ conv_pool, const int32_t* d_n_commit) {
  const int n_commit = q4_ldca_i32(d_n_commit);
  if (n_commit <= 0) return;
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int g_idx = blockIdx.y;
  if (c >= 8192) return;
  float* st = conv_pool + size_t(g_idx) * 8192ull * 3 + size_t(c) * 3;
  const float* q8 = qkvz8_pool + size_t(g_idx) * 8ull * 8192;
  const float o0 = st[0], o1 = st[1], o2 = st[2];
  auto pick = [&](int k) -> float {
    const int r = n_commit - 3 + k;
    if (r >= 0) return q4_ldca_f32(q8 + size_t(r) * 8192 + c);
    const int oi = 3 + r;
    return (oi == 0) ? o0 : ((oi == 1) ? o1 : o2);
  };
  st[0] = pick(0);
  st[1] = pick(1);
  st[2] = pick(2);
}
}  // namespace

void launch_q4_gdn_commit_all(
    const float* /*q8_pool*/, const float* k8_pool, const float* v8_pool,
    const float* b8_pool, const float* g8_pool,
    float* S_pool, const int32_t* d_n_commit, int n_gdn, cudaStream_t s) {
  if (n_gdn <= 0) return;
  k_gdn_commit_all30<<<dim3(32, 4, n_gdn), 256, 0, s>>>(
      k8_pool, v8_pool, b8_pool, g8_pool, S_pool, d_n_commit);
}

void launch_q4_gdn_conv_commit_all(
    const float* qkvz8_pool, float* conv_pool, const int32_t* d_n_commit, int n_gdn, cudaStream_t s) {
  if (n_gdn <= 0) return;
  k_gdn_conv_commit_all30<<<dim3(8192 / 256, n_gdn), 256, 0, s>>>(qkvz8_pool, conv_pool, d_n_commit);
}

void launch_q4_gdn_verify_save_qkvz8(const float* qkvz_12288, float* dst_8x8192, int T, cudaStream_t s) {
  k_gdn_save_qkvz8<<<dim3(2048 / 256, T), 256, 0, s>>>(qkvz_12288, dst_8x8192, T);
}

void launch_q4_gdn_conv_rollback_layer(const float* orig_conv_st, const float* qkvz_8x8192,
                                       float* conv_state, int n_commit, cudaStream_t s) {
  k_gdn_conv_rollback<<<8192 / 256, 256, 0, s>>>(orig_conv_st, qkvz_8x8192, conv_state, n_commit);
}

}  // namespace yskn_q4
