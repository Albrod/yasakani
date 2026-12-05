// SPDX-License-Identifier: Apache-2.0
// YASAKANI Qwen4-35B-A3B Native LNORD Dense Core (K=4/6/8) + DT_LNORD_ROW Embed + DT_MXFP8 HC
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <vector>

namespace yskn_q4 {

// Deterministic H512 sign vector generator matching LNORD_FORMAT_SPEC.md §3.1 (`mulberry32_7919_13`)
inline std::vector<int8_t> q4_mulberry32_signs(int n, int offset = 0, uint32_t seed = 7u) {
  uint32_t s0 = static_cast<uint32_t>(static_cast<uint64_t>(seed) * 7919ull + 13ull);
  if (s0 == 0u) s0 = 0x9E3779B9u;
  std::vector<int8_t> out(n);
  for (int i = 0; i < n; ++i) {
    const uint32_t k = static_cast<uint32_t>(offset + i);
    uint32_t t = s0 + (k + 1u) * 0x6D2B79F5u;
    t = (t ^ (t >> 15)) * (t | 1u);
    t ^= t + (t ^ (t >> 7)) * (t | 61u);
    t ^= t >> 14;
    out[i] = (t < 0x80000000u) ? int8_t(-1) : int8_t(+1);
  }
  return out;
}

// Expand FP16 row scales (.sc) to FP32 tau = fp32(sc) * gamma_K on GPU
void launch_q4_f16_to_tau(const uint16_t* sc_f16, float gamma_K, float* tau_out,
                          size_t count, cudaStream_t s);

// Decode DT_LNORD_ROW embed row(s) [248320, 2048] + inv-H512(rot_in) -> broadcast to 4 HC streams [T, 4, 2048]
void launch_q4_lnord_embed_broadcast(
    const uint32_t* row_words, const uint16_t* sc_f16, const uint16_t* lut_f16,
    const int8_t* sg_in_2048, int K,
    const int32_t* d_ids, float* d_H, int T, cudaStream_t s);

// Dense LNORD GEMV/GEMM [N, Kc] at K in {4, 6, 8} with H512 rot_in and optional H512 rot_out
//   - N % 16 == 0, Kc % 512 == 0; if sg_out_opt != nullptr, N % 512 == 0
//   - Scratch: d_qx_tmp [T, Kc] int8, d_alpha_tmp [T, Kc/512] float
void launch_q4_lnord_dense_linear(
    const uint4* lno, const uint16_t* lut8, const float* tau,
    const int8_t* sg_in, const int8_t* sg_out_opt, int K,
    const float* x, float* y, int N, int Kc, int T,
    int8_t* d_qx_tmp, float* d_alpha_tmp, bool add, cudaStream_t s);

// Same as above but consumes already-rotated (d_qx, d_alpha) without running rot_in!
void launch_q4_lnord_dense_linear_prepped(
    const uint4* lno, const uint16_t* lut8, const float* tau,
    const int8_t* sg_out_opt, int K,
    const int8_t* d_qx, const float* d_alpha, float* y, int N, int Kc, int T,
    bool add, cudaStream_t s);

// Standalone in-place H512 output inverse rotation: y = D_out @ H512 @ y (N % 512 == 0, full PDL!)
void launch_q4_lnord_rot_out_inplace(
    float* y, const int8_t* sg_out, int N, int T, cudaStream_t s);

// Fused 70-CTA (T=1) / 64-CTA 1x-read FP32-exact (T=2..8) PDL: in-place H512 rot_out(qkvz[T, 12288]) + BF16 gdn.ab[64, 2048]!
void launch_q4_lnord_rot_out_gdn_ab(
    float* qkvz_12288, const int8_t* sg_out_12288,
    const uint16_t* w_ab_bf16, const float* x_2048, float* ab_out_64,
    int T, cudaStream_t s);

// Standalone 64-CTA 1x-read 8-token-reuse FP32-exact gdn.ab [64, 2048] for T=2..8 (p1_max32 & non-LNORD paths!)
void launch_q4_gdn_ab_bf16_tc_m8(
    const uint16_t* w_ab_bf16, const float* x_2048, float* ab_out_64,
    int T, cudaStream_t s);

// Fused 1x-FWHT 16-warp float4 H512 rot_out(y_rot[T, 2048]) + HC_combine + next HC_norm (PDL!)
void launch_q4_lnord_rot_out_hc_combine_norm(
    const float* y_rot, const int8_t* sg_out,
    float* H, const float* inj4, const float* next_w1p,
    float* Hn_next, __half* Hn_h_next, int32_t* Hn_qx_next, float* Hn_xsc_next,
    int T, float eps, cudaStream_t s);

// Fused LNORD Shared Expert middle stage: rot_out(sh_gu[T, 1024]) + SwiGLU + rot_in_a8 -> (d_qx[T,512], d_al[T,1])
void launch_q4_lnord_sh_gu_swiglu_rotin(
    const float* sh_gu_rot, const int8_t* sg_out_gu_1024, const int8_t* sg_in_down_512,
    int8_t* d_qx_act, float* d_al_act, int T, cudaStream_t s);

// Fused LNORD Shared Expert epilogue: rot_out(sh_out_rot[T, 2048]) + moe_out += sh_g[t] * sh_out
void launch_q4_lnord_sh_down_rotout_gate_add(
    const float* sh_out_rot, const int8_t* sg_out_down_2048,
    const float* sh_g, float* moe_out, int T, cudaStream_t s);

// Optional DT_MXFP8 (E4M3FN + UE8M0 per 32) HC kernels (for `--hc-dtype mxfp8` LNORD profiles)
void launch_q4_hc_down_inj_mxfp8(
    const uint8_t* w_e4m3, const uint8_t* s_ue8m0, const uint16_t* w_inj_bf16_opt,
    const float* Hn, float* lo_out, __half* lo_h_out, float* inj_out_opt, int T, cudaStream_t s);
void launch_q4_hc_up_mix_mean_mxfp8(
    const uint8_t* w_e4m3, const uint8_t* s_ue8m0, const float* Hn, const float* lo256,
    float* x_out, __half* x_h_out, int T, cudaStream_t s);

// Concatenate split QSA [T, 9216] (qkv) + [T, 640] (idx_qk) -> unified [T, 9856] qsa_in buffer
void launch_q4_qsa_concat_qkv_idx(const float* qkv_9216, const float* idx_640,
                                  float* out_9856, int T, cudaStream_t s);

}  // namespace yskn_q4
