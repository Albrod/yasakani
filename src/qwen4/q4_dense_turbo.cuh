// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
// ============================================================================
// q4_dense_turbo.cuh — Ultra-Fast Dense GEMV, Fused HC_combine_norm,
//                      Ultra-Fused HC_pre, and 1020-CTA LM Head + Argmax
//                      for Qwen4-35B-A3B on Blackwell (RTX 5090 / sm_120a)
//
// Targets:
//   1. M=1 / M=8 Dense GEMV ([2048,4096], [8192,2048], [4096,2048])
//      + 1-Kernel In-Register Fused HC_combine_norm Epilogue
//      Formats: NVFP4, Q8_32, LNORD (K=6 / K=8)
//   2. Ultra-Fused HC_pre (down[256,8192]+inj[4,8192] -> SiLU/2*Sig ->
//      up[8192,256]+sig*Hn+mean -> x[2048])
//      Formats: NVFP4, Q8_32, MXFP8 (E4M3 + UE8M0)
//      Both 1-Kernel 170-CTA Fused (M=1) and 2-Kernel 170-Aligned (M=1 / M=8)
//   3. 1020-CTA (170 SMs x 6, 0% tail wave) Fused LM Head + Argmax [248320,2048]
//      Formats: NVFP4, Q8_32, LNORD K=8
// ============================================================================
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace yskn_q4 {

struct Q4Nvfp4WeightView {
  const uint8_t* w     = nullptr;  // [N, K/2] packed 2x E2M1 nibbles
  const uint8_t* ws    = nullptr;  // [N, K/16] E4M3FN block scales
  const float*   w_out = nullptr;  // [1] scalar outer scale (nullptr -> 1.0f)
  int N = 0;
  int K = 0;
};

struct Q4Q8WeightView {
  const int8_t* wq = nullptr;  // [N, K] symmetric int8
  const __half* ws = nullptr;  // [N, K/32] per-32 FP16 scale
  int N = 0;
  int K = 0;
};

struct Q4Mxfp8WeightView {
  const uint8_t* w        = nullptr;  // [N, K] E4M3FN
  const uint8_t* ws_ue8m0 = nullptr;  // [N, K/32] UE8M0 exponent (2^(b-127))
  const float*   w_out    = nullptr;  // [1] optional outer scale (nullptr -> 1.0f)
  int N = 0;
  int K = 0;
};

struct Q4LnordDenseWeightView {
  const uint4*    lno    = nullptr;  // [N/16, K/512, 2, K_bits/2, 32] uint4
  const uint16_t* lut8   = nullptr;  // [4096] 2x int8 codebook LUT
  const float*    tau    = nullptr;  // [N] per-row FP32 output scale
  const int8_t*   sg_in  = nullptr;  // [K] (+1/-1) input H512 sign vector
  int N      = 0;
  int K      = 0;
  int K_bits = 8;  // 6 or 8
};

struct Q4HcCombineNormDesc {
  float*          H             = nullptr;  // [T, 4, 2048] updated in-place: H += inj * y
  const float*    inj4          = nullptr;  // [T, 4]
  const float*    next_w1p      = nullptr;  // [4, 2048] (nullptr -> skip next hc_norm)
  float*          Hn_next       = nullptr;  // [T, 4, 2048]
  __half*         Hn_h_next     = nullptr;  // [T, 4, 2048] (optional)
  int32_t*        Hn_qx_next    = nullptr;  // [T, 4, 512] packed 4x int8 (optional, for Q8_32)
  float*          Hn_xsc_next   = nullptr;  // [T, 4, 64]  per-32 scale (optional, for Q8_32)
  float           eps           = 1e-6f;
  const uint16_t* next_w_inj    = nullptr;  // [4, 8192] BF16 (optional fused HC_inj on RDNA4 prefill)
  float*          inj_part4_out = nullptr;  // [4, T, 4] FP32 per-stream HC_inj partials
  bool            hn_fp8_out    = false;    // write pre-permuted per-stream FP8 into Hn_qx_next / Hn_xsc_next
};

// Fixed CUDA-Graph-safe workspace (allocate ONCE at startup; zero host sync during replay!)
struct Q4DenseTurboWorkspace {
  static constexpr int kBarSlots = 10;
  static constexpr int kBarStride = 32;  // 128B cache-line padded per barrier

  uint32_t* d_bar           = nullptr;  // [kBarSlots * kBarStride] (cnt, gen) pairs
  float*    d_ss_slots      = nullptr;  // [4 * 4] 4-slot ring buffer for 4-stream ss
  float*    d_lo_part_slots = nullptr;  // [4 * 260] 4-slot ring buffer for 1-kernel HC_pre
  float*    d_hc_lo         = nullptr;  // [max_T * 256]
  __half*   d_hc_lo_h       = nullptr;  // [max_T * 256]
  int32_t*  d_hc_lo_qx      = nullptr;  // [max_T * 64]
  float*    d_hc_lo_xsc     = nullptr;  // [max_T * 8]
  float*    d_hc_lo_part16  = nullptr;  // [4 * 2048] ring slots + [16 * 8 * 256] per-K-chunk partials (M=2..8 HC_pre)
  int32_t*  d_qx_tmp        = nullptr;  // [max_T * 2048] (up to K=8192 packed int8x4)
  float*    d_xsc_tmp       = nullptr;  // [max_T * 256]  (up to K=8192 per-32 scale)
  int8_t*   d_lno_qx        = nullptr;  // [max_T * 8192]
  float*    d_lno_alpha     = nullptr;  // [max_T * 16]
  float*    d_y_tmp         = nullptr;  // [max_T * 2048]
  float*    d_y_part2       = nullptr;  // [2 * max_T * 2048] Split-K=2 partial for LNORD/Q8 gdn.out & qsa.o
  float*    d_lm_val        = nullptr;  // [1024] Stage-1 LM Head per-CTA max values
  int32_t*  d_lm_idx        = nullptr;  // [1024] Stage-1 LM Head per-CTA argmax indices

  int max_T = 0;

  cudaError_t allocate(int max_tokens = 16);
  void free_all();
};

// ============================================================================
// Helper Launchers (Pre-quantize / H512 Rotate)
// ============================================================================

// Fast 1-pass per-32 Q8_32 activation quantizer: x_f32 [T, K] -> qx [T, K/4], xsc [T, K/32]
cudaError_t q4_dense_quant_q8(
    const float* x_f32, int32_t* qx_out, float* xsc_out,
    int T, int K, bool use_pdl, cudaStream_t stream);

// Fast H512 FWHT + INT8 group-512 quantizer: x_f32 [T, K] -> qx [T, K], alpha [T, K/512]
cudaError_t q4_dense_lnord_rot_in(
    const float* x_f32, const int8_t* sg_in,
    int8_t* qx_out, float* alpha_out,
    int T, int K, bool use_pdl, cudaStream_t stream);

// ============================================================================
// Component 1: Ultra-Fast M=1 / M=8 Dense GEMV + Fused HC_combine_norm
// ============================================================================

// Standalone Dense GEMV (M=1 170-SM-aligned zero-tail-wave; M=2..8 8x weight reuse)
cudaError_t q4_dense_gemv_nvfp4(
    const Q4Nvfp4WeightView& w, const __half* x_h, float* y_out,
    int T, bool use_pdl, cudaStream_t stream);

cudaError_t q4_dense_gemv_q8(
    const Q4Q8WeightView& w, const int32_t* qx, const float* xsc, float* y_out,
    int T, bool use_pdl, cudaStream_t stream);

#if defined(YSKN_HIP_RDNA4)
// Fused M=1 Q8_32 K=2048 GEMV (gdn.qkvz) + BF16 [64, 2048] GEMV (gdn.ab) in 1 launch (0-ULP exact!)
cudaError_t q4_dense_gemv_q8_gdn_ab_m1_hip(
    const Q4Q8WeightView& w_qkvz, const uint16_t* w_ab_bf16,
    const float* x_f32, const int32_t* qx, const float* xsc,
    float* y_qkvz, float* y_ab, cudaStream_t stream);

// Fused M=1 dual Q8_32 K=2048 GEMV sharing (qx, xsc): e.g. qsa.qkv + qsa.idx_qk direct to d_qsa_in, or ple.key + ple.val!
cudaError_t q4_dense_gemv_q8_pair_m1_hip(
    const Q4Q8WeightView& w0, const Q4Q8WeightView& w1,
    const int32_t* qx, const float* xsc,
    float* y0, float* y1, cudaStream_t stream);

// 1-Kernel 64-CTA x 256-thr Fused M=1 Q8_32 HC_pre (HC_down + W_inj + split-phase barrier + HC_up + optional Q8 quant)
cudaError_t q4_hc_pre_fused_q8_m1_hip(
    Q4DenseTurboWorkspace& ws,
    const Q4Q8WeightView& down, const uint16_t* w_inj_bf16_opt, const Q4Q8WeightView& up,
    const float* Hn, const int32_t* Hn_qx, const float* Hn_xsc,
    float* x_out, __half* x_h_out, float* inj_out_opt,
    int32_t* x_qx_out_opt, float* x_xsc_out_opt, cudaStream_t stream);
#endif

cudaError_t q4_dense_gemv_lnord(
    Q4DenseTurboWorkspace& ws, const Q4LnordDenseWeightView& w,
    const float* x_f32, float* y_out, int T,
    bool pre_rotated, bool use_pdl, cudaStream_t stream);

// Same as above but consumes external already-rotated (qx_ext, alpha_ext) directly (0 copy, 0 rot_in!)
cudaError_t q4_dense_gemv_lnord_ext(
    const Q4LnordDenseWeightView& w,
    const int8_t* qx_ext, const float* alpha_ext, float* y_out, int T,
    bool use_pdl, cudaStream_t stream);

// Standalone Ultra-Fast 64-CTA HC_combine_norm (outputs H', Hn_next, Hn_h_next, optional Q8 qx/xsc)
cudaError_t q4_hc_combine_norm_turbo(
    Q4DenseTurboWorkspace& ws, const float* y, const Q4HcCombineNormDesc& hc,
    int T, bool use_pdl, cudaStream_t stream);

// Fused [2048, 4096] GEMV + HC_combine_norm (gdn.out / qsa.o — ZERO y[2048] round-trip at M=1!)
cudaError_t q4_dense_out_hc_lnord(
    Q4DenseTurboWorkspace& ws, const Q4LnordDenseWeightView& w,
    const float* x_f32, const Q4HcCombineNormDesc& hc,
    int T, bool pre_rotated, bool use_pdl, cudaStream_t stream);

// ============================================================================
// Component 2: Ultra-Fused HC_pre (NVFP4 / Q8_32 / MXFP8)
//   hc_norm_out [T, 8192] -> down[256,8192] (+*0.25+SiLU) & inj[4,8192] (BF16, +*0.25+2*Sig)
//                         -> up[8192,256] + sigmoid*Hn + 4-stream mean -> x[T,2048], x_h[T,2048]
//   single_kernel_m1=true:  1 single 170-CTA fused kernel for T==1 (zero intermediate DRAM!)
//   single_kernel_m1=false: 2-kernel 170-SM-aligned PDL pair (also used for T>1 with Tx weight reuse!)
// ============================================================================

cudaError_t q4_hc_pre_nvfp4(
    Q4DenseTurboWorkspace& ws,
    const Q4Nvfp4WeightView& w_down,   // [256, 8192]
    const uint16_t* w_inj_bf16,        // [4, 8192] BF16 (nullptr for final_hc)
    const Q4Nvfp4WeightView& w_up,     // [8192, 256]
    const float* Hn, const __half* Hn_h,
    float* x_out, __half* x_h_out, float* inj_out,
    int T, bool single_kernel_m1, bool use_pdl, cudaStream_t stream);

cudaError_t q4_hc_pre_q8(
    Q4DenseTurboWorkspace& ws,
    const Q4Q8WeightView& w_down,      // [256, 8192]
    const uint16_t* w_inj_bf16,        // [4, 8192] BF16 (nullptr for final_hc)
    const Q4Q8WeightView& w_up,        // [8192, 256]
    const float* Hn, const int32_t* Hn_qx, const float* Hn_xsc,
    float* x_out, __half* x_h_out, float* inj_out,
    int T, bool single_kernel_m1, bool use_pdl, cudaStream_t stream);

cudaError_t q4_hc_pre_mxfp8(
    Q4DenseTurboWorkspace& ws,
    const Q4Mxfp8WeightView& w_down,   // [256, 8192]
    const uint16_t* w_inj_bf16,        // [4, 8192] BF16 (nullptr for final_hc)
    const Q4Mxfp8WeightView& w_up,     // [8192, 256]
    const float* Hn, const __half* Hn_h,
    float* x_out, __half* x_h_out, float* inj_out,
    int T, bool single_kernel_m1, bool use_pdl, cudaStream_t stream);

// ============================================================================
// Component 3: 1020-CTA (170 SMs x 6, 0% tail wave) Fused LM Head + Argmax
//   Supports V=248320, K=2048 (and arbitrary multiple-of-16 V, K=2048)
//   Optional `logits_opt`: if non-null, also writes full [V] logits;
//   if null (greedy decode), skips 993 KB DRAM write completely!
// ============================================================================

cudaError_t q4_lm_head_argmax_nvfp4(
    Q4DenseTurboWorkspace& ws,
    const Q4Nvfp4WeightView& w, const __half* x_h,
    int32_t* out_token, float* out_logit_opt, float* logits_opt,
    bool use_pdl, cudaStream_t stream);

cudaError_t q4_lm_head_argmax_q8(
    Q4DenseTurboWorkspace& ws,
    const Q4Q8WeightView& w, const float* x_f32,
    int32_t* out_token, float* out_logit_opt, float* logits_opt,
    bool use_pdl, cudaStream_t stream);

#if defined(YSKN_HIP_RDNA4)
// 2-bit Lloyd-Max LM Head screening table for RDNA 4 (idea: TensorFold head_screen.hpp, Apache-2.0).
// Streams 128.8 MiB (2.125 bpw) to select top-kHot 128-row vocab blocks, then runs 0-ULP exact Q8_32 rescore.
struct Q4HeadScreenTable {
  static constexpr int kHot       = 64;    // M=1: 64 blocks = 8,192 vocab rows (3.3% of V=248320, 2 CTAs/WGP)
  static constexpr int kHotM8     = 32;    // M>=2 & DFlash2: 32 blocks = 4,096 vocab rows (1.65% of V, MALL-resident)
  static constexpr int kMaxBlocks = 2048;  // supports V up to 262,144

  uint4*   d_codes  = nullptr;  // [(K/64) * N_pad] packed 2-bit codes for fdot2
  __half*  d_scales = nullptr;  // [(K/128) * N_pad] per-128-K-group FP16 scales
  __half*  d_xh     = nullptr;  // [max_M * K] normalized FP16 activations
  float*   d_gsum   = nullptr;  // [max_M * (K/128)] per-group FP32 sums of d_xh
  float*   d_bmax   = nullptr;  // [max_M * nb] per-128-row block max screened scores
  int32_t* d_list   = nullptr;  // [max_M * kHot] top-kHot block indices per row
  int V     = 0;
  int K     = 0;
  int nb    = 0;
  int N_pad = 0;
  int max_M = 0;

  bool ready() const {
    return d_codes != nullptr && d_scales != nullptr && K == 2048 && nb > 0 && nb <= kMaxBlocks;
  }
  size_t vram_bytes() const {
    if (!ready()) return 0;
    return static_cast<size_t>(K / 64) * static_cast<size_t>(N_pad) * sizeof(uint4) +
           static_cast<size_t>(K / 128) * static_cast<size_t>(N_pad) * sizeof(__half) +
           static_cast<size_t>(max_M) * (static_cast<size_t>(K) * sizeof(__half) +
                                         static_cast<size_t>(K / 128) * sizeof(float) +
                                         static_cast<size_t>(nb) * sizeof(float) +
                                         static_cast<size_t>(kHot) * sizeof(int32_t));
  }
  cudaError_t build_from_q8(const Q4Q8WeightView& w, int max_rows = 16, cudaStream_t stream = nullptr);
  void free_all();
};

cudaError_t q4_lm_head_argmax_q8_screen_m1_hip(
    Q4DenseTurboWorkspace& ws, const Q4HeadScreenTable& hs,
    const Q4Q8WeightView& w, const float* x_f32,
    int32_t* out_token, float* out_logit_opt, cudaStream_t stream);

cudaError_t q4_lm_head_argmax_q8_screen_mN_hip(
    Q4DenseTurboWorkspace& ws, const Q4HeadScreenTable& hs,
    const Q4Q8WeightView& w, const float* x_f32,
    float* cta_val, int32_t* cta_idx, int32_t* out_tokens,
    int T, cudaStream_t stream);

cudaError_t q4_dfl_lm_head_top16_q8_screen_hip(
    const Q4HeadScreenTable& hs, const Q4Q8WeightView& w,
    const float* hf_f32, const int8_t* qx, const float* xs, float mul,
    float* part_val, int32_t* part_id,
    float* top_val, int32_t* top_id, cudaStream_t stream);
#endif

cudaError_t q4_lm_head_argmax_lnord_k8(
    Q4DenseTurboWorkspace& ws,
    const Q4LnordDenseWeightView& w, const float* x_f32,
    int32_t* out_token, float* out_logit_opt, float* logits_opt,
    bool use_pdl, cudaStream_t stream);

// 1020-CTA Fused M=2..8 LNORD K=8 LM Head + Per-Token Argmax (BIT-EXACT w/ M=1!)
cudaError_t q4_lm_head_argmax_lnord_k8_m8(
    Q4DenseTurboWorkspace& ws,
    const Q4LnordDenseWeightView& w, const float* x_f32,
    float* logits_8_opt, float* cta_val_8x1024, int32_t* cta_idx_8x1024,
    int32_t* out_tokens_8, int T, cudaStream_t stream);

}  // namespace yskn_q4
