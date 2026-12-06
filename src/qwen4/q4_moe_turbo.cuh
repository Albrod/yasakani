// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
// ============================================================================
// q4_moe_turbo.cuh — Ultra-Fast NVFP4 SwiGLU MoE for Qwen4-35B-A3B (sm_120a)
//   (E=256, top_k=8, H=2048, I=512, interleaved w13 + separate gate/up outer2)
//
// Three specialized execution paths:
//   - Path A (M == 1, Decode):
//       Zero-spill slice-outer W13 with cache-streaming `ld.global.cs` weights,
//       Blackwell sm_120a native `cvt.rn.f16x2.e2m1x2 / e4m3x2`, FP16 `act_h`
//       handoff, and 1-expert-per-CTA contiguous-burst atomic W2 (2 launches/L,
//       zero SMEM, zero __syncthreads(), zero pair_out traffic).
//       Target: > 1.3 TB/s effective DRAM bandwidth on RTX 5090.
//   - Path B (M == 2..63, esp. M == 8 DFlash2 Verify):
//       1-CTA fused grouper + x->half2 + zero-out, zero-spill grouped W13
//       (reads & unpacks each active expert weight STRICTLY ONCE), and
//       zero-SMEM grouped atomic W2 (3 launches total for M <= 8!).
//   - Path C (M >= 64, Prefill Grouped GEMM):
//       Multi-CTA histogram/scan/scatter grouper + Blackwell sm_120a native
//       NVFP4 Tensor Core (`mma.sync.aligned.kind::mxf4nvf4.block_scale.m16n8k64`)
//       with configurable residual planes (1=W4A4 max speed, 2=near-BF16, 3=near-FP32).
// ============================================================================
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

// ---- Self-contained V100 (sm_70) + AMD ROCm HIP (gfx1100/gfx1201) portability macros ----
#ifndef Q4_IS_HIP
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(YSKN_HIP)
#define Q4_IS_HIP 1
#else
#define Q4_IS_HIP 0
#endif
#endif

#ifndef Q4_FORCE_SM70
#if defined(YSKN_FORCE_SM70_PATH) && (YSKN_FORCE_SM70_PATH + 0)
#define Q4_FORCE_SM70 1
#else
#define Q4_FORCE_SM70 0
#endif
#endif

#ifndef Q4_FORCE_AMD_SIM
#if defined(YSKN_FORCE_AMD_SIM_PATH) && (YSKN_FORCE_AMD_SIM_PATH + 0)
#define Q4_FORCE_AMD_SIM 1
#else
#define Q4_FORCE_AMD_SIM 0
#endif
#endif

#ifndef Q4_NO_PTX
#if Q4_IS_HIP || Q4_FORCE_AMD_SIM
#define Q4_NO_PTX 1
#else
#define Q4_NO_PTX 0
#endif
#endif

#ifndef Q4_HAS_SM80
#if !Q4_NO_PTX && !Q4_FORCE_SM70 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
#define Q4_HAS_SM80 1
#else
#define Q4_HAS_SM80 0
#endif
#endif

#ifndef Q4_HAS_SM90
#if !Q4_NO_PTX && !Q4_FORCE_SM70 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
#define Q4_HAS_SM90 1
#else
#define Q4_HAS_SM90 0
#endif
#endif

#ifndef Q4_HAS_SM120
#if !Q4_NO_PTX && !Q4_FORCE_SM70 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
#define Q4_HAS_SM120 1
#else
#define Q4_HAS_SM120 0
#endif
#endif

#ifndef Q4_PORTABLE_BF16
#if !Q4_HAS_SM80
#define Q4_PORTABLE_BF16 1
#else
#define Q4_PORTABLE_BF16 0
#endif
#endif

namespace yskn_q4 {

struct Q4MoeTurboWorkspace {
  static constexpr int kE = 256;
  static constexpr int kTopK = 8;

  int max_T = 0;
  int max_planes = 0;

  // Grouping metadata (CUDA-Graph safe: fixed upper-bound allocation)
  int32_t* d_gcount = nullptr;   // [1]
  int32_t* d_gexp   = nullptr;   // [256]
  int32_t* d_goff   = nullptr;   // [257]
  int32_t* d_gpairs = nullptr;   // [max_T * 8]
  int32_t* d_cnt    = nullptr;   // [256] (large grouper scratch)
  int32_t* d_wpos   = nullptr;   // [256] (large grouper scratch)

  // Intermediate FP32 & FP16 activations / per-pair outputs
  float*   d_act      = nullptr; // [max_T * 8, I]
  float*   d_pair_out = nullptr; // [max_T * 8, H]
  __half*  d_x_h      = nullptr; // [max_T, H]     (pre-converted half for grouped W13)
  __half*  d_act_h    = nullptr; // [max_T * 8, I] (half SwiGLU handoff W13 -> W2)

  // Blackwell NVFP4 TC packed activation scratch (sized for max(T*H, T*8*I))
  uint8_t* d_nvfp4_scratch = nullptr;
  size_t   nvfp4_scratch_bytes = 0;

  cudaError_t allocate(int max_tokens, int H = 2048, int I = 512, int planes = 3);
  void free_all();
};

enum class Q4MoeForcePath : int {
  AUTO             = 0,
  M1_FUSED_FP32    = 1,
  M1_FUSED_H2      = 2,
  M1_TURBO_P2_PDL  = 3,
  M1_TURBO_P4_PDL  = 4,
  M1_TURBO_128_PDL = 5,
  M1_TURBO_P4_1K   = 6,
  M1_SPLIT_H2      = 7,
  GROUPED_REUSE    = 8,
  TC_NVFP4_1P      = 9,
  TC_NVFP4_2P      = 10,
  TC_NVFP4_3P      = 11,
};

// Drop-in replacement for `launch_q4_moe_nvfp4` in work/engine/q4_kernels.cuh
void launch_q4_moe_nvfp4_turbo(
    const float* x,                // [T, H]
    const uint32_t* d_eid,         // [T, 8]
    const float* d_ew,             // [T, 8]
    const uint8_t* w13,            // [256, 2*I, H/2] interleaved gate(2j)/up(2j+1)
    const uint8_t* w13_sc,         // [256, 2*I, H/16] E4M3
    const float* w13_outer2,       // [256, 2] (gate, up)
    const uint8_t* w2,             // [256, H, I/2]
    const uint8_t* w2_sc,          // [256, H, I/16] E4M3
    const float* w2_outer,         // [256]
    float* out,                    // [T, H]
    int T, int H, int I, int K_top,
    Q4MoeTurboWorkspace& ws,
    cudaStream_t s,
    int tc_planes = 2,
    Q4MoeForcePath force_path = Q4MoeForcePath::AUTO);

// Stage-only helpers for microbenchmark breakdown (W13 vs W2 at M=1)
void launch_q4_moe_m1_stage_bench(
    int stage,  // 0 = W13 only, 1 = W2 only
    Q4MoeForcePath path,
    const float* x, const uint32_t* d_eid, const float* d_ew,
    const uint8_t* w13, const uint8_t* w13_sc, const float* w13_outer2,
    const uint8_t* w2, const uint8_t* w2_sc, const float* w2_outer,
    float* out, Q4MoeTurboWorkspace& ws, cudaStream_t s);

}  // namespace yskn_q4
