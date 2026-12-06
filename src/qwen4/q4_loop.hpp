// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
//
// YASAKANI Qwen4-35B-A3B Open-Channel Pure-Recurrence Loop Adapter (`Looped-Qwen4-35B-A3B`)
// Portable CUDA (Volta sm_70 .. Blackwell sm_120/121) + AMD ROCm HIP (RDNA 3/4 Wave32) header.
// Define YSKN_Q4_LOOP_HOST_ONLY for pure-CPU host parser / unit-test builds (zero GPU deps).
#pragma once

#ifndef YSKN_Q4_LOOP_HOST_ONLY
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#endif

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace yskn_q4 {

static constexpr int kQ4LoopHcCount = 4;
static constexpr int kQ4LoopHidden = 2048;
static constexpr int kQ4LoopStreamDim = kQ4LoopHcCount * kQ4LoopHidden;  // 8192
static constexpr int kQ4LoopMaxLayers = 64;
static constexpr float kQ4LoopDefaultEps = 1e-6f;
static constexpr int kQ4LoopDefaultThinkStart = 248068;  // Qwen4 <think>
static constexpr int kQ4LoopDefaultThinkEnd = 248069;    // Qwen4 </think>

enum class Q4LoopFormat : int {
  Unknown = 0,
  CanonicalV1 = 1,   // ckpt_best.safetensors (looped-qwen4-exp-v1, 0-centered norms, T=1..8)
  AleshaV3 = 2,      // ckpt_best_alesha_v3.safetensors (version 3, 1-centered norms, T=1..8)
  SidecarMlx = 3,    // mlx/default_t{2,3}/loop_adapter_mlx.safetensors (pre-folded v4 + *_tanh)
  SidecarSushi = 4,  // sushi/default_t{2,3}/ or loop/ (pre-folded sushi_compat=true)
};

inline const char* q4_loop_format_name(Q4LoopFormat f) noexcept {
  switch (f) {
    case Q4LoopFormat::CanonicalV1: return "canonical_v1";
    case Q4LoopFormat::AleshaV3: return "alesha_v3";
    case Q4LoopFormat::SidecarMlx: return "sidecar_mlx";
    case Q4LoopFormat::SidecarSushi: return "sidecar_sushi";
    default: return "unknown";
  }
}

struct Q4LoopConfig {
  Q4LoopFormat format = Q4LoopFormat::Unknown;
  std::string resolved_ckpt_path;
  std::string resolved_meta_path;

  int core_start = 12;
  int core_end = 28;
  int num_passes = 3;
  int max_passes = 8;
  int max_trained_passes = 3;
  int max_slot_cap = 1;  // max(0, max_trained_passes - 2), clamped by optional override

  int hc_count = kQ4LoopHcCount;
  int hidden_size = kQ4LoopHidden;
  int entry_rank = 128;
  int mixer_rank = 128;

  bool per_pass_conditioning = true;
  bool s_hat_rms_match = true;     // true: "rms_match" (default), false: "mul_ref_rms"
  bool delta_rms_match = true;     // v4 Open-Channel per-stream RMS match + tanh gates
  bool mixer_from_core_exit = true;

  float cd_omega = 0.0f;           // Qwen4 v1.0 default: 0.0 (highest 8-suite macro 81.08%)
  bool cd_ref_first = true;        // true: "first" (m0), false: "prev" (m_{T-2})
  bool cd_rms_match = true;
  bool cd_per_stream = true;       // true: [4, 2048] per-stream, false: [8192] global
  bool cd_think_only = true;       // apply LoopCD only inside <think>...</think> (include_end=false)
  float cd_outlier_thresh = 0.0f;  // 0.0 = disabled; >0 (e.g. 8.0) masks |h| > thresh * rms(h)
  int think_start_id = kQ4LoopDefaultThinkStart;
  int think_end_id = kQ4LoopDefaultThinkEnd;

  bool zero_mode = false;          // test-only: zero gates -> exact T>1 == T=1 identity

  std::vector<int> mixer_layers;   // sorted physical layer ids, e.g. {15, 19, 23, 27}
  uint64_t mixer_mask = 0;         // bit `lid` set iff layer `lid` has an active CrossPassMixer

  int num_lora_pairs_total = 0;    // total LoRA sites present in checkpoint
  int num_lora_pairs_nonzero = 0;  // sites with any nonzero lora_b / b_eff_t
  bool has_active_lora = false;    // true iff num_lora_pairs_nonzero > 0
};

struct Q4LoopLoadOptions {
  std::string ckpt_path;  // .safetensors file path or directory containing one
  int num_layers = 40;
  int hc_count = kQ4LoopHcCount;
  int hidden_size = kQ4LoopHidden;

  // Explicit overrides (<0 means "not overridden"; falls back to env if read_env, else JSON/default)
  int override_passes = -1;
  bool has_override_omega = false;
  float override_omega = 0.0f;
  int override_ref_first = -1;      // 0 = prev, 1 = first
  int override_rms_match = -1;      // 0 = off, 1 = on
  int override_per_stream = -1;     // 0 = global, 1 = per_stream
  int override_think_only = -1;     // 0 = all tokens, 1 = <think> only
  bool has_override_outlier = false;
  float override_outlier_thresh = 0.0f;
  int override_zero_mode = -1;      // 0 = normal, 1 = zero gates
  int override_clamp_slot = -1;     // >= 0 overrides max_slot_cap
  bool read_env = true;             // read YSKN_LOOP_* env vars when override is unset
};

// Pure-CPU parsed & pre-folded host representation (zero GPU dependency, directly unit-testable).
// Layouts chosen for 100% coalesced GPU loads:
//   - A matrices: [rank, K] row-major BF16 (Stage A reads contiguous K per rank)
//   - B_t matrices: [rank, 8192] row-major BF16 (Stage B reads contiguous 8192 per rank)
//   - norm weights: 1-centered FP32 [8192] = (1 + w_zero_centered)
//   - gates: final effective FP32 [8192] with tanh / (1 + tanh) already folded exactly once
struct Q4LoopHostMixer {
  int layer_id = -1;
  int rank = 0;
  std::vector<float> norm_w1p;                  // [8192] 1-centered FP32
  std::vector<uint16_t> mix_a_bf16;             // [rank, 8192] BF16
  std::vector<uint16_t> mix_b_t_bf16;           // [rank, 8192] BF16 (transposed!)
  std::vector<std::vector<float>> g_eff;        // [T-1][8192] FP32
  std::vector<std::vector<float>> one_plus_dk;  // [T-1][8192] FP32
};

struct Q4LoopHostBundle {
  Q4LoopConfig cfg;

  int ws_rank = 0;
  std::vector<float> norm_s_w1p;                // [8192] 1-centered FP32
  std::vector<float> norm_a_w1p;                // [8192] 1-centered FP32
  std::vector<uint16_t> entry_a_bf16;           // [ws_rank, 16384] BF16
  std::vector<uint16_t> entry_b_t_bf16;         // [ws_rank, 8192] BF16 (transposed!)
  std::vector<std::vector<float>> ws_gs_eff;    // [T-1][8192] FP32 (tanh folded)
  std::vector<std::vector<float>> ws_gm_eff;    // [T-1][8192] FP32 (tanh folded if delta_rms_match)

  std::vector<Q4LoopHostMixer> mixers;          // sorted by layer_id
  std::array<int, kQ4LoopMaxLayers> mixer_slot_of_layer{};

  Q4LoopHostBundle() { mixer_slot_of_layer.fill(-1); }
};

// Parse safetensors + optional sibling .json into normalized host bundle (pure CPU, no CUDA/HIP calls).
void q4_loop_parse_host(const Q4LoopLoadOptions& opt, Q4LoopHostBundle& out);

// Portable IEEE-754 RNE FP32 <-> BF16 host conversion helpers (exposed for tests).
uint16_t q4_loop_host_f32_to_bf16(float x) noexcept;
float q4_loop_host_bf16_to_f32(uint16_t u) noexcept;

#ifndef YSKN_Q4_LOOP_HOST_ONLY

// Optional fused next-layer Grouped RMSNorm epilogue descriptor matching `q4_hc_ple.cu::launch_q4_hc_norm`.
// When `next_w1p != nullptr && Hn_next != nullptr`, `k_q4_loop_ws_fin` / `k_q4_loop_mx_fin` compute
// `Hn_next` (FP32), optional `Hn_h_next` (FP16), and optional `Hn_qx_next`/`Hn_xsc_next` (Q8_32)
// in the exact same kernel pass with zero DRAM round-trip on `d_H_`.
struct Q4LoopHcNextNormDesc {
  const float* next_w1p = nullptr;  // [4, 2048] 1-centered FP32 norm weights of next layer
  float* Hn_next = nullptr;         // [M, 4, 2048] FP32
  __half* Hn_h_next = nullptr;      // [M, 4, 2048] FP16 (optional)
  int32_t* Hn_qx_next = nullptr;    // [M, 4, 512] packed int8x4 Q8_32 (optional; paired with Hn_xsc_next)
  float* Hn_xsc_next = nullptr;     // [M, 4, 64] FP32 block scales (optional)
  float eps = kQ4LoopDefaultEps;
};

struct Q4LoopWorkspaceEntry {
  int rank = 0;
  float* norm_s_w1p = nullptr;        // F32 [8192]
  float* norm_a_w1p = nullptr;        // F32 [8192]
  uint16_t* entry_a_bf16 = nullptr;   // BF16 [rank, 16384]
  uint16_t* entry_b_t_bf16 = nullptr; // BF16 [rank, 8192]
  std::vector<float*> gs_eff;         // [T-1], each F32 [8192]
  std::vector<float*> gm_eff;         // [T-1], each F32 [8192]
};

struct Q4LoopCrossMixer {
  int layer_id = -1;
  int rank = 0;
  float* norm_w1p = nullptr;          // F32 [8192]
  uint16_t* mix_a_bf16 = nullptr;     // BF16 [rank, 8192]
  uint16_t* mix_b_t_bf16 = nullptr;   // BF16 [rank, 8192]
  std::vector<float*> g_eff;          // [T-1], each F32 [8192]
  std::vector<float*> one_plus_dk;    // [T-1], each F32 [8192]
};

struct Q4LoopState {
  bool on = false;
  Q4LoopConfig cfg;

  Q4LoopWorkspaceEntry ws;
  std::vector<Q4LoopCrossMixer> mixers;
  std::array<int, kQ4LoopMaxLayers> mixer_slot_of_layer{};

  // Device scratch buffers sized for `max_tokens` (allocated only when `on == true`)
  int max_tokens = 0;
  float* anchor = nullptr;            // [max_tokens, 8192] FP32
  float* m0 = nullptr;                // [max_tokens, 8192] FP32 (allocated if LoopCD enabled or requested)
  float* m_prev = nullptr;            // [max_tokens, 8192] FP32
  float* m_penult = nullptr;          // [max_tokens, 8192] FP32 (allocated only if T>=3 && !cd_ref_first)
  float* ws_mid = nullptr;            // [max_tokens, max_rank] FP32
  float* ws_stats = nullptr;          // [max_tokens, 4, 2] FP32: (rms_a, s_scale)
  float* ws_ns_owned = nullptr;       // optional [max_tokens, 8192] if caller does not alias d_Hn_
  float* ws_na_owned = nullptr;       // optional [max_tokens, 8192] if caller does not alias d_qkvz_
  int32_t* d_think_state = nullptr;   // [1] committed <think> active flag (0 or 1)
  int32_t* d_row_think_mask = nullptr;// [max_tokens] per-row <think> mask (0 or 1)

  std::vector<void*> gpu_allocs;
  size_t adapter_bytes = 0;
  size_t scratch_bytes = 0;

  Q4LoopState() { mixer_slot_of_layer.fill(-1); }
  ~Q4LoopState() { free_all(); }
  Q4LoopState(const Q4LoopState&) = delete;
  Q4LoopState& operator=(const Q4LoopState&) = delete;

  bool has_mixer(int lid) const noexcept {
    return (lid >= 0 && lid < kQ4LoopMaxLayers) && (mixer_slot_of_layer[size_t(lid)] >= 0);
  }
  const Q4LoopCrossMixer* mixer_for(int lid) const noexcept {
    if (lid < 0 || lid >= kQ4LoopMaxLayers) return nullptr;
    const int idx = mixer_slot_of_layer[size_t(lid)];
    return (idx >= 0) ? &mixers[size_t(idx)] : nullptr;
  }

  void free_all() noexcept;
};

// Load adapter weights & allocate scratch buffers on the current CUDA/HIP device.
// If `alloc_own_norm_scratch == false`, caller supplies dead engine buffers (`d_Hn_`, `d_qkvz_`)
// to `launch_q4_loop_workspace_entry` / `launch_q4_loop_cross_mixer`, saving 32 MiB VRAM at M=512.
void q4_loop_load(Q4LoopState& st, const Q4LoopLoadOptions& opt,
                  int max_tokens = 512, bool alloc_own_norm_scratch = false);

// Reset <think> tracking state (call inside EngineQwen4::reset()).
void q4_loop_reset_state(Q4LoopState& st, cudaStream_t s);

// Lazily allocate LoopCD reference scratch buffers when omega is switched from 0.0f to non-zero at runtime.
void q4_loop_ensure_cd_buffers(Q4LoopState& st);

// 1. HCWorkspaceEntry: h_out[M, 8192] = WorkspaceEntry_{pass_e}(anchor, s_prev)
//    + optional fused next-layer HC Grouped RMSNorm (Hn_next, Hn_h_next, Hn_qx_next, Hn_xsc_next).
//    `ns_buf` and `na_buf` must each hold `[M, 8192]` FP32 (may alias dead engine buffers `d_Hn_`, `d_qkvz_`).
void launch_q4_loop_workspace_entry(
    const float* anchor, const float* s_prev, const Q4LoopWorkspaceEntry& ws,
    int pass_e, bool s_hat_rms_match, bool delta_rms_match, float eps,
    float* h_out, float* ns_buf, float* na_buf, float* ws_stats, float* ws_mid,
    const Q4LoopHcNextNormDesc* next_norm_opt, int M, cudaStream_t s);

// 2. HCCrossPassMixer: h_inout[M, 8192] = CrossPassMixer_{pass_e}(h_inout, m_prev)
//    + optional fused next-layer HC Grouped RMSNorm.
//    `u_buf` must hold `[M, 8192]` FP32 (may alias dead engine buffer `d_Hn_` or `d_qkvz_`).
void launch_q4_loop_cross_mixer(
    float* h_inout, const float* m_prev, const Q4LoopCrossMixer& mx,
    int pass_e, bool delta_rms_match, float eps,
    float* u_buf, float* ws_mid,
    const Q4LoopHcNextNormDesc* next_norm_opt, int M, cudaStream_t s);

// 3. LoopCD-Hidden: per-stream ([4, 2048]) or global ([8192]) RMS-matched extrapolation.
//    Optional `row_mask[M]` gates rows (0 = untouched). Optional `outlier_rms_thresh > 0`
//    protects channels with |h| > thresh * rms(h) from extrapolation and RMS scaling.
//    No-op when `omega == 0.0f` or `M <= 0`.
void launch_q4_loop_cd_hidden(
    float* h_inout, const float* m_ref,
    float omega, bool rms_match, bool per_stream, float outlier_rms_thresh, float eps,
    const int32_t* row_mask, int M, cudaStream_t s);

// 4. <think>...</think> state machine (CUDA Graph safe, 0 host sync).
//    - In normal decode/prefill (`commit_now == true`): computes `d_row_mask[0..M-1]` and commits `d_row_mask[M-1]`.
//    - In M=8 speculative verify (`commit_now == false`): computes `d_row_mask[0..M-1]` read-only;
//      later `commit_graph_` calls `launch_q4_loop_think_commit(d_row_mask, d_n_commit, d_think_state, s)`.
void launch_q4_loop_think_mask(
    const int32_t* d_toks, int M, bool commit_now,
    int start_id, int end_id,
    int32_t* d_think_state, int32_t* d_row_mask, cudaStream_t s);

void launch_q4_loop_think_commit(
    const int32_t* d_row_mask, const int32_t* d_n_commit,
    int32_t* d_think_state, cudaStream_t s);

#endif  // YSKN_Q4_LOOP_HOST_ONLY

}  // namespace yskn_q4
