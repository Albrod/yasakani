// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
#pragma once

#include <cuda_runtime.h>
#include <cstdint>
#include <string>
#include <vector>

namespace yskn {

struct LoopLoraPair {
  uint16_t* a = nullptr;  // bf16 [rank, in_dim]
  uint16_t* b = nullptr;  // bf16 [out_dim, rank]
  int in_dim = 0;
  int out_dim = 0;
  int rank = 0;
};

struct LoopLayerWeights {
  bool full = false;
  LoopLoraPair qkv, b, a, out;  // GDN layers
  LoopLoraPair q, k, v, o;      // Full attention layers
  LoopLoraPair up, down;        // MLP (all layers)
};

struct LoopLayerPass {
  const LoopLayerWeights* w = nullptr;
  // Pre-folded per-rank scale vectors: scale * (1 + pass_delta[pi] + rem_delta[ri]), F32 [rank]
  float *g_qkv = nullptr, *g_b = nullptr, *g_a = nullptr, *g_out = nullptr;
  float *g_q = nullptr, *g_k = nullptr, *g_v = nullptr, *g_o = nullptr;
  float *g_up = nullptr, *g_down = nullptr;
};

struct LoopWorkspaceEntry {
  int rank = 0;
  float* norm_s_w = nullptr;  // F32 [5120]
  float* norm_a_w = nullptr;  // F32 [5120]
  float* entry_a = nullptr;   // F32 [rank, 10240]
  float* entry_b = nullptr;   // F32 [5120, rank]
  std::vector<float*> gs_eff; // per extra pass e=0..T-2: F32 [5120], already tanh-folded
  std::vector<float*> gm_eff; // per extra pass e=0..T-2: F32 [5120]
};

struct LoopCrossMixer {
  int rank = 0;
  float* norm_w = nullptr;    // F32 [5120]
  float* mix_a = nullptr;     // F32 [rank, 5120]
  float* mix_b = nullptr;     // F32 [5120, rank]
  std::vector<float*> g_eff;  // per extra pass e=0..T-2: F32 [5120]
  std::vector<float*> dk_eff; // per extra pass e=0..T-2: F32 [5120]
};

struct Q35LoopState {
  bool on = false;
  int T = 1;
  int core_start = 24;
  int core_end = 40;
  int coda_lora_layers = 12;
  int max_passes = 8;
  int t_max = 4;
  int entry_rank = 128;
  int mixer_rank = 128;
  int lora_rank = 16;
  float lora_alpha = 32.0f;
  float cd_omega = 0.0f;
  int cd_ref_first = 0;   // 0 = prev (m_{T-2}), 1 = first (m_0)
  int cd_rms_match = 1;
  int cd_think_only = 1;  // 1 = apply LoopCD only inside <think>...</think> (include_end_token=False)
  int think_start_id = 248068; // Qwen3.8 <think>
  int think_end_id = 248069;   // Qwen3.8 </think>
  bool zero_mode = false; // test-only: zero adapters to assert T>1 == T=1 identity

  LoopWorkspaceEntry ws;
  std::vector<LoopCrossMixer> mixers;                 // [core_end - core_start]
  std::vector<LoopLayerWeights> core_w;               // [core_end - core_start]
  std::vector<LoopLayerWeights> coda_w;               // [coda_lora_layers]
  std::vector<std::vector<LoopLayerPass>> core_p;     // [T - 1][core_end - core_start]
  std::vector<LoopLayerPass> coda_p;                  // [coda_lora_layers]

  // Scratch buffers (sized for Pmax rows)
  float* anchor = nullptr;     // [Pmax, 5120]
  float* m0 = nullptr;         // [Pmax, 5120]
  float* m_prev = nullptr;     // [Pmax, 5120]
  float* m_penult = nullptr;   // [Pmax, 5120]
  float* ws_cat = nullptr;     // [Pmax, 10240] (also reused as mixer u [Pmax, 5120])
  float* ws_scale = nullptr;   // [Pmax]
  float* ws_mid = nullptr;     // [Pmax, max(entry_rank, mixer_rank, 16)]
  float* delta_buf = nullptr;  // [Pmax, max(17408, 14336)]
  uint16_t* x_act = nullptr;   // [Pmax, 17408] unrotated bf16 input to out/o/down LoRA
  int32_t* d_think_state = nullptr;    // [1] committed <think> active state (0 or 1)
  int32_t* d_row_think_mask = nullptr; // [Pmax] per-row <think> active mask (0 or 1)
};

// Load safetensors adapter + sibling .json into `st`, allocating device buffers under current DevMemScope.
// `layer_full[l]` indicates whether layer `l` is full_attention (true) or GDN (false).
void q35_loop_load(Q35LoopState& st, const std::string& ckpt_path, const std::vector<bool>& layer_full,
                   int Pmax, int H, int F, size_t* out_adapter_bytes);

// WorkspaceEntry: h_out[M, 5120] = WorkspaceEntry_e(anchor, s_prev) (FP32, BF16-rounded output).
void launch_loop_workspace_entry(const float* anchor, const float* s_prev, const LoopWorkspaceEntry& ws,
                                 int pass_e, float* h_out, float* ws_cat, float* ws_scale, float* ws_mid,
                                 int M, cudaStream_t st);

// CrossPassMixer: h_inout[M, 5120] = CrossPassMixer_e(h_inout, m_prev) (FP32, BF16-rounded output).
void launch_loop_cross_mixer(float* h_inout, const float* m_prev, const LoopCrossMixer& mx, int pass_e,
                             float* ws_u, float* ws_mid, int M, cudaStream_t st);

// Compute per-row <think> mask from committed state + d_toks (+ optional wk tree table),
// and update d_think_state if pass_nc > 0 (in-pass commit).
void launch_loop_think_mask(const int32_t* d_toks, const uint8_t* d_wk, int M, int pass_nc,
                            int start_id, int end_id, int32_t* d_think_state, int32_t* d_row_mask,
                            cudaStream_t st);

// Commit d_row_mask[last_idx] -> *d_think_state during replay_commit.
void launch_loop_think_commit(const int32_t* d_row_mask, int last_idx, int32_t* d_think_state,
                              cudaStream_t st);

// LoopCD-Hidden: h_inout[M, 5120] = rms_match(h + omega * (h - m_ref), h) (FP32, BF16-rounded output).
// When row_mask != nullptr, rows with row_mask[tok] == 0 are left untouched (omega = 0).
void launch_loop_cd_hidden(float* h_inout, const float* m_ref, float omega, int rms_match,
                           const int32_t* row_mask, int M, cudaStream_t st);

// LoRA apply modes:
//   write_f32: out_f32[tok * out_dim + n] = delta
//   add_bf16 : out_bf16[tok * out_stride + col0 + n] = f2bf(bf2f(old) + delta)
//   add_f32  : out_f32[tok * out_stride + col0 + n]  = rbf(old + delta)
void launch_loop_lora_write_f32(const uint16_t* x_bf16, const float* xsm_S, float eps,
                                const LoopLoraPair& lp, const float* gate_f32,
                                float* mid_f32, float* out_f32, int M, cudaStream_t st);

void launch_loop_lora_add_bf16(const uint16_t* x_bf16, const float* xsm_S, float eps,
                               const LoopLoraPair& lp, const float* gate_f32,
                               float* mid_f32, uint16_t* out_bf16, int out_stride, int col0,
                               int M, cudaStream_t st);

void launch_loop_lora_add_f32(const uint16_t* x_bf16, const float* xsm_S, float eps,
                              const LoopLoraPair& lp, const float* gate_f32,
                              float* mid_f32, float* out_f32, int out_stride, int col0,
                              int M, cudaStream_t st);

}  // namespace yskn
