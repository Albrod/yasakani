// SPDX-License-Identifier: Apache-2.0
// YASAKANI Qwen4-35B-A3B Standalone Engine Header (v7: DenseTurbo + Prefill TC + DFlash2 + Native LNORD + PLE4)
#pragma once

#include "q4_format.hpp"
#include "q4_kernels.cuh"
#include "q4_dense_turbo.cuh"
#include "q4_moe_turbo.cuh"
#include "q4_moe_lnord.cuh"
#include "q4_lnord_dense.cuh"
#include "q4_dflash2.hpp"
#include "q4_vision.hpp"
#include <array>
#include <atomic>
#include <cuda_runtime.h>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace yskn_q4 {

struct Q4LayerWeights {
  bool is_qsa = false;
  bool has_ple = false;
  int gdn_idx = -1;  // 0..29 for GDN layers
  int qsa_idx = -1;  // 0..9 for QSA layers

  float* attn_hc_norm = nullptr;
  Q4Weight attn_hc_down, attn_hc_inj, attn_hc_up;
  float* mlp_hc_norm = nullptr;
  Q4Weight mlp_hc_down, mlp_hc_inj, mlp_hc_up;

  Q4Weight ple_key, ple_val;
  float *ple_norm_key = nullptr, *ple_norm_query = nullptr, *ple_norm_conv = nullptr, *ple_conv1d = nullptr;

  Q4Weight gdn_qkvz, gdn_ab, gdn_out;
  float *gdn_conv1d = nullptr, *gdn_A_log = nullptr, *gdn_dt_bias = nullptr, *gdn_norm = nullptr;

  bool qsa_split_qkv = false;
  Q4Weight qsa_qkv_idx, qsa_qkv, qsa_idx_qk, qsa_o;
  float *qsa_q_norm = nullptr, *qsa_k_norm = nullptr, *qsa_iq_norm = nullptr, *qsa_ik_norm = nullptr;

  Q4Weight moe_router;
  Q4Weight sh_gu, sh_down;
  bool sh_gu_contiguous = false;
  float* sh_gate = nullptr;

  // NVFP4 MoE
  uint8_t *w13 = nullptr, *w13_sc = nullptr;
  float* w13_outer = nullptr;
  uint8_t *w2 = nullptr, *w2_sc = nullptr;
  float* w2_outer = nullptr;

  // Native YASAKANI LNORD MoE (K=4/6/8)
  bool moe_is_lnord = false;
  Q4MoeLnordWeights moe_lnord{};

  float *gdn_conv_st = nullptr, *gdn_S = nullptr;
  float* ple_conv_st = nullptr;
  uint16_t *k_bf16 = nullptr, *v_bf16 = nullptr;
  Q4RotG4Layer rotg4{};
  uint8_t* idx_kp_fp8 = nullptr;
  float* idx_kp_sc = nullptr;
  float* idx_tail_k = nullptr;
  int32_t *idx_tail_pos0 = nullptr, *idx_tail_len = nullptr;
};

struct LayerChecksum {
  int layer = 0;
  float rms = 0.0f;
  float sum = 0.0f;
  float head4[4] = {};
};

struct SpecRoundResult {
  int n_tokens = 0;    // Total emitted tokens written to out_tokens (1..8)
  int n_drafted = 0;   // Draft tokens proposed (7 for DFlash2, 0 if disabled)
  int n_accepted = 0;  // Draft tokens matched (0..7)
  bool stopped = false;
};

class EngineQwen4 {
 public:
  EngineQwen4(const std::string& yq4_path, const std::string& ple_path,
              int max_ctx, bool use_rotg4 = true, const std::string& dflash2_path = "",
              int ple_mode_req = 0);
  ~EngineQwen4();

  EngineQwen4(const EngineQwen4&) = delete;
  EngineQwen4& operator=(const EngineQwen4&) = delete;

  void load_dflash2(const std::string& yskn_path);
  void set_dflash_tap_mode(int mode) { destroy_graph(); dflash_tap_mode_ = mode; }

  // On-demand Vision Tower (0 GiB VRAM in text-only mode!) + 3D MRoPE Multimodal Prefill
  void load_vision(const std::string& yskn_path);
  void unload_vision();
  bool has_vision() const { return vision_ && vision_->is_loaded(); }
  size_t vision_vram_bytes() const {
    return (vision_ && vision_->is_loaded()) ? (vision_->weight_bytes() + vision_->scratch_bytes()) : 0u;
  }
  int encode_image_patches(const float* patches_f32, int grid_t, int grid_h, int grid_w,
                           uint16_t* out_embeds_bf16, int max_out_toks);
  int encode_rgb_u8(const uint8_t* rgb_u8, int n_frames, int height_px, int width_px,
                    uint16_t* out_embeds_bf16, int max_out_toks);
  int32_t prefill_multimodal(const std::vector<int32_t>& ids,
                             const uint16_t* vis_embeds_bf16, int n_vis_toks,
                             const std::vector<GridTHW>& image_grids,
                             const std::vector<GridTHW>& video_grids = {},
                             std::vector<LayerChecksum>* out_chk = nullptr);

  void reset();
  int32_t prefill(const std::vector<int32_t>& ids, std::vector<LayerChecksum>* out_chk = nullptr);
  int32_t decode_one(int32_t tok_id, bool use_graph = true, bool update_draft = true);
  SpecRoundResult decode_speculative_round(
      int32_t frontier_tok, int max_draft,
      const int32_t* stop_ids, int n_stop_ids,
      int32_t* out_tokens, int max_out, bool use_graph = true);
  void profile_decode(int iters = 16);
  void profile_verify_m8(int iters = 16);
  void get_logits(std::vector<float>& out);

  void request_cancel() { cancel_flag_.store(true, std::memory_order_relaxed); }
  void clear_cancel() { cancel_flag_.store(false, std::memory_order_relaxed); }
  bool is_cancelled() const { return cancel_flag_.load(std::memory_order_relaxed); }

  int vocab_size() const { return V_; }
  int hidden_size() const { return H_; }
  int num_layers() const { return L_; }
  int max_ctx() const { return max_ctx_; }
  int position() const { return pos_; }
  bool kv_is_rotg4() const { return use_rotg4_; }
  bool has_dflash2() const { return dflash_ != nullptr; }
  bool is_lnord() const { return has_lnord_; }
  int ple_mode() const { return ple_is_mmap_ ? 3 : (ple_meta_.is_ple4 ? 2 : 1); }  // 1=FP8 pinned, 2=Q4 pinned, 3=mmap
  int64_t kv_bytes_per_tok() const { return use_rotg4_ ? 5760LL : 21120LL; }
  size_t vram_bytes() const {
    return vram_alloc_ + (dflash_ ? dflash_->vram_bytes() : 0u) + vision_vram_bytes();
  }
  size_t host_ple_bytes() const { return host_ple_bytes_; }

 private:
  void* alloc_gpu(size_t bytes);
  float* upload_f32(const Yqk4Container& c, const std::string& name);
  const int8_t* get_lnord_sign(int n, int offset);
  float* upload_f16_as_tau(const Yqk4Container& c, const std::string& sc_name, float gamma_K);
  Q4Weight upload_linear(const Yqk4Container& c, const std::string& name, bool has_rot_out = false);

  void run_linear(const Q4Weight& w, const float* x, const __half* x_h, float* y, int T, bool use_pdl,
                  bool lnord_pre_rotated = false);
  void run_hc_pre(const Q4Weight& down, const Q4Weight* inj_opt, const Q4Weight& up,
                  const float* Hn, const __half* Hn_h, const int32_t* Hn_qx, const float* Hn_xsc,
                  float* x_out, __half* x_h_out, float* inj_out, int T, bool use_pdl);
  void run_out_hc_combine(const Q4Weight& w_out, const float* act_f32, const __half* act_h,
                          const Q4HcCombineNormDesc& hc_desc, int T, bool use_pdl, bool act_prepped = false);
  void forward_tokens(int T, bool need_logits, std::vector<LayerChecksum>* out_chk,
                      int sparse_gcap_override = -1, bool verify_m8 = false,
                      const int32_t* d_mrope_pos3 = nullptr,
                      const uint16_t* d_vis_bf16 = nullptr,
                      const int32_t* d_vis_pos_idx = nullptr, int n_vis_toks = 0);
  void ensure_verify_buffers();
  void ensure_commit_graph();
  void destroy_graph();
  void stage_ple_mmap_async(const int32_t* ids, int T);

  int H_ = 2048, L_ = 40, V_ = 248320, hc_ = 4, hc_lr_ = 256;
  int max_ctx_ = 32768, pos_ = 0;
  int num_sms_ = 128;
  int n_gdn_ = 0, n_qsa_ = 0, ple_layer_idx_ = -1;
  float eps_ = 1e-6f, rope_theta_ = 1e7f;
  bool use_rotg4_ = true;
  bool hc_is_q8_ = false;
  bool hc_is_nvfp4_ = false;
  bool hc_is_mxfp8_ = false;
  bool has_lnord_ = false;
  bool moe_is_lnord_ = false;
  bool qsa_has_split_ = false;
  bool lnord_sh_gu_contig_ = false;
  uint32_t lnord_sign_seed_ = 7u;
  int dflash_tap_mode_ = 4;  // 4=next-layer attn_hc_mix (d_x_ at i-1, official SGLang 2.1-2.5x accept!), 0=entry(H), 1=exit(H), 2=post-attn-HC(x), 3=post-mlp-HC(x), 5=next-layer Hn
  size_t vram_alloc_ = 0;
  size_t host_ple_bytes_ = 0;
  std::atomic<bool> cancel_flag_{false};

  cudaStream_t st_ = nullptr;
  cudaStream_t st_ple_ = nullptr;
  cudaEvent_t ev_ple_start_ = nullptr;
  cudaEvent_t ev_ple_done_ = nullptr;
  std::vector<void*> gpu_allocs_;

  // Shared LNORD global LUTs (idx 0=K4, 1=K6, 2=K8) and cached H512 sign vectors
  uint16_t* d_lnord_lut_f16_[3] = {nullptr, nullptr, nullptr};
  uint16_t* d_lnord_lut8_[3] = {nullptr, nullptr, nullptr};
  float lnord_gamma_[3] = {1.0f, 1.0f, 1.0f};
  std::map<std::pair<int, int>, int8_t*> d_lnord_signs_;

  uint8_t* h_ple_pinned_ = nullptr;
  MmapFile ple_mmap_;
  bool ple_is_mmap_ = false;
  uint64_t ple_total_rows_ = 0;
  float* h_ple_stage_f32_ = nullptr;        // [kTmax, 2048] pinned staging for PLE_MMAP (4 MiB)
  uint16_t* h_ple_stage_h_ = nullptr;       // [kTmax, 2048] pinned staging for PLE_MMAP (2 MiB, IEEE f16)
  cudaEvent_t ev_ple_stage_done_ = nullptr;
  bool ple_stage_busy_ = false;
  float ple_e4m3_lut_[256] = {};
  PleGpuMeta ple_meta_{};
  int32_t* d_ple_ctx2_ = nullptr;
  int32_t ple_ctx2_h_[2] = {248044, 248044};

  Q4Weight embed_, lm_head_;
  float* final_hc_norm_ = nullptr;
  Q4Weight final_hc_down_, final_hc_up_;
  std::vector<Q4LayerWeights> layers_;
  float* d_gdn_S_pool_ = nullptr;     // Contiguous [30, 32, 128, 128] FP32 (60 MiB)
  float* d_gdn_conv_pool_ = nullptr;  // Contiguous [30, 8192, 3] FP32 (2.81 MiB)

  static constexpr int kTmax = 512;
  int32_t *d_ids_ = nullptr, *d_pos0_ = nullptr, *d_tok_out_ = nullptr;
  float *d_H_ = nullptr, *d_Hn_ = nullptr, *d_hc_lo_ = nullptr, *d_hc_inj_ = nullptr;
  __half *d_Hn_h_ = nullptr, *d_hc_lo_h_ = nullptr, *d_x_h_ = nullptr;
  __half *d_ple_emb_h_ = nullptr, *d_gout_h_ = nullptr, *d_qsa_out_h_ = nullptr, *d_moe_act_h_ = nullptr;
  __half* d_sh_act_h_ = nullptr;
  int32_t* d_Hn_qx_ = nullptr;
  float* d_Hn_xsc_ = nullptr;
  float *d_x_ = nullptr, *d_y_ = nullptr;
  float *d_ple_emb_ = nullptr, *d_ple_k_ = nullptr, *d_ple_v_ = nullptr, *d_ple_gv_ = nullptr, *d_ple_gvn_ = nullptr;
  float *d_qkvz_ = nullptr, *d_ab_ = nullptr, *d_gq_ = nullptr, *d_gk_ = nullptr, *d_gv_ = nullptr, *d_gz_ = nullptr;
  float *d_gbeta_ = nullptr, *d_gg_ = nullptr, *d_gcore_ = nullptr, *d_gout_ = nullptr;
  float *d_qsa_in_ = nullptr, *d_qsa_qkv_tmp_ = nullptr, *d_qsa_idx_tmp_ = nullptr;
  float *d_qsa_q_ = nullptr, *d_qsa_gate_ = nullptr, *d_qsa_iq_ = nullptr, *d_qsa_out_ = nullptr;
  float *d_qsa_pm_ = nullptr, *d_qsa_pl_ = nullptr, *d_qsa_po_ = nullptr;
  int32_t* d_sel_idx_ = nullptr;
  float* d_idx_scores_ = nullptr;
  float *d_rlog_ = nullptr, *d_ew_ = nullptr, *d_sh_g_ = nullptr;
  float *d_sh_gu_ = nullptr, *d_sh_act_ = nullptr, *d_sh_out_ = nullptr;
  uint32_t* d_eid_ = nullptr;
  float* d_logits_ = nullptr;     // [V] for T=1 / prefill last token
  float* d_arg_val_ = nullptr;    // [8 * 256] for T=1..8 argmax
  int32_t* d_arg_idx_ = nullptr;  // [8 * 256]
  int32_t* d_bar_ = nullptr;
  int8_t* d_lnord_qx_ = nullptr;  // [kTmax, 4096] for LNORD Dense prefill
  float* d_lnord_al_ = nullptr;   // [kTmax, 8]
  int32_t* d_q8_qx_tmp_ = nullptr;  // [kTmax, 1024] (4096 int8) for Q8_32 prefill INT8 TC
  float* d_q8_xsc_tmp_ = nullptr;   // [kTmax, 128]

  // Turbo Workspaces
  Q4DenseTurboWorkspace dt_ws_{};
  Q4GdnChunkHandle* gdn_wy_ = nullptr;
  Q4MoeTurboWorkspace moe_turbo_ws_{};
  Q4MoeLnordWorkspace moe_lnord_ws_{};

  // Optional DFlash2 Drafter + Zero-Copy Read-Only M=8 Verify & 1-Graph Parallel Commit Buffers
  std::unique_ptr<Q4DFlash2> dflash_;
  bool verify_bufs_ready_ = false;
  float* d_logits_8_ = nullptr;           // [8, V] (allocated only for BF16/MXFP8 fallback)
  int32_t* d_ver_toks_out_ = nullptr;     // alias into d_ids_ + 8 (single 64B D2H readback!)
  int32_t* d_n_commit_ = nullptr;         // [1] device parameter for unified parallel commit_graph_
  int32_t* h_ver_pin_ = nullptr;          // [16] pinned host buffer [verify_ids[0..7], ver_toks[0..7]]
  bool logits_dirty_ = false;             // true after speculative round -> lazy 1-row lm_head in get_logits()
  int last_logits_slot_ = 0;              // row index [0..7] inside d_x_/d_x_h_ for lazy get_logits()
  Q4QsaVerifyMeta* d_qsa_metas_ = nullptr;  // [n_qsa_] device metadata for 1-kernel all-10 QSA snap/restore
  float* d_ver_gdn_qkvz8_ = nullptr;      // [30, 8, 8192] (7.50 MiB)
  float* d_ver_gdn_q8_ = nullptr;         // [30, 8, 2048] (1.88 MiB)
  float* d_ver_gdn_k8_ = nullptr;         // [30, 8, 2048] (1.88 MiB)
  float* d_ver_gdn_v8_ = nullptr;         // [30, 8, 4096] (3.75 MiB)
  float* d_ver_gdn_b8_ = nullptr;         // [30, 8, 32]   (30 KB)
  float* d_ver_gdn_g8_ = nullptr;         // [30, 8, 32]   (30 KB)
  int32_t* d_ver_rtag_snap_ = nullptr;    // [10, 8]
  uint16_t* d_ver_rk8_snap_ = nullptr;    // [10, 8, 2, 256] (80 KB)
  uint16_t* d_ver_rv8_snap_ = nullptr;    // [10, 8, 2, 256] (80 KB)
  float* d_ver_idx_k_snap_ = nullptr;     // [10, 8, 128]    (40 KB)
  int32_t* d_ver_idx_m_snap_ = nullptr;   // [10, 8, 2]      (640 B)

  // On-Demand Vision Tower + 3D MRoPE State (0 GiB VRAM in text-only mode!)
  std::unique_ptr<Qwen4VisionEngine> vision_;
  int rope_delta_ = 0;  // 0 for text-only; mrope_position_delta after multimodal prefill

  cudaGraphExec_t decode_graph_ = nullptr;
  bool graph_sparse_ = false;
  int graph_gcap_ = 0;
  int graph_rope_delta_ = 0;

  cudaGraphExec_t verify_graph_ = nullptr;
  bool vgraph_sparse_ = false;
  int vgraph_gcap_ = 0;
  int vgraph_rope_delta_ = 0;

  cudaGraphExec_t commit_graph_ = nullptr;  // single device-parameterized parallel (target || dflash_kv) DAG!
};

}  // namespace yskn_q4
