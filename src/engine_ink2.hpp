// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
#pragma once

#include "ink2_kernels.cuh"
#include "ink2_prefix_cache.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace yskn {
namespace ink2 {
struct Ink2SampleParams;
}

class Ink2VisionEncoder;

struct Ink2Config {
  int hidden = 2304;
  int num_layers = 24;
  int vocab_padded = 201024;
  int vocab = 200058;
  int hq = 24;
  int hkv = 8;
  int head_dim = 128;
  int d_rel = 16;
  int rel_extent = 1024;
  int swa = 1024;
  int block_sz = 6;
  int core_start = 6;
  int core_end = 18;
  int num_passes = 3;
  int n_experts = 128;
  int top_k = 8;
  int moe_I = 1152;
  int gate_rank = 64;
  float rms_eps = 1e-6f;
  float qk_clip = 22.627416997969522f;
  float rel_clip = 8.0f;
  float log_floor = 8192.0f;
  float log_alpha = 0.1f;
  float route_scale = 8.0f;
  float logit_softcap = 30.0f;
  std::vector<bool> is_local;
  std::vector<int> schedule;  // length 48
  int image_token_id = 200054;
};

struct Ink2Tensor {
  void* d_ptr = nullptr;
  int rows = 0;
  int cols = 0;
  bool f32 = false;
  size_t bytes = 0;
};

struct Ink2Ctrl {
  Ink2Tensor down;
  Ink2Tensor forget;
  Ink2Tensor gain;
};

struct Ink2Layer {
  bool is_swa = true;
  bool has_ctrl = false;
  bool is_mxfp8 = false;
  bool fused_qkvrsg = false;
  bool fused_qrsg = false;
  bool fused_kvp = false;
  const __nv_bfloat16* w_qkvrsg = nullptr;
  const __nv_bfloat16* w_kkp = nullptr;
  const __nv_bfloat16* w_vvp = nullptr;
  Ink2Tensor wq_du, wk_dv, wv_dv, wr_du, attn_sink_proj, gate_attn, wo_ud;
  Ink2Tensor q_scale, rel_scale, rel_proj;
  Ink2Tensor attn_norm;
  Ink2Tensor q_norm, k_norm, v_norm;
  Ink2Tensor k_sconv, v_sconv;
  Ink2Tensor k_static, k_proj, v_static, v_proj;
  Ink2Tensor attn_sconv, mlp_sconv, mlp_norm;
  Ink2Ctrl ctrl_attn, ctrl_k, ctrl_v, ctrl_mlp;
  Ink2Tensor router_w, router_bias;
  uint8_t* w13 = nullptr;
  uint8_t* w13_sc = nullptr;
  uint8_t* w2 = nullptr;
  uint8_t* w2_sc = nullptr;
  float* w13_outer = nullptr;
  float* w2_outer = nullptr;
};

struct Ink2MtpConfig {
  int hidden = 2304;
  int num_layers = 3;
  int hq = 24;
  int hkv = 8;
  int head_dim = 128;
  int ffn = 9216;
  int swa = 1024;
  int block = 8;
  int markov_rank = 256;
  float rope_theta = 1e6f;
  float rms_eps = 1e-6f;
  bool is_local[3] = {true, false, true};
  int taps[4] = {5, 23, 41, 48};
};

struct Ink2MtpLayer {
  bool is_local = true;
  Ink2Tensor dflare_norm, in_norm, q_norm, k_norm, k_norm_ctx;
  Ink2Tensor k_proj_ctx, v_proj_ctx, o_proj, ff_norm, down_proj;
  const __nv_bfloat16* w_kv_ctx = nullptr;
  const __nv_bfloat16* w_qkv = nullptr;
  const __nv_bfloat16* w_gu = nullptr;
  int qkv_rows = 0;
};

struct Ink2DFlashConfig {
  int hidden = 2304;
  int num_layers = 5;
  int hq = 32;
  int hkv = 8;
  int head_dim = 128;
  int ffn = 6912;
  int swa = 2048;
  int block = 8;
  int conv_group_size = 16;
  int conv_kernel_size = 2;
  int selector_rank = 256;
  int selector_top_k = 16;
  int32_t mask_token_id = 200056;
  float rope_theta = 10000.0f;
  float rms_eps = 1e-6f;
  float logit_softcap = 30.0f;
  bool after_correction = true;
  int vocab_padded = 201024;
  int taps[4] = {5, 23, 41, 48};
};

struct Ink2DFlashLayer {
  Ink2Tensor in_norm, attn_conv_base, attn_conv_proj;
  Ink2Tensor q_norm, k_norm, o_proj;
  Ink2Tensor post_norm, mlp_conv_base, mlp_conv_proj;
  Ink2Tensor down_proj;
  const __nv_bfloat16* w_qkv = nullptr;
  const __nv_bfloat16* w_kv_ctx = nullptr;
  const __nv_bfloat16* w_gu = nullptr;
};

struct Ink2GenStats {
  int64_t produced = 0;
  int eos = 0;
  int cached = 0;
  int passes = 0;
  int64_t drafted = 0;
  int64_t accepted = 0;
  double prefill_ms = 0.0;
  double gen_ms = 0.0;
  int snap_mode = 0;  // 0 fresh prefill, 1 live continuation, 2 restored snapshot
  int snap_slots = 0;
  int snap_saved = 0;
  double snap_ms = 0.0;
};

// CPU speculative acceptance helper (greedy exact & unbiased sampled rejection with independent residual salt).
// logits rows are post-softcap & post-suppress. Returns accepted draft count a in [0..K], and writes tokens[a]..
int ink2_accept_tokens(int32_t* out_accepted_and_next, const int32_t* draft_tokens, int K, int V,
                       const float* verify_logits, const float* draft_logits, const int32_t* verify_argmax,
                       float temp, int top_k, float top_p, float min_p, uint64_t seed, int64_t step);

int ink2_accept_tokens_sparse(int32_t* out_accepted_and_next, const int32_t* draft_tokens, int K, int V,
                              const float* verify_logits, const int32_t* draft_cand_ids,
                              const float* draft_cand_probs, int K_sel, const int32_t* verify_argmax,
                              float temp, int top_k, float top_p, float min_p, uint64_t seed, int64_t step);

class EngineInk2 {
 public:
  static constexpr int kPrefillChunk = 1024;
  static constexpr int kDflashCtxChunk = 256;
  static constexpr int kMtpBlock = 8;
  static constexpr int kMaxTree = 12;
  static constexpr int kNumTreeBuckets = 8;  // {2, 3, 4, 5, 6, 8, 10, 12}
  // Drafter tree: candidates picked per depth, survivors per depth of the first selection stage, hypotheses kept per
  // depth (the beam width), node-table capacity
  static constexpr int kTreePick = 512;
  static constexpr int kTreeSurvivors = 2048;
  static constexpr int kTreeHyps = 4;
  static constexpr int kTreeNodeCap = 64;

  EngineInk2(const std::string& path, int max_ctx, int device, int flags = 0);
  ~EngineInk2();

  EngineInk2(const EngineInk2&) = delete;
  EngineInk2& operator=(const EngineInk2&) = delete;

  static bool is_inkling2_dir(const std::string& path);
  static std::string resolve_dir(const std::string& path);

  int vocab() const { return cfg_.vocab; }
  int max_ctx() const { return max_ctx_; }
  int position() const { return pos_; }
  int snap_count() const { return prefix_cache_.valid_count(); }
  int latest_snap_pos() const { return prefix_cache_.latest_pos(); }
  const std::vector<int32_t>& live_tokens() const { return live_tokens_; }

  void reset();
  int32_t prefill(const int32_t* ids, int n);
  void decode(int32_t* out, int steps);
  void logits(float* out);
  void set_opt(int key, int value);
  void set_suppress(const int32_t* token_ids, int n_tokens);
  void set_visual(const uint16_t* features, const int32_t* slots, int n_image, int n_prompt);
  void encode_rgb(const uint8_t* const* frames, const int32_t* widths, const int32_t* heights, int n_frames,
                  uint16_t* out_bf16, int32_t* out_grids, int32_t* out_n_tokens);
  void generate(const int32_t* prompt, int n_prompt, int n_gen, int eos1, int eos2,
                const std::atomic<int>* cancel, int32_t* out_ids, Ink2GenStats& st);

 private:
  struct TreeSpec {
    int M = 0;
    int max_depth = 0;
    int32_t tok[kMaxTree] = {};
    int8_t p1[kMaxTree] = {};
    int8_t p2[kMaxTree] = {};
    int8_t p3[kMaxTree] = {};
    uint8_t depth[kMaxTree] = {};
    uint32_t anc_mask[kMaxTree] = {};
  };

  size_t kv_elem_bytes() const { return kv_bf16_ ? sizeof(__nv_bfloat16) : sizeof(float); }
  void reset_kv();
  void prepare_swa_write(int write_end);
  void capture_snapshot(int pos, Ink2SnapKind kind, Ink2GenStats& st);
  bool visual_prefix_matches(int prefix_len) const;
  void forward_tokens(const int32_t* ids, int T, int pos0, bool need_logits,
                      bool capture_taps = false, bool save_snaps = false, bool need_all_logits = false,
                      const int32_t* d_pos_ptr = nullptr);
  void forward_tree_verify(int M, int pos0, const int32_t* d_pos_ptr);
  // The drafter tree: the proposal (src/engine_ink2_tree_draft.cpp) runs the drafter block and the beam search of the
  // drafter tree on the GPU, and the host selection (src/engine_ink2_tree_select.cpp) chooses the tree to verify from
  // the search's node table.  tree_desc.M = 0 means "no tree".
  void propose_draft_tree(int32_t root_tok, int pos0, int node_budget, int depth_limit, TreeSpec& tree_desc);
  static void select_verify_tree(const int32_t* tbl_tok, const int8_t* tbl_parent, const uint8_t* tbl_depth,
                                 const float* tbl_logp, int32_t tbl_count, int node_budget, int depth_limit,
                                 float expert_weight, TreeSpec& tree_desc);
  bool any_draft_enabled() const { return mtp_enabled_ || dflash_enabled_; }
  void commit_mtp_context(int pos0, int m, const int32_t* d_pos_ptr, bool restore_conv);
  void mtp_draft_step(int pos0, int Kd, const int32_t* d_pos_ptr, bool greedy, int64_t step_pos);
  void mtp_verify_step(int pos0, int R, const int32_t* d_pos_ptr, bool greedy);
  void commit_dflash_context(int pos0, int m, const int32_t* d_pos_ptr, bool restore_conv);
  void dflash_draft_step(int pos0, int Kd, const int32_t* d_pos_ptr, bool greedy, int64_t step_pos);
  void destroy_graphs();
  int32_t sample_logits_row(const float* h_row, int64_t step_pos) const;
  int32_t sample_logits(int64_t step_pos);
  void* alloc_gpu(size_t bytes);
  void free_all() noexcept;  // what the destructor frees (also when the constructor fails)

  std::string dir_;
  Ink2Config cfg_;
  int sm_count_ = 48;
  int max_ctx_ = 32768;
  int ring_rows_ = 0;
  int max_swa_ = 1024;
  int prefill_chunk_ = kPrefillChunk;
  int pos_ = 0;
  int max_written_pos_ = 0;
  int32_t last_tok_ = -1;
  bool logits_valid_ = false;
  std::vector<int32_t> live_tokens_;
  Ink2PrefixCache prefix_cache_;

  // Sampling options (matching Engine35 option keys)
  float temp_ = 0.0f;
  float top_p_ = 0.95f;
  int top_k_ = 20;
  float min_p_ = 0.0f;
  uint64_t seed_ = 0;
  int sampler_mode_ = 3;

  cudaStream_t stream_ = nullptr;
  cublasHandle_t cublas_ = nullptr;
  std::vector<void*> gpu_allocs_;

  // Model weights
  Ink2Tensor embed_, embed_norm_, final_norm_, unembed_;
  bool use_q8_head_ = false;
  std::string head_mode_ = "auto";
  int8_t* d_unembed_q8_ = nullptr;
  __half* d_unembed_q8_sc_ = nullptr;
  // The linear drafter's Q8_0 vocabulary table.  Null with the tree on (unless YSKN_INK2_MTP=1): the linear drafter step,
  // which then runs only when a tree step has no tree, takes its draft logits from the BF16 head (see the constructor)
  int8_t* d_draft_u_q8_ = nullptr;
  __half* d_draft_u_sc_ = nullptr;
  std::vector<Ink2Tensor> attn_queries_, mlp_queries_;
  Ink2Tensor output_query_;
  float* d_msg_queries_ = nullptr;
  std::vector<Ink2Layer> layers_;

  // KV caches: SWA visits use fixed BF16/FP32 ring (YSKN_INK2_KV=fp32 opt-in);
  // global full-attention visits use RotG4-128 + Sink16 + Local256 BF16 ring.
  bool kv_bf16_ = true;
  bool tree_commit_ready_ = false;  // ink2::tree_commit_ready(): no tree is verified while the tree commit is missing
  bool use_suffix_draft_ = false;   // repeat trees: on by default once the tree commit is ready
  std::vector<void*> d_kc_, d_vc_;
  std::vector<ink2::Ink2RotG4Visit> rotg4_visits_;
  std::vector<Ink2GlobalNearRef> glob_near_refs_;
  ink2::Ink2RotG4Visit* d_rotg4_visits_ = nullptr;
  int rotg4_sinks_ = 16;
  int rotg4_hot_ = 256;
  int rotg4_hot_slots_ = 0;
  float* d_conv_base_ = nullptr;
  std::vector<float*> d_conv_;
  float* d_verify_conv_ = nullptr;

  // Reusable activations
  int32_t* d_tokens_ = nullptr;
  int32_t* d_tok_out_ = nullptr;
  float* d_blk_v_ = nullptr;
  int32_t* d_blk_i_ = nullptr;
  __nv_bfloat16* d_x_bf16_ = nullptr;

  float *d_x_ = nullptr, *d_x_pre_ = nullptr, *d_inp_sa_ = nullptr, *d_ffn_inp_ = nullptr, *d_h_norm_ = nullptr;
  float* d_blocks_[6] = {};
  float* d_pre_blocks_[4] = {};
  float* d_tap_[3] = {};
  float *d_ar_out_ = nullptr, *d_msg_out_ = nullptr;
  float *d_mg_nhm_ = nullptr, *d_mg_g_ = nullptr, *d_mg_df_ = nullptr, *d_mg_dg_ = nullptr;
  __nv_bfloat16 *d_mg_nhm_bf16_ = nullptr, *d_mg_g_bf16_ = nullptr;
  float* d_qkvrsg_tmp_ = nullptr;
  int32_t* d_step_pos_ = nullptr;
  int32_t* d_commit_pos_ = nullptr;
  float *d_n0_ = nullptr, *d_n1_ = nullptr, *d_n2_ = nullptr;
  float *d_q_ = nullptr, *d_k_ = nullptr, *d_v_ = nullptr, *d_r_ = nullptr;
  float *d_sinks_ = nullptr, *d_gate_attn_ = nullptr, *d_att_out_ = nullptr, *d_a_out_ = nullptr;
  float *d_dyn_ = nullptr, *d_sconv_tmp_ = nullptr, *d_rb_ = nullptr;
  float *d_part_m_ = nullptr, *d_part_l_ = nullptr, *d_part_o_ = nullptr;
  float *d_h_mlp_ = nullptr, *d_x_mlp_ = nullptr, *d_rlog_ = nullptr, *d_ew_ = nullptr;
  uint32_t* d_eid_ = nullptr;
  float *d_moe_act_ = nullptr, *d_moe_pair_out_ = nullptr, *d_moe_out_ = nullptr;
  float *d_logits_ = nullptr, *d_verify_logits_ = nullptr;
  int32_t *d_moe_pair_idx_ = nullptr, *d_moe_tile_exp_ = nullptr, *d_moe_tile_m0_ = nullptr;
  int32_t *d_moe_tile_cnt_ = nullptr, *d_moe_num_tiles_ = nullptr;

  // Token suppression bitmask (byte-per-token on GPU, 200058 bytes) & pinned host staging for sampling/argmax
  uint8_t* d_suppress_ = nullptr;
  std::vector<uint8_t> h_suppress_;
  bool suppress_active_ = false;
  float* h_logits_ = nullptr;
  float* h_verify_logits_ = nullptr;
  int32_t* h_tok_ = nullptr;
  int32_t* d_verify_samples_ = nullptr;
  int32_t* h_pair_toks_ = nullptr;
  int32_t* h_tree_next_ = nullptr;
  ink2::Ink2SampleParams* d_sample_params_ = nullptr;
  float* d_row_max_ = nullptr;
  double* d_row_sum_ = nullptr;
  double* d_row_draft_p_ = nullptr;
  float* h_row_max_ = nullptr;
  double* h_row_sum_ = nullptr;
  double* h_row_draft_p_ = nullptr;
  float* d_res_tile_max_ = nullptr;
  double* d_res_tile_sum_ = nullptr;
  float* d_res_blk_v_ = nullptr;
  int32_t* d_res_blk_i_ = nullptr;
  int32_t* d_res_blk_last_ = nullptr;
  double* d_res_u_ = nullptr;
  int32_t* d_accept_out_ = nullptr;
  int32_t* h_accept_out_ = nullptr;
  // The tree step's accepted path on its way to d_acc_path_.  Nothing waits for that upload, so its source must not be
  // written again before the stream has run it: only the tree step writes this buffer, after its stream sync.
  int32_t* h_acc_path_ = nullptr;

  // MTP drafter & its tree (the tree step is on unless YSKN_INK2_TREE=0, and it verifies no tree before the tree commit
  // is ready)
  bool mtp_enabled_ = false;
  bool mtp_sampled_ = false;  // draft also when sampling (YSKN_INK2_MTP=1); by default only greedy decoding drafts
  bool mtp_q8_ = true;
  bool use_tree_ = false;
  float moe_ratio_ = 12.0f;
  int tree_max_ = kMaxTree;
  Ink2MtpConfig mtp_cfg_;
  float mtp_fuse_[4][4] = {};
  Ink2Tensor mtp_mask_embed_, mtp_norm_, mtp_rec_norm_;
  Ink2Tensor mtp_markov_w1_, mtp_rnn_proj_w_, mtp_rnn_proj_b_, mtp_hidden_out_w_;
  float* d_mtp_ho_b_ = nullptr;
  const __nv_bfloat16* d_mtp_fold_w_ = nullptr;
  int8_t* d_mtp_fold_q_ = nullptr;
  __half* d_mtp_fold_s_ = nullptr;
  float* d_mtp_fold_b_ = nullptr;
  std::vector<Ink2MtpLayer> mtp_layers_;
  void *d_mtp_kc_[3] = {}, *d_mtp_vc_[3] = {};
  float *d_mtp_rec_feat_ = nullptr, *d_mtp_ctx_h_ = nullptr, *d_mtp_ctx_k_ = nullptr, *d_mtp_ctx_v_ = nullptr;
  float *d_mtp_blk_x_ = nullptr, *d_mtp_blk_res_ = nullptr, *d_mtp_blk_norm_ = nullptr;
  float *d_mtp_blk_q_ = nullptr, *d_mtp_blk_k_ = nullptr, *d_mtp_blk_v_ = nullptr, *d_mtp_blk_att_ = nullptr;
  float *d_mtp_blk_gate_ = nullptr, *d_mtp_blk_out_ = nullptr, *d_mtp_qkv_tmp_ = nullptr;
  float *d_mtp_state_ = nullptr, *d_mtp_latent_ = nullptr, *d_mtp_rnn_in_ = nullptr, *d_mtp_rnn_gates_ = nullptr;
  float *d_mtp_logits_ = nullptr;
  float* h_mtp_draft_logits_ = nullptr;

  // Tree verification: staging of every tree row's short-convolution inputs and keys/values per visit, the tree
  // descriptor on the device, the accepted path, the taps work area and the per-visit cache tables of the commit
  float *d_stage_k_ = nullptr, *d_stage_v_ = nullptr, *d_stage_sconv_ = nullptr;
  float* d_tap_scratch_ = nullptr;
  int8_t *d_tree_p1_ = nullptr, *d_tree_p2_ = nullptr, *d_tree_p3_ = nullptr;
  uint8_t* d_tree_depth_ = nullptr;
  uint32_t* d_tree_anc_mask_ = nullptr;
  int32_t* d_acc_path_ = nullptr;
  void **d_kc_ptrs_ = nullptr, **d_vc_ptrs_ = nullptr;
  int32_t* d_kv_cap_ = nullptr;
  uint8_t* d_kv_is_swa_ = nullptr;

  // Drafter-tree buffers: the 8-bit vocabulary table, the work buffers of the beam search (7 = the drafted depths, the
  // drafter block without its root position) and its node table.  Allocated at load time when the tree is on; the tree
  // code only uses them.
  struct TreeDraftBufs {
    int8_t* vocab_codes = nullptr;   // 8-bit vocabulary table: vocab x hidden codes
    float* vocab_scale = nullptr;    // its row scales: vocab
    int8_t* quant_vecs = nullptr;    // first-pass scores: the depth vectors in 8 bits, 7 x hidden bytes
    float* quant_scales = nullptr;   // first-pass scores: their scales, 7 floats
    int32_t* surv_ids = nullptr;     // candidate selection, first-stage survivors: 7 x kTreeSurvivors
    float* surv_vals = nullptr;      // candidate selection, their scores: 7 x kTreeSurvivors
    int32_t* pick_ids = nullptr;     // candidate selection output: 7 x kTreePick candidate token ids
    float* hyp_state = nullptr;      // each hypothesis' recurrent state: kTreeHyps x rank
    float* upd_state = nullptr;      // updated states (output of the cell update): kTreeHyps x rank
    int32_t* hyp_tok = nullptr;      // each hypothesis' previous token: kTreeHyps
    float* hyp_logp = nullptr;       // each hypothesis' path log-probability: kTreeHyps
    int32_t* hyp_slot = nullptr;     // each hypothesis' node-table slot: kTreeHyps
    float* cell_in = nullptr;        // recurrent cell inputs: kTreeHyps x (2 rank + 2 hidden)
    float* cell_proj = nullptr;      // projected cell inputs: kTreeHyps x 3 rank
    float* readout = nullptr;        // readouts: kTreeHyps x rank
    float* score_vec = nullptr;      // scoring vectors: kTreeHyps x hidden
    float* hyp_scores = nullptr;     // candidate scores per hypothesis: kTreeHyps x kTreePick
    int32_t* node_tok = nullptr;     // node table on the device: kTreeNodeCap entries each, and the count
    int8_t* node_parent = nullptr;
    uint8_t* node_depth = nullptr;
    float* node_logp = nullptr;
    int32_t* node_count = nullptr;
    int32_t* host_node_tok = nullptr;   // pinned host copies of the node table
    int8_t* host_node_parent = nullptr;
    uint8_t* host_node_depth = nullptr;
    float* host_node_logp = nullptr;
    int32_t* host_node_count = nullptr;
  };
  TreeDraftBufs tdb_;

  // CUDA Graphs:
  // - T=1 plain decode ([sup])
  // - linear MTP draft+verify ([K-1][sup])
  // - pipelined MTP context commit ([restore_conv][m-1])
  // - drafter tree proposal ([sup], src/engine_ink2_tree_draft.cpp) & tree verify ([bucket][sup])
  bool use_graph_ = true;
  cudaGraph_t decode_graph_[2] = {};
  cudaGraphExec_t decode_graph_exec_[2] = {};
  cudaGraph_t dv_graph_[7][2] = {};
  cudaGraphExec_t dv_graph_exec_[7][2] = {};
  cudaGraph_t commit_graph_[2][8] = {};
  cudaGraphExec_t commit_graph_exec_[2][8] = {};
  cudaGraph_t tree_draft_graph_[2] = {};
  cudaGraphExec_t tree_draft_graph_exec_[2] = {};
  cudaGraph_t tree_verify_graph_[kNumTreeBuckets][2] = {};
  cudaGraphExec_t tree_verify_graph_exec_[kNumTreeBuckets][2] = {};

  // DFlash2 external block-diffusion drafter & graphs
  bool dflash_enabled_ = false;
  bool dflash_q8_head_ = false;
  bool cert_argmax_enabled_ = false;
  int dflash_k_ = 7;
  float *d_draft_u_err_ = nullptr, *d_draft_u_norm_ = nullptr;
  int8_t* d_cert_hq_ = nullptr;
  float *d_cert_hsc_ = nullptr, *d_cert_hnorm_ = nullptr, *d_cert_herr_ = nullptr;
  int32_t *d_cert_max_lb_ = nullptr, *d_cert_cnt_ = nullptr, *d_cert_ovf_ = nullptr, *d_cert_cands_ = nullptr;
  std::string dflash_dir_;
  Ink2DFlashConfig df_cfg_;
  Ink2Tensor df_fc_, df_hidden_norm_, df_norm_;
  Ink2Tensor df_sel_hidden_proj_, df_pred_cb_, df_succ_cb_;
  std::vector<Ink2DFlashLayer> df_layers_;
  std::vector<void*> df_kc_, df_vc_;
  float *df_cat_ = nullptr, *df_ctx_proj_ = nullptr, *df_ctx_h_ = nullptr;
  float *df_ctx_k_ = nullptr, *df_ctx_v_ = nullptr;
  int32_t* df_blk_toks_ = nullptr;
  float *df_blk_x_ = nullptr, *df_blk_res_ = nullptr, *df_blk_norm_ = nullptr;
  float *df_blk_dyn_ = nullptr, *df_blk_conv_ = nullptr;
  float *df_blk_q_ = nullptr, *df_blk_k_ = nullptr, *df_blk_v_ = nullptr, *df_blk_att_ = nullptr;
  float *df_blk_gate_ = nullptr, *df_blk_out_ = nullptr, *df_qkv_tmp_ = nullptr;
  float *df_logits_ = nullptr, *df_sel_h_ = nullptr;
  float *df_top_tmp_vals_ = nullptr, *df_cand_unary_ = nullptr, *df_sparse_probs_ = nullptr;
  int32_t *df_top_tmp_ids_ = nullptr, *df_cand_ids_ = nullptr;
  int32_t* h_df_cand_ids_ = nullptr;
  float* h_df_sparse_probs_ = nullptr;
  cudaGraph_t df_dv_graph_[7][2] = {};
  cudaGraphExec_t df_dv_graph_exec_[7][2] = {};
  cudaGraph_t df_dv_sampled_graph_[7][2] = {};
  cudaGraphExec_t df_dv_sampled_graph_exec_[7][2] = {};
  cudaGraph_t df_dv_filtered_graph_[7][2] = {};
  cudaGraphExec_t df_dv_filtered_graph_exec_[7][2] = {};
  cudaGraph_t df_commit_graph_[2][8] = {};
  cudaGraphExec_t df_commit_graph_exec_[2][8] = {};

  // Native vision encoder & vis_sig injection state
  std::unique_ptr<Ink2VisionEncoder> vision_;
  std::string vision_off_;  // why the folder's vision_config was refused (empty: no vision_config, or accepted)
  bool vis_active_ = false;
  int vis_n_image_ = 0;
  int vis_n_prompt_ = 0;
  int vis_cap_ = 0;
  __nv_bfloat16* d_vis_feats_ = nullptr;
  int vis_map_cap_ = 0;
  int32_t* d_vis_map_ = nullptr;
  std::vector<int32_t> vis_map_;
  std::vector<uint64_t> active_vis_hash_;
  std::vector<uint64_t> live_vis_hash_;
};

}  // namespace yskn
