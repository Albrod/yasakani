// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
#pragma once

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace yskn::ink2 {

// Zero-calibration RotG4-128 4-bit KV cache descriptor for one global full-attention visit
// (head_dim = 128, 4 groups of 32: 64 B/head payload + 8 B/head u64 scale = 72 B/head,
// plus BF16 rotated near ring: sinks=16 + local=256 with hot_slots >= 256 + margin).
struct Ink2RotG4Visit {
  uint8_t* k_pay = nullptr;    // [max_ctx, Hkv, 64]
  uint8_t* v_pay = nullptr;    // [max_ctx, Hkv, 64]
  uint64_t* k_scl = nullptr;   // [max_ctx, Hkv] (15b positive BF16 s_vec | 1b mode | 4 x 6b r_g)
  uint64_t* v_scl = nullptr;   // [max_ctx, Hkv]
  uint16_t* k_near = nullptr;  // [sinks + hot_slots, Hkv, 128] rotated BF16
  uint16_t* v_near = nullptr;  // [sinks + hot_slots, Hkv, 128] rotated BF16
  int32_t* tags = nullptr;     // [hot_slots] logical pos + 1 (0 = invalid)
  int32_t sinks = 0;           // min(16, max_ctx)
  int32_t hot = 0;             // 256
  int32_t hot_slots = 0;       // ring capacity for recent BF16 rows
};

void launch_embed_norm(const int32_t* tokens, int tok_off, const __nv_bfloat16* embed,
                       const __nv_bfloat16* norm_w, float* out, int T, int H, float eps, cudaStream_t s,
                       const __nv_bfloat16* vis_feats = nullptr, const int32_t* vis_idx = nullptr,
                       int32_t img_tok_id = 200054);

void launch_rmsnorm(const float* x, const void* w, bool w_f32, float* out, int T, int H, float eps,
                    cudaStream_t s);

void launch_rmsnorm_x3(const float* x0, const float* x1, const float* x2,
                       const void* w0, const void* w1, const void* w2, bool w_f32,
                       float* out0, float* out1, float* out2, int T, int H, float eps, cudaStream_t s);

void launch_attn_res(const float* const* states, int M, uint32_t norm_mask, const void* queries, bool q_f32, int Q,
                     float* out, int T, int H, float eps, float scale, cudaStream_t s,
                     const void* post_norm_w = nullptr, bool post_w_f32 = false);

void launch_msg_gate(cublasHandle_t cublas, const float* h, const float* m, const __nv_bfloat16* down_w,
                     const __nv_bfloat16* forget_w, const __nv_bfloat16* gain_w,
                     float* nhm_f32, __nv_bfloat16* nhm_bf16, float* g_f32, __nv_bfloat16* g_bf16,
                     float* df_f32, float* dg_f32, float* out, int T, int H, int R, float eps, cudaStream_t s);

struct MsgGateItem {
  const float* h;
  const float* m;
  const __nv_bfloat16* down_w;
  const __nv_bfloat16* forget_w;
  const __nv_bfloat16* gain_w;
  float* out;
};
void launch_msg_gate_x3(const MsgGateItem* items, float* nhm3_f32, float* g3_f32,
                        int T, int H, int R, float eps, cudaStream_t s);

// Linear Y [M, N] = X [M, K] @ W [N, K]^T (__ldg MV up to M<=32, cuBLAS BF16 GEMM for M>32)
void launch_linear(cublasHandle_t cublas, const float* x, const void* w, bool w_f32, __nv_bfloat16* x_bf16_scratch,
                   float* y, int M, int N, int K, bool add, cudaStream_t s);

void launch_quantize_q8_32(const __nv_bfloat16* w, int8_t* q, __half* sc, int N, int K, cudaStream_t s);
void launch_linear_q8_32(const float* x, const int8_t* w_q, const __half* w_sc, float* y, int M, int N, int K,
                         cudaStream_t s);

struct MultiLinearSeg {
  float* dst = nullptr;
  int rows = 0;
};
void launch_linear_multi(cublasHandle_t cublas, const float* x, const __nv_bfloat16* w,
                         __nv_bfloat16* x_bf16_scratch, float* tmp_y,
                         const MultiLinearSeg* segs, int n_segs, int M, int K, cudaStream_t s);

void launch_sconv_static(const float* x, const void* w, bool w_f32, float* hist, float* out,
                         int T, int C, float scale, cudaStream_t s,
                         const float* res_add = nullptr, float* pf_scratch = nullptr,
                         bool save_snap = false, float* snap = nullptr, int snap_stride = 0);

void launch_moe_reduce8_sconv_static(const float* pair_out, const void* w, bool w_f32, float* hist, float* out,
                                     int T, int C, int K_top, float scale, const float* res_add,
                                     bool save_snap, float* snap, int snap_stride, cudaStream_t s);

void launch_sconv_static_kv(const float* xk, const void* wk, bool wk_f32, float* hk,
                            const float* xv, const void* wv, bool wv_f32, float* hv,
                            int T, int C, float scale, cudaStream_t s, float* pf_scratch = nullptr,
                            bool save_snap = false, float* snap_k = nullptr, float* snap_v = nullptr,
                            int snap_stride = 0);

void launch_sconv_dynamic(const float* x, const float* dyn, const void* static_w, bool sw_f32, float* hist,
                          float* out, int T, int C, int n_heads, cudaStream_t s, float* pf_scratch = nullptr,
                          bool save_snap = false, float* snap = nullptr, int snap_stride = 0);

void launch_qkvr_prep(float* q, const float* k, const float* v, float* r,
                      const void* q_scale, const void* r_scale, bool sc_f32,
                      void* kc, void* vc, int T, int Hq, int Hkv, int D, int d_rel,
                      int pos0, int kv_cap, bool is_swa, float qk_clip, float r_clip,
                      float v_eps, float log_floor, float log_alpha,
                      const int32_t* d_pos_ptr, bool kv_bf16, cudaStream_t s,
                      const Ink2RotG4Visit* rotg4 = nullptr);

void launch_rel_bias(cublasHandle_t cublas, const float* r, const void* rel_proj, bool proj_f32,
                     __nv_bfloat16* r_bf16_scratch, float* rb, int T, int Hq, int d_rel, int extent, cudaStream_t s);

void launch_attn_decode(const float* q, const void* kc, const void* vc, const float* rb,
                        const float* sinks, const float* gate, float* part_m, float* part_l, float* part_o,
                        float* out, int pos, int kv_cap, int Hq, int Hkv, int D, int rel_extent,
                        bool is_swa, int swa, const int32_t* d_pos_ptr, bool kv_bf16, cudaStream_t s,
                        const Ink2RotG4Visit* rotg4 = nullptr);

void launch_attn_verify(const float* q, const void* kc, const void* vc, const float* rb,
                        const float* sinks, const float* gate, float* part_m, float* part_l, float* part_o,
                        float* out, int T, int pos0, int kv_cap, int Hq, int Hkv, int D, int rel_extent,
                        bool is_swa, int swa, const int32_t* d_pos_ptr, bool kv_bf16, cudaStream_t s,
                        const Ink2RotG4Visit* rotg4 = nullptr);

void launch_attn_prefill(const float* q, const void* kc, const void* vc, const float* rb,
                         const float* sinks, const float* gate, float* out, int T, int pos0, int kv_cap,
                         int Hq, int Hkv, int D, int rel_extent, bool is_swa, int swa, bool kv_bf16, cudaStream_t s,
                         const Ink2RotG4Visit* rotg4 = nullptr);

void launch_moe_route(const float* logits, const void* bias, bool bias_f32, uint32_t* eid, float* ew,
                      int T, int E, int K, float route_scale, cudaStream_t s);

struct MoeGroupBufs {
  int32_t* pair_idx;
  int32_t* tile_exp;
  int32_t* tile_m0;
  int32_t* tile_cnt;
  int32_t* num_tiles;
};

void launch_moe_route_bucket_small(const float* logits, const void* bias, bool bias_f32, uint32_t* eid, float* ew,
                                   const MoeGroupBufs* gbuf, int T, int E, int K, float route_scale, cudaStream_t s);

void launch_moe_nvfp4(const float* x, const uint32_t* eid, const float* ew,
                      const uint8_t* w13, const uint8_t* w13_sc, const float* w13_outer,
                      const uint8_t* w2, const uint8_t* w2_sc, const float* w2_outer,
                      float* act_scratch, float* pair_out, float* out, int T, int H, int I, int K_top,
                      const MoeGroupBufs* gbuf, int n_experts, cudaStream_t s,
                      bool run_reduce8 = true, bool pre_bucketed = false);

void launch_moe_mxfp8(const float* x, const uint32_t* eid, const float* ew,
                      const uint8_t* w13, const uint8_t* w13_sc,
                      const uint8_t* w2, const uint8_t* w2_sc,
                      float* act_scratch, float* pair_out, float* out, int T, int H, int I, int K_top,
                      const MoeGroupBufs* gbuf, int n_experts, cudaStream_t s,
                      bool run_reduce8 = true, bool pre_bucketed = false);

void launch_add(const float* src, float* dst, int n, cudaStream_t s);
void launch_add3(const float* a, const float* b, float* dst, int n, cudaStream_t s);
void launch_softcap(float* x, int n, float cap, cudaStream_t s);
void launch_suppress_mask(float* logits, int V, const uint8_t* mask_bits, cudaStream_t s);
void launch_suppress_mask_rows(float* logits, int R, int V, const uint8_t* mask_bits, cudaStream_t s);
void launch_argmax_one(const float* logits, int V, int32_t* d_tok, float* blk_v, int32_t* blk_i, cudaStream_t s);
void launch_argmax_rows(const float* logits, int R, int V, int32_t* d_toks, float* blk_v, int32_t* blk_i, cudaStream_t s);

void launch_quantize_q8_32_bounds(const __nv_bfloat16* w, int8_t* q, __half* sc,
                                   float* row_err, float* row_norm, int N, int K, cudaStream_t s);

void launch_linear_q8_32_dp4a(const float* x, int8_t* xq_tmp, float* xsc_tmp,
                              const int8_t* w_q, const __half* w_sc, float* y,
                              int M, int N, int K, float softcap, const uint8_t* suppress, cudaStream_t s);

void launch_linear_unembed(cublasHandle_t cublas, const float* x, const void* w, bool w_f32,
                           __nv_bfloat16* x_bf16_scratch, float* y, int M, int N, int K,
                           float softcap, const uint8_t* suppress, cudaStream_t s);

void launch_cert_argmax_bf16(const float* x, const __nv_bfloat16* w_bf16,
                             const int8_t* w_q, const __half* w_sc,
                             const float* w_err, const float* w_norm,
                             const uint8_t* suppress, float* ub_scratch,
                             int8_t* xq_tmp, float* xsc_tmp,
                             float* x_norm_tmp, float* x_err_tmp,
                             int32_t* cert_max_lb, int32_t* cert_cnt, int32_t* cert_ovf,
                             int32_t* cert_cands, int32_t* d_toks,
                             int R, int V, int K, float softcap, cudaStream_t s);

// MTP drafter kernels
void launch_mtp_fuse_norm(const float* t0, const float* t1, const float* t2, const float* t3, int row_off,
                          float w0, float w1, float w2, float w3,
                          const void* norm_w, bool norm_f32, float* out, int T, int H, float eps, cudaStream_t s);

void launch_mtp_prep_block(const int32_t* d_anchor_tok, const __nv_bfloat16* embed,
                           const __nv_bfloat16* embed_norm, const __nv_bfloat16* mask_embed,
                           float* out, int B, int H, float eps, cudaStream_t s);

void launch_mtp_qk_rope_cache(float* q, float* k, const float* v, const __nv_bfloat16* q_norm,
                               const __nv_bfloat16* k_norm, void* kc, void* vc,
                               int T, int Hq, int Hkv, int D, int pos0, const int32_t* d_pos_ptr,
                               int kv_cap, bool is_swa, bool draft_mode, float eps, float theta,
                               bool kv_bf16, cudaStream_t s);

void launch_mtp_attn(const float* q, const void* kc, const void* vc, const float* k_blk, const float* v_blk,
                     float* out, int B, int P, const int32_t* d_pos_ptr, int kv_cap, int Hq, int Hkv, int D,
                     bool is_swa, int swa, bool kv_bf16, cudaStream_t s);

void launch_mtp_gate_up_swiglu(const float* x, const __nv_bfloat16* gate_up_w, float* out,
                               int M, int F, int H, cudaStream_t s);

void launch_mtp_res_add_bf16(const float* res, const float* upd, float* out, int n, cudaStream_t s);

void launch_mtp_rnn_prep(const float* state, const __nv_bfloat16* markov_w1, const int32_t* d_tok_id,
                         const float* hidden, const float* rec_feat, float* rnn_in,
                         int rank, int H, bool first_step, cudaStream_t s);

void launch_mtp_rnn_update(const float* gates, float* state, float* latent, int rank, bool first_step, cudaStream_t s);

void launch_linear_bf16_bias(const float* x, const __nv_bfloat16* w, const __nv_bfloat16* bias,
                             float* y, int N, int K, cudaStream_t s);

void launch_mtp_fold_add_bf16(const float* x, const __nv_bfloat16* fold_w, const float* fold_b,
                              float* y, int V, int R, float softcap, cudaStream_t s);

void launch_mtp_fold_add_q8(const float* x, const int8_t* fold_q, const __half* fold_s, const float* fold_b,
                            float* y, int V, int R, float softcap, cudaStream_t s);

void launch_f32_to_bf16_buf(const float* src, __nv_bfloat16* dst, int n, cudaStream_t s);

// Tree verification over M tree rows (see TreeSpec in engine_ink2.hpp): short convolutions that take their lag
// inputs from the ancestors and stage every row's input, QKVR prep and attention with depths and ancestor masks,
// and the key/value commit of the accepted path for all visits
void launch_sconv_static_tree(const float* x, const void* w, bool w_f32, const float* hist, float* out,
                              float* stage_raw, int stage_stride, int stage_ch_off, const int8_t* p1,
                              const int8_t* p2, const int8_t* p3, int M, int C, float scale, const float* res_add,
                              cudaStream_t s);

void launch_moe_reduce8_sconv_static_tree(const float* pair_out, const void* w, bool w_f32, const float* hist,
                                          float* out, float* stage_raw, int stage_stride, int stage_ch_off,
                                          const int8_t* p1, const int8_t* p2, const int8_t* p3,
                                          int M, int C, int K_top, float scale, const float* res_add, cudaStream_t s);

void launch_sconv_static_kv_tree(float* xk, const void* wk, bool wk_f32, const float* hk,
                                 float* xv, const void* wv, bool wv_f32, const float* hv,
                                 float* stage_raw, int stage_stride, const int8_t* p1, const int8_t* p2,
                                 const int8_t* p3, int M, int C, float scale, cudaStream_t s);

void launch_sconv_dynamic_tree(const float* x, const float* dyn, const void* static_w, bool sw_f32,
                               const float* hist, float* out, float* stage_raw, int stage_stride,
                               int stage_ch_off, const int8_t* p1, const int8_t* p2, const int8_t* p3, int M, int C,
                               int n_heads, cudaStream_t s);

void launch_qkvr_prep_tree(float* q, const float* k, const float* v, float* r,
                           const void* q_scale, const void* r_scale, bool sc_f32,
                           float* stage_k, float* stage_v, int M, int Hq, int Hkv, int D, int d_rel,
                           int pos0, const int32_t* d_pos_ptr, const uint8_t* d_depth,
                           float qk_clip, float r_clip, float v_eps, float log_floor, float log_alpha,
                           bool is_swa, cudaStream_t s);

void launch_attn_tree(const float* q, const void* kc, const void* vc, const float* stage_k, const float* stage_v,
                      const float* rb, const float* sinks, const float* gate, float* part_m, float* part_l,
                      float* part_o, float* out, int M, int pos0, const int32_t* d_pos_ptr, const uint8_t* d_depth,
                      const uint32_t* d_anc_mask, int kv_cap, int Hq, int Hkv, int D, int rel_extent, bool is_swa,
                      int swa, bool kv_bf16, cudaStream_t s, const Ink2RotG4Visit* rotg4 = nullptr);

void launch_commit_kv_all48(void* const* d_kc_ptrs, void* const* d_vc_ptrs, const int32_t* d_kv_cap,
                            const uint8_t* d_kv_is_swa, const Ink2RotG4Visit* d_rotg4_visits,
                            const float* d_stage_k, const float* d_stage_v,
                            const int32_t* d_path, int p0, int n_acc, int nv, int tree_cap, int Hkv, int D,
                            bool kv_bf16, cudaStream_t s);

// The drafter tree and the tree commit, declared here because the engine calls them (the comments of their source files
// state the contracts).  src/ink2_tree_draft.cu: the drafter tree's 8-bit vocabulary table and the drafter tree search.
// src/ink2_tree_commit.cu: the tree commit and the switch tree_commit_ready.
void launch_tree_build_vocab_table(const __nv_bfloat16* W, int8_t* codes, float* row_scale, int V, int H,
                                   cudaStream_t s);

void launch_tree_draft_vocab_scores(const int8_t* codes, const float* row_scale, const float* depth_vecs,
                                    int8_t* quant_vecs, float* quant_scales, const uint8_t* suppress,
                                    float* vocab_scores, int V, int H, cudaStream_t s);

void launch_tree_draft_candidates(const float* vocab_scores, int V, int n_pick, int32_t* surv_ids, float* surv_vals,
                                  int32_t* pick_ids, float* pick_vals, cudaStream_t s);

void launch_tree_draft_reset(const int32_t* d_root_tok, float* hyp_state, int32_t* hyp_tok, float* hyp_logp,
                             int32_t* hyp_slot, int32_t* node_tok, int8_t* node_parent, uint8_t* node_depth,
                             float* node_logp, int32_t* node_count, cudaStream_t s);

void launch_tree_draft_cell_input(const int32_t* hyp_tok, const float* hyp_state, const float* depth_vec,
                                  const float* ctx_feat, const __nv_bfloat16* tok_table, float* cell_in, int n_rows,
                                  int R, int H, cudaStream_t s);

void launch_tree_draft_cell_update(const float* cell_proj, const __nv_bfloat16* proj_bias, const float* hyp_state,
                                   float* upd_state, float* readout, int n_rows, int R, cudaStream_t s);

void launch_tree_draft_score_vectors(float* score_vec, const float* out_bias, const float* depth_vec, int n_rows,
                                     int H, cudaStream_t s);

void launch_tree_draft_rescore(const int8_t* codes, const float* row_scale, const float* score_vec,
                               const int32_t* pick_ids, const uint8_t* suppress, int n_pick, int n_rows,
                               float softcap, float* hyp_scores, cudaStream_t s);

void launch_tree_draft_expand(const float* hyp_scores, const int32_t* pick_ids, const float* upd_state, int n_pick,
                              int n_rows, int n_hyp, int depth, float* hyp_state, int32_t* hyp_tok, float* hyp_logp,
                              int32_t* hyp_slot, int32_t* node_tok, int8_t* node_parent, uint8_t* node_depth,
                              float* node_logp, int32_t* node_count, cudaStream_t s);

void launch_tree_commit_sconv(float* conv_hist, const float* stage, const int32_t* path, int n, int visit_count,
                              int rows_per_visit, int kv_width, int hidden, cudaStream_t s);

void launch_tree_compact_taps(float* tap_buf0, float* tap_buf1, float* tap_buf2, float* tap_buf3, float* work,
                              const int32_t* path, int n, int hidden, cudaStream_t s);

// True when this build has the tree commit (launch_tree_commit_sconv and launch_tree_compact_taps).  While it is false
// the engine builds no repeat tree and verifies no tree, so that nothing is committed through a missing commit.
bool tree_commit_ready();

// Opt-in DFlash2 external block-diffusion drafter kernels
struct Ink2SampleParams {
  uint64_t seed;
  int64_t step_pos;
  float temp;
  float _pad;
};

void launch_dflash_concat_taps(const float* t0, const float* t1, const float* t2, const float* t3,
                               int row_off, float* out_cat, int m, int H, cudaStream_t s);

void launch_dflash_prep_tokens(const int32_t* d_anchor_tok, int32_t* d_blk_toks,
                               int B, int32_t mask_token_id, cudaStream_t s);

void launch_dflash_dyn_conv(const float* in, const float* dyn, const __nv_bfloat16* base_kernel,
                            const float* residual, float* out, int B, int H, int group_size,
                            bool finish, cudaStream_t s);

void launch_dflash_attn(const float* q, const void* kc, const void* vc, const float* k_blk, const float* v_blk,
                        float* out, int B, int P, const int32_t* d_pos_ptr, int kv_cap, int Hq, int Hkv, int D,
                        int swa, bool kv_bf16, cudaStream_t s);

void launch_dflash_top16(const float* logits, int rows, int V, float* tmp_vals, int32_t* tmp_ids,
                         float* out_vals, int32_t* out_ids, cudaStream_t s);

void launch_dflash_select_chain_greedy(const int32_t* d_anchor_tok, const int32_t* cand_ids, const float* cand_unary,
                                       const float* sel_h, const __nv_bfloat16* pred_cb, const __nv_bfloat16* succ_cb,
                                       int32_t* d_out_toks, int Kd, int K_sel, int R,
                                       float softcap, bool after_correction, cudaStream_t s);

void launch_dflash_select_chain_sampled(const int32_t* d_anchor_tok, const int32_t* cand_ids, const float* cand_unary,
                                        const float* sel_h, const __nv_bfloat16* pred_cb, const __nv_bfloat16* succ_cb,
                                        const Ink2SampleParams* d_params, int32_t* d_out_toks, float* d_out_probs,
                                        int Kd, int K_sel, int R,
                                        float softcap, bool after_correction, cudaStream_t s);

void launch_verify_row_stats(const float* verify_logits, const int32_t* d_draft_toks, int R, int Kd, int V,
                             const Ink2SampleParams* d_params, float* d_row_max, double* d_row_sum,
                             double* d_row_draft_p, cudaStream_t s);

void launch_sample_residual_row(const float* row, int V, float temp, float row_max_in, double row_sum_in,
                                const int32_t* cand_ids, const float* cand_probs, int K_sel,
                                double u, int32_t* d_out_tok, cudaStream_t s);

void launch_dflash_verify_accept_sample(
    const float* verify_logits, const int32_t* d_draft_toks,
    const int32_t* df_cand_ids, const float* df_sparse_probs,
    int R, int Kd, int K_sel, int V, const Ink2SampleParams* d_params,
    float* d_row_max, double* d_row_sum, float* d_tile_max, double* d_tile_sum,
    float* d_blk_v, int32_t* d_blk_i, int32_t* d_blk_last, double* d_res_u,
    int32_t* d_accept_out, cudaStream_t s);

}  // namespace yskn::ink2
