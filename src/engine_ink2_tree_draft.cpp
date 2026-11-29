// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
// The drafter tree proposal of the Inkling-2 engine (EngineInk2::propose_draft_tree): the drafter's eight-position
// block in draft mode, the beam search of the drafter tree on the GPU (the launchers of src/ink2_tree_draft.cu), the
// read-back of the search's node table and the host selection of the tree to verify (select_verify_tree in
// src/engine_ink2_tree_select.cpp).
#include "engine_ink2.hpp"

#include "ink2_kernels.cuh"

#include <stdexcept>
#include <string>

namespace yskn {
namespace {

void tree_cuda_check(cudaError_t err, const char* what) {
  if (err != cudaSuccess) throw std::runtime_error(std::string("drafter tree: ") + what + ": " + cudaGetErrorString(err));
}

// Argument ranges of three search launchers: launch_tree_draft_candidates picks 1 to 2048 candidates per depth (the
// survivors of its first stage, two in each of 1024 index groups), launch_tree_draft_rescore scores the candidates
// for 1 to 4 beams and launch_tree_draft_expand expands 1 to 8 beams.  Outside its range a launcher enqueues nothing,
// and the next step of the search would read stale data.  The search below passes the compile-time constants
// kTreePick (candidates per depth) and kTreeHyps (beams), so a change of either past a limit stops the build here.
constexpr int kCandidateLimit = 2048;
constexpr int kRescoreBeamLimit = 4;
constexpr int kExpandBeamLimit = 8;
static_assert(EngineInk2::kTreePick >= 1 && EngineInk2::kTreePick <= kCandidateLimit,
              "launch_tree_draft_candidates picks 1 to 2048 candidates per depth");
static_assert(EngineInk2::kTreeHyps >= 1 && EngineInk2::kTreeHyps <= kRescoreBeamLimit,
              "launch_tree_draft_rescore scores the candidates for 1 to 4 beams");
static_assert(EngineInk2::kTreeHyps <= kExpandBeamLimit, "launch_tree_draft_expand expands 1 to 8 beams");

}  // namespace

// Drafter tree proposal for the root token root_tok (the last emitted token, which the model has not read yet) at
// position pos0, with at most node_budget nodes and depths up to depth_limit.  Fills all of tree_desc; M = 0 means "no
// tree", and the caller then takes a linear drafter step.  It may overwrite d_tokens_, d_step_pos_, the drafter's block
// buffers, d_mtp_logits_ and the tdb_ work buffers (the caller rewrites the token buffer and the step position before
// the verification), but it changes no committed state: the short-convolution histories, the key/value caches and the
// drafter's context caches and context feature stay as they are.
void EngineInk2::propose_draft_tree(int32_t root_tok, int pos0, int node_budget, int depth_limit, TreeSpec& tree_desc) {
  tree_desc = TreeSpec{};
  if (!use_tree_ || !mtp_enabled_ || mtp_cfg_.block != kMtpBlock || tdb_.vocab_codes == nullptr ||
      tdb_.node_tok == nullptr || tdb_.host_node_tok == nullptr) {
    return;
  }
  const int B = mtp_cfg_.block;  // the drafter block: the root and seven placeholder positions
  const int H = mtp_cfg_.hidden;
  const int R = mtp_cfg_.markov_rank;
  const int V = cfg_.vocab;
  const int QD = mtp_cfg_.hq * mtp_cfg_.head_dim;
  const int KVD = mtp_cfg_.hkv * mtp_cfg_.head_dim;
  const int sup = suppress_active_ ? 1 : 0;
  const uint8_t* mask = suppress_active_ ? d_suppress_ : nullptr;

  // The drafter block in draft mode up to its final normalization into d_mtp_blk_norm_, exactly as mtp_draft_step runs
  // it, then the search on rows 1 to 7 of that output (row t is the hidden vector of the token t positions after the
  // root).  It writes only the block buffers, d_mtp_logits_ and the tdb_ work buffers; it reads the drafter's context
  // caches and context feature and does not write them.
  auto enqueue_draft = [&](int p0, const int32_t* d_pos) {
    ink2::launch_mtp_prep_block(d_tokens_, static_cast<const __nv_bfloat16*>(embed_.d_ptr),
                                static_cast<const __nv_bfloat16*>(embed_norm_.d_ptr),
                                static_cast<const __nv_bfloat16*>(mtp_mask_embed_.d_ptr), d_mtp_blk_x_, B, H,
                                mtp_cfg_.rms_eps, stream_);
    for (int i = 0; i < mtp_cfg_.num_layers; ++i) {
      const Ink2MtpLayer& L = mtp_layers_[size_t(i)];
      ink2::launch_rmsnorm(d_mtp_blk_x_, L.in_norm.d_ptr, L.in_norm.f32, d_mtp_blk_norm_, B, H, mtp_cfg_.rms_eps,
                           stream_);
      const ink2::MultiLinearSeg qkv_segs[3] = {{d_mtp_blk_q_, QD}, {d_mtp_blk_k_, KVD}, {d_mtp_blk_v_, KVD}};
      ink2::launch_linear_multi(cublas_, d_mtp_blk_norm_, L.w_qkv, d_x_bf16_, d_mtp_qkv_tmp_, qkv_segs, 3, B, H,
                                stream_);
      const int kv_cap = L.is_local ? ring_rows_ : max_ctx_;
      ink2::launch_mtp_qk_rope_cache(d_mtp_blk_q_, d_mtp_blk_k_, d_mtp_blk_v_,
                                     static_cast<const __nv_bfloat16*>(L.q_norm.d_ptr),
                                     static_cast<const __nv_bfloat16*>(L.k_norm.d_ptr), d_mtp_kc_[i], d_mtp_vc_[i], B,
                                     mtp_cfg_.hq, mtp_cfg_.hkv, mtp_cfg_.head_dim, p0, d_pos, kv_cap, L.is_local,
                                     true, mtp_cfg_.rms_eps, mtp_cfg_.rope_theta, kv_bf16_, stream_);
      ink2::launch_mtp_attn(d_mtp_blk_q_, d_mtp_kc_[i], d_mtp_vc_[i], d_mtp_blk_k_, d_mtp_blk_v_, d_mtp_blk_att_, B,
                            p0, d_pos, kv_cap, mtp_cfg_.hq, mtp_cfg_.hkv, mtp_cfg_.head_dim, L.is_local, mtp_cfg_.swa,
                            kv_bf16_, stream_);
      ink2::launch_linear(cublas_, d_mtp_blk_att_, L.o_proj.d_ptr, L.o_proj.f32, d_x_bf16_, d_mtp_blk_out_, B, H, QD,
                          false, stream_);
      ink2::launch_mtp_res_add_bf16(d_mtp_blk_x_, d_mtp_blk_out_, d_mtp_blk_res_, B * H, stream_);
      ink2::launch_rmsnorm(d_mtp_blk_res_, L.ff_norm.d_ptr, L.ff_norm.f32, d_mtp_blk_norm_, B, H, mtp_cfg_.rms_eps,
                           stream_);
      ink2::launch_mtp_gate_up_swiglu(d_mtp_blk_norm_, L.w_gu, d_mtp_blk_gate_, B, mtp_cfg_.ffn, H, stream_);
      ink2::launch_linear(cublas_, d_mtp_blk_gate_, L.down_proj.d_ptr, L.down_proj.f32, d_x_bf16_, d_mtp_blk_out_, B,
                          H, mtp_cfg_.ffn, false, stream_);
      ink2::launch_mtp_res_add_bf16(d_mtp_blk_res_, d_mtp_blk_out_, d_mtp_blk_x_, B * H, stream_);
    }
    ink2::launch_rmsnorm(d_mtp_blk_x_, mtp_norm_.d_ptr, mtp_norm_.f32, d_mtp_blk_norm_, B, H, mtp_cfg_.rms_eps,
                         stream_);

    // The search: first-pass scores of the whole vocabulary at all seven depths (into d_mtp_logits_) and kTreePick
    // candidates per depth, the reset of the beams and of the node table, then one round per depth: the recurrent cell
    // inputs, their projection, the gated state update, the scoring vectors, the rescoring of the depth's candidates
    // and the expansion, which records the depth's nodes and chooses the beams of the next depth.
    ink2::launch_tree_draft_vocab_scores(tdb_.vocab_codes, tdb_.vocab_scale, d_mtp_blk_norm_ + H, tdb_.quant_vecs,
                                         tdb_.quant_scales, mask, d_mtp_logits_, V, H, stream_);
    ink2::launch_tree_draft_candidates(d_mtp_logits_, V, kTreePick, tdb_.surv_ids, tdb_.surv_vals, tdb_.pick_ids,
                                       nullptr, stream_);
    ink2::launch_tree_draft_reset(d_tokens_, tdb_.hyp_state, tdb_.hyp_tok, tdb_.hyp_logp, tdb_.hyp_slot,
                                  tdb_.node_tok, tdb_.node_parent, tdb_.node_depth, tdb_.node_logp, tdb_.node_count,
                                  stream_);
    const auto* tok_table = static_cast<const __nv_bfloat16*>(mtp_markov_w1_.d_ptr);
    const auto* proj_bias = static_cast<const __nv_bfloat16*>(mtp_rnn_proj_b_.d_ptr);
    for (int t = 1; t < B; ++t) {
      // Active beams: one at depth 1, kTreeHyps after it.  Depth 1 is not padded to kTreeHyps rows, because
      // launch_linear may round the product of one row differently from that of several.
      const int na = (t == 1) ? 1 : kTreeHyps;
      const float* depth_vec = d_mtp_blk_norm_ + size_t(t) * size_t(H);
      const int32_t* picks = tdb_.pick_ids + size_t(t - 1) * size_t(kTreePick);
      ink2::launch_tree_draft_cell_input(tdb_.hyp_tok, tdb_.hyp_state, depth_vec, d_mtp_rec_feat_, tok_table,
                                         tdb_.cell_in, na, R, H, stream_);
      ink2::launch_linear(cublas_, tdb_.cell_in, mtp_rnn_proj_w_.d_ptr, mtp_rnn_proj_w_.f32, d_x_bf16_,
                          tdb_.cell_proj, na, 3 * R, 2 * R + 2 * H, false, stream_);
      ink2::launch_tree_draft_cell_update(tdb_.cell_proj, proj_bias, tdb_.hyp_state, tdb_.upd_state, tdb_.readout, na,
                                          R, stream_);
      ink2::launch_linear(cublas_, tdb_.readout, mtp_hidden_out_w_.d_ptr, mtp_hidden_out_w_.f32, d_x_bf16_,
                          tdb_.score_vec, na, H, R, false, stream_);
      ink2::launch_tree_draft_score_vectors(tdb_.score_vec, d_mtp_ho_b_, depth_vec, na, H, stream_);
      ink2::launch_tree_draft_rescore(tdb_.vocab_codes, tdb_.vocab_scale, tdb_.score_vec, picks, mask, kTreePick, na,
                                      cfg_.logit_softcap, tdb_.hyp_scores, stream_);
      ink2::launch_tree_draft_expand(tdb_.hyp_scores, picks, tdb_.upd_state, kTreePick, na, kTreeHyps, t,
                                     tdb_.hyp_state, tdb_.hyp_tok, tdb_.hyp_logp, tdb_.hyp_slot, tdb_.node_tok,
                                     tdb_.node_parent, tdb_.node_depth, tdb_.node_logp, tdb_.node_count, stream_);
    }
    tree_cuda_check(cudaGetLastError(), "launch");
  };

  // The root token into element 0 of d_tokens_ and the position into d_step_pos_, where the drafter pass reads them.
  // The two values are staged in the pinned node-table copy, which the read-back below overwrites only after these
  // copies have run (same stream).
  tdb_.host_node_tok[0] = root_tok;
  tdb_.host_node_tok[1] = int32_t(pos0);
  tree_cuda_check(cudaMemcpyAsync(d_tokens_, &tdb_.host_node_tok[0], sizeof(int32_t), cudaMemcpyHostToDevice, stream_),
                  "upload root token");
  tree_cuda_check(cudaMemcpyAsync(d_step_pos_, &tdb_.host_node_tok[1], sizeof(int32_t), cudaMemcpyHostToDevice,
                                  stream_),
                  "upload draft position");

  // With graphs on, the pass is recorded into tree_draft_graph_[sup] on first use, with position 0 and the
  // step-position buffer (which every replay reads), and replayed afterwards; the two graphs differ only in the
  // suppression mask pointer.  Without graphs the same sequence runs directly at position pos0.
  if (use_graph_) {
    if (!tree_draft_graph_exec_[sup]) {
      tree_cuda_check(cudaStreamSynchronize(stream_), "sync before graph capture");
      tree_cuda_check(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal), "begin graph capture");
      try {
        enqueue_draft(0, d_step_pos_);
      } catch (...) {
        // End the capture, so that the stream records nothing more, and drop what it recorded.
        cudaGraph_t partial = nullptr;
        cudaStreamEndCapture(stream_, &partial);
        if (partial) cudaGraphDestroy(partial);
        throw;
      }
      // The graph and its executable stay in locals until both exist and only then go into the two slots.  A failure
      // destroys what was created before the error is thrown, so the slots stay empty, nothing is left behind, and the
      // next call captures again.
      cudaGraph_t graph = nullptr;
      const cudaError_t end_err = cudaStreamEndCapture(stream_, &graph);
      if (end_err != cudaSuccess) {
        if (graph) cudaGraphDestroy(graph);
        tree_cuda_check(end_err, "end graph capture");  // throws
      }
      cudaGraphExec_t exec = nullptr;
      const cudaError_t inst_err = cudaGraphInstantiate(&exec, graph, 0);
      if (inst_err != cudaSuccess) {
        cudaGraphDestroy(graph);  // a failed instantiation creates no executable graph
        tree_cuda_check(inst_err, "instantiate graph");  // throws
      }
      tree_draft_graph_[sup] = graph;
      tree_draft_graph_exec_[sup] = exec;
    }
    tree_cuda_check(cudaGraphLaunch(tree_draft_graph_exec_[sup], stream_), "launch graph");
  } else {
    enqueue_draft(pos0, nullptr);
  }

  // The count and all kTreeNodeCap entries of each node-table array into the pinned host copies, then wait for the
  // stream, because the selection reads them on the host.
  constexpr size_t kCap = size_t(kTreeNodeCap);
  tree_cuda_check(cudaMemcpyAsync(tdb_.host_node_count, tdb_.node_count, sizeof(int32_t), cudaMemcpyDeviceToHost,
                                  stream_),
                  "read node count");
  tree_cuda_check(cudaMemcpyAsync(tdb_.host_node_tok, tdb_.node_tok, kCap * sizeof(int32_t), cudaMemcpyDeviceToHost,
                                  stream_),
                  "read node tokens");
  tree_cuda_check(cudaMemcpyAsync(tdb_.host_node_parent, tdb_.node_parent, kCap * sizeof(int8_t),
                                  cudaMemcpyDeviceToHost, stream_),
                  "read node parents");
  tree_cuda_check(cudaMemcpyAsync(tdb_.host_node_depth, tdb_.node_depth, kCap * sizeof(uint8_t),
                                  cudaMemcpyDeviceToHost, stream_),
                  "read node depths");
  tree_cuda_check(cudaMemcpyAsync(tdb_.host_node_logp, tdb_.node_logp, kCap * sizeof(float), cudaMemcpyDeviceToHost,
                                  stream_),
                  "read node log-probabilities");
  tree_cuda_check(cudaStreamSynchronize(stream_), "sync after draft");

  // The host selection of the tree to verify from the node table: at most node_budget nodes, depths up to depth_limit,
  // and moe_ratio_ as the cost weight of the expert layers.
  select_verify_tree(tdb_.host_node_tok, tdb_.host_node_parent, tdb_.host_node_depth, tdb_.host_node_logp,
                     *tdb_.host_node_count, node_budget, depth_limit, moe_ratio_, tree_desc);
}

}  // namespace yskn
