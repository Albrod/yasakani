// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
// cuBLAS-free TreeDraft / TreeSelect / TreeCommit + Repeat/Suffix Tree for unified Inkling-2.
// Compatible with NVIDIA CUDA, AMD ROCm HIP, and Windows CPU host emulator.
#pragma once

#include "ink2_ext_api.h"

#ifdef INK2_WITH_CUDA
#include "../core/graph_cache.hpp"
#endif

#include <cstddef>
#include <cstdint>

namespace inkling2::tree {

constexpr int kTreePick = 512;
constexpr int kTreeSurvivors = 2048;
constexpr int kTreeHyps = 4;
constexpr int kTreeNodeCap = INK2_TREE_NODE_CAP;
constexpr int kMaxTree = INK2_MAX_TREE;
constexpr int kNumTreeBuckets = 8;
constexpr int kTreeBuckets[kNumTreeBuckets] = {2, 3, 4, 5, 6, 8, 10, 12};

// ---- Pure Host Selection & Repeat/Suffix Tree Builders (ink2_tree.cpp) ----

// Exact double-precision host tree selection from drafter beam-search node table.
void select_verify_tree(const int32_t* tbl_tok, const int8_t* tbl_parent, const uint8_t* tbl_depth,
                        const float* tbl_logp, int32_t tbl_count, int node_budget, int depth_limit,
                        float expert_weight, Ink2TreeSpec& tree_desc) noexcept;

// Pure host repeat/suffix tree builder from token history ending before `root_tok`.
void build_suffix_tree(const int32_t* history, int history_len, int32_t root_tok,
                       int node_budget, int depth_limit, int vocab,
                       const uint8_t* suppress_host, Ink2TreeSpec& tree_desc) noexcept;

// ---- Bit-Exact Host Commit & Tap Compaction (ink2_tree.cpp) ----

// Commits accepted tree path `path[0..n)` into Inkling-2 Visit conv history rings (hr slots each).
// Each staged record for (visit v, node u) has contiguous layout [K(kv_w), V(kv_w), A(H), F(H)]
// with per-visit stride = rows_per_visit * (2 * kv_stride + 2 * hidden).
void commit_sconv_ring_host(float* const* khists, float* const* vhists,
                            float* const* ahists, float* const* mhists,
                            const int* kv_widths, int visit_count, int hr, int hidden,
                            int start_pos, const float* stage_sconv, int rows_per_visit,
                            int kv_stride, const int32_t* path, int n) noexcept;

// Compacts 4 tap buffers [rows, hidden] so row k receives old row path[k] for k in [0..n).
void compact_taps_host(float* tap0, float* tap1, float* tap2, float* tap3,
                       const int32_t* path, int n, int hidden) noexcept;

inline bool tree_commit_ready() noexcept { return true; }

#ifdef INK2_WITH_CUDA
// ---- cuBLAS-Free GPU Kernels (ink2_tree.cu; CUDA sm_70..sm_120 & AMD ROCm HIP) ----

void launch_tree_build_vocab_table(const uint16_t* w_bf16, int8_t* codes, float* row_scale,
                                   int V, int H, void* stream);

void launch_tree_draft_vocab_scores(const int8_t* codes, const float* row_scale,
                                    const float* depth_vecs, int8_t* quant_vecs,
                                    float* quant_scales, const uint8_t* suppress,
                                    float* vocab_scores, int V, int H, void* stream);

void launch_tree_draft_candidates(const float* vocab_scores, int V, int n_pick,
                                  int32_t* surv_ids, float* surv_vals,
                                  int32_t* pick_ids, float* pick_vals, void* stream);

void launch_tree_draft_reset(const int32_t* d_root_tok, float* hyp_state, int32_t* hyp_tok,
                             float* hyp_logp, int32_t* hyp_slot, int32_t* node_tok,
                             int8_t* node_parent, uint8_t* node_depth, float* node_logp,
                             int32_t* node_count, void* stream);

void launch_tree_draft_cell_input(const int32_t* hyp_tok, const float* hyp_state,
                                  const float* depth_vec, const float* ctx_feat,
                                  const uint16_t* tok_table_bf16, float* cell_in,
                                  int n_rows, int R, int H, void* stream);

// Native cuBLAS-free BF16 matrix-matrix multiply: y[n_rows, out_rows] = x[n_rows, in_cols] * W^T.
void launch_tree_linear_bf16(const float* x, const uint16_t* w_bf16, float* y,
                             int n_rows, int out_rows, int in_cols, void* stream);

void launch_tree_draft_cell_update(const float* cell_proj, const uint16_t* proj_bias_bf16,
                                   const float* hyp_state, float* upd_state, float* readout,
                                   int n_rows, int R, void* stream);

void launch_tree_draft_score_vectors(float* score_vec, const float* out_bias,
                                     const float* depth_vec, int n_rows, int H, void* stream);

void launch_tree_draft_rescore(const int8_t* codes, const float* row_scale,
                               const float* score_vec, const int32_t* pick_ids,
                               const uint8_t* suppress, int n_pick, int n_rows,
                               float softcap, float* hyp_scores, void* stream);

void launch_tree_draft_expand(const float* hyp_scores, const int32_t* pick_ids,
                              const float* upd_state, int n_pick, int n_rows, int n_hyp,
                              int depth, float* hyp_state, int32_t* hyp_tok, float* hyp_logp,
                              int32_t* hyp_slot, int32_t* node_tok, int8_t* node_parent,
                              uint8_t* node_depth, float* node_logp, int32_t* node_count,
                              void* stream);

// Device-side Visit conv ring commit along accepted path `d_path[0..n)`.
void launch_tree_commit_sconv_ring(float* const* d_khists, float* const* d_vhists,
                                   float* const* d_ahists, float* const* d_mhists,
                                   const int* d_kv_widths, int visit_count, int hr, int hidden,
                                   int start_pos, const float* d_stage_sconv, int rows_per_visit,
                                   int kv_stride, const int32_t* d_path, int n, void* stream);

// Device-side 4-tap row compaction along accepted path `d_path[0..n)`.
void launch_tree_compact_taps(float* tap0, float* tap1, float* tap2, float* tap3,
                              const int32_t* d_path, int n, int hidden, void* stream);

// RAII CUDA/HIP graph cache for tree draft/verify capture using yskn::core::GraphCache.
struct TreeGraphState {
  yskn::core::GraphCache<int, 16> cache;
  int max_nodes = kMaxTree;

  void invalidate() noexcept { cache.invalidate_all(); }
  int graph_count() const noexcept { return static_cast<int>(cache.size()); }
};
#else
struct TreeGraphState {
  int max_nodes = kMaxTree;
  void invalidate() noexcept {}
  int graph_count() const noexcept { return 0; }
};
#endif

}  // namespace inkling2::tree
