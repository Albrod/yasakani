// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
// Pure host verification tree selection, repeat/suffix tree builder, and CPU host tree commit
// for the unified Inkling-2 engine (zero cuBLAS, zero heap allocation in select_verify_tree).
#define INK2_BUILD
#include "ink2_tree.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace inkling2::tree {
namespace {

constexpr float kUsableLogp = -1e20f;
constexpr float kCountedLogp = -20.0f;
constexpr double kUntouchedShare = 15.0 / 16.0;

inline bool ranks_before(int a, int b, const uint8_t* depth, const float* logp) noexcept {
  const float la = logp[a];
  const float lb = logp[b];
  if (la > lb) return true;
  if (la < lb) return false;
  if (depth[a] != depth[b]) return depth[a] < depth[b];
  return a < b;
}

inline int largest_size_up_to(int n) noexcept {
  int best = 0;
  for (int i = 0; i < kNumTreeBuckets; ++i) {
    if (kTreeBuckets[i] <= n) best = kTreeBuckets[i];
  }
  return best;
}

inline int ring_slot(int p, int hr) noexcept { return ((p % hr) + hr) % hr; }

}  // namespace

void select_verify_tree(const int32_t* tbl_tok, const int8_t* tbl_parent, const uint8_t* tbl_depth,
                        const float* tbl_logp, int32_t tbl_count, int node_budget, int depth_limit,
                        float expert_weight, Ink2TreeSpec& tree_desc) noexcept {
  std::memset(&tree_desc, 0, sizeof(tree_desc));
  if (!tbl_tok || !tbl_parent || !tbl_depth || !tbl_logp || node_budget < 2 || depth_limit < 1) return;

  const int P = tbl_count < 1 ? 1 : (tbl_count > kTreeNodeCap ? kTreeNodeCap : int(tbl_count));

  int rank[kTreeNodeCap];
  int K = 0;
  for (int i = 1; i < P; ++i) {
    if (int(tbl_depth[i]) > depth_limit) continue;
    if (!(tbl_logp[i] > kUsableLogp)) continue;
    int j = K;
    while (j > 0 && ranks_before(i, rank[j - 1], tbl_depth, tbl_logp)) {
      rank[j] = rank[j - 1];
      --j;
    }
    rank[j] = i;
    ++K;
  }

  const int U = node_budget < 1 + K ? node_budget : 1 + K;
  if (U < 2) return;

  double expected[kMaxTree];
  expected[0] = 1.0;
  const int k_last = K < kMaxTree - 1 ? K : kMaxTree - 1;
  for (int k = 1; k <= k_last; ++k) {
    const float l = tbl_logp[rank[k - 1]];
    const double t = (l > kCountedLogp) ? std::exp(double(l)) : 0.0;
    expected[k] = expected[k - 1] + t;
  }

  const double r = double(expert_weight);
  int m_star = 0;
  double best_rate = 0.0;
  double untouched = 1.0;
  int power = 0;
  for (int si = 0; si < kNumTreeBuckets; ++si) {
    const int m = kTreeBuckets[si];
    if (m > U) break;
    while (power < m) {
      untouched *= kUntouchedShare;
      ++power;
    }
    const double phi = 1.0 - untouched;
    const double kappa = 1.0 + r * phi;
    const double rate = expected[m - 1] / kappa;
    if (m_star == 0 || rate > best_rate) {
      m_star = m;
      best_rate = rate;
    }
  }

  bool admitted[kTreeNodeCap] = {};
  admitted[0] = true;
  int N = 1;
  for (int k = 0; k < K && N < m_star; ++k) {
    const int e = rank[k];
    const int parent = int(tbl_parent[e]);
    if (parent >= 0 && parent < P && admitted[parent]) {
      admitted[e] = true;
      ++N;
    }
  }

  if (N < m_star) {
    const int m_fall = largest_size_up_to(N);
    if (m_fall == 0) return;
    int excess = N - m_fall;
    for (int k = K - 1; k >= 0 && excess > 0; --k) {
      const int e = rank[k];
      if (!admitted[e]) continue;
      bool has_child = false;
      for (int j = 1; j < P; ++j) {
        if (admitted[j] && int(tbl_parent[j]) == e) {
          has_child = true;
          break;
        }
      }
      if (has_child) continue;
      admitted[e] = false;
      --N;
      --excess;
    }
  }

  int node_of[kTreeNodeCap];
  for (int i = 0; i < P; ++i) node_of[i] = -1;
  int u = 0;
  int max_depth = 0;
  for (int i = 0; i < P && u < kMaxTree; ++i) {
    if (!admitted[i]) continue;
    int q = -1;
    if (i > 0) {
      const int parent = int(tbl_parent[i]);
      if (parent >= 0 && parent < P) q = node_of[parent];
    }
    tree_desc.tok[u] = tbl_tok[i];
    tree_desc.depth[u] = tbl_depth[i];
    tree_desc.p1[u] = static_cast<signed char>(q);
    tree_desc.p2[u] = (q >= 0) ? tree_desc.p1[q] : static_cast<signed char>(-1);
    tree_desc.p3[u] = (q >= 0) ? tree_desc.p2[q] : static_cast<signed char>(-1);
    tree_desc.anc_mask[u] = (static_cast<unsigned int>(1u) << u) | ((q >= 0) ? tree_desc.anc_mask[q] : 0u);
    if (int(tbl_depth[i]) > max_depth) max_depth = int(tbl_depth[i]);
    node_of[i] = u;
    ++u;
  }
  tree_desc.M = u;
  tree_desc.max_depth = max_depth;
}

void build_suffix_tree(const int32_t* history, int history_len, int32_t root_tok,
                       int node_budget, int depth_limit, int vocab,
                       const uint8_t* suppress_host, Ink2TreeSpec& tree_desc) noexcept {
  std::memset(&tree_desc, 0, sizeof(tree_desc));
  if (!history || history_len < 8 || node_budget < 2 || depth_limit < 1) return;

  const int L = history_len;
  int best_p = -1;
  int best_len = 3;
  for (int p = L - 2; p >= 3; --p) {
    if (history[p] != root_tok) continue;
    int mlen = 1;
    const int kmax = std::min(16, p);
    for (int k = 1; k <= kmax; ++k) {
      if (history[p - k] != history[L - k]) break;
      ++mlen;
    }
    if (mlen > best_len) {
      best_len = mlen;
      best_p = p;
      if (best_len >= 17 && (L - 1 - p) >= kMaxTree - 1) break;
    }
  }
  if (best_p < 0) return;

  const int per = L - best_p;
  const int suf_max = (best_len >= 6) ? kMaxTree : std::min(node_budget, kMaxTree);
  const int chain_cap = std::min({suf_max, node_budget, kMaxTree, depth_limit + 1});
  if (chain_cap < 2) return;
  const int max_j = (best_len >= per) ? (chain_cap - 1) : std::min(chain_cap - 1, per - 1);

  int32_t chain[kMaxTree];
  chain[0] = root_tok;
  int raw_m = 1;
  for (int j = 1; j <= max_j; ++j) {
    const int off = (best_len >= per) ? (j % per) : j;
    const int32_t nt = (off == 0) ? root_tok : history[best_p + off];
    if (nt < 0 || (vocab > 0 && nt >= vocab)) break;
    if (suppress_host && vocab > 0 && suppress_host[nt]) break;
    chain[raw_m++] = nt;
  }

  const int snap_m = largest_size_up_to(raw_m);
  if (snap_m < 2) return;

  tree_desc.M = snap_m;
  tree_desc.max_depth = snap_m - 1;
  for (int nid = 0; nid < snap_m; ++nid) {
    tree_desc.tok[nid] = chain[nid];
    tree_desc.p1[nid] = static_cast<signed char>(nid - 1);
    tree_desc.p2[nid] = (nid >= 2) ? static_cast<signed char>(nid - 2) : static_cast<signed char>(-1);
    tree_desc.p3[nid] = (nid >= 3) ? static_cast<signed char>(nid - 3) : static_cast<signed char>(-1);
    tree_desc.depth[nid] = static_cast<unsigned char>(nid);
    tree_desc.anc_mask[nid] = (nid == 0) ? 1u : (tree_desc.anc_mask[nid - 1] | (1u << nid));
  }
}

void commit_sconv_ring_host(float* const* khists, float* const* vhists,
                            float* const* ahists, float* const* mhists,
                            const int* kv_widths, int visit_count, int hr, int hidden,
                            int start_pos, const float* stage_sconv, int rows_per_visit,
                            int kv_stride, const int32_t* path, int n) noexcept {
  if (n <= 0 || visit_count <= 0 || hr <= 0 || rows_per_visit <= 0 || !stage_sconv || !path) return;
  const size_t rec_floats = static_cast<size_t>(2 * kv_stride + 2 * hidden);
  const int k0 = n > hr ? (n - hr) : 0;
  for (int v = 0; v < visit_count; ++v) {
    const int kvw = kv_widths ? kv_widths[v] : kv_stride;
    const size_t kv_bytes = static_cast<size_t>(kvw) * sizeof(float);
    const size_t h_bytes = static_cast<size_t>(hidden) * sizeof(float);
    const float* v_stage = stage_sconv + static_cast<size_t>(v) * static_cast<size_t>(rows_per_visit) * rec_floats;
    for (int k = k0; k < n; ++k) {
      const int u = path[k];
      if (u < 0 || u >= rows_per_visit) continue;
      const int slot = ring_slot(start_pos + k, hr);
      const float* rec = v_stage + static_cast<size_t>(u) * rec_floats;
      if (khists && khists[v] && kv_bytes > 0)
        std::memcpy(khists[v] + static_cast<size_t>(slot) * static_cast<size_t>(kvw), rec, kv_bytes);
      if (vhists && vhists[v] && kv_bytes > 0)
        std::memcpy(vhists[v] + static_cast<size_t>(slot) * static_cast<size_t>(kvw), rec + kv_stride, kv_bytes);
      if (ahists && ahists[v] && h_bytes > 0)
        std::memcpy(ahists[v] + static_cast<size_t>(slot) * static_cast<size_t>(hidden), rec + 2 * kv_stride, h_bytes);
      if (mhists && mhists[v] && h_bytes > 0)
        std::memcpy(mhists[v] + static_cast<size_t>(slot) * static_cast<size_t>(hidden), rec + 2 * kv_stride + hidden,
                    h_bytes);
    }
  }
}

void compact_taps_host(float* tap0, float* tap1, float* tap2, float* tap3,
                       const int32_t* path, int n, int hidden) noexcept {
  if (n <= 0 || hidden <= 0 || !path) return;
  float* bufs[4] = {tap0, tap1, tap2, tap3};
  uint32_t snap[kMaxTree];
  int src[kMaxTree];
  const int lim = n < kMaxTree ? n : kMaxTree;
  bool moves = false;
  for (int k = 0; k < lim; ++k) {
    int r = path[k];
    if (r < 0 || r >= kMaxTree) r = k;
    src[k] = r;
    if (r != k) moves = true;
  }
  if (!moves) return;
  for (int b = 0; b < 4; ++b) {
    if (!bufs[b]) continue;
    auto* w = reinterpret_cast<uint32_t*>(bufs[b]);
    for (int c = 0; c < hidden; ++c) {
      for (int r = 0; r < kMaxTree; ++r) snap[r] = w[static_cast<size_t>(r) * static_cast<size_t>(hidden) + c];
      for (int k = 0; k < lim; ++k) {
        if (src[k] != k) w[static_cast<size_t>(k) * static_cast<size_t>(hidden) + c] = snap[src[k]];
      }
    }
  }
}

}  // namespace inkling2::tree

// ---- C99 Extension API Entry Points (ink2_ext_api.h) ----

INK2_API int ink2_tree_select(const int* tbl_tok, const signed char* tbl_parent,
                              const unsigned char* tbl_depth, const float* tbl_logp,
                              int tbl_count, int node_budget, int depth_limit,
                              float expert_weight, Ink2TreeSpec* out_spec) {
  if (!out_spec) return -1;
  inkling2::tree::select_verify_tree(
      reinterpret_cast<const int32_t*>(tbl_tok),
      reinterpret_cast<const int8_t*>(tbl_parent),
      reinterpret_cast<const uint8_t*>(tbl_depth),
      tbl_logp, static_cast<int32_t>(tbl_count), node_budget, depth_limit, expert_weight, *out_spec);
  return out_spec->M;
}

INK2_API int ink2_tree_build_suffix(const int* history, int history_len, int root_tok,
                                    int node_budget, int depth_limit, Ink2TreeSpec* out_spec) {
  if (!out_spec) return -1;
  inkling2::tree::build_suffix_tree(
      reinterpret_cast<const int32_t*>(history), history_len, static_cast<int32_t>(root_tok),
      node_budget, depth_limit, 0, nullptr, *out_spec);
  return out_spec->M;
}
