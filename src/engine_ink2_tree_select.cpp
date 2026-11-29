// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
// The host selection of the verification tree of the Inkling-2 engine (EngineInk2::select_verify_tree): from the node
// table of the drafter's beam search it chooses the tree size with the most expected tokens per unit of verification
// cost, then the nodes, and fills the tree descriptor that the verification reads.
//
// A pure host function: no CUDA calls, no heap allocation, no I/O, nothing that throws.  Every working array lives on
// the stack.  The expected tokens (step 4) and the size choice (step 5) are computed in double precision with the C
// library's exp, in the order the steps state; this file must be compiled with the engine's host flags (no fast-math or
// vector-math options), since another exp or another order of the sums could change the chosen size after a near tie.
#include "engine_ink2.hpp"

#include <cmath>
#include <cstdint>

namespace yskn {

namespace {

// Capacity of the drafter's node table (the pool), and the largest node count of a tree.
constexpr int kPoolCap = EngineInk2::kTreeNodeCap;
constexpr int kTreeCap = 12;
// The tree sizes the engine has verification graphs for, ascending.
constexpr int kTreeSizes[] = {2, 3, 4, 5, 6, 8, 10, 12};
constexpr int kTreeSizeCount = int(sizeof(kTreeSizes) / sizeof(kTreeSizes[0]));
// Step 2: a pool entry is usable only when its log-probability compares greater than this single-precision value (the
// float nearest to -1e20, exactly -100000002004087734272).  NaN and minus infinity never are.
constexpr float kUsableLogp = -1e20f;
// Step 4: entries at or below this log-probability add nothing to the expected token count.
constexpr float kCountedLogp = -20.0f;
// Step 5: the share of experts that one row does not touch (8 of 128 experts per row).
constexpr double kUntouchedShare = 15.0 / 16.0;

// Step 3: does pool entry a rank before pool entry b?  Larger log-probability first (IEEE comparison, so +0 equals -0),
// then smaller depth, then smaller index: a strict total order.  Both are candidates, so neither log-probability is
// NaN.
inline bool ranks_before(int a, int b, const uint8_t* depth, const float* logp) {
  const float la = logp[a];
  const float lb = logp[b];
  if (la > lb) return true;
  if (la < lb) return false;
  if (depth[a] != depth[b]) return depth[a] < depth[b];
  return a < b;
}

// The largest allowed tree size not above n, or 0 if there is none.
inline int largest_size_up_to(int n) {
  int best = 0;
  for (int i = 0; i < kTreeSizeCount; ++i) {
    if (kTreeSizes[i] <= n) best = kTreeSizes[i];
  }
  return best;
}

}  // namespace

// Host selection of the verification tree from the drafter's node table (tbl_count entries of tokens, parent entries,
// depths and path log-probabilities, in arrays of kTreeNodeCap entries), the node budget, the depth limit and the
// expert cost weight r.  Overwrites all of tree_desc: slots at M and above stay zero, and M = 0 means "no tree".
// The steps:
//  1. Pool range: P is tbl_count clamped to [1, kTreeNodeCap]; entries at P and above are never read.
//  2. Candidates: the entries 1 to P - 1 with a depth of at most depth_limit and a usable log-probability (K of them).
//  3. Rank order of the candidates (ranks_before).
//  4. Expected tokens E_k of a tree made of the root and the k best candidates.
//  5. Size: the allowed size m (2, 3, 4, 5, 6, 8, 10 or 12, at most node_budget and at most 1 + K) with the most
//     expected tokens per unit of cost, E_{m-1} / (1 + r (1 - (15/16)^m)); no tree when no allowed size fits.
//  6. Admission: the root, then the candidates in rank order whose parent is admitted at that moment, up to that size.
//  7. Shortfall: with fewer admitted nodes, the largest allowed size not above their number, reached by withdrawing
//     childless candidates in reverse rank order.
//  8. Descriptor: the admitted entries numbered in index order.
// For a node table from the drafter's search (each parent before its child, with a depth one less and a
// log-probability not below the child's) every candidate ranks after its parent, so the result is empty or a tree of
// an allowed size.  For other tables the steps run as written, and step 7 can leave a node count that is not an
// allowed size; the caller then rejects the descriptor.
void EngineInk2::select_verify_tree(const int32_t* tbl_tok, const int8_t* tbl_parent, const uint8_t* tbl_depth,
                                    const float* tbl_logp, int32_t tbl_count, int node_budget, int depth_limit,
                                    float expert_weight, TreeSpec& tree_desc) {
  tree_desc = TreeSpec{};

  // Step 1: the pool range.  Entries at P and above are never read.
  const int P = tbl_count < 1 ? 1 : (tbl_count > kPoolCap ? kPoolCap : int(tbl_count));

  // Steps 2 and 3: collect the candidates, kept in rank order by insertion (at most 63 of them).  The depth is read
  // as an unsigned byte.
  int rank[kPoolCap];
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

  // Step 5 needs room for at least two nodes: U = min(node_budget, 1 + K).
  const int U = node_budget < 1 + K ? node_budget : 1 + K;
  if (U < 2) return;

  // Step 4: expected tokens E_k of the root and the k best candidates.  E_0 = 1 (a pass always emits the target's own
  // token at the root); E_k = E_{k-1} + exp(l) for the k-th candidate's log-probability l when l > -20, + 0 otherwise,
  // with exp in double precision of the exact value of l and the sums in rank order, in double precision.  Step 5
  // reads E_{m-1} for allowed sizes m <= U <= 1 + K, and sizes stop at 12, so E_0 .. E_min(K, 11) suffice.
  double expected[kTreeCap];
  expected[0] = 1.0;
  const int k_last = K < kTreeCap - 1 ? K : kTreeCap - 1;
  for (int k = 1; k <= k_last; ++k) {
    const float l = tbl_logp[rank[k - 1]];
    const double t = (l > kCountedLogp) ? std::exp(double(l)) : 0.0;
    expected[k] = expected[k - 1] + t;
  }

  // Step 5: the allowed size with the most expected tokens per unit of cost; a tie goes to the smaller size.  A pass
  // costs 1 for its fixed part plus r times the share of the experts that its m rows touch, 1 - (15/16)^m.
  const double r = double(expert_weight);
  int m_star = 0;
  double best_rate = 0.0;
  double untouched = 1.0;  // (15/16)^m, exact for every size here
  int power = 0;
  for (int si = 0; si < kTreeSizeCount; ++si) {
    const int m = kTreeSizes[si];
    if (m > U) break;
    while (power < m) {
      untouched *= kUntouchedShare;
      ++power;
    }
    const double phi = 1.0 - untouched;
    // One expression, a multiply feeding an add, so that GCC and Clang treat it alike: on hosts with fused
    // multiply-add (ARM64) both may contract it into one rounding under their default settings, while x86-64 builds
    // round twice.  For integer weights such as the defaults 12 and 15 the product and the sum are exact, so the value
    // is the same either way.
    const double kappa = 1.0 + r * phi;
    const double rate = expected[m - 1] / kappa;
    if (m_star == 0 || rate > best_rate) {
      m_star = m;
      best_rate = rate;
    }
  }

  // Step 6: admit the root, then candidates in rank order whose parent is admitted at that moment, until m* nodes.  A
  // parent index outside [0, P) never admits its child; a skipped candidate is not visited again.
  bool admitted[kPoolCap] = {};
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

  // Step 7: shortfall.  Fall back to the largest allowed size not above N (no tree if there is none), withdrawing
  // childless candidates in reverse rank order; with too few withdrawals N stays as it is (and the caller rejects the
  // descriptor).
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

  // Step 8: number the admitted entries in index order (at most 12) and fill the descriptor.  Token and depth are
  // copied; the parent is the node number already given to the parent entry, or -1 when that entry has none yet (not
  // admitted, or a larger index); the lag-2 and lag-3 ancestors and the ancestor mask follow from the parent's.
  int node_of[kPoolCap];
  for (int i = 0; i < P; ++i) node_of[i] = -1;
  int u = 0;
  int max_depth = 0;
  for (int i = 0; i < P && u < kTreeCap; ++i) {
    if (!admitted[i]) continue;
    int q = -1;
    if (i > 0) {
      const int parent = int(tbl_parent[i]);
      if (parent >= 0 && parent < P) q = node_of[parent];
    }
    tree_desc.tok[u] = tbl_tok[i];
    tree_desc.depth[u] = tbl_depth[i];
    tree_desc.p1[u] = int8_t(q);
    tree_desc.p2[u] = (q >= 0) ? tree_desc.p1[q] : int8_t(-1);
    tree_desc.p3[u] = (q >= 0) ? tree_desc.p2[q] : int8_t(-1);
    tree_desc.anc_mask[u] = (uint32_t(1) << u) | ((q >= 0) ? tree_desc.anc_mask[q] : uint32_t(0));
    if (int(tbl_depth[i]) > max_depth) max_depth = int(tbl_depth[i]);
    node_of[i] = u;
    ++u;
  }
  tree_desc.M = u;
  tree_desc.max_depth = max_depth;
}

}  // namespace yskn
