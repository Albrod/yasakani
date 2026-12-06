// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
// Pure zero-dependency deterministic speculative rejection sampling (splitmix64).
// Exact math ported from legacy EngineInk2::accept_tokens / accept_tokens_sparse.
#define INK2_BUILD
#include "ink2_ext_api.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

constexpr uint64_t kSaltAccept = 0x9E3779B97F4A7C15ull;
constexpr uint64_t kSaltResidual = 0x517CC1B727220A95ull;

inline uint64_t splitmix64(uint64_t z) noexcept {
  z += 0x9E3779B97F4A7C15ull;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}

inline double sample_uniform(uint64_t seed, int64_t pos) noexcept {
  const uint64_t h = splitmix64(splitmix64(seed) ^ static_cast<uint64_t>(pos));
  return static_cast<double>(h >> 11) * (1.0 / 9007199254740992.0);
}

struct SparseRowDist {
  std::vector<std::pair<int32_t, double>> items;
  double prob(int32_t id) const noexcept {
    for (const auto& kv : items) {
      if (kv.first == id) return kv.second;
    }
    return 0.0;
  }
};

// Truncation & normalization matching top_k -> temperature / top_p -> min_p -> normalize.
SparseRowDist build_row_dist(const float* logits, int V, float temp, int top_k, float top_p, float min_p) {
  SparseRowDist d;
  if (!logits || V <= 0) return d;
  const int k = top_k <= 0 ? V : std::min(top_k, V);
  struct Cand {
    float v;
    int32_t id;
  };
  auto better = [](const Cand& a, const Cand& b) { return a.v > b.v || (a.v == b.v && a.id < b.id); };

  std::vector<Cand> cand;
  bool prefiltered_exact = false;
  double pre_tot = 0.0;
  if (top_k <= 0 && ((top_p > 0.0f && top_p < 1.0f) || min_p > 0.0f)) {
    double max_l = -std::numeric_limits<double>::infinity();
    for (int i = 0; i < V; ++i) {
      const float v = logits[i];
      if (std::isfinite(v) && double(v) > max_l) max_l = double(v);
    }
    if (!std::isfinite(max_l)) {
      throw std::runtime_error("Inkling-2: no finite logit to sample from");
    }
    double tot_all = 0.0;
    for (int i = 0; i < V; ++i) {
      const float v = logits[i];
      if (std::isfinite(v)) tot_all += std::exp((double(v) - max_l) / double(temp));
    }
    double thresh_w = 1e-6;
    if (min_p > 0.0f) thresh_w = std::min(thresh_w, 0.5 * double(min_p));
    thresh_w = std::max(thresh_w, 1e-12);
    const double thresh_v = max_l + double(temp) * std::log(thresh_w);
    std::vector<Cand> sub;
    sub.reserve(1024);
    double sub_sum = 0.0;
    for (int i = 0; i < V; ++i) {
      const float v = logits[i];
      if (std::isfinite(v) && double(v) >= thresh_v) {
        sub.emplace_back(Cand{v, int32_t(i)});
        sub_sum += std::exp((double(v) - max_l) / double(temp));
      }
    }
    const bool ok_top_p = !(top_p > 0.0f && top_p < 1.0f) || (sub_sum >= double(top_p) * tot_all);
    const bool ok_min_p = !(min_p > 0.0f) || (double(min_p) >= 2e-12);
    if (!sub.empty() && ok_top_p && ok_min_p) {
      std::sort(sub.begin(), sub.end(), better);
      cand = std::move(sub);
      pre_tot = tot_all;
      prefiltered_exact = true;
    }
  }
  if (prefiltered_exact) {
    // Exact descending prefix covering the top_p / min_p support; pre_tot is full denominator.
  } else if (k < V && k <= 256) {
    cand.reserve(static_cast<size_t>(k));
    for (int i = 0; i < V; ++i) {
      const float v = logits[i];
      if (!std::isfinite(v)) continue;
      const Cand c{v, int32_t(i)};
      if (int(cand.size()) < k) {
        cand.push_back(c);
        std::push_heap(cand.begin(), cand.end(), better);
      } else if (better(c, cand[0])) {
        std::pop_heap(cand.begin(), cand.end(), better);
        cand.back() = c;
        std::push_heap(cand.begin(), cand.end(), better);
      }
    }
    std::sort(cand.begin(), cand.end(), better);
  } else {
    cand.reserve(static_cast<size_t>(V));
    for (int i = 0; i < V; ++i) {
      const float v = logits[i];
      if (std::isfinite(v)) cand.emplace_back(Cand{v, int32_t(i)});
    }
    const int take = std::min(k, int(cand.size()));
    if (take < int(cand.size())) {
      std::partial_sort(cand.begin(), cand.begin() + take, cand.end(), better);
      cand.resize(static_cast<size_t>(take));
    } else {
      std::sort(cand.begin(), cand.end(), better);
    }
  }
  if (cand.empty()) {
    throw std::runtime_error("Inkling-2: no finite logit to sample from");
  }

  const int take = int(cand.size());
  std::vector<double> w(static_cast<size_t>(take));
  double tot = 0.0;
  const double max_l = cand[0].v;
  for (int j = 0; j < take; ++j) {
    w[static_cast<size_t>(j)] = std::exp((double(cand[static_cast<size_t>(j)].v) - max_l) / double(temp));
    tot += w[static_cast<size_t>(j)];
  }
  if (prefiltered_exact) tot = pre_tot;
  int n = take;
  if (top_p > 0.0f && top_p < 1.0f) {
    double run = 0.0;
    for (int j = 0; j < take; ++j) {
      run += w[static_cast<size_t>(j)];
      if (run >= double(top_p) * tot) {
        n = j + 1;
        break;
      }
    }
  }
  if (min_p > 0.0f) {
    int m = 1;
    while (m < n && w[static_cast<size_t>(m)] >= double(min_p)) ++m;
    n = m;
  }
  double kept = 0.0;
  for (int j = 0; j < n; ++j) kept += w[static_cast<size_t>(j)];
  const double inv = kept > 0.0 ? (1.0 / kept) : 1.0;
  d.items.reserve(static_cast<size_t>(n));
  for (int j = 0; j < n; ++j) {
    d.items.emplace_back(cand[static_cast<size_t>(j)].id, w[static_cast<size_t>(j)] * inv);
  }
  return d;
}

int32_t draw_from_dist(const SparseRowDist& d, uint64_t seed, int64_t step) noexcept {
  if (d.items.empty()) return 0;
  const double u = sample_uniform(seed, step);
  double run = 0.0;
  for (size_t j = 0; j + 1 < d.items.size(); ++j) {
    run += d.items[j].second;
    if (u < run) return d.items[j].first;
  }
  return d.items.back().first;
}

void compute_row_softmax_stats_cpu(const float* row, int V, float temp,
                                   double& max_l, int32_t& argmax_id, double& tot) {
  if (!row || V <= 0) {
    throw std::runtime_error("Inkling-2: no finite logit to sample from");
  }
  max_l = -std::numeric_limits<double>::infinity();
  argmax_id = 0;
  for (int i = 0; i < V; ++i) {
    const float v = row[i];
    if (std::isfinite(v) && (double(v) > max_l || (double(v) == max_l && i < argmax_id))) {
      max_l = double(v);
      argmax_id = int32_t(i);
    }
  }
  if (!std::isfinite(max_l)) {
    throw std::runtime_error("Inkling-2: no finite logit to sample from");
  }
  tot = 0.0;
  for (int i = 0; i < V; ++i) {
    const float v = row[i];
    if (std::isfinite(v)) tot += std::exp((double(v) - max_l) / double(temp));
  }
}

int32_t sample_row_unfiltered_cpu(const float* row, int V, float temp, uint64_t seed, int64_t step) {
  double max_l = 0.0, tot = 0.0;
  int32_t argmax_id = 0;
  compute_row_softmax_stats_cpu(row, V, temp, max_l, argmax_id, tot);
  std::vector<double> w(static_cast<size_t>(V), 0.0);
  double wsum = 0.0;
  int32_t last_valid = argmax_id;
  for (int i = 0; i < V; ++i) {
    const float v = row[i];
    if (std::isfinite(v)) {
      const double wi = std::exp((double(v) - max_l) / double(temp));
      w[static_cast<size_t>(i)] = wi;
      if (wi > 0.0) {
        wsum += wi;
        last_valid = int32_t(i);
      }
    }
  }
  if (!(wsum > 0.0)) return argmax_id;
  const double target = sample_uniform(seed, step) * wsum;
  double run = 0.0;
  for (int i = 0; i < V; ++i) {
    const double wi = w[static_cast<size_t>(i)];
    if (wi > 0.0) {
      run += wi;
      if (target < run) return int32_t(i);
    }
  }
  return last_valid;
}

}  // namespace

INK2_API int ink2_accept_tokens(int* out_accepted_and_next, const int* draft_tokens, int K, int V,
                                const float* verify_logits, const float* draft_logits,
                                const int* verify_argmax, float temp, int top_k, float top_p,
                                float min_p, unsigned long long seed, long long step) {
  try {
    const uint64_t s64 = static_cast<uint64_t>(seed);
    const int64_t st64 = static_cast<int64_t>(step);
    if (K <= 0) {
      if (out_accepted_and_next) {
        if (temp <= 0.0f || top_k == 1) {
          if (!verify_argmax) return -1;
          out_accepted_and_next[0] = verify_argmax[0];
        } else {
          out_accepted_and_next[0] =
              draw_from_dist(build_row_dist(verify_logits, V, temp, top_k, top_p, min_p), s64, st64);
        }
      }
      return 0;
    }

    if (!out_accepted_and_next || !draft_tokens) return -1;
    if (temp <= 0.0f || top_k == 1) {
      if (!verify_argmax) return -1;
      int a = 0;
      while (a < K && draft_tokens[a] == verify_argmax[a]) {
        out_accepted_and_next[a] = draft_tokens[a];
        ++a;
      }
      out_accepted_and_next[a] = verify_argmax[a];
      return a;
    }

    if (!verify_logits || !draft_logits || V <= 0) return -1;
    int a = 0;
    for (; a < K; ++a) {
      const int32_t dt = static_cast<int32_t>(draft_tokens[a]);
      const SparseRowDist p =
          build_row_dist(verify_logits + static_cast<size_t>(a) * static_cast<size_t>(V), V, temp, top_k, top_p, min_p);
      const SparseRowDist q =
          build_row_dist(draft_logits + static_cast<size_t>(a) * static_cast<size_t>(V), V, temp, top_k, top_p, min_p);
      const double pa = p.prob(dt);
      const double qa = q.prob(dt);
      const double u_acc = sample_uniform(s64 ^ kSaltAccept, st64 + a);
      if (qa > 0.0 && u_acc * qa < pa) {
        out_accepted_and_next[a] = dt;
        continue;
      }

      std::vector<double> q_dense(static_cast<size_t>(V), 0.0);
      for (const auto& kv : q.items) q_dense[static_cast<size_t>(kv.first)] = kv.second;
      std::vector<std::pair<int32_t, double>> res;
      res.reserve(p.items.size());
      double rsum = 0.0;
      for (const auto& kv : p.items) {
        const double r = kv.second - q_dense[static_cast<size_t>(kv.first)];
        if (r > 0.0) {
          res.emplace_back(kv.first, r);
          rsum += r;
        }
      }
      int32_t chosen = p.items.empty() ? 0 : p.items[0].first;
      if (rsum > 0.0) {
        const double target = sample_uniform(s64 ^ kSaltResidual, st64 + a) * rsum;
        double run = 0.0;
        chosen = res.back().first;
        for (const auto& kv : res) {
          run += kv.second;
          if (target < run) {
            chosen = kv.first;
            break;
          }
        }
      }
      out_accepted_and_next[a] = chosen;
      return a;
    }

    const SparseRowDist p_bonus =
        build_row_dist(verify_logits + static_cast<size_t>(K) * static_cast<size_t>(V), V, temp, top_k, top_p, min_p);
    out_accepted_and_next[K] = draw_from_dist(p_bonus, s64, st64 + K);
    return K;
  } catch (...) {
    return -1;
  }
}

INK2_API int ink2_accept_tokens_sparse(int* out_accepted_and_next, const int* draft_tokens, int K, int V,
                                       const float* verify_logits, const int* draft_cand_ids,
                                       const float* draft_cand_probs, int K_sel,
                                       const int* verify_argmax, float temp, int top_k, float top_p,
                                       float min_p, unsigned long long seed, long long step) {
  try {
    const uint64_t s64 = static_cast<uint64_t>(seed);
    const int64_t st64 = static_cast<int64_t>(step);
    const bool unfiltered = (top_k <= 0 && (top_p <= 0.0f || top_p >= 1.0f) && min_p <= 0.0f);
    if (K <= 0) {
      if (out_accepted_and_next) {
        if (temp <= 0.0f || top_k == 1) {
          if (!verify_argmax) return -1;
          out_accepted_and_next[0] = verify_argmax[0];
        } else if (unfiltered) {
          out_accepted_and_next[0] = sample_row_unfiltered_cpu(verify_logits, V, temp, s64, st64);
        } else {
          out_accepted_and_next[0] =
              draw_from_dist(build_row_dist(verify_logits, V, temp, top_k, top_p, min_p), s64, st64);
        }
      }
      return 0;
    }

    if (temp <= 0.0f || top_k == 1) {
      return ink2_accept_tokens(out_accepted_and_next, draft_tokens, K, V, verify_logits, nullptr,
                                verify_argmax, temp, top_k, top_p, min_p, seed, step);
    }

    if (!out_accepted_and_next || !draft_tokens || !verify_logits || !draft_cand_ids || !draft_cand_probs ||
        V <= 0 || K_sel <= 0) {
      return -1;
    }

    auto q_prob = [&](int a, int32_t tok) -> double {
      double s = 0.0;
      const int* ids = draft_cand_ids + static_cast<size_t>(a) * static_cast<size_t>(K_sel);
      const float* ps = draft_cand_probs + static_cast<size_t>(a) * static_cast<size_t>(K_sel);
      for (int j = 0; j < K_sel; ++j) {
        if (ids[j] == tok) s += double(ps[j]);
      }
      return s;
    };

    if (unfiltered) {
      int a = 0;
      for (; a < K; ++a) {
        const int32_t dt = static_cast<int32_t>(draft_tokens[a]);
        const float* row = verify_logits + static_cast<size_t>(a) * static_cast<size_t>(V);
        double max_l = 0.0, tot = 0.0;
        int32_t argmax_id = 0;
        compute_row_softmax_stats_cpu(row, V, temp, max_l, argmax_id, tot);
        const double inv = (tot > 0.0) ? (1.0 / tot) : 0.0;
        double pa = 0.0;
        if (dt >= 0 && dt < V && std::isfinite(row[dt])) {
          pa = std::exp((double(row[dt]) - max_l) / double(temp)) * inv;
        }
        const double qa = q_prob(a, dt);
        const double u_acc = sample_uniform(s64 ^ kSaltAccept, st64 + a);
        if (qa > 0.0 && u_acc * qa < pa) {
          out_accepted_and_next[a] = dt;
          continue;
        }
        std::vector<double> r(static_cast<size_t>(V), 0.0);
        for (int i = 0; i < V; ++i) {
          const float v = row[i];
          if (std::isfinite(v)) r[static_cast<size_t>(i)] = std::exp((double(v) - max_l) / double(temp)) * inv;
        }
        const int* ids = draft_cand_ids + static_cast<size_t>(a) * static_cast<size_t>(K_sel);
        const float* ps = draft_cand_probs + static_cast<size_t>(a) * static_cast<size_t>(K_sel);
        for (int j = 0; j < K_sel; ++j) {
          const int32_t cid = static_cast<int32_t>(ids[j]);
          const float cp = ps[j];
          if (cid >= 0 && cid < V && std::isfinite(cp) && cp > 0.0f) {
            r[static_cast<size_t>(cid)] -= double(cp);
          }
        }
        double rsum = 0.0;
        int32_t last_valid = argmax_id;
        for (int i = 0; i < V; ++i) {
          if (r[static_cast<size_t>(i)] > 0.0) {
            rsum += r[static_cast<size_t>(i)];
            last_valid = int32_t(i);
          } else {
            r[static_cast<size_t>(i)] = 0.0;
          }
        }
        int32_t chosen = argmax_id;
        if (rsum > 0.0) {
          const double target = sample_uniform(s64 ^ kSaltResidual, st64 + a) * rsum;
          double run = 0.0;
          chosen = last_valid;
          for (int i = 0; i < V; ++i) {
            if (r[static_cast<size_t>(i)] > 0.0) {
              run += r[static_cast<size_t>(i)];
              if (target < run) {
                chosen = int32_t(i);
                break;
              }
            }
          }
        }
        out_accepted_and_next[a] = chosen;
        return a;
      }
      out_accepted_and_next[K] = sample_row_unfiltered_cpu(
          verify_logits + static_cast<size_t>(K) * static_cast<size_t>(V), V, temp, s64, st64 + K);
      return K;
    }

    int a = 0;
    for (; a < K; ++a) {
      const int32_t dt = static_cast<int32_t>(draft_tokens[a]);
      const SparseRowDist p =
          build_row_dist(verify_logits + static_cast<size_t>(a) * static_cast<size_t>(V), V, temp, top_k, top_p, min_p);
      const double pa = p.prob(dt);
      const double qa = q_prob(a, dt);
      const double u_acc = sample_uniform(s64 ^ kSaltAccept, st64 + a);
      if (qa > 0.0 && u_acc * qa < pa) {
        out_accepted_and_next[a] = dt;
        continue;
      }
      std::vector<std::pair<int32_t, double>> res;
      res.reserve(p.items.size());
      double rsum = 0.0;
      for (const auto& kv : p.items) {
        const double r = kv.second - q_prob(a, kv.first);
        if (r > 0.0) {
          res.emplace_back(kv.first, r);
          rsum += r;
        }
      }
      int32_t chosen = p.items.empty() ? 0 : p.items[0].first;
      if (rsum > 0.0) {
        const double target = sample_uniform(s64 ^ kSaltResidual, st64 + a) * rsum;
        double run = 0.0;
        chosen = res.back().first;
        for (const auto& kv : res) {
          run += kv.second;
          if (target < run) {
            chosen = kv.first;
            break;
          }
        }
      }
      out_accepted_and_next[a] = chosen;
      return a;
    }

    const SparseRowDist p_bonus =
        build_row_dist(verify_logits + static_cast<size_t>(K) * static_cast<size_t>(V), V, temp, top_k, top_p, min_p);
    out_accepted_and_next[K] = draw_from_dist(p_bonus, s64, st64 + K);
    return K;
  } catch (...) {
    return -1;
  }
}
