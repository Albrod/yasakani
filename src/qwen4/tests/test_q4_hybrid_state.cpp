// SPDX-License-Identifier: Apache-2.0
// Host-only tests of the saved state of the hybrid lookup controller (HybridSpecController::save_host_state /
// load_host_state), the host part of the saved conversation state.  No CUDA:
//   c++ -std=c++17 -O2 -DYSKN_Q4_HYBRID_LOOKUP_ONLY -I src/qwen4 src/qwen4/tests/test_q4_hybrid_state.cpp
#include "engine_qwen4.hpp"

#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace yskn_q4;

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)

static std::vector<uint8_t> saved(const HybridSpecController& h, int pos) {
  std::vector<uint8_t> b(h.host_state_bytes(pos));
  CHECK(h.save_host_state(b.data(), b.size(), pos));
  return b;
}

// A token stream with verbatim repetition (so that lookup hits) and some noise.
struct Script {
  std::mt19937 rng;
  std::vector<int32_t> base;
  explicit Script(uint32_t seed) : rng(seed) {
    for (int i = 0; i < 997; ++i) base.push_back(int32_t(rng() % 50000));
  }
  int32_t tok(int i) { return (rng() % 11 == 0) ? int32_t(rng() % 50000) : base[size_t(i) % base.size()]; }
};

// One round of the controller as decode_speculative_round drives it; returns a digest of what it decided.
static std::string round(HybridSpecController& h, Script& s, int& pos) {
  int32_t c[7] = {};
  HybridProposal p{};
  const bool used = h.try_propose(s.tok(pos), 7, c, p);
  const int acc = int(s.rng() % 8);
  if (used) h.observe_lookup_result(p, p.n_cand, acc > p.n_cand ? p.n_cand : acc);
  else h.observe_dflash_result(7, acc);
  const int n_commit = 1 + (acc > 6 ? 6 : acc);
  std::vector<int32_t> ids;
  for (int k = 0; k < n_commit; ++k) ids.push_back(s.tok(pos + k));
  h.append_tokens(ids.data(), n_commit);
  pos += n_commit;
  std::string d = std::to_string(used) + ":" + std::to_string(p.n_cand) + ":" + std::to_string(p.match_pos) + ":" +
                  std::to_string(p.pattern_key);
  for (int k = 0; k < p.n_cand; ++k) d += "," + std::to_string(c[k]);
  return d;
}

static void feed(HybridSpecController& h, Script& s, int& pos, int n) {
  std::vector<int32_t> ids;
  for (int i = 0; i < n; ++i) ids.push_back(s.tok(pos + i));
  h.append_tokens(ids.data(), n);
  pos += n;
}

// Save at `pos`, load into a fresh controller, then both continue the same script: every decision, the tables and the
// bytes saved afterwards are equal.
static void check_round_trip(HybridSpecController& a, int pos, uint32_t seed, const char* what) {
  const std::vector<uint8_t> blob = saved(a, pos);
  HybridSpecController b;
  b.configure(a.enabled(), a.min_cand(), a.min_ngram(), false, a.min_hist());
  std::string why;
  const bool ok = b.load_host_state(blob.data(), blob.size(), pos, &why);
  if (!ok) std::printf("  %s: %s\n", what, why.c_str());
  CHECK(ok);
  CHECK(saved(b, pos) == blob);
  CHECK(b.tables_digest() == a.tables_digest());
  Script sa(seed), sb(seed);
  int pa = pos, pb = pos, diff = 0;
  for (int r = 0; r < 400; ++r) diff += round(a, sa, pa) != round(b, sb, pb);
  CHECK(diff == 0);
  CHECK(pa == pb);
  CHECK(b.tables_digest() == a.tables_digest());
  CHECK(saved(a, pa) == saved(b, pb));
}

static void test_round_trip() {
  for (int len : {1, 383, 384, 2047, 2049, 4100, 20000}) {  // across the growth 4096 -> 8192 -> ... buckets
    HybridSpecController a;
    a.configure(true, 3, 3, false, 0);
    Script s(1234 + len);
    int pos = 0;
    feed(a, s, pos, len);
    for (int r = 0; r < 150; ++r) round(a, s, pos);  // non-zero stats, guards, cooldown
    check_round_trip(a, pos, 77 + len, "grown");
  }
  {  // truncate far below the growth threshold, then a different branch
    HybridSpecController a;
    a.configure(true, 3, 3, false, 0);
    Script s(9);
    int pos = 0;
    feed(a, s, pos, 9000);
    for (int r = 0; r < 50; ++r) round(a, s, pos);
    a.truncate(1500);
    pos = 1500;
    Script t(10);
    feed(a, t, pos, 300);
    check_round_trip(a, pos, 11, "truncated");
  }
  {  // defaults of the engine (min_hist 384, min_n 5)
    HybridSpecController a;
    a.configure(true);
    Script s(5);
    int pos = 0;
    feed(a, s, pos, 3000);
    for (int r = 0; r < 200; ++r) round(a, s, pos);
    check_round_trip(a, pos, 6, "defaults");
  }
}

static void test_disabled() {
  HybridSpecController a;
  a.configure(false);
  Script s(3);
  int pos = 0;
  feed(a, s, pos, 5000);
  for (int r = 0; r < 20; ++r) round(a, s, pos);
  CHECK(a.history_size() == 0);
  CHECK(a.host_state_bytes(pos) == a.host_state_bytes(1));  // no history saved
  check_round_trip(a, pos, 4, "disabled");
}

static void test_inconsistent_save_refused() {
  HybridSpecController a;
  a.configure(true, 3, 3, false, 0);
  Script s(8);
  int pos = 0;
  feed(a, s, pos, 100);
  std::vector<uint8_t> b(a.host_state_bytes(pos) + 400);
  CHECK(!a.save_host_state(b.data(), b.size(), pos + 1));     // history != position
  CHECK(!a.save_host_state(b.data(), a.host_state_bytes(pos) - 1, pos));  // buffer too small
}

static bool refused(const std::vector<uint8_t>& blob, int pos, const HybridSpecController& cfg, const char* what) {
  HybridSpecController live;
  live.configure(cfg.enabled(), cfg.min_cand(), cfg.min_ngram(), false, cfg.min_hist());
  Script s(21);
  int lp = 0;
  feed(live, s, lp, 700);
  for (int r = 0; r < 30; ++r) round(live, s, lp);
  const std::vector<uint8_t> before = saved(live, lp);
  const uint64_t dig = live.tables_digest();
  std::string why;
  const bool ok = live.load_host_state(blob.data(), blob.size(), pos, &why);
  const bool untouched = saved(live, lp) == before && live.tables_digest() == dig;
  if (ok || !untouched || why.empty()) std::printf("  not refused cleanly: %s (%s)\n", what, why.c_str());
  return !ok && untouched && !why.empty();
}

static void test_rejections() {
  HybridSpecController a;
  a.configure(true, 3, 3, false, 0);
  Script s(31);
  int pos = 0;
  feed(a, s, pos, 5000);
  for (int r = 0; r < 60; ++r) round(a, s, pos);
  const std::vector<uint8_t> good = saved(a, pos);
  const size_t at = HybridSpecController::kHostFixedBytes;
  auto mod = [&](size_t off, uint8_t x) { std::vector<uint8_t> b = good; b[off] ^= x; return b; };
  auto put32 = [&](size_t off, uint32_t v) { std::vector<uint8_t> b = good; std::memcpy(&b[off], &v, 4); return b; };
  CHECK(refused(std::vector<uint8_t>(good.begin(), good.end() - 1), pos, a, "short"));
  { std::vector<uint8_t> b = good; b.push_back(0); CHECK(refused(b, pos, a, "trailing byte")); }
  CHECK(refused(good, pos + 1, a, "other position"));
  CHECK(refused(mod(0, 1), pos, a, "magic"));
  CHECK(refused(put32(HybridSpecController::kOffEnabled, 0), pos, a, "enabled differs"));
  CHECK(refused(put32(HybridSpecController::kOffMinCand, 4), pos, a, "min_cand differs"));
  CHECK(refused(put32(HybridSpecController::kOffMinNgram, 4), pos, a, "min_ngram differs"));
  CHECK(refused(put32(HybridSpecController::kOffMinHist, 9), pos, a, "min_hist differs"));
  CHECK(refused(put32(HybridSpecController::kOffActiveMinN, 6), pos, a, "active_min_n out of range"));
  CHECK(refused(put32(HybridSpecController::kOffBuckets, 24576), pos, a, "buckets not a power of two"));
  CHECK(refused(put32(HybridSpecController::kOffBuckets, 2048), pos, a, "buckets below the minimum"));
  CHECK(refused(put32(HybridSpecController::kOffBuckets, 524288), pos, a, "buckets above the maximum"));
  CHECK(refused(put32(HybridSpecController::kOffBuckets, 4096), pos, a, "buckets too few for the history"));
  CHECK(refused(put32(HybridSpecController::kOffTokens, uint32_t(pos - 1)), pos, a, "token count != position"));
  CHECK(refused(put32(HybridSpecController::kOffCooldown, uint32_t(-1)), pos, a, "negative cooldown"));
  CHECK(at + size_t(pos) * 4 == good.size());
}

int main() {
  test_round_trip();
  test_disabled();
  test_inconsistent_save_refused();
  test_rejections();
  if (g_fail) { std::printf("%d FAILED\n", g_fail); return 1; }
  std::printf("ALL OK\n");
  return 0;
}
