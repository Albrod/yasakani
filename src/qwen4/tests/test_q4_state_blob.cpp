// SPDX-License-Identifier: Apache-2.0
// Host-only tests of the saved conversation state blob of the Qwen4 engine (q4_state_blob.hpp): CRC32C, the header, the
// payload size and the checks state_restore runs before it writes anything.  No CUDA: c++ -std=c++17 -O2 -I src/qwen4.
#include "q4_state_blob.hpp"

#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace yskn_q4;

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)

static Q4StateConfig cfg_p2(bool rotg4 = true, bool draft = true) {
  Q4StateConfig c{};
  c.n_gdn = 30; c.n_qsa = 10; c.H = 2048; c.V = 248320; c.max_ctx = 32768;
  c.kv_rotg4 = rotg4 ? 1 : 0; c.ple_mode = 1; c.has_ple_conv = 1; c.has_draft = draft ? 1 : 0; c.tap_mode = 4;
  return c;
}

// the payload written by hand from the buffers of engine_qwen4.cpp (constructor) and q4_dflash2.cu (init)
static uint64_t by_hand(const Q4StateConfig& c, uint64_t P) {
  uint64_t n = uint64_t(c.n_gdn) * 32 * 128 * 128 * 4 + uint64_t(c.n_gdn) * 8192 * 3 * 4;   // GDN S + conv
  if (c.has_ple_conv) n += 8192 * 9 * 4;                                                     // PLE conv
  n += 2 * 4;                                                                                // PLE ctx2 (device)
  uint64_t q = 0;
  if (c.kv_rotg4) q += 2 /*heads*/ * 2 /*K,V*/ * P * (128 + 8) + 2 * (2 * 16 * 256 * 2) + 2 * (2 * 512 * 256 * 2) + 512 * 4;
  else q += 2 * 2 * P * 256 * 2;
  q += (P / 4) * (128 + 4) + 128 * 4 + 4 + 4;                                                // indexer + tail
  n += uint64_t(c.n_qsa) * q;
  if (c.has_draft) n += 5 * 2 * (2 * 2048 * 128 * 2);                                        // DFlash2 rings
  n += uint64_t(c.V) * 4;                                                                    // logits
  return n;
}

static std::vector<uint8_t> make_blob(const Q4StateConfig& c, uint64_t inst, int32_t pos, uint32_t seed = 1) {
  const uint64_t pay = q4_state_payload_bytes(c, pos);
  std::vector<uint8_t> b(sizeof(Q4StateHeader) + pay);
  std::mt19937 rng(seed);
  for (size_t i = sizeof(Q4StateHeader); i < b.size(); ++i) b[i] = uint8_t(rng());
  const uint32_t crc = q4_crc32c(0, b.data() + sizeof(Q4StateHeader), pay);
  Q4StateHeader h = q4_state_make_header(c, inst, pos, 0, pos, 248044, 1234, crc);
  std::memcpy(b.data(), &h, sizeof h);
  return b;
}

static bool refused(const std::vector<uint8_t>& b, const Q4StateConfig& c, uint64_t inst, const char* what) {
  std::string why;
  Q4StateHeader h{};
  const bool ok = q4_state_check(b.data(), b.size(), c, inst, &h, &why);
  if (ok) std::printf("  not refused: %s\n", what);
  else if (why.empty()) std::printf("  refused without a reason: %s\n", what);
  return !ok && !why.empty();
}

int main() {
  // ---- CRC32C (Castagnoli): check value of the catalogue, empty input, chaining, and the two code paths agree ----
  CHECK(q4_crc32c(0, "123456789", 9) == 0xE3069283u);
  CHECK(q4_crc32c(0, "", 0) == 0u);
  {
    const char* s = "123456789";
    CHECK(q4_crc32c(q4_crc32c(0, s, 4), s + 4, 5) == 0xE3069283u);
    std::vector<uint8_t> buf(1 << 20 | 13);
    std::mt19937 rng(7);
    for (auto& x : buf) x = uint8_t(rng());
    for (size_t off : {0u, 1u, 3u, 7u}) {
      const size_t len = buf.size() - off - 5;
      CHECK(q4_crc32c_sw(0, buf.data() + off, len) == q4_crc32c(0, buf.data() + off, len));
    }
  }
  // ---- header: fixed layout, magic bytes on disk ----
  CHECK(sizeof(Q4StateHeader) == 104);
  {
    auto b = make_blob(cfg_p2(), 42, 1024);
    CHECK(std::memcmp(b.data(), "YQ4S", 4) == 0);
    Q4StateHeader h{};
    std::string why;
    CHECK(q4_state_check(b.data(), b.size(), cfg_p2(), 42, &h, &why));
    CHECK(why.empty());
    CHECK(h.pos == 1024 && h.draft_kv_pos == 1024 && h.ple_ctx2_0 == 248044 && h.ple_ctx2_1 == 1234);
    CHECK(h.total_bytes == b.size() && h.header_bytes == sizeof(Q4StateHeader));
  }
  // ---- payload size: the buffers by hand, both KV modes, with and without drafter, P not multiple of 4 ----
  for (bool rot : {true, false})
    for (bool dr : {true, false})
      for (int P : {1, 3, 1024, 4099, 32768}) CHECK(q4_state_payload_bytes(cfg_p2(rot, dr), P) == by_hand(cfg_p2(rot, dr), P));
  CHECK(q4_state_payload_bytes(cfg_p2(), 32768) == 277548120ull);  // 264.7 MiB: P2 at 32K with drafter
  // ---- refusals: every one before anything is written ----
  {
    const Q4StateConfig c = cfg_p2();
    const auto good = make_blob(c, 42, 4099);
    auto b = good; b[0] ^= 1;                                CHECK(refused(b, c, 42, "magic"));
    b = good; b[4] ^= 1;                                     CHECK(refused(b, c, 42, "version"));
    b = good; b[8] ^= 1;                                     CHECK(refused(b, c, 42, "header bytes"));
    b = good; b.pop_back();                                  CHECK(refused(b, c, 42, "short blob"));
    b = good; b.push_back(0);                                CHECK(refused(b, c, 42, "long blob"));
    CHECK(refused(good, c, 43, "another load"));
    for (int k = 0; k < 9; ++k) {
      Q4StateConfig o = c;
      int32_t* f[] = {&o.n_gdn, &o.n_qsa, &o.H, &o.V, &o.max_ctx, &o.kv_rotg4, &o.ple_mode, &o.has_draft, &o.tap_mode};
      *f[k] ^= 1;
      CHECK(refused(good, o, 42, "other engine settings"));
    }
    b = good; b[sizeof(Q4StateHeader) + 12345] ^= 0x10;     CHECK(refused(b, c, 42, "payload bit"));
    b = good; b[b.size() - 1] ^= 0x80;                       CHECK(refused(b, c, 42, "last payload byte"));
    // a header field changed with its header CRC recomputed is still refused by the field checks, not only by the CRC
    auto patch = [&](void (*edit)(Q4StateHeader&)) {
      auto x = good; Q4StateHeader h; std::memcpy(&h, x.data(), sizeof h); edit(h);
      h.crc_header = 0; h.crc_header = q4_crc32c(0, &h, sizeof h);
      std::memcpy(x.data(), &h, sizeof h); return x; };
    CHECK(refused(patch([](Q4StateHeader& h) { h.pos = 0; }), c, 42, "pos 0"));
    CHECK(refused(patch([](Q4StateHeader& h) { h.pos = 40000; }), c, 42, "pos > max_ctx"));
    CHECK(refused(patch([](Q4StateHeader& h) { h.rope_delta = 3; }), c, 42, "multimodal rope delta"));
    CHECK(refused(patch([](Q4StateHeader& h) { h.draft_kv_pos = 5000; }), c, 42, "drafter ahead of the target"));
    CHECK(refused(patch([](Q4StateHeader& h) { h.draft_kv_pos = -1; }), c, 42, "drafter position < 0"));
    CHECK(refused(patch([](Q4StateHeader& h) { h.ple_ctx2_1 = 248320; }), c, 42, "PLE context token out of the vocabulary"));
    CHECK(refused(patch([](Q4StateHeader& h) { h.reserved0 = 1; }), c, 42, "reserved field"));
    // a header field that passes every other check (drafter position 4099 -> 4098) changed without its CRC
    b = good; b[offsetof(Q4StateHeader, draft_kv_pos)] ^= 1; CHECK(refused(b, c, 42, "header field without its CRC"));
    // a position past max_ctx in a blob of the right size for it (small engine, so the blob is small)
    {
      Q4StateConfig s = c; s.max_ctx = 8; s.n_gdn = 1; s.n_qsa = 1; s.has_draft = 0;
      CHECK(!refused(make_blob(s, 42, 8), s, 42, "pos == max_ctx"));
      CHECK(refused(make_blob(s, 42, 9), s, 42, "pos > max_ctx"));
    }
    std::string why;
    CHECK(!q4_state_check(nullptr, 0, c, 42, nullptr, &why) && !why.empty());
    CHECK(!q4_state_check(good.data(), 50, c, 42, nullptr, &why));
  }
  // ---- CRC cost (measured, not asserted): the blob of P2 at 32K with drafter ----
  {
    std::vector<uint8_t> big(size_t(q4_state_payload_bytes(cfg_p2(), 32768)), 0x5a);
    for (int pass = 0; pass < 2; ++pass) {
      const auto t0 = std::chrono::steady_clock::now();
      volatile uint32_t c1 = q4_crc32c(0, big.data(), big.size());
      const auto t1 = std::chrono::steady_clock::now();
      volatile uint32_t c2 = q4_crc32c_sw(0, big.data(), big.size());
      const auto t2 = std::chrono::steady_clock::now();
      (void)c1; (void)c2;
      std::printf("crc32c %.1f MiB: dispatch %.1f ms (%s), software %.1f ms\n", big.size() / 1048576.0,
                  std::chrono::duration<double, std::milli>(t1 - t0).count(), q4_crc32c_hw_available() ? "hw" : "sw",
                  std::chrono::duration<double, std::milli>(t2 - t1).count());
    }
  }
  std::printf(g_fail ? "FAILED %d\n" : "ALL OK\n", g_fail);
  return g_fail ? 1 : 0;
}
