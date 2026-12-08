// SPDX-License-Identifier: Apache-2.0
// Host-only tests of the saved conversation state blob of the Qwen4 engine (q4_state_blob.hpp): CRC32C, the header, the
// payload size and the checks state_restore runs before it writes anything.  No CUDA: c++ -std=c++17 -O2 -I src/qwen4.
#include "q4_state_blob.hpp"
#include "q4_utf8_path.hpp"

#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

using namespace yskn_q4;

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)

static Q4StateConfig cfg_p2(bool rotg4 = true, bool draft = true, bool hybrid = true) {
  Q4StateConfig c{};
  c.hybrid_on = hybrid ? 1 : 0;
  c.n_gdn = 30; c.n_qsa = 10; c.H = 2048; c.V = 248320; c.max_ctx = 32768;
  c.kv_rotg4 = rotg4 ? 1 : 0; c.ple_mode = 1; c.has_ple_conv = 1; c.has_draft = draft ? 1 : 0; c.tap_mode = 4;
  return c;
}

// Looped-Qwen4 with T passes: the counts are the totals (base layers + the slots of the T-1 extra passes over the core
// [12,28) = 12 GDN + 4 QSA per extra pass; engine_qwen4.cpp constructor), and the loop settings of the load.
static Q4StateConfig cfg_loop(int T, bool rotg4 = true, bool draft = true) {
  Q4StateConfig c = cfg_p2(rotg4, draft);
  c.n_gdn += 12 * (T - 1);
  c.n_qsa += 4 * (T - 1);
  c.loop_passes = T;
  if (T > 1) { c.loop_core_start = 12; c.loop_core_end = 28; c.loop_think_only = 1; c.loop_omega_bits = 0; }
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
  if (c.loop_passes > 1) n += 4;                                                             // <think> flag
  n += uint64_t(c.V) * 4;                                                                    // logits
  return n;
}

// the host section: the hybrid lookup controller (engine_qwen4.hpp, HybridSpecController::save_host_state)
static uint64_t host_by_hand(const Q4StateConfig& c, uint64_t P) { return 744 + (c.hybrid_on ? 4 * P : 0); }

static std::vector<uint8_t> make_blob(const Q4StateConfig& c, uint64_t inst, int32_t pos, uint32_t seed = 1) {
  const uint64_t pay = q4_state_payload_bytes(c, pos) + q4_state_host_bytes(c, pos);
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
  CHECK(sizeof(Q4StateHeader) == 136);
  {
    auto b = make_blob(cfg_p2(), 42, 1024);
    CHECK(std::memcmp(b.data(), "YQ4S", 4) == 0);
    Q4StateHeader h{};
    std::string why;
    CHECK(q4_state_check(b.data(), b.size(), cfg_p2(), 42, &h, &why));
    CHECK(why.empty());
    CHECK(h.pos == 1024 && h.draft_kv_pos == 1024 && h.ple_ctx2_0 == 248044 && h.ple_ctx2_1 == 1234);
    CHECK(h.total_bytes == b.size() && h.header_bytes == sizeof(Q4StateHeader));
    CHECK(h.version == 3 && kQ4StateVersion == 3);
    CHECK(h.loop_passes == 1 && h.loop_core_start == 0 && h.loop_core_end == 0 && h.loop_think_only == 0 &&
          h.loop_omega_bits == 0 && h.reserved2 == 0);
    CHECK(h.host_bytes == 744 + 4 * 1024);
    CHECK(b.size() == q4_state_blob_bytes(cfg_p2(), 1024));
    // the host section is the last host_bytes of the blob, after the device payload
    CHECK(q4_state_host_offset(h) == sizeof(Q4StateHeader) + q4_state_payload_bytes(cfg_p2(), 1024));
    CHECK(q4_state_host_offset(h) + h.host_bytes == b.size());
  }
  // ---- payload size: the buffers by hand, both KV modes, with and without drafter, P not multiple of 4 ----
  for (bool rot : {true, false})
    for (bool dr : {true, false})
      for (int P : {1, 3, 1024, 4099, 32768}) CHECK(q4_state_payload_bytes(cfg_p2(rot, dr), P) == by_hand(cfg_p2(rot, dr), P));
  CHECK(q4_state_payload_bytes(cfg_p2(), 32768) == 277548120ull);  // 264.7 MiB: P2 at 32K with drafter
  for (bool hy : {true, false})
    for (int P : {1, 3, 1024, 32768}) {
      CHECK(q4_state_host_bytes(cfg_p2(true, true, hy), P) == host_by_hand(cfg_p2(true, true, hy), P));
      CHECK(q4_state_blob_bytes(cfg_p2(true, true, hy), P) ==
            sizeof(Q4StateHeader) + by_hand(cfg_p2(true, true, hy), P) + host_by_hand(cfg_p2(true, true, hy), P));
    }
  CHECK(q4_state_blob_bytes(cfg_p2(), 32768) == 136ull + 277548120ull + 744ull + 4ull * 32768);
  // ---- v3, Looped-Qwen4: the extra-pass slots (12 GDN + 4 QSA per extra pass, core [12,28)) and the <think> flag ----
  for (int T : {2, 3, 8})
    for (bool rot : {true, false})
      for (bool dr : {true, false})
        for (int P : {1, 3, 1024, 4099, 32768})
          CHECK(q4_state_payload_bytes(cfg_loop(T, rot, dr), P) == by_hand(cfg_loop(T, rot, dr), P));
  // T=1 is the v2 payload, byte for byte (no flag, no slots)
  for (int P : {1, 4099, 32768}) CHECK(q4_state_payload_bytes(cfg_loop(1), P) == q4_state_payload_bytes(cfg_p2(), P));
  CHECK(q4_state_payload_bytes(cfg_loop(1), 32768) == 277548120ull);
  // one extra pass = 30,681,120 B fixed + 2,308 B per token (the engine planner) + the 4 B flag, P multiple of 4
  for (int P : {1024, 32768})
    CHECK(q4_state_payload_bytes(cfg_loop(2), P) - q4_state_payload_bytes(cfg_loop(1), P) == 30681120ull + 2308ull * P + 4);
  CHECK(q4_state_payload_bytes(cfg_loop(3), 32768) - q4_state_payload_bytes(cfg_loop(2), 32768) == 30681120ull + 2308ull * 32768);
  // the biggest engine (T=8, 1M context, full) in 64 bits: no overflow
  {
    Q4StateConfig big = cfg_loop(8); big.max_ctx = 1048576;
    CHECK(q4_state_payload_bytes(big, 1048576) == by_hand(big, 1048576));
    CHECK(q4_state_payload_bytes(big, 1048576) > (1ull << 32));
  }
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
    for (int k = 0; k < 10; ++k) {
      Q4StateConfig o = c;
      int32_t* f[] = {&o.n_gdn, &o.n_qsa, &o.H, &o.V, &o.max_ctx, &o.kv_rotg4, &o.ple_mode, &o.has_draft, &o.tap_mode,
                      &o.hybrid_on};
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
    CHECK(refused(patch([](Q4StateHeader& h) { h.reserved2 = 1; }), c, 42, "reserved field"));
    CHECK(refused(patch([](Q4StateHeader& h) { h.steer_hash = 1ULL << 32; }), c, 42, "unexpected steer_hash when unsteered"));
    // v2: a v1 blob (no host section) is refused by its version, before anything else is read
    {
      std::string why;
      const auto v1 = patch([](Q4StateHeader& h) { h.version = 1; });
      CHECK(refused(v1, c, 42, "version 1"));
      CHECK(!q4_state_check(v1.data(), v1.size(), c, 42, nullptr, &why) && why.find("version 1") != std::string::npos);
    }
    CHECK(refused(patch([](Q4StateHeader& h) { h.host_bytes += 4; }), c, 42, "host section size + 4"));
    CHECK(refused(patch([](Q4StateHeader& h) { h.host_bytes = 0; }), c, 42, "no host section"));
    // a host section of the size the header says, but the header size claims a blob without it
    CHECK(refused(patch([](Q4StateHeader& h) { h.total_bytes -= h.host_bytes; }), c, 42, "total without the host section"));
    b = good; b[q4_state_host_offset(*reinterpret_cast<const Q4StateHeader*>(good.data())) + 5] ^= 1;
    CHECK(refused(b, c, 42, "host section bit (CRC)"));
    b = good; b[b.size() - 744 - 4 * 4099] ^= 0x01;           CHECK(refused(b, c, 42, "first byte of the host section"));
    // a blob saved with the lookup off is refused by an engine with it on, and the other way round
    {
      Q4StateConfig off = c; off.hybrid_on = 0;
      const auto boff = make_blob(off, 42, 4099);
      CHECK(!refused(boff, off, 42, "lookup off, engine off"));
      CHECK(refused(boff, c, 42, "lookup off, engine on"));
      CHECK(refused(good, off, 42, "lookup on, engine off"));
      // refused as other settings (the reason the caller sees), not only by the size of the host section
      std::string why;
      CHECK(!q4_state_check(boff.data(), boff.size(), c, 42, nullptr, &why) && why.find("settings") != std::string::npos);
      CHECK(!q4_state_check(good.data(), good.size(), off, 42, nullptr, &why) && why.find("settings") != std::string::npos);
      CHECK(boff.size() + 4 * 4099 == good.size());
    }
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
  // ---- v3 refusals: a v2 blob, and the loop settings of the load ----
  {
    const Q4StateConfig c = cfg_loop(3);
    const auto good = make_blob(c, 42, 4099);
    CHECK(!refused(good, c, 42, "loop T=3 into the same engine"));
    auto patch = [&](void (*edit)(Q4StateHeader&)) {
      auto x = good; Q4StateHeader h; std::memcpy(&h, x.data(), sizeof h); edit(h);
      h.crc_header = 0; h.crc_header = q4_crc32c(0, &h, sizeof h);
      std::memcpy(x.data(), &h, sizeof h); return x; };
    {
      std::string why;
      const auto v2 = patch([](Q4StateHeader& h) { h.version = 2; });
      CHECK(refused(v2, c, 42, "version 2"));
      CHECK(!q4_state_check(v2.data(), v2.size(), c, 42, nullptr, &why) && why.find("version 2") != std::string::npos);
    }
    // each loop setting of the engine differs from the blob: refused as other settings
    for (int k = 0; k < 4; ++k) {
      Q4StateConfig o = c;
      int32_t* f[] = {&o.loop_passes, &o.loop_core_start, &o.loop_core_end, &o.loop_think_only};
      *f[k] ^= 1;
      std::string why;
      CHECK(refused(good, o, 42, "other loop settings"));
      CHECK(!q4_state_check(good.data(), good.size(), o, 42, nullptr, &why) && why.find("settings") != std::string::npos);
    }
    // omega is the one loop setting that changes after the load (yskn_q4_set_loop_omega): its own reason
    {
      Q4StateConfig o = c;
      const float w = 0.25f;
      std::memcpy(&o.loop_omega_bits, &w, 4);
      std::string why;
      CHECK(refused(good, o, 42, "another loop omega"));
      CHECK(!q4_state_check(good.data(), good.size(), o, 42, nullptr, &why) && why.find("omega") != std::string::npos);
      // -0.0 and +0.0 are different bits: refused too (the engine compares the setting it continues with)
      Q4StateConfig nz = c; nz.loop_omega_bits = int32_t(0x80000000u);
      CHECK(refused(good, nz, 42, "omega -0.0"));
      // a blob saved with omega 0.25 carries it: the engine at 0.25 takes it, the one at 0 does not
      const auto b25 = make_blob(o, 42, 4099);
      Q4StateHeader h25; std::memcpy(&h25, b25.data(), sizeof h25);
      CHECK(h25.loop_omega_bits == o.loop_omega_bits);
      CHECK(!refused(b25, o, 42, "omega 0.25 into omega 0.25"));
      CHECK(refused(b25, c, 42, "omega 0.25 into omega 0"));
    }
    CHECK(refused(patch([](Q4StateHeader& h) { h.reserved2 = 1; }), c, 42, "reserved2"));
    // a T=1 engine never takes a loop blob, nor the other way round
    CHECK(refused(good, cfg_loop(1), 42, "loop blob into a T=1 engine"));
    CHECK(refused(make_blob(cfg_loop(1), 42, 4099), c, 42, "T=1 blob into a loop engine"));
    // header sanity, with the engine claiming the same values (a damaged engine side must not let them through)
    {
      Q4StateConfig s = c; s.loop_passes = 9;
      CHECK(refused(make_blob(s, 42, 64), s, 42, "loop_passes > 8"));
      s = c; s.loop_passes = 0;
      CHECK(refused(make_blob(s, 42, 64), s, 42, "loop_passes 0"));
      s = c; s.loop_core_start = 28; s.loop_core_end = 12;
      CHECK(refused(make_blob(s, 42, 64), s, 42, "empty core"));
      s = c; s.loop_core_start = 12; s.loop_core_end = 12;
      CHECK(refused(make_blob(s, 42, 64), s, 42, "core of 0 layers"));
      s = cfg_loop(1); s.loop_core_end = 28;
      CHECK(refused(make_blob(s, 42, 64), s, 42, "T=1 with a core"));
      s = cfg_loop(1); s.loop_omega_bits = 1;
      CHECK(refused(make_blob(s, 42, 64), s, 42, "T=1 with an omega"));
    }
    // the <think> flag is the last 4 bytes of the device payload, right before the logits: a bit there is caught
    {
      Q4StateHeader h; std::memcpy(&h, good.data(), sizeof h);
      const size_t flag = sizeof(Q4StateHeader) + q4_state_payload_bytes(c, 4099) - size_t(c.V) * 4 - 4;
      auto b = good; b[flag] ^= 1;
      CHECK(refused(b, c, 42, "think flag bit"));
    }
  }
  // ---- Bug C-1: deterministic 64-bit FNV-1a steer_hash backward compatibility & mismatch refusal ----
  {
    // Canonical -0.0f == +0.0f and non-zero finalization
    const uint64_t h_pos0 = q4_fnv1a_f32(kQ4Fnv1aOffset, +0.0f);
    const uint64_t h_neg0 = q4_fnv1a_f32(kQ4Fnv1aOffset, -0.0f);
    CHECK(h_pos0 == h_neg0);
    CHECK(q4_finalize_nonzero_hash(0ULL) == 1ULL);

    Q4StateConfig c_base = cfg_p2();
    CHECK(c_base.steer_hash == 0ULL);
    const auto b_unsteered = make_blob(c_base, 42, 1024);
    Q4StateHeader hu{};
    std::memcpy(&hu, b_unsteered.data(), sizeof hu);
    CHECK(hu.steer_hash == 0ULL);

    Q4StateConfig c_st1 = c_base;
    c_st1.steer_hash = q4_finalize_nonzero_hash(q4_fnv1a_f32(q4_fnv1a_str(kQ4Fnv1aOffset, "pack_a.safetensors"), 0.75f));
    Q4StateConfig c_st2 = c_base;
    c_st2.steer_hash = q4_finalize_nonzero_hash(q4_fnv1a_f32(q4_fnv1a_str(kQ4Fnv1aOffset, "pack_a.safetensors"), 1.25f));
    CHECK(c_st1.steer_hash != 0ULL && c_st2.steer_hash != 0ULL && c_st1.steer_hash != c_st2.steer_hash);

    const auto b_st1 = make_blob(c_st1, 42, 1024);
    CHECK(!refused(b_st1, c_st1, 42, "matching steer_hash"));
    CHECK(refused(b_st1, c_base, 42, "steered blob into unsteered engine"));
    CHECK(refused(b_unsteered, c_st1, 42, "unsteered blob into steered engine"));
    CHECK(refused(b_st1, c_st2, 42, "different steer scale"));
    std::string why;
    CHECK(!q4_state_check(b_st1.data(), b_st1.size(), c_st2, 42, nullptr, &why) &&
          why.find("steering") != std::string::npos);
  }
  // ---- Lightweight 4-slot non-KV recurrent checkpoint ring (`q4_ckpt_device_bytes` & `q4_select_checkpoint_slot`) ----
  {
    const Q4StateConfig c = cfg_p2(/*rotg4=*/true, /*draft=*/true);
    // Exact compact non-KV device bytes: 88,476,760 B (84.38 MiB), independent of conversation length!
    CHECK(q4_ckpt_device_bytes(c) == 88476760ULL);
    CHECK(q4_ckpt_device_bytes(c) == by_hand(c, 0));
    CHECK(q4_ckpt_device_bytes(cfg_loop(2)) == by_hand(cfg_loop(2), 0));

    // Simulate 3 prompt-boundary ring slots (1000, 2400, 4800) + 1 rolling pre-commit slot (5056)
    Q4CheckpointSlotMeta slots[kQ4CkptTotalSlots];
    auto make_slot = [](int32_t pos, uint64_t ph, uint64_t sh = 0, int32_t lp = 1, int32_t om = 0) {
      Q4CheckpointSlotMeta m{};
      m.valid = true;
      m.pos = pos;
      m.draft_kv_pos = pos;
      m.steer_hash = sh;
      m.loop_passes = lp;
      m.loop_omega_bits = om;
      m.prefix_hash = ph;
      return m;
    };
    slots[0] = make_slot(1000, 0x1111ULL);
    slots[1] = make_slot(2400, 0x2222ULL);
    slots[2] = make_slot(4800, 0x3333ULL);
    slots[3] = make_slot(5056, 0x4444ULL);

    auto live_ph_ok = [](int32_t pos, uint64_t ph) {
      if (pos == 1000) return ph == 0x1111ULL;
      if (pos == 2400) return ph == 0x2222ULL;
      if (pos == 4800) return ph == 0x3333ULL;
      if (pos == 5056) return ph == 0x4444ULL;
      return false;
    };

    // 1. Exact prompt-boundary hit (e.g. `<think>...` stripped back to prompt end 4800): 0 replay tokens!
    CHECK(q4_select_checkpoint_slot(slots, 4, 4800, kQ4CkptMaxReplayTokens, 0, 5100, 0ULL, 1, 0, live_ph_ok) == 2);
    // 2. `<think>\n` matched 2 tokens past prompt end (4802): picks slot 2 (4800) for 2-token replay!
    CHECK(q4_select_checkpoint_slot(slots, 4, 4802, kQ4CkptMaxReplayTokens, 0, 5100, 0ULL, 1, 0, live_ph_ok) == 2);
    // 3. DFlash2 S9_ROLLBACK_SYNC mid-burst rewind to 5080: picks rolling slot 3 (5056) for 24-token replay!
    CHECK(q4_select_checkpoint_slot(slots, 4, 5080, kQ4CkptMaxReplayTokens, 0, 5100, 0ULL, 1, 0, live_ph_ok) == 3);
    // 4. OpenCode compaction.prune editing Turn 2 back to 2450: picks ring slot 1 (2400) for 50-token replay!
    CHECK(q4_select_checkpoint_slot(slots, 4, 2450, kQ4CkptMaxReplayTokens, 0, 5100, 0ULL, 1, 0, live_ph_ok) == 1);
    // 5. Cross-conversation switch sharing only 300-token system prompt (< oldest slot 1000): returns -1 -> ConvCache!
    CHECK(q4_select_checkpoint_slot(slots, 4, 300, kQ4CkptMaxReplayTokens, 0, 5100, 0ULL, 1, 0, live_ph_ok) == -1);
    // 6. Replay distance exceeding kQ4CkptMaxReplayTokens (4096): rejected (-1), exact boundary 1000+4096=5096 accepted!
    Q4CheckpointSlotMeta single = make_slot(1000, 0x1111ULL);
    CHECK(q4_select_checkpoint_slot(&single, 1, 5096, kQ4CkptMaxReplayTokens, 0, 6000, 0ULL, 1, 0, live_ph_ok) == 0);
    CHECK(q4_select_checkpoint_slot(&single, 1, 5097, kQ4CkptMaxReplayTokens, 0, 6000, 0ULL, 1, 0, live_ph_ok) == -1);
    // 7. Changing steer_hash or loop_omega_bits invalidates slots cleanly
    CHECK(q4_select_checkpoint_slot(slots, 4, 4800, kQ4CkptMaxReplayTokens, 0, 5100, 0x99ULL, 1, 0, live_ph_ok) == -1);
    CHECK(q4_select_checkpoint_slot(slots, 4, 4800, kQ4CkptMaxReplayTokens, 0, 5100, 0ULL, 1, 123, live_ph_ok) == -1);
    // 8. Overwritten branch prefix_hash mismatch rejects stale higher slot and falls back to valid ancestor slot
    slots[3].prefix_hash = 0xDEADULL;  // stale branch at 5056
    CHECK(q4_select_checkpoint_slot(slots, 4, 5080, kQ4CkptMaxReplayTokens, 0, 5100, 0ULL, 1, 0, live_ph_ok) == 2);
    // 9. History base pos guard (e.g. after state_restore with hybrid_on=0 at base_pos=4800)
    CHECK(q4_select_checkpoint_slot(slots, 4, 4800, kQ4CkptMaxReplayTokens, 4800, 4850, 0ULL, 1, 0, live_ph_ok) == 2);
    CHECK(q4_select_checkpoint_slot(slots, 4, 4820, kQ4CkptMaxReplayTokens, 4800, 4850, 0ULL, 1, 0, live_ph_ok) == 2);
    CHECK(q4_select_checkpoint_slot(slots, 4, 2410, kQ4CkptMaxReplayTokens, 4800, 4850, 0ULL, 1, 0, live_ph_ok) == -1);

    // 10. OpenCode `<think>\n` -> `<think></think>\n` boundary (`lcp = end_pos - 1` or `end_pos - 2` on Turn 2!):
    //     Public `prefill(N)` splits at `n_pre = q4_ckpt_prefill_split_pre(N) = N - 8` (`slot.pos = end_pos - 8`),
    //     so `lcp = end_pos - 1` hits `slot.pos = end_pos - 8` with `replay = 7 <= 4096` even on Turn 2!
    {
      const int32_t end_pos = 2048;
      const int32_t n_pre = q4_ckpt_prefill_split_pre(end_pos);
      CHECK(n_pre == end_pos - kQ4CkptPromptTailGuard);
      CHECK(end_pos - n_pre == 8);
      CHECK(q4_ckpt_prefill_split_pre(5) == 1);  // short prompt (N <= 8) still leaves slot at pos=1 < end_pos
      CHECK(q4_ckpt_prefill_split_pre(1) == 0);

      Q4CheckpointSlotMeta turn1_slots[kQ4CkptTotalSlots]{};
      turn1_slots[0] = make_slot(n_pre, 0xABCDULL);  // slot.pos == 2040 == end_pos - 8
      auto turn1_ph_ok = [n_pre](int32_t pos, uint64_t ph) { return pos == n_pre && ph == 0xABCDULL; };

      const int32_t lcp_minus1 = end_pos - 1;  // 2047 (`</think>` vs `\n` right after `<think>`)
      const int32_t lcp_minus2 = end_pos - 2;  // 2046 (`<think>` completely stripped)
      const int idx1 = q4_select_checkpoint_slot(
          turn1_slots, 4, lcp_minus1, kQ4CkptMaxReplayTokens, 0, end_pos + 64, 0ULL, 1, 0, turn1_ph_ok);
      const int idx2 = q4_select_checkpoint_slot(
          turn1_slots, 4, lcp_minus2, kQ4CkptMaxReplayTokens, 0, end_pos + 64, 0ULL, 1, 0, turn1_ph_ok);
      CHECK(idx1 == 0 && (lcp_minus1 - turn1_slots[idx1].pos) == 7);
      CHECK(idx2 == 0 && (lcp_minus2 - turn1_slots[idx2].pos) == 6);
    }
  }
  // ---- Bug C-15: UTF-8 Japanese / non-ASCII file path helper round-trip ----
  {
    namespace fs = std::filesystem;
    const fs::path base_tmp = fs::temp_directory_path();
    const std::string base_utf8 = yskn_q4_path::fs_path_to_utf8(base_tmp);
    // UTF-8 bytes for "yskn_q4_日本語パス検証_073"
    const std::string sub_utf8 =
        base_utf8 + "/yskn_q4_\xE6\x97\xA5\xE6\x9C\xAC\xE8\xAA\x9E\xE3\x83\x91\xE3\x82\xB9\xE6\xA4\x9C\xE8\xA8\xBC_073";
    const std::string file_utf8 = sub_utf8 + "/\xE3\x83\xA2\xE3\x83\x87\xE3\x83\xAB.safetensors";
    const fs::path dir_p = yskn_q4_path::fs_path_from_utf8(sub_utf8);
    const fs::path file_p = yskn_q4_path::fs_path_from_utf8(file_utf8);
    std::error_code ec;
    fs::create_directories(dir_p, ec);
    {
      std::ofstream ofs(file_p, std::ios::binary);
      CHECK(static_cast<bool>(ofs));
      ofs.write("YQ4UTF8!", 8);
    }
    std::FILE* fp = yskn_q4_path::fopen_rb(file_utf8);
    CHECK(fp != nullptr);
    if (fp) {
      char buf[9] = {};
      CHECK(std::fread(buf, 1, 8, fp) == 8);
      CHECK(std::memcmp(buf, "YQ4UTF8!", 8) == 0);
      std::fclose(fp);
    }
    const std::string rt_utf8 = yskn_q4_path::fs_path_to_utf8(file_p);
    CHECK(rt_utf8.find("\xE3\x83\xA2\xE3\x83\x87\xE3\x83\xAB.safetensors") != std::string::npos);
    fs::remove_all(dir_p, ec);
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
