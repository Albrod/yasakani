// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
// The saved conversation state of the Qwen4 engine (yskn_q4_state_save / _restore): header, payload size, CRC32C and the
// checks a blob passes before anything of it is written to the engine.  Host only (no CUDA), so that it is tested on CPU.
//
// Blob (v3) = Q4StateHeader (136 bytes, little-endian, fixed-width fields) + device payload + host section, in this order:
//   GDN recurrent S pool [n_gdn,32,128,128] f32, GDN conv pool [n_gdn,8192,3] f32, PLE conv [8192,9] f32 (if the engine has
//   the PLE layer), PLE context on the device (2 int32);
//   (with Looped-Qwen4 the GDN pools hold the base layers and then the extra-pass slots: n_gdn = the total);
//   per QSA layer (the base layers, then the QSA slots of the extra passes in pass order; n_qsa = the total): RotG4 -> kp, vp (per KV head h=0,1 the rows [0,pos) x 128 B), ks, vs (per head [0,pos) x 8 B), ksink, vsink,
//   kring, vring (whole), rtag (whole); BF16 KV -> k, v (per head [0,pos) x 512 B); then the indexer: idx_kp_fp8 of the
//   pos/4 complete groups (x 128 B), idx_kp_sc (x 4 B), the tail (128 f32 + pos0 + len);
//   the drafter rings (5 layers x K, V, whole) when a drafter is loaded; the committed <think> flag of Looped-Qwen4 (int32,
//   only when loop_passes > 1); the logits of the last position (V f32);
//   last the host section: the hybrid lookup controller (HybridSpecController::save_host_state in engine_qwen4.hpp:
//   kQ4HostFixedBytes + 4 bytes per token when the lookup is on).  crc_payload covers everything after the header.
//   v1 blobs (no host section) are refused: restoring one would leave the lookup history of another conversation.
//   v2 blobs are refused too (no loop settings).  With T = 1 the v3 payload is the v2 one, byte for byte.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_AMD64))
#include <intrin.h>
#include <nmmintrin.h>
#define YSKN_Q4_CRC_HW_MSVC 1
#elif (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#include <nmmintrin.h>
#define YSKN_Q4_CRC_HW_GNU 1
#endif

namespace yskn_q4 {

constexpr uint32_t kQ4StateVersion = 3;
constexpr int32_t kQ4LoopMaxPasses = 8;

// What the engine is; a blob is only restored into an engine whose values are all equal.
struct Q4StateConfig {
  int32_t n_gdn = 0, n_qsa = 0, H = 0, V = 0, max_ctx = 0;
  int32_t kv_rotg4 = 1;      // 1 = RotG4 KV, 0 = BF16 KV
  int32_t ple_mode = 0;      // EngineQwen4::ple_mode()
  int32_t has_ple_conv = 0;  // the engine has the PLE layer (its conv state is saved)
  int32_t has_draft = 0;     // a DFlash2 drafter is loaded (its rings are saved)
  int32_t tap_mode = 0;      // the drafter tap mode
  int32_t hybrid_on = 0;     // the hybrid n-gram lookup is on (its token history is saved in the host section)
  // v3, Looped-Qwen4 (1 = no loop; then the other loop fields are 0)
  int32_t loop_passes = 1;   // T
  int32_t loop_core_start = 0, loop_core_end = 0;  // the repeated layers [start, end)
  int32_t loop_think_only = 0;
  int32_t loop_omega_bits = 0;  // the bits of the LoopCD omega (float); it can change after the load
  uint64_t steer_hash = 0;      // 64-bit FNV-1a over active steer specs/tensors (0 when no steer is active)
};

#pragma pack(push, 1)
struct Q4StateHeader {
  char magic[4];          // "YQ4S"
  uint32_t version;       // kQ4StateVersion
  uint32_t header_bytes;  // sizeof(Q4StateHeader)
  uint32_t crc_header;    // CRC32C of the header with this field 0
  uint64_t total_bytes;   // header + payload
  uint64_t instance_id;   // the engine load that wrote it
  int32_t n_gdn, n_qsa, H, V, max_ctx, kv_rotg4, ple_mode, has_ple_conv, has_draft, tap_mode;
  int32_t pos;            // tokens of the conversation (1..max_ctx)
  int32_t rope_delta;     // always 0 (multimodal state is not saved)
  int32_t draft_kv_pos;   // drafter ring position (0..pos)
  int32_t ple_ctx2_0, ple_ctx2_1;  // host mirror of the PLE context (the last two tokens)
  uint32_t crc_payload;   // CRC32C of the payload (device part + host section)
  uint64_t steer_hash;    // 0 when no steer active (backward-compatible with reserved0/1 == 0)
  int32_t hybrid_on;      // v2: Q4StateConfig::hybrid_on
  uint32_t host_bytes;    // v2: bytes of the host section (the last ones of the blob)
  int32_t loop_passes, loop_core_start, loop_core_end, loop_think_only, loop_omega_bits;  // v3: Q4StateConfig
  int32_t reserved2;      // 0
};
#pragma pack(pop)
static_assert(sizeof(Q4StateHeader) == 136, "Q4StateHeader layout");
static_assert(offsetof(Q4StateHeader, steer_hash) == 96, "Q4StateHeader steer_hash offset");

// ---- Deterministic 64-bit FNV-1a helpers (`steer_hash` & checkpoint prefix hash) ------------------------------------------
inline constexpr uint64_t kQ4Fnv1aOffset = 14695981039346656037ULL;
inline constexpr uint64_t kQ4Fnv1aPrime  = 1099511628211ULL;

inline uint64_t q4_fnv1a_bytes(uint64_t h, const void* data, size_t n) noexcept {
  const auto* p = static_cast<const uint8_t*>(data);
  for (size_t i = 0; i < n; ++i) {
    h ^= static_cast<uint64_t>(p[i]);
    h *= kQ4Fnv1aPrime;
  }
  return h;
}

inline uint64_t q4_fnv1a_u32(uint64_t h, uint32_t v) noexcept {
  const uint8_t b[4] = {
      static_cast<uint8_t>(v & 0xFFu),
      static_cast<uint8_t>((v >> 8) & 0xFFu),
      static_cast<uint8_t>((v >> 16) & 0xFFu),
      static_cast<uint8_t>((v >> 24) & 0xFFu),
  };
  return q4_fnv1a_bytes(h, b, 4);
}

inline uint64_t q4_fnv1a_u64(uint64_t h, uint64_t v) noexcept {
  h = q4_fnv1a_u32(h, static_cast<uint32_t>(v & 0xFFFFFFFFULL));
  return q4_fnv1a_u32(h, static_cast<uint32_t>(v >> 32));
}

inline uint64_t q4_fnv1a_f32(uint64_t h, float v) noexcept {
  if (v == 0.0f) v = 0.0f;  // canonicalize -0.0f -> +0.0f
  uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  return q4_fnv1a_u32(h, bits);
}

inline uint64_t q4_fnv1a_str(uint64_t h, const std::string& s) noexcept {
  h = q4_fnv1a_u64(h, static_cast<uint64_t>(s.size()));
  return s.empty() ? h : q4_fnv1a_bytes(h, s.data(), s.size());
}

inline uint64_t q4_finalize_nonzero_hash(uint64_t h) noexcept {
  return (h == 0) ? 1ULL : h;
}

// ---- CRC32C (Castagnoli, reflected 0x82F63B78; crc32c("123456789") = 0xE3069283) --------------------------------------------
namespace detail {
struct Crc32cTables {
  uint32_t t[8][256];
  Crc32cTables() {
    for (uint32_t i = 0; i < 256; ++i) {
      uint32_t c = i;
      for (int k = 0; k < 8; ++k) c = (c >> 1) ^ (0x82F63B78u & (0u - (c & 1u)));
      t[0][i] = c;
    }
    for (uint32_t i = 0; i < 256; ++i)
      for (int s = 1; s < 8; ++s) t[s][i] = (t[s - 1][i] >> 8) ^ t[0][t[s - 1][i] & 0xFFu];
  }
};
inline const Crc32cTables& crc32c_tables() {
  static const Crc32cTables tb;
  return tb;
}
#if defined(YSKN_Q4_CRC_HW_GNU)
__attribute__((target("sse4.2"))) inline uint32_t crc32c_hw_raw(uint32_t c, const uint8_t* p, size_t n) {
#elif defined(YSKN_Q4_CRC_HW_MSVC)
inline uint32_t crc32c_hw_raw(uint32_t c, const uint8_t* p, size_t n) {
#endif
#if defined(YSKN_Q4_CRC_HW_GNU) || defined(YSKN_Q4_CRC_HW_MSVC)
  while (n && (reinterpret_cast<uintptr_t>(p) & 7u)) { c = _mm_crc32_u8(c, *p++); --n; }
#if defined(__x86_64__) || defined(_M_X64) || defined(_M_AMD64)
  uint64_t c64 = c;
  while (n >= 8) { uint64_t v; std::memcpy(&v, p, 8); c64 = _mm_crc32_u64(c64, v); p += 8; n -= 8; }
  c = uint32_t(c64);
#else
  while (n >= 4) { uint32_t v; std::memcpy(&v, p, 4); c = _mm_crc32_u32(c, v); p += 4; n -= 4; }
#endif
  while (n--) c = _mm_crc32_u8(c, *p++);
  return c;
}
#endif
}  // namespace detail

// Portable software CRC32C (slicing by 8); `crc` is the value of the bytes before (0 to start).
inline uint32_t q4_crc32c_sw(uint32_t crc, const void* data, size_t n) {
  const auto& T = detail::crc32c_tables().t;
  const uint8_t* p = static_cast<const uint8_t*>(data);
  uint32_t c = ~crc;
  while (n >= 8) {
    uint32_t lo, hi;
    std::memcpy(&lo, p, 4);
    std::memcpy(&hi, p + 4, 4);
    lo ^= c;  // little-endian hosts only (x86-64 / aarch64)
    c = T[7][lo & 0xFF] ^ T[6][(lo >> 8) & 0xFF] ^ T[5][(lo >> 16) & 0xFF] ^ T[4][lo >> 24] ^
        T[3][hi & 0xFF] ^ T[2][(hi >> 8) & 0xFF] ^ T[1][(hi >> 16) & 0xFF] ^ T[0][hi >> 24];
    p += 8;
    n -= 8;
  }
  while (n--) c = (c >> 8) ^ T[0][(c ^ *p++) & 0xFFu];
  return ~c;
}

inline bool q4_crc32c_hw_available() {
#if defined(YSKN_Q4_CRC_HW_GNU)
  static const bool ok = __builtin_cpu_supports("sse4.2");
  return ok;
#elif defined(YSKN_Q4_CRC_HW_MSVC)
  static const bool ok = [] { int r[4]; __cpuid(r, 1); return (r[2] & (1 << 20)) != 0; }();
  return ok;
#else
  return false;
#endif
}

// CRC32C with the SSE4.2 instruction when the CPU has it, else the software one (same value).
inline uint32_t q4_crc32c(uint32_t crc, const void* data, size_t n) {
#if defined(YSKN_Q4_CRC_HW_GNU) || defined(YSKN_Q4_CRC_HW_MSVC)
  if (q4_crc32c_hw_available()) return ~detail::crc32c_hw_raw(~crc, static_cast<const uint8_t*>(data), n);
#endif
  return q4_crc32c_sw(crc, data, n);
}

// ---- sizes ------------------------------------------------------------------------------------------------------------------
constexpr uint64_t kQ4GdnSBytes = 32ull * 128 * 128 * 4;      // per GDN layer
constexpr uint64_t kQ4GdnConvBytes = 8192ull * 3 * 4;         // per GDN layer
constexpr uint64_t kQ4PleConvBytes = 8192ull * 9 * 4;
constexpr uint64_t kQ4SinkBytes = 2ull * 16 * 256 * 2;        // per QSA layer, K or V (2 KV heads x 16 sinks x 256 bf16)
constexpr uint64_t kQ4RingBytes = 2ull * 512 * 256 * 2;       // per QSA layer, K or V (2 KV heads x 512 slots x 256 bf16)
constexpr uint64_t kQ4RtagBytes = 512ull * 4;
constexpr uint64_t kQ4TailBytes = 128ull * 4 + 4 + 4;         // idx_tail_k + pos0 + len
constexpr uint64_t kQ4DraftRingBytes = 2ull * 2048 * 128 * 2; // per drafter layer, K or V

// bytes of one QSA layer at position pos
inline uint64_t q4_state_qsa_layer_bytes(const Q4StateConfig& c, uint64_t pos) {
  uint64_t n = c.kv_rotg4 ? (2ull * 2 * pos * (128 + 8) + 2 * kQ4SinkBytes + 2 * kQ4RingBytes + kQ4RtagBytes)
                          : (2ull * 2 * pos * 256 * 2);
  return n + (pos / 4) * (128 + 4) + kQ4TailBytes;
}

inline uint64_t q4_state_payload_bytes(const Q4StateConfig& c, int32_t pos) {
  const uint64_t P = pos > 0 ? uint64_t(pos) : 0;
  uint64_t n = uint64_t(c.n_gdn) * (kQ4GdnSBytes + kQ4GdnConvBytes) + (c.has_ple_conv ? kQ4PleConvBytes : 0) + 2 * 4;
  n += uint64_t(c.n_qsa) * q4_state_qsa_layer_bytes(c, P);
  if (c.has_draft) n += 5ull * 2 * kQ4DraftRingBytes;
  if (c.loop_passes > 1) n += 4;  // the <think> flag
  return n + uint64_t(c.V) * 4;
}

// Device byte size of a lightweight non-KV recurrent checkpoint slot:
// equals `q4_state_payload_bytes(c, 0)` because the main 10-layer QSA Full-Attention KV cache
// (`kp/vp/ks/vs`, `k_bf16/v_bf16`, `idx_kp_fp8/idx_kp_sc`) is strictly append-only over `[0..pos)`
// and stays untouched in VRAM across rewinds.
inline uint64_t q4_ckpt_device_bytes(const Q4StateConfig& c) {
  return q4_state_payload_bytes(c, 0);
}

inline constexpr int32_t kQ4CkptPromptRingSlots = 3;
inline constexpr int32_t kQ4CkptTotalSlots      = 4;
inline constexpr int32_t kQ4CkptMaxReplayTokens = 4096;
inline constexpr int32_t kQ4CkptRollingStride   = 128;
inline constexpr int32_t kQ4CkptPromptTailGuard = 8;

// Compute the pre-checkpoint prefix length `n_pre` for a public `prefill` of `n_tokens` tokens
// (`0` when `n_tokens <= 1`). Capturing the prompt-boundary checkpoint at
// `start_pos + n_pre = end_pos - min(n_tokens - 1, 8)` places `slot.pos` safely BEFORE trailing
// `<|im_start|>assistant\n<think>\n` chat-template tokens so next-turn `<think></think>` re-encoding
// (`lcp = end_pos - 1` or `end_pos - 2`) always satisfies `slot.pos <= lcp` and replays `<= 7` tokens.
inline int32_t q4_ckpt_prefill_split_pre(int32_t n_tokens) noexcept {
  if (n_tokens <= 1) return 0;
  const int32_t n_tail = (n_tokens - 1 < kQ4CkptPromptTailGuard) ? (n_tokens - 1) : kQ4CkptPromptTailGuard;
  return n_tokens - n_tail;
}

struct Q4CheckpointSlotMeta {
  bool     valid           = false;
  int32_t  pos             = 0;
  int32_t  draft_kv_pos    = 0;
  int32_t  ple_ctx2_0      = 0;
  int32_t  ple_ctx2_1      = 0;
  uint64_t steer_hash      = 0;
  int32_t  loop_passes     = 1;
  int32_t  loop_omega_bits = 0;
  uint64_t prefix_hash     = 0;
};

// Pick the valid checkpoint slot with the largest `slot.pos <= new_pos` whose configuration
// and live prefix hash match, and whose replay distance `(new_pos - slot.pos)` is within
// `max_replay` and covered by `[history_base_pos .. history_end_pos)`.
// Returns slot index in `[0, n_slots)` or `-1` if no slot can reach `new_pos`.
template <class PrefixHashFn>
inline int q4_select_checkpoint_slot(const Q4CheckpointSlotMeta* slots,
                                     int n_slots,
                                     int32_t new_pos,
                                     int32_t max_replay,
                                     int32_t history_base_pos,
                                     int32_t history_end_pos,
                                     uint64_t cur_steer_hash,
                                     int32_t cur_loop_passes,
                                     int32_t cur_loop_omega_bits,
                                     PrefixHashFn&& prefix_hash_ok) {
  if (!slots || n_slots <= 0 || new_pos <= 0) return -1;
  int best_idx = -1;
  int32_t best_pos = -1;
  for (int i = 0; i < n_slots; ++i) {
    const Q4CheckpointSlotMeta& s = slots[i];
    if (!s.valid || s.pos <= 0 || s.pos > new_pos) continue;
    if (s.steer_hash != cur_steer_hash) continue;
    if (s.loop_passes != cur_loop_passes) continue;
    if (s.loop_omega_bits != cur_loop_omega_bits) continue;
    const int32_t gap = new_pos - s.pos;
    if (gap > max_replay) continue;
    if (gap > 0 && (s.pos < history_base_pos || new_pos > history_end_pos)) continue;
    if (!prefix_hash_ok(s.pos, s.prefix_hash)) continue;
    if (s.pos > best_pos) {
      best_pos = s.pos;
      best_idx = i;
    }
  }
  return best_idx;
}

// the host section: the hybrid lookup controller (fixed part + the token history when the lookup is on)
constexpr uint64_t kQ4HostFixedBytes = 744;
inline uint64_t q4_state_host_bytes(const Q4StateConfig& c, int32_t pos) {
  return kQ4HostFixedBytes + (c.hybrid_on ? uint64_t(pos > 0 ? pos : 0) * 4 : 0);
}
inline uint64_t q4_state_blob_bytes(const Q4StateConfig& c, int32_t pos) {
  return sizeof(Q4StateHeader) + q4_state_payload_bytes(c, pos) + q4_state_host_bytes(c, pos);
}
// where the host section starts in a blob whose header passed q4_state_check
inline uint64_t q4_state_host_offset(const Q4StateHeader& h) { return h.total_bytes - h.host_bytes; }

inline Q4StateHeader q4_state_make_header(const Q4StateConfig& c, uint64_t instance_id, int32_t pos, int32_t rope_delta,
                                          int32_t draft_kv_pos, int32_t ple_ctx2_0, int32_t ple_ctx2_1, uint32_t crc_payload) {
  Q4StateHeader h;
  std::memset(&h, 0, sizeof h);
  std::memcpy(h.magic, "YQ4S", 4);
  h.version = kQ4StateVersion;
  h.header_bytes = uint32_t(sizeof h);
  h.total_bytes = q4_state_blob_bytes(c, pos);
  h.instance_id = instance_id;
  h.n_gdn = c.n_gdn; h.n_qsa = c.n_qsa; h.H = c.H; h.V = c.V; h.max_ctx = c.max_ctx;
  h.kv_rotg4 = c.kv_rotg4; h.ple_mode = c.ple_mode; h.has_ple_conv = c.has_ple_conv; h.has_draft = c.has_draft;
  h.tap_mode = c.tap_mode;
  h.hybrid_on = c.hybrid_on;
  h.loop_passes = c.loop_passes; h.loop_core_start = c.loop_core_start; h.loop_core_end = c.loop_core_end;
  h.loop_think_only = c.loop_think_only; h.loop_omega_bits = c.loop_omega_bits;
  h.host_bytes = uint32_t(q4_state_host_bytes(c, pos));
  h.pos = pos; h.rope_delta = rope_delta; h.draft_kv_pos = draft_kv_pos;
  h.ple_ctx2_0 = ple_ctx2_0; h.ple_ctx2_1 = ple_ctx2_1;
  h.crc_payload = crc_payload;
  h.steer_hash = c.steer_hash;
  h.crc_header = 0;
  h.crc_header = q4_crc32c(0, &h, sizeof h);
  return h;
}

// Every check of a blob, header and payload, for an engine `c` of load `instance_id`.  True: the blob can be written; its
// header in *out.  False: *why says what is wrong and nothing may be written.
inline bool q4_state_check(const void* blob, uint64_t n, const Q4StateConfig& c, uint64_t instance_id,
                           Q4StateHeader* out, std::string* why) {
  auto no = [&](const std::string& s) { if (why) *why = s; return false; };
  if (why) why->clear();
  if (!blob) return no("no saved state");
  if (n < sizeof(Q4StateHeader)) return no("the saved state is shorter than its header");
  Q4StateHeader h;
  std::memcpy(&h, blob, sizeof h);
  if (std::memcmp(h.magic, "YQ4S", 4) != 0) return no("not a saved Qwen4 conversation state");
  if (h.version != kQ4StateVersion) return no("saved state version " + std::to_string(h.version) + ", this engine reads " +
                                              std::to_string(kQ4StateVersion));
  if (h.header_bytes != sizeof(Q4StateHeader)) return no("bad saved state header size");
  {
    Q4StateHeader z = h;
    z.crc_header = 0;
    if (q4_crc32c(0, &z, sizeof z) != h.crc_header) return no("the saved state header is damaged (CRC)");
  }
  if (h.n_gdn != c.n_gdn || h.n_qsa != c.n_qsa || h.H != c.H || h.V != c.V || h.max_ctx != c.max_ctx ||
      h.kv_rotg4 != c.kv_rotg4 || h.ple_mode != c.ple_mode || h.has_ple_conv != c.has_ple_conv ||
      h.has_draft != c.has_draft || h.tap_mode != c.tap_mode || h.hybrid_on != c.hybrid_on ||
      h.loop_passes != c.loop_passes || h.loop_core_start != c.loop_core_start || h.loop_core_end != c.loop_core_end ||
      h.loop_think_only != c.loop_think_only)
    return no("saved with other engine settings");
  if (h.loop_passes < 1 || h.loop_passes > kQ4LoopMaxPasses) return no("bad saved loop passes");
  if (h.loop_passes == 1 ? (h.loop_core_start != 0 || h.loop_core_end != 0 || h.loop_think_only != 0 || h.loop_omega_bits != 0)
                         : (h.loop_core_start < 0 || h.loop_core_end <= h.loop_core_start))
    return no("bad saved loop settings");
  if (h.loop_omega_bits != c.loop_omega_bits) return no("saved with another loop omega");
  if (h.steer_hash != c.steer_hash) return no("saved with other steering settings");
  if (h.instance_id != instance_id) return no("saved by another load of the model");
  if (h.pos < 1 || h.pos > c.max_ctx) return no("bad saved position " + std::to_string(h.pos));
  if (h.rope_delta != 0) return no("multimodal state is not restored");
  if (h.draft_kv_pos < 0 || h.draft_kv_pos > h.pos) return no("bad saved drafter position");
  if (h.ple_ctx2_0 < 0 || h.ple_ctx2_0 >= c.V || h.ple_ctx2_1 < 0 || h.ple_ctx2_1 >= c.V) return no("bad saved PLE context");
  if (h.reserved2 != 0) return no("bad saved state header (reserved fields)");
  if (h.host_bytes != q4_state_host_bytes(c, h.pos)) return no("bad saved state host section size");
  const uint64_t need = q4_state_blob_bytes(c, h.pos);
  if (h.total_bytes != need || n != need)
    return no("the saved state has " + std::to_string(n) + " bytes, expected " + std::to_string(need));
  if (q4_crc32c(0, static_cast<const uint8_t*>(blob) + sizeof h, size_t(need - sizeof h)) != h.crc_payload)
    return no("the saved state is damaged (CRC)");
  if (out) *out = h;
  return true;
}

}  // namespace yskn_q4
