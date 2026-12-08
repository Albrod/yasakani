// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
// 6-slot LRU pinned-host prefix snapshot manager for Inkling-2 (RotG4-128 + SWA + Conv History).
// Works across NVIDIA CUDA, AMD ROCm HIP (async pinned DMA), and Windows CPU host emulator.
#pragma once

#include "ink2_kargs.h"

#ifdef INK2_WITH_CUDA
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace inkling2 {

constexpr int kInk2MaxSnapshots = 6;
constexpr int32_t kInk2EndSamplingId = 200006;  // <|content_model_end_sampling|>
constexpr int32_t kInk2EndMessageId = 200010;   // <|end_message|>

inline bool is_ink2_turn_boundary(int32_t tok) noexcept {
  return tok == kInk2EndMessageId || tok == kInk2EndSamplingId;
}

struct PrefixHostBuf {
  void* ptr = nullptr;
  size_t cap = 0;
  bool pinned = false;

  PrefixHostBuf() = default;
  ~PrefixHostBuf() { release(); }

  PrefixHostBuf(const PrefixHostBuf&) = delete;
  PrefixHostBuf& operator=(const PrefixHostBuf&) = delete;

  PrefixHostBuf(PrefixHostBuf&& o) noexcept : ptr(o.ptr), cap(o.cap), pinned(o.pinned) {
    o.ptr = nullptr;
    o.cap = 0;
    o.pinned = false;
  }

  PrefixHostBuf& operator=(PrefixHostBuf&& o) noexcept {
    if (this != &o) {
      release();
      ptr = o.ptr;
      cap = o.cap;
      pinned = o.pinned;
      o.ptr = nullptr;
      o.cap = 0;
      o.pinned = false;
    }
    return *this;
  }

  bool try_ensure(size_t bytes, bool use_pinned, void* native_stream = nullptr) {
    if (bytes == 0) return true;
    if (ptr && bytes <= cap && pinned == use_pinned) return true;
    release(native_stream);
#ifdef INK2_WITH_CUDA
    if (use_pinned) {
      if (cudaMallocHost(&ptr, bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        ptr = nullptr;
        cap = 0;
        pinned = false;
        return false;
      }
      cap = bytes;
      pinned = true;
      return true;
    }
#else
    (void)use_pinned;
    (void)native_stream;
#endif
    ptr = std::malloc(bytes);
    if (!ptr) {
      cap = 0;
      pinned = false;
      return false;
    }
    cap = bytes;
    pinned = false;
    return true;
  }

  void release(void* native_stream = nullptr) noexcept {
    if (!ptr) return;
#ifdef INK2_WITH_CUDA
    if (pinned) {
      if (native_stream) (void)cudaStreamSynchronize(static_cast<cudaStream_t>(native_stream));
      (void)cudaFreeHost(ptr);
      ptr = nullptr;
      cap = 0;
      pinned = false;
      return;
    }
#else
    (void)native_stream;
#endif
    std::free(ptr);
    ptr = nullptr;
    cap = 0;
    pinned = false;
  }
};

enum class PrefixSnapKind : int {
  kPromptEnd = 0,
  kEndMessage = 1,
};

struct PrefixVisitDesc {
  bool sliding = true;
  int nkv = 0;
  int hd = 128;
  int cap = 0;
  KvStorage kv{};
  float* kc = nullptr;
  float* vc = nullptr;
  float* khist = nullptr;
  float* vhist = nullptr;
  float* ahist = nullptr;
  float* mhist = nullptr;
};

struct PrefixDrfLayerDesc {
  bool local = false;
  int cap = 0;
  float* ck = nullptr;
  float* cv = nullptr;
};

struct PrefixDrfDesc {
  bool active = false;
  uint64_t epoch = 0;
  int live_pos = 0;
  int kv_heads = 0;
  int head_dim = 128;
  int window = 0;
  int fring = 0;
  float* frnn = nullptr;
  PrefixDrfLayerDesc layers[3]{};
};

struct PrefixDFlashDesc {
  bool active = false;
  int tap_ids[4] = {0, 0, 0, 0};
  int tap_rows_cap = 0;
  int valid_rows = 0;
  int pass_start_pos = 0;
  float* taps[4] = {nullptr, nullptr, nullptr, nullptr};
};

struct PrefixSnapshot {
  bool valid = false;
  int pos = 0;
  PrefixSnapKind kind = PrefixSnapKind::kPromptEnd;
  uint64_t lru_seq = 0;
  uint32_t hit_count = 0;
  bool has_visual = false;
  uint64_t steer_hash = 0;
  bool has_drf = false;
  uint64_t drf_epoch = 0;
  int drf_swa_rows = 0;
  int drf_frnn_rows = 0;
  bool has_dflash = false;
  int dflash_tap_ids[4] = {0, 0, 0, 0};
  int dflash_rows = 0;
  std::vector<int32_t> tokens;
  std::vector<uint64_t> vis_hashes;

  // Compact pinned host storage:
  //   h_conv   : [n_visits] x K1 rows of (khist[C], vhist[C], ahist[H], mhist[H])
  //   h_swa_kv : active sliding window rows (min(pos, window)) for all sliding visits
  //   h_glob   : full-attention visits:
  //                RotG4-128 -> cold key[pos*nkv*64] + val[pos*nkv*64] + ks[pos*nkv] + vs[pos*nkv]
  //                             + near sinks[min(pos,sinks)*C*2]*2 + hot[n_hot*C*2]*2 + tags[hot_slots]
  //                FP32      -> kc[pos*C] + vc[pos*C]
  //   h_drf    : MTP/Drafter ck/cv rings + frnn ring (when drf active at capture)
  //   h_dflash : DFlash2 4-tap hidden vectors taps[0..3] (when dflash_ active at capture)
  PrefixHostBuf h_conv;
  PrefixHostBuf h_swa_kv;
  PrefixHostBuf h_glob_kv;
  PrefixHostBuf h_drf;
  PrefixHostBuf h_dflash;
  size_t conv_used = 0;
  size_t swa_used = 0;
  size_t glob_used = 0;
  size_t drf_used = 0;
  size_t dflash_used = 0;
  int swa_rows = 0;
  int glob_sink_rows = 0;
  int glob_hot_rows = 0;
  int glob_hot_start = 0;
};

class Ink2PrefixCache {
 public:
  void init(int hidden, int conv_k, int hr, int window, bool is_cuda,
            std::vector<PrefixVisitDesc> visits) {
    hidden_ = hidden;
    conv_k_ = conv_k;
    hr_ = hr;
    window_ = window;
    is_cuda_ = is_cuda;
    visits_ = std::move(visits);
    clock_ = 0;
    hits_ = 0;
    misses_ = 0;
    saved_tokens_ = 0;
    conv_bytes_ = 0;
    const size_t k1 = conv_k_ > 1 ? static_cast<size_t>(conv_k_ - 1) : 0u;
    for (const auto& v : visits_) {
      const size_t c = static_cast<size_t>(v.nkv) * static_cast<size_t>(v.hd);
      conv_bytes_ += k1 * (2u * c + 2u * static_cast<size_t>(hidden_)) * sizeof(float);
    }
    for (int i = 0; i < kInk2MaxSnapshots; ++i) invalidate_slot(slots_[i], false, nullptr);
  }

  void set_enabled(bool en) noexcept { enabled_ = en; }
  bool enabled() const noexcept { return enabled_; }

  void release(void* native_stream = nullptr) noexcept {
    for (int i = 0; i < kInk2MaxSnapshots; ++i) {
      invalidate_slot(slots_[i], true, native_stream);
      slots_[i].h_conv.release(native_stream);
    }
    visits_.clear();
  }

  void clear(void* native_stream = nullptr) noexcept {
    clock_ = 0;
    for (int i = 0; i < kInk2MaxSnapshots; ++i) {
      invalidate_slot(slots_[i], true, native_stream);
    }
  }

  void invalidate_all() noexcept {
    for (int i = 0; i < kInk2MaxSnapshots; ++i) invalidate_slot(slots_[i], false, nullptr);
  }

  void invalidate_after(int rewind_pos) noexcept {
    for (int i = 0; i < kInk2MaxSnapshots; ++i) {
      if (slots_[i].valid && slots_[i].pos > rewind_pos) {
        invalidate_slot(slots_[i], false, nullptr);
      }
    }
  }

  int valid_count() const noexcept {
    int n = 0;
    for (int i = 0; i < kInk2MaxSnapshots; ++i)
      if (slots_[i].valid) ++n;
    return n;
  }

  int latest_pos() const noexcept {
    int best = 0;
    uint64_t best_seq = 0;
    for (int i = 0; i < kInk2MaxSnapshots; ++i) {
      if (slots_[i].valid && slots_[i].lru_seq >= best_seq) {
        best_seq = slots_[i].lru_seq;
        best = slots_[i].pos;
      }
    }
    return best;
  }

  long long hits() const noexcept { return hits_; }
  long long misses() const noexcept { return misses_; }
  long long saved_tokens() const noexcept { return saved_tokens_; }
  void record_miss() noexcept { ++misses_; }

  long long host_bytes() const noexcept {
    size_t total = 0;
    for (int i = 0; i < kInk2MaxSnapshots; ++i) {
      total += slots_[i].h_conv.cap + slots_[i].h_swa_kv.cap + slots_[i].h_glob_kv.cap +
               slots_[i].h_drf.cap + slots_[i].h_dflash.cap;
    }
    return static_cast<long long>(total);
  }

  // Find longest matching snapshot with s.pos <= max_pos (matching tokens, visual hashes, steer hash, and drafter epoch).
  int find_best_match(const int32_t* prompt, int n_prompt, const uint64_t* vis_hashes,
                      int max_match_pos = -1, uint64_t steer_hash = 0,
                      bool need_drf = false, uint64_t drf_epoch = 0) const noexcept {
    if (!enabled_ || !prompt || n_prompt <= 0) return -1;
    const int lim = (max_match_pos >= 0 && max_match_pos < n_prompt) ? max_match_pos : n_prompt;
    int best_idx = -1;
    int best_pos = 0;
    uint64_t best_seq = 0;
    for (int i = 0; i < kInk2MaxSnapshots; ++i) {
      const PrefixSnapshot& s = slots_[i];
      if (!s.valid || s.pos <= 0 || s.pos > lim) continue;
      if (s.steer_hash != steer_hash) continue;
      if (need_drf && (!s.has_drf || s.drf_epoch != drf_epoch)) continue;
      if (s.pos < best_pos) continue;
      if (s.pos == best_pos && s.lru_seq <= best_seq) continue;
      if (!std::equal(s.tokens.begin(), s.tokens.end(), prompt)) continue;
      bool vis_ok = true;
      for (int p = 0; p < s.pos; ++p) {
        const uint64_t ah = vis_hashes ? vis_hashes[p] : 0ULL;
        if (s.vis_hashes[static_cast<size_t>(p)] != ah) {
          vis_ok = false;
          break;
        }
      }
      if (!vis_ok) continue;
      best_idx = i;
      best_pos = s.pos;
      best_seq = s.lru_seq;
    }
    return best_idx;
  }

  // Snapshot live state at logical position `pos` into an LRU slot (gracefully skips on host OOM).
  bool capture(int pos, PrefixSnapKind kind, const std::vector<int32_t>& live_tokens,
               const std::vector<uint64_t>& live_vis_hash, void* native_stream,
               uint64_t steer_hash = 0, const PrefixDrfDesc* drf = nullptr,
               const PrefixDFlashDesc* dflash = nullptr, int replace_unhit_pos = -1) {
    if (!enabled_ || pos <= 0 || visits_.empty()) return false;
    if (pos > static_cast<int>(live_tokens.size()) || pos > static_cast<int>(live_vis_hash.size())) return false;

    const bool want_drf = (drf != nullptr && drf->active && drf->kv_heads > 0 && drf->head_dim > 0);
    const int n_dflash =
        (dflash != nullptr && dflash->active && dflash->taps[0] != nullptr &&
         pos > dflash->pass_start_pos && pos <= dflash->pass_start_pos + dflash->valid_rows)
            ? (pos - dflash->pass_start_pos)
            : 0;
    const bool want_dflash = (n_dflash > 0);

    int upgrade_slot = -1;
    for (int i = 0; i < kInk2MaxSnapshots; ++i) {
      PrefixSnapshot& s = slots_[i];
      if (!s.valid || s.pos != pos || s.steer_hash != steer_hash) continue;
      if (std::equal(s.tokens.begin(), s.tokens.end(), live_tokens.begin()) &&
          std::equal(s.vis_hashes.begin(), s.vis_hashes.end(), live_vis_hash.begin())) {
        const bool missing_drf = want_drf && (!s.has_drf || s.drf_epoch != drf->epoch);
        const bool missing_dflash =
            want_dflash && (!s.has_dflash ||
                            !std::equal(s.dflash_tap_ids, s.dflash_tap_ids + 4, dflash->tap_ids));
        if (!missing_drf && !missing_dflash) {
          s.lru_seq = ++clock_;
          if (kind == PrefixSnapKind::kPromptEnd) s.kind = PrefixSnapKind::kPromptEnd;
          return false;
        }
        upgrade_slot = i;
        break;
      }
    }

    const int n_sw = std::min(pos, window_);
    size_t swa_bytes = 0;
    size_t glob_bytes = 0;
    int ref_sinks = 0, ref_hot = 0, ref_hot_start = 0;
    for (const auto& v : visits_) {
      const size_t c = static_cast<size_t>(v.nkv) * static_cast<size_t>(v.hd);
      if (v.sliding) {
        swa_bytes += 2u * static_cast<size_t>(n_sw) * c * sizeof(float);
      } else if (v.kv.mode == INK2_KV_ROTG4) {
        const size_t payload_b = static_cast<size_t>(pos) * static_cast<size_t>(v.nkv) * 64u;
        const size_t scale_b = static_cast<size_t>(pos) * static_cast<size_t>(v.nkv) * sizeof(u64);
        const int ns = std::min(pos, v.kv.sinks);
        const int hstart = std::max(v.kv.sinks, pos - v.kv.hot);
        const int nh = (v.kv.hot_slots > 0 && pos > hstart) ? (pos - hstart) : 0;
        ref_sinks = ns;
        ref_hot = nh;
        ref_hot_start = hstart;
        const size_t near_b = 2u * static_cast<size_t>(ns + nh) * c * sizeof(u16);
        const size_t tags_b = v.kv.tags ? static_cast<size_t>(v.kv.hot_slots) * sizeof(int) : 0u;
        glob_bytes += 2u * payload_b + 2u * scale_b + near_b + tags_b;
      } else {
        glob_bytes += 2u * static_cast<size_t>(pos) * c * sizeof(float);
      }
    }

    size_t drf_bytes = 0;
    int n_drf_sw = 0;
    int n_drf_fr = 0;
    if (want_drf) {
      const size_t drf_row_b =
          static_cast<size_t>(drf->kv_heads) * static_cast<size_t>(drf->head_dim) * sizeof(float);
      const int delta = (drf->live_pos > pos) ? (drf->live_pos - pos) : 0;
      const int avail_fr = (drf->fring > delta) ? (drf->fring - delta) : 0;
      n_drf_sw = std::min(pos, drf->window);
      n_drf_fr = std::min(pos, avail_fr);
      for (int l = 0; l < 3; ++l) {
        const int rows_l = drf->layers[l].local ? n_drf_sw : pos;
        drf_bytes += 2u * static_cast<size_t>(rows_l) * drf_row_b;
      }
      drf_bytes += static_cast<size_t>(n_drf_fr) * static_cast<size_t>(hidden_) * sizeof(float);
    }

    const size_t dflash_bytes =
        want_dflash ? (4u * static_cast<size_t>(n_dflash) * static_cast<size_t>(hidden_) * sizeof(float)) : 0u;

    const int slot_idx =
        upgrade_slot >= 0 ? upgrade_slot
                          : pick_slot_for_insert(live_tokens, live_vis_hash, pos, steer_hash, replace_unhit_pos);
    PrefixSnapshot& s = slots_[slot_idx];
    const PrefixSnapKind merged_kind =
        (upgrade_slot >= 0 && s.kind == PrefixSnapKind::kPromptEnd) ? PrefixSnapKind::kPromptEnd : kind;
    const uint32_t prev_hits = (upgrade_slot >= 0) ? s.hit_count : 0u;
    if (!s.h_conv.try_ensure(conv_bytes_, is_cuda_, native_stream) ||
        !s.h_swa_kv.try_ensure(swa_bytes, is_cuda_, native_stream) ||
        !s.h_glob_kv.try_ensure(glob_bytes, is_cuda_, native_stream) ||
        !s.h_drf.try_ensure(drf_bytes, is_cuda_, native_stream) ||
        !s.h_dflash.try_ensure(dflash_bytes, is_cuda_, native_stream)) {
      invalidate_slot(s, true, native_stream);
      s.h_conv.release(native_stream);
      return false;
    }

    // 1. Capture K1 = conv_k - 1 conv-history rows per visit.
    const int k1 = conv_k_ > 1 ? (conv_k_ - 1) : 0;
    uint8_t* hc = static_cast<uint8_t*>(s.h_conv.ptr);
    for (const auto& v : visits_) {
      const size_t c_bytes = static_cast<size_t>(v.nkv) * static_cast<size_t>(v.hd) * sizeof(float);
      const size_t h_bytes = static_cast<size_t>(hidden_) * sizeof(float);
      copy_conv_stream(hc, v.khist, pos, k1, c_bytes, true, native_stream);
      hc += static_cast<size_t>(k1) * c_bytes;
      copy_conv_stream(hc, v.vhist, pos, k1, c_bytes, true, native_stream);
      hc += static_cast<size_t>(k1) * c_bytes;
      copy_conv_stream(hc, v.ahist, pos, k1, h_bytes, true, native_stream);
      hc += static_cast<size_t>(k1) * h_bytes;
      copy_conv_stream(hc, v.mhist, pos, k1, h_bytes, true, native_stream);
      hc += static_cast<size_t>(k1) * h_bytes;
    }

    // 2. Capture active sliding-window KV rows.
    uint8_t* hs = static_cast<uint8_t*>(s.h_swa_kv.ptr);
    const int sw_start = pos - n_sw;
    for (const auto& v : visits_) {
      if (!v.sliding) continue;
      const size_t row_b = static_cast<size_t>(v.nkv) * static_cast<size_t>(v.hd) * sizeof(float);
      copy_ring_slice(hs, v.kc, sw_start, n_sw, v.cap, row_b, true, native_stream);
      hs += static_cast<size_t>(n_sw) * row_b;
      copy_ring_slice(hs, v.vc, sw_start, n_sw, v.cap, row_b, true, native_stream);
      hs += static_cast<size_t>(n_sw) * row_b;
    }

    // 3. Capture full-attention KV (RotG4-128 compressed payload + scales + BF16 sinks/hot-ring, or FP32).
    uint8_t* hg = static_cast<uint8_t*>(s.h_glob_kv.ptr);
    for (const auto& v : visits_) {
      if (v.sliding) continue;
      const size_t c = static_cast<size_t>(v.nkv) * static_cast<size_t>(v.hd);
      if (v.kv.mode == INK2_KV_ROTG4) {
        const size_t payload_b = static_cast<size_t>(pos) * static_cast<size_t>(v.nkv) * 64u;
        const size_t scale_b = static_cast<size_t>(pos) * static_cast<size_t>(v.nkv) * sizeof(u64);
        copy_bytes(hg, v.kv.key, payload_b, true, native_stream);
        hg += payload_b;
        copy_bytes(hg, v.kv.value, payload_b, true, native_stream);
        hg += payload_b;
        copy_bytes(hg, v.kv.ks, scale_b, true, native_stream);
        hg += scale_b;
        copy_bytes(hg, v.kv.vs, scale_b, true, native_stream);
        hg += scale_b;

        const size_t near_row_b = c * sizeof(u16);
        const int ns = std::min(pos, v.kv.sinks);
        if (ns > 0) {
          const size_t sb = static_cast<size_t>(ns) * near_row_b;
          copy_bytes(hg, v.kv.near_k, sb, true, native_stream);
          hg += sb;
          copy_bytes(hg, v.kv.near_v, sb, true, native_stream);
          hg += sb;
        }
        const int hstart = std::max(v.kv.sinks, pos - v.kv.hot);
        const int nh = (v.kv.hot_slots > 0 && pos > hstart) ? (pos - hstart) : 0;
        if (nh > 0) {
          const size_t sink_off = static_cast<size_t>(v.kv.sinks) * near_row_b;
          copy_ring_slice(hg, reinterpret_cast<uint8_t*>(v.kv.near_k) + sink_off, hstart, nh, v.kv.hot_slots,
                          near_row_b, true, native_stream);
          hg += static_cast<size_t>(nh) * near_row_b;
          copy_ring_slice(hg, reinterpret_cast<uint8_t*>(v.kv.near_v) + sink_off, hstart, nh, v.kv.hot_slots,
                          near_row_b, true, native_stream);
          hg += static_cast<size_t>(nh) * near_row_b;
        }
        if (v.kv.tags && v.kv.hot_slots > 0) {
          int* h_tags = reinterpret_cast<int*>(hg);
          std::memset(h_tags, 0, static_cast<size_t>(v.kv.hot_slots) * sizeof(int));
          for (int p = hstart; p < pos; ++p) {
            h_tags[ring_slot(p, v.kv.hot_slots)] = p + 1;
          }
          hg += static_cast<size_t>(v.kv.hot_slots) * sizeof(int);
        }
      } else {
        const size_t bytes = static_cast<size_t>(pos) * c * sizeof(float);
        copy_bytes(hg, v.kc, bytes, true, native_stream);
        hg += bytes;
        copy_bytes(hg, v.vc, bytes, true, native_stream);
        hg += bytes;
      }
    }

    // 4. Capture MTP / Drafter (`drf`) context KV rings (`ck/cv`) and feature RNN ring (`frnn`).
    if (want_drf) {
      uint8_t* hd = static_cast<uint8_t*>(s.h_drf.ptr);
      const size_t drf_row_b =
          static_cast<size_t>(drf->kv_heads) * static_cast<size_t>(drf->head_dim) * sizeof(float);
      const int dsw_start = pos - n_drf_sw;
      for (int l = 0; l < 3; ++l) {
        if (drf->layers[l].local) {
          copy_ring_slice(hd, drf->layers[l].ck, dsw_start, n_drf_sw, drf->layers[l].cap, drf_row_b, true,
                          native_stream);
          hd += static_cast<size_t>(n_drf_sw) * drf_row_b;
          copy_ring_slice(hd, drf->layers[l].cv, dsw_start, n_drf_sw, drf->layers[l].cap, drf_row_b, true,
                          native_stream);
          hd += static_cast<size_t>(n_drf_sw) * drf_row_b;
        } else {
          const size_t fb = static_cast<size_t>(pos) * drf_row_b;
          copy_bytes(hd, drf->layers[l].ck, fb, true, native_stream);
          hd += fb;
          copy_bytes(hd, drf->layers[l].cv, fb, true, native_stream);
          hd += fb;
        }
      }
      if (n_drf_fr > 0 && drf->frnn && drf->fring > 0) {
        const size_t h_b = static_cast<size_t>(hidden_) * sizeof(float);
        copy_ring_slice(hd, drf->frnn, pos - n_drf_fr, n_drf_fr, drf->fring, h_b, true, native_stream);
      }
    }

    // 5. Capture DFlash2 4-layer hidden taps (`dflash_.taps[0..3]`).
    if (want_dflash) {
      uint8_t* hdf = static_cast<uint8_t*>(s.h_dflash.ptr);
      const size_t tb = static_cast<size_t>(n_dflash) * static_cast<size_t>(hidden_) * sizeof(float);
      for (int ti = 0; ti < 4; ++ti) {
        copy_bytes(hdf, dflash->taps[ti], tb, true, native_stream);
        hdf += tb;
      }
    }
    sync_stream(native_stream);

    s.valid = true;
    s.pos = pos;
    s.kind = merged_kind;
    s.lru_seq = ++clock_;
    s.hit_count = prev_hits;
    s.steer_hash = steer_hash;
    s.has_drf = want_drf;
    s.drf_epoch = want_drf ? drf->epoch : 0ULL;
    s.drf_swa_rows = want_drf ? n_drf_sw : 0;
    s.drf_frnn_rows = want_drf ? n_drf_fr : 0;
    s.has_dflash = want_dflash;
    if (want_dflash) {
      for (int ti = 0; ti < 4; ++ti) s.dflash_tap_ids[ti] = dflash->tap_ids[ti];
      s.dflash_rows = n_dflash;
    } else {
      for (int ti = 0; ti < 4; ++ti) s.dflash_tap_ids[ti] = 0;
      s.dflash_rows = 0;
    }
    s.conv_used = conv_bytes_;
    s.swa_used = swa_bytes;
    s.glob_used = glob_bytes;
    s.drf_used = drf_bytes;
    s.dflash_used = dflash_bytes;
    s.swa_rows = n_sw;
    s.glob_sink_rows = ref_sinks;
    s.glob_hot_rows = ref_hot;
    s.glob_hot_start = ref_hot_start;
    s.tokens.assign(live_tokens.begin(), live_tokens.begin() + pos);
    s.vis_hashes.assign(live_vis_hash.begin(), live_vis_hash.begin() + pos);
    s.has_visual = false;
    for (uint64_t h : s.vis_hashes) {
      if (h != 0ULL) {
        s.has_visual = true;
        break;
      }
    }
    return true;
  }

  // Restore snapshot `slot_idx` back into live GPU/host KV, conv, and drafter buffers; returns restored pos.
  int restore(int slot_idx, std::vector<int32_t>& live_tokens, std::vector<uint64_t>& live_vis_hash,
              void* native_stream, const PrefixDrfDesc* drf = nullptr,
              const PrefixDFlashDesc* dflash = nullptr, int* out_dflash_valid_rows = nullptr,
              int* out_dflash_pass_start = nullptr) {
    if (slot_idx < 0 || slot_idx >= kInk2MaxSnapshots || !slots_[slot_idx].valid) {
      throw std::runtime_error("ink2 prefix cache: invalid snapshot slot");
    }
    PrefixSnapshot& s = slots_[slot_idx];
    const int target_pos = s.pos;

    // 1. Restore conv histories (zero negative-position slots if target_pos < K1).
    const int k1 = conv_k_ > 1 ? (conv_k_ - 1) : 0;
    uint8_t* hc = static_cast<uint8_t*>(s.h_conv.ptr);
    for (const auto& v : visits_) {
      const size_t c_bytes = static_cast<size_t>(v.nkv) * static_cast<size_t>(v.hd) * sizeof(float);
      const size_t h_bytes = static_cast<size_t>(hidden_) * sizeof(float);
      if (target_pos < k1) {
        zero_bytes(v.khist, static_cast<size_t>(hr_) * c_bytes, native_stream);
        zero_bytes(v.vhist, static_cast<size_t>(hr_) * c_bytes, native_stream);
        zero_bytes(v.ahist, static_cast<size_t>(hr_) * h_bytes, native_stream);
        zero_bytes(v.mhist, static_cast<size_t>(hr_) * h_bytes, native_stream);
      }
      copy_conv_stream(hc, v.khist, target_pos, k1, c_bytes, false, native_stream);
      hc += static_cast<size_t>(k1) * c_bytes;
      copy_conv_stream(hc, v.vhist, target_pos, k1, c_bytes, false, native_stream);
      hc += static_cast<size_t>(k1) * c_bytes;
      copy_conv_stream(hc, v.ahist, target_pos, k1, h_bytes, false, native_stream);
      hc += static_cast<size_t>(k1) * h_bytes;
      copy_conv_stream(hc, v.mhist, target_pos, k1, h_bytes, false, native_stream);
      hc += static_cast<size_t>(k1) * h_bytes;
    }

    // 2. Restore sliding-window KV rows.
    uint8_t* hs = static_cast<uint8_t*>(s.h_swa_kv.ptr);
    const int n_sw = s.swa_rows;
    const int sw_start = target_pos - n_sw;
    for (const auto& v : visits_) {
      if (!v.sliding) continue;
      const size_t row_b = static_cast<size_t>(v.nkv) * static_cast<size_t>(v.hd) * sizeof(float);
      copy_ring_slice(hs, v.kc, sw_start, n_sw, v.cap, row_b, false, native_stream);
      hs += static_cast<size_t>(n_sw) * row_b;
      copy_ring_slice(hs, v.vc, sw_start, n_sw, v.cap, row_b, false, native_stream);
      hs += static_cast<size_t>(n_sw) * row_b;
    }

    // 3. Restore full-attention KV (RotG4-128 or FP32).
    uint8_t* hg = static_cast<uint8_t*>(s.h_glob_kv.ptr);
    for (const auto& v : visits_) {
      if (v.sliding) continue;
      const size_t c = static_cast<size_t>(v.nkv) * static_cast<size_t>(v.hd);
      if (v.kv.mode == INK2_KV_ROTG4) {
        const size_t payload_b = static_cast<size_t>(target_pos) * static_cast<size_t>(v.nkv) * 64u;
        const size_t scale_b = static_cast<size_t>(target_pos) * static_cast<size_t>(v.nkv) * sizeof(u64);
        copy_bytes(v.kv.key, hg, payload_b, false, native_stream);
        hg += payload_b;
        copy_bytes(v.kv.value, hg, payload_b, false, native_stream);
        hg += payload_b;
        copy_bytes(v.kv.ks, hg, scale_b, false, native_stream);
        hg += scale_b;
        copy_bytes(v.kv.vs, hg, scale_b, false, native_stream);
        hg += scale_b;

        const size_t near_row_b = c * sizeof(u16);
        const int ns = std::min(target_pos, v.kv.sinks);
        if (ns > 0) {
          const size_t sb = static_cast<size_t>(ns) * near_row_b;
          copy_bytes(v.kv.near_k, hg, sb, false, native_stream);
          hg += sb;
          copy_bytes(v.kv.near_v, hg, sb, false, native_stream);
          hg += sb;
        }
        const int hstart = std::max(v.kv.sinks, target_pos - v.kv.hot);
        const int nh = (v.kv.hot_slots > 0 && target_pos > hstart) ? (target_pos - hstart) : 0;
        if (nh > 0) {
          const size_t sink_off = static_cast<size_t>(v.kv.sinks) * near_row_b;
          copy_ring_slice(hg, reinterpret_cast<uint8_t*>(v.kv.near_k) + sink_off, hstart, nh, v.kv.hot_slots,
                          near_row_b, false, native_stream);
          hg += static_cast<size_t>(nh) * near_row_b;
          copy_ring_slice(hg, reinterpret_cast<uint8_t*>(v.kv.near_v) + sink_off, hstart, nh, v.kv.hot_slots,
                          near_row_b, false, native_stream);
          hg += static_cast<size_t>(nh) * near_row_b;
        }
        if (v.kv.tags && v.kv.hot_slots > 0) {
          const size_t tb = static_cast<size_t>(v.kv.hot_slots) * sizeof(int);
          copy_bytes(v.kv.tags, hg, tb, false, native_stream);
          hg += tb;
        }
      } else {
        const size_t bytes = static_cast<size_t>(target_pos) * c * sizeof(float);
        copy_bytes(v.kc, hg, bytes, false, native_stream);
        hg += bytes;
        copy_bytes(v.vc, hg, bytes, false, native_stream);
        hg += bytes;
      }
    }

    // 4. Restore or cleanly reset MTP / Drafter (`drf`) rings.
    if (drf != nullptr && drf->active && drf->kv_heads > 0 && drf->head_dim > 0) {
      const size_t drf_row_b =
          static_cast<size_t>(drf->kv_heads) * static_cast<size_t>(drf->head_dim) * sizeof(float);
      const size_t h_b = static_cast<size_t>(hidden_) * sizeof(float);
      if (s.has_drf && s.drf_epoch == drf->epoch && s.h_drf.ptr != nullptr) {
        uint8_t* hd = static_cast<uint8_t*>(s.h_drf.ptr);
        const int n_dsw = s.drf_swa_rows;
        const int dsw_start = target_pos - n_dsw;
        for (int l = 0; l < 3; ++l) {
          if (drf->layers[l].local) {
            if (target_pos < drf->layers[l].cap) {
              zero_bytes(drf->layers[l].ck, static_cast<size_t>(drf->layers[l].cap) * drf_row_b, native_stream);
              zero_bytes(drf->layers[l].cv, static_cast<size_t>(drf->layers[l].cap) * drf_row_b, native_stream);
            }
            copy_ring_slice(hd, drf->layers[l].ck, dsw_start, n_dsw, drf->layers[l].cap, drf_row_b, false,
                            native_stream);
            hd += static_cast<size_t>(n_dsw) * drf_row_b;
            copy_ring_slice(hd, drf->layers[l].cv, dsw_start, n_dsw, drf->layers[l].cap, drf_row_b, false,
                            native_stream);
            hd += static_cast<size_t>(n_dsw) * drf_row_b;
          } else {
            const size_t fb = static_cast<size_t>(target_pos) * drf_row_b;
            copy_bytes(drf->layers[l].ck, hd, fb, false, native_stream);
            hd += fb;
            copy_bytes(drf->layers[l].cv, hd, fb, false, native_stream);
            hd += fb;
          }
        }
        if (drf->frnn && drf->fring > 0) {
          if (target_pos < drf->fring) {
            zero_bytes(drf->frnn, static_cast<size_t>(drf->fring) * h_b, native_stream);
          }
          const int n_fr = s.drf_frnn_rows;
          if (n_fr > 0) {
            copy_ring_slice(hd, drf->frnn, target_pos - n_fr, n_fr, drf->fring, h_b, false, native_stream);
          }
        }
      } else {
        for (int l = 0; l < 3; ++l) {
          const int zrows = drf->layers[l].local ? drf->layers[l].cap : std::min(target_pos, drf->layers[l].cap);
          if (drf->layers[l].ck && zrows > 0)
            zero_bytes(drf->layers[l].ck, static_cast<size_t>(zrows) * drf_row_b, native_stream);
          if (drf->layers[l].cv && zrows > 0)
            zero_bytes(drf->layers[l].cv, static_cast<size_t>(zrows) * drf_row_b, native_stream);
        }
        if (drf->frnn && drf->fring > 0) {
          zero_bytes(drf->frnn, static_cast<size_t>(drf->fring) * h_b, native_stream);
        }
      }
    }

    // 5. Restore or cleanly reset DFlash2 4-layer hidden taps (`dflash_.taps[0..3]`).
    int df_restored_rows = 0;
    int df_pass_start = target_pos;
    if (dflash != nullptr && dflash->active && dflash->taps[0] != nullptr && dflash->tap_rows_cap > 0) {
      const size_t df_row_b = static_cast<size_t>(hidden_) * sizeof(float);
      const size_t cap_b = static_cast<size_t>(dflash->tap_rows_cap) * df_row_b;
      for (int ti = 0; ti < 4; ++ti) {
        if (dflash->taps[ti]) zero_bytes(dflash->taps[ti], cap_b, native_stream);
      }
      if (s.has_dflash && s.dflash_rows > 0 && s.h_dflash.ptr != nullptr &&
          std::equal(s.dflash_tap_ids, s.dflash_tap_ids + 4, dflash->tap_ids)) {
        const int n_res = std::min(s.dflash_rows, dflash->tap_rows_cap);
        const int skip = s.dflash_rows - n_res;
        const size_t src_stride_b = static_cast<size_t>(s.dflash_rows) * df_row_b;
        const size_t skip_b = static_cast<size_t>(skip) * df_row_b;
        const size_t copy_b = static_cast<size_t>(n_res) * df_row_b;
        const uint8_t* hdf = static_cast<const uint8_t*>(s.h_dflash.ptr);
        for (int ti = 0; ti < 4; ++ti) {
          copy_bytes(dflash->taps[ti], hdf + static_cast<size_t>(ti) * src_stride_b + skip_b, copy_b, false,
                     native_stream);
        }
        df_restored_rows = n_res;
        df_pass_start = target_pos - n_res;
      }
    }
    if (out_dflash_valid_rows) *out_dflash_valid_rows = df_restored_rows;
    if (out_dflash_pass_start) *out_dflash_pass_start = df_pass_start;
    sync_stream(native_stream);

    s.lru_seq = ++clock_;
    ++s.hit_count;
    ++hits_;
    saved_tokens_ += target_pos;
    live_tokens = s.tokens;
    live_vis_hash = s.vis_hashes;
    return target_pos;
  }

 private:
  static int ring_slot(int p, int hr) noexcept { return ((p % hr) + hr) % hr; }

  void copy_bytes(void* dst, const void* src, size_t bytes, bool d2h, void* native_stream) const {
    if (bytes == 0) return;
#ifdef INK2_WITH_CUDA
    if (is_cuda_) {
      const cudaError_t e = cudaMemcpyAsync(dst, src, bytes,
                                            d2h ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice,
                                            static_cast<cudaStream_t>(native_stream));
      if (e != cudaSuccess) throw std::runtime_error(std::string("ink2 prefix cache memcpy: ") + cudaGetErrorString(e));
      return;
    }
#else
    (void)d2h;
    (void)native_stream;
#endif
    std::memcpy(dst, src, bytes);
  }

  void zero_bytes(void* dst, size_t bytes, void* native_stream) const {
    if (bytes == 0) return;
#ifdef INK2_WITH_CUDA
    if (is_cuda_) {
      const cudaError_t e = cudaMemsetAsync(dst, 0, bytes, static_cast<cudaStream_t>(native_stream));
      if (e != cudaSuccess) throw std::runtime_error(std::string("ink2 prefix cache memset: ") + cudaGetErrorString(e));
      return;
    }
#else
    (void)native_stream;
#endif
    std::memset(dst, 0, bytes);
  }

  void sync_stream(void* native_stream) const {
#ifdef INK2_WITH_CUDA
    if (is_cuda_) {
      const cudaError_t e = cudaStreamSynchronize(static_cast<cudaStream_t>(native_stream));
      if (e != cudaSuccess) throw std::runtime_error(std::string("ink2 prefix cache sync: ") + cudaGetErrorString(e));
    }
#else
    (void)native_stream;
#endif
  }

  void copy_conv_stream(uint8_t* host_base, float* dev_ring, int pos, int k1, size_t row_bytes,
                        bool d2h, void* native_stream) const {
    uint8_t* dev_b = reinterpret_cast<uint8_t*>(dev_ring);
    for (int t = 0; t < k1; ++t) {
      const int p = pos - k1 + t;
      const int slot = ring_slot(p, hr_);
      uint8_t* h_row = host_base + static_cast<size_t>(t) * row_bytes;
      uint8_t* d_row = dev_b + static_cast<size_t>(slot) * row_bytes;
      if (d2h) {
        if (p < 0) std::memset(h_row, 0, row_bytes);
        else copy_bytes(h_row, d_row, row_bytes, true, native_stream);
      } else {
        if (p < 0) zero_bytes(d_row, row_bytes, native_stream);
        else copy_bytes(d_row, h_row, row_bytes, false, native_stream);
      }
    }
  }

  void copy_ring_slice(uint8_t* host_ptr, void* dev_base, int start_pos, int n_rows, int ring_rows,
                       size_t row_bytes, bool d2h, void* native_stream) const {
    if (n_rows <= 0 || ring_rows <= 0) return;
    const int slot0 = ring_slot(start_pos, ring_rows);
    const int first = std::min(n_rows, ring_rows - slot0);
    const int second = n_rows - first;
    uint8_t* d = static_cast<uint8_t*>(dev_base);
    if (d2h) {
      copy_bytes(host_ptr, d + static_cast<size_t>(slot0) * row_bytes, static_cast<size_t>(first) * row_bytes,
                 true, native_stream);
      if (second > 0) {
        copy_bytes(host_ptr + static_cast<size_t>(first) * row_bytes, d, static_cast<size_t>(second) * row_bytes,
                   true, native_stream);
      }
    } else {
      copy_bytes(d + static_cast<size_t>(slot0) * row_bytes, host_ptr, static_cast<size_t>(first) * row_bytes,
                 false, native_stream);
      if (second > 0) {
        copy_bytes(d, host_ptr + static_cast<size_t>(first) * row_bytes, static_cast<size_t>(second) * row_bytes,
                   false, native_stream);
      }
    }
  }

  static void invalidate_slot(PrefixSnapshot& s, bool release_kv, void* native_stream) noexcept {
    s.valid = false;
    s.pos = 0;
    s.kind = PrefixSnapKind::kPromptEnd;
    s.lru_seq = 0;
    s.hit_count = 0;
    s.has_visual = false;
    s.steer_hash = 0;
    s.has_drf = false;
    s.drf_epoch = 0;
    s.drf_swa_rows = 0;
    s.drf_frnn_rows = 0;
    s.has_dflash = false;
    for (int ti = 0; ti < 4; ++ti) s.dflash_tap_ids[ti] = 0;
    s.dflash_rows = 0;
    s.conv_used = 0;
    s.swa_used = 0;
    s.glob_used = 0;
    s.drf_used = 0;
    s.dflash_used = 0;
    s.swa_rows = 0;
    s.glob_sink_rows = 0;
    s.glob_hot_rows = 0;
    s.glob_hot_start = 0;
    s.tokens.clear();
    s.vis_hashes.clear();
    if (release_kv) {
      s.h_swa_kv.release(native_stream);
      s.h_glob_kv.release(native_stream);
      s.h_drf.release(native_stream);
      s.h_dflash.release(native_stream);
    }
  }

  static bool is_prefix_of(const PrefixSnapshot& s, const std::vector<int32_t>& live_tokens,
                           const std::vector<uint64_t>& live_vis_hash, int pos, uint64_t steer_hash) noexcept {
    if (!s.valid || s.pos <= 0 || s.pos > pos || s.steer_hash != steer_hash) return false;
    return std::equal(s.tokens.begin(), s.tokens.end(), live_tokens.begin()) &&
           std::equal(s.vis_hashes.begin(), s.vis_hashes.end(), live_vis_hash.begin());
  }

  int pick_slot_for_insert(const std::vector<int32_t>& live_tokens, const std::vector<uint64_t>& live_vis_hash,
                           int pos, uint64_t steer_hash, int replace_unhit_pos = -1) const noexcept {
    if (replace_unhit_pos > 0) {
      for (int i = 0; i < kInk2MaxSnapshots; ++i) {
        const PrefixSnapshot& s = slots_[i];
        if (s.valid && s.pos == replace_unhit_pos && s.hit_count == 0 && s.kind == PrefixSnapKind::kPromptEnd &&
            is_prefix_of(s, live_tokens, live_vis_hash, pos, steer_hash)) {
          return i;
        }
      }
    }
    for (int i = 0; i < kInk2MaxSnapshots; ++i) {
      if (!slots_[i].valid) return i;
    }
    int protected_idx = -1;
    int best_root_pos = 0x7fffffff;
    bool best_root_pref = false;
    for (int i = 0; i < kInk2MaxSnapshots; ++i) {
      const PrefixSnapshot& s = slots_[i];
      if (s.kind != PrefixSnapKind::kPromptEnd) continue;
      if (!is_prefix_of(s, live_tokens, live_vis_hash, pos, steer_hash)) continue;
      const bool pref = s.has_visual || (s.hit_count > 0);
      if (protected_idx < 0 || (pref && !best_root_pref) || (pref == best_root_pref && s.pos < best_root_pos)) {
        protected_idx = i;
        best_root_pref = pref;
        best_root_pos = s.pos;
      }
    }
    int victim = -1;
    int best_tier = 99;
    uint64_t oldest_seq = UINT64_MAX;
    for (int i = 0; i < kInk2MaxSnapshots; ++i) {
      if (i == protected_idx) continue;
      const PrefixSnapshot& s = slots_[i];
      int tier = (s.kind == PrefixSnapKind::kEndMessage) ? (s.hit_count == 0 ? 0 : 1) : 2;
      if (victim < 0 || tier < best_tier || (tier == best_tier && s.lru_seq < oldest_seq)) {
        victim = i;
        best_tier = tier;
        oldest_seq = s.lru_seq;
      }
    }
    return victim >= 0 ? victim : 0;
  }

  bool enabled_ = false;
  bool is_cuda_ = false;
  int hidden_ = 0;
  int conv_k_ = 4;
  int hr_ = 0;
  int window_ = 1024;
  size_t conv_bytes_ = 0;
  uint64_t clock_ = 0;
  long long hits_ = 0;
  long long misses_ = 0;
  long long saved_tokens_ = 0;
  std::vector<PrefixVisitDesc> visits_;
  PrefixSnapshot slots_[kInk2MaxSnapshots];
};

}  // namespace inkling2
