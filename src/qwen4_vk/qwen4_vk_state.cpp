// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
//
// Host-RAM State Snapshot & Prefix KV Validity Guard (`Q4VkStateSnapshot`) for `EngineQwen4Vk`.
// Matches `src/qwen4/engine_qwen4.cpp::save_state / restore_state` (~82.5 MiB at T=1, 64B-aligned)
// so System One / Clairic prefix branching restores bit-for-bit (`max|diff| == 0.0`).
#include "engine_qwen4_vk.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace yskn_q4_vk {

namespace {

inline size_t align64(size_t v) noexcept {
  return (v + 63u) & ~size_t(63u);
}

inline uint8_t* alloc_aligned64(size_t bytes) {
  void* ptr = nullptr;
  const size_t sz = align64(std::max<size_t>(64u, bytes));
#if defined(_WIN32)
  ptr = _aligned_malloc(sz, 64u);
  if (!ptr) return nullptr;
#else
  if (posix_memalign(&ptr, 64u, sz) != 0) {
    return nullptr;
  }
#endif
  return static_cast<uint8_t*>(ptr);
}

}  // namespace

void EngineQwen4Vk::reset_kv_prefix_hash() {
  uint64_t x = (++kv_write_nonce_) ^ 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  kv_prefix_hash_.assign(1, x ^ (x >> 31));
}

void EngineQwen4Vk::record_kv_prefix_tokens(int pos0, const int32_t* ids, int count, uint64_t salt) {
  if (pos0 < 0 || count <= 0 || !ids) return;
  if (static_cast<size_t>(pos0) >= kv_prefix_hash_.size()) {
    reset_kv_prefix_hash();
    return;
  }
  const uint64_t nonce = ++kv_write_nonce_;
  kv_prefix_hash_.resize(static_cast<size_t>(pos0) + static_cast<size_t>(count) + 1u);
  uint64_t h = kv_prefix_hash_[static_cast<size_t>(pos0)];
  for (int i = 0; i < count; ++i) {
    uint64_t z = h ^ (static_cast<uint64_t>(static_cast<uint32_t>(ids[i])) +
                      0x9E3779B97F4A7C15ULL + (nonce << 7) + salt);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    h = z ^ (z >> 31);
    kv_prefix_hash_[static_cast<size_t>(pos0 + i + 1)] = h;
  }
}

std::unique_ptr<Q4VkStateSnapshot> EngineQwen4Vk::save_state() {
  if (ctx_) ctx_->wait_idle();

  if (pos_ > 0 && logits_dirty_) {
    materialize_dirty_logits();
  }

  auto snap = std::make_unique<Q4VkStateSnapshot>();
  snap->owner = this;
  snap->pos = pos_;
  snap->rope_delta = rope_delta_;
  if (static_cast<size_t>(pos_) < kv_prefix_hash_.size()) {
    snap->kv_prefix_hash = kv_prefix_hash_[static_cast<size_t>(pos_)];
  } else {
    throw std::runtime_error("EngineQwen4Vk::save_state: internal kv_prefix_hash desync");
  }
  snap->ple_ctx2[0] = ple_ctx2_h_[0];
  snap->ple_ctx2[1] = ple_ctx2_h_[1];
  snap->n_gdn_total = n_gdn_total_;
  snap->n_qsa_total = n_qsa_total_;
  snap->vocab_size = V_;
  snap->use_rotg4 = use_rotg4_;
  snap->has_ple = (ple_layer_idx_ >= 0 &&
                   static_cast<size_t>(ple_layer_idx_) < model_.layers.size() &&
                   model_.layers[static_cast<size_t>(ple_layer_idx_)].ple_conv_st.valid());
  snap->has_loop_think = (loop_ && loop_->on());
  snap->has_dflash = (dflash_ != nullptr);
  snap->dflash_kv_pos = dflash_ ? dflash_->kv_pos() : 0;
  snap->has_logits = (pos_ > 0);

  size_t off = 0;

  constexpr size_t kGdnSBytesPerLayer = 32ull * 128u * 128u * sizeof(float);
  constexpr size_t kGdnConvBytesPerLayer = 8192ull * 3u * sizeof(float);
  constexpr size_t kPleConvBytes = 8192ull * 9u * sizeof(float);
  constexpr size_t kRtagBytes = static_cast<size_t>(Q4VkRotG4Layer::kRing) * sizeof(int32_t);
  constexpr size_t kRingPlaneBytes =
      static_cast<size_t>(2) * static_cast<size_t>(Q4VkRotG4Layer::kRing) * 256u * sizeof(uint16_t);
  constexpr size_t kIdxTailKBytes = 128u * sizeof(float);

  snap->off_gdn_S = off;
  snap->bytes_gdn_S = static_cast<size_t>(n_gdn_total_) * kGdnSBytesPerLayer;
  off = align64(off + snap->bytes_gdn_S);

  snap->off_gdn_conv = off;
  snap->bytes_gdn_conv = static_cast<size_t>(n_gdn_total_) * kGdnConvBytesPerLayer;
  off = align64(off + snap->bytes_gdn_conv);

  snap->off_ple_conv = off;
  snap->bytes_ple_conv = snap->has_ple ? kPleConvBytes : 0u;
  off = align64(off + snap->bytes_ple_conv);

  snap->off_qsa_ring = off;
  snap->stride_qsa_ring = use_rotg4_ ? align64(kRtagBytes + 2u * kRingPlaneBytes) : 0u;
  off = align64(off + static_cast<size_t>(n_qsa_total_) * snap->stride_qsa_ring);

  snap->off_qsa_idx_tail = off;
  snap->stride_qsa_idx_tail = align64(kIdxTailKBytes + 2u * sizeof(int32_t));
  off = align64(off + static_cast<size_t>(n_qsa_total_) * snap->stride_qsa_idx_tail);

  snap->off_dflash_kv = off;
  snap->bytes_dflash_kv = snap->has_dflash ? Q4VkDFlash2::kv_snapshot_bytes() : 0u;
  off = align64(off + snap->bytes_dflash_kv);

  snap->off_logits = off;
  snap->bytes_logits = snap->has_logits ? (static_cast<size_t>(V_) * sizeof(float)) : 0u;
  off = align64(off + snap->bytes_logits);

  snap->host_bytes = std::max<size_t>(64u, off);
  snap->host_buf = alloc_aligned64(snap->host_bytes);
  if (!snap->host_buf) {
    throw std::runtime_error("EngineQwen4Vk::save_state: out of host memory");
  }

  // 1. GDN S & conv states (fast single pool copy when contiguous, per-layer fallback otherwise).
  if (snap->bytes_gdn_S > 0) {
    if (model_.gdn_S_pool.valid() && model_.gdn_S_pool.size >= snap->bytes_gdn_S) {
      read_slice(model_.gdn_S_pool, snap->host_buf + snap->off_gdn_S, snap->bytes_gdn_S);
    } else {
      for (const auto& lw : model_.layers) {
        if (!lw.is_qsa && lw.gdn_idx >= 0 && lw.gdn_S.valid()) {
          read_slice(lw.gdn_S,
                     snap->host_buf + snap->off_gdn_S + static_cast<size_t>(lw.gdn_idx) * kGdnSBytesPerLayer,
                     kGdnSBytesPerLayer);
        }
      }
      for (const auto& pass_slots : model_.loop_slots) {
        for (const auto& sl : pass_slots) {
          if (!sl.is_qsa && sl.gdn_slot_idx >= 0 && sl.gdn_S.valid()) {
            read_slice(sl.gdn_S,
                       snap->host_buf + snap->off_gdn_S + static_cast<size_t>(sl.gdn_slot_idx) * kGdnSBytesPerLayer,
                       kGdnSBytesPerLayer);
          }
        }
      }
    }
  }

  if (snap->bytes_gdn_conv > 0) {
    if (model_.gdn_conv_pool.valid() && model_.gdn_conv_pool.size >= snap->bytes_gdn_conv) {
      read_slice(model_.gdn_conv_pool, snap->host_buf + snap->off_gdn_conv, snap->bytes_gdn_conv);
    } else {
      for (const auto& lw : model_.layers) {
        if (!lw.is_qsa && lw.gdn_idx >= 0 && lw.gdn_conv_st.valid()) {
          read_slice(lw.gdn_conv_st,
                     snap->host_buf + snap->off_gdn_conv + static_cast<size_t>(lw.gdn_idx) * kGdnConvBytesPerLayer,
                     kGdnConvBytesPerLayer);
        }
      }
      for (const auto& pass_slots : model_.loop_slots) {
        for (const auto& sl : pass_slots) {
          if (!sl.is_qsa && sl.gdn_slot_idx >= 0 && sl.gdn_conv_st.valid()) {
            read_slice(sl.gdn_conv_st,
                       snap->host_buf + snap->off_gdn_conv + static_cast<size_t>(sl.gdn_slot_idx) * kGdnConvBytesPerLayer,
                       kGdnConvBytesPerLayer);
          }
        }
      }
    }
  }

  // 2. Layer-1 PLE dilated conv state.
  if (snap->bytes_ple_conv > 0) {
    read_slice(model_.layers[static_cast<size_t>(ple_layer_idx_)].ple_conv_st,
               snap->host_buf + snap->off_ple_conv, snap->bytes_ple_conv);
  }

  // 3. QSA RotG4 rolling rings (`rtag`, `kring`, `vring`) and FP8 indexer tails (base + loop passes).
  auto save_qsa_slot = [&](size_t q, const Q4VkRotG4Layer& rotg4,
                           const VkBufSlice& idx_tail_k,
                           const VkBufSlice& idx_tail_pos0,
                           const VkBufSlice& idx_tail_len) {
    if (use_rotg4_ && rotg4.enabled) {
      uint8_t* dst = snap->host_buf + snap->off_qsa_ring + q * snap->stride_qsa_ring;
      read_slice(rotg4.rtag, dst, kRtagBytes);
      dst += kRtagBytes;
      read_slice(rotg4.kring, dst, kRingPlaneBytes);
      dst += kRingPlaneBytes;
      read_slice(rotg4.vring, dst, kRingPlaneBytes);
    }
    uint8_t* td = snap->host_buf + snap->off_qsa_idx_tail + q * snap->stride_qsa_idx_tail;
    read_slice(idx_tail_k, td, kIdxTailKBytes);
    read_slice(idx_tail_pos0, td + kIdxTailKBytes, sizeof(int32_t));
    read_slice(idx_tail_len, td + kIdxTailKBytes + sizeof(int32_t), sizeof(int32_t));
  };

  for (const auto& lw : model_.layers) {
    if (!lw.is_qsa) continue;
    save_qsa_slot(static_cast<size_t>(lw.qsa_idx), lw.rotg4, lw.idx_tail_k, lw.idx_tail_pos0, lw.idx_tail_len);
  }
  for (const auto& pass_slots : model_.loop_slots) {
    for (const auto& sl : pass_slots) {
      if (!sl.is_qsa) continue;
      save_qsa_slot(static_cast<size_t>(sl.qsa_slot_idx), sl.rotg4, sl.idx_tail_k, sl.idx_tail_pos0, sl.idx_tail_len);
    }
  }

  // 4. DFlash2 KV ring, last logits, loop <think> state, and HybridLookup history.
  if (snap->has_dflash) {
    dflash_->save_kv_snapshot(snap->host_buf + snap->off_dflash_kv);
  }
  if (snap->has_logits) {
    read_slice(model_.scratch.logits, snap->host_buf + snap->off_logits, snap->bytes_logits);
    snap->last_tok_out = last_tok_out_;
  }
  if (snap->has_loop_think) {
    snap->loop_think_state = loop_->get_think_state();
  }
  snap->hybrid_state.resize(hybrid_.host_state_bytes(pos_));
  if (!hybrid_.save_host_state(snap->hybrid_state.data(), snap->hybrid_state.size(), pos_)) {
    throw std::runtime_error("EngineQwen4Vk::save_state: hybrid lookup state mismatch");
  }
  return snap;
}

void EngineQwen4Vk::restore_state(const Q4VkStateSnapshot& snap) {
  if (snap.owner != this) {
    throw std::invalid_argument("EngineQwen4Vk::restore_state: snapshot belongs to a different engine");
  }
  const bool cur_has_ple = (ple_layer_idx_ >= 0 &&
                            static_cast<size_t>(ple_layer_idx_) < model_.layers.size() &&
                            model_.layers[static_cast<size_t>(ple_layer_idx_)].ple_conv_st.valid());
  if (snap.n_gdn_total != n_gdn_total_ || snap.n_qsa_total != n_qsa_total_ ||
      snap.vocab_size != V_ || snap.use_rotg4 != use_rotg4_ ||
      snap.has_ple != cur_has_ple || snap.has_dflash != (dflash_ != nullptr) || !snap.host_buf) {
    throw std::invalid_argument("EngineQwen4Vk::restore_state: snapshot geometry mismatch");
  }
  if (snap.pos < 0 || snap.pos > max_ctx_ ||
      static_cast<size_t>(snap.pos) >= kv_prefix_hash_.size() ||
      kv_prefix_hash_[static_cast<size_t>(snap.pos)] != snap.kv_prefix_hash) {
    throw std::invalid_argument(
        "EngineQwen4Vk::restore_state: prefix KV cache was invalidated by reset or earlier overwrite");
  }

  if (ctx_) ctx_->wait_idle();
  cancel_flag_.store(false, std::memory_order_relaxed);

  constexpr size_t kGdnSBytesPerLayer = 32ull * 128u * 128u * sizeof(float);
  constexpr size_t kGdnConvBytesPerLayer = 8192ull * 3u * sizeof(float);
  constexpr size_t kRtagBytes = static_cast<size_t>(Q4VkRotG4Layer::kRing) * sizeof(int32_t);
  constexpr size_t kRingPlaneBytes =
      static_cast<size_t>(2) * static_cast<size_t>(Q4VkRotG4Layer::kRing) * 256u * sizeof(uint16_t);
  constexpr size_t kIdxTailKBytes = 128u * sizeof(float);

  // 1. Restore GDN S & conv states.
  if (snap.bytes_gdn_S > 0) {
    if (model_.gdn_S_pool.valid() && model_.gdn_S_pool.size >= snap.bytes_gdn_S) {
      write_slice(model_.gdn_S_pool, snap.host_buf + snap.off_gdn_S, snap.bytes_gdn_S);
    } else {
      for (const auto& lw : model_.layers) {
        if (!lw.is_qsa && lw.gdn_idx >= 0 && lw.gdn_S.valid()) {
          write_slice(lw.gdn_S,
                      snap.host_buf + snap.off_gdn_S + static_cast<size_t>(lw.gdn_idx) * kGdnSBytesPerLayer,
                      kGdnSBytesPerLayer);
        }
      }
      for (const auto& pass_slots : model_.loop_slots) {
        for (const auto& sl : pass_slots) {
          if (!sl.is_qsa && sl.gdn_slot_idx >= 0 && sl.gdn_S.valid()) {
            write_slice(sl.gdn_S,
                        snap.host_buf + snap.off_gdn_S + static_cast<size_t>(sl.gdn_slot_idx) * kGdnSBytesPerLayer,
                        kGdnSBytesPerLayer);
          }
        }
      }
    }
  }

  if (snap.bytes_gdn_conv > 0) {
    if (model_.gdn_conv_pool.valid() && model_.gdn_conv_pool.size >= snap.bytes_gdn_conv) {
      write_slice(model_.gdn_conv_pool, snap.host_buf + snap.off_gdn_conv, snap.bytes_gdn_conv);
    } else {
      for (const auto& lw : model_.layers) {
        if (!lw.is_qsa && lw.gdn_idx >= 0 && lw.gdn_conv_st.valid()) {
          write_slice(lw.gdn_conv_st,
                      snap.host_buf + snap.off_gdn_conv + static_cast<size_t>(lw.gdn_idx) * kGdnConvBytesPerLayer,
                      kGdnConvBytesPerLayer);
        }
      }
      for (const auto& pass_slots : model_.loop_slots) {
        for (const auto& sl : pass_slots) {
          if (!sl.is_qsa && sl.gdn_slot_idx >= 0 && sl.gdn_conv_st.valid()) {
            write_slice(sl.gdn_conv_st,
                        snap.host_buf + snap.off_gdn_conv + static_cast<size_t>(sl.gdn_slot_idx) * kGdnConvBytesPerLayer,
                        kGdnConvBytesPerLayer);
          }
        }
      }
    }
  }

  // 2. Restore Layer-1 PLE dilated conv state.
  if (snap.bytes_ple_conv > 0) {
    write_slice(model_.layers[static_cast<size_t>(ple_layer_idx_)].ple_conv_st,
                snap.host_buf + snap.off_ple_conv, snap.bytes_ple_conv);
  }

  // 3. Restore QSA RotG4 rings & FP8 indexer tails.
  auto restore_qsa_slot = [&](size_t q, const Q4VkRotG4Layer& rotg4,
                              const VkBufSlice& idx_tail_k,
                              const VkBufSlice& idx_tail_pos0,
                              const VkBufSlice& idx_tail_len) {
    if (use_rotg4_ && rotg4.enabled) {
      const uint8_t* src = snap.host_buf + snap.off_qsa_ring + q * snap.stride_qsa_ring;
      write_slice(rotg4.rtag, src, kRtagBytes);
      src += kRtagBytes;
      write_slice(rotg4.kring, src, kRingPlaneBytes);
      src += kRingPlaneBytes;
      write_slice(rotg4.vring, src, kRingPlaneBytes);
    }
    const uint8_t* ts = snap.host_buf + snap.off_qsa_idx_tail + q * snap.stride_qsa_idx_tail;
    write_slice(idx_tail_k, ts, kIdxTailKBytes);
    write_slice(idx_tail_pos0, ts + kIdxTailKBytes, sizeof(int32_t));
    write_slice(idx_tail_len, ts + kIdxTailKBytes + sizeof(int32_t), sizeof(int32_t));
  };

  for (const auto& lw : model_.layers) {
    if (!lw.is_qsa) continue;
    restore_qsa_slot(static_cast<size_t>(lw.qsa_idx), lw.rotg4, lw.idx_tail_k, lw.idx_tail_pos0, lw.idx_tail_len);
  }
  for (const auto& pass_slots : model_.loop_slots) {
    for (const auto& sl : pass_slots) {
      if (!sl.is_qsa) continue;
      restore_qsa_slot(static_cast<size_t>(sl.qsa_slot_idx), sl.rotg4, sl.idx_tail_k, sl.idx_tail_pos0, sl.idx_tail_len);
    }
  }

  // 4. Restore DFlash2 KV ring, last logits, PLE ctx2, and loop <think> state.
  if (snap.has_dflash) {
    dflash_->restore_kv_snapshot(snap.host_buf + snap.off_dflash_kv, snap.dflash_kv_pos);
  }
  if (snap.has_logits) {
    write_slice(model_.scratch.logits, snap.host_buf + snap.off_logits, snap.bytes_logits);
    last_tok_out_ = snap.last_tok_out;
    if (model_.scratch.tok_out.valid()) {
      write_slice(model_.scratch.tok_out, &last_tok_out_, sizeof(int32_t));
    }
  } else {
    last_tok_out_ = 0;
  }

  ple_ctx2_h_[0] = snap.ple_ctx2[0];
  ple_ctx2_h_[1] = snap.ple_ctx2[1];
  if (model_.scratch.ple_ctx2.valid()) {
    write_slice(model_.scratch.ple_ctx2, ple_ctx2_h_, sizeof(ple_ctx2_h_));
  }
  if (snap.has_loop_think && loop_ && loop_->on()) {
    loop_->set_think_state(snap.loop_think_state);
  }

  pos_ = snap.pos;
  rope_delta_ = snap.rope_delta;
  logits_dirty_ = false;
  last_logits_slot_ = 0;
  rng_.reseed(samp_cfg_.seed);

  // 5. Restore HybridLookup state cleanly using upstream HybridSpecController serialization.
  std::string why;
  if (!hybrid_.load_host_state(snap.hybrid_state.data(), snap.hybrid_state.size(), snap.pos, &why)) {
    throw std::runtime_error("EngineQwen4Vk::restore_state: " + why);
  }
}

}  // namespace yskn_q4_vk
