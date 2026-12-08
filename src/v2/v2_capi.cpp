// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
//
// Unified YASAKANI v2 Control-Plane C99 ABI Implementation.
// Wraps Engine35 and EngineGemma4 via yskn::IEngine adapters and exposes a
// thread-safe factory registry for external engine adapters (e.g. Qwen4, Inkling-2).

#include "yskn_v2_abi.h"
#include "core/iengine.hpp"
#include "engine35.hpp"
#include "engine_gemma4.hpp"
#include "gpu_caps.hpp"

#include <cuda_runtime.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

struct yskn_v2_engine {
  std::unique_ptr<yskn::IEngine> eng;
  int dev = -1;
};

namespace {

thread_local std::string g_v2_err;

struct V2StatusError : public std::runtime_error {
  int32_t code;
  V2StatusError(int32_t status_code, const std::string& msg)
      : std::runtime_error(msg), code(status_code) {}
};

inline void clear_v2_err() noexcept {
  g_v2_err.clear();
}

inline int32_t set_v2_err(int32_t code, const std::string& msg) {
  g_v2_err = msg;
  return code;
}

std::string to_lower_ascii(const std::string& s) {
  std::string out = s;
  for (char& ch : out) {
    ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  }
  return out;
}

int32_t map_v2_exception(const std::exception& ex) {
  g_v2_err = ex.what();
  if (const auto* se = dynamic_cast<const V2StatusError*>(&ex)) {
    return se->code;
  }
  if (dynamic_cast<const std::bad_alloc*>(&ex) != nullptr) {
    return YSKN_V2_ERR_OOM;
  }
  const std::string low = to_lower_ascii(g_v2_err);
  if (low.find("cancelled") != std::string::npos || low.find("canceled") != std::string::npos) {
    return YSKN_V2_ERR_CANCELLED;
  }
  if (low.find("context overflow") != std::string::npos ||
      low.find("exceeds max_ctx") != std::string::npos ||
      low.find("ctx overflow") != std::string::npos) {
    return YSKN_V2_ERR_CTX_OVERFLOW;
  }
  if (low.find("out of memory") != std::string::npos ||
      low.find("memory allocation") != std::string::npos) {
    return YSKN_V2_ERR_OOM;
  }
  if (low.find("not supported") != std::string::npos ||
      low.find("unsupported") != std::string::npos) {
    return YSKN_V2_ERR_UNSUPPORTED_CAP;
  }
  if (low.find("cuda") != std::string::npos ||
      low.find("hip") != std::string::npos ||
      low.find("rocm") != std::string::npos ||
      low.find("gpu") != std::string::npos) {
    return YSKN_V2_ERR_BACKEND;
  }
  if (low.find("null") != std::string::npos ||
      low.find("bad arg") != std::string::npos ||
      low.find("invalid") != std::string::npos ||
      low.find("out of range") != std::string::npos ||
      low.find("must be") != std::string::npos) {
    return YSKN_V2_ERR_INVALID_ARG;
  }
  return YSKN_V2_ERR_BACKEND;
}

// Ensures the calling host thread targets the engine's GPU before any CUDA/HIP call.
// Intentionally does NOT restore device 0 on scope exit so worker threads bound to
// GPU >= 1 never create an unwanted context on GPU 0.
struct DevGuard {
  explicit DevGuard(int dev) {
    if (dev < 0) return;
    const cudaError_t r = cudaSetDevice(dev);
    if (r != cudaSuccess) {
      throw V2StatusError(
          YSKN_V2_ERR_BACKEND,
          "yskn_v2: cudaSetDevice(" + std::to_string(dev) +
              ") failed: " + cudaGetErrorString(r));
    }
  }
};

inline void require_engine(const yskn_v2_engine* e, const char* fn_name) {
  if (!e || !e->eng) {
    throw V2StatusError(YSKN_V2_ERR_INVALID_ARG, std::string(fn_name) + ": null engine handle");
  }
}

// ---------------------------------------------------------------------------
// External v2 engine factory registry (for Qwen4 / Inkling-2 adapters)
// ---------------------------------------------------------------------------
struct FactoryEntry {
  std::string name;
  yskn::V2EngineFactory fn;
};

std::mutex& factory_mutex() {
  static std::mutex m;
  return m;
}

std::vector<FactoryEntry>& factory_registry() {
  static std::vector<FactoryEntry> reg;
  return reg;
}

// ---------------------------------------------------------------------------
// Engine35Adapter (Qwen3.5)
// ---------------------------------------------------------------------------
class Engine35Adapter final : public yskn::IEngine,
                              public yskn::ISpeculativeEngine,
                              public yskn::IMultiStreamEngine,
                              public yskn::IVisionEngine,
                              public yskn::ISteerableEngine {
 public:
  Engine35Adapter(std::unique_ptr<yskn::Engine35> eng,
                  int dev_id,
                  int32_t hidden_size,
                  int32_t num_layers)
      : eng_(std::move(eng)),
        dev_id_(dev_id),
        hidden_size_(hidden_size),
        num_layers_(num_layers) {}

  yskn::EngineInfo info() const noexcept override {
    yskn::EngineInfo out{};
    out.arch = "qwen3_5";
    out.kv_format = "rotg4";
    out.vocab_size = static_cast<int32_t>(eng_->vocab());
    out.hidden_size = hidden_size_;
    out.num_layers = num_layers_;
    out.max_ctx = static_cast<int32_t>(eng_->max_ctx());
    out.tp_size = static_cast<int32_t>(eng_->tp_size());
    out.caps = capabilities();
    return out;
  }

  uint64_t capabilities() const noexcept override {
    uint64_t c = YSKN_CAP_ROTG4_KV |
                 YSKN_CAP_VERIFY_COMMIT |
                 YSKN_CAP_TRUNCATE |
                 YSKN_CAP_SUPPRESS |
                 YSKN_CAP_STEER |
                 YSKN_CAP_MID_PREFILL_CANCEL |
                 YSKN_CAP_VISION |
                 YSKN_CAP_TP2 |
                 YSKN_CAP_PACKED_DENSE |
                 YSKN_CAP_EXACT_SUM |
                 YSKN_CAP_LOOP_WEIGHTS;
    if (eng_->snap_slots_max() > 0) c |= YSKN_CAP_PREFIX_CACHE;
    if (eng_->tp_size() == 1) {
      c |= YSKN_CAP_MULTISTREAM | YSKN_CAP_MS_SAVE_RESTORE;
    }
    if (eng_->has_draft()) c |= YSKN_CAP_SPEC_MTP;
    if (eng_->has_bdraft()) c |= YSKN_CAP_SPEC_DFLASH2;
    if (eng_->hcap_on()) c |= YSKN_CAP_SPEC_TREE;
    if (eng_->wide_ok()) c |= YSKN_CAP_WIDE_COPY;
#if defined(YSKN_HIP) || defined(__HIP_PLATFORM_AMD__)
    c |= YSKN_CAP_HIP_BACKEND;
#endif
    return c & YSKN_CAP_KNOWN_MASK;
  }

  int device_id() const noexcept override { return dev_id_; }
  int32_t position() const noexcept override { return static_cast<int32_t>(eng_->position()); }
  void request_cancel() noexcept override { eng_->request_cancel(); }
  void clear_cancel() noexcept override { eng_->clear_cancel(); }

  void reset() override {
    eng_->ms_gate();
    eng_->reset();
    seq_.clear();
    front_tok_ = -1;
    pending_verify_.clear();
    pending_argmax_.clear();
    mtp_prev_a_ = -1;
  }

  int32_t prefill(const int32_t* ids, int32_t n) override {
    if (!ids || n < 1) {
      throw V2StatusError(YSKN_V2_ERR_INVALID_ARG, "prefill: ids must be non-null and n >= 1");
    }
    eng_->ms_gate();
    eng_->clear_cancel();
    if (eng_->position() == 0) {
      seq_.clear();
      front_tok_ = -1;
    } else if (static_cast<int>(seq_.size()) != eng_->position()) {
      seq_.clear();
      front_tok_ = -1;
    }
    const bool track_seq = (static_cast<int>(seq_.size()) == eng_->position());
    pending_verify_.clear();
    pending_argmax_.clear();
    mtp_prev_a_ = -1;
    const int32_t first = static_cast<int32_t>(eng_->prefill(ids, n));
    if (track_seq) {
      seq_.insert(seq_.end(), ids, ids + n);
      front_tok_ = first;
      if (static_cast<int>(seq_.size()) == eng_->position()) {
        eng_->snap_set_seq(seq_.data(), static_cast<int>(seq_.size()));
        if (eng_->snap_slots_max() > 0) {
          (void)eng_->snap_save_at(static_cast<int>(seq_.size()));
        }
        eng_->snap_note(seq_.data(), static_cast<int>(seq_.size()), front_tok_);
      }
    }
    return first;
  }

  int32_t step(int32_t token_id, float* out_logits_opt) override {
    eng_->ms_gate();
    const int pos0 = eng_->position();
    if (pos0 == 0) {
      seq_.clear();
      front_tok_ = -1;
    }
    const bool track_seq = (static_cast<int>(seq_.size()) == pos0);
    int32_t next_tok = 0;
    eng_->verify(&token_id, 1, /*use_graph=*/1, &next_tok, nullptr, nullptr);
    if (out_logits_opt) {
      eng_->logits(out_logits_opt);
    }
    if (eng_->has_draft()) {
      eng_->hist_store(pos0, 1);
    }
    eng_->commit(0);
    if (eng_->has_bdraft()) {
      eng_->bdraft_step(1, pos0, /*draft=*/0, /*use_graph=*/1);
    }
    mtp_prev_a_ = 0;
    pending_verify_.clear();
    pending_argmax_.clear();
    if (track_seq && static_cast<int>(seq_.size()) + 1 == eng_->position()) {
      seq_.push_back(token_id);
      front_tok_ = next_tok;
      eng_->snap_set_seq(seq_.data(), static_cast<int>(seq_.size()));
      eng_->snap_note(seq_.data(), static_cast<int>(seq_.size()), front_tok_);
    } else {
      seq_.clear();
      front_tok_ = -1;
    }
    return next_tok;
  }

  void verify(const int32_t* ids, const int32_t* targets_opt, int32_t M,
              bool use_graph, yskn::VerifyResult& out) override {
    if (!ids || M < 1) {
      throw V2StatusError(YSKN_V2_ERR_INVALID_ARG, "verify: ids must be non-null and M >= 1");
    }
    eng_->ms_gate();
    pending_argmax_.resize(static_cast<size_t>(M));
    int32_t* am_dst = out.argmax ? out.argmax : pending_argmax_.data();
    eng_->verify(ids, M, use_graph ? 1 : 0, am_dst, out.top_ids, out.top_vals,
                 targets_opt, out.nll);
    pending_verify_.assign(ids, ids + M);
    if (out.argmax) {
      std::memcpy(pending_argmax_.data(), out.argmax, static_cast<size_t>(M) * sizeof(int32_t));
    }
  }

  void commit(int32_t n_accept) override {
    eng_->ms_gate();
    const int pos0 = eng_->position();
    if (eng_->has_draft() && n_accept >= 0 && n_accept < static_cast<int32_t>(pending_verify_.size())) {
      eng_->hist_store(pos0, n_accept + 1);
    }
    eng_->commit(n_accept);
    mtp_prev_a_ = n_accept;
    if (static_cast<int>(seq_.size()) == pos0 &&
        n_accept >= 0 && n_accept < static_cast<int32_t>(pending_verify_.size())) {
      seq_.insert(seq_.end(), pending_verify_.begin(), pending_verify_.begin() + (n_accept + 1));
      front_tok_ = (n_accept < static_cast<int32_t>(pending_argmax_.size()))
                       ? pending_argmax_[static_cast<size_t>(n_accept)]
                       : -1;
      eng_->snap_set_seq(seq_.data(), static_cast<int>(seq_.size()));
      eng_->snap_note(seq_.data(), static_cast<int>(seq_.size()), front_tok_);
    } else {
      seq_.clear();
      front_tok_ = -1;
    }
    pending_verify_.clear();
    pending_argmax_.clear();
  }

  void truncate(int32_t new_pos) override {
    eng_->ms_gate();
    const int32_t cur = static_cast<int32_t>(eng_->position());
    if (new_pos < 0 || new_pos > cur) {
      throw V2StatusError(YSKN_V2_ERR_INVALID_ARG, "truncate: new_pos out of range");
    }
    pending_verify_.clear();
    pending_argmax_.clear();
    if (new_pos == cur) return;
    if (new_pos == 0) {
      reset();
      return;
    }
    eng_->snap_trim(new_pos);
    const int sl = eng_->snap_best(new_pos);
    if (sl >= 0 && eng_->snap_slot_pos(sl) == new_pos) {
      eng_->snap_load_slot(sl);
      mtp_prev_a_ = -1;
      if (static_cast<int32_t>(seq_.size()) >= new_pos) {
        front_tok_ = (static_cast<int32_t>(seq_.size()) > new_pos)
                         ? seq_[static_cast<size_t>(new_pos)]
                         : -1;
        seq_.resize(static_cast<size_t>(new_pos));
        eng_->snap_set_seq(seq_.data(), new_pos);
        eng_->snap_note(seq_.data(), new_pos, front_tok_);
      }
      return;
    }
    if (sl >= 0 && static_cast<int32_t>(seq_.size()) >= new_pos) {
      const int base_pos = eng_->snap_slot_pos(sl);
      eng_->snap_load_slot(sl);
      const int32_t next_tok = static_cast<int32_t>(
          eng_->prefill(seq_.data() + base_pos, new_pos - base_pos));
      seq_.resize(static_cast<size_t>(new_pos));
      front_tok_ = next_tok;
      mtp_prev_a_ = -1;
      eng_->snap_set_seq(seq_.data(), new_pos);
      if (eng_->snap_slots_max() > 0) {
        (void)eng_->snap_save_at(new_pos);
      }
      eng_->snap_note(seq_.data(), new_pos, front_tok_);
      return;
    }
    if (static_cast<int32_t>(seq_.size()) >= new_pos) {
      std::vector<int32_t> prefix(seq_.begin(), seq_.begin() + new_pos);
      eng_->reset();
      const int32_t next_tok = static_cast<int32_t>(eng_->prefill(prefix.data(), new_pos));
      seq_ = std::move(prefix);
      front_tok_ = next_tok;
      mtp_prev_a_ = -1;
      eng_->snap_set_seq(seq_.data(), new_pos);
      if (eng_->snap_slots_max() > 0) {
        (void)eng_->snap_save_at(new_pos);
      }
      eng_->snap_note(seq_.data(), new_pos, front_tok_);
      return;
    }
    throw V2StatusError(
        YSKN_V2_ERR_UNSUPPORTED_CAP,
        "truncate: qwen3_5 has no matching snapshot or tracked token history for new_pos");
  }

  void copy_logits(int32_t row0, int32_t n_rows, float* out) override {
    if (!out || row0 < 0 || n_rows < 1) {
      throw V2StatusError(YSKN_V2_ERR_INVALID_ARG, "logits: invalid row range or null output");
    }
    eng_->ms_gate();
    eng_->logits_rows(row0, n_rows, out);
  }

  void set_suppress(const int32_t* ids, int32_t n) override {
    if (n < 0 || (n > 0 && !ids)) {
      throw V2StatusError(YSKN_V2_ERR_INVALID_ARG, "set_suppress: invalid token list");
    }
    eng_->ms_gate();
    eng_->set_suppress(ids, n);
  }

  int set_opt(int32_t key, int32_t value) override {
    eng_->ms_gate();
    eng_->set_opt(key, value);
    return YSKN_V2_OK;
  }

  int state_hash(uint64_t* out, int32_t max_out) override {
    if (!out || max_out < 1) {
      throw V2StatusError(YSKN_V2_ERR_INVALID_ARG, "state_hash: invalid output buffer");
    }
    eng_->ms_gate();
    return eng_->state_hash(out, max_out);
  }

  // --- Mixin accessors ---
  yskn::ISpeculativeEngine*       as_speculative()       noexcept override { return this; }
  const yskn::ISpeculativeEngine* as_speculative() const noexcept override { return this; }
  yskn::IMultiStreamEngine*       as_multistream()       noexcept override {
    return (eng_->tp_size() == 1) ? this : nullptr;
  }
  const yskn::IMultiStreamEngine* as_multistream() const noexcept override {
    return (eng_->tp_size() == 1) ? this : nullptr;
  }
  yskn::IVisionEngine*            as_vision()            noexcept override { return this; }
  const yskn::IVisionEngine*      as_vision()      const noexcept override { return this; }
  yskn::ISteerableEngine*         as_steerable()         noexcept override { return this; }
  const yskn::ISteerableEngine*   as_steerable()   const noexcept override { return this; }

  // --- ISteerableEngine ---
  void steer_add(const char* spec_utf8) override {
    if (!spec_utf8 || !spec_utf8[0]) {
      throw V2StatusError(YSKN_V2_ERR_INVALID_ARG, "steer_add: empty spec");
    }
    eng_->ms_gate();
    eng_->steer_add(spec_utf8);
  }

  void steer_clear() noexcept override {
    try {
      eng_->ms_gate();
    } catch (...) {
    }
    eng_->steer_clear();
  }

  int32_t steer_count() const noexcept override {
    return static_cast<int32_t>(eng_->steer_count());
  }

  uint64_t steer_vram_bytes() const noexcept override {
    return static_cast<uint64_t>(eng_->steer_vram_bytes());
  }

  // --- ISpeculativeEngine ---
  int32_t load_drafter(const char* path, const char* head_ids_opt) override {
    if (!path || !path[0]) {
      throw V2StatusError(YSKN_V2_ERR_INVALID_ARG, "load_drafter: empty path");
    }
    eng_->ms_gate();
    if (head_ids_opt && head_ids_opt[0]) {
      eng_->load_draft(path, head_ids_opt);
    } else {
      std::string draft_arch;
      try {
        yskn::Container probe;
        probe.open(path);
        draft_arch = probe.model.arch;
      } catch (...) {
      }
      if (draft_arch == "qwen3_5_mtp") {
        eng_->load_draft(path, "");
      } else {
        eng_->load_bdraft(path);
      }
    }
    return YSKN_V2_OK;
  }

  bool has_drafter() const noexcept override {
    return eng_->has_bdraft() || eng_->has_draft();
  }

  int32_t draft_step(int32_t n_ctx, int32_t pos_ctx, int32_t draft, int32_t use_graph) override {
    eng_->ms_gate();
    if (eng_->has_bdraft()) {
      eng_->bdraft_step(n_ctx, pos_ctx, draft, use_graph);
      return YSKN_V2_OK;
    }
    if (eng_->has_draft()) {
      if (n_ctx < 0 || draft < 0 || draft > 2 ||
          (n_ctx > 0 && (pos_ctx < 0 || pos_ctx + n_ctx > eng_->max_ctx()))) {
        throw V2StatusError(YSKN_V2_ERR_INVALID_ARG, "draft_step: invalid context or draft arguments");
      }
      if (n_ctx == 0 && draft == 0) return YSKN_V2_OK;
      const int steps = (draft == 0) ? 0 : ((draft >= 2) ? 15 : 7);
      const int mode = (n_ctx > 0 && mtp_prev_a_ >= 0) ? 1 : 0;
      const int a = (mode == 1) ? std::max(0, std::min<int>(mtp_prev_a_, n_ctx - 1)) : 0;
      if (draft > 0 || mode == 1) {
        eng_->draft_round(mode, a, steps, use_graph);
        mtp_prev_a_ = -1;
      }
      return YSKN_V2_OK;
    }
    throw V2StatusError(YSKN_V2_ERR_UNSUPPORTED_CAP, "draft_step: no drafter loaded");
  }

  int32_t draft_propose(int32_t use_graph, int32_t* out_drafts, int32_t max_drafts) override {
    if (!out_drafts || max_drafts < 1) {
      throw V2StatusError(YSKN_V2_ERR_INVALID_ARG, "draft_propose: invalid output buffer");
    }
    eng_->ms_gate();
    if (eng_->has_bdraft()) {
      eng_->bdraft_draft(use_graph);
      std::vector<int32_t> tmp(64, 0);
      const int n = eng_->bdraft_out(tmp.data());
      const int copy_n = std::min(n, static_cast<int>(max_drafts));
      if (copy_n > 0) {
        std::memcpy(out_drafts, tmp.data(), static_cast<size_t>(copy_n) * sizeof(int32_t));
      }
      return static_cast<int32_t>(copy_n);
    }
    if (eng_->has_draft()) {
      const int steps = std::min<int>(static_cast<int>(max_drafts), 15);
      const int mode = (mtp_prev_a_ >= 0) ? 1 : 0;
      const int a = (mode == 1) ? mtp_prev_a_ : 0;
      eng_->draft_round(mode, a, steps, use_graph);
      mtp_prev_a_ = -1;
      const int avail = std::max(0, std::min(steps, eng_->max_ctx() - eng_->position()));
      for (int k = 0; k < avail; ++k) {
        out_drafts[k] = eng_->get_verify_token(k + 1);
      }
      return static_cast<int32_t>(avail);
    }
    throw V2StatusError(YSKN_V2_ERR_UNSUPPORTED_CAP, "draft_propose: no drafter loaded");
  }

  // --- IVisionEngine ---
  int32_t vision_set_features(const uint16_t* bf16_feats,
                              const int32_t* slots, int32_t n_image,
                              const int32_t* positions, int32_t n_prompt,
                              int32_t delta) override {
    eng_->ms_gate();
    eng_->set_visual(bf16_feats, slots, n_image, positions, n_prompt, delta);
    return YSKN_V2_OK;
  }

  // --- IMultiStreamEngine ---
  int32_t ms_info(int64_t* out, int32_t max_out, int32_t* n_out) override {
    if (!n_out || max_out < 0 || (max_out > 0 && !out)) {
      throw V2StatusError(YSKN_V2_ERR_INVALID_ARG, "ms_info: invalid output arguments");
    }
    *n_out = static_cast<int32_t>(eng_->ms_info(out, max_out));
    return YSKN_V2_OK;
  }

  int32_t ms_bind(const int32_t* cap_slots, int32_t n_slots, int32_t flags) override {
    if (flags != 0) {
      throw V2StatusError(YSKN_V2_ERR_INVALID_ARG, "ms_bind: unsupported flags (must be 0)");
    }
    if (n_slots < 1 || n_slots > 64) {
      throw V2StatusError(YSKN_V2_ERR_INVALID_ARG, "ms_bind: n_slots must be in 1..64");
    }
    if (cap_slots) {
      for (int32_t i = 0; i < n_slots; ++i) {
        if (cap_slots[i] < 0) {
          throw V2StatusError(YSKN_V2_ERR_INVALID_ARG, "ms_bind: negative cap_slots entry");
        }
        if (cap_slots[i] > eng_->max_ctx()) {
          throw V2StatusError(YSKN_V2_ERR_CTX_OVERFLOW, "ms_bind: cap_slots entry exceeds max_ctx");
        }
      }
    }
    eng_->ms_bind(nullptr, 0, n_slots, cap_slots);
    return YSKN_V2_OK;
  }

  int32_t ms_opt(int32_t key, int32_t value) override {
    eng_->ms_opt(key, value);
    return YSKN_V2_OK;
  }

  int32_t ms_load(int32_t slot, const int32_t* src_opt) override {
    if (src_opt != nullptr && *src_opt >= 0) {
      throw V2StatusError(
          YSKN_V2_ERR_UNSUPPORTED_CAP,
          "ms_load: cross-slot copy not supported; pass src_opt=NULL to load from carrier");
    }
    eng_->ms_load(slot, eng_.get());
    return YSKN_V2_OK;
  }

  int32_t ms_unload(int32_t slot, int32_t* dst_opt, int32_t flags) override {
    if (flags != 0) {
      throw V2StatusError(YSKN_V2_ERR_INVALID_ARG, "ms_unload: unsupported flags (must be 0)");
    }
    eng_->ms_unload_v2(slot, dst_opt, &seq_, &front_tok_);
    pending_verify_.clear();
    pending_argmax_.clear();
    mtp_prev_a_ = -1;
    return YSKN_V2_OK;
  }

  int32_t ms_set_sampling(int32_t slot,
                          int32_t temp_x1000, int32_t top_p_x1000, int32_t top_k,
                          int32_t min_p_x1000, int32_t sampler, uint32_t seed) override {
    eng_->ms_set_sampling(slot, temp_x1000, top_p_x1000, top_k, min_p_x1000, sampler, seed);
    return YSKN_V2_OK;
  }

  int32_t ms_draft(int32_t n_slots, const int32_t* slots,
                   int32_t* out_layout, int32_t* out_toks, int32_t max_rows) override {
    if (!slots || !out_toks || n_slots < 1 || max_rows < 0 ||
        (max_rows > 0 && n_slots > max_rows)) {
      throw V2StatusError(YSKN_V2_ERR_INVALID_ARG, "ms_draft: invalid slot or token buffer");
    }
    bool has_adj_dup = false;
    for (int32_t i = 1; i < n_slots; ++i) {
      if (slots[i] == slots[i - 1]) {
        has_adj_dup = true;
        break;
      }
    }
    std::vector<int32_t> layout;
    if (has_adj_dup || max_rows == n_slots) {
      if (n_slots > 16) {
        throw V2StatusError(YSKN_V2_ERR_INVALID_ARG, "ms_draft: layout exceeds 16 rows");
      }
      layout.assign(slots, slots + n_slots);
    } else {
      const int budget = (max_rows > 0) ? std::min<int>(max_rows, 16) : std::min<int>(n_slots * 8, 16);
      if (n_slots > budget) {
        throw V2StatusError(YSKN_V2_ERR_INVALID_ARG, "ms_draft: n_slots exceeds row budget");
      }
      layout.reserve(static_cast<size_t>(budget));
      const int base = budget / n_slots;
      const int extra = budget % n_slots;
      for (int32_t i = 0; i < n_slots; ++i) {
        const int s = slots[i];
        for (int32_t j = 0; j < i; ++j) {
          if (slots[j] == s) {
            throw V2StatusError(YSKN_V2_ERR_INVALID_ARG, "ms_draft: duplicate non-adjacent slot");
          }
        }
        (void)eng_->ms_slot_front(s);
        const int rem = eng_->ms_slot_cap(s) - eng_->ms_slot_pos(s);
        if (rem < 1) {
          throw V2StatusError(YSKN_V2_ERR_CTX_OVERFLOW, "ms_draft: context overflow");
        }
        const int L = std::min(base + (i < extra ? 1 : 0), rem);
        for (int k = 0; k < L; ++k) layout.push_back(s);
      }
    }
    const int M = static_cast<int>(layout.size());
    std::vector<int32_t> in_toks(static_cast<size_t>(M), 0);
    for (int r = 0; r < M;) {
      const int s = layout[static_cast<size_t>(r)];
      const int32_t front = eng_->ms_slot_front(s);
      in_toks[static_cast<size_t>(r)] = (front >= 0) ? front : out_toks[r];
      int L = 1;
      while (r + L < M && layout[static_cast<size_t>(r + L)] == s) ++L;
      r += L;
    }
    eng_->ms_draft(M, layout.data(), in_toks.data(), nullptr, /*use_graph=*/1);
    eng_->ms_draft_read(M, out_toks);
    if (out_layout) {
      std::memcpy(out_layout, layout.data(), static_cast<size_t>(M) * sizeof(int32_t));
      if (max_rows > M) {
        std::fill(out_layout + M, out_layout + max_rows, -1);
      }
    }
    return YSKN_V2_OK;
  }

  int32_t ms_step(int32_t n_rows, const int32_t* layout,
                  const int32_t* toks, int32_t flags,
                  int32_t* out_am, int32_t* out_top_ids,
                  float* out_top_vals, double* out_ms) override {
    if (!layout || n_rows < 1 || n_rows > 16) {
      throw V2StatusError(YSKN_V2_ERR_INVALID_ARG, "ms_step: invalid layout or n_rows");
    }
    ms_step_toks_.resize(static_cast<size_t>(n_rows));
    using clk = std::chrono::steady_clock;
    using ms_dur = std::chrono::duration<double, std::milli>;
    const auto t0 = clk::now();
    eng_->ms_step(n_rows, layout, toks, (flags & 1), out_am, out_top_ids, out_top_vals, ms_step_toks_.data());
    const auto t1 = clk::now();
    if (out_ms) {
      *out_ms = ms_dur(t1 - t0).count();
    }
    return YSKN_V2_OK;
  }

  int32_t ms_commit(int32_t n_slots, const int32_t* slots, const int32_t* n_acc) override {
    if (n_slots < 0 || (n_slots > 0 && (!slots || !n_acc))) {
      throw V2StatusError(YSKN_V2_ERR_INVALID_ARG, "ms_commit: invalid slot or accept array");
    }
    eng_->ms_commit(n_slots, slots, n_acc);
    return YSKN_V2_OK;
  }

  int32_t ms_flush() override {
    eng_->ms_flush();
    return YSKN_V2_OK;
  }

  int32_t ms_save_bytes(int32_t slot, uint64_t* out_bytes) override {
    if (!out_bytes) {
      throw V2StatusError(YSKN_V2_ERR_INVALID_ARG, "ms_save_bytes: null out_bytes");
    }
    *out_bytes = static_cast<uint64_t>(eng_->ms_save_bytes(slot));
    return YSKN_V2_OK;
  }

  int32_t ms_save(int32_t slot, void* dst, uint64_t cap, uint64_t* out_bytes) override {
    if (!out_bytes || (cap > 0 && !dst)) {
      throw V2StatusError(YSKN_V2_ERR_INVALID_ARG, "ms_save: invalid buffer or out_bytes");
    }
    *out_bytes = static_cast<uint64_t>(
        eng_->ms_save(slot, static_cast<uint8_t*>(dst), static_cast<size_t>(cap)));
    return YSKN_V2_OK;
  }

  int32_t ms_restore(int32_t slot, const void* src, uint64_t bytes) override {
    if (bytes > 0 && !src) {
      throw V2StatusError(YSKN_V2_ERR_INVALID_ARG, "ms_restore: null src buffer");
    }
    eng_->ms_restore(slot, static_cast<const uint8_t*>(src), static_cast<size_t>(bytes));
    return YSKN_V2_OK;
  }

 private:
  std::unique_ptr<yskn::Engine35> eng_;
  int dev_id_ = 0;
  int32_t hidden_size_ = 0;
  int32_t num_layers_ = 0;
  std::vector<int32_t> seq_;
  int32_t front_tok_ = -1;
  std::vector<int32_t> pending_verify_;
  std::vector<int32_t> pending_argmax_;
  std::vector<int32_t> ms_step_toks_;
  int32_t mtp_prev_a_ = -1;
};

// ---------------------------------------------------------------------------
// EngineGemma4Adapter (Gemma 4)
// ---------------------------------------------------------------------------
class EngineGemma4Adapter final : public yskn::IEngine,
                                  public yskn::ISpeculativeEngine,
                                  public yskn::ISteerableEngine {
 public:
  EngineGemma4Adapter(std::unique_ptr<yskn::EngineGemma4> eng,
                      int dev_id,
                      int32_t hidden_size,
                      int32_t num_layers)
      : eng_(std::move(eng)),
        dev_id_(dev_id),
        hidden_size_(hidden_size),
        num_layers_(num_layers) {}

  yskn::EngineInfo info() const noexcept override {
    yskn::EngineInfo out{};
    out.arch = "gemma4";
    out.kv_format = "rotg4";
    out.vocab_size = static_cast<int32_t>(eng_->vocab());
    out.hidden_size = hidden_size_;
    out.num_layers = num_layers_;
    out.max_ctx = static_cast<int32_t>(eng_->max_ctx());
    out.tp_size = 1;
    out.caps = capabilities();
    return out;
  }

  uint64_t capabilities() const noexcept override {
    uint64_t c = YSKN_CAP_ROTG4_KV |
                 YSKN_CAP_VERIFY_COMMIT |
                 YSKN_CAP_TRUNCATE |
                 YSKN_CAP_SUPPRESS |
                 YSKN_CAP_STEER |
                 YSKN_CAP_MID_PREFILL_CANCEL |
                 YSKN_CAP_PACKED_DENSE |
                 YSKN_CAP_EXACT_SUM;
    if (eng_->snap_slots_max() > 0) c |= YSKN_CAP_PREFIX_CACHE;
    if (eng_->wide_ok()) c |= YSKN_CAP_WIDE_COPY;
    if (eng_->has_bdraft()) c |= YSKN_CAP_SPEC_DFLASH2;
    if (eng_->hcap_on()) c |= YSKN_CAP_SPEC_TREE;
#if defined(YSKN_HIP) || defined(__HIP_PLATFORM_AMD__)
    c |= YSKN_CAP_HIP_BACKEND;
#endif
    return c & YSKN_CAP_KNOWN_MASK;
  }

  int device_id() const noexcept override { return dev_id_; }
  int32_t position() const noexcept override { return static_cast<int32_t>(eng_->position()); }
  void request_cancel() noexcept override { eng_->request_cancel(); }
  void clear_cancel() noexcept override { eng_->clear_cancel(); }

  void reset() override {
    eng_->reset();
    seq_.clear();
    front_tok_ = -1;
    pending_verify_.clear();
    pending_argmax_.clear();
  }

  int32_t prefill(const int32_t* ids, int32_t n) override {
    if (!ids || n < 1) {
      throw V2StatusError(YSKN_V2_ERR_INVALID_ARG, "prefill: ids must be non-null and n >= 1");
    }
    eng_->clear_cancel();
    if (eng_->position() == 0) {
      seq_.clear();
      front_tok_ = -1;
    } else if (static_cast<int>(seq_.size()) != eng_->position()) {
      seq_.clear();
      front_tok_ = -1;
    }
    const bool track_seq = (static_cast<int>(seq_.size()) == eng_->position());
    pending_verify_.clear();
    pending_argmax_.clear();
    const int32_t first = static_cast<int32_t>(eng_->prefill(ids, n));
    if (track_seq) {
      seq_.insert(seq_.end(), ids, ids + n);
      front_tok_ = first;
      if (static_cast<int>(seq_.size()) == eng_->position()) {
        eng_->snap_set_seq(seq_.data(), static_cast<int>(seq_.size()));
        if (eng_->snap_slots_max() > 0) {
          (void)eng_->snap_save_at(static_cast<int>(seq_.size()));
        }
        eng_->snap_note(seq_.data(), static_cast<int>(seq_.size()), front_tok_);
      }
    }
    return first;
  }

  int32_t step(int32_t token_id, float* out_logits_opt) override {
    const int pos0 = eng_->position();
    if (pos0 == 0) {
      seq_.clear();
      front_tok_ = -1;
    }
    const bool track_seq = (static_cast<int>(seq_.size()) == pos0);
    int32_t next_tok = 0;
    eng_->verify(&token_id, 1, /*use_graph=*/1, &next_tok, nullptr, nullptr);
    if (out_logits_opt) {
      eng_->logits(out_logits_opt);
    }
    eng_->commit(0);
    if (eng_->has_bdraft()) {
      eng_->bdraft_step(1, pos0, /*draft=*/0, /*use_graph=*/1);
    }
    pending_verify_.clear();
    pending_argmax_.clear();
    if (track_seq && static_cast<int>(seq_.size()) + 1 == eng_->position()) {
      seq_.push_back(token_id);
      front_tok_ = next_tok;
      eng_->snap_set_seq(seq_.data(), static_cast<int>(seq_.size()));
      eng_->snap_note(seq_.data(), static_cast<int>(seq_.size()), front_tok_);
    } else {
      seq_.clear();
      front_tok_ = -1;
    }
    return next_tok;
  }

  void verify(const int32_t* ids, const int32_t* targets_opt, int32_t M,
              bool use_graph, yskn::VerifyResult& out) override {
    if (!ids || M < 1) {
      throw V2StatusError(YSKN_V2_ERR_INVALID_ARG, "verify: ids must be non-null and M >= 1");
    }
    pending_argmax_.resize(static_cast<size_t>(M));
    int32_t* am_dst = out.argmax ? out.argmax : pending_argmax_.data();
    eng_->verify(ids, M, use_graph ? 1 : 0, am_dst, out.top_ids, out.top_vals,
                 targets_opt, out.nll);
    pending_verify_.assign(ids, ids + M);
    if (out.argmax) {
      std::memcpy(pending_argmax_.data(), out.argmax, static_cast<size_t>(M) * sizeof(int32_t));
    }
  }

  void commit(int32_t n_accept) override {
    const int pos0 = eng_->position();
    eng_->commit(n_accept);
    if (static_cast<int>(seq_.size()) == pos0 &&
        n_accept >= 0 && n_accept < static_cast<int32_t>(pending_verify_.size())) {
      seq_.insert(seq_.end(), pending_verify_.begin(), pending_verify_.begin() + (n_accept + 1));
      front_tok_ = (n_accept < static_cast<int32_t>(pending_argmax_.size()))
                       ? pending_argmax_[static_cast<size_t>(n_accept)]
                       : -1;
      eng_->snap_set_seq(seq_.data(), static_cast<int>(seq_.size()));
      eng_->snap_note(seq_.data(), static_cast<int>(seq_.size()), front_tok_);
    } else {
      seq_.clear();
      front_tok_ = -1;
    }
    pending_verify_.clear();
    pending_argmax_.clear();
  }

  void truncate(int32_t new_pos) override {
    const int32_t cur = static_cast<int32_t>(eng_->position());
    if (new_pos < 0 || new_pos > cur) {
      throw V2StatusError(YSKN_V2_ERR_INVALID_ARG, "truncate: new_pos out of range");
    }
    pending_verify_.clear();
    pending_argmax_.clear();
    if (new_pos == cur) return;
    if (new_pos == 0) {
      reset();
      return;
    }
    eng_->snap_trim(new_pos);
    const int sl = eng_->snap_best(new_pos);
    if (sl >= 0 && eng_->snap_slot_pos(sl) == new_pos) {
      eng_->snap_load_slot(sl);
      if (static_cast<int32_t>(seq_.size()) >= new_pos) {
        front_tok_ = (static_cast<int32_t>(seq_.size()) > new_pos)
                         ? seq_[static_cast<size_t>(new_pos)]
                         : -1;
        seq_.resize(static_cast<size_t>(new_pos));
        eng_->snap_set_seq(seq_.data(), new_pos);
        eng_->snap_note(seq_.data(), new_pos, front_tok_);
      }
      return;
    }
    if (sl >= 0 && static_cast<int32_t>(seq_.size()) >= new_pos) {
      const int base_pos = eng_->snap_slot_pos(sl);
      eng_->snap_load_slot(sl);
      const int32_t next_tok = static_cast<int32_t>(
          eng_->prefill(seq_.data() + base_pos, new_pos - base_pos));
      seq_.resize(static_cast<size_t>(new_pos));
      front_tok_ = next_tok;
      eng_->snap_set_seq(seq_.data(), new_pos);
      if (eng_->snap_slots_max() > 0) {
        (void)eng_->snap_save_at(new_pos);
      }
      eng_->snap_note(seq_.data(), new_pos, front_tok_);
      return;
    }
    if (static_cast<int32_t>(seq_.size()) >= new_pos) {
      std::vector<int32_t> prefix(seq_.begin(), seq_.begin() + new_pos);
      eng_->reset();
      const int32_t next_tok = static_cast<int32_t>(eng_->prefill(prefix.data(), new_pos));
      seq_ = std::move(prefix);
      front_tok_ = next_tok;
      eng_->snap_set_seq(seq_.data(), new_pos);
      if (eng_->snap_slots_max() > 0) {
        (void)eng_->snap_save_at(new_pos);
      }
      eng_->snap_note(seq_.data(), new_pos, front_tok_);
      return;
    }
    throw V2StatusError(
        YSKN_V2_ERR_UNSUPPORTED_CAP,
        "truncate: gemma4 has no matching snapshot or tracked token history for new_pos");
  }

  void copy_logits(int32_t row0, int32_t n_rows, float* out) override {
    if (!out || row0 < 0 || n_rows < 1) {
      throw V2StatusError(YSKN_V2_ERR_INVALID_ARG, "logits: invalid row range or null output");
    }
    eng_->logits_rows(row0, n_rows, out);
  }

  void set_suppress(const int32_t* ids, int32_t n) override {
    if (n < 0 || (n > 0 && !ids)) {
      throw V2StatusError(YSKN_V2_ERR_INVALID_ARG, "set_suppress: invalid token list");
    }
    eng_->set_suppress(ids, n);
  }

  int set_opt(int32_t key, int32_t value) override {
    eng_->set_opt(key, value);
    return YSKN_V2_OK;
  }

  int state_hash(uint64_t* out, int32_t max_out) override {
    if (!out || max_out < 1) {
      throw V2StatusError(YSKN_V2_ERR_INVALID_ARG, "state_hash: invalid output buffer");
    }
    return eng_->state_hash(out, max_out);
  }

  // --- Mixin accessors ---
  yskn::ISpeculativeEngine*       as_speculative()       noexcept override { return this; }
  const yskn::ISpeculativeEngine* as_speculative() const noexcept override { return this; }
  yskn::ISteerableEngine*         as_steerable()         noexcept override { return this; }
  const yskn::ISteerableEngine*   as_steerable()   const noexcept override { return this; }

  // --- ISteerableEngine ---
  void steer_add(const char* spec_utf8) override {
    if (!spec_utf8 || !spec_utf8[0]) {
      throw V2StatusError(YSKN_V2_ERR_INVALID_ARG, "steer_add: empty spec");
    }
    eng_->steer_add(spec_utf8);
  }

  void steer_clear() noexcept override { eng_->steer_clear(); }

  int32_t steer_count() const noexcept override {
    return static_cast<int32_t>(eng_->steer_count());
  }

  uint64_t steer_vram_bytes() const noexcept override {
    return static_cast<uint64_t>(eng_->steer_vram_bytes());
  }

  // --- ISpeculativeEngine ---
  int32_t load_drafter(const char* path, const char* head_ids_opt) override {
    (void)head_ids_opt;
    if (!path || !path[0]) {
      throw V2StatusError(YSKN_V2_ERR_INVALID_ARG, "load_drafter: empty path");
    }
    eng_->load_bdraft(path);
    return YSKN_V2_OK;
  }

  bool has_drafter() const noexcept override { return eng_->has_bdraft(); }

  int32_t draft_step(int32_t n_ctx, int32_t pos_ctx, int32_t draft, int32_t use_graph) override {
    if (!eng_->has_bdraft()) {
      throw V2StatusError(YSKN_V2_ERR_UNSUPPORTED_CAP, "draft_step: no drafter loaded");
    }
    eng_->bdraft_step(n_ctx, pos_ctx, draft, use_graph);
    return YSKN_V2_OK;
  }

  int32_t draft_propose(int32_t use_graph, int32_t* out_drafts, int32_t max_drafts) override {
    if (!out_drafts || max_drafts < 1) {
      throw V2StatusError(YSKN_V2_ERR_INVALID_ARG, "draft_propose: invalid output buffer");
    }
    if (!eng_->has_bdraft()) {
      throw V2StatusError(YSKN_V2_ERR_UNSUPPORTED_CAP, "draft_propose: no drafter loaded");
    }
    eng_->bdraft_draft(use_graph);
    std::vector<int32_t> tmp(64, 0);
    const int n = eng_->bdraft_out(tmp.data());
    const int copy_n = std::min(n, static_cast<int>(max_drafts));
    if (copy_n > 0) {
      std::memcpy(out_drafts, tmp.data(), static_cast<size_t>(copy_n) * sizeof(int32_t));
    }
    return static_cast<int32_t>(copy_n);
  }

 private:
  std::unique_ptr<yskn::EngineGemma4> eng_;
  int dev_id_ = 0;
  int32_t hidden_size_ = 0;
  int32_t num_layers_ = 0;
  std::vector<int32_t> seq_;
  int32_t front_tok_ = -1;
  std::vector<int32_t> pending_verify_;
  std::vector<int32_t> pending_argmax_;
};

void copy_cstr_bounded(char* dst, size_t cap, const char* src) noexcept {
  if (!dst || cap == 0) return;
  std::memset(dst, 0, cap);
  if (!src) return;
  const size_t len = std::strlen(src);
  const size_t n = (len < cap - 1) ? len : (cap - 1);
  if (n > 0) std::memcpy(dst, src, n);
  dst[n] = '\0';
}

#define YSKN_V2_STR_(x) #x
#define YSKN_V2_STR(x) YSKN_V2_STR_(x)

#define YSKN_V2_TRY_GPU(fn_name, body)                                           \
  clear_v2_err();                                                                \
  try {                                                                          \
    require_engine(e, fn_name);                                                  \
    DevGuard dg(e->dev);                                                         \
    body;                                                                        \
    return YSKN_V2_OK;                                                           \
  } catch (const std::exception& ex) {                                           \
    return map_v2_exception(ex);                                                 \
  } catch (...) {                                                                \
    return set_v2_err(YSKN_V2_ERR_BACKEND, std::string(fn_name) + ": unknown exception"); \
  }

#define YSKN_V2_TRY_GPU_RC(fn_name, body)                                        \
  clear_v2_err();                                                                \
  try {                                                                          \
    require_engine(e, fn_name);                                                  \
    DevGuard dg(e->dev);                                                         \
    return (body);                                                               \
  } catch (const std::exception& ex) {                                           \
    return map_v2_exception(ex);                                                 \
  } catch (...) {                                                                \
    return set_v2_err(YSKN_V2_ERR_BACKEND, std::string(fn_name) + ": unknown exception"); \
  }

}  // namespace

namespace yskn {

YSKN_CORE_EXPORT void register_v2_engine_factory(const char* name, V2EngineFactory factory) {
  if (!name || !name[0] || !factory) return;
  std::lock_guard<std::mutex> lk(factory_mutex());
  auto& reg = factory_registry();
  for (auto& item : reg) {
    if (item.name == name) {
      item.fn = std::move(factory);
      return;
    }
  }
  reg.push_back(FactoryEntry{std::string(name), std::move(factory)});
}

YSKN_CORE_EXPORT std::unique_ptr<IEngine> open_registered_v2_engine(const V2OpenRequest& req) {
  std::vector<V2EngineFactory> snapshot;
  {
    std::lock_guard<std::mutex> lk(factory_mutex());
    const auto& reg = factory_registry();
    snapshot.reserve(reg.size());
    for (const auto& item : reg) {
      snapshot.push_back(item.fn);
    }
  }
  for (const auto& fn : snapshot) {
    if (!fn) continue;
    auto eng = fn(req);
    if (eng) return eng;
  }
  return nullptr;
}

}  // namespace yskn

extern "C" {

/* --- Lifecycle, metadata, and error handling --- */

YSKN_V2_API int32_t yskn_v2_abi_version(void) {
  return YSKN_V2_ABI_VERSION;
}

YSKN_V2_API const char* yskn_v2_build_info(void) {
#if defined(__HIP_PLATFORM_AMD__)
  return "abi=" YSKN_V2_STR(YSKN_V2_ABI_VERSION)
         ";hip=" YSKN_V2_STR(HIP_VERSION_MAJOR) "." YSKN_V2_STR(HIP_VERSION_MINOR) "." YSKN_V2_STR(HIP_VERSION_PATCH)
         ";amd=1;wide=1;loop=1;rotg4=1";
#else
  return "abi=" YSKN_V2_STR(YSKN_V2_ABI_VERSION)
         ";cuda=" YSKN_V2_STR(CUDART_VERSION)
         ";wide=1;loop=1;rotg4=1";
#endif
}

YSKN_V2_API const char* yskn_v2_last_error(void) {
  return g_v2_err.c_str();
}

YSKN_V2_API yskn_v2_engine* yskn_v2_open(const char* model_path, const yskn_v2_open_params* params) {
  clear_v2_err();
  try {
    if (!model_path || !model_path[0]) {
      set_v2_err(YSKN_V2_ERR_INVALID_ARG, "yskn_v2_open: null or empty model_path");
      return nullptr;
    }

    yskn::V2OpenRequest req{};
    req.model_path = model_path;
    req.params = params;
    if (params != nullptr) {
      if (params->struct_size < sizeof(yskn_v2_open_params)) {
        set_v2_err(YSKN_V2_ERR_INVALID_ARG, "yskn_v2_open: invalid params->struct_size");
        return nullptr;
      }
      if (params->n_tp_devs < 0 || params->n_tp_devs > 2) {
        set_v2_err(YSKN_V2_ERR_INVALID_ARG, "yskn_v2_open: n_tp_devs must be 0, 1, or 2");
        return nullptr;
      }
      if (params->n_tp_devs > 0 && !params->tp_devs) {
        set_v2_err(YSKN_V2_ERR_INVALID_ARG, "yskn_v2_open: tp_devs is null with n_tp_devs > 0");
        return nullptr;
      }
      req.max_ctx = params->max_ctx;
      req.device = params->device;
      req.tp_devs = params->tp_devs;
      req.n_tp_devs = params->n_tp_devs;
      req.flags = params->flags;
      req.backend = params->backend;
      req.draft_path = params->draft_path;
      req.vision_path = params->vision_path;
    }

    // 1. Try registered extension engine factories (e.g. Qwen4, Inkling-2).
    if (auto ext = yskn::open_registered_v2_engine(req)) {
      const int dev = ext->device_id();
      auto handle = std::make_unique<yskn_v2_engine>();
      handle->eng = std::move(ext);
      handle->dev = dev;
      return handle.release();
    }

    // 2. Built-in .yskn v1 container dispatch (Engine35 / EngineGemma4).
    if (req.backend && req.backend[0]) {
      const std::string be = to_lower_ascii(req.backend);
#if defined(__HIP_PLATFORM_AMD__) || defined(YSKN_HIP)
      if (be != "auto" && be != "hip") {
        throw V2StatusError(YSKN_V2_ERR_UNSUPPORTED_CAP,
                            "yskn_v2_open: backend '" + be + "' is not supported by this HIP build");
      }
#else
      if (be != "auto" && be != "cuda") {
        throw V2StatusError(YSKN_V2_ERR_UNSUPPORTED_CAP,
                            "yskn_v2_open: backend '" + be + "' is not supported by this CUDA build");
      }
#endif
    }

    int primary_dev = 0;
    std::vector<int> tp_vec;
    if (req.n_tp_devs == 2) {
      tp_vec.push_back(req.tp_devs[0]);
      tp_vec.push_back(req.tp_devs[1]);
      primary_dev = req.tp_devs[0];
    } else if (req.n_tp_devs == 1) {
      primary_dev = req.tp_devs[0];
    } else {
      primary_dev = (req.device >= 0) ? req.device : 0;
    }

    yskn::ModelDesc mdesc{};
    int32_t logical_hidden = 0;
    {
      yskn::Container c;
      c.open(model_path);
      mdesc = c.model;
      logical_hidden = mdesc.hidden;
      if (c.raw.contains("model") && c.raw.at("model").contains("logical_hidden")) {
        logical_hidden = c.raw.at("model").at("logical_hidden").get<int32_t>();
      }
    }

    const int max_ctx = (req.max_ctx > 0) ? static_cast<int>(req.max_ctx) : 8192;
    const int flags = static_cast<int>(req.flags);

    std::unique_ptr<yskn::IEngine> eng;
    if (mdesc.arch == "qwen3_5") {
      if (req.n_tp_devs == 2) {
        yskn::select_gpu(tp_vec[0]);
        yskn::select_gpu(tp_vec[1]);
        yskn::select_gpu(tp_vec[0]);
        auto q = std::make_unique<yskn::Engine35>(model_path, max_ctx, flags, tp_vec);
        eng = std::make_unique<Engine35Adapter>(std::move(q), primary_dev, mdesc.hidden, mdesc.layers);
      } else {
        yskn::select_gpu(primary_dev);
        auto q = std::make_unique<yskn::Engine35>(model_path, max_ctx, flags);
        eng = std::make_unique<Engine35Adapter>(std::move(q), primary_dev, mdesc.hidden, mdesc.layers);
      }
    } else if (mdesc.arch == "gemma4") {
      if (req.n_tp_devs > 1) {
        throw V2StatusError(YSKN_V2_ERR_UNSUPPORTED_CAP,
                            "yskn_v2_open: TP=2 is not supported for gemma4");
      }
      yskn::select_gpu(primary_dev);
      auto g4 = std::make_unique<yskn::EngineGemma4>(model_path, max_ctx, flags);
      eng = std::make_unique<EngineGemma4Adapter>(std::move(g4), primary_dev, logical_hidden, mdesc.layers);
    } else {
      throw V2StatusError(YSKN_V2_ERR_UNSUPPORTED_CAP,
                          "yskn_v2_open: unsupported model architecture: " + mdesc.arch);
    }

    if (req.draft_path && req.draft_path[0]) {
      if (auto* spec = eng->as_speculative()) {
        DevGuard dg(primary_dev);
        spec->load_drafter(req.draft_path, nullptr);
      }
    }

    auto handle = std::make_unique<yskn_v2_engine>();
    handle->eng = std::move(eng);
    handle->dev = primary_dev;
    return handle.release();
  } catch (const std::exception& ex) {
    (void)map_v2_exception(ex);
    return nullptr;
  } catch (...) {
    set_v2_err(YSKN_V2_ERR_BACKEND, "yskn_v2_open: unknown exception");
    return nullptr;
  }
}

YSKN_V2_API void yskn_v2_close(yskn_v2_engine* e) {
  if (!e) return;
  try {
    if (e->dev >= 0) {
      (void)cudaSetDevice(e->dev);
    }
    delete e;
  } catch (...) {
  }
}

YSKN_V2_API uint64_t yskn_v2_caps(const yskn_v2_engine* e) {
  if (!e || !e->eng) return 0ULL;
  return e->eng->capabilities() & YSKN_CAP_KNOWN_MASK;
}

YSKN_V2_API int32_t yskn_v2_get_info(const yskn_v2_engine* e, yskn_v2_info* out) {
  clear_v2_err();
  if (!e || !e->eng) {
    return set_v2_err(YSKN_V2_ERR_INVALID_ARG, "yskn_v2_get_info: null engine handle");
  }
  if (!out || out->struct_size < sizeof(yskn_v2_info)) {
    return set_v2_err(YSKN_V2_ERR_INVALID_ARG, "yskn_v2_get_info: null output or invalid struct_size");
  }
  const yskn::EngineInfo info = e->eng->info();
  out->struct_size = static_cast<uint32_t>(sizeof(yskn_v2_info));
  copy_cstr_bounded(out->arch, sizeof(out->arch), info.arch);
  copy_cstr_bounded(out->kv_format, sizeof(out->kv_format), info.kv_format);
  out->vocab_size = info.vocab_size;
  out->hidden_size = info.hidden_size;
  out->num_layers = info.num_layers;
  out->max_ctx = info.max_ctx;
  out->tp_size = info.tp_size;
  out->caps = info.caps & YSKN_CAP_KNOWN_MASK;
  return YSKN_V2_OK;
}

YSKN_V2_API int32_t yskn_v2_reset(yskn_v2_engine* e) {
  YSKN_V2_TRY_GPU("yskn_v2_reset", e->eng->reset());
}

YSKN_V2_API int32_t yskn_v2_position(const yskn_v2_engine* e) {
  if (!e || !e->eng) {
    return set_v2_err(YSKN_V2_ERR_INVALID_ARG, "yskn_v2_position: null engine handle");
  }
  clear_v2_err();
  return e->eng->position();
}

YSKN_V2_API int32_t yskn_v2_cancel(yskn_v2_engine* e) {
  if (!e || !e->eng) {
    return set_v2_err(YSKN_V2_ERR_INVALID_ARG, "yskn_v2_cancel: null engine handle");
  }
  clear_v2_err();
  e->eng->request_cancel();
  return YSKN_V2_OK;
}

YSKN_V2_API int32_t yskn_v2_set_opt(yskn_v2_engine* e, int32_t key, int32_t value) {
  YSKN_V2_TRY_GPU_RC("yskn_v2_set_opt", static_cast<int32_t>(e->eng->set_opt(key, value)));
}

/* --- Core inference --- */

YSKN_V2_API int32_t yskn_v2_prefill(yskn_v2_engine* e, const int32_t* ids, int32_t n, int32_t* out_first_tok) {
  YSKN_V2_TRY_GPU("yskn_v2_prefill", {
    const int32_t first = e->eng->prefill(ids, n);
    if (out_first_tok) *out_first_tok = first;
  });
}

YSKN_V2_API int32_t yskn_v2_step(yskn_v2_engine* e, int32_t token_id, int32_t* out_next_tok, float* out_logits_opt) {
  YSKN_V2_TRY_GPU("yskn_v2_step", {
    const int32_t next = e->eng->step(token_id, out_logits_opt);
    if (out_next_tok) *out_next_tok = next;
  });
}

YSKN_V2_API int32_t yskn_v2_verify(yskn_v2_engine* e, const int32_t* ids, const int32_t* targets_opt,
                                   int32_t M, int32_t use_graph,
                                   int32_t* out_argmax, int32_t* out_top_ids, float* out_top_vals, float* out_nll) {
  YSKN_V2_TRY_GPU("yskn_v2_verify", {
    yskn::VerifyResult res{};
    res.argmax = out_argmax;
    res.top_ids = out_top_ids;
    res.top_vals = out_top_vals;
    res.nll = out_nll;
    e->eng->verify(ids, targets_opt, M, use_graph != 0, res);
  });
}

YSKN_V2_API int32_t yskn_v2_commit(yskn_v2_engine* e, int32_t n_accept) {
  YSKN_V2_TRY_GPU("yskn_v2_commit", e->eng->commit(n_accept));
}

YSKN_V2_API int32_t yskn_v2_truncate(yskn_v2_engine* e, int32_t new_pos) {
  YSKN_V2_TRY_GPU("yskn_v2_truncate", e->eng->truncate(new_pos));
}

YSKN_V2_API int32_t yskn_v2_logits(yskn_v2_engine* e, int32_t row0, int32_t n_rows, float* out_logits) {
  YSKN_V2_TRY_GPU("yskn_v2_logits", e->eng->copy_logits(row0, n_rows, out_logits));
}

YSKN_V2_API int32_t yskn_v2_set_suppress(yskn_v2_engine* e, const int32_t* ids, int32_t n) {
  YSKN_V2_TRY_GPU("yskn_v2_set_suppress", e->eng->set_suppress(ids, n));
}

YSKN_V2_API int32_t yskn_v2_state_hash(yskn_v2_engine* e, uint64_t* out, int32_t max_out, int32_t* n_out) {
  YSKN_V2_TRY_GPU("yskn_v2_state_hash", {
    if (!n_out) {
      throw V2StatusError(YSKN_V2_ERR_INVALID_ARG, "yskn_v2_state_hash: null n_out");
    }
    *n_out = static_cast<int32_t>(e->eng->state_hash(out, max_out));
  });
}

/* --- Directional steering (YSKN_CAP_STEER) --- */

YSKN_V2_API int32_t yskn_v2_steer_add(yskn_v2_engine* e, const char* spec_utf8) {
  YSKN_V2_TRY_GPU("yskn_v2_steer_add", {
    yskn::ISteerableEngine* st = e->eng->as_steerable();
    if (!st) {
      throw V2StatusError(YSKN_V2_ERR_UNSUPPORTED_CAP, "yskn_v2_steer_add: steering not supported");
    }
    st->steer_add(spec_utf8);
  });
}

YSKN_V2_API int32_t yskn_v2_steer_clear(yskn_v2_engine* e) {
  YSKN_V2_TRY_GPU("yskn_v2_steer_clear", {
    yskn::ISteerableEngine* st = e->eng->as_steerable();
    if (!st) {
      throw V2StatusError(YSKN_V2_ERR_UNSUPPORTED_CAP, "yskn_v2_steer_clear: steering not supported");
    }
    st->steer_clear();
  });
}

YSKN_V2_API int32_t yskn_v2_steer_info(const yskn_v2_engine* e, int32_t* out_count, uint64_t* out_vram_bytes) {
  clear_v2_err();
  if (!e || !e->eng) {
    return set_v2_err(YSKN_V2_ERR_INVALID_ARG, "yskn_v2_steer_info: null engine handle");
  }
  const yskn::ISteerableEngine* st = e->eng->as_steerable();
  if (!st) {
    return set_v2_err(YSKN_V2_ERR_UNSUPPORTED_CAP, "yskn_v2_steer_info: steering not supported");
  }
  if (out_count) *out_count = st->steer_count();
  if (out_vram_bytes) *out_vram_bytes = st->steer_vram_bytes();
  return YSKN_V2_OK;
}

/* --- Vision (YSKN_CAP_VISION) --- */

YSKN_V2_API int32_t yskn_v2_vision_load(yskn_v2_engine* e, const char* path_or_null,
                                        int32_t max_image_tokens, int32_t max_feature_rows) {
  YSKN_V2_TRY_GPU_RC("yskn_v2_vision_load", [&]() -> int32_t {
    yskn::IVisionEngine* vis = e->eng->as_vision();
    if (!vis) {
      return set_v2_err(YSKN_V2_ERR_UNSUPPORTED_CAP, "yskn_v2_vision_load: vision not supported");
    }
    const int32_t rc = vis->vision_load(path_or_null, max_image_tokens, max_feature_rows);
    if (rc == YSKN_V2_ERR_UNSUPPORTED_CAP && g_v2_err.empty()) {
      set_v2_err(rc, "yskn_v2_vision_load: native vision encoder not supported by this engine");
    }
    return rc;
  }());
}

YSKN_V2_API int32_t yskn_v2_vision_unload(yskn_v2_engine* e) {
  YSKN_V2_TRY_GPU_RC("yskn_v2_vision_unload", [&]() -> int32_t {
    yskn::IVisionEngine* vis = e->eng->as_vision();
    if (!vis) {
      return set_v2_err(YSKN_V2_ERR_UNSUPPORTED_CAP, "yskn_v2_vision_unload: vision not supported");
    }
    const int32_t rc = vis->vision_unload();
    if (rc == YSKN_V2_ERR_UNSUPPORTED_CAP && g_v2_err.empty()) {
      set_v2_err(rc, "yskn_v2_vision_unload: native vision encoder not supported by this engine");
    }
    return rc;
  }());
}

YSKN_V2_API int32_t yskn_v2_vision_encode_rgb(yskn_v2_engine* e, const uint8_t* rgb,
                                              int32_t w, int32_t h, int32_t row0,
                                              int32_t* out_rows, int32_t* out_cols) {
  YSKN_V2_TRY_GPU_RC("yskn_v2_vision_encode_rgb", [&]() -> int32_t {
    yskn::IVisionEngine* vis = e->eng->as_vision();
    if (!vis) {
      return set_v2_err(YSKN_V2_ERR_UNSUPPORTED_CAP, "yskn_v2_vision_encode_rgb: vision not supported");
    }
    const int32_t rc = vis->vision_encode_rgb(rgb, w, h, row0, out_rows, out_cols);
    if (rc == YSKN_V2_ERR_UNSUPPORTED_CAP && g_v2_err.empty()) {
      set_v2_err(rc, "yskn_v2_vision_encode_rgb: RGB vision encoding not supported by this engine");
    }
    return rc;
  }());
}

YSKN_V2_API int32_t yskn_v2_vision_prefill(yskn_v2_engine* e, const int32_t* ids, const int32_t* img_rows,
                                           int32_t n, int32_t* out_first_tok) {
  YSKN_V2_TRY_GPU_RC("yskn_v2_vision_prefill", [&]() -> int32_t {
    yskn::IVisionEngine* vis = e->eng->as_vision();
    if (!vis) {
      return set_v2_err(YSKN_V2_ERR_UNSUPPORTED_CAP, "yskn_v2_vision_prefill: vision not supported");
    }
    const int32_t rc = vis->vision_prefill(ids, img_rows, n, out_first_tok);
    if (rc == YSKN_V2_ERR_UNSUPPORTED_CAP && g_v2_err.empty()) {
      set_v2_err(rc, "yskn_v2_vision_prefill: multimodal row prefill not supported by this engine");
    }
    return rc;
  }());
}

YSKN_V2_API int32_t yskn_v2_vision_set_features(yskn_v2_engine* e, const uint16_t* bf16_feats,
                                                const int32_t* slots, int32_t n_image,
                                                const int32_t* positions, int32_t n_prompt, int32_t delta) {
  YSKN_V2_TRY_GPU_RC("yskn_v2_vision_set_features", [&]() -> int32_t {
    yskn::IVisionEngine* vis = e->eng->as_vision();
    if (!vis) {
      return set_v2_err(YSKN_V2_ERR_UNSUPPORTED_CAP, "yskn_v2_vision_set_features: vision not supported");
    }
    const int32_t rc = vis->vision_set_features(bf16_feats, slots, n_image, positions, n_prompt, delta);
    if (rc == YSKN_V2_ERR_UNSUPPORTED_CAP && g_v2_err.empty()) {
      set_v2_err(rc, "yskn_v2_vision_set_features: external visual features not supported by this engine");
    }
    return rc;
  }());
}

/* --- Multi-stream parallel execution (YSKN_CAP_MULTISTREAM / YSKN_CAP_MS_SAVE_RESTORE) --- */

YSKN_V2_API int32_t yskn_v2_ms_info(yskn_v2_engine* e, int64_t* out, int32_t max_out, int32_t* n_out) {
  YSKN_V2_TRY_GPU_RC("yskn_v2_ms_info", [&]() -> int32_t {
    yskn::IMultiStreamEngine* ms = e->eng->as_multistream();
    if (!ms) {
      return set_v2_err(YSKN_V2_ERR_UNSUPPORTED_CAP, "yskn_v2_ms_info: multistream not supported");
    }
    return ms->ms_info(out, max_out, n_out);
  }());
}

YSKN_V2_API int32_t yskn_v2_ms_bind(yskn_v2_engine* e, const int32_t* cap_slots, int32_t n_slots, int32_t flags) {
  YSKN_V2_TRY_GPU_RC("yskn_v2_ms_bind", [&]() -> int32_t {
    yskn::IMultiStreamEngine* ms = e->eng->as_multistream();
    if (!ms) {
      return set_v2_err(YSKN_V2_ERR_UNSUPPORTED_CAP, "yskn_v2_ms_bind: multistream not supported");
    }
    return ms->ms_bind(cap_slots, n_slots, flags);
  }());
}

YSKN_V2_API int32_t yskn_v2_ms_opt(yskn_v2_engine* e, int32_t key, int32_t value) {
  YSKN_V2_TRY_GPU_RC("yskn_v2_ms_opt", [&]() -> int32_t {
    yskn::IMultiStreamEngine* ms = e->eng->as_multistream();
    if (!ms) {
      return set_v2_err(YSKN_V2_ERR_UNSUPPORTED_CAP, "yskn_v2_ms_opt: multistream not supported");
    }
    return ms->ms_opt(key, value);
  }());
}

YSKN_V2_API int32_t yskn_v2_ms_load(yskn_v2_engine* e, int32_t slot, const int32_t* src_opt) {
  YSKN_V2_TRY_GPU_RC("yskn_v2_ms_load", [&]() -> int32_t {
    yskn::IMultiStreamEngine* ms = e->eng->as_multistream();
    if (!ms) {
      return set_v2_err(YSKN_V2_ERR_UNSUPPORTED_CAP, "yskn_v2_ms_load: multistream not supported");
    }
    return ms->ms_load(slot, src_opt);
  }());
}

YSKN_V2_API int32_t yskn_v2_ms_unload(yskn_v2_engine* e, int32_t slot, int32_t* dst_opt, int32_t flags) {
  YSKN_V2_TRY_GPU_RC("yskn_v2_ms_unload", [&]() -> int32_t {
    yskn::IMultiStreamEngine* ms = e->eng->as_multistream();
    if (!ms) {
      return set_v2_err(YSKN_V2_ERR_UNSUPPORTED_CAP, "yskn_v2_ms_unload: multistream not supported");
    }
    return ms->ms_unload(slot, dst_opt, flags);
  }());
}

YSKN_V2_API int32_t yskn_v2_ms_set_sampling(yskn_v2_engine* e, int32_t slot,
                                            int32_t temp_x1000, int32_t top_p_x1000, int32_t top_k,
                                            int32_t min_p_x1000, int32_t sampler, uint32_t seed) {
  YSKN_V2_TRY_GPU_RC("yskn_v2_ms_set_sampling", [&]() -> int32_t {
    yskn::IMultiStreamEngine* ms = e->eng->as_multistream();
    if (!ms) {
      return set_v2_err(YSKN_V2_ERR_UNSUPPORTED_CAP, "yskn_v2_ms_set_sampling: multistream not supported");
    }
    return ms->ms_set_sampling(slot, temp_x1000, top_p_x1000, top_k, min_p_x1000, sampler, seed);
  }());
}

YSKN_V2_API int32_t yskn_v2_ms_draft(yskn_v2_engine* e, int32_t n_slots, const int32_t* slots,
                                     int32_t* out_layout, int32_t* out_toks, int32_t max_rows) {
  YSKN_V2_TRY_GPU_RC("yskn_v2_ms_draft", [&]() -> int32_t {
    yskn::IMultiStreamEngine* ms = e->eng->as_multistream();
    if (!ms) {
      return set_v2_err(YSKN_V2_ERR_UNSUPPORTED_CAP, "yskn_v2_ms_draft: multistream not supported");
    }
    return ms->ms_draft(n_slots, slots, out_layout, out_toks, max_rows);
  }());
}

YSKN_V2_API int32_t yskn_v2_ms_step(yskn_v2_engine* e, int32_t n_rows, const int32_t* layout,
                                    const int32_t* toks, int32_t flags,
                                    int32_t* out_am, int32_t* out_top_ids, float* out_top_vals, double* out_ms) {
  YSKN_V2_TRY_GPU_RC("yskn_v2_ms_step", [&]() -> int32_t {
    yskn::IMultiStreamEngine* ms = e->eng->as_multistream();
    if (!ms) {
      return set_v2_err(YSKN_V2_ERR_UNSUPPORTED_CAP, "yskn_v2_ms_step: multistream not supported");
    }
    return ms->ms_step(n_rows, layout, toks, flags, out_am, out_top_ids, out_top_vals, out_ms);
  }());
}

YSKN_V2_API int32_t yskn_v2_ms_commit(yskn_v2_engine* e, int32_t n_slots, const int32_t* slots, const int32_t* n_acc) {
  YSKN_V2_TRY_GPU_RC("yskn_v2_ms_commit", [&]() -> int32_t {
    yskn::IMultiStreamEngine* ms = e->eng->as_multistream();
    if (!ms) {
      return set_v2_err(YSKN_V2_ERR_UNSUPPORTED_CAP, "yskn_v2_ms_commit: multistream not supported");
    }
    return ms->ms_commit(n_slots, slots, n_acc);
  }());
}

YSKN_V2_API int32_t yskn_v2_ms_flush(yskn_v2_engine* e) {
  YSKN_V2_TRY_GPU_RC("yskn_v2_ms_flush", [&]() -> int32_t {
    yskn::IMultiStreamEngine* ms = e->eng->as_multistream();
    if (!ms) {
      return set_v2_err(YSKN_V2_ERR_UNSUPPORTED_CAP, "yskn_v2_ms_flush: multistream not supported");
    }
    return ms->ms_flush();
  }());
}

YSKN_V2_API int32_t yskn_v2_ms_save_bytes(yskn_v2_engine* e, int32_t slot, uint64_t* out_bytes) {
  YSKN_V2_TRY_GPU_RC("yskn_v2_ms_save_bytes", [&]() -> int32_t {
    yskn::IMultiStreamEngine* ms = e->eng->as_multistream();
    if (!ms) {
      return set_v2_err(YSKN_V2_ERR_UNSUPPORTED_CAP, "yskn_v2_ms_save_bytes: multistream not supported");
    }
    return ms->ms_save_bytes(slot, out_bytes);
  }());
}

YSKN_V2_API int32_t yskn_v2_ms_save(yskn_v2_engine* e, int32_t slot, void* dst, uint64_t cap, uint64_t* out_bytes) {
  YSKN_V2_TRY_GPU_RC("yskn_v2_ms_save", [&]() -> int32_t {
    yskn::IMultiStreamEngine* ms = e->eng->as_multistream();
    if (!ms) {
      return set_v2_err(YSKN_V2_ERR_UNSUPPORTED_CAP, "yskn_v2_ms_save: multistream not supported");
    }
    return ms->ms_save(slot, dst, cap, out_bytes);
  }());
}

YSKN_V2_API int32_t yskn_v2_ms_restore(yskn_v2_engine* e, int32_t slot, const void* src, uint64_t bytes) {
  YSKN_V2_TRY_GPU_RC("yskn_v2_ms_restore", [&]() -> int32_t {
    yskn::IMultiStreamEngine* ms = e->eng->as_multistream();
    if (!ms) {
      return set_v2_err(YSKN_V2_ERR_UNSUPPORTED_CAP, "yskn_v2_ms_restore: multistream not supported");
    }
    return ms->ms_restore(slot, src, bytes);
  }());
}

}  // extern "C"
