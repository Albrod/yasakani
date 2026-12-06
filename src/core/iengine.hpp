// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
//
// Control-plane IEngine hierarchy and optional capability mixins.
// Virtual dispatch is confined strictly to the request/step/configuration
// control plane (C ABI boundary) and NEVER placed on inner layer loops or
// GPU kernel hot paths.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>

#include "yskn_v2_abi.h"

#if defined(_WIN32)
#  if defined(YSKN_BUILD) || defined(YSKN_V2_BUILD)
#    define YSKN_CORE_EXPORT __declspec(dllexport)
#  else
#    define YSKN_CORE_EXPORT __declspec(dllimport)
#  endif
#else
#  define YSKN_CORE_EXPORT __attribute__((visibility("default")))
#endif

namespace yskn {

struct EngineInfo {
  const char* arch = "";          // "qwen3_5" | "gemma4" | "qwen4" | "inkling2"
  const char* kv_format = "rotg4";
  int32_t vocab_size = 0;
  int32_t hidden_size = 0;
  int32_t num_layers = 0;
  int32_t max_ctx = 0;
  int32_t tp_size = 1;
  uint64_t caps = 0;              // YSKN_CAP_* bitmask
};

struct VerifyResult {
  int32_t* argmax = nullptr;      // [M], optional
  int32_t* top_ids = nullptr;     // [M * top_k], optional
  float*   top_vals = nullptr;    // [M * top_k], optional
  float*   nll = nullptr;         // [M], optional
};

// Optional control-plane mixins retrieved in O(1) via virtual accessors
// without dynamic_cast.
class ISpeculativeEngine {
 public:
  virtual ~ISpeculativeEngine() = default;

  virtual int32_t load_drafter(const char* path, const char* head_ids_opt) = 0;
  virtual bool has_drafter() const noexcept = 0;
  virtual int32_t draft_step(int32_t n_ctx, int32_t pos_ctx, int32_t draft, int32_t use_graph) = 0;
  virtual int32_t draft_propose(int32_t use_graph, int32_t* out_drafts, int32_t max_drafts) = 0;
};

class IMultiStreamEngine {
 public:
  virtual ~IMultiStreamEngine() = default;

  virtual int32_t ms_info(int64_t* out, int32_t max_out, int32_t* n_out) = 0;
  virtual int32_t ms_bind(const int32_t* cap_slots, int32_t n_slots, int32_t flags) = 0;
  virtual int32_t ms_opt(int32_t key, int32_t value) = 0;
  virtual int32_t ms_load(int32_t slot, const int32_t* src_opt) = 0;
  virtual int32_t ms_unload(int32_t slot, int32_t* dst_opt, int32_t flags) = 0;
  virtual int32_t ms_set_sampling(int32_t slot,
                                  int32_t temp_x1000, int32_t top_p_x1000, int32_t top_k,
                                  int32_t min_p_x1000, int32_t sampler, uint32_t seed) = 0;
  virtual int32_t ms_draft(int32_t n_slots, const int32_t* slots,
                           int32_t* out_layout, int32_t* out_toks, int32_t max_rows) = 0;
  virtual int32_t ms_step(int32_t n_rows, const int32_t* layout,
                          const int32_t* toks, int32_t flags,
                          int32_t* out_am, int32_t* out_top_ids,
                          float* out_top_vals, double* out_ms) = 0;
  virtual int32_t ms_commit(int32_t n_slots, const int32_t* slots, const int32_t* n_acc) = 0;
  virtual int32_t ms_flush() = 0;
  virtual int32_t ms_save_bytes(int32_t slot, uint64_t* out_bytes) = 0;
  virtual int32_t ms_save(int32_t slot, void* dst, uint64_t cap, uint64_t* out_bytes) = 0;
  virtual int32_t ms_restore(int32_t slot, const void* src, uint64_t bytes) = 0;
};

class IVisionEngine {
 public:
  virtual ~IVisionEngine() = default;

  virtual int32_t vision_load(const char* path_or_null,
                              int32_t max_image_tokens,
                              int32_t max_feature_rows) {
    (void)path_or_null;
    (void)max_image_tokens;
    (void)max_feature_rows;
    return YSKN_V2_ERR_UNSUPPORTED_CAP;
  }
  virtual int32_t vision_unload() {
    return YSKN_V2_ERR_UNSUPPORTED_CAP;
  }
  virtual int32_t vision_encode_rgb(const uint8_t* rgb,
                                    int32_t w, int32_t h, int32_t row0,
                                    int32_t* out_rows, int32_t* out_cols) {
    (void)rgb;
    (void)w;
    (void)h;
    (void)row0;
    (void)out_rows;
    (void)out_cols;
    return YSKN_V2_ERR_UNSUPPORTED_CAP;
  }
  virtual int32_t vision_prefill(const int32_t* ids, const int32_t* img_rows,
                                 int32_t n, int32_t* out_first_tok) {
    (void)ids;
    (void)img_rows;
    (void)n;
    (void)out_first_tok;
    return YSKN_V2_ERR_UNSUPPORTED_CAP;
  }
  virtual int32_t vision_set_features(const uint16_t* bf16_feats,
                                      const int32_t* slots, int32_t n_image,
                                      const int32_t* positions, int32_t n_prompt,
                                      int32_t delta) {
    (void)bf16_feats;
    (void)slots;
    (void)n_image;
    (void)positions;
    (void)n_prompt;
    (void)delta;
    return YSKN_V2_ERR_UNSUPPORTED_CAP;
  }
};

class ISteerableEngine {
 public:
  virtual ~ISteerableEngine() = default;

  virtual void steer_add(const char* spec_utf8) = 0;
  virtual void steer_clear() noexcept = 0;
  virtual int32_t steer_count() const noexcept = 0;
  virtual uint64_t steer_vram_bytes() const noexcept = 0;
};

class IEngine {
 public:
  virtual ~IEngine() = default;

  // --- Metadata, device, and cancellation control (host-only / lock-free) ---
  virtual EngineInfo info() const noexcept = 0;
  virtual uint64_t capabilities() const noexcept = 0;
  virtual int device_id() const noexcept = 0;
  virtual int32_t position() const noexcept = 0;
  virtual void request_cancel() noexcept = 0;  // lock-free, NO CUDA call
  virtual void clear_cancel() noexcept = 0;

  // --- Core inference lifecycle ---
  virtual void reset() = 0;
  virtual int32_t prefill(const int32_t* ids, int32_t n) = 0;
  virtual int32_t step(int32_t token_id, float* out_logits_opt) = 0;
  virtual void verify(const int32_t* ids, const int32_t* targets_opt, int32_t M,
                      bool use_graph, VerifyResult& out) = 0;
  virtual void commit(int32_t n_accept) = 0;
  virtual void truncate(int32_t new_pos) = 0;
  virtual void copy_logits(int32_t row0, int32_t n_rows, float* out) = 0;
  virtual void set_suppress(const int32_t* ids, int32_t n) = 0;
  virtual int set_opt(int32_t key, int32_t value) = 0;
  virtual int state_hash(uint64_t* out, int32_t max_out) = 0;

  // --- Optional capability mixins (O(1), nullptr when unsupported) ---
  virtual ISpeculativeEngine*       as_speculative()       noexcept { return nullptr; }
  virtual const ISpeculativeEngine* as_speculative() const noexcept { return nullptr; }
  virtual IMultiStreamEngine*       as_multistream()       noexcept { return nullptr; }
  virtual const IMultiStreamEngine* as_multistream() const noexcept { return nullptr; }
  virtual IVisionEngine*            as_vision()            noexcept { return nullptr; }
  virtual const IVisionEngine*      as_vision()      const noexcept { return nullptr; }
  virtual ISteerableEngine*         as_steerable()         noexcept { return nullptr; }
  virtual const ISteerableEngine*   as_steerable()   const noexcept { return nullptr; }
};

// Normalized open request passed to external engine factories registered with
// `register_v2_engine_factory(...)`.
struct V2OpenRequest {
  const char* model_path = nullptr;
  const yskn_v2_open_params* params = nullptr;
  int32_t max_ctx = 0;
  int32_t device = 0;
  const int32_t* tp_devs = nullptr;
  int32_t n_tp_devs = 0;
  uint32_t flags = 0;
  const char* backend = nullptr;
  const char* draft_path = nullptr;
  const char* vision_path = nullptr;
};

// Extension factory callback:
// - Return nullptr (without throwing) when this factory does not recognize `req.model_path`.
// - Return a constructed `std::unique_ptr<IEngine>` when handled.
// - Throw `std::exception` if the path belongs to this engine but opening fails.
using V2EngineFactory = std::function<std::unique_ptr<IEngine>(const V2OpenRequest&)>;

// Register an external engine factory (e.g. Qwen4 or Inkling-2 adapter) without
// introducing circular link dependencies into the core `yskn` library.
YSKN_CORE_EXPORT void register_v2_engine_factory(const char* name, V2EngineFactory factory);

// Probe registered factories in registration order; returns nullptr if none claim the request.
YSKN_CORE_EXPORT std::unique_ptr<IEngine> open_registered_v2_engine(const V2OpenRequest& req);

}  // namespace yskn
