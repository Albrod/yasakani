// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
//
// Unified YASAKANI Control-Plane C99 ABI (v2).
// Pure C99 binary interface covering Qwen3.5, Gemma4, Qwen4, and Inkling-2 engines
// with 64-bit capability discovery, structured status codes, and lock-free NO_CUDA
// metadata/cancellation queries.
#pragma once

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#  if defined(YSKN_BUILD) || defined(YSKN_V2_BUILD)
#    define YSKN_V2_API __declspec(dllexport)
#  else
#    define YSKN_V2_API __declspec(dllimport)
#  endif
#else
#  define YSKN_V2_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define YSKN_V2_ABI_VERSION 20000

/* Status codes returned by int32_t v2 API functions (0 = OK, < 0 = error). */
typedef enum yskn_v2_status {
  YSKN_V2_OK                  =  0,
  YSKN_V2_ERR_INVALID_ARG     = -1,
  YSKN_V2_ERR_OOM             = -2,
  YSKN_V2_ERR_BACKEND         = -3,
  YSKN_V2_ERR_UNSUPPORTED_CAP = -4,
  YSKN_V2_ERR_CANCELLED       = -5,
  YSKN_V2_ERR_CTX_OVERFLOW    = -6
} yskn_v2_status;

/* 64-bit engine capability bitmask (bits 0..19 defined; bits 20..63 reserved 0). */
#define YSKN_CAP_ROTG4_KV           (1ULL << 0)
#define YSKN_CAP_VERIFY_COMMIT      (1ULL << 1)
#define YSKN_CAP_TRUNCATE           (1ULL << 2)
#define YSKN_CAP_SUPPRESS           (1ULL << 3)
#define YSKN_CAP_STEER              (1ULL << 4)
#define YSKN_CAP_MID_PREFILL_CANCEL (1ULL << 5)
#define YSKN_CAP_SPEC_MTP           (1ULL << 6)
#define YSKN_CAP_SPEC_DFLASH2       (1ULL << 7)
#define YSKN_CAP_SPEC_TREE          (1ULL << 8)
#define YSKN_CAP_PREFIX_CACHE       (1ULL << 9)
#define YSKN_CAP_MULTISTREAM        (1ULL << 10)
#define YSKN_CAP_MS_SAVE_RESTORE    (1ULL << 11)
#define YSKN_CAP_VISION             (1ULL << 12)
#define YSKN_CAP_TP2                (1ULL << 13)
#define YSKN_CAP_PACKED_DENSE       (1ULL << 14)
#define YSKN_CAP_EXACT_SUM          (1ULL << 15)
#define YSKN_CAP_WIDE_COPY          (1ULL << 16)
#define YSKN_CAP_LOOP_WEIGHTS       (1ULL << 17)
#define YSKN_CAP_HOST_EMU           (1ULL << 18)
#define YSKN_CAP_HIP_BACKEND        (1ULL << 19)
#define YSKN_CAP_KNOWN_MASK         ((1ULL << 20) - 1ULL)

/* Opaque unified engine handle. */
typedef struct yskn_v2_engine yskn_v2_engine;

typedef struct yskn_v2_open_params {
  uint32_t       struct_size; /* sizeof(yskn_v2_open_params) */
  int32_t        max_ctx;     /* <= 0: model default */
  int32_t        device;      /* single-GPU device id (or -1 for tp_devs) */
  const int32_t* tp_devs;     /* optional TP device list */
  int32_t        n_tp_devs;   /* 0 or 1 = single GPU, 2 = TP=2 */
  uint32_t       flags;       /* engine-specific open flags */
  const char*    backend;     /* NULL / "auto" / "cuda" / "hip" / "host" */
  const char*    draft_path;  /* optional drafter file/directory */
  const char*    vision_path; /* optional vision weights path */
} yskn_v2_open_params;

typedef struct yskn_v2_info {
  uint32_t struct_size;   /* sizeof(yskn_v2_info) */
  char     arch[32];      /* NUL-terminated architecture tag */
  char     kv_format[16]; /* NUL-terminated KV format tag (e.g. "rotg4") */
  int32_t  vocab_size;
  int32_t  hidden_size;
  int32_t  num_layers;
  int32_t  max_ctx;
  int32_t  tp_size;
  uint64_t caps;          /* YSKN_CAP_* bitmask */
} yskn_v2_info;

/* --- Lifecycle, metadata, and error handling --- */
/* abi_version, build_info, last_error, caps, position, and cancel are lock-free NO_CUDA. */
YSKN_V2_API int32_t         yskn_v2_abi_version(void);
YSKN_V2_API const char*     yskn_v2_build_info(void);
YSKN_V2_API const char*     yskn_v2_last_error(void);
YSKN_V2_API yskn_v2_engine* yskn_v2_open(const char* model_path, const yskn_v2_open_params* params);
YSKN_V2_API void            yskn_v2_close(yskn_v2_engine* e);
YSKN_V2_API uint64_t        yskn_v2_caps(const yskn_v2_engine* e);
YSKN_V2_API int32_t         yskn_v2_get_info(const yskn_v2_engine* e, yskn_v2_info* out);
YSKN_V2_API int32_t         yskn_v2_reset(yskn_v2_engine* e);
YSKN_V2_API int32_t         yskn_v2_position(const yskn_v2_engine* e);
YSKN_V2_API int32_t         yskn_v2_cancel(yskn_v2_engine* e);
YSKN_V2_API int32_t         yskn_v2_set_opt(yskn_v2_engine* e, int32_t key, int32_t value);

/* --- Core inference --- */
YSKN_V2_API int32_t yskn_v2_prefill(yskn_v2_engine* e, const int32_t* ids, int32_t n, int32_t* out_first_tok);
YSKN_V2_API int32_t yskn_v2_step(yskn_v2_engine* e, int32_t token_id, int32_t* out_next_tok, float* out_logits_opt);
YSKN_V2_API int32_t yskn_v2_verify(yskn_v2_engine* e, const int32_t* ids, const int32_t* targets_opt,
                                   int32_t M, int32_t use_graph,
                                   int32_t* out_argmax, int32_t* out_top_ids, float* out_top_vals, float* out_nll);
YSKN_V2_API int32_t yskn_v2_commit(yskn_v2_engine* e, int32_t n_accept);
YSKN_V2_API int32_t yskn_v2_truncate(yskn_v2_engine* e, int32_t new_pos);
YSKN_V2_API int32_t yskn_v2_logits(yskn_v2_engine* e, int32_t row0, int32_t n_rows, float* out_logits);
YSKN_V2_API int32_t yskn_v2_set_suppress(yskn_v2_engine* e, const int32_t* ids, int32_t n);
YSKN_V2_API int32_t yskn_v2_state_hash(yskn_v2_engine* e, uint64_t* out, int32_t max_out, int32_t* n_out);

/* --- Directional steering (YSKN_CAP_STEER) --- */
YSKN_V2_API int32_t yskn_v2_steer_add(yskn_v2_engine* e, const char* spec_utf8);
YSKN_V2_API int32_t yskn_v2_steer_clear(yskn_v2_engine* e);
YSKN_V2_API int32_t yskn_v2_steer_info(const yskn_v2_engine* e, int32_t* out_count, uint64_t* out_vram_bytes);

/* --- Vision (YSKN_CAP_VISION) --- */
YSKN_V2_API int32_t yskn_v2_vision_load(yskn_v2_engine* e, const char* path_or_null,
                                        int32_t max_image_tokens, int32_t max_feature_rows);
YSKN_V2_API int32_t yskn_v2_vision_unload(yskn_v2_engine* e);
YSKN_V2_API int32_t yskn_v2_vision_encode_rgb(yskn_v2_engine* e, const uint8_t* rgb,
                                              int32_t w, int32_t h, int32_t row0,
                                              int32_t* out_rows, int32_t* out_cols);
YSKN_V2_API int32_t yskn_v2_vision_prefill(yskn_v2_engine* e, const int32_t* ids, const int32_t* img_rows,
                                           int32_t n, int32_t* out_first_tok);
YSKN_V2_API int32_t yskn_v2_vision_set_features(yskn_v2_engine* e, const uint16_t* bf16_feats,
                                                const int32_t* slots, int32_t n_image,
                                                const int32_t* positions, int32_t n_prompt, int32_t delta);

/* --- Multi-stream parallel execution (YSKN_CAP_MULTISTREAM / YSKN_CAP_MS_SAVE_RESTORE) --- */
YSKN_V2_API int32_t yskn_v2_ms_info(yskn_v2_engine* e, int64_t* out, int32_t max_out, int32_t* n_out);
YSKN_V2_API int32_t yskn_v2_ms_bind(yskn_v2_engine* e, const int32_t* cap_slots, int32_t n_slots, int32_t flags);
YSKN_V2_API int32_t yskn_v2_ms_opt(yskn_v2_engine* e, int32_t key, int32_t value);
YSKN_V2_API int32_t yskn_v2_ms_load(yskn_v2_engine* e, int32_t slot, const int32_t* src_opt);
YSKN_V2_API int32_t yskn_v2_ms_unload(yskn_v2_engine* e, int32_t slot, int32_t* dst_opt, int32_t flags);
YSKN_V2_API int32_t yskn_v2_ms_set_sampling(yskn_v2_engine* e, int32_t slot,
                                            int32_t temp_x1000, int32_t top_p_x1000, int32_t top_k,
                                            int32_t min_p_x1000, int32_t sampler, uint32_t seed);
YSKN_V2_API int32_t yskn_v2_ms_draft(yskn_v2_engine* e, int32_t n_slots, const int32_t* slots,
                                     int32_t* out_layout, int32_t* out_toks, int32_t max_rows);
YSKN_V2_API int32_t yskn_v2_ms_step(yskn_v2_engine* e, int32_t n_rows, const int32_t* layout,
                                    const int32_t* toks, int32_t flags,
                                    int32_t* out_am, int32_t* out_top_ids, float* out_top_vals, double* out_ms);
YSKN_V2_API int32_t yskn_v2_ms_commit(yskn_v2_engine* e, int32_t n_slots, const int32_t* slots, const int32_t* n_acc);
YSKN_V2_API int32_t yskn_v2_ms_flush(yskn_v2_engine* e);
YSKN_V2_API int32_t yskn_v2_ms_save_bytes(yskn_v2_engine* e, int32_t slot, uint64_t* out_bytes);
YSKN_V2_API int32_t yskn_v2_ms_save(yskn_v2_engine* e, int32_t slot, void* dst, uint64_t cap, uint64_t* out_bytes);
YSKN_V2_API int32_t yskn_v2_ms_restore(yskn_v2_engine* e, int32_t slot, const void* src, uint64_t bytes);

#ifdef __cplusplus
}
#endif
