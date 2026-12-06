// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
// Unified extension C API for the Inkling-2 engine (zero cuBLAS; CUDA, ROCm HIP, and CPU emulator).
// Kept separate from ink2_api.h / ink2_vision_api.h / ink2_drafter_api.h so existing ABI parity
// (ABI version 4) remains 100% intact while exporting all unified capabilities from yskn_inkling2.
#pragma once

#include "ink2_api.h"

// Additive bits of ink2_capabilities() beyond ink2_api.h (bits 0..5 unchanged).
enum {
  INK2_CAP_DFLASH2      = 64,    // DFlash2 5-layer external drafter config/validation + 4-tap capture hook
  INK2_CAP_TREE         = 128,   // cuBLAS-free TreeDraft / TreeSelect / TreeCommit + repeat/suffix tree
  INK2_CAP_SUPPRESS     = 256,   // Vocabulary suppression bitmask (CUDA/HIP and host emulator)
  INK2_CAP_PREFIX_CACHE = 512,   // 6-slot LRU pinned-host RotG4-128 prefix snapshot cache
  INK2_CAP_STEER        = 1024,  // Stackable directional subblock steering (yskn::core::SteerHook)
  INK2_CAP_CANCEL       = 2048   // Lock-free chunk-boundary cancellation (yskn::core::CancelToken)
};

// ---- Step 1: Vocabulary Suppression, Lock-Free Cancellation, Directional Steering ----

// Sets or clears the vocabulary suppression mask. ids == NULL or n <= 0 clears suppression
// (zero runtime overhead when inactive). Invalidates cached CUDA/HIP graphs on change.
INK2_API int ink2_set_suppress(void* h, const int* ids, int n);

// Lock-free cancellation request; safe to call from any host control thread without GPU calls.
// Checked at chunk boundaries in ink2_feed_many / ink2_feed_many_img and cleared on ink2_reset.
INK2_API int ink2_cancel(void* h);
INK2_API int ink2_cancel_clear(void* h);
INK2_API int ink2_is_cancelled(void* h);

// Stackable directional subblock steering (FILE[:scale=S,attn=A,ffn=F,norm=0|1]).
// Zero kernels / zero VRAM / zero graph nodes when inactive.
INK2_API int ink2_steer_add(void* h, const char* spec);
INK2_API int ink2_steer_clear(void* h);
INK2_API int ink2_steer_info(void* h, int* count_out, long long* vram_bytes_out);

// ---- Step 2: 6-Slot LRU Pinned-Host RotG4-128 Prefix Snapshot Cache ----

INK2_API int ink2_prefix_cache_enable(void* h, int enable);
INK2_API int ink2_prefix_cache_clear(void* h);
INK2_API int ink2_prefix_cache_save(void* h);
INK2_API int ink2_prefix_cache_stats(void* h, int* valid_slots, int* latest_pos,
                                     long long* hits, long long* misses,
                                     long long* saved_tokens, long long* host_bytes);

// ---- Step 3: cuBLAS-Free TreeDraft / TreeSelect / TreeCommit + Repeat/Suffix Tree ----

enum {
  INK2_MAX_TREE      = 12,
  INK2_TREE_NODE_CAP = 64
};

typedef struct Ink2TreeSpec {
  int M;
  int max_depth;
  int tok[INK2_MAX_TREE];
  signed char p1[INK2_MAX_TREE];
  signed char p2[INK2_MAX_TREE];
  signed char p3[INK2_MAX_TREE];
  unsigned char depth[INK2_MAX_TREE];
  unsigned int anc_mask[INK2_MAX_TREE];
} Ink2TreeSpec;

// Pure host verification tree selection from drafter beam-search node table (exact double-precision DP).
INK2_API int ink2_tree_select(const int* tbl_tok, const signed char* tbl_parent,
                              const unsigned char* tbl_depth, const float* tbl_logp,
                              int tbl_count, int node_budget, int depth_limit,
                              float expert_weight, Ink2TreeSpec* out_spec);

// Pure host repeat/suffix tree builder from token history ending at root_tok.
INK2_API int ink2_tree_build_suffix(const int* history, int history_len, int root_tok,
                                    int node_budget, int depth_limit, Ink2TreeSpec* out_spec);

// Commits accepted tree path `path[0..path_len)` into engine visit conv rings (if h != NULL and
// stage_sconv != NULL) and/or compacts the 4 tap buffers `tap0..tap3` (row stride hidden).
// Works on both CUDA/HIP and host CPU emulator.
INK2_API int ink2_tree_commit(void* h, const int* path, int path_len,
                              const float* stage_sconv, int rows_per_visit,
                              float* tap0, float* tap1, float* tap2, float* tap3);

// Queries tree-commit readiness, configured max tree nodes, and cached RAII graph count.
INK2_API int ink2_tree_info(void* h, int* ready_out, int* max_nodes_out, int* graph_count_out);

// ---- Step 4: DFlash2 External 5-Layer Drafter Config, Validation & 4-Tap Hook ----

typedef struct Ink2DFlashConfig {
  int hidden;
  int num_layers;
  int hq;
  int hkv;
  int head_dim;
  int ffn;
  int swa;
  int block;
  int conv_group_size;
  int conv_kernel_size;
  int selector_rank;
  int selector_top_k;
  int mask_token_id;
  int vocab_padded;
  int after_correction;
  int taps[4];
  float rope_theta;
  float rms_eps;
  float logit_softcap;
} Ink2DFlashConfig;

// Parses DFlash2 config.json from `path_or_dir` (UTF-8 safe). If h != NULL and finalized, also
// validates shape against the engine and enables the 4-tap feature capture hook.
INK2_API int ink2_dflash_load_config(void* h, const char* path_or_dir, Ink2DFlashConfig* out_cfg);

// Validates DFlash2 config.json, target shape compatibility, and model.safetensors tensor manifest (if present).
INK2_API int ink2_dflash_validate(void* h, const char* path_or_dir, char* err_out, int err_cap);
INK2_API int ink2_dflash_active(void* h);
INK2_API int ink2_dflash_unload(void* h);

// ---- Step 5: Deterministic Rejection Sampling (splitmix64, Zero Dependencies) ----

// Greedy exact & unbiased sampled rejection with independent residual salt.
// Returns accepted draft count a in [0..K] and writes out_accepted_and_next[0..a]; returns -1 on error.
INK2_API int ink2_accept_tokens(int* out_accepted_and_next, const int* draft_tokens, int K, int V,
                                const float* verify_logits, const float* draft_logits,
                                const int* verify_argmax, float temp, int top_k, float top_p,
                                float min_p, unsigned long long seed, long long step);

INK2_API int ink2_accept_tokens_sparse(int* out_accepted_and_next, const int* draft_tokens, int K, int V,
                                       const float* verify_logits, const int* draft_cand_ids,
                                       const float* draft_cand_probs, int K_sel,
                                       const int* verify_argmax, float temp, int top_k, float top_p,
                                       float min_p, unsigned long long seed, long long step);

// ---- Step 6: Self-Contained UTF-8 Safe MappedFile Loader (.yskn v2 & .safetensors) ----

enum {
  INK2_FILE_UNKNOWN     = 0,
  INK2_FILE_SAFETENSORS = 1,
  INK2_FILE_YSKN_V2     = 2
};

typedef struct Ink2FileProbe {
  int format;              // INK2_FILE_*
  int version;             // 2 for .yskn v2, 1 for .safetensors, 0 unknown
  int tensor_count;        // number of declared tensors
  int crc_ok;              // 1 if header CRC-32 (.yskn v2) / bounds (.safetensors) verified
  long long file_bytes;    // total file size in bytes
  long long header_bytes;  // JSON header byte length
  long long data_offset;   // byte offset where tensor payload starts
} Ink2FileProbe;

// Probes and validates a .yskn v2 or .safetensors file via UTF-8 safe yskn::core::MappedFile.
INK2_API int ink2_probe_file(const char* utf8_path, Ink2FileProbe* out_probe, char* err_out, int err_cap);

// Validates a .safetensors header via MappedFile and optionally copies the JSON manifest into json_out.
// Returns 0 on success, -1 on error.
INK2_API int ink2_load_safetensors_manifest(const char* utf8_path, char* json_out, int json_cap,
                                            int* tensor_count_out, char* err_out, int err_cap);

// Loads validated tensors from a .safetensors or .yskn v2 file into engine `h` (optional prefix_filter).
// Returns number of tensors uploaded (>= 0) on success, -1 on error.
INK2_API int ink2_load_file(void* h, const char* utf8_path, const char* prefix_filter,
                            char* err_out, int err_cap);
