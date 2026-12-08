// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
// Unified Inkling-2 extension C API definitions (included at the end of ink2_engine.cpp,
// mirroring ink2_drafter.inc so core ABI 3-way parity in ink2_engine.cpp stays 49/49/49).

namespace {

inline void ext_write_err(char* out, int cap, const std::string& msg) noexcept {
  if (out && cap > 0) snprintf(out, (size_t)cap, "%s", msg.c_str());
}

inline uint64_t ext_fnv1a(const void* data, size_t nbytes, uint64_t seed = 14695981039346656037ull) noexcept {
  const auto* p = static_cast<const unsigned char*>(data);
  uint64_t h = seed;
  for (size_t i = 0; i < nbytes; ++i) {
    h ^= static_cast<uint64_t>(p[i]);
    h *= 1099511628211ull;
  }
  return h ? h : 1ull;
}

void set_suppress_single(Engine* e, const uint8_t* bits, int vocab) {
  if (!bits) {
    e->suppress_on_ = false;
    e->h_suppress_.clear();
    if (e->d_suppress_) e->be->zero(e->d_suppress_, (size_t)vocab);
    e->free_graphs();
    return;
  }
  if (!e->d_suppress_) {
    e->d_suppress_ = e->alloc<u8>((size_t)vocab);
  }
  e->h_suppress_.assign(bits, bits + vocab);
  e->be->upload(e->d_suppress_, bits, (size_t)vocab);
  e->suppress_on_ = true;
  e->check_backend();
  e->free_graphs();
}

void dflash_release_taps(Engine* e) noexcept {
  e->dflash_.active = false;
  e->dflash_.cert_argmax = false;
  e->dflash_.tap_rows = 0;
  e->dflash_.valid_rows = 0;
  e->dflash_.pass_start_pos = 0;
  // Owned pointers are released with Engine::owned; zero flags and invalidate graphs.
  if (e->finalized) e->free_graphs();
}

void dflash_ensure_taps(Engine* e) {
  const int rows = e->max_rows;
  const int H = e->c.hidden;
  const size_t bytes = (size_t)rows * (size_t)H * sizeof(float);
  if (!e->dflash_.taps[0] || e->dflash_.tap_rows < rows) {
    for (int i = 0; i < 4; ++i) {
      e->dflash_.taps[i] = e->alloc<float>((size_t)rows * (size_t)H);
    }
    e->dflash_.tap_rows = rows;
  }
  for (int i = 0; i < 4; ++i) {
    if (e->dflash_.taps[i]) e->be->zero(e->dflash_.taps[i], bytes);
  }
  e->dflash_.valid_rows = 0;
  e->dflash_.pass_start_pos = e->pos;
}

#if defined(INK2_WITH_CUDA) && defined(INK2_WITH_STEER)
uint64_t compute_next_steer_hash(uint64_t prev_hash, const char* raw_spec) {
  uint64_t h = prev_hash ? prev_hash : 14695981039346656037ull;
  const yskn::core::SteerSpec sp = yskn::core::parse_steer_spec(raw_spec);
  h = ext_fnv1a(raw_spec, strlen(raw_spec), h);
  h = ext_fnv1a(&sp.scale, sizeof(sp.scale), h);
  h = ext_fnv1a(&sp.has_attn, sizeof(sp.has_attn), h);
  h = ext_fnv1a(&sp.attn, sizeof(sp.attn), h);
  h = ext_fnv1a(&sp.has_ffn, sizeof(sp.has_ffn), h);
  h = ext_fnv1a(&sp.ffn, sizeof(sp.ffn), h);
  h = ext_fnv1a(&sp.has_norm, sizeof(sp.has_norm), h);
  h = ext_fnv1a(&sp.preserve_norm, sizeof(sp.preserve_norm), h);
  yskn::core::MappedFile mf;
  mf.open(sp.path);
  const uint64_t fsz = static_cast<uint64_t>(mf.size());
  h = ext_fnv1a(&fsz, sizeof(fsz), h);
  if (mf.data() && mf.size() > 0) {
    const uint8_t* p = mf.data();
    const size_t n = mf.size();
    const size_t n8 = n / 8u;
    for (size_t i = 0; i < n8; ++i) {
      uint64_t w = 0;
      memcpy(&w, p + i * 8u, sizeof(w));
      h ^= w + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
      h *= 1099511628211ull;
    }
    if (n & 7u) {
      h = ext_fnv1a(p + n8 * 8u, n & 7u, h);
    }
  }
  return h ? h : 1ull;
}
#endif

}  // namespace

// ---- Step 1: Suppress, Cancel, Steer ----

INK2_API int ink2_set_suppress(void* h, const int* ids, int n) {
  API_BEGIN(h)
  if (!e) fail("no engine");
  if (!e->finalized) fail("set_suppress before finalize");
  const int full_vocab = e->tp_size > 1 ? e->c_full.vocab : e->c.vocab;
  if (!ids || n <= 0) {
    set_suppress_single(e, nullptr, e->c.vocab);
    if (e->tp_size == 2 && e->tp_peer) set_suppress_single(e->tp_peer, nullptr, e->tp_peer->c.vocab);
    return 0;
  }
  std::vector<uint8_t> bits((size_t)full_vocab, 0u);
  for (int i = 0; i < n; ++i) {
    const int id = ids[i];
    if (id < 0 || id >= full_vocab) fail(fmt("suppress token id %d out of range [0, %d)", id, full_vocab));
    bits[(size_t)id] = 1u;
  }
  if (e->tp_size == 2 && e->tp_peer) {
    set_suppress_single(e, bits.data(), e->c.vocab);
    set_suppress_single(e->tp_peer, bits.data() + e->tp_peer->tp_vocab_off, e->tp_peer->c.vocab);
  } else {
    set_suppress_single(e, bits.data(), e->c.vocab);
  }
  return 0;
  API_END
}

INK2_API int ink2_cancel(void* h) {
  Engine* e = (Engine*)h;
  if (!e) {
    g_last_error = "no engine";
    return -1;
  }
  e->cancel_.request();
  if (e->tp_peer) e->tp_peer->cancel_.request();
  return 0;
}

INK2_API int ink2_cancel_clear(void* h) {
  Engine* e = (Engine*)h;
  if (!e) {
    g_last_error = "no engine";
    return -1;
  }
  e->cancel_.clear();
  if (e->tp_peer) e->tp_peer->cancel_.clear();
  return 0;
}

INK2_API int ink2_is_cancelled(void* h) {
  Engine* e = (Engine*)h;
  if (!e) return 0;
  return e->cancel_.is_cancelled() ? 1 : 0;
}

INK2_API int ink2_steer_add(void* h, const char* spec) {
  API_BEGIN(h)
  if (!e) fail("no engine");
  if (!spec || !spec[0]) fail("ink2_steer_add: empty spec");
  if (!e->finalized) fail("ink2_steer_add before finalize");
#if defined(INK2_WITH_CUDA) && defined(INK2_WITH_STEER)
  if (std::string(e->be->name()) != "cuda") fail("ink2_steer_add requires the cuda backend");
  cudaSetDevice(e->be->device_id());
  e->steer_.add_spec(spec, e->c.hidden, e->c.layers, static_cast<cudaStream_t>(e->be->native_stream()),
                     e->max_rows > 512 ? e->max_rows : 512);
  if (e->tp_size == 2 && e->tp_peer) {
    try {
      cudaSetDevice(e->tp_peer->be->device_id());
      e->tp_peer->steer_.add_spec(spec, e->tp_peer->c.hidden, e->tp_peer->c.layers,
                                  static_cast<cudaStream_t>(e->tp_peer->be->native_stream()),
                                  e->tp_peer->max_rows > 512 ? e->tp_peer->max_rows : 512);
    } catch (...) {
      cudaSetDevice(e->be->device_id());
      e->steer_.clear();
      e->steer_hash_ = 0ull;
      e->prefix_cache_.invalidate_all();
      cudaSetDevice(e->tp_peer->be->device_id());
      e->tp_peer->steer_.clear();
      e->tp_peer->steer_hash_ = 0ull;
      e->tp_peer->prefix_cache_.invalidate_all();
      throw;
    }
  }
  const uint64_t next_sh = compute_next_steer_hash(e->steer_hash_, spec);
  e->steer_hash_ = next_sh;
  e->prefix_cache_.invalidate_all();
  e->free_graphs();
  if (e->tp_peer) {
    e->tp_peer->steer_hash_ = next_sh;
    e->tp_peer->prefix_cache_.invalidate_all();
    e->tp_peer->free_graphs();
  }
  return 0;
#else
  fail("ink2_steer_add requires a CUDA/HIP steering-enabled build");
#endif
  API_END
}

INK2_API int ink2_steer_clear(void* h) {
  API_BEGIN(h)
  if (!e) fail("no engine");
#if defined(INK2_WITH_CUDA) && defined(INK2_WITH_STEER)
  if (std::string(e->be->name()) == "cuda") {
    cudaSetDevice(e->be->device_id());
    e->steer_.clear();
    if (e->tp_peer && std::string(e->tp_peer->be->name()) == "cuda") {
      cudaSetDevice(e->tp_peer->be->device_id());
      e->tp_peer->steer_.clear();
    }
  }
#endif
  e->steer_hash_ = 0ull;
  e->prefix_cache_.invalidate_all();
  e->free_graphs();
  if (e->tp_peer) {
    e->tp_peer->steer_hash_ = 0ull;
    e->tp_peer->prefix_cache_.invalidate_all();
    e->tp_peer->free_graphs();
  }
  return 0;
  API_END
}

INK2_API int ink2_steer_info(void* h, int* count_out, long long* vram_bytes_out) {
  API_BEGIN(h)
  if (!e) fail("no engine");
  int cnt = 0;
  long long vram = 0;
#if defined(INK2_WITH_CUDA) && defined(INK2_WITH_STEER)
  cnt = e->steer_.count();
  vram = static_cast<long long>(e->steer_.vram_bytes());
  if (e->tp_peer) vram += static_cast<long long>(e->tp_peer->steer_.vram_bytes());
#endif
  if (count_out) *count_out = cnt;
  if (vram_bytes_out) *vram_bytes_out = vram;
  return 0;
  API_END
}

// ---- Step 2: RotG4-128 Prefix Cache ----

INK2_API int ink2_prefix_cache_enable(void* h, int enable) {
  API_BEGIN(h)
  if (!e) fail("no engine");
  e->prefix_cache_.set_enabled(enable != 0);
  if (!enable) e->prefix_cache_.clear(e->be ? e->be->native_stream() : nullptr);
  return 0;
  API_END
}

INK2_API int ink2_prefix_cache_clear(void* h) {
  API_BEGIN(h)
  if (!e) fail("no engine");
  e->prefix_cache_.clear(e->be ? e->be->native_stream() : nullptr);
  return 0;
  API_END
}

INK2_API int ink2_prefix_cache_save(void* h) {
  API_BEGIN(h)
  if (!e) fail("no engine");
  if (!e->finalized) fail("prefix_cache_save before finalize");
  if (!e->prefix_cache_.enabled()) return 0;
  if (e->pos <= 0) return 0;
  const bool saved = e->capture_prefix(e->pos, inkling2::PrefixSnapKind::kPromptEnd);
  return saved ? 1 : 0;
  API_END
}

INK2_API int ink2_prefix_cache_stats(void* h, int* valid_slots, int* latest_pos,
                                     long long* hits, long long* misses,
                                     long long* saved_tokens, long long* host_bytes) {
  API_BEGIN(h)
  if (!e) fail("no engine");
  if (valid_slots) *valid_slots = e->prefix_cache_.valid_count();
  if (latest_pos) *latest_pos = e->prefix_cache_.latest_pos();
  if (hits) *hits = e->prefix_cache_.hits();
  if (misses) *misses = e->prefix_cache_.misses();
  if (saved_tokens) *saved_tokens = e->prefix_cache_.saved_tokens();
  if (host_bytes) *host_bytes = e->prefix_cache_.host_bytes();
  return 0;
  API_END
}

// ---- Step 3: Tree Commit & Tree Info ----

INK2_API int ink2_tree_commit(void* h, const int* path, int path_len,
                              const float* stage_sconv, int rows_per_visit,
                              float* tap0, float* tap1, float* tap2, float* tap3) {
  API_BEGIN(h)
  if (!path || path_len < 0) fail("ink2_tree_commit: invalid path");
  if (path_len == 0) return 0;
  if (!e) {
    // Standalone host tap compaction (rows_per_visit carries hidden dimension).
    if (rows_per_visit <= 0) fail("ink2_tree_commit: rows_per_visit (hidden) must be positive when h == NULL");
    inkling2::tree::compact_taps_host(tap0, tap1, tap2, tap3, reinterpret_cast<const int32_t*>(path), path_len,
                                      rows_per_visit);
    return 0;
  }
  if (!e->finalized) fail("ink2_tree_commit before finalize");
  const int H = e->c.hidden;
  const int nv = (int)e->visits.size();
  int max_kv = 0;
  for (int v = 0; v < nv; ++v) {
    const Layer& L = e->layers[e->visits[v].layer];
    const int kvw = L.nkv * L.hd;
    if (kvw > max_kv) max_kv = kvw;
  }

  float* t0 = tap0;
  float* t1 = tap1;
  float* t2 = tap2;
  float* t3 = tap3;
  bool internal_taps = false;
  if (!t0 && !t1 && !t2 && !t3 && e->dflash_.active && e->dflash_.taps[0]) {
    t0 = e->dflash_.taps[0];
    t1 = e->dflash_.taps[1];
    t2 = e->dflash_.taps[2];
    t3 = e->dflash_.taps[3];
    internal_taps = true;
  }
  const int n_clamped = path_len < INK2_MAX_TREE ? path_len : INK2_MAX_TREE;

  const bool is_cuda = std::string(e->be->name()) == "cuda";
#ifdef INK2_WITH_CUDA
  if (is_cuda) {
    void* stream = e->be->native_stream();
    if (!e->d_tree_path_) e->d_tree_path_ = e->alloc<int>(INK2_MAX_TREE);
    e->be->upload(e->d_tree_path_, path, (size_t)n_clamped * sizeof(int));
    if (stage_sconv && rows_per_visit > 0) {
      if (!e->d_tree_kh_) {
        std::vector<float*> kh(nv), vh(nv), ah(nv), mh(nv);
        std::vector<int> kvw(nv);
        for (int v = 0; v < nv; ++v) {
          kh[v] = e->visits[v].khist;
          vh[v] = e->visits[v].vhist;
          ah[v] = e->visits[v].ahist;
          mh[v] = e->visits[v].mhist;
          kvw[v] = e->layers[e->visits[v].layer].nkv * e->layers[e->visits[v].layer].hd;
        }
        e->d_tree_kh_ = e->alloc<float*>((size_t)nv);
        e->d_tree_vh_ = e->alloc<float*>((size_t)nv);
        e->d_tree_ah_ = e->alloc<float*>((size_t)nv);
        e->d_tree_mh_ = e->alloc<float*>((size_t)nv);
        e->d_tree_kvw_ = e->alloc<int>((size_t)nv);
        e->be->upload(e->d_tree_kh_, kh.data(), (size_t)nv * sizeof(float*));
        e->be->upload(e->d_tree_vh_, vh.data(), (size_t)nv * sizeof(float*));
        e->be->upload(e->d_tree_ah_, ah.data(), (size_t)nv * sizeof(float*));
        e->be->upload(e->d_tree_mh_, mh.data(), (size_t)nv * sizeof(float*));
        e->be->upload(e->d_tree_kvw_, kvw.data(), (size_t)nv * sizeof(int));
      }
      inkling2::tree::launch_tree_commit_sconv_ring(
          e->d_tree_kh_, e->d_tree_vh_, e->d_tree_ah_, e->d_tree_mh_, e->d_tree_kvw_,
          nv, e->hr, H, e->pos, stage_sconv, rows_per_visit, max_kv,
          reinterpret_cast<const int32_t*>(e->d_tree_path_), n_clamped, stream);
    }
    if (t0 || t1 || t2 || t3) {
      inkling2::tree::launch_tree_compact_taps(
          t0, t1, t2, t3, reinterpret_cast<const int32_t*>(e->d_tree_path_), n_clamped, H, stream);
    }
    if (internal_taps) e->dflash_.valid_rows = n_clamped;
    e->be->sync();
    e->check_backend();
    return 0;
  }
#endif
  (void)is_cuda;
  if (stage_sconv && rows_per_visit > 0) {
    std::vector<float*> kh(nv), vh(nv), ah(nv), mh(nv);
    std::vector<int> kvw(nv);
    for (int v = 0; v < nv; ++v) {
      kh[v] = e->visits[v].khist;
      vh[v] = e->visits[v].vhist;
      ah[v] = e->visits[v].ahist;
      mh[v] = e->visits[v].mhist;
      kvw[v] = e->layers[e->visits[v].layer].nkv * e->layers[e->visits[v].layer].hd;
    }
    inkling2::tree::commit_sconv_ring_host(
        kh.data(), vh.data(), ah.data(), mh.data(), kvw.data(),
        nv, e->hr, H, e->pos, stage_sconv, rows_per_visit, max_kv,
        reinterpret_cast<const int32_t*>(path), path_len);
  }
  if (t0 || t1 || t2 || t3) {
    inkling2::tree::compact_taps_host(t0, t1, t2, t3, reinterpret_cast<const int32_t*>(path), path_len, H);
  }
  if (internal_taps) e->dflash_.valid_rows = n_clamped;
  return 0;
  API_END
}

INK2_API int ink2_tree_info(void* h, int* ready_out, int* max_nodes_out, int* graph_count_out) {
  Engine* e = (Engine*)h;
  if (ready_out) *ready_out = inkling2::tree::tree_commit_ready() ? 1 : 0;
  if (max_nodes_out) *max_nodes_out = e ? e->tree_state_.max_nodes : INK2_MAX_TREE;
  if (graph_count_out) *graph_count_out = e ? e->tree_state_.graph_count() : 0;
  return 0;
}

// ---- Step 4: DFlash2 Config, Validation & 4-Tap Hook ----

INK2_API int ink2_dflash_load_config(void* h, const char* path_or_dir, Ink2DFlashConfig* out_cfg) {
  API_BEGIN(h)
  if (!path_or_dir || !path_or_dir[0]) fail("ink2_dflash_load_config: empty path");
  const Ink2DFlashConfig cfg = inkling2::dflash2::parse_dflash_config(path_or_dir);
  if (e && e->finalized) {
    inkling2::dflash2::check_dflash_shape(cfg, &e->c_full, (int)e->visits.size(), path_or_dir);
    e->dflash_.cfg = cfg;
    dflash_ensure_taps(e);
    e->dflash_.active = true;
    e->dflash_.cert_argmax = (e->c.logit_cap <= 0.0f) && ((e->c.hidden & 255) == 0);
    e->free_graphs();
  }
  if (out_cfg) *out_cfg = cfg;
  return 0;
  API_END
}

INK2_API int ink2_dflash_validate(void* h, const char* path_or_dir, char* err_out, int err_cap) {
  if (err_out && err_cap > 0) err_out[0] = '\0';
  Engine* e = (Engine*)h;
  try {
    if (!path_or_dir || !path_or_dir[0]) fail("ink2_dflash_validate: empty path");
    const Ink2Config* tc = (e && e->finalized) ? &e->c_full : nullptr;
    const int nv = (e && e->finalized) ? (int)e->visits.size() : 48;
    (void)inkling2::dflash2::validate_dflash_bundle(path_or_dir, tc, nv);
    return 0;
  } catch (const std::exception& ex) {
    (e ? e->err : g_last_error) = ex.what();
    ext_write_err(err_out, err_cap, ex.what());
    return -1;
  }
}

INK2_API int ink2_dflash_active(void* h) {
  Engine* e = (Engine*)h;
  return (e && e->dflash_.active) ? 1 : 0;
}

INK2_API int ink2_dflash_unload(void* h) {
  API_BEGIN(h)
  if (!e) fail("no engine");
  dflash_release_taps(e);
  return 0;
  API_END
}
