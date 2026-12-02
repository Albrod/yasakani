// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
#pragma once
// ============================================================================
// kvx_host_runtime.hpp -- Parses `kvx_gosset.bin` ("YKVX" v2 & v3), pre-transposes
//                         `U_V^T` on host for coalesced GPU restore, supports
//                         zero-blob `KVX-Lite` fallback and `KVX-Ultra` override,
//                         and manages GPU calibration buffers + `KvxLayerDesc`.
// ============================================================================

#include "q35_kvx_post_combine.cuh"
#include <cuda_runtime.h>
#include <fstream>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace yskn_kvx {

struct KvxHostHead {
  KvxProfile k_prof = KVX_PROF_6442;
  KvxProfile v_prof = KVX_PROF_6442;
  std::vector<float>    mu_k_nope; // [192]
  std::vector<float>    mu_v;      // [256]
  std::vector<float>    mu_v_raw;  // [256]
  std::vector<float>    wk_gain;   // [256]
  std::vector<float>    wq_gain;   // [256]
  std::vector<float>    wv_gain;   // [256]
  std::vector<float>    wo_gain;   // [256]
  std::vector<uint16_t> uk_raw;    // [256 * 256] (Q1.14 int16 bits if FLAG_BASIS_Q14, else BF16 bits)
  std::vector<uint16_t> uv_raw;    // [256 * 256]
  std::vector<float>    gk_post;   // [256] if FLAG_POST_COMPAND
  std::vector<float>    gq_post;   // [256] if FLAG_POST_COMPAND
  std::vector<float>    gv_post;   // [256] if FLAG_POST_COMPAND
  std::vector<float>    go_post;   // [256] if FLAG_POST_COMPAND
};

class KvxRuntime {
 public:
  KvxBlobHeader hdr{};
  std::vector<KvxHostHead> heads; // size = n_layers * n_kvh
  uint8_t* d_arena = nullptr;
  bool owns_arena = false;
  std::vector<KvxLayerDesc> layer_descs;
  std::vector<KvxLayerDesc> loop_layer_descs; // Zero-mean descriptors for recurrent loop passes (t >= 2)

  ~KvxRuntime() {
    if (d_arena && owns_arena) {
      cudaFree(d_arena);
    }
    d_arena = nullptr;
    owns_arena = false;
  }

  void load_from_file(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) throw std::runtime_error("KVX: failed to open blob: " + path);
    const size_t sz = (size_t)ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(sz);
    if (!ifs.read(reinterpret_cast<char*>(buf.data()), (std::streamsize)sz)) {
      throw std::runtime_error("KVX: short read on blob: " + path);
    }
    load_from_memory(buf.data(), buf.size());
  }

  void load_from_memory(const uint8_t* data, size_t size) {
    if (size < sizeof(KvxBlobHeader)) {
      throw std::runtime_error("KVX: blob smaller than header");
    }
    memcpy(&hdr, data, sizeof(KvxBlobHeader));
    if (hdr.magic != KVX_MAGIC || hdr.version != KVX_VERSION) {
      throw std::runtime_error("KVX: invalid magic or unsupported version");
    }
    if (hdr.head_dim != KVX_HD_DIM || hdr.rope_dim != KVX_RD_DIM) {
      throw std::runtime_error("KVX: head_dim / rope_dim mismatch (expected 256 / 64)");
    }

    const size_t total_heads = (size_t)hdr.n_layers * hdr.n_kvh;
    size_t off = sizeof(KvxBlobHeader);
    auto need = [&](size_t bytes) {
      if (off + bytes > size) throw std::runtime_error("KVX: truncated blob payload");
    };

    need(total_heads * sizeof(KvxHeadMeta));
    std::vector<KvxHeadMeta> metas(total_heads);
    memcpy(metas.data(), data + off, total_heads * sizeof(KvxHeadMeta));
    off += total_heads * sizeof(KvxHeadMeta);

    heads.assign(total_heads, KvxHostHead{});
    const bool has_uk   = (hdr.mode == KVX_MODE_B_SPECT);
    const bool has_uv   = (hdr.mode == KVX_MODE_B_SPECT) && ((hdr.flags & KVX_FLAG_UV_FUSED_WO) == 0u);
    const bool has_post = (hdr.mode == KVX_MODE_B_SPECT) && ((hdr.flags & KVX_FLAG_POST_COMPAND) != 0u);

    for (size_t idx = 0; idx < total_heads; ++idx) {
      KvxHostHead& H = heads[idx];
      H.k_prof = (KvxProfile)metas[idx].k_prof;
      H.v_prof = (KvxProfile)metas[idx].v_prof;

      auto rd_f32 = [&](std::vector<float>& dst, size_t n) {
        need(n * sizeof(float));
        dst.resize(n);
        memcpy(dst.data(), data + off, n * sizeof(float));
        off += n * sizeof(float);
      };
      auto rd_u16 = [&](std::vector<uint16_t>& dst, size_t n) {
        need(n * sizeof(uint16_t));
        dst.resize(n);
        memcpy(dst.data(), data + off, n * sizeof(uint16_t));
        off += n * sizeof(uint16_t);
      };

      rd_f32(H.mu_k_nope, KVX_ND_DIM);
      rd_f32(H.mu_v,      KVX_HD_DIM);
      rd_f32(H.mu_v_raw,  KVX_HD_DIM);
      rd_f32(H.wk_gain,   KVX_HD_DIM);
      rd_f32(H.wq_gain,   KVX_HD_DIM);
      rd_f32(H.wv_gain,   KVX_HD_DIM);
      rd_f32(H.wo_gain,   KVX_HD_DIM);
      if (has_uk) rd_u16(H.uk_raw, KVX_HD_DIM * KVX_HD_DIM);
      if (has_uv) rd_u16(H.uv_raw, KVX_HD_DIM * KVX_HD_DIM);
      if (has_post) {
        rd_f32(H.gk_post, KVX_HD_DIM);
        rd_f32(H.gq_post, KVX_HD_DIM);
        rd_f32(H.gv_post, KVX_HD_DIM);
        rd_f32(H.go_post, KVX_HD_DIM);
      }
    }
  }

  void init_uncalibrated_lite(uint32_t n_layers, uint32_t n_kvh) {
    hdr.magic    = KVX_MAGIC;
    hdr.version  = KVX_VERSION;
    hdr.mode     = KVX_MODE_A_LITE;
    hdr.n_layers = n_layers;
    hdr.n_kvh    = n_kvh;
    hdr.head_dim = KVX_HD_DIM;
    hdr.rope_dim = KVX_RD_DIM;
    hdr.flags    = 0u;

    const size_t total_heads = (size_t)n_layers * n_kvh;
    heads.assign(total_heads, KvxHostHead{});
    std::vector<float> def_sign(KVX_HD_DIM);
    for (int d = 0; d < KVX_HD_DIM; ++d) def_sign[(size_t)d] = kvx_default_sign(d);

    for (size_t idx = 0; idx < total_heads; ++idx) {
      KvxHostHead& H = heads[idx];
      H.k_prof    = KVX_PROF_4444;
      H.v_prof    = KVX_PROF_4444;
      H.mu_k_nope.assign(KVX_ND_DIM, 0.0f);
      H.mu_v.assign(KVX_HD_DIM, 0.0f);
      H.mu_v_raw.assign(KVX_HD_DIM, 0.0f);
      H.wk_gain = def_sign;
      H.wq_gain = def_sign;
      H.wv_gain = def_sign;
      H.wo_gain = def_sign;
    }
  }

  void apply_mode_override(const std::string& req) {
    if (req == "lite") {
      if (hdr.mode == KVX_MODE_B_SPECT) {
        if (hdr.flags & KVX_FLAG_WV_PREFUSED) {
          throw std::runtime_error("KVX: cannot switch W_V-pre-fused Mode B blob to Mode A lite");
        }
        hdr.mode  = KVX_MODE_A_LITE;
        hdr.flags = 0u;
        std::vector<float> def_sign(KVX_HD_DIM);
        for (int d = 0; d < KVX_HD_DIM; ++d) def_sign[(size_t)d] = kvx_default_sign(d);
        for (KvxHostHead& H : heads) {
          H.k_prof = KVX_PROF_4444;
          H.v_prof = KVX_PROF_4444;
          H.mu_v   = H.mu_v_raw;
          H.wk_gain = def_sign;
          H.wq_gain = def_sign;
          H.wv_gain = def_sign;
          H.wo_gain = def_sign;
          H.uk_raw.clear();
          H.uv_raw.clear();
          H.gk_post.clear(); H.gq_post.clear(); H.gv_post.clear(); H.go_post.clear();
        }
      }
    } else if (req == "ultra") {
      if (hdr.mode != KVX_MODE_B_SPECT) {
        throw std::runtime_error("KVX: ultra mode (96B/vec, 13,312 B/tok) requires a Mode B spectral kvx_gosset.bin");
      }
      if ((hdr.flags & KVX_FLAG_ULTRA_96B) == 0u) {
        hdr.flags &= ~KVX_FLAG_POST_COMPAND;
        hdr.flags |= KVX_FLAG_ULTRA_96B;
        for (KvxHostHead& H : heads) {
          H.k_prof = KVX_PROF_6420;
          H.v_prof = KVX_PROF_6420;
        }
      }
    } else if (req == "max") {
      if (hdr.mode != KVX_MODE_B_SPECT) {
        throw std::runtime_error("KVX: max mode requires a Mode B spectral kvx_gosset.bin");
      }
      hdr.flags &= ~(KVX_FLAG_ULTRA_96B | KVX_FLAG_POST_COMPAND);
      for (KvxHostHead& H : heads) {
        H.k_prof = KVX_PROF_8422;
        H.v_prof = KVX_PROF_6442;
      }
    } else if (req == "pro" || req == "spectral") {
      if (hdr.mode == KVX_MODE_B_SPECT && (hdr.flags & KVX_FLAG_ULTRA_96B)) {
        hdr.flags &= ~KVX_FLAG_ULTRA_96B;
        for (KvxHostHead& H : heads) {
          if (H.k_prof == KVX_PROF_6420 || H.k_prof == KVX_PROF_4422) H.k_prof = KVX_PROF_6442;
          if (H.v_prof == KVX_PROF_6420 || H.v_prof == KVX_PROF_4422) H.v_prof = KVX_PROF_6442;
        }
      }
    }
  }

  int row_stride_bytes() const {
    return (hdr.flags & KVX_FLAG_ULTRA_96B) ? 96 : 128;
  }

  void upload_to_gpu(cudaStream_t st = 0, std::function<uint8_t*(size_t)> custom_alloc = nullptr) {
    if (d_arena && owns_arena) {
      cudaFree(d_arena);
    }
    d_arena = nullptr;
    owns_arena = false;

    const uint32_t L = hdr.n_layers;
    const uint32_t H = hdr.n_kvh;
    const bool has_uk   = (hdr.mode == KVX_MODE_B_SPECT);
    const bool has_uv   = (hdr.mode == KVX_MODE_B_SPECT) && ((hdr.flags & KVX_FLAG_UV_FUSED_WO) == 0u);
    const bool has_post = (hdr.mode == KVX_MODE_B_SPECT) && ((hdr.flags & KVX_FLAG_POST_COMPAND) != 0u);

    auto align256 = [](size_t x) { return (x + 255u) & ~size_t(255u); };
    const size_t zero_vec_bytes = align256(H * KVX_HD_DIM * sizeof(float));
    const size_t per_layer_bytes =
        align256(H * sizeof(uint8_t)) * 2 +
        align256(H * KVX_ND_DIM * sizeof(float)) +
        align256(H * KVX_HD_DIM * sizeof(float)) * 6 +
        (has_uk ? align256((size_t)H * 65536 * sizeof(uint16_t)) : 0) +
        (has_uv ? align256((size_t)H * 65536 * sizeof(uint16_t)) * 2 : 0) +
        (has_post ? align256(H * KVX_HD_DIM * sizeof(float)) * 4 : 0);

    const size_t total_bytes = zero_vec_bytes + L * per_layer_bytes;
    std::vector<uint8_t> staging(total_bytes, 0);
    if (custom_alloc) {
      d_arena = custom_alloc(total_bytes);
      owns_arena = false;
    } else {
      if (cudaMalloc(&d_arena, total_bytes) != cudaSuccess) {
        throw std::runtime_error("KVX: cudaMalloc failed for calibration arena");
      }
      owns_arena = true;
    }

    layer_descs.assign(L, KvxLayerDesc{});
    loop_layer_descs.assign(L, KvxLayerDesc{});
    size_t cur = zero_vec_bytes;
    const float* d_zero_f32 = reinterpret_cast<const float*>(d_arena);

    std::vector<uint16_t> uv_trans(65536);

    for (uint32_t l = 0; l < L; ++l) {
      KvxLayerDesc& D = layer_descs[l];
      D.enabled = 1u;
      D.mode    = hdr.mode;
      D.flags   = hdr.flags;

      auto alloc_slice = [&](size_t bytes) -> size_t {
        size_t o = cur;
        cur += align256(bytes);
        return o;
      };

      const size_t o_kp   = alloc_slice(H);
      const size_t o_vp   = alloc_slice(H);
      const size_t o_muk  = alloc_slice(H * KVX_ND_DIM * sizeof(float));
      const size_t o_muv  = alloc_slice(H * KVX_HD_DIM * sizeof(float));
      const size_t o_mvr  = alloc_slice(H * KVX_HD_DIM * sizeof(float));
      const size_t o_wk   = alloc_slice(H * KVX_HD_DIM * sizeof(float));
      const size_t o_wq   = alloc_slice(H * KVX_HD_DIM * sizeof(float));
      const size_t o_wv   = alloc_slice(H * KVX_HD_DIM * sizeof(float));
      const size_t o_wo   = alloc_slice(H * KVX_HD_DIM * sizeof(float));
      const size_t o_uk   = has_uk   ? alloc_slice((size_t)H * 65536 * sizeof(uint16_t)) : 0;
      const size_t o_uv   = has_uv   ? alloc_slice((size_t)H * 65536 * sizeof(uint16_t)) : 0;
      const size_t o_uvi  = has_uv   ? alloc_slice((size_t)H * 65536 * sizeof(uint16_t)) : 0;
      const size_t o_gkp  = has_post ? alloc_slice(H * KVX_HD_DIM * sizeof(float)) : 0;
      const size_t o_gqp  = has_post ? alloc_slice(H * KVX_HD_DIM * sizeof(float)) : 0;
      const size_t o_gvp  = has_post ? alloc_slice(H * KVX_HD_DIM * sizeof(float)) : 0;
      const size_t o_gop  = has_post ? alloc_slice(H * KVX_HD_DIM * sizeof(float)) : 0;

      for (uint32_t h = 0; h < H; ++h) {
        const KvxHostHead& src = heads[l * H + h];
        staging[o_kp + h] = (uint8_t)src.k_prof;
        staging[o_vp + h] = (uint8_t)src.v_prof;
        memcpy(staging.data() + o_muk + h * KVX_ND_DIM * 4, src.mu_k_nope.data(), KVX_ND_DIM * 4);
        memcpy(staging.data() + o_muv + h * KVX_HD_DIM * 4, src.mu_v.data(),      KVX_HD_DIM * 4);
        memcpy(staging.data() + o_mvr + h * KVX_HD_DIM * 4, src.mu_v_raw.data(),  KVX_HD_DIM * 4);
        memcpy(staging.data() + o_wk  + h * KVX_HD_DIM * 4, src.wk_gain.data(),   KVX_HD_DIM * 4);
        memcpy(staging.data() + o_wq  + h * KVX_HD_DIM * 4, src.wq_gain.data(),   KVX_HD_DIM * 4);
        memcpy(staging.data() + o_wv  + h * KVX_HD_DIM * 4, src.wv_gain.data(),   KVX_HD_DIM * 4);
        memcpy(staging.data() + o_wo  + h * KVX_HD_DIM * 4, src.wo_gain.data(),   KVX_HD_DIM * 4);
        if (has_uk) {
          memcpy(staging.data() + o_uk + (size_t)h * 65536 * 2, src.uk_raw.data(), 65536 * 2);
        }
        if (has_uv) {
          memcpy(staging.data() + o_uv + (size_t)h * 65536 * 2, src.uv_raw.data(), 65536 * 2);
          for (int k = 0; k < 256; ++k) {
            for (int d = 0; d < 256; ++d) {
              uv_trans[k * 256 + d] = src.uv_raw[d * 256 + k];
            }
          }
          memcpy(staging.data() + o_uvi + (size_t)h * 65536 * 2, uv_trans.data(), 65536 * 2);
        }
        if (has_post) {
          memcpy(staging.data() + o_gkp + h * KVX_HD_DIM * 4, src.gk_post.data(), KVX_HD_DIM * 4);
          memcpy(staging.data() + o_gqp + h * KVX_HD_DIM * 4, src.gq_post.data(), KVX_HD_DIM * 4);
          memcpy(staging.data() + o_gvp + h * KVX_HD_DIM * 4, src.gv_post.data(), KVX_HD_DIM * 4);
          memcpy(staging.data() + o_gop + h * KVX_HD_DIM * 4, src.go_post.data(), KVX_HD_DIM * 4);
        }
      }

      D.d_k_prof    = reinterpret_cast<const uint8_t*>(d_arena + o_kp);
      D.d_v_prof    = reinterpret_cast<const uint8_t*>(d_arena + o_vp);
      D.d_mu_k_nope = reinterpret_cast<const float*>(d_arena + o_muk);
      D.d_mu_v      = reinterpret_cast<const float*>(d_arena + o_muv);
      D.d_mu_v_raw  = reinterpret_cast<const float*>(d_arena + o_mvr);
      D.d_wk_gain   = reinterpret_cast<const float*>(d_arena + o_wk);
      D.d_wq_gain   = reinterpret_cast<const float*>(d_arena + o_wq);
      D.d_wv_gain   = reinterpret_cast<const float*>(d_arena + o_wv);
      D.d_wo_gain   = reinterpret_cast<const float*>(d_arena + o_wo);
      D.d_uk_bf16   = has_uk   ? reinterpret_cast<const uint16_t*>(d_arena + o_uk)  : nullptr;
      D.d_uv_bf16   = has_uv   ? reinterpret_cast<const uint16_t*>(d_arena + o_uv)  : nullptr;
      D.d_uv_inv    = has_uv   ? reinterpret_cast<const uint16_t*>(d_arena + o_uvi) : nullptr;
      D.d_gk_post   = has_post ? reinterpret_cast<const float*>(d_arena + o_gkp)    : nullptr;
      D.d_gq_post   = has_post ? reinterpret_cast<const float*>(d_arena + o_gqp)    : nullptr;
      D.d_gv_post   = has_post ? reinterpret_cast<const float*>(d_arena + o_gvp)    : nullptr;
      D.d_go_post   = has_post ? reinterpret_cast<const float*>(d_arena + o_gop)    : nullptr;

      KvxLayerDesc LD = D;
      LD.d_mu_k_nope = d_zero_f32;
      LD.d_mu_v      = d_zero_f32;
      LD.d_mu_v_raw  = d_zero_f32;
      loop_layer_descs[l] = LD;
    }

    if (cudaMemcpyAsync(d_arena, staging.data(), total_bytes, cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
      throw std::runtime_error("KVX: failed to upload calibration arena to GPU");
    }
  }
};

} // namespace yskn_kvx
