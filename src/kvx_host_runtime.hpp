// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
#pragma once
// ============================================================================
// kvx_host_runtime.hpp -- Zero-calibration deterministic Pure-RHT RotG4 host
//                         runtime managing GPU descriptors (`KvxLayerDesc`).
// ============================================================================

#include "q35_kvx_post_combine.cuh"
#include <cuda_runtime.h>
#include <functional>
#include <stdexcept>
#include <vector>

namespace yskn_kvx {

struct KvxHostHead {
  KvxProfile k_prof = KVX_PROF_4444;
  KvxProfile v_prof = KVX_PROF_4444;
  std::vector<float> mu_k_nope; // [192]
  std::vector<float> mu_v;      // [256]
  std::vector<float> mu_v_raw;  // [256]
  std::vector<float> wk_gain;   // [256]
  std::vector<float> wq_gain;   // [256]
  std::vector<float> wv_gain;   // [256]
  std::vector<float> wo_gain;   // [256]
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
      H.k_prof = KVX_PROF_4444;
      H.v_prof = KVX_PROF_4444;
      H.mu_k_nope.assign(KVX_ND_DIM, 0.0f);
      H.mu_v.assign(KVX_HD_DIM, 0.0f);
      H.mu_v_raw.assign(KVX_HD_DIM, 0.0f);
      H.wk_gain = def_sign;
      H.wq_gain = def_sign;
      H.wv_gain = def_sign;
      H.wo_gain = def_sign;
    }
  }

  int row_stride_bytes() const {
    return 128;
  }

  void upload_to_gpu(cudaStream_t st = 0, std::function<uint8_t*(size_t)> custom_alloc = nullptr) {
    if (d_arena && owns_arena) {
      cudaFree(d_arena);
    }
    d_arena = nullptr;
    owns_arena = false;

    const uint32_t L = hdr.n_layers;
    const uint32_t H = hdr.n_kvh;

    auto align256 = [](size_t x) { return (x + 255u) & ~size_t(255u); };
    const size_t zero_vec_bytes = align256(H * KVX_HD_DIM * sizeof(float));
    const size_t per_layer_bytes =
        align256(H * sizeof(uint8_t)) * 2 +
        align256(H * KVX_ND_DIM * sizeof(float)) +
        align256(H * KVX_HD_DIM * sizeof(float)) * 6;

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

      const size_t o_kp  = alloc_slice(H);
      const size_t o_vp  = alloc_slice(H);
      const size_t o_muk = alloc_slice(H * KVX_ND_DIM * sizeof(float));
      const size_t o_muv = alloc_slice(H * KVX_HD_DIM * sizeof(float));
      const size_t o_mvr = alloc_slice(H * KVX_HD_DIM * sizeof(float));
      const size_t o_wk  = alloc_slice(H * KVX_HD_DIM * sizeof(float));
      const size_t o_wq  = alloc_slice(H * KVX_HD_DIM * sizeof(float));
      const size_t o_wv  = alloc_slice(H * KVX_HD_DIM * sizeof(float));
      const size_t o_wo  = alloc_slice(H * KVX_HD_DIM * sizeof(float));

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
