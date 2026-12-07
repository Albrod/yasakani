// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
//
// Module 2 (`vk-attn-gdn-hc`): 30L Gated DeltaNet (GDN) Linear Attention Vulkan dispatch wrappers.
#include "q4_vk_gdn.hpp"

#include <algorithm>

namespace yskn_q4_vk {

namespace {

struct GdnConvL2AbPush {
  uint32_t T;
  uint32_t write_state;
  uint32_t save_qkvz8;
};

struct GdnStateRecurPush {
  uint32_t T;
  uint32_t t_off;
  uint32_t write_state;
};

struct GdnWyChunkPush {
  uint32_t t0;
  uint32_t c_len;
};

struct GdnNormGatePush {
  float eps;
};

struct GdnConvCommitPush {
  int32_t n_commit;
};

struct GdnSCommitPush {
  uint32_t n_commit;
};

void dispatch_gdn_state_recur_offset(
    yskn_vk::rt::CommandBatch& cb, yskn_vk::rt::PipelineSet& ps,
    const VkBufSlice& q, const VkBufSlice& k, const VkBufSlice& v,
    const VkBufSlice& beta, const VkBufSlice& g,
    const VkBufSlice& S_state, const VkBufSlice& core_out,
    uint32_t t_off, uint32_t T, bool write_state) {
  if (T == 0u) return;
  const auto& pipe = ps.embedded("shaders/gdn/gdn_state_recur", 7, sizeof(GdnStateRecurPush));
  GdnStateRecurPush pc{T, t_off, write_state ? 1u : 0u};
  cb.dispatch(
      pipe,
      {q.view(), k.view(), v.view(), beta.view(), g.view(), S_state.view(), core_out.view()},
      &pc, sizeof(pc),
      32u, 4u, 1u);
  cb.barrier_compute_to_compute();
}

}  // namespace

void q4_vk_gdn_conv_l2_ab(
    yskn_vk::rt::CommandBatch& cb, yskn_vk::rt::PipelineSet& ps,
    const VkBufSlice& qkvz, const VkBufSlice& ab, const VkBufSlice& conv_w,
    const VkBufSlice& conv_state, const VkBufSlice& A_log, const VkBufSlice& dt_bias,
    const VkBufSlice& q_out, const VkBufSlice& k_out, const VkBufSlice& v_out,
    const VkBufSlice& beta_out, const VkBufSlice& g_out,
    int T, bool write_state, const VkBufSlice& qkvz8_save_opt) {
  if (T <= 0) return;
  const bool save_q8 = qkvz8_save_opt.valid();
  const auto& pipe = ps.embedded("shaders/gdn/gdn_conv_l2_ab", 12, sizeof(GdnConvL2AbPush));
  GdnConvL2AbPush pc{
      static_cast<uint32_t>(T),
      write_state ? 1u : 0u,
      save_q8 ? 1u : 0u,
  };
  cb.dispatch(
      pipe,
      {qkvz.view(), ab.view(), conv_w.view(), conv_state.view(),
       A_log.view(), dt_bias.view(),
       q_out.view(), k_out.view(), v_out.view(),
       beta_out.view(), g_out.view(),
       save_q8 ? qkvz8_save_opt.view() : v_out.view()},
      &pc, sizeof(pc),
      65u, 1u, 1u);
  cb.barrier_compute_to_compute();
}

void q4_vk_gdn_state_recur(
    yskn_vk::rt::CommandBatch& cb, yskn_vk::rt::PipelineSet& ps,
    const VkBufSlice& q, const VkBufSlice& k, const VkBufSlice& v,
    const VkBufSlice& beta, const VkBufSlice& g,
    const VkBufSlice& S_state, const VkBufSlice& core_out,
    int T, bool write_state) {
  if (T <= 0) return;
  dispatch_gdn_state_recur_offset(
      cb, ps, q, k, v, beta, g, S_state, core_out,
      0u, static_cast<uint32_t>(T), write_state);
}

void q4_vk_gdn_wy_chunk32(
    yskn_vk::rt::CommandBatch& cb, yskn_vk::rt::PipelineSet& ps,
    const VkBufSlice& q, const VkBufSlice& k, const VkBufSlice& v,
    const VkBufSlice& beta, const VkBufSlice& g,
    const VkBufSlice& S_state, const VkBufSlice& core_out,
    const VkBufSlice& wy_w, const VkBufSlice& wy_u, const VkBufSlice& wy_a,
    int T) {
  if (T <= 0) return;
  const uint32_t total_T = static_cast<uint32_t>(T);
  uint32_t t0 = 0u;

  if (total_T >= 16u) {
    const auto& p_s1 = ps.embedded("shaders/gdn/gdn_wy_stage1", 8, sizeof(GdnWyChunkPush));
    const auto& p_s2 = ps.embedded("shaders/gdn/gdn_wy_stage2", 8, sizeof(GdnWyChunkPush));

    while (t0 + 16u <= total_T) {
      const uint32_t c_len = std::min<uint32_t>(static_cast<uint32_t>(kGdnWyChunk), total_T - t0);
      GdnWyChunkPush pc{t0, c_len};
      cb.dispatch(
          p_s1,
          {q.view(), k.view(), v.view(), beta.view(), g.view(),
           wy_w.view(), wy_u.view(), wy_a.view()},
          &pc, sizeof(pc),
          32u, 1u, 1u);
      cb.barrier_compute_to_compute();

      cb.dispatch(
          p_s2,
          {q.view(), k.view(), g.view(), wy_w.view(), wy_u.view(), wy_a.view(),
           S_state.view(), core_out.view()},
          &pc, sizeof(pc),
          32u, 4u, 1u);
      cb.barrier_compute_to_compute();

      t0 += c_len;
    }
  }

  if (t0 < total_T) {
    dispatch_gdn_state_recur_offset(
        cb, ps, q, k, v, beta, g, S_state, core_out,
        t0, total_T - t0, /*write_state=*/true);
  }
}

void q4_vk_gdn_norm_gate(
    yskn_vk::rt::CommandBatch& cb, yskn_vk::rt::PipelineSet& ps,
    const VkBufSlice& core, const VkBufSlice& qkvz_12288, const VkBufSlice& raw_norm_w,
    const VkBufSlice& out4096, int T, float eps) {
  if (T <= 0) return;
  const auto& pipe = ps.embedded("shaders/gdn/gdn_norm_gate", 4, sizeof(GdnNormGatePush));
  GdnNormGatePush pc{eps};
  cb.dispatch(
      pipe,
      {core.view(), qkvz_12288.view(), raw_norm_w.view(), out4096.view()},
      &pc, sizeof(pc),
      32u, static_cast<uint32_t>(T), 1u);
  cb.barrier_compute_to_compute();
}

void q4_vk_gdn_commit_layer(
    yskn_vk::rt::CommandBatch& cb, yskn_vk::rt::PipelineSet& ps,
    const VkBufSlice& qkvz8, const VkBufSlice& /*q8*/, const VkBufSlice& k8,
    const VkBufSlice& v8, const VkBufSlice& b8, const VkBufSlice& g8,
    const VkBufSlice& conv_state, const VkBufSlice& S_state, int n_commit) {
  if (n_commit <= 0) return;
  const int nc = std::min(8, n_commit);

  const auto& p_conv = ps.embedded("shaders/gdn/gdn_conv_commit", 2, sizeof(GdnConvCommitPush));
  GdnConvCommitPush pc_conv{nc};
  cb.dispatch(p_conv, {qkvz8.view(), conv_state.view()}, &pc_conv, sizeof(pc_conv), 32u, 1u, 1u);

  const auto& p_s = ps.embedded("shaders/gdn/gdn_S_commit", 5, sizeof(GdnSCommitPush));
  GdnSCommitPush pc_s{static_cast<uint32_t>(nc)};
  cb.dispatch(
      p_s,
      {k8.view(), v8.view(), b8.view(), g8.view(), S_state.view()},
      &pc_s, sizeof(pc_s),
      32u, 4u, 1u);
  cb.barrier_compute_to_compute();
}

}  // namespace yskn_q4_vk
