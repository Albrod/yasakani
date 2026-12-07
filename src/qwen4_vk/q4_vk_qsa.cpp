// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
//
// Module 2 (`vk-attn-gdn-hc`): 10L QSA Sparse Attention + RotG4-256 + FP8 Indexer Vulkan dispatch wrappers.
#include "q4_vk_qsa.hpp"

#include <stdexcept>

namespace yskn_q4_vk {

namespace {

struct QsaPrepPush {
  int32_t pos0;
  int32_t T;
  int32_t max_ctx;
  float rope_theta;
  float eps;
  int32_t rope_delta;
  uint32_t has_snap8;
  uint32_t has_mrope;
};

struct QsaIdxPush {
  int32_t pos0;
  uint32_t G_cap;
};

struct QsaAttnSplitPush {
  int32_t pos0;
  int32_t max_ctx;
  uint32_t n_splits;
  uint32_t sparse_now;
};

struct QsaAttnCombinePush {
  uint32_t n_splits;
  uint32_t rotg4_on;
};

struct QsaVerifySnapPush {
  int32_t pos0;
};

struct QsaVerifyRestoreRingPush {
  int32_t pos0;
  int32_t n_commit;
};

struct QsaVerifyRestoreIdxPush {
  int32_t slot;
};

}  // namespace

void q4_vk_qsa_prep(
    yskn_vk::rt::CommandBatch& cb, yskn_vk::rt::PipelineSet& ps,
    const VkBufSlice& qkv_idx,
    const VkBufSlice& q_norm_1p, const VkBufSlice& k_norm_1p,
    const VkBufSlice& iq_norm_1p, const VkBufSlice& ik_norm_1p,
    int pos0, int T, int max_ctx, float rope_theta, float eps,
    const VkBufSlice& q_out, const VkBufSlice& gate_out, const VkBufSlice& iq_out,
    const VkBufSlice& k_bf16, const VkBufSlice& v_bf16, const Q4VkRotG4Layer& rotg4,
    const VkBufSlice& idx_kp_fp8, const VkBufSlice& idx_kp_sc,
    const VkBufSlice& idx_tail_k, const VkBufSlice& idx_tail_pos0, const VkBufSlice& idx_tail_len,
    const VkBufSlice& idx_tail_k_snap8_opt, const VkBufSlice& idx_tail_meta_snap8_opt,
    const VkBufSlice& mrope_pos3_opt, int rope_delta) {
  if (T <= 0) return;

  const bool has_snap8 = idx_tail_k_snap8_opt.valid() && idx_tail_meta_snap8_opt.valid();
  const bool has_mrope = mrope_pos3_opt.valid();

  QsaPrepPush pc{
      pos0, T, max_ctx, rope_theta, eps, rope_delta,
      has_snap8 ? 1u : 0u,
      has_mrope ? 1u : 0u,
  };

  const yskn_vk::rt::View v_mrope = has_mrope ? mrope_pos3_opt.view() : qkv_idx.view();
  const yskn_vk::rt::View v_snapk = has_snap8 ? idx_tail_k_snap8_opt.view() : idx_tail_k.view();
  const yskn_vk::rt::View v_snapm = has_snap8 ? idx_tail_meta_snap8_opt.view() : idx_tail_len.view();

  if (rotg4.enabled) {
    const auto& pipe = ps.embedded("shaders/qsa/qsa_prep_rotg4", 25, sizeof(QsaPrepPush));
    cb.dispatch(
        pipe,
        {qkv_idx.view(), q_norm_1p.view(), k_norm_1p.view(), iq_norm_1p.view(), ik_norm_1p.view(),
         v_mrope, q_out.view(), gate_out.view(), iq_out.view(),
         rotg4.kp.view(), rotg4.vp.view(), rotg4.ks.view(), rotg4.vs.view(),
         rotg4.ksink.view(), rotg4.vsink.view(), rotg4.kring.view(), rotg4.vring.view(), rotg4.rtag.view(),
         idx_kp_fp8.view(), idx_kp_sc.view(), idx_tail_k.view(), idx_tail_pos0.view(), idx_tail_len.view(),
         v_snapk, v_snapm},
        &pc, sizeof(pc),
        25u, static_cast<uint32_t>(T), 1u);
  } else {
    const auto& pipe = ps.embedded("shaders/qsa/qsa_prep_bf16", 18, sizeof(QsaPrepPush));
    cb.dispatch(
        pipe,
        {qkv_idx.view(), q_norm_1p.view(), k_norm_1p.view(), iq_norm_1p.view(), ik_norm_1p.view(),
         v_mrope, q_out.view(), gate_out.view(), iq_out.view(),
         k_bf16.view(), v_bf16.view(),
         idx_kp_fp8.view(), idx_kp_sc.view(), idx_tail_k.view(), idx_tail_pos0.view(), idx_tail_len.view(),
         v_snapk, v_snapm},
        &pc, sizeof(pc),
        25u, static_cast<uint32_t>(T), 1u);
  }
  cb.barrier_compute_to_compute();
}

void q4_vk_qsa_index_select(
    yskn_vk::rt::CommandBatch& cb, yskn_vk::rt::PipelineSet& ps,
    const VkBufSlice& iq, const VkBufSlice& idx_kp_fp8, const VkBufSlice& idx_kp_sc,
    int pos0, int T, int max_groups_cap,
    const VkBufSlice& sel_idx, const VkBufSlice& idx_scores) {
  if (T <= 0 || max_groups_cap <= 0) return;

  const uint32_t g_cap = static_cast<uint32_t>(max_groups_cap);
  QsaIdxPush pc{pos0, g_cap};

  const auto& p_score = ps.embedded("shaders/qsa/qsa_idx_score", 4, sizeof(QsaIdxPush));
  const uint32_t gx = (g_cap + 7u) / 8u;
  cb.dispatch(
      p_score,
      {iq.view(), idx_kp_fp8.view(), idx_kp_sc.view(), idx_scores.view()},
      &pc, sizeof(pc),
      gx, static_cast<uint32_t>(T), 1u);
  cb.barrier_compute_to_compute();

  const auto& p_topk = ps.embedded("shaders/qsa/qsa_idx_topk512", 2, sizeof(QsaIdxPush));
  cb.dispatch(
      p_topk,
      {idx_scores.view(), sel_idx.view()},
      &pc, sizeof(pc),
      static_cast<uint32_t>(T), 1u, 1u);
  cb.barrier_compute_to_compute();
}

void q4_vk_qsa_attn(
    yskn_vk::rt::CommandBatch& cb, yskn_vk::rt::PipelineSet& ps,
    const VkBufSlice& q, const VkBufSlice& gate,
    const VkBufSlice& k_bf16, const VkBufSlice& v_bf16, const Q4VkRotG4Layer& rotg4,
    const VkBufSlice& sel_idx_opt, bool sparse_now, int pos0, int T, int max_ctx,
    const VkBufSlice& part_m, const VkBufSlice& part_l, const VkBufSlice& part_o,
    const VkBufSlice& out4096) {
  if (T <= 0) return;

  const bool use_sparse = sparse_now && sel_idx_opt.valid();
  const uint32_t n_splits = static_cast<uint32_t>((T <= 8) ? kQsaSplitsDecode : kQsaSplitsPrefill);
  const yskn_vk::rt::View v_sel = use_sparse ? sel_idx_opt.view() : q.view();

  QsaAttnSplitPush pc_sp{pos0, max_ctx, n_splits, use_sparse ? 1u : 0u};

  if (rotg4.enabled) {
    const auto& p_sp = ps.embedded("shaders/qsa/qsa_attn_split_rotg4", 14, sizeof(QsaAttnSplitPush));
    cb.dispatch(
        p_sp,
        {q.view(), rotg4.kp.view(), rotg4.vp.view(), rotg4.ks.view(), rotg4.vs.view(),
         rotg4.ksink.view(), rotg4.vsink.view(), rotg4.kring.view(), rotg4.vring.view(), rotg4.rtag.view(),
         v_sel, part_m.view(), part_l.view(), part_o.view()},
        &pc_sp, sizeof(pc_sp),
        2u, n_splits, static_cast<uint32_t>(T));
  } else {
    const auto& p_sp = ps.embedded("shaders/qsa/qsa_attn_split_bf16", 7, sizeof(QsaAttnSplitPush));
    cb.dispatch(
        p_sp,
        {q.view(), k_bf16.view(), v_bf16.view(), v_sel, part_m.view(), part_l.view(), part_o.view()},
        &pc_sp, sizeof(pc_sp),
        2u, n_splits, static_cast<uint32_t>(T));
  }
  cb.barrier_compute_to_compute();

  const auto& p_cb = ps.embedded("shaders/qsa/qsa_attn_combine", 5, sizeof(QsaAttnCombinePush));
  QsaAttnCombinePush pc_cb{n_splits, rotg4.enabled ? 1u : 0u};
  cb.dispatch(
      p_cb,
      {part_m.view(), part_l.view(), part_o.view(), gate.view(), out4096.view()},
      &pc_cb, sizeof(pc_cb),
      16u, static_cast<uint32_t>(T), 1u);
  cb.barrier_compute_to_compute();
}

void q4_vk_qsa_verify_snap(
    yskn_vk::rt::CommandBatch& cb, yskn_vk::rt::PipelineSet& ps,
    const Q4VkRotG4Layer& rotg4, const Q4VkQsaVerifyBufs& snap, int pos0) {
  if (!rotg4.enabled) return;
  const auto& pipe = ps.embedded("shaders/qsa/qsa_verify_snap", 6, sizeof(QsaVerifySnapPush));
  QsaVerifySnapPush pc{pos0};
  cb.dispatch(
      pipe,
      {rotg4.rtag.view(), rotg4.kring.view(), rotg4.vring.view(),
       snap.snap_rtag8.view(), snap.snap_rk8.view(), snap.snap_rv8.view()},
      &pc, sizeof(pc),
      8u, 2u, 1u);
  cb.barrier_compute_to_compute();
}

void q4_vk_qsa_verify_restore(
    yskn_vk::rt::CommandBatch& cb, yskn_vk::rt::PipelineSet& ps,
    const Q4VkRotG4Layer& rotg4,
    const VkBufSlice& idx_tail_k, const VkBufSlice& idx_tail_pos0, const VkBufSlice& idx_tail_len,
    const Q4VkQsaVerifyBufs& snap, int pos0, int n_commit) {
  bool dispatched = false;
  if (rotg4.enabled && n_commit < 8) {
    const auto& p_ring =
        ps.embedded("shaders/qsa/qsa_verify_restore_ring", 6, sizeof(QsaVerifyRestoreRingPush));
    QsaVerifyRestoreRingPush pc_ring{pos0, n_commit};
    cb.dispatch(
        p_ring,
        {snap.snap_rtag8.view(), snap.snap_rk8.view(), snap.snap_rv8.view(),
         rotg4.rtag.view(), rotg4.kring.view(), rotg4.vring.view()},
        &pc_ring, sizeof(pc_ring),
        8u, 2u, 1u);
    dispatched = true;
  }
  if (n_commit >= 1 && snap.snap_idx_k8.valid() && snap.snap_idx_m8.valid()) {
    const auto& p_idx =
        ps.embedded("shaders/qsa/qsa_verify_restore_idx", 5, sizeof(QsaVerifyRestoreIdxPush));
    QsaVerifyRestoreIdxPush pc_idx{n_commit - 1};
    cb.dispatch(
        p_idx,
        {snap.snap_idx_k8.view(), snap.snap_idx_m8.view(),
         idx_tail_k.view(), idx_tail_pos0.view(), idx_tail_len.view()},
        &pc_idx, sizeof(pc_idx),
        1u, 1u, 1u);
    dispatched = true;
  }
  if (dispatched) {
    cb.barrier_compute_to_compute();
  }
}

}  // namespace yskn_q4_vk
