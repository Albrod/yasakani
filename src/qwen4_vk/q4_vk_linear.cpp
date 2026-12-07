// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
#include "q4_vk_linear.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace yskn_q4_vk {
namespace {

inline uint32_t ceil_div(uint32_t a, uint32_t b) { return (a + b - 1u) / b; }

struct EmbedPush {
  uint32_t T;
  uint32_t H_dim;
  uint32_t V;
  uint32_t dtype_or_k;
};

struct VisionInjectPush {
  uint32_t n_vis_toks;
  uint32_t H_dim;
};

struct QuantQ8Push {
  uint32_t T;
  uint32_t K;
};

struct LinearPush {
  uint32_t N;
  uint32_t K;
  uint32_t T;
  uint32_t add_flag;
};

struct H512Push {
  uint32_t T;
  uint32_t dim;
};

struct SuppressPush {
  uint32_t T;
  uint32_t V;
};

struct Argmax1Push {
  uint32_t T;
  uint32_t V;
  uint32_t n_blocks;
  uint32_t suppress_active;
};

struct Argmax2Push {
  uint32_t T;
  uint32_t n_blocks;
};

struct QsaConcatPush {
  uint32_t T;
};

}  // namespace

const yskn_vk::rt::Pipeline& q4_vk_lnord_gemm_pipeline(yskn_vk::rt::PipelineSet& ps, int K) {
  if (K == 8) return ps.embedded("shaders/moe/lnord_gemm_k8", 12, sizeof(Q4VkLnordGemmPush));
  if (K == 6) return ps.embedded("shaders/moe/lnord_gemm_k6", 12, sizeof(Q4VkLnordGemmPush));
  if (K == 4) return ps.embedded("shaders/moe/lnord_gemm_k4", 12, sizeof(Q4VkLnordGemmPush));
  throw std::runtime_error("Unsupported LNORD K=" + std::to_string(K));
}

void q4_vk_embed_broadcast(
    yskn_vk::rt::CommandBatch& cb, yskn_vk::rt::PipelineSet& ps,
    const Q4VkWeight& emb, const VkBufSlice& ids, const VkBufSlice& H_out, int T) {
  if (T <= 0) return;
  if (!emb.valid()) throw std::runtime_error("q4_vk_embed_broadcast: invalid embedding weight");

  if (emb.dtype == yskn_q4::DT_BF16 || emb.dtype == yskn_q4::DT_Q8_32) {
    const auto& pipe = ps.embedded("shaders/linear/embed_broadcast", 4, sizeof(EmbedPush));
    const yskn_vk::rt::View sc_view = (emb.dtype == yskn_q4::DT_Q8_32) ? emb.scale.view() : emb.data.view();
    const EmbedPush push{static_cast<uint32_t>(T), static_cast<uint32_t>(emb.cols),
                         static_cast<uint32_t>(emb.rows), static_cast<uint32_t>(emb.dtype)};
    cb.dispatch(pipe, {emb.data.view(), sc_view, ids.view(), H_out.view()},
                &push, sizeof(push), ceil_div(static_cast<uint32_t>(emb.cols), 256u),
                static_cast<uint32_t>(T), 1u);
    cb.barrier_compute_to_compute();
  } else if (emb.dtype == yskn_q4::DT_LNORD_ROW) {
    if (emb.cols % 512 != 0) throw std::runtime_error("DT_LNORD_ROW embed cols must be multiple of 512");
    const auto& pipe = ps.embedded("shaders/linear/embed_lnord_row", 6, sizeof(EmbedPush));
    const EmbedPush push{static_cast<uint32_t>(T), static_cast<uint32_t>(emb.cols),
                         static_cast<uint32_t>(emb.rows), static_cast<uint32_t>(emb.lnord_k)};
    cb.dispatch(pipe,
                {emb.data.view(), emb.scale.view(), emb.lut_f16.view(), emb.sg_in.view(), ids.view(), H_out.view()},
                &push, sizeof(push), static_cast<uint32_t>(emb.cols / 512),
                static_cast<uint32_t>(T), 1u);
    cb.barrier_compute_to_compute();
  } else {
    throw std::runtime_error("q4_vk_embed_broadcast: unsupported dtype " + std::to_string(emb.dtype));
  }
}

void q4_vk_embed_inject_vision(
    yskn_vk::rt::CommandBatch& cb, yskn_vk::rt::PipelineSet& ps,
    const VkBufSlice& H_inout, const VkBufSlice& vis_bf16,
    const VkBufSlice& vis_pos_idx, int n_vis_toks, int H_dim) {
  if (n_vis_toks <= 0) return;
  const auto& pipe = ps.embedded("shaders/linear/embed_inject_vision", 3, sizeof(VisionInjectPush));
  const VisionInjectPush push{static_cast<uint32_t>(n_vis_toks), static_cast<uint32_t>(H_dim)};
  cb.dispatch(pipe, {H_inout.view(), vis_bf16.view(), vis_pos_idx.view()},
              &push, sizeof(push), ceil_div(static_cast<uint32_t>(H_dim), 256u),
              static_cast<uint32_t>(n_vis_toks), 1u);
  cb.barrier_compute_to_compute();
}

void q4_vk_quant_q8(
    yskn_vk::rt::CommandBatch& cb, yskn_vk::rt::PipelineSet& ps,
    const VkBufSlice& x_f32, const VkBufSlice& qx_out, const VkBufSlice& xsc_out,
    int T, int K) {
  if (T <= 0) return;
  if (K <= 0 || (K % 32) != 0) throw std::runtime_error("q4_vk_quant_q8: K must be a positive multiple of 32");
  const auto& pipe = ps.embedded("shaders/linear/quant_q8", 3, sizeof(QuantQ8Push));
  const QuantQ8Push push{static_cast<uint32_t>(T), static_cast<uint32_t>(K)};
  cb.dispatch(pipe, {x_f32.view(), qx_out.view(), xsc_out.view()},
              &push, sizeof(push), static_cast<uint32_t>(K / 32), static_cast<uint32_t>(T), 1u);
  cb.barrier_compute_to_compute();
}

void q4_vk_linear_q8_prepped(
    yskn_vk::rt::CommandBatch& cb, yskn_vk::rt::PipelineSet& ps,
    const Q4VkWeight& w, const VkBufSlice& qx, const VkBufSlice& xsc,
    const VkBufSlice& y, int T, bool add) {
  if (T <= 0) return;
  if (w.dtype != yskn_q4::DT_Q8_32) {
    throw std::runtime_error("q4_vk_linear_q8_prepped: expected DT_Q8_32 weight");
  }
  const auto& pipe = ps.embedded("shaders/linear/linear_q8", 5, sizeof(LinearPush));
  const LinearPush push{static_cast<uint32_t>(w.rows), static_cast<uint32_t>(w.cols),
                        static_cast<uint32_t>(T), add ? 1u : 0u};
  cb.dispatch(pipe, {w.data.view(), w.scale.view(), qx.view(), xsc.view(), y.view()},
              &push, sizeof(push), ceil_div(static_cast<uint32_t>(w.rows), 4u),
              ceil_div(static_cast<uint32_t>(T), 4u), 1u);
  cb.barrier_compute_to_compute();
}

void q4_vk_h512_quant(
    yskn_vk::rt::CommandBatch& cb, yskn_vk::rt::PipelineSet& ps,
    const VkBufSlice& x, const VkBufSlice& sg_in,
    const VkBufSlice& qx_out, const VkBufSlice& alpha_out, int T, int K) {
  if (T <= 0) return;
  if (K <= 0 || (K % 512) != 0) throw std::runtime_error("q4_vk_h512_quant: K must be a positive multiple of 512");
  const auto& pipe = ps.embedded("shaders/linear/h512_quant", 4, sizeof(H512Push));
  const H512Push push{static_cast<uint32_t>(T), static_cast<uint32_t>(K)};
  const uint32_t G = static_cast<uint32_t>(K / 512);
  cb.dispatch(pipe, {x.view(), sg_in.view(), qx_out.view(), alpha_out.view()},
              &push, sizeof(push), ceil_div(G, 4u), static_cast<uint32_t>(T), 1u);
  cb.barrier_compute_to_compute();
}

void q4_vk_h512_rot_out_inplace(
    yskn_vk::rt::CommandBatch& cb, yskn_vk::rt::PipelineSet& ps,
    const VkBufSlice& y, const VkBufSlice& sg_out, int T, int N) {
  if (T <= 0) return;
  if (N <= 0 || (N % 512) != 0) {
    throw std::runtime_error("q4_vk_h512_rot_out_inplace: N must be a positive multiple of 512");
  }
  const auto& pipe = ps.embedded("shaders/linear/h512_rot_out", 2, sizeof(H512Push));
  const H512Push push{static_cast<uint32_t>(T), static_cast<uint32_t>(N)};
  const uint32_t G = static_cast<uint32_t>(N / 512);
  cb.dispatch(pipe, {y.view(), sg_out.view()},
              &push, sizeof(push), ceil_div(G, 4u), static_cast<uint32_t>(T), 1u);
  cb.barrier_compute_to_compute();
}

void q4_vk_linear(
    yskn_vk::rt::CommandBatch& cb, yskn_vk::rt::PipelineSet& ps,
    const Q4VkWeight& w, const VkBufSlice& x, const VkBufSlice& y,
    int T, Q4VkScratch& sc, bool add) {
  if (T <= 0) return;
  if (!w.valid()) throw std::runtime_error("q4_vk_linear: invalid weight");

  if (w.dtype == yskn_q4::DT_BF16) {
    const auto& pipe = ps.embedded("shaders/linear/linear_bf16", 3, sizeof(LinearPush));
    const LinearPush push{static_cast<uint32_t>(w.rows), static_cast<uint32_t>(w.cols),
                          static_cast<uint32_t>(T), add ? 1u : 0u};
    cb.dispatch(pipe, {w.data.view(), x.view(), y.view()},
                &push, sizeof(push), ceil_div(static_cast<uint32_t>(w.rows), 4u),
                ceil_div(static_cast<uint32_t>(T), 4u), 1u);
    cb.barrier_compute_to_compute();
  } else if (w.dtype == yskn_q4::DT_Q8_32) {
    q4_vk_quant_q8(cb, ps, x, sc.q8_qx, sc.q8_xsc, T, w.cols);
    q4_vk_linear_q8_prepped(cb, ps, w, sc.q8_qx, sc.q8_xsc, y, T, add);
  } else if (yskn_q4::is_lnord_dtype(w.dtype)) {
    if (w.rows % 16 != 0 || w.cols % 512 != 0) {
      throw std::runtime_error("q4_vk_linear: LNORD weight shape must satisfy N%16==0 && K%512==0");
    }
    q4_vk_h512_quant(cb, ps, x, w.sg_in, sc.lnord_qx, sc.lnord_al, T, w.cols);

    const bool has_rot_out = w.sg_out.valid();
    if (has_rot_out && add) {
      // Output rotation requires non-accumulated y_rot first; use a clean temp if needed or require add=false
      // when rot_out is enabled. For Qwen4 all LNORD projections with rot_out have add=false.
      throw std::runtime_error("q4_vk_linear: LNORD with sg_out and add=true is unsupported");
    }

    const auto& pipe = q4_vk_lnord_gemm_pipeline(ps, w.lnord_k);
    const Q4VkLnordGemmPush push{
        static_cast<uint32_t>(w.rows), static_cast<uint32_t>(w.cols),
        static_cast<uint32_t>(T), 1u,
        /*mode=*/0u, /*is_w2=*/0u, add ? 1u : 0u, /*lut_stride=*/0u};
    const yskn_vk::rt::View dummy = sc.lnord_al.view();
    const uint32_t ntiles = static_cast<uint32_t>(w.rows / 16);
    cb.dispatch(pipe,
                {w.data.view(), w.lut8.view(), w.scale.view(),
                 sc.lnord_qx.view(), sc.lnord_al.view(),
                 dummy, dummy, dummy, dummy, dummy, dummy,
                 y.view()},
                &push, sizeof(push), ceil_div(ntiles, 4u), ceil_div(static_cast<uint32_t>(T), 4u), 1u);
    cb.barrier_compute_to_compute();

    if (has_rot_out) {
      q4_vk_h512_rot_out_inplace(cb, ps, y, w.sg_out, T, w.rows);
    }
  } else {
    throw std::runtime_error("q4_vk_linear: unsupported weight dtype " + std::to_string(w.dtype));
  }
}

void q4_vk_lm_head_logits(
    yskn_vk::rt::CommandBatch& cb, yskn_vk::rt::PipelineSet& ps,
    const Q4VkWeight& lm_head, const VkBufSlice& x,
    const VkBufSlice& logits_out, int T, Q4VkScratch& sc) {
  q4_vk_linear(cb, ps, lm_head, x, logits_out, T, sc, /*add=*/false);
}

void q4_vk_apply_suppress_mask(
    yskn_vk::rt::CommandBatch& cb, yskn_vk::rt::PipelineSet& ps,
    const VkBufSlice& logits_inout, const VkBufSlice& suppress_bits, int T, int V) {
  if (T <= 0 || V <= 0) return;
  const auto& pipe = ps.embedded("shaders/linear/suppress_mask", 2, sizeof(SuppressPush));
  const SuppressPush push{static_cast<uint32_t>(T), static_cast<uint32_t>(V)};
  cb.dispatch(pipe, {logits_inout.view(), suppress_bits.view()},
              &push, sizeof(push), ceil_div(static_cast<uint32_t>(V), 256u),
              static_cast<uint32_t>(T), 1u);
  cb.barrier_compute_to_compute();
}

void q4_vk_argmax_batch(
    yskn_vk::rt::CommandBatch& cb, yskn_vk::rt::PipelineSet& ps,
    const VkBufSlice& logits, const VkBufSlice& suppress_bits_opt, bool suppress_active,
    const VkBufSlice& tmp_val, const VkBufSlice& tmp_idx, const VkBufSlice& out_toks,
    int T, int V) {
  if (T <= 0 || V <= 0) return;
  const uint32_t n_blocks = std::min<uint32_t>(256u, ceil_div(static_cast<uint32_t>(V), 256u));
  const bool use_sup = suppress_active && suppress_bits_opt.valid();
  const yskn_vk::rt::View sup_view = use_sup ? suppress_bits_opt.view() : tmp_idx.view();

  const auto& p1 = ps.embedded("shaders/linear/argmax_stage1", 4, sizeof(Argmax1Push));
  const Argmax1Push push1{static_cast<uint32_t>(T), static_cast<uint32_t>(V), n_blocks, use_sup ? 1u : 0u};
  cb.dispatch(p1, {logits.view(), sup_view, tmp_val.view(), tmp_idx.view()},
              &push1, sizeof(push1), n_blocks, static_cast<uint32_t>(T), 1u);
  cb.barrier_compute_to_compute();

  const auto& p2 = ps.embedded("shaders/linear/argmax_stage2", 3, sizeof(Argmax2Push));
  const Argmax2Push push2{static_cast<uint32_t>(T), n_blocks};
  cb.dispatch(p2, {tmp_val.view(), tmp_idx.view(), out_toks.view()},
              &push2, sizeof(push2), 1u, static_cast<uint32_t>(T), 1u);
  cb.barrier_compute_to_compute();
}

void q4_vk_qsa_concat_qkv_idx(
    yskn_vk::rt::CommandBatch& cb, yskn_vk::rt::PipelineSet& ps,
    const VkBufSlice& qkv_9216, const VkBufSlice& idx_640,
    const VkBufSlice& out_9856, int T) {
  if (T <= 0) return;
  const auto& pipe = ps.embedded("shaders/linear/qsa_concat", 3, sizeof(QsaConcatPush));
  const QsaConcatPush push{static_cast<uint32_t>(T)};
  cb.dispatch(pipe, {qkv_9216.view(), idx_640.view(), out_9856.view()},
              &push, sizeof(push), ceil_div(static_cast<uint32_t>(kQsaUnifiedDim), 256u),
              static_cast<uint32_t>(T), 1u);
  cb.barrier_compute_to_compute();
}

}  // namespace yskn_q4_vk
