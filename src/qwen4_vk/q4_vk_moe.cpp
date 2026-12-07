// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
#include "q4_vk_moe.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

#include "q4_vk_linear.hpp"

namespace yskn_q4_vk {
namespace {

inline uint32_t ceil_div(uint32_t a, uint32_t b) { return (a + b - 1u) / b; }

struct RouterTopkPush {
  uint32_t T;
  uint32_t E;
  uint32_t K_top;
  uint32_t H;
  uint32_t compute_sh_g;
};

struct GroupPairsPush {
  uint32_t n_pairs;
};

struct SwigluRotPush {
  uint32_t n_pairs;
  uint32_t has_sg_out_g;
  uint32_t has_sg_out_u;
};

struct CombineRotPush {
  uint32_t T;
  uint32_t H;
  uint32_t K_top;
  uint32_t has_sg_out;
};

struct SharedSwigluPush {
  uint32_t T;
  uint32_t I;
  uint32_t contiguous_gu;
};

struct SharedGateAddPush {
  uint32_t T;
  uint32_t H;
};

struct Bf16LinearPush {
  uint32_t N;
  uint32_t K;
  uint32_t T;
  uint32_t add_flag;
};

}  // namespace

void q4_vk_moe_router_topk(
    yskn_vk::rt::CommandBatch& cb, yskn_vk::rt::PipelineSet& ps,
    const Q4VkWeight& router_bf16, const VkBufSlice& x, const VkBufSlice& sh_gate_w,
    const VkBufSlice& rlog_buf, const VkBufSlice& eid_out, const VkBufSlice& ew_out,
    const VkBufSlice& sh_g_out, int T, int E, int K_top, int H) {
  if (T <= 0) return;
  if (router_bf16.dtype != yskn_q4::DT_BF16) {
    throw std::runtime_error("q4_vk_moe_router_topk: expected DT_BF16 router weight");
  }
  if (E <= 0 || E > 256 || K_top <= 0 || K_top > 16 || K_top > E) {
    throw std::runtime_error("q4_vk_moe_router_topk: invalid E/K_top");
  }

  // Stage 1: BF16 router projection [T, E] = x[T, H] @ router^T
  const auto& lin_pipe = ps.embedded("shaders/linear/linear_bf16", 3, sizeof(Bf16LinearPush));
  const Bf16LinearPush lin_push{static_cast<uint32_t>(E), static_cast<uint32_t>(H),
                                static_cast<uint32_t>(T), 0u};
  cb.dispatch(lin_pipe, {router_bf16.data.view(), x.view(), rlog_buf.view()},
              &lin_push, sizeof(lin_push), ceil_div(static_cast<uint32_t>(E), 4u),
              ceil_div(static_cast<uint32_t>(T), 4u), 1u);
  cb.barrier_compute_to_compute();

  // Stage 2: Softmax + Top-K + optional shared-expert scalar gate
  const bool do_sh_g = sh_gate_w.valid() && sh_g_out.valid();
  const yskn_vk::rt::View sh_w_view = do_sh_g ? sh_gate_w.view() : x.view();
  const yskn_vk::rt::View sh_g_view = do_sh_g ? sh_g_out.view() : ew_out.view();

  const auto& topk_pipe = ps.embedded("shaders/moe/moe_router_topk", 6, sizeof(RouterTopkPush));
  const RouterTopkPush topk_push{
      static_cast<uint32_t>(T), static_cast<uint32_t>(E),
      static_cast<uint32_t>(K_top), static_cast<uint32_t>(H), do_sh_g ? 1u : 0u};
  cb.dispatch(topk_pipe, {rlog_buf.view(), x.view(), sh_w_view, eid_out.view(), ew_out.view(), sh_g_view},
              &topk_push, sizeof(topk_push), static_cast<uint32_t>(T), 1u, 1u);
  cb.barrier_compute_to_compute();
}

void q4_vk_moe_lnord_forward(
    yskn_vk::rt::CommandBatch& cb, yskn_vk::rt::PipelineSet& ps,
    const VkBufSlice& x, const VkBufSlice& eid, const VkBufSlice& ew,
    const Q4VkMoeLnordWeights& W, const VkBufSlice& out, int T, int K_top, Q4VkScratch& sc) {
  if (T <= 0) return;
  if (W.H <= 0 || (W.H % 512) != 0 || W.I != 512) {
    throw std::runtime_error("q4_vk_moe_lnord_forward: requires H%512==0 and I==512");
  }
  const uint32_t n_pairs = static_cast<uint32_t>(T * K_top);
  if (n_pairs > 512u) {
    throw std::runtime_error("q4_vk_moe_lnord_forward: T * K_top exceeds 512 (chunk prefill to <= 64 tokens)");
  }

  const int k13 = W.effective_k_w13();
  const int k2 = W.effective_k_w2();

  // Stage 0: Input H512 rotation + INT8 quant ONCE per token (shared across all K_top experts!)
  q4_vk_h512_quant(cb, ps, x, W.sg_in_w13, sc.moe_qx_in, sc.moe_alpha_in, T, W.H);

  // Stage 0b: Group pairs by expert_id when T > 1 (1 WG, 0 atomics, 4x weight reuse in W13 & W2)
  const bool grouped = (T > 1);
  if (grouped) {
    const auto& grp_pipe = ps.embedded("shaders/moe/moe_group_pairs", 5, sizeof(GroupPairsPush));
    const GroupPairsPush grp_push{n_pairs};
    cb.dispatch(grp_pipe,
                {eid.view(), sc.moe_gcount.view(), sc.moe_gexp.view(), sc.moe_goff.view(), sc.moe_gpairs.view()},
                &grp_push, sizeof(grp_push), 1u, 1u, 1u);
    cb.barrier_compute_to_compute();
  }

  const uint32_t gy_moe = grouped ? std::min<uint32_t>(static_cast<uint32_t>(W.E), n_pairs) : n_pairs;

  // Stage 1: W13 [E, 2*I, H] -> moe_gu_rot[n_pairs, 2*I]
  {
    const auto& w13_pipe = q4_vk_lnord_gemm_pipeline(ps, k13);
    const uint32_t N13 = static_cast<uint32_t>(2 * W.I);
    const Q4VkLnordGemmPush push{
        N13, static_cast<uint32_t>(W.H), static_cast<uint32_t>(T), static_cast<uint32_t>(K_top),
        grouped ? 2u : 1u, /*is_w2=*/0u, /*add_flag=*/0u,
        static_cast<uint32_t>(W.w13_lut_stride)};
    cb.dispatch(w13_pipe,
                {W.w13_lno.view(), W.w13_lut8.view(), W.w13_tau.view(),
                 sc.moe_qx_in.view(), sc.moe_alpha_in.view(),
                 eid.view(), ew.view(),
                 sc.moe_gcount.view(), sc.moe_gexp.view(), sc.moe_goff.view(), sc.moe_gpairs.view(),
                 sc.moe_gu_rot.view()},
                &push, sizeof(push), ceil_div(N13 / 16u, 4u), gy_moe, 1u);
    cb.barrier_compute_to_compute();
  }

  // Stage 2: Fused optional inv-H512(gate, up) + SwiGLU + W2 rot_in H512 + INT8 quant
  {
    const bool has_g = W.sg_out_g.valid();
    const bool has_u = W.sg_out_u.valid();
    const yskn_vk::rt::View sg_g_v = has_g ? W.sg_out_g.view() : W.sg_in_w2.view();
    const yskn_vk::rt::View sg_u_v = has_u ? W.sg_out_u.view() : W.sg_in_w2.view();
    const auto& sw_pipe = ps.embedded("shaders/moe/moe_swiglu_rot", 6, sizeof(SwigluRotPush));
    const SwigluRotPush sw_push{n_pairs, has_g ? 1u : 0u, has_u ? 1u : 0u};
    cb.dispatch(sw_pipe,
                {sc.moe_gu_rot.view(), sg_g_v, sg_u_v, W.sg_in_w2.view(),
                 sc.moe_qx_act.view(), sc.moe_alpha_act.view()},
                &sw_push, sizeof(sw_push), ceil_div(n_pairs, 4u), 1u, 1u);
    cb.barrier_compute_to_compute();
  }

  // Stage 3a: W2 [E, H, I] * ew[pair] -> moe_pair_out[n_pairs, H]
  {
    const auto& w2_pipe = q4_vk_lnord_gemm_pipeline(ps, k2);
    const uint32_t N2 = static_cast<uint32_t>(W.H);
    const Q4VkLnordGemmPush push{
        N2, static_cast<uint32_t>(W.I), static_cast<uint32_t>(T), static_cast<uint32_t>(K_top),
        grouped ? 2u : 1u, /*is_w2=*/1u, /*add_flag=*/0u,
        static_cast<uint32_t>(W.w2_lut_stride)};
    cb.dispatch(w2_pipe,
                {W.w2_lno.view(), W.w2_lut8.view(), W.w2_tau.view(),
                 sc.moe_qx_act.view(), sc.moe_alpha_act.view(),
                 eid.view(), ew.view(),
                 sc.moe_gcount.view(), sc.moe_gexp.view(), sc.moe_goff.view(), sc.moe_gpairs.view(),
                 sc.moe_pair_out.view()},
                &push, sizeof(push), ceil_div(N2 / 16u, 4u), gy_moe, 1u);
    cb.barrier_compute_to_compute();
  }

  // Stage 3b: Combine K_top slots + optional shared inv-H512 ONCE per token -> out[T, H]
  {
    const bool has_w2_out = W.sg_out_w2.valid();
    const yskn_vk::rt::View sg_w2_v = has_w2_out ? W.sg_out_w2.view() : W.sg_in_w13.view();
    const auto& comb_pipe = ps.embedded("shaders/moe/moe_combine_rot", 3, sizeof(CombineRotPush));
    const CombineRotPush comb_push{
        static_cast<uint32_t>(T), static_cast<uint32_t>(W.H),
        static_cast<uint32_t>(K_top), has_w2_out ? 1u : 0u};
    const uint32_t G_out = static_cast<uint32_t>(W.H / 512);
    cb.dispatch(comb_pipe, {sc.moe_pair_out.view(), sg_w2_v, out.view()},
                &comb_push, sizeof(comb_push), ceil_div(G_out, 4u), static_cast<uint32_t>(T), 1u);
    cb.barrier_compute_to_compute();
  }
}

void q4_vk_shared_expert_add(
    yskn_vk::rt::CommandBatch& cb, yskn_vk::rt::PipelineSet& ps,
    const Q4VkWeight& sh_gu, const Q4VkWeight& sh_down, bool sh_gu_contiguous,
    const VkBufSlice& x, const VkBufSlice& sh_g, const VkBufSlice& moe_out_inout,
    int T, Q4VkScratch& sc) {
  if (T <= 0) return;
  const int I = sh_down.cols;
  const int H = sh_down.rows;

  // 1. sh_gu: [T, 2*I] = x[T, H] @ sh_gu^T (handles Q8_32, BF16, or LNORD with inv-H512!)
  q4_vk_linear(cb, ps, sh_gu, x, sc.sh_gu, T, sc, /*add=*/false);

  // 2. SwiGLU: sc.sh_act[T, I]
  {
    const auto& sw_pipe = ps.embedded("shaders/moe/shared_swiglu", 2, sizeof(SharedSwigluPush));
    const SharedSwigluPush sw_push{
        static_cast<uint32_t>(T), static_cast<uint32_t>(I), sh_gu_contiguous ? 1u : 0u};
    cb.dispatch(sw_pipe, {sc.sh_gu.view(), sc.sh_act.view()},
                &sw_push, sizeof(sw_push), ceil_div(static_cast<uint32_t>(I), 256u),
                static_cast<uint32_t>(T), 1u);
    cb.barrier_compute_to_compute();
  }

  // 3. sh_down: sc.sh_out[T, H] = sc.sh_act[T, I] @ sh_down^T
  q4_vk_linear(cb, ps, sh_down, sc.sh_act, sc.sh_out, T, sc, /*add=*/false);

  // 4. Gated residual add: moe_out_inout += sh_g * sc.sh_out
  {
    const auto& add_pipe = ps.embedded("shaders/moe/shared_gate_add", 3, sizeof(SharedGateAddPush));
    const SharedGateAddPush add_push{static_cast<uint32_t>(T), static_cast<uint32_t>(H)};
    cb.dispatch(add_pipe, {sh_g.view(), sc.sh_out.view(), moe_out_inout.view()},
                &add_push, sizeof(add_push), ceil_div(static_cast<uint32_t>(H), 256u),
                static_cast<uint32_t>(T), 1u);
    cb.barrier_compute_to_compute();
  }
}

}  // namespace yskn_q4_vk
