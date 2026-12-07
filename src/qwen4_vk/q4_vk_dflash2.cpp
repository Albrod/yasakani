// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
//
// Native Vulkan DFlash2 Q8/BF16 Block Drafter (`YQD2` container).
// Self-contained GLSL 460 compute pipelines under `shaders/dflash2/*`, respecting Honeykrisp
// <= 32 KiB SMEM and <= 128 B push constant limits, zero CUDA/HIP dependencies.
#include "q4_vk_dflash2.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace yskn_q4_vk {
namespace {

constexpr int kDflDSplit = 33;  // 32 context splits + 1 block self split
constexpr int kDflDPart = 132;  // [mx, l, pad, pad, o[128]]
constexpr int kDflMaxLmHeadGroups = 1020;

constexpr const char* kShCaptureTap = "shaders/dflash2/dfl_capture_tap";
constexpr const char* kShQuantX = "shaders/dflash2/dfl_quant_x";
constexpr const char* kShLinearQ8 = "shaders/dflash2/dfl_linear_q8";
constexpr const char* kShLinearBf16 = "shaders/dflash2/dfl_linear_bf16";
constexpr const char* kShGateUpQ8 = "shaders/dflash2/dfl_gate_up_swiglu_q8";
constexpr const char* kShGateUpBf16 = "shaders/dflash2/dfl_gate_up_swiglu_bf16";
constexpr const char* kShEmbedLn0 = "shaders/dflash2/dfl_embed_ln0";
constexpr const char* kShRmsNormPrep = "shaders/dflash2/dfl_rmsnorm_prep";
constexpr const char* kShGconvIn = "shaders/dflash2/dfl_gconv_in";
constexpr const char* kShGconvResNorm = "shaders/dflash2/dfl_gconv_res_norm";
constexpr const char* kShQkvNormRope = "shaders/dflash2/dfl_qkv_norm_rope";
constexpr const char* kShAttnPart = "shaders/dflash2/dfl_attn_part";
constexpr const char* kShAttnComb = "shaders/dflash2/dfl_attn_comb";
constexpr const char* kShLmHeadQ8Bf16 = "shaders/dflash2/dfl_lmhead_top16_q8_bf16";
constexpr const char* kShH512Quant = "shaders/dflash2/dfl_h512_quant";
constexpr const char* kShLmHeadLnord = "shaders/dflash2/dfl_lmhead_top16_lnord";
constexpr const char* kShTop16Merge = "shaders/dflash2/dfl_top16_merge";
constexpr const char* kShSelWalk = "shaders/dflash2/dfl_sel_walk";

struct CapturePush { uint32_t slot, row_offset, T, is_4stream; };
struct QuantPush { uint32_t M, K, flags, _pad; };
struct LinearPush { uint32_t M, N, K, _pad; };
struct GateUpPush { uint32_t I_dim, K, _p0, _p1; };
struct EmbedLn0Push { int32_t prev_tok, mask_id; uint32_t embed_dtype, lnord_k, prep_flags; float eps; };
struct RmsNormPush { uint32_t mc, prep_flags; float eps; uint32_t _pad; };
struct GconvInPush { uint32_t prep_flags, _pad; };
struct GconvResPush { uint32_t is_final, prep_flags; float eps; uint32_t _pad; };
struct QkvNormRopePush { uint32_t mode, mc; int32_t pos0; float eps; uint32_t _p0, _p1; };
struct AttnPartPush { int32_t pos; uint32_t is_causal, _p0, _p1; };
struct AttnCombPush { int32_t pos; uint32_t prep_flags, _pad; };
struct LmHeadQ8Bf16Push { uint32_t V, n_groups, is_bf16, suppress_active, suppress_words; float mul; uint32_t _pad; };
struct H512QuantPush { uint32_t M, _pad; };
struct LmHeadLnordPush { uint32_t V, n_groups, suppress_active, suppress_words; float mul; uint32_t _pad; };
struct MergePush { uint32_t n_groups, _pad; };
struct SelWalkPush { int32_t prev_tok, V; uint32_t pred_is_q8, succ_is_q8; };

struct Yqd2Entry {
  int dtype = yskn_q4::DT_BF16;
  std::vector<int> shape;
  uint64_t offset = 0;
  uint64_t bytes = 0;
  uint64_t scale_offset = 0;
  uint64_t scale_bytes = 0;
};

Q4VkDFlash2Meta parse_yqd2_header(const yskn_q4::MmapFile& mf, const std::string& path,
                                  nlohmann::json& root_out) {
  if (mf.size < 32 || std::memcmp(mf.base, "YQD2", 4) != 0) {
    throw std::runtime_error("Q4VkDFlash2: invalid YQD2 magic in " + path);
  }
  uint32_t ver = 0;
  uint64_t jlen = 0, data_off = 0, data_sz = 0;
  std::memcpy(&ver, mf.base + 4, 4);
  std::memcpy(&jlen, mf.base + 8, 8);
  std::memcpy(&data_off, mf.base + 16, 8);
  std::memcpy(&data_sz, mf.base + 24, 8);
  (void)data_off;
  (void)data_sz;
  if (ver != 1 || 32ull + jlen > mf.size) {
    throw std::runtime_error("Q4VkDFlash2: unsupported or truncated YQD2 header in " + path);
  }

  root_out = nlohmann::json::parse(mf.base + 32, mf.base + 32 + jlen);
  const auto& m = root_out.at("model");
  Q4VkDFlash2Meta cfg{};
  cfg.layers = m.at("layers").get<int>();
  cfg.hidden = m.at("hidden").get<int>();
  cfg.intermediate = m.at("intermediate").get<int>();
  cfg.heads = m.at("heads").get<int>();
  cfg.kv_heads = m.at("kv_heads").get<int>();
  cfg.head_dim = m.at("head_dim").get<int>();
  cfg.vocab = m.at("vocab").get<int>();
  cfg.sliding_window = m.at("sliding_window").get<int>();
  cfg.block_size = m.at("block_size").get<int>();
  cfg.mask_token_id = m.at("mask_token_id").get<int>();
  cfg.conv_taps = m.at("conv_taps").get<int>();
  cfg.conv_group_size = m.at("conv_group_size").get<int>();
  cfg.selector_rank = m.at("selector_rank").get<int>();
  cfg.selector_top_k = m.at("selector_top_k").get<int>();
  cfg.is_causal = m.value("is_causal", true);
  cfg.eps = m.at("eps").get<float>();
  cfg.rope_theta = m.at("rope_theta").get<float>();
  cfg.output_multiplier = m.value("output_multiplier", 1.0f);
  cfg.mode = m.value("mode", std::string("bf16"));
  const auto& tl = m.at("target_layer_ids");
  if (tl.size() != static_cast<size_t>(kDFlashLayers)) {
    throw std::runtime_error("Q4VkDFlash2: expected 5 target_layer_ids");
  }
  for (int i = 0; i < kDFlashLayers; ++i) {
    cfg.target_layer_ids[static_cast<size_t>(i)] = tl[static_cast<size_t>(i)].get<int>();
  }
  return cfg;
}

}  // namespace

Q4VkDFlash2Meta q4_vk_dflash2_read_meta(const std::string& yskn_path) {
  yskn_q4::MmapFile mf;
  mf.open(yskn_path);
  nlohmann::json root;
  return parse_yqd2_header(mf, yskn_path, root);
}

struct Q4VkDFlash2::Impl {
  yskn_vk::rt::Context& ctx;
  yskn_vk::rt::PipelineSet& ps;
  yskn_vk::rt::Transfer& xfer;

  bool initialized = false;
  Q4VkDFlash2Meta cfg{};
  Q4VkWeight embed{};
  int max_cap_t = kTmax;
  int kv_pos = 0;

  std::unique_ptr<yskn_vk::rt::Arena> weight_arena;
  std::unique_ptr<yskn_vk::rt::Arena> state_arena;
  std::unique_ptr<yskn_vk::rt::Arena> scratch_arena;
  std::unique_ptr<yskn_vk::rt::Arena> host_arena;

  Q4VkDFlash2Weights W{};
  VkBufSlice rope_inv{};  // [64] FP32

  // Contiguous 10.0 MiB KV ring cache laid out as [L=5][0=K, 1=V][NKV=2][Win=2048][HD=128] u16 BF16
  VkBufSlice kv_all{};
  std::array<VkBufSlice, kDFlashLayers> rk{};
  std::array<VkBufSlice, kDFlashLayers> rv{};

  // Scratch buffers
  VkBufSlice dummy_zero{};  // 256 B zeroed buffer for optional unused bindings
  VkBufSlice d_tap_buf{};   // [max_cap_t, 5 * 2048] f32
  VkBufSlice d_yfc{};       // [8, 2048] f32
  VkBufSlice d_ctx_h{};     // [8, 2048] f32
  VkBufSlice d_kv_ctx{};    // [8, 512] f32

  VkBufSlice d_h{};         // [8, 2048] f32
  VkBufSlice d_x1{};        // [8, 2048] f32
  VkBufSlice d_dyn{};       // [8, 512] f32
  VkBufSlice d_qkv{};       // [8, 2560] f32
  VkBufSlice d_q{};         // [8, 16, 128] f32
  VkBufSlice d_kblk{};      // [8, 2, 128] f32
  VkBufSlice d_vblk{};      // [8, 2, 128] f32
  VkBufSlice d_apart{};     // [33, 16, 8, 132] f32
  VkBufSlice d_proj_out{};  // [8, 2048] f32
  VkBufSlice d_act{};       // [8, 6144] f32

  // Dual non-overlapping activation prep slots (slot 0: up to K=10240; slot 1: up to K=6144)
  VkBufSlice d_qx0{}, d_qx1{};
  VkBufSlice d_xs0{}, d_xs1{};
  VkBufSlice d_xbf0{}, d_xbf1{};

  VkBufSlice d_hf{};         // [7, 2048] f32
  VkBufSlice d_hp{};         // [7, 256] f32
  VkBufSlice d_part_val{};   // [7, 1020, 16] f32
  VkBufSlice d_part_id{};    // [7, 1020, 16] i32
  VkBufSlice d_top_vals{};   // [7, 16] f32
  VkBufSlice d_top_ids{};    // [7, 16] i32
  VkBufSlice d_sel_scores{}; // [7, 16] f32
  VkBufSlice d_out_toks{};   // HostCoherent [7] i32

  Impl(yskn_vk::rt::Context& c, yskn_vk::rt::PipelineSet& p, yskn_vk::rt::Transfer& x)
      : ctx(c), ps(p), xfer(x) {}

  void release_all() noexcept {
    initialized = false;
    kv_pos = 0;
    W = Q4VkDFlash2Weights{};
    rope_inv = {};
    kv_all = {};
    rk.fill({});
    rv.fill({});
    dummy_zero = {};
    d_tap_buf = d_yfc = d_ctx_h = d_kv_ctx = {};
    d_h = d_x1 = d_dyn = d_qkv = d_q = d_kblk = d_vblk = d_apart = d_proj_out = d_act = {};
    d_qx0 = d_qx1 = d_xs0 = d_xs1 = d_xbf0 = d_xbf1 = {};
    d_hf = d_hp = d_part_val = d_part_id = d_top_vals = d_top_ids = d_sel_scores = d_out_toks = {};
    weight_arena.reset();
    state_arena.reset();
    scratch_arena.reset();
    host_arena.reset();
  }

  VkBufSlice alloc_zero(yskn_vk::rt::Arena& arena, VkDeviceSize bytes) {
    const VkDeviceSize sz = std::max<VkDeviceSize>(bytes, 256u);
    VkBufSlice sl = arena.alloc(sz);
    xfer.fill(sl, 0u);
    return sl;
  }

  VkBufSlice upload_raw(yskn_vk::rt::Arena& arena, const void* src, VkDeviceSize bytes) {
    const VkDeviceSize sz = std::max<VkDeviceSize>(bytes, 256u);
    VkBufSlice sl = arena.alloc(sz);
    if (bytes > 0) {
      xfer.upload(sl, src, bytes);
    } else {
      xfer.fill(sl, 0u);
    }
    return sl;
  }

  void dispatch_linear(yskn_vk::rt::CommandBatch& cb, const Q4VkWeight& w, uint32_t M,
                       const VkBufSlice& xbf, const VkBufSlice& qx, const VkBufSlice& xs,
                       const VkBufSlice& y_out) {
    const uint32_t N = static_cast<uint32_t>(w.rows);
    const uint32_t K = static_cast<uint32_t>(w.cols);
    const LinearPush pc{M, N, K, 0u};
    const uint32_t gx = (N + 3u) / 4u;
    if (w.dtype == yskn_q4::DT_BF16) {
      const auto& pipe = ps.embedded(kShLinearBf16, 3, sizeof(LinearPush));
      cb.dispatch(pipe, {w.data.view(), xbf.view(), y_out.view()}, &pc, sizeof(pc), gx, 1u, 1u);
    } else if (w.dtype == yskn_q4::DT_Q8_32) {
      const auto& pipe = ps.embedded(kShLinearQ8, 5, sizeof(LinearPush));
      cb.dispatch(pipe, {w.data.view(), w.scale.view(), qx.view(), xs.view(), y_out.view()},
                  &pc, sizeof(pc), gx, 1u, 1u);
    } else {
      throw std::runtime_error("Q4VkDFlash2: unsupported internal weight dtype=" + std::to_string(w.dtype));
    }
    cb.barrier_compute_to_compute();
  }

  void run_commit_chunk(yskn_vk::rt::CommandBatch& cb, int row_off, int mc, int cpos) {
    const bool is_bf16 = (W.fc.dtype == yskn_q4::DT_BF16);
    const uint32_t prep_flags = is_bf16 ? 1u : 2u;
    const VkDeviceSize tap_off =
        static_cast<VkDeviceSize>(row_off) * static_cast<VkDeviceSize>(5 * kDFlashH) * sizeof(float);
    const VkDeviceSize tap_len =
        static_cast<VkDeviceSize>(mc) * static_cast<VkDeviceSize>(5 * kDFlashH) * sizeof(float);
    const VkBufSlice tap_in = d_tap_buf.sub(tap_off, tap_len);

    // 1. Prep tap_in [mc, 10240] -> Q8_32 or BF16
    {
      const auto& pipe = ps.embedded(kShQuantX, 4, sizeof(QuantPush));
      const QuantPush pc{static_cast<uint32_t>(mc), static_cast<uint32_t>(5 * kDFlashH), prep_flags, 0u};
      const uint32_t nblks = static_cast<uint32_t>((5 * kDFlashH) / 32);
      cb.dispatch(pipe, {tap_in.view(), d_qx0.view(), d_xs0.view(), d_xbf0.view()},
                  &pc, sizeof(pc), (nblks + 3u) / 4u, static_cast<uint32_t>(mc), 1u);
      cb.barrier_compute_to_compute();
    }

    // 2. fc [2048, 10240] -> d_yfc [mc, 2048]
    dispatch_linear(cb, W.fc, static_cast<uint32_t>(mc), d_xbf0, d_qx0, d_xs0, d_yfc);

    // 3. hidden_norm + prep -> d_ctx_h + (d_xbf0 or d_qx0/d_xs0)
    {
      const auto& pipe = ps.embedded(kShRmsNormPrep, 6, sizeof(RmsNormPush));
      const RmsNormPush pc{static_cast<uint32_t>(mc), prep_flags, cfg.eps, 0u};
      cb.dispatch(pipe,
                  {d_yfc.view(), W.hidden_norm.view(), d_ctx_h.view(), d_xbf0.view(), d_qx0.view(), d_xs0.view()},
                  &pc, sizeof(pc), static_cast<uint32_t>(mc), 1u, 1u);
      cb.barrier_compute_to_compute();
    }

    // 4. For each of 5 layers: kv_slice [512, 2048] -> K norm + RoPE + circular BF16 rk/rv write
    const auto& rope_pipe = ps.embedded(kShQkvNormRope, 7, sizeof(QkvNormRopePush));
    for (int l = 0; l < kDFlashLayers; ++l) {
      const auto& lw = W.layers[static_cast<size_t>(l)];
      dispatch_linear(cb, lw.kv_slice, static_cast<uint32_t>(mc), d_xbf0, d_qx0, d_xs0, d_kv_ctx);

      const QkvNormRopePush rpc{1u, static_cast<uint32_t>(mc), cpos, cfg.eps, 0u, 0u};
      cb.dispatch(rope_pipe,
                  {d_kv_ctx.view(), dummy_zero.view(), lw.k_norm.view(), rope_inv.view(),
                   d_q.view(), rk[static_cast<size_t>(l)].view(), rv[static_cast<size_t>(l)].view()},
                  &rpc, sizeof(rpc), static_cast<uint32_t>(mc), static_cast<uint32_t>(2 * kDFlashNKV), 1u);
      cb.barrier_compute_to_compute();
    }
  }

  void run_backbone(yskn_vk::rt::CommandBatch& cb, int32_t prev_tok, int pos) {
    const bool is_bf16 = (W.layers[0].akp.dtype == yskn_q4::DT_BF16);
    const uint32_t bb_flags = is_bf16 ? 1u : 2u;

    // 1. Fused embed([prev_tok, mask x 7]) + Layer-0 ln1 + prep -> d_h, d_x1, (d_xbf0 / d_qx0, d_xs0)
    {
      const auto& pipe = ps.embedded(kShEmbedLn0, 10, sizeof(EmbedLn0Push));
      const EmbedLn0Push pc{
          prev_tok,
          cfg.mask_token_id,
          static_cast<uint32_t>(embed.dtype),
          static_cast<uint32_t>(embed.lnord_k),
          bb_flags,
          cfg.eps,
      };
      const yskn_vk::rt::View v_scale = embed.scale.valid() ? embed.scale.view() : dummy_zero.view();
      const yskn_vk::rt::View v_lut = embed.lut_f16.valid() ? embed.lut_f16.view() : dummy_zero.view();
      const yskn_vk::rt::View v_sg = embed.sg_in.valid() ? embed.sg_in.view() : dummy_zero.view();
      cb.dispatch(pipe,
                  {embed.data.view(), v_scale, v_lut, v_sg, W.layers[0].ln1.view(),
                   d_h.view(), d_x1.view(), d_xbf0.view(), d_qx0.view(), d_xs0.view()},
                  &pc, sizeof(pc), static_cast<uint32_t>(kDFlashBlockSize), 1u, 1u);
      cb.barrier_compute_to_compute();
    }

    const auto& gconv_in_pipe = ps.embedded(kShGconvIn, 6, sizeof(GconvInPush));
    const auto& gconv_res_pipe = ps.embedded(kShGconvResNorm, 9, sizeof(GconvResPush));
    const auto& rope_pipe = ps.embedded(kShQkvNormRope, 7, sizeof(QkvNormRopePush));
    const auto& attn_part_pipe = ps.embedded(kShAttnPart, 6, sizeof(AttnPartPush));
    const auto& attn_comb_pipe = ps.embedded(kShAttnComb, 4, sizeof(AttnCombPush));
    const auto& quant_pipe = ps.embedded(kShQuantX, 4, sizeof(QuantPush));

    for (int l = 0; l < kDFlashLayers; ++l) {
      const auto& lw = W.layers[static_cast<size_t>(l)];

      // 2a. Attention dynamic gated conv (prepare) -> prep into slot 1 (d_xbf1 / d_qx1, d_xs1)
      dispatch_linear(cb, lw.akp, kDFlashBlockSize, d_xbf0, d_qx0, d_xs0, d_dyn);
      {
        const GconvInPush pc{bb_flags, 0u};
        cb.dispatch(gconv_in_pipe,
                    {d_x1.view(), d_dyn.view(), lw.abase.view(), d_xbf1.view(), d_qx1.view(), d_xs1.view()},
                    &pc, sizeof(pc), 8u, static_cast<uint32_t>(kDFlashBlockSize), 1u);
        cb.barrier_compute_to_compute();
      }

      // 2b. QKV projection -> d_qkv [8, 2560]
      dispatch_linear(cb, lw.qkv, kDFlashBlockSize, d_xbf1, d_qx1, d_xs1, d_qkv);

      // 2c. Q/K RMSNorm + NeoX RoPE -> d_q [8,16,128], d_kblk [8,2,128], d_vblk [8,2,128]
      {
        const QkvNormRopePush rpc{0u, kDFlashBlockSize, pos, cfg.eps, 0u, 0u};
        cb.dispatch(rope_pipe,
                    {d_qkv.view(), lw.q_norm.view(), lw.k_norm.view(), rope_inv.view(),
                     d_q.view(), d_kblk.view(), d_vblk.view()},
                    &rpc, sizeof(rpc), kDFlashBlockSize,
                    static_cast<uint32_t>(kDFlashNH + 2 * kDFlashNKV), 1u);
        cb.barrier_compute_to_compute();
      }

      // 2d. 2-Pass Split-K Causal Sliding-Window GQA -> prep into slot 0
      {
        const AttnPartPush apc{pos, cfg.is_causal ? 1u : 0u, 0u, 0u};
        cb.dispatch(attn_part_pipe,
                    {d_q.view(), d_kblk.view(), d_vblk.view(),
                     rk[static_cast<size_t>(l)].view(), rv[static_cast<size_t>(l)].view(), d_apart.view()},
                    &apc, sizeof(apc), kDFlashNKV, kDflDSplit, 2u);
        cb.barrier_compute_to_compute();

        const AttnCombPush acc{pos, bb_flags, 0u};
        cb.dispatch(attn_comb_pipe,
                    {d_apart.view(), d_xbf0.view(), d_qx0.view(), d_xs0.view()},
                    &acc, sizeof(acc), kDFlashNH, kDFlashBlockSize, 1u);
        cb.barrier_compute_to_compute();
      }

      // 2e. O projection + side-1 gconv + residual add + ln2 + prep into slot 0
      dispatch_linear(cb, lw.o, kDFlashBlockSize, d_xbf0, d_qx0, d_xs0, d_proj_out);
      {
        const GconvResPush rpc{0u, bb_flags, cfg.eps, 0u};
        cb.dispatch(gconv_res_pipe,
                    {d_proj_out.view(), d_dyn.view(), lw.abase.view(), d_h.view(), lw.ln2.view(),
                     d_x1.view(), d_xbf0.view(), d_qx0.view(), d_xs0.view()},
                    &rpc, sizeof(rpc), kDFlashBlockSize, 1u, 1u);
        cb.barrier_compute_to_compute();
      }

      // 2f. MLP dynamic gated conv (prepare) -> prep into slot 1
      dispatch_linear(cb, lw.mkp, kDFlashBlockSize, d_xbf0, d_qx0, d_xs0, d_dyn);
      {
        const GconvInPush pc{bb_flags, 0u};
        cb.dispatch(gconv_in_pipe,
                    {d_x1.view(), d_dyn.view(), lw.mbase.view(), d_xbf1.view(), d_qx1.view(), d_xs1.view()},
                    &pc, sizeof(pc), 8u, static_cast<uint32_t>(kDFlashBlockSize), 1u);
        cb.barrier_compute_to_compute();
      }

      // 2g. Fused gate_up + SwiGLU -> d_act [8, 6144] -> prep into slot 1 -> down -> d_proj_out [8, 2048]
      {
        const GateUpPush gpc{static_cast<uint32_t>(kDFlashI), static_cast<uint32_t>(kDFlashH), 0u, 0u};
        const uint32_t gx = (static_cast<uint32_t>(kDFlashI) + 3u) / 4u;
        if (lw.gate_up.dtype == yskn_q4::DT_BF16) {
          const auto& pipe = ps.embedded(kShGateUpBf16, 3, sizeof(GateUpPush));
          cb.dispatch(pipe, {lw.gate_up.data.view(), d_xbf1.view(), d_act.view()}, &gpc, sizeof(gpc), gx, 1u, 1u);
        } else {
          const auto& pipe = ps.embedded(kShGateUpQ8, 5, sizeof(GateUpPush));
          cb.dispatch(pipe, {lw.gate_up.data.view(), lw.gate_up.scale.view(), d_qx1.view(), d_xs1.view(), d_act.view()},
                      &gpc, sizeof(gpc), gx, 1u, 1u);
        }
        cb.barrier_compute_to_compute();

        const QuantPush qpc{kDFlashBlockSize, static_cast<uint32_t>(kDFlashI), bb_flags, 0u};
        const uint32_t nblks = static_cast<uint32_t>(kDFlashI / 32);
        cb.dispatch(quant_pipe, {d_act.view(), d_qx1.view(), d_xs1.view(), d_xbf1.view()},
                    &qpc, sizeof(qpc), (nblks + 3u) / 4u, kDFlashBlockSize, 1u);
        cb.barrier_compute_to_compute();
      }
      dispatch_linear(cb, lw.down, kDFlashBlockSize, d_xbf1, d_qx1, d_xs1, d_proj_out);

      // 2h. Side-1 MLP gconv + residual add + next ln1 (or final_norm with BOTH BF16 & Q8 prep for head/sel_hp!)
      const bool is_final = (l + 1 == kDFlashLayers);
      const uint32_t next_flags = is_final ? 3u : bb_flags;
      const VkBufSlice& next_ln = is_final ? W.final_norm : W.layers[static_cast<size_t>(l + 1)].ln1;
      const VkBufSlice& next_xout = is_final ? d_hf : d_x1;
      {
        const GconvResPush rpc{is_final ? 1u : 0u, next_flags, cfg.eps, 0u};
        cb.dispatch(gconv_res_pipe,
                    {d_proj_out.view(), d_dyn.view(), lw.mbase.view(), d_h.view(), next_ln.view(),
                     next_xout.view(), d_xbf0.view(), d_qx0.view(), d_xs0.view()},
                    &rpc, sizeof(rpc), kDFlashBlockSize, 1u, 1u);
        cb.barrier_compute_to_compute();
      }
    }
  }

  void run_head_select(yskn_vk::rt::CommandBatch& cb, int32_t prev_tok, const Q4VkWeight& lm_head,
                       const VkBufSlice& suppress_bits_opt, bool suppress_active) {
    if (!lm_head.valid() || lm_head.cols != kDFlashH) {
      throw std::runtime_error("Q4VkDFlash2::draft_block: invalid target lm_head weight");
    }
    const uint32_t V = static_cast<uint32_t>(lm_head.rows);
    const uint32_t n_groups = std::min<uint32_t>(
        static_cast<uint32_t>(kDflMaxLmHeadGroups), std::max<uint32_t>(1u, (V + 255u) / 256u));
    if ((V + n_groups - 1u) / n_groups > 256u) {
      throw std::runtime_error("Q4VkDFlash2::draft_block: vocab size exceeds LM head top-16 capacity");
    }

    const bool sup_on = suppress_active && suppress_bits_opt.valid();
    const yskn_vk::rt::View v_sup = sup_on ? suppress_bits_opt.view() : dummy_zero.view();
    const uint32_t sup_words = sup_on ? static_cast<uint32_t>(suppress_bits_opt.size / sizeof(uint32_t)) : 0u;

    // 1. Target LM Head + suppress mask + per-WG top-16 across all 7 draft slots
    if (lm_head.dtype == yskn_q4::DT_Q8_32 || lm_head.dtype == yskn_q4::DT_BF16) {
      const bool lm_bf16 = (lm_head.dtype == yskn_q4::DT_BF16);
      const auto& pipe = ps.embedded(kShLmHeadQ8Bf16, 7, sizeof(LmHeadQ8Bf16Push));
      const LmHeadQ8Bf16Push pc{
          V, n_groups, lm_bf16 ? 1u : 0u, sup_on ? 1u : 0u, sup_words, cfg.output_multiplier, 0u};
      const yskn_vk::rt::View v_ws = lm_bf16 ? dummy_zero.view() : lm_head.scale.view();
      const yskn_vk::rt::View v_xdata = lm_bf16 ? d_xbf0.view() : d_qx0.view();
      const yskn_vk::rt::View v_xs = lm_bf16 ? dummy_zero.view() : d_xs0.view();
      cb.dispatch(pipe,
                  {lm_head.data.view(), v_ws, v_xdata, v_xs, v_sup, d_part_val.view(), d_part_id.view()},
                  &pc, sizeof(pc), n_groups, 1u, 1u);
      cb.barrier_compute_to_compute();
    } else if (lm_head.dtype == yskn_q4::DT_LNORD_K8) {
      if ((V & 15u) != 0u) {
        throw std::runtime_error("Q4VkDFlash2::draft_block: LNORD_K8 lm_head requires V % 16 == 0");
      }
      {
        const auto& hpipe = ps.embedded(kShH512Quant, 4, sizeof(H512QuantPush));
        const H512QuantPush hpc{kDFlashNumDraft, 0u};
        cb.dispatch(hpipe, {d_hf.view(), lm_head.sg_in.view(), d_qx1.view(), d_xs1.view()},
                    &hpc, sizeof(hpc), kDFlashNumDraft, 1u, 1u);
        cb.barrier_compute_to_compute();
      }
      {
        const auto& lpipe = ps.embedded(kShLmHeadLnord, 8, sizeof(LmHeadLnordPush));
        const LmHeadLnordPush lpc{V, n_groups, sup_on ? 1u : 0u, sup_words, cfg.output_multiplier, 0u};
        cb.dispatch(lpipe,
                    {lm_head.data.view(), lm_head.lut8.view(), lm_head.scale.view(),
                     d_qx1.view(), d_xs1.view(), v_sup, d_part_val.view(), d_part_id.view()},
                    &lpc, sizeof(lpc), n_groups, 1u, 1u);
        cb.barrier_compute_to_compute();
      }
    } else {
      throw std::runtime_error("Q4VkDFlash2::draft_block: unsupported lm_head dtype=" +
                               std::to_string(lm_head.dtype));
    }

    // 2. Global Top-16 merge across `n_groups`
    {
      const auto& mpipe = ps.embedded(kShTop16Merge, 4, sizeof(MergePush));
      const MergePush mpc{n_groups, 0u};
      cb.dispatch(mpipe, {d_part_val.view(), d_part_id.view(), d_top_vals.view(), d_top_ids.view()},
                  &mpc, sizeof(mpc), kDFlashNumDraft, 1u, 1u);
      cb.barrier_compute_to_compute();
    }

    // 3. sel.hp ([256, 2048] BF16) on d_xbf0 [7, 2048] -> d_hp [7, 256]
    {
      const auto& pipe = ps.embedded(kShLinearBf16, 3, sizeof(LinearPush));
      const LinearPush pc{kDFlashNumDraft, kDFlashSelRank, kDFlashH, 0u};
      cb.dispatch(pipe, {W.sel_hp.view(), d_xbf0.view(), d_hp.view()},
                  &pc, sizeof(pc), (static_cast<uint32_t>(kDFlashSelRank) + 3u) / 4u, 1u, 1u);
      cb.barrier_compute_to_compute();
    }

    // 4. CandidateSelector 7-step walk -> d_out_toks [7]
    {
      const auto& spipe = ps.embedded(kShSelWalk, 9, sizeof(SelWalkPush));
      const bool pred_q8 = (W.sel_pred.dtype == yskn_q4::DT_Q8_32);
      const bool succ_q8 = (W.sel_succ.dtype == yskn_q4::DT_Q8_32);
      const SelWalkPush spc{prev_tok, static_cast<int32_t>(V), pred_q8 ? 1u : 0u, succ_q8 ? 1u : 0u};
      const yskn_vk::rt::View v_psc = pred_q8 ? W.sel_pred.scale.view() : dummy_zero.view();
      const yskn_vk::rt::View v_ssc = succ_q8 ? W.sel_succ.scale.view() : dummy_zero.view();
      cb.dispatch(spipe,
                  {d_hp.view(), d_top_vals.view(), d_top_ids.view(),
                   W.sel_pred.data.view(), v_psc, W.sel_succ.data.view(), v_ssc,
                   d_sel_scores.view(), d_out_toks.view()},
                  &spc, sizeof(spc), 1u, 1u, 1u);
    }
  }
};

Q4VkDFlash2::Q4VkDFlash2(yskn_vk::rt::Context& ctx, yskn_vk::rt::PipelineSet& ps,
                         yskn_vk::rt::Transfer& xfer)
    : impl_(std::make_unique<Impl>(ctx, ps, xfer)) {}

Q4VkDFlash2::~Q4VkDFlash2() = default;

void Q4VkDFlash2::init(const std::string& yskn_path, const Q4VkWeight& embed_tokens, int max_capture_tokens) {
  impl_->release_all();
  if (!embed_tokens.valid() || embed_tokens.cols != kDFlashH) {
    throw std::runtime_error("Q4VkDFlash2::init: invalid embed_tokens weight");
  }
  impl_->embed = embed_tokens;
  impl_->max_cap_t = std::max(kDFlashBlockSize, max_capture_tokens);

  yskn_q4::MmapFile mf;
  mf.open(yskn_path);
  nlohmann::json root;
  impl_->cfg = parse_yqd2_header(mf, yskn_path, root);

  const auto& c = impl_->cfg;
  if (c.layers != kDFlashLayers || c.hidden != kDFlashH || c.intermediate != kDFlashI ||
      c.heads != kDFlashNH || c.kv_heads != kDFlashNKV || c.head_dim != kDFlashHD ||
      c.sliding_window != kDFlashWin || c.block_size != kDFlashBlockSize ||
      c.selector_rank != kDFlashSelRank || c.selector_top_k != kDFlashSelTopK) {
    throw std::runtime_error("Q4VkDFlash2::init: container geometry mismatch in " + yskn_path);
  }

  std::unordered_map<std::string, Yqd2Entry> tmap;
  for (const auto& t : root.at("tensors")) {
    Yqd2Entry e;
    e.dtype = t.at("dtype").get<int>();
    e.shape = t.at("shape").get<std::vector<int>>();
    e.offset = t.at("offset").get<uint64_t>();
    e.bytes = t.at("bytes").get<uint64_t>();
    e.scale_offset = t.value("scale_offset", uint64_t(0));
    e.scale_bytes = t.value("scale_bytes", uint64_t(0));
    tmap.emplace(t.at("name").get<std::string>(), std::move(e));
  }

  auto get_e = [&](const std::string& name) -> const Yqd2Entry& {
    auto it = tmap.find(name);
    if (it == tmap.end()) throw std::runtime_error("Q4VkDFlash2::init: missing tensor " + name);
    return it->second;
  };

  try {
    // Size weight_arena tightly to container payload (capped at 512 MiB/page) so real 401 MiB Q8 fits
    // in 1 page with ~0 MiB slack (total DFlash2 footprint ~434 MiB = 0.42 GiB).
    VkDeviceSize est_weight_bytes = 4096u;  // rope_inv + alignment slack
    for (const auto& kv : tmap) {
      est_weight_bytes += ((static_cast<VkDeviceSize>(kv.second.bytes) + 255u) & ~VkDeviceSize(255u)) + 256u;
      if (kv.second.scale_bytes > 0) {
        est_weight_bytes += ((static_cast<VkDeviceSize>(kv.second.scale_bytes) + 255u) & ~VkDeviceSize(255u)) + 256u;
      }
    }
    const VkDeviceSize weight_page = std::min<VkDeviceSize>(
        yskn_vk::rt::kArenaPage512MiB,
        std::max<VkDeviceSize>(1ull << 20, (est_weight_bytes + (1ull << 20) - 1u) & ~VkDeviceSize((1ull << 20) - 1u)));

    impl_->weight_arena = std::make_unique<yskn_vk::rt::Arena>(
        impl_->ctx, weight_page, "dflash2_weights", yskn_vk::rt::MemKind::Device);
    impl_->state_arena = std::make_unique<yskn_vk::rt::Arena>(
        impl_->ctx, kv_snapshot_bytes(), "dflash2_kv_state", yskn_vk::rt::MemKind::Device);
    impl_->scratch_arena = std::make_unique<yskn_vk::rt::Arena>(
        impl_->ctx, 16ull << 20, "dflash2_scratch", yskn_vk::rt::MemKind::Device);
    impl_->host_arena = std::make_unique<yskn_vk::rt::Arena>(
        impl_->ctx, 64ull << 10, "dflash2_host", yskn_vk::rt::MemKind::HostCoherent);

    // Precompute NeoX RoPE inverse frequencies [64] FP32
    float h_inv[kDFlashHD / 2];
    for (int i = 0; i < kDFlashHD / 2; ++i) {
      h_inv[i] = static_cast<float>(std::pow(static_cast<double>(c.rope_theta),
                                             -static_cast<double>(2 * i) / static_cast<double>(kDFlashHD)));
    }
    impl_->rope_inv = impl_->upload_raw(*impl_->weight_arena, h_inv, sizeof(h_inv));

    auto upload_bf16 = [&](const std::string& name) -> VkBufSlice {
      const auto& e = get_e(name);
      if (e.dtype != yskn_q4::DT_BF16) {
        throw std::runtime_error("Q4VkDFlash2::init: expected BF16 for " + name);
      }
      if (e.offset + e.bytes > mf.size) {
        throw std::runtime_error("Q4VkDFlash2::init: truncated tensor " + name);
      }
      return impl_->upload_raw(*impl_->weight_arena, mf.base + e.offset, static_cast<VkDeviceSize>(e.bytes));
    };

    auto upload_weight = [&](const std::string& name) -> Q4VkWeight {
      const auto& e = get_e(name);
      if (e.shape.size() != 2) {
        throw std::runtime_error("Q4VkDFlash2::init: expected 2D shape for " + name);
      }
      if (e.offset + e.bytes > mf.size) {
        throw std::runtime_error("Q4VkDFlash2::init: truncated weight data for " + name);
      }
      Q4VkWeight w{};
      w.dtype = e.dtype;
      w.rows = e.shape[0];
      w.cols = e.shape[1];
      w.data = impl_->upload_raw(*impl_->weight_arena, mf.base + e.offset, static_cast<VkDeviceSize>(e.bytes));
      if (e.dtype == yskn_q4::DT_Q8_32) {
        if (e.scale_offset + e.scale_bytes > mf.size) {
          throw std::runtime_error("Q4VkDFlash2::init: truncated scale data for " + name);
        }
        w.scale = impl_->upload_raw(*impl_->weight_arena, mf.base + e.scale_offset,
                                    static_cast<VkDeviceSize>(e.scale_bytes));
      }
      return w;
    };

    impl_->W.fc = upload_weight("fc");
    impl_->W.hidden_norm = upload_bf16("hidden_norm");
    impl_->W.final_norm = upload_bf16("norm");

    // Contiguous 10.0 MiB KV cache for single-copy snapshot/restore/reset
    constexpr VkDeviceSize kPlaneBytes =
        static_cast<VkDeviceSize>(kDFlashNKV) * static_cast<VkDeviceSize>(kDFlashWin) *
        static_cast<VkDeviceSize>(kDFlashHD) * sizeof(uint16_t);
    impl_->kv_all = impl_->alloc_zero(*impl_->state_arena, kv_snapshot_bytes());

    for (int l = 0; l < kDFlashLayers; ++l) {
      const std::string pf = "layers." + std::to_string(l) + ".";
      auto& lw = impl_->W.layers[static_cast<size_t>(l)];
      lw.ln1 = upload_bf16(pf + "ln1");
      lw.ln2 = upload_bf16(pf + "ln2");
      lw.q_norm = upload_bf16(pf + "q_norm");
      lw.k_norm = upload_bf16(pf + "k_norm");
      lw.abase = upload_bf16(pf + "abase");
      lw.mbase = upload_bf16(pf + "mbase");
      lw.akp = upload_weight(pf + "akp");
      lw.mkp = upload_weight(pf + "mkp");
      lw.qkv = upload_weight(pf + "qkv");
      lw.o = upload_weight(pf + "o");
      lw.gate_up = upload_weight(pf + "gate_up");
      lw.down = upload_weight(pf + "down");

      // Zero-copy kv_slice = rows [2048..2559] of qkv (both data & scale offsets are multiples of 256 B)
      lw.kv_slice.dtype = lw.qkv.dtype;
      lw.kv_slice.rows = 2 * kDFlashNKV * kDFlashHD;  // 512
      lw.kv_slice.cols = kDFlashH;                    // 2048
      if (lw.qkv.dtype == yskn_q4::DT_BF16) {
        const VkDeviceSize off = static_cast<VkDeviceSize>(kDFlashH) * kDFlashH * sizeof(uint16_t);
        const VkDeviceSize len = static_cast<VkDeviceSize>(lw.kv_slice.rows) * kDFlashH * sizeof(uint16_t);
        lw.kv_slice.data = lw.qkv.data.sub(off, len);
      } else if (lw.qkv.dtype == yskn_q4::DT_Q8_32) {
        const VkDeviceSize off = static_cast<VkDeviceSize>(kDFlashH) * kDFlashH;
        const VkDeviceSize len = static_cast<VkDeviceSize>(lw.kv_slice.rows) * kDFlashH;
        lw.kv_slice.data = lw.qkv.data.sub(off, len);
        const VkDeviceSize soff = static_cast<VkDeviceSize>(kDFlashH) * (kDFlashH / 32) * sizeof(uint16_t);
        const VkDeviceSize slen = static_cast<VkDeviceSize>(lw.kv_slice.rows) * (kDFlashH / 32) * sizeof(uint16_t);
        lw.kv_slice.scale = lw.qkv.scale.sub(soff, slen);
      } else {
        throw std::runtime_error("Q4VkDFlash2::init: unsupported qkv dtype=" + std::to_string(lw.qkv.dtype));
      }

      impl_->rk[static_cast<size_t>(l)] =
          impl_->kv_all.sub(static_cast<VkDeviceSize>(2 * l + 0) * kPlaneBytes, kPlaneBytes);
      impl_->rv[static_cast<size_t>(l)] =
          impl_->kv_all.sub(static_cast<VkDeviceSize>(2 * l + 1) * kPlaneBytes, kPlaneBytes);
    }

    impl_->W.sel_hp = upload_bf16("sel.hp");
    impl_->W.sel_pred = upload_weight("sel.pred");
    impl_->W.sel_succ = upload_weight("sel.succ");

    // Scratch allocations
    auto& sa = *impl_->scratch_arena;
    impl_->dummy_zero = impl_->alloc_zero(sa, 256u);
    impl_->d_tap_buf = impl_->alloc_zero(
        sa, static_cast<VkDeviceSize>(impl_->max_cap_t) * 5u * kDFlashH * sizeof(float));
    impl_->d_yfc = impl_->alloc_zero(sa, static_cast<VkDeviceSize>(kDFlashBlockSize) * kDFlashH * sizeof(float));
    impl_->d_ctx_h = impl_->alloc_zero(sa, static_cast<VkDeviceSize>(kDFlashBlockSize) * kDFlashH * sizeof(float));
    impl_->d_kv_ctx = impl_->alloc_zero(sa, static_cast<VkDeviceSize>(kDFlashBlockSize) * 512u * sizeof(float));

    impl_->d_h = impl_->alloc_zero(sa, static_cast<VkDeviceSize>(kDFlashBlockSize) * kDFlashH * sizeof(float));
    impl_->d_x1 = impl_->alloc_zero(sa, static_cast<VkDeviceSize>(kDFlashBlockSize) * kDFlashH * sizeof(float));
    impl_->d_dyn = impl_->alloc_zero(sa, static_cast<VkDeviceSize>(kDFlashBlockSize) * 512u * sizeof(float));
    impl_->d_qkv = impl_->alloc_zero(sa, static_cast<VkDeviceSize>(kDFlashBlockSize) * 2560u * sizeof(float));
    impl_->d_q = impl_->alloc_zero(
        sa, static_cast<VkDeviceSize>(kDFlashBlockSize) * kDFlashNH * kDFlashHD * sizeof(float));
    impl_->d_kblk = impl_->alloc_zero(
        sa, static_cast<VkDeviceSize>(kDFlashBlockSize) * kDFlashNKV * kDFlashHD * sizeof(float));
    impl_->d_vblk = impl_->alloc_zero(
        sa, static_cast<VkDeviceSize>(kDFlashBlockSize) * kDFlashNKV * kDFlashHD * sizeof(float));
    impl_->d_apart = impl_->alloc_zero(
        sa, static_cast<VkDeviceSize>(kDflDSplit) * kDFlashNH * kDFlashBlockSize * kDflDPart * sizeof(float));
    impl_->d_proj_out = impl_->alloc_zero(sa, static_cast<VkDeviceSize>(kDFlashBlockSize) * kDFlashH * sizeof(float));
    impl_->d_act = impl_->alloc_zero(sa, static_cast<VkDeviceSize>(kDFlashBlockSize) * kDFlashI * sizeof(float));

    impl_->d_qx0 = impl_->alloc_zero(sa, static_cast<VkDeviceSize>(kDFlashBlockSize) * 5u * kDFlashH);
    impl_->d_qx1 = impl_->alloc_zero(sa, static_cast<VkDeviceSize>(kDFlashBlockSize) * kDFlashI);
    impl_->d_xs0 = impl_->alloc_zero(
        sa, static_cast<VkDeviceSize>(kDFlashBlockSize) * ((5u * kDFlashH) / 32u) * sizeof(float));
    impl_->d_xs1 = impl_->alloc_zero(
        sa, static_cast<VkDeviceSize>(kDFlashBlockSize) * (kDFlashI / 32u) * sizeof(float));
    impl_->d_xbf0 = impl_->alloc_zero(
        sa, static_cast<VkDeviceSize>(kDFlashBlockSize) * 5u * kDFlashH * sizeof(uint16_t));
    impl_->d_xbf1 = impl_->alloc_zero(
        sa, static_cast<VkDeviceSize>(kDFlashBlockSize) * kDFlashI * sizeof(uint16_t));

    impl_->d_hf = impl_->alloc_zero(sa, static_cast<VkDeviceSize>(kDFlashNumDraft) * kDFlashH * sizeof(float));
    impl_->d_hp = impl_->alloc_zero(sa, static_cast<VkDeviceSize>(kDFlashNumDraft) * kDFlashSelRank * sizeof(float));
    impl_->d_part_val = impl_->alloc_zero(
        sa, static_cast<VkDeviceSize>(kDFlashNumDraft) * kDflMaxLmHeadGroups * kDFlashSelTopK * sizeof(float));
    impl_->d_part_id = impl_->alloc_zero(
        sa, static_cast<VkDeviceSize>(kDFlashNumDraft) * kDflMaxLmHeadGroups * kDFlashSelTopK * sizeof(int32_t));
    impl_->d_top_vals = impl_->alloc_zero(
        sa, static_cast<VkDeviceSize>(kDFlashNumDraft) * kDFlashSelTopK * sizeof(float));
    impl_->d_top_ids = impl_->alloc_zero(
        sa, static_cast<VkDeviceSize>(kDFlashNumDraft) * kDFlashSelTopK * sizeof(int32_t));
    impl_->d_sel_scores = impl_->alloc_zero(
        sa, static_cast<VkDeviceSize>(kDFlashNumDraft) * kDFlashSelTopK * sizeof(float));

    impl_->d_out_toks = impl_->host_arena->alloc(256u);
    std::memset(impl_->d_out_toks.mapped(), 0, 256u);
    impl_->d_out_toks.buffer->flush(impl_->d_out_toks.offset, 256u);

    impl_->kv_pos = 0;
    impl_->initialized = true;
  } catch (...) {
    impl_->release_all();
    throw;
  }
}

void Q4VkDFlash2::reset(yskn_vk::rt::CommandBatch& cb) {
  if (!impl_->initialized) return;
  cb.barrier_compute_to_transfer();
  cb.fill(impl_->kv_all, 0u);
  cb.barrier_transfer_to_compute();
  impl_->kv_pos = 0;
}

void Q4VkDFlash2::save_kv_snapshot(void* dst_host) const {
  if (!dst_host) throw std::invalid_argument("Q4VkDFlash2::save_kv_snapshot: null buffer");
  if (!impl_->initialized) throw std::runtime_error("Q4VkDFlash2::save_kv_snapshot: not initialized");
  impl_->xfer.download(impl_->kv_all, dst_host, kv_snapshot_bytes());
}

void Q4VkDFlash2::restore_kv_snapshot(const void* src_host, int saved_kv_pos) {
  if (!src_host) throw std::invalid_argument("Q4VkDFlash2::restore_kv_snapshot: null buffer");
  if (!impl_->initialized) throw std::runtime_error("Q4VkDFlash2::restore_kv_snapshot: not initialized");
  impl_->xfer.upload(impl_->kv_all, src_host, kv_snapshot_bytes());
  impl_->kv_pos = saved_kv_pos;
}

int Q4VkDFlash2::tap_slot(int layer) const noexcept {
  for (int k = 0; k < kDFlashLayers; ++k) {
    if (impl_->cfg.target_layer_ids[static_cast<size_t>(k)] == layer) return k;
  }
  return -1;
}

void Q4VkDFlash2::capture_tap(yskn_vk::rt::CommandBatch& cb, int layer, const VkBufSlice& H_4stream,
                              int n_tokens, int row_offset) {
  if (!impl_->initialized) return;
  const int slot = tap_slot(layer);
  if (slot < 0 || n_tokens <= 0) return;
  if (row_offset < 0 || row_offset + n_tokens > impl_->max_cap_t) {
    throw std::runtime_error("Q4VkDFlash2::capture_tap: exceeds max_capture_tokens");
  }
  const auto& pipe = impl_->ps.embedded(kShCaptureTap, 2, sizeof(CapturePush));
  const CapturePush pc{static_cast<uint32_t>(slot), static_cast<uint32_t>(row_offset),
                       static_cast<uint32_t>(n_tokens), 1u};
  cb.dispatch(pipe, {H_4stream.view(), impl_->d_tap_buf.view()},
              &pc, sizeof(pc), static_cast<uint32_t>(kDFlashH / 256), static_cast<uint32_t>(n_tokens), 1u);
  cb.barrier_compute_to_compute();
}

void Q4VkDFlash2::capture_tap_1stream(yskn_vk::rt::CommandBatch& cb, int layer, const VkBufSlice& h_2048,
                                      int n_tokens, int row_offset) {
  if (!impl_->initialized) return;
  const int slot = tap_slot(layer);
  if (slot < 0 || n_tokens <= 0) return;
  if (row_offset < 0 || row_offset + n_tokens > impl_->max_cap_t) {
    throw std::runtime_error("Q4VkDFlash2::capture_tap_1stream: exceeds max_capture_tokens");
  }
  const auto& pipe = impl_->ps.embedded(kShCaptureTap, 2, sizeof(CapturePush));
  const CapturePush pc{static_cast<uint32_t>(slot), static_cast<uint32_t>(row_offset),
                       static_cast<uint32_t>(n_tokens), 0u};
  cb.dispatch(pipe, {h_2048.view(), impl_->d_tap_buf.view()},
              &pc, sizeof(pc), static_cast<uint32_t>(kDFlashH / 256), static_cast<uint32_t>(n_tokens), 1u);
  cb.barrier_compute_to_compute();
}

void Q4VkDFlash2::commit_kv(yskn_vk::rt::CommandBatch& cb, int n_accept, int pos0) {
  if (!impl_->initialized || n_accept <= 0) return;
  if (n_accept > impl_->max_cap_t) {
    throw std::runtime_error("Q4VkDFlash2::commit_kv: n_accept exceeds max_capture_tokens");
  }
  const int start_pos = (pos0 >= 0) ? pos0 : impl_->kv_pos;
  for (int off = 0; off < n_accept; off += kDFlashBlockSize) {
    const int mc = std::min(kDFlashBlockSize, n_accept - off);
    impl_->run_commit_chunk(cb, off, mc, start_pos + off);
  }
  impl_->kv_pos = start_pos + n_accept;
}

void Q4VkDFlash2::draft_block(yskn_vk::rt::CommandBatch& cb, int32_t prev_tok, int pos, int32_t out_toks[7],
                              const Q4VkWeight& lm_head,
                              const VkBufSlice& suppress_bits_opt, bool suppress_active) {
  if (!impl_->initialized) {
    throw std::runtime_error("Q4VkDFlash2::draft_block: not initialized");
  }
  if (!out_toks) {
    throw std::invalid_argument("Q4VkDFlash2::draft_block: null out_toks");
  }

  const bool was_recording = cb.recording();
  if (!was_recording) cb.begin();

  impl_->run_backbone(cb, prev_tok, pos);
  impl_->run_head_select(cb, prev_tok, lm_head, suppress_bits_opt, suppress_active);

  cb.barrier_compute_to_host();
  cb.submit_and_wait();

  impl_->d_out_toks.buffer->invalidate(impl_->d_out_toks.offset,
                                       static_cast<VkDeviceSize>(kDFlashNumDraft) * sizeof(int32_t));
  std::memcpy(out_toks, impl_->d_out_toks.mapped(), static_cast<size_t>(kDFlashNumDraft) * sizeof(int32_t));

  if (was_recording) cb.begin();
}

int Q4VkDFlash2::kv_pos() const noexcept { return impl_->kv_pos; }

void Q4VkDFlash2::set_kv_pos(int new_pos) noexcept { impl_->kv_pos = new_pos; }

size_t Q4VkDFlash2::vram_bytes() const noexcept {
  size_t tot = 0;
  if (impl_->weight_arena) tot += static_cast<size_t>(impl_->weight_arena->alloc_bytes());
  if (impl_->state_arena) tot += static_cast<size_t>(impl_->state_arena->alloc_bytes());
  if (impl_->scratch_arena) tot += static_cast<size_t>(impl_->scratch_arena->alloc_bytes());
  if (impl_->host_arena) tot += static_cast<size_t>(impl_->host_arena->alloc_bytes());
  return tot;
}

const std::array<int, kDFlashLayers>& Q4VkDFlash2::target_layer_ids() const noexcept {
  return impl_->cfg.target_layer_ids;
}

int Q4VkDFlash2::block_size() const noexcept { return impl_->cfg.block_size; }

int Q4VkDFlash2::mask_token_id() const noexcept { return impl_->cfg.mask_token_id; }

}  // namespace yskn_q4_vk
