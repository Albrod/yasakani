// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
//
// Module 2 (`vk-attn-gdn-hc`): Host-UMA PLE4/PLE8 gather (0 B Vulkan VA), 4-stream HC ops,
// and Layer-1 PLE gate/RMSNorm + dilated Conv1d + verify_m8 commit.
#include "q4_vk_hc_ple.hpp"

#include <algorithm>
#include <cstring>
#include <new>
#include <stdexcept>
#include <string>

namespace yskn_q4_vk {

namespace {

struct HcNormPush {
  uint32_t H_dim;
  uint32_t hc;
  float eps;
  uint32_t do_q8;
};

struct HcQuantQ8Push {
  uint32_t K;
};

struct HcDownInjPush {
  uint32_t rows_down;
  uint32_t rows_inj;
  uint32_t cols;
  uint32_t has_inj;
};

struct HcUpMixPush {
  uint32_t H_dim;
};

struct HcCombineNormPush {
  uint32_t H_dim;
  uint32_t hc;
  float eps;
  uint32_t do_norm;
  uint32_t do_q8;
};

struct StreamMeanPush {
  uint32_t T;
};

struct PleGateNormPush {
  float eps;
};

struct PleDilatedConvPush {
  uint32_t T;
  uint32_t write_state;
};

struct PleCommitConvPush {
  uint32_t n_commit;
};

}  // namespace

// ---- Host-UMA PLE Open & N-gram Gather (0 B Vulkan GPU VA) --------------------------------------------------------

void q4_vk_ple_open_host(
    const std::string& ple_path, int ple_mode_req,
    Q4VkPleMeta& meta_out, yskn_q4::MmapFile& mmap_out, std::vector<uint8_t>& owned_ram_out) {
  meta_out = Q4VkPleMeta{};
  owned_ram_out.clear();
  mmap_out.open(ple_path);

  bool is_ple4 = false;
  const yskn_q4::Ple8Header ph = yskn_q4::parse_ple_header_any(mmap_out.base, mmap_out.size, is_ple4);
  if (ph.dim != static_cast<uint32_t>(kPleDim)) {
    mmap_out.close();
    throw std::runtime_error("q4_vk_ple_open_host: unexpected PLE dim=" + std::to_string(ph.dim) +
                             " (expected 128)");
  }

  const size_t tbytes = is_ple4 ? (static_cast<size_t>(ph.total_rows) * kPle4RowBytes)
                                : (static_cast<size_t>(ph.total_rows) * static_cast<size_t>(ph.dim));

  meta_out.total_rows = ph.total_rows;
  meta_out.table_bytes = tbytes;
  meta_out.is_ple4 = is_ple4;
  meta_out.weight_scale = ph.weight_scale;
  meta_out.eos_id = ph.eos_token_id;
  std::memcpy(meta_out.mult, ph.multipliers, sizeof(meta_out.mult));
  std::memcpy(meta_out.vsizes, ph.vocab_sizes, sizeof(meta_out.vsizes));
  std::memcpy(meta_out.offsets, ph.offsets, sizeof(meta_out.offsets));
  for (int b = 0; b < 256; ++b) {
    meta_out.e4m3_lut[b] = q4_vk_e4m3_to_f32(static_cast<uint8_t>(b)) * ph.weight_scale;
  }

  bool want_mmap = (ple_mode_req == YSKN_Q4_PLE_MMAP);
  if (!want_mmap) {
    try {
      owned_ram_out.resize(tbytes);
      if (tbytes > 0) {
        std::memcpy(owned_ram_out.data(), mmap_out.base + 512, tbytes);
      }
      mmap_out.close();
      meta_out.is_mmap = false;
      meta_out.host_table = owned_ram_out.data();
    } catch (const std::bad_alloc&) {
      owned_ram_out.clear();
      owned_ram_out.shrink_to_fit();
      want_mmap = true;
    }
  }
  if (want_mmap) {
    meta_out.is_mmap = true;
    meta_out.host_table = mmap_out.base + 512;
  }
}

void q4_vk_ple_gather_host(
    const Q4VkPleMeta& meta, const int32_t* ids, int T,
    int32_t ple_ctx2[2], float* dst_ple_emb_mapped, bool update_ctx2) {
  if (T <= 0) return;
  if (!ids || !dst_ple_emb_mapped || !ple_ctx2) {
    throw std::invalid_argument("q4_vk_ple_gather_host: null pointer argument");
  }

  const uint8_t* table = meta.host_table;
  const int32_t eos = meta.eos_id;
  const uint64_t m0 = static_cast<uint64_t>(meta.mult[0]);
  const uint64_t m1 = static_cast<uint64_t>(meta.mult[1]);
  const uint64_t m2 = static_cast<uint64_t>(meta.mult[2]);
  const bool is_ple4 = meta.is_ple4;

  for (int t = 0; t < T; ++t) {
    const int32_t c0 = ids[t];
    int32_t c1 = (t >= 1) ? ids[t - 1] : ple_ctx2[1];
    int32_t c2 = (t >= 2) ? ids[t - 2] : ((t == 1) ? ple_ctx2[1] : ple_ctx2[0]);
    if (c1 == eos) {
      c1 = eos;
      c2 = eos;
    } else if (c2 == eos) {
      c2 = eos;
    }

    const uint64_t base_mix =
        (static_cast<uint64_t>(static_cast<uint32_t>(c0)) * m0) ^
        (static_cast<uint64_t>(static_cast<uint32_t>(c1)) * m1);
    const uint64_t mix_tri = base_mix ^ (static_cast<uint64_t>(static_cast<uint32_t>(c2)) * m2);

    float* out_t = dst_ple_emb_mapped + static_cast<size_t>(t) * static_cast<size_t>(kPleEmbDim);

    for (int h = 0; h < kPleTables; ++h) {
      const uint64_t mixed = (h < 8) ? base_mix : mix_tri;
      const uint64_t vsz = (meta.vsizes[h] > 0) ? static_cast<uint64_t>(meta.vsizes[h]) : 0ull;
      const uint64_t row =
          (vsz > 0ull) ? ((mixed % vsz) + static_cast<uint64_t>(meta.offsets[h])) : meta.total_rows;
      float* dst = out_t + static_cast<size_t>(h) * static_cast<size_t>(kPleDim);

      if (!table || row >= meta.total_rows) {
        std::memset(dst, 0, static_cast<size_t>(kPleDim) * sizeof(float));
        continue;
      }

      if (!is_ple4) {
        const uint8_t* src = table + static_cast<size_t>(row) * static_cast<size_t>(kPleDim);
        for (int d = 0; d < kPleDim; ++d) {
          dst[d] = meta.e4m3_lut[src[d]];
        }
      } else {
        const uint8_t* rec = table + static_cast<size_t>(row) * kPle4RowBytes;
        const uint16_t s16 = static_cast<uint16_t>(rec[0]) | (static_cast<uint16_t>(rec[1]) << 8);
        const float sc = q4_vk_f16_to_f32(s16);
        for (int j = 0; j < 64; ++j) {
          const uint8_t qb = rec[2 + j];
          dst[2 * j + 0] = static_cast<float>(static_cast<int>(qb & 0x0Fu) - 8) * sc;
          dst[2 * j + 1] = static_cast<float>(static_cast<int>(qb >> 4) - 8) * sc;
        }
      }
    }
  }

  if (update_ctx2) {
    if (T >= 2) {
      ple_ctx2[0] = ids[T - 2];
      ple_ctx2[1] = ids[T - 1];
    } else {
      ple_ctx2[0] = ple_ctx2[1];
      ple_ctx2[1] = ids[0];
    }
  }
}

// ---- 4-Stream Hyper-Connections (HC) ------------------------------------------------------------------------------

void q4_vk_hc_norm(
    yskn_vk::rt::CommandBatch& cb, yskn_vk::rt::PipelineSet& ps,
    const VkBufSlice& H, const VkBufSlice& w_norm_1p,
    const VkBufSlice& Hn, const VkBufSlice& Hn_qx_opt, const VkBufSlice& Hn_xsc_opt,
    int T, int H_dim, int hc, float eps) {
  if (T <= 0) return;
  if ((H_dim & 31) != 0 || H_dim <= 0 || hc <= 0) {
    throw std::invalid_argument("q4_vk_hc_norm: H_dim must be positive multiple of 32 and hc > 0");
  }
  const bool do_q8 = Hn_qx_opt.valid() && Hn_xsc_opt.valid();
  const auto& pipe = ps.embedded("shaders/hc_ple/hc_norm", 5, sizeof(HcNormPush));
  HcNormPush pc{
      static_cast<uint32_t>(H_dim),
      static_cast<uint32_t>(hc),
      eps,
      do_q8 ? 1u : 0u,
  };
  cb.dispatch(
      pipe,
      {H.view(), w_norm_1p.view(), Hn.view(),
       do_q8 ? Hn_qx_opt.view() : Hn.view(),
       do_q8 ? Hn_xsc_opt.view() : Hn.view()},
      &pc, sizeof(pc),
      static_cast<uint32_t>(hc), static_cast<uint32_t>(T), 1u);
  cb.barrier_compute_to_compute();
}

void q4_vk_hc_down_inj_act(
    yskn_vk::rt::CommandBatch& cb, yskn_vk::rt::PipelineSet& ps,
    const Q4VkWeight& down_w, const Q4VkWeight* inj_bf16_opt,
    const VkBufSlice& Hn, const VkBufSlice& Hn_qx_opt, const VkBufSlice& Hn_xsc_opt,
    const VkBufSlice& lo_out, const VkBufSlice& inj_out_opt, int T, Q4VkScratch& sc) {
  if (T <= 0) return;
  const bool has_inj = (inj_bf16_opt != nullptr) && inj_bf16_opt->valid() && inj_out_opt.valid();
  if (has_inj && inj_bf16_opt->dtype != yskn_q4::DT_BF16) {
    throw std::runtime_error("q4_vk_hc_down_inj_act: inj weight must be DT_BF16");
  }
  const uint32_t rows_down = static_cast<uint32_t>(down_w.rows);
  const uint32_t rows_inj = has_inj ? static_cast<uint32_t>(inj_bf16_opt->rows) : 0u;
  const uint32_t cols = static_cast<uint32_t>(down_w.cols);
  const uint32_t gx = rows_down + rows_inj;

  HcDownInjPush pc{rows_down, rows_inj, cols, has_inj ? 1u : 0u};

  if (down_w.dtype == yskn_q4::DT_Q8_32) {
    VkBufSlice qx_use = Hn_qx_opt;
    VkBufSlice xsc_use = Hn_xsc_opt;
    if (!qx_use.valid() || !xsc_use.valid()) {
      qx_use = sc.Hn_qx.valid() ? sc.Hn_qx : sc.q8_qx;
      xsc_use = sc.Hn_xsc.valid() ? sc.Hn_xsc : sc.q8_xsc;
      if (!qx_use.valid() || !xsc_use.valid()) {
        throw std::runtime_error("q4_vk_hc_down_inj_act: missing Q8 scratch for un-quantized Hn");
      }
      const auto& qpipe = ps.embedded("shaders/hc_ple/hc_quant_q8", 3, sizeof(HcQuantQ8Push));
      HcQuantQ8Push qpc{cols};
      const uint32_t qgx = ((cols >> 2u) + 255u) / 256u;
      cb.dispatch(qpipe, {Hn.view(), qx_use.view(), xsc_use.view()}, &qpc, sizeof(qpc),
                  qgx, static_cast<uint32_t>(T), 1u);
      cb.barrier_compute_to_compute();
    }
    const auto& pipe = ps.embedded("shaders/hc_ple/hc_down_inj_q8", 8, sizeof(HcDownInjPush));
    cb.dispatch(
        pipe,
        {down_w.data.view(), down_w.scale.view(),
         has_inj ? inj_bf16_opt->data.view() : down_w.data.view(),
         Hn.view(), qx_use.view(), xsc_use.view(),
         lo_out.view(),
         has_inj ? inj_out_opt.view() : lo_out.view()},
        &pc, sizeof(pc),
        gx, static_cast<uint32_t>(T), 1u);
    cb.barrier_compute_to_compute();
  } else if (down_w.dtype == yskn_q4::DT_BF16) {
    const auto& pipe = ps.embedded("shaders/hc_ple/hc_down_inj_bf16", 5, sizeof(HcDownInjPush));
    cb.dispatch(
        pipe,
        {down_w.data.view(),
         has_inj ? inj_bf16_opt->data.view() : down_w.data.view(),
         Hn.view(),
         lo_out.view(),
         has_inj ? inj_out_opt.view() : lo_out.view()},
        &pc, sizeof(pc),
        gx, static_cast<uint32_t>(T), 1u);
    cb.barrier_compute_to_compute();
  } else {
    throw std::runtime_error("q4_vk_hc_down_inj_act: unsupported down_w dtype=" +
                             std::to_string(down_w.dtype));
  }
}

void q4_vk_hc_up_mix_mean(
    yskn_vk::rt::CommandBatch& cb, yskn_vk::rt::PipelineSet& ps,
    const Q4VkWeight& up_w, const VkBufSlice& Hn, const VkBufSlice& lo256,
    const VkBufSlice& x_out, int T, Q4VkScratch& /*sc*/) {
  if (T <= 0) return;
  if (up_w.cols != kHcLowRank || (up_w.rows % kHc) != 0) {
    throw std::invalid_argument("q4_vk_hc_up_mix_mean: expected up_w shape [4*H, 256]");
  }
  const uint32_t H_dim = static_cast<uint32_t>(up_w.rows / kHc);
  if ((H_dim & 3u) != 0u) {
    throw std::invalid_argument("q4_vk_hc_up_mix_mean: H_dim must be multiple of 4");
  }
  const uint32_t gx = H_dim / 4u;
  HcUpMixPush pc{H_dim};

  if (up_w.dtype == yskn_q4::DT_Q8_32) {
    const auto& pipe = ps.embedded("shaders/hc_ple/hc_up_mix_q8", 5, sizeof(HcUpMixPush));
    cb.dispatch(
        pipe,
        {up_w.data.view(), up_w.scale.view(), Hn.view(), lo256.view(), x_out.view()},
        &pc, sizeof(pc),
        gx, static_cast<uint32_t>(T), 1u);
    cb.barrier_compute_to_compute();
  } else if (up_w.dtype == yskn_q4::DT_BF16) {
    const auto& pipe = ps.embedded("shaders/hc_ple/hc_up_mix_bf16", 4, sizeof(HcUpMixPush));
    cb.dispatch(
        pipe,
        {up_w.data.view(), Hn.view(), lo256.view(), x_out.view()},
        &pc, sizeof(pc),
        gx, static_cast<uint32_t>(T), 1u);
    cb.barrier_compute_to_compute();
  } else {
    throw std::runtime_error("q4_vk_hc_up_mix_mean: unsupported up_w dtype=" +
                             std::to_string(up_w.dtype));
  }
}

void q4_vk_hc_combine_norm(
    yskn_vk::rt::CommandBatch& cb, yskn_vk::rt::PipelineSet& ps,
    const VkBufSlice& H_inout, const VkBufSlice& y, const VkBufSlice& inj4,
    const VkBufSlice& next_norm_1p_opt, const VkBufSlice& Hn_next_opt,
    const VkBufSlice& Hn_qx_next_opt, const VkBufSlice& Hn_xsc_next_opt,
    int T, int H_dim, int hc, float eps) {
  if (T <= 0) return;
  if ((H_dim & 31) != 0 || H_dim <= 0 || hc <= 0) {
    throw std::invalid_argument("q4_vk_hc_combine_norm: H_dim must be positive multiple of 32 and hc > 0");
  }
  const bool do_norm = next_norm_1p_opt.valid() && Hn_next_opt.valid();
  const bool do_q8 = do_norm && Hn_qx_next_opt.valid() && Hn_xsc_next_opt.valid();
  const auto& pipe = ps.embedded("shaders/hc_ple/hc_combine_norm", 7, sizeof(HcCombineNormPush));
  HcCombineNormPush pc{
      static_cast<uint32_t>(H_dim),
      static_cast<uint32_t>(hc),
      eps,
      do_norm ? 1u : 0u,
      do_q8 ? 1u : 0u,
  };
  const yskn_vk::rt::View v_norm = do_norm ? next_norm_1p_opt.view() : y.view();
  const yskn_vk::rt::View v_hn = do_norm ? Hn_next_opt.view() : H_inout.view();
  const yskn_vk::rt::View v_qx = do_q8 ? Hn_qx_next_opt.view() : v_hn;
  const yskn_vk::rt::View v_xsc = do_q8 ? Hn_xsc_next_opt.view() : v_hn;
  cb.dispatch(
      pipe,
      {H_inout.view(), y.view(), inj4.view(), v_norm, v_hn, v_qx, v_xsc},
      &pc, sizeof(pc),
      static_cast<uint32_t>(hc), static_cast<uint32_t>(T), 1u);
  cb.barrier_compute_to_compute();
}

void q4_vk_stream_mean(
    yskn_vk::rt::CommandBatch& cb, yskn_vk::rt::PipelineSet& ps,
    const VkBufSlice& H, const VkBufSlice& out_2048, int T) {
  if (T <= 0) return;
  const auto& pipe = ps.embedded("shaders/hc_ple/stream_mean", 2, sizeof(StreamMeanPush));
  StreamMeanPush pc{static_cast<uint32_t>(T)};
  cb.dispatch(pipe, {H.view(), out_2048.view()}, &pc, sizeof(pc), 2u, static_cast<uint32_t>(T), 1u);
  cb.barrier_compute_to_compute();
}

// ---- Layer-1 PLE Gate + Dilated Depthwise Conv1d + Verify Commit --------------------------------------------------

void q4_vk_ple_gate_conv(
    yskn_vk::rt::CommandBatch& cb, yskn_vk::rt::PipelineSet& ps,
    const VkBufSlice& H_inout, const VkBufSlice& ple_key, const VkBufSlice& ple_val,
    const VkBufSlice& norm_key_1p, const VkBufSlice& norm_query_1p, const VkBufSlice& norm_conv_1p,
    const VkBufSlice& conv_w, const VkBufSlice& conv_state,
    const VkBufSlice& gv_buf, const VkBufSlice& gvn_buf,
    int T, float eps, bool write_state) {
  if (T <= 0) return;
  const auto& p_gate = ps.embedded("shaders/hc_ple/ple_gate_norm", 8, sizeof(PleGateNormPush));
  PleGateNormPush pc_gate{eps};
  cb.dispatch(
      p_gate,
      {H_inout.view(), ple_key.view(), ple_val.view(),
       norm_key_1p.view(), norm_query_1p.view(), norm_conv_1p.view(),
       gv_buf.view(), gvn_buf.view()},
      &pc_gate, sizeof(pc_gate),
      4u, static_cast<uint32_t>(T), 1u);
  cb.barrier_compute_to_compute();

  const auto& p_conv = ps.embedded("shaders/hc_ple/ple_dilated_conv", 5, sizeof(PleDilatedConvPush));
  PleDilatedConvPush pc_conv{static_cast<uint32_t>(T), write_state ? 1u : 0u};
  cb.dispatch(
      p_conv,
      {H_inout.view(), gv_buf.view(), gvn_buf.view(), conv_w.view(), conv_state.view()},
      &pc_conv, sizeof(pc_conv),
      32u, 1u, 1u);
  cb.barrier_compute_to_compute();
}

void q4_vk_ple_commit_conv(
    yskn_vk::rt::CommandBatch& cb, yskn_vk::rt::PipelineSet& ps,
    const VkBufSlice& conv_state, const VkBufSlice& gvn_8, int n_commit) {
  if (n_commit <= 0) return;
  const auto& pipe = ps.embedded("shaders/hc_ple/ple_commit_conv", 2, sizeof(PleCommitConvPush));
  PleCommitConvPush pc{static_cast<uint32_t>(n_commit)};
  cb.dispatch(pipe, {conv_state.view(), gvn_8.view()}, &pc, sizeof(pc), 32u, 1u, 1u);
  cb.barrier_compute_to_compute();
}

}  // namespace yskn_q4_vk
