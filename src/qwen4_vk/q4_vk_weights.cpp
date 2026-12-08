// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
#include "q4_vk_weights.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace yskn_q4_vk {
namespace {

using PreloadMap = std::unordered_map<std::string, VkBufSlice>;

inline VkDeviceSize aligned_alloc_bytes(size_t raw_bytes) {
  const size_t min_sz = std::max<size_t>(raw_bytes, 16u);
  return static_cast<VkDeviceSize>((min_sz + 15u) & ~size_t(15u));
}

VkBufSlice alloc_and_upload(yskn_vk::rt::Arena& arena, yskn_vk::rt::Transfer& xfer,
                            const void* src, size_t bytes) {
  VkBufSlice sl = arena.alloc(aligned_alloc_bytes(bytes));
  if (bytes > 0) {
    xfer.upload(sl.sub(0, bytes), src, bytes);
  }
  return sl;
}

VkBufSlice lookup_preloaded(const PreloadMap& preloaded, const std::string& name) {
  auto it = preloaded.find(name);
  if (it == preloaded.end()) {
    throw std::runtime_error("Missing preloaded YQK4 tensor: " + name);
  }
  return it->second;
}

struct PreloadItem {
  std::string name;
  uint64_t file_offset = 0;
  size_t src_bytes = 0;
  size_t gpu_bytes = 0;
  bool is_lno_tau = false;
  float gamma = 1.0f;
  VkBufSlice slice{};
};

// Two-phase zero-fragmentation YQK4 weight loader:
//   Phase 1: Allocate all GPU tensors in descending size order so tensors >= 64 MiB
//            get exact-sized dedicated VkDeviceMemory pages (0 B waste) and smaller
//            tensors pack tightly into 64 MiB arena pages (< 0.3% total slack).
//   Phase 2: Upload in ascending file-offset order to maximize sequential NVMe/page-cache throughput.
PreloadMap preload_yqk4_weights(yskn_vk::rt::Arena& wa, yskn_vk::rt::Transfer& xfer,
                                const yskn_q4::Yqk4Container& c, const float lnord_gamma[3]) {
  std::vector<PreloadItem> items;
  items.reserve(c.map.size());

  for (const auto& [name, e] : c.map) {
    if (name.size() >= 7 && name.compare(name.size() - 7, 7, ".meta_k") == 0) continue;
    if (name.size() >= 8 && name.compare(name.size() - 8, 8, ".eid_off") == 0) continue;
    if (name.size() >= 6 && name.compare(name.size() - 6, 6, ".eid_k") == 0) continue;
    if (name.rfind("lnord.gamma_k", 0) == 0) continue;

    PreloadItem it;
    it.name = name;
    it.file_offset = e.offset;
    it.src_bytes = static_cast<size_t>(e.bytes);
    it.gpu_bytes = it.src_bytes;

    if (name.size() > 3 && name.compare(name.size() - 3, 3, ".sc") == 0) {
      const std::string lno_name = name.substr(0, name.size() - 3) + ".lno";
      if (c.has(lno_name)) {
        const int k = yskn_q4::lnord_k_from_dtype(c.entry(lno_name).dtype);
        const int ki = q4_vk_lnord_k_idx(k);
        it.is_lno_tau = true;
        it.gamma = lnord_gamma[ki];
        it.gpu_bytes = (it.src_bytes / sizeof(uint16_t)) * sizeof(float);
      }
    }
    items.push_back(std::move(it));
  }

  // Phase 1: descending-size allocation -> zero fragmentation across 485/256/128 MiB + small tensors
  std::sort(items.begin(), items.end(), [](const PreloadItem& a, const PreloadItem& b) {
    const VkDeviceSize sa = aligned_alloc_bytes(a.gpu_bytes);
    const VkDeviceSize sb = aligned_alloc_bytes(b.gpu_bytes);
    if (sa != sb) return sa > sb;
    return a.file_offset < b.file_offset;
  });
  for (auto& it : items) {
    it.slice = wa.alloc(aligned_alloc_bytes(it.gpu_bytes));
  }

  // Phase 2: ascending file-offset upload -> sequential I/O throughput
  std::sort(items.begin(), items.end(), [](const PreloadItem& a, const PreloadItem& b) {
    return a.file_offset < b.file_offset;
  });
  std::vector<float> tau_buf;
  PreloadMap out;
  out.reserve(items.size() * 2u);
  for (const auto& it : items) {
    if (it.is_lno_tau) {
      const size_t count = it.src_bytes / sizeof(uint16_t);
      const auto* src_u16 = reinterpret_cast<const uint16_t*>(c.ptr(it.name));
      tau_buf.resize(count);
      for (size_t i = 0; i < count; ++i) {
        tau_buf[i] = q4_vk_f16_to_f32(src_u16[i]) * it.gamma;
      }
      if (it.gpu_bytes > 0) {
        xfer.upload(it.slice.sub(0, it.gpu_bytes), tau_buf.data(), it.gpu_bytes);
      }
    } else if (it.src_bytes > 0) {
      xfer.upload(it.slice.sub(0, it.src_bytes), c.ptr(it.name), it.src_bytes);
    }
    out.emplace(it.name, it.slice);
  }
  return out;
}

Q4VkWeight bind_linear_weight(Q4VkModelWeights& m, yskn_vk::rt::Transfer& xfer,
                              const yskn_q4::Yqk4Container& c, const PreloadMap& preloaded,
                              const std::string& name, bool has_rot_out) {
  Q4VkWeight w{};

  if (c.has(name)) {
    const auto& e = c.entry(name);
    w.dtype = e.dtype;
    w.rows = e.shape.at(0);
    w.cols = e.shape.at(1);
    if (w.dtype == yskn_q4::DT_BF16 &&
        e.bytes != static_cast<uint64_t>(w.rows) * static_cast<uint64_t>(w.cols) * sizeof(uint16_t)) {
      throw std::runtime_error("Invalid BF16 byte size for linear weight: " + name);
    }
    w.data = lookup_preloaded(preloaded, name);
  } else if (c.has(name + ".q")) {
    const auto& eq = c.entry(name + ".q");
    w.dtype = yskn_q4::DT_Q8_32;
    w.rows = eq.shape.at(0);
    w.cols = eq.shape.at(1);
    w.data = lookup_preloaded(preloaded, name + ".q");
    w.scale = lookup_preloaded(preloaded, name + ".s");
  } else if (c.has(name + ".row")) {
    const auto& er = c.entry(name + ".row");
    const uint8_t k = *c.ptr(name + ".meta_k");
    const int ki = q4_vk_lnord_k_idx(static_cast<int>(k));
    if (!m.lnord_lut_f16[ki].valid()) {
      throw std::runtime_error("Missing lnord.lut_k" + std::to_string(k) + " for " + name);
    }
    w.dtype = yskn_q4::DT_LNORD_ROW;
    w.rows = er.shape.at(0);
    w.cols = er.shape.at(1);
    w.lnord_k = static_cast<int>(k);
    w.data = lookup_preloaded(preloaded, name + ".row");
    w.scale = lookup_preloaded(preloaded, name + ".sc");
    w.lut_f16 = m.lnord_lut_f16[ki];
    w.sg_in = q4_vk_get_lnord_sign(m, xfer, w.cols, 0);
    m.cfg.has_lnord = true;
  } else if (c.has(name + ".lno")) {
    const auto& el = c.entry(name + ".lno");
    const int k = yskn_q4::lnord_k_from_dtype(el.dtype);
    const int ki = q4_vk_lnord_k_idx(k);
    if (!m.lnord_lut8[ki].valid()) {
      throw std::runtime_error("Missing lnord.lut8_k" + std::to_string(k) + " for " + name);
    }
    w.dtype = el.dtype;
    w.rows = el.shape.at(0);
    w.cols = el.shape.at(1);
    w.lnord_k = k;
    w.data = lookup_preloaded(preloaded, name + ".lno");
    w.scale = lookup_preloaded(preloaded, name + ".sc");
    w.lut8 = m.lnord_lut8[ki];
    w.sg_in = q4_vk_get_lnord_sign(m, xfer, w.cols, 0);
    if (has_rot_out) {
      w.sg_out = q4_vk_get_lnord_sign(m, xfer, w.rows, w.cols);
    }
    m.cfg.has_lnord = true;
  } else {
    throw std::runtime_error("Missing or unsupported linear weight in YQK4 container: " + name);
  }
  return w;
}

void alloc_qsa_kv_payload(yskn_vk::rt::Arena& sa, bool use_rotg4, int max_ctx,
                          VkBufSlice& k_bf16, VkBufSlice& v_bf16, Q4VkRotG4Layer& rotg4) {
  if (!use_rotg4) {
    const size_t kv_bytes = static_cast<size_t>(kQsaKvHeads) * static_cast<size_t>(max_ctx) *
                            static_cast<size_t>(kQsaHeadDim) * sizeof(uint16_t);
    k_bf16 = sa.alloc(aligned_alloc_bytes(kv_bytes));
    v_bf16 = sa.alloc(aligned_alloc_bytes(kv_bytes));
    rotg4 = Q4VkRotG4Layer{};
  } else {
    rotg4.enabled = true;
    rotg4.max_ctx = max_ctx;
    const size_t pay_bytes = static_cast<size_t>(kQsaKvHeads) * static_cast<size_t>(max_ctx) * 128u;
    rotg4.kp = sa.alloc(aligned_alloc_bytes(pay_bytes));
    rotg4.vp = sa.alloc(aligned_alloc_bytes(pay_bytes));
  }
}

void alloc_qsa_kv_meta(yskn_vk::rt::Arena& sa, bool use_rotg4, int max_ctx, int max_groups,
                       Q4VkRotG4Layer& rotg4, VkBufSlice& idx_kp_fp8, VkBufSlice& idx_kp_sc,
                       VkBufSlice& idx_tail_k, VkBufSlice& idx_tail_pos0, VkBufSlice& idx_tail_len) {
  if (use_rotg4) {
    const size_t scl_bytes = static_cast<size_t>(kQsaKvHeads) * static_cast<size_t>(max_ctx) * sizeof(uint64_t);
    const size_t sink_bytes = static_cast<size_t>(kQsaKvHeads) * static_cast<size_t>(kRotG4Sinks) *
                              static_cast<size_t>(kQsaHeadDim) * sizeof(uint16_t);
    const size_t ring_bytes = static_cast<size_t>(kQsaKvHeads) * static_cast<size_t>(kRotG4Ring) *
                              static_cast<size_t>(kQsaHeadDim) * sizeof(uint16_t);
    const size_t rtag_bytes = static_cast<size_t>(kRotG4Ring) * sizeof(int32_t);
    rotg4.ks = sa.alloc(aligned_alloc_bytes(scl_bytes));
    rotg4.vs = sa.alloc(aligned_alloc_bytes(scl_bytes));
    rotg4.ksink = sa.alloc(aligned_alloc_bytes(sink_bytes));
    rotg4.vsink = sa.alloc(aligned_alloc_bytes(sink_bytes));
    rotg4.kring = sa.alloc(aligned_alloc_bytes(ring_bytes));
    rotg4.vring = sa.alloc(aligned_alloc_bytes(ring_bytes));
    rotg4.rtag = sa.alloc(aligned_alloc_bytes(rtag_bytes));
  }
  idx_kp_fp8 = sa.alloc(aligned_alloc_bytes(static_cast<size_t>(max_groups) * 128u));
  idx_kp_sc = sa.alloc(aligned_alloc_bytes(static_cast<size_t>(max_groups) * sizeof(float)));
  idx_tail_k = sa.alloc(aligned_alloc_bytes(128u * sizeof(float)));
  idx_tail_pos0 = sa.alloc(aligned_alloc_bytes(sizeof(int32_t)));
  idx_tail_len = sa.alloc(aligned_alloc_bytes(sizeof(int32_t)));
}

}  // namespace

uint64_t q4_vk_model_arena_bytes(const Q4VkModelWeights& m) noexcept {
  uint64_t total = 0;
  if (m.weight_arena) total += m.weight_arena->alloc_bytes();
  if (m.state_arena) total += m.state_arena->alloc_bytes();
  if (m.scratch_arena) total += m.scratch_arena->alloc_bytes();
  if (m.verify_arena) total += m.verify_arena->alloc_bytes();
  if (m.host_arena) total += m.host_arena->alloc_bytes();
  return total;
}

VkBufSlice q4_vk_get_lnord_sign(Q4VkModelWeights& m, yskn_vk::rt::Transfer& xfer, int n, int offset) {
  const auto key = std::make_pair(n, offset);
  auto it = m.lnord_signs.find(key);
  if (it != m.lnord_signs.end()) return it->second;
  const auto host_sg = q4_vk_mulberry32_signs(n, offset, m.cfg.lnord_sign_seed);
  VkBufSlice sl = alloc_and_upload(*m.weight_arena, xfer, host_sg.data(), host_sg.size());
  m.lnord_signs.emplace(key, sl);
  return sl;
}

void q4_vk_load_model(
    yskn_vk::rt::Context& ctx, yskn_vk::rt::Transfer& xfer,
    const std::string& yq4_path, int max_ctx, bool use_rotg4,
    int extra_loop_passes, int loop_core_start, int loop_core_end,
    Q4VkModelWeights& out) {
  if (max_ctx <= 0 || max_ctx > YSKN_Q4_MAX_NATIVE_CTX) {
    throw std::runtime_error("Invalid max_ctx: " + std::to_string(max_ctx));
  }

  out = Q4VkModelWeights{};
  out.cfg.max_ctx = max_ctx;
  out.cfg.use_rotg4 = use_rotg4;

  yskn_q4::Yqk4Container c;
  c.open(yq4_path);

  out.cfg.H = c.meta.at("hidden_size").get<int>();
  out.cfg.L = c.meta.at("num_layers").get<int>();
  out.cfg.V = c.meta.at("vocab_size").get<int>();
  out.cfg.hc = c.meta.at("hc_count").get<int>();
  out.cfg.hc_lr = c.meta.at("hc_lowrank").get<int>();
  out.cfg.eps = c.meta.at("rms_norm_eps").get<float>();
  out.cfg.rope_theta = c.meta.at("rope_theta").get<float>();
  out.cfg.ple_layer_idx = c.meta.at("ple_layer").get<int>();
  out.cfg.layer_types = c.meta.at("layer_types").get<std::vector<int>>();
  if (static_cast<int>(out.cfg.layer_types.size()) != out.cfg.L) {
    throw std::runtime_error("YQK4 layer_types length does not match num_layers");
  }

  if (c.meta.contains("lnord") && c.meta["lnord"].is_object()) {
    const auto& lm = c.meta["lnord"];
    out.cfg.lnord_sign_seed = lm.value("sign_seed", 7u);
    out.cfg.lnord_sh_gu_contig = (lm.value("sh_gu_layout", std::string("")) == "contiguous_gate_up");
  }

  // Weight/state/scratch arenas use 64 MiB pages. Tensors >= 64 MiB (embed.q, lm_head.q,
  // MoE w13/w2.lno) receive exact-sized dedicated pages via descending-size preallocation (0 B waste),
  // while smaller tensors pack tightly into 64 MiB pages (< 0.3% fragmentation).
  out.weight_arena = std::make_unique<yskn_vk::rt::Arena>(
      ctx, 64ull << 20, "q4_vk_weights", yskn_vk::rt::MemKind::Device);
  out.state_arena = std::make_unique<yskn_vk::rt::Arena>(
      ctx, 64ull << 20, "q4_vk_states", yskn_vk::rt::MemKind::Device);
  out.host_arena = std::make_unique<yskn_vk::rt::Arena>(
      ctx, 4ull << 20, "q4_vk_host_coherent", yskn_vk::rt::MemKind::HostCoherent);

  // Read host-side LNORD gamma scalars first so `.lno` scales convert to FP32 `tau` during preload.
  const int ks[3] = {4, 6, 8};
  for (int ki = 0; ki < 3; ++ki) {
    const std::string ks_str = std::to_string(ks[ki]);
    if (c.has("lnord.gamma_k" + ks_str)) {
      std::memcpy(&out.lnord_gamma[ki], c.ptr("lnord.gamma_k" + ks_str), sizeof(float));
    }
  }

  // Zero-fragmentation descending-size allocate + sequential-offset upload of all YQK4 tensors
  const PreloadMap preloaded = preload_yqk4_weights(*out.weight_arena, xfer, c, out.lnord_gamma);

  // Global shared LNORD LUTs (idx 0=K4, 1=K6, 2=K8)
  for (int ki = 0; ki < 3; ++ki) {
    const std::string ks_str = std::to_string(ks[ki]);
    if (c.has("lnord.lut_k" + ks_str)) {
      out.lnord_lut_f16[ki] = lookup_preloaded(preloaded, "lnord.lut_k" + ks_str);
      out.cfg.has_lnord = true;
    }
    if (c.has("lnord.lut8_k" + ks_str)) {
      out.lnord_lut8[ki] = lookup_preloaded(preloaded, "lnord.lut8_k" + ks_str);
      out.cfg.has_lnord = true;
    }
  }

  out.embed = bind_linear_weight(out, xfer, c, preloaded, "embed", /*has_rot_out=*/false);
  out.lm_head = bind_linear_weight(out, xfer, c, preloaded, "lm_head", /*has_rot_out=*/false);
  out.final_hc_norm = lookup_preloaded(preloaded, "final_hc.norm");
  out.final_hc_down = bind_linear_weight(out, xfer, c, preloaded, "final_hc.down", /*has_rot_out=*/false);
  out.final_hc_up = bind_linear_weight(out, xfer, c, preloaded, "final_hc.up", /*has_rot_out=*/false);
  out.cfg.hc_is_q8 = (out.final_hc_down.dtype == yskn_q4::DT_Q8_32);

  out.cfg.n_gdn_base = 0;
  out.cfg.n_qsa_base = 0;
  for (int i = 0; i < out.cfg.L; ++i) {
    if (out.cfg.layer_types[static_cast<size_t>(i)] == 1) ++out.cfg.n_qsa_base;
    else ++out.cfg.n_gdn_base;
  }

  const int n_extra = std::max(0, extra_loop_passes);
  int core_gdn = 0, core_qsa = 0;
  if (n_extra > 0) {
    if (loop_core_start < 0 || loop_core_end > out.cfg.L || loop_core_start >= loop_core_end) {
      throw std::runtime_error("Invalid loop core range [" + std::to_string(loop_core_start) + ", " +
                               std::to_string(loop_core_end) + ")");
    }
    if (out.cfg.ple_layer_idx >= loop_core_start && out.cfg.ple_layer_idx < loop_core_end) {
      throw std::runtime_error("PLE layer cannot lie inside looped core range");
    }
    for (int i = loop_core_start; i < loop_core_end; ++i) {
      if (out.cfg.layer_types[static_cast<size_t>(i)] == 1) ++core_qsa;
      else ++core_gdn;
    }
  }
  out.cfg.n_gdn_total = out.cfg.n_gdn_base + n_extra * core_gdn;
  out.cfg.n_qsa_total = out.cfg.n_qsa_base + n_extra * core_qsa;

  // Contiguous GDN recurrent state pools (60 MiB + 3 MiB pack tightly into 1 x 64 MiB page)
  const size_t gdn_S_layer_bytes = static_cast<size_t>(kGdnVHeads) * kGdnHeadDim * kGdnHeadDim * sizeof(float);
  const size_t gdn_conv_layer_bytes = static_cast<size_t>(kGdnConvCh) * kGdnConvStateCols * sizeof(float);
  out.gdn_S_pool = out.state_arena->alloc(
      aligned_alloc_bytes(static_cast<size_t>(out.cfg.n_gdn_total) * gdn_S_layer_bytes));
  out.gdn_conv_pool = out.state_arena->alloc(
      aligned_alloc_bytes(static_cast<size_t>(out.cfg.n_gdn_total) * gdn_conv_layer_bytes));

  out.layers.resize(static_cast<size_t>(out.cfg.L));
  const int max_groups = (max_ctx + 3) / 4;
  int gi = 0, qi = 0;

  // Bind layer weights + allocate large QSA KV payload buffers first (zero 64 MiB page slack)
  for (int i = 0; i < out.cfg.L; ++i) {
    auto& lw = out.layers[static_cast<size_t>(i)];
    const std::string p = "L" + std::to_string(i) + ".";
    lw.is_qsa = (out.cfg.layer_types[static_cast<size_t>(i)] == 1);
    lw.has_ple = (i == out.cfg.ple_layer_idx);
    if (lw.is_qsa) lw.qsa_idx = qi++;
    else lw.gdn_idx = gi++;

    lw.attn_hc_norm = lookup_preloaded(preloaded, p + "attn_hc.norm");
    lw.attn_hc_down = bind_linear_weight(out, xfer, c, preloaded, p + "attn_hc.down", false);
    lw.attn_hc_inj = bind_linear_weight(out, xfer, c, preloaded, p + "attn_hc.inj", false);
    lw.attn_hc_up = bind_linear_weight(out, xfer, c, preloaded, p + "attn_hc.up", false);

    lw.mlp_hc_norm = lookup_preloaded(preloaded, p + "mlp_hc.norm");
    lw.mlp_hc_down = bind_linear_weight(out, xfer, c, preloaded, p + "mlp_hc.down", false);
    lw.mlp_hc_inj = bind_linear_weight(out, xfer, c, preloaded, p + "mlp_hc.inj", false);
    lw.mlp_hc_up = bind_linear_weight(out, xfer, c, preloaded, p + "mlp_hc.up", false);

    if (lw.has_ple) {
      lw.ple_key = bind_linear_weight(out, xfer, c, preloaded, p + "ple.key_proj", /*has_rot_out=*/true);
      lw.ple_val = bind_linear_weight(out, xfer, c, preloaded, p + "ple.val_proj", /*has_rot_out=*/true);
      lw.ple_norm_key = lookup_preloaded(preloaded, p + "ple.norm_key");
      lw.ple_norm_query = lookup_preloaded(preloaded, p + "ple.norm_query");
      lw.ple_norm_conv = lookup_preloaded(preloaded, p + "ple.norm_conv");
      lw.ple_conv1d = lookup_preloaded(preloaded, p + "ple.conv1d");
    }

    if (!lw.is_qsa) {
      lw.gdn_qkvz = bind_linear_weight(out, xfer, c, preloaded, p + "gdn.qkvz", /*has_rot_out=*/true);
      lw.gdn_ab = bind_linear_weight(out, xfer, c, preloaded, p + "gdn.ab", false);
      lw.gdn_out = bind_linear_weight(out, xfer, c, preloaded, p + "gdn.out", /*has_rot_out=*/true);
      lw.gdn_conv1d = lookup_preloaded(preloaded, p + "gdn.conv1d");
      lw.gdn_A_log = lookup_preloaded(preloaded, p + "gdn.A_log");
      lw.gdn_dt_bias = lookup_preloaded(preloaded, p + "gdn.dt_bias");
      lw.gdn_norm = lookup_preloaded(preloaded, p + "gdn.norm");
      lw.gdn_conv_st = out.gdn_conv_pool.sub(
          static_cast<VkDeviceSize>(lw.gdn_idx) * gdn_conv_layer_bytes, gdn_conv_layer_bytes);
      lw.gdn_S = out.gdn_S_pool.sub(
          static_cast<VkDeviceSize>(lw.gdn_idx) * gdn_S_layer_bytes, gdn_S_layer_bytes);
    } else {
      const bool has_unified = c.has(p + "qsa.qkv_idx") || c.has(p + "qsa.qkv_idx.q") ||
                               c.has(p + "qsa.qkv_idx.lno");
      if (has_unified) {
        lw.qsa_split_qkv = false;
        lw.qsa_qkv_idx = bind_linear_weight(out, xfer, c, preloaded, p + "qsa.qkv_idx", false);
      } else {
        lw.qsa_split_qkv = true;
        out.cfg.qsa_has_split = true;
        lw.qsa_qkv = bind_linear_weight(out, xfer, c, preloaded, p + "qsa.qkv", /*has_rot_out=*/true);
        lw.qsa_idx_qk = bind_linear_weight(out, xfer, c, preloaded, p + "qsa.idx_qk", false);
      }
      lw.qsa_o = bind_linear_weight(out, xfer, c, preloaded, p + "qsa.o", /*has_rot_out=*/true);
      lw.qsa_q_norm = lookup_preloaded(preloaded, p + "qsa.q_norm");
      lw.qsa_k_norm = lookup_preloaded(preloaded, p + "qsa.k_norm");
      lw.qsa_iq_norm = lookup_preloaded(preloaded, p + "qsa.iq_norm");
      lw.qsa_ik_norm = lookup_preloaded(preloaded, p + "qsa.ik_norm");

      alloc_qsa_kv_payload(*out.state_arena, use_rotg4, max_ctx, lw.k_bf16, lw.v_bf16, lw.rotg4);
    }

    lw.moe_router = bind_linear_weight(out, xfer, c, preloaded, p + "moe.router", false);
    lw.sh_gu = bind_linear_weight(out, xfer, c, preloaded, p + "sh.gu", /*has_rot_out=*/true);
    lw.sh_down = bind_linear_weight(out, xfer, c, preloaded, p + "sh.down", /*has_rot_out=*/true);
    lw.sh_gu_contiguous = out.cfg.lnord_sh_gu_contig || yskn_q4::is_lnord_dtype(lw.sh_gu.dtype);
    lw.sh_gate = lookup_preloaded(preloaded, p + "sh.gate");

    if (c.has(p + "moe.w13.lno")) {
      lw.moe_is_lnord = true;
      out.cfg.moe_is_lnord = true;
      out.cfg.has_lnord = true;

      const auto& e13 = c.entry(p + "moe.w13.lno");
      const int k13 = yskn_q4::lnord_k_from_dtype(e13.dtype);
      const int ki13 = q4_vk_lnord_k_idx(k13);
      if (!out.lnord_lut8[ki13].valid()) {
        throw std::runtime_error("Missing lnord.lut8_k" + std::to_string(k13) + " for " + p + "moe.w13");
      }

      const auto& e2 = c.entry(p + "moe.w2.lno");
      const int k2 = yskn_q4::lnord_k_from_dtype(e2.dtype);
      const int ki2 = q4_vk_lnord_k_idx(k2);
      if (!out.lnord_lut8[ki2].valid()) {
        throw std::runtime_error("Missing lnord.lut8_k" + std::to_string(k2) + " for " + p + "moe.w2");
      }

      auto& ml = lw.moe_lnord;
      ml.K = k13;
      ml.K_w13 = k13;
      ml.K_w2 = k2;
      ml.E = kMoeE;
      ml.H = out.cfg.H;
      ml.I = kMoeI;
      ml.w13_lno = lookup_preloaded(preloaded, p + "moe.w13.lno");
      ml.w13_lut8 = out.lnord_lut8[ki13];
      ml.w13_lut_stride = 0;
      ml.w13_tau = lookup_preloaded(preloaded, p + "moe.w13.sc");

      ml.w2_lno = lookup_preloaded(preloaded, p + "moe.w2.lno");
      ml.w2_lut8 = out.lnord_lut8[ki2];
      ml.w2_lut_stride = 0;
      ml.w2_tau = lookup_preloaded(preloaded, p + "moe.w2.sc");

      ml.sg_in_w13 = q4_vk_get_lnord_sign(out, xfer, out.cfg.H, 0);
      ml.sg_out_g = q4_vk_get_lnord_sign(out, xfer, kMoeI, out.cfg.H);
      ml.sg_out_u = q4_vk_get_lnord_sign(out, xfer, kMoeI, out.cfg.H + kMoeI);
      ml.sg_in_w2 = q4_vk_get_lnord_sign(out, xfer, kMoeI, 0);
      ml.sg_out_w2 = q4_vk_get_lnord_sign(out, xfer, out.cfg.H, kMoeI);
    } else {
      throw std::runtime_error("Unsupported non-LNORD MoE format in Vulkan backend at " + p + "moe");
    }
  }

  // Allocate state-only extra-pass payload slots first when LoopCD adapter is active (0 B weight duplication)
  if (n_extra > 0) {
    const int clen = loop_core_end - loop_core_start;
    out.loop_slots.resize(static_cast<size_t>(n_extra));
    int next_gi = out.cfg.n_gdn_base;
    int next_qi = out.cfg.n_qsa_base;
    for (int e = 0; e < n_extra; ++e) {
      out.loop_slots[static_cast<size_t>(e)].resize(static_cast<size_t>(clen));
      for (int j = 0; j < clen; ++j) {
        const int lid = loop_core_start + j;
        auto& sl = out.loop_slots[static_cast<size_t>(e)][static_cast<size_t>(j)];
        sl.layer_id = lid;
        sl.is_qsa = out.layers[static_cast<size_t>(lid)].is_qsa;
        if (!sl.is_qsa) {
          sl.gdn_slot_idx = next_gi++;
          sl.gdn_conv_st = out.gdn_conv_pool.sub(
              static_cast<VkDeviceSize>(sl.gdn_slot_idx) * gdn_conv_layer_bytes, gdn_conv_layer_bytes);
          sl.gdn_S = out.gdn_S_pool.sub(
              static_cast<VkDeviceSize>(sl.gdn_slot_idx) * gdn_S_layer_bytes, gdn_S_layer_bytes);
        } else {
          sl.qsa_slot_idx = next_qi++;
          alloc_qsa_kv_payload(*out.state_arena, use_rotg4, max_ctx, sl.k_bf16, sl.v_bf16, sl.rotg4);
        }
      }
    }
  }

  // Second pass on state_arena: pack smaller QSA metadata + PLE conv states tightly after all 32 MiB payloads
  for (auto& lw : out.layers) {
    if (lw.has_ple) {
      lw.ple_conv_st = out.state_arena->alloc(
          aligned_alloc_bytes(static_cast<size_t>(kHcDim) * kPleConvStateCols * sizeof(float)));
    }
    if (lw.is_qsa) {
      alloc_qsa_kv_meta(*out.state_arena, use_rotg4, max_ctx, max_groups, lw.rotg4,
                        lw.idx_kp_fp8, lw.idx_kp_sc, lw.idx_tail_k, lw.idx_tail_pos0, lw.idx_tail_len);
    }
  }
  for (auto& pass_slots : out.loop_slots) {
    for (auto& sl : pass_slots) {
      if (sl.is_qsa) {
        alloc_qsa_kv_meta(*out.state_arena, use_rotg4, max_ctx, max_groups, sl.rotg4,
                          sl.idx_kp_fp8, sl.idx_kp_sc, sl.idx_tail_k, sl.idx_tail_pos0, sl.idx_tail_len);
      }
    }
  }

  q4_vk_alloc_scratch(ctx, out, out.cfg.max_tokens);
}

void q4_vk_alloc_scratch(yskn_vk::rt::Context& ctx, Q4VkModelWeights& m, int max_tokens) {
  if (max_tokens <= 0) throw std::runtime_error("q4_vk_alloc_scratch: max_tokens must be > 0");
  if (m.scratch_arena && m.scratch.max_tokens == max_tokens && m.scratch.H.valid()) {
    return;  // idempotent
  }

  // Preserve active suppression mask and PLE context across scratch arena reallocations.
  const bool prev_suppress_active = m.scratch.suppress_active;
  std::vector<uint32_t> prev_suppress_words;
  if (m.scratch.suppress_bits.valid() && m.scratch.suppress_bits.mapped() &&
      m.scratch.suppress_bits.size >= static_cast<size_t>(kSuppressWords) * sizeof(uint32_t)) {
    const size_t sb_bytes = static_cast<size_t>(kSuppressWords) * sizeof(uint32_t);
    m.scratch.suppress_bits.buffer->invalidate(m.scratch.suppress_bits.offset, sb_bytes);
    prev_suppress_words.resize(static_cast<size_t>(kSuppressWords));
    std::memcpy(prev_suppress_words.data(), m.scratch.suppress_bits.mapped(), sb_bytes);
  }
  int32_t prev_ple_ctx2[2] = {kPleEosDefault, kPleEosDefault};
  if (m.scratch.ple_ctx2.valid() && m.scratch.ple_ctx2.mapped() &&
      m.scratch.ple_ctx2.size >= sizeof(prev_ple_ctx2)) {
    m.scratch.ple_ctx2.buffer->invalidate(m.scratch.ple_ctx2.offset, sizeof(prev_ple_ctx2));
    std::memcpy(prev_ple_ctx2, m.scratch.ple_ctx2.mapped(), sizeof(prev_ple_ctx2));
  }

  m.cfg.max_tokens = max_tokens;
  if (!m.host_arena) {
    m.host_arena = std::make_unique<yskn_vk::rt::Arena>(
        ctx, 4ull << 20, "q4_vk_host_coherent", yskn_vk::rt::MemKind::HostCoherent);
  } else {
    m.host_arena->reset();
  }
  if (!m.scratch_arena) {
    m.scratch_arena = std::make_unique<yskn_vk::rt::Arena>(
        ctx, 64ull << 20, "q4_vk_scratch", yskn_vk::rt::MemKind::Device);
  } else {
    m.scratch_arena->reset();
  }

  const bool prev_verify_ready = m.scratch.verify_ready;
  auto prev_ver_qsa = std::move(m.scratch.ver_qsa);
  auto prev_logits_8 = m.scratch.logits_8;
  auto prev_ver_gdn_qkvz8 = m.scratch.ver_gdn_qkvz8;
  auto prev_ver_gdn_q8 = m.scratch.ver_gdn_q8;
  auto prev_ver_gdn_k8 = m.scratch.ver_gdn_k8;
  auto prev_ver_gdn_v8 = m.scratch.ver_gdn_v8;
  auto prev_ver_gdn_b8 = m.scratch.ver_gdn_b8;
  auto prev_ver_gdn_g8 = m.scratch.ver_gdn_g8;
  auto prev_ver_ple_gvn8 = m.scratch.ver_ple_gvn8;
  auto prev_ver_x8 = m.scratch.ver_x8;

  m.scratch = Q4VkScratch{};
  auto& sc = m.scratch;
  sc.max_tokens = max_tokens;
  sc.max_groups = (m.cfg.max_ctx + 3) / 4;

  const size_t T = static_cast<size_t>(max_tokens);
  auto ha = [&](size_t bytes) { return m.host_arena->alloc(aligned_alloc_bytes(bytes)); };
  auto da = [&](size_t bytes) { return m.scratch_arena->alloc(aligned_alloc_bytes(bytes)); };

  // Host-coherent (UMA zero-copy) small I/O slices
  sc.ids = ha(T * sizeof(int32_t));
  sc.pos0 = ha(sizeof(int32_t));
  sc.n_commit = ha(sizeof(int32_t));
  sc.tok_out = ha(kVerifyM * sizeof(int32_t));
  sc.ple_emb = ha(T * kPleEmbDim * sizeof(float));
  sc.ple_ctx2 = ha(2u * sizeof(int32_t));
  sc.mrope_pos3 = ha(3u * T * sizeof(int32_t));
  sc.vis_pos_idx = ha(T * sizeof(int32_t));
  sc.suppress_bits = ha(static_cast<size_t>(kSuppressWords) * sizeof(uint32_t));
  sc.suppress_active = prev_suppress_active;
  if (sc.suppress_bits.mapped()) {
    const size_t sb_bytes = static_cast<size_t>(kSuppressWords) * sizeof(uint32_t);
    if (!prev_suppress_words.empty()) {
      std::memcpy(sc.suppress_bits.mapped(), prev_suppress_words.data(), sb_bytes);
    } else {
      std::memset(sc.suppress_bits.mapped(), 0, sb_bytes);
    }
    sc.suppress_bits.buffer->flush(sc.suppress_bits.offset, sc.suppress_bits.size);
  }
  if (sc.ple_ctx2.mapped()) {
    std::memcpy(sc.ple_ctx2.mapped(), prev_ple_ctx2, sizeof(prev_ple_ctx2));
    sc.ple_ctx2.buffer->flush(sc.ple_ctx2.offset, sc.ple_ctx2.size);
  }

  // Device compute scratch
  sc.H = da(T * kHcDim * sizeof(float));
  sc.Hn = da(T * kHcDim * sizeof(float));
  sc.Hn_qx = da(T * (kHcDim / 4) * sizeof(int32_t));
  sc.Hn_xsc = da(T * (kHcDim / 32) * sizeof(float));
  sc.hc_lo = da(T * kHcLowRank * sizeof(float));
  sc.hc_inj = da(T * kHc * sizeof(float));
  sc.x = da(T * kH * sizeof(float));
  sc.y = da(T * kH * sizeof(float));

  // Layer-1 PLE scratch
  sc.ple_k = da(T * kHcDim * sizeof(float));
  sc.ple_v = da(T * kH * sizeof(float));
  sc.ple_gv = da(T * kHcDim * sizeof(float));
  sc.ple_gvn = da(T * kHcDim * sizeof(float));

  // GDN scratch + Chunk-32 WY workspace
  sc.qkvz = da(T * kGdnQkvzDim * sizeof(float));
  sc.ab = da(T * kGdnAbDim * sizeof(float));
  sc.gq = da(T * (kGdnKHeads * kGdnHeadDim) * sizeof(float));
  sc.gk = da(T * (kGdnKHeads * kGdnHeadDim) * sizeof(float));
  sc.gv = da(T * kGdnZDim * sizeof(float));
  sc.gbeta = da(T * kGdnVHeads * sizeof(float));
  sc.gg = da(T * kGdnVHeads * sizeof(float));
  sc.gcore = da(T * kGdnZDim * sizeof(float));
  sc.gout = da(T * kGdnZDim * sizeof(float));
  sc.gdn_wy_w = da(static_cast<size_t>(kGdnVHeads) * kGdnWyChunk * kGdnHeadDim * sizeof(float));
  sc.gdn_wy_u = da(static_cast<size_t>(kGdnVHeads) * kGdnWyChunk * kGdnHeadDim * sizeof(float));
  sc.gdn_wy_a = da(static_cast<size_t>(kGdnVHeads) * kGdnWyChunk * kGdnWyChunk * sizeof(float));

  // QSA scratch
  sc.qsa_in = da(T * kQsaUnifiedDim * sizeof(float));
  if (m.cfg.qsa_has_split) {
    sc.qsa_qkv_tmp = da(T * kQsaQkvDim * sizeof(float));
    sc.qsa_idx_tmp = da(T * kQsaIdxQkDim * sizeof(float));
  }
  sc.qsa_q = da(T * (kQsaQHeads * kQsaHeadDim) * sizeof(float));
  sc.qsa_gate = da(T * (kQsaQHeads * kQsaHeadDim) * sizeof(float));
  sc.qsa_iq = da(T * (kQsaIdxQHeads * kQsaIdxHeadDim) * sizeof(float));
  sc.qsa_out = da(T * (kQsaQHeads * kQsaHeadDim) * sizeof(float));
  const size_t qsa_sp_slots = std::max<size_t>(T * kQsaSplitsPrefill, static_cast<size_t>(kQsaSplitsDecode) * 16u);
  sc.qsa_pm = da(qsa_sp_slots * kQsaQHeads * sizeof(float));
  sc.qsa_pl = da(qsa_sp_slots * kQsaQHeads * sizeof(float));
  sc.qsa_po = da(qsa_sp_slots * kQsaQHeads * kQsaHeadDim * sizeof(float));
  sc.sel_idx = da(T * kQsaMaxSel * sizeof(int32_t));
  sc.idx_scores = da(T * static_cast<size_t>(sc.max_groups) * sizeof(float));

  // MoE + Shared Expert scratch
  sc.rlog = da(T * kMoeE * sizeof(float));
  sc.eid = da(T * kMoeTopK * sizeof(uint32_t));
  sc.ew = da(T * kMoeTopK * sizeof(float));
  sc.sh_g = da(T * sizeof(float));
  sc.sh_gu = da(T * (2 * kShI) * sizeof(float));
  sc.sh_act = da(T * kShI * sizeof(float));
  sc.sh_out = da(T * kH * sizeof(float));

  // LNORD MoE grouping & rotated activation scratch
  const size_t max_pairs = T * kMoeTopK;
  sc.moe_gcount = da(sizeof(int32_t));
  sc.moe_gexp = da(kMoeE * sizeof(int32_t));
  sc.moe_goff = da((kMoeE + 1) * sizeof(int32_t));
  sc.moe_gpairs = da(max_pairs * sizeof(int32_t));
  sc.moe_qx_in = da(T * kH * sizeof(int8_t));
  sc.moe_alpha_in = da(T * (kH / 512) * sizeof(float));
  sc.moe_gu_rot = da(max_pairs * (2 * kMoeI) * sizeof(float));
  sc.moe_qx_act = da(max_pairs * kMoeI * sizeof(int8_t));
  sc.moe_alpha_act = da(max_pairs * (kMoeI / 512) * sizeof(float));
  sc.moe_pair_out = da(max_pairs * kH * sizeof(float));

  // Generic Q8_32 & LNORD dense activation quant scratch (up to K = 16384 for Q8, K = 4096 for LNORD)
  sc.q8_qx = da(T * 4096u * sizeof(int32_t));
  sc.q8_xsc = da(T * 512u * sizeof(float));
  sc.lnord_qx = da(T * 4096u * sizeof(int8_t));
  sc.lnord_al = da(T * 8u * sizeof(float));

  // Logits & Argmax scratch
  sc.logits = da(static_cast<size_t>(m.cfg.V) * sizeof(float));
  sc.arg_val = da(static_cast<size_t>(kVerifyM) * 1024u * sizeof(float));
  sc.arg_idx = da(static_cast<size_t>(kVerifyM) * 1024u * sizeof(int32_t));

  // Preserve previously allocated verify buffers if any
  if (prev_verify_ready) {
    sc.verify_ready = true;
    sc.logits_8 = prev_logits_8;
    sc.ver_gdn_qkvz8 = prev_ver_gdn_qkvz8;
    sc.ver_gdn_q8 = prev_ver_gdn_q8;
    sc.ver_gdn_k8 = prev_ver_gdn_k8;
    sc.ver_gdn_v8 = prev_ver_gdn_v8;
    sc.ver_gdn_b8 = prev_ver_gdn_b8;
    sc.ver_gdn_g8 = prev_ver_gdn_g8;
    sc.ver_ple_gvn8 = prev_ver_ple_gvn8;
    sc.ver_x8 = prev_ver_x8;
    sc.ver_qsa = std::move(prev_ver_qsa);
  }
}

void q4_vk_alloc_verify_buffers(yskn_vk::rt::Context& ctx, Q4VkModelWeights& m) {
  if (m.scratch.verify_ready) return;
  m.verify_arena = std::make_unique<yskn_vk::rt::Arena>(
      ctx, 64ull << 20, "q4_vk_verify", yskn_vk::rt::MemKind::Device);

  auto va = [&](size_t bytes) { return m.verify_arena->alloc(aligned_alloc_bytes(bytes)); };
  auto& sc = m.scratch;
  const size_t ng = static_cast<size_t>(std::max(1, m.cfg.n_gdn_total));
  const size_t nq = static_cast<size_t>(std::max(1, m.cfg.n_qsa_total));

  sc.logits_8 = va(static_cast<size_t>(kVerifyM) * static_cast<size_t>(m.cfg.V) * sizeof(float));
  sc.ver_gdn_qkvz8 = va(ng * kVerifyM * kGdnConvCh * sizeof(float));
  sc.ver_gdn_q8 = va(ng * kVerifyM * (kGdnKHeads * kGdnHeadDim) * sizeof(float));
  sc.ver_gdn_k8 = va(ng * kVerifyM * (kGdnKHeads * kGdnHeadDim) * sizeof(float));
  sc.ver_gdn_v8 = va(ng * kVerifyM * kGdnZDim * sizeof(float));
  sc.ver_gdn_b8 = va(ng * kVerifyM * kGdnVHeads * sizeof(float));
  sc.ver_gdn_g8 = va(ng * kVerifyM * kGdnVHeads * sizeof(float));
  sc.ver_ple_gvn8 = va(static_cast<size_t>(kVerifyM) * kHcDim * sizeof(float));
  sc.ver_x8 = va(static_cast<size_t>(kVerifyM) * kH * sizeof(float));

  sc.ver_qsa.resize(nq);
  for (size_t q = 0; q < nq; ++q) {
    sc.ver_qsa[q].snap_rtag8 = va(kVerifyM * sizeof(int32_t));
    sc.ver_qsa[q].snap_rk8 = va(static_cast<size_t>(kVerifyM) * kQsaKvHeads * kQsaHeadDim * sizeof(uint16_t));
    sc.ver_qsa[q].snap_rv8 = va(static_cast<size_t>(kVerifyM) * kQsaKvHeads * kQsaHeadDim * sizeof(uint16_t));
    sc.ver_qsa[q].snap_idx_k8 = va(static_cast<size_t>(kVerifyM) * kQsaIdxHeadDim * sizeof(float));
    sc.ver_qsa[q].snap_idx_m8 = va(static_cast<size_t>(kVerifyM) * 2u * sizeof(int32_t));
  }
  sc.verify_ready = true;
}

void q4_vk_reset_model_states(yskn_vk::rt::CommandBatch& cb, Q4VkModelWeights& m) {
  auto zero_if_valid = [&](const VkBufSlice& sl) {
    if (sl.valid()) cb.fill(sl, 0u);
  };

  zero_if_valid(m.gdn_S_pool);
  zero_if_valid(m.gdn_conv_pool);

  for (const auto& lw : m.layers) {
    if (lw.has_ple) zero_if_valid(lw.ple_conv_st);
    if (lw.is_qsa) {
      if (lw.rotg4.enabled) zero_if_valid(lw.rotg4.rtag);
      zero_if_valid(lw.idx_tail_k);
      zero_if_valid(lw.idx_tail_pos0);
      zero_if_valid(lw.idx_tail_len);
    }
  }
  for (const auto& pass_slots : m.loop_slots) {
    for (const auto& sl : pass_slots) {
      if (sl.is_qsa) {
        if (sl.rotg4.enabled) zero_if_valid(sl.rotg4.rtag);
        zero_if_valid(sl.idx_tail_k);
        zero_if_valid(sl.idx_tail_pos0);
        zero_if_valid(sl.idx_tail_len);
      }
    }
  }
  if (m.scratch.ple_ctx2.mapped()) {
    int32_t init_ctx[2] = {kPleEosDefault, kPleEosDefault};
    std::memcpy(m.scratch.ple_ctx2.mapped(), init_ctx, sizeof(init_ctx));
    m.scratch.ple_ctx2.buffer->flush(m.scratch.ple_ctx2.offset, m.scratch.ple_ctx2.size);
  }
  cb.barrier_transfer_to_compute();
}

}  // namespace yskn_q4_vk
