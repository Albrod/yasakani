// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
//
// Gate G1 Unit & Real-Asset Verification for Module 3 (`vk-dflash-loop-steer`):
//   1. `Q4VkSteerEngine` (`steer_subblock.comp`):
//        - Spec parser + synthetic `steer_v1` safetensors & raw `.f32` (single + stacked ops, norm=0 & norm=1)
//        - Optional real steer asset from YASAKANI_TEST_STEER_FILE (steer_v1 / steer_v2 CAST,
//          GPU dispatch vs CPU FP64 oracle relL2 < 1e-4)
//   2. `Q4VkLoopEngine` (all 4 GLSL shaders + `q4_loop_parse_host`):
//        - Synthetic CanonicalV1 & SidecarMlx safetensors+JSON parse + `set_omega`
//        - `loop_workspace_entry` (rms_match & mul_ref_rms, delta_rms_match on/off) vs CPU FP64
//        - `loop_cross_mixer` (delta_rms_match on/off) vs CPU FP64
//        - `loop_think_mask` state machine (commit_now=true, speculative commit, get/set/reset_state)
//        - `loop_cd_hidden` (per-stream & global, rms_match, outlier clamp, think mask, first & prev ref) vs CPU FP64
//   3. `Q4VkDFlash2` (all shaders + `YQD2` loader):
//        - Sliding-window GQA (`dfl_attn_part` + `dfl_attn_comb`, wrap-around past W=2048) vs CPU FP64
//        - LM head Top-16 (`Q8_32` & `BF16`, with/without `suppress_bits`) + `dfl_top16_merge` + `dfl_sel_walk` vs CPU FP64
//        - Synthetic full-pipeline `YQD2` (`commit_kv` + 5-layer `draft_block` + `suppress_bits` + bitwise `save_kv`/`restore_kv`)
//        - Optional real YQD2 asset from YASAKANI_TEST_MODEL_DIR (`q4_dflash2_q8.yskn` load + `commit_kv` + `draft_block` + suppress + KV snapshot)
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "q4_vk_dflash2.hpp"
#include "q4_vk_loop.hpp"
#include "q4_vk_steer.hpp"
#include "q4_vk_types.hpp"

namespace {

using namespace yskn_q4_vk;
namespace fs = std::filesystem;

void require(bool cond, const std::string& msg) {
  if (!cond) throw std::runtime_error("CHECK FAILED: " + msg);
}

double rel_l2(const std::vector<float>& got, const std::vector<double>& ref) {
  require(got.size() == ref.size(), "rel_l2 size mismatch");
  double num = 0.0, den = 0.0;
  for (size_t i = 0; i < got.size(); ++i) {
    const double d = static_cast<double>(got[i]) - ref[i];
    num += d * d;
    den += ref[i] * ref[i];
  }
  return std::sqrt(num) / std::max(std::sqrt(den), 1e-12);
}

float det_val(uint64_t seed, size_t idx, float scale = 1.0f) {
  uint64_t z = seed + idx * 0x9E3779B97F4A7C15ULL;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  z ^= z >> 31;
  const double u = static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0);
  return static_cast<float>((u * 2.0 - 1.0) * static_cast<double>(scale));
}

struct StTensorWrite {
  std::string name;
  std::string dtype;  // "F32" or "BF16"
  std::vector<int64_t> shape;
  std::vector<uint8_t> bytes;
};

void write_safetensors(const fs::path& path, const nlohmann::json& metadata,
                       const std::vector<StTensorWrite>& tensors) {
  nlohmann::json hdr = nlohmann::json::object();
  if (!metadata.is_null()) hdr["__metadata__"] = metadata;
  uint64_t cur = 0;
  for (const auto& t : tensors) {
    hdr[t.name] = {
        {"dtype", t.dtype},
        {"shape", t.shape},
        {"data_offsets", {cur, cur + t.bytes.size()}},
    };
    cur += t.bytes.size();
  }
  const std::string hdr_str = hdr.dump();
  const uint64_t hdr_len = hdr_str.size();
  std::ofstream f(path, std::ios::binary | std::ios::trunc);
  require(bool(f), "failed to create safetensors: " + path.string());
  f.write(reinterpret_cast<const char*>(&hdr_len), sizeof(uint64_t));
  f.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));
  for (const auto& t : tensors) {
    if (!t.bytes.empty()) {
      f.write(reinterpret_cast<const char*>(t.bytes.data()), static_cast<std::streamsize>(t.bytes.size()));
    }
  }
  f.close();
}

template <typename T>
std::vector<uint8_t> to_bytes(const std::vector<T>& v) {
  std::vector<uint8_t> out(v.size() * sizeof(T));
  if (!out.empty()) std::memcpy(out.data(), v.data(), out.size());
  return out;
}

// ============================================================================
// 1. STEER ORACLE & TESTS
// ============================================================================

struct SteerOpCpu {
  std::vector<double> in_vecs;   // [K, D]
  std::vector<double> out_vecs;  // [K, D]
  std::vector<double> scales;    // [K]
  int K = 0;
  bool preserve_norm = false;
  std::vector<double> gate_vecs;  // [M, D] unit-normalized in FP64
  std::vector<double> add_vecs;   // [M, D]
  std::vector<double> tau;        // [M]
  std::vector<double> cap;        // [M]
  std::vector<double> alpha;      // [M]
  int M = 0;
};

void steer_cpu_fp64(std::vector<double>& y, int T, int D, const std::vector<SteerOpCpu>& ops,
                    uint64_t* out_fired = nullptr, uint64_t* out_total = nullptr) {
  uint64_t fired = 0, total = 0;
  for (int t = 0; t < T; ++t) {
    double* yt = y.data() + static_cast<size_t>(t) * static_cast<size_t>(D);
    for (const auto& op : ops) {
      std::vector<double> s_y(yt, yt + D);
      std::vector<double> s_out = s_y;
      double norm_before = 0.0;
      if (op.preserve_norm || op.M > 0) {
        for (int d = 0; d < D; ++d) norm_before += s_y[static_cast<size_t>(d)] * s_y[static_cast<size_t>(d)];
        norm_before = std::sqrt(norm_before);
      }
      bool any_edit = false;
      for (int k = 0; k < op.K; ++k) {
        const double sc = op.scales[static_cast<size_t>(k)];
        if (sc == 0.0) continue;
        const double* qk = op.in_vecs.data() + static_cast<size_t>(k) * static_cast<size_t>(D);
        const double* pk = op.out_vecs.data() + static_cast<size_t>(k) * static_cast<size_t>(D);
        double ck = 0.0;
        for (int d = 0; d < D; ++d) ck += qk[d] * s_y[static_cast<size_t>(d)];
        const double wk = sc * ck;
        if (wk != 0.0) {
          any_edit = true;
          for (int d = 0; d < D; ++d) s_out[static_cast<size_t>(d)] -= wk * pk[d];
        }
      }
      for (int m = 0; m < op.M; ++m) {
        const double al = op.alpha[static_cast<size_t>(m)];
        const double cp = op.cap[static_cast<size_t>(m)];
        if (al == 0.0 || cp <= 0.0) continue;
        const double* gm = op.gate_vecs.data() + static_cast<size_t>(m) * static_cast<size_t>(D);
        const double* vm = op.add_vecs.data() + static_cast<size_t>(m) * static_cast<size_t>(D);
        double gdot = 0.0;
        for (int d = 0; d < D; ++d) gdot += gm[d] * s_y[static_cast<size_t>(d)];
        const double cos_val = (norm_before > 1e-8) ? (gdot / norm_before) : 0.0;
        ++total;
        const double excess = cos_val - op.tau[static_cast<size_t>(m)];
        if (excess > 0.0) {
          const double coeff = al * std::min(excess, cp);
          if (coeff != 0.0) {
            any_edit = true;
            ++fired;
            for (int d = 0; d < D; ++d) s_out[static_cast<size_t>(d)] += coeff * vm[d];
          }
        }
      }
      if (op.preserve_norm && any_edit) {
        double ss_after = 0.0;
        for (int d = 0; d < D; ++d) ss_after += s_out[static_cast<size_t>(d)] * s_out[static_cast<size_t>(d)];
        const double norm_after = std::sqrt(ss_after);
        if (norm_after > 1e-8) {
          const double ratio = norm_before / norm_after;
          for (int d = 0; d < D; ++d) s_out[static_cast<size_t>(d)] *= ratio;
        }
      }
      std::copy(s_out.begin(), s_out.end(), yt);
    }
  }
  if (out_fired) *out_fired = fired;
  if (out_total) *out_total = total;
}

void test_steer_synthetic_and_real(yskn_vk::rt::Context& ctx, yskn_vk::rt::PipelineSet& ps,
                                   yskn_vk::rt::Transfer& xfer, yskn_vk::rt::CommandBatch& cb,
                                   const fs::path& tmp_dir) {
  std::printf("[TEST 1/3] Steer (parser + synthetic stacked norm=0/1 + optional real asset)...\n");

  // 1a. Spec parser checks
  {
    const auto sp1 = parse_q4_vk_steer_spec("/tmp/a.steer.safetensors:scale=0.5,attn=1.2,ffn=0.8,norm=1");
    require(sp1.path == "/tmp/a.steer.safetensors", "spec path");
    require(std::fabs(sp1.scale - 0.5f) < 1e-6f && sp1.has_attn && std::fabs(sp1.attn - 1.2f) < 1e-6f, "spec attn");
    require(sp1.has_ffn && std::fabs(sp1.ffn - 0.8f) < 1e-6f && sp1.has_norm && sp1.preserve_norm, "spec ffn/norm");

    const auto sp_win = parse_q4_vk_steer_spec("C:\\models\\v.f32");
    require(sp_win.path == "C:\\models\\v.f32" && !sp_win.has_norm, "windows drive path");
  }

  // 1b. Synthetic stacked test: steer_v1 safetensors (asymmetric K=4, norm=0) + raw .f32 (symmetric K=1, norm=1)
  constexpr int L = 4;
  constexpr int D = 2048;
  constexpr int K1 = 4;
  constexpr int T = 4;

  std::vector<float> st_attn_in(L * K1 * D, 0.0f);
  std::vector<float> st_attn_out(L * K1 * D, 0.0f);
  std::vector<float> st_attn_sc(L * K1, 0.0f);
  std::vector<float> st_ffn_in(L * K1 * D, 0.0f);
  std::vector<float> st_ffn_sc(L, 0.0f);

  for (int l : {1, 2}) {
    for (int k = 0; k < K1; ++k) {
      st_attn_sc[static_cast<size_t>(l * K1 + k)] = 0.25f * static_cast<float>(k + 1);
      for (int d = 0; d < D; ++d) {
        const size_t idx = static_cast<size_t>((l * K1 + k) * D + d);
        st_attn_in[idx] = det_val(101, idx, 0.05f);
        st_attn_out[idx] = det_val(202, idx, 0.05f);
        st_ffn_in[idx] = det_val(303, idx, 0.04f);
      }
    }
    st_ffn_sc[static_cast<size_t>(l)] = 0.6f;
  }

  const fs::path st_path = tmp_dir / "syn.steer.safetensors";
  write_safetensors(
      st_path,
      {{"format", "steer_v1"}, {"hidden_size", "2048"}, {"num_layers", "4"}, {"preserve_norm", "0"}, {"site", "subblock"}},
      {
          {"attn_in", "F32", {L, K1, D}, to_bytes(st_attn_in)},
          {"attn_out", "F32", {L, K1, D}, to_bytes(st_attn_out)},
          {"attn_scale", "F32", {L, K1}, to_bytes(st_attn_sc)},
          {"ffn_in", "F32", {L, K1, D}, to_bytes(st_ffn_in)},
          {"ffn_scale", "F32", {L}, to_bytes(st_ffn_sc)},
      });

  std::vector<float> f32_vecs(L * D, 0.0f);
  for (int l : {1, 3}) {
    for (int d = 0; d < D; ++d) {
      f32_vecs[static_cast<size_t>(l * D + d)] = det_val(404, static_cast<size_t>(l * D + d), 0.03f);
    }
  }
  const fs::path f32_path = tmp_dir / "syn.f32";
  {
    std::ofstream f(f32_path, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(f32_vecs.data()), static_cast<std::streamsize>(f32_vecs.size() * 4));
  }

  Q4VkSteerEngine steer(ctx, ps, xfer);
  steer.add_spec(st_path.string() + ":scale=0.8,norm=0", D, L);
  steer.add_spec(f32_path.string() + ":scale=1.1,attn=0.7,ffn=1.0,norm=1", D, L);
  require(steer.count() == 2 && steer.has_any(), "stacked count==2");
  require(!steer.has_attn(0) && steer.has_attn(1) && steer.has_attn(2) && steer.has_attn(3), "active attn layers");
  require(!steer.has_ffn(0) && steer.has_ffn(1) && steer.has_ffn(2) && steer.has_ffn(3), "active ffn layers");

  yskn_vk::rt::Arena arena(ctx, 4ull << 20, "test_steer_arena", yskn_vk::rt::MemKind::Device);
  auto y_sl = arena.alloc(static_cast<VkDeviceSize>(T * D) * sizeof(float));

  std::vector<float> h_y0(T * D);
  for (size_t i = 0; i < h_y0.size(); ++i) h_y0[i] = det_val(505, i, 2.0f);

  // Layer 1 attn: stacked op1 (K=4, asym, norm=0, scale*0.8) + op2 (K=1, sym, norm=1, scale=1.1*0.7)
  {
    xfer.upload(y_sl, h_y0.data(), y_sl.size);
    cb.begin();
    steer.apply_attn(cb, 1, y_sl, T);
    cb.barrier_compute_to_transfer();
    cb.submit_and_wait();
    std::vector<float> got(T * D);
    xfer.download(y_sl, got.data(), y_sl.size);

    std::vector<double> ref(h_y0.begin(), h_y0.end());
    SteerOpCpu op1;
    op1.K = K1;
    op1.preserve_norm = false;
    op1.in_vecs.assign(st_attn_in.begin() + 1 * K1 * D, st_attn_in.begin() + 2 * K1 * D);
    op1.out_vecs.assign(st_attn_out.begin() + 1 * K1 * D, st_attn_out.begin() + 2 * K1 * D);
    for (int k = 0; k < K1; ++k) op1.scales.push_back(static_cast<double>(st_attn_sc[1 * K1 + k] * 0.8f));

    SteerOpCpu op2;
    op2.K = 1;
    op2.preserve_norm = true;
    op2.in_vecs.assign(f32_vecs.begin() + 1 * D, f32_vecs.begin() + 2 * D);
    op2.out_vecs = op2.in_vecs;
    op2.scales = {static_cast<double>(1.1f * 0.7f)};

    steer_cpu_fp64(ref, T, D, {op1, op2});
    const double err = rel_l2(got, ref);
    std::printf("  steer stacked attn L1 relL2=%.3e\n", err);
    require(err < 1e-4, "steer stacked attn relL2 < 1e-4");
  }

  // Layer 1 ffn: stacked op1 (K=4, sym, norm=0, scale=0.6*0.8) + op2 (K=1, sym, norm=1, scale=1.1)
  {
    xfer.upload(y_sl, h_y0.data(), y_sl.size);
    cb.begin();
    steer.apply_ffn(cb, 1, y_sl, T);
    cb.barrier_compute_to_transfer();
    cb.submit_and_wait();
    std::vector<float> got(T * D);
    xfer.download(y_sl, got.data(), y_sl.size);

    std::vector<double> ref(h_y0.begin(), h_y0.end());
    SteerOpCpu op1;
    op1.K = K1;
    op1.preserve_norm = false;
    op1.in_vecs.assign(st_ffn_in.begin() + 1 * K1 * D, st_ffn_in.begin() + 2 * K1 * D);
    op1.out_vecs = op1.in_vecs;
    op1.scales.assign(K1, static_cast<double>(st_ffn_sc[1] * 0.8f));

    SteerOpCpu op2;
    op2.K = 1;
    op2.preserve_norm = true;
    op2.in_vecs.assign(f32_vecs.begin() + 1 * D, f32_vecs.begin() + 2 * D);
    op2.out_vecs = op2.in_vecs;
    op2.scales = {static_cast<double>(1.1f)};

    steer_cpu_fp64(ref, T, D, {op1, op2});
    const double err = rel_l2(got, ref);
    std::printf("  steer stacked ffn  L1 relL2=%.3e\n", err);
    require(err < 1e-4, "steer stacked ffn relL2 < 1e-4");
  }

  // 1c. Optional real steer_v1 asset smoke & FP64 oracle via YASAKANI_TEST_STEER_FILE
  std::string real_steer;
  if (const char* steer_env = std::getenv("YASAKANI_TEST_STEER_FILE"); steer_env && steer_env[0]) {
    std::error_code ec;
    const fs::path p(steer_env);
    if (fs::is_regular_file(p, ec)) {
      real_steer = p.string();
    } else if (fs::is_directory(p, ec)) {
      const fs::path cand = p / "dongfangshuo-qwen4-abliterated.steer.safetensors";
      if (fs::is_regular_file(cand, ec)) real_steer = cand.string();
    }
  }
  bool ran_real_v1 = false;
  if (!real_steer.empty() && fs::is_regular_file(real_steer) && fs::path(real_steer).extension() == ".safetensors") {
    yskn_q4::MmapFile mf;
    mf.open(real_steer);
    uint64_t hlen = 0;
    if (mf.size >= 8) std::memcpy(&hlen, mf.base, 8);
    if (mf.size >= 8 && hlen <= mf.size - 8) {
      const auto hdr = nlohmann::json::parse(mf.base + 8, mf.base + 8 + hlen);
      const bool has_meta = hdr.contains("__metadata__") && hdr["__metadata__"].is_object();
      const std::string fmt = has_meta ? hdr["__metadata__"].value("format", "") : "";
      if (fmt == "steer_v1" && hdr.contains("attn_in") && hdr.contains("ffn_in")) {
        ran_real_v1 = true;
        steer.clear();
        require(steer.count() == 0 && !steer.has_any() && steer.vram_bytes() == 0, "steer clear");

        const int real_L = std::stoi(hdr["__metadata__"].value("num_layers", "40"));
        const int real_D = std::stoi(hdr["__metadata__"].value("hidden_size", "2048"));
        const bool real_norm = hdr["__metadata__"].value("preserve_norm", "0") == "1";
        require(real_D == D, "real steer_v1 hidden_size matches D=2048");

        steer.add_spec(real_steer, real_D, real_L);
        require(steer.count() == 1 && steer.has_any(), "real steer_v1 loaded");

        const size_t dbase = 8 + static_cast<size_t>(hlen);
        auto read_f32_slice = [&](const std::string& name, size_t elem_off, size_t count) {
          const uint64_t off0 = hdr.at(name).at("data_offsets").at(0).get<uint64_t>();
          std::vector<double> out(count);
          const float* p = reinterpret_cast<const float*>(mf.base + dbase + off0) + elem_off;
          for (size_t i = 0; i < count; ++i) out[i] = static_cast<double>(p[i]);
          return out;
        };

        const auto& a_shape = hdr.at("attn_in").at("shape");
        const int aK = (a_shape.size() == 3) ? a_shape.at(1).get<int>() : 1;
        const auto& f_shape = hdr.at("ffn_in").at("shape");
        const int fK = (f_shape.size() == 3) ? f_shape.at(1).get<int>() : 1;

        std::vector<int> probe_layers;
        for (int l : {8, 20, 34}) {
          if (l < real_L && steer.has_attn(l) && steer.has_ffn(l)) probe_layers.push_back(l);
        }
        if (probe_layers.empty()) {
          for (int l = 0; l < real_L && probe_layers.size() < 3; ++l) {
            if (steer.has_attn(l) && steer.has_ffn(l)) probe_layers.push_back(l);
          }
        }
        require(!probe_layers.empty(), "real steer_v1 has at least one active layer");

        for (int l : probe_layers) {
          xfer.upload(y_sl, h_y0.data(), y_sl.size);
          cb.begin();
          steer.apply_attn(cb, l, y_sl, T);
          cb.barrier_compute_to_transfer();
          cb.submit_and_wait();
          std::vector<float> got_a(T * D);
          xfer.download(y_sl, got_a.data(), y_sl.size);

          SteerOpCpu op_a;
          op_a.K = aK;
          op_a.preserve_norm = real_norm;
          op_a.in_vecs = read_f32_slice("attn_in", static_cast<size_t>(l) * static_cast<size_t>(aK) * D,
                                        static_cast<size_t>(aK) * D);
          op_a.out_vecs = hdr.contains("attn_out")
                              ? read_f32_slice("attn_out", static_cast<size_t>(l) * static_cast<size_t>(aK) * D,
                                               static_cast<size_t>(aK) * D)
                              : op_a.in_vecs;
          if (hdr.contains("attn_scale")) {
            const auto& sc_sh = hdr.at("attn_scale").at("shape");
            if (sc_sh.size() == 2) {
              op_a.scales = read_f32_slice("attn_scale", static_cast<size_t>(l) * static_cast<size_t>(aK),
                                           static_cast<size_t>(aK));
            } else {
              op_a.scales.assign(static_cast<size_t>(aK), read_f32_slice("attn_scale", static_cast<size_t>(l), 1)[0]);
            }
          } else {
            op_a.scales.assign(static_cast<size_t>(aK), 1.0);
          }
          std::vector<double> ref_a(h_y0.begin(), h_y0.end());
          steer_cpu_fp64(ref_a, T, D, {op_a});
          const double err_a = rel_l2(got_a, ref_a);

          xfer.upload(y_sl, h_y0.data(), y_sl.size);
          cb.begin();
          steer.apply_ffn(cb, l, y_sl, T);
          cb.barrier_compute_to_transfer();
          cb.submit_and_wait();
          std::vector<float> got_f(T * D);
          xfer.download(y_sl, got_f.data(), y_sl.size);

          SteerOpCpu op_f;
          op_f.K = fK;
          op_f.preserve_norm = real_norm;
          op_f.in_vecs = read_f32_slice("ffn_in", static_cast<size_t>(l) * static_cast<size_t>(fK) * D,
                                        static_cast<size_t>(fK) * D);
          op_f.out_vecs = hdr.contains("ffn_out")
                              ? read_f32_slice("ffn_out", static_cast<size_t>(l) * static_cast<size_t>(fK) * D,
                                               static_cast<size_t>(fK) * D)
                              : op_f.in_vecs;
          if (hdr.contains("ffn_scale")) {
            const auto& sc_sh = hdr.at("ffn_scale").at("shape");
            if (sc_sh.size() == 2) {
              op_f.scales = read_f32_slice("ffn_scale", static_cast<size_t>(l) * static_cast<size_t>(fK),
                                           static_cast<size_t>(fK));
            } else {
              op_f.scales.assign(static_cast<size_t>(fK), read_f32_slice("ffn_scale", static_cast<size_t>(l), 1)[0]);
            }
          } else {
            op_f.scales.assign(static_cast<size_t>(fK), 1.0);
          }
          std::vector<double> ref_f(h_y0.begin(), h_y0.end());
          steer_cpu_fp64(ref_f, T, D, {op_f});
          const double err_f = rel_l2(got_f, ref_f);

          std::printf("  real steer_v1 L%02d attn relL2=%.3e, ffn relL2=%.3e\n", l, err_a, err_f);
          require(err_a < 1e-4 && err_f < 1e-4, "real steer_v1 relL2 < 1e-4");
        }

        for (int l = 0; l < real_L; ++l) {
          if (!steer.has_attn(l) && !steer.has_ffn(l)) {
            xfer.upload(y_sl, h_y0.data(), y_sl.size);
            cb.begin();
            steer.apply_attn(cb, l, y_sl, T);
            steer.apply_ffn(cb, l, y_sl, T);
            cb.barrier_compute_to_transfer();
            cb.submit_and_wait();
            std::vector<float> got_inactive(T * D);
            xfer.download(y_sl, got_inactive.data(), y_sl.size);
            require(std::memcmp(got_inactive.data(), h_y0.data(), h_y0.size() * 4) == 0,
                    "inactive layer untouched");
            break;
          }
        }
      }
    }
  }
  if (!ran_real_v1) {
    std::printf("  SKIP real steer_v1 asset (YASAKANI_TEST_STEER_FILE unset or not a steer_v1 safetensors file)\n");
  }

  // 1d. steer_v2 CAST: spec options + synthetic CAST-only + optional tau + small/zero gate + hybrid + stacked
  {
    const auto sp_cast = parse_q4_vk_steer_spec("/tmp/cast.steer.safetensors:alpha=0.5,tau_shift=-0.1,norm=0");
    require(sp_cast.has_alpha && std::fabs(sp_cast.alpha - 0.5f) < 1e-6f, "spec alpha");
    require(sp_cast.has_tau_shift && std::fabs(sp_cast.tau_shift - (-0.1f)) < 1e-6f, "spec tau_shift");
    require(sp_cast.has_norm && !sp_cast.preserve_norm, "spec norm=0");

    constexpr int CL = 2;
    constexpr int CD = 2048;
    std::vector<float> cg(CL * CD, 0.0f), ca(CL * CD, 0.0f), ct{0.9f, 0.5f}, cc{0.2f, 0.2f}, cal{0.0f, 1.5f};
    cg[1 * CD + 0] = 3.0f;  // non-unit on disk -> FP64 normalized
    ca[1 * CD + 1] = 2.5f;
    const fs::path p_cast = tmp_dir / "cast_only.steer.safetensors";
    write_safetensors(
        p_cast,
        {{"format", "steer_v2"}, {"hidden_size", "2048"}, {"num_layers", "2"}, {"preserve_norm", "0"}, {"site", "subblock"}},
        {
            {"attn_gate", "F32", {CL, 1, CD}, to_bytes(cg)},
            {"attn_add", "F32", {CL, 1, CD}, to_bytes(ca)},
            {"attn_tau", "F32", {CL, 1}, to_bytes(ct)},
            {"attn_cap", "F32", {CL, 1}, to_bytes(cc)},
            {"attn_alpha", "F32", {CL, 1}, to_bytes(cal)},
        });

    std::vector<float> er_q(CL * CD, 0.0f), er_sc{0.0f, 0.5f};
    er_q[1 * CD + 2] = 1.0f;
    const fs::path p_hyb = tmp_dir / "cast_hyb.steer.safetensors";
    write_safetensors(
        p_hyb,
        {{"format", "steer_v2"}, {"hidden_size", "2048"}, {"num_layers", "2"}, {"preserve_norm", "1"}, {"site", "subblock"}},
        {
            {"ffn_in", "F32", {CL, 1, CD}, to_bytes(er_q)},
            {"ffn_scale", "F32", {CL, 1}, to_bytes(er_sc)},
            {"ffn_gate", "F32", {CL, 1, CD}, to_bytes(cg)},
            {"ffn_add", "F32", {CL, 1, CD}, to_bytes(ca)},
            {"ffn_tau", "F32", {CL, 1}, to_bytes(ct)},
            {"ffn_cap", "F32", {CL, 1}, to_bytes(cc)},
            {"ffn_alpha", "F32", {CL, 1}, to_bytes(cal)},
        });

    std::vector<float> y_c(4 * CD, 0.0f);
    y_c[0 * CD + 0] = 2.0f; y_c[0 * CD + 3] = 10.0f * std::sqrt(1.0f - 0.04f);  // cos=0.2 < tau=0.5 (no-op)
    y_c[1 * CD + 0] = 5.0f; y_c[1 * CD + 3] = 10.0f * std::sqrt(1.0f - 0.25f);  // cos=0.5 == tau (no-op)
    y_c[2 * CD + 0] = 6.0f; y_c[2 * CD + 3] = 10.0f * std::sqrt(1.0f - 0.36f);  // cos=0.6 (linear)
    y_c[3 * CD + 0] = 9.0f; y_c[3 * CD + 3] = 10.0f * std::sqrt(1.0f - 0.81f);  // cos=0.9 (clamped)

    steer.clear();
    steer.add_spec(p_cast.string(), CD, CL);
    require(!steer.has_attn(0) && steer.has_attn(1), "cast active layer mask");
    xfer.upload(y_sl, y_c.data(), y_sl.size);
    cb.begin();
    steer.apply_attn(cb, 1, y_sl, 4);
    cb.barrier_compute_to_transfer();
    cb.submit_and_wait();
    std::vector<float> got_c(4 * CD);
    xfer.download(y_sl, got_c.data(), y_sl.size);
    uint64_t cf = 0, ctot = 0;
    steer.get_cast_stats(&cf, &ctot);
    require(cf == 2 && ctot == 4, "cast stats fired=2, total=4");
    require(std::memcmp(got_c.data(), y_c.data(), static_cast<size_t>(2 * CD) * 4u) == 0, "cast tokens 0..1 exact no-op");
    require(std::fabs(got_c[2 * CD + 1] - 1.5f * 0.1f * 2.5f) < 1e-4f, "cast token 2 linear");
    require(std::fabs(got_c[3 * CD + 1] - 1.5f * 0.2f * 2.5f) < 1e-4f, "cast token 3 clamped");
    steer.reset_cast_stats();
    steer.get_cast_stats(&cf, &ctot);
    require(cf == 0 && ctot == 0, "cast reset stats");

    // Optional omitted _tau + small gate + zero gate with tau_shift=-0.25 -> active
    std::vector<float> sg(CL * CD, 0.0f), sa(CL * CD, 0.0f);
    sg[0 * CD + 0] = 0.0f;   // L0 zero gate
    sg[1 * CD + 0] = 1e-12f; // L1 very small gate -> unit 1.0 along dim 0
    sa[0 * CD + 1] = 2.0f;
    sa[1 * CD + 1] = 2.0f;
    const fs::path p_opt_tau = tmp_dir / "cast_opt_tau.steer.safetensors";
    write_safetensors(
        p_opt_tau,
        {{"format", "steer_v2"}, {"hidden_size", "2048"}, {"num_layers", "2"}, {"preserve_norm", "0"}, {"site", "subblock"}},
        {{"attn_gate", "F32", {CL, 1, CD}, to_bytes(sg)}, {"attn_add", "F32", {CL, 1, CD}, to_bytes(sa)}});
    steer.clear();
    steer.add_spec(p_opt_tau.string() + ":tau_shift=-0.25", CD, CL);
    require(steer.has_attn(0) && steer.has_attn(1), "zero-gate+neg-tau and small-gate active");

    // Hybrid K=1 + M=1 + norm=1
    steer.clear();
    steer.add_spec(p_hyb.string() + ":alpha=0.5", CD, CL);
    std::vector<float> y_h(4 * CD);
    for (size_t i = 0; i < y_h.size(); ++i) y_h[i] = det_val(777, i, 1.5f);
    xfer.upload(y_sl, y_h.data(), y_sl.size);
    cb.begin();
    steer.apply_ffn(cb, 1, y_sl, 4);
    cb.barrier_compute_to_transfer();
    cb.submit_and_wait();
    std::vector<float> got_h(4 * CD);
    xfer.download(y_sl, got_h.data(), y_sl.size);
    SteerOpCpu hop;
    hop.K = 1;
    hop.preserve_norm = true;
    hop.in_vecs.assign(er_q.begin() + CD, er_q.begin() + 2 * CD);
    hop.out_vecs = hop.in_vecs;
    hop.scales = {0.5};
    hop.M = 1;
    hop.gate_vecs.assign(CD, 0.0);
    hop.gate_vecs[0] = 1.0;
    hop.add_vecs.assign(ca.begin() + CD, ca.begin() + 2 * CD);
    hop.tau = {0.5};
    hop.cap = {0.2};
    hop.alpha = {0.75};
    std::vector<double> ref_h(y_h.begin(), y_h.end());
    uint64_t ref_f = 0, ref_tot = 0;
    steer_cpu_fp64(ref_h, 4, CD, {hop}, &ref_f, &ref_tot);
    steer.get_cast_stats(&cf, &ctot);
    require(cf == ref_f && ctot == ref_tot, "hybrid stats match FP64 oracle");
    const double err_h = rel_l2(got_h, ref_h);
    std::printf("  CAST hybrid K=1+M=1+norm=1 relL2=%.3e (fired=%llu/%llu)\n",
                err_h, static_cast<unsigned long long>(cf), static_cast<unsigned long long>(ctot));
    require(err_h < 1e-4, "CAST hybrid relL2 < 1e-4");
  }

  // 1e. Optional real steer_v2 CAST asset oracle via YASAKANI_TEST_STEER_FILE
  std::string real_cast;
  if (const char* steer_env = std::getenv("YASAKANI_TEST_STEER_FILE"); steer_env && steer_env[0]) {
    std::error_code ec;
    const fs::path p(steer_env);
    if (fs::is_regular_file(p, ec)) {
      real_cast = p.string();
    } else if (fs::is_directory(p, ec)) {
      const fs::path cand = p / "arete-cast-only-L16_39.steer.safetensors";
      if (fs::is_regular_file(cand, ec)) real_cast = cand.string();
    }
  }
  bool ran_real_cast = false;
  if (!real_cast.empty() && fs::is_regular_file(real_cast) && fs::path(real_cast).extension() == ".safetensors") {
    yskn_q4::MmapFile cmf;
    cmf.open(real_cast);
    uint64_t chlen = 0;
    if (cmf.size >= 8) std::memcpy(&chlen, cmf.base, 8);
    if (cmf.size >= 8 && chlen <= cmf.size - 8) {
      const auto chdr = nlohmann::json::parse(cmf.base + 8, cmf.base + 8 + chlen);
      const bool has_cmeta = chdr.contains("__metadata__") && chdr["__metadata__"].is_object();
      const std::string cfmt = has_cmeta ? chdr["__metadata__"].value("format", "") : "";
      if (cfmt == "steer_v2" && chdr.contains("attn_gate") && chdr.contains("attn_add")) {
        ran_real_cast = true;
        const int cast_L = std::stoi(chdr["__metadata__"].value("num_layers", "40"));
        const int cast_D = std::stoi(chdr["__metadata__"].value("hidden_size", "2048"));
        require(cast_D == D, "real steer_v2 hidden_size matches D=2048");

        steer.clear();
        steer.add_spec(real_cast + ":alpha=0.50,norm=0", cast_D, cast_L);
        int probe_l = -1;
        if (20 < cast_L && steer.has_attn(20)) {
          probe_l = 20;
        } else {
          for (int l = 0; l < cast_L; ++l) {
            if (steer.has_attn(l)) { probe_l = l; break; }
          }
        }
        require(probe_l >= 0, "real steer_v2 CAST asset has at least one active attn layer");

        const size_t cbase = 8 + static_cast<size_t>(chlen);
        auto read_cf32 = [&](const std::string& name, size_t off, size_t cnt) {
          const uint64_t off0 = chdr.at(name).at("data_offsets").at(0).get<uint64_t>();
          std::vector<double> out(cnt);
          const float* p = reinterpret_cast<const float*>(cmf.base + cbase + off0) + off;
          for (size_t i = 0; i < cnt; ++i) out[i] = static_cast<double>(p[i]);
          return out;
        };
        const auto& g_sh = chdr.at("attn_gate").at("shape");
        const int cM = (g_sh.size() == 3) ? g_sh.at(1).get<int>() : 1;
        auto raw_g = read_cf32("attn_gate", static_cast<size_t>(probe_l) * static_cast<size_t>(cM) * D, D);
        double gnorm = 0.0;
        for (double x : raw_g) gnorm += x * x;
        gnorm = std::sqrt(gnorm);
        if (gnorm > 0.0) {
          for (double& x : raw_g) x /= gnorm;
        }
        std::vector<float> y_rc(T * D, 0.0f);
        for (int t = 0; t < T; ++t) {
          const double sgn = (t % 2 == 0) ? 1.0 : -1.0;
          for (int d = 0; d < D; ++d) y_rc[t * D + d] = static_cast<float>(sgn * raw_g[d] * 10.0 + h_y0[t * D + d] * 0.05);
        }
        steer.reset_cast_stats();
        xfer.upload(y_sl, y_rc.data(), y_sl.size);
        cb.begin();
        steer.apply_attn(cb, probe_l, y_sl, T);
        cb.barrier_compute_to_transfer();
        cb.submit_and_wait();
        std::vector<float> got_rc(T * D);
        xfer.download(y_sl, got_rc.data(), y_sl.size);
        uint64_t rf = 0, rt = 0;
        steer.get_cast_stats(&rf, &rt);
        if (cM == 1 && !chdr.contains("attn_in")) {
          SteerOpCpu rop;
          rop.M = 1;
          rop.gate_vecs = raw_g;
          rop.add_vecs = read_cf32("attn_add", static_cast<size_t>(probe_l) * D, D);
          rop.tau = chdr.contains("attn_tau") ? read_cf32("attn_tau", static_cast<size_t>(probe_l), 1) : std::vector<double>{0.0};
          rop.cap = chdr.contains("attn_cap") ? read_cf32("attn_cap", static_cast<size_t>(probe_l), 1) : std::vector<double>{1.0};
          rop.alpha = chdr.contains("attn_alpha") ? read_cf32("attn_alpha", static_cast<size_t>(probe_l), 1) : std::vector<double>{1.0};
          rop.alpha[0] *= 0.5;
          std::vector<double> ref_rc(y_rc.begin(), y_rc.end());
          uint64_t ref_rf = 0, ref_rt = 0;
          steer_cpu_fp64(ref_rc, T, D, {rop}, &ref_rf, &ref_rt);
          const double err_rc = rel_l2(got_rc, ref_rc);
          std::printf("  real steer_v2 L%02d attn relL2=%.3e (fired=%llu/%llu)\n",
                      probe_l, err_rc, static_cast<unsigned long long>(rf), static_cast<unsigned long long>(rt));
          require(rf == ref_rf && rt == ref_rt && rf > 0, "real steer_v2 stats mismatch");
          require(err_rc < 1e-4, "real steer_v2 relL2 < 1e-4");
        } else {
          std::printf("  real steer_v2 L%02d attn smoke OK (fired=%llu/%llu)\n",
                      probe_l, static_cast<unsigned long long>(rf), static_cast<unsigned long long>(rt));
          require(rt > 0, "real steer_v2 stats recorded");
        }
      }
    }
  }
  if (!ran_real_cast) {
    std::printf("  SKIP real steer_v2 CAST asset (YASAKANI_TEST_STEER_FILE unset or not a steer_v2 safetensors file)\n");
  }

  std::printf("  PASS Steer (steer_v1 + steer_v2 CAST + hybrid)\n");
}

// ============================================================================
// 2. LOOPCD-HIDDEN ORACLE & TESTS
// ============================================================================

void test_loop_all_shaders(yskn_vk::rt::Context& ctx, yskn_vk::rt::PipelineSet& ps,
                           yskn_vk::rt::Transfer& xfer, yskn_vk::rt::CommandBatch& cb,
                           const fs::path& tmp_dir) {
  std::printf("[TEST 2/3] LoopCD-Hidden (parser + workspace_entry + cross_mixer + think_mask + cd_hidden)...\n");

  constexpr int S = 8192;
  constexpr int R = 32;
  constexpr int M = 4;
  constexpr double eps = 1e-6;

  // Build synthetic CanonicalV1 checkpoint (T=3, core=[12,28), mixers={15, 27})
  const fs::path ckpt_path = tmp_dir / "loop_canon.safetensors";
  const fs::path json_path = tmp_dir / "loop_canon.json";
  {
    nlohmann::json meta = {
        {"loop_config", {
            {"core_start", 12},
            {"core_end", 28},
            {"num_passes", 3},
            {"max_passes", 8},
            {"max_trained_passes", 3},
            {"hc_count", 4},
            {"hidden_size", 2048},
            {"entry_rank", R},
            {"mixer_rank", R},
            {"per_pass_conditioning", true},
            {"s_hat_mode", "rms_match"},
            {"delta_rms_match", true},
            {"mixer_source", "core_exit"},
            {"loop_cd_omega", 0.0},
            {"loop_cd_ref", "first"},
            {"loop_cd_rms_match", true},
            {"loop_cd_rms_mode", "per_stream"},
            {"mixer_layers", {15, 27}},
        }},
    };
    std::ofstream jf(json_path, std::ios::trunc);
    jf << meta.dump(2);
  }

  auto make_f32 = [](uint64_t seed, size_t n, float sc) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = det_val(seed, i, sc);
    return v;
  };
  auto make_bf16 = [](uint64_t seed, size_t n, float sc) {
    std::vector<uint16_t> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = q4_vk_f32_to_bf16(det_val(seed, i, sc));
    return v;
  };

  std::vector<StTensorWrite> tensors;
  auto add_f32 = [&](const std::string& name, std::vector<int64_t> sh, const std::vector<float>& d) {
    tensors.push_back({name, "F32", std::move(sh), to_bytes(d)});
  };
  auto add_bf16 = [&](const std::string& name, std::vector<int64_t> sh, const std::vector<uint16_t>& d) {
    tensors.push_back({name, "BF16", std::move(sh), to_bytes(d)});
  };

  add_f32("workspace_entry.norm_s.weight", {S}, make_f32(10, S, 0.1f));
  add_f32("workspace_entry.norm_a.weight", {S}, make_f32(11, S, 0.1f));
  add_bf16("workspace_entry.entry_a", {R, 2 * S}, make_bf16(12, static_cast<size_t>(R) * 2 * S, 0.02f));
  add_bf16("workspace_entry.entry_b", {S, R}, make_bf16(13, static_cast<size_t>(S) * R, 0.02f));
  add_f32("workspace_entry.g_state_base", {S}, make_f32(14, S, 0.2f));
  add_f32("workspace_entry.g_mix_base", {S}, make_f32(15, S, 0.2f));
  add_f32("workspace_entry.g_state_pass", {2, S}, make_f32(16, 2 * S, 0.1f));
  add_f32("workspace_entry.g_state_rem", {2, S}, make_f32(17, 2 * S, 0.1f));
  add_f32("workspace_entry.g_mix_pass", {2, S}, make_f32(18, 2 * S, 0.1f));
  add_f32("workspace_entry.g_mix_rem", {2, S}, make_f32(19, 2 * S, 0.1f));

  for (int lid : {15, 27}) {
    const std::string p = "cross_pass_mixers." + std::to_string(lid) + ".";
    const uint64_t sd = static_cast<uint64_t>(lid) * 100u;
    add_f32(p + "norm.weight", {S}, make_f32(sd + 1, S, 0.1f));
    add_bf16(p + "mix_a", {R, S}, make_bf16(sd + 2, static_cast<size_t>(R) * S, 0.02f));
    add_bf16(p + "mix_b", {S, R}, make_bf16(sd + 3, static_cast<size_t>(S) * R, 0.02f));
    add_f32(p + "gamma", {S}, make_f32(sd + 4, S, 0.2f));
    add_f32(p + "delta_kappa", {S}, make_f32(sd + 5, S, 0.15f));
    add_f32(p + "gamma_pass", {2, S}, make_f32(sd + 6, 2 * S, 0.05f));
    add_f32(p + "gamma_rem", {2, S}, make_f32(sd + 7, 2 * S, 0.05f));
    add_f32(p + "dkappa_pass", {2, S}, make_f32(sd + 8, 2 * S, 0.05f));
    add_f32(p + "dkappa_rem", {2, S}, make_f32(sd + 9, 2 * S, 0.05f));
  }
  write_safetensors(ckpt_path, nullptr, tensors);

  // Parse host bundle directly for CPU FP64 oracle
  yskn_q4::Q4LoopLoadOptions lopt{};
  lopt.ckpt_path = ckpt_path.string();
  lopt.read_env = false;
  yskn_q4::Q4LoopHostBundle host;
  yskn_q4::q4_loop_parse_host(lopt, host);
  require(host.cfg.format == yskn_q4::Q4LoopFormat::CanonicalV1, "parsed CanonicalV1");
  require(host.cfg.num_passes == 3 && host.mixers.size() == 2, "parsed T=3, 2 mixers");

  Q4VkLoopEngine loop(ctx, ps, xfer);
  loop.load(lopt, 16);
  require(loop.on() && loop.has_mixer(15) && loop.has_mixer(27) && !loop.has_mixer(16), "loop mixers");
  require(loop.adapter_bytes() > 0 && loop.scratch_bytes() > 0, "loop byte tracking");

  yskn_vk::rt::Arena arena(ctx, 16ull << 20, "test_loop_arena", yskn_vk::rt::MemKind::Device);
  const VkDeviceSize h_bytes = static_cast<VkDeviceSize>(M * S) * sizeof(float);
  auto sl_anchor = arena.alloc(h_bytes);
  auto sl_sprev = arena.alloc(h_bytes);
  auto sl_hout = arena.alloc(h_bytes);
  auto sl_ns = arena.alloc(h_bytes);
  auto sl_na = arena.alloc(h_bytes);
  auto sl_toks = arena.alloc(64u * sizeof(int32_t));

  const auto h_anchor = make_f32(1001, M * S, 1.5f);
  const auto h_sprev = make_f32(1002, M * S, 1.8f);
  xfer.upload(sl_anchor, h_anchor.data(), h_bytes);
  xfer.upload(sl_sprev, h_sprev.data(), h_bytes);

  // 2a. WorkspaceEntry test (pass_e = 1)
  {
    cb.begin();
    loop.save_anchor(cb, sl_anchor, M);
    loop.save_m_prev(cb, sl_sprev, M);
    loop.workspace_entry(cb, 1, sl_sprev, sl_hout, sl_ns, sl_na, M);
    cb.barrier_compute_to_transfer();
    cb.submit_and_wait();

    std::vector<float> got(M * S);
    xfer.download(sl_hout, got.data(), h_bytes);

    // CPU FP64 oracle for WorkspaceEntry(pass_e = 1)
    std::vector<double> ref(M * S, 0.0);
    for (int t = 0; t < M; ++t) {
      std::vector<double> ns(S), na(S);
      double rms_a[4], s_scale[4];
      for (int s = 0; s < 4; ++s) {
        double ss_a = 0.0, ss_s = 0.0;
        for (int d = 0; d < 2048; ++d) {
          const size_t idx = static_cast<size_t>(t * S + s * 2048 + d);
          ss_a += double(h_anchor[idx]) * double(h_anchor[idx]);
          ss_s += double(h_sprev[idx]) * double(h_sprev[idx]);
        }
        rms_a[s] = std::sqrt(ss_a / 2048.0 + eps);
        const double inv_a = 1.0 / rms_a[s];
        const double inv_s = 1.0 / std::sqrt(ss_s / 2048.0 + eps);
        double ss_ns = 0.0;
        for (int d = 0; d < 2048; ++d) {
          const size_t wd = static_cast<size_t>(s * 2048 + d);
          const size_t idx = static_cast<size_t>(t * S) + wd;
          ns[wd] = double(h_sprev[idx]) * inv_s * double(host.norm_s_w1p[wd]);
          na[wd] = double(h_anchor[idx]) * inv_a * double(host.norm_a_w1p[wd]);
          ss_ns += ns[wd] * ns[wd];
        }
        s_scale[s] = rms_a[s] / std::sqrt(ss_ns / 2048.0 + eps);
      }
      std::vector<double> mid(R, 0.0);
      for (int r = 0; r < R; ++r) {
        double acc = 0.0;
        for (int d = 0; d < S; ++d) {
          acc += ns[static_cast<size_t>(d)] *
                 double(q4_vk_bf16_to_f32(host.entry_a_bf16[static_cast<size_t>(r * 2 * S + d)]));
          acc += na[static_cast<size_t>(d)] *
                 double(q4_vk_bf16_to_f32(host.entry_a_bf16[static_cast<size_t>(r * 2 * S + S + d)]));
        }
        mid[static_cast<size_t>(r)] = acc;
      }
      for (int s = 0; s < 4; ++s) {
        std::vector<double> dv(2048, 0.0);
        double ss_d = 0.0;
        for (int d = 0; d < 2048; ++d) {
          const size_t wd = static_cast<size_t>(s * 2048 + d);
          double v = 0.0;
          for (int r = 0; r < R; ++r) {
            v += mid[static_cast<size_t>(r)] *
                 double(q4_vk_bf16_to_f32(host.entry_b_t_bf16[static_cast<size_t>(r * S) + wd]));
          }
          dv[static_cast<size_t>(d)] = v;
          ss_d += v * v;
        }
        const double d_scale = rms_a[s] / std::sqrt(ss_d / 2048.0 + eps);
        for (int d = 0; d < 2048; ++d) {
          const size_t wd = static_cast<size_t>(s * 2048 + d);
          const size_t idx = static_cast<size_t>(t * S) + wd;
          const double a = double(h_anchor[idx]);
          ref[idx] = a + double(host.ws_gs_eff[1][wd]) * (ns[wd] * s_scale[s] - a) +
                     double(host.ws_gm_eff[1][wd]) * (dv[static_cast<size_t>(d)] * d_scale);
        }
      }
    }
    const double err = rel_l2(got, ref);
    std::printf("  loop_workspace_entry relL2=%.3e\n", err);
    require(err < 1e-4, "loop_workspace_entry relL2 < 1e-4");
  }

  // 2b. CrossPassMixer test (lid = 15, pass_e = 0)
  {
    const auto h_in = make_f32(2001, M * S, 1.3f);
    xfer.upload(sl_hout, h_in.data(), h_bytes);
    cb.begin();
    loop.save_m_prev(cb, sl_sprev, M);
    loop.cross_mixer(cb, 15, 0, sl_hout, sl_ns, M);
    cb.barrier_compute_to_transfer();
    cb.submit_and_wait();

    std::vector<float> got(M * S);
    xfer.download(sl_hout, got.data(), h_bytes);

    const auto& mx = host.mixers[0];
    require(mx.layer_id == 15, "mixer 0 == L15");
    std::vector<double> ref(M * S, 0.0);
    for (int t = 0; t < M; ++t) {
      std::vector<double> u(S);
      for (int s = 0; s < 4; ++s) {
        double ss = 0.0;
        for (int d = 0; d < 2048; ++d) {
          const size_t idx = static_cast<size_t>(t * S + s * 2048 + d);
          ss += double(h_sprev[idx]) * double(h_sprev[idx]);
        }
        const double inv = 1.0 / std::sqrt(ss / 2048.0 + eps);
        for (int d = 0; d < 2048; ++d) {
          const size_t wd = static_cast<size_t>(s * 2048 + d);
          u[wd] = double(h_sprev[static_cast<size_t>(t * S) + wd]) * inv * double(mx.norm_w1p[wd]);
        }
      }
      std::vector<double> mid(R, 0.0);
      for (int r = 0; r < R; ++r) {
        double acc = 0.0;
        for (int d = 0; d < S; ++d) {
          acc += u[static_cast<size_t>(d)] *
                 double(q4_vk_bf16_to_f32(mx.mix_a_bf16[static_cast<size_t>(r * S + d)]));
        }
        mid[static_cast<size_t>(r)] = acc;
      }
      for (int s = 0; s < 4; ++s) {
        std::vector<double> dv(2048, 0.0);
        double ss_d = 0.0, ss_x = 0.0;
        for (int d = 0; d < 2048; ++d) {
          const size_t wd = static_cast<size_t>(s * 2048 + d);
          double v = 0.0;
          for (int r = 0; r < R; ++r) {
            v += mid[static_cast<size_t>(r)] *
                 double(q4_vk_bf16_to_f32(mx.mix_b_t_bf16[static_cast<size_t>(r * S) + wd]));
          }
          dv[static_cast<size_t>(d)] = v;
          ss_d += v * v;
          const double xv = double(h_in[static_cast<size_t>(t * S) + wd]);
          ss_x += xv * xv;
        }
        const double d_scale = std::sqrt(ss_x / 2048.0 + eps) / std::sqrt(ss_d / 2048.0 + eps);
        for (int d = 0; d < 2048; ++d) {
          const size_t wd = static_cast<size_t>(s * 2048 + d);
          const size_t idx = static_cast<size_t>(t * S) + wd;
          ref[idx] = double(mx.one_plus_dk[0][wd]) * double(h_in[idx]) +
                     double(mx.g_eff[0][wd]) * (dv[static_cast<size_t>(d)] * d_scale);
        }
      }
    }
    const double err = rel_l2(got, ref);
    std::printf("  loop_cross_mixer     relL2=%.3e\n", err);
    require(err < 1e-4, "loop_cross_mixer relL2 < 1e-4");
  }

  // 2c. Think state machine + LoopCD-Hidden (per-stream + outlier clamp + think_only)
  {
    // Dynamic set_omega from 0.0 -> 0.25 lazily allocates m0
    loop.set_omega(0.25f);
    require(std::fabs(loop.config().cd_omega - 0.25f) < 1e-6f, "set_omega 0.25");

    // Tokens: [10 (out), <think> (in), 42 (in), </think> (out)] -> row_mask = [0, 1, 1, 0]
    const std::vector<int32_t> toks = {10, yskn_q4::kQ4LoopDefaultThinkStart, 42, yskn_q4::kQ4LoopDefaultThinkEnd};
    xfer.upload(sl_toks, toks.data(), toks.size() * sizeof(int32_t));

    // Speculative mode first: commit_now=false must keep think_state == 0 until commit_think_mask(2)
    cb.begin();
    loop.reset_state(cb);
    loop.update_think_mask(cb, sl_toks, 4, /*commit_now=*/false);
    cb.submit_and_wait();
    require(loop.get_think_state() == 0, "uncommitted think_state == 0");

    cb.begin();
    loop.commit_think_mask(cb, 2);  // row_mask[1] == 1
    cb.submit_and_wait();
    require(loop.get_think_state() == 1, "committed think_state == 1 after n_commit=2");

    // Snapshot roundtrip via set_think_state / get_think_state
    loop.set_think_state(0);
    require(loop.get_think_state() == 0, "set_think_state(0)");

    // Reload with outlier_thresh=4.0 and test per-stream LoopCD-Hidden
    yskn_q4::Q4LoopLoadOptions opt_cd = lopt;
    opt_cd.has_override_omega = true;
    opt_cd.override_omega = 0.25f;
    opt_cd.has_override_outlier = true;
    opt_cd.override_outlier_thresh = 4.0f;
    opt_cd.override_per_stream = 1;
    opt_cd.override_think_only = 1;
    loop.load(opt_cd, 16);

    auto h_cur = make_f32(3001, M * S, 1.0f);
    const auto h_m0 = make_f32(3002, M * S, 1.0f);
    // Inject deliberate outliers in row 1 (inside <think>)
    h_cur[1 * S + 17] = 50.0f;
    h_cur[1 * S + 2048 + 99] = -75.0f;

    xfer.upload(sl_hout, h_cur.data(), h_bytes);
    xfer.upload(sl_anchor, h_m0.data(), h_bytes);
    xfer.upload(sl_toks, toks.data(), toks.size() * sizeof(int32_t));

    cb.begin();
    loop.reset_state(cb);
    loop.save_m0(cb, sl_anchor, M);
    loop.update_think_mask(cb, sl_toks, M, /*commit_now=*/true);
    loop.apply_cd_hidden(cb, sl_hout, M);
    cb.barrier_compute_to_transfer();
    cb.submit_and_wait();

    require(loop.get_think_state() == 0, "think_state == 0 after </think>");
    std::vector<float> got(M * S);
    xfer.download(sl_hout, got.data(), h_bytes);

    // Rows 0 and 3 (outside <think>) and outliers in row 1 must be bitwise untouched!
    require(std::memcmp(got.data() + 0 * S, h_cur.data() + 0 * S, S * 4) == 0, "row 0 outside think untouched");
    require(std::memcmp(got.data() + 3 * S, h_cur.data() + 3 * S, S * 4) == 0, "row 3 </think> untouched");
    require(got[1 * S + 17] == 50.0f && got[1 * S + 2048 + 99] == -75.0f, "outliers bitwise protected");

    // CPU FP64 oracle for per-stream outlier-guarded LoopCD-Hidden
    std::vector<double> ref(h_cur.begin(), h_cur.end());
    const int mask_arr[4] = {0, 1, 1, 0};
    for (int t = 0; t < M; ++t) {
      if (!mask_arr[t]) continue;
      for (int s = 0; s < 4; ++s) {
        double ss_all = 0.0;
        for (int d = 0; d < 2048; ++d) {
          const double mv = double(h_cur[static_cast<size_t>(t * S + s * 2048 + d)]);
          ss_all += mv * mv;
        }
        const double lim = 4.0 * std::sqrt(ss_all / 2048.0 + eps);
        std::vector<double> cv(2048);
        std::vector<bool> keep(2048);
        double tm = 0.0, tc = 0.0, tcnt = 0.0;
        for (int d = 0; d < 2048; ++d) {
          const size_t idx = static_cast<size_t>(t * S + s * 2048 + d);
          const double mv = double(h_cur[idx]);
          const double rv = double(h_m0[idx]);
          keep[static_cast<size_t>(d)] = std::fabs(mv) <= lim;
          cv[static_cast<size_t>(d)] = keep[static_cast<size_t>(d)] ? (mv + 0.25 * (mv - rv)) : mv;
          if (keep[static_cast<size_t>(d)]) {
            tm += mv * mv;
            tc += cv[static_cast<size_t>(d)] * cv[static_cast<size_t>(d)];
            tcnt += 1.0;
          }
        }
        const double scale = (tcnt > 0.0) ? (std::sqrt(tm / tcnt + eps) / std::sqrt(tc / tcnt + eps)) : 1.0;
        for (int d = 0; d < 2048; ++d) {
          const size_t idx = static_cast<size_t>(t * S + s * 2048 + d);
          ref[idx] = keep[static_cast<size_t>(d)] ? (cv[static_cast<size_t>(d)] * scale) : double(h_cur[idx]);
        }
      }
    }
    const double err = rel_l2(got, ref);
    std::printf("  loop_cd_hidden (per_stream+outlier+think) relL2=%.3e\n", err);
    require(err < 1e-4, "loop_cd_hidden per_stream relL2 < 1e-4");

    // 2d. Global [8192] mode + ref="prev" (save_m_penult) + think_only=0
    opt_cd.override_per_stream = 0;
    opt_cd.override_think_only = 0;
    opt_cd.override_ref_first = 0;
    loop.load(opt_cd, 16);
    xfer.upload(sl_hout, h_cur.data(), h_bytes);
    xfer.upload(sl_sprev, h_m0.data(), h_bytes);
    cb.begin();
    loop.save_m_penult(cb, sl_sprev, M);
    loop.apply_cd_hidden(cb, sl_hout, M);
    cb.barrier_compute_to_transfer();
    cb.submit_and_wait();
    xfer.download(sl_hout, got.data(), h_bytes);

    std::vector<double> ref_g(h_cur.begin(), h_cur.end());
    for (int t = 0; t < M; ++t) {
      double ss_all = 0.0;
      for (int d = 0; d < S; ++d) {
        const double mv = double(h_cur[static_cast<size_t>(t * S + d)]);
        ss_all += mv * mv;
      }
      const double lim = 4.0 * std::sqrt(ss_all / double(S) + eps);
      std::vector<double> cv(S);
      std::vector<bool> keep(S);
      double tm = 0.0, tc = 0.0, tcnt = 0.0;
      for (int d = 0; d < S; ++d) {
        const size_t idx = static_cast<size_t>(t * S + d);
        const double mv = double(h_cur[idx]);
        const double rv = double(h_m0[idx]);
        keep[static_cast<size_t>(d)] = std::fabs(mv) <= lim;
        cv[static_cast<size_t>(d)] = keep[static_cast<size_t>(d)] ? (mv + 0.25 * (mv - rv)) : mv;
        if (keep[static_cast<size_t>(d)]) {
          tm += mv * mv;
          tc += cv[static_cast<size_t>(d)] * cv[static_cast<size_t>(d)];
          tcnt += 1.0;
        }
      }
      const double scale = (tcnt > 0.0) ? (std::sqrt(tm / tcnt + eps) / std::sqrt(tc / tcnt + eps)) : 1.0;
      for (int d = 0; d < S; ++d) {
        const size_t idx = static_cast<size_t>(t * S + d);
        ref_g[idx] = keep[static_cast<size_t>(d)] ? (cv[static_cast<size_t>(d)] * scale) : double(h_cur[idx]);
      }
    }
    const double err_g = rel_l2(got, ref_g);
    std::printf("  loop_cd_hidden (global+prev+outlier)      relL2=%.3e\n", err_g);
    require(err_g < 1e-4, "loop_cd_hidden global relL2 < 1e-4");
  }

  // 2e. SidecarMlx format + s_hat_mode="mul_ref_rms" + delta_rms_match=false
  {
    const fs::path mlx_path = tmp_dir / "loop_adapter_mlx.safetensors";
    const fs::path mlx_json = tmp_dir / "loop_adapter_mlx.json";
    {
      nlohmann::json meta = {
          {"core_start", 12},
          {"core_end", 28},
          {"num_passes", 2},
          {"max_passes", 8},
          {"hc_count", 4},
          {"hidden_size", 2048},
          {"s_hat_mode", "mul_ref_rms"},
          {"delta_rms_match", false},
          {"mixer_layers", {19}},
      };
      std::ofstream jf(mlx_json, std::ios::trunc);
      jf << meta.dump(2);
    }
    std::vector<StTensorWrite> mt;
    auto add_mf = [&](const std::string& name, std::vector<int64_t> sh, const std::vector<float>& d) {
      mt.push_back({name, "F32", std::move(sh), to_bytes(d)});
    };
    auto add_mb = [&](const std::string& name, std::vector<int64_t> sh, const std::vector<uint16_t>& d) {
      mt.push_back({name, "BF16", std::move(sh), to_bytes(d)});
    };
    add_mf("workspace_entry.norm_s.weight", {S}, make_f32(601, S, 0.1f));
    add_mf("workspace_entry.norm_a.weight", {S}, make_f32(602, S, 0.1f));
    add_mb("workspace_entry.entry_a_t", {2 * S, R}, make_bf16(603, static_cast<size_t>(2 * S) * R, 0.02f));
    add_mb("workspace_entry.entry_b_t", {R, S}, make_bf16(604, static_cast<size_t>(R) * S, 0.02f));
    add_mf("pass.1.workspace_entry.gs_tanh", {S}, make_f32(605, S, 0.3f));
    add_mf("pass.1.workspace_entry.gm", {S}, make_f32(606, S, 0.2f));
    add_mf("mixer.19.norm.weight", {S}, make_f32(607, S, 0.1f));
    add_mb("mixer.19.mix_a_t", {S, R}, make_bf16(608, static_cast<size_t>(S) * R, 0.02f));
    add_mb("mixer.19.mix_b_t", {R, S}, make_bf16(609, static_cast<size_t>(R) * S, 0.02f));
    add_mf("pass.1.mixer.19.gamma", {S}, make_f32(610, S, 0.2f));
    add_mf("pass.1.mixer.19.one_plus_dkappa", {S}, make_f32(611, S, 0.2f));
    write_safetensors(mlx_path, nullptr, mt);

    yskn_q4::Q4LoopLoadOptions mopt{};
    mopt.ckpt_path = mlx_path.string();
    mopt.read_env = false;
    yskn_q4::Q4LoopHostBundle mhost;
    yskn_q4::q4_loop_parse_host(mopt, mhost);
    require(mhost.cfg.format == yskn_q4::Q4LoopFormat::SidecarMlx && !mhost.cfg.s_hat_rms_match &&
                !mhost.cfg.delta_rms_match,
            "parsed SidecarMlx mul_ref_rms + !delta_rms_match");

    Q4VkLoopEngine mloop(ctx, ps, xfer);
    mloop.load(mopt, 16);
    xfer.upload(sl_anchor, h_anchor.data(), h_bytes);
    xfer.upload(sl_sprev, h_sprev.data(), h_bytes);
    cb.begin();
    mloop.save_anchor(cb, sl_anchor, M);
    mloop.save_m_prev(cb, sl_sprev, M);
    mloop.workspace_entry(cb, 0, {}, sl_hout, {}, {}, M);  // test fallback scratch & s_prev={} -> m_prev
    mloop.cross_mixer(cb, 19, 0, sl_hout, {}, M);
    cb.barrier_compute_to_transfer();
    cb.submit_and_wait();

    std::vector<float> got_m(M * S);
    xfer.download(sl_hout, got_m.data(), h_bytes);
    // CPU FP64 oracle for WorkspaceEntry(mul_ref_rms, !delta_rms_match) -> CrossMixer(!delta_rms_match)
    std::vector<double> ref_m(M * S, 0.0);
    for (int t = 0; t < M; ++t) {
      std::vector<double> ns(S), na(S);
      double rms_a[4];
      for (int s = 0; s < 4; ++s) {
        double ss_a = 0.0, ss_s = 0.0;
        for (int d = 0; d < 2048; ++d) {
          const size_t idx = static_cast<size_t>(t * S + s * 2048 + d);
          ss_a += double(h_anchor[idx]) * double(h_anchor[idx]);
          ss_s += double(h_sprev[idx]) * double(h_sprev[idx]);
        }
        rms_a[s] = std::sqrt(ss_a / 2048.0 + eps);
        const double inv_a = 1.0 / rms_a[s];
        const double inv_s = 1.0 / std::sqrt(ss_s / 2048.0 + eps);
        for (int d = 0; d < 2048; ++d) {
          const size_t wd = static_cast<size_t>(s * 2048 + d);
          const size_t idx = static_cast<size_t>(t * S) + wd;
          ns[wd] = double(h_sprev[idx]) * inv_s * double(mhost.norm_s_w1p[wd]);
          na[wd] = double(h_anchor[idx]) * inv_a * double(mhost.norm_a_w1p[wd]);
        }
      }
      std::vector<double> mid(R, 0.0);
      for (int r = 0; r < R; ++r) {
        double acc = 0.0;
        for (int d = 0; d < S; ++d) {
          acc += ns[static_cast<size_t>(d)] * double(q4_vk_bf16_to_f32(mhost.entry_a_bf16[static_cast<size_t>(r * 2 * S + d)]));
          acc += na[static_cast<size_t>(d)] * double(q4_vk_bf16_to_f32(mhost.entry_a_bf16[static_cast<size_t>(r * 2 * S + S + d)]));
        }
        mid[static_cast<size_t>(r)] = acc;
      }
      std::vector<double> h1(S, 0.0);
      for (int s = 0; s < 4; ++s) {
        for (int d = 0; d < 2048; ++d) {
          const size_t wd = static_cast<size_t>(s * 2048 + d);
          const size_t idx = static_cast<size_t>(t * S) + wd;
          double dv = 0.0;
          for (int r = 0; r < R; ++r) {
            dv += mid[static_cast<size_t>(r)] * double(q4_vk_bf16_to_f32(mhost.entry_b_t_bf16[static_cast<size_t>(r * S) + wd]));
          }
          const double a = double(h_anchor[idx]);
          h1[wd] = a + double(mhost.ws_gs_eff[0][wd]) * (ns[wd] * rms_a[s] - a) + double(mhost.ws_gm_eff[0][wd]) * dv;
        }
      }
      const auto& mx = mhost.mixers[0];
      std::vector<double> u(S);
      for (int s = 0; s < 4; ++s) {
        double ss = 0.0;
        for (int d = 0; d < 2048; ++d) {
          const size_t idx = static_cast<size_t>(t * S + s * 2048 + d);
          ss += double(h_sprev[idx]) * double(h_sprev[idx]);
        }
        const double inv = 1.0 / std::sqrt(ss / 2048.0 + eps);
        for (int d = 0; d < 2048; ++d) {
          const size_t wd = static_cast<size_t>(s * 2048 + d);
          u[wd] = double(h_sprev[static_cast<size_t>(t * S) + wd]) * inv * double(mx.norm_w1p[wd]);
        }
      }
      std::fill(mid.begin(), mid.end(), 0.0);
      for (int r = 0; r < R; ++r) {
        double acc = 0.0;
        for (int d = 0; d < S; ++d) {
          acc += u[static_cast<size_t>(d)] * double(q4_vk_bf16_to_f32(mx.mix_a_bf16[static_cast<size_t>(r * S + d)]));
        }
        mid[static_cast<size_t>(r)] = acc;
      }
      for (int d = 0; d < S; ++d) {
        double dv = 0.0;
        for (int r = 0; r < R; ++r) {
          dv += mid[static_cast<size_t>(r)] * double(q4_vk_bf16_to_f32(mx.mix_b_t_bf16[static_cast<size_t>(r * S + d)]));
        }
        ref_m[static_cast<size_t>(t * S + d)] =
            double(mx.one_plus_dk[0][static_cast<size_t>(d)]) * h1[static_cast<size_t>(d)] +
            double(mx.g_eff[0][static_cast<size_t>(d)]) * dv;
      }
    }
    const double err_m = rel_l2(got_m, ref_m);
    std::printf("  loop SidecarMlx (mul_ref_rms+!drm)        relL2=%.3e\n", err_m);
    require(err_m < 1e-4, "loop SidecarMlx relL2 < 1e-4");
  }
  std::printf("  PASS LoopCD-Hidden\n");
}

// ============================================================================
// 3. DFLASH2 ORACLES, SYNTHETIC YQD2 & REAL 401 MiB YQD2 SMOKE
// ============================================================================

void test_dflash2_shaders_and_real(yskn_vk::rt::Context& ctx, yskn_vk::rt::PipelineSet& ps,
                                   yskn_vk::rt::Transfer& xfer, yskn_vk::rt::CommandBatch& cb,
                                   const fs::path& tmp_dir) {
  std::printf("[TEST 3/3] DFlash2 (sliding-window GQA + LMHead/Selector + synthetic YQD2 + real 401 MiB YQD2)...\n");

  // 3a. Sliding-window GQA shader oracle at pos = 2100 (wraps past W=2048 & exercises per-query window cutoff!)
  {
    yskn_vk::rt::Arena arena(ctx, 16ull << 20, "test_dfl_attn", yskn_vk::rt::MemKind::Device);
    constexpr int pos = 2100;
    auto sl_q = arena.alloc(8u * 16u * 128u * 4u);
    auto sl_kb = arena.alloc(8u * 2u * 128u * 4u);
    auto sl_vb = arena.alloc(8u * 2u * 128u * 4u);
    auto sl_rk = arena.alloc(2u * 2048u * 128u * 2u);
    auto sl_rv = arena.alloc(2u * 2048u * 128u * 2u);
    auto sl_part = arena.alloc(33u * 16u * 8u * 132u * 4u);
    auto sl_xbf = arena.alloc(8u * 2048u * 2u);
    auto sl_qx = arena.alloc(8u * 2048u);
    auto sl_xs = arena.alloc(8u * 64u * 4u);

    std::vector<float> h_q(8 * 16 * 128), h_kb(8 * 2 * 128), h_vb(8 * 2 * 128);
    std::vector<uint16_t> h_rk(2 * 2048 * 128), h_rv(2 * 2048 * 128);
    for (size_t i = 0; i < h_q.size(); ++i) h_q[i] = det_val(11, i, 0.5f);
    for (size_t i = 0; i < h_kb.size(); ++i) h_kb[i] = det_val(22, i, 0.5f);
    for (size_t i = 0; i < h_vb.size(); ++i) h_vb[i] = det_val(33, i, 0.5f);
    for (size_t i = 0; i < h_rk.size(); ++i) h_rk[i] = q4_vk_f32_to_bf16(det_val(44, i, 0.5f));
    for (size_t i = 0; i < h_rv.size(); ++i) h_rv[i] = q4_vk_f32_to_bf16(det_val(55, i, 0.5f));

    xfer.upload(sl_q, h_q.data(), sl_q.size);
    xfer.upload(sl_kb, h_kb.data(), sl_kb.size);
    xfer.upload(sl_vb, h_vb.data(), sl_vb.size);
    xfer.upload(sl_rk, h_rk.data(), sl_rk.size);
    xfer.upload(sl_rv, h_rv.data(), sl_rv.size);

    struct AttnPartPush { int32_t p; uint32_t causal, _p0, _p1; };
    struct AttnCombPush { int32_t p; uint32_t flags, _pad; };
    const auto& p_part = ps.embedded("shaders/dflash2/dfl_attn_part", 6, sizeof(AttnPartPush));
    const auto& p_comb = ps.embedded("shaders/dflash2/dfl_attn_comb", 4, sizeof(AttnCombPush));

    AttnPartPush apc{pos, 1u, 0u, 0u};
    AttnCombPush acc{pos, 3u, 0u};
    cb.begin();
    cb.dispatch(p_part, {sl_q.view(), sl_kb.view(), sl_vb.view(), sl_rk.view(), sl_rv.view(), sl_part.view()},
                &apc, sizeof(apc), 2u, 33u, 2u);
    cb.barrier_compute_to_compute();
    cb.dispatch(p_comb, {sl_part.view(), sl_xbf.view(), sl_qx.view(), sl_xs.view()},
                &acc, sizeof(acc), 16u, 8u, 1u);
    cb.barrier_compute_to_transfer();
    cb.submit_and_wait();

    std::vector<uint16_t> got_bf16(8 * 2048);
    xfer.download(sl_xbf, got_bf16.data(), sl_xbf.size);
    std::vector<float> got_f32(8 * 2048);
    for (size_t i = 0; i < got_bf16.size(); ++i) got_f32[i] = q4_vk_bf16_to_f32(got_bf16[i]);

    // CPU FP64 exact sliding-window causal GQA oracle (BF16-rounded at output to match x_bf16)
    std::vector<double> ref_f64(8 * 2048, 0.0);
    const double scale = 1.0 / std::sqrt(128.0);
    for (int m = 0; m < 8; ++m) {
      const int k_start = std::max(0, pos + m - 2047);
      for (int h = 0; h < 16; ++h) {
        const int g = h >> 3;
        std::vector<double> scores;
        scores.reserve(2056);
        for (int kp = k_start; kp < pos; ++kp) {
          const int slot = kp & 2047;
          double dot = 0.0;
          for (int d = 0; d < 128; ++d) {
            dot += double(h_q[(m * 16 + h) * 128 + d]) *
                   double(q4_vk_bf16_to_f32(h_rk[(g * 2048 + slot) * 128 + d]));
          }
          scores.push_back(dot * scale);
        }
        for (int j = 0; j <= m; ++j) {
          double dot = 0.0;
          for (int d = 0; d < 128; ++d) {
            dot += double(h_q[(m * 16 + h) * 128 + d]) * double(h_kb[(j * 2 + g) * 128 + d]);
          }
          scores.push_back(dot * scale);
        }
        double mx = -std::numeric_limits<double>::infinity();
        for (double s : scores) mx = std::max(mx, s);
        double lsum = 0.0;
        for (double& s : scores) { s = std::exp(s - mx); lsum += s; }
        for (int d = 0; d < 128; ++d) {
          double acc_v = 0.0;
          size_t si = 0;
          for (int kp = k_start; kp < pos; ++kp, ++si) {
            const int slot = kp & 2047;
            acc_v += scores[si] * double(q4_vk_bf16_to_f32(h_rv[(g * 2048 + slot) * 128 + d]));
          }
          for (int j = 0; j <= m; ++j, ++si) {
            acc_v += scores[si] * double(h_vb[(j * 2 + g) * 128 + d]);
          }
          const float v_bf = q4_vk_bf16_to_f32(q4_vk_f32_to_bf16(static_cast<float>(acc_v / lsum)));
          ref_f64[static_cast<size_t>(m * 2048 + h * 128 + d)] = static_cast<double>(v_bf);
        }
      }
    }
    const double err = rel_l2(got_f32, ref_f64);
    std::printf("  dfl_attn (pos=2100 wrap+causal) relL2=%.3e\n", err);
    require(err < 1e-4, "dfl_attn relL2 < 1e-4");
  }

  // 3a2. Direct LM Head Top-16 (Q8_32 + suppress_bits) + Top-16 Merge + CandidateSelector (Q8_32) FP64 Oracle
  {
    constexpr int V_t = 512;
    constexpr int n_grp = 2;
    yskn_vk::rt::Arena arena(ctx, 8ull << 20, "test_dfl_head_sel", yskn_vk::rt::MemKind::Device);
    auto sl_wq = arena.alloc(static_cast<VkDeviceSize>(V_t) * 2048u);
    auto sl_ws = arena.alloc(static_cast<VkDeviceSize>(V_t) * 64u * 2u);
    auto sl_hf = arena.alloc(7u * 2048u * 4u);
    auto sl_qx = arena.alloc(7u * 2048u);
    auto sl_xs = arena.alloc(7u * 64u * 4u);
    auto sl_xbf = arena.alloc(7u * 2048u * 2u);
    auto sl_sup = arena.alloc(256u);
    auto sl_pv = arena.alloc(7u * n_grp * 16u * 4u);
    auto sl_pi = arena.alloc(7u * n_grp * 16u * 4u);
    auto sl_tv = arena.alloc(7u * 16u * 4u);
    auto sl_ti = arena.alloc(7u * 16u * 4u);
    auto sl_hp = arena.alloc(7u * 256u * 4u);
    auto sl_pq = arena.alloc(static_cast<VkDeviceSize>(V_t) * 256u);
    auto sl_ps = arena.alloc(static_cast<VkDeviceSize>(V_t) * 8u * 2u);
    auto sl_sq = arena.alloc(static_cast<VkDeviceSize>(V_t) * 256u);
    auto sl_ss = arena.alloc(static_cast<VkDeviceSize>(V_t) * 8u * 2u);
    auto sl_sel_sc = arena.alloc(7u * 16u * 4u);
    auto sl_out = arena.alloc(256u);

    std::vector<int8_t> h_wq(V_t * 2048), h_pq(V_t * 256), h_sq(V_t * 256);
    std::vector<uint16_t> h_ws(V_t * 64), h_ps(V_t * 8), h_ss(V_t * 8);
    std::vector<float> h_hf(7 * 2048), h_hp(7 * 256);
    for (size_t i = 0; i < h_wq.size(); ++i) h_wq[i] = static_cast<int8_t>(std::round(det_val(501, i, 90.0f)));
    for (size_t i = 0; i < h_ws.size(); ++i) h_ws[i] = q4_vk_f32_to_f16(0.01f + std::fabs(det_val(502, i, 0.02f)));
    for (size_t i = 0; i < h_hf.size(); ++i) h_hf[i] = det_val(503, i, 0.8f);
    for (size_t i = 0; i < h_hp.size(); ++i) h_hp[i] = det_val(504, i, 0.5f);
    for (size_t i = 0; i < h_pq.size(); ++i) h_pq[i] = static_cast<int8_t>(std::round(det_val(505, i, 90.0f)));
    for (size_t i = 0; i < h_ps.size(); ++i) h_ps[i] = q4_vk_f32_to_f16(0.015f + std::fabs(det_val(506, i, 0.01f)));
    for (size_t i = 0; i < h_sq.size(); ++i) h_sq[i] = static_cast<int8_t>(std::round(det_val(507, i, 90.0f)));
    for (size_t i = 0; i < h_ss.size(); ++i) h_ss[i] = q4_vk_f32_to_f16(0.015f + std::fabs(det_val(508, i, 0.01f)));

    // Suppress every 3rd token id (0, 3, 6, ...)
    std::vector<uint32_t> sup_bits(V_t / 32, 0u);
    for (int v = 0; v < V_t; v += 3) sup_bits[static_cast<size_t>(v >> 5)] |= (1u << (v & 31));

    xfer.upload(sl_wq, h_wq.data(), sl_wq.size);
    xfer.upload(sl_ws, h_ws.data(), sl_ws.size);
    xfer.upload(sl_hf, h_hf.data(), sl_hf.size);
    xfer.fill(sl_sup, 0u);
    xfer.upload(sl_sup, sup_bits.data(), sup_bits.size() * 4u);
    xfer.upload(sl_hp, h_hp.data(), sl_hp.size);
    xfer.upload(sl_pq, h_pq.data(), sl_pq.size);
    xfer.upload(sl_ps, h_ps.data(), sl_ps.size);
    xfer.upload(sl_sq, h_sq.data(), sl_sq.size);
    xfer.upload(sl_ss, h_ss.data(), sl_ss.size);

    struct QPush { uint32_t M, K, flags, _p; };
    struct LmhPush { uint32_t V, ng, bf16, sup_on, sup_w; float mul; uint32_t _p; };
    struct MrgPush { uint32_t ng, _p; };
    struct SelPush { int32_t prev, V; uint32_t pq8, sq8; };

    const auto& p_q = ps.embedded("shaders/dflash2/dfl_quant_x", 4, sizeof(QPush));
    const auto& p_lmh = ps.embedded("shaders/dflash2/dfl_lmhead_top16_q8_bf16", 7, sizeof(LmhPush));
    const auto& p_mrg = ps.embedded("shaders/dflash2/dfl_top16_merge", 4, sizeof(MrgPush));
    const auto& p_sel = ps.embedded("shaders/dflash2/dfl_sel_walk", 9, sizeof(SelPush));

    QPush qpc{7u, 2048u, 2u, 0u};
    LmhPush lpc{static_cast<uint32_t>(V_t), static_cast<uint32_t>(n_grp), 0u, 1u, static_cast<uint32_t>(sup_bits.size()), 1.0f, 0u};
    MrgPush mpc{static_cast<uint32_t>(n_grp), 0u};
    SelPush spc{11, V_t, 1u, 1u};

    cb.begin();
    cb.dispatch(p_q, {sl_hf.view(), sl_qx.view(), sl_xs.view(), sl_xbf.view()}, &qpc, sizeof(qpc), 16u, 7u, 1u);
    cb.barrier_compute_to_compute();
    cb.dispatch(p_lmh, {sl_wq.view(), sl_ws.view(), sl_qx.view(), sl_xs.view(), sl_sup.view(), sl_pv.view(), sl_pi.view()},
                &lpc, sizeof(lpc), static_cast<uint32_t>(n_grp), 1u, 1u);
    cb.barrier_compute_to_compute();
    cb.dispatch(p_mrg, {sl_pv.view(), sl_pi.view(), sl_tv.view(), sl_ti.view()}, &mpc, sizeof(mpc), 7u, 1u, 1u);
    cb.barrier_compute_to_compute();
    cb.dispatch(p_sel, {sl_hp.view(), sl_tv.view(), sl_ti.view(), sl_pq.view(), sl_ps.view(), sl_sq.view(), sl_ss.view(),
                        sl_sel_sc.view(), sl_out.view()}, &spc, sizeof(spc), 1u, 1u, 1u);
    cb.barrier_compute_to_transfer();
    cb.submit_and_wait();

    std::vector<float> got_tv(7 * 16), got_sel(7 * 16);
    std::vector<int32_t> got_ti(7 * 16), got_toks(7);
    xfer.download(sl_tv, got_tv.data(), sl_tv.size);
    xfer.download(sl_ti, got_ti.data(), sl_ti.size);
    xfer.download(sl_sel_sc, got_sel.data(), sl_sel_sc.size);
    xfer.download(sl_out, got_toks.data(), 7u * sizeof(int32_t));

    // CPU FP64 oracle matching Q8_32 activation quant + Q8_32 LM head + suppress + CandidateSelector
    std::vector<int8_t> c_qx(7 * 2048);
    std::vector<double> c_xs(7 * 64);
    for (int j = 0; j < 7; ++j) {
      for (int blk = 0; blk < 64; ++blk) {
        float amax = 0.0f;
        for (int k = 0; k < 32; ++k) amax = std::max(amax, std::fabs(h_hf[j * 2048 + blk * 32 + k]));
        const float sc = amax * (1.0f / 127.0f);
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        c_xs[static_cast<size_t>(j * 64 + blk)] = sc;
        for (int k = 0; k < 32; ++k) {
          c_qx[static_cast<size_t>(j * 2048 + blk * 32 + k)] =
              static_cast<int8_t>(std::max(-127, std::min(127, static_cast<int>(std::nearbyint(h_hf[j * 2048 + blk * 32 + k] * inv)))));
        }
      }
    }
    std::vector<double> ref_tv(7 * 16), ref_sel(7 * 16);
    std::vector<int32_t> ref_ti(7 * 16), ref_toks(7);
    for (int j = 0; j < 7; ++j) {
      std::vector<std::pair<double, int32_t>> scored;
      for (int v = 0; v < V_t; ++v) {
        if ((v % 3) == 0) continue;
        double acc = 0.0;
        for (int blk = 0; blk < 64; ++blk) {
          int32_t dp = 0;
          for (int k = 0; k < 32; ++k) {
            dp += int32_t(h_wq[v * 2048 + blk * 32 + k]) * int32_t(c_qx[j * 2048 + blk * 32 + k]);
          }
          acc += double(dp) * double(q4_vk_f16_to_f32(h_ws[v * 64 + blk])) * c_xs[static_cast<size_t>(j * 64 + blk)];
        }
        scored.push_back({acc, v});
      }
      std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) {
        return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
      });
      for (int t = 0; t < 16; ++t) {
        ref_tv[static_cast<size_t>(j * 16 + t)] = scored[static_cast<size_t>(t)].first;
        ref_ti[static_cast<size_t>(j * 16 + t)] = scored[static_cast<size_t>(t)].second;
      }
    }
    int32_t pred = 11;
    for (int j = 0; j < 7; ++j) {
      double best_sc = -std::numeric_limits<double>::infinity();
      int best_c = 0;
      for (int c = 0; c < 16; ++c) {
        const int32_t cand = ref_ti[static_cast<size_t>(j * 16 + c)];
        double sm = 0.0;
        for (int r = 0; r < 256; ++r) {
          const double pval = double(h_pq[pred * 256 + r]) * double(q4_vk_f16_to_f32(h_ps[pred * 8 + (r >> 5)]));
          const double sval = double(h_sq[cand * 256 + r]) * double(q4_vk_f16_to_f32(h_ss[cand * 8 + (r >> 5)]));
          sm += (pval * double(h_hp[j * 256 + r])) * sval;
        }
        const double sc = ref_tv[static_cast<size_t>(j * 16 + c)] + sm;
        ref_sel[static_cast<size_t>(j * 16 + c)] = sc;
        if (sc > best_sc) { best_sc = sc; best_c = c; }
      }
      pred = ref_ti[static_cast<size_t>(j * 16 + best_c)];
      ref_toks[static_cast<size_t>(j)] = pred;
    }

    const double err_tv = rel_l2(got_tv, ref_tv);
    const double err_sel = rel_l2(got_sel, ref_sel);
    for (int i = 0; i < 7 * 16; ++i) {
      require(got_ti[static_cast<size_t>(i)] == ref_ti[static_cast<size_t>(i)], "top16 ID exact match");
      require((got_ti[static_cast<size_t>(i)] % 3) != 0, "top16 suppress 0 leaks");
    }
    for (int j = 0; j < 7; ++j) {
      require(got_toks[static_cast<size_t>(j)] == ref_toks[static_cast<size_t>(j)], "CandidateSelector walk exact match");
    }
    std::printf("  dfl lmhead_q8+suppress+sel_walk top16 relL2=%.3e, sel_scores relL2=%.3e (7/7 IDs exact)\n",
                err_tv, err_sel);
    require(err_tv < 1e-4 && err_sel < 1e-4, "dfl lmhead & sel_walk relL2 < 1e-4");
  }

  // 3a3. Direct LNORD K=8 LM Head (`dfl_h512_quant` + `dfl_lmhead_top16_lnord` + `dfl_top16_merge`) FP64 Oracle
  {
    constexpr int V_lno = 64;  // 4 tiles of 16
    constexpr int ntiles = V_lno / 16;
    yskn_vk::rt::Arena arena(ctx, 4ull << 20, "test_dfl_lnord", yskn_vk::rt::MemKind::Device);
    auto sl_hf = arena.alloc(7u * 2048u * 4u);
    auto sl_sg = arena.alloc(2048u);
    auto sl_qx = arena.alloc(7u * 2048u);
    auto sl_al = arena.alloc(7u * 4u * 4u);
    auto sl_lno = arena.alloc(static_cast<VkDeviceSize>(ntiles) * 8u * 4u * 32u * 16u);
    auto sl_lut = arena.alloc(4096u * 2u);
    auto sl_tau = arena.alloc(V_lno * 4u);
    auto sl_sup = arena.alloc(256u);
    auto sl_pv = arena.alloc(7u * 16u * 4u);
    auto sl_pi = arena.alloc(7u * 16u * 4u);
    auto sl_tv = arena.alloc(7u * 16u * 4u);
    auto sl_ti = arena.alloc(7u * 16u * 4u);

    std::vector<float> h_hf(7 * 2048), h_tau(V_lno);
    for (size_t i = 0; i < h_hf.size(); ++i) h_hf[i] = det_val(610, i, 0.7f);
    for (int i = 0; i < V_lno; ++i) h_tau[static_cast<size_t>(i)] = 0.02f + 0.001f * static_cast<float>(i);
    const auto h_sg = q4_vk_mulberry32_signs(2048, 0, 7u);

    // Deterministic packed 2xi8 LUT [4096] u16 & packed K=8 lno [ntiles, 8, 4, 32] uvec4
    std::vector<uint16_t> h_lut(4096);
    for (int s = 0; s < 4096; ++s) {
      const int8_t a = static_cast<int8_t>(std::round(det_val(611, static_cast<size_t>(2 * s), 60.0f)));
      const int8_t b = static_cast<int8_t>(std::round(det_val(611, static_cast<size_t>(2 * s + 1), 60.0f)));
      h_lut[static_cast<size_t>(s)] =
          static_cast<uint16_t>(static_cast<uint8_t>(a)) | (static_cast<uint16_t>(static_cast<uint8_t>(b)) << 8u);
    }
    std::vector<uint32_t> h_lno(static_cast<size_t>(ntiles) * 8u * 4u * 32u * 4u);
    for (size_t i = 0; i < h_lno.size(); ++i) {
      uint64_t z = 0x123456789ABCDEF0ULL + i * 0x9E3779B97F4A7C15ULL;
      z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
      h_lno[i] = static_cast<uint32_t>(z ^ (z >> 31));
    }

    xfer.upload(sl_hf, h_hf.data(), sl_hf.size);
    xfer.upload(sl_sg, h_sg.data(), h_sg.size());
    xfer.upload(sl_lno, h_lno.data(), sl_lno.size);
    xfer.upload(sl_lut, h_lut.data(), sl_lut.size);
    xfer.upload(sl_tau, h_tau.data(), sl_tau.size);
    xfer.fill(sl_sup, 0u);

    struct H512Push { uint32_t M, _p; };
    struct LnoPush { uint32_t V, ng, sup_on, sup_w; float mul; uint32_t _p; };
    struct MrgPush { uint32_t ng, _p; };
    const auto& p_h512 = ps.embedded("shaders/dflash2/dfl_h512_quant", 4, sizeof(H512Push));
    const auto& p_lno = ps.embedded("shaders/dflash2/dfl_lmhead_top16_lnord", 8, sizeof(LnoPush));
    const auto& p_mrg = ps.embedded("shaders/dflash2/dfl_top16_merge", 4, sizeof(MrgPush));

    H512Push hpc{7u, 0u};
    LnoPush lpc{static_cast<uint32_t>(V_lno), 1u, 0u, 0u, 1.0f, 0u};
    MrgPush mpc{1u, 0u};

    cb.begin();
    cb.dispatch(p_h512, {sl_hf.view(), sl_sg.view(), sl_qx.view(), sl_al.view()}, &hpc, sizeof(hpc), 7u, 1u, 1u);
    cb.barrier_compute_to_compute();
    cb.dispatch(p_lno, {sl_lno.view(), sl_lut.view(), sl_tau.view(), sl_qx.view(), sl_al.view(), sl_sup.view(),
                        sl_pv.view(), sl_pi.view()}, &lpc, sizeof(lpc), 1u, 1u, 1u);
    cb.barrier_compute_to_compute();
    cb.dispatch(p_mrg, {sl_pv.view(), sl_pi.view(), sl_tv.view(), sl_ti.view()}, &mpc, sizeof(mpc), 7u, 1u, 1u);
    cb.barrier_compute_to_transfer();
    cb.submit_and_wait();

    std::vector<float> got_tv(7 * 16), got_al(7 * 4);
    std::vector<int32_t> got_ti(7 * 16);
    std::vector<int8_t> got_qx(7 * 2048);
    xfer.download(sl_tv, got_tv.data(), sl_tv.size);
    xfer.download(sl_ti, got_ti.data(), sl_ti.size);
    xfer.download(sl_al, got_al.data(), sl_al.size);
    xfer.download(sl_qx, got_qx.data(), sl_qx.size);

    // CPU oracle: H512 FWHT + decode LNORD K=8 tiles -> exact dot products
    auto cpu_fwht512 = [](std::vector<double>& v) {
      for (int h = 1; h < 512; h <<= 1) {
        for (int i = 0; i < 512; i += 2 * h) {
          for (int j = 0; j < h; ++j) {
            const double a = v[static_cast<size_t>(i + j)];
            const double b = v[static_cast<size_t>(i + j + h)];
            v[static_cast<size_t>(i + j)] = a + b;
            v[static_cast<size_t>(i + j + h)] = a - b;
          }
        }
      }
      for (double& x : v) x *= double(kLnordK512);
    };

    std::vector<int8_t> ref_qx(7 * 2048);
    std::vector<double> ref_al(7 * 4);
    for (int j = 0; j < 7; ++j) {
      for (int grp = 0; grp < 4; ++grp) {
        std::vector<double> blk(512);
        for (int k = 0; k < 512; ++k) {
          blk[static_cast<size_t>(k)] = double(h_hf[j * 2048 + grp * 512 + k]) * double(h_sg[static_cast<size_t>(grp * 512 + k)]);
        }
        cpu_fwht512(blk);
        float amax = 0.0f;
        for (int k = 0; k < 512; ++k) {
          blk[static_cast<size_t>(k)] = double(q4_vk_f16_to_f32(q4_vk_f32_to_f16(static_cast<float>(blk[static_cast<size_t>(k)]))));
          amax = std::max(amax, std::fabs(static_cast<float>(blk[static_cast<size_t>(k)])));
        }
        const float al_f32 = amax / 127.0f;
        ref_al[static_cast<size_t>(j * 4 + grp)] = double(al_f32);
        for (int k = 0; k < 512; ++k) {
          const float rf = (al_f32 > 0.0f) ? (static_cast<float>(blk[static_cast<size_t>(k)]) / al_f32) : 0.0f;
          ref_qx[static_cast<size_t>(j * 2048 + grp * 512 + k)] =
              static_cast<int8_t>(std::max(-127, std::min(127, static_cast<int>(std::nearbyint(rf)))));
        }
      }
    }
    const double err_al = rel_l2(got_al, ref_al);
    int qx_diff = 0, qx_max_diff = 0;
    for (size_t i = 0; i < got_qx.size(); ++i) {
      const int d = std::abs(int(got_qx[i]) - int(ref_qx[i]));
      if (d > 0) ++qx_diff;
      if (d > qx_max_diff) qx_max_diff = d;
    }

    // Decode all V_lno rows x 2048 weights from packed h_lno + h_lut
    std::vector<int8_t> dec_w(V_lno * 2048, 0);
    auto pair_bytes = [&](uint32_t p, uint32_t q, int8_t out4[4]) {
      const uint32_t W = q | (p << 4u);
      const uint16_t u0 = h_lut[W & 0xFFFu];
      const uint16_t u1 = h_lut[(W >> 8u) & 0xFFFu];
      out4[0] = static_cast<int8_t>(u0 & 0xFFu);
      out4[1] = static_cast<int8_t>(u0 >> 8u);
      out4[2] = static_cast<int8_t>(u1 & 0xFFu);
      out4[3] = static_cast<int8_t>(u1 >> 8u);
    };
    for (int tile = 0; tile < ntiles; ++tile) {
      for (int bi = 0; bi < 8; ++bi) {
        const int grp = bi >> 1, blk = bi & 1;
        for (int gi = 0; gi < 8; ++gi) {
          uint32_t prev_c0 = 0, prev_c1 = 0;
          for (int tig = 0; tig < 4; ++tig) {
            const int lane = gi * 4 + tig;
            const size_t sp = (static_cast<size_t>(tile) * 1024u + static_cast<size_t>(bi) * 128u + static_cast<size_t>(lane)) * 4u;
            uint32_t w[16];
            for (int u = 0; u < 4; ++u) {
              for (int c = 0; c < 4; ++c) w[4 * u + c] = h_lno[sp + static_cast<size_t>(u) * 32u * 4u + static_cast<size_t>(c)];
            }
            uint32_t q0 = (tig != 0) ? prev_c0 : 0u;
            uint32_t q1 = (tig != 0) ? prev_c1 : 0u;
            prev_c0 = w[7] >> 28u;
            prev_c1 = w[15] >> 28u;
            for (int m = 0; m < 8; ++m) {
              const uint32_t f0 = w[m], f1 = w[8 + m];
              const uint32_t p10 = f0 & 0xFFFFu, p20 = f0 >> 16u;
              const uint32_t p11 = f1 & 0xFFFFu, p21 = f1 >> 16u;
              int8_t a0[4], a2[4], a1[4], a3[4];
              pair_bytes(p10, q0, a0);
              pair_bytes(p20, p10 >> 12u, a2);
              pair_bytes(p11, q1, a1);
              pair_bytes(p21, p11 >> 12u, a3);
              q0 = p20 >> 12u;
              q1 = p21 >> 12u;
              const int col0 = grp * 512 + blk * 256 + tig * 64 + m * 8;
              const int r0 = tile * 16 + gi;
              const int r1 = r0 + 8;
              for (int k = 0; k < 4; ++k) {
                dec_w[static_cast<size_t>(r0 * 2048 + col0 + k)] = a0[k];
                dec_w[static_cast<size_t>(r0 * 2048 + col0 + 4 + k)] = a2[k];
                dec_w[static_cast<size_t>(r1 * 2048 + col0 + k)] = a1[k];
                dec_w[static_cast<size_t>(r1 * 2048 + col0 + 4 + k)] = a3[k];
              }
            }
          }
        }
      }
    }
    std::vector<double> ref_tv(7 * 16);
    std::vector<int32_t> ref_ti(7 * 16);
    for (int j = 0; j < 7; ++j) {
      std::vector<std::pair<double, int32_t>> scored;
      for (int v = 0; v < V_lno; ++v) {
        double pacc = 0.0;
        for (int grp = 0; grp < 4; ++grp) {
          int32_t dp = 0;
          for (int k = 0; k < 512; ++k) {
            dp += int32_t(dec_w[static_cast<size_t>(v * 2048 + grp * 512 + k)]) *
                  int32_t(ref_qx[static_cast<size_t>(j * 2048 + grp * 512 + k)]);
          }
          pacc += ref_al[static_cast<size_t>(j * 4 + grp)] * double(dp);
        }
        scored.push_back({pacc * double(h_tau[static_cast<size_t>(v)]), v});
      }
      std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) {
        return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
      });
      for (int t = 0; t < 16; ++t) {
        ref_tv[static_cast<size_t>(j * 16 + t)] = scored[static_cast<size_t>(t)].first;
        ref_ti[static_cast<size_t>(j * 16 + t)] = scored[static_cast<size_t>(t)].second;
      }
    }
    const double err_lno = rel_l2(got_tv, ref_tv);
    for (int i = 0; i < 7 * 16; ++i) {
      require(got_ti[static_cast<size_t>(i)] == ref_ti[static_cast<size_t>(i)], "LNORD K=8 top16 ID exact match");
    }
    std::printf("  dfl lmhead_lnord_k8 (h512_al relL2=%.3e, qx_diff=%d/%zu max=%d, top16 relL2=%.3e, 112/112 IDs exact)\n",
                err_al, qx_diff, got_qx.size(), qx_max_diff, err_lno);
    require(err_al < 1e-4 && err_lno < 1e-4, "dfl lmhead_lnord_k8 relL2 < 1e-4");
  }

  // 3b. Synthetic full-pipeline YQD2 (BF16, V=256) end-to-end oracle:
  //     commit_kv (2 chunks) + save_kv/restore_kv bitwise + draft_block + suppress_bits!
  {
    constexpr int V_syn = 256;
    constexpr int mask_id = 250;
    const fs::path yqd2_path = tmp_dir / "syn_dflash2.yskn";

    // Deterministic compact weights in BF16 (fast CPU FP64 oracle: use sparse non-zero columns in big mats or small values)
    struct YqdTensor {
      std::string name;
      int dtype = 1;  // BF16
      std::vector<int> shape;
      std::vector<uint16_t> bf16;
    };
    std::vector<YqdTensor> yt;
    auto add_bf = [&](const std::string& name, std::vector<int> sh, uint64_t seed, float sc, bool sparse_big = false) {
      size_t n = 1;
      for (int d : sh) n *= static_cast<size_t>(d);
      std::vector<uint16_t> v(n, 0u);
      if (!sparse_big) {
        for (size_t i = 0; i < n; ++i) v[i] = q4_vk_f32_to_bf16(det_val(seed, i, sc));
      } else {
        // Populate first 64 cols of every row + diagonal stride so CPU oracle is <20ms while exercising all tiles
        const int rows = sh[0];
        const int cols = sh[1];
        for (int r = 0; r < rows; ++r) {
          for (int c = 0; c < cols; c += 32) {
            const size_t idx = static_cast<size_t>(r) * static_cast<size_t>(cols) + static_cast<size_t>(c);
            v[idx] = q4_vk_f32_to_bf16(det_val(seed, idx, sc));
          }
        }
      }
      yt.push_back({name, 1, std::move(sh), std::move(v)});
    };

    auto add_norm_bf = [&](const std::string& name, int n, uint64_t seed) {
      std::vector<uint16_t> v(static_cast<size_t>(n));
      for (int i = 0; i < n; ++i) v[static_cast<size_t>(i)] = q4_vk_f32_to_bf16(1.0f + det_val(seed, static_cast<size_t>(i), 0.15f));
      yt.push_back({name, 1, {n}, std::move(v)});
    };

    add_bf("fc", {2048, 10240}, 100, 0.05f, /*sparse_big=*/true);
    add_norm_bf("hidden_norm", 2048, 101);
    add_norm_bf("norm", 2048, 102);

    for (int l = 0; l < 5; ++l) {
      const std::string pf = "layers." + std::to_string(l) + ".";
      const uint64_t base = static_cast<uint64_t>(l + 1) * 1000u;
      add_norm_bf(pf + "ln1", 2048, base + 1);
      add_norm_bf(pf + "ln2", 2048, base + 2);
      add_norm_bf(pf + "q_norm", 128, base + 3);
      add_norm_bf(pf + "k_norm", 128, base + 4);
      add_bf(pf + "abase", {2, 2, 2048}, base + 5, 0.25f);
      add_bf(pf + "mbase", {2, 2, 2048}, base + 6, 0.25f);
      add_bf(pf + "akp", {512, 2048}, base + 7, 0.05f, true);
      add_bf(pf + "mkp", {512, 2048}, base + 8, 0.05f, true);
      add_bf(pf + "qkv", {2560, 2048}, base + 9, 0.05f, true);
      add_bf(pf + "o", {2048, 2048}, base + 10, 0.05f, true);
      add_bf(pf + "gate_up", {12288, 2048}, base + 11, 0.05f, true);
      add_bf(pf + "down", {2048, 6144}, base + 12, 0.05f, true);
    }
    add_bf("sel.hp", {256, 2048}, 9001, 0.08f, true);
    add_bf("sel.pred", {V_syn, 256}, 9002, 0.15f);
    add_bf("sel.succ", {V_syn, 256}, 9003, 0.15f);

    // Serialize YQD2 container
    nlohmann::json root;
    root["model"] = {
        {"arch", "qwen4_dflash2"},
        {"mode", "bf16"},
        {"layers", 5},
        {"hidden", 2048},
        {"intermediate", 6144},
        {"heads", 16},
        {"kv_heads", 2},
        {"head_dim", 128},
        {"vocab", V_syn},
        {"eps", 1e-6f},
        {"rope_theta", 10000000.0f},
        {"sliding_window", 2048},
        {"is_causal", true},
        {"block_size", 8},
        {"mask_token_id", mask_id},
        {"target_layer_ids", {19, 23, 27, 31, 35}},
        {"conv_taps", 2},
        {"conv_group_size", 16},
        {"selector_rank", 256},
        {"selector_top_k", 16},
        {"output_multiplier", 1.0f},
    };

    // First pass to compute header size with padded 64B data alignment
    auto build_json = [&](uint64_t data_base) {
      nlohmann::json arr = nlohmann::json::array();
      uint64_t off = data_base;
      for (const auto& t : yt) {
        const uint64_t nb = t.bf16.size() * 2u;
        arr.push_back({{"name", t.name}, {"dtype", t.dtype}, {"shape", t.shape}, {"offset", off}, {"bytes", nb}});
        off = (off + nb + 63u) & ~uint64_t(63u);
      }
      nlohmann::json r = root;
      r["tensors"] = arr;
      return std::make_pair(r.dump(), off - data_base);
    };
    uint64_t data_off = 32768;
    auto [jstr, data_sz] = build_json(data_off);
    require(32u + jstr.size() <= data_off, "yqd2 header fits");
    {
      std::ofstream f(yqd2_path, std::ios::binary | std::ios::trunc);
      f.write("YQD2", 4);
      uint32_t ver = 1;
      uint64_t jlen = jstr.size();
      f.write(reinterpret_cast<const char*>(&ver), 4);
      f.write(reinterpret_cast<const char*>(&jlen), 8);
      f.write(reinterpret_cast<const char*>(&data_off), 8);
      f.write(reinterpret_cast<const char*>(&data_sz), 8);
      f.write(jstr.data(), static_cast<std::streamsize>(jstr.size()));
      std::vector<uint8_t> pad(static_cast<size_t>(data_off - 32u - jlen), 0u);
      if (!pad.empty()) f.write(reinterpret_cast<const char*>(pad.data()), static_cast<std::streamsize>(pad.size()));
      for (const auto& t : yt) {
        const size_t nb = t.bf16.size() * 2u;
        f.write(reinterpret_cast<const char*>(t.bf16.data()), static_cast<std::streamsize>(nb));
        const size_t pad_b = ((nb + 63u) & ~size_t(63u)) - nb;
        if (pad_b > 0) {
          std::vector<uint8_t> z(pad_b, 0u);
          f.write(reinterpret_cast<const char*>(z.data()), static_cast<std::streamsize>(pad_b));
        }
      }
    }

    // Build synthetic target embed & lm_head (BF16 [256, 2048])
    yskn_vk::rt::Arena target_arena(ctx, 16ull << 20, "test_dfl_target", yskn_vk::rt::MemKind::Device);
    std::vector<uint16_t> h_emb(V_syn * 2048), h_lmh(V_syn * 2048);
    for (size_t i = 0; i < h_emb.size(); ++i) h_emb[i] = q4_vk_f32_to_bf16(det_val(7701, i, 0.5f));
    for (size_t i = 0; i < h_lmh.size(); ++i) h_lmh[i] = q4_vk_f32_to_bf16(det_val(7702, i, 0.3f));

    Q4VkWeight emb_w{};
    emb_w.dtype = yskn_q4::DT_BF16;
    emb_w.rows = V_syn;
    emb_w.cols = 2048;
    emb_w.data = target_arena.alloc(h_emb.size() * 2u);
    xfer.upload(emb_w.data, h_emb.data(), h_emb.size() * 2u);

    Q4VkWeight lmh_w{};
    lmh_w.dtype = yskn_q4::DT_BF16;
    lmh_w.rows = V_syn;
    lmh_w.cols = 2048;
    lmh_w.data = target_arena.alloc(h_lmh.size() * 2u);
    xfer.upload(lmh_w.data, h_lmh.data(), h_lmh.size() * 2u);

    Q4VkDFlash2 dfl(ctx, ps, xfer);
    dfl.init(yqd2_path.string(), emb_w, 16);
    require(dfl.block_size() == 8 && dfl.mask_token_id() == mask_id && dfl.kv_pos() == 0, "syn yqd2 meta");
    require(dfl.tap_slot(19) == 0 && dfl.tap_slot(35) == 4 && dfl.tap_slot(18) == -1, "tap_slot");

    // Capture 3 context tokens (4-stream on slot 0, 1-stream on slots 1..4) and commit_kv
    auto sl_h4 = target_arena.alloc(3u * 8192u * 4u);
    auto sl_h1 = target_arena.alloc(3u * 2048u * 4u);
    std::vector<float> h4(3 * 8192), h1(3 * 2048);
    for (size_t i = 0; i < h4.size(); ++i) h4[i] = det_val(8801, i, 0.8f);
    for (size_t i = 0; i < h1.size(); ++i) h1[i] = det_val(8802, i, 0.8f);
    xfer.upload(sl_h4, h4.data(), sl_h4.size);
    xfer.upload(sl_h1, h1.data(), sl_h1.size);

    cb.begin();
    dfl.capture_tap(cb, 19, sl_h4, 3, 0);
    for (int lid : {23, 27, 31, 35}) dfl.capture_tap_1stream(cb, lid, sl_h1, 3, 0);
    dfl.commit_kv(cb, 3, 0);
    cb.submit_and_wait();
    require(dfl.kv_pos() == 3, "kv_pos == 3");

    // CPU FP64 oracle for commit_kv!
    auto get_yt = [&](const std::string& name) -> const YqdTensor& {
      for (const auto& t : yt) if (t.name == name) return t;
      throw std::runtime_error("missing yt: " + name);
    };
    std::vector<uint8_t> snap1(Q4VkDFlash2::kv_snapshot_bytes());
    dfl.save_kv_snapshot(snap1.data());

    {
      // Verify commit_kv ring values for pos 0..2 against CPU FP64 oracle
      const auto& t_fc = get_yt("fc");
      const auto& t_hn = get_yt("hidden_norm");
      std::vector<double> rope_inv(64);
      for (int i = 0; i < 64; ++i) rope_inv[static_cast<size_t>(i)] = std::pow(10000000.0, -double(2 * i) / 128.0);

      std::vector<float> got_kv_active;
      std::vector<double> ref_kv_active;
      const uint16_t* snap16 = reinterpret_cast<const uint16_t*>(snap1.data());
      constexpr size_t kPlaneU16 = 2u * 2048u * 128u;

      std::vector<std::array<double, 2048>> ctx_h(3);
      for (int m = 0; m < 3; ++m) {
        std::vector<double> tap(10240, 0.0);
        for (int c = 0; c < 2048; ++c) {
          const float mean4 = 0.25f * ((h4[m * 8192 + c] + h4[m * 8192 + 2048 + c]) +
                                       (h4[m * 8192 + 4096 + c] + h4[m * 8192 + 6144 + c]));
          tap[static_cast<size_t>(c)] = double(q4_vk_bf16_to_f32(q4_vk_f32_to_bf16(mean4)));
          const double v1 = double(q4_vk_bf16_to_f32(q4_vk_f32_to_bf16(h1[m * 2048 + c])));
          for (int s = 1; s < 5; ++s) tap[static_cast<size_t>(s * 2048 + c)] = v1;
        }
        double ss = 0.0;
        std::array<double, 2048> yfc{};
        for (int r = 0; r < 2048; ++r) {
          double acc = 0.0;
          for (int c = 0; c < 10240; c += 32) {
            acc += tap[static_cast<size_t>(c)] * double(q4_vk_bf16_to_f32(t_fc.bf16[static_cast<size_t>(r) * 10240u + c]));
          }
          yfc[static_cast<size_t>(r)] = acc;
          ss += acc * acc;
        }
        const double inv = 1.0 / std::sqrt(ss / 2048.0 + 1e-6);
        for (int r = 0; r < 2048; ++r) {
          const float v = static_cast<float>(yfc[static_cast<size_t>(r)] * inv * double(q4_vk_bf16_to_f32(t_hn.bf16[static_cast<size_t>(r)])));
          ctx_h[static_cast<size_t>(m)][static_cast<size_t>(r)] = double(q4_vk_bf16_to_f32(q4_vk_f32_to_bf16(v)));
        }
      }

      for (int l = 0; l < 5; ++l) {
        const auto& t_qkv = get_yt("layers." + std::to_string(l) + ".qkv");
        const auto& t_kn = get_yt("layers." + std::to_string(l) + ".k_norm");
        const uint16_t* rk_l = snap16 + static_cast<size_t>(2 * l + 0) * kPlaneU16;
        const uint16_t* rv_l = snap16 + static_cast<size_t>(2 * l + 1) * kPlaneU16;
        for (int m = 0; m < 3; ++m) {
          double kv[512];
          for (int r = 0; r < 512; ++r) {
            double acc = 0.0;
            const size_t row_off = static_cast<size_t>(2048 + r) * 2048u;
            for (int c = 0; c < 2048; c += 32) {
              acc += ctx_h[static_cast<size_t>(m)][static_cast<size_t>(c)] *
                     double(q4_vk_bf16_to_f32(t_qkv.bf16[row_off + static_cast<size_t>(c)]));
            }
            kv[r] = acc;
          }
          for (int h = 0; h < 2; ++h) {
            double ss = 0.0;
            for (int d = 0; d < 128; ++d) ss += kv[h * 128 + d] * kv[h * 128 + d];
            const double rr = 1.0 / std::sqrt(ss / 128.0 + 1e-6);
            double vn[128];
            for (int d = 0; d < 128; ++d) {
              vn[d] = rr * kv[h * 128 + d] * double(q4_vk_bf16_to_f32(t_kn.bf16[static_cast<size_t>(d)]));
            }
            for (int d = 0; d < 128; ++d) {
              const int i = d & 63;
              const double ang = double(m) * rope_inv[static_cast<size_t>(i)];
              const double kr = (d < 64) ? (vn[d] * std::cos(ang) - vn[d + 64] * std::sin(ang))
                                         : (vn[d] * std::cos(ang) + vn[d - 64] * std::sin(ang));
              const size_t off = (static_cast<size_t>(h) * 2048u + static_cast<size_t>(m)) * 128u + static_cast<size_t>(d);
              got_kv_active.push_back(q4_vk_bf16_to_f32(rk_l[off]));
              ref_kv_active.push_back(double(q4_vk_bf16_to_f32(q4_vk_f32_to_bf16(static_cast<float>(kr)))));
              got_kv_active.push_back(q4_vk_bf16_to_f32(rv_l[off]));
              ref_kv_active.push_back(double(q4_vk_bf16_to_f32(q4_vk_f32_to_bf16(static_cast<float>(kv[256 + h * 128 + d])))));
            }
          }
        }
      }
      const double err_kv = rel_l2(got_kv_active, ref_kv_active);
      std::printf("  dfl commit_kv (5L BF16 ring) relL2=%.3e\n", err_kv);
      require(err_kv < 1e-4, "dfl commit_kv relL2 < 1e-4");
    }

    // Mutate KV, then restore_kv_snapshot and assert bitwise 10.0 MiB equality
    cb.begin();
    dfl.commit_kv(cb, 2, 3);
    cb.submit_and_wait();
    require(dfl.kv_pos() == 5, "kv_pos == 5 after second commit");

    dfl.restore_kv_snapshot(snap1.data(), 3);
    require(dfl.kv_pos() == 3, "kv_pos restored to 3");
    std::vector<uint8_t> snap2(Q4VkDFlash2::kv_snapshot_bytes());
    dfl.save_kv_snapshot(snap2.data());
    require(std::memcmp(snap1.data(), snap2.data(), snap1.size()) == 0, "DFlash2 KV snapshot bitwise identical");

    // Run draft_block with cb idle AND with cb already recording -> identical tokens!
    int32_t out_idle[7] = {}, out_rec[7] = {};
    dfl.draft_block(cb, 7, 3, out_idle, lmh_w);
    cb.begin();
    dfl.draft_block(cb, 7, 3, out_rec, lmh_w);
    require(cb.recording(), "draft_block preserves cb.recording()==true");
    cb.submit_and_wait();
    for (int j = 0; j < 7; ++j) {
      require(out_idle[j] >= 0 && out_idle[j] < V_syn, "syn draft token in range");
      require(out_idle[j] == out_rec[j], "draft_block idle vs recording bitwise equal");
    }

    // Complete 5-layer CPU FP64 oracle for synthetic YQD2 draft_block(prev_tok=7, pos=3)!
    {
      auto bf_round = [](double x) -> double { return double(q4_vk_bf16_to_f32(q4_vk_f32_to_bf16(static_cast<float>(x)))); };
      auto rms2048 = [&](const std::array<double, 2048>& x, const YqdTensor& w) {
        double ss = 0.0;
        for (int c = 0; c < 2048; ++c) ss += x[static_cast<size_t>(c)] * x[static_cast<size_t>(c)];
        const double r = 1.0 / std::sqrt(ss / 2048.0 + 1e-6);
        std::array<double, 2048> y{};
        for (int c = 0; c < 2048; ++c) y[static_cast<size_t>(c)] = x[static_cast<size_t>(c)] * r * double(q4_vk_bf16_to_f32(w.bf16[static_cast<size_t>(c)]));
        return y;
      };
      auto matvec_sparse = [](const std::vector<double>& x, const YqdTensor& W, int N, int K) {
        std::vector<double> y(static_cast<size_t>(N), 0.0);
        for (int r = 0; r < N; ++r) {
          double acc = 0.0;
          const size_t roff = static_cast<size_t>(r) * static_cast<size_t>(K);
          for (int c = 0; c < K; c += 32) {
            acc += x[static_cast<size_t>(c)] * double(q4_vk_bf16_to_f32(W.bf16[roff + static_cast<size_t>(c)]));
          }
          y[static_cast<size_t>(r)] = acc;
        }
        return y;
      };
      std::vector<double> rope_inv(64);
      for (int i = 0; i < 64; ++i) rope_inv[static_cast<size_t>(i)] = std::pow(10000000.0, -double(2 * i) / 128.0);
      auto norm_rope = [&](const double* x, const YqdTensor& w, int p) {
        double ss = 0.0;
        for (int d = 0; d < 128; ++d) ss += x[d] * x[d];
        const double rr = 1.0 / std::sqrt(ss / 128.0 + 1e-6);
        std::array<double, 128> vn{}, vo{};
        for (int d = 0; d < 128; ++d) vn[static_cast<size_t>(d)] = rr * x[d] * double(q4_vk_bf16_to_f32(w.bf16[static_cast<size_t>(d)]));
        for (int d = 0; d < 128; ++d) {
          const double ang = double(p) * rope_inv[static_cast<size_t>(d & 63)];
          vo[static_cast<size_t>(d)] = (d < 64) ? (vn[static_cast<size_t>(d)] * std::cos(ang) - vn[static_cast<size_t>(d + 64)] * std::sin(ang))
                                                : (vn[static_cast<size_t>(d)] * std::cos(ang) + vn[static_cast<size_t>(d - 64)] * std::sin(ang));
        }
        return vo;
      };

      std::array<std::array<double, 2048>, 8> h{};
      std::array<std::array<double, 2048>, 8> x1{};
      for (int m = 0; m < 8; ++m) {
        const int tok = (m == 0) ? 7 : mask_id;
        for (int c = 0; c < 2048; ++c) h[static_cast<size_t>(m)][static_cast<size_t>(c)] = double(q4_vk_bf16_to_f32(h_emb[static_cast<size_t>(tok) * 2048u + c]));
        x1[static_cast<size_t>(m)] = rms2048(h[static_cast<size_t>(m)], get_yt("layers.0.ln1"));
      }
      const uint16_t* snap16 = reinterpret_cast<const uint16_t*>(snap1.data());
      constexpr size_t kPlaneU16 = 2u * 2048u * 128u;

      for (int l = 0; l < 5; ++l) {
        const std::string pf = "layers." + std::to_string(l) + ".";
        const auto& akp = get_yt(pf + "akp");
        const auto& abase = get_yt(pf + "abase");
        const auto& qkv_w = get_yt(pf + "qkv");
        const auto& qn = get_yt(pf + "q_norm");
        const auto& kn = get_yt(pf + "k_norm");
        const auto& o_w = get_yt(pf + "o");
        const auto& ln2 = get_yt(pf + "ln2");
        const auto& mkp = get_yt(pf + "mkp");
        const auto& mbase = get_yt(pf + "mbase");
        const auto& gu_w = get_yt(pf + "gate_up");
        const auto& down_w = get_yt(pf + "down");

        // Attention subblock
        std::array<std::vector<double>, 8> dyn, qkv;
        for (int m = 0; m < 8; ++m) {
          std::vector<double> xb(2048);
          for (int c = 0; c < 2048; ++c) xb[static_cast<size_t>(c)] = bf_round(x1[static_cast<size_t>(m)][static_cast<size_t>(c)]);
          dyn[static_cast<size_t>(m)] = matvec_sparse(xb, akp, 512, 2048);
        }
        std::array<std::array<std::array<double, 128>, 16>, 8> Q{};
        std::array<std::array<std::array<double, 128>, 2>, 8> Kb{}, Vb{};
        for (int m = 0; m < 8; ++m) {
          std::vector<double> xin(2048);
          for (int c = 0; c < 2048; ++c) {
            const int g = c >> 4;
            double v = (double(q4_vk_bf16_to_f32(abase.bf16[static_cast<size_t>(c)])) + dyn[static_cast<size_t>(m)][static_cast<size_t>(g)]) * x1[static_cast<size_t>(m)][static_cast<size_t>(c)];
            if (m > 0) v += (double(q4_vk_bf16_to_f32(abase.bf16[static_cast<size_t>(2048 + c)])) + dyn[static_cast<size_t>(m)][static_cast<size_t>(128 + g)]) * x1[static_cast<size_t>(m - 1)][static_cast<size_t>(c)];
            xin[static_cast<size_t>(c)] = bf_round(v);
          }
          qkv[static_cast<size_t>(m)] = matvec_sparse(xin, qkv_w, 2560, 2048);
          for (int hq = 0; hq < 16; ++hq) Q[static_cast<size_t>(m)][static_cast<size_t>(hq)] = norm_rope(&qkv[static_cast<size_t>(m)][static_cast<size_t>(hq * 128)], qn, 3 + m);
          for (int hk = 0; hk < 2; ++hk) {
            Kb[static_cast<size_t>(m)][static_cast<size_t>(hk)] = norm_rope(&qkv[static_cast<size_t>(m)][static_cast<size_t>(2048 + hk * 128)], kn, 3 + m);
            for (int d = 0; d < 128; ++d) Vb[static_cast<size_t>(m)][static_cast<size_t>(hk)][static_cast<size_t>(d)] = qkv[static_cast<size_t>(m)][static_cast<size_t>(2304 + hk * 128 + d)];
          }
        }
        const uint16_t* rk_l = snap16 + static_cast<size_t>(2 * l + 0) * kPlaneU16;
        const uint16_t* rv_l = snap16 + static_cast<size_t>(2 * l + 1) * kPlaneU16;
        std::array<std::vector<double>, 8> proj;
        for (int m = 0; m < 8; ++m) {
          std::vector<double> ao(2048, 0.0);
          for (int hq = 0; hq < 16; ++hq) {
            const int g = hq >> 3;
            std::vector<double> scs;
            for (int kp = 0; kp < 3; ++kp) {
              double dt = 0.0;
              for (int d = 0; d < 128; ++d) dt += Q[static_cast<size_t>(m)][static_cast<size_t>(hq)][static_cast<size_t>(d)] * double(q4_vk_bf16_to_f32(rk_l[(g * 2048 + kp) * 128 + d]));
              scs.push_back(dt / std::sqrt(128.0));
            }
            for (int j = 0; j <= m; ++j) {
              double dt = 0.0;
              for (int d = 0; d < 128; ++d) dt += Q[static_cast<size_t>(m)][static_cast<size_t>(hq)][static_cast<size_t>(d)] * Kb[static_cast<size_t>(j)][static_cast<size_t>(g)][static_cast<size_t>(d)];
              scs.push_back(dt / std::sqrt(128.0));
            }
            double mx = *std::max_element(scs.begin(), scs.end());
            double lsum = 0.0;
            for (double& s : scs) { s = std::exp(s - mx); lsum += s; }
            for (int d = 0; d < 128; ++d) {
              double av = 0.0;
              for (int kp = 0; kp < 3; ++kp) av += scs[static_cast<size_t>(kp)] * double(q4_vk_bf16_to_f32(rv_l[(g * 2048 + kp) * 128 + d]));
              for (int j = 0; j <= m; ++j) av += scs[static_cast<size_t>(3 + j)] * Vb[static_cast<size_t>(j)][static_cast<size_t>(g)][static_cast<size_t>(d)];
              ao[static_cast<size_t>(hq * 128 + d)] = bf_round(av / lsum);
            }
          }
          proj[static_cast<size_t>(m)] = matvec_sparse(ao, o_w, 2048, 2048);
        }
        for (int m = 0; m < 8; ++m) {
          for (int c = 0; c < 2048; ++c) {
            const int g = c >> 4;
            double v = (double(q4_vk_bf16_to_f32(abase.bf16[static_cast<size_t>(4096 + c)])) + dyn[static_cast<size_t>(m)][static_cast<size_t>(256 + g)]) * proj[static_cast<size_t>(m)][static_cast<size_t>(c)];
            if (m > 0) v += (double(q4_vk_bf16_to_f32(abase.bf16[static_cast<size_t>(6144 + c)])) + dyn[static_cast<size_t>(m)][static_cast<size_t>(384 + g)]) * proj[static_cast<size_t>(m - 1)][static_cast<size_t>(c)];
            h[static_cast<size_t>(m)][static_cast<size_t>(c)] += v;
          }
          x1[static_cast<size_t>(m)] = rms2048(h[static_cast<size_t>(m)], ln2);
        }

        // MLP subblock
        for (int m = 0; m < 8; ++m) {
          std::vector<double> xb(2048);
          for (int c = 0; c < 2048; ++c) xb[static_cast<size_t>(c)] = bf_round(x1[static_cast<size_t>(m)][static_cast<size_t>(c)]);
          dyn[static_cast<size_t>(m)] = matvec_sparse(xb, mkp, 512, 2048);
        }
        for (int m = 0; m < 8; ++m) {
          std::vector<double> xin(2048);
          for (int c = 0; c < 2048; ++c) {
            const int g = c >> 4;
            double v = (double(q4_vk_bf16_to_f32(mbase.bf16[static_cast<size_t>(c)])) + dyn[static_cast<size_t>(m)][static_cast<size_t>(g)]) * x1[static_cast<size_t>(m)][static_cast<size_t>(c)];
            if (m > 0) v += (double(q4_vk_bf16_to_f32(mbase.bf16[static_cast<size_t>(2048 + c)])) + dyn[static_cast<size_t>(m)][static_cast<size_t>(128 + g)]) * x1[static_cast<size_t>(m - 1)][static_cast<size_t>(c)];
            xin[static_cast<size_t>(c)] = bf_round(v);
          }
          auto gu = matvec_sparse(xin, gu_w, 12288, 2048);
          std::vector<double> act(6144);
          for (int j = 0; j < 6144; ++j) {
            const double gv = gu[static_cast<size_t>(2 * j)], uv = gu[static_cast<size_t>(2 * j + 1)];
            act[static_cast<size_t>(j)] = bf_round((gv / (1.0 + std::exp(-gv))) * uv);
          }
          proj[static_cast<size_t>(m)] = matvec_sparse(act, down_w, 2048, 6144);
        }
        const auto& next_ln = (l + 1 < 5) ? get_yt("layers." + std::to_string(l + 1) + ".ln1") : get_yt("norm");
        for (int m = 0; m < 8; ++m) {
          for (int c = 0; c < 2048; ++c) {
            const int g = c >> 4;
            double v = (double(q4_vk_bf16_to_f32(mbase.bf16[static_cast<size_t>(4096 + c)])) + dyn[static_cast<size_t>(m)][static_cast<size_t>(256 + g)]) * proj[static_cast<size_t>(m)][static_cast<size_t>(c)];
            if (m > 0) v += (double(q4_vk_bf16_to_f32(mbase.bf16[static_cast<size_t>(6144 + c)])) + dyn[static_cast<size_t>(m)][static_cast<size_t>(384 + g)]) * proj[static_cast<size_t>(m - 1)][static_cast<size_t>(c)];
            h[static_cast<size_t>(m)][static_cast<size_t>(c)] += v;
          }
          if (l + 1 < 5 || m > 0) {
            x1[static_cast<size_t>(m)] = rms2048(h[static_cast<size_t>(m)], next_ln);
          }
        }
      }

      // Final LM head + sel.hp + CandidateSelector walk on slots m = 1..7
      const auto& t_hp = get_yt("sel.hp");
      const auto& t_pred = get_yt("sel.pred");
      const auto& t_succ = get_yt("sel.succ");
      int32_t pred = 7;
      for (int j = 0; j < 7; ++j) {
        std::vector<double> xf(2048);
        for (int c = 0; c < 2048; ++c) xf[static_cast<size_t>(c)] = bf_round(x1[static_cast<size_t>(j + 1)][static_cast<size_t>(c)]);
        std::vector<std::pair<double, int32_t>> scs;
        for (int v = 0; v < V_syn; ++v) {
          double acc = 0.0;
          for (int c = 0; c < 2048; ++c) acc += xf[static_cast<size_t>(c)] * double(q4_vk_bf16_to_f32(h_lmh[static_cast<size_t>(v) * 2048u + c]));
          scs.push_back({acc, v});
        }
        std::sort(scs.begin(), scs.end(), [](const auto& a, const auto& b) {
          return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
        });
        auto hp = matvec_sparse(xf, t_hp, 256, 2048);
        double best_sc = -std::numeric_limits<double>::infinity();
        int32_t chosen = scs[0].second;
        for (int c = 0; c < 16; ++c) {
          const int32_t cand = scs[static_cast<size_t>(c)].second;
          double sm = 0.0;
          for (int r = 0; r < 256; ++r) {
            sm += double(q4_vk_bf16_to_f32(t_pred.bf16[static_cast<size_t>(pred) * 256u + r])) * hp[static_cast<size_t>(r)] *
                  double(q4_vk_bf16_to_f32(t_succ.bf16[static_cast<size_t>(cand) * 256u + r]));
          }
          const double tot = scs[static_cast<size_t>(c)].first + sm;
          if (tot > best_sc) { best_sc = tot; chosen = cand; }
        }
        require(out_idle[j] == chosen, "5-layer YQD2 draft_block token " + std::to_string(j) + " exact match to CPU FP64");
        pred = chosen;
      }
      std::printf("  syn YQD2 5-layer draft_block matches CPU FP64 oracle 7/7 exact!\n");
    }

    // Suppress ALL 7 originally drafted token IDs and verify 0 suppressed leaks!
    std::vector<uint32_t> sup_words((V_syn + 31) / 32, 0u);
    for (int j = 0; j < 7; ++j) {
      sup_words[static_cast<size_t>(out_idle[j] >> 5)] |= (1u << (out_idle[j] & 31));
    }
    auto sl_sup = target_arena.alloc(std::max<VkDeviceSize>(sup_words.size() * 4u, 256u));
    xfer.fill(sl_sup, 0u);
    xfer.upload(sl_sup, sup_words.data(), sup_words.size() * 4u);

    int32_t out_sup[7] = {};
    dfl.draft_block(cb, 7, 3, out_sup, lmh_w, sl_sup, true);
    for (int j = 0; j < 7; ++j) {
      require(out_sup[j] >= 0 && out_sup[j] < V_syn, "suppressed draft token in range");
      const bool leaked = (sup_words[static_cast<size_t>(out_sup[j] >> 5)] & (1u << (out_sup[j] & 31))) != 0u;
      require(!leaked, "DFlash2 draft_block MUST respect suppress_bits (0 leaks)");
    }
    std::printf("  syn YQD2 draft=[%d,%d,%d,%d,%d,%d,%d] suppressed=[%d,%d,%d,%d,%d,%d,%d] (0 leaks, KV snap bitwise OK)\n",
                out_idle[0], out_idle[1], out_idle[2], out_idle[3], out_idle[4], out_idle[5], out_idle[6],
                out_sup[0], out_sup[1], out_sup[2], out_sup[3], out_sup[4], out_sup[5], out_sup[6]);
  }

  // 3c. Optional real YQD2 smoke test from YASAKANI_TEST_MODEL_DIR
  {
    std::string real_yqd2;
    if (const char* model_dir_env = std::getenv("YASAKANI_TEST_MODEL_DIR"); model_dir_env && model_dir_env[0]) {
      std::error_code ec;
      const fs::path base(model_dir_env);
      const fs::path cand = base / "q4_dflash2_q8.yskn";
      if (fs::is_regular_file(cand, ec)) {
        real_yqd2 = cand.string();
      } else if (fs::is_directory(base, ec)) {
        for (const auto& entry : fs::directory_iterator(base, ec)) {
          if (!entry.is_regular_file(ec)) continue;
          char magic[4] = {};
          if (std::FILE* f = std::fopen(entry.path().string().c_str(), "rb")) {
            const size_t n = std::fread(magic, 1, 4, f);
            std::fclose(f);
            if (n == 4 && std::memcmp(magic, "YQD2", 4) == 0) {
              real_yqd2 = entry.path().string();
              break;
            }
          }
        }
      }
    }
    if (real_yqd2.empty() || !fs::exists(real_yqd2)) {
      std::printf("  SKIP real YQD2 asset (YASAKANI_TEST_MODEL_DIR unset or q4_dflash2_q8.yskn not present)\n");
    } else {
    const auto meta = q4_vk_dflash2_read_meta(real_yqd2);
    require(meta.layers == 5 && meta.hidden == 2048 && meta.intermediate == 6144 &&
                meta.block_size == 8 && meta.vocab == 248320 && meta.mode == "q8",
            "real YQD2 header fields");

    // Allocate dummy Q8_32 target embed & lm_head ([248320, 2048]) cleanly in a dedicated 512 MiB arena
    // (filled quickly on GPU with vkCmdFillBuffer + a few non-zero rows uploaded so logits are non-trivial).
    constexpr int V_real = kV;
    yskn_vk::rt::Arena dummy_arena(ctx, yskn_vk::rt::kArenaPage512MiB, "test_real_dfl_dummy",
                                   yskn_vk::rt::MemKind::Device);
    Q4VkWeight dummy_emb{};
    dummy_emb.dtype = yskn_q4::DT_Q8_32;
    dummy_emb.rows = V_real;
    dummy_emb.cols = 2048;
    dummy_emb.data = dummy_arena.alloc(static_cast<VkDeviceSize>(V_real) * 2048u);
    dummy_emb.scale = dummy_arena.alloc(static_cast<VkDeviceSize>(V_real) * 64u * sizeof(uint16_t));
    xfer.fill(dummy_emb.data, 0x0503FB02u);  // small packed int8 bytes (2, -5, 3, 5)
    const uint16_t f16_small = q4_vk_f32_to_f16(0.01f);
    const uint32_t f16_pair = static_cast<uint32_t>(f16_small) | (static_cast<uint32_t>(f16_small) << 16u);
    xfer.fill(dummy_emb.scale, f16_pair);

    // Distinct rows for first 64 tokens so top-16 has clear non-tied winners
    std::vector<int8_t> rows64_q(64 * 2048);
    std::vector<uint16_t> rows64_s(64 * 64);
    for (int r = 0; r < 64; ++r) {
      for (int c = 0; c < 2048; ++c) {
        rows64_q[static_cast<size_t>(r * 2048 + c)] =
            static_cast<int8_t>(std::round(det_val(9900 + static_cast<uint64_t>(r), static_cast<size_t>(c), 80.0f)));
      }
      const uint16_t sc = q4_vk_f32_to_f16(0.02f + 0.001f * static_cast<float>(r));
      for (int b = 0; b < 64; ++b) rows64_s[static_cast<size_t>(r * 64 + b)] = sc;
    }
    xfer.upload(dummy_emb.data.sub(0, rows64_q.size()), rows64_q.data(), rows64_q.size());
    xfer.upload(dummy_emb.scale.sub(0, rows64_s.size() * 2u), rows64_s.data(), rows64_s.size() * 2u);

    Q4VkDFlash2 dfl(ctx, ps, xfer);
    dfl.init(real_yqd2, dummy_emb, 16);
    const auto& tids = dfl.target_layer_ids();
    require((tids == std::array<int, 5>{19, 23, 27, 31, 35}), "real target_layer_ids");
    require(dfl.mask_token_id() == 248077 && dfl.block_size() == 8, "real mask_token_id & block_size");
    require(dfl.vram_bytes() > (400ull << 20), "real vram_bytes > 400 MiB");

    auto sl_tap = dummy_arena.alloc(4u * 2048u * sizeof(float));
    std::vector<float> h_tap(4 * 2048);
    for (size_t i = 0; i < h_tap.size(); ++i) h_tap[i] = det_val(12345, i, 0.5f);
    xfer.upload(sl_tap, h_tap.data(), sl_tap.size);

    cb.begin();
    for (int lid : tids) dfl.capture_tap_1stream(cb, lid, sl_tap, 4, 0);
    dfl.commit_kv(cb, 4, 0);
    cb.submit_and_wait();
    require(dfl.kv_pos() == 4, "real commit_kv pos==4");

    int32_t real_toks[7] = {};
    dfl.draft_block(cb, 42, 4, real_toks, dummy_emb);
    for (int j = 0; j < 7; ++j) {
      require(real_toks[j] >= 0 && real_toks[j] < V_real, "real drafted token ID valid");
    }

    // Verify suppression works on real 401 MiB YQD2 + 248320 vocab
    std::vector<uint32_t> sup(static_cast<size_t>(kSuppressWords), 0u);
    for (int j = 0; j < 7; ++j) sup[static_cast<size_t>(real_toks[j] >> 5)] |= (1u << (real_toks[j] & 31));
    auto sl_sup = dummy_arena.alloc(sup.size() * sizeof(uint32_t));
    xfer.upload(sl_sup, sup.data(), sl_sup.size);
    int32_t real_toks_sup[7] = {};
    dfl.draft_block(cb, 42, 4, real_toks_sup, dummy_emb, sl_sup, true);
    for (int j = 0; j < 7; ++j) {
      require(real_toks_sup[j] >= 0 && real_toks_sup[j] < V_real, "real sup drafted token valid");
      require((sup[static_cast<size_t>(real_toks_sup[j] >> 5)] & (1u << (real_toks_sup[j] & 31))) == 0u,
              "real DFlash2 suppress_bits 0 leaks");
    }

    // KV snapshot bitwise roundtrip on real model
    std::vector<uint8_t> s1(Q4VkDFlash2::kv_snapshot_bytes()), s2(Q4VkDFlash2::kv_snapshot_bytes());
    dfl.save_kv_snapshot(s1.data());
    cb.begin();
    dfl.reset(cb);
    cb.submit_and_wait();
    require(dfl.kv_pos() == 0, "real reset kv_pos==0");
    dfl.restore_kv_snapshot(s1.data(), 4);
    require(dfl.kv_pos() == 4, "real restore kv_pos==4");
    dfl.save_kv_snapshot(s2.data());
    require(std::memcmp(s1.data(), s2.data(), s1.size()) == 0, "real KV snapshot bitwise identical");

    std::printf("  PASS real 401 MiB YQD2 (vram=%.1f MiB, draft=[%d,%d,%d,%d,%d,%d,%d], sup_draft=[%d,%d,%d,%d,%d,%d,%d])\n",
                static_cast<double>(dfl.vram_bytes()) / (1024.0 * 1024.0),
                real_toks[0], real_toks[1], real_toks[2], real_toks[3], real_toks[4], real_toks[5], real_toks[6],
                real_toks_sup[0], real_toks_sup[1], real_toks_sup[2], real_toks_sup[3],
                real_toks_sup[4], real_toks_sup[5], real_toks_sup[6]);
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  bool want_val = false;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--validation") == 0) want_val = true;
  }
  if (want_val && !yskn_vk::rt::Context::validation_layer_available()) {
    std::fprintf(stderr, "[test_dflash_loop_steer] validation layer unavailable; skipping\n");
    return 77;
  }

  const fs::path tmp_dir = fs::temp_directory_path() / "yskn_q4_vk_mod3_test";
  std::error_code ec;
  fs::remove_all(tmp_dir, ec);
  fs::create_directories(tmp_dir);

  try {
    yskn_vk::rt::ContextOptions opt{};
    opt.validation = want_val ? 1 : 0;
    auto ctx = yskn_vk::rt::Context::create(opt);
    yskn_vk::rt::PipelineSet ps(*ctx);
    yskn_vk::rt::Transfer xfer(*ctx, 64ull << 20);
    yskn_vk::rt::CommandBatch cb(*ctx);

    test_steer_synthetic_and_real(*ctx, ps, xfer, cb, tmp_dir);
    test_loop_all_shaders(*ctx, ps, xfer, cb, tmp_dir);
    test_dflash2_shaders_and_real(*ctx, ps, xfer, cb, tmp_dir);

    require(ctx->validation_errors() == 0, "0 Vulkan validation errors");
    fs::remove_all(tmp_dir, ec);
    std::printf("ALL PASS test_dflash_loop_steer (validation_errors=%u)\n", ctx->validation_errors());
    return 0;
  } catch (const std::exception& ex) {
    fs::remove_all(tmp_dir, ec);
    std::fprintf(stderr, "FAIL test_dflash_loop_steer: %s\n", ex.what());
    return 1;
  }
}
