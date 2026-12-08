// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
//
// Native Vulkan Open-Channel Pure-Recurrence Loop Adapter (`Looped-Qwen4-35B-A3B`) + `LoopCD-Hidden`.
// - Defines exact host parser `yskn_q4::q4_loop_parse_host` (all 4 official formats: CanonicalV1,
//   AleshaV3, SidecarMlx, SidecarSushi) extracted verbatim from `src/qwen4/q4_loop.cu` (zero CUDA).
// - Implements `yskn_q4_vk::Q4VkLoopEngine` dispatching the 4 GLSL 460 compute shaders:
//     shaders/loop/loop_workspace_entry
//     shaders/loop/loop_cross_mixer
//     shaders/loop/loop_think_mask
//     shaders/loop/loop_cd_hidden
#include "q4_vk_loop.hpp"
#include "../qwen4/q4_utf8_path.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// ============================================================================
// Pure-Host `yskn_q4::q4_loop_parse_host` (bit-exact mirror of src/qwen4/q4_loop.cu)
// ============================================================================
namespace yskn_q4 {

using json = nlohmann::json;

uint16_t q4_loop_host_f32_to_bf16(float x) noexcept {
  return yskn_q4_vk::q4_vk_f32_to_bf16(x);
}

float q4_loop_host_bf16_to_f32(uint16_t u) noexcept {
  return yskn_q4_vk::q4_vk_bf16_to_f32(u);
}

namespace {

int clamp_pass_slot(int idx, int n_slots, int max_slot_cap) noexcept {
  if (n_slots <= 0) return 0;
  int cap = n_slots - 1;
  if (max_slot_cap >= 0) cap = std::min(cap, max_slot_cap);
  return std::max(0, std::min(idx, cap));
}

bool starts_with(const std::string& s, const char* pfx) noexcept {
  const size_t n = std::strlen(pfx);
  return s.size() >= n && s.compare(0, n, pfx) == 0;
}

bool ends_with(const std::string& s, const char* sfx) noexcept {
  const size_t n = std::strlen(sfx);
  return s.size() >= n && s.compare(s.size() - n, n, sfx) == 0;
}

std::vector<uint16_t> transpose_bf16_host(const std::vector<uint16_t>& src, int rows, int cols) {
  std::vector<uint16_t> dst(static_cast<size_t>(rows) * static_cast<size_t>(cols));
  for (int r = 0; r < rows; ++r) {
    const uint16_t* sr = src.data() + static_cast<size_t>(r) * static_cast<size_t>(cols);
    for (int c = 0; c < cols; ++c) {
      dst[static_cast<size_t>(c) * static_cast<size_t>(rows) + static_cast<size_t>(r)] = sr[c];
    }
  }
  return dst;
}

struct SafeTensorReader {
  std::FILE* fp = nullptr;
  uint64_t data_base = 0;
  json hdr;

  explicit SafeTensorReader(const std::string& path) {
    fp = yskn_q4_path::fopen_rb(path);
    if (!fp) throw std::runtime_error("q4_loop: cannot open adapter file: " + path);
    uint64_t hlen = 0;
    if (std::fread(&hlen, sizeof(uint64_t), 1, fp) != 1 || hlen == 0 || hlen > (64ull << 20)) {
      std::fclose(fp);
      fp = nullptr;
      throw std::runtime_error("q4_loop: invalid safetensors header length in: " + path);
    }
    std::string raw(static_cast<size_t>(hlen), '\0');
    if (std::fread(raw.data(), 1, static_cast<size_t>(hlen), fp) != static_cast<size_t>(hlen)) {
      std::fclose(fp);
      fp = nullptr;
      throw std::runtime_error("q4_loop: truncated safetensors header in: " + path);
    }
    hdr = json::parse(raw);
    data_base = 8ull + hlen;
  }

  ~SafeTensorReader() {
    if (fp) std::fclose(fp);
  }

  SafeTensorReader(const SafeTensorReader&) = delete;
  SafeTensorReader& operator=(const SafeTensorReader&) = delete;

  bool has(const std::string& key) const { return hdr.contains(key); }

  std::vector<int64_t> shape(const std::string& key) const {
    if (!hdr.contains(key)) throw std::runtime_error("q4_loop: missing tensor " + key);
    return hdr.at(key).at("shape").get<std::vector<int64_t>>();
  }

  void seek_tensor(const std::string& key, std::string& out_dt, size_t& out_numel, size_t& out_bytes) const {
    if (!hdr.contains(key)) throw std::runtime_error("q4_loop: missing tensor " + key);
    const json& info = hdr.at(key);
    out_dt = info.at("dtype").get<std::string>();
    const auto sh = info.at("shape").get<std::vector<int64_t>>();
    out_numel = 1;
    for (int64_t d : sh) out_numel *= static_cast<size_t>(d);
    const auto offs = info.at("data_offsets").get<std::vector<uint64_t>>();
    if (offs.size() != 2 || offs[1] < offs[0]) {
      throw std::runtime_error("q4_loop: invalid data_offsets for " + key);
    }
    out_bytes = static_cast<size_t>(offs[1] - offs[0]);
#ifdef _WIN32
    if (_fseeki64(fp, static_cast<long long>(data_base + offs[0]), SEEK_SET) != 0)
#else
    if (fseeko(fp, static_cast<off_t>(data_base + offs[0]), SEEK_SET) != 0)
#endif
    {
      throw std::runtime_error("q4_loop: fseek failed for " + key);
    }
  }

  std::vector<float> read_f32(const std::string& key, size_t expect_numel = 0) const {
    std::string dt;
    size_t n = 0, nb = 0;
    seek_tensor(key, dt, n, nb);
    if (expect_numel > 0 && n != expect_numel) {
      throw std::runtime_error("q4_loop: element count mismatch for " + key +
                               " (got " + std::to_string(n) + ", expected " + std::to_string(expect_numel) + ")");
    }
    std::vector<float> out(n);
    if (dt == "F32") {
      if (nb != n * 4) throw std::runtime_error("q4_loop: byte count mismatch for F32 " + key);
      if (n > 0 && std::fread(out.data(), 4, n, fp) != n) {
        throw std::runtime_error("q4_loop: read failed for " + key);
      }
    } else if (dt == "BF16") {
      if (nb != n * 2) throw std::runtime_error("q4_loop: byte count mismatch for BF16 " + key);
      std::vector<uint16_t> tmp(n);
      if (n > 0 && std::fread(tmp.data(), 2, n, fp) != n) {
        throw std::runtime_error("q4_loop: read failed for " + key);
      }
      for (size_t i = 0; i < n; ++i) out[i] = q4_loop_host_bf16_to_f32(tmp[i]);
    } else if (dt == "F16") {
      if (nb != n * 2) throw std::runtime_error("q4_loop: byte count mismatch for F16 " + key);
      std::vector<uint16_t> tmp(n);
      if (n > 0 && std::fread(tmp.data(), 2, n, fp) != n) {
        throw std::runtime_error("q4_loop: read failed for " + key);
      }
      for (size_t i = 0; i < n; ++i) out[i] = yskn_q4_vk::q4_vk_f16_to_f32(tmp[i]);
    } else {
      throw std::runtime_error("q4_loop: unsupported dtype " + dt + " for " + key);
    }
    return out;
  }

  std::vector<uint16_t> read_bf16(const std::string& key, size_t expect_numel = 0) const {
    std::string dt;
    size_t n = 0, nb = 0;
    seek_tensor(key, dt, n, nb);
    if (expect_numel > 0 && n != expect_numel) {
      throw std::runtime_error("q4_loop: element count mismatch for " + key);
    }
    std::vector<uint16_t> out(n);
    if (dt == "BF16") {
      if (nb != n * 2) throw std::runtime_error("q4_loop: byte count mismatch for BF16 " + key);
      if (n > 0 && std::fread(out.data(), 2, n, fp) != n) {
        throw std::runtime_error("q4_loop: read failed for " + key);
      }
    } else if (dt == "F32") {
      if (nb != n * 4) throw std::runtime_error("q4_loop: byte count mismatch for F32 " + key);
      std::vector<float> tmp(n);
      if (n > 0 && std::fread(tmp.data(), 4, n, fp) != n) {
        throw std::runtime_error("q4_loop: read failed for " + key);
      }
      for (size_t i = 0; i < n; ++i) out[i] = q4_loop_host_f32_to_bf16(tmp[i]);
    } else if (dt == "F16") {
      if (nb != n * 2) throw std::runtime_error("q4_loop: byte count mismatch for F16 " + key);
      std::vector<uint16_t> tmp(n);
      if (n > 0 && std::fread(tmp.data(), 2, n, fp) != n) {
        throw std::runtime_error("q4_loop: read failed for " + key);
      }
      for (size_t i = 0; i < n; ++i) out[i] = q4_loop_host_f32_to_bf16(yskn_q4_vk::q4_vk_f16_to_f32(tmp[i]));
    } else {
      throw std::runtime_error("q4_loop: unsupported dtype " + dt + " for " + key);
    }
    return out;
  }

  bool is_any_nonzero(const std::string& key) const {
    const auto vals = read_f32(key);
    for (float v : vals) {
      if (v != 0.0f) return true;
    }
    return false;
  }
};

std::string resolve_ckpt_file(const std::string& input_path) {
  namespace fs = std::filesystem;
  if (input_path.empty()) throw std::runtime_error("q4_loop: empty checkpoint path");
  const fs::path p = yskn_q4_path::fs_path_from_utf8(input_path);
  if (fs::is_regular_file(p)) return yskn_q4_path::fs_path_to_utf8(p);
  if (fs::is_directory(p)) {
    const char* cands[] = {
        "ckpt_best.safetensors",
        "ckpt_best_alesha_v3.safetensors",
        "loop_adapter_mlx.safetensors",
        "ckpt_final.safetensors",
    };
    for (const char* c : cands) {
      const fs::path cand = p / c;
      if (fs::is_regular_file(cand)) return yskn_q4_path::fs_path_to_utf8(cand);
    }
    std::vector<fs::path> found;
    for (const auto& ent : fs::directory_iterator(p)) {
      if (ent.is_regular_file() && ent.path().extension() == ".safetensors") {
        found.push_back(ent.path());
      }
    }
    if (found.size() == 1) return yskn_q4_path::fs_path_to_utf8(found[0]);
    throw std::runtime_error("q4_loop: no unambiguous .safetensors file in directory: " + input_path);
  }
  throw std::runtime_error("q4_loop: checkpoint path not found: " + input_path);
}

const char* env_nonempty(const char* name) noexcept {
  const char* v = std::getenv(name);
  return (v && v[0]) ? v : nullptr;
}

}  // namespace

void q4_loop_parse_host(const Q4LoopLoadOptions& opt, Q4LoopHostBundle& out) {
  out = Q4LoopHostBundle{};
  Q4LoopConfig& cfg = out.cfg;

  if (opt.hc_count != kQ4LoopHcCount || opt.hidden_size != kQ4LoopHidden) {
    throw std::runtime_error("q4_loop: only hc_count=4, hidden_size=2048 (stream_dim=8192) is supported");
  }
  cfg.hc_count = opt.hc_count;
  cfg.hidden_size = opt.hidden_size;
  const int S = kQ4LoopStreamDim;  // 8192

  std::string ckpt_path = opt.ckpt_path;
  if (ckpt_path.empty() && opt.read_env) {
    ckpt_path = yskn_q4_vk::q4_vk_loop_env_adapter_path();
  }
  cfg.resolved_ckpt_path = resolve_ckpt_file(ckpt_path);
  SafeTensorReader R(cfg.resolved_ckpt_path);

  json meta;
  bool has_meta = false;
  {
    std::filesystem::path jp = yskn_q4_path::fs_path_from_utf8(cfg.resolved_ckpt_path);
    jp.replace_extension(".json");
    if (std::filesystem::is_regular_file(jp)) {
      std::ifstream jf(jp);
      if (jf) {
        meta = json::parse(jf);
        has_meta = true;
        cfg.resolved_meta_path = yskn_q4_path::fs_path_to_utf8(jp);
      }
    }
  }
  const json* lc = nullptr;
  if (has_meta) {
    lc = (meta.contains("loop_config") && meta.at("loop_config").is_object()) ? &meta.at("loop_config") : &meta;
  }

  const bool is_sidecar = R.has("workspace_entry.entry_a_t");
  bool has_core_steps = false;
  bool has_cross_mixers = false;
  bool has_sidecar_tanh = false;
  for (auto it = R.hdr.begin(); it != R.hdr.end(); ++it) {
    const std::string& k = it.key();
    if (k == "__metadata__") continue;
    if (starts_with(k, "core_steps.")) has_core_steps = true;
    if (starts_with(k, "cross_pass_mixers.")) has_cross_mixers = true;
    if (ends_with(k, ".gm_tanh") || ends_with(k, ".gamma_tanh") || ends_with(k, ".one_plus_dkappa_tanh")) {
      has_sidecar_tanh = true;
    }
  }

  bool json_sushi_compat = false;
  if (has_meta && meta.contains("sushi_compat") && meta.at("sushi_compat").is_boolean()) {
    json_sushi_compat = meta.at("sushi_compat").get<bool>();
  }

  if (is_sidecar) {
    if (json_sushi_compat || (!has_sidecar_tanh && !has_meta)) {
      cfg.format = Q4LoopFormat::SidecarSushi;
    } else if (!has_sidecar_tanh && has_meta && meta.value("delta_rms_match", false)) {
      cfg.format = Q4LoopFormat::SidecarSushi;
    } else {
      cfg.format = Q4LoopFormat::SidecarMlx;
    }
  } else if (has_core_steps) {
    cfg.format = Q4LoopFormat::AleshaV3;
  } else if (has_cross_mixers || R.has("workspace_entry.entry_a")) {
    cfg.format = Q4LoopFormat::CanonicalV1;
  } else {
    throw std::runtime_error("q4_loop: unrecognized loop adapter safetensors schema in " + cfg.resolved_ckpt_path);
  }

  cfg.core_start = 12;
  cfg.core_end = 28;
  cfg.num_passes = 3;
  cfg.max_passes = 8;
  cfg.max_trained_passes = 3;
  cfg.entry_rank = 128;
  cfg.mixer_rank = 128;
  cfg.per_pass_conditioning = true;
  cfg.s_hat_rms_match = true;
  cfg.delta_rms_match = true;
  cfg.mixer_from_core_exit = true;
  cfg.cd_omega = 0.0f;
  cfg.cd_ref_first = true;
  cfg.cd_rms_match = true;
  cfg.cd_per_stream = true;
  cfg.cd_think_only = true;
  cfg.cd_outlier_thresh = 0.0f;

  int json_num_passes = -1;
  if (lc) {
    if (lc->contains("core_start")) cfg.core_start = lc->at("core_start").get<int>();
    if (lc->contains("core_end")) cfg.core_end = lc->at("core_end").get<int>();
    if (lc->contains("num_passes")) {
      json_num_passes = lc->at("num_passes").get<int>();
      cfg.num_passes = json_num_passes;
    }
    if (lc->contains("max_passes")) cfg.max_passes = lc->at("max_passes").get<int>();
    if (lc->contains("max_trained_passes")) cfg.max_trained_passes = lc->at("max_trained_passes").get<int>();
    else if (meta.contains("T_max")) cfg.max_trained_passes = meta.at("T_max").get<int>();
    if (lc->contains("hc_count") && lc->at("hc_count").get<int>() != cfg.hc_count) {
      throw std::runtime_error("q4_loop: adapter hc_count mismatch");
    }
    if (lc->contains("hidden_size") && lc->at("hidden_size").get<int>() != cfg.hidden_size) {
      throw std::runtime_error("q4_loop: adapter hidden_size mismatch");
    }
    if (lc->contains("entry_rank")) cfg.entry_rank = lc->at("entry_rank").get<int>();
    if (lc->contains("mixer_rank")) cfg.mixer_rank = lc->at("mixer_rank").get<int>();
    if (lc->contains("per_pass_conditioning")) cfg.per_pass_conditioning = lc->at("per_pass_conditioning").get<bool>();
    if (lc->contains("delta_rms_match")) cfg.delta_rms_match = lc->at("delta_rms_match").get<bool>();
    if (lc->contains("s_hat_mode")) {
      const std::string sm = lc->at("s_hat_mode").get<std::string>();
      if (sm == "rms_match") cfg.s_hat_rms_match = true;
      else if (sm == "mul_ref_rms") cfg.s_hat_rms_match = false;
      else throw std::runtime_error("q4_loop: unsupported s_hat_mode: " + sm);
    }
    if (lc->contains("mixer_source")) {
      const std::string ms = lc->at("mixer_source").get<std::string>();
      if (ms != "core_exit") {
        throw std::runtime_error("q4_loop: only mixer_source='core_exit' is supported (got " + ms + ")");
      }
      cfg.mixer_from_core_exit = true;
    }
    if (lc->contains("loop_cd_omega")) cfg.cd_omega = lc->at("loop_cd_omega").get<float>();
    if (lc->contains("loop_cd_ref")) {
      const std::string rf = lc->at("loop_cd_ref").get<std::string>();
      if (rf == "first") cfg.cd_ref_first = true;
      else if (rf == "prev") cfg.cd_ref_first = false;
      else throw std::runtime_error("q4_loop: invalid loop_cd_ref: " + rf);
    }
    if (lc->contains("loop_cd_rms_match")) cfg.cd_rms_match = lc->at("loop_cd_rms_match").get<bool>();
    if (lc->contains("loop_cd_rms_mode")) {
      const std::string rm = lc->at("loop_cd_rms_mode").get<std::string>();
      if (rm == "per_stream") cfg.cd_per_stream = true;
      else if (rm == "global") cfg.cd_per_stream = false;
      else throw std::runtime_error("q4_loop: invalid loop_cd_rms_mode: " + rm);
    }
    if (lc->contains("mixer_layers") && lc->at("mixer_layers").is_array()) {
      for (const auto& v : lc->at("mixer_layers")) cfg.mixer_layers.push_back(v.get<int>());
    }
  }

  int sidecar_t_file = 0;
  if (is_sidecar) {
    const auto a_sh = R.shape("workspace_entry.entry_a_t");
    if (a_sh.size() != 2 || a_sh[0] != 2 * S) {
      throw std::runtime_error("q4_loop: unexpected workspace_entry.entry_a_t shape");
    }
    cfg.entry_rank = static_cast<int>(a_sh[1]);
    int max_p = 0;
    for (auto it = R.hdr.begin(); it != R.hdr.end(); ++it) {
      const std::string& k = it.key();
      if (starts_with(k, "pass.") && ends_with(k, ".workspace_entry.gs_tanh")) {
        const size_t dot2 = k.find('.', 5);
        if (dot2 != std::string::npos) {
          max_p = std::max(max_p, std::stoi(k.substr(5, dot2 - 5)));
        }
      }
    }
    sidecar_t_file = max_p + 1;
    if (sidecar_t_file < 2) {
      throw std::runtime_error("q4_loop: sidecar contains no pass.{p}.workspace_entry.gs_tanh tensors");
    }
    if (json_num_passes < 0) cfg.num_passes = sidecar_t_file;
    cfg.max_passes = std::max(cfg.max_passes, sidecar_t_file);
  } else {
    const auto a_sh = R.shape("workspace_entry.entry_a");
    if (a_sh.size() != 2 || a_sh[1] != 2 * S) {
      throw std::runtime_error("q4_loop: unexpected workspace_entry.entry_a shape");
    }
    cfg.entry_rank = static_cast<int>(a_sh[0]);
    if (R.has("workspace_entry.g_state_pass")) {
      const auto gs_sh = R.shape("workspace_entry.g_state_pass");
      if (!gs_sh.empty()) cfg.max_passes = std::max(cfg.max_passes, static_cast<int>(gs_sh[0]) + 1);
    }
  }

  cfg.max_slot_cap = (cfg.max_trained_passes >= 2) ? std::max(0, cfg.max_trained_passes - 2) : -1;
  if (opt.override_clamp_slot >= 0) {
    cfg.max_slot_cap = (cfg.max_slot_cap < 0) ? opt.override_clamp_slot
                                              : std::min(cfg.max_slot_cap, opt.override_clamp_slot);
  } else if (opt.read_env) {
    if (const char* e = env_nonempty("YSKN_LOOP_CLAMP_SLOT")) {
      const int c = std::max(0, std::atoi(e));
      cfg.max_slot_cap = (cfg.max_slot_cap < 0) ? c : std::min(cfg.max_slot_cap, c);
    }
  }

  int req_passes = -1;
  if (opt.override_passes >= 0) {
    req_passes = opt.override_passes;
  } else if (opt.read_env) {
    if (const char* e = env_nonempty("YSKN_LOOP_PASSES")) req_passes = std::atoi(e);
  }
  if (req_passes >= 0) {
    cfg.num_passes = req_passes;
  }

  if (opt.has_override_omega) {
    cfg.cd_omega = opt.override_omega;
  } else if (opt.read_env) {
    if (const char* e = env_nonempty("YSKN_LOOP_OMEGA")) cfg.cd_omega = static_cast<float>(std::atof(e));
  }
  if (!std::isfinite(cfg.cd_omega)) {
    throw std::runtime_error("q4_loop: non-finite LoopCD omega");
  }

  if (opt.override_ref_first >= 0) {
    cfg.cd_ref_first = (opt.override_ref_first != 0);
  } else if (opt.read_env) {
    if (const char* e = env_nonempty("YSKN_LOOP_REF")) {
      const std::string s(e);
      if (s == "first") cfg.cd_ref_first = true;
      else if (s == "prev") cfg.cd_ref_first = false;
      else throw std::runtime_error("q4_loop: YSKN_LOOP_REF must be 'first' or 'prev'");
    }
  }

  if (opt.override_rms_match >= 0) {
    cfg.cd_rms_match = (opt.override_rms_match != 0);
  } else if (opt.read_env) {
    if (const char* e = env_nonempty("YSKN_LOOP_CD_RMS")) cfg.cd_rms_match = (std::atoi(e) != 0);
  }

  if (opt.override_per_stream >= 0) {
    cfg.cd_per_stream = (opt.override_per_stream != 0);
  } else if (opt.read_env) {
    if (const char* e = env_nonempty("YSKN_LOOP_CD_PER_STREAM")) cfg.cd_per_stream = (std::atoi(e) != 0);
  }

  if (opt.override_think_only >= 0) {
    cfg.cd_think_only = (opt.override_think_only != 0);
  } else if (opt.read_env) {
    if (const char* e = env_nonempty("YSKN_LOOP_THINK_ONLY")) cfg.cd_think_only = (std::atoi(e) != 0);
  }

  if (opt.has_override_outlier) {
    cfg.cd_outlier_thresh = std::max(0.0f, opt.override_outlier_thresh);
  } else if (opt.read_env) {
    if (const char* e = env_nonempty("YSKN_LOOP_OUTLIER_THRESH")) {
      cfg.cd_outlier_thresh = std::max(0.0f, static_cast<float>(std::atof(e)));
    }
  }

  if (opt.read_env) {
    if (const char* e = env_nonempty("YSKN_LOOP_THINK_START")) cfg.think_start_id = std::atoi(e);
    if (const char* e = env_nonempty("YSKN_LOOP_THINK_END")) cfg.think_end_id = std::atoi(e);
  }

  if (opt.override_zero_mode >= 0) {
    cfg.zero_mode = (opt.override_zero_mode != 0);
  } else if (opt.read_env) {
    if (const char* e = env_nonempty("YSKN_LOOP_ZERO")) cfg.zero_mode = (std::atoi(e) != 0);
  }
  if (cfg.zero_mode) {
    cfg.cd_omega = 0.0f;
  }

  if (cfg.num_passes < 1 || cfg.num_passes > cfg.max_passes) {
    throw std::runtime_error("q4_loop: invalid num_passes=" + std::to_string(cfg.num_passes) +
                             " (valid range 1.." + std::to_string(cfg.max_passes) + ")");
  }
  if (cfg.core_start <= 0 || cfg.core_end <= cfg.core_start || cfg.core_end > opt.num_layers ||
      cfg.core_end > kQ4LoopMaxLayers) {
    throw std::runtime_error("q4_loop: invalid core range [" + std::to_string(cfg.core_start) + ", " +
                             std::to_string(cfg.core_end) + ")");
  }
  if (is_sidecar && cfg.num_passes > 1 && cfg.num_passes != sidecar_t_file) {
    throw std::runtime_error("q4_loop: pre-folded sidecar is baked for T=" + std::to_string(sidecar_t_file) +
                             " (cannot run at T=" + std::to_string(cfg.num_passes) +
                             "; load canonical ckpt_best.safetensors for arbitrary T=1..8)");
  }

  cfg.num_lora_pairs_total = 0;
  cfg.num_lora_pairs_nonzero = 0;
  for (auto it = R.hdr.begin(); it != R.hdr.end(); ++it) {
    const std::string& k = it.key();
    if (k == "__metadata__") continue;
    if (ends_with(k, ".lora_b") || ends_with(k, ".b_eff_t")) {
      cfg.num_lora_pairs_total++;
      if (R.is_any_nonzero(k)) {
        cfg.num_lora_pairs_nonzero++;
      }
    }
  }
  cfg.has_active_lora = (cfg.num_lora_pairs_nonzero > 0);
  if (cfg.has_active_lora) {
    std::fprintf(stderr,
                 "[q4_loop] WARNING: %d/%d LoRA B tensors are non-zero in %s; "
                 "pure-recurrence runtime currently applies WorkspaceEntry + CrossPassMixers only.\n",
                 cfg.num_lora_pairs_nonzero, cfg.num_lora_pairs_total, cfg.resolved_ckpt_path.c_str());
  }

  if (cfg.num_passes <= 1) {
    return;
  }

  if (cfg.mixer_layers.empty()) {
    std::set<int> discovered;
    for (auto it = R.hdr.begin(); it != R.hdr.end(); ++it) {
      const std::string& k = it.key();
      if (k == "__metadata__") continue;
      if (cfg.format == Q4LoopFormat::CanonicalV1 &&
          starts_with(k, "cross_pass_mixers.") && ends_with(k, ".gamma")) {
        const size_t p0 = 18;
        const size_t p1 = k.find('.', p0);
        if (p1 != std::string::npos) discovered.insert(std::stoi(k.substr(p0, p1 - p0)));
      } else if (cfg.format == Q4LoopFormat::AleshaV3 &&
                 starts_with(k, "core_steps.") && ends_with(k, ".mixer.gamma")) {
        const size_t p0 = 11;
        const size_t p1 = k.find('.', p0);
        if (p1 != std::string::npos) discovered.insert(cfg.core_start + std::stoi(k.substr(p0, p1 - p0)));
      } else if (is_sidecar && starts_with(k, "mixer.") && ends_with(k, ".norm.weight")) {
        const size_t p0 = 6;
        const size_t p1 = k.find('.', p0);
        if (p1 != std::string::npos) discovered.insert(std::stoi(k.substr(p0, p1 - p0)));
      }
    }
    cfg.mixer_layers.assign(discovered.begin(), discovered.end());
  }
  std::sort(cfg.mixer_layers.begin(), cfg.mixer_layers.end());
  cfg.mixer_layers.erase(std::unique(cfg.mixer_layers.begin(), cfg.mixer_layers.end()), cfg.mixer_layers.end());
  cfg.mixer_mask = 0;
  for (int lid : cfg.mixer_layers) {
    if (lid < cfg.core_start || lid >= cfg.core_end) {
      throw std::runtime_error("q4_loop: mixer layer " + std::to_string(lid) + " outside core range");
    }
    cfg.mixer_mask |= (1ull << lid);
  }

  const int n_extra = cfg.num_passes - 1;
  const bool norm_is_zero_centered = (cfg.format != Q4LoopFormat::AleshaV3);

  auto load_norm_1p = [&](const std::string& key) -> std::vector<float> {
    auto w = R.read_f32(key, static_cast<size_t>(S));
    if (norm_is_zero_centered) {
      for (float& v : w) v += 1.0f;
    }
    return w;
  };

  out.ws_rank = cfg.entry_rank;
  out.norm_s_w1p = load_norm_1p("workspace_entry.norm_s.weight");
  out.norm_a_w1p = load_norm_1p("workspace_entry.norm_a.weight");
  if (is_sidecar) {
    const auto a_t = R.read_bf16("workspace_entry.entry_a_t",
                                 static_cast<size_t>(2 * S) * static_cast<size_t>(cfg.entry_rank));
    out.entry_a_bf16 = transpose_bf16_host(a_t, 2 * S, cfg.entry_rank);
    out.entry_b_t_bf16 = R.read_bf16("workspace_entry.entry_b_t",
                                     static_cast<size_t>(cfg.entry_rank) * static_cast<size_t>(S));
  } else {
    out.entry_a_bf16 = R.read_bf16("workspace_entry.entry_a",
                                   static_cast<size_t>(cfg.entry_rank) * static_cast<size_t>(2 * S));
    const auto b = R.read_bf16("workspace_entry.entry_b",
                               static_cast<size_t>(S) * static_cast<size_t>(cfg.entry_rank));
    out.entry_b_t_bf16 = transpose_bf16_host(b, S, cfg.entry_rank);
  }

  out.ws_gs_eff.resize(static_cast<size_t>(n_extra));
  out.ws_gm_eff.resize(static_cast<size_t>(n_extra));

  if (is_sidecar) {
    for (int e = 0; e < n_extra; ++e) {
      const int p = e + 1;
      const std::string pfx = "pass." + std::to_string(p) + ".workspace_entry.";
      if (cfg.zero_mode) {
        out.ws_gs_eff[static_cast<size_t>(e)].assign(static_cast<size_t>(S), 0.0f);
        out.ws_gm_eff[static_cast<size_t>(e)].assign(static_cast<size_t>(S), 0.0f);
      } else {
        out.ws_gs_eff[static_cast<size_t>(e)] = R.read_f32(pfx + "gs_tanh", static_cast<size_t>(S));
        if (R.has(pfx + "gm_tanh") && cfg.delta_rms_match) {
          out.ws_gm_eff[static_cast<size_t>(e)] = R.read_f32(pfx + "gm_tanh", static_cast<size_t>(S));
        } else {
          auto gm = R.read_f32(pfx + "gm", static_cast<size_t>(S));
          if (cfg.format == Q4LoopFormat::SidecarMlx && cfg.delta_rms_match) {
            for (float& v : gm) v = std::tanh(v);
          }
          out.ws_gm_eff[static_cast<size_t>(e)] = std::move(gm);
        }
      }
    }
  } else {
    const auto gs_base = R.read_f32("workspace_entry.g_state_base", static_cast<size_t>(S));
    const auto gm_base = R.read_f32("workspace_entry.g_mix_base", static_cast<size_t>(S));
    const bool ws_pp = cfg.per_pass_conditioning && R.has("workspace_entry.g_state_pass");
    std::vector<float> gs_p, gs_r, gm_p, gm_r;
    int ws_ns = 0;
    if (ws_pp) {
      ws_ns = static_cast<int>(R.shape("workspace_entry.g_state_pass").at(0));
      gs_p = R.read_f32("workspace_entry.g_state_pass", static_cast<size_t>(ws_ns) * static_cast<size_t>(S));
      gs_r = R.read_f32("workspace_entry.g_state_rem", static_cast<size_t>(ws_ns) * static_cast<size_t>(S));
      gm_p = R.read_f32("workspace_entry.g_mix_pass", static_cast<size_t>(ws_ns) * static_cast<size_t>(S));
      gm_r = R.read_f32("workspace_entry.g_mix_rem", static_cast<size_t>(ws_ns) * static_cast<size_t>(S));
    }
    for (int e = 0; e < n_extra; ++e) {
      const int p_raw = e;
      const int r_raw = (cfg.num_passes - 1) - (e + 1);
      std::vector<float> gs(static_cast<size_t>(S), 0.0f);
      std::vector<float> gm(static_cast<size_t>(S), 0.0f);
      if (!cfg.zero_mode) {
        const int pi = ws_pp ? clamp_pass_slot(p_raw, ws_ns, cfg.max_slot_cap) : 0;
        const int ri = ws_pp ? clamp_pass_slot(r_raw, ws_ns, cfg.max_slot_cap) : 0;
        for (int d = 0; d < S; ++d) {
          float sv = gs_base[static_cast<size_t>(d)];
          float mv = gm_base[static_cast<size_t>(d)];
          if (ws_pp) {
            sv += gs_p[static_cast<size_t>(pi) * static_cast<size_t>(S) + static_cast<size_t>(d)] +
                  gs_r[static_cast<size_t>(ri) * static_cast<size_t>(S) + static_cast<size_t>(d)];
            mv += gm_p[static_cast<size_t>(pi) * static_cast<size_t>(S) + static_cast<size_t>(d)] +
                  gm_r[static_cast<size_t>(ri) * static_cast<size_t>(S) + static_cast<size_t>(d)];
          }
          gs[static_cast<size_t>(d)] = std::tanh(sv);
          gm[static_cast<size_t>(d)] = cfg.delta_rms_match ? std::tanh(mv) : mv;
        }
      }
      out.ws_gs_eff[static_cast<size_t>(e)] = std::move(gs);
      out.ws_gm_eff[static_cast<size_t>(e)] = std::move(gm);
    }
  }

  out.mixers.resize(cfg.mixer_layers.size());
  out.mixer_slot_of_layer.fill(-1);
  for (size_t mi = 0; mi < cfg.mixer_layers.size(); ++mi) {
    const int lid = cfg.mixer_layers[mi];
    out.mixer_slot_of_layer[static_cast<size_t>(lid)] = static_cast<int>(mi);
    Q4LoopHostMixer& M = out.mixers[mi];
    M.layer_id = lid;
    M.g_eff.resize(static_cast<size_t>(n_extra));
    M.one_plus_dk.resize(static_cast<size_t>(n_extra));

    if (is_sidecar) {
      const std::string pfx = "mixer." + std::to_string(lid) + ".";
      M.norm_w1p = load_norm_1p(pfx + "norm.weight");
      const auto a_sh = R.shape(pfx + "mix_a_t");
      if (a_sh.size() != 2 || a_sh[0] != S) {
        throw std::runtime_error("q4_loop: unexpected " + pfx + "mix_a_t shape");
      }
      M.rank = static_cast<int>(a_sh[1]);
      cfg.mixer_rank = M.rank;
      const auto a_t = R.read_bf16(pfx + "mix_a_t", static_cast<size_t>(S) * static_cast<size_t>(M.rank));
      M.mix_a_bf16 = transpose_bf16_host(a_t, S, M.rank);
      M.mix_b_t_bf16 = R.read_bf16(pfx + "mix_b_t", static_cast<size_t>(M.rank) * static_cast<size_t>(S));

      for (int e = 0; e < n_extra; ++e) {
        const int p = e + 1;
        const std::string pp = "pass." + std::to_string(p) + ".mixer." + std::to_string(lid) + ".";
        if (cfg.zero_mode) {
          M.g_eff[static_cast<size_t>(e)].assign(static_cast<size_t>(S), 0.0f);
          M.one_plus_dk[static_cast<size_t>(e)].assign(static_cast<size_t>(S), 1.0f);
        } else {
          if (R.has(pp + "gamma_tanh") && cfg.delta_rms_match) {
            M.g_eff[static_cast<size_t>(e)] = R.read_f32(pp + "gamma_tanh", static_cast<size_t>(S));
          } else {
            auto g = R.read_f32(pp + "gamma", static_cast<size_t>(S));
            if (cfg.format == Q4LoopFormat::SidecarMlx && cfg.delta_rms_match) {
              for (float& v : g) v = std::tanh(v);
            }
            M.g_eff[static_cast<size_t>(e)] = std::move(g);
          }
          if (R.has(pp + "one_plus_dkappa_tanh") && cfg.delta_rms_match) {
            M.one_plus_dk[static_cast<size_t>(e)] = R.read_f32(pp + "one_plus_dkappa_tanh", static_cast<size_t>(S));
          } else {
            auto opd = R.read_f32(pp + "one_plus_dkappa", static_cast<size_t>(S));
            if (cfg.format == Q4LoopFormat::SidecarMlx && cfg.delta_rms_match) {
              for (float& v : opd) v = 1.0f + std::tanh(v - 1.0f);
            }
            M.one_plus_dk[static_cast<size_t>(e)] = std::move(opd);
          }
        }
      }
    } else {
      const std::string pfx = (cfg.format == Q4LoopFormat::AleshaV3)
                                  ? ("core_steps." + std::to_string(lid - cfg.core_start) + ".mixer.")
                                  : ("cross_pass_mixers." + std::to_string(lid) + ".");
      M.norm_w1p = load_norm_1p(pfx + "norm.weight");
      const auto a_sh = R.shape(pfx + "mix_a");
      if (a_sh.size() != 2 || a_sh[1] != S) {
        throw std::runtime_error("q4_loop: unexpected " + pfx + "mix_a shape");
      }
      M.rank = static_cast<int>(a_sh[0]);
      cfg.mixer_rank = M.rank;
      M.mix_a_bf16 = R.read_bf16(pfx + "mix_a", static_cast<size_t>(M.rank) * static_cast<size_t>(S));
      const auto b = R.read_bf16(pfx + "mix_b", static_cast<size_t>(S) * static_cast<size_t>(M.rank));
      M.mix_b_t_bf16 = transpose_bf16_host(b, S, M.rank);

      const auto g_base = R.read_f32(pfx + "gamma", static_cast<size_t>(S));
      const auto dk_base = R.read_f32(pfx + "delta_kappa", static_cast<size_t>(S));
      const bool mx_pp = cfg.per_pass_conditioning && R.has(pfx + "gamma_pass");
      std::vector<float> gp, gr, dkp, dkr;
      int mx_ns = 0;
      if (mx_pp) {
        mx_ns = static_cast<int>(R.shape(pfx + "gamma_pass").at(0));
        gp = R.read_f32(pfx + "gamma_pass", static_cast<size_t>(mx_ns) * static_cast<size_t>(S));
        gr = R.read_f32(pfx + "gamma_rem", static_cast<size_t>(mx_ns) * static_cast<size_t>(S));
        dkp = R.read_f32(pfx + "dkappa_pass", static_cast<size_t>(mx_ns) * static_cast<size_t>(S));
        dkr = R.read_f32(pfx + "dkappa_rem", static_cast<size_t>(mx_ns) * static_cast<size_t>(S));
      }
      for (int e = 0; e < n_extra; ++e) {
        const int p_raw = e;
        const int r_raw = (cfg.num_passes - 1) - (e + 1);
        std::vector<float> gv(static_cast<size_t>(S), 0.0f);
        std::vector<float> opdv(static_cast<size_t>(S), 1.0f);
        if (!cfg.zero_mode) {
          const int pi = mx_pp ? clamp_pass_slot(p_raw, mx_ns, cfg.max_slot_cap) : 0;
          const int ri = mx_pp ? clamp_pass_slot(r_raw, mx_ns, cfg.max_slot_cap) : 0;
          for (int d = 0; d < S; ++d) {
            float g = g_base[static_cast<size_t>(d)];
            float dk = dk_base[static_cast<size_t>(d)];
            if (mx_pp) {
              g += gp[static_cast<size_t>(pi) * static_cast<size_t>(S) + static_cast<size_t>(d)] +
                   gr[static_cast<size_t>(ri) * static_cast<size_t>(S) + static_cast<size_t>(d)];
              dk += dkp[static_cast<size_t>(pi) * static_cast<size_t>(S) + static_cast<size_t>(d)] +
                    dkr[static_cast<size_t>(ri) * static_cast<size_t>(S) + static_cast<size_t>(d)];
            }
            gv[static_cast<size_t>(d)] = cfg.delta_rms_match ? std::tanh(g) : g;
            opdv[static_cast<size_t>(d)] = 1.0f + (cfg.delta_rms_match ? std::tanh(dk) : dk);
          }
        }
        M.g_eff[static_cast<size_t>(e)] = std::move(gv);
        M.one_plus_dk[static_cast<size_t>(e)] = std::move(opdv);
      }
    }
  }
}

}  // namespace yskn_q4

// ============================================================================
// Vulkan `yskn_q4_vk::Q4VkLoopEngine` Runtime
// ============================================================================
namespace yskn_q4_vk {

std::string q4_vk_loop_env_adapter_path() {
  const char* p = std::getenv("YSKN_Q4_LOOP_ADAPTER");
  if (!p || !p[0]) p = std::getenv("YSKN_LOOP_ADAPTER");
  return (p && p[0]) ? std::string(p) : std::string();
}

namespace {

constexpr const char* kWsShader = "shaders/loop/loop_workspace_entry";
constexpr const char* kMxShader = "shaders/loop/loop_cross_mixer";
constexpr const char* kThinkShader = "shaders/loop/loop_think_mask";
constexpr const char* kCdShader = "shaders/loop/loop_cd_hidden";

struct WsPush {
  uint32_t M;
  uint32_t rank;
  uint32_t flags;
  uint32_t stage;
  float eps;
};
static_assert(sizeof(WsPush) == 20, "WsPush size mismatch");

struct MxPush {
  uint32_t M;
  uint32_t rank;
  uint32_t delta_rms_match;
  uint32_t stage;
  float eps;
};
static_assert(sizeof(MxPush) == 20, "MxPush size mismatch");

struct ThinkPush {
  uint32_t M;
  uint32_t mode;
  uint32_t commit_now;
  int32_t start_id;
  int32_t end_id;
  int32_t n_commit;
};
static_assert(sizeof(ThinkPush) == 24, "ThinkPush size mismatch");

struct CdPush {
  float omega;
  float outlier_thresh;
  float eps;
  uint32_t rms_match;
  uint32_t per_stream;
  uint32_t use_row_mask;
};
static_assert(sizeof(CdPush) == 24, "CdPush size mismatch");

}  // namespace

struct Q4VkLoopEngine::Impl {
  yskn_vk::rt::Context& ctx;
  yskn_vk::rt::PipelineSet& ps;
  yskn_vk::rt::Transfer& xfer;

  bool on = false;
  yskn_q4::Q4LoopConfig cfg{};
  int max_tokens = 0;

  std::unique_ptr<yskn_vk::rt::Arena> adapter_arena;
  std::unique_ptr<yskn_vk::rt::Arena> scratch_arena;

  struct WorkspaceEntryVk {
    int rank = 0;
    VkBufSlice norm_s_w1p{};
    VkBufSlice norm_a_w1p{};
    VkBufSlice entry_a_bf16{};
    VkBufSlice entry_b_t_bf16{};
    std::vector<VkBufSlice> gs_eff;
    std::vector<VkBufSlice> gm_eff;
  } ws;

  struct CrossMixerVk {
    int layer_id = -1;
    int rank = 0;
    VkBufSlice norm_w1p{};
    VkBufSlice mix_a_bf16{};
    VkBufSlice mix_b_t_bf16{};
    std::vector<VkBufSlice> g_eff;
    std::vector<VkBufSlice> one_plus_dk;
  };
  std::vector<CrossMixerVk> mixers;
  std::array<int, yskn_q4::kQ4LoopMaxLayers> mixer_slot_of_layer{};

  // Device scratch slices
  VkBufSlice anchor{};
  VkBufSlice m0{};
  VkBufSlice m_prev{};
  VkBufSlice m_penult{};
  VkBufSlice ws_mid{};
  VkBufSlice ws_stats{};
  VkBufSlice ws_ns_fallback{};
  VkBufSlice ws_na_fallback{};
  VkBufSlice d_think_state{};
  VkBufSlice d_row_think_mask{};
  bool has_penult_saved = false;

  Impl(yskn_vk::rt::Context& c, yskn_vk::rt::PipelineSet& p, yskn_vk::rt::Transfer& x)
      : ctx(c), ps(p), xfer(x) {
    mixer_slot_of_layer.fill(-1);
  }

  template <typename T>
  VkBufSlice upload_vec(yskn_vk::rt::Arena& arena, const std::vector<T>& v) {
    const VkDeviceSize bytes = std::max<VkDeviceSize>(static_cast<VkDeviceSize>(v.size() * sizeof(T)), 256u);
    VkBufSlice sl = arena.alloc(bytes);
    if (!v.empty()) {
      xfer.upload(sl, v.data(), static_cast<VkDeviceSize>(v.size() * sizeof(T)));
    } else {
      xfer.fill(sl, 0u);
    }
    return sl;
  }

  VkBufSlice alloc_zero(yskn_vk::rt::Arena& arena, VkDeviceSize bytes) {
    const VkDeviceSize sz = std::max<VkDeviceSize>(bytes, 256u);
    VkBufSlice sl = arena.alloc(sz);
    xfer.fill(sl, 0u);
    return sl;
  }

  void ensure_cd_buffers() {
    if (!on || !scratch_arena) return;
    const VkDeviceSize h_bytes =
        static_cast<VkDeviceSize>(max_tokens) * static_cast<VkDeviceSize>(kHcDim) * sizeof(float);
    if (!m0.valid()) {
      m0 = alloc_zero(*scratch_arena, h_bytes);
    }
    if (cfg.num_passes >= 3 && !cfg.cd_ref_first && !m_penult.valid()) {
      m_penult = alloc_zero(*scratch_arena, h_bytes);
    }
  }

  void ensure_fallback_norm_scratch() {
    if (!on || !scratch_arena) return;
    const VkDeviceSize h_bytes = std::max<VkDeviceSize>(
        static_cast<VkDeviceSize>(max_tokens) * static_cast<VkDeviceSize>(kHcDim) * sizeof(float), 256u);
    if (!ws_ns_fallback.valid()) ws_ns_fallback = scratch_arena->alloc(h_bytes);
    if (!ws_na_fallback.valid()) ws_na_fallback = scratch_arena->alloc(h_bytes);
  }

  void copy_hidden(yskn_vk::rt::CommandBatch& cb, const VkBufSlice& src, const VkBufSlice& dst, int M) {
    if (!on || M <= 0 || !src.valid() || !dst.valid()) return;
    if (M > max_tokens) {
      throw std::runtime_error("Q4VkLoopEngine: M=" + std::to_string(M) +
                               " exceeds max_tokens=" + std::to_string(max_tokens));
    }
    const VkDeviceSize bytes = static_cast<VkDeviceSize>(M) * static_cast<VkDeviceSize>(kHcDim) * sizeof(float);
    cb.barrier_compute_to_transfer();
    cb.copy(src, dst, bytes);
    cb.barrier_transfer_to_compute();
  }
};

Q4VkLoopEngine::Q4VkLoopEngine(yskn_vk::rt::Context& ctx, yskn_vk::rt::PipelineSet& ps,
                               yskn_vk::rt::Transfer& xfer)
    : impl_(std::make_unique<Impl>(ctx, ps, xfer)) {}

Q4VkLoopEngine::~Q4VkLoopEngine() = default;

void Q4VkLoopEngine::unload() noexcept {
  impl_->on = false;
  impl_->cfg = yskn_q4::Q4LoopConfig{};
  impl_->max_tokens = 0;
  impl_->ws = Impl::WorkspaceEntryVk{};
  impl_->mixers.clear();
  impl_->mixer_slot_of_layer.fill(-1);
  impl_->anchor = {};
  impl_->m0 = {};
  impl_->m_prev = {};
  impl_->m_penult = {};
  impl_->ws_mid = {};
  impl_->ws_stats = {};
  impl_->ws_ns_fallback = {};
  impl_->ws_na_fallback = {};
  impl_->d_think_state = {};
  impl_->d_row_think_mask = {};
  impl_->has_penult_saved = false;
  impl_->adapter_arena.reset();
  impl_->scratch_arena.reset();
}

void Q4VkLoopEngine::load(const yskn_q4::Q4LoopLoadOptions& opt, int max_tokens) {
  unload();
  yskn_q4::Q4LoopHostBundle host;
  yskn_q4::q4_loop_parse_host(opt, host);
  impl_->cfg = host.cfg;
  impl_->mixer_slot_of_layer = host.mixer_slot_of_layer;

  if (impl_->cfg.num_passes <= 1) {
    impl_->on = false;
    return;
  }

  try {
    impl_->adapter_arena = std::make_unique<yskn_vk::rt::Arena>(
        impl_->ctx, 32ull << 20, "loop_adapter", yskn_vk::rt::MemKind::Device);
    impl_->scratch_arena = std::make_unique<yskn_vk::rt::Arena>(
        impl_->ctx, 16ull << 20, "loop_scratch", yskn_vk::rt::MemKind::Device);

    const int n_extra = impl_->cfg.num_passes - 1;

    impl_->ws.rank = host.ws_rank;
    impl_->ws.norm_s_w1p = impl_->upload_vec(*impl_->adapter_arena, host.norm_s_w1p);
    impl_->ws.norm_a_w1p = impl_->upload_vec(*impl_->adapter_arena, host.norm_a_w1p);
    impl_->ws.entry_a_bf16 = impl_->upload_vec(*impl_->adapter_arena, host.entry_a_bf16);
    impl_->ws.entry_b_t_bf16 = impl_->upload_vec(*impl_->adapter_arena, host.entry_b_t_bf16);
    impl_->ws.gs_eff.resize(static_cast<size_t>(n_extra));
    impl_->ws.gm_eff.resize(static_cast<size_t>(n_extra));
    for (int e = 0; e < n_extra; ++e) {
      impl_->ws.gs_eff[static_cast<size_t>(e)] =
          impl_->upload_vec(*impl_->adapter_arena, host.ws_gs_eff[static_cast<size_t>(e)]);
      impl_->ws.gm_eff[static_cast<size_t>(e)] =
          impl_->upload_vec(*impl_->adapter_arena, host.ws_gm_eff[static_cast<size_t>(e)]);
    }

    int max_rank = std::max(16, impl_->ws.rank);
    impl_->mixers.resize(host.mixers.size());
    for (size_t mi = 0; mi < host.mixers.size(); ++mi) {
      const auto& hm = host.mixers[mi];
      auto& dm = impl_->mixers[mi];
      dm.layer_id = hm.layer_id;
      dm.rank = hm.rank;
      max_rank = std::max(max_rank, dm.rank);
      dm.norm_w1p = impl_->upload_vec(*impl_->adapter_arena, hm.norm_w1p);
      dm.mix_a_bf16 = impl_->upload_vec(*impl_->adapter_arena, hm.mix_a_bf16);
      dm.mix_b_t_bf16 = impl_->upload_vec(*impl_->adapter_arena, hm.mix_b_t_bf16);
      dm.g_eff.resize(static_cast<size_t>(n_extra));
      dm.one_plus_dk.resize(static_cast<size_t>(n_extra));
      for (int e = 0; e < n_extra; ++e) {
        dm.g_eff[static_cast<size_t>(e)] =
            impl_->upload_vec(*impl_->adapter_arena, hm.g_eff[static_cast<size_t>(e)]);
        dm.one_plus_dk[static_cast<size_t>(e)] =
            impl_->upload_vec(*impl_->adapter_arena, hm.one_plus_dk[static_cast<size_t>(e)]);
      }
    }

    impl_->max_tokens = std::max(1, max_tokens);
    const VkDeviceSize h_bytes =
        static_cast<VkDeviceSize>(impl_->max_tokens) * static_cast<VkDeviceSize>(kHcDim) * sizeof(float);
    impl_->anchor = impl_->alloc_zero(*impl_->scratch_arena, h_bytes);
    impl_->m_prev = impl_->alloc_zero(*impl_->scratch_arena, h_bytes);
    if (impl_->cfg.cd_omega != 0.0f) {
      impl_->m0 = impl_->alloc_zero(*impl_->scratch_arena, h_bytes);
      if (impl_->cfg.num_passes >= 3 && !impl_->cfg.cd_ref_first) {
        impl_->m_penult = impl_->alloc_zero(*impl_->scratch_arena, h_bytes);
      }
    }
    impl_->ws_mid = impl_->alloc_zero(
        *impl_->scratch_arena,
        static_cast<VkDeviceSize>(impl_->max_tokens) * static_cast<VkDeviceSize>(max_rank) * sizeof(float));
    impl_->ws_stats = impl_->alloc_zero(
        *impl_->scratch_arena,
        static_cast<VkDeviceSize>(impl_->max_tokens) * static_cast<VkDeviceSize>(kHc * 2) * sizeof(float));
    impl_->d_think_state = impl_->alloc_zero(*impl_->scratch_arena, sizeof(int32_t));
    impl_->d_row_think_mask = impl_->alloc_zero(
        *impl_->scratch_arena, static_cast<VkDeviceSize>(impl_->max_tokens) * sizeof(int32_t));
    impl_->has_penult_saved = false;
    impl_->on = true;
  } catch (...) {
    unload();
    throw;
  }
}

bool Q4VkLoopEngine::on() const noexcept { return impl_->on; }

const yskn_q4::Q4LoopConfig& Q4VkLoopEngine::config() const noexcept { return impl_->cfg; }

void Q4VkLoopEngine::set_omega(float omega) {
  if (!std::isfinite(omega)) {
    throw std::runtime_error("Q4VkLoopEngine::set_omega: non-finite omega");
  }
  if (!impl_->on) {
    if (omega == 0.0f) return;
    throw std::runtime_error("Q4VkLoopEngine::set_omega: loop adapter is not active");
  }
  if (omega != 0.0f) {
    impl_->ensure_cd_buffers();
  }
  impl_->cfg.cd_omega = omega;
}

size_t Q4VkLoopEngine::adapter_bytes() const noexcept {
  return impl_->adapter_arena ? static_cast<size_t>(impl_->adapter_arena->allocated_bytes()) : 0u;
}

size_t Q4VkLoopEngine::scratch_bytes() const noexcept {
  return impl_->scratch_arena ? static_cast<size_t>(impl_->scratch_arena->allocated_bytes()) : 0u;
}

bool Q4VkLoopEngine::has_mixer(int lid) const noexcept {
  return impl_->on && lid >= 0 && lid < yskn_q4::kQ4LoopMaxLayers &&
         impl_->mixer_slot_of_layer[static_cast<size_t>(lid)] >= 0;
}

void Q4VkLoopEngine::reset_state(yskn_vk::rt::CommandBatch& cb) {
  if (!impl_->on || !impl_->d_think_state.valid()) return;
  cb.barrier_compute_to_transfer();
  cb.fill(impl_->d_think_state, 0u);
  cb.barrier_transfer_to_compute();
  impl_->has_penult_saved = false;
}

int32_t Q4VkLoopEngine::get_think_state() const {
  if (!impl_->on || !impl_->d_think_state.valid()) return 0;
  int32_t state = 0;
  impl_->xfer.download(impl_->d_think_state, &state, sizeof(int32_t));
  return state;
}

void Q4VkLoopEngine::set_think_state(int32_t state) {
  if (!impl_->on || !impl_->d_think_state.valid()) return;
  impl_->xfer.upload(impl_->d_think_state, &state, sizeof(int32_t));
}

void Q4VkLoopEngine::save_anchor(yskn_vk::rt::CommandBatch& cb, const VkBufSlice& H, int M) {
  impl_->has_penult_saved = false;
  impl_->copy_hidden(cb, H, impl_->anchor, M);
}

void Q4VkLoopEngine::save_m0(yskn_vk::rt::CommandBatch& cb, const VkBufSlice& H, int M) {
  if (!impl_->on || M <= 0) return;
  if (!impl_->m0.valid()) impl_->ensure_cd_buffers();
  impl_->copy_hidden(cb, H, impl_->m0, M);
}

void Q4VkLoopEngine::save_m_prev(yskn_vk::rt::CommandBatch& cb, const VkBufSlice& H, int M) {
  impl_->copy_hidden(cb, H, impl_->m_prev, M);
}

void Q4VkLoopEngine::save_m_penult(yskn_vk::rt::CommandBatch& cb, const VkBufSlice& H, int M) {
  if (!impl_->on || M <= 0) return;
  if (!impl_->m_penult.valid()) {
    const VkDeviceSize h_bytes =
        static_cast<VkDeviceSize>(impl_->max_tokens) * static_cast<VkDeviceSize>(kHcDim) * sizeof(float);
    impl_->m_penult = impl_->alloc_zero(*impl_->scratch_arena, h_bytes);
  }
  impl_->copy_hidden(cb, H, impl_->m_penult, M);
  impl_->has_penult_saved = true;
}

void Q4VkLoopEngine::workspace_entry(yskn_vk::rt::CommandBatch& cb, int pass_e,
                                     const VkBufSlice& s_prev, const VkBufSlice& h_out,
                                     const VkBufSlice& ns_buf, const VkBufSlice& na_buf, int M) {
  if (!impl_->on || M <= 0) return;
  if (M > impl_->max_tokens) {
    throw std::runtime_error("Q4VkLoopEngine::workspace_entry: M exceeds max_tokens");
  }
  if (pass_e < 0 || static_cast<size_t>(pass_e) >= impl_->ws.gs_eff.size()) {
    throw std::runtime_error("Q4VkLoopEngine::workspace_entry: pass_e out of range");
  }

  const VkBufSlice& s_in = s_prev.valid() ? s_prev : impl_->m_prev;
  VkBufSlice ns = ns_buf;
  VkBufSlice na = na_buf;
  if (!ns.valid() || !na.valid()) {
    impl_->ensure_fallback_norm_scratch();
    if (!ns.valid()) ns = impl_->ws_ns_fallback;
    if (!na.valid()) na = impl_->ws_na_fallback;
  }

  const auto& pipe = impl_->ps.embedded(kWsShader, 13, sizeof(WsPush));
  const std::array<yskn_vk::rt::View, 13> views = {
      impl_->anchor.view(),
      s_in.view(),
      impl_->ws.norm_s_w1p.view(),
      impl_->ws.norm_a_w1p.view(),
      impl_->ws.entry_a_bf16.view(),
      impl_->ws.entry_b_t_bf16.view(),
      impl_->ws.gs_eff[static_cast<size_t>(pass_e)].view(),
      impl_->ws.gm_eff[static_cast<size_t>(pass_e)].view(),
      ns.view(),
      na.view(),
      impl_->ws_stats.view(),
      impl_->ws_mid.view(),
      h_out.view(),
  };

  const uint32_t flags = (impl_->cfg.s_hat_rms_match ? 1u : 0u) | (impl_->cfg.delta_rms_match ? 2u : 0u);
  WsPush pc{
      static_cast<uint32_t>(M),
      static_cast<uint32_t>(impl_->ws.rank),
      flags,
      0u,
      yskn_q4::kQ4LoopDefaultEps,
  };

  // Stage 0: ws_prep
  cb.dispatch(pipe, views.data(), views.size(), &pc, sizeof(pc), static_cast<uint32_t>(kHc),
              static_cast<uint32_t>(M), 1u);
  cb.barrier_compute_to_compute();

  // Stage 1: low-rank Stage A (2 inputs)
  pc.stage = 1u;
  cb.dispatch(pipe, views.data(), views.size(), &pc, sizeof(pc), static_cast<uint32_t>(impl_->ws.rank),
              static_cast<uint32_t>(M), 1u);
  cb.barrier_compute_to_compute();

  // Stage 2: ws_fin
  pc.stage = 2u;
  cb.dispatch(pipe, views.data(), views.size(), &pc, sizeof(pc), static_cast<uint32_t>(kHc),
              static_cast<uint32_t>(M), 1u);
  cb.barrier_compute_to_compute();
}

void Q4VkLoopEngine::cross_mixer(yskn_vk::rt::CommandBatch& cb, int lid, int pass_e,
                                 const VkBufSlice& h_inout, const VkBufSlice& u_buf, int M) {
  if (!impl_->on || M <= 0 || !has_mixer(lid)) return;
  if (M > impl_->max_tokens) {
    throw std::runtime_error("Q4VkLoopEngine::cross_mixer: M exceeds max_tokens");
  }
  const int slot = impl_->mixer_slot_of_layer[static_cast<size_t>(lid)];
  const auto& mx = impl_->mixers[static_cast<size_t>(slot)];
  if (pass_e < 0 || static_cast<size_t>(pass_e) >= mx.g_eff.size()) {
    throw std::runtime_error("Q4VkLoopEngine::cross_mixer: pass_e out of range");
  }

  VkBufSlice u = u_buf;
  if (!u.valid()) {
    impl_->ensure_fallback_norm_scratch();
    u = impl_->ws_ns_fallback;
  }

  const auto& pipe = impl_->ps.embedded(kMxShader, 9, sizeof(MxPush));
  const std::array<yskn_vk::rt::View, 9> views = {
      impl_->m_prev.view(),
      mx.norm_w1p.view(),
      mx.mix_a_bf16.view(),
      mx.mix_b_t_bf16.view(),
      mx.g_eff[static_cast<size_t>(pass_e)].view(),
      mx.one_plus_dk[static_cast<size_t>(pass_e)].view(),
      u.view(),
      impl_->ws_mid.view(),
      h_inout.view(),
  };

  MxPush pc{
      static_cast<uint32_t>(M),
      static_cast<uint32_t>(mx.rank),
      impl_->cfg.delta_rms_match ? 1u : 0u,
      0u,
      yskn_q4::kQ4LoopDefaultEps,
  };

  // Stage 0: mx_norm
  cb.dispatch(pipe, views.data(), views.size(), &pc, sizeof(pc), static_cast<uint32_t>(kHc),
              static_cast<uint32_t>(M), 1u);
  cb.barrier_compute_to_compute();

  // Stage 1: low-rank Stage A (1 input)
  pc.stage = 1u;
  cb.dispatch(pipe, views.data(), views.size(), &pc, sizeof(pc), static_cast<uint32_t>(mx.rank),
              static_cast<uint32_t>(M), 1u);
  cb.barrier_compute_to_compute();

  // Stage 2: mx_fin
  pc.stage = 2u;
  cb.dispatch(pipe, views.data(), views.size(), &pc, sizeof(pc), static_cast<uint32_t>(kHc),
              static_cast<uint32_t>(M), 1u);
  cb.barrier_compute_to_compute();
}

void Q4VkLoopEngine::update_think_mask(yskn_vk::rt::CommandBatch& cb, const VkBufSlice& toks, int M,
                                       bool commit_now) {
  if (!impl_->on || M <= 0 || !toks.valid()) return;
  if (M > impl_->max_tokens) {
    throw std::runtime_error("Q4VkLoopEngine::update_think_mask: M exceeds max_tokens");
  }
  const auto& pipe = impl_->ps.embedded(kThinkShader, 3, sizeof(ThinkPush));
  const ThinkPush pc{
      static_cast<uint32_t>(M),
      0u,
      commit_now ? 1u : 0u,
      impl_->cfg.think_start_id,
      impl_->cfg.think_end_id,
      0,
  };
  cb.dispatch(pipe, {toks.view(), impl_->d_think_state.view(), impl_->d_row_think_mask.view()},
              &pc, sizeof(pc), 1u, 1u, 1u);
  cb.barrier_compute_to_compute();
}

void Q4VkLoopEngine::commit_think_mask(yskn_vk::rt::CommandBatch& cb, int n_commit) {
  if (!impl_->on || n_commit <= 0) return;
  if (n_commit > impl_->max_tokens) {
    throw std::runtime_error("Q4VkLoopEngine::commit_think_mask: n_commit exceeds max_tokens");
  }
  const auto& pipe = impl_->ps.embedded(kThinkShader, 3, sizeof(ThinkPush));
  const ThinkPush pc{
      0u,
      1u,
      0u,
      0,
      0,
      n_commit,
  };
  cb.dispatch(pipe,
              {impl_->d_row_think_mask.view(), impl_->d_think_state.view(), impl_->d_row_think_mask.view()},
              &pc, sizeof(pc), 1u, 1u, 1u);
  cb.barrier_compute_to_compute();
}

void Q4VkLoopEngine::apply_cd_hidden(yskn_vk::rt::CommandBatch& cb, const VkBufSlice& h_inout, int M) {
  if (!impl_->on || M <= 0 || impl_->cfg.cd_omega == 0.0f) return;
  if (M > impl_->max_tokens) {
    throw std::runtime_error("Q4VkLoopEngine::apply_cd_hidden: M exceeds max_tokens");
  }

  VkBufSlice m_ref{};
  if (impl_->cfg.cd_ref_first) {
    if (!impl_->m0.valid()) impl_->ensure_cd_buffers();
    m_ref = impl_->m0;
  } else {
    m_ref = (impl_->has_penult_saved && impl_->m_penult.valid()) ? impl_->m_penult : impl_->m_prev;
  }

  const auto& pipe = impl_->ps.embedded(kCdShader, 3, sizeof(CdPush));
  const CdPush pc{
      impl_->cfg.cd_omega,
      impl_->cfg.cd_outlier_thresh,
      yskn_q4::kQ4LoopDefaultEps,
      impl_->cfg.cd_rms_match ? 1u : 0u,
      impl_->cfg.cd_per_stream ? 1u : 0u,
      impl_->cfg.cd_think_only ? 1u : 0u,
  };
  if (impl_->cfg.cd_per_stream) {
    cb.dispatch(pipe, {h_inout.view(), m_ref.view(), impl_->d_row_think_mask.view()},
                &pc, sizeof(pc), static_cast<uint32_t>(kHc), static_cast<uint32_t>(M), 1u);
  } else {
    cb.dispatch(pipe, {h_inout.view(), m_ref.view(), impl_->d_row_think_mask.view()},
                &pc, sizeof(pc), static_cast<uint32_t>(M), 1u, 1u);
  }
  cb.barrier_compute_to_compute();
}

}  // namespace yskn_q4_vk
