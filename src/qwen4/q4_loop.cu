// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
//
// YASAKANI Qwen4-35B-A3B Open-Channel Pure-Recurrence Loop Adapter (`Looped-Qwen4-35B-A3B`)
// Clean-room implementation supporting:
//   - All 4 official checkpoint formats (`canonical_v1`, `alesha_v3`, `sidecar_mlx`, `sidecar_sushi`)
//   - NVIDIA CUDA sm_70 (Volta V100) through sm_120/sm_121 (Blackwell)
//   - AMD ROCm HIP gfx1100/gfx1201 (RDNA 3/4 Wave32, LDS <= 64 KiB) via `src/hip/compat/`
//   - Pure-CPU host parsing (`-DYSKN_Q4_LOOP_HOST_ONLY`) for zero-GPU unit tests
#include "q4_loop.hpp"
#include "q4_utf8_path.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace yskn_q4 {

using json = nlohmann::json;

uint16_t q4_loop_host_f32_to_bf16(float x) noexcept {
  uint32_t u = 0;
  std::memcpy(&u, &x, sizeof(float));
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
    return static_cast<uint16_t>((u >> 16) | 0x0040u);
  }
  const uint32_t lsb = (u >> 16) & 1u;
  u += 0x7FFFu + lsb;
  return static_cast<uint16_t>(u >> 16);
}

float q4_loop_host_bf16_to_f32(uint16_t u) noexcept {
  const uint32_t v = static_cast<uint32_t>(u) << 16;
  float f = 0.0f;
  std::memcpy(&f, &v, sizeof(float));
  return f;
}

namespace {

float host_f16_to_f32(uint16_t h) noexcept {
  const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
  const uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
  const uint32_t mant = static_cast<uint32_t>(h) & 0x03FFu;
  uint32_t bits = 0;
  if (exp == 0u) {
    if (mant == 0u) {
      bits = sign;
    } else {
      uint32_t m = mant;
      uint32_t e = 127u - 14u;
      while ((m & 0x0400u) == 0u) {
        m <<= 1;
        --e;
      }
      m &= 0x03FFu;
      bits = sign | (e << 23) | (m << 13);
    }
  } else if (exp == 31u) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(float));
  return out;
}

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
    const uint16_t* sr = src.data() + static_cast<size_t>(r) * cols;
    for (int c = 0; c < cols; ++c) {
      dst[static_cast<size_t>(c) * rows + r] = sr[c];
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
      for (size_t i = 0; i < n; ++i) out[i] = host_f16_to_f32(tmp[i]);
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
      for (size_t i = 0; i < n; ++i) out[i] = q4_loop_host_f32_to_bf16(host_f16_to_f32(tmp[i]));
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

  cfg.resolved_ckpt_path = resolve_ckpt_file(opt.ckpt_path);
  SafeTensorReader R(cfg.resolved_ckpt_path);

  // 1. Optional sibling .json metadata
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

  // 2. Detect format strictly from tensor schema + metadata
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
      // Sidecar with delta_rms_match=true and no *_tanh keys has pre-folded tanh gates (sushi format)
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

  // 3. Populate config from JSON metadata (with safe Qwen4-35B-A3B defaults)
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

  // Infer entry_rank / sidecar T_file from tensor shapes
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

  // 4. Apply explicit overrides & environment variables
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

  // Validate pass count & geometry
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

  // 5. Inspect all LoRA tensors (Zero-LoRA verification & future Phase-B detection)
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

  // Short-circuit when T == 1 (loop disabled)
  if (cfg.num_passes <= 1) {
    return;
  }

  // 6. Discover & validate mixer layers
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

  // 7. Load & pre-fold HCWorkspaceEntry
  out.ws_rank = cfg.entry_rank;
  out.norm_s_w1p = load_norm_1p("workspace_entry.norm_s.weight");
  out.norm_a_w1p = load_norm_1p("workspace_entry.norm_a.weight");
  if (is_sidecar) {
    // Sidecar stores entry_a_t [16384, rank] and entry_b_t [rank, 8192]
    const auto a_t = R.read_bf16("workspace_entry.entry_a_t", static_cast<size_t>(2 * S) * cfg.entry_rank);
    out.entry_a_bf16 = transpose_bf16_host(a_t, 2 * S, cfg.entry_rank);  // -> [rank, 16384]
    out.entry_b_t_bf16 = R.read_bf16("workspace_entry.entry_b_t", static_cast<size_t>(cfg.entry_rank) * S);  // [rank, 8192]
  } else {
    // Canonical / alesha_v3 stores entry_a [rank, 16384] and entry_b [8192, rank]
    out.entry_a_bf16 = R.read_bf16("workspace_entry.entry_a", static_cast<size_t>(cfg.entry_rank) * (2 * S));
    const auto b = R.read_bf16("workspace_entry.entry_b", static_cast<size_t>(S) * cfg.entry_rank);
    out.entry_b_t_bf16 = transpose_bf16_host(b, S, cfg.entry_rank);  // -> [rank, 8192]
  }

  out.ws_gs_eff.resize(static_cast<size_t>(n_extra));
  out.ws_gm_eff.resize(static_cast<size_t>(n_extra));

  if (is_sidecar) {
    for (int e = 0; e < n_extra; ++e) {
      const int p = e + 1;
      const std::string pfx = "pass." + std::to_string(p) + ".workspace_entry.";
      if (cfg.zero_mode) {
        out.ws_gs_eff[e].assign(static_cast<size_t>(S), 0.0f);
        out.ws_gm_eff[e].assign(static_cast<size_t>(S), 0.0f);
      } else {
        out.ws_gs_eff[e] = R.read_f32(pfx + "gs_tanh", static_cast<size_t>(S));
        if (R.has(pfx + "gm_tanh") && cfg.delta_rms_match) {
          out.ws_gm_eff[e] = R.read_f32(pfx + "gm_tanh", static_cast<size_t>(S));
        } else {
          auto gm = R.read_f32(pfx + "gm", static_cast<size_t>(S));
          if (cfg.format == Q4LoopFormat::SidecarMlx && cfg.delta_rms_match) {
            for (float& v : gm) v = std::tanh(v);
          }
          out.ws_gm_eff[e] = std::move(gm);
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
      gs_p = R.read_f32("workspace_entry.g_state_pass", static_cast<size_t>(ws_ns) * S);
      gs_r = R.read_f32("workspace_entry.g_state_rem", static_cast<size_t>(ws_ns) * S);
      gm_p = R.read_f32("workspace_entry.g_mix_pass", static_cast<size_t>(ws_ns) * S);
      gm_r = R.read_f32("workspace_entry.g_mix_rem", static_cast<size_t>(ws_ns) * S);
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
            sv += gs_p[static_cast<size_t>(pi) * S + d] + gs_r[static_cast<size_t>(ri) * S + d];
            mv += gm_p[static_cast<size_t>(pi) * S + d] + gm_r[static_cast<size_t>(ri) * S + d];
          }
          gs[static_cast<size_t>(d)] = std::tanh(sv);
          gm[static_cast<size_t>(d)] = cfg.delta_rms_match ? std::tanh(mv) : mv;
        }
      }
      out.ws_gs_eff[e] = std::move(gs);
      out.ws_gm_eff[e] = std::move(gm);
    }
  }

  // 8. Load & pre-fold HCCrossPassMixers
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
      const auto a_t = R.read_bf16(pfx + "mix_a_t", static_cast<size_t>(S) * M.rank);
      M.mix_a_bf16 = transpose_bf16_host(a_t, S, M.rank);  // -> [rank, 8192]
      M.mix_b_t_bf16 = R.read_bf16(pfx + "mix_b_t", static_cast<size_t>(M.rank) * S);  // [rank, 8192]

      for (int e = 0; e < n_extra; ++e) {
        const int p = e + 1;
        const std::string pp = "pass." + std::to_string(p) + ".mixer." + std::to_string(lid) + ".";
        if (cfg.zero_mode) {
          M.g_eff[e].assign(static_cast<size_t>(S), 0.0f);
          M.one_plus_dk[e].assign(static_cast<size_t>(S), 1.0f);
        } else {
          if (R.has(pp + "gamma_tanh") && cfg.delta_rms_match) {
            M.g_eff[e] = R.read_f32(pp + "gamma_tanh", static_cast<size_t>(S));
          } else {
            auto g = R.read_f32(pp + "gamma", static_cast<size_t>(S));
            if (cfg.format == Q4LoopFormat::SidecarMlx && cfg.delta_rms_match) {
              for (float& v : g) v = std::tanh(v);
            }
            M.g_eff[e] = std::move(g);
          }
          if (R.has(pp + "one_plus_dkappa_tanh") && cfg.delta_rms_match) {
            M.one_plus_dk[e] = R.read_f32(pp + "one_plus_dkappa_tanh", static_cast<size_t>(S));
          } else {
            auto opd = R.read_f32(pp + "one_plus_dkappa", static_cast<size_t>(S));
            if (cfg.format == Q4LoopFormat::SidecarMlx && cfg.delta_rms_match) {
              for (float& v : opd) v = 1.0f + std::tanh(v - 1.0f);
            }
            M.one_plus_dk[e] = std::move(opd);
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
      M.mix_a_bf16 = R.read_bf16(pfx + "mix_a", static_cast<size_t>(M.rank) * S);
      const auto b = R.read_bf16(pfx + "mix_b", static_cast<size_t>(S) * M.rank);
      M.mix_b_t_bf16 = transpose_bf16_host(b, S, M.rank);  // -> [rank, 8192]

      const auto g_base = R.read_f32(pfx + "gamma", static_cast<size_t>(S));
      const auto dk_base = R.read_f32(pfx + "delta_kappa", static_cast<size_t>(S));
      const bool mx_pp = cfg.per_pass_conditioning && R.has(pfx + "gamma_pass");
      std::vector<float> gp, gr, dkp, dkr;
      int mx_ns = 0;
      if (mx_pp) {
        mx_ns = static_cast<int>(R.shape(pfx + "gamma_pass").at(0));
        gp = R.read_f32(pfx + "gamma_pass", static_cast<size_t>(mx_ns) * S);
        gr = R.read_f32(pfx + "gamma_rem", static_cast<size_t>(mx_ns) * S);
        dkp = R.read_f32(pfx + "dkappa_pass", static_cast<size_t>(mx_ns) * S);
        dkr = R.read_f32(pfx + "dkappa_rem", static_cast<size_t>(mx_ns) * S);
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
              g += gp[static_cast<size_t>(pi) * S + d] + gr[static_cast<size_t>(ri) * S + d];
              dk += dkp[static_cast<size_t>(pi) * S + d] + dkr[static_cast<size_t>(ri) * S + d];
            }
            gv[static_cast<size_t>(d)] = cfg.delta_rms_match ? std::tanh(g) : g;
            opdv[static_cast<size_t>(d)] = 1.0f + (cfg.delta_rms_match ? std::tanh(dk) : dk);
          }
        }
        M.g_eff[e] = std::move(gv);
        M.one_plus_dk[e] = std::move(opdv);
      }
    }
  }
}

// ============================================================================
// Portable CUDA (sm_70+) & AMD ROCm HIP (gfx1100/gfx1201 Wave32) GPU Runtime
// ============================================================================
#ifndef YSKN_Q4_LOOP_HOST_ONLY

namespace {

inline void q4l_ck(cudaError_t e, const char* what) {
  if (e != cudaSuccess) {
    throw std::runtime_error(std::string("q4_loop CUDA/HIP error in ") + what + ": " + cudaGetErrorString(e));
  }
}

__device__ __forceinline__ float q4l_warp_sum(float v) {
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
  }
  return v;
}

__device__ __forceinline__ float q4l_sub8_max(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 4));
  v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
  v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
  return v;
}

__device__ __forceinline__ int q4l_f2i_rn(float x) {
#if defined(__HIP_PLATFORM_AMD__)
  return static_cast<int>(rintf(x));
#else
  return __float2int_rn(x);
#endif
}

__device__ __forceinline__ uint2 q4l_f4_to_h2x2(float4 v) {
  const __half2 h0 = __halves2half2(__float2half_rn(v.x), __float2half_rn(v.y));
  const __half2 h1 = __halves2half2(__float2half_rn(v.z), __float2half_rn(v.w));
  uint2 pk;
#if defined(__HIP_PLATFORM_AMD__) || defined(__clang__)
  __builtin_memcpy(&pk.x, &h0, 4);
  __builtin_memcpy(&pk.y, &h1, 4);
#else
  std::memcpy(&pk.x, &h0, 4);
  std::memcpy(&pk.y, &h1, 4);
#endif
  return pk;
}

// Exact mirror of `q4_hc_ple.cu::k_hc_combine_norm_f4` / `k_hc_combine_norm_f4_q8`
// (512 threads = 1 stream of 2048 FP32 elements = 1 float4 per thread).
template <bool HasNextQ8>
__device__ __forceinline__ void q4l_hc_norm_epilogue(
    float4 hv, int s, int t, int tid, int warp, int lane,
    const float* __restrict__ next_w1p,
    float* __restrict__ Hn_next, __half* __restrict__ Hn_h_next,
    int32_t* __restrict__ Hn_qx_next, float* __restrict__ Hn_xsc_next,
    float eps, float* s_red16) {
  float ss = hv.x * hv.x + hv.y * hv.y + hv.z * hv.z + hv.w * hv.w;
  ss = q4l_warp_sum(ss);
  if (lane == 0) s_red16[warp] = ss;
  __syncthreads();
  float tot = 0.0f;
  #pragma unroll
  for (int w = 0; w < 16; ++w) tot += s_red16[w];
  const float r = rsqrtf(tot * (1.0f / 2048.0f) + eps);
  const float4 wv = __ldg(reinterpret_cast<const float4*>(next_w1p + static_cast<size_t>(s) * 2048) + tid);
  const float4 hn = make_float4(hv.x * r * wv.x, hv.y * r * wv.y, hv.z * r * wv.z, hv.w * r * wv.w);

  const size_t base4 = (static_cast<size_t>(t) * kQ4LoopHcCount + s) * 512;
  reinterpret_cast<float4*>(Hn_next)[base4 + tid] = hn;
  if (Hn_h_next) {
    reinterpret_cast<uint2*>(Hn_h_next)[base4 + tid] = q4l_f4_to_h2x2(hn);
  }
  if constexpr (HasNextQ8) {
    const int sub = lane >> 3;    // 0..3
    const int slane = lane & 7;   // 0..7 (8 lanes * 4 floats = 32-elem Q8_32 block)
    float am = fmaxf(fmaxf(fabsf(hn.x), fabsf(hn.y)), fmaxf(fabsf(hn.z), fabsf(hn.w)));
    am = q4l_sub8_max(am);
    const float sc = am * (1.0f / 127.0f);
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    const uint32_t q0 = static_cast<uint32_t>(max(-127, min(127, q4l_f2i_rn(hn.x * inv)))) & 0xFFu;
    const uint32_t q1 = static_cast<uint32_t>(max(-127, min(127, q4l_f2i_rn(hn.y * inv)))) & 0xFFu;
    const uint32_t q2 = static_cast<uint32_t>(max(-127, min(127, q4l_f2i_rn(hn.z * inv)))) & 0xFFu;
    const uint32_t q3 = static_cast<uint32_t>(max(-127, min(127, q4l_f2i_rn(hn.w * inv)))) & 0xFFu;
    int32_t* dst_qx = Hn_qx_next + (static_cast<size_t>(t) * kQ4LoopHcCount + s) * 512;
    float* dst_xsc = Hn_xsc_next + (static_cast<size_t>(t) * kQ4LoopHcCount + s) * 64;
    dst_qx[tid] = static_cast<int32_t>(q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
    if (slane == 0) dst_xsc[warp * 4 + sub] = sc;
  }
}

// ---------------------------------------------------------------------------
// 1. HCWorkspaceEntry Prep: per-stream GroupedRMSNorm(s_prev), GroupedRMSNorm(anchor),
//    and per-(token, stream) stats `(rms_a, s_scale)`.
//    Grid: dim3(4, M), Block: 512 (LDS = 192 B).
// ---------------------------------------------------------------------------
template <bool SHatRmsMatch>
__global__ void __launch_bounds__(512, 2) k_q4_loop_ws_prep(
    const float* __restrict__ anchor, const float* __restrict__ s_prev,
    const float* __restrict__ norm_s_w1p, const float* __restrict__ norm_a_w1p,
    float* __restrict__ ns_out, float* __restrict__ na_out,
    float* __restrict__ ws_stats, float eps) {
  __shared__ float s_red_a[16], s_red_s[16], s_red_ns[16];
  const int s = blockIdx.x;    // 0..3
  const int t = blockIdx.y;    // 0..M-1
  const int tid = threadIdx.x; // 0..511 (512 * 4 = 2048)
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const size_t base4 = (static_cast<size_t>(t) * kQ4LoopHcCount + s) * 512;

  const float4 av = reinterpret_cast<const float4*>(anchor)[base4 + tid];
  const float4 sv = reinterpret_cast<const float4*>(s_prev)[base4 + tid];
  const float4 ws = __ldg(reinterpret_cast<const float4*>(norm_s_w1p + static_cast<size_t>(s) * 2048) + tid);
  const float4 wa = __ldg(reinterpret_cast<const float4*>(norm_a_w1p + static_cast<size_t>(s) * 2048) + tid);

  float ss_a = av.x * av.x + av.y * av.y + av.z * av.z + av.w * av.w;
  float ss_s = sv.x * sv.x + sv.y * sv.y + sv.z * sv.z + sv.w * sv.w;
  ss_a = q4l_warp_sum(ss_a);
  ss_s = q4l_warp_sum(ss_s);
  if (lane == 0) {
    s_red_a[warp] = ss_a;
    s_red_s[warp] = ss_s;
  }
  __syncthreads();
  float tot_a = 0.0f, tot_s = 0.0f;
  #pragma unroll
  for (int w = 0; w < 16; ++w) {
    tot_a += s_red_a[w];
    tot_s += s_red_s[w];
  }
  const float mean_a = tot_a * (1.0f / 2048.0f);
  const float mean_s = tot_s * (1.0f / 2048.0f);
  const float rms_a = sqrtf(mean_a + eps);
  const float inv_a = rsqrtf(mean_a + eps);
  const float inv_s = rsqrtf(mean_s + eps);

  const float4 nsv = make_float4(sv.x * inv_s * ws.x, sv.y * inv_s * ws.y,
                                 sv.z * inv_s * ws.z, sv.w * inv_s * ws.w);
  const float4 nav = make_float4(av.x * inv_a * wa.x, av.y * inv_a * wa.y,
                                 av.z * inv_a * wa.z, av.w * inv_a * wa.w);
  reinterpret_cast<float4*>(ns_out)[base4 + tid] = nsv;
  reinterpret_cast<float4*>(na_out)[base4 + tid] = nav;

  if constexpr (SHatRmsMatch) {
    float ss_ns = nsv.x * nsv.x + nsv.y * nsv.y + nsv.z * nsv.z + nsv.w * nsv.w;
    ss_ns = q4l_warp_sum(ss_ns);
    if (lane == 0) s_red_ns[warp] = ss_ns;
    __syncthreads();
    if (tid == 0) {
      float tot_ns = 0.0f;
      #pragma unroll
      for (int w = 0; w < 16; ++w) tot_ns += s_red_ns[w];
      const float rms_ns = sqrtf(tot_ns * (1.0f / 2048.0f) + eps);
      const size_t st_idx = (static_cast<size_t>(t) * kQ4LoopHcCount + s) * 2;
      ws_stats[st_idx + 0] = rms_a;
      ws_stats[st_idx + 1] = rms_a / rms_ns;
    }
  } else {
    if (tid == 0) {
      const size_t st_idx = (static_cast<size_t>(t) * kQ4LoopHcCount + s) * 2;
      ws_stats[st_idx + 0] = rms_a;
      ws_stats[st_idx + 1] = rms_a;
    }
  }
}

// ---------------------------------------------------------------------------
// 2. HCCrossPassMixer Prep: per-stream GroupedRMSNorm(m_prev) -> u_out[M, 8192].
//    Grid: dim3(4, M), Block: 512 (LDS = 64 B).
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(512, 2) k_q4_loop_mx_norm(
    const float* __restrict__ m_prev, const float* __restrict__ norm_w1p,
    float* __restrict__ u_out, float eps) {
  __shared__ float s_red[16];
  const int s = blockIdx.x;
  const int t = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const size_t base4 = (static_cast<size_t>(t) * kQ4LoopHcCount + s) * 512;

  const float4 mv = reinterpret_cast<const float4*>(m_prev)[base4 + tid];
  const float4 wv = __ldg(reinterpret_cast<const float4*>(norm_w1p + static_cast<size_t>(s) * 2048) + tid);
  float ss = mv.x * mv.x + mv.y * mv.y + mv.z * mv.z + mv.w * mv.w;
  ss = q4l_warp_sum(ss);
  if (lane == 0) s_red[warp] = ss;
  __syncthreads();
  float tot = 0.0f;
  #pragma unroll
  for (int w = 0; w < 16; ++w) tot += s_red[w];
  const float inv = rsqrtf(tot * (1.0f / 2048.0f) + eps);
  reinterpret_cast<float4*>(u_out)[base4 + tid] =
      make_float4(mv.x * inv * wv.x, mv.y * inv * wv.y, mv.z * inv * wv.z, mv.w * inv * wv.w);
}

// ---------------------------------------------------------------------------
// 3. Low-Rank Stage A (BF16 weight [rank, K] x FP32 input -> FP32 mid[M, rank]).
//    TwoInputs=true reads virtual concat [x0(8192), x1(8192)] (K=16384, zero ws_cat copy!).
//    TwoInputs=false reads x0(8192) (K=8192).
//    100% coalesced uint4 BF16 loads, zero sm_80+ PTX. Grid: dim3(rank, M), Block: 256 (LDS = 32 B).
// ---------------------------------------------------------------------------
template <bool TwoInputs>
__global__ void __launch_bounds__(256, 2) k_q4_loop_lowrank_stageA_bf16(
    const float* __restrict__ x0, const float* __restrict__ x1,
    const uint16_t* __restrict__ A_bf16, float* __restrict__ mid_f32, int rank) {
  __shared__ float s_red[8];
  const int r = blockIdx.x;
  const int t = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  constexpr int kHalfElems = kQ4LoopStreamDim;             // 8192
  constexpr int kHalfU4 = kHalfElems / 8;                  // 1024 uint4s = 4 iters per thread
  constexpr int kIters = kHalfU4 / 256;
  static_assert(kHalfU4 == kIters * 256, "kHalfU4 must be divisible by 256");
  constexpr int kRowElems = TwoInputs ? (2 * kHalfElems) : kHalfElems;

  const uint4* a_row = reinterpret_cast<const uint4*>(A_bf16 + static_cast<size_t>(r) * kRowElems);
  const float4* x0_row = reinterpret_cast<const float4*>(x0 + static_cast<size_t>(t) * kHalfElems);

  float acc = 0.0f;
  #pragma unroll
  for (int iter = 0; iter < kIters; ++iter) {
    const int i = iter * 256 + tid;
    const uint4 av = __ldg(a_row + i);
    const float4 v0 = x0_row[2 * i + 0];
    const float4 v1 = x0_row[2 * i + 1];
    acc = fmaf(v0.x, __uint_as_float(av.x << 16), acc);
    acc = fmaf(v0.y, __uint_as_float(av.x & 0xFFFF0000u), acc);
    acc = fmaf(v0.z, __uint_as_float(av.y << 16), acc);
    acc = fmaf(v0.w, __uint_as_float(av.y & 0xFFFF0000u), acc);
    acc = fmaf(v1.x, __uint_as_float(av.z << 16), acc);
    acc = fmaf(v1.y, __uint_as_float(av.z & 0xFFFF0000u), acc);
    acc = fmaf(v1.z, __uint_as_float(av.w << 16), acc);
    acc = fmaf(v1.w, __uint_as_float(av.w & 0xFFFF0000u), acc);
  }
  if constexpr (TwoInputs) {
    const float4* x1_row = reinterpret_cast<const float4*>(x1 + static_cast<size_t>(t) * kHalfElems);
    const uint4* a_hi = a_row + kHalfU4;
    #pragma unroll
    for (int iter = 0; iter < kIters; ++iter) {
      const int i = iter * 256 + tid;
      const uint4 av = __ldg(a_hi + i);
      const float4 v0 = x1_row[2 * i + 0];
      const float4 v1 = x1_row[2 * i + 1];
      acc = fmaf(v0.x, __uint_as_float(av.x << 16), acc);
      acc = fmaf(v0.y, __uint_as_float(av.x & 0xFFFF0000u), acc);
      acc = fmaf(v0.z, __uint_as_float(av.y << 16), acc);
      acc = fmaf(v0.w, __uint_as_float(av.y & 0xFFFF0000u), acc);
      acc = fmaf(v1.x, __uint_as_float(av.z << 16), acc);
      acc = fmaf(v1.y, __uint_as_float(av.z & 0xFFFF0000u), acc);
      acc = fmaf(v1.z, __uint_as_float(av.w << 16), acc);
      acc = fmaf(v1.w, __uint_as_float(av.w & 0xFFFF0000u), acc);
    }
  }

  acc = q4l_warp_sum(acc);
  if (lane == 0) s_red[warp] = acc;
  __syncthreads();
  if (tid == 0) {
    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) tot += s_red[w];
    mid_f32[static_cast<size_t>(t) * rank + r] = tot;
  }
}

// ---------------------------------------------------------------------------
// 4. HCWorkspaceEntry Finalize (+ per-stream delta_rms_match + optional next HC norm epilogue).
//    Reads transposed B_t [rank, 8192] as 100% coalesced uint2 (4 BF16 / thread).
//    Grid: dim3(4, M), Block: 512, Dynamic SMEM: rank * 4 B (512 B @ rank=128).
// ---------------------------------------------------------------------------
template <bool DeltaRmsMatch, bool HasNextNorm, bool HasNextQ8>
__global__ void __launch_bounds__(512, 2) k_q4_loop_ws_fin(
    const float* __restrict__ anchor, const float* __restrict__ ns_buf,
    const float* __restrict__ ws_stats, const float* __restrict__ ws_mid,
    const uint16_t* __restrict__ entry_b_t_bf16,
    const float* __restrict__ gs_eff, const float* __restrict__ gm_eff,
    float* __restrict__ h_out,
    const float* __restrict__ next_w1p,
    float* __restrict__ Hn_next, __half* __restrict__ Hn_h_next,
    int32_t* __restrict__ Hn_qx_next, float* __restrict__ Hn_xsc_next,
    int rank, float eps) {
  extern __shared__ float smid[];
  __shared__ float s_red[16];
  const int s = blockIdx.x;
  const int t = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  for (int r = tid; r < rank; r += 512) {
    smid[r] = ws_mid[static_cast<size_t>(t) * rank + r];
  }
  __syncthreads();

  // Compute register-resident float4 delta for stream `s`, elements [4*tid .. 4*tid+3]
  const size_t col4_off = static_cast<size_t>(s) * 512 + tid;  // in units of 4 elements (uint2)
  const uint2* bt_base = reinterpret_cast<const uint2*>(entry_b_t_bf16) + col4_off;
  float4 dv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  for (int r = 0; r < rank; ++r) {
    const float m = smid[r];
    const uint2 bv = __ldg(bt_base + static_cast<size_t>(r) * (kQ4LoopStreamDim / 4));
    dv.x = fmaf(m, __uint_as_float(bv.x << 16), dv.x);
    dv.y = fmaf(m, __uint_as_float(bv.x & 0xFFFF0000u), dv.y);
    dv.z = fmaf(m, __uint_as_float(bv.y << 16), dv.z);
    dv.w = fmaf(m, __uint_as_float(bv.y & 0xFFFF0000u), dv.w);
  }

  const size_t st_idx = (static_cast<size_t>(t) * kQ4LoopHcCount + s) * 2;
  const float rms_a = ws_stats[st_idx + 0];
  const float s_scale = ws_stats[st_idx + 1];

  float d_scale = 1.0f;
  if constexpr (DeltaRmsMatch) {
    float ss_d = dv.x * dv.x + dv.y * dv.y + dv.z * dv.z + dv.w * dv.w;
    ss_d = q4l_warp_sum(ss_d);
    if (lane == 0) s_red[warp] = ss_d;
    __syncthreads();
    float tot_d = 0.0f;
    #pragma unroll
    for (int w = 0; w < 16; ++w) tot_d += s_red[w];
    d_scale = rms_a * rsqrtf(tot_d * (1.0f / 2048.0f) + eps);
  }

  const size_t base4 = (static_cast<size_t>(t) * kQ4LoopHcCount + s) * 512;
  const float4 av = reinterpret_cast<const float4*>(anchor)[base4 + tid];
  const float4 nsv = reinterpret_cast<const float4*>(ns_buf)[base4 + tid];
  const float4 gsv = __ldg(reinterpret_cast<const float4*>(gs_eff + static_cast<size_t>(s) * 2048) + tid);
  const float4 gmv = __ldg(reinterpret_cast<const float4*>(gm_eff + static_cast<size_t>(s) * 2048) + tid);

  float4 ov;
  ov.x = fmaf(gmv.x, dv.x * d_scale, fmaf(gsv.x, nsv.x * s_scale - av.x, av.x));
  ov.y = fmaf(gmv.y, dv.y * d_scale, fmaf(gsv.y, nsv.y * s_scale - av.y, av.y));
  ov.z = fmaf(gmv.z, dv.z * d_scale, fmaf(gsv.z, nsv.z * s_scale - av.z, av.z));
  ov.w = fmaf(gmv.w, dv.w * d_scale, fmaf(gsv.w, nsv.w * s_scale - av.w, av.w));
  reinterpret_cast<float4*>(h_out)[base4 + tid] = ov;

  if constexpr (HasNextNorm) {
    __syncthreads();  // reuse s_red safely after delta_rms_match reduction
    q4l_hc_norm_epilogue<HasNextQ8>(
        ov, s, t, tid, warp, lane, next_w1p, Hn_next, Hn_h_next, Hn_qx_next, Hn_xsc_next, eps, s_red);
  }
}

// ---------------------------------------------------------------------------
// 5. HCCrossPassMixer Finalize (+ per-stream delta_rms_match + optional next HC norm epilogue).
//    Grid: dim3(4, M), Block: 512, Dynamic SMEM: rank * 4 B (512 B @ rank=128).
// ---------------------------------------------------------------------------
template <bool DeltaRmsMatch, bool HasNextNorm, bool HasNextQ8>
__global__ void __launch_bounds__(512, 2) k_q4_loop_mx_fin(
    float* __restrict__ h_inout, const float* __restrict__ ws_mid,
    const uint16_t* __restrict__ mix_b_t_bf16,
    const float* __restrict__ g_eff, const float* __restrict__ one_plus_dk,
    const float* __restrict__ next_w1p,
    float* __restrict__ Hn_next, __half* __restrict__ Hn_h_next,
    int32_t* __restrict__ Hn_qx_next, float* __restrict__ Hn_xsc_next,
    int rank, float eps) {
  extern __shared__ float smid[];
  __shared__ float s_red_d[16], s_red_x[16];
  const int s = blockIdx.x;
  const int t = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  for (int r = tid; r < rank; r += 512) {
    smid[r] = ws_mid[static_cast<size_t>(t) * rank + r];
  }
  __syncthreads();

  const size_t col4_off = static_cast<size_t>(s) * 512 + tid;
  const uint2* bt_base = reinterpret_cast<const uint2*>(mix_b_t_bf16) + col4_off;
  float4 dv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  for (int r = 0; r < rank; ++r) {
    const float m = smid[r];
    const uint2 bv = __ldg(bt_base + static_cast<size_t>(r) * (kQ4LoopStreamDim / 4));
    dv.x = fmaf(m, __uint_as_float(bv.x << 16), dv.x);
    dv.y = fmaf(m, __uint_as_float(bv.x & 0xFFFF0000u), dv.y);
    dv.z = fmaf(m, __uint_as_float(bv.y << 16), dv.z);
    dv.w = fmaf(m, __uint_as_float(bv.y & 0xFFFF0000u), dv.w);
  }

  const size_t base4 = (static_cast<size_t>(t) * kQ4LoopHcCount + s) * 512;
  const float4 xv = reinterpret_cast<const float4*>(h_inout)[base4 + tid];

  float d_scale = 1.0f;
  if constexpr (DeltaRmsMatch) {
    float ss_d = dv.x * dv.x + dv.y * dv.y + dv.z * dv.z + dv.w * dv.w;
    float ss_x = xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
    ss_d = q4l_warp_sum(ss_d);
    ss_x = q4l_warp_sum(ss_x);
    if (lane == 0) {
      s_red_d[warp] = ss_d;
      s_red_x[warp] = ss_x;
    }
    __syncthreads();
    float tot_d = 0.0f, tot_x = 0.0f;
    #pragma unroll
    for (int w = 0; w < 16; ++w) {
      tot_d += s_red_d[w];
      tot_x += s_red_x[w];
    }
    d_scale = sqrtf(tot_x * (1.0f / 2048.0f) + eps) * rsqrtf(tot_d * (1.0f / 2048.0f) + eps);
  }

  const float4 gv = __ldg(reinterpret_cast<const float4*>(g_eff + static_cast<size_t>(s) * 2048) + tid);
  const float4 kv = __ldg(reinterpret_cast<const float4*>(one_plus_dk + static_cast<size_t>(s) * 2048) + tid);

  float4 ov;
  ov.x = fmaf(gv.x, dv.x * d_scale, kv.x * xv.x);
  ov.y = fmaf(gv.y, dv.y * d_scale, kv.y * xv.y);
  ov.z = fmaf(gv.z, dv.z * d_scale, kv.z * xv.z);
  ov.w = fmaf(gv.w, dv.w * d_scale, kv.w * xv.w);
  reinterpret_cast<float4*>(h_inout)[base4 + tid] = ov;

  if constexpr (HasNextNorm) {
    __syncthreads();
    q4l_hc_norm_epilogue<HasNextQ8>(
        ov, s, t, tid, warp, lane, next_w1p, Hn_next, Hn_h_next, Hn_qx_next, Hn_xsc_next, eps, s_red_d);
  }
}

// ---------------------------------------------------------------------------
// 6. LoopCD-Hidden (Per-Stream [4, 2048] and Global [8192] modes + optional outlier protection).
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(512, 2) k_q4_loop_cd_hidden_per_stream(
    float* __restrict__ h_inout, const float* __restrict__ m_ref,
    float omega, int rms_match, float outlier_thresh, float eps,
    const int32_t* __restrict__ row_mask) {
  __shared__ float s_red0[16], s_red1[16], s_red2[16];
  const int s = blockIdx.x;
  const int t = blockIdx.y;
  if (row_mask && row_mask[t] == 0) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const size_t base4 = (static_cast<size_t>(t) * kQ4LoopHcCount + s) * 512;

  const float4 mv = reinterpret_cast<const float4*>(h_inout)[base4 + tid];
  const float4 rv = reinterpret_cast<const float4*>(m_ref)[base4 + tid];

  if (outlier_thresh <= 0.0f) {
    const float4 cv = make_float4(
        fmaf(omega, mv.x - rv.x, mv.x), fmaf(omega, mv.y - rv.y, mv.y),
        fmaf(omega, mv.z - rv.z, mv.z), fmaf(omega, mv.w - rv.w, mv.w));
    float scale = 1.0f;
    if (rms_match) {
      float ss_m = mv.x * mv.x + mv.y * mv.y + mv.z * mv.z + mv.w * mv.w;
      float ss_c = cv.x * cv.x + cv.y * cv.y + cv.z * cv.z + cv.w * cv.w;
      ss_m = q4l_warp_sum(ss_m);
      ss_c = q4l_warp_sum(ss_c);
      if (lane == 0) {
        s_red0[warp] = ss_m;
        s_red1[warp] = ss_c;
      }
      __syncthreads();
      float tot_m = 0.0f, tot_c = 0.0f;
      #pragma unroll
      for (int w = 0; w < 16; ++w) {
        tot_m += s_red0[w];
        tot_c += s_red1[w];
      }
      scale = sqrtf(tot_m * (1.0f / 2048.0f) + eps) * rsqrtf(tot_c * (1.0f / 2048.0f) + eps);
    }
    reinterpret_cast<float4*>(h_inout)[base4 + tid] =
        make_float4(cv.x * scale, cv.y * scale, cv.z * scale, cv.w * scale);
    return;
  }

  // Outlier-guarded path: keep |m| > outlier_thresh * rms(m) untouched and exclude from RMS match
  float ss_all = mv.x * mv.x + mv.y * mv.y + mv.z * mv.z + mv.w * mv.w;
  ss_all = q4l_warp_sum(ss_all);
  if (lane == 0) s_red0[warp] = ss_all;
  __syncthreads();
  float tot_all = 0.0f;
  #pragma unroll
  for (int w = 0; w < 16; ++w) tot_all += s_red0[w];
  const float lim = outlier_thresh * sqrtf(tot_all * (1.0f / 2048.0f) + eps);

  const bool k0 = fabsf(mv.x) <= lim;
  const bool k1 = fabsf(mv.y) <= lim;
  const bool k2 = fabsf(mv.z) <= lim;
  const bool k3 = fabsf(mv.w) <= lim;
  const float4 cv = make_float4(
      k0 ? fmaf(omega, mv.x - rv.x, mv.x) : mv.x,
      k1 ? fmaf(omega, mv.y - rv.y, mv.y) : mv.y,
      k2 ? fmaf(omega, mv.z - rv.z, mv.z) : mv.z,
      k3 ? fmaf(omega, mv.w - rv.w, mv.w) : mv.w);

  float scale = 1.0f;
  if (rms_match) {
    float ss_m = (k0 ? mv.x * mv.x : 0.0f) + (k1 ? mv.y * mv.y : 0.0f) +
                 (k2 ? mv.z * mv.z : 0.0f) + (k3 ? mv.w * mv.w : 0.0f);
    float ss_c = (k0 ? cv.x * cv.x : 0.0f) + (k1 ? cv.y * cv.y : 0.0f) +
                 (k2 ? cv.z * cv.z : 0.0f) + (k3 ? cv.w * cv.w : 0.0f);
    float cnt = static_cast<float>((k0 ? 1 : 0) + (k1 ? 1 : 0) + (k2 ? 1 : 0) + (k3 ? 1 : 0));
    ss_m = q4l_warp_sum(ss_m);
    ss_c = q4l_warp_sum(ss_c);
    cnt = q4l_warp_sum(cnt);
    if (lane == 0) {
      s_red0[warp] = ss_m;
      s_red1[warp] = ss_c;
      s_red2[warp] = cnt;
    }
    __syncthreads();
    float tm = 0.0f, tc = 0.0f, tcnt = 0.0f;
    #pragma unroll
    for (int w = 0; w < 16; ++w) {
      tm += s_red0[w];
      tc += s_red1[w];
      tcnt += s_red2[w];
    }
    if (tcnt > 0.0f) {
      const float inv_c = 1.0f / tcnt;
      scale = sqrtf(tm * inv_c + eps) * rsqrtf(tc * inv_c + eps);
    }
  }
  reinterpret_cast<float4*>(h_inout)[base4 + tid] = make_float4(
      k0 ? cv.x * scale : mv.x, k1 ? cv.y * scale : mv.y,
      k2 ? cv.z * scale : mv.z, k3 ? cv.w * scale : mv.w);
}

__global__ void __launch_bounds__(512, 2) k_q4_loop_cd_hidden_global(
    float* __restrict__ h_inout, const float* __restrict__ m_ref,
    float omega, int rms_match, float outlier_thresh, float eps,
    const int32_t* __restrict__ row_mask) {
  __shared__ float s_red0[16], s_red1[16], s_red2[16];
  const int t = blockIdx.x;
  if (row_mask && row_mask[t] == 0) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  float4* h4 = reinterpret_cast<float4*>(h_inout) + static_cast<size_t>(t) * 2048;
  const float4* r4 = reinterpret_cast<const float4*>(m_ref) + static_cast<size_t>(t) * 2048;

  float4 mv[4], cv[4];
  float ss_all = 0.0f;
  #pragma unroll
  for (int s = 0; s < 4; ++s) {
    mv[s] = h4[s * 512 + tid];
    ss_all += mv[s].x * mv[s].x + mv[s].y * mv[s].y + mv[s].z * mv[s].z + mv[s].w * mv[s].w;
  }

  float lim = 1e30f;
  if (outlier_thresh > 0.0f) {
    ss_all = q4l_warp_sum(ss_all);
    if (lane == 0) s_red0[warp] = ss_all;
    __syncthreads();
    float tot_all = 0.0f;
    #pragma unroll
    for (int w = 0; w < 16; ++w) tot_all += s_red0[w];
    lim = outlier_thresh * sqrtf(tot_all * (1.0f / 8192.0f) + eps);
  }

  float ss_m = 0.0f, ss_c = 0.0f, cnt = 0.0f;
  bool keep[4][4];
  #pragma unroll
  for (int s = 0; s < 4; ++s) {
    const float4 rv = r4[s * 512 + tid];
    const bool k0 = (outlier_thresh <= 0.0f) || (fabsf(mv[s].x) <= lim);
    const bool k1 = (outlier_thresh <= 0.0f) || (fabsf(mv[s].y) <= lim);
    const bool k2 = (outlier_thresh <= 0.0f) || (fabsf(mv[s].z) <= lim);
    const bool k3 = (outlier_thresh <= 0.0f) || (fabsf(mv[s].w) <= lim);
    keep[s][0] = k0; keep[s][1] = k1; keep[s][2] = k2; keep[s][3] = k3;
    cv[s] = make_float4(
        k0 ? fmaf(omega, mv[s].x - rv.x, mv[s].x) : mv[s].x,
        k1 ? fmaf(omega, mv[s].y - rv.y, mv[s].y) : mv[s].y,
        k2 ? fmaf(omega, mv[s].z - rv.z, mv[s].z) : mv[s].z,
        k3 ? fmaf(omega, mv[s].w - rv.w, mv[s].w) : mv[s].w);
    if (rms_match) {
      ss_m += (k0 ? mv[s].x * mv[s].x : 0.0f) + (k1 ? mv[s].y * mv[s].y : 0.0f) +
              (k2 ? mv[s].z * mv[s].z : 0.0f) + (k3 ? mv[s].w * mv[s].w : 0.0f);
      ss_c += (k0 ? cv[s].x * cv[s].x : 0.0f) + (k1 ? cv[s].y * cv[s].y : 0.0f) +
              (k2 ? cv[s].z * cv[s].z : 0.0f) + (k3 ? cv[s].w * cv[s].w : 0.0f);
      cnt += static_cast<float>((k0 ? 1 : 0) + (k1 ? 1 : 0) + (k2 ? 1 : 0) + (k3 ? 1 : 0));
    }
  }

  float scale = 1.0f;
  if (rms_match) {
    ss_m = q4l_warp_sum(ss_m);
    ss_c = q4l_warp_sum(ss_c);
    cnt = q4l_warp_sum(cnt);
    if (lane == 0) {
      s_red0[warp] = ss_m;
      s_red1[warp] = ss_c;
      s_red2[warp] = cnt;
    }
    __syncthreads();
    float tm = 0.0f, tc = 0.0f, tcnt = 0.0f;
    #pragma unroll
    for (int w = 0; w < 16; ++w) {
      tm += s_red0[w];
      tc += s_red1[w];
      tcnt += s_red2[w];
    }
    if (tcnt > 0.0f) {
      const float inv_c = 1.0f / tcnt;
      scale = sqrtf(tm * inv_c + eps) * rsqrtf(tc * inv_c + eps);
    }
  }

  #pragma unroll
  for (int s = 0; s < 4; ++s) {
    h4[s * 512 + tid] = make_float4(
        keep[s][0] ? cv[s].x * scale : mv[s].x,
        keep[s][1] ? cv[s].y * scale : mv[s].y,
        keep[s][2] ? cv[s].z * scale : mv[s].z,
        keep[s][3] ? cv[s].w * scale : mv[s].w);
  }
}

// ---------------------------------------------------------------------------
// 7. <think>...</think> state machine (CUDA Graph safe, 0 host sync).
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(32) k_q4_loop_think_mask(
    const int32_t* __restrict__ d_toks, int M, int commit_now,
    int start_id, int end_id,
    int32_t* __restrict__ d_think_state, int32_t* __restrict__ d_row_mask) {
  if (threadIdx.x != 0) return;
  int cur = *d_think_state;
  for (int t = 0; t < M; ++t) {
    const int32_t tok = d_toks[t];
    if (tok == start_id) cur = 1;
    else if (tok == end_id) cur = 0;  // include_end_token = false
    d_row_mask[t] = cur;
  }
  if (commit_now && M > 0) {
    *d_think_state = d_row_mask[M - 1];
  }
}

__global__ void __launch_bounds__(32) k_q4_loop_think_commit(
    const int32_t* __restrict__ d_row_mask, const int32_t* __restrict__ d_n_commit,
    int32_t* __restrict__ d_think_state) {
  if (threadIdx.x != 0) return;
  const int nc = *d_n_commit;
  if (nc > 0) {
    *d_think_state = d_row_mask[nc - 1];
  }
}

template <typename T>
T* q4l_alloc_zero(Q4LoopState& st, size_t count, size_t* counter) {
  T* p = nullptr;
  const size_t bytes = std::max<size_t>(count * sizeof(T), 256u);
  q4l_ck(cudaMalloc(&p, bytes), "cudaMalloc");
  st.gpu_allocs.push_back(p);
  q4l_ck(cudaMemset(p, 0, bytes), "cudaMemset");
  if (counter) *counter += bytes;
  return p;
}

template <typename T>
T* q4l_upload(Q4LoopState& st, const std::vector<T>& v, size_t* counter) {
  T* p = nullptr;
  const size_t bytes = v.size() * sizeof(T);
  const size_t alloc_sz = std::max<size_t>(bytes, 256u);
  q4l_ck(cudaMalloc(&p, alloc_sz), "cudaMalloc weight");
  st.gpu_allocs.push_back(p);
  if (bytes > 0) {
    q4l_ck(cudaMemcpy(p, v.data(), bytes, cudaMemcpyHostToDevice), "cudaMemcpy H2D");
  }
  if (counter) *counter += alloc_sz;
  return p;
}

}  // namespace

void Q4LoopState::free_all() noexcept {
  for (void* p : gpu_allocs) {
    if (p) (void)cudaFree(p);
  }
  gpu_allocs.clear();
  on = false;
  ws = Q4LoopWorkspaceEntry{};
  mixers.clear();
  mixer_slot_of_layer.fill(-1);
  max_tokens = 0;
  anchor = m0 = m_prev = m_penult = ws_mid = ws_stats = ws_ns_owned = ws_na_owned = nullptr;
  d_think_state = d_row_think_mask = nullptr;
  adapter_bytes = 0;
  scratch_bytes = 0;
}

void q4_loop_load(Q4LoopState& st, const Q4LoopLoadOptions& opt,
                  int max_tokens, bool alloc_own_norm_scratch) {
  st.free_all();
  Q4LoopHostBundle host;
  q4_loop_parse_host(opt, host);
  st.cfg = host.cfg;
  st.mixer_slot_of_layer = host.mixer_slot_of_layer;

  if (st.cfg.num_passes <= 1) {
    st.on = false;
    return;
  }

  try {
    size_t abytes = 0;
    size_t sbytes = 0;
    const int n_extra = st.cfg.num_passes - 1;

    // 1. Upload HCWorkspaceEntry
    st.ws.rank = host.ws_rank;
    st.ws.norm_s_w1p = q4l_upload(st, host.norm_s_w1p, &abytes);
    st.ws.norm_a_w1p = q4l_upload(st, host.norm_a_w1p, &abytes);
    st.ws.entry_a_bf16 = q4l_upload(st, host.entry_a_bf16, &abytes);
    st.ws.entry_b_t_bf16 = q4l_upload(st, host.entry_b_t_bf16, &abytes);
    st.ws.gs_eff.resize(static_cast<size_t>(n_extra));
    st.ws.gm_eff.resize(static_cast<size_t>(n_extra));
    for (int e = 0; e < n_extra; ++e) {
      st.ws.gs_eff[e] = q4l_upload(st, host.ws_gs_eff[e], &abytes);
      st.ws.gm_eff[e] = q4l_upload(st, host.ws_gm_eff[e], &abytes);
    }

    // 2. Upload HCCrossPassMixers
    int max_rank = std::max(16, st.ws.rank);
    st.mixers.resize(host.mixers.size());
    for (size_t mi = 0; mi < host.mixers.size(); ++mi) {
      const auto& hm = host.mixers[mi];
      auto& dm = st.mixers[mi];
      dm.layer_id = hm.layer_id;
      dm.rank = hm.rank;
      max_rank = std::max(max_rank, dm.rank);
      dm.norm_w1p = q4l_upload(st, hm.norm_w1p, &abytes);
      dm.mix_a_bf16 = q4l_upload(st, hm.mix_a_bf16, &abytes);
      dm.mix_b_t_bf16 = q4l_upload(st, hm.mix_b_t_bf16, &abytes);
      dm.g_eff.resize(static_cast<size_t>(n_extra));
      dm.one_plus_dk.resize(static_cast<size_t>(n_extra));
      for (int e = 0; e < n_extra; ++e) {
        dm.g_eff[e] = q4l_upload(st, hm.g_eff[e], &abytes);
        dm.one_plus_dk[e] = q4l_upload(st, hm.one_plus_dk[e], &abytes);
      }
    }

    // 3. Allocate minimal scratch buffers
    st.max_tokens = std::max(1, max_tokens);
    const size_t h_elems = static_cast<size_t>(st.max_tokens) * kQ4LoopStreamDim;
    st.anchor = q4l_alloc_zero<float>(st, h_elems, &sbytes);
    st.m_prev = q4l_alloc_zero<float>(st, h_elems, &sbytes);
    if (st.cfg.cd_omega != 0.0f) {
      st.m0 = q4l_alloc_zero<float>(st, h_elems, &sbytes);
      if (st.cfg.num_passes >= 3 && !st.cfg.cd_ref_first) {
        st.m_penult = q4l_alloc_zero<float>(st, h_elems, &sbytes);
      }
    }
    st.ws_mid = q4l_alloc_zero<float>(st, static_cast<size_t>(st.max_tokens) * max_rank, &sbytes);
    st.ws_stats = q4l_alloc_zero<float>(st, static_cast<size_t>(st.max_tokens) * kQ4LoopHcCount * 2, &sbytes);
    if (alloc_own_norm_scratch) {
      st.ws_ns_owned = q4l_alloc_zero<float>(st, h_elems, &sbytes);
      st.ws_na_owned = q4l_alloc_zero<float>(st, h_elems, &sbytes);
    }
    st.d_think_state = q4l_alloc_zero<int32_t>(st, 1, &sbytes);
    st.d_row_think_mask = q4l_alloc_zero<int32_t>(st, static_cast<size_t>(st.max_tokens), &sbytes);

    q4l_ck(cudaStreamSynchronize(nullptr), "q4_loop_load legacy stream sync");
    st.adapter_bytes = abytes;
    st.scratch_bytes = sbytes;
    st.on = true;
  } catch (...) {
    st.free_all();
    throw;
  }
}

void q4_loop_reset_state(Q4LoopState& st, cudaStream_t s) {
  if (!st.on || !st.d_think_state) return;
  q4l_ck(cudaMemsetAsync(st.d_think_state, 0, sizeof(int32_t), s), "reset d_think_state");
}

void q4_loop_ensure_cd_buffers(Q4LoopState& st) {
  if (!st.on) return;
  const size_t h_elems = static_cast<size_t>(st.max_tokens) * kQ4LoopStreamDim;
  bool allocated = false;
  if (!st.m0) {
    st.m0 = q4l_alloc_zero<float>(st, h_elems, &st.scratch_bytes);
    allocated = true;
  }
  if (st.cfg.num_passes >= 3 && !st.cfg.cd_ref_first && !st.m_penult) {
    st.m_penult = q4l_alloc_zero<float>(st, h_elems, &st.scratch_bytes);
    allocated = true;
  }
  if (allocated) {
    q4l_ck(cudaStreamSynchronize(nullptr), "q4_loop_ensure_cd_buffers legacy stream sync");
  }
}

void launch_q4_loop_workspace_entry(
    const float* anchor, const float* s_prev, const Q4LoopWorkspaceEntry& ws,
    int pass_e, bool s_hat_rms_match, bool delta_rms_match, float eps,
    float* h_out, float* ns_buf, float* na_buf, float* ws_stats, float* ws_mid,
    const Q4LoopHcNextNormDesc* next_norm_opt, int M, cudaStream_t s) {
  if (M <= 0) return;
  if (s_hat_rms_match) {
    k_q4_loop_ws_prep<true><<<dim3(kQ4LoopHcCount, M), 512, 0, s>>>(
        anchor, s_prev, ws.norm_s_w1p, ws.norm_a_w1p, ns_buf, na_buf, ws_stats, eps);
  } else {
    k_q4_loop_ws_prep<false><<<dim3(kQ4LoopHcCount, M), 512, 0, s>>>(
        anchor, s_prev, ws.norm_s_w1p, ws.norm_a_w1p, ns_buf, na_buf, ws_stats, eps);
  }
  k_q4_loop_lowrank_stageA_bf16<true><<<dim3(ws.rank, M), 256, 0, s>>>(
      ns_buf, na_buf, ws.entry_a_bf16, ws_mid, ws.rank);

  const size_t smem = static_cast<size_t>(ws.rank) * sizeof(float);
  const bool has_nn = (next_norm_opt && next_norm_opt->next_w1p && next_norm_opt->Hn_next);
  const bool has_q8 = has_nn && (next_norm_opt->Hn_qx_next && next_norm_opt->Hn_xsc_next);
  const float* nw = has_nn ? next_norm_opt->next_w1p : nullptr;
  float* hn = has_nn ? next_norm_opt->Hn_next : nullptr;
  __half* hnh = has_nn ? next_norm_opt->Hn_h_next : nullptr;
  int32_t* hnqx = has_q8 ? next_norm_opt->Hn_qx_next : nullptr;
  float* hnxsc = has_q8 ? next_norm_opt->Hn_xsc_next : nullptr;
  const float neps = has_nn ? next_norm_opt->eps : eps;

  auto dispatch_fin = [&](auto drm_tag) {
    constexpr bool kDrm = decltype(drm_tag)::value;
    if (!has_nn) {
      k_q4_loop_ws_fin<kDrm, false, false><<<dim3(kQ4LoopHcCount, M), 512, smem, s>>>(
          anchor, ns_buf, ws_stats, ws_mid, ws.entry_b_t_bf16,
          ws.gs_eff[static_cast<size_t>(pass_e)], ws.gm_eff[static_cast<size_t>(pass_e)],
          h_out, nullptr, nullptr, nullptr, nullptr, nullptr, ws.rank, eps);
    } else if (!has_q8) {
      k_q4_loop_ws_fin<kDrm, true, false><<<dim3(kQ4LoopHcCount, M), 512, smem, s>>>(
          anchor, ns_buf, ws_stats, ws_mid, ws.entry_b_t_bf16,
          ws.gs_eff[static_cast<size_t>(pass_e)], ws.gm_eff[static_cast<size_t>(pass_e)],
          h_out, nw, hn, hnh, nullptr, nullptr, ws.rank, neps);
    } else {
      k_q4_loop_ws_fin<kDrm, true, true><<<dim3(kQ4LoopHcCount, M), 512, smem, s>>>(
          anchor, ns_buf, ws_stats, ws_mid, ws.entry_b_t_bf16,
          ws.gs_eff[static_cast<size_t>(pass_e)], ws.gm_eff[static_cast<size_t>(pass_e)],
          h_out, nw, hn, hnh, hnqx, hnxsc, ws.rank, neps);
    }
  };
  if (delta_rms_match) dispatch_fin(std::true_type{});
  else dispatch_fin(std::false_type{});
}

void launch_q4_loop_cross_mixer(
    float* h_inout, const float* m_prev, const Q4LoopCrossMixer& mx,
    int pass_e, bool delta_rms_match, float eps,
    float* u_buf, float* ws_mid,
    const Q4LoopHcNextNormDesc* next_norm_opt, int M, cudaStream_t s) {
  if (M <= 0) return;
  k_q4_loop_mx_norm<<<dim3(kQ4LoopHcCount, M), 512, 0, s>>>(m_prev, mx.norm_w1p, u_buf, eps);
  k_q4_loop_lowrank_stageA_bf16<false><<<dim3(mx.rank, M), 256, 0, s>>>(
      u_buf, nullptr, mx.mix_a_bf16, ws_mid, mx.rank);

  const size_t smem = static_cast<size_t>(mx.rank) * sizeof(float);
  const bool has_nn = (next_norm_opt && next_norm_opt->next_w1p && next_norm_opt->Hn_next);
  const bool has_q8 = has_nn && (next_norm_opt->Hn_qx_next && next_norm_opt->Hn_xsc_next);
  const float* nw = has_nn ? next_norm_opt->next_w1p : nullptr;
  float* hn = has_nn ? next_norm_opt->Hn_next : nullptr;
  __half* hnh = has_nn ? next_norm_opt->Hn_h_next : nullptr;
  int32_t* hnqx = has_q8 ? next_norm_opt->Hn_qx_next : nullptr;
  float* hnxsc = has_q8 ? next_norm_opt->Hn_xsc_next : nullptr;
  const float neps = has_nn ? next_norm_opt->eps : eps;

  auto dispatch_fin = [&](auto drm_tag) {
    constexpr bool kDrm = decltype(drm_tag)::value;
    if (!has_nn) {
      k_q4_loop_mx_fin<kDrm, false, false><<<dim3(kQ4LoopHcCount, M), 512, smem, s>>>(
          h_inout, ws_mid, mx.mix_b_t_bf16,
          mx.g_eff[static_cast<size_t>(pass_e)], mx.one_plus_dk[static_cast<size_t>(pass_e)],
          nullptr, nullptr, nullptr, nullptr, nullptr, mx.rank, eps);
    } else if (!has_q8) {
      k_q4_loop_mx_fin<kDrm, true, false><<<dim3(kQ4LoopHcCount, M), 512, smem, s>>>(
          h_inout, ws_mid, mx.mix_b_t_bf16,
          mx.g_eff[static_cast<size_t>(pass_e)], mx.one_plus_dk[static_cast<size_t>(pass_e)],
          nw, hn, hnh, nullptr, nullptr, mx.rank, neps);
    } else {
      k_q4_loop_mx_fin<kDrm, true, true><<<dim3(kQ4LoopHcCount, M), 512, smem, s>>>(
          h_inout, ws_mid, mx.mix_b_t_bf16,
          mx.g_eff[static_cast<size_t>(pass_e)], mx.one_plus_dk[static_cast<size_t>(pass_e)],
          nw, hn, hnh, hnqx, hnxsc, mx.rank, neps);
    }
  };
  if (delta_rms_match) dispatch_fin(std::true_type{});
  else dispatch_fin(std::false_type{});
}

void launch_q4_loop_cd_hidden(
    float* h_inout, const float* m_ref,
    float omega, bool rms_match, bool per_stream, float outlier_rms_thresh, float eps,
    const int32_t* row_mask, int M, cudaStream_t s) {
  if (M <= 0 || omega == 0.0f) return;
  if (per_stream) {
    k_q4_loop_cd_hidden_per_stream<<<dim3(kQ4LoopHcCount, M), 512, 0, s>>>(
        h_inout, m_ref, omega, rms_match ? 1 : 0, outlier_rms_thresh, eps, row_mask);
  } else {
    k_q4_loop_cd_hidden_global<<<dim3(M), 512, 0, s>>>(
        h_inout, m_ref, omega, rms_match ? 1 : 0, outlier_rms_thresh, eps, row_mask);
  }
}

void launch_q4_loop_think_mask(
    const int32_t* d_toks, int M, bool commit_now,
    int start_id, int end_id,
    int32_t* d_think_state, int32_t* d_row_mask, cudaStream_t s) {
  if (M <= 0 || !d_toks || !d_think_state || !d_row_mask) return;
  k_q4_loop_think_mask<<<dim3(1), 32, 0, s>>>(
      d_toks, M, commit_now ? 1 : 0, start_id, end_id, d_think_state, d_row_mask);
}

void launch_q4_loop_think_commit(
    const int32_t* d_row_mask, const int32_t* d_n_commit,
    int32_t* d_think_state, cudaStream_t s) {
  if (!d_row_mask || !d_n_commit || !d_think_state) return;
  k_q4_loop_think_commit<<<dim3(1), 32, 0, s>>>(d_row_mask, d_n_commit, d_think_state);
}

#endif  // YSKN_Q4_LOOP_HOST_ONLY

}  // namespace yskn_q4
