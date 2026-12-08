// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
//
// Native Vulkan stackable subblock directional steering (`steer_v1`, `steer_v2` CAST safetensors & raw `.f32`).
// Host spec/file parsing matches `src/qwen4/q4_steer.cu` bit-for-bit; GPU execution dispatches
// `shaders/steer/steer_subblock` (erasure-only) or `shaders/steer/steer_cast` (CAST/hybrid).
#include "q4_vk_steer.hpp"
#include "../qwen4/q4_state_blob.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace yskn_q4_vk {
namespace {

constexpr const char* kSteerShader = "shaders/steer/steer_subblock";
constexpr const char* kSteerCastShader = "shaders/steer/steer_cast";

struct SteerPush {
  uint32_t T;
  uint32_t D;
  uint32_t K;
  uint32_t preserve_norm;
  uint32_t in_off;
  uint32_t out_off;
  uint32_t scale_off;
};
static_assert(sizeof(SteerPush) == 28, "SteerPush size mismatch");

struct SteerCastPush {
  uint32_t T;
  uint32_t D;
  uint32_t K;
  uint32_t M;
  uint32_t preserve_norm;
  uint32_t in_off;
  uint32_t out_off;
  uint32_t scale_off;
  uint32_t gate_off;
  uint32_t add_off;
  uint32_t scalar_off;
};
static_assert(sizeof(SteerCastPush) == 44, "SteerCastPush size mismatch");

std::string ascii_lower(std::string s) {
  for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  return s;
}

bool ends_with_ci(const std::string& s, const std::string& suf) {
  if (s.size() < suf.size()) return false;
  return ascii_lower(s.substr(s.size() - suf.size())) == ascii_lower(suf);
}

float parse_finite_float(const std::string& raw, const std::string& opt_name) {
  if (raw.empty()) {
    throw std::runtime_error("Invalid --steer option '" + opt_name + "': empty value");
  }
  char* end = nullptr;
  const float v = std::strtof(raw.c_str(), &end);
  if (end != raw.c_str() + raw.size() || !std::isfinite(v)) {
    throw std::runtime_error("Invalid --steer option '" + opt_name + "': expected finite float, got '" + raw + "'");
  }
  return v;
}

bool parse_bool_flag(const std::string& raw, const std::string& opt_name) {
  const std::string low = ascii_lower(raw);
  if (low == "1" || low == "true") return true;
  if (low == "0" || low == "false") return false;
  throw std::runtime_error("Invalid --steer option '" + opt_name + "': expected 0 or 1, got '" + raw + "'");
}

int parse_meta_int(const nlohmann::json& j, const char* key) {
  if (!j.contains(key)) {
    throw std::runtime_error(std::string("Missing steer_v1 metadata key: ") + key);
  }
  const auto& v = j.at(key);
  if (v.is_number_integer()) {
    return v.get<int>();
  }
  if (v.is_string()) {
    const std::string s = v.get<std::string>();
    if (s.empty()) throw std::runtime_error(std::string("Invalid steer_v1 metadata key: ") + key);
    char* end = nullptr;
    const long long val = std::strtoll(s.c_str(), &end, 10);
    if (end != s.c_str() + s.size()) {
      throw std::runtime_error(std::string("Invalid steer_v1 integer metadata '") + key + "': " + s);
    }
    return static_cast<int>(val);
  }
  throw std::runtime_error(std::string("Invalid steer_v1 metadata type for key: ") + key);
}

bool parse_meta_bool(const nlohmann::json& j, const char* key, bool default_val) {
  if (!j.contains(key)) return default_val;
  const auto& v = j.at(key);
  if (v.is_boolean()) return v.get<bool>();
  if (v.is_number_integer()) {
    const int n = v.get<int>();
    if (n == 0 || n == 1) return n != 0;
  }
  if (v.is_string()) {
    return parse_bool_flag(v.get<std::string>(), key);
  }
  throw std::runtime_error(std::string("Invalid steer_v1 metadata value for key: ") + key);
}

struct StLoadedTensor {
  std::vector<int64_t> shape;
  std::vector<float> data;
};

StLoadedTensor read_safetensor_f32(
    const nlohmann::json& hdr, const yskn_q4::MmapFile& mf, size_t data_base, const std::string& name) {
  if (!hdr.contains(name) || !hdr.at(name).is_object()) {
    throw std::runtime_error("Missing steer_v1 tensor: " + name);
  }
  const auto& t = hdr.at(name);
  if (!t.contains("dtype") || !t.at("dtype").is_string() ||
      !t.contains("shape") || !t.at("shape").is_array() ||
      !t.contains("data_offsets") || !t.at("data_offsets").is_array() ||
      t.at("data_offsets").size() != 2) {
    throw std::runtime_error("Invalid steer_v1 tensor header for: " + name);
  }
  const std::string dtype = t.at("dtype").get<std::string>();
  size_t elem_bytes = 0;
  if (dtype == "F32") elem_bytes = 4;
  else if (dtype == "F16" || dtype == "BF16") elem_bytes = 2;
  else throw std::runtime_error("Unsupported steer_v1 tensor dtype '" + dtype + "' for: " + name);

  StLoadedTensor out;
  size_t numel = 1;
  for (const auto& dv : t.at("shape")) {
    if (!dv.is_number_integer()) throw std::runtime_error("Invalid steer_v1 shape for: " + name);
    const int64_t d = dv.get<int64_t>();
    if (d < 0) throw std::runtime_error("Invalid negative steer_v1 dimension for: " + name);
    out.shape.push_back(d);
    if (d == 0) {
      numel = 0;
    } else if (numel > (std::numeric_limits<size_t>::max() / static_cast<size_t>(d))) {
      throw std::runtime_error("Invalid steer_v1 tensor size overflow for: " + name);
    } else {
      numel *= static_cast<size_t>(d);
    }
  }
  const uint64_t off0 = t.at("data_offsets").at(0).get<uint64_t>();
  const uint64_t off1 = t.at("data_offsets").at(1).get<uint64_t>();
  const uint64_t base_u64 = static_cast<uint64_t>(data_base);
  const uint64_t size_u64 = static_cast<uint64_t>(mf.size);
  if (base_u64 > size_u64 || off1 < off0 || off1 > (size_u64 - base_u64)) {
    throw std::runtime_error("Truncated steer_v1 tensor data for: " + name);
  }
  if (off1 - off0 != static_cast<uint64_t>(numel) * elem_bytes) {
    throw std::runtime_error("Invalid steer_v1 byte size for tensor: " + name);
  }

  out.data.resize(numel);
  const uint8_t* src = mf.base + data_base + off0;
  if (dtype == "F32") {
    if (numel > 0) std::memcpy(out.data.data(), src, numel * sizeof(float));
  } else if (dtype == "F16") {
    for (size_t i = 0; i < numel; ++i) {
      uint16_t bits = 0;
      std::memcpy(&bits, src + i * 2, sizeof(uint16_t));
      out.data[i] = q4_vk_f16_to_f32(bits);
    }
  } else {
    for (size_t i = 0; i < numel; ++i) {
      uint16_t bits = 0;
      std::memcpy(&bits, src + i * 2, sizeof(uint16_t));
      out.data[i] = q4_vk_bf16_to_f32(bits);
    }
  }
  for (size_t i = 0; i < numel; ++i) {
    if (!std::isfinite(out.data[i])) {
      throw std::runtime_error("Invalid non-finite float in steer_v1 tensor: " + name);
    }
  }
  return out;
}

bool vec_is_nonzero(const float* v, int D) {
  for (int d = 0; d < D; ++d) {
    if (v[d] != 0.0f) return true;
  }
  return false;
}

bool load_steer_v1_subblock(
    const nlohmann::json& hdr, const yskn_q4::MmapFile& mf, size_t data_base,
    const std::string& prefix, int L, int D, float block_mult,
    bool& out_present, int& out_K, bool& out_symmetric,
    std::vector<float>& out_in, std::vector<float>& out_out, std::vector<float>& out_scales) {
  const std::string k_in = prefix + "_in";
  const std::string k_out = prefix + "_out";
  const std::string k_sc = prefix + "_scale";
  const bool has_in = hdr.contains(k_in);
  const bool has_out = hdr.contains(k_out);
  const bool has_sc = hdr.contains(k_sc);
  if (!has_in) {
    if (has_out || has_sc) {
      throw std::runtime_error("Invalid steer_v1: '" + prefix + "_out'/'_scale' present without '" + k_in + "'");
    }
    out_present = false;
    out_K = 0;
    return false;
  }

  auto normalize_subblock_k = [L, D](const std::vector<int64_t>& shape, const std::string& name) -> int {
    if (shape.size() == 3 && shape[0] == L && shape[2] == D) {
      return static_cast<int>(shape[1]);
    }
    if (shape.size() == 2 && shape[0] == L && shape[1] == D) {
      return 1;
    }
    throw std::runtime_error("Invalid steer_v1 tensor shape for '" + name + "' (expected [num_layers, K, hidden_size])");
  };

  out_present = true;
  StLoadedTensor tin = read_safetensor_f32(hdr, mf, data_base, k_in);
  const int K = normalize_subblock_k(tin.shape, k_in);
  out_K = K;
  out_in = std::move(tin.data);

  if (has_out) {
    StLoadedTensor tout = read_safetensor_f32(hdr, mf, data_base, k_out);
    const int out_K_norm = normalize_subblock_k(tout.shape, k_out);
    if (out_K_norm != K || tout.data.size() != out_in.size()) {
      throw std::runtime_error("Invalid steer_v1 tensor shape mismatch between '" + k_in + "' and '" + k_out + "'");
    }
    out_symmetric = false;
    out_out = std::move(tout.data);
  } else {
    out_symmetric = true;
    out_out.clear();
  }

  out_scales.assign(static_cast<size_t>(L) * static_cast<size_t>(K), block_mult);
  if (has_sc) {
    StLoadedTensor tsc = read_safetensor_f32(hdr, mf, data_base, k_sc);
    if (tsc.shape.size() == 1 && tsc.shape[0] == L) {
      for (int l = 0; l < L; ++l) {
        const float sv = tsc.data[static_cast<size_t>(l)] * block_mult;
        for (int k = 0; k < K; ++k) {
          out_scales[static_cast<size_t>(l) * static_cast<size_t>(K) + static_cast<size_t>(k)] = sv;
        }
      }
    } else if (tsc.shape.size() == 2 && tsc.shape[0] == L && tsc.shape[1] == K) {
      for (size_t i = 0; i < tsc.data.size(); ++i) {
        out_scales[i] = tsc.data[i] * block_mult;
      }
    } else {
      throw std::runtime_error("Invalid steer_v1 tensor shape for '" + k_sc + "' (expected [L] or [L, K])");
    }
  }
  return true;
}

bool load_steer_v2_cast_subblock(
    const nlohmann::json& hdr, const yskn_q4::MmapFile& mf, size_t data_base,
    const std::string& prefix, int L, int D, float alpha_mult, float tau_shift,
    bool& out_present, int& out_M,
    std::vector<float>& out_gate, std::vector<float>& out_add,
    std::vector<float>& out_tau, std::vector<float>& out_cap, std::vector<float>& out_alpha) {
  const std::string k_g = prefix + "_gate";
  const std::string k_a = prefix + "_add";
  const std::string k_t = prefix + "_tau";
  const std::string k_c = prefix + "_cap";
  const std::string k_al = prefix + "_alpha";
  const bool has_g = hdr.contains(k_g);
  const bool has_a = hdr.contains(k_a);
  const bool has_t = hdr.contains(k_t);
  if (!has_g && !has_a) {
    if (has_t || hdr.contains(k_c) || hdr.contains(k_al)) {
      throw std::runtime_error("Invalid steer_v2: '" + prefix + "' scalars present without '_gate'");
    }
    out_present = false;
    out_M = 0;
    return false;
  }
  if (!has_g || !has_a) {
    throw std::runtime_error("Invalid steer_v2: both '" + prefix + "_gate' and '_add' must be present");
  }

  auto norm_mat = [L, D](const std::vector<int64_t>& shape, const std::string& name) -> int {
    if (shape.size() == 3 && shape[0] == L && shape[2] == D && shape[1] > 0) return static_cast<int>(shape[1]);
    if (shape.size() == 2 && shape[0] == L && shape[1] == D) return 1;
    throw std::runtime_error("Invalid steer_v2 tensor shape for '" + name + "'");
  };
  auto load_scalar_lm = [&](const std::string& name, int M, float default_val, float mult, float shift) -> std::vector<float> {
    const float def_v = default_val * mult + shift;
    if (!hdr.contains(name)) {
      if (!std::isfinite(def_v)) throw std::runtime_error("Non-finite float in steer_v2 scalar '" + name + "'");
      return std::vector<float>(static_cast<size_t>(L) * static_cast<size_t>(M), def_v);
    }
    std::vector<float> res(static_cast<size_t>(L) * static_cast<size_t>(M), def_v);
    StLoadedTensor t = read_safetensor_f32(hdr, mf, data_base, name);
    if (t.shape.size() == 1 && t.shape[0] == L) {
      for (int l = 0; l < L; ++l) {
        const float v = t.data[static_cast<size_t>(l)] * mult + shift;
        if (!std::isfinite(v)) throw std::runtime_error("Non-finite float in steer_v2 scalar '" + name + "'");
        for (int m = 0; m < M; ++m) res[static_cast<size_t>(l) * static_cast<size_t>(M) + static_cast<size_t>(m)] = v;
      }
    } else if (t.shape.size() == 2 && t.shape[0] == L && t.shape[1] == M) {
      for (size_t i = 0; i < t.data.size(); ++i) {
        const float v = t.data[i] * mult + shift;
        if (!std::isfinite(v)) throw std::runtime_error("Non-finite float in steer_v2 scalar '" + name + "'");
        res[i] = v;
      }
    } else {
      throw std::runtime_error("Invalid steer_v2 scalar shape for '" + name + "'");
    }
    return res;
  };

  StLoadedTensor tg = read_safetensor_f32(hdr, mf, data_base, k_g);
  const int M = norm_mat(tg.shape, k_g);
  StLoadedTensor ta = read_safetensor_f32(hdr, mf, data_base, k_a);
  const int Ma = norm_mat(ta.shape, k_a);
  if (Ma != M || ta.data.size() != tg.data.size()) {
    throw std::runtime_error("Invalid steer_v2 shape mismatch between '" + k_g + "' and '" + k_a + "'");
  }

  for (int l = 0; l < L; ++l) {
    for (int m = 0; m < M; ++m) {
      float* gptr = tg.data.data() + (static_cast<size_t>(l) * static_cast<size_t>(M) + static_cast<size_t>(m)) * static_cast<size_t>(D);
      double ss = 0.0;
      for (int d = 0; d < D; ++d) ss += static_cast<double>(gptr[d]) * static_cast<double>(gptr[d]);
      const double norm = std::sqrt(ss);
      if (norm > 0.0) {
        for (int d = 0; d < D; ++d) gptr[d] = static_cast<float>(static_cast<double>(gptr[d]) / norm);
      }
    }
  }

  out_present = true;
  out_M = M;
  out_gate = std::move(tg.data);
  out_add = std::move(ta.data);
  out_tau = load_scalar_lm(k_t, M, 0.0f, 1.0f, tau_shift);
  out_cap = load_scalar_lm(k_c, M, 1.0f, 1.0f, 0.0f);
  out_alpha = load_scalar_lm(k_al, M, 1.0f, alpha_mult, 0.0f);
  for (float c : out_cap) {
    if (c < 0.0f) throw std::runtime_error("Invalid negative steer_v2 cap in '" + k_c + "'");
  }
  return true;
}

bool looks_like_safetensors(const yskn_q4::MmapFile& mf) {
  if (mf.size < 10) return false;
  uint64_t hdr_len = 0;
  std::memcpy(&hdr_len, mf.base, sizeof(uint64_t));
  if (hdr_len == 0 || hdr_len > 64ull * 1024ull * 1024ull || 8ull + hdr_len > mf.size) return false;
  for (size_t i = 8; i < 8 + static_cast<size_t>(hdr_len); ++i) {
    const unsigned char c = mf.base[i];
    if (c == ' ' || c == '\t' || c == '\n' || c == '\r') continue;
    return c == '{';
  }
  return false;
}

}  // namespace

Q4VkSteerSpec parse_q4_vk_steer_spec(const std::string& raw) {
  if (raw.empty()) {
    throw std::runtime_error("Invalid --steer specification: empty string");
  }
  Q4VkSteerSpec spec;
  spec.raw = raw;

  const size_t colon = raw.rfind(':');
  bool has_opts = false;
  if (colon != std::string::npos) {
    const bool win_drive =
        (colon == 1 && std::isalpha(static_cast<unsigned char>(raw[0])) != 0 &&
         (raw.size() == 2 || raw[2] == '/' || raw[2] == '\\'));
    if (!win_drive) {
      has_opts = true;
      spec.path = raw.substr(0, colon);
      const std::string opts = raw.substr(colon + 1);
      if (spec.path.empty()) {
        throw std::runtime_error("Invalid --steer specification (missing file path): " + raw);
      }
      if (opts.empty()) {
        throw std::runtime_error("Invalid --steer specification (trailing ':' without options): " + raw);
      }
      size_t start = 0;
      while (start <= opts.size()) {
        const size_t comma = opts.find(',', start);
        const std::string item =
            (comma == std::string::npos) ? opts.substr(start) : opts.substr(start, comma - start);
        if (item.empty()) {
          throw std::runtime_error("Invalid --steer option (empty clause) in: " + raw);
        }
        const size_t eq = item.find('=');
        if (eq == std::string::npos || eq == 0 || eq + 1 >= item.size()) {
          throw std::runtime_error("Invalid --steer option '" + item + "' (expected key=value)");
        }
        const std::string k = ascii_lower(item.substr(0, eq));
        const std::string v = item.substr(eq + 1);
        if (k == "scale") {
          spec.scale = parse_finite_float(v, "scale");
        } else if (k == "attn") {
          spec.has_attn = true;
          spec.attn = parse_finite_float(v, "attn");
        } else if (k == "ffn") {
          spec.has_ffn = true;
          spec.ffn = parse_finite_float(v, "ffn");
        } else if (k == "norm") {
          spec.has_norm = true;
          spec.preserve_norm = parse_bool_flag(v, "norm");
        } else if (k == "alpha") {
          spec.has_alpha = true;
          spec.alpha = parse_finite_float(v, "alpha");
        } else if (k == "tau_shift") {
          spec.has_tau_shift = true;
          spec.tau_shift = parse_finite_float(v, "tau_shift");
        } else {
          throw std::runtime_error(
              "Invalid --steer option key '" + k + "' (expected scale, attn, ffn, norm, alpha, or tau_shift)");
        }
        if (comma == std::string::npos) break;
        start = comma + 1;
      }
    }
  }
  if (!has_opts) {
    spec.path = raw;
  }
  if (spec.path.empty()) {
    throw std::runtime_error("Invalid --steer specification: missing file path");
  }
  return spec;
}

struct Q4VkSteerEngine::Impl {
  yskn_vk::rt::Context& ctx;
  yskn_vk::rt::PipelineSet& ps;
  yskn_vk::rt::Transfer& xfer;

  struct LayerOp {
    const yskn_vk::rt::Buffer* buf_in = nullptr;
    const yskn_vk::rt::Buffer* buf_out = nullptr;
    const yskn_vk::rt::Buffer* buf_scale = nullptr;
    uint32_t in_off = 0;     // float offset
    uint32_t out_off = 0;    // float offset
    uint32_t scale_off = 0;  // float offset
    int32_t K = 0;
    int32_t preserve_norm = 0;
    const yskn_vk::rt::Buffer* buf_gate = nullptr;
    const yskn_vk::rt::Buffer* buf_add = nullptr;
    const yskn_vk::rt::Buffer* buf_tau = nullptr;
    const yskn_vk::rt::Buffer* buf_cap = nullptr;
    const yskn_vk::rt::Buffer* buf_alpha = nullptr;
    uint32_t gate_off = 0;    // float offset
    uint32_t add_off = 0;     // float offset
    uint32_t scalar_off = 0;  // float offset (tau, cap, alpha)
    int32_t M = 0;
  };

  struct LoadedEntry {
    Q4VkSteerSpec spec;
    uint64_t entry_hash = 0;
    std::vector<std::unique_ptr<yskn_vk::rt::Buffer>> gpu_bufs;
    std::vector<LayerOp> attn_slices;  // [L]
    std::vector<LayerOp> ffn_slices;   // [L]
  };

  int hidden_size = 0;
  int num_layers = 0;
  bool any_active = false;
  size_t total_vram_bytes = 0;
  uint64_t steer_hash = 0;

  std::vector<std::unique_ptr<LoadedEntry>> entries;
  std::vector<std::vector<LayerOp>> attn_ops;  // [L]
  std::vector<std::vector<LayerOp>> ffn_ops;   // [L]
  std::unique_ptr<yskn_vk::rt::Buffer> stats_buf;

  Impl(yskn_vk::rt::Context& c, yskn_vk::rt::PipelineSet& p, yskn_vk::rt::Transfer& x)
      : ctx(c), ps(p), xfer(x) {}

  void rebuild_tables() {
    attn_ops.assign(static_cast<size_t>(num_layers), {});
    ffn_ops.assign(static_cast<size_t>(num_layers), {});
    bool any = false;
    bool any_cast = false;
    for (int l = 0; l < num_layers; ++l) {
      for (const auto& e : entries) {
        const auto& a = e->attn_slices[static_cast<size_t>(l)];
        if (a.K > 0 || a.M > 0) {
          attn_ops[static_cast<size_t>(l)].push_back(a);
          any = true;
          if (a.M > 0) any_cast = true;
        }
        const auto& f = e->ffn_slices[static_cast<size_t>(l)];
        if (f.K > 0 || f.M > 0) {
          ffn_ops[static_cast<size_t>(l)].push_back(f);
          any = true;
          if (f.M > 0) any_cast = true;
        }
      }
    }
    if (any_cast && !stats_buf) {
      stats_buf = std::make_unique<yskn_vk::rt::Buffer>(
          ctx, 16u, yskn_vk::rt::kStorageUsage, yskn_vk::rt::MemKind::HostCoherent, "steer_cast_stats");
      std::memset(stats_buf->map(), 0, 16u);
      stats_buf->flush(0u, 16u);
    }
    any_active = any;
    size_t tot = stats_buf ? static_cast<size_t>(stats_buf->alloc_bytes()) : 0u;
    for (const auto& e : entries) {
      for (const auto& b : e->gpu_bufs) tot += static_cast<size_t>(b->alloc_bytes());
    }
    total_vram_bytes = tot;
    if (entries.empty()) {
      steer_hash = 0;
    } else {
      uint64_t h = yskn_q4::kQ4Fnv1aOffset;
      h = yskn_q4::q4_fnv1a_u64(h, static_cast<uint64_t>(entries.size()));
      for (const auto& e : entries) {
        h = yskn_q4::q4_fnv1a_u64(h, e->entry_hash);
      }
      steer_hash = yskn_q4::q4_finalize_nonzero_hash(h);
    }
  }

  void apply_ops(yskn_vk::rt::CommandBatch& cb, const std::vector<std::vector<LayerOp>>& table,
                 int layer, const VkBufSlice& y_inout, int T) const {
    if (layer < 0 || layer >= num_layers || T <= 0 || !y_inout.valid()) return;
    const auto& ops = table[static_cast<size_t>(layer)];
    if (ops.empty()) return;
    for (size_t i = 0; i < ops.size(); ++i) {
      if (i > 0) cb.barrier_compute_to_compute();
      const auto& op = ops[i];
      if (op.M > 0) {
        const auto& cast_pipe = ps.embedded(kSteerCastShader, 10, sizeof(SteerCastPush));
        const SteerCastPush pc{
            static_cast<uint32_t>(T),
            static_cast<uint32_t>(hidden_size),
            static_cast<uint32_t>(op.K),
            static_cast<uint32_t>(op.M),
            static_cast<uint32_t>(op.preserve_norm),
            op.in_off,
            op.out_off,
            op.scale_off,
            op.gate_off,
            op.add_off,
            op.scalar_off,
        };
        const auto in_view = op.buf_in ? op.buf_in->full_view() : op.buf_gate->full_view();
        const auto out_view = op.buf_out ? op.buf_out->full_view() : op.buf_add->full_view();
        const auto sc_view = op.buf_scale ? op.buf_scale->full_view() : op.buf_alpha->full_view();
        cb.dispatch(cast_pipe,
                    {y_inout.view(), in_view, out_view, sc_view,
                     op.buf_gate->full_view(), op.buf_add->full_view(),
                     op.buf_tau->full_view(), op.buf_cap->full_view(),
                     op.buf_alpha->full_view(), stats_buf->full_view()},
                    &pc, sizeof(pc), static_cast<uint32_t>(T), 1u, 1u);
      } else {
        const auto& pipe = ps.embedded(kSteerShader, 4, sizeof(SteerPush));
        const SteerPush pc{
            static_cast<uint32_t>(T),
            static_cast<uint32_t>(hidden_size),
            static_cast<uint32_t>(op.K),
            static_cast<uint32_t>(op.preserve_norm),
            op.in_off,
            op.out_off,
            op.scale_off,
        };
        cb.dispatch(pipe,
                    {y_inout.view(), op.buf_in->full_view(), op.buf_out->full_view(), op.buf_scale->full_view()},
                    &pc, sizeof(pc), static_cast<uint32_t>(T), 1u, 1u);
      }
    }
  }
};

Q4VkSteerEngine::Q4VkSteerEngine(yskn_vk::rt::Context& ctx, yskn_vk::rt::PipelineSet& ps,
                                 yskn_vk::rt::Transfer& xfer)
    : impl_(std::make_unique<Impl>(ctx, ps, xfer)) {}

Q4VkSteerEngine::~Q4VkSteerEngine() {
  try {
    if (impl_) impl_->ctx.wait_idle();
  } catch (...) {
  }
}

void Q4VkSteerEngine::clear() noexcept {
  try {
    impl_->ctx.wait_idle();
  } catch (...) {
  }
  impl_->entries.clear();
  impl_->attn_ops.clear();
  impl_->ffn_ops.clear();
  impl_->stats_buf.reset();
  impl_->any_active = false;
  impl_->total_vram_bytes = 0;
  impl_->steer_hash = 0;
  impl_->hidden_size = 0;
  impl_->num_layers = 0;
}

void Q4VkSteerEngine::add_spec(const std::string& raw_spec, int hidden_size, int num_layers) {
  if (hidden_size <= 0 || hidden_size > 2048 || num_layers <= 0) {
    throw std::runtime_error("Invalid model geometry for steering (expected 0 < hidden_size <= 2048, num_layers > 0)");
  }
  if (!impl_->entries.empty() && (impl_->hidden_size != hidden_size || impl_->num_layers != num_layers)) {
    throw std::runtime_error("Inconsistent hidden_size/num_layers across steering specs");
  }

  const Q4VkSteerSpec spec = parse_q4_vk_steer_spec(raw_spec);
  yskn_q4::MmapFile mf;
  mf.open(spec.path);

  const int L = num_layers;
  const int D = hidden_size;

  bool attn_present = false, attn_sym = true, attn_norm = false;
  int attn_K = 0;
  std::vector<float> attn_in, attn_out, attn_scales;

  bool ffn_present = false, ffn_sym = true, ffn_norm = false;
  int ffn_K = 0;
  std::vector<float> ffn_in, ffn_out, ffn_scales;

  bool attn_cast_present = false;
  int attn_M = 0;
  std::vector<float> attn_gate, attn_add, attn_tau, attn_cap, attn_alpha;

  bool ffn_cast_present = false;
  int ffn_M = 0;
  std::vector<float> ffn_gate, ffn_add, ffn_tau, ffn_cap, ffn_alpha;

  bool shared_raw_f32 = false;
  std::vector<float> raw_vecs;

  const bool is_st = ends_with_ci(spec.path, ".safetensors") ||
                     (!ends_with_ci(spec.path, ".f32") && looks_like_safetensors(mf));

  if (is_st) {
    if (mf.size < 8) {
      throw std::runtime_error("Truncated steer_v1 safetensors file: " + spec.path);
    }
    uint64_t hdr_len = 0;
    std::memcpy(&hdr_len, mf.base, sizeof(uint64_t));
    if (hdr_len == 0 || hdr_len > 64ull * 1024ull * 1024ull || 8ull + hdr_len > mf.size) {
      throw std::runtime_error("Invalid steer_v1 safetensors header length in: " + spec.path);
    }
    nlohmann::json hdr;
    try {
      hdr = nlohmann::json::parse(mf.base + 8, mf.base + 8 + hdr_len);
    } catch (const std::exception& ex) {
      throw std::runtime_error(std::string("Invalid steer_v1 safetensors JSON header: ") + ex.what());
    }
    if (!hdr.is_object() || !hdr.contains("__metadata__") || !hdr.at("__metadata__").is_object()) {
      throw std::runtime_error("Missing __metadata__ in steer_v1 safetensors: " + spec.path);
    }
    const auto& meta = hdr.at("__metadata__");
    if (!meta.contains("format") || !meta.at("format").is_string()) {
      throw std::runtime_error("Unsupported steer metadata format in: " + spec.path);
    }
    const std::string fmt_str = meta.at("format").get<std::string>();
    if (fmt_str != "steer_v1" && fmt_str != "steer_v2") {
      throw std::runtime_error(
          "Unsupported steer metadata format '" + fmt_str + "' (expected 'steer_v1' or 'steer_v2') in: " + spec.path);
    }
    const int file_H = parse_meta_int(meta, "hidden_size");
    const int file_L = parse_meta_int(meta, "num_layers");
    if (file_H != D || file_L != L) {
      throw std::runtime_error("Invalid steer dimensions (file L=" + std::to_string(file_L) +
                               ", D=" + std::to_string(file_H) + "; model L=" + std::to_string(L) +
                               ", D=" + std::to_string(D) + ")");
    }
    if (meta.contains("site")) {
      if (!meta.at("site").is_string() || meta.at("site").get<std::string>() != "subblock") {
        throw std::runtime_error("Unsupported steer site (expected 'subblock') in: " + spec.path);
      }
    }
    const bool meta_norm = parse_meta_bool(meta, "preserve_norm", false);
    const bool eff_norm = spec.has_norm ? spec.preserve_norm : meta_norm;
    const float attn_mult = spec.scale * (spec.has_attn ? spec.attn : 1.0f);
    const float ffn_mult = spec.scale * (spec.has_ffn ? spec.ffn : 1.0f);
    const float alpha_extra = spec.has_alpha ? spec.alpha : 1.0f;
    const float tau_shift = spec.has_tau_shift ? spec.tau_shift : 0.0f;
    const size_t data_base = 8 + static_cast<size_t>(hdr_len);

    load_steer_v1_subblock(hdr, mf, data_base, "attn", L, D, attn_mult,
                           attn_present, attn_K, attn_sym, attn_in, attn_out, attn_scales);
    load_steer_v1_subblock(hdr, mf, data_base, "ffn", L, D, ffn_mult,
                           ffn_present, ffn_K, ffn_sym, ffn_in, ffn_out, ffn_scales);
    if (fmt_str == "steer_v2") {
      load_steer_v2_cast_subblock(hdr, mf, data_base, "attn", L, D, attn_mult * alpha_extra, tau_shift,
                                  attn_cast_present, attn_M, attn_gate, attn_add, attn_tau, attn_cap, attn_alpha);
      load_steer_v2_cast_subblock(hdr, mf, data_base, "ffn", L, D, ffn_mult * alpha_extra, tau_shift,
                                  ffn_cast_present, ffn_M, ffn_gate, ffn_add, ffn_tau, ffn_cap, ffn_alpha);
    }
    attn_norm = eff_norm;
    ffn_norm = eff_norm;
    if (!attn_present && !ffn_present && !attn_cast_present && !ffn_cast_present) {
      throw std::runtime_error("Invalid steer file (no erasure or CAST tensors present): " + spec.path);
    }
  } else {
    const size_t want_bytes = static_cast<size_t>(L) * static_cast<size_t>(D) * sizeof(float);
    if (mf.size != want_bytes) {
      throw std::runtime_error("Invalid raw .f32 steering file size (expected " + std::to_string(want_bytes) +
                               " bytes for [" + std::to_string(L) + ", " + std::to_string(D) + "], got " +
                               std::to_string(mf.size) + "): " + spec.path);
    }
    raw_vecs.resize(static_cast<size_t>(L) * static_cast<size_t>(D));
    std::memcpy(raw_vecs.data(), mf.base, want_bytes);
    for (float v : raw_vecs) {
      if (!std::isfinite(v)) {
        throw std::runtime_error("Invalid non-finite float in raw .f32 steering file: " + spec.path);
      }
    }
    shared_raw_f32 = true;
    const bool eff_norm = spec.has_norm ? spec.preserve_norm : false;
    const float attn_mult = spec.scale * (spec.has_attn ? spec.attn : 0.0f);
    const float ffn_mult = spec.scale * (spec.has_ffn ? spec.ffn : 1.0f);

    attn_present = true;
    attn_K = 1;
    attn_sym = true;
    attn_norm = eff_norm;
    attn_scales.assign(static_cast<size_t>(L), attn_mult);

    ffn_present = true;
    ffn_K = 1;
    ffn_sym = true;
    ffn_norm = eff_norm;
    ffn_scales.assign(static_cast<size_t>(L), ffn_mult);
  }

  auto entry = std::make_unique<Impl::LoadedEntry>();
  entry->spec = spec;
  entry->attn_slices.resize(static_cast<size_t>(L));
  entry->ffn_slices.resize(static_cast<size_t>(L));

  auto gpu_upload = [&](const float* host_ptr, size_t n_floats, const char* tag) -> const yskn_vk::rt::Buffer* {
    if (n_floats == 0) return nullptr;
    const VkDeviceSize bytes = static_cast<VkDeviceSize>(n_floats * sizeof(float));
    auto buf = std::make_unique<yskn_vk::rt::Buffer>(
        impl_->ctx, bytes, yskn_vk::rt::kStorageUsage, yskn_vk::rt::MemKind::Device, tag);
    impl_->xfer.upload(buf->full_slice(), host_ptr, bytes);
    const yskn_vk::rt::Buffer* raw = buf.get();
    entry->gpu_bufs.push_back(std::move(buf));
    return raw;
  };

  auto active_layers_for = [&](bool present, int K, bool sym,
                               const std::vector<float>& vec_in,
                               const std::vector<float>& vec_out,
                               const std::vector<float>& scales) -> std::vector<uint8_t> {
    std::vector<uint8_t> act(static_cast<size_t>(L), 0u);
    if (!present || K <= 0) return act;
    for (int l = 0; l < L; ++l) {
      for (int k = 0; k < K; ++k) {
        const float sc = scales[static_cast<size_t>(l) * static_cast<size_t>(K) + static_cast<size_t>(k)];
        if (sc == 0.0f) continue;
        const size_t off = (static_cast<size_t>(l) * static_cast<size_t>(K) + static_cast<size_t>(k)) *
                           static_cast<size_t>(D);
        if (vec_is_nonzero(vec_in.data() + off, D) &&
            (sym || vec_is_nonzero(vec_out.data() + off, D))) {
          act[static_cast<size_t>(l)] = 1u;
          break;
        }
      }
    }
    return act;
  };

  auto upload_subblock = [&](const std::vector<uint8_t>& act, int K, bool sym, bool norm,
                             const std::vector<float>& vec_in, const std::vector<float>& vec_out,
                             const std::vector<float>& scales,
                             std::vector<Impl::LayerOp>& dst_slices,
                             const yskn_vk::rt::Buffer* preloaded_in_buf) {
    int n_active = 0;
    for (uint8_t a : act) n_active += (a ? 1 : 0);
    if (n_active == 0) return;

    const size_t vec_stride = static_cast<size_t>(K) * static_cast<size_t>(D);
    if (preloaded_in_buf != nullptr) {
      std::vector<float> packed_sc;
      packed_sc.reserve(static_cast<size_t>(n_active) * static_cast<size_t>(K));
      for (int l = 0; l < L; ++l) {
        if (!act[static_cast<size_t>(l)]) continue;
        for (int k = 0; k < K; ++k) {
          packed_sc.push_back(scales[static_cast<size_t>(l) * static_cast<size_t>(K) + static_cast<size_t>(k)]);
        }
      }
      const auto* b_sc = gpu_upload(packed_sc.data(), packed_sc.size(), "steer_scale");
      size_t cursor = 0;
      for (int l = 0; l < L; ++l) {
        if (!act[static_cast<size_t>(l)]) continue;
        auto& sl = dst_slices[static_cast<size_t>(l)];
        sl.buf_in = preloaded_in_buf;
        sl.buf_out = preloaded_in_buf;
        sl.buf_scale = b_sc;
        sl.in_off = static_cast<uint32_t>(static_cast<size_t>(l) * vec_stride);
        sl.out_off = sl.in_off;
        sl.scale_off = static_cast<uint32_t>(cursor * static_cast<size_t>(K));
        sl.K = K;
        sl.preserve_norm = norm ? 1 : 0;
        ++cursor;
      }
      return;
    }

    std::vector<float> packed_in, packed_out, packed_sc;
    packed_in.reserve(static_cast<size_t>(n_active) * vec_stride);
    if (!sym) packed_out.reserve(static_cast<size_t>(n_active) * vec_stride);
    packed_sc.reserve(static_cast<size_t>(n_active) * static_cast<size_t>(K));
    for (int l = 0; l < L; ++l) {
      if (!act[static_cast<size_t>(l)]) continue;
      const size_t v_off = static_cast<size_t>(l) * vec_stride;
      packed_in.insert(packed_in.end(), vec_in.begin() + static_cast<ptrdiff_t>(v_off),
                       vec_in.begin() + static_cast<ptrdiff_t>(v_off + vec_stride));
      if (!sym) {
        packed_out.insert(packed_out.end(), vec_out.begin() + static_cast<ptrdiff_t>(v_off),
                          vec_out.begin() + static_cast<ptrdiff_t>(v_off + vec_stride));
      }
      const size_t s_off = static_cast<size_t>(l) * static_cast<size_t>(K);
      packed_sc.insert(packed_sc.end(), scales.begin() + static_cast<ptrdiff_t>(s_off),
                       scales.begin() + static_cast<ptrdiff_t>(s_off + static_cast<size_t>(K)));
    }

    const auto* b_in = gpu_upload(packed_in.data(), packed_in.size(), "steer_in");
    const auto* b_out = sym ? b_in : gpu_upload(packed_out.data(), packed_out.size(), "steer_out");
    const auto* b_sc = gpu_upload(packed_sc.data(), packed_sc.size(), "steer_scale");

    size_t cursor = 0;
    for (int l = 0; l < L; ++l) {
      if (!act[static_cast<size_t>(l)]) continue;
      auto& sl = dst_slices[static_cast<size_t>(l)];
      sl.buf_in = b_in;
      sl.buf_out = b_out;
      sl.buf_scale = b_sc;
      sl.in_off = static_cast<uint32_t>(cursor * vec_stride);
      sl.out_off = sl.in_off;
      sl.scale_off = static_cast<uint32_t>(cursor * static_cast<size_t>(K));
      sl.K = K;
      sl.preserve_norm = norm ? 1 : 0;
      ++cursor;
    }
  };

  if (shared_raw_f32) {
    const auto act_attn = active_layers_for(attn_present, 1, true, raw_vecs, raw_vecs, attn_scales);
    const auto act_ffn = active_layers_for(ffn_present, 1, true, raw_vecs, raw_vecs, ffn_scales);
    bool any_shared = false;
    for (int l = 0; l < L; ++l) {
      if (act_attn[static_cast<size_t>(l)] || act_ffn[static_cast<size_t>(l)]) {
        any_shared = true;
        break;
      }
    }
    if (any_shared) {
      const auto* b_raw = gpu_upload(raw_vecs.data(), raw_vecs.size(), "steer_raw_f32");
      upload_subblock(act_attn, 1, true, attn_norm, raw_vecs, raw_vecs, attn_scales, entry->attn_slices, b_raw);
      upload_subblock(act_ffn, 1, true, ffn_norm, raw_vecs, raw_vecs, ffn_scales, entry->ffn_slices, b_raw);
    }
  } else {
    const auto act_attn = active_layers_for(attn_present, attn_K, attn_sym, attn_in, attn_out, attn_scales);
    const auto act_ffn = active_layers_for(ffn_present, ffn_K, ffn_sym, ffn_in, ffn_out, ffn_scales);
    upload_subblock(act_attn, attn_K, attn_sym, attn_norm, attn_in, attn_out, attn_scales, entry->attn_slices, nullptr);
    upload_subblock(act_ffn, ffn_K, ffn_sym, ffn_norm, ffn_in, ffn_out, ffn_scales, entry->ffn_slices, nullptr);

    auto upload_cast_subblock = [&](bool present, int M, bool norm,
                                    const std::vector<float>& gate, const std::vector<float>& add,
                                    const std::vector<float>& tau, const std::vector<float>& cap,
                                    const std::vector<float>& alpha,
                                    std::vector<Impl::LayerOp>& dst_slices) {
      if (!present || M <= 0) return;
      std::vector<uint8_t> act(static_cast<size_t>(L), 0u);
      int n_active = 0;
      for (int l = 0; l < L; ++l) {
        for (int m = 0; m < M; ++m) {
          const size_t idx = static_cast<size_t>(l) * static_cast<size_t>(M) + static_cast<size_t>(m);
          if (alpha[idx] != 0.0f && cap[idx] > 0.0f &&
              vec_is_nonzero(add.data() + idx * static_cast<size_t>(D), D) &&
              (vec_is_nonzero(gate.data() + idx * static_cast<size_t>(D), D) || tau[idx] < 0.0f)) {
            act[static_cast<size_t>(l)] = 1u;
            ++n_active;
            break;
          }
        }
      }
      if (n_active == 0) return;
      const size_t vec_stride = static_cast<size_t>(M) * static_cast<size_t>(D);
      std::vector<float> pg, pa, pt, pc, pal;
      pg.reserve(static_cast<size_t>(n_active) * vec_stride);
      pa.reserve(static_cast<size_t>(n_active) * vec_stride);
      pt.reserve(static_cast<size_t>(n_active) * static_cast<size_t>(M));
      pc.reserve(static_cast<size_t>(n_active) * static_cast<size_t>(M));
      pal.reserve(static_cast<size_t>(n_active) * static_cast<size_t>(M));
      for (int l = 0; l < L; ++l) {
        if (!act[static_cast<size_t>(l)]) continue;
        const size_t voff = static_cast<size_t>(l) * vec_stride;
        const size_t soff = static_cast<size_t>(l) * static_cast<size_t>(M);
        pg.insert(pg.end(), gate.begin() + static_cast<ptrdiff_t>(voff),
                  gate.begin() + static_cast<ptrdiff_t>(voff + vec_stride));
        pa.insert(pa.end(), add.begin() + static_cast<ptrdiff_t>(voff),
                  add.begin() + static_cast<ptrdiff_t>(voff + vec_stride));
        pt.insert(pt.end(), tau.begin() + static_cast<ptrdiff_t>(soff),
                  tau.begin() + static_cast<ptrdiff_t>(soff + static_cast<size_t>(M)));
        pc.insert(pc.end(), cap.begin() + static_cast<ptrdiff_t>(soff),
                  cap.begin() + static_cast<ptrdiff_t>(soff + static_cast<size_t>(M)));
        pal.insert(pal.end(), alpha.begin() + static_cast<ptrdiff_t>(soff),
                   alpha.begin() + static_cast<ptrdiff_t>(soff + static_cast<size_t>(M)));
      }
      const auto* b_g = gpu_upload(pg.data(), pg.size(), "steer_cast_gate");
      const auto* b_a = gpu_upload(pa.data(), pa.size(), "steer_cast_add");
      const auto* b_t = gpu_upload(pt.data(), pt.size(), "steer_cast_tau");
      const auto* b_c = gpu_upload(pc.data(), pc.size(), "steer_cast_cap");
      const auto* b_al = gpu_upload(pal.data(), pal.size(), "steer_cast_alpha");
      size_t cursor = 0;
      for (int l = 0; l < L; ++l) {
        if (!act[static_cast<size_t>(l)]) continue;
        auto& sl = dst_slices[static_cast<size_t>(l)];
        sl.buf_gate = b_g;
        sl.buf_add = b_a;
        sl.buf_tau = b_t;
        sl.buf_cap = b_c;
        sl.buf_alpha = b_al;
        sl.gate_off = static_cast<uint32_t>(cursor * vec_stride);
        sl.add_off = sl.gate_off;
        sl.scalar_off = static_cast<uint32_t>(cursor * static_cast<size_t>(M));
        sl.M = M;
        sl.preserve_norm = norm ? 1 : 0;
        ++cursor;
      }
    };
    upload_cast_subblock(attn_cast_present, attn_M, attn_norm, attn_gate, attn_add, attn_tau, attn_cap, attn_alpha,
                         entry->attn_slices);
    upload_cast_subblock(ffn_cast_present, ffn_M, ffn_norm, ffn_gate, ffn_add, ffn_tau, ffn_cap, ffn_alpha,
                         entry->ffn_slices);
  }

  impl_->hidden_size = D;
  impl_->num_layers = L;
  {
    uint64_t eh = yskn_q4::kQ4Fnv1aOffset;
    eh = yskn_q4::q4_fnv1a_str(eh, spec.path);
    eh = yskn_q4::q4_fnv1a_f32(eh, spec.scale);
    eh = yskn_q4::q4_fnv1a_u32(eh, spec.has_attn ? 1u : 0u);
    eh = yskn_q4::q4_fnv1a_f32(eh, spec.has_attn ? spec.attn : 0.0f);
    eh = yskn_q4::q4_fnv1a_u32(eh, spec.has_ffn ? 1u : 0u);
    eh = yskn_q4::q4_fnv1a_f32(eh, spec.has_ffn ? spec.ffn : 0.0f);
    eh = yskn_q4::q4_fnv1a_u32(eh, spec.has_norm ? (spec.preserve_norm ? 2u : 1u) : 0u);
    eh = yskn_q4::q4_fnv1a_u32(eh, spec.has_alpha ? 1u : 0u);
    eh = yskn_q4::q4_fnv1a_f32(eh, spec.has_alpha ? spec.alpha : 0.0f);
    eh = yskn_q4::q4_fnv1a_u32(eh, spec.has_tau_shift ? 1u : 0u);
    eh = yskn_q4::q4_fnv1a_f32(eh, spec.has_tau_shift ? spec.tau_shift : 0.0f);
    eh = yskn_q4::q4_fnv1a_u64(eh, static_cast<uint64_t>(mf.size));
    eh = yskn_q4::q4_fnv1a_u32(eh, yskn_q4::q4_crc32c(0, mf.base, mf.size));
    entry->entry_hash = yskn_q4::q4_finalize_nonzero_hash(eh);
  }
  impl_->entries.push_back(std::move(entry));
  impl_->rebuild_tables();
}

bool Q4VkSteerEngine::has_any() const noexcept { return impl_->any_active; }

bool Q4VkSteerEngine::has_attn(int layer) const noexcept {
  return layer >= 0 && layer < impl_->num_layers && !impl_->attn_ops[static_cast<size_t>(layer)].empty();
}

bool Q4VkSteerEngine::has_ffn(int layer) const noexcept {
  return layer >= 0 && layer < impl_->num_layers && !impl_->ffn_ops[static_cast<size_t>(layer)].empty();
}

int Q4VkSteerEngine::count() const noexcept { return static_cast<int>(impl_->entries.size()); }

size_t Q4VkSteerEngine::vram_bytes() const noexcept { return impl_->total_vram_bytes; }

uint64_t Q4VkSteerEngine::steer_hash() const noexcept { return impl_->steer_hash; }

void Q4VkSteerEngine::apply_attn(yskn_vk::rt::CommandBatch& cb, int layer, const VkBufSlice& y_inout, int T) const {
  impl_->apply_ops(cb, impl_->attn_ops, layer, y_inout, T);
}

void Q4VkSteerEngine::apply_ffn(yskn_vk::rt::CommandBatch& cb, int layer, const VkBufSlice& y_inout, int T) const {
  impl_->apply_ops(cb, impl_->ffn_ops, layer, y_inout, T);
}

void Q4VkSteerEngine::get_cast_stats(uint64_t* out_fired, uint64_t* out_total) const {
  uint32_t vals[4] = {0u, 0u, 0u, 0u};
  if (impl_->stats_buf) {
    impl_->ctx.wait_idle();
    impl_->stats_buf->invalidate(0u, sizeof(vals));
    std::memcpy(vals, impl_->stats_buf->map(), sizeof(vals));
  }
  if (out_fired) {
    *out_fired = static_cast<uint64_t>(vals[0]) | (static_cast<uint64_t>(vals[1]) << 32);
  }
  if (out_total) {
    *out_total = static_cast<uint64_t>(vals[2]) | (static_cast<uint64_t>(vals[3]) << 32);
  }
}

void Q4VkSteerEngine::reset_cast_stats() {
  if (impl_->stats_buf) {
    impl_->ctx.wait_idle();
    std::memset(impl_->stats_buf->map(), 0, 16u);
    impl_->stats_buf->flush(0u, 16u);
  }
}

}  // namespace yskn_q4_vk
