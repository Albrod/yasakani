// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
#include "steer_hook.cuh"
#include "mapped_file.hpp"
#include "../prim/bf16_math.cuh"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace yskn::core {
namespace {

inline void steer_cuda_chk(cudaError_t e, const char* msg) {
  if (e != cudaSuccess) {
    throw std::runtime_error(std::string("CUDA error in ") + msg + ": " + cudaGetErrorString(e));
  }
}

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
  if (v.is_number_integer()) return v.get<int>();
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
  if (v.is_string()) return parse_bool_flag(v.get<std::string>(), key);
  throw std::runtime_error(std::string("Invalid steer_v1 metadata value for key: ") + key);
}

inline float f16_bits_to_f32(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp  = (h >> 10) & 0x1Fu;
  const uint32_t mant = h & 0x03FFu;
  uint32_t out = 0u;
  if (exp == 0u) {
    if (mant == 0u) {
      out = sign;
    } else {
      uint32_t m = mant;
      int e = -14;
      while ((m & 0x0400u) == 0u) {
        m <<= 1;
        --e;
      }
      m &= 0x03FFu;
      out = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
    }
  } else if (exp == 31u) {
    out = sign | 0x7F800000u | (mant << 13);
  } else {
    out = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  return yskn::prim::bits_to_f32(out);
}

struct StLoadedTensor {
  std::vector<int64_t> shape;
  std::vector<float> data;
};

StLoadedTensor read_safetensor_f32(
    const nlohmann::json& hdr, const MappedFile& mf, size_t data_base, const std::string& name) {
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
    } else if (numel > (SIZE_MAX / static_cast<size_t>(d))) {
      throw std::runtime_error("Invalid steer_v1 tensor size overflow for: " + name);
    } else {
      numel *= static_cast<size_t>(d);
    }
  }
  const uint64_t off0 = t.at("data_offsets").at(0).get<uint64_t>();
  const uint64_t off1 = t.at("data_offsets").at(1).get<uint64_t>();
  const uint64_t base_u64 = static_cast<uint64_t>(data_base);
  const uint64_t size_u64 = static_cast<uint64_t>(mf.size());
  if (base_u64 > size_u64 || off1 < off0 || off1 > (size_u64 - base_u64)) {
    throw std::runtime_error("Truncated steer_v1 tensor data for: " + name);
  }
  if (off1 - off0 != static_cast<uint64_t>(numel) * elem_bytes) {
    throw std::runtime_error("Invalid steer_v1 byte size for tensor: " + name);
  }

  out.data.resize(numel);
  const uint8_t* src = mf.data() + data_base + off0;
  if (dtype == "F32") {
    if (numel > 0) std::memcpy(out.data.data(), src, numel * sizeof(float));
  } else if (dtype == "F16") {
    for (size_t i = 0; i < numel; ++i) {
      uint16_t bits = 0;
      std::memcpy(&bits, src + i * 2, sizeof(uint16_t));
      out.data[i] = f16_bits_to_f32(bits);
    }
  } else {
    for (size_t i = 0; i < numel; ++i) {
      uint16_t bits = 0;
      std::memcpy(&bits, src + i * 2, sizeof(uint16_t));
      out.data[i] = yskn::prim::bf16_to_f32(bits);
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

inline uint64_t fnv1a64_bytes(uint64_t h, const void* data, size_t n) noexcept {
  const auto* p = static_cast<const uint8_t*>(data);
  for (size_t i = 0; i < n; ++i) {
    h ^= static_cast<uint64_t>(p[i]);
    h *= 1099511628211ULL;
  }
  return h;
}

inline uint64_t fnv1a64_u64(uint64_t h, uint64_t v) noexcept {
  return fnv1a64_bytes(h, &v, sizeof(v));
}

inline uint64_t fnv1a64_i32(uint64_t h, int32_t v) noexcept {
  return fnv1a64_bytes(h, &v, sizeof(v));
}

inline uint64_t fnv1a64_f32(uint64_t h, float f) noexcept {
  const float nf = (f == 0.0f) ? 0.0f : f;
  uint32_t bits = 0;
  std::memcpy(&bits, &nf, sizeof(bits));
  return fnv1a64_bytes(h, &bits, sizeof(bits));
}

inline uint64_t fnv1a64_floats(uint64_t h, const std::vector<float>& vec) noexcept {
  h = fnv1a64_u64(h, static_cast<uint64_t>(vec.size()));
  for (float f : vec) h = fnv1a64_f32(h, f);
  return h;
}

bool load_steer_v1_subblock(
    const nlohmann::json& hdr, const MappedFile& mf, size_t data_base,
    const std::string& prefix, int L, int D, float block_mult, bool preserve_norm,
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
    if (shape.size() == 3 && shape[0] == L && shape[2] == D) return static_cast<int>(shape[1]);
    if (shape.size() == 2 && shape[0] == L && shape[1] == D) return 1;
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
  if (!std::isfinite(block_mult)) {
    throw std::runtime_error("Non-finite float in steer_v1 scale multiplier for '" + prefix + "'");
  }
  if (has_sc) {
    StLoadedTensor tsc = read_safetensor_f32(hdr, mf, data_base, k_sc);
    if (tsc.shape.size() == 1 && tsc.shape[0] == L) {
      for (int l = 0; l < L; ++l) {
        const float sv = tsc.data[static_cast<size_t>(l)] * block_mult;
        if (!std::isfinite(sv)) throw std::runtime_error("Non-finite float in steer_v1 scale '" + k_sc + "'");
        for (int k = 0; k < K; ++k) out_scales[static_cast<size_t>(l) * K + k] = sv;
      }
    } else if (tsc.shape.size() == 2 && tsc.shape[0] == L && tsc.shape[1] == K) {
      for (size_t i = 0; i < tsc.data.size(); ++i) {
        out_scales[i] = tsc.data[i] * block_mult;
        if (!std::isfinite(out_scales[i])) throw std::runtime_error("Non-finite float in steer_v1 scale '" + k_sc + "'");
      }
    } else {
      throw std::runtime_error("Invalid steer_v1 tensor shape for '" + k_sc + "' (expected [L] or [L, K])");
    }
  }
  (void)preserve_norm;
  return true;
}

bool load_steer_v2_cast_subblock(
    const nlohmann::json& hdr, const MappedFile& mf, size_t data_base,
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
        for (int m = 0; m < M; ++m) res[static_cast<size_t>(l) * M + m] = v;
      }
    } else if (t.shape.size() == 2 && t.shape[0] == L && t.shape[1] == M) {
      for (size_t i = 0; i < t.data.size(); ++i) {
        res[i] = t.data[i] * mult + shift;
        if (!std::isfinite(res[i])) throw std::runtime_error("Non-finite float in steer_v2 scalar '" + name + "'");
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

  // Unit-normalize nonzero gate vectors in FP64 at load time so dot / ||y||_2 is exact cosine similarity.
  for (int l = 0; l < L; ++l) {
    for (int m = 0; m < M; ++m) {
      float* gptr = tg.data.data() + (static_cast<size_t>(l) * M + m) * static_cast<size_t>(D);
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

bool looks_like_safetensors(const MappedFile& mf) {
  if (mf.size() < 10 || !mf.data()) return false;
  uint64_t hdr_len = 0;
  std::memcpy(&hdr_len, mf.data(), sizeof(uint64_t));
  if (hdr_len == 0 || hdr_len > 64ull * 1024ull * 1024ull || 8ull + hdr_len > mf.size()) return false;
  for (size_t i = 8; i < 8 + static_cast<size_t>(hdr_len); ++i) {
    const unsigned char c = mf.data()[i];
    if (c == ' ' || c == '\t' || c == '\n' || c == '\r') continue;
    return c == '{';
  }
  return false;
}

// ---- Generalized Device Kernels (sm_70..sm_121 & AMD ROCm HIP Wave32, 0-ULP parity on float) ----

template <typename ActT>
__device__ __forceinline__ float steer_load_act(const ActT* ptr, int d) noexcept {
  if constexpr (std::is_same_v<ActT, float>) {
    return ptr[d];
  } else {
    return yskn::prim::bf16_to_f32(ptr[d]);
  }
}

template <typename ActT>
__device__ __forceinline__ void steer_store_act(ActT* ptr, int d, float v) noexcept {
  if constexpr (std::is_same_v<ActT, float>) {
    ptr[d] = v;
  } else {
    ptr[d] = yskn::prim::f32_to_bf16_rne(v);
  }
}

__device__ __forceinline__ float steer_sqrt_rn(float x) noexcept {
  return yskn::prim::fsqrt_rn(x);
}

__device__ __forceinline__ float steer_div_rn(float a, float b) noexcept {
  return yskn::prim::fdiv_rn(a, b);
}

__device__ __forceinline__ float steer_block_sum(float v, float* s_red, int warp, int lane) noexcept {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, off);
  }
  if (lane == 0) s_red[warp] = v;
  __syncthreads();
  if (warp == 0) {
    float tot = (lane < 8) ? s_red[lane] : 0.0f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      tot += __shfl_xor_sync(0xffffffffu, tot, off);
    }
    if (lane == 0) s_red[0] = tot;
  }
  __syncthreads();
  const float res = s_red[0];
  __syncthreads();
  return res;
}

template <typename ActT>
__global__ void k_steer_subblock_smem(
    ActT* __restrict__ y,
    int T,
    int D,
    const SteerLayerOp* __restrict__ ops,
    int n_ops) {
  extern __shared__ float smem[];
  float* s_y = smem;
  float* s_out = smem + D;
  __shared__ float s_red[8];

  const int t = static_cast<int>(blockIdx.x);
  if (t >= T) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  ActT* y_tok = y + static_cast<size_t>(t) * static_cast<size_t>(D);
  for (int d = tid; d < D; d += 256) {
    const float v = steer_load_act(y_tok, d);
    s_y[d] = v;
    s_out[d] = v;
  }
  __syncthreads();

  for (int oi = 0; oi < n_ops; ++oi) {
    const SteerLayerOp op = ops[oi];
    float norm_before = 0.0f;
    if (op.preserve_norm || op.M > 0) {
      float ss = 0.0f;
      for (int d = tid; d < D; d += 256) {
        const float v = s_y[d];
        ss = fmaf(v, v, ss);
      }
      norm_before = steer_sqrt_rn(steer_block_sum(ss, s_red, warp, lane));
    }

    bool any_edit = false;
    for (int k = 0; k < op.K; ++k) {
      const float sc = op.d_scale[k];
      if (sc == 0.0f) continue;
      const float* qk = op.d_in + static_cast<size_t>(k) * static_cast<size_t>(D);
      const float* pk = op.d_out + static_cast<size_t>(k) * static_cast<size_t>(D);
      float dot_part = 0.0f;
      for (int d = tid; d < D; d += 256) {
        dot_part = fmaf(qk[d], s_y[d], dot_part);
      }
      const float ck = steer_block_sum(dot_part, s_red, warp, lane);
      const float wk = sc * ck;
      if (wk != 0.0f) {
        any_edit = true;
        for (int d = tid; d < D; d += 256) {
          s_out[d] = fmaf(-wk, pk[d], s_out[d]);
        }
        __syncthreads();
      }
    }

    for (int m = 0; m < op.M; ++m) {
      const float al = op.d_alpha[m];
      const float cap = op.d_cap[m];
      if (al == 0.0f || cap <= 0.0f) continue;
      const float* gm = op.d_gate + static_cast<size_t>(m) * static_cast<size_t>(D);
      const float* vm = op.d_add + static_cast<size_t>(m) * static_cast<size_t>(D);
      float gdot = 0.0f;
      for (int d = tid; d < D; d += 256) {
        gdot = fmaf(gm[d], s_y[d], gdot);
      }
      const float gsum = steer_block_sum(gdot, s_red, warp, lane);
      const float cos_val = (norm_before > 1e-8f) ? steer_div_rn(gsum, norm_before) : 0.0f;
      if (tid == 0 && op.d_total_cnt) atomicAdd(op.d_total_cnt, 1ULL);
      const float excess = cos_val - op.d_tau[m];
      if (excess > 0.0f) {
        const float clamped = fminf(excess, cap);
        const float coeff = al * clamped;
        if (coeff != 0.0f) {
          any_edit = true;
          if (tid == 0 && op.d_fired_cnt) atomicAdd(op.d_fired_cnt, 1ULL);
          for (int d = tid; d < D; d += 256) {
            s_out[d] = fmaf(coeff, vm[d], s_out[d]);
          }
          __syncthreads();
        }
      }
    }

    if (op.preserve_norm && any_edit) {
      float ss_after = 0.0f;
      for (int d = tid; d < D; d += 256) {
        const float v = s_out[d];
        ss_after = fmaf(v, v, ss_after);
      }
      const float norm_after = steer_sqrt_rn(steer_block_sum(ss_after, s_red, warp, lane));
      if (norm_after > 1e-8f) {
        const float ratio = steer_div_rn(norm_before, norm_after);
        for (int d = tid; d < D; d += 256) {
          s_out[d] *= ratio;
        }
        __syncthreads();
      }
    }

    if (oi + 1 < n_ops) {
      for (int d = tid; d < D; d += 256) {
        s_y[d] = s_out[d];
      }
      __syncthreads();
    }
  }

  for (int d = tid; d < D; d += 256) {
    steer_store_act(y_tok, d, s_out[d]);
  }
}

template <typename ActT>
__global__ void k_steer_subblock_large(
    ActT* __restrict__ y,
    float* __restrict__ scratch,
    int T,
    int D,
    const SteerLayerOp* __restrict__ ops,
    int n_ops) {
  __shared__ float s_red[8];
  const int t = static_cast<int>(blockIdx.x);
  if (t >= T) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  ActT* y_tok = y + static_cast<size_t>(t) * static_cast<size_t>(D);
  float* out_tok = scratch + static_cast<size_t>(t) * static_cast<size_t>(D);

  for (int oi = 0; oi < n_ops; ++oi) {
    const SteerLayerOp op = ops[oi];
    for (int d = tid; d < D; d += 256) {
      out_tok[d] = steer_load_act(y_tok, d);
    }
    __syncthreads();

    float norm_before = 0.0f;
    if (op.preserve_norm || op.M > 0) {
      float ss = 0.0f;
      for (int d = tid; d < D; d += 256) {
        const float v = steer_load_act(y_tok, d);
        ss = fmaf(v, v, ss);
      }
      norm_before = steer_sqrt_rn(steer_block_sum(ss, s_red, warp, lane));
    }

    bool any_edit = false;
    for (int k = 0; k < op.K; ++k) {
      const float sc = op.d_scale[k];
      if (sc == 0.0f) continue;
      const float* qk = op.d_in + static_cast<size_t>(k) * static_cast<size_t>(D);
      const float* pk = op.d_out + static_cast<size_t>(k) * static_cast<size_t>(D);
      float dot_part = 0.0f;
      for (int d = tid; d < D; d += 256) {
        dot_part = fmaf(qk[d], steer_load_act(y_tok, d), dot_part);
      }
      const float ck = steer_block_sum(dot_part, s_red, warp, lane);
      const float wk = sc * ck;
      if (wk != 0.0f) {
        any_edit = true;
        for (int d = tid; d < D; d += 256) {
          out_tok[d] = fmaf(-wk, pk[d], out_tok[d]);
        }
        __syncthreads();
      }
    }

    for (int m = 0; m < op.M; ++m) {
      const float al = op.d_alpha[m];
      const float cap = op.d_cap[m];
      if (al == 0.0f || cap <= 0.0f) continue;
      const float* gm = op.d_gate + static_cast<size_t>(m) * static_cast<size_t>(D);
      const float* vm = op.d_add + static_cast<size_t>(m) * static_cast<size_t>(D);
      float gdot = 0.0f;
      for (int d = tid; d < D; d += 256) {
        gdot = fmaf(gm[d], steer_load_act(y_tok, d), gdot);
      }
      const float gsum = steer_block_sum(gdot, s_red, warp, lane);
      const float cos_val = (norm_before > 1e-8f) ? steer_div_rn(gsum, norm_before) : 0.0f;
      if (tid == 0 && op.d_total_cnt) atomicAdd(op.d_total_cnt, 1ULL);
      const float excess = cos_val - op.d_tau[m];
      if (excess > 0.0f) {
        const float clamped = fminf(excess, cap);
        const float coeff = al * clamped;
        if (coeff != 0.0f) {
          any_edit = true;
          if (tid == 0 && op.d_fired_cnt) atomicAdd(op.d_fired_cnt, 1ULL);
          for (int d = tid; d < D; d += 256) {
            out_tok[d] = fmaf(coeff, vm[d], out_tok[d]);
          }
          __syncthreads();
        }
      }
    }

    if (op.preserve_norm && any_edit) {
      float ss_after = 0.0f;
      for (int d = tid; d < D; d += 256) {
        const float v = out_tok[d];
        ss_after = fmaf(v, v, ss_after);
      }
      const float norm_after = steer_sqrt_rn(steer_block_sum(ss_after, s_red, warp, lane));
      if (norm_after > 1e-8f) {
        const float ratio = steer_div_rn(norm_before, norm_after);
        for (int d = tid; d < D; d += 256) {
          out_tok[d] *= ratio;
        }
        __syncthreads();
      }
    }

    for (int d = tid; d < D; d += 256) {
      steer_store_act(y_tok, d, out_tok[d]);
    }
    __syncthreads();
  }
}

}  // namespace

SteerSpec parse_steer_spec(const std::string& raw) {
  if (raw.empty()) {
    throw std::runtime_error("Invalid --steer specification: empty string");
  }
  SteerSpec spec;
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
  if (!has_opts) spec.path = raw;
  if (spec.path.empty()) {
    throw std::runtime_error("Invalid --steer specification: missing file path");
  }
  return spec;
}

template <typename ActT>
void launch_steer_subblock(
    ActT* d_y, int T, int D, const SteerLayerOp* d_ops, int n_ops,
    float* d_scratch_opt, size_t scratch_floats, cudaStream_t stream) {
  static_assert(std::is_same_v<ActT, float> || std::is_same_v<ActT, uint16_t>,
                "launch_steer_subblock supports float (FP32) and uint16_t (BF16) only");
  if (!d_y || T <= 0 || D <= 0 || !d_ops || n_ops <= 0) return;
  if (D <= 4096) {
    const size_t smem_bytes = static_cast<size_t>(2 * D) * sizeof(float);
    k_steer_subblock_smem<ActT><<<dim3(static_cast<unsigned>(T)), 256, smem_bytes, stream>>>(
        d_y, T, D, d_ops, n_ops);
  } else {
    if (!d_scratch_opt || scratch_floats < static_cast<size_t>(T) * static_cast<size_t>(D)) {
      throw std::runtime_error("Invalid steer scratch buffer for large hidden_size");
    }
    k_steer_subblock_large<ActT><<<dim3(static_cast<unsigned>(T)), 256, 0, stream>>>(
        d_y, d_scratch_opt, T, D, d_ops, n_ops);
  }
}

template void launch_steer_subblock<float>(
    float*, int, int, const SteerLayerOp*, int, float*, size_t, cudaStream_t);
template void launch_steer_subblock<uint16_t>(
    uint16_t*, int, int, const SteerLayerOp*, int, float*, size_t, cudaStream_t);

void SteerHook::clear() noexcept {
  for (auto& e : entries_) {
    for (const auto& a : e->gpu_allocs) {
      if (a.ptr) (void)cudaFree(a.ptr);
    }
  }
  entries_.clear();
  if (d_all_ops_) {
    (void)cudaFree(d_all_ops_);
    d_all_ops_ = nullptr;
  }
  d_all_ops_bytes_ = 0;
  if (d_large_scratch_) {
    (void)cudaFree(d_large_scratch_);
    d_large_scratch_ = nullptr;
  }
  d_large_scratch_floats_ = 0;
  if (d_stats_) {
    (void)cudaFree(d_stats_);
    d_stats_ = nullptr;
  }
  attn_off_.clear();
  attn_cnt_.clear();
  ffn_off_.clear();
  ffn_cnt_.clear();
  any_active_ = false;
  total_vram_bytes_ = 0;
  hidden_size_ = 0;
  num_layers_ = 0;
  max_tokens_ = 512;
}

void SteerHook::add_spec(const std::string& raw_spec, int hidden_size, int num_layers,
                         cudaStream_t stream, int max_tokens) {
  if (hidden_size <= 0 || num_layers <= 0) {
    throw std::runtime_error("Invalid model geometry for steering");
  }
  if (!entries_.empty() && (hidden_size_ != hidden_size || num_layers_ != num_layers)) {
    throw std::runtime_error("Inconsistent hidden_size/num_layers across steering specs");
  }
  const SteerSpec spec = parse_steer_spec(raw_spec);
  MappedFile mf;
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
    if (mf.size() < 8 || !mf.data()) {
      throw std::runtime_error("Truncated steer_v1 safetensors file: " + spec.path);
    }
    uint64_t hdr_len = 0;
    std::memcpy(&hdr_len, mf.data(), sizeof(uint64_t));
    if (hdr_len == 0 || hdr_len > 64ull * 1024ull * 1024ull || 8ull + hdr_len > mf.size()) {
      throw std::runtime_error("Invalid steer_v1 safetensors header length in: " + spec.path);
    }
    nlohmann::json hdr;
    try {
      hdr = nlohmann::json::parse(mf.data() + 8, mf.data() + 8 + hdr_len);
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

    load_steer_v1_subblock(hdr, mf, data_base, "attn", L, D, attn_mult, eff_norm,
                           attn_present, attn_K, attn_sym, attn_in, attn_out, attn_scales);
    load_steer_v1_subblock(hdr, mf, data_base, "ffn", L, D, ffn_mult, eff_norm,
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
    if (mf.size() != want_bytes || !mf.data()) {
      throw std::runtime_error("Invalid raw .f32 steering file size (expected " + std::to_string(want_bytes) +
                               " bytes for [" + std::to_string(L) + ", " + std::to_string(D) + "], got " +
                               std::to_string(mf.size()) + "): " + spec.path);
    }
    raw_vecs.resize(static_cast<size_t>(L) * static_cast<size_t>(D));
    std::memcpy(raw_vecs.data(), mf.data(), want_bytes);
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

  auto entry = std::make_unique<LoadedEntry>();
  entry->spec = spec;
  {
    uint64_t ch = 14695981039346656037ULL;
    ch = fnv1a64_i32(ch, L);
    ch = fnv1a64_i32(ch, D);
    ch = fnv1a64_i32(ch, attn_norm ? 1 : 0);
    ch = fnv1a64_i32(ch, ffn_norm ? 1 : 0);
    ch = fnv1a64_f32(ch, spec.scale);
    ch = fnv1a64_i32(ch, spec.has_attn ? 1 : 0);
    ch = fnv1a64_f32(ch, spec.attn);
    ch = fnv1a64_i32(ch, spec.has_ffn ? 1 : 0);
    ch = fnv1a64_f32(ch, spec.ffn);
    ch = fnv1a64_i32(ch, spec.has_alpha ? 1 : 0);
    ch = fnv1a64_f32(ch, spec.alpha);
    ch = fnv1a64_i32(ch, spec.has_tau_shift ? 1 : 0);
    ch = fnv1a64_f32(ch, spec.tau_shift);
    ch = fnv1a64_i32(ch, shared_raw_f32 ? 1 : 0);
    if (shared_raw_f32) {
      ch = fnv1a64_floats(ch, raw_vecs);
      ch = fnv1a64_floats(ch, attn_scales);
      ch = fnv1a64_floats(ch, ffn_scales);
    } else {
      ch = fnv1a64_i32(ch, attn_present ? 1 : 0);
      ch = fnv1a64_i32(ch, attn_K);
      ch = fnv1a64_i32(ch, attn_sym ? 1 : 0);
      ch = fnv1a64_floats(ch, attn_in);
      ch = fnv1a64_floats(ch, attn_out);
      ch = fnv1a64_floats(ch, attn_scales);

      ch = fnv1a64_i32(ch, ffn_present ? 1 : 0);
      ch = fnv1a64_i32(ch, ffn_K);
      ch = fnv1a64_i32(ch, ffn_sym ? 1 : 0);
      ch = fnv1a64_floats(ch, ffn_in);
      ch = fnv1a64_floats(ch, ffn_out);
      ch = fnv1a64_floats(ch, ffn_scales);

      ch = fnv1a64_i32(ch, attn_cast_present ? 1 : 0);
      ch = fnv1a64_i32(ch, attn_M);
      ch = fnv1a64_floats(ch, attn_gate);
      ch = fnv1a64_floats(ch, attn_add);
      ch = fnv1a64_floats(ch, attn_tau);
      ch = fnv1a64_floats(ch, attn_cap);
      ch = fnv1a64_floats(ch, attn_alpha);

      ch = fnv1a64_i32(ch, ffn_cast_present ? 1 : 0);
      ch = fnv1a64_i32(ch, ffn_M);
      ch = fnv1a64_floats(ch, ffn_gate);
      ch = fnv1a64_floats(ch, ffn_add);
      ch = fnv1a64_floats(ch, ffn_tau);
      ch = fnv1a64_floats(ch, ffn_cap);
      ch = fnv1a64_floats(ch, ffn_alpha);
    }
    entry->content_hash = ch;
  }
  entry->attn_slices.resize(static_cast<size_t>(L));
  entry->ffn_slices.resize(static_cast<size_t>(L));

  struct CleanupGuard {
    std::vector<GpuAlloc>& allocs;
    bool committed = false;
    ~CleanupGuard() {
      if (!committed) {
        for (const auto& a : allocs) {
          if (a.ptr) (void)cudaFree(a.ptr);
        }
      }
    }
  } guard{entry->gpu_allocs, false};

  auto gpu_upload = [&](const float* host_ptr, size_t n_floats, const char* tag) -> const float* {
    if (n_floats == 0) return nullptr;
    const size_t bytes = n_floats * sizeof(float);
    void* d_ptr = nullptr;
    steer_cuda_chk(cudaMalloc(&d_ptr, bytes), tag);
    entry->gpu_allocs.push_back({d_ptr, bytes});
    steer_cuda_chk(cudaMemcpyAsync(d_ptr, host_ptr, bytes, cudaMemcpyHostToDevice, stream), tag);
    return static_cast<const float*>(d_ptr);
  };

  auto active_layers_for = [&](bool present, int K, bool sym,
                               const std::vector<float>& vec_in,
                               const std::vector<float>& vec_out,
                               const std::vector<float>& scales) -> std::vector<uint8_t> {
    std::vector<uint8_t> act(static_cast<size_t>(L), 0u);
    if (!present || K <= 0) return act;
    for (int l = 0; l < L; ++l) {
      for (int k = 0; k < K; ++k) {
        const float sc = scales[static_cast<size_t>(l) * K + k];
        if (sc == 0.0f) continue;
        const size_t off = (static_cast<size_t>(l) * K + k) * static_cast<size_t>(D);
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
                             std::vector<LayerSlice>& dst_slices,
                             const float* preloaded_in_base) {
    int n_active = 0;
    for (uint8_t a : act) n_active += (a ? 1 : 0);
    if (n_active == 0) return;

    const size_t vec_stride = static_cast<size_t>(K) * static_cast<size_t>(D);
    if (preloaded_in_base != nullptr) {
      std::vector<float> packed_sc;
      packed_sc.reserve(static_cast<size_t>(n_active) * static_cast<size_t>(K));
      for (int l = 0; l < L; ++l) {
        if (!act[static_cast<size_t>(l)]) continue;
        for (int k = 0; k < K; ++k) packed_sc.push_back(scales[static_cast<size_t>(l) * K + k]);
      }
      const float* d_sc_base = gpu_upload(packed_sc.data(), packed_sc.size(), "steer_scale");
      size_t cursor = 0;
      for (int l = 0; l < L; ++l) {
        if (!act[static_cast<size_t>(l)]) continue;
        LayerSlice& sl = dst_slices[static_cast<size_t>(l)];
        sl.d_in = preloaded_in_base + static_cast<size_t>(l) * vec_stride;
        sl.d_out = sl.d_in;
        sl.d_scale = d_sc_base + cursor * static_cast<size_t>(K);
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
      packed_in.insert(packed_in.end(), vec_in.begin() + v_off, vec_in.begin() + v_off + vec_stride);
      if (!sym) {
        packed_out.insert(packed_out.end(), vec_out.begin() + v_off, vec_out.begin() + v_off + vec_stride);
      }
      const size_t s_off = static_cast<size_t>(l) * static_cast<size_t>(K);
      packed_sc.insert(packed_sc.end(), scales.begin() + s_off, scales.begin() + s_off + K);
    }

    const float* d_in_base = gpu_upload(packed_in.data(), packed_in.size(), "steer_in");
    const float* d_out_base = sym ? d_in_base : gpu_upload(packed_out.data(), packed_out.size(), "steer_out");
    const float* d_sc_base = gpu_upload(packed_sc.data(), packed_sc.size(), "steer_scale");

    size_t cursor = 0;
    for (int l = 0; l < L; ++l) {
      if (!act[static_cast<size_t>(l)]) continue;
      LayerSlice& sl = dst_slices[static_cast<size_t>(l)];
      sl.d_in = d_in_base + cursor * vec_stride;
      sl.d_out = d_out_base + cursor * vec_stride;
      sl.d_scale = d_sc_base + cursor * static_cast<size_t>(K);
      sl.K = K;
      sl.preserve_norm = norm ? 1 : 0;
      ++cursor;
    }
  };

  if (shared_raw_f32) {
    const auto act_attn = active_layers_for(attn_present, 1, true, raw_vecs, raw_vecs, attn_scales);
    const auto act_ffn  = active_layers_for(ffn_present, 1, true, raw_vecs, raw_vecs, ffn_scales);
    bool any_shared = false;
    for (int l = 0; l < L; ++l) {
      if (act_attn[static_cast<size_t>(l)] || act_ffn[static_cast<size_t>(l)]) {
        any_shared = true;
        break;
      }
    }
    if (any_shared) {
      const float* d_raw = gpu_upload(raw_vecs.data(), raw_vecs.size(), "steer_raw_f32");
      upload_subblock(act_attn, 1, true, attn_norm, raw_vecs, raw_vecs, attn_scales, entry->attn_slices, d_raw);
      upload_subblock(act_ffn, 1, true, ffn_norm, raw_vecs, raw_vecs, ffn_scales, entry->ffn_slices, d_raw);
    }
  } else {
    const auto act_attn = active_layers_for(attn_present, attn_K, attn_sym, attn_in, attn_out, attn_scales);
    const auto act_ffn  = active_layers_for(ffn_present, ffn_K, ffn_sym, ffn_in, ffn_out, ffn_scales);
    upload_subblock(act_attn, attn_K, attn_sym, attn_norm, attn_in, attn_out, attn_scales, entry->attn_slices, nullptr);
    upload_subblock(act_ffn, ffn_K, ffn_sym, ffn_norm, ffn_in, ffn_out, ffn_scales, entry->ffn_slices, nullptr);

    auto upload_cast_subblock = [&](bool present, int M, bool norm,
                                    const std::vector<float>& gate, const std::vector<float>& add,
                                    const std::vector<float>& tau, const std::vector<float>& cap,
                                    const std::vector<float>& alpha,
                                    std::vector<LayerSlice>& dst_slices) {
      if (!present || M <= 0) return;
      std::vector<uint8_t> act(static_cast<size_t>(L), 0u);
      int n_active = 0;
      for (int l = 0; l < L; ++l) {
        for (int m = 0; m < M; ++m) {
          const size_t idx = static_cast<size_t>(l) * M + m;
          if (alpha[idx] != 0.0f && cap[idx] > 0.0f &&
              vec_is_nonzero(add.data() + idx * D, D) &&
              (vec_is_nonzero(gate.data() + idx * D, D) || tau[idx] < 0.0f)) {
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
        pg.insert(pg.end(), gate.begin() + voff, gate.begin() + voff + vec_stride);
        pa.insert(pa.end(), add.begin() + voff, add.begin() + voff + vec_stride);
        pt.insert(pt.end(), tau.begin() + soff, tau.begin() + soff + M);
        pc.insert(pc.end(), cap.begin() + soff, cap.begin() + soff + M);
        pal.insert(pal.end(), alpha.begin() + soff, alpha.begin() + soff + M);
      }
      const float* d_g = gpu_upload(pg.data(), pg.size(), "steer_cast_gate");
      const float* d_a = gpu_upload(pa.data(), pa.size(), "steer_cast_add");
      const float* d_t = gpu_upload(pt.data(), pt.size(), "steer_cast_tau");
      const float* d_c = gpu_upload(pc.data(), pc.size(), "steer_cast_cap");
      const float* d_al = gpu_upload(pal.data(), pal.size(), "steer_cast_alpha");
      size_t cursor = 0;
      for (int l = 0; l < L; ++l) {
        if (!act[static_cast<size_t>(l)]) continue;
        LayerSlice& sl = dst_slices[static_cast<size_t>(l)];
        sl.d_gate = d_g + cursor * vec_stride;
        sl.d_add = d_a + cursor * vec_stride;
        sl.d_tau = d_t + cursor * static_cast<size_t>(M);
        sl.d_cap = d_c + cursor * static_cast<size_t>(M);
        sl.d_alpha = d_al + cursor * static_cast<size_t>(M);
        sl.M = M;
        sl.preserve_norm = norm ? 1 : 0;
        ++cursor;
      }
    };
    upload_cast_subblock(attn_cast_present, attn_M, attn_norm, attn_gate, attn_add, attn_tau, attn_cap, attn_alpha, entry->attn_slices);
    upload_cast_subblock(ffn_cast_present, ffn_M, ffn_norm, ffn_gate, ffn_add, ffn_tau, ffn_cap, ffn_alpha, entry->ffn_slices);
  }

  hidden_size_ = D;
  num_layers_ = L;
  if (max_tokens > max_tokens_) max_tokens_ = max_tokens;
  entries_.push_back(std::move(entry));
  guard.committed = true;

  try {
    rebuild_device_table(stream);
    steer_cuda_chk(cudaStreamSynchronize(stream), "steer upload sync");
  } catch (...) {
    auto popped = std::move(entries_.back());
    entries_.pop_back();
    for (const auto& a : popped->gpu_allocs) {
      if (a.ptr) (void)cudaFree(a.ptr);
    }
    if (entries_.empty()) {
      hidden_size_ = 0;
      num_layers_ = 0;
      any_active_ = false;
      total_vram_bytes_ = 0;
    } else {
      rebuild_device_table(stream);
    }
    throw;
  }
}

void SteerHook::rebuild_device_table(cudaStream_t stream) {
  const int L = num_layers_;
  std::vector<int> next_attn_off(static_cast<size_t>(L), 0);
  std::vector<int> next_attn_cnt(static_cast<size_t>(L), 0);
  std::vector<int> next_ffn_off(static_cast<size_t>(L), 0);
  std::vector<int> next_ffn_cnt(static_cast<size_t>(L), 0);
  std::vector<SteerLayerOp> host_ops;

  bool any_cast = false;
  for (const auto& e : entries_) {
    for (const auto& sl : e->attn_slices) if (sl.M > 0) any_cast = true;
    for (const auto& sl : e->ffn_slices) if (sl.M > 0) any_cast = true;
  }
  if (any_cast && !d_stats_) {
    steer_cuda_chk(cudaMalloc(&d_stats_, 2 * sizeof(unsigned long long)), "steer stats");
    steer_cuda_chk(cudaMemsetAsync(d_stats_, 0, 2 * sizeof(unsigned long long), stream), "steer stats zero");
  }
  unsigned long long* d_f = d_stats_ ? d_stats_ : nullptr;
  unsigned long long* d_t = d_stats_ ? (d_stats_ + 1) : nullptr;

  for (int l = 0; l < L; ++l) {
    next_attn_off[static_cast<size_t>(l)] = static_cast<int>(host_ops.size());
    for (const auto& e : entries_) {
      const LayerSlice& sl = e->attn_slices[static_cast<size_t>(l)];
      if (sl.K > 0 || sl.M > 0) {
        host_ops.push_back(SteerLayerOp{
            sl.d_in, sl.d_out, sl.d_scale, sl.K, sl.preserve_norm,
            sl.d_gate, sl.d_add, sl.d_tau, sl.d_cap, sl.d_alpha, sl.M,
            sl.M > 0 ? d_f : nullptr, sl.M > 0 ? d_t : nullptr});
        next_attn_cnt[static_cast<size_t>(l)]++;
      }
    }
    next_ffn_off[static_cast<size_t>(l)] = static_cast<int>(host_ops.size());
    for (const auto& e : entries_) {
      const LayerSlice& sl = e->ffn_slices[static_cast<size_t>(l)];
      if (sl.K > 0 || sl.M > 0) {
        host_ops.push_back(SteerLayerOp{
            sl.d_in, sl.d_out, sl.d_scale, sl.K, sl.preserve_norm,
            sl.d_gate, sl.d_add, sl.d_tau, sl.d_cap, sl.d_alpha, sl.M,
            sl.M > 0 ? d_f : nullptr, sl.M > 0 ? d_t : nullptr});
        next_ffn_cnt[static_cast<size_t>(l)]++;
      }
    }
  }

  SteerLayerOp* next_d_ops = nullptr;
  const size_t next_ops_bytes = host_ops.size() * sizeof(SteerLayerOp);
  if (next_ops_bytes > 0) {
    steer_cuda_chk(cudaMalloc(&next_d_ops, next_ops_bytes), "steer ops table");
    const cudaError_t ce = cudaMemcpyAsync(
        next_d_ops, host_ops.data(), next_ops_bytes, cudaMemcpyHostToDevice, stream);
    if (ce != cudaSuccess) {
      (void)cudaFree(next_d_ops);
      steer_cuda_chk(ce, "steer ops upload");
    }
  }

  size_t next_scratch_floats = 0;
  float* next_scratch = nullptr;
  if (!host_ops.empty() && hidden_size_ > 4096) {
    next_scratch_floats = static_cast<size_t>(max_tokens_) * static_cast<size_t>(hidden_size_);
    const cudaError_t se = cudaMalloc(&next_scratch, next_scratch_floats * sizeof(float));
    if (se != cudaSuccess) {
      if (next_d_ops) (void)cudaFree(next_d_ops);
      steer_cuda_chk(se, "steer large scratch");
    }
  }

  if (d_all_ops_) (void)cudaFree(d_all_ops_);
  if (d_large_scratch_) (void)cudaFree(d_large_scratch_);
  d_all_ops_ = next_d_ops;
  d_all_ops_bytes_ = next_ops_bytes;
  d_large_scratch_ = next_scratch;
  d_large_scratch_floats_ = next_scratch_floats;

  attn_off_ = std::move(next_attn_off);
  attn_cnt_ = std::move(next_attn_cnt);
  ffn_off_ = std::move(next_ffn_off);
  ffn_cnt_ = std::move(next_ffn_cnt);
  any_active_ = !host_ops.empty();

  size_t total_bytes = d_all_ops_bytes_ + d_large_scratch_floats_ * sizeof(float);
  if (d_stats_) total_bytes += 2 * sizeof(unsigned long long);
  for (const auto& e : entries_) {
    for (const auto& a : e->gpu_allocs) total_bytes += a.bytes;
  }
  total_vram_bytes_ = total_bytes;
}

uint64_t SteerHook::state_hash() const noexcept {
  if (entries_.empty()) return 0ULL;
  uint64_t h = 14695981039346656037ULL;
  h = fnv1a64_u64(h, static_cast<uint64_t>(entries_.size()));
  for (const auto& e : entries_) {
    h = fnv1a64_u64(h, e->content_hash);
  }
  return (h == 0ULL) ? 1ULL : h;
}

void SteerHook::stats(uint64_t* out_fired, uint64_t* out_total, cudaStream_t stream) const {
  unsigned long long vals[2] = {0ULL, 0ULL};
  if (d_stats_) {
    steer_cuda_chk(cudaMemcpyAsync(vals, d_stats_, sizeof(vals), cudaMemcpyDeviceToHost, stream), "steer stats d2h");
    steer_cuda_chk(cudaStreamSynchronize(stream), "steer stats sync");
  }
  if (out_fired) *out_fired = static_cast<uint64_t>(vals[0]);
  if (out_total) *out_total = static_cast<uint64_t>(vals[1]);
}

void SteerHook::reset_stats(cudaStream_t stream) {
  if (d_stats_) {
    steer_cuda_chk(cudaMemsetAsync(d_stats_, 0, 2 * sizeof(unsigned long long), stream), "steer stats reset");
    steer_cuda_chk(cudaStreamSynchronize(stream), "steer stats reset sync");
  }
}

}  // namespace yskn::core
