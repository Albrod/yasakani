// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
// DFlash2 external 5-layer drafter config parser, shape checks, and safetensors manifest validation.
// Zero cuBLAS; uses UTF-8 safe yskn::core::MappedFile on Windows and POSIX.
#include "ink2_dflash2.hpp"

#include "../core/mapped_file.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace inkling2::dflash2 {
namespace {

bool ends_with(const std::string& s, const std::string& suf) {
  return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

std::string join_path(const std::string& dir, const char* leaf) {
  if (dir.empty()) return std::string(leaf);
  const char last = dir.back();
  if (last == '/' || last == '\\') return dir + leaf;
  return dir + "/" + leaf;
}

std::string resolve_config_path(const std::string& path_or_dir) {
  if (ends_with(path_or_dir, ".json")) return path_or_dir;
  return join_path(path_or_dir, "config.json");
}

int json_req_int(const nlohmann::json& obj, const char* key, const std::string& label) {
  if (!obj.contains(key)) {
    throw std::runtime_error(label + ": missing " + key);
  }
  const auto& v = obj.at(key);
  if (v.is_number_integer()) {
    const int64_t iv = v.get<int64_t>();
    if (iv < std::numeric_limits<int>::min() || iv > std::numeric_limits<int>::max()) {
      throw std::runtime_error(label + ": " + key + " out of 32-bit int range");
    }
    return static_cast<int>(iv);
  }
  if (v.is_number_float()) {
    const double d = v.get<double>();
    if (!std::isfinite(d) || std::trunc(d) != d ||
        d < double(std::numeric_limits<int>::min()) || d > double(std::numeric_limits<int>::max())) {
      throw std::runtime_error(label + ": " + key + " must be an integer");
    }
    return static_cast<int>(d);
  }
  throw std::runtime_error(label + ": " + key + " must be an integer");
}

float json_req_float(const nlohmann::json& obj, const char* key, const std::string& label) {
  if (!obj.contains(key)) {
    throw std::runtime_error(label + ": missing " + key);
  }
  const auto& v = obj.at(key);
  if (!v.is_number()) {
    throw std::runtime_error(label + ": " + key + " must be a finite number");
  }
  const double d = v.get<double>();
  if (!std::isfinite(d) || std::abs(d) > double(std::numeric_limits<float>::max())) {
    throw std::runtime_error(label + ": " + key + " must be a finite number");
  }
  return static_cast<float>(d);
}

size_t st_dtype_bytes(const std::string& dt) {
  if (dt == "F64" || dt == "I64" || dt == "U64") return 8;
  if (dt == "F32" || dt == "I32" || dt == "U32") return 4;
  if (dt == "BF16" || dt == "F16" || dt == "I16" || dt == "U16") return 2;
  if (dt == "F8_E4M3" || dt == "F8_E5M2" || dt == "F8_E8M0" || dt == "U8" || dt == "I8" || dt == "BOOL") return 1;
  return 0;
}

void expect_st_tensor(const nlohmann::json& hdr, size_t payload_bytes, const std::string& name,
                      const char* want_dtype, std::initializer_list<int64_t> want_shape) {
  if (!hdr.contains(name) || !hdr.at(name).is_object()) {
    throw std::runtime_error("DFlash2 weights: missing tensor " + name);
  }
  const auto& t = hdr.at(name);
  if (!t.contains("dtype") || !t.at("dtype").is_string() ||
      !t.contains("shape") || !t.at("shape").is_array() ||
      !t.contains("data_offsets") || !t.at("data_offsets").is_array() ||
      t.at("data_offsets").size() != 2) {
    throw std::runtime_error("DFlash2 weights: malformed header for tensor " + name);
  }
  const std::string dt = t.at("dtype").get<std::string>();
  std::vector<int64_t> got_shape;
  size_t numel = 1;
  for (const auto& dv : t.at("shape")) {
    if (!dv.is_number_integer()) throw std::runtime_error("DFlash2 weights: non-integer shape for " + name);
    const int64_t d = dv.get<int64_t>();
    if (d < 0) throw std::runtime_error("DFlash2 weights: negative shape dimension for " + name);
    got_shape.push_back(d);
    if (d == 0) numel = 0;
    else if (numel > SIZE_MAX / static_cast<size_t>(d)) {
      throw std::runtime_error("DFlash2 weights: shape overflow for " + name);
    } else {
      numel *= static_cast<size_t>(d);
    }
  }
  const uint64_t off0 = t.at("data_offsets").at(0).get<uint64_t>();
  const uint64_t off1 = t.at("data_offsets").at(1).get<uint64_t>();
  if (off1 < off0 || off1 > payload_bytes) {
    throw std::runtime_error("DFlash2 weights: data_offsets out of bounds for " + name);
  }
  const uint64_t nbytes = off1 - off0;
  const size_t elem_b = st_dtype_bytes(dt);
  if (dt == want_dtype && got_shape.size() == want_shape.size() &&
      std::equal(got_shape.begin(), got_shape.end(), want_shape.begin()) &&
      elem_b > 0 && nbytes == static_cast<uint64_t>(numel) * elem_b) {
    return;
  }
  auto fmt_dims = [](const std::vector<int64_t>& v) {
    std::string s = "[";
    for (size_t i = 0; i < v.size(); ++i) s += (i ? ", " : "") + std::to_string(v[i]);
    return s + "]";
  };
  throw std::runtime_error("DFlash2 weights: " + name + " is " + dt + " " + fmt_dims(got_shape) + " (" +
                           std::to_string(nbytes) + " bytes); expected " + want_dtype + " " +
                           fmt_dims(std::vector<int64_t>(want_shape)));
}

}  // namespace

Ink2DFlashConfig parse_dflash_config(const std::string& path_or_dir) {
  const std::string cfg_path = resolve_config_path(path_or_dir);
  yskn::core::MappedFile mf;
  mf.open(cfg_path);
  if (!mf.data() || mf.size() == 0) {
    throw std::runtime_error("config.json (" + cfg_path + "): empty file");
  }
  nlohmann::json root;
  try {
    root = nlohmann::json::parse(mf.data(), mf.data() + mf.size());
  } catch (const std::exception& ex) {
    throw std::runtime_error("config.json (" + cfg_path + "): invalid JSON: " + ex.what());
  }
  if (!root.is_object() || !root.contains("dflash_config") || !root.at("dflash_config").is_object()) {
    throw std::runtime_error("config.json (" + cfg_path + "): missing dflash_config object");
  }
  const auto& dc = root.at("dflash_config");
  const std::string label = "config.json (" + cfg_path + ")";

  Ink2DFlashConfig out = default_dflash_config();
  out.hidden = json_req_int(root, "hidden_size", label);
  out.num_layers = json_req_int(root, "num_hidden_layers", label);
  out.hq = json_req_int(root, "num_attention_heads", label);
  out.hkv = json_req_int(root, "num_key_value_heads", label);
  out.head_dim = json_req_int(root, "head_dim", label);
  out.ffn = json_req_int(root, "intermediate_size", label);
  out.swa = json_req_int(root, "sliding_window", label);
  out.rms_eps = json_req_float(root, "rms_norm_eps", label);
  out.vocab_padded = json_req_int(root, "vocab_size", label);

  if (root.contains("rope_parameters") && root.at("rope_parameters").is_object()) {
    const auto& rope = root.at("rope_parameters");
    if (!rope.contains("rope_type") || !rope.at("rope_type").is_string() ||
        rope.at("rope_type").get<std::string>() != "default") {
      throw std::runtime_error(label + ": rope_parameters.rope_type must be default");
    }
    out.rope_theta = json_req_float(rope, "rope_theta", label);
  } else {
    if (root.contains("rope_parameters") || (root.contains("rope_scaling") && !root.at("rope_scaling").is_null())) {
      throw std::runtime_error(label + ": unsupported rotary configuration");
    }
    out.rope_theta = json_req_float(root, "rope_theta", label);
  }

  out.block = json_req_int(dc, "block_size", label);
  out.conv_group_size = json_req_int(dc, "conv_group_size", label);
  out.conv_kernel_size = json_req_int(dc, "conv_kernel_size", label);
  out.selector_rank = json_req_int(dc, "selector_rank", label);
  out.selector_top_k = json_req_int(dc, "selector_top_k", label);
  out.mask_token_id = json_req_int(dc, "mask_token_id", label);
  out.logit_softcap = json_req_float(dc, "final_logit_softcapping", label);

  if (!dc.contains("selector_softcap_mode") || !dc.at("selector_softcap_mode").is_string()) {
    throw std::runtime_error(label + ": missing dflash_config.selector_softcap_mode");
  }
  const std::string mode = dc.at("selector_softcap_mode").get<std::string>();
  if (mode == "after_correction") out.after_correction = 1;
  else if (mode == "before_correction") out.after_correction = 0;
  else throw std::runtime_error(label + ": unsupported selector_softcap_mode " + mode);

  if (!dc.contains("target_layer_ids") || !dc.at("target_layer_ids").is_array() ||
      dc.at("target_layer_ids").size() != 4) {
    throw std::runtime_error(label + ": dflash_config.target_layer_ids must have 4 elements");
  }
  const auto& tl = dc.at("target_layer_ids");
  for (int i = 0; i < 4; ++i) {
    if (!tl.at(static_cast<size_t>(i)).is_number_integer()) {
      throw std::runtime_error(label + ": dflash_config.target_layer_ids entries must be integers");
    }
    out.taps[i] = tl.at(static_cast<size_t>(i)).get<int>();
  }
  if (json_req_int(root, "num_target_layers", label) != out.taps[3]) {
    throw std::runtime_error(label + ": num_target_layers must match the final target tap");
  }

  if (!root.contains("is_causal") || !root.at("is_causal").is_boolean() || root.at("is_causal").get<bool>()) {
    throw std::runtime_error(label + ": DFlash2 requires is_causal=false");
  }
  if (!root.contains("use_sliding_window") || !root.at("use_sliding_window").is_boolean() ||
      !root.at("use_sliding_window").get<bool>()) {
    throw std::runtime_error(label + ": DFlash2 requires use_sliding_window=true");
  }
  if (!root.contains("hidden_act") || !root.at("hidden_act").is_string() ||
      root.at("hidden_act").get<std::string>() != "silu" ||
      !root.contains("attention_bias") || !root.at("attention_bias").is_boolean() ||
      root.at("attention_bias").get<bool>()) {
    throw std::runtime_error(label + ": DFlash2 requires silu and attention_bias=false");
  }
  if (!root.contains("layer_types") || !root.at("layer_types").is_array() ||
      root.at("layer_types").size() != static_cast<size_t>(out.num_layers)) {
    throw std::runtime_error(label + ": layer_types must describe every draft layer");
  }
  for (const auto& layer : root.at("layer_types")) {
    if (!layer.is_string() || layer.get<std::string>() != "sliding_attention") {
      throw std::runtime_error(label + ": every DFlash2 layer must use sliding_attention");
    }
  }
  if (out.rms_eps <= 0.0f || out.rope_theta <= 0.0f || out.logit_softcap < 0.0f) {
    throw std::runtime_error(label + ": invalid RMS epsilon, rotary theta, or logit softcap");
  }
  return out;
}

void check_dflash_shape(const Ink2DFlashConfig& dc, const Ink2Config* tc, int num_visits,
                        const std::string& label) {
  const Ink2DFlashConfig m = default_dflash_config();
  const int target_hidden = tc ? tc->hidden : m.hidden;
  const int target_vocab_padded = tc ? tc->embed_rows : m.vocab_padded;
  const int target_visits = (num_visits > 0) ? num_visits : m.taps[3];

  std::string bad;
  auto eq = [&](const char* key, int got, int want) {
    if (got != want) {
      bad += std::string(bad.empty() ? "" : ", ") + key + " " + std::to_string(got) +
             " (needs " + std::to_string(want) + ")";
    }
  };
  eq("hidden_size", dc.hidden, target_hidden);
  eq("num_hidden_layers", dc.num_layers, m.num_layers);
  eq("num_attention_heads", dc.hq, m.hq);
  eq("num_key_value_heads", dc.hkv, m.hkv);
  eq("head_dim", dc.head_dim, m.head_dim);
  eq("intermediate_size", dc.ffn, m.ffn);
  eq("sliding_window", dc.swa, m.swa);
  eq("vocab_size", dc.vocab_padded, target_vocab_padded);
  eq("dflash_config.block_size", dc.block, m.block);
  eq("dflash_config.conv_group_size", dc.conv_group_size, m.conv_group_size);
  eq("dflash_config.conv_kernel_size", dc.conv_kernel_size, m.conv_kernel_size);
  eq("dflash_config.selector_rank", dc.selector_rank, m.selector_rank);
  eq("dflash_config.selector_top_k", dc.selector_top_k, m.selector_top_k);
  if (bad.empty() && (dc.mask_token_id < 0 || dc.mask_token_id >= dc.vocab_padded)) {
    bad = "dflash_config.mask_token_id out of range";
  }
  if (bad.empty()) {
    for (int i = 0; i < 4; ++i) {
      if (dc.taps[i] < 0 || dc.taps[i] > target_visits || (i > 0 && dc.taps[i] <= dc.taps[i - 1])) {
        bad = "dflash_config.target_layer_ids must be strictly ascending in [0.." +
              std::to_string(target_visits) + "]";
        break;
      }
    }
    if (bad.empty() && dc.taps[3] != target_visits) {
      bad = "dflash_config.target_layer_ids[3] must equal final norm visit " + std::to_string(target_visits);
    }
  }
  if (!bad.empty()) {
    throw std::runtime_error("DFlash2 shape check (" + label + "): " + bad);
  }
}

void check_dflash_tensors(const std::string& safetensors_path, const Ink2DFlashConfig& cfg) {
  yskn::core::MappedFile mf;
  mf.open(safetensors_path);
  if (!mf.data() || mf.size() < 10) {
    throw std::runtime_error("DFlash2 weights: truncated safetensors file: " + safetensors_path);
  }
  uint64_t hdr_len = 0;
  std::memcpy(&hdr_len, mf.data(), sizeof(uint64_t));
  if (hdr_len == 0 || hdr_len > 64ull * 1024ull * 1024ull || 8ull + hdr_len > mf.size()) {
    throw std::runtime_error("DFlash2 weights: invalid safetensors header length: " + safetensors_path);
  }
  nlohmann::json hdr;
  try {
    hdr = nlohmann::json::parse(mf.data() + 8, mf.data() + 8 + hdr_len);
  } catch (const std::exception& ex) {
    throw std::runtime_error(std::string("DFlash2 weights: invalid safetensors JSON: ") + ex.what());
  }
  if (!hdr.is_object()) {
    throw std::runtime_error("DFlash2 weights: safetensors header is not a JSON object");
  }
  const size_t payload_bytes = mf.size() - (8u + static_cast<size_t>(hdr_len));

  const int64_t h = cfg.hidden;
  const int64_t qd = int64_t(cfg.hq) * cfg.head_dim;
  const int64_t kvd = int64_t(cfg.hkv) * cfg.head_dim;
  const int64_t f = cfg.ffn;
  const int64_t r = cfg.selector_rank;
  const int64_t g = (h / cfg.conv_group_size) * 2 * cfg.conv_kernel_size;

  auto check = [&](const std::string& name, std::initializer_list<int64_t> shape) {
    expect_st_tensor(hdr, payload_bytes, name, "BF16", shape);
  };
  check("fc.weight", {h, 4 * h});
  check("hidden_norm.weight", {h});
  check("norm.weight", {h});
  check("candidate_selector.hidden_projection.weight", {r, h});
  check("candidate_selector.predecessor_codebook", {cfg.vocab_padded, r});
  check("candidate_selector.successor_codebook", {cfg.vocab_padded, r});

  for (int i = 0; i < cfg.num_layers; ++i) {
    const std::string lp = "layers." + std::to_string(i) + ".";
    check(lp + "input_layernorm.weight", {h});
    check(lp + "attention_conv.base_kernel", {2, cfg.conv_kernel_size, h});
    check(lp + "attention_conv.kernel_projection.weight", {g, h});
    check(lp + "self_attn.q_norm.weight", {cfg.head_dim});
    check(lp + "self_attn.k_norm.weight", {cfg.head_dim});
    check(lp + "self_attn.o_proj.weight", {h, qd});
    check(lp + "post_attention_layernorm.weight", {h});
    check(lp + "mlp_conv.base_kernel", {2, cfg.conv_kernel_size, h});
    check(lp + "mlp_conv.kernel_projection.weight", {g, h});
    check(lp + "mlp.down_proj.weight", {h, f});
    check(lp + "self_attn.q_proj.weight", {qd, h});
    check(lp + "self_attn.k_proj.weight", {kvd, h});
    check(lp + "self_attn.v_proj.weight", {kvd, h});
    check(lp + "mlp.gate_proj.weight", {f, h});
    check(lp + "mlp.up_proj.weight", {f, h});
  }
}

Ink2DFlashConfig validate_dflash_bundle(const std::string& path_or_dir, const Ink2Config* tc,
                                        int num_visits) {
  const Ink2DFlashConfig cfg = parse_dflash_config(path_or_dir);
  check_dflash_shape(cfg, tc, num_visits, path_or_dir);
  if (!ends_with(path_or_dir, ".json")) {
    const std::string st_path = join_path(path_or_dir, "model.safetensors");
    bool exists = false;
    try {
      yskn::core::MappedFile probe;
      probe.open(st_path);
      exists = true;
    } catch (...) {
      exists = false;
    }
    if (exists) {
      check_dflash_tensors(st_path, cfg);
    }
  }
  return cfg;
}

}  // namespace inkling2::dflash2
