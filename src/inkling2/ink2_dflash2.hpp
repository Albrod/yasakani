// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
// DFlash2 external 5-layer drafter config parser, shape/tensor validator, and 4-tap hook state
// for unified Inkling-2 (zero cuBLAS, UTF-8 safe via yskn::core::MappedFile).
#pragma once

#include "ink2_ext_api.h"

#include <string>

namespace inkling2::dflash2 {

inline Ink2DFlashConfig default_dflash_config() noexcept {
  Ink2DFlashConfig c{};
  c.hidden = 2304;
  c.num_layers = 5;
  c.hq = 32;
  c.hkv = 8;
  c.head_dim = 128;
  c.ffn = 6912;
  c.swa = 2048;
  c.block = 8;
  c.conv_group_size = 16;
  c.conv_kernel_size = 2;
  c.selector_rank = 256;
  c.selector_top_k = 16;
  c.mask_token_id = 200056;
  c.vocab_padded = 201024;
  c.after_correction = 1;
  c.taps[0] = 5;
  c.taps[1] = 23;
  c.taps[2] = 41;
  c.taps[3] = 48;
  c.rope_theta = 10000.0f;
  c.rms_eps = 1e-6f;
  c.logit_softcap = 30.0f;
  return c;
}

// Parse DFlash2 config.json (accepts either a directory containing config.json or a direct file path).
// Throws std::runtime_error on malformed or unsupported configuration.
Ink2DFlashConfig parse_dflash_config(const std::string& path_or_dir);

// Validate DFlash2 geometry against target Ink2Config (or Inkling-2-Mini defaults when tc == nullptr).
void check_dflash_shape(const Ink2DFlashConfig& dc, const Ink2Config* tc, int num_visits,
                        const std::string& label);

// Validate every required BF16 tensor in a DFlash2 safetensors file via MappedFile (UTF-8 safe).
void check_dflash_tensors(const std::string& safetensors_path, const Ink2DFlashConfig& cfg);

// Full directory/file validation helper (config.json + shape + model.safetensors if present).
Ink2DFlashConfig validate_dflash_bundle(const std::string& path_or_dir, const Ink2Config* tc,
                                        int num_visits);

struct DFlash2State {
  bool active = false;
  bool cert_argmax = false;
  Ink2DFlashConfig cfg = default_dflash_config();
  float* taps[4] = {nullptr, nullptr, nullptr, nullptr};  // lazily allocated when active (0 VRAM idle)
  int tap_rows = 0;
  int valid_rows = 0;
  int pass_start_pos = 0;
};

}  // namespace inkling2::dflash2
