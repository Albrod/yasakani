// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
//
// Universal Stackable Subblock Directional Steering (`steer_v1`, `steer_v2` CAST & raw `.f32`) for Vulkan Qwen4.
#pragma once

#include "q4_vk_types.hpp"

#include <string>

namespace yskn_q4_vk {

struct Q4VkSteerSpec {
  std::string raw;
  std::string path;
  float scale = 1.0f;
  bool has_attn = false;
  float attn = 1.0f;
  bool has_ffn = false;
  float ffn = 1.0f;
  bool has_norm = false;
  bool preserve_norm = false;
  bool has_alpha = false;
  float alpha = 1.0f;
  bool has_tau_shift = false;
  float tau_shift = 0.0f;
};

// Parse `FILE[:scale=S,attn=A,ffn=F,norm=0|1,alpha=AL,tau_shift=TS]`, preserving Windows `C:\...` drive letters.
Q4VkSteerSpec parse_q4_vk_steer_spec(const std::string& raw);

}  // namespace yskn_q4_vk
