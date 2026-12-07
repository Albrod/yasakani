// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
//
// Native Vulkan DFlash2 Q8/BF16 Block Drafter (`RadixArk/Qwen4-35B-A3B-Dflash2`, `YQD2` container).
// Class `Q4VkDFlash2` is declared in frozen `q4_vk_types.hpp`.
#pragma once

#include <array>
#include <string>

#include "q4_vk_types.hpp"

namespace yskn_q4_vk {

struct Q4VkDFlash2Meta {
  int layers = kDFlashLayers;
  int hidden = kDFlashH;
  int intermediate = kDFlashI;
  int heads = kDFlashNH;
  int kv_heads = kDFlashNKV;
  int head_dim = kDFlashHD;
  int vocab = kV;
  int sliding_window = kDFlashWin;
  int block_size = kDFlashBlockSize;
  int mask_token_id = 248077;
  int conv_taps = 2;
  int conv_group_size = 16;
  int selector_rank = kDFlashSelRank;
  int selector_top_k = kDFlashSelTopK;
  bool is_causal = true;
  float eps = kDefaultEps;
  float rope_theta = kDefaultRopeTheta;
  float output_multiplier = 1.0f;
  std::array<int, kDFlashLayers> target_layer_ids = {19, 23, 27, 31, 35};
  std::string mode;
};

// Inspect `YQD2` container metadata without allocating GPU memory.
Q4VkDFlash2Meta q4_vk_dflash2_read_meta(const std::string& yskn_path);

}  // namespace yskn_q4_vk
