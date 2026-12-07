// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
//
// Module 1 (`vk-linear-moe`): Dense Linear (BF16 / Q8_32 / LNORD K4,K6,K8),
// Embedding Broadcast (BF16 / Q8_32 / LNORD_ROW), H512 Quant & Inv-Rot,
// LM Head, Token Suppression Mask, Argmax, and QSA Concatenation.
#pragma once

#include "q4_vk_types.hpp"

namespace yskn_q4_vk {

// Shared internal dispatch helper used by both dense LNORD linear (`q4_vk_linear.cpp`)
// and MoE LNORD (`q4_vk_moe.cpp`) against `shaders/moe/lnord_gemm_k{4,6,8}.comp`.
struct Q4VkLnordGemmPush {
  uint32_t N;
  uint32_t Kc;
  uint32_t T;
  uint32_t K_top;
  uint32_t mode;        // 0 = dense (E=1), 1 = MoE T=1 direct, 2 = MoE grouped
  uint32_t is_w2;       // 1 = multiply by ew[pair] & index qx by pair
  uint32_t add_flag;    // 1 = add into out_y (mode 0)
  uint32_t lut_stride;  // uint16 stride per expert (0 = shared)
};

const yskn_vk::rt::Pipeline& q4_vk_lnord_gemm_pipeline(yskn_vk::rt::PipelineSet& ps, int K);

}  // namespace yskn_q4_vk
