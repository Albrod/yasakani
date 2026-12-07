// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
//
// Module 1 (`vk-linear-moe`): YQK4 Container Loader, Arena Allocation & State Reset.
// Implements `q4_vk_load_model`, `q4_vk_alloc_scratch`, `q4_vk_alloc_verify_buffers`,
// `q4_vk_get_lnord_sign`, and `q4_vk_reset_model_states` declared in `q4_vk_types.hpp`.
#pragma once

#include "q4_vk_types.hpp"

namespace yskn_q4_vk {

// Helper: compute exact total Vulkan device memory bytes across all arenas owned by `m`.
uint64_t q4_vk_model_arena_bytes(const Q4VkModelWeights& m) noexcept;

}  // namespace yskn_q4_vk
