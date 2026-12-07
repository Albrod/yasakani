// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
//
// Native Vulkan Open-Channel Pure-Recurrence Loop Adapter (`Looped-Qwen4-35B-A3B`) + `LoopCD-Hidden`.
// Class `Q4VkLoopEngine` is declared in frozen `q4_vk_types.hpp`; `q4_loop_parse_host` is declared
// in `src/qwen4/q4_loop.hpp` (`YSKN_Q4_LOOP_HOST_ONLY`) and defined in `q4_vk_loop.cpp`.
#pragma once

#include <string>

#include "q4_vk_types.hpp"

namespace yskn_q4_vk {

// Resolve optional loop adapter checkpoint path from `YSKN_Q4_LOOP_ADAPTER` or `YSKN_LOOP_ADAPTER`.
std::string q4_vk_loop_env_adapter_path();

}  // namespace yskn_q4_vk
