// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
//
// Module 1 (`vk-linear-moe`): MoE Router + Top-K, LNORD K=4/6/8 MoE Forward, and Shared Expert.
// Implements `q4_vk_moe_router_topk`, `q4_vk_moe_lnord_forward`, and `q4_vk_shared_expert_add`
// declared in `q4_vk_types.hpp`.
#pragma once

#include "q4_vk_types.hpp"
