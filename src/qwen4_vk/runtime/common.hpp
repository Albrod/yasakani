// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
//
// Qwen4 Vulkan runtime: shared constants, error type, and check macro.
#pragma once

#include <vulkan/vulkan.h>

#include <cstdint>
#include <stdexcept>
#include <string>

namespace yskn_vk::rt {

// Portable Qwen4 compute pipeline ABI limits (Honeykrisp M2 Max & Vulkan 1.3+).
inline constexpr uint32_t kMaxBindings = 32;
inline constexpr uint32_t kMaxPushBytes = 128;
inline constexpr uint64_t kViewAlign = 256;
inline constexpr uint32_t kMaxComputeSharedBytes = 32768;

const char* vk_result_name(VkResult r);

// Thrown for every failed Vulkan call and every violated runtime precondition.
// The C ABI layer catches it at the boundary and maps it to yskn_q4_status + last_error.
class VkError : public std::runtime_error {
 public:
  VkError(const std::string& what, VkResult r)
      : std::runtime_error(what + ": " + vk_result_name(r)), result(r) {}
  explicit VkError(const std::string& msg)
      : std::runtime_error(msg), result(VK_ERROR_UNKNOWN) {}
  VkResult result;
};

#define YV_VK(expr)                                                                     \
  do {                                                                                  \
    const VkResult yv_r_ = (expr);                                                      \
    if (yv_r_ != VK_SUCCESS) {                                                          \
      throw ::yskn_vk::rt::VkError(#expr " at " __FILE__ ":" YV_STR_(__LINE__), yv_r_); \
    }                                                                                   \
  } while (0)
#define YV_STR_(x) YV_STR2_(x)
#define YV_STR2_(x) #x

}  // namespace yskn_vk::rt
