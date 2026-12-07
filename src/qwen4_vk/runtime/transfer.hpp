// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
//
// Qwen4 Vulkan runtime: bounded host<->device copies and fills.
#pragma once

#include "pipelines.hpp"

namespace yskn_vk::rt {

// Moves data through two fixed host-visible staging buffers (one for each direction), so uploading a 18 GiB
// container needs staging_bytes of host-visible staging, not 18 GiB. Every call returns after completion.
class Transfer {
 public:
  explicit Transfer(Context& ctx, VkDeviceSize staging_bytes = 64ull << 20);
  void upload(const Slice& dst, const void* src, VkDeviceSize bytes);
  void download(const Slice& src, void* dst, VkDeviceSize bytes);
  void fill(const Slice& dst, uint32_t value);
  VkDeviceSize staging_bytes() const { return staging_bytes_; }
  uint64_t chunks() const { return chunks_; }

 private:
  VkDeviceSize staging_bytes_;
  Buffer upload_;
  Buffer readback_;
  CommandBatch batch_;
  uint64_t chunks_ = 0;
};

}  // namespace yskn_vk::rt
