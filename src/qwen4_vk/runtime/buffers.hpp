// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
//
// Qwen4 Vulkan runtime: buffers, descriptor views, linear suballocation with accurate byte tracking.
#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "context.hpp"

namespace yskn_vk::rt {

struct View;
struct Slice;

// One VkBuffer with its own VkDeviceMemory. Host-visible kinds stay mapped for their whole life.
class Buffer {
 public:
  Buffer(Context& ctx, VkDeviceSize size, VkBufferUsageFlags usage, MemKind kind, const char* what = "buffer");
  ~Buffer();
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;

  VkBuffer handle() const { return buffer_; }
  VkDeviceSize size() const { return size_; }
  VkDeviceSize alloc_bytes() const { return alloc_bytes_; }
  MemKind kind() const { return kind_; }
  bool is_coherent() const { return coherent_; }
  void* map() const { return mapped_; }
  void flush(VkDeviceSize offset, VkDeviceSize bytes) const;       // no-op on coherent memory
  void invalidate(VkDeviceSize offset, VkDeviceSize bytes) const;  // no-op on coherent memory

  Slice full_slice();
  View full_view() const;

 private:
  void sync_range(bool invalidate, VkDeviceSize offset, VkDeviceSize bytes) const;
  Context& ctx_;
  VkBuffer buffer_ = VK_NULL_HANDLE;
  VkDeviceMemory memory_ = VK_NULL_HANDLE;
  VkDeviceSize size_ = 0;
  VkDeviceSize alloc_bytes_ = 0;
  MemKind kind_;
  bool coherent_ = true;
  void* mapped_ = nullptr;
};

// What is bound to one descriptor: a byte range of one VkBuffer.
struct View {
  VkBuffer buffer = VK_NULL_HANDLE;
  VkDeviceSize offset = 0;
  VkDeviceSize range = 0;
  bool valid() const { return buffer != VK_NULL_HANDLE && range > 0; }
};

// A byte range of a Buffer owned elsewhere (an Arena page or a stand-alone buffer).
struct Slice {
  Buffer* buffer = nullptr;
  VkDeviceSize offset = 0;
  VkDeviceSize size = 0;

  bool valid() const { return buffer != nullptr && size > 0; }
  explicit operator bool() const { return valid(); }

  View view() const { return View{buffer->handle(), offset, size}; }
  View sub_view(VkDeviceSize off, VkDeviceSize bytes) const {
    return View{buffer->handle(), offset + off, bytes};
  }
  Slice sub(VkDeviceSize off, VkDeviceSize bytes) const { return Slice{buffer, offset + off, bytes}; }
  void* mapped() const {
    return (buffer && buffer->map()) ? static_cast<uint8_t*>(buffer->map()) + offset : nullptr;
  }
};

inline Slice Buffer::full_slice() { return Slice{this, 0, size_}; }
inline View Buffer::full_view() const { return View{buffer_, 0, size_}; }

struct Range {
  VkDeviceSize offset;
  VkDeviceSize size;
};

// Split [offset, offset+bytes) into ranges of at most max_range bytes whose starts are all multiples of align
// (offset itself must be a multiple of align). Pure function.
std::vector<Range> split_range(VkDeviceSize offset, VkDeviceSize bytes, VkDeviceSize max_range, VkDeviceSize align);

// Descriptor views of a slice, split so that none exceeds the device's maxStorageBufferRange.
std::vector<View> split_views(const Context& ctx, const Slice& s, VkDeviceSize align = kViewAlign);

constexpr VkBufferUsageFlags kStorageUsage =
    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;

// Default Arena page sizes (kept safely <= maxStorageBufferRange = 2 GiB - 1 on Honeykrisp).
inline constexpr VkDeviceSize kArenaPage256MiB = 256ull << 20;
inline constexpr VkDeviceSize kArenaPage512MiB = 512ull << 20;

// Suballocator over 256 MiB / 512 MiB pages (larger single allocations get a dedicated page).
// Tracks requested `allocated_bytes()`, logical `reserved_bytes()`, and physical `alloc_bytes()`.
// `reset()` forgets bump allocations and keeps pages; `clear()` releases all VkDeviceMemory.
class Arena {
 public:
  Arena(Context& ctx, VkDeviceSize page_bytes = kArenaPage256MiB, const char* what = "arena",
        MemKind kind = MemKind::Device);
  Slice alloc(VkDeviceSize bytes, VkDeviceSize align = kViewAlign);
  void reset();
  void clear();

  size_t pages() const { return pages_.size(); }
  VkDeviceSize page_bytes() const { return page_bytes_; }
  VkDeviceSize allocated_bytes() const { return allocated_; }
  VkDeviceSize reserved_bytes() const;
  VkDeviceSize alloc_bytes() const { return alloc_bytes_; }

 private:
  Context& ctx_;
  VkDeviceSize page_bytes_;
  const char* what_;
  MemKind kind_;
  std::vector<std::unique_ptr<Buffer>> pages_;
  std::vector<VkDeviceSize> used_;
  size_t cursor_ = 0;
  VkDeviceSize allocated_ = 0;
  VkDeviceSize alloc_bytes_ = 0;
};

}  // namespace yskn_vk::rt
