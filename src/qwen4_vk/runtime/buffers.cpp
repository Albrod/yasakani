// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
#include "buffers.hpp"

#include <algorithm>
#include <string>

namespace yskn_vk::rt {

namespace {
VkDeviceSize round_up(VkDeviceSize v, VkDeviceSize a) { return (v + a - 1) / a * a; }
}  // namespace

Buffer::Buffer(Context& ctx, VkDeviceSize size, VkBufferUsageFlags usage, MemKind kind, const char* what)
    : ctx_(ctx), size_(size), kind_(kind) {
  if (size == 0) throw VkError(std::string(what) + ": zero-sized buffer");
  const DeviceCaps& caps = ctx.caps();
  if (size > caps.max_buffer_size) throw VkError(std::string(what) + ": size exceeds maxBufferSize");
  VkBufferCreateInfo bi{};
  bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  bi.size = size;
  bi.usage = usage;
  bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  YV_VK(vkCreateBuffer(ctx.device(), &bi, nullptr, &buffer_));
  try {
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(ctx.device(), buffer_, &req);
    const uint32_t type = ctx.memory_type_for(req.memoryTypeBits, kind);
    if (type == UINT32_MAX) throw VkError(std::string(what) + ": no suitable memory type");
    coherent_ = ctx.memory_type_coherent(type);
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = type;
    const VkResult r = vkAllocateMemory(ctx.device(), &ai, nullptr, &memory_);
    if (r != VK_SUCCESS) {
      throw VkError(std::string(what) + ": vkAllocateMemory of " + std::to_string(req.size) + " bytes", r);
    }
    alloc_bytes_ = req.size;
    ctx_.track_alloc(alloc_bytes_);
    YV_VK(vkBindBufferMemory(ctx.device(), buffer_, memory_, 0));
    if (kind != MemKind::Device) {
      if (!ctx.memory_type_host_visible(type)) {
        throw VkError(std::string(what) + ": host access requested on non host-visible memory");
      }
      YV_VK(vkMapMemory(ctx.device(), memory_, 0, VK_WHOLE_SIZE, 0, &mapped_));
    }
  } catch (...) {
    if (mapped_) {
      vkUnmapMemory(ctx.device(), memory_);
      mapped_ = nullptr;
    }
    if (memory_) {
      if (alloc_bytes_ > 0) {
        ctx_.track_free(alloc_bytes_);
        alloc_bytes_ = 0;
      }
      vkFreeMemory(ctx.device(), memory_, nullptr);
    }
    vkDestroyBuffer(ctx.device(), buffer_, nullptr);
    throw;
  }
}

Buffer::~Buffer() {
  if (mapped_) vkUnmapMemory(ctx_.device(), memory_);
  vkDestroyBuffer(ctx_.device(), buffer_, nullptr);
  vkFreeMemory(ctx_.device(), memory_, nullptr);
  if (alloc_bytes_ > 0) ctx_.track_free(alloc_bytes_);
}

void Buffer::sync_range(bool invalidate, VkDeviceSize offset, VkDeviceSize bytes) const {
  if (!mapped_ || coherent_ || bytes == 0) return;
  const VkDeviceSize atom = std::max<VkDeviceSize>(1, ctx_.caps().non_coherent_atom_size);
  const VkDeviceSize begin = offset / atom * atom;
  const VkDeviceSize end = round_up(offset + bytes, atom);
  VkMappedMemoryRange range{};
  range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
  range.memory = memory_;
  range.offset = begin;
  range.size = end > size_ ? VK_WHOLE_SIZE : end - begin;
  if (invalidate) YV_VK(vkInvalidateMappedMemoryRanges(ctx_.device(), 1, &range));
  else YV_VK(vkFlushMappedMemoryRanges(ctx_.device(), 1, &range));
}

void Buffer::flush(VkDeviceSize offset, VkDeviceSize bytes) const { sync_range(false, offset, bytes); }
void Buffer::invalidate(VkDeviceSize offset, VkDeviceSize bytes) const { sync_range(true, offset, bytes); }

std::vector<Range> split_range(VkDeviceSize offset, VkDeviceSize bytes, VkDeviceSize max_range, VkDeviceSize align) {
  if (align == 0 || max_range < align) throw VkError("split_range: max_range smaller than the alignment");
  if (offset % align != 0) throw VkError("split_range: offset is not aligned");
  const VkDeviceSize step = max_range / align * align;
  std::vector<Range> out;
  for (VkDeviceSize done = 0; done < bytes;) {
    const VkDeviceSize n = std::min(step, bytes - done);
    out.push_back(Range{offset + done, n});
    done += n;
  }
  return out;
}

std::vector<View> split_views(const Context& ctx, const Slice& s, VkDeviceSize align) {
  align = std::max<VkDeviceSize>(align, ctx.caps().min_storage_buffer_offset_alignment);
  std::vector<View> views;
  for (const Range& r : split_range(s.offset, s.size, ctx.caps().max_storage_buffer_range, align)) {
    views.push_back(View{s.buffer->handle(), r.offset, r.size});
  }
  return views;
}

Arena::Arena(Context& ctx, VkDeviceSize page_bytes, const char* what, MemKind kind)
    : ctx_(ctx), page_bytes_(page_bytes), what_(what), kind_(kind) {
  if (page_bytes == 0) throw VkError("arena: zero page size");
  const VkDeviceSize max_page = std::min(ctx.caps().max_buffer_size, ctx.caps().max_memory_allocation_size);
  if (max_page > 0 && page_bytes_ > max_page) {
    page_bytes_ = max_page;
  }
}

Slice Arena::alloc(VkDeviceSize bytes, VkDeviceSize align) {
  if (bytes == 0) throw VkError(std::string(what_) + ": zero-sized allocation");
  align = std::max<VkDeviceSize>(align, ctx_.caps().min_storage_buffer_offset_alignment);
  for (; cursor_ < pages_.size(); cursor_++) {
    const VkDeviceSize start = round_up(used_[cursor_], align);
    if (start + bytes <= pages_[cursor_]->size()) {
      used_[cursor_] = start + bytes;
      allocated_ += bytes;
      return Slice{pages_[cursor_].get(), start, bytes};
    }
  }
  const VkDeviceSize size = std::max(page_bytes_, round_up(bytes, align));
  auto buf = std::make_unique<Buffer>(ctx_, size, kStorageUsage, kind_, what_);
  alloc_bytes_ += buf->alloc_bytes();
  pages_.push_back(std::move(buf));
  used_.push_back(bytes);
  cursor_ = pages_.size() - 1;
  allocated_ += bytes;
  return Slice{pages_.back().get(), 0, bytes};
}

void Arena::reset() {
  std::fill(used_.begin(), used_.end(), VkDeviceSize{0});
  cursor_ = 0;
  allocated_ = 0;
}

void Arena::clear() {
  pages_.clear();
  used_.clear();
  cursor_ = 0;
  allocated_ = 0;
  alloc_bytes_ = 0;
}

VkDeviceSize Arena::reserved_bytes() const {
  VkDeviceSize n = 0;
  for (const auto& p : pages_) n += p->size();
  return n;
}

}  // namespace yskn_vk::rt
