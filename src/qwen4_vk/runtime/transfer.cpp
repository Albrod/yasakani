// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
#include "transfer.hpp"

#include <algorithm>
#include <cstring>

namespace yskn_vk::rt {

Transfer::Transfer(Context& ctx, VkDeviceSize staging_bytes)
    : staging_bytes_(staging_bytes),
      upload_(ctx, staging_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, MemKind::Upload, "upload staging"),
      readback_(ctx, staging_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, MemKind::Readback, "readback staging"),
      batch_(ctx) {
  if (staging_bytes % 4 != 0) throw VkError("staging size must be a multiple of 4");
}

void Transfer::upload(const Slice& dst, const void* src, VkDeviceSize bytes) {
  if (bytes == 0) return;
  if (bytes > dst.size) throw VkError("upload: more bytes than the destination slice holds");
  const auto* p = static_cast<const unsigned char*>(src);
  for (VkDeviceSize done = 0; done < bytes;) {
    const VkDeviceSize n = std::min(staging_bytes_, bytes - done);
    std::memcpy(upload_.map(), p + done, n);
    upload_.flush(0, n);
    batch_.begin();
    batch_.copy(Slice{&upload_, 0, n}, dst.sub(done, n), n);
    batch_.submit_and_wait();
    execution_counters().uploads++;
    execution_counters().upload_bytes += n;
    chunks_++;
    done += n;
  }
}

void Transfer::download(const Slice& src, void* dst, VkDeviceSize bytes) {
  if (bytes == 0) return;
  if (bytes > src.size) throw VkError("download: more bytes than the source slice holds");
  auto* p = static_cast<unsigned char*>(dst);
  for (VkDeviceSize done = 0; done < bytes;) {
    const VkDeviceSize n = std::min(staging_bytes_, bytes - done);
    batch_.begin();
    batch_.copy(src.sub(done, n), Slice{&readback_, 0, n}, n);
    batch_.barrier_transfer_to_host();
    batch_.submit_and_wait();
    readback_.invalidate(0, n);
    std::memcpy(p + done, readback_.map(), n);
    execution_counters().readbacks++;
    execution_counters().readback_bytes += n;
    chunks_++;
    done += n;
  }
}

void Transfer::fill(const Slice& dst, uint32_t value) {
  if (dst.size == 0) return;
  batch_.begin();
  batch_.fill(dst, value);
  batch_.submit_and_wait();
  chunks_++;
}

}  // namespace yskn_vk::rt
