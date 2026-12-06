// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
#pragma once

#include <atomic>
#include <cstdint>

namespace yskn::core {

/// Lock-free cancellation token for chunk-boundary mid-prefill abort across all engines.
/// Zero GPU/CUDA involvement; safe to call `request()` from any host control thread.
struct CancelToken {
  std::atomic<uint32_t> flag{0u};

  void request() noexcept { flag.store(1u, std::memory_order_relaxed); }
  void clear() noexcept { flag.store(0u, std::memory_order_relaxed); }
  bool is_cancelled() const noexcept { return flag.load(std::memory_order_relaxed) != 0u; }

  explicit operator bool() const noexcept { return is_cancelled(); }
};

}  // namespace yskn::core
