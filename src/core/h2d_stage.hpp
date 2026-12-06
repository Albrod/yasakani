// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
// Bounded host-to-device staging helper for file-backed mmaps on integrated unified-memory GPUs.
#pragma once

#if !defined(YSKN_Q4_H2D_STAGE_CUDA_PROVIDED) && !defined(YSKN_H2D_STAGE_CUDA_PROVIDED) && \
    !defined(YSKN_HIP) && !defined(__HIP_PLATFORM_AMD__) && \
    !defined(__CUDA_RUNTIME_H__) && !defined(__HIP_RUNTIME_H__)
#include <cuda_runtime.h>
#endif

#include "mapped_file.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace yskn::core {

static constexpr size_t kDefaultH2DStageChunkBytes = 32ull << 20;  // 32 MiB default staging slice
static constexpr size_t kMinH2DStageChunkBytes     =  4ull << 20;  //  4 MiB floor
static constexpr size_t kMaxH2DStageChunkBytes     = 128ull << 20; // 128 MiB cap

enum class H2DStageMode : int {
  Auto = 0,
  Off  = 1,
  On   = 2,
};

struct H2DStageConfig {
  size_t chunk_bytes = kDefaultH2DStageChunkBytes;
  bool force_mode_set = false;
  bool force_enable = false;
};

struct NoopChunkDone {
  void operator()(size_t /*offset*/, size_t /*bytes*/) const noexcept {}
};

/// Parse `YSKN_H2D_STAGE` / legacy `YSKN_Q4_H2D_STAGE` (`0`/`off`/`false`/`no`, `1`/`on`/`true`/`yes`, or `auto`).
inline H2DStageMode parse_h2d_stage_env(const char* raw) noexcept {
  if (!raw) return H2DStageMode::Auto;
  const char* b = raw;
  while (*b && std::isspace(static_cast<unsigned char>(*b))) ++b;
  const char* e = b + std::strlen(b);
  while (e > b && std::isspace(static_cast<unsigned char>(e[-1]))) --e;
  const size_t len = static_cast<size_t>(e - b);
  if (len == 0) return H2DStageMode::Auto;

  auto eq_ci = [&](const char* lit) -> bool {
    if (std::strlen(lit) != len) return false;
    for (size_t i = 0; i < len; ++i) {
      if (std::tolower(static_cast<unsigned char>(b[i])) != lit[i]) return false;
    }
    return true;
  };
  if (eq_ci("0") || eq_ci("off") || eq_ci("false") || eq_ci("no")) {
    return H2DStageMode::Off;
  }
  if (eq_ci("1") || eq_ci("on") || eq_ci("true") || eq_ci("yes")) {
    return H2DStageMode::On;
  }
  return H2DStageMode::Auto;
}

/// Read staging chunk size from `YSKN_H2D_STAGE_MIB` (clamped to 4..128 MiB, default 32 MiB).
inline size_t parse_h2d_stage_chunk_bytes() noexcept {
  const char* raw = std::getenv("YSKN_H2D_STAGE_MIB");
  if (!raw || !raw[0]) return kDefaultH2DStageChunkBytes;
  char* end = nullptr;
  const long long mib = std::strtoll(raw, &end, 10);
  if (end == raw || mib <= 0) return kDefaultH2DStageChunkBytes;
  const size_t bytes = static_cast<size_t>(mib) << 20;
  return std::min(std::max(bytes, kMinH2DStageChunkBytes), kMaxH2DStageChunkBytes);
}

/// Read effective H2D staging configuration from `YSKN_H2D_STAGE` (falling back to legacy `YSKN_Q4_H2D_STAGE`).
inline H2DStageConfig read_h2d_stage_config() noexcept {
  H2DStageConfig cfg;
  cfg.chunk_bytes = parse_h2d_stage_chunk_bytes();
  const char* raw = std::getenv("YSKN_H2D_STAGE");
  H2DStageMode mode = H2DStageMode::Auto;
  if (raw && raw[0]) {
    mode = parse_h2d_stage_env(raw);
  } else {
    mode = parse_h2d_stage_env(std::getenv("YSKN_Q4_H2D_STAGE"));
  }
  if (mode == H2DStageMode::On) {
    cfg.force_mode_set = true;
    cfg.force_enable = true;
  } else if (mode == H2DStageMode::Off) {
    cfg.force_mode_set = true;
    cfg.force_enable = false;
  }
  return cfg;
}

/// Return true if the active CUDA device is integrated (`cudaDevAttrIntegrated != 0`), cached per device ID.
inline bool device_is_integrated() noexcept {
#if defined(YSKN_HIP) || defined(__HIP_PLATFORM_AMD__)
  return false;
#else
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  constexpr int kMaxCachedDevices = 64;
  // 0 = uncached, 1 = discrete (Integrated == 0), 2 = integrated (Integrated != 0).
  static std::atomic<int8_t> integrated_cache[kMaxCachedDevices]{};
  if (dev >= 0 && dev < kMaxCachedDevices) {
    const int8_t cached = integrated_cache[dev].load(std::memory_order_acquire);
    if (cached != 0) return cached == 2;
  }
  int integrated = 0;
  const cudaError_t ce = cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, dev);
  if (ce != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  const int8_t state = (integrated != 0) ? int8_t(2) : int8_t(1);
  if (dev >= 0 && dev < kMaxCachedDevices) {
    integrated_cache[dev].store(state, std::memory_order_release);
  }
  return integrated != 0;
#endif
}

/// Decide whether H2D uploads should stage through a bounded anonymous heap buffer.
inline bool should_stage_h2d() noexcept {
  const H2DStageConfig cfg = read_h2d_stage_config();
  if (cfg.force_mode_set) return cfg.force_enable;
  return device_is_integrated();
}

/// Upload `bytes` from `src_host` to `dst_dev` via `copy_fn(chunk_dst, chunk_src, chunk_len)`.
/// When `use_staging` is true, copies each `chunk_bytes` slice through an anonymous heap buffer,
/// invokes `copy_fn`, propagates the first error immediately, and invokes `on_done(offset, chunk_len)`
/// after each successful chunk (e.g. for `MappedFile::release_file_pages`).
template <class CopyFn, class OnChunkDoneFn = NoopChunkDone>
inline cudaError_t staged_h2d_with(
    void* dst_dev, const void* src_host, size_t bytes,
    bool use_staging, size_t chunk_bytes,
    CopyFn&& copy_fn, OnChunkDoneFn&& on_done = {}) {
  if (bytes == 0) return cudaSuccess;
  if (!dst_dev || !src_host) return cudaErrorInvalidValue;
  if (!use_staging) {
    const cudaError_t ce = copy_fn(dst_dev, src_host, bytes);
    if (ce == cudaSuccess) on_done(static_cast<size_t>(0), bytes);
    return ce;
  }
  const size_t step = (chunk_bytes > 0) ? chunk_bytes : kDefaultH2DStageChunkBytes;
  std::vector<uint8_t> stage(std::min(bytes, step));
  auto* d = static_cast<uint8_t*>(dst_dev);
  const auto* s = static_cast<const uint8_t*>(src_host);
  size_t off = 0;
  while (off < bytes) {
    const size_t n = std::min(step, bytes - off);
    std::memcpy(stage.data(), s + off, n);
    const cudaError_t ce = copy_fn(d + off, stage.data(), n);
    if (ce != cudaSuccess) return ce;
    on_done(off, n);
    off += n;
  }
  return cudaSuccess;
}

/// Convenience H2D upload with automatic integrated-GPU detection, env override, and optional page eviction.
inline cudaError_t staged_h2d(
    void* dst_dev, const void* src_host, size_t bytes,
    cudaStream_t stream = nullptr,
    const MappedFile* mf_to_evict = nullptr,
    size_t mf_offset = 0,
    size_t chunk_bytes = 0) {
  if (bytes == 0) return cudaSuccess;
  if (!dst_dev || !src_host) return cudaErrorInvalidValue;
  const bool use_staging = should_stage_h2d();
  const size_t eff_chunk = (chunk_bytes > 0) ? chunk_bytes : parse_h2d_stage_chunk_bytes();
  auto copy_chunk = [stream, use_staging](void* cdst, const void* csrc, size_t n) -> cudaError_t {
    if (!stream) {
      return cudaMemcpy(cdst, csrc, n, cudaMemcpyHostToDevice);
    }
    const cudaError_t ce = cudaMemcpyAsync(cdst, csrc, n, cudaMemcpyHostToDevice, stream);
    if (ce != cudaSuccess || !use_staging) return ce;
    return cudaStreamSynchronize(stream);
  };
  auto on_done = [mf_to_evict, mf_offset, use_staging, stream](size_t off, size_t n) noexcept {
    // Only evict pages once host memory is no longer in flight on an async DMA transfer.
    if (mf_to_evict && (use_staging || !stream)) {
      mf_to_evict->release_file_pages(mf_offset + off, n);
    }
  };
  return staged_h2d_with(dst_dev, src_host, bytes, use_staging, eff_chunk, copy_chunk, on_done);
}

}  // namespace yskn::core
