// SPDX-License-Identifier: Apache-2.0
// Host-to-device upload helper that avoids CUDA driver stalls on file-backed
// MAP_PRIVATE mmaps when running on integrated unified-memory GPUs (e.g. GB10).
#pragma once

#if !defined(YSKN_Q4_H2D_STAGE_CUDA_PROVIDED) && !defined(YSKN_HIP) && \
    !defined(__HIP_PLATFORM_AMD__) && !defined(__CUDA_RUNTIME_H__) && \
    !defined(__HIP_RUNTIME_H__)
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace yskn_q4 {

static constexpr size_t kQ4H2dStageChunkBytes = 32u << 20;  // 32 MiB bounded staging slice

enum class Q4H2dStageMode : int {
  Auto = 0,
  Off = 1,
  On = 2,
};

/// Parse `YSKN_Q4_H2D_STAGE` (`0`/`off`/`false`/`no`, `1`/`on`/`true`/`yes`, or `auto`).
inline Q4H2dStageMode q4_parse_h2d_stage_env(const char* raw) {
  if (!raw) return Q4H2dStageMode::Auto;
  const char* b = raw;
  while (*b && std::isspace(static_cast<unsigned char>(*b))) ++b;
  const char* e = b + std::strlen(b);
  while (e > b && std::isspace(static_cast<unsigned char>(e[-1]))) --e;
  const size_t len = static_cast<size_t>(e - b);
  if (len == 0) return Q4H2dStageMode::Auto;

  auto eq_ci = [&](const char* lit) -> bool {
    if (std::strlen(lit) != len) return false;
    for (size_t i = 0; i < len; ++i) {
      if (std::tolower(static_cast<unsigned char>(b[i])) != lit[i]) return false;
    }
    return true;
  };
  if (eq_ci("0") || eq_ci("off") || eq_ci("false") || eq_ci("no")) {
    return Q4H2dStageMode::Off;
  }
  if (eq_ci("1") || eq_ci("on") || eq_ci("true") || eq_ci("yes")) {
    return Q4H2dStageMode::On;
  }
  return Q4H2dStageMode::Auto;
}

/// Return true if the active CUDA device is integrated (`cudaDevAttrIntegrated != 0`), cached per device ID.
inline bool q4_device_is_integrated() {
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
inline bool q4_should_stage_h2d() {
  const Q4H2dStageMode mode = q4_parse_h2d_stage_env(std::getenv("YSKN_Q4_H2D_STAGE"));
  if (mode == Q4H2dStageMode::On) return true;
  if (mode == Q4H2dStageMode::Off) return false;
  return q4_device_is_integrated();
}

/// Stage `bytes` from `src` to `dst` via a scoped heap buffer of at most `chunk_bytes`, invoking
/// `copy_chunk(chunk_dst, chunk_stage, chunk_len)` per slice and propagating the first error.
template <typename CopyChunkFn>
inline cudaError_t q4_h2d_staged_with(void* dst, const void* src, size_t bytes,
                                      CopyChunkFn&& copy_chunk,
                                      size_t chunk_bytes = kQ4H2dStageChunkBytes) {
  if (bytes == 0) return cudaSuccess;
  if (!dst || !src) return cudaErrorInvalidValue;
  const size_t step = (chunk_bytes > 0) ? chunk_bytes : kQ4H2dStageChunkBytes;
  std::vector<uint8_t> stage(std::min(bytes, step));
  auto* d = static_cast<uint8_t*>(dst);
  const auto* s = static_cast<const uint8_t*>(src);
  size_t off = 0;
  while (off < bytes) {
    const size_t n = std::min(step, bytes - off);
    std::memcpy(stage.data(), s + off, n);
    const cudaError_t ce = copy_chunk(d + off, stage.data(), n);
    if (ce != cudaSuccess) return ce;
    off += n;
  }
  return cudaSuccess;
}

/// Upload `bytes` from `src` (potentially a MAP_PRIVATE file mmap) to device pointer `dst`.
/// Auto-stages in 32 MiB anonymous heap chunks on integrated unified-memory CUDA GPUs
/// (`cudaDevAttrIntegrated != 0`) or when `YSKN_Q4_H2D_STAGE=1`; discrete GPUs pass through directly.
inline cudaError_t q4_h2d_staged(void* dst, const void* src, size_t bytes,
                                 cudaStream_t stream = nullptr,
                                 size_t chunk_bytes = kQ4H2dStageChunkBytes) {
  if (bytes == 0) return cudaSuccess;
  if (!dst || !src) return cudaErrorInvalidValue;
  if (!q4_should_stage_h2d()) {
    return stream
        ? cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream)
        : cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice);
  }
  return q4_h2d_staged_with(
      dst, src, bytes,
      [stream](void* cdst, const void* csrc, size_t n) -> cudaError_t {
        if (!stream) {
          return cudaMemcpy(cdst, csrc, n, cudaMemcpyHostToDevice);
        }
        const cudaError_t ce = cudaMemcpyAsync(cdst, csrc, n, cudaMemcpyHostToDevice, stream);
        if (ce != cudaSuccess) return ce;
        return cudaStreamSynchronize(stream);
      },
      chunk_bytes);
}

}  // namespace yskn_q4
