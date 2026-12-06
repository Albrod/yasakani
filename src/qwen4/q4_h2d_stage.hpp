// SPDX-License-Identifier: Apache-2.0
// Host-to-device upload helper that avoids CUDA driver stalls on file-backed
// MAP_PRIVATE mmaps when running on integrated unified-memory GPUs (e.g. GB10).
// Delegates to the shared `yskn::core` staging implementation (`../core/h2d_stage.hpp`).
#pragma once

#ifndef YSKN_Q4_H2D_STAGE_CUDA_PROVIDED
#if !defined(YSKN_HIP) && !defined(__HIP_PLATFORM_AMD__) && \
    !defined(__CUDA_RUNTIME_H__) && !defined(__HIP_RUNTIME_H__)
#include <cuda_runtime.h>
#endif
#endif

#include "../core/h2d_stage.hpp"

#include <cstddef>
#include <utility>

namespace yskn_q4 {

static constexpr size_t kQ4H2dStageChunkBytes = yskn::core::kDefaultH2DStageChunkBytes;  // 32 MiB bounded staging slice

using Q4H2dStageMode = yskn::core::H2DStageMode;

/// Parse `YSKN_Q4_H2D_STAGE` (`0`/`off`/`false`/`no`, `1`/`on`/`true`/`yes`, or `auto`).
inline Q4H2dStageMode q4_parse_h2d_stage_env(const char* raw) noexcept {
  return yskn::core::parse_h2d_stage_env(raw);
}

/// Return true if the active CUDA device is integrated (`cudaDevAttrIntegrated != 0`), cached per device ID.
inline bool q4_device_is_integrated() noexcept {
  return yskn::core::device_is_integrated();
}

/// Decide whether H2D uploads should stage through a bounded anonymous heap buffer.
inline bool q4_should_stage_h2d() noexcept {
  return yskn::core::should_stage_h2d();
}

/// Stage `bytes` from `src` to `dst` via a scoped heap buffer of at most `chunk_bytes`, invoking
/// `copy_chunk(chunk_dst, chunk_stage, chunk_len)` per slice and propagating the first error.
template <typename CopyChunkFn>
inline cudaError_t q4_h2d_staged_with(void* dst, const void* src, size_t bytes,
                                      CopyChunkFn&& copy_chunk,
                                      size_t chunk_bytes = kQ4H2dStageChunkBytes) {
  return yskn::core::staged_h2d_with(
      dst, src, bytes, /*use_staging=*/true, chunk_bytes,
      std::forward<CopyChunkFn>(copy_chunk));
}

/// Upload `bytes` from `src` (potentially a MAP_PRIVATE file mmap) to device pointer `dst`.
/// Auto-stages in 32 MiB anonymous heap chunks on integrated unified-memory CUDA GPUs
/// (`cudaDevAttrIntegrated != 0`) or when `YSKN_H2D_STAGE=1` / `YSKN_Q4_H2D_STAGE=1`;
/// discrete GPUs pass through directly.
inline cudaError_t q4_h2d_staged(void* dst, const void* src, size_t bytes,
                                 cudaStream_t stream = nullptr,
                                 size_t chunk_bytes = kQ4H2dStageChunkBytes,
                                 const yskn::core::MappedFile* mf_to_evict = nullptr,
                                 size_t mf_offset = 0) {
  return yskn::core::staged_h2d(dst, src, bytes, stream, mf_to_evict, mf_offset, chunk_bytes);
}

}  // namespace yskn_q4
