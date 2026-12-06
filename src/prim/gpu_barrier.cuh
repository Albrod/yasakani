// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

#if !defined(__HIP_PLATFORM_AMD__) && !defined(YSKN_HIP) && \
    !defined(YSKN_FORCE_SM70_PATH) && !defined(YSKN_FORCE_AMD_SIM_PATH) && \
    defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
#  define YSKN_PRIM_HAS_SM90_PDL 1
#else
#  define YSKN_PRIM_HAS_SM90_PDL 0
#endif

namespace yskn::prim {

// ============================================================================
// 1. Hopper/Blackwell Programmatic Dependent Launch (PDL)
//    Compiles to empty inline functions on sm_70/86/89, HIP, and sim builds.
// ============================================================================

#if defined(__CUDACC__) || defined(__HIPCC__)

__device__ __forceinline__ void pdl_wait() noexcept {
#if YSKN_PRIM_HAS_SM90_PDL
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_launch_dependents() noexcept {
#if YSKN_PRIM_HAS_SM90_PDL
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_trigger() noexcept {
  pdl_launch_dependents();
}

/// Launch `fn` with CUDA 12+ Programmatic Stream Serialization attribute when `use_pdl` is true.
template <typename KernelFn, typename... Args>
inline cudaError_t launch_with_pdl(bool use_pdl, dim3 grid, dim3 block, size_t smem,
                                   cudaStream_t stream, KernelFn fn, Args... args) {
#if defined(__HIP_PLATFORM_AMD__) || defined(YSKN_HIP) || \
    defined(YSKN_FORCE_SM70_PATH) || defined(YSKN_FORCE_AMD_SIM_PATH)
  (void)use_pdl;
  fn<<<grid, block, smem, stream>>>(args...);
  return cudaGetLastError();
#else
  if (!use_pdl) {
    fn<<<grid, block, smem, stream>>>(args...);
    return cudaGetLastError();
  }
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  return cudaLaunchKernelEx(&cfg, fn, args...);
#endif
}

#endif  // defined(__CUDACC__) || defined(__HIPCC__)

// ============================================================================
// 2. Sense-Reversing GPU-Scope Grid Barrier (CUDA-Graph Safe, Volta/HIP Safe)
// ============================================================================

/// Cache-line-isolated barrier state (zero-initialized once before first launch;
/// auto-resets count per generation for infinite CUDA-Graph replays without host memset).
struct alignas(128) GridBarrierState {
  int32_t count;
  uint8_t pad0[124];
  int32_t gen;
  uint8_t pad1[124];
};

struct GridBarrier {
  int32_t* count = nullptr;
  int32_t* gen = nullptr;

  GridBarrier() = default;
  __host__ __device__ GridBarrier(int32_t* bar_cnt, int32_t* bar_gen) noexcept
      : count(bar_cnt), gen(bar_gen) {}
  __host__ __device__ explicit GridBarrier(GridBarrierState* state) noexcept
      : count(state ? &state->count : nullptr), gen(state ? &state->gen : nullptr) {}

#if defined(__CUDACC__) || defined(__HIPCC__)
  /// Synchronize `n_ctas` resident thread blocks across the GPU.
  /// Requires `n_ctas <= max_resident_ctas` to avoid forward-progress deadlock.
  static __device__ __forceinline__ void arrive_and_wait(
      int32_t* bar_cnt, int32_t* bar_gen, int n_ctas) noexcept {
    __syncthreads();
    if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0) {
#if defined(__HIP_PLATFORM_AMD__) || defined(YSKN_HIP)
      const int32_t cur_gen = __hip_atomic_load(bar_gen, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
      __threadfence();
      const int32_t arrived =
          __hip_atomic_fetch_add(bar_cnt, 1, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1;
      if (arrived == n_ctas) {
        __hip_atomic_store(bar_cnt, 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __hip_atomic_store(bar_gen, cur_gen + 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
      } else {
        while (__hip_atomic_load(bar_gen, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) == cur_gen) {
#  if defined(__HIP_DEVICE_COMPILE__)
          __builtin_amdgcn_s_sleep(1);
#  endif
        }
      }
#elif !defined(YSKN_FORCE_AMD_SIM_PATH) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
      int32_t cur_gen = 0;
      asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(cur_gen) : "l"(bar_gen));
      asm volatile("fence.acq_rel.gpu;" ::: "memory");
      const int32_t arrived = atomicAdd(bar_cnt, 1) + 1;
      if (arrived == n_ctas) {
        *bar_cnt = 0;
        asm volatile("st.release.gpu.global.s32 [%0], %1;" :: "l"(bar_gen), "r"(cur_gen + 1) : "memory");
      } else {
        int32_t g = cur_gen;
        do {
          asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(g) : "l"(bar_gen));
        } while (g == cur_gen);
      }
#else
      const int32_t cur_gen = atomicAdd(bar_gen, 0);
      __threadfence();
      const int32_t arrived = atomicAdd(bar_cnt, 1) + 1;
      if (arrived == n_ctas) {
        atomicExch(bar_cnt, 0);
        __threadfence();
        atomicExch(bar_gen, cur_gen + 1);
      } else {
        while (atomicAdd(bar_gen, 0) == cur_gen) {}
      }
      __threadfence();
#endif
    }
    __syncthreads();
  }

  __device__ __forceinline__ void wait(int n_ctas) const noexcept {
    arrive_and_wait(count, gen, n_ctas);
  }
#endif
};

// ============================================================================
// 3. Split-K Arrival Barrier (Non-Blocking Last-CTA Reduction Trigger)
// ============================================================================

struct SplitKBarrier {
  int32_t* counter = nullptr;

  SplitKBarrier() = default;
  __host__ __device__ explicit SplitKBarrier(int32_t* arrival_counter) noexcept
      : counter(arrival_counter) {}

#if defined(__CUDACC__) || defined(__HIPCC__)
  /// Called by thread 0 after writing its CTA's split-K partial results.
  /// Guarantees global visibility of all prior stores before incrementing `*cnt`.
  /// Returns true on the last arriving CTA (`arrived == n_splits`), and auto-resets `*cnt = 0`
  /// for CUDA-Graph replay safety.
  static __device__ __forceinline__ bool arrive_leader(int32_t* cnt, int n_splits) noexcept {
#if defined(__HIP_PLATFORM_AMD__) || defined(YSKN_HIP)
    __threadfence();
    const int32_t arrived =
        __hip_atomic_fetch_add(cnt, 1, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1;
    if (arrived == n_splits) {
      __hip_atomic_store(cnt, 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      __threadfence();
      return true;
    }
    return false;
#else
    __threadfence();
    const int32_t arrived = atomicAdd(cnt, 1) + 1;
    if (arrived == n_splits) {
      atomicExch(cnt, 0);
      __threadfence();
      return true;
    }
    return false;
#endif
  }

  /// Block-wide Split-K arrival: synchronizes the CTA, has thread 0 arrive at `cnt`,
  /// and broadcasts `is_last` to every thread in the CTA via `s_last_flag`.
  static __device__ __forceinline__ bool arrive_block(
      int32_t* cnt, int n_splits, int* s_last_flag) noexcept {
    __syncthreads();
    if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0) {
      *s_last_flag = arrive_leader(cnt, n_splits) ? 1 : 0;
    }
    __syncthreads();
    return (*s_last_flag != 0);
  }

  __device__ __forceinline__ bool arrive_block(int n_splits, int* s_last_flag) const noexcept {
    return arrive_block(counter, n_splits, s_last_flag);
  }
#endif
};

}  // namespace yskn::prim
