// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
//
// AMD HIP version of q4_gpu_barrier (src/qwen4/q4_quant_dev.cuh): the same sense-reversing grid barrier with agent-scope atomics.
__device__ __forceinline__ void q4_gpu_barrier(int32_t* bar_cnt, int32_t* bar_gen, int n_ctas) {
  __syncthreads();
  if (threadIdx.x == 0) {
    const int32_t cur_gen = __hip_atomic_load(bar_gen, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
    __threadfence();
    const int32_t arrived = __hip_atomic_fetch_add(bar_cnt, 1, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1;
    if (arrived == n_ctas) {
      __hip_atomic_store(bar_cnt, 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      __hip_atomic_store(bar_gen, cur_gen + 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    } else {
      while (__hip_atomic_load(bar_gen, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) == cur_gen) __builtin_amdgcn_s_sleep(1);
    }
  }
  __syncthreads();
}
