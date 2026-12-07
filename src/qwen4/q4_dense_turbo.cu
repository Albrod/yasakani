// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
// ============================================================================
// q4_dense_turbo.cu — Ultra-Fast Dense GEMV, 1-Kernel Fused HC_combine_norm,
//                     1-Kernel Ultra-Fused HC_pre (384-thr 12-warp/CTA), and
//                     1020-CTA LM Head + Argmax tuned for RTX 5090 (sm_120a)
//   - Zero compiler warnings, zero register spills across ALL kernels
//   - Coherent L1-cached `ld.global.ca` for post-PDL-wait activation loads
//   - `ld.global.L1::no_allocate.L2::256B` for streaming 1-use weights
//   - `ld.global.cg` strictly for cross-barrier L2 scratch & Stage-2 Argmax
// ============================================================================
#include "q4_dense_turbo.cuh"
#include <cuda_fp16.h>
#ifndef Q4_IS_HIP
#if defined(__HIP_PLATFORM_AMD__) || defined(YSKN_HIP) || defined(__HIPCC__)
#define Q4_IS_HIP 1
#else
#define Q4_IS_HIP 0
#endif
#endif
#ifndef Q4_NO_PTX
#if Q4_IS_HIP || defined(YSKN_FORCE_AMD_SIM_PATH)
#define Q4_NO_PTX 1
#else
#define Q4_NO_PTX 0
#endif
#endif
#ifndef Q4_PORTABLE_BF16
#if Q4_IS_HIP || defined(YSKN_FORCE_SM70_PATH) || defined(YSKN_FORCE_AMD_SIM_PATH) || \
    (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800))
#define Q4_PORTABLE_BF16 1
#else
#define Q4_PORTABLE_BF16 0
#endif
#endif
#ifndef Q4_HAS_SM80
#if !Q4_NO_PTX && !defined(YSKN_FORCE_SM70_PATH) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
#define Q4_HAS_SM80 1
#else
#define Q4_HAS_SM80 0
#endif
#endif
#ifndef Q4_HAS_SM90
#if !Q4_NO_PTX && !defined(YSKN_FORCE_SM70_PATH) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
#define Q4_HAS_SM90 1
#else
#define Q4_HAS_SM90 0
#endif
#endif
#ifndef Q4_HAS_SM120
#if !Q4_NO_PTX && !defined(YSKN_FORCE_SM70_PATH) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
#define Q4_HAS_SM120 1
#else
#define Q4_HAS_SM120 0
#endif
#endif
#if !Q4_IS_HIP
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#endif
#include "q4_quant_dev.cuh"
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace yskn_q4 {

// ============================================================================
// Workspace Management
// ============================================================================
cudaError_t Q4DenseTurboWorkspace::allocate(int max_tokens) {
  free_all();
  max_T = std::max(1, max_tokens);
  auto alloc = [](auto** p, size_t bytes) -> cudaError_t {
    return cudaMalloc(reinterpret_cast<void**>(p), std::max<size_t>(bytes, 256));
  };
  cudaError_t e = cudaSuccess;
  if ((e = alloc(&d_bar,           static_cast<size_t>(kBarSlots) * kBarStride * sizeof(uint32_t))) != cudaSuccess) goto fail;
  if ((e = alloc(&d_ss_slots,      16 * sizeof(float))) != cudaSuccess) goto fail;
  if ((e = alloc(&d_lo_part_slots, 4 * 260 * sizeof(float))) != cudaSuccess) goto fail;
  if ((e = alloc(&d_hc_lo,         static_cast<size_t>(max_T) * 256 * sizeof(float))) != cudaSuccess) goto fail;
  if ((e = alloc(&d_hc_lo_h,       static_cast<size_t>(max_T) * 256 * sizeof(__half))) != cudaSuccess) goto fail;
  if ((e = alloc(&d_hc_lo_qx,      static_cast<size_t>(max_T) * 64 * sizeof(int32_t))) != cudaSuccess) goto fail;
  if ((e = alloc(&d_hc_lo_xsc,     static_cast<size_t>(max_T) * 8 * sizeof(float))) != cudaSuccess) goto fail;
  if ((e = alloc(&d_hc_lo_part16,  (4ull * 2048 + 16ull * 8 * 256) * sizeof(float))) != cudaSuccess) goto fail;
  if ((e = alloc(&d_qx_tmp,        static_cast<size_t>(max_T) * 2048 * sizeof(int32_t))) != cudaSuccess) goto fail;
  if ((e = alloc(&d_xsc_tmp,       static_cast<size_t>(max_T) * 256 * sizeof(float))) != cudaSuccess) goto fail;
  if ((e = alloc(&d_lno_qx,        static_cast<size_t>(max_T) * 8192 * sizeof(int8_t))) != cudaSuccess) goto fail;
  if ((e = alloc(&d_lno_alpha,     static_cast<size_t>(max_T) * 16 * sizeof(float))) != cudaSuccess) goto fail;
  if ((e = alloc(&d_y_tmp,         static_cast<size_t>(max_T) * 2048 * sizeof(float))) != cudaSuccess) goto fail;
  if ((e = alloc(&d_y_part2,       5ull * static_cast<size_t>(max_T) * 2048 * sizeof(float))) != cudaSuccess) goto fail;
  if ((e = alloc(&d_lm_val,        1024 * sizeof(float))) != cudaSuccess) goto fail;
  if ((e = alloc(&d_lm_idx,        1024 * sizeof(int32_t))) != cudaSuccess) goto fail;

  if ((e = cudaMemset(d_bar, 0, static_cast<size_t>(kBarSlots) * kBarStride * sizeof(uint32_t))) != cudaSuccess) goto fail;
  if ((e = cudaMemset(d_ss_slots, 0, 16 * sizeof(float))) != cudaSuccess) goto fail;
  if ((e = cudaMemset(d_lo_part_slots, 0, 4 * 260 * sizeof(float))) != cudaSuccess) goto fail;
  if ((e = cudaMemset(d_hc_lo_part16, 0, 4 * 2048 * sizeof(float))) != cudaSuccess) goto fail;
  if ((e = cudaStreamSynchronize(nullptr)) != cudaSuccess) goto fail;
  return cudaSuccess;

fail:
  free_all();
  return e;
}

void Q4DenseTurboWorkspace::free_all() {
  auto freep = [](auto*& p) { if (p) { (void)cudaFree(p); p = nullptr; } };
  freep(d_bar); freep(d_ss_slots); freep(d_lo_part_slots);
  freep(d_hc_lo); freep(d_hc_lo_h); freep(d_hc_lo_qx); freep(d_hc_lo_xsc); freep(d_hc_lo_part16);
  freep(d_qx_tmp); freep(d_xsc_tmp);
  freep(d_lno_qx); freep(d_lno_alpha);
  freep(d_y_tmp); freep(d_y_part2); freep(d_lm_val); freep(d_lm_idx);
  max_T = 0;
}

namespace {

int dt_sm_count() {
  static int cached = 0;
  if (cached <= 0) {
    int dev = 0;
    (void)cudaGetDevice(&dev);
    int sms = 0;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms > 0) {
      cached = sms;
    } else {
      cached = 170;
    }
  }
  return cached;
}

bool dt_can_coreside(const void* fn, int threads, int req_ctas, int sm_reserve = 4) {
  const int sms = dt_sm_count();
  const int avail_sms = sms - sm_reserve;
  if (avail_sms <= 0 || req_ctas <= 0) return false;
  int occ = 0;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, fn, threads, 0) != cudaSuccess || occ <= 0) {
    return false;
  }
  return (occ * avail_sms) >= req_ctas;
}

// ============================================================================
// Blackwell sm_120a PTX Primitives
//   - dt_ldl2pf_*:   streaming 1-use weights (L1::no_allocate + L2::evict_first + 256B on sm_90+)
//   - dt_ldl2norm_*: small reused weights like W_inj (L1::no_allocate + normal L2 on sm_90+)
//   - dt_ldca_*:     coherent L1+L2 cached loads (safe after griddepcontrol.wait!)
//   - dt_ldcg_*:     L1-bypass L2 coherent loads (for manual GPU L2 barriers)
// ============================================================================

__device__ __forceinline__ uint4 dt_ldl2norm_u4(const uint4* p) {
#if Q4_HAS_SM90
  uint4 r;
#if defined(YSKN_HIP_RDNA4)
  { const unsigned* _q = reinterpret_cast<const unsigned*>(p); r.x = __builtin_nontemporal_load(_q + 0); r.y = __builtin_nontemporal_load(_q + 1); r.z = __builtin_nontemporal_load(_q + 2); r.w = __builtin_nontemporal_load(_q + 3); }
#else
  asm volatile("ld.global.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
#endif
  return r;
#else
  return __ldg(p);
#endif
}

__device__ __forceinline__ uint4 dt_ldl2pf_u4(const uint4* p) {
#if Q4_HAS_SM90
  uint4 r;
  asm volatile(
      "{\n\t"
      ".reg .b64 p;\n\t"
      "createpolicy.fractional.L2::evict_first.b64 p, 1.0;\n\t"
      "ld.global.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4], p;\n\t"
      "}"
      : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
#else
  return __ldg(p);
#endif
}

__device__ __forceinline__ int4 dt_ldl2pf_i4(const int4* p) {
#if Q4_HAS_SM90
  int4 r;
  asm volatile(
      "{\n\t"
      ".reg .b64 p;\n\t"
      "createpolicy.fractional.L2::evict_first.b64 p, 1.0;\n\t"
      "ld.global.L1::no_allocate.L2::cache_hint.L2::256B.v4.s32 {%0,%1,%2,%3}, [%4], p;\n\t"
      "}"
      : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
#else
  return __ldg(p);
#endif
}

__device__ __forceinline__ uint4 dt_ldca_u4(const uint4* p) {
#if !Q4_NO_PTX
  uint4 r;
#if defined(YSKN_HIP_RDNA4)
  { const unsigned* _q = reinterpret_cast<const unsigned*>(p); r.x = (*(_q + 0)); r.y = (*(_q + 1)); r.z = (*(_q + 2)); r.w = (*(_q + 3)); }
#else
  asm volatile("ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
#endif
  return r;
#else
  return *p;
#endif
}

__device__ __forceinline__ int4 dt_ldca_i4(const int4* p) {
#if !Q4_NO_PTX
  int4 r;
#if defined(YSKN_HIP_RDNA4)
  { const int* _q = reinterpret_cast<const int*>(p); r.x = (*(_q + 0)); r.y = (*(_q + 1)); r.z = (*(_q + 2)); r.w = (*(_q + 3)); }
#else
  asm volatile("ld.global.ca.v4.s32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
#endif
  return r;
#else
  return *p;
#endif
}

__device__ __forceinline__ int32_t dt_ldca_i32(const int32_t* p) {
#if !Q4_NO_PTX
  int32_t r;
#if defined(YSKN_HIP_RDNA4)
  r = (*(reinterpret_cast<const int*>(p)));
#else
  asm volatile("ld.global.ca.s32 %0, [%1];" : "=r"(r) : "l"(p));
#endif
  return r;
#else
  return *p;
#endif
}

__device__ __forceinline__ float4 dt_ldca_f4(const float4* p) {
#if !Q4_NO_PTX
  float4 r;
#if defined(YSKN_HIP_RDNA4)
  { const float* _q = reinterpret_cast<const float*>(p); r.x = (*(_q + 0)); r.y = (*(_q + 1)); r.z = (*(_q + 2)); r.w = (*(_q + 3)); }
#else
  asm volatile("ld.global.ca.v4.f32 {%0,%1,%2,%3}, [%4];"
               : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(p));
#endif
  return r;
#else
  return *p;
#endif
}

__device__ __forceinline__ float dt_ldca_f32(const float* p) {
#if !Q4_NO_PTX
  float r;
#if defined(YSKN_HIP_RDNA4)
  r = (*(reinterpret_cast<const float*>(p)));
#else
  asm volatile("ld.global.ca.f32 %0, [%1];" : "=f"(r) : "l"(p));
#endif
  return r;
#else
  return *p;
#endif
}

__device__ __forceinline__ float dt_ldcg_f32(const float* p) {
#if !Q4_NO_PTX
  float r;
#if defined(YSKN_HIP_RDNA4)
  r = __hip_atomic_load(reinterpret_cast<const float*>(p), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
  asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(r) : "l"(p));
#endif
  return r;
#elif Q4_IS_HIP
  return __hip_atomic_load(const_cast<float*>(p), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
  return __ldcg(p);
#endif
}

__device__ __forceinline__ float4 dt_ldcg_f4(const float4* p) {
#if !Q4_NO_PTX
  float4 r;
#if defined(YSKN_HIP_RDNA4)
  { const float* _q = reinterpret_cast<const float*>(p); r.x = __hip_atomic_load(_q + 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); r.y = __hip_atomic_load(_q + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); r.z = __hip_atomic_load(_q + 2, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); r.w = __hip_atomic_load(_q + 3, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
#else
  asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];"
               : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(p));
#endif
  return r;
#elif Q4_IS_HIP
  const float* fp = reinterpret_cast<const float*>(p);
  return make_float4(
      __hip_atomic_load(const_cast<float*>(fp + 0), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT),
      __hip_atomic_load(const_cast<float*>(fp + 1), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT),
      __hip_atomic_load(const_cast<float*>(fp + 2), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT),
      __hip_atomic_load(const_cast<float*>(fp + 3), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
#else
  return __ldcg(p);
#endif
}

__device__ __forceinline__ int32_t dt_ldcg_i32(const int32_t* p) {
#if !Q4_NO_PTX
  int32_t r;
#if defined(YSKN_HIP_RDNA4)
  r = __hip_atomic_load(reinterpret_cast<const int*>(p), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
  asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(r) : "l"(p));
#endif
  return r;
#elif Q4_IS_HIP
  return __hip_atomic_load(const_cast<int32_t*>(p), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
  return __ldcg(p);
#endif
}

__device__ __forceinline__ void dt_pdl_wait() {
#if Q4_HAS_SM90
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void dt_pdl_trigger() {
#if Q4_HAS_SM90
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ uint32_t dt_ld_acq_u32(const uint32_t* p) {
#if !Q4_NO_PTX
  uint32_t r;
#if defined(YSKN_HIP_RDNA4)
  r = __hip_atomic_load(reinterpret_cast<const unsigned*>(p), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
#else
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(r) : "l"(p) : "memory");
#endif
  return r;
#elif Q4_IS_HIP
  return __hip_atomic_load(const_cast<uint32_t*>(p), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
#else
  uint32_t r = atomicAdd(const_cast<uint32_t*>(p), 0u);
  __threadfence();
  return r;
#endif
}

__device__ __forceinline__ void dt_st_rel_u32(uint32_t* p, uint32_t v) {
#if !Q4_NO_PTX
  asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#elif Q4_IS_HIP
  __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
#else
  __threadfence();
  atomicExch(p, v);
#endif
}

__device__ __forceinline__ void dt_st_rlx_u32(uint32_t* p, uint32_t v) {
#if !Q4_NO_PTX
  asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#elif Q4_IS_HIP
  __hip_atomic_store(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
  atomicExch(p, v);
#endif
}

__device__ __forceinline__ uint32_t dt_atom_acqrel_add_u32(uint32_t* p, uint32_t inc) {
#if !Q4_NO_PTX
  uint32_t prev;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
               : "=r"(prev) : "l"(p), "r"(inc) : "memory");
  return prev;
#elif Q4_IS_HIP
  return __hip_atomic_fetch_add(p, inc, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
#else
  __threadfence();
  uint32_t prev = atomicAdd(p, inc);
  __threadfence();
  return prev;
#endif
}

__device__ __forceinline__ void dt_gpu_barrier(
    uint32_t* bar_cnt, uint32_t* bar_gen, uint32_t cur_gen, int n_ctas) {
  __syncthreads();
  if (threadIdx.x == 0) {
#if !Q4_NO_PTX
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
    const uint32_t arrived = atomicAdd(bar_cnt, 1u) + 1u;
    if (arrived == static_cast<uint32_t>(n_ctas)) {
      atomicExch(bar_cnt, 0u);
      asm volatile("st.release.gpu.global.u32 [%0], %1;"
                   :: "l"(bar_gen), "r"(cur_gen + 1u) : "memory");
    } else {
      uint32_t g;
      do {
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
                     : "=r"(g) : "l"(bar_gen) : "memory");
      } while (g == cur_gen);
    }
#elif Q4_IS_HIP
    const uint32_t arrived =
        __hip_atomic_fetch_add(bar_cnt, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
    if (arrived == static_cast<uint32_t>(n_ctas)) {
      __hip_atomic_store(bar_cnt, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      __hip_atomic_store(bar_gen, cur_gen + 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    } else {
      uint32_t g;
      do {
        g = __hip_atomic_load(bar_gen, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
#if defined(__HIP_DEVICE_COMPILE__)
        if (g == cur_gen) __builtin_amdgcn_s_sleep(1);
#endif
      } while (g == cur_gen);
    }
#else
    __threadfence();
    const uint32_t arrived = atomicAdd(bar_cnt, 1u) + 1u;
    if (arrived == static_cast<uint32_t>(n_ctas)) {
      atomicExch(bar_cnt, 0u);
      dt_st_rel_u32(bar_gen, cur_gen + 1u);
    } else {
      uint32_t g;
      do {
        g = dt_ld_acq_u32(bar_gen);
      } while (g == cur_gen);
    }
#endif
  }
  __syncthreads();
}

template <typename KernelT, typename... Args>
inline cudaError_t dt_launch(
    KernelT kernel, dim3 grid, dim3 block, size_t smem,
    bool use_pdl, cudaStream_t stream, Args... args) {
#if Q4_IS_HIP || defined(YSKN_FORCE_SM70_PATH) || defined(YSKN_FORCE_AMD_SIM_PATH)
  (void)use_pdl;
  kernel<<<grid, block, smem, stream>>>(args...);
  return cudaGetLastError();
#else
  if (!use_pdl) {
    kernel<<<grid, block, smem, stream>>>(args...);
    return cudaGetLastError();
  }
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  return cudaLaunchKernelEx(&cfg, kernel, args...);
#endif
}

// ============================================================================
// Warp Reductions & Quantization Decode / Dot Helpers
// ============================================================================

__device__ __forceinline__ float dt_warp_sum(float v) {
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__device__ __forceinline__ float dt_q8_sum_mask(float v, unsigned mask) {
  v += __shfl_xor_sync(mask, v, 4);
  v += __shfl_xor_sync(mask, v, 2);
  v += __shfl_xor_sync(mask, v, 1);
  return v;
}

__device__ __forceinline__ float dt_warp_max(float v) {
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}

__device__ __forceinline__ __half2 dt_u32_h2(uint32_t u) {
  __half2 h2;
  memcpy(&h2, &u, 4);
  return h2;
}

#if !Q4_HAS_SM120
__device__ __forceinline__ uint16_t dt_e2m1_h16_sw(uint32_t nib) {
  const uint32_t m = nib & 7u;
  const uint32_t mag = (m < 2u) ? (m ? 0x3800u : 0u) : ((m << 9) + 0x3800u);
  return static_cast<uint16_t>(mag | ((nib & 8u) << 12));
}
#endif

#if !Q4_HAS_SM80
__device__ __forceinline__ uint16_t dt_e4m3_h16_sw(uint32_t b) {
  const uint32_t s = (b & 0x80u) << 8;
  const uint32_t em = b & 0x7Fu;
  if (em == 0x7Fu) return static_cast<uint16_t>(s | 0x7E00u);
  if (em >= 0x08u) return static_cast<uint16_t>(s | ((em << 7) + 0x2000u));
  const uint32_t mag = (em == 0u) ? 0u
                     : (em == 1u) ? 0x1800u
                     : (em < 4u)  ? (0x1800u + (em << 9))
                                  : (0x2000u | ((em & 3u) << 8));
  return static_cast<uint16_t>(s | mag);
}
#endif

__device__ __forceinline__ __half2 dt_e2m1x2_h2(uint32_t byte) {
#if Q4_HAS_SM120
  return __half2(__nv_cvt_fp4x2_to_halfraw2(static_cast<uint8_t>(byte), __NV_E2M1));
#else
  return __halves2half2(__ushort_as_half(dt_e2m1_h16_sw(byte)),
                        __ushort_as_half(dt_e2m1_h16_sw(byte >> 4)));
#endif
}

__device__ __forceinline__ __half2 dt_e4m3x2_h2(uint32_t raw2) {
#if Q4_HAS_SM80
  return __half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(raw2), __NV_E4M3));
#else
  return __halves2half2(__ushort_as_half(dt_e4m3_h16_sw(raw2)),
                        __ushort_as_half(dt_e4m3_h16_sw(raw2 >> 8)));
#endif
}

__device__ __forceinline__ float2 dt_e4m3x2_f32x2(uint16_t raw2) {
  return __half22float2(dt_e4m3x2_h2(raw2));
}

__device__ __forceinline__ float dt_ue8m0_f32(uint8_t b) {
  const uint32_t bits = (b == 0u) ? 0x00400000u : (static_cast<uint32_t>(b) << 23);
  return __uint_as_float(bits);
}

__device__ __forceinline__ float dt_nvfp4_dot16_u4(
    uint32_t w0, uint32_t w1, uint4 xa, uint4 xb) {
  __half2 a0 = __hmul2(dt_e2m1x2_h2(w0),       dt_u32_h2(xa.x));
  __half2 a1 = __hmul2(dt_e2m1x2_h2(w0 >> 8),  dt_u32_h2(xa.y));
  a0 = __hfma2(dt_e2m1x2_h2(w0 >> 16), dt_u32_h2(xa.z), a0);
  a1 = __hfma2(dt_e2m1x2_h2(w0 >> 24), dt_u32_h2(xa.w), a1);
  a0 = __hfma2(dt_e2m1x2_h2(w1),       dt_u32_h2(xb.x), a0);
  a1 = __hfma2(dt_e2m1x2_h2(w1 >> 8),  dt_u32_h2(xb.y), a1);
  a0 = __hfma2(dt_e2m1x2_h2(w1 >> 16), dt_u32_h2(xb.z), a0);
  a1 = __hfma2(dt_e2m1x2_h2(w1 >> 24), dt_u32_h2(xb.w), a1);
  const __half2 s = __hadd2(a0, a1);
  return __half2float(s.x) + __half2float(s.y);
}

__device__ __forceinline__ void dt_nvfp4_unpack8(uint32_t w0, __half2 (&d)[4]) {
  d[0] = dt_e2m1x2_h2(w0);
  d[1] = dt_e2m1x2_h2(w0 >> 8);
  d[2] = dt_e2m1x2_h2(w0 >> 16);
  d[3] = dt_e2m1x2_h2(w0 >> 24);
}

__device__ __forceinline__ void dt_e4m3_unpack8(uint32_t x0, uint32_t x1, __half2 (&d)[4]) {
  d[0] = dt_e4m3x2_h2(x0);
  d[1] = dt_e4m3x2_h2(x0 >> 16);
  d[2] = dt_e4m3x2_h2(x1);
  d[3] = dt_e4m3x2_h2(x1 >> 16);
}

__device__ __forceinline__ float dt_dot8_unpacked_u4(const __half2 (&d)[4], uint4 xa) {
  __half2 a0 = __hmul2(d[0], dt_u32_h2(xa.x));
  __half2 a1 = __hmul2(d[1], dt_u32_h2(xa.y));
  a0 = __hfma2(d[2], dt_u32_h2(xa.z), a0);
  a1 = __hfma2(d[3], dt_u32_h2(xa.w), a1);
  const __half2 s = __hadd2(a0, a1);
  return __half2float(s.x) + __half2float(s.y);
}

// 16-elem NVFP4 unpacked dot (same FP16x2 accumulation order as M=1 dt_nvfp4_dot16_u4 -> 2x fewer f32/fmaf & BIT-EXACT!)
__device__ __forceinline__ float dt_dot16_unpacked_u4(
    const __half2 (&d0)[4], const __half2 (&d1)[4], uint4 xa, uint4 xb) {
  __half2 a0 = __hmul2(d0[0], dt_u32_h2(xa.x));
  __half2 a1 = __hmul2(d0[1], dt_u32_h2(xa.y));
  a0 = __hfma2(d0[2], dt_u32_h2(xa.z), a0);
  a1 = __hfma2(d0[3], dt_u32_h2(xa.w), a1);
  a0 = __hfma2(d1[0], dt_u32_h2(xb.x), a0);
  a1 = __hfma2(d1[1], dt_u32_h2(xb.y), a1);
  a0 = __hfma2(d1[2], dt_u32_h2(xb.z), a0);
  a1 = __hfma2(d1[3], dt_u32_h2(xb.w), a1);
  const __half2 s = __hadd2(a0, a1);
  return __half2float(s.x) + __half2float(s.y);
}

// Split 32-elem MXFP8 dot into two 16-elem FP16 dots -> FP32 (2x higher precision, zero overflow!)
__device__ __forceinline__ float dt_mxfp8_dot16_u4(uint4 w, uint4 xa, uint4 xb) {
  __half2 a0 = __hmul2(dt_e4m3x2_h2(w.x),       dt_u32_h2(xa.x));
  __half2 a1 = __hmul2(dt_e4m3x2_h2(w.x >> 16), dt_u32_h2(xa.y));
  a0 = __hfma2(dt_e4m3x2_h2(w.y),       dt_u32_h2(xa.z), a0);
  a1 = __hfma2(dt_e4m3x2_h2(w.y >> 16), dt_u32_h2(xa.w), a1);
  a0 = __hfma2(dt_e4m3x2_h2(w.z),       dt_u32_h2(xb.x), a0);
  a1 = __hfma2(dt_e4m3x2_h2(w.z >> 16), dt_u32_h2(xb.y), a1);
  a0 = __hfma2(dt_e4m3x2_h2(w.w),       dt_u32_h2(xb.z), a0);
  a1 = __hfma2(dt_e4m3x2_h2(w.w >> 16), dt_u32_h2(xb.w), a1);
  const __half2 s = __hadd2(a0, a1);
  return __half2float(s.x) + __half2float(s.y);
}

__device__ __forceinline__ float dt_mxfp8_dot32_u4(
    uint4 w0, uint4 w1, uint4 xa0, uint4 xa1, uint4 xb0, uint4 xb1) {
  return dt_mxfp8_dot16_u4(w0, xa0, xa1) + dt_mxfp8_dot16_u4(w1, xb0, xb1);
}

__device__ __forceinline__ int dt_dp4a_32(int4 w0, int4 w1, int4 x0, int4 x1) {
#if Q4_HAS_SM80
  int d = 0;
  d = __dp4a(w0.x, x0.x, d);
  d = __dp4a(w0.y, x0.y, d);
  d = __dp4a(w0.z, x0.z, d);
  d = __dp4a(w0.w, x0.w, d);
  d = __dp4a(w1.x, x1.x, d);
  d = __dp4a(w1.y, x1.y, d);
  d = __dp4a(w1.z, x1.z, d);
  d = __dp4a(w1.w, x1.w, d);
  return d;
#else
  return q4_dp4a_32(w0, w1, x0, x1);
#endif
}

__device__ __forceinline__ int dt_dp4a_16(int4 w, int4 x) {
#if Q4_HAS_SM80
  int d = 0;
  d = __dp4a(w.x, x.x, d);
  d = __dp4a(w.y, x.y, d);
  d = __dp4a(w.z, x.z, d);
  d = __dp4a(w.w, x.w, d);
  return d;
#else
  int d = 0;
  d = q4_dp4a_s8(w.x, x.x, d);
  d = q4_dp4a_s8(w.y, x.y, d);
  d = q4_dp4a_s8(w.z, x.z, d);
  d = q4_dp4a_s8(w.w, x.w, d);
  return d;
#endif
}

// 100%-coalesced 16-sector LDG.128 -> exact 0-ULP 32-elem int32 dot for block `lane` (0..31).
__device__ __forceinline__ int dt_dp4a_32_coalesced_warp(int4 wA, int4 wB, int4 xA, int4 xB, int lane) {
  const int dA = dt_dp4a_16(wA, xA);
  const int dB = dt_dp4a_16(wB, xB);
  const bool odd = (lane & 1) != 0;
  const int peer = __shfl_xor_sync(0xffffffffu, odd ? dA : dB, 1);
  const int d_blk = (odd ? dB : dA) + peer;
  const int src = ((lane & 15) << 1) | (lane >> 4);
  return __shfl_sync(0xffffffffu, d_blk, src);
}

// 100%-coalesced 4-sector LDG.128 per 8-lane sub-warp -> exact 0-ULP 32-elem int32 dot for block `sub` (0..7).
__device__ __forceinline__ int dt_dp4a_32_coalesced_sub8(int4 wA, int4 wB, int4 xA, int4 xB, int lane) {
  const int dA = dt_dp4a_16(wA, xA);
  const int dB = dt_dp4a_16(wB, xB);
  const bool odd = (lane & 1) != 0;
  const int peer = __shfl_xor_sync(0xffffffffu, odd ? dA : dB, 1);
  const int d_blk = (odd ? dB : dA) + peer;
  const int sub = lane & 7;
  const int src = (lane & ~7) | ((sub & 3) << 1) | (sub >> 2);
  return __shfl_sync(0xffffffffu, d_blk, src);
}

// 4-SHFL in-warp 4x4 uint32 transpose across sub-group lanes `tig = lane & 3` (replaces 16-SHFL pick4!).
__device__ __forceinline__ uint4 dt_transpose4x4_u4(uint4 v, int tig) {
  const bool p = (tig & 1) != 0;
  const uint32_t e0 = __shfl_xor_sync(0xffffffffu, p ? v.x : v.y, 1);
  const uint32_t e1 = __shfl_xor_sync(0xffffffffu, p ? v.z : v.w, 1);
  const uint32_t a = p ? e0 : v.x;
  const uint32_t b = p ? v.y : e0;
  const uint32_t c = p ? e1 : v.z;
  const uint32_t d = p ? v.w : e1;
  const bool q = (tig & 2) != 0;
  const uint32_t f0 = __shfl_xor_sync(0xffffffffu, q ? a : c, 2);
  const uint32_t f1 = __shfl_xor_sync(0xffffffffu, q ? b : d, 2);
  return make_uint4(q ? f0 : a, q ? f1 : b, q ? c : f0, q ? d : f1);
}

__device__ __forceinline__ float dt_bf16_dot8(uint4 wv, float4 x0, float4 x1) {
  float a = __uint_as_float(wv.x << 16) * x0.x;
  a = fmaf(__uint_as_float(wv.x & 0xFFFF0000u), x0.y, a);
  a = fmaf(__uint_as_float(wv.y << 16), x0.z, a);
  a = fmaf(__uint_as_float(wv.y & 0xFFFF0000u), x0.w, a);
  a = fmaf(__uint_as_float(wv.z << 16), x1.x, a);
  a = fmaf(__uint_as_float(wv.z & 0xFFFF0000u), x1.y, a);
  a = fmaf(__uint_as_float(wv.w << 16), x1.z, a);
  a = fmaf(__uint_as_float(wv.w & 0xFFFF0000u), x1.w, a);
  return a;
}

// ============================================================================
// LNORD H512 FWHT + INT8 Quantize + Bitfield + mma.m16n8k32
// ============================================================================
constexpr float DT_LNO_K512 = 0.044194173824159216f;

__device__ __forceinline__ float dt_lno_round_f16(float f) {
  return __half2float(__float2half_rn(f));
}

template <int K_BITS>
__device__ __forceinline__ unsigned dt_lno_field(const unsigned* w, int i) {
  constexpr int FB = 4 * K_BITS;
  const int bit = FB * i, wi = bit >> 5, sh = bit & 31;
  unsigned v = w[wi] >> sh;
  if (sh + FB > 32) v |= w[wi + 1] << (32 - sh);
  if constexpr (FB >= 32) return v;
  else return v & ((1u << FB) - 1u);
}

template <bool N1 = false>
__device__ __forceinline__ void dt_lno_mma_s8(int* d, const unsigned* a, uint2 b) {
#if Q4_HAS_SM80
#if defined(YSKN_HIP_RDNA4)
  { int _d[4] = {d[0], d[1], d[2], d[3]}; const unsigned _a[4] = {a[0], a[1], a[2], a[3]}; yskn_hip::mma_s8s8_wmma(_d, _a, b.x, b.y); d[0] = _d[0]; d[1] = _d[1]; d[2] = _d[2]; d[3] = _d[3]; }
#else
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y));
#endif
#else
  const int tig = static_cast<int>(threadIdx.x) & 3;
  if constexpr (N1) {
    const int bx = static_cast<int>(__shfl_sync(0xffffffffu, b.x, tig));
    const int by = static_cast<int>(__shfl_sync(0xffffffffu, b.y, tig));
    int p0 = q4_dp4a_s8(static_cast<int>(a[0]), bx, q4_dp4a_s8(static_cast<int>(a[2]), by, 0));
    int p1 = q4_dp4a_s8(static_cast<int>(a[1]), bx, q4_dp4a_s8(static_cast<int>(a[3]), by, 0));
    p0 += __shfl_xor_sync(0xffffffffu, p0, 1);
    p0 += __shfl_xor_sync(0xffffffffu, p0, 2);
    p1 += __shfl_xor_sync(0xffffffffu, p1, 1);
    p1 += __shfl_xor_sync(0xffffffffu, p1, 2);
    if (tig == 0) { d[0] += p0; d[2] += p1; }
  } else {
    int p0[8], p1[8];
    #pragma unroll
    for (int n = 0; n < 8; ++n) {
      const int src_b = (n << 2) | tig;
      const int bx = static_cast<int>(__shfl_sync(0xffffffffu, b.x, src_b));
      const int by = static_cast<int>(__shfl_sync(0xffffffffu, b.y, src_b));
      p0[n] = q4_dp4a_s8(static_cast<int>(a[0]), bx, q4_dp4a_s8(static_cast<int>(a[2]), by, 0));
      p1[n] = q4_dp4a_s8(static_cast<int>(a[1]), bx, q4_dp4a_s8(static_cast<int>(a[3]), by, 0));
    }
    d[0] += q4_reduce_scatter4_i32(p0[0], p0[2], p0[4], p0[6], tig);
    d[1] += q4_reduce_scatter4_i32(p0[1], p0[3], p0[5], p0[7], tig);
    d[2] += q4_reduce_scatter4_i32(p1[0], p1[2], p1[4], p1[6], tig);
    d[3] += q4_reduce_scatter4_i32(p1[1], p1[3], p1[5], p1[7], tig);
  }
#endif
}

#if !Q4_HAS_SM80
// Delayed-reduction LNORD 512-group dp4a/sudot4 accumulator for V100 (sm_70) & AMD RDNA 3/4:
//   Accumulates exact int32 partial dots per lane across all 16 k-steps (blk=0..1, m=0..7)
//   and performs ONLY ONE warp reduction at the end of the 512-group (16x-42x fewer shuffles!).
template <bool IsMT>
struct DtLnoAcc;

template <>
struct DtLnoAcc<false> {
  int a0 = 0, a2 = 0;
  __device__ __forceinline__ void reset() { a0 = 0; a2 = 0; }
  __device__ __forceinline__ void step(const unsigned* A, uint2 b, int tig, int /*T*/) {
    const int bx = static_cast<int>(__shfl_sync(0xffffffffu, b.x, tig));
    const int by = static_cast<int>(__shfl_sync(0xffffffffu, b.y, tig));
    a0 = q4_dp4a_s8(static_cast<int>(A[0]), bx, q4_dp4a_s8(static_cast<int>(A[2]), by, a0));
    a2 = q4_dp4a_s8(static_cast<int>(A[1]), bx, q4_dp4a_s8(static_cast<int>(A[3]), by, a2));
  }
  __device__ __forceinline__ void finalize(int* d, int tig) {
    int p0 = a0, p1 = a2;
    p0 += __shfl_xor_sync(0xffffffffu, p0, 1);
    p0 += __shfl_xor_sync(0xffffffffu, p0, 2);
    p1 += __shfl_xor_sync(0xffffffffu, p1, 1);
    p1 += __shfl_xor_sync(0xffffffffu, p1, 2);
    if (tig == 0) { d[0] = p0; d[2] = p1; }
  }
};

template <>
struct DtLnoAcc<true> {
  int a0[8], a2[8];
  __device__ __forceinline__ void reset() {
    #pragma unroll
    for (int n = 0; n < 8; ++n) { a0[n] = 0; a2[n] = 0; }
  }
  __device__ __forceinline__ void step(const unsigned* A, uint2 b, int tig, int T) {
    #pragma unroll
    for (int n = 0; n < 8; ++n) {
      if (n < T) {
        const int src_b = (n << 2) | tig;
        const int bx = static_cast<int>(__shfl_sync(0xffffffffu, b.x, src_b));
        const int by = static_cast<int>(__shfl_sync(0xffffffffu, b.y, src_b));
        a0[n] = q4_dp4a_s8(static_cast<int>(A[0]), bx, q4_dp4a_s8(static_cast<int>(A[2]), by, a0[n]));
        a2[n] = q4_dp4a_s8(static_cast<int>(A[1]), bx, q4_dp4a_s8(static_cast<int>(A[3]), by, a2[n]));
      }
    }
  }
  __device__ __forceinline__ void finalize(int* d, int tig) {
    d[0] = q4_reduce_scatter4_i32(a0[0], a0[2], a0[4], a0[6], tig);
    d[1] = q4_reduce_scatter4_i32(a0[1], a0[3], a0[5], a0[7], tig);
    d[2] = q4_reduce_scatter4_i32(a2[0], a2[2], a2[4], a2[6], tig);
    d[3] = q4_reduce_scatter4_i32(a2[1], a2[3], a2[5], a2[7], tig);
  }
};
#endif

__device__ __forceinline__ void dt_mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if Q4_HAS_SM80
#if defined(YSKN_HIP_RDNA4)
  { float _c[4] = {d0, d1, d2, d3}; const unsigned _a[4] = {a0, a1, a2, a3}; yskn_hip::mma_f16(_c, _a, b0, b1); d0 = _c[0]; d1 = _c[1]; d2 = _c[2]; d3 = _c[3]; }
#else
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
#else
  const int tig = static_cast<int>(threadIdx.x) & 3;
  const float2 fa0 = __half22float2(dt_u32_h2(a0));
  const float2 fa1 = __half22float2(dt_u32_h2(a1));
  const float2 fa2 = __half22float2(dt_u32_h2(a2));
  const float2 fa3 = __half22float2(dt_u32_h2(a3));
  #pragma unroll
  for (int n = 0; n < 8; ++n) {
    const int src_b = (n << 2) | tig;
    const float2 fb0 = __half22float2(dt_u32_h2(__shfl_sync(0xffffffffu, b0, src_b)));
    const float2 fb1 = __half22float2(dt_u32_h2(__shfl_sync(0xffffffffu, b1, src_b)));
    float p0 = fmaf(fa0.x, fb0.x, fmaf(fa0.y, fb0.y, fmaf(fa2.x, fb1.x, fa2.y * fb1.y)));
    float p1 = fmaf(fa1.x, fb0.x, fmaf(fa1.y, fb0.y, fmaf(fa3.x, fb1.x, fa3.y * fb1.y)));
    p0 += __shfl_xor_sync(0xffffffffu, p0, 1);
    p0 += __shfl_xor_sync(0xffffffffu, p0, 2);
    p1 += __shfl_xor_sync(0xffffffffu, p1, 1);
    p1 += __shfl_xor_sync(0xffffffffu, p1, 2);
    if (tig == (n >> 1)) {
      if ((n & 1) == 0) { d0 += p0; d2 += p1; }
      else              { d1 += p0; d3 += p1; }
    }
  }
#endif
}

__device__ __forceinline__ uint32_t dt_e2m1x2_u32(uint32_t byte) {
  const __half2 h2 = dt_e2m1x2_h2(byte);
  uint32_t u;
  memcpy(&u, &h2, 4);
  return u;
}

__device__ __forceinline__ uint32_t dt_ldca_u32(const uint32_t* p) {
#if !Q4_NO_PTX
  uint32_t r;
#if defined(YSKN_HIP_RDNA4)
  r = (*(reinterpret_cast<const unsigned*>(p)));
#else
  asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(r) : "l"(p));
#endif
  return r;
#else
  return *p;
#endif
}

// ============================================================================
// Helper Kernels: Fast Q8_32 Pre-Quantizer, LNORD H512 Rotator, LNORD Packer
// ============================================================================

template <bool UsePDL>
__global__ void __launch_bounds__(64, 8)
k_dt_quant_q8_fast(
    const float* __restrict__ X, int32_t* __restrict__ qx, float* __restrict__ xsc,
    int T, int K) {
  if constexpr (UsePDL) dt_pdl_wait();
  // Trigger dependent Q8 GEMV / TC / LM Head immediately so its static DRAM weight prefetch
  // runs concurrently on the other 100+ idle SMs while this lightweight L2 quant completes!
  if constexpr (UsePDL) dt_pdl_trigger();
  // 8-lane sub-warp float4 Q8_32 quant (8 sub-warps/CTA -> 4x more SMs active, 1-pass for T<=8, zero SMEM!)
  const int blks_per_t = K >> 5;
  const int total_blks = T * blks_per_t;
  const int sub_g      = (static_cast<int>(blockIdx.x) * (blockDim.x >> 3)) + (threadIdx.x >> 3);
  const int nsubs_g    = static_cast<int>(gridDim.x) * (blockDim.x >> 3);
  const int slane      = threadIdx.x & 7;

  const float4* X4 = reinterpret_cast<const float4*>(X);
  for (int b = sub_g; b < total_blks; b += nsubs_g) {
    const float4 v = dt_ldca_f4(X4 + static_cast<size_t>(b) * 8 + slane);
    float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    const float sc  = am * (1.0f / 127.0f);
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    const uint32_t q0 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v.x * inv)))) & 0xFFu;
    const uint32_t q1 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v.y * inv)))) & 0xFFu;
    const uint32_t q2 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v.z * inv)))) & 0xFFu;
    const uint32_t q3 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v.w * inv)))) & 0xFFu;
    qx[static_cast<size_t>(b) * 8 + slane] =
        static_cast<int32_t>(q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
    if (slane == 0) xsc[b] = sc;
  }
}

// 4-Warp (128-thr) Cooperative float4 BIT-EXACT LNORD H512 rot_in_a8 (4x fewer LSU ops & shuffles, coalesced u32 INT8 stores!)
template <bool UsePDL>
__global__ void __launch_bounds__(128, 8)
k_dt_lnord_rot_in_a8(
    const float* x, const int8_t* __restrict__ sg_in,
    int8_t* __restrict__ qx, float* __restrict__ alpha, int K) {
  __shared__ __align__(16) float s_fwht[4][128];
  __shared__ unsigned s_mx[4];
  const int g    = static_cast<int>(blockIdx.x);
  const int t    = static_cast<int>(blockIdx.y);
  const int tid  = threadIdx.x;
  const int w    = tid >> 5;
  const int lane = tid & 31;
  const int G    = K >> 9;

  // Prefetch 4 contiguous int8 signs as 1 uint32_t BEFORE PDL wait!
  const uint32_t sg4 = __ldg(reinterpret_cast<const uint32_t*>(sg_in + g * 512) + tid);
  const float sg0 = static_cast<float>(static_cast<int8_t>(sg4 & 0xFFu));
  const float sg1 = static_cast<float>(static_cast<int8_t>((sg4 >> 8) & 0xFFu));
  const float sg2 = static_cast<float>(static_cast<int8_t>((sg4 >> 16) & 0xFFu));
  const float sg3 = static_cast<float>(static_cast<int8_t>((sg4 >> 24) & 0xFFu));

  if constexpr (UsePDL) dt_pdl_wait();

  const float4 xv = dt_ldca_f4(reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * K + g * 512) + tid);
  float v0 = __fmul_rn(xv.x, sg0);
  float v1 = __fmul_rn(xv.y, sg1);
  float v2 = __fmul_rn(xv.z, sg2);
  float v3 = __fmul_rn(xv.w, sg3);

  // Exact bit-order FWHT512: bit 0 -> bit 1 (in-reg) -> bits 2..6 (in-warp) -> bits 7..8 (SMEM contiguous float4)
  const float t0 = __fadd_rn(v0, v1), t1 = __fsub_rn(v0, v1);
  const float t2 = __fadd_rn(v2, v3), t3 = __fsub_rn(v2, v3);
  v0 = __fadd_rn(t0, t2); v2 = __fsub_rn(t0, t2);
  v1 = __fadd_rn(t1, t3); v3 = __fsub_rn(t1, t3);

  #pragma unroll
  for (int step = 1; step < 32; step <<= 1) {
    const float q0 = __shfl_xor_sync(0xffffffffu, v0, step);
    const float q1 = __shfl_xor_sync(0xffffffffu, v1, step);
    const float q2 = __shfl_xor_sync(0xffffffffu, v2, step);
    const float q3 = __shfl_xor_sync(0xffffffffu, v3, step);
    v0 = (lane & step) ? __fsub_rn(q0, v0) : __fadd_rn(v0, q0);
    v1 = (lane & step) ? __fsub_rn(q1, v1) : __fadd_rn(v1, q1);
    v2 = (lane & step) ? __fsub_rn(q2, v2) : __fadd_rn(v2, q2);
    v3 = (lane & step) ? __fsub_rn(q3, v3) : __fadd_rn(v3, q3);
  }
  reinterpret_cast<float4*>(s_fwht[w])[lane] = make_float4(v0, v1, v2, v3);
  __syncthreads();

  const float4 f0 = reinterpret_cast<const float4*>(s_fwht[0])[lane];
  const float4 f1 = reinterpret_cast<const float4*>(s_fwht[1])[lane];
  const float4 f2 = reinterpret_cast<const float4*>(s_fwht[2])[lane];
  const float4 f3 = reinterpret_cast<const float4*>(s_fwht[3])[lane];
  auto fwht78 = [&](float a0, float a1, float a2, float a3) -> float {
    const float lo = (w & 1) ? __fsub_rn(a0, a1) : __fadd_rn(a0, a1);
    const float hi = (w & 1) ? __fsub_rn(a2, a3) : __fadd_rn(a2, a3);
    const float y  = (w & 2) ? __fsub_rn(lo, hi) : __fadd_rn(lo, hi);
    return dt_lno_round_f16(__fmul_rn(y, DT_LNO_K512));
  };
  const float c0 = fwht78(f0.x, f1.x, f2.x, f3.x);
  const float c1 = fwht78(f0.y, f1.y, f2.y, f3.y);
  const float c2 = fwht78(f0.z, f1.z, f2.z, f3.z);
  const float c3 = fwht78(f0.w, f1.w, f2.w, f3.w);

  unsigned mx = max(max(__float_as_uint(fabsf(c0)), __float_as_uint(fabsf(c1))),
                    max(__float_as_uint(fabsf(c2)), __float_as_uint(fabsf(c3))));
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  if (lane == 0) s_mx[w] = mx;
  __syncthreads();

  const unsigned tot_mx = max(max(s_mx[0], s_mx[1]), max(s_mx[2], s_mx[3]));
  const float al = __fdiv_rn(__uint_as_float(tot_mx), 127.0f);
  if constexpr (UsePDL) dt_pdl_trigger();
  if (tid == 0) alpha[static_cast<size_t>(t) * G + g] = al;

  auto q_b = [&](float x_el) -> uint32_t {
    const float r = (al > 0.0f) ? __fdiv_rn(x_el, al) : 0.0f;
    int q = __float2int_rn(r);
    q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
    return static_cast<uint32_t>(static_cast<int8_t>(q)) & 0xFFu;
  };
  const uint32_t pk = q_b(c0) | (q_b(c1) << 8) | (q_b(c2) << 16) | (q_b(c3) << 24);
  reinterpret_cast<uint32_t*>(qx + static_cast<size_t>(t) * K + g * 512)[tid] = pk;
}

// ============================================================================
// COMPONENT 1A: Ultra-Fast Dense GEMV (NVFP4 / Q8_32 / LNORD, M=1 & M=8)
//   - ZERO register spills, coherent L1-cached `dt_ldca_*` activations!
//   - Zero-tail-wave 170-SM-aligned grids (`510` / `1020` CTAs on RTX 5090)!
// ============================================================================

// ---- NVFP4 M=1: Cleanly Specialized RPW=1 (N<=2048) & RPW=2 (N>=4096) ----
template <bool UseRPW2, bool UsePDL>
__global__ void __launch_bounds__(128, 6)
k_dt_gemv_nvfp4_m1(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ Ws,
    const float* __restrict__ W_out, const __half* __restrict__ X_h,
    float* __restrict__ Y, int N, int K) {
  __shared__ float s_red[4];
  const int bid  = static_cast<int>(blockIdx.x);
  const int gdim = static_cast<int>(gridDim.x);
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;

  const int base_r = N / gdim;
  const int rem_r  = N % gdim;
  const int r0     = bid * base_r + min(bid, rem_r);
  const int r_cnt  = base_r + (bid < rem_r ? 1 : 0);

  const int row_u4 = K >> 5;
  const uint4*    W_u4  = reinterpret_cast<const uint4*>(W);
  const uint16_t* Ws_u2 = reinterpret_cast<const uint16_t*>(Ws);
  const uint4*    X_u4  = reinterpret_cast<const uint4*>(X_h);
  const float w_out = W_out ? __ldg(W_out) : 1.0f;

  // Prefetch FIRST weight chunk BEFORE PDL wait!
  const int first_r = UseRPW2 ? (r0 + warp * 2) : (r0 + warp);
  uint4 w_pf = make_uint4(0u, 0u, 0u, 0u);
  uint16_t s_pf = 0u;
  if (first_r < r0 + r_cnt && lane < row_u4) {
    w_pf = dt_ldl2pf_u4(W_u4 + static_cast<size_t>(first_r) * row_u4 + lane);
    s_pf = __ldg(Ws_u2 + static_cast<size_t>(first_r) * row_u4 + lane);
  }
  if constexpr (UsePDL) dt_pdl_wait();

  int done = 0;
  if constexpr (UseRPW2) {
    while (done + 8 <= r_cnt) {
      const int ra = r0 + done + warp * 2;
      const int rb = ra + 1;
      const uint4*    wa_p = W_u4  + static_cast<size_t>(ra) * row_u4;
      const uint16_t* sa_p = Ws_u2 + static_cast<size_t>(ra) * row_u4;
      const uint4*    wb_p = W_u4  + static_cast<size_t>(rb) * row_u4;
      const uint16_t* sb_p = Ws_u2 + static_cast<size_t>(rb) * row_u4;

      float acc_a = 0.0f, acc_b = 0.0f;
      for (int k = lane; k < row_u4; k += 32) {
        const uint4 wa = (done == 0 && k == lane) ? w_pf : dt_ldl2pf_u4(wa_p + k);
        const float2 sca = dt_e4m3x2_f32x2((done == 0 && k == lane) ? s_pf : __ldg(sa_p + k));
        const uint4 wb = dt_ldl2pf_u4(wb_p + k);
        const float2 scb = dt_e4m3x2_f32x2(__ldg(sb_p + k));
        const uint4 xa0 = dt_ldca_u4(X_u4 + 4 * k + 0);
        const uint4 xa1 = dt_ldca_u4(X_u4 + 4 * k + 1);
        const uint4 xb0 = dt_ldca_u4(X_u4 + 4 * k + 2);
        const uint4 xb1 = dt_ldca_u4(X_u4 + 4 * k + 3);
        acc_a = fmaf(dt_nvfp4_dot16_u4(wa.x, wa.y, xa0, xa1), sca.x, acc_a);
        acc_a = fmaf(dt_nvfp4_dot16_u4(wa.z, wa.w, xb0, xb1), sca.y, acc_a);
        acc_b = fmaf(dt_nvfp4_dot16_u4(wb.x, wb.y, xa0, xa1), scb.x, acc_b);
        acc_b = fmaf(dt_nvfp4_dot16_u4(wb.z, wb.w, xb0, xb1), scb.y, acc_b);
      }
      acc_a = dt_warp_sum(acc_a);
      acc_b = dt_warp_sum(acc_b);
      if (lane == 0) { Y[ra] = acc_a * w_out; Y[rb] = acc_b * w_out; }
      done += 8;
    }
  } else {
    while (done + 4 <= r_cnt) {
      const int r = r0 + done + warp;
      const uint4*    wp = W_u4  + static_cast<size_t>(r) * row_u4;
      const uint16_t* sp = Ws_u2 + static_cast<size_t>(r) * row_u4;

      float acc = 0.0f;
      uint4 w_cur = (done == 0 && lane < row_u4) ? w_pf
                    : (lane < row_u4 ? dt_ldl2pf_u4(wp + lane) : make_uint4(0,0,0,0));
      uint16_t s_cur = (done == 0 && lane < row_u4) ? s_pf
                    : (lane < row_u4 ? __ldg(sp + lane) : 0u);

      for (int k = lane; k < row_u4; k += 32) {
        const int kn = k + 32;
        uint4 w_nxt; uint16_t s_nxt;
        if (kn < row_u4) { w_nxt = dt_ldl2pf_u4(wp + kn); s_nxt = __ldg(sp + kn); }
        const uint4 xa0 = dt_ldca_u4(X_u4 + 4 * k + 0);
        const uint4 xa1 = dt_ldca_u4(X_u4 + 4 * k + 1);
        const uint4 xb0 = dt_ldca_u4(X_u4 + 4 * k + 2);
        const uint4 xb1 = dt_ldca_u4(X_u4 + 4 * k + 3);
        const float2 sc = dt_e4m3x2_f32x2(s_cur);
        acc = fmaf(dt_nvfp4_dot16_u4(w_cur.x, w_cur.y, xa0, xa1), sc.x, acc);
        acc = fmaf(dt_nvfp4_dot16_u4(w_cur.z, w_cur.w, xb0, xb1), sc.y, acc);
        if (kn < row_u4) { w_cur = w_nxt; s_cur = s_nxt; }
      }
      acc = dt_warp_sum(acc);
      if (lane == 0) Y[r] = acc * w_out;
      done += 4;
    }
  }

  for (; done < r_cnt; ++done) {
    const int r = r0 + done;
    const uint4*    wp = W_u4  + static_cast<size_t>(r) * row_u4;
    const uint16_t* sp = Ws_u2 + static_cast<size_t>(r) * row_u4;
    float acc = 0.0f;
    for (int k = threadIdx.x; k < row_u4; k += 128) {
      const uint4 wv = dt_ldl2pf_u4(wp + k);
      const float2 sc = dt_e4m3x2_f32x2(__ldg(sp + k));
      const uint4 xa0 = dt_ldca_u4(X_u4 + 4 * k + 0);
      const uint4 xa1 = dt_ldca_u4(X_u4 + 4 * k + 1);
      const uint4 xb0 = dt_ldca_u4(X_u4 + 4 * k + 2);
      const uint4 xb1 = dt_ldca_u4(X_u4 + 4 * k + 3);
      acc = fmaf(dt_nvfp4_dot16_u4(wv.x, wv.y, xa0, xa1), sc.x, acc);
      acc = fmaf(dt_nvfp4_dot16_u4(wv.z, wv.w, xb0, xb1), sc.y, acc);
    }
    acc = dt_warp_sum(acc);
    if (lane == 0) s_red[warp] = acc;
    __syncthreads();
    if (threadIdx.x == 0) Y[r] = (s_red[0] + s_red[1] + s_red[2] + s_red[3]) * w_out;
    if (done + 1 < r_cnt) __syncthreads();
  }
  if constexpr (UsePDL) dt_pdl_trigger();
}

// ---- NVFP4 M=2..8 (DFlash2 Verify): 8x Weight Reuse, 0 Spills! ----
template <int T_EXACT, bool UsePDL>
__global__ void __launch_bounds__(128, 4)
k_dt_gemv_nvfp4_mt(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ Ws,
    const float* __restrict__ W_out, const __half* __restrict__ X_h,
    float* __restrict__ Y, int N, int K, int T) {
  const int bid  = static_cast<int>(blockIdx.x);
  const int gdim = static_cast<int>(gridDim.x);
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;

  const int base_r = N / gdim;
  const int rem_r  = N % gdim;
  const int r0     = bid * base_r + min(bid, rem_r);
  const int r_cnt  = base_r + (bid < rem_r ? 1 : 0);

  const int row_u4 = K >> 5;
  const int x_stride_u4 = K >> 3;
  const uint4*    W_u4  = reinterpret_cast<const uint4*>(W);
  const uint16_t* Ws_u2 = reinterpret_cast<const uint16_t*>(Ws);
  const uint4*    X_u4  = reinterpret_cast<const uint4*>(X_h);
  const float w_out = W_out ? __ldg(W_out) : 1.0f;

  if constexpr (UsePDL) dt_pdl_wait();

  for (int r = r0 + warp; r < r0 + r_cnt; r += 4) {
    const uint4*    wp = W_u4  + static_cast<size_t>(r) * row_u4;
    const uint16_t* sp = Ws_u2 + static_cast<size_t>(r) * row_u4;

    float acc[T_EXACT];
    #pragma unroll
    for (int t = 0; t < T_EXACT; ++t) acc[t] = 0.0f;

    for (int k = lane; k < row_u4; k += 32) {
      const uint4 wv = dt_ldl2pf_u4(wp + k);
      const float2 sc = dt_e4m3x2_f32x2(__ldg(sp + k));
      __half2 d[4];
      dt_nvfp4_unpack8(wv.x, d);
      #pragma unroll
      for (int t = 0; t < T_EXACT; ++t) {
        if (T_EXACT == 8 || t < T)
          acc[t] = fmaf(dt_dot8_unpacked_u4(d, dt_ldca_u4(X_u4 + static_cast<size_t>(t) * x_stride_u4 + 4 * k + 0)), sc.x, acc[t]);
      }
      dt_nvfp4_unpack8(wv.y, d);
      #pragma unroll
      for (int t = 0; t < T_EXACT; ++t) {
        if (T_EXACT == 8 || t < T)
          acc[t] = fmaf(dt_dot8_unpacked_u4(d, dt_ldca_u4(X_u4 + static_cast<size_t>(t) * x_stride_u4 + 4 * k + 1)), sc.x, acc[t]);
      }
      dt_nvfp4_unpack8(wv.z, d);
      #pragma unroll
      for (int t = 0; t < T_EXACT; ++t) {
        if (T_EXACT == 8 || t < T)
          acc[t] = fmaf(dt_dot8_unpacked_u4(d, dt_ldca_u4(X_u4 + static_cast<size_t>(t) * x_stride_u4 + 4 * k + 2)), sc.y, acc[t]);
      }
      dt_nvfp4_unpack8(wv.w, d);
      #pragma unroll
      for (int t = 0; t < T_EXACT; ++t) {
        if (T_EXACT == 8 || t < T)
          acc[t] = fmaf(dt_dot8_unpacked_u4(d, dt_ldca_u4(X_u4 + static_cast<size_t>(t) * x_stride_u4 + 4 * k + 3)), sc.y, acc[t]);
      }
    }
    #pragma unroll
    for (int t = 0; t < T_EXACT; ++t) {
      if (T_EXACT == 8 || t < T) {
        const float s = dt_warp_sum(acc[t]);
        if (lane == 0) Y[static_cast<size_t>(t) * N + r] = s * w_out;
      }
    }
  }
  if constexpr (UsePDL) dt_pdl_trigger();
}

// ---- Q8_32 M=1: 100%-Coalesced 16-Sector LDG.128, 6-CTA/SM 1-Wave (REG<=80!), Zero-Tail-Sync RPW2+RPW1, 0-ULP! ----
template <bool UseRPW2, bool UsePDL>
__global__ void __launch_bounds__(128, 6)
k_dt_gemv_q8_m1(
    const int8_t* __restrict__ Wq, const __half* __restrict__ Ws,
    const int32_t* qx, const float* xsc,
    float* __restrict__ Y, int N, int K) {
  __shared__ float s_red[4];
  const int bid  = static_cast<int>(blockIdx.x);
  const int gdim = static_cast<int>(gridDim.x);
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;

  const int base_r = N / gdim;
  const int rem_r  = N % gdim;
  const int r0     = bid * base_r + min(bid, rem_r);
  const int r_cnt  = base_r + (bid < rem_r ? 1 : 0);

  const int blks   = K >> 5;
  const int4* W_i4 = reinterpret_cast<const int4*>(Wq);
  const int4* X_i4 = reinterpret_cast<const int4*>(qx);

  // Pre-PDL 100%-coalesced 16-sector weight prefetch (16B contiguous per lane, 2x L2 sector efficiency!)
  const int first_r = UseRPW2 ? (r0 + warp * 2) : (r0 + warp);
  int4 w_pf0 = make_int4(0,0,0,0), w_pf1 = make_int4(0,0,0,0);
  __half s_pf = __float2half_rn(0.0f);
  if (first_r < r0 + r_cnt) {
    const int4*   wp0 = W_i4 + static_cast<size_t>(first_r) * (blks * 2);
    const __half* sp0 = Ws   + static_cast<size_t>(first_r) * blks;
    if (blks >= 32) {
      w_pf0 = dt_ldl2pf_i4(wp0 + lane);
      w_pf1 = dt_ldl2pf_i4(wp0 + 32 + lane);
      s_pf  = __ldg(sp0 + lane);
    } else if (blks == 16) {
      // K=512 (sh.down): ALL 32 lanes active in ONE contiguous 16-sector LDG.128!
      w_pf0 = dt_ldl2pf_i4(wp0 + lane);
      if (lane < 16) s_pf = __ldg(sp0 + lane);
    } else if (lane < blks) {
      w_pf0 = dt_ldl2pf_i4(wp0 + 2 * lane + 0);
      w_pf1 = dt_ldl2pf_i4(wp0 + 2 * lane + 1);
      s_pf  = __ldg(sp0 + lane);
    }
  }
  if constexpr (UsePDL) dt_pdl_wait();

  int done = 0;
  if constexpr (UseRPW2) {
    while (done + 8 <= r_cnt) {
      const int ra = r0 + done + warp * 2;
      const int rb = ra + 1;
      const int4*   wa_p = W_i4 + static_cast<size_t>(ra) * (blks * 2);
      const __half* sa_p = Ws   + static_cast<size_t>(ra) * blks;
      const int row_i4   = blks * 2;

      float acc_a = 0.0f, acc_b = 0.0f;
      if ((blks & 31) == 0) {
        // 6-CTA/SM (24 warps/SM) 100%-coalesced 1-stage RPW2 -> REG <= 80, STACK: 0, 1.000 wave on 170 SMs!
        #pragma unroll 1
        for (int base = 0; base < blks; base += 32) {
          const bool use_pf = (done == 0 && base == 0);
          const int i4 = base * 2 + lane;
          const int4 waA = use_pf ? w_pf0 : dt_ldl2pf_i4(wa_p + i4);
          const int4 waB = use_pf ? w_pf1 : dt_ldl2pf_i4(wa_p + i4 + 32);
          const __half sa = use_pf ? s_pf : __ldg(sa_p + base + lane);
          const int4 xA  = dt_ldca_i4(X_i4 + i4);
          const int4 xB  = dt_ldca_i4(X_i4 + i4 + 32);
          const float xs = dt_ldca_f32(xsc + base + lane);
          const int da = dt_dp4a_32_coalesced_warp(waA, waB, xA, xB, lane);
          acc_a = fmaf(static_cast<float>(da), __half2float(sa) * xs, acc_a);
          const int4 wbA = dt_ldl2pf_i4(wa_p + row_i4 + i4);
          const int4 wbB = dt_ldl2pf_i4(wa_p + row_i4 + i4 + 32);
          const __half sb = __ldg(sa_p + blks + base + lane);
          const int db = dt_dp4a_32_coalesced_warp(wbA, wbB, xA, xB, lane);
          acc_b = fmaf(static_cast<float>(db), __half2float(sb) * xs, acc_b);
        }
      } else {
        #pragma unroll 1
        for (int b = lane; b < blks; b += 32) {
          const int4 wa0 = dt_ldl2pf_i4(wa_p + 2 * b + 0), wa1 = dt_ldl2pf_i4(wa_p + 2 * b + 1);
          const int4 x0  = dt_ldca_i4(X_i4 + 2 * b + 0),   x1  = dt_ldca_i4(X_i4 + 2 * b + 1);
          const float xs = dt_ldca_f32(xsc + b);
          acc_a = fmaf(static_cast<float>(dt_dp4a_32(wa0, wa1, x0, x1)), __half2float(__ldg(sa_p + b)) * xs, acc_a);
          const int4 wb0 = dt_ldl2pf_i4(wa_p + row_i4 + 2 * b + 0), wb1 = dt_ldl2pf_i4(wa_p + row_i4 + 2 * b + 1);
          acc_b = fmaf(static_cast<float>(dt_dp4a_32(wb0, wb1, x0, x1)), __half2float(__ldg(sa_p + blks + b)) * xs, acc_b);
        }
      }
      if constexpr (UsePDL) {
        if (done + 8 == r_cnt) dt_pdl_trigger();
      }
      acc_a = dt_warp_sum(acc_a);
      acc_b = dt_warp_sum(acc_b);
      if (lane == 0) { Y[ra] = acc_a; Y[rb] = acc_b; }
      done += 8;
    }
  }

  // Handle BOTH RPW1 (`UseRPW2==false`) AND remaining 4..7 rows of RPW2 (`gdn.qkvz`: 12 = 8 + 4 -> ZERO __syncthreads() tail!)
  while (done + 4 <= r_cnt) {
    const int r = r0 + done + warp;
    const int4*   wp = W_i4 + static_cast<size_t>(r) * (blks * 2);
    const __half* sp = Ws   + static_cast<size_t>(r) * blks;

    float acc = 0.0f;
    if (!UseRPW2 && blks == 16) {
      // K=512 (sh.down): 1 single contiguous 16-sector LDG.128 across all 32 lanes (0 idle lanes!)
      const int4 wA = (done == 0) ? w_pf0 : dt_ldl2pf_i4(wp + lane);
      const int4 xA = dt_ldca_i4(X_i4 + lane);
      int d = dt_dp4a_16(wA, xA);
      d += __shfl_xor_sync(0xffffffffu, d, 1);
      const int d_blk = __shfl_sync(0xffffffffu, d, (lane & 15) << 1);
      if (lane < 16) {
        const float ws = __half2float((done == 0) ? s_pf : __ldg(sp + lane));
        acc = static_cast<float>(d_blk) * (ws * dt_ldca_f32(xsc + lane));
      }
    } else if ((blks & 31) == 0) {
      #pragma unroll 1
      for (int base = 0; base < blks; base += 32) {
        const bool use_pf0 = (!UseRPW2 && done == 0 && base == 0);
        const int i4 = base * 2 + lane;
        const int4 wA = use_pf0 ? w_pf0 : dt_ldl2pf_i4(wp + i4);
        const int4 wB = use_pf0 ? w_pf1 : dt_ldl2pf_i4(wp + i4 + 32);
        const __half sc = use_pf0 ? s_pf : __ldg(sp + base + lane);
        const int4 xA = dt_ldca_i4(X_i4 + i4);
        const int4 xB = dt_ldca_i4(X_i4 + i4 + 32);
        const float xs = dt_ldca_f32(xsc + base + lane);
        const int d = dt_dp4a_32_coalesced_warp(wA, wB, xA, xB, lane);
        acc = fmaf(static_cast<float>(d), __half2float(sc) * xs, acc);
      }
    } else {
      #pragma unroll 1
      for (int b = lane; b < blks; b += 32) {
        const int4 w0 = dt_ldl2pf_i4(wp + 2 * b + 0), w1 = dt_ldl2pf_i4(wp + 2 * b + 1);
        const int4 x0 = dt_ldca_i4(X_i4 + 2 * b + 0), x1 = dt_ldca_i4(X_i4 + 2 * b + 1);
        acc = fmaf(static_cast<float>(dt_dp4a_32(w0, w1, x0, x1)),
                   __half2float(__ldg(sp + b)) * dt_ldca_f32(xsc + b), acc);
      }
    }
    if constexpr (UsePDL) {
      if (done + 4 == r_cnt) dt_pdl_trigger();
    }
    acc = dt_warp_sum(acc);
    if (lane == 0) Y[r] = acc;
    done += 4;
  }

  for (; done < r_cnt; ++done) {
    const int r = r0 + done;
    const int4*   wp = W_i4 + static_cast<size_t>(r) * (blks * 2);
    const __half* sp = Ws   + static_cast<size_t>(r) * blks;
    float acc = 0.0f;
    if ((blks & 31) == 0) {
      for (int base = warp * 32; base < blks; base += 128) {
        const int i4 = base * 2 + lane;
        const int4 wA = dt_ldl2pf_i4(wp + i4);
        const int4 wB = dt_ldl2pf_i4(wp + i4 + 32);
        const int4 xA = dt_ldca_i4(X_i4 + i4);
        const int4 xB = dt_ldca_i4(X_i4 + i4 + 32);
        const float ws = __half2float(__ldg(sp + base + lane));
        const float xs = dt_ldca_f32(xsc + base + lane);
        acc = fmaf(static_cast<float>(dt_dp4a_32_coalesced_warp(wA, wB, xA, xB, lane)), ws * xs, acc);
      }
    } else {
      for (int b = threadIdx.x; b < blks; b += 128) {
        const int4 w0 = dt_ldl2pf_i4(wp + 2 * b + 0);
        const int4 w1 = dt_ldl2pf_i4(wp + 2 * b + 1);
        const float ws = __half2float(__ldg(sp + b));
        const int4 x0 = dt_ldca_i4(X_i4 + 2 * b + 0);
        const int4 x1 = dt_ldca_i4(X_i4 + 2 * b + 1);
        const float xs = dt_ldca_f32(xsc + b);
        acc = fmaf(static_cast<float>(dt_dp4a_32(w0, w1, x0, x1)), ws * xs, acc);
      }
    }
    acc = dt_warp_sum(acc);
    if (lane == 0) s_red[warp] = acc;
    __syncthreads();
    if (threadIdx.x == 0) Y[r] = s_red[0] + s_red[1] + s_red[2] + s_red[3];
    if (done + 1 < r_cnt) __syncthreads();
  }
  if constexpr (UsePDL) {
    if (r_cnt < 4 || (r_cnt & 3) != 0) dt_pdl_trigger();
  }
}

#if defined(YSKN_HIP_RDNA4)
using dt_v4i_hip = int __attribute__((ext_vector_type(4)));
using dt_v4u_ab_hip = unsigned int __attribute__((ext_vector_type(4)));
__device__ __forceinline__ int4 dt_nt_i4_hip(const int4* p) {
  const dt_v4i_hip v = __builtin_nontemporal_load(reinterpret_cast<const dt_v4i_hip*>(p));
  return make_int4(v[0], v[1], v[2], v[3]);
}
__device__ __forceinline__ uint4 dt_nt_u4_ab_hip(const uint4* p) {
  const dt_v4u_ab_hip v = __builtin_nontemporal_load(reinterpret_cast<const dt_v4u_ab_hip*>(p));
  return make_uint4(v[0], v[1], v[2], v[3]);
}

__device__ __forceinline__ int dt_dp4_u4_hip(int4 wv, int4 xv) {
  int d = 0;
  d = yskn_hip::dp4a_ss(wv.x, xv.x, d);
  d = yskn_hip::dp4a_ss(wv.y, xv.y, d);
  d = yskn_hip::dp4a_ss(wv.z, xv.z, d);
  d = yskn_hip::dp4a_ss(wv.w, xv.w, d);
  d += __shfl_xor_sync(0xffffffffu, d, 1);
  return d;
}

// 512B-burst register-resident-X Q8_32 M=1 GEMV for K=2048 (0 activation loads in row loop!)
__global__ void __launch_bounds__(128, 8) k_dt_gemv_q8_m1_k2048_hip(
    const int8_t* __restrict__ Wq, const __half* __restrict__ Ws,
    const int32_t* __restrict__ qx, const float* __restrict__ xsc,
    float* __restrict__ Y, int N) {
  const int bid    = static_cast<int>(blockIdx.x);
  const int gdim   = static_cast<int>(gridDim.x);
  const int warp   = threadIdx.x >> 5;
  const int lane   = threadIdx.x & 31;
  const int b_lane = lane >> 1;  // 0..15
  const int h      = lane & 1;   // 0..1

  const int base_r = N / gdim;
  const int rem_r  = N % gdim;
  const int r0     = bid * base_r + min(bid, rem_r);
  const int r_end  = r0 + base_r + (bid < rem_r ? 1 : 0);

  const int4* X_i4 = reinterpret_cast<const int4*>(qx);
  const int4 x0 = X_i4[(0  + b_lane) * 2 + h];
  const int4 x1 = X_i4[(16 + b_lane) * 2 + h];
  const int4 x2 = X_i4[(32 + b_lane) * 2 + h];
  const int4 x3 = X_i4[(48 + b_lane) * 2 + h];
  const float xs0 = xsc[0  + b_lane];
  const float xs1 = xsc[16 + b_lane];
  const float xs2 = xsc[32 + b_lane];
  const float xs3 = xsc[48 + b_lane];

  const int4* W_i4 = reinterpret_cast<const int4*>(Wq);
  for (int r = r0 + warp; r < r_end; r += 4) {
    const int4*   wp = W_i4 + static_cast<size_t>(r) * 128;
    const __half* sp = Ws   + static_cast<size_t>(r) * 64;
    const int4 w0 = dt_nt_i4_hip(wp + (0  + b_lane) * 2 + h);
    const int4 w1 = dt_nt_i4_hip(wp + (16 + b_lane) * 2 + h);
    const int4 w2 = dt_nt_i4_hip(wp + (32 + b_lane) * 2 + h);
    const int4 w3 = dt_nt_i4_hip(wp + (48 + b_lane) * 2 + h);
    const float s0 = __half2float(__ldg(sp + 0  + b_lane));
    const float s1 = __half2float(__ldg(sp + 16 + b_lane));
    const float s2 = __half2float(__ldg(sp + 32 + b_lane));
    const float s3 = __half2float(__ldg(sp + 48 + b_lane));

    float acc = static_cast<float>(dt_dp4_u4_hip(w0, x0)) * (s0 * xs0);
    acc = fmaf(static_cast<float>(dt_dp4_u4_hip(w1, x1)), s1 * xs1, acc);
    acc = fmaf(static_cast<float>(dt_dp4_u4_hip(w2, x2)), s2 * xs2, acc);
    acc = fmaf(static_cast<float>(dt_dp4_u4_hip(w3, x3)), s3 * xs3, acc);
    acc += __shfl_xor_sync(0xffffffffu, acc, 16);
    acc += __shfl_xor_sync(0xffffffffu, acc, 8);
    acc += __shfl_xor_sync(0xffffffffu, acc, 4);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    if (lane == 0) Y[r] = acc;
  }
}

// Fused M=1 Q8_32 K=2048 GEMV (gdn.qkvz) + BF16 [64, 2048] GEMV (gdn.ab) in 1 launch (0-ULP exact!)
__global__ void __launch_bounds__(128, 8) k_dt_gemv_q8_m1_k2048_ab_hip(
    const int8_t* __restrict__ Wq, const __half* __restrict__ Ws,
    const uint16_t* __restrict__ W_ab, const float* __restrict__ x_f32,
    const int32_t* __restrict__ qx, const float* __restrict__ xsc,
    float* __restrict__ Y_qkvz, float* __restrict__ Y_ab, int N) {
  __shared__ float s_ab_red[4];
  const int tid    = threadIdx.x;
  const int bid    = static_cast<int>(blockIdx.x);
  const int gdim   = static_cast<int>(gridDim.x);
  const int warp   = tid >> 5;
  const int lane   = tid & 31;

  if (bid < 64) {
    const float4* xp = reinterpret_cast<const float4*>(x_f32);
    const float4 xa0 = dt_ldca_f4(xp + 2 * tid);
    const float4 xa1 = dt_ldca_f4(xp + 2 * tid + 1);
    const float4 xb0 = dt_ldca_f4(xp + 2 * (tid + 128));
    const float4 xb1 = dt_ldca_f4(xp + 2 * (tid + 128) + 1);
    const uint4* wp  = reinterpret_cast<const uint4*>(W_ab + static_cast<size_t>(bid) * 2048);
    const uint4 w0   = dt_nt_u4_ab_hip(wp + tid);
    const uint4 w1   = dt_nt_u4_ab_hip(wp + tid + 128);
    auto dot8 = [](uint4 wv, float4 a0, float4 a1) {
      return __uint_as_float(wv.x << 16) * a0.x + __uint_as_float(wv.x & 0xFFFF0000u) * a0.y +
             __uint_as_float(wv.y << 16) * a0.z + __uint_as_float(wv.y & 0xFFFF0000u) * a0.w +
             __uint_as_float(wv.z << 16) * a1.x + __uint_as_float(wv.z & 0xFFFF0000u) * a1.y +
             __uint_as_float(wv.w << 16) * a1.z + __uint_as_float(wv.w & 0xFFFF0000u) * a1.w;
    };
    float acc = dt_warp_sum(dot8(w0, xa0, xa1) + dot8(w1, xb0, xb1));
    if (lane == 0) s_ab_red[warp] = acc;
    __syncthreads();
    if (tid == 0) {
      Y_ab[bid] = s_ab_red[0] + s_ab_red[1] + s_ab_red[2] + s_ab_red[3];
    }
  }

  const int b_lane = lane >> 1;  // 0..15
  const int h      = lane & 1;   // 0..1
  const int base_r = N / gdim;
  const int rem_r  = N % gdim;
  const int r0     = bid * base_r + min(bid, rem_r);
  const int r_end  = r0 + base_r + (bid < rem_r ? 1 : 0);

  const int4* X_i4 = reinterpret_cast<const int4*>(qx);
  const int4 x0 = X_i4[(0  + b_lane) * 2 + h];
  const int4 x1 = X_i4[(16 + b_lane) * 2 + h];
  const int4 x2 = X_i4[(32 + b_lane) * 2 + h];
  const int4 x3 = X_i4[(48 + b_lane) * 2 + h];
  const float xs0 = xsc[0  + b_lane];
  const float xs1 = xsc[16 + b_lane];
  const float xs2 = xsc[32 + b_lane];
  const float xs3 = xsc[48 + b_lane];

  const int4* W_i4 = reinterpret_cast<const int4*>(Wq);
  for (int r = r0 + warp; r < r_end; r += 4) {
    const int4*   wp = W_i4 + static_cast<size_t>(r) * 128;
    const __half* sp = Ws   + static_cast<size_t>(r) * 64;
    const int4 w0 = dt_nt_i4_hip(wp + (0  + b_lane) * 2 + h);
    const int4 w1 = dt_nt_i4_hip(wp + (16 + b_lane) * 2 + h);
    const int4 w2 = dt_nt_i4_hip(wp + (32 + b_lane) * 2 + h);
    const int4 w3 = dt_nt_i4_hip(wp + (48 + b_lane) * 2 + h);
    const float s0 = __half2float(__ldg(sp + 0  + b_lane));
    const float s1 = __half2float(__ldg(sp + 16 + b_lane));
    const float s2 = __half2float(__ldg(sp + 32 + b_lane));
    const float s3 = __half2float(__ldg(sp + 48 + b_lane));

    float acc = static_cast<float>(dt_dp4_u4_hip(w0, x0)) * (s0 * xs0);
    acc = fmaf(static_cast<float>(dt_dp4_u4_hip(w1, x1)), s1 * xs1, acc);
    acc = fmaf(static_cast<float>(dt_dp4_u4_hip(w2, x2)), s2 * xs2, acc);
    acc = fmaf(static_cast<float>(dt_dp4_u4_hip(w3, x3)), s3 * xs3, acc);
    acc += __shfl_xor_sync(0xffffffffu, acc, 16);
    acc += __shfl_xor_sync(0xffffffffu, acc, 8);
    acc += __shfl_xor_sync(0xffffffffu, acc, 4);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    if (lane == 0) Y_qkvz[r] = acc;
  }
}

// Fused M=1 dual Q8_32 K=2048 GEMV sharing (qx, xsc): CTAs [0..ctas0) -> W0/Y0, [ctas0..gdim) -> W1/Y1 (0-ULP exact!)
__global__ void __launch_bounds__(128, 8) k_dt_gemv_q8_m1_k2048_pair_hip(
    const int8_t* __restrict__ Wq0, const __half* __restrict__ Ws0, float* __restrict__ Y0, int N0,
    const int8_t* __restrict__ Wq1, const __half* __restrict__ Ws1, float* __restrict__ Y1, int N1,
    const int32_t* __restrict__ qx, const float* __restrict__ xsc, int ctas0) {
  const int bid    = static_cast<int>(blockIdx.x);
  const int gdim   = static_cast<int>(gridDim.x);
  const int warp   = threadIdx.x >> 5;
  const int lane   = threadIdx.x & 31;
  const int b_lane = lane >> 1;  // 0..15
  const int h      = lane & 1;   // 0..1

  const bool is1    = (bid >= ctas0);
  const int8_t* Wq  = is1 ? Wq1 : Wq0;
  const __half* Ws  = is1 ? Ws1 : Ws0;
  float*        Y   = is1 ? Y1  : Y0;
  const int     N   = is1 ? N1  : N0;
  const int lbid    = is1 ? (bid - ctas0) : bid;
  const int lgdim   = is1 ? (gdim - ctas0) : ctas0;

  const int base_r = N / lgdim;
  const int rem_r  = N % lgdim;
  const int r0     = lbid * base_r + min(lbid, rem_r);
  const int r_end  = r0 + base_r + (lbid < rem_r ? 1 : 0);

  const int4* X_i4 = reinterpret_cast<const int4*>(qx);
  const int4 x0 = X_i4[(0  + b_lane) * 2 + h];
  const int4 x1 = X_i4[(16 + b_lane) * 2 + h];
  const int4 x2 = X_i4[(32 + b_lane) * 2 + h];
  const int4 x3 = X_i4[(48 + b_lane) * 2 + h];
  const float xs0 = xsc[0  + b_lane];
  const float xs1 = xsc[16 + b_lane];
  const float xs2 = xsc[32 + b_lane];
  const float xs3 = xsc[48 + b_lane];

  const int4* W_i4 = reinterpret_cast<const int4*>(Wq);
  for (int r = r0 + warp; r < r_end; r += 4) {
    const int4*   wp = W_i4 + static_cast<size_t>(r) * 128;
    const __half* sp = Ws   + static_cast<size_t>(r) * 64;
    const int4 w0 = dt_nt_i4_hip(wp + (0  + b_lane) * 2 + h);
    const int4 w1 = dt_nt_i4_hip(wp + (16 + b_lane) * 2 + h);
    const int4 w2 = dt_nt_i4_hip(wp + (32 + b_lane) * 2 + h);
    const int4 w3 = dt_nt_i4_hip(wp + (48 + b_lane) * 2 + h);
    const float s0 = __half2float(__ldg(sp + 0  + b_lane));
    const float s1 = __half2float(__ldg(sp + 16 + b_lane));
    const float s2 = __half2float(__ldg(sp + 32 + b_lane));
    const float s3 = __half2float(__ldg(sp + 48 + b_lane));

    float acc = static_cast<float>(dt_dp4_u4_hip(w0, x0)) * (s0 * xs0);
    acc = fmaf(static_cast<float>(dt_dp4_u4_hip(w1, x1)), s1 * xs1, acc);
    acc = fmaf(static_cast<float>(dt_dp4_u4_hip(w2, x2)), s2 * xs2, acc);
    acc = fmaf(static_cast<float>(dt_dp4_u4_hip(w3, x3)), s3 * xs3, acc);
    acc += __shfl_xor_sync(0xffffffffu, acc, 16);
    acc += __shfl_xor_sync(0xffffffffu, acc, 8);
    acc += __shfl_xor_sync(0xffffffffu, acc, 4);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    if (lane == 0) Y[r] = acc;
  }
}

// 512B-burst LDS-staged-X Q8_32 M=1 GEMV for K=4096 (gdn_out / qsa_o: 8 bursts overlapped!)
__global__ void __launch_bounds__(128, 6) k_dt_gemv_q8_m1_k4096_hip(
    const int8_t* __restrict__ Wq, const __half* __restrict__ Ws,
    const int32_t* __restrict__ qx, const float* __restrict__ xsc,
    float* __restrict__ Y, int N) {
  __shared__ __align__(16) int4 s_qx[256];
  __shared__ float s_xsc[128];

  const int tid    = threadIdx.x;
  const int bid    = static_cast<int>(blockIdx.x);
  const int gdim   = static_cast<int>(gridDim.x);
  const int warp   = tid >> 5;
  const int lane   = tid & 31;
  const int b_lane = lane >> 1;  // 0..15
  const int h      = lane & 1;   // 0..1

  const int4* X_i4 = reinterpret_cast<const int4*>(qx);
  s_qx[tid]       = X_i4[tid];
  s_qx[tid + 128] = X_i4[tid + 128];
  s_xsc[tid]      = xsc[tid];
  __syncthreads();

  const int base_r = N / gdim;
  const int rem_r  = N % gdim;
  const int r0     = bid * base_r + min(bid, rem_r);
  const int r_end  = r0 + base_r + (bid < rem_r ? 1 : 0);

  const int4* W_i4 = reinterpret_cast<const int4*>(Wq);
  for (int r = r0 + warp; r < r_end; r += 4) {
    const int4*   wp = W_i4 + static_cast<size_t>(r) * 256;
    const __half* sp = Ws   + static_cast<size_t>(r) * 128;

    const int4 w0 = dt_nt_i4_hip(wp + (0  + b_lane) * 2 + h);
    const int4 w1 = dt_nt_i4_hip(wp + (16 + b_lane) * 2 + h);
    const int4 w2 = dt_nt_i4_hip(wp + (32 + b_lane) * 2 + h);
    const int4 w3 = dt_nt_i4_hip(wp + (48 + b_lane) * 2 + h);
    const int4 w4 = dt_nt_i4_hip(wp + (64 + b_lane) * 2 + h);
    const int4 w5 = dt_nt_i4_hip(wp + (80 + b_lane) * 2 + h);
    const int4 w6 = dt_nt_i4_hip(wp + (96 + b_lane) * 2 + h);
    const int4 w7 = dt_nt_i4_hip(wp + (112 + b_lane) * 2 + h);
    const float s0 = __half2float(__ldg(sp + 0   + b_lane));
    const float s1 = __half2float(__ldg(sp + 16  + b_lane));
    const float s2 = __half2float(__ldg(sp + 32  + b_lane));
    const float s3 = __half2float(__ldg(sp + 48  + b_lane));
    const float s4 = __half2float(__ldg(sp + 64  + b_lane));
    const float s5 = __half2float(__ldg(sp + 80  + b_lane));
    const float s6 = __half2float(__ldg(sp + 96  + b_lane));
    const float s7 = __half2float(__ldg(sp + 112 + b_lane));

    float acc = static_cast<float>(dt_dp4_u4_hip(w0, s_qx[(0   + b_lane) * 2 + h])) * (s0 * s_xsc[0   + b_lane]);
    acc = fmaf(static_cast<float>(dt_dp4_u4_hip(w1, s_qx[(16  + b_lane) * 2 + h])), s1 * s_xsc[16  + b_lane], acc);
    acc = fmaf(static_cast<float>(dt_dp4_u4_hip(w2, s_qx[(32  + b_lane) * 2 + h])), s2 * s_xsc[32  + b_lane], acc);
    acc = fmaf(static_cast<float>(dt_dp4_u4_hip(w3, s_qx[(48  + b_lane) * 2 + h])), s3 * s_xsc[48  + b_lane], acc);
    acc = fmaf(static_cast<float>(dt_dp4_u4_hip(w4, s_qx[(64  + b_lane) * 2 + h])), s4 * s_xsc[64  + b_lane], acc);
    acc = fmaf(static_cast<float>(dt_dp4_u4_hip(w5, s_qx[(80  + b_lane) * 2 + h])), s5 * s_xsc[80  + b_lane], acc);
    acc = fmaf(static_cast<float>(dt_dp4_u4_hip(w6, s_qx[(96  + b_lane) * 2 + h])), s6 * s_xsc[96  + b_lane], acc);
    acc = fmaf(static_cast<float>(dt_dp4_u4_hip(w7, s_qx[(112 + b_lane) * 2 + h])), s7 * s_xsc[112 + b_lane], acc);
    acc += __shfl_xor_sync(0xffffffffu, acc, 16);
    acc += __shfl_xor_sync(0xffffffffu, acc, 8);
    acc += __shfl_xor_sync(0xffffffffu, acc, 4);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    if (lane == 0) Y[r] = acc;
  }
}

// 1-Kernel 64-CTA x 256-thr Fused M=1 Q8_32 HC_pre (down[256,8192] + inj[4,8192] + split-phase barrier + up[8192,256] + Q8 quant)
__global__ void __launch_bounds__(256, 2) k_dt_hc_pre_fused_q8_m1_hip(
    const int8_t* __restrict__ Wd_q, const __half* __restrict__ Wd_s,
    const uint16_t* __restrict__ W_inj,
    const int8_t* __restrict__ Wu_q, const __half* __restrict__ Wu_s,
    const float* __restrict__ Hn, const int32_t* __restrict__ Hn_qx, const float* __restrict__ Hn_xsc,
    float* __restrict__ x_out, __half* __restrict__ x_h_out, float* __restrict__ inj_out,
    int32_t* __restrict__ x_qx_out, float* __restrict__ x_xsc_out,
    uint32_t* __restrict__ bar_cnt, uint32_t* __restrict__ bar_gen,
    float* __restrict__ part_buf) {
  __shared__ float s_down[4][4];
  __shared__ __align__(16) int32_t s_qx[64];
  __shared__ float s_xsc[8];
  __shared__ float s_d[4][32];
  __shared__ uint32_t s_gen;

  const int bid    = static_cast<int>(blockIdx.x);  // 0..63
  const int tid    = threadIdx.x;                   // 0..255
  const int warp   = tid >> 5;                      // 0..7
  const int lane   = tid & 31;                      // 0..31

  if (tid == 0) s_gen = dt_ld_acq_u32(bar_gen);
  __syncthreads();
  const uint32_t gen = s_gen;
  const int cur_slot = static_cast<int>(gen & 3u);
  float* slot_p      = part_buf + cur_slot * 512;

  // Stage 1: HC_down [256, 8192] (4 rows/CTA, 2 warp-groups x 2 passes reusing Hn_qx x0..x3 in regs!)
  {
    const int grp    = warp >> 2;  // 0..1
    const int lwarp  = warp & 3;   // 0..3 (each owns 2048 cols = 64 Q8 blocks)
    const int b_lane = lane >> 1;  // 0..15
    const int h      = lane & 1;   // 0..1
    const int kb0    = lwarp * 64;

    const int4* X_i4 = reinterpret_cast<const int4*>(Hn_qx);
    const int4 x0 = X_i4[(kb0 + 0  + b_lane) * 2 + h];
    const int4 x1 = X_i4[(kb0 + 16 + b_lane) * 2 + h];
    const int4 x2 = X_i4[(kb0 + 32 + b_lane) * 2 + h];
    const int4 x3 = X_i4[(kb0 + 48 + b_lane) * 2 + h];
    const float xs0 = Hn_xsc[kb0 + 0  + b_lane];
    const float xs1 = Hn_xsc[kb0 + 16 + b_lane];
    const float xs2 = Hn_xsc[kb0 + 32 + b_lane];
    const float xs3 = Hn_xsc[kb0 + 48 + b_lane];

    const int4* W_i4 = reinterpret_cast<const int4*>(Wd_q);
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int row = bid * 4 + pass * 2 + grp;
      const int4*   wp = W_i4 + static_cast<size_t>(row) * 512;
      const __half* sp = Wd_s + static_cast<size_t>(row) * 256;
      const int4 w0 = dt_nt_i4_hip(wp + (kb0 + 0  + b_lane) * 2 + h);
      const int4 w1 = dt_nt_i4_hip(wp + (kb0 + 16 + b_lane) * 2 + h);
      const int4 w2 = dt_nt_i4_hip(wp + (kb0 + 32 + b_lane) * 2 + h);
      const int4 w3 = dt_nt_i4_hip(wp + (kb0 + 48 + b_lane) * 2 + h);
      const float s0 = __half2float(__ldg(sp + kb0 + 0  + b_lane));
      const float s1 = __half2float(__ldg(sp + kb0 + 16 + b_lane));
      const float s2 = __half2float(__ldg(sp + kb0 + 32 + b_lane));
      const float s3 = __half2float(__ldg(sp + kb0 + 48 + b_lane));

      float acc = static_cast<float>(dt_dp4_u4_hip(w0, x0)) * (s0 * xs0);
      acc = fmaf(static_cast<float>(dt_dp4_u4_hip(w1, x1)), s1 * xs1, acc);
      acc = fmaf(static_cast<float>(dt_dp4_u4_hip(w2, x2)), s2 * xs2, acc);
      acc = fmaf(static_cast<float>(dt_dp4_u4_hip(w3, x3)), s3 * xs3, acc);
      acc += __shfl_xor_sync(0xffffffffu, acc, 16);
      acc += __shfl_xor_sync(0xffffffffu, acc, 8);
      acc += __shfl_xor_sync(0xffffffffu, acc, 4);
      acc += __shfl_xor_sync(0xffffffffu, acc, 2);
      if (lane == 0) s_down[pass * 2 + grp][lwarp] = acc;
    }

    // Balanced 1/64-CTA deterministic W_inj [4, 8192] partial (zero atomics!)
    if (W_inj != nullptr && inj_out != nullptr && (warp & 1) == 0) {
      const int inj_r = warp >> 1;  // 0..3
      float acc_i = 0.0f;
      if (lane < 16) {
        const int u4_i = bid * 16 + lane;
        const float4* xp = reinterpret_cast<const float4*>(Hn);
        const float4 a0 = dt_ldca_f4(xp + 2 * u4_i + 0);
        const float4 a1 = dt_ldca_f4(xp + 2 * u4_i + 1);
        const uint4 wv  = dt_nt_u4_ab_hip(reinterpret_cast<const uint4*>(W_inj + static_cast<size_t>(inj_r) * 8192) + u4_i);
        acc_i = __uint_as_float(wv.x << 16) * a0.x + __uint_as_float(wv.x & 0xFFFF0000u) * a0.y +
                __uint_as_float(wv.y << 16) * a0.z + __uint_as_float(wv.y & 0xFFFF0000u) * a0.w +
                __uint_as_float(wv.z << 16) * a1.x + __uint_as_float(wv.z & 0xFFFF0000u) * a1.y +
                __uint_as_float(wv.w << 16) * a1.z + __uint_as_float(wv.w & 0xFFFF0000u) * a1.w;
      }
      acc_i = dt_warp_sum(acc_i);
      if (lane == 0) {
        __hip_atomic_store(slot_p + 256 + inj_r * 64 + bid, acc_i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      }
    }
  }
  __syncthreads();

  if (tid < 4) {
    const float v = (s_down[tid][0] + s_down[tid][1] + s_down[tid][2] + s_down[tid][3]) * 0.25f;
    const float act = v / (1.0f + expf(-v));
    __hip_atomic_store(slot_p + bid * 4 + tid, act, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  }
  __threadfence();
  __syncthreads();

  // Stage 2: Split-phase 64-CTA grid barrier hiding W_up Stream-0 NT prefetch!
  if (tid == 0) {
    const uint32_t arrived = __hip_atomic_fetch_add(
        reinterpret_cast<unsigned*>(bar_cnt), 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
    if (arrived == 64u) {
      __hip_atomic_store(reinterpret_cast<unsigned*>(bar_cnt), 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      __hip_atomic_store(reinterpret_cast<unsigned*>(bar_gen), gen + 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
  }

  const int c_base = bid * 32;
  const int half_w = lane >> 4;   // 0..1
  const int sub    = lane & 15;   // 0..15
  const int blk    = sub >> 1;    // 0..7
  const int c0     = c_base + warp * 4 + half_w;
  const int c1     = c0 + 2;
  const int4* Wu_i4 = reinterpret_cast<const int4*>(Wu_q);

  int4  wa = dt_nt_i4_hip(Wu_i4 + static_cast<size_t>(c0) * 16 + sub);
  int4  wb = dt_nt_i4_hip(Wu_i4 + static_cast<size_t>(c1) * 16 + sub);
  float sa = __half2float(__ldg(Wu_s + static_cast<size_t>(c0) * 8 + blk));
  float sb = __half2float(__ldg(Wu_s + static_cast<size_t>(c1) * 8 + blk));

  if (tid == 0) {
    while (__hip_atomic_load(reinterpret_cast<const unsigned*>(bar_gen), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) == gen) {}
  }
  __syncthreads();

  // Stage 3: Load lo[256] -> in-warp Q8_32 quant into s_qx/s_xsc + finish W_inj (bid < 4)
  {
    const float v   = __hip_atomic_load(slot_p + tid, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    const float am  = dt_warp_max(fabsf(v));
    const float sc  = am * (1.0f / 127.0f);
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    const int qi    = max(-127, min(127, __float2int_rn(v * inv)));
    const uint32_t q0 = static_cast<uint32_t>(qi) & 0xFFu;
    const uint32_t q1 = __shfl_down_sync(0xffffffffu, q0, 1);
    const uint32_t q2 = __shfl_down_sync(0xffffffffu, q0, 2);
    const uint32_t q3 = __shfl_down_sync(0xffffffffu, q0, 3);
    if ((lane & 3) == 0) {
      s_qx[warp * 8 + (lane >> 2)] = static_cast<int32_t>(q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
    }
    if (lane == 0) s_xsc[warp] = sc;

    if (W_inj != nullptr && inj_out != nullptr && bid < 4 && warp == 0) {
      float si = __hip_atomic_load(slot_p + 256 + bid * 64 + lane, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) +
                 __hip_atomic_load(slot_p + 256 + bid * 64 + 32 + lane, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      si = dt_warp_sum(si) * 0.25f;
      if (lane == 0) inj_out[bid] = 2.0f / (1.0f + expf(-si));
    }
  }
  __syncthreads();

  // Stage 4: Pipelined 4-stream HC_up [8192, 256] + sigmoid*Hn + 4-stream mean + optional Q8 quant!
  const int4 xv  = reinterpret_cast<const int4*>(s_qx)[sub];
  const float xs = s_xsc[blk];

  #pragma unroll
  for (int s = 0; s < 4; ++s) {
    int4 wa_n, wb_n;
    float sa_n = 0.0f, sb_n = 0.0f;
    if (s < 3) {
      const size_t rn0 = static_cast<size_t>((s + 1) * 2048 + c0);
      const size_t rn1 = static_cast<size_t>((s + 1) * 2048 + c1);
      wa_n = dt_nt_i4_hip(Wu_i4 + rn0 * 16 + sub);
      wb_n = dt_nt_i4_hip(Wu_i4 + rn1 * 16 + sub);
      sa_n = __half2float(__ldg(Wu_s + rn0 * 8 + blk));
      sb_n = __half2float(__ldg(Wu_s + rn1 * 8 + blk));
    }
    int da = 0, db = 0;
    da = yskn_hip::dp4a_ss(wa.x, xv.x, da); da = yskn_hip::dp4a_ss(wa.y, xv.y, da);
    da = yskn_hip::dp4a_ss(wa.z, xv.z, da); da = yskn_hip::dp4a_ss(wa.w, xv.w, da);
    db = yskn_hip::dp4a_ss(wb.x, xv.x, db); db = yskn_hip::dp4a_ss(wb.y, xv.y, db);
    db = yskn_hip::dp4a_ss(wb.z, xv.z, db); db = yskn_hip::dp4a_ss(wb.w, xv.w, db);
    da += __shfl_xor_sync(0xffffffffu, da, 1);
    db += __shfl_xor_sync(0xffffffffu, db, 1);
    float fa = static_cast<float>(da) * (sa * xs);
    float fb = static_cast<float>(db) * (sb * xs);
    #pragma unroll
    for (int o = 2; o <= 8; o <<= 1) {
      fa += __shfl_xor_sync(0xffffffffu, fa, o);
      fb += __shfl_xor_sync(0xffffffffu, fb, o);
    }
    if (sub == 0) {
      s_d[s][warp * 4 + half_w]     = fa;
      s_d[s][warp * 4 + 2 + half_w] = fb;
    }
    if (s < 3) { wa = wa_n; wb = wb_n; sa = sa_n; sb = sb_n; }
  }
  __syncthreads();

  if (tid < 32) {
    const int co = c_base + tid;
    float sum = (1.0f / (1.0f + expf(-s_d[0][tid]))) * Hn[co + 0 * 2048];
    sum = fmaf(1.0f / (1.0f + expf(-s_d[1][tid])), Hn[co + 1 * 2048], sum);
    sum = fmaf(1.0f / (1.0f + expf(-s_d[2][tid])), Hn[co + 2 * 2048], sum);
    sum = fmaf(1.0f / (1.0f + expf(-s_d[3][tid])), Hn[co + 3 * 2048], sum);
    const float out_v = 0.25f * sum;
    x_out[co] = out_v;
    if (x_h_out) x_h_out[co] = __float2half_rn(out_v);
    if (x_qx_out && x_xsc_out) {
      const float am  = dt_warp_max(fabsf(out_v));
      const float sc  = am * (1.0f / 127.0f);
      const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
      const int qi    = max(-127, min(127, __float2int_rn(out_v * inv)));
      const uint32_t q0 = static_cast<uint32_t>(qi) & 0xFFu;
      const uint32_t q1 = __shfl_down_sync(0xffffffffu, q0, 1);
      const uint32_t q2 = __shfl_down_sync(0xffffffffu, q0, 2);
      const uint32_t q3 = __shfl_down_sync(0xffffffffu, q0, 3);
      if ((tid & 3) == 0) {
        x_qx_out[bid * 8 + (tid >> 2)] =
            static_cast<int32_t>(q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
      }
      if (tid == 0) x_xsc_out[bid] = sc;
    }
  }
}

// 512B-burst 4-row/warp register-resident-X Q8_32 M=1 GEMV for K=512 (sh_down!)
__global__ void __launch_bounds__(128, 8) k_dt_gemv_q8_m1_k512_hip(
    const int8_t* __restrict__ Wq, const __half* __restrict__ Ws,
    const int32_t* __restrict__ qx, const float* __restrict__ xsc,
    float* __restrict__ Y, int N) {
  const int warp   = threadIdx.x >> 5;
  const int lane   = threadIdx.x & 31;
  const int b_lane = lane >> 1;  // 0..15
  const int h      = lane & 1;   // 0..1
  const int r0     = static_cast<int>(blockIdx.x) * 16 + warp * 4;
  if (r0 >= N) return;

  const int4  x0  = reinterpret_cast<const int4*>(qx)[b_lane * 2 + h];
  const float xs0 = xsc[b_lane];
  const int4* W_i4 = reinterpret_cast<const int4*>(Wq);

  if (r0 + 3 < N) {
    const int4*   wp0 = W_i4 + static_cast<size_t>(r0) * 32;
    const __half* sp0 = Ws   + static_cast<size_t>(r0) * 16;
    const int4 w0 = dt_nt_i4_hip(wp0 + 0 * 32 + b_lane * 2 + h);
    const int4 w1 = dt_nt_i4_hip(wp0 + 1 * 32 + b_lane * 2 + h);
    const int4 w2 = dt_nt_i4_hip(wp0 + 2 * 32 + b_lane * 2 + h);
    const int4 w3 = dt_nt_i4_hip(wp0 + 3 * 32 + b_lane * 2 + h);
    float a0 = static_cast<float>(dt_dp4_u4_hip(w0, x0)) * (__half2float(__ldg(sp0 + 0 * 16 + b_lane)) * xs0);
    float a1 = static_cast<float>(dt_dp4_u4_hip(w1, x0)) * (__half2float(__ldg(sp0 + 1 * 16 + b_lane)) * xs0);
    float a2 = static_cast<float>(dt_dp4_u4_hip(w2, x0)) * (__half2float(__ldg(sp0 + 2 * 16 + b_lane)) * xs0);
    float a3 = static_cast<float>(dt_dp4_u4_hip(w3, x0)) * (__half2float(__ldg(sp0 + 3 * 16 + b_lane)) * xs0);
    #pragma unroll
    for (int o = 16; o >= 2; o >>= 1) {
      a0 += __shfl_xor_sync(0xffffffffu, a0, o);
      a1 += __shfl_xor_sync(0xffffffffu, a1, o);
      a2 += __shfl_xor_sync(0xffffffffu, a2, o);
      a3 += __shfl_xor_sync(0xffffffffu, a3, o);
    }
    if (lane == 0) { Y[r0 + 0] = a0; Y[r0 + 1] = a1; Y[r0 + 2] = a2; Y[r0 + 3] = a3; }
  } else {
    for (int rr = 0; rr < 4 && r0 + rr < N; ++rr) {
      const int4 w = dt_nt_i4_hip(W_i4 + static_cast<size_t>(r0 + rr) * 32 + b_lane * 2 + h);
      float a = static_cast<float>(dt_dp4_u4_hip(w, x0)) * (__half2float(__ldg(Ws + static_cast<size_t>(r0 + rr) * 16 + b_lane)) * xs0);
      #pragma unroll
      for (int o = 16; o >= 2; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
      if (lane == 0) Y[r0 + rr] = a;
    }
  }
}
#endif

// ---- Q8_32 M=2..8 INT8 Tensor Core (mma.m16n8k32, L2::evict_first, 4-SHFL transpose, uint2 scale prefetch!) ----
//   - KW == 1: 1 warp/CTA = 16 rows/CTA (16 CTAs/SM = 512 thr/SM, zero SMEM -> gdn.qkvz 768 CTAs, qsa.qkv 576 CTAs!)
//   - KW == 4: 4 warps/CTA Split-K=4 on 16 rows/CTA (6 CTAs/SM = 768 thr/SM -> gdn.out/qsa.o/sh!)
template <int KW, bool UsePDL>
__global__ void __launch_bounds__(KW * 32, KW == 1 ? 16 : 6)
k_dt_gemv_q8_tc_m8(
    const int8_t* __restrict__ Wq, const __half* __restrict__ Ws,
    const int32_t* qx, const float* xsc,
    float* __restrict__ Y, int N, int K, int T) {
#if !Q4_HAS_SM80
  // V100 (sm_70) & AMD RDNA 3/4 delayed-reduction dp4a/sudot4 path:
  //   1 lane per 32-elem Q8 block, 2 rows/pass per warp (2x X reuse), 1 final warp_sum per row!
  //   Zero MMA transpose/emulation shuffles, zero s_red SMEM, zero __syncthreads()!
  const int warp   = threadIdx.x >> 5;
  const int lane   = threadIdx.x & 31;
  const int r_base = static_cast<int>(blockIdx.x) * 16;
  if (r_base >= N) return;

  const int blks   = K >> 5;
  const int row_i4 = blks * 2;
  const int4* W_i4 = reinterpret_cast<const int4*>(Wq);
  const int4* X_i4 = reinterpret_cast<const int4*>(qx);

  constexpr int ROWS_PER_WARP = 16 / KW;  // 16 for KW=1, 4 for KW=4
  const int rw_base = r_base + warp * ROWS_PER_WARP;

  for (int rp = 0; rp < ROWS_PER_WARP; rp += 2) {
    const int ra = rw_base + rp;
    if (ra >= N) break;
    const int rb = ra + 1;
    const bool ok_b = (rb < N);
    const int4*   wa_p = W_i4 + static_cast<size_t>(ra) * row_i4;
    const __half* sa_p = Ws   + static_cast<size_t>(ra) * blks;
    const int4*   wb_p = ok_b ? (wa_p + row_i4) : nullptr;
    const __half* sb_p = ok_b ? (sa_p + blks)   : nullptr;

    float acc_a[8], acc_b[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) { acc_a[t] = 0.0f; acc_b[t] = 0.0f; }

    #pragma unroll 1
    for (int b = lane; b < blks; b += 32) {
      const int4 wa0 = dt_ldl2pf_i4(wa_p + 2 * b + 0);
      const int4 wa1 = dt_ldl2pf_i4(wa_p + 2 * b + 1);
      const float wsa = __half2float(__ldg(sa_p + b));
      int4 wb0 = make_int4(0, 0, 0, 0), wb1 = make_int4(0, 0, 0, 0);
      float wsb = 0.0f;
      if (ok_b) {
        wb0 = dt_ldl2pf_i4(wb_p + 2 * b + 0);
        wb1 = dt_ldl2pf_i4(wb_p + 2 * b + 1);
        wsb = __half2float(__ldg(sb_p + b));
      }
      #pragma unroll
      for (int t = 0; t < 8; ++t) {
        if (t < T) {
          const int4 x0 = dt_ldca_i4(X_i4 + static_cast<size_t>(t) * row_i4 + 2 * b + 0);
          const int4 x1 = dt_ldca_i4(X_i4 + static_cast<size_t>(t) * row_i4 + 2 * b + 1);
          const float xs = dt_ldca_f32(xsc + static_cast<size_t>(t) * blks + b);
          acc_a[t] = fmaf(static_cast<float>(q4_dp4a_32(wa0, wa1, x0, x1)), wsa * xs, acc_a[t]);
          if (ok_b) {
            acc_b[t] = fmaf(static_cast<float>(q4_dp4a_32(wb0, wb1, x0, x1)), wsb * xs, acc_b[t]);
          }
        }
      }
    }
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
      if (t < T) {
        const float sa = dt_warp_sum(acc_a[t]);
        if (lane == 0) Y[static_cast<size_t>(t) * N + ra] = sa;
        if (ok_b) {
          const float sb = dt_warp_sum(acc_b[t]);
          if (lane == 0) Y[static_cast<size_t>(t) * N + rb] = sb;
        }
      }
    }
  }
#else
  const int warp   = threadIdx.x >> 5;
  const int lane   = threadIdx.x & 31;
  const int gi     = lane >> 2;
  const int tig    = lane & 3;
  const int c0     = 2 * tig;
  const int c1     = c0 + 1;
  const int r_base = static_cast<int>(blockIdx.x) * 16;
  if (r_base >= N) return;

  const int r0     = r_base + gi;
  const int r1     = r0 + 8;
  const bool ok0   = (r0 < N);
  const bool ok1   = (r1 < N);
  const int blks   = K >> 5;
  const int u4_str = blks * 2;
  const int k4_str = K >> 2;
  const int bk_step = blks / KW;
  const int bk_beg  = warp * bk_step;
  const int bk_end  = bk_beg + bk_step;

  const uint4* W_u4 = reinterpret_cast<const uint4*>(Wq);
  const uint4* wp0  = ok0 ? (W_u4 + static_cast<size_t>(r0) * u4_str) : nullptr;
  const uint4* wp1  = ok1 ? (W_u4 + static_cast<size_t>(r1) * u4_str) : nullptr;
  const __half* sp0 = ok0 ? (Ws + static_cast<size_t>(r0) * blks) : nullptr;
  const __half* sp1 = ok1 ? (Ws + static_cast<size_t>(r1) * blks) : nullptr;

  // Pre-PDL 128-bit streaming weight (L2::evict_first) + 4-block uint2 scale prefetch!
  uint4 w0_l = (bk_beg < bk_end && ok0) ? dt_ldl2pf_u4(wp0 + bk_beg * 2 + tig) : make_uint4(0, 0, 0, 0);
  uint4 w1_l = (bk_beg < bk_end && ok1) ? dt_ldl2pf_u4(wp1 + bk_beg * 2 + tig) : make_uint4(0, 0, 0, 0);
  uint2 qs0  = (bk_beg < bk_end && ok0 && (bk_step & 3) == 0)
                   ? __ldg(reinterpret_cast<const uint2*>(sp0 + bk_beg))
                   : make_uint2(0u, 0u);
  uint2 qs1  = (bk_beg < bk_end && ok1 && (bk_step & 3) == 0)
                   ? __ldg(reinterpret_cast<const uint2*>(sp1 + bk_beg))
                   : make_uint2(0u, 0u);
  if constexpr (UsePDL) dt_pdl_wait();

  const uint32_t* qx_u32 = reinterpret_cast<const uint32_t*>(qx);
  const uint32_t* xrow   = (gi < T) ? (qx_u32 + static_cast<size_t>(gi) * k4_str) : nullptr;

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  if ((bk_step & 3) == 0) {
    for (int bk = bk_beg; bk < bk_end; bk += 4) {
      const float4 xs0_v = (c0 < T)
          ? dt_ldca_f4(reinterpret_cast<const float4*>(xsc + static_cast<size_t>(c0) * blks + bk))
          : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      const float4 xs1_v = (c1 < T)
          ? dt_ldca_f4(reinterpret_cast<const float4*>(xsc + static_cast<size_t>(c1) * blks + bk))
          : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      const float2 sc0_p0 = __half22float2(dt_u32_h2(qs0.x));
      const float2 sc0_p1 = __half22float2(dt_u32_h2(qs0.y));
      const float2 sc1_p0 = __half22float2(dt_u32_h2(qs1.x));
      const float2 sc1_p1 = __half22float2(dt_u32_h2(qs1.y));
      // Issue second 2-block pair + next iteration's scales while computing first 2-block pair!
      uint4 w0_p1 = ok0 ? dt_ldl2pf_u4(wp0 + (bk + 2) * 2 + tig) : make_uint4(0, 0, 0, 0);
      uint4 w1_p1 = ok1 ? dt_ldl2pf_u4(wp1 + (bk + 2) * 2 + tig) : make_uint4(0, 0, 0, 0);
      if (bk + 4 < bk_end) {
        if (ok0) qs0 = __ldg(reinterpret_cast<const uint2*>(sp0 + bk + 4));
        if (ok1) qs1 = __ldg(reinterpret_cast<const uint2*>(sp1 + bk + 4));
      }
      {
        const uint4 tw0 = dt_transpose4x4_u4(w0_l, tig);
        const uint4 tw1 = dt_transpose4x4_u4(w1_l, tig);
        if (bk + 4 < bk_end) {
          if (ok0) w0_l = dt_ldl2pf_u4(wp0 + (bk + 4) * 2 + tig);
          if (ok1) w1_l = dt_ldl2pf_u4(wp1 + (bk + 4) * 2 + tig);
        }
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
          unsigned A[4] = {
              (s == 0) ? tw0.x : tw0.z, (s == 0) ? tw1.x : tw1.z,
              (s == 0) ? tw0.y : tw0.w, (s == 0) ? tw1.y : tw1.w
          };
          const int off = (bk + s) * 8;
          const uint2 B = make_uint2(xrow ? dt_ldca_u32(xrow + off + tig) : 0u,
                                     xrow ? dt_ldca_u32(xrow + off + 4 + tig) : 0u);
          int d[4] = {0, 0, 0, 0};
          dt_lno_mma_s8(d, A, B);
          const float ws0 = (s == 0) ? sc0_p0.x : sc0_p0.y;
          const float ws1 = (s == 0) ? sc1_p0.x : sc1_p0.y;
          const float xs0 = (s == 0) ? xs0_v.x  : xs0_v.y;
          const float xs1 = (s == 0) ? xs1_v.x  : xs1_v.y;
          acc0 = fmaf(static_cast<float>(d[0]), ws0 * xs0, acc0);
          acc1 = fmaf(static_cast<float>(d[1]), ws0 * xs1, acc1);
          acc2 = fmaf(static_cast<float>(d[2]), ws1 * xs0, acc2);
          acc3 = fmaf(static_cast<float>(d[3]), ws1 * xs1, acc3);
        }
      }
      {
        const uint4 tw0 = dt_transpose4x4_u4(w0_p1, tig);
        const uint4 tw1 = dt_transpose4x4_u4(w1_p1, tig);
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
          unsigned A[4] = {
              (s == 0) ? tw0.x : tw0.z, (s == 0) ? tw1.x : tw1.z,
              (s == 0) ? tw0.y : tw0.w, (s == 0) ? tw1.y : tw1.w
          };
          const int off = (bk + 2 + s) * 8;
          const uint2 B = make_uint2(xrow ? dt_ldca_u32(xrow + off + tig) : 0u,
                                     xrow ? dt_ldca_u32(xrow + off + 4 + tig) : 0u);
          int d[4] = {0, 0, 0, 0};
          dt_lno_mma_s8(d, A, B);
          const float ws0 = (s == 0) ? sc0_p1.x : sc0_p1.y;
          const float ws1 = (s == 0) ? sc1_p1.x : sc1_p1.y;
          const float xs0 = (s == 0) ? xs0_v.z  : xs0_v.w;
          const float xs1 = (s == 0) ? xs1_v.z  : xs1_v.w;
          acc0 = fmaf(static_cast<float>(d[0]), ws0 * xs0, acc0);
          acc1 = fmaf(static_cast<float>(d[1]), ws0 * xs1, acc1);
          acc2 = fmaf(static_cast<float>(d[2]), ws1 * xs0, acc2);
          acc3 = fmaf(static_cast<float>(d[3]), ws1 * xs1, acc3);
        }
      }
    }
  } else {
    for (int bk = bk_beg; bk < bk_end; bk += 2) {
      uint4 nw0 = make_uint4(0, 0, 0, 0), nw1 = make_uint4(0, 0, 0, 0);
      if (bk + 2 < bk_end) {
        if (ok0) nw0 = dt_ldl2pf_u4(wp0 + (bk + 2) * 2 + tig);
        if (ok1) nw1 = dt_ldl2pf_u4(wp1 + (bk + 2) * 2 + tig);
      }
      const uint4 tw0 = dt_transpose4x4_u4(w0_l, tig);
      const uint4 tw1 = dt_transpose4x4_u4(w1_l, tig);
      #pragma unroll
      for (int s = 0; s < 2; ++s) {
        unsigned A[4] = {
            (s == 0) ? tw0.x : tw0.z, (s == 0) ? tw1.x : tw1.z,
            (s == 0) ? tw0.y : tw0.w, (s == 0) ? tw1.y : tw1.w
        };
        const int b   = bk + s;
        const int off = b * 8;
        const uint2 B = make_uint2(xrow ? dt_ldca_u32(xrow + off + tig) : 0u,
                                   xrow ? dt_ldca_u32(xrow + off + 4 + tig) : 0u);
        int d[4] = {0, 0, 0, 0};
        dt_lno_mma_s8(d, A, B);
        const float ws0 = ok0 ? __half2float(__ldg(sp0 + b)) : 0.0f;
        const float ws1 = ok1 ? __half2float(__ldg(sp1 + b)) : 0.0f;
        const float xs0 = (c0 < T) ? dt_ldca_f32(xsc + static_cast<size_t>(c0) * blks + b) : 0.0f;
        const float xs1 = (c1 < T) ? dt_ldca_f32(xsc + static_cast<size_t>(c1) * blks + b) : 0.0f;
        acc0 = fmaf(static_cast<float>(d[0]), ws0 * xs0, acc0);
        acc1 = fmaf(static_cast<float>(d[1]), ws0 * xs1, acc1);
        acc2 = fmaf(static_cast<float>(d[2]), ws1 * xs0, acc2);
        acc3 = fmaf(static_cast<float>(d[3]), ws1 * xs1, acc3);
      }
      w0_l = nw0; w1_l = nw1;
    }
  }

  if constexpr (KW == 1) {
    if constexpr (UsePDL) dt_pdl_trigger();
    if (ok0) {
      if (c0 < T) Y[static_cast<size_t>(c0) * N + r0] = acc0;
      if (c1 < T) Y[static_cast<size_t>(c1) * N + r0] = acc1;
    }
    if (ok1) {
      if (c0 < T) Y[static_cast<size_t>(c0) * N + r1] = acc2;
      if (c1 < T) Y[static_cast<size_t>(c1) * N + r1] = acc3;
    }
  } else {
    __shared__ float s_red[KW][128];
    s_red[warp][c0 * 16 + gi]     = acc0;
    s_red[warp][c1 * 16 + gi]     = acc1;
    s_red[warp][c0 * 16 + gi + 8] = acc2;
    s_red[warp][c1 * 16 + gi + 8] = acc3;
    __syncthreads();
    if constexpr (UsePDL) dt_pdl_trigger();
    const int tid  = threadIdx.x;
    const int tok  = tid >> 4;
    const int rloc = tid & 15;
    const int row  = r_base + rloc;
    if (tok < T && row < N) {
      float sum = 0.0f;
      #pragma unroll
      for (int w = 0; w < KW; ++w) sum += s_red[w][tid];
      Y[static_cast<size_t>(tok) * N + row] = sum;
    }
  }
#endif
}

// ---- Q8_32 Native FP16 WMMA Prefill GEMM for V100 (sm_70) & AMD RDNA 3/4 (M >= 16, LDS = 7.5 KiB) ----
//   Tile: BM=64 (4 warps x 16 output rows), BN=32 (2 WMMA N-tiles x 16 tokens), BK=32 (1 Q8_32 block), LD=40 halfs.
//   Strictly guarded under #if !Q4_HAS_SM80 -> 0 bytes generated on sm_86/89/120a & YSKN_HIP_RDNA4!
__global__ void __launch_bounds__(128, 4)
k_dt_gemm_q8_wmma_prefill(
    const int8_t* __restrict__ Wq, const __half* __restrict__ Ws,
    const int32_t* __restrict__ qx, const float* __restrict__ xsc,
    float* __restrict__ Y, int N, int K, int T) {
#if !Q4_HAS_SM80
  union SmemQ8Wmma {
    struct {
      __half w[64][40];  // 5120 B (LD=40 halfs, 16B-aligned per row, 0 bank conflicts)
      __half x[32][40];  // 2560 B
    } stage;
    float ep[4][256];    // 4096 B (4 warps x 16x16 FP32 tile)
  };
  __shared__ __align__(16) SmemQ8Wmma sm;

  const int r0   = static_cast<int>(blockIdx.x) * 64;
  const int t0   = static_cast<int>(blockIdx.y) * 32;
  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int blks = K >> 5;
  const int row_u32 = blks * 8;
  const bool has_t1 = (t0 + 16 < T);

  const uint32_t* W_u32  = reinterpret_cast<const uint32_t*>(Wq);
  const uint32_t* qx_u32 = reinterpret_cast<const uint32_t*>(qx);

  Q4WmmaAcc16 acc0, acc1;
  q4_wmma_zero(acc0);
  q4_wmma_zero(acc1);

  for (int b = 0; b < blks; ++b) {
    // Stage 64 W rows x 32 int8 (512 u32 -> 4 u32/thread) scaled by FP16 Ws into FP16 SMEM
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int idx   = tid + it * 128;
      const int row_l = idx >> 3;  // 0..63
      const int k4    = idx & 7;   // 0..7
      const int gr    = r0 + row_l;
      __half2 h01 = __float2half2_rn(0.0f), h23 = __float2half2_rn(0.0f);
      if (gr < N) {
        const uint32_t pk = __ldg(W_u32 + static_cast<size_t>(gr) * row_u32 + b * 8 + k4);
        const __half   ws = __ldg(Ws + static_cast<size_t>(gr) * blks + b);
        q4_i8x4_hscaled_to_h2x2(pk, ws, h01, h23);
      }
      __half2* dst = reinterpret_cast<__half2*>(&sm.stage.w[row_l][k4 * 4]);
      dst[0] = h01;
      dst[1] = h23;
    }
    // Stage 32 X tokens x 32 int8 (256 u32 -> 2 u32/thread) scaled by FP32 xsc into FP16 SMEM
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx   = tid + it * 128;
      const int tok_l = idx >> 3;  // 0..31
      const int k4    = idx & 7;   // 0..7
      const int gt    = t0 + tok_l;
      __half2 h01 = __float2half2_rn(0.0f), h23 = __float2half2_rn(0.0f);
      if (gt < T) {
        const uint32_t pk = dt_ldca_u32(qx_u32 + static_cast<size_t>(gt) * row_u32 + b * 8 + k4);
        const float    xs = dt_ldca_f32(xsc + static_cast<size_t>(gt) * blks + b);
        q4_i8x4_scaled_to_h2x2(pk, xs, h01, h23);
      }
      __half2* dst = reinterpret_cast<__half2*>(&sm.stage.x[tok_l][k4 * 4]);
      dst[0] = h01;
      dst[1] = h23;
    }
    __syncthreads();

    #pragma unroll
    for (int kk = 0; kk < 32; kk += 16) {
      Q4WmmaA16Row fa;
      Q4WmmaB16Col fb0;
      q4_wmma_load_a(fa, &sm.stage.w[warp * 16][kk], 40);
      q4_wmma_load_b_col(fb0, &sm.stage.x[0][kk], 40);
      q4_wmma_mma(acc0, fa, fb0);
      if (has_t1) {
        Q4WmmaB16Col fb1;
        q4_wmma_load_b_col(fb1, &sm.stage.x[16][kk], 40);
        q4_wmma_mma(acc1, fa, fb1);
      }
    }
    __syncthreads();
  }

  q4_wmma_store_row_sync(sm.ep[warp], acc0, 16);
  #pragma unroll
  for (int i = lane; i < 256; i += 32) {
    const int rl = i >> 4;
    const int tl = i & 15;
    const int gr = r0 + warp * 16 + rl;
    const int gt = t0 + tl;
    if (gr < N && gt < T) Y[static_cast<size_t>(gt) * N + gr] = sm.ep[warp][i];
  }
  if (has_t1) {
    q4_wmma_lds_fence();
    q4_wmma_store_row_sync(sm.ep[warp], acc1, 16);
    #pragma unroll
    for (int i = lane; i < 256; i += 32) {
      const int rl = i >> 4;
      const int tl = i & 15;
      const int gr = r0 + warp * 16 + rl;
      const int gt = t0 + 16 + tl;
      if (gr < N && gt < T) Y[static_cast<size_t>(gt) * N + gr] = sm.ep[warp][i];
    }
  }
#else
  (void)Wq; (void)Ws; (void)qx; (void)xsc; (void)Y; (void)N; (void)K; (void)T;
#endif
}

// ---- Q8_32 M=2..8 Fallback (non-multiple-of-64 K): 8x Weight Reuse, L1-Cached X ----
template <int T_MAX, bool UsePDL>
__global__ void __launch_bounds__(128, 6)
k_dt_gemv_q8_mt(
    const int8_t* __restrict__ Wq, const __half* __restrict__ Ws,
    const int32_t* __restrict__ qx, const float* __restrict__ xsc,
    float* __restrict__ Y, int N, int K, int T) {
  const int bid  = static_cast<int>(blockIdx.x);
  const int gdim = static_cast<int>(gridDim.x);
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;

  const int base_r = N / gdim;
  const int rem_r  = N % gdim;
  const int r0     = bid * base_r + min(bid, rem_r);
  const int r_cnt  = base_r + (bid < rem_r ? 1 : 0);

  const int blks = K >> 5;
  const int4* W_i4 = reinterpret_cast<const int4*>(Wq);
  const int4* X_i4 = reinterpret_cast<const int4*>(qx);

  if constexpr (UsePDL) dt_pdl_wait();

  for (int r = r0 + warp; r < r0 + r_cnt; r += 4) {
    const int4*   wp = W_i4 + static_cast<size_t>(r) * (blks * 2);
    const __half* sp = Ws   + static_cast<size_t>(r) * blks;

    float acc[T_MAX];
    #pragma unroll
    for (int t = 0; t < T_MAX; ++t) acc[t] = 0.0f;

    for (int b = lane; b < blks; b += 32) {
      const int4 w0 = dt_ldl2pf_i4(wp + 2 * b + 0);
      const int4 w1 = dt_ldl2pf_i4(wp + 2 * b + 1);
      const float ws = __half2float(__ldg(sp + b));
      #pragma unroll
      for (int t = 0; t < T_MAX; ++t) if (t < T) {
        const int4 x0 = dt_ldca_i4(X_i4 + static_cast<size_t>(t) * (blks * 2) + 2 * b + 0);
        const int4 x1 = dt_ldca_i4(X_i4 + static_cast<size_t>(t) * (blks * 2) + 2 * b + 1);
        const float xs = dt_ldca_f32(xsc + static_cast<size_t>(t) * blks + b);
        acc[t] = fmaf(static_cast<float>(dt_dp4a_32(w0, w1, x0, x1)), ws * xs, acc[t]);
      }
    }
    #pragma unroll
    for (int t = 0; t < T_MAX; ++t) if (t < T) {
      const float s = dt_warp_sum(acc[t]);
      if (lane == 0) Y[static_cast<size_t>(t) * N + r] = s;
    }
  }
  if constexpr (UsePDL) dt_pdl_trigger();
}

// ---- LNORD Dense GEMV (K=6 / K=8, M=1 & M=2..8 single m16n8k32 tile!) ----
// KW = 8 warps/CTA for K=4096 (1 group/warp -> 2x occupancy + 2x shorter serial loop!)
// KW = 4 warps/CTA for K=2048 with Grid = 510 (N=8192) or 256 (N=4096) -> 3x occupancy!
template <int K_BITS, int KW, bool IsMT, bool UsePDL>
__global__ void __launch_bounds__(KW * 32, Q4_HAS_SM80 ? (KW >= 8 ? 3 : 4) : ((KW >= 8 && IsMT && K_BITS >= 8) ? 2 : (KW >= 8 ? 3 : 4)))
k_dt_gemv_lnord(
    const uint4* __restrict__ lno, const uint16_t* __restrict__ lut8,
    const float* __restrict__ tau, const int8_t* qx,
    const float* alpha, float* __restrict__ Y,
    int N, int K_dim, int T) {
  constexpr int NU  = K_BITS / 2;
  constexpr int T_C = 12 - K_BITS;
  constexpr int TS  = 3 * K_BITS - 12;
  constexpr unsigned PM = (1u << (2 * K_BITS)) - 1u;
  constexpr unsigned TM = (1u << T_C) - 1u;

  __shared__ __align__(16) uint16_t s_lut[4096];
  __shared__ float s_red[KW][16 * (IsMT ? 8 : 1)];

  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gi   = lane >> 2;
  const int tig  = lane & 3;
  const int src  = (lane & ~3) | ((tig + 3) & 3);

  const int ntiles = N >> 4;
  const int G      = K_dim >> 9;

  for (int i = tid; i < 512; i += KW * 32) {
    reinterpret_cast<uint4*>(s_lut)[i] = __ldg(reinterpret_cast<const uint4*>(lut8) + i);
  }
  // Prefetch first weight block directly into nx[NU] BEFORE PDL wait (zero nx_pf register duplication!)
  uint4 nx[NU];
  const int tile_first = static_cast<int>(blockIdx.x);
  if (tile_first < ntiles && warp < G) {
    const uint4* gsp0 = lno + (static_cast<size_t>(tile_first) * G + warp) * 2 * NU * 32 + lane;
    #pragma unroll
    for (int u = 0; u < NU; ++u) nx[u] = dt_ldl2pf_u4(gsp0 + 32 * u);
  }
  __syncthreads();
  if constexpr (UsePDL) dt_pdl_wait();

  auto pair_a = [&](unsigned p, unsigned q) -> unsigned {
    const unsigned W = q | (p << T_C);
    return static_cast<unsigned>(s_lut[W & 0xFFFu]) |
           (static_cast<unsigned>(s_lut[(W >> K_BITS) & 0xFFFu]) << 16);
  };

  for (int tile = static_cast<int>(blockIdx.x); tile < ntiles; tile += static_cast<int>(gridDim.x)) {
    const uint4* tile_sp = lno + static_cast<size_t>(tile) * G * 2 * NU * 32 + lane;

    float pacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int g = warp; g < G; g += KW) {
      int d[4] = {0, 0, 0, 0};
#if !Q4_HAS_SM80
      DtLnoAcc<IsMT> lacc;
      lacc.reset();
#endif
      const uint4* gsp = tile_sp + static_cast<size_t>(g) * 2 * NU * 32;
      if (tile != tile_first || g != warp) {
        #pragma unroll
        for (int u = 0; u < NU; ++u) nx[u] = dt_ldl2pf_u4(gsp + 32 * u);
      }

      #pragma unroll 1
      for (int blk = 0; blk < 2; ++blk) {
        unsigned w[4 * NU];
        #pragma unroll
        for (int u = 0; u < NU; ++u) {
          w[4 * u + 0] = nx[u].x; w[4 * u + 1] = nx[u].y;
          w[4 * u + 2] = nx[u].z; w[4 * u + 3] = nx[u].w;
        }
        if (blk == 0) {
          const uint4* sp1 = gsp + NU * 32;
          #pragma unroll
          for (int u = 0; u < NU; ++u) nx[u] = dt_ldl2pf_u4(sp1 + 32 * u);
        }

        const bool active_b = IsMT ? (gi < T) : (gi == 0);
        const uint4* xp = active_b ? reinterpret_cast<const uint4*>(
            qx + static_cast<size_t>(gi) * K_dim + static_cast<size_t>(g) * 512 + blk * 256 + 64 * tig) : nullptr;
        uint4 xb = make_uint4(0u, 0u, 0u, 0u);

        const unsigned carry_e = (w[K_BITS - 1] >> (32 - T_C)) | ((w[2 * K_BITS - 1] >> (32 - T_C)) << T_C);
        const unsigned nbv = __shfl_sync(0xffffffffu, carry_e, src);
        unsigned q0 = tig ? (nbv & TM) : 0u;
        unsigned q1 = tig ? (nbv >> T_C) : 0u;

        #pragma unroll
        for (int m = 0; m < 8; ++m) {
          const unsigned f0  = dt_lno_field<K_BITS>(w, m);
          const unsigned f1  = dt_lno_field<K_BITS>(w + K_BITS, m);
          const unsigned p10 = f0 & PM, p20 = f0 >> (2 * K_BITS);
          const unsigned p11 = f1 & PM, p21 = f1 >> (2 * K_BITS);
          unsigned A[4];
          A[0] = pair_a(p10, q0);
          A[2] = pair_a(p20, p10 >> TS);
          A[1] = pair_a(p11, q1);
          A[3] = pair_a(p21, p11 >> TS);
          q0 = p20 >> TS; q1 = p21 >> TS;

          if ((m & 1) == 0) xb = xp ? dt_ldca_u4(xp + (m >> 1)) : make_uint4(0u, 0u, 0u, 0u);
          const uint2 bv = (m & 1) ? make_uint2(xb.z, xb.w) : make_uint2(xb.x, xb.y);
#if Q4_HAS_SM80
          dt_lno_mma_s8<!IsMT>(d, A, bv);
#else
          lacc.step(A, bv, tig, T);
#endif
        }
      }
#if !Q4_HAS_SM80
      lacc.finalize(d, tig);
#endif

      if constexpr (!IsMT) {
        if (tig == 0) {
          const float a0 = dt_ldca_f32(alpha + g);
          pacc[0] = __fadd_rn(pacc[0], __fmul_rn(a0, static_cast<float>(d[0])));
          pacc[2] = __fadd_rn(pacc[2], __fmul_rn(a0, static_cast<float>(d[2])));
        }
      } else {
        const int t0 = 2 * tig;
        const int t1 = 2 * tig + 1;
        const float a0 = (t0 < T) ? dt_ldca_f32(alpha + static_cast<size_t>(t0) * G + g) : 0.0f;
        const float a1 = (t1 < T) ? dt_ldca_f32(alpha + static_cast<size_t>(t1) * G + g) : 0.0f;
        pacc[0] = __fadd_rn(pacc[0], __fmul_rn(a0, static_cast<float>(d[0])));
        pacc[1] = __fadd_rn(pacc[1], __fmul_rn(a1, static_cast<float>(d[1])));
        pacc[2] = __fadd_rn(pacc[2], __fmul_rn(a0, static_cast<float>(d[2])));
        pacc[3] = __fadd_rn(pacc[3], __fmul_rn(a1, static_cast<float>(d[3])));
      }
    }

    if constexpr (!IsMT) {
      if (tig == 0) {
        s_red[warp][gi]     = pacc[0];
        s_red[warp][gi + 8] = pacc[2];
      }
      __syncthreads();
      if (tid < 16) {
        const int row = tile * 16 + tid;
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < KW; ++w) sum += s_red[w][tid];
        Y[row] = __fmul_rn(sum, __ldg(tau + row));
      }
      if (tile + static_cast<int>(gridDim.x) < ntiles) __syncthreads();
    } else {
      const int t0 = 2 * tig;
      const int t1 = 2 * tig + 1;
      s_red[warp][t0 * 16 + gi]     = pacc[0];
      s_red[warp][t0 * 16 + gi + 8] = pacc[2];
      s_red[warp][t1 * 16 + gi]     = pacc[1];
      s_red[warp][t1 * 16 + gi + 8] = pacc[3];
      __syncthreads();
      if (tid < 128) {
        const int tok = tid >> 4;
        const int rloc = tid & 15;
        if (tok < T) {
          const int row = tile * 16 + rloc;
          float sum = 0.0f;
          #pragma unroll
          for (int w = 0; w < KW; ++w) sum += s_red[w][tid];
          Y[static_cast<size_t>(tok) * N + row] = __fmul_rn(sum, __ldg(tau + row));
        }
      }
      if (tile + static_cast<int>(gridDim.x) < ntiles) __syncthreads();
    }
  }
  if constexpr (UsePDL) dt_pdl_trigger();
}

// ---- Single-Tile High-Occupancy LNORD GEMV for G=4 (K=2048: gdn.qkvz 768 CTAs, qsa.qkv 576 CTAs, sh_gu 64 CTAs) ----
//   - Zero tile-loop, zero g-loop, zero nx_pf duplication, zero trailing __syncthreads()!
//   - __launch_bounds__(128, 6) cuts REG from 125 -> ~78 -> 1,020 resident CTAs on 170 SMs (1.00 SINGLE WAVE!)
template <int K_BITS, bool IsMT, bool UsePDL>
__global__ void __launch_bounds__(128, 6)
k_dt_gemv_lnord_g4_1t(
    const uint4* __restrict__ lno, const uint16_t* __restrict__ lut8,
    const float* __restrict__ tau, const int8_t* qx,
    const float* alpha, float* __restrict__ Y,
    int N, int T) {
  constexpr int NU  = K_BITS / 2;
  constexpr int T_C = 12 - K_BITS;
  constexpr int TS  = 3 * K_BITS - 12;
  constexpr unsigned PM = (1u << (2 * K_BITS)) - 1u;
  constexpr unsigned TM = (1u << T_C) - 1u;

  __shared__ __align__(16) uint16_t s_lut[4096];
  __shared__ float s_red[4][16 * (IsMT ? 8 : 1)];

  const int tile = static_cast<int>(blockIdx.x);
  const int tid  = threadIdx.x;
  const int warp = tid >> 5;  // g = 0..3
  const int lane = tid & 31;
  const int gi   = lane >> 2;
  const int tig  = lane & 3;
  const int src  = (lane & ~3) | ((tig + 3) & 3);

  // Issue DRAM weight prefetch FIRST so it overlaps 100% with s_lut copy + __syncthreads() + PDL wait!
  const uint4* gsp = lno + (static_cast<size_t>(tile) * 4 + warp) * 2 * NU * 32 + lane;
  uint4 nx[NU];
  #pragma unroll
  for (int u = 0; u < NU; ++u) nx[u] = dt_ldl2pf_u4(gsp + 32 * u);
  for (int i = tid; i < 512; i += 128) {
    reinterpret_cast<uint4*>(s_lut)[i] = __ldg(reinterpret_cast<const uint4*>(lut8) + i);
  }
  __syncthreads();
  if constexpr (UsePDL) dt_pdl_wait();

  auto pair_a = [&](unsigned p, unsigned q) -> unsigned {
    const unsigned W = q | (p << T_C);
    return static_cast<unsigned>(s_lut[W & 0xFFFu]) |
           (static_cast<unsigned>(s_lut[(W >> K_BITS) & 0xFFFu]) << 16);
  };

  int d[4] = {0, 0, 0, 0};
#if !Q4_HAS_SM80
  DtLnoAcc<IsMT> lacc;
  lacc.reset();
#endif
  #pragma unroll
  for (int blk = 0; blk < 2; ++blk) {
    unsigned w[4 * NU];
    #pragma unroll
    for (int u = 0; u < NU; ++u) {
      w[4 * u + 0] = nx[u].x; w[4 * u + 1] = nx[u].y;
      w[4 * u + 2] = nx[u].z; w[4 * u + 3] = nx[u].w;
    }
    if (blk == 0) {
      const uint4* sp1 = gsp + NU * 32;
      #pragma unroll
      for (int u = 0; u < NU; ++u) nx[u] = dt_ldl2pf_u4(sp1 + 32 * u);
    }

    const bool active_b = IsMT ? (gi < T) : (gi == 0);
    const uint4* xp = active_b ? reinterpret_cast<const uint4*>(
        qx + static_cast<size_t>(gi) * 2048 + static_cast<size_t>(warp) * 512 + blk * 256 + 64 * tig) : nullptr;
    uint4 xb = make_uint4(0u, 0u, 0u, 0u);

    const unsigned carry_e = (w[K_BITS - 1] >> (32 - T_C)) | ((w[2 * K_BITS - 1] >> (32 - T_C)) << T_C);
    const unsigned nbv = __shfl_sync(0xffffffffu, carry_e, src);
    unsigned q0 = tig ? (nbv & TM) : 0u;
    unsigned q1 = tig ? (nbv >> T_C) : 0u;

    #pragma unroll
    for (int m = 0; m < 8; ++m) {
      const unsigned f0  = dt_lno_field<K_BITS>(w, m);
      const unsigned f1  = dt_lno_field<K_BITS>(w + K_BITS, m);
      const unsigned p10 = f0 & PM, p20 = f0 >> (2 * K_BITS);
      const unsigned p11 = f1 & PM, p21 = f1 >> (2 * K_BITS);
      unsigned A[4];
      A[0] = pair_a(p10, q0);
      A[2] = pair_a(p20, p10 >> TS);
      A[1] = pair_a(p11, q1);
      A[3] = pair_a(p21, p11 >> TS);
      q0 = p20 >> TS; q1 = p21 >> TS;

      if ((m & 1) == 0) xb = xp ? dt_ldca_u4(xp + (m >> 1)) : make_uint4(0u, 0u, 0u, 0u);
      const uint2 bv = (m & 1) ? make_uint2(xb.z, xb.w) : make_uint2(xb.x, xb.y);
#if Q4_HAS_SM80
      dt_lno_mma_s8<!IsMT>(d, A, bv);
#else
      lacc.step(A, bv, tig, T);
#endif
    }
  }
#if !Q4_HAS_SM80
  lacc.finalize(d, tig);
#endif

  if constexpr (!IsMT) {
    if (tig == 0) {
      const float a0 = dt_ldca_f32(alpha + warp);
      s_red[warp][gi]     = __fmul_rn(a0, static_cast<float>(d[0]));
      s_red[warp][gi + 8] = __fmul_rn(a0, static_cast<float>(d[2]));
    }
    __syncthreads();
    if constexpr (UsePDL) dt_pdl_trigger();
    if (tid < 16) {
      const int row = tile * 16 + tid;
      float sum = 0.0f;
      #pragma unroll
      for (int w = 0; w < 4; ++w) sum += s_red[w][tid];
      Y[row] = __fmul_rn(sum, __ldg(tau + row));
    }
  } else {
    const int t0 = 2 * tig;
    const int t1 = 2 * tig + 1;
    const float a0 = (t0 < T) ? dt_ldca_f32(alpha + static_cast<size_t>(t0) * 4 + warp) : 0.0f;
    const float a1 = (t1 < T) ? dt_ldca_f32(alpha + static_cast<size_t>(t1) * 4 + warp) : 0.0f;
    s_red[warp][t0 * 16 + gi]     = __fmul_rn(a0, static_cast<float>(d[0]));
    s_red[warp][t0 * 16 + gi + 8] = __fmul_rn(a0, static_cast<float>(d[2]));
    s_red[warp][t1 * 16 + gi]     = __fmul_rn(a1, static_cast<float>(d[1]));
    s_red[warp][t1 * 16 + gi + 8] = __fmul_rn(a1, static_cast<float>(d[3]));
    __syncthreads();
    if constexpr (UsePDL) dt_pdl_trigger();
    const int tok  = tid >> 4;
    const int rloc = tid & 15;
    if (tok < T) {
      const int row = tile * 16 + rloc;
      float sum = 0.0f;
      #pragma unroll
      for (int w = 0; w < 4; ++w) sum += s_red[w][tid];
      Y[static_cast<size_t>(tok) * N + row] = __fmul_rn(sum, __ldg(tau + row));
    }
  }
}

// ---- Zero-Spin 256-CTA Split-K=2 Direct LNORD GEMV for [2048, 4096] (gdn.out & qsa.o, M=1 & M=8!) ----
//   - Saturates all 170 SMs (256 CTAs x 128 thr vs 128 CTAs x 256 thr = eliminates 25% idle-SM bottleneck!)
//   - Zero spin-wait (100% deadlock-free on any SM count!): last of 2 CTAs per tile resets tile_arr[tile] = 0,
//     reads partner from L2-resident Y_part2 via dt_ldcg_f32, and computes deterministic (p0 + p1) * tau!
template <int K_BITS, bool IsMT, bool UsePDL>
__global__ void __launch_bounds__(128, 6)
k_dt_gemv_lnord_sk2_direct(
    const uint4* __restrict__ lno, const uint16_t* __restrict__ lut8,
    const float* __restrict__ tau, const int8_t* qx, const float* alpha,
    float* __restrict__ Y_part2, uint32_t* __restrict__ tile_arr,
    float* __restrict__ Y, int N, int K_dim, int T) {
  constexpr int NU  = K_BITS / 2;
  constexpr int T_C = 12 - K_BITS;
  constexpr int TS  = 3 * K_BITS - 12;
  constexpr unsigned PM = (1u << (2 * K_BITS)) - 1u;
  constexpr unsigned TM = (1u << T_C) - 1u;

  __shared__ __align__(16) uint16_t s_lut[4096];
  __shared__ float s_red[4][16 * (IsMT ? 8 : 1)];
  __shared__ uint32_t s_prev;

  const int tile = static_cast<int>(blockIdx.x);
  const int ks   = static_cast<int>(blockIdx.y);  // 0 or 1
  const int tid  = threadIdx.x;
  const int warp = tid >> 5;                      // 0..3
  const int lane = tid & 31;
  const int gi   = lane >> 2;
  const int tig  = lane & 3;
  const int src  = (lane & ~3) | ((tig + 3) & 3);
  const int G    = K_dim >> 9;                    // 8 for K=4096
  const int g    = ks * 4 + warp;                 // 0..7

  // Issue DRAM weight prefetch FIRST so it overlaps 100% with s_lut copy + __syncthreads() + PDL wait!
  const uint4* gsp = lno + (static_cast<size_t>(tile) * G + g) * 2 * NU * 32 + lane;
  uint4 nx[NU];
  #pragma unroll
  for (int u = 0; u < NU; ++u) nx[u] = dt_ldl2pf_u4(gsp + 32 * u);
  for (int i = tid; i < 512; i += 128) {
    reinterpret_cast<uint4*>(s_lut)[i] = __ldg(reinterpret_cast<const uint4*>(lut8) + i);
  }
  __syncthreads();
  if constexpr (UsePDL) dt_pdl_wait();

  auto pair_a = [&](unsigned p, unsigned q) -> unsigned {
    const unsigned W = q | (p << T_C);
    return static_cast<unsigned>(s_lut[W & 0xFFFu]) |
           (static_cast<unsigned>(s_lut[(W >> K_BITS) & 0xFFFu]) << 16);
  };

  int d[4] = {0, 0, 0, 0};
#if !Q4_HAS_SM80
  DtLnoAcc<IsMT> lacc;
  lacc.reset();
#endif
  #pragma unroll
  for (int blk = 0; blk < 2; ++blk) {
    unsigned w[4 * NU];
    #pragma unroll
    for (int u = 0; u < NU; ++u) {
      w[4 * u + 0] = nx[u].x; w[4 * u + 1] = nx[u].y;
      w[4 * u + 2] = nx[u].z; w[4 * u + 3] = nx[u].w;
    }
    if (blk == 0) {
      const uint4* sp1 = gsp + NU * 32;
      #pragma unroll
      for (int u = 0; u < NU; ++u) nx[u] = dt_ldl2pf_u4(sp1 + 32 * u);
    }

    const bool active_b = IsMT ? (gi < T) : (gi == 0);
    const uint4* xp = active_b ? reinterpret_cast<const uint4*>(
        qx + static_cast<size_t>(gi) * K_dim + static_cast<size_t>(g) * 512 + blk * 256 + 64 * tig) : nullptr;
    uint4 xb = make_uint4(0u, 0u, 0u, 0u);

    const unsigned carry_e = (w[K_BITS - 1] >> (32 - T_C)) | ((w[2 * K_BITS - 1] >> (32 - T_C)) << T_C);
    const unsigned nbv = __shfl_sync(0xffffffffu, carry_e, src);
    unsigned q0 = tig ? (nbv & TM) : 0u;
    unsigned q1 = tig ? (nbv >> T_C) : 0u;

    #pragma unroll
    for (int m = 0; m < 8; ++m) {
      const unsigned f0  = dt_lno_field<K_BITS>(w, m);
      const unsigned f1  = dt_lno_field<K_BITS>(w + K_BITS, m);
      const unsigned p10 = f0 & PM, p20 = f0 >> (2 * K_BITS);
      const unsigned p11 = f1 & PM, p21 = f1 >> (2 * K_BITS);
      unsigned A[4];
      A[0] = pair_a(p10, q0);
      A[2] = pair_a(p20, p10 >> TS);
      A[1] = pair_a(p11, q1);
      A[3] = pair_a(p21, p11 >> TS);
      q0 = p20 >> TS; q1 = p21 >> TS;

      if ((m & 1) == 0) xb = xp ? dt_ldca_u4(xp + (m >> 1)) : make_uint4(0u, 0u, 0u, 0u);
      const uint2 bv = (m & 1) ? make_uint2(xb.z, xb.w) : make_uint2(xb.x, xb.y);
#if Q4_HAS_SM80
      dt_lno_mma_s8<!IsMT>(d, A, bv);
#else
      lacc.step(A, bv, tig, T);
#endif
    }
  }
#if !Q4_HAS_SM80
  lacc.finalize(d, tig);
#endif

  // 0-ULP BIT-EXACT sequential reduction matching v0.6.4 k_dt_gemv_lnord<KB, 8>:
  //   sum = (((((((0.0f + g0) + g1) + g2) + g3) + g4) + g5) + g6) + g7)
  //   - ks==0 stores 1 float p0 = (((0+g0)+g1)+g2)+g3 into Y_part2[0 .. T*N-1]
  //   - ks==1 stores float4(g4,g5,g6,g7) (1 coalesced STG.128!) into Y_part2[T*N .. 5*T*N-1]
  float4* part1_f4 = reinterpret_cast<float4*>(Y_part2 + static_cast<size_t>(T) * N);
  float my_p0 = 0.0f;
  int tok = 0, row = 0;
  bool active_out = false;
  if constexpr (!IsMT) {
    if (tig == 0) {
      const float a0 = dt_ldca_f32(alpha + g);
      s_red[warp][gi]     = __fmul_rn(a0, static_cast<float>(d[0]));
      s_red[warp][gi + 8] = __fmul_rn(a0, static_cast<float>(d[2]));
    }
    __syncthreads();
    if (tid < 16) {
      active_out = true;
      row = tile * 16 + tid;
      if (ks == 0) {
        my_p0 = __fadd_rn(__fadd_rn(__fadd_rn(__fadd_rn(0.0f, s_red[0][tid]), s_red[1][tid]),
                                    s_red[2][tid]), s_red[3][tid]);
        Y_part2[row] = my_p0;
      } else {
        part1_f4[row] = make_float4(s_red[0][tid], s_red[1][tid], s_red[2][tid], s_red[3][tid]);
      }
    }
  } else {
    const int t0 = 2 * tig;
    const int t1 = 2 * tig + 1;
    const float a0 = (t0 < T) ? dt_ldca_f32(alpha + static_cast<size_t>(t0) * G + g) : 0.0f;
    const float a1 = (t1 < T) ? dt_ldca_f32(alpha + static_cast<size_t>(t1) * G + g) : 0.0f;
    s_red[warp][t0 * 16 + gi]     = __fmul_rn(a0, static_cast<float>(d[0]));
    s_red[warp][t0 * 16 + gi + 8] = __fmul_rn(a0, static_cast<float>(d[2]));
    s_red[warp][t1 * 16 + gi]     = __fmul_rn(a1, static_cast<float>(d[1]));
    s_red[warp][t1 * 16 + gi + 8] = __fmul_rn(a1, static_cast<float>(d[3]));
    __syncthreads();
    tok = tid >> 4;
    const int rloc = tid & 15;
    if (tok < T) {
      active_out = true;
      row = tile * 16 + rloc;
      const size_t idx = static_cast<size_t>(tok) * N + row;
      if (ks == 0) {
        my_p0 = __fadd_rn(__fadd_rn(__fadd_rn(__fadd_rn(0.0f, s_red[0][tid]), s_red[1][tid]),
                                    s_red[2][tid]), s_red[3][tid]);
        Y_part2[idx] = my_p0;
      } else {
        part1_f4[idx] = make_float4(s_red[0][tid], s_red[1][tid], s_red[2][tid], s_red[3][tid]);
      }
    }
  }
  __syncthreads();
  if (tid == 0) {
    // atom.acq_rel.gpu already provides GPU-scope release+acquire (1 MEMBAR + 1 CCTL.IVALL vs 3!).
    const uint32_t prev = dt_atom_acqrel_add_u32(tile_arr + tile, 1u);
    if (prev == 1u) {
      dt_st_rlx_u32(tile_arr + tile, 0u);
    }
    s_prev = prev;
  }
  __syncthreads();
  if constexpr (UsePDL) dt_pdl_trigger();
  if (s_prev == 1u && active_out) {
    const size_t idx = static_cast<size_t>(tok) * N + row;
    float sum;
    if (ks == 0) {
      const float4 g47 = dt_ldcg_f4(part1_f4 + idx);
      sum = __fadd_rn(__fadd_rn(__fadd_rn(__fadd_rn(my_p0, g47.x), g47.y), g47.z), g47.w);
    } else {
      const float p0 = dt_ldcg_f32(Y_part2 + idx);
      sum = __fadd_rn(__fadd_rn(__fadd_rn(__fadd_rn(p0, s_red[0][tid]), s_red[1][tid]),
                                s_red[2][tid]), s_red[3][tid]);
    }
    Y[idx] = __fmul_rn(sum, __ldg(tau + row));
  }
}

// ---- Tile-Parallel LNORD Dense GEMV (1 warp = 1 full tile, ZERO s_red, 3x less LUT copy!) ----
// Ideal for [8192, 2048] (512 tiles across 170 CTAs x 4 warps = 680 warps -> 1.00 pass!)
template <int K_BITS, int UW, bool IsMT, bool UsePDL>
__global__ void __launch_bounds__(UW * 32, 4)
k_dt_gemv_lnord_tp(
    const uint4* __restrict__ lno, const uint16_t* __restrict__ lut8,
    const float* __restrict__ tau, const int8_t* qx,
    const float* alpha, float* __restrict__ Y,
    int N, int K_dim, int T) {
  constexpr int NU  = K_BITS / 2;
  constexpr int T_C = 12 - K_BITS;
  constexpr int TS  = 3 * K_BITS - 12;
  constexpr unsigned PM = (1u << (2 * K_BITS)) - 1u;
  constexpr unsigned TM = (1u << T_C) - 1u;

  __shared__ __align__(16) uint16_t s_lut[4096];

  const int bid  = static_cast<int>(blockIdx.x);
  const int gdim = static_cast<int>(gridDim.x);
  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gi   = lane >> 2;
  const int tig  = lane & 3;
  const int src  = (lane & ~3) | ((tig + 3) & 3);

  const int ntiles = N >> 4;
  const int G      = K_dim >> 9;
  const int nblk   = 2 * G;

  // Balanced contiguous tile assignment per CTA
  const int base_t = ntiles / gdim;
  const int rem_t  = ntiles % gdim;
  const int t0     = bid * base_t + min(bid, rem_t);
  const int t_end  = t0 + base_t + (bid < rem_t ? 1 : 0);

  for (int i = tid; i < 512; i += UW * 32) {
    reinterpret_cast<uint4*>(s_lut)[i] = __ldg(reinterpret_cast<const uint4*>(lut8) + i);
  }
  // Prefetch first tile's first block BEFORE PDL wait!
  uint4 nx_pf[NU];
  const int tile_first = t0 + warp;
  if (tile_first < t_end) {
    const uint4* sp0 = lno + static_cast<size_t>(tile_first) * nblk * NU * 32 + lane;
    #pragma unroll
    for (int u = 0; u < NU; ++u) nx_pf[u] = dt_ldl2pf_u4(sp0 + 32 * u);
  }
  __syncthreads();
  if constexpr (UsePDL) dt_pdl_wait();

  auto pair_a = [&](unsigned p, unsigned q) -> unsigned {
    const unsigned W = q | (p << T_C);
    return static_cast<unsigned>(s_lut[W & 0xFFFu]) |
           (static_cast<unsigned>(s_lut[(W >> K_BITS) & 0xFFFu]) << 16);
  };

  for (int tile = t0 + warp; tile < t_end; tile += UW) {
    const uint4* sp = lno + static_cast<size_t>(tile) * nblk * NU * 32 + lane;
    uint4 nx[NU];
    if (tile == tile_first) {
      #pragma unroll
      for (int u = 0; u < NU; ++u) nx[u] = nx_pf[u];
    } else {
      #pragma unroll
      for (int u = 0; u < NU; ++u) nx[u] = dt_ldl2pf_u4(sp + 32 * u);
    }

    float pacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int d[4] = {0, 0, 0, 0};
#if !Q4_HAS_SM80
    DtLnoAcc<IsMT> lacc;
    lacc.reset();
#endif

    for (int bi = 0; bi < nblk; ++bi) {
      const int g   = bi >> 1;
      const int blk = bi & 1;
      unsigned w[4 * NU];
      #pragma unroll
      for (int u = 0; u < NU; ++u) {
        w[4 * u + 0] = nx[u].x; w[4 * u + 1] = nx[u].y;
        w[4 * u + 2] = nx[u].z; w[4 * u + 3] = nx[u].w;
      }
      if (bi + 1 < nblk) {
        const uint4* sp_n = sp + static_cast<size_t>(bi + 1) * (NU * 32);
        #pragma unroll
        for (int u = 0; u < NU; ++u) nx[u] = dt_ldl2pf_u4(sp_n + 32 * u);
      }

      const bool active_b = IsMT ? (gi < T) : (gi == 0);
      const uint4* xp = active_b ? reinterpret_cast<const uint4*>(
          qx + static_cast<size_t>(gi) * K_dim + static_cast<size_t>(g) * 512 + blk * 256 + 64 * tig) : nullptr;
      uint4 xb = make_uint4(0u, 0u, 0u, 0u);
      const unsigned carry_e = (w[K_BITS - 1] >> (32 - T_C)) | ((w[2 * K_BITS - 1] >> (32 - T_C)) << T_C);
      const unsigned nbv = __shfl_sync(0xffffffffu, carry_e, src);
      unsigned q0 = tig ? (nbv & TM) : 0u;
      unsigned q1 = tig ? (nbv >> T_C) : 0u;

      #pragma unroll
      for (int m = 0; m < 8; ++m) {
        const unsigned f0  = dt_lno_field<K_BITS>(w, m);
        const unsigned f1  = dt_lno_field<K_BITS>(w + K_BITS, m);
        const unsigned p10 = f0 & PM, p20 = f0 >> (2 * K_BITS);
        const unsigned p11 = f1 & PM, p21 = f1 >> (2 * K_BITS);
        unsigned A[4];
        A[0] = pair_a(p10, q0);
        A[2] = pair_a(p20, p10 >> TS);
        A[1] = pair_a(p11, q1);
        A[3] = pair_a(p21, p11 >> TS);
        q0 = p20 >> TS; q1 = p21 >> TS;

        if ((m & 1) == 0) xb = xp ? dt_ldca_u4(xp + (m >> 1)) : make_uint4(0u, 0u, 0u, 0u);
        const uint2 bv = (m & 1) ? make_uint2(xb.z, xb.w) : make_uint2(xb.x, xb.y);
#if Q4_HAS_SM80
        dt_lno_mma_s8<!IsMT>(d, A, bv);
#else
        lacc.step(A, bv, tig, T);
#endif
      }

      if (blk == 1) {
#if !Q4_HAS_SM80
        lacc.finalize(d, tig);
        lacc.reset();
#endif
        if constexpr (!IsMT) {
          if (tig == 0) {
            const float a0 = dt_ldca_f32(alpha + g);
            pacc[0] = __fadd_rn(pacc[0], __fmul_rn(a0, static_cast<float>(d[0])));
            pacc[2] = __fadd_rn(pacc[2], __fmul_rn(a0, static_cast<float>(d[2])));
          }
        } else {
          const int t_a = 2 * tig, t_b = 2 * tig + 1;
          const float a0 = (t_a < T) ? dt_ldca_f32(alpha + static_cast<size_t>(t_a) * G + g) : 0.0f;
          const float a1 = (t_b < T) ? dt_ldca_f32(alpha + static_cast<size_t>(t_b) * G + g) : 0.0f;
          pacc[0] = __fadd_rn(pacc[0], __fmul_rn(a0, static_cast<float>(d[0])));
          pacc[1] = __fadd_rn(pacc[1], __fmul_rn(a1, static_cast<float>(d[1])));
          pacc[2] = __fadd_rn(pacc[2], __fmul_rn(a0, static_cast<float>(d[2])));
          pacc[3] = __fadd_rn(pacc[3], __fmul_rn(a1, static_cast<float>(d[3])));
        }
        d[0] = d[1] = d[2] = d[3] = 0;
      }
    }

    const int n0 = tile * 16 + gi;
    const int n1 = n0 + 8;
    const float s0 = __ldg(tau + n0);
    const float s1 = __ldg(tau + n1);
    if constexpr (!IsMT) {
      if (tig == 0) {
        Y[n0] = __fmul_rn(pacc[0], s0);
        Y[n1] = __fmul_rn(pacc[2], s1);
      }
    } else {
      const int t_a = 2 * tig, t_b = 2 * tig + 1;
      if (t_a < T) {
        Y[static_cast<size_t>(t_a) * N + n0] = __fmul_rn(pacc[0], s0);
        Y[static_cast<size_t>(t_a) * N + n1] = __fmul_rn(pacc[2], s1);
      }
      if (t_b < T) {
        Y[static_cast<size_t>(t_b) * N + n0] = __fmul_rn(pacc[1], s0);
        Y[static_cast<size_t>(t_b) * N + n1] = __fmul_rn(pacc[3], s1);
      }
    }
  }
  if constexpr (UsePDL) dt_pdl_trigger();
}

// ============================================================================
// COMPONENT 1B: Ultra-Fast 64-CTA HC_combine_norm +
//               1-Kernel In-Register Fused [2048,4096] GEMV + HC_combine_norm!
// ============================================================================

// Zero-barrier fallback for GPUs with fewer SMs where 64-CTA spin-barrier cannot safely co-reside.
// Grid: dim3(T), Block: 128 (4 warps = 4 streams, 64 cols/lane = 2048 cols/stream).
__global__ void __launch_bounds__(128)
k_dt_hc_combine_norm_nobar(
    float* __restrict__ H, const float* __restrict__ y, const float* __restrict__ inj4,
    const float* __restrict__ next_w1p,
    float* __restrict__ Hn_next, __half* __restrict__ Hn_h_next,
    int32_t* __restrict__ Hn_qx_next, float* __restrict__ Hn_xsc_next,
    float eps) {
  const int t    = static_cast<int>(blockIdx.x);
  const int s    = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const float alpha = dt_ldca_f32(inj4 + static_cast<size_t>(t) * 4 + s);
  const size_t h_base = (static_cast<size_t>(t) * 4 + s) * 2048;
  const float* y_row  = y + static_cast<size_t>(t) * 2048;

  float ss = 0.0f;
  for (int blk = 0; blk < 64; ++blk) {
    const int c = blk * 32 + lane;
    const float hv = fmaf(alpha, dt_ldca_f32(y_row + c), dt_ldca_f32(H + h_base + c));
    H[h_base + c] = hv;
    ss += hv * hv;
  }
  if (!next_w1p) return;

  const float tot = dt_warp_sum(ss);
  const float r = rsqrtf(tot * (1.0f / 2048.0f) + eps);
  const float* w_row = next_w1p + static_cast<size_t>(s) * 2048;
  for (int blk = 0; blk < 64; ++blk) {
    const int c = blk * 32 + lane;
    const float hn = H[h_base + c] * r * __ldg(w_row + c);
    Hn_next[h_base + c] = hn;
    if (Hn_h_next) Hn_h_next[h_base + c] = __float2half_rn(hn);
    if (Hn_qx_next && Hn_xsc_next) {
      const float am = dt_warp_max(fabsf(hn));
      const float sc = am * (1.0f / 127.0f);
      const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
      const int qi = max(-127, min(127, __float2int_rn(hn * inv)));
      const uint32_t q0 = static_cast<uint32_t>(qi) & 0xFFu;
      const uint32_t q1 = __shfl_down_sync(0xffffffffu, q0, 1);
      const uint32_t q2 = __shfl_down_sync(0xffffffffu, q0, 2);
      const uint32_t q3 = __shfl_down_sync(0xffffffffu, q0, 3);
      const size_t qbase = (static_cast<size_t>(t) * 4 + s) * 512 + blk * 8;
      if ((lane & 3) == 0) {
        Hn_qx_next[qbase + (lane >> 2)] =
            static_cast<int32_t>(q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
      }
      if (lane == 0) Hn_xsc_next[(static_cast<size_t>(t) * 4 + s) * 64 + blk] = sc;
    }
  }
}

template <bool UsePDL>
__global__ void __launch_bounds__(128, 8)
k_dt_hc_combine_norm_64(
    float* __restrict__ H, const float* __restrict__ y, const float* __restrict__ inj4,
    const float* __restrict__ next_w1p,
    float* __restrict__ Hn_next, __half* __restrict__ Hn_h_next,
    int32_t* __restrict__ Hn_qx_next, float* __restrict__ Hn_xsc_next,
    uint32_t* __restrict__ bar_cnt, uint32_t* __restrict__ bar_gen,
    float* __restrict__ ss_slots, float eps, int T) {
  __shared__ uint32_t s_gen;
  const int blk  = static_cast<int>(blockIdx.x);
  const int s    = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int c    = blk * 32 + lane;

  const float wv = next_w1p ? __ldg(next_w1p + s * 2048 + c) : 1.0f;
  if constexpr (UsePDL) dt_pdl_wait();

  for (int t = 0; t < T; ++t) {
    if (next_w1p) {
      if (threadIdx.x == 0) s_gen = dt_ld_acq_u32(bar_gen);
      __syncthreads();
    }
    const uint32_t gen = next_w1p ? s_gen : 0u;
    const int cur_slot = static_cast<int>(gen & 3u);
    const int clr_slot = static_cast<int>((gen + 2u) & 3u);
    if (next_w1p && blk == 0 && threadIdx.x < 4) ss_slots[clr_slot * 4 + threadIdx.x] = 0.0f;

    const size_t h_off = (static_cast<size_t>(t) * 4 + s) * 2048 + c;
    const float h_old = dt_ldca_f32(H + h_off);
    const float yv    = dt_ldca_f32(y + static_cast<size_t>(t) * 2048 + c);
    const float alpha = dt_ldca_f32(inj4 + static_cast<size_t>(t) * 4 + s);
    const float hv    = fmaf(alpha, yv, h_old);
    H[h_off] = hv;

    if (next_w1p) {
      const float ss_w = dt_warp_sum(hv * hv);
      if (lane == 0) atomicAdd(&ss_slots[cur_slot * 4 + s], ss_w);
      dt_gpu_barrier(bar_cnt, bar_gen, gen, 64);

      const float tot = dt_ldcg_f32(&ss_slots[cur_slot * 4 + s]);
      const float r = rsqrtf(tot * (1.0f / 2048.0f) + eps);
      const float hn = hv * r * wv;
      Hn_next[h_off] = hn;
      if (Hn_h_next) Hn_h_next[h_off] = __float2half_rn(hn);
      if (Hn_qx_next && Hn_xsc_next) {
        const float am = dt_warp_max(fabsf(hn));
        const float sc = am * (1.0f / 127.0f);
        const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        const int qi = max(-127, min(127, __float2int_rn(hn * inv)));
        const uint32_t q0 = static_cast<uint32_t>(qi) & 0xFFu;
        const uint32_t q1 = __shfl_down_sync(0xffffffffu, q0, 1);
        const uint32_t q2 = __shfl_down_sync(0xffffffffu, q0, 2);
        const uint32_t q3 = __shfl_down_sync(0xffffffffu, q0, 3);
        const size_t qbase = (static_cast<size_t>(t) * 4 + s) * 512 + blk * 8;
        if ((lane & 3) == 0) {
          Hn_qx_next[qbase + (lane >> 2)] =
              static_cast<int32_t>(q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
        }
        if (lane == 0) Hn_xsc_next[(static_cast<size_t>(t) * 4 + s) * 64 + blk] = sc;
      }
    }
  }
  if constexpr (UsePDL) dt_pdl_trigger();
}

// ---- 1-Kernel In-Register Fused LNORD (K=6/8) [2048, 4096] GEMV + HC_combine_norm ----
// Grid = 128 CTAs (100% resident!), Block = 256 (8 K-warps = 1 group/warp -> 2x faster!)
template <int K_BITS, bool UsePDL>
__global__ void __launch_bounds__(256, 3)
k_dt_out_hc_lnord_m1(
    const uint4* __restrict__ lno, const uint16_t* __restrict__ lut8,
    const float* __restrict__ tau, const int8_t* __restrict__ qx,
    const float* __restrict__ alpha,
    float* __restrict__ H, const float* __restrict__ inj4,
    const float* __restrict__ next_w1p,
    float* __restrict__ Hn_next, __half* __restrict__ Hn_h_next,
    uint32_t* __restrict__ bar_cnt, uint32_t* __restrict__ bar_gen,
    float* __restrict__ ss_slots, float eps, int K_dim) {
  constexpr int NU  = K_BITS / 2;
  constexpr int T_C = 12 - K_BITS;
  constexpr int TS  = 3 * K_BITS - 12;
  constexpr unsigned PM = (1u << (2 * K_BITS)) - 1u;
  constexpr unsigned TM = (1u << T_C) - 1u;

  __shared__ __align__(16) uint16_t s_lut[4096];
  __shared__ float s_red[8][16];
  __shared__ float s_y[16];
  __shared__ uint32_t s_gen;

  const int tile = static_cast<int>(blockIdx.x);
  const int tid  = threadIdx.x;
  const int warp = tid >> 5;  // 0..7 -> 1 group per warp for K=4096!
  const int lane = tid & 31;
  const int gi   = lane >> 2;
  const int tig  = lane & 3;
  const int src  = (lane & ~3) | ((tig + 3) & 3);
  const int G    = K_dim >> 9;

  for (int i = tid; i < 512; i += 256) {
    reinterpret_cast<uint4*>(s_lut)[i] = __ldg(reinterpret_cast<const uint4*>(lut8) + i);
  }
  __syncthreads();
  if constexpr (UsePDL) dt_pdl_wait();

  if (next_w1p) {
    if (tid == 0) s_gen = dt_ld_acq_u32(bar_gen);
    __syncthreads();
  }
  const uint32_t gen = next_w1p ? s_gen : 0u;
  const int cur_slot = static_cast<int>(gen & 3u);
  const int clr_slot = static_cast<int>((gen + 2u) & 3u);
  if (next_w1p && tile == 0 && tid < 4) ss_slots[clr_slot * 4 + tid] = 0.0f;

  auto pair_a = [&](unsigned p, unsigned q) -> unsigned {
    const unsigned W = q | (p << T_C);
    return static_cast<unsigned>(s_lut[W & 0xFFFu]) |
           (static_cast<unsigned>(s_lut[(W >> K_BITS) & 0xFFFu]) << 16);
  };

  const uint4* tile_sp = lno + static_cast<size_t>(tile) * G * 2 * NU * 32 + lane;
  float pacc0 = 0.0f, pacc2 = 0.0f;

  for (int g = warp; g < G; g += 8) {
    int d[4] = {0, 0, 0, 0};
#if !Q4_HAS_SM80
    DtLnoAcc<false> lacc;
    lacc.reset();
#endif
    const uint4* gsp = tile_sp + static_cast<size_t>(g) * 2 * NU * 32;
    uint4 nx[NU];
    #pragma unroll
    for (int u = 0; u < NU; ++u) nx[u] = dt_ldl2pf_u4(gsp + 32 * u);

    #pragma unroll
    for (int blk = 0; blk < 2; ++blk) {
      unsigned w[4 * NU];
      #pragma unroll
      for (int u = 0; u < NU; ++u) {
        w[4 * u + 0] = nx[u].x; w[4 * u + 1] = nx[u].y;
        w[4 * u + 2] = nx[u].z; w[4 * u + 3] = nx[u].w;
      }
      if (blk == 0) {
        const uint4* sp1 = gsp + NU * 32;
        #pragma unroll
        for (int u = 0; u < NU; ++u) nx[u] = dt_ldl2pf_u4(sp1 + 32 * u);
      }
      const uint4* xp = (gi == 0) ? reinterpret_cast<const uint4*>(
          qx + static_cast<size_t>(g) * 512 + blk * 256 + 64 * tig) : nullptr;
      uint4 xb = make_uint4(0u, 0u, 0u, 0u);
      const unsigned carry_e = (w[K_BITS - 1] >> (32 - T_C)) | ((w[2 * K_BITS - 1] >> (32 - T_C)) << T_C);
      const unsigned nbv = __shfl_sync(0xffffffffu, carry_e, src);
      unsigned q0 = tig ? (nbv & TM) : 0u;
      unsigned q1 = tig ? (nbv >> T_C) : 0u;

      #pragma unroll
      for (int m = 0; m < 8; ++m) {
        const unsigned f0  = dt_lno_field<K_BITS>(w, m);
        const unsigned f1  = dt_lno_field<K_BITS>(w + K_BITS, m);
        const unsigned p10 = f0 & PM, p20 = f0 >> (2 * K_BITS);
        const unsigned p11 = f1 & PM, p21 = f1 >> (2 * K_BITS);
        unsigned A[4];
        A[0] = pair_a(p10, q0);
        A[2] = pair_a(p20, p10 >> TS);
        A[1] = pair_a(p11, q1);
        A[3] = pair_a(p21, p11 >> TS);
        q0 = p20 >> TS; q1 = p21 >> TS;
        if ((m & 1) == 0) xb = xp ? dt_ldca_u4(xp + (m >> 1)) : make_uint4(0u, 0u, 0u, 0u);
        const uint2 bv = (m & 1) ? make_uint2(xb.z, xb.w) : make_uint2(xb.x, xb.y);
#if Q4_HAS_SM80
        dt_lno_mma_s8<true>(d, A, bv);
#else
        lacc.step(A, bv, tig, 1);
#endif
      }
    }
#if !Q4_HAS_SM80
    lacc.finalize(d, tig);
#endif
    if (tig == 0) {
      const float a0 = dt_ldca_f32(alpha + g);
      pacc0 = __fadd_rn(pacc0, __fmul_rn(a0, static_cast<float>(d[0])));
      pacc2 = __fadd_rn(pacc2, __fmul_rn(a0, static_cast<float>(d[2])));
    }
  }

  if (tig == 0) {
    s_red[warp][gi]     = pacc0;
    s_red[warp][gi + 8] = pacc2;
  }
  __syncthreads();
  if (tid < 16) {
    const int row = tile * 16 + tid;
    float sum = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) sum += s_red[w][tid];
    s_y[tid] = __fmul_rn(sum, __ldg(tau + row));
  }
  __syncthreads();

  // First 4 warps = 4 streams, lane < 16 = 16 cols of this tile
  float hv = 0.0f;
  const int s = warp;
  const int c = tile * 16 + lane;
  if (s < 4 && lane < 16) {
    const float h_old = dt_ldca_f32(H + s * 2048 + c);
    const float a_s   = dt_ldca_f32(inj4 + s);
    hv = fmaf(a_s, s_y[lane], h_old);
    H[s * 2048 + c] = hv;
  }
  if (next_w1p) {
    if (s < 4) {
      const float sq = (lane < 16) ? (hv * hv) : 0.0f;
      const float sw = dt_warp_sum(sq);
      if (lane == 0) atomicAdd(&ss_slots[cur_slot * 4 + s], sw);
    }
    dt_gpu_barrier(bar_cnt, bar_gen, gen, 128);
    if constexpr (UsePDL) dt_pdl_trigger();
    if (s < 4 && lane < 16) {
      const float tot = dt_ldcg_f32(&ss_slots[cur_slot * 4 + s]);
      const float r   = rsqrtf(tot * (1.0f / 2048.0f) + eps);
      const float hn  = hv * r * __ldg(next_w1p + s * 2048 + c);
      Hn_next[s * 2048 + c] = hn;
      if (Hn_h_next) Hn_h_next[s * 2048 + c] = __float2half_rn(hn);
    }
  } else {
    if constexpr (UsePDL) dt_pdl_trigger();
  }
}

// ============================================================================
// COMPONENT 2: Ultra-Fused HC_pre (NVFP4 / Q8_32 / MXFP8)
//   - Mode A (single_kernel_m1=true, T==1): ONE SINGLE 170-CTA, 384-THR (12-warp)
//     Fused Kernel!
//       Phase 1: 2,040 warps across 2,080 chunks (1.02 chunks/warp!)
//       170-CTA L2 Barrier (~0.25 us)
//       Phase 2: 12 warps = 12 cols/CTA, EXACT 1-warp-per-column (4 streams x 8 lanes!)
//                ZERO loop, 100% thread utilization, in-warp 4-stream combine!
//   - Mode B (single_kernel_m1=false or T>1): 2-Kernel 170-SM-Aligned PDL Pair
// ============================================================================

// Helper: BF16 inj chunk dot (256 elems = 32 uint4s = EXACTLY 1 uint4/lane!)
__device__ __forceinline__ float dt_hc_inj_chunk256(
    const uint16_t* __restrict__ W_inj, const float* __restrict__ Hn,
    int s, int chunk, int lane) {
  const uint4*  wp = reinterpret_cast<const uint4*>(W_inj + static_cast<size_t>(s) * 8192 + chunk * 256);
  const float4* xp = reinterpret_cast<const float4*>(Hn + chunk * 256);
  const uint4  wv = dt_ldl2pf_u4(wp + lane);
  const float4 x0 = dt_ldca_f4(xp + 2 * lane + 0);
  const float4 x1 = dt_ldca_f4(xp + 2 * lane + 1);
  return dt_warp_sum(dt_bf16_dot8(wv, x0, x1));
}

// ---- Mode A1: 1-Kernel 170-CTA x 512-thr (16 warps/CTA = 2,720 warps!) Fused HC_pre (NVFP4, M=1) ----
// Phase 1: 2,048 W_down tasks + 128 W_inj tasks = 2,176 uniform 1-uint4/lane tasks <= 2,720 warps -> 1.000 PASS!
// Phase 2: 2,048 cols <= 2,720 warps (12 or 13 warps/CTA) -> 1.000 PASS, ZERO stragglers!
template <bool UsePDL>
__global__ void __launch_bounds__(512, 1)
k_dt_hc_pre_fused_nvfp4_m1(
    const uint8_t* __restrict__ Wd, const uint8_t* __restrict__ Wds, const float* __restrict__ Wd_out,
    const uint16_t* __restrict__ W_inj,
    const uint8_t* __restrict__ Wu, const uint8_t* __restrict__ Wus, const float* __restrict__ Wu_out,
    const float* __restrict__ Hn, const __half* __restrict__ Hn_h,
    float* __restrict__ x_out, __half* __restrict__ x_h_out, float* __restrict__ inj_out,
    uint32_t* __restrict__ bar_cnt, uint32_t* __restrict__ bar_gen,
    float* __restrict__ lo_part_slots) {
  __shared__ __align__(16) __half s_lo_h[256];
  __shared__ uint32_t s_gen;

  const int bid  = static_cast<int>(blockIdx.x);
  const int gdim = static_cast<int>(gridDim.x);  // 170
  const int tid  = threadIdx.x;                  // 0..511
  const int warp = tid >> 5;                     // 0..15
  const int lane = tid & 31;
  const int nwarps_g = gdim * 16;                // 2720
  const int gw = bid * 16 + warp;

  const float wd_out = Wd_out ? __ldg(Wd_out) : 1.0f;
  const float wu_out = Wu_out ? __ldg(Wu_out) : 1.0f;
  const uint4*    Wd_u4  = reinterpret_cast<const uint4*>(Wd);
  const uint16_t* Wds_u2 = reinterpret_cast<const uint16_t*>(Wds);
  const uint4*    Wu_u4  = reinterpret_cast<const uint4*>(Wu);
  const uint16_t* Wus_u2 = reinterpret_cast<const uint16_t*>(Wus);
  const uint4*    Hnh_u4 = reinterpret_cast<const uint4*>(Hn_h);

  const int n_tasks = (W_inj != nullptr) ? (2048 + 128) : 2048;

  // Prefetch weight BEFORE PDL wait (EVERY active warp does at most 1 task!)
  uint4 w0_pf = make_uint4(0, 0, 0, 0);
  uint16_t s0_pf = 0u;
  if (gw < 2048) {
    const int r0 = gw >> 3;
    const int c0 = gw & 7;
    w0_pf = dt_ldl2pf_u4(Wd_u4 + static_cast<size_t>(r0) * 256 + c0 * 32 + lane);
    s0_pf = __ldg(Wds_u2 + static_cast<size_t>(r0) * 256 + c0 * 32 + lane);
  }
  if constexpr (UsePDL) dt_pdl_wait();

  if (tid == 0) s_gen = dt_ld_acq_u32(bar_gen);
  __syncthreads();
  const uint32_t gen = s_gen;
  const int cur_slot = static_cast<int>(gen & 3u);
  const int clr_slot = static_cast<int>((gen + 2u) & 3u);
  if (bid == 0 && tid < 260) lo_part_slots[clr_slot * 260 + tid] = 0.0f;

  // ---- PHASE 1: 100% single-pass (2176 <= 2720 warps!) ----
  float* cur_part = lo_part_slots + cur_slot * 260;
  for (int task = gw; task < n_tasks; task += nwarps_g) {
    if (task < 2048) {
      const int row   = task >> 3;
      const int chunk = task & 7;
      const int k = chunk * 32 + lane;
      const uint4 wv = (task == gw) ? w0_pf : dt_ldl2pf_u4(Wd_u4 + static_cast<size_t>(row) * 256 + k);
      const float2 sc = dt_e4m3x2_f32x2((task == gw) ? s0_pf : __ldg(Wds_u2 + static_cast<size_t>(row) * 256 + k));
      const uint4 xa0 = dt_ldca_u4(Hnh_u4 + 4 * k + 0);
      const uint4 xa1 = dt_ldca_u4(Hnh_u4 + 4 * k + 1);
      const uint4 xb0 = dt_ldca_u4(Hnh_u4 + 4 * k + 2);
      const uint4 xb1 = dt_ldca_u4(Hnh_u4 + 4 * k + 3);
      float acc = dt_nvfp4_dot16_u4(wv.x, wv.y, xa0, xa1) * sc.x +
                  dt_nvfp4_dot16_u4(wv.z, wv.w, xb0, xb1) * sc.y;
      acc = dt_warp_sum(acc);
      if (lane == 0) atomicAdd(&cur_part[row], acc);
    } else {
      const int ij = task - 2048;  // 0..127 -> 4 rows x 32 chunks of 256!
      const int s  = ij >> 5;
      const int ch = ij & 31;
      const float acc = dt_hc_inj_chunk256(W_inj, Hn, s, ch, lane);
      if (lane == 0) atomicAdd(&cur_part[256 + s], acc);
    }
  }

  // ---- 170-CTA L2 Barrier ----
  dt_gpu_barrier(bar_cnt, bar_gen, gen, gdim);

  // ---- PHASE 2: SiLU / 2*Sigmoid -> 512B SMEM -> 100% single-pass up[8192,256] + Mix! ----
  if (bid == 0 && W_inj != nullptr && inj_out != nullptr && tid < 4) {
    const float v = dt_ldcg_f32(&cur_part[256 + tid]) * 0.25f;
    inj_out[tid] = 2.0f / (1.0f + expf(-v));
  }
  if (tid < 256) {
    const float v = dt_ldcg_f32(&cur_part[tid]) * wd_out * 0.25f;
    s_lo_h[tid] = __float2half_rn(v / (1.0f + expf(-v)));
  }
  __syncthreads();

  const int sub = lane & 7;
  const int s   = lane >> 3;
  const uint4* s_lo_u4 = reinterpret_cast<const uint4*>(s_lo_h);
  const uint4 lo0 = s_lo_u4[4 * sub + 0];
  const uint4 lo1 = s_lo_u4[4 * sub + 1];
  const uint4 lo2 = s_lo_u4[4 * sub + 2];
  const uint4 lo3 = s_lo_u4[4 * sub + 3];

  const int base_c = 2048 / gdim;
  const int rem_c  = 2048 % gdim;
  const int c0     = bid * base_c + min(bid, rem_c);
  const int c_cnt  = base_c + (bid < rem_c ? 1 : 0);  // 12 or 13 <= 16 warps!

  for (int loc = warp; loc < c_cnt; loc += 16) {
    const int c = c0 + loc;
    const int row = s * 2048 + c;
    const uint4 wv = dt_ldl2pf_u4(Wu_u4 + static_cast<size_t>(row) * 8 + sub);
    const float2 sc = dt_e4m3x2_f32x2(__ldg(Wus_u2 + static_cast<size_t>(row) * 8 + sub));
    float d = dt_nvfp4_dot16_u4(wv.x, wv.y, lo0, lo1) * sc.x +
              dt_nvfp4_dot16_u4(wv.z, wv.w, lo2, lo3) * sc.y;
    d = dt_q8_sum_mask(d, 0xffffffffu) * wu_out;
    float term = (sub == 0) ? ((1.0f / (1.0f + expf(-d))) * dt_ldca_f32(Hn + row)) : 0.0f;
    term += __shfl_xor_sync(0xffffffffu, term, 8);
    term += __shfl_xor_sync(0xffffffffu, term, 16);
    if (lane == 0) {
      const float xv = 0.25f * term;
      x_out[c] = xv;
      if (x_h_out) x_h_out[c] = __float2half_rn(xv);
    }
  }
  if constexpr (UsePDL) dt_pdl_trigger();
}

// ---- Mode A2: 1-Kernel 170-CTA x 512-thr Fused HC_pre (Q8_32, M=1) ----
template <bool UsePDL>
__global__ void __launch_bounds__(512, 1)
k_dt_hc_pre_fused_q8_m1(
    const int8_t* __restrict__ Wdq, const __half* __restrict__ Wds,
    const uint16_t* __restrict__ W_inj,
    const int8_t* __restrict__ Wuq, const __half* __restrict__ Wus,
    const float* __restrict__ Hn, const int32_t* __restrict__ Hn_qx, const float* __restrict__ Hn_xsc,
    float* __restrict__ x_out, __half* __restrict__ x_h_out, float* __restrict__ inj_out,
    uint32_t* __restrict__ bar_cnt, uint32_t* __restrict__ bar_gen,
    float* __restrict__ lo_part_slots) {
  __shared__ __align__(16) int32_t s_lo_qx[64];
  __shared__ float s_lo_xsc[8];
  __shared__ uint32_t s_gen;

  const int bid  = static_cast<int>(blockIdx.x);
  const int gdim = static_cast<int>(gridDim.x);
  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nwarps_g = gdim * 16;
  const int gw = bid * 16 + warp;

  const int4* Wd_i4 = reinterpret_cast<const int4*>(Wdq);
  const int4* Wu_i4 = reinterpret_cast<const int4*>(Wuq);
  const int4* Hx_i4 = reinterpret_cast<const int4*>(Hn_qx);

  const int n_tasks = (W_inj != nullptr) ? (2048 + 128) : 2048;

  int4 w0_pf = make_int4(0,0,0,0), w1_pf = make_int4(0,0,0,0);
  __half s0_pf = __float2half_rn(0.0f);
  if (gw < 2048) {
    const int r0 = gw >> 3;
    const int c0 = gw & 7;
    const int b  = c0 * 32 + lane;
    const int i4 = c0 * 64 + lane;
    w0_pf = dt_ldl2pf_i4(Wd_i4 + static_cast<size_t>(r0) * 512 + i4);
    w1_pf = dt_ldl2pf_i4(Wd_i4 + static_cast<size_t>(r0) * 512 + i4 + 32);
    s0_pf = __ldg(Wds + static_cast<size_t>(r0) * 256 + b);
  }
  if constexpr (UsePDL) dt_pdl_wait();

  if (tid == 0) s_gen = dt_ld_acq_u32(bar_gen);
  __syncthreads();
  const uint32_t gen = s_gen;
  const int cur_slot = static_cast<int>(gen & 3u);
  const int clr_slot = static_cast<int>((gen + 2u) & 3u);
  if (bid == 0 && tid < 260) lo_part_slots[clr_slot * 260 + tid] = 0.0f;

  // ---- PHASE 1 ----
  float* cur_part = lo_part_slots + cur_slot * 260;
  for (int task = gw; task < n_tasks; task += nwarps_g) {
    if (task < 2048) {
      const int row   = task >> 3;
      const int chunk = task & 7;
      const int b  = chunk * 32 + lane;
      const int i4 = chunk * 64 + lane;
      const int4 w0 = (task == gw) ? w0_pf : dt_ldl2pf_i4(Wd_i4 + static_cast<size_t>(row) * 512 + i4);
      const int4 w1 = (task == gw) ? w1_pf : dt_ldl2pf_i4(Wd_i4 + static_cast<size_t>(row) * 512 + i4 + 32);
      const float ws = __half2float((task == gw) ? s0_pf : __ldg(Wds + static_cast<size_t>(row) * 256 + b));
      const int4 x0 = dt_ldca_i4(Hx_i4 + i4);
      const int4 x1 = dt_ldca_i4(Hx_i4 + i4 + 32);
      const float xs = dt_ldca_f32(Hn_xsc + b);
      float acc = static_cast<float>(dt_dp4a_32_coalesced_warp(w0, w1, x0, x1, lane)) * (ws * xs);
      acc = dt_warp_sum(acc);
      if (lane == 0) atomicAdd(&cur_part[row], acc);
    } else {
      const int ij = task - 2048;
      const int s  = ij >> 5;
      const int ch = ij & 31;
      const float acc = dt_hc_inj_chunk256(W_inj, Hn, s, ch, lane);
      if (lane == 0) atomicAdd(&cur_part[256 + s], acc);
    }
  }

  dt_gpu_barrier(bar_cnt, bar_gen, gen, gdim);

  // ---- PHASE 2 ----
  if (bid == 0 && W_inj != nullptr && inj_out != nullptr && tid < 4) {
    const float v = dt_ldcg_f32(&cur_part[256 + tid]) * 0.25f;
    inj_out[tid] = 2.0f / (1.0f + expf(-v));
  }
  if (tid < 64) {
    const int b  = tid >> 3;
    const int sl = tid & 7;
    const float4 v4 = dt_ldcg_f4(reinterpret_cast<const float4*>(cur_part) + tid);
    const float x0 = v4.x * 0.25f, x1 = v4.y * 0.25f, x2 = v4.z * 0.25f, x3 = v4.w * 0.25f;
    const float l0 = x0 / (1.0f + expf(-x0));
    const float l1 = x1 / (1.0f + expf(-x1));
    const float l2 = x2 / (1.0f + expf(-x2));
    const float l3 = x3 / (1.0f + expf(-x3));
    float am = fmaxf(fmaxf(fabsf(l0), fabsf(l1)), fmaxf(fabsf(l2), fabsf(l3)));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    const float sc  = am * (1.0f / 127.0f);
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    const uint32_t q0 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(l0 * inv)))) & 0xFFu;
    const uint32_t q1 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(l1 * inv)))) & 0xFFu;
    const uint32_t q2 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(l2 * inv)))) & 0xFFu;
    const uint32_t q3 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(l3 * inv)))) & 0xFFu;
    s_lo_qx[tid] = static_cast<int32_t>(q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
    if (sl == 0) s_lo_xsc[b] = sc;
  }
  __syncthreads();

  const int sub = lane & 7;
  const int s   = lane >> 3;
  const int4* s_lo_i4 = reinterpret_cast<const int4*>(s_lo_qx);
  const int4 lo0 = s_lo_i4[sub];
  const int4 lo1 = s_lo_i4[8 + sub];
  const float lo_sc = s_lo_xsc[sub];

  const int base_c = 2048 / gdim;
  const int rem_c  = 2048 % gdim;
  const int c0     = bid * base_c + min(bid, rem_c);
  const int c_cnt  = base_c + (bid < rem_c ? 1 : 0);

  for (int loc = warp; loc < c_cnt; loc += 16) {
    const int c = c0 + loc;
    const int row = s * 2048 + c;
    const int4 w0 = dt_ldl2pf_i4(Wu_i4 + static_cast<size_t>(row) * 16 + sub);
    const int4 w1 = dt_ldl2pf_i4(Wu_i4 + static_cast<size_t>(row) * 16 + 8 + sub);
    const float ws = __half2float(__ldg(Wus + static_cast<size_t>(row) * 8 + sub));
    float d = static_cast<float>(dt_dp4a_32_coalesced_sub8(w0, w1, lo0, lo1, lane)) * (ws * lo_sc);
    d = dt_q8_sum_mask(d, 0xffffffffu);
    float term = (sub == 0) ? ((1.0f / (1.0f + expf(-d))) * dt_ldca_f32(Hn + row)) : 0.0f;
    term += __shfl_xor_sync(0xffffffffu, term, 8);
    term += __shfl_xor_sync(0xffffffffu, term, 16);
    if (lane == 0) {
      const float xv = 0.25f * term;
      x_out[c] = xv;
      if (x_h_out) x_h_out[c] = __float2half_rn(xv);
    }
  }
  if constexpr (UsePDL) dt_pdl_trigger();
}

// ---- Mode A3: 1-Kernel 170-CTA x 512-thr Fused HC_pre (MXFP8, M=1) ----
template <bool UsePDL>
__global__ void __launch_bounds__(512, 1)
k_dt_hc_pre_fused_mxfp8_m1(
    const uint8_t* __restrict__ Wd, const uint8_t* __restrict__ Wds, const float* __restrict__ Wd_out,
    const uint16_t* __restrict__ W_inj,
    const uint8_t* __restrict__ Wu, const uint8_t* __restrict__ Wus, const float* __restrict__ Wu_out,
    const float* __restrict__ Hn, const __half* __restrict__ Hn_h,
    float* __restrict__ x_out, __half* __restrict__ x_h_out, float* __restrict__ inj_out,
    uint32_t* __restrict__ bar_cnt, uint32_t* __restrict__ bar_gen,
    float* __restrict__ lo_part_slots) {
  __shared__ __align__(16) __half s_lo_h[256];
  __shared__ uint32_t s_gen;

  const int bid  = static_cast<int>(blockIdx.x);
  const int gdim = static_cast<int>(gridDim.x);
  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nwarps_g = gdim * 16;
  const int gw = bid * 16 + warp;

  const float wd_out = Wd_out ? __ldg(Wd_out) : 1.0f;
  const float wu_out = Wu_out ? __ldg(Wu_out) : 1.0f;
  const uint4* Wd_u4  = reinterpret_cast<const uint4*>(Wd);
  const uint4* Wu_u4  = reinterpret_cast<const uint4*>(Wu);
  const uint4* Hnh_u4 = reinterpret_cast<const uint4*>(Hn_h);

  const int n_tasks = (W_inj != nullptr) ? (2048 + 128) : 2048;

  uint4 w0_pf = make_uint4(0,0,0,0), w1_pf = make_uint4(0,0,0,0);
  uint8_t s0_pf = 127u;
  if (gw < 2048) {
    const int r0 = gw >> 3;
    const int c0 = gw & 7;
    const int b = c0 * 32 + lane;
    w0_pf = dt_ldl2pf_u4(Wd_u4 + static_cast<size_t>(r0) * 512 + 2 * b + 0);
    w1_pf = dt_ldl2pf_u4(Wd_u4 + static_cast<size_t>(r0) * 512 + 2 * b + 1);
    s0_pf = __ldg(Wds + static_cast<size_t>(r0) * 256 + b);
  }
  if constexpr (UsePDL) dt_pdl_wait();

  if (tid == 0) s_gen = dt_ld_acq_u32(bar_gen);
  __syncthreads();
  const uint32_t gen = s_gen;
  const int cur_slot = static_cast<int>(gen & 3u);
  const int clr_slot = static_cast<int>((gen + 2u) & 3u);
  if (bid == 0 && tid < 260) lo_part_slots[clr_slot * 260 + tid] = 0.0f;

  // ---- PHASE 1 ----
  float* cur_part = lo_part_slots + cur_slot * 260;
  for (int task = gw; task < n_tasks; task += nwarps_g) {
    if (task < 2048) {
      const int row   = task >> 3;
      const int chunk = task & 7;
      const int b = chunk * 32 + lane;
      const uint4 w0 = (task == gw) ? w0_pf : dt_ldl2pf_u4(Wd_u4 + static_cast<size_t>(row) * 512 + 2 * b + 0);
      const uint4 w1 = (task == gw) ? w1_pf : dt_ldl2pf_u4(Wd_u4 + static_cast<size_t>(row) * 512 + 2 * b + 1);
      const float sc = dt_ue8m0_f32((task == gw) ? s0_pf : __ldg(Wds + static_cast<size_t>(row) * 256 + b));
      const uint4 xa0 = dt_ldca_u4(Hnh_u4 + 4 * b + 0);
      const uint4 xa1 = dt_ldca_u4(Hnh_u4 + 4 * b + 1);
      const uint4 xb0 = dt_ldca_u4(Hnh_u4 + 4 * b + 2);
      const uint4 xb1 = dt_ldca_u4(Hnh_u4 + 4 * b + 3);
      float acc = dt_mxfp8_dot32_u4(w0, w1, xa0, xa1, xb0, xb1) * sc;
      acc = dt_warp_sum(acc);
      if (lane == 0) atomicAdd(&cur_part[row], acc);
    } else {
      const int ij = task - 2048;
      const int s  = ij >> 5;
      const int ch = ij & 31;
      const float acc = dt_hc_inj_chunk256(W_inj, Hn, s, ch, lane);
      if (lane == 0) atomicAdd(&cur_part[256 + s], acc);
    }
  }

  dt_gpu_barrier(bar_cnt, bar_gen, gen, gdim);

  // ---- PHASE 2 ----
  if (bid == 0 && W_inj != nullptr && inj_out != nullptr && tid < 4) {
    const float v = dt_ldcg_f32(&cur_part[256 + tid]) * 0.25f;
    inj_out[tid] = 2.0f / (1.0f + expf(-v));
  }
  if (tid < 256) {
    const float v = dt_ldcg_f32(&cur_part[tid]) * wd_out * 0.25f;
    s_lo_h[tid] = __float2half_rn(v / (1.0f + expf(-v)));
  }
  __syncthreads();

  const int sub = lane & 7;
  const int s   = lane >> 3;
  const uint4* s_lo_u4 = reinterpret_cast<const uint4*>(s_lo_h);
  const uint4 lo0 = s_lo_u4[4 * sub + 0];
  const uint4 lo1 = s_lo_u4[4 * sub + 1];
  const uint4 lo2 = s_lo_u4[4 * sub + 2];
  const uint4 lo3 = s_lo_u4[4 * sub + 3];

  const int base_c = 2048 / gdim;
  const int rem_c  = 2048 % gdim;
  const int c0     = bid * base_c + min(bid, rem_c);
  const int c_cnt  = base_c + (bid < rem_c ? 1 : 0);

  for (int loc = warp; loc < c_cnt; loc += 16) {
    const int c = c0 + loc;
    const int row = s * 2048 + c;
    const uint4 w0 = dt_ldl2pf_u4(Wu_u4 + static_cast<size_t>(row) * 16 + 2 * sub + 0);
    const uint4 w1 = dt_ldl2pf_u4(Wu_u4 + static_cast<size_t>(row) * 16 + 2 * sub + 1);
    const float sc = dt_ue8m0_f32(__ldg(Wus + static_cast<size_t>(row) * 8 + sub));
    float d = dt_mxfp8_dot32_u4(w0, w1, lo0, lo1, lo2, lo3) * sc;
    d = dt_q8_sum_mask(d, 0xffffffffu) * wu_out;
    float term = (sub == 0) ? ((1.0f / (1.0f + expf(-d))) * dt_ldca_f32(Hn + row)) : 0.0f;
    term += __shfl_xor_sync(0xffffffffu, term, 8);
    term += __shfl_xor_sync(0xffffffffu, term, 16);
    if (lane == 0) {
      const float xv = 0.25f * term;
      x_out[c] = xv;
      if (x_h_out) x_h_out[c] = __float2half_rn(xv);
    }
  }
  if constexpr (UsePDL) dt_pdl_trigger();
}

// ---- Mode B: 2-Kernel High-Occupancy PDL HC_pre (M=1 & M=2..8, 1 CTA/row Down + 512-CTA 4-col/CTA Up!) ----
//   - Down: dim3(n_rows=260), 256 thr, 2 CTA/SM = 16 warps/SM, 100% pre-wait weight prefetch, 0 row loop!
//   - Up:   dim3(512), 128 thr (4 warps = 4 cols/CTA, 512*4=2048 EXACT), 4 CTA/SM = 16 warps/SM, 100% pre-wait Wu prefetch!
//   - NVFP4 uses 16-elem dt_dot16_unpacked_u4 -> 2x fewer f32/fmaf AND BIT-EXACT w/ M=1!
template <int FMT, int T_MAX, bool UsePDL>
__global__ void __launch_bounds__(256, 2)
k_dt_hc_down_inj_2k(
    const void* __restrict__ Wd_v, const void* __restrict__ Wds_v, const float* __restrict__ Wd_out,
    const uint16_t* __restrict__ W_inj,
    const float* Hn, const __half* Hn_h,
    const int32_t* Hn_qx, const float* Hn_xsc,
    float* __restrict__ lo_out, __half* __restrict__ lo_h_out, float* __restrict__ inj_out,
    int T) {
  __shared__ float s_red[8][T_MAX];
  const int row  = static_cast<int>(blockIdx.x);
  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const float wd_out = Wd_out ? __ldg(Wd_out) : 1.0f;

  float acc[T_MAX];
  #pragma unroll
  for (int t = 0; t < T_MAX; ++t) acc[t] = 0.0f;

  if (row < 256) {
    if constexpr (FMT == 0) {
      const uint4*    wp = reinterpret_cast<const uint4*>(Wd_v) + static_cast<size_t>(row) * 256;
      const uint16_t* sp = reinterpret_cast<const uint16_t*>(Wds_v) + static_cast<size_t>(row) * 256;
      const uint4 wv = dt_ldl2pf_u4(wp + tid);
      const float2 sc = dt_e4m3x2_f32x2(__ldg(sp + tid));
      if constexpr (UsePDL) dt_pdl_wait();
      const uint4* xh = reinterpret_cast<const uint4*>(Hn_h);
      if constexpr (T_MAX == 1) {
        acc[0] = fmaf(dt_nvfp4_dot16_u4(wv.x, wv.y, dt_ldca_u4(xh + 4 * tid + 0), dt_ldca_u4(xh + 4 * tid + 1)), sc.x,
                      dt_nvfp4_dot16_u4(wv.z, wv.w, dt_ldca_u4(xh + 4 * tid + 2), dt_ldca_u4(xh + 4 * tid + 3)) * sc.y);
      } else {
        __half2 d0[4], d1[4];
        dt_nvfp4_unpack8(wv.x, d0);
        dt_nvfp4_unpack8(wv.y, d1);
        #pragma unroll
        for (int t = 0; t < T_MAX; ++t) if (t < T) {
          const uint4* xt = xh + static_cast<size_t>(t) * 1024 + 4 * tid;
          acc[t] = dt_dot16_unpacked_u4(d0, d1, dt_ldca_u4(xt + 0), dt_ldca_u4(xt + 1)) * sc.x;
        }
        dt_nvfp4_unpack8(wv.z, d0);
        dt_nvfp4_unpack8(wv.w, d1);
        #pragma unroll
        for (int t = 0; t < T_MAX; ++t) if (t < T) {
          const uint4* xt = xh + static_cast<size_t>(t) * 1024 + 4 * tid;
          acc[t] = fmaf(dt_dot16_unpacked_u4(d0, d1, dt_ldca_u4(xt + 2), dt_ldca_u4(xt + 3)), sc.y, acc[t]);
        }
      }
    } else if constexpr (FMT == 1) {
      const int4*   wp = reinterpret_cast<const int4*>(Wd_v) + static_cast<size_t>(row) * 512;
      const __half* sp = reinterpret_cast<const __half*>(Wds_v) + static_cast<size_t>(row) * 256;
      const int4 w0 = dt_ldl2pf_i4(wp + 2 * tid + 0);
      const int4 w1 = dt_ldl2pf_i4(wp + 2 * tid + 1);
      const float ws = __half2float(__ldg(sp + tid));
      if constexpr (UsePDL) dt_pdl_wait();
      const int4* xi = reinterpret_cast<const int4*>(Hn_qx);
      #pragma unroll
      for (int t = 0; t < T_MAX; ++t) if (t < T) {
        const int4 x0 = dt_ldca_i4(xi + static_cast<size_t>(t) * 512 + 2 * tid + 0);
        const int4 x1 = dt_ldca_i4(xi + static_cast<size_t>(t) * 512 + 2 * tid + 1);
        const float xs = dt_ldca_f32(Hn_xsc + static_cast<size_t>(t) * 256 + tid);
        acc[t] = static_cast<float>(dt_dp4a_32(w0, w1, x0, x1)) * (ws * xs);
      }
    } else {
      const uint4*   wp = reinterpret_cast<const uint4*>(Wd_v) + static_cast<size_t>(row) * 512;
      const uint8_t* sp = reinterpret_cast<const uint8_t*>(Wds_v) + static_cast<size_t>(row) * 256;
      const uint4 w0 = dt_ldl2pf_u4(wp + 2 * tid + 0);
      const uint4 w1 = dt_ldl2pf_u4(wp + 2 * tid + 1);
      const float sc = dt_ue8m0_f32(__ldg(sp + tid));
      if constexpr (UsePDL) dt_pdl_wait();
      const uint4* xh = reinterpret_cast<const uint4*>(Hn_h);
      if constexpr (T_MAX == 1) {
        acc[0] = dt_mxfp8_dot32_u4(w0, w1,
                                   dt_ldca_u4(xh + 4 * tid + 0), dt_ldca_u4(xh + 4 * tid + 1),
                                   dt_ldca_u4(xh + 4 * tid + 2), dt_ldca_u4(xh + 4 * tid + 3)) * sc;
      } else {
        __half2 d0[4], d1[4];
        dt_e4m3_unpack8(w0.x, w0.y, d0);
        dt_e4m3_unpack8(w0.z, w0.w, d1);
        #pragma unroll
        for (int t = 0; t < T_MAX; ++t) if (t < T) {
          const uint4* xt = xh + static_cast<size_t>(t) * 1024 + 4 * tid;
          acc[t] = dt_dot16_unpacked_u4(d0, d1, dt_ldca_u4(xt + 0), dt_ldca_u4(xt + 1)) * sc;
        }
        dt_e4m3_unpack8(w1.x, w1.y, d0);
        dt_e4m3_unpack8(w1.z, w1.w, d1);
        #pragma unroll
        for (int t = 0; t < T_MAX; ++t) if (t < T) {
          const uint4* xt = xh + static_cast<size_t>(t) * 1024 + 4 * tid;
          acc[t] = fmaf(dt_dot16_unpacked_u4(d0, d1, dt_ldca_u4(xt + 2), dt_ldca_u4(xt + 3)), sc, acc[t]);
        }
      }
    }
  } else {
    const int s = row - 256;
    const uint4* wp = reinterpret_cast<const uint4*>(W_inj + static_cast<size_t>(s) * 8192);
    const uint4 wv0 = dt_ldl2pf_u4(wp + 0 * 256 + tid);
    const uint4 wv1 = dt_ldl2pf_u4(wp + 1 * 256 + tid);
    const uint4 wv2 = dt_ldl2pf_u4(wp + 2 * 256 + tid);
    const uint4 wv3 = dt_ldl2pf_u4(wp + 3 * 256 + tid);
    if constexpr (UsePDL) dt_pdl_wait();
    #pragma unroll
    for (int t = 0; t < T_MAX; ++t) if (t < T) {
      const float4* xp = reinterpret_cast<const float4*>(Hn + static_cast<size_t>(t) * 8192);
      float a = dt_bf16_dot8(wv0, dt_ldca_f4(xp + 2 * (0 * 256 + tid)), dt_ldca_f4(xp + 2 * (0 * 256 + tid) + 1));
      a += dt_bf16_dot8(wv1, dt_ldca_f4(xp + 2 * (1 * 256 + tid)), dt_ldca_f4(xp + 2 * (1 * 256 + tid) + 1));
      a += dt_bf16_dot8(wv2, dt_ldca_f4(xp + 2 * (2 * 256 + tid)), dt_ldca_f4(xp + 2 * (2 * 256 + tid) + 1));
      a += dt_bf16_dot8(wv3, dt_ldca_f4(xp + 2 * (3 * 256 + tid)), dt_ldca_f4(xp + 2 * (3 * 256 + tid) + 1));
      acc[t] = a;
    }
  }

  #pragma unroll
  for (int t = 0; t < T_MAX; ++t) if (t < T) {
    const float ws = dt_warp_sum(acc[t]);
    if (lane == 0) s_red[warp][t] = ws;
  }
  __syncthreads();
  if (tid < T) {
    float sum = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) sum += s_red[w][tid];
    if (row < 256) {
      const float v = sum * wd_out * 0.25f;
      const float lo = v / (1.0f + expf(-v));
      lo_out[static_cast<size_t>(tid) * 256 + row] = lo;
      if (lo_h_out) lo_h_out[static_cast<size_t>(tid) * 256 + row] = __float2half_rn(lo);
    } else if (inj_out) {
      const float v = sum * 0.25f;
      inj_out[static_cast<size_t>(tid) * 4 + (row - 256)] = 2.0f / (1.0f + expf(-v));
    }
  }
  if constexpr (UsePDL) dt_pdl_trigger();
}

// ---- High-Occupancy Non-Barrier 2-Kernel PDL Tensor Core HC_pre (M=2..8, NVFP4 & Q8_32) ----
//   - Eliminates dt_gpu_barrier completely (works at peak speed on RTX 3090/4090/5090 — ANY SM count!)
//   - 3x-6x higher occupancy (__launch_bounds__(128, 6/4) vs (256, 1)!), full #pragma unroll, 128-bit uint4 2-stage prefetch!
//   - Kernel 1 (Down + Wave-1 W_inj): 256 + (W_inj?4:0) CTAs x 128 thr -> per-K-chunk partials, last CTA per tile
//                                     sums them in fixed order into the 8 KiB L2 4-slot ring buffer (deterministic)
//   - Kernel 2 (Up + 4-Stream Mix):   256 CTAs x 128 thr (100% SM saturation, 2 streams x 8 ch per TC tile!),
//                                     bank-conflict-free SMEM s_lo (+8 half / +4 u32 pad!), non-spinning last-CTA gen bump!
template <int FMT, bool UsePDL>
__global__ void __launch_bounds__(128, 6)
k_dt_hc_pre_down_inj_tc_m8_pdl(
    const void* __restrict__ Wd_v, const void* __restrict__ Wds_v,
    const uint16_t* __restrict__ W_inj,
    const float* Hn, const __half* Hn_h,
    const int32_t* Hn_qx, const float* Hn_xsc,
    float* __restrict__ inj_out,
    const uint32_t* slot_gen, float* __restrict__ lo_part_slots_m8, int T,
    uint32_t* __restrict__ tile_cnt) {
  __shared__ float s_red[4][128];
  __shared__ uint32_t s_gen;
  __shared__ uint32_t s_prev;

  const int bid     = static_cast<int>(blockIdx.x);
  const int tid     = threadIdx.x;
  const int warp    = tid >> 5;
  const int lane    = tid & 31;
  const int gi      = lane >> 2;
  const int tig     = lane & 3;
  const int c0      = 2 * tig;
  const int c1      = c0 + 1;
  const int has_inj = (W_inj != nullptr) ? (4 * T) : 0;

  // ---- PRE-PDL WEIGHT PREFETCH (100% hidden behind preceding HC_combine_norm!) ----
  uint4 pf_w0 = make_uint4(0, 0, 0, 0), pf_w1 = make_uint4(0, 0, 0, 0);
  uint4 pf_w2 = make_uint4(0, 0, 0, 0), pf_w3 = make_uint4(0, 0, 0, 0);
  uint2 pf_qs0 = make_uint2(0u, 0u), pf_qs1 = make_uint2(0u, 0u);

  if (bid < has_inj) {
    // Wave-1 parallel W_inj CTAs (bid 0..4*T-1 -> 1 CTA per (stream s, token t), 8x less work, 0 acc[8] regs!):
    const int s = bid & 3;
    const uint4* wp = reinterpret_cast<const uint4*>(W_inj + static_cast<size_t>(s) * 8192);
    pf_w0 = dt_ldl2norm_u4(wp + 0 * 128 + tid);
    pf_w1 = dt_ldl2norm_u4(wp + 1 * 128 + tid);
    pf_w2 = dt_ldl2norm_u4(wp + 2 * 128 + tid);
    pf_w3 = dt_ldl2norm_u4(wp + 3 * 128 + tid);
  } else {
    const int down_id = bid - has_inj;
    const int tile    = down_id & 15;
    const int chunk   = down_id >> 4;  // 0..15 (16 K-chunks of 512 = 16 blocks of 32)
    const int r_base  = tile * 16;
    const int bk_base = chunk * 16 + warp * 4;
    const int r0      = r_base + gi;
    const int r1      = r0 + 8;
    if constexpr (FMT == 0) {
      const uint4*    W_u4  = reinterpret_cast<const uint4*>(Wd_v);
      const uint16_t* Ws_u2 = reinterpret_cast<const uint16_t*>(Wds_v);
      pf_w0    = dt_ldl2pf_u4(W_u4 + static_cast<size_t>(r0) * 256 + bk_base + tig);
      pf_w1    = dt_ldl2pf_u4(W_u4 + static_cast<size_t>(r1) * 256 + bk_base + tig);
      pf_qs0.x = static_cast<uint32_t>(__ldg(Ws_u2 + static_cast<size_t>(r0) * 256 + bk_base + tig));
      pf_qs1.x = static_cast<uint32_t>(__ldg(Ws_u2 + static_cast<size_t>(r1) * 256 + bk_base + tig));
    } else {
#if Q4_HAS_SM80
      const uint4*  W_u4 = reinterpret_cast<const uint4*>(Wd_v);
      const __half* Ws   = reinterpret_cast<const __half*>(Wds_v);
      // Preload 100% of W_down (both 64B pairs!) + all 4 __half scales BEFORE PDL wait -> 0 DRAM weight loads in loop!
      pf_w0  = dt_ldl2pf_u4(W_u4 + static_cast<size_t>(r0) * 512 + bk_base * 2 + tig);
      pf_w1  = dt_ldl2pf_u4(W_u4 + static_cast<size_t>(r1) * 512 + bk_base * 2 + tig);
      pf_w2  = dt_ldl2pf_u4(W_u4 + static_cast<size_t>(r0) * 512 + (bk_base + 2) * 2 + tig);
      pf_w3  = dt_ldl2pf_u4(W_u4 + static_cast<size_t>(r1) * 512 + (bk_base + 2) * 2 + tig);
      pf_qs0 = __ldg(reinterpret_cast<const uint2*>(Ws + static_cast<size_t>(r0) * 256 + bk_base));
      pf_qs1 = __ldg(reinterpret_cast<const uint2*>(Ws + static_cast<size_t>(r1) * 256 + bk_base));
#endif
    }
  }

  if constexpr (UsePDL) dt_pdl_wait();

  if (tid == 0) s_gen = dt_ld_acq_u32(slot_gen);
  __syncthreads();
  const uint32_t gen = s_gen;
  if (bid == 0) {
    float4* clr4 = reinterpret_cast<float4*>(lo_part_slots_m8 + static_cast<int>((gen + 2u) & 3u) * 2048);
    #pragma unroll
    for (int i = 0; i < 4; ++i) clr4[i * 128 + tid] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  }

  if (bid < has_inj) {
    const int s = bid & 3;
    const int t = bid >> 2;
    const uint4* wp = reinterpret_cast<const uint4*>(W_inj + static_cast<size_t>(s) * 8192);
    const float4* xp = reinterpret_cast<const float4*>(Hn + static_cast<size_t>(t) * 8192);
    float acc = 0.0f;
    #pragma unroll 4
    for (int ch = 0; ch < 8; ++ch) {
      const int idx = ch * 128 + tid;
      const uint4 wv = (ch == 0) ? pf_w0 : ((ch == 1) ? pf_w1 : ((ch == 2) ? pf_w2 : ((ch == 3) ? pf_w3 : dt_ldl2norm_u4(wp + idx))));
      acc += dt_bf16_dot8(wv, dt_ldca_f4(xp + 2 * idx), dt_ldca_f4(xp + 2 * idx + 1));
    }
    const float ws = dt_warp_sum(acc);
    if (lane == 0) s_red[warp][0] = ws;
    __syncthreads();
    if constexpr (UsePDL) dt_pdl_trigger();
    if (tid == 0 && inj_out) {
      const float sum = (s_red[0][0] + s_red[1][0]) + (s_red[2][0] + s_red[3][0]);
      inj_out[static_cast<size_t>(t) * 4 + s] = 2.0f / (1.0f + expf(-(sum * 0.25f)));
    }
    return;
  }

  const int down_id = bid - has_inj;
  const int tile    = down_id & 15;
  const int chunk   = down_id >> 4;
  const int r_base  = tile * 16;
  const int bk_base = chunk * 16 + warp * 4;

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  if constexpr (FMT == 0) {
    const uint32_t* xh_u32 = reinterpret_cast<const uint32_t*>(Hn_h);
    const uint32_t* xrow = (gi < T) ? (xh_u32 + static_cast<size_t>(gi) * 4096) : nullptr;
    const int sh = tig * 8;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
      const int src = (gi << 2) | s;
      const uint32_t w0x = __shfl_sync(0xffffffffu, pf_w0.x, src);
      const uint32_t w0y = __shfl_sync(0xffffffffu, pf_w0.y, src);
      const uint32_t w0z = __shfl_sync(0xffffffffu, pf_w0.z, src);
      const uint32_t w0w = __shfl_sync(0xffffffffu, pf_w0.w, src);
      const uint32_t w1x = __shfl_sync(0xffffffffu, pf_w1.x, src);
      const uint32_t w1y = __shfl_sync(0xffffffffu, pf_w1.y, src);
      const uint32_t w1z = __shfl_sync(0xffffffffu, pf_w1.z, src);
      const uint32_t w1w = __shfl_sync(0xffffffffu, pf_w1.w, src);
      const float2 sc0 = dt_e4m3x2_f32x2(static_cast<uint16_t>(__shfl_sync(0xffffffffu, pf_qs0.x, src)));
      const float2 sc1 = dt_e4m3x2_f32x2(static_cast<uint16_t>(__shfl_sync(0xffffffffu, pf_qs1.x, src)));
      const int xoff = (bk_base + s) * 16;
      {
        const uint32_t a0 = dt_e2m1x2_u32(w0x >> sh), a1 = dt_e2m1x2_u32(w1x >> sh);
        const uint32_t a2 = dt_e2m1x2_u32(w0y >> sh), a3 = dt_e2m1x2_u32(w1y >> sh);
        const uint32_t b0 = xrow ? dt_ldca_u32(xrow + xoff + tig) : 0u;
        const uint32_t b1 = xrow ? dt_ldca_u32(xrow + xoff + 4 + tig) : 0u;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        dt_mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        acc0 = fmaf(d0, sc0.x, acc0); acc1 = fmaf(d1, sc0.x, acc1);
        acc2 = fmaf(d2, sc1.x, acc2); acc3 = fmaf(d3, sc1.x, acc3);
      }
      {
        const uint32_t a0 = dt_e2m1x2_u32(w0z >> sh), a1 = dt_e2m1x2_u32(w1z >> sh);
        const uint32_t a2 = dt_e2m1x2_u32(w0w >> sh), a3 = dt_e2m1x2_u32(w1w >> sh);
        const uint32_t b0 = xrow ? dt_ldca_u32(xrow + xoff + 8 + tig) : 0u;
        const uint32_t b1 = xrow ? dt_ldca_u32(xrow + xoff + 12 + tig) : 0u;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        dt_mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        acc0 = fmaf(d0, sc0.y, acc0); acc1 = fmaf(d1, sc0.y, acc1);
        acc2 = fmaf(d2, sc1.y, acc2); acc3 = fmaf(d3, sc1.y, acc3);
      }
    }
  } else {
#if !Q4_HAS_SM80
    // V100/AMD delayed-reduction dp4a/sudot4: 2 half-warps/warp x 2 rows = 16 rows across 16 blocks, 0 MMA shuffles!
    const int sub   = lane >> 4;   // 0..1
    const int b_loc = lane & 15;   // 0..15
    const int b     = chunk * 16 + b_loc;
    const int ra    = r_base + warp * 4 + sub;
    const int rb    = ra + 2;
    const int4*   W_i4 = reinterpret_cast<const int4*>(Wd_v);
    const __half* Ws   = reinterpret_cast<const __half*>(Wds_v);
    const int4*   X_i4 = reinterpret_cast<const int4*>(Hn_qx);
    const int4 wa0 = dt_ldl2pf_i4(W_i4 + static_cast<size_t>(ra) * 512 + 2 * b + 0);
    const int4 wa1 = dt_ldl2pf_i4(W_i4 + static_cast<size_t>(ra) * 512 + 2 * b + 1);
    const float wsa = __half2float(__ldg(Ws + static_cast<size_t>(ra) * 256 + b));
    const int4 wb0 = dt_ldl2pf_i4(W_i4 + static_cast<size_t>(rb) * 512 + 2 * b + 0);
    const int4 wb1 = dt_ldl2pf_i4(W_i4 + static_cast<size_t>(rb) * 512 + 2 * b + 1);
    const float wsb = __half2float(__ldg(Ws + static_cast<size_t>(rb) * 256 + b));
    float* cur_part   = lo_part_slots_m8 + static_cast<int>(gen & 3u) * 2048;
    float* chunk_part = lo_part_slots_m8 + 4 * 2048;
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
      if (t < T) {
        const int4 x0 = dt_ldca_i4(X_i4 + static_cast<size_t>(t) * 512 + 2 * b + 0);
        const int4 x1 = dt_ldca_i4(X_i4 + static_cast<size_t>(t) * 512 + 2 * b + 1);
        const float xs = dt_ldca_f32(Hn_xsc + static_cast<size_t>(t) * 256 + b);
        const float sa = q4_halfwarp_sum(static_cast<float>(q4_dp4a_32(wa0, wa1, x0, x1)) * (wsa * xs));
        const float sb = q4_halfwarp_sum(static_cast<float>(q4_dp4a_32(wb0, wb1, x0, x1)) * (wsb * xs));
        if (b_loc == 0) {
          chunk_part[static_cast<size_t>(chunk) * 2048 + static_cast<size_t>(t) * 256 + ra] = sa;
          chunk_part[static_cast<size_t>(chunk) * 2048 + static_cast<size_t>(t) * 256 + rb] = sb;
        }
      }
    }
    __syncthreads();
    if (tid == 0) {
      const uint32_t prev = dt_atom_acqrel_add_u32(tile_cnt + tile, 1u);
      if (prev == 15u) {
        dt_st_rlx_u32(tile_cnt + tile, 0u);
      }
      s_prev = prev;
    }
    __syncthreads();
    if (s_prev == 15u && tid < T * 16) {
      const int tok  = tid >> 4;
      const int rloc = tid & 15;
      const size_t off = static_cast<size_t>(tok) * 256 + r_base + rloc;
      float sum = 0.0f;
      #pragma unroll
      for (int c = 0; c < 16; ++c) sum = __fadd_rn(sum, dt_ldcg_f32(chunk_part + static_cast<size_t>(c) * 2048 + off));
      cur_part[off] = sum;
    }
    return;
#else
    const float2 sc0_p0 = __half22float2(dt_u32_h2(pf_qs0.x));
    const float2 sc0_p1 = __half22float2(dt_u32_h2(pf_qs0.y));
    const float2 sc1_p0 = __half22float2(dt_u32_h2(pf_qs1.x));
    const float2 sc1_p1 = __half22float2(dt_u32_h2(pf_qs1.y));
    const float4 xs0_v = (c0 < T)
        ? dt_ldca_f4(reinterpret_cast<const float4*>(Hn_xsc + static_cast<size_t>(c0) * 256 + bk_base))
        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float4 xs1_v = (c1 < T)
        ? dt_ldca_f4(reinterpret_cast<const float4*>(Hn_xsc + static_cast<size_t>(c1) * 256 + bk_base))
        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const uint32_t* qx_u32 = reinterpret_cast<const uint32_t*>(Hn_qx);
    const uint32_t* xrow = (gi < T) ? (qx_u32 + static_cast<size_t>(gi) * 2048) : nullptr;
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
      const uint4 tw0 = dt_transpose4x4_u4((p == 0) ? pf_w0 : pf_w2, tig);
      const uint4 tw1 = dt_transpose4x4_u4((p == 0) ? pf_w1 : pf_w3, tig);
      const float2 ws0_pair = (p == 0) ? sc0_p0 : sc0_p1;
      const float2 ws1_pair = (p == 0) ? sc1_p0 : sc1_p1;
      const float2 xs0_pair = (p == 0) ? make_float2(xs0_v.x, xs0_v.y) : make_float2(xs0_v.z, xs0_v.w);
      const float2 xs1_pair = (p == 0) ? make_float2(xs1_v.x, xs1_v.y) : make_float2(xs1_v.z, xs1_v.w);
      const int bk = bk_base + p * 2;
      #pragma unroll
      for (int s = 0; s < 2; ++s) {
        unsigned A[4] = {
            (s == 0) ? tw0.x : tw0.z,
            (s == 0) ? tw1.x : tw1.z,
            (s == 0) ? tw0.y : tw0.w,
            (s == 0) ? tw1.y : tw1.w
        };
        const int off = (bk + s) * 8;
        const uint2 B = make_uint2(xrow ? dt_ldca_u32(xrow + off + tig) : 0u,
                                   xrow ? dt_ldca_u32(xrow + off + 4 + tig) : 0u);
        int d[4] = {0, 0, 0, 0};
        dt_lno_mma_s8(d, A, B);
        const float ws0 = (s == 0) ? ws0_pair.x : ws0_pair.y;
        const float ws1 = (s == 0) ? ws1_pair.x : ws1_pair.y;
        const float xs0 = (s == 0) ? xs0_pair.x : xs0_pair.y;
        const float xs1 = (s == 0) ? xs1_pair.x : xs1_pair.y;
        acc0 = fmaf(static_cast<float>(d[0]), ws0 * xs0, acc0);
        acc1 = fmaf(static_cast<float>(d[1]), ws0 * xs1, acc1);
        acc2 = fmaf(static_cast<float>(d[2]), ws1 * xs0, acc2);
        acc3 = fmaf(static_cast<float>(d[3]), ws1 * xs1, acc3);
      }
    }
#endif
  }

  s_red[warp][c0 * 16 + gi]     = acc0;
  s_red[warp][c1 * 16 + gi]     = acc1;
  s_red[warp][c0 * 16 + gi + 8] = acc2;
  s_red[warp][c1 * 16 + gi + 8] = acc3;
  __syncthreads();
  // Trigger Up+Mix early so it prefetches 2.1 MB Wu while Down reduces its K-chunk partials!
  if constexpr (UsePDL) dt_pdl_trigger();
  float* cur_part = lo_part_slots_m8 + static_cast<int>(gen & 3u) * 2048;
  // Deterministic split-K reduce (same scheme as k_dt_gemv_lnord_sk2_direct): every CTA stores its K-chunk partial,
  // the last CTA of the tile (acq_rel counter) sums the 16 partials in fixed chunk order and writes cur_part.
  float* chunk_part = lo_part_slots_m8 + 4 * 2048;  // [16 chunks][8 tok][256]
  if (tid < T * 16) {
    const int tok  = tid >> 4;
    const int rloc = tid & 15;
    chunk_part[static_cast<size_t>(chunk) * 2048 + static_cast<size_t>(tok) * 256 + r_base + rloc] =
        (s_red[0][tid] + s_red[1][tid]) + (s_red[2][tid] + s_red[3][tid]);
  }
  __syncthreads();
  if (tid == 0) {
    const uint32_t prev = dt_atom_acqrel_add_u32(tile_cnt + tile, 1u);
    if (prev == 15u) {
      dt_st_rlx_u32(tile_cnt + tile, 0u);
    }
    s_prev = prev;
  }
  __syncthreads();
  if (s_prev == 15u && tid < T * 16) {
    const int tok  = tid >> 4;
    const int rloc = tid & 15;
    const size_t off = static_cast<size_t>(tok) * 256 + r_base + rloc;
    float sum = 0.0f;
    #pragma unroll
    for (int c = 0; c < 16; ++c) sum = __fadd_rn(sum, dt_ldcg_f32(chunk_part + static_cast<size_t>(c) * 2048 + off));
    cur_part[off] = sum;
  }
}

template <int FMT, bool UsePDL>
__global__ void __launch_bounds__(128, 6)
k_dt_hc_pre_up_mix_tc_m8_pdl(
    const float* __restrict__ Wd_out,
    const void* __restrict__ Wu_v, const void* __restrict__ Wus_v, const float* __restrict__ Wu_out,
    const float* Hn, float* __restrict__ x_out, __half* __restrict__ x_h_out,
    uint32_t* __restrict__ arrived_cnt, uint32_t* __restrict__ slot_gen,
    const float* lo_part_slots_m8, int T) {
  union LoBufPadM8 {
    __half h[8][264];  // 264 halfs = 132 u32 -> 132 % 32 == 4 -> ZERO SMEM bank conflicts!
    struct {
      int32_t qx[8][68];  // 68 u32 -> 68 % 32 == 4 -> ZERO SMEM bank conflicts!
      float   xsc[8][8];
    } q8;
  };
  __shared__ float s_red[4][128];
  __shared__ __align__(16) LoBufPadM8 s_lo;
  __shared__ uint32_t s_gen;

  const int bid     = static_cast<int>(blockIdx.x);  // 0..255 (8 ch/CTA -> 2048 ch EXACT!)
  const int tid     = threadIdx.x;                   // 0..127 (4 warps)
  const int warp    = tid >> 5;                      // 0..3
  const int lane    = tid & 31;
  const int gi      = lane >> 2;                     // 0..7
  const int tig     = lane & 3;                      // 0..3
  const int c0      = 2 * tig;
  const int c1      = c0 + 1;
  const int c_base  = bid * 8;
  const int warp_sp = warp >> 1;                     // 0 = streams {0,1}, 1 = streams {2,3}
  const int kh      = warp & 1;                      // 0 = K[0..127], 1 = K[128..255]
  const int bk_up   = kh * 4;
  const int ur0     = (warp_sp * 2 + 0) * 2048 + c_base + gi;
  const int ur1     = (warp_sp * 2 + 1) * 2048 + c_base + gi;

  const float wd_scale = (Wd_out ? __ldg(Wd_out) : 1.0f) * 0.25f;
  const float wu_out   = Wu_out ? __ldg(Wu_out) : 1.0f;

  // Pre-PDL weight prefetch of Wu (100% of Wu + 100% scales for BOTH NVFP4 and Q8!)
  uint4 u_w0 = make_uint4(0, 0, 0, 0), u_w1 = make_uint4(0, 0, 0, 0);
  uint4 u_w2 = make_uint4(0, 0, 0, 0), u_w3 = make_uint4(0, 0, 0, 0);
  uint2 u_qs0 = make_uint2(0u, 0u), u_qs1 = make_uint2(0u, 0u);
  if constexpr (FMT == 0) {
    const uint4*    Wu_u4  = reinterpret_cast<const uint4*>(Wu_v);
    const uint16_t* Wus_u2 = reinterpret_cast<const uint16_t*>(Wus_v);
    u_w0    = dt_ldl2pf_u4(Wu_u4 + static_cast<size_t>(ur0) * 8 + bk_up + tig);
    u_w1    = dt_ldl2pf_u4(Wu_u4 + static_cast<size_t>(ur1) * 8 + bk_up + tig);
    u_qs0.x = static_cast<uint32_t>(__ldg(Wus_u2 + static_cast<size_t>(ur0) * 8 + bk_up + tig));
    u_qs1.x = static_cast<uint32_t>(__ldg(Wus_u2 + static_cast<size_t>(ur1) * 8 + bk_up + tig));
  } else {
#if Q4_HAS_SM80
    const uint4*  Wu_u4 = reinterpret_cast<const uint4*>(Wu_v);
    const __half* Wus   = reinterpret_cast<const __half*>(Wus_v);
    u_w0  = dt_ldl2pf_u4(Wu_u4 + static_cast<size_t>(ur0) * 16 + bk_up * 2 + tig);
    u_w1  = dt_ldl2pf_u4(Wu_u4 + static_cast<size_t>(ur1) * 16 + bk_up * 2 + tig);
    u_w2  = dt_ldl2pf_u4(Wu_u4 + static_cast<size_t>(ur0) * 16 + (bk_up + 2) * 2 + tig);
    u_w3  = dt_ldl2pf_u4(Wu_u4 + static_cast<size_t>(ur1) * 16 + (bk_up + 2) * 2 + tig);
    u_qs0 = __ldg(reinterpret_cast<const uint2*>(Wus + static_cast<size_t>(ur0) * 8 + bk_up));
    u_qs1 = __ldg(reinterpret_cast<const uint2*>(Wus + static_cast<size_t>(ur1) * 8 + bk_up));
#endif
  }

  if constexpr (UsePDL) dt_pdl_wait();

  if (tid == 0) s_gen = dt_ld_acq_u32(slot_gen);
  __syncthreads();
  const uint32_t gen = s_gen;
  const float* cur_part = lo_part_slots_m8 + static_cast<int>(gen & 3u) * 2048;

  // Step 2a: Vectorized float4 load of 8 KiB cur_part -> SiLU -> Bank-Conflict-Free SMEM s_lo
  if constexpr (FMT == 0) {
    const int tot_el4 = T * 64;
    for (int i4 = tid; i4 < tot_el4; i4 += 128) {
      const int tok = i4 >> 6;
      const int c4  = i4 & 63;
      const float4 v4 = dt_ldcg_f4(reinterpret_cast<const float4*>(cur_part) + i4);
      const float x0 = v4.x * wd_scale, x1 = v4.y * wd_scale;
      const float x2 = v4.z * wd_scale, x3 = v4.w * wd_scale;
      const __half2 h0 = __float22half2_rn(make_float2(x0 / (1.0f + expf(-x0)), x1 / (1.0f + expf(-x1))));
      const __half2 h1 = __float22half2_rn(make_float2(x2 / (1.0f + expf(-x2)), x3 / (1.0f + expf(-x3))));
      uint2 pk;
      memcpy(&pk.x, &h0, 4);
      memcpy(&pk.y, &h1, 4);
      reinterpret_cast<uint2*>(s_lo.h[tok])[c4] = pk;
    }
  } else {
    const int sub_id = tid >> 3;  // 0..15 (16 sub-warps of 8 lanes -> 4x faster than 4-warp!)
    const int slane  = tid & 7;   // 0..7
    for (int tb = sub_id; tb < T * 8; tb += 16) {
      const int t = tb >> 3;
      const int b = tb & 7;
      const float4 v4 = dt_ldcg_f4(reinterpret_cast<const float4*>(cur_part + static_cast<size_t>(t) * 256 + b * 32) + slane);
      const float x0 = v4.x * wd_scale, x1 = v4.y * wd_scale, x2 = v4.z * wd_scale, x3 = v4.w * wd_scale;
      const float l0 = x0 / (1.0f + expf(-x0));
      const float l1 = x1 / (1.0f + expf(-x1));
      const float l2 = x2 / (1.0f + expf(-x2));
      const float l3 = x3 / (1.0f + expf(-x3));
      float am = fmaxf(fmaxf(fabsf(l0), fabsf(l1)), fmaxf(fabsf(l2), fabsf(l3)));
      am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
      am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
      am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
      const float sc  = am * (1.0f / 127.0f);
      const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
      const uint32_t q0 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(l0 * inv)))) & 0xFFu;
      const uint32_t q1 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(l1 * inv)))) & 0xFFu;
      const uint32_t q2 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(l2 * inv)))) & 0xFFu;
      const uint32_t q3 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(l3 * inv)))) & 0xFFu;
      s_lo.q8.qx[t][b * 8 + slane] = static_cast<int32_t>(q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
      if (slane == 0) s_lo.q8.xsc[t][b] = sc;
    }
  }
  __syncthreads();

  // Step 2b: 2-Stream x 8-Ch TC HC_up reading bank-conflict-free SMEM s_lo
  float uacc0 = 0.0f, uacc1 = 0.0f, uacc2 = 0.0f, uacc3 = 0.0f;
  if constexpr (FMT == 0) {
    const uint32_t* xrow = (gi < T) ? reinterpret_cast<const uint32_t*>(s_lo.h[gi]) : nullptr;
    const int sh = tig * 8;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int src = (gi << 2) | u;
      const uint32_t w0x = __shfl_sync(0xffffffffu, u_w0.x, src);
      const uint32_t w0y = __shfl_sync(0xffffffffu, u_w0.y, src);
      const uint32_t w0z = __shfl_sync(0xffffffffu, u_w0.z, src);
      const uint32_t w0w = __shfl_sync(0xffffffffu, u_w0.w, src);
      const uint32_t w1x = __shfl_sync(0xffffffffu, u_w1.x, src);
      const uint32_t w1y = __shfl_sync(0xffffffffu, u_w1.y, src);
      const uint32_t w1z = __shfl_sync(0xffffffffu, u_w1.z, src);
      const uint32_t w1w = __shfl_sync(0xffffffffu, u_w1.w, src);
      const float2 sc0 = dt_e4m3x2_f32x2(static_cast<uint16_t>(__shfl_sync(0xffffffffu, u_qs0.x, src)));
      const float2 sc1 = dt_e4m3x2_f32x2(static_cast<uint16_t>(__shfl_sync(0xffffffffu, u_qs1.x, src)));
      const int xoff = (bk_up + u) * 16;
      {
        const uint32_t a0 = dt_e2m1x2_u32(w0x >> sh), a1 = dt_e2m1x2_u32(w1x >> sh);
        const uint32_t a2 = dt_e2m1x2_u32(w0y >> sh), a3 = dt_e2m1x2_u32(w1y >> sh);
        const uint32_t b0 = xrow ? xrow[xoff + tig] : 0u;
        const uint32_t b1 = xrow ? xrow[xoff + 4 + tig] : 0u;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        dt_mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        uacc0 = fmaf(d0, sc0.x, uacc0); uacc1 = fmaf(d1, sc0.x, uacc1);
        uacc2 = fmaf(d2, sc1.x, uacc2); uacc3 = fmaf(d3, sc1.x, uacc3);
      }
      {
        const uint32_t a0 = dt_e2m1x2_u32(w0z >> sh), a1 = dt_e2m1x2_u32(w1z >> sh);
        const uint32_t a2 = dt_e2m1x2_u32(w0w >> sh), a3 = dt_e2m1x2_u32(w1w >> sh);
        const uint32_t b0 = xrow ? xrow[xoff + 8 + tig] : 0u;
        const uint32_t b1 = xrow ? xrow[xoff + 12 + tig] : 0u;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        dt_mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        uacc0 = fmaf(d0, sc0.y, uacc0); uacc1 = fmaf(d1, sc0.y, uacc1);
        uacc2 = fmaf(d2, sc1.y, uacc2); uacc3 = fmaf(d3, sc1.y, uacc3);
      }
    }
  } else {
#if !Q4_HAS_SM80
    // V100/AMD 8-lane sub-warp delayed-reduction dp4a/sudot4 (K=256 = 8 blocks -> 3 shuffles total!)
    const int st   = warp;       // 0..3 (4 HC streams)
    const int sub  = lane >> 3;  // 0..3
    const int b    = lane & 7;   // 0..7
    const int ra   = st * 2048 + c_base + sub;
    const int rb   = ra + 4;
    const int4*   Wu_i4 = reinterpret_cast<const int4*>(Wu_v);
    const __half* Wus   = reinterpret_cast<const __half*>(Wus_v);
    const int4 wa0 = dt_ldl2pf_i4(Wu_i4 + static_cast<size_t>(ra) * 16 + 2 * b + 0);
    const int4 wa1 = dt_ldl2pf_i4(Wu_i4 + static_cast<size_t>(ra) * 16 + 2 * b + 1);
    const float wsa = __half2float(__ldg(Wus + static_cast<size_t>(ra) * 8 + b));
    const int4 wb0 = dt_ldl2pf_i4(Wu_i4 + static_cast<size_t>(rb) * 16 + 2 * b + 0);
    const int4 wb1 = dt_ldl2pf_i4(Wu_i4 + static_cast<size_t>(rb) * 16 + 2 * b + 1);
    const float wsb = __half2float(__ldg(Wus + static_cast<size_t>(rb) * 8 + b));
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
      if (t < T) {
        const int4* x4 = reinterpret_cast<const int4*>(s_lo.q8.qx[t]);
        const int4 x0 = x4[2 * b + 0];
        const int4 x1 = x4[2 * b + 1];
        const float xs = s_lo.q8.xsc[t][b];
        const float sa = dt_q8_sum_mask(static_cast<float>(q4_dp4a_32(wa0, wa1, x0, x1)) * (wsa * xs), 0xffffffffu);
        const float sb = dt_q8_sum_mask(static_cast<float>(q4_dp4a_32(wb0, wb1, x0, x1)) * (wsb * xs), 0xffffffffu);
        if (b == 0) {
          s_red[st][t * 16 + sub]     = sa;
          s_red[st][t * 16 + sub + 4] = sb;
        }
      }
    }
#else
    const float2 sc0_p0 = __half22float2(dt_u32_h2(u_qs0.x));
    const float2 sc0_p1 = __half22float2(dt_u32_h2(u_qs0.y));
    const float2 sc1_p0 = __half22float2(dt_u32_h2(u_qs1.x));
    const float2 sc1_p1 = __half22float2(dt_u32_h2(u_qs1.y));
    const float4 xs0_v = (c0 < T)
        ? reinterpret_cast<const float4*>(&s_lo.q8.xsc[c0][bk_up])[0]
        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float4 xs1_v = (c1 < T)
        ? reinterpret_cast<const float4*>(&s_lo.q8.xsc[c1][bk_up])[0]
        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const uint32_t* xrow = (gi < T) ? reinterpret_cast<const uint32_t*>(s_lo.q8.qx[gi]) : nullptr;
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
      const uint4 tw0 = dt_transpose4x4_u4((p == 0) ? u_w0 : u_w2, tig);
      const uint4 tw1 = dt_transpose4x4_u4((p == 0) ? u_w1 : u_w3, tig);
      const float2 ws0_pair = (p == 0) ? sc0_p0 : sc0_p1;
      const float2 ws1_pair = (p == 0) ? sc1_p0 : sc1_p1;
      const float2 xs0_pair = (p == 0) ? make_float2(xs0_v.x, xs0_v.y) : make_float2(xs0_v.z, xs0_v.w);
      const float2 xs1_pair = (p == 0) ? make_float2(xs1_v.x, xs1_v.y) : make_float2(xs1_v.z, xs1_v.w);
      const int bk = bk_up + p * 2;
      #pragma unroll
      for (int u = 0; u < 2; ++u) {
        unsigned A[4] = {
            (u == 0) ? tw0.x : tw0.z,
            (u == 0) ? tw1.x : tw1.z,
            (u == 0) ? tw0.y : tw0.w,
            (u == 0) ? tw1.y : tw1.w
        };
        const int off = (bk + u) * 8;
        const uint2 B = make_uint2(xrow ? xrow[off + tig] : 0u,
                                   xrow ? xrow[off + 4 + tig] : 0u);
        int d[4] = {0, 0, 0, 0};
        dt_lno_mma_s8(d, A, B);
        const float ws0 = (u == 0) ? ws0_pair.x : ws0_pair.y;
        const float ws1 = (u == 0) ? ws1_pair.x : ws1_pair.y;
        const float xs0 = (u == 0) ? xs0_pair.x : xs0_pair.y;
        const float xs1 = (u == 0) ? xs1_pair.x : xs1_pair.y;
        uacc0 = fmaf(static_cast<float>(d[0]), ws0 * xs0, uacc0);
        uacc1 = fmaf(static_cast<float>(d[1]), ws0 * xs1, uacc1);
        uacc2 = fmaf(static_cast<float>(d[2]), ws1 * xs0, uacc2);
        uacc3 = fmaf(static_cast<float>(d[3]), ws1 * xs1, uacc3);
      }
    }
#endif
  }

#if Q4_HAS_SM80
  s_red[warp][c0 * 16 + gi]     = uacc0;
  s_red[warp][c1 * 16 + gi]     = uacc1;
  s_red[warp][c0 * 16 + gi + 8] = uacc2;
  s_red[warp][c1 * 16 + gi + 8] = uacc3;
#else
  if constexpr (FMT == 0) {
    s_red[warp][c0 * 16 + gi]     = uacc0;
    s_red[warp][c1 * 16 + gi]     = uacc1;
    s_red[warp][c0 * 16 + gi + 8] = uacc2;
    s_red[warp][c1 * 16 + gi + 8] = uacc3;
  }
#endif
  __syncthreads();
  // Trigger next kernel (gdn.qkvz / moe.router) early so static weight prefetch overlaps Step 2c + gen bump!
  if constexpr (UsePDL) dt_pdl_trigger();

  // Step 2c: 4-stream Sigmoid Mix + output store (1 thread per (tok, rloc) for rloc=0..7!)
  if (tid < T * 8) {
    const int tok  = tid >> 3;
    const int rloc = tid & 7;
    const int c    = c_base + rloc;
#if !Q4_HAS_SM80
    float d0, d1, d2, d3;
    if constexpr (FMT == 1) {
      d0 = s_red[0][tok * 16 + rloc] * wu_out;
      d1 = s_red[1][tok * 16 + rloc] * wu_out;
      d2 = s_red[2][tok * 16 + rloc] * wu_out;
      d3 = s_red[3][tok * 16 + rloc] * wu_out;
    } else {
      d0 = (s_red[0][tok * 16 + rloc]     + s_red[1][tok * 16 + rloc])     * wu_out;
      d1 = (s_red[0][tok * 16 + 8 + rloc] + s_red[1][tok * 16 + 8 + rloc]) * wu_out;
      d2 = (s_red[2][tok * 16 + rloc]     + s_red[3][tok * 16 + rloc])     * wu_out;
      d3 = (s_red[2][tok * 16 + 8 + rloc] + s_red[3][tok * 16 + 8 + rloc]) * wu_out;
    }
#else
    const float d0 = (s_red[0][tok * 16 + rloc]     + s_red[1][tok * 16 + rloc])     * wu_out;
    const float d1 = (s_red[0][tok * 16 + 8 + rloc] + s_red[1][tok * 16 + 8 + rloc]) * wu_out;
    const float d2 = (s_red[2][tok * 16 + rloc]     + s_red[3][tok * 16 + rloc])     * wu_out;
    const float d3 = (s_red[2][tok * 16 + 8 + rloc] + s_red[3][tok * 16 + 8 + rloc]) * wu_out;
#endif
    const size_t hbase = static_cast<size_t>(tok) * 8192 + c;
    float sum = (1.0f / (1.0f + expf(-d0))) * dt_ldca_f32(Hn + hbase + 0 * 2048);
    sum = fmaf(1.0f / (1.0f + expf(-d1)), dt_ldca_f32(Hn + hbase + 1 * 2048), sum);
    sum = fmaf(1.0f / (1.0f + expf(-d2)), dt_ldca_f32(Hn + hbase + 2 * 2048), sum);
    sum = fmaf(1.0f / (1.0f + expf(-d3)), dt_ldca_f32(Hn + hbase + 3 * 2048), sum);
    const float xv = 0.25f * sum;
    x_out[static_cast<size_t>(tok) * 2048 + c] = xv;
    if (x_h_out) x_h_out[static_cast<size_t>(tok) * 2048 + c] = __float2half_rn(xv);
  }

  // Zero-spin last-CTA generation bump (100% safe on any SM count & infinite CUDA Graph replays!)
  __syncthreads();
  if (tid == 0) {
#if Q4_IS_HIP
    if (dt_atom_acqrel_add_u32(arrived_cnt, 1u) + 1u == static_cast<uint32_t>(gridDim.x)) {
      dt_st_rlx_u32(arrived_cnt, 0u);
      dt_st_rel_u32(slot_gen, gen + 1u);
    }
#else
    if (atomicAdd(arrived_cnt, 1u) + 1u == static_cast<uint32_t>(gridDim.x)) {
#if defined(YSKN_HIP_RDNA4)
      atomicExch(arrived_cnt, 0u);
      __hip_atomic_store(reinterpret_cast<unsigned*>(slot_gen), (unsigned)(gen + 1u), __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
#else
      *arrived_cnt = 0u;
      dt_st_rel_u32(slot_gen, gen + 1u);
#endif
    }
#endif
  }
}

#if defined(YSKN_HIP_RDNA4)
using dt_v4u_hip = unsigned int __attribute__((ext_vector_type(4)));
__device__ __forceinline__ uint4 dt_nt_u4_hip(const uint4* p) {
  const dt_v4u_hip v = __builtin_nontemporal_load(reinterpret_cast<const dt_v4u_hip*>(p));
  return make_uint4(v[0], v[1], v[2], v[3]);
}

// Zero-atomic deterministic 512B-burst dp4a_ss M=2..16 HC_down+inj+SiLU for RDNA4
template <int MAX_T>
__global__ void __launch_bounds__(128, 6) k_dt_hc_pre_down_inj_q8_m8_hip(
    const int8_t* __restrict__ Wq, const __half* __restrict__ Ws,
    const uint16_t* __restrict__ W_inj, const float* __restrict__ Hn,
    const int32_t* __restrict__ Hn_qx, const float* __restrict__ Hn_xsc,
    float* __restrict__ hc_lo, float* __restrict__ inj_out, int T) {
  __shared__ float s_red[4][MAX_T];
  const int bid  = static_cast<int>(blockIdx.x);
  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  if (bid >= 256) {
    const int inj_id = bid - 256;
    const int s = inj_id & 3;
    const int t = inj_id >> 2;
    if (t >= T) return;
    const uint4* wp = reinterpret_cast<const uint4*>(W_inj + static_cast<size_t>(s) * 8192);
    const float4* xp = reinterpret_cast<const float4*>(Hn + static_cast<size_t>(t) * 8192);
    float acc = 0.0f;
    #pragma unroll
    for (int ch = 0; ch < 8; ++ch) {
      const int idx = ch * 128 + tid;
      const uint4 wv = dt_nt_u4_hip(wp + idx);
      acc += dt_bf16_dot8(wv, xp[2 * idx], xp[2 * idx + 1]);
    }
    acc = dt_warp_sum(acc);
    if (lane == 0) s_red[warp][0] = acc;
    __syncthreads();
    if (tid == 0 && inj_out) {
      const float tot = (s_red[0][0] + s_red[1][0]) + (s_red[2][0] + s_red[3][0]);
      inj_out[static_cast<size_t>(t) * 4 + s] = 2.0f / (1.0f + expf(-(tot * 0.25f)));
    }
    return;
  }

  const int row    = bid;
  const int b_lane = lane >> 1;  // 0..15
  const int h      = lane & 1;   // 0..1
  const uint4*  W_u4 = reinterpret_cast<const uint4*>(Wq + static_cast<size_t>(row) * 8192);
  const __half* W_sc = Ws + static_cast<size_t>(row) * 256;

  const int b0 = (warp * 4 + 0) * 16 + b_lane;
  const int b1 = b0 + 16;
  const int b2 = b0 + 32;
  const int b3 = b0 + 48;

  const uint4 w0 = dt_nt_u4_hip(W_u4 + b0 * 2 + h);
  const uint4 w1 = dt_nt_u4_hip(W_u4 + b1 * 2 + h);
  const uint4 w2 = dt_nt_u4_hip(W_u4 + b2 * 2 + h);
  const uint4 w3 = dt_nt_u4_hip(W_u4 + b3 * 2 + h);
  const float s0 = __half2float(__ldg(W_sc + b0));
  const float s1 = __half2float(__ldg(W_sc + b1));
  const float s2 = __half2float(__ldg(W_sc + b2));
  const float s3 = __half2float(__ldg(W_sc + b3));

  for (int t = 0; t < T; ++t) {
    const uint4* X_u4 = reinterpret_cast<const uint4*>(Hn_qx + static_cast<size_t>(t) * 2048);
    const float* X_sc = Hn_xsc + static_cast<size_t>(t) * 256;
    auto dp4 = [](uint4 wv, uint4 xv) -> int {
      int d = 0;
      d = yskn_hip::dp4a_ss(wv.x, xv.x, d);
      d = yskn_hip::dp4a_ss(wv.y, xv.y, d);
      d = yskn_hip::dp4a_ss(wv.z, xv.z, d);
      d = yskn_hip::dp4a_ss(wv.w, xv.w, d);
      return d;
    };
    float acc = static_cast<float>(dp4(w0, X_u4[b0 * 2 + h])) * (s0 * X_sc[b0]);
    acc = fmaf(static_cast<float>(dp4(w1, X_u4[b1 * 2 + h])), s1 * X_sc[b1], acc);
    acc = fmaf(static_cast<float>(dp4(w2, X_u4[b2 * 2 + h])), s2 * X_sc[b2], acc);
    acc = fmaf(static_cast<float>(dp4(w3, X_u4[b3 * 2 + h])), s3 * X_sc[b3], acc);
    acc = dt_warp_sum(acc);
    if (lane == 0) s_red[warp][t] = acc;
  }
  __syncthreads();
  if (tid < T) {
    const float v = ((s_red[0][tid] + s_red[1][tid]) + (s_red[2][tid] + s_red[3][tid])) * 0.25f;
    hc_lo[static_cast<size_t>(tid) * 256 + row] = v / (1.0f + expf(-v));
  }
}

// 256-CTA x 128-thr (8 ch/CTA, 42 vgpr, 0 spill) 512B-burst dp4a_ss M=2..16 HC_up+mix
template <int MAX_T>
__global__ void __launch_bounds__(128, 8) k_dt_hc_pre_up_mix_q8_m8_hip(
    const int8_t* __restrict__ Wq, const __half* __restrict__ Ws,
    const float* __restrict__ hc_lo, const float* __restrict__ Hn,
    float* __restrict__ x_out, __half* __restrict__ x_h_out, int T) {
  __shared__ __align__(16) int32_t s_qx[MAX_T][64];
  __shared__ float s_xsc[MAX_T][8];
  __shared__ float s_d[4][MAX_T][8];

  const int bid    = static_cast<int>(blockIdx.x);
  const int tid    = threadIdx.x;
  const int warp   = tid >> 5;
  const int lane   = tid & 31;
  const int half_w = lane >> 4;
  const int sub    = lane & 15;
  const int blk    = sub >> 1;
  const int ch_loc = warp * 2 + half_w;
  const int c      = bid * 8 + ch_loc;

  const uint4*  Wu_u4 = reinterpret_cast<const uint4*>(Wq);
  const __half* Wu_sc = Ws;
  const size_t row0 = static_cast<size_t>(0 * 2048 + c);
  const size_t row1 = static_cast<size_t>(1 * 2048 + c);
  const size_t row2 = static_cast<size_t>(2 * 2048 + c);
  const size_t row3 = static_cast<size_t>(3 * 2048 + c);

  const uint4 w0  = dt_nt_u4_hip(Wu_u4 + row0 * 16 + sub);
  const uint4 w1  = dt_nt_u4_hip(Wu_u4 + row1 * 16 + sub);
  const float ws0 = __half2float(__ldg(Wu_sc + row0 * 8 + blk));
  const float ws1 = __half2float(__ldg(Wu_sc + row1 * 8 + blk));

  const int slane = tid & 7;
  for (int sb = tid >> 3; sb < T * 8; sb += 16) {
    const int t = sb >> 3;
    const int b = sb & 7;
    const float4 v4 = reinterpret_cast<const float4*>(hc_lo + static_cast<size_t>(t) * 256 + b * 32)[slane];
    float am = fmaxf(fmaxf(fabsf(v4.x), fabsf(v4.y)), fmaxf(fabsf(v4.z), fabsf(v4.w)));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    const float sc  = am * (1.0f / 127.0f);
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    const uint32_t q0 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v4.x * inv)))) & 0xFFu;
    const uint32_t q1 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v4.y * inv)))) & 0xFFu;
    const uint32_t q2 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v4.z * inv)))) & 0xFFu;
    const uint32_t q3 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v4.w * inv)))) & 0xFFu;
    s_qx[t][b * 8 + slane] = static_cast<int32_t>(q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
    if (slane == 0) s_xsc[t][b] = sc;
  }

  const uint4 w2  = dt_nt_u4_hip(Wu_u4 + row2 * 16 + sub);
  const uint4 w3  = dt_nt_u4_hip(Wu_u4 + row3 * 16 + sub);
  const float ws2 = __half2float(__ldg(Wu_sc + row2 * 8 + blk));
  const float ws3 = __half2float(__ldg(Wu_sc + row3 * 8 + blk));
  __syncthreads();

  for (int t = 0; t < T; ++t) {
    const uint4 xv = reinterpret_cast<const uint4*>(s_qx[t])[sub];
    const float xs = s_xsc[t][blk];
    int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    d0 = yskn_hip::dp4a_ss(w0.x, xv.x, d0); d0 = yskn_hip::dp4a_ss(w0.y, xv.y, d0);
    d0 = yskn_hip::dp4a_ss(w0.z, xv.z, d0); d0 = yskn_hip::dp4a_ss(w0.w, xv.w, d0);
    d1 = yskn_hip::dp4a_ss(w1.x, xv.x, d1); d1 = yskn_hip::dp4a_ss(w1.y, xv.y, d1);
    d1 = yskn_hip::dp4a_ss(w1.z, xv.z, d1); d1 = yskn_hip::dp4a_ss(w1.w, xv.w, d1);
    d2 = yskn_hip::dp4a_ss(w2.x, xv.x, d2); d2 = yskn_hip::dp4a_ss(w2.y, xv.y, d2);
    d2 = yskn_hip::dp4a_ss(w2.z, xv.z, d2); d2 = yskn_hip::dp4a_ss(w2.w, xv.w, d2);
    d3 = yskn_hip::dp4a_ss(w3.x, xv.x, d3); d3 = yskn_hip::dp4a_ss(w3.y, xv.y, d3);
    d3 = yskn_hip::dp4a_ss(w3.z, xv.z, d3); d3 = yskn_hip::dp4a_ss(w3.w, xv.w, d3);
    d0 += __shfl_xor_sync(0xffffffffu, d0, 1);
    d1 += __shfl_xor_sync(0xffffffffu, d1, 1);
    d2 += __shfl_xor_sync(0xffffffffu, d2, 1);
    d3 += __shfl_xor_sync(0xffffffffu, d3, 1);
    float f0 = static_cast<float>(d0) * (ws0 * xs);
    float f1 = static_cast<float>(d1) * (ws1 * xs);
    float f2 = static_cast<float>(d2) * (ws2 * xs);
    float f3 = static_cast<float>(d3) * (ws3 * xs);
    #pragma unroll
    for (int o = 2; o <= 8; o <<= 1) {
      f0 += __shfl_xor_sync(0xffffffffu, f0, o);
      f1 += __shfl_xor_sync(0xffffffffu, f1, o);
      f2 += __shfl_xor_sync(0xffffffffu, f2, o);
      f3 += __shfl_xor_sync(0xffffffffu, f3, o);
    }
    if (sub == 0) {
      s_d[0][t][ch_loc] = f0;
      s_d[1][t][ch_loc] = f1;
      s_d[2][t][ch_loc] = f2;
      s_d[3][t][ch_loc] = f3;
    }
  }
  __syncthreads();

  for (int idx = tid; idx < T * 8; idx += 128) {
    const int tok = idx >> 3;
    const int cl  = idx & 7;
    const int co  = bid * 8 + cl;
    const size_t hbase = static_cast<size_t>(tok) * 8192 + co;
    float sum = (1.0f / (1.0f + expf(-s_d[0][tok][cl]))) * Hn[hbase + 0 * 2048];
    sum = fmaf(1.0f / (1.0f + expf(-s_d[1][tok][cl])), Hn[hbase + 1 * 2048], sum);
    sum = fmaf(1.0f / (1.0f + expf(-s_d[2][tok][cl])), Hn[hbase + 2 * 2048], sum);
    sum = fmaf(1.0f / (1.0f + expf(-s_d[3][tok][cl])), Hn[hbase + 3 * 2048], sum);
    const float xv = 0.25f * sum;
    x_out[static_cast<size_t>(tok) * 2048 + co] = xv;
    if (x_h_out) x_h_out[static_cast<size_t>(tok) * 2048 + co] = __float2half_rn(xv);
  }
}
#endif

// ---- Ultra-Fast 1-Kernel 132-CTA Fused Tensor Core HC_pre (M=2..8, NVFP4 & Q8_32) ----
//   Grid: 132 CTAs (128 = 16 tiles x 8 K-chunks + 4 W_inj rows; <= 170 SMs = 1 SINGLE WAVE!), Block: 256 thr (8 warps)
//   - Phase 1: 16-row TC HC_down (16x less Hn L2 traffic: 32.8 MB -> 2.0 MB!), 8-warp SMEM reduce, per-K-chunk partials
//              summed in fixed order by the last CTA of each tile into the L2-resident 8 KiB 4-slot ring buffer;
//              CTAs 128..131 compute W_inj directly
//   - Barrier: 132-CTA cooperative GPU barrier (~0.8 us, 0 extra kernel launch!)
//   - Phase 2: 128 CTAs (= 128 x 16 = 2048 ch EXACT!), Wu prefetched behind SiLU load, 16-row TC HC_up reading
//              s_lo directly from SMEM (0 global B traffic!), fused 4-stream sigmoid mix + x_out/x_h_out store!
template <int FMT, bool UsePDL>
__global__ void __launch_bounds__(256, 2)
k_dt_hc_pre_fused_tc_m8(
    const void* __restrict__ Wd_v, const void* __restrict__ Wds_v, const float* __restrict__ Wd_out,
    const uint16_t* __restrict__ W_inj,
    const void* __restrict__ Wu_v, const void* __restrict__ Wus_v, const float* __restrict__ Wu_out,
    const float* Hn, const __half* Hn_h,
    const int32_t* Hn_qx, const float* Hn_xsc,
    float* __restrict__ x_out, __half* __restrict__ x_h_out, float* __restrict__ inj_out,
    uint32_t* __restrict__ bar_cnt, uint32_t* __restrict__ bar_gen,
    float* __restrict__ lo_part_slots_m8, int T,
    uint32_t* __restrict__ tile_cnt) {
  __shared__ uint32_t s_prev_f;
  union LoBufM8 {
    __half h[8][264];  // +8 half pad (132 u32 -> 132 % 32 == 4 -> ZERO SMEM bank conflicts!)
    struct {
      int32_t qx[8][68];
      float   xsc[8][8];
    } q8;
  };
  __shared__ float s_red[8][128];              // 4 KiB
  __shared__ __align__(16) LoBufM8 s_lo;       // 4 KiB
  __shared__ uint32_t s_gen;

  const int bid  = static_cast<int>(blockIdx.x);
  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gi   = lane >> 2;  // 0..7
  const int tig  = lane & 3;   // 0..3
  const int c0   = 2 * tig;
  const int c1   = c0 + 1;

  const float wd_scale = (Wd_out ? __ldg(Wd_out) : 1.0f) * 0.25f;
  const float wu_out   = Wu_out ? __ldg(Wu_out) : 1.0f;

  // ---- PRE-PDL WEIGHT PREFETCH (100% of W_down + scales hidden behind preceding HC_combine_norm!) ----
  uint4 pf_w0 = make_uint4(0, 0, 0, 0), pf_w1 = make_uint4(0, 0, 0, 0);
  uint4 pf_w2 = make_uint4(0, 0, 0, 0), pf_w3 = make_uint4(0, 0, 0, 0);
  uint2 pf_qs0 = make_uint2(0u, 0u), pf_qs1 = make_uint2(0u, 0u);

  const int tile    = bid & 15;
  const int chunk   = bid >> 4;
  const int r_base  = tile * 16;
  const int bk_base = chunk * 32 + warp * 4;
  const int r0      = r_base + gi;
  const int r1      = r0 + 8;

  if (bid < 128) {
    if constexpr (FMT == 0) {
      const uint4*    W_u4  = reinterpret_cast<const uint4*>(Wd_v);
      const uint16_t* Ws_u2 = reinterpret_cast<const uint16_t*>(Wds_v);
      pf_w0    = dt_ldl2pf_u4(W_u4 + static_cast<size_t>(r0) * 256 + bk_base + tig);
      pf_w1    = dt_ldl2pf_u4(W_u4 + static_cast<size_t>(r1) * 256 + bk_base + tig);
      pf_qs0.x = static_cast<uint32_t>(__ldg(Ws_u2 + static_cast<size_t>(r0) * 256 + bk_base + tig));
      pf_qs1.x = static_cast<uint32_t>(__ldg(Ws_u2 + static_cast<size_t>(r1) * 256 + bk_base + tig));
    } else {
#if Q4_HAS_SM80
      const uint4*  W_u4 = reinterpret_cast<const uint4*>(Wd_v);
      const __half* Ws   = reinterpret_cast<const __half*>(Wds_v);
      pf_w0  = dt_ldl2pf_u4(W_u4 + static_cast<size_t>(r0) * 512 + bk_base * 2 + tig);
      pf_w1  = dt_ldl2pf_u4(W_u4 + static_cast<size_t>(r1) * 512 + bk_base * 2 + tig);
      pf_w2  = dt_ldl2pf_u4(W_u4 + static_cast<size_t>(r0) * 512 + (bk_base + 2) * 2 + tig);
      pf_w3  = dt_ldl2pf_u4(W_u4 + static_cast<size_t>(r1) * 512 + (bk_base + 2) * 2 + tig);
      pf_qs0 = __ldg(reinterpret_cast<const uint2*>(Ws + static_cast<size_t>(r0) * 256 + bk_base));
      pf_qs1 = __ldg(reinterpret_cast<const uint2*>(Ws + static_cast<size_t>(r1) * 256 + bk_base));
#endif
    }
  } else {
    // 16 parallel W_inj CTAs (bid 128..143): prefetch 100% of W_inj (all 4 chunks!) BEFORE PDL wait!
    const int inj_id = bid - 128;
    const int s  = inj_id >> 2;
    const int t0 = (inj_id & 3) * 2;
    if (t0 < T) {
      const uint4* wp = reinterpret_cast<const uint4*>(W_inj + static_cast<size_t>(s) * 8192);
      pf_w0 = dt_ldl2norm_u4(wp + 0 * 256 + tid);
      pf_w1 = dt_ldl2norm_u4(wp + 1 * 256 + tid);
      pf_w2 = dt_ldl2norm_u4(wp + 2 * 256 + tid);
      pf_w3 = dt_ldl2norm_u4(wp + 3 * 256 + tid);
    }
  }

  if constexpr (UsePDL) dt_pdl_wait();

  if (bid >= 128) {
    const int inj_id = bid - 128;
    const int s  = inj_id >> 2;
    const int t0 = (inj_id & 3) * 2;
    const int t1 = t0 + 1;
    if (t0 < T) {
      const float4* xp0 = reinterpret_cast<const float4*>(Hn + static_cast<size_t>(t0) * 8192);
      const float4* xp1 = (t1 < T) ? reinterpret_cast<const float4*>(Hn + static_cast<size_t>(t1) * 8192) : nullptr;
      float a0 = 0.0f, a1 = 0.0f;
      #pragma unroll
      for (int ch = 0; ch < 4; ++ch) {
        const int idx = ch * 256 + tid;
        const uint4 wv = (ch == 0) ? pf_w0 : ((ch == 1) ? pf_w1 : ((ch == 2) ? pf_w2 : pf_w3));
        a0 += dt_bf16_dot8(wv, dt_ldca_f4(xp0 + 2 * idx), dt_ldca_f4(xp0 + 2 * idx + 1));
        if (xp1) a1 += dt_bf16_dot8(wv, dt_ldca_f4(xp1 + 2 * idx), dt_ldca_f4(xp1 + 2 * idx + 1));
      }
      const float ws0 = dt_warp_sum(a0);
      const float ws1 = xp1 ? dt_warp_sum(a1) : 0.0f;
      if (lane == 0) { s_red[warp][0] = ws0; s_red[warp][1] = ws1; }
      __syncthreads();
      if (tid < 2 && inj_out) {
        const int tk = t0 + tid;
        if (tk < T) {
          float sum = 0.0f;
          #pragma unroll
          for (int w = 0; w < 8; ++w) sum += s_red[w][tid];
          inj_out[static_cast<size_t>(tk) * 4 + s] = 2.0f / (1.0f + expf(-(sum * 0.25f)));
        }
      }
    }
    if constexpr (UsePDL) dt_pdl_trigger();
    return;
  }

  if (tid == 0) s_gen = dt_ld_acq_u32(bar_gen);
  __syncthreads();
  const uint32_t gen = s_gen;
  const int cur_slot = static_cast<int>(gen & 3u);
  const int clr_slot = static_cast<int>((gen + 2u) & 3u);
  if (bid == 0) {
    float4* clr4 = reinterpret_cast<float4*>(lo_part_slots_m8 + clr_slot * 2048);
    clr4[tid]       = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    clr4[tid + 256] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  }

  // ---- PHASE 1: 16-Row TC HC_down (bid 0..127; W_inj already ran barrier-free on bid 128..143!) ----
  float* cur_part = lo_part_slots_m8 + cur_slot * 2048;
  {
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    if constexpr (FMT == 0) {
      const uint32_t* xh_u32 = reinterpret_cast<const uint32_t*>(Hn_h);
      const uint32_t* xrow = (gi < T) ? (xh_u32 + static_cast<size_t>(gi) * 4096) : nullptr;
      const int sh = tig * 8;
      #pragma unroll
      for (int s = 0; s < 4; ++s) {
        const int src = (gi << 2) | s;
        const uint32_t w0x = __shfl_sync(0xffffffffu, pf_w0.x, src);
        const uint32_t w0y = __shfl_sync(0xffffffffu, pf_w0.y, src);
        const uint32_t w0z = __shfl_sync(0xffffffffu, pf_w0.z, src);
        const uint32_t w0w = __shfl_sync(0xffffffffu, pf_w0.w, src);
        const uint32_t w1x = __shfl_sync(0xffffffffu, pf_w1.x, src);
        const uint32_t w1y = __shfl_sync(0xffffffffu, pf_w1.y, src);
        const uint32_t w1z = __shfl_sync(0xffffffffu, pf_w1.z, src);
        const uint32_t w1w = __shfl_sync(0xffffffffu, pf_w1.w, src);
        const float2 sc0 = dt_e4m3x2_f32x2(static_cast<uint16_t>(__shfl_sync(0xffffffffu, pf_qs0.x, src)));
        const float2 sc1 = dt_e4m3x2_f32x2(static_cast<uint16_t>(__shfl_sync(0xffffffffu, pf_qs1.x, src)));
        const int xoff = (bk_base + s) * 16;
        {
          const uint32_t a0 = dt_e2m1x2_u32(w0x >> sh), a1 = dt_e2m1x2_u32(w1x >> sh);
          const uint32_t a2 = dt_e2m1x2_u32(w0y >> sh), a3 = dt_e2m1x2_u32(w1y >> sh);
          const uint32_t b0 = xrow ? dt_ldca_u32(xrow + xoff + tig) : 0u;
          const uint32_t b1 = xrow ? dt_ldca_u32(xrow + xoff + 4 + tig) : 0u;
          float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
          dt_mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
          acc0 = fmaf(d0, sc0.x, acc0); acc1 = fmaf(d1, sc0.x, acc1);
          acc2 = fmaf(d2, sc1.x, acc2); acc3 = fmaf(d3, sc1.x, acc3);
        }
        {
          const uint32_t a0 = dt_e2m1x2_u32(w0z >> sh), a1 = dt_e2m1x2_u32(w1z >> sh);
          const uint32_t a2 = dt_e2m1x2_u32(w0w >> sh), a3 = dt_e2m1x2_u32(w1w >> sh);
          const uint32_t b0 = xrow ? dt_ldca_u32(xrow + xoff + 8 + tig) : 0u;
          const uint32_t b1 = xrow ? dt_ldca_u32(xrow + xoff + 12 + tig) : 0u;
          float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
          dt_mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
          acc0 = fmaf(d0, sc0.y, acc0); acc1 = fmaf(d1, sc0.y, acc1);
          acc2 = fmaf(d2, sc1.y, acc2); acc3 = fmaf(d3, sc1.y, acc3);
        }
      }
    } else {
#if !Q4_HAS_SM80
      // V100/AMD coalesced 32-lane dp4a/sudot4 Phase 1 (8 warps x 2 rows = 16 rows across 32 blocks!)
      const int ra = r_base + warp * 2;
      const int rb = ra + 1;
      const int b  = chunk * 32 + lane;
      const int i4 = chunk * 64 + lane;
      const int4*   W_i4 = reinterpret_cast<const int4*>(Wd_v);
      const __half* Ws   = reinterpret_cast<const __half*>(Wds_v);
      const int4*   X_i4 = reinterpret_cast<const int4*>(Hn_qx);
      const int4 waA = dt_ldl2pf_i4(W_i4 + static_cast<size_t>(ra) * 512 + i4);
      const int4 waB = dt_ldl2pf_i4(W_i4 + static_cast<size_t>(ra) * 512 + i4 + 32);
      const float wsa = __half2float(__ldg(Ws + static_cast<size_t>(ra) * 256 + b));
      const int4 wbA = dt_ldl2pf_i4(W_i4 + static_cast<size_t>(rb) * 512 + i4);
      const int4 wbB = dt_ldl2pf_i4(W_i4 + static_cast<size_t>(rb) * 512 + i4 + 32);
      const float wsb = __half2float(__ldg(Ws + static_cast<size_t>(rb) * 256 + b));
      float* chunk_part = lo_part_slots_m8 + 4 * 2048;
      #pragma unroll
      for (int t = 0; t < 8; ++t) {
        if (t < T) {
          const int4 xA = dt_ldca_i4(X_i4 + static_cast<size_t>(t) * 512 + i4);
          const int4 xB = dt_ldca_i4(X_i4 + static_cast<size_t>(t) * 512 + i4 + 32);
          const float xs = dt_ldca_f32(Hn_xsc + static_cast<size_t>(t) * 256 + b);
          const float sa = dt_warp_sum(static_cast<float>(dt_dp4a_32_coalesced_warp(waA, waB, xA, xB, lane)) * (wsa * xs));
          const float sb = dt_warp_sum(static_cast<float>(dt_dp4a_32_coalesced_warp(wbA, wbB, xA, xB, lane)) * (wsb * xs));
          if (lane == 0) {
            chunk_part[static_cast<size_t>(chunk) * 2048 + static_cast<size_t>(t) * 256 + ra] = sa;
            chunk_part[static_cast<size_t>(chunk) * 2048 + static_cast<size_t>(t) * 256 + rb] = sb;
          }
        }
      }
#else
      const float2 sc0_p0 = __half22float2(dt_u32_h2(pf_qs0.x));
      const float2 sc0_p1 = __half22float2(dt_u32_h2(pf_qs0.y));
      const float2 sc1_p0 = __half22float2(dt_u32_h2(pf_qs1.x));
      const float2 sc1_p1 = __half22float2(dt_u32_h2(pf_qs1.y));
      const float4 xs0_v = (c0 < T)
          ? dt_ldca_f4(reinterpret_cast<const float4*>(Hn_xsc + static_cast<size_t>(c0) * 256 + bk_base))
          : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      const float4 xs1_v = (c1 < T)
          ? dt_ldca_f4(reinterpret_cast<const float4*>(Hn_xsc + static_cast<size_t>(c1) * 256 + bk_base))
          : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      const uint32_t* qx_u32 = reinterpret_cast<const uint32_t*>(Hn_qx);
      const uint32_t* xrow = (gi < T) ? (qx_u32 + static_cast<size_t>(gi) * 2048) : nullptr;
      #pragma unroll
      for (int p = 0; p < 2; ++p) {
        const uint4 tw0 = dt_transpose4x4_u4((p == 0) ? pf_w0 : pf_w2, tig);
        const uint4 tw1 = dt_transpose4x4_u4((p == 0) ? pf_w1 : pf_w3, tig);
        const float2 ws0_pair = (p == 0) ? sc0_p0 : sc0_p1;
        const float2 ws1_pair = (p == 0) ? sc1_p0 : sc1_p1;
        const float2 xs0_pair = (p == 0) ? make_float2(xs0_v.x, xs0_v.y) : make_float2(xs0_v.z, xs0_v.w);
        const float2 xs1_pair = (p == 0) ? make_float2(xs1_v.x, xs1_v.y) : make_float2(xs1_v.z, xs1_v.w);
        const int bk = bk_base + p * 2;
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
          unsigned A[4] = {
              (s == 0) ? tw0.x : tw0.z,
              (s == 0) ? tw1.x : tw1.z,
              (s == 0) ? tw0.y : tw0.w,
              (s == 0) ? tw1.y : tw1.w
          };
          const int off = (bk + s) * 8;
          const uint2 B = make_uint2(xrow ? dt_ldca_u32(xrow + off + tig) : 0u,
                                     xrow ? dt_ldca_u32(xrow + off + 4 + tig) : 0u);
          int d[4] = {0, 0, 0, 0};
          dt_lno_mma_s8(d, A, B);
          const float ws0 = (s == 0) ? ws0_pair.x : ws0_pair.y;
          const float ws1 = (s == 0) ? ws1_pair.x : ws1_pair.y;
          const float xs0 = (s == 0) ? xs0_pair.x : xs0_pair.y;
          const float xs1 = (s == 0) ? xs1_pair.x : xs1_pair.y;
          acc0 = fmaf(static_cast<float>(d[0]), ws0 * xs0, acc0);
          acc1 = fmaf(static_cast<float>(d[1]), ws0 * xs1, acc1);
          acc2 = fmaf(static_cast<float>(d[2]), ws1 * xs0, acc2);
          acc3 = fmaf(static_cast<float>(d[3]), ws1 * xs1, acc3);
        }
      }
#endif
    }
#if Q4_HAS_SM80
    s_red[warp][c0 * 16 + gi]     = acc0;
    s_red[warp][c1 * 16 + gi]     = acc1;
    s_red[warp][c0 * 16 + gi + 8] = acc2;
    s_red[warp][c1 * 16 + gi + 8] = acc3;
    __syncthreads();
    {
      // Deterministic split-K reduce: store the K-chunk partial, last CTA of the tile sums the 8 chunks in fixed order.
      float* chunk_part = lo_part_slots_m8 + 4 * 2048;  // [8 chunks][8 tok][256]
      if (tid < 128 && (tid >> 4) < T) {
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) sum += s_red[w][tid];
        chunk_part[static_cast<size_t>(chunk) * 2048 + static_cast<size_t>(tid >> 4) * 256 + r_base + (tid & 15)] = sum;
      }
      __syncthreads();
#else
    if constexpr (FMT == 0) {
      s_red[warp][c0 * 16 + gi]     = acc0;
      s_red[warp][c1 * 16 + gi]     = acc1;
      s_red[warp][c0 * 16 + gi + 8] = acc2;
      s_red[warp][c1 * 16 + gi + 8] = acc3;
      __syncthreads();
    }
    {
      float* chunk_part = lo_part_slots_m8 + 4 * 2048;
      if constexpr (FMT == 0) {
        if (tid < 128 && (tid >> 4) < T) {
          float sum = 0.0f;
          #pragma unroll
          for (int w = 0; w < 8; ++w) sum += s_red[w][tid];
          chunk_part[static_cast<size_t>(chunk) * 2048 + static_cast<size_t>(tid >> 4) * 256 + r_base + (tid & 15)] = sum;
        }
      }
      __syncthreads();
#endif
      if (tid == 0) {
        const uint32_t prev = dt_atom_acqrel_add_u32(tile_cnt + tile, 1u);
        if (prev == 7u) {
          dt_st_rlx_u32(tile_cnt + tile, 0u);
        }
        s_prev_f = prev;
      }
      __syncthreads();
      if (s_prev_f == 7u && tid < 128 && (tid >> 4) < T) {
        const size_t off = static_cast<size_t>(tid >> 4) * 256 + r_base + (tid & 15);
        float sum = 0.0f;
        #pragma unroll
        for (int c = 0; c < 8; ++c) sum = __fadd_rn(sum, dt_ldcg_f32(chunk_part + static_cast<size_t>(c) * 2048 + off));
        cur_part[off] = sum;
      }
    }
  }

  // ---- SPLIT-PHASE COOPERATIVE BARRIER + CONCURRENT 100% Wu PREFETCH ----
  // Arrive & release bar_cnt first, then ALL 256 threads issue read-only Wu+Wus DRAM fetches while
  // non-last CTAs wait on bar_gen (128th critical-path CTA skips redundant ld.acquire spin!).
  __syncthreads();
  bool is_last = false;
  if (tid == 0) {
    // atom.acq_rel.gpu already provides GPU-scope release+acquire; st.release on bar_gen releases bar_cnt=0 too!
    const uint32_t prev = dt_atom_acqrel_add_u32(bar_cnt, 1u);
    if (prev + 1u == 128u) {
      is_last = true;
      dt_st_rlx_u32(bar_cnt, 0u);
      dt_st_rel_u32(bar_gen, gen + 1u);
    }
  }

  // ---- PHASE 2: Concurrent 100% Wu Prefetch -> Barrier Wait -> Vectorized SiLU -> 16-Row TC HC_up -> Sigmoid Mix ----
  {
    const int c_base = bid * 16;
    const int st     = warp >> 1;   // 0..3 (4 HC streams)
    const int kh     = warp & 1;    // 0..1 (2 K-halves of 128)
    const int bk_up  = kh * 4;      // 0 or 4 (units of 32-elem blocks)
    const int ur0    = st * 2048 + c_base + gi;
    const int ur1    = ur0 + 8;

    uint4 u_w0 = make_uint4(0, 0, 0, 0), u_w1 = make_uint4(0, 0, 0, 0);
    uint4 u_w2 = make_uint4(0, 0, 0, 0), u_w3 = make_uint4(0, 0, 0, 0);
    uint2 u_qs0 = make_uint2(0u, 0u), u_qs1 = make_uint2(0u, 0u);
    if constexpr (FMT == 0) {
      const uint4*    Wu_u4  = reinterpret_cast<const uint4*>(Wu_v);
      const uint16_t* Wus_u2 = reinterpret_cast<const uint16_t*>(Wus_v);
      u_w0    = dt_ldl2pf_u4(Wu_u4 + static_cast<size_t>(ur0) * 8 + bk_up + tig);
      u_w1    = dt_ldl2pf_u4(Wu_u4 + static_cast<size_t>(ur1) * 8 + bk_up + tig);
      u_qs0.x = static_cast<uint32_t>(__ldg(Wus_u2 + static_cast<size_t>(ur0) * 8 + bk_up + tig));
      u_qs1.x = static_cast<uint32_t>(__ldg(Wus_u2 + static_cast<size_t>(ur1) * 8 + bk_up + tig));
    } else {
#if Q4_HAS_SM80
      const uint4*  Wu_u4 = reinterpret_cast<const uint4*>(Wu_v);
      const __half* Wus   = reinterpret_cast<const __half*>(Wus_v);
      u_w0  = dt_ldl2pf_u4(Wu_u4 + static_cast<size_t>(ur0) * 16 + bk_up * 2 + tig);
      u_w1  = dt_ldl2pf_u4(Wu_u4 + static_cast<size_t>(ur1) * 16 + bk_up * 2 + tig);
      u_w2  = dt_ldl2pf_u4(Wu_u4 + static_cast<size_t>(ur0) * 16 + (bk_up + 2) * 2 + tig);
      u_w3  = dt_ldl2pf_u4(Wu_u4 + static_cast<size_t>(ur1) * 16 + (bk_up + 2) * 2 + tig);
      u_qs0 = __ldg(reinterpret_cast<const uint2*>(Wus + static_cast<size_t>(ur0) * 8 + bk_up));
      u_qs1 = __ldg(reinterpret_cast<const uint2*>(Wus + static_cast<size_t>(ur1) * 8 + bk_up));
#endif
    }

    if (tid == 0 && !is_last) {
      uint32_t g;
      do {
        g = dt_ld_acq_u32(bar_gen);
#if Q4_IS_HIP && defined(__HIP_DEVICE_COMPILE__)
        if (g == gen) __builtin_amdgcn_s_sleep(1);
#endif
      } while (g == gen);
    }
    __syncthreads();

    // Step 2a: Vectorized float4 load of 8 KiB cur_part -> SiLU -> Bank-Conflict-Free SMEM s_lo
    if constexpr (FMT == 0) {
      const int tot_el4 = T * 64;
      for (int i4 = tid; i4 < tot_el4; i4 += 256) {
        const int tok = i4 >> 6;
        const int c4  = i4 & 63;
        const float4 v4 = dt_ldcg_f4(reinterpret_cast<const float4*>(cur_part) + i4);
        const float x0 = v4.x * wd_scale, x1 = v4.y * wd_scale;
        const float x2 = v4.z * wd_scale, x3 = v4.w * wd_scale;
        const __half2 h0 = __float22half2_rn(make_float2(x0 / (1.0f + expf(-x0)), x1 / (1.0f + expf(-x1))));
        const __half2 h1 = __float22half2_rn(make_float2(x2 / (1.0f + expf(-x2)), x3 / (1.0f + expf(-x3))));
        uint2 pk;
        memcpy(&pk.x, &h0, 4);
        memcpy(&pk.y, &h1, 4);
        reinterpret_cast<uint2*>(s_lo.h[tok])[c4] = pk;
      }
    } else {
      // 32 sub-warps of 8 lanes (256 thr): ONLY 2 iterations for T=8 (4x faster than 8-warp scalar!)
      const int sub_id = tid >> 3;  // 0..31
      const int slane  = tid & 7;   // 0..7
      for (int tb = sub_id; tb < T * 8; tb += 32) {
        const int t = tb >> 3;
        const int b = tb & 7;
        const float4 v4 = dt_ldcg_f4(reinterpret_cast<const float4*>(cur_part + static_cast<size_t>(t) * 256 + b * 32) + slane);
        const float x0 = v4.x * wd_scale, x1 = v4.y * wd_scale, x2 = v4.z * wd_scale, x3 = v4.w * wd_scale;
        const float l0 = x0 / (1.0f + expf(-x0));
        const float l1 = x1 / (1.0f + expf(-x1));
        const float l2 = x2 / (1.0f + expf(-x2));
        const float l3 = x3 / (1.0f + expf(-x3));
        float am = fmaxf(fmaxf(fabsf(l0), fabsf(l1)), fmaxf(fabsf(l2), fabsf(l3)));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        const float sc  = am * (1.0f / 127.0f);
        const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        const uint32_t q0 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(l0 * inv)))) & 0xFFu;
        const uint32_t q1 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(l1 * inv)))) & 0xFFu;
        const uint32_t q2 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(l2 * inv)))) & 0xFFu;
        const uint32_t q3 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(l3 * inv)))) & 0xFFu;
        s_lo.q8.qx[t][b * 8 + slane] = static_cast<int32_t>(q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
        if (slane == 0) s_lo.q8.xsc[t][b] = sc;
      }
    }
    __syncthreads();

    // Step 2b: 16-Row TC HC_up (Wu[16, 128] x s_lo[T, 128]^T -> SMEM s_red[st*2 + kh])
    float uacc0 = 0.0f, uacc1 = 0.0f, uacc2 = 0.0f, uacc3 = 0.0f;
    if constexpr (FMT == 0) {
      const uint32_t* xrow = (gi < T) ? reinterpret_cast<const uint32_t*>(s_lo.h[gi]) : nullptr;
      const int sh = tig * 8;
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int src = (gi << 2) | u;
        const uint32_t w0x = __shfl_sync(0xffffffffu, u_w0.x, src);
        const uint32_t w0y = __shfl_sync(0xffffffffu, u_w0.y, src);
        const uint32_t w0z = __shfl_sync(0xffffffffu, u_w0.z, src);
        const uint32_t w0w = __shfl_sync(0xffffffffu, u_w0.w, src);
        const uint32_t w1x = __shfl_sync(0xffffffffu, u_w1.x, src);
        const uint32_t w1y = __shfl_sync(0xffffffffu, u_w1.y, src);
        const uint32_t w1z = __shfl_sync(0xffffffffu, u_w1.z, src);
        const uint32_t w1w = __shfl_sync(0xffffffffu, u_w1.w, src);
        const float2 sc0 = dt_e4m3x2_f32x2(static_cast<uint16_t>(__shfl_sync(0xffffffffu, u_qs0.x, src)));
        const float2 sc1 = dt_e4m3x2_f32x2(static_cast<uint16_t>(__shfl_sync(0xffffffffu, u_qs1.x, src)));
        const int xoff = (bk_up + u) * 16;
        {
          const uint32_t a0 = dt_e2m1x2_u32(w0x >> sh), a1 = dt_e2m1x2_u32(w1x >> sh);
          const uint32_t a2 = dt_e2m1x2_u32(w0y >> sh), a3 = dt_e2m1x2_u32(w1y >> sh);
          const uint32_t b0 = xrow ? xrow[xoff + tig] : 0u;
          const uint32_t b1 = xrow ? xrow[xoff + 4 + tig] : 0u;
          float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
          dt_mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
          uacc0 = fmaf(d0, sc0.x, uacc0); uacc1 = fmaf(d1, sc0.x, uacc1);
          uacc2 = fmaf(d2, sc1.x, uacc2); uacc3 = fmaf(d3, sc1.x, uacc3);
        }
        {
          const uint32_t a0 = dt_e2m1x2_u32(w0z >> sh), a1 = dt_e2m1x2_u32(w1z >> sh);
          const uint32_t a2 = dt_e2m1x2_u32(w0w >> sh), a3 = dt_e2m1x2_u32(w1w >> sh);
          const uint32_t b0 = xrow ? xrow[xoff + 8 + tig] : 0u;
          const uint32_t b1 = xrow ? xrow[xoff + 12 + tig] : 0u;
          float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
          dt_mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
          uacc0 = fmaf(d0, sc0.y, uacc0); uacc1 = fmaf(d1, sc0.y, uacc1);
          uacc2 = fmaf(d2, sc1.y, uacc2); uacc3 = fmaf(d3, sc1.y, uacc3);
        }
      }
    } else {
#if !Q4_HAS_SM80
      // V100/AMD 8-lane sub-warp delayed-reduction dp4a/sudot4 Phase 2 (K=256 = 8 blocks -> 3 shuffles total!)
      const int sub     = lane >> 3;  // 0..3
      const int b       = lane & 7;   // 0..7
      const int rloc_a  = kh * 8 + sub;
      const int rloc_b  = rloc_a + 4;
      const int ra      = st * 2048 + c_base + rloc_a;
      const int rb      = st * 2048 + c_base + rloc_b;
      const int4*   Wu_i4 = reinterpret_cast<const int4*>(Wu_v);
      const __half* Wus   = reinterpret_cast<const __half*>(Wus_v);
      const int4 wa0 = dt_ldl2pf_i4(Wu_i4 + static_cast<size_t>(ra) * 16 + 2 * b + 0);
      const int4 wa1 = dt_ldl2pf_i4(Wu_i4 + static_cast<size_t>(ra) * 16 + 2 * b + 1);
      const float wsa = __half2float(__ldg(Wus + static_cast<size_t>(ra) * 8 + b));
      const int4 wb0 = dt_ldl2pf_i4(Wu_i4 + static_cast<size_t>(rb) * 16 + 2 * b + 0);
      const int4 wb1 = dt_ldl2pf_i4(Wu_i4 + static_cast<size_t>(rb) * 16 + 2 * b + 1);
      const float wsb = __half2float(__ldg(Wus + static_cast<size_t>(rb) * 8 + b));
      #pragma unroll
      for (int t = 0; t < 8; ++t) {
        if (t < T) {
          const int4* x4 = reinterpret_cast<const int4*>(s_lo.q8.qx[t]);
          const int4 x0 = x4[2 * b + 0];
          const int4 x1 = x4[2 * b + 1];
          const float xs = s_lo.q8.xsc[t][b];
          const float sa = dt_q8_sum_mask(static_cast<float>(q4_dp4a_32(wa0, wa1, x0, x1)) * (wsa * xs), 0xffffffffu);
          const float sb = dt_q8_sum_mask(static_cast<float>(q4_dp4a_32(wb0, wb1, x0, x1)) * (wsb * xs), 0xffffffffu);
          if (b == 0) {
            s_red[st][t * 16 + rloc_a] = sa;
            s_red[st][t * 16 + rloc_b] = sb;
          }
        }
      }
#else
      const float2 sc0_p0 = __half22float2(dt_u32_h2(u_qs0.x));
      const float2 sc0_p1 = __half22float2(dt_u32_h2(u_qs0.y));
      const float2 sc1_p0 = __half22float2(dt_u32_h2(u_qs1.x));
      const float2 sc1_p1 = __half22float2(dt_u32_h2(u_qs1.y));
      const float4 xs0_v = (c0 < T)
          ? reinterpret_cast<const float4*>(&s_lo.q8.xsc[c0][bk_up])[0]
          : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      const float4 xs1_v = (c1 < T)
          ? reinterpret_cast<const float4*>(&s_lo.q8.xsc[c1][bk_up])[0]
          : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      const uint32_t* xrow = (gi < T) ? reinterpret_cast<const uint32_t*>(s_lo.q8.qx[gi]) : nullptr;
      #pragma unroll
      for (int p = 0; p < 2; ++p) {
        const uint4 tw0 = dt_transpose4x4_u4((p == 0) ? u_w0 : u_w2, tig);
        const uint4 tw1 = dt_transpose4x4_u4((p == 0) ? u_w1 : u_w3, tig);
        const float2 ws0_pair = (p == 0) ? sc0_p0 : sc0_p1;
        const float2 ws1_pair = (p == 0) ? sc1_p0 : sc1_p1;
        const float2 xs0_pair = (p == 0) ? make_float2(xs0_v.x, xs0_v.y) : make_float2(xs0_v.z, xs0_v.w);
        const float2 xs1_pair = (p == 0) ? make_float2(xs1_v.x, xs1_v.y) : make_float2(xs1_v.z, xs1_v.w);
        const int bk = bk_up + p * 2;
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
          unsigned A[4] = {
              (u == 0) ? tw0.x : tw0.z,
              (u == 0) ? tw1.x : tw1.z,
              (u == 0) ? tw0.y : tw0.w,
              (u == 0) ? tw1.y : tw1.w
          };
          const int off = (bk + u) * 8;
          const uint2 B = make_uint2(xrow ? xrow[off + tig] : 0u,
                                     xrow ? xrow[off + 4 + tig] : 0u);
          int d[4] = {0, 0, 0, 0};
          dt_lno_mma_s8(d, A, B);
          const float ws0 = (u == 0) ? ws0_pair.x : ws0_pair.y;
          const float ws1 = (u == 0) ? ws1_pair.x : ws1_pair.y;
          const float xs0 = (u == 0) ? xs0_pair.x : xs0_pair.y;
          const float xs1 = (u == 0) ? xs1_pair.x : xs1_pair.y;
          uacc0 = fmaf(static_cast<float>(d[0]), ws0 * xs0, uacc0);
          uacc1 = fmaf(static_cast<float>(d[1]), ws0 * xs1, uacc1);
          uacc2 = fmaf(static_cast<float>(d[2]), ws1 * xs0, uacc2);
          uacc3 = fmaf(static_cast<float>(d[3]), ws1 * xs1, uacc3);
        }
      }
#endif
    }
#if Q4_HAS_SM80
    s_red[warp][c0 * 16 + gi]     = uacc0;
    s_red[warp][c1 * 16 + gi]     = uacc1;
    s_red[warp][c0 * 16 + gi + 8] = uacc2;
    s_red[warp][c1 * 16 + gi + 8] = uacc3;
#else
    if constexpr (FMT == 0) {
      s_red[warp][c0 * 16 + gi]     = uacc0;
      s_red[warp][c1 * 16 + gi]     = uacc1;
      s_red[warp][c0 * 16 + gi + 8] = uacc2;
      s_red[warp][c1 * 16 + gi + 8] = uacc3;
    }
#endif
    __syncthreads();
    // Trigger next kernel (gdn.qkvz / moe.router) early so static weight prefetch overlaps Step 2c!
    if constexpr (UsePDL) dt_pdl_trigger();

    // Step 2c: 4-stream Sigmoid Mix + output store (preload all 4 Hn streams upfront to overlap 4x expf!)
    if (tid < T * 16) {
      const int tok  = tid >> 4;
      const int rloc = tid & 15;
      const int c    = c_base + rloc;
      const size_t hbase = static_cast<size_t>(tok) * 8192 + c;
      const float h0 = dt_ldca_f32(Hn + hbase + 0 * 2048);
      const float h1 = dt_ldca_f32(Hn + hbase + 1 * 2048);
      const float h2 = dt_ldca_f32(Hn + hbase + 2 * 2048);
      const float h3 = dt_ldca_f32(Hn + hbase + 3 * 2048);
#if !Q4_HAS_SM80
      float d0, d1, d2, d3;
      if constexpr (FMT == 1) {
        d0 = s_red[0][tid] * wu_out;
        d1 = s_red[1][tid] * wu_out;
        d2 = s_red[2][tid] * wu_out;
        d3 = s_red[3][tid] * wu_out;
      } else {
        d0 = (s_red[0][tid] + s_red[1][tid]) * wu_out;
        d1 = (s_red[2][tid] + s_red[3][tid]) * wu_out;
        d2 = (s_red[4][tid] + s_red[5][tid]) * wu_out;
        d3 = (s_red[6][tid] + s_red[7][tid]) * wu_out;
      }
#else
      const float d0 = (s_red[0][tid] + s_red[1][tid]) * wu_out;
      const float d1 = (s_red[2][tid] + s_red[3][tid]) * wu_out;
      const float d2 = (s_red[4][tid] + s_red[5][tid]) * wu_out;
      const float d3 = (s_red[6][tid] + s_red[7][tid]) * wu_out;
#endif
      float sum = 0.0f;
      sum = fmaf(1.0f / (1.0f + expf(-d0)), h0, sum);
      sum = fmaf(1.0f / (1.0f + expf(-d1)), h1, sum);
      sum = fmaf(1.0f / (1.0f + expf(-d2)), h2, sum);
      sum = fmaf(1.0f / (1.0f + expf(-d3)), h3, sum);
      const float xv = 0.25f * sum;
      x_out[static_cast<size_t>(tok) * 2048 + c] = xv;
      if (x_h_out) x_h_out[static_cast<size_t>(tok) * 2048 + c] = __float2half_rn(xv);
    }
  }
}

// Kernel B2: up[8192,256] + Mix, Grid = 512, Block = 128 (4 warps = 4 cols/CTA, 512*4=2048 EXACT, 0 straggler!)
//   When `lo_part16_opt != nullptr`, reduces 16 L2-resident Split-K partials + SiLU(v * wd_out * 0.25f) on-the-fly!
template <int FMT, int T_MAX, bool UsePDL>
__global__ void __launch_bounds__(128, 4)
k_dt_hc_up_mix_2k(
    const void* __restrict__ Wu_v, const void* __restrict__ Wus_v, const float* __restrict__ Wu_out,
    const float* lo_f32, const __half* lo_h,
    const float* lo_part16_opt, const float* __restrict__ Wd_out_opt,
    const float* Hn, float* __restrict__ x_out, __half* __restrict__ x_h_out, int T) {
  union LoBuf {
    __half  h[T_MAX][256];
    struct {
      int32_t qx[T_MAX][64];
      float   xsc[T_MAX][8];
    } q8;
  };
  __shared__ __align__(16) LoBuf s_lo;

  const int bid  = static_cast<int>(blockIdx.x);
  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int sub  = lane & 7;
  const int s    = lane >> 3;
  const int c    = bid * 4 + warp;
  const int row  = s * 2048 + c;
  const float wu_out = Wu_out ? __ldg(Wu_out) : 1.0f;
  const float wd_scale = (Wd_out_opt ? __ldg(Wd_out_opt) : 1.0f) * 0.25f;

  // Prefetch 100% of Wu + Wus BEFORE PDL wait -> completely hides DRAM latency behind hc_down_tc_m8!
  uint4  w_u0 = make_uint4(0, 0, 0, 0), w_u1 = make_uint4(0, 0, 0, 0);
  float2 sc_v = make_float2(0.0f, 0.0f);

  if constexpr (FMT == 0) {
    w_u0 = dt_ldl2pf_u4(reinterpret_cast<const uint4*>(Wu_v) + static_cast<size_t>(row) * 8 + sub);
    sc_v = dt_e4m3x2_f32x2(__ldg(reinterpret_cast<const uint16_t*>(Wus_v) + static_cast<size_t>(row) * 8 + sub));
  } else if constexpr (FMT == 1) {
    const int4* wp_q8 = reinterpret_cast<const int4*>(Wu_v) + static_cast<size_t>(row) * 16;
    const int4 w0 = dt_ldl2pf_i4(wp_q8 + sub);
    const int4 w1 = dt_ldl2pf_i4(wp_q8 + 8 + sub);
    w_u0 = make_uint4(static_cast<uint32_t>(w0.x), static_cast<uint32_t>(w0.y), static_cast<uint32_t>(w0.z), static_cast<uint32_t>(w0.w));
    w_u1 = make_uint4(static_cast<uint32_t>(w1.x), static_cast<uint32_t>(w1.y), static_cast<uint32_t>(w1.z), static_cast<uint32_t>(w1.w));
    sc_v.x = __half2float(__ldg(reinterpret_cast<const __half*>(Wus_v) + static_cast<size_t>(row) * 8 + sub));
  } else {
    w_u0   = dt_ldl2pf_u4(reinterpret_cast<const uint4*>(Wu_v) + static_cast<size_t>(row) * 16 + 2 * sub + 0);
    w_u1   = dt_ldl2pf_u4(reinterpret_cast<const uint4*>(Wu_v) + static_cast<size_t>(row) * 16 + 2 * sub + 1);
    sc_v.x = dt_ue8m0_f32(__ldg(reinterpret_cast<const uint8_t*>(Wus_v) + static_cast<size_t>(row) * 8 + sub));
  }

  if constexpr (UsePDL) dt_pdl_wait();

  if constexpr (FMT == 1) {
    for (int tb = warp; tb < T * 8; tb += 4) {
      const int t = tb >> 3;
      const int b = tb & 7;
      const int r = b * 32 + lane;
      float lo;
      if (lo_part16_opt) {
        float sum = 0.0f;
        #pragma unroll
        for (int ch = 0; ch < 16; ++ch) {
          sum += dt_ldca_f32(lo_part16_opt + (static_cast<size_t>(ch) * 8 + t) * 256 + r);
        }
        const float v = sum * wd_scale;
        lo = v / (1.0f + expf(-v));
      } else {
        lo = dt_ldca_f32(lo_f32 + static_cast<size_t>(t) * 256 + r);
      }
      const float am = dt_warp_max(fabsf(lo));
      const float sc = am * (1.0f / 127.0f);
      const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
      const int qi = max(-127, min(127, __float2int_rn(lo * inv)));
      const uint32_t q0 = static_cast<uint32_t>(qi) & 0xFFu;
      const uint32_t q1 = __shfl_down_sync(0xffffffffu, q0, 1);
      const uint32_t q2 = __shfl_down_sync(0xffffffffu, q0, 2);
      const uint32_t q3 = __shfl_down_sync(0xffffffffu, q0, 3);
      if ((lane & 3) == 0) s_lo.q8.qx[t][b * 8 + (lane >> 2)] = static_cast<int32_t>(q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
      if (lane == 0) s_lo.q8.xsc[t][b] = sc;
    }
  } else {
    if (lo_part16_opt) {
      const int tot_el = T * 256;
      for (int idx = tid; idx < tot_el; idx += 128) {
        const int t = idx >> 8;
        const int r = idx & 255;
        float sum = 0.0f;
        #pragma unroll
        for (int ch = 0; ch < 16; ++ch) {
          sum += dt_ldca_f32(lo_part16_opt + (static_cast<size_t>(ch) * 8 + t) * 256 + r);
        }
        const float v = sum * wd_scale;
        s_lo.h[t][r] = __float2half_rn(v / (1.0f + expf(-v)));
      }
    } else {
      const int tot_u4 = T * 32;
      const uint4* src = reinterpret_cast<const uint4*>(lo_h);
      uint4* dst = reinterpret_cast<uint4*>(&s_lo.h[0][0]);
      for (int i = tid; i < tot_u4; i += 128) dst[i] = dt_ldca_u4(src + i);
    }
  }
  __syncthreads();

  float d[T_MAX];
  #pragma unroll
  for (int t = 0; t < T_MAX; ++t) d[t] = 0.0f;

  if constexpr (FMT == 0) {
    if constexpr (T_MAX == 1) {
      const uint4* lu = reinterpret_cast<const uint4*>(&s_lo.h[0][0]) + 4 * sub;
      d[0] = fmaf(dt_nvfp4_dot16_u4(w_u0.x, w_u0.y, lu[0], lu[1]), sc_v.x,
                  dt_nvfp4_dot16_u4(w_u0.z, w_u0.w, lu[2], lu[3]) * sc_v.y);
    } else {
      __half2 u0[4], u1[4];
      dt_nvfp4_unpack8(w_u0.x, u0);
      dt_nvfp4_unpack8(w_u0.y, u1);
      #pragma unroll
      for (int t = 0; t < T_MAX; ++t) if (t < T) {
        const uint4* lu = reinterpret_cast<const uint4*>(&s_lo.h[t][0]) + 4 * sub;
        d[t] = dt_dot16_unpacked_u4(u0, u1, lu[0], lu[1]) * sc_v.x;
      }
      dt_nvfp4_unpack8(w_u0.z, u0);
      dt_nvfp4_unpack8(w_u0.w, u1);
      #pragma unroll
      for (int t = 0; t < T_MAX; ++t) if (t < T) {
        const uint4* lu = reinterpret_cast<const uint4*>(&s_lo.h[t][0]) + 4 * sub;
        d[t] = fmaf(dt_dot16_unpacked_u4(u0, u1, lu[2], lu[3]), sc_v.y, d[t]);
      }
    }
  } else if constexpr (FMT == 1) {
    const int4 w_q8_0 = make_int4(static_cast<int>(w_u0.x), static_cast<int>(w_u0.y), static_cast<int>(w_u0.z), static_cast<int>(w_u0.w));
    const int4 w_q8_1 = make_int4(static_cast<int>(w_u1.x), static_cast<int>(w_u1.y), static_cast<int>(w_u1.z), static_cast<int>(w_u1.w));
    #pragma unroll
    for (int t = 0; t < T_MAX; ++t) if (t < T) {
      const int4* lu = reinterpret_cast<const int4*>(&s_lo.q8.qx[t][0]);
      d[t] = static_cast<float>(dt_dp4a_32_coalesced_sub8(w_q8_0, w_q8_1, lu[sub], lu[8 + sub], lane)) *
             (sc_v.x * s_lo.q8.xsc[t][sub]);
    }
  } else {
    if constexpr (T_MAX == 1) {
      const uint4* lu = reinterpret_cast<const uint4*>(&s_lo.h[0][0]) + 4 * sub;
      d[0] = dt_mxfp8_dot32_u4(w_u0, w_u1, lu[0], lu[1], lu[2], lu[3]) * sc_v.x;
    } else {
      __half2 u0[4], u1[4];
      dt_e4m3_unpack8(w_u0.x, w_u0.y, u0);
      dt_e4m3_unpack8(w_u0.z, w_u0.w, u1);
      #pragma unroll
      for (int t = 0; t < T_MAX; ++t) if (t < T) {
        const uint4* lu = reinterpret_cast<const uint4*>(&s_lo.h[t][0]) + 4 * sub;
        d[t] = dt_dot16_unpacked_u4(u0, u1, lu[0], lu[1]) * sc_v.x;
      }
      dt_e4m3_unpack8(w_u1.x, w_u1.y, u0);
      dt_e4m3_unpack8(w_u1.z, w_u1.w, u1);
      #pragma unroll
      for (int t = 0; t < T_MAX; ++t) if (t < T) {
        const uint4* lu = reinterpret_cast<const uint4*>(&s_lo.h[t][0]) + 4 * sub;
        d[t] = fmaf(dt_dot16_unpacked_u4(u0, u1, lu[2], lu[3]), sc_v.x, d[t]);
      }
    }
  }

  #pragma unroll
  for (int t = 0; t < T_MAX; ++t) if (t < T) {
    const float val = dt_q8_sum_mask(d[t], 0xffffffffu) * wu_out;
    float term = (sub == 0) ? ((1.0f / (1.0f + expf(-val))) * dt_ldca_f32(Hn + static_cast<size_t>(t) * 8192 + row)) : 0.0f;
    term += __shfl_xor_sync(0xffffffffu, term, 8);
    term += __shfl_xor_sync(0xffffffffu, term, 16);
    if (lane == 0) {
      const float xv = 0.25f * term;
      x_out[static_cast<size_t>(t) * 2048 + c] = xv;
      if (x_h_out) x_h_out[static_cast<size_t>(t) * 2048 + c] = __float2half_rn(xv);
    }
  }
  if constexpr (UsePDL) dt_pdl_trigger();
}

// ============================================================================
// COMPONENT 3: 1020-CTA (170 SMs x 6, 0% Tail Wave) Fused LM Head + Argmax
// ============================================================================

__device__ __forceinline__ bool dt_better(float v, int32_t i, float bv, int32_t bi) {
  return (v > bv) || (v == bv && i < bi);
}

template <bool UsePDL>
__global__ void __launch_bounds__(256)
k_dt_lm_argmax_stage2(
    const float* __restrict__ vals, const int32_t* __restrict__ idxs,
    int n_ctas, int32_t* __restrict__ out_token, float* __restrict__ out_logit_opt) {
  __shared__ float   s_v[8];
  __shared__ int32_t s_i[8];
  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  if constexpr (UsePDL) dt_pdl_wait();

  float   bv = -FLT_MAX;
  int32_t bi = 0x7fffffff;
  for (int k = tid; k < n_ctas; k += 256) {
    const float   v = dt_ldcg_f32(vals + k);
    const int32_t i = dt_ldcg_i32(idxs + k);
    if (dt_better(v, i, bv, bi)) { bv = v; bi = i; }
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float   ov = __shfl_xor_sync(0xffffffffu, bv, o);
    const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
    if (dt_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
  }
  if (lane == 0) { s_v[warp] = bv; s_i[warp] = bi; }
  __syncthreads();
  if (tid == 0) {
    float   fv = s_v[0];
    int32_t fi = s_i[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) {
      if (dt_better(s_v[w], s_i[w], fv, fi)) { fv = s_v[w]; fi = s_i[w]; }
    }
    if (fi == 0x7fffffff) fi = 0;
    *out_token = fi;
    if (out_logit_opt) *out_logit_opt = fv;
  }
  if constexpr (UsePDL) dt_pdl_trigger();
}

// ---- 3A: 1020-CTA NVFP4 LM Head [V, 2048] + Fused Argmax (2-Row Interleaved Prefetch!) ----
template <bool WriteLogits, bool UsePDL>
__global__ void __launch_bounds__(128, 6)
k_dt_lm_head_nvfp4_1020(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ Ws,
    const float* __restrict__ W_out, const __half* __restrict__ X_h,
    float* __restrict__ logits_opt,
    float* __restrict__ cta_val, int32_t* __restrict__ cta_idx, int V) {
  __shared__ float   s_bv[4];
  __shared__ int32_t s_bi[4];

  const int bid  = static_cast<int>(blockIdx.x);
  const int gdim = static_cast<int>(gridDim.x);
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;

  const int base_r = V / gdim;
  const int rem_r  = V % gdim;
  const int r0     = bid * base_r + min(bid, rem_r);
  const int r_end  = r0 + base_r + (bid < rem_r ? 1 : 0);

  const uint4*    W_u4  = reinterpret_cast<const uint4*>(W);
  const uint16_t* Ws_u2 = reinterpret_cast<const uint16_t*>(Ws);
  const uint4*    X_u4  = reinterpret_cast<const uint4*>(X_h);
  const float w_out = W_out ? __ldg(W_out) : 1.0f;

  // Prefetch FIRST 2 rows BEFORE PDL wait (4 uint4 loads = 64B/lane in flight!)
  const int first_r = r0 + warp;
  uint4 wA0 = make_uint4(0,0,0,0), wB0 = make_uint4(0,0,0,0);
  uint16_t sA0 = 0u, sB0 = 0u;
  if (first_r < r_end) {
    const uint4*    wp = W_u4  + static_cast<size_t>(first_r) * 64;
    const uint16_t* sp = Ws_u2 + static_cast<size_t>(first_r) * 64;
    wA0 = dt_ldl2pf_u4(wp + lane);
    wB0 = dt_ldl2pf_u4(wp + 32 + lane);
    sA0 = __ldg(sp + lane);
    sB0 = __ldg(sp + 32 + lane);
  }
  if constexpr (UsePDL) dt_pdl_wait();

  const uint4 xa0 = dt_ldca_u4(X_u4 + 4 * lane + 0);
  const uint4 xa1 = dt_ldca_u4(X_u4 + 4 * lane + 1);
  const uint4 xa2 = dt_ldca_u4(X_u4 + 4 * lane + 2);
  const uint4 xa3 = dt_ldca_u4(X_u4 + 4 * lane + 3);
  const uint4 xb0 = dt_ldca_u4(X_u4 + 128 + 4 * lane + 0);
  const uint4 xb1 = dt_ldca_u4(X_u4 + 128 + 4 * lane + 1);
  const uint4 xb2 = dt_ldca_u4(X_u4 + 128 + 4 * lane + 2);
  const uint4 xb3 = dt_ldca_u4(X_u4 + 128 + 4 * lane + 3);

  float   best_v = -FLT_MAX;
  int32_t best_i = 0x7fffffff;

  // 2-row unrolled software pipeline: keep 2 full rows (64B/lane) of DRAM loads overlapped!
  int r = first_r;
  for (; r + 4 < r_end; r += 8) {
    const int r1 = r + 4;
    const uint4*    wp1 = W_u4  + static_cast<size_t>(r1) * 64;
    const uint16_t* sp1 = Ws_u2 + static_cast<size_t>(r1) * 64;
    const uint4    wA1 = dt_ldl2pf_u4(wp1 + lane);
    const uint4    wB1 = dt_ldl2pf_u4(wp1 + 32 + lane);
    const uint16_t sA1 = __ldg(sp1 + lane);
    const uint16_t sB1 = __ldg(sp1 + 32 + lane);

    const float2 scA0 = dt_e4m3x2_f32x2(sA0);
    const float2 scB0 = dt_e4m3x2_f32x2(sB0);
    float acc0 = dt_nvfp4_dot16_u4(wA0.x, wA0.y, xa0, xa1) * scA0.x;
    acc0 = fmaf(dt_nvfp4_dot16_u4(wA0.z, wA0.w, xa2, xa3), scA0.y, acc0);
    acc0 = fmaf(dt_nvfp4_dot16_u4(wB0.x, wB0.y, xb0, xb1), scB0.x, acc0);
    acc0 = fmaf(dt_nvfp4_dot16_u4(wB0.z, wB0.w, xb2, xb3), scB0.y, acc0);
    acc0 = dt_warp_sum(acc0);

    const int rn = r + 8;
    if (rn < r_end) {
      const uint4*    wpn = W_u4  + static_cast<size_t>(rn) * 64;
      const uint16_t* spn = Ws_u2 + static_cast<size_t>(rn) * 64;
      wA0 = dt_ldl2pf_u4(wpn + lane);
      wB0 = dt_ldl2pf_u4(wpn + 32 + lane);
      sA0 = __ldg(spn + lane);
      sB0 = __ldg(spn + 32 + lane);
    }

    const float2 scA1 = dt_e4m3x2_f32x2(sA1);
    const float2 scB1 = dt_e4m3x2_f32x2(sB1);
    float acc1 = dt_nvfp4_dot16_u4(wA1.x, wA1.y, xa0, xa1) * scA1.x;
    acc1 = fmaf(dt_nvfp4_dot16_u4(wA1.z, wA1.w, xa2, xa3), scA1.y, acc1);
    acc1 = fmaf(dt_nvfp4_dot16_u4(wB1.x, wB1.y, xb0, xb1), scB1.x, acc1);
    acc1 = fmaf(dt_nvfp4_dot16_u4(wB1.z, wB1.w, xb2, xb3), scB1.y, acc1);
    acc1 = dt_warp_sum(acc1);

    if (lane == 0) {
      const float v0 = acc0 * w_out;
      const float v1 = acc1 * w_out;
      if constexpr (WriteLogits) { logits_opt[r] = v0; logits_opt[r1] = v1; }
      if (dt_better(v0, r,  best_v, best_i)) { best_v = v0; best_i = r; }
      if (dt_better(v1, r1, best_v, best_i)) { best_v = v1; best_i = r1; }
    }
  }
  if (r < r_end) {
    const float2 scA0 = dt_e4m3x2_f32x2(sA0);
    const float2 scB0 = dt_e4m3x2_f32x2(sB0);
    float acc0 = dt_nvfp4_dot16_u4(wA0.x, wA0.y, xa0, xa1) * scA0.x;
    acc0 = fmaf(dt_nvfp4_dot16_u4(wA0.z, wA0.w, xa2, xa3), scA0.y, acc0);
    acc0 = fmaf(dt_nvfp4_dot16_u4(wB0.x, wB0.y, xb0, xb1), scB0.x, acc0);
    acc0 = fmaf(dt_nvfp4_dot16_u4(wB0.z, wB0.w, xb2, xb3), scB0.y, acc0);
    acc0 = dt_warp_sum(acc0);
    if (lane == 0) {
      const float v0 = acc0 * w_out;
      if constexpr (WriteLogits) logits_opt[r] = v0;
      if (dt_better(v0, r, best_v, best_i)) { best_v = v0; best_i = r; }
    }
  }

  if (lane == 0) { s_bv[warp] = best_v; s_bi[warp] = best_i; }
  __syncthreads();
  if (threadIdx.x == 0) {
    float   fv = s_bv[0];
    int32_t fi = s_bi[0];
    #pragma unroll
    for (int w = 1; w < 4; ++w) {
      if (dt_better(s_bv[w], s_bi[w], fv, fi)) { fv = s_bv[w]; fi = s_bi[w]; }
    }
    cta_val[bid] = fv;
    cta_idx[bid] = fi;
  }
  if constexpr (UsePDL) dt_pdl_trigger();
}

// ---- 3B: 1020-CTA 100%-Coalesced 16-Sector Q8_32 LM Head [V, 2048] + Fused Argmax (M=1, 0-ULP!) ----
template <bool WriteLogits, bool UsePDL>
__global__ void __launch_bounds__(128, 6)
k_dt_lm_head_q8_1020(
    const int8_t* __restrict__ Wq, const __half* __restrict__ Ws,
    const float* __restrict__ X_f32, float* __restrict__ logits_opt,
    float* __restrict__ cta_val, int32_t* __restrict__ cta_idx, int V) {
  __shared__ __align__(16) int32_t s_qx[512];
  __shared__ float   s_xsc[64];
  __shared__ float   s_bv[4];
  __shared__ int32_t s_bi[4];

  const int bid  = static_cast<int>(blockIdx.x);
  const int gdim = static_cast<int>(gridDim.x);
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;

  const int base_r = V / gdim;
  const int rem_r  = V % gdim;
  const int r0     = bid * base_r + min(bid, rem_r);
  const int r_end  = r0 + base_r + (bid < rem_r ? 1 : 0);

  const int4* W_i4 = reinterpret_cast<const int4*>(Wq);

  // Pre-PDL 100%-coalesced 16-sector weight prefetch (128 sectors/row instead of 256 sectors/row!)
  const int first_r = r0 + warp;
  int4 w0 = make_int4(0,0,0,0), w1 = make_int4(0,0,0,0), w2 = make_int4(0,0,0,0), w3 = make_int4(0,0,0,0);
  __half s0 = __float2half_rn(0.0f), s1 = __float2half_rn(0.0f);
  if (first_r < r_end) {
    const int4*   wp = W_i4 + static_cast<size_t>(first_r) * 128;
    const __half* sp = Ws   + static_cast<size_t>(first_r) * 64;
    w0 = dt_ldl2pf_i4(wp + lane);
    w1 = dt_ldl2pf_i4(wp + 32 + lane);
    w2 = dt_ldl2pf_i4(wp + 64 + lane);
    w3 = dt_ldl2pf_i4(wp + 96 + lane);
    s0 = __ldg(sp + lane);
    s1 = __ldg(sp + 32 + lane);
  }
  if constexpr (UsePDL) dt_pdl_wait();

  // 16-subwarp float4 X_f32 quant into SMEM (4x fewer LDGs & iterations than 4-warp scalar!)
  {
    const int sub_id = threadIdx.x >> 3;  // 0..15
    const int slane  = threadIdx.x & 7;   // 0..7
    const float4* X4 = reinterpret_cast<const float4*>(X_f32);
    #pragma unroll
    for (int b = sub_id; b < 64; b += 16) {
      const float4 v = dt_ldca_f4(X4 + b * 8 + slane);
      float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
      am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
      am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
      am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
      const float sc  = am * (1.0f / 127.0f);
      const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
      const uint32_t q0 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v.x * inv)))) & 0xFFu;
      const uint32_t q1 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v.y * inv)))) & 0xFFu;
      const uint32_t q2 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v.z * inv)))) & 0xFFu;
      const uint32_t q3 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v.w * inv)))) & 0xFFu;
      s_qx[b * 8 + slane] = static_cast<int32_t>(q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
      if (slane == 0) s_xsc[b] = sc;
    }
  }
  __syncthreads();

  // Bank-conflict-free contiguous 128-bit SMEM activation loads!
  const int4* s_qi4 = reinterpret_cast<const int4*>(s_qx);
  const int4 x0 = s_qi4[lane];
  const int4 x1 = s_qi4[32 + lane];
  const int4 x2 = s_qi4[64 + lane];
  const int4 x3 = s_qi4[96 + lane];
  const float xs0 = s_xsc[lane];
  const float xs1 = s_xsc[32 + lane];

  float   best_v = -FLT_MAX;
  int32_t best_i = 0x7fffffff;

  for (int r = first_r; r < r_end; r += 4) {
    const int rn = r + 4;
    int4 w0_n, w1_n, w2_n, w3_n;
    __half s0_n, s1_n;
    if (rn < r_end) {
      const int4*   wp = W_i4 + static_cast<size_t>(rn) * 128;
      const __half* sp = Ws   + static_cast<size_t>(rn) * 64;
      w0_n = dt_ldl2pf_i4(wp + lane);
      w1_n = dt_ldl2pf_i4(wp + 32 + lane);
      w2_n = dt_ldl2pf_i4(wp + 64 + lane);
      w3_n = dt_ldl2pf_i4(wp + 96 + lane);
      s0_n = __ldg(sp + lane);
      s1_n = __ldg(sp + 32 + lane);
    }
    const int d0 = dt_dp4a_32_coalesced_warp(w0, w1, x0, x1, lane);
    const int d1 = dt_dp4a_32_coalesced_warp(w2, w3, x2, x3, lane);
    float acc = static_cast<float>(d0) * (__half2float(s0) * xs0);
    acc = fmaf(static_cast<float>(d1), __half2float(s1) * xs1, acc);
    acc = dt_warp_sum(acc);
    if (lane == 0) {
      if constexpr (WriteLogits) logits_opt[r] = acc;
      if (dt_better(acc, r, best_v, best_i)) { best_v = acc; best_i = r; }
    }
    if (rn < r_end) { w0 = w0_n; w1 = w1_n; w2 = w2_n; w3 = w3_n; s0 = s0_n; s1 = s1_n; }
  }

  if (lane == 0) { s_bv[warp] = best_v; s_bi[warp] = best_i; }
  __syncthreads();
  if constexpr (UsePDL) dt_pdl_trigger();
  if (threadIdx.x == 0) {
    float   fv = s_bv[0];
    int32_t fi = s_bi[0];
    #pragma unroll
    for (int w = 1; w < 4; ++w) {
      if (dt_better(s_bv[w], s_bi[w], fv, fi)) { fv = s_bv[w]; fi = s_bi[w]; }
    }
    cta_val[bid] = fv;
    cta_idx[bid] = fi;
  }
}

// ---- 3C: 1020-CTA LNORD K=8 LM Head [V, 2048] + Fused Argmax (already 1,486 GB/s!) ----
template <bool WriteLogits, bool UsePDL>
__global__ void __launch_bounds__(128, 6)
k_dt_lm_head_lnord_k8_1020(
    const uint4* __restrict__ lno, const uint16_t* __restrict__ lut8,
    const float* __restrict__ tau, const int8_t* __restrict__ qx,
    const float* __restrict__ alpha, float* __restrict__ logits_opt,
    float* __restrict__ cta_val, int32_t* __restrict__ cta_idx, int V) {
  constexpr int K_BITS = 8;
  constexpr int NU  = 4;
  constexpr int T_C = 4;
  constexpr int TS  = 12;
  constexpr unsigned PM = (1u << 16) - 1u;
  constexpr unsigned TM = (1u << 4) - 1u;

  __shared__ __align__(16) uint16_t s_lut[4096];
  __shared__ __align__(16) uint4    s_qx[128];
  __shared__ float   s_al[4];
  __shared__ float   s_bv[4];
  __shared__ int32_t s_bi[4];

  const int bid  = static_cast<int>(blockIdx.x);
  const int gdim = static_cast<int>(gridDim.x);
  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gi   = lane >> 2;
  const int tig  = lane & 3;
  const int src  = (lane & ~3) | ((tig + 3) & 3);

  const int ntiles = V >> 4;
  const int base_t = ntiles / gdim;
  const int rem_t  = ntiles % gdim;
  const int t0     = bid * base_t + min(bid, rem_t);
  const int t_end  = t0 + base_t + (bid < rem_t ? 1 : 0);

  for (int i = tid; i < 512; i += 128) {
    reinterpret_cast<uint4*>(s_lut)[i] = __ldg(reinterpret_cast<const uint4*>(lut8) + i);
  }
  if constexpr (UsePDL) dt_pdl_wait();

  s_qx[tid] = dt_ldca_u4(reinterpret_cast<const uint4*>(qx) + tid);
  if (tid < 4) s_al[tid] = dt_ldca_f32(alpha + tid);
  __syncthreads();

  auto pair_a = [&](unsigned p, unsigned q) -> unsigned {
    const unsigned W = q | (p << T_C);
    return static_cast<unsigned>(s_lut[W & 0xFFFu]) |
           (static_cast<unsigned>(s_lut[(W >> K_BITS) & 0xFFFu]) << 16);
  };

  float   best_v = -FLT_MAX;
  int32_t best_i = 0x7fffffff;

  const int first_tile = t0 + warp;
  uint4 nx[NU];
  if (first_tile < t_end) {
    const uint4* sp0 = lno + static_cast<size_t>(first_tile) * 8 * NU * 32 + lane;
    #pragma unroll
    for (int u = 0; u < NU; ++u) nx[u] = dt_ldl2pf_u4(sp0 + 32 * u);
  }

  for (int tile = first_tile; tile < t_end; tile += 4) {
    const int tile_nxt = tile + 4;
    const uint4* sp = lno + static_cast<size_t>(tile) * 8 * NU * 32 + lane;
    float pacc0 = 0.0f, pacc2 = 0.0f;
    int d[4] = {0, 0, 0, 0};
#if !Q4_HAS_SM80
    DtLnoAcc<false> lacc;
    lacc.reset();
#endif

    #pragma unroll 2
    for (int bi = 0; bi < 8; ++bi) {
      const int g   = bi >> 1;
      const int blk = bi & 1;
      unsigned w[4 * NU];
      #pragma unroll
      for (int u = 0; u < NU; ++u) {
        w[4 * u + 0] = nx[u].x; w[4 * u + 1] = nx[u].y;
        w[4 * u + 2] = nx[u].z; w[4 * u + 3] = nx[u].w;
      }
      if (bi < 7) {
        const uint4* sp_n = sp + static_cast<size_t>(bi + 1) * (NU * 32);
        #pragma unroll
        for (int u = 0; u < NU; ++u) nx[u] = dt_ldl2pf_u4(sp_n + 32 * u);
      } else if (tile_nxt < t_end) {
        const uint4* sp_n = lno + static_cast<size_t>(tile_nxt) * 8 * NU * 32 + lane;
        #pragma unroll
        for (int u = 0; u < NU; ++u) nx[u] = dt_ldl2pf_u4(sp_n + 32 * u);
      }

      const uint4* xp = (gi == 0) ? (s_qx + g * 32 + blk * 16 + 4 * tig) : nullptr;
      uint4 xb = make_uint4(0u, 0u, 0u, 0u);
      const unsigned carry_e = (w[7] >> 28) | ((w[15] >> 28) << 4);
      const unsigned nbv = __shfl_sync(0xffffffffu, carry_e, src);
      unsigned q0 = tig ? (nbv & TM) : 0u;
      unsigned q1 = tig ? (nbv >> T_C) : 0u;

      #pragma unroll
      for (int m = 0; m < 8; ++m) {
        const unsigned f0  = dt_lno_field<K_BITS>(w, m);
        const unsigned f1  = dt_lno_field<K_BITS>(w + K_BITS, m);
        const unsigned p10 = f0 & PM, p20 = f0 >> 16;
        const unsigned p11 = f1 & PM, p21 = f1 >> 16;
        unsigned A[4];
        A[0] = pair_a(p10, q0);
        A[2] = pair_a(p20, p10 >> TS);
        A[1] = pair_a(p11, q1);
        A[3] = pair_a(p21, p11 >> TS);
        q0 = p20 >> TS; q1 = p21 >> TS;

        if ((m & 1) == 0) xb = xp ? xp[m >> 1] : make_uint4(0u, 0u, 0u, 0u);
        const uint2 bv = (m & 1) ? make_uint2(xb.z, xb.w) : make_uint2(xb.x, xb.y);
#if Q4_HAS_SM80
        dt_lno_mma_s8<true>(d, A, bv);
#else
        lacc.step(A, bv, tig, 1);
#endif
      }

      if (blk == 1) {
#if !Q4_HAS_SM80
        lacc.finalize(d, tig);
        lacc.reset();
#endif
        if (tig == 0) {
          const float a0 = s_al[g];
          pacc0 = __fadd_rn(pacc0, __fmul_rn(a0, static_cast<float>(d[0])));
          pacc2 = __fadd_rn(pacc2, __fmul_rn(a0, static_cast<float>(d[2])));
        }
        d[0] = d[1] = d[2] = d[3] = 0;
      }
    }

    if (tig == 0) {
      const int n0 = tile * 16 + gi;
      const int n1 = n0 + 8;
      const float v0 = __fmul_rn(pacc0, __ldg(tau + n0));
      const float v1 = __fmul_rn(pacc2, __ldg(tau + n1));
      if constexpr (WriteLogits) { logits_opt[n0] = v0; logits_opt[n1] = v1; }
      if (dt_better(v0, n0, best_v, best_i)) { best_v = v0; best_i = n0; }
      if (dt_better(v1, n1, best_v, best_i)) { best_v = v1; best_i = n1; }
    }
  }

  #pragma unroll
  for (int o = 16; o >= 4; o >>= 1) {
    const float   ov = __shfl_xor_sync(0xffffffffu, best_v, o);
    const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, o);
    if (dt_better(ov, oi, best_v, best_i)) { best_v = ov; best_i = oi; }
  }
  if (lane == 0) { s_bv[warp] = best_v; s_bi[warp] = best_i; }
  __syncthreads();
  if (tid == 0) {
    float   fv = s_bv[0];
    int32_t fi = s_bi[0];
    #pragma unroll
    for (int w = 1; w < 4; ++w) {
      if (dt_better(s_bv[w], s_bi[w], fv, fi)) { fv = s_bv[w]; fi = s_bi[w]; }
    }
    cta_val[bid] = fv;
    cta_idx[bid] = fi;
  }
  if constexpr (UsePDL) dt_pdl_trigger();
}

// ---- 3D: 1020-CTA M=2..8 LNORD K=8 LM Head [V, 2048] + Fused Per-Token Argmax (1x weight read!) ----
__global__ void __launch_bounds__(128, Q4_HAS_SM80 ? 6 : 4)
k_dt_lm_head_lnord_k8_m8_1020(
    const uint4* __restrict__ lno, const uint16_t* __restrict__ lut8,
    const float* __restrict__ tau, const int8_t* qx, const float* alpha,
    float* __restrict__ logits_8_opt,
    float* __restrict__ cta_val, int32_t* __restrict__ cta_idx, int V, int T) {
  constexpr int K_BITS = 8;
  constexpr int NU  = 4;
  constexpr int T_C = 4;
  constexpr int TS  = 12;
  constexpr unsigned PM = (1u << 16) - 1u;
  constexpr unsigned TM = (1u << 4) - 1u;

  __shared__ __align__(16) uint16_t s_lut[4096];
  __shared__ float   s_al[8][4];
  __shared__ float   s_bv[4][8];
  __shared__ int32_t s_bi[4][8];

  const int bid  = static_cast<int>(blockIdx.x);
  const int gdim = static_cast<int>(gridDim.x);
  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gi   = lane >> 2;
  const int tig  = lane & 3;
  const int c0   = 2 * tig;
  const int c1   = c0 + 1;
  const int src  = (lane & ~3) | ((tig + 3) & 3);

  const int ntiles = V >> 4;
  const int base_t = ntiles / gdim;
  const int rem_t  = ntiles % gdim;
  const int t0     = bid * base_t + min(bid, rem_t);
  const int t_end  = t0 + base_t + (bid < rem_t ? 1 : 0);

  for (int i = tid; i < 512; i += 128) {
    reinterpret_cast<uint4*>(s_lut)[i] = __ldg(reinterpret_cast<const uint4*>(lut8) + i);
  }
  if (tid < 32) {
    const int tt = tid >> 2;
    const int gg = tid & 3;
    s_al[tt][gg] = (tt < T) ? dt_ldca_f32(alpha + tt * 4 + gg) : 0.0f;
  }
  __syncthreads();

  auto pair_a = [&](unsigned p, unsigned q) -> unsigned {
    const unsigned W = q | (p << T_C);
    return static_cast<unsigned>(s_lut[W & 0xFFFu]) |
           (static_cast<unsigned>(s_lut[(W >> K_BITS) & 0xFFFu]) << 16);
  };

  float   bv0 = -FLT_MAX, bv1 = -FLT_MAX;
  int32_t bi0 = 0x7fffffff, bi1 = 0x7fffffff;

  const int first_tile = t0 + warp;
  uint4 nx[NU];
  if (first_tile < t_end) {
    const uint4* sp0 = lno + static_cast<size_t>(first_tile) * 8 * NU * 32 + lane;
    #pragma unroll
    for (int u = 0; u < NU; ++u) nx[u] = dt_ldl2pf_u4(sp0 + 32 * u);
  }

  for (int tile = first_tile; tile < t_end; tile += 4) {
    const int tile_nxt = tile + 4;
    const uint4* sp = lno + static_cast<size_t>(tile) * 8 * NU * 32 + lane;
    float pacc0 = 0.0f, pacc1 = 0.0f, pacc2 = 0.0f, pacc3 = 0.0f;
    int d[4] = {0, 0, 0, 0};
#if !Q4_HAS_SM80
    DtLnoAcc<true> lacc;
    lacc.reset();
#endif

    #pragma unroll 1
    for (int bi = 0; bi < 8; ++bi) {
      const int g   = bi >> 1;
      const int blk = bi & 1;
      unsigned w[4 * NU];
      #pragma unroll
      for (int u = 0; u < NU; ++u) {
        w[4 * u + 0] = nx[u].x; w[4 * u + 1] = nx[u].y;
        w[4 * u + 2] = nx[u].z; w[4 * u + 3] = nx[u].w;
      }
      if (bi < 7) {
        const uint4* sp_n = sp + static_cast<size_t>(bi + 1) * (NU * 32);
        #pragma unroll
        for (int u = 0; u < NU; ++u) nx[u] = dt_ldl2pf_u4(sp_n + 32 * u);
      } else if (tile_nxt < t_end) {
        const uint4* sp_n = lno + static_cast<size_t>(tile_nxt) * 8 * NU * 32 + lane;
        #pragma unroll
        for (int u = 0; u < NU; ++u) nx[u] = dt_ldl2pf_u4(sp_n + 32 * u);
      }

      const uint4* xp = (gi < T) ? reinterpret_cast<const uint4*>(
          qx + static_cast<size_t>(gi) * 2048 + g * 512 + blk * 256 + 64 * tig) : nullptr;
      uint4 xb = make_uint4(0u, 0u, 0u, 0u);
      const unsigned carry_e = (w[7] >> 28) | ((w[15] >> 28) << 4);
      const unsigned nbv = __shfl_sync(0xffffffffu, carry_e, src);
      unsigned q0 = tig ? (nbv & TM) : 0u;
      unsigned q1 = tig ? (nbv >> T_C) : 0u;

      #pragma unroll
      for (int m = 0; m < 8; ++m) {
        const unsigned f0  = dt_lno_field<K_BITS>(w, m);
        const unsigned f1  = dt_lno_field<K_BITS>(w + K_BITS, m);
        const unsigned p10 = f0 & PM, p20 = f0 >> 16;
        const unsigned p11 = f1 & PM, p21 = f1 >> 16;
        unsigned A[4];
        A[0] = pair_a(p10, q0);
        A[2] = pair_a(p20, p10 >> TS);
        A[1] = pair_a(p11, q1);
        A[3] = pair_a(p21, p11 >> TS);
        q0 = p20 >> TS; q1 = p21 >> TS;

        if ((m & 1) == 0) xb = xp ? dt_ldca_u4(xp + (m >> 1)) : make_uint4(0u, 0u, 0u, 0u);
        const uint2 bv = (m & 1) ? make_uint2(xb.z, xb.w) : make_uint2(xb.x, xb.y);
#if Q4_HAS_SM80
        dt_lno_mma_s8<false>(d, A, bv);
#else
        lacc.step(A, bv, tig, T);
#endif
      }

      if (blk == 1) {
#if !Q4_HAS_SM80
        lacc.finalize(d, tig);
        lacc.reset();
#endif
        const float a0 = s_al[c0][g];
        const float a1 = s_al[c1][g];
        pacc0 = __fadd_rn(pacc0, __fmul_rn(a0, static_cast<float>(d[0])));
        pacc1 = __fadd_rn(pacc1, __fmul_rn(a1, static_cast<float>(d[1])));
        pacc2 = __fadd_rn(pacc2, __fmul_rn(a0, static_cast<float>(d[2])));
        pacc3 = __fadd_rn(pacc3, __fmul_rn(a1, static_cast<float>(d[3])));
        d[0] = d[1] = d[2] = d[3] = 0;
      }
    }

    const int n0 = tile * 16 + gi;
    const int n1 = n0 + 8;
    const float s0 = __ldg(tau + n0);
    const float s1 = __ldg(tau + n1);
    if (c0 < T) {
      const float v0 = __fmul_rn(pacc0, s0);
      const float v1 = __fmul_rn(pacc2, s1);
      if (logits_8_opt) {
        logits_8_opt[static_cast<size_t>(c0) * V + n0] = v0;
        logits_8_opt[static_cast<size_t>(c0) * V + n1] = v1;
      }
      if (dt_better(v0, n0, bv0, bi0)) { bv0 = v0; bi0 = n0; }
      if (dt_better(v1, n1, bv0, bi0)) { bv0 = v1; bi0 = n1; }
    }
    if (c1 < T) {
      const float v0 = __fmul_rn(pacc1, s0);
      const float v1 = __fmul_rn(pacc3, s1);
      if (logits_8_opt) {
        logits_8_opt[static_cast<size_t>(c1) * V + n0] = v0;
        logits_8_opt[static_cast<size_t>(c1) * V + n1] = v1;
      }
      if (dt_better(v0, n0, bv1, bi1)) { bv1 = v0; bi1 = n0; }
      if (dt_better(v1, n1, bv1, bi1)) { bv1 = v1; bi1 = n1; }
    }
  }

  #pragma unroll
  for (int o = 16; o >= 4; o >>= 1) {
    const float   ov0 = __shfl_xor_sync(0xffffffffu, bv0, o);
    const int32_t oi0 = __shfl_xor_sync(0xffffffffu, bi0, o);
    if (dt_better(ov0, oi0, bv0, bi0)) { bv0 = ov0; bi0 = oi0; }
    const float   ov1 = __shfl_xor_sync(0xffffffffu, bv1, o);
    const int32_t oi1 = __shfl_xor_sync(0xffffffffu, bi1, o);
    if (dt_better(ov1, oi1, bv1, bi1)) { bv1 = ov1; bi1 = oi1; }
  }
  if (gi == 0) {
    s_bv[warp][c0] = bv0; s_bi[warp][c0] = bi0;
    s_bv[warp][c1] = bv1; s_bi[warp][c1] = bi1;
  }
  __syncthreads();
  if (tid < T) {
    float   fv = s_bv[0][tid];
    int32_t fi = s_bi[0][tid];
    #pragma unroll
    for (int w = 1; w < 4; ++w) {
      if (dt_better(s_bv[w][tid], s_bi[w][tid], fv, fi)) { fv = s_bv[w][tid]; fi = s_bi[w][tid]; }
    }
    cta_val[static_cast<size_t>(tid) * gdim + bid] = fv;
    cta_idx[static_cast<size_t>(tid) * gdim + bid] = fi;
  }
}

__global__ void __launch_bounds__(256)
k_dt_lm_argmax_stage2_m8(
    const float* cta_val, const int32_t* cta_idx,
    int n_ctas, int32_t* __restrict__ out_tokens) {
  __shared__ float   s_v[8];
  __shared__ int32_t s_i[8];
  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int t    = blockIdx.y;

  const float* cv = cta_val + static_cast<size_t>(t) * n_ctas;
  const int32_t* ci = cta_idx + static_cast<size_t>(t) * n_ctas;
  float   bv = -FLT_MAX;
  int32_t bi = 0x7fffffff;
  for (int i = tid; i < n_ctas; i += 256) {
    const float   v = dt_ldca_f32(cv + i);
    const int32_t idx = dt_ldca_i32(ci + i);
    if (dt_better(v, idx, bv, bi)) { bv = v; bi = idx; }
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float   ov = __shfl_xor_sync(0xffffffffu, bv, o);
    const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
    if (dt_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
  }
  if (lane == 0) { s_v[warp] = bv; s_i[warp] = bi; }
  __syncthreads();
  if (tid == 0) {
    float   fv = s_v[0];
    int32_t fi = s_i[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) {
      if (dt_better(s_v[w], s_i[w], fv, fi)) { fv = s_v[w]; fi = s_i[w]; }
    }
    out_tokens[t] = (fi == 0x7fffffff) ? 0 : fi;
  }
}

#if defined(YSKN_HIP_RDNA4)
// ============================================================================
// 2-Bit Lloyd-Max LM Head Screening for RDNA 4 (gfx1201)
// Idea & fdot2 2-bit packing / ballot-bitonic pick adapted from TensorFold
// head_screen.hpp (Apache-2.0). Packs directly from YASAKANI DT_Q8_32 weights
// at load time (128.8 MiB for V=248320, K=2048), streams 2.125 bpw to select
// top-kHot 128-row blocks, then runs 0-ULP exact Q8_32 DP4A rescore.
// ============================================================================

typedef _Float16 dt_hs_h2_t __attribute__((ext_vector_type(2)));
typedef const __attribute__((address_space(4))) uint32_t* dt_hs_cu32p;

__global__ void __launch_bounds__(128, 4)
k_dt_head_screen_pack_q8_hip(
    const int8_t* __restrict__ Wq, const __half* __restrict__ Ws,
    uint4* __restrict__ codes, __half* __restrict__ scales,
    int V, int N_pad) {
  const int j = static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x);
  const int g = static_cast<int>(blockIdx.y);  // 0..15 (128 weights = 4 Q8_32 blocks)
  if (j >= N_pad) return;
  if (j >= V) {
    scales[static_cast<size_t>(g) * N_pad + j] = __float2half_rn(0.0f);
    codes[static_cast<size_t>(2 * g + 0) * N_pad + j] = make_uint4(0u, 0u, 0u, 0u);
    codes[static_cast<size_t>(2 * g + 1) * N_pad + j] = make_uint4(0u, 0u, 0u, 0u);
    return;
  }

  const int4* wp = reinterpret_cast<const int4*>(Wq) + static_cast<size_t>(j) * 128 + g * 8;
  const __half* sp = Ws + static_cast<size_t>(j) * 64 + g * 4;
  int32_t wq_reg[32];
  float ws_reg[4];
  #pragma unroll
  for (int bi = 0; bi < 4; ++bi) {
    ws_reg[bi] = __half2float(sp[bi]);
    const int4 v0 = wp[bi * 2 + 0];
    const int4 v1 = wp[bi * 2 + 1];
    wq_reg[bi * 8 + 0] = v0.x; wq_reg[bi * 8 + 1] = v0.y;
    wq_reg[bi * 8 + 2] = v0.z; wq_reg[bi * 8 + 3] = v0.w;
    wq_reg[bi * 8 + 4] = v1.x; wq_reg[bi * 8 + 5] = v1.y;
    wq_reg[bi * 8 + 6] = v1.z; wq_reg[bi * 8 + 7] = v1.w;
  }

  float ss = 0.0f;
  #pragma unroll
  for (int bi = 0; bi < 4; ++bi) {
    const float sc = ws_reg[bi];
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
      const uint32_t pk = static_cast<uint32_t>(wq_reg[bi * 8 + w]);
      #pragma unroll
      for (int m = 0; m < 4; ++m) {
        const float v = static_cast<float>(static_cast<int8_t>(pk >> (m * 8))) * sc;
        ss = fmaf(v, v, ss);
      }
    }
  }

  float s = 0.9957f * sqrtf(ss * (1.0f / 128.0f));
  for (int it = 0; it < 4 && s > 0.0f; ++it) {
    const float inv = 1.0f / s;
    float num = 0.0f, den = 0.0f;
    #pragma unroll
    for (int bi = 0; bi < 4; ++bi) {
      const float sc = ws_reg[bi];
      #pragma unroll
      for (int w = 0; w < 8; ++w) {
        const uint32_t pk = static_cast<uint32_t>(wq_reg[bi * 8 + w]);
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
          const float v = static_cast<float>(static_cast<int8_t>(pk >> (m * 8))) * sc;
          const float l = fminf(fmaxf(rintf(v * inv + 1.5f), 0.0f), 3.0f) - 1.5f;
          num = fmaf(v, l, num);
          den = fmaf(l, l, den);
        }
      }
    }
    if (!(num > 0.0f) || !(den > 0.0f)) break;
    s = num / den;
  }

  const __half sh = __float2half_rn(s);
  const float sq = __half2float(sh);
  scales[static_cast<size_t>(g) * N_pad + j] = sh;
  const float inv = (sq > 0.0f) ? (1.0f / sq) : 0.0f;

  #pragma unroll
  for (int h = 0; h < 2; ++h) {
    uint32_t word[4] = {0u, 0u, 0u, 0u};
    #pragma unroll
    for (int i = 0; i < 64; ++i) {
      const int bi = h * 2 + (i >> 5);
      const uint32_t pk = static_cast<uint32_t>(wq_reg[bi * 8 + ((i & 31) >> 2)]);
      const float v = static_cast<float>(static_cast<int8_t>(pk >> ((i & 3) * 8))) * ws_reg[bi];
      const uint32_t c = static_cast<uint32_t>(fminf(fmaxf(rintf(v * inv + 1.5f), 0.0f), 3.0f));
      const int r = i & 15;
      word[i >> 4] |= c << (2 * (r >> 1) + 16 * (r & 1));
    }
    codes[static_cast<size_t>(2 * g + h) * N_pad + j] = make_uint4(word[0], word[1], word[2], word[3]);
  }
}

// Single-pass prep per row: 0-ULP Q8_32 quant (qx, xsc) + range-safe normalized FP16 (xh, gsum).
__global__ void __launch_bounds__(256, 4)
k_dt_head_screen_prep_hip(
    const float* __restrict__ X_f32,
    __half* __restrict__ xh_out,
    float* __restrict__ gsum_out,
    int32_t* __restrict__ qx_out,
    float* __restrict__ xsc_out) {
  __shared__ float s_wmax[8];
  const int row   = static_cast<int>(blockIdx.x);
  const int tid   = static_cast<int>(threadIdx.x);
  const int warp  = tid >> 5;   // 0..7 -> exact K-groups g=warp and g=8+warp
  const int lane  = tid & 31;
  const int sub   = tid >> 3;   // 0..31 -> Q8_32 blocks b0=sub, b1=32+sub
  const int slane = tid & 7;

  const float4* X4 = reinterpret_cast<const float4*>(X_f32 + static_cast<size_t>(row) * 2048);
  const float4 v0 = dt_ldca_f4(X4 + sub * 8 + slane);
  const float4 v1 = dt_ldca_f4(X4 + (sub + 32) * 8 + slane);

  // 0-ULP identical Q8_32 activation quant for Stage 3 exact rescore
  auto quant_blk = [&](float4 v, int b) -> float {
    float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    const float sc  = am * (1.0f / 127.0f);
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    const uint32_t q0 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v.x * inv)))) & 0xFFu;
    const uint32_t q1 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v.y * inv)))) & 0xFFu;
    const uint32_t q2 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v.z * inv)))) & 0xFFu;
    const uint32_t q3 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(v.w * inv)))) & 0xFFu;
    qx_out[static_cast<size_t>(row) * 512 + b * 8 + slane] =
        static_cast<int32_t>(q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
    if (slane == 0) xsc_out[static_cast<size_t>(row) * 64 + b] = sc;
    return am;
  };
  const float am0 = quant_blk(v0, sub);
  const float am1 = quant_blk(v1, sub + 32);

  float wmax = dt_warp_max(fmaxf(am0, am1));
  if (lane == 0) s_wmax[warp] = wmax;
  __syncthreads();
  float rmax = s_wmax[0];
  #pragma unroll
  for (int w = 1; w < 8; ++w) rmax = fmaxf(rmax, s_wmax[w]);
  const float norm = (rmax > 0.0f) ? (16.0f / rmax) : 0.0f;

  uint2* xh_u2 = reinterpret_cast<uint2*>(xh_out + static_cast<size_t>(row) * 2048);
  auto store_xh_gsum = [&](float4 v, int b, int g) {
    const __half2 h0 = __floats2half2_rn(v.x * norm, v.y * norm);
    const __half2 h1 = __floats2half2_rn(v.z * norm, v.w * norm);
    uint32_t u0, u1;
    memcpy(&u0, &h0, 4);
    memcpy(&u1, &h1, 4);
    xh_u2[b * 8 + slane] = make_uint2(u0, u1);
    const float2 f0 = __half22float2(h0);
    const float2 f1 = __half22float2(h1);
    const float gs = dt_warp_sum((f0.x + f0.y) + (f1.x + f1.y));
    if (lane == 0) gsum_out[static_cast<size_t>(row) * 16 + g] = gs;
  };
  store_xh_gsum(v0, sub, warp);
  store_xh_gsum(v1, sub + 32, warp + 8);
}

// Stage 1: Stream 2.125 bpw codes + FP16 scales with 512B-burst NT loads & scalar-cached xh -> bmax[nb].
__global__ void __launch_bounds__(128, 8)
k_dt_head_screen_m1_hip(
    const __half* __restrict__ xh,
    const float* __restrict__ gsum,
    const uint4* __restrict__ codes,
    const __half* __restrict__ scales,
    float* __restrict__ bmax,
    int V, int N_pad) {
  __shared__ float s_wmax[4];
  const int tid  = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int j    = static_cast<int>(blockIdx.x) * 128 + tid;

  const uint16_t* xh_u16 = reinterpret_cast<const uint16_t*>(xh);
  const uint4* col       = codes + j;
  const uint16_t* sc_u16 = reinterpret_cast<const uint16_t*>(scales) + j;

  uint4 ring[2][2];
  uint16_t sring[2];
  #pragma unroll
  for (int p = 0; p < 2; ++p) {
    ring[p][0] = dt_nt_u4_ab_hip(col + static_cast<size_t>(2 * p + 0) * N_pad);
    ring[p][1] = dt_nt_u4_ab_hip(col + static_cast<size_t>(2 * p + 1) * N_pad);
    sring[p]   = __builtin_nontemporal_load(sc_u16 + static_cast<size_t>(p) * N_pad);
  }

  float out = 0.0f;
  for (int g0 = 0; g0 < 16; g0 += 2) {
    #pragma unroll
    for (int pp = 0; pp < 2; ++pp) {
      const int g = g0 + pp;
      const uint4 c0 = ring[pp][0];
      const uint4 c1 = ring[pp][1];
      const float s  = __half2float(__ushort_as_half(sring[pp]));
      if (g + 2 < 16) {
        ring[pp][0] = dt_nt_u4_ab_hip(col + static_cast<size_t>(2 * (g + 2) + 0) * N_pad);
        ring[pp][1] = dt_nt_u4_ab_hip(col + static_cast<size_t>(2 * (g + 2) + 1) * N_pad);
        sring[pp]   = __builtin_nontemporal_load(sc_u16 + static_cast<size_t>(g + 2) * N_pad);
      }
      float acc = 0.0f;
      auto dot_u4 = [&](uint4 cw, int k_base) {
        const uint32_t words[4] = {cw.x, cw.y, cw.z, cw.w};
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
          const dt_hs_cu32p xr = (dt_hs_cu32p)(xh_u16 + k_base + q * 16);
          const uint32_t wq = words[q];
          #pragma unroll
          for (int p = 0; p < 8; ++p) {
            const uint32_t hb = ((wq >> (2 * p)) & 0x00030003u) | 0x64006400u;
            acc = __builtin_amdgcn_fdot2(__builtin_bit_cast(dt_hs_h2_t, hb),
                                         __builtin_bit_cast(dt_hs_h2_t, xr[p]), acc, false);
          }
        }
      };
      dot_u4(c0, g * 128);
      dot_u4(c1, g * 128 + 64);
      out = fmaf(s, acc - 1025.5f * gsum[g], out);
    }
  }
  if (j >= V) out = -FLT_MAX;

  out = dt_warp_max(out);
  if (lane == 0) s_wmax[warp] = out;
  __syncthreads();
  if (tid == 0) {
    bmax[blockIdx.x] = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
  }
}

__device__ __forceinline__ uint32_t dt_hs_ord(float v) {
  const uint32_t raw = __float_as_uint(v);
  if ((raw & 0x7f800000u) == 0x7f800000u && (raw & 0x007fffffu) != 0u) return 0x007fffffu;
  const uint32_t u = ((raw & 0x7fffffffu) == 0u) ? 0u : raw;
  return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__device__ __forceinline__ void dt_hs_shfl_swap(uint32_t& k, int& i, int mask, bool desc) {
  const uint32_t ok = __shfl_xor_sync(0xffffffffu, k, mask);
  const int oi      = __shfl_xor_sync(0xffffffffu, i, mask);
  const bool me_gt  = (k > ok) || (k == ok && i < oi);
  const bool hi     = (threadIdx.x & mask) != 0;
  if ((desc ? !hi : hi) ? !me_gt : me_gt) { k = ok; i = oi; }
}

__device__ __forceinline__ void dt_hs_sort32(uint32_t& k, int& i, bool desc) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  #pragma unroll
  for (int sz = 2; sz <= 32; sz <<= 1) {
    const bool dir = ((lane & sz) == 0) ? desc : !desc;
    #pragma unroll
    for (int st = sz >> 1; st > 0; st >>= 1) dt_hs_shfl_swap(k, i, st, dir);
  }
}

__device__ __forceinline__ void dt_hs_pair_swap(uint32_t& ka, int& ia, uint32_t& kb, int& ib, bool desc) {
  const bool a_gt = (ka > kb) || (ka == kb && ia < ib);
  if (desc ? !a_gt : a_gt) {
    const uint32_t tk = ka; ka = kb; kb = tk;
    const int ti = ia; ia = ib; ib = ti;
  }
}

__device__ __forceinline__ void dt_hs_sort64(uint32_t& k0, int& i0, uint32_t& k1, int& i1, bool desc) {
  dt_hs_sort32(k0, i0, desc);
  dt_hs_sort32(k1, i1, !desc);
  dt_hs_pair_swap(k0, i0, k1, i1, desc);
  #pragma unroll
  for (int st = 16; st > 0; st >>= 1) {
    dt_hs_shfl_swap(k0, i0, st, desc);
    dt_hs_shfl_swap(k1, i1, st, desc);
  }
}

__device__ __forceinline__ void dt_hs_sort128(uint32_t (&k)[4], int (&i)[4]) {
  dt_hs_sort64(k[0], i[0], k[1], i[1], true);
  dt_hs_sort64(k[2], i[2], k[3], i[3], false);
  dt_hs_pair_swap(k[0], i[0], k[2], i[2], true);
  dt_hs_pair_swap(k[1], i[1], k[3], i[3], true);
  dt_hs_pair_swap(k[0], i[0], k[1], i[1], true);
  dt_hs_pair_swap(k[2], i[2], k[3], i[3], true);
  #pragma unroll
  for (int st = 16; st > 0; st >>= 1) {
    dt_hs_shfl_swap(k[0], i[0], st, true);
    dt_hs_shfl_swap(k[1], i[1], st, true);
    dt_hs_shfl_swap(k[2], i[2], st, true);
    dt_hs_shfl_swap(k[3], i[3], st, true);
  }
}

// Stage 2: Pick top `hot` (<= 64) block indices out of `nb` (<= 2048) per row via 16-bin ballot + bitonic sort.
__global__ void __launch_bounds__(512)
k_dt_head_screen_pick_hip(
    const float* __restrict__ bmax, int32_t* __restrict__ list, int nb, int hot) {
  __shared__ uint32_t sm_lo[16];
  __shared__ uint32_t sm_hi[16];
  __shared__ uint16_t sm_cnt[16][16];
  __shared__ uint32_t cand_k[128];
  __shared__ int      cand_i[128];
  __shared__ uint32_t sh_meta[8];

  const int tid  = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int row  = static_cast<int>(blockIdx.x);
  const float* src = bmax + static_cast<size_t>(row) * nb;
  const uint32_t ninf_k = 0x007fffffu;

  uint32_t kv[4];
  int iv[4];
  uint32_t lmax = 0u, lmin = 0xffffffffu;
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int idx = tid + j * 512;
    iv[j] = idx;
    if (idx < nb) {
      const uint32_t k = dt_hs_ord(src[idx]);
      kv[j] = k;
      if (k > lmax) lmax = k;
      if (k < lmin) lmin = k;
    } else {
      kv[j] = ninf_k;
    }
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    lmax = max(lmax, __shfl_xor_sync(0xffffffffu, lmax, o));
    lmin = min(lmin, __shfl_xor_sync(0xffffffffu, lmin, o));
  }
  if (lane == 0) { sm_hi[wave] = lmax; sm_lo[wave] = lmin; }
  __syncthreads();
  if (wave == 0) {
    uint32_t gmax = (lane < 16) ? sm_hi[lane] : 0u;
    uint32_t gmin = (lane < 16) ? sm_lo[lane] : 0xffffffffu;
    #pragma unroll
    for (int o = 8; o > 0; o >>= 1) {
      gmax = max(gmax, __shfl_xor_sync(0xffffffffu, gmax, o));
      gmin = min(gmin, __shfl_xor_sync(0xffffffffu, gmin, o));
    }
    if (lane == 0) { sh_meta[0] = gmax; sh_meta[1] = gmin; }
  }
  __syncthreads();

  uint32_t hi = sh_meta[0], lo = sh_meta[1];
  int n_gt = 0;
  for (int iter = 0; iter < 8 && hi > lo; ++iter) {
    const uint32_t step = ((hi - lo) >> 4) + 1u;
    uint8_t my_b[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      my_b[j] = (iv[j] < nb && kv[j] >= lo && kv[j] <= hi)
                    ? static_cast<uint8_t>((hi - kv[j]) / step)
                    : 255u;
    }
    uint32_t b_cnt[16];
    #pragma unroll
    for (int b = 0; b < 16; ++b) {
      b_cnt[b] = __popc(__ballot_sync(0xffffffffu, my_b[0] == b)) +
                 __popc(__ballot_sync(0xffffffffu, my_b[1] == b)) +
                 __popc(__ballot_sync(0xffffffffu, my_b[2] == b)) +
                 __popc(__ballot_sync(0xffffffffu, my_b[3] == b));
    }
    if (lane < 16) sm_cnt[wave][lane] = static_cast<uint16_t>(b_cnt[lane]);
    __syncthreads();
    if (wave == 0) {
      int tot = 0;
      if (lane < 16) {
        #pragma unroll
        for (int w = 0; w < 16; ++w) tot += sm_cnt[w][lane];
      }
      int inc = tot;
      #pragma unroll
      for (int o = 1; o < 16; o <<= 1) {
        const int p = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) inc += p;
      }
      const int exc = inc - tot;
      const uint32_t ge = __ballot_sync(0xffffffffu, lane < 16 && inc >= (hot - n_gt));
      const int cut_b = ge ? (__ffs(ge) - 1) : 15;
      if (lane == cut_b) {
        sh_meta[2] = static_cast<uint32_t>(cut_b);
        sh_meta[3] = static_cast<uint32_t>(n_gt + exc);
        sh_meta[4] = static_cast<uint32_t>(n_gt + inc);
      }
    }
    __syncthreads();
    const uint32_t cut_b = sh_meta[2];
    const uint32_t new_hi = hi - cut_b * step;
    const uint32_t new_lo = (hi >= (cut_b + 1u) * step) ? (hi - (cut_b + 1u) * step + 1u) : 0u;
    const uint32_t clamped_lo = (new_lo > lo) ? new_lo : lo;
    if (static_cast<int>(sh_meta[4]) <= 128) {
      lo = clamped_lo;
      break;
    }
    n_gt = static_cast<int>(sh_meta[3]);
    hi = new_hi;
    lo = clamped_lo;
  }

  const uint32_t cut_k = lo;
  const uint32_t lmask = (1u << lane) - 1u;
  uint32_t gt_mask[4], eq_mask[4];
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    gt_mask[j] = __ballot_sync(0xffffffffu, iv[j] < nb && kv[j] > cut_k);
    eq_mask[j] = __ballot_sync(0xffffffffu, iv[j] < nb && kv[j] == cut_k);
  }
  if (lane == 0) {
    sm_hi[wave] = static_cast<uint32_t>(
        __popc(gt_mask[0]) + __popc(gt_mask[1]) + __popc(gt_mask[2]) + __popc(gt_mask[3]));
  }
  __syncthreads();
  if (wave == 0) {
    const int c = (lane < 16) ? static_cast<int>(sm_hi[lane]) : 0;
    int inc = c;
    #pragma unroll
    for (int o = 1; o < 16; o <<= 1) {
      const int p = __shfl_up_sync(0xffffffffu, inc, o);
      if (lane >= o) inc += p;
    }
    if (lane < 16) sm_lo[lane] = static_cast<uint32_t>(inc - c);
    if (lane == 15) sh_meta[5] = static_cast<uint32_t>(inc);
  }
  __syncthreads();
  const int total_gt = static_cast<int>(sh_meta[5]);
  {
    int base = static_cast<int>(sm_lo[wave]);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (iv[j] < nb && kv[j] > cut_k) {
        const int pos = base + __popc(gt_mask[j] & lmask);
        cand_k[pos] = kv[j];
        cand_i[pos] = iv[j];
      }
      base += __popc(gt_mask[j]);
    }
  }
  if (lane == 0) {
    sm_hi[wave] = static_cast<uint32_t>(
        __popc(eq_mask[0]) + __popc(eq_mask[1]) + __popc(eq_mask[2]) + __popc(eq_mask[3]));
  }
  __syncthreads();
  if (wave == 0) {
    const int c = (lane < 16) ? static_cast<int>(sm_hi[lane]) : 0;
    int inc = c;
    #pragma unroll
    for (int o = 1; o < 16; o <<= 1) {
      const int p = __shfl_up_sync(0xffffffffu, inc, o);
      if (lane >= o) inc += p;
    }
    if (lane < 16) sm_lo[lane] = static_cast<uint32_t>(inc - c);
    if (lane == 15) sh_meta[6] = static_cast<uint32_t>(inc);
  }
  __syncthreads();
  const int total = total_gt + static_cast<int>(sh_meta[6]);
  int n_cand = total;
  if (total <= 128) {
    int base = total_gt + static_cast<int>(sm_lo[wave]);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (iv[j] < nb && kv[j] == cut_k) {
        const int pos = base + __popc(eq_mask[j] & lmask);
        cand_k[pos] = kv[j];
        cand_i[pos] = iv[j];
      }
      base += __popc(eq_mask[j]);
    }
  } else {
    n_cand = hot;
    const int need_eq = hot - total_gt;
    if (cut_k == ninf_k) {
      if (tid < need_eq) {
        cand_k[total_gt + tid] = ninf_k;
        cand_i[total_gt + tid] = 0;
      }
    } else {
      int written = 0;
      for (int j = 0; j < 4 && written < need_eq; ++j) {
        if (lane == 0) sm_hi[wave] = static_cast<uint32_t>(__popc(eq_mask[j]));
        __syncthreads();
        if (wave == 0) {
          const int c = (lane < 16) ? static_cast<int>(sm_hi[lane]) : 0;
          int inc = c;
          #pragma unroll
          for (int o = 1; o < 16; o <<= 1) {
            const int p = __shfl_up_sync(0xffffffffu, inc, o);
            if (lane >= o) inc += p;
          }
          if (lane < 16) sm_lo[lane] = static_cast<uint32_t>(inc - c);
          if (lane == 15) sh_meta[7] = static_cast<uint32_t>(inc);
        }
        __syncthreads();
        if (iv[j] < nb && kv[j] == cut_k) {
          const int pos = written + static_cast<int>(sm_lo[wave]) + __popc(eq_mask[j] & lmask);
          if (pos < need_eq) {
            cand_k[total_gt + pos] = cut_k;
            cand_i[total_gt + pos] = iv[j];
          }
        }
        written += static_cast<int>(sh_meta[7]);
        __syncthreads();
      }
    }
  }
  __syncthreads();

  if (wave == 0) {
    if (n_cand <= 32 && hot <= 32) {
      uint32_t k = (lane < n_cand) ? cand_k[lane] : 0u;
      int idx    = (lane < n_cand) ? cand_i[lane] : 0x7fffffff;
      dt_hs_sort32(k, idx, true);
      if (lane < hot) list[row * hot + lane] = (idx < nb && k != ninf_k) ? idx : 0;
    } else if (n_cand <= 64) {
      uint32_t k0 = (lane < n_cand) ? cand_k[lane] : 0u;
      int i0      = (lane < n_cand) ? cand_i[lane] : 0x7fffffff;
      uint32_t k1 = (lane + 32 < n_cand) ? cand_k[lane + 32] : 0u;
      int i1      = (lane + 32 < n_cand) ? cand_i[lane + 32] : 0x7fffffff;
      dt_hs_sort64(k0, i0, k1, i1, true);
      if (lane < hot)      list[row * hot + lane]      = (i0 < nb && k0 != ninf_k) ? i0 : 0;
      if (lane + 32 < hot) list[row * hot + lane + 32] = (i1 < nb && k1 != ninf_k) ? i1 : 0;
    } else {
      uint32_t k[4];
      int idx[4];
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int p = lane + j * 32;
        k[j]   = (p < n_cand) ? cand_k[p] : 0u;
        idx[j] = (p < n_cand) ? cand_i[p] : 0x7fffffff;
      }
      dt_hs_sort128(k, idx);
      if (lane < hot)      list[row * hot + lane]      = (idx[0] < nb && k[0] != ninf_k) ? idx[0] : 0;
      if (lane + 32 < hot) list[row * hot + lane + 32] = (idx[1] < nb && k[1] != ninf_k) ? idx[1] : 0;
    }
  }
}

// Stage 3: 0-ULP exact Q8_32 DP4A rescore on the `hot` selected 128-row blocks (64 CTAs = 2 CTAs/WGP).
__global__ void __launch_bounds__(128, 6)
k_dt_head_screen_exact_m1_hip(
    const int8_t* __restrict__ Wq, const __half* __restrict__ Ws,
    const int32_t* __restrict__ qx, const float* __restrict__ xsc,
    const int32_t* __restrict__ list,
    float* __restrict__ cta_val, int32_t* __restrict__ cta_idx, int V) {
  __shared__ float   s_bv[4];
  __shared__ int32_t s_bi[4];

  const int bid  = static_cast<int>(blockIdx.x);
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;

  const int blk   = list[bid];
  const int r0    = blk * 128;
  const int r_end = min(r0 + 128, V);

  const int4* X_i4 = reinterpret_cast<const int4*>(qx);
  const int4 x0 = X_i4[lane];
  const int4 x1 = X_i4[32 + lane];
  const int4 x2 = X_i4[64 + lane];
  const int4 x3 = X_i4[96 + lane];
  const float xs0 = xsc[lane];
  const float xs1 = xsc[32 + lane];

  const int4* W_i4 = reinterpret_cast<const int4*>(Wq);
  const int first_r = r0 + warp;
  int4 w0 = make_int4(0,0,0,0), w1 = make_int4(0,0,0,0), w2 = make_int4(0,0,0,0), w3 = make_int4(0,0,0,0);
  __half s0 = __float2half_rn(0.0f), s1 = __float2half_rn(0.0f);
  if (first_r < r_end) {
    const int4*   wp = W_i4 + static_cast<size_t>(first_r) * 128;
    const __half* sp = Ws   + static_cast<size_t>(first_r) * 64;
    w0 = dt_nt_i4_hip(wp + lane);
    w1 = dt_nt_i4_hip(wp + 32 + lane);
    w2 = dt_nt_i4_hip(wp + 64 + lane);
    w3 = dt_nt_i4_hip(wp + 96 + lane);
    s0 = __ldg(sp + lane);
    s1 = __ldg(sp + 32 + lane);
  }

  float   best_v = -FLT_MAX;
  int32_t best_i = 0x7fffffff;
  for (int r = first_r; r < r_end; r += 4) {
    const int rn = r + 4;
    int4 w0_n, w1_n, w2_n, w3_n;
    __half s0_n, s1_n;
    if (rn < r_end) {
      const int4*   wp = W_i4 + static_cast<size_t>(rn) * 128;
      const __half* sp = Ws   + static_cast<size_t>(rn) * 64;
      w0_n = dt_nt_i4_hip(wp + lane);
      w1_n = dt_nt_i4_hip(wp + 32 + lane);
      w2_n = dt_nt_i4_hip(wp + 64 + lane);
      w3_n = dt_nt_i4_hip(wp + 96 + lane);
      s0_n = __ldg(sp + lane);
      s1_n = __ldg(sp + 32 + lane);
    }
    const int d0 = dt_dp4a_32_coalesced_warp(w0, w1, x0, x1, lane);
    const int d1 = dt_dp4a_32_coalesced_warp(w2, w3, x2, x3, lane);
    float acc = static_cast<float>(d0) * (__half2float(s0) * xs0);
    acc = fmaf(static_cast<float>(d1), __half2float(s1) * xs1, acc);
    acc = dt_warp_sum(acc);
    if (lane == 0 && dt_better(acc, r, best_v, best_i)) { best_v = acc; best_i = r; }
    if (rn < r_end) { w0 = w0_n; w1 = w1_n; w2 = w2_n; w3 = w3_n; s0 = s0_n; s1 = s1_n; }
  }

  if (lane == 0) { s_bv[warp] = best_v; s_bi[warp] = best_i; }
  __syncthreads();
  if (threadIdx.x == 0) {
    float   fv = s_bv[0];
    int32_t fi = s_bi[0];
    #pragma unroll
    for (int w = 1; w < 4; ++w) {
      if (dt_better(s_bv[w], s_bi[w], fv, fi)) { fv = s_bv[w]; fi = s_bi[w]; }
    }
    cta_val[bid] = fv;
    cta_idx[bid] = fi;
  }
}

// Prep-only variant for DFlash2 (d_qx_ & d_xs_ are already prepped by Layer 4's fused epilogue).
__global__ void __launch_bounds__(256, 4)
k_dt_head_screen_prep_xh_only_hip(
    const float* __restrict__ X_f32,
    __half* __restrict__ xh_out,
    float* __restrict__ gsum_out) {
  __shared__ float s_wmax[8];
  const int row   = static_cast<int>(blockIdx.x);
  const int tid   = static_cast<int>(threadIdx.x);
  const int warp  = tid >> 5;
  const int lane  = tid & 31;
  const int sub   = tid >> 3;
  const int slane = tid & 7;

  const float4* X4 = reinterpret_cast<const float4*>(X_f32 + static_cast<size_t>(row) * 2048);
  const float4 v0 = dt_ldca_f4(X4 + sub * 8 + slane);
  const float4 v1 = dt_ldca_f4(X4 + (sub + 32) * 8 + slane);

  const float am0 = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
  const float am1 = fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w)));
  float wmax = dt_warp_max(fmaxf(am0, am1));
  if (lane == 0) s_wmax[warp] = wmax;
  __syncthreads();
  float rmax = s_wmax[0];
  #pragma unroll
  for (int w = 1; w < 8; ++w) rmax = fmaxf(rmax, s_wmax[w]);
  const float norm = (rmax > 0.0f) ? (16.0f / rmax) : 0.0f;

  uint2* xh_u2 = reinterpret_cast<uint2*>(xh_out + static_cast<size_t>(row) * 2048);
  auto store_xh_gsum = [&](float4 v, int b, int g) {
    const __half2 h0 = __floats2half2_rn(v.x * norm, v.y * norm);
    const __half2 h1 = __floats2half2_rn(v.z * norm, v.w * norm);
    uint32_t u0, u1;
    memcpy(&u0, &h0, 4);
    memcpy(&u1, &h1, 4);
    xh_u2[b * 8 + slane] = make_uint2(u0, u1);
    const float2 f0 = __half22float2(h0);
    const float2 f1 = __half22float2(h1);
    const float gs = dt_warp_sum((f0.x + f0.y) + (f1.x + f1.y));
    if (lane == 0) gsum_out[static_cast<size_t>(row) * 16 + g] = gs;
  };
  store_xh_gsum(v0, sub, warp);
  store_xh_gsum(v1, sub + 32, warp + 8);
}

// Multi-row Stage 1 screen: streams 128.8 MiB 2.125 bpw codes ONCE across MR rows (7 or 8)
template <int MR, bool ExactM>
__global__ void __launch_bounds__(128, 4)
k_dt_head_screen_mN_hip(
    const __half* __restrict__ xh,
    const float* __restrict__ gsum,
    const uint4* __restrict__ codes,
    const __half* __restrict__ scales,
    float* __restrict__ bmax,
    int V, int N_pad, int nb, int row_off, int M) {
  __shared__ float s_gsum[MR][16];
  __shared__ float s_wmax[MR][4];
  const int tid  = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int j    = static_cast<int>(blockIdx.x) * 128 + tid;

  if (tid < M * 16) {
    s_gsum[tid >> 4][tid & 15] = gsum[static_cast<size_t>(row_off + (tid >> 4)) * 16 + (tid & 15)];
  }
  __syncthreads();

  const uint32_t* xh_u32 = reinterpret_cast<const uint32_t*>(xh) + static_cast<size_t>(row_off) * 1024;
  const uint4* col       = codes + j;
  const uint16_t* sc_u16 = reinterpret_cast<const uint16_t*>(scales) + j;

  uint4 c0    = dt_nt_u4_ab_hip(col);
  uint4 c1    = dt_nt_u4_ab_hip(col + static_cast<size_t>(N_pad));
  uint16_t s0 = __builtin_nontemporal_load(sc_u16);

  float out[MR];
  #pragma unroll
  for (int r = 0; r < MR; ++r) out[r] = 0.0f;

  #pragma unroll 1
  for (int g = 0; g < 16; ++g) {
    uint4 c0_n, c1_n;
    uint16_t s_n = 0u;
    if (g + 1 < 16) {
      c0_n = dt_nt_u4_ab_hip(col + static_cast<size_t>(2 * (g + 1) + 0) * N_pad);
      c1_n = dt_nt_u4_ab_hip(col + static_cast<size_t>(2 * (g + 1) + 1) * N_pad);
      s_n  = __builtin_nontemporal_load(sc_u16 + static_cast<size_t>(g + 1) * N_pad);
    }
    const float s = __half2float(__ushort_as_half(s0));
    float acc[MR];
    #pragma unroll
    for (int r = 0; r < MR; ++r) acc[r] = 0.0f;
    auto dot_u4 = [&](uint4 cw, int k_u32_base) {
      const uint32_t words[4] = {cw.x, cw.y, cw.z, cw.w};
      #pragma unroll
      for (int q = 0; q < 4; ++q) {
        const uint32_t wq = words[q];
        const dt_hs_cu32p xr_q = (dt_hs_cu32p)(xh_u32 + k_u32_base + q * 8);
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
          const uint32_t hb = ((wq >> (2 * p)) & 0x00030003u) | 0x64006400u;
          const dt_hs_h2_t hbv = __builtin_bit_cast(dt_hs_h2_t, hb);
          #pragma unroll
          for (int r = 0; r < MR; ++r) {
            if (ExactM || r < M) {
              const uint32_t xv = xr_q[r * 1024 + p];
              acc[r] = __builtin_amdgcn_fdot2(hbv, __builtin_bit_cast(dt_hs_h2_t, xv), acc[r], false);
            }
          }
        }
      }
    };
    dot_u4(c0, g * 64);
    dot_u4(c1, g * 64 + 32);
    #pragma unroll
    for (int r = 0; r < MR; ++r) {
      if (ExactM || r < M) out[r] = fmaf(s, acc[r] - 1025.5f * s_gsum[r][g], out[r]);
    }
    if (g + 1 < 16) { c0 = c0_n; c1 = c1_n; s0 = s_n; }
  }

  #pragma unroll
  for (int r = 0; r < MR; ++r) {
    if (ExactM || r < M) {
      float v = (j < V) ? out[r] : -FLT_MAX;
      v = dt_warp_max(v);
      if (lane == 0) s_wmax[r][warp] = v;
    }
  }
  __syncthreads();
  if (tid < M) {
    bmax[static_cast<size_t>(row_off + tid) * nb + blockIdx.x] =
        fmaxf(fmaxf(s_wmax[tid][0], s_wmax[tid][1]), fmaxf(s_wmax[tid][2], s_wmax[tid][3]));
  }
}

// Multi-row Stage 3 exact Q8_32 rescore for Target Verify (M=2..16).
// Uses L2/MALL-cached __ldg on W so blocks shared across the T tokens hit in 64 MiB MALL
// Matches k_lm_head_tc_m8_q8_1020_pdl's exact 0-ULP 4-step DP4A & FP32 sum order
__global__ void __launch_bounds__(128, 6)
k_dt_head_screen_exact_mN_hip(
    const int8_t* __restrict__ Wq, const __half* __restrict__ Ws,
    const int32_t* __restrict__ qx, const float* __restrict__ xsc,
    const int32_t* __restrict__ list,
    float* __restrict__ cta_val, int32_t* __restrict__ cta_idx,
    int V, int hot) {
  __shared__ float   s_bv[4];
  __shared__ int32_t s_bi[4];

  const int bid    = static_cast<int>(blockIdx.x);
  const int row    = static_cast<int>(blockIdx.y);
  const int warp   = static_cast<int>(threadIdx.x) >> 5;
  const int lane   = static_cast<int>(threadIdx.x) & 31;
  const int b_lane = lane >> 1;

  const int blk   = list[row * hot + bid];
  const int r0    = blk * 128;
  const int r_end = min(r0 + 128, V);

  const int4* X_i4 = reinterpret_cast<const int4*>(qx + static_cast<size_t>(row) * 512);
  const float* xsp = xsc + static_cast<size_t>(row) * 64;
  const int4 x0 = X_i4[0  + lane];
  const int4 x1 = X_i4[32 + lane];
  const int4 x2 = X_i4[64 + lane];
  const int4 x3 = X_i4[96 + lane];
  const float xs0 = xsp[0  + b_lane];
  const float xs1 = xsp[16 + b_lane];
  const float xs2 = xsp[32 + b_lane];
  const float xs3 = xsp[48 + b_lane];

  const int4* W_i4 = reinterpret_cast<const int4*>(Wq);
  const int first_r = r0 + warp;
  int4 w0 = make_int4(0,0,0,0), w1 = make_int4(0,0,0,0), w2 = make_int4(0,0,0,0), w3 = make_int4(0,0,0,0);
  __half s0 = __float2half_rn(0.0f), s1 = __float2half_rn(0.0f);
  __half s2 = __float2half_rn(0.0f), s3 = __float2half_rn(0.0f);
  if (first_r < r_end) {
    const int4*   wp = W_i4 + static_cast<size_t>(first_r) * 128;
    const __half* sp = Ws   + static_cast<size_t>(first_r) * 64;
    w0 = __ldg(wp + 0  + lane);
    w1 = __ldg(wp + 32 + lane);
    w2 = __ldg(wp + 64 + lane);
    w3 = __ldg(wp + 96 + lane);
    if ((lane & 1) == 0) {
      s0 = __ldg(sp + 0  + b_lane);
      s1 = __ldg(sp + 16 + b_lane);
      s2 = __ldg(sp + 32 + b_lane);
      s3 = __ldg(sp + 48 + b_lane);
    }
  }

  float   best_v = -FLT_MAX;
  int32_t best_i = 0x7fffffff;
  for (int r = first_r; r < r_end; r += 4) {
    const int rn = r + 4;
    int4 w0_n, w1_n, w2_n, w3_n;
    __half s0_n, s1_n, s2_n, s3_n;
    if (rn < r_end) {
      const int4*   wp = W_i4 + static_cast<size_t>(rn) * 128;
      const __half* sp = Ws   + static_cast<size_t>(rn) * 64;
      w0_n = __ldg(wp + 0  + lane);
      w1_n = __ldg(wp + 32 + lane);
      w2_n = __ldg(wp + 64 + lane);
      w3_n = __ldg(wp + 96 + lane);
      if ((lane & 1) == 0) {
        s0_n = __ldg(sp + 0  + b_lane);
        s1_n = __ldg(sp + 16 + b_lane);
        s2_n = __ldg(sp + 32 + b_lane);
        s3_n = __ldg(sp + 48 + b_lane);
      }
    }
    float acc = 0.0f;
    auto step_q8 = [&](int4 wv, int4 xv, __half sh, float xs) {
      int d = yskn_hip::dp4a_ss(static_cast<unsigned>(wv.x), static_cast<unsigned>(xv.x), 0);
      d = yskn_hip::dp4a_ss(static_cast<unsigned>(wv.y), static_cast<unsigned>(xv.y), d);
      d = yskn_hip::dp4a_ss(static_cast<unsigned>(wv.z), static_cast<unsigned>(xv.z), d);
      d = yskn_hip::dp4a_ss(static_cast<unsigned>(wv.w), static_cast<unsigned>(xv.w), d);
      d += __shfl_xor_sync(0xffffffffu, d, 1);
      if ((lane & 1) == 0) acc = fmaf(static_cast<float>(d), __fmul_rn(__half2float(sh), xs), acc);
    };
    step_q8(w0, x0, s0, xs0);
    step_q8(w1, x1, s1, xs1);
    step_q8(w2, x2, s2, xs2);
    step_q8(w3, x3, s3, xs3);
    acc += __shfl_xor_sync(0xffffffffu, acc, 16);
    acc += __shfl_xor_sync(0xffffffffu, acc, 8);
    acc += __shfl_xor_sync(0xffffffffu, acc, 4);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    if (lane == 0 && dt_better(acc, r, best_v, best_i)) { best_v = acc; best_i = r; }
    if (rn < r_end) { w0 = w0_n; w1 = w1_n; w2 = w2_n; w3 = w3_n; s0 = s0_n; s1 = s1_n; s2 = s2_n; s3 = s3_n; }
  }

  if (lane == 0) { s_bv[warp] = best_v; s_bi[warp] = best_i; }
  __syncthreads();
  if (threadIdx.x == 0) {
    float   fv = s_bv[0];
    int32_t fi = s_bi[0];
    #pragma unroll
    for (int w = 1; w < 4; ++w) {
      if (dt_better(s_bv[w], s_bi[w], fv, fi)) { fv = s_bv[w]; fi = s_bi[w]; }
    }
    cta_val[static_cast<size_t>(row) * hot + bid] = fv;
    cta_idx[static_cast<size_t>(row) * hot + bid] = fi;
  }
}

// DFlash2 Stage 3 exact Q8_32 rescore + warp-level top-16 extraction per selected 128-row block
__global__ void __launch_bounds__(128, 6)
k_dt_head_screen_exact_top16_hip(
    const int8_t* __restrict__ Wq, const __half* __restrict__ Ws,
    const int8_t* __restrict__ qx, const float* __restrict__ xs, float mul,
    const int32_t* __restrict__ list,
    float* __restrict__ part_val, int32_t* __restrict__ part_id,
    int V, int hot) {
  __shared__ float s_lg[128];

  const int bid    = static_cast<int>(blockIdx.x);
  const int j      = static_cast<int>(blockIdx.y);  // draft pos 0..6
  const int warp   = static_cast<int>(threadIdx.x) >> 5;
  const int lane   = static_cast<int>(threadIdx.x) & 31;
  const int b_lane = lane >> 1;

  const int blk   = list[j * hot + bid];
  const int r0    = blk * 128;
  const int r_end = min(r0 + 128, V);
  const int cnt   = max(0, r_end - r0);

  const int4* X_i4 = reinterpret_cast<const int4*>(qx + static_cast<size_t>(j) * 2048);
  const float* xsp = xs + static_cast<size_t>(j) * 64;
  const int4 x0 = X_i4[0  + lane];
  const int4 x1 = X_i4[32 + lane];
  const int4 x2 = X_i4[64 + lane];
  const int4 x3 = X_i4[96 + lane];
  const float xs0 = xsp[0  + b_lane] * mul;
  const float xs1 = xsp[16 + b_lane] * mul;
  const float xs2 = xsp[32 + b_lane] * mul;
  const float xs3 = xsp[48 + b_lane] * mul;

  const int4* W_i4 = reinterpret_cast<const int4*>(Wq);
  for (int rr = warp; rr < cnt; rr += 4) {
    const int r = r0 + rr;
    const int4*   wp = W_i4 + static_cast<size_t>(r) * 128;
    const __half* sp = Ws   + static_cast<size_t>(r) * 64;
    const int4 w0 = __ldg(wp + 0  + lane);
    const int4 w1 = __ldg(wp + 32 + lane);
    const int4 w2 = __ldg(wp + 64 + lane);
    const int4 w3 = __ldg(wp + 96 + lane);
    float acc = 0.0f;
    auto step_q8 = [&](int4 wv, int4 xv, int bi, float xsv) {
      int d = yskn_hip::dp4a_ss(static_cast<unsigned>(wv.x), static_cast<unsigned>(xv.x), 0);
      d = yskn_hip::dp4a_ss(static_cast<unsigned>(wv.y), static_cast<unsigned>(xv.y), d);
      d = yskn_hip::dp4a_ss(static_cast<unsigned>(wv.z), static_cast<unsigned>(xv.z), d);
      d = yskn_hip::dp4a_ss(static_cast<unsigned>(wv.w), static_cast<unsigned>(xv.w), d);
      d += __shfl_xor_sync(0xffffffffu, d, 1);
      if ((lane & 1) == 0) acc = fmaf(static_cast<float>(d), __half2float(__ldg(sp + bi)) * xsv, acc);
    };
    step_q8(w0, x0, 0  + b_lane, xs0);
    step_q8(w1, x1, 16 + b_lane, xs1);
    step_q8(w2, x2, 32 + b_lane, xs2);
    step_q8(w3, x3, 48 + b_lane, xs3);
    acc += __shfl_xor_sync(0xffffffffu, acc, 16);
    acc += __shfl_xor_sync(0xffffffffu, acc, 8);
    acc += __shfl_xor_sync(0xffffffffu, acc, 4);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    if (lane == 0) s_lg[rr] = acc;
  }
  __syncthreads();

  if (warp == 0) {
    float   lv[4];
    int32_t li[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int rr = lane + k * 32;
      lv[k] = (rr < cnt) ? s_lg[rr] : -FLT_MAX;
      li[k] = (rr < cnt) ? (r0 + rr) : 0x7fffffff;
    }
    const size_t base = (static_cast<size_t>(j) * hot + bid) * 16;
    #pragma unroll
    for (int t = 0; t < 16; ++t) {
      float   bv = lv[0];
      int32_t bi = li[0];
      #pragma unroll
      for (int k = 1; k < 4; ++k) {
        if (dt_better(lv[k], li[k], bv, bi)) { bv = lv[k]; bi = li[k]; }
      }
      #pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        const float   ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (dt_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
      }
      if (lane == 0) {
        part_val[base + t] = bv;
        part_id[base + t]  = bi;
      }
      const int32_t win = __shfl_sync(0xffffffffu, bi, 0);
      #pragma unroll
      for (int k = 0; k < 4; ++k) {
        if (li[k] == win) { lv[k] = -FLT_MAX; li[k] = 0x7fffffff; }
      }
    }
  }
}

// DFlash2 Stage 4: 1-warp zero-barrier merge of hot (<= 32) sorted top-16 lists per draft token
__global__ void __launch_bounds__(32)
k_dt_head_screen_top16_merge_hip(
    const float* __restrict__ part_val, const int32_t* __restrict__ part_id,
    float* __restrict__ top_val, int32_t* __restrict__ top_id, int hot) {
  const int j    = static_cast<int>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x);
  const float*   pv = part_val + (static_cast<size_t>(j) * hot + lane) * 16;
  const int32_t* pi = part_id  + (static_cast<size_t>(j) * hot + lane) * 16;

  int     p  = 0;
  float   cv = (lane < hot) ? pv[0] : -FLT_MAX;
  int32_t ci = (lane < hot) ? pi[0] : 0x7fffffff;

  #pragma unroll
  for (int t = 0; t < 16; ++t) {
    float   bv = cv;
    int32_t bi = ci;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float   ov = __shfl_xor_sync(0xffffffffu, bv, o);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (dt_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) {
      top_val[j * 16 + t] = bv;
      top_id[j * 16 + t]  = bi;
    }
    const int32_t win = __shfl_sync(0xffffffffu, bi, 0);
    if (lane < hot && ci == win && win != 0x7fffffff) {
      ++p;
      if (p < 16) {
        cv = pv[p];
        ci = pi[p];
      } else {
        cv = -FLT_MAX;
        ci = 0x7fffffff;
      }
    }
  }
}
#endif

}  // namespace

// ============================================================================
// Public C++ Launchers
// ============================================================================

cudaError_t q4_dense_quant_q8(
    const float* x_f32, int32_t* qx_out, float* xsc_out,
    int T, int K, bool use_pdl, cudaStream_t stream) {
  const int total_blks = T * (K >> 5);
  const int ctas = std::max(1, std::min(dt_sm_count(), (total_blks + 7) / 8));
  return use_pdl
      ? dt_launch(k_dt_quant_q8_fast<true>,  dim3(ctas), dim3(64), 0, true,  stream, x_f32, qx_out, xsc_out, T, K)
      : dt_launch(k_dt_quant_q8_fast<false>, dim3(ctas), dim3(64), 0, false, stream, x_f32, qx_out, xsc_out, T, K);
}

cudaError_t q4_dense_lnord_rot_in(
    const float* x_f32, const int8_t* sg_in,
    int8_t* qx_out, float* alpha_out,
    int T, int K, bool use_pdl, cudaStream_t stream) {
  const int G = std::max(1, K >> 9);
  return use_pdl
      ? dt_launch(k_dt_lnord_rot_in_a8<true>,  dim3(G, T), dim3(128), 0, true,  stream, x_f32, sg_in, qx_out, alpha_out, K)
      : dt_launch(k_dt_lnord_rot_in_a8<false>, dim3(G, T), dim3(128), 0, false, stream, x_f32, sg_in, qx_out, alpha_out, K);
}

cudaError_t q4_dense_gemv_nvfp4(
    const Q4Nvfp4WeightView& w, const __half* x_h, float* y_out,
    int T, bool use_pdl, cudaStream_t stream) {
  const int sms = dt_sm_count();
  // Exact-divisor CTA counts for N<=2048 eliminate 8-CTA straggler tail loops completely!
  const int ctas = (w.N <= 2048 && (w.N & 3) == 0) ? (w.N >> 2)
                 : ((w.N > 4096) ? (sms * 6) : (sms * 3));
  if (T == 1) {
    const bool rpw2 = (w.N / ctas) >= 8;
    if (rpw2) {
      return use_pdl
          ? dt_launch(k_dt_gemv_nvfp4_m1<true, true>,  dim3(ctas), dim3(128), 0, true,  stream, w.w, w.ws, w.w_out, x_h, y_out, w.N, w.K)
          : dt_launch(k_dt_gemv_nvfp4_m1<true, false>, dim3(ctas), dim3(128), 0, false, stream, w.w, w.ws, w.w_out, x_h, y_out, w.N, w.K);
    }
    return use_pdl
        ? dt_launch(k_dt_gemv_nvfp4_m1<false, true>,  dim3(ctas), dim3(128), 0, true,  stream, w.w, w.ws, w.w_out, x_h, y_out, w.N, w.K)
        : dt_launch(k_dt_gemv_nvfp4_m1<false, false>, dim3(ctas), dim3(128), 0, false, stream, w.w, w.ws, w.w_out, x_h, y_out, w.N, w.K);
  }
  if (T <= 8) {
    return use_pdl
        ? dt_launch(k_dt_gemv_nvfp4_mt<8, true>,  dim3(ctas), dim3(128), 0, true,  stream, w.w, w.ws, w.w_out, x_h, y_out, w.N, w.K, T)
        : dt_launch(k_dt_gemv_nvfp4_mt<8, false>, dim3(ctas), dim3(128), 0, false, stream, w.w, w.ws, w.w_out, x_h, y_out, w.N, w.K, T);
  }
  return cudaErrorInvalidValue;
}

cudaError_t q4_dense_gemv_q8(
    const Q4Q8WeightView& w, const int32_t* qx, const float* xsc, float* y_out,
    int T, bool use_pdl, cudaStream_t stream) {
  const int sms = dt_sm_count();
  const int ctas = (w.N <= 2048 && (w.N & 3) == 0) ? (w.N >> 2)
                 : ((w.N > 4096) ? (sms * 6) : (sms * 3));
  if (T == 1) {
#if defined(YSKN_HIP_RDNA4)
    if (w.K == 2048) {
      const int hip_ctas = (w.N >= 2048) ? 256 : std::max(1, (w.N + 7) >> 3);
      k_dt_gemv_q8_m1_k2048_hip<<<dim3(hip_ctas), dim3(128), 0, stream>>>(
          w.wq, w.ws, qx, xsc, y_out, w.N);
      return cudaGetLastError();
    }
    if (w.K == 4096) {
      const int hip_ctas = (w.N >= 1024) ? 256 : std::max(1, (w.N + 3) >> 2);
      k_dt_gemv_q8_m1_k4096_hip<<<dim3(hip_ctas), dim3(128), 0, stream>>>(
          w.wq, w.ws, qx, xsc, y_out, w.N);
      return cudaGetLastError();
    }
    if (w.K == 512) {
      k_dt_gemv_q8_m1_k512_hip<<<dim3((w.N + 15) >> 4), dim3(128), 0, stream>>>(
          w.wq, w.ws, qx, xsc, y_out, w.N);
      return cudaGetLastError();
    }
#endif
    const bool rpw2 = (w.N / ctas) >= 8;
    if (rpw2) {
      return use_pdl
          ? dt_launch(k_dt_gemv_q8_m1<true, true>,  dim3(ctas), dim3(128), 0, true,  stream, w.wq, w.ws, qx, xsc, y_out, w.N, w.K)
          : dt_launch(k_dt_gemv_q8_m1<true, false>, dim3(ctas), dim3(128), 0, false, stream, w.wq, w.ws, qx, xsc, y_out, w.N, w.K);
    }
    return use_pdl
        ? dt_launch(k_dt_gemv_q8_m1<false, true>,  dim3(ctas), dim3(128), 0, true,  stream, w.wq, w.ws, qx, xsc, y_out, w.N, w.K)
        : dt_launch(k_dt_gemv_q8_m1<false, false>, dim3(ctas), dim3(128), 0, false, stream, w.wq, w.ws, qx, xsc, y_out, w.N, w.K);
  }
  if (T <= 8) {
    if (T >= 2 && (w.K & 63) == 0 && w.K >= 64) {
      const int ntiles = (w.N + 15) / 16;
      if (w.N <= 4096 && (w.K & 255) == 0) {
        return use_pdl
            ? dt_launch(k_dt_gemv_q8_tc_m8<4, true>,  dim3(ntiles), dim3(128), 0, true,  stream, w.wq, w.ws, qx, xsc, y_out, w.N, w.K, T)
            : dt_launch(k_dt_gemv_q8_tc_m8<4, false>, dim3(ntiles), dim3(128), 0, false, stream, w.wq, w.ws, qx, xsc, y_out, w.N, w.K, T);
      }
      return use_pdl
          ? dt_launch(k_dt_gemv_q8_tc_m8<1, true>,  dim3(ntiles), dim3(32), 0, true,  stream, w.wq, w.ws, qx, xsc, y_out, w.N, w.K, T)
          : dt_launch(k_dt_gemv_q8_tc_m8<1, false>, dim3(ntiles), dim3(32), 0, false, stream, w.wq, w.ws, qx, xsc, y_out, w.N, w.K, T);
    }
    return use_pdl
        ? dt_launch(k_dt_gemv_q8_mt<8, true>,  dim3(ctas), dim3(128), 0, true,  stream, w.wq, w.ws, qx, xsc, y_out, w.N, w.K, T)
        : dt_launch(k_dt_gemv_q8_mt<8, false>, dim3(ctas), dim3(128), 0, false, stream, w.wq, w.ws, qx, xsc, y_out, w.N, w.K, T);
  }
  if (T >= 16 && (w.K & 31) == 0 && q4_runtime_use_wmma(k_dt_gemm_q8_wmma_prefill)) {
    const dim3 grid((w.N + 63) / 64, (T + 31) / 32);
    k_dt_gemm_q8_wmma_prefill<<<grid, 128, 0, stream>>>(w.wq, w.ws, qx, xsc, y_out, w.N, w.K, T);
    return cudaGetLastError();
  }
  return cudaErrorInvalidValue;
}

#if defined(YSKN_HIP_RDNA4)
cudaError_t q4_dense_gemv_q8_gdn_ab_m1_hip(
    const Q4Q8WeightView& w_qkvz, const uint16_t* w_ab_bf16,
    const float* x_f32, const int32_t* qx, const float* xsc,
    float* y_qkvz, float* y_ab, cudaStream_t stream) {
  if (w_qkvz.K != 2048 || !w_ab_bf16) return cudaErrorInvalidValue;
  k_dt_gemv_q8_m1_k2048_ab_hip<<<dim3(256), dim3(128), 0, stream>>>(
      w_qkvz.wq, w_qkvz.ws, w_ab_bf16, x_f32, qx, xsc, y_qkvz, y_ab, w_qkvz.N);
  return cudaGetLastError();
}

cudaError_t q4_dense_gemv_q8_pair_m1_hip(
    const Q4Q8WeightView& w0, const Q4Q8WeightView& w1,
    const int32_t* qx, const float* xsc,
    float* y0, float* y1, cudaStream_t stream) {
  if (w0.K != 2048 || w1.K != 2048 || w0.N <= 0 || w1.N <= 0) return cudaErrorInvalidValue;
  const int n_tot = w0.N + w1.N;
  const int ctas0 = std::max(1, std::min(255, (256 * w0.N + n_tot / 2) / n_tot));
  k_dt_gemv_q8_m1_k2048_pair_hip<<<dim3(256), dim3(128), 0, stream>>>(
      w0.wq, w0.ws, y0, w0.N, w1.wq, w1.ws, y1, w1.N, qx, xsc, ctas0);
  return cudaGetLastError();
}

cudaError_t q4_hc_pre_fused_q8_m1_hip(
    Q4DenseTurboWorkspace& ws,
    const Q4Q8WeightView& down, const uint16_t* w_inj_bf16_opt, const Q4Q8WeightView& up,
    const float* Hn, const int32_t* Hn_qx, const float* Hn_xsc,
    float* x_out, __half* x_h_out, float* inj_out_opt,
    int32_t* x_qx_out_opt, float* x_xsc_out_opt, cudaStream_t stream) {
  if (down.N != 256 || down.K != 8192 || up.N != 8192 || up.K != 256 || !ws.d_bar || !ws.d_hc_lo_part16) {
    return cudaErrorInvalidValue;
  }
  uint32_t* bar = ws.d_bar + 1 * Q4DenseTurboWorkspace::kBarStride;
  k_dt_hc_pre_fused_q8_m1_hip<<<dim3(64), dim3(256), 0, stream>>>(
      down.wq, down.ws, w_inj_bf16_opt, up.wq, up.ws,
      Hn, Hn_qx, Hn_xsc, x_out, x_h_out, inj_out_opt,
      x_qx_out_opt, x_xsc_out_opt, bar, bar + 1, ws.d_hc_lo_part16);
  return cudaGetLastError();
}
#endif

cudaError_t q4_dense_gemv_lnord_ext(
    const Q4LnordDenseWeightView& w,
    const int8_t* qx_ext, const float* alpha_ext, float* y_out, int T,
    bool use_pdl, cudaStream_t stream) {
  if (T < 1 || T > 8 || (w.K_bits != 6 && w.K_bits != 8)) return cudaErrorInvalidValue;
  const int ntiles = w.N >> 4;
  const int G = w.K >> 9;
  const int sms = dt_sm_count();
  // Use tile-parallel ONLY for G==1 (0 idle warps). For G==4 (gdn.qkvz ntiles=768, qsa.qkv ntiles=576),
  // launch 510 CTAs x 4 K-warps (3 CTAs/SM = 12 warps/SM -> 3x DRAM latency hiding vs 1-CTA/SM tp!)
  if (G == 1) {
    const int ctas = std::max(1, std::min(sms, (ntiles + 3) / 4));
    auto run_tp = [&](auto k_tag) -> cudaError_t {
      constexpr int KB = decltype(k_tag)::value;
      if (T == 1) {
        return use_pdl
            ? dt_launch(k_dt_gemv_lnord_tp<KB, 4, false, true>,  dim3(ctas), dim3(128), 0, true,  stream, w.lno, w.lut8, w.tau, qx_ext, alpha_ext, y_out, w.N, w.K, 1)
            : dt_launch(k_dt_gemv_lnord_tp<KB, 4, false, false>, dim3(ctas), dim3(128), 0, false, stream, w.lno, w.lut8, w.tau, qx_ext, alpha_ext, y_out, w.N, w.K, 1);
      }
      return use_pdl
          ? dt_launch(k_dt_gemv_lnord_tp<KB, 4, true, true>,  dim3(ctas), dim3(128), 0, true,  stream, w.lno, w.lut8, w.tau, qx_ext, alpha_ext, y_out, w.N, w.K, T)
          : dt_launch(k_dt_gemv_lnord_tp<KB, 4, true, false>, dim3(ctas), dim3(128), 0, false, stream, w.lno, w.lut8, w.tau, qx_ext, alpha_ext, y_out, w.N, w.K, T);
    };
    return (w.K_bits == 6) ? run_tp(std::integral_constant<int, 6>{}) : run_tp(std::integral_constant<int, 8>{});
  }
  // High-occupancy 1-tile/CTA G=4 kernel (gdn.qkvz 768 CTAs, qsa.qkv 576 CTAs -> 1.00 wave on 170 SMs, REG ~78!)
  if (G == 4 && ntiles <= sms * 6) {
    auto run_g4 = [&](auto k_tag) -> cudaError_t {
      constexpr int KB = decltype(k_tag)::value;
      if (T == 1) {
        return use_pdl
            ? dt_launch(k_dt_gemv_lnord_g4_1t<KB, false, true>,  dim3(ntiles), dim3(128), 0, true,  stream, w.lno, w.lut8, w.tau, qx_ext, alpha_ext, y_out, w.N, 1)
            : dt_launch(k_dt_gemv_lnord_g4_1t<KB, false, false>, dim3(ntiles), dim3(128), 0, false, stream, w.lno, w.lut8, w.tau, qx_ext, alpha_ext, y_out, w.N, 1);
      }
      return use_pdl
          ? dt_launch(k_dt_gemv_lnord_g4_1t<KB, true, true>,  dim3(ntiles), dim3(128), 0, true,  stream, w.lno, w.lut8, w.tau, qx_ext, alpha_ext, y_out, w.N, T)
          : dt_launch(k_dt_gemv_lnord_g4_1t<KB, true, false>, dim3(ntiles), dim3(128), 0, false, stream, w.lno, w.lut8, w.tau, qx_ext, alpha_ext, y_out, w.N, T);
    };
    return (w.K_bits == 6) ? run_g4(std::integral_constant<int, 6>{}) : run_g4(std::integral_constant<int, 8>{});
  }
  const int ctas = (G >= 8) ? ntiles : std::min(ntiles, sms * 3);
  auto run = [&](auto k_tag, auto kw_tag) -> cudaError_t {
    constexpr int KB = decltype(k_tag)::value;
    constexpr int KW = decltype(kw_tag)::value;
    if (T == 1) {
      return use_pdl
          ? dt_launch(k_dt_gemv_lnord<KB, KW, false, true>,  dim3(ctas), dim3(KW * 32), 0, true,  stream, w.lno, w.lut8, w.tau, qx_ext, alpha_ext, y_out, w.N, w.K, 1)
          : dt_launch(k_dt_gemv_lnord<KB, KW, false, false>, dim3(ctas), dim3(KW * 32), 0, false, stream, w.lno, w.lut8, w.tau, qx_ext, alpha_ext, y_out, w.N, w.K, 1);
    }
    return use_pdl
        ? dt_launch(k_dt_gemv_lnord<KB, KW, true, true>,  dim3(ctas), dim3(KW * 32), 0, true,  stream, w.lno, w.lut8, w.tau, qx_ext, alpha_ext, y_out, w.N, w.K, T)
        : dt_launch(k_dt_gemv_lnord<KB, KW, true, false>, dim3(ctas), dim3(KW * 32), 0, false, stream, w.lno, w.lut8, w.tau, qx_ext, alpha_ext, y_out, w.N, w.K, T);
  };
  if (w.K_bits == 6) {
    return (G >= 8) ? run(std::integral_constant<int, 6>{}, std::integral_constant<int, 8>{})
                    : run(std::integral_constant<int, 6>{}, std::integral_constant<int, 4>{});
  }
  return (G >= 8) ? run(std::integral_constant<int, 8>{}, std::integral_constant<int, 8>{})
                  : run(std::integral_constant<int, 8>{}, std::integral_constant<int, 4>{});
}

cudaError_t q4_dense_gemv_lnord(
    Q4DenseTurboWorkspace& ws, const Q4LnordDenseWeightView& w,
    const float* x_f32, float* y_out, int T,
    bool pre_rotated, bool use_pdl, cudaStream_t stream) {
  if (T < 1 || T > 8 || (w.K_bits != 6 && w.K_bits != 8)) return cudaErrorInvalidValue;
  if (!pre_rotated) {
    cudaError_t e = q4_dense_lnord_rot_in(x_f32, w.sg_in, ws.d_lno_qx, ws.d_lno_alpha, T, w.K, use_pdl, stream);
    if (e != cudaSuccess) return e;
  }
  // 256-CTA zero-spin deterministic Split-K=2 direct kernel for [2048, 4096] (gdn.out & qsa.o -> 100% SM saturation!)
  if (w.N == 2048 && w.K == 4096 && ws.d_bar && ws.d_y_part2 && T <= ws.max_T) {
    uint32_t* tile_arr = ws.d_bar + 4 * Q4DenseTurboWorkspace::kBarStride;  // 128 zero-init counters (slots 4..7)
    auto run_sk2 = [&](auto k_tag) -> cudaError_t {
      constexpr int KB = decltype(k_tag)::value;
      if (T == 1) {
        return use_pdl
            ? dt_launch(k_dt_gemv_lnord_sk2_direct<KB, false, true>,  dim3(128, 2), dim3(128), 0, true,  stream,
                        w.lno, w.lut8, w.tau, ws.d_lno_qx, ws.d_lno_alpha, ws.d_y_part2, tile_arr, y_out, w.N, w.K, 1)
            : dt_launch(k_dt_gemv_lnord_sk2_direct<KB, false, false>, dim3(128, 2), dim3(128), 0, false, stream,
                        w.lno, w.lut8, w.tau, ws.d_lno_qx, ws.d_lno_alpha, ws.d_y_part2, tile_arr, y_out, w.N, w.K, 1);
      }
      return use_pdl
          ? dt_launch(k_dt_gemv_lnord_sk2_direct<KB, true, true>,  dim3(128, 2), dim3(128), 0, true,  stream,
                      w.lno, w.lut8, w.tau, ws.d_lno_qx, ws.d_lno_alpha, ws.d_y_part2, tile_arr, y_out, w.N, w.K, T)
          : dt_launch(k_dt_gemv_lnord_sk2_direct<KB, true, false>, dim3(128, 2), dim3(128), 0, false, stream,
                      w.lno, w.lut8, w.tau, ws.d_lno_qx, ws.d_lno_alpha, ws.d_y_part2, tile_arr, y_out, w.N, w.K, T);
    };
    return (w.K_bits == 6) ? run_sk2(std::integral_constant<int, 6>{}) : run_sk2(std::integral_constant<int, 8>{});
  }
  return q4_dense_gemv_lnord_ext(w, ws.d_lno_qx, ws.d_lno_alpha, y_out, T, use_pdl, stream);
}

cudaError_t q4_hc_combine_norm_turbo(
    Q4DenseTurboWorkspace& ws, const float* y, const Q4HcCombineNormDesc& hc,
    int T, bool use_pdl, cudaStream_t stream) {
#if Q4_IS_HIP
  (void)ws;
  (void)use_pdl;
  k_dt_hc_combine_norm_nobar<<<dim3(T), dim3(128), 0, stream>>>(
      hc.H, y, hc.inj4, hc.next_w1p, hc.Hn_next, hc.Hn_h_next, hc.Hn_qx_next, hc.Hn_xsc_next, hc.eps);
  return cudaGetLastError();
#else
  const void* fn = use_pdl
      ? reinterpret_cast<const void*>(k_dt_hc_combine_norm_64<true>)
      : reinterpret_cast<const void*>(k_dt_hc_combine_norm_64<false>);
  if (!dt_can_coreside(fn, 128, 64, 4)) {
    k_dt_hc_combine_norm_nobar<<<dim3(T), dim3(128), 0, stream>>>(
        hc.H, y, hc.inj4, hc.next_w1p, hc.Hn_next, hc.Hn_h_next, hc.Hn_qx_next, hc.Hn_xsc_next, hc.eps);
    return cudaGetLastError();
  }
  uint32_t* bar = ws.d_bar + 0 * Q4DenseTurboWorkspace::kBarStride;
  return use_pdl
      ? dt_launch(k_dt_hc_combine_norm_64<true>,  dim3(64), dim3(128), 0, true,  stream,
                  hc.H, y, hc.inj4, hc.next_w1p, hc.Hn_next, hc.Hn_h_next, hc.Hn_qx_next, hc.Hn_xsc_next,
                  bar, bar + 1, ws.d_ss_slots, hc.eps, T)
      : dt_launch(k_dt_hc_combine_norm_64<false>, dim3(64), dim3(128), 0, false, stream,
                  hc.H, y, hc.inj4, hc.next_w1p, hc.Hn_next, hc.Hn_h_next, hc.Hn_qx_next, hc.Hn_xsc_next,
                  bar, bar + 1, ws.d_ss_slots, hc.eps, T);
#endif
}

cudaError_t q4_dense_out_hc_lnord(
    Q4DenseTurboWorkspace& ws, const Q4LnordDenseWeightView& w,
    const float* x_f32, const Q4HcCombineNormDesc& hc,
    int T, bool pre_rotated, bool use_pdl, cudaStream_t stream) {
  if (w.N != 2048 || (w.K_bits != 6 && w.K_bits != 8)) return cudaErrorInvalidValue;
  if (!pre_rotated) {
    cudaError_t e = q4_dense_lnord_rot_in(x_f32, w.sg_in, ws.d_lno_qx, ws.d_lno_alpha, T, w.K, use_pdl, stream);
    if (e != cudaSuccess) return e;
  }
  const int sms = dt_sm_count();
  const void* fn_ln = (w.K_bits == 6)
      ? (use_pdl ? reinterpret_cast<const void*>(k_dt_out_hc_lnord_m1<6, true>)
                 : reinterpret_cast<const void*>(k_dt_out_hc_lnord_m1<6, false>))
      : (use_pdl ? reinterpret_cast<const void*>(k_dt_out_hc_lnord_m1<8, true>)
                 : reinterpret_cast<const void*>(k_dt_out_hc_lnord_m1<8, false>));
  if (T == 1 && sms >= 144 && dt_can_coreside(fn_ln, 256, 128, 4)) {
    uint32_t* bar = ws.d_bar + 0 * Q4DenseTurboWorkspace::kBarStride;
    auto run = [&](auto k_tag) -> cudaError_t {
      constexpr int KB = decltype(k_tag)::value;
      return use_pdl
          ? dt_launch(k_dt_out_hc_lnord_m1<KB, true>,  dim3(128), dim3(256), 0, true,  stream,
                      w.lno, w.lut8, w.tau, ws.d_lno_qx, ws.d_lno_alpha,
                      hc.H, hc.inj4, hc.next_w1p, hc.Hn_next, hc.Hn_h_next,
                      bar, bar + 1, ws.d_ss_slots, hc.eps, w.K)
          : dt_launch(k_dt_out_hc_lnord_m1<KB, false>, dim3(128), dim3(256), 0, false, stream,
                      w.lno, w.lut8, w.tau, ws.d_lno_qx, ws.d_lno_alpha,
                      hc.H, hc.inj4, hc.next_w1p, hc.Hn_next, hc.Hn_h_next,
                      bar, bar + 1, ws.d_ss_slots, hc.eps, w.K);
    };
    cudaError_t e = (w.K_bits == 6) ? run(std::integral_constant<int, 6>{}) : run(std::integral_constant<int, 8>{});
    if (e != cudaSuccess) return e;
    if (hc.next_w1p && hc.Hn_qx_next && hc.Hn_xsc_next) {
      return q4_dense_quant_q8(hc.Hn_next, hc.Hn_qx_next, hc.Hn_xsc_next, 1, 8192, use_pdl, stream);
    }
    return cudaSuccess;
  }
  cudaError_t e = q4_dense_gemv_lnord(ws, w, x_f32, ws.d_y_tmp, T, /*pre_rotated=*/true, use_pdl, stream);
  if (e != cudaSuccess) return e;
  return q4_hc_combine_norm_turbo(ws, ws.d_y_tmp, hc, T, use_pdl, stream);
}

// ---- Component 2 Launchers: HC_pre (NVFP4 / Q8_32 / MXFP8) ----

cudaError_t q4_hc_pre_nvfp4(
    Q4DenseTurboWorkspace& ws,
    const Q4Nvfp4WeightView& w_down, const uint16_t* w_inj_bf16,
    const Q4Nvfp4WeightView& w_up,
    const float* Hn, const __half* Hn_h,
    float* x_out, __half* x_h_out, float* inj_out,
    int T, bool single_kernel_m1, bool use_pdl, cudaStream_t stream) {
  const int sms = dt_sm_count();
  const int ctas_m1 = sms - 6;
  const void* fn_m1 = use_pdl
      ? reinterpret_cast<const void*>(k_dt_hc_pre_fused_nvfp4_m1<true>)
      : reinterpret_cast<const void*>(k_dt_hc_pre_fused_nvfp4_m1<false>);
  if (T == 1 && single_kernel_m1 && sms >= 144 && ctas_m1 >= 128 && dt_can_coreside(fn_m1, 512, ctas_m1, 4)) {
    uint32_t* bar = ws.d_bar + 1 * Q4DenseTurboWorkspace::kBarStride;
    return use_pdl
        ? dt_launch(k_dt_hc_pre_fused_nvfp4_m1<true>,  dim3(ctas_m1), dim3(512), 0, true,  stream,
                    w_down.w, w_down.ws, w_down.w_out, w_inj_bf16, w_up.w, w_up.ws, w_up.w_out,
                    Hn, Hn_h, x_out, x_h_out, inj_out, bar, bar + 1, ws.d_lo_part_slots)
        : dt_launch(k_dt_hc_pre_fused_nvfp4_m1<false>, dim3(ctas_m1), dim3(512), 0, false, stream,
                    w_down.w, w_down.ws, w_down.w_out, w_inj_bf16, w_up.w, w_up.ws, w_up.w_out,
                    Hn, Hn_h, x_out, x_h_out, inj_out, bar, bar + 1, ws.d_lo_part_slots);
  }
  if (T < 1 || T > 8) return cudaErrorInvalidValue;
  const int n_rows = (w_inj_bf16 != nullptr) ? 260 : 256;
  cudaError_t e = cudaSuccess;
  if (T == 1) {
    e = use_pdl
        ? dt_launch(k_dt_hc_down_inj_2k<0, 1, true>,  dim3(n_rows), dim3(256), 0, true,  stream,
                    w_down.w, w_down.ws, w_down.w_out, w_inj_bf16, Hn, Hn_h, nullptr, nullptr, ws.d_hc_lo, ws.d_hc_lo_h, inj_out, 1)
        : dt_launch(k_dt_hc_down_inj_2k<0, 1, false>, dim3(n_rows), dim3(256), 0, false, stream,
                    w_down.w, w_down.ws, w_down.w_out, w_inj_bf16, Hn, Hn_h, nullptr, nullptr, ws.d_hc_lo, ws.d_hc_lo_h, inj_out, 1);
    if (e != cudaSuccess) return e;
    return use_pdl
        ? dt_launch(k_dt_hc_up_mix_2k<0, 1, true>,  dim3(512), dim3(128), 0, true,  stream,
                    w_up.w, w_up.ws, w_up.w_out, ws.d_hc_lo, ws.d_hc_lo_h, nullptr, nullptr, Hn, x_out, x_h_out, 1)
        : dt_launch(k_dt_hc_up_mix_2k<0, 1, false>, dim3(512), dim3(128), 0, false, stream,
                    w_up.w, w_up.ws, w_up.w_out, ws.d_hc_lo, ws.d_hc_lo_h, nullptr, nullptr, Hn, x_out, x_h_out, 1);
  }
  // M=2..8 NVFP4 HC: 1-Kernel 144/128-CTA Bank-Conflict-Free High-Occ Fused TC on >=150 SMs (RTX 5090),
  //                  16 barrier-free parallel W_inj CTAs overlap Phase 1+2 with ZERO barrier stall!
  //                  Non-Barrier 2-Kernel PDL TC on smaller GPUs (RTX 3090/4090/5070 Ti)!
  const int n_ctas = (w_inj_bf16 != nullptr) ? 144 : 128;
  const void* fn_m8 = use_pdl
      ? reinterpret_cast<const void*>(k_dt_hc_pre_fused_tc_m8<0, true>)
      : reinterpret_cast<const void*>(k_dt_hc_pre_fused_tc_m8<0, false>);
  if (sms >= n_ctas + 6 && dt_can_coreside(fn_m8, 256, n_ctas, 4)) {
    uint32_t* bar = ws.d_bar + 2 * Q4DenseTurboWorkspace::kBarStride;
    return use_pdl
        ? dt_launch(k_dt_hc_pre_fused_tc_m8<0, true>,  dim3(n_ctas), dim3(256), 0, true,  stream,
                    w_down.w, w_down.ws, w_down.w_out, w_inj_bf16, w_up.w, w_up.ws, w_up.w_out,
                    Hn, Hn_h, static_cast<const int32_t*>(nullptr), static_cast<const float*>(nullptr),
                    x_out, x_h_out, inj_out, bar, bar + 1, ws.d_hc_lo_part16, T, ws.d_bar + 3 * Q4DenseTurboWorkspace::kBarStride)
        : dt_launch(k_dt_hc_pre_fused_tc_m8<0, false>, dim3(n_ctas), dim3(256), 0, false, stream,
                    w_down.w, w_down.ws, w_down.w_out, w_inj_bf16, w_up.w, w_up.ws, w_up.w_out,
                    Hn, Hn_h, static_cast<const int32_t*>(nullptr), static_cast<const float*>(nullptr),
                    x_out, x_h_out, inj_out, bar, bar + 1, ws.d_hc_lo_part16, T, ws.d_bar + 3 * Q4DenseTurboWorkspace::kBarStride);
  }
  {
    const int n_down = (w_inj_bf16 != nullptr) ? (256 + 4 * T) : 256;
    uint32_t* bar = ws.d_bar + 2 * Q4DenseTurboWorkspace::kBarStride;
    e = use_pdl
        ? dt_launch(k_dt_hc_pre_down_inj_tc_m8_pdl<0, true>,  dim3(n_down), dim3(128), 0, true,  stream,
                    w_down.w, w_down.ws, w_inj_bf16, Hn, Hn_h, static_cast<const int32_t*>(nullptr), static_cast<const float*>(nullptr),
                    inj_out, static_cast<const uint32_t*>(bar + 1), ws.d_hc_lo_part16, T, ws.d_bar + 3 * Q4DenseTurboWorkspace::kBarStride)
        : dt_launch(k_dt_hc_pre_down_inj_tc_m8_pdl<0, false>, dim3(n_down), dim3(128), 0, false, stream,
                    w_down.w, w_down.ws, w_inj_bf16, Hn, Hn_h, static_cast<const int32_t*>(nullptr), static_cast<const float*>(nullptr),
                    inj_out, static_cast<const uint32_t*>(bar + 1), ws.d_hc_lo_part16, T, ws.d_bar + 3 * Q4DenseTurboWorkspace::kBarStride);
    if (e != cudaSuccess) return e;
    return use_pdl
        ? dt_launch(k_dt_hc_pre_up_mix_tc_m8_pdl<0, true>,  dim3(256), dim3(128), 0, true,  stream,
                    w_down.w_out, w_up.w, w_up.ws, w_up.w_out, Hn, x_out, x_h_out, bar, bar + 1, ws.d_hc_lo_part16, T)
        : dt_launch(k_dt_hc_pre_up_mix_tc_m8_pdl<0, false>, dim3(256), dim3(128), 0, false, stream,
                    w_down.w_out, w_up.w, w_up.ws, w_up.w_out, Hn, x_out, x_h_out, bar, bar + 1, ws.d_hc_lo_part16, T);
  }
}

cudaError_t q4_hc_pre_q8(
    Q4DenseTurboWorkspace& ws,
    const Q4Q8WeightView& w_down, const uint16_t* w_inj_bf16,
    const Q4Q8WeightView& w_up,
    const float* Hn, const int32_t* Hn_qx, const float* Hn_xsc,
    float* x_out, __half* x_h_out, float* inj_out,
    int T, bool single_kernel_m1, bool use_pdl, cudaStream_t stream) {
  const int sms = dt_sm_count();
  const int ctas_m1 = sms - 6;
  const void* fn_m1 = use_pdl
      ? reinterpret_cast<const void*>(k_dt_hc_pre_fused_q8_m1<true>)
      : reinterpret_cast<const void*>(k_dt_hc_pre_fused_q8_m1<false>);
  if (T == 1 && single_kernel_m1 && sms >= 144 && ctas_m1 >= 128 && dt_can_coreside(fn_m1, 512, ctas_m1, 4)) {
    uint32_t* bar = ws.d_bar + 1 * Q4DenseTurboWorkspace::kBarStride;
    return use_pdl
        ? dt_launch(k_dt_hc_pre_fused_q8_m1<true>,  dim3(ctas_m1), dim3(512), 0, true,  stream,
                    w_down.wq, w_down.ws, w_inj_bf16, w_up.wq, w_up.ws,
                    Hn, Hn_qx, Hn_xsc, x_out, x_h_out, inj_out, bar, bar + 1, ws.d_lo_part_slots)
        : dt_launch(k_dt_hc_pre_fused_q8_m1<false>, dim3(ctas_m1), dim3(512), 0, false, stream,
                    w_down.wq, w_down.ws, w_inj_bf16, w_up.wq, w_up.ws,
                    Hn, Hn_qx, Hn_xsc, x_out, x_h_out, inj_out, bar, bar + 1, ws.d_lo_part_slots);
  }
#if defined(YSKN_HIP_RDNA4)
  if (T < 1 || T > 16) return cudaErrorInvalidValue;
#else
  if (T < 1 || T > 8) return cudaErrorInvalidValue;
#endif
  const int n_rows = (w_inj_bf16 != nullptr) ? 260 : 256;
  cudaError_t e = cudaSuccess;
  if (T == 1) {
    e = use_pdl
        ? dt_launch(k_dt_hc_down_inj_2k<1, 1, true>,  dim3(n_rows), dim3(256), 0, true,  stream,
                    w_down.wq, w_down.ws, nullptr, w_inj_bf16, Hn, nullptr, Hn_qx, Hn_xsc, ws.d_hc_lo, nullptr, inj_out, 1)
        : dt_launch(k_dt_hc_down_inj_2k<1, 1, false>, dim3(n_rows), dim3(256), 0, false, stream,
                    w_down.wq, w_down.ws, nullptr, w_inj_bf16, Hn, nullptr, Hn_qx, Hn_xsc, ws.d_hc_lo, nullptr, inj_out, 1);
    if (e != cudaSuccess) return e;
    return use_pdl
        ? dt_launch(k_dt_hc_up_mix_2k<1, 1, true>,  dim3(512), dim3(128), 0, true,  stream,
                    w_up.wq, w_up.ws, nullptr, ws.d_hc_lo, nullptr, nullptr, nullptr, Hn, x_out, x_h_out, 1)
        : dt_launch(k_dt_hc_up_mix_2k<1, 1, false>, dim3(512), dim3(128), 0, false, stream,
                    w_up.wq, w_up.ws, nullptr, ws.d_hc_lo, nullptr, nullptr, nullptr, Hn, x_out, x_h_out, 1);
  }
  // M=2..8 Q8_32 HC: 1-Kernel 144/128-CTA Bank-Conflict-Free High-Occ Fused INT8 TC on >=150 SMs (RTX 5090),
  //                  100% pre-PDL W_down + 100% in-barrier W_up prefetch + 4-SHFL transpose + 32-subwarp float4 SiLU!
  //                  Non-Barrier 2-Kernel PDL TC fallback on smaller GPUs (RTX 3090/4090/5070 Ti)!
  const int n_ctas = (w_inj_bf16 != nullptr) ? 144 : 128;
  const void* fn_m8 = use_pdl
      ? reinterpret_cast<const void*>(k_dt_hc_pre_fused_tc_m8<1, true>)
      : reinterpret_cast<const void*>(k_dt_hc_pre_fused_tc_m8<1, false>);
  if (sms >= n_ctas + 6 && dt_can_coreside(fn_m8, 256, n_ctas, 4)) {
    uint32_t* bar = ws.d_bar + 2 * Q4DenseTurboWorkspace::kBarStride;
    return use_pdl
        ? dt_launch(k_dt_hc_pre_fused_tc_m8<1, true>,  dim3(n_ctas), dim3(256), 0, true,  stream,
                    w_down.wq, w_down.ws, static_cast<const float*>(nullptr), w_inj_bf16,
                    w_up.wq, w_up.ws, static_cast<const float*>(nullptr),
                    Hn, static_cast<const __half*>(nullptr), Hn_qx, Hn_xsc,
                    x_out, x_h_out, inj_out, bar, bar + 1, ws.d_hc_lo_part16, T, ws.d_bar + 3 * Q4DenseTurboWorkspace::kBarStride)
        : dt_launch(k_dt_hc_pre_fused_tc_m8<1, false>, dim3(n_ctas), dim3(256), 0, false, stream,
                    w_down.wq, w_down.ws, static_cast<const float*>(nullptr), w_inj_bf16,
                    w_up.wq, w_up.ws, static_cast<const float*>(nullptr),
                    Hn, static_cast<const __half*>(nullptr), Hn_qx, Hn_xsc,
                    x_out, x_h_out, inj_out, bar, bar + 1, ws.d_hc_lo_part16, T, ws.d_bar + 3 * Q4DenseTurboWorkspace::kBarStride);
  }
  {
    const int n_down = (w_inj_bf16 != nullptr) ? (256 + 4 * T) : 256;
#if defined(YSKN_HIP_RDNA4)
    if (T <= 8) {
      k_dt_hc_pre_down_inj_q8_m8_hip<8><<<dim3(n_down), dim3(128), 0, stream>>>(
          w_down.wq, w_down.ws, w_inj_bf16, Hn, Hn_qx, Hn_xsc, ws.d_hc_lo, inj_out, T);
      e = cudaGetLastError();
      if (e != cudaSuccess) return e;
      k_dt_hc_pre_up_mix_q8_m8_hip<8><<<dim3(256), dim3(128), 0, stream>>>(
          w_up.wq, w_up.ws, ws.d_hc_lo, Hn, x_out, x_h_out, T);
    } else {
      k_dt_hc_pre_down_inj_q8_m8_hip<16><<<dim3(n_down), dim3(128), 0, stream>>>(
          w_down.wq, w_down.ws, w_inj_bf16, Hn, Hn_qx, Hn_xsc, ws.d_hc_lo, inj_out, T);
      e = cudaGetLastError();
      if (e != cudaSuccess) return e;
      k_dt_hc_pre_up_mix_q8_m8_hip<16><<<dim3(256), dim3(128), 0, stream>>>(
          w_up.wq, w_up.ws, ws.d_hc_lo, Hn, x_out, x_h_out, T);
    }
    return cudaGetLastError();
#else
    uint32_t* bar = ws.d_bar + 2 * Q4DenseTurboWorkspace::kBarStride;
    e = use_pdl
        ? dt_launch(k_dt_hc_pre_down_inj_tc_m8_pdl<1, true>,  dim3(n_down), dim3(128), 0, true,  stream,
                    w_down.wq, w_down.ws, w_inj_bf16, Hn, static_cast<const __half*>(nullptr), Hn_qx, Hn_xsc,
                    inj_out, static_cast<const uint32_t*>(bar + 1), ws.d_hc_lo_part16, T, ws.d_bar + 3 * Q4DenseTurboWorkspace::kBarStride)
        : dt_launch(k_dt_hc_pre_down_inj_tc_m8_pdl<1, false>, dim3(n_down), dim3(128), 0, false, stream,
                    w_down.wq, w_down.ws, w_inj_bf16, Hn, static_cast<const __half*>(nullptr), Hn_qx, Hn_xsc,
                    inj_out, static_cast<const uint32_t*>(bar + 1), ws.d_hc_lo_part16, T, ws.d_bar + 3 * Q4DenseTurboWorkspace::kBarStride);
    if (e != cudaSuccess) return e;
    return use_pdl
        ? dt_launch(k_dt_hc_pre_up_mix_tc_m8_pdl<1, true>,  dim3(256), dim3(128), 0, true,  stream,
                    static_cast<const float*>(nullptr), w_up.wq, w_up.ws, static_cast<const float*>(nullptr),
                    Hn, x_out, x_h_out, bar, bar + 1, ws.d_hc_lo_part16, T)
        : dt_launch(k_dt_hc_pre_up_mix_tc_m8_pdl<1, false>, dim3(256), dim3(128), 0, false, stream,
                    static_cast<const float*>(nullptr), w_up.wq, w_up.ws, static_cast<const float*>(nullptr),
                    Hn, x_out, x_h_out, bar, bar + 1, ws.d_hc_lo_part16, T);
#endif
  }
}

cudaError_t q4_hc_pre_mxfp8(
    Q4DenseTurboWorkspace& ws,
    const Q4Mxfp8WeightView& w_down, const uint16_t* w_inj_bf16,
    const Q4Mxfp8WeightView& w_up,
    const float* Hn, const __half* Hn_h,
    float* x_out, __half* x_h_out, float* inj_out,
    int T, bool single_kernel_m1, bool use_pdl, cudaStream_t stream) {
  const int sms = dt_sm_count();
  const int ctas_m1 = sms - 6;
  const void* fn_m1 = use_pdl
      ? reinterpret_cast<const void*>(k_dt_hc_pre_fused_mxfp8_m1<true>)
      : reinterpret_cast<const void*>(k_dt_hc_pre_fused_mxfp8_m1<false>);
  if (T == 1 && single_kernel_m1 && sms >= 144 && ctas_m1 >= 128 && dt_can_coreside(fn_m1, 512, ctas_m1, 4)) {
    uint32_t* bar = ws.d_bar + 1 * Q4DenseTurboWorkspace::kBarStride;
    return use_pdl
        ? dt_launch(k_dt_hc_pre_fused_mxfp8_m1<true>,  dim3(ctas_m1), dim3(512), 0, true,  stream,
                    w_down.w, w_down.ws_ue8m0, w_down.w_out, w_inj_bf16, w_up.w, w_up.ws_ue8m0, w_up.w_out,
                    Hn, Hn_h, x_out, x_h_out, inj_out, bar, bar + 1, ws.d_lo_part_slots)
        : dt_launch(k_dt_hc_pre_fused_mxfp8_m1<false>, dim3(ctas_m1), dim3(512), 0, false, stream,
                    w_down.w, w_down.ws_ue8m0, w_down.w_out, w_inj_bf16, w_up.w, w_up.ws_ue8m0, w_up.w_out,
                    Hn, Hn_h, x_out, x_h_out, inj_out, bar, bar + 1, ws.d_lo_part_slots);
  }
  if (T < 1 || T > 8) return cudaErrorInvalidValue;
  const int n_rows = (w_inj_bf16 != nullptr) ? 260 : 256;
  cudaError_t e = cudaSuccess;
  if (T == 1) {
    e = use_pdl
        ? dt_launch(k_dt_hc_down_inj_2k<2, 1, true>,  dim3(n_rows), dim3(256), 0, true,  stream,
                    w_down.w, w_down.ws_ue8m0, w_down.w_out, w_inj_bf16, Hn, Hn_h, nullptr, nullptr, ws.d_hc_lo, ws.d_hc_lo_h, inj_out, 1)
        : dt_launch(k_dt_hc_down_inj_2k<2, 1, false>, dim3(n_rows), dim3(256), 0, false, stream,
                    w_down.w, w_down.ws_ue8m0, w_down.w_out, w_inj_bf16, Hn, Hn_h, nullptr, nullptr, ws.d_hc_lo, ws.d_hc_lo_h, inj_out, 1);
    if (e != cudaSuccess) return e;
    return use_pdl
        ? dt_launch(k_dt_hc_up_mix_2k<2, 1, true>,  dim3(512), dim3(128), 0, true,  stream,
                    w_up.w, w_up.ws_ue8m0, w_up.w_out, ws.d_hc_lo, ws.d_hc_lo_h, nullptr, nullptr, Hn, x_out, x_h_out, 1)
        : dt_launch(k_dt_hc_up_mix_2k<2, 1, false>, dim3(512), dim3(128), 0, false, stream,
                    w_up.w, w_up.ws_ue8m0, w_up.w_out, ws.d_hc_lo, ws.d_hc_lo_h, nullptr, nullptr, Hn, x_out, x_h_out, 1);
  }
  e = use_pdl
      ? dt_launch(k_dt_hc_down_inj_2k<2, 8, true>,  dim3(n_rows), dim3(256), 0, true,  stream,
                  w_down.w, w_down.ws_ue8m0, w_down.w_out, w_inj_bf16, Hn, Hn_h, nullptr, nullptr, ws.d_hc_lo, ws.d_hc_lo_h, inj_out, T)
      : dt_launch(k_dt_hc_down_inj_2k<2, 8, false>, dim3(n_rows), dim3(256), 0, false, stream,
                  w_down.w, w_down.ws_ue8m0, w_down.w_out, w_inj_bf16, Hn, Hn_h, nullptr, nullptr, ws.d_hc_lo, ws.d_hc_lo_h, inj_out, T);
  if (e != cudaSuccess) return e;
  return use_pdl
      ? dt_launch(k_dt_hc_up_mix_2k<2, 8, true>,  dim3(512), dim3(128), 0, true,  stream,
                  w_up.w, w_up.ws_ue8m0, w_up.w_out, ws.d_hc_lo, ws.d_hc_lo_h, nullptr, nullptr, Hn, x_out, x_h_out, T)
      : dt_launch(k_dt_hc_up_mix_2k<2, 8, false>, dim3(512), dim3(128), 0, false, stream,
                  w_up.w, w_up.ws_ue8m0, w_up.w_out, ws.d_hc_lo, ws.d_hc_lo_h, nullptr, nullptr, Hn, x_out, x_h_out, T);
}

// ---- Component 3 Launchers: 1020-CTA Fused LM Head + Argmax ----

cudaError_t q4_lm_head_argmax_nvfp4(
    Q4DenseTurboWorkspace& ws,
    const Q4Nvfp4WeightView& w, const __half* x_h,
    int32_t* out_token, float* out_logit_opt, float* logits_opt,
    bool use_pdl, cudaStream_t stream) {
  if (w.K != 2048) return cudaErrorInvalidValue;
  const int ctas = std::min(1024, dt_sm_count() * 6);
  cudaError_t e = cudaSuccess;
  if (logits_opt) {
    e = use_pdl
        ? dt_launch(k_dt_lm_head_nvfp4_1020<true, true>,  dim3(ctas), dim3(128), 0, true,  stream, w.w, w.ws, w.w_out, x_h, logits_opt, ws.d_lm_val, ws.d_lm_idx, w.N)
        : dt_launch(k_dt_lm_head_nvfp4_1020<true, false>, dim3(ctas), dim3(128), 0, false, stream, w.w, w.ws, w.w_out, x_h, logits_opt, ws.d_lm_val, ws.d_lm_idx, w.N);
  } else {
    e = use_pdl
        ? dt_launch(k_dt_lm_head_nvfp4_1020<false, true>,  dim3(ctas), dim3(128), 0, true,  stream, w.w, w.ws, w.w_out, x_h, nullptr, ws.d_lm_val, ws.d_lm_idx, w.N)
        : dt_launch(k_dt_lm_head_nvfp4_1020<false, false>, dim3(ctas), dim3(128), 0, false, stream, w.w, w.ws, w.w_out, x_h, nullptr, ws.d_lm_val, ws.d_lm_idx, w.N);
  }
  if (e != cudaSuccess) return e;
  return use_pdl
      ? dt_launch(k_dt_lm_argmax_stage2<true>,  dim3(1), dim3(256), 0, true,  stream, ws.d_lm_val, ws.d_lm_idx, ctas, out_token, out_logit_opt)
      : dt_launch(k_dt_lm_argmax_stage2<false>, dim3(1), dim3(256), 0, false, stream, ws.d_lm_val, ws.d_lm_idx, ctas, out_token, out_logit_opt);
}

cudaError_t q4_lm_head_argmax_q8(
    Q4DenseTurboWorkspace& ws,
    const Q4Q8WeightView& w, const float* x_f32,
    int32_t* out_token, float* out_logit_opt, float* logits_opt,
    bool use_pdl, cudaStream_t stream) {
  if (w.K != 2048) return cudaErrorInvalidValue;
  const int ctas = std::min(1024, dt_sm_count() * 6);
  cudaError_t e = cudaSuccess;
  if (logits_opt) {
    e = use_pdl
        ? dt_launch(k_dt_lm_head_q8_1020<true, true>,  dim3(ctas), dim3(128), 0, true,  stream, w.wq, w.ws, x_f32, logits_opt, ws.d_lm_val, ws.d_lm_idx, w.N)
        : dt_launch(k_dt_lm_head_q8_1020<true, false>, dim3(ctas), dim3(128), 0, false, stream, w.wq, w.ws, x_f32, logits_opt, ws.d_lm_val, ws.d_lm_idx, w.N);
  } else {
    e = use_pdl
        ? dt_launch(k_dt_lm_head_q8_1020<false, true>,  dim3(ctas), dim3(128), 0, true,  stream, w.wq, w.ws, x_f32, nullptr, ws.d_lm_val, ws.d_lm_idx, w.N)
        : dt_launch(k_dt_lm_head_q8_1020<false, false>, dim3(ctas), dim3(128), 0, false, stream, w.wq, w.ws, x_f32, nullptr, ws.d_lm_val, ws.d_lm_idx, w.N);
  }
  if (e != cudaSuccess) return e;
  return use_pdl
      ? dt_launch(k_dt_lm_argmax_stage2<true>,  dim3(1), dim3(256), 0, true,  stream, ws.d_lm_val, ws.d_lm_idx, ctas, out_token, out_logit_opt)
      : dt_launch(k_dt_lm_argmax_stage2<false>, dim3(1), dim3(256), 0, false, stream, ws.d_lm_val, ws.d_lm_idx, ctas, out_token, out_logit_opt);
}

#if defined(YSKN_HIP_RDNA4)
cudaError_t Q4HeadScreenTable::build_from_q8(const Q4Q8WeightView& w, int max_rows, cudaStream_t stream) {
  free_all();
  if (!w.wq || !w.ws || w.K != 2048 || w.N <= 0) return cudaErrorInvalidValue;
  const int n_blocks = (w.N + 127) / 128;
  if (n_blocks <= 0 || n_blocks > kMaxBlocks) return cudaErrorInvalidValue;
  V = w.N;
  K = w.K;
  nb = n_blocks;
  N_pad = n_blocks * 128;
  max_M = std::max(1, max_rows);

  auto alloc = [](auto** p, size_t bytes) -> cudaError_t {
    return cudaMalloc(reinterpret_cast<void**>(p), std::max<size_t>(bytes, 256));
  };
  cudaError_t e = cudaSuccess;
  if ((e = alloc(&d_codes,  static_cast<size_t>(K / 64) * static_cast<size_t>(N_pad) * sizeof(uint4))) != cudaSuccess) goto fail;
  if ((e = alloc(&d_scales, static_cast<size_t>(K / 128) * static_cast<size_t>(N_pad) * sizeof(__half))) != cudaSuccess) goto fail;
  if ((e = alloc(&d_xh,     static_cast<size_t>(max_M) * static_cast<size_t>(K) * sizeof(__half))) != cudaSuccess) goto fail;
  if ((e = alloc(&d_gsum,   static_cast<size_t>(max_M) * static_cast<size_t>(K / 128) * sizeof(float))) != cudaSuccess) goto fail;
  if ((e = alloc(&d_bmax,   static_cast<size_t>(max_M) * static_cast<size_t>(nb) * sizeof(float))) != cudaSuccess) goto fail;
  if ((e = alloc(&d_list,   static_cast<size_t>(max_M) * static_cast<size_t>(kHot) * sizeof(int32_t))) != cudaSuccess) goto fail;

  k_dt_head_screen_pack_q8_hip<<<dim3(nb, K / 128), dim3(128), 0, stream>>>(
      w.wq, w.ws, d_codes, d_scales, V, N_pad);
  if ((e = cudaGetLastError()) != cudaSuccess) goto fail;
  if ((e = cudaStreamSynchronize(stream)) != cudaSuccess) goto fail;
  return cudaSuccess;

fail:
  free_all();
  return e;
}

void Q4HeadScreenTable::free_all() {
  auto freep = [](auto*& p) { if (p) { (void)cudaFree(p); p = nullptr; } };
  freep(d_codes); freep(d_scales);
  freep(d_xh); freep(d_gsum); freep(d_bmax); freep(d_list);
  V = K = nb = N_pad = max_M = 0;
}

cudaError_t q4_lm_head_argmax_q8_screen_m1_hip(
    Q4DenseTurboWorkspace& ws, const Q4HeadScreenTable& hs,
    const Q4Q8WeightView& w, const float* x_f32,
    int32_t* out_token, float* out_logit_opt, cudaStream_t stream) {
  if (!hs.ready() || w.K != 2048 || w.N != hs.V) return cudaErrorInvalidValue;
  const int hot = std::min(Q4HeadScreenTable::kHot, hs.nb);
  k_dt_head_screen_prep_hip<<<dim3(1), dim3(256), 0, stream>>>(
      x_f32, hs.d_xh, hs.d_gsum, ws.d_qx_tmp, ws.d_xsc_tmp);
  k_dt_head_screen_m1_hip<<<dim3(hs.nb), dim3(128), 0, stream>>>(
      hs.d_xh, hs.d_gsum, hs.d_codes, hs.d_scales, hs.d_bmax, hs.V, hs.N_pad);
  k_dt_head_screen_pick_hip<<<dim3(1), dim3(512), 0, stream>>>(
      hs.d_bmax, hs.d_list, hs.nb, hot);
  k_dt_head_screen_exact_m1_hip<<<dim3(hot), dim3(128), 0, stream>>>(
      w.wq, w.ws, ws.d_qx_tmp, ws.d_xsc_tmp, hs.d_list, ws.d_lm_val, ws.d_lm_idx, hs.V);
  k_dt_lm_argmax_stage2<false><<<dim3(1), dim3(256), 0, stream>>>(
      ws.d_lm_val, ws.d_lm_idx, hot, out_token, out_logit_opt);
  return cudaGetLastError();
}

cudaError_t q4_lm_head_argmax_q8_screen_mN_hip(
    Q4DenseTurboWorkspace& ws, const Q4HeadScreenTable& hs,
    const Q4Q8WeightView& w, const float* x_f32,
    float* cta_val, int32_t* cta_idx, int32_t* out_tokens,
    int T, cudaStream_t stream) {
  if (!hs.ready() || w.K != 2048 || w.N != hs.V || T < 1 || T > hs.max_M || T > ws.max_T) {
    return cudaErrorInvalidValue;
  }
  const int hot = std::min(Q4HeadScreenTable::kHotM8, hs.nb);
  k_dt_head_screen_prep_hip<<<dim3(T), dim3(256), 0, stream>>>(
      x_f32, hs.d_xh, hs.d_gsum, ws.d_qx_tmp, ws.d_xsc_tmp);
  for (int row_off = 0; row_off < T; row_off += 8) {
    const int mc = std::min(8, T - row_off);
    if (mc == 8) {
      k_dt_head_screen_mN_hip<8, true><<<dim3(hs.nb), dim3(128), 0, stream>>>(
          hs.d_xh, hs.d_gsum, hs.d_codes, hs.d_scales, hs.d_bmax, hs.V, hs.N_pad, hs.nb, row_off, 8);
    } else {
      k_dt_head_screen_mN_hip<8, false><<<dim3(hs.nb), dim3(128), 0, stream>>>(
          hs.d_xh, hs.d_gsum, hs.d_codes, hs.d_scales, hs.d_bmax, hs.V, hs.N_pad, hs.nb, row_off, mc);
    }
  }
  k_dt_head_screen_pick_hip<<<dim3(T), dim3(512), 0, stream>>>(
      hs.d_bmax, hs.d_list, hs.nb, hot);
  k_dt_head_screen_exact_mN_hip<<<dim3(hot, T), dim3(128), 0, stream>>>(
      w.wq, w.ws, ws.d_qx_tmp, ws.d_xsc_tmp, hs.d_list, cta_val, cta_idx, hs.V, hot);
  k_dt_lm_argmax_stage2_m8<<<dim3(1, T), dim3(256), 0, stream>>>(
      cta_val, cta_idx, hot, out_tokens);
  return cudaGetLastError();
}

cudaError_t q4_dfl_lm_head_top16_q8_screen_hip(
    const Q4HeadScreenTable& hs, const Q4Q8WeightView& w,
    const float* hf_f32, const int8_t* qx, const float* xs, float mul,
    float* part_val, int32_t* part_id,
    float* top_val, int32_t* top_id, cudaStream_t stream) {
  constexpr int DFL_M = 7;
  if (!hs.ready() || w.K != 2048 || w.N != hs.V || hs.max_M < DFL_M) return cudaErrorInvalidValue;
  const int hot = std::min(Q4HeadScreenTable::kHotM8, hs.nb);
  k_dt_head_screen_prep_xh_only_hip<<<dim3(DFL_M), dim3(256), 0, stream>>>(
      hf_f32, hs.d_xh, hs.d_gsum);
  k_dt_head_screen_mN_hip<7, true><<<dim3(hs.nb), dim3(128), 0, stream>>>(
      hs.d_xh, hs.d_gsum, hs.d_codes, hs.d_scales, hs.d_bmax, hs.V, hs.N_pad, hs.nb, 0, DFL_M);
  k_dt_head_screen_pick_hip<<<dim3(DFL_M), dim3(512), 0, stream>>>(
      hs.d_bmax, hs.d_list, hs.nb, hot);
  k_dt_head_screen_exact_top16_hip<<<dim3(hot, DFL_M), dim3(128), 0, stream>>>(
      w.wq, w.ws, qx, xs, mul, hs.d_list, part_val, part_id, hs.V, hot);
  k_dt_head_screen_top16_merge_hip<<<dim3(DFL_M), dim3(32), 0, stream>>>(
      part_val, part_id, top_val, top_id, hot);
  return cudaGetLastError();
}
#endif

cudaError_t q4_lm_head_argmax_lnord_k8(
    Q4DenseTurboWorkspace& ws,
    const Q4LnordDenseWeightView& w, const float* x_f32,
    int32_t* out_token, float* out_logit_opt, float* logits_opt,
    bool use_pdl, cudaStream_t stream) {
  if (w.K != 2048 || w.K_bits != 8) return cudaErrorInvalidValue;
  cudaError_t e = q4_dense_lnord_rot_in(x_f32, w.sg_in, ws.d_lno_qx, ws.d_lno_alpha, 1, 2048, use_pdl, stream);
  if (e != cudaSuccess) return e;
  const int ctas = std::min(1024, dt_sm_count() * 6);
  if (logits_opt) {
    e = use_pdl
        ? dt_launch(k_dt_lm_head_lnord_k8_1020<true, true>,  dim3(ctas), dim3(128), 0, true,  stream, w.lno, w.lut8, w.tau, ws.d_lno_qx, ws.d_lno_alpha, logits_opt, ws.d_lm_val, ws.d_lm_idx, w.N)
        : dt_launch(k_dt_lm_head_lnord_k8_1020<true, false>, dim3(ctas), dim3(128), 0, false, stream, w.lno, w.lut8, w.tau, ws.d_lno_qx, ws.d_lno_alpha, logits_opt, ws.d_lm_val, ws.d_lm_idx, w.N);
  } else {
    e = use_pdl
        ? dt_launch(k_dt_lm_head_lnord_k8_1020<false, true>,  dim3(ctas), dim3(128), 0, true,  stream, w.lno, w.lut8, w.tau, ws.d_lno_qx, ws.d_lno_alpha, nullptr, ws.d_lm_val, ws.d_lm_idx, w.N)
        : dt_launch(k_dt_lm_head_lnord_k8_1020<false, false>, dim3(ctas), dim3(128), 0, false, stream, w.lno, w.lut8, w.tau, ws.d_lno_qx, ws.d_lno_alpha, nullptr, ws.d_lm_val, ws.d_lm_idx, w.N);
  }
  if (e != cudaSuccess) return e;
  return use_pdl
      ? dt_launch(k_dt_lm_argmax_stage2<true>,  dim3(1), dim3(256), 0, true,  stream, ws.d_lm_val, ws.d_lm_idx, ctas, out_token, out_logit_opt)
      : dt_launch(k_dt_lm_argmax_stage2<false>, dim3(1), dim3(256), 0, false, stream, ws.d_lm_val, ws.d_lm_idx, ctas, out_token, out_logit_opt);
}

cudaError_t q4_lm_head_argmax_lnord_k8_m8(
    Q4DenseTurboWorkspace& ws,
    const Q4LnordDenseWeightView& w, const float* x_f32,
    float* logits_8_opt, float* cta_val_8x1024, int32_t* cta_idx_8x1024,
    int32_t* out_tokens_8, int T, cudaStream_t stream) {
  if (w.K != 2048 || w.K_bits != 8 || T < 1 || T > 8) return cudaErrorInvalidValue;
  cudaError_t e = q4_dense_lnord_rot_in(x_f32, w.sg_in, ws.d_lno_qx, ws.d_lno_alpha, T, 2048, false, stream);
  if (e != cudaSuccess) return e;
  const int ctas = std::min(1024, dt_sm_count() * 6);
  k_dt_lm_head_lnord_k8_m8_1020<<<ctas, 128, 0, stream>>>(
      w.lno, w.lut8, w.tau, ws.d_lno_qx, ws.d_lno_alpha,
      logits_8_opt, cta_val_8x1024, cta_idx_8x1024, w.N, T);
  e = cudaGetLastError();
  if (e != cudaSuccess) return e;
  k_dt_lm_argmax_stage2_m8<<<dim3(1, T), 256, 0, stream>>>(cta_val_8x1024, cta_idx_8x1024, ctas, out_tokens_8);
  return cudaGetLastError();
}

}  // namespace yskn_q4
