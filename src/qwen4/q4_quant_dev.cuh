// SPDX-License-Identifier: Apache-2.0
// YASAKANI Qwen4-35B-A3B Blackwell Native FP4 (sm_120a F2FP.E2M1) & __dp4a Q8_32 Device Primitives
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#if defined(__CUDACC__) || defined(__HIP_PLATFORM_AMD__) || defined(YSKN_HIP) || defined(__HIPCC__)
#include <mma.h>
#endif
#include <cstdint>
#include <cstdlib>
#include <cstring>

// ---- Unified Qwen4 V100 (sm_70) / AMD ROCm HIP (gfx1100/gfx1201) / Simulation Preprocessor Contract ----
#ifndef Q4_IS_HIP
#  if defined(__HIP_PLATFORM_AMD__) || defined(YSKN_HIP)
#    define Q4_IS_HIP 1
#  else
#    define Q4_IS_HIP 0
#  endif
#endif
#ifndef Q4_NO_PTX
#  if Q4_IS_HIP || defined(YSKN_FORCE_AMD_SIM_PATH)
#    define Q4_NO_PTX 1
#  else
#    define Q4_NO_PTX 0
#  endif
#endif
#ifndef Q4_PORTABLE_BF16
#  if Q4_NO_PTX || defined(YSKN_FORCE_SM70_PATH) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800)
#    define Q4_PORTABLE_BF16 1
#  else
#    define Q4_PORTABLE_BF16 0
#  endif
#endif
#ifndef Q4_HAS_SM80
#  if !Q4_NO_PTX && !defined(YSKN_FORCE_SM70_PATH) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
#    define Q4_HAS_SM80 1
#  else
#    define Q4_HAS_SM80 0
#  endif
#endif
#ifndef Q4_HAS_SM89
#  if !Q4_NO_PTX && !defined(YSKN_FORCE_SM70_PATH) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
#    define Q4_HAS_SM89 1
#  else
#    define Q4_HAS_SM89 0
#  endif
#endif
#ifndef Q4_HAS_SM90
#  if !Q4_NO_PTX && !defined(YSKN_FORCE_SM70_PATH) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
#    define Q4_HAS_SM90 1
#  else
#    define Q4_HAS_SM90 0
#  endif
#endif
#ifndef Q4_HAS_SM120
#  if !Q4_NO_PTX && !defined(YSKN_FORCE_SM70_PATH) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
#    define Q4_HAS_SM120 1
#  else
#    define Q4_HAS_SM120 0
#  endif
#endif

namespace yskn_q4 {

// ---- Bit-Exact Portable BF16 & FP8 E4M3FN Conversion Primitives (sm_70 / sm_80+ / AMD HIP) ----
__device__ __forceinline__ float q4_bf16_u16_to_f32(uint16_t u) {
  return __uint_as_float(static_cast<uint32_t>(u) << 16);
}

__device__ __forceinline__ uint16_t q4_f32_to_bf16_u16(float f) {
#if !Q4_PORTABLE_BF16 && Q4_HAS_SM80
  return __bfloat16_as_ushort(__float2bfloat16_rn(f));
#else
  uint32_t u = __float_as_uint(f);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
#endif
}

__device__ __forceinline__ uint32_t q4_pack_bf16x2_u32(float lo, float hi) {
#if !Q4_PORTABLE_BF16 && Q4_HAS_SM80
  const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  uint32_t r;
  memcpy(&r, &v, 4);
  return r;
#else
  return static_cast<uint32_t>(q4_f32_to_bf16_u16(lo)) |
         (static_cast<uint32_t>(q4_f32_to_bf16_u16(hi)) << 16);
#endif
}

__device__ __forceinline__ float q4_bf16_to_f32(__nv_bfloat16 b) {
  uint16_t u;
  memcpy(&u, &b, 2);
  return q4_bf16_u16_to_f32(u);
}

__device__ __forceinline__ __nv_bfloat16 q4_f32_to_bf16(float f) {
  const uint16_t u = q4_f32_to_bf16_u16(f);
  __nv_bfloat16 b;
  memcpy(&b, &u, 2);
  return b;
}

__device__ __forceinline__ __half q4_bf16_u16_to_half(uint16_t u) {
  const float f = q4_bf16_u16_to_f32(u);
  return __float2half_rn(fminf(fmaxf(f, -65504.0f), 65504.0f));
}

// Bit-exact RNE saturate FP32 -> OCP FP8 E4M3FN (matches __nv_fp8_e4m3(__NV_SATFINITE) on sm_89+)
__device__ __forceinline__ uint8_t q4_f32_to_e4m3_u8(float x) {
#if Q4_HAS_SM89
  __nv_fp8_e4m3 q8(x);
  return q8.__x;
#else
  const uint32_t u = __float_as_uint(x);
  const uint8_t sign = static_cast<uint8_t>((u >> 24) & 0x80u);
  const uint32_t abs_u = u & 0x7FFFFFFFu;
  if (abs_u > 0x7F800000u) return static_cast<uint8_t>(sign | 0x7Fu);  // NaN
  if (abs_u >= 0x43E00000u) return static_cast<uint8_t>(sign | 0x7Eu); // >= 448.0f -> saturate
  if (abs_u >= 0x3C800000u) {
    // Normal E4M3FN (|x| >= 2^-6): exp bias 127 -> 7 (subtract 120)
    const uint32_t e4 = (abs_u >> 23) - 120u;
    const uint32_t mant = abs_u & 0x7FFFFFu;
    const uint32_t val = (e4 << 23) | mant;
    const uint32_t rb = 0x7FFFFu + ((val >> 20) & 1u);
    uint32_t r = (val + rb) >> 20;
    if (r > 0x7Eu) r = 0x7Eu;
    return static_cast<uint8_t>(sign | r);
  }
  if (abs_u < 0x3A800000u) return sign;  // < 2^-10 -> rounds to +/-0
  const uint32_t m = static_cast<uint32_t>(__float2int_rn(fabsf(x) * 512.0f));
  return static_cast<uint8_t>(sign | m);
#endif
}

// Host-side runtime SM80+ capability check (false on HIP, forced V100/AMD sim, YSKN_VOLTA_PATH=1, CC<8, or PTX<80)
template <typename KernelFn>
inline bool q4_runtime_has_sm80(KernelFn probe_fn) {
#if defined(YSKN_HIP_RDNA4) && !defined(YSKN_FORCE_AMD_SIM_PATH)
  (void)probe_fn;
  return true;   // RDNA 4: the tensor-core kernels run on gfx12 WMMA (src/hip/qwen4/q4_hip.h)
#elif Q4_IS_HIP || defined(YSKN_FORCE_SM70_PATH) || defined(YSKN_FORCE_AMD_SIM_PATH)
  (void)probe_fn;
  return false;
#else
  static int s_cached = -1;
  if (s_cached < 0) {
    const char* ve = std::getenv("YSKN_VOLTA_PATH");
    if (ve && ve[0] && ve[0] != '0') {
      s_cached = 0;
    } else {
      int dev = 0, major = 0;
      bool ok = (cudaGetDevice(&dev) == cudaSuccess &&
                 cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                 major >= 8);
      if (ok) {
        cudaFuncAttributes fa{};
        if (cudaFuncGetAttributes(&fa, probe_fn) == cudaSuccess) {
          if (fa.ptxVersion > 0 && fa.ptxVersion < 80) ok = false;
        } else {
          (void)cudaGetLastError();
        }
      }
      s_cached = ok ? 1 : 0;
    }
  }
  return s_cached == 1;
#endif
}

// Host-side runtime check for V100 (sm_70) / AMD HIP / virtual-silicon WMMA kernels.
// Returns true iff the compiled binary actually contains the !Q4_HAS_SM80 WMMA path for the active device.
// Leaves sm_86/89/120a release binaries 100% untouched while enabling native V100 sm_70, AMD gfx11/gfx12,
// and -DYSKN_Q4_FORCE_SM70_SIM=ON / -DYSKN_Q4_FORCE_AMD_SIM=ON virtual-silicon execution.
template <typename KernelFn>
inline bool q4_runtime_use_wmma(KernelFn wmma_fn) {
#if defined(YSKN_HIP_RDNA4) && !defined(YSKN_FORCE_AMD_SIM_PATH)
  (void)wmma_fn;
  return false;  // RDNA 4 sets Q4_HAS_SM80=1 and dispatches its dedicated gfx12 WMMA kernels instead of !Q4_HAS_SM80 fallbacks
#elif Q4_IS_HIP || defined(YSKN_FORCE_SM70_PATH) || defined(YSKN_FORCE_AMD_SIM_PATH)
  (void)wmma_fn;
  return true;
#else
  static int s_cached = -1;
  if (s_cached < 0) {
    int dev = 0, major = 0;
    bool use = false;
    if (cudaGetDevice(&dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) {
      if (major < 8) {
        use = true;
      } else {
        cudaFuncAttributes fa{};
        if (cudaFuncGetAttributes(&fa, wmma_fn) == cudaSuccess) {
          if (fa.ptxVersion > 0 && fa.ptxVersion < 80) use = true;
        } else {
          (void)cudaGetLastError();
        }
      }
    }
    s_cached = use ? 1 : 0;
  }
  return s_cached == 1;
#endif
}

__device__ __forceinline__ float q4_warp_sum(float v) {
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__device__ __forceinline__ float q4_warp_max(float v) {
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}

#if defined(YSKN_HIP_RDNA4)
#include "../hip/qwen4/q4_quant_dev_hip.inc"
#else
// Cache-streaming PTX loads (L1::no_allocate + L2::256B prefetch for reused/shared weights on Blackwell!)
__device__ __forceinline__ uint4 q4_ldl2pf_u4(const uint4* p) {
#if Q4_HAS_SM90
  uint4 r;
  asm volatile("ld.global.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
#else
  return __ldg(p);
#endif
}

// L2 Evict-First streaming PTX loads for one-shot routed MoE weights (sm_90+ guarded!):
// Bypasses L1 AND marks L2 cache lines evict-first so RTX 5090's 96 MB L2 keeps activations,
// GDN states, shared/dense weights, router weights, and DFlash2 hot across all 40 layers!
__device__ __forceinline__ uint4 q4_ld_evict_u4(const uint4* p) {
#if Q4_HAS_SM90
  uint4 r;
  asm volatile(
      "{ .reg .b64 pol; "
      "  createpolicy.fractional.L2::evict_first.b64 pol, 1.0; "
      "  ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4], pol; }"
      : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
#elif !Q4_NO_PTX
  uint4 r;
  asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
#else
  return *p;
#endif
}

__device__ __forceinline__ uint2 q4_ld_evict_u2(const uint2* p) {
#if Q4_HAS_SM90
  uint2 r;
  asm volatile(
      "{ .reg .b64 pol; "
      "  createpolicy.fractional.L2::evict_first.b64 pol, 1.0; "
      "  ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v2.u32 {%0,%1}, [%2], pol; }"
      : "=r"(r.x), "=r"(r.y) : "l"(p));
  return r;
#elif !Q4_NO_PTX
  uint2 r;
  asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p));
  return r;
#else
  return *p;
#endif
}

__device__ __forceinline__ uint32_t q4_ld_evict_u32(const uint32_t* p) {
#if Q4_HAS_SM90
  uint32_t r;
  asm volatile(
      "{ .reg .b64 pol; "
      "  createpolicy.fractional.L2::evict_first.b64 pol, 1.0; "
      "  ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.u32 %0, [%1], pol; }"
      : "=r"(r) : "l"(p));
  return r;
#elif !Q4_NO_PTX
  uint32_t r;
  asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(r) : "l"(p));
  return r;
#else
  return *p;
#endif
}

// Non-hoistable read-only loads (`asm volatile ld.global.nc`) for static weights prefetched BEFORE q4_pdl_wait()!
__device__ __forceinline__ float4 q4_ldro_f4(const float4* p) {
#if !Q4_NO_PTX
  float4 r;
  asm volatile("ld.global.nc.v4.f32 {%0,%1,%2,%3}, [%4];"
               : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(p));
  return r;
#else
  return __ldg(p);
#endif
}

__device__ __forceinline__ int32_t q4_ldro_s8(const int8_t* p) {
#if !Q4_NO_PTX
  int32_t r;
  asm volatile("ld.global.nc.s8 %0, [%1];" : "=r"(r) : "l"(p));
  return r;
#else
  return static_cast<int32_t>(__ldg(p));
#endif
}

// Preload 16 H512 {+1,-1} signs into a 16-bit mask BEFORE q4_pdl_wait() (1 reg instead of 16 float regs!).
__device__ __forceinline__ uint32_t q4_load_sign16_mask(const int8_t* __restrict__ sp, int lane) {
  if (!sp) return 0u;
  uint32_t mask = 0u;
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int32_t s = q4_ldro_s8(sp + lane + 32 * i);
    mask |= (static_cast<uint32_t>(s) >> 31) << i;
  }
  return mask;
}

// IEEE-754 bit-exact multiply by +/-1 encoded in sign mask bit `i` (0 I2F, 0 FMUL!).
__device__ __forceinline__ float q4_apply_sign_bit(float v, uint32_t mask, int i) {
  const uint32_t flip = (mask << (31 - i)) & 0x80000000u;
  return __uint_as_float(__float_as_uint(v) ^ flip);
}

// 4-SHFL in-warp 4x4 uint32 transpose across sub-group lanes `tig = lane & 3` (replaces 16-SHFL pick4!).
__device__ __forceinline__ uint4 q4_transpose4x4_u4(uint4 v, int tig) {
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

__device__ __forceinline__ int4 q4_ldl2pf_i4(const int4* p) {
#if Q4_HAS_SM90
  int4 r;
  asm volatile("ld.global.L1::no_allocate.L2::256B.v4.s32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
#else
  return __ldg(p);
#endif
}

__device__ __forceinline__ uint4 q4_ldcs_u4(const uint4* p) {
  return q4_ldl2pf_u4(p);
}

__device__ __forceinline__ int4 q4_ldcs_i4(const int4* p) {
  return q4_ldl2pf_i4(p);
}

__device__ __forceinline__ uint2 q4_ldcs_u2(const uint2* p) {
#if !Q4_NO_PTX
  uint2 r;
  asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p));
  return r;
#else
  return *p;
#endif
}

__device__ __forceinline__ uint32_t q4_ldl2pf_u32(const uint32_t* p) {
#if Q4_HAS_SM90
  uint32_t r;
  asm volatile("ld.global.L1::no_allocate.L2::256B.u32 %0, [%1];" : "=r"(r) : "l"(p));
  return r;
#else
  return __ldg(p);
#endif
}

__device__ __forceinline__ float q4_ldl2pf_f32(const float* p) {
#if Q4_HAS_SM90
  float r;
  asm volatile("ld.global.L1::no_allocate.L2::256B.f32 %0, [%1];" : "=f"(r) : "l"(p));
  return r;
#elif !Q4_NO_PTX
  float r;
  asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(r) : "l"(p));
  return r;
#else
  return *p;
#endif
}

__device__ __forceinline__ void q4_stcs_f32(float* p, float v) {
#if !Q4_NO_PTX
  asm volatile("st.global.cs.f32 [%0], %1;" : : "l"(p), "f"(v));
#else
  *p = v;
#endif
}

__device__ __forceinline__ uint16_t q4_ldcs_u16(const uint16_t* p) {
  return __ldg(p);  // scales are tiny & reused across rows/cache-lines -> __ldg is faster (matches q4_moe_turbo!)
}

__device__ __forceinline__ uint8_t q4_ldcs_u8(const uint8_t* p) {
  return __ldg(p);
}

// Coherent L1+L2 cache-all loads for mutable activation buffers read AFTER q4_pdl_wait().
// CRITICAL on Blackwell PDL: `__ldg` (`ld.global.nc`) uses the non-coherent read-only cache which
// can return STALE data from a previous layer when scratch buffers are reused across PDL-overlapped kernels!
// `ld.global.ca` caches in coherent L1 at full broadcast speed AND stays 100% coherent across `griddepcontrol.wait`!
__device__ __forceinline__ uint4 q4_ldca_u4(const uint4* p) {
#if !Q4_NO_PTX
  uint4 r;
  asm volatile("ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
#else
  return *p;
#endif
}
__device__ __forceinline__ float4 q4_ldca_f4(const float4* p) {
#if !Q4_NO_PTX
  float4 r;
  asm volatile("ld.global.ca.v4.f32 {%0,%1,%2,%3}, [%4];"
               : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(p));
  return r;
#else
  return *p;
#endif
}
__device__ __forceinline__ float2 q4_ldca_f2(const float2* p) {
#if !Q4_NO_PTX
  float2 r;
  asm volatile("ld.global.ca.v2.f32 {%0,%1}, [%2];"
               : "=f"(r.x), "=f"(r.y) : "l"(p));
  return r;
#else
  return *p;
#endif
}
__device__ __forceinline__ float q4_ldca_f32(const float* p) {
#if !Q4_NO_PTX
  float r;
  asm volatile("ld.global.ca.f32 %0, [%1];" : "=f"(r) : "l"(p));
  return r;
#else
  return *p;
#endif
}
__device__ __forceinline__ uint32_t q4_ldca_u32(const uint32_t* p) {
#if !Q4_NO_PTX
  uint32_t r;
  asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(r) : "l"(p));
  return r;
#else
  return *p;
#endif
}
__device__ __forceinline__ int32_t q4_ldca_i32(const int32_t* p) {
#if !Q4_NO_PTX
  int32_t r;
  asm volatile("ld.global.ca.s32 %0, [%1];" : "=r"(r) : "l"(p));
  return r;
#else
  return *p;
#endif
}
__device__ __forceinline__ uint64_t q4_ldca_u64(const uint64_t* p) {
#if !Q4_NO_PTX
  uint64_t r;
  asm volatile("ld.global.ca.u64 %0, [%1];" : "=l"(r) : "l"(p));
  return r;
#else
  return *p;
#endif
}
__device__ __forceinline__ int4 q4_ldca_i4(const int4* p) {
#if !Q4_NO_PTX
  int4 r;
  asm volatile("ld.global.ca.v4.s32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
#else
  return *p;
#endif
}

// L2-coherent (L1-bypass) loads for mutable buffers prefetched BEFORE q4_pdl_wait()!
__device__ __forceinline__ float q4_ldcg_f32(const float* p) {
#if !Q4_NO_PTX
  float r;
  asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(r) : "l"(p));
  return r;
#else
  return *p;
#endif
}
__device__ __forceinline__ uint32_t q4_ldcg_u32(const uint32_t* p) {
#if !Q4_NO_PTX
  uint32_t r;
  asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(r) : "l"(p));
  return r;
#else
  return *p;
#endif
}
__device__ __forceinline__ int32_t q4_ldcg_i32(const int32_t* p) {
#if !Q4_NO_PTX
  int32_t r;
  asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(r) : "l"(p));
  return r;
#else
  return *p;
#endif
}
__device__ __forceinline__ float4 q4_ldcg_f4(const float4* p) {
#if !Q4_NO_PTX
  float4 r;
  asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];"
               : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(p));
  return r;
#else
  return *p;
#endif
}

// Blackwell / Hopper Programmatic Dependent Launch (PDL) primitives
// CRITICAL: `::: "memory"` clobber is MANDATORY so NVCC/LLVM never hoists loads above wait or sinks stores below trigger!
__device__ __forceinline__ void q4_pdl_trigger() {
#if Q4_HAS_SM90
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ void q4_pdl_wait() {
#if Q4_HAS_SM90
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
#endif  // YSKN_HIP_RDNA4

// PDL domain bits for runtime verification/bisect:
//   bit0(1)=HC, bit1(2)=GDN, bit2(4)=QSA, bit3(8)=Linear/Router/Head, bit4(16)=MoE_W13_W2, bit5(32)=Argmax
extern int g_q4_pdl_mask;
inline int q4_pdl_mask() {
#if Q4_IS_HIP || defined(YSKN_FORCE_SM70_PATH) || defined(YSKN_FORCE_AMD_SIM_PATH)
  g_q4_pdl_mask = 0;
  return 0;
#else
  if (g_q4_pdl_mask < 0) {
    const char* no = std::getenv("Q4_NO_PDL");
    const char* ve = std::getenv("YSKN_VOLTA_PATH");
    if ((no && no[0] == '1') || (ve && ve[0] && ve[0] != '0')) {
      g_q4_pdl_mask = 0;
    } else {
      const char* m = std::getenv("Q4_PDL_MASK");
      if (m) {
        g_q4_pdl_mask = std::atoi(m);
      } else {
        int dev = 0, cc_major = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cc_major < 9) {
          g_q4_pdl_mask = 0;
        } else {
          g_q4_pdl_mask = 63;
        }
      }
    }
  }
  return g_q4_pdl_mask;
#endif
}

inline bool q4_pdl_enabled(int domain_bit) {
#if Q4_IS_HIP || defined(YSKN_FORCE_SM70_PATH) || defined(YSKN_FORCE_AMD_SIM_PATH)
  (void)domain_bit;
  return false;
#else
  const int mask = q4_pdl_mask();
  return mask != 0 && (domain_bit == 0 || (mask & domain_bit) != 0);
#endif
}

template <int DomainBit = 0, typename KernelFn, typename... Args>
inline void q4_launch_pdl(dim3 grid, dim3 block, size_t smem, cudaStream_t s, KernelFn fn, Args... args) {
#if Q4_IS_HIP || defined(YSKN_FORCE_SM70_PATH) || defined(YSKN_FORCE_AMD_SIM_PATH)
  fn<<<grid, block, smem, s>>>(args...);
#else
  if (!q4_pdl_enabled(DomainBit)) {
    fn<<<grid, block, smem, s>>>(args...);
    return;
  }
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = s;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, fn, args...);
#endif
}

// CUDA-Graph-safe sense-reversing GPU-scope barrier (zero host reset across infinite graph replays!).
// Requires gridDim.x == n_ctas <= max_resident_ctas (e.g. <= num_sms).
// Each barrier site uses a dedicated pair (bar_cnt, bar_gen) spaced >= 128B apart.
#if defined(YSKN_HIP_RDNA4)
#include "../hip/qwen4/q4_gpu_barrier_hip.inc"
#else
__device__ __forceinline__ void q4_gpu_barrier(int32_t* bar_cnt, int32_t* bar_gen, int n_ctas) {
  __syncthreads();
  if (threadIdx.x == 0) {
#if !Q4_NO_PTX
    int32_t cur_gen;
    asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(cur_gen) : "l"(bar_gen));
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
    const int32_t arrived = atomicAdd(bar_cnt, 1) + 1;
    if (arrived == n_ctas) {
      *bar_cnt = 0;
      asm volatile("st.release.gpu.global.s32 [%0], %1;" :: "l"(bar_gen), "r"(cur_gen + 1) : "memory");
    } else {
      int32_t g;
      do {
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(g) : "l"(bar_gen));
      } while (g == cur_gen);
    }
#elif Q4_IS_HIP
    const int32_t cur_gen = __hip_atomic_load(bar_gen, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
    const int32_t arrived =
        __hip_atomic_fetch_add(bar_cnt, 1, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1;
    if (arrived == n_ctas) {
      __hip_atomic_store(bar_cnt, 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      __hip_atomic_store(bar_gen, cur_gen + 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    } else {
      int32_t g;
      do {
        g = __hip_atomic_load(bar_gen, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
        if (g == cur_gen) {
#if defined(__HIP_DEVICE_COMPILE__)
          __builtin_amdgcn_s_sleep(1);
#endif
        }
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
#endif  // YSKN_HIP_RDNA4

__device__ __forceinline__ float q4_e4m3_f32(uint8_t b) {
  const uint16_t h = uint16_t(((uint32_t(b) & 0x80u) << 8) | ((uint32_t(b) & 0x7Fu) << 7));
  return __half2float(__ushort_as_half(h)) * 256.0f;
}

// Decode 2 consecutive E4M3FN scale bytes into float2 (Blackwell F2FP or portable bit-shift)
__device__ __forceinline__ float2 q4_e4m3x2_f2(uint16_t s16) {
#if Q4_HAS_SM120
  uint32_t h2u;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2u) : "h"(s16));
  __half2 h2;
  memcpy(&h2, &h2u, 4);
  return __half22float2(h2);
#else
  return make_float2(q4_e4m3_f32(uint8_t(s16 & 0xFFu)), q4_e4m3_f32(uint8_t(s16 >> 8)));
#endif
}

__device__ __forceinline__ uint16_t q4_e2m1_h16_sw(uint32_t nib) {
  const uint32_t n = nib & 7u;
  const uint32_t mag = (n < 2u) ? (n ? 0x3800u : 0u) : ((n << 9) + 0x3800u);
  return static_cast<uint16_t>(mag | ((nib & 8u) << 12));
}

__device__ __forceinline__ __half2 q4_e2m1x2_h2_sw(uint32_t byte) {
  return __halves2half2(__ushort_as_half(q4_e2m1_h16_sw(byte)),
                        __ushort_as_half(q4_e2m1_h16_sw(byte >> 4)));
}

__device__ __forceinline__ float q4_e2m1_sw(uint32_t nib) {
  const uint32_t n = nib & 7u;
  const uint32_t bits = (n < 2u) ? (n ? 0x3f000000u : 0u) : ((n << 22) + 0x3f000000u);
  return __uint_as_float(bits | ((nib & 8u) << 28));
}

// Dot product of 16 NVFP4 weights (uint2 = 8 bytes) with 16 FP16 activations (8 x __half2 = 2 x uint4)
// On RTX 5090 (sm_120a): compiles to 8x F2FP.F16.E2M1.UNPACK_B + 8x HFMA2 (zero shifts/masks!)
// On V100 (sm_70) / AMD RDNA 3/4: compiles to 8x HFMA2 / v_pk_fma_f16 (bit-exact with sm_120a!)
__device__ __forceinline__ float q4_fp4_dot16_h2(uint2 w64, const __half2* x8) {
#if Q4_HAS_SM120
  uint32_t h0, h1, h2, h3, h4, h5, h6, h7;
  asm("{ .reg .b8 b0, b1, b2, b3;         \n"
      "  mov.b32 {b0, b1, b2, b3}, %4;    \n"
      "  cvt.rn.f16x2.e2m1x2 %0, b0;      \n"
      "  cvt.rn.f16x2.e2m1x2 %1, b1;      \n"
      "  cvt.rn.f16x2.e2m1x2 %2, b2;      \n"
      "  cvt.rn.f16x2.e2m1x2 %3, b3;     }\n"
      : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3) : "r"(w64.x));
  asm("{ .reg .b8 b0, b1, b2, b3;         \n"
      "  mov.b32 {b0, b1, b2, b3}, %4;    \n"
      "  cvt.rn.f16x2.e2m1x2 %0, b0;      \n"
      "  cvt.rn.f16x2.e2m1x2 %1, b1;      \n"
      "  cvt.rn.f16x2.e2m1x2 %2, b2;      \n"
      "  cvt.rn.f16x2.e2m1x2 %3, b3;     }\n"
      : "=r"(h4), "=r"(h5), "=r"(h6), "=r"(h7) : "r"(w64.y));

  __half2 w0, w1, w2, w3, w4, w5, w6, w7;
  memcpy(&w0, &h0, 4); memcpy(&w1, &h1, 4); memcpy(&w2, &h2, 4); memcpy(&w3, &h3, 4);
  memcpy(&w4, &h4, 4); memcpy(&w5, &h5, 4); memcpy(&w6, &h6, 4); memcpy(&w7, &h7, 4);

  __half2 a0 = __hmul2(w0, x8[0]);
  __half2 a1 = __hmul2(w1, x8[1]);
  a0 = __hfma2(w2, x8[2], a0);
  a1 = __hfma2(w3, x8[3], a1);
  a0 = __hfma2(w4, x8[4], a0);
  a1 = __hfma2(w5, x8[5], a1);
  a0 = __hfma2(w6, x8[6], a0);
  a1 = __hfma2(w7, x8[7], a1);
  __half2 s = __hadd2(a0, a1);
  return __half2float(s.x) + __half2float(s.y);
#else
  __half2 a0 = __hmul2(q4_e2m1x2_h2_sw(w64.x),       x8[0]);
  __half2 a1 = __hmul2(q4_e2m1x2_h2_sw(w64.x >> 8),  x8[1]);
  a0 = __hfma2(q4_e2m1x2_h2_sw(w64.x >> 16), x8[2], a0);
  a1 = __hfma2(q4_e2m1x2_h2_sw(w64.x >> 24), x8[3], a1);
  a0 = __hfma2(q4_e2m1x2_h2_sw(w64.y),       x8[4], a0);
  a1 = __hfma2(q4_e2m1x2_h2_sw(w64.y >> 8),  x8[5], a1);
  a0 = __hfma2(q4_e2m1x2_h2_sw(w64.y >> 16), x8[6], a0);
  a1 = __hfma2(q4_e2m1x2_h2_sw(w64.y >> 24), x8[7], a1);
  const __half2 s = __hadd2(a0, a1);
  return __half2float(s.x) + __half2float(s.y);
#endif
}

// Register-direct version taking 2x uint4 (16 FP16 activations) -> guarantees 0 local stack/spills!
__device__ __forceinline__ float q4_fp4_dot16_h2_u4(uint32_t w0_u, uint32_t w1_u, uint4 xa, uint4 xb) {
  __half2 xr[8];
  memcpy(&xr[0], &xa, 16);
  memcpy(&xr[4], &xb, 16);
  return q4_fp4_dot16_h2(make_uint2(w0_u, w1_u), xr);
}

__device__ __forceinline__ float q4_halfwarp_sum(float v) {
  #pragma unroll
  for (int o = 8; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

// Dot product of 32 NVFP4 weights (uint4 = 16 B) + 2 E4M3 scales (uint16_t) with 32 FP16 activations
__device__ __forceinline__ float q4_fp4_dot32_h2(uint4 w128, uint16_t s16, const __half2* x16) {
  const float2 sc = q4_e4m3x2_f2(s16);
  const float d0 = q4_fp4_dot16_h2(make_uint2(w128.x, w128.y), x16);
  const float d1 = q4_fp4_dot16_h2(make_uint2(w128.z, w128.w), x16 + 8);
  return d0 * sc.x + d1 * sc.y;
}

// Same as above, loading 32 FP16 activations via 4x uint4 (64B) coherent L1 (ca) after griddepcontrol.wait!
__device__ __forceinline__ float q4_fp4_dot32_h2_ldg(uint4 w128, uint16_t s16, const __half2* __restrict__ x16_g) {
  const uint4* x4 = reinterpret_cast<const uint4*>(x16_g);
  const uint4 v0 = q4_ldca_u4(x4 + 0);
  const uint4 v1 = q4_ldca_u4(x4 + 1);
  const uint4 v2 = q4_ldca_u4(x4 + 2);
  const uint4 v3 = q4_ldca_u4(x4 + 3);
  const float2 sc = q4_e4m3x2_f2(s16);
  return fmaf(q4_fp4_dot16_h2_u4(w128.x, w128.y, v0, v1), sc.x,
              q4_fp4_dot16_h2_u4(w128.z, w128.w, v2, v3) * sc.y);
}

// Cooperative 256-thread load of float X[K] -> SMEM __half2 s_xh[K/2] (100% coalesced float4 loads)
__device__ __forceinline__ void q4_load_x_h2_smem(const float* __restrict__ X, __half2* __restrict__ s_xh, int K) {
  const float4* x4 = reinterpret_cast<const float4*>(X);
  uint2* d2 = reinterpret_cast<uint2*>(s_xh);
  const int n4 = K >> 2;
  for (int i = threadIdx.x; i < n4; i += blockDim.x) {
    const float4 v = x4[i];
    const __half2 h0 = __float22half2_rn(make_float2(v.x, v.y));
    const __half2 h1 = __float22half2_rn(make_float2(v.z, v.w));
    uint2 out;
    memcpy(&out.x, &h0, 4);
    memcpy(&out.y, &h1, 4);
    d2[i] = out;
  }
}

// Cooperative 256-thread (8-warp) on-the-fly Q8_32 activation quantizer into SMEM:
//   s_qx[K/4] (int32_t packed 4x int8), s_xsc[K/32] (float per-block scale)
__device__ __forceinline__ void q4_quant_x_q8_smem(
    const float* X, int32_t* __restrict__ s_qx, float* __restrict__ s_xsc, int K) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int nwarps = blockDim.x >> 5;
  const int blks = K >> 5;
  for (int b = warp; b < blks; b += nwarps) {
    const float v = q4_ldca_f32(X + b * 32 + lane);
    const float am = q4_warp_max(fabsf(v));
    const float sc = am * (1.0f / 127.0f);
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    const int qi = max(-127, min(127, __float2int_rn(v * inv)));
    const uint32_t q0 = uint32_t(qi) & 0xFFu;
    const uint32_t q1 = __shfl_down_sync(0xffffffffu, q0, 1);
    const uint32_t q2 = __shfl_down_sync(0xffffffffu, q0, 2);
    const uint32_t q3 = __shfl_down_sync(0xffffffffu, q0, 3);
    if ((lane & 3) == 0) {
      s_qx[b * 8 + (lane >> 2)] = int32_t(q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
    }
    if (lane == 0) s_xsc[b] = sc;
  }
}

// ---- Portable V100 (sm_70) & AMD RDNA 3/4 (gfx11/gfx12) INT8 dp4a/sudot4 + FP16 WMMA Primitives ----

// Fast signed int8x4 dot-product-accumulate:
//   - CUDA (sm_70+ & virtual-silicon sim): __dp4a -> IDP.4A.S8.S8
//   - AMD RDNA 3/4 (gfx11/gfx12):          __builtin_amdgcn_sudot4 -> v_dot4_i32_iu8
//   - AMD CDNA/GCN (gfx906..gfx942):       __builtin_amdgcn_sdot4  -> v_dot4_i32_i8
__device__ __forceinline__ int q4_dp4a_s8(int a, int b, int c) {
#if Q4_IS_HIP
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || \
    defined(__gfx1200__) || defined(__gfx1201__)
  return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#elif defined(__gfx906__) || defined(__gfx908__) || defined(__gfx90a__) || defined(__gfx942__)
  return __builtin_amdgcn_sdot4(a, b, c, false);
#else
  return __dp4a(a, b, c);
#endif
#else
  return __dp4a(a, b, c);
#endif
}

__device__ __forceinline__ int q4_sdot4(int a, int b, int c) {
  return q4_dp4a_s8(a, b, c);
}

// __dp4a / v_dot4 dot product of 32 int8 weights (2x int4) with 32 packed int8 activations
__device__ __forceinline__ int q4_dp4a_32(int4 w0, int4 w1, int4 x0, int4 x1) {
  int d = 0;
  d = q4_dp4a_s8(w0.x, x0.x, d);
  d = q4_dp4a_s8(w0.y, x0.y, d);
  d = q4_dp4a_s8(w0.z, x0.z, d);
  d = q4_dp4a_s8(w0.w, x0.w, d);
  d = q4_dp4a_s8(w1.x, x1.x, d);
  d = q4_dp4a_s8(w1.y, x1.y, d);
  d = q4_dp4a_s8(w1.z, x1.z, d);
  d = q4_dp4a_s8(w1.w, x1.w, d);
  return d;
}

#if Q4_IS_HIP || !Q4_HAS_SM80
// 4-lane sub-group reduce-scatter for delayed-reduction dp4a (3 SHFLs total per 4 accumulators):
//   lane tig in {0,1,2,3} receives sum_{k=0..3} v_{tig} across the 4-lane sub-group.
__device__ __forceinline__ int q4_reduce_scatter4_i32(int v0, int v1, int v2, int v3, int tig) {
  const bool p = (tig & 1) != 0;
  const int s0 = __shfl_xor_sync(0xffffffffu, p ? v0 : v1, 1);
  const int a0 = (p ? v1 : v0) + s0;
  const int s2 = __shfl_xor_sync(0xffffffffu, p ? v2 : v3, 1);
  const int a2 = (p ? v3 : v2) + s2;
  const bool q = (tig & 2) != 0;
  const int su = __shfl_xor_sync(0xffffffffu, q ? a0 : a2, 2);
  return (q ? a2 : a0) + su;
}

// Bit-exact 5-op packed int8x4 -> 2x __half2 converter (100% lossless for all int8 in [-128, 127]):
//   IEEE-754 FP16 magic bias 1024.0h (0x6400) + -1152.0h (0xE480):
//     half(0x6400 | (x ^ 0x80)) + half(-1152.0) == half(x).
__device__ __forceinline__ void q4_i8x4_to_h2x2(uint32_t packed_s8x4, __half2& h01, __half2& h23) {
  const uint32_t u = packed_s8x4 ^ 0x80808080u;
#if !Q4_NO_PTX
  const uint32_t p01 = __byte_perm(u, 0x64006400u, 0x7150u);
  const uint32_t p23 = __byte_perm(u, 0x64006400u, 0x7352u);
#elif Q4_IS_HIP && defined(__HIP_DEVICE_COMPILE__)
  const uint32_t p01 = __builtin_amdgcn_perm(0x64006400u, u, 0x07010500u);
  const uint32_t p23 = __builtin_amdgcn_perm(0x64006400u, u, 0x07030502u);
#else
  const uint32_t p01 = 0x64006400u | (u & 0x000000FFu) | ((u & 0x0000FF00u) << 8);
  const uint32_t p23 = 0x64006400u | ((u >> 16) & 0x000000FFu) | ((u >> 8) & 0x00FF0000u);
#endif
  const uint32_t neg = 0xE480E480u;  // {-1152.0h, -1152.0h}
  __half2 t01, t23, bias;
  memcpy(&t01, &p01, 4);
  memcpy(&t23, &p23, 4);
  memcpy(&bias, &neg, 4);
  h01 = __hadd2(t01, bias);
  h23 = __hadd2(t23, bias);
}

// Clamped FP32x2 -> __half2 (NaN/Inf-safe for FP16 WMMA inputs on V100 & RDNA 3/4)
__device__ __forceinline__ __half2 q4_f32x2_to_h2(float f0, float f1) {
  const float c0 = fminf(fmaxf(f0, -65504.0f), 65504.0f);
  const float c1 = fminf(fmaxf(f1, -65504.0f), 65504.0f);
#if Q4_IS_HIP
  return __halves2half2(__float2half_rn(c0), __float2half_rn(c1));
#else
  return __floats2half2_rn(c0, c1);
#endif
}

// Clamped packed BF16x2 -> __half2 for FP16 WMMA on V100 & RDNA 3/4
__device__ __forceinline__ __half2 q4_bf16x2_to_h2(uint32_t bf2) {
  return q4_f32x2_to_h2(__uint_as_float(bf2 << 16), __uint_as_float(bf2 & 0xFFFF0000u));
}

// Scaled packed int8x4 -> 2x __half2 (FP32 scale avoids FP16 subnormal precision loss when |sc| < 1e-4)
__device__ __forceinline__ void q4_i8x4_scaled_to_h2x2(
    uint32_t packed_s8x4, float sc, __half2& h01, __half2& h23) {
  __half2 r01, r23;
  q4_i8x4_to_h2x2(packed_s8x4, r01, r23);
  const float2 f01 = __half22float2(r01);
  const float2 f23 = __half22float2(r23);
  h01 = q4_f32x2_to_h2(f01.x * sc, f01.y * sc);
  h23 = q4_f32x2_to_h2(f23.x * sc, f23.y * sc);
}

// Fast packed int8x4 * __half weight scale -> 2x __half2 (for Q8_32 weights where scale is already FP16)
__device__ __forceinline__ void q4_i8x4_hscaled_to_h2x2(
    uint32_t packed_s8x4, __half ws_h, __half2& h01, __half2& h23) {
  const float ws_f = __half2float(ws_h);
  if (fabsf(ws_f) <= 512.0f) {
    __half2 r01, r23;
    q4_i8x4_to_h2x2(packed_s8x4, r01, r23);
    const __half2 s2 = __half2half2(ws_h);
    h01 = __hmul2(r01, s2);
    h23 = __hmul2(r23, s2);
  } else {
    q4_i8x4_scaled_to_h2x2(packed_s8x4, ws_f, h01, h23);
  }
}

#if defined(__CUDACC__) || Q4_IS_HIP
// Portable native FP16 16x16x16 -> FP32 WMMA tile helpers:
//   - NVIDIA V100 (sm_70):   HMMA.884.F32.F32 (125 TFLOPS)
//   - AMD RDNA 3 (gfx1100):  v_wmma_f32_16x16x16_f16 (Wave32)
//   - AMD RDNA 4 (gfx1201):  v_wmma_f32_16x16x16_f16 (Wave32)
//   - Virtual-silicon sim (YSKN_FORCE_SM70_PATH / YSKN_FORCE_AMD_SIM_PATH): native Tensor Core WMMA
using Q4WmmaAcc16  = nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float>;
using Q4WmmaA16Row = nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major>;
using Q4WmmaB16Col = nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::col_major>;
using Q4WmmaB16Row = nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::row_major>;

__device__ __forceinline__ void q4_wmma_zero(Q4WmmaAcc16& acc) {
  nvcuda::wmma::fill_fragment(acc, 0.0f);
}

__device__ __forceinline__ void q4_wmma_load_a(Q4WmmaA16Row& fa, const __half* a_ptr, unsigned lda) {
  nvcuda::wmma::load_matrix_sync(fa, a_ptr, lda);
}

__device__ __forceinline__ void q4_wmma_load_b_col(Q4WmmaB16Col& fb, const __half* b_ptr, unsigned ldb) {
  nvcuda::wmma::load_matrix_sync(fb, b_ptr, ldb);
}

__device__ __forceinline__ void q4_wmma_load_b_row(Q4WmmaB16Row& fb, const __half* b_ptr, unsigned ldb) {
  nvcuda::wmma::load_matrix_sync(fb, b_ptr, ldb);
}

template <typename FragB>
__device__ __forceinline__ void q4_wmma_mma(Q4WmmaAcc16& acc, const Q4WmmaA16Row& fa, const FragB& fb) {
  nvcuda::wmma::mma_sync(acc, fa, fb, acc);
}

// D[16x16] += A[16x16, row_major] * B[16x16, col_major]^T (B stored as [N=16][K=16], row stride ldb)
__device__ __forceinline__ void q4_wmma_mma_rc_f16(
    Q4WmmaAcc16& acc, const __half* a_ptr, unsigned lda, const __half* b_ptr, unsigned ldb) {
  Q4WmmaA16Row fa;
  Q4WmmaB16Col fb;
  nvcuda::wmma::load_matrix_sync(fa, a_ptr, lda);
  nvcuda::wmma::load_matrix_sync(fb, b_ptr, ldb);
  nvcuda::wmma::mma_sync(acc, fa, fb, acc);
}

// D[16x16] += A[16x16, row_major] * B[16x16, row_major] (B stored as [K=16][N=16], row stride ldb)
__device__ __forceinline__ void q4_wmma_mma_rr_f16(
    Q4WmmaAcc16& acc, const __half* a_ptr, unsigned lda, const __half* b_ptr, unsigned ldb) {
  Q4WmmaA16Row fa;
  Q4WmmaB16Row fb;
  nvcuda::wmma::load_matrix_sync(fa, a_ptr, lda);
  nvcuda::wmma::load_matrix_sync(fb, b_ptr, ldb);
  nvcuda::wmma::mma_sync(acc, fa, fb, acc);
}

// Intra-warp LDS visibility fence (prevents cross-lane DS store/load races on AMD RDNA 3/4)
__device__ __forceinline__ void q4_wmma_lds_fence() {
#if Q4_IS_HIP && defined(__HIP_DEVICE_COMPILE__)
  __threadfence_block();
  __syncwarp();
#else
  __syncwarp();
#endif
}

// Store 16x16 FP32 accumulator tile into 16-byte-aligned row-major SMEM buffer + intra-warp LDS fence
__device__ __forceinline__ void q4_wmma_store_row_sync(
    float* dst, const Q4WmmaAcc16& acc, unsigned ldc) {
  nvcuda::wmma::store_matrix_sync(dst, acc, ldc, nvcuda::wmma::mem_row_major);
  q4_wmma_lds_fence();
}
#endif  // defined(__CUDACC__) || Q4_IS_HIP
#endif  // Q4_IS_HIP || !Q4_HAS_SM80

}  // namespace yskn_q4
