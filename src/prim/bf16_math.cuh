// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

#if !defined(YSKN_PRIM_HOST_ONLY)
#  if defined(__CUDACC__) || defined(__HIPCC__) || defined(YSKN_HIP) || defined(__HIP_PLATFORM_AMD__) || \
      defined(__CUDA_RUNTIME_H__) || defined(__HIP_RUNTIME_H__)
#    include <cuda_runtime.h>
#    include <cuda_bf16.h>
#    include <cuda_fp16.h>
#    define YSKN_PRIM_HAS_CUDA_TYPES 1
#  else
#    define YSKN_PRIM_HAS_CUDA_TYPES 0
#  endif
#else
#  define YSKN_PRIM_HAS_CUDA_TYPES 0
#endif

#if defined(__CUDACC__) || defined(__HIPCC__)
#  define YSKN_PRIM_HD __host__ __device__ __forceinline__
#  define YSKN_PRIM_D  __device__ __forceinline__
#else
#  define YSKN_PRIM_HD inline
#  define YSKN_PRIM_D  inline
#endif

#if defined(__CUDA_ARCH__) || defined(__clang__)
#  define YSKN_PRIM_UNROLL _Pragma("unroll")
#else
#  define YSKN_PRIM_UNROLL
#endif

#if !defined(__HIP_PLATFORM_AMD__) && !defined(YSKN_HIP) && \
    !defined(YSKN_FORCE_SM70_PATH) && !defined(YSKN_FORCE_AMD_SIM_PATH) && \
    defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
#  define YSKN_PRIM_HW_BF16 1
#else
#  define YSKN_PRIM_HW_BF16 0
#endif

namespace yskn::prim {

// ---- Bit-Exact Portable FP32 Bit Casts & IEEE-754 RNE Math ----

YSKN_PRIM_HD uint32_t f32_to_bits(float f) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  return __float_as_uint(f);
#else
  uint32_t u = 0u;
  std::memcpy(&u, &f, sizeof(uint32_t));
  return u;
#endif
}

YSKN_PRIM_HD float bits_to_f32(uint32_t u) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  return __uint_as_float(u);
#else
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(float));
  return f;
#endif
}

YSKN_PRIM_HD float fadd_rn(float a, float b) noexcept {
#if defined(__CUDA_ARCH__) && !defined(__HIP_PLATFORM_AMD__)
  return __fadd_rn(a, b);
#else
  return a + b;
#endif
}

YSKN_PRIM_HD float fsub_rn(float a, float b) noexcept {
#if defined(__CUDA_ARCH__) && !defined(__HIP_PLATFORM_AMD__)
  return __fsub_rn(a, b);
#else
  return a - b;
#endif
}

YSKN_PRIM_HD float fmul_rn(float a, float b) noexcept {
#if defined(__CUDA_ARCH__) && !defined(__HIP_PLATFORM_AMD__)
  return __fmul_rn(a, b);
#else
  return a * b;
#endif
}

YSKN_PRIM_HD float fdiv_rn(float a, float b) noexcept {
#if defined(__CUDA_ARCH__) && !defined(__HIP_PLATFORM_AMD__)
  return __fdiv_rn(a, b);
#else
  return a / b;
#endif
}

YSKN_PRIM_HD float fmaf_rn(float a, float b, float c) noexcept {
#if defined(__CUDA_ARCH__) && !defined(__HIP_PLATFORM_AMD__)
  return __fmaf_rn(a, b, c);
#else
  return fmaf(a, b, c);
#endif
}

YSKN_PRIM_HD float fsqrt_rn(float x) noexcept {
#if defined(__CUDA_ARCH__) && !defined(__HIP_PLATFORM_AMD__)
  return __fsqrt_rn(x);
#else
  return sqrtf(x);
#endif
}

YSKN_PRIM_HD int32_t f32_to_i32_rn(float x) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  return __float2int_rn(x);
#else
  return static_cast<int32_t>(std::nearbyintf(x));
#endif
}

// ---- 0-Cost BF16 <-> FP32 Conversions (sm_80+ HW & sm_70/HIP/Host Bit-Exact RNE) ----

YSKN_PRIM_HD float bf16_to_f32(uint16_t b) noexcept {
  return bits_to_f32(static_cast<uint32_t>(b) << 16);
}

YSKN_PRIM_HD uint16_t f32_to_bf16_rne(float x) noexcept {
#if YSKN_PRIM_HW_BF16
  return __bfloat16_as_ushort(__float2bfloat16_rn(x));
#else
  uint32_t u = f32_to_bits(x);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
    return static_cast<uint16_t>((u >> 16) | 0x0040u);  // canonical quiet NaN
  }
  u += 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
#endif
}

YSKN_PRIM_HD void bf16x2_to_f32_pair(uint32_t packed, float& lo, float& hi) noexcept {
  lo = bits_to_f32(packed << 16);
  hi = bits_to_f32(packed & 0xFFFF0000u);
}

YSKN_PRIM_HD uint32_t f32x2_to_bf16x2_rne(float lo, float hi) noexcept {
#if YSKN_PRIM_HW_BF16
  const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  uint32_t out = 0u;
  std::memcpy(&out, &v, sizeof(uint32_t));
  return out;
#else
  return static_cast<uint32_t>(f32_to_bf16_rne(lo)) |
         (static_cast<uint32_t>(f32_to_bf16_rne(hi)) << 16);
#endif
}

YSKN_PRIM_HD uint32_t bf16x2_mul_rn(uint32_t a, uint32_t b) noexcept {
#if YSKN_PRIM_HW_BF16
  __nv_bfloat162 va, vb, vc;
  std::memcpy(&va, &a, sizeof(uint32_t));
  std::memcpy(&vb, &b, sizeof(uint32_t));
  vc = __hmul2(va, vb);
  uint32_t out = 0u;
  std::memcpy(&out, &vc, sizeof(uint32_t));
  return out;
#else
  float alo = 0.0f, ahi = 0.0f, blo = 0.0f, bhi = 0.0f;
  bf16x2_to_f32_pair(a, alo, ahi);
  bf16x2_to_f32_pair(b, blo, bhi);
  return f32x2_to_bf16x2_rne(fmul_rn(alo, blo), fmul_rn(ahi, bhi));
#endif
}

#if YSKN_PRIM_HAS_CUDA_TYPES
YSKN_PRIM_HD float2 bf16x2_to_f32x2(uint32_t packed) noexcept {
  return make_float2(bits_to_f32(packed << 16), bits_to_f32(packed & 0xFFFF0000u));
}

YSKN_PRIM_HD uint32_t f32x2_to_bf16x2_rne(float2 v) noexcept {
  return f32x2_to_bf16x2_rne(v.x, v.y);
}

#if defined(__CUDACC__) || defined(__HIPCC__)
YSKN_PRIM_D __half bf16_to_half_clamped(uint16_t b) noexcept {
  const float f = bf16_to_f32(b);
  return __float2half_rn(fminf(fmaxf(f, -65504.0f), 65504.0f));
}

YSKN_PRIM_D __half2 bf16x2_to_h2_clamped(uint32_t packed) noexcept {
  const float f0 = fminf(fmaxf(bits_to_f32(packed << 16), -65504.0f), 65504.0f);
  const float f1 = fminf(fmaxf(bits_to_f32(packed & 0xFFFF0000u), -65504.0f), 65504.0f);
#if defined(__HIP_PLATFORM_AMD__) || defined(YSKN_HIP)
  return __halves2half2(__float2half_rn(f0), __float2half_rn(f1));
#else
  return __floats2half2_rn(f0, f1);
#endif
}
#endif
#endif  // YSKN_PRIM_HAS_CUDA_TYPES

}  // namespace yskn::prim
