// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
//
// Portable CUDA FP4 (OCP MXFP4 / NVFP4 E2M1) shim for AMD ROCm HIP (-DYSKN_HIP=ON).
// Bit-exact with NVIDIA CUDA 12.8+ <cuda_fp4.h> E2M1 conversion semantics.
#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cmath>
#include <cstdint>
#include <cstring>

typedef unsigned char __nv_fp4_storage_t;
typedef unsigned char __nv_fp4x2_storage_t;
typedef unsigned short __nv_fp4x4_storage_t;

enum __nv_fp4_interpretation_t {
  __NV_E2M1 = 0
};

#ifndef __YSKN_CUDA_ROUND_MODE_DEFINED__
#define __YSKN_CUDA_ROUND_MODE_DEFINED__
enum cudaRoundMode {
  cudaRoundNearest = 0,
  cudaRoundZero = 1,
  cudaRoundPosInf = 2,
  cudaRoundMinInf = 3
};
#endif

namespace yskn_fp4_detail {

__host__ __device__ __forceinline__ uint32_t f32_to_bits(float f) {
#if defined(__HIP_DEVICE_COMPILE__)
  return __float_as_uint(f);
#else
  uint32_t u = 0;
  __builtin_memcpy(&u, &f, sizeof(uint32_t));
  return u;
#endif
}

// Bit-exact E2M1 (4-bit) -> IEEE-754 FP16 raw bits:
//   mag 0..7 = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}
//   FP16 hex = {0x0000, 0x3800, 0x3C00, 0x3E00, 0x4000, 0x4200, 0x4400, 0x4600}
__host__ __device__ __forceinline__ uint16_t e2m1_to_f16_bits(uint32_t nib) {
  static constexpr uint16_t kLut[8] = {
      0x0000u, 0x3800u, 0x3C00u, 0x3E00u, 0x4000u, 0x4200u, 0x4400u, 0x4600u};
  const uint16_t sign = static_cast<uint16_t>((nib & 8u) << 12);
  return static_cast<uint16_t>(sign | kLut[nib & 7u]);
}

// Bit-exact float32 -> E2M1 (4-bit) with round-to-nearest-even (saturates finite/Inf to +/-6.0).
__host__ __device__ __forceinline__ uint8_t f32_to_e2m1_rn(float f) {
  const uint32_t u = f32_to_bits(f);
  const uint8_t sign = static_cast<uint8_t>((u >> 28) & 8u);
  const uint32_t abs_u = u & 0x7FFFFFFFu;
  if (abs_u > 0x7F800000u) return static_cast<uint8_t>(sign | 7u);  // NaN saturate
  const float a = (f < 0.0f) ? -f : f;
  uint8_t code = 0u;
  if (a <= 0.25f)      code = 0u;  // 0.0 (tie 0.25 -> even 0)
  else if (a < 0.75f)  code = 1u;  // 0.5
  else if (a <= 1.25f) code = 2u;  // 1.0 (ties 0.75, 1.25 -> even 2)
  else if (a < 1.75f)  code = 3u;  // 1.5
  else if (a <= 2.5f)  code = 4u;  // 2.0 (ties 1.75, 2.5 -> even 4)
  else if (a < 3.5f)   code = 5u;  // 3.0
  else if (a <= 5.0f)  code = 6u;  // 4.0 (ties 3.5, 5.0 -> even 6)
  else                 code = 7u;  // 6.0
  return static_cast<uint8_t>(sign | code);
}

}  // namespace yskn_fp4_detail

__host__ __device__ __forceinline__ __half_raw __nv_cvt_fp4_to_halfraw(
    __nv_fp4_storage_t x, __nv_fp4_interpretation_t /*fp4_interpretation*/) {
  static_assert(sizeof(__half_raw) == sizeof(uint16_t), "__half_raw size mismatch");
  const uint16_t bits = yskn_fp4_detail::e2m1_to_f16_bits(static_cast<uint32_t>(x) & 0x0Fu);
  __half_raw r{};
  __builtin_memcpy(&r, &bits, sizeof(bits));
  return r;
}

__host__ __device__ __forceinline__ __half2_raw __nv_cvt_fp4x2_to_halfraw2(
    __nv_fp4x2_storage_t x, __nv_fp4_interpretation_t /*fp4_interpretation*/) {
  static_assert(sizeof(__half2_raw) == 2u * sizeof(uint16_t), "__half2_raw size mismatch");
  const uint16_t bits[2] = {
      yskn_fp4_detail::e2m1_to_f16_bits(static_cast<uint32_t>(x) & 0x0Fu),
      yskn_fp4_detail::e2m1_to_f16_bits((static_cast<uint32_t>(x) >> 4) & 0x0Fu)};
  __half2_raw r{};
  __builtin_memcpy(&r, bits, sizeof(bits));
  return r;
}

__host__ __device__ __forceinline__ __nv_fp4_storage_t __nv_cvt_float_to_fp4(
    float x, __nv_fp4_interpretation_t /*fp4_interpretation*/, cudaRoundMode /*rnd*/) {
  return yskn_fp4_detail::f32_to_e2m1_rn(x);
}

__host__ __device__ __forceinline__ __nv_fp4x2_storage_t __nv_cvt_float2_to_fp4x2(
    float2 x, __nv_fp4_interpretation_t /*fp4_interpretation*/, cudaRoundMode /*rnd*/) {
  const uint8_t lo = yskn_fp4_detail::f32_to_e2m1_rn(x.x);
  const uint8_t hi = yskn_fp4_detail::f32_to_e2m1_rn(x.y);
  return static_cast<__nv_fp4x2_storage_t>((hi << 4) | (lo & 0x0Fu));
}
