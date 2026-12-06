// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
//
// Portable software-RNE BF16 shim for AMD ROCm HIP (-DYSKN_HIP=ON).
// Bit-exact with NVIDIA sm_80+ cvt.rn.bf16 and Volta sm_70 software RNE.
#pragma once

#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstring>

namespace yskn_bf16_detail {
__host__ __device__ __forceinline__ float bits_to_f32(uint32_t u) {
#if defined(__HIP_DEVICE_COMPILE__)
  return __uint_as_float(u);
#else
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(float));
  return f;
#endif
}
__host__ __device__ __forceinline__ uint32_t f32_to_bits(float f) {
#if defined(__HIP_DEVICE_COMPILE__)
  return __float_as_uint(f);
#else
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(uint32_t));
  return u;
#endif
}
}  // namespace yskn_bf16_detail

struct alignas(2) __nv_bfloat16 {
  uint16_t x;
  __host__ __device__ __nv_bfloat16() = default;
  __host__ __device__ explicit __nv_bfloat16(uint16_t raw) : x(raw) {}
};

using __nv_bfloat16_raw = __nv_bfloat16;

struct alignas(4) __nv_bfloat162 {
  __nv_bfloat16 x;
  __nv_bfloat16 y;
  __host__ __device__ __nv_bfloat162() = default;
  __host__ __device__ __nv_bfloat162(__nv_bfloat16 a, __nv_bfloat16 b) : x(a), y(b) {}
};

using __nv_bfloat162_raw = __nv_bfloat162;

__host__ __device__ __forceinline__ uint16_t __bfloat16_as_ushort(__nv_bfloat16 h) { return h.x; }
__host__ __device__ __forceinline__ __nv_bfloat16 __ushort_as_bfloat16(uint16_t u) { return __nv_bfloat16(u); }
__host__ __device__ __forceinline__ short __bfloat16_as_short(__nv_bfloat16 h) { return static_cast<short>(h.x); }
__host__ __device__ __forceinline__ __nv_bfloat16 __short_as_bfloat16(short s) {
  return __nv_bfloat16(static_cast<uint16_t>(s));
}

__host__ __device__ __forceinline__ float __bfloat162float(__nv_bfloat16 h) {
  return yskn_bf16_detail::bits_to_f32(static_cast<uint32_t>(h.x) << 16);
}

__host__ __device__ __forceinline__ __nv_bfloat16 __float2bfloat16_rn(float f) {
  uint32_t u = yskn_bf16_detail::f32_to_bits(f);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return __nv_bfloat16(static_cast<uint16_t>((u >> 16) | 0x0040u));
  u += 0x7FFFu + ((u >> 16) & 1u);
  return __nv_bfloat16(static_cast<uint16_t>(u >> 16));
}

__host__ __device__ __forceinline__ __nv_bfloat16 __float2bfloat16(float f) { return __float2bfloat16_rn(f); }

__host__ __device__ __forceinline__ __nv_bfloat162 __floats2bfloat162_rn(float a, float b) {
  return __nv_bfloat162(__float2bfloat16_rn(a), __float2bfloat16_rn(b));
}

__host__ __device__ __forceinline__ __nv_bfloat162 __float22bfloat162_rn(float2 a) {
  return __nv_bfloat162(__float2bfloat16_rn(a.x), __float2bfloat16_rn(a.y));
}

__host__ __device__ __forceinline__ float2 __bfloat1622float2(__nv_bfloat162 h) {
  return make_float2(__bfloat162float(h.x), __bfloat162float(h.y));
}

__host__ __device__ __forceinline__ float __low2float(__nv_bfloat162 h) { return __bfloat162float(h.x); }
__host__ __device__ __forceinline__ float __high2float(__nv_bfloat162 h) { return __bfloat162float(h.y); }
__host__ __device__ __forceinline__ __nv_bfloat16 __low2bfloat16(__nv_bfloat162 h) { return h.x; }
__host__ __device__ __forceinline__ __nv_bfloat16 __high2bfloat16(__nv_bfloat162 h) { return h.y; }
__host__ __device__ __forceinline__ __nv_bfloat162 __halves2bfloat162(__nv_bfloat16 a, __nv_bfloat16 b) {
  return __nv_bfloat162(a, b);
}
__host__ __device__ __forceinline__ __nv_bfloat162 __bfloat162bfloat162(__nv_bfloat16 a) { return __nv_bfloat162(a, a); }
__host__ __device__ __forceinline__ __nv_bfloat162 __float2bfloat162_rn(float f) {
  __nv_bfloat16 b = __float2bfloat16_rn(f);
  return __nv_bfloat162(b, b);
}
