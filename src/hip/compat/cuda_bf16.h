// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
//
// Portable software-RNE BF16 shim for AMD ROCm HIP (-DYSKN_HIP=ON).
// Bit-exact with NVIDIA sm_80+ cvt.rn.bf16 and Volta sm_70 software RNE.
#pragma once

#include <hip/hip_runtime.h>
#include <cstdint>

struct __align__(2) __nv_bfloat16 {
  uint16_t x;
  __host__ __device__ __nv_bfloat16() = default;
  __host__ __device__ explicit __nv_bfloat16(uint16_t raw) : x(raw) {}
};

struct __align__(4) __nv_bfloat162 {
  __nv_bfloat16 x;
  __nv_bfloat16 y;
  __host__ __device__ __nv_bfloat162() = default;
  __host__ __device__ __nv_bfloat162(__nv_bfloat16 a, __nv_bfloat16 b) : x(a), y(b) {}
};

__host__ __device__ __forceinline__ uint16_t __bfloat16_as_ushort(__nv_bfloat16 h) { return h.x; }
__host__ __device__ __forceinline__ __nv_bfloat16 __ushort_as_bfloat16(uint16_t u) { return __nv_bfloat16(u); }

__device__ __forceinline__ float __bfloat162float(__nv_bfloat16 h) {
  return __uint_as_float(static_cast<uint32_t>(h.x) << 16);
}

__device__ __forceinline__ __nv_bfloat16 __float2bfloat16_rn(float f) {
  uint32_t u = __float_as_uint(f);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return __nv_bfloat16(static_cast<uint16_t>((u >> 16) | 0x0040u));
  u += 0x7FFFu + ((u >> 16) & 1u);
  return __nv_bfloat16(static_cast<uint16_t>(u >> 16));
}

__device__ __forceinline__ __nv_bfloat16 __float2bfloat16(float f) { return __float2bfloat16_rn(f); }

__device__ __forceinline__ __nv_bfloat162 __floats2bfloat162_rn(float a, float b) {
  return __nv_bfloat162(__float2bfloat16_rn(a), __float2bfloat16_rn(b));
}

__device__ __forceinline__ float2 __bfloat1622float2(__nv_bfloat162 h) {
  return make_float2(__bfloat162float(h.x), __bfloat162float(h.y));
}

__device__ __forceinline__ float __low2float(__nv_bfloat162 h) { return __bfloat162float(h.x); }
__device__ __forceinline__ float __high2float(__nv_bfloat162 h) { return __bfloat162float(h.y); }
__device__ __forceinline__ __nv_bfloat162 __halves2bfloat162(__nv_bfloat16 a, __nv_bfloat16 b) {
  return __nv_bfloat162(a, b);
}
__device__ __forceinline__ __nv_bfloat162 __bfloat162bfloat162(__nv_bfloat16 a) { return __nv_bfloat162(a, a); }
__device__ __forceinline__ __nv_bfloat162 __float2bfloat162_rn(float f) {
  __nv_bfloat16 b = __float2bfloat16_rn(f);
  return __nv_bfloat162(b, b);
}
