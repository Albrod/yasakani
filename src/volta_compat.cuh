// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
//
// Volta (sm_70) & portable CUDA compatibility helpers:
//   - Fast 4-op RNE float -> BF16 / BF16x2 conversion (identical to sm_80+ cvt.rn.bf16)
//   - 5-op exact int8x4 -> half2 x 2 converter (PRMT + HADD2, 0% error for all int8 in [-128,127])
//   - Warp min/max reduction polyfill for sm_70 (< sm_80)
#pragma once
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace yskn {

__device__ __forceinline__ uint16_t yskn_f2bf_rne(float f) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  return __bfloat16_as_ushort(__float2bfloat16_rn(f));
#else
  uint32_t u = __float_as_uint(f);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
  u += 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
#endif
}

__device__ __forceinline__ unsigned yskn_f2bf2_rne(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const unsigned*>(&v);
#else
  return static_cast<unsigned>(yskn_f2bf_rne(lo)) |
         (static_cast<unsigned>(yskn_f2bf_rne(hi)) << 16);
#endif
}

// Bit-exact 5-instruction int8x4 -> half2 x 2 conversion (100% lossless for all int8 in [-128, 127]).
// Uses IEEE-754 FP16 magic bias 1024.0h (0x6400) + -1152.0h (0xE480):
//   half(0x6400 | (x ^ 0x80)) + half(-1152.0) == half(x).
__device__ __forceinline__ void yskn_i8x4_to_h2x2(unsigned packed_s8x4, __half2& h01, __half2& h23) {
  const unsigned u   = packed_s8x4 ^ 0x80808080u;
  const unsigned p01 = __byte_perm(u, 0x64006400u, 0x7150u);
  const unsigned p23 = __byte_perm(u, 0x64006400u, 0x7352u);
  const unsigned neg = 0xE480E480u; // {-1152.0h, -1152.0h}
  const __half2 bias = *reinterpret_cast<const __half2*>(&neg);
  h01 = __hadd2(*reinterpret_cast<const __half2*>(&p01), bias);
  h23 = __hadd2(*reinterpret_cast<const __half2*>(&p23), bias);
}

// Convert packed BF16x2 (unsigned) -> FP16x2 (__half2) via FP32 (exact for BF16 values within FP16 range).
__device__ __forceinline__ __half2 yskn_bf2_to_h2(unsigned bf2) {
  const float f0 = __uint_as_float(bf2 << 16);
  const float f1 = __uint_as_float(bf2 & 0xFFFF0000u);
  return __floats2half2_rn(f0, f1);
}

__device__ __forceinline__ int yskn_reduce_min_sync(unsigned mask, int v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  return __reduce_min_sync(mask, v);
#else
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = min(v, __shfl_xor_sync(mask, v, o));
  return v;
#endif
}

__device__ __forceinline__ int yskn_reduce_max_sync(unsigned mask, int v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  return __reduce_max_sync(mask, v);
#else
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = max(v, __shfl_xor_sync(mask, v, o));
  return v;
#endif
}

} // namespace yskn
