// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
//
// Portable CUDA FP8 (OCP E4M3FN / E5M2) shim for AMD ROCm HIP (-DYSKN_HIP=ON).
#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <cstring>

typedef unsigned char  __nv_fp8_storage_t;
typedef unsigned short __nv_fp8x2_storage_t;
typedef unsigned int   __nv_fp8x4_storage_t;

#ifndef __YSKN_NV_SATURATION_T_DEFINED__
#define __YSKN_NV_SATURATION_T_DEFINED__
enum __nv_saturation_t {
  __NV_NOSAT = 0,
  __NV_SATFINITE = 1
};
#endif

enum __nv_fp8_interpretation_t {
  __NV_E4M3 = 0,
  __NV_E5M2 = 1
};

namespace yskn_fp8_detail {

__host__ __device__ __forceinline__ float bits_to_f32(uint32_t u) {
#if defined(__HIP_DEVICE_COMPILE__)
  return __uint_as_float(u);
#else
  float f = 0.0f;
  __builtin_memcpy(&f, &u, sizeof(float));
  return f;
#endif
}

__host__ __device__ __forceinline__ uint32_t f32_to_bits(float f) {
#if defined(__HIP_DEVICE_COMPILE__)
  return __float_as_uint(f);
#else
  uint32_t u = 0;
  __builtin_memcpy(&u, &f, sizeof(uint32_t));
  return u;
#endif
}

__host__ __device__ __forceinline__ uint16_t e4m3_to_f16_bits(uint8_t b) {
  const uint32_t s = (static_cast<uint32_t>(b) >> 7) & 1u;
  const uint32_t e = (static_cast<uint32_t>(b) >> 3) & 15u;
  const uint32_t m = static_cast<uint32_t>(b) & 7u;
  if (e == 15u && m == 7u) {
    return static_cast<uint16_t>((s << 15) | 0x7E00u);  // Quiet NaN
  }
  if (e == 0u) {
    if (m == 0u) return static_cast<uint16_t>(s << 15);
    // Subnormal E4M3FN: m * 2^-9 -> normal FP16 (exp bias 15)
    uint32_t mant = m;
    uint32_t exp = 9u;  // starts at 2^-6 for implicit 1 at bit 3
    while ((mant & 8u) == 0u) {
      mant <<= 1;
      --exp;
    }
    mant &= 7u;
    return static_cast<uint16_t>((s << 15) | (exp << 10) | (mant << 7));
  }
  return static_cast<uint16_t>((s << 15) | ((e + 8u) << 10) | (m << 7));
}

__host__ __device__ __forceinline__ uint16_t e5m2_to_f16_bits(uint8_t b) {
  return static_cast<uint16_t>(static_cast<uint16_t>(b) << 8);
}

__host__ __device__ __forceinline__ uint8_t f32_to_e4m3(float x, __nv_saturation_t saturate) {
  const uint32_t u = f32_to_bits(x);
  const uint32_t sign = (u >> 24) & 0x80u;
  const uint32_t abs_u = u & 0x7FFFFFFFu;
  // NaN -> E4M3FN NaN (0x7F | sign)
  if (abs_u > 0x7F800000u) return static_cast<uint8_t>(sign | 0x7Fu);
  // Overflow / Inf (max finite E4M3FN = 448.0 = 0x43E00000; half-way to 480 is 464.0 = 0x43E80000)
  if (abs_u >= 0x43E80000u) {
    return static_cast<uint8_t>(sign | ((saturate == __NV_SATFINITE) ? 0x7Eu : 0x7Fu));
  }
  // Underflow / subnormal (< 2^-6 = 0x3C800000)
  if (abs_u < 0x3C800000u) {
    // Subnormal E4M3FN = m * 2^-9, m in 0..7; scale by 2^9 -> round-to-nearest-even integer
    const float scaled = bits_to_f32(abs_u) * 512.0f;
    // RNE on [0, 8.0)
    const uint32_t fl = static_cast<uint32_t>(scaled);
    const float frac = scaled - static_cast<float>(fl);
    uint32_t m = fl;
    if (frac > 0.5f || (frac == 0.5f && (fl & 1u) != 0u)) ++m;
    if (m >= 8u) return static_cast<uint8_t>(sign | 0x08u);  // rounds up to smallest normal 2^-6
    return static_cast<uint8_t>(sign | m);
  }
  // Normal E4M3FN: exp_f32 in [121, 135], map to exp_e4m3 = exp_f32 - 120 in [1, 15]
  const uint32_t exp_e4m3 = (abs_u >> 23) - 120u;
  const uint32_t mant23 = abs_u & 0x007FFFFFu;
  const uint32_t lsb = (mant23 >> 20) & 1u;
  const uint32_t rounded = mant23 + 0x0007FFFFu + lsb;
  uint32_t e = exp_e4m3 + (rounded >> 23);
  uint32_t m = (rounded >> 20) & 7u;
  if (e >= 15u && m >= 7u) {
    return static_cast<uint8_t>(sign | ((saturate == __NV_SATFINITE) ? 0x7Eu : 0x7Fu));
  }
  return static_cast<uint8_t>(sign | (e << 3) | m);
}

__host__ __device__ __forceinline__ uint8_t f32_to_e5m2(float x, __nv_saturation_t saturate) {
  const uint32_t u = f32_to_bits(x);
  const uint32_t sign = (u >> 24) & 0x80u;
  const uint32_t abs_u = u & 0x7FFFFFFFu;
  if (abs_u > 0x7F800000u) return static_cast<uint8_t>(sign | 0x7Eu);  // NaN
  // Max finite E5M2 = 57344.0 (0x47600000); Inf if unsat
  if (abs_u >= 0x47700000u) {
    return static_cast<uint8_t>(sign | ((saturate == __NV_SATFINITE) ? 0x7Bu : 0x7Cu));
  }
  if (abs_u < 0x38800000u) {
    // Subnormal E5M2: m * 2^-16
    const float scaled = bits_to_f32(abs_u) * 65536.0f;
    const uint32_t fl = static_cast<uint32_t>(scaled);
    const float frac = scaled - static_cast<float>(fl);
    uint32_t m = fl;
    if (frac > 0.5f || (frac == 0.5f && (fl & 1u) != 0u)) ++m;
    if (m >= 4u) return static_cast<uint8_t>(sign | 0x04u);
    return static_cast<uint8_t>(sign | m);
  }
  const uint32_t exp_e5m2 = (abs_u >> 23) - 112u;
  const uint32_t mant23 = abs_u & 0x007FFFFFu;
  const uint32_t lsb = (mant23 >> 21) & 1u;
  const uint32_t rounded = mant23 + 0x000FFFFFu + lsb;
  uint32_t e = exp_e5m2 + (rounded >> 23);
  uint32_t m = (rounded >> 21) & 3u;
  if (e >= 31u) {
    return static_cast<uint8_t>(sign | ((saturate == __NV_SATFINITE) ? 0x7Bu : 0x7Cu));
  }
  return static_cast<uint8_t>(sign | (e << 2) | m);
}

}  // namespace yskn_fp8_detail

__host__ __device__ __forceinline__ __nv_fp8_storage_t __nv_cvt_float_to_fp8(
    float x, __nv_saturation_t saturate, __nv_fp8_interpretation_t fp8_interpretation) {
  return (fp8_interpretation == __NV_E4M3)
             ? yskn_fp8_detail::f32_to_e4m3(x, saturate)
             : yskn_fp8_detail::f32_to_e5m2(x, saturate);
}

__host__ __device__ __forceinline__ __half_raw __nv_cvt_fp8_to_halfraw(
    __nv_fp8_storage_t x, __nv_fp8_interpretation_t fp8_interpretation) {
  static_assert(sizeof(__half_raw) == sizeof(uint16_t), "__half_raw size mismatch");
  const uint16_t bits = (fp8_interpretation == __NV_E4M3)
                            ? yskn_fp8_detail::e4m3_to_f16_bits(x)
                            : yskn_fp8_detail::e5m2_to_f16_bits(x);
  __half_raw r{};
  __builtin_memcpy(&r, &bits, sizeof(bits));
  return r;
}

__host__ __device__ __forceinline__ __half2_raw __nv_cvt_fp8x2_to_halfraw2(
    __nv_fp8x2_storage_t x, __nv_fp8_interpretation_t fp8_interpretation) {
  static_assert(sizeof(__half2_raw) == 2u * sizeof(uint16_t), "__half2_raw size mismatch");
  const uint8_t b0 = static_cast<uint8_t>(x & 0xFFu);
  const uint8_t b1 = static_cast<uint8_t>((x >> 8) & 0xFFu);
  const uint16_t bits[2] = {
      (fp8_interpretation == __NV_E4M3) ? yskn_fp8_detail::e4m3_to_f16_bits(b0)
                                        : yskn_fp8_detail::e5m2_to_f16_bits(b0),
      (fp8_interpretation == __NV_E4M3) ? yskn_fp8_detail::e4m3_to_f16_bits(b1)
                                        : yskn_fp8_detail::e5m2_to_f16_bits(b1)};
  __half2_raw r{};
  __builtin_memcpy(&r, bits, sizeof(bits));
  return r;
}

struct __nv_fp8_e4m3 {
  unsigned char __x;
  __host__ __device__ __nv_fp8_e4m3() = default;
  __host__ __device__ explicit __nv_fp8_e4m3(float f)
      : __x(__nv_cvt_float_to_fp8(f, __NV_SATFINITE, __NV_E4M3)) {}
  __host__ __device__ explicit operator float() const {
    const unsigned s = (__x >> 7) & 1u;
    const unsigned e = (__x >> 3) & 15u;
    const unsigned m = __x & 7u;
    if (e == 0u) {
      const float v = static_cast<float>(m) * (1.0f / 512.0f);
      return s ? -v : v;
    }
    if (e == 15u && m == 7u) return yskn_fp8_detail::bits_to_f32(0x7FC00000u);
    const unsigned fbits = (s << 31) | ((e + 120u) << 23) | (m << 20);
    return yskn_fp8_detail::bits_to_f32(fbits);
  }
};

struct __nv_fp8_e5m2 {
  unsigned char __x;
  __host__ __device__ __nv_fp8_e5m2() = default;
  __host__ __device__ explicit __nv_fp8_e5m2(float f)
      : __x(__nv_cvt_float_to_fp8(f, __NV_SATFINITE, __NV_E5M2)) {}
};
