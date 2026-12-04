// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
//
// Minimal CUDA FP8 shim for AMD ROCm HIP (-DYSKN_HIP=ON).
#pragma once

#include <hip/hip_runtime.h>
#include <cstdint>

struct __nv_fp8_e4m3 {
  unsigned char __x;
  __host__ __device__ __nv_fp8_e4m3() = default;
  __host__ __device__ explicit operator float() const {
    const unsigned s = (__x >> 7) & 1u;
    const unsigned e = (__x >> 3) & 15u;
    const unsigned m = __x & 7u;
    if (e == 0u) {
      const float v = static_cast<float>(m) * (1.0f / 512.0f);
      return s ? -v : v;
    }
    if (e == 15u && m == 7u) return __uint_as_float(0x7FC00000u);
    const unsigned fbits = (s << 31) | ((e + 120u) << 23) | (m << 20);
    return __uint_as_float(fbits);
  }
};

struct __nv_fp8_e5m2 {
  unsigned char __x;
  __host__ __device__ __nv_fp8_e5m2() = default;
};
