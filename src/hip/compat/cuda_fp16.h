// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
//
// CUDA FP16 -> AMD ROCm HIP FP16 compatibility header for -DYSKN_HIP=ON.
#pragma once

#include <hip/hip_fp16.h>
#include <cstdint>
#include <cstring>

// ROCm 7 provides __floats2half2_rn as a __host__ __device__ function (a second __device__ one does not compile).
#if defined(__HIP_DEVICE_COMPILE__) && (!defined(HIP_VERSION_MAJOR) || HIP_VERSION_MAJOR < 7)
#ifndef __YSKN_HIP_FP16_HELPERS__
#define __YSKN_HIP_FP16_HELPERS__

__device__ __forceinline__ __half2 __floats2half2_rn(float a, float b) {
  return __halves2half2(__float2half_rn(a), __float2half_rn(b));
}

#endif
#endif
