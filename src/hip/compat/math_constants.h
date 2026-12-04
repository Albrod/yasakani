// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
//
// CUDA math_constants.h shim for AMD ROCm HIP (-DYSKN_HIP=ON).
#pragma once

#include <cmath>
#include <limits>

#ifndef CUDART_INF_F
#define CUDART_INF_F __builtin_inff()
#endif
#ifndef CUDART_NAN_F
#define CUDART_NAN_F __builtin_nanf("")
#endif
#ifndef CUDART_PI_F
#define CUDART_PI_F 3.141592654f
#endif
#ifndef CUDART_SQRT_HALF_F
#define CUDART_SQRT_HALF_F 0.707106781f
#endif
#ifndef CUDART_ZERO_F
#define CUDART_ZERO_F 0.0f
#endif
#ifndef CUDART_ONE_F
#define CUDART_ONE_F 1.0f
#endif
