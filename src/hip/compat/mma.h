// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
//
// Portable nvcuda::wmma 16x16x16 FP16/BF16->FP32 backend over native AMD RDNA 3 & RDNA 4 Wave32 WMMA.
// Hardware-verified Wave32 register/lane layouts:
//   - RDNA 3 (gfx1100/1101/1102/1103/1150/1151): __builtin_amdgcn_wmma_f32_16x16x16_{f16,bf16}_w32
//       A[m = lane&15, k=0..15] replicated in both half-waves (16 elements/lane)
//       B[k=0..15, n = lane&15] replicated in both half-waves (16 elements/lane)
//       D[row = (lane>>4) + 2*i, col = lane&15] for i = 0..7
//   - RDNA 4 (gfx1200/1201, RX 9070 XT / Radeon AI PRO R9700 32 GB):
//       __builtin_amdgcn_wmma_f32_16x16x16_{f16,bf16}_w32_gfx12
//       A[m = lane&15, k = 8*(lane>>4) + 0..7] (contiguous 8 elements = 128-bit vector load per lane)
//       B[k = 8*(lane>>4) + 0..7, n = lane&15] (contiguous 8 elements = 128-bit vector load for col_major)
//       D[row = (lane>>4)*8 + i, col = lane&15] for i = 0..7
#pragma once

#if defined(YSKN_HIP_RDNA4)   // gfx12-only build: the register layout the kernels of src/hip/rdna4 are written for
#include "../rdna4/mma_rdna4.h"
#else

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "cuda_bf16.h"
#include <cstddef>
#include <type_traits>

namespace nvcuda {
namespace wmma {

struct matrix_a {};
struct matrix_b {};
struct accumulator {};

struct row_major {};
struct col_major {};

enum layout_t { mem_row_major = 0, mem_col_major = 1 };

using yskn_half16_t = _Float16 __attribute__((ext_vector_type(16)));
using yskn_half8_t  = _Float16 __attribute__((ext_vector_type(8)));
using yskn_bf16x16_t = short __attribute__((ext_vector_type(16)));
using yskn_bf16x8_t  = short __attribute__((ext_vector_type(8)));
using yskn_float8_t = float __attribute__((ext_vector_type(8)));

template <typename Use, int M, int N, int K, typename T, typename Layout = void>
struct fragment;

// Matrix A / B fragment (16x16x16 FP16)
template <typename Use, typename Layout>
struct fragment<Use, 16, 16, 16, __half, Layout> {
#if defined(__gfx1200__) || defined(__gfx1201__)
  static constexpr int num_elements = 8;
  yskn_half8_t v;
#else
  static constexpr int num_elements = 16;
  yskn_half16_t v;
#endif
};

// Matrix A / B fragment (16x16x16 BF16)
template <typename Use, typename Layout>
struct fragment<Use, 16, 16, 16, __nv_bfloat16, Layout> {
#if defined(__gfx1200__) || defined(__gfx1201__)
  static constexpr int num_elements = 8;
  yskn_bf16x8_t v;
#else
  static constexpr int num_elements = 16;
  yskn_bf16x16_t v;
#endif
};

// Accumulator fragment (16x16x16 FP32)
template <>
struct fragment<accumulator, 16, 16, 16, float, void> {
  static constexpr int num_elements = 8;
  yskn_float8_t v;
};

__device__ __forceinline__ void fill_fragment(fragment<accumulator, 16, 16, 16, float>& f, float val) {
  f.v = {val, val, val, val, val, val, val, val};
}

// Load Matrix A FP16 (row_major: A[m, k] = ptr[m * ldm + k])
__device__ __forceinline__ void load_matrix_sync(
    fragment<matrix_a, 16, 16, 16, __half, row_major>& f, const __half* ptr, unsigned ldm) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int m    = lane & 15;
#if defined(__gfx1200__) || defined(__gfx1201__)
  const _Float16* const p = reinterpret_cast<const _Float16*>(ptr) +
                            static_cast<size_t>(m) * ldm + 8 * (lane >> 4);
  f.v = *reinterpret_cast<const yskn_half8_t*>(p);
#else
  const _Float16* const p = reinterpret_cast<const _Float16*>(ptr) + static_cast<size_t>(m) * ldm;
  #pragma unroll
  for (int k = 0; k < 16; ++k) f.v[k] = p[k];
#endif
}

// Load Matrix A FP16 (col_major: A[m, k] stored as [K][M] -> ptr[k * ldm + m])
__device__ __forceinline__ void load_matrix_sync(
    fragment<matrix_a, 16, 16, 16, __half, col_major>& f, const __half* ptr, unsigned ldm) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int m    = lane & 15;
#if defined(__gfx1200__) || defined(__gfx1201__)
  const _Float16* const p = reinterpret_cast<const _Float16*>(ptr) +
                            static_cast<size_t>(8 * (lane >> 4)) * ldm + m;
  #pragma unroll
  for (int e = 0; e < 8; ++e) f.v[e] = p[static_cast<size_t>(e) * ldm];
#else
  const _Float16* const p = reinterpret_cast<const _Float16*>(ptr) + m;
  #pragma unroll
  for (int k = 0; k < 16; ++k) f.v[k] = p[static_cast<size_t>(k) * ldm];
#endif
}

// Load Matrix B FP16 (col_major: B[k, n] stored as [N][K] -> ptr[n * ldm + k])
__device__ __forceinline__ void load_matrix_sync(
    fragment<matrix_b, 16, 16, 16, __half, col_major>& f, const __half* ptr, unsigned ldm) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int n    = lane & 15;
#if defined(__gfx1200__) || defined(__gfx1201__)
  const _Float16* const p = reinterpret_cast<const _Float16*>(ptr) +
                            static_cast<size_t>(n) * ldm + 8 * (lane >> 4);
  f.v = *reinterpret_cast<const yskn_half8_t*>(p);
#else
  const _Float16* const p = reinterpret_cast<const _Float16*>(ptr) + static_cast<size_t>(n) * ldm;
  #pragma unroll
  for (int k = 0; k < 16; ++k) f.v[k] = p[k];
#endif
}

// Load Matrix B FP16 (row_major: B[k, n] stored as [K][N] -> ptr[k * ldm + n])
__device__ __forceinline__ void load_matrix_sync(
    fragment<matrix_b, 16, 16, 16, __half, row_major>& f, const __half* ptr, unsigned ldm) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int n    = lane & 15;
#if defined(__gfx1200__) || defined(__gfx1201__)
  const _Float16* const p = reinterpret_cast<const _Float16*>(ptr) +
                            static_cast<size_t>(8 * (lane >> 4)) * ldm + n;
  #pragma unroll
  for (int e = 0; e < 8; ++e) f.v[e] = p[static_cast<size_t>(e) * ldm];
#else
  const _Float16* const p = reinterpret_cast<const _Float16*>(ptr) + n;
  #pragma unroll
  for (int k = 0; k < 16; ++k) f.v[k] = p[static_cast<size_t>(k) * ldm];
#endif
}

// Load Matrix A BF16 (row_major: A[m, k] = ptr[m * ldm + k])
__device__ __forceinline__ void load_matrix_sync(
    fragment<matrix_a, 16, 16, 16, __nv_bfloat16, row_major>& f, const __nv_bfloat16* ptr, unsigned ldm) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int m    = lane & 15;
#if defined(__gfx1200__) || defined(__gfx1201__)
  const short* const p = reinterpret_cast<const short*>(ptr) +
                         static_cast<size_t>(m) * ldm + 8 * (lane >> 4);
  f.v = *reinterpret_cast<const yskn_bf16x8_t*>(p);
#else
  const short* const p = reinterpret_cast<const short*>(ptr) + static_cast<size_t>(m) * ldm;
  #pragma unroll
  for (int k = 0; k < 16; ++k) f.v[k] = p[k];
#endif
}

// Load Matrix A BF16 (col_major: A[m, k] stored as [K][M] -> ptr[k * ldm + m])
__device__ __forceinline__ void load_matrix_sync(
    fragment<matrix_a, 16, 16, 16, __nv_bfloat16, col_major>& f, const __nv_bfloat16* ptr, unsigned ldm) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int m    = lane & 15;
#if defined(__gfx1200__) || defined(__gfx1201__)
  const short* const p = reinterpret_cast<const short*>(ptr) +
                         static_cast<size_t>(8 * (lane >> 4)) * ldm + m;
  #pragma unroll
  for (int e = 0; e < 8; ++e) f.v[e] = p[static_cast<size_t>(e) * ldm];
#else
  const short* const p = reinterpret_cast<const short*>(ptr) + m;
  #pragma unroll
  for (int k = 0; k < 16; ++k) f.v[k] = p[static_cast<size_t>(k) * ldm];
#endif
}

// Load Matrix B BF16 (col_major: B[k, n] stored as [N][K] -> ptr[n * ldm + k])
__device__ __forceinline__ void load_matrix_sync(
    fragment<matrix_b, 16, 16, 16, __nv_bfloat16, col_major>& f, const __nv_bfloat16* ptr, unsigned ldm) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int n    = lane & 15;
#if defined(__gfx1200__) || defined(__gfx1201__)
  const short* const p = reinterpret_cast<const short*>(ptr) +
                         static_cast<size_t>(n) * ldm + 8 * (lane >> 4);
  f.v = *reinterpret_cast<const yskn_bf16x8_t*>(p);
#else
  const short* const p = reinterpret_cast<const short*>(ptr) + static_cast<size_t>(n) * ldm;
  #pragma unroll
  for (int k = 0; k < 16; ++k) f.v[k] = p[k];
#endif
}

// Load Matrix B BF16 (row_major: B[k, n] stored as [K][N] -> ptr[k * ldm + n])
__device__ __forceinline__ void load_matrix_sync(
    fragment<matrix_b, 16, 16, 16, __nv_bfloat16, row_major>& f, const __nv_bfloat16* ptr, unsigned ldm) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int n    = lane & 15;
#if defined(__gfx1200__) || defined(__gfx1201__)
  const short* const p = reinterpret_cast<const short*>(ptr) +
                         static_cast<size_t>(8 * (lane >> 4)) * ldm + n;
  #pragma unroll
  for (int e = 0; e < 8; ++e) f.v[e] = p[static_cast<size_t>(e) * ldm];
#else
  const short* const p = reinterpret_cast<const short*>(ptr) + n;
  #pragma unroll
  for (int k = 0; k < 16; ++k) f.v[k] = p[static_cast<size_t>(k) * ldm];
#endif
}

// Matrix Multiply-Accumulate FP16: D = A * B + C
template <typename LayoutA, typename LayoutB>
__device__ __forceinline__ void mma_sync(
    fragment<accumulator, 16, 16, 16, float>& d,
    const fragment<matrix_a, 16, 16, 16, __half, LayoutA>& a,
    const fragment<matrix_b, 16, 16, 16, __half, LayoutB>& b,
    const fragment<accumulator, 16, 16, 16, float>& c) {
#if defined(__gfx1200__) || defined(__gfx1201__)
  d.v = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a.v, b.v, c.v);
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
      defined(__gfx1150__) || defined(__gfx1151__)
  d.v = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a.v, b.v, c.v);
#else
  // Portable Wave32 fallback for non-WMMA targets (computes exact D[row, col] = sum_k A[row, k]*B[k, col] + C)
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int half_w = lane >> 4;
  const int col = lane & 15;
  (void)col;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int row = half_w * 8 + i;
    float acc = c.v[i];
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
      const float ak = __shfl(static_cast<float>(a.v[k]), row, 32);
      const float bk = static_cast<float>(b.v[k]);
      acc += ak * bk;
    }
    d.v[i] = acc;
  }
#endif
}

// Matrix Multiply-Accumulate BF16: D = A * B + C
template <typename LayoutA, typename LayoutB>
__device__ __forceinline__ void mma_sync(
    fragment<accumulator, 16, 16, 16, float>& d,
    const fragment<matrix_a, 16, 16, 16, __nv_bfloat16, LayoutA>& a,
    const fragment<matrix_b, 16, 16, 16, __nv_bfloat16, LayoutB>& b,
    const fragment<accumulator, 16, 16, 16, float>& c) {
#if defined(__gfx1200__) || defined(__gfx1201__)
  d.v = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a.v, b.v, c.v);
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
      defined(__gfx1150__) || defined(__gfx1151__)
  d.v = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a.v, b.v, c.v);
#else
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int half_w = lane >> 4;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int row = half_w * 8 + i;
    float acc = c.v[i];
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
      const float ak = __bfloat162float(__short_as_bfloat16(__shfl(static_cast<int>(a.v[k]), row, 32)));
      const float bk = __bfloat162float(__short_as_bfloat16(b.v[k]));
      acc += ak * bk;
    }
    d.v[i] = acc;
  }
#endif
}

// Store Accumulator D[16, 16] to memory (row_major or col_major)
__device__ __forceinline__ void store_matrix_sync(
    float* dst, const fragment<accumulator, 16, 16, 16, float>& f, unsigned ldm, layout_t layout) {
  const int lane   = static_cast<int>(threadIdx.x) & 31;
  const int col    = lane & 15;
  const int half_w = lane >> 4;
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
  if (layout == mem_row_major) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) dst[(half_w + 2 * i) * ldm + col] = f.v[i];
  } else {
    #pragma unroll
    for (int i = 0; i < 8; ++i) dst[col * ldm + (half_w + 2 * i)] = f.v[i];
  }
#else
  // RDNA 4 (gfx12) & generic fallback: lanes 0..15 hold rows 0..7, lanes 16..31 hold rows 8..15
  if (layout == mem_row_major) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) dst[(half_w * 8 + i) * ldm + col] = f.v[i];
  } else {
    #pragma unroll
    for (int i = 0; i < 8; ++i) dst[col * ldm + (half_w * 8 + i)] = f.v[i];
  }
#endif
}

// Load Accumulator C[16, 16] from memory (row_major or col_major)
__device__ __forceinline__ void load_matrix_sync(
    fragment<accumulator, 16, 16, 16, float>& f, const float* src, unsigned ldm, layout_t layout) {
  const int lane   = static_cast<int>(threadIdx.x) & 31;
  const int col    = lane & 15;
  const int half_w = lane >> 4;
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
  if (layout == mem_row_major) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) f.v[i] = src[(half_w + 2 * i) * ldm + col];
  } else {
    #pragma unroll
    for (int i = 0; i < 8; ++i) f.v[i] = src[col * ldm + (half_w + 2 * i)];
  }
#else
  if (layout == mem_row_major) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) f.v[i] = src[(half_w * 8 + i) * ldm + col];
  } else {
    #pragma unroll
    for (int i = 0; i < 8; ++i) f.v[i] = src[col * ldm + (half_w * 8 + i)];
  }
#endif
}

}  // namespace wmma
}  // namespace nvcuda

#endif  // YSKN_HIP_RDNA4
