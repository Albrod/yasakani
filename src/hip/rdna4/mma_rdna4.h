// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
// RDNA 4 path (YSKN_HIP_RDNA4): included by src/hip/compat/mma.h instead of its portable RDNA 3 / 4 backend. The kernels of
// src/hip/rdna4 build their WMMA operands in registers with this exact layout.
// HIP (AMD RDNA 4, gfx12, wave32) stand-in for the part of CUDA's <mma.h> (nvcuda::wmma) that the Volta kernels use:
// 16x16x16 fp16 x fp16 -> fp32, A row major, B row or column major, fill / load / mma / store.
// The fragments hold the operands in the gfx12 WMMA register layout (measured on the R9700, 2026-11-20):
//   A: lane l holds row (l & 15), k = 8 * (l >> 4) + e      (e = 0..7)
//   B: lane l holds column (l & 15), k = 8 * (l >> 4) + e
//   C/D: lane l holds column (l & 15), rows 8 * (l >> 4) + i (i = 0..7)
// Element order inside a fragment is not part of the CUDA contract, so code that only uses the functions below is unaffected.
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#if !defined(__gfx1200__) && !defined(__gfx1201__) && defined(__HIP_DEVICE_COMPILE__)
#error "src/mma.h implements nvcuda::wmma for gfx12 (RDNA 4) only"
#endif

namespace nvcuda {
namespace wmma {

struct matrix_a {};
struct matrix_b {};
struct accumulator {};
struct row_major {};
struct col_major {};
enum layout_t { mem_row_major, mem_col_major };

typedef _Float16 yskn_h8 __attribute__((ext_vector_type(8)));
typedef float yskn_f8 __attribute__((ext_vector_type(8)));

template <typename Use, int M, int N, int K, typename T, typename Layout = void> struct fragment;

template <typename Layout> struct fragment<matrix_a, 16, 16, 16, __half, Layout> {
  static constexpr int num_elements = 8;
  yskn_h8 v;
};
template <typename Layout> struct fragment<matrix_b, 16, 16, 16, __half, Layout> {
  static constexpr int num_elements = 8;
  yskn_h8 v;
};
template <> struct fragment<accumulator, 16, 16, 16, float, void> {
  static constexpr int num_elements = 8;
  yskn_f8 v;
};

__device__ __forceinline__ void fill_fragment(fragment<accumulator, 16, 16, 16, float>& f, float x) {
  f.v = yskn_f8{x, x, x, x, x, x, x, x};
}

__device__ __forceinline__ int yskn_lane() { return __lane_id() & 31; }

// A row major: element (r, k) at p[r * ld + k]. (CUDA WMMA requires 16-byte aligned p and ld*2.)
__device__ __forceinline__ void load_matrix_sync(fragment<matrix_a, 16, 16, 16, __half, row_major>& f, const __half* p, unsigned ld) {
  const int l = yskn_lane();
  const _Float16* q = reinterpret_cast<const _Float16*>(p) + (size_t)(l & 15) * ld + 8 * (l >> 4);
  f.v = *reinterpret_cast<const yskn_h8*>(q);
}
// B column major: element (k, n) at p[n * ld + k].
__device__ __forceinline__ void load_matrix_sync(fragment<matrix_b, 16, 16, 16, __half, col_major>& f, const __half* p, unsigned ld) {
  const int l = yskn_lane();
  const _Float16* q = reinterpret_cast<const _Float16*>(p) + (size_t)(l & 15) * ld + 8 * (l >> 4);
  f.v = *reinterpret_cast<const yskn_h8*>(q);
}
// B row major: element (k, n) at p[k * ld + n].
__device__ __forceinline__ void load_matrix_sync(fragment<matrix_b, 16, 16, 16, __half, row_major>& f, const __half* p, unsigned ld) {
  const int l = yskn_lane();
  const _Float16* q = reinterpret_cast<const _Float16*>(p) + (size_t)(8 * (l >> 4)) * ld + (l & 15);
#pragma unroll
  for (int e = 0; e < 8; ++e) f.v[e] = q[(size_t)e * ld];
}

template <typename LA, typename LB>
__device__ __forceinline__ void mma_sync(fragment<accumulator, 16, 16, 16, float>& d, const fragment<matrix_a, 16, 16, 16, __half, LA>& a,
                                         const fragment<matrix_b, 16, 16, 16, __half, LB>& b,
                                         const fragment<accumulator, 16, 16, 16, float>& c) {
  d.v = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a.v, b.v, c.v);
}

// Accumulator from memory (row or column major).
__device__ __forceinline__ void load_matrix_sync(fragment<accumulator, 16, 16, 16, float>& f, const float* p, unsigned ld, layout_t layout) {
  const int l = yskn_lane();
  const int col = l & 15, r0 = 8 * (l >> 4);
  if (layout == mem_row_major) {
#pragma unroll
    for (int i = 0; i < 8; ++i) f.v[i] = p[(size_t)(r0 + i) * ld + col];
  } else {
#pragma unroll
    for (int i = 0; i < 8; ++i) f.v[i] = p[(size_t)col * ld + r0 + i];
  }
}

__device__ __forceinline__ void store_matrix_sync(float* p, const fragment<accumulator, 16, 16, 16, float>& f, unsigned ld, layout_t layout) {
  const int l = yskn_lane();
  const int col = l & 15, r0 = 8 * (l >> 4);
  if (layout == mem_row_major) {
#pragma unroll
    for (int i = 0; i < 8; ++i) p[(size_t)(r0 + i) * ld + col] = f.v[i];
  } else {
#pragma unroll
    for (int i = 0; i < 8; ++i) p[(size_t)col * ld + r0 + i] = f.v[i];
  }
}

}  // namespace wmma
}  // namespace nvcuda
