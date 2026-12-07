// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
//
// Device helpers of the RDNA 4 (gfx1200 / gfx1201) path, -DYSKN_HIP=ON with gfx12 targets only (YSKN_HIP_RDNA4).
// LDS loads/stores by byte offset, the gfx12 integer WMMA (v_wmma_i32_16x16x16_iu8) and the conversions between the
// NVIDIA mma.sync fragment order and the native WMMA register order. Measured layout on a Radeon AI PRO R9700 (wave32):
//   A / B (f16 and iu8): lane l holds row (column) l & 15, k = 8 * (l >> 4) + e
//   C / D:               lane l holds column l & 15, rows 8 * (l >> 4) + i
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx1200__) && !defined(__gfx1201__)
#error "src/hip/rdna4 is for gfx1200 / gfx1201 only (YSKN_HIP_RDNA4)"
#endif

namespace yskn_hip {

// ---------------------------------------------------------------- LDS addressing
// On AMD the low 32 bits of a generic pointer into the shared (LDS) aperture are the LDS offset, so the
// yskn_hip::smem_off() value the kernels pass around is simply that.
typedef __attribute__((address_space(3))) unsigned lds_u32;
typedef __attribute__((address_space(3))) unsigned short lds_u16;
typedef unsigned u32x4_t __attribute__((ext_vector_type(4)));
typedef unsigned u32x2_t __attribute__((ext_vector_type(2)));
typedef __attribute__((address_space(3))) u32x4_t lds_u128;
typedef __attribute__((address_space(3))) u32x2_t lds_u64;
__device__ __forceinline__ unsigned smem_off(const void* p) { return (unsigned)(uintptr_t)p; }
__device__ __forceinline__ unsigned lds_ld32(unsigned off) { return *(const lds_u32*)(uintptr_t)off; }
__device__ __forceinline__ unsigned lds_ld16(unsigned off) { return *(const lds_u16*)(uintptr_t)off; }
__device__ __forceinline__ uint4 lds_ld128(unsigned off) { const u32x4_t v = *(const lds_u128*)(uintptr_t)off; return make_uint4(v.x, v.y, v.z, v.w); }
__device__ __forceinline__ void lds_st128(unsigned off, uint4 v) { u32x4_t w; w.x = v.x; w.y = v.y; w.z = v.z; w.w = v.w; *(lds_u128*)(uintptr_t)off = w; }
__device__ __forceinline__ void lds_st64(unsigned off, uint2 v) { u32x2_t w; w.x = v.x; w.y = v.y; *(lds_u64*)(uintptr_t)off = w; }
__device__ __forceinline__ void lds_st32(unsigned off, unsigned v) { *(lds_u32*)(uintptr_t)off = v; }

// ---------------------------------------------------------------- cp.async -> synchronous copies
// cp.async.{cg,ca}.shared.global [dst], [src], N : the data lands in shared memory before the matching wait; a
// plain copy by the same thread gives the same visibility (the kernels __syncthreads() after the wait anyway).
__device__ __forceinline__ void cp16(void* smem, const void* gmem) { *reinterpret_cast<uint4*>(smem) = *reinterpret_cast<const uint4*>(gmem); }
__device__ __forceinline__ void cp8(void* smem, const void* gmem) { *reinterpret_cast<uint2*>(smem) = *reinterpret_cast<const uint2*>(gmem); }
__device__ __forceinline__ void cp4(void* smem, const void* gmem) { *reinterpret_cast<unsigned*>(smem) = *reinterpret_cast<const unsigned*>(gmem); }
__device__ __forceinline__ void cp16_off(unsigned soff, const void* gmem) { lds_st128(soff, *reinterpret_cast<const uint4*>(gmem)); }
__device__ __forceinline__ void cp_commit() {}
__device__ __forceinline__ void cp_wait_all() {}
template <int N> __device__ __forceinline__ void cp_wait_group() {}

// ---------------------------------------------------------------- small intrinsics
// v_dot4_i32_iu8 (gfx11+): c + sum of the four byte products, exact in int32 like __dp4a.
__device__ __forceinline__ int dp4a_ss(unsigned a, unsigned b, int c) {   // 4 x (s8 * s8) + c
  return __builtin_amdgcn_sudot4(true, (int)a, true, (int)b, c, false);
}
__device__ __forceinline__ int dp4a_us(unsigned a, unsigned b, int c) {   // 4 x (u8 * s8) + c
  return __builtin_amdgcn_sudot4(false, (int)a, true, (int)b, c, false);
}
__device__ __forceinline__ int dp4a(int a, int b, int c) { return dp4a_ss((unsigned)a, (unsigned)b, c); }
__device__ __forceinline__ int dp4a(unsigned a, unsigned b, int c) { return dp4a_ss(a, b, c); }
__device__ __forceinline__ int dp4a(unsigned a, int b, int c) { return dp4a_ss(a, (unsigned)b, c); }
__device__ __forceinline__ int dp4a(int a, unsigned b, int c) { return dp4a_ss((unsigned)a, b, c); }
__device__ __forceinline__ unsigned dp4a(unsigned a, unsigned b, unsigned c) { return (unsigned)dp4a_ss(a, b, (int)c); }

__device__ __forceinline__ unsigned short f2bf(float f) {                 // __float2bfloat16_rn: round to nearest even
  unsigned u = __float_as_uint(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return (unsigned short)((u >> 16) | 0x40u);
  const unsigned r = 0x7fffu + ((u >> 16) & 1u);
  return (unsigned short)((u + r) >> 16);
}
__device__ __forceinline__ unsigned f2bf2(float lo, float hi) { return (unsigned)f2bf(lo) | ((unsigned)f2bf(hi) << 16); }   // __floats2bfloat162_rn as bits
__device__ __forceinline__ float bf2f(unsigned short b) { return __uint_as_float((unsigned)b << 16); }
__device__ __forceinline__ float h2f_bits(unsigned short h) { return __half2float(__ushort_as_half(h)); }

__device__ __forceinline__ void nanosleep(unsigned ns) { (void)ns; __builtin_amdgcn_s_sleep(1); }
template <typename T> __device__ __forceinline__ void stcg(T* p, T v) { __builtin_nontemporal_store(v, p); }
__device__ __forceinline__ unsigned ld_acquire_gpu(const unsigned* p) { return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT); }
__device__ __forceinline__ unsigned long long globaltimer_ns() { return wall_clock64() * 10ull; }   // 100 MHz constant clock on current AMD GPUs
__device__ __forceinline__ void prefetch_l1(const void*) {}
__device__ __forceinline__ void prefetch_l2(const void*) {}
__device__ __forceinline__ void mad_wide_s32(long long& acc, int a, int b) { acc += (long long)a * (long long)b; }
template <typename T> __device__ __forceinline__ void keep(T& x) { asm volatile("" : "+v"(x)); }   // opaque to the optimizer
__device__ __forceinline__ void touch_u32(const void* p) { unsigned x = __ldg(reinterpret_cast<const unsigned*>(p)); keep(x); }

// ---------------------------------------------------------------- ldmatrix (x4, b16, optional .trans)
// Lane l supplies the address of row (l & 7) of matrix (l >> 3). Result i of lane l holds elements
// (row l >> 2, cols 2 * (l & 3), +1) of matrix i (non-transposed) or of its transpose.
__device__ __forceinline__ void ldmatrix_x4(unsigned* r, unsigned soff) {
  const int lane = __lane_id();
  #pragma unroll
  for (int i = 0; i < 4; ++i) { const unsigned ra = __shfl(soff, 8 * i + (lane >> 2)); r[i] = lds_ld32(ra + 4u * (lane & 3)); }
}
__device__ __forceinline__ void ldmatrix_x4_trans(unsigned* r, unsigned soff) {
  const int lane = __lane_id();
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const unsigned ra0 = __shfl(soff, 8 * i + 2 * (lane & 3)), ra1 = __shfl(soff, 8 * i + 2 * (lane & 3) + 1);
    r[i] = lds_ld16(ra0 + 2u * (lane >> 2)) | (lds_ld16(ra1 + 2u * (lane >> 2)) << 16);
  }
}
__device__ __forceinline__ void ldmatrix_x4(unsigned* r, const void* p) { ldmatrix_x4(r, smem_off(p)); }
__device__ __forceinline__ void ldmatrix_x4_trans(unsigned* r, const void* p) { ldmatrix_x4_trans(r, smem_off(p)); }

// ---------------------------------------------------------------- mma.sync emulation (PTX fragment layouts)
// m16n8k32 .s8/.u8 x .s8 -> .s32. groupID g = lane >> 2, t = lane & 3.
//   A reg0: row g, k 4t..4t+3; reg1: row g+8, same k; reg2: row g, k 16+4t..; reg3: row g+8, k 16+4t..
//   B reg0: k 4t..4t+3, col g; reg1: k 16+4t.., col g.   D: (g,2t) (g,2t+1) (g+8,2t) (g+8,2t+1).
template <bool AU8>
__device__ __forceinline__ void mma_m16n8k32_i8(int* d, const unsigned* a, unsigned b0, unsigned b1) {
  const int lane = __lane_id(), g = lane >> 2, t = lane & 3;
  int d0 = d[0], d1 = d[1], d2 = d[2], d3 = d[3];
  #pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int la = 4 * g + q, lb0 = 8 * t + q, lb1 = 8 * t + 4 + q;   // lb0: lanes with groupID 2t; lb1: groupID 2t+1
    const unsigned A0 = __shfl(a[0], la), A1 = __shfl(a[1], la), A2 = __shfl(a[2], la), A3 = __shfl(a[3], la);
    const unsigned B0c0 = __shfl(b0, lb0), B1c0 = __shfl(b1, lb0), B0c1 = __shfl(b0, lb1), B1c1 = __shfl(b1, lb1);
    if constexpr (AU8) {
      d0 = dp4a_us(A0, B0c0, d0); d0 = dp4a_us(A2, B1c0, d0);
      d1 = dp4a_us(A0, B0c1, d1); d1 = dp4a_us(A2, B1c1, d1);
      d2 = dp4a_us(A1, B0c0, d2); d2 = dp4a_us(A3, B1c0, d2);
      d3 = dp4a_us(A1, B0c1, d3); d3 = dp4a_us(A3, B1c1, d3);
    } else {
      d0 = dp4a_ss(A0, B0c0, d0); d0 = dp4a_ss(A2, B1c0, d0);
      d1 = dp4a_ss(A0, B0c1, d1); d1 = dp4a_ss(A2, B1c1, d1);
      d2 = dp4a_ss(A1, B0c0, d2); d2 = dp4a_ss(A3, B1c0, d2);
      d3 = dp4a_ss(A1, B0c1, d3); d3 = dp4a_ss(A3, B1c1, d3);
    }
  }
  d[0] = d0; d[1] = d1; d[2] = d2; d[3] = d3;
}
__device__ __forceinline__ void mma_s8s8(int* d, const unsigned* a, unsigned b0, unsigned b1) { mma_m16n8k32_i8<false>(d, a, b0, b1); }
__device__ __forceinline__ void mma_u8s8(int* d, const unsigned* a, unsigned b0, unsigned b1) { mma_m16n8k32_i8<true>(d, a, b0, b1); }

// m16n8k16 .bf16/.f16 -> .f32.
//   A reg0: row g, k 2t,2t+1; reg1: row g+8; reg2: row g, k 8+2t..; reg3: row g+8, k 8+2t..
//   B reg0: k 2t,2t+1, col g; reg1: k 8+2t.., col g.   D as above (f32).
// Products of two bf16 / f16 values are exact in f32; the sums are ordered k ascending, which is not
// necessarily the tensor core's order, so the last bits can differ from the NVIDIA result.
template <bool F16>
__device__ __forceinline__ float dot2_16(unsigned x, unsigned y) {
  float xl, xh, yl, yh;
  if constexpr (F16) { xl = h2f_bits(x & 0xffffu); xh = h2f_bits(x >> 16); yl = h2f_bits(y & 0xffffu); yh = h2f_bits(y >> 16); }
  else { xl = __uint_as_float(x << 16); xh = __uint_as_float(x & 0xffff0000u); yl = __uint_as_float(y << 16); yh = __uint_as_float(y & 0xffff0000u); }
  return __fadd_rn(__fmul_rn(xl, yl), __fmul_rn(xh, yh));
}
template <bool F16>
__device__ __forceinline__ void mma_m16n8k16_f(float* c, const unsigned* a, unsigned b0, unsigned b1) {
  const int lane = __lane_id(), g = lane >> 2, t = lane & 3;
  float c0 = c[0], c1 = c[1], c2 = c[2], c3 = c[3];
  #pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int la = 4 * g + q, lb0 = 8 * t + q, lb1 = 8 * t + 4 + q;
    const unsigned A0 = __shfl(a[0], la), A1 = __shfl(a[1], la), A2 = __shfl(a[2], la), A3 = __shfl(a[3], la);
    const unsigned B0c0 = __shfl(b0, lb0), B1c0 = __shfl(b1, lb0), B0c1 = __shfl(b0, lb1), B1c1 = __shfl(b1, lb1);
    c0 = __fadd_rn(c0, __fadd_rn(dot2_16<F16>(A0, B0c0), dot2_16<F16>(A2, B1c0)));
    c1 = __fadd_rn(c1, __fadd_rn(dot2_16<F16>(A0, B0c1), dot2_16<F16>(A2, B1c1)));
    c2 = __fadd_rn(c2, __fadd_rn(dot2_16<F16>(A1, B0c0), dot2_16<F16>(A3, B1c0)));
    c3 = __fadd_rn(c3, __fadd_rn(dot2_16<F16>(A1, B0c1), dot2_16<F16>(A3, B1c1)));
  }
  c[0] = c0; c[1] = c1; c[2] = c2; c[3] = c3;
}
__device__ __forceinline__ void mma_bf16(float* c, const unsigned* a, unsigned b0, unsigned b1) { mma_m16n8k16_f<false>(c, a, b0, b1); }
__device__ __forceinline__ void mma_f16(float* c, const unsigned* a, unsigned b0, unsigned b1) { mma_m16n8k16_f<true>(c, a, b0, b1); }

// ---------------------------------------------------------------- RDNA4 WMMA 16x16x16 int8 (wave32), layouts measured on gfx1201
// Operands: lane l holds row (A) / column (B) l & 15 and k-slots (h = l >> 4, reg j, byte b), bytes of the same slot are
// multiplied together.  Result: lane l holds column l & 15, rows 8 * (l >> 4) + i for i = 0..7.
// With the k-slot numbering k = 8h + 4j + b, the PTX m16n8k32 A fragment (lane 4g+t: reg0 row g k 4t.., reg1 row g+8,
// reg2 row g k 16+4t.., reg3 row g+8 k 16+4t..) maps to two WMMA A operands (k 0..15 and 16..31) by shuffles, and the
// PTX B fragment (lane 4g+t: reg0 k 4t.. col g, reg1 k 16+4t..) to WMMA B columns 0..7 (8..15 free for a second tile).
typedef int wmma_v2i __attribute__((ext_vector_type(2)));
typedef int wmma_v8i __attribute__((ext_vector_type(8)));
__device__ __forceinline__ wmma_v8i wmma_i8_zero() { wmma_v8i z; z[0] = z[1] = z[2] = z[3] = z[4] = z[5] = z[6] = z[7] = 0; return z; }
__device__ __forceinline__ void wmma_s8s8(wmma_v8i& acc, wmma_v2i a, wmma_v2i b) { acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, acc, false); }
__device__ __forceinline__ void wmma_u8s8(wmma_v8i& acc, wmma_v2i a, wmma_v2i b) { acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false, a, true, b, acc, false); }
// PTX A fragment (4 regs) -> WMMA A operands for k 0..15 (lo) and 16..31 (hi).
__device__ __forceinline__ void wmma_a_from_ptx(const unsigned* a, wmma_v2i& lo, wmma_v2i& hi) {
  const int l = __lane_id(), r = l & 15, h = l >> 4, src = 4 * (r & 7) + 2 * h;
  const int a0 = __shfl((int)a[0], src), a1 = __shfl((int)a[1], src), a0b = __shfl((int)a[0], src + 1), a1b = __shfl((int)a[1], src + 1);
  const int a2 = __shfl((int)a[2], src), a3 = __shfl((int)a[3], src), a2b = __shfl((int)a[2], src + 1), a3b = __shfl((int)a[3], src + 1);
  lo.x = r < 8 ? a0 : a1; lo.y = r < 8 ? a0b : a1b;
  hi.x = r < 8 ? a2 : a3; hi.y = r < 8 ? a2b : a3b;
}
// PTX B fragment (b0: k 0..15, b1: k 16..31, 8 columns) -> WMMA B operands; columns 8..15 take a second fragment or zero.
__device__ __forceinline__ void wmma_b_from_ptx(unsigned b0, unsigned b1, wmma_v2i& lo, wmma_v2i& hi) {
  const int l = __lane_id(), c = l & 15, h = l >> 4, src = 4 * (c & 7) + 2 * h;
  const int x0 = __shfl((int)b0, src), x1 = __shfl((int)b0, src + 1), y0 = __shfl((int)b1, src), y1 = __shfl((int)b1, src + 1);
  lo.x = c < 8 ? x0 : 0; lo.y = c < 8 ? x1 : 0; hi.x = c < 8 ? y0 : 0; hi.y = c < 8 ? y1 : 0;
}
__device__ __forceinline__ int wmma_pick8(const wmma_v8i& v, int i) {
  int r = v[0];
  r = i == 1 ? v[1] : r; r = i == 2 ? v[2] : r; r = i == 3 ? v[3] : r; r = i == 4 ? v[4] : r; r = i == 5 ? v[5] : r; r = i == 6 ? v[6] : r; r = i == 7 ? v[7] : r;
  return r;
}
// One element of the WMMA result as seen by the PTX D layout: value (row, col) of the 16x16 tile.
__device__ __forceinline__ int wmma_d_at(const wmma_v8i& acc, int row, int col) {
  const int src = col + 16 * (row >> 3), i = row & 7;
  wmma_v8i v;
  #pragma unroll
  for (int q = 0; q < 8; ++q) v[q] = __shfl(acc[q], src);
  return wmma_pick8(v, i);
}
// WMMA result -> PTX m16n8 D fragment (4 ints) of the 8-column half col0 (0 or 8): lane 4g+t gets (g, col0+2t), (g, col0+2t+1), (g+8, ..), (g+8, ..+1).
__device__ __forceinline__ void wmma_d_to_ptx(const wmma_v8i& acc, int* d, int col0) {
  const int l = __lane_id(), g = l >> 2, t = l & 3;
  d[0] = wmma_d_at(acc, g, col0 + 2 * t); d[1] = wmma_d_at(acc, g, col0 + 2 * t + 1);
  d[2] = wmma_d_at(acc, g + 8, col0 + 2 * t); d[3] = wmma_d_at(acc, g + 8, col0 + 2 * t + 1);
}
// mma.sync m16n8k32 s8 x s8 on WMMA: same inputs and result as mma_s8s8 (used where the caller keeps PTX layouts).
__device__ __forceinline__ void mma_s8s8_wmma(int* d, const unsigned* a, unsigned b0, unsigned b1) {
  wmma_v2i alo, ahi, blo, bhi; wmma_a_from_ptx(a, alo, ahi); wmma_b_from_ptx(b0, b1, blo, bhi);
  wmma_v8i acc = wmma_i8_zero(); wmma_s8s8(acc, alo, blo); wmma_s8s8(acc, ahi, bhi);
  int e[4]; wmma_d_to_ptx(acc, e, 0);
  d[0] += e[0]; d[1] += e[1]; d[2] += e[2]; d[3] += e[3];
}

// ---------------------------------------------------------------- RDNA4 WMMA 16x16x16 bf16 / f16 -> f32 (wave32), layouts measured on gfx1201
// Operand: lane l holds row (A) / column (B) l & 15 and elements e = 0..7 for k = 8 * (l >> 4) + e.
// Result: lane l holds column l & 15, rows 8 * (l >> 4) + i for i = 0..7 (the same layout as a B operand).
typedef __bf16 wmma_v8bf __attribute__((ext_vector_type(8)));
typedef _Float16 wmma_v8h __attribute__((ext_vector_type(8)));
typedef float wmma_v8f __attribute__((ext_vector_type(8)));
union wmma_op16 { u32x4_t u; wmma_v8bf bf; wmma_v8h h; };
__device__ __forceinline__ wmma_v8f wmma_f_zero() { wmma_v8f z; z[0] = z[1] = z[2] = z[3] = z[4] = z[5] = z[6] = z[7] = 0.f; return z; }
template <bool F16> __device__ __forceinline__ void wmma_16(wmma_v8f& acc, uint4 a, uint4 b) {
  wmma_op16 ua, ub; ua.u.x = a.x; ua.u.y = a.y; ua.u.z = a.z; ua.u.w = a.w; ub.u.x = b.x; ub.u.y = b.y; ub.u.z = b.z; ub.u.w = b.w;
  if constexpr (F16) acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(ua.h, ub.h, acc);
  else acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(ua.bf, ub.bf, acc);
}

// ---------------------------------------------------------------- RDNA4 WMMA 16x16x16 fp8(E4M3FN) -> f32 (wave32, 2x FP16 rate)
// Same operand & result lane layout as iu8 WMMA: lane l holds row(A)/col(B) l & 15, k = 8*(l>>4) + 0..7; D holds col l & 15, rows 8*(l>>4) + 0..7.
__device__ __forceinline__ void wmma_fp8(wmma_v8f& acc, wmma_v2i a, wmma_v2i b) {
  acc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, acc);
}
__device__ __forceinline__ uint32_t cvt_pk4_fp8_f32(float f0, float f1, float f2, float f3) {
  int pk = 0;
  pk = __builtin_amdgcn_cvt_pk_fp8_f32(f0, f1, pk, false);
  pk = __builtin_amdgcn_cvt_pk_fp8_f32(f2, f3, pk, true);
  return static_cast<uint32_t>(pk);
}

// ---------------------------------------------------------------- LNORD stream in WMMA lane order -> mma.sync fragment
// The HIP build lays the LNORD weight stream out per WMMA lane (lnord.cu): lane (r = lane & 15, h = lane >> 4) decodes row r,
// n0 = k 8h + 0..3, n1 = k 8h + 4..7, n2 = k 16 + 8h + 0..3, n3 = k 16 + 8h + 4..7.  This rebuilds the m16n8k32 A fragment
// (lane 4g + t: a0 row g k 4t.., a1 row g + 8, a2 row g k 16 + 4t.., a3 row g + 8) for the kernels that still use it.
__device__ __forceinline__ void lno_ptx_from_native(unsigned n0, unsigned n1, unsigned n2, unsigned n3, unsigned* a) {
  const int lane = __lane_id(), g = lane >> 2, t = lane & 3, s0 = g + 16 * (t >> 1), s1 = s0 + 8; const bool odd = (t & 1) != 0;
  const unsigned x0 = __shfl(n0, s0), x1 = __shfl(n1, s0), z0 = __shfl(n2, s0), z1 = __shfl(n3, s0);
  const unsigned y0 = __shfl(n0, s1), y1 = __shfl(n1, s1), u0 = __shfl(n2, s1), u1 = __shfl(n3, s1);
  a[0] = odd ? x1 : x0; a[1] = odd ? y1 : y0; a[2] = odd ? z1 : z0; a[3] = odd ? u1 : u0;
}

// ---------------------------------------------------------------- named barriers (bar.sync id, nthreads)
// AMD has one hardware barrier per workgroup, so a barrier among a subset of waves is a counter in LDS: each
// arrival of a wave adds one, and arrival number n (counting from 0) waits until (n / nwaves + 1) * nwaves
// arrivals are in. The counters must be zeroed once at the start of the kernel (named_bar_init()).
__device__ __forceinline__ unsigned* named_bar_slots() { __shared__ unsigned s_yskn_nb[16]; return s_yskn_nb; }
__device__ __forceinline__ void named_bar_init() {
  unsigned* s = named_bar_slots();
  if (threadIdx.x < 16) s[threadIdx.x] = 0u;
  __syncthreads();
}
__device__ __forceinline__ void named_bar(int id, int nthreads) {
  unsigned* s = named_bar_slots() + id;
  const unsigned nw = (unsigned)nthreads >> 5;
  __threadfence_block();
  __builtin_amdgcn_wave_barrier();
  if (__lane_id() == 0) {
    const unsigned n = __hip_atomic_fetch_add(s, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_WORKGROUP);
    const unsigned target = (n / nw + 1u) * nw;
    while (__hip_atomic_load(s, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_WORKGROUP) < target) __builtin_amdgcn_s_sleep(1);
  }
  __builtin_amdgcn_wave_barrier();
  __threadfence_block();
}

}  // namespace yskn_hip
