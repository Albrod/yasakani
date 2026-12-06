// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KVX-Gosset Tensor Core Attention Kernel for YASAKANI
// ============================================================================
// q35_atx_kvx.cu -- Shared RotG4 Tensor Core / Volta / RDNA4 Attention
//                   primitives and dispatchers for Qwen3.8-27B.
// ============================================================================

#include "pdl.cuh"
#include "q35.hpp"
#include "gpu_caps.hpp"
#include "volta_compat.cuh"
#include "prefill_mode.hpp"
#include "yasakani_kvx.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <mma.h>
#if defined(YSKN_HIP_RDNA4)
#include "hip/rdna4/rdna4_helpers.cuh"
#endif
#include <cmath>
#include <stdexcept>
#include <type_traits>

namespace yskn {

using namespace yskn_kvx;

namespace {

__device__ __forceinline__ void kvx_atx_mma_bf16(float* c, const unsigned* a, unsigned b0, unsigned b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  (void)c; (void)a; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ void kvx_ldm4(unsigned* r, const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const unsigned s = (unsigned)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
#else
  (void)p; r[0] = r[1] = r[2] = r[3] = 0u;
#endif
}

__device__ __forceinline__ void kvx_ldm4t(unsigned* r, const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const unsigned s = (unsigned)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
#else
  (void)p; r[0] = r[1] = r[2] = r[3] = 0u;
#endif
}

__device__ __forceinline__ void kvx_cp16(void* smem, const void* gmem) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
               :: "r"((unsigned)__cvta_generic_to_shared(smem)), "l"(gmem));
#else
  *reinterpret_cast<uint4*>(smem) = *reinterpret_cast<const uint4*>(gmem);
#endif
}

__device__ __forceinline__ void kvx_cp8(void* smem, const void* gmem) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n"
               :: "r"((unsigned)__cvta_generic_to_shared(smem)), "l"(gmem));
#else
  *reinterpret_cast<uint2*>(smem) = *reinterpret_cast<const uint2*>(gmem);
#endif
}

__device__ __forceinline__ void kvx_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;\n" ::);
#endif
}
template <int N>
__device__ __forceinline__ void kvx_waitn() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#endif
}

__device__ __forceinline__ unsigned kvx_pack_bf16x2(float lo, float hi) {
  return yskn_f2bf2_rne(lo, hi);
}

__device__ __forceinline__ float kvx_bf_lo(unsigned w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float kvx_bf_hi(unsigned w) { return __uint_as_float(w & 0xffff0000u); }

__device__ __forceinline__ void kvx_split_bounds(
    int len, int S, int split, int thr, bool has_ring, int& lo_out, int& hi_out) {
  if (split >= S) { lo_out = len; hi_out = len; return; }
  if (!has_ring || thr >= len) {
    const int per = (len + S - 1) / S;
    lo_out = split * per;
    hi_out = min(len, lo_out + per);
    return;
  }
  // Ring tail [thr, len) reads BF16 (1024 B/row vs 272 B/row RotG4 = 3.76x).
  // Weight ring rows by W = 4 (>> 2, zero division) so the tail spreads across
  // ~4 splits instead of choking 1 straggler CTA! Pure function of (len, S, thr, split).
  const int comp_n = thr;
  const int ring_n = len - thr;
  const int w_tot  = comp_n + (ring_n << 2);
  const int w_per  = (w_tot + S - 1) / S;
  auto w_to_k = [&](int w) -> int {
    if (w <= comp_n) return w;
    return min(len, comp_n + ((w - comp_n) >> 2));
  };
  lo_out = w_to_k(split * w_per);
  hi_out = (split + 1 == S) ? len : w_to_k((split + 1) * w_per);
}

} // namespace

#include "q35_atx_rotg4.cuh"
#include "q35_atx_rotg4_fa2.cuh"
#include "q35_atx_rotg4_volta.cuh"

#ifndef YSKN_ROTG4_MS_TU
void init_q35_atx_kvx_attrs() {
  if (gpu_volta_path()) {
    init_q35_rotg4_volta_attrs();
    return;
  }
  init_q35_atx_rotg4_attrs();
  init_q35_atx_rotg4_fa2_attrs();
}

static bool dispatch_q35_atx_kvx_impl(const Q35AtxKvxArgs& U, cudaStream_t st, bool allow_head_first) {
  if (gpu_volta_path()) return launch_q35_atx_rotg4_volta(U, st);
  return launch_q35_atx_rotg4_impl(U, st, allow_head_first);
}

void launch_q35_atx_kvx(const Q35AtxKvxArgs& U, cudaStream_t st) {
  dispatch_q35_atx_kvx_impl(U, st, false);
}

bool launch_q35_prefill_atx_kvx(const Q35AtxKvxArgs& U, cudaStream_t st) {
  return dispatch_q35_atx_kvx_impl(U, st, q35_prefill_v2());
}

__global__ void __launch_bounds__(32) rotg4_ring_commit_kernel(
    const uint16_t* __restrict__ pf_k, const uint16_t* __restrict__ pf_v,
    uint16_t* __restrict__ dst_k, uint16_t* __restrict__ dst_v,
    const int* __restrict__ d_base_s, int src_off, int pf_cap, int ring_cap, int dst_pos_off, int kvh_n) {
  pdl_wait(); pdl_trigger();
  const int t   = blockIdx.x;
  const int kv  = blockIdx.y / kvh_n;
  const int kvh = blockIdx.y % kvh_n;
  const int c   = threadIdx.x; // 0..31 -> 32 x uint4 = 512 bytes = 256 bf16
  const int dst_slot = (*d_base_s + dst_pos_off + t) % ring_cap;
  const uint16_t* src = (kv ? pf_v : pf_k) + ((size_t)kvh * pf_cap + (src_off + t)) * Q35_HD;
  uint16_t*       dst = (kv ? dst_v : dst_k) + ((size_t)kvh * ring_cap + dst_slot) * Q35_HD;
  reinterpret_cast<uint4*>(dst)[c] = reinterpret_cast<const uint4*>(src)[c];
}

void launch_rotg4_ring_commit(
    const uint16_t* pf_k, const uint16_t* pf_v,
    uint16_t* dst_k, uint16_t* dst_v,
    const int* d_base_s, int src_off, int n_rows, int pf_cap, int ring_cap, cudaStream_t st, int dst_pos_off, int kvh_n) {
  if (n_rows <= 0 || ring_cap <= 0 || !pf_k || !dst_k) return;
  launch_k(rotg4_ring_commit_kernel, dim3(n_rows, 2 * kvh_n), dim3(32), 0, st,
           pf_k, pf_v, dst_k, dst_v, d_base_s, src_off, pf_cap, ring_cap, dst_pos_off, kvh_n);
}
#endif // !YSKN_ROTG4_MS_TU

} // namespace yskn
