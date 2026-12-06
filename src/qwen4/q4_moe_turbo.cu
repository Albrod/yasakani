// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
// ============================================================================
// q4_moe_turbo.cu — Ultra-Fast NVFP4 SwiGLU MoE Implementation v3 (sm_120a)
//   - Zero spills across ALL kernels (M=1, M=8 Grouped, M>=64 NVFP4 TC)
//   - Cache-streaming (`ld.global.cs`) weight loads prevent L1/L2 eviction of x/act/out
//   - FP16 `act_h` & `x_h` uint4 direct loads eliminate inner-loop float->half conversions
//   - 1-expert-per-CTA contiguous-burst atomic W2 eliminates SMEM/sync/pair_out/reduce8
// ============================================================================
#include "q4_moe_turbo.cuh"
#if !Q4_IS_HIP || defined(YSKN_HIP_RDNA4)
#include "q4_quant_dev.cuh"
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#endif
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace yskn_q4 {

cudaError_t Q4MoeTurboWorkspace::allocate(int max_tokens, int H, int I, int planes) {
  free_all();
  max_T = max_tokens;
  max_planes = planes;
  const size_t max_pairs = static_cast<size_t>(max_tokens) * kTopK;

  auto alloc = [](auto** p, size_t bytes) -> cudaError_t {
    return cudaMalloc(reinterpret_cast<void**>(p), std::max<size_t>(bytes, 256));
  };
  cudaError_t e = cudaSuccess;
  if ((e = alloc(&d_gcount,   sizeof(int32_t))) != cudaSuccess) goto fail;
  if ((e = alloc(&d_gexp,     kE * sizeof(int32_t))) != cudaSuccess) goto fail;
  if ((e = alloc(&d_goff,     (kE + 1) * sizeof(int32_t))) != cudaSuccess) goto fail;
  if ((e = alloc(&d_gpairs,   max_pairs * sizeof(int32_t))) != cudaSuccess) goto fail;
  if ((e = alloc(&d_cnt,      kE * sizeof(int32_t))) != cudaSuccess) goto fail;
  if ((e = alloc(&d_wpos,     kE * sizeof(int32_t))) != cudaSuccess) goto fail;
  if ((e = alloc(&d_act,      max_pairs * static_cast<size_t>(I) * sizeof(float))) != cudaSuccess) goto fail;
  if ((e = alloc(&d_pair_out, max_pairs * static_cast<size_t>(H) * sizeof(float))) != cudaSuccess) goto fail;
  if ((e = alloc(&d_x_h,      static_cast<size_t>(max_tokens) * H * sizeof(__half))) != cudaSuccess) goto fail;
  if ((e = alloc(&d_act_h,    max_pairs * static_cast<size_t>(I) * sizeof(__half))) != cudaSuccess) goto fail;

  {
    const size_t max_elems = std::max(static_cast<size_t>(max_tokens) * H,
                                      max_pairs * static_cast<size_t>(I));
    const size_t per_plane = max_elems / 2 + max_elems / 16 + 256;
    nvfp4_scratch_bytes = per_plane * static_cast<size_t>(std::max(1, planes));
    if ((e = alloc(&d_nvfp4_scratch, nvfp4_scratch_bytes)) != cudaSuccess) goto fail;
  }
  return cudaSuccess;

fail:
  free_all();
  return e;
}

void Q4MoeTurboWorkspace::free_all() {
  auto freep = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
  freep(d_gcount); freep(d_gexp); freep(d_goff); freep(d_gpairs);
  freep(d_cnt); freep(d_wpos); freep(d_act); freep(d_pair_out);
  freep(d_x_h); freep(d_act_h); freep(d_nvfp4_scratch);
  max_T = 0; max_planes = 0; nvfp4_scratch_bytes = 0;
}

namespace {

// ---- Portable load / PDL wrappers (zero PTX on Q4_NO_PTX; zero sm_90+/sm_120a on Q4_FORCE_SM70) ----
__device__ __forceinline__ uint4 lb_ld_evict_u4(const uint4* p) {
#if Q4_NO_PTX || Q4_FORCE_SM70
  return __ldg(p);
#else
  return q4_ld_evict_u4(p);
#endif
}

__device__ __forceinline__ uint4 lb_ldl2pf_u4(const uint4* p) {
#if Q4_NO_PTX || Q4_FORCE_SM70
  return __ldg(p);
#else
  return q4_ldl2pf_u4(p);
#endif
}

__device__ __forceinline__ uint32_t lb_ldl2pf_u32(const uint32_t* p) {
#if Q4_NO_PTX || Q4_FORCE_SM70
  return __ldg(p);
#else
  return q4_ldl2pf_u32(p);
#endif
}

__device__ __forceinline__ uint4 lb_ldca_u4(const uint4* p) {
#if Q4_NO_PTX || Q4_FORCE_SM70
  return *p;
#else
  return q4_ldca_u4(p);
#endif
}

__device__ __forceinline__ float4 lb_ldca_f4(const float4* p) {
#if Q4_NO_PTX || Q4_FORCE_SM70
  return *p;
#else
  return q4_ldca_f4(p);
#endif
}

__device__ __forceinline__ float lb_ldca_f32(const float* p) {
#if Q4_NO_PTX || Q4_FORCE_SM70
  return *p;
#else
  return q4_ldca_f32(p);
#endif
}

__device__ __forceinline__ uint32_t lb_ldca_u32(const uint32_t* p) {
#if Q4_NO_PTX || Q4_FORCE_SM70
  return *p;
#else
  return q4_ldca_u32(p);
#endif
}

__device__ __forceinline__ int32_t lb_ldca_i32(const int32_t* p) {
#if Q4_NO_PTX || Q4_FORCE_SM70
  return *p;
#else
  return q4_ldca_i32(p);
#endif
}

__device__ __forceinline__ float lb_ldcg_f32(const float* p) {
#if Q4_NO_PTX || Q4_FORCE_SM70
  return *p;
#else
  return q4_ldcg_f32(p);
#endif
}

__device__ __forceinline__ uint32_t lb_ldcg_u32(const uint32_t* p) {
#if Q4_NO_PTX || Q4_FORCE_SM70
  return *p;
#else
  return q4_ldcg_u32(p);
#endif
}

__device__ __forceinline__ int32_t lb_ldcg_i32(const int32_t* p) {
#if Q4_NO_PTX || Q4_FORCE_SM70
  return *p;
#else
  return q4_ldcg_i32(p);
#endif
}

__device__ __forceinline__ void lb_pdl_wait() {
#if Q4_HAS_SM90
  q4_pdl_wait();
#endif
}

__device__ __forceinline__ void lb_pdl_trigger() {
#if Q4_HAS_SM90
  q4_pdl_trigger();
#endif
}

inline bool lb_pdl_enabled(int domain_bit) {
#if Q4_NO_PTX || Q4_FORCE_SM70
  (void)domain_bit;
  return false;
#else
  return q4_pdl_enabled(domain_bit);
#endif
}

template <int DomainBit = 0, typename KernelFn, typename... Args>
inline void lb_launch_pdl(dim3 grid, dim3 block, size_t smem, cudaStream_t s, KernelFn fn, Args... args) {
#if Q4_NO_PTX || Q4_FORCE_SM70
  fn<<<grid, block, smem, s>>>(args...);
#else
  q4_launch_pdl<DomainBit>(grid, block, smem, s, fn, args...);
#endif
}

// ---- L2 Evict-First streaming loads for one-shot routed MoE weights (sm_90+ guarded!) ----
__device__ __forceinline__ uint4 ldl2pf_u4(const uint4* p) {
  return lb_ld_evict_u4(p);
}

template <int LoadMode>  // 0/1 = L2 evict-first (sm_90+: L1::no_allocate.L2::cache_hint.L2::256B), 2 = __ldg
__device__ __forceinline__ uint4 ld_w_u4(const uint4* p) {
  if constexpr (LoadMode == 2) return __ldg(p);
  else return lb_ld_evict_u4(p);
}

__device__ __forceinline__ uint16_t ldro_u16(const uint16_t* p) {
#if Q4_NO_PTX || Q4_FORCE_SM70
  return __ldg(p);
#else
  uint16_t r;
#if defined(YSKN_HIP_RDNA4)
  r = __ldg(reinterpret_cast<const unsigned short*>(p));
#else
  asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(r) : "l"(p));
#endif
  return r;
#endif
}

#if !Q4_HAS_SM120
__device__ __forceinline__ float lb_e4m3_to_f32(uint8_t b) {
  const uint16_t h = static_cast<uint16_t>(((uint32_t(b) & 0x80u) << 8) | ((uint32_t(b) & 0x7Fu) << 7));
  return __half2float(__ushort_as_half(h)) * 256.0f;
}

__device__ __forceinline__ uint32_t lb_e2m1_nib_to_f16bits(uint32_t nib) {
  const uint32_t n = nib & 7u;
  const uint32_t mag = (n < 2u) ? (n ? 0x3800u : 0u) : ((n << 9) + 0x3800u);
  return mag | ((nib & 8u) << 12);
}
#endif

// ---- Blackwell sm_120a hardware FP4/FP8 decode helpers (with bit-exact V100/HIP fallback) ----
__device__ __forceinline__ float2 e4m3x2_to_f32x2(uint16_t raw2) {
#if Q4_HAS_SM120
  return __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(raw2, __NV_E4M3)));
#else
  return make_float2(lb_e4m3_to_f32(static_cast<uint8_t>(raw2 & 0xFFu)),
                     lb_e4m3_to_f32(static_cast<uint8_t>(raw2 >> 8)));
#endif
}

__device__ __forceinline__ __half2 e2m1x2_to_h2(uint32_t byte) {
#if Q4_HAS_SM120
  return __half2(__nv_cvt_fp4x2_to_halfraw2(static_cast<uint8_t>(byte), __NV_E2M1));
#else
  const uint32_t u = lb_e2m1_nib_to_f16bits(byte) | (lb_e2m1_nib_to_f16bits(byte >> 4) << 16);
  __half2 h;
  memcpy(&h, &u, 4);
  return h;
#endif
}

__device__ __forceinline__ __half2 u32_as_h2(uint32_t u) {
  __half2 h;
  memcpy(&h, &u, 4);
  return h;
}

__device__ __forceinline__ float nvfp4_dot16_h2(
    uint32_t w0, uint32_t w1,
    __half2 x0, __half2 x1, __half2 x2, __half2 x3,
    __half2 x4, __half2 x5, __half2 x6, __half2 x7) {
  __half2 a0 = __hmul2(e2m1x2_to_h2(w0),       x0);
  __half2 a1 = __hmul2(e2m1x2_to_h2(w0 >> 8),  x1);
  a0 = __hfma2(e2m1x2_to_h2(w0 >> 16), x2, a0);
  a1 = __hfma2(e2m1x2_to_h2(w0 >> 24), x3, a1);
  a0 = __hfma2(e2m1x2_to_h2(w1),       x4, a0);
  a1 = __hfma2(e2m1x2_to_h2(w1 >> 8),  x5, a1);
  a0 = __hfma2(e2m1x2_to_h2(w1 >> 16), x6, a0);
  a1 = __hfma2(e2m1x2_to_h2(w1 >> 24), x7, a1);
  const __half2 s = __hadd2(a0, a1);
  return __half2float(s.x) + __half2float(s.y);
}

__device__ __forceinline__ float nvfp4_dot16_h2_u4(
    uint32_t w0, uint32_t w1, uint4 xa, uint4 xb) {
  return nvfp4_dot16_h2(
      w0, w1,
      u32_as_h2(xa.x), u32_as_h2(xa.y), u32_as_h2(xa.z), u32_as_h2(xa.w),
      u32_as_h2(xb.x), u32_as_h2(xb.y), u32_as_h2(xb.z), u32_as_h2(xb.w));
}

__device__ __forceinline__ void nvfp4_unpack16_h2(uint32_t w0, uint32_t w1, __half2 (&d)[8]) {
  d[0] = e2m1x2_to_h2(w0);       d[1] = e2m1x2_to_h2(w0 >> 8);
  d[2] = e2m1x2_to_h2(w0 >> 16); d[3] = e2m1x2_to_h2(w0 >> 24);
  d[4] = e2m1x2_to_h2(w1);       d[5] = e2m1x2_to_h2(w1 >> 8);
  d[6] = e2m1x2_to_h2(w1 >> 16); d[7] = e2m1x2_to_h2(w1 >> 24);
}

__device__ __forceinline__ float dot16_unpacked_u4(
    const __half2 (&d)[8], uint4 xa, uint4 xb) {
  __half2 a0 = __hmul2(d[0], u32_as_h2(xa.x));
  __half2 a1 = __hmul2(d[1], u32_as_h2(xa.y));
  a0 = __hfma2(d[2], u32_as_h2(xa.z), a0);
  a1 = __hfma2(d[3], u32_as_h2(xa.w), a1);
  a0 = __hfma2(d[4], u32_as_h2(xb.x), a0);
  a1 = __hfma2(d[5], u32_as_h2(xb.y), a1);
  a0 = __hfma2(d[6], u32_as_h2(xb.z), a0);
  a1 = __hfma2(d[7], u32_as_h2(xb.w), a1);
  const __half2 s = __hadd2(a0, a1);
  return __half2float(s.x) + __half2float(s.y);
}

__device__ __forceinline__ float nvfp4_dot16_f32(
    uint32_t w0, uint32_t w1,
    float4 x0, float4 x1, float4 x2, float4 x3) {
  float acc = 0.0f;
  {
    const float2 a = __half22float2(e2m1x2_to_h2(w0));
    const float2 b = __half22float2(e2m1x2_to_h2(w0 >> 8));
    acc = fmaf(a.x, x0.x, acc); acc = fmaf(a.y, x0.y, acc);
    acc = fmaf(b.x, x0.z, acc); acc = fmaf(b.y, x0.w, acc);
  }
  {
    const float2 a = __half22float2(e2m1x2_to_h2(w0 >> 16));
    const float2 b = __half22float2(e2m1x2_to_h2(w0 >> 24));
    acc = fmaf(a.x, x1.x, acc); acc = fmaf(a.y, x1.y, acc);
    acc = fmaf(b.x, x1.z, acc); acc = fmaf(b.y, x1.w, acc);
  }
  {
    const float2 a = __half22float2(e2m1x2_to_h2(w1));
    const float2 b = __half22float2(e2m1x2_to_h2(w1 >> 8));
    acc = fmaf(a.x, x2.x, acc); acc = fmaf(a.y, x2.y, acc);
    acc = fmaf(b.x, x2.z, acc); acc = fmaf(b.y, x2.w, acc);
  }
  {
    const float2 a = __half22float2(e2m1x2_to_h2(w1 >> 16));
    const float2 b = __half22float2(e2m1x2_to_h2(w1 >> 24));
    acc = fmaf(a.x, x3.x, acc); acc = fmaf(a.y, x3.y, acc);
    acc = fmaf(b.x, x3.z, acc); acc = fmaf(b.y, x3.w, acc);
  }
  return acc;
}

__device__ __forceinline__ void f4x4_to_h2x8(
    float4 x0, float4 x1, float4 x2, float4 x3, __half2 (&h)[8]) {
  h[0] = __float22half2_rn(make_float2(x0.x, x0.y));
  h[1] = __float22half2_rn(make_float2(x0.z, x0.w));
  h[2] = __float22half2_rn(make_float2(x1.x, x1.y));
  h[3] = __float22half2_rn(make_float2(x1.z, x1.w));
  h[4] = __float22half2_rn(make_float2(x2.x, x2.y));
  h[5] = __float22half2_rn(make_float2(x2.z, x2.w));
  h[6] = __float22half2_rn(make_float2(x3.x, x3.y));
  h[7] = __float22half2_rn(make_float2(x3.z, x3.w));
}

__device__ __forceinline__ float warp_sum(float v) {
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__device__ __forceinline__ float halfwarp_sum(float v) {
  #pragma unroll
  for (int o = 8; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

// ============================================================================
// PATH A: M == 1 Ultra-Fast Decode Kernels (ZERO spills, > 1.3 TB/s target!)
// ============================================================================

// A1: Zero-Spill, Zero-SMEM, Zero-Barrier Cross-Slice Pipelined W13 + SwiGLU!
//   - Outer loop over the 2 slices (blk32 = lane, lane+32) keeps ONLY 16 half2 regs
//     live at a time (0 B stack, 0 B spill!), shares x across PPW pairs, uses Blackwell
//     `ld.global.L1::no_allocate.L2::256B` streaming weight loads + `__ldg` cached scales,
//     software-pipelines ACROSS the Slice 0 -> Slice 1 boundary (zero 400-cycle stall!),
//     and fires early `griddepcontrol.launch_dependents` so W2 overlaps W13's tail wave!
template <bool UseH2, int NW, int PPW, bool OutHalf, bool ZeroOut, int LoadMode = 1, bool UsePDL = false>
__global__ void __launch_bounds__(NW * 32, UseH2 ? (NW >= 4 ? 6 : 12) : 6)
k_q4_moe_nvfp4_w13_m1_v3(
    const float* x,                       // [2048] (mutable!)
    const uint32_t* eid,                  // [8] (mutable!)
    const uint8_t* __restrict__ w13,      // [256, 1024, 1024]
    const uint8_t* __restrict__ w13_sc,   // [256, 1024, 128]
    const float* __restrict__ w13_outer2, // [256, 2]
    __half* __restrict__ act_h,           // [8, 512] (used if OutHalf)
    float* __restrict__ act_f,            // [8, 512] (used if !OutHalf)
    float* __restrict__ out_zero) {       // [2048]   (zeroed by CTA 0,0 if ZeroOut)
  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int slot = static_cast<int>(blockIdx.y);
  const int j0   = (static_cast<int>(blockIdx.x) * NW + warp) * PPW;

  if constexpr (ZeroOut) {
    if (blockIdx.x == 0 && blockIdx.y == 0) {
      float4* o4 = reinterpret_cast<float4*>(out_zero);
      for (int i = tid; i < 512; i += NW * 32) {
        o4[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      }
    }
  }

  const uint32_t e  = lb_ldca_u32(eid + slot);
  const float out_g = __ldg(w13_outer2 + 2 * e + 0);
  const float out_u = __ldg(w13_outer2 + 2 * e + 1);
  const float4* x4  = reinterpret_cast<const float4*>(x);

  float ag[PPW], au[PPW];
  #pragma unroll
  for (int p = 0; p < PPW; ++p) { ag[p] = 0.0f; au[p] = 0.0f; }

  const size_t base_r = static_cast<size_t>(e) * 1024 + static_cast<size_t>(2 * j0);

  // Issue Slice 0 pair 0 weight loads IMMEDIATELY on cycle ~5!
  uint4    g_cur  = ld_w_u4<LoadMode>(reinterpret_cast<const uint4*>(w13 + base_r * 1024) + lane);
  uint4    u_cur  = ld_w_u4<LoadMode>(reinterpret_cast<const uint4*>(w13 + (base_r + 1) * 1024) + lane);
  uint16_t sg_cur = __ldg(reinterpret_cast<const uint16_t*>(w13_sc + base_r * 128) + lane);
  uint16_t su_cur = __ldg(reinterpret_cast<const uint16_t*>(w13_sc + (base_r + 1) * 128) + lane);

  #pragma unroll
  for (int sl = 0; sl < 2; ++sl) {
    const int blk_off = lane + sl * 32;
    const int xb = blk_off * 8;

    // Fire early PDL launch_dependents at start of Slice 1 so Blackwell schedules W2 onto
    // SMs the instant the first W13 CTAs finish (W2 waits on griddepcontrol.wait before act_h)!
    if constexpr (UsePDL) {
      if (sl == 1) lb_pdl_trigger();
    }

    if constexpr (UseH2) {
      __half2 xh0[8], xh1[8];
      f4x4_to_h2x8(lb_ldca_f4(x4 + xb + 0), lb_ldca_f4(x4 + xb + 1), lb_ldca_f4(x4 + xb + 2), lb_ldca_f4(x4 + xb + 3), xh0);
      f4x4_to_h2x8(lb_ldca_f4(x4 + xb + 4), lb_ldca_f4(x4 + xb + 5), lb_ldca_f4(x4 + xb + 6), lb_ldca_f4(x4 + xb + 7), xh1);

      #pragma unroll
      for (int p = 0; p < PPW; ++p) {
        uint4 g_nxt, u_nxt; uint16_t sg_nxt, su_nxt;
        const bool has_next = (p + 1 < PPW) || (sl == 0);
        if (has_next) {
          const size_t rn = (p + 1 < PPW) ? (base_r + static_cast<size_t>(2 * (p + 1))) : base_r;
          const int noff  = (p + 1 < PPW) ? blk_off : (lane + 32);
          g_nxt  = ld_w_u4<LoadMode>(reinterpret_cast<const uint4*>(w13 + rn * 1024) + noff);
          u_nxt  = ld_w_u4<LoadMode>(reinterpret_cast<const uint4*>(w13 + (rn + 1) * 1024) + noff);
          sg_nxt = __ldg(reinterpret_cast<const uint16_t*>(w13_sc + rn * 128) + noff);
          su_nxt = __ldg(reinterpret_cast<const uint16_t*>(w13_sc + (rn + 1) * 128) + noff);
        }
        const float2 sg = e4m3x2_to_f32x2(sg_cur);
        const float2 su = e4m3x2_to_f32x2(su_cur);
        ag[p] = fmaf(nvfp4_dot16_h2(g_cur.x, g_cur.y, xh0[0], xh0[1], xh0[2], xh0[3], xh0[4], xh0[5], xh0[6], xh0[7]), sg.x, ag[p]);
        ag[p] = fmaf(nvfp4_dot16_h2(g_cur.z, g_cur.w, xh1[0], xh1[1], xh1[2], xh1[3], xh1[4], xh1[5], xh1[6], xh1[7]), sg.y, ag[p]);
        au[p] = fmaf(nvfp4_dot16_h2(u_cur.x, u_cur.y, xh0[0], xh0[1], xh0[2], xh0[3], xh0[4], xh0[5], xh0[6], xh0[7]), su.x, au[p]);
        au[p] = fmaf(nvfp4_dot16_h2(u_cur.z, u_cur.w, xh1[0], xh1[1], xh1[2], xh1[3], xh1[4], xh1[5], xh1[6], xh1[7]), su.y, au[p]);
        if (has_next) { g_cur = g_nxt; u_cur = u_nxt; sg_cur = sg_nxt; su_cur = su_nxt; }
      }
    } else {
      const float4 x0 = lb_ldca_f4(x4 + xb + 0), x1 = lb_ldca_f4(x4 + xb + 1), x2 = lb_ldca_f4(x4 + xb + 2), x3 = lb_ldca_f4(x4 + xb + 3);
      const float4 x4v = lb_ldca_f4(x4 + xb + 4), x5 = lb_ldca_f4(x4 + xb + 5), x6 = lb_ldca_f4(x4 + xb + 6), x7 = lb_ldca_f4(x4 + xb + 7);
      #pragma unroll
      for (int p = 0; p < PPW; ++p) {
        uint4 g_nxt, u_nxt; uint16_t sg_nxt, su_nxt;
        const bool has_next = (p + 1 < PPW) || (sl == 0);
        if (has_next) {
          const size_t rn = (p + 1 < PPW) ? (base_r + static_cast<size_t>(2 * (p + 1))) : base_r;
          const int noff  = (p + 1 < PPW) ? blk_off : (lane + 32);
          g_nxt  = ld_w_u4<LoadMode>(reinterpret_cast<const uint4*>(w13 + rn * 1024) + noff);
          u_nxt  = ld_w_u4<LoadMode>(reinterpret_cast<const uint4*>(w13 + (rn + 1) * 1024) + noff);
          sg_nxt = __ldg(reinterpret_cast<const uint16_t*>(w13_sc + rn * 128) + noff);
          su_nxt = __ldg(reinterpret_cast<const uint16_t*>(w13_sc + (rn + 1) * 128) + noff);
        }
        const float2 sg = e4m3x2_to_f32x2(sg_cur);
        const float2 su = e4m3x2_to_f32x2(su_cur);
        ag[p] = fmaf(nvfp4_dot16_f32(g_cur.x, g_cur.y, x0, x1, x2, x3), sg.x, ag[p]);
        ag[p] = fmaf(nvfp4_dot16_f32(g_cur.z, g_cur.w, x4v, x5, x6, x7), sg.y, ag[p]);
        au[p] = fmaf(nvfp4_dot16_f32(u_cur.x, u_cur.y, x0, x1, x2, x3), su.x, au[p]);
        au[p] = fmaf(nvfp4_dot16_f32(u_cur.z, u_cur.w, x4v, x5, x6, x7), su.y, au[p]);
        if (has_next) { g_cur = g_nxt; u_cur = u_nxt; sg_cur = sg_nxt; su_cur = su_nxt; }
      }
    }
  }

  #pragma unroll
  for (int p = 0; p < PPW; ++p) {
    const float gs = warp_sum(ag[p]);
    const float us = warp_sum(au[p]);
    if (lane == 0) {
      const float gv = gs * out_g;
      const float uv = us * out_u;
      const float sv = (gv / (1.0f + expf(-gv))) * uv;
      if constexpr (OutHalf) act_h[slot * 512 + j0 + p] = __float2half_rn(sv);
      else                   act_f[slot * 512 + j0 + p] = sv;
    }
  }
}

// A2-Atomic-H2: 1 expert per CTA (100% contiguous DRAM bursts!), ZERO SMEM, ZERO sync,
//   reads `act_h` directly as 4 uint4s (0 float->half conv!), streaming `ld.global.cs` weights,
//   accumulates into L2-hot `out[2048]` via atomicAdd (only 8 collisions/elem, 0 3rd kernel!).
//   - R=1, Block=128 (8 half-warps = 8 rows/CTA) -> Grid=(256, 8) = 2048 CTAs (12.05 CTAs/SM!)
//   - R=2, Block=128 (8 half-warps = 16 rows/CTA) -> Grid=(128, 8) = 1024 CTAs
template <int R>
__global__ void __launch_bounds__(128, 12)
k_q4_moe_nvfp4_w2_m1_atomic_h2(
    const __half* act_h,                // [8, 512] (mutable!)
    const uint32_t* eid,                // [8] (mutable!)
    const float* ew,                    // [8] (mutable!)
    const uint8_t* __restrict__ w2,     // [256, 2048, 256]
    const uint8_t* __restrict__ w2_sc,  // [256, 2048, 32]
    const float* __restrict__ w2_outer, // [256]
    float* __restrict__ out) {          // [2048] (pre-zeroed by W13!)
  const int tid  = threadIdx.x;
  const int hw   = tid >> 4;            // 0..7
  const int sub  = tid & 15;            // 0..15 (16 lanes * 16B = 256B = full row!)
  const int slot = static_cast<int>(blockIdx.y);
  const int n0   = (static_cast<int>(blockIdx.x) * 8 + hw) * R;

  const uint32_t e = lb_ldca_u32(eid + slot);
  const float scale_w = lb_ldca_f32(ew + slot) * __ldg(w2_outer + e);
  const size_t base_row = static_cast<size_t>(e) * 2048 + n0;

  // Issue first weight load upfront before loading act_h from L1/L2
  uint4    w_cur  = lb_ld_evict_u4(reinterpret_cast<const uint4*>(w2 + base_row * 256) + sub);
  uint16_t sc_cur = __ldg(reinterpret_cast<const uint16_t*>(w2_sc + base_row * 32) + sub);

  // Load 32 __half (= 16 __half2) in 4 uint4s with ZERO float->half conversions!
  const uint4* a4 = reinterpret_cast<const uint4*>(act_h + slot * 512 + sub * 32);
  const uint4 xa0 = lb_ldca_u4(a4 + 0), xb0 = lb_ldca_u4(a4 + 1);
  const uint4 xa1 = lb_ldca_u4(a4 + 2), xb1 = lb_ldca_u4(a4 + 3);

  #pragma unroll
  for (int r = 0; r < R; ++r) {
    uint4 w_nxt; uint16_t sc_nxt;
    if (r + 1 < R) {
      w_nxt  = lb_ld_evict_u4(reinterpret_cast<const uint4*>(w2 + (base_row + r + 1) * 256) + sub);
      sc_nxt = __ldg(reinterpret_cast<const uint16_t*>(w2_sc + (base_row + r + 1) * 32) + sub);
    }
    const float2 sc = e4m3x2_to_f32x2(sc_cur);
    float acc = nvfp4_dot16_h2_u4(w_cur.x, w_cur.y, xa0, xb0) * sc.x;
    acc = fmaf(nvfp4_dot16_h2_u4(w_cur.z, w_cur.w, xa1, xb1), sc.y, acc);
    acc = halfwarp_sum(acc) * scale_w;
    if (sub == 0) atomicAdd(out + n0 + r, acc);
    if (r + 1 < R) { w_cur = w_nxt; sc_cur = sc_nxt; }
  }
}

// A2-Fused128 v3: reads `act_h` (if UseH2) or `act_f`, L2 evict-first weights, R=2 -> 1024 CTAs
template <bool UseH2, int R>
__global__ void __launch_bounds__(128, UseH2 ? 10 : 6)
k_q4_moe_nvfp4_w2_m1_fused128_v3(
    const __half* act_h,
    const float* act_f,
    const uint32_t* eid,
    const float* ew,
    const uint8_t* __restrict__ w2,
    const uint8_t* __restrict__ w2_sc,
    const float* __restrict__ w2_outer,
    float* __restrict__ out) {
  __shared__ float s_part[R][8];
  const int tid  = threadIdx.x;
  const int slot = tid >> 4;
  const int sub  = tid & 15;
  const int n0   = static_cast<int>(blockIdx.x) * R;

  const uint32_t e = lb_ldca_u32(eid + slot);
  const float scale_w = lb_ldca_f32(ew + slot) * __ldg(w2_outer + e);
  const size_t base_row = static_cast<size_t>(e) * 2048 + n0;

  uint4    w_cur  = ldl2pf_u4(reinterpret_cast<const uint4*>(w2 + base_row * 256) + sub);
  uint16_t sc_cur = __ldg(reinterpret_cast<const uint16_t*>(w2_sc + base_row * 32) + sub);

  if constexpr (UseH2) {
    const uint4* a4 = reinterpret_cast<const uint4*>(act_h + slot * 512 + sub * 32);
    const uint4 xa0 = lb_ldca_u4(a4 + 0), xb0 = lb_ldca_u4(a4 + 1);
    const uint4 xa1 = lb_ldca_u4(a4 + 2), xb1 = lb_ldca_u4(a4 + 3);
    #pragma unroll
    for (int r = 0; r < R; ++r) {
      uint4 w_nxt; uint16_t sc_nxt;
      if (r + 1 < R) {
        w_nxt  = ldl2pf_u4(reinterpret_cast<const uint4*>(w2 + (base_row + r + 1) * 256) + sub);
        sc_nxt = __ldg(reinterpret_cast<const uint16_t*>(w2_sc + (base_row + r + 1) * 32) + sub);
      }
      const float2 sc = e4m3x2_to_f32x2(sc_cur);
      float acc = nvfp4_dot16_h2_u4(w_cur.x, w_cur.y, xa0, xb0) * sc.x;
      acc = fmaf(nvfp4_dot16_h2_u4(w_cur.z, w_cur.w, xa1, xb1), sc.y, acc);
      acc = halfwarp_sum(acc) * scale_w;
      if (sub == 0) s_part[r][slot] = acc;
      if (r + 1 < R) { w_cur = w_nxt; sc_cur = sc_nxt; }
    }
  } else {
    const float4* a4 = reinterpret_cast<const float4*>(act_f + slot * 512 + sub * 32);
    const float4 a0 = lb_ldca_f4(a4 + 0), a1 = lb_ldca_f4(a4 + 1), a2 = lb_ldca_f4(a4 + 2), a3 = lb_ldca_f4(a4 + 3);
    const float4 a4v = lb_ldca_f4(a4 + 4), a5 = lb_ldca_f4(a4 + 5), a6 = lb_ldca_f4(a4 + 6), a7 = lb_ldca_f4(a4 + 7);
    #pragma unroll
    for (int r = 0; r < R; ++r) {
      uint4 w_nxt; uint16_t sc_nxt;
      if (r + 1 < R) {
        w_nxt  = ldl2pf_u4(reinterpret_cast<const uint4*>(w2 + (base_row + r + 1) * 256) + sub);
        sc_nxt = __ldg(reinterpret_cast<const uint16_t*>(w2_sc + (base_row + r + 1) * 32) + sub);
      }
      const float2 sc = e4m3x2_to_f32x2(sc_cur);
      float acc = nvfp4_dot16_f32(w_cur.x, w_cur.y, a0, a1, a2, a3) * sc.x;
      acc = fmaf(nvfp4_dot16_f32(w_cur.z, w_cur.w, a4v, a5, a6, a7), sc.y, acc);
      acc = halfwarp_sum(acc) * scale_w;
      if (sub == 0) s_part[r][slot] = acc;
      if (r + 1 < R) { w_cur = w_nxt; sc_cur = sc_nxt; }
    }
  }
  __syncthreads();
  if (tid < R) {
    float sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) sum += s_part[tid][k];
    out[n0 + tid] = sum;
  }
}

// A2-W2-PDL: Prefetches ALL R=4 cold-DRAM weight rows (`L1::no_allocate.L2::256B`)
//   + cached `__ldg` scales BEFORE `griddepcontrol.wait` so 100% of W2 DRAM latency
//   overlaps with W13's tail wave! Zero SMEM, zero __syncthreads(), zero spills!
template <int NHW, int R, bool UsePDL, int LoadMode = 1>
__global__ void __launch_bounds__(NHW * 16, 8)
k_q4_moe_nvfp4_w2_m1_atomic_pdl(
    const __half* act_h,                // [8, 512] (mutable!)
    const uint32_t* eid,                // [8] (mutable!)
    const float* ew,                    // [8] (mutable!)
    const uint8_t* __restrict__ w2,     // [256, 2048, 256]
    const uint8_t* __restrict__ w2_sc,  // [256, 2048, 32]
    const float* __restrict__ w2_outer, // [256]
    float* __restrict__ out) {          // [2048]
  const int tid  = threadIdx.x;
  const int hw   = tid >> 4;            // 0..NHW-1
  const int sub  = tid & 15;            // 0..15
  const int slot = static_cast<int>(blockIdx.y);
  const int n0   = (static_cast<int>(blockIdx.x) * NHW + hw) * R;

  const uint32_t e = UsePDL ? lb_ldcg_u32(eid + slot) : lb_ldca_u32(eid + slot);
  const float scale_w = (UsePDL ? lb_ldcg_f32(ew + slot) : lb_ldca_f32(ew + slot)) * __ldg(w2_outer + e);
  const size_t base_row = static_cast<size_t>(e) * 2048 + n0;

  // Issue ALL R cold-DRAM weight + scale loads BEFORE griddepcontrol.wait!
  uint4    wv[R];
  uint16_t scv[R];
  #pragma unroll
  for (int r = 0; r < R; ++r) {
    wv[r]  = ld_w_u4<LoadMode>(reinterpret_cast<const uint4*>(w2 + (base_row + r) * 256) + sub);
    scv[r] = ldro_u16(reinterpret_cast<const uint16_t*>(w2_sc + (base_row + r) * 32) + sub);
  }

  if constexpr (UsePDL) lb_pdl_wait();

  const uint4* a4 = reinterpret_cast<const uint4*>(act_h + slot * 512 + sub * 32);
  const uint4 xa0 = lb_ldca_u4(a4 + 0), xb0 = lb_ldca_u4(a4 + 1);
  const uint4 xa1 = lb_ldca_u4(a4 + 2), xb1 = lb_ldca_u4(a4 + 3);

  #pragma unroll
  for (int r = 0; r < R; ++r) {
    const float2 sc = e4m3x2_to_f32x2(scv[r]);
    float acc = nvfp4_dot16_h2_u4(wv[r].x, wv[r].y, xa0, xb0) * sc.x;
    acc = fmaf(nvfp4_dot16_h2_u4(wv[r].z, wv[r].w, xa1, xb1), sc.y, acc);
    acc = halfwarp_sum(acc) * scale_w;
    if (sub == 0) atomicAdd(out + n0 + r, acc);
  }
}

// A2-Split-H2 v3 (uses act_h + q4_ld_evict_u4, writes pair_out for deterministic reduce8)
__global__ void __launch_bounds__(128, 8)
k_q4_moe_nvfp4_w2_m1_split_h2_v3(
    const __half* act_h, const uint32_t* eid, const float* ew,
    const uint8_t* __restrict__ w2, const uint8_t* __restrict__ w2_sc, const float* __restrict__ w2_outer,
    float* __restrict__ pair_out) {
  const int tid  = threadIdx.x;
  const int hw   = tid >> 4;
  const int sub  = tid & 15;
  const int slot = static_cast<int>(blockIdx.y);
  const int n0   = static_cast<int>(blockIdx.x) * 16 + hw * 2;

  const uint32_t e = lb_ldca_u32(eid + slot);
  const float scale_w = lb_ldca_f32(ew + slot) * __ldg(w2_outer + e);
  const size_t base_row = static_cast<size_t>(e) * 2048 + n0;

  uint4    w_cur  = lb_ld_evict_u4(reinterpret_cast<const uint4*>(w2 + base_row * 256) + sub);
  uint16_t sc_cur = __ldg(reinterpret_cast<const uint16_t*>(w2_sc + base_row * 32) + sub);

  const uint4* a4 = reinterpret_cast<const uint4*>(act_h + slot * 512 + sub * 32);
  const uint4 xa0 = lb_ldca_u4(a4 + 0), xb0 = lb_ldca_u4(a4 + 1);
  const uint4 xa1 = lb_ldca_u4(a4 + 2), xb1 = lb_ldca_u4(a4 + 3);
  #pragma unroll
  for (int r = 0; r < 2; ++r) {
    uint4 w_nxt; uint16_t sc_nxt;
    if (r == 0) {
      w_nxt  = lb_ld_evict_u4(reinterpret_cast<const uint4*>(w2 + (base_row + 1) * 256) + sub);
      sc_nxt = __ldg(reinterpret_cast<const uint16_t*>(w2_sc + (base_row + 1) * 32) + sub);
    }
    const float2 sc = e4m3x2_to_f32x2(sc_cur);
    float acc = nvfp4_dot16_h2_u4(w_cur.x, w_cur.y, xa0, xb0) * sc.x;
    acc = fmaf(nvfp4_dot16_h2_u4(w_cur.z, w_cur.w, xa1, xb1), sc.y, acc);
    acc = halfwarp_sum(acc) * scale_w;
    if (sub == 0) pair_out[slot * 2048 + n0 + r] = acc;
    if (r == 0) { w_cur = w_nxt; sc_cur = sc_nxt; }
  }
}

__global__ void __launch_bounds__(256)
k_q4_moe_reduce8_f4(const float* pair_out, float* __restrict__ out, int H, int K_top) {
  const int h4  = H >> 2;
  const int col = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int t   = static_cast<int>(blockIdx.y);
  if (col >= h4) return;
  const float4* p4 = reinterpret_cast<const float4*>(pair_out) + static_cast<size_t>(t) * K_top * h4 + col;
  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    const float4 v = lb_ldca_f4(p4 + static_cast<size_t>(k) * h4);
    acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
  }
  reinterpret_cast<float4*>(out)[static_cast<size_t>(t) * h4 + col] = acc;
}

// ============================================================================
// EXPERT GROUPERS + FUSED PREP (x -> x_h + zero out!)
// ============================================================================

// Fused 1-CTA grouper + x->half + zero-out for small T (T <= 8, n_pairs <= 64):
//   64-bit SMEM bitmask fast path for n_pairs <= 64 (~15 cycles vs 128-iter linear scan!) + PDL!
template <bool UsePDL = false>
__global__ void __launch_bounds__(256)
k_q4_moe_group_prep_small(
    const uint32_t* eid, int n_pairs,
    const float* x, __half* __restrict__ x_h, float* __restrict__ out, int n_elems,
    int32_t* __restrict__ gcount, int32_t* __restrict__ gexp,
    int32_t* __restrict__ goff, int32_t* __restrict__ gpairs) {
  __shared__ union {
    unsigned long long mask[256];
    uint16_t eid[512];
  } s_buf;
  __shared__ int32_t s_poff[8], s_eoff[8];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

  const bool fast64 = (n_pairs <= 64);
  int32_t cnt = 0;
  unsigned long long my_mask = 0ull;
  if (fast64) {
    s_buf.mask[tid] = 0ull;
    __syncthreads();
    if (tid < n_pairs) {
      const uint32_t e = lb_ldca_u32(eid + tid) & 255u;
      atomicOr(&s_buf.mask[e], 1ull << tid);
    }
    __syncthreads();
    my_mask = s_buf.mask[tid];
    cnt = __popcll(my_mask);
  } else {
    for (int i = tid; i < n_pairs; i += 256) s_buf.eid[i] = static_cast<uint16_t>(lb_ldca_u32(eid + i));
    __syncthreads();
    for (int i = 0; i < n_pairs; ++i) cnt += (s_buf.eid[i] == static_cast<uint16_t>(tid)) ? 1 : 0;
  }

  const int32_t act = (cnt > 0) ? 1 : 0;
  int32_t pin = cnt, ein = act;
  #pragma unroll
  for (int off = 1; off <= 16; off <<= 1) {
    const int32_t up = __shfl_up_sync(0xffffffffu, pin, off);
    const int32_t ue = __shfl_up_sync(0xffffffffu, ein, off);
    if (lane >= off) { pin += up; ein += ue; }
  }
  if (lane == 31) { s_poff[warp] = pin; s_eoff[warp] = ein; }
  __syncthreads();
  int32_t pbase = 0, ebase = 0;
  #pragma unroll
  for (int w = 0; w < 8; ++w) if (w < warp) { pbase += s_poff[w]; ebase += s_eoff[w]; }
  const int32_t p0 = pbase + (pin - cnt), e0 = ebase + (ein - act);

  // Fire PDL launch_dependents before x->x_h + zero-out + gpairs stores to hide W13 launch latency!
  if constexpr (UsePDL) lb_pdl_trigger();

  if (act) {
    gexp[e0] = tid; goff[e0] = p0;
    int32_t wp = p0;
    if (fast64) {
      unsigned long long m = my_mask;
      while (m) {
        const int bit = __ffsll(static_cast<long long>(m)) - 1;
        gpairs[wp++] = bit;
        m &= (m - 1ull);
      }
    } else {
      for (int i = 0; i < n_pairs; ++i) if (s_buf.eid[i] == static_cast<uint16_t>(tid)) gpairs[wp++] = i;
    }
  }
  if (tid == 255) { const int32_t tot_u = ebase + ein; goff[tot_u] = pbase + pin; *gcount = tot_u; }

  // Convert x -> x_h and zero out in parallel (only 16 float4/thread at T=8 -> ~0.3 us!)
  if (x_h != nullptr) {
    const float4* x4 = reinterpret_cast<const float4*>(x);
    uint2* xh2 = reinterpret_cast<uint2*>(x_h);
    float4* o4 = reinterpret_cast<float4*>(out);
    const int n4 = n_elems >> 2;
    for (int i = tid; i < n4; i += 256) {
      const float4 v = lb_ldca_f4(x4 + i);
      const __half2 h0 = __float22half2_rn(make_float2(v.x, v.y));
      const __half2 h1 = __float22half2_rn(make_float2(v.z, v.w));
      uint2 pk;
      memcpy(&pk.x, &h0, 4);
      memcpy(&pk.y, &h1, 4);
      xh2[i] = pk;
      o4[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
  }
}

__global__ void __launch_bounds__(256)
k_q4_prep_xh_and_zero(const float* x, __half* __restrict__ x_h,
                      float* __restrict__ out, int n_elems) {
  const int i = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
  const int n4 = n_elems >> 2;
  if (i >= n4) return;
  const float4 v = lb_ldca_f4(reinterpret_cast<const float4*>(x) + i);
  const __half2 h0 = __float22half2_rn(make_float2(v.x, v.y));
  const __half2 h1 = __float22half2_rn(make_float2(v.z, v.w));
  uint2 pk;
  memcpy(&pk.x, &h0, 4);
  memcpy(&pk.y, &h1, 4);
  reinterpret_cast<uint2*>(x_h)[i] = pk;
  reinterpret_cast<float4*>(out)[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
}

__global__ void __launch_bounds__(256)
k_q4_moe_group_hist(const uint32_t* __restrict__ eid, int n_pairs, int32_t* __restrict__ d_cnt) {
  __shared__ int32_t s_cnt[256];
  const int tid = threadIdx.x;
  s_cnt[tid] = 0; __syncthreads();
  const int i = static_cast<int>(blockIdx.x) * 256 + tid;
  if (i < n_pairs) atomicAdd(&s_cnt[eid[i] & 255u], 1);
  __syncthreads();
  if (s_cnt[tid] > 0) atomicAdd(&d_cnt[tid], s_cnt[tid]);
}

__global__ void __launch_bounds__(256)
k_q4_moe_group_scan(
    const int32_t* __restrict__ d_cnt, int32_t* __restrict__ gcount,
    int32_t* __restrict__ gexp, int32_t* __restrict__ goff, int32_t* __restrict__ d_wpos) {
  __shared__ int32_t s_poff[8], s_eoff[8];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int32_t cnt = d_cnt[tid], act = (cnt > 0) ? 1 : 0;
  int32_t pin = cnt, ein = act;
  #pragma unroll
  for (int off = 1; off <= 16; off <<= 1) {
    const int32_t up = __shfl_up_sync(0xffffffffu, pin, off);
    const int32_t ue = __shfl_up_sync(0xffffffffu, ein, off);
    if (lane >= off) { pin += up; ein += ue; }
  }
  if (lane == 31) { s_poff[warp] = pin; s_eoff[warp] = ein; }
  __syncthreads();
  int32_t pbase = 0, ebase = 0;
  #pragma unroll
  for (int w = 0; w < 8; ++w) if (w < warp) { pbase += s_poff[w]; ebase += s_eoff[w]; }
  const int32_t p0 = pbase + (pin - cnt), e0 = ebase + (ein - act);
  d_wpos[tid] = p0;
  if (act) { gexp[e0] = tid; goff[e0] = p0; }
  if (tid == 255) { const int32_t tot_u = ebase + ein; goff[tot_u] = pbase + pin; *gcount = tot_u; }
}

__global__ void __launch_bounds__(256)
k_q4_moe_group_scatter(const uint32_t* __restrict__ eid, int n_pairs,
                       int32_t* __restrict__ d_wpos, int32_t* __restrict__ gpairs) {
  const int i = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
  if (i < n_pairs) {
    const int pos = atomicAdd(&d_wpos[eid[i] & 255u], 1);
    gpairs[pos] = i;
  }
}

// ============================================================================
// PATH B: ZERO-SPILL Grouped Weight-Reuse for M = 2..63 (M=8 DFlash2!)
//   - B1: 256 threads = 8 warps = 8 (gate, up) pairs/CTA -> Grid = (64, max_u)
//     Reads each active expert's weights STRICTLY ONCE per 8-pair tile (so 1x total
//     for M=8!), unpacks ONE 16-weight block at a time (0 spills!), reads x_h via
//     2 uint4 loads (0 float->half conv!), writes half act_h!
//   - B2: 256 threads = 16 half-warps = 16 output rows/CTA -> Grid = (128, max_u)
//     Reads & unpacks w2 ONCE for ALL pairs assigned to expert e, reads act_h via
//     4 uint4 loads, atomicAdds into L2-hot out[T, 2048] (ZERO pair_out, ZERO reduce8!)
// ============================================================================

template <bool UsePDL = false>
__global__ void __launch_bounds__(256, 4)
k_q4_moe_nvfp4_w13_grouped_v3(
    const __half* x_h,
    const int32_t* gcount, const int32_t* gexp,
    const int32_t* goff,   const int32_t* gpairs,
    const uint8_t* __restrict__ w13, const uint8_t* __restrict__ w13_sc,
    const float* __restrict__ w13_outer2, __half* __restrict__ act_h) {
  if constexpr (UsePDL) lb_pdl_wait();
  const int ue = static_cast<int>(blockIdx.y);
  if (ue >= lb_ldca_i32(gcount)) return;

  __shared__ int32_t s_pr[4];
  __shared__ int32_t s_tok[4];

  const int tid  = threadIdx.x;
  const int warp = tid >> 5;   // 0..7 (8 pairs/CTA)
  const int lane = tid & 31;
  const int j    = static_cast<int>(blockIdx.x) * 8 + warp;

  const int e  = lb_ldca_i32(gexp + ue);
  const int pb = lb_ldca_i32(goff + ue);
  const int pe = lb_ldca_i32(goff + ue + 1);
  const float out_g = __ldg(w13_outer2 + 2 * e + 0);
  const float out_u = __ldg(w13_outer2 + 2 * e + 1);

  const size_t rg = static_cast<size_t>(e) * 1024 + static_cast<size_t>(2 * j);
  const size_t ru = rg + 1;
  const uint4* wgp = reinterpret_cast<const uint4*>(w13 + rg * 1024);
  const uint4* wup = reinterpret_cast<const uint4*>(w13 + ru * 1024);
  const uint16_t* sgp = reinterpret_cast<const uint16_t*>(w13_sc + rg * 128);
  const uint16_t* sup = reinterpret_cast<const uint16_t*>(w13_sc + ru * 128);

  // Tile G_TILE=4 pairs/expert (covers >99.99% of M=8 experts in 1 pass, saves 8 regs -> 0 spills on all archs!)
  for (int g = pb; g < pe; g += 4) {
    const int ng = min(4, pe - g);
    if (tid < 4) {
      const int pr = (tid < ng) ? lb_ldca_i32(gpairs + g + tid) : 0;
      s_pr[tid]  = pr;
      s_tok[tid] = pr >> 3;  // K_top == 8
    }
    __syncthreads();

    float ag[4], au[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) { ag[p] = 0.0f; au[p] = 0.0f; }

    // Issue slice 0 weight loads upfront (L2-retaining L2::256B for M>=2 cross-round reuse!), software-pipeline slice 1!
    uint4    gv  = lb_ldl2pf_u4(wgp + lane);
    uint4    uv  = lb_ldl2pf_u4(wup + lane);
    uint16_t sgv = __ldg(sgp + lane);
    uint16_t suv = __ldg(sup + lane);

    #pragma unroll
    for (int sl = 0; sl < 2; ++sl) {
      const int blk32 = lane + sl * 32;
      if constexpr (UsePDL) {
        if (sl == 1 && (g + 4 >= pe)) lb_pdl_trigger();
      }
      const float2 sg = e4m3x2_to_f32x2(sgv);
      const float2 su = e4m3x2_to_f32x2(suv);

      // Sub-block 0 (first 16 weights)
      {
        __half2 dg[8], du[8];
        nvfp4_unpack16_h2(gv.x, gv.y, dg);
        nvfp4_unpack16_h2(uv.x, uv.y, du);
        const int u4_off = blk32 * 4;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
          if (p >= ng) break;
          const uint4* x4 = reinterpret_cast<const uint4*>(x_h + static_cast<size_t>(s_tok[p]) * 2048) + u4_off;
          const uint4 xa = lb_ldca_u4(x4 + 0), xb = lb_ldca_u4(x4 + 1);
          ag[p] = fmaf(dot16_unpacked_u4(dg, xa, xb), sg.x, ag[p]);
          au[p] = fmaf(dot16_unpacked_u4(du, xa, xb), su.x, au[p]);
        }
      }
      // Sub-block 1 (second 16 weights, unpack frees gv/uv regs -> prefetch slice 1 with 0 extra regs!)
      {
        __half2 dg[8], du[8];
        nvfp4_unpack16_h2(gv.z, gv.w, dg);
        nvfp4_unpack16_h2(uv.z, uv.w, du);
        if (sl == 0) {
          gv  = lb_ldl2pf_u4(wgp + lane + 32);
          uv  = lb_ldl2pf_u4(wup + lane + 32);
          sgv = __ldg(sgp + lane + 32);
          suv = __ldg(sup + lane + 32);
        }
        const int u4_off = blk32 * 4 + 2;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
          if (p >= ng) break;
          const uint4* x4 = reinterpret_cast<const uint4*>(x_h + static_cast<size_t>(s_tok[p]) * 2048) + u4_off;
          const uint4 xa = lb_ldca_u4(x4 + 0), xb = lb_ldca_u4(x4 + 1);
          ag[p] = fmaf(dot16_unpacked_u4(dg, xa, xb), sg.y, ag[p]);
          au[p] = fmaf(dot16_unpacked_u4(du, xa, xb), su.y, au[p]);
        }
      }
    }

    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      if (p >= ng) break;
      const float gsum = warp_sum(ag[p]);
      const float usum = warp_sum(au[p]);
      if (lane == 0) {
        const float gv_f = gsum * out_g;
        const float uv_f = usum * out_u;
        act_h[static_cast<size_t>(s_pr[p]) * 512 + j] = __float2half_rn((gv_f / (1.0f + expf(-gv_f))) * uv_f);
      }
    }
    if (g + 4 < pe) __syncthreads();
  }
}

template <bool UsePDL = false>
__global__ void __launch_bounds__(256, 4)
k_q4_moe_nvfp4_w2_grouped_atomic_v3(
    const __half* act_h, const float* ew,
    const int32_t* gcount, const int32_t* gexp,
    const int32_t* goff,   const int32_t* gpairs,
    const uint8_t* __restrict__ w2, const uint8_t* __restrict__ w2_sc,
    const float* __restrict__ w2_outer, float* __restrict__ out) {
  const int ue = static_cast<int>(blockIdx.y);
  // gcount/gexp/goff/gpairs were written by group_prep (2 kernels ago, strictly completed before W13 passed wait)!
  // Prefetch 100% of cold-DRAM w2 weights & unpack BEFORE q4_pdl_wait() to overlap W2 DRAM with W13 tail!
  const int gc = UsePDL ? lb_ldcg_i32(gcount) : lb_ldca_i32(gcount);
  if (ue >= gc) return;

  const int tid = threadIdx.x;
  const int hw  = tid >> 4;    // 0..15 (16 output rows/CTA)
  const int sub = tid & 15;    // 0..15 (16 lanes = full 256B row!)
  const int n   = static_cast<int>(blockIdx.x) * 16 + hw;

  const int e   = UsePDL ? lb_ldcg_i32(gexp + ue)     : lb_ldca_i32(gexp + ue);
  const int pb  = UsePDL ? lb_ldcg_i32(goff + ue)     : lb_ldca_i32(goff + ue);
  const int pe  = UsePDL ? lb_ldcg_i32(goff + ue + 1) : lb_ldca_i32(goff + ue + 1);
  const float w2o = __ldg(w2_outer + e);

  // Load & unpack this row's weights STRICTLY ONCE (L2::256B retaining!) BEFORE lb_pdl_wait()!
  const size_t wrow = static_cast<size_t>(e) * 2048 + n;
  const uint4 wv  = lb_ldl2pf_u4(reinterpret_cast<const uint4*>(w2 + wrow * 256) + sub);
  const float2 sc = e4m3x2_to_f32x2(ldro_u16(reinterpret_cast<const uint16_t*>(w2_sc + wrow * 32) + sub));
  __half2 d0[8], d1[8];
  nvfp4_unpack16_h2(wv.x, wv.y, d0);
  nvfp4_unpack16_h2(wv.z, wv.w, d1);

  if constexpr (UsePDL) {
    lb_pdl_wait();
    lb_pdl_trigger();
  }

  for (int i = pb; i < pe; ++i) {
    const int pr  = lb_ldca_i32(gpairs + i);
    const int tok = pr >> 3;  // K_top == 8
    const uint4* a4 = reinterpret_cast<const uint4*>(act_h + static_cast<size_t>(pr) * 512 + sub * 32);
    float acc = dot16_unpacked_u4(d0, lb_ldca_u4(a4 + 0), lb_ldca_u4(a4 + 1)) * sc.x;
    acc = fmaf(dot16_unpacked_u4(d1, lb_ldca_u4(a4 + 2), lb_ldca_u4(a4 + 3)), sc.y, acc);
    acc = halfwarp_sum(acc);
    if (sub == 0) {
      atomicAdd(out + static_cast<size_t>(tok) * 2048 + n, acc * (lb_ldca_f32(ew + pr) * w2o));
    }
  }
}

// ============================================================================
// PATH C: Blackwell sm_120a Native NVFP4 Tensor Core Grouped GEMM (M >= 64)
// ============================================================================

constexpr int TC_THREADS   = 256;
constexpr int TC_WARP_ROWS = 8;
constexpr int TC_BLK_ROWS  = (TC_THREADS / 32) * TC_WARP_ROWS;  // 64
constexpr int TC_BM_PAIRS  = 64;
constexpr int TC_BM_TILES  = TC_BM_PAIRS / 16;                  // 4
constexpr int TC_SX_STRIDE = 12;

#if !Q4_HAS_SM120
__device__ __forceinline__ uint8_t lb_f32_to_e4m3_pos_sat(float x) {
  if (!(x > 0.0f)) return 1u;
  if (x >= 448.0f) return 0x7Eu;
  const uint32_t u = __float_as_uint(x);
  const int exp = static_cast<int>((u >> 23) & 0xFFu) - 127;
  const uint32_t mant = u & 0x7FFFFFu;
  if (exp < -6) {
    const int q = __float2int_rn(x * 512.0f);
    return static_cast<uint8_t>(max(1, min(7, q)));
  }
  const int e4 = exp + 7;
  const uint32_t round_add = 0x0007FFFFu + ((mant >> 20) & 1u);
  const uint32_t rounded = (static_cast<uint32_t>(e4) << 23) + mant + round_add;
  const uint32_t out = rounded >> 20;
  return static_cast<uint8_t>(out >= 0x7Fu ? 0x7Eu : (out == 0u ? 1u : out));
}

__device__ __forceinline__ uint32_t lb_f32_to_e2m1_nib(float x) {
  const uint32_t sign = (x < 0.0f) ? 8u : 0u;
  const float a = fabsf(x);
  uint32_t m;
  if (a < 0.25f) m = 0u;
  else if (a <= 0.75f) m = 1u;
  else if (a < 1.25f) m = 2u;
  else if (a <= 1.75f) m = 3u;
  else if (a < 2.5f) m = 4u;
  else if (a <= 3.5f) m = 5u;
  else if (a < 5.0f) m = 6u;
  else m = 7u;
  return sign | m;
}
#endif

template <int Planes>
__global__ void __launch_bounds__(256)
k_q4_nvfp4_pack_input(const float* __restrict__ x, uint8_t* __restrict__ scratch, int elements) {
  const int pair = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (pair >= elements / 2) return;
  float2 v = reinterpret_cast<const float2*>(x)[pair];
  const size_t packed_bytes = static_cast<size_t>(elements / 2);
  const size_t plane_bytes  = packed_bytes + static_cast<size_t>(elements / 16);
  #pragma unroll
  for (int p = 0; p < Planes; ++p) {
    float m = fmaxf(fabsf(v.x), fabsf(v.y));
    #pragma unroll
    for (int offset = 4; offset; offset >>= 1) {
      m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, offset, 8));
    }
#if Q4_HAS_SM120
    uint8_t sc = __nv_cvt_float_to_fp8(m / 6.0f, __NV_SATFINITE, __NV_E4M3);
    if (!sc) sc = 1;
    const float scale = __half2float(__half(__nv_cvt_fp8_to_halfraw(sc, __NV_E4M3)));
    const float inv   = 1.0f / scale;
    const uint8_t byte = __nv_cvt_float2_to_fp4x2(make_float2(v.x * inv, v.y * inv),
                                                  __NV_E2M1, cudaRoundNearest);
#else
    const uint8_t sc  = lb_f32_to_e4m3_pos_sat(m * (1.0f / 6.0f));
    const float scale = lb_e4m3_to_f32(sc);
    const float inv   = 1.0f / scale;
    const uint8_t byte = static_cast<uint8_t>(lb_f32_to_e2m1_nib(v.x * inv) |
                                              (lb_f32_to_e2m1_nib(v.y * inv) << 4));
#endif
    uint8_t* plane = scratch + static_cast<size_t>(p) * plane_bytes;
    plane[pair] = byte;
    if (!(pair & 7)) plane[packed_bytes + (pair >> 3)] = sc;
    if (p + 1 < Planes) {
      const float2 q = __half22float2(e2m1x2_to_h2(byte));
      v.x = (v.x - q.x * scale) * 8.0f;
      v.y = (v.y - q.y * scale) * 8.0f;
    }
  }
}

__device__ __forceinline__ unsigned tc_word(const uint8_t* base, int index) {
  return reinterpret_cast<const unsigned*>(base)[index];
}

__device__ __forceinline__ void tc_mma_nvfp4(
    float (&sum)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1, unsigned sa, unsigned sb) {
#if Q4_HAS_SM120
  asm volatile(
      "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {0,0}, {%11}, {0,0};"
      : "+f"(sum[0]), "+f"(sum[1]), "+f"(sum[2]), "+f"(sum[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sa), "r"(sb));
#else
  (void)sum; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1; (void)sa; (void)sb;
#endif
}

template <int Planes, bool GateUp>
__global__ void __launch_bounds__(256, 2)
k_q4_moe_nvfp4_tc(
    const uint8_t* __restrict__ nvfp4_scratch,
    const uint8_t* __restrict__ w_all, const uint8_t* __restrict__ sc_all,
    const float* __restrict__ outer,   const float* __restrict__ ew,
    const int32_t* __restrict__ gcount, const int32_t* __restrict__ gexp,
    const int32_t* __restrict__ goff,   const int32_t* __restrict__ gpairs,
    float* __restrict__ y_out, int input_rows, int rows, int cols, int K_top) {
  const int expert_index = static_cast<int>(blockIdx.y);
  if (expert_index >= *gcount) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31, warp = tid >> 5, group = lane >> 2, sub = lane & 3;
  const int channel = static_cast<int>(blockIdx.x) * TC_BLK_ROWS + warp * TC_WARP_ROWS;
  const bool warp_active = channel < rows;
  const int expert = gexp[expert_index];
  const int end    = goff[expert_index + 1];

  const size_t weight_row = static_cast<size_t>(expert) * rows +
                            static_cast<size_t>(warp_active ? (channel + group) : 0);
  const uint8_t* w      = w_all  + weight_row * static_cast<size_t>(cols / 2);
  const uint8_t* scales = sc_all + weight_row * static_cast<size_t>(cols / 16);
  const size_t packed_bytes = static_cast<size_t>(input_rows) * static_cast<size_t>(cols / 2);
  const size_t plane_bytes  = packed_bytes + static_cast<size_t>(input_rows) * static_cast<size_t>(cols / 16);

  const float fac0 = GateUp ? __ldg(outer + 2 * expert + 0) : __ldg(outer + expert);
  const float fac1 = GateUp ? __ldg(outer + 2 * expert + 1) : fac0;

  __shared__ int32_t s_pair[TC_BM_PAIRS];
  __shared__ int32_t s_row[TC_BM_PAIRS];
  __shared__ __align__(8) unsigned sX[Planes][TC_BM_PAIRS][TC_SX_STRIDE];
  __shared__ unsigned sS[Planes][TC_BM_PAIRS];

  const int p_load = tid >> 2, u2_load = tid & 3;

  for (int g = goff[expert_index]; g < end; g += TC_BM_PAIRS) {
    const int np = min(TC_BM_PAIRS, end - g);
    const int nt = (np + 15) >> 4;
    if (tid < TC_BM_PAIRS) {
      const int i  = g + tid;
      const int pr = (i < end) ? gpairs[i] : 0;
      s_pair[tid] = pr;
      s_row[tid]  = GateUp ? (pr / K_top) : pr;
    }
    __syncthreads();

    const int my_row = s_row[p_load];
    const bool my_valid = p_load < np;

    float sums[TC_BM_TILES][Planes][4];
    #pragma unroll
    for (int t = 0; t < TC_BM_TILES; ++t)
      #pragma unroll
      for (int p = 0; p < Planes; ++p)
        sums[t][p][0] = sums[t][p][1] = sums[t][p][2] = sums[t][p][3] = 0.0f;

    for (int k = 0; k < cols; k += 64) {
      #pragma unroll
      for (int p = 0; p < Planes; ++p) {
        const uint8_t* plane = nvfp4_scratch + static_cast<size_t>(p) * plane_bytes;
        uint2 xv = make_uint2(0u, 0u);
        if (my_valid) {
          const uint8_t* xp = plane + static_cast<size_t>(my_row) * static_cast<size_t>(cols / 2) +
                              (k / 2) + u2_load * 8;
          xv = *reinterpret_cast<const uint2*>(xp);
        }
        *reinterpret_cast<uint2*>(&sX[p][p_load][u2_load * 2]) = xv;
        if (u2_load == 0) {
          sS[p][p_load] = my_valid
              ? tc_word(plane + packed_bytes + static_cast<size_t>(my_row) * static_cast<size_t>(cols / 16), k / 64)
              : 0u;
        }
      }
      __syncthreads();

      if (warp_active) {
        const unsigned b0 = lb_ldl2pf_u32(reinterpret_cast<const uint32_t*>(w) + (k / 8 + sub));
        const unsigned b1 = lb_ldl2pf_u32(reinterpret_cast<const uint32_t*>(w) + (k / 8 + 4 + sub));
        const unsigned sb = __ldg(reinterpret_cast<const unsigned*>(scales) + (k / 64));
        #pragma unroll
        for (int t = 0; t < TC_BM_TILES; ++t) {
          if (t >= nt) break;
          const int r0 = t * 16 + group, r1 = r0 + 8, rs = r0 + 8 * (lane & 1);
          #pragma unroll
          for (int p = 0; p < Planes; ++p) {
            tc_mma_nvfp4(sums[t][p],
                         sX[p][r0][sub], sX[p][r1][sub], sX[p][r0][4 + sub], sX[p][r1][4 + sub],
                         b0, b1, sS[p][rs], sb);
          }
        }
      }
      __syncthreads();
    }

    if (warp_active) {
      #pragma unroll
      for (int t = 0; t < TC_BM_TILES; ++t) {
        if (t >= nt) break;
        float vals[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
          float v = sums[t][Planes - 1][i];
          #pragma unroll
          for (int p = Planes - 2; p >= 0; --p) v = sums[t][p][i] + v * 0.125f;
          vals[i] = v;
        }
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
          const int idx = t * 16 + group + 8 * half;
          if (idx >= np) continue;
          const int col = channel + 2 * sub;
          if constexpr (GateUp) {
            const float gv = vals[2 * half + 0] * fac0;
            const float uv = vals[2 * half + 1] * fac1;
            y_out[static_cast<size_t>(s_pair[idx]) * (rows / 2) + (col >> 1)] =
                (gv / (1.0f + expf(-gv))) * uv;
          } else {
            const int pr = s_pair[idx];
            const float sc_out = lb_ldca_f32(ew + pr) * fac0;
            float* dst = y_out + static_cast<size_t>(pr) * rows + col;
            dst[0] = vals[2 * half + 0] * sc_out;
            dst[1] = vals[2 * half + 1] * sc_out;
          }
        }
      }
    }
    __syncthreads();
  }
}

template <int Planes>
void launch_tc_nvfp4_pair(
    const float* x, const float* d_ew,
    const uint8_t* w13, const uint8_t* w13_sc, const float* w13_outer2,
    const uint8_t* w2, const uint8_t* w2_sc, const float* w2_outer,
    float* out, int T, int H, int I, int K_top, int max_u,
    Q4MoeTurboWorkspace& ws, cudaStream_t s) {
  const int n_pairs = T * K_top;
  {
    const int elems = T * H;
    k_q4_nvfp4_pack_input<Planes><<<(elems / 2 + 255) / 256, 256, 0, s>>>(
        x, ws.d_nvfp4_scratch, elems);
    dim3 grid((2 * I + TC_BLK_ROWS - 1) / TC_BLK_ROWS, max_u);
    k_q4_moe_nvfp4_tc<Planes, true><<<grid, TC_THREADS, 0, s>>>(
        ws.d_nvfp4_scratch, w13, w13_sc, w13_outer2, nullptr,
        ws.d_gcount, ws.d_gexp, ws.d_goff, ws.d_gpairs,
        ws.d_act, T, 2 * I, H, K_top);
  }
  {
    const int elems = n_pairs * I;
    k_q4_nvfp4_pack_input<Planes><<<(elems / 2 + 255) / 256, 256, 0, s>>>(
        ws.d_act, ws.d_nvfp4_scratch, elems);
    dim3 grid((H + TC_BLK_ROWS - 1) / TC_BLK_ROWS, max_u);
    k_q4_moe_nvfp4_tc<Planes, false><<<grid, TC_THREADS, 0, s>>>(
        ws.d_nvfp4_scratch, w2, w2_sc, w2_outer, d_ew,
        ws.d_gcount, ws.d_gexp, ws.d_goff, ws.d_gpairs,
        ws.d_pair_out, n_pairs, H, I, K_top);
  }
  k_q4_moe_reduce8_f4<<<dim3((H / 4 + 255) / 256, T), 256, 0, s>>>(ws.d_pair_out, out, H, K_top);
}

void run_grouper(const uint32_t* d_eid, int n_pairs,
                 const float* x_opt, __half* x_h_opt, float* out_opt, int n_elems,
                 Q4MoeTurboWorkspace& ws, cudaStream_t s, bool use_pdl = false) {
  if (n_pairs <= 64 && x_h_opt != nullptr) {
    // 1-CTA fused grouper + x->half + zero-out!
    if (use_pdl) {
      k_q4_moe_group_prep_small<true><<<1, 256, 0, s>>>(
          d_eid, n_pairs, x_opt, x_h_opt, out_opt, n_elems,
          ws.d_gcount, ws.d_gexp, ws.d_goff, ws.d_gpairs);
    } else {
      k_q4_moe_group_prep_small<false><<<1, 256, 0, s>>>(
          d_eid, n_pairs, x_opt, x_h_opt, out_opt, n_elems,
          ws.d_gcount, ws.d_gexp, ws.d_goff, ws.d_gpairs);
    }
    return;
  }
  if (n_pairs <= 512) {
    k_q4_moe_group_prep_small<false><<<1, 256, 0, s>>>(
        d_eid, n_pairs, nullptr, nullptr, nullptr, 0,
        ws.d_gcount, ws.d_gexp, ws.d_goff, ws.d_gpairs);
  } else {
    cudaMemsetAsync(ws.d_cnt, 0, 256 * sizeof(int32_t), s);
    k_q4_moe_group_hist<<<(n_pairs + 255) / 256, 256, 0, s>>>(d_eid, n_pairs, ws.d_cnt);
    k_q4_moe_group_scan<<<1, 256, 0, s>>>(ws.d_cnt, ws.d_gcount, ws.d_gexp, ws.d_goff, ws.d_wpos);
    k_q4_moe_group_scatter<<<(n_pairs + 255) / 256, 256, 0, s>>>(d_eid, n_pairs, ws.d_wpos, ws.d_gpairs);
  }
  if (x_h_opt != nullptr) {
    const int n4 = n_elems >> 2;
    k_q4_prep_xh_and_zero<<<(n4 + 255) / 256, 256, 0, s>>>(x_opt, x_h_opt, out_opt, n_elems);
  }
}

}  // namespace

void launch_q4_moe_nvfp4_turbo(
    const float* x, const uint32_t* d_eid, const float* d_ew,
    const uint8_t* w13, const uint8_t* w13_sc, const float* w13_outer2,
    const uint8_t* w2, const uint8_t* w2_sc, const float* w2_outer,
    float* out, int T, int H, int I, int K_top,
    Q4MoeTurboWorkspace& ws, cudaStream_t s, int tc_planes, Q4MoeForcePath force_path) {
  if (H != 2048 || I != 512 || K_top != 8) {
    throw std::runtime_error("q4_moe_turbo requires Qwen4-35B-A3B shape H=2048, I=512, K_top=8");
  }
  if (T <= 0) return;

  auto has_sm120_tc = []() -> bool {
#if Q4_NO_PTX || Q4_FORCE_SM70
    return false;
#else
    int dev = 0, cc_major = 0;
    if (cudaGetDevice(&dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) {
      return cc_major >= 12;
    }
    return false;
#endif
  };

  Q4MoeForcePath path = force_path;
  if (path == Q4MoeForcePath::AUTO) {
    if (T == 1) {
      path = Q4MoeForcePath::M1_TURBO_P2_PDL;
    } else if (T < 256 || !has_sm120_tc()) {
      path = Q4MoeForcePath::GROUPED_REUSE;
    } else {
      path = (tc_planes == 1) ? Q4MoeForcePath::TC_NVFP4_1P
           : (tc_planes == 3) ? Q4MoeForcePath::TC_NVFP4_3P
                              : Q4MoeForcePath::TC_NVFP4_2P;
    }
  } else if ((path == Q4MoeForcePath::TC_NVFP4_1P ||
              path == Q4MoeForcePath::TC_NVFP4_2P ||
              path == Q4MoeForcePath::TC_NVFP4_3P) && !has_sm120_tc()) {
    path = Q4MoeForcePath::GROUPED_REUSE;
  }

  if (path == Q4MoeForcePath::M1_FUSED_FP32) {
    k_q4_moe_nvfp4_w13_m1_v3<false, 2, 2, false, false, 1, false><<<dim3(I / 4, 8), 64, 0, s>>>(
        x, d_eid, w13, w13_sc, w13_outer2, nullptr, ws.d_act, nullptr);
    k_q4_moe_nvfp4_w2_m1_fused128_v3<false, 2><<<dim3(H / 2), 128, 0, s>>>(
        nullptr, ws.d_act, d_eid, d_ew, w2, w2_sc, w2_outer, out);
    return;
  }

  if (path == Q4MoeForcePath::M1_FUSED_H2) {
    k_q4_moe_nvfp4_w13_m1_v3<true, 2, 2, true, false, 1, false><<<dim3(I / 4, 8), 64, 0, s>>>(
        x, d_eid, w13, w13_sc, w13_outer2, ws.d_act_h, nullptr, nullptr);
    k_q4_moe_nvfp4_w2_m1_fused128_v3<true, 2><<<dim3(H / 2), 128, 0, s>>>(
        ws.d_act_h, nullptr, d_eid, d_ew, w2, w2_sc, w2_outer, out);
    return;
  }

  auto launch_w2_pdl = [&](dim3 grid, int block, auto kernel_fn) {
    if (!lb_pdl_enabled(16)) {
      kernel_fn<<<grid, block, 0, s>>>(ws.d_act_h, d_eid, d_ew, w2, w2_sc, w2_outer, out);
      return;
    }
    lb_launch_pdl<16>(grid, dim3(block), 0, s, kernel_fn, ws.d_act_h, d_eid, d_ew, w2, w2_sc, w2_outer, out);
  };

  if (path == Q4MoeForcePath::M1_TURBO_P2_PDL) {
    // 1024-CTA cross-slice W13 (NW=2, PPW=2) + 512-CTA 4-row-prefetch W2 (NHW=8, R=4) + early PDL
    k_q4_moe_nvfp4_w13_m1_v3<true, 2, 2, true, true, 1, true><<<dim3(I / 4, 8), 64, 0, s>>>(
        x, d_eid, w13, w13_sc, w13_outer2, ws.d_act_h, nullptr, out);
    launch_w2_pdl(dim3(H / 32, 8), 128, k_q4_moe_nvfp4_w2_m1_atomic_pdl<8, 4, true, 1>);
    return;
  }

  if (path == Q4MoeForcePath::M1_TURBO_P4_PDL) {
    // 512-CTA cross-slice W13 (NW=2, PPW=4) + 512-CTA 4-row-prefetch W2 (NHW=8, R=4) + early PDL
    k_q4_moe_nvfp4_w13_m1_v3<true, 2, 4, true, true, 1, true><<<dim3(I / 8, 8), 64, 0, s>>>(
        x, d_eid, w13, w13_sc, w13_outer2, ws.d_act_h, nullptr, out);
    launch_w2_pdl(dim3(H / 32, 8), 128, k_q4_moe_nvfp4_w2_m1_atomic_pdl<8, 4, true, 1>);
    return;
  }

  if (path == Q4MoeForcePath::M1_TURBO_128_PDL) {
    // 512-CTA cross-slice W13 (NW=4, PPW=2, 128 thr) + 512-CTA 4-row-prefetch W2 (NHW=8, R=4) + early PDL
    k_q4_moe_nvfp4_w13_m1_v3<true, 4, 2, true, true, 1, true><<<dim3(I / 8, 8), 128, 0, s>>>(
        x, d_eid, w13, w13_sc, w13_outer2, ws.d_act_h, nullptr, out);
    launch_w2_pdl(dim3(H / 32, 8), 128, k_q4_moe_nvfp4_w2_m1_atomic_pdl<8, 4, true, 1>);
    return;
  }

  if (path == Q4MoeForcePath::M1_TURBO_P4_1K) {
    // 512-CTA W13 (PPW=4) + 1024-CTA 4-row-prefetch W2 (NHW=4, R=4, 64 thr) + early PDL
    k_q4_moe_nvfp4_w13_m1_v3<true, 2, 4, true, true, 1, true><<<dim3(I / 8, 8), 64, 0, s>>>(
        x, d_eid, w13, w13_sc, w13_outer2, ws.d_act_h, nullptr, out);
    launch_w2_pdl(dim3(H / 16, 8), 64, k_q4_moe_nvfp4_w2_m1_atomic_pdl<4, 4, true, 1>);
    return;
  }

  if (path == Q4MoeForcePath::M1_SPLIT_H2) {
    k_q4_moe_nvfp4_w13_m1_v3<true, 2, 2, true, false, 1, false><<<dim3(I / 4, 8), 64, 0, s>>>(
        x, d_eid, w13, w13_sc, w13_outer2, ws.d_act_h, nullptr, nullptr);
    k_q4_moe_nvfp4_w2_m1_split_h2_v3<<<dim3(H / 16, 8), 128, 0, s>>>(
        ws.d_act_h, d_eid, d_ew, w2, w2_sc, w2_outer, ws.d_pair_out);
    k_q4_moe_reduce8_f4<<<dim3((H / 4 + 255) / 256, 1), 256, 0, s>>>(ws.d_pair_out, out, H, K_top);
    return;
  }

  const int n_pairs = T * K_top;
  const int max_u   = std::min(Q4MoeTurboWorkspace::kE, n_pairs);

  if (path == Q4MoeForcePath::GROUPED_REUSE) {
    const bool use_pdl = lb_pdl_enabled(16);
    run_grouper(d_eid, n_pairs, x, ws.d_x_h, out, T * H, ws, s, use_pdl);
    if (use_pdl) {
      lb_launch_pdl<16>(dim3(I / 8, max_u), dim3(256), 0, s, k_q4_moe_nvfp4_w13_grouped_v3<true>,
          ws.d_x_h, ws.d_gcount, ws.d_gexp, ws.d_goff, ws.d_gpairs,
          w13, w13_sc, w13_outer2, ws.d_act_h);
      lb_launch_pdl<16>(dim3(H / 16, max_u), dim3(256), 0, s, k_q4_moe_nvfp4_w2_grouped_atomic_v3<true>,
          ws.d_act_h, d_ew, ws.d_gcount, ws.d_gexp, ws.d_goff, ws.d_gpairs,
          w2, w2_sc, w2_outer, out);
    } else {
      k_q4_moe_nvfp4_w13_grouped_v3<false><<<dim3(I / 8, max_u), 256, 0, s>>>(
          ws.d_x_h, ws.d_gcount, ws.d_gexp, ws.d_goff, ws.d_gpairs,
          w13, w13_sc, w13_outer2, ws.d_act_h);
      k_q4_moe_nvfp4_w2_grouped_atomic_v3<false><<<dim3(H / 16, max_u), 256, 0, s>>>(
          ws.d_act_h, d_ew, ws.d_gcount, ws.d_gexp, ws.d_goff, ws.d_gpairs,
          w2, w2_sc, w2_outer, out);
    }
    return;
  }

  run_grouper(d_eid, n_pairs, nullptr, nullptr, nullptr, 0, ws, s);
  if (path == Q4MoeForcePath::TC_NVFP4_1P) {
    launch_tc_nvfp4_pair<1>(x, d_ew, w13, w13_sc, w13_outer2, w2, w2_sc, w2_outer,
                            out, T, H, I, K_top, max_u, ws, s);
  } else if (path == Q4MoeForcePath::TC_NVFP4_3P) {
    launch_tc_nvfp4_pair<3>(x, d_ew, w13, w13_sc, w13_outer2, w2, w2_sc, w2_outer,
                            out, T, H, I, K_top, max_u, ws, s);
  } else {
    launch_tc_nvfp4_pair<2>(x, d_ew, w13, w13_sc, w13_outer2, w2, w2_sc, w2_outer,
                            out, T, H, I, K_top, max_u, ws, s);
  }
}

void launch_q4_moe_m1_stage_bench(
    int stage, Q4MoeForcePath path,
    const float* x, const uint32_t* d_eid, const float* d_ew,
    const uint8_t* w13, const uint8_t* w13_sc, const float* w13_outer2,
    const uint8_t* w2, const uint8_t* w2_sc, const float* w2_outer,
    float* out, Q4MoeTurboWorkspace& ws, cudaStream_t s) {
  constexpr int H = 2048, I = 512;
  if (stage == 0) {
    if (path == Q4MoeForcePath::M1_TURBO_P2_PDL)
      k_q4_moe_nvfp4_w13_m1_v3<true, 2, 2, true, true, 1, false><<<dim3(I / 4, 8), 64, 0, s>>>(
          x, d_eid, w13, w13_sc, w13_outer2, ws.d_act_h, nullptr, out);
    else if (path == Q4MoeForcePath::M1_TURBO_128_PDL)
      k_q4_moe_nvfp4_w13_m1_v3<true, 4, 2, true, true, 1, false><<<dim3(I / 8, 8), 128, 0, s>>>(
          x, d_eid, w13, w13_sc, w13_outer2, ws.d_act_h, nullptr, out);
    else
      k_q4_moe_nvfp4_w13_m1_v3<true, 2, 4, true, true, 1, false><<<dim3(I / 8, 8), 64, 0, s>>>(
          x, d_eid, w13, w13_sc, w13_outer2, ws.d_act_h, nullptr, out);
  } else {
    if (path == Q4MoeForcePath::M1_TURBO_P4_1K)
      k_q4_moe_nvfp4_w2_m1_atomic_pdl<4, 4, false, 1><<<dim3(H / 16, 8), 64, 0, s>>>(
          ws.d_act_h, d_eid, d_ew, w2, w2_sc, w2_outer, out);
    else
      k_q4_moe_nvfp4_w2_m1_atomic_pdl<8, 4, false, 1><<<dim3(H / 32, 8), 128, 0, s>>>(
          ws.d_act_h, d_eid, d_ew, w2, w2_sc, w2_outer, out);
  }
}

}  // namespace yskn_q4
