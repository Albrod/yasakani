// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
// ============================================================================
// q4_gdn_chunk64.cuh — Qwen4-35B-A3B Chunkwise-64 WY TF32 Tensor Core GDN Prefill
//
// Parameterized directly from YASAKANI `q35_gdn_chunk.cuh` for Qwen4-35B-A3B:
//   - H = 2048, GK = 16 (Q/K heads), GV = 32 (V/Z/beta/g heads, 2:1 repeat)
//   - GD = 128 (head_dim), CONV = 8192 (Q=2048 | K=2048 | V=4096), Z = 4096
//   - Output gate: Qwen4MoeTextRMSNormGated(128, eps=1e-6, act="sigmoid", RAW w)
//   - Exact FP32 state S[32, 128, 128] matching work/engine/q4_gdn.cu!
//
// Architecture on RTX 5090 (sm_120, 170 SMs):
//   - Stage 1 (`k_q4_gdn_wy_stage1`):
//       Grid = (32 heads, n_chunks), Block = 256 thr, 85 KB SMEM.
//       At M=2048 (32 chunks): 1,024 CTAs saturate all 170 SMs!
//       Computes M = tril_strict(beta_i * exp(gam_i - gam_j) * K K^T),
//       exact FP32 T = (I + M)^{-1} via convergent 4-thr/col forward substitution,
//       A = tril_incl(exp(gam_i - gam_j) * Q K^T),
//       W = T @ (beta * exp(gam) * K), U = T @ (beta * V).
//   - Stage 2 (`k_q4_gdn_wy_stage2`):
//       Grid = (32 heads, 4 V-splits of 32) = 128 CTAs, Block = 128 thr, 47.25 KB SMEM.
//       2 CTAs/SM -> ALL 128 CTAs execute concurrently in 1 SINGLE WAVE on RTX 5090!
//       64x fewer sequential steps, FP32 S kept in 32 regs/thr, TF32 MMA m16n8k8.
//   - Tail / Decode (`T < 64` or `T % 64 != 0`):
//       Exact register-resident FP32 scalar recurrence (`k_q4_gdn_state_reg_tail`).
//   - Also includes:
//       - `launch_q4_gdn_conv_prep_fast`: parallelized Prefill Conv1d + warp-L2 + ab
//       - `launch_q4_gdn_norm_sigmoid_gate_fast`: 0-sync 1-warp/head float4 sigmoid gate
// ============================================================================
#pragma once

#include "q4_quant_dev.cuh"
#include <cuda_runtime.h>
#include <mma.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <algorithm>

namespace yskn_q4 {

constexpr int Q4_GDN_H    = 2048;
constexpr int Q4_GDN_GK   = 16;
constexpr int Q4_GDN_GV   = 32;
constexpr int Q4_GDN_GD   = 128;
constexpr int Q4_GDN_CONV = 8192;
constexpr int Q4_GDN_Z    = 4096;
constexpr int Q4_GDN_C    = 64;

// Workspace for Chunkwise-64 WY intermediates (shared across all 30 GDN layers!).
// Default max_chunks=16 (1024 tokens per pass -> 40 MiB total); larger T automatically
// loops in super-chunks of `max_chunks * 64` tokens with zero extra VRAM!
struct Q4GdnChunkWorkspace {
  float* wy_w = nullptr;   // [max_chunks, 32, 64, 128]
  float* wy_u = nullptr;   // [max_chunks, 32, 64, 128]
  float* wy_a = nullptr;   // [max_chunks, 32, 64,  64]
  int max_chunks = 0;

  static size_t bytes_needed(int chunks) {
    const size_t c = static_cast<size_t>(chunks) * Q4_GDN_GV;
    return sizeof(float) * (c * Q4_GDN_C * Q4_GDN_GD * 2 + c * Q4_GDN_C * Q4_GDN_C);
  }

  cudaError_t allocate(int chunks) {
    free_all();
    max_chunks = chunks;
    const size_t c = static_cast<size_t>(chunks) * Q4_GDN_GV;
    const size_t n_wu = c * Q4_GDN_C * Q4_GDN_GD;
    const size_t n_a  = c * Q4_GDN_C * Q4_GDN_C;
#if defined(YSKN_HIP_RDNA4)
    // T>=512 uses FP16 wy_w/wy_a (half bytes -> fits 16 chunks in 8+4 MiB), while T<512 uses <=8 FP32 chunks (8+4 MiB).
    const size_t c_wa = static_cast<size_t>(std::max(chunks, std::min(chunks, 8) * 2)) * Q4_GDN_GV;
    const size_t n_w_bytes = c_wa * Q4_GDN_C * Q4_GDN_GD * sizeof(uint16_t);
    const size_t n_a_bytes = c_wa * Q4_GDN_C * Q4_GDN_C  * sizeof(uint16_t);
    cudaError_t e = cudaMalloc(&wy_w, n_w_bytes);
    if (e != cudaSuccess) return e;
    e = cudaMalloc(&wy_u, n_wu * sizeof(float));
    if (e != cudaSuccess) { free_all(); return e; }
    e = cudaMalloc(&wy_a, n_a_bytes);
    if (e != cudaSuccess) { free_all(); return e; }
    return cudaSuccess;
#else
    cudaError_t e = cudaMalloc(&wy_w, n_wu * sizeof(float));
    if (e != cudaSuccess) return e;
    e = cudaMalloc(&wy_u, n_wu * sizeof(float));
    if (e != cudaSuccess) { free_all(); return e; }
    e = cudaMalloc(&wy_a, n_a * sizeof(float));
    if (e != cudaSuccess) { free_all(); return e; }
    return cudaSuccess;
#endif
  }

  void free_all() {
    if (wy_w) { (void)cudaFree(wy_w); wy_w = nullptr; }
    if (wy_u) { (void)cudaFree(wy_u); wy_u = nullptr; }
    if (wy_a) { (void)cudaFree(wy_a); wy_a = nullptr; }
    max_chunks = 0;
  }
};

namespace q4_gdn_detail {

constexpr size_t Q4_GDN_S1_SMEM =
    sizeof(float) * (Q4_GDN_C * 136 + Q4_GDN_C * 68 + Q4_GDN_C * 136); // 87,040 B (85.0 KB)
constexpr size_t Q4_GDN_S2_SMEM =
    sizeof(float) * (Q4_GDN_C * 40 + Q4_GDN_GD * 40 + Q4_GDN_C * 68 + Q4_GDN_C); // 48,384 B (47.25 KB -> 2 CTAs/SM!)
#if defined(YSKN_HIP_RDNA4)
constexpr size_t Q4_GDN_S1_SMEM_HIP     = sizeof(uint32_t) * (64 * 36 + 128 * 36);       // 27,648 B (27.0 KB + static <= 29 KB -> 2 CTAs/WGP)
constexpr size_t Q4_GDN_S2_SMEM_HIP     = sizeof(uint32_t) * (32 * 36 + 128 * 36 + 192); // 23,808 B (23.25 KB -> 2 CTAs/WGP)
constexpr size_t Q4_GDN_S2_SMEM_F16_HIP = sizeof(uint32_t) * (64 * 36 + 128 * 36 + 192); // 28,416 B (27.75 KB -> 2 CTAs/WGP, 64 CTAs = 1 WAVE)

__device__ __forceinline__ uint32_t gdn_f2_h2_hip(float a, float b) {
  const __half2 h2 = __float22half2_rn(make_float2(a, b));
  uint32_t u;
  memcpy(&u, &h2, 4);
  return u;
}
#endif

__device__ __forceinline__ unsigned gdn_f2tf32(float x) {
#if Q4_HAS_SM80
  unsigned r;
#if defined(YSKN_HIP_RDNA4)
  r = yskn_hip::f2tf32_rna(x);
#else
  asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
#endif
  return r;
#else
  return __float_as_uint(x);
#endif
}

__device__ __forceinline__ void gdn_mma_tf32(float* d, const unsigned* a, unsigned b0, unsigned b1) {
#if Q4_HAS_SM80
#if defined(YSKN_HIP_RDNA4)
  { float _c[4] = {d[0], d[1], d[2], d[3]}; const unsigned _a[4] = {a[0], a[1], a[2], a[3]}; yskn_hip::mma_tf32(_c, _a, b0, b1); d[0] = _c[0]; d[1] = _c[1]; d[2] = _c[2]; d[3] = _c[3]; }
#else
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
#else
  (void)d; (void)a; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ float warp_sum(float v) {
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__device__ __forceinline__ __half gdn_f32_to_h16(float x) {
  return __float2half_rn(fminf(fmaxf(x, -65504.0f), 65504.0f));
}

__device__ __forceinline__ void gdn_wmma_axpy(
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float>& dst,
    float dst_scale,
    const nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float>& add,
    float add_scale) {
#if Q4_IS_HIP
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    dst.v[i] = fmaf(add.v[i], add_scale, dst.v[i] * dst_scale);
  }
#else
  #pragma unroll
  for (int i = 0; i < dst.num_elements; ++i) {
    dst.x[i] = fmaf(add.x[i], add_scale, dst.x[i] * dst_scale);
  }
#endif
}

// ============================================================================
// Stage 1: Parallel Chunkwise-64 WY Factorizer
//   Grid: (32 V-heads, n_chunks), Block: 256 threads
// ============================================================================
#if defined(YSKN_HIP_RDNA4)
__global__ void __launch_bounds__(256, 2)
k_q4_gdn_wy_stage1(
    const float* __restrict__ q,      // [T, 16, 128]
    const float* __restrict__ k,      // [T, 16, 128]
    const float* __restrict__ v,      // [T, 32, 128]
    const float* __restrict__ beta,   // [T, 32]
    const float* __restrict__ g,      // [T, 32]
    float* __restrict__ wy_w,         // [n_chunks, 32, 64, 128]
    float* __restrict__ wy_u,         // [n_chunks, 32, 64, 128]
    float* __restrict__ wy_a) {       // [n_chunks, 32, 64,  64]
  extern __shared__ __align__(16) uint32_t sm_s1_u32[];
  __shared__ float s_g[Q4_GDN_C];
  __shared__ float s_gam[Q4_GDN_C];
  __shared__ float s_beta[Q4_GDN_C];
  __shared__ float s_sc[Q4_GDN_C];

  // 28.0 KiB total LDS -> 2 CTAs/WGP (2x occupancy) on RDNA 4:
  //   - Step 1: sK_half[64][36] (9.2 KB, at sT_h) + sM[64][68] (17.4 KB, at sU1)
  //   - Step 2: sT_h[64][36] (9.2 KB) + sM[64][68] (17.4 KB)
  //   - Step 3: sT_h[64][36] (9.2 KB) + sQ_half[64][36] (9.2 KB) + sK_half2[64][36] (9.2 KB)
  //   - Step 4 & 5: sT_h[64][36] (9.2 KB) + sBT_h[128][36] (18.4 KB)
  uint32_t* const sT_h     = sm_s1_u32;                       // [64][36]  u32 ( 9,216 B, 16B aligned)
  uint32_t* const sU1      = sT_h + 64 * 36;                  // [128][36] u32 (18,432 B, 16B aligned)
  uint32_t* const sK_half  = sT_h;                            // [64][36]  u32 (Step 1 only, before sT_h)
  float*    const sM       = reinterpret_cast<float*>(sU1);   // [64][68]  f32 (17,408 B <= 18,432 B)
  uint32_t* const sQ_half  = sU1;                             // [64][36]  u32 (Step 3)
  uint32_t* const sK_half2 = sU1 + 64 * 36;                   // [64][36]  u32 (Step 3)
  uint32_t* const sBT_h    = sU1;                             // [128][36] u32 (Steps 4 & 5)
  __half*   const sT_16    = reinterpret_cast<__half*>(sT_h); // [64][72]  f16

  const int h    = static_cast<int>(blockIdx.x);    // 0..31 (V head)
  const int c    = static_cast<int>(blockIdx.y);    // 0..n_chunks-1
  const int kh   = h >> 1;                          // 0..15 (QK head)
  const int t0   = c * Q4_GDN_C;
  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int rc   = lane & 15;
  const int hl   = lane >> 4;
  const int wm   = warp >> 1; // 0..3 -> 16 rows/warp
  const int wn   = warp & 1;  // 0..1 -> 32 or 64 cols/warp
  const int r0   = 16 * wm;
  const int c0   = 32 * wn;

  // 0. Load g, beta & prefix-sum gamma
  if (tid < Q4_GDN_C) {
    s_g[tid]    = g[static_cast<size_t>(t0 + tid) * Q4_GDN_GV + h];
    s_beta[tid] = beta[static_cast<size_t>(t0 + tid) * Q4_GDN_GV + h];
  }
  __syncthreads();

  if (tid == 0) {
    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < Q4_GDN_C; ++i) {
      acc = __fadd_rn(acc, s_g[i]);
      s_gam[i] = acc;
    }
  }

  // 1. M = tril_strict(beta_i * exp(gamma_i - gamma_j) * (K @ K^T)) -> exact FP32 sM[64][68]
  {
    yskn_hip::wmma_v8f acc0 = yskn_hip::wmma_f_zero();
    yskn_hip::wmma_v8f acc1 = yskn_hip::wmma_f_zero();
    #pragma unroll 1
    for (int khalf = 0; khalf < 2; ++khalf) {
      const int k_off = 64 * khalf;
      for (int idx = tid; idx < Q4_GDN_C * 16; idx += 256) {
        const int row  = idx >> 4;
        const int col4 = idx & 15;
        const float4 kv = *reinterpret_cast<const float4*>(
            k + (static_cast<size_t>(t0 + row) * Q4_GDN_GK + kh) * Q4_GDN_GD + k_off + col4 * 4);
        *reinterpret_cast<uint2*>(sK_half + row * 36 + col4 * 2) =
            make_uint2(gdn_f2_h2_hip(kv.x, kv.y), gdn_f2_h2_hip(kv.z, kv.w));
      }
      __syncthreads();
      if (r0 + 15 > c0) {
        const bool do_c1 = (r0 + 15 > c0 + 16);
        #pragma unroll
        for (int kk = 0; kk < 32; kk += 8) {
          const uint4 a  = *reinterpret_cast<const uint4*>(sK_half + (r0 + rc) * 36 + kk + hl * 4);
          const uint4 b0 = *reinterpret_cast<const uint4*>(sK_half + (c0 + rc) * 36 + kk + hl * 4);
          yskn_hip::wmma_16<true>(acc0, a, b0);
          if (do_c1) {
            const uint4 b1 = *reinterpret_cast<const uint4*>(sK_half + (c0 + 16 + rc) * 36 + kk + hl * 4);
            yskn_hip::wmma_16<true>(acc1, a, b1);
          }
        }
      }
      __syncthreads();
    }
    const int cj0 = c0 + rc;
    const int cj1 = c0 + 16 + rc;
    if (r0 + 15 > c0) {
      const float gj0 = s_gam[cj0];
      const float gj1 = s_gam[cj1];
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int ri = r0 + 8 * hl + i;
        const float bi = s_beta[ri];
        const float gi = s_gam[ri];
        float v0 = 0.0f;
        if (ri > cj0) v0 = __fmul_rn(__fmul_rn(bi, expf(__fsub_rn(gi, gj0))), acc0[i]);
        sM[ri * 68 + cj0] = v0;
        float v1 = 0.0f;
        if (ri > cj1) v1 = __fmul_rn(__fmul_rn(bi, expf(__fsub_rn(gi, gj1))), acc1[i]);
        sM[ri * 68 + cj1] = v1;
      }
    } else {
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int ri = r0 + 8 * hl + i;
        sM[ri * 68 + cj0] = 0.0f;
        sM[ri * 68 + cj1] = 0.0f;
      }
    }
  }
  if (tid < Q4_GDN_C) {
    s_sc[tid] = __fmul_rn(s_beta[tid], expf(s_gam[tid]));
  }
  __syncthreads();

  // 2. Exact FP32 Forward Substitution: T = (I + M)^{-1} -> FP16 sT_16[64][72]
  {
    const int j   = tid >> 2;
    const int sub = tid & 3;
    float tc[16];
    #pragma unroll
    for (int m = 0; m < 16; ++m) tc[m] = 0.0f;
    #pragma unroll
    for (int m = 0; m < 16; ++m) {
      const int row = 4 * m + sub;
      sT_16[row * 72 + j] = (row == j) ? __float2half(1.0f) : __float2half(0.0f);
    }
    if ((j & 3) == sub) {
      const int jm = j >> 2;
      #pragma unroll
      for (int m = 0; m < 16; ++m) {
        if (m == jm) tc[m] = 1.0f;
      }
    }

    const int i_start = (j & ~7) + 1;
    for (int i = i_start; i < Q4_GDN_C; ++i) {
      float sum = 0.0f;
      const float* const m_row = sM + i * 68;
      if (i > j) {
        #pragma unroll
        for (int m = 0; m < 16; ++m) {
          const int kk = 4 * m + sub;
          if (kk >= j && kk < i) sum = __fmaf_rn(m_row[kk], tc[m], sum);
        }
      }
      sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, 1));
      sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, 2));
      if (i > j && (i & 3) == sub) {
        const float val = -sum;
        const int im = i >> 2;
        #pragma unroll
        for (int m = 0; m < 16; ++m) {
          if (m == im) tc[m] = val;
        }
        sT_16[i * 72 + j] = __float2half_rn(val);
      }
    }
  }
  __syncthreads();

  // 3. Stage Q & K in two 64-dim halves over dead sM & compute A = tril_incl(exp(g_i - g_j) * Q @ K^T) -> wy_a
  {
    yskn_hip::wmma_v8f acc0 = yskn_hip::wmma_f_zero();
    yskn_hip::wmma_v8f acc1 = yskn_hip::wmma_f_zero();
    #pragma unroll 1
    for (int khalf = 0; khalf < 2; ++khalf) {
      const int k_off = 64 * khalf;
      for (int idx = tid; idx < Q4_GDN_C * 16; idx += 256) {
        const int row  = idx >> 4;
        const int col4 = idx & 15;
        const size_t qk_off = (static_cast<size_t>(t0 + row) * Q4_GDN_GK + kh) * Q4_GDN_GD + k_off + col4 * 4;
        const float4 qv = *reinterpret_cast<const float4*>(q + qk_off);
        const float4 kv = *reinterpret_cast<const float4*>(k + qk_off);
        *reinterpret_cast<uint2*>(sQ_half + row * 36 + col4 * 2) =
            make_uint2(gdn_f2_h2_hip(qv.x, qv.y), gdn_f2_h2_hip(qv.z, qv.w));
        *reinterpret_cast<uint2*>(sK_half2 + row * 36 + col4 * 2) =
            make_uint2(gdn_f2_h2_hip(kv.x, kv.y), gdn_f2_h2_hip(kv.z, kv.w));
      }
      __syncthreads();
      if (r0 + 15 >= c0) {
        const bool do_c1 = (r0 + 15 >= c0 + 16);
        #pragma unroll
        for (int kk = 0; kk < 32; kk += 8) {
          const uint4 a  = *reinterpret_cast<const uint4*>(sQ_half + (r0 + rc) * 36 + kk + hl * 4);
          const uint4 b0 = *reinterpret_cast<const uint4*>(sK_half2 + (c0 + rc) * 36 + kk + hl * 4);
          yskn_hip::wmma_16<true>(acc0, a, b0);
          if (do_c1) {
            const uint4 b1 = *reinterpret_cast<const uint4*>(sK_half2 + (c0 + 16 + rc) * 36 + kk + hl * 4);
            yskn_hip::wmma_16<true>(acc1, a, b1);
          }
        }
      }
      __syncthreads();
    }
    float* const dst_a = wy_a + (static_cast<size_t>(c) * Q4_GDN_GV + h) * Q4_GDN_C * Q4_GDN_C;
    const int cj0 = c0 + rc;
    const int cj1 = c0 + 16 + rc;
    if (r0 + 15 >= c0) {
      const float gj0 = s_gam[cj0];
      const float gj1 = s_gam[cj1];
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int ri = r0 + 8 * hl + i;
        const float gi = s_gam[ri];
        float v0 = 0.0f;
        if (ri >= cj0) v0 = __fmul_rn(expf(__fsub_rn(gi, gj0)), acc0[i]);
        dst_a[ri * Q4_GDN_C + cj0] = v0;
        float v1 = 0.0f;
        if (ri >= cj1) v1 = __fmul_rn(expf(__fsub_rn(gi, gj1)), acc1[i]);
        dst_a[ri * Q4_GDN_C + cj1] = v1;
      }
    } else {
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int ri = r0 + 8 * hl + i;
        dst_a[ri * Q4_GDN_C + cj0] = 0.0f;
        dst_a[ri * Q4_GDN_C + cj1] = 0.0f;
      }
    }
  }
  __syncthreads();

  // 4. Scale L2-hot K by precomputed s_sc[i]=beta_i*exp(gamma_i) (exact FP16 roundtrip) -> sBT_h[128][36], W = T @ K_scaled
  for (int idx = tid; idx < 32 * 32; idx += 256) {
    const int t_pair = idx >> 5;
    const int d4     = (idx & 31) * 4;
    const int r_e    = 2 * t_pair;
    const int r_o    = r_e + 1;
    const float sc0  = s_sc[r_e];
    const float sc1  = s_sc[r_o];
    const float4 kv0 = *reinterpret_cast<const float4*>(
        k + (static_cast<size_t>(t0 + r_e) * Q4_GDN_GK + kh) * Q4_GDN_GD + d4);
    const float4 kv1 = *reinterpret_cast<const float4*>(
        k + (static_cast<size_t>(t0 + r_o) * Q4_GDN_GK + kh) * Q4_GDN_GD + d4);
    const float2 f0a = __half22float2(__float22half2_rn(make_float2(kv0.x, kv0.y)));
    const float2 f0b = __half22float2(__float22half2_rn(make_float2(kv0.z, kv0.w)));
    const float2 f1a = __half22float2(__float22half2_rn(make_float2(kv1.x, kv1.y)));
    const float2 f1b = __half22float2(__float22half2_rn(make_float2(kv1.z, kv1.w)));
    sBT_h[(d4 + 0) * 36 + t_pair] = gdn_f2_h2_hip(__fmul_rn(f0a.x, sc0), __fmul_rn(f1a.x, sc1));
    sBT_h[(d4 + 1) * 36 + t_pair] = gdn_f2_h2_hip(__fmul_rn(f0a.y, sc0), __fmul_rn(f1a.y, sc1));
    sBT_h[(d4 + 2) * 36 + t_pair] = gdn_f2_h2_hip(__fmul_rn(f0b.x, sc0), __fmul_rn(f1b.x, sc1));
    sBT_h[(d4 + 3) * 36 + t_pair] = gdn_f2_h2_hip(__fmul_rn(f0b.y, sc0), __fmul_rn(f1b.y, sc1));
  }
  __syncthreads();

  auto gemm_T_mul = [&](float* dst_mat) {
    const int k_u32_end = (r0 + 16) >> 1;
    const int c_base    = 64 * wn;
    yskn_hip::wmma_v8f acc[4];
    #pragma unroll
    for (int jc = 0; jc < 4; ++jc) acc[jc] = yskn_hip::wmma_f_zero();
    for (int kk = 0; kk < k_u32_end; kk += 8) {
      const uint4 a = *reinterpret_cast<const uint4*>(sT_h + (r0 + rc) * 36 + kk + hl * 4);
      #pragma unroll
      for (int jc = 0; jc < 4; ++jc) {
        const uint4 b = *reinterpret_cast<const uint4*>(sBT_h + (c_base + jc * 16 + rc) * 36 + kk + hl * 4);
        yskn_hip::wmma_16<true>(acc[jc], a, b);
      }
    }
    #pragma unroll
    for (int jc = 0; jc < 4; ++jc) {
      const int cj = c_base + jc * 16 + rc;
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        dst_mat[(r0 + 8 * hl + i) * Q4_GDN_GD + cj] = acc[jc][i];
      }
    }
  };

  gemm_T_mul(wy_w + (static_cast<size_t>(c) * Q4_GDN_GV + h) * Q4_GDN_C * Q4_GDN_GD);
  __syncthreads();

  // 5. Load beta * V -> transposed FP16x2 in sBT_h[128][36], compute U = T @ (beta * V) -> wy_u
  for (int idx = tid; idx < 32 * 32; idx += 256) {
    const int t_pair = idx >> 5;
    const int d4     = (idx & 31) * 4;
    const int r_e    = 2 * t_pair;
    const int r_o    = r_e + 1;
    const float b0   = s_beta[r_e];
    const float b1   = s_beta[r_o];
    const float4 v0  = *reinterpret_cast<const float4*>(
        v + (static_cast<size_t>(t0 + r_e) * Q4_GDN_GV + h) * Q4_GDN_GD + d4);
    const float4 v1  = *reinterpret_cast<const float4*>(
        v + (static_cast<size_t>(t0 + r_o) * Q4_GDN_GV + h) * Q4_GDN_GD + d4);
    sBT_h[(d4 + 0) * 36 + t_pair] = gdn_f2_h2_hip(__fmul_rn(v0.x, b0), __fmul_rn(v1.x, b1));
    sBT_h[(d4 + 1) * 36 + t_pair] = gdn_f2_h2_hip(__fmul_rn(v0.y, b0), __fmul_rn(v1.y, b1));
    sBT_h[(d4 + 2) * 36 + t_pair] = gdn_f2_h2_hip(__fmul_rn(v0.z, b0), __fmul_rn(v1.z, b1));
    sBT_h[(d4 + 3) * 36 + t_pair] = gdn_f2_h2_hip(__fmul_rn(v0.w, b0), __fmul_rn(v1.w, b1));
  }
  __syncthreads();

  gemm_T_mul(wy_u + (static_cast<size_t>(c) * Q4_GDN_GV + h) * Q4_GDN_C * Q4_GDN_GD);
}

// ============================================================================
// Stage 2: 22.75 KiB LDS (2 CTAs/WGP!) Native FP16 WMMA Chunkwise-64 State Recurrence
//   Grid: (32 V-heads, 4 V-col splits of 32) = 128 CTAs, 128 thr (4 warps)
// ============================================================================
__global__ void __launch_bounds__(128, 2)
k_q4_gdn_wy_stage2(
    const float* __restrict__ q,      // [T, 16, 128]
    const float* __restrict__ k,      // [T, 16, 128]
    const float* __restrict__ g,      // [T, 32]
    const float* __restrict__ wy_w,   // [n_chunks, 32, 64, 128]
    const float* __restrict__ wy_u,   // [n_chunks, 32, 64, 128]
    const float* __restrict__ wy_a,   // [n_chunks, 32, 64,  64]
    float* __restrict__ S,            // [32, 128, 128]
    float* __restrict__ core,         // [T, 32, 128]
    int n_chunks) {
  extern __shared__ __align__(16) uint32_t sm_s2_u32[];

  uint32_t* const sDT_h   = sm_s2_u32;                       // [32][36]  u32 ( 4,608 B, Delta^T in FP16)
  uint32_t* const sST_h   = sDT_h + 32 * 36;                 // [32][68]  u32 ( 8,704 B, S^T in FP16)
  uint32_t* const sTile_h = sST_h + 32 * 68;                 // [64][36]  u32 ( 9,216 B, W/Q/A tile in FP16)
  uint32_t* const sKT_h   = sST_h;                           // [128][36] u32 (18,432 B, aliases sST_h + sTile_h)
  float*    const s_gam   = reinterpret_cast<float*>(sST_h + 128 * 36); // [64] f32 (256 B)
  float*    const s_eg    = s_gam + Q4_GDN_C;                           // [64] f32 (256 B: expf(gam))
  float*    const s_dk    = s_eg  + Q4_GDN_C;                           // [64] f32 (256 B: expf(g_end - gam))

  const int h    = static_cast<int>(blockIdx.x);     // 0..31
  const int j0   = static_cast<int>(blockIdx.y) * 32;
  const int kh   = h >> 1;                           // 0..15
  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm   = warp >> 1; // 0..1 (64 state rows / 32 token rows)
  const int wn   = warp & 1;  // 0..1 (16 V-cols)
  const int rc   = lane & 15; // 0..15
  const int hl   = lane >> 4; // 0..1
  const int lc   = 16 * wn + rc; // 0..31 (local V-col owned by this lane!)

  // Load initial FP32 state S[h, :, j0..j0+31] directly in WMMA D register layout (32 regs/thr)
  float* const Sp = S + static_cast<size_t>(h) * Q4_GDN_GD * Q4_GDN_GD;
  yskn_hip::wmma_v8f s_reg[4];
  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int sr0 = 64 * wm + 16 * r + 8 * hl;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      s_reg[r][i] = Sp[static_cast<size_t>(sr0 + i) * Q4_GDN_GD + j0 + lc];
    }
  }

  for (int c = 0; c < n_chunks; ++c) {
    const int t0 = c * Q4_GDN_C;

    // 1. Pack FP32 s_reg -> transposed FP16 sST_h[32][68] (4x ds_write_b128!) & compute s_gam[0..63]
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int u_off = (64 * wm + 16 * r + 8 * hl) >> 1;
      *reinterpret_cast<uint4*>(sST_h + lc * 68 + u_off) = make_uint4(
          gdn_f2_h2_hip(s_reg[r][0], s_reg[r][1]),
          gdn_f2_h2_hip(s_reg[r][2], s_reg[r][3]),
          gdn_f2_h2_hip(s_reg[r][4], s_reg[r][5]),
          gdn_f2_h2_hip(s_reg[r][6], s_reg[r][7]));
    }
    if (tid == 0) {
      float acc = 0.0f;
      #pragma unroll
      for (int i = 0; i < Q4_GDN_C; ++i) {
        acc = __fadd_rn(acc, g[static_cast<size_t>(t0 + i) * Q4_GDN_GV + h]);
        s_gam[i] = acc;
      }
    }
    __syncthreads();
    if (tid < Q4_GDN_C) {
      const float g_e = s_gam[Q4_GDN_C - 1];
      s_eg[tid] = expf(s_gam[tid]);
      s_dk[tid] = expf(__fsub_rn(g_e, s_gam[tid]));
    }

    // 2. Delta = U - W @ S -> transposed FP16 sDT_h[32][36]
    yskn_hip::wmma_v8f acc0 = yskn_hip::wmma_f_zero();
    yskn_hip::wmma_v8f acc1 = yskn_hip::wmma_f_zero();

    const float* const W_base = wy_w + (static_cast<size_t>(c) * Q4_GDN_GV + h) * Q4_GDN_C * Q4_GDN_GD;
    #pragma unroll 1
    for (int khalf = 0; khalf < 2; ++khalf) {
      const int k_off = 64 * khalf;
      for (int idx = tid; idx < Q4_GDN_C * 16; idx += 128) {
        const int row  = idx >> 4;
        const int col4 = idx & 15;
        const float4 wv = *reinterpret_cast<const float4*>(W_base + row * Q4_GDN_GD + k_off + col4 * 4);
        *reinterpret_cast<uint2*>(sTile_h + row * 36 + col4 * 2) =
            make_uint2(gdn_f2_h2_hip(wv.x, wv.y), gdn_f2_h2_hip(wv.z, wv.w));
      }
      __syncthreads();
      const int st_base = lc * 68 + (k_off >> 1) + hl * 4;
      #pragma unroll
      for (int kk = 0; kk < 32; kk += 8) {
        const uint4 b  = *reinterpret_cast<const uint4*>(sST_h + st_base + kk);
        const uint4 a0 = *reinterpret_cast<const uint4*>(sTile_h + (32 * wm + rc) * 36 + kk + hl * 4);
        const uint4 a1 = *reinterpret_cast<const uint4*>(sTile_h + (32 * wm + 16 + rc) * 36 + kk + hl * 4);
        yskn_hip::wmma_16<true>(acc0, a0, b);
        yskn_hip::wmma_16<true>(acc1, a1, b);
      }
      __syncthreads();
    }

    const float* const U_base = wy_u + (static_cast<size_t>(c) * Q4_GDN_GV + h) * Q4_GDN_C * Q4_GDN_GD;
    {
      const int dr0 = 32 * wm + 8 * hl;
      const int dr1 = dr0 + 16;
      float d0[8], d1[8];
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        d0[i] = __fsub_rn(U_base[(dr0 + i) * Q4_GDN_GD + j0 + lc], acc0[i]);
        d1[i] = __fsub_rn(U_base[(dr1 + i) * Q4_GDN_GD + j0 + lc], acc1[i]);
      }
      *reinterpret_cast<uint4*>(sDT_h + lc * 36 + (dr0 >> 1)) = make_uint4(
          gdn_f2_h2_hip(d0[0], d0[1]), gdn_f2_h2_hip(d0[2], d0[3]),
          gdn_f2_h2_hip(d0[4], d0[5]), gdn_f2_h2_hip(d0[6], d0[7]));
      *reinterpret_cast<uint4*>(sDT_h + lc * 36 + (dr1 >> 1)) = make_uint4(
          gdn_f2_h2_hip(d1[0], d1[1]), gdn_f2_h2_hip(d1[2], d1[3]),
          gdn_f2_h2_hip(d1[4], d1[5]), gdn_f2_h2_hip(d1[6], d1[7]));
    }
    __syncthreads();

    // 3. O = Q_tilde @ S + A @ Delta -> write FP32 O to core
    acc0 = yskn_hip::wmma_f_zero();
    acc1 = yskn_hip::wmma_f_zero();

    // 3a. Q_tilde @ S
    #pragma unroll 1
    for (int khalf = 0; khalf < 2; ++khalf) {
      const int k_off = 64 * khalf;
      for (int idx = tid; idx < Q4_GDN_C * 16; idx += 128) {
        const int row  = idx >> 4;
        const int col4 = idx & 15;
        const float eg = s_eg[row];
        const float4 qv = *reinterpret_cast<const float4*>(
            q + (static_cast<size_t>(t0 + row) * Q4_GDN_GK + kh) * Q4_GDN_GD + k_off + col4 * 4);
        *reinterpret_cast<uint2*>(sTile_h + row * 36 + col4 * 2) = make_uint2(
            gdn_f2_h2_hip(__fmul_rn(qv.x, eg), __fmul_rn(qv.y, eg)),
            gdn_f2_h2_hip(__fmul_rn(qv.z, eg), __fmul_rn(qv.w, eg)));
      }
      __syncthreads();
      const int st_base = lc * 68 + (k_off >> 1) + hl * 4;
      #pragma unroll
      for (int kk = 0; kk < 32; kk += 8) {
        const uint4 b  = *reinterpret_cast<const uint4*>(sST_h + st_base + kk);
        const uint4 a0 = *reinterpret_cast<const uint4*>(sTile_h + (32 * wm + rc) * 36 + kk + hl * 4);
        const uint4 a1 = *reinterpret_cast<const uint4*>(sTile_h + (32 * wm + 16 + rc) * 36 + kk + hl * 4);
        yskn_hip::wmma_16<true>(acc0, a0, b);
        yskn_hip::wmma_16<true>(acc1, a1, b);
      }
      __syncthreads();
    }

    // 3b. + A @ Delta (A is lower-triangular -> wm==0 rows 0..31 have exact 0 for kk >= 16)
    const float* const A_base = wy_a + (static_cast<size_t>(c) * Q4_GDN_GV + h) * Q4_GDN_C * Q4_GDN_C;
    for (int idx = tid; idx < Q4_GDN_C * 16; idx += 128) {
      const int row  = idx >> 4;
      const int col4 = idx & 15;
      const float4 av = *reinterpret_cast<const float4*>(A_base + row * Q4_GDN_C + col4 * 4);
      *reinterpret_cast<uint2*>(sTile_h + row * 36 + col4 * 2) =
          make_uint2(gdn_f2_h2_hip(av.x, av.y), gdn_f2_h2_hip(av.z, av.w));
    }
    __syncthreads();

    {
      const int dt_base = lc * 36 + hl * 4;
      const int kk_end  = (wm == 0) ? 16 : 32;
      for (int kk = 0; kk < kk_end; kk += 8) {
        const uint4 b  = *reinterpret_cast<const uint4*>(sDT_h + dt_base + kk);
        const uint4 a0 = *reinterpret_cast<const uint4*>(sTile_h + (32 * wm + rc) * 36 + kk + hl * 4);
        const uint4 a1 = *reinterpret_cast<const uint4*>(sTile_h + (32 * wm + 16 + rc) * 36 + kk + hl * 4);
        yskn_hip::wmma_16<true>(acc0, a0, b);
        yskn_hip::wmma_16<true>(acc1, a1, b);
      }
    }

    {
      const int dr0 = 32 * wm + 8 * hl;
      const int dr1 = dr0 + 16;
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        core[(static_cast<size_t>(t0 + dr0 + i) * Q4_GDN_GV + h) * Q4_GDN_GD + j0 + lc] = acc0[i];
        core[(static_cast<size_t>(t0 + dr1 + i) * Q4_GDN_GV + h) * Q4_GDN_GD + j0 + lc] = acc1[i];
      }
    }
    __syncthreads();

    // 4. S = exp(gamma_end) * S + K_tilde^T @ Delta directly into FP32 s_reg[4]
    const float dec_end = s_eg[Q4_GDN_C - 1];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
      #pragma unroll
      for (int i = 0; i < 8; ++i) s_reg[r][i] = __fmul_rn(s_reg[r][i], dec_end);
    }

    for (int idx = tid; idx < 32 * 32; idx += 128) {
      const int t_pair = idx >> 5;
      const int d4     = (idx & 31) * 4;
      const int k_e    = 2 * t_pair;
      const int k_o    = k_e + 1;
      const float dk0  = s_dk[k_e];
      const float dk1  = s_dk[k_o];
      const float4 kv0 = *reinterpret_cast<const float4*>(
          k + (static_cast<size_t>(t0 + k_e) * Q4_GDN_GK + kh) * Q4_GDN_GD + d4);
      const float4 kv1 = *reinterpret_cast<const float4*>(
          k + (static_cast<size_t>(t0 + k_o) * Q4_GDN_GK + kh) * Q4_GDN_GD + d4);
      sKT_h[(d4 + 0) * 36 + t_pair] = gdn_f2_h2_hip(__fmul_rn(kv0.x, dk0), __fmul_rn(kv1.x, dk1));
      sKT_h[(d4 + 1) * 36 + t_pair] = gdn_f2_h2_hip(__fmul_rn(kv0.y, dk0), __fmul_rn(kv1.y, dk1));
      sKT_h[(d4 + 2) * 36 + t_pair] = gdn_f2_h2_hip(__fmul_rn(kv0.z, dk0), __fmul_rn(kv1.z, dk1));
      sKT_h[(d4 + 3) * 36 + t_pair] = gdn_f2_h2_hip(__fmul_rn(kv0.w, dk0), __fmul_rn(kv1.w, dk1));
    }
    __syncthreads();

    {
      const int dt_base = lc * 36 + hl * 4;
      #pragma unroll
      for (int kk = 0; kk < 32; kk += 8) {
        const uint4 b = *reinterpret_cast<const uint4*>(sDT_h + dt_base + kk);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
          const uint4 a = *reinterpret_cast<const uint4*>(sKT_h + (64 * wm + 16 * r + rc) * 36 + kk + hl * 4);
          yskn_hip::wmma_16<true>(s_reg[r], a, b);
        }
      }
    }
    __syncthreads();
  }

  // Write final FP32 state S back to global memory (100% coalesced)
  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int sr0 = 64 * wm + 16 * r + 8 * hl;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      Sp[static_cast<size_t>(sr0 + i) * Q4_GDN_GD + j0 + lc] = s_reg[r][i];
    }
  }
}

// ============================================================================
// Stage 1 (T>=512 Fast RDNA4): 0-ULP Paired-V-Head (dim3(16, nc)) + Warp-Tight
//   FP32 Forward-Sub + Packed-RTZ FP16 wy_w/wy_a (29.0 KiB LDS -> 2 CTAs/WGP)
//   - Shares K, Q loads & KK^T, QK^T WMMAs across V-head pair (2*kh, 2*kh+1)
//   - Packs adjacent FP16 cols with gdn_f2_h2_hip (0-ULP bit-identical to Stage 2)
// ============================================================================
__global__ void __launch_bounds__(256, 2)
k_q4_gdn_wy_stage1_paired_f16_hip(
    const float* __restrict__ q,      // [T, 16, 128]
    const float* __restrict__ k,      // [T, 16, 128]
    const float* __restrict__ v,      // [T, 32, 128]
    const float* __restrict__ beta,   // [T, 32]
    const float* __restrict__ g,      // [T, 32]
    __half* __restrict__ wy_w_h,      // [n_chunks, 32, 64, 128] FP16
    float* __restrict__ wy_u,         // [n_chunks, 32, 64, 128] FP32
    __half* __restrict__ wy_a_h) {    // [n_chunks, 32, 64,  64] FP16
  extern __shared__ __align__(16) uint32_t sm_s1_u32[];
  __shared__ float s_g[2][Q4_GDN_C];
  __shared__ float s_gam[2][Q4_GDN_C];
  __shared__ float s_beta[2][Q4_GDN_C];
  __shared__ float s_sc[2][Q4_GDN_C];

  // 27,648 B dynamic + 2,048 B static = 29,696 B (29.0 KiB <= 32 KiB -> 2 CTAs/WGP):
  //   - Step 1: sK_half[64][36] (sT_h) + sQ_half[64][36] (sU1)
  //   - Step 2 (per head p=0,1): sT_h[64][36] + sM[64][68] (17,408 B in sU1) - 0-ULP exact FP32 forward-sub
  //   - Step 3 & 4 (per head p=0,1): sT_h[64][36] + sBT_h[128][36] (sU1)
  uint32_t* const sT_h    = sm_s1_u32;                       // [64][36]  u32 ( 9,216 B)
  uint32_t* const sU1     = sT_h + 64 * 36;                  // [128][36] u32 (18,432 B)
  uint32_t* const sK_half = sT_h;                            // [64][36]  u32
  uint32_t* const sQ_half = sU1;                             // [64][36]  u32
  float*    const sM      = reinterpret_cast<float*>(sU1);   // [64][68]  f32 (17,408 B <= 18,432 B)
  uint32_t* const sBT_h   = sU1;                             // [128][36] u32 (18,432 B)
  __half*   const sT_16   = reinterpret_cast<__half*>(sT_h); // [64][72]  f16

  const int kh   = static_cast<int>(blockIdx.x);    // 0..15 (QK head)
  const int c    = static_cast<int>(blockIdx.y);    // 0..n_chunks-1
  const int h0   = kh * 2;                          // V-head pair (h0, h0+1)
  const int t0   = c * Q4_GDN_C;
  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int rc   = lane & 15;
  const int hl   = lane >> 4;
  const int wm   = warp >> 1; // 0..3 -> 16 rows/warp
  const int wn   = warp & 1;  // 0..1 -> 32 or 64 cols/warp
  const int r0   = 16 * wm;
  const int c0   = 32 * wn;

  // 0. Load g, beta for BOTH V-heads (h0, h0+1) & compute prefix-sums in parallel on warps 0 & 1
  if (tid < Q4_GDN_C) {
    const size_t base = static_cast<size_t>(t0 + tid) * Q4_GDN_GV + h0;
    s_g[0][tid]    = g[base + 0];
    s_g[1][tid]    = g[base + 1];
    s_beta[0][tid] = beta[base + 0];
    s_beta[1][tid] = beta[base + 1];
  }
  __syncthreads();

  if (warp < 2 && lane == 0) {
    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < Q4_GDN_C; ++i) {
      acc = __fadd_rn(acc, s_g[warp][i]);
      s_gam[warp][i] = acc;
      s_sc[warp][i]  = __fmul_rn(s_beta[warp][i], expf(acc));
    }
  }

  // 1. Compute BOTH K@K^T AND Q@K^T ONCE in a single pass over K and Q
  yskn_hip::wmma_v8f acc_kk0 = yskn_hip::wmma_f_zero();
  yskn_hip::wmma_v8f acc_kk1 = yskn_hip::wmma_f_zero();
  {
    yskn_hip::wmma_v8f acc_qk0 = yskn_hip::wmma_f_zero();
    yskn_hip::wmma_v8f acc_qk1 = yskn_hip::wmma_f_zero();
    #pragma unroll 1
    for (int khalf = 0; khalf < 2; ++khalf) {
      const int k_off = 64 * khalf;
      for (int idx = tid; idx < Q4_GDN_C * 16; idx += 256) {
        const int row  = idx >> 4;
        const int col4 = idx & 15;
        const size_t qk_off = (static_cast<size_t>(t0 + row) * Q4_GDN_GK + kh) * Q4_GDN_GD + k_off + col4 * 4;
        const float4 kv = *reinterpret_cast<const float4*>(k + qk_off);
        const float4 qv = *reinterpret_cast<const float4*>(q + qk_off);
        *reinterpret_cast<uint2*>(sK_half + row * 36 + col4 * 2) =
            make_uint2(gdn_f2_h2_hip(kv.x, kv.y), gdn_f2_h2_hip(kv.z, kv.w));
        *reinterpret_cast<uint2*>(sQ_half + row * 36 + col4 * 2) =
            make_uint2(gdn_f2_h2_hip(qv.x, qv.y), gdn_f2_h2_hip(qv.z, qv.w));
      }
      __syncthreads();
      if (r0 + 15 >= c0) {
        const bool do_kk0 = (r0 + 15 > c0);
        const bool do_c1  = (r0 + 15 >= c0 + 16);
        const bool do_kk1 = (r0 + 15 > c0 + 16);
        #pragma unroll
        for (int kk = 0; kk < 32; kk += 8) {
          const uint4 ak = *reinterpret_cast<const uint4*>(sK_half + (r0 + rc) * 36 + kk + hl * 4);
          const uint4 aq = *reinterpret_cast<const uint4*>(sQ_half + (r0 + rc) * 36 + kk + hl * 4);
          const uint4 b0 = *reinterpret_cast<const uint4*>(sK_half + (c0 + rc) * 36 + kk + hl * 4);
          if (do_kk0) yskn_hip::wmma_16<true>(acc_kk0, ak, b0);
          yskn_hip::wmma_16<true>(acc_qk0, aq, b0);
          if (do_c1) {
            const uint4 b1 = *reinterpret_cast<const uint4*>(sK_half + (c0 + 16 + rc) * 36 + kk + hl * 4);
            if (do_kk1) yskn_hip::wmma_16<true>(acc_kk1, ak, b1);
            yskn_hip::wmma_16<true>(acc_qk1, aq, b1);
          }
        }
      }
      __syncthreads();
    }

    // Write packed-RTZ FP16 wy_a_h for BOTH V-heads (h0, h0+1) straight from acc_qk0/acc_qk1 (0-ULP exact)
    const int cj0 = c0 + rc;
    const int cj1 = c0 + 16 + rc;
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
      __half* const dst_a = wy_a_h + (static_cast<size_t>(c) * Q4_GDN_GV + (h0 + p)) * Q4_GDN_C * Q4_GDN_C;
      if (r0 + 15 >= c0) {
        const float gj0 = s_gam[p][cj0];
        const float gj1 = s_gam[p][cj1];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int ri = r0 + 8 * hl + i;
          const float gi = s_gam[p][ri];
          float v0 = 0.0f;
          if (ri >= cj0) v0 = __fmul_rn(expf(__fsub_rn(gi, gj0)), acc_qk0[i]);
          float v1 = 0.0f;
          if (ri >= cj1) v1 = __fmul_rn(expf(__fsub_rn(gi, gj1)), acc_qk1[i]);
          const float v0p = __shfl_xor_sync(0xffffffffu, v0, 1);
          const float v1p = __shfl_xor_sync(0xffffffffu, v1, 1);
          if ((rc & 1) == 0) {
            uint32_t* const row_u32 = reinterpret_cast<uint32_t*>(dst_a + ri * Q4_GDN_C);
            row_u32[cj0 >> 1] = gdn_f2_h2_hip(v0, v0p);
            row_u32[cj1 >> 1] = gdn_f2_h2_hip(v1, v1p);
          }
        }
      } else {
        if ((rc & 1) == 0) {
          #pragma unroll
          for (int i = 0; i < 8; ++i) {
            const int ri = r0 + 8 * hl + i;
            uint32_t* const row_u32 = reinterpret_cast<uint32_t*>(dst_a + ri * Q4_GDN_C);
            row_u32[cj0 >> 1] = 0u;
            row_u32[cj1 >> 1] = 0u;
          }
        }
      }
    }
  }

  // 2. Process V-head pair p = 0, 1 reusing acc_kk0, acc_kk1 in registers
  #pragma unroll 1
  for (int p = 0; p < 2; ++p) {
    const int h = h0 + p;

    // 2a. Materialize strict-lower exact FP32 M into sM[64][68] (0-ULP bit-identical)
    {
      const int cj0 = c0 + rc;
      const int cj1 = c0 + 16 + rc;
      if (r0 + 15 > c0) {
        const float gj0 = s_gam[p][cj0];
        const float gj1 = s_gam[p][cj1];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int ri = r0 + 8 * hl + i;
          const float bi = s_beta[p][ri];
          const float gi = s_gam[p][ri];
          float v0 = 0.0f;
          if (ri > cj0) v0 = __fmul_rn(__fmul_rn(bi, expf(__fsub_rn(gi, gj0))), acc_kk0[i]);
          sM[ri * 68 + cj0] = v0;
          float v1 = 0.0f;
          if (ri > cj1) v1 = __fmul_rn(__fmul_rn(bi, expf(__fsub_rn(gi, gj1))), acc_kk1[i]);
          sM[ri * 68 + cj1] = v1;
        }
      } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int ri = r0 + 8 * hl + i;
          sM[ri * 68 + cj0] = 0.0f;
          sM[ri * 68 + cj1] = 0.0f;
        }
      }
    }
    __syncthreads();

    // 2b. 0-ULP Exact FP32 Forward Substitution: T = (I + M)^{-1} -> FP16 sT_16[64][72]
    //     Bounds-tightened m in [j>>2 .. i>>2] skips ~67% empty iterations with 0-ULP identical FMA order
    {
      const int j   = tid >> 2;
      const int sub = tid & 3;
      const int jm  = j >> 2;
      float tc[16];
      #pragma unroll
      for (int m = 0; m < 16; ++m) tc[m] = 0.0f;
      #pragma unroll
      for (int m = 0; m < 16; ++m) {
        const int row = 4 * m + sub;
        sT_16[row * 72 + j] = (row == j) ? __float2half(1.0f) : __float2half(0.0f);
      }
      if ((j & 3) == sub) {
        #pragma unroll
        for (int m = 0; m < 16; ++m) {
          if (m == jm) tc[m] = 1.0f;
        }
      }

      const int i_start = (j & ~7) + 1;
      for (int i = i_start; i < Q4_GDN_C; ++i) {
        float sum = 0.0f;
        const float* const m_row = sM + i * 68;
        if (i > j) {
          const int im = i >> 2;
          // tc[m] is identically 0.0f whenever 4*m+sub < j or >= i -> branchless 0-ULP FMA
          if (jm <= 3) {
            #pragma unroll
            for (int m = 0; m < 4; ++m) sum = __fmaf_rn(m_row[4 * m + sub], tc[m], sum);
          }
          if (im >= 4 && jm <= 7) {
            #pragma unroll
            for (int m = 4; m < 8; ++m) sum = __fmaf_rn(m_row[4 * m + sub], tc[m], sum);
          }
          if (im >= 8 && jm <= 11) {
            #pragma unroll
            for (int m = 8; m < 12; ++m) sum = __fmaf_rn(m_row[4 * m + sub], tc[m], sum);
          }
          if (im >= 12) {
            #pragma unroll
            for (int m = 12; m < 16; ++m) sum = __fmaf_rn(m_row[4 * m + sub], tc[m], sum);
          }
        }
        sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, 1));
        sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, 2));
        if (i > j && (i & 3) == sub) {
          const float val = -sum;
          const int im = i >> 2;
          #pragma unroll
          for (int m = 0; m < 16; ++m) {
            if (m == im) tc[m] = val;
          }
          sT_16[i * 72 + j] = __float2half_rn(val);
        }
      }
    }
    __syncthreads();

    // 3. Scale L2-hot K by s_sc[p] (exact FP16 roundtrip -> 0-ULP) -> sBT_h[128][36], compute W = T @ K_scaled -> FP16 wy_w_h
    for (int idx = tid; idx < 32 * 32; idx += 256) {
      const int t_pair = idx >> 5;
      const int d4     = (idx & 31) * 4;
      const int r_e    = 2 * t_pair;
      const int r_o    = r_e + 1;
      const float sc0  = s_sc[p][r_e];
      const float sc1  = s_sc[p][r_o];
      const float4 kv0 = *reinterpret_cast<const float4*>(
          k + (static_cast<size_t>(t0 + r_e) * Q4_GDN_GK + kh) * Q4_GDN_GD + d4);
      const float4 kv1 = *reinterpret_cast<const float4*>(
          k + (static_cast<size_t>(t0 + r_o) * Q4_GDN_GK + kh) * Q4_GDN_GD + d4);
      const float2 f0a = __half22float2(__float22half2_rn(make_float2(kv0.x, kv0.y)));
      const float2 f0b = __half22float2(__float22half2_rn(make_float2(kv0.z, kv0.w)));
      const float2 f1a = __half22float2(__float22half2_rn(make_float2(kv1.x, kv1.y)));
      const float2 f1b = __half22float2(__float22half2_rn(make_float2(kv1.z, kv1.w)));
      sBT_h[(d4 + 0) * 36 + t_pair] = gdn_f2_h2_hip(__fmul_rn(f0a.x, sc0), __fmul_rn(f1a.x, sc1));
      sBT_h[(d4 + 1) * 36 + t_pair] = gdn_f2_h2_hip(__fmul_rn(f0a.y, sc0), __fmul_rn(f1a.y, sc1));
      sBT_h[(d4 + 2) * 36 + t_pair] = gdn_f2_h2_hip(__fmul_rn(f0b.x, sc0), __fmul_rn(f1b.x, sc1));
      sBT_h[(d4 + 3) * 36 + t_pair] = gdn_f2_h2_hip(__fmul_rn(f0b.y, sc0), __fmul_rn(f1b.y, sc1));
    }
    __syncthreads();

    {
      __half* const dst_w = wy_w_h + (static_cast<size_t>(c) * Q4_GDN_GV + h) * Q4_GDN_C * Q4_GDN_GD;
      const int k_u32_end = (r0 + 16) >> 1;
      const int c_base    = 64 * wn;
      yskn_hip::wmma_v8f acc[4];
      #pragma unroll
      for (int jc = 0; jc < 4; ++jc) acc[jc] = yskn_hip::wmma_f_zero();
      for (int kk = 0; kk < k_u32_end; kk += 8) {
        const uint4 a = *reinterpret_cast<const uint4*>(sT_h + (r0 + rc) * 36 + kk + hl * 4);
        #pragma unroll
        for (int jc = 0; jc < 4; ++jc) {
          const uint4 b = *reinterpret_cast<const uint4*>(sBT_h + (c_base + jc * 16 + rc) * 36 + kk + hl * 4);
          yskn_hip::wmma_16<true>(acc[jc], a, b);
        }
      }
      #pragma unroll
      for (int jc = 0; jc < 4; ++jc) {
        const int cj = c_base + jc * 16 + rc;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float v  = acc[jc][i];
          const float vp = __shfl_xor_sync(0xffffffffu, v, 1);
          if ((rc & 1) == 0) {
            reinterpret_cast<uint32_t*>(dst_w + (r0 + 8 * hl + i) * Q4_GDN_GD)[cj >> 1] = gdn_f2_h2_hip(v, vp);
          }
        }
      }
    }
    __syncthreads();

    // 4. Scale V[h] by s_beta[p] -> sBT_h[128][36], compute U = T @ (beta * V) -> FP32 wy_u
    for (int idx = tid; idx < 32 * 32; idx += 256) {
      const int t_pair = idx >> 5;
      const int d4     = (idx & 31) * 4;
      const int r_e    = 2 * t_pair;
      const int r_o    = r_e + 1;
      const float b0   = s_beta[p][r_e];
      const float b1   = s_beta[p][r_o];
      const float4 v0  = *reinterpret_cast<const float4*>(
          v + (static_cast<size_t>(t0 + r_e) * Q4_GDN_GV + h) * Q4_GDN_GD + d4);
      const float4 v1  = *reinterpret_cast<const float4*>(
          v + (static_cast<size_t>(t0 + r_o) * Q4_GDN_GV + h) * Q4_GDN_GD + d4);
      sBT_h[(d4 + 0) * 36 + t_pair] = gdn_f2_h2_hip(__fmul_rn(v0.x, b0), __fmul_rn(v1.x, b1));
      sBT_h[(d4 + 1) * 36 + t_pair] = gdn_f2_h2_hip(__fmul_rn(v0.y, b0), __fmul_rn(v1.y, b1));
      sBT_h[(d4 + 2) * 36 + t_pair] = gdn_f2_h2_hip(__fmul_rn(v0.z, b0), __fmul_rn(v1.z, b1));
      sBT_h[(d4 + 3) * 36 + t_pair] = gdn_f2_h2_hip(__fmul_rn(v0.w, b0), __fmul_rn(v1.w, b1));
    }
    __syncthreads();

    {
      float* const dst_u = wy_u + (static_cast<size_t>(c) * Q4_GDN_GV + h) * Q4_GDN_C * Q4_GDN_GD;
      const int k_u32_end = (r0 + 16) >> 1;
      const int c_base    = 64 * wn;
      yskn_hip::wmma_v8f acc[4];
      #pragma unroll
      for (int jc = 0; jc < 4; ++jc) acc[jc] = yskn_hip::wmma_f_zero();
      for (int kk = 0; kk < k_u32_end; kk += 8) {
        const uint4 a = *reinterpret_cast<const uint4*>(sT_h + (r0 + rc) * 36 + kk + hl * 4);
        #pragma unroll
        for (int jc = 0; jc < 4; ++jc) {
          const uint4 b = *reinterpret_cast<const uint4*>(sBT_h + (c_base + jc * 16 + rc) * 36 + kk + hl * 4);
          yskn_hip::wmma_16<true>(acc[jc], a, b);
        }
      }
      #pragma unroll
      for (int jc = 0; jc < 4; ++jc) {
        const int cj = c_base + jc * 16 + rc;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
          dst_u[(r0 + 8 * hl + i) * Q4_GDN_GD + cj] = acc[jc][i];
        }
      }
    }
    if (p == 0) __syncthreads();
  }
}

// ============================================================================
// Stage 2 (T>=512 Fast RDNA4): 1-Wave 64-CTA (dim3(32, 2)) x 256-thr 27.75 KiB LDS
//   - 2 CTAs/WGP -> ALL 64 CTAs execute concurrently in 1 SINGLE WAVE
//   - 2x fewer W, Q, A, K global reads + direct uint4 FP16 loads of wy_w_h & wy_a_h
//   - Fused per-khalf W@S & Q@S (packs half of S into 9.2 KiB sST_h[64][36])
// ============================================================================
__global__ void __launch_bounds__(256, 2)
k_q4_gdn_wy_stage2_f16_hip(
    const float* __restrict__ q,      // [T, 16, 128]
    const float* __restrict__ k,      // [T, 16, 128]
    const float* __restrict__ g,      // [T, 32]
    const __half* __restrict__ wy_w_h,// [n_chunks, 32, 64, 128] FP16
    const float* __restrict__ wy_u,   // [n_chunks, 32, 64, 128] FP32
    const __half* __restrict__ wy_a_h,// [n_chunks, 32, 64,  64] FP16
    float* __restrict__ S,            // [32, 128, 128]
    float* __restrict__ core,         // [T, 32, 128]
    int n_chunks) {
  extern __shared__ __align__(16) uint32_t sm_s2_u32[];

  uint32_t* const sDT_h   = sm_s2_u32;                       // [64][36]  u32 ( 9,216 B, Delta^T in FP16)
  uint32_t* const sST_h   = sDT_h + 64 * 36;                 // [64][36]  u32 ( 9,216 B, 64-K half of S^T in FP16)
  uint32_t* const sTile_h = sST_h + 64 * 36;                 // [64][36]  u32 ( 9,216 B, W/Q/A tile in FP16)
  uint32_t* const sKT_h   = sST_h;                           // [128][36] u32 (18,432 B, aliases sST_h + sTile_h)
  float*    const s_gam   = reinterpret_cast<float*>(sST_h + 128 * 36); // [64] f32 (256 B)
  float*    const s_eg    = s_gam + Q4_GDN_C;                           // [64] f32 (256 B)
  float*    const s_dk    = s_eg  + Q4_GDN_C;                           // [64] f32 (256 B)

  const int h    = static_cast<int>(blockIdx.x);     // 0..31
  const int j0   = static_cast<int>(blockIdx.y) * 64;// 0 or 64
  const int kh   = h >> 1;                           // 0..15
  const int tid  = threadIdx.x;                      // 0..255
  const int warp = tid >> 5;                         // 0..7
  const int lane = tid & 31;
  const int wm   = warp >> 2;                        // 0..1 (64 state rows / 32 token rows)
  const int wn   = warp & 3;                         // 0..3 (4 x 16 = 64 V-cols)
  const int rc   = lane & 15;
  const int hl   = lane >> 4;
  const int lc   = 16 * wn + rc;                     // 0..63 (local V-col owned by this lane)

  // Load initial FP32 state S[h, :, j0..j0+63] into 32 VGPRs/thread (zero spills)
  float* const Sp = S + static_cast<size_t>(h) * Q4_GDN_GD * Q4_GDN_GD;
  yskn_hip::wmma_v8f s_reg[4];
  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int sr0 = 64 * wm + 16 * r + 8 * hl;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      s_reg[r][i] = Sp[static_cast<size_t>(sr0 + i) * Q4_GDN_GD + j0 + lc];
    }
  }

  for (int c = 0; c < n_chunks; ++c) {
    const int t0 = c * Q4_GDN_C;

    if (tid == 0) {
      float acc = 0.0f;
      #pragma unroll
      for (int i = 0; i < Q4_GDN_C; ++i) {
        acc = __fadd_rn(acc, g[static_cast<size_t>(t0 + i) * Q4_GDN_GV + h]);
        s_gam[i] = acc;
      }
    }
    __syncthreads();
    if (tid < Q4_GDN_C) {
      const float g_e = s_gam[Q4_GDN_C - 1];
      s_eg[tid] = expf(s_gam[tid]);
      s_dk[tid] = expf(__fsub_rn(g_e, s_gam[tid]));
    }

    // 1. Fused per-khalf W@S (for Delta) AND Q_tilde@S (for O) sharing 9.2 KiB sST_h[64][36]
    yskn_hip::wmma_v8f accW0 = yskn_hip::wmma_f_zero();
    yskn_hip::wmma_v8f accW1 = yskn_hip::wmma_f_zero();
    yskn_hip::wmma_v8f accO0 = yskn_hip::wmma_f_zero();
    yskn_hip::wmma_v8f accO1 = yskn_hip::wmma_f_zero();

    const __half* const W_base = wy_w_h + (static_cast<size_t>(c) * Q4_GDN_GV + h) * Q4_GDN_C * Q4_GDN_GD;
    #pragma unroll 1
    for (int khalf = 0; khalf < 2; ++khalf) {
      const int k_off = 64 * khalf;
      // Pack 64-K half of S directly from s_reg[0..3] (only the 4 warps with wm==khalf write)
      if (wm == khalf) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
          const int u_off = (16 * r + 8 * hl) >> 1;
          *reinterpret_cast<uint4*>(sST_h + lc * 36 + u_off) = make_uint4(
              gdn_f2_h2_hip(s_reg[r][0], s_reg[r][1]),
              gdn_f2_h2_hip(s_reg[r][2], s_reg[r][3]),
              gdn_f2_h2_hip(s_reg[r][4], s_reg[r][5]),
              gdn_f2_h2_hip(s_reg[r][6], s_reg[r][7]));
        }
      }
      // Load FP16 W half with direct 128-bit uint4 loads (2 loads/thr, 0 FP32->FP16 cvts)
      for (int idx = tid; idx < Q4_GDN_C * 8; idx += 256) {
        const int row  = idx >> 3;
        const int col8 = idx & 7;
        *reinterpret_cast<uint4*>(sTile_h + row * 36 + col8 * 4) =
            *reinterpret_cast<const uint4*>(W_base + row * Q4_GDN_GD + k_off + col8 * 8);
      }
      __syncthreads();
      const int st_base = lc * 36 + hl * 4;
      #pragma unroll
      for (int kk = 0; kk < 32; kk += 8) {
        const uint4 b  = *reinterpret_cast<const uint4*>(sST_h + st_base + kk);
        const uint4 a0 = *reinterpret_cast<const uint4*>(sTile_h + (32 * wm + rc) * 36 + kk + hl * 4);
        const uint4 a1 = *reinterpret_cast<const uint4*>(sTile_h + (32 * wm + 16 + rc) * 36 + kk + hl * 4);
        yskn_hip::wmma_16<true>(accW0, a0, b);
        yskn_hip::wmma_16<true>(accW1, a1, b);
      }
      __syncthreads();
      // Load Q_tilde half over sTile_h while sST_h stays intact
      for (int idx = tid; idx < Q4_GDN_C * 16; idx += 256) {
        const int row  = idx >> 4;
        const int col4 = idx & 15;
        const float eg = s_eg[row];
        const float4 qv = *reinterpret_cast<const float4*>(
            q + (static_cast<size_t>(t0 + row) * Q4_GDN_GK + kh) * Q4_GDN_GD + k_off + col4 * 4);
        *reinterpret_cast<uint2*>(sTile_h + row * 36 + col4 * 2) = make_uint2(
            gdn_f2_h2_hip(__fmul_rn(qv.x, eg), __fmul_rn(qv.y, eg)),
            gdn_f2_h2_hip(__fmul_rn(qv.z, eg), __fmul_rn(qv.w, eg)));
      }
      __syncthreads();
      #pragma unroll
      for (int kk = 0; kk < 32; kk += 8) {
        const uint4 b  = *reinterpret_cast<const uint4*>(sST_h + st_base + kk);
        const uint4 a0 = *reinterpret_cast<const uint4*>(sTile_h + (32 * wm + rc) * 36 + kk + hl * 4);
        const uint4 a1 = *reinterpret_cast<const uint4*>(sTile_h + (32 * wm + 16 + rc) * 36 + kk + hl * 4);
        yskn_hip::wmma_16<true>(accO0, a0, b);
        yskn_hip::wmma_16<true>(accO1, a1, b);
      }
      __syncthreads();
    }

    // 2. Delta = U - accW -> transposed FP16 sDT_h[64][36] (and load FP16 A -> sTile_h in parallel)
    {
      const float* const U_base = wy_u + (static_cast<size_t>(c) * Q4_GDN_GV + h) * Q4_GDN_C * Q4_GDN_GD;
      const int dr0 = 32 * wm + 8 * hl;
      const int dr1 = dr0 + 16;
      float d0[8], d1[8];
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        d0[i] = __fsub_rn(U_base[(dr0 + i) * Q4_GDN_GD + j0 + lc], accW0[i]);
        d1[i] = __fsub_rn(U_base[(dr1 + i) * Q4_GDN_GD + j0 + lc], accW1[i]);
      }
      *reinterpret_cast<uint4*>(sDT_h + lc * 36 + (dr0 >> 1)) = make_uint4(
          gdn_f2_h2_hip(d0[0], d0[1]), gdn_f2_h2_hip(d0[2], d0[3]),
          gdn_f2_h2_hip(d0[4], d0[5]), gdn_f2_h2_hip(d0[6], d0[7]));
      *reinterpret_cast<uint4*>(sDT_h + lc * 36 + (dr1 >> 1)) = make_uint4(
          gdn_f2_h2_hip(d1[0], d1[1]), gdn_f2_h2_hip(d1[2], d1[3]),
          gdn_f2_h2_hip(d1[4], d1[5]), gdn_f2_h2_hip(d1[6], d1[7]));
    }
    const __half* const A_base = wy_a_h + (static_cast<size_t>(c) * Q4_GDN_GV + h) * Q4_GDN_C * Q4_GDN_C;
    for (int idx = tid; idx < Q4_GDN_C * 8; idx += 256) {
      const int row  = idx >> 3;
      const int col8 = idx & 7;
      *reinterpret_cast<uint4*>(sTile_h + row * 36 + col8 * 4) =
          *reinterpret_cast<const uint4*>(A_base + row * Q4_GDN_C + col8 * 8);
    }
    __syncthreads();

    // 3. accO += A @ Delta -> write FP32 core
    {
      const int dt_base = lc * 36 + hl * 4;
      const int kk_end  = (wm == 0) ? 16 : 32;
      for (int kk = 0; kk < kk_end; kk += 8) {
        const uint4 b  = *reinterpret_cast<const uint4*>(sDT_h + dt_base + kk);
        const uint4 a0 = *reinterpret_cast<const uint4*>(sTile_h + (32 * wm + rc) * 36 + kk + hl * 4);
        const uint4 a1 = *reinterpret_cast<const uint4*>(sTile_h + (32 * wm + 16 + rc) * 36 + kk + hl * 4);
        yskn_hip::wmma_16<true>(accO0, a0, b);
        yskn_hip::wmma_16<true>(accO1, a1, b);
      }
      const int dr0 = 32 * wm + 8 * hl;
      const int dr1 = dr0 + 16;
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        core[(static_cast<size_t>(t0 + dr0 + i) * Q4_GDN_GV + h) * Q4_GDN_GD + j0 + lc] = accO0[i];
        core[(static_cast<size_t>(t0 + dr1 + i) * Q4_GDN_GV + h) * Q4_GDN_GD + j0 + lc] = accO1[i];
      }
    }
    __syncthreads();

    // 4. S = exp(gamma_end) * S + K_tilde^T @ Delta directly into FP32 s_reg[4]
    const float dec_end = s_eg[Q4_GDN_C - 1];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
      #pragma unroll
      for (int i = 0; i < 8; ++i) s_reg[r][i] = __fmul_rn(s_reg[r][i], dec_end);
    }

    for (int idx = tid; idx < 32 * 32; idx += 256) {
      const int t_pair = idx >> 5;
      const int d4     = (idx & 31) * 4;
      const int k_e    = 2 * t_pair;
      const int k_o    = k_e + 1;
      const float dk0  = s_dk[k_e];
      const float dk1  = s_dk[k_o];
      const float4 kv0 = *reinterpret_cast<const float4*>(
          k + (static_cast<size_t>(t0 + k_e) * Q4_GDN_GK + kh) * Q4_GDN_GD + d4);
      const float4 kv1 = *reinterpret_cast<const float4*>(
          k + (static_cast<size_t>(t0 + k_o) * Q4_GDN_GK + kh) * Q4_GDN_GD + d4);
      sKT_h[(d4 + 0) * 36 + t_pair] = gdn_f2_h2_hip(__fmul_rn(kv0.x, dk0), __fmul_rn(kv1.x, dk1));
      sKT_h[(d4 + 1) * 36 + t_pair] = gdn_f2_h2_hip(__fmul_rn(kv0.y, dk0), __fmul_rn(kv1.y, dk1));
      sKT_h[(d4 + 2) * 36 + t_pair] = gdn_f2_h2_hip(__fmul_rn(kv0.z, dk0), __fmul_rn(kv1.z, dk1));
      sKT_h[(d4 + 3) * 36 + t_pair] = gdn_f2_h2_hip(__fmul_rn(kv0.w, dk0), __fmul_rn(kv1.w, dk1));
    }
    __syncthreads();

    {
      const int dt_base = lc * 36 + hl * 4;
      #pragma unroll
      for (int kk = 0; kk < 32; kk += 8) {
        const uint4 b = *reinterpret_cast<const uint4*>(sDT_h + dt_base + kk);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
          const uint4 a = *reinterpret_cast<const uint4*>(sKT_h + (64 * wm + 16 * r + rc) * 36 + kk + hl * 4);
          yskn_hip::wmma_16<true>(s_reg[r], a, b);
        }
      }
    }
    __syncthreads();
  }

  // Write final FP32 state S back to global memory (100% coalesced)
  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int sr0 = 64 * wm + 16 * r + 8 * hl;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      Sp[static_cast<size_t>(sr0 + i) * Q4_GDN_GD + j0 + lc] = s_reg[r][i];
    }
  }
}
#else
__global__ void __launch_bounds__(256, 1)
k_q4_gdn_wy_stage1(
    const float* __restrict__ q,      // [T, 16, 128]
    const float* __restrict__ k,      // [T, 16, 128]
    const float* __restrict__ v,      // [T, 32, 128]
    const float* __restrict__ beta,   // [T, 32]
    const float* __restrict__ g,      // [T, 32]
    float* __restrict__ wy_w,         // [n_chunks, 32, 64, 128]
    float* __restrict__ wy_u,         // [n_chunks, 32, 64, 128]
    float* __restrict__ wy_a) {       // [n_chunks, 32, 64,  64]
#if Q4_HAS_SM80
  static_assert(Q4_GDN_S1_SMEM + 3 * Q4_GDN_C * sizeof(float) <= 101376,
                "Q4 GDN Stage 1 SMEM exceeds 99 KB");
  extern __shared__ __align__(16) float sm_s1[];
  __shared__ float s_g[Q4_GDN_C];
  __shared__ float s_gam[Q4_GDN_C];
  __shared__ float s_beta[Q4_GDN_C];

  float* const sBuf0 = sm_s1;                       // [64][136]
  float* const sT    = sBuf0 + Q4_GDN_C * 136;      // [64][68]
  float* const sBuf2 = sT    + Q4_GDN_C * 68;       // [64][136] (holds M[64][68] then Q[64][136])
  float* const sM    = sBuf2;                       // [64][68]

  const int h    = static_cast<int>(blockIdx.x);    // 0..31 (V head)
  const int c    = static_cast<int>(blockIdx.y);    // 0..n_chunks-1
  const int kh   = h >> 1;                          // 0..15 (QK head, 2:1 repeat)
  const int t0   = c * Q4_GDN_C;
  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gi   = lane >> 2; // 0..7
  const int tig  = lane & 3;  // 0..3

  // 0. Load g, beta, K[64][128]
  if (tid < Q4_GDN_C) {
    s_g[tid]    = g[static_cast<size_t>(t0 + tid) * Q4_GDN_GV + h];
    s_beta[tid] = beta[static_cast<size_t>(t0 + tid) * Q4_GDN_GV + h];
  }
  for (int idx = tid; idx < Q4_GDN_C * (Q4_GDN_GD / 4); idx += 256) {
    const int row  = idx >> 5;
    const int col4 = idx & 31;
    const float4 kv = *reinterpret_cast<const float4*>(
        k + (static_cast<size_t>(t0 + row) * Q4_GDN_GK + kh) * Q4_GDN_GD + col4 * 4);
    *reinterpret_cast<float4*>(sBuf0 + row * 136 + col4 * 4) = kv;
  }
  __syncthreads();

  if (tid == 0) {
    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < Q4_GDN_C; ++i) {
      acc = __fadd_rn(acc, s_g[i]);
      s_gam[i] = acc;
    }
  }
  __syncthreads();

  // 1. M = tril_strict(beta_i * exp(gamma_i - gamma_j) * (K @ K^T)) -> sM[64][68]
  const int wm = warp >> 1; // 0..3
  const int wn = warp & 1;  // 0..1
  const int r0 = 16 * wm;
  const int c0 = 32 * wn;
  {
    float acc[4][4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;

    if (r0 + 15 > c0) {
      #pragma unroll 1
      for (int kk = 0; kk < Q4_GDN_GD; kk += 8) {
        const unsigned a[4] = {
            gdn_f2tf32(sBuf0[(r0 + gi)     * 136 + kk + tig]),
            gdn_f2tf32(sBuf0[(r0 + gi + 8) * 136 + kk + tig]),
            gdn_f2tf32(sBuf0[(r0 + gi)     * 136 + kk + tig + 4]),
            gdn_f2tf32(sBuf0[(r0 + gi + 8) * 136 + kk + tig + 4])};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int kc = c0 + 8 * j + gi;
          const unsigned b0 = gdn_f2tf32(sBuf0[kc * 136 + kk + tig]);
          const unsigned b1 = gdn_f2tf32(sBuf0[kc * 136 + kk + tig + 4]);
          gdn_mma_tf32(acc[j], a, b0, b1);
        }
      }
    }

    const int ri0 = r0 + gi;
    const int ri1 = ri0 + 8;
    const float bi0 = s_beta[ri0], gi0 = s_gam[ri0];
    const float bi1 = s_beta[ri1], gi1 = s_gam[ri1];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int cj0 = c0 + 8 * j + 2 * tig;
      const int cj1 = cj0 + 1;
      const float gj0 = s_gam[cj0];
      const float gj1 = s_gam[cj1];
      sM[ri0 * 68 + cj0] = (ri0 > cj0) ? __fmul_rn(__fmul_rn(bi0, expf(__fsub_rn(gi0, gj0))), acc[j][0]) : 0.0f;
      sM[ri0 * 68 + cj1] = (ri0 > cj1) ? __fmul_rn(__fmul_rn(bi0, expf(__fsub_rn(gi0, gj1))), acc[j][1]) : 0.0f;
      sM[ri1 * 68 + cj0] = (ri1 > cj0) ? __fmul_rn(__fmul_rn(bi1, expf(__fsub_rn(gi1, gj0))), acc[j][2]) : 0.0f;
      sM[ri1 * 68 + cj1] = (ri1 > cj1) ? __fmul_rn(__fmul_rn(bi1, expf(__fsub_rn(gi1, gj1))), acc[j][3]) : 0.0f;
    }
  }
  __syncthreads();

  // 2. Exact FP32 Forward Substitution: T = (I + M)^{-1} -> sT[64][68]
  {
    const int j   = tid >> 2;
    const int sub = tid & 3;
    float tc[16];
    #pragma unroll
    for (int m = 0; m < 16; ++m) tc[m] = 0.0f;
    #pragma unroll
    for (int m = 0; m < 16; ++m) {
      const int row = 4 * m + sub;
      sT[row * 68 + j] = (row == j) ? 1.0f : 0.0f;
    }
    if ((j & 3) == sub) {
      const int jm = j >> 2;
      #pragma unroll
      for (int m = 0; m < 16; ++m) {
        if (m == jm) tc[m] = 1.0f;
      }
    }

    const int i_start = (j & ~7) + 1;
    for (int i = i_start; i < Q4_GDN_C; ++i) {
      float sum = 0.0f;
      const float* const m_row = sM + i * 68;
      if (i > j) {
        #pragma unroll
        for (int m = 0; m < 16; ++m) {
          const int kk = 4 * m + sub;
          if (kk >= j && kk < i) sum = __fmaf_rn(m_row[kk], tc[m], sum);
        }
      }
      sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, 1));
      sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, 2));
      if (i > j && (i & 3) == sub) {
        const float val = -sum;
        const int im = i >> 2;
        #pragma unroll
        for (int m = 0; m < 16; ++m) {
          if (m == im) tc[m] = val;
        }
        sT[i * 68 + j] = val;
      }
    }
  }
  __syncthreads();

  // 3. Load Q[64][128] into sBuf2[64][136] & compute A = tril_incl(exp(g_i - g_j) * Q @ K^T) -> wy_a
  for (int idx = tid; idx < Q4_GDN_C * (Q4_GDN_GD / 4); idx += 256) {
    const int row  = idx >> 5;
    const int col4 = idx & 31;
    const float4 qv = *reinterpret_cast<const float4*>(
        q + (static_cast<size_t>(t0 + row) * Q4_GDN_GK + kh) * Q4_GDN_GD + col4 * 4);
    *reinterpret_cast<float4*>(sBuf2 + row * 136 + col4 * 4) = qv;
  }
  __syncthreads();

  {
    float acc[4][4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;

    if (r0 + 15 >= c0) {
      #pragma unroll 1
      for (int kk = 0; kk < Q4_GDN_GD; kk += 8) {
        const unsigned a[4] = {
            gdn_f2tf32(sBuf2[(r0 + gi)     * 136 + kk + tig]),
            gdn_f2tf32(sBuf2[(r0 + gi + 8) * 136 + kk + tig]),
            gdn_f2tf32(sBuf2[(r0 + gi)     * 136 + kk + tig + 4]),
            gdn_f2tf32(sBuf2[(r0 + gi + 8) * 136 + kk + tig + 4])};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int kc = c0 + 8 * j + gi;
          const unsigned b0 = gdn_f2tf32(sBuf0[kc * 136 + kk + tig]);
          const unsigned b1 = gdn_f2tf32(sBuf0[kc * 136 + kk + tig + 4]);
          gdn_mma_tf32(acc[j], a, b0, b1);
        }
      }
    }

    float* const dst_a = wy_a + (static_cast<size_t>(c) * Q4_GDN_GV + h) * Q4_GDN_C * Q4_GDN_C;
    const int ri0 = r0 + gi;
    const int ri1 = ri0 + 8;
    const float gi0 = s_gam[ri0];
    const float gi1 = s_gam[ri1];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int cj0 = c0 + 8 * j + 2 * tig;
      const int cj1 = cj0 + 1;
      const float gj0 = s_gam[cj0];
      const float gj1 = s_gam[cj1];
      const float v00 = (ri0 >= cj0) ? __fmul_rn(expf(__fsub_rn(gi0, gj0)), acc[j][0]) : 0.0f;
      const float v01 = (ri0 >= cj1) ? __fmul_rn(expf(__fsub_rn(gi0, gj1)), acc[j][1]) : 0.0f;
      const float v10 = (ri1 >= cj0) ? __fmul_rn(expf(__fsub_rn(gi1, gj0)), acc[j][2]) : 0.0f;
      const float v11 = (ri1 >= cj1) ? __fmul_rn(expf(__fsub_rn(gi1, gj1)), acc[j][3]) : 0.0f;
      *reinterpret_cast<float2*>(dst_a + ri0 * Q4_GDN_C + cj0) = make_float2(v00, v01);
      *reinterpret_cast<float2*>(dst_a + ri1 * Q4_GDN_C + cj0) = make_float2(v10, v11);
    }
  }
  __syncthreads();

  // 4. Scale K in-place by beta_i * exp(gamma_i), compute W = T @ K_scaled -> wy_w
  for (int idx = tid; idx < Q4_GDN_C * (Q4_GDN_GD / 4); idx += 256) {
    const int row  = idx >> 5;
    const int col4 = idx & 31;
    const float sc = __fmul_rn(s_beta[row], expf(s_gam[row]));
    float4 kv = *reinterpret_cast<const float4*>(sBuf0 + row * 136 + col4 * 4);
    kv.x = __fmul_rn(kv.x, sc); kv.y = __fmul_rn(kv.y, sc);
    kv.z = __fmul_rn(kv.z, sc); kv.w = __fmul_rn(kv.w, sc);
    *reinterpret_cast<float4*>(sBuf0 + row * 136 + col4 * 4) = kv;
  }
  __syncthreads();

  auto gemm_T_mul = [&](float* dst_mat) {
    const int k_end = r0 + 16;
    const int c_base = 64 * wn;
    #pragma unroll
    for (int ch = 0; ch < 2; ++ch) {
      const int cc0 = c_base + 32 * ch;
      float acc[4][4];
      #pragma unroll
      for (int j = 0; j < 4; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
      #pragma unroll 1
      for (int kk = 0; kk < k_end; kk += 8) {
        const unsigned a[4] = {
            gdn_f2tf32(sT[(r0 + gi)     * 68 + kk + tig]),
            gdn_f2tf32(sT[(r0 + gi + 8) * 68 + kk + tig]),
            gdn_f2tf32(sT[(r0 + gi)     * 68 + kk + tig + 4]),
            gdn_f2tf32(sT[(r0 + gi + 8) * 68 + kk + tig + 4])};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int col = cc0 + 8 * j + gi;
          const unsigned b0 = gdn_f2tf32(sBuf0[(kk + tig)     * 136 + col]);
          const unsigned b1 = gdn_f2tf32(sBuf0[(kk + tig + 4) * 136 + col]);
          gdn_mma_tf32(acc[j], a, b0, b1);
        }
      }
      const int ri0 = r0 + gi;
      const int ri1 = ri0 + 8;
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int cj = cc0 + 8 * j + 2 * tig;
        *reinterpret_cast<float2*>(dst_mat + ri0 * Q4_GDN_GD + cj) = make_float2(acc[j][0], acc[j][1]);
        *reinterpret_cast<float2*>(dst_mat + ri1 * Q4_GDN_GD + cj) = make_float2(acc[j][2], acc[j][3]);
      }
    }
  };

  gemm_T_mul(wy_w + (static_cast<size_t>(c) * Q4_GDN_GV + h) * Q4_GDN_C * Q4_GDN_GD);
  __syncthreads();

  // 5. Load beta * V into sBuf0[64][136], compute U = T @ (beta * V) -> wy_u
  for (int idx = tid; idx < Q4_GDN_C * (Q4_GDN_GD / 4); idx += 256) {
    const int row  = idx >> 5;
    const int col4 = idx & 31;
    const float b  = s_beta[row];
    float4 vv = *reinterpret_cast<const float4*>(
        v + (static_cast<size_t>(t0 + row) * Q4_GDN_GV + h) * Q4_GDN_GD + col4 * 4);
    vv.x = __fmul_rn(vv.x, b); vv.y = __fmul_rn(vv.y, b);
    vv.z = __fmul_rn(vv.z, b); vv.w = __fmul_rn(vv.w, b);
    *reinterpret_cast<float4*>(sBuf0 + row * 136 + col4 * 4) = vv;
  }
  __syncthreads();

  gemm_T_mul(wy_u + (static_cast<size_t>(c) * Q4_GDN_GV + h) * Q4_GDN_C * Q4_GDN_GD);
#else
  (void)q; (void)k; (void)v; (void)beta; (void)g; (void)wy_w; (void)wy_u; (void)wy_a;
#endif
}

// ============================================================================
// Stage 2: Single-Wave 128-CTA Chunkwise-64 State Recurrence & Output
//   Grid: (32 V-heads, 4 V-col splits of 32) = 128 CTAs, 128 thr, 47.25 KB SMEM
//   2 CTAs/SM -> ALL 128 CTAs run concurrently in 1 wave on RTX 5090!
// ============================================================================
__global__ void __launch_bounds__(128, 2)
k_q4_gdn_wy_stage2(
    const float* __restrict__ q,      // [T, 16, 128]
    const float* __restrict__ k,      // [T, 16, 128]
    const float* __restrict__ g,      // [T, 32]
    const float* __restrict__ wy_w,   // [n_chunks, 32, 64, 128]
    const float* __restrict__ wy_u,   // [n_chunks, 32, 64, 128]
    const float* __restrict__ wy_a,   // [n_chunks, 32, 64,  64]
    float* __restrict__ S,            // [32, 128, 128]
    float* __restrict__ core,         // [T, 32, 128]
    int n_chunks) {
#if Q4_HAS_SM80
  static_assert(Q4_GDN_S2_SMEM <= 50688, "Q4 GDN Stage 2 SMEM exceeds 2-CTA/SM 49.5 KB budget");
  extern __shared__ __align__(16) float sm_s2[];

  float* const sD    = sm_s2;                        // [64][40]  = 10,240 B
  float* const sS    = sD + Q4_GDN_C * 40;           // [128][40] = 20,480 B
  float* const sTile = sS + Q4_GDN_GD * 40;          // [64][68]  = 17,408 B
  float* const s_gam = sTile + Q4_GDN_C * 68;        // [64]      =    256 B
  float* const sKT   = sS;                           // [128][68] = 34,816 B (aliases sS + sTile)

  const int h    = static_cast<int>(blockIdx.x);     // 0..31
  const int j0   = static_cast<int>(blockIdx.y) * 32;
  const int kh   = h >> 1;                           // 0..15
  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm   = warp >> 1; // 0..1
  const int wn   = warp & 1;  // 0..1
  const int gi   = lane >> 2; // 0..7
  const int tig  = lane & 3;  // 0..3

  // Load initial state S[h, :, j0..j0+31] into FP32 registers (32 regs/thread in m16n8 layout)
  float* const Sp = S + static_cast<size_t>(h) * Q4_GDN_GD * Q4_GDN_GD;
  float s_reg[4][2][4];
  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int sr0 = 64 * wm + 16 * r + gi;
    const int sr1 = sr0 + 8;
    #pragma unroll
    for (int qi = 0; qi < 2; ++qi) {
      const int sc = j0 + 16 * wn + 8 * qi + 2 * tig;
      const float2 v0 = *reinterpret_cast<const float2*>(Sp + static_cast<size_t>(sr0) * Q4_GDN_GD + sc);
      const float2 v1 = *reinterpret_cast<const float2*>(Sp + static_cast<size_t>(sr1) * Q4_GDN_GD + sc);
      s_reg[r][qi][0] = v0.x; s_reg[r][qi][1] = v0.y;
      s_reg[r][qi][2] = v1.x; s_reg[r][qi][3] = v1.y;
    }
  }

  for (int c = 0; c < n_chunks; ++c) {
    const int t0 = c * Q4_GDN_C;

    // 1. Store s_reg -> sS[128][40] & compute cumulative log-decay s_gam[0..63]
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int sr0 = 64 * wm + 16 * r + gi;
      const int sr1 = sr0 + 8;
      #pragma unroll
      for (int qi = 0; qi < 2; ++qi) {
        const int sc = 16 * wn + 8 * qi + 2 * tig;
        *reinterpret_cast<float2*>(sS + sr0 * 40 + sc) = make_float2(s_reg[r][qi][0], s_reg[r][qi][1]);
        *reinterpret_cast<float2*>(sS + sr1 * 40 + sc) = make_float2(s_reg[r][qi][2], s_reg[r][qi][3]);
      }
    }
    if (tid == 0) {
      float acc = 0.0f;
      #pragma unroll
      for (int i = 0; i < Q4_GDN_C; ++i) {
        acc = __fadd_rn(acc, g[static_cast<size_t>(t0 + i) * Q4_GDN_GV + h]);
        s_gam[i] = acc;
      }
    }
    __syncthreads();
    if (tid < Q4_GDN_C) {
      const float g_e = s_gam[Q4_GDN_C - 1];
      s_eg[tid] = expf(s_gam[tid]);
      s_dk[tid] = expf(__fsub_rn(g_e, s_gam[tid]));
    }

    // 2. Delta = U - W @ S -> sD[64][40]
    float acc[2][2][4];
    #pragma unroll
    for (int m = 0; m < 2; ++m)
      #pragma unroll
      for (int qi = 0; qi < 2; ++qi)
        acc[m][qi][0] = acc[m][qi][1] = acc[m][qi][2] = acc[m][qi][3] = 0.0f;

    const float* const W_base = wy_w + (static_cast<size_t>(c) * Q4_GDN_GV + h) * Q4_GDN_C * Q4_GDN_GD;
    #pragma unroll 1
    for (int khalf = 0; khalf < 2; ++khalf) {
      const int k_off = 64 * khalf;
      for (int idx = tid; idx < Q4_GDN_C * 16; idx += 128) {
        const int row  = idx >> 4;
        const int col4 = idx & 15;
        const float4 wv = *reinterpret_cast<const float4*>(W_base + row * Q4_GDN_GD + k_off + col4 * 4);
        *reinterpret_cast<float4*>(sTile + row * 68 + col4 * 4) = wv;
      }
      __syncthreads();
      #pragma unroll
      for (int kk = 0; kk < 64; kk += 8) {
        unsigned b0[2], b1[2];
        #pragma unroll
        for (int qi = 0; qi < 2; ++qi) {
          const int col = 16 * wn + 8 * qi + gi;
          b0[qi] = gdn_f2tf32(sS[(k_off + kk + tig)     * 40 + col]);
          b1[qi] = gdn_f2tf32(sS[(k_off + kk + tig + 4) * 40 + col]);
        }
        #pragma unroll
        for (int m = 0; m < 2; ++m) {
          const int dr = 32 * wm + 16 * m + gi;
          const unsigned a[4] = {
              gdn_f2tf32(sTile[dr       * 68 + kk + tig]),
              gdn_f2tf32(sTile[(dr + 8) * 68 + kk + tig]),
              gdn_f2tf32(sTile[dr       * 68 + kk + tig + 4]),
              gdn_f2tf32(sTile[(dr + 8) * 68 + kk + tig + 4])};
          gdn_mma_tf32(acc[m][0], a, b0[0], b1[0]);
          gdn_mma_tf32(acc[m][1], a, b0[1], b1[1]);
        }
      }
      __syncthreads();
    }

    const float* const U_base = wy_u + (static_cast<size_t>(c) * Q4_GDN_GV + h) * Q4_GDN_C * Q4_GDN_GD;
    #pragma unroll
    for (int m = 0; m < 2; ++m) {
      const int dr0 = 32 * wm + 16 * m + gi;
      const int dr1 = dr0 + 8;
      #pragma unroll
      for (int qi = 0; qi < 2; ++qi) {
        const int lc = 16 * wn + 8 * qi + 2 * tig;
        const float2 u0 = *reinterpret_cast<const float2*>(U_base + dr0 * Q4_GDN_GD + j0 + lc);
        const float2 u1 = *reinterpret_cast<const float2*>(U_base + dr1 * Q4_GDN_GD + j0 + lc);
        *reinterpret_cast<float2*>(sD + dr0 * 40 + lc) =
            make_float2(__fsub_rn(u0.x, acc[m][qi][0]), __fsub_rn(u0.y, acc[m][qi][1]));
        *reinterpret_cast<float2*>(sD + dr1 * 40 + lc) =
            make_float2(__fsub_rn(u1.x, acc[m][qi][2]), __fsub_rn(u1.y, acc[m][qi][3]));
      }
    }
    __syncthreads();

    // 3. O = Q_tilde @ S + A @ Delta -> write FP32 O to core
    #pragma unroll
    for (int m = 0; m < 2; ++m)
      #pragma unroll
      for (int qi = 0; qi < 2; ++qi)
        acc[m][qi][0] = acc[m][qi][1] = acc[m][qi][2] = acc[m][qi][3] = 0.0f;

    // 3a. Q_tilde @ S
    #pragma unroll 1
    for (int khalf = 0; khalf < 2; ++khalf) {
      const int k_off = 64 * khalf;
      for (int idx = tid; idx < Q4_GDN_C * 16; idx += 128) {
        const int row  = idx >> 4;
        const int col4 = idx & 15;
        const float eg = expf(s_gam[row]);
        float4 qv = *reinterpret_cast<const float4*>(
            q + (static_cast<size_t>(t0 + row) * Q4_GDN_GK + kh) * Q4_GDN_GD + k_off + col4 * 4);
        qv.x = __fmul_rn(qv.x, eg); qv.y = __fmul_rn(qv.y, eg);
        qv.z = __fmul_rn(qv.z, eg); qv.w = __fmul_rn(qv.w, eg);
        *reinterpret_cast<float4*>(sTile + row * 68 + col4 * 4) = qv;
      }
      __syncthreads();
      #pragma unroll
      for (int kk = 0; kk < 64; kk += 8) {
        unsigned b0[2], b1[2];
        #pragma unroll
        for (int qi = 0; qi < 2; ++qi) {
          const int col = 16 * wn + 8 * qi + gi;
          b0[qi] = gdn_f2tf32(sS[(k_off + kk + tig)     * 40 + col]);
          b1[qi] = gdn_f2tf32(sS[(k_off + kk + tig + 4) * 40 + col]);
        }
        #pragma unroll
        for (int m = 0; m < 2; ++m) {
          const int dr = 32 * wm + 16 * m + gi;
          const unsigned a[4] = {
              gdn_f2tf32(sTile[dr       * 68 + kk + tig]),
              gdn_f2tf32(sTile[(dr + 8) * 68 + kk + tig]),
              gdn_f2tf32(sTile[dr       * 68 + kk + tig + 4]),
              gdn_f2tf32(sTile[(dr + 8) * 68 + kk + tig + 4])};
          gdn_mma_tf32(acc[m][0], a, b0[0], b1[0]);
          gdn_mma_tf32(acc[m][1], a, b0[1], b1[1]);
        }
      }
      __syncthreads();
    }

    // 3b. + A @ Delta
    const float* const A_base = wy_a + (static_cast<size_t>(c) * Q4_GDN_GV + h) * Q4_GDN_C * Q4_GDN_C;
    for (int idx = tid; idx < Q4_GDN_C * 16; idx += 128) {
      const int row  = idx >> 4;
      const int col4 = idx & 15;
      const float4 av = *reinterpret_cast<const float4*>(A_base + row * Q4_GDN_C + col4 * 4);
      *reinterpret_cast<float4*>(sTile + row * 68 + col4 * 4) = av;
    }
    __syncthreads();

    #pragma unroll
    for (int kk = 0; kk < Q4_GDN_C; kk += 8) {
      unsigned b0[2], b1[2];
      #pragma unroll
      for (int qi = 0; qi < 2; ++qi) {
        const int col = 16 * wn + 8 * qi + gi;
        b0[qi] = gdn_f2tf32(sD[(kk + tig)     * 40 + col]);
        b1[qi] = gdn_f2tf32(sD[(kk + tig + 4) * 40 + col]);
      }
      #pragma unroll
      for (int m = 0; m < 2; ++m) {
        const int dr = 32 * wm + 16 * m + gi;
        const unsigned a[4] = {
            gdn_f2tf32(sTile[dr       * 68 + kk + tig]),
            gdn_f2tf32(sTile[(dr + 8) * 68 + kk + tig]),
            gdn_f2tf32(sTile[dr       * 68 + kk + tig + 4]),
            gdn_f2tf32(sTile[(dr + 8) * 68 + kk + tig + 4])};
        gdn_mma_tf32(acc[m][0], a, b0[0], b1[0]);
        gdn_mma_tf32(acc[m][1], a, b0[1], b1[1]);
      }
    }

    // Write exact FP32 O to core (matching q4_gdn.cu FP32 core!)
    #pragma unroll
    for (int m = 0; m < 2; ++m) {
      const int dr0 = 32 * wm + 16 * m + gi;
      const int dr1 = dr0 + 8;
      float* const out0 = core + (static_cast<size_t>(t0 + dr0) * Q4_GDN_GV + h) * Q4_GDN_GD + j0;
      float* const out1 = core + (static_cast<size_t>(t0 + dr1) * Q4_GDN_GV + h) * Q4_GDN_GD + j0;
      #pragma unroll
      for (int qi = 0; qi < 2; ++qi) {
        const int lc = 16 * wn + 8 * qi + 2 * tig;
        *reinterpret_cast<float2*>(out0 + lc) = make_float2(acc[m][qi][0], acc[m][qi][1]);
        *reinterpret_cast<float2*>(out1 + lc) = make_float2(acc[m][qi][2], acc[m][qi][3]);
      }
    }
    __syncthreads();

    // 4. S = exp(gamma_end) * S + K_tilde^T @ Delta directly into s_reg[4][2][4]
    const float g_end   = s_gam[Q4_GDN_C - 1];
    const float dec_end = expf(g_end);
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
      #pragma unroll
      for (int qi = 0; qi < 2; ++qi) {
        s_reg[r][qi][0] = __fmul_rn(s_reg[r][qi][0], dec_end);
        s_reg[r][qi][1] = __fmul_rn(s_reg[r][qi][1], dec_end);
        s_reg[r][qi][2] = __fmul_rn(s_reg[r][qi][2], dec_end);
        s_reg[r][qi][3] = __fmul_rn(s_reg[r][qi][3], dec_end);
      }
    }

    for (int idx = tid; idx < Q4_GDN_C * (Q4_GDN_GD / 4); idx += 128) {
      const int k_tok = idx >> 5;
      const int d4    = (idx & 31) * 4;
      const float dk  = expf(__fsub_rn(g_end, s_gam[k_tok]));
      const float4 kv = *reinterpret_cast<const float4*>(
          k + (static_cast<size_t>(t0 + k_tok) * Q4_GDN_GK + kh) * Q4_GDN_GD + d4);
      sKT[(d4 + 0) * 68 + k_tok] = __fmul_rn(kv.x, dk);
      sKT[(d4 + 1) * 68 + k_tok] = __fmul_rn(kv.y, dk);
      sKT[(d4 + 2) * 68 + k_tok] = __fmul_rn(kv.z, dk);
      sKT[(d4 + 3) * 68 + k_tok] = __fmul_rn(kv.w, dk);
    }
    __syncthreads();

    #pragma unroll
    for (int kk = 0; kk < Q4_GDN_C; kk += 8) {
      unsigned b0[2], b1[2];
      #pragma unroll
      for (int qi = 0; qi < 2; ++qi) {
        const int col = 16 * wn + 8 * qi + gi;
        b0[qi] = gdn_f2tf32(sD[(kk + tig)     * 40 + col]);
        b1[qi] = gdn_f2tf32(sD[(kk + tig + 4) * 40 + col]);
      }
      #pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int dr = 64 * wm + 16 * r + gi;
        const unsigned a[4] = {
            gdn_f2tf32(sKT[dr       * 68 + kk + tig]),
            gdn_f2tf32(sKT[(dr + 8) * 68 + kk + tig]),
            gdn_f2tf32(sKT[dr       * 68 + kk + tig + 4]),
            gdn_f2tf32(sKT[(dr + 8) * 68 + kk + tig + 4])};
        gdn_mma_tf32(s_reg[r][0], a, b0[0], b1[0]);
        gdn_mma_tf32(s_reg[r][1], a, b0[1], b1[1]);
      }
    }
    __syncthreads();
  }

  // Write final FP32 state S back to global memory
  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int sr0 = 64 * wm + 16 * r + gi;
    const int sr1 = sr0 + 8;
    #pragma unroll
    for (int qi = 0; qi < 2; ++qi) {
      const int sc = j0 + 16 * wn + 8 * qi + 2 * tig;
      *reinterpret_cast<float2*>(Sp + static_cast<size_t>(sr0) * Q4_GDN_GD + sc) =
          make_float2(s_reg[r][qi][0], s_reg[r][qi][1]);
      *reinterpret_cast<float2*>(Sp + static_cast<size_t>(sr1) * Q4_GDN_GD + sc) =
          make_float2(s_reg[r][qi][2], s_reg[r][qi][3]);
    }
  }
#else
  (void)q; (void)k; (void)g; (void)wy_w; (void)wy_u; (void)wy_a; (void)S; (void)core; (void)n_chunks;
#endif
}
#endif

// ============================================================================
// Portable <= 44 KiB LDS FP16-WMMA Chunkwise-64 WY Prefill
//   Targets NVIDIA Volta V100 (sm_70 HMMA.884, 48 KiB default SMEM without opt-in)
//   and AMD RDNA 3/4 (gfx11/gfx12 Wave32 WMMA, 64 KiB LDS), plus virtual-silicon sims.
//   Preserves exact FP32 forward-substitution T = (I+M)^{-1}, exact FP32 state S,
//   and dynamic tile scaling to avoid FP16 overflow/underflow.
// ============================================================================
__global__ void __launch_bounds__(256)
k_q4_gdn_wy_stage1_wmma(
    const float* __restrict__ q,      // [T, 16, 128]
    const float* __restrict__ k,      // [T, 16, 128]
    const float* __restrict__ v,      // [T, 32, 128]
    const float* __restrict__ beta,   // [T, 32]
    const float* __restrict__ g,      // [T, 32]
    float* __restrict__ wy_w,         // [n_chunks, 32, 64, 128]
    float* __restrict__ wy_u,         // [n_chunks, 32, 64, 128]
    float* __restrict__ wy_a) {       // [n_chunks, 32, 64,  64]
  namespace wmma = nvcuda::wmma;
  struct S1WmmaSm {
    __align__(16) __half buf0[Q4_GDN_C * 136];    // 17,408 B: K_h, then K_scaled_h, then (beta*V)_h (ld=136)
    __align__(16) __half T_h[Q4_GDN_C * 72];      //  9,216 B: T in FP16 (ld=72)
    union {
      __align__(16) float  f32[Q4_GDN_C * 68];    // 17,408 B: M_f32 / A_f32 / W,U half-tile staging (ld=68)
      __align__(16) __half q_h[Q4_GDN_C * 136];   // 17,408 B: Q_h (ld=136)
    } buf2;
    __align__(16) float g[Q4_GDN_C];              //    256 B
    __align__(16) float gam[Q4_GDN_C];            //    256 B
    __align__(16) float beta[Q4_GDN_C];           //    256 B
    __align__(16) float red[8];                   //     32 B
  };
  static_assert(sizeof(S1WmmaSm) <= 45056, "Q4 GDN Stage 1 WMMA LDS exceeds 44 KiB budget");
  __shared__ S1WmmaSm sm;

  const int h    = static_cast<int>(blockIdx.x);  // 0..31 (V head)
  const int c    = static_cast<int>(blockIdx.y);  // 0..n_chunks-1
  const int kh   = h >> 1;                        // 0..15 (QK head)
  const int t0   = c * Q4_GDN_C;
  const int tid  = threadIdx.x;
  const int warp = tid >> 5;                      // 0..7
  const int lane = tid & 31;
  const int wm   = warp >> 1;                     // 0..3
  const int wn   = warp & 1;                      // 0..1
  const int r0   = 16 * wm;
  const int c0   = 32 * wn;

  // 0. Load g, beta, and K[64][128] into FP16 sm.buf0
  if (tid < Q4_GDN_C) {
    sm.g[tid]    = g[static_cast<size_t>(t0 + tid) * Q4_GDN_GV + h];
    sm.beta[tid] = beta[static_cast<size_t>(t0 + tid) * Q4_GDN_GV + h];
  }
  for (int idx = tid; idx < Q4_GDN_C * (Q4_GDN_GD / 4); idx += 256) {
    const int row  = idx >> 5;
    const int col  = (idx & 31) * 4;
    const float4 kv = *reinterpret_cast<const float4*>(
        k + (static_cast<size_t>(t0 + row) * Q4_GDN_GK + kh) * Q4_GDN_GD + col);
    __half* dst = sm.buf0 + row * 136 + col;
    dst[0] = gdn_f32_to_h16(kv.x);
    dst[1] = gdn_f32_to_h16(kv.y);
    dst[2] = gdn_f32_to_h16(kv.z);
    dst[3] = gdn_f32_to_h16(kv.w);
  }
  __syncthreads();

  if (tid == 0) {
    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < Q4_GDN_C; ++i) {
      acc += sm.g[i];
      sm.gam[i] = acc;
    }
  }
  __syncthreads();

  // 1. M = tril_strict(beta_i * exp(gamma_i - gamma_j) * (K @ K^T)) -> sm.buf2.f32[64][68]
  {
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2];
    wmma::fill_fragment(acc[0], 0.0f);
    wmma::fill_fragment(acc[1], 0.0f);
    if (r0 + 15 > c0) {
      #pragma unroll 1
      for (int kk = 0; kk < Q4_GDN_GD; kk += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb0;
        wmma::load_matrix_sync(fa, sm.buf0 + r0 * 136 + kk, 136);
        wmma::load_matrix_sync(fb0, sm.buf0 + (c0 + 0) * 136 + kk, 136);
        wmma::mma_sync(acc[0], fa, fb0, acc[0]);
        if (r0 + 15 > c0 + 16) {
          wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb1;
          wmma::load_matrix_sync(fb1, sm.buf0 + (c0 + 16) * 136 + kk, 136);
          wmma::mma_sync(acc[1], fa, fb1, acc[1]);
        }
      }
    }
    wmma::store_matrix_sync(sm.buf2.f32 + r0 * 68 + c0 + 0,  acc[0], 68, wmma::mem_row_major);
    wmma::store_matrix_sync(sm.buf2.f32 + r0 * 68 + c0 + 16, acc[1], 68, wmma::mem_row_major);
  }
  __syncthreads();

  for (int idx = tid; idx < Q4_GDN_C * Q4_GDN_C; idx += 256) {
    const int ri = idx >> 6;
    const int cj = idx & 63;
    const float val = sm.buf2.f32[ri * 68 + cj];
    sm.buf2.f32[ri * 68 + cj] = (ri > cj) ? (sm.beta[ri] * expf(sm.gam[ri] - sm.gam[cj]) * val) : 0.0f;
  }
  __syncthreads();

  // 2. Exact FP32 Forward Substitution T = (I + M)^{-1} in registers -> dynamically scaled FP16 sm.T_h[64][72]
  float t_scale = 1.0f;
  {
    const int j   = tid >> 2;
    const int sub = tid & 3;
    float tc[16];
    #pragma unroll
    for (int m = 0; m < 16; ++m) tc[m] = 0.0f;
    if ((j & 3) == sub) {
      const int jm = j >> 2;
      #pragma unroll
      for (int m = 0; m < 16; ++m) {
        if (m == jm) tc[m] = 1.0f;
      }
    }

    const int i_start = (j & ~7) + 1;
    for (int i = i_start; i < Q4_GDN_C; ++i) {
      float sum = 0.0f;
      const float* const m_row = sm.buf2.f32 + i * 68;
      if (i > j) {
        #pragma unroll
        for (int m = 0; m < 16; ++m) {
          const int kk = 4 * m + sub;
          if (kk >= j && kk < i) sum = fmaf(m_row[kk], tc[m], sum);
        }
      }
      sum += __shfl_xor_sync(0xffffffffu, sum, 1);
      sum += __shfl_xor_sync(0xffffffffu, sum, 2);
      if (i > j && (i & 3) == sub) {
        const float val = -sum;
        const int im = i >> 2;
        #pragma unroll
        for (int m = 0; m < 16; ++m) {
          if (m == im) tc[m] = val;
        }
      }
    }

    float tmax = 0.0f;
    #pragma unroll
    for (int m = 0; m < 16; ++m) tmax = fmaxf(tmax, fabsf(tc[m]));
    tmax = q4_warp_max(tmax);
    if (lane == 0) sm.red[warp] = tmax;
    __syncthreads();
    float gmax = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) gmax = fmaxf(gmax, sm.red[w]);
    t_scale = (gmax > 1024.0f && gmax < 3.4e38f) ? (gmax * (1.0f / 1024.0f)) : 1.0f;
    const float t_inv = 1.0f / t_scale;

    #pragma unroll
    for (int m = 0; m < 16; ++m) {
      sm.T_h[(4 * m + sub) * 72 + j] = gdn_f32_to_h16(tc[m] * t_inv);
    }
  }
  __syncthreads();

  // 3. Load Q * 16 into sm.buf2.q_h[64][136], compute A = tril_incl(exp(g_i - g_j) * Q @ K^T) -> wy_a
  for (int idx = tid; idx < Q4_GDN_C * (Q4_GDN_GD / 4); idx += 256) {
    const int row = idx >> 5;
    const int col = (idx & 31) * 4;
    const float4 qv = *reinterpret_cast<const float4*>(
        q + (static_cast<size_t>(t0 + row) * Q4_GDN_GK + kh) * Q4_GDN_GD + col);
    __half* dst = sm.buf2.q_h + row * 136 + col;
    dst[0] = gdn_f32_to_h16(qv.x * 16.0f);
    dst[1] = gdn_f32_to_h16(qv.y * 16.0f);
    dst[2] = gdn_f32_to_h16(qv.z * 16.0f);
    dst[3] = gdn_f32_to_h16(qv.w * 16.0f);
  }
  __syncthreads();

  {
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2];
    wmma::fill_fragment(acc[0], 0.0f);
    wmma::fill_fragment(acc[1], 0.0f);
    if (r0 + 15 >= c0) {
      #pragma unroll 1
      for (int kk = 0; kk < Q4_GDN_GD; kk += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb0;
        wmma::load_matrix_sync(fa, sm.buf2.q_h + r0 * 136 + kk, 136);
        wmma::load_matrix_sync(fb0, sm.buf0 + (c0 + 0) * 136 + kk, 136);
        wmma::mma_sync(acc[0], fa, fb0, acc[0]);
        if (r0 + 15 >= c0 + 16) {
          wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb1;
          wmma::load_matrix_sync(fb1, sm.buf0 + (c0 + 16) * 136 + kk, 136);
          wmma::mma_sync(acc[1], fa, fb1, acc[1]);
        }
      }
    }
    __syncthreads();  // All warps finished reading sm.buf2.q_h before writing sm.buf2.f32
    wmma::store_matrix_sync(sm.buf2.f32 + r0 * 68 + c0 + 0,  acc[0], 68, wmma::mem_row_major);
    wmma::store_matrix_sync(sm.buf2.f32 + r0 * 68 + c0 + 16, acc[1], 68, wmma::mem_row_major);
  }
  __syncthreads();

  {
    float* const dst_a = wy_a + (static_cast<size_t>(c) * Q4_GDN_GV + h) * Q4_GDN_C * Q4_GDN_C;
    for (int idx = tid; idx < Q4_GDN_C * (Q4_GDN_C / 4); idx += 256) {
      const int ri  = idx >> 4;
      const int cj0 = (idx & 15) * 4;
      const float gi = sm.gam[ri];
      const float4 raw = *reinterpret_cast<const float4*>(sm.buf2.f32 + ri * 68 + cj0);
      const float v0 = (ri >= cj0 + 0) ? (0.0625f * expf(gi - sm.gam[cj0 + 0]) * raw.x) : 0.0f;
      const float v1 = (ri >= cj0 + 1) ? (0.0625f * expf(gi - sm.gam[cj0 + 1]) * raw.y) : 0.0f;
      const float v2 = (ri >= cj0 + 2) ? (0.0625f * expf(gi - sm.gam[cj0 + 2]) * raw.z) : 0.0f;
      const float v3 = (ri >= cj0 + 3) ? (0.0625f * expf(gi - sm.gam[cj0 + 3]) * raw.w) : 0.0f;
      *reinterpret_cast<float4*>(dst_a + ri * Q4_GDN_C + cj0) = make_float4(v0, v1, v2, v3);
    }
  }
  __syncthreads();

  // Helper: compute dst_mat[64][128] = (sm.T_h @ sm.buf0) * out_scale using lower-triangular WMMA
  auto gemm_T_mul_wmma = [&](float* dst_mat, float out_scale) {
    const int k_end = r0 + 16;
    #pragma unroll
    for (int ch = 0; ch < 2; ++ch) {
      const int col_half = 64 * ch;
      wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2];
      wmma::fill_fragment(acc[0], 0.0f);
      wmma::fill_fragment(acc[1], 0.0f);
      #pragma unroll 1
      for (int kk = 0; kk < k_end; kk += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb0, fb1;
        wmma::load_matrix_sync(fa, sm.T_h + r0 * 72 + kk, 72);
        wmma::load_matrix_sync(fb0, sm.buf0 + kk * 136 + col_half + c0 + 0,  136);
        wmma::load_matrix_sync(fb1, sm.buf0 + kk * 136 + col_half + c0 + 16, 136);
        wmma::mma_sync(acc[0], fa, fb0, acc[0]);
        wmma::mma_sync(acc[1], fa, fb1, acc[1]);
      }
      wmma::store_matrix_sync(sm.buf2.f32 + r0 * 68 + c0 + 0,  acc[0], 68, wmma::mem_row_major);
      wmma::store_matrix_sync(sm.buf2.f32 + r0 * 68 + c0 + 16, acc[1], 68, wmma::mem_row_major);
      __syncthreads();

      for (int idx = tid; idx < Q4_GDN_C * (64 / 4); idx += 256) {
        const int ri  = idx >> 4;
        const int cj0 = (idx & 15) * 4;
        const float4 v4 = *reinterpret_cast<const float4*>(sm.buf2.f32 + ri * 68 + cj0);
        *reinterpret_cast<float4*>(dst_mat + ri * Q4_GDN_GD + col_half + cj0) =
            make_float4(v4.x * out_scale, v4.y * out_scale, v4.z * out_scale, v4.w * out_scale);
      }
      __syncthreads();
    }
  };

  // 4. Reload FP32 K, scale by beta_i * exp(gam_i - gam_0) -> sm.buf0, compute W = T @ K_scaled -> wy_w
  const float g0 = sm.gam[0];
  for (int idx = tid; idx < Q4_GDN_C * (Q4_GDN_GD / 4); idx += 256) {
    const int row = idx >> 5;
    const int col = (idx & 31) * 4;
    const float sc = sm.beta[row] * expf(sm.gam[row] - g0);
    const float4 kv = *reinterpret_cast<const float4*>(
        k + (static_cast<size_t>(t0 + row) * Q4_GDN_GK + kh) * Q4_GDN_GD + col);
    __half* dst = sm.buf0 + row * 136 + col;
    dst[0] = gdn_f32_to_h16(kv.x * sc);
    dst[1] = gdn_f32_to_h16(kv.y * sc);
    dst[2] = gdn_f32_to_h16(kv.z * sc);
    dst[3] = gdn_f32_to_h16(kv.w * sc);
  }
  __syncthreads();

  gemm_T_mul_wmma(wy_w + (static_cast<size_t>(c) * Q4_GDN_GV + h) * Q4_GDN_C * Q4_GDN_GD,
                  expf(g0) * t_scale);

  // 5. Load dynamically scaled beta * V -> sm.buf0, compute U = T @ (beta * V) -> wy_u
  float vmax = 0.0f;
  for (int idx = tid; idx < Q4_GDN_C * (Q4_GDN_GD / 4); idx += 256) {
    const int row = idx >> 5;
    const int col = (idx & 31) * 4;
    const float b = sm.beta[row];
    const float4 vv = *reinterpret_cast<const float4*>(
        v + (static_cast<size_t>(t0 + row) * Q4_GDN_GV + h) * Q4_GDN_GD + col);
    vmax = fmaxf(vmax, fmaxf(fmaxf(fabsf(vv.x), fabsf(vv.y)), fmaxf(fabsf(vv.z), fabsf(vv.w))) * b);
  }
  vmax = q4_warp_max(vmax);
  if (lane == 0) sm.red[warp] = vmax;
  __syncthreads();
  float vgmax = 0.0f;
  #pragma unroll
  for (int w = 0; w < 8; ++w) vgmax = fmaxf(vgmax, sm.red[w]);
  const bool v_ok = (vgmax > 0.0f && vgmax < 3.4e38f);
  const float v_scale = v_ok ? (vgmax * (1.0f / 1024.0f)) : 1.0f;
  const float v_inv   = v_ok ? (1024.0f / vgmax) : 0.0f;

  for (int idx = tid; idx < Q4_GDN_C * (Q4_GDN_GD / 4); idx += 256) {
    const int row = idx >> 5;
    const int col = (idx & 31) * 4;
    const float sc = sm.beta[row] * v_inv;
    const float4 vv = *reinterpret_cast<const float4*>(
        v + (static_cast<size_t>(t0 + row) * Q4_GDN_GV + h) * Q4_GDN_GD + col);
    __half* dst = sm.buf0 + row * 136 + col;
    dst[0] = gdn_f32_to_h16(vv.x * sc);
    dst[1] = gdn_f32_to_h16(vv.y * sc);
    dst[2] = gdn_f32_to_h16(vv.z * sc);
    dst[3] = gdn_f32_to_h16(vv.w * sc);
  }
  __syncthreads();

  gemm_T_mul_wmma(wy_u + (static_cast<size_t>(c) * Q4_GDN_GV + h) * Q4_GDN_C * Q4_GDN_GD,
                  v_scale * t_scale);
}

// ============================================================================
// Stage 2 WMMA: <= 34 KiB LDS FP16-WMMA Chunkwise-64 State Recurrence & Output
//   Grid: (32 V-heads, 4 V-col splits of 32) = 128 CTAs, Block: 128 thr (4 warps)
//   Keeps exact FP32 recurrent state S in 4 WMMA accumulator fragments (32 regs/thr).
// ============================================================================
__global__ void __launch_bounds__(128)
k_q4_gdn_wy_stage2_wmma(
    const float* __restrict__ q,      // [T, 16, 128]
    const float* __restrict__ k,      // [T, 16, 128]
    const float* __restrict__ g,      // [T, 32]
    const float* __restrict__ wy_w,   // [n_chunks, 32, 64, 128]
    const float* __restrict__ wy_u,   // [n_chunks, 32, 64, 128]
    const float* __restrict__ wy_a,   // [n_chunks, 32, 64,  64]
    float* __restrict__ S,            // [32, 128, 128]
    float* __restrict__ core,         // [T, 32, 128]
    int n_chunks) {
  namespace wmma = nvcuda::wmma;
  struct S2WmmaSm {
    __align__(16) __half sS_h[Q4_GDN_GD * 40];         // 10,240 B: S in FP16 (ld=40)
    __align__(16) __half sD_h[Q4_GDN_C * 40];          //  5,120 B: Delta in FP16 (ld=40)
    union {
      __align__(16) float  f32_128[Q4_GDN_GD * 36];    // 18,432 B: FP32 S staging (ld=36)
      __align__(16) __half kt_h[Q4_GDN_GD * 72];       // 18,432 B: K_tilde^T in FP16 (ld=72)
      struct {
        union {
          __align__(16) __half tile_h[Q4_GDN_C * 72];  //  9,216 B: W / Q_tilde / A 64x64 tile (ld=72)
          __align__(16) float  o0[Q4_GDN_C * 36];      //  9,216 B: WS / Delta / O_a staging (ld=36)
        } lo;
        __align__(16) float o1[Q4_GDN_C * 36];         //  9,216 B: O_q staging (non-overlapping with lo!)
      } split;
    } work;
    __align__(16) float gam[Q4_GDN_C];                 //    256 B
    __align__(16) float red[4];                        //     16 B
  };
  static_assert(sizeof(S2WmmaSm) <= 45056, "Q4 GDN Stage 2 WMMA LDS exceeds 44 KiB budget");
  __shared__ S2WmmaSm sm;

  const int h    = static_cast<int>(blockIdx.x);       // 0..31
  const int j0   = static_cast<int>(blockIdx.y) * 32;  // 0, 32, 64, 96
  const int kh   = h >> 1;                             // 0..15
  const int tid  = threadIdx.x;                        // 0..127
  const int warp = tid >> 5;                           // 0..3
  const int lane = tid & 31;
  const int wm   = warp >> 1;                          // 0..1
  const int wn   = warp & 1;                           // 0..1

  float* const Sp = S + static_cast<size_t>(h) * Q4_GDN_GD * Q4_GDN_GD;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_frag[4];
  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    wmma::load_matrix_sync(
        s_frag[r],
        Sp + static_cast<size_t>(64 * wm + 16 * r) * Q4_GDN_GD + j0 + 16 * wn,
        Q4_GDN_GD, wmma::mem_row_major);
  }

  for (int c = 0; c < n_chunks; ++c) {
    const int t0 = c * Q4_GDN_C;

    // 1. Stage FP32 s_frag -> sm.work.f32_128, compute sm.gam[0..63], dynamically scale S -> sm.sS_h
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
      wmma::store_matrix_sync(
          sm.work.f32_128 + (64 * wm + 16 * r) * 36 + 16 * wn,
          s_frag[r], 36, wmma::mem_row_major);
    }
    if (tid == 0) {
      float acc = 0.0f;
      #pragma unroll
      for (int i = 0; i < Q4_GDN_C; ++i) {
        acc += g[static_cast<size_t>(t0 + i) * Q4_GDN_GV + h];
        sm.gam[i] = acc;
      }
    }
    __syncthreads();

    float smax = 0.0f;
    for (int idx = tid; idx < Q4_GDN_GD * 8; idx += 128) {
      const int sr = idx >> 3;
      const int sc = (idx & 7) * 4;
      const float4 sv = *reinterpret_cast<const float4*>(sm.work.f32_128 + sr * 36 + sc);
      smax = fmaxf(smax, fmaxf(fmaxf(fabsf(sv.x), fabsf(sv.y)), fmaxf(fabsf(sv.z), fabsf(sv.w))));
    }
    smax = q4_warp_max(smax);
    if (lane == 0) sm.red[warp] = smax;
    __syncthreads();
    const float sgmax = fmaxf(fmaxf(sm.red[0], sm.red[1]), fmaxf(sm.red[2], sm.red[3]));
    const bool s_ok = (sgmax > 0.0f && sgmax < 3.4e38f);
    const float s_scale = s_ok ? (sgmax * (1.0f / 1024.0f)) : 1.0f;
    const float s_inv   = s_ok ? (1024.0f / sgmax) : 0.0f;

    for (int idx = tid; idx < Q4_GDN_GD * 8; idx += 128) {
      const int sr = idx >> 3;
      const int sc = (idx & 7) * 4;
      const float4 sv = *reinterpret_cast<const float4*>(sm.work.f32_128 + sr * 36 + sc);
      __half* dst = sm.sS_h + sr * 40 + sc;
      dst[0] = gdn_f32_to_h16(sv.x * s_inv);
      dst[1] = gdn_f32_to_h16(sv.y * s_inv);
      dst[2] = gdn_f32_to_h16(sv.z * s_inv);
      dst[3] = gdn_f32_to_h16(sv.w * s_inv);
    }
    __syncthreads();

    // 2. Delta = U - W @ S -> dynamically scaled FP16 sm.sD_h[64][40]
    const float* const W_base = wy_w + (static_cast<size_t>(c) * Q4_GDN_GV + h) * Q4_GDN_C * Q4_GDN_GD;
    float wmax = 0.0f;
    for (int idx = tid; idx < Q4_GDN_C * (Q4_GDN_GD / 4); idx += 128) {
      const float4 wv = *reinterpret_cast<const float4*>(W_base + idx * 4);
      wmax = fmaxf(wmax, fmaxf(fmaxf(fabsf(wv.x), fabsf(wv.y)), fmaxf(fabsf(wv.z), fabsf(wv.w))));
    }
    wmax = q4_warp_max(wmax);
    if (lane == 0) sm.red[warp] = wmax;
    __syncthreads();
    const float wgmax = fmaxf(fmaxf(sm.red[0], sm.red[1]), fmaxf(sm.red[2], sm.red[3]));
    const bool w_ok = (wgmax > 0.0f && wgmax < 3.4e38f);
    const float w_scale = w_ok ? (wgmax * (1.0f / 1024.0f)) : 1.0f;
    const float w_inv   = w_ok ? (1024.0f / wgmax) : 0.0f;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2];
    wmma::fill_fragment(acc[0], 0.0f);
    wmma::fill_fragment(acc[1], 0.0f);

    if (s_ok && w_ok) {
      #pragma unroll 1
      for (int khalf = 0; khalf < 2; ++khalf) {
        const int k_off = 64 * khalf;
        for (int idx = tid; idx < Q4_GDN_C * 16; idx += 128) {
          const int row = idx >> 4;
          const int col = (idx & 15) * 4;
          const float4 wv = *reinterpret_cast<const float4*>(W_base + row * Q4_GDN_GD + k_off + col);
          __half* dst = sm.work.split.lo.tile_h + row * 72 + col;
          dst[0] = gdn_f32_to_h16(wv.x * w_inv);
          dst[1] = gdn_f32_to_h16(wv.y * w_inv);
          dst[2] = gdn_f32_to_h16(wv.z * w_inv);
          dst[3] = gdn_f32_to_h16(wv.w * w_inv);
        }
        __syncthreads();
        #pragma unroll 1
        for (int kk = 0; kk < 64; kk += 16) {
          wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb;
          wmma::load_matrix_sync(fb, sm.sS_h + (k_off + kk) * 40 + 16 * wn, 40);
          #pragma unroll
          for (int m = 0; m < 2; ++m) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
            wmma::load_matrix_sync(fa, sm.work.split.lo.tile_h + (32 * wm + 16 * m) * 72 + kk, 72);
            wmma::mma_sync(acc[m], fa, fb, acc[m]);
          }
        }
        __syncthreads();
      }
    }

    #pragma unroll
    for (int m = 0; m < 2; ++m) {
      wmma::store_matrix_sync(
          sm.work.split.lo.o0 + (32 * wm + 16 * m) * 36 + 16 * wn,
          acc[m], 36, wmma::mem_row_major);
    }
    __syncthreads();

    const float* const U_base = wy_u + (static_cast<size_t>(c) * Q4_GDN_GV + h) * Q4_GDN_C * Q4_GDN_GD;
    const float ws_unscale = w_scale * s_scale;
    float dmax = 0.0f;
    for (int idx = tid; idx < Q4_GDN_C * 8; idx += 128) {
      const int row = idx >> 3;
      const int col = (idx & 7) * 4;
      const float4 uv = *reinterpret_cast<const float4*>(U_base + row * Q4_GDN_GD + j0 + col);
      const float4 wsv = *reinterpret_cast<const float4*>(sm.work.split.lo.o0 + row * 36 + col);
      const float4 dv = make_float4(
          uv.x - wsv.x * ws_unscale,
          uv.y - wsv.y * ws_unscale,
          uv.z - wsv.z * ws_unscale,
          uv.w - wsv.w * ws_unscale);
      *reinterpret_cast<float4*>(sm.work.split.lo.o0 + row * 36 + col) = dv;
      dmax = fmaxf(dmax, fmaxf(fmaxf(fabsf(dv.x), fabsf(dv.y)), fmaxf(fabsf(dv.z), fabsf(dv.w))));
    }
    dmax = q4_warp_max(dmax);
    if (lane == 0) sm.red[warp] = dmax;
    __syncthreads();
    const float dgmax = fmaxf(fmaxf(sm.red[0], sm.red[1]), fmaxf(sm.red[2], sm.red[3]));
    const bool d_ok = (dgmax > 0.0f && dgmax < 3.4e38f);
    const float d_scale = d_ok ? (dgmax * (1.0f / 1024.0f)) : 1.0f;
    const float d_inv   = d_ok ? (1024.0f / dgmax) : 0.0f;

    for (int idx = tid; idx < Q4_GDN_C * 8; idx += 128) {
      const int row = idx >> 3;
      const int col = (idx & 7) * 4;
      const float4 dv = *reinterpret_cast<const float4*>(sm.work.split.lo.o0 + row * 36 + col);
      __half* dst = sm.sD_h + row * 40 + col;
      dst[0] = gdn_f32_to_h16(dv.x * d_inv);
      dst[1] = gdn_f32_to_h16(dv.y * d_inv);
      dst[2] = gdn_f32_to_h16(dv.z * d_inv);
      dst[3] = gdn_f32_to_h16(dv.w * d_inv);
    }
    __syncthreads();

    // 3a. O_q = Q_tilde @ S -> stored to non-overlapping sm.work.split.o1
    const float g0 = sm.gam[0];
    wmma::fill_fragment(acc[0], 0.0f);
    wmma::fill_fragment(acc[1], 0.0f);
    if (s_ok) {
      #pragma unroll 1
      for (int khalf = 0; khalf < 2; ++khalf) {
        const int k_off = 64 * khalf;
        for (int idx = tid; idx < Q4_GDN_C * 16; idx += 128) {
          const int row = idx >> 4;
          const int col = (idx & 15) * 4;
          const float eg = 16.0f * expf(sm.gam[row] - g0);
          const float4 qv = *reinterpret_cast<const float4*>(
              q + (static_cast<size_t>(t0 + row) * Q4_GDN_GK + kh) * Q4_GDN_GD + k_off + col);
          __half* dst = sm.work.split.lo.tile_h + row * 72 + col;
          dst[0] = gdn_f32_to_h16(qv.x * eg);
          dst[1] = gdn_f32_to_h16(qv.y * eg);
          dst[2] = gdn_f32_to_h16(qv.z * eg);
          dst[3] = gdn_f32_to_h16(qv.w * eg);
        }
        __syncthreads();
        #pragma unroll 1
        for (int kk = 0; kk < 64; kk += 16) {
          wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb;
          wmma::load_matrix_sync(fb, sm.sS_h + (k_off + kk) * 40 + 16 * wn, 40);
          #pragma unroll
          for (int m = 0; m < 2; ++m) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
            wmma::load_matrix_sync(fa, sm.work.split.lo.tile_h + (32 * wm + 16 * m) * 72 + kk, 72);
            wmma::mma_sync(acc[m], fa, fb, acc[m]);
          }
        }
        __syncthreads();
      }
    }
    #pragma unroll
    for (int m = 0; m < 2; ++m) {
      wmma::store_matrix_sync(
          sm.work.split.o1 + (32 * wm + 16 * m) * 36 + 16 * wn,
          acc[m], 36, wmma::mem_row_major);
    }

    // 3b. O_a = A @ Delta (uses sm.work.split.lo.tile_h while o1 stays intact!) -> sm.work.split.lo.o0
    const float* const A_base = wy_a + (static_cast<size_t>(c) * Q4_GDN_GV + h) * Q4_GDN_C * Q4_GDN_C;
    for (int idx = tid; idx < Q4_GDN_C * 16; idx += 128) {
      const int row = idx >> 4;
      const int col = (idx & 15) * 4;
      const float4 av = *reinterpret_cast<const float4*>(A_base + row * Q4_GDN_C + col);
      __half* dst = sm.work.split.lo.tile_h + row * 72 + col;
      dst[0] = gdn_f32_to_h16(av.x * 16.0f);
      dst[1] = gdn_f32_to_h16(av.y * 16.0f);
      dst[2] = gdn_f32_to_h16(av.z * 16.0f);
      dst[3] = gdn_f32_to_h16(av.w * 16.0f);
    }
    __syncthreads();

    wmma::fill_fragment(acc[0], 0.0f);
    wmma::fill_fragment(acc[1], 0.0f);
    if (d_ok) {
      #pragma unroll
      for (int m = 0; m < 2; ++m) {
        const int k_end = 32 * wm + 16 * m + 16;
        #pragma unroll 1
        for (int kk = 0; kk < k_end; kk += 16) {
          wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
          wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb;
          wmma::load_matrix_sync(fa, sm.work.split.lo.tile_h + (32 * wm + 16 * m) * 72 + kk, 72);
          wmma::load_matrix_sync(fb, sm.sD_h + kk * 40 + 16 * wn, 40);
          wmma::mma_sync(acc[m], fa, fb, acc[m]);
        }
      }
    }
    __syncthreads();  // Done reading sm.work.split.lo.tile_h before writing sm.work.split.lo.o0
    #pragma unroll
    for (int m = 0; m < 2; ++m) {
      wmma::store_matrix_sync(
          sm.work.split.lo.o0 + (32 * wm + 16 * m) * 36 + 16 * wn,
          acc[m], 36, wmma::mem_row_major);
    }
    __syncthreads();

    const float q_unscale = expf(g0) * 0.0625f * s_scale;
    const float a_unscale = 0.0625f * d_scale;
    for (int idx = tid; idx < Q4_GDN_C * 8; idx += 128) {
      const int row = idx >> 3;
      const int col = (idx & 7) * 4;
      const float4 oq = *reinterpret_cast<const float4*>(sm.work.split.o1 + row * 36 + col);
      const float4 oa = *reinterpret_cast<const float4*>(sm.work.split.lo.o0 + row * 36 + col);
      *reinterpret_cast<float4*>(
          core + (static_cast<size_t>(t0 + row) * Q4_GDN_GV + h) * Q4_GDN_GD + j0 + col) =
          make_float4(
              fmaf(oq.x, q_unscale, oa.x * a_unscale),
              fmaf(oq.y, q_unscale, oa.y * a_unscale),
              fmaf(oq.z, q_unscale, oa.z * a_unscale),
              fmaf(oq.w, q_unscale, oa.w * a_unscale));
    }
    __syncthreads();

    // 4. S = exp(gamma_end) * S + K_tilde^T @ Delta directly into exact FP32 s_frag[0..3]
    const float g_end   = sm.gam[Q4_GDN_C - 1];
    const float dec_end = expf(g_end);
    for (int idx = tid; idx < Q4_GDN_C * (Q4_GDN_GD / 4); idx += 128) {
      const int k_tok = idx >> 5;
      const int d4    = (idx & 31) * 4;
      const float dk  = expf(g_end - sm.gam[k_tok]);
      const float4 kv = *reinterpret_cast<const float4*>(
          k + (static_cast<size_t>(t0 + k_tok) * Q4_GDN_GK + kh) * Q4_GDN_GD + d4);
      sm.work.kt_h[(d4 + 0) * 72 + k_tok] = gdn_f32_to_h16(kv.x * dk);
      sm.work.kt_h[(d4 + 1) * 72 + k_tok] = gdn_f32_to_h16(kv.y * dk);
      sm.work.kt_h[(d4 + 2) * 72 + k_tok] = gdn_f32_to_h16(kv.z * dk);
      sm.work.kt_h[(d4 + 3) * 72 + k_tok] = gdn_f32_to_h16(kv.w * dk);
    }
    __syncthreads();

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
      wmma::fragment<wmma::accumulator, 16, 16, 16, float> upd;
      wmma::fill_fragment(upd, 0.0f);
      if (d_ok) {
        #pragma unroll 1
        for (int kk = 0; kk < Q4_GDN_C; kk += 16) {
          wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
          wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb;
          wmma::load_matrix_sync(fa, sm.work.kt_h + (64 * wm + 16 * r) * 72 + kk, 72);
          wmma::load_matrix_sync(fb, sm.sD_h + kk * 40 + 16 * wn, 40);
          wmma::mma_sync(upd, fa, fb, upd);
        }
      }
      gdn_wmma_axpy(s_frag[r], dec_end, upd, d_scale);
    }
    __syncthreads();
  }

  // Write final exact FP32 state S back to global memory
  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    wmma::store_matrix_sync(
        Sp + static_cast<size_t>(64 * wm + 16 * r) * Q4_GDN_GD + j0 + 16 * wn,
        s_frag[r], Q4_GDN_GD, wmma::mem_row_major);
  }
}

// ============================================================================
// Exact FP32 Register-Resident Recurrence for T < 64 (Decode / Verify / Tail)
// ============================================================================
__global__ void __launch_bounds__(128, 2)
k_q4_gdn_state_reg_tail(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ beta, const float* __restrict__ g,
    float* __restrict__ S, float* __restrict__ core, int T) {
  __shared__ float s_k[128];
  __shared__ float s_q[128];
  __shared__ float s_v[32];
  __shared__ float s_kv[4][32];
  __shared__ float s_out[4][32];

  const int h   = static_cast<int>(blockIdx.x);
  const int kh  = h >> 1;
  const int vc0 = static_cast<int>(blockIdx.y) * 32;
  const int tid = threadIdx.x;
  const int rg  = tid >> 5;
  const int col = tid & 31;

  float sreg[32];
  float* S_h = S + static_cast<size_t>(h) * 128 * 128 + vc0;
  #pragma unroll
  for (int i = 0; i < 32; ++i) {
    sreg[i] = S_h[(rg * 32 + i) * 128 + col];
  }

  for (int t = 0; t < T; ++t) {
    s_k[tid] = k[(static_cast<size_t>(t) * Q4_GDN_GK + kh) * 128 + tid];
    s_q[tid] = q[(static_cast<size_t>(t) * Q4_GDN_GK + kh) * 128 + tid];
    if (tid < 32) s_v[tid] = v[(static_cast<size_t>(t) * Q4_GDN_GV + h) * 128 + vc0 + tid];
    __syncthreads();

    const float dec = expf(g[static_cast<size_t>(t) * Q4_GDN_GV + h]);
    const float bt  = beta[static_cast<size_t>(t) * Q4_GDN_GV + h];

    float kv_p = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
      sreg[i] *= dec;
      kv_p += sreg[i] * s_k[rg * 32 + i];
    }
    s_kv[rg][col] = kv_p;
    __syncthreads();

    const float kv_mem = s_kv[0][col] + s_kv[1][col] + s_kv[2][col] + s_kv[3][col];
    const float delta  = (s_v[col] - kv_mem) * bt;

    float o_p = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
      const float kr = s_k[rg * 32 + i];
      sreg[i] += kr * delta;
      o_p += sreg[i] * s_q[rg * 32 + i];
    }
    s_out[rg][col] = o_p;
    __syncthreads();

    if (rg == 0) {
      core[(static_cast<size_t>(t) * Q4_GDN_GV + h) * 128 + vc0 + col] =
          s_out[0][col] + s_out[1][col] + s_out[2][col] + s_out[3][col];
    }
    if (t + 1 < T) __syncthreads();
  }

  #pragma unroll
  for (int i = 0; i < 32; ++i) {
    S_h[(rg * 32 + i) * 128 + col] = sreg[i];
  }
}

// ============================================================================
// Fast 0-Sync 1-Warp/Head float4 Sigmoid Output Gate:
//   Qwen4MoeTextRMSNormGated(core, z, raw_w, act="sigmoid") -> [T, 4096]
//   Grid: (4, T), Block: 256 (8 warps = 8 heads/CTA; 32 lanes * 4 = 128 dims!)
// ============================================================================
__global__ void __launch_bounds__(256)
k_q4_gdn_norm_sigmoid_gate_fast(
    const float* __restrict__ core,   // [T, 32, 128]
    const float* __restrict__ z,      // [T, 32, 128]
    const float* __restrict__ raw_w,  // [128] (RAW weight, NOT 1+w!)
    float* __restrict__ out4096,      // [T, 32, 128]
    float eps) {
  const int h    = static_cast<int>(blockIdx.x) * 8 + (threadIdx.x >> 5); // 0..31
  const int lane = threadIdx.x & 31;                                      // 0..31
  const int t    = static_cast<int>(blockIdx.y);
  const size_t base = (static_cast<size_t>(t) * Q4_GDN_GV + h) * 128 + lane * 4;

  const float4 xv = *reinterpret_cast<const float4*>(core + base);
  const float4 zv = *reinterpret_cast<const float4*>(z + base);
  const float4 wv = __ldg(reinterpret_cast<const float4*>(raw_w + lane * 4));

  float ss = xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
  ss = warp_sum(ss);
  const float r = rsqrtf(ss * (1.0f / 128.0f) + eps);

  auto sig = [](float v) -> float { return 1.0f / (1.0f + expf(-v)); };
  const float4 ov = make_float4(
      (xv.x * r * wv.x) * sig(zv.x),
      (xv.y * r * wv.y) * sig(zv.y),
      (xv.z * r * wv.z) * sig(zv.z),
      (xv.w * r * wv.w) * sig(zv.w));
  *reinterpret_cast<float4*>(out4096 + base) = ov;
}

// ============================================================================
// Fast Parallel Prefill Conv1d(k=4, 8192ch) + SiLU + Split QKV/Z
//   Every token t reads its 4-tap window directly from (state, qkvz),
//   unlocking full T-parallelism across all 170 SMs on RTX 5090!
// ============================================================================
__global__ void __launch_bounds__(256)
k_q4_gdn_conv_split_par(
    const float* __restrict__ qkvz,  // [T, 12288] = qkv(8192) | z(4096)
    const float* __restrict__ cw,    // [8192, 4]
    const float* __restrict__ st_in, // [8192, 3] (read-only during parallel conv)
    float* __restrict__ q_out,       // [T, 16, 128]
    float* __restrict__ k_out,       // [T, 16, 128]
    float* __restrict__ v_out,       // [T, 32, 128]
    float* __restrict__ z_out,       // [T, 32, 128]
    int T) {
  const int c  = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
  const int t0 = static_cast<int>(blockIdx.y) * 16;
  const int t1 = min(T, t0 + 16);
  if (c >= Q4_GDN_CONV) return;

  const float4 w = __ldg(reinterpret_cast<const float4*>(cw + static_cast<size_t>(c) * 4));
  const float* sp = st_in + static_cast<size_t>(c) * 3;
  auto load_tap = [&](int tt) -> float {
    if (tt < 0) return sp[3 + tt];
    return qkvz[static_cast<size_t>(tt) * 12288 + c];
  };

  float s0 = load_tap(t0 - 3);
  float s1 = load_tap(t0 - 2);
  float s2 = load_tap(t0 - 1);
  for (int t = t0; t < t1; ++t) {
    const float* row = qkvz + static_cast<size_t>(t) * 12288;
    const float x = row[c];
    const float y = w.x * s0 + w.y * s1 + w.z * s2 + w.w * x;
    const float act = y / (1.0f + expf(-y));
    if (c < 2048) {
      q_out[static_cast<size_t>(t) * 2048 + c] = act;
    } else if (c < 4096) {
      k_out[static_cast<size_t>(t) * 2048 + (c - 2048)] = act;
    } else {
      v_out[static_cast<size_t>(t) * 4096 + (c - 4096)] = act;
      if (z_out) z_out[static_cast<size_t>(t) * 4096 + (c - 4096)] = row[8192 + (c - 4096)];
    }
    s0 = s1; s1 = s2; s2 = x;
  }
}

#if defined(YSKN_HIP_RDNA4)
// 128-bit float4-coalesced Parallel Prefill Conv1d(k=4, 8192ch) + SiLU + Split QKV (skips dead z_out when null)
__global__ void __launch_bounds__(256)
k_q4_gdn_conv_split_par_f4_hip(
    const float* __restrict__ qkvz,  // [T, 12288] = qkv(8192) | z(4096)
    const float* __restrict__ cw,    // [8192, 4]
    const float* __restrict__ st_in, // [8192, 3]
    float* __restrict__ q_out,       // [T, 16, 128]
    float* __restrict__ k_out,       // [T, 16, 128]
    float* __restrict__ v_out,       // [T, 32, 128]
    float* __restrict__ z_out,       // [T, 32, 128] or nullptr
    int T) {
  const int c4 = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;  // 0..2047
  const int c0 = c4 * 4;
  const int t0 = static_cast<int>(blockIdx.y) * 16;
  const int t1 = min(T, t0 + 16);
  if (c0 >= Q4_GDN_CONV) return;

  const float4* cw4 = reinterpret_cast<const float4*>(cw) + c0;
  const float4 w0 = __ldg(cw4 + 0);
  const float4 w1 = __ldg(cw4 + 1);
  const float4 w2 = __ldg(cw4 + 2);
  const float4 w3 = __ldg(cw4 + 3);

  auto load_tap4 = [&](int tt) -> float4 {
    if (tt >= 0) {
      return *reinterpret_cast<const float4*>(qkvz + static_cast<size_t>(tt) * 12288 + c0);
    }
    const int k = 3 + tt;
    const float* sp = st_in + static_cast<size_t>(c0) * 3;
    return make_float4(sp[0 + k], sp[3 + k], sp[6 + k], sp[9 + k]);
  };

  float4 s0 = load_tap4(t0 - 3);
  float4 s1 = load_tap4(t0 - 2);
  float4 s2 = load_tap4(t0 - 1);

  for (int t = t0; t < t1; ++t) {
    const float* row = qkvz + static_cast<size_t>(t) * 12288;
    const float4 xv = *reinterpret_cast<const float4*>(row + c0);
    const float y0 = w0.x * s0.x + w0.y * s1.x + w0.z * s2.x + w0.w * xv.x;
    const float y1 = w1.x * s0.y + w1.y * s1.y + w1.z * s2.y + w1.w * xv.y;
    const float y2 = w2.x * s0.z + w2.y * s1.z + w2.z * s2.z + w2.w * xv.z;
    const float y3 = w3.x * s0.w + w3.y * s1.w + w3.z * s2.w + w3.w * xv.w;
    const float4 act = make_float4(
        y0 / (1.0f + expf(-y0)),
        y1 / (1.0f + expf(-y1)),
        y2 / (1.0f + expf(-y2)),
        y3 / (1.0f + expf(-y3)));
    if (c0 < 2048) {
      *reinterpret_cast<float4*>(q_out + static_cast<size_t>(t) * 2048 + c0) = act;
    } else if (c0 < 4096) {
      *reinterpret_cast<float4*>(k_out + static_cast<size_t>(t) * 2048 + (c0 - 2048)) = act;
    } else {
      *reinterpret_cast<float4*>(v_out + static_cast<size_t>(t) * 4096 + (c0 - 4096)) = act;
      if (z_out) {
        *reinterpret_cast<float4*>(z_out + static_cast<size_t>(t) * 4096 + (c0 - 4096)) =
            *reinterpret_cast<const float4*>(row + 8192 + (c0 - 4096));
      }
    }
    s0 = s1; s1 = s2; s2 = xv;
  }
}
// 0-ULP Fused Parallel Prefill Conv1d(k=4) + SiLU + Warp-L2(Q, K) + beta/g (kills 7.68 GB/8K Q/K roundtrip & 240 launches)
//   Grid: dim3(17, t_tiles), Block: 128 (4 warps = 4 heads/CTA, 32 lanes * float4 = 128 dims/head)
//   bx=0..3: Q heads 0..15, bx=4..7: K heads 0..15, bx=8..15: V heads 0..31, bx=16 (warp 0): ab -> beta, g
__global__ void __launch_bounds__(128, 4)
k_q4_gdn_conv_l2_ab_prefill_hip(
    const float* __restrict__ qkvz,  // [T, 12288] = qkv(8192) | z(4096)
    const float* __restrict__ ab,    // [T, 64]
    const float* __restrict__ cw,    // [8192, 4]
    const float* __restrict__ st_in, // [8192, 3]
    const float* __restrict__ A_log, const float* __restrict__ dt_bias,
    float* __restrict__ q_out,       // [T, 16, 128]
    float* __restrict__ k_out,       // [T, 16, 128]
    float* __restrict__ v_out,       // [T, 32, 128]
    float* __restrict__ beta_out,    // [T, 32]
    float* __restrict__ g_out,       // [T, 32]
    int T) {
  const int bx   = static_cast<int>(blockIdx.x);   // 0..16
  const int t0   = static_cast<int>(blockIdx.y) * 16;
  const int t1   = min(T, t0 + 16);
  const int warp = threadIdx.x >> 5;               // 0..3
  const int lane = threadIdx.x & 31;               // 0..31

  if (bx == 16) {
    if (warp != 0) return;
    const float a_exp = -expf(__ldg(A_log + lane));
    const float dtb   = __ldg(dt_bias + lane);
    for (int t = t0; t < t1; ++t) {
      const float a = ab[static_cast<size_t>(t) * 64 + lane];
      const float b = ab[static_cast<size_t>(t) * 64 + 32 + lane];
      beta_out[static_cast<size_t>(t) * 32 + lane] = 1.0f / (1.0f + expf(-b));
      const float x  = a + dtb;
      const float sp = (x > 20.0f) ? x : log1pf(expf(x));
      g_out[static_cast<size_t>(t) * 32 + lane] = a_exp * sp;
    }
    return;
  }

  const int head_g = bx * 4 + warp;                // 0..63 (0..15=Q, 16..31=K, 32..63=V)
  const int c0     = head_g * 128 + lane * 4;      // 0..8188 (128B coalesced per warp)

  const float4* cw4 = reinterpret_cast<const float4*>(cw) + c0;
  const float4 w0 = __ldg(cw4 + 0);
  const float4 w1 = __ldg(cw4 + 1);
  const float4 w2 = __ldg(cw4 + 2);
  const float4 w3 = __ldg(cw4 + 3);

  auto load_tap4 = [&](int tt) -> float4 {
    if (tt >= 0) {
      return *reinterpret_cast<const float4*>(qkvz + static_cast<size_t>(tt) * 12288 + c0);
    }
    const int k = 3 + tt;
    const float* sp = st_in + static_cast<size_t>(c0) * 3;
    return make_float4(sp[0 + k], sp[3 + k], sp[6 + k], sp[9 + k]);
  };

  float4 s0 = load_tap4(t0 - 3);
  float4 s1 = load_tap4(t0 - 2);
  float4 s2 = load_tap4(t0 - 1);

  if (head_g < 32) {
    const bool is_q = (head_g < 16);
    const int head  = is_q ? head_g : (head_g - 16);
    const float qscale = is_q ? 0.08838834764831845f : 1.0f;
    float* const dst_base = is_q ? q_out : k_out;
    for (int t = t0; t < t1; ++t) {
      const float4 xv = *reinterpret_cast<const float4*>(qkvz + static_cast<size_t>(t) * 12288 + c0);
      const float y0 = w0.x * s0.x + w0.y * s1.x + w0.z * s2.x + w0.w * xv.x;
      const float y1 = w1.x * s0.y + w1.y * s1.y + w1.z * s2.y + w1.w * xv.y;
      const float y2 = w2.x * s0.z + w2.y * s1.z + w2.z * s2.z + w2.w * xv.z;
      const float y3 = w3.x * s0.w + w3.y * s1.w + w3.z * s2.w + w3.w * xv.w;
      const float a0 = y0 / (1.0f + expf(-y0));
      const float a1 = y1 / (1.0f + expf(-y1));
      const float a2 = y2 / (1.0f + expf(-y2));
      const float a3 = y3 / (1.0f + expf(-y3));
      float ss = a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
      ss = warp_sum(ss);
      const float inv = rsqrtf(ss + 1e-6f) * qscale;
      *reinterpret_cast<float4*>(dst_base + (static_cast<size_t>(t) * 16 + head) * 128 + lane * 4) =
          make_float4(a0 * inv, a1 * inv, a2 * inv, a3 * inv);
      s0 = s1; s1 = s2; s2 = xv;
    }
  } else {
    const int vh = head_g - 32;
    for (int t = t0; t < t1; ++t) {
      const float4 xv = *reinterpret_cast<const float4*>(qkvz + static_cast<size_t>(t) * 12288 + c0);
      const float y0 = w0.x * s0.x + w0.y * s1.x + w0.z * s2.x + w0.w * xv.x;
      const float y1 = w1.x * s0.y + w1.y * s1.y + w1.z * s2.y + w1.w * xv.y;
      const float y2 = w2.x * s0.z + w2.y * s1.z + w2.z * s2.z + w2.w * xv.z;
      const float y3 = w3.x * s0.w + w3.y * s1.w + w3.z * s2.w + w3.w * xv.w;
      *reinterpret_cast<float4*>(v_out + (static_cast<size_t>(t) * 32 + vh) * 128 + lane * 4) = make_float4(
          y0 / (1.0f + expf(-y0)),
          y1 / (1.0f + expf(-y1)),
          y2 / (1.0f + expf(-y2)),
          y3 / (1.0f + expf(-y3)));
      s0 = s1; s1 = s2; s2 = xv;
    }
  }
}
#endif

__global__ void __launch_bounds__(256)
k_q4_gdn_conv_state_commit(const float* __restrict__ qkvz, float* __restrict__ state, int T) {
  const int c = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
  if (c >= Q4_GDN_CONV) return;
  float* sp = state + static_cast<size_t>(c) * 3;
  const float o0 = sp[0], o1 = sp[1], o2 = sp[2];
  auto pick = [&](int k) -> float {
    const int r = T - 3 + k;
    if (r >= 0) return qkvz[static_cast<size_t>(r) * 12288 + c];
    return (3 + r == 0) ? o0 : ((3 + r == 1) ? o1 : o2);
  };
  const float n0 = pick(0), n1 = pick(1), n2 = pick(2);
  sp[0] = n0; sp[1] = n1; sp[2] = n2;
}

// 0-sync 1-warp/head float4 L2-norm(Q, K) + beta & g (Grid: (5, T), Block: 256 = 8 warps)
// Warps 0..15 -> Q heads, Warps 16..31 -> K heads, Warp 32 -> beta/g (32 lanes = 32 V-heads!)
__global__ void __launch_bounds__(256)
k_q4_gdn_l2_ab_fast(
    float* __restrict__ q, float* __restrict__ k,
    const float* __restrict__ ab,
    const float* __restrict__ A_log, const float* __restrict__ dt_bias,
    float* __restrict__ beta_out, float* __restrict__ g_out) {
  const int wid  = static_cast<int>(blockIdx.x) * 8 + (threadIdx.x >> 5); // 0..39
  const int lane = threadIdx.x & 31;
  const int t    = static_cast<int>(blockIdx.y);
  if (wid < 32) {
    float* ptr = (wid < 16) ? (q + (static_cast<size_t>(t) * 16 + wid) * 128 + lane * 4)
                            : (k + (static_cast<size_t>(t) * 16 + (wid - 16)) * 128 + lane * 4);
    const float4 v = *reinterpret_cast<const float4*>(ptr);
    float ss = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    ss = warp_sum(ss);
    const float inv = rsqrtf(ss + 1e-6f) * ((wid < 16) ? 0.08838834764831845f : 1.0f);
    *reinterpret_cast<float4*>(ptr) = make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
  } else if (wid == 32) {
    const float a = ab[static_cast<size_t>(t) * 64 + lane];
    const float b = ab[static_cast<size_t>(t) * 64 + 32 + lane];
    beta_out[static_cast<size_t>(t) * 32 + lane] = 1.0f / (1.0f + expf(-b));
    const float x = a + dt_bias[lane];
    const float sp = (x > 20.0f) ? x : log1pf(expf(x));
    g_out[static_cast<size_t>(t) * 32 + lane] = -expf(A_log[lane]) * sp;
  }
}

}  // namespace q4_gdn_detail

// ============================================================================
// Public Drop-In Launchers
// ============================================================================

inline void launch_q4_gdn_conv_prep_fast(
    const float* qkvz, const float* ab, const float* conv_w, float* conv_state,
    const float* A_log, const float* dt_bias,
    float* q_out, float* k_out, float* v_out, float* z_out, float* beta_out, float* g_out,
    int T, cudaStream_t s) {
  const int t_tiles = (T + 15) / 16;
#if defined(YSKN_HIP_RDNA4)
  if (z_out == nullptr) {
    q4_gdn_detail::k_q4_gdn_conv_l2_ab_prefill_hip<<<dim3(17, t_tiles), 128, 0, s>>>(
        qkvz, ab, conv_w, conv_state, A_log, dt_bias, q_out, k_out, v_out, beta_out, g_out, T);
    q4_gdn_detail::k_q4_gdn_conv_state_commit<<<Q4_GDN_CONV / 256, 256, 0, s>>>(qkvz, conv_state, T);
    return;
  }
  q4_gdn_detail::k_q4_gdn_conv_split_par_f4_hip<<<dim3(Q4_GDN_CONV / 1024, t_tiles), 256, 0, s>>>(
      qkvz, conv_w, conv_state, q_out, k_out, v_out, z_out, T);
#else
  q4_gdn_detail::k_q4_gdn_conv_split_par<<<dim3(Q4_GDN_CONV / 256, t_tiles), 256, 0, s>>>(
      qkvz, conv_w, conv_state, q_out, k_out, v_out, z_out, T);
#endif
  q4_gdn_detail::k_q4_gdn_conv_state_commit<<<Q4_GDN_CONV / 256, 256, 0, s>>>(qkvz, conv_state, T);
  q4_gdn_detail::k_q4_gdn_l2_ab_fast<<<dim3(5, T), 256, 0, s>>>(
      q_out, k_out, ab, A_log, dt_bias, beta_out, g_out);
}

inline void launch_q4_gdn_state_chunk64(
    const float* q, const float* k, const float* v,
    const float* beta, const float* g,
    float* S_state, float* core_out,
    int T, const Q4GdnChunkWorkspace& ws, cudaStream_t s,
    int force_min_chunk_T = 128, int max_l2_chunks = 8) {
#if defined(YSKN_HIP_RDNA4)
  constexpr size_t s1_smem = q4_gdn_detail::Q4_GDN_S1_SMEM_HIP;
  constexpr size_t s2_smem = q4_gdn_detail::Q4_GDN_S2_SMEM_HIP;
#else
  constexpr size_t s1_smem = q4_gdn_detail::Q4_GDN_S1_SMEM;
  constexpr size_t s2_smem = q4_gdn_detail::Q4_GDN_S2_SMEM;
#endif
  const bool can_chunk = (T >= force_min_chunk_T && T >= Q4_GDN_C &&
                          ws.max_chunks > 0 && ws.wy_w && ws.wy_u && ws.wy_a);
  if (!can_chunk) {
    if (T > 0) {
      q4_gdn_detail::k_q4_gdn_state_reg_tail<<<dim3(Q4_GDN_GV, 4), 128, 0, s>>>(
          q, k, v, beta, g, S_state, core_out, T);
    }
    return;
  }

  // On sm_80+ (RTX 30/40/50) with >= 85 KiB SMEM (and RDNA 4 with 45 KiB Q4_GDN_S1_SMEM_HIP),
  // keep the primary WY stage1/stage2 path; on V100 (sm_70), AMD RDNA 3 / multi-arch HIP,
  // forced sim paths, or tight-SMEM GPUs, dispatch the <= 44 KiB static-LDS FP16-WMMA WY Chunk-64 path!
#if defined(YSKN_HIP_RDNA4) && !defined(YSKN_FORCE_AMD_SIM_PATH)
  static bool s_attr_init = false;
  if (!s_attr_init) {
    (void)cudaFuncSetAttribute(q4_gdn_detail::k_q4_gdn_wy_stage1,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               static_cast<int>(s1_smem));
    (void)cudaFuncSetAttribute(q4_gdn_detail::k_q4_gdn_wy_stage2,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               static_cast<int>(s2_smem));
    (void)cudaFuncSetAttribute(q4_gdn_detail::k_q4_gdn_wy_stage1_paired_f16_hip,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               static_cast<int>(s1_smem));
    (void)cudaFuncSetAttribute(q4_gdn_detail::k_q4_gdn_wy_stage2_f16_hip,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               static_cast<int>(q4_gdn_detail::Q4_GDN_S2_SMEM_F16_HIP));
    (void)cudaGetLastError();
    s_attr_init = true;
  }
  const bool use_sm80_tf32 = true;
  const bool use_fast_f16_hip = (T >= 512);
#else
  bool use_sm80_tf32 = q4_runtime_has_sm80(q4_gdn_detail::k_q4_gdn_wy_stage1);
  if (use_sm80_tf32) {
    static int s_attr_ready = -1;
    if (s_attr_ready < 0) {
      int occ1 = 0, occ2 = 0;
      const bool ok1 =
          (cudaFuncSetAttribute(q4_gdn_detail::k_q4_gdn_wy_stage1,
                                cudaFuncAttributeMaxDynamicSharedMemorySize,
                                static_cast<int>(s1_smem)) == cudaSuccess) &&
          (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
               &occ1, q4_gdn_detail::k_q4_gdn_wy_stage1, 256, s1_smem) == cudaSuccess) &&
          (occ1 >= 1);
      const bool ok2 =
          (cudaFuncSetAttribute(q4_gdn_detail::k_q4_gdn_wy_stage2,
                                cudaFuncAttributeMaxDynamicSharedMemorySize,
                                static_cast<int>(s2_smem)) == cudaSuccess) &&
          (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
               &occ2, q4_gdn_detail::k_q4_gdn_wy_stage2, 128, s2_smem) == cudaSuccess) &&
          (occ2 >= 1);
      if (!ok1 || !ok2) (void)cudaGetLastError();
      s_attr_ready = (ok1 && ok2) ? 1 : 0;
    }
    use_sm80_tf32 = (s_attr_ready == 1);
  }
#endif

  // Cap super-chunk size to `max_l2_chunks` (default 8 = 512 tokens; 16 = 1024 tokens w/ FP16 wy_w/wy_a on RDNA4)
  // so wy_w / wy_u / wy_a remain 100% resident in L2/MALL cache even at T=4096+!
#if defined(YSKN_HIP_RDNA4) && !defined(YSKN_FORCE_AMD_SIM_PATH)
  const int eff_l2_chunks = use_fast_f16_hip ? max_l2_chunks : std::min(8, max_l2_chunks);
  const int pass_cap = std::min(ws.max_chunks, std::max(1, eff_l2_chunks));
#else
  const int pass_cap = std::min(ws.max_chunks, std::max(1, max_l2_chunks));
#endif
  const int total_chunks = T / Q4_GDN_C;
  int done_chunks = 0;
  while (done_chunks < total_chunks) {
    const int nc  = std::min(pass_cap, total_chunks - done_chunks);
    const int off = done_chunks * Q4_GDN_C;
    const float* q_p = q    + static_cast<size_t>(off) * Q4_GDN_GK * Q4_GDN_GD;
    const float* k_p = k    + static_cast<size_t>(off) * Q4_GDN_GK * Q4_GDN_GD;
    const float* v_p = v    + static_cast<size_t>(off) * Q4_GDN_GV * Q4_GDN_GD;
    const float* b_p = beta + static_cast<size_t>(off) * Q4_GDN_GV;
    const float* g_p = g    + static_cast<size_t>(off) * Q4_GDN_GV;
    float*       o_p = core_out + static_cast<size_t>(off) * Q4_GDN_GV * Q4_GDN_GD;

    if (use_sm80_tf32) {
#if defined(YSKN_HIP_RDNA4) && !defined(YSKN_FORCE_AMD_SIM_PATH)
      if (use_fast_f16_hip) {
        __half* const wy_w_h = reinterpret_cast<__half*>(ws.wy_w);
        __half* const wy_a_h = reinterpret_cast<__half*>(ws.wy_a);
        q4_gdn_detail::k_q4_gdn_wy_stage1_paired_f16_hip<<<dim3(Q4_GDN_GK, nc), 256, s1_smem, s>>>(
            q_p, k_p, v_p, b_p, g_p, wy_w_h, ws.wy_u, wy_a_h);
        q4_gdn_detail::k_q4_gdn_wy_stage2_f16_hip<<<dim3(Q4_GDN_GV, 2), 256, q4_gdn_detail::Q4_GDN_S2_SMEM_F16_HIP, s>>>(
            q_p, k_p, g_p, wy_w_h, ws.wy_u, wy_a_h, S_state, o_p, nc);
      } else
#endif
      {
        q4_gdn_detail::k_q4_gdn_wy_stage1<<<dim3(Q4_GDN_GV, nc), 256, s1_smem, s>>>(
            q_p, k_p, v_p, b_p, g_p, ws.wy_w, ws.wy_u, ws.wy_a);
        q4_gdn_detail::k_q4_gdn_wy_stage2<<<dim3(Q4_GDN_GV, 4), 128, s2_smem, s>>>(
            q_p, k_p, g_p, ws.wy_w, ws.wy_u, ws.wy_a, S_state, o_p, nc);
      }
    } else {
      q4_gdn_detail::k_q4_gdn_wy_stage1_wmma<<<dim3(Q4_GDN_GV, nc), 256, 0, s>>>(
          q_p, k_p, v_p, b_p, g_p, ws.wy_w, ws.wy_u, ws.wy_a);
      q4_gdn_detail::k_q4_gdn_wy_stage2_wmma<<<dim3(Q4_GDN_GV, 4), 128, 0, s>>>(
          q_p, k_p, g_p, ws.wy_w, ws.wy_u, ws.wy_a, S_state, o_p, nc);
    }
    done_chunks += nc;
  }

  const int M_chunk = total_chunks * Q4_GDN_C;
  const int M_tail  = T - M_chunk;
  if (M_tail > 0) {
    q4_gdn_detail::k_q4_gdn_state_reg_tail<<<dim3(Q4_GDN_GV, 4), 128, 0, s>>>(
        q    + static_cast<size_t>(M_chunk) * Q4_GDN_GK * Q4_GDN_GD,
        k    + static_cast<size_t>(M_chunk) * Q4_GDN_GK * Q4_GDN_GD,
        v    + static_cast<size_t>(M_chunk) * Q4_GDN_GV * Q4_GDN_GD,
        beta + static_cast<size_t>(M_chunk) * Q4_GDN_GV,
        g    + static_cast<size_t>(M_chunk) * Q4_GDN_GV,
        S_state,
        core_out + static_cast<size_t>(M_chunk) * Q4_GDN_GV * Q4_GDN_GD,
        M_tail);
  }
}

inline void launch_q4_gdn_norm_sigmoid_gate_fast(
    const float* core, const float* z, const float* raw_norm_w, float* out4096,
    int T, float eps, cudaStream_t s) {
  q4_gdn_detail::k_q4_gdn_norm_sigmoid_gate_fast<<<dim3(Q4_GDN_GV / 8, T), 256, 0, s>>>(
      core, z, raw_norm_w, out4096, eps);
}

}  // namespace yskn_q4
