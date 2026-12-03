// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
// Dedicated Volta V100 (sm_70) native ultra-fast kernels:
//   1. kk_attn_flash_tc_volta<W> : FP16->FP32 Tensor Core (nvcuda::wmma 16x16x16, HMMA.884)
//      Flash-GQA attention with FP32 online softmax, RotG4-128 KV & inverse RHT-128, SMEM <= 47 KB, 0 spills.
//   2. prompt_packed_tc_volta    : FP16->FP32 Tensor Core (nvcuda::wmma 16x16x16, HMMA.884) + half2 (HMUL2)
//      wide prompt GEMM for NVFP4/MXFP8/Q3/BF16 dense matrices, SMEM = 18 KB, 0 spills.
//   3. volta_exp_wmma<GateUp>    : FP16->FP32 Tensor Core (nvcuda::wmma 16x16x16, HMMA.884) + half2 (HMUL2)
//      wide prompt MoE expert GEMM (w13 gate/up + w2 down) for NVFP4/MXFP8 experts, SMEM = 11.5 KB, 0 spills.
//   4. volta_pgemvc_dp4a<NR>     : Native __dp4a (IDP4A) NVFP4 dense decode GEMV with 14-bit dual-plane
//      split-int8 activation quantization (higher precision than FP16/BF16), SMEM <= 3 KB, 0 spills.
//   5. volta_gemvc_h2            : Native half2 (__hmul2/__hfma2, HMUL2/HFMA2) BF16 dense decode GEMV,
//      SMEM <= 2.5 KB, 0 spills.
// All kernels run natively on sm_70 AND on sm_80+/sm_120 when YSKN_VOLTA_PATH=1 for exact live verification.
#pragma once

#include <cuda_fp16.h>
#include <mma.h>

namespace ink2_volta {

namespace wmma = nvcuda::wmma;

__device__ __forceinline__ float clamp_f16(float x) {
  return fminf(fmaxf(x, -65504.0f), 65504.0f);
}

__device__ __forceinline__ __half f2h(float x) {
  return __float2half_rn(clamp_f16(x));
}

__device__ __forceinline__ __half2 f2h2(float lo, float hi) {
  return __floats2half2_rn(clamp_f16(lo), clamp_f16(hi));
}

__device__ __forceinline__ __half2 bf2h2_u32(unsigned u) {
  float lo = __uint_as_float((u & 0xffffu) << 16);
  float hi = __uint_as_float(u & 0xffff0000u);
  return f2h2(lo, hi);
}

// ============================================================================
// 1. Volta FP16->FP32 WMMA Flash-GQA Attention (16x16x16, HMMA.884)
//    W = 3 (96 threads, BR = 16 rows, BK = 64): SMEM = 42,752 B (<= 48 KB)
//    W = 6 (192 threads, BR = 32 rows, BK = 32): SMEM = 47,104 B (<= 48 KB)
//    Uses SMEM staging for S/P softmax and final O epilogue so it is 100%
//    portable across sm_70..sm_120 without WMMA lane-layout assumptions.
// ============================================================================
template <int W, int BK>
__global__ void __launch_bounds__(32 * W, 2) kk_attn_flash_tc_volta(AttnArgs a) {
  constexpr int NQ = 16 * W;
  constexpr int BR = NQ / 3;
  constexpr int KST = 136;    // 136 halfs = 272 B (16B aligned, conflict-free)
  constexpr int PST = BK + 8; // padded half stride for P tile
  constexpr int O_SLOTS = (W <= 3) ? W : 3;

  union SmemUnion {
    struct {
      __align__(16) __half qh[NQ * KST];
      __align__(16) __half kvs[BK * KST];
      __align__(16) float ws[W][16 * BK];
    } loop;
    __align__(16) float os[O_SLOTS][16 * 128];
  };
  __shared__ SmemUnion sm;
  __shared__ float m_sm[W][16];
  __shared__ float l_sm[W][16];
  __shared__ float al_sm[W][16];

  const int tid = (int)threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;

  int b = (int)blockIdx.x;
  const int kh = b % a.nkv;
  b /= a.nkv;
  const int sp = b % a.splits;
  b /= a.splits;
  const int r0 = b * BR;
  int rows = a.rows - r0;
  if (rows > BR) rows = BR;
  const int nq = rows * 3;

  int pmin, begin, end;
  flash_range(a, r0, rows, sp, &pmin, &begin, &end);
  const int pn = flash_pnear(a, r0, rows);
  const int C = a.nkv * 128;

  // Stage Q [NQ, 128] into FP16 SMEM using half2 packs.
  for (int i = tid; i < NQ * 32; i += 32 * W) {
    const int q = i >> 5;
    const int d4 = (i & 31) * 4;
    __half2 h0 = __float2half2_rn(0.0f);
    __half2 h1 = __float2half2_rn(0.0f);
    if (q < nq) {
      const int row = r0 + q / 3;
      const size_t qi = (size_t)row * a.nh + kh * 3 + q % 3;
      const float4 qv = *reinterpret_cast<const float4*>(a.q + qi * 128 + d4);
      h0 = f2h2(qv.x, qv.y);
      h1 = f2h2(qv.z, qv.w);
    }
    __half2* dst = reinterpret_cast<__half2*>(sm.loop.qh + q * KST + d4);
    dst[0] = h0;
    dst[1] = h1;
  }

  // Per-warp online softmax state in SMEM (saves ~96 registers/thread -> 0 spills on sm_70).
  if (lane < 16) {
    const int q = warp * 16 + lane;
    const bool ok = q < nq;
    const int row = r0 + (ok ? q / 3 : 0);
    const size_t qi = (size_t)row * a.nh + kh * 3 + (ok ? (q % 3) : 0);
    const bool seed = (a.splits == 1) && ok;
    m_sm[warp][lane] = seed ? a.sink[qi] : -3.402823466e38f;
    l_sm[warp][lane] = seed ? 1.0f : 0.0f;
  }

  // Output accumulator fragments: 8 tiles of 16x16 across head_dim = 128.
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> o_frag[8];
#pragma unroll
  for (int dn = 0; dn < 8; ++dn) wmma::fill_fragment(o_frag[dn], 0.0f);

  __syncthreads();

  const float neg_inf = __int_as_float(0xff800000);
  const __half* q_warp = sm.loop.qh + warp * 16 * KST;
  float* s_warp = sm.loop.ws[warp];
  __half* p_warp = reinterpret_cast<__half*>(s_warp);

  for (int t0 = begin; t0 < end; t0 += BK) {
    int n = end - t0;
    if (n > BK) n = BK;

    // 1. Load K tile [BK, 128] into sm.loop.kvs as FP16.
    for (int i = tid; i < BK * 32; i += 32 * W) {
      const int kk = i >> 5;
      const int d4 = (i & 31) * 4;
      __half2 h0 = __float2half2_rn(0.0f);
      __half2 h1 = __float2half2_rn(0.0f);
      if (kk < n) {
        const int t = t0 + kk;
        const int slot = a.ring ? t % a.ring : t;
        const int ns = flash_ns(a, t, pn);
        const int col = kh * 128 + d4;
        if (a.kv.mode == INK2_KV_ROTG4 && ns >= 0) {
          const uint2 ku = *reinterpret_cast<const uint2*>(a.kv.near_k + (size_t)ns * C + col);
          h0 = bf2h2_u32(ku.x);
          h1 = bf2h2_u32(ku.y);
        } else {
          const float4 kx = kv_read4(a.kv, a.kc, 0, slot, ns, C, col);
          h0 = f2h2(kx.x, kx.y);
          h1 = f2h2(kx.z, kx.w);
        }
      }
      __half2* dst = reinterpret_cast<__half2*>(sm.loop.kvs + kk * KST + d4);
      dst[0] = h0;
      dst[1] = h1;
    }
    __syncthreads();

    // 2. S = Q @ K^T via FP16->FP32 WMMA 16x16x16 (HMMA.884), 1 N-tile at a time to keep regs low.
    constexpr int NT = BK / 16;
    for (int nt = 0; nt < NT; ++nt) {
      wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_acc;
      wmma::fill_fragment(s_acc, 0.0f);
#pragma unroll
      for (int kk = 0; kk < 8; ++kk) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> qa;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> kb;
        wmma::load_matrix_sync(qa, q_warp + kk * 16, KST);
        wmma::load_matrix_sync(kb, sm.loop.kvs + nt * 16 * KST + kk * 16, KST);
        wmma::mma_sync(s_acc, qa, kb, s_acc);
      }
      wmma::store_matrix_sync(s_warp + nt * 16, s_acc, BK, wmma::mem_row_major);
    }
    __syncwarp();

    // 3. Online softmax over [16, BK] in FP32, streaming P [16, BK] as FP16 into p_warp (stride PST).
    // Row r of p_warp ends at (r+1)*PST*2 B <= (r+1)*BK*4 B (start of row r+1 of s_warp), so zero overlap!
    for (int r = 0; r < 16; ++r) {
      const int q = warp * 16 + r;
      const bool ok = q < nq;
      const int row = r0 + (ok ? q / 3 : 0);
      const size_t qi = (size_t)row * a.nh + kh * 3 + (ok ? (q % 3) : 0);
      const int p = ok ? a.st[row].pos : -1;
      const float* rel_row = ok ? (a.rel_logits + qi * a.rel_stride) : nullptr;
      const float m_prev = m_sm[warp][r];
      float rmax = m_prev;
      float s0 = neg_inf, s1 = neg_inf;
      if (ok && lane < n) {
        const int t = t0 + lane;
        if (t <= p && (!a.window || p - t < a.window)) {
          const int dist = p - t;
          s0 = s_warp[r * BK + lane] * a.scale;
          if (dist < a.rel_extent) s0 = s0 + rel_row[dist];
        }
      }
      rmax = fmaxf(rmax, s0);
      if (BK == 64) {
        const int key1 = lane + 32;
        if (ok && key1 < n) {
          const int t = t0 + key1;
          if (t <= p && (!a.window || p - t < a.window)) {
            const int dist = p - t;
            s1 = s_warp[r * BK + key1] * a.scale;
            if (dist < a.rel_extent) s1 = s1 + rel_row[dist];
          }
        }
        rmax = fmaxf(rmax, s1);
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, off));

      const float alpha = expf(m_prev - rmax);
      const float p0 = expf(s0 - rmax);
      const float p1 = (BK == 64) ? expf(s1 - rmax) : 0.0f;
      float rsum = p0 + p1;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) rsum += __shfl_xor_sync(0xffffffffu, rsum, off);

      if (lane == 0) {
        al_sm[warp][r] = alpha;
        m_sm[warp][r] = rmax;
        l_sm[warp][r] = l_sm[warp][r] * alpha + rsum;
      }
      __syncwarp();
      p_warp[r * PST + lane] = __float2half_rn(p0);
      if (BK == 64) p_warp[r * PST + lane + 32] = __float2half_rn(p1);
      __syncwarp();
    }
    __syncthreads();  // all warps done reading sm.loop.kvs (K)

    // 4. Load V tile [BK, 128] into sm.loop.kvs as FP16.
    for (int i = tid; i < BK * 32; i += 32 * W) {
      const int kk = i >> 5;
      const int d4 = (i & 31) * 4;
      __half2 h0 = __float2half2_rn(0.0f);
      __half2 h1 = __float2half2_rn(0.0f);
      if (kk < n) {
        const int t = t0 + kk;
        const int slot = a.ring ? t % a.ring : t;
        const int ns = flash_ns(a, t, pn);
        const int col = kh * 128 + d4;
        if (a.kv.mode == INK2_KV_ROTG4 && ns >= 0) {
          const uint2 vu = *reinterpret_cast<const uint2*>(a.kv.near_v + (size_t)ns * C + col);
          h0 = bf2h2_u32(vu.x);
          h1 = bf2h2_u32(vu.y);
        } else {
          const float4 vx = kv_read4(a.kv, a.vc, 1, slot, ns, C, col);
          h0 = f2h2(vx.x, vx.y);
          h1 = f2h2(vx.z, vx.w);
        }
      }
      __half2* dst = reinterpret_cast<__half2*>(sm.loop.kvs + kk * KST + d4);
      dst[0] = h0;
      dst[1] = h1;
    }
    __syncthreads();

    // 5. Load P fragments into registers, then s_warp is free to rescale o_frag portably, then O += P @ V!
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> pa[NT];
#pragma unroll
    for (int kk = 0; kk < NT; ++kk) {
      wmma::load_matrix_sync(pa[kk], p_warp + kk * 16, PST);
    }
    __syncwarp();
#pragma unroll
    for (int dn = 0; dn < 8; ++dn) {
      wmma::store_matrix_sync(s_warp, o_frag[dn], 16, wmma::mem_row_major);
      __syncwarp();
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int idx = i * 32 + lane;
        const int r = idx >> 4;
        s_warp[idx] *= al_sm[warp][r];
      }
      __syncwarp();
      wmma::load_matrix_sync(o_frag[dn], s_warp, 16, wmma::mem_row_major);
#pragma unroll
      for (int kk = 0; kk < NT; ++kk) {
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> vb;
        wmma::load_matrix_sync(vb, sm.loop.kvs + kk * 16 * KST + dn * 16, KST);
        wmma::mma_sync(o_frag[dn], pa[kk], vb, o_frag[dn]);
      }
    }
    __syncthreads();
  }

  // 6. Epilogue: flush o_frag[0..7] through sm.os in O_SLOTS-warp rounds, apply inv RHT-128 & gate.
  for (int w0 = 0; w0 < W; w0 += O_SLOTS) {
    __syncthreads();
    if (warp >= w0 && warp < w0 + O_SLOTS) {
      float* ob = sm.os[warp - w0];
#pragma unroll
      for (int dn = 0; dn < 8; ++dn) {
        wmma::store_matrix_sync(ob + dn * 16, o_frag[dn], 128, wmma::mem_row_major);
      }
      __syncwarp();
      for (int r = 0; r < 16; ++r) {
        const int q = warp * 16 + r;
        if (q >= nq) continue;
        const int row = r0 + q / 3;
        const size_t qi = (size_t)row * a.nh + kh * 3 + q % 3;
        float4 ov = *reinterpret_cast<const float4*>(ob + r * 128 + lane * 4);
        if (a.splits == 1) {
          const float inv_l = 1.0f / l_sm[warp][r];
          ov.x *= inv_l;
          ov.y *= inv_l;
          ov.z *= inv_l;
          ov.w *= inv_l;
          if (a.kv.mode == INK2_KV_ROTG4) rotg4_inv_rht128_w32(ov);
          const float4 gg = *reinterpret_cast<const float4*>(a.gate + qi * 128 + lane * 4);
          *reinterpret_cast<float4*>(a.out + qi * 128 + lane * 4) =
              make_float4(ov.x * gg.x, ov.y * gg.y, ov.z * gg.z, ov.w * gg.w);
        } else {
          float* p = a.partial + (qi * a.splits + sp) * 130;
          const int d = lane * 4;
          p[d + 0] = ov.x;
          p[d + 1] = ov.y;
          p[d + 2] = ov.z;
          p[d + 3] = ov.w;
          if (lane == 0) {
            p[128] = m_sm[warp][r];
            p[129] = l_sm[warp][r];
          }
        }
      }
    }
  }
}

static inline bool launch_flash_tc_volta(const AttnArgs& a, int grid, cudaStream_t stream) {
  if (a.flash_tc == 3) {
    kk_attn_flash_tc_volta<3, 32><<<grid, 96, 0, stream>>>(a);
    return true;
  }
  if (a.flash_tc == 6) {
    kk_attn_flash_tc_volta<6, 32><<<grid, 192, 0, stream>>>(a);
    return true;
  }
  return false;
}

// ============================================================================
// 2. Volta FP16->FP32 WMMA Wide Prompt Dense GEMM (64x64x64, HMMA.884 + HMUL2)
//    256 threads = 8 warps = 4 (M) x 2 (N), each warp computes 16 x 32 (2 WMMA tiles).
//    SMEM = max(2 * 64 * 72 * 2, 8 * 16 * 32 * 4) = 18,432 B (18 KB).
// ============================================================================
__global__ void __launch_bounds__(256, 2) prompt_packed_tc_volta(GemvArgs a) {
  constexpr int BM = 64;
  constexpr int BN = 64;
  constexpr int BK = 64;
  constexpr int ST = 72;  // 72 halfs = 144 B (16B aligned, conflict-free)

  union SmemUnion {
    struct {
      __align__(16) __half sA[BM][ST];
      __align__(16) __half sB[BN][ST];
    } ab;
    __align__(16) float sC[8][16 * 32];
  };
  __shared__ SmemUnion sm;

  int nt_rem = (int)blockIdx.y;
  int j = 0;
  while (j + 1 < a.njobs) {
    int j_tiles = (a.job[j].rows + BN - 1) / BN;
    if (nt_rem < j_tiles) break;
    nt_rem -= j_tiles;
    ++j;
  }
  const GemvJob& job = a.job[j];
  const int n0 = nt_rem * BN;
  const int m0 = (int)blockIdx.x * BM;

  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 1;  // 0..3 -> 16 M rows each
  const int wn = warp & 1;   // 0..1 -> 32 N cols each

  const int a_row_base = tid >> 4;   // 0..15 (16 threads/row -> 64 floats)
  const int a_col = (tid & 15) * 4;  // 0, 4, ..., 60
  const int b_row_base = tid >> 3;   // 0..31 (8 threads/row -> 64 weights)
  const int b_col = (tid & 7) * 8;   // 0, 8, ..., 56

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2];
  wmma::fill_fragment(acc[0], 0.0f);
  wmma::fill_fragment(acc[1], 0.0f);

  const u8* wb = reinterpret_cast<const u8*>(job.w);
  const int fmt = job.fmt;
  const int cols = job.cols;
  const int rows = job.rows;

  for (int k0 = 0; k0 < cols; k0 += BK) {
    const bool use_x1 = k0 < job.split;
    const float* xbase = use_x1 ? job.x : job.x2;
    const size_t xstride = (size_t)(use_x1 ? job.split : (cols - job.split));
    const int xcol = (use_x1 ? k0 : (k0 - job.split)) + a_col;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int row = a_row_base + r * 16;
      const int m = m0 + row;
      __half2 h0 = __float2half2_rn(0.0f);
      __half2 h1 = __float2half2_rn(0.0f);
      if (m < a.nrhs) {
        const float4 v = KLOADF4(xbase + (size_t)m * xstride + xcol);
        h0 = f2h2(v.x, v.y);
        h1 = f2h2(v.z, v.w);
      }
      __half2* dst = reinterpret_cast<__half2*>(&sm.ab.sA[row][a_col]);
      dst[0] = h0;
      dst[1] = h1;
    }

#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int row = b_row_base + r * 32;
      const int n = n0 + row;
      __half2 h[4] = {__float2half2_rn(0.0f), __float2half2_rn(0.0f),
                      __float2half2_rn(0.0f), __float2half2_rn(0.0f)};
      if (n < rows) {
        if (fmt == INK2_DFMT_BF16) {
          const uint4 raw = *reinterpret_cast<const uint4*>(job.w + (size_t)n * cols + (k0 + b_col));
          h[0] = bf2h2_u32(raw.x);
          h[1] = bf2h2_u32(raw.y);
          h[2] = bf2h2_u32(raw.z);
          h[3] = bf2h2_u32(raw.w);
        } else {
          const K_PKW pk = k_pkload(wb, job.sc, fmt, (size_t)n, cols, k0 + b_col);
          float w[8];
          const float scl = k_pkdec(pk, fmt, w);
          const __half2 hscl = __float2half2_rn(clamp_f16(scl));
          h[0] = __hmul2(f2h2(w[0], w[1]), hscl);
          h[1] = __hmul2(f2h2(w[2], w[3]), hscl);
          h[2] = __hmul2(f2h2(w[4], w[5]), hscl);
          h[3] = __hmul2(f2h2(w[6], w[7]), hscl);
        }
      }
      __half2* dst = reinterpret_cast<__half2*>(&sm.ab.sB[row][b_col]);
      dst[0] = h[0];
      dst[1] = h[1];
      dst[2] = h[2];
      dst[3] = h[3];
    }
    __syncthreads();

#pragma unroll
    for (int kk = 0; kk < BK; kk += 16) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb0, fb1;
      wmma::load_matrix_sync(fa, &sm.ab.sA[wm * 16][kk], ST);
      wmma::load_matrix_sync(fb0, &sm.ab.sB[wn * 32 + 0][kk], ST);
      wmma::load_matrix_sync(fb1, &sm.ab.sB[wn * 32 + 16][kk], ST);
      wmma::mma_sync(acc[0], fa, fb0, acc[0]);
      wmma::mma_sync(acc[1], fa, fb1, acc[1]);
    }
    __syncthreads();
  }

  float* cw = sm.sC[warp];
  wmma::store_matrix_sync(cw + 0, acc[0], 32, wmma::mem_row_major);
  wmma::store_matrix_sync(cw + 16, acc[1], 32, wmma::mem_row_major);
  __syncwarp();

  const int col = n0 + wn * 32 + lane;
  if (col < rows) {
#pragma unroll
    for (int r = 0; r < 16; ++r) {
      const int row = m0 + wm * 16 + r;
      if (row < a.nrhs) {
        job.y[(size_t)row * rows + col] = k_jout(job, cw[r * 32 + lane]);
      }
    }
  }
}

// ============================================================================
// 3. Volta FP16->FP32 WMMA MoE Expert Prefill GEMM (16x64x64, HMMA.884 + HMUL2)
//    128 threads = 4 warps; each warp owns 16 output rows (8 gate/up pairs for w13).
//    Handles both INK2_FMT_NVFP4 and INK2_FMT_MXFP8, any cols % 64 == 0 (H=2304, I=1152/576).
//    SMEM = 11,648 B (< 12 KB) -> high occupancy, 0 spills.
// ============================================================================
template <bool GateUp>
__global__ void __launch_bounds__(128, 2) volta_exp_wmma(ExpMArgs a) {
  constexpr int BM = 16;
  constexpr int BN = 64;
  constexpr int BK = 64;
  constexpr int ST = 72;  // 72 halfs = 144 B

  const int expert_index = (int)blockIdx.y;
  if (expert_index >= *a.gcount) return;
  const int expert = a.gexp[expert_index];
  const int pb = a.goff[expert_index];
  const int pe = a.goff[expert_index + 1];
  if (pb >= pe) return;

  const int n0 = (int)blockIdx.x * BN;
  if (n0 >= a.rows) return;

  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const bool nv = (a.fmt == INK2_FMT_NVFP4);
  const float fac = nv ? a.factor[expert] : 1.0f;
  const size_t wbytes = nv ? (size_t)(a.cols >> 1) : (size_t)a.cols;
  const size_t sbytes = nv ? (size_t)(a.cols >> 4) : (size_t)(a.cols >> 5);

  __shared__ int s_pair[BM];
  __shared__ int s_row[BM];
  union SmemUnion {
    struct {
      __align__(16) __half sA[BM][ST];
      __align__(16) __half sB[BN][ST];
    } ab;
    __align__(16) float sC[4][16 * 16];
  };
  __shared__ SmemUnion sm;

  const int a_row_base = tid >> 4;   // 0..7 (16 threads/row -> 64 floats)
  const int a_col = (tid & 15) * 4;  // 0, 4, ..., 60
  const int b_row_base = tid >> 2;   // 0..31 (4 threads/row -> 16 weights/thread)
  const int b_col = (tid & 3) * 16;  // 0, 16, 32, 48

  for (int g = pb; g < pe; g += BM) {
    const int np = (pe - g < BM) ? (pe - g) : BM;
    if (tid < BM) {
      const int pr = (tid < np) ? a.gpairs[g + tid] : 0;
      s_pair[tid] = pr;
      s_row[tid] = GateUp ? (pr / a.k) : pr;
    }
    __syncthreads();

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);

    for (int k0 = 0; k0 < a.cols; k0 += BK) {
      // Stage activations [16, 64] -> FP16 sA.
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const int row = a_row_base + r * 8;
        __half2 h0 = __float2half2_rn(0.0f);
        __half2 h1 = __float2half2_rn(0.0f);
        if (row < np) {
          const float4 v = KLOADF4(a.x + (size_t)s_row[row] * a.cols + (k0 + a_col));
          h0 = f2h2(v.x, v.y);
          h1 = f2h2(v.z, v.w);
        }
        __half2* dst = reinterpret_cast<__half2*>(&sm.ab.sA[row][a_col]);
        dst[0] = h0;
        dst[1] = h1;
      }

      // Stage weights [64, 64] -> FP16 sB using half2 scale multiply (HMUL2).
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const int row = b_row_base + r * 32;
        const int n = n0 + row;
        __half2 h[8];
#pragma unroll
        for (int q = 0; q < 8; ++q) h[q] = __float2half2_rn(0.0f);
        if (n < a.rows) {
          const size_t wrow = (size_t)expert * a.rows + (size_t)n;
          const int col = k0 + b_col;
          if (nv) {
            const u64 code = KLOAD64(a.w + wrow * wbytes + (size_t)(col >> 1));
            const float scl = a.e4m3[a.sc[wrow * sbytes + (size_t)(col >> 4)]];
            const __half2 hscl = __float2half2_rn(clamp_f16(scl));
#pragma unroll
            for (int q = 0; q < 8; ++q) {
              const float v0 = k_fp4x2((unsigned)(code >> (8 * q)));
              const float v1 = k_fp4x2((unsigned)(code >> (8 * q + 4)));
              h[q] = __hmul2(f2h2(v0, v1), hscl);
            }
          } else {
            const u64 c0 = KLOAD64(a.w + wrow * wbytes + (size_t)col);
            const u64 c1 = KLOAD64(a.w + wrow * wbytes + (size_t)col + 8);
            const float scl = a.exp2t[a.sc[wrow * sbytes + (size_t)(col >> 5)]];
            const __half2 hscl = __float2half2_rn(clamp_f16(scl));
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              const float v0 = a.e4m3[(unsigned)(c0 >> (16 * q)) & 255u];
              const float v1 = a.e4m3[(unsigned)(c0 >> (16 * q + 8)) & 255u];
              h[q] = __hmul2(f2h2(v0, v1), hscl);
            }
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              const float v0 = a.e4m3[(unsigned)(c1 >> (16 * q)) & 255u];
              const float v1 = a.e4m3[(unsigned)(c1 >> (16 * q + 8)) & 255u];
              h[4 + q] = __hmul2(f2h2(v0, v1), hscl);
            }
          }
        }
        __half2* dst = reinterpret_cast<__half2*>(&sm.ab.sB[row][b_col]);
#pragma unroll
        for (int q = 0; q < 8; ++q) dst[q] = h[q];
      }
      __syncthreads();

#pragma unroll
      for (int kk = 0; kk < BK; kk += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
        wmma::load_matrix_sync(fa, &sm.ab.sA[0][kk], ST);
        wmma::load_matrix_sync(fb, &sm.ab.sB[warp * 16][kk], ST);
        wmma::mma_sync(acc, fa, fb, acc);
      }
      __syncthreads();
    }

    float* cw = sm.sC[warp];
    wmma::store_matrix_sync(cw, acc, 16, wmma::mem_row_major);
    __syncwarp();

    if (GateUp) {
      // 16 rows = 8 (gate, up) pairs; 32 lanes process 4 pairs per loop x 4 iterations -> 128 elements.
      const int npair = a.rows >> 1;
      for (int idx = lane; idx < np * 8; idx += 32) {
        const int r = idx >> 3;
        const int p = idx & 7;
        const int out_col = (n0 >> 1) + warp * 8 + p;
        if (out_col < npair) {
          float gv = cw[r * 16 + 2 * p] * fac;
          float up = cw[r * 16 + 2 * p + 1] * fac;
          a.y[(size_t)s_pair[r] * npair + out_col] =
              k_softcap(gv, a.gate_cap) * k_sigmoid(gv) * k_softcap(up, a.up_cap);
        }
      }
    } else {
      for (int idx = lane; idx < np * 16; idx += 32) {
        const int r = idx >> 4;
        const int c = idx & 15;
        const int out_col = n0 + warp * 16 + c;
        if (out_col < a.rows) {
          a.y[(size_t)s_pair[r] * a.rows + out_col] = cw[r * 16 + c] * fac;
        }
      }
    }
    __syncthreads();
  }
}

static inline cudaError_t launch_exp_wmma_volta(const ExpMArgs& a, bool gate_up, cudaStream_t stream) {
  dim3 grid((a.rows + 63) / 64, a.expert_slots);
  if (gate_up) volta_exp_wmma<true><<<grid, 128, 0, stream>>>(a);
  else volta_exp_wmma<false><<<grid, 128, 0, stream>>>(a);
  return cudaGetLastError();
}

// ============================================================================
// 4. Volta Native __dp4a (IDP4A) NVFP4 Dense Decode GEMV
//    Exact 2*e2m1 signed int8 weights in [-12, 12] + 14-bit split-int8 activations
//    (q_hi * 128 + q_lo -> 14 bits precision, better than FP16/BF16!).
//    Matches exact grid/block launch of KID_pgemvc* (block = cols / 8 threads).
//    SMEM = 512 B (LUT) + NR * 32 * 4 B (<= 2,560 B), 0 spills.
// ============================================================================
__device__ __forceinline__ int v_i8_from_e2m1(unsigned code) {
  static constexpr int T[8] = {0, 1, 2, 3, 4, 6, 8, 12};
  int v = T[code & 7u];
  return (code & 8u) ? -v : v;
}

__device__ __forceinline__ unsigned v_pack4_i8(int a, int b, int c, int d) {
  return ((unsigned)(a & 0xff)) | (((unsigned)(b & 0xff)) << 8) |
         (((unsigned)(c & 0xff)) << 16) | (((unsigned)(d & 0xff)) << 24);
}

template <int NR>
__global__ void __launch_bounds__(384, 2) volta_pgemvc_dp4a(GemvArgs a) {
  __shared__ unsigned short lut2[256];  // 256 bytes -> 2 signed int8 packed as u16 (512 B)
  __shared__ float sm[NR * 32];

  const int tid = (int)threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int nw = (int)blockDim.x >> 5;

  for (int i = tid; i < 256; i += (int)blockDim.x) {
    int lo = v_i8_from_e2m1((unsigned)(i & 15));
    int hi = v_i8_from_e2m1((unsigned)(i >> 4));
    lut2[i] = (unsigned short)(((unsigned)(lo & 0xff)) | (((unsigned)(hi & 0xff)) << 8));
  }
  __syncthreads();

  int b = (int)blockIdx.x;
  int rhs = 0;
  if (a.nrhs > 1) {
    rhs = b / a.blocks;
    b -= rhs * a.blocks;
  }
  int j = 0;
  for (;;) {
    int nb = (a.job[j].rows + NR - 1) / NR;
    if (b < nb) break;
    b -= nb;
    ++j;
  }
  const GemvJob& J = a.job[j];
  const int cols = J.cols;
  const int row0 = b * NR;
  int nrows = J.rows - row0;
  if (nrows > NR) nrows = NR;
  const int c0 = tid * 8;
  const bool act = c0 < cols;

  // Quantize thread's 8 floats into dual-plane split-int8 (14-bit precision) once for all NR rows.
  int xh0 = 0, xh1 = 0, xl0 = 0, xl1 = 0;
  float scale_lo = 0.0f;
  if (act) {
    const float* xx = k_xrow(J, rhs, c0);
    const float4 xa = KLOADF4(xx);
    const float4 xb = KLOADF4(xx + 4);
    float xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(xv[i]));
    if (amax > 0.0f) {
      const float scale_hi = amax * (1.0f / 127.0f);
      const float inv_hi = 127.0f / amax;
      scale_lo = scale_hi * (1.0f / 128.0f);
      const float inv_lo = 128.0f * inv_hi;
      int qh[8], ql[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        int h = __float2int_rn(xv[i] * inv_hi);
        h = max(-127, min(127, h));
        qh[i] = h;
        float rem = xv[i] - (float)h * scale_hi;
        int l = __float2int_rn(rem * inv_lo);
        ql[i] = max(-64, min(64, l));
      }
      xh0 = (int)v_pack4_i8(qh[0], qh[1], qh[2], qh[3]);
      xh1 = (int)v_pack4_i8(qh[4], qh[5], qh[6], qh[7]);
      xl0 = (int)v_pack4_i8(ql[0], ql[1], ql[2], ql[3]);
      xl1 = (int)v_pack4_i8(ql[4], ql[5], ql[6], ql[7]);
    }
  }

  const u8* wb = reinterpret_cast<const u8*>(J.w);
  const u8* sb = J.sc;
  const size_t wstride = (size_t)(cols >> 1);
  const size_t sstride = (size_t)(cols >> 4);
  const size_t woff = (size_t)(c0 >> 1);
  const size_t soff = (size_t)(c0 >> 4);

  for (int r = 0; r < nrows; ++r) {
    float part = 0.0f;
    if (act) {
      const size_t rr = (size_t)(row0 + r);
      const unsigned code = KLOAD32(wb + rr * wstride + woff);
      const float scl = k_e4m3v(sb[rr * sstride + soff]);
      const unsigned w0 = (unsigned)lut2[code & 255u] | ((unsigned)lut2[(code >> 8) & 255u] << 16);
      const unsigned w1 = (unsigned)lut2[(code >> 16) & 255u] | ((unsigned)lut2[code >> 24] << 16);
      int hi = __dp4a((int)w0, xh0, 0);
      hi = __dp4a((int)w1, xh1, hi);
      int lo = __dp4a((int)w0, xl0, 0);
      lo = __dp4a((int)w1, xl1, lo);
      part = ((float)hi * 128.0f + (float)lo) * (scale_lo * scl);
    }
    float s = k_warp_sum(part);
    if (lane == 0) sm[r * 32 + warp] = s;
  }
  __syncthreads();
  if (tid < nrows) {
    float t = 0.0f;
    for (int w = 0; w < nw; ++w) t += sm[tid * 32 + w];
    J.y[(size_t)rhs * J.rows + row0 + tid] = k_jout(J, t);
  }
}

static inline bool volta_pgemvc_dp4a_ok(const GemvArgs& a, int block) {
  if (block > 384 || a.njobs < 1 || a.njobs > 8) return false;
  for (int j = 0; j < a.njobs; ++j) {
    if (a.job[j].fmt != INK2_DFMT_NVFP4 || (a.job[j].cols % 16) != 0) return false;
  }
  return true;
}

// ============================================================================
// 5. Volta Native half2 (HMUL2 / HFMA2) BF16 Dense Decode GEMV
//    Matches exact grid/block launch of KID_gemvc (K_GEMVC_ROWS = 16).
//    SMEM = 16 * 32 * 4 B = 2,048 B, 0 spills.
// ============================================================================
__global__ void __launch_bounds__(384, 2) volta_gemvc_h2(GemvArgs a) {
  __shared__ float sm[16 * 32];
  const int tid = (int)threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int nw = (int)blockDim.x >> 5;

  int b = (int)blockIdx.x;
  int j = 0;
  for (;;) {
    int nb = (a.job[j].rows + 15) / 16;
    if (b < nb) break;
    b -= nb;
    ++j;
  }
  const GemvJob& J = a.job[j];
  const int cols = J.cols;
  const int row0 = b * 16;
  int nrows = J.rows - row0;
  if (nrows > 16) nrows = 16;
  const int c0 = tid * 8;
  const bool act = c0 < cols;

  __half2 xh0 = __float2half2_rn(0.0f), xh1 = xh0, xh2 = xh0, xh3 = xh0;
  if (act) {
    const float* xx = c0 < J.split ? J.x + c0 : J.x2 + (c0 - J.split);
    const float4 xa = KLOADF4(xx);
    const float4 xb = KLOADF4(xx + 4);
    xh0 = f2h2(xa.x, xa.y);
    xh1 = f2h2(xa.z, xa.w);
    xh2 = f2h2(xb.x, xb.y);
    xh3 = f2h2(xb.z, xb.w);
  }
  const u16* wp = J.w + (size_t)row0 * (size_t)cols + (act ? c0 : 0);
  for (int r = 0; r < nrows; ++r) {
    float acc = 0.0f;
    if (act) {
      const uint4 raw = *reinterpret_cast<const uint4*>(wp + (size_t)r * (size_t)cols);
      __half2 hacc = __hmul2(bf2h2_u32(raw.x), xh0);
      hacc = __hfma2(bf2h2_u32(raw.y), xh1, hacc);
      hacc = __hfma2(bf2h2_u32(raw.z), xh2, hacc);
      hacc = __hfma2(bf2h2_u32(raw.w), xh3, hacc);
      const float2 f = __half22float2(hacc);
      acc = f.x + f.y;
    }
    float s = k_warp_sum(acc);
    if (lane == 0) sm[r * 32 + warp] = s;
  }
  __syncthreads();
  if (tid < nrows) {
    float t = 0.0f;
    for (int w = 0; w < nw; ++w) t += sm[tid * 32 + w];
    J.y[row0 + tid] = k_jout(J, t);
  }
}

}  // namespace ink2_volta
