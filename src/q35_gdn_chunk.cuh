// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
#pragma once

// ============================================================================
// q35_gdn_chunk.cuh — Chunkwise-64 WY TF32 Tensor Core GDN Prefill (`W2-C`)
//
// Included by `q35_kernels.cu`. Gated by `YSKN_Q35_PF_CHUNK_GDN` (default 1).
// Matches `q35_state_nb_kernel` recurrence to < 5e-4 max_abs over 8K+ tokens:
//   Stage 1 (`q35_gdn_wy_stage1_kernel`):
//     - Grid: (48 heads, M/64 chunks) = 1,536 CTAs at M=2048 -> saturates all 170 SMs!
//     - Computes M = tril_strict(beta * exp(g_i - g_j) * K K^T),
//       exact FP32 T = (I + M)^{-1} via convergent 4-thread/col forward substitution,
//       A = tril_incl(exp(g_i - g_j) * Q K^T),
//       W = T @ (beta * exp(gamma) * K), U = T @ (beta * V).
//   Stage 2 (`q35_gdn_wy_stage2_kernel`):
//     - Grid: (48 heads, 4 V-col splits of 32) = 192 CTAs, 128 thr, 47.25 KB SMEM ->
//       2 CTAs/SM -> ALL 192 CTAs execute in 1 SINGLE WAVE on RTX 5090!
//     - 64x fewer sequential steps (32 chunks vs 2048 tokens), FP32 S in 32 regs/thread,
//       TF32 Tensor Core `mma.sync.aligned.m16n8k8` with 0 bank conflicts & 0 spill!
// ============================================================================

namespace {

constexpr int GDN_C = 64;
constexpr size_t GDN_S1_SMEM =
    sizeof(float) * (GDN_C * 136 + GDN_C * 68 + GDN_C * 136); // 87,040 B (85 KB)
constexpr size_t GDN_S2_SMEM =
    sizeof(float) * (GDN_C * 40 + Q35_GD * 40 + GDN_C * 68 + GDN_C); // 48,384 B (47.25 KB -> 2 CTAs/SM!)

__device__ __forceinline__ unsigned gdn_f2tf32(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  unsigned r;
  asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
  return r;
#else
  return __float_as_uint(x);
#endif
}

__device__ __forceinline__ void gdn_mma_tf32(float* d, const unsigned* a, unsigned b0, unsigned b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  (void)d; (void)a; (void)b0; (void)b1;
#endif
}

// ============================================================================
// Stage 1: Parallel Chunkwise-64 WY Factorizer (1,536 CTAs at M=2048)
// ============================================================================
__global__ void __launch_bounds__(256, 1)
q35_gdn_wy_stage1_kernel(Q35StateArgs A) {
  static_assert(GDN_S1_SMEM + 3 * GDN_C * sizeof(float) <= 101376, "GDN Stage 1 SMEM exceeds 99 KB");
  extern __shared__ __align__(16) float sm_s1[];
  __shared__ float s_g[GDN_C];
  __shared__ float s_gam[GDN_C];
  __shared__ float s_beta[GDN_C];

  float* const sBuf0 = sm_s1;                      // [64][136] (stride 136 -> 0 conflict for B-col read!)
  float* const sT    = sBuf0 + GDN_C * 136;        // [64][68]  (stride 68  -> 0 conflict for A-row read!)
  float* const sBuf2 = sT    + GDN_C * 68;         // [64][136] (holds M[64][68] then Q[64][136])
  float* const sM    = sBuf2;                      // [64][68]

  const int h    = (int)blockIdx.x;
  const int c    = (int)blockIdx.y;
  const int gk   = (A.tp == 2) ? (Q35_GK / 2) : Q35_GK;
  const int gv   = (A.tp == 2) ? (Q35_GV / 2) : Q35_GV;
  const int kh   = h / (Q35_GV / Q35_GK);
  const int t0   = c * GDN_C;
  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gi   = lane >> 2; // 0..7
  const int tig  = lane & 3;  // 0..3

  // 0. Load g, beta, K[64][128]
  if (tid < GDN_C) {
    s_g[tid]    = A.g[(size_t)(t0 + tid) * gv + h];
    s_beta[tid] = A.beta[(size_t)(t0 + tid) * gv + h];
  }
  for (int idx = tid; idx < GDN_C * (Q35_GD / 4); idx += 256) {
    const int row = idx >> 5;
    const int col4 = idx & 31;
    const float4 kv = *reinterpret_cast<const float4*>(
        A.k + ((size_t)(t0 + row) * gk + kh) * Q35_GD + col4 * 4);
    *reinterpret_cast<float4*>(sBuf0 + row * 136 + col4 * 4) = kv;
  }
  __syncthreads();

  if (tid == 0) {
    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < GDN_C; ++i) {
      acc = __fadd_rn(acc, s_g[i]);
      s_gam[i] = acc;
    }
  }
  __syncthreads();

  // 1. M = tril_strict(beta_i * exp(gamma_i - gamma_j) * (K @ K^T)) -> sM[64][68]
  // 8 warps = 4 row-blocks (16 rows each) x 2 col-blocks (32 cols each = 4 m16n8 tiles)
  const int wm = warp >> 1; // 0..3
  const int wn = warp & 1;  // 0..1
  const int r0 = 16 * wm;
  const int c0 = 32 * wn;
  {
    float acc[4][4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;

    if (r0 + 15 > c0) { // strictly below or straddling diagonal
      #pragma unroll 1
      for (int k = 0; k < Q35_GD; k += 8) {
        const unsigned a[4] = {
            gdn_f2tf32(sBuf0[(r0 + gi)     * 136 + k + tig]),
            gdn_f2tf32(sBuf0[(r0 + gi + 8) * 136 + k + tig]),
            gdn_f2tf32(sBuf0[(r0 + gi)     * 136 + k + tig + 4]),
            gdn_f2tf32(sBuf0[(r0 + gi + 8) * 136 + k + tig + 4])};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int kc = c0 + 8 * j + gi;
          const unsigned b0 = gdn_f2tf32(sBuf0[kc * 136 + k + tig]);
          const unsigned b1 = gdn_f2tf32(sBuf0[kc * 136 + k + tig + 4]);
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
      sM[ri0 * 68 + cj0] = (ri0 > cj0) ? __fmul_rn(__fmul_rn(bi0, q35_exp(__fsub_rn(gi0, gj0))), acc[j][0]) : 0.0f;
      sM[ri0 * 68 + cj1] = (ri0 > cj1) ? __fmul_rn(__fmul_rn(bi0, q35_exp(__fsub_rn(gi0, gj1))), acc[j][1]) : 0.0f;
      sM[ri1 * 68 + cj0] = (ri1 > cj0) ? __fmul_rn(__fmul_rn(bi1, q35_exp(__fsub_rn(gi1, gj0))), acc[j][2]) : 0.0f;
      sM[ri1 * 68 + cj1] = (ri1 > cj1) ? __fmul_rn(__fmul_rn(bi1, q35_exp(__fsub_rn(gi1, gj1))), acc[j][3]) : 0.0f;
    }
  }
  __syncthreads();

  // 2. Exact FP32 Forward Substitution: T = (I + M)^{-1} -> sT[64][68]
  // 256 threads = 64 columns (j = tid >> 2), 4 threads/col (sub = tid & 3).
  // Warp-uniform loop start `(j & ~7) + 1` ensures 100% convergent shuffles!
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
    for (int i = i_start; i < GDN_C; ++i) {
      float sum = 0.0f;
      const float* const m_row = sM + i * 68;
      if (i > j) {
        #pragma unroll
        for (int m = 0; m < 16; ++m) {
          const int k = 4 * m + sub;
          if (k >= j && k < i) sum = __fmaf_rn(m_row[k], tc[m], sum);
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

  // 3. Load Q[64][128] into sBuf2[64][136] & compute A = tril_incl(exp(g_i - g_j) * Q @ K^T) -> A.wy_a
  for (int idx = tid; idx < GDN_C * (Q35_GD / 4); idx += 256) {
    const int row  = idx >> 5;
    const int col4 = idx & 31;
    const float4 qv = *reinterpret_cast<const float4*>(
        A.q + ((size_t)(t0 + row) * gk + kh) * Q35_GD + col4 * 4);
    *reinterpret_cast<float4*>(sBuf2 + row * 136 + col4 * 4) = qv;
  }
  __syncthreads();

  {
    float acc[4][4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;

    if (r0 + 15 >= c0) {
      #pragma unroll 1
      for (int k = 0; k < Q35_GD; k += 8) {
        const unsigned a[4] = {
            gdn_f2tf32(sBuf2[(r0 + gi)     * 136 + k + tig]),
            gdn_f2tf32(sBuf2[(r0 + gi + 8) * 136 + k + tig]),
            gdn_f2tf32(sBuf2[(r0 + gi)     * 136 + k + tig + 4]),
            gdn_f2tf32(sBuf2[(r0 + gi + 8) * 136 + k + tig + 4])};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int kc = c0 + 8 * j + gi;
          const unsigned b0 = gdn_f2tf32(sBuf0[kc * 136 + k + tig]);
          const unsigned b1 = gdn_f2tf32(sBuf0[kc * 136 + k + tig + 4]);
          gdn_mma_tf32(acc[j], a, b0, b1);
        }
      }
    }

    float* const dst_a = A.wy_a + ((size_t)c * gv + h) * GDN_C * GDN_C;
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
      const float v00 = (ri0 >= cj0) ? __fmul_rn(q35_exp(__fsub_rn(gi0, gj0)), acc[j][0]) : 0.0f;
      const float v01 = (ri0 >= cj1) ? __fmul_rn(q35_exp(__fsub_rn(gi0, gj1)), acc[j][1]) : 0.0f;
      const float v10 = (ri1 >= cj0) ? __fmul_rn(q35_exp(__fsub_rn(gi1, gj0)), acc[j][2]) : 0.0f;
      const float v11 = (ri1 >= cj1) ? __fmul_rn(q35_exp(__fsub_rn(gi1, gj1)), acc[j][3]) : 0.0f;
      *reinterpret_cast<float2*>(dst_a + ri0 * GDN_C + cj0) = make_float2(v00, v01);
      *reinterpret_cast<float2*>(dst_a + ri1 * GDN_C + cj0) = make_float2(v10, v11);
    }
  }
  __syncthreads();

  // 4. Scale K in-place by beta_i * exp(gamma_i), compute W = T @ K_scaled -> A.wy_w
  for (int idx = tid; idx < GDN_C * (Q35_GD / 4); idx += 256) {
    const int row  = idx >> 5;
    const int col4 = idx & 31;
    const float sc = __fmul_rn(s_beta[row], q35_exp(s_gam[row]));
    float4 kv = *reinterpret_cast<const float4*>(sBuf0 + row * 136 + col4 * 4);
    kv.x = __fmul_rn(kv.x, sc); kv.y = __fmul_rn(kv.y, sc);
    kv.z = __fmul_rn(kv.z, sc); kv.w = __fmul_rn(kv.w, sc);
    *reinterpret_cast<float4*>(sBuf0 + row * 136 + col4 * 4) = kv;
  }
  __syncthreads();

  auto gemm_T_mul = [&](float* dst_mat) {
    // T is lower-triangular -> k_end = r0 + 16! Each warp owns 16 rows x 64 cols (2 passes of 32 cols)
    const int k_end = r0 + 16;
    const int c_base = 64 * wn;
    #pragma unroll
    for (int ch = 0; ch < 2; ++ch) {
      const int cc0 = c_base + 32 * ch;
      float acc[4][4];
      #pragma unroll
      for (int j = 0; j < 4; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
      #pragma unroll 1
      for (int k = 0; k < k_end; k += 8) {
        const unsigned a[4] = {
            gdn_f2tf32(sT[(r0 + gi)     * 68 + k + tig]),
            gdn_f2tf32(sT[(r0 + gi + 8) * 68 + k + tig]),
            gdn_f2tf32(sT[(r0 + gi)     * 68 + k + tig + 4]),
            gdn_f2tf32(sT[(r0 + gi + 8) * 68 + k + tig + 4])};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int col = cc0 + 8 * j + gi;
          const unsigned b0 = gdn_f2tf32(sBuf0[(k + tig)     * 136 + col]);
          const unsigned b1 = gdn_f2tf32(sBuf0[(k + tig + 4) * 136 + col]);
          gdn_mma_tf32(acc[j], a, b0, b1);
        }
      }
      const int ri0 = r0 + gi;
      const int ri1 = ri0 + 8;
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int cj = cc0 + 8 * j + 2 * tig;
        *reinterpret_cast<float2*>(dst_mat + ri0 * Q35_GD + cj) = make_float2(acc[j][0], acc[j][1]);
        *reinterpret_cast<float2*>(dst_mat + ri1 * Q35_GD + cj) = make_float2(acc[j][2], acc[j][3]);
      }
    }
  };

  gemm_T_mul(A.wy_w + ((size_t)c * gv + h) * GDN_C * Q35_GD);
  __syncthreads();

  // 5. Load beta * V into sBuf0[64][136], compute U = T @ (beta * V) -> A.wy_u
  for (int idx = tid; idx < GDN_C * (Q35_GD / 4); idx += 256) {
    const int row  = idx >> 5;
    const int col4 = idx & 31;
    const float b  = s_beta[row];
    float4 vv = *reinterpret_cast<const float4*>(
        A.v + ((size_t)(t0 + row) * gv + h) * Q35_GD + col4 * 4);
    vv.x = __fmul_rn(vv.x, b); vv.y = __fmul_rn(vv.y, b);
    vv.z = __fmul_rn(vv.z, b); vv.w = __fmul_rn(vv.w, b);
    *reinterpret_cast<float4*>(sBuf0 + row * 136 + col4 * 4) = vv;
  }
  __syncthreads();

  gemm_T_mul(A.wy_u + ((size_t)c * gv + h) * GDN_C * Q35_GD);
}

// ============================================================================
// Stage 2: Single-Wave 192-CTA Chunkwise-64 State Recurrence & Output
//   Grid: (48 heads, 4 V-col splits of 32) = 192 CTAs, 128 thr, 47.25 KB SMEM ->
//   2 CTAs/SM -> ALL 192 CTAs run concurrently in 1 wave on RTX 5090!
// ============================================================================
__global__ void __launch_bounds__(128, 2)
q35_gdn_wy_stage2_kernel(Q35StateArgs A, int n_chunks, int do_hist) {
  static_assert(GDN_S2_SMEM <= 50688, "GDN Stage 2 SMEM exceeds 2-CTA/SM 49.5 KB budget");
  extern __shared__ __align__(16) float sm_s2[];

  // Layout carefully ordered so sS + sTile form a contiguous 37,888 B region
  // that safely aliases sKT[128][68] (34,816 B) during step 4 without touching sD!
  float* const sD    = sm_s2;                      // [64][40]  = 10,240 B
  float* const sS    = sD + GDN_C * 40;            // [128][40] = 20,480 B
  float* const sTile = sS + Q35_GD * 40;           // [64][68]  = 17,408 B
  float* const s_gam = sTile + GDN_C * 68;         // [64]      =    256 B
  float* const sKT   = sS;                         // [128][68] = 34,816 B (aliases sS + sTile!)

  const int h    = (int)blockIdx.x;
  const int j0   = (int)blockIdx.y * 32;
  const int gk   = (A.tp == 2) ? (Q35_GK / 2) : Q35_GK;
  const int gv   = (A.tp == 2) ? (Q35_GV / 2) : Q35_GV;
  const int conv = (A.tp == 2) ? (Q35_CONV / 2) : Q35_CONV;
  const int kh   = h / (Q35_GV / Q35_GK);
  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm   = warp >> 1; // 0..1 (S rows: 0..63 / 64..127; D/O rows: 0..31 / 32..63)
  const int wn   = warp & 1;  // 0..1 (cols: 0..15 / 16..31)
  const int gi   = lane >> 2; // 0..7
  const int tig  = lane & 3;  // 0..3

  // Optional conv history commit (when M % 64 == 0 and n_commit == M)
  if (do_hist && A.n_commit > 0 && A.hist) {
    const int gt = ((int)blockIdx.y * (int)gridDim.x + (int)blockIdx.x) * 128 + tid;
    if (gt < conv) {
      const int n = A.n_commit;
      const uint16_t o0 = A.hist[(size_t)0 * conv + gt];
      const uint16_t o1 = A.hist[(size_t)1 * conv + gt];
      const uint16_t o2 = A.hist[(size_t)2 * conv + gt];
      auto pick_h = [&](int k) -> uint16_t {
        const int r = n - 3 + k;
        if (r >= 0) return A.mixed[(size_t)r * conv + gt];
        return (3 + r == 0) ? o0 : ((3 + r == 1) ? o1 : o2);
      };
      const uint16_t nw0 = pick_h(0);
      const uint16_t nw1 = pick_h(1);
      const uint16_t nw2 = pick_h(2);
      A.hist[(size_t)0 * conv + gt] = nw0;
      A.hist[(size_t)1 * conv + gt] = nw1;
      A.hist[(size_t)2 * conv + gt] = nw2;
    }
  }

  // Load initial state S[128][32] into FP32 registers (32 regs/thread in m16n8 layout!)
  float* const Sp = A.S + (size_t)h * Q35_GD * Q35_GD;
  float s_reg[4][2][4];
  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int sr0 = 64 * wm + 16 * r + gi;
    const int sr1 = sr0 + 8;
    #pragma unroll
    for (int q = 0; q < 2; ++q) {
      const int sc = j0 + 16 * wn + 8 * q + 2 * tig;
      const float2 v0 = *reinterpret_cast<const float2*>(Sp + (size_t)sr0 * Q35_GD + sc);
      const float2 v1 = *reinterpret_cast<const float2*>(Sp + (size_t)sr1 * Q35_GD + sc);
      s_reg[r][q][0] = v0.x; s_reg[r][q][1] = v0.y;
      s_reg[r][q][2] = v1.x; s_reg[r][q][3] = v1.y;
    }
  }

  for (int c = 0; c < n_chunks; ++c) {
    const int t0 = c * GDN_C;

    // 1. Write s_reg -> sS[128][40] & compute cumulative log-decay s_gam[0..63]
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int sr0 = 64 * wm + 16 * r + gi;
      const int sr1 = sr0 + 8;
      #pragma unroll
      for (int q = 0; q < 2; ++q) {
        const int sc = 16 * wn + 8 * q + 2 * tig;
        *reinterpret_cast<float2*>(sS + sr0 * 40 + sc) = make_float2(s_reg[r][q][0], s_reg[r][q][1]);
        *reinterpret_cast<float2*>(sS + sr1 * 40 + sc) = make_float2(s_reg[r][q][2], s_reg[r][q][3]);
      }
    }
    if (tid == 0) {
      float acc = 0.0f;
      #pragma unroll
      for (int i = 0; i < GDN_C; ++i) {
        acc = __fadd_rn(acc, A.g[(size_t)(t0 + i) * gv + h]);
        s_gam[i] = acc;
      }
    }
    __syncthreads();

    // 2. Delta = U - W @ S -> sD[64][40]
    float acc[2][2][4];
    #pragma unroll
    for (int m = 0; m < 2; ++m)
      #pragma unroll
      for (int q = 0; q < 2; ++q)
        acc[m][q][0] = acc[m][q][1] = acc[m][q][2] = acc[m][q][3] = 0.0f;

    const float* const W_base = A.wy_w + ((size_t)c * gv + h) * GDN_C * Q35_GD;
    #pragma unroll 1
    for (int khalf = 0; khalf < 2; ++khalf) {
      const int k_off = 64 * khalf;
      for (int idx = tid; idx < GDN_C * 16; idx += 128) {
        const int row  = idx >> 4;
        const int col4 = idx & 15;
        const float4 wv = *reinterpret_cast<const float4*>(W_base + row * Q35_GD + k_off + col4 * 4);
        *reinterpret_cast<float4*>(sTile + row * 68 + col4 * 4) = wv;
      }
      __syncthreads();
      #pragma unroll
      for (int k = 0; k < 64; k += 8) {
        unsigned b0[2], b1[2];
        #pragma unroll
        for (int q = 0; q < 2; ++q) {
          const int col = 16 * wn + 8 * q + gi;
          b0[q] = gdn_f2tf32(sS[(k_off + k + tig)     * 40 + col]);
          b1[q] = gdn_f2tf32(sS[(k_off + k + tig + 4) * 40 + col]);
        }
        #pragma unroll
        for (int m = 0; m < 2; ++m) {
          const int dr = 32 * wm + 16 * m + gi;
          const unsigned a[4] = {
              gdn_f2tf32(sTile[dr       * 68 + k + tig]),
              gdn_f2tf32(sTile[(dr + 8) * 68 + k + tig]),
              gdn_f2tf32(sTile[dr       * 68 + k + tig + 4]),
              gdn_f2tf32(sTile[(dr + 8) * 68 + k + tig + 4])};
          gdn_mma_tf32(acc[m][0], a, b0[0], b1[0]);
          gdn_mma_tf32(acc[m][1], a, b0[1], b1[1]);
        }
      }
      __syncthreads();
    }

    const float* const U_base = A.wy_u + ((size_t)c * gv + h) * GDN_C * Q35_GD;
    #pragma unroll
    for (int m = 0; m < 2; ++m) {
      const int dr0 = 32 * wm + 16 * m + gi;
      const int dr1 = dr0 + 8;
      #pragma unroll
      for (int q = 0; q < 2; ++q) {
        const int lc = 16 * wn + 8 * q + 2 * tig;
        const float2 u0 = *reinterpret_cast<const float2*>(U_base + dr0 * Q35_GD + j0 + lc);
        const float2 u1 = *reinterpret_cast<const float2*>(U_base + dr1 * Q35_GD + j0 + lc);
        *reinterpret_cast<float2*>(sD + dr0 * 40 + lc) = make_float2(__fsub_rn(u0.x, acc[m][q][0]), __fsub_rn(u0.y, acc[m][q][1]));
        *reinterpret_cast<float2*>(sD + dr1 * 40 + lc) = make_float2(__fsub_rn(u1.x, acc[m][q][2]), __fsub_rn(u1.y, acc[m][q][3]));
      }
    }
    __syncthreads();

    // 3. O = Q_tilde @ S + A @ Delta -> write rbf(O) to A.core
    #pragma unroll
    for (int m = 0; m < 2; ++m)
      #pragma unroll
      for (int q = 0; q < 2; ++q)
        acc[m][q][0] = acc[m][q][1] = acc[m][q][2] = acc[m][q][3] = 0.0f;

    // 3a. Q_tilde @ S (in 2 K-halves of 64)
    #pragma unroll 1
    for (int khalf = 0; khalf < 2; ++khalf) {
      const int k_off = 64 * khalf;
      for (int idx = tid; idx < GDN_C * 16; idx += 128) {
        const int row  = idx >> 4;
        const int col4 = idx & 15;
        const float eg = q35_exp(s_gam[row]);
        float4 qv = *reinterpret_cast<const float4*>(
            A.q + ((size_t)(t0 + row) * gk + kh) * Q35_GD + k_off + col4 * 4);
        qv.x = __fmul_rn(qv.x, eg); qv.y = __fmul_rn(qv.y, eg);
        qv.z = __fmul_rn(qv.z, eg); qv.w = __fmul_rn(qv.w, eg);
        *reinterpret_cast<float4*>(sTile + row * 68 + col4 * 4) = qv;
      }
      __syncthreads();
      #pragma unroll
      for (int k = 0; k < 64; k += 8) {
        unsigned b0[2], b1[2];
        #pragma unroll
        for (int q = 0; q < 2; ++q) {
          const int col = 16 * wn + 8 * q + gi;
          b0[q] = gdn_f2tf32(sS[(k_off + k + tig)     * 40 + col]);
          b1[q] = gdn_f2tf32(sS[(k_off + k + tig + 4) * 40 + col]);
        }
        #pragma unroll
        for (int m = 0; m < 2; ++m) {
          const int dr = 32 * wm + 16 * m + gi;
          const unsigned a[4] = {
              gdn_f2tf32(sTile[dr       * 68 + k + tig]),
              gdn_f2tf32(sTile[(dr + 8) * 68 + k + tig]),
              gdn_f2tf32(sTile[dr       * 68 + k + tig + 4]),
              gdn_f2tf32(sTile[(dr + 8) * 68 + k + tig + 4])};
          gdn_mma_tf32(acc[m][0], a, b0[0], b1[0]);
          gdn_mma_tf32(acc[m][1], a, b0[1], b1[1]);
        }
      }
      __syncthreads();
    }

    // 3b. + A @ Delta
    const float* const A_base = A.wy_a + ((size_t)c * gv + h) * GDN_C * GDN_C;
    for (int idx = tid; idx < GDN_C * 16; idx += 128) {
      const int row  = idx >> 4;
      const int col4 = idx & 15;
      const float4 av = *reinterpret_cast<const float4*>(A_base + row * GDN_C + col4 * 4);
      *reinterpret_cast<float4*>(sTile + row * 68 + col4 * 4) = av;
    }
    __syncthreads();

    #pragma unroll
    for (int k = 0; k < GDN_C; k += 8) {
      unsigned b0[2], b1[2];
      #pragma unroll
      for (int q = 0; q < 2; ++q) {
        const int col = 16 * wn + 8 * q + gi;
        b0[q] = gdn_f2tf32(sD[(k + tig)     * 40 + col]);
        b1[q] = gdn_f2tf32(sD[(k + tig + 4) * 40 + col]);
      }
      #pragma unroll
      for (int m = 0; m < 2; ++m) {
        const int dr = 32 * wm + 16 * m + gi;
        const unsigned a[4] = {
            gdn_f2tf32(sTile[dr       * 68 + k + tig]),
            gdn_f2tf32(sTile[(dr + 8) * 68 + k + tig]),
            gdn_f2tf32(sTile[dr       * 68 + k + tig + 4]),
            gdn_f2tf32(sTile[(dr + 8) * 68 + k + tig + 4])};
        gdn_mma_tf32(acc[m][0], a, b0[0], b1[0]);
        gdn_mma_tf32(acc[m][1], a, b0[1], b1[1]);
      }
    }

    // Write rbf(O) to A.core
    #pragma unroll
    for (int m = 0; m < 2; ++m) {
      const int dr0 = 32 * wm + 16 * m + gi;
      const int dr1 = dr0 + 8;
      float* const out0 = A.core + ((size_t)(t0 + dr0) * gv + h) * Q35_GD + j0;
      float* const out1 = A.core + ((size_t)(t0 + dr1) * gv + h) * Q35_GD + j0;
      #pragma unroll
      for (int q = 0; q < 2; ++q) {
        const int lc = 16 * wn + 8 * q + 2 * tig;
        *reinterpret_cast<float2*>(out0 + lc) = make_float2(rbf(acc[m][q][0]), rbf(acc[m][q][1]));
        *reinterpret_cast<float2*>(out1 + lc) = make_float2(rbf(acc[m][q][2]), rbf(acc[m][q][3]));
      }
    }
    __syncthreads(); // sS & sTile are now free to alias as sKT[128][68]!

    // 4. S = exp(gamma_end) * S + K_tilde^T @ Delta directly into s_reg[4][2][4]!
    const float g_end   = s_gam[GDN_C - 1];
    const float dec_end = q35_exp(g_end);
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
      #pragma unroll
      for (int q = 0; q < 2; ++q) {
        s_reg[r][q][0] = __fmul_rn(s_reg[r][q][0], dec_end);
        s_reg[r][q][1] = __fmul_rn(s_reg[r][q][1], dec_end);
        s_reg[r][q][2] = __fmul_rn(s_reg[r][q][2], dec_end);
        s_reg[r][q][3] = __fmul_rn(s_reg[r][q][3], dec_end);
      }
    }

    // Load K_tilde transposed into sKT[128][68] (safe: does not touch sD or s_gam!)
    for (int idx = tid; idx < GDN_C * (Q35_GD / 4); idx += 128) {
      const int k_tok = idx >> 5;
      const int d4    = (idx & 31) * 4;
      const float dk  = q35_exp(__fsub_rn(g_end, s_gam[k_tok]));
      const float4 kv = *reinterpret_cast<const float4*>(
          A.k + ((size_t)(t0 + k_tok) * gk + kh) * Q35_GD + d4);
      sKT[(d4 + 0) * 68 + k_tok] = __fmul_rn(kv.x, dk);
      sKT[(d4 + 1) * 68 + k_tok] = __fmul_rn(kv.y, dk);
      sKT[(d4 + 2) * 68 + k_tok] = __fmul_rn(kv.z, dk);
      sKT[(d4 + 3) * 68 + k_tok] = __fmul_rn(kv.w, dk);
    }
    __syncthreads();

    #pragma unroll
    for (int k = 0; k < GDN_C; k += 8) {
      unsigned b0[2], b1[2];
      #pragma unroll
      for (int q = 0; q < 2; ++q) {
        const int col = 16 * wn + 8 * q + gi;
        b0[q] = gdn_f2tf32(sD[(k + tig)     * 40 + col]);
        b1[q] = gdn_f2tf32(sD[(k + tig + 4) * 40 + col]);
      }
      #pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int dr = 64 * wm + 16 * r + gi;
        const unsigned a[4] = {
            gdn_f2tf32(sKT[dr       * 68 + k + tig]),
            gdn_f2tf32(sKT[(dr + 8) * 68 + k + tig]),
            gdn_f2tf32(sKT[dr       * 68 + k + tig + 4]),
            gdn_f2tf32(sKT[(dr + 8) * 68 + k + tig + 4])};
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
    for (int q = 0; q < 2; ++q) {
      const int sc = j0 + 16 * wn + 8 * q + 2 * tig;
      *reinterpret_cast<float2*>(Sp + (size_t)sr0 * Q35_GD + sc) = make_float2(s_reg[r][q][0], s_reg[r][q][1]);
      *reinterpret_cast<float2*>(Sp + (size_t)sr1 * Q35_GD + sc) = make_float2(s_reg[r][q][2], s_reg[r][q][3]);
    }
  }
}

static bool q35_gdn_chunk_try_launch(const Q35StateArgs& A, cudaStream_t st) {
  if (gpu_volta_path()) return false;
  const char* e = std::getenv("YSKN_Q35_PF_CHUNK_GDN");
  if (e && e[0] && std::atoi(e) == 0) return false;
  if (A.M < GDN_C || A.n_commit != A.M || !A.wy_w || !A.wy_u || !A.wy_a) return false;

  const int dev = q35_cur_dev();
  static int s_ready[32] = {-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1};
  if (s_ready[dev] < 0) {
    int occ1 = 0, occ2 = 0;
    bool ok1 = (cudaFuncSetAttribute(q35_gdn_wy_stage1_kernel,
                    cudaFuncAttributeMaxDynamicSharedMemorySize, (int)GDN_S1_SMEM) == cudaSuccess) &&
               (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ1, q35_gdn_wy_stage1_kernel, 256, GDN_S1_SMEM) == cudaSuccess) &&
               (occ1 >= 1);
    bool ok2 = (cudaFuncSetAttribute(q35_gdn_wy_stage2_kernel,
                    cudaFuncAttributeMaxDynamicSharedMemorySize, (int)GDN_S2_SMEM) == cudaSuccess) &&
               (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ2, q35_gdn_wy_stage2_kernel, 128, GDN_S2_SMEM) == cudaSuccess) &&
               (occ2 >= 1);
    s_ready[dev] = (ok1 && ok2) ? 1 : 0;
  }
  if (!s_ready[dev]) return false;

  const int gk       = (A.tp == 2) ? (Q35_GK / 2) : Q35_GK;
  const int gv       = (A.tp == 2) ? (Q35_GV / 2) : Q35_GV;
  const int n_chunks = A.M / GDN_C;
  const int M_chunk  = n_chunks * GDN_C;
  const int M_tail   = A.M - M_chunk;

  q35_gdn_wy_stage1_kernel<<<dim3(gv, n_chunks), 256, GDN_S1_SMEM, st>>>(A);
  q35_gdn_wy_stage2_kernel<<<dim3(gv, 4), 128, GDN_S2_SMEM, st>>>(A, n_chunks, 1);

  if (M_tail > 0) {
    // Handle remaining (< 64) tokens cleanly with existing exact scalar recurrence!
    Q35StateArgs T = A;
    T.q        = A.q    + (size_t)M_chunk * gk * Q35_GD;
    T.k        = A.k    + (size_t)M_chunk * gk * Q35_GD;
    T.v        = A.v    + (size_t)M_chunk * gv * Q35_GD;
    T.beta     = A.beta + (size_t)M_chunk * gv;
    T.g        = A.g    + (size_t)M_chunk * gv;
    T.core     = A.core + (size_t)M_chunk * gv * Q35_GD;
    T.M        = M_tail;
    T.n_commit = M_tail;
    // Note: if M_tail < 3, hist needs the last 3 tokens of the FULL M-row A.mixed!
    // Wait: if we pass full A.mixed shifted by M_chunk when M_tail >= 3, OR simply
    // let Stage 2 ALWAYS commit A.hist from full A.mixed (all M tokens are already in A.mixed!)
    // and pass T.hist = nullptr for the tail!
    T.hist     = nullptr;
    T.wy_w = T.wy_u = T.wy_a = nullptr;
    static std::atomic<uint32_t> nb_attr_mask{0};
    const uint32_t bit = 1u << dev;
    if (!(nb_attr_mask.load(std::memory_order_relaxed) & bit)) {
      cudaFuncSetAttribute(q35_state_nb_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Q35_NB_SMEM);
      nb_attr_mask.fetch_or(bit, std::memory_order_release);
    }
    q35_state_nb_kernel<<<gv, 512, Q35_NB_SMEM, st>>>(T);
  }
  return true;
}

} // anonymous namespace
