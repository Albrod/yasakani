// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
// ============================================================================
// yskn_rdna_kernels.hpp — Dual-Compilable Wave32 Compute Kernels for:
//   - AMD RDNA 3 (gfx1100, Radeon RX 7900 XTX) & RDNA 4 (gfx1201, RX 9070 XT) via HIP
//   - NVIDIA CUDA (Volta sm_70 through Blackwell sm_120) for shared-source verification
//
// ALL 7 core YASAKANI primitives (Qwen3.8-27B + Inkling-2 Mini + TP=2):
//   1. lnord_rdna_dp4a_kernel<K, MT, XSM>  (K=4,6,8,10; MT=1,4,8; 8.2 KB LDS; v_dot4_i32)
//   2. lnord_rdna_wmma_kernel<K, MT, XSM>  (K=4,6,8,10; MT=16,32; 20.2 KB LDS; v_wmma_f32_16x16x16_f16)
//   3. g6_rdna_wmma_kernel<EXACT>          (BM=64,BN=128,BK=64; 36.0 KB LDS; v_wmma_f32_16x16x16_f16)
//   4. rotg4_rdna_decode_kernel            (M<=2; 34.5 KB LDS; half2 v_pk_mul_f16)
//   5. rotg4_rdna_fa2_kernel               (BQ=8/BM=48,BN=32; 53.5 KB LDS <= 64 KB; v_wmma + fused WHT/gate)
//   6. tp2_rdna_{allreduce_i64,amax,argmax} (2-GPU exact-sum TP=2 for dual RX 7900 XTX / RX 9070 XT)
//   7. ink2_rdna_pgemvc_dp4a_kernel        (Inkling-2 Mini packed INT8 GEMV via v_dot4_i32)
// ============================================================================
#pragma once

#include "../gpu_compat.hpp"
#include <cmath>
#include <cstdint>

namespace yskn_rdna {

using namespace yskn_gpu;

// ----------------------------------------------------------------------------
// Portable POD descriptors (mirrors TensorDev / GemvLaunch / RotG4 / TP=2)
// ----------------------------------------------------------------------------
struct RdnaTensor {
  const uint4*    lno;
  const uint16_t* lut8;
  const float*    tau;
  int             N;
  int             Kc;
  int             k_bits;
  int             n_workers;
};

struct RdnaGemvArgs {
  RdnaTensor    t;
  float*        part;      // int64* when xsum != 0
  const int8_t* qx;
  const float*  alpha;
  const float*  amax_in;   // optional global row-amax for bit-exact TP=2
  float*        us_out;
  int           M;
  int           xsum;
  int           xsm_part;
};

struct RdnaG6Args {
  const uint4*  w8;        // predecoded int8 weight blocks (mt_predecode2 layout)
  const int8_t* qx;
  const float*  alpha;
  float*        y;
  float*        us_out;
  int           M;
  int           N;
  int           Kc;
};

struct RdnaRotG4DecodeArgs {
  const uint16_t* q16;       // [M, nh, 256] BF16
  const uint8_t*  kp;        // [kvh, max_ctx, 128]
  const uint8_t*  vp;        // [kvh, max_ctx, 128]
  const uint16_t* kps_bf16;  // [kvh, max_ctx, 4]
  const uint16_t* vps_bf16;  // [kvh, max_ctx, 4]
  const uint16_t* ksink;
  const uint16_t* vsink;
  float*          pm;        // [M, splits, nh]
  float*          pl;        // [M, splits, nh]
  float*          pacc;      // [M, splits, nh, 256]
  int             M;
  int             base;
  int             max_ctx;
  int             splits;
  int             sink_n;
  int             sink_cap;
  int             tp;        // 1 (24/4 heads) or 2 (12/2 heads)
};

struct RdnaRotG4Fa2Args {
  const uint16_t* q16;        // [M, nh, 256] BF16
  const uint16_t* gate16;     // [M, nh, 256] BF16
  const uint8_t*  kp;         // [kvh, max_ctx, 128]
  const uint8_t*  vp;         // [kvh, max_ctx, 128]
  const uint16_t* kps_bf16;   // [kvh, max_ctx, 4]
  const uint16_t* vps_bf16;   // [kvh, max_ctx, 4]
  const uint16_t* ksink;
  const uint16_t* vsink;
  const float*    d_wo_gain;  // [kvh, 256]
  const float*    d_mu_v_raw; // [kvh, 256]
  const int8_t*   sg_in;      // [nh/2, 512]
  int8_t*         qx;         // [M, nh*256]
  float*          alpha;      // [M, nh/2]
  int             M;
  int             base;
  int             max_ctx;
  int             sink_n;
  int             sink_cap;
  int             tp;
};

struct RdnaInk2GemvArgs {
  const int8_t*  w_q8;    // [N, K] row-major INT8
  const float*   w_sc;    // [N, K/64] per-64-elem weight scales
  const int8_t*  x_q8;    // [M, K] row-major INT8
  const float*   x_sc;    // [M, K/64] per-64-elem act scales
  float*         y;       // [M, N] FP32 output
  int            M;
  int            N;
  int            K;
};

// ----------------------------------------------------------------------------
// Shared LNORD bit-field helpers (exact match to lnord.cu / lnord_volta.cuh)
// ----------------------------------------------------------------------------
template <int K>
__device__ __forceinline__ unsigned rdna_lno_field(const unsigned* w, int i) {
  constexpr int FB = 4 * K;
  const int bit = FB * i, wi = bit >> 5, sh = bit & 31;
  unsigned v = w[wi] >> sh;
  if (sh + FB > 32) v |= w[wi + 1] << (32 - sh);
  if constexpr (FB >= 32) return v;
  else return v & ((1u << FB) - 1u);
}

__device__ __forceinline__ unsigned rdna_lno10_win(const unsigned* r, int o) {
  const int wi = o >> 5, sh = o & 31;
  return (sh <= 20 ? (r[wi] >> sh) : yskn_funnelshift_r(r[wi], r[wi + 1], sh)) & 0xFFFu;
}

__device__ __forceinline__ long long rdna_xsm_A(float alpha, float rm) {
  return static_cast<long long>(yskn_f2i_rn(yskn_fmul_rn(alpha, rm)));
}

template <int MT>
__device__ __forceinline__ void rdna_init_xsm_scales(
    const RdnaGemvArgs& P, int G, float* s_rm) {
  const int tid = threadIdx.x;
  const int M = P.M;
  for (int r = tid; r < MT; r += blockDim.x) {
    float m = 0.f;
    if (r < M) {
      if (P.amax_in) {
        m = YSKN_LDG(P.amax_in + r);
      } else {
        const float* const al = P.alpha + static_cast<size_t>(r) * G;
        for (int gx = 0; gx < G; ++gx) m = fmaxf(m, YSKN_LDG(al + gx));
      }
      if (blockIdx.x == 0 && blockIdx.y == 0 && P.us_out) {
        P.us_out[r] = ldexpf(m, -24);
      }
    }
    s_rm[r] = m > 0.f ? yskn_fdiv_rn(16777216.f, m) : 0.f;
  }
}

// ============================================================================
// 1. LNORD RDNA 3/4 Wave32 DP4A GEMV (M = 1..8, K = 4,6,8,10, 8.2 KB LDS)
//    Emits native `v_dot4_i32_iu8` on RDNA 3/4 and `IDP.4A.S8.S8` on CUDA!
// ============================================================================
constexpr int R_UW = 4; // 4 Wave32 waves = 128 threads = 64 output cols/workgroup

template <int K, int MT, bool XSM>
__global__ void __launch_bounds__(R_UW * 32)
lnord_rdna_dp4a_kernel(RdnaGemvArgs P) {
  constexpr int NU = K / 2, T = 12 - K, TS = 3 * K - 12;
  constexpr unsigned PM = (1u << (2 * K)) - 1u, TM = (1u << T) - 1u;

  __shared__ __align__(16) uint16_t s_lut[4096]; // 8,192 B
  __shared__ float s_rm[MT];                     // 4..32 B

  const RdnaTensor& t = P.t;
  const int N = t.N, Kc = t.Kc, G = Kc / 512, nw = t.n_workers, M = P.M;
  const int worker = static_cast<int>(blockIdx.y);
  if (worker >= nw) return;

  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int gi = lane >> 2, tig = lane & 3;
  const int tile = static_cast<int>(blockIdx.x) * R_UW + warp;
  const int ntiles = N / 16;
  const bool active = tile < ntiles;
  const int ng = (worker < G && worker < nw) ? (G - worker + nw - 1) / nw : 0;
  const int nblk = 2 * ng;
  if (nblk == 0) return;

  for (int i = threadIdx.x; i < 512; i += blockDim.x) {
    reinterpret_cast<uint4*>(s_lut)[i] = YSKN_LDG(reinterpret_cast<const uint4*>(t.lut8) + i);
  }
  if constexpr (XSM) rdna_init_xsm_scales<MT>(P, G, s_rm);
  __syncthreads();
  if (!active) return;

  const uint4* const sp = t.lno + static_cast<size_t>(tile) * G * 2 * NU * 32 + lane;
  auto boff = [&](int bi) -> size_t {
    return static_cast<size_t>((worker + (bi >> 1) * nw) * 2 + (bi & 1)) * (NU * 32);
  };
  const int src = (lane & ~3) | ((tig + 3) & 3);
  auto pair_a = [&](unsigned p, unsigned q) -> unsigned {
    const unsigned W = q | (p << T);
    return unsigned(s_lut[W & 0xFFFu]) | (unsigned(s_lut[(W >> K) & 0xFFFu]) << 16);
  };

  float pacc0[MT], pacc1[MT];
  long long acc0[XSM ? MT : 1], acc1[XSM ? MT : 1];
  int d0[MT], d1[MT];
  float rm_reg[XSM ? MT : 1];
  #pragma unroll
  for (int r = 0; r < MT; ++r) {
    pacc0[r] = 0.f; pacc1[r] = 0.f;
    d0[r] = 0; d1[r] = 0;
    if constexpr (XSM) { acc0[r] = 0ll; acc1[r] = 0ll; rm_reg[r] = s_rm[r]; }
  }

  uint4 nx[NU];
  #pragma unroll
  for (int u = 0; u < NU; ++u) nx[u] = YSKN_LDG(sp + boff(0) + 32 * u);

  for (int bi = 0; bi < nblk; ++bi) {
    const int g = worker + (bi >> 1) * nw;
    const int blk = bi & 1;
    unsigned w[4 * NU];
    #pragma unroll
    for (int u = 0; u < NU; ++u) {
      w[4 * u + 0] = nx[u].x; w[4 * u + 1] = nx[u].y;
      w[4 * u + 2] = nx[u].z; w[4 * u + 3] = nx[u].w;
    }
    if (bi + 1 < nblk) {
      #pragma unroll
      for (int u = 0; u < NU; ++u) nx[u] = YSKN_LDG(sp + boff(bi + 1) + 32 * u);
    }

    const unsigned e = (w[K - 1] >> (32 - T)) | ((w[2 * K - 1] >> (32 - T)) << T);
    const unsigned nbv = yskn_shfl(e, src);
    unsigned q0 = tig ? (nbv & TM) : 0u;
    unsigned q1 = tig ? (nbv >> T) : 0u;

    #pragma unroll
    for (int m = 0; m < 8; ++m) {
      unsigned A0, A1, A2, A3;
      if constexpr (K == 10) {
        const unsigned* const r1 = w + K;
        const unsigned a0 = m ? rdna_lno10_win(w, 40 * m - 2) : (q0 | ((w[0] & 0x3FFu) << 2));
        const unsigned b0 = m ? rdna_lno10_win(r1, 40 * m - 2) : (q1 | ((r1[0] & 0x3FFu) << 2));
        A0 = unsigned(s_lut[a0]) | (unsigned(s_lut[rdna_lno10_win(w, 40 * m + 8)]) << 16);
        A2 = unsigned(s_lut[rdna_lno10_win(w, 40 * m + 18)]) | (unsigned(s_lut[rdna_lno10_win(w, 40 * m + 28)]) << 16);
        A1 = unsigned(s_lut[b0]) | (unsigned(s_lut[rdna_lno10_win(r1, 40 * m + 8)]) << 16);
        A3 = unsigned(s_lut[rdna_lno10_win(r1, 40 * m + 18)]) | (unsigned(s_lut[rdna_lno10_win(r1, 40 * m + 28)]) << 16);
      } else {
        const unsigned f0 = rdna_lno_field<K>(w, m), f1 = rdna_lno_field<K>(w + K, m);
        const unsigned p10 = f0 & PM, p20 = f0 >> (2 * K), p11 = f1 & PM, p21 = f1 >> (2 * K);
        A0 = pair_a(p10, q0); A2 = pair_a(p20, p10 >> TS);
        A1 = pair_a(p11, q1); A3 = pair_a(p21, p11 >> TS);
        q0 = p20 >> TS; q1 = p21 >> TS;
      }
      #pragma unroll
      for (int r = 0; r < MT; ++r) {
        uint2 xv = make_uint2(0u, 0u);
        if (r < M) {
          xv = YSKN_LDG(reinterpret_cast<const uint2*>(
              P.qx + static_cast<size_t>(r) * Kc + static_cast<size_t>(g) * 512 + blk * 256 + 64 * tig + 8 * m));
        }
        d0[r] = yskn_dp4a(static_cast<int>(A0), static_cast<int>(xv.x), d0[r]);
        d0[r] = yskn_dp4a(static_cast<int>(A2), static_cast<int>(xv.y), d0[r]);
        d1[r] = yskn_dp4a(static_cast<int>(A1), static_cast<int>(xv.x), d1[r]);
        d1[r] = yskn_dp4a(static_cast<int>(A3), static_cast<int>(xv.y), d1[r]);
      }
    }

    if (blk == 1) {
      #pragma unroll
      for (int r = 0; r < MT; ++r) {
        int s0 = d0[r]; s0 += yskn_shfl_xor(s0, 1); s0 += yskn_shfl_xor(s0, 2);
        int s1 = d1[r]; s1 += yskn_shfl_xor(s1, 1); s1 += yskn_shfl_xor(s1, 2);
        if (tig == 0 && r < M) {
          const float al = YSKN_LDG(P.alpha + static_cast<size_t>(r) * G + g);
          if constexpr (XSM) {
            const long long Aq = rdna_xsm_A(al, rm_reg[r]);
            acc0[r] += Aq * static_cast<long long>(s0);
            acc1[r] += Aq * static_cast<long long>(s1);
          } else {
            pacc0[r] = yskn_fadd_rn(pacc0[r], yskn_fmul_rn(al, static_cast<float>(s0)));
            pacc1[r] = yskn_fadd_rn(pacc1[r], yskn_fmul_rn(al, static_cast<float>(s1)));
          }
        }
        d0[r] = 0; d1[r] = 0;
      }
    }
  }

  if (tig == 0) {
    const int n = tile * 16 + gi;
    #pragma unroll
    for (int r = 0; r < MT; ++r) {
      if (r >= M) break;
      if constexpr (XSM) {
        unsigned long long* const p64 = reinterpret_cast<unsigned long long*>(P.part);
        if (P.xsm_part) {
          unsigned long long* const q = p64 + (static_cast<size_t>(worker) * M + r) * N + n;
          q[0] = static_cast<unsigned long long>(acc0[r]);
          q[8] = static_cast<unsigned long long>(acc1[r]);
        } else {
          atomicAdd(p64 + static_cast<size_t>(r) * N + n,     static_cast<unsigned long long>(acc0[r]));
          atomicAdd(p64 + static_cast<size_t>(r) * N + n + 8, static_cast<unsigned long long>(acc1[r]));
        }
      } else {
        float* const p = P.part + (static_cast<size_t>(worker) * M + r) * N + n;
        p[0] = pacc0[r]; p[8] = pacc1[r];
      }
    }
  }
}

// ============================================================================
// 2. LNORD RDNA 3/4 Wave32 WMMA GEMM (M = 9..32, K = 4,6,8,10, 20.2 KB LDS)
//    Emits native `v_wmma_f32_16x16x16_f16` on gfx1100 & gfx1201, 100% bit-exact!
// ============================================================================
template <int K, int MT, bool XSM>
__global__ void __launch_bounds__(R_UW * 32)
lnord_rdna_wmma_kernel(RdnaGemvArgs P) {
  constexpr int NU = K / 2, T = 12 - K, TS = 3 * K - 12;
  constexpr unsigned PM = (1u << (2 * K)) - 1u, TM = (1u << T) - 1u;
  constexpr int NTILES_M = MT / 16;
  constexpr int LD = 32 + 8;

  __shared__ __align__(16) uint16_t s_lut[4096];   //  8,192 B
  __shared__ __align__(16) __half sW[R_UW][16][LD];//  5,120 B
  __shared__ __align__(16) __half sX[MT][LD];      //  1,280..2,560 B
  __shared__ __align__(16) float s_ep[R_UW][256];  //  4,096 B
  __shared__ float s_rm[MT];
  __shared__ float s_al[MT];

  const RdnaTensor& t = P.t;
  const int N = t.N, Kc = t.Kc, G = Kc / 512, nw = t.n_workers, M = P.M;
  const int worker = static_cast<int>(blockIdx.y);
  if (worker >= nw) return;

  const int tid  = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int gi   = lane >> 2, tig = lane & 3;
  const int tile = static_cast<int>(blockIdx.x) * R_UW + warp;
  const bool active = tile < (N / 16);
  const int ng = (worker < G && worker < nw) ? (G - worker + nw - 1) / nw : 0;
  const int nblk = 2 * ng;
  if (nblk == 0) return;

  for (int i = tid; i < 512; i += blockDim.x) {
    reinterpret_cast<uint4*>(s_lut)[i] = YSKN_LDG(reinterpret_cast<const uint4*>(t.lut8) + i);
  }
  if constexpr (XSM) rdna_init_xsm_scales<MT>(P, G, s_rm);
  __syncthreads();

  const uint4* const sp = t.lno + static_cast<size_t>(active ? tile : 0) * G * 2 * NU * 32 + lane;
  auto boff = [&](int bi) -> size_t {
    return static_cast<size_t>((worker + (bi >> 1) * nw) * 2 + (bi & 1)) * (NU * 32);
  };
  const int src = (lane & ~3) | ((tig + 3) & 3);
  auto pair_a = [&](unsigned p, unsigned q) -> unsigned {
    const unsigned W = q | (p << T);
    return unsigned(s_lut[W & 0xFFFu]) | (unsigned(s_lut[(W >> K) & 0xFFFu]) << 16);
  };

  float pacc[NTILES_M][8];
  long long acc64[XSM ? NTILES_M : 1][8];
  WmmaAcc16x16 d_frag[NTILES_M];
  #pragma unroll
  for (int im = 0; im < NTILES_M; ++im) {
    d_frag[im].zero();
    #pragma unroll
    for (int k = 0; k < 8; ++k) { pacc[im][k] = 0.f; if constexpr (XSM) acc64[im][k] = 0ll; }
  }

  uint4 nx[NU];
  if (active) {
    #pragma unroll
    for (int u = 0; u < NU; ++u) nx[u] = YSKN_LDG(sp + boff(0) + 32 * u);
  }

  for (int bi = 0; bi < nblk; ++bi) {
    const int g = worker + (bi >> 1) * nw, blk = bi & 1;
    unsigned w[4 * NU];
    if (active) {
      #pragma unroll
      for (int u = 0; u < NU; ++u) {
        w[4 * u + 0] = nx[u].x; w[4 * u + 1] = nx[u].y;
        w[4 * u + 2] = nx[u].z; w[4 * u + 3] = nx[u].w;
      }
      if (bi + 1 < nblk) {
        #pragma unroll
        for (int u = 0; u < NU; ++u) nx[u] = YSKN_LDG(sp + boff(bi + 1) + 32 * u);
      }
    }

    unsigned q0 = 0u, q1 = 0u;
    if (active) {
      const unsigned e = (w[K - 1] >> (32 - T)) | ((w[2 * K - 1] >> (32 - T)) << T);
      const unsigned nbv = yskn_shfl(e, src);
      q0 = tig ? (nbv & TM) : 0u;
      q1 = tig ? (nbv >> T) : 0u;
    }

    const size_t x_blk_base = static_cast<size_t>(g) * 512 + blk * 256;
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
      if (active) {
        unsigned A0, A1, A2, A3;
        if constexpr (K == 10) {
          const unsigned* const r1 = w + K;
          const unsigned a0 = m ? rdna_lno10_win(w, 40 * m - 2) : (q0 | ((w[0] & 0x3FFu) << 2));
          const unsigned b0 = m ? rdna_lno10_win(r1, 40 * m - 2) : (q1 | ((r1[0] & 0x3FFu) << 2));
          A0 = unsigned(s_lut[a0]) | (unsigned(s_lut[rdna_lno10_win(w, 40 * m + 8)]) << 16);
          A2 = unsigned(s_lut[rdna_lno10_win(w, 40 * m + 18)]) | (unsigned(s_lut[rdna_lno10_win(w, 40 * m + 28)]) << 16);
          A1 = unsigned(s_lut[b0]) | (unsigned(s_lut[rdna_lno10_win(r1, 40 * m + 8)]) << 16);
          A3 = unsigned(s_lut[rdna_lno10_win(r1, 40 * m + 18)]) | (unsigned(s_lut[rdna_lno10_win(r1, 40 * m + 28)]) << 16);
        } else {
          const unsigned f0 = rdna_lno_field<K>(w, m), f1 = rdna_lno_field<K>(w + K, m);
          const unsigned p10 = f0 & PM, p20 = f0 >> (2 * K), p11 = f1 & PM, p21 = f1 >> (2 * K);
          A0 = pair_a(p10, q0); A2 = pair_a(p20, p10 >> TS);
          A1 = pair_a(p11, q1); A3 = pair_a(p21, p11 >> TS);
          q0 = p20 >> TS; q1 = p21 >> TS;
        }
        __half2 h0, h1, h2, h3;
        yskn_i8x4_to_h2x2(A0, h0, h1); yskn_i8x4_to_h2x2(A2, h2, h3);
        __half2* const dw0 = reinterpret_cast<__half2*>(&sW[warp][gi][8 * tig]);
        dw0[0] = h0; dw0[1] = h1; dw0[2] = h2; dw0[3] = h3;
        yskn_i8x4_to_h2x2(A1, h0, h1); yskn_i8x4_to_h2x2(A3, h2, h3);
        __half2* const dw1 = reinterpret_cast<__half2*>(&sW[warp][gi + 8][8 * tig]);
        dw1[0] = h0; dw1[1] = h1; dw1[2] = h2; dw1[3] = h3;
      }

      for (int idx = tid; idx < MT * 4; idx += blockDim.x) {
        const int r = idx >> 2, q = idx & 3;
        uint2 vx = make_uint2(0u, 0u);
        if (r < M) {
          vx = YSKN_LDG(reinterpret_cast<const uint2*>(
              P.qx + static_cast<size_t>(r) * Kc + x_blk_base + 64 * q + 8 * m));
        }
        __half2 h0, h1, h2, h3;
        yskn_i8x4_to_h2x2(vx.x, h0, h1); yskn_i8x4_to_h2x2(vx.y, h2, h3);
        __half2* const dx = reinterpret_cast<__half2*>(&sX[r][8 * q]);
        dx[0] = h0; dx[1] = h1; dx[2] = h2; dx[3] = h3;
      }
      __syncthreads();

      if (active) {
        #pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
          #pragma unroll
          for (int im = 0; im < NTILES_M; ++im) {
            d_frag[im].mma_row_col(&sX[im * 16][kk], LD, &sW[warp][0][kk], LD);
          }
        }
      }
      __syncthreads();
    }

    if (blk == 1) {
      for (int r = tid; r < MT; r += blockDim.x) {
        s_al[r] = (r < M) ? YSKN_LDG(P.alpha + static_cast<size_t>(r) * G + g) : 0.f;
      }
      __syncthreads();
      if (active) {
        #pragma unroll
        for (int im = 0; im < NTILES_M; ++im) {
          d_frag[im].store_row_major(&s_ep[warp][0], 16);
          YSKN_SYNCWARP();
          #pragma unroll
          for (int k = 0; k < 8; ++k) {
            const int idx = k * 32 + lane;
            const int r = im * 16 + (idx >> 4);
            if (r < M) {
              const float al = s_al[r];
              if constexpr (XSM) {
                const long long Aq = rdna_xsm_A(al, s_rm[r]);
                acc64[im][k] += Aq * static_cast<long long>(yskn_f2i_rn(s_ep[warp][idx]));
              } else {
                pacc[im][k] = yskn_fadd_rn(pacc[im][k], yskn_fmul_rn(al, s_ep[warp][idx]));
              }
            }
          }
          YSKN_SYNCWARP();
          d_frag[im].zero();
        }
      }
      __syncthreads();
    }
  }

  if (!active) return;
  #pragma unroll
  for (int im = 0; im < NTILES_M; ++im) {
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int idx = k * 32 + lane;
      const int r = im * 16 + (idx >> 4);
      const int c = tile * 16 + (idx & 15);
      if (r < M) {
        if constexpr (XSM) {
          unsigned long long* const p64 = reinterpret_cast<unsigned long long*>(P.part);
          if (P.xsm_part) {
            p64[(static_cast<size_t>(worker) * M + r) * N + c] = static_cast<unsigned long long>(acc64[im][k]);
          } else {
            atomicAdd(p64 + static_cast<size_t>(r) * N + c, static_cast<unsigned long long>(acc64[im][k]));
          }
        } else {
          P.part[(static_cast<size_t>(worker) * M + r) * N + c] = pacc[im][k];
        }
      }
    }
  }
}

// ============================================================================
// 3. G6 Prefill RDNA 3/4 WMMA GEMM (BM=64, BN=128, BK=64, 36.0 KB LDS <= 64 KB)
// ============================================================================
constexpr int G6R_BM = 64, G6R_BN = 128, G6R_BK = 64, G6R_LD = 72;
constexpr size_t G6R_SMEM =
    (size_t)G6R_BM * G6R_LD * sizeof(__half) +
    (size_t)G6R_BN * G6R_LD * sizeof(__half) +
    (size_t)8 * 256 * sizeof(float) +
    (size_t)3 * G6R_BM * sizeof(float); // = 36,608 B (35.75 KB <= 64 KB LDS!)

template <bool EXACT>
__global__ void __launch_bounds__(256)
g6_rdna_wmma_kernel(RdnaG6Args P) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  __half* const sA   = reinterpret_cast<__half*>(smem_raw);
  __half* const sB   = sA + G6R_BM * G6R_LD;
  float*  const s_ep = reinterpret_cast<float*>(sB + G6R_BN * G6R_LD);
  float*  const s_al = s_ep + 8 * 256;
  float*  const s_rm = s_al + G6R_BM;
  float*  const s_us = s_rm + G6R_BM;

  const int tid      = threadIdx.x;
  const int warp     = tid >> 5;
  const int lane     = tid & 31;
  const int row_warp = warp >> 2; // 0..1 (32 rows/warp)
  const int col_warp = warp & 3;  // 0..3 (32 cols/warp)
  const int row      = static_cast<int>(blockIdx.y) * G6R_BM;
  const int col      = static_cast<int>(blockIdx.x) * G6R_BN;
  const int groups   = P.Kc / 512;

  if constexpr (EXACT) {
    if (tid < G6R_BM) {
      const int r = row + tid;
      float mx = 0.f;
      if (r < P.M) {
        const float* const al = P.alpha + static_cast<size_t>(r) * groups;
        for (int g = 0; g < groups; ++g) mx = fmaxf(mx, YSKN_LDG(al + g));
      }
      s_rm[tid] = mx > 0.f ? yskn_fdiv_rn(16777216.f, mx) : 0.f;
      s_us[tid] = ldexpf(mx, -24);
      if (blockIdx.x == 0 && r < P.M && P.us_out) P.us_out[r] = s_us[tid];
    }
    __syncthreads();
  }

  float tot[2][2][8];
  long long acc64[EXACT ? 2 : 1][EXACT ? 2 : 1][8];
  #pragma unroll
  for (int i = 0; i < 2; ++i)
    #pragma unroll
    for (int j = 0; j < 2; ++j)
      #pragma unroll
      for (int k = 0; k < 8; ++k) {
        tot[i][j][k] = 0.f;
        if constexpr (EXACT) acc64[i][j][k] = 0ll;
      }

  const int8_t* const a_base = P.qx + static_cast<size_t>(row) * P.Kc;
  const uint4*  const b_base = P.w8 + static_cast<size_t>(col / 16) * P.Kc;

  for (int g = 0; g < groups; ++g) {
    WmmaAcc16x16 acc[2][2];
    acc[0][0].zero(); acc[0][1].zero(); acc[1][0].zero(); acc[1][1].zero();

    for (int ks = 0; ks < 8; ++ks) {
      const int k_off = g * 512 + ks * G6R_BK;
      // Load sA[64][64] (int8 -> half)
      for (int idx = tid; idx < G6R_BM * 4; idx += 256) {
        const int r = idx >> 2, c = idx & 3;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (row + r < P.M) v = YSKN_LDG(reinterpret_cast<const uint4*>(a_base + static_cast<size_t>(r) * P.Kc + k_off + 16 * c));
        __half2* const dst = reinterpret_cast<__half2*>(sA + r * G6R_LD + 16 * c);
        yskn_i8x4_to_h2x2(v.x, dst[0], dst[1]); yskn_i8x4_to_h2x2(v.y, dst[2], dst[3]);
        yskn_i8x4_to_h2x2(v.z, dst[4], dst[5]); yskn_i8x4_to_h2x2(v.w, dst[6], dst[7]);
      }
      // Load sB[128][64] from mt_predecode2 layout
      {
        const int nt8 = tid >> 5, tlane = tid & 31, gid = tlane >> 2, tig = tlane & 3;
        const int n0 = nt8 * 16;
        const int valid_n = (col + n0 < P.N);
        const uint4* const base_n = b_base + static_cast<size_t>(nt8) * P.Kc + static_cast<size_t>(k_off) + tlane;
        const uint4 u0 = valid_n ? YSKN_LDG(base_n)      : make_uint4(0u, 0u, 0u, 0u);
        const uint4 u1 = valid_n ? YSKN_LDG(base_n + 32) : make_uint4(0u, 0u, 0u, 0u);
        __half2* const db0 = reinterpret_cast<__half2*>(sB + (n0 + gid) * G6R_LD);
        __half2* const db1 = reinterpret_cast<__half2*>(sB + (n0 + gid + 8) * G6R_LD);
        yskn_i8x4_to_h2x2(u0.x, db0[2 * tig],      db0[2 * tig + 1]);
        yskn_i8x4_to_h2x2(u0.y, db0[8 + 2 * tig],  db0[9 + 2 * tig]);
        yskn_i8x4_to_h2x2(u1.x, db0[16 + 2 * tig], db0[17 + 2 * tig]);
        yskn_i8x4_to_h2x2(u1.y, db0[24 + 2 * tig], db0[25 + 2 * tig]);
        yskn_i8x4_to_h2x2(u0.z, db1[2 * tig],      db1[2 * tig + 1]);
        yskn_i8x4_to_h2x2(u0.w, db1[8 + 2 * tig],  db1[9 + 2 * tig]);
        yskn_i8x4_to_h2x2(u1.z, db1[16 + 2 * tig], db1[17 + 2 * tig]);
        yskn_i8x4_to_h2x2(u1.w, db1[24 + 2 * tig], db1[25 + 2 * tig]);
      }
      __syncthreads();

      #pragma unroll
      for (int kk = 0; kk < G6R_BK; kk += 16) {
        #pragma unroll
        for (int i = 0; i < 2; ++i)
          #pragma unroll
          for (int j = 0; j < 2; ++j)
            acc[i][j].mma_row_col(sA + (row_warp * 32 + i * 16) * G6R_LD + kk, G6R_LD,
                                  sB + (col_warp * 32 + j * 16) * G6R_LD + kk, G6R_LD);
      }
      __syncthreads();
    }

    if (tid < G6R_BM) {
      const int r = row + tid;
      s_al[tid] = (r < P.M) ? YSKN_LDG(P.alpha + static_cast<size_t>(r) * groups + g) : 0.f;
    }
    __syncthreads();

    float* const ep = s_ep + warp * 256;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      #pragma unroll
      for (int j = 0; j < 2; ++j) {
        acc[i][j].store_row_major(ep, 16);
        YSKN_SYNCWARP();
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
          const int idx = k * 32 + lane;
          const int lr  = row_warp * 32 + i * 16 + (idx >> 4);
          if constexpr (EXACT) {
            const long long Aq = rdna_xsm_A(s_al[lr], s_rm[lr]);
            acc64[i][j][k] += Aq * static_cast<long long>(yskn_f2i_rn(ep[idx]));
          } else {
            tot[i][j][k] = yskn_fadd_rn(tot[i][j][k], yskn_fmul_rn(s_al[lr], ep[idx]));
          }
        }
        YSKN_SYNCWARP();
      }
    }
    __syncthreads();
  }

  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
      #pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int idx = k * 32 + lane;
        const int lr  = row_warp * 32 + i * 16 + (idx >> 4);
        const int lc  = col_warp * 32 + j * 16 + (idx & 15);
        const int r = row + lr, c = col + lc;
        if (r < P.M && c < P.N) {
          if constexpr (EXACT) {
            P.y[static_cast<size_t>(r) * P.N + c] = yskn_fmul_rn(yskn_ll2f_rn(acc64[i][j][k]), s_us[lr]);
          } else {
            P.y[static_cast<size_t>(r) * P.N + c] = tot[i][j][k];
          }
        }
      }
    }
  }
}

// ============================================================================
// 4. RotG4 RDNA 3/4 Decode Attention (`M <= 2`, 34.8 KB LDS <= 64 KB)
// ============================================================================
__device__ __constant__ uint16_t RDNA_G4_BF16[16] = {
  0xC02Fu, 0xC005u, 0xBFCFu, 0xBFA1u, 0xBF72u, 0xBF28u, 0xBEC6u, 0xBE03u,
  0x3E03u, 0x3EC6u, 0x3F28u, 0x3F72u, 0x3FA1u, 0x3FCFu, 0x4005u, 0x402Fu
};
__device__ __constant__ uint16_t RDNA_M4_BF16[16] = {
  0xC170u, 0xC150u, 0xC130u, 0xC110u, 0xC0E0u, 0xC0A0u, 0xC040u, 0xBF80u,
  0x3F80u, 0x4040u, 0x40A0u, 0x40E0u, 0x4110u, 0x4130u, 0x4150u, 0x4170u
};

__device__ __forceinline__ void rdna_init_rotg4_tables(uint32_t* plut_h2, __half2* s_rg) {
  for (int idx = threadIdx.x; idx < 512; idx += blockDim.x) {
    const int mode = idx >> 8, byte = idx & 255;
    const uint16_t* tbl = mode ? RDNA_M4_BF16 : RDNA_G4_BF16;
    const __half2 h2 = __floats2half2_rn(yskn_bf2f(tbl[byte & 15]), yskn_bf2f(tbl[byte >> 4]));
    uint32_t bits; memcpy(&bits, &h2, 4);
    plut_h2[idx] = bits;
  }
  for (int i = threadIdx.x; i < 64; i += blockDim.x) {
    const float f = static_cast<float>(i) * 0.015625f;
    s_rg[i] = __floats2half2_rn(f, f);
  }
}

__device__ __forceinline__ float rdna_rotg4_scale(uint64_t pk, float extra_mul) {
  const uint16_t svb = static_cast<uint16_t>(pk & 0x7FFFu);
  if (svb == 0u) return 0.0f;
  const int mode = static_cast<int>((pk >> 15) & 1ull);
  const float inv = mode ? ((64.0f / 63.0f) * (1.0f / 5.5f)) : (64.0f / 63.0f);
  return yskn_fmul_rn(yskn_bf2f(svb), inv * extra_mul);
}

__device__ __forceinline__ __half2 rdna_hmul2_u32(uint32_t bits, __half2 rg_h2) {
  __half2 a; memcpy(&a, &bits, 4);
  return __hmul2(a, rg_h2);
}

__global__ void __launch_bounds__(192)
rotg4_rdna_decode_kernel(RdnaRotG4DecodeArgs A) {
  constexpr int G = 6, D = 256, D2 = 128, KT = 32, PB = 128;
  constexpr float LOG2E = 1.4426950408889634f;

  __shared__ __align__(16) __half2 sK[KT][D2];     // 16,384 B
  __shared__ __align__(16) __half2 sV[KT][D2];     // 16,384 B
  __shared__ __align__(16) uint32_t plut_h2[512];  //  2,048 B
  __shared__ __align__(16) __half2 s_rg[64];       //    256 B
  __shared__ float s_ksc[KT];                      //    128 B
  __shared__ float s_vsc[KT];                      //    128 B

  const int tk = static_cast<int>(blockIdx.x), split = static_cast<int>(blockIdx.y), kvh = static_cast<int>(blockIdx.z);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (tk >= A.M) return;

  const int len = A.base + tk + 1;
  const int per = (len + A.splits - 1) / A.splits;
  const int lo = split * per, hi = min(len, lo + per);
  const int nh = (A.tp == 2) ? 12 : 24;
  const int hd = kvh * G + warp;

  rdna_init_rotg4_tables(plut_h2, s_rg);
  __syncthreads();

  const uint32_t* const q_bf2 = reinterpret_cast<const uint32_t*>(A.q16 + (static_cast<size_t>(tk) * nh + hd) * D);
  __half2 q_h2[4];
  #pragma unroll
  for (int j = 0; j < 4; ++j) q_h2[j] = yskn_bf2_to_h2(YSKN_LDG(q_bf2 + lane + 32 * j));

  const uint8_t*  const kp_h    = A.kp       + static_cast<size_t>(kvh) * A.max_ctx * PB;
  const uint8_t*  const vp_h    = A.vp       + static_cast<size_t>(kvh) * A.max_ctx * PB;
  const uint16_t* const kps_h   = A.kps_bf16 + static_cast<size_t>(kvh) * A.max_ctx * 4;
  const uint16_t* const vps_h   = A.vps_bf16 + static_cast<size_t>(kvh) * A.max_ctx * 4;
  const uint16_t* const ksink_h = A.ksink ? (A.ksink + static_cast<size_t>(kvh) * A.sink_cap * D) : nullptr;
  const uint16_t* const vsink_h = A.vsink ? (A.vsink + static_cast<size_t>(kvh) * A.sink_cap * D) : nullptr;

  float o[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float m = -1e30f, l = 0.0f;

  const int tbeg = (hi > lo) ? (lo / KT) * KT : 0;
  const int ntiles = (hi > lo) ? (hi - tbeg + KT - 1) / KT : 0;

  for (int t = 0; t < ntiles; ++t) {
    const int kt0 = tbeg + t * KT;
    for (int idx = tid; idx < KT * 32; idx += 192) {
      const int key = idx >> 5, c = idx & 31, kidx = kt0 + key;
      if (kidx < lo || kidx >= hi) {
        const __half2 z = __floats2half2_rn(0.f, 0.f);
        #pragma unroll
        for (int b = 0; b < 4; ++b) { sK[key][4 * c + b] = z; sV[key][4 * c + b] = z; }
        if (c == 0) { s_ksc[key] = 0.f; s_vsc[key] = 0.f; }
        continue;
      }
      if (A.sink_n > 0 && ksink_h && kidx < A.sink_n) {
        const uint4 ku = YSKN_LDG(reinterpret_cast<const uint4*>(ksink_h + static_cast<size_t>(kidx) * D + 8 * c));
        sK[key][4 * c + 0] = yskn_bf2_to_h2(ku.x); sK[key][4 * c + 1] = yskn_bf2_to_h2(ku.y);
        sK[key][4 * c + 2] = yskn_bf2_to_h2(ku.z); sK[key][4 * c + 3] = yskn_bf2_to_h2(ku.w);
        if (c == 0) s_ksc[key] = 0.0625f;
      } else {
        uint64_t pk; memcpy(&pk, kps_h + static_cast<size_t>(kidx) * 4, 8);
        const uint32_t* const tab = plut_h2 + (((pk >> 15) & 1u) << 8);
        const __half2 rg = s_rg[(pk >> (16 + 6 * (c >> 2))) & 63ull];
        const uint32_t w32 = YSKN_LDG(reinterpret_cast<const uint32_t*>(kp_h + static_cast<size_t>(kidx) * PB) + c);
        sK[key][4 * c + 0] = rdna_hmul2_u32(tab[w32 & 0xFFu], rg);
        sK[key][4 * c + 1] = rdna_hmul2_u32(tab[(w32 >> 8) & 0xFFu], rg);
        sK[key][4 * c + 2] = rdna_hmul2_u32(tab[(w32 >> 16) & 0xFFu], rg);
        sK[key][4 * c + 3] = rdna_hmul2_u32(tab[(w32 >> 24) & 0xFFu], rg);
        if (c == 0) s_ksc[key] = rdna_rotg4_scale(pk, 0.0625f);
      }
      if (A.sink_n > 0 && vsink_h && kidx < A.sink_n) {
        const uint4 vu = YSKN_LDG(reinterpret_cast<const uint4*>(vsink_h + static_cast<size_t>(kidx) * D + 8 * c));
        sV[key][4 * c + 0] = yskn_bf2_to_h2(vu.x); sV[key][4 * c + 1] = yskn_bf2_to_h2(vu.y);
        sV[key][4 * c + 2] = yskn_bf2_to_h2(vu.z); sV[key][4 * c + 3] = yskn_bf2_to_h2(vu.w);
        if (c == 0) s_vsc[key] = 1.0f;
      } else {
        uint64_t pk; memcpy(&pk, vps_h + static_cast<size_t>(kidx) * 4, 8);
        const uint32_t* const tab = plut_h2 + (((pk >> 15) & 1u) << 8);
        const __half2 rg = s_rg[(pk >> (16 + 6 * (c >> 2))) & 63ull];
        const uint32_t w32 = YSKN_LDG(reinterpret_cast<const uint32_t*>(vp_h + static_cast<size_t>(kidx) * PB) + c);
        sV[key][4 * c + 0] = rdna_hmul2_u32(tab[w32 & 0xFFu], rg);
        sV[key][4 * c + 1] = rdna_hmul2_u32(tab[(w32 >> 8) & 0xFFu], rg);
        sV[key][4 * c + 2] = rdna_hmul2_u32(tab[(w32 >> 16) & 0xFFu], rg);
        sV[key][4 * c + 3] = rdna_hmul2_u32(tab[(w32 >> 24) & 0xFFu], rg);
        if (c == 0) s_vsc[key] = rdna_rotg4_scale(pk, 1.0f);
      }
    }
    __syncthreads();

    float my_sc = -__int_as_float(0x7f800000u);
    #pragma unroll
    for (int k = 0; k < KT; ++k) {
      const int kidx = kt0 + k;
      if (kidx >= lo && kidx < hi) {
        const float2 p0 = __half22float2(__hmul2(q_h2[0], sK[k][lane]));
        const float2 p1 = __half22float2(__hmul2(q_h2[1], sK[k][lane + 32]));
        const float2 p2 = __half22float2(__hmul2(q_h2[2], sK[k][lane + 64]));
        const float2 p3 = __half22float2(__hmul2(q_h2[3], sK[k][lane + 96]));
        float dot = (p0.x + p0.y) + (p1.x + p1.y) + (p2.x + p2.y) + (p3.x + p3.y);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += yskn_shfl_xor(dot, off);
        if (lane == k) my_sc = yskn_fmul_rn(dot, s_ksc[k]);
      }
    }

    float mx = my_sc;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, yskn_shfl_xor(mx, off));
    const float mn = fmaxf(m, mx);
    const float c  = exp2f((m - mn) * LOG2E);
    const float p  = exp2f(my_sc * LOG2E - mn * LOG2E);
    float rsum = p;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) rsum += yskn_shfl_xor(rsum, off);
    m = mn; l = l * c + rsum;
    if (c != 1.0f) {
      #pragma unroll
      for (int i = 0; i < 8; ++i) o[i] *= c;
    }
    const float pv_lane = yskn_fmul_rn(p, s_vsc[lane]);
    #pragma unroll
    for (int k = 0; k < KT; ++k) {
      const float pv = yskn_shfl(pv_lane, k);
      if (pv != 0.0f) {
        const float2 v0 = __half22float2(sV[k][lane]);
        const float2 v1 = __half22float2(sV[k][lane + 32]);
        const float2 v2 = __half22float2(sV[k][lane + 64]);
        const float2 v3 = __half22float2(sV[k][lane + 96]);
        o[0] = fmaf(pv, v0.x, o[0]); o[1] = fmaf(pv, v0.y, o[1]);
        o[2] = fmaf(pv, v1.x, o[2]); o[3] = fmaf(pv, v1.y, o[3]);
        o[4] = fmaf(pv, v2.x, o[4]); o[5] = fmaf(pv, v2.y, o[5]);
        o[6] = fmaf(pv, v3.x, o[6]); o[7] = fmaf(pv, v3.y, o[7]);
      }
    }
    __syncthreads();
  }

  const size_t pidx = (static_cast<size_t>(tk) * A.splits + split) * nh + hd;
  if (lane == 0) { A.pm[pidx] = m; A.pl[pidx] = l; }
  float* const pa = A.pacc + pidx * D;
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int d0 = 2 * (lane + 32 * j);
    *reinterpret_cast<float2*>(pa + d0) = make_float2(o[2 * j], o[2 * j + 1]);
  }
}

// ============================================================================
// 5. RotG4 RDNA 3/4 Prefill FA2 (`BQ=8 -> BM=48`, `BN=32`, 53.5 KB LDS <= 64 KB)
//    Emits native `v_wmma_f32_16x16x16_f16` + fused WHT-256 / Gate / WHT-512 / INT8!
// ============================================================================
constexpr size_t RDNA_FA2_SMEM =
    (size_t)48 * 256 * sizeof(__half) +
    (size_t)32 * 256 * sizeof(__half) +
    (size_t)48 * 32  * sizeof(float) +
    (size_t)48 * 32  * sizeof(__half) +
    (size_t)512 * sizeof(uint32_t) +
    (size_t)64  * sizeof(__half2) +
    (size_t)64  * sizeof(float) +
    (size_t)192 * sizeof(float); // = 53,504 B (52.25 KB <= 65,536 B RDNA 3/4 LDS!)

__global__ void __launch_bounds__(192)
rotg4_rdna_fa2_kernel(RdnaRotG4Fa2Args A) {
  constexpr int BQ = 8, BM = 48, BN = 32, G = 6, D = 256, PB = 128;
  constexpr float LOG2E = 1.4426950408889634f;
  constexpr float K512  = 0.044194173824159216f;

  extern __shared__ __align__(16) uint8_t sm_dyn[];
  __half*   const sQ      = reinterpret_cast<__half*>(sm_dyn);
  __half*   const sKV     = sQ + BM * D;
  float*    const sS_f    = reinterpret_cast<float*>(sKV + BN * D);
  __half*   const sP_h    = reinterpret_cast<__half*>(sS_f + BM * BN);
  uint32_t* const plut_h2 = reinterpret_cast<uint32_t*>(sP_h + BM * BN);
  __half2*  const s_rg    = reinterpret_cast<__half2*>(plut_h2 + 512);
  float*    const s_ksc   = reinterpret_cast<float*>(s_rg + 64);
  float*    const s_vsc   = s_ksc + BN;
  float*    const s_m     = s_vsc + BN;
  float*    const s_l     = s_m + BM;
  float*    const s_c     = s_l + BM;
  float*    const s_pm    = s_c + BM;
  float*    const s_ep    = sS_f; // 6 * 256 floats = 6,144 B

  const int tid  = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int tile = warp >> 1, part = warp & 1;
  const int t0   = static_cast<int>(blockIdx.x) * BQ;
  const int kvh  = static_cast<int>(blockIdx.z);
  const int nh   = (A.tp == 2) ? 12 : 24;

  rdna_init_rotg4_tables(plut_h2, s_rg);
  if (tid < BM) { s_m[tid] = -1e30f; s_l[tid] = 0.f; s_c[tid] = 1.f; s_pm[tid] = 0.f; }

  for (int idx = tid; idx < BM * 32; idx += 192) {
    const int r = idx >> 5, c = idx & 31, tk = t0 + r / G, hd = kvh * G + (r % G);
    __half2* const dst = reinterpret_cast<__half2*>(sQ + static_cast<size_t>(r) * D + 8 * c);
    if (tk < A.M) {
      const uint4 q4 = YSKN_LDG(reinterpret_cast<const uint4*>(A.q16 + (static_cast<size_t>(tk) * nh + hd) * D + 8 * c));
      dst[0] = yskn_bf2_to_h2(q4.x); dst[1] = yskn_bf2_to_h2(q4.y);
      dst[2] = yskn_bf2_to_h2(q4.z); dst[3] = yskn_bf2_to_h2(q4.w);
    } else {
      const __half2 z = __floats2half2_rn(0.f, 0.f);
      dst[0] = z; dst[1] = z; dst[2] = z; dst[3] = z;
    }
  }
  __syncthreads();

  const int khi    = A.base + min(t0 + BQ - 1, A.M - 1) + 1;
  const int ntiles = (khi + BN - 1) / BN;
  const uint8_t*  const kp_h  = A.kp       + static_cast<size_t>(kvh) * A.max_ctx * PB;
  const uint8_t*  const vp_h  = A.vp       + static_cast<size_t>(kvh) * A.max_ctx * PB;
  const uint16_t* const kps_h = A.kps_bf16 + static_cast<size_t>(kvh) * A.max_ctx * 4;
  const uint16_t* const vps_h = A.vps_bf16 + static_cast<size_t>(kvh) * A.max_ctx * 4;

  auto decode_kv = [&](int kv, int k0) {
    const uint8_t*  const p_h  = kv ? vp_h    : kp_h;
    const uint16_t* const sc_h = kv ? vps_h   : kps_h;
    const uint16_t* const sk_b = kv ? A.vsink : A.ksink;
    float*          const osc  = kv ? s_vsc   : s_ksc;
    const float           emul = kv ? 1.0f    : 0.0625f;
    for (int idx = tid; idx < BN * 32; idx += 192) {
      const int key = idx >> 5, c = idx & 31, kidx = k0 + key;
      __half2* const dst = reinterpret_cast<__half2*>(sKV + static_cast<size_t>(key) * D + 8 * c);
      if (kidx >= khi) {
        const __half2 z = __floats2half2_rn(0.f, 0.f);
        dst[0] = z; dst[1] = z; dst[2] = z; dst[3] = z;
        if (c == 0) osc[key] = 0.f;
        continue;
      }
      if (A.sink_n > 0 && sk_b && kidx < A.sink_n) {
        const uint4 u4 = YSKN_LDG(reinterpret_cast<const uint4*>(sk_b + (static_cast<size_t>(kvh) * A.sink_cap + kidx) * D + 8 * c));
        dst[0] = yskn_bf2_to_h2(u4.x); dst[1] = yskn_bf2_to_h2(u4.y);
        dst[2] = yskn_bf2_to_h2(u4.z); dst[3] = yskn_bf2_to_h2(u4.w);
        if (c == 0) osc[key] = emul;
      } else {
        uint64_t pk; memcpy(&pk, sc_h + static_cast<size_t>(kidx) * 4, 8);
        const uint32_t* const tab = plut_h2 + (((pk >> 15) & 1u) << 8);
        const __half2 rg = s_rg[(pk >> (16 + 6 * (c >> 2))) & 63ull];
        const uint32_t w32 = YSKN_LDG(reinterpret_cast<const uint32_t*>(p_h + static_cast<size_t>(kidx) * PB) + c);
        dst[0] = rdna_hmul2_u32(tab[w32 & 0xFFu], rg);
        dst[1] = rdna_hmul2_u32(tab[(w32 >> 8) & 0xFFu], rg);
        dst[2] = rdna_hmul2_u32(tab[(w32 >> 16) & 0xFFu], rg);
        dst[3] = rdna_hmul2_u32(tab[(w32 >> 24) & 0xFFu], rg);
        if (c == 0) osc[key] = rdna_rotg4_scale(pk, emul);
      }
    }
  };

  float o[8][8];
  #pragma unroll
  for (int n = 0; n < 8; ++n)
    #pragma unroll
    for (int k = 0; k < 8; ++k) o[n][k] = 0.0f;

  for (int t = 0; t < ntiles; ++t) {
    const int k0 = t * BN;
    decode_kv(0, k0);
    __syncthreads();

    {
      WmmaAcc16x16 s_frag;
      s_frag.zero();
      #pragma unroll 4
      for (int dk = 0; dk < D; dk += 16) {
        s_frag.mma_row_col(sQ + static_cast<size_t>(16 * tile) * D + dk, D,
                           sKV + static_cast<size_t>(16 * part) * D + dk, D);
      }
      s_frag.store_row_major(sS_f + static_cast<size_t>(16 * tile) * BN + 16 * part, BN);
    }
    __syncthreads();

    decode_kv(1, k0);
    __syncthreads();

    for (int rr = 0; rr < 8; ++rr) {
      const int r = 8 * warp + rr, tk = t0 + r / G;
      const int qend = (tk < A.M) ? (A.base + tk + 1) : 0;
      const int kidx = k0 + lane;
      const float sc = (kidx < qend) ? yskn_fmul_rn(sS_f[static_cast<size_t>(r) * BN + lane], s_ksc[lane])
                                     : -__int_as_float(0x7f800000u);
      float mx = sc;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, yskn_shfl_xor(mx, off));
      const float m_old = s_m[r], mn = fmaxf(m_old, mx);
      const float c = exp2f((m_old - mn) * LOG2E);
      const float p = exp2f(sc * LOG2E - mn * LOG2E);
      float rsum = p;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) rsum += yskn_shfl_xor(rsum, off);
      const float pv = yskn_fmul_rn(p, s_vsc[lane]);
      float pm = pv;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) pm = fmaxf(pm, yskn_shfl_xor(pm, off));
      const float pinv = (pm > 0.f) ? yskn_fdiv_rn(1.f, pm) : 0.f;
      sP_h[static_cast<size_t>(r) * BN + lane] = __float2half_rn(yskn_fmul_rn(pv, pinv));
      if (lane == 0) { s_m[r] = mn; s_l[r] = s_l[r] * c + rsum; s_c[r] = c; s_pm[r] = pm; }
    }
    __syncthreads();

    float* const my_ep = s_ep + static_cast<size_t>(warp) * 256;
    #pragma unroll
    for (int n = 0; n < 8; ++n) {
      WmmaAcc16x16 pv_frag;
      pv_frag.zero();
      #pragma unroll
      for (int kk = 0; kk < BN; kk += 16) {
        pv_frag.mma_row_row(sP_h + static_cast<size_t>(16 * tile) * BN + kk, BN,
                            sKV + static_cast<size_t>(kk) * D + 128 * part + 16 * n, D);
      }
      pv_frag.store_row_major(my_ep, 16);
      YSKN_SYNCWARP();
      #pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int idx = k * 32 + lane, r = 16 * tile + (idx >> 4);
        o[n][k] = fmaf(s_pm[r], my_ep[idx], o[n][k] * s_c[r]);
      }
      YSKN_SYNCWARP();
    }
    __syncthreads();
  }

  // Fused Epilogue: 4 passes of 2 tokens (12 rows = 6 head-pairs = 1 head-pair/warp!)
  // Reuses sm_dyn[0..12288) as float s_out[12][256] (s_l sits at offset ~52 KB -> safe!)
  float* const s_out = reinterpret_cast<float*>(sm_dyn);
  #pragma unroll 1
  for (int pass = 0; pass < 4; ++pass) {
    const int r_lo = 12 * pass, r_hi = r_lo + 12;
    __syncthreads();
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int idx = k * 32 + lane, r = 16 * tile + (idx >> 4), c16 = idx & 15;
      if (r >= r_lo && r < r_hi) {
        const int tk = t0 + r / G;
        if (tk < A.M) {
          const float lr = s_l[r];
          float* const dst = s_out + static_cast<size_t>(r - r_lo) * D + 128 * part + c16;
          #pragma unroll
          for (int n = 0; n < 8; ++n) dst[16 * n] = yskn_fdiv_rn(o[n][k], lr);
        }
      }
    }
    __syncthreads();

    const int w_tok = warp / 3, pair_i = warp % 3;
    const int tk = t0 + 2 * pass + w_tok;
    if (tk < A.M) {
      const int rl0 = 6 * w_tok + 2 * pair_i, head0 = kvh * G + 2 * pair_i, head1 = head0 + 1, blk = kvh * 3 + pair_i;
      float x[16];
      const float* const p0 = s_out + static_cast<size_t>(rl0) * D;
      const float* const p1 = s_out + static_cast<size_t>(rl0 + 1) * D;
      #pragma unroll
      for (int j = 0; j < 8; ++j) { x[j] = p0[lane + 32 * j]; x[8 + j] = p1[lane + 32 * j]; }
      // 256-pt WHT
      #pragma unroll
      for (int st = 1; st < 32; st <<= 1)
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
          const float other = yskn_shfl_xor(x[j], st);
          x[j] = (lane & st) ? (other - x[j]) : (x[j] + other);
        }
      #pragma unroll
      for (int hb = 1; hb < 8; hb <<= 1)
        #pragma unroll
        for (int j = 0; j < 8; ++j) if (!(j & hb)) {
          const float a0 = x[j], b0 = x[j | hb]; x[j] = a0 + b0; x[j | hb] = a0 - b0;
          const float a1 = x[8 + j], b1 = x[8 + (j | hb)]; x[8 + j] = a1 + b1; x[8 + (j | hb)] = a1 - b1;
        }
      // Restore wo_gain + mu_v_raw, gate sigmoid, sg_in
      const float* const wo_p = A.d_wo_gain + static_cast<size_t>(kvh) * D;
      const float* const mv_p = A.d_mu_v_raw + static_cast<size_t>(kvh) * D;
      const int8_t* const si_p = A.sg_in + static_cast<size_t>(blk) * 512;
      const uint16_t* const g0_p = A.gate16 + (static_cast<size_t>(tk) * nh + head0) * D;
      const uint16_t* const g1_p = A.gate16 + (static_cast<size_t>(tk) * nh + head1) * D;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int d = lane + 32 * j;
        const float wo = YSKN_LDG(wo_p + d), mv = YSKN_LDG(mv_p + d);
        float y0 = yskn_rbf(yskn_fadd_rn(yskn_fmul_rn(yskn_fmul_rn(x[j], 0.0625f), wo), mv));
        const float sg0 = yskn_rbf(yskn_fdiv_rn(1.f, yskn_fadd_rn(1.f, expf(-yskn_bf2f(YSKN_LDG(g0_p + d))))));
        x[j] = yskn_fmul_rn(yskn_rbf(yskn_fmul_rn(y0, sg0)), static_cast<float>(YSKN_LDG(si_p + d)));
        float y1 = yskn_rbf(yskn_fadd_rn(yskn_fmul_rn(yskn_fmul_rn(x[8 + j], 0.0625f), wo), mv));
        const float sg1 = yskn_rbf(yskn_fdiv_rn(1.f, yskn_fadd_rn(1.f, expf(-yskn_bf2f(YSKN_LDG(g1_p + d))))));
        x[8 + j] = yskn_fmul_rn(yskn_rbf(yskn_fmul_rn(y1, sg1)), static_cast<float>(YSKN_LDG(si_p + 256 + d)));
      }
      // 512-pt WHT + FP16 round + INT8 group-512 quant
      #pragma unroll
      for (int st = 1; st < 32; st <<= 1)
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
          const float q = yskn_shfl_xor(x[j], st);
          x[j] = (lane & st) ? (q - x[j]) : (x[j] + q);
        }
      #pragma unroll
      for (int hb = 1; hb < 16; hb <<= 1)
        #pragma unroll
        for (int j = 0; j < 16; ++j) if (!(j & hb)) {
          const float a = x[j], b = x[j | hb]; x[j] = a + b; x[j | hb] = a - b;
        }
      unsigned mx = 0u;
      #pragma unroll
      for (int j = 0; j < 16; ++j) {
        x[j] = __half2float(__float2half_rn(yskn_fmul_rn(x[j], K512)));
        mx = max(mx, __float_as_uint(fabsf(x[j])));
      }
      #pragma unroll
      for (int o2 = 16; o2; o2 >>= 1) mx = max(mx, yskn_shfl_xor(mx, o2));
      const float al = yskn_fdiv_rn(__uint_as_float(mx), 127.f);
      if (lane == 0) A.alpha[static_cast<size_t>(tk) * (nh * D / 512) + blk] = al;
      int8_t* const qx_dst = A.qx + static_cast<size_t>(tk) * (nh * D) + blk * 512;
      #pragma unroll
      for (int j = 0; j < 16; ++j) {
        const float r = (al > 0.f) ? yskn_fdiv_rn(x[j], al) : 0.f;
        int q = yskn_f2i_rn(r);
        q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
        qx_dst[lane + 32 * j] = static_cast<int8_t>(q);
      }
    }
  }
}

// ============================================================================
// 6. 2-GPU Exact-Sum TP=2 Kernels (Dual RX 7900 XTX / Dual RX 9070 XT)
// ============================================================================
__global__ void tp2_rdna_allreduce_i64_exact_kernel(
    long long* __restrict__ part0, long long* __restrict__ part1,
    long long* __restrict__ dst0,  long long* __restrict__ dst1, int total) {
  const int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const long long v0 = part0[i], v1 = part1[i];
  part0[i] = 0ll; part1[i] = 0ll;
  const long long s = v0 + v1;
  dst0[i] = s; dst1[i] = s;
}

__global__ void tp2_rdna_amax_merge_kernel(
    const float* __restrict__ a0, const float* __restrict__ a1,
    float* __restrict__ dst0, float* __restrict__ dst1, int M, int G) {
  const int r = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (r >= M) return;
  float mx = 0.f;
  for (int g = 0; g < G; ++g) {
    mx = fmaxf(mx, fmaxf(YSKN_LDG(a0 + static_cast<size_t>(r) * G + g),
                         YSKN_LDG(a1 + static_cast<size_t>(r) * G + g)));
  }
  dst0[r] = mx; dst1[r] = mx;
}

__global__ void tp2_rdna_merge_argmax_kernel(
    const float* __restrict__ v0, const int* __restrict__ i0,
    const float* __restrict__ v1, const int* __restrict__ i1,
    int* __restrict__ out, int M) {
  const int r = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (r >= M) return;
  const bool b0 = (v0[r] > v1[r]) || (v0[r] == v1[r] && i0[r] < i1[r]);
  out[r] = b0 ? i0[r] : i1[r];
}

// ============================================================================
// 7. Inkling-2 Mini RDNA 3/4 Packed INT8 GEMV (`v_dot4_i32_iu8`, 0 B LDS!)
// ============================================================================
__global__ void __launch_bounds__(256)
ink2_rdna_pgemvc_dp4a_kernel(RdnaInk2GemvArgs A) {
  const int row = static_cast<int>(blockIdx.x) * 8 + (threadIdx.x >> 5);
  const int tok = static_cast<int>(blockIdx.y);
  const int lane = threadIdx.x & 31;
  if (row >= A.N || tok >= A.M) return;

  const int ng = A.K / 64;
  const int8_t* const wr = A.w_q8 + static_cast<size_t>(row) * A.K;
  const int8_t* const xr = A.x_q8 + static_cast<size_t>(tok) * A.K;
  const float*  const ws = A.w_sc + static_cast<size_t>(row) * ng;
  const float*  const xs = A.x_sc + static_cast<size_t>(tok) * ng;

  float acc = 0.0f;
  // Each pair of groups (128 elems = 32 lanes x 4 int8s): lane 0..15 handles grp 2g, lane 16..31 handles grp 2g+1
  for (int g2 = 0; g2 < ng; g2 += 2) {
    const int sub = lane >> 4; // 0 or 1
    const int g = g2 + sub;
    int dot = 0;
    if (g < ng) {
      const int k4 = g * 64 + (lane & 15) * 4;
      const int w4 = *reinterpret_cast<const int*>(wr + k4);
      const int x4 = *reinterpret_cast<const int*>(xr + k4);
      dot = yskn_dp4a(w4, x4, 0);
    }
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) dot += yskn_shfl_xor(dot, off);
    if ((lane & 15) == 0 && g < ng) {
      acc = fmaf(static_cast<float>(dot), YSKN_LDG(ws + g) * YSKN_LDG(xs + g), acc);
    }
  }
  // Combine lane 0 and lane 16
  acc += yskn_shfl_xor(acc, 16);
  if (lane == 0) A.y[static_cast<size_t>(tok) * A.N + row] = acc;
}

} // namespace yskn_rdna
