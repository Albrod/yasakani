// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
// RDNA 4 (gfx1200 / gfx1201) version of src/lnord_volta.cuh, used instead of it when YSKN_HIP_RDNA4 is defined (CMakeLists.txt):
// decode GEMV: the weight stream in the gfx12 WMMA lane order (lnord_build_kernel, src/lnord.cu), v_wmma_i32_16x16x16_iu8
// with the operands kept in registers for M = 2..8, dp4a with 128-bit loads for M = 1, non-temporal weight loads.
// The arithmetic order of a row is fixed (prefill logits are bit-identical run to run); the text below is the original description.
//
// Included by lnord.cu. Volta (sm_70) native ultra-fast LNORD GEMV/GEMM kernels:
//   1. lnord_volta_dp4a_kernel<K, MT, XSM> (M = 1..8):
//        - Native __dp4a (IDP.4A.S8.S8, 31.3 TOPS on V100), 8 KB SMEM, 0 B spills
//        - Full K = 4, 6, 8, 10 support + 100% bit-exact int64 XSUM & TP=2 amax_in!
//   2. lnord_volta_wmma_kernel<K, MT, XSM> (M = 9..64):
//        - Native nvcuda::wmma FP16->FP32 (HMMA.884, 125 TFLOPS on V100), <= 22 KB SMEM
//        - Full K = 4, 6, 8, 10 support + 100% bit-exact int64 XSUM & TP=2 amax_in!
// Compiles and executes identically on sm_70 and sm_120 (virtual V100 via YSKN_VOLTA_PATH=1).

// Included by lnord.cu inside namespace yskn (after <mma.h> and volta_compat.cuh).
namespace lnord_volta {

constexpr int V_UW = 4; // 4 warps = 128 threads = 64 output cols per CTA

#if defined(__HIP_PLATFORM_AMD__)
typedef unsigned int yskn_u32x4 __attribute__((ext_vector_type(4)));
__device__ __forceinline__ uint4 yskn_nt_load_u4(const uint4* p) {
  const yskn_u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const yskn_u32x4*>(p));
  return make_uint4(v[0], v[1], v[2], v[3]);
}
#endif

// Helper: compute exact-sum row scale multipliers rm[0..MT-1] and write P.us_out[0..M-1].
// Matches lnord_kernel bit-for-bit, including P.amax_in override for exact TP=2.
template <int MT>
__device__ __forceinline__ void volta_init_xsm_scales(
    const GemvLaunch& P, int G, float* s_rm) {
  const int tid = threadIdx.x;
  const int M = P.M;
  for (int r = tid; r < MT; r += blockDim.x) {
    float m = 0.f;
    if (r < M) {
      if (P.amax_in) {
        m = __ldg(P.amax_in + r);
      } else {
        const float* const al = P.alpha + static_cast<size_t>(r) * G;
        for (int gx = 0; gx < G; ++gx) m = fmaxf(m, __ldg(al + gx));
      }
      if (blockIdx.x == 0 && blockIdx.y == 0 && P.us_out) {
        P.us_out[r] = ldexpf(m, -24);
      }
    }
    s_rm[r] = m > 0.f ? __fdiv_rn(16777216.f, m) : 0.f;
  }
}

// ============================================================================
// 1. Volta __dp4a GEMV (M = 1..8) — saturates V100 900 GB/s HBM2, 0 B spills
// ============================================================================
template <int K, int MT, bool XSM>
__global__ void __launch_bounds__(V_UW * 32, (MT <= 4) ? 4 : 2)
lnord_volta_dp4a_kernel(GemvLaunch P) {
  constexpr int NU = K / 2, T = 12 - K, TS = 3 * K - 12;
  constexpr unsigned PM = (1u << (2 * K)) - 1u, TM = (1u << T) - 1u;

  __shared__ __align__(16) uint16_t s_lut[4096];
  __shared__ float s_rm[MT];

  int seg = 0;
  if (P.n_seg > 1 && (int)blockIdx.x >= P.seg[1].cta_begin) seg = 1;
  if (P.n_seg > 2 && (int)blockIdx.x >= P.seg[2].cta_begin) seg = 2;
  const GemvSeg& Sg = P.seg[seg];
  const TensorDev& t = Sg.t;
  const int N = t.N, Kc = t.Kc, G = Kc / 512, nw = t.n_workers, M = P.M;
  const int worker = (int)blockIdx.y;
  if (worker >= nw) return;

  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int gi = lane >> 2, tig = lane & 3;
  const int tile = ((int)blockIdx.x - Sg.cta_begin) * V_UW + warp;
  const int ntiles = N / 16;
  const bool active = tile < ntiles;
  const int ng = (worker < G && worker < nw) ? (G - worker + nw - 1) / nw : 0;
  const int nblk = 2 * ng;
  if (nblk == 0) return;

  for (int i = threadIdx.x; i < 512; i += blockDim.x) {
    reinterpret_cast<uint4*>(s_lut)[i] = __ldg(reinterpret_cast<const uint4*>(t.lut8) + i);
  }
  if constexpr (XSM) {
    volta_init_xsm_scales<MT>(P, G, s_rm);
  }
  const uint4* const sp = t.lno + static_cast<size_t>(tile) * G * 2 * NU * 32 + lane;
  auto boff = [&](int bi) -> size_t {
    return static_cast<size_t>((worker + (bi >> 1) * nw) * 2 + (bi & 1)) * (NU * 32);
  };
#if defined(__HIP_PLATFORM_AMD__)
  uint4 nx[NU];
  if (active) {
    #pragma unroll
    for (int u = 0; u < NU; ++u) nx[u] = yskn_nt_load_u4(sp + boff(0) + 32 * u);
  }
#endif
  __syncthreads();
  if (!active) return;

  auto pair_a = [&](unsigned p, unsigned q) -> unsigned {
    const unsigned W = q | (p << T);
    return unsigned(s_lut[W & 0xFFFu]) | (unsigned(s_lut[(W >> K) & 0xFFFu]) << 16);
  };

#if defined(__HIP_PLATFORM_AMD__)
  // WMMA-native t.lno lane order + TH_LOAD_NT streaming weight loads + FIFO loadcnt fix!
  const int r_col = lane & 15;
  const int h_half = lane >> 4;

  float pacc[XSM ? 1 : MT];
  long long acc[XSM ? MT : 1];
  int d[MT];
  #pragma unroll
  for (int r = 0; r < MT; ++r) {
    d[r] = 0;
    if constexpr (XSM) acc[r] = 0ll;
    else pacc[r] = 0.f;
  }

  for (int bi = 0; bi < nblk; ++bi) {
    const int g = worker + (bi >> 1) * nw;
    const int blk = bi & 1;
    unsigned w[4 * NU];
    #pragma unroll
    for (int u = 0; u < NU; ++u) {
      w[4 * u + 0] = nx[u].x; w[4 * u + 1] = nx[u].y;
      w[4 * u + 2] = nx[u].z; w[4 * u + 3] = nx[u].w;
    }

    const int8_t* const x_base = P.qx + static_cast<size_t>(g) * 512 + blk * 256 + 64 * h_half;
    uint4 xlo[MT][4], xhi[MT][4];
    #pragma unroll
    for (int r = 0; r < MT; ++r) {
      if (r < M) {
        const uint4* const xp = reinterpret_cast<const uint4*>(x_base + static_cast<size_t>(r) * Kc);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
          xlo[r][q] = __ldg(xp + q);
          xhi[r][q] = __ldg(xp + q + 8);
        }
      } else {
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
          xlo[r][q] = make_uint4(0u, 0u, 0u, 0u);
          xhi[r][q] = make_uint4(0u, 0u, 0u, 0u);
        }
      }
    }
    asm volatile("" ::: "memory");
    if (bi + 1 < nblk) {
      #pragma unroll
      for (int u = 0; u < NU; ++u) nx[u] = yskn_nt_load_u4(sp + boff(bi + 1) + 32 * u);
    }

    const unsigned e = (w[K - 1] >> (32 - T)) | ((w[2 * K - 1] >> (32 - T)) << T);
    const unsigned nbv = __shfl_xor_sync(0xffffffffu, e, 16);
    unsigned q0 = h_half ? (nbv & TM) : 0u;
    unsigned q1 = h_half ? (nbv >> T) : (nbv & TM);

    #pragma unroll
    for (int m = 0; m < 8; ++m) {
      unsigned A0, A1, A2, A3;
      if constexpr (K == 10) {
        const unsigned* const r1 = w + K;
        const unsigned a0 = m ? lno10_win(w, 40 * m - 2) : (q0 | ((w[0] & 0x3FFu) << 2));
        const unsigned b0 = m ? lno10_win(r1, 40 * m - 2) : (q1 | ((r1[0] & 0x3FFu) << 2));
        A0 = unsigned(s_lut[a0]) | (unsigned(s_lut[lno10_win(w, 40 * m + 8)]) << 16);
        A2 = unsigned(s_lut[lno10_win(w, 40 * m + 18)]) | (unsigned(s_lut[lno10_win(w, 40 * m + 28)]) << 16);
        A1 = unsigned(s_lut[b0]) | (unsigned(s_lut[lno10_win(r1, 40 * m + 8)]) << 16);
        A3 = unsigned(s_lut[lno10_win(r1, 40 * m + 18)]) | (unsigned(s_lut[lno10_win(r1, 40 * m + 28)]) << 16);
      } else {
        const unsigned f0 = lno_field<K>(w, m), f1 = lno_field<K>(w + K, m);
        const unsigned p10 = f0 & PM, p20 = f0 >> (2 * K), p11 = f1 & PM, p21 = f1 >> (2 * K);
        A0 = pair_a(p10, q0); A2 = pair_a(p20, p10 >> TS);
        A1 = pair_a(p11, q1); A3 = pair_a(p21, p11 >> TS);
        q0 = p20 >> TS; q1 = p21 >> TS;
      }
      const int mq = m >> 1;
      #pragma unroll
      for (int r = 0; r < MT; ++r) {
        const unsigned xl0 = (m & 1) ? xlo[r][mq].z : xlo[r][mq].x;
        const unsigned xl1 = (m & 1) ? xlo[r][mq].w : xlo[r][mq].y;
        const unsigned xh0 = (m & 1) ? xhi[r][mq].z : xhi[r][mq].x;
        const unsigned xh1 = (m & 1) ? xhi[r][mq].w : xhi[r][mq].y;
        d[r] = __dp4a(static_cast<int>(A0), static_cast<int>(xl0), d[r]);
        d[r] = __dp4a(static_cast<int>(A2), static_cast<int>(xl1), d[r]);
        d[r] = __dp4a(static_cast<int>(A1), static_cast<int>(xh0), d[r]);
        d[r] = __dp4a(static_cast<int>(A3), static_cast<int>(xh1), d[r]);
      }
    }

    if (blk == 1) {
      #pragma unroll
      for (int r = 0; r < MT; ++r) {
        const int s = d[r] + __shfl_xor_sync(0xffffffffu, d[r], 16);
        if (h_half == 0 && r < M) {
          const float al = __ldg(P.alpha + static_cast<size_t>(r) * G + g);
          if constexpr (XSM) {
            const long long Aq = lno_xsm_A(al, s_rm[r]);
            acc[r] += Aq * static_cast<long long>(s);
          } else {
            pacc[r] = lno_madd(pacc[r], al, static_cast<float>(s));
          }
        }
        d[r] = 0;
      }
    }
  }

  if (h_half == 0) {
    const int n = tile * 16 + r_col;
    #pragma unroll
    for (int r = 0; r < MT; ++r) {
      if (r >= M) break;
      if constexpr (XSM) {
        unsigned long long* const p64 = reinterpret_cast<unsigned long long*>(Sg.part);
        if (P.xsm_part) {
          p64[(static_cast<size_t>(worker) * M + r) * N + n] = static_cast<unsigned long long>(acc[r]);
        } else {
          atomicAdd(p64 + static_cast<size_t>(r) * N + n, static_cast<unsigned long long>(acc[r]));
        }
      } else {
        Sg.part[(static_cast<size_t>(worker) * M + r) * N + n] = pacc[r];
      }
    }
  }
#else
  const int src = (lane & ~3) | ((tig + 3) & 3);
  float pacc0[MT], pacc1[MT];
  long long acc0[XSM ? MT : 1], acc1[XSM ? MT : 1];
  int d0[MT], d1[MT];
  float rm_reg[XSM ? MT : 1];
  #pragma unroll
  for (int r = 0; r < MT; ++r) {
    pacc0[r] = 0.f; pacc1[r] = 0.f;
    d0[r] = 0; d1[r] = 0;
    if constexpr (XSM) {
      acc0[r] = 0ll; acc1[r] = 0ll;
      rm_reg[r] = s_rm[r];
    }
  }

  uint4 nx[NU];
  #pragma unroll
  for (int u = 0; u < NU; ++u) nx[u] = __ldg(sp + boff(0) + 32 * u);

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
      for (int u = 0; u < NU; ++u) nx[u] = __ldg(sp + boff(bi + 1) + 32 * u);
    }

    const uint4* xp[MT];
    #pragma unroll
    for (int r = 0; r < MT; ++r) {
      xp[r] = (r < M)
          ? reinterpret_cast<const uint4*>(P.qx + static_cast<size_t>(r) * Kc +
                                           static_cast<size_t>(g) * 512 + blk * 256 + 64 * tig)
          : nullptr;
    }

    const unsigned e = (w[K - 1] >> (32 - T)) | ((w[2 * K - 1] >> (32 - T)) << T);
    const unsigned nbv = __shfl_sync(0xffffffffu, e, src);
    unsigned q0 = tig ? (nbv & TM) : 0u;
    unsigned q1 = tig ? (nbv >> T) : 0u;

    uint4 xb[MT];
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
      unsigned A0, A1, A2, A3;
      if constexpr (K == 10) {
        const unsigned* const r1 = w + K;
        const unsigned a0 = m ? lno10_win(w, 40 * m - 2) : (q0 | ((w[0] & 0x3FFu) << 2));
        const unsigned b0 = m ? lno10_win(r1, 40 * m - 2) : (q1 | ((r1[0] & 0x3FFu) << 2));
        A0 = unsigned(s_lut[a0]) | (unsigned(s_lut[lno10_win(w, 40 * m + 8)]) << 16);
        A2 = unsigned(s_lut[lno10_win(w, 40 * m + 18)]) | (unsigned(s_lut[lno10_win(w, 40 * m + 28)]) << 16);
        A1 = unsigned(s_lut[b0]) | (unsigned(s_lut[lno10_win(r1, 40 * m + 8)]) << 16);
        A3 = unsigned(s_lut[lno10_win(r1, 40 * m + 18)]) | (unsigned(s_lut[lno10_win(r1, 40 * m + 28)]) << 16);
      } else {
        const unsigned f0 = lno_field<K>(w, m), f1 = lno_field<K>(w + K, m);
        const unsigned p10 = f0 & PM, p20 = f0 >> (2 * K), p11 = f1 & PM, p21 = f1 >> (2 * K);
        A0 = pair_a(p10, q0); A2 = pair_a(p20, p10 >> TS);
        A1 = pair_a(p11, q1); A3 = pair_a(p21, p11 >> TS);
        q0 = p20 >> TS; q1 = p21 >> TS;
      }
      #pragma unroll
      for (int r = 0; r < MT; ++r) {
        if ((m & 1) == 0) {
          xb[r] = xp[r] ? __ldg(xp[r] + (m >> 1)) : make_uint4(0u, 0u, 0u, 0u);
        }
        const unsigned bx = (m & 1) ? xb[r].z : xb[r].x;
        const unsigned by = (m & 1) ? xb[r].w : xb[r].y;
        d0[r] = __dp4a(static_cast<int>(A0), static_cast<int>(bx), d0[r]);
        d0[r] = __dp4a(static_cast<int>(A2), static_cast<int>(by), d0[r]);
        d1[r] = __dp4a(static_cast<int>(A1), static_cast<int>(bx), d1[r]);
        d1[r] = __dp4a(static_cast<int>(A3), static_cast<int>(by), d1[r]);
      }
    }

    if (blk == 1) {
      #pragma unroll
      for (int r = 0; r < MT; ++r) {
        int s0 = d0[r];
        s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
        s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
        int s1 = d1[r];
        s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
        s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
        if (tig == 0 && r < M) {
          const float al = __ldg(P.alpha + static_cast<size_t>(r) * G + g);
          if constexpr (XSM) {
            const long long Aq = lno_xsm_A(al, rm_reg[r]);
            acc0[r] += Aq * static_cast<long long>(s0);
            acc1[r] += Aq * static_cast<long long>(s1);
          } else {
            pacc0[r] = lno_madd(pacc0[r], al, static_cast<float>(s0));
            pacc1[r] = lno_madd(pacc1[r], al, static_cast<float>(s1));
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
        unsigned long long* const p64 = reinterpret_cast<unsigned long long*>(Sg.part);
        if (P.xsm_part) {
          unsigned long long* const q = p64 + (static_cast<size_t>(worker) * M + r) * N + n;
          q[0] = static_cast<unsigned long long>(acc0[r]);
          q[8] = static_cast<unsigned long long>(acc1[r]);
        } else {
          atomicAdd(p64 + static_cast<size_t>(r) * N + n,     static_cast<unsigned long long>(acc0[r]));
          atomicAdd(p64 + static_cast<size_t>(r) * N + n + 8, static_cast<unsigned long long>(acc1[r]));
        }
      } else {
        float* const p = Sg.part + (static_cast<size_t>(worker) * M + r) * N + n;
        p[0] = pacc0[r]; p[8] = pacc1[r];
      }
    }
  }
#endif
}

// ============================================================================
// 2. Volta FP16->FP32 WMMA GEMM (M = 9..32, 33..64) — 125 TFLOPS, 100% bit-exact!
//    On AMD gfx12 (__HIP_PLATFORM_AMD__): native int8 WMMA (yskn_hip::wmma_s8s8)
//    directly in registers — no sW/sX/s_ep LDS staging, no int8->fp16 conversion,
//    and zero __syncthreads() inside the K-loop!
// ============================================================================
template <int K, int MT, bool XSM>
__global__ void __launch_bounds__(V_UW * 32, 2)
lnord_volta_wmma_kernel(GemvLaunch P) {
#if defined(__HIP_PLATFORM_AMD__)
  constexpr int NU = K / 2, T = 12 - K, TS = 3 * K - 12;
  constexpr unsigned PM = (1u << (2 * K)) - 1u, TM = (1u << T) - 1u;
  constexpr int NTILES_M = (MT + 15) / 16; // 1 (MT=8,16), 2 (MT=32), 4 (MT=64)

  __shared__ __align__(16) uint16_t s_lut[4096];    // 8,192 B
  __shared__ float s_rm[MT];                        // 32..256 B

  int seg = 0;
  if (P.n_seg > 1 && (int)blockIdx.x >= P.seg[1].cta_begin) seg = 1;
  if (P.n_seg > 2 && (int)blockIdx.x >= P.seg[2].cta_begin) seg = 2;
  const GemvSeg& Sg = P.seg[seg];
  const TensorDev& t = Sg.t;
  const int N = t.N, Kc = t.Kc, G = Kc / 512, nw = t.n_workers, M = P.M;
  const int worker = (int)blockIdx.y;
  if (worker >= nw) return;

  const int tid  = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int tile = ((int)blockIdx.x - Sg.cta_begin) * V_UW + warp;
  const int ntiles = N / 16;
  const bool active = tile < ntiles;
  const int ng = (worker < G && worker < nw) ? (G - worker + nw - 1) / nw : 0;
  const int nblk = 2 * ng;
  if (nblk == 0) return;

  for (int i = tid; i < 512; i += blockDim.x) {
    reinterpret_cast<uint4*>(s_lut)[i] = __ldg(reinterpret_cast<const uint4*>(t.lut8) + i);
  }
  if constexpr (XSM) {
    volta_init_xsm_scales<MT>(P, G, s_rm);
  }
  const uint4* const sp = t.lno + static_cast<size_t>(tile) * G * 2 * NU * 32 + lane;
  auto boff = [&](int bi) -> size_t {
    return static_cast<size_t>((worker + (bi >> 1) * nw) * 2 + (bi & 1)) * (NU * 32);
  };
  uint4 nx[NU];
  if (active) {
    #pragma unroll
    for (int u = 0; u < NU; ++u) nx[u] = yskn_nt_load_u4(sp + boff(0) + 32 * u);
  }
  __syncthreads();
  if (!active) return;

  const int r_loc = lane & 15;
  const int h_half = lane >> 4;
  const int r_half = 8 * h_half;

  auto pair_a = [&](unsigned p, unsigned q) -> unsigned {
    const unsigned W = q | (p << T);
    return unsigned(s_lut[W & 0xFFFu]) | (unsigned(s_lut[(W >> K) & 0xFFFu]) << 16);
  };

  float pacc[XSM ? 1 : NTILES_M][8];
  long long acc64[XSM ? NTILES_M : 1][8];
  yskn_hip::wmma_v8i d_acc[NTILES_M];
  #pragma unroll
  for (int im = 0; im < NTILES_M; ++im) {
    d_acc[im] = yskn_hip::wmma_i8_zero();
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      if constexpr (XSM) acc64[im][k] = 0ll;
      else pacc[im][k] = 0.f;
    }
  }

  for (int bi = 0; bi < nblk; ++bi) {
    const int g   = worker + (bi >> 1) * nw;
    const int blk = bi & 1;
    unsigned w[4 * NU];
    #pragma unroll
    for (int u = 0; u < NU; ++u) {
      w[4 * u + 0] = nx[u].x; w[4 * u + 1] = nx[u].y;
      w[4 * u + 2] = nx[u].z; w[4 * u + 3] = nx[u].w;
    }

    const int8_t* const x_base = P.qx + static_cast<size_t>(g) * 512 + blk * 256 + 64 * h_half + static_cast<size_t>(r_loc) * Kc;

    // For NTILES_M == 1 (MT=8, 16): hoist ALL 8 x uint4 loads BEFORE nx(bi+1) TH_LOAD_NT streaming weight prefetch!
    uint4 xlo1[NTILES_M == 1 ? 4 : 1], xhi1[NTILES_M == 1 ? 4 : 1];
    uint4 xlo[NTILES_M == 2 ? 2 : 1], xhi[NTILES_M == 2 ? 2 : 1];
    if constexpr (NTILES_M == 1) {
      if (r_loc < M) {
        const uint4* const xp = reinterpret_cast<const uint4*>(x_base);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
          xlo1[q] = __ldg(xp + q);
          xhi1[q] = __ldg(xp + q + 8);
        }
      } else {
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
          xlo1[q] = make_uint4(0u, 0u, 0u, 0u);
          xhi1[q] = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      asm volatile("" ::: "memory");
    }

    if (bi + 1 < nblk) {
      #pragma unroll
      for (int u = 0; u < NU; ++u) nx[u] = yskn_nt_load_u4(sp + boff(bi + 1) + 32 * u);
    }

    const unsigned e = (w[K - 1] >> (32 - T)) | ((w[2 * K - 1] >> (32 - T)) << T);
    const unsigned nbv = __shfl_xor_sync(0xffffffffu, e, 16);
    unsigned q0 = h_half ? (nbv & TM) : 0u;
    unsigned q1 = h_half ? (nbv >> T) : (nbv & TM);

    #pragma unroll
    for (int m = 0; m < 8; ++m) {
      unsigned A0, A1, A2, A3;
      if constexpr (K == 10) {
        const unsigned* const r1 = w + K;
        const unsigned a0 = m ? lno10_win(w, 40 * m - 2) : (q0 | ((w[0] & 0x3FFu) << 2));
        const unsigned b0 = m ? lno10_win(r1, 40 * m - 2) : (q1 | ((r1[0] & 0x3FFu) << 2));
        A0 = unsigned(s_lut[a0]) | (unsigned(s_lut[lno10_win(w, 40 * m + 8)]) << 16);
        A2 = unsigned(s_lut[lno10_win(w, 40 * m + 18)]) | (unsigned(s_lut[lno10_win(w, 40 * m + 28)]) << 16);
        A1 = unsigned(s_lut[b0]) | (unsigned(s_lut[lno10_win(r1, 40 * m + 8)]) << 16);
        A3 = unsigned(s_lut[lno10_win(r1, 40 * m + 18)]) | (unsigned(s_lut[lno10_win(r1, 40 * m + 28)]) << 16);
      } else {
        const unsigned f0 = lno_field<K>(w, m), f1 = lno_field<K>(w + K, m);
        const unsigned p10 = f0 & PM, p20 = f0 >> (2 * K), p11 = f1 & PM, p21 = f1 >> (2 * K);
        A0 = pair_a(p10, q0); A2 = pair_a(p20, p10 >> TS);
        A1 = pair_a(p11, q1); A3 = pair_a(p21, p11 >> TS);
        q0 = p20 >> TS; q1 = p21 >> TS;
      }

      // WMMA-native t.lno: A0,A2 and A1,A3 are ALREADY in exact gfx12 WMMA B operand layout! Zero shuffles!
      yskn_hip::wmma_v2i blo, bhi;
      blo.x = (int)A0; blo.y = (int)A2;
      bhi.x = (int)A1; bhi.y = (int)A3;

      if constexpr (NTILES_M == 1) {
        const int mq = m >> 1;
        yskn_hip::wmma_v2i alo, ahi;
        if ((m & 1) == 0) {
          alo.x = (int)xlo1[mq].x; alo.y = (int)xlo1[mq].y;
          ahi.x = (int)xhi1[mq].x; ahi.y = (int)xhi1[mq].y;
        } else {
          alo.x = (int)xlo1[mq].z; alo.y = (int)xlo1[mq].w;
          ahi.x = (int)xhi1[mq].z; ahi.y = (int)xhi1[mq].w;
        }
        yskn_hip::wmma_s8s8(d_acc[0], alo, blo);
        yskn_hip::wmma_s8s8(d_acc[0], ahi, bhi);
      } else {
        #pragma unroll
        for (int im = 0; im < NTILES_M; ++im) {
          const int r = im * 16 + r_loc;
          yskn_hip::wmma_v2i alo, ahi;
          if constexpr (NTILES_M == 2) {
            if ((m & 1) == 0) {
              if (r < M) {
                const uint4* const xp = reinterpret_cast<const uint4*>(x_base + static_cast<size_t>(im * 16) * Kc) + (m >> 1);
                xlo[im] = __ldg(xp);
                xhi[im] = __ldg(xp + 8);
              } else {
                xlo[im] = make_uint4(0u, 0u, 0u, 0u);
                xhi[im] = make_uint4(0u, 0u, 0u, 0u);
              }
            }
            if ((m & 1) == 0) {
              alo.x = (int)xlo[im].x; alo.y = (int)xlo[im].y;
              ahi.x = (int)xhi[im].x; ahi.y = (int)xhi[im].y;
            } else {
              alo.x = (int)xlo[im].z; alo.y = (int)xlo[im].w;
              ahi.x = (int)xhi[im].z; ahi.y = (int)xhi[im].w;
            }
          } else {
            if (r < M) {
              const int8_t* const xr = x_base + static_cast<size_t>(im * 16) * Kc + 8 * m;
              const uint2 vl = __ldg(reinterpret_cast<const uint2*>(xr));
              const uint2 vh = __ldg(reinterpret_cast<const uint2*>(xr + 128));
              alo.x = (int)vl.x; alo.y = (int)vl.y;
              ahi.x = (int)vh.x; ahi.y = (int)vh.y;
            } else {
              alo.x = 0; alo.y = 0; ahi.x = 0; ahi.y = 0;
            }
          }
          yskn_hip::wmma_s8s8(d_acc[im], alo, blo);
          yskn_hip::wmma_s8s8(d_acc[im], ahi, bhi);
        }
      }
    }

    if (blk == 1) {
      if constexpr (MT <= 8) {
        if (h_half == 0) {
          #pragma unroll
          for (int i = 0; i < MT; ++i) {
            if (i < M) {
              const float al = __ldg(P.alpha + static_cast<size_t>(i) * G + g);
              if constexpr (XSM) {
                const long long Aq = lno_xsm_A(al, s_rm[i]);
                acc64[0][i] += Aq * static_cast<long long>(d_acc[0][i]);
              } else {
                pacc[0][i] = lno_madd(pacc[0][i], al, static_cast<float>(d_acc[0][i]));
              }
            }
          }
        }
        d_acc[0] = yskn_hip::wmma_i8_zero();
      } else {
        #pragma unroll
        for (int im = 0; im < NTILES_M; ++im) {
          #pragma unroll
          for (int i = 0; i < 8; ++i) {
            const int r = im * 16 + r_half + i;
            if (r < M) {
              const float al = __ldg(P.alpha + static_cast<size_t>(r) * G + g);
              if constexpr (XSM) {
                const long long Aq = lno_xsm_A(al, s_rm[r]);
                acc64[im][i] += Aq * static_cast<long long>(d_acc[im][i]);
              } else {
                pacc[im][i] = lno_madd(pacc[im][i], al, static_cast<float>(d_acc[im][i]));
              }
            }
          }
          d_acc[im] = yskn_hip::wmma_i8_zero();
        }
      }
    }
  }

  const int c = tile * 16 + r_loc;
  if constexpr (MT <= 8) {
    if (h_half == 0) {
      #pragma unroll
      for (int i = 0; i < MT; ++i) {
        if (i >= M) break;
        if constexpr (XSM) {
          unsigned long long* const p64 = reinterpret_cast<unsigned long long*>(Sg.part);
          if (P.xsm_part) {
            p64[(static_cast<size_t>(worker) * M + i) * N + c] = static_cast<unsigned long long>(acc64[0][i]);
          } else {
            atomicAdd(p64 + static_cast<size_t>(i) * N + c, static_cast<unsigned long long>(acc64[0][i]));
          }
        } else {
          Sg.part[(static_cast<size_t>(worker) * M + i) * N + c] = pacc[0][i];
        }
      }
    }
  } else {
    #pragma unroll
    for (int im = 0; im < NTILES_M; ++im) {
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int r = im * 16 + r_half + i;
        if (r < M) {
          if constexpr (XSM) {
            unsigned long long* const p64 = reinterpret_cast<unsigned long long*>(Sg.part);
            if (P.xsm_part) {
              p64[(static_cast<size_t>(worker) * M + r) * N + c] = static_cast<unsigned long long>(acc64[im][i]);
            } else {
              atomicAdd(p64 + static_cast<size_t>(r) * N + c, static_cast<unsigned long long>(acc64[im][i]));
            }
          } else {
            Sg.part[(static_cast<size_t>(worker) * M + r) * N + c] = pacc[im][i];
          }
        }
      }
    }
  }
#else
  using namespace nvcuda;
  constexpr int NU = K / 2, T = 12 - K, TS = 3 * K - 12;
  constexpr unsigned PM = (1u << (2 * K)) - 1u, TM = (1u << T) - 1u;
  constexpr int NTILES_M = MT / 16; // 1 (MT=16), 2 (MT=32), 4 (MT=64)
  constexpr int LD = 32 + 8;        // 40 halfs -> zero bank conflicts

  __shared__ __align__(16) uint16_t s_lut[4096];    //  8,192 B
  __shared__ __align__(16) half sW[V_UW][16][LD];   //  5,120 B
  __shared__ __align__(16) half sX[MT][LD];         //  1,280..5,120 B
  __shared__ __align__(16) float s_ep[V_UW][256];   //  4,096 B
  __shared__ float s_rm[MT];                        //    64..256 B
  __shared__ float s_al[MT];                        //    64..256 B

  int seg = 0;
  if (P.n_seg > 1 && (int)blockIdx.x >= P.seg[1].cta_begin) seg = 1;
  if (P.n_seg > 2 && (int)blockIdx.x >= P.seg[2].cta_begin) seg = 2;
  const GemvSeg& Sg = P.seg[seg];
  const TensorDev& t = Sg.t;
  const int N = t.N, Kc = t.Kc, G = Kc / 512, nw = t.n_workers, M = P.M;
  const int worker = (int)blockIdx.y;
  if (worker >= nw) return;

  const int tid  = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int gi   = lane >> 2, tig = lane & 3;
  const int tile = ((int)blockIdx.x - Sg.cta_begin) * V_UW + warp;
  const int ntiles = N / 16;
  const bool active = tile < ntiles;
  const int ng = (worker < G && worker < nw) ? (G - worker + nw - 1) / nw : 0;
  const int nblk = 2 * ng;
  if (nblk == 0) return;

  for (int i = tid; i < 512; i += blockDim.x) {
    reinterpret_cast<uint4*>(s_lut)[i] = __ldg(reinterpret_cast<const uint4*>(t.lut8) + i);
  }
  if constexpr (XSM) {
    volta_init_xsm_scales<MT>(P, G, s_rm);
  }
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
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> d_frag[NTILES_M];
  #pragma unroll
  for (int im = 0; im < NTILES_M; ++im) {
    wmma::fill_fragment(d_frag[im], 0.f);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      pacc[im][k] = 0.f;
      if constexpr (XSM) acc64[im][k] = 0ll;
    }
  }

  uint4 nx[NU];
  if (active) {
    #pragma unroll
    for (int u = 0; u < NU; ++u) nx[u] = __ldg(sp + boff(0) + 32 * u);
  }

  for (int bi = 0; bi < nblk; ++bi) {
    const int g   = worker + (bi >> 1) * nw;
    const int blk = bi & 1;
    unsigned w[4 * NU];
    if (active) {
      #pragma unroll
      for (int u = 0; u < NU; ++u) {
        w[4 * u + 0] = nx[u].x; w[4 * u + 1] = nx[u].y;
        w[4 * u + 2] = nx[u].z; w[4 * u + 3] = nx[u].w;
      }
      if (bi + 1 < nblk) {
        #pragma unroll
        for (int u = 0; u < NU; ++u) nx[u] = __ldg(sp + boff(bi + 1) + 32 * u);
      }
    }

    unsigned q0 = 0u, q1 = 0u;
    if (active) {
      const unsigned e = (w[K - 1] >> (32 - T)) | ((w[2 * K - 1] >> (32 - T)) << T);
      const unsigned nbv = __shfl_sync(0xffffffffu, e, src);
      q0 = tig ? (nbv & TM) : 0u;
      q1 = tig ? (nbv >> T) : 0u;
    }

    const size_t x_blk_base = static_cast<size_t>(g) * 512 + blk * 256;

    // 8 steps of 32 K-elements (= 256 K-elements per half-group)
    // Exact k-bijection: slot (8*q + 0..7) holds k = 64*q + 8*m + 0..7 in BOTH sW and sX!
    for (int m = 0; m < 8; ++m) {
      // 1. Decode 16x32 weight slice directly into sW[warp][16][40]
      if (active) {
        unsigned A0, A1, A2, A3;
        if constexpr (K == 10) {
          const unsigned* const r1 = w + K;
          const unsigned a0 = m ? lno10_win(w, 40 * m - 2) : (q0 | ((w[0] & 0x3FFu) << 2));
          const unsigned b0 = m ? lno10_win(r1, 40 * m - 2) : (q1 | ((r1[0] & 0x3FFu) << 2));
          A0 = unsigned(s_lut[a0]) | (unsigned(s_lut[lno10_win(w, 40 * m + 8)]) << 16);
          A2 = unsigned(s_lut[lno10_win(w, 40 * m + 18)]) | (unsigned(s_lut[lno10_win(w, 40 * m + 28)]) << 16);
          A1 = unsigned(s_lut[b0]) | (unsigned(s_lut[lno10_win(r1, 40 * m + 8)]) << 16);
          A3 = unsigned(s_lut[lno10_win(r1, 40 * m + 18)]) | (unsigned(s_lut[lno10_win(r1, 40 * m + 28)]) << 16);
        } else {
          const unsigned f0 = lno_field<K>(w, m), f1 = lno_field<K>(w + K, m);
          const unsigned p10 = f0 & PM, p20 = f0 >> (2 * K), p11 = f1 & PM, p21 = f1 >> (2 * K);
          A0 = pair_a(p10, q0); A2 = pair_a(p20, p10 >> TS);
          A1 = pair_a(p11, q1); A3 = pair_a(p21, p11 >> TS);
          q0 = p20 >> TS; q1 = p21 >> TS;
        }
        __half2 h0, h1, h2, h3;
        yskn_i8x4_to_h2x2(A0, h0, h1);
        yskn_i8x4_to_h2x2(A2, h2, h3);
        __half2* const dw0 = reinterpret_cast<__half2*>(&sW[warp][gi][8 * tig]);
        dw0[0] = h0; dw0[1] = h1; dw0[2] = h2; dw0[3] = h3;
        yskn_i8x4_to_h2x2(A1, h0, h1);
        yskn_i8x4_to_h2x2(A3, h2, h3);
        __half2* const dw1 = reinterpret_cast<__half2*>(&sW[warp][gi + 8][8 * tig]);
        dw1[0] = h0; dw1[1] = h1; dw1[2] = h2; dw1[3] = h3;
      }

      // 2. Cooperatively load sX[MT][32] int8 -> half across all 128 threads
      for (int idx = tid; idx < MT * 4; idx += blockDim.x) {
        const int r = idx >> 2;
        const int q = idx & 3;
        uint2 vx = make_uint2(0u, 0u);
        if (r < M) {
          vx = __ldg(reinterpret_cast<const uint2*>(
              P.qx + static_cast<size_t>(r) * Kc + x_blk_base + 64 * q + 8 * m));
        }
        __half2 h0, h1, h2, h3;
        yskn_i8x4_to_h2x2(vx.x, h0, h1);
        yskn_i8x4_to_h2x2(vx.y, h2, h3);
        __half2* const dx = reinterpret_cast<__half2*>(&sX[r][8 * q]);
        dx[0] = h0; dx[1] = h1; dx[2] = h2; dx[3] = h3;
      }

      __syncthreads();

      // 3. 2 WMMA 16x16x16 K-steps (kk = 0, 16)
      if (active) {
        #pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
          wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> bf;
          wmma::load_matrix_sync(bf, &sW[warp][0][kk], LD);
          #pragma unroll
          for (int im = 0; im < NTILES_M; ++im) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> af;
            wmma::load_matrix_sync(af, &sX[im * 16][kk], LD);
            wmma::mma_sync(d_frag[im], af, bf, d_frag[im]);
          }
        }
      }

      __syncthreads();
    }

    // 4. End of 512-col group: fold exact int32 dots into acc64 (or pacc)
    if (blk == 1) {
      for (int r = tid; r < MT; r += blockDim.x) {
        s_al[r] = (r < M) ? __ldg(P.alpha + static_cast<size_t>(r) * G + g) : 0.f;
      }
      __syncthreads();
      if (active) {
        #pragma unroll
        for (int im = 0; im < NTILES_M; ++im) {
          wmma::store_matrix_sync(&s_ep[warp][0], d_frag[im], 16, wmma::mem_row_major);
          __syncwarp();
          #pragma unroll
          for (int k = 0; k < 8; ++k) {
            const int idx = k * 32 + lane;
            const int r   = im * 16 + (idx >> 4);
            if (r < M) {
              const float al = s_al[r];
              if constexpr (XSM) {
                const long long Aq = lno_xsm_A(al, s_rm[r]);
                acc64[im][k] += Aq * static_cast<long long>(__float2int_rn(s_ep[warp][idx]));
              } else {
                pacc[im][k] = lno_madd(pacc[im][k], al, s_ep[warp][idx]);
              }
            }
          }
          __syncwarp();
          wmma::fill_fragment(d_frag[im], 0.f);
        }
      }
      __syncthreads();
    }
  }

  if (!active) return;

  // 5. Write out partials
  #pragma unroll
  for (int im = 0; im < NTILES_M; ++im) {
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int idx = k * 32 + lane;
      const int r   = im * 16 + (idx >> 4);
      const int c   = tile * 16 + (idx & 15);
      if (r < M) {
        if constexpr (XSM) {
          unsigned long long* const p64 = reinterpret_cast<unsigned long long*>(Sg.part);
          if (P.xsm_part) {
            p64[(static_cast<size_t>(worker) * M + r) * N + c] = static_cast<unsigned long long>(acc64[im][k]);
          } else {
            atomicAdd(p64 + static_cast<size_t>(r) * N + c, static_cast<unsigned long long>(acc64[im][k]));
          }
        } else {
          Sg.part[(static_cast<size_t>(worker) * M + r) * N + c] = pacc[im][k];
        }
      }
    }
  }
#endif
}

template <int K>
static void launch_volta_k(const GemvLaunch& P0, hipStream_t st) {
  GemvLaunch P = P0;
  int ctas = 0;
  for (int s = 0; s < P.n_seg; ++s) {
    P.seg[s].cta_begin = ctas;
    ctas += (P.seg[s].t.N / 16 + V_UW - 1) / V_UW;
  }
  const dim3 grid(ctas, P.max_workers), block(V_UW * 32);
  const bool xsm = (P.xsum != 0);
  if (P.M == 1) {
    if (xsm) launch_k(lnord_volta_dp4a_kernel<K, 1, true>,  grid, block, 0, st, P);
    else     launch_k(lnord_volta_dp4a_kernel<K, 1, false>, grid, block, 0, st, P);
#if defined(__HIP_PLATFORM_AMD__)
  } else if (P.M <= 8) {
    if (xsm) launch_k(lnord_volta_wmma_kernel<K, 8, true>,  grid, block, 0, st, P);
    else     launch_k(lnord_volta_wmma_kernel<K, 8, false>, grid, block, 0, st, P);
#else
  } else if (P.M <= 4) {
    if (xsm) launch_k(lnord_volta_dp4a_kernel<K, 4, true>,  grid, block, 0, st, P);
    else     launch_k(lnord_volta_dp4a_kernel<K, 4, false>, grid, block, 0, st, P);
  } else if (P.M <= 8) {
    if (xsm) launch_k(lnord_volta_dp4a_kernel<K, 8, true>,  grid, block, 0, st, P);
    else     launch_k(lnord_volta_dp4a_kernel<K, 8, false>, grid, block, 0, st, P);
#endif
  } else if (P.M <= 16) {
    if (xsm) launch_k(lnord_volta_wmma_kernel<K, 16, true>,  grid, block, 0, st, P);
    else     launch_k(lnord_volta_wmma_kernel<K, 16, false>, grid, block, 0, st, P);
  } else if (P.M <= 32) {
    if (xsm) launch_k(lnord_volta_wmma_kernel<K, 32, true>,  grid, block, 0, st, P);
    else     launch_k(lnord_volta_wmma_kernel<K, 32, false>, grid, block, 0, st, P);
  } else {
    if (xsm) launch_k(lnord_volta_wmma_kernel<K, 64, true>,  grid, block, 0, st, P);
    else     launch_k(lnord_volta_wmma_kernel<K, 64, false>, grid, block, 0, st, P);
  }
}

} // namespace lnord_volta
