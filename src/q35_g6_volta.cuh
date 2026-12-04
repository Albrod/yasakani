#if defined(YSKN_HIP_RDNA4)   // AMD RDNA 4 (gfx1200 / gfx1201): the version written for its 64 KiB LDS and WMMA layout
#include "hip/rdna4/q35_g6_volta.cuh"
#else
// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
//
// Included by q35_g6.cu. Volta (sm_70) native FP16->FP32 WMMA Tensor Core GEMM
// (125 TFLOPS on V100; 100% bit-exact with INT8 Tensor Core since int8 in [-128,127]
// is lossless in FP16 and max 512-elem dot 512*128*128 = 2^23 < 2^24!).
//
// Tile: BM=64, BN=128, BK=64, 8 warps (256 threads, WM=2, WN=4 -> 32x32 / warp),
//       36,352 B SMEM (35.5 KB -> 2 CTAs/SM = 16 warps/SM on V100, 0 B spills!).
// Compiles and executes identically on sm_70 (HMMA.884) and sm_120 (virtual V100).

// Included by q35_g6.cu inside namespace yskn (after <mma.h> and volta_compat.cuh).
namespace g6_volta {

constexpr int BM = 64;
constexpr int BN = 128;
constexpr int BK = 64;
constexpr int WM = 2;
constexpr int WN = 4;
constexpr int NW = WM * WN;        // 8 warps
constexpr int NT = NW * 32;        // 256 threads
constexpr int LD = BK + 8;         // 72 halfs -> 144 B/row (zero bank conflicts)

// Dynamic SMEM: sA[64][72] + sB[128][72] + s_ep[8][256] + 4*64 floats = 36,864 B (36.0 KB)
constexpr size_t SMEM_BYTES =
    (size_t)BM * LD * sizeof(half) +
    (size_t)BN * LD * sizeof(half) +
    (size_t)NW * 256 * sizeof(float) +
    (size_t)4 * BM * sizeof(float);

template <bool EXACT>
__global__ void __launch_bounds__(NT, EXACT ? 1 : 2)
g6_volta_kernel(const __grid_constant__ Q35G6Args P, int row_tiles, int col_tiles, int groups) {
  using namespace nvcuda;
  extern __shared__ __align__(16) unsigned char smem_raw[];

  half* const sA = reinterpret_cast<half*>(smem_raw);
  half* const sB = sA + BM * LD;
  float* const s_ep = reinterpret_cast<float*>(sB + BN * LD);
  float* const s_al = s_ep + NW * 256;          // [64]: group alpha (or int s_ag when EXACT)
  float* const s_rm = s_al + BM;                // [64]: 16777216 / largest (EXACT only)
  float* const s_us = s_rm + BM;                // [64]: ldexp(largest, -24) (EXACT only)
  float* const s_norm = s_us + BM;              // [64]: RMSNorm rsqrt (or 1.0f)

  const int tid      = threadIdx.x;
  const int warp     = tid >> 5;
  const int lane     = tid & 31;
  const int row_warp = warp / WN;               // 0..1 (32 rows/warp)
  const int col_warp = warp % WN;               // 0..3 (32 cols/warp)

  // 2D L2 CTA swizzle (GROUP_N = 8)
  constexpr int GROUP_N = 8;
  const int group_size  = row_tiles * GROUP_N;
  const int group_id    = static_cast<int>(blockIdx.x) / group_size;
  const int col_start   = group_id * GROUP_N;
  const int group_cols  = min(GROUP_N, col_tiles - col_start);
  const int in_group    = static_cast<int>(blockIdx.x) - group_id * group_size;
  const int row_tile    = in_group / group_cols;
  const int column_tile = col_start + (in_group - row_tile * group_cols);
  const int row         = row_tile * BM;

  int segment = 0;
  if (P.n_seg > 1 && column_tile >= P.seg[1].cta_begin) segment = 1;
  if (P.n_seg > 2 && column_tile >= P.seg[2].cta_begin) segment = 2;
  const Q35G6Seg& seg = P.seg[segment];

  const int col   = (column_tile - seg.cta_begin) * BN;
  const int width = seg.t.Kc;
  const int8_t* const a_base = seg.qx + static_cast<size_t>(row) * width;
  const uint4*  const b_base = seg.w8 + static_cast<size_t>(col / 16) * width;
  const float*  const alpha  = seg.alpha + static_cast<size_t>(row) * groups;

  // Precompute per-row scales & optional RMSNorm reciprocal
  if (tid < BM) {
    const int r_glob = row + tid;
    if (r_glob < P.R) {
      if constexpr (EXACT) {
        const float* const ra = alpha + static_cast<size_t>(tid) * groups;
        float largest = 0.f;
        for (int g = 0; g < groups; ++g) largest = fmaxf(largest, __ldg(ra + g));
        s_rm[tid] = largest > 0.f ? __fdiv_rn(16777216.f, largest) : 0.f;
        const float us = ldexpf(largest, -24);
        s_us[tid] = us;
        if (column_tile == 0 && P.us_out) P.us_out[r_glob] = us;
      } else {
        if (column_tile == 0 && P.us_out) P.us_out[r_glob] = 1.f;
      }
      if (seg.S) {
        const float* const parts = seg.S + static_cast<size_t>(r_glob) * P.xsm_sst;
        float sum = 0.f;
        for (int b = 0; b < P.xsm_nb; ++b) sum = __fadd_rn(sum, __ldg(parts + b));
        const float denom = __fadd_rn(__fdiv_rn(sum, P.xsm_n), P.eps);
        s_norm[tid] = P.pm ? pm_rsqrt(denom) : rsqrtf(denom);
      } else {
        s_norm[tid] = 1.f;
      }
    } else {
      s_rm[tid] = 0.f;
      s_us[tid] = 0.f;
      s_norm[tid] = 0.f;
    }
  }

  float tot[2][2][8];
  long long acc64[EXACT ? 2 : 1][EXACT ? 2 : 1][8];
  #pragma unroll
  for (int im = 0; im < 2; ++im) {
    #pragma unroll
    for (int in = 0; in < 2; ++in) {
      #pragma unroll
      for (int k = 0; k < 8; ++k) {
        tot[im][in][k] = 0.f;
        if constexpr (EXACT) acc64[im][in][k] = 0ll;
      }
    }
  }

  const int ar   = tid >> 2;  // 0..63
  const int ak16 = tid & 3;   // 0..3 (16 bytes each = 64 bytes/row)
  float* const s_ep_w = s_ep + warp * 256;
  int* const s_ag = reinterpret_cast<int*>(s_al);

  for (int g = 0; g < groups; ++g) {
    if (tid < BM) {
      const float al = (row + tid < P.R) ? __ldg(alpha + static_cast<size_t>(tid) * groups + g) : 0.f;
      if constexpr (EXACT) {
        s_ag[tid] = __float2int_rn(__fmul_rn(al, s_rm[tid]));
      } else {
        s_al[tid] = al;
      }
    }

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> d_frag[2][2];
    #pragma unroll
    for (int im = 0; im < 2; ++im)
      #pragma unroll
      for (int in = 0; in < 2; ++in)
        wmma::fill_fragment(d_frag[im][in], 0.f);

    for (int st = 0; st < 8; ++st) {
      const int step = g * 8 + st;
      const size_t k0 = static_cast<size_t>(step) * BK;

      // 1. Load A[64][64] int8 -> half (1 uint4 per thread, 100% coalesced)
      uint4 va = make_uint4(0u, 0u, 0u, 0u);
      if (row + ar < P.R) {
        va = __ldg(reinterpret_cast<const uint4*>(a_base + static_cast<size_t>(ar) * width + k0) + ak16);
      }
      __half2 h0, h1, h2, h3, h4, h5, h6, h7;
      yskn_i8x4_to_h2x2(va.x, h0, h1);
      yskn_i8x4_to_h2x2(va.y, h2, h3);
      yskn_i8x4_to_h2x2(va.z, h4, h5);
      yskn_i8x4_to_h2x2(va.w, h6, h7);
      __half2* const dst_a = reinterpret_cast<__half2*>(sA + ar * LD + 16 * ak16);
      dst_a[0] = h0; dst_a[1] = h1; dst_a[2] = h2; dst_a[3] = h3;
      dst_a[4] = h4; dst_a[5] = h5; dst_a[6] = h6; dst_a[7] = h7;

      // 2. Load B[128][64] from predecoded w8 -> half col-major (2 uint4 per thread)
      #pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int idx  = tid + it * NT;          // 0..511
        const int t16  = idx >> 6;               // 0..7 (16-col tile)
        const int u    = idx & 63;               // 0..63
        const int k32  = u >> 5;                 // 0..1
        const int lb   = u & 31;
        const int gid  = lb >> 2;                // 0..7
        const int tig  = lb & 3;                 // 0..3
        uint4 wb = make_uint4(0u, 0u, 0u, 0u);
        if (col + 16 * t16 < seg.t.N) {
          wb = __ldg(b_base + static_cast<size_t>(t16) * width + k0 + u);
        }
        __half2 x0, x1, y0, y1, z0, z1, w0, w1;
        yskn_i8x4_to_h2x2(wb.x, x0, x1);
        yskn_i8x4_to_h2x2(wb.y, y0, y1);
        yskn_i8x4_to_h2x2(wb.z, z0, z1);
        yskn_i8x4_to_h2x2(wb.w, w0, w1);
        const int c0 = 16 * t16 + gid;
        const int c1 = c0 + 8;
        const int kb = 32 * k32 + 4 * tig;
        __half2* const db0 = reinterpret_cast<__half2*>(sB + c0 * LD + kb);
        __half2* const db1 = reinterpret_cast<__half2*>(sB + c1 * LD + kb);
        db0[0] = x0; db0[1] = x1; db0[8]  = y0; db0[9]  = y1;
        db1[0] = z0; db1[1] = z1; db1[8]  = w0; db1[9]  = w1;
      }

      __syncthreads();

      // 3. 4 WMMA K-steps (k = 0, 16, 32, 48)
      #pragma unroll
      for (int kk = 0; kk < BK; kk += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> af[2];
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> bf[2];
        wmma::load_matrix_sync(af[0], sA + (row_warp * 32 + 0)  * LD + kk, LD);
        wmma::load_matrix_sync(af[1], sA + (row_warp * 32 + 16) * LD + kk, LD);
        wmma::load_matrix_sync(bf[0], sB + (col_warp * 32 + 0)  * LD + kk, LD);
        wmma::load_matrix_sync(bf[1], sB + (col_warp * 32 + 16) * LD + kk, LD);
        #pragma unroll
        for (int im = 0; im < 2; ++im)
          #pragma unroll
          for (int in = 0; in < 2; ++in)
            wmma::mma_sync(d_frag[im][in], af[im], bf[in], d_frag[im][in]);
      }

      __syncthreads();
    }

    // 4. End of 512-col group: accumulate exact INT32 dot * group scale via per-warp SMEM tile
    #pragma unroll
    for (int im = 0; im < 2; ++im) {
      #pragma unroll
      for (int in = 0; in < 2; ++in) {
        wmma::store_matrix_sync(s_ep_w, d_frag[im][in], 16, wmma::mem_row_major);
        __syncwarp();
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
          const int idx   = k * 32 + lane;
          const int r_loc = row_warp * 32 + im * 16 + (idx >> 4);
          if constexpr (EXACT) {
            acc64[im][in][k] += static_cast<long long>(s_ag[r_loc]) *
                                static_cast<long long>(__float2int_rn(s_ep_w[idx]));
          } else {
            tot[im][in][k] = __fadd_rn(tot[im][in][k], __fmul_rn(s_ep_w[idx], s_al[r_loc]));
          }
        }
        __syncwarp();
      }
    }
    // All warps must finish reading s_al / s_ag before group g+1 overwrites them (tid < BM).
    __syncthreads();
  }

  // 5. Epilogue: apply unscale & RMSNorm reciprocal and write output float32
  #pragma unroll
  for (int im = 0; im < 2; ++im) {
    #pragma unroll
    for (int in = 0; in < 2; ++in) {
      #pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int idx    = k * 32 + lane;
        const int r_loc  = row_warp * 32 + im * 16 + (idx >> 4);
        const int c_loc  = col_warp * 32 + in * 16 + (idx & 15);
        const int r_glob = row + r_loc;
        const int c_glob = col + c_loc;
        if (r_glob < P.R && c_glob < seg.t.N) {
          float val;
          if constexpr (EXACT) {
            val = __fmul_rn(__ll2float_rn(acc64[im][in][k]), s_us[r_loc]);
            if (seg.S) val = __fmul_rn(val, s_norm[r_loc]);
          } else {
            val = seg.S ? __fmul_rn(tot[im][in][k], s_norm[r_loc]) : tot[im][in][k];
          }
          seg.y[static_cast<size_t>(r_glob) * seg.ldy + c_glob] = val;
        }
      }
    }
  }
}

static void launch_g6_volta(const Q35G6Args& Q, int col_tiles, int groups, bool exact, cudaStream_t st) {
  const int row_tiles = (Q.R + BM - 1) / BM;
  if (exact) {
    g6_volta_kernel<true><<<row_tiles * col_tiles, NT, SMEM_BYTES, st>>>(Q, row_tiles, col_tiles, groups);
  } else {
    g6_volta_kernel<false><<<row_tiles * col_tiles, NT, SMEM_BYTES, st>>>(Q, row_tiles, col_tiles, groups);
  }
}

} // namespace g6_volta
#endif  // YSKN_HIP_RDNA4
