// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
// RDNA 4 (gfx1200 / gfx1201) version of src/q35_g6_volta.cuh, used instead of it when YSKN_HIP_RDNA4 is defined (CMakeLists.txt):
// prefill GEMM on v_wmma_i32_16x16x16_iu8 (int8 x int8 is exact below 2^24, as the FP16 WMMA of the original),
// BM = 128, BN = 256 with 16 waves; mt_predecode2_kernel (src/q35_g6.cu) stores the weights in the order read here.
// The arithmetic order of a row is fixed (prefill logits are bit-identical run to run); the text below is the original description.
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

#if defined(__HIP_PLATFORM_AMD__)
constexpr int BM = 128;
constexpr int BN = 128;
constexpr int BN_EXACT = 128;
constexpr int BN_FAST  = 256;
constexpr int BK = 64;
constexpr int NT_AMD = 512;        // 16 warps (WM=4, WN=4)
constexpr int LD = BK + 8;
constexpr int LD8 = BK;            // zero-padding XOR swizzle (64 B/row)

// Dynamic SMEM:
//   EXACT (BN=128): 2*(128*64 + 128*64) + 5*128*4 = 35,328 B (34.5 KiB)
//   FAST  (BN=256): 2*(128*64 + 256*64) + 5*128*4 = 51,712 B (50.5 KiB -> 2 CTAs/WGP = 16 waves/CU!)
constexpr size_t SMEM_BYTES_EXACT =
    (size_t)2 * BM * BK +
    (size_t)2 * BN_EXACT * BK +
    (size_t)5 * BM * sizeof(float);
constexpr size_t SMEM_BYTES_FAST =
    (size_t)2 * BM * BK +
    (size_t)2 * BN_FAST * BK +
    (size_t)5 * BM * sizeof(float);

template <bool EXACT>
__global__ __attribute__((amdgpu_flat_work_group_size(512, 512), amdgpu_waves_per_eu(8)))
void g6_volta_kernel(const __grid_constant__ Q35G6Args P, int row_tiles, int col_tiles, int groups) {
  constexpr int BN_K = EXACT ? BN_EXACT : BN_FAST;
  constexpr int WM_K = 4;
  constexpr int WN_K = 4;
  constexpr int IM_T = BM / (WM_K * 16);     // 2 (32 rows/warp)
  constexpr int IN_T = BN_K / (WN_K * 16);   // 2 (EXACT, 32 cols/warp) or 4 (!EXACT, 64 cols/warp)
  constexpr int B_IT = BN_K / 128;           // 1 (BN=128) or 2 (BN=256)

  extern __shared__ __align__(16) unsigned char smem_raw[];

  int8_t* const sA8    = reinterpret_cast<int8_t*>(smem_raw);
  int8_t* const sB8    = sA8 + 2 * BM * BK;
  float*  const s_al   = reinterpret_cast<float*>(sB8 + 2 * BN_K * BK); // [2][128]
  float*  const s_rm   = s_al + 2 * BM;                                 // [128]
  float*  const s_us   = s_rm + BM;                                     // [128]
  float*  const s_norm = s_us + BM;                                     // [128]
  int*    const s_ag   = reinterpret_cast<int*>(s_al);

  const int tid      = threadIdx.x;
  const int warp     = tid >> 5;
  const int lane     = tid & 31;
  const int row_warp = warp >> 2;               // 0..3 (32 rows/warp)
  const int col_warp = warp & 3;                // 0..3 (32 or 64 cols/warp)

  // 2D L2 CTA swizzle (1024 cols of B per group: GROUP_N=4 for BN=256, GROUP_N=8 for BN=128)
  constexpr int GROUP_N = (BN_K == 256) ? 4 : 8;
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

  const int col   = (column_tile - seg.cta_begin) * BN_K;
  const int width = seg.t.Kc;
  const int8_t* const a_base = seg.qx + static_cast<size_t>(row) * width;
  const uint4*  const b_base = seg.w8 + static_cast<size_t>(col / 16) * width;
  const float*  const alpha  = seg.alpha + static_cast<size_t>(row) * groups;

  // Cooperative tile load mapping (512 threads: 1 uint4 for A, B_IT uint4s for B)
  const int  r_ld      = tid >> 2;               // 0..127
  const int  c16_ld    = tid & 3;                // 0..3
  const int  t16_0     = tid >> 6;               // 0..7
  const int  u_ld      = tid & 63;               // 0..63
  const bool row_ok    = (row + r_ld < P.R);
  const int8_t* const a_row_ptr  = a_base + static_cast<size_t>(r_ld) * width;
  const uint4*  const b_tile_ptr = b_base + static_cast<size_t>(t16_0) * width + u_ld;
  const size_t  b_stride8        = static_cast<size_t>(8) * width;
  bool col_ok[B_IT];
  #pragma unroll
  for (int it = 0; it < B_IT; ++it) {
    col_ok[it] = (col + 16 * (t16_0 + it * 8) < seg.t.N);
  }

  // Row +128 has identical ((r>>2)&3) and ((r>>1)&1) swizzle bits -> constant +8192B LDS offset!
  const int  c16_phys = c16_ld ^ ((r_ld >> 2) & 3);
  const bool flip_ld  = ((r_ld >> 1) & 1) != 0;
  const int  sw_off   = r_ld * BK + 16 * c16_phys;

  auto store_swiz = [&](int8_t* dst_buf, uint4 v, int off_extra) {
    const uint4 out = make_uint4(flip_ld ? v.z : v.x, flip_ld ? v.w : v.y,
                                 flip_ld ? v.x : v.z, flip_ld ? v.y : v.w);
    *reinterpret_cast<uint4*>(dst_buf + sw_off + off_extra) = out;
  };

  // Prologue: issue step-0 global loads while computing per-row scales & RMSNorm
  uint4 va0 = row_ok ? __ldg(reinterpret_cast<const uint4*>(a_row_ptr) + c16_ld) : make_uint4(0u, 0u, 0u, 0u);
  uint4 wb0[B_IT];
  #pragma unroll
  for (int it = 0; it < B_IT; ++it) {
    wb0[it] = col_ok[it] ? __ldg(b_tile_ptr + static_cast<size_t>(it) * b_stride8) : make_uint4(0u, 0u, 0u, 0u);
  }

  if (tid < BM) {
    const int r_glob = row + tid;
    if (r_glob < P.R) {
      const float* const ra = alpha + static_cast<size_t>(tid) * groups;
      const float al0 = __ldg(ra);
      if constexpr (EXACT) {
        float largest = al0;
        for (int g = 1; g < groups; ++g) largest = fmaxf(largest, __ldg(ra + g));
        const float rm = largest > 0.f ? __fdiv_rn(16777216.f, largest) : 0.f;
        s_rm[tid] = rm;
        const float us = ldexpf(largest, -24);
        s_us[tid] = us;
        s_ag[tid] = __float2int_rn(__fmul_rn(al0, rm));
        if (column_tile == 0 && P.us_out) P.us_out[r_glob] = us;
      } else {
        s_al[tid] = al0;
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
      s_al[tid] = 0.f;
      s_rm[tid] = 0.f;
      s_us[tid] = 0.f;
      s_norm[tid] = 0.f;
    }
  }

  store_swiz(sA8, va0, 0);
  #pragma unroll
  for (int it = 0; it < B_IT; ++it) {
    store_swiz(sB8, wb0[it], it * (128 * BK));
  }
  __syncthreads();

  float tot[EXACT ? 1 : IM_T][EXACT ? 1 : IN_T][8];
  long long acc64[EXACT ? IM_T : 1][EXACT ? IN_T : 1][8];
  #pragma unroll
  for (int im = 0; im < IM_T; ++im) {
    #pragma unroll
    for (int in = 0; in < IN_T; ++in) {
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        if constexpr (EXACT) acc64[im][in][i] = 0ll;
        else tot[im][in][i] = 0.f;
      }
    }
  }

  const int lr       = lane & 15;
  const int lh       = lane >> 4;
  const int lr_sw    = lr >> 1;
  const int a_r0     = (row_warp * (16 * IM_T) + lr) * BK;
  const int b_r0     = (col_warp * (16 * IN_T) + lr) * BK;
  const int r_base_w = row_warp * (16 * IM_T) + 8 * lh;
  const int total_steps = groups * 8;

  for (int g = 0; g < groups; ++g) {
    if (g > 0 && tid < BM) {
      const float al = (row + tid < P.R) ? __ldg(alpha + static_cast<size_t>(tid) * groups + g) : 0.f;
      if constexpr (EXACT) {
        s_ag[(g & 1) * BM + tid] = __float2int_rn(__fmul_rn(al, s_rm[tid]));
      } else {
        s_al[(g & 1) * BM + tid] = al;
      }
    }

    yskn_hip::wmma_v8i d_acc[IM_T][IN_T];
    #pragma unroll
    for (int im = 0; im < IM_T; ++im)
      #pragma unroll
      for (int in = 0; in < IN_T; ++in) d_acc[im][in] = yskn_hip::wmma_i8_zero();

    #pragma unroll 1
    for (int st = 0; st < 8; ++st) {
      const int step = g * 8 + st;
      const int buf  = step & 1;
      const int nbuf = buf ^ 1;

      // Prefetch next 64-K tile into registers while WMMA executes on current buffer
      uint4 va_n = make_uint4(0u, 0u, 0u, 0u);
      uint4 wb_n[B_IT];
      #pragma unroll
      for (int it = 0; it < B_IT; ++it) wb_n[it] = make_uint4(0u, 0u, 0u, 0u);
      if (step + 1 < total_steps) {
        const size_t k_next = static_cast<size_t>(step + 1) * BK;
        if (row_ok) va_n = __ldg(reinterpret_cast<const uint4*>(a_row_ptr + k_next) + c16_ld);
        #pragma unroll
        for (int it = 0; it < B_IT; ++it) {
          if (col_ok[it]) wb_n[it] = __ldg(b_tile_ptr + static_cast<size_t>(it) * b_stride8 + k_next);
        }
      }

      const int8_t* const sA_cur = sA8 + buf * (BM * BK);
      const int8_t* const sB_cur = sB8 + buf * (BN_K * BK);

      // 4 int8 WMMA K-steps (zero bank conflicts via XOR swizzle)
      #pragma unroll
      for (int kk = 0; kk < BK; kk += 16) {
        const int c8_phys = ((kk >> 3) + lh) ^ lr_sw;
        const int col_off = 8 * c8_phys;
        yskn_hip::wmma_v2i af[IM_T], bf[IN_T];
        #pragma unroll
        for (int im = 0; im < IM_T; ++im)
          af[im] = *reinterpret_cast<const yskn_hip::wmma_v2i*>(sA_cur + a_r0 + im * (16 * BK) + col_off);
        #pragma unroll
        for (int in = 0; in < IN_T; ++in)
          bf[in] = *reinterpret_cast<const yskn_hip::wmma_v2i*>(sB_cur + b_r0 + in * (16 * BK) + col_off);
        #pragma unroll
        for (int im = 0; im < IM_T; ++im)
          #pragma unroll
          for (int in = 0; in < IN_T; ++in)
            yskn_hip::wmma_s8s8(d_acc[im][in], af[im], bf[in]);
      }

      if (step + 1 < total_steps) {
        store_swiz(sA8 + nbuf * (BM * BK), va_n, 0);
        #pragma unroll
        for (int it = 0; it < B_IT; ++it) {
          store_swiz(sB8 + nbuf * (BN_K * BK), wb_n[it], it * (128 * BK));
        }
        __syncthreads();
      }
    }

    // End of 512-col group: fold directly in WMMA accumulator registers (ZERO s_ep LDS, ZERO __syncwarp!)
    if constexpr (EXACT) {
      const int* const s_ag_g = s_ag + (g & 1) * BM;
      #pragma unroll
      for (int im = 0; im < IM_T; ++im) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
          const long long ag = static_cast<long long>(s_ag_g[r_base_w + im * 16 + i]);
          #pragma unroll
          for (int in = 0; in < IN_T; ++in) {
            acc64[im][in][i] += ag * static_cast<long long>(d_acc[im][in][i]);
          }
        }
      }
    } else {
      const float* const s_al_g = s_al + (g & 1) * BM;
      #pragma unroll
      for (int im = 0; im < IM_T; ++im) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float al = s_al_g[r_base_w + im * 16 + i];
          #pragma unroll
          for (int in = 0; in < IN_T; ++in) {
            tot[im][in][i] = __fadd_rn(tot[im][in][i], __fmul_rn(static_cast<float>(d_acc[im][in][i]), al));
          }
        }
      }
    }
  }

  // Epilogue: apply unscale & RMSNorm reciprocal and write output float32 (100% coalesced 64B stores)
  const int c_base_w = col_warp * (16 * IN_T) + lr;
  #pragma unroll
  for (int im = 0; im < IM_T; ++im) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int r_loc  = r_base_w + im * 16 + i;
      const int r_glob = row + r_loc;
      if (r_glob < P.R) {
        const float us_r = EXACT ? s_us[r_loc] : 1.f;
        const float nr_r = seg.S ? s_norm[r_loc] : 1.f;
        #pragma unroll
        for (int in = 0; in < IN_T; ++in) {
          const int c_glob = col + c_base_w + in * 16;
          if (c_glob < seg.t.N) {
            float val;
            if constexpr (EXACT) {
              val = __fmul_rn(__ll2float_rn(acc64[im][in][i]), us_r);
              if (seg.S) val = __fmul_rn(val, nr_r);
            } else {
              val = seg.S ? __fmul_rn(tot[im][in][i], nr_r) : tot[im][in][i];
            }
            seg.y[static_cast<size_t>(r_glob) * seg.ldy + c_glob] = val;
          }
        }
      }
    }
  }
}
#else
constexpr int BM = 64;
constexpr int BN = 128;
constexpr int BK = 64;
constexpr int WM = 2;
constexpr int WN = 4;
constexpr int NW = WM * WN;        // 8 warps
constexpr int NT = NW * 32;        // 256 threads
constexpr int LD = BK + 8;         // 72 halfs -> 144 B/row (zero bank conflicts)
constexpr int LD8 = BK + 8;        // HIP: int8 rows of 72 bytes (16 rows of a WMMA operand hit 32 different banks)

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
    if (g > 0) __syncthreads();   // the previous group's epilogue reads s_al / s_ag (HIP port fix)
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
#endif

static void launch_g6_volta(const Q35G6Args& Q, int col_tiles, int groups, bool exact, hipStream_t st) {
  const int row_tiles = (Q.R + BM - 1) / BM;
#if defined(__HIP_PLATFORM_AMD__)
  if (exact) {
    g6_volta_kernel<true><<<row_tiles * col_tiles, NT_AMD, SMEM_BYTES_EXACT, st>>>(Q, row_tiles, col_tiles, groups);
  } else {
    g6_volta_kernel<false><<<row_tiles * col_tiles, NT_AMD, SMEM_BYTES_FAST, st>>>(Q, row_tiles, col_tiles, groups);
  }
#else
  if (exact) {
    g6_volta_kernel<true><<<row_tiles * col_tiles, NT, SMEM_BYTES, st>>>(Q, row_tiles, col_tiles, groups);
  } else {
    g6_volta_kernel<false><<<row_tiles * col_tiles, NT, SMEM_BYTES, st>>>(Q, row_tiles, col_tiles, groups);
  }
#endif
}

} // namespace g6_volta
