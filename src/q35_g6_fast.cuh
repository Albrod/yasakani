// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
//
// Included by q35_g6.cu. Prefill-only (M >= 128, body GEMMs) zero-reload,
// 16-warp/SM FP32-accumulated INT8 Tensor Core GEMM (`YSKN_Q35_PF_FAST_GEMM`):
//   - Primary A (`fast_mode = 2`, default): 128x128 tile, 16 warps (512 th, 1 CTA/SM),
//       BK=64, 4-stage cp.async, 66,560 B SMEM.
//   - Primary B (`fast_mode = 3`, env=2):   128x128 tile, 16 warps (512 th, 1 CTA/SM),
//       BK=128, 3-stage cp.async, 99,328 B SMEM (half the syncs per 512-col group).
//   - Small-Grid (`fast_mode = 1`, env=3 or small grid): 64x128 tile, 8 warps
//       (256 th, 2 CTAs/SM = 16 warps/SM), BK=64, 3-stage cp.async, 37,376 B SMEM/CTA.
//
// All three use RM=2, RN=4 (32 FP32 totals + 32 INT32 dots), zero SMEM reloads,
// once-per-512-col-group FP32 FMA (exact INT32->FP32 conversion since |dot| <= 8.26e6 < 2^23),
// 2D L2 CTA swizzling (GROUP_N=8), and arbitrary P.R >= 128 row-tail support.

template <int RM, int RN, int WM, int WN, int BK, int STAGES>
struct G6FastTile {
  static constexpr int Rows    = 16 * RM * WM;
  static constexpr int Cols    = 8 * RN * WN;
  static constexpr int Threads = 32 * WM * WN;
  static constexpr int ABytes  = Rows * BK;
  static constexpr int BBytes  = Cols * BK;
  static constexpr int OpBytes = STAGES * (ABytes + BBytes);
  // Trailing 2*Rows floats: double-buffered s_alpha[2][Rows] during loop, aliased by norm[Rows] at epilogue.
  static constexpr size_t Shared = static_cast<size_t>(OpBytes) + static_cast<size_t>(2 * Rows) * sizeof(float);
  static_assert(RM == 2, "RM must be 2 for zero-reload 16-warp register budget");
  static_assert(RN == 4, "RN must be 4 (32 cols/warp)");
  static_assert(BK == 64 || BK == 128, "BK must be 64 or 128");
  static_assert(512 % BK == 0, "512 must be divisible by BK");
  static_assert(Cols % 16 == 0, "Cols must be a multiple of 16");
  static_assert(ABytes % (16 * Threads) == 0, "ABytes alignment");
  static_assert(BBytes % (16 * Threads) == 0, "BBytes alignment");
  static_assert(Threads % (BK / 16) == 0, "Threads must divide A chunk row stride");
  static_assert((Threads / (BK / 16)) % 8 == 0, "A batch row stride must preserve swizzle");
  static_assert(Threads % BK == 0, "Threads must divide B tile stride");
  static_assert(Shared <= 101376, "G6FastTile SMEM exceeds 99 KB limit");
};

template <int RM, int RN, int WM, int WN, int BK, int STAGES, int MIN_BLKS>
__global__ void __launch_bounds__((G6FastTile<RM, RN, WM, WN, BK, STAGES>::Threads), MIN_BLKS)
g6_fast_kernel(const __grid_constant__ Q35G6Args P, int row_tiles, int col_tiles, int groups) {
  using Tile = G6FastTile<RM, RN, WM, WN, BK, STAGES>;
  constexpr int K32_PER_STEP = BK / 32;                        // 2 for BK=64, 4 for BK=128
  constexpr int STEPS_PER_G  = 512 / BK;                       // 8 for BK=64, 4 for BK=128
  constexpr int A_CHUNKS_ROW = BK / 16;                        // 4 for BK=64, 8 for BK=128
  constexpr int A_BATCHES    = Tile::ABytes / (16 * Tile::Threads);
  constexpr int B_BATCHES    = Tile::BBytes / (16 * Tile::Threads);
  constexpr int A_ROWS_BATCH = Tile::Threads / A_CHUNKS_ROW;   // 128 or 64
  constexpr int B_T16_BATCH  = Tile::Threads / BK;             // 8 or 4

  extern __shared__ __align__(128) unsigned char storage[];
  auto* const stage_a = storage;
  auto* const stage_b = stage_a + STAGES * Tile::ABytes;
  auto* const s_alpha = reinterpret_cast<float*>(storage + Tile::OpBytes);

  const int tid      = threadIdx.x;
  const int warp     = tid >> 5;
  const int lane     = tid & 31;
  const int row_warp = warp / WN;
  const int col_warp = warp % WN;

  // 2D L2 CTA swizzle: group 8 column tiles together while sweeping rows so
  // concurrent CTAs reuse both A (8x) and B (up to row_tiles x) in L2.
  constexpr int GROUP_N = 8;
  const int group_size  = row_tiles * GROUP_N;
  const int group_id    = static_cast<int>(blockIdx.x) / group_size;
  const int col_start   = group_id * GROUP_N;
  const int group_cols  = min(GROUP_N, col_tiles - col_start);
  const int in_group    = static_cast<int>(blockIdx.x) - group_id * group_size;
  const int row_tile    = in_group / group_cols;
  const int column_tile = col_start + (in_group - row_tile * group_cols);
  const int row         = row_tile * Tile::Rows;

  int segment = 0;
  if (P.n_seg > 1 && column_tile >= P.seg[1].cta_begin) segment = 1;
  if (P.n_seg > 2 && column_tile >= P.seg[2].cta_begin) segment = 2;
  const Q35G6Seg& seg = P.seg[segment];

  const int col   = (column_tile - seg.cta_begin) * Tile::Cols;
  const int width = seg.t.Kc;
  const auto* const a_base = seg.qx + static_cast<size_t>(row) * width;
  const auto* const b_base = seg.w8 + static_cast<size_t>(col / 16) * width;
  const auto* const alpha  = seg.alpha + static_cast<size_t>(row) * groups;
  const unsigned a_shared  = static_cast<unsigned>(__cvta_generic_to_shared(stage_a));
  const unsigned b_shared  = static_cast<unsigned>(__cvta_generic_to_shared(stage_b));

  const int ar0       = tid / A_CHUNKS_ROW;
  const int ak0       = tid % A_CHUNKS_ROW;
  const int swz0      = (BK == 128) ? (ak0 ^ (ar0 & 7)) : (ak0 ^ ((ar0 >> 1) & 3));
  const unsigned a_s0 = a_shared + static_cast<unsigned>(ar0 * BK + 16 * swz0);
  const auto* const a_g0 = a_base + static_cast<size_t>(ar0) * width + 16 * ak0;

  const int t16_0     = tid / BK;
  const int boff0     = tid % BK;
  const unsigned b_s0 = b_shared + static_cast<unsigned>(16 * tid);
  const auto* const b_g0 = b_base + static_cast<size_t>(t16_0) * width + boff0;

  auto load_stage = [&](int slot, int step) {
    const unsigned a_slot_off = a_s0 + static_cast<unsigned>(slot * Tile::ABytes);
    const unsigned b_slot_off = b_s0 + static_cast<unsigned>(slot * Tile::BBytes);
    const size_t k_off = static_cast<size_t>(step) * BK;
    #pragma unroll
    for (int batch = 0; batch < A_BATCHES; ++batch) {
      if (row + ar0 + batch * A_ROWS_BATCH < P.R) {
        mt_cp16s(a_slot_off + static_cast<unsigned>(batch * A_ROWS_BATCH * BK),
                 a_g0 + static_cast<size_t>(batch * A_ROWS_BATCH) * width + k_off);
      }
    }
    #pragma unroll
    for (int batch = 0; batch < B_BATCHES; ++batch) {
      mt_cp16s(b_slot_off + static_cast<unsigned>(batch * 16 * Tile::Threads),
               b_g0 + static_cast<size_t>(batch * B_T16_BATCH) * width + k_off);
    }
  };

  const int total_steps = groups * STEPS_PER_G;
  #pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < total_steps) load_stage(s, s);
    mt_cp_commit();
  }

  const int local_row = lane & 15;
  const int row_group = lane >> 2;
  const int lane_col  = lane & 3;
  const unsigned a_warp = a_shared + static_cast<unsigned>((16 * RM * row_warp + local_row) * BK);
  const unsigned b_warp = b_shared + static_cast<unsigned>((2 * col_warp * BK + lane) * 16);

  float totals[RM][RN][4];
  #pragma unroll
  for (int i = 0; i < RM; ++i) {
    #pragma unroll
    for (int j = 0; j < RN; ++j) {
      totals[i][j][0] = totals[i][j][1] = totals[i][j][2] = totals[i][j][3] = 0.f;
    }
  }

  int read_slot = 0;
  int load_slot = STAGES - 1;

  for (int g = 0; g < groups; ++g) {
    // Double-buffered by (g & 1): written before st=0's __syncthreads(), read at end of group g.
    float* const al_buf = s_alpha + (g & 1) * Tile::Rows;
    if (tid < Tile::Rows) {
      al_buf[tid] = (row + tid < P.R) ? __ldg(alpha + static_cast<size_t>(tid) * groups + g) : 0.f;
    }

    int dots[RM][RN][4];

    auto consume = [&](int slot, auto first_step_tag) {
      constexpr bool FIRST_STEP = decltype(first_step_tag)::value;
      const unsigned a_slot = a_warp + static_cast<unsigned>(slot * Tile::ABytes);
      const unsigned b_slot = b_warp + static_cast<unsigned>(slot * Tile::BBytes);

      auto run_k32 = [&](int k32, auto zero_acc_tag) {
        constexpr bool ZERO_ACC = decltype(zero_acc_tag)::value;
        uint4 first, second;
        const unsigned b_addr = b_slot + static_cast<unsigned>(512 * k32);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                     : "=r"(first.x), "=r"(first.y), "=r"(first.z), "=r"(first.w)
                     : "r"(b_addr));
        asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                     : "=r"(second.x), "=r"(second.y), "=r"(second.z), "=r"(second.w)
                     : "r"(b_addr + static_cast<unsigned>(BK * 16)));
#else
        (void)b_addr; first = make_uint4(0u, 0u, 0u, 0u); second = make_uint4(0u, 0u, 0u, 0u);
#endif
        const uint2 weights[4] = {
          make_uint2(first.x, first.y),
          make_uint2(first.z, first.w),
          make_uint2(second.x, second.y),
          make_uint2(second.z, second.w),
        };

        const int ak  = 2 * k32 + (lane >> 4);
        const int swz = (BK == 128) ? (ak ^ (local_row & 7)) : (ak ^ ((local_row >> 1) & 3));
        const unsigned a_k = a_slot + static_cast<unsigned>(16 * swz);

        // Register double-buffer A across RM=2: issue both ldmatrix before MMAs.
        unsigned a[2][4];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                     : "=r"(a[0][0]), "=r"(a[0][1]), "=r"(a[0][2]), "=r"(a[0][3])
                     : "r"(a_k));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                     : "=r"(a[1][0]), "=r"(a[1][1]), "=r"(a[1][2]), "=r"(a[1][3])
                     : "r"(a_k + static_cast<unsigned>(16 * BK)));
#else
        a[0][0] = a[0][1] = a[0][2] = a[0][3] = 0u;
        a[1][0] = a[1][1] = a[1][2] = a[1][3] = 0u;
#endif

        #pragma unroll
        for (int i = 0; i < RM; ++i) {
          #pragma unroll
          for (int j = 0; j < RN; ++j) {
            if constexpr (ZERO_ACC) {
              g6_mma0(dots[i][j], a[i], weights[j]);
            } else {
              mt_mma(dots[i][j], a[i], weights[j]);
            }
          }
        }
      };

      run_k32(0, std::integral_constant<bool, FIRST_STEP>{});
      #pragma unroll
      for (int k32 = 1; k32 < K32_PER_STEP; ++k32) {
        run_k32(k32, std::false_type{});
      }
    };

    // st == 0: zero-init dots on k32 == 0 via g6_mma0.
    {
      const int step  = g * STEPS_PER_G;
      const int ahead = step + (STAGES - 1);
      g6_cp_wait<STAGES - 2>();
      __syncthreads();
      if (ahead < total_steps) load_stage(load_slot, ahead);
      mt_cp_commit();
      consume(read_slot, std::true_type{});
      if (++read_slot == STAGES) read_slot = 0;
      if (++load_slot == STAGES) load_slot = 0;
    }

    // st == 1 .. STEPS_PER_G - 1: accumulate into dots via mt_mma.
    #pragma unroll 1
    for (int st = 1; st < STEPS_PER_G; ++st) {
      const int step  = g * STEPS_PER_G + st;
      const int ahead = step + (STAGES - 1);
      g6_cp_wait<STAGES - 2>();
      __syncthreads();
      if (ahead < total_steps) load_stage(load_slot, ahead);
      mt_cp_commit();
      consume(read_slot, std::false_type{});
      if (++read_slot == STAGES) read_slot = 0;
      if (++load_slot == STAGES) load_slot = 0;
    }

    // Once per 512-col group: exact INT32->FP32 conversion + FMA with group alpha.
    #pragma unroll
    for (int i = 0; i < RM; ++i) {
      const int r0 = 16 * (RM * row_warp + i) + row_group;
      const float al_lo = al_buf[r0];
      const float al_hi = al_buf[r0 + 8];
      #pragma unroll
      for (int j = 0; j < RN; ++j) {
        totals[i][j][0] = __fmaf_rn(__int2float_rn(dots[i][j][0]), al_lo, totals[i][j][0]);
        totals[i][j][1] = __fmaf_rn(__int2float_rn(dots[i][j][1]), al_lo, totals[i][j][1]);
        totals[i][j][2] = __fmaf_rn(__int2float_rn(dots[i][j][2]), al_hi, totals[i][j][2]);
        totals[i][j][3] = __fmaf_rn(__int2float_rn(dots[i][j][3]), al_hi, totals[i][j][3]);
      }
    }
  }

  // Compute optional RMS norm reciprocal into s_alpha (free now) and set us_out=1.0f.
  __syncthreads();
  float* const norm = s_alpha;
  if (tid < Tile::Rows) {
    const int r_global = row + tid;
    if (r_global < P.R) {
      if (column_tile == 0 && P.us_out) {
        P.us_out[r_global] = 1.f;
      }
      if (seg.S) {
        const float* const parts = seg.S + static_cast<size_t>(r_global) * P.xsm_sst;
        float sum = 0.f;
        for (int b = 0; b < P.xsm_nb; ++b) sum = __fadd_rn(sum, parts[b]);
        const float mean = __fadd_rn(__fdiv_rn(sum, P.xsm_n), P.eps);
        norm[tid] = P.pm ? pm_rsqrt(mean) : rsqrtf(mean);
      } else {
        norm[tid] = 1.f;
      }
    } else {
      norm[tid] = 0.f;
    }
  }
  __syncthreads();

  // Epilogue: apply optional RMS norm and store float2 with arbitrary P.R tail guard.
  const int output_col = col + 8 * RN * col_warp + 2 * lane_col;
  #pragma unroll
  for (int i = 0; i < RM; ++i) {
    const int r0 = 16 * (RM * row_warp + i) + row_group;
    const int r1 = r0 + 8;
    const int g0 = row + r0;
    const int g1 = row + r1;
    const float n0 = norm[r0];
    const float n1 = norm[r1];
    float* const y0_base = seg.y + static_cast<size_t>(g0) * seg.ldy + output_col;
    float* const y1_base = seg.y + static_cast<size_t>(g1) * seg.ldy + output_col;
    if (g0 < P.R) {
      #pragma unroll
      for (int j = 0; j < RN; ++j) {
        float v0 = totals[i][j][0], v1 = totals[i][j][1];
        if (seg.S) {
          v0 = __fmul_rn(v0, n0);
          v1 = __fmul_rn(v1, n0);
        }
        *reinterpret_cast<float2*>(y0_base + 8 * j) = make_float2(v0, v1);
      }
    }
    if (g1 < P.R) {
      #pragma unroll
      for (int j = 0; j < RN; ++j) {
        float v2 = totals[i][j][2], v3 = totals[i][j][3];
        if (seg.S) {
          v2 = __fmul_rn(v2, n1);
          v3 = __fmul_rn(v3, n1);
        }
        *reinterpret_cast<float2*>(y1_base + 8 * j) = make_float2(v2, v3);
      }
    }
  }
}

template <int RM, int RN, int WM, int WN, int BK, int STAGES, int MIN_BLKS>
static bool g6_prepare_fast_one() {
  using Tile = G6FastTile<RM, RN, WM, WN, BK, STAGES>;
  auto kern = g6_fast_kernel<RM, RN, WM, WN, BK, STAGES, MIN_BLKS>;
  int occ = 0;
  if (cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(Tile::Shared)) != cudaSuccess)
    return false;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kern, Tile::Threads, Tile::Shared) != cudaSuccess || occ < MIN_BLKS)
    return false;
  return true;
}

template <int RM, int RN, int WM, int WN, int BK, int STAGES, int MIN_BLKS>
static void g6_launch_fast(const Q35G6Args& P, int col_tiles, int groups, cudaStream_t st) {
  using Tile = G6FastTile<RM, RN, WM, WN, BK, STAGES>;
  const int row_tiles = (P.R + Tile::Rows - 1) / Tile::Rows;
  g6_fast_kernel<RM, RN, WM, WN, BK, STAGES, MIN_BLKS>
      <<<row_tiles * col_tiles, Tile::Threads, Tile::Shared, st>>>(P, row_tiles, col_tiles, groups);
}
