// SPDX-License-Identifier: Apache-2.0
// Wide prompt products (R > 32):
//   1. prompt_packed_tc (packed_prefill = 1): BF16 Tensor Core tiled GEMM
//      (mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32, sm_80+) with FP32
//      accumulation. Handles NVFP4, MXFP8, Q3 and BF16 weights (exact in BF16),
//      split inputs (g_down), arbitrary rows per job (w_sink, k/v_wproj), and
//      arbitrary nrhs > 32.
//   2. prompt_packed (packed_prefill = 2): legacy scalar FP32 FMA path kept as
//      fallback / A-B baseline.
#if !defined(__HIP_PLATFORM_AMD__)
#include <cuda_bf16.h>
#endif

namespace {
constexpr int prompt_out = 16;
constexpr int prompt_in = 8;
constexpr int prompt_warps = 12;

constexpr int pp_bm = 64;
constexpr int pp_bn = 64;
constexpr int pp_bk = 64;
constexpr int pp_smem_stride = 72;  // 72 u16 = 144 B (16B aligned, conflict-free 32b fragment loads)

__device__ __forceinline__ unsigned pp_pack_bf16x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<unsigned*>(&v);
#else
  return (unsigned)kv_bfloat(lo) | ((unsigned)kv_bfloat(hi) << 16);
#endif
}

__device__ __forceinline__ void pp_mma_m16n8k16(float* c, const unsigned* a, unsigned b0, unsigned b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}

// 256 threads = 8 warps = 4 (M) x 2 (N). Each warp computes 16 x 32 via four m16n8k16 tiles.
// Grid: (ceil(nrhs / 64), sum_j ceil(job[j].rows / 64)) so all M-tiles of a weight slice share L2.
__global__ void __launch_bounds__(256, 2) prompt_packed_tc(GemvArgs a) {
  __shared__ __align__(16) u16 sA[pp_bm][pp_smem_stride];
  __shared__ __align__(16) u16 sB[pp_bn][pp_smem_stride];

  int nt_rem = static_cast<int>(blockIdx.y);
  int j = 0;
  while (j + 1 < a.njobs) {
    int j_tiles = (a.job[j].rows + pp_bn - 1) / pp_bn;
    if (nt_rem < j_tiles) break;
    nt_rem -= j_tiles;
    ++j;
  }
  const GemvJob& job = a.job[j];
  const int n0 = nt_rem * pp_bn;
  const int m0 = static_cast<int>(blockIdx.x) * pp_bm;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int tig = lane & 3;
  const int wm = warp >> 1;  // 0..3 -> 16 M rows each
  const int wn = warp & 1;   // 0..1 -> 32 N cols each

  const int a_row_base = tid >> 4;     // 0..15 (16 threads per row -> 64 floats)
  const int a_col = (tid & 15) * 4;    // 0, 4, ..., 60
  const int b_row_base = tid >> 3;     // 0..31 (8 threads per row -> 64 weights)
  const int b_col = (tid & 7) * 8;     // 0, 8, ..., 56

  float acc[4][4];
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    acc[nt][0] = 0.0f;
    acc[nt][1] = 0.0f;
    acc[nt][2] = 0.0f;
    acc[nt][3] = 0.0f;
  }

  const u8* wb = reinterpret_cast<const u8*>(job.w);
  const int fmt = job.fmt;
  const int cols = job.cols;
  const int rows = job.rows;

  for (int k0 = 0; k0 < cols; k0 += pp_bk) {
    // Load [64, 64] activations -> BF16 in sA (split is a multiple of 64, so uniform per K-tile)
    const bool use_x1 = k0 < job.split;
    const float* xbase = use_x1 ? job.x : job.x2;
    const size_t xstride = static_cast<size_t>(use_x1 ? job.split : (cols - job.split));
    const int xcol = (use_x1 ? k0 : (k0 - job.split)) + a_col;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int row = a_row_base + r * 16;
      const int m = m0 + row;
      uint2 packed = make_uint2(0u, 0u);
      if (m < a.nrhs) {
        const float4 v = KLOADF4(xbase + static_cast<size_t>(m) * xstride + xcol);
        packed = make_uint2(pp_pack_bf16x2(v.x, v.y), pp_pack_bf16x2(v.z, v.w));
      }
      *reinterpret_cast<uint2*>(&sA[row][a_col]) = packed;
    }

    // Load & decode [64, 64] weights -> BF16 in sB (NVFP4/MXFP8/Q3/BF16 are all exact in BF16)
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int row = b_row_base + r * 32;
      const int n = n0 + row;
      uint4 packed = make_uint4(0u, 0u, 0u, 0u);
      if (n < rows) {
        if (fmt == INK2_DFMT_BF16) {
          packed = *reinterpret_cast<const uint4*>(job.w + static_cast<size_t>(n) * cols + (k0 + b_col));
        } else {
          const K_PKW pk = k_pkload(wb, job.sc, fmt, static_cast<size_t>(n), cols, k0 + b_col);
          float w[8];
          const float scl = k_pkdec(pk, fmt, w);
          packed.x = pp_pack_bf16x2(w[0] * scl, w[1] * scl);
          packed.y = pp_pack_bf16x2(w[2] * scl, w[3] * scl);
          packed.z = pp_pack_bf16x2(w[4] * scl, w[5] * scl);
          packed.w = pp_pack_bf16x2(w[6] * scl, w[7] * scl);
        }
      }
      *reinterpret_cast<uint4*>(&sB[row][b_col]) = packed;
    }

    __syncthreads();

    const int rm0 = wm * 16 + g;
    const int rm1 = rm0 + 8;
#pragma unroll
    for (int kk = 0; kk < pp_bk; kk += 16) {
      const int ck0 = kk + tig * 2;
      const int ck1 = ck0 + 8;
      unsigned a_frag[4];
      a_frag[0] = *reinterpret_cast<const unsigned*>(&sA[rm0][ck0]);
      a_frag[1] = *reinterpret_cast<const unsigned*>(&sA[rm1][ck0]);
      a_frag[2] = *reinterpret_cast<const unsigned*>(&sA[rm0][ck1]);
      a_frag[3] = *reinterpret_cast<const unsigned*>(&sA[rm1][ck1]);
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int rn = wn * 32 + nt * 8 + g;
        const unsigned b0 = *reinterpret_cast<const unsigned*>(&sB[rn][ck0]);
        const unsigned b1 = *reinterpret_cast<const unsigned*>(&sB[rn][ck1]);
        pp_mma_m16n8k16(acc[nt], a_frag, b0, b1);
      }
    }

    __syncthreads();
  }

  const int row0 = m0 + wm * 16 + g;
  const int row1 = row0 + 8;
  const int col_base = n0 + wn * 32 + tig * 2;
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const int col0 = col_base + nt * 8;
    const int col1 = col0 + 1;
    if (row0 < a.nrhs) {
      if (col0 < rows) job.y[static_cast<size_t>(row0) * rows + col0] = k_jout(job, acc[nt][0]);
      if (col1 < rows) job.y[static_cast<size_t>(row0) * rows + col1] = k_jout(job, acc[nt][1]);
    }
    if (row1 < a.nrhs) {
      if (col0 < rows) job.y[static_cast<size_t>(row1) * rows + col0] = k_jout(job, acc[nt][2]);
      if (col1 < rows) job.y[static_cast<size_t>(row1) * rows + col1] = k_jout(job, acc[nt][3]);
    }
  }
}

bool packed_prompt_tc_shape(const GemvArgs& a, int& total_ntiles) {
  if (a.nrhs <= 32 || a.njobs < 1 || a.njobs > 8) return false;
  int nt = 0;
  for (int i = 0; i < a.njobs; ++i) {
    const GemvJob& j = a.job[i];
    if (j.rows <= 0 || j.cols < pp_bk || (j.cols % pp_bk) != 0 ||
        j.split < 0 || j.split > j.cols || (j.split % pp_bk) != 0) return false;
    if (j.split < j.cols && !j.x2) return false;
    if (j.fmt != INK2_DFMT_NVFP4 && j.fmt != INK2_DFMT_MXFP8 &&
        j.fmt != INK2_DFMT_Q3 && j.fmt != INK2_DFMT_BF16) return false;
    nt += (j.rows + pp_bn - 1) / pp_bn;
  }
  total_ntiles = nt;
  return nt > 0;
}

template<int Format>
__device__ __forceinline__ void prompt_tile(const GemvJob& job, int out0, int in0,
    int column, const float (&x)[prompt_in][8], float (&partials)[prompt_out][prompt_in][prompt_warps + 1]) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  for (int base = 0; base < prompt_out; base += 4) {
    K_PKW packed[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
      packed[i] = k_pkload(reinterpret_cast<const u8*>(job.w), job.sc, Format,
                           out0 + base + i, job.cols, column);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float w[8], partial[prompt_in];
      const float scale = k_pkdec(packed[i], Format, w);
#pragma unroll
      for (int token = 0; token < prompt_in; ++token) {
        float sum = 0.0f;
#pragma unroll
        for (int e = 0; e < 8; ++e) sum = fmaf(w[e], x[token][e], sum);
        partial[token] = sum * scale;
      }
      float sum = k_warp_sum8t(partial);
      if (!(lane & 3)) partials[base + i][lane / 4][warp] = sum;
    }
  }
  __syncthreads();
  for (int i = threadIdx.x; i < prompt_out * prompt_in; i += blockDim.x) {
    const int row = i / prompt_in, token = i % prompt_in;
    float sum = 0.0f;
    for (int warp_index = 0; warp_index < blockDim.x / 32; ++warp_index)
      sum += partials[row][token][warp_index];
    job.y[static_cast<size_t>(in0 + token) * job.rows + out0 + row] = k_jout(job, sum);
  }
  __syncthreads();
}

__global__ void __launch_bounds__(384, 1) prompt_packed(GemvArgs a) {
  __shared__ float partials[prompt_out][prompt_in][prompt_warps + 1];
  const int groups = a.nrhs / prompt_in;
  const int in0 = (blockIdx.x % groups) * prompt_in;
  const int column = threadIdx.x * 8;
  const float* previous = nullptr;
  float x[prompt_in][8];
  for (int tile = blockIdx.x / groups; tile < a.blocks; tile += gridDim.x / groups) {
    int row = tile * prompt_out, j = 0;
    while (row >= a.job[j].rows) row -= a.job[j++].rows;
    const GemvJob& job = a.job[j];
    if (previous != job.x) {
      previous = job.x;
#pragma unroll
      for (int i = 0; i < prompt_in; ++i) {
        const float* v = job.x + static_cast<size_t>(in0 + i) * job.cols + column;
        const float4 lo = KLOADF4(v), hi = KLOADF4(v + 4);
        x[i][0] = lo.x; x[i][1] = lo.y; x[i][2] = lo.z; x[i][3] = lo.w;
        x[i][4] = hi.x; x[i][5] = hi.y; x[i][6] = hi.z; x[i][7] = hi.w;
      }
    }
    if (job.fmt == INK2_DFMT_NVFP4)
      prompt_tile<INK2_DFMT_NVFP4>(job, row, in0, column, x, partials);
    else
      prompt_tile<INK2_DFMT_MXFP8>(job, row, in0, column, x, partials);
  }
}

bool packed_prompt_shape(const GemvArgs& a, int threads) {
  if (a.nrhs <= 32 || a.nrhs % prompt_in || threads > prompt_warps * 32 || threads % 32) return false;
  for (int i = 0; i < a.njobs; ++i) {
    const GemvJob& j = a.job[i];
    if (j.rows % prompt_out || j.cols != threads * 8 || j.split != j.cols ||
        (j.fmt != INK2_DFMT_NVFP4 && j.fmt != INK2_DFMT_MXFP8)) return false;
  }
  return true;
}
}  // namespace
