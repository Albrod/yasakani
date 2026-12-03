// SPDX-License-Identifier: Apache-2.0
// Prompt-only NVFP4 expert products on a Blackwell GeForce GPU.
// Storage is the existing row-major E2M1 weight with one E4M3 scale per 16.
// Big-tile SMEM-staged form: 256 threads (8 warps = 64 channel rows) x 64 routed
// pairs per tile. Each K=64 slice of the up-to-64 pairs' packed activations & scales
// is gathered once cooperatively into conflict-free SMEM (8x gather reduction) and
// each warp reuses its 8 weight rows across all 1..4 16-pair MMA sub-tiles (4x weight reuse).
#include <cuda_runtime.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include "ink2_expert_tile.cuh"

namespace {
constexpr int threads = 256;
constexpr int warp_channel_rows = 8;
constexpr int block_channel_rows = (threads / 32) * warp_channel_rows;  // 64
constexpr int bm_pairs = 64;
constexpr int bm_tiles = bm_pairs / 16;  // 4
constexpr int sx_stride = 12;            // 12 uint32s (48B): 8B-aligned + bank-conflict-free reads

// Each eight lanes pack one block of 16 activations. Further planes encode
// the residual times eight to keep its scale in the E4M3 range.
template<int Planes>
__global__ void pack_input(const float* x, u8* scratch, int elements) {
  int pair = blockIdx.x * blockDim.x + threadIdx.x;
  if (pair >= elements / 2) return;  // elements is a multiple of 64
  float2 v = reinterpret_cast<const float2*>(x)[pair];
  const size_t packed_bytes = static_cast<size_t>(elements / 2);
  const size_t plane_bytes = packed_bytes + static_cast<size_t>(elements / 16);
#pragma unroll
  for (int p = 0; p < Planes; ++p) {
    float m = fmaxf(fabsf(v.x), fabsf(v.y));
#pragma unroll
    for (int offset = 4; offset; offset >>= 1)
      m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, offset, 8));
    u8 sc = __nv_cvt_float_to_fp8(m / 6.0f, __NV_SATFINITE, __NV_E4M3);
    // Even a denormal input has a well-defined representation.
    if (!sc) sc = 1;
    float scale = __half2float(__half(__nv_cvt_fp8_to_halfraw(sc, __NV_E4M3)));
    float inv = 1.0f / scale;
    u8 byte = __nv_cvt_float2_to_fp4x2(make_float2(v.x * inv, v.y * inv), __NV_E2M1, cudaRoundNearest);
    u8* plane = scratch + static_cast<size_t>(p) * plane_bytes;
    plane[pair] = byte;
    if (!(pair & 7)) plane[packed_bytes + pair / 8] = sc;
    if (p + 1 < Planes) {
      float2 q = __half22float2(__half2(__nv_cvt_fp4x2_to_halfraw2(byte, __NV_E2M1)));
      v.x = (v.x - q.x * scale) * 8.0f;
      v.y = (v.y - q.y * scale) * 8.0f;
    }
  }
}

__device__ __forceinline__ unsigned word(const u8* base, int index) {
  return reinterpret_cast<const unsigned*>(base)[index];
}

__device__ __forceinline__ void multiply(float (&sum)[4], unsigned a0, unsigned a1,
    unsigned a2, unsigned a3, unsigned b0, unsigned b1, unsigned sa, unsigned sb) {
  asm volatile(
      "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {0,0}, {%11}, {0,0};"
      : "+f"(sum[0]), "+f"(sum[1]), "+f"(sum[2]), "+f"(sum[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sa), "r"(sb));
}

// One CTA (8 warps = 64 channel rows) processes up to 64 routed pairs per tile.
// Row pairs in w13 are interleaved gate and up. w2 writes the original
// (token, router slot) so that the existing combiner keeps its ordering.
template<int Planes, bool GateUp>
__global__ void __launch_bounds__(256, 2) products(ExpMArgs a) {
  const int expert_index = blockIdx.y;
  if (expert_index >= *a.gcount) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31, warp = tid >> 5, group = lane >> 2, sub = lane & 3;
  const int channel = blockIdx.x * block_channel_rows + warp * warp_channel_rows;
  const bool warp_active = channel < a.rows;
  const int expert = a.gexp[expert_index];
  const int end = a.goff[expert_index + 1];
  const size_t weight_row = static_cast<size_t>(expert) * a.rows + static_cast<size_t>(warp_active ? (channel + group) : 0);
  const u8* w = a.w + weight_row * static_cast<size_t>(a.cols / 2);
  const u8* scales = a.sc + weight_row * static_cast<size_t>(a.cols / 16);
  const size_t packed_bytes = static_cast<size_t>(a.input_rows) * static_cast<size_t>(a.cols / 2);
  const size_t plane_bytes = packed_bytes + static_cast<size_t>(a.input_rows) * static_cast<size_t>(a.cols / 16);
  const float factor = 2.0f * a.factor[expert];

  __shared__ int s_pair[bm_pairs];
  __shared__ int s_row[bm_pairs];
  __shared__ __align__(8) unsigned sX[Planes][bm_pairs][sx_stride];
  __shared__ unsigned sS[Planes][bm_pairs];

  // 256 threads = 64 pairs x 4 threads/pair -> 1 uint2 (8 bytes = 16 FP4) per thread per plane.
  const int p_load = tid >> 2;  // 0..63
  const int u2_load = tid & 3;  // 0..3

  for (int g = a.goff[expert_index]; g < end; g += bm_pairs) {
    const int np = (end - g < bm_pairs) ? (end - g) : bm_pairs;
    const int nt = (np + 15) >> 4;  // 1..4 active 16-pair sub-tiles
    if (tid < bm_pairs) {
      const int i = g + tid;
      const int pr = (i < end) ? a.gpairs[i] : 0;
      s_pair[tid] = pr;
      s_row[tid] = GateUp ? (pr / a.k) : pr;
    }
    __syncthreads();

    const int my_row = s_row[p_load];
    const bool my_valid = p_load < np;

    float sums[bm_tiles][Planes][4];
#pragma unroll
    for (int t = 0; t < bm_tiles; ++t) {
#pragma unroll
      for (int p = 0; p < Planes; ++p) {
        sums[t][p][0] = 0.0f;
        sums[t][p][1] = 0.0f;
        sums[t][p][2] = 0.0f;
        sums[t][p][3] = 0.0f;
      }
    }

    for (int k = 0; k < a.cols; k += 64) {
      // Cooperatively gather all Planes for the up-to-64 pairs' k..k+63 slice into SMEM once per CTA.
#pragma unroll
      for (int p = 0; p < Planes; ++p) {
        const u8* plane = a.nvfp4_scratch + static_cast<size_t>(p) * plane_bytes;
        uint2 xv = make_uint2(0u, 0u);
        if (my_valid) {
          const u8* xp = plane + static_cast<size_t>(my_row) * static_cast<size_t>(a.cols / 2) + (k / 2) + u2_load * 8;
          xv = *reinterpret_cast<const uint2*>(xp);
        }
        *reinterpret_cast<uint2*>(&sX[p][p_load][u2_load * 2]) = xv;
        if (u2_load == 0) {
          sS[p][p_load] = my_valid
              ? word(plane + packed_bytes + static_cast<size_t>(my_row) * static_cast<size_t>(a.cols / 16), k / 64)
              : 0u;
        }
      }
      __syncthreads();

      if (warp_active) {
        // Load warp's 8 weight rows once and reuse across all 1..4 active 16-pair sub-tiles & all Planes.
        const unsigned b0 = word(w, k / 8 + sub);
        const unsigned b1 = word(w, k / 8 + 4 + sub);
        const unsigned sb = word(scales, k / 64);
#pragma unroll
        for (int t = 0; t < bm_tiles; ++t) {
          if (t >= nt) break;
          const int r0 = t * 16 + group;
          const int r1 = r0 + 8;
          const int rs = r0 + 8 * (lane & 1);
#pragma unroll
          for (int p = 0; p < Planes; ++p) {
            const unsigned a0 = sX[p][r0][sub];
            const unsigned a1 = sX[p][r1][sub];
            const unsigned a2 = sX[p][r0][4 + sub];
            const unsigned a3 = sX[p][r1][4 + sub];
            const unsigned sa = sS[p][rs];
            multiply(sums[t][p], a0, a1, a2, a3, b0, b1, sa, sb);
          }
        }
      }
      __syncthreads();
    }

    if (warp_active) {
#pragma unroll
      for (int t = 0; t < bm_tiles; ++t) {
        if (t >= nt) break;
        float values[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          float v = sums[t][Planes - 1][i];
#pragma unroll
          for (int p = Planes - 2; p >= 0; --p) v = sums[t][p][i] + v * 0.125f;
          values[i] = v * factor;
        }
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          const int idx = t * 16 + group + 8 * half;
          if (idx >= np) continue;
          const float v0 = values[2 * half], v1 = values[2 * half + 1];
          const int col = channel + 2 * sub;
          ink2_store_pair<GateUp>(a, s_pair[idx], col, v0, v1);
        }
      }
    }
    __syncthreads();
  }
}

template<int Planes>
cudaError_t launch(const ExpMArgs& a, bool gate_up, cudaStream_t stream) {
  int elements = a.input_rows * a.cols;
  pack_input<Planes><<<(elements / 2 + threads - 1) / threads, threads, 0, stream>>>(
      a.x, a.nvfp4_scratch, elements);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return err;
  // grid / nchunk is only an estimate in the scalar kernel. Launch the full
  // index bound here, including experts with unusually low routing frequency.
  dim3 grid((a.rows + block_channel_rows - 1) / block_channel_rows, a.expert_slots);
  if (gate_up) products<Planes, true><<<grid, threads, 0, stream>>>(a);
  else products<Planes, false><<<grid, threads, 0, stream>>>(a);
  return cudaGetLastError();
}
} // namespace

bool ink2_nvfp4_available() {
  int dev = 0;
  cudaDeviceProp prop{};
  if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&prop, dev) != cudaSuccess ||
      prop.major != 12 || prop.minor != 0) return false;
  cudaFuncAttributes attr{};
  if (cudaFuncGetAttributes(&attr, products<1, true>) == cudaSuccess) return true;
  cudaGetLastError();
  return false;
}

cudaError_t ink2_nvfp4_experts(const ExpMArgs& a, bool gate_up, cudaStream_t stream) {
  switch (a.nvfp4_planes) {
    case 1: return launch<1>(a, gate_up, stream);
    case 2: return launch<2>(a, gate_up, stream);
    case 3: return launch<3>(a, gate_up, stream);
    case 4: return launch<4>(a, gate_up, stream);
    default: return cudaErrorInvalidValue;
  }
}
