// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
// cuBLAS-free GPU kernels for Inkling-2 TreeDraft (beam search + native BF16 GEMV/GEMM)
// and TreeCommit (Visit conv history ring commit + 4-tap row compaction).
// Portable across NVIDIA CUDA (sm_70..sm_120) and AMD ROCm HIP (RDNA3/4 Wave32).
#include <cuda_runtime.h>
#include <cuda_bf16.h>

#include "../prim/bf16_math.cuh"
#include "ink2_tree.hpp"

#include <cassert>
#include <cstddef>
#include <cstdint>

namespace inkling2::tree {
namespace {

constexpr int kDepthRows = 7;
constexpr int kGroupCount = 1024;
constexpr int kSurvivorCount = 2048;
constexpr int kStateWidth = 256;
constexpr int kNodeCapacity = 64;
constexpr int kRescoreHidden = 2304;
constexpr int kRescoreChunks = kRescoreHidden / 16;
constexpr int kMaxDotChunks = 256;
constexpr int kMaxRescoreRows = 4;
constexpr int kMaxExpandRows = 8;
constexpr int kContinuations = 4;
constexpr int kHistThreads = 128;
constexpr int kTapThreads = 128;
constexpr int kTapBuffers = 4;
constexpr long long kMaxBlocksX = 1LL << 16;
constexpr int kMaxBlocksY = 65535;

static_assert(kSurvivorCount == 2 * kGroupCount && kSurvivorCount == 2 * 1024, "2048 survivors");
static_assert(kMaxRescoreRows == 4, "rescoring keeps 4 beams");
static_assert(kMaxExpandRows * 32 <= 256, "expansion uses one warp per beam");
static_assert(kMaxExpandRows * kContinuations <= 32, "expansion ranks continuations in one warp");

constexpr uint32_t kMaskedBits = 0xF149F2CAu;     // fl(-1e30)
constexpr uint32_t kFloorBits = 0xFF61B1E6u;      // fl(-3e38)
constexpr uint32_t kTinyBits = 0x0DA24260u;       // fl(1e-30)
constexpr uint32_t kRecip127Bits = 0x3C010204u;   // fl(1/127)
constexpr unsigned kFullMask = 0xffffffffu;

__device__ __forceinline__ float td_fadd(float a, float b) { return yskn::prim::fadd_rn(a, b); }
__device__ __forceinline__ float td_fsub(float a, float b) { return yskn::prim::fsub_rn(a, b); }
__device__ __forceinline__ float td_fmul(float a, float b) { return yskn::prim::fmul_rn(a, b); }
__device__ __forceinline__ float td_fdiv(float a, float b) { return yskn::prim::fdiv_rn(a, b); }
__device__ __forceinline__ float td_i2f(int x) {
#if defined(__CUDA_ARCH__) && !defined(__HIP_PLATFORM_AMD__)
  return __int2float_rn(x);
#else
  return static_cast<float>(x);
#endif
}
__device__ __forceinline__ float td_bf16(uint16_t raw) { return yskn::prim::bf16_to_f32(raw); }
__device__ __forceinline__ float td_bf16_lo(uint32_t w) { return yskn::prim::bits_to_f32(w << 16); }
__device__ __forceinline__ float td_bf16_hi(uint32_t w) { return yskn::prim::bits_to_f32(w & 0xFFFF0000u); }

__device__ __forceinline__ int code_of(float x, float inv) {
  const float y = td_fmul(x, inv);
  if (y != y) return 0;
  return yskn::prim::f32_to_i32_rn(fminf(fmaxf(y, -127.0f), 127.0f));
}

__device__ __forceinline__ uint32_t pack_codes4(float a, float b, float c, float d, float inv) {
  return (static_cast<uint32_t>(code_of(a, inv)) & 0xFFu) |
         ((static_cast<uint32_t>(code_of(b, inv)) & 0xFFu) << 8) |
         ((static_cast<uint32_t>(code_of(c, inv)) & 0xFFu) << 16) |
         ((static_cast<uint32_t>(code_of(d, inv)) & 0xFFu) << 24);
}

__device__ __forceinline__ float quant_scale_of(float m) {
  return td_fmul(m, yskn::prim::bits_to_f32(kRecip127Bits));
}
__device__ __forceinline__ float quant_inverse_of(float m) { return (m > 0.0f) ? td_fdiv(127.0f, m) : 0.0f; }

__device__ __forceinline__ float warp_max_exact(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(kFullMask, v, off));
  return v;
}

__device__ __forceinline__ int warp_sum_int(int v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(kFullMask, v, off);
  return v;
}

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v = td_fadd(v, __shfl_xor_sync(kFullMask, v, off));
  return v;
}

__device__ float block_max_exact(float v, float* s_part) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nwarps = (blockDim.x + 31) >> 5;
  v = warp_max_exact(v);
  if (lane == 0) s_part[warp] = v;
  __syncthreads();
  if (warp == 0) {
    float w = (lane < nwarps) ? s_part[lane] : 0.0f;
    w = warp_max_exact(w);
    if (lane == 0) s_part[32] = w;
  }
  __syncthreads();
  const float r = s_part[32];
  __syncthreads();
  return r;
}

__device__ __forceinline__ void dot4_codes(const uint4& r, const uint4& q, int& acc) {
  acc = __dp4a(static_cast<int>(r.x), static_cast<int>(q.x), acc);
  acc = __dp4a(static_cast<int>(r.y), static_cast<int>(q.y), acc);
  acc = __dp4a(static_cast<int>(r.z), static_cast<int>(q.z), acc);
  acc = __dp4a(static_cast<int>(r.w), static_cast<int>(q.w), acc);
}

bool is_aligned(const void* p, size_t a) { return (reinterpret_cast<uintptr_t>(p) % a) == 0; }

unsigned int blocks_for(long long items, int threads) {
  long long b = (items + threads - 1) / threads;
  if (b < 1) b = 1;
  if (b > kMaxBlocksX) b = kMaxBlocksX;
  return static_cast<unsigned int>(b);
}

int multiprocessor_count() {
  int dev = 0, sms = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return 64;
  if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms <= 0) return 64;
  return sms;
}

// ---- cuBLAS-Free Native BF16 GEMV/GEMM for Tree Draft Small Projections ----
// One warp per output row, computing up to 4 beams simultaneously in FP32.
__global__ void __launch_bounds__(256)
tree_linear_bf16_kernel(const float* __restrict__ x, const uint16_t* __restrict__ w_bf16,
                        float* __restrict__ y, int n_rows, int out_rows, int in_cols) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int out_r = blockIdx.x * (blockDim.x >> 5) + warp;
  if (out_r >= out_rows) return;
  const uint16_t* wrow = w_bf16 + static_cast<size_t>(out_r) * static_cast<size_t>(in_cols);
  for (int b = blockIdx.y; b < n_rows; b += gridDim.y) {
    const float* xrow = x + static_cast<size_t>(b) * static_cast<size_t>(in_cols);
    float acc = 0.0f;
    for (int k = lane; k < in_cols; k += 32) {
      acc = td_fadd(acc, td_fmul(td_bf16(wrow[k]), xrow[k]));
    }
    acc = warp_sum_f32(acc);
    if (lane == 0) y[static_cast<size_t>(b) * static_cast<size_t>(out_rows) + static_cast<size_t>(out_r)] = acc;
  }
}

// ---- 8-Bit Vocabulary Table Construction ----

__global__ void __launch_bounds__(256)
table_codes_kernel(const uint16_t* __restrict__ W, int8_t* __restrict__ codes,
                   float* __restrict__ row_scale, int V, int H, int wide) {
  const int lane = threadIdx.x & 31;
  const long long warps_per_block = blockDim.x >> 5;
  const long long stride = static_cast<long long>(gridDim.x) * warps_per_block;
  for (long long row = static_cast<long long>(blockIdx.x) * warps_per_block + (threadIdx.x >> 5); row < V;
       row += stride) {
    const size_t base = static_cast<size_t>(row) * static_cast<size_t>(H);
    float a = 0.0f;
    if (wide) {
      const uint4* src = reinterpret_cast<const uint4*>(W + base);
      const int n8 = H >> 3;
      for (int j = lane; j < n8; j += 32) {
        const uint4 u = src[j];
        a = fmaxf(a, fabsf(td_bf16_lo(u.x)));
        a = fmaxf(a, fabsf(td_bf16_hi(u.x)));
        a = fmaxf(a, fabsf(td_bf16_lo(u.y)));
        a = fmaxf(a, fabsf(td_bf16_hi(u.y)));
        a = fmaxf(a, fabsf(td_bf16_lo(u.z)));
        a = fmaxf(a, fabsf(td_bf16_hi(u.z)));
        a = fmaxf(a, fabsf(td_bf16_lo(u.w)));
        a = fmaxf(a, fabsf(td_bf16_hi(u.w)));
      }
    } else {
      for (int k = lane; k < H; k += 32) a = fmaxf(a, fabsf(td_bf16(W[base + static_cast<size_t>(k)])));
    }
    a = warp_max_exact(a);
    const float scale = quant_scale_of(a);
    const float rho = quant_inverse_of(a);
    if (wide) {
      const uint4* src = reinterpret_cast<const uint4*>(W + base);
      uint2* dst = reinterpret_cast<uint2*>(codes + base);
      const int n8 = H >> 3;
      for (int j = lane; j < n8; j += 32) {
        const uint4 u = src[j];
        uint2 o;
        o.x = pack_codes4(td_bf16_lo(u.x), td_bf16_hi(u.x), td_bf16_lo(u.y), td_bf16_hi(u.y), rho);
        o.y = pack_codes4(td_bf16_lo(u.z), td_bf16_hi(u.z), td_bf16_lo(u.w), td_bf16_hi(u.w), rho);
        dst[j] = o;
      }
    } else {
      for (int k = lane; k < H; k += 32) {
        codes[base + static_cast<size_t>(k)] = static_cast<int8_t>(code_of(td_bf16(W[base + static_cast<size_t>(k)]), rho));
      }
    }
    if (lane == 0) row_scale[row] = scale;
  }
}

// ---- First-Pass Depth Quantization & Vocabulary Sweep ----

__global__ void __launch_bounds__(256)
depth_quantize_kernel(const float* __restrict__ vecs, int8_t* __restrict__ qvecs,
                      float* __restrict__ qscales, int H) {
  __shared__ float s_part[33];
  const int row = blockIdx.x;
  const float* x = vecs + static_cast<size_t>(row) * static_cast<size_t>(H);
  float m = 0.0f;
  for (int i = threadIdx.x; i < H; i += blockDim.x) m = fmaxf(m, fabsf(x[i]));
  m = block_max_exact(m, s_part);
  const float inv = quant_inverse_of(m);
  int8_t* q = qvecs + static_cast<size_t>(row) * static_cast<size_t>(H);
  for (int i = threadIdx.x; i < H; i += blockDim.x) q[i] = static_cast<int8_t>(code_of(x[i], inv));
  if (threadIdx.x == 0) qscales[row] = quant_scale_of(m);
}

template <int kChunks>
__global__ void __launch_bounds__(256, 2)
vocab_sweep_kernel(const int8_t* __restrict__ codes, const float* __restrict__ row_scale,
                   const int8_t* __restrict__ qvecs, const float* __restrict__ qscales,
                   const uint8_t* __restrict__ suppress, float* __restrict__ out, int V, int H) {
  __shared__ uint4 s_q[kDepthRows * kMaxDotChunks];
  const int nch = (kChunks > 0) ? kChunks : (H >> 4);
  {
    const uint4* src = reinterpret_cast<const uint4*>(qvecs);
    for (int i = threadIdx.x; i < kDepthRows * nch; i += blockDim.x) s_q[i] = src[i];
  }
  float hscale[kDepthRows];
#pragma unroll
  for (int t = 0; t < kDepthRows; ++t) hscale[t] = qscales[t];
  __syncthreads();

  const int lane = threadIdx.x & 31, grp = lane >> 3, sub = lane & 7;
  const int warps_per_block = blockDim.x >> 5;
  const int nquads = (V + 3) >> 2;
  const float masked_value = yskn::prim::bits_to_f32(kMaskedBits);
  for (int quad = blockIdx.x * warps_per_block + (threadIdx.x >> 5); quad < nquads;
       quad += gridDim.x * warps_per_block) {
    const int v = quad * 4 + grp;
    const bool valid = v < V;
    const bool masked = valid && suppress != nullptr && suppress[v] != 0;
    int acc[kDepthRows];
#pragma unroll
    for (int t = 0; t < kDepthRows; ++t) acc[t] = 0;
    if (valid && !masked) {
      const uint4* row = reinterpret_cast<const uint4*>(codes + static_cast<size_t>(v) * static_cast<size_t>(H));
      if (kChunks > 0) {
#pragma unroll
        for (int k = 0; k < kChunks / 8; ++k) {
          const int c = sub + 8 * k;
          const uint4 r = __ldcs(row + c);
#pragma unroll
          for (int t = 0; t < kDepthRows; ++t) dot4_codes(r, s_q[t * nch + c], acc[t]);
        }
      } else {
        const int iters = (nch + 7) >> 3;
        for (int k = 0; k < iters; ++k) {
          const int c = sub + 8 * k;
          if (c < nch) {
            const uint4 r = __ldcs(row + c);
#pragma unroll
            for (int t = 0; t < kDepthRows; ++t) dot4_codes(r, s_q[t * nch + c], acc[t]);
          }
        }
      }
    }
#pragma unroll
    for (int t = 0; t < kDepthRows; ++t) {
      acc[t] += __shfl_xor_sync(kFullMask, acc[t], 4);
      acc[t] += __shfl_xor_sync(kFullMask, acc[t], 2);
      acc[t] += __shfl_xor_sync(kFullMask, acc[t], 1);
    }
    if (valid && sub < kDepthRows) {
      int sum = acc[0];
      float h = hscale[0];
#pragma unroll
      for (int t = 1; t < kDepthRows; ++t) {
        if (sub == t) {
          sum = acc[t];
          h = hscale[t];
        }
      }
      const float val = masked ? masked_value : td_fmul(td_fmul(td_i2f(sum), row_scale[v]), h);
      out[static_cast<size_t>(sub) * static_cast<size_t>(V) + static_cast<size_t>(v)] = val;
    }
  }
}

__global__ void __launch_bounds__(256)
vocab_sweep_plain_kernel(const int8_t* __restrict__ codes, const float* __restrict__ row_scale,
                         const int8_t* __restrict__ qvecs, const float* __restrict__ qscales,
                         const uint8_t* __restrict__ suppress, float* __restrict__ out, int V, int H) {
  const int lane = threadIdx.x & 31;
  const int warps_per_block = blockDim.x >> 5;
  for (int v = blockIdx.x * warps_per_block + (threadIdx.x >> 5); v < V; v += gridDim.x * warps_per_block) {
    const bool masked = suppress != nullptr && suppress[v] != 0;
    int acc[kDepthRows];
#pragma unroll
    for (int t = 0; t < kDepthRows; ++t) acc[t] = 0;
    if (!masked) {
      const int8_t* row = codes + static_cast<size_t>(v) * static_cast<size_t>(H);
      for (int i = lane; i < H; i += 32) {
        const int c = row[i];
#pragma unroll
        for (int t = 0; t < kDepthRows; ++t) acc[t] += c * static_cast<int>(qvecs[static_cast<size_t>(t) * H + i]);
      }
    }
#pragma unroll
    for (int t = 0; t < kDepthRows; ++t) acc[t] = warp_sum_int(acc[t]);
    if (lane < kDepthRows) {
      int sum = acc[0];
#pragma unroll
      for (int t = 1; t < kDepthRows; ++t) {
        if (lane == t) sum = acc[t];
      }
      const float val = masked ? yskn::prim::bits_to_f32(kMaskedBits)
                               : td_fmul(td_fmul(td_i2f(sum), row_scale[v]), qscales[lane]);
      out[static_cast<size_t>(lane) * static_cast<size_t>(V) + static_cast<size_t>(v)] = val;
    }
  }
}

// ---- Candidate Selection (Group Top-2 + 2048 Bitonic Sort) ----

__device__ __forceinline__ bool o1_before(float av, int ai, float bv, int bi) {
  if (ai < 0) return false;
  if (bi < 0) return true;
  return av > bv || (av == bv && ai < bi);
}

__global__ void __launch_bounds__(256)
group_survivors_kernel(const float* __restrict__ scores, int V,
                       int32_t* __restrict__ surv_ids, float* __restrict__ surv_vals) {
  const int depth = blockIdx.y;
  const int group = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (group >= kGroupCount) return;
  const int lane = threadIdx.x & 31;
  const float* row = scores + static_cast<size_t>(depth) * static_cast<size_t>(V);
  const float floor_value = yskn::prim::bits_to_f32(kFloorBits);
  float v1 = floor_value, v2 = floor_value;
  int i1 = -1, i2 = -1;
  constexpr int kBatch = 8;
  for (long long base = static_cast<long long>(group) * 32 + lane; base < V; base += kBatch * 32768LL) {
    float vals[kBatch];
#pragma unroll
    for (int a = 0; a < kBatch; ++a) {
      const long long idx = base + a * 32768LL;
      vals[a] = (idx < V) ? row[idx] : floor_value;
    }
#pragma unroll
    for (int a = 0; a < kBatch; ++a) {
      const float s = vals[a];
      if (s > floor_value) {
        const int ii = static_cast<int>(base + a * 32768LL);
        if (o1_before(s, ii, v1, i1)) {
          v2 = v1; i2 = i1; v1 = s; i1 = ii;
        } else if (o1_before(s, ii, v2, i2)) {
          v2 = s; i2 = ii;
        }
      }
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float w1 = __shfl_xor_sync(kFullMask, v1, off);
    const int j1 = __shfl_xor_sync(kFullMask, i1, off);
    const float w2 = __shfl_xor_sync(kFullMask, v2, off);
    const int j2 = __shfl_xor_sync(kFullMask, i2, off);
    if (o1_before(w1, j1, v1, i1)) {
      if (o1_before(w2, j2, v1, i1)) { v2 = w2; i2 = j2; }
      else { v2 = v1; i2 = i1; }
      v1 = w1; i1 = j1;
    } else if (o1_before(w1, j1, v2, i2)) {
      v2 = w1; i2 = j1;
    }
  }
  if (lane == 0) {
    const size_t o = static_cast<size_t>(depth) * kSurvivorCount + static_cast<size_t>(group) * 2;
    surv_ids[o] = (i1 >= 0) ? i1 : 0;
    surv_vals[o] = (i1 >= 0) ? v1 : floor_value;
    surv_ids[o + 1] = (i2 >= 0) ? i2 : 0;
    surv_vals[o + 1] = (i2 >= 0) ? v2 : floor_value;
  }
}

__device__ __forceinline__ uint32_t o2_key(float v) {
  const uint32_t b = yskn::prim::f32_to_bits(v);
  return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}
__device__ __forceinline__ float value_of_o2_key(uint32_t k) {
  return yskn::prim::bits_to_f32((k & 0x80000000u) ? (k & 0x7FFFFFFFu) : ~k);
}
__device__ __forceinline__ unsigned long long shfl_xor_u64(unsigned long long v, int lanemask) {
  const unsigned lo = __shfl_xor_sync(kFullMask, static_cast<unsigned>(v), lanemask);
  const unsigned hi = __shfl_xor_sync(kFullMask, static_cast<unsigned>(v >> 32), lanemask);
  return (static_cast<unsigned long long>(hi) << 32) | lo;
}
__device__ __forceinline__ unsigned long long bitonic_keep(unsigned long long mine, unsigned long long other,
                                                           unsigned e, unsigned j, unsigned k) {
  const bool lower = (e & j) == 0;
  const bool descending = (e & k) == 0;
  const unsigned long long big = (mine > other) ? mine : other;
  const unsigned long long small = (mine > other) ? other : mine;
  return (lower == descending) ? big : small;
}

__global__ void __launch_bounds__(1024)
survivor_pick_kernel(const int32_t* __restrict__ surv_ids, const float* __restrict__ surv_vals,
                     int n_pick, int32_t* __restrict__ pick_ids, float* __restrict__ pick_vals) {
  __shared__ unsigned long long s_key[kSurvivorCount];
  const int depth = blockIdx.x;
  const unsigned tid = threadIdx.x;
  const unsigned e0 = 2 * tid, e1 = 2 * tid + 1;
  const size_t o0 = static_cast<size_t>(depth) * kSurvivorCount + e0;
  unsigned long long a = (static_cast<unsigned long long>(o2_key(surv_vals[o0])) << 32) |
                         (~static_cast<uint32_t>(surv_ids[o0]));
  unsigned long long b = (static_cast<unsigned long long>(o2_key(surv_vals[o0 + 1])) << 32) |
                         (~static_cast<uint32_t>(surv_ids[o0 + 1]));
  for (unsigned k = 2; k <= static_cast<unsigned>(kSurvivorCount); k <<= 1) {
    for (unsigned j = k >> 1; j > 0; j >>= 1) {
      if (j >= 64) {
        s_key[e0] = a; s_key[e1] = b;
        __syncthreads();
        const unsigned long long pa = s_key[e0 ^ j], pb = s_key[e1 ^ j];
        __syncthreads();
        a = bitonic_keep(a, pa, e0, j, k);
        b = bitonic_keep(b, pb, e1, j, k);
      } else if (j >= 2) {
        const unsigned long long pa = shfl_xor_u64(a, static_cast<int>(j >> 1));
        const unsigned long long pb = shfl_xor_u64(b, static_cast<int>(j >> 1));
        a = bitonic_keep(a, pa, e0, j, k);
        b = bitonic_keep(b, pb, e1, j, k);
      } else {
        const unsigned long long na = bitonic_keep(a, b, e0, 1u, k);
        const unsigned long long nb = bitonic_keep(b, a, e1, 1u, k);
        a = na; b = nb;
      }
    }
  }
  s_key[e0] = a; s_key[e1] = b;
  __syncthreads();
  for (int e = static_cast<int>(tid); e < n_pick; e += static_cast<int>(blockDim.x)) {
    const unsigned long long key = s_key[e];
    const size_t o = static_cast<size_t>(depth) * static_cast<size_t>(n_pick) + static_cast<size_t>(e);
    pick_ids[o] = static_cast<int32_t>(~static_cast<uint32_t>(key & 0xFFFFFFFFull));
    if (pick_vals != nullptr) pick_vals[o] = value_of_o2_key(static_cast<uint32_t>(key >> 32));
  }
}

// ---- Search Reset, Recurrent Cell, Rescore & Beam Expansion ----

__global__ void __launch_bounds__(256)
search_reset_kernel(const int32_t* __restrict__ root, float* __restrict__ hyp_state,
                    int32_t* __restrict__ hyp_tok, float* __restrict__ hyp_logp,
                    int32_t* __restrict__ hyp_slot, int32_t* __restrict__ node_tok,
                    int8_t* __restrict__ node_parent, uint8_t* __restrict__ node_depth,
                    float* __restrict__ node_logp, int32_t* __restrict__ node_count) {
  const int tid = threadIdx.x;
  const int32_t r = root[0];
  for (int i = tid; i < 4 * kStateWidth; i += blockDim.x) hyp_state[i] = 0.0f;
  if (tid < 4) {
    hyp_tok[tid] = r;
    hyp_logp[tid] = (tid == 0) ? 0.0f : yskn::prim::bits_to_f32(kMaskedBits);
    hyp_slot[tid] = 0;
  }
  if (tid == 0) {
    node_tok[0] = r;
    node_parent[0] = -1;
    node_depth[0] = 0;
    node_logp[0] = 0.0f;
    node_count[0] = 1;
  }
}

__global__ void __launch_bounds__(256)
cell_input_kernel(const int32_t* __restrict__ hyp_tok, const float* __restrict__ hyp_state,
                  const float* __restrict__ depth_vec, const float* __restrict__ ctx_feat,
                  const uint16_t* __restrict__ tok_table, float* __restrict__ cell_in, int R, int H) {
  const int b = blockIdx.y;
  const int width = 2 * R + 2 * H;
  const size_t tok = static_cast<size_t>(hyp_tok[b]);
  float* dst = cell_in + static_cast<size_t>(b) * static_cast<size_t>(width);
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < width; i += gridDim.x * blockDim.x) {
    float v;
    if (i < R) v = hyp_state[static_cast<size_t>(b) * static_cast<size_t>(R) + static_cast<size_t>(i)];
    else if (i < 2 * R) v = td_bf16(tok_table[tok * static_cast<size_t>(R) + static_cast<size_t>(i - R)]);
    else if (i < 2 * R + H) v = depth_vec[i - 2 * R];
    else v = ctx_feat[i - 2 * R - H];
    dst[i] = v;
  }
}

__global__ void __launch_bounds__(256)
cell_update_kernel(const float* __restrict__ cell_proj, const uint16_t* __restrict__ proj_bias,
                   const float* __restrict__ hyp_state, float* __restrict__ upd_state,
                   float* __restrict__ readout, int n_rows, int R) {
  const int total = n_rows * R;
  for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += gridDim.x * blockDim.x) {
    const int b = idx / R, j = idx - b * R;
    const float* p = cell_proj + static_cast<size_t>(b) * 3 * static_cast<size_t>(R);
    const float p0 = td_fadd(p[j], td_bf16(proj_bias[j]));
    const float p1 = td_fadd(p[R + j], td_bf16(proj_bias[R + j]));
    const float p2 = td_fadd(p[2 * R + j], td_bf16(proj_bias[2 * R + j]));
    const float gate = td_fdiv(1.0f, td_fadd(1.0f, expf(-p0)));
    const float proposal = tanhf(p1);
    const float out = tanhf(p2);
    const float s = hyp_state[idx];
    upd_state[idx] = td_fadd(td_fmul(gate, s), td_fmul(td_fsub(1.0f, gate), proposal));
    readout[idx] = out;
  }
}

__global__ void __launch_bounds__(256)
score_vector_kernel(float* __restrict__ score_vec, const float* __restrict__ out_bias,
                    const float* __restrict__ depth_vec, int n_rows, int H) {
  const int total = n_rows * H;
  for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += gridDim.x * blockDim.x) {
    const int i = idx % H;
    score_vec[idx] = td_fadd(score_vec[idx], td_fadd(out_bias[i], depth_vec[i]));
  }
}

constexpr int kRescoreGroups = kRescoreHidden / 4;
constexpr int kRescoreGroupsPerThread = kMaxRescoreRows * kRescoreGroups / 256;

__global__ void __launch_bounds__(256)
candidate_rescore_kernel(const int8_t* __restrict__ codes, const float* __restrict__ row_scale,
                         const float* __restrict__ score_vec, const int32_t* __restrict__ pick_ids,
                         const uint8_t* __restrict__ suppress, int n_pick, int n_rows, float softcap,
                         float* __restrict__ hyp_scores, int wide) {
  __shared__ uint4 s_q[kMaxRescoreRows * kRescoreChunks];
  __shared__ float s_part[kMaxRescoreRows][8];
  __shared__ float s_scale[kMaxRescoreRows];
  __shared__ float s_inv[kMaxRescoreRows];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int grp = lane >> 3, sub = lane & 7;

  const int k = (blockIdx.x * 8 + warp) * 4 + grp;
  const bool valid = k < n_pick;
  const int v = valid ? pick_ids[k] : 0;
  const bool masked = valid && suppress != nullptr && suppress[v] != 0;
  const bool live = valid && !masked;
  const float srow = live ? row_scale[v] : 0.0f;
  uint4 r[kRescoreChunks / 8];
#pragma unroll
  for (int j = 0; j < kRescoreChunks / 8; ++j) r[j] = make_uint4(0u, 0u, 0u, 0u);
  if (live && wide) {
    const uint4* row4 = reinterpret_cast<const uint4*>(codes + static_cast<size_t>(v) * kRescoreHidden);
#pragma unroll
    for (int j = 0; j < kRescoreChunks / 8; ++j) r[j] = __ldg(row4 + sub + 8 * j);
  }

  float4 x[kRescoreGroupsPerThread];
  float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
#pragma unroll
  for (int j = 0; j < kRescoreGroupsPerThread; ++j) {
    const int f = tid + 256 * j;
    const int b = f / kRescoreGroups;
    float4 g = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (b < n_rows) {
      if (wide) g = reinterpret_cast<const float4*>(score_vec)[f];
      else {
        const float* q = score_vec + 4 * static_cast<size_t>(f);
        g = make_float4(q[0], q[1], q[2], q[3]);
      }
    }
    x[j] = g;
    const float mm = fmaxf(fmaxf(fabsf(g.x), fabsf(g.y)), fmaxf(fabsf(g.z), fabsf(g.w)));
    if (b == 0) m0 = fmaxf(m0, mm);
    else if (b == 1) m1 = fmaxf(m1, mm);
    else if (b == 2) m2 = fmaxf(m2, mm);
    else m3 = fmaxf(m3, mm);
  }
  m0 = warp_max_exact(m0); m1 = warp_max_exact(m1); m2 = warp_max_exact(m2); m3 = warp_max_exact(m3);
  if (lane == 0) {
    s_part[0][warp] = m0; s_part[1][warp] = m1; s_part[2][warp] = m2; s_part[3][warp] = m3;
  }
  __syncthreads();
  if (tid < kMaxRescoreRows) {
    float w = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) w = fmaxf(w, s_part[tid][i]);
    s_scale[tid] = quant_scale_of(w);
    s_inv[tid] = quant_inverse_of(w);
  }
  __syncthreads();
  uint32_t* s_words = reinterpret_cast<uint32_t*>(s_q);
#pragma unroll
  for (int j = 0; j < kRescoreGroupsPerThread; ++j) {
    const int f = tid + 256 * j;
    const int b = f / kRescoreGroups;
    s_words[f] = (b < n_rows) ? pack_codes4(x[j].x, x[j].y, x[j].z, x[j].w, s_inv[b]) : 0u;
  }
  __syncthreads();

  int acc[kMaxRescoreRows];
#pragma unroll
  for (int b = 0; b < kMaxRescoreRows; ++b) acc[b] = 0;
  if (live) {
    if (wide) {
#pragma unroll
      for (int j = 0; j < kRescoreChunks / 8; ++j) {
        const int c = sub + 8 * j;
#pragma unroll
        for (int b = 0; b < kMaxRescoreRows; ++b) dot4_codes(r[j], s_q[b * kRescoreChunks + c], acc[b]);
      }
    } else {
      const int8_t* row = codes + static_cast<size_t>(v) * kRescoreHidden;
      const int8_t* qb = reinterpret_cast<const int8_t*>(s_q);
      for (int i = sub; i < kRescoreHidden; i += 8) {
        const int c = row[i];
#pragma unroll
        for (int b = 0; b < kMaxRescoreRows; ++b) acc[b] += c * static_cast<int>(qb[b * kRescoreHidden + i]);
      }
    }
  }
#pragma unroll
  for (int b = 0; b < kMaxRescoreRows; ++b) {
    acc[b] += __shfl_xor_sync(kFullMask, acc[b], 4);
    acc[b] += __shfl_xor_sync(kFullMask, acc[b], 2);
    acc[b] += __shfl_xor_sync(kFullMask, acc[b], 1);
  }
  if (valid && sub < n_rows) {
    int sum = acc[0];
#pragma unroll
    for (int b = 1; b < kMaxRescoreRows; ++b) {
      if (sub == b) sum = acc[b];
    }
    float score;
    if (masked) {
      score = yskn::prim::bits_to_f32(kMaskedBits);
    } else {
      const float raw = td_fmul(td_fmul(td_i2f(sum), srow), s_scale[sub]);
      if (softcap > 0.0f) {
        const float rc = td_fdiv(1.0f, softcap);
        score = td_fmul(softcap, tanhf(td_fmul(raw, rc)));
      } else {
        score = raw;
      }
    }
    hyp_scores[static_cast<size_t>(sub) * static_cast<size_t>(n_pick) + static_cast<size_t>(k)] = score;
  }
}

__device__ __forceinline__ bool o3_before(float as, int at, bool aok, float bs, int bt, bool bok) {
  if (!aok) return false;
  if (!bok) return true;
  return as > bs || (as == bs && at < bt);
}

__device__ __forceinline__ bool o4_before(float alp, int anum, float blp, int bnum) {
  const bool an = alp != alp, bn = blp != blp;
  if (an != bn) return bn;
  if (an) return anum < bnum;
  if (alp > blp) return true;
  if (alp < blp) return false;
  return anum < bnum;
}

struct BestFour {
  float s[kContinuations];
  int t[kContinuations];
  bool ok[kContinuations];
};

__device__ __forceinline__ void best4_insert(BestFour& l, float s, int t) {
  bool before[kContinuations];
#pragma unroll
  for (int p = 0; p < kContinuations; ++p) before[p] = o3_before(s, t, true, l.s[p], l.t[p], l.ok[p]);
#pragma unroll
  for (int q = kContinuations - 1; q >= 0; --q) {
    if (before[q]) {
      if (q > 0 && before[q - 1]) {
        l.s[q] = l.s[q - 1]; l.t[q] = l.t[q - 1]; l.ok[q] = l.ok[q - 1];
      } else {
        l.s[q] = s; l.t[q] = t; l.ok[q] = true;
      }
    }
  }
}

__global__ void __launch_bounds__(256)
beam_expand_kernel(const float* __restrict__ hyp_scores, const int32_t* __restrict__ pick_ids,
                   const float* __restrict__ upd_state, int n_pick, int n_rows, int n_hyp, int depth,
                   float* __restrict__ hyp_state, int32_t* __restrict__ hyp_tok, float* __restrict__ hyp_logp,
                   int32_t* __restrict__ hyp_slot, int32_t* __restrict__ node_tok,
                   int8_t* __restrict__ node_parent, uint8_t* __restrict__ node_depth,
                   float* __restrict__ node_logp, int32_t* __restrict__ node_count) {
  __shared__ int s_ctok[kMaxExpandRows * kContinuations];
  __shared__ float s_clp[kMaxExpandRows * kContinuations];
  __shared__ int s_cnode[kMaxExpandRows * kContinuations];
  __shared__ int s_cbeam[kMaxExpandRows * kContinuations];
  __shared__ int s_order[kMaxExpandRows * kContinuations];
  __shared__ int s_n0;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  if (tid == 0) s_n0 = node_count[0];

  if (warp < n_rows) {
    const int b = warp;
    const float lambda = hyp_logp[b];
    const int nu = hyp_slot[b];
    const float* row = hyp_scores + static_cast<size_t>(b) * static_cast<size_t>(n_pick);
    const float floor_value = yskn::prim::bits_to_f32(kFloorBits);
    float mu = floor_value;
    for (int k = lane; k < n_pick; k += 32) mu = fmaxf(mu, row[k]);
    mu = warp_max_exact(mu);
    float zeta = 0.0f;
    for (int k = lane; k < n_pick; k += 32) zeta = td_fadd(zeta, __expf(td_fsub(row[k], mu)));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) zeta = td_fadd(zeta, __shfl_xor_sync(kFullMask, zeta, off));
    const float norm = td_fadd(mu, logf(fmaxf(zeta, yskn::prim::bits_to_f32(kTinyBits))));
    BestFour best;
#pragma unroll
    for (int p = 0; p < kContinuations; ++p) { best.s[p] = floor_value; best.t[p] = 0; best.ok[p] = false; }
    for (int k = lane; k < n_pick; k += 32) {
      const float s = row[k];
      if (s == s && s >= floor_value) best4_insert(best, s, pick_ids[k]);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      BestFour other;
#pragma unroll
      for (int p = 0; p < kContinuations; ++p) {
        other.s[p] = __shfl_xor_sync(kFullMask, best.s[p], off);
        other.t[p] = __shfl_xor_sync(kFullMask, best.t[p], off);
        other.ok[p] = __shfl_xor_sync(kFullMask, best.ok[p] ? 1 : 0, off) != 0;
      }
      BestFour merged;
      int ia = 0, ib = 0;
#pragma unroll
      for (int p = 0; p < kContinuations; ++p) {
        float as = floor_value, bs = floor_value;
        int at = 0, bt = 0;
        bool aok = false, bok = false;
#pragma unroll
        for (int q = 0; q < kContinuations; ++q) {
          if (q == ia) { as = best.s[q]; at = best.t[q]; aok = best.ok[q]; }
          if (q == ib) { bs = other.s[q]; bt = other.t[q]; bok = other.ok[q]; }
        }
        if (o3_before(bs, bt, bok, as, at, aok)) {
          merged.s[p] = bs; merged.t[p] = bt; merged.ok[p] = bok; ++ib;
        } else {
          merged.s[p] = as; merged.t[p] = at; merged.ok[p] = aok; ++ia;
        }
      }
      best = merged;
    }
    if (lane < kContinuations) {
      float s = best.s[0]; int t = best.t[0]; bool ok = best.ok[0];
#pragma unroll
      for (int p = 1; p < kContinuations; ++p) {
        if (lane == p) { s = best.s[p]; t = best.t[p]; ok = best.ok[p]; }
      }
      float lp;
      if (ok) {
        float inc = td_fsub(s, norm);
        if (!(inc <= 0.0f)) inc = 0.0f;
        lp = td_fadd(lambda, inc);
      } else {
        t = 0;
        lp = yskn::prim::bits_to_f32(kMaskedBits);
      }
      const int c = b * kContinuations + lane;
      s_ctok[c] = t; s_clp[c] = lp; s_cnode[c] = nu; s_cbeam[c] = b;
    }
  }
  __syncthreads();

  const int nc = n_rows * kContinuations;
  if (warp == 0 && lane < nc) {
    const float my = s_clp[lane];
    int rank = 0;
    for (int o = 0; o < nc; ++o) {
      if (o != lane && o4_before(s_clp[o], o, my, lane)) ++rank;
    }
    s_order[rank] = lane;
  }
  __syncthreads();

  const int n0 = s_n0;
  const int per_depth = (depth == 1) ? 4 : 8;
  int n = nc < per_depth ? nc : per_depth;
  if (n > kNodeCapacity - n0) n = kNodeCapacity - n0;
  if (n < 0 || n0 < 0) n = 0;
  if (tid < n) {
    const int c = s_order[tid];
    node_tok[n0 + tid] = s_ctok[c];
    node_parent[n0 + tid] = static_cast<int8_t>(s_cnode[c]);
    node_depth[n0 + tid] = static_cast<uint8_t>(depth);
    node_logp[n0 + tid] = s_clp[c];
  }
  if (tid == 0) node_count[0] = n0 + n;
  const int live = (n_hyp < n) ? n_hyp : n;
  if (tid < n_hyp) {
    if (tid < live) {
      const int c = s_order[tid];
      hyp_tok[tid] = s_ctok[c]; hyp_logp[tid] = s_clp[c]; hyp_slot[tid] = n0 + tid;
    } else {
      const int c = s_order[0];
      hyp_tok[tid] = s_ctok[c]; hyp_logp[tid] = yskn::prim::bits_to_f32(kMaskedBits); hyp_slot[tid] = n0;
    }
  }
  for (int i = tid; i < n_hyp * kStateWidth; i += blockDim.x) {
    const int j = i / kStateWidth, col = i - j * kStateWidth;
    const int c = (j < live) ? s_order[j] : s_order[0];
    hyp_state[i] = upd_state[static_cast<size_t>(s_cbeam[c]) * kStateWidth + static_cast<size_t>(col)];
  }
}

// ---- TreeCommit: Visit Conv History Ring Commit + 4-Tap Compaction ----

__global__ void __launch_bounds__(kHistThreads)
commit_sconv_ring_kernel(float* const* __restrict__ khists, float* const* __restrict__ vhists,
                         float* const* __restrict__ ahists, float* const* __restrict__ mhists,
                         const int* __restrict__ kv_widths, int visit_count, int hr, int hidden,
                         int start_pos, const uint32_t* __restrict__ stage, int rows_per_visit,
                         int kv_stride, const int32_t* __restrict__ path, int n) {
  const long long rec = static_cast<long long>(2 * kv_stride + 2 * hidden);
  const long long ch_step = static_cast<long long>(gridDim.x) * blockDim.x;
  const int k0 = n > hr ? (n - hr) : 0;
  for (int v = static_cast<int>(blockIdx.y); v < visit_count; v += static_cast<int>(gridDim.y)) {
    const int kvw = kv_widths ? kv_widths[v] : kv_stride;
    const uint32_t* v_stage = stage + static_cast<size_t>(v) * static_cast<size_t>(rows_per_visit) * static_cast<size_t>(rec);
    uint32_t* kh = reinterpret_cast<uint32_t*>(khists[v]);
    uint32_t* vh = reinterpret_cast<uint32_t*>(vhists[v]);
    uint32_t* ah = reinterpret_cast<uint32_t*>(ahists[v]);
    uint32_t* mh = reinterpret_cast<uint32_t*>(mhists[v]);
    for (long long ch = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; ch < rec; ch += ch_step) {
      for (int k = k0; k < n; ++k) {
        const int u = __ldg(path + k);
        if (u < 0 || u >= rows_per_visit) continue;
        const int slot = (((start_pos + k) % hr) + hr) % hr;
        const uint32_t val = v_stage[static_cast<size_t>(u) * static_cast<size_t>(rec) + static_cast<size_t>(ch)];
        if (ch < kv_stride) {
          if (ch < kvw && kh) kh[static_cast<size_t>(slot) * static_cast<size_t>(kvw) + static_cast<size_t>(ch)] = val;
        } else if (ch < 2 * kv_stride) {
          const long long c = ch - kv_stride;
          if (c < kvw && vh) vh[static_cast<size_t>(slot) * static_cast<size_t>(kvw) + static_cast<size_t>(c)] = val;
        } else if (ch < 2 * kv_stride + hidden) {
          const long long c = ch - 2 * kv_stride;
          if (ah) ah[static_cast<size_t>(slot) * static_cast<size_t>(hidden) + static_cast<size_t>(c)] = val;
        } else {
          const long long c = ch - 2 * kv_stride - hidden;
          if (mh) mh[static_cast<size_t>(slot) * static_cast<size_t>(hidden) + static_cast<size_t>(c)] = val;
        }
      }
    }
  }
}

struct TapBuffers {
  void* buf[kTapBuffers];
};

template <typename W>
__global__ void __launch_bounds__(kTapThreads)
compact_tap_rows(TapBuffers taps, const int32_t* __restrict__ path, int n, long long cols) {
  int src[kMaxTree];
  bool moves = false;
#pragma unroll
  for (int k = 0; k < kMaxTree; ++k) {
    src[k] = (k < n) ? __ldg(path + k) : k;
    if (src[k] < 0 || src[k] >= kMaxTree) src[k] = k;
    moves = moves || (src[k] != k);
  }
  if (!moves) return;
  W* buf = static_cast<W*>(taps.buf[blockIdx.y]);
  if (!buf) return;
  const long long step = static_cast<long long>(gridDim.x) * blockDim.x;
  for (long long c = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; c < cols; c += step) {
    W val[kMaxTree];
#pragma unroll
    for (int k = 0; k < kMaxTree; ++k) {
      if (src[k] != k) val[k] = buf[static_cast<long long>(src[k]) * cols + c];
    }
#pragma unroll
    for (int k = 0; k < kMaxTree; ++k) {
      if (src[k] != k) buf[static_cast<long long>(k) * cols + c] = val[k];
    }
  }
}

}  // namespace

void launch_tree_build_vocab_table(const uint16_t* w_bf16, int8_t* codes, float* row_scale,
                                   int V, int H, void* stream) {
  if (V <= 0 || H <= 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  const int wide = ((H % 8) == 0 && is_aligned(w_bf16, 16) && is_aligned(codes, 8)) ? 1 : 0;
  long long blocks = (static_cast<long long>(V) + 7) / 8;
  if (blocks > 65535) blocks = 65535;
  table_codes_kernel<<<static_cast<unsigned>(blocks), 256, 0, s>>>(w_bf16, codes, row_scale, V, H, wide);
}

void launch_tree_draft_vocab_scores(const int8_t* codes, const float* row_scale,
                                    const float* depth_vecs, int8_t* quant_vecs,
                                    float* quant_scales, const uint8_t* suppress,
                                    float* vocab_scores, int V, int H, void* stream) {
  if (V <= 0 || H <= 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  depth_quantize_kernel<<<kDepthRows, 256, 0, s>>>(depth_vecs, quant_vecs, quant_scales, H);
  const bool fast = (H % 16) == 0 && (H / 16) <= kMaxDotChunks && is_aligned(codes, 16) && is_aligned(quant_vecs, 16);
  if (fast) {
    const int nquads = (V + 3) / 4;
    const int needed = (nquads + 7) / 8;
    int blocks = multiprocessor_count() * 2;
    if (blocks > needed) blocks = needed;
    if (blocks < 1) blocks = 1;
    if (H == kRescoreHidden) {
      vocab_sweep_kernel<kRescoreChunks><<<blocks, 256, 0, s>>>(codes, row_scale, quant_vecs, quant_scales,
                                                                suppress, vocab_scores, V, H);
    } else {
      vocab_sweep_kernel<0><<<blocks, 256, 0, s>>>(codes, row_scale, quant_vecs, quant_scales,
                                                   suppress, vocab_scores, V, H);
    }
  } else {
    long long blocks = (static_cast<long long>(V) + 7) / 8;
    if (blocks > 65535) blocks = 65535;
    vocab_sweep_plain_kernel<<<static_cast<unsigned>(blocks), 256, 0, s>>>(codes, row_scale, quant_vecs, quant_scales,
                                                                           suppress, vocab_scores, V, H);
  }
}

void launch_tree_draft_candidates(const float* vocab_scores, int V, int n_pick,
                                  int32_t* surv_ids, float* surv_vals,
                                  int32_t* pick_ids, float* pick_vals, void* stream) {
  if (V <= 0 || n_pick < 1 || n_pick > kSurvivorCount) return;
  auto s = static_cast<cudaStream_t>(stream);
  group_survivors_kernel<<<dim3(kGroupCount / 8, kDepthRows), 256, 0, s>>>(vocab_scores, V, surv_ids, surv_vals);
  survivor_pick_kernel<<<kDepthRows, 1024, 0, s>>>(surv_ids, surv_vals, n_pick, pick_ids, pick_vals);
}

void launch_tree_draft_reset(const int32_t* d_root_tok, float* hyp_state, int32_t* hyp_tok,
                             float* hyp_logp, int32_t* hyp_slot, int32_t* node_tok,
                             int8_t* node_parent, uint8_t* node_depth, float* node_logp,
                             int32_t* node_count, void* stream) {
  auto s = static_cast<cudaStream_t>(stream);
  search_reset_kernel<<<1, 256, 0, s>>>(d_root_tok, hyp_state, hyp_tok, hyp_logp, hyp_slot,
                                        node_tok, node_parent, node_depth, node_logp, node_count);
}

void launch_tree_draft_cell_input(const int32_t* hyp_tok, const float* hyp_state,
                                  const float* depth_vec, const float* ctx_feat,
                                  const uint16_t* tok_table_bf16, float* cell_in,
                                  int n_rows, int R, int H, void* stream) {
  if (n_rows <= 0 || R < 0 || H < 0 || (R == 0 && H == 0)) return;
  auto s = static_cast<cudaStream_t>(stream);
  const int width = 2 * R + 2 * H;
  int bx = (width + 255) / 256;
  if (bx > 64) bx = 64;
  cell_input_kernel<<<dim3(bx, n_rows), 256, 0, s>>>(hyp_tok, hyp_state, depth_vec, ctx_feat,
                                                     tok_table_bf16, cell_in, R, H);
}

void launch_tree_linear_bf16(const float* x, const uint16_t* w_bf16, float* y,
                             int n_rows, int out_rows, int in_cols, void* stream) {
  if (n_rows <= 0 || out_rows <= 0 || in_cols <= 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  const unsigned int bx = static_cast<unsigned int>((out_rows + 7) / 8);
  const unsigned int by = static_cast<unsigned int>(n_rows < kMaxBlocksY ? n_rows : kMaxBlocksY);
  tree_linear_bf16_kernel<<<dim3(bx, by), 256, 0, s>>>(x, w_bf16, y, n_rows, out_rows, in_cols);
}

void launch_tree_draft_cell_update(const float* cell_proj, const uint16_t* proj_bias_bf16,
                                   const float* hyp_state, float* upd_state, float* readout,
                                   int n_rows, int R, void* stream) {
  if (n_rows <= 0 || R <= 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  const int blocks = (n_rows * R + 255) / 256;
  cell_update_kernel<<<blocks, 256, 0, s>>>(cell_proj, proj_bias_bf16, hyp_state, upd_state, readout, n_rows, R);
}

void launch_tree_draft_score_vectors(float* score_vec, const float* out_bias,
                                     const float* depth_vec, int n_rows, int H, void* stream) {
  if (n_rows <= 0 || H <= 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  const int blocks = (n_rows * H + 255) / 256;
  score_vector_kernel<<<blocks, 256, 0, s>>>(score_vec, out_bias, depth_vec, n_rows, H);
}

void launch_tree_draft_rescore(const int8_t* codes, const float* row_scale,
                               const float* score_vec, const int32_t* pick_ids,
                               const uint8_t* suppress, int n_pick, int n_rows,
                               float softcap, float* hyp_scores, void* stream) {
  if (n_pick <= 0 || n_rows <= 0 || n_rows > kMaxRescoreRows) return;
  auto s = static_cast<cudaStream_t>(stream);
  const int wide = (is_aligned(codes, 16) && is_aligned(score_vec, 16)) ? 1 : 0;
  const int blocks = (n_pick + 31) / 32;
  candidate_rescore_kernel<<<blocks, 256, 0, s>>>(codes, row_scale, score_vec, pick_ids, suppress,
                                                  n_pick, n_rows, softcap, hyp_scores, wide);
}

void launch_tree_draft_expand(const float* hyp_scores, const int32_t* pick_ids,
                              const float* upd_state, int n_pick, int n_rows, int n_hyp,
                              int depth, float* hyp_state, int32_t* hyp_tok, float* hyp_logp,
                              int32_t* hyp_slot, int32_t* node_tok, int8_t* node_parent,
                              uint8_t* node_depth, float* node_logp, int32_t* node_count,
                              void* stream) {
  if (n_rows < 1 || n_rows > kMaxExpandRows || n_hyp < 1 || n_pick < 0) return;
  auto s = static_cast<cudaStream_t>(stream);
  beam_expand_kernel<<<1, 256, 0, s>>>(hyp_scores, pick_ids, upd_state, n_pick, n_rows, n_hyp, depth,
                                       hyp_state, hyp_tok, hyp_logp, hyp_slot, node_tok, node_parent,
                                       node_depth, node_logp, node_count);
}

void launch_tree_commit_sconv_ring(float* const* d_khists, float* const* d_vhists,
                                   float* const* d_ahists, float* const* d_mhists,
                                   const int* d_kv_widths, int visit_count, int hr, int hidden,
                                   int start_pos, const float* d_stage_sconv, int rows_per_visit,
                                   int kv_stride, const int32_t* d_path, int n, void* stream) {
  if (n <= 0 || visit_count <= 0 || hr <= 0 || rows_per_visit <= 0 || !d_stage_sconv || !d_path) return;
  auto s = static_cast<cudaStream_t>(stream);
  const long long rec = static_cast<long long>(2 * kv_stride + 2 * hidden);
  const dim3 grid(blocks_for(rec, kHistThreads),
                  static_cast<unsigned int>(visit_count < kMaxBlocksY ? visit_count : kMaxBlocksY));
  commit_sconv_ring_kernel<<<grid, kHistThreads, 0, s>>>(
      d_khists, d_vhists, d_ahists, d_mhists, d_kv_widths, visit_count, hr, hidden, start_pos,
      reinterpret_cast<const uint32_t*>(d_stage_sconv), rows_per_visit, kv_stride, d_path, n);
}

void launch_tree_compact_taps(float* tap0, float* tap1, float* tap2, float* tap3,
                              const int32_t* d_path, int n, int hidden, void* stream) {
  if (n <= 0 || hidden <= 0 || !d_path) return;
  auto s = static_cast<cudaStream_t>(stream);
  TapBuffers taps{{tap0, tap1, tap2, tap3}};
  const bool wide = (hidden % 4 == 0) &&
                    (!tap0 || is_aligned(tap0, 16)) && (!tap1 || is_aligned(tap1, 16)) &&
                    (!tap2 || is_aligned(tap2, 16)) && (!tap3 || is_aligned(tap3, 16));
  if (wide) {
    const dim3 grid(blocks_for(hidden / 4, kTapThreads), kTapBuffers);
    compact_tap_rows<uint4><<<grid, kTapThreads, 0, s>>>(taps, d_path, n, hidden / 4);
  } else {
    const dim3 grid(blocks_for(hidden, kTapThreads), kTapBuffers);
    compact_tap_rows<uint32_t><<<grid, kTapThreads, 0, s>>>(taps, d_path, n, hidden);
  }
}

}  // namespace inkling2::tree
