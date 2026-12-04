// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
//
// 2-GPU Tensor Parallelism (TP=2) AllReduce & Sharded-Head Merge Kernels.
// 100% Volta (sm_70) compatible (zero sm_75+/sm_80+ instructions).

#include "q35_tp.hpp"
#include "pdl.cuh"
#include "a8_prologue.cuh"
#include "smp_hash.cuh"
#include <cfloat>
#include <cmath>

namespace yskn {
namespace {

__device__ __forceinline__ bool tp_better(float a, int ia, float b, int ib) {
  return a > b || (a == b && ia < ib);
}

__global__ void tp2_amax_local_kernel(const float* __restrict__ alpha,
                                      float* __restrict__ out_amax,
                                      int M, int G) {
  pdl_wait(); pdl_trigger();
  const int r = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
  if (r >= M) return;
  const float* al = alpha + (size_t)r * G;
  float m = 0.f;
  for (int g = 0; g < G; ++g) m = fmaxf(m, __ldg(al + g));
  out_amax[r] = m;
}

__global__ void tp2_amax_local_dual_kernel(const float* __restrict__ alpha,
                                           float* __restrict__ out_local,
                                           float* __restrict__ out_mapped,
                                           int M, int G) {
  pdl_wait(); pdl_trigger();
  const int r = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
  if (r >= M) return;
  const float* al = alpha + (size_t)r * G;
  float m = 0.f;
  for (int g = 0; g < G; ++g) m = fmaxf(m, __ldg(al + g));
  out_local[r] = m;
  out_mapped[r] = m;
}

__global__ void tp2_amax_same_gpu_kernel(const float* __restrict__ alpha0,
                                         const float* __restrict__ alpha1,
                                         float* __restrict__ dst0,
                                         float* __restrict__ dst1,
                                         int M, int G) {
  pdl_wait(); pdl_trigger();
  const int r = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
  if (r >= M) return;
  const float* a0 = alpha0 + (size_t)r * G;
  const float* a1 = alpha1 + (size_t)r * G;
  float m = 0.f;
  for (int g = 0; g < G; ++g) m = fmaxf(m, fmaxf(__ldg(a0 + g), __ldg(a1 + g)));
  dst0[r] = m;
  dst1[r] = m;
}

__global__ void tp2_amax_merge_kernel(const float* __restrict__ a0,
                                      const float* __restrict__ a1,
                                      float* __restrict__ dst,
                                      int M) {
  pdl_wait(); pdl_trigger();
  const int r = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
  if (r >= M) return;
  dst[r] = fmaxf(a0[r], a1[r]);
}

__global__ void tp2_copy_zero_i64_kernel(const float* __restrict__ part,
                                         long long* __restrict__ dst,
                                         int M, int H) {
  pdl_wait(); pdl_trigger();
  const int row = (int)blockIdx.y;
  const int col = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
  if (row >= M || col >= H) return;
  dst[(size_t)row * H + col] = xsum_combine(part, 1, M, H, row, col);
}

__global__ void tp2_copy_zero_i64_dual_kernel(const float* __restrict__ part,
                                              long long* __restrict__ dst_local,
                                              long long* __restrict__ dst_mapped,
                                              int M, int H) {
  pdl_wait(); pdl_trigger();
  const int row = (int)blockIdx.y;
  const int col = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
  if (row >= M || col >= H) return;
  const long long v = xsum_combine(part, 1, M, H, row, col);
  const size_t off = (size_t)row * H + col;
  dst_local[off] = v;
  dst_mapped[off] = v;
}

__global__ void tp2_allreduce_same_gpu_i64_exact_kernel(const float* __restrict__ part0,
                                                        const float* __restrict__ part1,
                                                        long long* __restrict__ dst0,
                                                        long long* __restrict__ dst1,
                                                        int M, int H) {
  pdl_wait(); pdl_trigger();
  const int row = (int)blockIdx.y;
  const int col = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
  if (row >= M || col >= H) return;
  const long long v0 = xsum_combine(part0, 1, M, H, row, col);
  const long long v1 = xsum_combine(part1, 1, M, H, row, col);
  const long long s  = v0 + v1;
  const size_t off = (size_t)row * H + col;
  dst0[off] = s;
  dst1[off] = s;
}

__global__ void tp2_allreduce_p2p_pull_i64_kernel(const long long* __restrict__ local_src,
                                                  const long long* __restrict__ peer_src,
                                                  long long* __restrict__ dst,
                                                  int n2) {
  pdl_wait(); pdl_trigger();
  const int idx = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
  if (idx >= n2) return;
  const longlong2 a = reinterpret_cast<const longlong2*>(local_src)[idx];
  const longlong2 b = reinterpret_cast<const longlong2*>(peer_src)[idx];
  reinterpret_cast<longlong2*>(dst)[idx] = make_longlong2(a.x + b.x, a.y + b.y);
}

__global__ void tp2_add_inplace_i64_kernel(const long long* __restrict__ local_src,
                                           long long* __restrict__ dst_inout,
                                           int n2) {
  pdl_wait(); pdl_trigger();
  const int idx = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
  if (idx >= n2) return;
  const longlong2 a = reinterpret_cast<const longlong2*>(local_src)[idx];
  const longlong2 b = reinterpret_cast<longlong2*>(dst_inout)[idx];
  reinterpret_cast<longlong2*>(dst_inout)[idx] = make_longlong2(a.x + b.x, a.y + b.y);
}

__global__ void tp2_dequant_zero_kernel(const float* __restrict__ part,
                                        const float* __restrict__ us,
                                        float* __restrict__ ybuf,
                                        int M, int H) {
  pdl_wait(); pdl_trigger();
  const int row = (int)blockIdx.y;
  const int col = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
  if (row >= M || col >= H) return;
  const float scale = us[row];
  const long long acc = xsum_combine(part, 1, M, H, row, col);
  ybuf[(size_t)row * H + col] = xsum_y(acc, scale);
}

__global__ void tp2_allreduce_same_gpu_f32_kernel(const float* __restrict__ src0,
                                                  const float* __restrict__ src1,
                                                  float* __restrict__ dst0,
                                                  float* __restrict__ dst1,
                                                  int n4) {
  pdl_wait(); pdl_trigger();
  const int idx = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
  if (idx >= n4) return;
  const float4 a = reinterpret_cast<const float4*>(src0)[idx];
  const float4 b = reinterpret_cast<const float4*>(src1)[idx];
  const float4 s = make_float4(__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y),
                               __fadd_rn(a.z, b.z), __fadd_rn(a.w, b.w));
  reinterpret_cast<float4*>(dst0)[idx] = s;
  reinterpret_cast<float4*>(dst1)[idx] = s;
}

__global__ void tp2_allreduce_same_gpu_i64_kernel(const float* __restrict__ part0,
                                                  const float* __restrict__ us0,
                                                  const float* __restrict__ part1,
                                                  const float* __restrict__ us1,
                                                  float* __restrict__ dst0,
                                                  float* __restrict__ dst1,
                                                  int M, int H) {
  pdl_wait(); pdl_trigger();
  const int row = (int)blockIdx.y;
  const int col = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
  if (row >= M || col >= H) return;
  const float v0 = xsum_y(xsum_combine(part0, 1, M, H, row, col), us0[row]);
  const float v1 = xsum_y(xsum_combine(part1, 1, M, H, row, col), us1[row]);
  const float s  = __fadd_rn(v0, v1);
  const size_t off = (size_t)row * H + col;
  dst0[off] = s;
  dst1[off] = s;
}

__global__ void tp2_allreduce_p2p_pull_kernel(const float* __restrict__ local_src,
                                              const float* __restrict__ peer_src,
                                              float* __restrict__ dst,
                                              int n4) {
  pdl_wait(); pdl_trigger();
  const int idx = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
  if (idx >= n4) return;
  const float4 a = reinterpret_cast<const float4*>(local_src)[idx];
  const float4 b = reinterpret_cast<const float4*>(peer_src)[idx];
  reinterpret_cast<float4*>(dst)[idx] = make_float4(
      __fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y),
      __fadd_rn(a.z, b.z), __fadd_rn(a.w, b.w));
}

__global__ void tp2_add_inplace_f32_kernel(const float* __restrict__ local_src,
                                           float* __restrict__ dst_inout,
                                           int n4) {
  pdl_wait(); pdl_trigger();
  const int idx = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
  if (idx >= n4) return;
  const float4 a = reinterpret_cast<const float4*>(local_src)[idx];
  const float4 b = reinterpret_cast<float4*>(dst_inout)[idx];
  reinterpret_cast<float4*>(dst_inout)[idx] = make_float4(
      __fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y),
      __fadd_rn(a.z, b.z), __fadd_rn(a.w, b.w));
}

__device__ __forceinline__ uint16_t tp2_f32_to_bf16_rne(float f) {
  const uint32_t u = __float_as_uint(f);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
  return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ float tp2_bf16_to_f32(uint16_t b) {
  return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__global__ void tp2_f32_to_bf16_kernel(const float* __restrict__ src,
                                       uint16_t* __restrict__ dst,
                                       int n4) {
  pdl_wait(); pdl_trigger();
  const int idx = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
  if (idx >= n4) return;
  const float4 a = reinterpret_cast<const float4*>(src)[idx];
  const uint32_t p0 = (uint32_t)tp2_f32_to_bf16_rne(a.x) | ((uint32_t)tp2_f32_to_bf16_rne(a.y) << 16);
  const uint32_t p1 = (uint32_t)tp2_f32_to_bf16_rne(a.z) | ((uint32_t)tp2_f32_to_bf16_rne(a.w) << 16);
  reinterpret_cast<uint2*>(dst)[idx] = make_uint2(p0, p1);
}

__global__ void tp2_add_bf16_to_f32_kernel(const float* __restrict__ local_src,
                                           const uint16_t* __restrict__ peer_bf16,
                                           float* __restrict__ dst,
                                           int n4) {
  pdl_wait(); pdl_trigger();
  const int idx = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
  if (idx >= n4) return;
  const float4 a = reinterpret_cast<const float4*>(local_src)[idx];
  const uint2 p = reinterpret_cast<const uint2*>(peer_bf16)[idx];
  const float bx = tp2_bf16_to_f32(static_cast<uint16_t>(p.x & 0xFFFFu));
  const float by = tp2_bf16_to_f32(static_cast<uint16_t>(p.x >> 16));
  const float bz = tp2_bf16_to_f32(static_cast<uint16_t>(p.y & 0xFFFFu));
  const float bw = tp2_bf16_to_f32(static_cast<uint16_t>(p.y >> 16));
  reinterpret_cast<float4*>(dst)[idx] = make_float4(
      __fadd_rn(a.x, bx), __fadd_rn(a.y, by),
      __fadd_rn(a.z, bz), __fadd_rn(a.w, bw));
}

__global__ void tp2_reduce_local_argmax_kernel(const float* __restrict__ blk_val,
                                               const int* __restrict__ blk_idx,
                                               float* __restrict__ out_val,
                                               int* __restrict__ out_idx,
                                               int idx_offset) {
  pdl_wait(); pdl_trigger();
  __shared__ float sv[256];
  __shared__ int   si[256];
  const int r = (int)blockIdx.x;
  const int t = (int)threadIdx.x;
  sv[t] = blk_val[r * 256 + t];
  si[t] = blk_idx[r * 256 + t] + idx_offset;
  __syncthreads();
  for (int s = 128; s; s >>= 1) {
    if (t < s) {
      const float ov = sv[t + s];
      const int   oi = si[t + s];
      if (tp_better(ov, oi, sv[t], si[t])) { sv[t] = ov; si[t] = oi; }
    }
    __syncthreads();
  }
  if (t == 0) {
    out_val[r] = sv[0];
    out_idx[r] = si[0];
  }
}

__global__ void tp2_merge_argmax_kernel(const float* __restrict__ val0,
                                        const int* __restrict__ idx0,
                                        const float* __restrict__ val1,
                                        const int* __restrict__ idx1,
                                        int* __restrict__ d_tok_out,
                                        int rows,
                                        int* adv_pos, int* adv_tok, int adv_greedy) {
  pdl_wait(); pdl_trigger();
  const int r = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
  if (r >= rows) return;
  const int win = tp_better(val0[r], idx0[r], val1[r], idx1[r]) ? idx0[r] : idx1[r];
  d_tok_out[r] = win;
  if (r == 0 && adv_pos) {
    *adv_pos += 1;
    if (adv_greedy && adv_tok) *adv_tok = win;
  }
}

__global__ void tp2_merge_topk8_kernel(const float* __restrict__ tv0,
                                       const int* __restrict__ ti0,
                                       const float* __restrict__ tv1,
                                       const int* __restrict__ ti1,
                                       float* __restrict__ out_tv,
                                       int* __restrict__ out_ti,
                                       int* __restrict__ out_argmax,
                                       int rows, int idx1_offset) {
  pdl_wait(); pdl_trigger();
  const int r = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
  if (r >= rows) return;
  float av[8], bv[8];
  int   ai[8], bi[8];
  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    av[k] = tv0[(size_t)r * 8 + k];
    ai[k] = ti0[(size_t)r * 8 + k];
    bv[k] = tv1[(size_t)r * 8 + k];
    bi[k] = ti1[(size_t)r * 8 + k] + idx1_offset;
  }
  float* o_v = out_tv + (size_t)r * 8;
  int*   o_i = out_ti + (size_t)r * 8;
  int ia = 0, ib = 0;
  for (int k = 0; k < 8; ++k) {
    const float va = (ia < 8) ? av[ia] : -FLT_MAX;
    const int   ja = (ia < 8) ? ai[ia] : 0x7fffffff;
    const float vb = (ib < 8) ? bv[ib] : -FLT_MAX;
    const int   jb = (ib < 8) ? bi[ib] : 0x7fffffff;
    if (tp_better(va, ja, vb, jb)) {
      o_v[k] = va; o_i[k] = ja; ++ia;
    } else {
      o_v[k] = vb; o_i[k] = jb; ++ib;
    }
  }
  if (out_argmax) out_argmax[r] = o_i[0];
}

template <int L>
__device__ __forceinline__ void tp_pop_k(float (&tv)[L], int (&ti)[L], int k,
                                         float* out_val, int* out_idx) {
  __shared__ float wv[8];
  __shared__ int   wi[8], wt[8];
  __shared__ int   s_win;
  const int tid  = (int)threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  for (int n = 0; n < k; ++n) {
    float v = tv[0];
    int   i = ti[0];
    int   t = tid;
    for (int o = 16; o; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, v, o);
      const int   oi = __shfl_xor_sync(0xffffffffu, i, o);
      const int   ot = __shfl_xor_sync(0xffffffffu, t, o);
      if (tp_better(ov, oi, v, i)) { v = ov; i = oi; t = ot; }
    }
    if (lane == 0) { wv[warp] = v; wi[warp] = i; wt[warp] = t; }
    __syncthreads();
    if (tid == 0) {
      float bv = wv[0]; int bi = wi[0], bt = wt[0];
      for (int w = 1; w < 8; ++w) {
        if (tp_better(wv[w], wi[w], bv, bi)) { bv = wv[w]; bi = wi[w]; bt = wt[w]; }
      }
      out_val[n] = bv; out_idx[n] = bi; s_win = bt;
    }
    __syncthreads();
    if (tid == s_win) {
      #pragma unroll
      for (int q = 0; q < L - 1; ++q) { tv[q] = tv[q + 1]; ti[q] = ti[q + 1]; }
      tv[L - 1] = -FLT_MAX; ti[L - 1] = 0x7fffffff;
    }
    __syncthreads();
  }
}

__global__ void __launch_bounds__(256)
tp2_local_topk20_stage1(const float* __restrict__ logits, int V_local, int k,
                        int idx_offset, float* __restrict__ cand_val,
                        int* __restrict__ cand_idx) {
  pdl_wait(); pdl_trigger();
  constexpr int PT = 4;
  const int r = (int)blockIdx.y;
  const float* lg = logits + (size_t)r * V_local;
  float tv[PT]; int ti[PT];
  #pragma unroll
  for (int q = 0; q < PT; ++q) { tv[q] = -FLT_MAX; ti[q] = 0x7fffffff; }
  for (int v = (int)blockIdx.x * 256 + (int)threadIdx.x; v < V_local; v += (int)gridDim.x * 256) {
    float x = lg[v];
    int ix = v + idx_offset;
    #pragma unroll
    for (int s = 0; s < PT; ++s) {
      if (tp_better(x, ix, tv[s], ti[s])) {
        const float t0 = tv[s]; const int i0 = ti[s];
        tv[s] = x; ti[s] = ix; x = t0; ix = i0;
      }
    }
  }
  const size_t c = ((size_t)r * gridDim.x + blockIdx.x) * Q35_SMP_K;
  tp_pop_k(tv, ti, k, cand_val + c, cand_idx + c);
}

__global__ void __launch_bounds__(256)
tp2_local_topk20_stage2(const float* __restrict__ cand_val,
                        const int* __restrict__ cand_idx,
                        int k, float* __restrict__ out_val,
                        int* __restrict__ out_idx) {
  pdl_wait(); pdl_trigger();
  const int r = (int)blockIdx.x;
  float cv[Q35_SMP_K]; int ci[Q35_SMP_K];
  const size_t c2 = ((size_t)r * 256 + threadIdx.x) * Q35_SMP_K;
  #pragma unroll
  for (int q = 0; q < Q35_SMP_K; ++q) {
    const bool in = q < k;
    cv[q] = in ? cand_val[c2 + q] : -FLT_MAX;
    ci[q] = in ? cand_idx[c2 + q] : 0x7fffffff;
  }
  tp_pop_k(cv, ci, k, out_val + (size_t)r * Q35_SMP_K, out_idx + (size_t)r * Q35_SMP_K);
}

__device__ __forceinline__ unsigned long long tp_mix(unsigned long long z) {
  z += 0x9E3779B97F4A7C15ull;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}
__device__ __forceinline__ double tp_uniform(unsigned long long seed, long long pos) {
  return (double)(tp_mix(tp_mix(seed) ^ (unsigned long long)pos) >> 11) * (1.0 / 9007199254740992.0);
}

__global__ void tp2_merge_sample_kernel(const float* __restrict__ v0,
                                        const int* __restrict__ i0,
                                        const float* __restrict__ v1,
                                        const int* __restrict__ i1,
                                        const Q35SmpParams* __restrict__ prm,
                                        const int* __restrict__ d_pos,
                                        const uint8_t* __restrict__ wk,
                                        int row0, int rows,
                                        int* __restrict__ d_tok_out,
                                        int* adv_pos, int* adv_tok,
                                        float* __restrict__ out_k20v,
                                        int* __restrict__ out_k20i) {
  pdl_wait(); pdl_trigger();
  const int r = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
  if (r >= rows) return;
  const Q35SmpParams P = *prm;
  const int k = P.top_k;
  const float* a_v = v0 + (size_t)r * Q35_SMP_K;
  const int*   a_i = i0 + (size_t)r * Q35_SMP_K;
  const float* b_v = v1 + (size_t)r * Q35_SMP_K;
  const int*   b_i = i1 + (size_t)r * Q35_SMP_K;
  float s_v[Q35_SMP_K];
  int   s_i[Q35_SMP_K];
  int ia = 0, ib = 0;
  for (int j = 0; j < k; ++j) {
    const float va = (ia < k) ? a_v[ia] : -FLT_MAX;
    const int   ja = (ia < k) ? a_i[ia] : 0x7fffffff;
    const float vb = (ib < k) ? b_v[ib] : -FLT_MAX;
    const int   jb = (ib < k) ? b_i[ib] : 0x7fffffff;
    if (tp_better(va, ja, vb, jb)) {
      s_v[j] = va; s_i[j] = ja; ++ia;
    } else {
      s_v[j] = vb; s_i[j] = jb; ++ib;
    }
  }
  if (out_k20v && out_k20i) {
    for (int j = 0; j < Q35_SMP_K; ++j) {
      out_k20v[(size_t)r * Q35_SMP_K + j] = (j < k) ? s_v[j] : -FLT_MAX;
      out_k20i[(size_t)r * Q35_SMP_K + j] = (j < k) ? s_i[j] : -1;
    }
  }
  const int depth = wk ? (int)wk[row0 + r] : row0 + r;
  const long long pos = (long long)*d_pos + depth + 1;
  double w[Q35_SMP_K], tot = 0.0;
  for (int j = 0; j < k; ++j) {
    const double z = ((double)s_v[j] - (double)s_v[0]) / P.temp;
    w[j] = P.pm ? pm_exp_d(z) : exp(z);
    tot += w[j];
  }
  int n = k;
  double run = 0.0;
  for (int j = 0; j < k; ++j) {
    run += w[j];
    if (run >= P.top_p * tot) { n = j + 1; break; }
  }
  if (P.min_p > 0.0) {
    int m = 1;
    while (m < n && w[m] >= P.min_p) ++m;
    n = m;
  }
  int pick = n - 1;
  if (P.version == 3) {
    double best = -INFINITY;
    for (int j = 0; j < n; ++j) {
      const double g = ((double)s_v[j] - (double)s_v[0]) / P.temp + kh_gumbel(P.seed, pos, s_i[j], P.pm);
      if (g > best) { best = g; pick = j; }
    }
  } else {
    double kept = 0.0;
    for (int j = 0; j < n; ++j) kept += w[j];
    const double u = tp_uniform(P.seed, pos) * kept;
    run = 0.0;
    for (int j = 0; j < n; ++j) {
      run += w[j];
      if (u < run) { pick = j; break; }
    }
  }
  const int id = s_i[pick];
  d_tok_out[r] = id;
  if (r == 0 && adv_pos) {
    *adv_pos += 1;
    if (adv_tok) *adv_tok = id;
  }
}

__global__ void tp2_local_nll_stats_kernel(const float* __restrict__ logits,
                                           const int* __restrict__ targets,
                                           int V_local, int idx_offset,
                                           float* __restrict__ out_max,
                                           float* __restrict__ out_sum,
                                           float* __restrict__ out_tlog) {
  pdl_wait(); pdl_trigger();
  __shared__ float sm[256];
  const int r = (int)blockIdx.x;
  const int t = (int)threadIdx.x;
  const float* lg = logits + (size_t)r * V_local;
  float mx = -FLT_MAX;
  for (int v = t; v < V_local; v += 256) mx = fmaxf(mx, lg[v]);
  sm[t] = mx; __syncthreads();
  for (int s = 128; s; s >>= 1) {
    if (t < s) sm[t] = fmaxf(sm[t], sm[t + s]);
    __syncthreads();
  }
  const float row_max = sm[0];
  float se = 0.f;
  for (int v = t; v < V_local; v += 256) se += expf(lg[v] - row_max);
  sm[t] = se; __syncthreads();
  for (int s = 128; s; s >>= 1) {
    if (t < s) sm[t] += sm[t + s];
    __syncthreads();
  }
  if (t == 0) {
    out_max[r] = row_max;
    out_sum[r] = sm[0];
    const int tgt = targets[r] - idx_offset;
    out_tlog[r] = (tgt >= 0 && tgt < V_local) ? lg[tgt] : -FLT_MAX;
  }
}

__global__ void tp2_merge_nll_kernel(const float* __restrict__ max0,
                                     const float* __restrict__ sum0,
                                     const float* __restrict__ tlog0,
                                     const float* __restrict__ max1,
                                     const float* __restrict__ sum1,
                                     const float* __restrict__ tlog1,
                                     float* __restrict__ out_nll,
                                     int rows) {
  pdl_wait(); pdl_trigger();
  const int r = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
  if (r >= rows) return;
  const float m = fmaxf(max0[r], max1[r]);
  const float s = sum0[r] * expf(max0[r] - m) + sum1[r] * expf(max1[r] - m);
  const float tl = (tlog0[r] > -1e30f) ? tlog0[r] : tlog1[r];
  out_nll[r] = (m + logf(s)) - tl;
}

} // anonymous namespace

void launch_tp2_amax_local(const float* alpha, float* out_amax, int M, int G, cudaStream_t st) {
  const int b = (M <= 32) ? 32 : 64;
  launch_k(tp2_amax_local_kernel, dim3((M + b - 1) / b), dim3(b), 0, st, alpha, out_amax, M, G);
}

void launch_tp2_amax_local_dual(const float* alpha, float* out_local, float* out_mapped, int M, int G, cudaStream_t st) {
  const int b = (M <= 32) ? 32 : 64;
  launch_k(tp2_amax_local_dual_kernel, dim3((M + b - 1) / b), dim3(b), 0, st, alpha, out_local, out_mapped, M, G);
}

void launch_tp2_amax_same_gpu(const float* alpha0, const float* alpha1,
                              float* dst0, float* dst1, int M, int G, cudaStream_t st) {
  const int b = (M <= 32) ? 32 : 64;
  launch_k(tp2_amax_same_gpu_kernel, dim3((M + b - 1) / b), dim3(b), 0, st, alpha0, alpha1, dst0, dst1, M, G);
}

void launch_tp2_amax_merge(const float* a0, const float* a1, float* dst, int M, cudaStream_t st) {
  const int b = (M <= 32) ? 32 : 64;
  launch_k(tp2_amax_merge_kernel, dim3((M + b - 1) / b), dim3(b), 0, st, a0, a1, dst, M);
}

void launch_tp2_copy_zero_i64(const float* part, long long* dst, int M, int H, cudaStream_t st) {
  const dim3 block(256);
  const dim3 grid((H + 255) / 256, M);
  launch_k(tp2_copy_zero_i64_kernel, grid, block, 0, st, part, dst, M, H);
}

void launch_tp2_copy_zero_i64_dual(const float* part, long long* dst_local, long long* dst_mapped, int M, int H, cudaStream_t st) {
  const dim3 block(256);
  const dim3 grid((H + 255) / 256, M);
  launch_k(tp2_copy_zero_i64_dual_kernel, grid, block, 0, st, part, dst_local, dst_mapped, M, H);
}

void launch_tp2_allreduce_same_gpu_i64_exact(const float* part0, const float* part1,
                                             float* dst0, float* dst1,
                                             int M, int H, cudaStream_t st) {
  const dim3 block(256);
  const dim3 grid((H + 255) / 256, M);
  launch_k(tp2_allreduce_same_gpu_i64_exact_kernel, grid, block, 0, st,
           part0, part1, reinterpret_cast<long long*>(dst0), reinterpret_cast<long long*>(dst1), M, H);
}

void launch_tp2_allreduce_p2p_pull_i64(const long long* local_src, const long long* peer_src,
                                       long long* dst, int total_elems, cudaStream_t st) {
  const int n2 = total_elems / 2;
  const dim3 block(256);
  const dim3 grid((n2 + 255) / 256);
  launch_k(tp2_allreduce_p2p_pull_i64_kernel, grid, block, 0, st, local_src, peer_src, dst, n2);
}

void launch_tp2_add_inplace_i64(const long long* local_src, long long* dst_inout, int total_elems, cudaStream_t st) {
  const int n2 = total_elems / 2;
  const dim3 block(256);
  const dim3 grid((n2 + 255) / 256);
  launch_k(tp2_add_inplace_i64_kernel, grid, block, 0, st, local_src, dst_inout, n2);
}

void launch_tp2_add_inplace_f32(const float* local_src, float* dst_inout, int total_floats, cudaStream_t st) {
  const int n4 = total_floats / 4;
  const dim3 block(256);
  const dim3 grid((n4 + 255) / 256);
  launch_k(tp2_add_inplace_f32_kernel, grid, block, 0, st, local_src, dst_inout, n4);
}

void launch_tp2_f32_to_bf16(const float* src, uint16_t* dst, int total_floats, cudaStream_t st) {
  const int n4 = total_floats / 4;
  const dim3 block(256);
  const dim3 grid((n4 + 255) / 256);
  launch_k(tp2_f32_to_bf16_kernel, grid, block, 0, st, src, dst, n4);
}

void launch_tp2_add_bf16_to_f32(const float* local_src, const uint16_t* peer_bf16, float* dst, int total_floats, cudaStream_t st) {
  const int n4 = total_floats / 4;
  const dim3 block(256);
  const dim3 grid((n4 + 255) / 256);
  launch_k(tp2_add_bf16_to_f32_kernel, grid, block, 0, st, local_src, peer_bf16, dst, n4);
}

void launch_tp2_dequant_zero(const float* part, const float* us, float* ybuf,
                             int M, int H, cudaStream_t st) {
  const dim3 block(256);
  const dim3 grid((H + 255) / 256, M);
  launch_k(tp2_dequant_zero_kernel, grid, block, 0, st, part, us, ybuf, M, H);
}

void launch_tp2_allreduce_same_gpu(const float* src0, const float* src1,
                                   const float* part0, const float* us0,
                                   const float* part1, const float* us1,
                                   float* dst0, float* dst1,
                                   int M, int H, cudaStream_t st) {
  if (part0 && part1) {
    const dim3 block(256);
    const dim3 grid((H + 255) / 256, M);
    launch_k(tp2_allreduce_same_gpu_i64_kernel, grid, block, 0, st,
             part0, us0, part1, us1, dst0, dst1, M, H);
  } else {
    const int n4 = (M * H) / 4;
    const dim3 block(256);
    const dim3 grid((n4 + 255) / 256);
    launch_k(tp2_allreduce_same_gpu_f32_kernel, grid, block, 0, st,
             src0, src1, dst0, dst1, n4);
  }
}

void launch_tp2_allreduce_p2p_pull(const float* local_src, const float* peer_src,
                                   float* dst, int total_floats, cudaStream_t st) {
  const int n4 = total_floats / 4;
  const dim3 block(256);
  const dim3 grid((n4 + 255) / 256);
  launch_k(tp2_allreduce_p2p_pull_kernel, grid, block, 0, st,
           local_src, peer_src, dst, n4);
}

void launch_tp2_reduce_local_argmax(const float* blk_val, const int* blk_idx,
                                    float* out_val, int* out_idx,
                                    int rows, int idx_offset, cudaStream_t st) {
  launch_k(tp2_reduce_local_argmax_kernel, dim3(rows), dim3(256), 0, st,
           blk_val, blk_idx, out_val, out_idx, idx_offset);
}

void launch_tp2_merge_argmax(const float* val0, const int* idx0,
                             const float* val1, const int* idx1,
                             int* d_tok_out, int rows,
                             int* adv_pos, int* adv_tok, int adv_greedy,
                             cudaStream_t st) {
  const int blocks = (rows + 255) / 256;
  launch_k(tp2_merge_argmax_kernel, dim3(blocks), dim3(256), 0, st,
           val0, idx0, val1, idx1, d_tok_out, rows, adv_pos, adv_tok, adv_greedy);
}

void launch_tp2_merge_topk8(const float* tv0, const int* ti0,
                            const float* tv1, const int* ti1,
                            float* out_tv, int* out_ti, int* out_argmax,
                            int rows, int idx1_offset, cudaStream_t st) {
  const int blocks = (rows + 255) / 256;
  launch_k(tp2_merge_topk8_kernel, dim3(blocks), dim3(256), 0, st,
           tv0, ti0, tv1, ti1, out_tv, out_ti, out_argmax, rows, idx1_offset);
}

void launch_tp2_local_topk20(const float* logits, int V_local, int rows, int k,
                             int idx_offset, float* cand_val, int* cand_idx,
                             float* out_val, int* out_idx, cudaStream_t st) {
  launch_k(tp2_local_topk20_stage1, dim3(256, rows), dim3(256), 0, st,
           logits, V_local, k, idx_offset, cand_val, cand_idx);
  launch_k(tp2_local_topk20_stage2, dim3(rows), dim3(256), 0, st,
           cand_val, cand_idx, k, out_val, out_idx);
}

void launch_tp2_merge_sample(const float* v0, const int* i0,
                             const float* v1, const int* i1,
                             const Q35SmpParams* prm, const int* d_pos,
                             const uint8_t* wk, int row0, int rows,
                             int* d_tok_out, int* adv_pos, int* adv_tok,
                             cudaStream_t st,
                             float* out_k20v, int* out_k20i) {
  const int blocks = (rows + 255) / 256;
  launch_k(tp2_merge_sample_kernel, dim3(blocks), dim3(256), 0, st,
           v0, i0, v1, i1, prm, d_pos, wk, row0, rows, d_tok_out, adv_pos, adv_tok,
           out_k20v, out_k20i);
}

void launch_tp2_local_nll_stats(const float* logits, const int* targets,
                                int V_local, int rows, int idx_offset,
                                float* out_max, float* out_sum, float* out_tlog,
                                cudaStream_t st) {
  launch_k(tp2_local_nll_stats_kernel, dim3(rows), dim3(256), 0, st,
           logits, targets, V_local, idx_offset, out_max, out_sum, out_tlog);
}

void launch_tp2_merge_nll(const float* max0, const float* sum0, const float* tlog0,
                          const float* max1, const float* sum1, const float* tlog1,
                          float* out_nll, int rows, cudaStream_t st) {
  const int blocks = (rows + 255) / 256;
  launch_k(tp2_merge_nll_kernel, dim3(blocks), dim3(256), 0, st,
           max0, sum0, tlog0, max1, sum1, tlog1, out_nll, rows);
}

} // namespace yskn
