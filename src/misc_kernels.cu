// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
#include "pdl.cuh"
#include <cuda_fp16.h>
#include <math_constants.h>
#include <cfloat>
#include "a8_prologue.cuh"
#include "args.hpp"
namespace yskn {

template <bool XSM, bool Suppress = false>
__global__ void argmax_stage1(ArgmaxArgs A) { pdl_wait(); pdl_trigger();
  __shared__ float sv[256]; __shared__ int si[256]; float best = -FLT_MAX; int bi = 0x7fffffff;
  const int row = A.row + blockIdx.y; float* const logits = A.logits + (size_t)blockIdx.y * A.V;
  float nrr = 0.f, nus = 0.f;                                            
  if (XSM) { __shared__ float s_xsm[2];                                  
    if (threadIdx.x == 0) { const float* S = A.rr + (size_t)row * A.xsm_stride; float s = 0.f;
      for (int b = 0; b < A.xsm_nb; ++b) s = __fadd_rn(s, S[b]);
      s_xsm[0] = rsqrtf(__fadd_rn(__fdiv_rn(s, A.xsm_n), A.xsm_eps)); s_xsm[1] = A.us[row]; }
    __syncthreads(); nrr = s_xsm[0]; nus = s_xsm[1]; }
  for (int v = blockIdx.x * 256 + threadIdx.x; v < A.V; v += gridDim.x * 256) {
    float x;
    if (XSM) x = __fmul_rn(__fmul_rn(xsum_y(xsum_combine(A.part, A.nw, A.M, A.V, row, v), nus), nrr), A.tau[v]);   
    else { float s = A.part[(size_t)row * A.V + v];                               
      for (int w = 1; w < A.nw; ++w) s = __fadd_rn(s, A.part[((size_t)w * A.M + row) * A.V + v]);
      x = __fmul_rn(A.tau[v], s); }
    if constexpr (Suppress) { if (A.suppressed[v]) x = -CUDART_INF_F; }
    logits[v] = x; if (x > best || (x == best && v < bi)) { best = x; bi = v; } }
  sv[threadIdx.x] = best; si[threadIdx.x] = bi; __syncthreads();
  for (int s = 128; s; s >>= 1) { if (threadIdx.x < s) { const float o = sv[threadIdx.x + s]; const int oi = si[threadIdx.x + s];
    if (o > sv[threadIdx.x] || (o == sv[threadIdx.x] && oi < si[threadIdx.x])) { sv[threadIdx.x] = o; si[threadIdx.x] = oi; } } __syncthreads(); }
  if (threadIdx.x == 0) { A.blk_val[blockIdx.y * 256 + blockIdx.x] = sv[0]; A.blk_idx[blockIdx.y * 256 + blockIdx.x] = si[0]; }
  if (!A.cnt) return;
  
  __shared__ int s_last; __threadfence(); __syncthreads();
  if (threadIdx.x == 0) s_last = (atomicAdd(A.cnt + blockIdx.y, 1u) & 255u) == 255u;
  __syncthreads();
  if (!s_last) return;
  __threadfence();
  sv[threadIdx.x] = __ldcg(A.blk_val + blockIdx.y * 256 + threadIdx.x); si[threadIdx.x] = __ldcg(A.blk_idx + blockIdx.y * 256 + threadIdx.x); __syncthreads();
  for (int s = 128; s; s >>= 1) { if (threadIdx.x < s) { const float o = sv[threadIdx.x + s]; const int oi = si[threadIdx.x + s];
    if (o > sv[threadIdx.x] || (o == sv[threadIdx.x] && oi < si[threadIdx.x])) { sv[threadIdx.x] = o; si[threadIdx.x] = oi; } } __syncthreads(); }
  if (threadIdx.x == 0) { A.d_tok_out[blockIdx.y] = si[0]; if (A.adv_pos) { *A.adv_pos += 1; if (A.adv_greedy) *A.adv_tok = si[0]; } }
}
// Sampling selects the emitted token itself. Produce the exact same logits while
// clearing each integer accumulator once, without a second vocabulary reduction.
template <bool Suppress = false>
__global__ void prompt_logits_kernel(ArgmaxArgs A) { pdl_wait(); pdl_trigger();
  const int row = A.row + blockIdx.y;
  float norm = 0.f;
  if ((threadIdx.x & 31) == 0) {
    const float* sum = A.rr + (size_t)row * A.xsm_stride;
    for (int i = 0; i < A.xsm_nb; ++i) norm = __fadd_rn(norm, sum[i]);
    norm = rsqrtf(__fadd_rn(__fdiv_rn(norm, A.xsm_n), A.xsm_eps));
  }
  norm = __shfl_sync(0xffffffffu, norm, 0);
  const float scale = A.us[row];
  float* logits = A.logits + (size_t)blockIdx.y * A.V;
  for (int v = blockIdx.x * blockDim.x + threadIdx.x; v < A.V; v += gridDim.x * blockDim.x) {
    const long long sum = xsum_combine(A.part, A.nw, A.M, A.V, row, v);
    float x = __fmul_rn(__fmul_rn(xsum_y(sum, scale), norm), A.tau[v]);
    if constexpr (Suppress) { if (A.suppressed[v]) x = -CUDART_INF_F; }
    logits[v] = x;
  }
}
void launch_prompt_logits(const ArgmaxArgs& A, cudaStream_t st) {
  const dim3 grid(128, A.rows), block(256);
  if (A.suppressed) launch_k(prompt_logits_kernel<true>, grid, block, 0, st, A);
  else launch_k(prompt_logits_kernel<false>, grid, block, 0, st, A);
}
__global__ void prompt_head_rows_kernel(PromptHeadRows A) {
  pdl_wait(); pdl_trigger();
  const int dst = blockIdx.x, src = A.rows[dst], tid = threadIdx.x;
  const int vecs = A.hidden / 16, groups = A.hidden / 512;
  const auto* input = reinterpret_cast<const uint4*>(A.input) + (size_t)src * vecs;
  auto* output = reinterpret_cast<uint4*>(A.compact_input) + (size_t)dst * vecs;
  for (int i = tid; i < vecs; i += blockDim.x) output[i] = input[i];
  if (tid < groups) A.compact_scales[dst * groups + tid] = A.scales[src * groups + tid];
  if (tid < A.norm_stride) A.compact_norms[dst * A.norm_stride + tid] = A.norms[src * A.norm_stride + tid];
}
void launch_prompt_head_rows(const PromptHeadRows& A, cudaStream_t st) {
  launch_k(prompt_head_rows_kernel, dim3(A.count), dim3(128), 0, st, A);
}
__global__ void argmax_stage2(ArgmaxArgs A) { pdl_wait(); pdl_trigger();
  __shared__ float sv[256]; __shared__ int si[256]; const int r = blockIdx.x;
  sv[threadIdx.x] = A.blk_val[r * 256 + threadIdx.x]; si[threadIdx.x] = A.blk_idx[r * 256 + threadIdx.x]; __syncthreads();
  for (int s = 128; s; s >>= 1) { if (threadIdx.x < s) { const float o = sv[threadIdx.x + s]; const int oi = si[threadIdx.x + s];
    if (o > sv[threadIdx.x] || (o == sv[threadIdx.x] && oi < si[threadIdx.x])) { sv[threadIdx.x] = o; si[threadIdx.x] = oi; } } __syncthreads(); }
  if (threadIdx.x == 0) A.d_tok_out[r] = si[0];
}



__device__ __forceinline__ bool tk_better(float a, int ia, float b, int ib) { return a > b || (a == b && ia < ib); }
__device__ __forceinline__ void tk_block_pop8(float (&tv)[8], int (&ti)[8], float* out_val, int* out_idx) {
  __shared__ float wv[8]; __shared__ int wi[8], wt[8]; __shared__ int s_win;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  for (int k = 0; k < 8; ++k) {
    float v = tv[0]; int i = ti[0], t = tid;
    for (int o = 16; o; o >>= 1) { const float ov = __shfl_xor_sync(0xffffffffu, v, o); const int oi = __shfl_xor_sync(0xffffffffu, i, o), ot = __shfl_xor_sync(0xffffffffu, t, o);
      if (tk_better(ov, oi, v, i)) { v = ov; i = oi; t = ot; } }
    if (lane == 0) { wv[warp] = v; wi[warp] = i; wt[warp] = t; }
    __syncthreads();
    if (tid == 0) { float bv = wv[0]; int bi = wi[0], bt = wt[0];
      for (int w = 1; w < 8; ++w) if (tk_better(wv[w], wi[w], bv, bi)) { bv = wv[w]; bi = wi[w]; bt = wt[w]; }
      out_val[k] = bv; out_idx[k] = bi; s_win = bt; }
    __syncthreads();
    if (tid == s_win) {
      #pragma unroll
      for (int q = 0; q < 7; ++q) { tv[q] = tv[q + 1]; ti[q] = ti[q + 1]; }
      tv[7] = -FLT_MAX; ti[7] = 0x7fffffff; }
    __syncthreads();
  }
}
__global__ void __launch_bounds__(256) topk8_stage1(TopkArgs A) { pdl_wait(); pdl_trigger();
  const int r = blockIdx.y; const float* lg = A.logits + (size_t)r * A.V; float tv[8]; int ti[8];
  #pragma unroll
  for (int q = 0; q < 8; ++q) { tv[q] = -FLT_MAX; ti[q] = 0x7fffffff; }
  for (int v = blockIdx.x * 256 + threadIdx.x; v < A.V; v += gridDim.x * 256) { float x = lg[v]; int ix = v;
    #pragma unroll
    for (int q = 0; q < 8; ++q) if (tk_better(x, ix, tv[q], ti[q])) { const float t0 = tv[q]; const int i0 = ti[q]; tv[q] = x; ti[q] = ix; x = t0; ix = i0; } }
  const size_t c = ((size_t)r * gridDim.x + blockIdx.x) * 8;
  tk_block_pop8(tv, ti, A.cand_val + c, A.cand_idx + c);
  if (!A.cnt) return;
  __shared__ int s_last; __threadfence(); __syncthreads();                  
  if (threadIdx.x == 0) s_last = (atomicAdd(A.cnt + r, 1u) & 255u) == 255u;
  __syncthreads();
  if (!s_last) return;
  __threadfence();
  { const size_t c2 = ((size_t)r * 256 + threadIdx.x) * 8;
    #pragma unroll
    for (int q = 0; q < 8; ++q) { tv[q] = __ldcg(A.cand_val + c2 + q); ti[q] = __ldcg(A.cand_idx + c2 + q); }
    __syncthreads();
    tk_block_pop8(tv, ti, A.top_val + (size_t)r * 8, A.top_idx + (size_t)r * 8); }
}
__global__ void __launch_bounds__(256) topk8_stage2(TopkArgs A) { pdl_wait(); pdl_trigger();
  const int r = blockIdx.x; float tv[8]; int ti[8]; const size_t c = ((size_t)r * 256 + threadIdx.x) * 8;
  #pragma unroll
  for (int q = 0; q < 8; ++q) { tv[q] = A.cand_val[c + q]; ti[q] = A.cand_idx[c + q]; }
  tk_block_pop8(tv, ti, A.top_val + (size_t)r * 8, A.top_idx + (size_t)r * 8);
}

template <bool Suppress>
__global__ void __launch_bounds__(256) topk8_stripe_merge_kernel(TopkStripeArgs A) {
  const int r = blockIdx.x;
  const int tid = threadIdx.x;
  const float* const yrow = A.y + (size_t)r * A.ns;
  const float* const tau_s = A.tau + A.n0;
  const uint8_t* const sup_s = Suppress ? (A.suppressed + A.n0) : nullptr;
  float* const lrow = (A.logits_tail && r >= A.last_start)
                          ? (A.logits_tail + (size_t)(r - A.last_start) * A.V + A.n0)
                          : nullptr;

  float tv[8];
  int ti[8];
  float cut_v = -FLT_MAX;
  int cut_i = 0x7fffffff;
  if (A.first_stripe) {
    #pragma unroll
    for (int q = 0; q < 8; ++q) { tv[q] = -FLT_MAX; ti[q] = 0x7fffffff; }
  } else {
    cut_v = A.top_val[(size_t)r * 8 + 7];
    cut_i = A.top_idx[(size_t)r * 8 + 7];
    if (tid == 0) {
      #pragma unroll
      for (int q = 0; q < 8; ++q) {
        tv[q] = A.top_val[(size_t)r * 8 + q];
        ti[q] = A.top_idx[(size_t)r * 8 + q];
      }
    } else {
      #pragma unroll
      for (int q = 0; q < 8; ++q) { tv[q] = -FLT_MAX; ti[q] = 0x7fffffff; }
    }
  }

  bool any_ins = false;
  auto push_elem = [&](float x, int v) {
    if (tk_better(x, v, cut_v, cut_i)) {
      any_ins = true;
      #pragma unroll
      for (int q = 0; q < 8; ++q) {
        if (tk_better(x, v, tv[q], ti[q])) {
          const float t0 = tv[q];
          const int i0 = ti[q];
          tv[q] = x;
          ti[q] = v;
          x = t0;
          v = i0;
        }
      }
      if (tk_better(tv[7], ti[7], cut_v, cut_i)) {
        cut_v = tv[7];
        cut_i = ti[7];
      }
    }
  };

  const int n4 = A.ns >> 2;
  const float4* const y4p = reinterpret_cast<const float4*>(yrow);
  const float4* const t4p = reinterpret_cast<const float4*>(tau_s);
  const uchar4* const s4p = Suppress ? reinterpret_cast<const uchar4*>(sup_s) : nullptr;
  float4* const l4p = lrow ? reinterpret_cast<float4*>(lrow) : nullptr;
  for (int i = tid; i < n4; i += 256) {
    const float4 y4 = __ldcs(y4p + i);
    const float4 t4 = __ldg(t4p + i);
    float x0 = __fmul_rn(y4.x, t4.x);
    float x1 = __fmul_rn(y4.y, t4.y);
    float x2 = __fmul_rn(y4.z, t4.z);
    float x3 = __fmul_rn(y4.w, t4.w);
    if constexpr (Suppress) {
      const uchar4 s4 = __ldg(s4p + i);
      if (s4.x) x0 = -CUDART_INF_F;
      if (s4.y) x1 = -CUDART_INF_F;
      if (s4.z) x2 = -CUDART_INF_F;
      if (s4.w) x3 = -CUDART_INF_F;
    }
    if (l4p) l4p[i] = make_float4(x0, x1, x2, x3);
    const int v0 = A.n0 + (i << 2);
    push_elem(x0, v0 + 0);
    push_elem(x1, v0 + 1);
    push_elem(x2, v0 + 2);
    push_elem(x3, v0 + 3);
  }

  if (A.first_stripe || __syncthreads_or(any_ins)) {
    tk_block_pop8(tv, ti, A.top_val + (size_t)r * 8, A.top_idx + (size_t)r * 8);
  }
  if (A.last_stripe && tid == 0) {
    A.d_next[r] = A.top_idx[(size_t)r * 8];
  }
}


__global__ void nll_stage1(NllArgs A) { pdl_wait(); pdl_trigger();
  __shared__ float sm[256]; float mx = -FLT_MAX; const float* lg = A.logits + (size_t)blockIdx.y * A.V;
  for (int v = blockIdx.x * 256 + threadIdx.x; v < A.V; v += gridDim.x * 256) mx = fmaxf(mx, lg[v]);
  sm[threadIdx.x] = mx; __syncthreads();
  for (int s = 128; s; s >>= 1) { if (threadIdx.x < s) sm[threadIdx.x] = fmaxf(sm[threadIdx.x], sm[threadIdx.x + s]); __syncthreads(); }
  if (threadIdx.x == 0) A.blk_max[blockIdx.y * 256 + blockIdx.x] = sm[0];
}
__global__ void nll_stage2(NllArgs A) { pdl_wait(); pdl_trigger();
  __shared__ float sm[256]; __shared__ double sd[256]; const int r = blockIdx.x; const float* lg = A.logits + (size_t)r * A.V;
  sm[threadIdx.x] = A.blk_max[r * 256 + threadIdx.x]; __syncthreads();
  for (int s = 128; s; s >>= 1) { if (threadIdx.x < s) sm[threadIdx.x] = fmaxf(sm[threadIdx.x], sm[threadIdx.x + s]); __syncthreads(); }
  const float M2 = sm[0]; double acc = 0.0;
  for (int v = threadIdx.x; v < A.V; v += 256) acc += exp((double)lg[v] - (double)M2);
  sd[threadIdx.x] = acc; __syncthreads();
  for (int s = 128; s; s >>= 1) { if (threadIdx.x < s) sd[threadIdx.x] += sd[threadIdx.x + s]; __syncthreads(); }
  if (threadIdx.x == 0) A.out_nll[r] = (float)(log(sd[0]) + (double)M2 - (double)lg[A.d_target[r]]);
}
__global__ void set_int_kernel(int* p, int v) { pdl_wait(); pdl_trigger(); if (threadIdx.x == 0) *p = v; }

void launch_argmax(const ArgmaxArgs& A, cudaStream_t st) {
  const dim3 grid(256, A.rows), block(256);
  if (A.suppressed) {
    if (A.us) launch_k(argmax_stage1<true, true>, grid, block, 0, st, A);
    else launch_k(argmax_stage1<false, true>, grid, block, 0, st, A);
  } else if (A.us) launch_k(argmax_stage1<true>, grid, block, 0, st, A);
  else launch_k(argmax_stage1<false>, grid, block, 0, st, A);
  if (!A.cnt) launch_k(argmax_stage2, dim3(A.rows), dim3(256), 0, st, A); }
void launch_nll(const NllArgs& A, cudaStream_t st) { launch_k(nll_stage1, dim3(dim3(256, A.rows)), dim3(256), 0, st, A); launch_k(nll_stage2, dim3(A.rows), dim3(256), 0, st, A); }
void launch_topk8(const TopkArgs& A, cudaStream_t st) { launch_k(topk8_stage1, dim3(dim3(256, A.rows)), dim3(256), 0, st, A); if (!A.cnt) launch_k(topk8_stage2, dim3(A.rows), dim3(256), 0, st, A); }
void launch_topk8_stripe_merge(const TopkStripeArgs& A, cudaStream_t st) {
  if (A.suppressed) topk8_stripe_merge_kernel<true><<<dim3(A.rows), dim3(256), 0, st>>>(A);
  else topk8_stripe_merge_kernel<false><<<dim3(A.rows), dim3(256), 0, st>>>(A);
}
void launch_set_int(int* p, int v, cudaStream_t st) { launch_k(set_int_kernel, dim3(1), dim3(32), 0, st, p, v); }
__global__ void set_ints_kernel(SetInts s) { pdl_wait(); pdl_trigger(); const int i = threadIdx.x; if (i < s.n) *s.p[i] = s.src[i] ? *s.src[i] : s.v[i]; }
void launch_set_ints(const SetInts& s, cudaStream_t st) { if (s.n > 0) launch_k(set_ints_kernel, dim3(1), dim3(32), 0, st, s); }
}
