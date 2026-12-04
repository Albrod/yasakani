// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
#include "kvx_codec.cuh"
#include "pdl.cuh"
#include "gpu_caps.hpp"
#include "volta_compat.cuh"
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include "a8_prologue.cuh"
#include "q35.hpp"
#include "kz_common.cuh"
#include "pm_math.cuh"
#include "prefill_mode.hpp"
#if YSKN_KVX_MODE == 3
#include "kvq_fast.cuh"   
#endif
#include <stdexcept>
#include <cstdlib>
#include <algorithm>
namespace yskn {

__device__ __forceinline__ void q35_l2pf(const Q35Pf& f, unsigned part, unsigned np) {
  #pragma unroll
  for (int s = 0; s < 2; ++s) {
    if (!f.p[s] || !f.n[s]) continue;
    const unsigned long long a = (f.n[s] * part / np) & ~15ull, b = (f.n[s] * (part + 1) / np) & ~15ull;
    for (unsigned long long o = a; o < b; o += 65520ull) {
      const unsigned len = (unsigned)(b - o < 65520ull ? b - o : 65520ull);
#if !defined(__HIP_PLATFORM_AMD__) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900)   // cp.async.bulk needs sm_90+
      asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(static_cast<const char*>(f.p[s]) + o), "r"(len) : "memory");
#endif
    }
  }
}
} 
namespace yskn {



__device__ __forceinline__ float bf2f(uint16_t u) { return __uint_as_float((unsigned)u << 16); }
__device__ __forceinline__ uint16_t f2bf(float f) { return yskn_f2bf_rne(f); }
__device__ __forceinline__ float rbf(float f) { return bf2f(f2bf(f)); }

__device__ __forceinline__ size_t q35_kvrow(int stg, int max_ctx, int kvh, int pos, int tok) { return stg ? (size_t)kvh * (size_t)stg + (size_t)tok : (size_t)kvh * (size_t)max_ctx + (size_t)pos; }


__constant__ int q35_pm_on;
__device__ __forceinline__ float q35_rsqrt(float x) { return q35_pm_on ? pm_rsqrt(x) : rsqrtf(x); }
__device__ __forceinline__ float q35_exp(float x) { return q35_pm_on ? pm_expf(x) : expf(x); }



template <int NW>
__device__ __forceinline__ float q35_combine_n(const float* part, int M, int N, int tok, int n) {
  float v[NW];
  #pragma unroll
  for (int w = 0; w < NW; ++w) v[w] = part[((size_t)w * M + tok) * N + n];
  float s = v[0];
  #pragma unroll
  for (int w = 1; w < NW; ++w) s = __fadd_rn(s, v[w]);
  return s;
}
__device__ __forceinline__ float q35_combine(const float* part, int nw, int M, int N, int tok, int n) {
  switch (nw) {
    case 1: return part[(size_t)tok * N + n];
    case 5: return q35_combine_n<5>(part, M, N, tok, n);
    case 10: return q35_combine_n<10>(part, M, N, tok, n);
    case 12: return q35_combine_n<12>(part, M, N, tok, n);
    case 17: return q35_combine_n<17>(part, M, N, tok, n);
    default: break;
  }
  float s = part[(size_t)tok * N + n];
  for (int w = 1; w < nw; ++w) s = __fadd_rn(s, part[((size_t)w * M + tok) * N + n]);     
  return s;
}


__device__ __forceinline__ void q35_inv_h512s(float* buf, float sgn) {   
  __shared__ float fw_tmp[512];
  const float v = fwht512_v(buf[threadIdx.x], buf, fw_tmp);           
  buf[threadIdx.x] = __fmul_rn(__fmul_rn(v, 0.044194173824159216f), sgn);
  __syncthreads();
}
__device__ __forceinline__ void q35_inv_h512(float* buf, const int8_t* signs) { q35_inv_h512s(buf, (float)signs[threadIdx.x]); }

__device__ __forceinline__ float q35_xsm_r(const float* S, float eps) {
  float s = 0.f;
  #pragma unroll
  for (int b = 0; b < Q35_H / 512; ++b) s = __fadd_rn(s, __ldcg(S + b));
  return q35_rsqrt(__fadd_rn(__fdiv_rn(s, (float)Q35_H), eps)); }
__device__ __forceinline__ float q35_xsm_y(const float* part, int N, int tok, int n, float us) { return xsum_y(xsum_combine(part, 0, 0, N, tok, n), us); }


__device__ __forceinline__ long long q35_xsm_ld(const float* part, int mode, int nw, int M, int N, int tok, int n) {
  if (mode == 1 || mode == 3) return (long long)__float_as_uint(__ldcg(part + (size_t)tok * N + n));
  if (mode == 2) {                                                         
    const long long* p = reinterpret_cast<const long long*>(part) + (size_t)tok * N + n; const size_t st = (size_t)M * N;
    long long v[24];
    #pragma unroll
    for (int w = 0; w < 24; ++w) v[w] = w < nw ? __ldcg(p + w * st) : 0ll;
    long long sum = 0;
    #pragma unroll
    for (int w = 0; w < 24; ++w) sum += v[w];
    return sum; }
  return xsum_combine(part, 0, 0, N, tok, n); }
__device__ __forceinline__ float q35_xsm_fin(long long v, int mode, float us) { return mode == 1 ? __uint_as_float((unsigned)v) : xsum_y(v, us); }


__device__ __forceinline__ float2 q35_xsm_row(const float* us, const float* S, float eps, int tok) {
  __shared__ float2 s_xsm;
  if (threadIdx.x == 0) s_xsm = make_float2(us[tok], S ? q35_xsm_r(S + (size_t)tok * Q35_SST, eps) : 0.f);
  __syncthreads();
  return s_xsm; }




__device__ __forceinline__ float q35_silu(float x) {                                                
  return q35_pm_on ? pm_silu(x) : __fdiv_rn(x, __fadd_rn(1.f, expf(-x))); }
__device__ __forceinline__ float q35_sigmoid(float x) { return q35_pm_on ? pm_sigmoid(x) : __fdiv_rn(1.f, __fadd_rn(1.f, expf(-x))); }
__device__ __forceinline__ float q35_softplus(float x) { return q35_pm_on ? pm_softplus(x) : (x > 20.f ? x : log1pf(expf(x))); }   


__global__ void __launch_bounds__(512) q35_res_norm_kernel(Q35ResNormArgs A) {
  __shared__ float buf[512]; __shared__ float s_red[4]; __shared__ unsigned s_amax;
  const int blk = blockIdx.x, tok = blockIdx.y, tid = threadIdx.x, N = A.N, nb = N / 512, n = blk * 512 + tid;
  float* const hr = A.h + (size_t)tok * N;
  float c_tau = 0.f, c_h = 0.f; int8_t c_so = 0;
  if (A.part) { c_tau = A.tau[n]; c_so = A.sg_out[n]; c_h = __ldcg(hr + n); }   
  const uint16_t c_w = A.w[n]; const int8_t c_si = A.sg_in[n];
  pdl_wait();
  const uint16_t* const er = A.emb ? A.emb + (size_t)A.ids[tok] * N : nullptr;
  if (A.part) {
    buf[tid] = __fmul_rn(c_tau, q35_combine(A.part, A.nw, A.M, N, tok, n)); __syncthreads();
    q35_inv_h512s(buf, (float)c_so);
    hr[n] = rbf(__fadd_rn(c_h, rbf(buf[tid])));
    __threadfence(); __syncthreads();
    if (tid == 0) {                                                       
      const unsigned old = atomicAdd(A.cnt + tok, 1u), target = (old / (unsigned)nb + 1u) * (unsigned)nb;
      while ((int)(*reinterpret_cast<volatile unsigned*>(A.cnt + tok) - target) < 0) __nanosleep(40);
      __threadfence();
    }
    __syncthreads();
  } else if (er && !A.keep_h) hr[n] = bf2f(er[n]);
  pdl_trigger();
  auto xval = [&](int i) { return er ? bf2f(er[i]) : __ldcg(hr + i); };
  if (tid < 128) {                                                         
    float acc = 0.f;
    if (N == Q35_H) {                                                      
      float xs[Q35_H / 128];
      #pragma unroll
      for (int j = 0; j < Q35_H / 128; ++j) xs[j] = xval(tid + 128 * j);
      #pragma unroll
      for (int j = 0; j < Q35_H / 128; ++j) acc = __fadd_rn(acc, __fmul_rn(xs[j], xs[j]));
    } else for (int i = tid; i < N; i += 128) { const float x = xval(i); acc = __fadd_rn(acc, __fmul_rn(x, x)); }
    for (int o = 16; o; o >>= 1) acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, o));
    if ((tid & 31) == 0) s_red[tid >> 5] = acc;
  }
  if (tid == 0) s_amax = 0u;
  __syncthreads();
  float tot = 0.f; for (int w = 0; w < 4; ++w) tot = __fadd_rn(tot, s_red[w]);
  const float r = q35_rsqrt(__fadd_rn(__fdiv_rn(tot, (float)N), A.eps));
  const float v = rbf(__fmul_rn(__fmul_rn(xval(n), r), __fadd_rn(1.f, bf2f(c_w))));
  if (A.xn) A.xn[(size_t)tok * N + n] = f2bf(v);
  buf[tid] = __fmul_rn(v, (float)c_si);
  __syncthreads();
  a8_group512_tail(buf, &s_amax, A.qx + (size_t)tok * (A.qx_stride ? A.qx_stride : N) + blk * 512, A.alpha + (size_t)tok * (A.al_stride ? A.al_stride : nb) + blk);
}
void launch_q35_res_norm(const Q35ResNormArgs& A, cudaStream_t st) { launch_k(q35_res_norm_kernel, dim3(A.N / 512, A.M), dim3(512), 0, st, A); }




__global__ void __launch_bounds__(512) q35_res_norm_row_kernel(Q35ResNormArgs A) {
  pdl_wait(); pdl_trigger();
  extern __shared__ float hrow[];
  __shared__ float buf[512]; __shared__ float s_red[4]; __shared__ unsigned s_amax;
  const int tok = blockIdx.x, tid = threadIdx.x, N = A.N, nb = N / 512;
  float* const hr = A.h + (size_t)tok * N;
  if (A.part) {
    for (int b = 0; b < nb; ++b) { const int n = b * 512 + tid; hrow[n] = __fmul_rn(A.tau[n], q35_combine(A.part, A.nw, A.M, N, tok, n)); }
    __syncthreads();
    for (int hh = 1; hh < 512; hh <<= 1) {
      for (int i = tid; i < nb * 256; i += 512) { const int b = i >> 8, k = i & 255, lo = ((k & ~(hh - 1)) << 1) | (k & (hh - 1)); float* x = hrow + b * 512;
        const float a = x[lo], c = x[lo + hh]; x[lo] = a + c; x[lo + hh] = a - c; }
      __syncthreads();
    }
    for (int b = 0; b < nb; ++b) { const int n = b * 512 + tid;
      const float y = __fmul_rn(__fmul_rn(hrow[n], 0.044194173824159216f), (float)A.sg_out[n]);
      const float hn = rbf(__fadd_rn(hr[n], rbf(y))); hr[n] = hn; hrow[n] = hn; }
  } else if (A.emb) {
    const uint16_t* er = A.emb + (size_t)A.ids[tok] * N;
    for (int b = 0; b < nb; ++b) { const int n = b * 512 + tid; const float x = bf2f(er[n]); hrow[n] = x; if (!A.keep_h) hr[n] = x; }
  } else {
    for (int b = 0; b < nb; ++b) { const int n = b * 512 + tid; hrow[n] = hr[n]; }
  }
  __syncthreads();
  if (tid < 128) {
    float acc = 0.f; for (int i = tid; i < N; i += 128) acc = __fadd_rn(acc, __fmul_rn(hrow[i], hrow[i]));
    for (int o = 16; o; o >>= 1) acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, o));
    if ((tid & 31) == 0) s_red[tid >> 5] = acc;
  }
  __syncthreads();
  float tot = 0.f; for (int w = 0; w < 4; ++w) tot = __fadd_rn(tot, s_red[w]);
  const float r = q35_rsqrt(__fadd_rn(__fdiv_rn(tot, (float)N), A.eps));
  int8_t* const qxr = A.qx + (size_t)tok * (A.qx_stride ? A.qx_stride : N); float* const alr = A.alpha + (size_t)tok * (A.al_stride ? A.al_stride : nb);
  for (int g = 0; g < nb; ++g) {
    const int n = g * 512 + tid;
    const float v = rbf(__fmul_rn(__fmul_rn(hrow[n], r), __fadd_rn(1.f, bf2f(A.w[n]))));
    if (A.xn) A.xn[(size_t)tok * N + n] = f2bf(v);
    if (tid == 0) s_amax = 0u;
    buf[tid] = __fmul_rn(v, (float)A.sg_in[n]);
    __syncthreads();
    a8_group512_tail(buf, &s_amax, qxr + g * 512, alr + g);
    __syncthreads();
  }
}
void launch_q35_res_norm_row(const Q35ResNormArgs& A, cudaStream_t st) {
  static std::atomic<uint32_t> attr_mask{0};
  const uint32_t bit = 1u << q35_cur_dev();
  if (!(attr_mask.load(std::memory_order_relaxed) & bit)) {
    cudaFuncSetAttribute(q35_res_norm_row_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, Q35_H * 4);
    attr_mask.fetch_or(bit, std::memory_order_release);
  }
  launch_k(q35_res_norm_row_kernel, dim3(A.M), dim3(512), (size_t)A.N * 4, st, A);
}
__global__ void __launch_bounds__(512) q35_residual_kernel(Q35ResNormArgs A) {
  pdl_wait(); pdl_trigger();
  __shared__ float buf[512];
  const int blk = blockIdx.x, tok = blockIdx.y, tid = threadIdx.x, N = A.N, n = blk * 512 + tid;
  float* const hr = A.h + (size_t)tok * N;
  buf[tid] = __fmul_rn(A.tau[n], q35_combine(A.part, A.nw, A.M, N, tok, n)); __syncthreads();
  q35_inv_h512(buf, A.sg_out + blk * 512);
  hr[n] = rbf(__fadd_rn(hr[n], rbf(buf[tid])));
}
void launch_q35_residual(const Q35ResNormArgs& A, cudaStream_t st) { launch_k(q35_residual_kernel, dim3(A.N / 512, A.M), dim3(512), 0, st, A); }


__device__ __forceinline__ uint4 q35_ab_x(const Q35AbArgs& A, int tok, int idx) { return __ldcg(reinterpret_cast<const uint4*>(A.xn + (size_t)tok * Q35_H) + idx); }














static int q35_pfalt() { static const int v = [] { const char* e = std::getenv("YSKN_Q35_PFALT"); return e && e[0] ? std::atoi(e) : 0; }(); return v; }
constexpr float Q35_K512 = 0.044194173824159216f;
__device__ __forceinline__ void q35_wfwht512(float (&x)[16]) {
  const int lane = threadIdx.x & 31;
  #pragma unroll
  for (int h = 1; h < 32; h <<= 1) {
    #pragma unroll
    for (int i = 0; i < 16; ++i) { const float q = __shfl_xor_sync(0xffffffffu, x[i], h); x[i] = (lane & h) ? (q - x[i]) : (x[i] + q); }
  }
  #pragma unroll
  for (int k = 1; k < 16; k <<= 1) {
    #pragma unroll
    for (int i = 0; i < 16; ++i) if (!(i & k)) { const float a = x[i], b = x[i | k]; x[i] = a + b; x[i | k] = a - b; }
  }
}

__device__ __forceinline__ void q35_wa8_tail(float (&x)[16], int8_t* qx, float* alpha) {
  q35_wfwht512(x);
  const int lane = threadIdx.x & 31; unsigned mx = 0u;
  #pragma unroll
  for (int i = 0; i < 16; ++i) { x[i] = round_f16(__fmul_rn(x[i], Q35_K512)); mx = max(mx, __float_as_uint(fabsf(x[i]))); }
  for (int o = 16; o; o >>= 1) mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  const float al = __fdiv_rn(__uint_as_float(mx), 127.f);
  if (lane == 0) *alpha = al;
  #pragma unroll
  for (int i = 0; i < 16; ++i) { const float r = al > 0.f ? __fdiv_rn(x[i], al) : 0.f; int q = __float2int_rn(r); q = q < -127 ? -127 : (q > 127 ? 127 : q);
                                 qx[lane + 32 * i] = (int8_t)q; }
}
constexpr int Q35_PF_TPW = 4;                                            

__global__ void __launch_bounds__(256) q35_mlp_pf_kernel(Q35MlpArgs A) {
  pdl_wait(); pdl_trigger();
  const int NB = A.F / 512, lane = threadIdx.x & 31, task = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
  const int ntt = (A.M + Q35_PF_TPW - 1) / Q35_PF_TPW; if (task >= NB * ntt) return;
  const int blk = task % NB, t0 = (task / NB) * Q35_PF_TPW;
  float tg[16], tu[16], sg[16], su[16], si[16];
  #pragma unroll
  for (int i = 0; i < 16; ++i) { const int n = blk * 512 + lane + 32 * i;
    tg[i] = A.tau_g[n]; tu[i] = A.tau_u[n]; sg[i] = (float)A.sg_g[n]; su[i] = (float)A.sg_u[n]; si[i] = (float)A.sg_in[n]; }
  for (int tk = t0; tk < min(A.M, t0 + Q35_PF_TPW); ++tk) {
    const float* pg = A.part_g + (size_t)tk * A.F + blk * 512; const float* pu = A.part_u + (size_t)tk * A.F + blk * 512;
    float g[16], u[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) { g[i] = __fmul_rn(__ldcg(pg + lane + 32 * i), tg[i]); u[i] = __fmul_rn(__ldcg(pu + lane + 32 * i), tu[i]); }
    q35_wfwht512(g); q35_wfwht512(u);
    float x[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      const float gv = rbf(__fmul_rn(__fmul_rn(g[i], Q35_K512), sg[i])), uv = rbf(__fmul_rn(__fmul_rn(u[i], Q35_K512), su[i]));
      x[i] = __fmul_rn(rbf(__fmul_rn(rbf(q35_silu(gv)), uv)), si[i]);
    }
    q35_wa8_tail(x, A.qx + (size_t)tk * A.F + blk * 512, A.alpha + (size_t)tk * NB + blk);
  }
}

__global__ void __launch_bounds__(256) q35_mix_pf_kernel(Q35MixArgs A) {
  pdl_wait(); pdl_trigger();
  const int conv = (A.tp == 2) ? (Q35_CONV / 2) : Q35_CONV;
  const int zdim = (A.tp == 2) ? (Q35_Z / 2) : Q35_Z;
  const int nq = A.part_qkv ? (conv / 512) : 0;
  const int nz = A.part_z ? (zdim / 512) : 0;
  const int nb = nq + nz;
  const int lane = threadIdx.x & 31, task = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
  const int ntt = (A.M + Q35_PF_TPW - 1) / Q35_PF_TPW; if (task >= nb * ntt) return;
  const int blk = task % nb, t0 = (task / nb) * Q35_PF_TPW; const bool isq = blk < nq; const int b2 = isq ? blk : blk - nq;
  const float* tau = isq ? A.tau_qkv : A.tau_z; const int8_t* sgv = isq ? A.sg_qkv : A.sg_z;
  float ta[16], sg[16];
  #pragma unroll
  for (int i = 0; i < 16; ++i) { const int n = b2 * 512 + lane + 32 * i; ta[i] = tau[n]; sg[i] = (float)sgv[n]; }
  const int N = isq ? conv : zdim;
  for (int tk = t0; tk < min(A.M, t0 + Q35_PF_TPW); ++tk) {
    const float* p = (isq ? A.part_qkv : A.part_z) + (size_t)tk * N + b2 * 512;
    float x[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) x[i] = __fmul_rn(__ldcg(p + lane + 32 * i), ta[i]);
    q35_wfwht512(x);
    #pragma unroll
    for (int i = 0; i < 16; ++i) { const float v = __fmul_rn(__fmul_rn(x[i], Q35_K512), sg[i]); const int n = b2 * 512 + lane + 32 * i;
      if (isq) A.mixed[(size_t)tk * conv + n] = f2bf(v); else A.z[(size_t)tk * zdim + n] = rbf(v); }
  }
}

__global__ void __launch_bounds__(256) q35_res_norm_pf_kernel(Q35XsmResArgs A) {
  pdl_wait(); pdl_trigger();
  constexpr int NB = Q35_H / 512;
  const int lane = threadIdx.x & 31, task = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
  const int ntt = (A.M + Q35_PF_TPW - 1) / Q35_PF_TPW; if (task >= NB * ntt) return;
  const int blk = task % NB, t0 = (task / NB) * Q35_PF_TPW;
  float ta[16], so[16], w1[16], si[16];
  #pragma unroll
  for (int i = 0; i < 16; ++i) { const int n = blk * 512 + lane + 32 * i;
    ta[i] = A.part ? A.tau[n] : 0.f; so[i] = A.part ? (float)A.sg_out[n] : 0.f; w1[i] = __fadd_rn(1.f, bf2f(A.w[n])); si[i] = (float)A.sg_in[n]; }
  for (int tk = t0; tk < min(A.M, t0 + Q35_PF_TPW); ++tk) {
    float* const hr = A.h + (size_t)tk * Q35_H + blk * 512;
    float hn[16];
    if (A.part) {
      const float* p = A.part + (size_t)tk * Q35_H + blk * 512;
      float x[16];
      #pragma unroll
      for (int i = 0; i < 16; ++i) x[i] = __fmul_rn(__ldcg(p + lane + 32 * i), ta[i]);
      q35_wfwht512(x);
      #pragma unroll
      for (int i = 0; i < 16; ++i) hn[i] = rbf(__fadd_rn(__ldcg(hr + lane + 32 * i), rbf(__fmul_rn(__fmul_rn(x[i], Q35_K512), so[i]))));
    } else {
      const uint16_t* e = A.emb + (size_t)A.ids[tk] * Q35_H + blk * 512;
      #pragma unroll
      for (int i = 0; i < 16; ++i) hn[i] = bf2f(e[lane + 32 * i]);
    }
    #pragma unroll
    for (int i = 0; i < 16; ++i) hr[lane + 32 * i] = hn[i];
    float acc[4];                                                          
    #pragma unroll
    for (int w = 0; w < 4; ++w) { float a = 0.f;
      #pragma unroll
      for (int j = 0; j < 4; ++j) a = __fadd_rn(a, __fmul_rn(hn[w + 4 * j], hn[w + 4 * j]));
      acc[w] = a; }
    #pragma unroll
    for (int w = 0; w < 4; ++w) for (int o = 16; o; o >>= 1) acc[w] = __fadd_rn(acc[w], __shfl_xor_sync(0xffffffffu, acc[w], o));
    if (lane == 0) { float sb = 0.f;
      #pragma unroll
      for (int w = 0; w < 4; ++w) sb = __fadd_rn(sb, acc[w]);
      A.S[(size_t)tk * Q35_SST + blk] = sb; }
    float x[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) { const float u = __fmul_rn(hn[i], w1[i]);
      if (A.xu) A.xu[(size_t)tk * Q35_H + blk * 512 + lane + 32 * i] = f2bf(u);
      x[i] = __fmul_rn(u, si[i]); }
    q35_wa8_tail(x, A.qx + (size_t)tk * Q35_H + blk * 512, A.alpha + (size_t)tk * NB + blk);
  }
}

__global__ void __launch_bounds__(256) q35_gdn_out_pf_kernel(Q35GdnOutArgs A) {
  pdl_wait(); pdl_trigger();
  const int zdim = (A.tp == 2) ? (Q35_Z / 2) : Q35_Z;
  const int NB = zdim / 512;
  const int lane = threadIdx.x & 31, task = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
  const int ntt = (A.M + Q35_PF_TPW - 1) / Q35_PF_TPW; if (task >= NB * ntt) return;
  const int blk = task % NB, t0 = (task / NB) * Q35_PF_TPW;
  float gw[16], si[16];
  #pragma unroll
  for (int i = 0; i < 16; ++i) { const int e = blk * 512 + lane + 32 * i; gw[i] = bf2f(A.gw[e & (Q35_GD - 1)]); si[i] = (float)A.sg_in[e]; }
  for (int tk = t0; tk < min(A.M, t0 + Q35_PF_TPW); ++tk) {
    const float* cr = A.core + (size_t)tk * zdim + blk * 512; const float* zr = A.z + (size_t)tk * zdim + blk * 512;
    float c[16], ss[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) { c[i] = cr[lane + 32 * i]; ss[i] = __fmul_rn(c[i], c[i]); }
    #pragma unroll
    for (int i = 0; i < 16; ++i) for (int o = 16; o; o >>= 1) ss[i] = __fadd_rn(ss[i], __shfl_xor_sync(0xffffffffu, ss[i], o));
    float r[4];
    #pragma unroll
    for (int hh = 0; hh < 4; ++hh) { const float tot = __fadd_rn(__fadd_rn(__fadd_rn(ss[4 * hh], ss[4 * hh + 1]), ss[4 * hh + 2]), ss[4 * hh + 3]);
      r[hh] = q35_rsqrt(__fadd_rn(__fdiv_rn(tot, (float)Q35_GD), A.eps)); }
    float x[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) { const float n2 = rbf(__fmul_rn(gw[i], rbf(__fmul_rn(c[i], r[i >> 2]))));
      const float out = rbf(__fmul_rn(n2, q35_silu(zr[lane + 32 * i]))); x[i] = __fmul_rn(out, si[i]); }
    q35_wa8_tail(x, A.qx + (size_t)tk * zdim + blk * 512, A.alpha + (size_t)tk * NB + blk);
  }
}

template <int R> __global__ void __launch_bounds__(128) q35_ab_pf_kernel(Q35AbArgs A) {
  __shared__ float s_red[16][R][4], s_rq[16];
  const int gv = (A.tp == 2) ? (Q35_GV / 2) : Q35_GV;
  const int ab_dim = 2 * gv;
  const int r0 = blockIdx.x * R, tid = threadIdx.x, t0 = blockIdx.y * 16, nt = min(16, A.M - t0);
  uint4 wv[R][5];
  #pragma unroll
  for (int i = 0; i < R; ++i) { const int r = r0 + i; const uint16_t* w = r < gv ? A.wb + (size_t)r * Q35_H : A.wa + (size_t)(r - gv) * Q35_H;
    #pragma unroll
    for (int j = 0; j < 5; ++j) wv[i][j] = __ldg(reinterpret_cast<const uint4*>(w) + tid + 128 * j); }
  pdl_wait(); pdl_trigger();
  if (A.S && tid < nt) s_rq[tid] = q35_xsm_r(A.S + (size_t)(t0 + tid) * Q35_SST, A.eps);
  uint4 xv[5];
  #pragma unroll
  for (int j = 0; j < 5; ++j) xv[j] = q35_ab_x(A, t0, tid + 128 * j);
  for (int u = 0; u < nt; ++u) {
    uint4 xn[5];
    if (u + 1 < nt) {
      #pragma unroll
      for (int j = 0; j < 5; ++j) xn[j] = q35_ab_x(A, t0 + u + 1, tid + 128 * j);
    }
    float acc[R];
    #pragma unroll
    for (int i = 0; i < R; ++i) acc[i] = 0.f;
    #pragma unroll
    for (int j = 0; j < 5; ++j) {
      const unsigned xa[4] = {xv[j].x, xv[j].y, xv[j].z, xv[j].w};
      #pragma unroll
      for (int i = 0; i < R; ++i) {
        const unsigned wa[4] = {wv[i][j].x, wv[i][j].y, wv[i][j].z, wv[i][j].w};
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
          acc[i] = __fadd_rn(acc[i], __fmul_rn(__uint_as_float(wa[e] << 16), __uint_as_float(xa[e] << 16)));
          acc[i] = __fadd_rn(acc[i], __fmul_rn(__uint_as_float(wa[e] & 0xffff0000u), __uint_as_float(xa[e] & 0xffff0000u)));
        }
      }
    }
    #pragma unroll
    for (int i = 0; i < R; ++i) { for (int o = 16; o; o >>= 1) acc[i] = __fadd_rn(acc[i], __shfl_xor_sync(0xffffffffu, acc[i], o));
                                  if ((tid & 31) == 0) s_red[u][i][tid >> 5] = acc[i]; }
    if (u + 1 < nt) {
      #pragma unroll
      for (int j = 0; j < 5; ++j) xv[j] = xn[j];
    }
  }
  __syncthreads();
  for (int idx = tid; idx < nt * R; idx += 128) { const int u = idx / R, i = idx % R;
    const float sum = __fadd_rn(__fadd_rn(__fadd_rn(s_red[u][i][0], s_red[u][i][1]), s_red[u][i][2]), s_red[u][i][3]);
    A.ab[(size_t)(t0 + u) * ab_dim + r0 + i] = rbf(A.S ? __fmul_rn(sum, s_rq[u]) : sum); }
}



constexpr int Q35_ST_TS = 16, Q35_ST_KQ = 4 * 36;                                      
__global__ void __launch_bounds__(128) q35_state_pf_kernel(Q35StateArgs A) {
  __shared__ __align__(16) float sk[2][Q35_ST_TS][Q35_ST_KQ], sq[2][Q35_ST_TS][Q35_ST_KQ], sv[2][Q35_ST_TS][32], seg[2][Q35_ST_TS], sbt[2][Q35_ST_TS];
  const int gk = (A.tp == 2) ? (Q35_GK / 2) : Q35_GK;
  const int gv = (A.tp == 2) ? (Q35_GV / 2) : Q35_GV;
  const int conv = (A.tp == 2) ? (Q35_CONV / 2) : Q35_CONV;
  const int h = blockIdx.x, tid = threadIdx.x, lane = tid & 31, w = tid & 3, jj = tid >> 2, j = blockIdx.y * 32 + jj, kh = h / (Q35_GV / Q35_GK);
  float* const Sp = A.S + (size_t)h * Q35_GD * Q35_GD;
  float s[32];
  #pragma unroll
  for (int r = 0; r < 32; ++r) s[r] = __ldcg(Sp + (size_t)(w * 32 + r) * Q35_GD + j);
  pdl_wait(); pdl_trigger();
  if (A.n_commit > 0) {                                                    
    const int gt = (blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x + tid;
    if (gt < conv) { const int n = A.n_commit; uint16_t o[3], nw[3];
      #pragma unroll
      for (int k = 0; k < 3; ++k) o[k] = A.hist[(size_t)k * conv + gt];
      #pragma unroll
      for (int k = 0; k < 3; ++k) { const int r = n - 3 + k; nw[k] = r >= 0 ? A.mixed[(size_t)r * conv + gt] : o[3 + r]; }
      #pragma unroll
      for (int k = 0; k < 3; ++k) A.hist[(size_t)k * conv + gt] = nw[k]; }
  }
  
  
  auto stage = [&](int t0, int b) {
    const int nr = min(Q35_ST_TS, A.M - t0);
    for (int c = tid; c < nr * 32; c += 128) {                            
      const int rr = c >> 5, ch = c & 31, qw = ch >> 3, off = (ch & 7) * 4;
      const size_t src = ((size_t)(t0 + rr) * gk + kh) * Q35_GD + qw * 32 + off;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
      const unsigned dk = (unsigned)__cvta_generic_to_shared(&sk[b][rr][qw * 36 + off]), dq = (unsigned)__cvta_generic_to_shared(&sq[b][rr][qw * 36 + off]);
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dk), "l"(A.k + src) : "memory");
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dq), "l"(A.q + src) : "memory");
#else
      *reinterpret_cast<float4*>(&sk[b][rr][qw * 36 + off]) = __ldg(reinterpret_cast<const float4*>(A.k + src));
      *reinterpret_cast<float4*>(&sq[b][rr][qw * 36 + off]) = __ldg(reinterpret_cast<const float4*>(A.q + src));
#endif
    }
    for (int c = tid; c < nr * 8; c += 128) {                             
      const int rr = c >> 3, ch = c & 7;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
      const unsigned dv = (unsigned)__cvta_generic_to_shared(&sv[b][rr][ch * 4]);
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dv), "l"(A.v + ((size_t)(t0 + rr) * gv + h) * Q35_GD + blockIdx.y * 32 + ch * 4) : "memory");
#else
      *reinterpret_cast<float4*>(&sv[b][rr][ch * 4]) = __ldg(reinterpret_cast<const float4*>(A.v + ((size_t)(t0 + rr) * gv + h) * Q35_GD + blockIdx.y * 32 + ch * 4));
#endif
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
    if (tid < nr) { seg[b][tid] = q35_exp(A.g[(size_t)(t0 + tid) * gv + h]); sbt[b][tid] = A.beta[(size_t)(t0 + tid) * gv + h]; }
  };
  const int base = lane & ~3;
  if (A.M > 0) stage(0, 0);
  for (int t0 = 0, b = 0; t0 < A.M; t0 += Q35_ST_TS, b ^= 1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
    __syncthreads();                                                       
    if (t0 + Q35_ST_TS < A.M) stage(t0 + Q35_ST_TS, b ^ 1);
    const int nr = min(Q35_ST_TS, A.M - t0);
    for (int u = 0; u < nr; ++u) {
      const int t = t0 + u;
      const float eg = seg[b][u], bt = sbt[b][u], vj = sv[b][u][jj];
      const float* const kr = &sk[b][u][w * 36]; const float* const qr = &sq[b][u][w * 36];
      float kv = 0.f;
      #pragma unroll
      for (int r = 0; r < 32; ++r) { s[r] = __fmul_rn(s[r], eg); kv = __fadd_rn(kv, __fmul_rn(s[r], kr[r])); }
      const float k0 = __shfl_sync(0xffffffffu, kv, base), k1 = __shfl_sync(0xffffffffu, kv, base + 1);
      const float k2 = __shfl_sync(0xffffffffu, kv, base + 2), k3 = __shfl_sync(0xffffffffu, kv, base + 3);
      const float d = __fmul_rn(__fsub_rn(vj, __fadd_rn(__fadd_rn(__fadd_rn(k0, k1), k2), k3)), bt);
      float o = 0.f;
      #pragma unroll
      for (int r = 0; r < 32; ++r) { s[r] = __fadd_rn(s[r], __fmul_rn(kr[r], d)); o = __fadd_rn(o, __fmul_rn(s[r], qr[r])); }
      const float o0 = __shfl_sync(0xffffffffu, o, base), o1 = __shfl_sync(0xffffffffu, o, base + 1);
      const float o2 = __shfl_sync(0xffffffffu, o, base + 2), o3 = __shfl_sync(0xffffffffu, o, base + 3);
      if (w == 0) A.core[((size_t)t * gv + h) * Q35_GD + j] = rbf(__fadd_rn(__fadd_rn(__fadd_rn(o0, o1), o2), o3));
      if (t + 1 == A.n_commit) {
        #pragma unroll
        for (int r = 0; r < 32; ++r) Sp[(size_t)(w * 32 + r) * Q35_GD + j] = s[r];
      }
    }
  }
}





#if defined(__HIP_PLATFORM_AMD__)
constexpr int Q35_NB_TS = 16, Q35_NB_KQ = 4 * 36;   // AMD: 64 KiB of LDS per workgroup (80,256 -> 53,504 B); per-token math unchanged
#else
constexpr int Q35_NB_TS = 24, Q35_NB_KQ = 4 * 36;
#endif
constexpr size_t Q35_NB_SMEM = sizeof(float) * (2 * Q35_NB_TS * Q35_NB_KQ * 2 + 2 * Q35_NB_TS * 128 + 4 * Q35_NB_TS);
__global__ void __launch_bounds__(512, 1) q35_state_nb_kernel(Q35StateArgs A) {
  constexpr int TS = Q35_NB_TS, KQ = Q35_NB_KQ;
  extern __shared__ __align__(16) float sm_nb[];
  float* const sk = sm_nb;                                                 
  float* const sq = sk + 2 * TS * KQ;                                      
  float* const sv = sq + 2 * TS * KQ;                                      
  float* const seg = sv + 2 * TS * 128;                                    
  float* const sbt = seg + 2 * TS;                                         
  const int gk = (A.tp == 2) ? (Q35_GK / 2) : Q35_GK;
  const int gv = (A.tp == 2) ? (Q35_GV / 2) : Q35_GV;
  const int conv = (A.tp == 2) ? (Q35_CONV / 2) : Q35_CONV;
  const int h = blockIdx.x, tid = threadIdx.x, lane = tid & 31, w = tid & 3, j = tid >> 2, kh = h / (Q35_GV / Q35_GK);
  float* const Sp = A.S + (size_t)h * Q35_GD * Q35_GD;
  float s[32];
  #pragma unroll
  for (int r = 0; r < 32; ++r) s[r] = __ldcg(Sp + (size_t)(w * 32 + r) * Q35_GD + j);
  if (A.n_commit > 0 && A.hist) {                                          
    const int gt = blockIdx.x * blockDim.x + tid;
    if (gt < conv) { const int n = A.n_commit; uint16_t o[3], nw[3];
      #pragma unroll
      for (int k = 0; k < 3; ++k) o[k] = A.hist[(size_t)k * conv + gt];
      #pragma unroll
      for (int k = 0; k < 3; ++k) { const int r = n - 3 + k; nw[k] = r >= 0 ? A.mixed[(size_t)r * conv + gt] : o[3 + r]; }
      #pragma unroll
      for (int k = 0; k < 3; ++k) A.hist[(size_t)k * conv + gt] = nw[k]; }
  }
  auto stage = [&](int t0, int b) {
    const int nr = min(TS, A.M - t0);
    for (int c = tid; c < nr * 32; c += 512) {                            
      const int rr = c >> 5, ch = c & 31, qw = ch >> 3, off = (ch & 7) * 4;
      const size_t src = ((size_t)(t0 + rr) * gk + kh) * Q35_GD + qw * 32 + off;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
      const unsigned dk = (unsigned)__cvta_generic_to_shared(sk + ((size_t)b * TS + rr) * KQ + qw * 36 + off);
      const unsigned dq = (unsigned)__cvta_generic_to_shared(sq + ((size_t)b * TS + rr) * KQ + qw * 36 + off);
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dk), "l"(A.k + src) : "memory");
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dq), "l"(A.q + src) : "memory");
#else
      *reinterpret_cast<float4*>(sk + ((size_t)b * TS + rr) * KQ + qw * 36 + off) = __ldg(reinterpret_cast<const float4*>(A.k + src));
      *reinterpret_cast<float4*>(sq + ((size_t)b * TS + rr) * KQ + qw * 36 + off) = __ldg(reinterpret_cast<const float4*>(A.q + src));
#endif
    }
    for (int c = tid; c < nr * 32; c += 512) {                            
      const int rr = c >> 5, ch = c & 31;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
      const unsigned dv = (unsigned)__cvta_generic_to_shared(sv + ((size_t)b * TS + rr) * 128 + ch * 4);
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dv), "l"(A.v + ((size_t)(t0 + rr) * gv + h) * Q35_GD + ch * 4) : "memory");
#else
      *reinterpret_cast<float4*>(sv + ((size_t)b * TS + rr) * 128 + ch * 4) = __ldg(reinterpret_cast<const float4*>(A.v + ((size_t)(t0 + rr) * gv + h) * Q35_GD + ch * 4));
#endif
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
    if (tid < nr) { seg[b * TS + tid] = q35_exp(A.g[(size_t)(t0 + tid) * gv + h]); sbt[b * TS + tid] = A.beta[(size_t)(t0 + tid) * gv + h]; }
  };
  const int base = lane & ~3;
  if (A.M > 0) stage(0, 0);
  for (int t0 = 0, b = 0; t0 < A.M; t0 += TS, b ^= 1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
    __syncthreads();
    if (t0 + TS < A.M) stage(t0 + TS, b ^ 1);
    const int nr = min(TS, A.M - t0);
    for (int u = 0; u < nr; ++u) {
      const int t = t0 + u;
      const float eg = seg[b * TS + u], bt = sbt[b * TS + u], vj = sv[((size_t)b * TS + u) * 128 + j];
      const float* const kr = sk + ((size_t)b * TS + u) * KQ + w * 36; const float* const qr = sq + ((size_t)b * TS + u) * KQ + w * 36;
      float kv = 0.f;
      #pragma unroll
      for (int r = 0; r < 32; ++r) { s[r] = __fmul_rn(s[r], eg); kv = __fadd_rn(kv, __fmul_rn(s[r], kr[r])); }
      const float k0 = __shfl_sync(0xffffffffu, kv, base), k1 = __shfl_sync(0xffffffffu, kv, base + 1);
      const float k2 = __shfl_sync(0xffffffffu, kv, base + 2), k3 = __shfl_sync(0xffffffffu, kv, base + 3);
      const float d = __fmul_rn(__fsub_rn(vj, __fadd_rn(__fadd_rn(__fadd_rn(k0, k1), k2), k3)), bt);
      float o = 0.f;
      #pragma unroll
      for (int r = 0; r < 32; ++r) { s[r] = __fadd_rn(s[r], __fmul_rn(kr[r], d)); o = __fadd_rn(o, __fmul_rn(s[r], qr[r])); }
      const float o0 = __shfl_sync(0xffffffffu, o, base), o1 = __shfl_sync(0xffffffffu, o, base + 1);
      const float o2 = __shfl_sync(0xffffffffu, o, base + 2), o3 = __shfl_sync(0xffffffffu, o, base + 3);
      if (w == 0) A.core[((size_t)t * gv + h) * Q35_GD + j] = rbf(__fadd_rn(__fadd_rn(__fadd_rn(o0, o1), o2), o3));
      if (t + 1 == A.n_commit) {
        #pragma unroll
        for (int r = 0; r < 32; ++r) Sp[(size_t)(w * 32 + r) * Q35_GD + j] = s[r];
      }
    }
  }
}
#include "q35_gdn_chunk.cuh"
void launch_q35_state_nb(const Q35StateArgs& A, cudaStream_t st) {
  if (q35_gdn_chunk_try_launch(A, st)) return;
  static std::atomic<uint32_t> attr_mask{0};
  const uint32_t bit = 1u << q35_cur_dev();
  if (!(attr_mask.load(std::memory_order_relaxed) & bit)) {
    cudaFuncSetAttribute(q35_state_nb_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Q35_NB_SMEM);
    attr_mask.fetch_or(bit, std::memory_order_release);
  }
  const int gv = (A.tp == 2) ? (Q35_GV / 2) : Q35_GV;
  q35_state_nb_kernel<<<gv, 512, Q35_NB_SMEM, st>>>(A);
}
static bool q35_pf_launch(int M) { return M > 64 && q35_pfalt() != 0; }




__device__ __forceinline__ uint16_t q35_f2kv16(float x, int fp16) {
  return fp16 ? __half_as_ushort(__float2half_rn(x)) : f2bf(x);
}
__global__ void __launch_bounds__(256) q35_attn_post_pf_kernel(Q35AttnPostArgs A) {
  pdl_wait(); pdl_trigger();
  const int nh = (A.tp == 2) ? (Q35_NH / 2) : Q35_NH;
  const int kvh_n = (A.tp == 2) ? (Q35_KVH / 2) : Q35_KVH;
  const int kvb = kvh_n / 2;
  const int NB = nh + 2 * kvb;
  const int lane = threadIdx.x & 31, task = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
  const int ntt = (A.M + Q35_PF_TPW - 1) / Q35_PF_TPW; if (task >= NB * ntt) return;
  const int blk = task % NB, t0 = (task / NB) * Q35_PF_TPW;
  const float* part; const float* tau; const int8_t* sgp; int N, nb0;
  if (blk < nh) { part = A.part_q; tau = A.tau_q; N = 2 * nh * Q35_HD; nb0 = blk * 512; sgp = A.sg_q + blk * 512; }
  else if (blk < nh + kvb) { part = A.part_k; tau = A.tau_k; N = kvh_n * Q35_HD; nb0 = (blk - nh) * 512; sgp = A.sg_k + (blk - nh) * 512; }
  else { part = A.part_v; tau = A.tau_v; N = kvh_n * Q35_HD; nb0 = (blk - nh - kvb) * 512; sgp = A.sg_v + (blk - nh - kvb) * 512; }
  const bool isv = blk >= nh + kvb, isq = blk < nh;
  float ta[16], sg[16], w1[16];
  #pragma unroll
  for (int i = 0; i < 16; ++i) { const int p = lane + 32 * i, d = p & (Q35_HD - 1);
    ta[i] = tau[nb0 + p]; sg[i] = (float)sgp[p]; w1[i] = isv ? 0.f : __fadd_rn(1.f, bf2f((isq ? A.qn_w : A.kn_w)[d])); }
  for (int tk = t0; tk < min(A.M, t0 + Q35_PF_TPW); ++tk) {
    const int pos = *A.d_pos + tk;
    const float* pr = part + (size_t)tk * N + nb0;
    float y[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) y[i] = __fmul_rn(__ldcg(pr + lane + 32 * i), ta[i]);
    q35_wfwht512(y);
    #pragma unroll
    for (int i = 0; i < 16; ++i) y[i] = rbf(__fmul_rn(__fmul_rn(y[i], Q35_K512), sg[i]));
    auto kv8 = [&](const float (&x)[16], int8_t* q8, float* qs, int kvb0, uint16_t* kv16, int stg) {
      if (!q8) {
        #pragma unroll
        for(int i=0;i<16;++i) kv16[((size_t)(kvb0+(i>>3))*A.max_ctx+pos)*Q35_HD+lane+32*(i&7)]=q35_f2kv16(x[i],A.kv_fp16);
        return;
      }   
      #pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        unsigned m = 0u;
        #pragma unroll
        for (int i = 8 * hf; i < 8 * hf + 8; ++i) m = max(m, __float_as_uint(fabsf(x[i])));
        for (int o = 16; o; o >>= 1) m = max(m, __shfl_xor_sync(0xffffffffu, m, o));
        const float sc = __fdiv_rn(__uint_as_float(m), 127.f);
        const size_t row = q35_kvrow(stg, A.max_ctx, kvb0 + hf, pos, tk);
        #pragma unroll
        for (int i = 8 * hf; i < 8 * hf + 8; ++i) { int q = sc > 0.f ? __float2int_rn(__fdiv_rn(x[i], sc)) : 0; q = q < -127 ? -127 : (q > 127 ? 127 : q);
                                                    q8[row * Q35_HD + lane + 32 * (i & 7)] = (int8_t)q; }
        if (lane == 0) qs[row] = sc;
      }
    };
    if (isv) {
#if YSKN_KVX_ROT
      kvx_rotate_warp16(y);
#endif
      kv8(y, A.v8, A.vs, (blk - nh - kvb) * 2, A.vc, A.vstg); continue; }
    if (isq) {
      #pragma unroll
      for (int i = 8; i < 16; ++i) A.gate16[((size_t)tk * nh + blk) * Q35_HD + lane + 32 * (i - 8)] = f2bf(y[i]);
    }
    float t[16];                                                           
    #pragma unroll
    for (int i = 0; i < 16; ++i) { t[i] = __fmul_rn(y[i], y[i]); for (int o = 16; o; o >>= 1) t[i] = __fadd_rn(t[i], __shfl_xor_sync(0xffffffffu, t[i], o)); }
    float r[2];
    #pragma unroll
    for (int hf = 0; hf < 2; ++hf) { float tot = 0.f;
      #pragma unroll
      for (int w = 0; w < 8; ++w) tot = __fadd_rn(tot, t[8 * hf + w]);
      r[hf] = q35_rsqrt(__fadd_rn(__fdiv_rn(tot, (float)Q35_HD), A.eps)); }
    float xn[16], out[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) xn[i] = rbf(__fmul_rn(__fmul_rn(y[i], r[i >> 3]), w1[i]));
    const float2 cs = A.rope[(size_t)pos * (Q35_RD / 2) + lane];           
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      if ((i & 7) == 0) out[i] = rbf(__fadd_rn(rbf(__fmul_rn(xn[i], cs.x)), rbf(__fmul_rn(-xn[i + 1], cs.y))));
      else if ((i & 7) == 1) out[i] = rbf(__fadd_rn(rbf(__fmul_rn(xn[i], cs.x)), rbf(__fmul_rn(xn[i - 1], cs.y))));
      else out[i] = xn[i];
    }
#if YSKN_KVX_ROT
    kvx_rotate_warp16(out);
#endif
    if (isq) {
      #pragma unroll
      for (int i = 0; i < 8; ++i) A.q16[((size_t)tk * nh + blk) * Q35_HD + lane + 32 * i] = f2bf(out[i]);
    } else kv8(out, A.k8, A.ks, (blk - nh) * 2, A.kc, A.kstg);
  }
}



constexpr int Q35_CONV_TPW = 16;
__global__ void __launch_bounds__(256) q35_conv_pf_kernel(Q35ConvArgs A) {
  pdl_wait(); pdl_trigger();
  const int gk = (A.tp == 2) ? (Q35_GK / 2) : Q35_GK;
  const int gv = (A.tp == 2) ? (Q35_GV / 2) : Q35_GV;
  const int conv = (A.tp == 2) ? (Q35_CONV / 2) : Q35_CONV;
  const int ab_dim = 2 * gv;
  const int NS = 2 * gk + gv;
  const int lane = threadIdx.x & 31, task = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
  const int ntt = (A.M + Q35_CONV_TPW - 1) / Q35_CONV_TPW; if (task >= NS * ntt) return;
  const int slot = task % NS, t0 = (task / NS) * Q35_CONV_TPW;
  const int kind = slot < gk ? 0 : (slot < 2 * gk ? 1 : 2), head = kind == 0 ? slot : (kind == 1 ? slot - gk : slot - 2 * gk);
  const int cb = (kind == 0 ? 0 : (kind == 1 ? gk * Q35_GD : 2 * gk * Q35_GD)) + head * Q35_GD;
  float w0[4], w1[4], w2[4], w3[4], win[3][4];
  #pragma unroll
  for (int i = 0; i < 4; ++i) { const int c = cb + lane + 32 * i;
    w0[i] = bf2f(A.conv_w[c * 4]); w1[i] = bf2f(A.conv_w[c * 4 + 1]); w2[i] = bf2f(A.conv_w[c * 4 + 2]); w3[i] = bf2f(A.conv_w[c * 4 + 3]);
    #pragma unroll
    for (int k = 0; k < 3; ++k) { const int r = t0 - 3 + k;                
      win[k][i] = r >= 0 ? bf2f(A.mixed[(size_t)r * conv + c]) : bf2f(__ldcg(A.hist + (size_t)(r + 3) * conv + c)); } }
  float c_dt = 0.f, c_al = 0.f;
  if (kind == 2) { c_dt = bf2f(A.dt_bias[head]); c_al = bf2f(A.A_log[head]); }
  for (int t = t0; t < min(A.M, t0 + Q35_CONV_TPW); ++t) {
    float act[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) { const int c = cb + lane + 32 * i;
      const float x = bf2f(A.mixed[(size_t)t * conv + c]);
      const float acc = __fadd_rn(__fadd_rn(__fadd_rn(__fmul_rn(w0[i], win[0][i]), __fmul_rn(w1[i], win[1][i])), __fmul_rn(w2[i], win[2][i])), __fmul_rn(w3[i], x));
      act[i] = rbf(q35_silu(rbf(acc)));
      win[0][i] = win[1][i]; win[1][i] = win[2][i]; win[2][i] = x; }
    if (kind == 2) {
      #pragma unroll
      for (int i = 0; i < 4; ++i) A.v[((size_t)t * gv + head) * Q35_GD + lane + 32 * i] = act[i];
      if (lane == 0) {
        const float b = A.ab[(size_t)t * ab_dim + head], a = A.ab[(size_t)t * ab_dim + gv + head];
        A.beta[(size_t)t * gv + head] = rbf(q35_sigmoid(b));
        const float sp_in = __fadd_rn(a, c_dt);
        A.g[(size_t)t * gv + head] = __fmul_rn(-q35_exp(c_al), q35_softplus(sp_in));
      }
    } else {
      float ss[4];
      #pragma unroll
      for (int i = 0; i < 4; ++i) { ss[i] = __fmul_rn(act[i], act[i]); for (int o = 16; o; o >>= 1) ss[i] = __fadd_rn(ss[i], __shfl_xor_sync(0xffffffffu, ss[i], o)); }
      const float tot = __fadd_rn(__fadd_rn(__fadd_rn(ss[0], ss[1]), ss[2]), ss[3]);
      const float rn = q35_rsqrt(__fadd_rn(tot, 1e-6f));
      #pragma unroll
      for (int i = 0; i < 4; ++i) { const float y = __fmul_rn(act[i], rn);
        if (kind == 0) A.q[((size_t)t * gk + head) * Q35_GD + lane + 32 * i] = __fmul_rn(y, 0.08838834764831845f);
        else A.k[((size_t)t * gk + head) * Q35_GD + lane + 32 * i] = y; }
    }
  }
}




__global__ void __launch_bounds__(128) q35_ab_kernel(Q35AbArgs A) {
  __shared__ float s_red[32][4];
  const int gv = (A.tp == 2) ? (Q35_GV / 2) : Q35_GV;
  const int ab_dim = 2 * gv;
  const int r = blockIdx.x, tid = threadIdx.x, t0 = blockIdx.y * 32, nt = min(32, A.M - t0);
  const uint16_t* w = r < gv ? A.wb + (size_t)r * Q35_H : A.wa + (size_t)(r - gv) * Q35_H;
  uint4 wv[5];
  #pragma unroll
  for (int j = 0; j < 5; ++j) wv[j] = __ldg(reinterpret_cast<const uint4*>(w) + tid + 128 * j);
  pdl_wait(); pdl_trigger();
  __shared__ float s_rq[32];                                               
  if (A.S && tid < nt) s_rq[tid] = q35_xsm_r(A.S + (size_t)(t0 + tid) * Q35_SST, A.eps);
  for (int u0 = 0; u0 < nt; u0 += 4) {                                   
    uint4 xv[4][5];
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
      if (u0 + q >= nt) break;                                             
      const int tk = t0 + u0 + q;
      #pragma unroll
      for (int j = 0; j < 5; ++j) xv[q][j] = q35_ab_x(A, tk, tid + 128 * j);
    }
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
      if (u0 + q >= nt) break;
      float acc = 0.f;
      #pragma unroll
      for (int j = 0; j < 5; ++j) {
        const unsigned wa[4] = {wv[j].x, wv[j].y, wv[j].z, wv[j].w}, xa[4] = {xv[q][j].x, xv[q][j].y, xv[q][j].z, xv[q][j].w};
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
          acc = __fadd_rn(acc, __fmul_rn(__uint_as_float(wa[e] << 16), __uint_as_float(xa[e] << 16)));
          acc = __fadd_rn(acc, __fmul_rn(__uint_as_float(wa[e] & 0xffff0000u), __uint_as_float(xa[e] & 0xffff0000u)));
        }
      }
      for (int o = 16; o; o >>= 1) acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, o));
      if ((tid & 31) == 0) s_red[u0 + q][tid >> 5] = acc;
    }
  }
  __syncthreads();
  if (tid < nt) { const float sum = __fadd_rn(__fadd_rn(__fadd_rn(s_red[tid][0], s_red[tid][1]), s_red[tid][2]), s_red[tid][3]);
    A.ab[(size_t)(t0 + tid) * ab_dim + r] = rbf(A.S ? __fmul_rn(sum, s_rq[tid]) : sum); }
}
void launch_q35_ab(const Q35AbArgs& A, cudaStream_t st) {
  const int ab_dim = 2 * ((A.tp == 2) ? (Q35_GV / 2) : Q35_GV);
#if defined(__HIP_PLATFORM_AMD__)   // 6 rows spill 75 registers on gfx1201; the sums of a row do not depend on the rows per block
  if (q35_pf_launch(A.M)) { launch_k(q35_ab_pf_kernel<3>, dim3(ab_dim / 3, (A.M + 15) / 16), dim3(128), 0, st, A); return; } launch_k(q35_ab_kernel, dim3(ab_dim, (A.M + 31) / 32), dim3(128), 0, st, A); }
#else
  if (q35_pf_launch(A.M)) { launch_k(q35_ab_pf_kernel<6>, dim3(ab_dim / 6, (A.M + 15) / 16), dim3(128), 0, st, A); return; } launch_k(q35_ab_kernel, dim3(ab_dim, (A.M + 31) / 32), dim3(128), 0, st, A); }
#endif

template <int AR = 32> __device__ __forceinline__ void q35_ab_row1(const Q35AbArgs& A, int r) {
  
  
  
  __shared__ float s_red1[AR][4], s_r1[AR];                               // AR = most rows (64: passes of 33..64 rows)
  const int gv = (A.tp == 2) ? (Q35_GV / 2) : Q35_GV;
  const int ab_dim = 2 * gv;
  const int g = threadIdx.x >> 7, tid = threadIdx.x & 127, nt = A.M;
  const uint16_t* w = r < gv ? A.wb + (size_t)r * Q35_H : A.wa + (size_t)(r - gv) * Q35_H;
  uint4 wv[5];
  #pragma unroll
  for (int j = 0; j < 5; ++j) wv[j] = __ldg(reinterpret_cast<const uint4*>(w) + tid + 128 * j);
  if (A.S && threadIdx.x < nt) s_r1[threadIdx.x] = q35_xsm_r(A.S + (size_t)threadIdx.x * Q35_SST, A.eps);
  for (int t = g; t < nt; t += 4) {
    uint4 xv[5];
    #pragma unroll
    for (int j = 0; j < 5; ++j) xv[j] = q35_ab_x(A, t, tid + 128 * j);
    float acc = 0.f;
    #pragma unroll
    for (int j = 0; j < 5; ++j) {
      const unsigned wa[4] = {wv[j].x, wv[j].y, wv[j].z, wv[j].w}, xa[4] = {xv[j].x, xv[j].y, xv[j].z, xv[j].w};
      #pragma unroll
      for (int e = 0; e < 4; ++e) {
        acc = __fadd_rn(acc, __fmul_rn(__uint_as_float(wa[e] << 16), __uint_as_float(xa[e] << 16)));
        acc = __fadd_rn(acc, __fmul_rn(__uint_as_float(wa[e] & 0xffff0000u), __uint_as_float(xa[e] & 0xffff0000u)));
      }
    }
    for (int o = 16; o; o >>= 1) acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, o));
    if ((tid & 31) == 0) s_red1[t][tid >> 5] = acc;
  }
  __syncthreads();
  if (threadIdx.x < nt) { const int t = threadIdx.x;
    const float sum = __fadd_rn(__fadd_rn(__fadd_rn(s_red1[t][0], s_red1[t][1]), s_red1[t][2]), s_red1[t][3]);
    A.ab[(size_t)t * ab_dim + r] = rbf(A.S ? __fmul_rn(sum, s_r1[t]) : sum); }
}

template <int AR = 32> __global__ void __launch_bounds__(512) q35_mix_kernel(Q35MixArgs A) {
  __shared__ float buf[512];
  
  
  const int conv = (A.tp == 2) ? (Q35_CONV / 2) : Q35_CONV;
  const int zdim = (A.tp == 2) ? (Q35_Z / 2) : Q35_Z;
  const int ab_dim = 2 * ((A.tp == 2) ? (Q35_GV / 2) : Q35_GV);
  const int nq = A.part_qkv ? (conv / 512) : 0;
  const int nz = A.part_z ? (zdim / 512) : 0;
  const int nb = nq + nz;
  const int tid = threadIdx.x, nab = A.with_ab ? ab_dim : 0;                  
  if ((int)blockIdx.x < nab) {                                            
    q35_ab_row1<AR>(A.ab, blockIdx.x);
    return;
  }
  const int blk = (blockIdx.x - nab) % nb, tok = (blockIdx.x - nab) / nb;
  const bool isq = blk < nq;
  const int n = (isq ? blk : blk - nq) * 512 + tid;
  const float c_tau = isq ? A.tau_qkv[n] : A.tau_z[n]; const int8_t c_sg = isq ? A.sg_qkv[n] : A.sg_z[n];
  pdl_wait(); pdl_trigger();
  if (tid == 0 && A.pf.p[0]) q35_l2pf(A.pf, blockIdx.x - nab, gridDim.x - nab);   
  long long acc = 0; float2 nrs = make_float2(0.f, 0.f);                  
  if (A.xsm.us) { acc = q35_xsm_ld(isq ? A.part_qkv : A.part_z, A.xsm.mode, isq ? A.nw_qkv : A.nw_z, A.M, isq ? conv : zdim, tok, n);
                  if (A.xsm.mode != 3) nrs = q35_xsm_row(A.xsm.us, A.xsm.S, A.xsm.eps, tok); }
  if (isq) {
    buf[tid] = A.xsm.us ? (A.xsm.mode == 3 ? __fmul_rn(__uint_as_float((unsigned)acc), c_tau) : __fmul_rn(__fmul_rn(q35_xsm_fin(acc, A.xsm.mode, nrs.x), nrs.y), c_tau))
                        : __fmul_rn(c_tau, q35_combine(A.part_qkv, A.nw_qkv, A.M, conv, tok, n)); __syncthreads();
    q35_inv_h512s(buf, (float)c_sg);
    A.mixed[(size_t)tok * conv + n] = f2bf(buf[tid]);
  } else {
    buf[tid] = A.xsm.us ? (A.xsm.mode == 3 ? __fmul_rn(__uint_as_float((unsigned)acc), c_tau) : __fmul_rn(__fmul_rn(q35_xsm_fin(acc, A.xsm.mode, nrs.x), nrs.y), c_tau))
                        : __fmul_rn(c_tau, q35_combine(A.part_z, A.nw_z, A.M, zdim, tok, n)); __syncthreads();
    q35_inv_h512s(buf, (float)c_sg);
    A.z[(size_t)tok * zdim + n] = rbf(buf[tid]);
  }
}
void launch_q35_mix(const Q35MixArgs& A0, cudaStream_t st) {
  Q35MixArgs A = A0; A.ab.tp = A.tp;
  const int conv = (A.tp == 2) ? (Q35_CONV / 2) : Q35_CONV;
  const int zdim = (A.tp == 2) ? (Q35_Z / 2) : Q35_Z;
  const int ab_dim = 2 * ((A.tp == 2) ? (Q35_GV / 2) : Q35_GV);
  const int nb = (A.part_qkv ? (conv / 512) : 0) + (A.part_z ? (zdim / 512) : 0);
  if (nb == 0 && !A.with_ab) return;
  if (q35_pf_launch(A.M) && A.xsm.us && A.xsm.mode == 3 && !A.with_ab && !A.pf.p[0]) {   
    const int tasks = nb * ((A.M + Q35_PF_TPW - 1) / Q35_PF_TPW); launch_k(q35_mix_pf_kernel, dim3((tasks + 7) / 8), dim3(256), 0, st, A); return; }
  if (A.with_ab && A.M > 64) throw std::runtime_error("launch_q35_mix: fused a / b gates need M <= 64");
  if (A.with_ab && A.M > 32) { launch_k(q35_mix_kernel<64>, dim3(nb * A.M + ab_dim), dim3(512), 0, st, A); return; }   // the same sums per row
  launch_k(q35_mix_kernel<32>, dim3(nb * A.M + (A.with_ab ? ab_dim : 0)), dim3(512), 0, st, A); }


__global__ void __launch_bounds__(128) q35_conv_kernel(Q35ConvArgs A) {
  __shared__ float s_red[4];
  const int gk = (A.tp == 2) ? (Q35_GK / 2) : Q35_GK;
  const int gv = (A.tp == 2) ? (Q35_GV / 2) : Q35_GV;
  const int conv = (A.tp == 2) ? (Q35_CONV / 2) : Q35_CONV;
  const int ab_dim = 2 * gv;
  const int slot = blockIdx.x, t = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int kind = slot < gk ? 0 : (slot < 2 * gk ? 1 : 2);        
  const int head = kind == 0 ? slot : (kind == 1 ? slot - gk : slot - 2 * gk);
  const int c = (kind == 0 ? 0 : (kind == 1 ? gk * Q35_GD : 2 * gk * Q35_GD)) + head * Q35_GD + tid;
  const uint16_t cw0 = A.conv_w[c * 4], cw1 = A.conv_w[c * 4 + 1], cw2 = A.conv_w[c * 4 + 2], cw3 = A.conv_w[c * 4 + 3];
  uint16_t hv[3] = {0, 0, 0};                                              
  #pragma unroll                                                           
  for (int k = 0; k < 3; ++k) if (t - 3 + k < 0) hv[k] = __ldcg(A.hist + (size_t)(t + k) * conv + c);
  uint16_t c_dt = 0, c_al = 0;
  if (kind == 2 && tid == 0) { c_dt = A.dt_bias[head]; c_al = A.A_log[head]; }
  pdl_wait(); pdl_trigger();
  const float w0 = bf2f(cw0), w1 = bf2f(cw1), w2 = bf2f(cw2), w3 = bf2f(cw3);
  auto xin = [&](int r) { return r >= 0 ? bf2f(A.mixed[(size_t)r * conv + c]) : bf2f(hv[r - t + 3]); };   
  const float s1 = xin(t - 3), s2 = xin(t - 2), s3 = xin(t - 1), x = xin(t);
  const float acc = __fadd_rn(__fadd_rn(__fadd_rn(__fmul_rn(w0, s1), __fmul_rn(w1, s2)), __fmul_rn(w2, s3)), __fmul_rn(w3, x));
  const float act = rbf(q35_silu(rbf(acc)));
  if (kind == 2) {
    A.v[((size_t)t * gv + head) * Q35_GD + tid] = act;
    if (tid == 0) {
      const float b = A.ab[(size_t)t * ab_dim + head], a = A.ab[(size_t)t * ab_dim + gv + head];
      A.beta[(size_t)t * gv + head] = rbf(q35_sigmoid(b));
      const float sp_in = __fadd_rn(a, bf2f(c_dt));
      const float sp = q35_softplus(sp_in);                                                
      A.g[(size_t)t * gv + head] = __fmul_rn(-q35_exp(bf2f(c_al)), sp);
    }
  } else {
    float ss = __fmul_rn(act, act);
    for (int o = 16; o; o >>= 1) ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, o));
    if (lane == 0) s_red[warp] = ss;
    __syncthreads();
    const float tot = __fadd_rn(__fadd_rn(__fadd_rn(s_red[0], s_red[1]), s_red[2]), s_red[3]);
    const float y = __fmul_rn(act, q35_rsqrt(__fadd_rn(tot, 1e-6f)));
    if (kind == 0) A.q[((size_t)t * gk + head) * Q35_GD + tid] = __fmul_rn(y, 0.08838834764831845f);
    else A.k[((size_t)t * gk + head) * Q35_GD + tid] = y;
  }
}
void launch_q35_conv(const Q35ConvArgs& A, cudaStream_t st) {
  const int gk = (A.tp == 2) ? (Q35_GK / 2) : Q35_GK;
  const int gv = (A.tp == 2) ? (Q35_GV / 2) : Q35_GV;
  if (q35_pf_launch(A.M)) { const int tasks = (2 * gk + gv) * ((A.M + Q35_CONV_TPW - 1) / Q35_CONV_TPW);   
                            launch_k(q35_conv_pf_kernel, dim3((tasks + 7) / 8), dim3(256), 0, st, A); return; } launch_k(q35_conv_kernel, dim3(2 * gk + gv, A.M), dim3(128), 0, st, A); }



__global__ void __launch_bounds__(128) q35_state_kernel(Q35StateArgs A) {
  
  
  
  __shared__ float sk[2][Q35_GD], sq[2][Q35_GD], skv[2][4][32], so[2][4][32];
  const int gk = (A.tp == 2) ? (Q35_GK / 2) : Q35_GK;
  const int gv = (A.tp == 2) ? (Q35_GV / 2) : Q35_GV;
  const int conv = (A.tp == 2) ? (Q35_CONV / 2) : Q35_CONV;
  const int h = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, j = blockIdx.y * 32 + lane, kh = h / (Q35_GV / Q35_GK);
  float* const Sp = A.S + (size_t)h * Q35_GD * Q35_GD;
  float s[32];                                                             
  #pragma unroll                                                           
  for (int r = 0; r < 32; ++r) s[r] = __ldcg(Sp + (size_t)(warp * 32 + r) * Q35_GD + j);
  pdl_wait(); pdl_trigger();
  if (A.n_commit > 0) {                                                    
    const int gt = (blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x + tid; 
    if (gt < conv) { const int n = A.n_commit; uint16_t o[3], nw[3];
      #pragma unroll
      for (int k = 0; k < 3; ++k) o[k] = A.hist[(size_t)k * conv + gt];
      #pragma unroll
      for (int k = 0; k < 3; ++k) { const int r = n - 3 + k; nw[k] = r >= 0 ? A.mixed[(size_t)r * conv + gt] : o[3 + r]; }
      #pragma unroll
      for (int k = 0; k < 3; ++k) A.hist[(size_t)k * conv + gt] = nw[k]; }
  }
  auto ld = [&](int t, float& k, float& q, float& g, float& b, float& v) {
    k = A.k[((size_t)t * gk + kh) * Q35_GD + tid]; q = A.q[((size_t)t * gk + kh) * Q35_GD + tid];
    g = A.g[(size_t)t * gv + h]; b = A.beta[(size_t)t * gv + h]; v = A.v[((size_t)t * gv + h) * Q35_GD + j]; };
  float nk = 0.f, nq = 0.f, ng = 0.f, nb = 0.f, nv = 0.f;
  if (A.M > 0) ld(0, nk, nq, ng, nb, nv);
  for (int t = 0; t < A.M; ++t) {
    const int pb = t & 1;
    sk[pb][tid] = nk; sq[pb][tid] = nq;
    const float eg = q35_exp(ng), bt = nb, vj = nv;
    if (t + 1 < A.M) ld(t + 1, nk, nq, ng, nb, nv);
    __syncthreads();                                                       
    if (t > 0 && warp == 0) { const int qb = pb ^ 1;
      A.core[((size_t)(t - 1) * gv + h) * Q35_GD + j] = rbf(__fadd_rn(__fadd_rn(__fadd_rn(so[qb][0][lane], so[qb][1][lane]), so[qb][2][lane]), so[qb][3][lane])); }
    float kv = 0.f;
    #pragma unroll
    for (int r = 0; r < 32; ++r) { s[r] = __fmul_rn(s[r], eg); kv = __fadd_rn(kv, __fmul_rn(s[r], sk[pb][warp * 32 + r])); }
    skv[pb][warp][lane] = kv;
    __syncthreads();
    const float d = __fmul_rn(__fsub_rn(vj, __fadd_rn(__fadd_rn(__fadd_rn(skv[pb][0][lane], skv[pb][1][lane]), skv[pb][2][lane]), skv[pb][3][lane])), bt);
    float o = 0.f;
    #pragma unroll
    for (int r = 0; r < 32; ++r) { s[r] = __fadd_rn(s[r], __fmul_rn(sk[pb][warp * 32 + r], d)); o = __fadd_rn(o, __fmul_rn(s[r], sq[pb][warp * 32 + r])); }
    so[pb][warp][lane] = o;
    if (t + 1 == A.n_commit) {
      #pragma unroll
      for (int r = 0; r < 32; ++r) Sp[(size_t)(warp * 32 + r) * Q35_GD + j] = s[r];
    }
  }
  __syncthreads();
  if (A.M > 0 && warp == 0) { const int qb = (A.M - 1) & 1;
    A.core[((size_t)(A.M - 1) * gv + h) * Q35_GD + j] = rbf(__fadd_rn(__fadd_rn(__fadd_rn(so[qb][0][lane], so[qb][1][lane]), so[qb][2][lane]), so[qb][3][lane])); }
}
void launch_q35_state(const Q35StateArgs& A, cudaStream_t st) {
  if (q35_gdn_chunk_try_launch(A, st)) return;
  const int gv = (A.tp == 2) ? (Q35_GV / 2) : Q35_GV;
  if (q35_pf_launch(A.M)) { launch_k(q35_state_pf_kernel, dim3(gv, Q35_GD / 32), dim3(128), 0, st, A); return; } launch_k(q35_state_kernel, dim3(gv, Q35_GD / 32), dim3(128), 0, st, A); }


__global__ void __launch_bounds__(512) q35_gdn_out_kernel(Q35GdnOutArgs A) {
  __shared__ float buf[512], s_red[16]; __shared__ unsigned s_amax;
  const int zdim = (A.tp == 2) ? (Q35_Z / 2) : Q35_Z;
  const int blk = blockIdx.x, tok = blockIdx.y, tid = threadIdx.x, e = blk * 512 + tid, warp = tid >> 5, lane = tid & 31, j = e & (Q35_GD - 1);
  const uint16_t c_gw = A.gw[j]; const int8_t c_si = A.sg_in[e];
  pdl_wait(); pdl_trigger();
  const float c = A.core[(size_t)tok * zdim + e];
  float ss = __fmul_rn(c, c);
  for (int o = 16; o; o >>= 1) ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, o));
  if (lane == 0) s_red[warp] = ss;
  if (tid == 0) s_amax = 0u;
  __syncthreads();
  const int hw = (tid >> 7) * 4;                                           
  const float tot = __fadd_rn(__fadd_rn(__fadd_rn(s_red[hw], s_red[hw + 1]), s_red[hw + 2]), s_red[hw + 3]);
  const float r = q35_rsqrt(__fadd_rn(__fdiv_rn(tot, (float)Q35_GD), A.eps));
  const float n2 = rbf(__fmul_rn(bf2f(c_gw), rbf(__fmul_rn(c, r))));
  const float out = rbf(__fmul_rn(n2, q35_silu(A.z[(size_t)tok * zdim + e])));
  if (A.x_out) A.x_out[(size_t)tok * zdim + e] = f2bf(out);
  buf[tid] = __fmul_rn(out, (float)c_si);
  __syncthreads();
  a8_group512_tail(buf, &s_amax, A.lo ? A.qx + (size_t)blk * 4096 : A.qx + (size_t)tok * zdim + blk * 512, A.alpha + (size_t)tok * (zdim / 512) + blk, A.lo ? tok : -1);
}
void launch_q35_gdn_out(const Q35GdnOutArgs& A, cudaStream_t st) {
  const int zdim = (A.tp == 2) ? (Q35_Z / 2) : Q35_Z;
  if (q35_pf_launch(A.M) && !A.lo && !A.x_out) { const int tasks = (zdim / 512) * ((A.M + Q35_PF_TPW - 1) / Q35_PF_TPW);   
                                     launch_k(q35_gdn_out_pf_kernel, dim3((tasks + 7) / 8), dim3(256), 0, st, A); return; } launch_k(q35_gdn_out_kernel, dim3(zdim / 512, A.M), dim3(512), 0, st, A); }





__device__ __forceinline__ void q35_kv8_store(float x, int8_t* q8, float* qs, size_t row, int d) {
#if YSKN_KVX_MODE != 0
  kvx_store(x,q8,qs,row,d); return;
#endif
  __shared__ unsigned s_mx[16];
  const int tid = threadIdx.x;
  unsigned m = __float_as_uint(fabsf(x));
  for (int o = 16; o; o >>= 1) m = max(m, __shfl_xor_sync(0xffffffffu, m, o));
  if ((tid & 31) == 0) s_mx[tid >> 5] = m;
  __syncthreads();
  const int w0 = (tid >> 8) * 8; unsigned mm = 0u;
  #pragma unroll
  for (int w = 0; w < 8; ++w) mm = max(mm, s_mx[w0 + w]);
  const float sc = __fdiv_rn(__uint_as_float(mm), 127.f);
  int q = sc > 0.f ? __float2int_rn(__fdiv_rn(x, sc)) : 0; q = q < -127 ? -127 : (q > 127 ? 127 : q);
  q8[row * Q35_HD + d] = (int8_t)q;
  if (d == 0) qs[row] = sc;
}

__global__ void __launch_bounds__(512) q35_attn_post_kernel(Q35AttnPostArgs A) {
  __shared__ float buf[512], s_red[16];
  const int nh = (A.tp == 2) ? (Q35_NH / 2) : Q35_NH;
  const int kvh_n = (A.tp == 2) ? (Q35_KVH / 2) : Q35_KVH;
  const int kvb = kvh_n / 2;
  const int blk = blockIdx.x, tok = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const float* part; const float* tau; const int8_t* sg; int nw, N, n;
  if (blk < nh) { part = A.part_q; tau = A.tau_q; nw = A.nw_q; N = 2 * nh * Q35_HD; n = blk * 512 + tid; sg = A.sg_q + blk * 512; }
  else if (blk < nh + kvb) { part = A.part_k; tau = A.tau_k; nw = A.nw_k; N = kvh_n * Q35_HD; n = (blk - nh) * 512 + tid; sg = A.sg_k + (blk - nh) * 512; }
  else { part = A.part_v; tau = A.tau_v; nw = A.nw_v; N = kvh_n * Q35_HD; n = (blk - nh - kvb) * 512 + tid; sg = A.sg_v + (blk - nh - kvb) * 512; }
  const int d = tid & (Q35_HD - 1);
  const float c_tau = tau[n]; const int8_t c_sg = sg[tid]; const uint16_t c_nw = blk < nh + kvb ? (blk < nh ? A.qn_w : A.kn_w)[d] : 0;
  pdl_wait(); pdl_trigger();
  if (tid == 0 && A.pf.p[0]) q35_l2pf(A.pf, blk + tok * gridDim.x, gridDim.x * gridDim.y);   
  const int pos = *A.d_pos + tok;
  long long acc = 0; float2 nrs = make_float2(0.f, 0.f);
  if (A.xsm.us) { acc = q35_xsm_ld(part, A.xsm.mode, nw, A.M, N, tok, n); if (A.xsm.mode != 3) nrs = q35_xsm_row(A.xsm.us, A.xsm.S, A.xsm.eps, tok); }
  buf[tid] = A.xsm.us ? (A.xsm.mode == 3 ? __fmul_rn(__uint_as_float((unsigned)acc), c_tau) : __fmul_rn(__fmul_rn(q35_xsm_fin(acc, A.xsm.mode, nrs.x), nrs.y), c_tau))
                      : __fmul_rn(c_tau, q35_combine(part, nw, A.M, N, tok, n)); __syncthreads();
  q35_inv_h512s(buf, (float)c_sg);
  const float* lptr = blk < nh ? A.lora_q : (blk < nh + kvb ? A.lora_k : A.lora_v);
  const float y = rbf(lptr ? __fadd_rn(buf[tid], lptr[(size_t)tok * N + n]) : buf[tid]);
  if (blk >= nh + kvb) {                                                  
    const int kvh = (blk - nh - kvb) * 2 + (tid >> 8);
    if (A.kvx.enabled && A.vp && A.vps_bf16) {
      const int kvh0 = (blk - nh - kvb) * 2;
      const size_t row0 = q35_kvrow(A.vstg, A.max_ctx, kvh0 + 0, pos, tok);
      const size_t row1 = q35_kvrow(A.vstg, A.max_ctx, kvh0 + 1, pos, tok);
      const int stride = (A.kvx.flags & 4u) ? 96 : 128;
      __syncthreads();
      yskn_kvx::kvx_post_encode_store_v(y, kvh0, row0, row1, stride, A.kvx, buf, A.vp, A.vps_bf16, pos, pos, tok);
      return;
    }
    if (A.v8) {
      float vy=y;
#if YSKN_KVX_ROT
      vy=kvx_rotate(vy,buf,false);
#endif
      q35_kv8_store(vy,A.v8,A.vs,q35_kvrow(A.vstg,A.max_ctx,kvh,pos,tok),d); return; }   
    A.vc[((size_t)kvh * A.max_ctx + pos) * Q35_HD + d] = q35_f2kv16(y, A.kv_fp16);
    return;
  }
  if (blk < nh && tid >= Q35_HD) A.gate16[((size_t)tok * nh + blk) * Q35_HD + d] = f2bf(y);   
  float ss = __fmul_rn(y, y);                                               
  for (int o = 16; o; o >>= 1) ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, o));
  if (lane == 0) s_red[warp] = ss;
  __syncthreads();
  const int w0 = (tid >> 8) * 8; float tot = 0.f;
  for (int w = 0; w < 8; ++w) tot = __fadd_rn(tot, s_red[w0 + w]);
  const float r = q35_rsqrt(__fadd_rn(__fdiv_rn(tot, (float)Q35_HD), A.eps));
  const float xn = rbf(__fmul_rn(__fmul_rn(y, r), __fadd_rn(1.f, bf2f(c_nw))));
  buf[tid] = xn;
  __syncthreads();
  float out = xn;                                                           
  if (d < Q35_RD / 2) { const float2 cs = A.rope[(size_t)pos * (Q35_RD / 2) + d];
    out = rbf(__fadd_rn(rbf(__fmul_rn(xn, cs.x)), rbf(__fmul_rn(-buf[tid + Q35_RD / 2], cs.y)))); }
  else if (d < Q35_RD) { const float2 cs = A.rope[(size_t)pos * (Q35_RD / 2) + d - Q35_RD / 2];
    out = rbf(__fadd_rn(rbf(__fmul_rn(xn, cs.x)), rbf(__fmul_rn(buf[tid - Q35_RD / 2], cs.y)))); }
  if (A.kvx.enabled && A.kp && A.kps_bf16) {
    __syncthreads();
    if (blk < nh) {
      const int head = blk;
      const int kvh  = head / (Q35_NH / Q35_KVH);
      out = yskn_kvx::kvx_post_transform_q(out, head, kvh, d, A.kvx, buf);
      if (tid < Q35_HD) A.q16[((size_t)tok * nh + head) * Q35_HD + d] = f2bf(out);
    } else {
      const int kvh0 = (blk - nh) * 2;
      const size_t row0 = q35_kvrow(A.kstg, A.max_ctx, kvh0 + 0, pos, tok);
      const size_t row1 = q35_kvrow(A.kstg, A.max_ctx, kvh0 + 1, pos, tok);
      const int stride = (A.kvx.flags & 4u) ? 96 : 128;
      yskn_kvx::kvx_post_encode_store_k(out, kvh0, row0, row1, stride, A.kvx, buf, A.kp, A.kps_bf16, pos, pos, tok);
    }
    return;
  }
#if YSKN_KVX_ROT
  __syncthreads();
  out=kvx_rotate(out,buf,false);
#endif
  if (blk < nh) { if (tid < Q35_HD) A.q16[((size_t)tok * nh + blk) * Q35_HD + d] = f2bf(out); }
  else { const int kvh = (blk - nh) * 2 + (tid >> 8);
         if (A.k8) q35_kv8_store(out, A.k8, A.ks, q35_kvrow(A.kstg, A.max_ctx, kvh, pos, tok), d); else A.kc[((size_t)kvh * A.max_ctx + pos) * Q35_HD + d] = q35_f2kv16(out, A.kv_fp16); }
}

__global__ void __launch_bounds__(512) q35_kvx_extract_raw_kernel(
    Q35AttnPostArgs A, uint16_t* d_q, uint16_t* d_k, uint16_t* d_v, uint16_t* d_g) {
  __shared__ float buf[512], s_red[16];
  const int blk = blockIdx.x, tok = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const float* part; const float* tau; const int8_t* sg; int nw, N, n;
  if (blk < Q35_NH) { part = A.part_q; tau = A.tau_q; nw = A.nw_q; N = 2 * Q35_NH * Q35_HD; n = blk * 512 + tid; sg = A.sg_q + blk * 512; }
  else if (blk < Q35_NH + 2) { part = A.part_k; tau = A.tau_k; nw = A.nw_k; N = Q35_KVH * Q35_HD; n = (blk - Q35_NH) * 512 + tid; sg = A.sg_k + (blk - Q35_NH) * 512; }
  else { part = A.part_v; tau = A.tau_v; nw = A.nw_v; N = Q35_KVH * Q35_HD; n = (blk - Q35_NH - 2) * 512 + tid; sg = A.sg_v + (blk - Q35_NH - 2) * 512; }
  const int d = tid & (Q35_HD - 1);
  const float c_tau = tau[n]; const int8_t c_sg = sg[tid]; const uint16_t c_nw = blk < Q35_NH + 2 ? (blk < Q35_NH ? A.qn_w : A.kn_w)[d] : 0;
  const int pos = *A.d_pos + tok;
  long long acc = 0; float2 nrs = make_float2(0.f, 0.f);
  if (A.xsm.us) { acc = q35_xsm_ld(part, A.xsm.mode, nw, A.M, N, tok, n); if (A.xsm.mode != 3) nrs = q35_xsm_row(A.xsm.us, A.xsm.S, A.xsm.eps, tok); }
  buf[tid] = A.xsm.us ? (A.xsm.mode == 3 ? __fmul_rn(__uint_as_float((unsigned)acc), c_tau) : __fmul_rn(__fmul_rn(q35_xsm_fin(acc, A.xsm.mode, nrs.x), nrs.y), c_tau))
                      : __fmul_rn(c_tau, q35_combine(part, nw, A.M, N, tok, n));
  __syncthreads();
  q35_inv_h512s(buf, (float)c_sg);
  const float* lptr = blk < Q35_NH ? A.lora_q : (blk < Q35_NH + 2 ? A.lora_k : A.lora_v);
  const float y = rbf(lptr ? __fadd_rn(buf[tid], lptr[(size_t)tok * N + n]) : buf[tid]);
  if (blk >= Q35_NH + 2) {
    const int kvh = (blk - Q35_NH - 2) * 2 + (tid >> 8);
    d_v[((size_t)tok * Q35_KVH + kvh) * Q35_HD + d] = f2bf(y);
    return;
  }
  if (blk < Q35_NH && tid >= Q35_HD) {
    const float gsig = 1.0f / (1.0f + expf(-bf2f(f2bf(y))));
    d_g[((size_t)tok * Q35_NH + blk) * Q35_HD + d] = f2bf(gsig);
  }
  float ss = __fmul_rn(y, y);
  for (int o = 16; o; o >>= 1) ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, o));
  if (lane == 0) s_red[warp] = ss;
  __syncthreads();
  const int w0 = (tid >> 8) * 8; float tot = 0.f;
  for (int w = 0; w < 8; ++w) tot = __fadd_rn(tot, s_red[w0 + w]);
  const float r = q35_rsqrt(__fadd_rn(__fdiv_rn(tot, (float)Q35_HD), A.eps));
  const float xn = rbf(__fmul_rn(__fmul_rn(y, r), __fadd_rn(1.f, bf2f(c_nw))));
  buf[tid] = xn;
  __syncthreads();
  float out = xn;
  if (d < Q35_RD / 2) { const float2 cs = A.rope[(size_t)pos * (Q35_RD / 2) + d];
    out = rbf(__fadd_rn(rbf(__fmul_rn(xn, cs.x)), rbf(__fmul_rn(-buf[tid + Q35_RD / 2], cs.y)))); }
  else if (d < Q35_RD) { const float2 cs = A.rope[(size_t)pos * (Q35_RD / 2) + d - Q35_RD / 2];
    out = rbf(__fadd_rn(rbf(__fmul_rn(xn, cs.x)), rbf(__fmul_rn(buf[tid - Q35_RD / 2], cs.y)))); }
  if (blk < Q35_NH) {
    if (tid < Q35_HD) d_q[((size_t)tok * Q35_NH + blk) * Q35_HD + d] = f2bf(out);
  } else {
    const int kvh = (blk - Q35_NH) * 2 + (tid >> 8);
    d_k[((size_t)tok * Q35_KVH + kvh) * Q35_HD + d] = f2bf(out);
  }
}
void launch_q35_kvx_extract_raw(const Q35AttnPostArgs& A, uint16_t* d_q, uint16_t* d_k, uint16_t* d_v, uint16_t* d_g, cudaStream_t st) {
  q35_kvx_extract_raw_kernel<<<dim3(Q35_NH + 4, A.M), dim3(512), 0, st>>>(A, d_q, d_k, d_v, d_g);
}
__global__ void __launch_bounds__(512) q35_attn_post_kvx_pf_kernel(Q35AttnPostArgs A, const uint8_t* wk) {
  __shared__ float s_x[16][512];
  __shared__ float buf[512], s_red[16];
  const int nh = (A.tp == 2) ? (Q35_NH / 2) : Q35_NH;
  const int kvh_n = (A.tp == 2) ? (Q35_KVH / 2) : Q35_KVH;
  const int kvb = kvh_n / 2;
  const int blk  = blockIdx.x;
  const int t0   = blockIdx.y * 16;
  const int nt   = min(16, A.M - t0);
  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int half = tid & ~255;
  const int h_loc = tid >> 8;
  const int d    = tid & (Q35_HD - 1);

  const float* part; const float* tau; const int8_t* sg; int nw, N, n;
  if (blk < nh) { part = A.part_q; tau = A.tau_q; nw = A.nw_q; N = 2 * nh * Q35_HD; n = blk * 512 + tid; sg = A.sg_q + blk * 512; }
  else if (blk < nh + kvb) { part = A.part_k; tau = A.tau_k; nw = A.nw_k; N = kvh_n * Q35_HD; n = (blk - nh) * 512 + tid; sg = A.sg_k + (blk - nh) * 512; }
  else { part = A.part_v; tau = A.tau_v; nw = A.nw_v; N = kvh_n * Q35_HD; n = (blk - nh - kvb) * 512 + tid; sg = A.sg_v + (blk - nh - kvb) * 512; }
  const float c_tau = tau[n];
  const int8_t c_sg = sg[tid];
  const uint16_t c_nw = blk < nh + kvb ? (blk < nh ? A.qn_w : A.kn_w)[d] : 0;

  pdl_wait(); pdl_trigger();
  if (tid == 0 && A.pf.p[0]) q35_l2pf(A.pf, blk + blockIdx.y * gridDim.x, gridDim.x * gridDim.y);
  const int base_pos = *A.d_pos;
  const float* lptr = blk < nh ? A.lora_q : (blk < nh + kvb ? A.lora_k : A.lora_v);

  const int kvh = (blk < nh)
                ? (blk / (Q35_NH / Q35_KVH))
                : (((blk < nh + kvb) ? (blk - nh) : (blk - nh - kvb)) * 2 + h_loc);

  // Phase 1: Per-token projections, RMSNorm, RoPE, mean subtraction & pre-KLT gain
  for (int u = 0; u < nt; ++u) {
    const int tok = t0 + u;
    const int pos = base_pos + tok;
    const int rpos = base_pos + (wk ? (int)wk[tok] : tok);
    long long acc_ld = 0;
    float2 nrs = make_float2(0.f, 0.f);
    if (A.xsm.us) {
      acc_ld = q35_xsm_ld(part, A.xsm.mode, nw, A.M, N, tok, n);
      if (A.xsm.mode != 3) nrs = q35_xsm_row(A.xsm.us, A.xsm.S, A.xsm.eps, tok);
    }
    buf[tid] = A.xsm.us
        ? (A.xsm.mode == 3 ? __fmul_rn(__uint_as_float((unsigned)acc_ld), c_tau)
                           : __fmul_rn(__fmul_rn(q35_xsm_fin(acc_ld, A.xsm.mode, nrs.x), nrs.y), c_tau))
        : __fmul_rn(c_tau, q35_combine(part, nw, A.M, N, tok, n));
    __syncthreads();
    q35_inv_h512s(buf, (float)c_sg);
    const float y = rbf(lptr ? __fadd_rn(buf[tid], lptr[(size_t)tok * N + n]) : buf[tid]);

    if (blk >= nh + kvb) {
      float xv = __fadd_rn(y, -__ldg(A.kvx.d_mu_v + kvh * 256 + d));
      xv = __fmul_rn(xv, __ldg(A.kvx.d_wv_gain + kvh * 256 + d));
      s_x[u][tid] = xv;
    } else {
      if (blk < nh && tid >= Q35_HD) {
        A.gate16[((size_t)tok * nh + blk) * Q35_HD + d] = f2bf(y);
      }
      float ss = __fmul_rn(y, y);
      for (int o = 16; o; o >>= 1) ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, o));
      if (lane == 0) s_red[warp] = ss;
      __syncthreads();
      const int w0 = h_loc * 8;
      float tot = 0.f;
      for (int w = 0; w < 8; ++w) tot = __fadd_rn(tot, s_red[w0 + w]);
      const float r = q35_rsqrt(__fadd_rn(__fdiv_rn(tot, (float)Q35_HD), A.eps));
      const float xn = rbf(__fmul_rn(__fmul_rn(y, r), __fadd_rn(1.f, bf2f(c_nw))));
      buf[tid] = xn;
      __syncthreads();
      float out = xn;
      if (d < Q35_RD / 2) {
        const float2 cs = A.rope[(size_t)rpos * (Q35_RD / 2) + d];
        out = rbf(__fadd_rn(rbf(__fmul_rn(xn, cs.x)), rbf(__fmul_rn(-buf[tid + Q35_RD / 2], cs.y))));
      } else if (d < Q35_RD) {
        const float2 cs = A.rope[(size_t)rpos * (Q35_RD / 2) + d - Q35_RD / 2];
        out = rbf(__fadd_rn(rbf(__fmul_rn(xn, cs.x)), rbf(__fmul_rn(buf[tid - Q35_RD / 2], cs.y))));
      }
      if (blk < nh) {
        s_x[u][tid] = (tid < Q35_HD) ? __fmul_rn(out, __ldg(A.kvx.d_wq_gain + kvh * 256 + d)) : 0.f;
      } else {
        float xk = out;
        if (d >= Q35_RD) xk = __fadd_rn(xk, -__ldg(A.kvx.d_mu_k_nope + kvh * 192 + (d - Q35_RD)));
        s_x[u][tid] = __fmul_rn(xk, __ldg(A.kvx.d_wk_gain + kvh * 256 + d));
      }
    }
    __syncthreads();
  }

  // Phase 2: 16-Token Register-Tiled KLT Matmul (16x L2/DRAM reuse, bit-exact k = 0..255!)
  float acc[16];
  #pragma unroll
  for (int u = 0; u < 16; ++u) acc[u] = 0.f;
  if (blk >= nh || tid < Q35_HD) {
    const uint16_t* U_ptr = ((blk >= nh + kvb) ? A.kvx.d_uv_bf16 : A.kvx.d_uk_bf16) + (size_t)kvh * 65536;
    if ((A.kvx.flags & yskn_kvx::KVX_FLAG_BASIS_Q14) != 0u) {
      const int16_t* U_q14 = reinterpret_cast<const int16_t*>(U_ptr);
      for (int k = 0; k < 256; ++k) {
        const float ukd = (float)__ldg(U_q14 + k * 256 + d) * (1.0f / 16384.0f);
        #pragma unroll
        for (int u = 0; u < 16; ++u) {
          if (u < nt) acc[u] = __fmaf_rn(s_x[u][half + k], ukd, acc[u]);
        }
      }
    } else {
      for (int k = 0; k < 256; ++k) {
        const float ukd = yskn_kvx::kvx_bf16_bits_to_f32(__ldg(U_ptr + k * 256 + d));
        #pragma unroll
        for (int u = 0; u < 16; ++u) {
          if (u < nt) acc[u] = __fmaf_rn(s_x[u][half + k], ukd, acc[u]);
        }
      }
    }
  }
  __syncthreads();

  // Phase 3: Post-KLT Companding + Adaptive FWHT + Store (Q -> bf16, K/V -> E8 Gosset)
  const bool has_post = (A.kvx.flags & yskn_kvx::KVX_FLAG_POST_COMPAND) != 0u;
  const int stride = (A.kvx.flags & yskn_kvx::KVX_FLAG_ULTRA_96B) ? 96 : 128;

  if (blk < nh) {
    const float gpost = (has_post && A.kvx.d_gq_post) ? __ldg(A.kvx.d_gq_post + kvh * 256 + d) : 1.0f;
    const yskn_kvx::KvxProfile kp = (yskn_kvx::KvxProfile)__ldg(A.kvx.d_k_prof + kvh);
    for (int u = 0; u < nt; ++u) {
      float x = acc[u];
      if (has_post && A.kvx.d_gq_post) {
        x = __fmul_rn(x, gpost);
        x = yskn_kvx::kvx_fwht_adaptive_halfblk(x, kp == yskn_kvx::KVX_PROF_4444, buf);
      } else {
        x = yskn_kvx::kvx_fwht64_halfblk(x, buf);
      }
      if (tid < Q35_HD) A.q16[((size_t)(t0 + u) * nh + blk) * Q35_HD + d] = f2bf(x);
      __syncthreads();
    }
  } else if (blk < nh + kvb) {
    const int kvh0 = (blk - nh) * 2;
    const yskn_kvx::KvxProfile p0 = (yskn_kvx::KvxProfile)__ldg(A.kvx.d_k_prof + kvh0 + 0);
    const yskn_kvx::KvxProfile p1 = (yskn_kvx::KvxProfile)__ldg(A.kvx.d_k_prof + kvh0 + 1);
    const yskn_kvx::KvxProfile mp = h_loc ? p1 : p0;
    const float gpost = (has_post && A.kvx.d_gk_post) ? __ldg(A.kvx.d_gk_post + kvh * 256 + d) : 1.0f;
    for (int u = 0; u < nt; ++u) {
      const int tok = t0 + u;
      const int pos = base_pos + tok;
      float x = acc[u];
      if (has_post && A.kvx.d_gk_post) {
        x = __fmul_rn(x, gpost);
        x = yskn_kvx::kvx_fwht_adaptive_halfblk(x, mp == yskn_kvx::KVX_PROF_4444, buf);
      } else {
        x = yskn_kvx::kvx_fwht64_halfblk(x, buf);
      }
      const size_t row0 = q35_kvrow(A.kstg, A.max_ctx, kvh0 + 0, pos, tok);
      const size_t row1 = q35_kvrow(A.kstg, A.max_ctx, kvh0 + 1, pos, tok);
#ifdef KVX_ROTG4
      const int rpos = base_pos + (wk ? (int)wk[tok] : tok);
      const uint16_t x_bf16 = yskn_kvx::kvx_f32_to_bf16_bits(x);
      if (A.kvx.sink_n > 0 && A.kvx.d_ksink && rpos < A.kvx.sink_n && pos < A.kvx.sink_cap) {
        A.kvx.d_ksink[((size_t)kvh * A.kvx.sink_cap + pos) * 256 + d] = x_bf16;
      }
      if (A.kvx.ring_cap > 0 && A.kvx.d_kring) {
        const int rslot = (A.kvx.ring_mask < 0) ? tok : (pos % A.kvx.ring_cap);
        A.kvx.d_kring[((size_t)kvh * A.kvx.ring_cap + rslot) * 256 + d] = x_bf16;
      }
      yskn_kvx::rotg4_store_two_heads_512(x, true, A.kvx.rotg4_opts, row0, row1, stride, A.kp, A.kps_bf16);
#else
      yskn_kvx::kvx_store_two_heads_512(x, p0, p1, row0, row1, stride, A.kp, A.kps_bf16);
#endif
      __syncthreads();
    }
  } else {
    const int kvh0 = (blk - nh - kvb) * 2;
    const yskn_kvx::KvxProfile p0 = (yskn_kvx::KvxProfile)__ldg(A.kvx.d_v_prof + kvh0 + 0);
    const yskn_kvx::KvxProfile p1 = (yskn_kvx::KvxProfile)__ldg(A.kvx.d_v_prof + kvh0 + 1);
    const yskn_kvx::KvxProfile mp = h_loc ? p1 : p0;
    const float gpost = (has_post && A.kvx.d_gv_post) ? __ldg(A.kvx.d_gv_post + kvh * 256 + d) : 1.0f;
    for (int u = 0; u < nt; ++u) {
      const int tok = t0 + u;
      const int pos = base_pos + tok;
      float x = acc[u];
      if (has_post && A.kvx.d_gv_post) {
        x = __fmul_rn(x, gpost);
        x = yskn_kvx::kvx_fwht_adaptive_halfblk(x, mp == yskn_kvx::KVX_PROF_4444, buf);
      } else {
        x = yskn_kvx::kvx_fwht64_halfblk(x, buf);
      }
      const size_t row0 = q35_kvrow(A.vstg, A.max_ctx, kvh0 + 0, pos, tok);
      const size_t row1 = q35_kvrow(A.vstg, A.max_ctx, kvh0 + 1, pos, tok);
#ifdef KVX_ROTG4
      const int rpos = base_pos + (wk ? (int)wk[tok] : tok);
      const uint16_t x_bf16 = yskn_kvx::kvx_f32_to_bf16_bits(x);
      if (A.kvx.sink_n > 0 && A.kvx.d_vsink && rpos < A.kvx.sink_n && pos < A.kvx.sink_cap) {
        A.kvx.d_vsink[((size_t)kvh * A.kvx.sink_cap + pos) * 256 + d] = x_bf16;
      }
      if (A.kvx.ring_cap > 0 && A.kvx.d_vring) {
        const int rslot = (A.kvx.ring_mask < 0) ? tok : (pos % A.kvx.ring_cap);
        A.kvx.d_vring[((size_t)kvh * A.kvx.ring_cap + rslot) * 256 + d] = x_bf16;
      }
      yskn_kvx::rotg4_store_two_heads_512(x, false, A.kvx.rotg4_opts, row0, row1, stride, A.vp, A.vps_bf16);
#else
      yskn_kvx::kvx_store_two_heads_512(x, p0, p1, row0, row1, stride, A.vp, A.vps_bf16);
#endif
      __syncthreads();
    }
  }
}

constexpr int Q35_PF_Q_TPW = 8;
__global__ void __launch_bounds__(256) q35_attn_post_lite_q_pf_kernel(Q35AttnPostArgs A) {
  pdl_wait(); pdl_trigger();
  const int nh = (A.tp == 2) ? (Q35_NH / 2) : Q35_NH;
  const int lane = threadIdx.x & 31;
  const int task = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
  const int ntt = (A.M + Q35_PF_Q_TPW - 1) / Q35_PF_Q_TPW;
  if (task >= nh * ntt) return;
  const int blk = task % nh;
  const int t0 = (task / nh) * Q35_PF_Q_TPW;
  const int kvh = blk / (Q35_NH / Q35_KVH);
  const int N = 2 * nh * Q35_HD;
  const int nb0 = blk * 512;

  float ta[16], sg[16], w1[8], wqg[8];
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int p = lane + 32 * i;
    ta[i] = A.tau_q[nb0 + p];
    sg[i] = (float)A.sg_q[nb0 + p];
  }
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int d = lane + 32 * i;
    w1[i] = __fadd_rn(1.f, bf2f(A.qn_w[d]));
    wqg[i] = __ldg(A.kvx.d_wq_gain + kvh * 256 + d);
  }

  const int base_pos = *A.d_pos;
  const int tk_end = min(A.M, t0 + Q35_PF_Q_TPW);
  for (int tk = t0; tk < tk_end; ++tk) {
    const int pos = base_pos + tk;
    const float* pr = A.part_q + (size_t)tk * N + nb0;
    float y[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) y[i] = __fmul_rn(__ldcg(pr + lane + 32 * i), ta[i]);
    q35_wfwht512(y);
    #pragma unroll
    for (int i = 0; i < 16; ++i) y[i] = rbf(__fmul_rn(__fmul_rn(y[i], Q35_K512), sg[i]));
    #pragma unroll
    for (int i = 8; i < 16; ++i) {
      A.gate16[((size_t)tk * nh + blk) * Q35_HD + lane + 32 * (i - 8)] = f2bf(y[i]);
    }
    float t[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      t[i] = __fmul_rn(y[i], y[i]);
      for (int o = 16; o; o >>= 1) t[i] = __fadd_rn(t[i], __shfl_xor_sync(0xffffffffu, t[i], o));
    }
    float tot = 0.f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) tot = __fadd_rn(tot, t[w]);
    const float r = q35_rsqrt(__fadd_rn(__fdiv_rn(tot, (float)Q35_HD), A.eps));
    float xn[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) xn[i] = rbf(__fmul_rn(__fmul_rn(y[i], r), w1[i]));
    const float2 cs = A.rope[(size_t)pos * (Q35_RD / 2) + lane];
    float out[8];
    out[0] = rbf(__fadd_rn(rbf(__fmul_rn(xn[0], cs.x)), rbf(__fmul_rn(-xn[1], cs.y))));
    out[1] = rbf(__fadd_rn(rbf(__fmul_rn(xn[1], cs.x)), rbf(__fmul_rn(xn[0], cs.y))));
    #pragma unroll
    for (int i = 2; i < 8; ++i) out[i] = xn[i];
    #pragma unroll
    for (int i = 0; i < 8; ++i) out[i] = __fmul_rn(out[i], wqg[i]);
    #pragma unroll
    for (int st = 1; st < 32; st <<= 1) {
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float other = __shfl_xor_sync(0xffffffffu, out[i], st);
        out[i] = (lane & st) ? __fadd_rn(other, -out[i]) : __fadd_rn(out[i], other);
      }
    }
    #pragma unroll
    for (int hb = 1; hb < 8; hb <<= 1) {
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        if (!(i & hb)) {
          const float lo = out[i], hi = out[i | hb];
          out[i] = __fadd_rn(lo, hi);
          out[i | hb] = __fadd_rn(lo, -hi);
        }
      }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      A.q16[((size_t)tk * nh + blk) * Q35_HD + lane + 32 * i] = f2bf(__fmul_rn(out[i], 0.0625f));
    }
  }
}

__global__ void __launch_bounds__(512) q35_attn_post_lite_kv_pf_kernel(Q35AttnPostArgs A) {
  __shared__ float buf[512], s_red[16];
  const int kvh_n = (A.tp == 2) ? (Q35_KVH / 2) : Q35_KVH;
  const int kvb = kvh_n / 2;
  const int blk_kv = blockIdx.x;
  const int t0 = blockIdx.y * 16;
  const int nt = min(16, A.M - t0);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int d = tid & (Q35_HD - 1);
  const bool is_k = blk_kv < kvb;
  const float* const part = is_k ? A.part_k : A.part_v;
  const float* const tau = is_k ? A.tau_k : A.tau_v;
  const int n = (is_k ? blk_kv : (blk_kv - kvb)) * 512 + tid;
  const int8_t* const sg = (is_k ? A.sg_k : A.sg_v) + (is_k ? blk_kv : (blk_kv - kvb)) * 512;
  const int N = kvh_n * Q35_HD;
  const float c_tau = tau[n];
  const int8_t c_sg = sg[tid];
  const uint16_t c_nw = is_k ? A.kn_w[d] : 0;
  const int kvh0 = (is_k ? blk_kv : (blk_kv - kvb)) * 2;
  const int stride = (A.kvx.flags & 4u) ? 96 : 128;

  pdl_wait(); pdl_trigger();
  const int base_pos = *A.d_pos;
  for (int u = 0; u < nt; ++u) {
    const int tok = t0 + u;
    const int pos = base_pos + tok;
    buf[tid] = __fmul_rn(__ldcg(part + (size_t)tok * N + n), c_tau);
    __syncthreads();
    q35_inv_h512s(buf, (float)c_sg);
    const float y = rbf(buf[tid]);
    if (!is_k) {
      const size_t row0 = q35_kvrow(A.vstg, A.max_ctx, kvh0 + 0, pos, tok);
      const size_t row1 = q35_kvrow(A.vstg, A.max_ctx, kvh0 + 1, pos, tok);
      __syncthreads();
      yskn_kvx::kvx_post_encode_store_v(y, kvh0, row0, row1, stride, A.kvx, buf, A.vp, A.vps_bf16, pos, pos, tok);
      __syncthreads();
    } else {
      float ss = __fmul_rn(y, y);
      for (int o = 16; o; o >>= 1) ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, o));
      if (lane == 0) s_red[warp] = ss;
      __syncthreads();
      const int w0 = (tid >> 8) * 8; float tot = 0.f;
      for (int w = 0; w < 8; ++w) tot = __fadd_rn(tot, s_red[w0 + w]);
      const float r = q35_rsqrt(__fadd_rn(__fdiv_rn(tot, (float)Q35_HD), A.eps));
      const float xn = rbf(__fmul_rn(__fmul_rn(y, r), __fadd_rn(1.f, bf2f(c_nw))));
      buf[tid] = xn;
      __syncthreads();
      float out = xn;
      if (d < Q35_RD / 2) {
        const float2 cs = A.rope[(size_t)pos * (Q35_RD / 2) + d];
        out = rbf(__fadd_rn(rbf(__fmul_rn(xn, cs.x)), rbf(__fmul_rn(-buf[tid + Q35_RD / 2], cs.y))));
      } else if (d < Q35_RD) {
        const float2 cs = A.rope[(size_t)pos * (Q35_RD / 2) + d - Q35_RD / 2];
        out = rbf(__fadd_rn(rbf(__fmul_rn(xn, cs.x)), rbf(__fmul_rn(buf[tid - Q35_RD / 2], cs.y))));
      }
      __syncthreads();
      const size_t row0 = q35_kvrow(A.kstg, A.max_ctx, kvh0 + 0, pos, tok);
      const size_t row1 = q35_kvrow(A.kstg, A.max_ctx, kvh0 + 1, pos, tok);
      yskn_kvx::kvx_post_encode_store_k(out, kvh0, row0, row1, stride, A.kvx, buf, A.kp, A.kps_bf16, pos, pos, tok);
      __syncthreads();
    }
  }
}

void launch_q35_attn_post(const Q35AttnPostArgs& A, cudaStream_t st) {
  const int nh = (A.tp == 2) ? (Q35_NH / 2) : Q35_NH;
  const int kvh_n = (A.tp == 2) ? (Q35_KVH / 2) : Q35_KVH;
  const int kvb = kvh_n / 2;
  const int nb_tot = nh + 2 * kvb;
  if (A.kvx.enabled && A.kvx.mode == yskn_kvx::KVX_MODE_B_SPECT && A.M >= 16 &&
      A.kp && A.vp && A.kps_bf16 && A.vps_bf16 &&
      (A.kvx.flags & yskn_kvx::KVX_FLAG_WV_PREFUSED) == 0u) {
    launch_k(q35_attn_post_kvx_pf_kernel, dim3(nb_tot, (A.M + 15) / 16), dim3(512), 0, st, A, (const uint8_t*)nullptr);
    return;
  }
  if (q35_prefill_v2() && q35_pf_launch(A.M) && A.kvx.enabled && A.kvx.mode == yskn_kvx::KVX_MODE_A_LITE &&
      A.xsm.us && A.xsm.mode == 3 && A.kp && A.vp && A.kps_bf16 && A.vps_bf16 &&
      !A.pf.p[0] && !A.lora_q && !A.lora_k && !A.lora_v &&
      (A.kvx.flags & yskn_kvx::KVX_FLAG_WV_PREFUSED) == 0u) {
    const int q_tasks = nh * ((A.M + Q35_PF_Q_TPW - 1) / Q35_PF_Q_TPW);
    launch_k(q35_attn_post_lite_q_pf_kernel, dim3((q_tasks + 7) / 8), dim3(256), 0, st, A);
    launch_k(q35_attn_post_lite_kv_pf_kernel, dim3(2 * kvb, (A.M + 15) / 16), dim3(512), 0, st, A);
    return;
  }
  if (q35_pf_launch(A.M) && A.xsm.us && A.xsm.mode == 3 && ((A.k8 && A.v8) || (A.kc && A.vc)) && !A.pf.p[0] && !A.lora_q && !A.lora_k && !A.lora_v) {   
    const int tasks = nb_tot * ((A.M + Q35_PF_TPW - 1) / Q35_PF_TPW); launch_k(q35_attn_post_pf_kernel, dim3((tasks + 7) / 8), dim3(256), 0, st, A); return; } launch_k(q35_attn_post_kernel, dim3(nb_tot, A.M), dim3(512), 0, st, A); }

#if YSKN_KVX_MODE == 3



__global__ void __launch_bounds__(512) tb_requant_kernel(Q35AttnPostArgs A) {
  const int kind = blockIdx.x >> 1, hp = blockIdx.x & 1, tok = blockIdx.y, tid = threadIdx.x, d = tid & (Q35_HD - 1);
  const int kvh = hp * 2 + (tid >> 8);
  const int pos = *A.d_pos + tok;                                           
  int8_t* const q8 = kind ? A.v8 : A.k8; float* const qs = kind ? A.vs : A.ks;
  const size_t row = (size_t)kvh * A.max_ctx + pos;
  float v = __fmul_rn(kvx_scalar(q8[row * Q35_HD + d]), qs[row]);
  v = tb_fakequant(v, A.tb, (A.tb_layer * Q35_KVH + kvh) * 2 + kind, pos);
  kvx_store(v, q8, qs, row, d);
}
void launch_tb_requant(const Q35AttnPostArgs& A, cudaStream_t st) {
  const TbHost& H = tbf_host();
  if (!H.scr) { tb_requant_kernel<<<dim3(4, A.M), dim3(512), 0, st>>>(A); return; }      
  TbFastArgs F{};                                                                         
  F.blob = A.tb; F.nm = H.nm; F.has_cdq = H.has_cdq; F.q8_0 = A.k8; F.q8_1 = A.v8; F.qs_0 = A.ks; F.qs_1 = A.vs;
  F.max_ctx = A.max_ctx; F.d_pos = A.d_pos; F.layer = A.tb_layer; F.scr = A.tb_scr ? A.tb_scr : H.scr;
  F.stg_k = A.kstg; F.stg_v = A.vstg; F.pk_pay = A.kp; F.pk_pay1 = A.vp; F.pk_scl0 = A.kps; F.pk_scl1 = A.vps; F.pk_stride = A.pks;   
  for (int t0 = 0; t0 < A.M; t0 += TBF_TILE) { F.tok0 = t0; F.nrow = 8 * std::min(TBF_TILE, A.M - t0); launch_tb_fast(F, st); }
}
#endif


__constant__ unsigned q35_inv_freq[32] = {
  0x3f800000u, 0x3f1ab32bu, 0x3ebaf81bu, 0x3e61f835u, 0x3e088d77u, 0x3da50956u, 0x3d47763fu, 0x3cf11177u, 0x3c91ad39u, 0x3c301052u, 0x3bd4ca15u,
  0x3b80967du, 0x3b1b690du, 0x3abbd3edu, 0x3a6301e2u, 0x3a092e02u, 0x39a5cb60u, 0x394860c1u, 0x38f22ce2u, 0x3892587eu, 0x3830df52u, 0x37d5c441u,
  0x37812dabu, 0x371c1fc4u, 0x36bcb0c1u, 0x36640cc6u, 0x3609cf4au, 0x35a68e4cu, 0x35494c57u, 0x34f3499du, 0x3493048eu, 0x3431af44u};

template <bool Yarn2>
__device__ __forceinline__ float2 q35_rope_pair(int pos, int i, int pm) {
  float inv = __uint_as_float(q35_inv_freq[i]);
  if constexpr (Yarn2) {
    static_assert(Q35_RD == 64);
    // YaRN for theta=1e7, original context=262144, beta_fast=32 and beta_slow=1.
    // The truncated correction range is [14, 22]; interpolate from inv to inv/2.
    const float ramp = (float)max(0, min(8, i - 14)) * 0.125f;
    inv = (inv * 0.5f) * ramp + inv * (1.0f - ramp);
  }
  const float f = __fmul_rn((float)pos, inv);
  float c, s;
  if (pm) pm_sincos_f(f, c, s);
  else { c = cosf(f); s = sinf(f); }
  if constexpr (Yarn2) {
    constexpr float scale = 1.069314718f;  // 1 + 0.1 * ln(2), before bfloat16 rounding
    c *= scale; s *= scale;
  }
  return make_float2(rbf(c), rbf(s));
}

template <bool Yarn2>
__global__ void q35_rope_table_kernel(float2* out, int max_ctx, int pm) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x; if (idx >= max_ctx * (Q35_RD / 2)) return;
  out[idx] = q35_rope_pair<Yarn2>(idx / (Q35_RD / 2), idx % (Q35_RD / 2), pm);
}
void launch_q35_rope_table(float2* out, int max_ctx, cudaStream_t st, int pm, bool yarn2) {
  const int blocks = (max_ctx * (Q35_RD / 2) + 255) / 256;
  if (yarn2) q35_rope_table_kernel<true><<<blocks, 256, 0, st>>>(out, max_ctx, pm);
  else q35_rope_table_kernel<false><<<blocks, 256, 0, st>>>(out, max_ctx, pm);
}


template <bool Yarn2>
__global__ void q35_visual_rope_kernel(float2* out, int max_ctx, const int* positions, int n, int delta, int pm) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= max_ctx * (Q35_RD / 2)) return;
  const int t = idx / (Q35_RD / 2), i = idx % (Q35_RD / 2);
  const int axis = (i % 3 == 1 && i < 33) ? 1 : ((i % 3 == 2 && i < 30) ? 2 : 0);
  const int p = t < n ? positions[axis * n + t] : t + delta;
  out[idx] = q35_rope_pair<Yarn2>(p, i, pm);
}
void launch_q35_visual_rope(float2* out, int max_ctx, const int* positions, int n, int delta, cudaStream_t st, int pm, bool yarn2) {
  const int blocks = (max_ctx * (Q35_RD / 2) + 255) / 256;
  if (yarn2) q35_visual_rope_kernel<true><<<blocks, 256, 0, st>>>(out, max_ctx, positions, n, delta, pm);
  else q35_visual_rope_kernel<false><<<blocks, 256, 0, st>>>(out, max_ctx, positions, n, delta, pm);
}
__global__ void q35_visual_embed_kernel(uint16_t* rows, const uint16_t* table, const int* ids,
                                       const uint16_t* features, const int* map, const int* pos, int M, int max_ctx) {
  const int m = blockIdx.x, p = *pos + m;
  if (m >= M || p < 0 || p >= max_ctx) return;
  const int v = map[p];
  if (v < 0 && !table) return; 
  const uint16_t* src = v >= 0 ? features + (size_t)v * Q35_H : table + (size_t)ids[m] * Q35_H;
  for (int j = threadIdx.x; j < Q35_H; j += blockDim.x) rows[(size_t)m * Q35_H + j] = src[j];
}
void launch_q35_visual_embed(uint16_t* rows, const uint16_t* table, const int* ids,
                            const uint16_t* features, const int* map, const int* pos, int M, int max_ctx, cudaStream_t st) {
  q35_visual_embed_kernel<<<M, 256, 0, st>>>(rows, table, ids, features, map, pos, M, max_ctx);
}
void q35_set_pm(int on, cudaStream_t st) { cudaMemcpyToSymbolAsync(q35_pm_on, &on, sizeof(int), 0, cudaMemcpyHostToDevice, st); }






template <int G>
__device__ __forceinline__ void q35_softmax(float s, float& mh, float& lh, float (&acc)[G][8], const float (&vd)[8]) {
  const float mn = fmaxf(mh, s);
  const bool gt = s > mh;
  const float e = expf((gt ? mh : s) - mn);
  const float a = gt ? e : 1.f, b = gt ? 1.f : e;
  lh = lh * a + b; mh = mn;
  #pragma unroll
  for (int i = 0; i < G; ++i) {
    const float ai = __shfl_sync(0xffffffffu, a, 4 * i), bi = __shfl_sync(0xffffffffu, b, 4 * i);
    #pragma unroll
    for (int e2 = 0; e2 < 8; ++e2) acc[i][e2] = acc[i][e2] * ai + bi * vd[e2];
  }
}
template <int G>
__device__ __forceinline__ void q35_softmax8(float s, float& mh, float& lh, float (&acc)[G][8], const float (&vd)[8], float vs) {   
  const float mn = fmaxf(mh, s);
  const bool gt = s > mh;
  const float e = expf((gt ? mh : s) - mn);
  const float a = gt ? e : 1.f, b = gt ? 1.f : e;
  lh = lh * a + b; mh = mn;
  #pragma unroll
  for (int i = 0; i < G; ++i) {
    const float ai = __shfl_sync(0xffffffffu, a, 4 * i), bi = __fmul_rn(__shfl_sync(0xffffffffu, b, 4 * i), vs);
    #pragma unroll
    for (int e2 = 0; e2 < 8; ++e2) acc[i][e2] = acc[i][e2] * ai + bi * vd[e2];
  }
}


template <bool KV8>
__global__ void __launch_bounds__(128) q35_attention_kernel(Q35AttnArgs A) {
  constexpr int G = Q35_NH / Q35_KVH, PF = 4;                             
  __shared__ float sm[4][G], sl[4][G], sacc[4][G][Q35_HD];
  const int kvh = blockIdx.x, split = blockIdx.y, tok = blockIdx.z, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const uint16_t* kb = A.kc + (size_t)kvh * A.max_ctx * Q35_HD + 8 * lane;
  const uint16_t* vb = A.vc + (size_t)kvh * A.max_ctx * Q35_HD + 8 * lane;
  const int8_t* const kb8 = KV8 ? A.k8 + (size_t)kvh * A.max_ctx * Q35_HD + 8 * lane : nullptr;   
  const int8_t* const vb8 = KV8 ? A.v8 + (size_t)kvh * A.max_ctx * Q35_HD + 8 * lane : nullptr;
  const float* const ksb = KV8 ? A.ks + (size_t)kvh * A.max_ctx : nullptr; const float* const vsb = KV8 ? A.vs + (size_t)kvh * A.max_ctx : nullptr;
  auto ldkv = [&](uint4& kk, uint4& vv, float& ss, float& tt, size_t t) {
    if constexpr (KV8) { const uint2 k = __ldcg(reinterpret_cast<const uint2*>(kb8 + t * Q35_HD)), v = __ldcg(reinterpret_cast<const uint2*>(vb8 + t * Q35_HD));
                         kk = make_uint4(k.x, k.y, 0u, 0u); vv = make_uint4(v.x, v.y, 0u, 0u); ss = __ldcg(ksb + t); tt = __ldcg(vsb + t); }
    else { kk = __ldcg(reinterpret_cast<const uint4*>(kb + t * Q35_HD)); vv = __ldcg(reinterpret_cast<const uint4*>(vb + t * Q35_HD)); (void)ss; (void)tt; }
  };
  uint4 kq[PF], vq[PF]; float ksq[PF], vsq[PF];
  #pragma unroll
  for (int i = 0; i < PF; ++i) { kq[i] = vq[i] = make_uint4(0u, 0u, 0u, 0u); ksq[i] = vsq[i] = 0.f; }
  int base = 0;
  if (A.early) {                                                           
    base = *A.d_pos; const int len = base + tok + 1, per = (len + A.splits - 1) / A.splits, t0 = split * per, t1 = min(len, t0 + per);
    #pragma unroll
    for (int i = 0; i < PF; ++i) { const int t = t0 + warp + 4 * i;
      if (t < t1 && t < base) { ldkv(kq[i], vq[i], ksq[i], vsq[i], (size_t)t); } }
  }
  pdl_wait(); pdl_trigger();
  if (!A.early) base = *A.d_pos;
  const int pos = base + tok, len = pos + 1, per = (len + A.splits - 1) / A.splits, t0 = split * per, t1 = min(len, t0 + per);
  #pragma unroll
  for (int i = 0; i < PF; ++i) { const int t = t0 + warp + 4 * i;              
    if (t < t1 && (t >= base || !A.early)) { ldkv(kq[i], vq[i], ksq[i], vsq[i], (size_t)t); } }
  const int nh = (A.tp == 2) ? (Q35_NH / 2) : Q35_NH;
  float q[G][8];
  #pragma unroll
  for (int i = 0; i < G; ++i) { const uint4 u = *reinterpret_cast<const uint4*>(A.q16 + ((size_t)tok * nh + kvh * G + i) * Q35_HD + 8 * lane);
    const unsigned uu[4] = {u.x, u.y, u.z, u.w};
    #pragma unroll
    for (int e = 0; e < 4; ++e) { q[i][2 * e] = __fmul_rn(__uint_as_float(uu[e] << 16), 0.0625f); q[i][2 * e + 1] = __fmul_rn(__uint_as_float(uu[e] & 0xffff0000u), 0.0625f); } }
  float mh = -1e30f, lh = 0.f, acc[G][8];                                 
  #pragma unroll
  for (int i = 0; i < G; ++i) {
    #pragma unroll
    for (int e = 0; e < 8; ++e) acc[i][e] = 0.f; }
  for (int tb = t0 + warp; tb < t1; tb += 4 * PF) {
    uint4 kn[PF], vn[PF]; float ksn[PF], vsn[PF];
    #pragma unroll
    for (int i = 0; i < PF; ++i) { const int t = tb + 4 * PF + 4 * i; kn[i] = vn[i] = make_uint4(0u, 0u, 0u, 0u); ksn[i] = vsn[i] = 0.f;
      if (t < t1) { ldkv(kn[i], vn[i], ksn[i], vsn[i], (size_t)t); } }
    #pragma unroll
    for (int i = 0; i < PF; ++i) {
    if (tb + 4 * i >= t1) break;
    const uint4 kc = kq[i], vc = vq[i];
    const float ksc = KV8 ? ksq[i] : 0.f, vsc = KV8 ? vsq[i] : 0.f; (void)ksc; (void)vsc;
    float kd[8], vd[8];
    if constexpr (KV8) {                                                   
      #pragma unroll
      for (int e = 0; e < 8; ++e) { kd[e] = (float)(signed char)((e < 4 ? kc.x : kc.y) >> (8 * (e & 3))); vd[e] = (float)(signed char)((e < 4 ? vc.x : vc.y) >> (8 * (e & 3))); }
    } else
    { const unsigned ku[4] = {kc.x, kc.y, kc.z, kc.w}, vu[4] = {vc.x, vc.y, vc.z, vc.w};
      #pragma unroll
      for (int e = 0; e < 4; ++e) { kd[2 * e] = __uint_as_float(ku[e] << 16); kd[2 * e + 1] = __uint_as_float(ku[e] & 0xffff0000u);
                                    vd[2 * e] = __uint_as_float(vu[e] << 16); vd[2 * e + 1] = __uint_as_float(vu[e] & 0xffff0000u); } }
    float p[8];
    #pragma unroll
    for (int i = 0; i < G; ++i) { float s = __fmul_rn(q[i][0], kd[0]);
      #pragma unroll
      for (int e = 1; e < 8; ++e) s = __fadd_rn(s, __fmul_rn(q[i][e], kd[e]));
      p[i] = s; }
    #pragma unroll
    for (int i = G; i < 8; ++i) p[i] = 0.f;
    const bool b4 = (lane & 16) != 0, b3 = (lane & 8) != 0, b2 = (lane & 4) != 0;
    float v4[4], v2[2], v1;
    #pragma unroll
    for (int k = 0; k < 4; ++k) { const float send = b4 ? p[k] : p[k + 4], keep = b4 ? p[k + 4] : p[k]; v4[k] = keep + __shfl_xor_sync(0xffffffffu, send, 16); }
    #pragma unroll
    for (int k = 0; k < 2; ++k) { const float send = b3 ? v4[k] : v4[k + 2], keep = b3 ? v4[k + 2] : v4[k]; v2[k] = keep + __shfl_xor_sync(0xffffffffu, send, 8); }
    { const float send = b2 ? v2[0] : v2[1], keep = b2 ? v2[1] : v2[0]; v1 = keep + __shfl_xor_sync(0xffffffffu, send, 4); }
    v1 += __shfl_xor_sync(0xffffffffu, v1, 2);
    v1 += __shfl_xor_sync(0xffffffffu, v1, 1);
    if constexpr (KV8) q35_softmax8<G>(__fmul_rn(v1, ksc), mh, lh, acc, vd, vsc); else q35_softmax<G>(v1, mh, lh, acc, vd);
    }
    #pragma unroll
    for (int i = 0; i < PF; ++i) { kq[i] = kn[i]; vq[i] = vn[i]; ksq[i] = ksn[i]; vsq[i] = vsn[i]; }
  }
  if ((lane & 3) == 0 && lane < 4 * G) { sm[warp][lane >> 2] = mh; sl[warp][lane >> 2] = lh; }
  #pragma unroll
  for (int i = 0; i < G; ++i) {
    #pragma unroll
    for (int e = 0; e < 8; ++e) sacc[warp][i][8 * lane + e] = acc[i][e]; }
  __syncthreads();
  for (int i = warp; i < G; i += 4) {                                      
    float M2 = sm[0][i]; for (int w = 1; w < 4; ++w) M2 = fmaxf(M2, sm[w][i]);
    float L2 = 0.f, o8[8];
    #pragma unroll
    for (int e = 0; e < 8; ++e) o8[e] = 0.f;
    for (int w = 0; w < 4; ++w) { const float sc = (sm[w][i] > -1e29f) ? expf(sm[w][i] - M2) : 0.f; L2 += sc * sl[w][i];
      #pragma unroll
      for (int e = 0; e < 8; ++e) o8[e] += sc * sacc[w][i][8 * lane + e]; }
    const size_t pidx = ((size_t)tok * A.splits + split) * nh + kvh * G + i;
    if (lane == 0) { A.pm[pidx] = M2; A.pl[pidx] = L2; }
    #pragma unroll
    for (int e = 0; e < 8; ++e) A.pacc[pidx * Q35_HD + 8 * lane + e] = o8[e];
  }
}
void launch_q35_attention(const Q35AttnArgs& A, cudaStream_t st) {
  const int kvh_n = (A.tp == 2) ? (Q35_KVH / 2) : Q35_KVH;
  if (A.k8) launch_k(q35_attention_kernel<true>, dim3(kvh_n, A.splits, A.M), dim3(128), 0, st, A);
  else launch_k(q35_attention_kernel<false>, dim3(kvh_n, A.splits, A.M), dim3(128), 0, st, A); }



// One block handles the same pair of heads as the general reduction.
template <int Splits, bool HeadFirst>
__device__ __forceinline__ float q35_prefill_combine_fixed(const Q35CombineArgs& A, int tok,
                                                           int blk, int tid, int head, int d) {
  static_assert(Splits == 31 || Splits == 42);
  __shared__ float scales[2][Splits], denominators[2];
  float partial[Splits];
  const int nh = (A.tp == 2) ? (Q35_NH / 2) : Q35_NH;
  const size_t first = (size_t)tok * A.splits * nh;
  #pragma unroll
  for (int s = 0; s < Splits; ++s)
    partial[s] = HeadFirst ? A.pacc[((size_t(tok) * nh + head) * A.splits + s) * Q35_HD + d]
                           : A.pacc[(first + s * nh + head) * Q35_HD + d];

  if (tid < 64) {
    const int h = tid >> 5, lane = tid & 31;
    const size_t offset = HeadFirst ? (size_t(tok) * nh + 2 * blk + h) * A.splits + lane
                                    : first + lane * nh + 2 * blk + h;
    const int split_stride = HeadFirst ? 1 : nh;
    float maxima[2] = {-1e30f, -1e30f}, sums[2] = {}, products[2];
    #pragma unroll
    for (int part = 0; part < (Splits + 31) / 32; ++part) {
      if (lane + 32 * part < Splits) {
        maxima[part] = A.pm[offset + 32 * part * split_stride];
        sums[part] = A.pl[offset + 32 * part * split_stride];
      }
    }
    float largest = fmaxf(maxima[0], maxima[1]);
    #pragma unroll
    for (int delta = 16; delta; delta /= 2)
      largest = fmaxf(largest, __shfl_xor_sync(0xffffffffu, largest, delta));
    largest = fmaxf(-1e30f, largest);
    #pragma unroll
    for (int part = 0; part < (Splits + 31) / 32; ++part) {
      const float sc = maxima[part] > -1e29f ? expf(maxima[part] - largest) : 0.f;
      if (lane + 32 * part < Splits) scales[h][lane + 32 * part] = sc;
      products[part] = __fmul_rn(sc, sums[part]);
    }
    float denominator = 0.f;
    #pragma unroll
    for (int s = 0; s < Splits; ++s)
      denominator = __fadd_rn(denominator, __shfl_sync(0xffffffffu, products[s / 32], s % 32));
    if (lane == 0) denominators[h] = __fadd_rn(denominator, 0.f);
  }
  __syncthreads();
  const int h = head - 2 * blk;
  float output = 0.f;
  #pragma unroll
  for (int s = 0; s < Splits; ++s)
    output = __fadd_rn(output, __fmul_rn(scales[h][s], partial[s]));
  // Match the sign of zero after the general path processes padded splits.
  return __fdiv_rn(__fadd_rn(output, 0.f), denominators[h]);
}

template <bool Fixed = false, bool HeadFirst = false>
__global__ void __launch_bounds__(512) q35_combine_kernel(Q35CombineArgs A) {
  __shared__ float buf[512]; __shared__ unsigned s_amax;
  const int nh = (A.tp == 2) ? (Q35_NH / 2) : Q35_NH;
  const int blk = blockIdx.x, tok = blockIdx.y, tid = threadIdx.x, e = blk * 512 + tid, head = e / Q35_HD, d = e % Q35_HD;
  const int8_t c_si = A.sg_in[e];
  pdl_wait(); pdl_trigger();
  float y;
  int S = A.splits;                                                        
  if (A.splits_short > 0) { const int dp = A.wk ? (int)A.wk[tok] : tok; if (*A.d_pos + dp + 1 < A.long_len) S = A.splits_short; }
  if constexpr (Fixed) {
    y = S == 31 ? q35_prefill_combine_fixed<31, HeadFirst>(A, tok, blk, tid, head, d)
                : q35_prefill_combine_fixed<42, HeadFirst>(A, tok, blk, tid, head, d);
    #if !YSKN_KVX_ROT
    if (!A.kvx.enabled) y = rbf(y);
    #endif
  } else if (S <= 32) {                                                    
    
    __shared__ float s_sc[2][32], s_L[2];                                  
    float pa[32];
    #pragma unroll
    for (int s = 0; s < 32; ++s) pa[s] = s < S ? A.pacc[(((size_t)tok * A.splits + s) * nh + head) * Q35_HD + d] : 0.f;
    if (tid < 64) {                                                        
      const int hh = tid >> 5, sp = tid & 31; const size_t p = ((size_t)tok * A.splits + sp) * nh + blk * 2 + hh;
      const float pmv = sp < S ? A.pm[p] : -1e30f, plv = sp < S ? A.pl[p] : 0.f;
      float M2 = pmv;                                                      
      for (int o2 = 16; o2; o2 >>= 1) M2 = fmaxf(M2, __shfl_xor_sync(0xffffffffu, M2, o2));
      M2 = fmaxf(-1e30f, M2);
      const float sc = (pmv > -1e29f) ? expf(pmv - M2) : 0.f;
      s_sc[hh][sp] = sc;
      float L2 = 0.f;                                                      
      for (int k = 0; k < 32; ++k) L2 += __shfl_sync(0xffffffffu, sc, k) * __shfl_sync(0xffffffffu, plv, k);
      if (sp == 0) s_L[hh] = L2;
    }
    __syncthreads();
    const int hh = head - blk * 2; float o = 0.f;
    #pragma unroll
    for (int s = 0; s < 32; ++s) o += s_sc[hh][s] * pa[s];
    #if YSKN_KVX_ROT
    y = __fdiv_rn(o, s_L[hh]);
#else
    y = A.kvx.enabled ? __fdiv_rn(o, s_L[hh]) : rbf(__fdiv_rn(o, s_L[hh]));
#endif
  } else if (S <= 64) {                                           
    __shared__ float s_sc2[2][64], s_L2[2];
    float pa[64];
    #pragma unroll
    for (int s = 0; s < 64; ++s) pa[s] = s < S ? A.pacc[(((size_t)tok * A.splits + s) * nh + head) * Q35_HD + d] : 0.f;
    if (tid < 64) {
      const int hh = tid >> 5, sp = tid & 31;
      const size_t p0 = ((size_t)tok * A.splits + sp) * nh + blk * 2 + hh, p1 = ((size_t)tok * A.splits + sp + 32) * nh + blk * 2 + hh;
      const float pm0 = A.pm[p0], pl0 = A.pl[p0];
      const float pm1 = sp + 32 < S ? A.pm[p1] : -1e30f, pl1 = sp + 32 < S ? A.pl[p1] : 0.f;
      float M2 = fmaxf(pm0, pm1);
      for (int o2 = 16; o2; o2 >>= 1) M2 = fmaxf(M2, __shfl_xor_sync(0xffffffffu, M2, o2));
      M2 = fmaxf(-1e30f, M2);
      const float sc0 = (pm0 > -1e29f) ? expf(pm0 - M2) : 0.f, sc1 = (pm1 > -1e29f) ? expf(pm1 - M2) : 0.f;
      s_sc2[hh][sp] = sc0; s_sc2[hh][sp + 32] = sc1;
      float L2 = 0.f;                                                      
      for (int k = 0; k < 32; ++k) L2 += __shfl_sync(0xffffffffu, sc0, k) * __shfl_sync(0xffffffffu, pl0, k);
      for (int k = 0; k < 32; ++k) L2 += __shfl_sync(0xffffffffu, sc1, k) * __shfl_sync(0xffffffffu, pl1, k);
      if (sp == 0) s_L2[hh] = L2;
    }
    __syncthreads();
    const int hh = head - blk * 2; float o = 0.f;
    #pragma unroll
    for (int s = 0; s < 64; ++s) o += s_sc2[hh][s] * pa[s];
    #if YSKN_KVX_ROT
    y = __fdiv_rn(o, s_L2[hh]);
#else
    y = A.kvx.enabled ? __fdiv_rn(o, s_L2[hh]) : rbf(__fdiv_rn(o, s_L2[hh]));
#endif
  } else {
    float M2 = -1e30f; for (int s = 0; s < A.splits; ++s) M2 = fmaxf(M2, A.pm[((size_t)tok * A.splits + s) * nh + head]);
    float L2 = 0.f, o = 0.f;
    for (int s = 0; s < A.splits; ++s) { const size_t p = ((size_t)tok * A.splits + s) * nh + head; const float sc = (A.pm[p] > -1e29f) ? expf(A.pm[p] - M2) : 0.f;
      L2 += sc * A.pl[p]; o += sc * A.pacc[p * Q35_HD + d]; }
    #if YSKN_KVX_ROT
    y = __fdiv_rn(o, L2);
#else
    y = A.kvx.enabled ? __fdiv_rn(o, L2) : rbf(__fdiv_rn(o, L2));
#endif
  }
  if (A.kvx.enabled) {
    const int kvh = head / (Q35_NH / Q35_KVH);
    y = rbf(yskn_kvx::kvx_combine_restore_v(y, head, kvh, d, A.kvx, buf));
  } else {
#if YSKN_KVX_ROT
    y=rbf(kvx_rotate(y,buf,true));
#endif
  }
  const float sg = rbf(q35_sigmoid(bf2f(A.gate16[((size_t)tok * nh + head) * Q35_HD + d])));
  const float y2 = rbf(__fmul_rn(y, sg));
  if (A.x_out) A.x_out[(size_t)tok * (nh * Q35_HD) + e] = f2bf(y2);
  if (tid == 0) s_amax = 0u;
  buf[tid] = __fmul_rn(y2, (float)c_si);
  __syncthreads();
  a8_group512_tail(buf, &s_amax, A.lo ? A.qx + (size_t)blk * 4096 : A.qx + (size_t)tok * (nh * Q35_HD) + blk * 512, A.alpha + (size_t)tok * (nh * Q35_HD / 512) + blk, A.lo ? tok : -1);
}


__global__ void __launch_bounds__(512) q35_kz_combine_kernel(Q35CombineArgs A, float* dbg) {
  __shared__ float buf[512]; __shared__ unsigned s_amax;
  const int nh = (A.tp == 2) ? (Q35_NH / 2) : Q35_NH;
  const int blk = blockIdx.x, tok = blockIdx.y, tid = threadIdx.x, e = blk * 512 + tid, head = e / Q35_HD, d = e % Q35_HD;
  const int8_t c_si = A.sg_in[e];
  pdl_wait(); pdl_trigger();
  int S = A.splits;
  if (A.splits_short > 0) { const int dp = A.wk ? (int)A.wk[tok] : tok; if (*A.d_pos + dp + 1 < A.long_len) S = A.splits_short; }
  int RN = KZ_NONE, RD = KZ_NONE; float aN = 0.f, aD = 0.f;
  for (int s = 0; s < S; ++s) {
    const size_t p = ((size_t)tok * A.splits + s) * nh + head;
    const unsigned pk = __float_as_uint(A.pm[p]);
    if (pk == 0x80008000u) continue;
    const int xn = (int)(short)(pk >> 16), xd = (int)(short)(pk & 0xffffu);
    float rs, vs; bool use; kz_ref(RN, xn, rs, vs, use);
    if (rs != 1.f) aN = __fmul_rn(aN, rs);
    if (use) aN = __fadd_rn(aN, __fmul_rn(A.pacc[p * Q35_HD + d], vs));
    kz_ref(RD, xd, rs, vs, use);
    if (rs != 1.f) aD = __fmul_rn(aD, rs);
    if (use) aD = __fadd_rn(aD, __fmul_rn(A.pl[p], vs));
  }
  const float o = __fmul_rn(__fdiv_rn(aN, aD), kz_p2(RN - RD));
  if (dbg) dbg[((size_t)tok * nh + head) * Q35_HD + d] = o;
  const float y = rbf(o);
  const float sg = rbf(q35_sigmoid(bf2f(A.gate16[((size_t)tok * nh + head) * Q35_HD + d])));
  const float y2 = rbf(__fmul_rn(y, sg));
  if (A.x_out) A.x_out[(size_t)tok * (nh * Q35_HD) + e] = f2bf(y2);
  if (tid == 0) s_amax = 0u;
  buf[tid] = __fmul_rn(y2, (float)c_si);
  __syncthreads();
  a8_group512_tail(buf, &s_amax, A.lo ? A.qx + (size_t)blk * 4096 : A.qx + (size_t)tok * (nh * Q35_HD) + blk * 512, A.alpha + (size_t)tok * (nh * Q35_HD / 512) + blk, A.lo ? tok : -1);
}
void launch_q35_kz_combine(const Q35CombineArgs& A, float* dbg, cudaStream_t st) {
  const int nh = (A.tp == 2) ? (Q35_NH / 2) : Q35_NH;
  launch_k(q35_kz_combine_kernel, dim3(nh * Q35_HD / 512, A.M), dim3(512), 0, st, A, dbg);
}
void launch_q35_head_first_combine(const Q35CombineArgs& A, cudaStream_t st) {
  const int nh = (A.tp == 2) ? (Q35_NH / 2) : Q35_NH;
  const dim3 blocks(nh * Q35_HD / 512, A.M);
  launch_k(q35_combine_kernel<true,true>, blocks, dim3(512), 0, st, A);
}
__global__ void __launch_bounds__(512) q35_combine_kvx_pf_kernel(Q35CombineArgs A) {
  __shared__ float s_x[16][512];
  __shared__ float buf[512];
  __shared__ float s_sc2[2][64], s_L2[2];
  __shared__ unsigned s_amax;

  const int nh   = (A.tp == 2) ? (Q35_NH / 2) : Q35_NH;
  const int blk  = blockIdx.x;
  const int t0   = blockIdx.y * 16;
  const int nt   = min(16, A.M - t0);
  const int tid  = threadIdx.x;
  const int half = tid & ~255;
  const int e    = blk * 512 + tid;
  const int head = e / Q35_HD;
  const int d    = e % Q35_HD;
  const int kvh  = head / (Q35_NH / Q35_KVH);
  const int8_t c_si = A.sg_in[e];

  pdl_wait(); pdl_trigger();
  const int base_pos = *A.d_pos;
  const bool has_post = (A.kvx.flags & yskn_kvx::KVX_FLAG_POST_COMPAND) != 0u && A.kvx.d_go_post != nullptr;
  const yskn_kvx::KvxProfile vp = (yskn_kvx::KvxProfile)__ldg(A.kvx.d_v_prof + kvh);
  const float gop = has_post ? __ldg(A.kvx.d_go_post + kvh * 256 + d) : 1.0f;

  // Phase 1: Split-K Softmax reduction + Inverse FWHT + Inverse Post-Companding
  for (int u = 0; u < nt; ++u) {
    const int tok = t0 + u;
    int S = A.splits;
    if (A.splits_short > 0) {
      const int dp = A.wk ? (int)A.wk[tok] : tok;
      if (base_pos + dp + 1 < A.long_len) S = A.splits_short;
    }
    float y;
    if (S <= 32) {
      float pa[32];
      #pragma unroll
      for (int s = 0; s < 32; ++s) pa[s] = s < S ? A.pacc[(((size_t)tok * A.splits + s) * nh + head) * Q35_HD + d] : 0.f;
      if (tid < 64) {
        const int hh = tid >> 5, sp = tid & 31;
        const size_t p = ((size_t)tok * A.splits + sp) * nh + blk * 2 + hh;
        const float pmv = sp < S ? A.pm[p] : -1e30f, plv = sp < S ? A.pl[p] : 0.f;
        float M2 = pmv;
        for (int o2 = 16; o2; o2 >>= 1) M2 = fmaxf(M2, __shfl_xor_sync(0xffffffffu, M2, o2));
        M2 = fmaxf(-1e30f, M2);
        const float sc = (pmv > -1e29f) ? expf(pmv - M2) : 0.f;
        s_sc2[hh][sp] = sc;
        float L2 = 0.f;
        for (int k = 0; k < 32; ++k) L2 += __shfl_sync(0xffffffffu, sc, k) * __shfl_sync(0xffffffffu, plv, k);
        if (sp == 0) s_L2[hh] = L2;
      }
      __syncthreads();
      const int hh = head - blk * 2;
      float o = 0.f;
      #pragma unroll
      for (int s = 0; s < 32; ++s) o += s_sc2[hh][s] * pa[s];
      y = __fdiv_rn(o, s_L2[hh]);
    } else if (S <= 64) {
      float pa[64];
      #pragma unroll
      for (int s = 0; s < 64; ++s) pa[s] = s < S ? A.pacc[(((size_t)tok * A.splits + s) * nh + head) * Q35_HD + d] : 0.f;
      if (tid < 64) {
        const int hh = tid >> 5, sp = tid & 31;
        const size_t p0 = ((size_t)tok * A.splits + sp) * nh + blk * 2 + hh;
        const size_t p1 = ((size_t)tok * A.splits + sp + 32) * nh + blk * 2 + hh;
        const float pm0 = A.pm[p0], pl0 = A.pl[p0];
        const float pm1 = sp + 32 < S ? A.pm[p1] : -1e30f, pl1 = sp + 32 < S ? A.pl[p1] : 0.f;
        float M2 = fmaxf(pm0, pm1);
        for (int o2 = 16; o2; o2 >>= 1) M2 = fmaxf(M2, __shfl_xor_sync(0xffffffffu, M2, o2));
        M2 = fmaxf(-1e30f, M2);
        const float sc0 = (pm0 > -1e29f) ? expf(pm0 - M2) : 0.f;
        const float sc1 = (pm1 > -1e29f) ? expf(pm1 - M2) : 0.f;
        s_sc2[hh][sp] = sc0;
        s_sc2[hh][sp + 32] = sc1;
        float L2 = 0.f;
        for (int k = 0; k < 32; ++k) L2 += __shfl_sync(0xffffffffu, sc0, k) * __shfl_sync(0xffffffffu, pl0, k);
        for (int k = 0; k < 32; ++k) L2 += __shfl_sync(0xffffffffu, sc1, k) * __shfl_sync(0xffffffffu, pl1, k);
        if (sp == 0) s_L2[hh] = L2;
      }
      __syncthreads();
      const int hh = head - blk * 2;
      float o = 0.f;
      #pragma unroll
      for (int s = 0; s < 64; ++s) o += s_sc2[hh][s] * pa[s];
      y = __fdiv_rn(o, s_L2[hh]);
    } else {
      float M2 = -1e30f;
      for (int s = 0; s < A.splits; ++s) M2 = fmaxf(M2, A.pm[((size_t)tok * A.splits + s) * nh + head]);
      float L2 = 0.f, o = 0.f;
      for (int s = 0; s < A.splits; ++s) {
        const size_t p = ((size_t)tok * A.splits + s) * nh + head;
        const float sc = (A.pm[p] > -1e29f) ? expf(A.pm[p] - M2) : 0.f;
        L2 += sc * A.pl[p];
        o  += sc * A.pacc[p * Q35_HD + d];
      }
      y = __fdiv_rn(o, L2);
    }
    __syncthreads();
    if (has_post) {
      y = yskn_kvx::kvx_fwht_adaptive_halfblk(y, vp == yskn_kvx::KVX_PROF_4444, buf);
      y = __fmul_rn(y, gop);
    } else {
      y = yskn_kvx::kvx_fwht64_halfblk(y, buf);
    }
    s_x[u][tid] = y;
    __syncthreads();
  }

  // Phase 2: 16-Token Register-Tiled Inverse KLT Matmul (16x L2/DRAM reuse, bit-exact k = 0..255!)
  float acc[16];
  #pragma unroll
  for (int u = 0; u < 16; ++u) acc[u] = 0.f;
  const uint16_t* U_ptr = A.kvx.d_uv_inv + (size_t)kvh * 65536;
  if ((A.kvx.flags & yskn_kvx::KVX_FLAG_BASIS_Q14) != 0u) {
    const int16_t* U_q14 = reinterpret_cast<const int16_t*>(U_ptr);
    for (int k = 0; k < 256; ++k) {
      const float ukd = (float)__ldg(U_q14 + k * 256 + d) * (1.0f / 16384.0f);
      #pragma unroll
      for (int u = 0; u < 16; ++u) {
        if (u < nt) acc[u] = __fmaf_rn(s_x[u][half + k], ukd, acc[u]);
      }
    }
  } else {
    for (int k = 0; k < 256; ++k) {
      const float ukd = yskn_kvx::kvx_bf16_bits_to_f32(__ldg(U_ptr + k * 256 + d));
      #pragma unroll
      for (int u = 0; u < 16; ++u) {
        if (u < nt) acc[u] = __fmaf_rn(s_x[u][half + k], ukd, acc[u]);
      }
    }
  }
  __syncthreads();

  // Phase 3: Inverse Gain + Simplex Mean Restore + Output Gate + INT8 Activation Quantization
  const float wo  = __ldg(A.kvx.d_wo_gain  + kvh * 256 + d);
  const float mvr = __ldg(A.kvx.d_mu_v_raw + kvh * 256 + d);
  for (int u = 0; u < nt; ++u) {
    const int tok = t0 + u;
    const float y  = rbf(__fadd_rn(__fmul_rn(acc[u], wo), mvr));
    const float sg = rbf(q35_sigmoid(bf2f(A.gate16[((size_t)tok * nh + head) * Q35_HD + d])));
    const float y2 = rbf(__fmul_rn(y, sg));
    if (A.x_out) A.x_out[(size_t)tok * (nh * Q35_HD) + e] = f2bf(y2);
    if (tid == 0) s_amax = 0u;
    buf[tid] = __fmul_rn(y2, (float)c_si);
    __syncthreads();
    a8_group512_tail(
        buf, &s_amax,
        A.lo ? A.qx + (size_t)blk * 4096 : A.qx + (size_t)tok * (nh * Q35_HD) + blk * 512,
        A.alpha + (size_t)tok * (nh * Q35_HD / 512) + blk,
        A.lo ? tok : -1);
    __syncthreads();
  }
}

void launch_q35_combine(const Q35CombineArgs& A, cudaStream_t st) {
  const int nh = (A.tp == 2) ? (Q35_NH / 2) : Q35_NH;
  if (A.kvx.enabled && A.kvx.mode == yskn_kvx::KVX_MODE_B_SPECT &&
      (A.kvx.flags & yskn_kvx::KVX_FLAG_UV_FUSED_WO) == 0u && !A.wk && A.M >= 16) {
    launch_k(q35_combine_kvx_pf_kernel, dim3(nh * Q35_HD / 512, (A.M + 15) / 16), dim3(512), 0, st, A);
    return;
  }
  const dim3 blocks(nh * Q35_HD / 512, A.M);
  if (A.M == 64 && !A.wk && A.splits == 42 && (!A.splits_short || A.splits_short == 31) && q35_prefill_v2()) {
    launch_k(q35_combine_kernel<true>, blocks, dim3(512), 0, st, A);
  } else {
    launch_k(q35_combine_kernel<false>, blocks, dim3(512), 0, st, A);
  }
}


__global__ void __launch_bounds__(512) q35_mlp_kernel(Q35MlpArgs A) {
  __shared__ float bg[512], bu[512], tg[512], tu[512]; __shared__ unsigned s_amax;
  const int blk = blockIdx.x, tok = blockIdx.y, tid = threadIdx.x, n = blk * 512 + tid;
  const float c_tg = A.tau_g[n], c_tu = A.tau_u[n]; const int8_t c_sg = A.sg_g[n], c_su = A.sg_u[n], c_si = A.sg_in[n];
  pdl_wait(); pdl_trigger();
  if (tid == 0 && A.pf.p[0]) q35_l2pf(A.pf, blk + tok * gridDim.x, gridDim.x * gridDim.y);   
  float vg, vu;
  if (A.xsm.us) { const long long ag = q35_xsm_ld(A.part_g, A.xsm.mode, A.nw_g, A.M, A.F, tok, n), au = q35_xsm_ld(A.part_u, A.xsm.mode, A.nw_u, A.M, A.F, tok, n);
    if (A.xsm.mode == 3) { vg = __fmul_rn(__uint_as_float((unsigned)ag), c_tg); vu = __fmul_rn(__uint_as_float((unsigned)au), c_tu); }
    else { const float2 nrs = q35_xsm_row(A.xsm.us, A.xsm.S, A.xsm.eps, tok);
      vg = __fmul_rn(__fmul_rn(q35_xsm_fin(ag, A.xsm.mode, nrs.x), nrs.y), c_tg); vu = __fmul_rn(__fmul_rn(q35_xsm_fin(au, A.xsm.mode, nrs.x), nrs.y), c_tu); } }
  else { vg = __fmul_rn(c_tg, q35_combine(A.part_g, A.nw_g, A.M, A.F, tok, n)); vu = __fmul_rn(c_tu, q35_combine(A.part_u, A.nw_u, A.M, A.F, tok, n)); }
  if (tid == 0) s_amax = 0u;
  fwht512_v2(vg, vu, bg, tg, bu, tu);                                      
  const float g = rbf(__fmul_rn(__fmul_rn(vg, 0.044194173824159216f), (float)c_sg));
  const float u0 = __fmul_rn(__fmul_rn(vu, 0.044194173824159216f), (float)c_su);
  const float u = rbf(A.lora_u ? __fadd_rn(u0, A.lora_u[(size_t)tok * A.F + n]) : u0);
  const float x = rbf(__fmul_rn(rbf(q35_silu(g)), u));
  if (A.x_out) A.x_out[(size_t)tok * A.F + n] = f2bf(x);
  bu[tid] = __fmul_rn(x, (float)c_si);                                     
  __syncthreads();
  a8_group512_tail(bu, &s_amax, A.lo ? A.qx + (size_t)blk * 4096 : A.qx + (size_t)tok * A.F + blk * 512, A.alpha + (size_t)tok * (A.F / 512) + blk, A.lo ? tok : -1);
}
void launch_q35_mlp(const Q35MlpArgs& A, cudaStream_t st) {
  if (q35_pf_launch(A.M) && A.xsm.us && A.xsm.mode == 3 && !A.lo && !A.pf.p[0] && !A.lora_u && !A.x_out) {   
    const int tasks = (A.F / 512) * ((A.M + Q35_PF_TPW - 1) / Q35_PF_TPW); launch_k(q35_mlp_pf_kernel, dim3((tasks + 7) / 8), dim3(256), 0, st, A); return; } launch_k(q35_mlp_kernel, dim3(A.F / 512, A.M), dim3(512), 0, st, A); }

__global__ void __launch_bounds__(512) q35_res_norm_xsm_kernel(Q35XsmResArgs A) {
  __shared__ float buf[512]; __shared__ float s_red4[4]; __shared__ unsigned s_amax;
  const int blk = blockIdx.x, tok = blockIdx.y, tid = threadIdx.x, n = blk * 512 + tid;
  float* const hr = A.h + (size_t)tok * Q35_H;
  float c_tau = 0.f, c_h = 0.f; int8_t c_so = 0;
  if (A.part) { c_tau = A.tau[n]; c_so = A.sg_out[n]; c_h = __ldcg(hr + n); }   
  const uint16_t c_w = A.w ? A.w[n] : 0; const int8_t c_si = A.sg_in ? A.sg_in[n] : 0;
  pdl_wait(); pdl_trigger();
  if (tid == 0 && A.pf.p[0]) q35_l2pf(A.pf, blk + tok * gridDim.x, gridDim.x * gridDim.y);   
  float hn;
  if (A.part) {
    const long long acc = q35_xsm_ld(A.part, A.mode, A.nw, A.M, Q35_H, tok, n); const float2 nrs = q35_xsm_row(A.us, nullptr, 0.f, tok);
    buf[tid] = __fmul_rn(q35_xsm_fin(acc, A.mode, nrs.x), c_tau); __syncthreads();
    q35_inv_h512s(buf, (float)c_so);
    const float dy = A.lora_add ? __fadd_rn(buf[tid], A.lora_add[(size_t)tok * Q35_H + n]) : buf[tid];
    hn = rbf(__fadd_rn(c_h, rbf(dy)));
  } else if (A.emb) hn = bf2f(A.emb[(size_t)A.ids[tok] * Q35_H + n]);
  else hn = __ldcg(hr + n);
  hr[n] = hn;
  if (!A.w) return;
  buf[tid] = hn;
  if (tid == 0) s_amax = 0u;
  __syncthreads();
  if (tid < 128) {                                                         
    float acc = 0.f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) { const float x = buf[tid + 128 * j]; acc = __fadd_rn(acc, __fmul_rn(x, x)); }
    for (int o = 16; o; o >>= 1) acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, o));
    if ((tid & 31) == 0) s_red4[tid >> 5] = acc;
  }
  __syncthreads();
  if (tid == 0) { float sb = 0.f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) sb = __fadd_rn(sb, s_red4[w]);
    A.S[(size_t)tok * Q35_SST + blk] = sb; }
  const float u = __fmul_rn(hn, __fadd_rn(1.f, bf2f(c_w)));                 
  if (A.xu) A.xu[(size_t)tok * Q35_H + n] = f2bf(u);                        
  buf[tid] = __fmul_rn(u, (float)c_si);
  __syncthreads();
  a8_group512_tail(buf, &s_amax, A.lo ? A.qx + (size_t)blk * 4096 : A.qx + (size_t)tok * Q35_H + blk * 512, A.alpha + (size_t)tok * (Q35_H / 512) + blk, A.lo ? tok : -1);
}
void launch_q35_res_norm_xsm(const Q35XsmResArgs& A, cudaStream_t st) {
  if (q35_pf_launch(A.M) && A.w && !A.lora_add && (A.part || A.emb) && (!A.part || A.mode == 1) && !A.lo && !A.pf.p[0]) {   
    const int tasks = (Q35_H / 512) * ((A.M + Q35_PF_TPW - 1) / Q35_PF_TPW); launch_k(q35_res_norm_pf_kernel, dim3((tasks + 7) / 8), dim3(256), 0, st, A); return; } launch_k(q35_res_norm_xsm_kernel, dim3(Q35_H / 512, A.M), dim3(512), 0, st, A); }
__global__ void __launch_bounds__(512) q35_xsm_xn_kernel(const float* h, const float* S, const uint16_t* w, float eps, uint16_t* xn) {
  pdl_wait(); pdl_trigger();
  const int tok = blockIdx.y, n = blockIdx.x * 512 + threadIdx.x;
  __shared__ float s_r; if (threadIdx.x == 0) s_r = q35_xsm_r(S + (size_t)tok * Q35_SST, eps);
  __syncthreads(); const float r = s_r;
  xn[(size_t)tok * Q35_H + n] = f2bf(__fmul_rn(__fmul_rn(__ldcg(h + (size_t)tok * Q35_H + n), r), __fadd_rn(1.f, bf2f(w[n]))));
}
void launch_q35_xsm_xn(const float* h, const float* S, const uint16_t* w, float eps, int M, uint16_t* xn, cudaStream_t st) {
  launch_k(q35_xsm_xn_kernel, dim3(Q35_H / 512, M), dim3(512), 0, st, h, S, w, eps, xn); }
__global__ void q35_pick_kernel(const int* idx, const int* ids, int* out, int* out2) {
  pdl_wait(); pdl_trigger();
  if (threadIdx.x == 0) { const int t = ids[idx[0]]; out[0] = t; if (out2) out2[0] = t; }
}
void launch_q35_pick(const int* idx, const int* ids, int* out, int* out2, cudaStream_t st) { launch_k(q35_pick_kernel, dim3(1), dim3(32), 0, st, idx, ids, out, out2); }

__global__ void q35_mtp_log_kernel(const int* top_i, const float* top_v, const int* ids, int* lg_idx, float* lg_val, int* cnt) {
  pdl_wait(); pdl_trigger();
  const int t = threadIdx.x, k = *cnt;
  if (k < 16 && t < 8) { lg_idx[k * 8 + t] = ids[top_i[t]]; lg_val[k * 8 + t] = top_v[t]; }
  __syncthreads();
  if (t == 0) *cnt = k + 1;
}
void launch_q35_mtp_log(const int* top_i, const float* top_v, const int* ids, int* lg_idx, float* lg_val, int* cnt, cudaStream_t st) {
  launch_k(q35_mtp_log_kernel, dim3(1), dim3(32), 0, st, top_i, top_v, ids, lg_idx, lg_val, cnt); }
__global__ void q35_iota_kernel(int* out, int n) { const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) out[i] = i; }
void launch_q35_iota(int* out, int n, cudaStream_t st) { q35_iota_kernel<<<(n + 127) / 128, 128, 0, st>>>(out, n); }


__device__ __forceinline__ uint32_t q35_read_window(const uint32_t* w, uint32_t start, uint32_t width) {   
  const uint32_t idx = start >> 5, sh = start & 31; uint32_t v = w[idx] >> sh;
  if (sh + width > 32) v |= w[idx + 1] << (32 - sh);
  return v & ((1u << width) - 1u);
}
__global__ void __launch_bounds__(512) q35_embed_kernel(Q35EmbArgs A) { pdl_wait(); pdl_trigger();
  __shared__ float buf[Q35_H];
  const int id = A.ids[blockIdx.x], wps = 4 * A.K; const uint32_t* row = A.codes + (size_t)id * (Q35_H / 256) * wps; const float sc = h2f(A.scale16[id]);
  for (int i = threadIdx.x; i < (Q35_H / 256) * 128; i += 512) {
    const int q = i >> 7, j = i & 127; const uint32_t* w = row + q * wps; const uint32_t e = (uint32_t)A.K * (j + 1);
    const uint32_t s = (e >= 12u) ? q35_read_window(w, e - 12u, 12u) : (q35_read_window(w, 0u, e) << (12u - e));
    float v0 = __fmul_rn(h2f(A.lut16[2 * s]), sc), v1 = __fmul_rn(h2f(A.lut16[2 * s + 1]), sc);
    if (A.codes2) {                                                    
      const int wps2 = 4 * A.K2; const uint32_t* w2 = A.codes2 + ((size_t)id * (Q35_H / 256) + q) * wps2; const uint32_t e2 = (uint32_t)A.K2 * (j + 1);
      const uint32_t s2 = (e2 >= 12u) ? q35_read_window(w2, e2 - 12u, 12u) : (q35_read_window(w2, 0u, e2) << (12u - e2)); const float sc2 = h2f(A.scale2[id]);
      v0 = __fadd_rn(v0, __fmul_rn(h2f(A.lut2[2 * s2]), sc2)); v1 = __fadd_rn(v1, __fmul_rn(h2f(A.lut2[2 * s2 + 1]), sc2));
      if (A.codes3) {                                                  
        const int wps3 = 4 * A.K3; const uint32_t* w3 = A.codes3 + ((size_t)id * (Q35_H / 256) + q) * wps3; const uint32_t e3 = (uint32_t)A.K3 * (j + 1);
        const uint32_t s3 = (e3 >= 12u) ? q35_read_window(w3, e3 - 12u, 12u) : (q35_read_window(w3, 0u, e3) << (12u - e3)); const float sc3 = h2f(A.scale3[id]);
        v0 = __fadd_rn(v0, __fmul_rn(h2f(A.lut3[2 * s3]), sc3)); v1 = __fadd_rn(v1, __fmul_rn(h2f(A.lut3[2 * s3 + 1]), sc3));
      }
    }
    buf[q * 256 + 2 * j] = v0; buf[q * 256 + 2 * j + 1] = v1;
  }
  __syncthreads();
  fwht512_blocks(buf, Q35_H / 512);                                    
  for (int i = threadIdx.x; i < Q35_H; i += 512) A.out[(size_t)blockIdx.x * Q35_H + i] = f2bf(__fmul_rn(buf[i], (float)A.signs[i]));
}



__global__ void __launch_bounds__(256) q35_embed_blk_kernel(Q35EmbArgs A) { pdl_wait(); pdl_trigger();
  __shared__ float x[512];
  const int b = blockIdx.x, t = threadIdx.x, id = A.ids[blockIdx.y], wps = 4 * A.K;
  const uint32_t* row = A.codes + (size_t)id * (Q35_H / 256) * wps; const float sc = h2f(A.scale16[id]);
  {
    const int q = 2 * b + (t >> 7), j = t & 127; const uint32_t* w = row + q * wps; const uint32_t e = (uint32_t)A.K * (j + 1);
    const uint32_t s = (e >= 12u) ? q35_read_window(w, e - 12u, 12u) : (q35_read_window(w, 0u, e) << (12u - e));
    float v0 = __fmul_rn(h2f(A.lut16[2 * s]), sc), v1 = __fmul_rn(h2f(A.lut16[2 * s + 1]), sc);
    if (A.codes2) {
      const int wps2 = 4 * A.K2; const uint32_t* w2 = A.codes2 + ((size_t)id * (Q35_H / 256) + q) * wps2; const uint32_t e2 = (uint32_t)A.K2 * (j + 1);
      const uint32_t s2 = (e2 >= 12u) ? q35_read_window(w2, e2 - 12u, 12u) : (q35_read_window(w2, 0u, e2) << (12u - e2)); const float sc2 = h2f(A.scale2[id]);
      v0 = __fadd_rn(v0, __fmul_rn(h2f(A.lut2[2 * s2]), sc2)); v1 = __fadd_rn(v1, __fmul_rn(h2f(A.lut2[2 * s2 + 1]), sc2));
      if (A.codes3) {
        const int wps3 = 4 * A.K3; const uint32_t* w3 = A.codes3 + ((size_t)id * (Q35_H / 256) + q) * wps3; const uint32_t e3 = (uint32_t)A.K3 * (j + 1);
        const uint32_t s3 = (e3 >= 12u) ? q35_read_window(w3, e3 - 12u, 12u) : (q35_read_window(w3, 0u, e3) << (12u - e3)); const float sc3 = h2f(A.scale3[id]);
        v0 = __fadd_rn(v0, __fmul_rn(h2f(A.lut3[2 * s3]), sc3)); v1 = __fadd_rn(v1, __fmul_rn(h2f(A.lut3[2 * s3 + 1]), sc3));
      }
    }
    x[(t >> 7) * 256 + 2 * j] = v0; x[(t >> 7) * 256 + 2 * j + 1] = v1;
  }
  __syncthreads();
  for (int h = 1; h < 512; h <<= 1) {                                    
    const int lo = ((t & ~(h - 1)) << 1) | (t & (h - 1)); const float a = x[lo], c = x[lo + h]; x[lo] = a + c; x[lo + h] = a - c;
    __syncthreads();
  }
  for (int i = t; i < 512; i += 256) {
    const float v = __fmul_rn(x[i], 0.044194173824159216f);
    A.out[(size_t)blockIdx.y * Q35_H + b * 512 + i] = f2bf(__fmul_rn(v, (float)A.signs[b * 512 + i]));
  }
}
__global__ void __launch_bounds__(32) q35_l2pf_kernel(Q35Pf f) {      
  if (threadIdx.x != 0) return;
  for (int s = 0; s < 2; ++s) {
    if (!f.p[s] || !f.n[s]) continue;
    for (unsigned long long o = (unsigned long long)blockIdx.x * 65536ull; o < f.n[s]; o += (unsigned long long)gridDim.x * 65536ull) {
      const unsigned len = (unsigned)((f.n[s] - o < 65536ull ? f.n[s] - o : 65536ull) & ~15ull);
#if !defined(__HIP_PLATFORM_AMD__) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900)   // cp.async.bulk needs sm_90+
      if (len) asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(static_cast<const char*>(f.p[s]) + o), "r"(len) : "memory");
#endif
    }
  }
}
void launch_l2pf(const Q35Pf& f, cudaStream_t st) {
  const unsigned long long n = f.n[0] > f.n[1] ? f.n[0] : f.n[1]; if (!n) return;
  const int g = (int)std::min<unsigned long long>(64ull, (n + 65535ull) / 65536ull);
  q35_l2pf_kernel<<<g, 32, 0, st>>>(f); }
static bool q35_emb1_env() { static const bool v = [] { const char* e = std::getenv("YSKN_Q35_EMB1"); return e && e[0] == '1'; }(); return v; }
void launch_q35_embed(const Q35EmbArgs& A, int M, cudaStream_t st) {
  if (q35_emb1_env()) { launch_k(q35_embed_kernel, dim3(M), dim3(512), 0, st, A); return; }
  launch_k(q35_embed_blk_kernel, dim3(Q35_H / 512, M), dim3(256), 0, st, A); }
__global__ void q35_pos_slices_kernel(const int* base, int* out, int n, int step) { pdl_wait(); pdl_trigger(); const int i = threadIdx.x; if (i < n) out[i] = *base + i * step; }
void launch_q35_pos_slices(const int* base, int* out, int n, int step, cudaStream_t st) { launch_k(q35_pos_slices_kernel, dim3(1), dim3(64), 0, st, base, out, n, step); }

// ---- multi-stream pass (experimental) ------------------------------------------------------------------------------------------
// Separate kernels for a pass that carries the rows of several streams (requests): the containers that hold a stream's state (the
// recurrent state, the conv history, the KV rows) come from per-slot tables, the positions from per-row tables.  The single-request
// kernels above are not changed by them.  A multi-stream pass has at most 16 rows.
__global__ void __launch_bounds__(128) q35_conv_ms_kernel(Q35ConvArgs A, Q35ConvMs X) {
  __shared__ float s_red[4];
  const int slot = blockIdx.x, t = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int kind = slot < Q35_GK ? 0 : (slot < 2 * Q35_GK ? 1 : 2);
  const int head = kind == 0 ? slot : (kind == 1 ? slot - Q35_GK : slot - 2 * Q35_GK);
  const int c = (kind == 0 ? 0 : (kind == 1 ? Q35_GK * Q35_GD : 2 * Q35_GK * Q35_GD)) + head * Q35_GD + tid;
  const uint16_t cw0 = A.conv_w[c * 4], cw1 = A.conv_w[c * 4 + 1], cw2 = A.conv_w[c * 4 + 2], cw3 = A.conv_w[c * 4 + 3];
  const uint16_t* const hist = X.hist[X.ms.slot[t]];                       // row t is row tl of its own stream in this pass
  const int tl = X.ms.tl[t];
  uint16_t hv[3] = {0, 0, 0};
  #pragma unroll
  for (int k = 0; k < 3; ++k) if (tl - 3 + k < 0) hv[k] = __ldcg(hist + (size_t)(tl + k) * Q35_CONV + c);
  uint16_t c_dt = 0, c_al = 0;
  if (kind == 2 && tid == 0) { c_dt = A.dt_bias[head]; c_al = A.A_log[head]; }
  pdl_wait(); pdl_trigger();
  const float w0 = bf2f(cw0), w1 = bf2f(cw1), w2 = bf2f(cw2), w3 = bf2f(cw3);
  auto xin = [&](int r) { return r >= 0 ? bf2f(A.mixed[(size_t)(t - tl + r) * Q35_CONV + c]) : bf2f(hv[r - tl + 3]); };
  const float s1 = xin(tl - 3), s2 = xin(tl - 2), s3 = xin(tl - 1), x = xin(tl);
  const float acc = __fadd_rn(__fadd_rn(__fadd_rn(__fmul_rn(w0, s1), __fmul_rn(w1, s2)), __fmul_rn(w2, s3)), __fmul_rn(w3, x));
  const float act = rbf(q35_silu(rbf(acc)));
  if (kind == 2) {
    A.v[((size_t)t * Q35_GV + head) * Q35_GD + tid] = act;
    if (tid == 0) {
      const float b = A.ab[(size_t)t * 96 + head], a = A.ab[(size_t)t * 96 + 48 + head];
      A.beta[(size_t)t * Q35_GV + head] = rbf(q35_sigmoid(b));
      const float sp_in = __fadd_rn(a, bf2f(c_dt));
      const float sp = q35_softplus(sp_in);
      A.g[(size_t)t * Q35_GV + head] = __fmul_rn(-q35_exp(bf2f(c_al)), sp);
    }
  } else {
    float ss = __fmul_rn(act, act);
    for (int o = 16; o; o >>= 1) ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, o));
    if (lane == 0) s_red[warp] = ss;
    __syncthreads();
    const float tot = __fadd_rn(__fadd_rn(__fadd_rn(s_red[0], s_red[1]), s_red[2]), s_red[3]);
    const float y = __fmul_rn(act, q35_rsqrt(__fadd_rn(tot, 1e-6f)));
    if (kind == 0) A.q[((size_t)t * Q35_GK + head) * Q35_GD + tid] = __fmul_rn(y, 0.08838834764831845f);
    else A.k[((size_t)t * Q35_GK + head) * Q35_GD + tid] = y;
  }
}
void launch_q35_conv_ms(const Q35ConvArgs& A, const Q35ConvMs& X, cudaStream_t st) {
  if (A.M < 1 || A.M > 16 || !X.ms.slot || !X.ms.tl || !X.hist) throw std::runtime_error("launch_q35_conv_ms: 1..16 rows and the stream tables");
  launch_k(q35_conv_ms_kernel, dim3(2 * Q35_GK + Q35_GV, A.M), dim3(128), 0, st, A, X); }

__global__ void __launch_bounds__(128) q35_state_ms_kernel(Q35StateArgs A, Q35StateMs X) {



  __shared__ float sk[2][Q35_GD], sq[2][Q35_GD], skv[2][4][32], so[2][4][32];
  const int h = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, j = blockIdx.y * 32 + lane, kh = h / (Q35_GV / Q35_GK);
  // The CTAs with blockIdx.z = r hold the stream whose first row in this pass is row r (ms.len[r] rows of that
  // stream, one after the other; 0 when row r is not a first row).  The first row is committed inside the pass.  Before it, the rows
  // of the previous pass that the stream accepted afterwards (ms.pendn[r] rows from row ms.pend0[r] of that pass, kept in pk / pv /
  // pbeta / pg) go into the state: the same updates in the same order as a replay right after that pass.
  const int r0 = (int)blockIdx.z, Mx = X.ms.len[r0], np = X.ms.pendn[r0], p0 = X.ms.pend0[r0];
  const int ncx = Mx > 0 ? 1 : 0;
  if (Mx + np == 0) { pdl_wait(); pdl_trigger(); return; }
  float* const Sp = X.S[X.ms.slot[r0]] + (size_t)h * Q35_GD * Q35_GD;
  uint16_t* const hist = X.hist[X.ms.slot[r0]];
  float s[32];
  #pragma unroll
  for (int r = 0; r < 32; ++r) s[r] = __ldcg(Sp + (size_t)(warp * 32 + r) * Q35_GD + j);
  pdl_wait(); pdl_trigger();
  if (ncx > 0) {
    const int gt = (blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x + tid;
    if (gt < Q35_CONV) { const int n = ncx; uint16_t o[3], nw[3];
      #pragma unroll
      for (int k = 0; k < 3; ++k) o[k] = hist[(size_t)k * Q35_CONV + gt];
      #pragma unroll
      for (int k = 0; k < 3; ++k) { const int r = n - 3 + k; nw[k] = r >= 0 ? A.mixed[(size_t)(r0 + r) * Q35_CONV + gt] : o[3 + r]; }
      #pragma unroll
      for (int k = 0; k < 3; ++k) hist[(size_t)k * Q35_CONV + gt] = nw[k]; }
  }
  // steps: the np accepted rows of the previous pass (they change the state only), then the Mx rows of this pass.  The state is
  // stored after step np + ncx: after the first row of this pass, or after the last accepted row when the stream has no row here.
  auto ld = [&](int i, float& k, float& q, float& g, float& b, float& v) {
    if (i < np) { const int t = p0 + i;
      k = X.pk[((size_t)t * Q35_GK + kh) * Q35_GD + tid]; q = 0.f;
      g = X.pg[(size_t)t * Q35_GV + h]; b = X.pbeta[(size_t)t * Q35_GV + h]; v = X.pv[((size_t)t * Q35_GV + h) * Q35_GD + j]; return; }
    const int t = r0 + i - np;
    k = A.k[((size_t)t * Q35_GK + kh) * Q35_GD + tid]; q = A.q[((size_t)t * Q35_GK + kh) * Q35_GD + tid];
    g = A.g[(size_t)t * Q35_GV + h]; b = A.beta[(size_t)t * Q35_GV + h]; v = A.v[((size_t)t * Q35_GV + h) * Q35_GD + j]; };
  const int T = np + Mx;
  float nk = 0.f, nq = 0.f, ng = 0.f, nb = 0.f, nv = 0.f;
  if (T > 0) ld(0, nk, nq, ng, nb, nv);
  for (int i = 0; i < T; ++i) {
    const int pb = i & 1;
    sk[pb][tid] = nk; sq[pb][tid] = nq;
    const float eg = q35_exp(ng), bt = nb, vj = nv;
    if (i + 1 < T) ld(i + 1, nk, nq, ng, nb, nv);
    __syncthreads();
    if (i > np && warp == 0) { const int qb = pb ^ 1;
      A.core[((size_t)(r0 + i - np - 1) * Q35_GV + h) * Q35_GD + j] = rbf(__fadd_rn(__fadd_rn(__fadd_rn(so[qb][0][lane], so[qb][1][lane]), so[qb][2][lane]), so[qb][3][lane])); }
    float kv = 0.f;
    #pragma unroll
    for (int r = 0; r < 32; ++r) { s[r] = __fmul_rn(s[r], eg); kv = __fadd_rn(kv, __fmul_rn(s[r], sk[pb][warp * 32 + r])); }
    skv[pb][warp][lane] = kv;
    __syncthreads();
    const float d = __fmul_rn(__fsub_rn(vj, __fadd_rn(__fadd_rn(__fadd_rn(skv[pb][0][lane], skv[pb][1][lane]), skv[pb][2][lane]), skv[pb][3][lane])), bt);
    float o = 0.f;
    #pragma unroll
    for (int r = 0; r < 32; ++r) { s[r] = __fadd_rn(s[r], __fmul_rn(sk[pb][warp * 32 + r], d)); o = __fadd_rn(o, __fmul_rn(s[r], sq[pb][warp * 32 + r])); }
    so[pb][warp][lane] = o;
    if (i + 1 == np + ncx) {
      #pragma unroll
      for (int r = 0; r < 32; ++r) Sp[(size_t)(warp * 32 + r) * Q35_GD + j] = s[r];
    }
  }
  __syncthreads();
  if (Mx > 0 && warp == 0) { const int qb = (T - 1) & 1;
    A.core[((size_t)(r0 + Mx - 1) * Q35_GV + h) * Q35_GD + j] = rbf(__fadd_rn(__fadd_rn(__fadd_rn(so[qb][0][lane], so[qb][1][lane]), so[qb][2][lane]), so[qb][3][lane])); }
}
void launch_q35_state_ms(const Q35StateArgs& A, const Q35StateMs& X, cudaStream_t st) {
  if (A.M < 1 || A.M > 16 || !X.ms.slot || !X.ms.len || !X.ms.pend0 || !X.ms.pendn || !X.S || !X.hist)
    throw std::runtime_error("launch_q35_state_ms: 1..16 rows and the stream tables");
  launch_k(q35_state_ms_kernel, dim3(Q35_GV, Q35_GD / 32, A.M), dim3(128), 0, st, A, X); }

// the history (the last three mixed rows) of the streams that accepted rows after the pass.  One CTA set per recurrent layer and
// group; the same rule as the history update of the state kernel.
__global__ void __launch_bounds__(256) q35_ms_hist_kernel(Q35MsHistArgs A) {
  pdl_wait(); pdl_trigger();
  const int l = blockIdx.x, g = blockIdx.y;
  const int slot = A.grp[3 * g], row0 = A.grp[3 * g + 1], n = A.grp[3 * g + 2];
  if (n <= 0) return;
  uint16_t* const hist = A.hist[l][slot]; const uint16_t* const mixed = A.mixed[l] + (size_t)row0 * Q35_CONV;
  for (int c = blockIdx.z * blockDim.x + threadIdx.x; c < Q35_CONV; c += gridDim.z * blockDim.x) {
    uint16_t o[3], nw[3];
    #pragma unroll
    for (int k = 0; k < 3; ++k) o[k] = hist[(size_t)k * Q35_CONV + c];
    #pragma unroll
    for (int k = 0; k < 3; ++k) { const int r = n - 3 + k; nw[k] = r >= 0 ? mixed[(size_t)r * Q35_CONV + c] : o[3 + r]; }
    #pragma unroll
    for (int k = 0; k < 3; ++k) hist[(size_t)k * Q35_CONV + c] = nw[k];
  }
}
void launch_q35_ms_hist(const Q35MsHistArgs& A, cudaStream_t st) {
  if (A.layers < 1 || A.groups < 1) return;
  launch_k(q35_ms_hist_kernel, dim3(A.layers, A.groups, 8), dim3(256), 0, st, A); }

__global__ void __launch_bounds__(512) q35_attn_post_ms_kernel(Q35AttnPostArgs A, Q35AttnPostMs X) {
  __shared__ float buf[512], s_red[16];
  const int blk = blockIdx.x, tok = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const float* part; const float* tau; const int8_t* sg; int nw, N, n;
  if (blk < Q35_NH) { part = A.part_q; tau = A.tau_q; nw = A.nw_q; N = 2 * Q35_NH * Q35_HD; n = blk * 512 + tid; sg = A.sg_q + blk * 512; }
  else if (blk < Q35_NH + 2) { part = A.part_k; tau = A.tau_k; nw = A.nw_k; N = Q35_KVH * Q35_HD; n = (blk - Q35_NH) * 512 + tid; sg = A.sg_k + (blk - Q35_NH) * 512; }
  else { part = A.part_v; tau = A.tau_v; nw = A.nw_v; N = Q35_KVH * Q35_HD; n = (blk - Q35_NH - 2) * 512 + tid; sg = A.sg_v + (blk - Q35_NH - 2) * 512; }
  const int d = tid & (Q35_HD - 1);
  const float c_tau = tau[n]; const int8_t c_sg = sg[tid]; const uint16_t c_nw = blk < Q35_NH + 2 ? (blk < Q35_NH ? A.qn_w : A.kn_w)[d] : 0;
  pdl_wait(); pdl_trigger();
  if (tid == 0 && A.pf.p[0]) q35_l2pf(A.pf, blk + tok * gridDim.x, gridDim.x * gridDim.y);
  const int pos = X.ms.pos[tok];                                           // the row's own position in its stream
  long long acc = 0; float2 nrs = make_float2(0.f, 0.f);
  if (A.xsm.us) { acc = q35_xsm_ld(part, A.xsm.mode, nw, A.M, N, tok, n); if (A.xsm.mode != 3) nrs = q35_xsm_row(A.xsm.us, A.xsm.S, A.xsm.eps, tok); }
  buf[tid] = A.xsm.us ? (A.xsm.mode == 3 ? __fmul_rn(__uint_as_float((unsigned)acc), c_tau) : __fmul_rn(__fmul_rn(q35_xsm_fin(acc, A.xsm.mode, nrs.x), nrs.y), c_tau))
                      : __fmul_rn(c_tau, q35_combine(part, nw, A.M, N, tok, n)); __syncthreads();
  q35_inv_h512s(buf, (float)c_sg);
  const float* lptr = blk < Q35_NH ? A.lora_q : (blk < Q35_NH + 2 ? A.lora_k : A.lora_v);
  const float y = rbf(lptr ? __fadd_rn(buf[tid], lptr[(size_t)tok * N + n]) : buf[tid]);
  if (blk >= Q35_NH + 2) {
    const int kvh = (blk - Q35_NH - 2) * 2 + (tid >> 8);
    if (A.kvx.enabled && X.vp && X.vps_bf16) {
      const int sl = X.ms.slot[tok];
      const int kvh0 = (blk - Q35_NH - 2) * 2;
      const size_t row0 = (size_t)(kvh0 + 0) * A.max_ctx + pos;
      const size_t row1 = (size_t)(kvh0 + 1) * A.max_ctx + pos;
      yskn_kvx::KvxLayerDesc L = A.kvx;
      L.d_vsink = X.vsink ? X.vsink[sl] : nullptr;
      L.d_vring = X.vring ? X.vring[sl] : nullptr;
      L.ring_mask = 0;
      __syncthreads();
      yskn_kvx::kvx_post_encode_store_v(y, kvh0, row0, row1, 128, L, buf, X.vp[sl], X.vps_bf16[sl], pos, pos, tok);
      return;
    }
    if (A.v8) {
      float vy=y;
#if YSKN_KVX_ROT
      vy=kvx_rotate(vy,buf,false);
#endif
      { const bool own = !A.vstg; const int sl = own ? X.ms.slot[tok] : 0;      // not staged: the stream's own container
        q35_kv8_store(vy, own ? X.v8[sl] : A.v8, own ? X.vs[sl] : A.vs, q35_kvrow(A.vstg,A.max_ctx,kvh,pos,tok),d); } return; }
    A.vc[((size_t)kvh * A.max_ctx + pos) * Q35_HD + d] = q35_f2kv16(y, A.kv_fp16);
    return;
  }
  if (blk < Q35_NH && tid >= Q35_HD) A.gate16[((size_t)tok * Q35_NH + blk) * Q35_HD + d] = f2bf(y);
  float ss = __fmul_rn(y, y);
  for (int o = 16; o; o >>= 1) ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, o));
  if (lane == 0) s_red[warp] = ss;
  __syncthreads();
  const int w0 = (tid >> 8) * 8; float tot = 0.f;
  for (int w = 0; w < 8; ++w) tot = __fadd_rn(tot, s_red[w0 + w]);
  const float r = q35_rsqrt(__fadd_rn(__fdiv_rn(tot, (float)Q35_HD), A.eps));
  const float xn = rbf(__fmul_rn(__fmul_rn(y, r), __fadd_rn(1.f, bf2f(c_nw))));
  buf[tid] = xn;
  __syncthreads();
  float out = xn;
  if (d < Q35_RD / 2) { const float2 cs = A.rope[(size_t)pos * (Q35_RD / 2) + d];
    out = rbf(__fadd_rn(rbf(__fmul_rn(xn, cs.x)), rbf(__fmul_rn(-buf[tid + Q35_RD / 2], cs.y)))); }
  else if (d < Q35_RD) { const float2 cs = A.rope[(size_t)pos * (Q35_RD / 2) + d - Q35_RD / 2];
    out = rbf(__fadd_rn(rbf(__fmul_rn(xn, cs.x)), rbf(__fmul_rn(buf[tid - Q35_RD / 2], cs.y)))); }
  if (A.kvx.enabled && X.kp && X.kps_bf16) {
    __syncthreads();
    if (blk < Q35_NH) {
      const int head = blk;
      const int kvh  = head / (Q35_NH / Q35_KVH);
      out = yskn_kvx::kvx_post_transform_q(out, head, kvh, d, A.kvx, buf);
      if (tid < Q35_HD) A.q16[((size_t)tok * Q35_NH + head) * Q35_HD + d] = f2bf(out);
    } else {
      const int sl = X.ms.slot[tok];
      const int kvh0 = (blk - Q35_NH) * 2;
      const size_t row0 = (size_t)(kvh0 + 0) * A.max_ctx + pos;
      const size_t row1 = (size_t)(kvh0 + 1) * A.max_ctx + pos;
      yskn_kvx::KvxLayerDesc L = A.kvx;
      L.d_ksink = X.ksink ? X.ksink[sl] : nullptr;
      L.d_kring = X.kring ? X.kring[sl] : nullptr;
      L.ring_mask = 0;
      yskn_kvx::kvx_post_encode_store_k(out, kvh0, row0, row1, 128, L, buf, X.kp[sl], X.kps_bf16[sl], pos, pos, tok);
    }
    return;
  }
#if YSKN_KVX_ROT
  __syncthreads();
  out=kvx_rotate(out,buf,false);
#endif
  if (blk < Q35_NH) { if (tid < Q35_HD) A.q16[((size_t)tok * Q35_NH + blk) * Q35_HD + d] = f2bf(out); }
  else { const int kvh = (blk - Q35_NH) * 2 + (tid >> 8);
         if (A.k8) { const bool own = !A.kstg; const int sl = own ? X.ms.slot[tok] : 0;
                     q35_kv8_store(out, own ? X.k8[sl] : A.k8, own ? X.ks[sl] : A.ks, q35_kvrow(A.kstg, A.max_ctx, kvh, pos, tok), d); } else A.kc[((size_t)kvh * A.max_ctx + pos) * Q35_HD + d] = q35_f2kv16(out, A.kv_fp16); }
}
void launch_q35_attn_post_ms(const Q35AttnPostArgs& A, const Q35AttnPostMs& X, cudaStream_t st) {
  if (A.M < 1 || A.M > 16 || !X.ms.pos || !X.ms.slot) throw std::runtime_error("launch_q35_attn_post_ms: 1..16 rows and the stream tables");
  if (A.kvx.enabled) {
    if (!X.kp || !X.vp || !X.kps_bf16 || !X.vps_bf16)
      throw std::runtime_error("launch_q35_attn_post_ms: RotG4 multi-stream pass needs the stream KV containers");
  } else if ((A.k8 && !A.kstg && (!X.k8 || !X.ks)) || (A.v8 && !A.vstg && (!X.v8 || !X.vs)) || (!A.k8 || !A.v8)) {
    throw std::runtime_error("launch_q35_attn_post_ms: needs INT8 KV and the containers of the streams");
  }
  launch_k(q35_attn_post_ms_kernel, dim3(Q35_NH + 4, A.M), dim3(512), 0, st, A, X); }
#if YSKN_KVX_MODE == 3
void launch_tb_requant_ms(const Q35AttnPostArgs& A, const Q35AttnPostMs& X, cudaStream_t st) {
  const TbHost& H = tbf_host();
  if (!H.scr) throw std::runtime_error("launch_tb_requant_ms: a multi-stream pass needs the fast encoder");
  TbFastArgs F{};
  F.blob = A.tb; F.nm = H.nm; F.has_cdq = H.has_cdq; F.q8_0 = A.k8; F.q8_1 = A.v8; F.qs_0 = A.ks; F.qs_1 = A.vs;
  F.max_ctx = A.max_ctx; F.d_pos = A.d_pos; F.layer = A.tb_layer; F.scr = A.tb_scr ? A.tb_scr : H.scr;
  F.stg_k = A.kstg; F.stg_v = A.vstg; F.pk_pay = A.kp; F.pk_pay1 = A.vp; F.pk_scl0 = A.kps; F.pk_scl1 = A.vps; F.pk_stride = A.pks;
  TbFastMs Y; Y.pos = X.ms.pos; Y.slot = X.ms.slot; Y.q8_0 = X.k8; Y.qs_0 = X.ks; Y.q8_1 = X.v8; Y.qs_1 = X.vs;
  Y.pay0 = X.kp; Y.scl0 = X.kps; Y.pay1 = X.vp; Y.scl1 = X.vps;
  for (int t0 = 0; t0 < A.M; t0 += TBF_TILE) { F.tok0 = t0; F.nrow = 8 * std::min(TBF_TILE, A.M - t0); launch_tb_fast_ms(F, Y, st); }
}
#endif

__global__ void __launch_bounds__(512) q35_combine_ms_kernel(Q35CombineArgs A, const int* mpos) {
  __shared__ float buf[512]; __shared__ unsigned s_amax;
  const int blk = blockIdx.x, tok = blockIdx.y, tid = threadIdx.x, e = blk * 512 + tid, head = e / Q35_HD, d = e % Q35_HD;
  const int8_t c_si = A.sg_in[e];
  pdl_wait(); pdl_trigger();
  float y;
  int S = A.splits;
  if (A.splits_short > 0 && mpos[tok] + 1 < A.long_len) S = A.splits_short;   // the row's own position
  if (S <= 32) {

    __shared__ float s_sc[2][32], s_L[2];
    float pa[32];
    #pragma unroll
    for (int s = 0; s < 32; ++s) pa[s] = s < S ? A.pacc[(((size_t)tok * A.splits + s) * Q35_NH + head) * Q35_HD + d] : 0.f;
    if (tid < 64) {
      const int hh = tid >> 5, sp = tid & 31; const size_t p = ((size_t)tok * A.splits + sp) * Q35_NH + blk * 2 + hh;
      const float pmv = sp < S ? A.pm[p] : -1e30f, plv = sp < S ? A.pl[p] : 0.f;
      float M2 = pmv;
      for (int o2 = 16; o2; o2 >>= 1) M2 = fmaxf(M2, __shfl_xor_sync(0xffffffffu, M2, o2));
      M2 = fmaxf(-1e30f, M2);
      const float sc = (pmv > -1e29f) ? expf(pmv - M2) : 0.f;
      s_sc[hh][sp] = sc;
      float L2 = 0.f;
      for (int k = 0; k < 32; ++k) L2 += __shfl_sync(0xffffffffu, sc, k) * __shfl_sync(0xffffffffu, plv, k);
      if (sp == 0) s_L[hh] = L2;
    }
    __syncthreads();
    const int hh = head - blk * 2; float o = 0.f;
    #pragma unroll
    for (int s = 0; s < 32; ++s) o += s_sc[hh][s] * pa[s];
    #if YSKN_KVX_ROT
    y = __fdiv_rn(o, s_L[hh]);
#else
    y = A.kvx.enabled ? __fdiv_rn(o, s_L[hh]) : rbf(__fdiv_rn(o, s_L[hh]));
#endif
  } else if (S <= 64) {
    __shared__ float s_sc2[2][64], s_L2[2];
    float pa[64];
    #pragma unroll
    for (int s = 0; s < 64; ++s) pa[s] = s < S ? A.pacc[(((size_t)tok * A.splits + s) * Q35_NH + head) * Q35_HD + d] : 0.f;
    if (tid < 64) {
      const int hh = tid >> 5, sp = tid & 31;
      const size_t p0 = ((size_t)tok * A.splits + sp) * Q35_NH + blk * 2 + hh, p1 = ((size_t)tok * A.splits + sp + 32) * Q35_NH + blk * 2 + hh;
      const float pm0 = A.pm[p0], pl0 = A.pl[p0];
      const float pm1 = sp + 32 < S ? A.pm[p1] : -1e30f, pl1 = sp + 32 < S ? A.pl[p1] : 0.f;
      float M2 = fmaxf(pm0, pm1);
      for (int o2 = 16; o2; o2 >>= 1) M2 = fmaxf(M2, __shfl_xor_sync(0xffffffffu, M2, o2));
      M2 = fmaxf(-1e30f, M2);
      const float sc0 = (pm0 > -1e29f) ? expf(pm0 - M2) : 0.f, sc1 = (pm1 > -1e29f) ? expf(pm1 - M2) : 0.f;
      s_sc2[hh][sp] = sc0; s_sc2[hh][sp + 32] = sc1;
      float L2 = 0.f;
      for (int k = 0; k < 32; ++k) L2 += __shfl_sync(0xffffffffu, sc0, k) * __shfl_sync(0xffffffffu, pl0, k);
      for (int k = 0; k < 32; ++k) L2 += __shfl_sync(0xffffffffu, sc1, k) * __shfl_sync(0xffffffffu, pl1, k);
      if (sp == 0) s_L2[hh] = L2;
    }
    __syncthreads();
    const int hh = head - blk * 2; float o = 0.f;
    #pragma unroll
    for (int s = 0; s < 64; ++s) o += s_sc2[hh][s] * pa[s];
    #if YSKN_KVX_ROT
    y = __fdiv_rn(o, s_L2[hh]);
#else
    y = A.kvx.enabled ? __fdiv_rn(o, s_L2[hh]) : rbf(__fdiv_rn(o, s_L2[hh]));
#endif
  } else {
    float M2 = -1e30f; for (int s = 0; s < A.splits; ++s) M2 = fmaxf(M2, A.pm[((size_t)tok * A.splits + s) * Q35_NH + head]);
    float L2 = 0.f, o = 0.f;
    for (int s = 0; s < A.splits; ++s) { const size_t p = ((size_t)tok * A.splits + s) * Q35_NH + head; const float sc = (A.pm[p] > -1e29f) ? expf(A.pm[p] - M2) : 0.f;
      L2 += sc * A.pl[p]; o += sc * A.pacc[p * Q35_HD + d]; }
    #if YSKN_KVX_ROT
    y = __fdiv_rn(o, L2);
#else
    y = A.kvx.enabled ? __fdiv_rn(o, L2) : rbf(__fdiv_rn(o, L2));
#endif
  }
  if (A.kvx.enabled) {
    const int kvh = head / (Q35_NH / Q35_KVH);
    y = rbf(yskn_kvx::kvx_combine_restore_v(y, head, kvh, d, A.kvx, buf));
  } else {
#if YSKN_KVX_ROT
    y=rbf(kvx_rotate(y,buf,true));
#endif
  }
  const float sg = rbf(q35_sigmoid(bf2f(A.gate16[((size_t)tok * Q35_NH + head) * Q35_HD + d])));
  const float y2 = rbf(__fmul_rn(y, sg));
  if (A.x_out) A.x_out[(size_t)tok * (Q35_NH * Q35_HD) + e] = f2bf(y2);
  if (tid == 0) s_amax = 0u;
  buf[tid] = __fmul_rn(y2, (float)c_si);
  __syncthreads();
  a8_group512_tail(buf, &s_amax, A.lo ? A.qx + (size_t)blk * 4096 : A.qx + (size_t)tok * (Q35_NH * Q35_HD) + blk * 512, A.alpha + (size_t)tok * (Q35_NH * Q35_HD / 512) + blk, A.lo ? tok : -1);
}
void launch_q35_combine_ms(const Q35CombineArgs& A, const int* pos, cudaStream_t st) {
  if (A.M < 1 || A.M > 16 || !pos) throw std::runtime_error("launch_q35_combine_ms: 1..16 rows and the row positions");
  launch_k(q35_combine_ms_kernel, dim3(Q35_NH * Q35_HD / 512, A.M), dim3(512), 0, st, A, pos); }
} 
#include "lfrow_kernels.cuh"
