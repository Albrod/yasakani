// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
#include "pdl.cuh"
#include "q35.hpp"
#include "a8_prologue.cuh"
#include "gemma4_kernels.hpp"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <stdexcept>

namespace yskn {

namespace {
constexpr int G4B_DH = G4_H;          // 5632 (11 * 512)
constexpr int G4B_DLH = G4_LH;        // 5376 (21 * 256)
constexpr int G4B_DHD = 256;          // Gemma 4 block drafter head_dim = 256
constexpr int G4B_DNH = 32;           // 32 query heads
constexpr int G4B_DNKV = 16;          // 16 KV heads (GQA 2:1)
constexpr int G4B_DWIN = 2048;        // sliding_window = 2048
constexpr int G4B_DRANK = 256;
constexpr int G4B_DTOPK = 16;
constexpr int G4B_DGRP = G4B_DLH / 16;  // 336 groups of 16
constexpr int G4B_DDYN = 4 * G4B_DGRP;  // 1344 = 2 sides * 2 taps * 336 groups

__device__ __forceinline__ float gb_bf2f(uint16_t u) { return __uint_as_float((unsigned)u << 16); }
__device__ __forceinline__ uint16_t gb_f2bf(float f) { return __bfloat16_as_ushort(__float2bfloat16_rn(f)); }
__device__ __forceinline__ float gb_y(const long long* p, float us, float tau) {
  return __fmul_rn(__fmul_rn(__ll2float_rn(*p), us), tau);
}

__device__ __forceinline__ uint32_t gb_read_win(const uint32_t* w, uint32_t start, uint32_t width) {
  const uint32_t idx = start >> 5, sh = start & 31;
  uint32_t v = w[idx] >> sh;
  if (sh + width > 32) v |= w[idx + 1] << (32 - sh);
  return v & ((1u << width) - 1u);
}

// RMSNorm denominator over logical 5376 elements only!
__device__ __forceinline__ float gb_row_r(const float* __restrict__ xr, float eps, float* sh) {
  float acc = 0.f;
  if (threadIdx.x < 256) {
    for (int i = threadIdx.x; i < G4B_DLH; i += 256) acc = fmaf(xr[i], xr[i], acc);
  }
  for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
  if (threadIdx.x < 256 && (threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = acc;
  __syncthreads();
  float s = 0.f;
  for (int k = 0; k < 8; ++k) s += sh[k];
  __syncthreads();
  return rsqrtf(s * (1.0f / (float)G4B_DLH) + eps);
}

// Block drafter RoPE: Qwen3 RotaryEmbedding with head_dim = 256, rope_theta = 10000.0f
// log2(10000.0) = 13.287712379549449f
__device__ __forceinline__ float gb_norm_rope256(float x, const uint16_t* __restrict__ w, float pos, float eps, float* sh8, float* v256) {
  const int d = threadIdx.x;
  float s = x * x;
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  if ((d & 31) == 0) sh8[d >> 5] = s;
  __syncthreads();
  float tot = 0.f;
  #pragma unroll
  for (int k = 0; k < 8; ++k) tot += sh8[k];
  const float rr = rsqrtf(tot * (1.0f / 256.0f) + eps);
  v256[d] = rr * x * gb_bf2f(w[d]);
  __syncthreads();
  const int i = d & 127;
  const float inv = exp2f(-(float)(2 * i) * (1.0f / 256.0f) * 13.287712379549449f);
  float sn, cs;
  sincosf(pos * inv, &sn, &cs);
  return (d < 128) ? (v256[d] * cs - v256[d + 128] * sn) : (v256[d] * cs + v256[d - 128] * sn);
}

}  // namespace

// Block drafter embeds token IDs using raw verifier embed_tokens WITHOUT Gemma 4's 73.5f scaling! (speculators/model.py)
// Parallelized across 11 blocks of 512 (256 threads/block).
__global__ void __launch_bounds__(256) g4_bdr_embed_kernel(
    const uint32_t* __restrict__ codes, int K, const uint16_t* __restrict__ lut16, const uint16_t* __restrict__ scale16,
    const int8_t* __restrict__ emb_sg, const int* __restrict__ ids, float* __restrict__ h) {
  pdl_wait(); pdl_trigger();
  __shared__ float s_fw[512];
  const int blk = blockIdx.x, m = blockIdx.y, tid = threadIdx.x, lane = tid & 31;
  const int seqs = G4B_DH / 256, wps = 4 * K;
  const int id = ids[m];
  const uint32_t* row = codes + (size_t)id * seqs * wps;
  const float sc = h2f(scale16[id]);

  const int q = 2 * blk + (tid >> 7), j = tid & 127;
  const uint32_t* w = row + q * wps;
  const uint32_t e = (uint32_t)K * (j + 1);
  const uint32_t s = (e >= 12u) ? gb_read_win(w, e - 12u, 12u) : (gb_read_win(w, 0u, e) << (12u - e));
  s_fw[(tid >> 7) * 256 + 2 * j] = __fmul_rn(h2f(lut16[2 * s]), sc);
  s_fw[(tid >> 7) * 256 + 2 * j + 1] = __fmul_rn(h2f(lut16[2 * s + 1]), sc);
  __syncthreads();
  float v0 = s_fw[tid], v1 = s_fw[tid + 256];
  __syncthreads();

  #pragma unroll
  for (int hh = 1; hh < 32; hh <<= 1) {
    const float q0 = __shfl_xor_sync(0xffffffffu, v0, hh);
    const float q1 = __shfl_xor_sync(0xffffffffu, v1, hh);
    v0 = (lane & hh) ? __fsub_rn(q0, v0) : __fadd_rn(v0, q0);
    v1 = (lane & hh) ? __fsub_rn(q1, v1) : __fadd_rn(v1, q1);
  }
  #pragma unroll
  for (int hh = 32; hh < 256; hh <<= 1) {
    s_fw[tid] = v0; s_fw[tid + 256] = v1; __syncthreads();
    const float q0 = s_fw[tid ^ hh], q1 = s_fw[(tid + 256) ^ hh];
    v0 = (tid & hh) ? __fsub_rn(q0, v0) : __fadd_rn(v0, q0);
    v1 = (tid & hh) ? __fsub_rn(q1, v1) : __fadd_rn(v1, q1);
    __syncthreads();
  }
  { const float a = v0, b = v1; v0 = __fadd_rn(a, b); v1 = __fsub_rn(a, b); }

  const int n0 = blk * 512 + tid, n1 = n0 + 256;
  float* dst = h + (size_t)m * G4B_DH;
  dst[n0] = (n0 < G4B_DLH) ? gb_bf2f(gb_f2bf(__fmul_rn(__fmul_rn(v0, 0.044194173824159216f), (float)emb_sg[n0]))) : 0.f;
  dst[n1] = (n1 < G4B_DLH) ? gb_bf2f(gb_f2bf(__fmul_rn(__fmul_rn(v1, 0.044194173824159216f), (float)emb_sg[n1]))) : 0.f;
}

void launch_g4_bdr_embed(const uint32_t* codes, int K, const uint16_t* lut16, const uint16_t* scale16,
                         const int8_t* emb_sg, const int* ids, float* h, int M, cudaStream_t st) {
  launch_k(g4_bdr_embed_kernel, dim3(11, M), dim3(256), 0, st, codes, K, lut16, scale16, emb_sg, ids, h);
}

// 55 blocks of 512 = 5 * 5632 = 28160
__global__ void __launch_bounds__(512) g4_bdr_a8_cap_kernel(
    const float* __restrict__ cap, int pmax, int row0, const int8_t* __restrict__ signs,
    int8_t* __restrict__ qx, float* __restrict__ alpha, int lo) {
  pdl_wait(); pdl_trigger();
  __shared__ float buf[512];
  __shared__ unsigned s_amax;
  const int g = blockIdx.x, m = blockIdx.y, i = g * 512 + threadIdx.x;
  const int tap = g / 11, blk = g % 11;
  const int col = blk * 512 + threadIdx.x;
  const float v = (col < G4B_DLH) ? cap[((size_t)tap * pmax + row0 + m) * G4B_DH + col] : 0.f;
  if (threadIdx.x == 0) s_amax = 0u;
  buf[threadIdx.x] = v * (float)signs[i];
  __syncthreads();
  a8_group512_tail(buf, &s_amax, lo ? (qx + (size_t)g * 4096) : (qx + (size_t)m * (5 * G4B_DH) + g * 512),
                   alpha + (size_t)m * 55 + g, lo ? m : -1);
}

void launch_g4_bdr_a8_cap(const float* cap, int pmax, int row0, const int8_t* signs,
                          int8_t* qx, float* alpha, int lo, int M, cudaStream_t st) {
  launch_k(g4_bdr_a8_cap_kernel, dim3(55, M), dim3(512), 0, st, cap, pmax, row0, signs, qx, alpha, lo);
}

__global__ void __launch_bounds__(256) g4_bdr_post_kernel(
    long long* __restrict__ acc, const float* __restrict__ us, const float* __restrict__ tau, int N,
    float* __restrict__ y, int ldy) {
  pdl_wait(); pdl_trigger();
  const int r = blockIdx.x * 256 + threadIdx.x, m = blockIdx.y;
  if (r >= N) return;
  long long* p = acc + (size_t)m * N + r;
  const float val = (N == G4B_DH && r >= G4B_DLH) ? 0.f : gb_y(p, us[m], tau[r]);
  y[(size_t)m * ldy + r] = val;
  *p = 0;
}

void launch_g4_bdr_post(long long* acc, const float* us, const float* tau, int N, float* y, int ldy, int M, cudaStream_t st) {
  launch_k(g4_bdr_post_kernel, dim3((N + 255) / 256, M), dim3(256), 0, st, acc, us, tau, N, y, ldy);
}

__global__ void __launch_bounds__(512) g4_bdr_a8n_kernel(
    const float* __restrict__ x, int ld, float eps, const uint16_t* __restrict__ w,
    const int8_t* __restrict__ signs, float* __restrict__ xn, int8_t* __restrict__ qx, float* __restrict__ alpha, int lo) {
  pdl_wait(); pdl_trigger();
  __shared__ float buf[512];
  __shared__ unsigned s_amax;
  __shared__ float sh[8];
  const int g = blockIdx.x, m = blockIdx.y, i = g * 512 + threadIdx.x;
  const float r = gb_row_r(x + (size_t)m * ld, eps, sh);
  const float v = (i < G4B_DLH) ? (r * x[(size_t)m * ld + i] * gb_bf2f(w[i])) : 0.f;
  if (xn) xn[(size_t)m * G4B_DH + i] = v;
  if (threadIdx.x == 0) s_amax = 0u;
  buf[threadIdx.x] = v * (float)signs[i];
  __syncthreads();
  a8_group512_tail(buf, &s_amax, lo ? (qx + (size_t)g * 4096) : (qx + (size_t)m * G4B_DH + g * 512),
                   alpha + (size_t)m * 11 + g, lo ? m : -1);
}

void launch_g4_bdr_a8n(const float* x, int ld, float eps, const uint16_t* w, const int8_t* signs,
                       float* xn, int8_t* qx, float* alpha, int lo, int M, cudaStream_t st) {
  launch_k(g4_bdr_a8n_kernel, dim3(11, M), dim3(512), 0, st, x, ld, eps, w, signs, xn, qx, alpha, lo);
}

__global__ void __launch_bounds__(256) g4_bdr_kv_ring_kernel(
    long long* __restrict__ ak, long long* __restrict__ av, const float* __restrict__ us,
    const float* __restrict__ tk, const float* __restrict__ tv, const uint16_t* __restrict__ kn,
    const int* __restrict__ pos, float eps, uint16_t* __restrict__ rk, uint16_t* __restrict__ rv) {
  pdl_wait(); pdl_trigger();
  __shared__ float sh[8];
  __shared__ float v[G4B_DHD];
  const int m = blockIdx.x, h = blockIdx.y & 15, d = threadIdx.x;
  const int r = h * G4B_DHD + d, pm = *pos + m;
  const size_t o = ((size_t)h * G4B_DWIN + (pm & (G4B_DWIN - 1))) * G4B_DHD + d;
  if (blockIdx.y >= G4B_DNKV) {
    long long* p = av + (size_t)m * (G4B_DNKV * G4B_DHD) + r;
    rv[o] = gb_f2bf(gb_y(p, us[m], tv[r]));
    *p = 0;
    return;
  }
  long long* p = ak + (size_t)m * (G4B_DNKV * G4B_DHD) + r;
  const float x = gb_y(p, us[m], tk[r]);
  *p = 0;
  rk[o] = gb_f2bf(gb_norm_rope256(x, kn, (float)pm, eps, sh, v));
}

void launch_g4_bdr_kv_ring(long long* ak, long long* av, const float* us, const float* tk, const float* tv,
                           const uint16_t* kn, const int* pos, float eps, uint16_t* rk, uint16_t* rv, int M, cudaStream_t st) {
  launch_k(g4_bdr_kv_ring_kernel, dim3(M, 2 * G4B_DNKV), dim3(G4B_DHD), 0, st, ak, av, us, tk, tv, kn, pos, eps, rk, rv);
}

// Grouped dynamic conv: 11 blocks of 512 (32 groups of 16 per block; last block 10 has 16 valid groups 320..335!)
__global__ void __launch_bounds__(512) g4_bdr_dynconv_a8_kernel(
    long long* __restrict__ acc, const float* __restrict__ us, const float* __restrict__ tau,
    float* __restrict__ dyn, const float* __restrict__ x, const uint16_t* __restrict__ base,
    const int8_t* __restrict__ signs, int8_t* __restrict__ qx, float* __restrict__ alpha, int lo) {
  pdl_wait(); pdl_trigger();
  __shared__ float buf[512];
  __shared__ unsigned s_amax;
  __shared__ float sd[4][32];
  const int c = blockIdx.x, m = blockIdx.y, t = threadIdx.x, j = c * 512 + t;
  if (t < 128) {
    const int side_tap = t >> 5;
    const int gloc = t & 31;
    const int gabs = c * 32 + gloc;
    float y = 0.f;
    if (gabs < G4B_DGRP) {
      const int idx = side_tap * G4B_DGRP + gabs;
      long long* p = acc + (size_t)m * G4B_DDYN + idx;
      y = gb_y(p, us[m], tau[idx]);
      *p = 0;
      dyn[(size_t)m * G4B_DDYN + idx] = y;
    }
    sd[side_tap][gloc] = y;
  }
  if (t == 0) s_amax = 0u;
  __syncthreads();

  float v = 0.f;
  if (j < G4B_DLH) {
    const int gg = t >> 4;
    v = (gb_bf2f(base[j]) + sd[0][gg]) * x[(size_t)m * G4B_DH + j];
    if ((m & 7) > 0) v += (gb_bf2f(base[G4B_DH + j]) + sd[1][gg]) * x[(size_t)(m - 1) * G4B_DH + j];
  }
  buf[t] = v * (float)signs[j];
  __syncthreads();
  a8_group512_tail(buf, &s_amax, lo ? (qx + (size_t)c * 4096) : (qx + (size_t)m * G4B_DH + c * 512),
                   alpha + (size_t)m * 11 + c, lo ? m : -1);
}

void launch_g4_bdr_dynconv_a8(long long* acc, const float* us, const float* tau, float* dyn, const float* x,
                              const uint16_t* base, const int8_t* signs, int8_t* qx, float* alpha, int lo, int M, cudaStream_t st) {
  launch_k(g4_bdr_dynconv_a8_kernel, dim3(11, M), dim3(512), 0, st, acc, us, tau, dyn, x, base, signs, qx, alpha, lo);
}

__global__ void __launch_bounds__(256) g4_bdr_qkv_post_kernel(
    long long* __restrict__ aq, long long* __restrict__ ak, long long* __restrict__ av, const float* __restrict__ us,
    const float* __restrict__ tq, const float* __restrict__ tk, const float* __restrict__ tv,
    const uint16_t* __restrict__ qn, const uint16_t* __restrict__ kn, const int* __restrict__ pos, float eps,
    float* __restrict__ yq, float* __restrict__ yk, float* __restrict__ yv) {
  pdl_wait(); pdl_trigger();
  __shared__ float sh[8];
  __shared__ float v[G4B_DHD];
  const int m = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
  if (h >= G4B_DNH + G4B_DNKV) {
    const int r = (h - G4B_DNH - G4B_DNKV) * G4B_DHD + d;
    long long* p = av + (size_t)m * (G4B_DNKV * G4B_DHD) + r;
    yv[(size_t)m * (G4B_DNKV * G4B_DHD) + r] = gb_y(p, us[m], tv[r]);
    *p = 0;
    return;
  }
  const bool isq = h < G4B_DNH;
  const int N = isq ? (G4B_DNH * G4B_DHD) : (G4B_DNKV * G4B_DHD);
  const int r = (isq ? h : (h - G4B_DNH)) * G4B_DHD + d;
  long long* p = (isq ? aq : ak) + (size_t)m * N + r;
  const float x = gb_y(p, us[m], (isq ? tq : tk)[r]);
  *p = 0;
  (isq ? yq : yk)[(size_t)m * N + r] = gb_norm_rope256(x, isq ? qn : kn, (float)(*pos + m), eps, sh, v);
}

void launch_g4_bdr_qkv_post(long long* aq, long long* ak, long long* av, const float* us,
                            const float* tq, const float* tk, const float* tv,
                            const uint16_t* qn, const uint16_t* kn, const int* pos, float eps,
                            float* yq, float* yk, float* yv, int M, cudaStream_t st) {
  launch_k(g4_bdr_qkv_post_kernel, dim3(M, G4B_DNH + 2 * G4B_DNKV), dim3(G4B_DHD), 0, st,
           aq, ak, av, us, tq, tk, tv, qn, kn, pos, eps, yq, yk, yv);
}

// Block drafter Attention: 32 Q heads, 16 KV heads (2 Q heads per KV head), head_dim = 256, scale = 0.0625f
constexpr int G4B_DCTX = 32, G4B_DSPLIT = G4B_DCTX + 1, G4B_DPART = 260;  // [mx, l, pad, pad, o[256]]
size_t g4_bdr_attn_part_bytes() { return (size_t)G4B_DSPLIT * G4B_DNH * BDR_B * G4B_DPART * sizeof(float); }

__global__ void __launch_bounds__(256) g4_bdr_attn_part_kernel(
    const float* __restrict__ q, const float* __restrict__ kb, const float* __restrict__ vb,
    const uint16_t* __restrict__ rk, const uint16_t* __restrict__ rv, const int* __restrict__ pos, int M,
    float* __restrict__ part) {
  pdl_wait(); pdl_trigger();
  constexpr int TILE = 16;
  __shared__ __align__(16) uint16_t s_k[TILE][256];
  __shared__ __align__(16) uint16_t s_v[TILE][256];

  const int g = blockIdx.x, s = blockIdx.y, m0 = blockIdx.z * 4;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int qloc = warp & 1, rloc = warp >> 1;
  const int hq = 2 * g + qloc, m = m0 + rloc;
  const int p = *pos;
  const int k0 = max(0, p - (G4B_DWIN - 1)), nctx = p - k0;
  const int chunk = (nctx + G4B_DCTX - 1) / G4B_DCTX;
  const int j0 = s * chunk, j1 = min(nctx, j0 + chunk);
  if (s < G4B_DCTX && j0 >= j1) {
    if (m < M && lane == 0) part[(((size_t)s * G4B_DNH + hq) * BDR_B + m) * G4B_DPART] = -INFINITY;
    return;
  }

  const float scale = 0.0625f;  // 1 / sqrt(256)

  float qv[8];
  #pragma unroll
  for (int u = 0; u < 8; ++u) qv[u] = 0.f;
  if (m < M) {
    const float4 qa = *reinterpret_cast<const float4*>(q + ((size_t)m * G4B_DNH + hq) * 256 + 8 * lane);
    const float4 qb = *reinterpret_cast<const float4*>(q + ((size_t)m * G4B_DNH + hq) * 256 + 8 * lane + 4);
    qv[0] = qa.x * scale; qv[1] = qa.y * scale; qv[2] = qa.z * scale; qv[3] = qa.w * scale;
    qv[4] = qb.x * scale; qv[5] = qb.y * scale; qv[6] = qb.z * scale; qv[7] = qb.w * scale;
  }

  float mx = -INFINITY, l = 0.f, o[8] = {};

  if (s == G4B_DCTX) {
    // Non-causal inside each block_size = 8 draft block; causal across blocks if M > 8!
    const int qblk = m >> 3;
    for (int j = 0; j < M; ++j) {
      if ((j >> 3) > qblk) continue;
      const size_t base = ((size_t)j * G4B_DNKV + g) * 256 + 8 * lane;
      const float4 ka = *reinterpret_cast<const float4*>(kb + base);
      const float4 kb4 = *reinterpret_cast<const float4*>(kb + base + 4);
      const float4 va = *reinterpret_cast<const float4*>(vb + base);
      const float4 vb4 = *reinterpret_cast<const float4*>(vb + base + 4);
      const float kk[8] = {ka.x, ka.y, ka.z, ka.w, kb4.x, kb4.y, kb4.z, kb4.w};
      const float vv[8] = {va.x, va.y, va.z, va.w, vb4.x, vb4.y, vb4.z, vb4.w};
      float sc = 0.f;
      #pragma unroll
      for (int u = 0; u < 8; ++u) sc = fmaf(qv[u], kk[u], sc);
      #pragma unroll
      for (int of = 16; of; of >>= 1) sc += __shfl_xor_sync(0xffffffffu, sc, of);
      if (m < M) {
        const float mn = fmaxf(mx, sc);
        const float c = (mx == -INFINITY) ? 0.f : __expf(mx - mn);
        const float e = __expf(sc - mn);
        l = fmaf(l, c, e);
        #pragma unroll
        for (int u = 0; u < 8; ++u) o[u] = fmaf(o[u], c, e * vv[u]);
        mx = mn;
      }
    }
  } else {
    for (int jb = j0; jb < j1; jb += TILE) {
      const int cnt = min(TILE, j1 - jb);
      for (int i = tid; i < cnt * 32; i += 256) {
        const int r = i >> 5, c = i & 31;
        const size_t src = ((size_t)g * G4B_DWIN + ((k0 + jb + r) & (G4B_DWIN - 1))) * 256 + c * 8;
        *reinterpret_cast<uint4*>(&s_k[r][c * 8]) = *reinterpret_cast<const uint4*>(rk + src);
        *reinterpret_cast<uint4*>(&s_v[r][c * 8]) = *reinterpret_cast<const uint4*>(rv + src);
      }
      __syncthreads();
      if (m < M) {
        for (int r = 0; r < cnt; ++r) {
          const int kpos = k0 + jb + r;
          if (kpos < p + m - (G4B_DWIN - 1)) continue;
          const uint4 kw = *reinterpret_cast<const uint4*>(&s_k[r][8 * lane]);
          const uint16_t* kh = reinterpret_cast<const uint16_t*>(&kw);
          float sc = 0.f;
          #pragma unroll
          for (int u = 0; u < 8; ++u) sc = fmaf(qv[u], gb_bf2f(kh[u]), sc);
          #pragma unroll
          for (int of = 16; of; of >>= 1) sc += __shfl_xor_sync(0xffffffffu, sc, of);
          const float mn = fmaxf(mx, sc);
          const float c = (mx == -INFINITY) ? 0.f : __expf(mx - mn);
          const float e = __expf(sc - mn);
          l = fmaf(l, c, e);
          const uint4 vw = *reinterpret_cast<const uint4*>(&s_v[r][8 * lane]);
          const uint16_t* vh = reinterpret_cast<const uint16_t*>(&vw);
          #pragma unroll
          for (int u = 0; u < 8; ++u) o[u] = fmaf(o[u], c, e * gb_bf2f(vh[u]));
          mx = mn;
        }
      }
      __syncthreads();
    }
  }

  if (m < M) {
    float* pp = part + (((size_t)s * G4B_DNH + hq) * BDR_B + m) * G4B_DPART;
    if (lane == 0) { pp[0] = mx; if (mx > -INFINITY) pp[1] = l; }
    if (mx > -INFINITY) {
      float* dst = pp + 4 + 8 * lane;
      #pragma unroll
      for (int u = 0; u < 8; ++u) dst[u] = o[u];
    }
  }
}

__global__ void __launch_bounds__(512) g4_bdr_attn_comb_a8_kernel(
    const float* __restrict__ part, const int8_t* __restrict__ signs, int8_t* __restrict__ qx, float* __restrict__ alpha, int lo) {
  pdl_wait(); pdl_trigger();
  __shared__ float buf[512];
  __shared__ float s_c[2][G4B_DSPLIT];
  __shared__ float s_L[2];
  __shared__ unsigned s_mask[2];
  __shared__ int s_has32[2];
  __shared__ unsigned s_amax;

  const int blk = blockIdx.x, m = blockIdx.y, tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int tot = G4B_DNH * G4B_DHD;  // 8192 = 16 * 512

  if (warp < 2) {
    const int h_abs = 2 * blk + warp;
    const float* pp = part + (((size_t)lane * G4B_DNH + h_abs) * BDR_B + m) * G4B_DPART;
    const float ms = pp[0];
    const float* pp32 = part + (((size_t)G4B_DCTX * G4B_DNH + h_abs) * BDR_B + m) * G4B_DPART;
    const float ms32 = (lane == 0) ? pp32[0] : -INFINITY;
    float mx = fmaxf(ms, ms32);
    #pragma unroll
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));

    const bool valid = (ms > -INFINITY);
    const unsigned mask = __ballot_sync(0xffffffffu, valid);
    const float c = valid ? __expf(ms - mx) : 0.f;
    const float plv = valid ? pp[1] : 0.f;
    s_c[warp][lane] = c;

    float L = 0.f;
    unsigned m_iter = mask;
    while (m_iter) {
      const int s = __ffs(m_iter) - 1;
      m_iter &= m_iter - 1;
      L = fmaf(__shfl_sync(0xffffffffu, plv, s), __shfl_sync(0xffffffffu, c, s), L);
    }
    if (lane == 0) {
      const bool v32 = (ms32 > -INFINITY);
      const float c32 = v32 ? __expf(ms32 - mx) : 0.f;
      s_c[warp][G4B_DCTX] = c32;
      if (v32) L = fmaf(pp32[1], c32, L);
      s_mask[warp] = mask;
      s_has32[warp] = v32 ? 1 : 0;
      s_L[warp] = L;
    }
  }
  if (tid == 0) s_amax = 0u;
  __syncthreads();

  const int h_sub = tid >> 8, h = 2 * blk + h_sub, d = tid & 255, n = blk * 512 + tid;
  unsigned m_iter = s_mask[h_sub];
  float O = 0.f;
  while (m_iter) {
    const int s = __ffs(m_iter) - 1;
    m_iter &= m_iter - 1;
    const float* pp = part + (((size_t)s * G4B_DNH + h) * BDR_B + m) * G4B_DPART;
    O = fmaf(pp[4 + d], s_c[h_sub][s], O);
  }
  if (s_has32[h_sub]) {
    const float* pp32 = part + (((size_t)G4B_DCTX * G4B_DNH + h) * BDR_B + m) * G4B_DPART;
    O = fmaf(pp32[4 + d], s_c[h_sub][G4B_DCTX], O);
  }
  const float L = s_L[h_sub];
  const float val = (L > 0.f) ? (O / L) : 0.f;
  buf[tid] = val * (float)signs[n];
  __syncthreads();
  a8_group512_tail(buf, &s_amax, lo ? (qx + (size_t)blk * 4096) : (qx + (size_t)m * tot + blk * 512),
                   alpha + (size_t)m * (tot / 512) + blk, lo ? m : -1);
}

void launch_g4_bdr_attn_part(const float* q, const float* kb, const float* vb,
                             const uint16_t* rk, const uint16_t* rv, const int* pos, int M, float* part, cudaStream_t st) {
  launch_k(g4_bdr_attn_part_kernel, dim3(G4B_DNKV, G4B_DSPLIT, (M + 3) / 4), dim3(256), 0, st, q, kb, vb, rk, rv, pos, M, part);
}

void launch_g4_bdr_attn_comb_a8(const float* part, const int8_t* signs, int8_t* qx, float* alpha, int lo, int M, cudaStream_t st) {
  launch_k(g4_bdr_attn_comb_a8_kernel, dim3(16, M), dim3(512), 0, st, part, signs, qx, alpha, lo);
}

__global__ void __launch_bounds__(128) g4_bdr_post_conv_res_kernel(
    long long* __restrict__ acc, const float* __restrict__ us, const float* __restrict__ tau,
    const float* __restrict__ dyn, const uint16_t* __restrict__ base, int M, float* __restrict__ h) {
  pdl_wait(); pdl_trigger();
  const int j = blockIdx.x * 128 + threadIdx.x;
  const int g = j >> 4;
  const float tj = tau[j];
  const float b0 = (j < G4B_DLH) ? gb_bf2f(base[j]) : 0.f;
  const float b1 = (j < G4B_DLH) ? gb_bf2f(base[G4B_DH + j]) : 0.f;
  float y[BDR_B], d0[BDR_B], d1[BDR_B], hv[BDR_B];
  #pragma unroll
  for (int m = 0; m < BDR_B; ++m) {
    if (m < M) {
      long long* p = acc + (size_t)m * G4B_DH + j;
      y[m] = (j < G4B_DLH) ? gb_y(p, us[m], tj) : 0.f;
      *p = 0;
      d0[m] = (j < G4B_DLH) ? dyn[(size_t)m * G4B_DDYN + 2 * G4B_DGRP + g] : 0.f;
      d1[m] = (j < G4B_DLH) ? dyn[(size_t)m * G4B_DDYN + 3 * G4B_DGRP + g] : 0.f;
      hv[m] = h[(size_t)m * G4B_DH + j];
    }
  }
  #pragma unroll
  for (int m = 0; m < BDR_B; ++m) {
    if (m < M) {
      float v = 0.f;
      if (j < G4B_DLH) {
        v = (b0 + d0[m]) * y[m];
        if ((m & 7) > 0) v += (b1 + d1[m]) * y[m - 1];
      }
      h[(size_t)m * G4B_DH + j] = hv[m] + v;
    }
  }
}

void launch_g4_bdr_post_conv_res(long long* acc, const float* us, const float* tau, const float* dyn,
                                 const uint16_t* base, int M, float* h, cudaStream_t st) {
  if (M > BDR_B) throw std::runtime_error("g4_bdraft: post_conv_res takes <= BDR_B rows");
  launch_k(g4_bdr_post_conv_res_kernel, dim3(G4B_DH / 128), dim3(128), 0, st, acc, us, tau, dyn, base, M, h);
}

// Block drafter MLP uses Qwen3 SiLU * up (transformer_layer_config: hidden_act = "silu")!
__global__ void __launch_bounds__(512) g4_bdr_glu_a8_kernel(
    long long* __restrict__ ag, long long* __restrict__ au, const float* __restrict__ us,
    const float* __restrict__ tg, const float* __restrict__ tu, int FF,
    const int8_t* __restrict__ signs, int8_t* __restrict__ qx, float* __restrict__ alpha, int lo) {
  pdl_wait(); pdl_trigger();
  __shared__ float buf[512];
  __shared__ unsigned s_amax;
  const int blk = blockIdx.x, m = blockIdx.y, tid = threadIdx.x;
  const int i = blk * 512 + tid;
  long long* pg = ag + (size_t)m * FF + i;
  long long* pu = au + (size_t)m * FF + i;
  const float g = gb_y(pg, us[m], tg[i]); *pg = 0;
  const float u = gb_y(pu, us[m], tu[i]); *pu = 0;
  const float v = (g / (1.0f + __expf(-g))) * u;
  if (tid == 0) s_amax = 0u;
  buf[tid] = v * (float)signs[i];
  __syncthreads();
  a8_group512_tail(buf, &s_amax, lo ? (qx + (size_t)blk * 4096) : (qx + (size_t)m * FF + blk * 512),
                   alpha + (size_t)m * (FF / 512) + blk, lo ? m : -1);
}

void launch_g4_bdr_glu_a8(long long* ag, long long* au, const float* us, const float* tg, const float* tu,
                          int FF, const int8_t* signs, int8_t* qx, float* alpha, int lo, int M, cudaStream_t st) {
  launch_k(g4_bdr_glu_a8_kernel, dim3(FF / 512, M), dim3(512), 0, st, ag, au, us, tg, tu, FF, signs, qx, alpha, lo);
}

__global__ void __launch_bounds__(256) g4_bdr_hproj_kernel(
    const float* __restrict__ hf, const uint16_t* __restrict__ w, float* __restrict__ hp) {
  pdl_wait(); pdl_trigger();
  const int r = blockIdx.x * 8 + (threadIdx.x >> 5), j = blockIdx.y, lane = threadIdx.x & 31;
  const float* x = hf + (size_t)j * G4B_DH;
  const uint16_t* wr = w + (size_t)r * G4B_DH;
  float s = 0.f;
  for (int i = lane; i < G4B_DLH; i += 32) s = fmaf(x[i], gb_bf2f(wr[i]), s);
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  if (lane == 0) hp[(size_t)j * G4B_DRANK + r] = s;
}

void launch_g4_bdr_hproj(const float* hf, const uint16_t* w, float* hp, int rows, cudaStream_t st) {
  launch_k(g4_bdr_hproj_kernel, dim3(G4B_DRANK / 8, rows), dim3(256), 0, st, hf, w, hp);
}

// ---------------- SHEAD001 Fast SVD-512 + INT8 Rescore for DH = 5632 ----------------
namespace {
constexpr int GSK_ROWS = BDR_J, GSK_RG = 8, GSK_NB1 = 1024, GSK_NB2 = 2048, GSK_G2 = 64;
__device__ __forceinline__ unsigned gsk_key(float f) {
  const unsigned u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ __forceinline__ float gsk_b2f(unsigned x, unsigned sel) {
  return __uint_as_float(__byte_perm(x, 0x4B000000u, sel)) - 8388736.f;
}
__device__ void gsk_find(const unsigned* __restrict__ h, int nb, int need, int* out) {
  __shared__ unsigned wsum[8];
  const int c = nb >> 8, t = threadIdx.x, lane = t & 31, w = t >> 5;
  __syncthreads();
  unsigned cs = 0;
  for (int i = 0; i < c; ++i) cs += h[t * c + i];
  unsigned x = cs;
  for (int o = 1; o < 32; o <<= 1) {
    const unsigned y = __shfl_down_sync(0xffffffffu, x, o);
    if (lane + o < 32) x += y;
  }
  if (lane == 0) wsum[w] = x;
  __syncthreads();
  unsigned up = 0;
  for (int k = w + 1; k < 8; ++k) up += wsum[k];
  const unsigned incl = x + up, excl = incl - cs;
  if (need > 0 && excl < (unsigned)need && incl >= (unsigned)need) {
    unsigned acc = excl;
    for (int i = c - 1; i >= 0; --i) {
      const unsigned hv = h[t * c + i];
      if (acc + hv >= (unsigned)need) { out[0] = t * c + i; out[1] = (int)acc; break; }
      acc += hv;
    }
  }
  __syncthreads();
}
}  // namespace

__global__ void __launch_bounds__(128) g4_bdr_sk_proj_kernel(
    const float* __restrict__ hf, const float* __restrict__ bt, float* __restrict__ q) {
  pdl_wait(); pdl_trigger();
  __shared__ __align__(16) float xs[GSK_ROWS][512];
  const int lane = threadIdx.x & 31, k = blockIdx.x * 4 + (threadIdx.x >> 5);
  float acc[GSK_ROWS];
  #pragma unroll
  for (int j = 0; j < GSK_ROWS; ++j) acc[j] = 0.f;
  for (int c = 0; c < G4B_DH; c += 512) {
    __syncthreads();
    for (int i = threadIdx.x; i < GSK_ROWS * 128; i += 128) {
      reinterpret_cast<float4*>(xs[i >> 7])[i & 127] = reinterpret_cast<const float4*>(hf + (size_t)(i >> 7) * G4B_DH + c)[i & 127];
    }
    __syncthreads();
    const float4* b = reinterpret_cast<const float4*>(bt + (size_t)k * G4B_DH + c);
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      const float4 bv = b[lane + 32 * u];
      #pragma unroll
      for (int j = 0; j < GSK_ROWS; ++j) {
        const float4 x = reinterpret_cast<const float4*>(xs[j])[lane + 32 * u];
        acc[j] = fmaf(x.x, bv.x, acc[j]); acc[j] = fmaf(x.y, bv.y, acc[j]);
        acc[j] = fmaf(x.z, bv.z, acc[j]); acc[j] = fmaf(x.w, bv.w, acc[j]);
      }
    }
  }
  #pragma unroll
  for (int j = 0; j < GSK_ROWS; ++j) {
    float v = acc[j];
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) q[j * BDR_SHEAD_R + k] = v;
  }
}

__global__ void __launch_bounds__(128, 2) g4_bdr_sk_score_kernel(
    const int8_t* __restrict__ a, const float* __restrict__ as, const float* __restrict__ q, int V,
    float* __restrict__ s, unsigned* __restrict__ h1, int* __restrict__ thr, int row0, int nrows) {
  pdl_wait(); pdl_trigger();
  __shared__ unsigned hs[GSK_RG * GSK_NB1];
  for (int i = threadIdx.x; i < GSK_RG * GSK_NB1; i += blockDim.x) hs[i] = 0u;
  if (row0 == 0 && blockIdx.x == 0 && threadIdx.x < 2 * GSK_ROWS) thr[2 * GSK_ROWS + threadIdx.x] = 0;
  const int lane = threadIdx.x & 31, nw = gridDim.x * (blockDim.x >> 5), gw = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  float qr[GSK_RG][16];
  #pragma unroll
  for (int j = 0; j < GSK_RG; ++j) {
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
      const float4 x = reinterpret_cast<const float4*>(q + (row0 + j) * BDR_SHEAD_R + lane * 16)[t];
      qr[j][4 * t] = x.x; qr[j][4 * t + 1] = x.y; qr[j][4 * t + 2] = x.z; qr[j][4 * t + 3] = x.w;
    }
  }
  __syncthreads();
  const bool b4 = (lane & 16) != 0, b3 = (lane & 8) != 0, b2 = (lane & 4) != 0;
  const int jr = (lane >> 2) & 7;
  const bool writer = (lane & 3) == 0 && row0 + jr < nrows;
  for (int v0 = 4 * gw; v0 < V; v0 += 4 * nw) {
    int4 w[4]; float sc[4];
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      w[u] = v0 + u < V ? __ldcs(reinterpret_cast<const int4*>(a + (size_t)(v0 + u) * BDR_SHEAD_R) + lane) : make_int4(0, 0, 0, 0);
      sc[u] = (writer && v0 + u < V) ? __ldg(as + v0 + u) : 0.f;
    }
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      float acc[8];
      #pragma unroll
      for (int j = 0; j < 8; ++j) acc[j] = 0.f;
      const unsigned wd[4] = {(unsigned)w[u].x ^ 0x80808080u, (unsigned)w[u].y ^ 0x80808080u, (unsigned)w[u].z ^ 0x80808080u, (unsigned)w[u].w ^ 0x80808080u};
      #pragma unroll
      for (int c = 0; c < 4; ++c) {
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
          const float x = gsk_b2f(wd[c], 0x7650u + b);
          #pragma unroll
          for (int j = 0; j < GSK_RG; ++j) acc[j] = fmaf(qr[j][4 * c + b], x, acc[j]);
        }
      }
      float w0[4], w1[2], y;
      #pragma unroll
      for (int i = 0; i < 4; ++i) { const float snd = b4 ? acc[i] : acc[i + 4], kp = b4 ? acc[i + 4] : acc[i]; w0[i] = kp + __shfl_xor_sync(0xffffffffu, snd, 16); }
      #pragma unroll
      for (int i = 0; i < 2; ++i) { const float snd = b3 ? w0[i] : w0[i + 2], kp = b3 ? w0[i + 2] : w0[i]; w1[i] = kp + __shfl_xor_sync(0xffffffffu, snd, 8); }
      { const float snd = b2 ? w1[0] : w1[1], kp = b2 ? w1[1] : w1[0]; y = kp + __shfl_xor_sync(0xffffffffu, snd, 4); }
      y += __shfl_xor_sync(0xffffffffu, y, 2); y += __shfl_xor_sync(0xffffffffu, y, 1);
      if (writer && v0 + u < V) {
        const float sv = y * sc[u];
        s[(size_t)(row0 + jr) * V + v0 + u] = sv;
        atomicAdd(&hs[jr * GSK_NB1 + (gsk_key(sv) >> 22)], 1u);
      }
    }
  }
  __syncthreads();
  const int nr = min(GSK_RG, nrows - row0);
  for (int i = threadIdx.x; i < nr * GSK_NB1; i += blockDim.x) if (hs[i]) atomicAdd(&h1[row0 * GSK_NB1 + i], hs[i]);
}

__global__ void __launch_bounds__(256) g4_bdr_sk_hist2_kernel(
    const float* __restrict__ s, int V, const unsigned* __restrict__ h1, int M,
    unsigned* __restrict__ h2, int* __restrict__ thr) {
  pdl_wait(); pdl_trigger();
  __shared__ unsigned hs[GSK_NB2];
  __shared__ int fb[2];
  const int j = blockIdx.y;
  for (int i = threadIdx.x; i < GSK_NB2; i += 256) hs[i] = 0u;
  if (threadIdx.x == 0) { fb[0] = GSK_NB1 - 1; fb[1] = 0; }
  gsk_find(h1 + j * GSK_NB1, GSK_NB1, M, fb);
  const unsigned t1 = (unsigned)fb[0];
  if (blockIdx.x == 0 && threadIdx.x == 0) { thr[2 * j] = fb[0]; thr[2 * j + 1] = fb[1]; }
  const float* sr = s + (size_t)j * V;
  for (int v = blockIdx.x * 256 + threadIdx.x; v < V; v += gridDim.x * 256) {
    const unsigned k = gsk_key(sr[v]);
    if ((k >> 22) == t1) atomicAdd(&hs[(k >> 11) & (GSK_NB2 - 1)], 1u);
  }
  __syncthreads();
  for (int i = threadIdx.x; i < GSK_NB2; i += 256) if (hs[i]) atomicAdd(&h2[j * GSK_NB2 + i], hs[i]);
}

__global__ void __launch_bounds__(256) g4_bdr_sk_collect_kernel(
    const float* __restrict__ s, int V, const unsigned* __restrict__ h2, int M,
    int* __restrict__ thr, int* __restrict__ ci) {
  pdl_wait(); pdl_trigger();
  __shared__ int fb[2];
  const int j = blockIdx.y;
  const unsigned t1 = (unsigned)thr[2 * j];
  const int above1 = thr[2 * j + 1];
  if (threadIdx.x == 0) { fb[0] = GSK_NB2 - 1; fb[1] = 0; }
  gsk_find(h2 + j * GSK_NB2, GSK_NB2, M - above1, fb);
  const unsigned p = (t1 << 11) | (unsigned)fb[0];
  const int above = above1 + fb[1];
  int* cnt = thr + 2 * GSK_ROWS + 2 * j;
  int* out = ci + (size_t)j * BDR_SHEAD_CAP;
  const float* sr = s + (size_t)j * V;
  for (int v = blockIdx.x * 256 + threadIdx.x; v < V; v += gridDim.x * 256) {
    const unsigned k = gsk_key(sr[v]) >> 11;
    if (k > p) { const int e = atomicAdd(cnt, 1); if (e < M) out[e] = v; }
    else if (k == p) { const int e = above + atomicAdd(cnt + 1, 1); if (e < M) out[e] = v; }
  }
}

__global__ void __launch_bounds__(256) g4_bdr_sk_rescore_kernel(
    const int8_t* __restrict__ w8, const float* __restrict__ ws, const float* __restrict__ hf,
    const int* __restrict__ ci, float* __restrict__ cv, unsigned* __restrict__ h1, unsigned* __restrict__ h2) {
  pdl_wait(); pdl_trigger();
  __shared__ __align__(16) float x[G4B_DH];
  const int j = blockIdx.y, lane = threadIdx.x & 31, e = blockIdx.x * 8 + (threadIdx.x >> 5);
  const int v = ci[(size_t)j * BDR_SHEAD_CAP + e];
  const unsigned* wr = reinterpret_cast<const unsigned*>(w8 + (size_t)v * G4B_DH);
  unsigned wv[G4B_DH / 128];
  #pragma unroll
  for (int t = 0; t < G4B_DH / 128; ++t) wv[t] = __ldcs(wr + lane + 32 * t);
  for (int i = threadIdx.x; i < G4B_DH / 4; i += 256) reinterpret_cast<float4*>(x)[i] = reinterpret_cast<const float4*>(hf + (size_t)j * G4B_DH)[i];
  if (blockIdx.x == 0) {
    for (int i = threadIdx.x; i < GSK_NB1; i += 256) h1[j * GSK_NB1 + i] = 0u;
    for (int i = threadIdx.x; i < GSK_NB2; i += 256) h2[j * GSK_NB2 + i] = 0u;
  }
  __syncthreads();
  float acc = 0.f;
  #pragma unroll
  for (int t = 0; t < G4B_DH / 128; ++t) {
    const float4 xv = reinterpret_cast<const float4*>(x)[lane + 32 * t];
    const unsigned d = wv[t] ^ 0x80808080u;
    acc = fmaf(xv.x, gsk_b2f(d, 0x7650u), acc); acc = fmaf(xv.y, gsk_b2f(d, 0x7651u), acc);
    acc = fmaf(xv.z, gsk_b2f(d, 0x7652u), acc); acc = fmaf(xv.w, gsk_b2f(d, 0x7653u), acc);
  }
  for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
  if (lane == 0) cv[(size_t)j * BDR_SHEAD_CAP + e] = acc * ws[v];
}

__global__ void __launch_bounds__(256) g4_bdr_sk_top16_kernel(
    const float* __restrict__ cv, const int* __restrict__ ci, int M, float* __restrict__ val, int* __restrict__ idx) {
  pdl_wait(); pdl_trigger();
  __shared__ float wv[8]; __shared__ int wi[8]; __shared__ int win;
  const int j = blockIdx.x, t = threadIdx.x, lane = t & 31;
  float lv[BDR_SHEAD_CAP / 256]; int li[BDR_SHEAD_CAP / 256];
  #pragma unroll
  for (int k = 0; k < BDR_SHEAD_CAP / 256; ++k) {
    const int e = t + 256 * k; const bool ok = e < M;
    lv[k] = ok ? cv[(size_t)j * BDR_SHEAD_CAP + e] : -INFINITY;
    li[k] = ok ? ci[(size_t)j * BDR_SHEAD_CAP + e] : 0x7fffffff;
  }
  for (int r = 0; r < G4B_DTOPK; ++r) {
    float bv = -INFINITY; int bi = 0x7fffffff;
    #pragma unroll
    for (int k = 0; k < BDR_SHEAD_CAP / 256; ++k) if (lv[k] > bv || (lv[k] == bv && li[k] < bi)) { bv = lv[k]; bi = li[k]; }
    for (int o = 16; o; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o); const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { wv[t >> 5] = bv; wi[t >> 5] = bi; }
    __syncthreads();
    if (t == 0) {
      for (int k = 1; k < 8; ++k) if (wv[k] > wv[0] || (wv[k] == wv[0] && wi[k] < wi[0])) { wv[0] = wv[k]; wi[0] = wi[k]; }
      val[j * G4B_DTOPK + r] = wv[0]; idx[j * G4B_DTOPK + r] = wi[0]; win = wi[0];
    }
    __syncthreads();
    const int wid = win;
    #pragma unroll
    for (int k = 0; k < BDR_SHEAD_CAP / 256; ++k) if (li[k] == wid) { lv[k] = -INFINITY; li[k] = 0x7fffffff; }
  }
}

int g4_bdr_shead_grid() {
  int dev = 0, nsm = 0, per = 0;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, g4_bdr_sk_score_kernel, 128, 0);
  return (per > 0 ? per : 1) * (nsm > 0 ? nsm : 1);
}

void launch_g4_bdr_shead(const float* hf, const float* bt, const int8_t* a, const float* as,
                         const int8_t* w8, const float* ws, int V, int M, int grid,
                         float* q, float* s, unsigned* hist, int* thr, int* ci, float* cv,
                         float* val, int* idx, int rows, cudaStream_t st) {
  unsigned* h1 = hist;
  unsigned* h2 = hist + GSK_ROWS * GSK_NB1;
  launch_k(g4_bdr_sk_proj_kernel, dim3(BDR_SHEAD_R / 4), dim3(128), 0, st, hf, bt, q);
  for (int r0 = 0; r0 < rows; r0 += GSK_RG) {
    launch_k(g4_bdr_sk_score_kernel, dim3(grid), dim3(128), 0, st, a, as, (const float*)q, V, s, h1, thr, r0, rows);
  }
  launch_k(g4_bdr_sk_hist2_kernel, dim3(GSK_G2, rows), dim3(256), 0, st, (const float*)s, V, (const unsigned*)h1, M, h2, thr);
  launch_k(g4_bdr_sk_collect_kernel, dim3(GSK_G2, rows), dim3(256), 0, st, (const float*)s, V, (const unsigned*)h2, M, thr, ci);
  launch_k(g4_bdr_sk_rescore_kernel, dim3(M / 8, rows), dim3(256), 0, st, w8, ws, hf, (const int*)ci, cv, h1, h2);
  launch_k(g4_bdr_sk_top16_kernel, dim3(rows), dim3(256), 0, st, (const float*)cv, (const int*)ci, M, val, idx);
}

namespace {
__device__ __forceinline__ float g4_hb_lu(const float* ed, const float* row12, float m) {
  int b = 0;
  #pragma unroll
  for (int e = 0; e < 11; ++e) b += m >= ed[e] ? 1 : 0;
  return row12[b];
}
}  // namespace

__global__ void __launch_bounds__(32 * G4B_DTOPK) g4_bdr_branch_tree_kernel(
    const float* __restrict__ hp, const float* __restrict__ val, const int* __restrict__ idx,
    const uint16_t* __restrict__ pc, const uint16_t* __restrict__ sc,
    int* __restrict__ toks, const int* __restrict__ alt, const int* __restrict__ alt3,
    const float* __restrict__ marg, const float* __restrict__ tab,
    uint8_t* __restrict__ wk, int* __restrict__ cfg, const int* __restrict__ cpl, const int* __restrict__ go, int nj) {
  constexpr int NB = 12, NT = (NB - 1) + 3 * 7 * NB, G4_VOCAB = 262144;
  __shared__ float s_tab[NT], s_m[7], s_a[G4B_DRANK], s_score[G4B_DTOPK], s_rsc[5];
  __shared__ int s_alt[7], s_alt3[7], s_go, s_cpl, s_toks[16], s_rtok[5];
  for (int q = threadIdx.x; q < NT; q += blockDim.x) s_tab[q] = tab[q];
  pdl_wait(); pdl_trigger();
  const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (threadIdx.x < 7) { s_m[threadIdx.x] = marg[threadIdx.x]; s_alt[threadIdx.x] = alt[threadIdx.x]; s_alt3[threadIdx.x] = alt3[threadIdx.x]; }
  if (threadIdx.x < 8) s_toks[threadIdx.x] = toks[threadIdx.x];
  if (threadIdx.x == 0) { s_go = *go; s_cpl = *cpl; }
  __syncthreads();
  if (s_go <= 0) return;

  const float* ed = s_tab;
  const float* t_pi = s_tab + (NB - 1);
  const float* t_rho = t_pi + 7 * NB;
  const float* t_rho3 = t_rho + 7 * NB;

  if (s_cpl > 0) {
    if (threadIdx.x != 0) return;
    float v2[7], v3[7], R[8]; R[0] = 1.f;
    for (int j = 0; j < 7; ++j) {
      int b = 0; for (int e = 0; e < NB - 1; ++e) b += s_m[j] >= ed[e] ? 1 : 0;
      const float p = t_pi[j * NB + b];
      v2[j] = s_alt[j] >= 0 ? R[j] * (1.f - p) * t_rho[j * NB + b] : -1.f;
      v3[j] = (s_alt[j] >= 0 && s_alt3[j] >= 0) ? R[j] * (1.f - p) * t_rho3[j * NB + b] : -1.f;
      R[j + 1] = R[j] * p;
    }
    int L = 7, nl = 0, dep[3] = {0, 0, 0}, rk[3] = {0, 0, 0}; float bestE = -1.f;
    for (int Lc = 7; Lc >= 4; --Lc) {
      const int want = 7 - Lc; bool c2[7] = {}, c3[7] = {}; int pd[3], pr[3], got = 0; float e = 1.f;
      for (int q = 1; q <= Lc; ++q) e += R[q];
      for (int q = 0; q < want; ++q) {
        float bv = -0.5f; int bj = -1, br = 0;
        for (int jj = 0; jj < Lc; ++jj) {
          if (!c2[jj] && v2[jj] > bv) { bv = v2[jj]; bj = jj; br = 2; }
          if (c2[jj] && !c3[jj] && v3[jj] > bv) { bv = v3[jj]; bj = jj; br = 3; }
        }
        if (bj < 0) break;
        if (br == 2) c2[bj] = true; else c3[bj] = true;
        pd[got] = bj + 1; pr[got] = br; ++got; e += bv;
      }
      if (got < want) continue;
      if (e > bestE) { bestE = e; L = Lc; nl = want; for (int q = 0; q < want; ++q) { dep[q] = pd[q]; rk[q] = pr[q]; } }
    }
    for (int x = 0; x < nl; ++x) for (int y = x + 1; y < nl; ++y)
      if (dep[y] < dep[x] || (dep[y] == dep[x] && rk[y] < rk[x])) { int tmp = dep[x]; dep[x] = dep[y]; dep[y] = tmp; tmp = rk[x]; rk[x] = rk[y]; rk[y] = tmp; }
    uint8_t t[128]; for (int q = 0; q < 128; ++q) t[q] = 0;
    for (int r = 0; r < 16; ++r) t[64 + r] = 0xffu;
    for (int r = 0; r <= L; ++r) { t[r] = (uint8_t)r; t[64 + r] = r == 0 ? 0xffu : (uint8_t)(r - 1); }
    for (int q = 0; q < nl; ++q) {
      const int row = L + 1 + q;
      t[row] = (uint8_t)dep[q];
      t[32 + row] = (uint8_t)(rk[q] - 1);
      t[64 + row] = (uint8_t)(dep[q] - 1);
      toks[row] = rk[q] == 2 ? s_alt[dep[q] - 1] : s_alt3[dep[q] - 1];
    }
    int o = 16; for (int r = 0; r <= L; ++r) { t[o++] = (uint8_t)r; for (int q = 0; q < nl; ++q) if (dep[q] == r + 1) t[o++] = (uint8_t)((L + 1 + q) | 0x80); }
    for (int q = 0; q < 128; ++q) wk[q] = t[q];
    cfg[0] = L; cfg[1] = nl;
    for (int q = 0; q < 14; ++q) cfg[2 + q] = q < nl ? (((dep[q] - 1) << 8) | dep[q]) : 0;
    return;
  }

  const int M_tree = (s_go >= 8 && s_go <= 16) ? s_go : 8;
  const int N_draft = M_tree - 1;
  const int J = nj < 7 ? nj : 7;

  auto eval_rank5 = [&](int j, int prev_tok) {
    const int pt = (prev_tok >= 0 && prev_tok < G4_VOCAB) ? prev_tok : s_toks[0];
    if (threadIdx.x < G4B_DRANK)
      s_a[threadIdx.x] = gb_bf2f(pc[(size_t)pt * G4B_DRANK + threadIdx.x]) * hp[(size_t)j * G4B_DRANK + threadIdx.x];
    if (w == 0 && lane < 5) { s_rtok[lane] = -1; s_rsc[lane] = -1e30f; }
    __syncthreads();
    {
      const uint16_t* scr = sc + (size_t)idx[j * G4B_DTOPK + w] * G4B_DRANK;
      float sm = 0.f;
      for (int r = lane; r < G4B_DRANK; r += 32) sm = fmaf(s_a[r], gb_bf2f(scr[r]), sm);
      for (int o = 16; o; o >>= 1) sm += __shfl_xor_sync(0xffffffffu, sm, o);
      if (lane == 0) s_score[w] = val[j * G4B_DTOPK + w] + sm;
    }
    __syncthreads();
    if (w == 0 && lane < G4B_DTOPK) {
      const float sl = s_score[lane];
      const int il = idx[j * G4B_DTOPK + lane];
      int rk = 0;
      #pragma unroll
      for (int k = 0; k < G4B_DTOPK; ++k) {
        const float sk = s_score[k];
        rk += (sk > sl || (sk == sl && k < lane)) ? 1 : 0;
      }
      if (rk < 5) { s_rtok[rk] = il; s_rsc[rk] = sl; }
    }
    __syncthreads();
  };

  __shared__ int sp_tok[7][5];
  __shared__ float sp_m[7][5];
  for (int j = 0; j < J; ++j) {
    eval_rank5(j, s_toks[j]);
    if (w == 0 && lane < 5) {
      sp_tok[j][lane] = s_rtok[lane];
      sp_m[j][lane] = lane == 0 ? 0.f : (s_rtok[lane] >= 0 ? fmaxf(0.f, s_rsc[0] - s_rsc[lane]) : 1e30f);
    }
    __syncthreads();
  }

  __shared__ int bn_tok[7];
  __shared__ float bn_m[7];
  if (w == 0 && lane < 7) { bn_tok[lane] = -1; bn_m[lane] = 1e30f; }
  __syncthreads();

  if (J >= 2) {
    eval_rank5(1, sp_tok[0][1]);
    if (threadIdx.x == 0 && sp_tok[0][1] >= 0) {
      bn_tok[0] = s_rtok[0]; bn_m[0] = s_rtok[1] >= 0 ? fmaxf(0.f, s_rsc[0] - s_rsc[1]) : 1e30f;
      bn_tok[1] = s_rtok[1]; bn_m[1] = bn_m[0];
    }
    __syncthreads();
    eval_rank5(1, sp_tok[0][2]);
    if (threadIdx.x == 0 && sp_tok[0][2] >= 0) {
      bn_tok[3] = s_rtok[0]; bn_m[3] = s_rtok[1] >= 0 ? fmaxf(0.f, s_rsc[0] - s_rsc[1]) : 1e30f;
    }
    __syncthreads();
  }
  if (J >= 3) {
    eval_rank5(2, bn_tok[0]);
    if (threadIdx.x == 0 && bn_tok[0] >= 0) {
      bn_tok[2] = s_rtok[0]; bn_m[2] = s_rtok[1] >= 0 ? fmaxf(0.f, s_rsc[0] - s_rsc[1]) : 1e30f;
    }
    __syncthreads();
    eval_rank5(2, sp_tok[1][1]);
    if (threadIdx.x == 0 && sp_tok[1][1] >= 0) {
      bn_tok[4] = s_rtok[0]; bn_m[4] = s_rtok[1] >= 0 ? fmaxf(0.f, s_rsc[0] - s_rsc[1]) : 1e30f;
    }
    __syncthreads();
  }
  if (J >= 4) {
    eval_rank5(3, bn_tok[4]);
    if (threadIdx.x == 0 && bn_tok[4] >= 0) {
      bn_tok[5] = s_rtok[0]; bn_m[5] = s_rtok[1] >= 0 ? fmaxf(0.f, s_rsc[0] - s_rsc[1]) : 1e30f;
    }
    __syncthreads();
    eval_rank5(3, sp_tok[2][1]);
    if (threadIdx.x == 0 && sp_tok[2][1] >= 0) {
      bn_tok[6] = s_rtok[0]; bn_m[6] = s_rtok[1] >= 0 ? fmaxf(0.f, s_rsc[0] - s_rsc[1]) : 1e30f;
    }
    __syncthreads();
  }

  if (threadIdx.x != 0) return;

  constexpr float GMUL = 1.45f;
  float pi[7], rho2[7], rho3[7], R[8];
  R[0] = 1.f;
  for (int j = 0; j < 7; ++j) {
    const float ms = j < J ? sp_m[j][1] * GMUL : 10.f;
    pi[j]   = g4_hb_lu(ed, t_pi + j * NB, ms);
    rho2[j] = g4_hb_lu(ed, t_rho + j * NB, ms);
    rho3[j] = g4_hb_lu(ed, t_rho3 + j * NB, ms);
    R[j + 1] = R[j] * pi[j];
  }

  constexpr int NP = 22;
  int   p_tok[NP], p_sf[NP], p_req[NP];
  float p_ev[NP];
  for (int j = 0; j < 7; ++j) {
    const int t2 = (j < J && sp_tok[j][1] != s_toks[1 + j]) ? sp_tok[j][1] : -1;
    p_tok[j] = t2; p_sf[j] = j; p_req[j] = -1;
    p_ev[j] = t2 >= 0 ? R[j] * (1.f - pi[j]) * rho2[j] : -1.f;
  }
  for (int j = 0; j < 5; ++j) {
    const int u = 7 + j;
    const int t3 = (j < J && sp_tok[j][2] != s_toks[1 + j] && sp_tok[j][2] != sp_tok[j][1]) ? sp_tok[j][2] : -1;
    const float decay = expf(-0.45f * fmaxf(0.f, sp_m[j][2] - sp_m[j][1] - 0.30f));
    p_tok[u] = t3; p_sf[u] = j; p_req[u] = -1;
    p_ev[u] = t3 >= 0 ? R[j] * (1.f - pi[j]) * rho3[j] * decay : -1.f;
  }
  {
    const int t40 = J >= 1 ? sp_tok[0][3] : -1;
    p_tok[12] = t40; p_sf[12] = 0; p_req[12] = -1;
    p_ev[12] = t40 >= 0 ? R[0] * (1.f - pi[0]) * rho3[0] * 0.58f * expf(-0.55f * fmaxf(0.f, sp_m[0][3] - sp_m[0][2])) : -1.f;
    const int t41 = J >= 2 ? sp_tok[1][3] : -1;
    p_tok[13] = t41; p_sf[13] = 1; p_req[13] = -1;
    p_ev[13] = t41 >= 0 ? R[1] * (1.f - pi[1]) * rho3[1] * 0.55f * expf(-0.55f * fmaxf(0.f, sp_m[1][3] - sp_m[1][2])) : -1.f;
    const int t50 = J >= 1 ? sp_tok[0][4] : -1;
    p_tok[14] = t50; p_sf[14] = 0; p_req[14] = -1;
    p_ev[14] = t50 >= 0 ? R[0] * (1.f - pi[0]) * rho3[0] * 0.36f * expf(-0.55f * fmaxf(0.f, sp_m[0][4] - sp_m[0][3])) : -1.f;
  }
  {
    const float pic0 = g4_hb_lu(ed, t_pi + 1 * NB, bn_m[0] * GMUL);
    const float rhc0 = g4_hb_lu(ed, t_rho + 1 * NB, bn_m[0] * GMUL);
    p_tok[15] = bn_tok[0]; p_sf[15] = 0; p_req[15] = 0;
    p_ev[15] = (bn_tok[0] >= 0 && p_ev[0] > 0.f) ? p_ev[0] * pic0 : -1.f;

    p_tok[16] = (bn_tok[1] >= 0 && bn_tok[1] != bn_tok[0]) ? bn_tok[1] : -1; p_sf[16] = 0; p_req[16] = 0;
    p_ev[16] = (p_tok[16] >= 0 && p_ev[0] > 0.f) ? p_ev[0] * (1.f - pic0) * rhc0 : -1.f;

    const float pic02 = g4_hb_lu(ed, t_pi + 2 * NB, bn_m[2] * GMUL);
    p_tok[17] = bn_tok[2]; p_sf[17] = 0; p_req[17] = 15;
    p_ev[17] = (bn_tok[2] >= 0 && p_ev[15] > 0.f) ? p_ev[15] * pic02 : -1.f;

    const float pic03 = g4_hb_lu(ed, t_pi + 1 * NB, bn_m[3] * GMUL);
    p_tok[18] = bn_tok[3]; p_sf[18] = 0; p_req[18] = 7;
    p_ev[18] = (bn_tok[3] >= 0 && p_ev[7] > 0.f) ? p_ev[7] * pic03 : -1.f;

    const float pic1 = g4_hb_lu(ed, t_pi + 2 * NB, bn_m[4] * GMUL);
    p_tok[19] = bn_tok[4]; p_sf[19] = 1; p_req[19] = 1;
    p_ev[19] = (bn_tok[4] >= 0 && p_ev[1] > 0.f) ? p_ev[1] * pic1 : -1.f;

    const float pic12 = g4_hb_lu(ed, t_pi + 3 * NB, bn_m[5] * GMUL);
    p_tok[20] = bn_tok[5]; p_sf[20] = 1; p_req[20] = 19;
    p_ev[20] = (bn_tok[5] >= 0 && p_ev[19] > 0.f) ? p_ev[19] * pic12 : -1.f;

    const float pic2 = g4_hb_lu(ed, t_pi + 3 * NB, bn_m[6] * GMUL);
    p_tok[21] = bn_tok[6]; p_sf[21] = 2; p_req[21] = 2;
    p_ev[21] = (bn_tok[6] >= 0 && p_ev[2] > 0.f) ? p_ev[2] * pic2 : -1.f;
  }

  const int L_max = J < N_draft ? J : N_draft;
  const int L_min = L_max < 3 ? L_max : 3;
  int best_L = L_max;
  int best_sel[13]; for (int q = 0; q < 13; ++q) best_sel[q] = -1;
  float best_val = -1.f;

  for (int Lc = L_max; Lc >= L_min; --Lc) {
    const int want = N_draft - Lc;
    if (want > 12) continue;
    bool sel[NP];
    for (int u = 0; u < NP; ++u) sel[u] = false;
    int chosen[13]; int got = 0; float lsum = 0.f;
    for (int q = 0; q < want; ++q) {
      int bu = -1; float bev = -1.f;
      for (int u = 0; u < NP; ++u) {
        if (sel[u] || p_tok[u] < 0 || p_sf[u] >= Lc) continue;
        if (p_req[u] >= 0 && !sel[p_req[u]]) continue;
        if (p_ev[u] > bev) { bev = p_ev[u]; bu = u; }
      }
      if (bu < 0) break;
      sel[bu] = true; chosen[got++] = bu;
      lsum += fmaxf(0.f, bev);
    }
    if (got < want) continue;
    float csum = 1.f; for (int d = 1; d <= Lc; ++d) csum += R[d];
    if (csum + lsum > best_val) {
      best_val = csum + lsum; best_L = Lc;
      for (int q = 0; q < want; ++q) best_sel[q] = chosen[q];
    }
  }

  const int L = best_L;
  const int nl = N_draft - L;
  int u_row[NP]; for (int u = 0; u < NP; ++u) u_row[u] = -1;
  uint8_t par[16], dp[16], flen[16], anc[16];
  for (int r = 0; r < 16; ++r) { par[r] = 0xffu; dp[r] = 0; flen[r] = 0; anc[r] = 0; }
  for (int r = 0; r <= L; ++r) {
    par[r] = r == 0 ? 0xffu : (uint8_t)(r - 1);
    dp[r] = (uint8_t)r;
    flen[r] = (uint8_t)r;
  }
  for (int q = 0; q < nl; ++q) {
    const int u = best_sel[q];
    const int row = L + 1 + q;
    u_row[u] = row;
    const int pr = p_req[u] < 0 ? p_sf[u] : u_row[p_req[u]];
    par[row] = (uint8_t)pr;
    dp[row] = (uint8_t)(dp[pr] + 1);
    flen[row] = (uint8_t)(p_sf[u] + 1);
    toks[row] = p_tok[u];
  }

  uint8_t t[128];
  for (int q = 0; q < 128; ++q) t[q] = 0u;
  for (int r = 0; r < 16; ++r) t[64 + r] = 0xffu;
  for (int r = 0; r < M_tree; ++r) {
    t[r] = dp[r];
    t[64 + r] = par[r];
    t[96 + r] = flen[r];
    t[112 + r] = anc[r];
  }
  for (int q = 0; q < 128; ++q) wk[q] = t[q];
  cfg[0] = L; cfg[1] = nl;
  for (int q = 0; q < 14; ++q) {
    const int row = L + 1 + q;
    cfg[2 + q] = q < nl ? (((int)par[row] << 8) | (int)dp[row]) : 0;
  }
}

void launch_g4_bdr_hcap(const float* hp, const float* val, const int* idx, const uint16_t* pc, const uint16_t* sc,
                        int* toks, const int* alt, const int* alt3, const float* marg, const float* tab,
                        uint8_t* wk, int* cfg, const int* cpl, const int* go, int nj, cudaStream_t st) {
  launch_k(g4_bdr_branch_tree_kernel, dim3(1), dim3(32 * G4B_DTOPK), 0, st,
           hp, val, idx, pc, sc, toks, alt, alt3, marg, tab, wk, cfg, cpl, go, nj);
}

}  // namespace yskn
