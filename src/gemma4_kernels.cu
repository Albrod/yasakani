// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
#include "pdl.cuh"
#include "volta_compat.cuh"
#include "a8_prologue.cuh"
#include "gemma4_kernels.hpp"
#include "q35_kvx_post_combine.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <cfloat>
#include <cmath>

namespace yskn {

namespace {

__device__ __forceinline__ float g4_bf2f(uint16_t u) { return __uint_as_float((unsigned)u << 16); }
__device__ __forceinline__ uint16_t g4_f2bf(float f) { return yskn_f2bf_rne(f); }
__device__ __forceinline__ float g4_rbf(float f) { return g4_bf2f(g4_f2bf(f)); }

__device__ __forceinline__ uint32_t g4_read_win(const uint32_t* w, uint32_t start, uint32_t width) {
  const uint32_t idx = start >> 5, sh = start & 31;
  uint32_t v = w[idx] >> sh;
  if (sh + width > 32) v |= w[idx + 1] << (32 - sh);
  return v & ((1u << width) - 1u);
}

__device__ __forceinline__ void g4_inv_h512(float* buf, const int8_t* sg) {
  __shared__ float fw_tmp[512];
  const float v = fwht512_v(buf[threadIdx.x], buf, fw_tmp);
  buf[threadIdx.x] = __fmul_rn(__fmul_rn(v, 0.044194173824159216f), (float)sg[threadIdx.x]);
  __syncthreads();
}

// 256-thread FWHT-512 in registers + 1 shared array: exact same butterfly order as fwht512_blocks / fwht512_v!
__device__ __forceinline__ void g4_fwht512_256(float& v0, float& v1, float* s_fw) {
  const int tid = threadIdx.x, lane = tid & 31;
  #pragma unroll
  for (int h = 1; h < 32; h <<= 1) {
    const float q0 = __shfl_xor_sync(0xffffffffu, v0, h);
    const float q1 = __shfl_xor_sync(0xffffffffu, v1, h);
    v0 = (lane & h) ? __fsub_rn(q0, v0) : __fadd_rn(v0, q0);
    v1 = (lane & h) ? __fsub_rn(q1, v1) : __fadd_rn(v1, q1);
  }
  #pragma unroll
  for (int h = 32; h < 256; h <<= 1) {
    s_fw[tid] = v0;
    s_fw[tid + 256] = v1;
    __syncthreads();
    const float q0 = s_fw[tid ^ h];
    const float q1 = s_fw[(tid + 256) ^ h];
    v0 = (tid & h) ? __fsub_rn(q0, v0) : __fadd_rn(v0, q0);
    v1 = (tid & h) ? __fsub_rn(q1, v1) : __fadd_rn(v1, q1);
    __syncthreads();
  }
  {
    const float a = v0, b = v1;
    v0 = __fadd_rn(a, b);
    v1 = __fsub_rn(a, b);
  }
}

__device__ __forceinline__ void g4_a8_tail_256(float v0, float v1, float* s_fw, unsigned* s_amax,
                                               int8_t* qx_blk, float* alpha_blk, int lo_tok) {
  const int tid = threadIdx.x;
  if (tid == 0) *s_amax = 0u;
  g4_fwht512_256(v0, v1, s_fw);
  v0 = round_f16(__fmul_rn(v0, 0.044194173824159216f));
  v1 = round_f16(__fmul_rn(v1, 0.044194173824159216f));
  unsigned mx = max(__float_as_uint(fabsf(v0)), __float_as_uint(fabsf(v1)));
  #pragma unroll
  for (int o = 16; o; o >>= 1) mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  if ((tid & 31) == 0) atomicMax(s_amax, mx);
  __syncthreads();
  const float al = __fdiv_rn(__uint_as_float(*s_amax), 127.f);
  if (tid == 0) *alpha_blk = al;
  const float r0 = al > 0.f ? __fdiv_rn(v0, al) : 0.f;
  const float r1 = al > 0.f ? __fdiv_rn(v1, al) : 0.f;
  int q0 = __float2int_rn(r0); q0 = q0 < -127 ? -127 : (q0 > 127 ? 127 : q0);
  int q1 = __float2int_rn(r1); q1 = q1 < -127 ? -127 : (q1 > 127 ? 127 : q1);
  qx_blk[lo_tok >= 0 ? a8_lo_off(tid, lo_tok) : tid] = (int8_t)q0;
  qx_blk[lo_tok >= 0 ? a8_lo_off(tid + 256, lo_tok) : (tid + 256)] = (int8_t)q1;
}

__device__ __forceinline__ float g4_blk_ss_256(float x0, float x1, float* s_red8) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  float sq = __fadd_rn(__fmul_rn(x0, x0), __fmul_rn(x1, x1));
  #pragma unroll
  for (int o = 16; o; o >>= 1) sq = __fadd_rn(sq, __shfl_xor_sync(0xffffffffu, sq, o));
  if (lane == 0) s_red8[warp] = sq;
  __syncthreads();
  float sb = 0.f;
  if (tid == 0) {
    #pragma unroll
    for (int w = 0; w < 8; ++w) sb = __fadd_rn(sb, s_red8[w]);
  }
  return sb;
}

__device__ __forceinline__ void g4_st_cg_f32(float* p, float v) {
#if defined(__HIP_PLATFORM_AMD__)
  __hip_atomic_store(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
  asm volatile("st.global.cg.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory");
#endif
}
__device__ __forceinline__ float g4_ld_cg_f32(const float* p) {
#if defined(__HIP_PLATFORM_AMD__)
  return __hip_atomic_load(const_cast<float*>(p), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
  float v;
  asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
  return v;
#endif
}
__device__ __forceinline__ unsigned g4_ld_acq_u32(const unsigned* p) {
#if defined(__HIP_PLATFORM_AMD__)
  return __hip_atomic_load(const_cast<unsigned*>(p), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
#else
  unsigned v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
#endif
}
__device__ __forceinline__ void g4_st_rel_u32(unsigned* p, unsigned v) {
#if defined(__HIP_PLATFORM_AMD__)
  __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
#else
  asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#endif
}

// Lock-step 11-CTA RMSNorm reduction using double-buffered per-token ss_tok[32] (parity = ep & 1).
__device__ __forceinline__ float g4_sync_rms11(float sb, int blk, float eps, float* ss_tok32,
                                               unsigned* cnt_tok, unsigned* ep_tok, float* s_r) {
  if (threadIdx.x == 0) {
    const unsigned ep = g4_ld_acq_u32(ep_tok);
    float* const ss_buf = ss_tok32 + (ep & 1u) * 16u;
    g4_st_cg_f32(ss_buf + blk, sb);
    __threadfence();
    if (atomicAdd(cnt_tok, 1u) == 10u) {
      atomicExch(cnt_tok, 0u);
      __threadfence();
      g4_st_rel_u32(ep_tok, ep + 1u);
    } else {
      while (g4_ld_acq_u32(ep_tok) == ep) __nanosleep(32);
    }
    float tot = 0.f;
    #pragma unroll
    for (int b = 0; b < 11; ++b) tot = __fadd_rn(tot, g4_ld_cg_f32(ss_buf + b));
    *s_r = rsqrtf(__fadd_rn(__fdiv_rn(tot, (float)G4_LH), eps));
  }
  __syncthreads();
  return *s_r;
}

__device__ __forceinline__ float g4_rms_ss11(const float* ss11, float eps) {
  float tot = 0.f;
  #pragma unroll
  for (int b = 0; b < 11; ++b) tot = __fadd_rn(tot, ss11[b]);
  return rsqrtf(__fadd_rn(__fdiv_rn(tot, (float)G4_LH), eps));
}

__device__ __forceinline__ unsigned g4_anc_mask_row(const uint8_t* wk, int m) {
  unsigned mask = 0u;
  int c = m;
  #pragma unroll
  for (int iter = 0; iter < 16; ++iter) {
    if (c < 0 || c >= 16) break;
    mask |= (1u << c);
    if (c == 0) break;
    c = (int)wk[64 + c];
  }
  return mask;
}

__device__ __forceinline__ void g4_r4_init_cb32(float* s_cb) {
  const int tid = threadIdx.x;
  if (tid < 32) {
    if (tid < 8)       s_cb[tid] = -yskn_kvx::rotg4_g4_pos(7 - tid);
    else if (tid < 16) s_cb[tid] =  yskn_kvx::rotg4_g4_pos(tid - 8);
    else if (tid < 24) s_cb[tid] = -yskn_kvx::rotg4_m4_pos(23 - tid);
    else               s_cb[tid] =  yskn_kvx::rotg4_m4_pos(tid - 24);
  }
}

__device__ __forceinline__ void g4_warp_inv_rht256(float v[16], int lane16) {
  #pragma unroll
  for (int st = 1; st < 16; st <<= 1) {
    #pragma unroll
    for (int i = 0; i < 16; i += (st << 1)) {
      #pragma unroll
      for (int j = 0; j < st; ++j) {
        const float a = v[i + j];
        const float b = v[i + j + st];
        v[i + j]      = __fadd_rn(a, b);
        v[i + j + st] = __fadd_rn(a, -b);
      }
    }
  }
  #pragma unroll
  for (int st = 1; st < 16; st <<= 1) {
    const bool hi = (lane16 & st) != 0;
    #pragma unroll
    for (int u = 0; u < 16; ++u) {
      const float other = __shfl_xor_sync(0xffffffffu, v[u], st);
      v[u] = hi ? __fadd_rn(other, -v[u]) : __fadd_rn(v[u], other);
    }
  }
  #pragma unroll
  for (int u = 0; u < 16; ++u) {
    v[u] = __fmul_rn(__fmul_rn(v[u], 0.0625f), yskn_kvx::kvx_default_sign(lane16 * 16 + u));
  }
}

__device__ __forceinline__ uint4 g4_pack8_bf16(const float* v) {
  uint16_t h[8];
  #pragma unroll
  for (int i = 0; i < 8; ++i) h[i] = g4_f2bf(v[i]);
  uint4 out;
  memcpy(&out, h, 16);
  return out;
}

__device__ __forceinline__ void g4_r4_unpack_inv_store512(
    const uint8_t* __restrict__ pay, const uint16_t* __restrict__ scl,
    size_t row, int lane, const float* __restrict__ s_cb, uint16_t* __restrict__ dst_row512) {
  const int half = lane >> 4;
  const int lane16 = lane & 15;
  const int grp32 = lane16 >> 1;
  const size_t sub = row * 2 + half;
  const uint64_t pk = *reinterpret_cast<const uint64_t*>(scl + sub * 4);
  const uint16_t svb = (uint16_t)(pk & 0x7FFFu);
  const uint32_t rg = (uint32_t)((pk >> (16 + 6 * grp32)) & 63ull);
  const float sc_g = (svb && rg)
      ? __fmul_rn(__fmul_rn(yskn_kvx::kvx_bf16_bits_to_f32(svb), 1.0f / 63.0f), (float)rg)
      : 0.0f;
  const float* cb = s_cb + (((int)((pk >> 15) & 1ull)) << 4);
  const uint2 w2 = reinterpret_cast<const uint2*>(pay + row * 256)[lane];
  float v[16];
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    v[i]     = __fmul_rn(cb[(w2.x >> (4 * i)) & 15u], sc_g);
    v[8 + i] = __fmul_rn(cb[(w2.y >> (4 * i)) & 15u], sc_g);
  }
  g4_warp_inv_rht256(v, lane16);
  *reinterpret_cast<uint4*>(dst_row512 + lane * 16)     = g4_pack8_bf16(v);
  *reinterpret_cast<uint4*>(dst_row512 + lane * 16 + 8) = g4_pack8_bf16(v + 8);
}

}  // namespace

__global__ void g4_init_rope_kernel(float* inv_sl, float sl_theta, float* inv_gl, float gl_theta) {
  const int d = threadIdx.x;
  if (d < 128) {
    inv_sl[d] = 1.0f / powf(sl_theta, (float)(2 * d) / 256.0f);
  }
  if (d < 256) {
    // Proportional RoPE: partial_rotary_factor = 0.25 -> 64 angles rotated, 192 nope angles = 0.0f
    inv_gl[d] = (d < 64) ? (1.0f / powf(gl_theta, (float)(2 * d) / 512.0f)) : 0.0f;
  }
}

void launch_g4_init_rope(float* inv_sl, float sl_theta, float* inv_gl, float gl_theta, cudaStream_t st) {
  g4_init_rope_kernel<<<1, 256, 0, st>>>(inv_sl, sl_theta, inv_gl, gl_theta);
}

// Fast 11-CTA parallel Embed + ScaledWordEmbedding (73.5f) + LN1 + H512 A8
__global__ void __launch_bounds__(256, 5) g4_embed_ln1_a8_11_kernel(
    const uint32_t* __restrict__ codes, int K, const uint16_t* __restrict__ lut16, const uint16_t* __restrict__ scale16,
    const int8_t* __restrict__ emb_sg, const int* __restrict__ d_toks, float* __restrict__ h,
    const uint16_t* __restrict__ ln1, float eps, const int8_t* __restrict__ q_sg_in,
    int8_t* __restrict__ qx, float* __restrict__ alpha,
    float* norm_ss, unsigned* norm_cnt, unsigned* norm_ep, int lo) {
  pdl_wait(); pdl_trigger();
  __shared__ float s_fw[512];
  __shared__ float s_red8[8];
  __shared__ float s_r;
  __shared__ unsigned s_amax;

  const int blk = blockIdx.x, tok = blockIdx.y, tid = threadIdx.x;
  const int n0 = blk * 512 + tid, n1 = n0 + 256;
  const int seqs = G4_H / 256, wps = 4 * K;
  const int id = d_toks[tok];
  const uint32_t* row = codes + (size_t)id * seqs * wps;
  const float sc = h2f(scale16[id]);

  {
    const int q = 2 * blk + (tid >> 7), j = tid & 127;
    const uint32_t* w = row + q * wps;
    const uint32_t e = (uint32_t)K * (j + 1);
    const uint32_t s = (e >= 12u) ? g4_read_win(w, e - 12u, 12u) : (g4_read_win(w, 0u, e) << (12u - e));
    s_fw[(tid >> 7) * 256 + 2 * j] = __fmul_rn(h2f(lut16[2 * s]), sc);
    s_fw[(tid >> 7) * 256 + 2 * j + 1] = __fmul_rn(h2f(lut16[2 * s + 1]), sc);
  }
  __syncthreads();
  float v0 = s_fw[tid], v1 = s_fw[tid + 256];
  __syncthreads();
  g4_fwht512_256(v0, v1, s_fw);

  float h0 = 0.f, h1 = 0.f;
  if (n0 < G4_LH) h0 = g4_rbf(g4_rbf(__fmul_rn(__fmul_rn(v0, 0.044194173824159216f), (float)emb_sg[n0])) * 73.5f);
  if (n1 < G4_LH) h1 = g4_rbf(g4_rbf(__fmul_rn(__fmul_rn(v1, 0.044194173824159216f), (float)emb_sg[n1])) * 73.5f);
  float* const h_row = h + (size_t)tok * G4_H;
  h_row[n0] = h0;
  h_row[n1] = h1;
  if (!ln1) return;

  const float sb = g4_blk_ss_256(h0, h1, s_red8);
  const float r = g4_sync_rms11(sb, blk, eps, norm_ss + (size_t)tok * 32, norm_cnt + tok, norm_ep + tok, &s_r);
  const float x0 = (n0 < G4_LH) ? __fmul_rn(g4_rbf(h0 * r * g4_bf2f(ln1[n0])), (float)q_sg_in[n0]) : 0.f;
  const float x1 = (n1 < G4_LH) ? __fmul_rn(g4_rbf(h1 * r * g4_bf2f(ln1[n1])), (float)q_sg_in[n1]) : 0.f;
  int8_t* qx_blk = lo ? (qx + (size_t)blk * 4096) : (qx + (size_t)tok * G4_H + (size_t)blk * 512);
  g4_a8_tail_256(x0, x1, s_fw, &s_amax, qx_blk, alpha + (size_t)tok * 11 + blk, lo ? tok : -1);
}

// 1-CTA-per-token row fallback for M > max_co_m (exact same ss11 reduction order!)
__global__ void __launch_bounds__(256) g4_embed_ln1_a8_row_kernel(
    const uint32_t* __restrict__ codes, int K, const uint16_t* __restrict__ lut16, const uint16_t* __restrict__ scale16,
    const int8_t* __restrict__ emb_sg, const int* __restrict__ d_toks, float* __restrict__ h,
    const uint16_t* __restrict__ ln1, float eps, const int8_t* __restrict__ q_sg_in,
    int8_t* __restrict__ qx, float* __restrict__ alpha) {
  pdl_wait(); pdl_trigger();
  __shared__ float s_fw[512];
  __shared__ float s_red8[8];
  __shared__ float s_ss11[11];
  __shared__ unsigned s_amax;

  const int tok = blockIdx.x, tid = threadIdx.x;
  const int seqs = G4_H / 256, wps = 4 * K;
  const int id = d_toks[tok];
  const uint32_t* row = codes + (size_t)id * seqs * wps;
  const float sc = h2f(scale16[id]);
  float* const h_row = h + (size_t)tok * G4_H;

  for (int blk = 0; blk < 11; ++blk) {
    const int n0 = blk * 512 + tid, n1 = n0 + 256;
    const int q = 2 * blk + (tid >> 7), j = tid & 127;
    const uint32_t* w = row + q * wps;
    const uint32_t e = (uint32_t)K * (j + 1);
    const uint32_t s = (e >= 12u) ? g4_read_win(w, e - 12u, 12u) : (g4_read_win(w, 0u, e) << (12u - e));
    s_fw[(tid >> 7) * 256 + 2 * j] = __fmul_rn(h2f(lut16[2 * s]), sc);
    s_fw[(tid >> 7) * 256 + 2 * j + 1] = __fmul_rn(h2f(lut16[2 * s + 1]), sc);
    __syncthreads();
    float v0 = s_fw[tid], v1 = s_fw[tid + 256];
    __syncthreads();
    g4_fwht512_256(v0, v1, s_fw);
    float h0 = 0.f, h1 = 0.f;
    if (n0 < G4_LH) h0 = g4_rbf(g4_rbf(__fmul_rn(__fmul_rn(v0, 0.044194173824159216f), (float)emb_sg[n0])) * 73.5f);
    if (n1 < G4_LH) h1 = g4_rbf(g4_rbf(__fmul_rn(__fmul_rn(v1, 0.044194173824159216f), (float)emb_sg[n1])) * 73.5f);
    h_row[n0] = h0; h_row[n1] = h1;
    const float sb = g4_blk_ss_256(h0, h1, s_red8);
    if (tid == 0) s_ss11[blk] = sb;
    __syncthreads();
  }
  if (!ln1) return;
  const float r = g4_rms_ss11(s_ss11, eps);
  for (int blk = 0; blk < 11; ++blk) {
    const int n0 = blk * 512 + tid, n1 = n0 + 256;
    const float x0 = (n0 < G4_LH) ? __fmul_rn(g4_rbf(h_row[n0] * r * g4_bf2f(ln1[n0])), (float)q_sg_in[n0]) : 0.f;
    const float x1 = (n1 < G4_LH) ? __fmul_rn(g4_rbf(h_row[n1] * r * g4_bf2f(ln1[n1])), (float)q_sg_in[n1]) : 0.f;
    g4_a8_tail_256(x0, x1, s_fw, &s_amax, qx + (size_t)tok * G4_H + (size_t)blk * 512, alpha + (size_t)tok * 11 + blk, -1);
    __syncthreads();
  }
}

void launch_g4_embed_ln1_a8(const uint32_t* codes, int K, const uint16_t* lut16, const uint16_t* scale16,
                            const int8_t* emb_sg, const int* d_toks, int M, float* h,
                            const uint16_t* ln1, float eps, const int8_t* q_sg_in, int8_t* qx, float* alpha,
                            float* norm_ss, unsigned* norm_cnt, unsigned* norm_ep, int max_co_m, int lo,
                            cudaStream_t st) {
  if (M <= max_co_m) {
    launch_k(g4_embed_ln1_a8_11_kernel, dim3(11, M), dim3(256), 0, st,
             codes, K, lut16, scale16, emb_sg, d_toks, h, ln1, eps, q_sg_in, qx, alpha, norm_ss, norm_cnt, norm_ep, lo);
  } else {
    launch_k(g4_embed_ln1_a8_row_kernel, dim3(M), dim3(256), 0, st,
             codes, K, lut16, scale16, emb_sg, d_toks, h, ln1, eps, q_sg_in, qx, alpha);
  }
}

// Sliding QKV post: 32 blocks per token (0..15 = Q [8192], 16..23 = K [4096], 24..31 = V [4096])
__global__ void __launch_bounds__(512) g4_qkv_sl_post_kernel(
    long long* __restrict__ aq, long long* __restrict__ ak, long long* __restrict__ av, const float* __restrict__ us,
    const float* __restrict__ tq, const float* __restrict__ tk, const float* __restrict__ tv,
    const int8_t* __restrict__ sg_q, const int8_t* __restrict__ sg_k, const int8_t* __restrict__ sg_v,
    const uint16_t* __restrict__ qn_w, const uint16_t* __restrict__ kn_w, float eps,
    const float* __restrict__ inv_sl, const int* __restrict__ d_pos, const uint8_t* __restrict__ wk, int M,
    uint16_t* __restrict__ q16, uint16_t* __restrict__ kc, uint16_t* __restrict__ vc) {
  pdl_wait(); pdl_trigger();
  __shared__ float buf[512];
  __shared__ float s_red[2][8];
  const int blk = blockIdx.x, tok = blockIdx.y, tid = threadIdx.x;
  const float u = us[tok];
  const int pos0 = *d_pos;
  const int p = pos0 + (wk ? (int)wk[tok] : tok);
  const int slot = (pos0 + tok) & (G4_SW_RING - 1);

  const int kind = (blk < 16) ? 0 : ((blk < 24) ? 1 : 2);
  const int b = (kind == 0) ? blk : ((kind == 1) ? (blk - 16) : (blk - 24));
  const int N = (kind == 0) ? 8192 : 4096;
  const int n = b * 512 + tid;
  long long* acc_ptr = (kind == 0) ? aq : ((kind == 1) ? ak : av);
  const float* tau = (kind == 0) ? tq : ((kind == 1) ? tk : tv);
  const int8_t* sg = (kind == 0) ? sg_q : ((kind == 1) ? sg_k : sg_v);

  const long long raw_acc = xsum_combine(reinterpret_cast<const float*>(acc_ptr), 0, M, N, tok, n);
  buf[tid] = __fmul_rn(xsum_y(raw_acc, u), tau[n]);
  __syncthreads();
  g4_inv_h512(buf, sg + b * 512);

  const float x = g4_rbf(buf[tid]);
  const int half_id = tid >> 8, d = tid & 255, warp = (tid & 255) >> 5, lane = tid & 31;
  float sq = x * x;
  for (int o = 16; o; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
  if (lane == 0) s_red[half_id][warp] = sq;
  __syncthreads();
  float tot = 0.f;
  #pragma unroll
  for (int w = 0; w < 8; ++w) tot += s_red[half_id][w];
  const float rr = rsqrtf(tot * (1.0f / 256.0f) + eps);
  __syncthreads();

  const int head = 2 * b + half_id;
  if (kind == 2) {
    // v_norm has with_scale=False!
    const float vn = g4_rbf(x * rr);
    vc[((size_t)head * G4_SW_RING + slot) * 256 + d] = g4_f2bf(vn);
    return;
  }

  const uint16_t* nw = (kind == 0) ? qn_w : kn_w;
  buf[tid] = g4_rbf(x * rr * g4_bf2f(nw[d]));
  __syncthreads();

  const float ang = (float)p * inv_sl[d & 127];
  float sn, cs;
  sincosf(ang, &sn, &cs);
  cs = g4_rbf(cs);
  sn = g4_rbf(sn);
  const float vs = buf[half_id * 256 + d];
  const float vm = (d < 128) ? buf[half_id * 256 + d + 128] : buf[half_id * 256 + d - 128];
  const float ro = (d < 128) ? g4_rbf(vs * cs - vm * sn) : g4_rbf(vs * cs + vm * sn);

  if (kind == 0) {
    q16[((size_t)tok * G4_NH + head) * 256 + d] = g4_f2bf(ro);
  } else {
    kc[((size_t)head * G4_SW_RING + slot) * 256 + d] = g4_f2bf(ro);
  }
}

void launch_g4_qkv_sl_post(long long* aq, long long* ak, long long* av, const float* us,
                           const float* tq, const float* tk, const float* tv,
                           const int8_t* sg_q, const int8_t* sg_k, const int8_t* sg_v,
                           const uint16_t* qn_w, const uint16_t* kn_w, float eps,
                           const float* inv_sl, const int* d_pos, const uint8_t* wk, int M,
                           uint16_t* q16, uint16_t* kc, uint16_t* vc, cudaStream_t st) {
  launch_k(g4_qkv_sl_post_kernel, dim3(32, M), dim3(512), 0, st,
           aq, ak, av, us, tq, tk, tv, sg_q, sg_k, sg_v, qn_w, kn_w, eps, inv_sl, d_pos, wk, M, q16, kc, vc);
}

// Global QKV post (RotG4 4-bit + Sink16 + Local512 ring): 36 blocks per token (0..31 = Q [16384], 32..35 = K=V [2048])
__global__ void __launch_bounds__(512) g4_qkv_gl_post_kernel(
    long long* __restrict__ aq, long long* __restrict__ ak, const float* __restrict__ us,
    const float* __restrict__ tq, const float* __restrict__ tk,
    const int8_t* __restrict__ sg_q, const int8_t* __restrict__ sg_k,
    const uint16_t* __restrict__ qn_w, const uint16_t* __restrict__ kn_w, float eps,
    const float* __restrict__ inv_gl, const int* __restrict__ d_pos, const uint8_t* __restrict__ wk, int M, int max_ctx,
    uint16_t* __restrict__ q16,
    uint8_t* __restrict__ kp, uint16_t* __restrict__ kps, uint8_t* __restrict__ vp, uint16_t* __restrict__ vps,
    uint16_t* __restrict__ ksink, uint16_t* __restrict__ vsink, uint16_t* __restrict__ kring, uint16_t* __restrict__ vring) {
  pdl_wait(); pdl_trigger();
  __shared__ float buf[512];
  __shared__ float s_red[16];
  const int blk = blockIdx.x, tok = blockIdx.y, d = threadIdx.x;
  const float u = us[tok];
  const int pos0 = *d_pos;
  const int p = pos0 + (wk ? (int)wk[tok] : tok);
  const int slot = pos0 + tok;

  const bool is_q = blk < 32;
  const int b = is_q ? blk : (blk - 32);
  const int N = is_q ? 16384 : 2048;
  const int n = b * 512 + d;
  long long* acc_ptr = is_q ? aq : ak;
  const float* tau = is_q ? tq : tk;
  const int8_t* sg = is_q ? sg_q : sg_k;

  const long long raw_acc = xsum_combine(reinterpret_cast<const float*>(acc_ptr), 0, M, N, tok, n);
  buf[d] = __fmul_rn(xsum_y(raw_acc, u), tau[n]);
  __syncthreads();
  g4_inv_h512(buf, sg + b * 512);

  const float raw = g4_rbf(buf[d]);
  float sq = raw * raw;
  for (int o = 16; o; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
  if ((d & 31) == 0) s_red[d >> 5] = sq;
  __syncthreads();
  float tot = 0.f;
  #pragma unroll
  for (int w = 0; w < 16; ++w) tot += s_red[w];
  const float rr = rsqrtf(tot * (1.0f / 512.0f) + eps);
  __syncthreads();

  // Value branch for K=V layers: v_norm(raw) with NO weight scale!
  const float v_val = is_q ? 0.f : g4_rbf(raw * rr);

  const uint16_t* nw = is_q ? qn_w : kn_w;
  buf[d] = g4_rbf(raw * rr * g4_bf2f(nw[d]));
  __syncthreads();

  // Proportional RoPE: only 0..63 paired with 256..319; 64..255 and 320..511 pass through!
  float ro = buf[d];
  if (d < 64) {
    float sn, cs;
    sincosf((float)p * inv_gl[d], &sn, &cs);
    cs = g4_rbf(cs); sn = g4_rbf(sn);
    ro = g4_rbf(buf[d] * cs - buf[d + 256] * sn);
  } else if (d >= 256 && d < 320) {
    float sn, cs;
    sincosf((float)p * inv_gl[d - 256], &sn, &cs);
    cs = g4_rbf(cs); sn = g4_rbf(sn);
    ro = g4_rbf(buf[d] * cs + buf[d - 256] * sn);
  }
  if (is_q) {
    q16[((size_t)tok * G4_NH + b) * 512 + d] = g4_f2bf(ro);
    return;
  }

  const uint16_t k_bf = g4_f2bf(ro);
  const uint16_t v_bf = g4_f2bf(v_val);
  if (p < G4_ROTG4_SINK && slot < G4_ROTG4_SINK_CAP) {
    const size_t srow = (size_t)b * G4_ROTG4_SINK_CAP + slot;
    ksink[srow * 512 + d] = k_bf;
    vsink[srow * 512 + d] = v_bf;
  }
  {
    const size_t rrow = (size_t)b * G4_ROTG4_RING_CAP + (slot % G4_ROTG4_RING_CAP);
    kring[rrow * 512 + d] = k_bf;
    vring[rrow * 512 + d] = v_bf;
  }

  __syncthreads();  // Guard 1: all RoPE reads of buf[d +/- 256] must complete before FWHT reuses buf
  const float rht_sgn = yskn_kvx::kvx_default_sign(d & 255);
  const float kr = yskn_kvx::kvx_fwht256_halfblk(__fmul_rn(ro, rht_sgn), buf);
  const float vr = yskn_kvx::kvx_fwht256_halfblk(__fmul_rn(v_val, rht_sgn), buf);

  const size_t kv_row = (size_t)b * max_ctx + slot;
  const size_t r0 = kv_row * 2, r1 = kv_row * 2 + 1;
  yskn_kvx::rotg4_store_two_heads_512(kr, true, 4u, r0, r1, 128, kp, kps);
  __syncthreads();  // Guard 2: serialize static shared arrays in rotg4_store_two_heads_512 between K and V
  yskn_kvx::rotg4_store_two_heads_512(vr, false, 4u, r0, r1, 128, vp, vps);
}

void launch_g4_qkv_gl_post(long long* aq, long long* ak, const float* us,
                           const float* tq, const float* tk,
                           const int8_t* sg_q, const int8_t* sg_k,
                           const uint16_t* qn_w, const uint16_t* kn_w, float eps,
                           const float* inv_gl, const int* d_pos, const uint8_t* wk, int M, int max_ctx,
                           uint16_t* q16, uint8_t* kp, uint16_t* kps, uint8_t* vp, uint16_t* vps,
                           uint16_t* ksink, uint16_t* vsink, uint16_t* kring, uint16_t* vring, cudaStream_t st) {
  launch_k(g4_qkv_gl_post_kernel, dim3(36, M), dim3(512), 0, st,
           aq, ak, us, tq, tk, sg_q, sg_k, qn_w, kn_w, eps, inv_gl, d_pos, wk, M, max_ctx,
           q16, kp, kps, vp, vps, ksink, vsink, kring, vring);
}

// ---------------- Sliding Attention (32 Q heads, 16 KV heads, hd = 256, window = 1024, scaling = 1.0) ----------------
// 32-token position buckets (>> 5) across G4_SPLITS_SL = 16 splits; RPB = 1 (64t), 2 (128t), or 4 (256t).
template <int RPB>
__global__ void __launch_bounds__(64 * RPB) g4_attn_sl_part_kernel(
    const uint16_t* __restrict__ q16, const uint16_t* __restrict__ kc, const uint16_t* __restrict__ vc,
    const int* __restrict__ d_pos, const uint8_t* __restrict__ wk, int M,
    float* __restrict__ pm, float* __restrict__ pl, float* __restrict__ pacc) {
  pdl_wait(); pdl_trigger();
  constexpr int TILE = 16;
  constexpr int BTHREADS = 64 * RPB;
  __shared__ __align__(16) uint16_t s_k[TILE][256];
  __shared__ __align__(16) uint16_t s_v[TILE][256];

  const int hk = blockIdx.x, sp = blockIdx.y, m0 = blockIdx.z * RPB;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int qloc = warp & 1, rloc = warp >> 1;
  const int hq = 2 * hk + qloc, m = m0 + rloc;
  const int pos0 = *d_pos;
  const int ctx0 = max(0, pos0 - (G4_SW - 1));

  const int b_min = ctx0 >> 5;
  const int b_hist_max = (pos0 > ctx0) ? ((pos0 - 1) >> 5) : -1;
  int b0 = (b_min & ~(G4_SPLITS_SL - 1)) + sp;
  if (b0 < b_min) b0 += G4_SPLITS_SL;
  const bool has_hist = (pos0 > ctx0) && (b0 <= b_hist_max);

  const int bc0 = pos0 >> 5;
  const int bc1 = (pos0 + M - 1) >> 5;
  bool has_cur = false;
  for (int bc = bc0; bc <= bc1; ++bc) {
    if ((bc & (G4_SPLITS_SL - 1)) == sp) { has_cur = true; break; }
  }
  if (!has_hist && !has_cur) {
    if (m < M && lane == 0) pm[((size_t)m * G4_SPLITS_SL + sp) * G4_NH + hq] = -INFINITY;
    return;
  }

  const int qpos = (m < M) ? (pos0 + (wk ? (int)wk[m] : m)) : 0;
  const unsigned anc = (wk && m < M) ? g4_anc_mask_row(wk, m) : 0u;

  float qv[8];
  #pragma unroll
  for (int u = 0; u < 8; ++u) qv[u] = 0.f;
  if (m < M) {
    const uint4 qw = *reinterpret_cast<const uint4*>(q16 + ((size_t)m * G4_NH + hq) * 256 + 8 * lane);
    const uint16_t* qh = reinterpret_cast<const uint16_t*>(&qw);
    #pragma unroll
    for (int u = 0; u < 8; ++u) qv[u] = g4_bf2f(qh[u]);
  }

  float mx = -INFINITY, l = 0.f, o[8] = {};

  if (has_hist) {
    for (int b = b0; b <= b_hist_max; b += G4_SPLITS_SL) {
      const int k_start = max(ctx0, b << 5);
      const int k_end = min(pos0, (b + 1) << 5);
      for (int kb = k_start; kb < k_end; kb += TILE) {
        const int cnt = min(TILE, k_end - kb);
        for (int i = tid; i < cnt * 32; i += BTHREADS) {
          const int r = i >> 5, c = i & 31;
          const int slot = (kb + r) & (G4_SW_RING - 1);
          const size_t src = ((size_t)hk * G4_SW_RING + slot) * 256 + c * 8;
          *reinterpret_cast<uint4*>(&s_k[r][c * 8]) = *reinterpret_cast<const uint4*>(kc + src);
          *reinterpret_cast<uint4*>(&s_v[r][c * 8]) = *reinterpret_cast<const uint4*>(vc + src);
        }
        __syncthreads();

        if (m < M) {
          for (int r = 0; r < cnt; ++r) {
            const int k_abs = kb + r;
            if (qpos - k_abs >= G4_SW) continue;

            const uint4 kw = *reinterpret_cast<const uint4*>(&s_k[r][8 * lane]);
            const uint16_t* kh = reinterpret_cast<const uint16_t*>(&kw);
            float sc = 0.f;
            #pragma unroll
            for (int u = 0; u < 8; ++u) sc = fmaf(qv[u], g4_bf2f(kh[u]), sc);
            #pragma unroll
            for (int of = 16; of; of >>= 1) sc += __shfl_xor_sync(0xffffffffu, sc, of);

            const float mn = fmaxf(mx, sc);
            const float c_old = (mx == -INFINITY) ? 0.f : __expf(mx - mn);
            const float e_new = __expf(sc - mn);
            l = fmaf(l, c_old, e_new);
            const uint4 vw = *reinterpret_cast<const uint4*>(&s_v[r][8 * lane]);
            const uint16_t* vh = reinterpret_cast<const uint16_t*>(&vw);
            #pragma unroll
            for (int u = 0; u < 8; ++u) o[u] = fmaf(o[u], c_old, e_new * g4_bf2f(vh[u]));
            mx = mn;
          }
        }
        __syncthreads();
      }
    }
  }

  if (has_cur) {
    for (int bc = bc0; bc <= bc1; ++bc) {
      if ((bc & (G4_SPLITS_SL - 1)) != sp) continue;
      for (int jb = 0; jb < M; jb += TILE) {
        const int cnt = min(TILE, M - jb);
        for (int i = tid; i < cnt * 32; i += BTHREADS) {
          const int r = i >> 5, c = i & 31;
          const int slot = (pos0 + jb + r) & (G4_SW_RING - 1);
          const size_t src = ((size_t)hk * G4_SW_RING + slot) * 256 + c * 8;
          *reinterpret_cast<uint4*>(&s_k[r][c * 8]) = *reinterpret_cast<const uint4*>(kc + src);
          *reinterpret_cast<uint4*>(&s_v[r][c * 8]) = *reinterpret_cast<const uint4*>(vc + src);
        }
        __syncthreads();

        if (m < M) {
          for (int r = 0; r < cnt; ++r) {
            const int j = jb + r;
            const int kpos = pos0 + (wk ? (int)wk[j] : j);
            if ((kpos >> 5) != bc) continue;
            const bool valid = (wk ? (((anc >> j) & 1u) != 0u) : (j <= m)) && (qpos - kpos < G4_SW);
            if (!valid) continue;

            const uint4 kw = *reinterpret_cast<const uint4*>(&s_k[r][8 * lane]);
            const uint16_t* kh = reinterpret_cast<const uint16_t*>(&kw);
            float sc = 0.f;
            #pragma unroll
            for (int u = 0; u < 8; ++u) sc = fmaf(qv[u], g4_bf2f(kh[u]), sc);
            #pragma unroll
            for (int of = 16; of; of >>= 1) sc += __shfl_xor_sync(0xffffffffu, sc, of);

            const float mn = fmaxf(mx, sc);
            const float c_old = (mx == -INFINITY) ? 0.f : __expf(mx - mn);
            const float e_new = __expf(sc - mn);
            l = fmaf(l, c_old, e_new);
            const uint4 vw = *reinterpret_cast<const uint4*>(&s_v[r][8 * lane]);
            const uint16_t* vh = reinterpret_cast<const uint16_t*>(&vw);
            #pragma unroll
            for (int u = 0; u < 8; ++u) o[u] = fmaf(o[u], c_old, e_new * g4_bf2f(vh[u]));
            mx = mn;
          }
        }
        __syncthreads();
      }
    }
  }

  if (m < M) {
    const int nsp = G4_SPLITS_SL;
    const size_t idx = ((size_t)m * nsp + sp) * G4_NH + hq;
    if (lane == 0) { pm[idx] = mx; if (mx > -INFINITY) pl[idx] = l; }
    if (mx > -INFINITY) {
      float* dst = pacc + idx * 256 + 8 * lane;
      #pragma unroll
      for (int u = 0; u < 8; ++u) dst[u] = o[u];
    }
  }
}

__global__ void __launch_bounds__(512) g4_attn_comb_a8_kernel(
    const float* __restrict__ pm, const float* __restrict__ pl, const float* __restrict__ pacc,
    int nsp, int hd, const int8_t* __restrict__ sg_o_in, int8_t* __restrict__ qx, float* __restrict__ alpha, int lo) {
  pdl_wait(); pdl_trigger();
  __shared__ float buf[512];
  __shared__ float s_c[2][32];
  __shared__ float s_L[2];
  __shared__ unsigned s_mask[2];
  __shared__ unsigned s_amax;

  const int blk = blockIdx.x, tok = blockIdx.y, tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int tot_dim = G4_NH * hd, G = tot_dim / 512;
  const int n = blk * 512 + tid;
  const int n_heads_blk = (hd == 256) ? 2 : 1;

  if (warp < n_heads_blk) {
    const int h_sub = warp;
    const int h_abs = (hd == 256) ? (2 * blk + h_sub) : blk;
    const size_t idx = ((size_t)tok * nsp + lane) * G4_NH + h_abs;
    const float ms = (lane < nsp) ? pm[idx] : -INFINITY;
    float mx = ms;
    #pragma unroll
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    const bool valid = (lane < nsp) && (ms > -INFINITY);
    const unsigned mask = __ballot_sync(0xffffffffu, valid);
    const float c = valid ? __expf(ms - mx) : 0.f;
    const float plv = valid ? pl[idx] : 0.f;
    s_c[h_sub][lane] = c;

    float L = 0.f;
    unsigned m_iter = mask;
    while (m_iter) {
      const int s = __ffs(m_iter) - 1;
      m_iter &= m_iter - 1;
      const float cs = __shfl_sync(0xffffffffu, c, s);
      const float pls = __shfl_sync(0xffffffffu, plv, s);
      L = fmaf(pls, cs, L);
    }
    if (lane == 0) {
      s_mask[h_sub] = mask;
      s_L[h_sub] = L;
    }
  }
  if (tid == 0) s_amax = 0u;
  __syncthreads();

  const int h_sub = (hd == 256) ? (tid >> 8) : 0;
  const int hq = (hd == 256) ? (2 * blk + h_sub) : blk;
  const int d = (hd == 256) ? (tid & 255) : tid;
  unsigned m_iter = s_mask[h_sub];
  float O = 0.f;
  while (m_iter) {
    const int s = __ffs(m_iter) - 1;
    m_iter &= m_iter - 1;
    const size_t idx = ((size_t)tok * nsp + s) * G4_NH + hq;
    O = fmaf(pacc[idx * hd + d], s_c[h_sub][s], O);
  }
  const float L = s_L[h_sub];
  const float val = (L > 0.f) ? g4_rbf(O / L) : 0.f;
  buf[tid] = __fmul_rn(val, (float)sg_o_in[n]);
  __syncthreads();
  a8_group512_tail(buf, &s_amax, lo ? (qx + (size_t)blk * 4096) : (qx + (size_t)tok * tot_dim + blk * 512),
                   alpha + (size_t)tok * G + blk, lo ? tok : -1);
}

void launch_g4_attn_sl(const uint16_t* q16, const uint16_t* kc, const uint16_t* vc,
                       const int* d_pos, const uint8_t* wk, int M,
                       float* pm, float* pl, float* pacc,
                       const int8_t* sg_o_in, int8_t* qx, float* alpha, int lo, cudaStream_t st) {
  if (M == 1) {
    launch_k(g4_attn_sl_part_kernel<1>, dim3(G4_SL_KVH, G4_SPLITS_SL, 1), dim3(64), 0, st,
             q16, kc, vc, d_pos, wk, M, pm, pl, pacc);
  } else if (M == 2) {
    launch_k(g4_attn_sl_part_kernel<2>, dim3(G4_SL_KVH, G4_SPLITS_SL, 1), dim3(128), 0, st,
             q16, kc, vc, d_pos, wk, M, pm, pl, pacc);
  } else {
    launch_k(g4_attn_sl_part_kernel<4>, dim3(G4_SL_KVH, G4_SPLITS_SL, (M + 3) / 4), dim3(256), 0, st,
             q16, kc, vc, d_pos, wk, M, pm, pl, pacc);
  }
  launch_k(g4_attn_comb_a8_kernel, dim3(16, M), dim3(512), 0, st,
           pm, pl, pacc, G4_SPLITS_SL, 256, sg_o_in, qx, alpha, lo);
}

// ---------------- Global Attention (32 Q heads, 4 KV heads = 8:1 GQA, hd = 512, RotG4 4-bit + Sink16 + Local512) ----------------
// 32-token position buckets (>> 5) across G4_SPLITS_GL = 32 splits; MR = 1 (M=1) or 2 (M>=2).
template <int MR>
__global__ void __launch_bounds__(256) g4_attn_gl_part_kernel(
    const uint16_t* __restrict__ q16,
    const uint8_t* __restrict__ kp, const uint16_t* __restrict__ kps,
    const uint8_t* __restrict__ vp, const uint16_t* __restrict__ vps,
    const uint16_t* __restrict__ ksink, const uint16_t* __restrict__ vsink,
    const uint16_t* __restrict__ kring, const uint16_t* __restrict__ vring,
    const int* __restrict__ d_pos, const uint8_t* __restrict__ wk, int M, int max_ctx,
    float* __restrict__ pm, float* __restrict__ pl, float* __restrict__ pacc) {
  pdl_wait(); pdl_trigger();
  constexpr int TILE = 8;
  __shared__ __align__(16) uint16_t s_k[TILE][512];
  __shared__ __align__(16) uint16_t s_v[TILE][512];
  __shared__ float s_cb[32];

  const int hk = blockIdx.x, sp = blockIdx.y, m0 = blockIdx.z * MR;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int hq = 8 * hk + warp;
  const int pos0 = *d_pos;

  const int b_hist_max = (pos0 > 0) ? ((pos0 - 1) >> 5) : -1;
  const bool has_hist = (pos0 > 0) && (sp <= b_hist_max);
  const int bc0 = pos0 >> 5, bc1 = (pos0 + M - 1) >> 5;
  bool has_cur = false;
  for (int bc = bc0; bc <= bc1; ++bc) {
    if ((bc & (G4_SPLITS_GL - 1)) == sp) { has_cur = true; break; }
  }
  if (!has_hist && !has_cur) {
    #pragma unroll
    for (int rr = 0; rr < MR; ++rr) {
      const int m = m0 + rr;
      if (m < M && lane == 0) pm[((size_t)m * G4_SPLITS_GL + sp) * G4_NH + hq] = -INFINITY;
    }
    return;
  }

  g4_r4_init_cb32(s_cb);
  __syncthreads();

  unsigned anc[MR];
  int lthr[MR];
  float qv[MR][16];
  float mx[MR], l[MR], o[MR][16];
  #pragma unroll
  for (int rr = 0; rr < MR; ++rr) {
    const int m = m0 + rr;
    anc[rr] = (wk && m < M) ? g4_anc_mask_row(wk, m) : 0u;
    const int qp = (m < M) ? (pos0 + (wk ? (int)wk[m] : m)) : 0;
    const int qb = qp >> G4_ROTG4_LOCAL_SHIFT;
    lthr[rr] = (qb > 1) ? ((qb - 1) << G4_ROTG4_LOCAL_SHIFT) : 0;
    mx[rr] = -INFINITY;
    l[rr] = 0.f;
    #pragma unroll
    for (int u = 0; u < 16; ++u) o[rr][u] = 0.f;
    if (m < M) {
      const uint4 qa = *reinterpret_cast<const uint4*>(q16 + ((size_t)m * G4_NH + hq) * 512 + 16 * lane);
      const uint4 qb4 = *reinterpret_cast<const uint4*>(q16 + ((size_t)m * G4_NH + hq) * 512 + 16 * lane + 8);
      const uint16_t* ha = reinterpret_cast<const uint16_t*>(&qa);
      const uint16_t* hb = reinterpret_cast<const uint16_t*>(&qb4);
      #pragma unroll
      for (int u = 0; u < 8; ++u) { qv[rr][u] = g4_bf2f(ha[u]); qv[rr][8 + u] = g4_bf2f(hb[u]); }
    } else {
      #pragma unroll
      for (int u = 0; u < 16; ++u) qv[rr][u] = 0.f;
    }
  }

  auto run_hist_bucket = [&](int k_start, int k_end, bool use_ring, int rr_lo, int rr_hi) {
    for (int kb = k_start; kb < k_end; kb += TILE) {
      const int cnt = min(TILE, k_end - kb);
      if (kb < G4_ROTG4_SINK) {
        for (int i = tid; i < cnt * 64; i += 256) {
          const int r = i >> 6, c = i & 63;
          const size_t srow = (size_t)hk * G4_ROTG4_SINK_CAP + (kb + r);
          *reinterpret_cast<uint4*>(&s_k[r][c * 8]) = *reinterpret_cast<const uint4*>(ksink + srow * 512 + c * 8);
          *reinterpret_cast<uint4*>(&s_v[r][c * 8]) = *reinterpret_cast<const uint4*>(vsink + srow * 512 + c * 8);
        }
      } else if (use_ring) {
        for (int i = tid; i < cnt * 64; i += 256) {
          const int r = i >> 6, c = i & 63;
          const size_t rrow = (size_t)hk * G4_ROTG4_RING_CAP + ((kb + r) % G4_ROTG4_RING_CAP);
          *reinterpret_cast<uint4*>(&s_k[r][c * 8]) = *reinterpret_cast<const uint4*>(kring + rrow * 512 + c * 8);
          *reinterpret_cast<uint4*>(&s_v[r][c * 8]) = *reinterpret_cast<const uint4*>(vring + rrow * 512 + c * 8);
        }
      } else {
        if (warp < cnt) {
          const size_t row = (size_t)hk * max_ctx + (kb + warp);
          g4_r4_unpack_inv_store512(kp, kps, row, lane, s_cb, s_k[warp]);
          g4_r4_unpack_inv_store512(vp, vps, row, lane, s_cb, s_v[warp]);
        }
      }
      __syncthreads();

      for (int r = 0; r < cnt; ++r) {
        const uint4 ka = *reinterpret_cast<const uint4*>(&s_k[r][16 * lane]);
        const uint4 kb4 = *reinterpret_cast<const uint4*>(&s_k[r][16 * lane + 8]);
        const uint4 va = *reinterpret_cast<const uint4*>(&s_v[r][16 * lane]);
        const uint4 vb4 = *reinterpret_cast<const uint4*>(&s_v[r][16 * lane + 8]);
        const uint16_t* kha = reinterpret_cast<const uint16_t*>(&ka);
        const uint16_t* khb = reinterpret_cast<const uint16_t*>(&kb4);
        const uint16_t* vha = reinterpret_cast<const uint16_t*>(&va);
        const uint16_t* vhb = reinterpret_cast<const uint16_t*>(&vb4);
        float kf[16], vf[16];
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
          kf[u] = g4_bf2f(kha[u]); kf[8 + u] = g4_bf2f(khb[u]);
          vf[u] = g4_bf2f(vha[u]); vf[8 + u] = g4_bf2f(vhb[u]);
        }

        #pragma unroll
        for (int rr = 0; rr < MR; ++rr) {
          if (rr < rr_lo || rr >= rr_hi) continue;
          const int m = m0 + rr;
          if (m >= M) continue;
          float sc = 0.f;
          #pragma unroll
          for (int u = 0; u < 16; ++u) sc = fmaf(qv[rr][u], kf[u], sc);
          #pragma unroll
          for (int of = 16; of; of >>= 1) sc += __shfl_xor_sync(0xffffffffu, sc, of);

          const float mn = fmaxf(mx[rr], sc);
          const float c_old = (mx[rr] == -INFINITY) ? 0.f : __expf(mx[rr] - mn);
          const float e_new = __expf(sc - mn);
          l[rr] = fmaf(l[rr], c_old, e_new);
          #pragma unroll
          for (int u = 0; u < 16; ++u) o[rr][u] = fmaf(o[rr][u], c_old, e_new * vf[u]);
          mx[rr] = mn;
        }
      }
      __syncthreads();
    }
  };

  if (has_hist) {
    for (int b = sp; b <= b_hist_max; b += G4_SPLITS_GL) {
      const int k_start = b << 5;
      const int k_end = min(pos0, (b + 1) << 5);
      const bool r0_ring = (k_start >= lthr[0]);
      if constexpr (MR == 1) {
        run_hist_bucket(k_start, k_end, r0_ring, 0, 1);
      } else {
        const bool r1_ring = (m0 + 1 < M) ? (k_start >= lthr[1]) : r0_ring;
        if (r0_ring == r1_ring) {
          run_hist_bucket(k_start, k_end, r0_ring, 0, 2);
        } else {
          run_hist_bucket(k_start, k_end, r0_ring, 0, 1);
          run_hist_bucket(k_start, k_end, r1_ring, 1, 2);
        }
      }
    }
  }

  if (has_cur) {
    for (int bc = bc0; bc <= bc1; ++bc) {
      if ((bc & (G4_SPLITS_GL - 1)) != sp) continue;
      for (int jb = 0; jb < M; jb += TILE) {
        const int cnt = min(TILE, M - jb);
        for (int i = tid; i < cnt * 64; i += 256) {
          const int r = i >> 6, c = i & 63;
          const int slot = pos0 + jb + r;
          const size_t rrow = (size_t)hk * G4_ROTG4_RING_CAP + (slot % G4_ROTG4_RING_CAP);
          *reinterpret_cast<uint4*>(&s_k[r][c * 8]) = *reinterpret_cast<const uint4*>(kring + rrow * 512 + c * 8);
          *reinterpret_cast<uint4*>(&s_v[r][c * 8]) = *reinterpret_cast<const uint4*>(vring + rrow * 512 + c * 8);
        }
        __syncthreads();

        for (int r = 0; r < cnt; ++r) {
          const int j = jb + r;
          const int kpos = pos0 + (wk ? (int)wk[j] : j);
          if ((kpos >> 5) != bc) continue;

          const uint4 ka = *reinterpret_cast<const uint4*>(&s_k[r][16 * lane]);
          const uint4 kb4 = *reinterpret_cast<const uint4*>(&s_k[r][16 * lane + 8]);
          const uint4 va = *reinterpret_cast<const uint4*>(&s_v[r][16 * lane]);
          const uint4 vb4 = *reinterpret_cast<const uint4*>(&s_v[r][16 * lane + 8]);
          const uint16_t* kha = reinterpret_cast<const uint16_t*>(&ka);
          const uint16_t* khb = reinterpret_cast<const uint16_t*>(&kb4);
          const uint16_t* vha = reinterpret_cast<const uint16_t*>(&va);
          const uint16_t* vhb = reinterpret_cast<const uint16_t*>(&vb4);
          float kf[16], vf[16];
          #pragma unroll
          for (int u = 0; u < 8; ++u) {
            kf[u] = g4_bf2f(kha[u]); kf[8 + u] = g4_bf2f(khb[u]);
            vf[u] = g4_bf2f(vha[u]); vf[8 + u] = g4_bf2f(vhb[u]);
          }

          #pragma unroll
          for (int rr = 0; rr < MR; ++rr) {
            const int m = m0 + rr;
            if (m >= M) continue;
            const bool ok = wk ? (((anc[rr] >> j) & 1u) != 0u) : (j <= m);
            if (!ok) continue;

            float sc = 0.f;
            #pragma unroll
            for (int u = 0; u < 16; ++u) sc = fmaf(qv[rr][u], kf[u], sc);
            #pragma unroll
            for (int of = 16; of; of >>= 1) sc += __shfl_xor_sync(0xffffffffu, sc, of);

            const float mn = fmaxf(mx[rr], sc);
            const float c_old = (mx[rr] == -INFINITY) ? 0.f : __expf(mx[rr] - mn);
            const float e_new = __expf(sc - mn);
            l[rr] = fmaf(l[rr], c_old, e_new);
            #pragma unroll
            for (int u = 0; u < 16; ++u) o[rr][u] = fmaf(o[rr][u], c_old, e_new * vf[u]);
            mx[rr] = mn;
          }
        }
        __syncthreads();
      }
    }
  }

  const int nsp = G4_SPLITS_GL;
  #pragma unroll
  for (int rr = 0; rr < MR; ++rr) {
    const int m = m0 + rr;
    if (m >= M) continue;
    const size_t idx = ((size_t)m * nsp + sp) * G4_NH + hq;
    if (lane == 0) { pm[idx] = mx[rr]; if (mx[rr] > -CUDART_INF_F) pl[idx] = l[rr]; }
    if (mx[rr] > -CUDART_INF_F) {
      float* dst = pacc + idx * 512 + 16 * lane;
      #pragma unroll
      for (int u = 0; u < 16; ++u) dst[u] = o[rr][u];
    }
  }
}

void launch_g4_attn_gl(const uint16_t* q16,
                       const uint8_t* kp, const uint16_t* kps, const uint8_t* vp, const uint16_t* vps,
                       const uint16_t* ksink, const uint16_t* vsink, const uint16_t* kring, const uint16_t* vring,
                       const int* d_pos, const uint8_t* wk, int M, int max_ctx,
                       float* pm, float* pl, float* pacc,
                       const int8_t* sg_o_in, int8_t* qx, float* alpha, int lo, cudaStream_t st) {
  if (M == 1) {
    launch_k(g4_attn_gl_part_kernel<1>, dim3(G4_GL_KVH, G4_SPLITS_GL, 1), dim3(256), 0, st,
             q16, kp, kps, vp, vps, ksink, vsink, kring, vring, d_pos, wk, M, max_ctx, pm, pl, pacc);
  } else {
    launch_k(g4_attn_gl_part_kernel<2>, dim3(G4_GL_KVH, G4_SPLITS_GL, (M + 1) / 2), dim3(256), 0, st,
             q16, kp, kps, vp, vps, ksink, vsink, kring, vring, d_pos, wk, M, max_ctx, pm, pl, pacc);
  }
  launch_k(g4_attn_comb_a8_kernel, dim3(32, M), dim3(512), 0, st,
           pm, pl, pacc, G4_SPLITS_GL, 512, sg_o_in, qx, alpha, lo);
}

// ---------------- Post-Attn Norm + Residual + Pre-MLP Norm + H512 A8 (11-CTA parallel) ----------------
__global__ void __launch_bounds__(256, 5) g4_post_attn_pre_mlp_a8_11_kernel(
    long long* __restrict__ ao, const float* __restrict__ us, const float* __restrict__ tau_o, const int8_t* __restrict__ sg_o_out,
    float* __restrict__ h, const uint16_t* __restrict__ post_attn_ln, const uint16_t* __restrict__ pre_ffn_ln,
    float eps, const int8_t* __restrict__ sg_gu_in, int8_t* __restrict__ qx, float* __restrict__ alpha,
    float* norm_ss, unsigned* norm_cnt, unsigned* norm_ep, int lo, int M) {
  pdl_wait(); pdl_trigger();
  __shared__ float s_fw[512];
  __shared__ float s_red8[8];
  __shared__ float s_r;
  __shared__ unsigned s_amax;

  const int blk = blockIdx.x, tok = blockIdx.y, tid = threadIdx.x;
  const int n0 = blk * 512 + tid, n1 = n0 + 256;
  const float u = us[tok];
  float* const h_row = h + (size_t)tok * G4_H;

  const long long acc0 = xsum_combine(reinterpret_cast<const float*>(ao), 0, M, G4_H, tok, n0);
  const long long acc1 = xsum_combine(reinterpret_cast<const float*>(ao), 0, M, G4_H, tok, n1);
  float v0 = __fmul_rn(xsum_y(acc0, u), tau_o[n0]);
  float v1 = __fmul_rn(xsum_y(acc1, u), tau_o[n1]);
  g4_fwht512_256(v0, v1, s_fw);

  const float y0 = (n0 < G4_LH) ? g4_rbf(__fmul_rn(__fmul_rn(v0, 0.044194173824159216f), (float)sg_o_out[n0])) : 0.f;
  const float y1 = (n1 < G4_LH) ? g4_rbf(__fmul_rn(__fmul_rn(v1, 0.044194173824159216f), (float)sg_o_out[n1])) : 0.f;

  // 1. post_attention_layernorm + residual
  float* const ss_tok = norm_ss + (size_t)tok * 32;
  const float sb1 = g4_blk_ss_256(y0, y1, s_red8);
  const float r1 = g4_sync_rms11(sb1, blk, eps, ss_tok, norm_cnt + tok, norm_ep + tok, &s_r);

  const float hm0 = (n0 < G4_LH) ? g4_rbf(h_row[n0] + g4_rbf(y0 * r1 * g4_bf2f(post_attn_ln[n0]))) : 0.f;
  const float hm1 = (n1 < G4_LH) ? g4_rbf(h_row[n1] + g4_rbf(y1 * r1 * g4_bf2f(post_attn_ln[n1]))) : 0.f;
  h_row[n0] = hm0;
  h_row[n1] = hm1;

  // 2. pre_feedforward_layernorm + H512 A8
  const float sb2 = g4_blk_ss_256(hm0, hm1, s_red8);
  const float r2 = g4_sync_rms11(sb2, blk, eps, ss_tok, norm_cnt + tok, norm_ep + tok, &s_r);

  const float x0 = (n0 < G4_LH) ? __fmul_rn(g4_rbf(hm0 * r2 * g4_bf2f(pre_ffn_ln[n0])), (float)sg_gu_in[n0]) : 0.f;
  const float x1 = (n1 < G4_LH) ? __fmul_rn(g4_rbf(hm1 * r2 * g4_bf2f(pre_ffn_ln[n1])), (float)sg_gu_in[n1]) : 0.f;
  int8_t* qx_blk = lo ? (qx + (size_t)blk * 4096) : (qx + (size_t)tok * G4_H + (size_t)blk * 512);
  g4_a8_tail_256(x0, x1, s_fw, &s_amax, qx_blk, alpha + (size_t)tok * 11 + blk, lo ? tok : -1);
}

__global__ void __launch_bounds__(256) g4_post_attn_pre_mlp_a8_row_kernel(
    long long* __restrict__ ao, const float* __restrict__ us, const float* __restrict__ tau_o, const int8_t* __restrict__ sg_o_out,
    float* __restrict__ h, const uint16_t* __restrict__ post_attn_ln, const uint16_t* __restrict__ pre_ffn_ln,
    float eps, const int8_t* __restrict__ sg_gu_in, int8_t* __restrict__ qx, float* __restrict__ alpha, int M) {
  pdl_wait(); pdl_trigger();
  __shared__ float s_y[G4_H];
  __shared__ float s_fw[512];
  __shared__ float s_red8[8];
  __shared__ float s_ss11[11];
  __shared__ unsigned s_amax;

  const int tok = blockIdx.x, tid = threadIdx.x;
  const float u = us[tok];
  float* const h_row = h + (size_t)tok * G4_H;

  for (int blk = 0; blk < 11; ++blk) {
    const int n0 = blk * 512 + tid, n1 = n0 + 256;
    const long long acc0 = xsum_combine(reinterpret_cast<const float*>(ao), 0, M, G4_H, tok, n0);
    const long long acc1 = xsum_combine(reinterpret_cast<const float*>(ao), 0, M, G4_H, tok, n1);
    float v0 = __fmul_rn(xsum_y(acc0, u), tau_o[n0]);
    float v1 = __fmul_rn(xsum_y(acc1, u), tau_o[n1]);
    g4_fwht512_256(v0, v1, s_fw);
    const float y0 = (n0 < G4_LH) ? g4_rbf(__fmul_rn(__fmul_rn(v0, 0.044194173824159216f), (float)sg_o_out[n0])) : 0.f;
    const float y1 = (n1 < G4_LH) ? g4_rbf(__fmul_rn(__fmul_rn(v1, 0.044194173824159216f), (float)sg_o_out[n1])) : 0.f;
    s_y[n0] = y0; s_y[n1] = y1;
    const float sb = g4_blk_ss_256(y0, y1, s_red8);
    if (tid == 0) s_ss11[blk] = sb;
    __syncthreads();
  }
  const float r1 = g4_rms_ss11(s_ss11, eps);
  for (int blk = 0; blk < 11; ++blk) {
    const int n0 = blk * 512 + tid, n1 = n0 + 256;
    const float hm0 = (n0 < G4_LH) ? g4_rbf(h_row[n0] + g4_rbf(s_y[n0] * r1 * g4_bf2f(post_attn_ln[n0]))) : 0.f;
    const float hm1 = (n1 < G4_LH) ? g4_rbf(h_row[n1] + g4_rbf(s_y[n1] * r1 * g4_bf2f(post_attn_ln[n1]))) : 0.f;
    h_row[n0] = hm0; h_row[n1] = hm1;
    s_y[n0] = hm0; s_y[n1] = hm1;
    const float sb = g4_blk_ss_256(hm0, hm1, s_red8);
    if (tid == 0) s_ss11[blk] = sb;
    __syncthreads();
  }
  const float r2 = g4_rms_ss11(s_ss11, eps);
  for (int blk = 0; blk < 11; ++blk) {
    const int n0 = blk * 512 + tid, n1 = n0 + 256;
    const float x0 = (n0 < G4_LH) ? __fmul_rn(g4_rbf(s_y[n0] * r2 * g4_bf2f(pre_ffn_ln[n0])), (float)sg_gu_in[n0]) : 0.f;
    const float x1 = (n1 < G4_LH) ? __fmul_rn(g4_rbf(s_y[n1] * r2 * g4_bf2f(pre_ffn_ln[n1])), (float)sg_gu_in[n1]) : 0.f;
    g4_a8_tail_256(x0, x1, s_fw, &s_amax, qx + (size_t)tok * G4_H + (size_t)blk * 512, alpha + (size_t)tok * 11 + blk, -1);
    __syncthreads();
  }
}

void launch_g4_post_attn_pre_mlp_a8(long long* ao, const float* us, const float* tau_o, const int8_t* sg_o_out,
                                    float* h, const uint16_t* post_attn_ln, const uint16_t* pre_ffn_ln,
                                    float eps, const int8_t* sg_gu_in, int8_t* qx, float* alpha,
                                    float* norm_ss, unsigned* norm_cnt, unsigned* norm_ep, int max_co_m, int lo,
                                    int M, cudaStream_t st) {
  if (M <= max_co_m) {
    launch_k(g4_post_attn_pre_mlp_a8_11_kernel, dim3(11, M), dim3(256), 0, st,
             ao, us, tau_o, sg_o_out, h, post_attn_ln, pre_ffn_ln, eps, sg_gu_in, qx, alpha, norm_ss, norm_cnt, norm_ep, lo, M);
  } else {
    launch_k(g4_post_attn_pre_mlp_a8_row_kernel, dim3(M), dim3(256), 0, st,
             ao, us, tau_o, sg_o_out, h, post_attn_ln, pre_ffn_ln, eps, sg_gu_in, qx, alpha, M);
  }
}

// ---------------- GELU(tanh) * up + H512 A8 (FFN = 21504 = 42 * 512) ----------------
__global__ void __launch_bounds__(512) g4_gelu_mul_a8_kernel(
    long long* __restrict__ ag, long long* __restrict__ au, const float* __restrict__ us,
    const float* __restrict__ tau_g, const float* __restrict__ tau_u,
    const int8_t* __restrict__ sg_g_out, const int8_t* __restrict__ sg_u_out,
    const int8_t* __restrict__ sg_dn_in, int8_t* __restrict__ qx, float* __restrict__ alpha, int lo, int M) {
  pdl_wait(); pdl_trigger();
  __shared__ float bg[512], bu[512], tg[512], tu[512];
  __shared__ unsigned s_amax;
  const int blk = blockIdx.x, tok = blockIdx.y, tid = threadIdx.x;
  const int n = blk * 512 + tid;
  const float u = us[tok];

  const long long rg = xsum_combine(reinterpret_cast<const float*>(ag), 0, M, G4_FFN, tok, n);
  const long long ru = xsum_combine(reinterpret_cast<const float*>(au), 0, M, G4_FFN, tok, n);
  float vg = __fmul_rn(xsum_y(rg, u), tau_g[n]);
  float vu = __fmul_rn(xsum_y(ru, u), tau_u[n]);
  if (tid == 0) s_amax = 0u;

  fwht512_v2(vg, vu, bg, tg, bu, tu);
  const float g = g4_rbf(__fmul_rn(__fmul_rn(vg, 0.044194173824159216f), (float)sg_g_out[n]));
  const float upv = g4_rbf(__fmul_rn(__fmul_rn(vu, 0.044194173824159216f), (float)sg_u_out[n]));
  const float inner = 0.7978845608028654f * (g + 0.044715f * g * g * g);
  const float act = g4_rbf(0.5f * g * (1.0f + tanhf(inner)));
  const float prod = g4_rbf(act * upv);

  bu[tid] = __fmul_rn(prod, (float)sg_dn_in[n]);
  __syncthreads();
  a8_group512_tail(bu, &s_amax, lo ? (qx + (size_t)blk * 4096) : (qx + (size_t)tok * G4_FFN + blk * 512),
                   alpha + (size_t)tok * (G4_FFN / 512) + blk, lo ? tok : -1);
}

void launch_g4_gelu_mul_a8(long long* ag, long long* au, const float* us,
                           const float* tau_g, const float* tau_u,
                           const int8_t* sg_g_out, const int8_t* sg_u_out,
                           const int8_t* sg_dn_in, int8_t* qx, float* alpha, int lo,
                           int M, cudaStream_t st) {
  launch_k(g4_gelu_mul_a8_kernel, dim3(G4_FFN / 512, M), dim3(512), 0, st,
           ag, au, us, tau_g, tau_u, sg_g_out, sg_u_out, sg_dn_in, qx, alpha, lo, M);
}

// ---------------- Post-MLP Norm + Residual + layer_scalar + Capture + Next Layer LN1 A8 (11-CTA parallel) ----------------
__global__ void __launch_bounds__(256, 5) g4_post_mlp_next_ln_a8_11_kernel(
    long long* __restrict__ ad, const float* __restrict__ us, const float* __restrict__ tau_d, const int8_t* __restrict__ sg_d_out,
    float* __restrict__ h, const uint16_t* __restrict__ post_ffn_ln, const uint16_t* __restrict__ layer_scalar,
    const uint16_t* __restrict__ next_ln, float eps, const int8_t* __restrict__ sg_next_in,
    int8_t* __restrict__ qx, float* __restrict__ alpha, float* __restrict__ cap_dst,
    float* norm_ss, unsigned* norm_cnt, unsigned* norm_ep, int lo, int M) {
  pdl_wait(); pdl_trigger();
  __shared__ float s_fw[512];
  __shared__ float s_red8[8];
  __shared__ float s_r;
  __shared__ unsigned s_amax;

  const int blk = blockIdx.x, tok = blockIdx.y, tid = threadIdx.x;
  const int n0 = blk * 512 + tid, n1 = n0 + 256;
  const float u = us[tok];
  float* const h_row = h + (size_t)tok * G4_H;

  const long long acc0 = xsum_combine(reinterpret_cast<const float*>(ad), 0, M, G4_H, tok, n0);
  const long long acc1 = xsum_combine(reinterpret_cast<const float*>(ad), 0, M, G4_H, tok, n1);
  float v0 = __fmul_rn(xsum_y(acc0, u), tau_d[n0]);
  float v1 = __fmul_rn(xsum_y(acc1, u), tau_d[n1]);
  g4_fwht512_256(v0, v1, s_fw);

  const float y0 = (n0 < G4_LH) ? g4_rbf(__fmul_rn(__fmul_rn(v0, 0.044194173824159216f), (float)sg_d_out[n0])) : 0.f;
  const float y1 = (n1 < G4_LH) ? g4_rbf(__fmul_rn(__fmul_rn(v1, 0.044194173824159216f), (float)sg_d_out[n1])) : 0.f;

  float* const ss_tok = norm_ss + (size_t)tok * 32;
  const float sb1 = g4_blk_ss_256(y0, y1, s_red8);
  const float r1 = g4_sync_rms11(sb1, blk, eps, ss_tok, norm_cnt + tok, norm_ep + tok, &s_r);
  const float lsc = g4_bf2f(layer_scalar[0]);

  const float ho0 = (n0 < G4_LH) ? g4_rbf(g4_rbf(h_row[n0] + g4_rbf(y0 * r1 * g4_bf2f(post_ffn_ln[n0]))) * lsc) : 0.f;
  const float ho1 = (n1 < G4_LH) ? g4_rbf(g4_rbf(h_row[n1] + g4_rbf(y1 * r1 * g4_bf2f(post_ffn_ln[n1]))) * lsc) : 0.f;
  h_row[n0] = ho0;
  h_row[n1] = ho1;
  if (cap_dst) {
    float* const cap_row = cap_dst + (size_t)tok * G4_H;
    cap_row[n0] = ho0;
    cap_row[n1] = ho1;
  }
  if (!next_ln) return;

  const float sb2 = g4_blk_ss_256(ho0, ho1, s_red8);
  const float r2 = g4_sync_rms11(sb2, blk, eps, ss_tok, norm_cnt + tok, norm_ep + tok, &s_r);

  const float x0 = (n0 < G4_LH) ? __fmul_rn(g4_rbf(ho0 * r2 * g4_bf2f(next_ln[n0])), (float)sg_next_in[n0]) : 0.f;
  const float x1 = (n1 < G4_LH) ? __fmul_rn(g4_rbf(ho1 * r2 * g4_bf2f(next_ln[n1])), (float)sg_next_in[n1]) : 0.f;
  int8_t* qx_blk = lo ? (qx + (size_t)blk * 4096) : (qx + (size_t)tok * G4_H + (size_t)blk * 512);
  g4_a8_tail_256(x0, x1, s_fw, &s_amax, qx_blk, alpha + (size_t)tok * 11 + blk, lo ? tok : -1);
}

__global__ void __launch_bounds__(256) g4_post_mlp_next_ln_a8_row_kernel(
    long long* __restrict__ ad, const float* __restrict__ us, const float* __restrict__ tau_d, const int8_t* __restrict__ sg_d_out,
    float* __restrict__ h, const uint16_t* __restrict__ post_ffn_ln, const uint16_t* __restrict__ layer_scalar,
    const uint16_t* __restrict__ next_ln, float eps, const int8_t* __restrict__ sg_next_in,
    int8_t* __restrict__ qx, float* __restrict__ alpha, float* __restrict__ cap_dst, int M) {
  pdl_wait(); pdl_trigger();
  __shared__ float s_y[G4_H];
  __shared__ float s_fw[512];
  __shared__ float s_red8[8];
  __shared__ float s_ss11[11];
  __shared__ unsigned s_amax;

  const int tok = blockIdx.x, tid = threadIdx.x;
  const float u = us[tok];
  float* const h_row = h + (size_t)tok * G4_H;
  float* const cap_row = cap_dst ? (cap_dst + (size_t)tok * G4_H) : nullptr;

  for (int blk = 0; blk < 11; ++blk) {
    const int n0 = blk * 512 + tid, n1 = n0 + 256;
    const long long acc0 = xsum_combine(reinterpret_cast<const float*>(ad), 0, M, G4_H, tok, n0);
    const long long acc1 = xsum_combine(reinterpret_cast<const float*>(ad), 0, M, G4_H, tok, n1);
    float v0 = __fmul_rn(xsum_y(acc0, u), tau_d[n0]);
    float v1 = __fmul_rn(xsum_y(acc1, u), tau_d[n1]);
    g4_fwht512_256(v0, v1, s_fw);
    const float y0 = (n0 < G4_LH) ? g4_rbf(__fmul_rn(__fmul_rn(v0, 0.044194173824159216f), (float)sg_d_out[n0])) : 0.f;
    const float y1 = (n1 < G4_LH) ? g4_rbf(__fmul_rn(__fmul_rn(v1, 0.044194173824159216f), (float)sg_d_out[n1])) : 0.f;
    s_y[n0] = y0; s_y[n1] = y1;
    const float sb = g4_blk_ss_256(y0, y1, s_red8);
    if (tid == 0) s_ss11[blk] = sb;
    __syncthreads();
  }
  const float r1 = g4_rms_ss11(s_ss11, eps);
  const float lsc = g4_bf2f(layer_scalar[0]);
  for (int blk = 0; blk < 11; ++blk) {
    const int n0 = blk * 512 + tid, n1 = n0 + 256;
    const float ho0 = (n0 < G4_LH) ? g4_rbf(g4_rbf(h_row[n0] + g4_rbf(s_y[n0] * r1 * g4_bf2f(post_ffn_ln[n0]))) * lsc) : 0.f;
    const float ho1 = (n1 < G4_LH) ? g4_rbf(g4_rbf(h_row[n1] + g4_rbf(s_y[n1] * r1 * g4_bf2f(post_ffn_ln[n1]))) * lsc) : 0.f;
    h_row[n0] = ho0; h_row[n1] = ho1;
    s_y[n0] = ho0; s_y[n1] = ho1;
    if (cap_row) { cap_row[n0] = ho0; cap_row[n1] = ho1; }
    const float sb = g4_blk_ss_256(ho0, ho1, s_red8);
    if (tid == 0) s_ss11[blk] = sb;
    __syncthreads();
  }
  if (!next_ln) return;
  const float r2 = g4_rms_ss11(s_ss11, eps);
  for (int blk = 0; blk < 11; ++blk) {
    const int n0 = blk * 512 + tid, n1 = n0 + 256;
    const float x0 = (n0 < G4_LH) ? __fmul_rn(g4_rbf(s_y[n0] * r2 * g4_bf2f(next_ln[n0])), (float)sg_next_in[n0]) : 0.f;
    const float x1 = (n1 < G4_LH) ? __fmul_rn(g4_rbf(s_y[n1] * r2 * g4_bf2f(next_ln[n1])), (float)sg_next_in[n1]) : 0.f;
    g4_a8_tail_256(x0, x1, s_fw, &s_amax, qx + (size_t)tok * G4_H + (size_t)blk * 512, alpha + (size_t)tok * 11 + blk, -1);
    __syncthreads();
  }
}

void launch_g4_post_mlp_next_ln_a8(long long* ad, const float* us, const float* tau_d, const int8_t* sg_d_out,
                                   float* h, const uint16_t* post_ffn_ln, const uint16_t* layer_scalar,
                                   const uint16_t* next_ln, float eps, const int8_t* sg_next_in,
                                   int8_t* qx, float* alpha, float* cap_dst,
                                   float* norm_ss, unsigned* norm_cnt, unsigned* norm_ep, int max_co_m, int lo,
                                   int M, cudaStream_t st) {
  if (M <= max_co_m) {
    launch_k(g4_post_mlp_next_ln_a8_11_kernel, dim3(11, M), dim3(256), 0, st,
             ad, us, tau_d, sg_d_out, h, post_ffn_ln, layer_scalar, next_ln, eps, sg_next_in, qx, alpha, cap_dst,
             norm_ss, norm_cnt, norm_ep, lo, M);
  } else {
    launch_k(g4_post_mlp_next_ln_a8_row_kernel, dim3(M), dim3(256), 0, st,
             ad, us, tau_d, sg_d_out, h, post_ffn_ln, layer_scalar, next_ln, eps, sg_next_in, qx, alpha, cap_dst, M);
  }
}

// ---------------- Final Logit Softcap (30 * tanh(x / 30)) + Argmax ----------------
template <bool Suppress>
__global__ void __launch_bounds__(256) g4_argmax_softcap_kernel(
    long long* __restrict__ ahead, const float* __restrict__ us, const float* __restrict__ tau_h, int V, float softcap,
    const uint8_t* __restrict__ suppressed, int row0,
    float* __restrict__ logits, int* __restrict__ d_tok_out, float* __restrict__ blk_val, int* __restrict__ blk_idx,
    unsigned* __restrict__ cnt, int* __restrict__ adv_pos, int* __restrict__ adv_tok, int adv_greedy) {
  pdl_wait(); pdl_trigger();
  __shared__ float sv[256];
  __shared__ int si[256];
  __shared__ int s_last;
  const int r = blockIdx.y, row = row0 + r;
  const float u = us[row];
  const float inv_cap = 1.0f / softcap;
  float* lg = logits + (size_t)r * V;
  float best = -FLT_MAX;
  int bi = 0x7fffffff;

  for (int v = blockIdx.x * 256 + threadIdx.x; v < V; v += gridDim.x * 256) {
    const long long acc = xsum_combine(reinterpret_cast<const float*>(ahead), 0, 0, V, r, v);
    float x = __fmul_rn(xsum_y(acc, u), tau_h[v]);
    x = softcap * tanhf(x * inv_cap);
    if constexpr (Suppress) {
      if (suppressed[v]) x = -CUDART_INF_F;
    }
    lg[v] = x;
    if (x > best || (x == best && v < bi)) { best = x; bi = v; }
  }
  sv[threadIdx.x] = best;
  si[threadIdx.x] = bi;
  __syncthreads();
  for (int s = 128; s; s >>= 1) {
    if (threadIdx.x < s) {
      const float o = sv[threadIdx.x + s];
      const int oi = si[threadIdx.x + s];
      if (o > sv[threadIdx.x] || (o == sv[threadIdx.x] && oi < si[threadIdx.x])) {
        sv[threadIdx.x] = o;
        si[threadIdx.x] = oi;
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    blk_val[r * 256 + blockIdx.x] = sv[0];
    blk_idx[r * 256 + blockIdx.x] = si[0];
  }
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) s_last = (atomicAdd(cnt + r, 1u) & 255u) == 255u;
  __syncthreads();
  if (!s_last) return;
  __threadfence();
  sv[threadIdx.x] = __ldcg(blk_val + r * 256 + threadIdx.x);
  si[threadIdx.x] = __ldcg(blk_idx + r * 256 + threadIdx.x);
  __syncthreads();
  for (int s = 128; s; s >>= 1) {
    if (threadIdx.x < s) {
      const float o = sv[threadIdx.x + s];
      const int oi = si[threadIdx.x + s];
      if (o > sv[threadIdx.x] || (o == sv[threadIdx.x] && oi < si[threadIdx.x])) {
        sv[threadIdx.x] = o;
        si[threadIdx.x] = oi;
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    d_tok_out[r] = si[0];
    if (adv_pos) {
      *adv_pos += 1;
      if (adv_greedy) *adv_tok = si[0];
    }
  }
}

void launch_g4_argmax_softcap(long long* ahead, const float* us, const float* tau_h, int V, float softcap,
                              const uint8_t* suppressed, int row0, int rows,
                              float* logits, int* d_tok_out, float* blk_val, int* blk_idx, unsigned* cnt,
                              int* adv_pos, int* adv_tok, int adv_greedy, cudaStream_t st) {
  const dim3 grid(256, rows), block(256);
  if (suppressed) {
    launch_k(g4_argmax_softcap_kernel<true>, grid, block, 0, st,
             ahead, us, tau_h, V, softcap, suppressed, row0, logits, d_tok_out, blk_val, blk_idx, cnt, adv_pos, adv_tok, adv_greedy);
  } else {
    launch_k(g4_argmax_softcap_kernel<false>, grid, block, 0, st,
             ahead, us, tau_h, V, softcap, suppressed, row0, logits, d_tok_out, blk_val, blk_idx, cnt, adv_pos, adv_tok, adv_greedy);
  }
}

__global__ void g4_kv_promote_kernel(const G4KvPromoteEntry* __restrict__ entries, int n_layers,
                                     float* __restrict__ cap, int n_cap, int pmax,
                                     int* __restrict__ d_next8, int* __restrict__ d_toks,
                                     int pos0, int src, int dst) {
  if ((int)blockIdx.x == n_layers) {
    const int k = blockIdx.y;
    if (cap && k < n_cap) {
      float* dst_row = cap + ((size_t)k * pmax + dst) * G4_H;
      const float* src_row = cap + ((size_t)k * pmax + src) * G4_H;
      for (int i = threadIdx.x; i < G4_H; i += blockDim.x) dst_row[i] = src_row[i];
    }
    if (k == 0 && threadIdx.x == 0) {
      if (d_next8) d_next8[dst] = d_next8[src];
      if (d_toks) d_toks[dst] = d_toks[src];
    }
    return;
  }
  const G4KvPromoteEntry E = entries[blockIdx.x];
  const int h = blockIdx.y;
  if (h >= E.kvh) return;
  const int s_slot = E.is_ring ? ((pos0 + src) & (E.max_slots - 1)) : (pos0 + src);
  const int d_slot = E.is_ring ? ((pos0 + dst) & (E.max_slots - 1)) : (pos0 + dst);
  const size_t s_row = (size_t)h * E.max_slots + s_slot;
  const size_t d_row = (size_t)h * E.max_slots + d_slot;
  if (!E.is_rotg4) {
    uint16_t* k = static_cast<uint16_t*>(E.ptr1);
    uint16_t* v = static_cast<uint16_t*>(E.ptr2);
    for (int i = threadIdx.x; i < E.hd; i += blockDim.x) {
      k[d_row * E.hd + i] = k[s_row * E.hd + i];
      v[d_row * E.hd + i] = v[s_row * E.hd + i];
    }
  } else {
    uint8_t* kp = static_cast<uint8_t*>(E.ptr1);
    uint8_t* vp = static_cast<uint8_t*>(E.ptr2);
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
      kp[d_row * 256 + i] = kp[s_row * 256 + i];
      vp[d_row * 256 + i] = vp[s_row * 256 + i];
    }
    if (threadIdx.x < 8) {
      E.sc1[d_row * 8 + threadIdx.x] = E.sc1[s_row * 8 + threadIdx.x];
      E.sc2[d_row * 8 + threadIdx.x] = E.sc2[s_row * 8 + threadIdx.x];
    }
    const size_t sr = (size_t)h * G4_ROTG4_RING_CAP + (s_slot % G4_ROTG4_RING_CAP);
    const size_t dr = (size_t)h * G4_ROTG4_RING_CAP + (d_slot % G4_ROTG4_RING_CAP);
    for (int i = threadIdx.x; i < 512; i += blockDim.x) {
      E.kring[dr * 512 + i] = E.kring[sr * 512 + i];
      E.vring[dr * 512 + i] = E.vring[sr * 512 + i];
    }
    if (s_slot < G4_ROTG4_SINK_CAP && d_slot < G4_ROTG4_SINK_CAP) {
      const size_t ss = (size_t)h * G4_ROTG4_SINK_CAP + s_slot;
      const size_t ds = (size_t)h * G4_ROTG4_SINK_CAP + d_slot;
      for (int i = threadIdx.x; i < 512; i += blockDim.x) {
        E.ksink[ds * 512 + i] = E.ksink[ss * 512 + i];
        E.vsink[ds * 512 + i] = E.vsink[ss * 512 + i];
      }
    }
  }
}

void launch_g4_kv_promote(const G4KvPromoteEntry* entries, int n_layers,
                          float* cap, int n_cap, int pmax, int* d_next8, int* d_toks,
                          int pos0, int src, int dst, cudaStream_t st) {
  g4_kv_promote_kernel<<<dim3(n_layers + 1, G4_SL_KVH), dim3(256), 0, st>>>(
      entries, n_layers, cap, n_cap, pmax, d_next8, d_toks, pos0, src, dst);
}

}  // namespace yskn
