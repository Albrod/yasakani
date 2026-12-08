// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
#include "q35_loop.hpp"
#include "q35.hpp"
#include "volta_compat.cuh"
#include "devmem.hpp"
#include "core/utf8_path.hpp"
#include <cuda_bf16.h>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace yskn {

using json = nlohmann::json;

namespace {

__device__ __forceinline__ float l_bf2f(uint16_t u) { return __uint_as_float((unsigned)u << 16); }
__device__ __forceinline__ uint16_t l_f2bf(float f) { return yskn_f2bf_rne(f); }
__device__ __forceinline__ float l_rbf(float f) { return l_bf2f(l_f2bf(f)); }

__device__ __forceinline__ float l_xsm_r(const float* S, float eps) {
  float s = 0.f;
  #pragma unroll
  for (int b = 0; b < Q35_H / 512; ++b) s = __fadd_rn(s, __ldcg(S + b));
  return rsqrtf(__fadd_rn(__fdiv_rn(s, (float)Q35_H), eps));
}

__device__ __forceinline__ float warp_sum(float v) {
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}

static uint16_t host_f2bf(float x) {
  uint32_t u = 0;
  std::memcpy(&u, &x, 4);
  if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
  uint32_t lsb = (u >> 16) & 1u;
  u += 0x7fffu + lsb;
  return (uint16_t)(u >> 16);
}

static float host_bf2f(uint16_t u) {
  uint32_t v = (uint32_t)u << 16;
  float f = 0.f;
  std::memcpy(&f, &v, 4);
  return f;
}

template <class T>
static T* dalloc_zero(size_t count) {
  T* p = nullptr;
  const size_t bytes = count * sizeof(T);
  if (cudaMalloc(&p, bytes) != cudaSuccess) throw std::runtime_error("q35_loop: cudaMalloc failed");
  cudaMemset(p, 0, bytes);
  return p;
}

template <class T>
static T* dupload(const std::vector<T>& v, size_t* counter) {
  T* p = nullptr;
  const size_t bytes = v.size() * sizeof(T);
  if (cudaMalloc(&p, bytes) != cudaSuccess) throw std::runtime_error("q35_loop: cudaMalloc failed");
  if (copy_weight_to_device(p, v.data(), bytes) != cudaSuccess) {
    cudaFree(p);
    throw std::runtime_error("q35_loop: weight upload failed");
  }
  if (counter) *counter += bytes;
  return p;
}

struct SafeTensorReader {
  std::FILE* fp = nullptr;
  uint64_t data_base = 0;
  json hdr;

  explicit SafeTensorReader(const std::string& path) {
    fp = yskn::core::fopen_utf8(path.c_str(), "rb");
    if (!fp) throw std::runtime_error("q35_loop: cannot open adapter " + path);
    uint64_t hlen = 0;
    if (std::fread(&hlen, 8, 1, fp) != 1 || hlen == 0 || hlen > (64ull << 20)) {
      std::fclose(fp);
      fp = nullptr;
      throw std::runtime_error("q35_loop: invalid safetensors header in " + path);
    }
    std::string raw((size_t)hlen, '\0');
    if (std::fread(raw.data(), 1, (size_t)hlen, fp) != (size_t)hlen) {
      std::fclose(fp);
      fp = nullptr;
      throw std::runtime_error("q35_loop: truncated safetensors header in " + path);
    }
    hdr = json::parse(raw);
    data_base = 8ull + hlen;
  }

  ~SafeTensorReader() {
    if (fp) std::fclose(fp);
  }

  bool has(const std::string& key) const { return hdr.contains(key); }

  std::vector<int64_t> shape(const std::string& key) const {
    if (!hdr.contains(key)) throw std::runtime_error("q35_loop: missing tensor " + key);
    return hdr.at(key).at("shape").get<std::vector<int64_t>>();
  }

  std::vector<float> read_f32(const std::string& key, const std::vector<int64_t>& expect_shape = {}) const {
    if (!hdr.contains(key)) throw std::runtime_error("q35_loop: missing tensor " + key);
    const json& info = hdr.at(key);
    const std::string dt = info.at("dtype").get<std::string>();
    const auto sh = info.at("shape").get<std::vector<int64_t>>();
    if (!expect_shape.empty() && sh != expect_shape) {
      throw std::runtime_error("q35_loop: shape mismatch for " + key);
    }
    size_t numel = 1;
    for (int64_t d : sh) numel *= (size_t)d;
    const auto offs = info.at("data_offsets").get<std::vector<uint64_t>>();
    const uint64_t b0 = offs.at(0), b1 = offs.at(1);
    const size_t nbytes = (size_t)(b1 - b0);
#ifdef _WIN32
    _fseeki64(fp, (long long)(data_base + b0), SEEK_SET);
#else
    fseeko(fp, (off_t)(data_base + b0), SEEK_SET);
#endif
    std::vector<float> out(numel);
    if (dt == "F32") {
      if (nbytes != numel * 4) throw std::runtime_error("q35_loop: byte count mismatch for " + key);
      if (std::fread(out.data(), 4, numel, fp) != numel) throw std::runtime_error("q35_loop: read failed for " + key);
    } else if (dt == "BF16") {
      if (nbytes != numel * 2) throw std::runtime_error("q35_loop: byte count mismatch for " + key);
      std::vector<uint16_t> tmp(numel);
      if (std::fread(tmp.data(), 2, numel, fp) != numel) throw std::runtime_error("q35_loop: read failed for " + key);
      for (size_t i = 0; i < numel; ++i) out[i] = host_bf2f(tmp[i]);
    } else {
      throw std::runtime_error("q35_loop: unsupported dtype " + dt + " for " + key);
    }
    return out;
  }
};

static int clamp_slot(int idx, int n_slots, int max_slot) {
  int cap = n_slots - 1;
  if (max_slot >= 0) cap = std::min(cap, max_slot);
  return std::max(0, std::min(idx, cap));
}

// ---------------------------------------------------------------------------
// WorkspaceEntry kernels
// ---------------------------------------------------------------------------
// 1 block per row (512 threads, 10 elements per thread = 5120):
//   ns = StandardRMSNorm(s_prev, norm_s_w, eps=1e-5)
//   na = StandardRMSNorm(anchor, norm_a_w, eps=1e-5)
//   ws_cat[tok, 0..5119] = ns, ws_cat[tok, 5120..10239] = na
//   ws_scale[tok] = sqrt((mean(anchor^2) + 1e-6) / (mean(ns^2) + 1e-6))
__global__ void __launch_bounds__(512) loop_ws_prep_kernel(
    const float* __restrict__ anchor, const float* __restrict__ s_prev,
    const float* __restrict__ norm_s_w, const float* __restrict__ norm_a_w,
    float* __restrict__ ws_cat, float* __restrict__ ws_scale) {
  __shared__ float s_red_s[16], s_red_a[16], s_red_ns[16];
  const int tok = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const float* ar = anchor + (size_t)tok * Q35_H;
  const float* sr = s_prev + (size_t)tok * Q35_H;
  float av[10], sv[10];
  float ss_a = 0.f, ss_s = 0.f;
  #pragma unroll
  for (int k = 0; k < 10; ++k) {
    const int d = k * 512 + tid;
    av[k] = ar[d];
    sv[k] = sr[d];
    ss_a = __fadd_rn(ss_a, __fmul_rn(av[k], av[k]));
    ss_s = __fadd_rn(ss_s, __fmul_rn(sv[k], sv[k]));
  }
  ss_a = warp_sum(ss_a);
  ss_s = warp_sum(ss_s);
  if (lane == 0) { s_red_a[warp] = ss_a; s_red_s[warp] = ss_s; }
  __syncthreads();
  float tot_a = 0.f, tot_s = 0.f;
  #pragma unroll
  for (int w = 0; w < 16; ++w) { tot_a = __fadd_rn(tot_a, s_red_a[w]); tot_s = __fadd_rn(tot_s, s_red_s[w]); }
  const float mean_a = __fdiv_rn(tot_a, (float)Q35_H);
  const float mean_s = __fdiv_rn(tot_s, (float)Q35_H);
  const float ra = rsqrtf(__fadd_rn(mean_a, 1e-5f));
  const float rs = rsqrtf(__fadd_rn(mean_s, 1e-5f));
  float* cat_r = ws_cat + (size_t)tok * (2 * Q35_H);
  float ss_ns = 0.f;
  #pragma unroll
  for (int k = 0; k < 10; ++k) {
    const int d = k * 512 + tid;
    const float ns = __fmul_rn(__fmul_rn(sv[k], rs), norm_s_w[d]);
    const float na = __fmul_rn(__fmul_rn(av[k], ra), norm_a_w[d]);
    cat_r[d] = ns;
    cat_r[Q35_H + d] = na;
    ss_ns = __fadd_rn(ss_ns, __fmul_rn(ns, ns));
  }
  ss_ns = warp_sum(ss_ns);
  if (lane == 0) s_red_ns[warp] = ss_ns;
  __syncthreads();
  if (tid == 0) {
    float tot_ns = 0.f;
    #pragma unroll
    for (int w = 0; w < 16; ++w) tot_ns = __fadd_rn(tot_ns, s_red_ns[w]);
    const float mean_ns = __fdiv_rn(tot_ns, (float)Q35_H);
    ws_scale[tok] = __fdiv_rn(sqrtf(__fadd_rn(mean_a, 1e-6f)), sqrtf(__fadd_rn(mean_ns, 1e-6f)));
  }
}

// Generic FP32 matvec/matmat Stage A: mid[tok, r] = dot(x[tok, 0..K-1], A[r, 0..K-1]), K multiple of 4.
__global__ void __launch_bounds__(256) loop_f32_stageA_kernel(
    const float* __restrict__ x, const float* __restrict__ A,
    float* __restrict__ mid, int K, int rank) {
  __shared__ float s_red[8];
  const int r = blockIdx.x, tok = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const float4* xr = reinterpret_cast<const float4*>(x + (size_t)tok * K);
  const float4* ar = reinterpret_cast<const float4*>(A + (size_t)r * K);
  const int K4 = K >> 2;
  float acc = 0.f;
  for (int i = tid; i < K4; i += 256) {
    const float4 xv = xr[i], av = ar[i];
    acc = __fadd_rn(acc, __fmul_rn(xv.x, av.x));
    acc = __fadd_rn(acc, __fmul_rn(xv.y, av.y));
    acc = __fadd_rn(acc, __fmul_rn(xv.z, av.z));
    acc = __fadd_rn(acc, __fmul_rn(xv.w, av.w));
  }
  acc = warp_sum(acc);
  if (lane == 0) s_red[warp] = acc;
  __syncthreads();
  if (tid == 0) {
    float tot = 0.f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) tot = __fadd_rn(tot, s_red[w]);
    mid[(size_t)tok * rank + r] = tot;
  }
}

// WorkspaceEntry Stage B: h_out[tok, d] = rbf(a + gs_eff[d]*(ns*scale - a) + gm_eff[d]*(B[d,:] . mid[tok,:]))
__global__ void __launch_bounds__(256) loop_ws_fin_kernel(
    const float* __restrict__ anchor, const float* __restrict__ ws_cat,
    const float* __restrict__ ws_scale, const float* __restrict__ ws_mid,
    const float* __restrict__ entry_b, const float* __restrict__ gs_eff, const float* __restrict__ gm_eff,
    float* __restrict__ h_out, int rank) {
  extern __shared__ float smid[];
  const int d = blockIdx.x * 256 + threadIdx.x, tok = blockIdx.y;
  for (int r = threadIdx.x; r < rank; r += 256) smid[r] = ws_mid[(size_t)tok * rank + r];
  __syncthreads();
  if (d >= Q35_H) return;
  const float* br = entry_b + (size_t)d * rank;
  float delta = 0.f;
  for (int r = 0; r < rank; ++r) delta = __fadd_rn(delta, __fmul_rn(br[r], smid[r]));
  const float a = anchor[(size_t)tok * Q35_H + d];
  const float s_hat = __fmul_rn(ws_cat[(size_t)tok * (2 * Q35_H) + d], ws_scale[tok]);
  const float out = __fadd_rn(__fadd_rn(a, __fmul_rn(gs_eff[d], __fsub_rn(s_hat, a))), __fmul_rn(gm_eff[d], delta));
  h_out[(size_t)tok * Q35_H + d] = l_rbf(out);
}

// ---------------------------------------------------------------------------
// CrossPassMixer kernels
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(512) loop_mx_norm_kernel(
    const float* __restrict__ m_prev, const float* __restrict__ norm_w, float* __restrict__ ws_u) {
  __shared__ float s_red[16];
  const int tok = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const float* mr = m_prev + (size_t)tok * Q35_H;
  float mv[10];
  float ss = 0.f;
  #pragma unroll
  for (int k = 0; k < 10; ++k) {
    mv[k] = mr[k * 512 + tid];
    ss = __fadd_rn(ss, __fmul_rn(mv[k], mv[k]));
  }
  ss = warp_sum(ss);
  if (lane == 0) s_red[warp] = ss;
  __syncthreads();
  float tot = 0.f;
  #pragma unroll
  for (int w = 0; w < 16; ++w) tot = __fadd_rn(tot, s_red[w]);
  const float r = rsqrtf(__fadd_rn(__fdiv_rn(tot, (float)Q35_H), 1e-5f));
  float* ur = ws_u + (size_t)tok * Q35_H;
  #pragma unroll
  for (int k = 0; k < 10; ++k) {
    const int d = k * 512 + tid;
    ur[d] = __fmul_rn(__fmul_rn(mv[k], r), norm_w[d]);
  }
}

__global__ void __launch_bounds__(256) loop_mx_fin_kernel(
    float* __restrict__ h_inout, const float* __restrict__ ws_mid,
    const float* __restrict__ mix_b, const float* __restrict__ g_eff, const float* __restrict__ dk_eff,
    int rank) {
  extern __shared__ float smid[];
  const int d = blockIdx.x * 256 + threadIdx.x, tok = blockIdx.y;
  for (int r = threadIdx.x; r < rank; r += 256) smid[r] = ws_mid[(size_t)tok * rank + r];
  __syncthreads();
  if (d >= Q35_H) return;
  const float* br = mix_b + (size_t)d * rank;
  float delta = 0.f;
  for (int r = 0; r < rank; ++r) delta = __fadd_rn(delta, __fmul_rn(br[r], smid[r]));
  const float xf = h_inout[(size_t)tok * Q35_H + d];
  const float out = __fadd_rn(__fadd_rn(xf, __fmul_rn(dk_eff[d], xf)), __fmul_rn(g_eff[d], delta));
  h_inout[(size_t)tok * Q35_H + d] = l_rbf(out);
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// <think>...</think> state tracking & LoopCD-Hidden kernels (CUDA Graph safe)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(32) loop_think_mask_kernel(
    const int32_t* __restrict__ d_toks, const uint8_t* __restrict__ d_wk,
    int M, int pass_nc, int start_id, int end_id,
    int32_t* __restrict__ d_think_state, int32_t* __restrict__ d_row_mask) {
  if (threadIdx.x != 0) return;
  const int base_st = *d_think_state;
  if (!d_wk) {
    int cur = base_st;
    for (int t = 0; t < M; ++t) {
      const int32_t tok = d_toks[t];
      if (tok == start_id) cur = 1;
      else if (tok == end_id) cur = 0;
      d_row_mask[t] = cur;
    }
  } else {
    const bool wbdt = (d_wk[48] == 2);
    int st_arr[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) st_arr[i] = base_st;
    for (int i = 0; i < M; ++i) {
      const int row = (int)(d_wk[16 + i] & 0x7fu);
      if (row >= M) continue;
      const int dp = (int)d_wk[row];
      int cur = base_st;
      if (dp >= 1) {
        const int parent = wbdt ? (int)d_wk[64 + row] : (dp - 1);
        if (parent >= 0 && parent < M) cur = st_arr[parent];
      }
      const int32_t tok = d_toks[row];
      if (tok == start_id) cur = 1;
      else if (tok == end_id) cur = 0;
      st_arr[row] = cur;
      d_row_mask[row] = cur;
    }
  }
  if (pass_nc > 0 && pass_nc <= M) {
    *d_think_state = d_row_mask[pass_nc - 1];
  }
}

__global__ void __launch_bounds__(32) loop_think_commit_kernel(
    const int32_t* __restrict__ d_row_mask, int last_idx, int32_t* __restrict__ d_think_state) {
  if (threadIdx.x == 0 && last_idx >= 0) {
    *d_think_state = d_row_mask[last_idx];
  }
}

__global__ void __launch_bounds__(512) loop_cd_kernel(
    float* __restrict__ h_inout, const float* __restrict__ m_ref,
    float omega, int rms_match, const int32_t* __restrict__ row_mask) {
  __shared__ float s_red_m[16], s_red_c[16];
  const int tok = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (row_mask && !row_mask[tok]) return;
  float* hr = h_inout + (size_t)tok * Q35_H;
  const float* rr = m_ref + (size_t)tok * Q35_H;
  float cv[10];
  float ss_m = 0.f, ss_c = 0.f;
  #pragma unroll
  for (int k = 0; k < 10; ++k) {
    const int d = k * 512 + tid;
    const float m = hr[d];
    const float r = rr[d];
    const float c = __fadd_rn(m, __fmul_rn(omega, __fsub_rn(m, r)));
    cv[k] = c;
    if (rms_match) {
      ss_m = __fadd_rn(ss_m, __fmul_rn(m, m));
      ss_c = __fadd_rn(ss_c, __fmul_rn(c, c));
    }
  }
  float scale = 1.f;
  if (rms_match) {
    ss_m = warp_sum(ss_m);
    ss_c = warp_sum(ss_c);
    if (lane == 0) { s_red_m[warp] = ss_m; s_red_c[warp] = ss_c; }
    __syncthreads();
    float tot_m = 0.f, tot_c = 0.f;
    #pragma unroll
    for (int w = 0; w < 16; ++w) { tot_m = __fadd_rn(tot_m, s_red_m[w]); tot_c = __fadd_rn(tot_c, s_red_c[w]); }
    scale = __fdiv_rn(sqrtf(__fadd_rn(__fdiv_rn(tot_m, (float)Q35_H), 1e-6f)),
                      sqrtf(__fadd_rn(__fdiv_rn(tot_c, (float)Q35_H), 1e-6f)));
  }
  #pragma unroll
  for (int k = 0; k < 10; ++k) {
    const int d = k * 512 + tid;
    hr[d] = l_rbf(__fmul_rn(cv[k], scale));
  }
}

// ---------------------------------------------------------------------------
// BF16 LoRA Stage A & Stage B kernels (rank = 16, K multiple of 8)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) loop_lora_stageA_kernel(
    const uint16_t* __restrict__ x_bf16, const float* __restrict__ xsm_S, float eps,
    const uint16_t* __restrict__ A_bf16, const float* __restrict__ gate_f32,
    float* __restrict__ mid_f32, int K, int rank) {
  __shared__ float s_red[8];
  __shared__ float s_row_scale;
  const int r = blockIdx.x, tok = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (tid == 0) s_row_scale = xsm_S ? l_xsm_r(xsm_S + (size_t)tok * Q35_SST, eps) : 1.f;
  __syncthreads();
  const float rs = s_row_scale;
  const uint4* xr = reinterpret_cast<const uint4*>(x_bf16 + (size_t)tok * K);
  const uint4* ar = reinterpret_cast<const uint4*>(A_bf16 + (size_t)r * K);
  const int K8 = K >> 3;
  float acc = 0.f;
  for (int i = tid; i < K8; i += 256) {
    const uint4 xv = xr[i], av = ar[i];
    const unsigned xa[4] = {xv.x, xv.y, xv.z, xv.w};
    const unsigned aa[4] = {av.x, av.y, av.z, av.w};
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float x0 = __uint_as_float(xa[e] << 16);
      const float x1 = __uint_as_float(xa[e] & 0xffff0000u);
      const float a0 = __uint_as_float(aa[e] << 16);
      const float a1 = __uint_as_float(aa[e] & 0xffff0000u);
      acc = __fadd_rn(acc, __fmul_rn(x0, a0));
      acc = __fadd_rn(acc, __fmul_rn(x1, a1));
    }
  }
  acc = warp_sum(acc);
  if (lane == 0) s_red[warp] = acc;
  __syncthreads();
  if (tid == 0) {
    float tot = 0.f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) tot = __fadd_rn(tot, s_red[w]);
    mid_f32[(size_t)tok * rank + r] = __fmul_rn(__fmul_rn(tot, rs), gate_f32[r]);
  }
}

// Mode 0: write_f32, Mode 1: add_bf16, Mode 2: add_f32.
// Specialized for rank == 16 (tiled 16 rows per CTA so B[n, 0..15] is loaded once per 16 tokens!).
template <int MODE>
__global__ void __launch_bounds__(256) loop_lora_stageB_r16_kernel(
    const float* __restrict__ mid_f32, const uint16_t* __restrict__ B_bf16,
    void* __restrict__ out_ptr, int out_dim, int out_stride, int col0, int M) {
  __shared__ float sh[16][16];
  const int tid = threadIdx.x;
  const int n = blockIdx.x * 256 + tid;
  const int t0 = blockIdx.y * 16;
  const int nt = min(16, M - t0);
  // 256 threads load up to 16*16 = 256 floats in one coalesced step
  const int rt = tid >> 4, rr = tid & 15;
  sh[rt][rr] = (rt < nt) ? mid_f32[(size_t)(t0 + rt) * 16 + rr] : 0.f;
  __syncthreads();
  if (n >= out_dim) return;
  const uint4* br = reinterpret_cast<const uint4*>(B_bf16 + (size_t)n * 16);
  const uint4 b0 = br[0], b1 = br[1];
  float bv[16];
  bv[0]  = __uint_as_float(b0.x << 16); bv[1]  = __uint_as_float(b0.x & 0xffff0000u);
  bv[2]  = __uint_as_float(b0.y << 16); bv[3]  = __uint_as_float(b0.y & 0xffff0000u);
  bv[4]  = __uint_as_float(b0.z << 16); bv[5]  = __uint_as_float(b0.z & 0xffff0000u);
  bv[6]  = __uint_as_float(b0.w << 16); bv[7]  = __uint_as_float(b0.w & 0xffff0000u);
  bv[8]  = __uint_as_float(b1.x << 16); bv[9]  = __uint_as_float(b1.x & 0xffff0000u);
  bv[10] = __uint_as_float(b1.y << 16); bv[11] = __uint_as_float(b1.y & 0xffff0000u);
  bv[12] = __uint_as_float(b1.z << 16); bv[13] = __uint_as_float(b1.z & 0xffff0000u);
  bv[14] = __uint_as_float(b1.w << 16); bv[15] = __uint_as_float(b1.w & 0xffff0000u);
  for (int t = 0; t < nt; ++t) {
    float acc = 0.f;
    #pragma unroll
    for (int r = 0; r < 16; ++r) acc = __fadd_rn(acc, __fmul_rn(bv[r], sh[t][r]));
    const size_t idx = (size_t)(t0 + t) * out_stride + (size_t)(col0 + n);
    if constexpr (MODE == 0) {
      static_cast<float*>(out_ptr)[idx] = acc;
    } else if constexpr (MODE == 1) {
      uint16_t* p = static_cast<uint16_t*>(out_ptr);
      p[idx] = l_f2bf(__fadd_rn(l_bf2f(p[idx]), acc));
    } else {
      float* p = static_cast<float*>(out_ptr);
      p[idx] = l_rbf(__fadd_rn(p[idx], acc));
    }
  }
}

template <int MODE>
__global__ void __launch_bounds__(256) loop_lora_stageB_gen_kernel(
    const float* __restrict__ mid_f32, const uint16_t* __restrict__ B_bf16,
    void* __restrict__ out_ptr, int out_dim, int out_stride, int col0, int rank) {
  extern __shared__ float smid[];
  const int n = blockIdx.x * 256 + threadIdx.x, tok = blockIdx.y;
  for (int r = threadIdx.x; r < rank; r += 256) smid[r] = mid_f32[(size_t)tok * rank + r];
  __syncthreads();
  if (n >= out_dim) return;
  const uint16_t* br = B_bf16 + (size_t)n * rank;
  float acc = 0.f;
  for (int r = 0; r < rank; ++r) acc = __fadd_rn(acc, __fmul_rn(l_bf2f(br[r]), smid[r]));
  const size_t idx = (size_t)tok * out_stride + (size_t)(col0 + n);
  if constexpr (MODE == 0) {
    static_cast<float*>(out_ptr)[idx] = acc;
  } else if constexpr (MODE == 1) {
    uint16_t* p = static_cast<uint16_t*>(out_ptr);
    p[idx] = l_f2bf(__fadd_rn(l_bf2f(p[idx]), acc));
  } else {
    float* p = static_cast<float*>(out_ptr);
    p[idx] = l_rbf(__fadd_rn(p[idx], acc));
  }
}

static LoopLoraPair load_lora_pair(const SafeTensorReader& R, const std::string& pfx,
                                   int expect_in, int expect_out, int expect_rank,
                                   size_t* bytes_out) {
  LoopLoraPair lp{};
  const std::string ka = pfx + ".lora_a", kb = pfx + ".lora_b";
  if (!R.has(ka) || !R.has(kb)) return lp;
  const auto fa = R.read_f32(ka, {expect_rank, expect_in});
  const auto fb = R.read_f32(kb, {expect_out, expect_rank});
  if (expect_in % 8 != 0) throw std::runtime_error("q35_loop: LoRA in_dim must be multiple of 8: " + ka);
  std::vector<uint16_t> ba(fa.size()), bb(fb.size());
  for (size_t i = 0; i < fa.size(); ++i) ba[i] = host_f2bf(fa[i]);
  for (size_t i = 0; i < fb.size(); ++i) bb[i] = host_f2bf(fb[i]);
  lp.a = dupload(ba, bytes_out);
  lp.b = dupload(bb, bytes_out);
  lp.in_dim = expect_in;
  lp.out_dim = expect_out;
  lp.rank = expect_rank;
  return lp;
}

static float* load_lora_gate(const SafeTensorReader& R, const std::string& pfx,
                             int rank, float scale, bool per_pass, int p_idx, int rem_idx,
                             int max_slot, bool zero_mode, size_t* bytes_out) {
  if (!R.has(pfx + ".lora_a")) return nullptr;
  std::vector<float> g((size_t)rank, zero_mode ? 0.f : 1.f);
  if (!zero_mode && per_pass && p_idx >= 0 && rem_idx >= 0) {
    const std::string kp = pfx + ".pass_delta", kr = pfx + ".rem_delta";
    if (R.has(kp) && R.has(kr)) {
      const auto sh = R.shape(kp);
      const int ns = (int)sh.at(0);
      const auto pd = R.read_f32(kp, {ns, rank});
      const auto rd = R.read_f32(kr, {ns, rank});
      const int pi = clamp_slot(p_idx, ns, max_slot);
      const int ri = clamp_slot(rem_idx, ns, max_slot);
      for (int r = 0; r < rank; ++r) g[(size_t)r] = 1.f + pd[(size_t)pi * rank + r] + rd[(size_t)ri * rank + r];
    }
  }
  for (int r = 0; r < rank; ++r) g[(size_t)r] *= scale;
  return dupload(g, bytes_out);
}

}  // namespace

void q35_loop_load(Q35LoopState& st, const std::string& ckpt_path, const std::vector<bool>& layer_full,
                   int Pmax, int H, int F, size_t* out_adapter_bytes) {
  if (H != Q35_H) throw std::runtime_error("q35_loop: only H=5120 is supported");
  size_t abytes = 0;

  // Read sibling .json metadata if present
  std::filesystem::path jp = yskn::core::path_from_utf8(ckpt_path);
  jp.replace_extension(".json");
  bool per_pass = true;
  int max_slot = -1;
  if (std::filesystem::is_regular_file(jp)) {
    std::ifstream jf(jp);
    json meta = json::parse(jf);
    const json& lc = meta.contains("loop_config") ? meta.at("loop_config") : meta;
    if (lc.contains("core_start")) st.core_start = lc.at("core_start").get<int>();
    if (lc.contains("core_end")) st.core_end = lc.at("core_end").get<int>();
    if (lc.contains("mixer_rank")) st.mixer_rank = lc.at("mixer_rank").get<int>();
    if (lc.contains("entry_rank")) st.entry_rank = lc.at("entry_rank").get<int>();
    if (lc.contains("lora_rank")) st.lora_rank = lc.at("lora_rank").get<int>();
    if (lc.contains("lora_alpha")) st.lora_alpha = lc.at("lora_alpha").get<float>();
    if (lc.contains("coda_lora_layers")) st.coda_lora_layers = lc.at("coda_lora_layers").get<int>();
    if (lc.contains("per_pass_conditioning")) per_pass = lc.at("per_pass_conditioning").get<bool>();
    if (lc.contains("max_passes")) st.max_passes = lc.at("max_passes").get<int>();
    if (meta.contains("T_max")) st.t_max = meta.at("T_max").get<int>();
    else if (lc.contains("T_max")) st.t_max = lc.at("T_max").get<int>();
  }
  if (st.t_max >= 2) max_slot = std::max(0, st.t_max - 2);
  if (const char* e = std::getenv("YSKN_LOOP_CLAMP_SLOT"); e && e[0]) {
    const int c = std::max(0, std::atoi(e));
    max_slot = max_slot < 0 ? c : std::min(max_slot, c);
  }

  // Runtime overrides via env vars
  st.T = 3;
  if (const char* e = std::getenv("YSKN_LOOP_PASSES"); e && e[0]) st.T = std::atoi(e);
  if (st.T < 1 || st.T > st.max_passes) throw std::runtime_error("q35_loop: invalid YSKN_LOOP_PASSES");
  st.cd_omega = (st.T >= 3) ? 0.15f : 0.0f;
  if (const char* e = std::getenv("YSKN_LOOP_OMEGA"); e && e[0]) st.cd_omega = (float)std::atof(e);
  st.cd_ref_first = 0;
  if (const char* e = std::getenv("YSKN_LOOP_REF"); e && e[0]) {
    if (std::string(e) == "first") st.cd_ref_first = 1;
    else if (std::string(e) != "prev") throw std::runtime_error("q35_loop: YSKN_LOOP_REF must be prev or first");
  }
  st.cd_rms_match = 1;
  if (const char* e = std::getenv("YSKN_LOOP_CD_RMS"); e && e[0]) st.cd_rms_match = std::atoi(e) != 0 ? 1 : 0;
  st.cd_think_only = 1;
  if (const char* e = std::getenv("YSKN_LOOP_THINK_ONLY"); e && e[0]) st.cd_think_only = std::atoi(e) != 0 ? 1 : 0;
  if (const char* e = std::getenv("YSKN_LOOP_THINK_START"); e && e[0]) st.think_start_id = std::atoi(e);
  if (const char* e = std::getenv("YSKN_LOOP_THINK_END"); e && e[0]) st.think_end_id = std::atoi(e);
  st.zero_mode = false;
  if (const char* e = std::getenv("YSKN_LOOP_ZERO"); e && e[0] && std::atoi(e) != 0) {
    st.zero_mode = true;
    st.cd_omega = 0.0f;
  }

  if (st.T <= 1) {
    st.on = false;
    if (out_adapter_bytes) *out_adapter_bytes = 0;
    return;
  }

  const int n_core = st.core_end - st.core_start;
  const int n_extra = st.T - 1;
  if (st.core_start <= 0 || st.core_end <= st.core_start || st.core_end >= (int)layer_full.size())
    throw std::runtime_error("q35_loop: invalid core_start..core_end");
  const int n_coda = std::min(st.coda_lora_layers, (int)layer_full.size() - st.core_end);
  const float lora_scale = (st.lora_rank > 0 && st.lora_alpha > 0.f) ? (st.lora_alpha / (float)st.lora_rank) : 1.f;

  SafeTensorReader R(ckpt_path);

  // 1. WorkspaceEntry
  st.ws.rank = st.entry_rank;
  st.ws.norm_s_w = dupload(R.read_f32("workspace_entry.norm_s.weight", {H}), &abytes);
  st.ws.norm_a_w = dupload(R.read_f32("workspace_entry.norm_a.weight", {H}), &abytes);
  st.ws.entry_a  = dupload(R.read_f32("workspace_entry.entry_a", {st.entry_rank, 2 * H}), &abytes);
  st.ws.entry_b  = dupload(R.read_f32("workspace_entry.entry_b", {H, st.entry_rank}), &abytes);
  const auto gs_base = R.read_f32("workspace_entry.g_state_base", {H});
  const auto gm_base = R.read_f32("workspace_entry.g_mix_base", {H});
  const bool ws_pp = per_pass && R.has("workspace_entry.g_state_pass");
  std::vector<float> gs_p, gs_r, gm_p, gm_r;
  int ws_ns = 0;
  if (ws_pp) {
    ws_ns = (int)R.shape("workspace_entry.g_state_pass").at(0);
    gs_p = R.read_f32("workspace_entry.g_state_pass", {ws_ns, H});
    gs_r = R.read_f32("workspace_entry.g_state_rem", {ws_ns, H});
    gm_p = R.read_f32("workspace_entry.g_mix_pass", {ws_ns, H});
    gm_r = R.read_f32("workspace_entry.g_mix_rem", {ws_ns, H});
  }
  st.ws.gs_eff.resize((size_t)n_extra);
  st.ws.gm_eff.resize((size_t)n_extra);
  for (int e = 0; e < n_extra; ++e) {
    const int p_idx = e, rem_idx = (st.T - 1) - (e + 1);
    std::vector<float> gs((size_t)H, 0.f), gm((size_t)H, 0.f);
    if (!st.zero_mode) {
      const int pi = ws_pp ? clamp_slot(p_idx, ws_ns, max_slot) : 0;
      const int ri = ws_pp ? clamp_slot(rem_idx, ws_ns, max_slot) : 0;
      for (int d = 0; d < H; ++d) {
        float sv = gs_base[(size_t)d];
        float mv = gm_base[(size_t)d];
        if (ws_pp) {
          sv += gs_p[(size_t)pi * H + d] + gs_r[(size_t)ri * H + d];
          mv += gm_p[(size_t)pi * H + d] + gm_r[(size_t)ri * H + d];
        }
        gs[(size_t)d] = std::tanh(sv);
        gm[(size_t)d] = mv;
      }
    }
    st.ws.gs_eff[(size_t)e] = dupload(gs, &abytes);
    st.ws.gm_eff[(size_t)e] = dupload(gm, &abytes);
  }

  // 2. CrossPassMixers & Core LoRAs
  st.mixers.resize((size_t)n_core);
  st.core_w.resize((size_t)n_core);
  st.core_p.assign((size_t)n_extra, std::vector<LoopLayerPass>((size_t)n_core));

  for (int i = 0; i < n_core; ++i) {
    const int lid = st.core_start + i;
    const bool is_full = layer_full[(size_t)lid];
    const std::string mpfx = "core_steps." + std::to_string(i) + ".mixer.";
    LoopCrossMixer& M = st.mixers[(size_t)i];
    M.rank = st.mixer_rank;
    M.norm_w = dupload(R.read_f32(mpfx + "norm.weight", {H}), &abytes);
    M.mix_a  = dupload(R.read_f32(mpfx + "mix_a", {st.mixer_rank, H}), &abytes);
    M.mix_b  = dupload(R.read_f32(mpfx + "mix_b", {H, st.mixer_rank}), &abytes);
    const auto g_base = R.read_f32(mpfx + "gamma", {H});
    const auto dk_base = R.read_f32(mpfx + "delta_kappa", {H});
    const bool mx_pp = per_pass && R.has(mpfx + "gamma_pass");
    std::vector<float> gp, gr, dkp, dkr;
    int mx_ns = 0;
    if (mx_pp) {
      mx_ns = (int)R.shape(mpfx + "gamma_pass").at(0);
      gp = R.read_f32(mpfx + "gamma_pass", {mx_ns, H});
      gr = R.read_f32(mpfx + "gamma_rem", {mx_ns, H});
      dkp = R.read_f32(mpfx + "dkappa_pass", {mx_ns, H});
      dkr = R.read_f32(mpfx + "dkappa_rem", {mx_ns, H});
    }
    M.g_eff.resize((size_t)n_extra);
    M.dk_eff.resize((size_t)n_extra);
    for (int e = 0; e < n_extra; ++e) {
      const int p_idx = e, rem_idx = (st.T - 1) - (e + 1);
      std::vector<float> gv((size_t)H, 0.f), dkv((size_t)H, 0.f);
      if (!st.zero_mode) {
        const int pi = mx_pp ? clamp_slot(p_idx, mx_ns, max_slot) : 0;
        const int ri = mx_pp ? clamp_slot(rem_idx, mx_ns, max_slot) : 0;
        for (int d = 0; d < H; ++d) {
          float g = g_base[(size_t)d], dk = dk_base[(size_t)d];
          if (mx_pp) {
            g += gp[(size_t)pi * H + d] + gr[(size_t)ri * H + d];
            dk += dkp[(size_t)pi * H + d] + dkr[(size_t)ri * H + d];
          }
          gv[(size_t)d] = g;
          dkv[(size_t)d] = dk;
        }
      }
      M.g_eff[(size_t)e] = dupload(gv, &abytes);
      M.dk_eff[(size_t)e] = dupload(dkv, &abytes);
    }

    // Core layer LoRA weights (shared across passes e=0..n_extra-1)
    const std::string lpfx = "core_steps." + std::to_string(i) + ".layer.";
    LoopLayerWeights& W = st.core_w[(size_t)i];
    W.full = is_full;
    if (is_full) {
      W.q = load_lora_pair(R, lpfx + "self_attn.q_proj", H, 2 * Q35_NH * Q35_HD, st.lora_rank, &abytes);
      W.k = load_lora_pair(R, lpfx + "self_attn.k_proj", H, Q35_KVH * Q35_HD, st.lora_rank, &abytes);
      W.v = load_lora_pair(R, lpfx + "self_attn.v_proj", H, Q35_KVH * Q35_HD, st.lora_rank, &abytes);
      W.o = load_lora_pair(R, lpfx + "self_attn.o_proj", Q35_NH * Q35_HD, H, st.lora_rank, &abytes);
    } else {
      W.qkv = load_lora_pair(R, lpfx + "linear_attn.in_proj_qkv", H, Q35_CONV, st.lora_rank, &abytes);
      W.b   = load_lora_pair(R, lpfx + "linear_attn.in_proj_b", H, Q35_GV, st.lora_rank, &abytes);
      W.a   = load_lora_pair(R, lpfx + "linear_attn.in_proj_a", H, Q35_GV, st.lora_rank, &abytes);
      W.out = load_lora_pair(R, lpfx + "linear_attn.out_proj", Q35_Z, H, st.lora_rank, &abytes);
    }
    W.up   = load_lora_pair(R, lpfx + "mlp.up_proj", H, F, st.lora_rank, &abytes);
    W.down = load_lora_pair(R, lpfx + "mlp.down_proj", F, H, st.lora_rank, &abytes);

    for (int e = 0; e < n_extra; ++e) {
      const int p_idx = e, rem_idx = (st.T - 1) - (e + 1);
      LoopLayerPass& P = st.core_p[(size_t)e][(size_t)i];
      P.w = &W;
      if (is_full) {
        P.g_q = load_lora_gate(R, lpfx + "self_attn.q_proj", st.lora_rank, lora_scale, per_pass, p_idx, rem_idx, max_slot, st.zero_mode, &abytes);
        P.g_k = load_lora_gate(R, lpfx + "self_attn.k_proj", st.lora_rank, lora_scale, per_pass, p_idx, rem_idx, max_slot, st.zero_mode, &abytes);
        P.g_v = load_lora_gate(R, lpfx + "self_attn.v_proj", st.lora_rank, lora_scale, per_pass, p_idx, rem_idx, max_slot, st.zero_mode, &abytes);
        P.g_o = load_lora_gate(R, lpfx + "self_attn.o_proj", st.lora_rank, lora_scale, per_pass, p_idx, rem_idx, max_slot, st.zero_mode, &abytes);
      } else {
        P.g_qkv = load_lora_gate(R, lpfx + "linear_attn.in_proj_qkv", st.lora_rank, lora_scale, per_pass, p_idx, rem_idx, max_slot, st.zero_mode, &abytes);
        P.g_b   = load_lora_gate(R, lpfx + "linear_attn.in_proj_b", st.lora_rank, lora_scale, per_pass, p_idx, rem_idx, max_slot, st.zero_mode, &abytes);
        P.g_a   = load_lora_gate(R, lpfx + "linear_attn.in_proj_a", st.lora_rank, lora_scale, per_pass, p_idx, rem_idx, max_slot, st.zero_mode, &abytes);
        P.g_out = load_lora_gate(R, lpfx + "linear_attn.out_proj", st.lora_rank, lora_scale, per_pass, p_idx, rem_idx, max_slot, st.zero_mode, &abytes);
      }
      P.g_up   = load_lora_gate(R, lpfx + "mlp.up_proj", st.lora_rank, lora_scale, per_pass, p_idx, rem_idx, max_slot, st.zero_mode, &abytes);
      P.g_down = load_lora_gate(R, lpfx + "mlp.down_proj", st.lora_rank, lora_scale, per_pass, p_idx, rem_idx, max_slot, st.zero_mode, &abytes);
    }
  }

  // 3. Coda LoRAs (first n_coda layers starting at core_end; no per-pass gates)
  st.coda_w.resize((size_t)n_coda);
  st.coda_p.resize((size_t)n_coda);
  for (int c = 0; c < n_coda; ++c) {
    const int lid = st.core_end + c;
    const bool is_full = layer_full[(size_t)lid];
    const std::string cpfx = "coda." + std::to_string(c) + ".";
    LoopLayerWeights& W = st.coda_w[(size_t)c];
    LoopLayerPass& P = st.coda_p[(size_t)c];
    W.full = is_full;
    P.w = &W;
    if (is_full) {
      W.q = load_lora_pair(R, cpfx + "self_attn.q_proj", H, 2 * Q35_NH * Q35_HD, st.lora_rank, &abytes);
      W.k = load_lora_pair(R, cpfx + "self_attn.k_proj", H, Q35_KVH * Q35_HD, st.lora_rank, &abytes);
      W.v = load_lora_pair(R, cpfx + "self_attn.v_proj", H, Q35_KVH * Q35_HD, st.lora_rank, &abytes);
      W.o = load_lora_pair(R, cpfx + "self_attn.o_proj", Q35_NH * Q35_HD, H, st.lora_rank, &abytes);
      P.g_q = load_lora_gate(R, cpfx + "self_attn.q_proj", st.lora_rank, lora_scale, false, -1, -1, -1, st.zero_mode, &abytes);
      P.g_k = load_lora_gate(R, cpfx + "self_attn.k_proj", st.lora_rank, lora_scale, false, -1, -1, -1, st.zero_mode, &abytes);
      P.g_v = load_lora_gate(R, cpfx + "self_attn.v_proj", st.lora_rank, lora_scale, false, -1, -1, -1, st.zero_mode, &abytes);
      P.g_o = load_lora_gate(R, cpfx + "self_attn.o_proj", st.lora_rank, lora_scale, false, -1, -1, -1, st.zero_mode, &abytes);
    } else {
      W.qkv = load_lora_pair(R, cpfx + "linear_attn.in_proj_qkv", H, Q35_CONV, st.lora_rank, &abytes);
      W.b   = load_lora_pair(R, cpfx + "linear_attn.in_proj_b", H, Q35_GV, st.lora_rank, &abytes);
      W.a   = load_lora_pair(R, cpfx + "linear_attn.in_proj_a", H, Q35_GV, st.lora_rank, &abytes);
      W.out = load_lora_pair(R, cpfx + "linear_attn.out_proj", Q35_Z, H, st.lora_rank, &abytes);
      P.g_qkv = load_lora_gate(R, cpfx + "linear_attn.in_proj_qkv", st.lora_rank, lora_scale, false, -1, -1, -1, st.zero_mode, &abytes);
      P.g_b   = load_lora_gate(R, cpfx + "linear_attn.in_proj_b", st.lora_rank, lora_scale, false, -1, -1, -1, st.zero_mode, &abytes);
      P.g_a   = load_lora_gate(R, cpfx + "linear_attn.in_proj_a", st.lora_rank, lora_scale, false, -1, -1, -1, st.zero_mode, &abytes);
      P.g_out = load_lora_gate(R, cpfx + "linear_attn.out_proj", st.lora_rank, lora_scale, false, -1, -1, -1, st.zero_mode, &abytes);
    }
    W.up   = load_lora_pair(R, cpfx + "mlp.up_proj", H, F, st.lora_rank, &abytes);
    W.down = load_lora_pair(R, cpfx + "mlp.down_proj", F, H, st.lora_rank, &abytes);
    P.g_up   = load_lora_gate(R, cpfx + "mlp.up_proj", st.lora_rank, lora_scale, false, -1, -1, -1, st.zero_mode, &abytes);
    P.g_down = load_lora_gate(R, cpfx + "mlp.down_proj", st.lora_rank, lora_scale, false, -1, -1, -1, st.zero_mode, &abytes);
  }

  // 4. Scratch buffers
  const int max_rank = std::max({st.entry_rank, st.mixer_rank, st.lora_rank, 16});
  const int delta_cols = std::max(F, 2 * Q35_NH * Q35_HD + 2 * Q35_KVH * Q35_HD);
  st.anchor    = dalloc_zero<float>((size_t)Pmax * H);
  st.m0        = dalloc_zero<float>((size_t)Pmax * H);
  st.m_prev    = dalloc_zero<float>((size_t)Pmax * H);
  st.m_penult  = dalloc_zero<float>((size_t)Pmax * H);
  st.ws_cat    = dalloc_zero<float>((size_t)Pmax * (2 * H));
  st.ws_scale  = dalloc_zero<float>((size_t)Pmax);
  st.ws_mid    = dalloc_zero<float>((size_t)Pmax * max_rank);
  st.delta_buf = dalloc_zero<float>((size_t)Pmax * delta_cols);
  st.x_act     = dalloc_zero<uint16_t>((size_t)Pmax * std::max(F, std::max(Q35_Z, Q35_NH * Q35_HD)));
  st.d_think_state    = dalloc_zero<int32_t>(1);
  st.d_row_think_mask = dalloc_zero<int32_t>((size_t)Pmax);

  st.on = true;
  if (out_adapter_bytes) *out_adapter_bytes = abytes;
}

void launch_loop_workspace_entry(const float* anchor, const float* s_prev, const LoopWorkspaceEntry& ws,
                                 int pass_e, float* h_out, float* ws_cat, float* ws_scale, float* ws_mid,
                                 int M, cudaStream_t st) {
  loop_ws_prep_kernel<<<dim3(M), dim3(512), 0, st>>>(anchor, s_prev, ws.norm_s_w, ws.norm_a_w, ws_cat, ws_scale);
  loop_f32_stageA_kernel<<<dim3(ws.rank, M), dim3(256), 0, st>>>(ws_cat, ws.entry_a, ws_mid, 2 * Q35_H, ws.rank);
  loop_ws_fin_kernel<<<dim3((Q35_H + 255) / 256, M), dim3(256), (size_t)ws.rank * sizeof(float), st>>>(
      anchor, ws_cat, ws_scale, ws_mid, ws.entry_b, ws.gs_eff[(size_t)pass_e], ws.gm_eff[(size_t)pass_e], h_out, ws.rank);
}

void launch_loop_cross_mixer(float* h_inout, const float* m_prev, const LoopCrossMixer& mx, int pass_e,
                             float* ws_u, float* ws_mid, int M, cudaStream_t st) {
  loop_mx_norm_kernel<<<dim3(M), dim3(512), 0, st>>>(m_prev, mx.norm_w, ws_u);
  loop_f32_stageA_kernel<<<dim3(mx.rank, M), dim3(256), 0, st>>>(ws_u, mx.mix_a, ws_mid, Q35_H, mx.rank);
  loop_mx_fin_kernel<<<dim3((Q35_H + 255) / 256, M), dim3(256), (size_t)mx.rank * sizeof(float), st>>>(
      h_inout, ws_mid, mx.mix_b, mx.g_eff[(size_t)pass_e], mx.dk_eff[(size_t)pass_e], mx.rank);
}

void launch_loop_think_mask(const int32_t* d_toks, const uint8_t* d_wk, int M, int pass_nc,
                            int start_id, int end_id, int32_t* d_think_state, int32_t* d_row_mask,
                            cudaStream_t st) {
  if (M <= 0 || !d_think_state || !d_row_mask) return;
  loop_think_mask_kernel<<<dim3(1), dim3(32), 0, st>>>(
      d_toks, d_wk, M, pass_nc, start_id, end_id, d_think_state, d_row_mask);
}

void launch_loop_think_commit(const int32_t* d_row_mask, int last_idx, int32_t* d_think_state,
                              cudaStream_t st) {
  if (!d_row_mask || !d_think_state || last_idx < 0) return;
  loop_think_commit_kernel<<<dim3(1), dim3(32), 0, st>>>(d_row_mask, last_idx, d_think_state);
}

void launch_loop_cd_hidden(float* h_inout, const float* m_ref, float omega, int rms_match,
                           const int32_t* row_mask, int M, cudaStream_t st) {
  if (omega == 0.f) return;
  loop_cd_kernel<<<dim3(M), dim3(512), 0, st>>>(h_inout, m_ref, omega, rms_match, row_mask);
}

template <int MODE>
static void launch_loop_lora_impl(const uint16_t* x_bf16, const float* xsm_S, float eps,
                                  const LoopLoraPair& lp, const float* gate_f32,
                                  float* mid_f32, void* out_ptr, int out_stride, int col0,
                                  int M, cudaStream_t st) {
  if (!lp.a || !lp.b || !gate_f32 || lp.rank <= 0 || M <= 0) return;
  loop_lora_stageA_kernel<<<dim3(lp.rank, M), dim3(256), 0, st>>>(
      x_bf16, xsm_S, eps, lp.a, gate_f32, mid_f32, lp.in_dim, lp.rank);
  if (lp.rank == 16) {
    loop_lora_stageB_r16_kernel<MODE><<<dim3((lp.out_dim + 255) / 256, (M + 15) / 16), dim3(256), 0, st>>>(
        mid_f32, lp.b, out_ptr, lp.out_dim, out_stride, col0, M);
  } else {
    loop_lora_stageB_gen_kernel<MODE><<<dim3((lp.out_dim + 255) / 256, M), dim3(256), (size_t)lp.rank * sizeof(float), st>>>(
        mid_f32, lp.b, out_ptr, lp.out_dim, out_stride, col0, lp.rank);
  }
}

void launch_loop_lora_write_f32(const uint16_t* x_bf16, const float* xsm_S, float eps,
                                const LoopLoraPair& lp, const float* gate_f32,
                                float* mid_f32, float* out_f32, int M, cudaStream_t st) {
  launch_loop_lora_impl<0>(x_bf16, xsm_S, eps, lp, gate_f32, mid_f32, out_f32, lp.out_dim, 0, M, st);
}

void launch_loop_lora_add_bf16(const uint16_t* x_bf16, const float* xsm_S, float eps,
                               const LoopLoraPair& lp, const float* gate_f32,
                               float* mid_f32, uint16_t* out_bf16, int out_stride, int col0,
                               int M, cudaStream_t st) {
  launch_loop_lora_impl<1>(x_bf16, xsm_S, eps, lp, gate_f32, mid_f32, out_bf16, out_stride, col0, M, st);
}

void launch_loop_lora_add_f32(const uint16_t* x_bf16, const float* xsm_S, float eps,
                              const LoopLoraPair& lp, const float* gate_f32,
                              float* mid_f32, float* out_f32, int out_stride, int col0,
                              int M, cudaStream_t st) {
  launch_loop_lora_impl<2>(x_bf16, xsm_S, eps, lp, gate_f32, mid_f32, out_f32, out_stride, col0, M, st);
}

}  // namespace yskn
