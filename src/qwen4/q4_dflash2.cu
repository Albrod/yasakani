// SPDX-License-Identifier: Apache-2.0
// YASAKANI Qwen4-35B-A3B External DFlash2 Block Drafter — Ultra-Fast Fused RTX 5090 Engine
// - Fully fused activation prep (RMSNorm/gconv/attn_comb/SwiGLU -> direct Q8_32 & BF16 output)
// - BF16 path : Native Tensor Core `mma.sync.aligned.m16n8k16` with 128-bit `LDG.128` loads
// - Q8_32 path: Pre-quantized L1/SMEM `__dp4a` A8xW8 + fused 32-wide SwiGLU quant
// - Attention : 2-Pass Split-K Sliding-Window Causal GQA (16Q:2KV, HD=128, W=2048)
// - Head      : Fused LM Head + Per-CTA Top-16 -> Global Merge + CandidateSelector Walk
// 100% CUDA Graph compatible; target < 0.65 ms per 8-token draft block on RTX 5090.

#include "q4_dflash2.hpp"
#include "q4_quant_dev.cuh"
#include "q4_dense_turbo.cuh"
#include <cuda_fp4.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <unordered_map>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace yskn_q4 {
namespace {

constexpr int DT_BF16 = 1;
constexpr int DT_Q8_32 = 2;
constexpr int DT_NVFP4 = 3;
constexpr int DT_LNORD_K8 = 9;
constexpr int DT_LNORD_ROW = 10;

constexpr int DFL_H = Q4DFlash2::kH;              // 2048
constexpr int DFL_NH = Q4DFlash2::kNH;            // 16
constexpr int DFL_NKV = Q4DFlash2::kNKV;          // 2
constexpr int DFL_HD = Q4DFlash2::kHD;            // 128
constexpr int DFL_WIN = Q4DFlash2::kWin;          // 2048
constexpr int DFL_B = Q4DFlash2::kBlockSize;      // 8
constexpr int DFL_J = Q4DFlash2::kNumDraft;       // 7
constexpr int DFL_GRP = Q4DFlash2::kConvGroups;   // 128
constexpr int DFL_DYN = Q4DFlash2::kConvDyn;      // 512
constexpr int DFL_RANK = Q4DFlash2::kSelRank;     // 256
constexpr int DFL_TOPK = Q4DFlash2::kSelTopK;     // 16
constexpr int DFL_QKV = DFL_NH * DFL_HD + 2 * DFL_NKV * DFL_HD;  // 2560
constexpr int DFL_KV = 2 * DFL_NKV * DFL_HD;                     // 512

constexpr int DFL_DCTX = 32;
constexpr int DFL_DSPLIT = DFL_DCTX + 1;  // 33
constexpr int DFL_DPART = 132;            // [mx, l, pad, pad, o[128]]
constexpr int DFL_CHMAX = (DFL_WIN - 1 + DFL_DCTX - 1) / DFL_DCTX;  // 64
constexpr int LMH_GROUPS = Q4DFlash2::kLmHeadGroups;  // 1020 (170 SMs x 6 exact)
constexpr int LMH_MAX_CNT = 256;          // ceil(248320 / 1020) = 244 <= 256

__constant__ float c_rope_inv[DFL_HD / 2];

static void cuda_chk(cudaError_t e, const char* where) {
  if (e != cudaSuccess) {
    throw std::runtime_error(std::string(where) + ": " + cudaGetErrorString(e));
  }
}

// ---------------------------------------------------------------------------
// Cross-platform mmap reader for YQD2 `.yskn`
// ---------------------------------------------------------------------------
struct MmapYqd2 {
  const uint8_t* base = nullptr;
  size_t size = 0;
#ifdef _WIN32
  HANDLE hFile = INVALID_HANDLE_VALUE;
  HANDLE hMap = nullptr;
#else
  int fd = -1;
#endif
  ~MmapYqd2() { close(); }

  void open(const std::string& path) {
    close();
#ifdef _WIN32
    hFile = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                        FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (hFile == INVALID_HANDLE_VALUE) throw std::runtime_error("Q4DFlash2: cannot open " + path);
    LARGE_INTEGER li{};
    if (!GetFileSizeEx(hFile, &li) || li.QuadPart <= 0) {
      close();
      throw std::runtime_error("Q4DFlash2: empty file " + path);
    }
    size = static_cast<size_t>(li.QuadPart);
    hMap = CreateFileMappingA(hFile, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!hMap) {
      close();
      throw std::runtime_error("Q4DFlash2: CreateFileMapping failed " + path);
    }
    base = static_cast<const uint8_t*>(MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, 0));
    if (!base) {
      close();
      throw std::runtime_error("Q4DFlash2: MapViewOfFile failed " + path);
    }
#else
    fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("Q4DFlash2: cannot open " + path);
    struct stat st{};
    fstat(fd, &st);
    size = static_cast<size_t>(st.st_size);
    void* p = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (p == MAP_FAILED) {
      close();
      throw std::runtime_error("Q4DFlash2: mmap failed " + path);
    }
    base = static_cast<const uint8_t*>(p);
#endif
  }

  void close() noexcept {
#ifdef _WIN32
    if (base) { UnmapViewOfFile(base); base = nullptr; }
    if (hMap) { CloseHandle(hMap); hMap = nullptr; }
    if (hFile != INVALID_HANDLE_VALUE) { CloseHandle(hFile); hFile = INVALID_HANDLE_VALUE; }
#else
    if (base) { munmap(const_cast<uint8_t*>(base), size); base = nullptr; }
    if (fd >= 0) { ::close(fd); fd = -1; }
#endif
    size = 0;
  }
};

struct Yqd2Entry {
  int dtype = DT_BF16;
  std::vector<int> shape;
  uint64_t offset = 0;
  uint64_t bytes = 0;
  uint64_t scale_offset = 0;
  uint64_t scale_bytes = 0;
};

// ---------------------------------------------------------------------------
// Device helpers
// ---------------------------------------------------------------------------
__device__ __forceinline__ float neg_inf() {
  return __uint_as_float(0xFF800000u);
}

__device__ __forceinline__ float bf2f(uint16_t u) {
  return __uint_as_float(static_cast<uint32_t>(u) << 16);
}

__device__ __forceinline__ uint16_t f2bf(float f) {
  return __bfloat16_as_ushort(__float2bfloat16_rn(f));
}

__device__ __forceinline__ float warp_sum(float v) {
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__device__ __forceinline__ float warp_max(float v) {
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}

// ---------------------------------------------------------------------------
// Control & Tap Capture Kernels
// ---------------------------------------------------------------------------
__global__ void k_set_int(int32_t* dst, int32_t v) {
  if (threadIdx.x == 0) *dst = v;
}

__global__ void k_set_two_ints(int32_t* d0, int32_t v0, int32_t* d1, int32_t v1) {
  if (threadIdx.x == 0) {
    *d0 = v0;
    *d1 = v1;
  }
}

__global__ void __launch_bounds__(256) k_dfl_capture_tap4(
    const float* __restrict__ h4, float* __restrict__ tap_buf, int slot, int row_off, int T) {
  const int t = blockIdx.y;
  const int c = blockIdx.x * 256 + threadIdx.x;
  if (t >= T || c >= DFL_H) return;
  const float* src = h4 + static_cast<size_t>(t) * (4 * DFL_H);
  const float mean = 0.25f * ((src[0 * DFL_H + c] + src[1 * DFL_H + c]) +
                              (src[2 * DFL_H + c] + src[3 * DFL_H + c]));
  tap_buf[static_cast<size_t>(row_off + t) * (5 * DFL_H) + static_cast<size_t>(slot) * DFL_H + c] = mean;
}

__global__ void __launch_bounds__(256) k_dfl_capture_tap1(
    const float* __restrict__ h1, float* __restrict__ tap_buf, int slot, int row_off, int T) {
  const int t = blockIdx.y;
  const int c = blockIdx.x * 256 + threadIdx.x;
  if (t >= T || c >= DFL_H) return;
  tap_buf[static_cast<size_t>(row_off + t) * (5 * DFL_H) + static_cast<size_t>(slot) * DFL_H + c] =
      h1[static_cast<size_t>(t) * DFL_H + c];
}

__global__ void __launch_bounds__(256) k_dfl_f32_to_bf16_pad8(
    const float* __restrict__ x, uint16_t* __restrict__ x_bf16, int mc, int K) {
  const int m = blockIdx.y;
  const int c4 = blockIdx.x * 256 + threadIdx.x;
  const int col = c4 * 4;
  if (col >= K) return;
  uint2 out = make_uint2(0u, 0u);
  if (m < mc) {
    const float4 v = *reinterpret_cast<const float4*>(x + static_cast<size_t>(m) * K + col);
    out.x = static_cast<uint32_t>(f2bf(v.x)) | (static_cast<uint32_t>(f2bf(v.y)) << 16);
    out.y = static_cast<uint32_t>(f2bf(v.z)) | (static_cast<uint32_t>(f2bf(v.w)) << 16);
  }
  *reinterpret_cast<uint2*>(x_bf16 + static_cast<size_t>(m) * K + col) = out;
}

__global__ void __launch_bounds__(128) k_dfl_quant_x_q8(
    const float* __restrict__ x, int8_t* __restrict__ qx, float* __restrict__ xs, int K) {
  const int m = blockIdx.y;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int blk = blockIdx.x * 4 + warp;
  const int nblks = K >> 5;
  if (blk >= nblks) return;
  const size_t idx = static_cast<size_t>(m) * K + static_cast<size_t>(blk) * 32 + lane;
  const float v = x[idx];
  const float amax = warp_max(fabsf(v));
  const float sc = amax * (1.0f / 127.0f);
  const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
  qx[idx] = static_cast<int8_t>(__float2int_rn(v * inv));
  if (lane == 0) xs[static_cast<size_t>(m) * nblks + blk] = sc;
}

// ---------------------------------------------------------------------------
// Fused Producers (eliminate 35+ intermediate kernel launches & HBM round-trips!)
// ---------------------------------------------------------------------------

// 1) Fused Block ID + Embed + Layer-0 Input RMSNorm + Activation Prep (BF16 / Q8_32)
// Grid: dim3(8), Block: 256 (8 warps x 8 blocks of 32 = 2048!)
__global__ void __launch_bounds__(256) k_dfl_embed_ln0_prep(
    DFlashWeight embed, const int32_t* __restrict__ d_prev_tok, int32_t mask_id,
    const uint16_t* __restrict__ ln0, float eps,
    float* __restrict__ h_out, float* __restrict__ x1_out,
    uint16_t* __restrict__ x_bf16, int8_t* __restrict__ qx, float* __restrict__ xs) {
  __shared__ float s_w[8];
  __shared__ float s_emb[DFL_H];
  const int m = blockIdx.x;  // 0..7
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int32_t tok = (m == 0) ? *d_prev_tok : mask_id;

  if (embed.dtype == DT_LNORD_ROW) {
    // Warps 0..3 decode the 4 H512 blocks of row `tok` into s_emb[2048]
    const int K_bits = embed.lnord_k;
    const float row_sc = __half2float(__ushort_as_half(__ldg(static_cast<const uint16_t*>(embed.scale) + tok)));
    if (warp < 4 && lane < 2) {
      const int wps = 4 * K_bits;
      const int ks = 2 * warp + lane;
      const uint32_t* seqp = static_cast<const uint32_t*>(embed.data) + (static_cast<size_t>(tok) * 8 + ks) * wps;
      unsigned st = 0u;
      const unsigned kmask = (1u << K_bits) - 1u;
      for (int j = 0; j < 128; ++j) {
        const int bit = j * K_bits;
        const int wi = bit >> 5;
        const int sh = bit & 31;
        unsigned sym = seqp[wi] >> sh;
        if (sh + K_bits > 32) sym |= seqp[wi + 1] << (32 - sh);
        sym &= kmask;
        st = ((st >> K_bits) | (sym << (12 - K_bits))) & 0xFFFu;
        const uint16_t h0 = __ldg(embed.lut_f16 + st * 2 + 0);
        const uint16_t h1 = __ldg(embed.lut_f16 + st * 2 + 1);
        s_emb[warp * 512 + lane * 256 + 2 * j + 0] = __half2float(__ushort_as_half(h0)) * row_sc;
        s_emb[warp * 512 + lane * 256 + 2 * j + 1] = __half2float(__ushort_as_half(h1)) * row_sc;
      }
    }
    __syncthreads();
    if (warp < 4) {
      float v[16];
      #pragma unroll
      for (int i = 0; i < 16; ++i) v[i] = s_emb[warp * 512 + lane + 32 * i];
      #pragma unroll
      for (int h = 1; h < 32; h <<= 1) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
          const float q = __shfl_xor_sync(0xffffffffu, v[i], h);
          v[i] = (lane & h) ? __fsub_rn(q, v[i]) : __fadd_rn(v[i], q);
        }
      }
      #pragma unroll
      for (int k = 1; k < 16; k <<= 1) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
          if (!(i & k)) {
            const float a = v[i], b = v[i | k];
            v[i] = __fadd_rn(a, b);
            v[i | k] = __fsub_rn(a, b);
          }
        }
      }
      const int8_t* sp = embed.sg_in + warp * 512;
      #pragma unroll
      for (int i = 0; i < 16; ++i) {
        s_emb[warp * 512 + lane + 32 * i] =
            __fmul_rn(__fmul_rn(v[i], 0.044194173824159216f), static_cast<float>(__ldg(sp + lane + 32 * i)));
      }
    }
    __syncthreads();
  }

  float hv[8];
  float sq = 0.0f;
  #pragma unroll
  for (int b = 0; b < 8; ++b) {
    const int blk = warp * 8 + b;
    const int c = blk * 32 + lane;
    float v;
    if (embed.dtype == DT_LNORD_ROW) {
      v = s_emb[c];
    } else if (embed.dtype == DT_BF16) {
      v = bf2f(static_cast<const uint16_t*>(embed.data)[static_cast<size_t>(tok) * DFL_H + c]);
    } else {
      const float sc = __half2float(static_cast<const __half*>(embed.scale)[static_cast<size_t>(tok) * 64 + blk]);
      v = static_cast<float>(static_cast<const int8_t*>(embed.data)[static_cast<size_t>(tok) * DFL_H + c]) * sc;
    }
    hv[b] = v;
    h_out[static_cast<size_t>(m) * DFL_H + c] = v;
    sq = fmaf(v, v, sq);
  }
  sq = warp_sum(sq);
  if (lane == 0) s_w[warp] = sq;
  __syncthreads();
  float tot = 0.0f;
  #pragma unroll
  for (int k = 0; k < 8; ++k) tot += s_w[k];
  const float r = rsqrtf(tot * (1.0f / static_cast<float>(DFL_H)) + eps);

  #pragma unroll
  for (int b = 0; b < 8; ++b) {
    const int blk = warp * 8 + b;
    const int c = blk * 32 + lane;
    const float xn = hv[b] * r * bf2f(ln0[c]);
    x1_out[static_cast<size_t>(m) * DFL_H + c] = xn;
    if (x_bf16) x_bf16[static_cast<size_t>(m) * DFL_H + c] = f2bf(xn);
    if (qx) {
      const float amax = warp_max(fabsf(xn));
      const float sc = amax * (1.0f / 127.0f);
      const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
      qx[static_cast<size_t>(m) * DFL_H + c] = static_cast<int8_t>(__float2int_rn(xn * inv));
      if (lane == 0) xs[static_cast<size_t>(m) * 64 + blk] = sc;
    }
  }
}

// 2) Fused RMSNorm(2048) + Prep (used in commit_kv for ctx_h -> kv_slice!)
__global__ void __launch_bounds__(256) k_dfl_rmsnorm2048_prep(
    const float* __restrict__ x, const uint16_t* __restrict__ w, float eps, int mc,
    float* __restrict__ y_out, uint16_t* __restrict__ x_bf16,
    int8_t* __restrict__ qx, float* __restrict__ xs) {
  __shared__ float s_w[8];
  const int m = blockIdx.x;  // 0..7 (pad BF16 rows >= mc with 0!)
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  if (m >= mc) {
    if (x_bf16) {
      #pragma unroll
      for (int b = 0; b < 8; ++b) {
        const int c = (warp * 8 + b) * 32 + lane;
        x_bf16[static_cast<size_t>(m) * DFL_H + c] = 0;
      }
    }
    return;
  }

  float vx[8];
  float sq = 0.0f;
  #pragma unroll
  for (int b = 0; b < 8; ++b) {
    const int c = (warp * 8 + b) * 32 + lane;
    const float v = x[static_cast<size_t>(m) * DFL_H + c];
    vx[b] = v;
    sq = fmaf(v, v, sq);
  }
  sq = warp_sum(sq);
  if (lane == 0) s_w[warp] = sq;
  __syncthreads();
  float tot = 0.0f;
  #pragma unroll
  for (int k = 0; k < 8; ++k) tot += s_w[k];
  const float r = rsqrtf(tot * (1.0f / static_cast<float>(DFL_H)) + eps);

  #pragma unroll
  for (int b = 0; b < 8; ++b) {
    const int blk = warp * 8 + b;
    const int c = blk * 32 + lane;
    const float y = vx[b] * r * bf2f(w[c]);
    if (y_out) y_out[static_cast<size_t>(m) * DFL_H + c] = y;
    if (x_bf16) x_bf16[static_cast<size_t>(m) * DFL_H + c] = f2bf(y);
    if (qx) {
      const float amax = warp_max(fabsf(y));
      const float sc = amax * (1.0f / 127.0f);
      const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
      qx[static_cast<size_t>(m) * DFL_H + c] = static_cast<int8_t>(__float2int_rn(y * inv));
      if (lane == 0) xs[static_cast<size_t>(m) * 64 + blk] = sc;
    }
  }
}

// 3) Fused Grouped Dynamic Conv (prepare) + Direct Q8_32 / BF16 Prep (ZERO d_xin_ traffic!)
// Grid: dim3(8, 8), Block: 256 (8 warps = 8 Q8_32 blocks of 32!)
__global__ void __launch_bounds__(256) k_dfl_gconv_in_prep(
    const float* __restrict__ x, const float* __restrict__ dyn, const uint16_t* __restrict__ base,
    uint16_t* __restrict__ x_bf16, int8_t* __restrict__ qx, float* __restrict__ xs) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int blk = blockIdx.x * 8 + warp;  // 0..63
  const int c = blk * 32 + lane;          // 0..2047
  const int m = blockIdx.y;               // 0..7
  const int g = c >> 4;
  const float* dm = dyn + static_cast<size_t>(m) * DFL_DYN;
  float v = (bf2f(base[c]) + dm[g]) * x[static_cast<size_t>(m) * DFL_H + c];
  if (m > 0) {
    v += (bf2f(base[DFL_H + c]) + dm[DFL_GRP + g]) * x[static_cast<size_t>(m - 1) * DFL_H + c];
  }
  if (x_bf16) x_bf16[static_cast<size_t>(m) * DFL_H + c] = f2bf(v);
  if (qx) {
    const float amax = warp_max(fabsf(v));
    const float sc = amax * (1.0f / 127.0f);
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    qx[static_cast<size_t>(m) * DFL_H + c] = static_cast<int8_t>(__float2int_rn(v * inv));
    if (lane == 0) xs[static_cast<size_t>(m) * 64 + blk] = sc;
  }
}

// 4) Fused Grouped Dynamic Conv (finish) + Residual Add + Next RMSNorm + Activation Prep!
// Replaces 3 kernels (gconv_out_res + rmsnorm2048 + quant/bf16_prep) in ONE launch!
// When `is_final == 1` (after Layer 4 MLP):
//   - updates h[0..7]
//   - norms rows 1..7 with `final_norm` -> writes `hf_out[0..6]`, `qx/xs[0..6]` (if q8), `x_bf16[0..6]` + zero row 7!
__global__ void __launch_bounds__(256) k_dfl_gconv_res_rmsnorm_prep(
    const float* __restrict__ y, const float* __restrict__ dyn, const uint16_t* __restrict__ base,
    float* __restrict__ h, const uint16_t* __restrict__ next_ln, float eps, int is_final,
    float* __restrict__ x_out, uint16_t* __restrict__ x_bf16,
    int8_t* __restrict__ qx, float* __restrict__ xs) {
  __shared__ float s_w[8];
  const int m = blockIdx.x;  // 0..7
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const float* dm = dyn + static_cast<size_t>(m) * DFL_DYN + 2 * DFL_GRP;  // side = 1
  const uint16_t* b1 = base + 2 * DFL_H;                                   // side = 1

  float hv[8];
  float sq = 0.0f;
  #pragma unroll
  for (int b = 0; b < 8; ++b) {
    const int blk = warp * 8 + b;
    const int c = blk * 32 + lane;
    const int g = c >> 4;
    float v = (bf2f(b1[c]) + dm[g]) * y[static_cast<size_t>(m) * DFL_H + c];
    if (m > 0) {
      v += (bf2f(b1[DFL_H + c]) + dm[DFL_GRP + g]) * y[static_cast<size_t>(m - 1) * DFL_H + c];
    }
    const float nh = h[static_cast<size_t>(m) * DFL_H + c] + v;
    h[static_cast<size_t>(m) * DFL_H + c] = nh;
    hv[b] = nh;
    sq = fmaf(nh, nh, sq);
  }

  if (is_final && m == 0) {
    // Zero row 7 of x_bf16 for 7-row MMA lm_head & sel_hp!
    if (x_bf16) {
      #pragma unroll
      for (int b = 0; b < 8; ++b) {
        const int c = (warp * 8 + b) * 32 + lane;
        x_bf16[static_cast<size_t>(7) * DFL_H + c] = 0;
      }
    }
    return;
  }

  sq = warp_sum(sq);
  if (lane == 0) s_w[warp] = sq;
  __syncthreads();
  float tot = 0.0f;
  #pragma unroll
  for (int k = 0; k < 8; ++k) tot += s_w[k];
  const float r = rsqrtf(tot * (1.0f / static_cast<float>(DFL_H)) + eps);

  const int out_m = is_final ? (m - 1) : m;
  #pragma unroll
  for (int b = 0; b < 8; ++b) {
    const int blk = warp * 8 + b;
    const int c = blk * 32 + lane;
    const float xn = hv[b] * r * bf2f(next_ln[c]);
    if (x_out) x_out[static_cast<size_t>(out_m) * DFL_H + c] = xn;
    if (x_bf16) x_bf16[static_cast<size_t>(out_m) * DFL_H + c] = f2bf(xn);
    if (qx) {
      const float amax = warp_max(fabsf(xn));
      const float sc = amax * (1.0f / 127.0f);
      const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
      qx[static_cast<size_t>(out_m) * DFL_H + c] = static_cast<int8_t>(__float2int_rn(xn * inv));
      if (lane == 0) xs[static_cast<size_t>(out_m) * 64 + blk] = sc;
    }
  }
}

// ---------------------------------------------------------------------------
// 1) BF16 Tensor Core Linear (`mma.sync.aligned.m16n8k16`) — Zero-SHFL LDG.32!
// ---------------------------------------------------------------------------
template <int WPR>
__global__ void __launch_bounds__(256) k_dfl_mma_bf16(
    const uint16_t* __restrict__ W, const uint16_t* __restrict__ X_bf16,
    float* __restrict__ Y, int M, int N, int K) {
  constexpr int GPG = 8 / WPR;
  __shared__ float s_red[GPG][WPR][32][4];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_loc = warp / WPR;
  const int w_loc = warp % WPR;
  const int row0 = (blockIdx.x * GPG + g_loc) * 16;

  const int groupID = lane >> 2;
  const int tid4 = lane & 3;
  const int r0 = row0 + groupID;
  const int r1 = row0 + groupID + 8;

  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
  const uint32_t* wp0 = reinterpret_cast<const uint32_t*>(W + static_cast<size_t>(r0) * K);
  const uint32_t* wp1 = reinterpret_cast<const uint32_t*>(W + static_cast<size_t>(r1) * K);
  const uint32_t* xp = reinterpret_cast<const uint32_t*>(X_bf16 + static_cast<size_t>(groupID) * K);
  const int k2_end = K >> 1;

  #pragma unroll 4
  for (int k2 = w_loc * 8; k2 < k2_end; k2 += WPR * 8) {
    const uint32_t a0 = (r0 < N) ? __ldcs(wp0 + k2 + tid4) : 0u;
    const uint32_t a2 = (r0 < N) ? __ldcs(wp0 + k2 + 4 + tid4) : 0u;
    const uint32_t a1 = (r1 < N) ? __ldcs(wp1 + k2 + tid4) : 0u;
    const uint32_t a3 = (r1 < N) ? __ldcs(wp1 + k2 + 4 + tid4) : 0u;
    const uint32_t b0 = __ldg(xp + k2 + tid4);
    const uint32_t b1 = __ldg(xp + k2 + 4 + tid4);
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  }

  s_red[g_loc][w_loc][lane][0] = d0;
  s_red[g_loc][w_loc][lane][1] = d1;
  s_red[g_loc][w_loc][lane][2] = d2;
  s_red[g_loc][w_loc][lane][3] = d3;
  __syncthreads();
  if (w_loc != 0) return;

  d0 = d1 = d2 = d3 = 0.0f;
  #pragma unroll
  for (int k = 0; k < WPR; ++k) {
    d0 += s_red[g_loc][k][lane][0];
    d1 += s_red[g_loc][k][lane][1];
    d2 += s_red[g_loc][k][lane][2];
    d3 += s_red[g_loc][k][lane][3];
  }

  const int c0 = 2 * tid4;
  const int c1 = 2 * tid4 + 1;
  if (r0 < N) {
    if (c0 < M) Y[static_cast<size_t>(c0) * N + r0] = d0;
    if (c1 < M) Y[static_cast<size_t>(c1) * N + r0] = d1;
  }
  if (r1 < N) {
    if (c0 < M) Y[static_cast<size_t>(c0) * N + r1] = d2;
    if (c1 < M) Y[static_cast<size_t>(c1) * N + r1] = d3;
  }
}

// Fused BF16 Tensor Core gate_up + SiLU*mul -> directly writes BF16 `act_bf16[8, 6144]`!
__global__ void __launch_bounds__(256) k_dfl_gate_up_swiglu_mma_bf16(
    const uint16_t* __restrict__ Wgu, const uint16_t* __restrict__ X_bf16,
    uint16_t* __restrict__ act_bf16, int I_dim, int K) {
  constexpr int WPR = 4;
  constexpr int GPG = 2;
  __shared__ float s_red[GPG][WPR][32][4];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_loc = warp / WPR;
  const int w_loc = warp % WPR;
  const int row0 = (blockIdx.x * GPG + g_loc) * 16;

  const int groupID = lane >> 2;
  const int tid4 = lane & 3;
  const int r0 = row0 + groupID;
  const int r1 = row0 + groupID + 8;
  const int N2 = 2 * I_dim;

  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
  const uint32_t* wp0 = reinterpret_cast<const uint32_t*>(Wgu + static_cast<size_t>(r0) * K);
  const uint32_t* wp1 = reinterpret_cast<const uint32_t*>(Wgu + static_cast<size_t>(r1) * K);
  const uint32_t* xp = reinterpret_cast<const uint32_t*>(X_bf16 + static_cast<size_t>(groupID) * K);
  const int k2_end = K >> 1;

  #pragma unroll 4
  for (int k2 = w_loc * 8; k2 < k2_end; k2 += WPR * 8) {
    const uint32_t a0 = (r0 < N2) ? __ldcs(wp0 + k2 + tid4) : 0u;
    const uint32_t a2 = (r0 < N2) ? __ldcs(wp0 + k2 + 4 + tid4) : 0u;
    const uint32_t a1 = (r1 < N2) ? __ldcs(wp1 + k2 + tid4) : 0u;
    const uint32_t a3 = (r1 < N2) ? __ldcs(wp1 + k2 + 4 + tid4) : 0u;
    const uint32_t b0 = __ldg(xp + k2 + tid4);
    const uint32_t b1 = __ldg(xp + k2 + 4 + tid4);
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  }

  s_red[g_loc][w_loc][lane][0] = d0;
  s_red[g_loc][w_loc][lane][1] = d1;
  s_red[g_loc][w_loc][lane][2] = d2;
  s_red[g_loc][w_loc][lane][3] = d3;
  __syncthreads();
  if (w_loc != 0) return;

  d0 = d1 = d2 = d3 = 0.0f;
  #pragma unroll
  for (int k = 0; k < WPR; ++k) {
    d0 += s_red[g_loc][k][lane][0];
    d1 += s_red[g_loc][k][lane][1];
    d2 += s_red[g_loc][k][lane][2];
    d3 += s_red[g_loc][k][lane][3];
  }

  const float u0 = __shfl_xor_sync(0xffffffffu, d0, 4);
  const float u1 = __shfl_xor_sync(0xffffffffu, d1, 4);
  const float u2 = __shfl_xor_sync(0xffffffffu, d2, 4);
  const float u3 = __shfl_xor_sync(0xffffffffu, d3, 4);

  if ((groupID & 1) == 0) {
    const int j0 = r0 >> 1;
    const int j1 = r1 >> 1;
    const int c0 = 2 * tid4;
    const int c1 = 2 * tid4 + 1;
    if (j0 < I_dim) {
      act_bf16[static_cast<size_t>(c0) * I_dim + j0] = f2bf((d0 / (1.0f + __expf(-d0))) * u0);
      act_bf16[static_cast<size_t>(c1) * I_dim + j0] = f2bf((d1 / (1.0f + __expf(-d1))) * u1);
    }
    if (j1 < I_dim) {
      act_bf16[static_cast<size_t>(c0) * I_dim + j1] = f2bf((d2 / (1.0f + __expf(-d2))) * u2);
      act_bf16[static_cast<size_t>(c1) * I_dim + j1] = f2bf((d3 / (1.0f + __expf(-d3))) * u3);
    }
  }
}

// ---------------------------------------------------------------------------
// 2) Q8_32 Pre-Quantized Zero-SMEM L1-Pinned Multi-Way Prefetched __dp4a Kernels!
// ---------------------------------------------------------------------------
template <int MC, int WPR>
__global__ void __launch_bounds__(256) k_dfl_lin_q8_fast(
    const int8_t* __restrict__ Wq, const __half* __restrict__ Ws,
    const int8_t* __restrict__ qx, const float* __restrict__ xs,
    float* __restrict__ Y, int N, int K) {
  constexpr int RPC = 8 / WPR;
  __shared__ float s_red[RPC][WPR][MC];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int r_loc = warp / WPR;
  const int w_loc = warp % WPR;
  const int row = blockIdx.x * RPC + r_loc;
  const int nblks = K >> 5;
  const int k16 = K >> 4;

  float acc[MC];
  #pragma unroll
  for (int m = 0; m < MC; ++m) acc[m] = 0.0f;

  if (row < N) {
    const int4* wp = reinterpret_cast<const int4*>(Wq + static_cast<size_t>(row) * K);
    const __half* sp = Ws + static_cast<size_t>(row) * nblks;
    if (K == 2048 && WPR == 2) {
      // Exact 2-way prefetch for qkv & o_proj (k16=128, WPR*32=64 -> 2 chunks/warp)
      int4 wv[2];
      float wsc[2];
      #pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int idx = (it * 2 + w_loc) * 32 + lane;
        wv[it] = __ldcs(wp + idx);
        wsc[it] = __half2float(__ldg(sp + (idx >> 1)));
      }
      #pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int idx = (it * 2 + w_loc) * 32 + lane;
        const int blk = idx >> 1;
        #pragma unroll
        for (int m = 0; m < MC; ++m) {
          const int4 xv = __ldg(reinterpret_cast<const int4*>(qx + static_cast<size_t>(m) * K) + idx);
          int32_t d = __dp4a(wv[it].x, xv.x, 0);
          d = __dp4a(wv[it].y, xv.y, d);
          d = __dp4a(wv[it].z, xv.z, d);
          d = __dp4a(wv[it].w, xv.w, d);
          acc[m] = fmaf(static_cast<float>(d), wsc[it] * __ldg(xs + static_cast<size_t>(m) * nblks + blk), acc[m]);
        }
      }
    } else if (K == 6144 && WPR == 4) {
      // Exact 3-way prefetch for down_proj (k16=384, WPR*32=128 -> 3 chunks/warp, 1024 CTAs)
      int4 wv[3];
      float wsc[3];
      #pragma unroll
      for (int it = 0; it < 3; ++it) {
        const int idx = (it * 4 + w_loc) * 32 + lane;
        wv[it] = __ldcs(wp + idx);
        wsc[it] = __half2float(__ldg(sp + (idx >> 1)));
      }
      #pragma unroll
      for (int it = 0; it < 3; ++it) {
        const int idx = (it * 4 + w_loc) * 32 + lane;
        const int blk = idx >> 1;
        #pragma unroll
        for (int m = 0; m < MC; ++m) {
          const int4 xv = __ldg(reinterpret_cast<const int4*>(qx + static_cast<size_t>(m) * K) + idx);
          int32_t d = __dp4a(wv[it].x, xv.x, 0);
          d = __dp4a(wv[it].y, xv.y, d);
          d = __dp4a(wv[it].z, xv.z, d);
          d = __dp4a(wv[it].w, xv.w, d);
          acc[m] = fmaf(static_cast<float>(d), wsc[it] * __ldg(xs + static_cast<size_t>(m) * nblks + blk), acc[m]);
        }
      }
    } else {
      #pragma unroll 4
      for (int idx = w_loc * 32 + lane; idx < k16; idx += WPR * 32) {
        const int blk = idx >> 1;
        const int4 wv = __ldcs(wp + idx);
        const float wsc = __half2float(__ldg(sp + blk));
        #pragma unroll
        for (int m = 0; m < MC; ++m) {
          const int4 xv = __ldg(reinterpret_cast<const int4*>(qx + static_cast<size_t>(m) * K) + idx);
          int32_t d = __dp4a(wv.x, xv.x, 0);
          d = __dp4a(wv.y, xv.y, d);
          d = __dp4a(wv.z, xv.z, d);
          d = __dp4a(wv.w, xv.w, d);
          acc[m] = fmaf(static_cast<float>(d), wsc * __ldg(xs + static_cast<size_t>(m) * nblks + blk), acc[m]);
        }
      }
    }
  }

  #pragma unroll
  for (int m = 0; m < MC; ++m) acc[m] = warp_sum(acc[m]);

  if (lane == 0) {
    #pragma unroll
    for (int m = 0; m < MC; ++m) s_red[r_loc][w_loc][m] = acc[m];
  }
  __syncthreads();
  if (row < N && w_loc == 0 && lane < MC) {
    float tot = 0.0f;
    #pragma unroll
    for (int k = 0; k < WPR; ++k) tot += s_red[r_loc][k][lane];
    Y[static_cast<size_t>(lane) * N + row] = tot;
  }
}

// Fused gate_up + SiLU*mul + direct Q8_32 activation quantization (1 kernel, 1 KB SMEM, 2-way prefetch!)
__global__ void __launch_bounds__(256) k_dfl_gate_up_swiglu_q8_fused(
    const int8_t* __restrict__ Wq, const __half* __restrict__ Ws,
    const int8_t* __restrict__ qx_in, const float* __restrict__ xs_in,
    int8_t* __restrict__ qx_out, float* __restrict__ xs_out, int I_dim, int K) {
  __shared__ float s_act[DFL_B][32];

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int blk_out = blockIdx.x;  // 0..191
  const int nblks_in = K >> 5;     // 64

  for (int u = 0; u < 4; ++u) {
    const int j_loc = warp * 4 + u;
    const int j = blk_out * 32 + j_loc;
    const size_t rg = static_cast<size_t>(2 * j + 0);
    const size_t ru = static_cast<size_t>(2 * j + 1);
    const int4* wgp = reinterpret_cast<const int4*>(Wq + rg * K);
    const int4* wup = reinterpret_cast<const int4*>(Wq + ru * K);
    const __half* sgp = Ws + rg * nblks_in;
    const __half* sup = Ws + ru * nblks_in;

    float ag[DFL_B] = {};
    float au[DFL_B] = {};
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int idx0 = (h * 2 + 0) * 32 + lane;
      const int idx1 = (h * 2 + 1) * 32 + lane;
      const int4 wg0 = __ldcs(wgp + idx0);
      const int4 wu0 = __ldcs(wup + idx0);
      const float sg0 = __half2float(__ldg(sgp + (idx0 >> 1)));
      const float su0 = __half2float(__ldg(sup + (idx0 >> 1)));
      const int4 wg1 = __ldcs(wgp + idx1);
      const int4 wu1 = __ldcs(wup + idx1);
      const float sg1 = __half2float(__ldg(sgp + (idx1 >> 1)));
      const float su1 = __half2float(__ldg(sup + (idx1 >> 1)));

      const int blk0 = idx0 >> 1;
      const int blk1 = idx1 >> 1;
      #pragma unroll
      for (int m = 0; m < DFL_B; ++m) {
        const int4 xv0 = __ldg(reinterpret_cast<const int4*>(qx_in + static_cast<size_t>(m) * K) + idx0);
        const float sx0 = __ldg(xs_in + static_cast<size_t>(m) * nblks_in + blk0);
        int32_t dg0 = __dp4a(wg0.x, xv0.x, 0);
        dg0 = __dp4a(wg0.y, xv0.y, dg0);
        dg0 = __dp4a(wg0.z, xv0.z, dg0);
        dg0 = __dp4a(wg0.w, xv0.w, dg0);
        ag[m] = fmaf(static_cast<float>(dg0), sg0 * sx0, ag[m]);

        int32_t du0 = __dp4a(wu0.x, xv0.x, 0);
        du0 = __dp4a(wu0.y, xv0.y, du0);
        du0 = __dp4a(wu0.z, xv0.z, du0);
        du0 = __dp4a(wu0.w, xv0.w, du0);
        au[m] = fmaf(static_cast<float>(du0), su0 * sx0, au[m]);

        const int4 xv1 = __ldg(reinterpret_cast<const int4*>(qx_in + static_cast<size_t>(m) * K) + idx1);
        const float sx1 = __ldg(xs_in + static_cast<size_t>(m) * nblks_in + blk1);
        int32_t dg1 = __dp4a(wg1.x, xv1.x, 0);
        dg1 = __dp4a(wg1.y, xv1.y, dg1);
        dg1 = __dp4a(wg1.z, xv1.z, dg1);
        dg1 = __dp4a(wg1.w, xv1.w, dg1);
        ag[m] = fmaf(static_cast<float>(dg1), sg1 * sx1, ag[m]);

        int32_t du1 = __dp4a(wu1.x, xv1.x, 0);
        du1 = __dp4a(wu1.y, xv1.y, du1);
        du1 = __dp4a(wu1.z, xv1.z, du1);
        du1 = __dp4a(wu1.w, xv1.w, du1);
        au[m] = fmaf(static_cast<float>(du1), su1 * sx1, au[m]);
      }
    }
    #pragma unroll
    for (int m = 0; m < DFL_B; ++m) {
      const float gv = warp_sum(ag[m]);
      const float uv = warp_sum(au[m]);
      if (lane == 0) {
        s_act[m][j_loc] = (gv / (1.0f + __expf(-gv))) * uv;
      }
    }
  }
  __syncthreads();

  const int m = warp;
  const float v = s_act[m][lane];
  const float amax = warp_max(fabsf(v));
  const float sc = amax * (1.0f / 127.0f);
  const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
  qx_out[static_cast<size_t>(m) * I_dim + blk_out * 32 + lane] = static_cast<int8_t>(__float2int_rn(v * inv));
  if (lane == 0) xs_out[static_cast<size_t>(m) * (I_dim >> 5) + blk_out] = sc;
}

template <int MC>
static void dispatch_q8_preq(const DFlashWeight& w, const int8_t* qx, const float* xs,
                             float* y, cudaStream_t st) {
  const int N = w.rows, K = w.cols;
  const auto* wq = static_cast<const int8_t*>(w.data);
  const auto* ws = static_cast<const __half*>(w.scale);
  if (N <= 512 || K == Q4DFlash2::kI) {
    k_dfl_lin_q8_fast<MC, 4><<<(N + 1) / 2, 256, 0, st>>>(wq, ws, qx, xs, y, N, K);
  } else {
    k_dfl_lin_q8_fast<MC, 2><<<(N + 3) / 4, 256, 0, st>>>(wq, ws, qx, xs, y, N, K);
  }
}

static void launch_dfl_linear_prepped(const DFlashWeight& w, int mc,
                                      const uint16_t* x_bf16, const int8_t* qx, const float* xs,
                                      float* y, cudaStream_t st) {
  const int N = w.rows, K = w.cols;
  if (w.dtype == DT_BF16) {
    const auto* wb = static_cast<const uint16_t*>(w.data);
    const int n16 = (N + 15) / 16;
    if (n16 <= 256) {
      k_dfl_mma_bf16<8><<<n16, 256, 0, st>>>(wb, x_bf16, y, mc, N, K);
    } else {
      k_dfl_mma_bf16<4><<<(n16 + 1) / 2, 256, 0, st>>>(wb, x_bf16, y, mc, N, K);
    }
  } else {
    switch (mc) {
      case 1: dispatch_q8_preq<1>(w, qx, xs, y, st); break;
      case 2: dispatch_q8_preq<2>(w, qx, xs, y, st); break;
      case 3: dispatch_q8_preq<3>(w, qx, xs, y, st); break;
      case 4: dispatch_q8_preq<4>(w, qx, xs, y, st); break;
      case 5: dispatch_q8_preq<5>(w, qx, xs, y, st); break;
      case 6: dispatch_q8_preq<6>(w, qx, xs, y, st); break;
      case 7: dispatch_q8_preq<7>(w, qx, xs, y, st); break;
      case 8: dispatch_q8_preq<8>(w, qx, xs, y, st); break;
    }
  }
}

// ---------------------------------------------------------------------------
// QK-Norm + NeoX RoPE (HD=128)
// ---------------------------------------------------------------------------
__device__ __forceinline__ float dfl_norm_rope128(
    float x, const uint16_t* __restrict__ w, int pos, float eps, float* sh4, float* v128) {
  const int d = threadIdx.x;
  float s = warp_sum(x * x);
  if ((d & 31) == 0) sh4[d >> 5] = s;
  __syncthreads();
  const float rr = rsqrtf((sh4[0] + sh4[1] + sh4[2] + sh4[3]) * (1.0f / 128.0f) + eps);
  v128[d] = rr * x * bf2f(w[d]);
  __syncthreads();
  const int i = d & 63;
  float sn, cs;
  sincosf(static_cast<float>(pos) * c_rope_inv[i], &sn, &cs);
  return (d < 64) ? (v128[d] * cs - v128[d + 64] * sn) : (v128[d] * cs + v128[d - 64] * sn);
}

__global__ void __launch_bounds__(128) k_dfl_qkv_norm_rope(
    const float* __restrict__ qkv, const uint16_t* __restrict__ qn, const uint16_t* __restrict__ kn,
    const int32_t* __restrict__ d_pos, float eps,
    float* __restrict__ q_out, float* __restrict__ k_out, float* __restrict__ v_out) {
  __shared__ float sh4[4];
  __shared__ float v128[DFL_HD];
  const int m = blockIdx.x;
  const int h = blockIdx.y;
  const int d = threadIdx.x;
  const float* src = qkv + static_cast<size_t>(m) * DFL_QKV;
  const int pm = *d_pos + m;
  if (h >= DFL_NH + DFL_NKV) {
    const int hv = h - (DFL_NH + DFL_NKV);
    v_out[(static_cast<size_t>(m) * DFL_NKV + hv) * DFL_HD + d] =
        src[DFL_NH * DFL_HD + DFL_NKV * DFL_HD + hv * DFL_HD + d];
    return;
  }
  if (h < DFL_NH) {
    const float x = src[h * DFL_HD + d];
    q_out[(static_cast<size_t>(m) * DFL_NH + h) * DFL_HD + d] =
        dfl_norm_rope128(x, qn, pm, eps, sh4, v128);
  } else {
    const int hk = h - DFL_NH;
    const float x = src[DFL_NH * DFL_HD + hk * DFL_HD + d];
    k_out[(static_cast<size_t>(m) * DFL_NKV + hk) * DFL_HD + d] =
        dfl_norm_rope128(x, kn, pm, eps, sh4, v128);
  }
}

__global__ void __launch_bounds__(128) k_dfl_ctx_kv_ring(
    const float* __restrict__ kv_ctx, const uint16_t* __restrict__ kn,
    const int32_t* __restrict__ d_cpos, float eps,
    uint16_t* __restrict__ rk, uint16_t* __restrict__ rv) {
  __shared__ float sh4[4];
  __shared__ float v128[DFL_HD];
  const int m = blockIdx.x;
  const int y = blockIdx.y;
  const int h = y & 1;
  const int d = threadIdx.x;
  const int pm = *d_cpos + m;
  const size_t dst_off = (static_cast<size_t>(h) * DFL_WIN + (pm & (DFL_WIN - 1))) * DFL_HD + d;
  const float* src = kv_ctx + static_cast<size_t>(m) * DFL_KV;
  if (y >= DFL_NKV) {
    rv[dst_off] = f2bf(src[DFL_NKV * DFL_HD + h * DFL_HD + d]);
    return;
  }
  const float x = src[h * DFL_HD + d];
  rk[dst_off] = f2bf(dfl_norm_rope128(x, kn, pm, eps, sh4, v128));
}

// ---------------------------------------------------------------------------
// 2-Pass Split-K Sliding-Window GQA Attention + Fused Combine-and-Prep
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) k_dfl_attn_part(
    const float* __restrict__ q, const float* __restrict__ kb, const float* __restrict__ vb,
    const uint16_t* __restrict__ rk, const uint16_t* __restrict__ rv,
    const int32_t* __restrict__ d_pos, int is_causal, float* __restrict__ part) {
  __shared__ uint32_t s_k[DFL_CHMAX][65];
  __shared__ __align__(16) uint16_t s_v[DFL_CHMAX][DFL_HD];
  __shared__ float s_p[8][4][DFL_CHMAX];

  const int g = blockIdx.x;
  const int s = blockIdx.y;
  const int m0 = blockIdx.z * 4;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int hq = g * 8 + warp;

  const int p = *d_pos;
  const int k0 = max(0, p - (DFL_WIN - 1));
  const int nctx = max(0, p - k0);
  const int chunk = (nctx + DFL_DCTX - 1) / DFL_DCTX;
  const int j0 = s * chunk;
  const int cnt = max(0, min(nctx, j0 + chunk) - j0);

  if (s < DFL_DCTX && cnt == 0) {
    if (lane == 0) {
      #pragma unroll
      for (int r = 0; r < 4; ++r) {
        part[((static_cast<size_t>(s) * DFL_NH + hq) * DFL_B + (m0 + r)) * DFL_DPART] = neg_inf();
      }
    }
    return;
  }

  constexpr float scale = 0.08838834764831845f;
  float mx[4] = {neg_inf(), neg_inf(), neg_inf(), neg_inf()};
  float l[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float o[4][4] = {};

  if (s == DFL_DCTX) {
    float qv[4][4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
      const float4 q4 = *reinterpret_cast<const float4*>(
          q + (static_cast<size_t>(m0 + r) * DFL_NH + hq) * DFL_HD + 4 * lane);
      qv[r][0] = q4.x * scale; qv[r][1] = q4.y * scale;
      qv[r][2] = q4.z * scale; qv[r][3] = q4.w * scale;
    }
    for (int j = 0; j < DFL_B; ++j) {
      const size_t base = (static_cast<size_t>(j) * DFL_NKV + g) * DFL_HD + 4 * lane;
      const float4 kf = *reinterpret_cast<const float4*>(kb + base);
      const float4 vf = *reinterpret_cast<const float4*>(vb + base);
      #pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int m = m0 + r;
        if (is_causal && j > m) continue;
        float sc = warp_sum(qv[r][0] * kf.x + qv[r][1] * kf.y + qv[r][2] * kf.z + qv[r][3] * kf.w);
        const float mn = fmaxf(mx[r], sc);
        const float c = (mx[r] == neg_inf()) ? 0.0f : __expf(mx[r] - mn);
        const float e = __expf(sc - mn);
        l[r] = fmaf(l[r], c, e);
        o[r][0] = fmaf(o[r][0], c, e * vf.x);
        o[r][1] = fmaf(o[r][1], c, e * vf.y);
        o[r][2] = fmaf(o[r][2], c, e * vf.z);
        o[r][3] = fmaf(o[r][3], c, e * vf.w);
        mx[r] = mn;
      }
    }
  } else {
    for (int i = tid; i < cnt * 16; i += 256) {
      const int r = i >> 4;
      const int c = i & 15;
      const size_t src =
          (static_cast<size_t>(g) * DFL_WIN + ((k0 + j0 + r) & (DFL_WIN - 1))) * DFL_HD + c * 8;
      const uint4 k4 = *reinterpret_cast<const uint4*>(rk + src);
      const uint4 v4 = *reinterpret_cast<const uint4*>(rv + src);
      uint32_t* kd = &s_k[r][c * 4];
      kd[0] = k4.x; kd[1] = k4.y; kd[2] = k4.z; kd[3] = k4.w;
      *reinterpret_cast<uint4*>(&s_v[r][c * 8]) = v4;
    }
    __syncthreads();

    const float2* q2[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
      q2[r] = reinterpret_cast<const float2*>(q + (static_cast<size_t>(m0 + r) * DFL_NH + hq) * DFL_HD);
    }

    float sc[2][4];
    #pragma unroll
    for (int rd = 0; rd < 2; ++rd) {
      const int j = rd * 32 + lane;
      float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      if (j < cnt) {
        const uint32_t* kr = s_k[j];
        for (int d2 = 0; d2 < DFL_HD / 2; ++d2) {
          const uint32_t kw = kr[d2];
          const float ka = __uint_as_float(kw << 16);
          const float kb_f = __uint_as_float(kw & 0xFFFF0000u);
          #pragma unroll
          for (int r = 0; r < 4; ++r) {
            const float2 qq = __ldg(q2[r] + d2);
            a[r] = fmaf(qq.y, kb_f, fmaf(qq.x, ka, a[r]));
          }
        }
      }
      const int kpos = k0 + j0 + j;
      #pragma unroll
      for (int r = 0; r < 4; ++r) {
        sc[rd][r] = (j < cnt && kpos >= p + (m0 + r) - (DFL_WIN - 1)) ? (a[r] * scale) : neg_inf();
      }
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
      const float mm = warp_max(fmaxf(sc[0][r], sc[1][r]));
      float e0 = 0.0f, e1 = 0.0f;
      if (mm > neg_inf()) {
        e0 = (sc[0][r] > neg_inf()) ? __expf(sc[0][r] - mm) : 0.0f;
        e1 = (sc[1][r] > neg_inf()) ? __expf(sc[1][r] - mm) : 0.0f;
      }
      if (lane < cnt) s_p[warp][r][lane] = e0;
      if (32 + lane < cnt) s_p[warp][r][32 + lane] = e1;
      mx[r] = mm;
      l[r] = warp_sum(e0 + e1);
    }
    __syncwarp();

    for (int j = 0; j < cnt; ++j) {
      const uint2 vw = *reinterpret_cast<const uint2*>(&s_v[j][4 * lane]);
      const float v0 = __uint_as_float(vw.x << 16);
      const float v1 = __uint_as_float(vw.x & 0xFFFF0000u);
      const float v2 = __uint_as_float(vw.y << 16);
      const float v3 = __uint_as_float(vw.y & 0xFFFF0000u);
      #pragma unroll
      for (int r = 0; r < 4; ++r) {
        const float pj = s_p[warp][r][j];
        o[r][0] = fmaf(pj, v0, o[r][0]);
        o[r][1] = fmaf(pj, v1, o[r][1]);
        o[r][2] = fmaf(pj, v2, o[r][2]);
        o[r][3] = fmaf(pj, v3, o[r][3]);
      }
    }
  }

  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    float* pp = part + ((static_cast<size_t>(s) * DFL_NH + hq) * DFL_B + (m0 + r)) * DFL_DPART;
    if (lane == 0) {
      pp[0] = mx[r];
      pp[1] = l[r];
    }
    if (mx[r] > neg_inf()) {
      *reinterpret_cast<float4*>(pp + 4 + 4 * lane) =
          make_float4(o[r][0], o[r][1], o[r][2], o[r][3]);
    }
  }
}

// Fused attention combine + direct Q8_32 / BF16 activation prep (ZERO d_attn_out_ traffic!)
__global__ void __launch_bounds__(128) k_dfl_attn_comb_prep(
    const float* __restrict__ part, uint16_t* __restrict__ x_bf16,
    int8_t* __restrict__ qx, float* __restrict__ xs) {
  const int h = blockIdx.x;
  const int m = blockIdx.y;
  const int d = threadIdx.x;  // 0..127 (4 warps = 4 Q8_32 blocks!)
  const int warp = d >> 5;
  const int lane = d & 31;
  float mx = neg_inf();
  for (int s = 0; s < DFL_DSPLIT; ++s) {
    mx = fmaxf(mx, part[((static_cast<size_t>(s) * DFL_NH + h) * DFL_B + m) * DFL_DPART]);
  }
  float L = 0.0f, O = 0.0f;
  for (int s = 0; s < DFL_DSPLIT; ++s) {
    const float* pp = part + ((static_cast<size_t>(s) * DFL_NH + h) * DFL_B + m) * DFL_DPART;
    const float ms = pp[0];
    if (ms == neg_inf()) continue;
    const float cf = __expf(ms - mx);
    L = fmaf(pp[1], cf, L);
    O = fmaf(pp[4 + d], cf, O);
  }
  const float val = (L > 0.0f) ? (O / L) : 0.0f;
  const int c = h * DFL_HD + d;
  if (x_bf16) x_bf16[static_cast<size_t>(m) * DFL_H + c] = f2bf(val);
  if (qx) {
    const int blk = h * 4 + warp;
    const float amax = warp_max(fabsf(val));
    const float sc = amax * (1.0f / 127.0f);
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    qx[static_cast<size_t>(m) * DFL_H + c] = static_cast<int8_t>(__float2int_rn(val * inv));
    if (lane == 0) xs[static_cast<size_t>(m) * 64 + blk] = sc;
  }
}

// ---------------------------------------------------------------------------
// Fused LM Head + Per-CTA Top-16 (LMH_GROUPS=1020 = 170 SMs x 6 exact, cnt<=244<=256!):
//   - BF16 : Native Tensor Core `mma.sync.m16n8k16` zero-SHFL LDG.32
//   - Q8_32: Pre-quantized 15.75 KB SMEM + 4-way LDG.128 prefetch `__dp4a` (22.8 KB SMEM -> 4 CTAs/SM!)
// ---------------------------------------------------------------------------
__device__ __forceinline__ void cta_extract_top16_256(
    const float* __restrict__ s_row, int cnt, int v0,
    float* __restrict__ out_val, int32_t* __restrict__ out_id) {
  __shared__ float s_wv[8];
  __shared__ int32_t s_wi[8];
  __shared__ int32_t s_win;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  float lv = (tid < cnt) ? s_row[tid] : neg_inf();
  int32_t li = (tid < cnt) ? (v0 + tid) : 0x7fffffff;

  for (int t = 0; t < DFL_TOPK; ++t) {
    float bv = lv;
    int32_t bi = li;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { s_wv[warp] = bv; s_wi[warp] = bi; }
    __syncthreads();
    if (tid == 0) {
      float mv = s_wv[0];
      int32_t mi = s_wi[0];
      #pragma unroll
      for (int k = 1; k < 8; ++k) {
        if (s_wv[k] > mv || (s_wv[k] == mv && s_wi[k] < mi)) { mv = s_wv[k]; mi = s_wi[k]; }
      }
      out_val[t] = mv;
      out_id[t] = mi;
      s_win = mi;
    }
    __syncthreads();
    if (li == s_win) { lv = neg_inf(); li = 0x7fffffff; }
  }
}

__global__ void __launch_bounds__(256) k_dfl_lmhead_top16_mma_bf16(
    const uint16_t* __restrict__ W, const uint16_t* __restrict__ hf_bf16_pad8, int V, float mul,
    float* __restrict__ part_val, int32_t* __restrict__ part_id) {
  __shared__ float s_lg[DFL_J][LMH_MAX_CNT];

  const int g = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int groupID = lane >> 2;
  const int tid4 = lane & 3;
  const int c0 = 2 * tid4;
  const int c1 = 2 * tid4 + 1;

  const int rpc = (V + LMH_GROUPS - 1) / LMH_GROUPS;
  const int v0 = g * rpc;
  const int v1 = min(V, v0 + rpc);
  const int cnt = max(0, v1 - v0);

  const uint32_t* xp = reinterpret_cast<const uint32_t*>(hf_bf16_pad8 + static_cast<size_t>(groupID) * DFL_H);
  constexpr int K2 = DFL_H >> 1;

  for (int r_base = warp * 16; r_base < cnt; r_base += 128) {
    const int lr0 = r_base + groupID;
    const int lr1 = r_base + groupID + 8;
    const uint32_t* wp0 = reinterpret_cast<const uint32_t*>(W + static_cast<size_t>(v0 + lr0) * DFL_H);
    const uint32_t* wp1 = reinterpret_cast<const uint32_t*>(W + static_cast<size_t>(v0 + lr1) * DFL_H);
    const bool ok0 = lr0 < cnt;
    const bool ok1 = lr1 < cnt;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    #pragma unroll 4
    for (int k2 = 0; k2 < K2; k2 += 8) {
      const uint32_t a0 = ok0 ? __ldcs(wp0 + k2 + tid4) : 0u;
      const uint32_t a2 = ok0 ? __ldcs(wp0 + k2 + 4 + tid4) : 0u;
      const uint32_t a1 = ok1 ? __ldcs(wp1 + k2 + tid4) : 0u;
      const uint32_t a3 = ok1 ? __ldcs(wp1 + k2 + 4 + tid4) : 0u;
      const uint32_t b0 = __ldg(xp + k2 + tid4);
      const uint32_t b1 = __ldg(xp + k2 + 4 + tid4);
      asm volatile(
          "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
          "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
          : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
          : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
    if (ok0) {
      if (c0 < DFL_J) s_lg[c0][lr0] = d0 * mul;
      if (c1 < DFL_J) s_lg[c1][lr0] = d1 * mul;
    }
    if (ok1) {
      if (c0 < DFL_J) s_lg[c0][lr1] = d2 * mul;
      if (c1 < DFL_J) s_lg[c1][lr1] = d3 * mul;
    }
  }
  __syncthreads();

  for (int j = 0; j < DFL_J; ++j) {
    const size_t off = (static_cast<size_t>(j) * LMH_GROUPS + g) * DFL_TOPK;
    cta_extract_top16_256(s_lg[j], cnt, v0, part_val + off, part_id + off);
  }
}

__global__ void __launch_bounds__(256) k_dfl_lmhead_top16_q8_smem(
    const int8_t* __restrict__ Wq, const __half* __restrict__ Ws,
    const int8_t* __restrict__ qx, const float* __restrict__ xs, int V, float mul,
    float* __restrict__ part_val, int32_t* __restrict__ part_id) {
  __shared__ __align__(16) int8_t s_qx[DFL_J][DFL_H];
  __shared__ float s_xs[DFL_J][DFL_H >> 5];
  __shared__ float s_lg[DFL_J][LMH_MAX_CNT];

  const int g = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  constexpr int NBLKS = DFL_H >> 5;  // 64

  for (int i = tid; i < DFL_J * (DFL_H >> 4); i += 256) {
    const int j = i >> 7;
    const int k = i & 127;
    reinterpret_cast<int4*>(s_qx[j])[k] = __ldg(reinterpret_cast<const int4*>(qx + static_cast<size_t>(j) * DFL_H) + k);
  }
  for (int i = tid; i < DFL_J * NBLKS; i += 256) {
    const int j = i >> 6;
    const int b = i & 63;
    s_xs[j][b] = __ldg(xs + static_cast<size_t>(j) * NBLKS + b);
  }
  __syncthreads();

  const int rpc = (V + LMH_GROUPS - 1) / LMH_GROUPS;
  const int v0 = g * rpc;
  const int v1 = min(V, v0 + rpc);
  const int cnt = max(0, v1 - v0);

  for (int r = warp; r < cnt; r += 8) {
    const int v = v0 + r;
    const int4* wp = reinterpret_cast<const int4*>(Wq + static_cast<size_t>(v) * DFL_H);
    const __half* sp = Ws + static_cast<size_t>(v) * NBLKS;

    // 4-way LDG.128 prefetch saturates RTX 5090 HBM pipeline!
    int4 wv[4];
    float wsc[4];
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int k = it * 32 + lane;
      wv[it] = __ldcs(wp + k);
      wsc[it] = __half2float(__ldg(sp + (k >> 1)));
    }

    float acc[DFL_J] = {};
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int k = it * 32 + lane;
      const int blk = k >> 1;
      #pragma unroll
      for (int j = 0; j < DFL_J; ++j) {
        const int4 xv = reinterpret_cast<const int4*>(s_qx[j])[k];
        int32_t d = __dp4a(wv[it].x, xv.x, 0);
        d = __dp4a(wv[it].y, xv.y, d);
        d = __dp4a(wv[it].z, xv.z, d);
        d = __dp4a(wv[it].w, xv.w, d);
        acc[j] = fmaf(static_cast<float>(d), wsc[it] * s_xs[j][blk], acc[j]);
      }
    }
    #pragma unroll
    for (int j = 0; j < DFL_J; ++j) {
      const float s = warp_sum(acc[j]) * mul;
      if (lane == 0) s_lg[j][r] = s;
    }
  }
  __syncthreads();

  for (int j = 0; j < DFL_J; ++j) {
    const size_t off = (static_cast<size_t>(j) * LMH_GROUPS + g) * DFL_TOPK;
    cta_extract_top16_256(s_lg[j], cnt, v0, part_val + off, part_id + off);
  }
}

__global__ void __launch_bounds__(256) k_dfl_lmhead_top16_nvfp4_smem(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ Ws, const float* __restrict__ Wout,
    const float* __restrict__ hf_f32, int V, float mul,
    float* __restrict__ part_val, int32_t* __restrict__ part_id) {
  __shared__ __align__(16) __half2 s_xh[DFL_J][DFL_H >> 1];
  __shared__ float s_lg[DFL_J][LMH_MAX_CNT];

  const int g = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  for (int i = tid; i < DFL_J * (DFL_H >> 2); i += 256) {
    const int j = i >> 9;
    const int k = i & 511;
    const float4 fv = reinterpret_cast<const float4*>(hf_f32 + static_cast<size_t>(j) * DFL_H)[k];
    s_xh[j][2 * k + 0] = __float22half2_rn(make_float2(fv.x, fv.y));
    s_xh[j][2 * k + 1] = __float22half2_rn(make_float2(fv.z, fv.w));
  }
  __syncthreads();

  const float outer_mul = (Wout ? __ldg(Wout) : 1.0f) * mul;
  const int rpc = (V + LMH_GROUPS - 1) / LMH_GROUPS;
  const int v0 = g * rpc;
  const int v1 = min(V, v0 + rpc);
  const int cnt = max(0, v1 - v0);

  for (int r = warp; r < cnt; r += 8) {
    const int v = v0 + r;
    const uint4* wp = reinterpret_cast<const uint4*>(W + static_cast<size_t>(v) * (DFL_H >> 1));
    const uint16_t* sp = reinterpret_cast<const uint16_t*>(Ws + static_cast<size_t>(v) * (DFL_H >> 4));

    // Load & unpack ALL 2048 NVFP4 weights (2 x uint4/lane) ONCE and reuse across all 7 draft tokens!
    const uint4 w0 = q4_ldl2pf_u4(wp + lane);
    const uint4 w1 = q4_ldl2pf_u4(wp + lane + 32);
    const float2 sc0 = q4_e4m3x2_f2(__ldg(sp + lane));
    const float2 sc1 = q4_e4m3x2_f2(__ldg(sp + lane + 32));

    float acc[DFL_J] = {};
    auto accum_word = [&](uint32_t word, int h2_off, float sc) {
      const __half2 d0 = __half2(__nv_cvt_fp4x2_to_halfraw2(uint8_t(word), __NV_E2M1));
      const __half2 d1 = __half2(__nv_cvt_fp4x2_to_halfraw2(uint8_t(word >> 8), __NV_E2M1));
      const __half2 d2 = __half2(__nv_cvt_fp4x2_to_halfraw2(uint8_t(word >> 16), __NV_E2M1));
      const __half2 d3 = __half2(__nv_cvt_fp4x2_to_halfraw2(uint8_t(word >> 24), __NV_E2M1));
      #pragma unroll
      for (int j = 0; j < DFL_J; ++j) {
        const __half2* xp = &s_xh[j][h2_off];
        __half2 a0 = __hmul2(d0, xp[0]);
        __half2 a1 = __hmul2(d1, xp[1]);
        a0 = __hfma2(d2, xp[2], a0);
        a1 = __hfma2(d3, xp[3], a1);
        const __half2 s = __hadd2(a0, a1);
        acc[j] = fmaf(__half2float(s.x) + __half2float(s.y), sc, acc[j]);
      }
    };
    accum_word(w0.x, lane * 16 + 0, sc0.x);
    accum_word(w0.y, lane * 16 + 4, sc0.x);
    accum_word(w0.z, lane * 16 + 8, sc0.y);
    accum_word(w0.w, lane * 16 + 12, sc0.y);
    accum_word(w1.x, (lane + 32) * 16 + 0, sc1.x);
    accum_word(w1.y, (lane + 32) * 16 + 4, sc1.x);
    accum_word(w1.z, (lane + 32) * 16 + 8, sc1.y);
    accum_word(w1.w, (lane + 32) * 16 + 12, sc1.y);
    #pragma unroll
    for (int j = 0; j < DFL_J; ++j) {
      const float s = warp_sum(acc[j]) * outer_mul;
      if (lane == 0) s_lg[j][r] = s;
    }
  }
  __syncthreads();

  for (int j = 0; j < DFL_J; ++j) {
    const size_t off = (static_cast<size_t>(j) * LMH_GROUPS + g) * DFL_TOPK;
    cta_extract_top16_256(s_lg[j], cnt, v0, part_val + off, part_id + off);
  }
}

__global__ void __launch_bounds__(256) k_dfl_lmhead_top16_lnord_k8_smem(
    const uint4* __restrict__ lno, const uint16_t* __restrict__ lut8, const float* __restrict__ tau,
    const int8_t* __restrict__ qx, const float* __restrict__ alpha, int V, float mul,
    float* __restrict__ part_val, int32_t* __restrict__ part_id) {
  __shared__ __align__(16) uint16_t s_lut[4096];
  __shared__ __align__(16) int8_t s_qx[DFL_J][DFL_H];
  __shared__ float s_al[DFL_J][4];
  __shared__ float s_lg[DFL_J][LMH_MAX_CNT];

  const int g_cta = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gi = lane >> 2;
  const int tig = lane & 3;
  const int src = (lane & ~3) | ((tig + 3) & 3);

  for (int i = tid; i < 512; i += 256) {
    reinterpret_cast<uint4*>(s_lut)[i] = __ldg(reinterpret_cast<const uint4*>(lut8) + i);
  }
  for (int i = tid; i < DFL_J * (DFL_H >> 4); i += 256) {
    const int j = i >> 7;
    const int k = i & 127;
    reinterpret_cast<int4*>(s_qx[j])[k] = __ldg(reinterpret_cast<const int4*>(qx + static_cast<size_t>(j) * DFL_H) + k);
  }
  if (tid < DFL_J * 4) {
    s_al[tid >> 2][tid & 3] = __ldg(alpha + tid);
  }
  __syncthreads();

  const int ntiles = V >> 4;
  const int base_t = ntiles / LMH_GROUPS;
  const int rem_t = ntiles % LMH_GROUPS;
  const int t0 = g_cta * base_t + min(g_cta, rem_t);
  const int t_cnt = base_t + (g_cta < rem_t ? 1 : 0);
  const int v0 = t0 * 16;
  const int cnt = t_cnt * 16;

  auto pair_a = [&](unsigned p, unsigned q) -> unsigned {
    const unsigned W = q | (p << 4);
    return static_cast<unsigned>(s_lut[W & 0xFFFu]) |
           (static_cast<unsigned>(s_lut[(W >> 8) & 0xFFFu]) << 16);
  };

  for (int lt = warp; lt < t_cnt; lt += 8) {
    const int tile = t0 + lt;
    const uint4* sp = lno + static_cast<size_t>(tile) * 8 * 4 * 32 + lane;
    float pacc0[2] = {0.0f, 0.0f}, pacc2[2] = {0.0f, 0.0f};
    int d[4] = {0, 0, 0, 0};

    #pragma unroll
    for (int bi = 0; bi < 8; ++bi) {
      const int grp = bi >> 1;
      const int blk = bi & 1;
      const uint4* bsp = sp + static_cast<size_t>(bi) * 128;
      unsigned w[16];
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        const uint4 vu = q4_ldl2pf_u4(bsp + 32 * u);
        w[4 * u + 0] = vu.x; w[4 * u + 1] = vu.y; w[4 * u + 2] = vu.z; w[4 * u + 3] = vu.w;
      }
      const uint4* xp = (gi < DFL_J) ? reinterpret_cast<const uint4*>(s_qx[gi] + grp * 512 + blk * 256 + 64 * tig) : nullptr;
      uint4 xb = make_uint4(0u, 0u, 0u, 0u);
      const unsigned carry_e = (w[7] >> 28) | ((w[15] >> 28) << 4);
      const unsigned nbv = __shfl_sync(0xffffffffu, carry_e, src);
      unsigned q0 = tig ? (nbv & 0xFu) : 0u;
      unsigned q1 = tig ? (nbv >> 4) : 0u;

      #pragma unroll
      for (int m = 0; m < 8; ++m) {
        const unsigned f0 = w[m];
        const unsigned f1 = w[8 + m];
        const unsigned p10 = f0 & 0xFFFFu, p20 = f0 >> 16;
        const unsigned p11 = f1 & 0xFFFFu, p21 = f1 >> 16;
        unsigned A[4];
        A[0] = pair_a(p10, q0);
        A[2] = pair_a(p20, p10 >> 12);
        A[1] = pair_a(p11, q1);
        A[3] = pair_a(p21, p11 >> 12);
        q0 = p20 >> 12; q1 = p21 >> 12;
        if ((m & 1) == 0) xb = xp ? xp[m >> 1] : make_uint4(0u, 0u, 0u, 0u);
        uint2 b = (m & 1) ? make_uint2(xb.z, xb.w) : make_uint2(xb.x, xb.y);
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
            : "r"(A[0]), "r"(A[1]), "r"(A[2]), "r"(A[3]), "r"(b.x), "r"(b.y));
      }
      if (blk == 1) {
        const int c0 = 2 * tig;
        const int c1 = c0 + 1;
        if (c0 < DFL_J) {
          const float a0 = s_al[c0][grp];
          pacc0[0] = __fadd_rn(pacc0[0], __fmul_rn(a0, static_cast<float>(d[0])));
          pacc2[0] = __fadd_rn(pacc2[0], __fmul_rn(a0, static_cast<float>(d[2])));
        }
        if (c1 < DFL_J) {
          const float a1 = s_al[c1][grp];
          pacc0[1] = __fadd_rn(pacc0[1], __fmul_rn(a1, static_cast<float>(d[1])));
          pacc2[1] = __fadd_rn(pacc2[1], __fmul_rn(a1, static_cast<float>(d[3])));
        }
        d[0] = d[1] = d[2] = d[3] = 0;
      }
    }
    const int n0 = tile * 16 + gi;
    const int n1 = n0 + 8;
    const float s0 = __ldg(tau + n0) * mul;
    const float s1 = __ldg(tau + n1) * mul;
    const int lr0 = lt * 16 + gi;
    const int lr1 = lr0 + 8;
    const int c0 = 2 * tig;
    const int c1 = c0 + 1;
    if (c0 < DFL_J) { s_lg[c0][lr0] = __fmul_rn(pacc0[0], s0); s_lg[c0][lr1] = __fmul_rn(pacc2[0], s1); }
    if (c1 < DFL_J) { s_lg[c1][lr0] = __fmul_rn(pacc0[1], s0); s_lg[c1][lr1] = __fmul_rn(pacc2[1], s1); }
  }
  __syncthreads();

  for (int j = 0; j < DFL_J; ++j) {
    const size_t off = (static_cast<size_t>(j) * LMH_GROUPS + g_cta) * DFL_TOPK;
    cta_extract_top16_256(s_lg[j], cnt, v0, part_val + off, part_id + off);
  }
}

__global__ void __launch_bounds__(256) k_dfl_top16_merge(
    const float* __restrict__ part_val, const int32_t* __restrict__ part_id,
    float* __restrict__ top_val, int32_t* __restrict__ top_id) {
  static_assert(LMH_GROUPS <= 1024, "up to 4 lists per thread for 256 threads");
  __shared__ float s_wv[8];
  __shared__ int32_t s_wi[8];
  __shared__ int32_t s_win;

  const int j = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const float* pv = part_val + static_cast<size_t>(j) * LMH_GROUPS * DFL_TOPK;
  const int32_t* pi = part_id + static_cast<size_t>(j) * LMH_GROUPS * DFL_TOPK;
  int p[4] = {0, 0, 0, 0};

  for (int t = 0; t < DFL_TOPK; ++t) {
    float bv = neg_inf();
    int32_t bi = 0x7fffffff;
    int32_t cid[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int g = tid + k * 256;
      const bool ok = (g < LMH_GROUPS) && (p[k] < DFL_TOPK);
      const float v = ok ? pv[g * DFL_TOPK + p[k]] : neg_inf();
      const int32_t id = ok ? pi[g * DFL_TOPK + p[k]] : 0x7fffffff;
      cid[k] = id;
      if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
    }

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { s_wv[warp] = bv; s_wi[warp] = bi; }
    __syncthreads();
    if (tid == 0) {
      float mv = s_wv[0];
      int32_t mi = s_wi[0];
      #pragma unroll
      for (int k = 1; k < 8; ++k) {
        if (s_wv[k] > mv || (s_wv[k] == mv && s_wi[k] < mi)) { mv = s_wv[k]; mi = s_wi[k]; }
      }
      top_val[j * DFL_TOPK + t] = mv;
      top_id[j * DFL_TOPK + t] = mi;
      s_win = mi;
    }
    __syncthreads();
    const int32_t win = s_win;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      if (cid[k] == win) ++p[k];
    }
  }
}

// ---------------------------------------------------------------------------
// CandidateSelector (rank=256, top_k=16)
// ---------------------------------------------------------------------------
__device__ __forceinline__ float cb_load(const DFlashWeight& cb, int32_t tok, int r) {
  if (cb.dtype == DT_BF16) {
    const auto* p = static_cast<const uint16_t*>(cb.data);
    return bf2f(p[static_cast<size_t>(tok) * DFL_RANK + r]);
  }
  const auto* q = static_cast<const int8_t*>(cb.data);
  const auto* s = static_cast<const __half*>(cb.scale);
  const float sc = __half2float(s[static_cast<size_t>(tok) * (DFL_RANK >> 5) + (r >> 5)]);
  return static_cast<float>(q[static_cast<size_t>(tok) * DFL_RANK + r]) * sc;
}

__global__ void __launch_bounds__(512) k_dfl_sel_walk(
    const float* __restrict__ hp, const float* __restrict__ top_val,
    const int32_t* __restrict__ top_id, DFlashWeight pred_cb, DFlashWeight succ_cb,
    const int32_t* __restrict__ d_prev_tok, float* __restrict__ sel_scores,
    int32_t* __restrict__ out_toks) {
  __shared__ float s_a[DFL_RANK];
  __shared__ float s_sc[DFL_TOPK];
  __shared__ int32_t s_pred;

  const int tid = threadIdx.x;
  const int w = tid >> 5;
  const int lane = tid & 31;

  if (tid == 0) s_pred = *d_prev_tok;
  __syncthreads();

  for (int j = 0; j < DFL_J; ++j) {
    if (tid < DFL_RANK) {
      s_a[tid] = cb_load(pred_cb, s_pred, tid) * hp[static_cast<size_t>(j) * DFL_RANK + tid];
    }
    __syncthreads();

    const int32_t cand = top_id[j * DFL_TOPK + w];
    float sm = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int r = lane + k * 32;
      sm += s_a[r] * cb_load(succ_cb, cand, r);
    }
    sm = warp_sum(sm);
    if (lane == 0) {
      const float sc = top_val[j * DFL_TOPK + w] + sm;
      s_sc[w] = sc;
      if (sel_scores) sel_scores[j * DFL_TOPK + w] = sc;
    }
    __syncthreads();

    if (tid == 0) {
      int best = 0;
      float bv = s_sc[0];
      for (int c = 1; c < DFL_TOPK; ++c) {
        if (s_sc[c] > bv) { bv = s_sc[c]; best = c; }
      }
      const int32_t chosen = top_id[j * DFL_TOPK + best];
      s_pred = chosen;
      out_toks[j] = chosen;
    }
    __syncthreads();
  }
}

}  // namespace

// ---------------------------------------------------------------------------
// Q4DFlash2 Implementation
// ---------------------------------------------------------------------------
Q4DFlash2::~Q4DFlash2() {
  release_all();
}

void* Q4DFlash2::alloc_gpu(size_t bytes) {
  void* p = nullptr;
  cuda_chk(cudaMalloc(&p, bytes), "Q4DFlash2::cudaMalloc");
  cuda_chk(cudaMemset(p, 0, bytes), "Q4DFlash2::cudaMemset");
  allocs_.push_back(p);
  vram_bytes_ += bytes;
  return p;
}

void Q4DFlash2::destroy_graphs() {
  if (backbone_graph_) { cudaGraphExecDestroy(backbone_graph_); backbone_graph_ = nullptr; }
  if (draft_graph_) { cudaGraphExecDestroy(draft_graph_); draft_graph_ = nullptr; }
  draft_graph_lmhead_data_ = nullptr;
  draft_graph_lmhead_dtype_ = -1;
  draft_graph_prev_ptr_ = nullptr;
  draft_graph_pos_ptr_ = nullptr;
  draft_graph_out_ptr_ = nullptr;
  for (auto& g : commit_graphs_) {
    if (g) { cudaGraphExecDestroy(g); g = nullptr; }
  }
}

void Q4DFlash2::release_all() {
  destroy_graphs();
  if (h_pin_toks_) { cudaFreeHost(h_pin_toks_); h_pin_toks_ = nullptr; }
  for (void* p : allocs_) cudaFree(p);
  allocs_.clear();
  if (owns_stream_ && st_) { cudaStreamDestroy(st_); st_ = nullptr; owns_stream_ = false; }
  vram_bytes_ = 0;
}

void Q4DFlash2::init(const std::string& yskn_path, const DFlashWeight& embed_tokens,
                     cudaStream_t stream, int max_capture_tokens) {
  release_all();
  embed_ = embed_tokens;
  max_cap_t_ = std::max(8, max_capture_tokens);
  if (stream) {
    st_ = stream;
    owns_stream_ = false;
  } else {
    cuda_chk(cudaStreamCreateWithFlags(&st_, cudaStreamNonBlocking), "cudaStreamCreate");
    owns_stream_ = true;
  }

  MmapYqd2 mf;
  mf.open(yskn_path);
  if (mf.size < 32 || std::memcmp(mf.base, "YQD2", 4) != 0) {
    throw std::runtime_error("Q4DFlash2: invalid YQD2 magic in " + yskn_path);
  }
  uint32_t ver = 0;
  uint64_t jlen = 0, data_off = 0, data_sz = 0;
  std::memcpy(&ver, mf.base + 4, 4);
  std::memcpy(&jlen, mf.base + 8, 8);
  std::memcpy(&data_off, mf.base + 16, 8);
  std::memcpy(&data_sz, mf.base + 24, 8);
  if (ver != 1 || 32 + jlen > mf.size) {
    throw std::runtime_error("Q4DFlash2: unsupported or truncated YQD2 header");
  }

  const auto root = nlohmann::json::parse(mf.base + 32, mf.base + 32 + jlen);
  const auto& m = root.at("model");
  cfg_.layers = m.at("layers").get<int>();
  cfg_.hidden = m.at("hidden").get<int>();
  cfg_.intermediate = m.at("intermediate").get<int>();
  cfg_.heads = m.at("heads").get<int>();
  cfg_.kv_heads = m.at("kv_heads").get<int>();
  cfg_.head_dim = m.at("head_dim").get<int>();
  cfg_.vocab = m.at("vocab").get<int>();
  cfg_.sliding_window = m.at("sliding_window").get<int>();
  cfg_.block_size = m.at("block_size").get<int>();
  cfg_.mask_token_id = m.at("mask_token_id").get<int>();
  cfg_.conv_taps = m.at("conv_taps").get<int>();
  cfg_.conv_group_size = m.at("conv_group_size").get<int>();
  cfg_.selector_rank = m.at("selector_rank").get<int>();
  cfg_.selector_top_k = m.at("selector_top_k").get<int>();
  cfg_.is_causal = m.value("is_causal", true);
  cfg_.eps = m.at("eps").get<float>();
  cfg_.rope_theta = m.at("rope_theta").get<float>();
  cfg_.output_multiplier = m.value("output_multiplier", 1.0f);
  cfg_.mode = m.value("mode", std::string("bf16"));
  const auto& tl = m.at("target_layer_ids");
  if (tl.size() != 5) throw std::runtime_error("Q4DFlash2: expected 5 target_layer_ids");
  for (int i = 0; i < 5; ++i) cfg_.target_layer_ids[i] = tl[i].get<int>();

  if (cfg_.layers != kLayers || cfg_.hidden != kH || cfg_.intermediate != kI ||
      cfg_.heads != kNH || cfg_.kv_heads != kNKV || cfg_.head_dim != kHD ||
      cfg_.sliding_window != kWin || cfg_.block_size != kBlockSize ||
      cfg_.selector_rank != kSelRank || cfg_.selector_top_k != kSelTopK) {
    throw std::runtime_error("Q4DFlash2: container geometry mismatch");
  }

  float h_inv[DFL_HD / 2];
  for (int i = 0; i < DFL_HD / 2; ++i) {
    h_inv[i] = static_cast<float>(std::pow(static_cast<double>(cfg_.rope_theta),
                                           -static_cast<double>(2 * i) / static_cast<double>(DFL_HD)));
  }
  cuda_chk(cudaMemcpyToSymbol(c_rope_inv, h_inv, sizeof(h_inv)), "cudaMemcpyToSymbol(c_rope_inv)");

  std::unordered_map<std::string, Yqd2Entry> tmap;
  for (const auto& t : root.at("tensors")) {
    Yqd2Entry e;
    e.dtype = t.at("dtype").get<int>();
    e.shape = t.at("shape").get<std::vector<int>>();
    e.offset = t.at("offset").get<uint64_t>();
    e.bytes = t.at("bytes").get<uint64_t>();
    e.scale_offset = t.value("scale_offset", uint64_t(0));
    e.scale_bytes = t.value("scale_bytes", uint64_t(0));
    tmap.emplace(t.at("name").get<std::string>(), std::move(e));
  }

  auto get_e = [&](const std::string& name) -> const Yqd2Entry& {
    auto it = tmap.find(name);
    if (it == tmap.end()) throw std::runtime_error("Q4DFlash2: missing tensor " + name);
    return it->second;
  };

  auto upload_bf16 = [&](const std::string& name) -> const uint16_t* {
    const auto& e = get_e(name);
    if (e.dtype != DT_BF16) throw std::runtime_error("Q4DFlash2: expected BF16 for " + name);
    void* d = alloc_gpu(e.bytes);
    cuda_chk(cudaMemcpy(d, mf.base + e.offset, e.bytes, cudaMemcpyHostToDevice), "upload_bf16");
    return static_cast<const uint16_t*>(d);
  };

  auto upload_weight = [&](const std::string& name) -> DFlashWeight {
    const auto& e = get_e(name);
    DFlashWeight w{};
    w.dtype = e.dtype;
    w.rows = e.shape[0];
    w.cols = e.shape[1];
    void* d = alloc_gpu(e.bytes);
    cuda_chk(cudaMemcpy(d, mf.base + e.offset, e.bytes, cudaMemcpyHostToDevice), "upload_w_data");
    w.data = d;
    if (e.dtype == DT_Q8_32) {
      void* s = alloc_gpu(e.scale_bytes);
      cuda_chk(cudaMemcpy(s, mf.base + e.scale_offset, e.scale_bytes, cudaMemcpyHostToDevice), "upload_w_scale");
      w.scale = s;
    }
    return w;
  };

  fc_ = upload_weight("fc");
  hidden_norm_ = upload_bf16("hidden_norm");
  final_norm_ = upload_bf16("norm");

  for (int l = 0; l < kLayers; ++l) {
    const std::string pf = "layers." + std::to_string(l) + ".";
    auto& lw = layers_[l];
    lw.ln1 = upload_bf16(pf + "ln1");
    lw.ln2 = upload_bf16(pf + "ln2");
    lw.q_norm = upload_bf16(pf + "q_norm");
    lw.k_norm = upload_bf16(pf + "k_norm");
    lw.abase = upload_bf16(pf + "abase");
    lw.mbase = upload_bf16(pf + "mbase");
    lw.akp = upload_weight(pf + "akp");
    lw.mkp = upload_weight(pf + "mkp");
    lw.qkv = upload_weight(pf + "qkv");
    lw.o = upload_weight(pf + "o");
    lw.gate_up = upload_weight(pf + "gate_up");
    lw.down = upload_weight(pf + "down");

    lw.kv_slice.dtype = lw.qkv.dtype;
    lw.kv_slice.rows = DFL_KV;
    lw.kv_slice.cols = DFL_H;
    if (lw.qkv.dtype == DT_BF16) {
      lw.kv_slice.data = static_cast<const uint16_t*>(lw.qkv.data) + static_cast<size_t>(DFL_H) * DFL_H;
    } else {
      lw.kv_slice.data = static_cast<const int8_t*>(lw.qkv.data) + static_cast<size_t>(DFL_H) * DFL_H;
      lw.kv_slice.scale = static_cast<const __half*>(lw.qkv.scale) + static_cast<size_t>(DFL_H) * (DFL_H >> 5);
    }

    rk_[l] = static_cast<uint16_t*>(alloc_gpu(static_cast<size_t>(kNKV) * kWin * kHD * sizeof(uint16_t)));
    rv_[l] = static_cast<uint16_t*>(alloc_gpu(static_cast<size_t>(kNKV) * kWin * kHD * sizeof(uint16_t)));
  }

  sel_hp_ = upload_bf16("sel.hp");
  sel_pred_ = upload_weight("sel.pred");
  sel_succ_ = upload_weight("sel.succ");

  d_tap_buf_ = static_cast<float*>(alloc_gpu(static_cast<size_t>(max_cap_t_) * 5 * kH * sizeof(float)));
  d_yfc_ = static_cast<float*>(alloc_gpu(static_cast<size_t>(max_cap_t_) * kH * sizeof(float)));
  d_ctx_h_ = static_cast<float*>(alloc_gpu(static_cast<size_t>(max_cap_t_) * kH * sizeof(float)));
  d_kv_ctx_ = static_cast<float*>(alloc_gpu(static_cast<size_t>(max_cap_t_) * DFL_KV * sizeof(float)));
  d_cpos_ = static_cast<int32_t*>(alloc_gpu(sizeof(int32_t)));

  d_prev_tok_ = static_cast<int32_t*>(alloc_gpu(sizeof(int32_t)));
  d_pos_ = static_cast<int32_t*>(alloc_gpu(sizeof(int32_t)));
  d_ids_ = static_cast<int32_t*>(alloc_gpu(kBlockSize * sizeof(int32_t)));
  d_h_ = static_cast<float*>(alloc_gpu(static_cast<size_t>(kBlockSize) * kH * sizeof(float)));
  d_x1_ = static_cast<float*>(alloc_gpu(static_cast<size_t>(kBlockSize) * kH * sizeof(float)));
  d_xin_ = static_cast<float*>(alloc_gpu(static_cast<size_t>(kBlockSize) * kH * sizeof(float)));
  d_dyn_ = static_cast<float*>(alloc_gpu(static_cast<size_t>(kBlockSize) * kConvDyn * sizeof(float)));
  d_qkv_ = static_cast<float*>(alloc_gpu(static_cast<size_t>(kBlockSize) * DFL_QKV * sizeof(float)));
  d_q_ = static_cast<float*>(alloc_gpu(static_cast<size_t>(kBlockSize) * kNH * kHD * sizeof(float)));
  d_kblk_ = static_cast<float*>(alloc_gpu(static_cast<size_t>(kBlockSize) * kNKV * kHD * sizeof(float)));
  d_vblk_ = static_cast<float*>(alloc_gpu(static_cast<size_t>(kBlockSize) * kNKV * kHD * sizeof(float)));
  d_apart_ = static_cast<float*>(alloc_gpu(static_cast<size_t>(DFL_DSPLIT) * kNH * kBlockSize * DFL_DPART * sizeof(float)));
  d_attn_out_ = static_cast<float*>(alloc_gpu(static_cast<size_t>(kBlockSize) * kH * sizeof(float)));
  d_proj_out_ = static_cast<float*>(alloc_gpu(static_cast<size_t>(kBlockSize) * kH * sizeof(float)));
  d_act_ = static_cast<float*>(alloc_gpu(static_cast<size_t>(kBlockSize) * kI * sizeof(float)));
  d_qx_ = static_cast<int8_t*>(alloc_gpu(static_cast<size_t>(kBlockSize) * (5 * kH) * sizeof(int8_t)));
  d_xs_ = static_cast<float*>(alloc_gpu(static_cast<size_t>(kBlockSize) * ((5 * kH) >> 5) * sizeof(float)));
  d_x_bf16_ = static_cast<uint16_t*>(alloc_gpu(static_cast<size_t>(kBlockSize) * (5 * kH) * sizeof(uint16_t)));
  d_hf_ = static_cast<float*>(alloc_gpu(static_cast<size_t>(kNumDraft) * kH * sizeof(float)));
  d_hp_ = static_cast<float*>(alloc_gpu(static_cast<size_t>(kNumDraft) * kSelRank * sizeof(float)));

  d_part_val_ = static_cast<float*>(alloc_gpu(static_cast<size_t>(kNumDraft) * kLmHeadGroups * kSelTopK * sizeof(float)));
  d_part_id_ = static_cast<int32_t*>(alloc_gpu(static_cast<size_t>(kNumDraft) * kLmHeadGroups * kSelTopK * sizeof(int32_t)));
  d_top_vals_ = static_cast<float*>(alloc_gpu(static_cast<size_t>(kNumDraft) * kSelTopK * sizeof(float)));
  d_top_ids_ = static_cast<int32_t*>(alloc_gpu(static_cast<size_t>(kNumDraft) * kSelTopK * sizeof(int32_t)));
  d_sel_scores_ = static_cast<float*>(alloc_gpu(static_cast<size_t>(kNumDraft) * kSelTopK * sizeof(float)));
  d_out_toks_ = static_cast<int32_t*>(alloc_gpu(static_cast<size_t>(kNumDraft) * sizeof(int32_t)));
  cuda_chk(cudaMallocHost(&h_pin_toks_, static_cast<size_t>(kNumDraft) * sizeof(int32_t)), "cudaMallocHost");

  kv_pos_ = 0;
  cudaFuncSetAttribute(k_dfl_lmhead_top16_q8_smem,
                       cudaFuncAttributePreferredSharedMemoryCarveout,
                       cudaSharedmemCarveoutMaxShared);
  cuda_chk(cudaStreamSynchronize(st_), "Q4DFlash2::init sync");
}

void Q4DFlash2::reset() {
  for (int l = 0; l < kLayers; ++l) {
    cuda_chk(cudaMemsetAsync(rk_[l], 0, static_cast<size_t>(kNKV) * kWin * kHD * sizeof(uint16_t), st_), "reset rk");
    cuda_chk(cudaMemsetAsync(rv_[l], 0, static_cast<size_t>(kNKV) * kWin * kHD * sizeof(uint16_t), st_), "reset rv");
  }
  kv_pos_ = 0;
}

int Q4DFlash2::tap_slot(int layer) const {
  for (int k = 0; k < 5; ++k) {
    if (cfg_.target_layer_ids[k] == layer) return k;
  }
  return -1;
}

void Q4DFlash2::capture_tap(int layer, const float* d_H_4stream, int n_tokens, int row_offset) {
  const int slot = tap_slot(layer);
  if (slot < 0 || n_tokens <= 0) return;
  if (row_offset < 0 || row_offset + n_tokens > max_cap_t_) {
    throw std::runtime_error("Q4DFlash2::capture_tap: exceeds max_capture_tokens");
  }
  k_dfl_capture_tap4<<<dim3(kH / 256, n_tokens), 256, 0, st_>>>(d_H_4stream, d_tap_buf_, slot, row_offset, n_tokens);
}

void Q4DFlash2::capture_tap_1stream(int layer, const float* d_h_2048, int n_tokens, int row_offset) {
  const int slot = tap_slot(layer);
  if (slot < 0 || n_tokens <= 0) return;
  if (row_offset < 0 || row_offset + n_tokens > max_cap_t_) {
    throw std::runtime_error("Q4DFlash2::capture_tap_1stream: exceeds max_capture_tokens");
  }
  k_dfl_capture_tap1<<<dim3(kH / 256, n_tokens), 256, 0, st_>>>(d_h_2048, d_tap_buf_, slot, row_offset, n_tokens);
}

void Q4DFlash2::run_commit_chunk(int row_off, int m) {
  const float* tap_in = d_tap_buf_ + static_cast<size_t>(row_off) * (5 * kH);
  const bool is_bf16 = (fc_.dtype == DT_BF16);
  if (is_bf16) {
    k_dfl_f32_to_bf16_pad8<<<dim3((5 * kH / 4 + 255) / 256, 8), 256, 0, st_>>>(tap_in, d_x_bf16_, m, 5 * kH);
  } else {
    k_dfl_quant_x_q8<<<dim3(((5 * kH) / 32 + 3) / 4, m), 128, 0, st_>>>(tap_in, d_qx_, d_xs_, 5 * kH);
  }
  launch_dfl_linear_prepped(fc_, m, d_x_bf16_, d_qx_, d_xs_, d_yfc_, st_);

  // Fused hidden_norm + activation prep for all 5 layers' kv_slice!
  k_dfl_rmsnorm2048_prep<<<8, 256, 0, st_>>>(
      d_yfc_, hidden_norm_, cfg_.eps, m, d_ctx_h_,
      is_bf16 ? d_x_bf16_ : nullptr, is_bf16 ? nullptr : d_qx_, is_bf16 ? nullptr : d_xs_);

  for (int l = 0; l < kLayers; ++l) {
    launch_dfl_linear_prepped(layers_[l].kv_slice, m, d_x_bf16_, d_qx_, d_xs_, d_kv_ctx_, st_);
    k_dfl_ctx_kv_ring<<<dim3(m, 2 * kNKV), kHD, 0, st_>>>(
        d_kv_ctx_, layers_[l].k_norm, d_cpos_, cfg_.eps, rk_[l], rv_[l]);
  }
}

void Q4DFlash2::commit_kv(int n_accept, int pos0, bool use_graph) {
  if (n_accept <= 0) return;
  if (n_accept > max_cap_t_) {
    throw std::runtime_error("Q4DFlash2::commit_kv: n_accept exceeds max_capture_tokens");
  }
  const int start_pos = (pos0 >= 0) ? pos0 : kv_pos_;

  if (use_graph && n_accept <= 8) {
    k_set_int<<<1, 1, 0, st_>>>(d_cpos_, start_pos);
    cudaGraphExec_t& ge = commit_graphs_[n_accept];
    if (!ge) {
      cudaGraph_t g = nullptr;
      cuda_chk(cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal), "commit BeginCapture");
      run_commit_chunk(0, n_accept);
      cuda_chk(cudaStreamEndCapture(st_, &g), "commit EndCapture");
      cuda_chk(cudaGraphInstantiate(&ge, g, 0), "commit GraphInstantiate");
      cudaGraphDestroy(g);
    }
    cuda_chk(cudaGraphLaunch(ge, st_), "commit GraphLaunch");
  } else {
    for (int off = 0; off < n_accept; off += 8) {
      const int mc = std::min(8, n_accept - off);
      k_set_int<<<1, 1, 0, st_>>>(d_cpos_, start_pos + off);
      run_commit_chunk(off, mc);
    }
  }
  kv_pos_ = start_pos + n_accept;
}

void Q4DFlash2::run_backbone_body() {
  const bool is_bf16 = (layers_[0].akp.dtype == DT_BF16);
  uint16_t* p_bf16 = is_bf16 ? d_x_bf16_ : nullptr;
  int8_t* p_qx = is_bf16 ? nullptr : d_qx_;
  float* p_xs = is_bf16 ? nullptr : d_xs_;

  // 1. Fused Block ID + Embed + Layer-0 input_layernorm + Activation Prep!
  k_dfl_embed_ln0_prep<<<kBlockSize, 256, 0, st_>>>(
      embed_, d_prev_tok_, cfg_.mask_token_id, layers_[0].ln1, cfg_.eps,
      d_h_, d_x1_, p_bf16, p_qx, p_xs);

  // 2. 5 Fused Transformer Layers (13 kernels/layer!)
  for (int l = 0; l < kLayers; ++l) {
    const auto& lw = layers_[l];
    // Attention Conv prepare -> directly preps QKV input!
    launch_dfl_linear_prepped(lw.akp, kBlockSize, d_x_bf16_, d_qx_, d_xs_, d_dyn_, st_);
    k_dfl_gconv_in_prep<<<dim3(kH / 256, kBlockSize), 256, 0, st_>>>(
        d_x1_, d_dyn_, lw.abase, p_bf16, p_qx, p_xs);

    // Fused QKV + QK-Norm + NeoX RoPE
    launch_dfl_linear_prepped(lw.qkv, kBlockSize, d_x_bf16_, d_qx_, d_xs_, d_qkv_, st_);
    k_dfl_qkv_norm_rope<<<dim3(kBlockSize, kNH + 2 * kNKV), kHD, 0, st_>>>(
        d_qkv_, lw.q_norm, lw.k_norm, d_pos_, cfg_.eps, d_q_, d_kblk_, d_vblk_);

    // 2-Pass Split-K Sliding-Window Causal GQA + Fused Combine-and-Prep for o_proj!
    k_dfl_attn_part<<<dim3(kNKV, DFL_DSPLIT, 2), 256, 0, st_>>>(
        d_q_, d_kblk_, d_vblk_, rk_[l], rv_[l], d_pos_, cfg_.is_causal ? 1 : 0, d_apart_);
    k_dfl_attn_comb_prep<<<dim3(kNH, kBlockSize), kHD, 0, st_>>>(d_apart_, p_bf16, p_qx, p_xs);

    // O Proj + Fused(gconv_out_res + post_attention_layernorm + prep for mkp)!
    launch_dfl_linear_prepped(lw.o, kBlockSize, d_x_bf16_, d_qx_, d_xs_, d_proj_out_, st_);
    k_dfl_gconv_res_rmsnorm_prep<<<kBlockSize, 256, 0, st_>>>(
        d_proj_out_, d_dyn_, lw.abase, d_h_, lw.ln2, cfg_.eps, 0,
        d_x1_, p_bf16, p_qx, p_xs);

    // MLP Conv prepare -> directly preps gate_up input!
    launch_dfl_linear_prepped(lw.mkp, kBlockSize, d_x_bf16_, d_qx_, d_xs_, d_dyn_, st_);
    k_dfl_gconv_in_prep<<<dim3(kH / 256, kBlockSize), 256, 0, st_>>>(
        d_x1_, d_dyn_, lw.mbase, p_bf16, p_qx, p_xs);

    // Fused gate_up + SiLU*mul + direct activation prep for down_proj!
    uint16_t* act_bf16 = d_x_bf16_ + static_cast<size_t>(kBlockSize) * kH;
    int8_t* act_qx = d_qx_ + static_cast<size_t>(kBlockSize) * kH;
    float* act_xs = d_xs_ + static_cast<size_t>(kBlockSize) * (kH >> 5);
    if (is_bf16) {
      const int n16 = (2 * kI + 15) / 16;
      k_dfl_gate_up_swiglu_mma_bf16<<<(n16 + 1) / 2, 256, 0, st_>>>(
          static_cast<const uint16_t*>(lw.gate_up.data), d_x_bf16_, act_bf16, kI, kH);
    } else {
      k_dfl_gate_up_swiglu_q8_fused<<<kI / 32, 256, 0, st_>>>(
          static_cast<const int8_t*>(lw.gate_up.data), static_cast<const __half*>(lw.gate_up.scale),
          d_qx_, d_xs_, act_qx, act_xs, kI, kH);
    }

    // Down Proj + Fused(gconv_out_res + next_ln1 OR final_norm + BOTH BF16 & Q8_32 prep at final!)
    launch_dfl_linear_prepped(lw.down, kBlockSize, act_bf16, act_qx, act_xs, d_proj_out_, st_);
    if (l + 1 < kLayers) {
      k_dfl_gconv_res_rmsnorm_prep<<<kBlockSize, 256, 0, st_>>>(
          d_proj_out_, d_dyn_, lw.mbase, d_h_, layers_[l + 1].ln1, cfg_.eps, 0,
          d_x1_, p_bf16, p_qx, p_xs);
    } else {
      // Final epilogue: updates h[0..7], computes final_norm(h[1..7]) -> d_hf_, d_x_bf16_[0..7] AND d_qx_/d_xs_[0..6]!
      k_dfl_gconv_res_rmsnorm_prep<<<kBlockSize, 256, 0, st_>>>(
          d_proj_out_, d_dyn_, lw.mbase, d_h_, final_norm_, cfg_.eps, 1,
          d_hf_, d_x_bf16_, d_qx_, d_xs_);
    }
  }
}

void Q4DFlash2::run_head_select_body(const DFlashWeight& lm_head, const int32_t* d_prev_tok,
                                     int32_t* d_out_toks) {
  // Both d_x_bf16_[0..7] and d_qx_/d_xs_[0..6] are ALREADY prepped by Layer 4's fused epilogue!
  if (lm_head.dtype == DT_BF16) {
    k_dfl_lmhead_top16_mma_bf16<<<kLmHeadGroups, 256, 0, st_>>>(
        static_cast<const uint16_t*>(lm_head.data), d_x_bf16_, lm_head.rows,
        cfg_.output_multiplier, d_part_val_, d_part_id_);
  } else if (lm_head.dtype == DT_Q8_32) {
    k_dfl_lmhead_top16_q8_smem<<<kLmHeadGroups, 256, 0, st_>>>(
        static_cast<const int8_t*>(lm_head.data), static_cast<const __half*>(lm_head.scale),
        d_qx_, d_xs_, lm_head.rows, cfg_.output_multiplier, d_part_val_, d_part_id_);
  } else if (lm_head.dtype == DT_NVFP4) {
    k_dfl_lmhead_top16_nvfp4_smem<<<kLmHeadGroups, 256, 0, st_>>>(
        static_cast<const uint8_t*>(lm_head.data), static_cast<const uint8_t*>(lm_head.scale),
        lm_head.outer, d_hf_, lm_head.rows, cfg_.output_multiplier, d_part_val_, d_part_id_);
  } else if (lm_head.dtype == DT_LNORD_K8) {
    q4_dense_lnord_rot_in(d_hf_, lm_head.sg_in, d_qx_, d_xs_, kNumDraft, kH, false, st_);
    k_dfl_lmhead_top16_lnord_k8_smem<<<kLmHeadGroups, 256, 0, st_>>>(
        static_cast<const uint4*>(lm_head.data), lm_head.lut8,
        static_cast<const float*>(lm_head.scale), d_qx_, d_xs_, lm_head.rows,
        cfg_.output_multiplier, d_part_val_, d_part_id_);
  } else {
    throw std::runtime_error("Q4DFlash2: unsupported lm_head dtype");
  }
  k_dfl_top16_merge<<<kNumDraft, 256, 0, st_>>>(d_part_val_, d_part_id_, d_top_vals_, d_top_ids_);

  // sel.hp ([256, 2048] BF16) uses d_x_bf16_ ALREADY ready from Layer 4's fused epilogue!
  k_dfl_mma_bf16<8><<<kSelRank / 16, 256, 0, st_>>>(sel_hp_, d_x_bf16_, d_hp_, kNumDraft, kSelRank, kH);
  k_dfl_sel_walk<<<1, 32 * kSelTopK, 0, st_>>>(
      d_hp_, d_top_vals_, d_top_ids_, sel_pred_, sel_succ_,
      d_prev_tok, d_sel_scores_, d_out_toks);
}

void Q4DFlash2::draft_backbone_async(int32_t prev_tok, int pos, bool use_graph) {
  k_set_two_ints<<<1, 1, 0, st_>>>(d_prev_tok_, prev_tok, d_pos_, pos);
  if (!use_graph) {
    run_backbone_body();
    return;
  }
  if (!backbone_graph_) {
    cudaGraph_t g = nullptr;
    cuda_chk(cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal), "backbone BeginCapture");
    run_backbone_body();
    cuda_chk(cudaStreamEndCapture(st_, &g), "backbone EndCapture");
    cuda_chk(cudaGraphInstantiate(&backbone_graph_, g, 0), "backbone GraphInstantiate");
    cudaGraphDestroy(g);
  }
  cuda_chk(cudaGraphLaunch(backbone_graph_, st_), "backbone GraphLaunch");
}

void Q4DFlash2::draft_block_async(const int32_t* d_prev_tok, const int32_t* d_pos,
                                  int32_t* d_out_toks_7, const DFlashWeight& d_lm_head,
                                  bool use_graph) {
  if (!use_graph) {
    if (d_prev_tok != d_prev_tok_) {
      cuda_chk(cudaMemcpyAsync(d_prev_tok_, d_prev_tok, sizeof(int32_t), cudaMemcpyDeviceToDevice, st_), "cp prev");
    }
    if (d_pos != d_pos_) {
      cuda_chk(cudaMemcpyAsync(d_pos_, d_pos, sizeof(int32_t), cudaMemcpyDeviceToDevice, st_), "cp pos");
    }
    run_backbone_body();
    run_head_select_body(d_lm_head, d_prev_tok_, d_out_toks_7);
    return;
  }

  const bool ptrs_changed =
      (!draft_graph_) ||
      (draft_graph_lmhead_data_ != d_lm_head.data) ||
      (draft_graph_lmhead_dtype_ != d_lm_head.dtype) ||
      (draft_graph_prev_ptr_ != d_prev_tok) ||
      (draft_graph_pos_ptr_ != d_pos) ||
      (draft_graph_out_ptr_ != d_out_toks_7);

  if (ptrs_changed) {
    if (draft_graph_) { cudaGraphExecDestroy(draft_graph_); draft_graph_ = nullptr; }
    cudaGraph_t g = nullptr;
    cuda_chk(cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal), "draft BeginCapture");
    if (d_prev_tok != d_prev_tok_) {
      cuda_chk(cudaMemcpyAsync(d_prev_tok_, d_prev_tok, sizeof(int32_t), cudaMemcpyDeviceToDevice, st_), "cap prev");
    }
    if (d_pos != d_pos_) {
      cuda_chk(cudaMemcpyAsync(d_pos_, d_pos, sizeof(int32_t), cudaMemcpyDeviceToDevice, st_), "cap pos");
    }
    run_backbone_body();
    run_head_select_body(d_lm_head, d_prev_tok_, d_out_toks_7);
    cuda_chk(cudaStreamEndCapture(st_, &g), "draft EndCapture");
    cuda_chk(cudaGraphInstantiate(&draft_graph_, g, 0), "draft GraphInstantiate");
    cudaGraphDestroy(g);
    draft_graph_lmhead_data_ = d_lm_head.data;
    draft_graph_lmhead_dtype_ = d_lm_head.dtype;
    draft_graph_prev_ptr_ = d_prev_tok;
    draft_graph_pos_ptr_ = d_pos;
    draft_graph_out_ptr_ = d_out_toks_7;
  }
  cuda_chk(cudaGraphLaunch(draft_graph_, st_), "draft GraphLaunch");
}

void Q4DFlash2::draft_block(int32_t prev_tok, int pos, int32_t out_toks[7],
                            const DFlashWeight& d_lm_head, bool use_graph) {
  k_set_two_ints<<<1, 1, 0, st_>>>(d_prev_tok_, prev_tok, d_pos_, pos);
  draft_block_async(d_prev_tok_, d_pos_, d_out_toks_, d_lm_head, use_graph);
  cuda_chk(cudaMemcpyAsync(h_pin_toks_, d_out_toks_, kNumDraft * sizeof(int32_t),
                           cudaMemcpyDeviceToHost, st_), "d2h out_toks");
  cuda_chk(cudaStreamSynchronize(st_), "draft_block sync");
  std::memcpy(out_toks, h_pin_toks_, kNumDraft * sizeof(int32_t));
}

}  // namespace yskn_q4
