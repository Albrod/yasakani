// SPDX-License-Identifier: Apache-2.0
// YASAKANI Qwen4-35B-A3B Native Multimodal Vision Tower Engine (CUDA Implementation)
//
// Kernels:
//   - k_patchify_u8       : uint8 RGB frames -> normalized BF16 patches [S, 1536] in (t, bh, bw, my, mx, C, tp, py, px)
//   - k_f32_to_bf16       : float32 patches -> BF16 patches [S, 1536]
//   - k_add_pos_embed     : FP32 hidden += 48x48 bilinear (align_corners=True) pos_embed
//   - k_layernorm_1152    : FP32 LayerNorm (H=1152, eps=1e-6, 288 threads = 9 warps) -> BF16
//   - k_gemm_bf16         : 128x128x32 BF16 Tensor Core GEMM (mma.sync m16n8k16) with fused bias/resid/GELU epilogues
//   - k_gemm_q8           : 128x128x32 Q8_32 on-the-fly dequant -> BF16 Tensor Core GEMM
//   - k_gemm_mxfp8        : 128x128x32 OCP MXFP8 (E4M3+E8M0) on-the-fly dequant -> BF16 Tensor Core GEMM
//   - k_qkv_rope_pack     : Axial 2D RoPE (head_dim=72, 36 H + 36 W, rotate_half) + transpose + pad 72->80
//   - k_attn_hd72         : Bidirectional FlashAttention (16 heads, HD=72 padded to 80, FP32 online softmax, multi-frame)

#include "q4_quant_dev.cuh"
#include <mma.h>

#if Q4_IS_HIP
// q4_vision.hpp forward-declares `struct CUstream_st; typedef CUstream_st* cudaStream_t;`.
// Under HIP, cuda_runtime.h defines `using cudaStream_t = hipStream_t;` (`ihipStream_t*`).
// Aliasing CUstream_st -> ihipStream_t keeps the exact hipStream_t ABI cleanly.
#define CUstream_st ihipStream_t
#include "q4_vision.hpp"
#undef CUstream_st
#else
#include "q4_vision.hpp"
#endif
#include "q4_h2d_stage.hpp"
#include "q4_utf8_path.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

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

#include <nlohmann/json.hpp>

#if defined(YSKN_HIP_RDNA4)
// The vision tower uses ldmatrix / cp.async tiles that have no RDNA 4 port: it keeps the portable path of the other HIP targets.
#undef Q4_HAS_SM80
#define Q4_HAS_SM80 0
#endif

namespace yskn_q4 {
namespace {

using u8  = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using i8  = int8_t;

constexpr int DT_BF16  = 1;
constexpr int DT_Q8_32 = 2;
constexpr int DT_MXFP8 = 6;

// ---------------------------------------------------------------------------
// Minimal cross-platform read-only mmap helper
// ---------------------------------------------------------------------------
struct VisMmap {
  const u8* base = nullptr;
  size_t size = 0;
#ifdef _WIN32
  HANDLE hFile = INVALID_HANDLE_VALUE;
  HANDLE hMap = nullptr;
#else
  int fd = -1;
#endif
  ~VisMmap() { close(); }

  bool open(const std::string& path, std::string* err) {
    close();
#ifdef _WIN32
    std::wstring wpath;
    try {
      wpath = yskn_q4_path::utf8_to_wide(path);
    } catch (const std::exception& ex) {
      if (err) *err = std::string("Invalid UTF-8 path: ") + ex.what();
      return false;
    }
    hFile = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                        FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (hFile == INVALID_HANDLE_VALUE) {
      if (err) *err = "Cannot open file: " + path;
      return false;
    }
    LARGE_INTEGER li{};
    if (!GetFileSizeEx(hFile, &li) || li.QuadPart <= 0) {
      close();
      if (err) *err = "Empty or unreadable file: " + path;
      return false;
    }
    size = static_cast<size_t>(li.QuadPart);
    hMap = CreateFileMappingW(hFile, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!hMap) {
      close();
      if (err) *err = "CreateFileMapping failed: " + path;
      return false;
    }
    base = static_cast<const u8*>(MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, 0));
    if (!base) {
      close();
      if (err) *err = "MapViewOfFile failed: " + path;
      return false;
    }
#else
    fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
      if (err) *err = "Cannot open file: " + path;
      return false;
    }
    struct stat st{};
    fstat(fd, &st);
    size = static_cast<size_t>(st.st_size);
    void* p = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (p == MAP_FAILED) {
      close();
      if (err) *err = "mmap failed: " + path;
      return false;
    }
    base = static_cast<const u8*>(p);
#endif
    return true;
  }

  void close() noexcept {
#ifdef _WIN32
    if (base) { UnmapViewOfFile(base); base = nullptr; }
    if (hMap) { CloseHandle(hMap); hMap = nullptr; }
    if (hFile != INVALID_HANDLE_VALUE) { CloseHandle(hFile); hFile = INVALID_HANDLE_VALUE; }
#else
    if (base) { munmap(const_cast<u8*>(base), size); base = nullptr; }
    if (fd >= 0) { ::close(fd); fd = -1; }
#endif
    size = 0;
  }
};

// ---------------------------------------------------------------------------
// Device math & PTX primitives
// ---------------------------------------------------------------------------
__device__ __forceinline__ float bf2f(u16 h) { return q4_bf16_u16_to_f32(h); }

__device__ __forceinline__ u16 f2bf(float f) { return q4_f32_to_bf16_u16(f); }

__device__ __forceinline__ u32 pack2(float lo, float hi) { return q4_pack_bf16x2_u32(lo, hi); }

__device__ __forceinline__ __half bf2h(u16 h) { return q4_bf16_u16_to_half(h); }

__device__ __forceinline__ float gelu_tanh(float x) {
  constexpr float kSqrt2OverPi = 0.7978845608028654f;
  constexpr float kCoeff = 0.044715f;
  const float inner = kSqrt2OverPi * (x + kCoeff * x * x * x);
  return 0.5f * x * (1.0f + tanhf(inner));
}

__device__ __forceinline__ float gelu_erf(float x) {
  return 0.5f * x * (1.0f + erff(x * 0.70710678118654752f));
}

__device__ __forceinline__ float e4m3_to_f32_scalar(u8 b) {
  const float sign = (b & 0x80u) ? -1.0f : 1.0f;
  const int e = (b >> 3) & 0x0f;
  const int m = b & 0x07;
  if (e == 0) return sign * ((float)m * (1.0f / 512.0f));
  return sign * (1.0f + (float)m * 0.125f) * __uint_as_float((u32)(e + 120) << 23);
}

__device__ __forceinline__ u32 e4m3x2_to_bf16x2_scaled(u16 raw2, float sc) {
#if Q4_HAS_SM89
  __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)raw2, __NV_E4M3);
  float2 f = __half22float2(*reinterpret_cast<__half2*>(&hr));
  return pack2(f.x * sc, f.y * sc);
#else
  float f0 = e4m3_to_f32_scalar((u8)(raw2 & 0xffu));
  float f1 = e4m3_to_f32_scalar((u8)(raw2 >> 8));
  return pack2(f0 * sc, f1 * sc);
#endif
}

__device__ __forceinline__ void mma16816(float* c, const u32* a, u32 b0, u32 b1) {
#if Q4_HAS_SM80
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  (void)c; (void)a; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ void ldsm4(u32* r, const void* p) {
#if Q4_HAS_SM80
  u32 a = (u32)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(a));
#else
  (void)r; (void)p;
#endif
}

__device__ __forceinline__ void ldsm4t(u32* r, const void* p) {
#if Q4_HAS_SM80
  u32 a = (u32)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(a));
#else
  (void)r; (void)p;
#endif
}

__device__ __forceinline__ void cp16(void* smem, const void* g, bool valid) {
#if Q4_HAS_SM80
  u32 s = (u32)__cvta_generic_to_shared(smem);
  int n = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(g), "r"(n));
#else
  (void)smem; (void)g; (void)valid;
#endif
}

__device__ __forceinline__ void cp_commit() {
#if Q4_HAS_SM80
  asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int N>
__device__ __forceinline__ void cp_wait() {
#if Q4_HAS_SM80
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
#endif
}

// Compute spatial (row, col) of patch index `s` in (t, bh, bw, my, mx) order.
__device__ __forceinline__ void patch_rc(int s, int grid_h, int grid_w, int* row, int* col) {
  const int hw = grid_h * grid_w;
  const int sl = s % hw;
  const int blk = sl >> 2;
  const int q = sl & 3;
  const int mw = grid_w >> 1;
  *row = (blk / mw) * 2 + (q >> 1);
  *col = (blk % mw) * 2 + (q & 1);
}

// ---------------------------------------------------------------------------
// K0: Patchify uint8 RGB frames & FP32->BF16 conversion
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) k_patchify_u8(const u8* rgb_u8, int n_frames, int h_px, int w_px,
                                                     int grid_h, int grid_w, u16* out_bf16) {
  const int s = blockIdx.x;
  const int hw = grid_h * grid_w;
  const int ti = s / hw;
  int row, col;
  patch_rc(s, grid_h, grid_w, &row, &col);
  u16* dst = out_bf16 + (size_t)s * kVisPatchDim;

  for (int e = threadIdx.x; e < kVisPatchDim; e += blockDim.x) {
    // Layout within each patch: (C=3, tp=2, py=16, px=16)
    const int c = e >> 9;
    const int rem1 = e & 511;
    const int tp = rem1 >> 8;
    const int rem2 = rem1 & 255;
    const int py = rem2 >> 4;
    const int px = rem2 & 15;
    const int f = min(ti * 2 + tp, n_frames - 1);
    const int y = row * kVisPatch + py;
    const int x = col * kVisPatch + px;
    const float pix = (float)rgb_u8[(((size_t)f * h_px + y) * w_px + x) * 3 + c];
    const float scaled = __fmul_rn(pix, 1.0f / 255.0f);
    const float val = __fsub_rn(scaled, 0.5f) * 2.0f;
    dst[e] = f2bf(val);
  }
}

__global__ void __launch_bounds__(256) k_f32_to_bf16(const float* in, u16* out, size_t n2) {
  for (size_t k = (size_t)blockIdx.x * blockDim.x + threadIdx.x; k < n2;
       k += (size_t)gridDim.x * blockDim.x) {
    const float2 v = reinterpret_cast<const float2*>(in)[k];
    reinterpret_cast<u32*>(out)[k] = pack2(v.x, v.y);
  }
}

// ---------------------------------------------------------------------------
// K1: Learned Position Embedding (48x48 bilinear align_corners=True)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(288) k_add_pos_embed(float* x, const u16* pos, int grid_h, int grid_w) {
  const int s = blockIdx.x;
  const int d = threadIdx.x * 4;  // 288 * 4 = 1152

  int row, col;
  patch_rc(s, grid_h, grid_w, &row, &col);

  float h_idx = (grid_h > 1) ? ((float)row * (float)(kVisPosGrid - 1) / (float)(grid_h - 1)) : 0.0f;
  float w_idx = (grid_w > 1) ? ((float)col * (float)(kVisPosGrid - 1) / (float)(grid_w - 1)) : 0.0f;
  h_idx = fminf(fmaxf(h_idx, 0.0f), (float)(kVisPosGrid - 1));
  w_idx = fminf(fmaxf(w_idx, 0.0f), (float)(kVisPosGrid - 1));

  const int h0 = min((int)h_idx, kVisPosGrid - 1);
  const int w0 = min((int)w_idx, kVisPosGrid - 1);
  const int h1 = min(h0 + 1, kVisPosGrid - 1);
  const int w1 = min(w0 + 1, kVisPosGrid - 1);
  const float dh = h_idx - (float)h0;
  const float dw = w_idx - (float)w0;

  const float w00 = (1.0f - dh) * (1.0f - dw);
  const float w01 = (1.0f - dh) * dw;
  const float w10 = dh * (1.0f - dw);
  const float w11 = dh * dw;

  const u16* p00 = pos + (size_t)(h0 * kVisPosGrid + w0) * kVisHidden + d;
  const u16* p01 = pos + (size_t)(h0 * kVisPosGrid + w1) * kVisHidden + d;
  const u16* p10 = pos + (size_t)(h1 * kVisPosGrid + w0) * kVisHidden + d;
  const u16* p11 = pos + (size_t)(h1 * kVisPosGrid + w1) * kVisHidden + d;

  float4* xr = reinterpret_cast<float4*>(x + (size_t)s * kVisHidden + d);
  float4 v = *xr;
  float* vv = &v.x;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float interp = w00 * bf2f(p00[k]) + w01 * bf2f(p01[k]) + w10 * bf2f(p10[k]) + w11 * bf2f(p11[k]);
    vv[k] += interp;
  }
  *xr = v;
}

// ---------------------------------------------------------------------------
// K2: LayerNorm (H = 1152, 288 threads = 9 warps, FP32 stats -> BF16 out)
// ---------------------------------------------------------------------------
__device__ __forceinline__ float block_sum288(float v, float* sh) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  __syncthreads();
  if (lane == 0) sh[warp] = v;
  __syncthreads();
  float t = 0.0f;
#pragma unroll
  for (int k = 0; k < 9; ++k) t += sh[k];
  return t;
}

__global__ void __launch_bounds__(288) k_layernorm_1152(const float* in, const u16* w, const u16* b,
                                                        float eps, u16* out_bf16) {
  __shared__ float sh[9];
  const size_t r = blockIdx.x;
  const int d = threadIdx.x * 4;
  const float4 v = *reinterpret_cast<const float4*>(in + r * kVisHidden + d);
  const float mean = block_sum288((v.x + v.y) + (v.z + v.w), sh) * (1.0f / (float)kVisHidden);
  const float a0 = v.x - mean, a1 = v.y - mean, a2 = v.z - mean, a3 = v.w - mean;
  const float var = block_sum288((a0 * a0 + a1 * a1) + (a2 * a2 + a3 * a3), sh) * (1.0f / (float)kVisHidden);
  const float rs = rsqrtf(var + eps);
  const float y0 = a0 * rs * bf2f(w[d + 0]) + bf2f(b[d + 0]);
  const float y1 = a1 * rs * bf2f(w[d + 1]) + bf2f(b[d + 1]);
  const float y2 = a2 * rs * bf2f(w[d + 2]) + bf2f(b[d + 2]);
  const float y3 = a3 * rs * bf2f(w[d + 3]) + bf2f(b[d + 3]);
  *reinterpret_cast<uint2*>(out_bf16 + r * kVisHidden + d) = make_uint2(pack2(y0, y1), pack2(y2, y3));
}

// ---------------------------------------------------------------------------
// K3: Tensor Core GEMM (BF16 / Q8_32 / MXFP8) with Fused Epilogues
// ---------------------------------------------------------------------------
enum EpilogueMode : int {
  EP_BIAS_F32       = 0,
  EP_BIAS_BF16      = 1,
  EP_BIAS_RESID     = 2,
  EP_BIAS_GELU_TANH = 3,
  EP_BIAS_GELU_ERF  = 4,
};

struct VisGemmArgs {
  const u16* a;        // [M, K_a] BF16, stride lda
  const void* w;       // [N, K] BF16 (u16), Q8_32 (i8), or MXFP8 (u8)
  const void* scale;   // null (BF16), __half* (Q8_32), or u8* (MXFP8)
  const u16* bias;     // [N] BF16 or null
  float* of;           // FP32 output or residual accumulator
  u16* oh;             // BF16 output
  int M, N, K, lda, ldo;
};

constexpr int GBM = 128, GBN = 128, GBK = 32, GLD = GBK + 8, GST = 2;

template <int MODE, int MI_CNT, int W_MSTEP>
__device__ __forceinline__ void write_epilogue(const VisGemmArgs& p, int m0, int n0, int wm, int wn,
                                               int g, int tig, float acc[MI_CNT][4][4]) {
#pragma unroll
  for (int mi = 0; mi < MI_CNT; ++mi) {
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      const int c = n0 + wn * 32 + ni * 8 + 2 * tig;
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const int r = m0 + wm * W_MSTEP + mi * 16 + g + 8 * hh;
        if (r >= p.M) continue;
        if (c >= p.N) {
          // Zero-fill trailing padded columns (e.g. 4304..4319 when ldo == 4320 for Q8/MXFP8 fc2).
          if constexpr (MODE == EP_BIAS_GELU_TANH) {
            if (c < p.ldo) {
              *reinterpret_cast<u32*>(p.oh + (size_t)r * p.ldo + c) = 0u;
            }
          }
          continue;
        }
        float v0 = acc[mi][ni][2 * hh];
        float v1 = acc[mi][ni][2 * hh + 1];
        if (p.bias) {
          v0 += bf2f(p.bias[c]);
          v1 += bf2f(p.bias[c + 1]);
        }
        if constexpr (MODE == EP_BIAS_F32) {
          *reinterpret_cast<float2*>(p.of + (size_t)r * p.ldo + c) = make_float2(v0, v1);
        } else if constexpr (MODE == EP_BIAS_BF16) {
          *reinterpret_cast<u32*>(p.oh + (size_t)r * p.ldo + c) = pack2(v0, v1);
        } else if constexpr (MODE == EP_BIAS_RESID) {
          float2* xp = reinterpret_cast<float2*>(p.of + (size_t)r * p.ldo + c);
          float2 x = *xp;
          x.x += v0;
          x.y += v1;
          *xp = x;
        } else if constexpr (MODE == EP_BIAS_GELU_TANH) {
          *reinterpret_cast<u32*>(p.oh + (size_t)r * p.ldo + c) = pack2(gelu_tanh(v0), gelu_tanh(v1));
        } else if constexpr (MODE == EP_BIAS_GELU_ERF) {
          *reinterpret_cast<u32*>(p.oh + (size_t)r * p.ldo + c) = pack2(gelu_erf(v0), gelu_erf(v1));
        }
      }
    }
  }
}

template <int WTYPE>
__device__ __forceinline__ void dequant_b_halfrow(const VisGemmArgs& p, u16* sb, int row, int kc,
                                                  int gn, int gk, int kt) {
  const bool okb = (gn < p.N) && (gk < p.K);
  uint4 out0 = make_uint4(0, 0, 0, 0);
  uint4 out1 = make_uint4(0, 0, 0, 0);
  if (okb) {
    const int k_blks = p.K >> 5;
    if constexpr (WTYPE == DT_Q8_32) {
      const i8* wq = reinterpret_cast<const i8*>(p.w);
      const __half* sc_ptr = reinterpret_cast<const __half*>(p.scale);
      const float sc = __half2float(sc_ptr[(size_t)gn * k_blks + kt]);
      const uint4 qv = *reinterpret_cast<const uint4*>(wq + (size_t)gn * p.K + gk);
      auto unpack4 = [&](u32 u, u32& p0, u32& p1) {
        const float b0 = (float)(i8)(u & 0xffu);
        const float b1 = (float)(i8)((u >> 8) & 0xffu);
        const float b2 = (float)(i8)((u >> 16) & 0xffu);
        const float b3 = (float)(i8)((u >> 24) & 0xffu);
        p0 = pack2(b0 * sc, b1 * sc);
        p1 = pack2(b2 * sc, b3 * sc);
      };
      unpack4(qv.x, out0.x, out0.y);
      unpack4(qv.y, out0.z, out0.w);
      unpack4(qv.z, out1.x, out1.y);
      unpack4(qv.w, out1.z, out1.w);
    } else {
      const u8* wq = reinterpret_cast<const u8*>(p.w);
      const u8* sc_ptr = reinterpret_cast<const u8*>(p.scale);
      const u8 eb = sc_ptr[(size_t)gn * k_blks + kt];
      const float sc = __uint_as_float((u32)eb << 23);
      const uint4 qv = *reinterpret_cast<const uint4*>(wq + (size_t)gn * p.K + gk);
      out0.x = e4m3x2_to_bf16x2_scaled((u16)(qv.x & 0xffffu), sc);
      out0.y = e4m3x2_to_bf16x2_scaled((u16)(qv.x >> 16), sc);
      out0.z = e4m3x2_to_bf16x2_scaled((u16)(qv.y & 0xffffu), sc);
      out0.w = e4m3x2_to_bf16x2_scaled((u16)(qv.y >> 16), sc);
      out1.x = e4m3x2_to_bf16x2_scaled((u16)(qv.z & 0xffffu), sc);
      out1.y = e4m3x2_to_bf16x2_scaled((u16)(qv.z >> 16), sc);
      out1.z = e4m3x2_to_bf16x2_scaled((u16)(qv.w & 0xffffu), sc);
      out1.w = e4m3x2_to_bf16x2_scaled((u16)(qv.w >> 16), sc);
    }
  }
  *reinterpret_cast<uint4*>(sb + row * GLD + kc) = out0;
  *reinterpret_cast<uint4*>(sb + row * GLD + kc + 8) = out1;
}

template <int MODE, int WTYPE>
__global__ void __launch_bounds__(256) k_gemm(VisGemmArgs p) {
#if Q4_HAS_SM80
  __shared__ __align__(16) u16 sm[GST * (GBM + GBN) * GLD];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp >> 2, wn = warp & 3;
  const int g = lane >> 2, tig = lane & 3;
  const int m0 = blockIdx.y * GBM, n0 = blockIdx.x * GBN;
  const int ktiles = (p.K + GBK - 1) / GBK;

  auto load_tile = [&](int slot, int kt) {
    u16* sa = sm + slot * (GBM + GBN) * GLD;
    u16* sb = sa + GBM * GLD;
    const int k0 = kt * GBK;

    if constexpr (WTYPE == DT_BF16) {
      const u16* wb = reinterpret_cast<const u16*>(p.w);
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int c = tid + it * 256, row = c >> 2, kc = (c & 3) * 8, gk = k0 + kc;
        const bool oka = (m0 + row < p.M) && (gk < p.K);
        cp16(sa + row * GLD + kc, oka ? p.a + (size_t)(m0 + row) * p.lda + gk : p.a, oka);
        const bool okb = (n0 + row < p.N) && (gk < p.K);
        cp16(sb + row * GLD + kc, okb ? wb + (size_t)(n0 + row) * p.K + gk : wb, okb);
      }
    } else {
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int c = tid + it * 256, row = c >> 2, kc = (c & 3) * 8, gk = k0 + kc;
        const bool oka = (m0 + row < p.M) && (gk < p.K);
        cp16(sa + row * GLD + kc, oka ? p.a + (size_t)(m0 + row) * p.lda + gk : p.a, oka);
      }
      const int row = tid >> 1;
      const int kc = (tid & 1) * 16;
      dequant_b_halfrow<WTYPE>(p, sb, row, kc, n0 + row, k0 + kc, kt);
    }
  };

  float acc[4][4][4];
#pragma unroll
  for (int a = 0; a < 4; ++a)
#pragma unroll
    for (int b = 0; b < 4; ++b) acc[a][b][0] = acc[a][b][1] = acc[a][b][2] = acc[a][b][3] = 0.0f;

  load_tile(0, 0);
  cp_commit();
  for (int kt = 0; kt < ktiles; ++kt) {
    cp_wait<0>();
    __syncthreads();
    if (kt + 1 < ktiles) load_tile((kt + 1) & 1, kt + 1);
    cp_commit();
    const u16* sa = sm + (kt & 1) * (GBM + GBN) * GLD;
    const u16* sb = sa + GBM * GLD;
#pragma unroll
    for (int kk = 0; kk < GBK / 16; ++kk) {
      u32 af[4][4], bfr[4][2];
#pragma unroll
      for (int mi = 0; mi < 4; ++mi)
        ldsm4(af[mi], sa + (wm * 64 + mi * 16 + (lane & 15)) * GLD + kk * 16 + (lane >> 4) * 8);
#pragma unroll
      for (int nj = 0; nj < 2; ++nj) {
        u32 r[4];
        ldsm4(r, sb + (wn * 32 + nj * 16 + (lane & 7) + ((lane >> 4) << 3)) * GLD + kk * 16 + ((lane >> 3) & 1) * 8);
        bfr[2 * nj][0] = r[0];
        bfr[2 * nj][1] = r[1];
        bfr[2 * nj + 1][0] = r[2];
        bfr[2 * nj + 1][1] = r[3];
      }
#pragma unroll
      for (int mi = 0; mi < 4; ++mi)
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) mma16816(acc[mi][ni], af[mi], bfr[ni][0], bfr[ni][1]);
    }
  }

  write_epilogue<MODE, 4, 64>(p, m0, n0, wm, wn, g, tig, acc);
#else
  (void)p;
#endif
}

// High-occupancy small/medium tile GEMM: BM in {32, 64}, BN = 64, BK = 32, 4 warps (128 threads, 2x2 warps).
// Keeps all 170 SMs on RTX 5090 saturated for small-to-medium image token counts (S = 64..1024).
template <int MODE, int WTYPE, int BM>
__global__ void __launch_bounds__(128) k_gemm_small(VisGemmArgs p) {
#if Q4_HAS_SM80
  constexpr int BN = 64;
  constexpr int MI_CNT = BM / 32;     // 1 for BM=32, 2 for BM=64
  constexpr int W_MSTEP = BM / 2;     // 16 for BM=32, 32 for BM=64
  __shared__ __align__(16) u16 sm[GST * (BM + BN) * GLD];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp >> 1, wn = warp & 1;
  const int g = lane >> 2, tig = lane & 3;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
  const int ktiles = (p.K + GBK - 1) / GBK;

  auto load_tile = [&](int slot, int kt) {
    u16* sa = sm + slot * (BM + BN) * GLD;
    u16* sb = sa + BM * GLD;
    const int k0 = kt * GBK;

    // Load A: BM rows x 32 cols -> (BM*4) cp16 ops with 128 threads -> (BM/32) iters
#pragma unroll
    for (int it = 0; it < MI_CNT; ++it) {
      const int c = tid + it * 128, row = c >> 2, kc = (c & 3) * 8, gk = k0 + kc;
      const bool oka = (m0 + row < p.M) && (gk < p.K);
      cp16(sa + row * GLD + kc, oka ? p.a + (size_t)(m0 + row) * p.lda + gk : p.a, oka);
    }

    // Load B: 64 rows x 32 cols
    if constexpr (WTYPE == DT_BF16) {
      const u16* wb = reinterpret_cast<const u16*>(p.w);
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int c = tid + it * 128, row = c >> 2, kc = (c & 3) * 8, gk = k0 + kc;
        const bool okb = (n0 + row < p.N) && (gk < p.K);
        cp16(sb + row * GLD + kc, okb ? wb + (size_t)(n0 + row) * p.K + gk : wb, okb);
      }
    } else {
      const int row = tid >> 1;       // 0..63
      const int kc = (tid & 1) * 16;  // 0 or 16
      dequant_b_halfrow<WTYPE>(p, sb, row, kc, n0 + row, k0 + kc, kt);
    }
  };

  float acc[MI_CNT][4][4];
#pragma unroll
  for (int a = 0; a < MI_CNT; ++a)
#pragma unroll
    for (int b = 0; b < 4; ++b) acc[a][b][0] = acc[a][b][1] = acc[a][b][2] = acc[a][b][3] = 0.0f;

  load_tile(0, 0);
  cp_commit();
  for (int kt = 0; kt < ktiles; ++kt) {
    cp_wait<0>();
    __syncthreads();
    if (kt + 1 < ktiles) load_tile((kt + 1) & 1, kt + 1);
    cp_commit();
    const u16* sa = sm + (kt & 1) * (BM + BN) * GLD;
    const u16* sb = sa + BM * GLD;
#pragma unroll
    for (int kk = 0; kk < GBK / 16; ++kk) {
      u32 af[MI_CNT][4], bfr[4][2];
#pragma unroll
      for (int mi = 0; mi < MI_CNT; ++mi)
        ldsm4(af[mi], sa + (wm * W_MSTEP + mi * 16 + (lane & 15)) * GLD + kk * 16 + (lane >> 4) * 8);
#pragma unroll
      for (int nj = 0; nj < 2; ++nj) {
        u32 r[4];
        ldsm4(r, sb + (wn * 32 + nj * 16 + (lane & 7) + ((lane >> 4) << 3)) * GLD + kk * 16 + ((lane >> 3) & 1) * 8);
        bfr[2 * nj][0] = r[0];
        bfr[2 * nj][1] = r[1];
        bfr[2 * nj + 1][0] = r[2];
        bfr[2 * nj + 1][1] = r[3];
      }
#pragma unroll
      for (int mi = 0; mi < MI_CNT; ++mi)
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) mma16816(acc[mi][ni], af[mi], bfr[ni][0], bfr[ni][1]);
    }
  }

  write_epilogue<MODE, MI_CNT, W_MSTEP>(p, m0, n0, wm, wn, g, tig, acc);
#else
  (void)p;
#endif
}

// Cross-lane LDS visibility barrier after wmma::store_matrix_sync / before cross-lane LDS read.
// On AMD RDNA 3/4 (Wave32), a workgroup-scoped acquire/release fence + wave barrier drains
// pending DS stores (s_waitcnt lgkmcnt(0) on gfx11 / s_wait_dscnt 0 on gfx12) without stalling
// sibling waves; on NVIDIA CUDA, keeps native __syncwarp() untouched.
__device__ __forceinline__ void vis_warp_lds_sync() {
#if Q4_IS_HIP
#  if defined(__HIP_DEVICE_COMPILE__)
  __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup");
  __builtin_amdgcn_wave_barrier();
#  endif
#else
  __syncwarp();
#endif
}

// ---------------------------------------------------------------------------
// K3-Volta/HIP: Native FP16->FP32 WMMA GEMM (64 x 64 x 32, 256 thr = 8 warps = 4x2, SMEM = 16 KiB)
// Runs on Volta V100 (sm_70 HMMA.884), AMD RDNA 3/4 (gfx1100/gfx1201 Wave32 WMMA), and simulation paths!
// Supports DT_BF16, DT_Q8_32, DT_MXFP8 and all 5 fused epilogues.
// ---------------------------------------------------------------------------
template <int MODE, int WTYPE>
__global__ void __launch_bounds__(256) k_gemm_volta(VisGemmArgs p) {
  namespace wmma = nvcuda::wmma;
  constexpr int BM = 64, BN = 64, BK = 32, ST = 40;
  union Sm {
    struct {
      __align__(16) __half sa[BM * ST];
      __align__(16) __half sb[BN * ST];
    } ab;
    __align__(16) float sc[8][16 * 32];
  };
  __shared__ Sm sm;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp >> 1, wn = warp & 1;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
  const int ktiles = (p.K + BK - 1) / BK;

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2];
  wmma::fill_fragment(acc[0], 0.0f);
  wmma::fill_fragment(acc[1], 0.0f);

  const int load_row = tid >> 2;        // 0..63
  const int load_c0  = (tid & 3) * 8;   // 0, 8, 16, 24

  for (int kt = 0; kt < ktiles; ++kt) {
    const int k0 = kt * BK;
    const int gk = k0 + load_c0;
    // Load A [64 x 32] BF16 -> __half
    {
      const int gm = m0 + load_row;
      const bool oka = (gm < p.M) && (gk < p.K);
      const u16* ap = oka ? (p.a + static_cast<size_t>(gm) * p.lda + gk) : nullptr;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        sm.ab.sa[load_row * ST + load_c0 + j] = (oka && (gk + j < p.K)) ? bf2h(ap[j]) : __float2half_rn(0.0f);
      }
    }
    // Load & dequant B [64 x 32] -> __half
    {
      const int gn = n0 + load_row;
      const bool okb = (gn < p.N) && (gk < p.K);
      if constexpr (WTYPE == DT_BF16) {
        const u16* wb = reinterpret_cast<const u16*>(p.w);
        const u16* wp = okb ? (wb + static_cast<size_t>(gn) * p.K + gk) : nullptr;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          sm.ab.sb[load_row * ST + load_c0 + j] = (okb && (gk + j < p.K)) ? bf2h(wp[j]) : __float2half_rn(0.0f);
        }
      } else if constexpr (WTYPE == DT_Q8_32) {
        const int k_blks = p.K >> 5;
        const i8* wq = reinterpret_cast<const i8*>(p.w);
        const __half* sc_ptr = reinterpret_cast<const __half*>(p.scale);
        const float sc = okb ? __half2float(sc_ptr[static_cast<size_t>(gn) * k_blks + kt]) : 0.0f;
        const i8* wp = okb ? (wq + static_cast<size_t>(gn) * p.K + gk) : nullptr;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float v = (okb && (gk + j < p.K)) ? (static_cast<float>(wp[j]) * sc) : 0.0f;
          sm.ab.sb[load_row * ST + load_c0 + j] = __float2half_rn(fminf(fmaxf(v, -65504.0f), 65504.0f));
        }
      } else {
        const int k_blks = p.K >> 5;
        const u8* wq = reinterpret_cast<const u8*>(p.w);
        const u8* sc_ptr = reinterpret_cast<const u8*>(p.scale);
        const u8 eb = okb ? sc_ptr[static_cast<size_t>(gn) * k_blks + kt] : 0u;
        const float sc = okb ? __uint_as_float(static_cast<u32>(eb) << 23) : 0.0f;
        const u8* wp = okb ? (wq + static_cast<size_t>(gn) * p.K + gk) : nullptr;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float v = (okb && (gk + j < p.K)) ? (e4m3_to_f32_scalar(wp[j]) * sc) : 0.0f;
          sm.ab.sb[load_row * ST + load_c0 + j] = __float2half_rn(fminf(fmaxf(v, -65504.0f), 65504.0f));
        }
      }
    }
    __syncthreads();

#pragma unroll
    for (int kk = 0; kk < BK; kk += 16) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb0, fb1;
      wmma::load_matrix_sync(fa, sm.ab.sa + wm * 16 * ST + kk, ST);
      wmma::load_matrix_sync(fb0, sm.ab.sb + (wn * 32 + 0) * ST + kk, ST);
      wmma::load_matrix_sync(fb1, sm.ab.sb + (wn * 32 + 16) * ST + kk, ST);
      wmma::mma_sync(acc[0], fa, fb0, acc[0]);
      wmma::mma_sync(acc[1], fa, fb1, acc[1]);
    }
    __syncthreads();
  }

  float* cw = sm.sc[warp];
  wmma::store_matrix_sync(cw + 0, acc[0], 32, wmma::mem_row_major);
  wmma::store_matrix_sync(cw + 16, acc[1], 32, wmma::mem_row_major);
  vis_warp_lds_sync();

  // All 32 lanes write the warp's 16x32 tile as 16 pairs/row (8 rows/lane).
  const int cp = lane & 15;
  const int r_half = lane >> 4;
  const int c = n0 + wn * 32 + 2 * cp;
#pragma unroll
  for (int rr = 0; rr < 8; ++rr) {
    const int r_loc = r_half * 8 + rr;
    const int r = m0 + wm * 16 + r_loc;
    if (r >= p.M) continue;
    if (c >= p.N) {
      if constexpr (MODE == EP_BIAS_GELU_TANH) {
        if (c < p.ldo) {
          *reinterpret_cast<u32*>(p.oh + static_cast<size_t>(r) * p.ldo + c) = 0u;
        }
      }
      continue;
    }
    float v0 = cw[r_loc * 32 + 2 * cp];
    float v1 = cw[r_loc * 32 + 2 * cp + 1];
    if (p.bias) {
      v0 += bf2f(p.bias[c]);
      v1 += bf2f(p.bias[c + 1]);
    }
    if constexpr (MODE == EP_BIAS_F32) {
      *reinterpret_cast<float2*>(p.of + static_cast<size_t>(r) * p.ldo + c) = make_float2(v0, v1);
    } else if constexpr (MODE == EP_BIAS_BF16) {
      *reinterpret_cast<u32*>(p.oh + static_cast<size_t>(r) * p.ldo + c) = pack2(v0, v1);
    } else if constexpr (MODE == EP_BIAS_RESID) {
      float2* xp = reinterpret_cast<float2*>(p.of + static_cast<size_t>(r) * p.ldo + c);
      float2 x = *xp;
      x.x += v0;
      x.y += v1;
      *xp = x;
    } else if constexpr (MODE == EP_BIAS_GELU_TANH) {
      *reinterpret_cast<u32*>(p.oh + static_cast<size_t>(r) * p.ldo + c) = pack2(gelu_tanh(v0), gelu_tanh(v1));
    } else if constexpr (MODE == EP_BIAS_GELU_ERF) {
      *reinterpret_cast<u32*>(p.oh + static_cast<size_t>(r) * p.ldo + c) = pack2(gelu_erf(v0), gelu_erf(v1));
    }
  }
}

// ---------------------------------------------------------------------------
// K4: Axial 2D RoPE (head_dim=72, 36 H + 36 W, rotate_half) + Transpose + Pad72->80
// ---------------------------------------------------------------------------
struct RopeFreqs {
  float inv_freq[18];  // 10000^(-2k/36) for k=0..17
};

__global__ void __launch_bounds__(64) k_qkv_rope_pack(const u16* qkv, u16* q_pad, u16* k_pad, u16* v_pad,
                                                      int S, int grid_h, int grid_w, RopeFreqs rf) {
  const int s = blockIdx.x;
  const int h = blockIdx.y;
  const int tid = threadIdx.x;

  const u16* row_qkv = qkv + (size_t)s * kVisQkvDim;
  const u16* q_in = row_qkv + h * kVisHeadDim;
  const u16* k_in = row_qkv + kVisHidden + h * kVisHeadDim;
  const u16* v_in = row_qkv + 2 * kVisHidden + h * kVisHeadDim;

  const size_t dst_off = ((size_t)h * S + s) * kVisHeadDimPad;
  u16* q_out = q_pad + dst_off;
  u16* k_out = k_pad + dst_off;
  u16* v_out = v_pad + dst_off;

  if (tid < 36) {
    int r, c;
    patch_rc(s, grid_h, grid_w, &r, &c);
    const float ang = (tid < 18) ? ((float)r * rf.inv_freq[tid]) : ((float)c * rf.inv_freq[tid - 18]);
    float sn, cs;
    sincosf(ang, &sn, &cs);

    const float q0 = bf2f(q_in[tid]);
    const float q1 = bf2f(q_in[tid + 36]);
    q_out[tid]      = f2bf(q0 * cs - q1 * sn);
    q_out[tid + 36] = f2bf(q1 * cs + q0 * sn);

    const float k0 = bf2f(k_in[tid]);
    const float k1 = bf2f(k_in[tid + 36]);
    k_out[tid]      = f2bf(k0 * cs - k1 * sn);
    k_out[tid + 36] = f2bf(k1 * cs + k0 * sn);

    v_out[tid]      = v_in[tid];
    v_out[tid + 36] = v_in[tid + 36];
  } else if (tid < 44) {
    const int p = 72 + (tid - 36);
    q_out[p] = 0;
    k_out[p] = 0;
    v_out[p] = 0;
  }
}

// ---------------------------------------------------------------------------
// K5: Bidirectional FlashAttention (NH=16, HD=72 padded to 80, multi-frame)
// ---------------------------------------------------------------------------
constexpr int AQ = 64, AKT = 64, ALD = kVisHeadDimPad + 8;  // 88 BF16 = 176 bytes/row
constexpr size_t kAttnSmemBytes = (size_t)(AQ + 2 * AKT + 2 * AKT) * ALD * sizeof(u16);  // 56,320 bytes

__global__ void __launch_bounds__(128) k_attn_hd72(const u16* q_pad, const u16* k_pad, const u16* v_pad,
                                                   u16* out, int S, int hw) {
#if Q4_HAS_SM80
  extern __shared__ __align__(16) u16 sm_attn[];
  u16* sq    = sm_attn;
  u16* sk0   = sq + AQ * ALD;
  u16* sk1   = sk0 + AKT * ALD;
  u16* sv0   = sk1 + AKT * ALD;
  u16* sv1   = sv0 + AKT * ALD;
  u16* sk[2] = {sk0, sk1};
  u16* sv[2] = {sv0, sv1};

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, tig = lane & 3;
  const int q0 = blockIdx.x * AQ;
  const int h = blockIdx.y;
  const int frame = blockIdx.z;
  const int f_base = frame * hw;

  const u16* qh = q_pad + ((size_t)h * S + f_base) * kVisHeadDimPad;
  const u16* kh = k_pad + ((size_t)h * S + f_base) * kVisHeadDimPad;
  const u16* vh = v_pad + ((size_t)h * S + f_base) * kVisHeadDimPad;

  // (1 / sqrt(72)) * log2(e)
  constexpr float kScaleLog2 = 0.11785113019775793f * 1.4426950408889634f;
  const float ninf = __int_as_float(0xff800000);

  // Load Q tile: 64 rows x 80 cols = 640 cp16 ops -> 128 threads x 5 iters
#pragma unroll
  for (int it = 0; it < 5; ++it) {
    const int c = tid + it * 128;
    const int row = c / 10;
    const int dc = (c % 10) * 8;
    const bool ok = (q0 + row < hw);
    cp16(sq + row * ALD + dc, ok ? qh + (size_t)(q0 + row) * kVisHeadDimPad + dc : qh, ok);
  }

  auto load_kv = [&](int slot, int kt) {
#pragma unroll
    for (int it = 0; it < 5; ++it) {
      const int c = tid + it * 128;
      const int row = c / 10;
      const int dc = (c % 10) * 8;
      const int key = kt * AKT + row;
      const bool ok = (key < hw);
      const size_t off = (size_t)key * kVisHeadDimPad + dc;
      cp16(sk[slot] + row * ALD + dc, ok ? kh + off : kh, ok);
      cp16(sv[slot] + row * ALD + dc, ok ? vh + off : vh, ok);
    }
  };

  load_kv(0, 0);
  cp_commit();

  const int ntiles = (hw + AKT - 1) / AKT;
  float o[10][4];
#pragma unroll
  for (int k = 0; k < 10; ++k) o[k][0] = o[k][1] = o[k][2] = o[k][3] = 0.0f;
  float m[2] = {ninf, ninf}, l[2] = {0.0f, 0.0f};
  u32 qf[5][4];

  for (int kt = 0; kt < ntiles; ++kt) {
    if (kt + 1 < ntiles) load_kv((kt + 1) & 1, kt + 1);
    cp_commit();
    cp_wait<1>();
    __syncthreads();

    if (kt == 0) {
#pragma unroll
      for (int kk = 0; kk < 5; ++kk)
        ldsm4(qf[kk], sq + (warp * 16 + (lane & 15)) * ALD + kk * 16 + (lane >> 4) * 8);
    }

    const u16* ks = sk[kt & 1];
    const u16* vs = sv[kt & 1];
    float s[8][4];
#pragma unroll
    for (int k = 0; k < 8; ++k) s[k][0] = s[k][1] = s[k][2] = s[k][3] = 0.0f;

    // Q @ K^T over HD_PAD = 80 (5 x 16)
#pragma unroll
    for (int kk = 0; kk < 5; ++kk) {
#pragma unroll
      for (int nj = 0; nj < 4; ++nj) {
        u32 r[4];
        ldsm4(r, ks + (nj * 16 + (lane & 7) + ((lane >> 4) << 3)) * ALD + kk * 16 + ((lane >> 3) & 1) * 8);
        mma16816(s[2 * nj], qf[kk], r[0], r[1]);
        mma16816(s[2 * nj + 1], qf[kk], r[2], r[3]);
      }
    }

    // Online softmax (FP32)
    float mx[2] = {m[0], m[1]};
    const int k0 = kt * AKT;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int key = k0 + nt * 8 + 2 * tig + (e & 1);
        const float v = (key < hw) ? (s[nt][e] * kScaleLog2) : ninf;
        s[nt][e] = v;
        mx[e >> 1] = fmaxf(mx[e >> 1], v);
      }
    }

    float corr[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffffu, mx[r], 1));
      mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffffu, mx[r], 2));
      corr[r] = exp2f(m[r] - mx[r]);
      m[r] = mx[r];
      l[r] *= corr[r];
    }

#pragma unroll
    for (int k = 0; k < 10; ++k) {
      o[k][0] *= corr[0];
      o[k][1] *= corr[0];
      o[k][2] *= corr[1];
      o[k][3] *= corr[1];
    }

#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float pe = exp2f(s[nt][e] - m[e >> 1]);
        s[nt][e] = pe;
        l[e >> 1] += pe;
      }
    }

    // P @ V over AKT = 64 (4 x 16) -> HD_PAD = 80 (5 x 16 -> 10 tiles of 8)
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      u32 a[4];
      a[0] = pack2(s[2 * kk][0], s[2 * kk][1]);
      a[1] = pack2(s[2 * kk][2], s[2 * kk][3]);
      a[2] = pack2(s[2 * kk + 1][0], s[2 * kk + 1][1]);
      a[3] = pack2(s[2 * kk + 1][2], s[2 * kk + 1][3]);
#pragma unroll
      for (int dj = 0; dj < 5; ++dj) {
        u32 r[4];
        ldsm4t(r, vs + (kk * 16 + (lane & 7) + (((lane >> 3) & 1) << 3)) * ALD + dj * 16 + (lane >> 4) * 8);
        mma16816(o[2 * dj], a, r[0], r[1]);
        mma16816(o[2 * dj + 1], a, r[2], r[3]);
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int r = 0; r < 2; ++r) {
    l[r] += __shfl_xor_sync(0xffffffffu, l[r], 1);
    l[r] += __shfl_xor_sync(0xffffffffu, l[r], 2);
  }

  // Write valid 72 dims (dt = 0..8 -> 9 * 8 = 72) to out [S, 1152]
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const int ql = q0 + warp * 16 + g + 8 * r;
    if (ql >= hw) continue;
    const size_t qg = (size_t)f_base + ql;
    const float inv = 1.0f / l[r];
#pragma unroll
    for (int dt = 0; dt < 9; ++dt) {
      *reinterpret_cast<u32*>(out + qg * kVisHidden + h * kVisHeadDim + dt * 8 + 2 * tig) =
          pack2(o[dt][2 * r] * inv, o[dt][2 * r + 1] * inv);
    }
  }
#else
  (void)q_pad; (void)k_pad; (void)v_pad; (void)out; (void)S; (void)hw;
#endif
}

// ---------------------------------------------------------------------------
// K5-Volta/HIP: Native FP16->FP32 WMMA Bidirectional FlashAttention
//   (NH=16, HD=72 padded to 80, multi-frame, 128 thr = 4 warps, static SMEM = 30,976 B <= 64 KiB!)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128) k_attn_hd72_volta(const u16* q_pad, const u16* k_pad, const u16* v_pad,
                                                         u16* out, int S, int hw) {
  namespace wmma = nvcuda::wmma;
  constexpr int VQ = 64, VKT = 32, VLD = kVisHeadDimPad + 8, PST = VKT + 8;  // VLD=88, PST=40
  union Sm {
    struct {
      __align__(16) __half sq[VQ * VLD];                // 64 * 88 * 2 = 11,264 B
      __align__(16) __half skv[VKT * VLD];              // 32 * 88 * 2 =  5,632 B
      __align__(16) float  sw[4][16 * VKT];             // 4 * 16 * 32 * 4 = 8,192 B
      __align__(16) __half pw[4][16 * PST];             // 4 * 16 * 40 * 2 = 5,120 B
    } lp;
    __align__(16) float os[4][16 * kVisHeadDimPad];     // 4 * 16 * 80 * 4 = 20,480 B
  };
  __shared__ Sm sm;
  __shared__ float m_sm[4][16], l_sm[4][16], al_sm[4][16];

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int q0 = blockIdx.x * VQ;
  const int h = blockIdx.y;
  const int frame = blockIdx.z;
  const int f_base = frame * hw;

  const u16* qh = q_pad + (static_cast<size_t>(h) * S + f_base) * kVisHeadDimPad;
  const u16* kh = k_pad + (static_cast<size_t>(h) * S + f_base) * kVisHeadDimPad;
  const u16* vh = v_pad + (static_cast<size_t>(h) * S + f_base) * kVisHeadDimPad;

  constexpr float kScaleLog2 = 0.11785113019775793f * 1.4426950408889634f;
#if Q4_IS_HIP
  const float ninf = -3.402823466e+38f;
#else
  const float ninf = __int_as_float(0xff800000);
#endif

  for (int i = tid; i < VQ * kVisHeadDimPad; i += 128) {
    const int r = i / kVisHeadDimPad;
    const int c = i % kVisHeadDimPad;
    sm.lp.sq[r * VLD + c] = (q0 + r < hw)
        ? bf2h(qh[static_cast<size_t>(q0 + r) * kVisHeadDimPad + c])
        : __float2half_rn(0.0f);
  }
  if (lane < 16) {
    m_sm[warp][lane] = -3.402823466e38f;
    l_sm[warp][lane] = 0.0f;
  }
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> of[5];
#pragma unroll
  for (int d = 0; d < 5; ++d) wmma::fill_fragment(of[d], 0.0f);
  __syncthreads();

  float* sw = sm.lp.sw[warp];
  __half* pw = sm.lp.pw[warp];

  for (int k0 = 0; k0 < hw; k0 += VKT) {
    for (int i = tid; i < VKT * kVisHeadDimPad; i += 128) {
      const int r = i / kVisHeadDimPad;
      const int c = i % kVisHeadDimPad;
      sm.lp.skv[r * VLD + c] = (k0 + r < hw)
          ? bf2h(kh[static_cast<size_t>(k0 + r) * kVisHeadDimPad + c])
          : __float2half_rn(0.0f);
    }
    __syncthreads();

#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      wmma::fragment<wmma::accumulator, 16, 16, 16, float> sa;
      wmma::fill_fragment(sa, 0.0f);
#pragma unroll
      for (int kk = 0; kk < 5; ++kk) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> qa;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> kb;
        wmma::load_matrix_sync(qa, sm.lp.sq + warp * 16 * VLD + kk * 16, VLD);
        wmma::load_matrix_sync(kb, sm.lp.skv + nt * 16 * VLD + kk * 16, VLD);
        wmma::mma_sync(sa, qa, kb, sa);
      }
      wmma::store_matrix_sync(sw + nt * 16, sa, VKT, wmma::mem_row_major);
    }
    vis_warp_lds_sync();

    for (int r = 0; r < 16; ++r) {
      const float s0 = (k0 + lane < hw) ? (sw[r * VKT + lane] * kScaleLog2) : ninf;
      float rmax = fmaxf(m_sm[warp][r], s0);
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, o));
      const float al = exp2f(m_sm[warp][r] - rmax);
      const float p0 = (k0 + lane < hw) ? exp2f(s0 - rmax) : 0.0f;
      float rsum = p0;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) rsum += __shfl_xor_sync(0xffffffffu, rsum, o);
      if (lane == 0) {
        al_sm[warp][r] = al;
        m_sm[warp][r] = rmax;
        l_sm[warp][r] = l_sm[warp][r] * al + rsum;
      }
      pw[r * PST + lane] = __float2half_rn(p0);
    }
    __syncthreads();

    for (int i = tid; i < VKT * kVisHeadDimPad; i += 128) {
      const int r = i / kVisHeadDimPad;
      const int c = i % kVisHeadDimPad;
      sm.lp.skv[r * VLD + c] = (k0 + r < hw)
          ? bf2h(vh[static_cast<size_t>(k0 + r) * kVisHeadDimPad + c])
          : __float2half_rn(0.0f);
    }
    __syncthreads();

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> pa[2];
    wmma::load_matrix_sync(pa[0], pw + 0, PST);
    wmma::load_matrix_sync(pa[1], pw + 16, PST);
#pragma unroll
    for (int dn = 0; dn < 5; ++dn) {
      wmma::store_matrix_sync(sw, of[dn], 16, wmma::mem_row_major);
      vis_warp_lds_sync();
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int idx = i * 32 + lane;
        sw[idx] *= al_sm[warp][idx >> 4];
      }
      vis_warp_lds_sync();
      wmma::load_matrix_sync(of[dn], sw, 16, wmma::mem_row_major);
      vis_warp_lds_sync();
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> vb;
        wmma::load_matrix_sync(vb, sm.lp.skv + kk * 16 * VLD + dn * 16, VLD);
        wmma::mma_sync(of[dn], pa[kk], vb, of[dn]);
      }
    }
    __syncthreads();
  }

  float* ob = sm.os[warp];
#pragma unroll
  for (int dn = 0; dn < 5; ++dn) {
    wmma::store_matrix_sync(ob + dn * 16, of[dn], kVisHeadDimPad, wmma::mem_row_major);
  }
  vis_warp_lds_sync();

  for (int r = 0; r < 16; ++r) {
    const int ql = q0 + warp * 16 + r;
    if (ql >= hw) continue;
    const size_t qg = static_cast<size_t>(f_base) + ql;
    const float inv = (l_sm[warp][r] > 0.0f) ? (1.0f / l_sm[warp][r]) : 0.0f;
    u32* dst32 = reinterpret_cast<u32*>(out + qg * kVisHidden + h * kVisHeadDim);
    dst32[lane] = pack2(ob[r * kVisHeadDimPad + 2 * lane] * inv,
                        ob[r * kVisHeadDimPad + 2 * lane + 1] * inv);
    if (lane < 4) {
      const int p = 32 + lane;
      dst32[p] = pack2(ob[r * kVisHeadDimPad + 2 * p] * inv,
                       ob[r * kVisHeadDimPad + 2 * p + 1] * inv);
    }
  }
}

// ---------------------------------------------------------------------------
// Weight descriptors & Engine Impl
// ---------------------------------------------------------------------------
struct LinearWeight {
  const void* w = nullptr;
  const void* scale = nullptr;
  const u16* bias = nullptr;
  int dtype = DT_BF16;
  int N = 0;
  int K = 0;
};

struct BlockWeights {
  const u16* norm1_w = nullptr;
  const u16* norm1_b = nullptr;
  const u16* norm2_w = nullptr;
  const u16* norm2_b = nullptr;
  LinearWeight qkv;
  LinearWeight proj;
  LinearWeight fc1;
  LinearWeight fc2;
};

}  // namespace

struct Qwen4VisionEngine::Impl {
  bool loaded = false;
  bool use_volta = false;
  std::string mode_str;
  int inter_stride = kVisInter;
  float eps = 1e-6f;
  RopeFreqs rope_freqs{};

  // Device weights (single contiguous allocation)
  u8* d_weights = nullptr;
  size_t weight_bytes = 0;

  LinearWeight patch_proj;
  const u16* pos_embed = nullptr;
  BlockWeights blocks[kVisDepth];
  const u16* merger_norm_w = nullptr;
  const u16* merger_norm_b = nullptr;
  LinearWeight merger_fc1;
  LinearWeight merger_fc2;

  // Device scratch (automatically grows if S > cap_patches)
  int cap_patches = 0;
  size_t scratch_bytes = 0;
  float* d_x = nullptr;        // [S, 1152] FP32 residual stream
  u16*   d_lnb = nullptr;      // [S, 1152] BF16 norm / attn output
  u16*   d_qkv = nullptr;      // [S, 3456] BF16 QKV
  u16*   d_qpad = nullptr;     // [16, S, 80] BF16
  u16*   d_kpad = nullptr;     // [16, S, 80] BF16
  u16*   d_vpad = nullptr;     // [16, S, 80] BF16
  u16*   d_mlp = nullptr;      // [S, 4320] BF16 (shared with patch input [S,1536] & merger [S/4,4608])
  float* d_in_f32 = nullptr;   // [S, 1536] FP32 H2D staging
  u8*    d_rgb_u8 = nullptr;   // H2D uint8 RGB staging
  size_t cap_rgb_bytes = 0;

  // Optional debug capture
  bool capture = false;
  int last_S = 0;
  float* d_cap_patch = nullptr;
  float* d_cap_pos = nullptr;
  float* d_cap_blk0 = nullptr;
  float* d_cap_blk26 = nullptr;

  void free_scratch() {
    auto freep = [](auto*& p) { if (p) { (void)cudaFree(p); p = nullptr; } };
    freep(d_x);
    freep(d_lnb);
    freep(d_qkv);
    freep(d_qpad);
    freep(d_kpad);
    freep(d_vpad);
    freep(d_mlp);
    freep(d_in_f32);
    freep(d_rgb_u8);
    freep(d_cap_patch);
    freep(d_cap_pos);
    freep(d_cap_blk0);
    freep(d_cap_blk26);
    cap_patches = 0;
    cap_rgb_bytes = 0;
    scratch_bytes = 0;
  }

  void unload() {
    free_scratch();
    if (d_weights) { (void)cudaFree(d_weights); d_weights = nullptr; }
    weight_bytes = 0;
    loaded = false;
    mode_str.clear();
  }

  bool ensure_scratch(int S, std::string* err) {
    if (S <= cap_patches && (!capture || d_cap_patch != nullptr)) return true;
    int new_cap = std::max(S, cap_patches);
    free_scratch();

    const size_t s_x     = (size_t)new_cap * kVisHidden * sizeof(float);
    const size_t s_lnb   = (size_t)new_cap * kVisHidden * sizeof(u16);
    const size_t s_qkv   = (size_t)new_cap * kVisQkvDim * sizeof(u16);
    const size_t s_qkvp  = (size_t)kVisHeads * new_cap * kVisHeadDimPad * sizeof(u16);
    const size_t s_mlp   = (size_t)new_cap * kVisInterPad * sizeof(u16);
    const size_t s_inf32 = (size_t)new_cap * kVisPatchDim * sizeof(float);
    const size_t s_cap   = capture ? s_x : 0;

    auto alloc = [&](void** p, size_t nbytes) -> bool {
      if (!nbytes) return true;
      cudaError_t ce = cudaMalloc(p, nbytes);
      if (ce != cudaSuccess) {
        if (err) *err = std::string("cudaMalloc scratch failed: ") + cudaGetErrorString(ce);
        return false;
      }
      scratch_bytes += nbytes;
      return true;
    };

    if (!alloc((void**)&d_x, s_x) ||
        !alloc((void**)&d_lnb, s_lnb) ||
        !alloc((void**)&d_qkv, s_qkv) ||
        !alloc((void**)&d_qpad, s_qkvp) ||
        !alloc((void**)&d_kpad, s_qkvp) ||
        !alloc((void**)&d_vpad, s_qkvp) ||
        !alloc((void**)&d_mlp, s_mlp) ||
        !alloc((void**)&d_in_f32, s_inf32) ||
        !alloc((void**)&d_cap_patch, s_cap) ||
        !alloc((void**)&d_cap_pos, s_cap) ||
        !alloc((void**)&d_cap_blk0, s_cap) ||
        !alloc((void**)&d_cap_blk26, s_cap)) {
      free_scratch();
      return false;
    }
    cap_patches = new_cap;
    return true;
  }

  bool ensure_rgb_buf(size_t nbytes, std::string* err) {
    if (nbytes <= cap_rgb_bytes) return true;
    if (d_rgb_u8) { (void)cudaFree(d_rgb_u8); d_rgb_u8 = nullptr; scratch_bytes -= cap_rgb_bytes; cap_rgb_bytes = 0; }
    cudaError_t ce = cudaMalloc((void**)&d_rgb_u8, nbytes);
    if (ce != cudaSuccess) {
      if (err) *err = std::string("cudaMalloc rgb failed: ") + cudaGetErrorString(ce);
      return false;
    }
    cap_rgb_bytes = nbytes;
    scratch_bytes += nbytes;
    return true;
  }

  template <int MODE>
  void launch_gemm(const LinearWeight& lw, const u16* a, int M, int lda, float* of, u16* oh,
                   int ldo, cudaStream_t stream) {
    VisGemmArgs p{};
    p.a = a;
    p.w = lw.w;
    p.scale = lw.scale;
    p.bias = lw.bias;
    p.of = of;
    p.oh = oh;
    p.M = M;
    p.N = lw.N;
    p.K = lw.K;
    p.lda = lda;
    p.ldo = ldo;
    const int n_eff = std::max(lw.N, (MODE == EP_BIAS_GELU_TANH) ? ldo : lw.N);
    if (use_volta) {
      dim3 grid((n_eff + 63) / 64, (M + 63) / 64);
      if (lw.dtype == DT_BF16)       k_gemm_volta<MODE, DT_BF16><<<grid, 256, 0, stream>>>(p);
      else if (lw.dtype == DT_Q8_32) k_gemm_volta<MODE, DT_Q8_32><<<grid, 256, 0, stream>>>(p);
      else                           k_gemm_volta<MODE, DT_MXFP8><<<grid, 256, 0, stream>>>(p);
      return;
    }
    const int blk_128 = ((n_eff + 127) / 128) * ((M + 127) / 128);
    const int blk_64  = ((n_eff + 63) / 64) * ((M + 63) / 64);

    if (M <= 256 || (blk_64 < 170 && M <= 512)) {
      dim3 grid((n_eff + 63) / 64, (M + 31) / 32);
      if (lw.dtype == DT_BF16)       k_gemm_small<MODE, DT_BF16, 32><<<grid, 128, 0, stream>>>(p);
      else if (lw.dtype == DT_Q8_32) k_gemm_small<MODE, DT_Q8_32, 32><<<grid, 128, 0, stream>>>(p);
      else                           k_gemm_small<MODE, DT_MXFP8, 32><<<grid, 128, 0, stream>>>(p);
    } else if (blk_128 < 256) {
      dim3 grid((n_eff + 63) / 64, (M + 63) / 64);
      if (lw.dtype == DT_BF16)       k_gemm_small<MODE, DT_BF16, 64><<<grid, 128, 0, stream>>>(p);
      else if (lw.dtype == DT_Q8_32) k_gemm_small<MODE, DT_Q8_32, 64><<<grid, 128, 0, stream>>>(p);
      else                           k_gemm_small<MODE, DT_MXFP8, 64><<<grid, 128, 0, stream>>>(p);
    } else {
      dim3 grid((n_eff + GBN - 1) / GBN, (M + GBM - 1) / GBM);
      if (lw.dtype == DT_BF16)       k_gemm<MODE, DT_BF16><<<grid, 256, 0, stream>>>(p);
      else if (lw.dtype == DT_Q8_32) k_gemm<MODE, DT_Q8_32><<<grid, 256, 0, stream>>>(p);
      else                           k_gemm<MODE, DT_MXFP8><<<grid, 256, 0, stream>>>(p);
    }
  }

  bool run_tower_from_bf16_patches(const u16* d_patches_bf16, int grid_t, int grid_h, int grid_w,
                                   u16* d_out_bf16, cudaStream_t stream, std::string* err) {
    const int hw = grid_h * grid_w;
    const int S = grid_t * hw;
    const int N_vis = S / 4;
    last_S = S;

    // 1. Patch Embed: [S, 1536] -> [S, 1152] (FP32)
    launch_gemm<EP_BIAS_F32>(patch_proj, d_patches_bf16, S, kVisPatchDim, d_x, nullptr, kVisHidden, stream);
    if (capture && d_cap_patch) {
      (void)cudaMemcpyAsync(d_cap_patch, d_x, (size_t)S * kVisHidden * sizeof(float), cudaMemcpyDeviceToDevice, stream);
    }

    // 2. Bilinear 48x48 Pos Embed (align_corners=True)
    k_add_pos_embed<<<S, 288, 0, stream>>>(d_x, pos_embed, grid_h, grid_w);
    if (capture && d_cap_pos) {
      (void)cudaMemcpyAsync(d_cap_pos, d_x, (size_t)S * kVisHidden * sizeof(float), cudaMemcpyDeviceToDevice, stream);
    }

    // 3. 27 ViT Blocks
    const dim3 rope_grid(S, kVisHeads);
    const dim3 attn_grid((hw + AQ - 1) / AQ, kVisHeads, grid_t);

    for (int l = 0; l < kVisDepth; ++l) {
      const BlockWeights& b = blocks[l];

      // norm1 -> qkv -> rope + pad80 -> bidirectional FlashAttn -> proj + resid
      k_layernorm_1152<<<S, 288, 0, stream>>>(d_x, b.norm1_w, b.norm1_b, eps, d_lnb);
      launch_gemm<EP_BIAS_BF16>(b.qkv, d_lnb, S, kVisHidden, nullptr, d_qkv, kVisQkvDim, stream);
      k_qkv_rope_pack<<<rope_grid, 64, 0, stream>>>(d_qkv, d_qpad, d_kpad, d_vpad, S, grid_h, grid_w, rope_freqs);
      if (use_volta) {
        k_attn_hd72_volta<<<attn_grid, 128, 0, stream>>>(d_qpad, d_kpad, d_vpad, d_lnb, S, hw);
      } else {
        k_attn_hd72<<<attn_grid, 128, kAttnSmemBytes, stream>>>(d_qpad, d_kpad, d_vpad, d_lnb, S, hw);
      }
      launch_gemm<EP_BIAS_RESID>(b.proj, d_lnb, S, kVisHidden, d_x, nullptr, kVisHidden, stream);

      // norm2 -> fc1 (gelu_pytorch_tanh) -> fc2 + resid
      k_layernorm_1152<<<S, 288, 0, stream>>>(d_x, b.norm2_w, b.norm2_b, eps, d_lnb);
      launch_gemm<EP_BIAS_GELU_TANH>(b.fc1, d_lnb, S, kVisHidden, nullptr, d_mlp, inter_stride, stream);
      launch_gemm<EP_BIAS_RESID>(b.fc2, d_mlp, S, inter_stride, d_x, nullptr, kVisHidden, stream);

      if (capture) {
        if (l == 0 && d_cap_blk0) {
          (void)cudaMemcpyAsync(d_cap_blk0, d_x, (size_t)S * kVisHidden * sizeof(float), cudaMemcpyDeviceToDevice, stream);
        } else if (l == kVisDepth - 1 && d_cap_blk26) {
          (void)cudaMemcpyAsync(d_cap_blk26, d_x, (size_t)S * kVisHidden * sizeof(float), cudaMemcpyDeviceToDevice, stream);
        }
      }
    }

    // 4. 2x2 Patch Merger:
    //    merger.norm (H=1152) -> view [N_vis, 4608] -> linear_fc1 + exact GELU -> linear_fc2 -> d_out_bf16 [N_vis, 2048]
    k_layernorm_1152<<<S, 288, 0, stream>>>(d_x, merger_norm_w, merger_norm_b, eps, d_lnb);
    launch_gemm<EP_BIAS_GELU_ERF>(merger_fc1, d_lnb, N_vis, kVisMergedDim, nullptr, d_mlp, kVisMergedDim, stream);
    launch_gemm<EP_BIAS_BF16>(merger_fc2, d_mlp, N_vis, kVisMergedDim, nullptr, d_out_bf16, kVisOutDim, stream);

    cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
      if (err) *err = std::string("CUDA kernel launch error: ") + cudaGetErrorString(ce);
      return false;
    }
    return true;
  }
};

// ---------------------------------------------------------------------------
// Public API implementation
// ---------------------------------------------------------------------------
Qwen4VisionEngine::Qwen4VisionEngine() : impl_(std::make_unique<Impl>()) {}
Qwen4VisionEngine::~Qwen4VisionEngine() { unload(); }

bool Qwen4VisionEngine::load(const std::string& yskn_path, int initial_max_patches,
                             cudaStream_t stream, std::string* err) {
  unload();

  VisMmap mf;
  if (!mf.open(yskn_path, err)) return false;

  if (mf.size < 32 || std::memcmp(mf.base, "YQV4", 4) != 0) {
    if (err) *err = "Invalid YQV4 magic in: " + yskn_path;
    return false;
  }
  u32 ver = 0;
  uint64_t jlen = 0, data_off = 0, data_sz = 0;
  std::memcpy(&ver, mf.base + 4, 4);
  std::memcpy(&jlen, mf.base + 8, 8);
  std::memcpy(&data_off, mf.base + 16, 8);
  std::memcpy(&data_sz, mf.base + 24, 8);
  if (ver != 1 || 32 + jlen > mf.size || data_off + data_sz > mf.size) {
    if (err) *err = "Corrupt or unsupported YQV4 header: " + yskn_path;
    return false;
  }

  nlohmann::json root;
  try {
    root = nlohmann::json::parse(mf.base + 32, mf.base + 32 + jlen);
  } catch (const std::exception& ex) {
    if (err) *err = std::string("YQV4 JSON parse error: ") + ex.what();
    return false;
  }

  const auto& meta = root.at("model");
  if (meta.value("kind", "") != "qwen4_moe_vision" ||
      meta.value("depth", 0) != kVisDepth ||
      meta.value("hidden_size", 0) != kVisHidden ||
      meta.value("intermediate_size", 0) != kVisInter ||
      meta.value("num_heads", 0) != kVisHeads ||
      meta.value("out_hidden_size", 0) != kVisOutDim) {
    if (err) *err = "Incompatible Qwen4 vision config in YQV4 header";
    return false;
  }

  impl_->mode_str = meta.value("mode", "bf16");
  impl_->inter_stride = meta.value("intermediate_padded", kVisInter);
  impl_->eps = meta.value("eps", 1e-6f);
  const double rope_theta = meta.value("rope_theta", 10000.0);
  for (int k = 0; k < 18; ++k) {
    impl_->rope_freqs.inv_freq[k] = static_cast<float>(1.0 / std::pow(rope_theta, (2.0 * k) / 36.0));
  }

  // Select Volta/AMD WMMA path vs sm_80+ BF16 TC path at runtime
#if defined(YSKN_HIP_RDNA4)
  impl_->use_volta = true;   // see Q4_HAS_SM80 above
#else
  impl_->use_volta = !q4_runtime_has_sm80(k_gemm<EP_BIAS_F32, DT_BF16>);
#endif
  cudaError_t ce = cudaSuccess;
  if (!impl_->use_volta) {
    // Configure dynamic shared memory for FlashAttention (56,320 bytes > 48 KB default)
    ce = cudaFuncSetAttribute(k_attn_hd72, cudaFuncAttributeMaxDynamicSharedMemorySize,
                              static_cast<int>(kAttnSmemBytes));
    if (ce != cudaSuccess) {
      if (err) *err = std::string("cudaFuncSetAttribute(k_attn_hd72) failed: ") + cudaGetErrorString(ce);
      return false;
    }
  }

  // Single contiguous copy of the entire 64B-aligned payload block to GPU!
  ce = cudaMalloc((void**)&impl_->d_weights, static_cast<size_t>(data_sz));
  if (ce != cudaSuccess) {
    if (err) *err = std::string("cudaMalloc weights failed: ") + cudaGetErrorString(ce);
    return false;
  }
  impl_->weight_bytes = static_cast<size_t>(data_sz);
  ce = q4_h2d_staged(impl_->d_weights, mf.base + data_off, static_cast<size_t>(data_sz), stream);
  if (ce != cudaSuccess || cudaStreamSynchronize(stream) != cudaSuccess) {
    if (err) *err = std::string("Weight H2D copy failed: ") + cudaGetErrorString(cudaGetLastError());
    unload();
    return false;
  }

  // Index tensor descriptors
  struct TDesc {
    int dtype = 0;
    std::vector<int> shape;
    uint64_t offset = 0;
    uint64_t scale_offset = 0;
    bool has_scale = false;
  };
  std::unordered_map<std::string, TDesc> tmap;
  for (const auto& t : root.at("tensors")) {
    TDesc d;
    d.dtype = t.at("dtype").get<int>();
    d.shape = t.at("shape").get<std::vector<int>>();
    d.offset = t.at("offset").get<uint64_t>();
    if (t.contains("scale_offset")) {
      d.scale_offset = t.at("scale_offset").get<uint64_t>();
      d.has_scale = true;
    }
    tmap.emplace(t.at("name").get<std::string>(), std::move(d));
  }

  auto dev_ptr = [&](uint64_t abs_off) -> const u8* {
    return impl_->d_weights + (abs_off - data_off);
  };
  auto get_bf16 = [&](const std::string& name) -> const u16* {
    auto it = tmap.find(name);
    if (it == tmap.end() || it->second.dtype != DT_BF16) {
      throw std::runtime_error("Missing or non-BF16 tensor: " + name);
    }
    return reinterpret_cast<const u16*>(dev_ptr(it->second.offset));
  };
  auto get_linear = [&](const std::string& prefix) -> LinearWeight {
    auto itw = tmap.find(prefix + ".weight");
    if (itw == tmap.end()) throw std::runtime_error("Missing weight: " + prefix + ".weight");
    LinearWeight lw{};
    lw.dtype = itw->second.dtype;
    lw.N = itw->second.shape.at(0);
    lw.K = itw->second.shape.at(1);
    lw.w = dev_ptr(itw->second.offset);
    if (itw->second.has_scale) lw.scale = dev_ptr(itw->second.scale_offset);
    lw.bias = get_bf16(prefix + ".bias");
    return lw;
  };

  try {
    impl_->patch_proj = get_linear("patch_embed.proj");
    impl_->pos_embed  = get_bf16("pos_embed.weight");
    for (int l = 0; l < kVisDepth; ++l) {
      const std::string pf = "blocks." + std::to_string(l);
      BlockWeights& b = impl_->blocks[l];
      b.norm1_w = get_bf16(pf + ".norm1.weight");
      b.norm1_b = get_bf16(pf + ".norm1.bias");
      b.norm2_w = get_bf16(pf + ".norm2.weight");
      b.norm2_b = get_bf16(pf + ".norm2.bias");
      b.qkv     = get_linear(pf + ".attn.qkv");
      b.proj    = get_linear(pf + ".attn.proj");
      b.fc1     = get_linear(pf + ".mlp.linear_fc1");
      b.fc2     = get_linear(pf + ".mlp.linear_fc2");
    }
    impl_->merger_norm_w = get_bf16("merger.norm.weight");
    impl_->merger_norm_b = get_bf16("merger.norm.bias");
    impl_->merger_fc1    = get_linear("merger.linear_fc1");
    impl_->merger_fc2    = get_linear("merger.linear_fc2");
  } catch (const std::exception& ex) {
    if (err) *err = ex.what();
    unload();
    return false;
  }

  if (initial_max_patches > 0 && !impl_->ensure_scratch(initial_max_patches, err)) {
    unload();
    return false;
  }

  impl_->loaded = true;
  return true;
}

void Qwen4VisionEngine::unload() { impl_->unload(); }
bool Qwen4VisionEngine::is_loaded() const { return impl_->loaded; }
std::string Qwen4VisionEngine::mode() const { return impl_->mode_str; }
size_t Qwen4VisionEngine::weight_bytes() const { return impl_->weight_bytes; }
size_t Qwen4VisionEngine::scratch_bytes() const { return impl_->scratch_bytes; }
void Qwen4VisionEngine::set_capture(bool on) { impl_->capture = on; }

static bool validate_grid(int grid_t, int grid_h, int grid_w, std::string* err) {
  if (grid_t <= 0 || grid_h <= 0 || grid_w <= 0 || (grid_h & 1) || (grid_w & 1)) {
    if (err) *err = "Invalid grid_thw (grid_h and grid_w must be positive even integers)";
    return false;
  }
  const int64_t hw64 = static_cast<int64_t>(grid_h) * static_cast<int64_t>(grid_w);
  if (hw64 <= 0 || hw64 > std::numeric_limits<int>::max() / static_cast<int64_t>(grid_t)) {
    if (err) *err = "Invalid grid_thw (patch count overflows 32-bit int)";
    return false;
  }
  const size_t s_uz = static_cast<size_t>(hw64 * static_cast<int64_t>(grid_t));
  if (s_uz > std::numeric_limits<size_t>::max() / (static_cast<size_t>(kVisPatchDim) * sizeof(float))) {
    if (err) *err = "Invalid grid_thw (patch byte size overflow)";
    return false;
  }
  return true;
}

bool Qwen4VisionEngine::encode_image(const float* rgb_patches_f32, int grid_t, int grid_h, int grid_w,
                                     uint16_t* d_out_bf16, bool is_device_input,
                                     cudaStream_t stream, std::string* err) {
  if (!impl_->loaded) { if (err) *err = "Qwen4VisionEngine not loaded"; return false; }
  if (!rgb_patches_f32 || !d_out_bf16) { if (err) *err = "Null input/output pointer"; return false; }
  if (!validate_grid(grid_t, grid_h, grid_w, err)) return false;

  const int S = grid_t * grid_h * grid_w;
  if (!impl_->ensure_scratch(S, err)) return false;

  const float* d_src = rgb_patches_f32;
  if (!is_device_input) {
    cudaError_t ce = cudaMemcpyAsync(impl_->d_in_f32, rgb_patches_f32,
                                     (size_t)S * kVisPatchDim * sizeof(float),
                                     cudaMemcpyHostToDevice, stream);
    if (ce != cudaSuccess) {
      if (err) *err = std::string("H2D patch copy failed: ") + cudaGetErrorString(ce);
      return false;
    }
    d_src = impl_->d_in_f32;
  }

  // Convert FP32 patches -> BF16 into d_mlp (reused before block loop)
  const size_t n2 = ((size_t)S * kVisPatchDim) / 2;
  k_f32_to_bf16<<<512, 256, 0, stream>>>(d_src, impl_->d_mlp, n2);
  return impl_->run_tower_from_bf16_patches(impl_->d_mlp, grid_t, grid_h, grid_w, d_out_bf16, stream, err);
}

bool Qwen4VisionEngine::encode_image_bf16(const uint16_t* rgb_patches_bf16, int grid_t, int grid_h, int grid_w,
                                          uint16_t* d_out_bf16, bool is_device_input,
                                          cudaStream_t stream, std::string* err) {
  if (!impl_->loaded) { if (err) *err = "Qwen4VisionEngine not loaded"; return false; }
  if (!rgb_patches_bf16 || !d_out_bf16) { if (err) *err = "Null input/output pointer"; return false; }
  if (!validate_grid(grid_t, grid_h, grid_w, err)) return false;

  const int S = grid_t * grid_h * grid_w;
  if (!impl_->ensure_scratch(S, err)) return false;

  const u16* d_src = rgb_patches_bf16;
  if (!is_device_input) {
    cudaError_t ce = cudaMemcpyAsync(impl_->d_mlp, rgb_patches_bf16,
                                     (size_t)S * kVisPatchDim * sizeof(u16),
                                     cudaMemcpyHostToDevice, stream);
    if (ce != cudaSuccess) {
      if (err) *err = std::string("H2D BF16 patch copy failed: ") + cudaGetErrorString(ce);
      return false;
    }
    d_src = impl_->d_mlp;
  }
  return impl_->run_tower_from_bf16_patches(d_src, grid_t, grid_h, grid_w, d_out_bf16, stream, err);
}

bool Qwen4VisionEngine::encode_rgb_u8(const uint8_t* rgb_frames_u8, int n_frames, int height_px, int width_px,
                                      uint16_t* d_out_bf16, bool is_device_input,
                                      cudaStream_t stream, std::string* err) {
  if (!impl_->loaded) { if (err) *err = "Qwen4VisionEngine not loaded"; return false; }
  if (!rgb_frames_u8 || !d_out_bf16) { if (err) *err = "Null input/output pointer"; return false; }
  if (n_frames <= 0 || height_px <= 0 || width_px <= 0 || (height_px % 32) != 0 || (width_px % 32) != 0) {
    if (err) *err = "encode_rgb_u8 requires positive n_frames and height/width multiples of 32";
    return false;
  }

  const int grid_t = (n_frames + 1) / 2;
  const int grid_h = height_px / kVisPatch;
  const int grid_w = width_px / kVisPatch;
  if (!validate_grid(grid_t, grid_h, grid_w, err)) return false;
  const int S = static_cast<int>(static_cast<int64_t>(grid_t) * static_cast<int64_t>(grid_h) * static_cast<int64_t>(grid_w));
  if (!impl_->ensure_scratch(S, err)) return false;

  const u8* d_rgb = rgb_frames_u8;
  if (!is_device_input) {
    const uint64_t hw_px = static_cast<uint64_t>(height_px) * static_cast<uint64_t>(width_px);
    if (hw_px > std::numeric_limits<size_t>::max() / (static_cast<uint64_t>(n_frames) * 3ull)) {
      if (err) *err = "encode_rgb_u8 frame byte count overflow";
      return false;
    }
    const size_t nbytes = static_cast<size_t>(hw_px * static_cast<uint64_t>(n_frames) * 3ull);
    if (!impl_->ensure_rgb_buf(nbytes, err)) return false;
    cudaError_t ce = cudaMemcpyAsync(impl_->d_rgb_u8, rgb_frames_u8, nbytes, cudaMemcpyHostToDevice, stream);
    if (ce != cudaSuccess) {
      if (err) *err = std::string("H2D RGB copy failed: ") + cudaGetErrorString(ce);
      return false;
    }
    d_rgb = impl_->d_rgb_u8;
  }

  k_patchify_u8<<<S, 256, 0, stream>>>(d_rgb, n_frames, height_px, width_px, grid_h, grid_w, impl_->d_mlp);
  return impl_->run_tower_from_bf16_patches(impl_->d_mlp, grid_t, grid_h, grid_w, d_out_bf16, stream, err);
}

bool Qwen4VisionEngine::copy_stage_f32(const std::string& stage_name, std::vector<float>& out,
                                       cudaStream_t stream, std::string* err) const {
  if (!impl_->loaded || impl_->last_S <= 0) {
    if (err) *err = "No encode result available";
    return false;
  }
  const float* src = nullptr;
  if (stage_name == "patch_embed") src = impl_->d_cap_patch;
  else if (stage_name == "after_pos") src = impl_->d_cap_pos;
  else if (stage_name == "block_0") src = impl_->d_cap_blk0;
  else if (stage_name == "block_26") src = impl_->d_cap_blk26;
  if (!src) {
    if (err) *err = "Stage not captured: " + stage_name;
    return false;
  }
  const size_t count = (size_t)impl_->last_S * kVisHidden;
  out.resize(count);
  cudaError_t ce = cudaMemcpyAsync(out.data(), src, count * sizeof(float), cudaMemcpyDeviceToHost, stream);
  if (ce != cudaSuccess || cudaStreamSynchronize(stream) != cudaSuccess) {
    if (err) *err = std::string("Stage D2H failed: ") + cudaGetErrorString(cudaGetLastError());
    return false;
  }
  return true;
}

}  // namespace yskn_q4
