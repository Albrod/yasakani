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
#include "q4_h2d_stage.hpp"
#include "q4_utf8_path.hpp"
#ifndef Q4_IS_HIP
#if defined(__HIP_PLATFORM_AMD__) || defined(YSKN_HIP) || defined(__HIPCC__)
#define Q4_IS_HIP 1
#else
#define Q4_IS_HIP 0
#endif
#endif
#ifndef Q4_NO_PTX
#if Q4_IS_HIP || defined(YSKN_FORCE_AMD_SIM_PATH)
#define Q4_NO_PTX 1
#else
#define Q4_NO_PTX 0
#endif
#endif
#ifndef Q4_PORTABLE_BF16
#if Q4_IS_HIP || defined(YSKN_FORCE_SM70_PATH) || defined(YSKN_FORCE_AMD_SIM_PATH) || \
    (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800))
#define Q4_PORTABLE_BF16 1
#else
#define Q4_PORTABLE_BF16 0
#endif
#endif
#ifndef Q4_HAS_SM80
#if !Q4_NO_PTX && !defined(YSKN_FORCE_SM70_PATH) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
#define Q4_HAS_SM80 1
#else
#define Q4_HAS_SM80 0
#endif
#endif
#ifndef Q4_HAS_SM90
#if !Q4_NO_PTX && !defined(YSKN_FORCE_SM70_PATH) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
#define Q4_HAS_SM90 1
#else
#define Q4_HAS_SM90 0
#endif
#endif
#ifndef Q4_HAS_SM120
#if !Q4_NO_PTX && !defined(YSKN_FORCE_SM70_PATH) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
#define Q4_HAS_SM120 1
#else
#define Q4_HAS_SM120 0
#endif
#endif
#if !Q4_IS_HIP
#include <cuda_fp4.h>
#endif

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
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

#if Q4_IS_HIP
// On AMD RDNA 3/4 (max 16 Wave32/CU), CUDA-tuned minBlocksPerSM hints (e.g. 16x2=32 waves)
// exceed hardware wave limits and force hipcc/LLVM into aggressive VGPR spilling.
#  define DFL_LAUNCH_BOUNDS(thr, minblk) __launch_bounds__(thr)
#else
#  define DFL_LAUNCH_BOUNDS(thr, minblk) __launch_bounds__(thr, minblk)
#endif

// Per-instance device buffer registry for RoPE inverse frequencies (eliminates anonymous-namespace
// __constant__ + cudaMemcpyToSymbol static-symbol lookup flakiness on ROCm HIP).
std::mutex g_rope_inv_mu;
std::unordered_map<const Q4DFlash2*, const float*> g_rope_inv_map;

static void dfl_set_rope_inv(const Q4DFlash2* self, const float* dev_ptr) {
  std::lock_guard<std::mutex> lk(g_rope_inv_mu);
  g_rope_inv_map[self] = dev_ptr;
}

static const float* dfl_get_rope_inv(const Q4DFlash2* self) {
  std::lock_guard<std::mutex> lk(g_rope_inv_mu);
  auto it = g_rope_inv_map.find(self);
  return (it != g_rope_inv_map.end()) ? it->second : nullptr;
}

static void dfl_erase_rope_inv(const Q4DFlash2* self) {
  std::lock_guard<std::mutex> lk(g_rope_inv_mu);
  g_rope_inv_map.erase(self);
}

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
    const std::wstring wpath = yskn_q4_path::utf8_to_wide(path);
    hFile = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                        FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (hFile == INVALID_HANDLE_VALUE) throw std::runtime_error("Q4DFlash2: cannot open " + path);
    LARGE_INTEGER li{};
    if (!GetFileSizeEx(hFile, &li) || li.QuadPart <= 0) {
      close();
      throw std::runtime_error("Q4DFlash2: empty file " + path);
    }
    size = static_cast<size_t>(li.QuadPart);
    hMap = CreateFileMappingW(hFile, nullptr, PAGE_READONLY, 0, 0, nullptr);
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
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
      close();
      throw std::runtime_error("Q4DFlash2: fstat failed or empty file " + path);
    }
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
#if Q4_IS_HIP
  return -3.402823466e+38f;  // -FLT_MAX: avoids (-inf) - (-inf) = NaN under fast-math on AMD HIP
#else
  return __uint_as_float(0xFF800000u);
#endif
}

__device__ __forceinline__ float bf2f(uint16_t u) {
  return __uint_as_float(static_cast<uint32_t>(u) << 16);
}

__device__ __forceinline__ uint16_t f2bf(float f) {
#if Q4_PORTABLE_BF16
  uint32_t u = __float_as_uint(f);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
#else
  return __bfloat16_as_ushort(__float2bfloat16_rn(f));
#endif
}

__device__ __forceinline__ float dfl_ldca_f32(const float* p) {
#if !Q4_NO_PTX
  return q4_ldca_f32(p);
#else
  return *p;
#endif
}

__device__ __forceinline__ float4 dfl_ldca_f4(const float4* p) {
#if !Q4_NO_PTX
  return q4_ldca_f4(p);
#else
  return *p;
#endif
}

__device__ __forceinline__ int32_t dfl_ldca_i32(const int32_t* p) {
#if !Q4_NO_PTX
  return q4_ldca_i32(p);
#else
  return *p;
#endif
}

__device__ __forceinline__ int4 dfl_ldca_i4(const int4* p) {
#if !Q4_NO_PTX
  return q4_ldca_i4(p);
#else
  return *p;
#endif
}

__device__ __forceinline__ uint32_t dfl_ldca_u32(const uint32_t* p) {
#if !Q4_NO_PTX
  return q4_ldca_u32(p);
#else
  return *p;
#endif
}

__device__ __forceinline__ uint4 dfl_ldca_u4(const uint4* p) {
#if !Q4_NO_PTX
  return q4_ldca_u4(p);
#else
  return *p;
#endif
}

__device__ __forceinline__ float dfl_ldcg_f32(const float* p) {
#if !Q4_NO_PTX
  return q4_ldcg_f32(p);
#elif Q4_IS_HIP
  return __hip_atomic_load(const_cast<float*>(p), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
  return __ldcg(p);
#endif
}

__device__ __forceinline__ int4 dfl_ldl2pf_i4(const int4* p) {
#if Q4_HAS_SM90
  return q4_ldl2pf_i4(p);
#else
  return __ldg(p);
#endif
}

__device__ __forceinline__ uint32_t dfl_ldl2pf_u32(const uint32_t* p) {
#if Q4_HAS_SM90
  return q4_ldl2pf_u32(p);
#else
  return __ldg(p);
#endif
}

__device__ __forceinline__ uint4 dfl_ldl2pf_u4(const uint4* p) {
#if Q4_HAS_SM90
  return q4_ldl2pf_u4(p);
#else
  return __ldg(p);
#endif
}

__device__ __forceinline__ void dfl_pdl_wait() {
#if Q4_HAS_SM90
  q4_pdl_wait();
#endif
}

__device__ __forceinline__ void dfl_pdl_trigger() {
#if Q4_HAS_SM90
  q4_pdl_trigger();
#endif
}

inline bool dfl_pdl_enabled(int domain_bit) {
#if Q4_IS_HIP || defined(YSKN_FORCE_SM70_PATH) || defined(YSKN_FORCE_AMD_SIM_PATH)
  (void)domain_bit;
  return false;
#else
  return q4_pdl_enabled(domain_bit);
#endif
}

template <int DomainBit = 0, typename KernelFn, typename... Args>
inline void dfl_launch_pdl(dim3 grid, dim3 block, size_t smem, cudaStream_t s, KernelFn fn, Args... args) {
#if Q4_IS_HIP || defined(YSKN_FORCE_SM70_PATH) || defined(YSKN_FORCE_AMD_SIM_PATH)
  fn<<<grid, block, smem, s>>>(args...);
#else
  q4_launch_pdl<DomainBit>(grid, block, smem, s, fn, args...);
#endif
}

#if !Q4_HAS_SM120
__device__ __forceinline__ uint16_t dfl_e2m1_h16_sw(uint32_t nib) {
  const uint32_t m = nib & 7u;
  const uint32_t mag = (m < 2u) ? (m ? 0x3800u : 0u) : ((m << 9) + 0x3800u);
  return static_cast<uint16_t>(mag | ((nib & 8u) << 12));
}
#endif

__device__ __forceinline__ __half2 dfl_e2m1x2_h2(uint32_t byte) {
#if Q4_HAS_SM120
  return __half2(__nv_cvt_fp4x2_to_halfraw2(static_cast<uint8_t>(byte), __NV_E2M1));
#else
  return __halves2half2(__ushort_as_half(dfl_e2m1_h16_sw(byte)),
                        __ushort_as_half(dfl_e2m1_h16_sw(byte >> 4)));
#endif
}

#if !Q4_HAS_SM120
__device__ __forceinline__ uint16_t dfl_e4m3_h16_sw(uint32_t b) {
  const uint32_t s = (b & 0x80u) << 8;
  const uint32_t em = b & 0x7Fu;
  if (em == 0x7Fu) return static_cast<uint16_t>(s | 0x7E00u);
  if (em >= 0x08u) return static_cast<uint16_t>(s | ((em << 7) + 0x2000u));
  const uint32_t mag = (em == 0u) ? 0u
                     : (em == 1u) ? 0x1800u
                     : (em < 4u)  ? (0x1800u + (em << 9))
                                  : (0x2000u | ((em & 3u) << 8));
  return static_cast<uint16_t>(s | mag);
}
#endif

__device__ __forceinline__ float2 dfl_e4m3x2_f2(uint16_t s16) {
#if Q4_HAS_SM120
  return q4_e4m3x2_f2(s16);
#else
  return make_float2(__half2float(__ushort_as_half(dfl_e4m3_h16_sw(s16))),
                     __half2float(__ushort_as_half(dfl_e4m3_h16_sw(s16 >> 8))));
#endif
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

__device__ __forceinline__ void dfl_mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(YSKN_HIP_RDNA4)
  { float _c[4] = {d0, d1, d2, d3}; const unsigned _a[4] = {a0, a1, a2, a3}; yskn_hip::mma_bf16(_c, _a, b0, b1); d0 = _c[0]; d1 = _c[1]; d2 = _c[2]; d3 = _c[3]; }
#elif Q4_HAS_SM80
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  const int tig = static_cast<int>(threadIdx.x) & 3;
  const float a0l = __uint_as_float(a0 << 16), a0h = __uint_as_float(a0 & 0xFFFF0000u);
  const float a1l = __uint_as_float(a1 << 16), a1h = __uint_as_float(a1 & 0xFFFF0000u);
  const float a2l = __uint_as_float(a2 << 16), a2h = __uint_as_float(a2 & 0xFFFF0000u);
  const float a3l = __uint_as_float(a3 << 16), a3h = __uint_as_float(a3 & 0xFFFF0000u);
  #pragma unroll
  for (int n = 0; n < 8; ++n) {
    const int src_b = (n << 2) | tig;
    const uint32_t ub0 = __shfl_sync(0xffffffffu, b0, src_b);
    const uint32_t ub1 = __shfl_sync(0xffffffffu, b1, src_b);
    const float b0l = __uint_as_float(ub0 << 16), b0h = __uint_as_float(ub0 & 0xFFFF0000u);
    const float b1l = __uint_as_float(ub1 << 16), b1h = __uint_as_float(ub1 & 0xFFFF0000u);
    float p0 = fmaf(a0l, b0l, fmaf(a0h, b0h, fmaf(a2l, b1l, a2h * b1h)));
    float p1 = fmaf(a1l, b0l, fmaf(a1h, b0h, fmaf(a3l, b1l, a3h * b1h)));
    p0 += __shfl_xor_sync(0xffffffffu, p0, 1);
    p0 += __shfl_xor_sync(0xffffffffu, p0, 2);
    p1 += __shfl_xor_sync(0xffffffffu, p1, 1);
    p1 += __shfl_xor_sync(0xffffffffu, p1, 2);
    if (tig == (n >> 1)) {
      if ((n & 1) == 0) { d0 += p0; d2 += p1; }
      else              { d1 += p0; d3 += p1; }
    }
  }
#endif
}

__device__ __forceinline__ void dfl_mma_m16n8k32_s8(
    int& d0, int& d1, int& d2, int& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(YSKN_HIP_RDNA4)
  { int _d[4] = {d0, d1, d2, d3}; const unsigned _a[4] = {a0, a1, a2, a3}; yskn_hip::mma_s8s8_wmma(_d, _a, b0, b1); d0 = _d[0]; d1 = _d[1]; d2 = _d[2]; d3 = _d[3]; }
#elif Q4_HAS_SM80
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  const int tig = static_cast<int>(threadIdx.x) & 3;
  #pragma unroll
  for (int n = 0; n < 8; ++n) {
    const int src_b = (n << 2) | tig;
    const int bx = static_cast<int>(__shfl_sync(0xffffffffu, b0, src_b));
    const int by = static_cast<int>(__shfl_sync(0xffffffffu, b1, src_b));
    int p0 = __dp4a(static_cast<int>(a0), bx, __dp4a(static_cast<int>(a2), by, 0));
    int p1 = __dp4a(static_cast<int>(a1), bx, __dp4a(static_cast<int>(a3), by, 0));
    p0 += __shfl_xor_sync(0xffffffffu, p0, 1);
    p0 += __shfl_xor_sync(0xffffffffu, p0, 2);
    p1 += __shfl_xor_sync(0xffffffffu, p1, 1);
    p1 += __shfl_xor_sync(0xffffffffu, p1, 2);
    if (tig == (n >> 1)) {
      if ((n & 1) == 0) { d0 += p0; d2 += p1; }
      else              { d1 += p0; d3 += p1; }
    }
  }
#endif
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

__global__ void k_set_ids8_pos(int32_t* __restrict__ d_ids8, Q4DFlash2::Int8Pack pack,
                               int32_t* __restrict__ d_pos, int32_t pos) {
  const int i = threadIdx.x;
  if (i < 8) d_ids8[i] = pack.v[i];
  else if (i == 8) *d_pos = pos;
}

#if defined(YSKN_HIP_RDNA4)
__global__ void k_set_ids16_pos(int32_t* __restrict__ d_ids16, Q4DFlash2::Int16Pack pack,
                                int32_t* __restrict__ d_pos, int32_t pos) {
  const int i = threadIdx.x;
  if (i < 16) d_ids16[i] = pack.v[i];
  else if (i == 16) *d_pos = pos;
}

__global__ void k_dfl_split_commit16(const int32_t* __restrict__ d_n_commit,
                                     const int32_t* __restrict__ d_cpos,
                                     int32_t* __restrict__ d_n0,
                                     int32_t* __restrict__ d_n1,
                                     int32_t* __restrict__ d_cpos1) {
  if (threadIdx.x == 0) {
    const int32_t n = max(0, min(16, *d_n_commit));
    *d_n0 = min(8, n);
    *d_n1 = max(0, n - 8);
    *d_cpos1 = *d_cpos + 8;
  }
}
#endif

__global__ void __launch_bounds__(256) k_dfl_capture_tap4(
    const float* h4, float* __restrict__ tap_buf, int slot, int row_off, int T) {
  const int t = blockIdx.y;
  const int c = blockIdx.x * 256 + threadIdx.x;
  if (t >= T || c >= DFL_H) return;
  const float* src = h4 + static_cast<size_t>(t) * (4 * DFL_H);
  const float mean = 0.25f * ((dfl_ldca_f32(src + 0 * DFL_H + c) + dfl_ldca_f32(src + 1 * DFL_H + c)) +
                              (dfl_ldca_f32(src + 2 * DFL_H + c) + dfl_ldca_f32(src + 3 * DFL_H + c)));
  tap_buf[static_cast<size_t>(row_off + t) * (5 * DFL_H) + static_cast<size_t>(slot) * DFL_H + c] = mean;
}

__global__ void __launch_bounds__(256) k_dfl_capture_tap1(
    const float* h1, float* __restrict__ tap_buf, int slot, int row_off, int T) {
  const int t = blockIdx.y;
  const int c = blockIdx.x * 256 + threadIdx.x;
  if (t >= T || c >= DFL_H) return;
  tap_buf[static_cast<size_t>(row_off + t) * (5 * DFL_H) + static_cast<size_t>(slot) * DFL_H + c] =
      dfl_ldca_f32(h1 + static_cast<size_t>(t) * DFL_H + c);
}

__global__ void __launch_bounds__(256) k_dfl_f32_to_bf16_pad8(
    const float* x, uint16_t* __restrict__ x_bf16, int mc, int K) {
  const int m = blockIdx.y;
  const int c4 = blockIdx.x * 256 + threadIdx.x;
  const int col = c4 * 4;
  if (col >= K) return;
  uint2 out = make_uint2(0u, 0u);
  if (m < mc) {
    const float4 v = dfl_ldca_f4(reinterpret_cast<const float4*>(x + static_cast<size_t>(m) * K + col));
    out.x = static_cast<uint32_t>(f2bf(v.x)) | (static_cast<uint32_t>(f2bf(v.y)) << 16);
    out.y = static_cast<uint32_t>(f2bf(v.z)) | (static_cast<uint32_t>(f2bf(v.w)) << 16);
  }
  *reinterpret_cast<uint2*>(x_bf16 + static_cast<size_t>(m) * K + col) = out;
}

__global__ void __launch_bounds__(256) k_dfl_f32_to_bf16_pad8_dyn(
    const float* x, uint16_t* __restrict__ x_bf16, const int32_t* d_mc, int K) {
  const int mc = min(8, dfl_ldca_i32(d_mc));
  const int m = blockIdx.y;
  const int c4 = blockIdx.x * 256 + threadIdx.x;
  const int col = c4 * 4;
  if (col >= K) return;
  uint2 out = make_uint2(0u, 0u);
  if (m < mc) {
    const float4 v = dfl_ldca_f4(reinterpret_cast<const float4*>(x + static_cast<size_t>(m) * K + col));
    out.x = static_cast<uint32_t>(f2bf(v.x)) | (static_cast<uint32_t>(f2bf(v.y)) << 16);
    out.y = static_cast<uint32_t>(f2bf(v.z)) | (static_cast<uint32_t>(f2bf(v.w)) << 16);
  }
  *reinterpret_cast<uint2*>(x_bf16 + static_cast<size_t>(m) * K + col) = out;
}

template <bool UsePDL = false>
__global__ void __launch_bounds__(128) k_dfl_quant_x_q8(
    const float* x, int8_t* __restrict__ qx, float* __restrict__ xs, int K) {
  const int m = blockIdx.y;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int blk = blockIdx.x * 4 + warp;
  const int nblks = K >> 5;
  if (blk >= nblks) return;
  if constexpr (UsePDL) dfl_pdl_wait();
  const size_t idx = static_cast<size_t>(m) * K + static_cast<size_t>(blk) * 32 + lane;
  const float v = dfl_ldca_f32(x + idx);
  const float amax = warp_max(fabsf(v));
  const float sc = amax * (1.0f / 127.0f);
  const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
  qx[idx] = static_cast<int8_t>(__float2int_rn(v * inv));
  if (lane == 0) xs[static_cast<size_t>(m) * nblks + blk] = sc;
  if constexpr (UsePDL) dfl_pdl_trigger();
}

__global__ void __launch_bounds__(128) k_dfl_quant_x_q8_dyn(
    const float* x, int8_t* __restrict__ qx, float* __restrict__ xs, int K, const int32_t* d_mc) {
  const int m = blockIdx.y;
  if (m >= min(8, dfl_ldca_i32(d_mc))) return;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int blk = blockIdx.x * 4 + warp;
  const int nblks = K >> 5;
  if (blk >= nblks) return;
  const size_t idx = static_cast<size_t>(m) * K + static_cast<size_t>(blk) * 32 + lane;
  const float v = dfl_ldca_f32(x + idx);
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
    DFlashWeight embed, const int32_t* d_prev_tok, int32_t mask_id,
    const uint16_t* __restrict__ ln0, float eps,
    float* __restrict__ h_out, float* __restrict__ x1_out,
    uint16_t* __restrict__ x_bf16, int8_t* __restrict__ qx, float* __restrict__ xs) {
  __shared__ float s_w[8];
  __shared__ float s_emb[DFL_H];
  const int m = blockIdx.x;  // 0..7
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int32_t tok = (m == 0) ? dfl_ldca_i32(d_prev_tok) : mask_id;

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
    const float* x, const uint16_t* __restrict__ w, float eps, int mc, const int32_t* d_mc,
    float* __restrict__ y_out, uint16_t* __restrict__ x_bf16,
    int8_t* __restrict__ qx, float* __restrict__ xs) {
  __shared__ float s_w[8];
  const int n_tok = d_mc ? min(8, dfl_ldca_i32(d_mc)) : mc;
  const int m = blockIdx.x;  // 0..7 (pad BF16 rows >= n_tok with 0!)
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  if (m >= n_tok) {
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
    const float* x, const float* dyn, const uint16_t* __restrict__ base,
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

// 4) Fused Grouped Dynamic Conv (finish) + Optional Split-K Sum (1/2/3) + Residual Add + Next RMSNorm + Prep!
// Replaces 3+ kernels (splitK_reduce + gconv_out_res + rmsnorm2048 + quant/bf16_prep) in ONE launch!
template <bool UsePDL = false>
__global__ void __launch_bounds__(256) k_dfl_gconv_res_rmsnorm_prep(
    const float* y, int split_k, const float* dyn, const uint16_t* __restrict__ base,
    float* h, const uint16_t* __restrict__ next_ln, float eps, int is_final,
    float* __restrict__ x_out, uint16_t* __restrict__ x_bf16,
    int8_t* __restrict__ qx, float* __restrict__ xs) {
  __shared__ float s_w[8];
  const int m = blockIdx.x;  // 0..7
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const float* dm = dyn + static_cast<size_t>(m) * DFL_DYN + 2 * DFL_GRP;  // side = 1
  const uint16_t* b1 = base + 2 * DFL_H;                                   // side = 1

  // Preload h (written in previous sublayer) & static b1 BEFORE PDL wait!
  float h_old[8];
  #pragma unroll
  for (int b = 0; b < 8; ++b) {
    const int c = (warp * 8 + b) * 32 + lane;
    h_old[b] = UsePDL ? dfl_ldcg_f32(h + static_cast<size_t>(m) * DFL_H + c)
                      : dfl_ldca_f32(h + static_cast<size_t>(m) * DFL_H + c);
  }
  if constexpr (UsePDL) dfl_pdl_wait();

  auto load_y = [&](int tok, int c) -> float {
    float s = dfl_ldca_f32(y + static_cast<size_t>(tok) * DFL_H + c);
    if (split_k >= 2) s += dfl_ldca_f32(y + static_cast<size_t>(DFL_B + tok) * DFL_H + c);
    if (split_k >= 3) s += dfl_ldca_f32(y + static_cast<size_t>(2 * DFL_B + tok) * DFL_H + c);
    return s;
  };

  float hv[8];
  float sq = 0.0f;
  #pragma unroll
  for (int b = 0; b < 8; ++b) {
    const int blk = warp * 8 + b;
    const int c = blk * 32 + lane;
    const int g = c >> 4;
    float v = (bf2f(__ldg(b1 + c)) + dfl_ldca_f32(dm + g)) * load_y(m, c);
    if (m > 0) {
      v += (bf2f(__ldg(b1 + DFL_H + c)) + dfl_ldca_f32(dm + DFL_GRP + g)) * load_y(m - 1, c);
    }
    const float nh = h_old[b] + v;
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
    if constexpr (UsePDL) dfl_pdl_trigger();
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
    const float xn = hv[b] * r * bf2f(__ldg(next_ln + c));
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
  if constexpr (UsePDL) dfl_pdl_trigger();
}

// ---------------------------------------------------------------------------
// 1) BF16 Tensor Core Linear (`mma.sync.aligned.m16n8k16`) — Zero-SHFL LDG.32!
// ---------------------------------------------------------------------------
template <int WPR>
__global__ void __launch_bounds__(256) k_dfl_mma_bf16(
    const uint16_t* __restrict__ W, const uint16_t* X_bf16,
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

#if Q4_HAS_SM80
  #pragma unroll 4
#else
  #pragma unroll 1
#endif
  for (int k2 = w_loc * 8; k2 < k2_end; k2 += WPR * 8) {
    const uint32_t a0 = (r0 < N) ? dfl_ldl2pf_u32(wp0 + k2 + tid4) : 0u;
    const uint32_t a2 = (r0 < N) ? dfl_ldl2pf_u32(wp0 + k2 + 4 + tid4) : 0u;
    const uint32_t a1 = (r1 < N) ? dfl_ldl2pf_u32(wp1 + k2 + tid4) : 0u;
    const uint32_t a3 = (r1 < N) ? dfl_ldl2pf_u32(wp1 + k2 + 4 + tid4) : 0u;
    const uint32_t b0 = dfl_ldca_u32(xp + k2 + tid4);
    const uint32_t b1 = dfl_ldca_u32(xp + k2 + 4 + tid4);
    dfl_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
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
    const uint16_t* __restrict__ Wgu, const uint16_t* X_bf16,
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

#if Q4_HAS_SM80
  #pragma unroll 4
#else
  #pragma unroll 1
#endif
  for (int k2 = w_loc * 8; k2 < k2_end; k2 += WPR * 8) {
    const uint32_t a0 = (r0 < N2) ? dfl_ldl2pf_u32(wp0 + k2 + tid4) : 0u;
    const uint32_t a2 = (r0 < N2) ? dfl_ldl2pf_u32(wp0 + k2 + 4 + tid4) : 0u;
    const uint32_t a1 = (r1 < N2) ? dfl_ldl2pf_u32(wp1 + k2 + tid4) : 0u;
    const uint32_t a3 = (r1 < N2) ? dfl_ldl2pf_u32(wp1 + k2 + 4 + tid4) : 0u;
    const uint32_t b0 = dfl_ldca_u32(xp + k2 + tid4);
    const uint32_t b1 = dfl_ldca_u32(xp + k2 + 4 + tid4);
    dfl_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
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
// 2) Q8_32 Full-32B-Block (`dp4a_32`) + Evict-First L2 (`__ldcs`) Ultra-Fast Kernels!
//    - Full 32B block per lane (w0,w1 -> 8x __dp4a -> 1 scale & 1 fmaf -> HALF the fmafs & scales!)
//    - `__ldcs` (evict-first L2) streams DFlash2 weights without evicting target's 60 MiB GDN S_pool from L2!
//    - Compile-time M=8 for backbone (0 dynamic branches!), WPR=3 for K=6144, WPR=5 for K=10240!
//    - Fused `kp + gconv_in_prep` eliminates 10 kernel launches/round!
//    - Fused 5-layer `ctx_kv_all5 + ctx_k_norm_rope_all5` eliminates 8 kernel launches in commit_kv!
// ---------------------------------------------------------------------------
__device__ __forceinline__ int4 dfl_ldcs_i4(const int4* p) {
  return dfl_ldl2pf_i4(p);
}

__device__ __forceinline__ int32_t dfl_dp4a_32(int4 w0, int4 w1, int4 x0, int4 x1) {
  int32_t d = __dp4a(w0.x, x0.x, 0);
  d = __dp4a(w0.y, x0.y, d);
  d = __dp4a(w0.z, x0.z, d);
  d = __dp4a(w0.w, x0.w, d);
  d = __dp4a(w1.x, x1.x, d);
  d = __dp4a(w1.y, x1.y, d);
  d = __dp4a(w1.z, x1.z, d);
  d = __dp4a(w1.w, x1.w, d);
  return d;
}

// Fused `akp`/`mkp` ([512, 2048] Q8) + `gconv_in` + Q8_32 Activation Prep!
// Grid: 64 CTAs (1 CTA = 1 Q8_32 block of 32 channels = 2 conv groups = 8 kp rows!), Block: 256 (8 warps).
// Eliminates side-0 d_dyn_ global traffic AND 10 kernel launches per draft round!
template <bool UsePDL = false>
__global__ void DFL_LAUNCH_BOUNDS(256, 4) k_dfl_kp_gconv_in_prep_q8(
    const int8_t* __restrict__ Wq, const __half* __restrict__ Ws,
    const int8_t* qx_in, const float* xs_in,
    const float* x1, const uint16_t* __restrict__ base,
    float* __restrict__ dyn_out, int8_t* __restrict__ qx_out, float* __restrict__ xs_out) {
  __shared__ float s_dm[4][DFL_B];  // side-0 dynamic weights: [g0, g1, 128+g0, 128+g1] x m=0..7

  const int blk = blockIdx.x;        // 0..63 (Q8_32 block = channels blk*32 .. blk*32+31)
  const int warp = threadIdx.x >> 5; // 0..7
  const int lane = threadIdx.x & 31;

  // Map 8 warps -> 8 kp rows belonging to conv groups g0=2*blk, g1=2*blk+1:
  //   w=0: g0, w=1: g1, w=2: 128+g0, w=3: 128+g1  (side 0 -> s_dm)
  //   w=4: 256+g0, w=5: 256+g1, w=6: 384+g0, w=7: 384+g1 (side 1 -> dyn_out)
  const int row = (warp >> 1) * DFL_GRP + (blk * 2 + (warp & 1));
  const int4* wp = reinterpret_cast<const int4*>(Wq + static_cast<size_t>(row) * DFL_H);
  const __half* sp = Ws + static_cast<size_t>(row) * 64;

  // Preload static weights BEFORE PDL wait!
  const int4 w0 = dfl_ldcs_i4(wp + 2 * lane + 0);
  const int4 w1 = dfl_ldcs_i4(wp + 2 * lane + 1);
  const int4 w2 = dfl_ldcs_i4(wp + 64 + 2 * lane + 0);
  const int4 w3 = dfl_ldcs_i4(wp + 64 + 2 * lane + 1);
  const float s0 = __half2float(__ldg(sp + lane));
  const float s1 = __half2float(__ldg(sp + 32 + lane));

  if constexpr (UsePDL) dfl_pdl_wait();

  #pragma unroll
  for (int m = 0; m < DFL_B; ++m) {
    const int4* xp = reinterpret_cast<const int4*>(qx_in + static_cast<size_t>(m) * DFL_H);
    const int4 x0 = dfl_ldca_i4(xp + 2 * lane + 0);
    const int4 x1v = dfl_ldca_i4(xp + 2 * lane + 1);
    const int4 x2 = dfl_ldca_i4(xp + 64 + 2 * lane + 0);
    const int4 x3 = dfl_ldca_i4(xp + 64 + 2 * lane + 1);
    const float sx0 = dfl_ldca_f32(xs_in + static_cast<size_t>(m) * 64 + lane);
    const float sx1 = dfl_ldca_f32(xs_in + static_cast<size_t>(m) * 64 + 32 + lane);
    float acc = static_cast<float>(dfl_dp4a_32(w0, w1, x0, x1v)) * (s0 * sx0);
    acc = fmaf(static_cast<float>(dfl_dp4a_32(w2, w3, x2, x3)), s1 * sx1, acc);
    const float sum = warp_sum(acc);
    if (lane == 0) {
      if (warp < 4) {
        s_dm[warp][m] = sum;
      } else {
        dyn_out[static_cast<size_t>(m) * DFL_DYN + row] = sum;
      }
    }
  }
  __syncthreads();

  // Epilogue: each warp m=0..7 processes the 32 channels c = blk*32 + lane directly into Q8_32!
  const int m = warp;
  const int c = blk * 32 + lane;
  const int half = lane >> 4;  // 0 for g0, 1 for g1
  float v = (bf2f(__ldg(base + c)) + s_dm[half][m]) * dfl_ldca_f32(x1 + static_cast<size_t>(m) * DFL_H + c);
  if (m > 0) {
    v += (bf2f(__ldg(base + DFL_H + c)) + s_dm[2 + half][m]) *
         dfl_ldca_f32(x1 + static_cast<size_t>(m - 1) * DFL_H + c);
  }
  const float amax = warp_max(fabsf(v));
  const float sc = amax * (1.0f / 127.0f);
  const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
  qx_out[static_cast<size_t>(m) * DFL_H + c] = static_cast<int8_t>(__float2int_rn(v * inv));
  if (lane == 0) xs_out[static_cast<size_t>(m) * 64 + blk] = sc;
  if constexpr (UsePDL) dfl_pdl_trigger();
}

// Compile-time M=8, K=2048 Q8 Linear (qkv N=2560 -> 1280 CTAs, o N=2048 -> 1024 CTAs):
// 2 warps/CTA (64 thr), 0 SMEM, 0 __syncthreads(), full 32B-block dp4a_32 + 4x int4 __ldcs burst!
__global__ void DFL_LAUNCH_BOUNDS(64, 16) k_dfl_lin_q8_k2048_m8(
    const int8_t* __restrict__ Wq, const __half* __restrict__ Ws,
    const int8_t* qx, const float* xs,
    float* __restrict__ Y, int N) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 2 + warp;
  if (row >= N) return;

  const int4* wp = reinterpret_cast<const int4*>(Wq + static_cast<size_t>(row) * DFL_H);
  const __half* sp = Ws + static_cast<size_t>(row) * 64;

  const int4 w0 = dfl_ldcs_i4(wp + 2 * lane + 0);
  const int4 w1 = dfl_ldcs_i4(wp + 2 * lane + 1);
  const int4 w2 = dfl_ldcs_i4(wp + 64 + 2 * lane + 0);
  const int4 w3 = dfl_ldcs_i4(wp + 64 + 2 * lane + 1);
  const float s0 = __half2float(__ldg(sp + lane));
  const float s1 = __half2float(__ldg(sp + 32 + lane));

  #pragma unroll
  for (int m = 0; m < DFL_B; ++m) {
    const int4* xp = reinterpret_cast<const int4*>(qx + static_cast<size_t>(m) * DFL_H);
    const int4 x0 = dfl_ldca_i4(xp + 2 * lane + 0);
    const int4 x1 = dfl_ldca_i4(xp + 2 * lane + 1);
    const int4 x2 = dfl_ldca_i4(xp + 64 + 2 * lane + 0);
    const int4 x3 = dfl_ldca_i4(xp + 64 + 2 * lane + 1);
    const float sx0 = dfl_ldca_f32(xs + static_cast<size_t>(m) * 64 + lane);
    const float sx1 = dfl_ldca_f32(xs + static_cast<size_t>(m) * 64 + 32 + lane);
    float acc = static_cast<float>(dfl_dp4a_32(w0, w1, x0, x1)) * (s0 * sx0);
    acc = fmaf(static_cast<float>(dfl_dp4a_32(w2, w3, x2, x3)), s1 * sx1, acc);
    const float sum = warp_sum(acc);
    if (lane == 0) Y[static_cast<size_t>(m) * N + row] = sum;
  }
}

// Compile-time M=8, K=6144 Q8 Down Proj (2048 CTAs x 96 thr = WPR=3 warps/row = 10 CTAs/SM = 30 warps/SM!):
// Each warp owns EXACTLY 2 full 32B blocks/lane (2048B contiguous), 0 loop, 4x int4 __ldcs burst + dp4a_32!
__global__ void DFL_LAUNCH_BOUNDS(96, 10) k_dfl_down_q8_k6144_m8(
    const int8_t* __restrict__ Wq, const __half* __restrict__ Ws,
    const int8_t* qx, const float* xs,
    float* __restrict__ Y, int N) {
  __shared__ float s_red[3][DFL_B];
  const int row = blockIdx.x;
  if (row >= N) return;

  const int warp = threadIdx.x >> 5;  // 0..2
  const int lane = threadIdx.x & 31;
  const int b0 = warp * 64;
  const int i0 = warp * 128;

  const int4* wp = reinterpret_cast<const int4*>(Wq + static_cast<size_t>(row) * 6144) + i0;
  const __half* sp = Ws + static_cast<size_t>(row) * 192 + b0;

  const int4 w0 = dfl_ldcs_i4(wp + 2 * lane + 0);
  const int4 w1 = dfl_ldcs_i4(wp + 2 * lane + 1);
  const int4 w2 = dfl_ldcs_i4(wp + 64 + 2 * lane + 0);
  const int4 w3 = dfl_ldcs_i4(wp + 64 + 2 * lane + 1);
  const float s0 = __half2float(__ldg(sp + lane));
  const float s1 = __half2float(__ldg(sp + 32 + lane));

  #pragma unroll 1
  for (int m = 0; m < DFL_B; ++m) {
    const int4* xp = reinterpret_cast<const int4*>(qx + static_cast<size_t>(m) * 6144) + i0;
    const int4 x0 = dfl_ldca_i4(xp + 2 * lane + 0);
    const int4 x1 = dfl_ldca_i4(xp + 2 * lane + 1);
    const int4 x2 = dfl_ldca_i4(xp + 64 + 2 * lane + 0);
    const int4 x3 = dfl_ldca_i4(xp + 64 + 2 * lane + 1);
    const float sx0 = dfl_ldca_f32(xs + static_cast<size_t>(m) * 192 + b0 + lane);
    const float sx1 = dfl_ldca_f32(xs + static_cast<size_t>(m) * 192 + b0 + 32 + lane);
    float acc = static_cast<float>(dfl_dp4a_32(w0, w1, x0, x1)) * (s0 * sx0);
    acc = fmaf(static_cast<float>(dfl_dp4a_32(w2, w3, x2, x3)), s1 * sx1, acc);
    const float sum = warp_sum(acc);
    if (lane == 0) s_red[warp][m] = sum;
  }
  __syncthreads();
  if (warp == 0 && lane < DFL_B) {
    Y[static_cast<size_t>(lane) * N + row] = s_red[0][lane] + s_red[1][lane] + s_red[2][lane];
  }
}

// Compile-time M=8, K=2048 Direct-dp4a Fused Q8 `gate_up` + SiLU*mul for V100 (sm_70) & AMD HIP!
// 256 thr = 8 warps = 4 interleaved (gate, up) row pairs/CTA; 256 B SMEM, 1 __syncthreads(),
// loads each 2048B weight row ONCE and reuses across all M=8 tokens via native __dp4a / sudot4.
__global__ void DFL_LAUNCH_BOUNDS(256, 4) k_dfl_gate_up_swiglu_q8_dp4a_m8(
    const int8_t* __restrict__ Wq, const __half* __restrict__ Ws,
    const int8_t* qx, const float* xs,
    float* __restrict__ act_out, int I_dim) {
  __shared__ float s_gu[4][2][DFL_B];
  const int tid = threadIdx.x;
  const int warp = tid >> 5;       // 0..7
  const int lane = tid & 31;       // 0..31
  const int pair_loc = warp >> 1;  // 0..3
  const int side = warp & 1;       // 0=gate, 1=up
  const int p = static_cast<int>(blockIdx.x) * 4 + pair_loc;

  if (p < I_dim) {
    const int row = 2 * p + side;
    const int4* wp = reinterpret_cast<const int4*>(Wq + static_cast<size_t>(row) * DFL_H);
    const __half* sp = Ws + static_cast<size_t>(row) * 64;

    const int4 w0 = dfl_ldcs_i4(wp + 2 * lane + 0);
    const int4 w1 = dfl_ldcs_i4(wp + 2 * lane + 1);
    const int4 w2 = dfl_ldcs_i4(wp + 64 + 2 * lane + 0);
    const int4 w3 = dfl_ldcs_i4(wp + 64 + 2 * lane + 1);
    const float s0 = __half2float(__ldg(sp + lane));
    const float s1 = __half2float(__ldg(sp + 32 + lane));

    #pragma unroll
    for (int m = 0; m < DFL_B; ++m) {
      const int4* xp = reinterpret_cast<const int4*>(qx + static_cast<size_t>(m) * DFL_H);
      const int4 x0 = dfl_ldca_i4(xp + 2 * lane + 0);
      const int4 x1 = dfl_ldca_i4(xp + 2 * lane + 1);
      const int4 x2 = dfl_ldca_i4(xp + 64 + 2 * lane + 0);
      const int4 x3 = dfl_ldca_i4(xp + 64 + 2 * lane + 1);
      const float sx0 = dfl_ldca_f32(xs + static_cast<size_t>(m) * 64 + lane);
      const float sx1 = dfl_ldca_f32(xs + static_cast<size_t>(m) * 64 + 32 + lane);
      float acc = static_cast<float>(dfl_dp4a_32(w0, w1, x0, x1)) * (s0 * sx0);
      acc = fmaf(static_cast<float>(dfl_dp4a_32(w2, w3, x2, x3)), s1 * sx1, acc);
      const float sum = warp_sum(acc);
      if (lane == 0) s_gu[pair_loc][side][m] = sum;
    }
  }
  __syncthreads();

  if (tid < 4 * DFL_B) {
    const int m = tid >> 2;
    const int pl = tid & 3;
    const int p_out = static_cast<int>(blockIdx.x) * 4 + pl;
    if (p_out < I_dim) {
      const float gv = s_gu[pl][0][m];
      const float uv = s_gu[pl][1][m];
      act_out[static_cast<size_t>(m) * I_dim + p_out] = (gv / (1.0f + __expf(-gv))) * uv;
    }
  }
}

// ---------------------------------------------------------------------------
// SMEM-Staged 256B-Coalesced LDG.128 + Zero-SHFL INT8 Tensor Core `mma.sync.m16n8k32`!
//   - Half-warp reads 256 contiguous bytes (exact L2::256B cache-line match, 0% overfetch!)
//   - Double-buffered register prefetch overlaps next 256B DRAM tile with INT8 TC `mma.sync`!
//   - 0-bank-conflict padded SMEM (`[68]` stride = 4 mod 32 -> 0% bank conflicts on BOTH STS.128 and LDS.32!)
//   - ZERO `warp_sum` SHFLs!
// ---------------------------------------------------------------------------
#if defined(YSKN_HIP_RDNA4)
using dfl_v4i_hip = int __attribute__((ext_vector_type(4)));
__device__ __forceinline__ int4 dfl_nt_i4_hip(const int4* p) {
  const dfl_v4i_hip v = __builtin_nontemporal_load(reinterpret_cast<const dfl_v4i_hip*>(p));
  return make_int4(v[0], v[1], v[2], v[3]);
}

// Zero-LDS zero-barrier 512B-burst dp4a_ss gate_up + SiLU*mul for RDNA4 (768 CTAs x 256 thr = 8 pairs/CTA)!
template <bool UsePDL = false>
__global__ void __launch_bounds__(256, 2) k_dfl_gate_up_swiglu_q8_tc_m8(
    const int8_t* __restrict__ Wq, const __half* __restrict__ Ws,
    const int8_t* __restrict__ qx_in, const float* __restrict__ xs_in,
    float* __restrict__ act_out, int I_dim) {
  const int warp   = threadIdx.x >> 5;
  const int lane   = threadIdx.x & 31;
  const int b_lane = lane >> 1;
  const int h      = lane & 1;
  const int p      = static_cast<int>(blockIdx.x) * 8 + warp;
  if (p >= I_dim) return;

  const int4*   W_i4 = reinterpret_cast<const int4*>(Wq);
  const int4*   X_i4 = reinterpret_cast<const int4*>(qx_in);
  const int4*   wgp  = W_i4 + static_cast<size_t>(2 * p) * 128;
  const __half* sgp  = Ws   + static_cast<size_t>(2 * p) * 64;

  int4 wg_cur = dfl_nt_i4_hip(wgp + b_lane * 2 + h);
  int4 wu_cur = dfl_nt_i4_hip(wgp + 128 + b_lane * 2 + h);
  float sg_cur = __half2float(__ldg(sgp + b_lane));
  float su_cur = __half2float(__ldg(sgp + 64 + b_lane));

  float ag[DFL_B] = {}, au[DFL_B] = {};

  #pragma unroll
  for (int b = 0; b < 64; b += 16) {
    int4 wg_nxt, wu_nxt;
    float sg_nxt = 0.0f, su_nxt = 0.0f;
    if (b + 16 < 64) {
      const int nbk  = b + 16 + b_lane;
      const int noff = nbk * 2 + h;
      wg_nxt = dfl_nt_i4_hip(wgp + noff);
      wu_nxt = dfl_nt_i4_hip(wgp + 128 + noff);
      sg_nxt = __half2float(__ldg(sgp + nbk));
      su_nxt = __half2float(__ldg(sgp + 64 + nbk));
    }
    const int bk  = b + b_lane;
    const int off = bk * 2 + h;
    #pragma unroll
    for (int m = 0; m < DFL_B; ++m) {
      const int4 xv = X_i4[static_cast<size_t>(m) * 128 + off];
      const float xs = xs_in[static_cast<size_t>(m) * 64 + bk];
      int dg = 0, du = 0;
      dg = yskn_hip::dp4a_ss(wg_cur.x, xv.x, dg); dg = yskn_hip::dp4a_ss(wg_cur.y, xv.y, dg);
      dg = yskn_hip::dp4a_ss(wg_cur.z, xv.z, dg); dg = yskn_hip::dp4a_ss(wg_cur.w, xv.w, dg);
      du = yskn_hip::dp4a_ss(wu_cur.x, xv.x, du); du = yskn_hip::dp4a_ss(wu_cur.y, xv.y, du);
      du = yskn_hip::dp4a_ss(wu_cur.z, xv.z, du); du = yskn_hip::dp4a_ss(wu_cur.w, xv.w, du);
      dg += __shfl_xor_sync(0xffffffffu, dg, 1);
      du += __shfl_xor_sync(0xffffffffu, du, 1);
      ag[m] = fmaf(static_cast<float>(dg), sg_cur * xs, ag[m]);
      au[m] = fmaf(static_cast<float>(du), su_cur * xs, au[m]);
    }
    if (b + 16 < 64) {
      wg_cur = wg_nxt; wu_cur = wu_nxt;
      sg_cur = sg_nxt; su_cur = su_nxt;
    }
  }

  #pragma unroll
  for (int m = 0; m < DFL_B; ++m) {
    float gv = ag[m], uv = au[m];
    gv += __shfl_xor_sync(0xffffffffu, gv, 16); uv += __shfl_xor_sync(0xffffffffu, uv, 16);
    gv += __shfl_xor_sync(0xffffffffu, gv, 8);  uv += __shfl_xor_sync(0xffffffffu, uv, 8);
    gv += __shfl_xor_sync(0xffffffffu, gv, 4);  uv += __shfl_xor_sync(0xffffffffu, uv, 4);
    gv += __shfl_xor_sync(0xffffffffu, gv, 2);  uv += __shfl_xor_sync(0xffffffffu, uv, 2);
    if (lane == 0) {
      act_out[static_cast<size_t>(m) * I_dim + p] = (gv / (1.0f + __expf(-gv))) * uv;
    }
  }
}

// Zero-LDS zero-barrier 512B-burst dp4a_ss M=8 linear (qkv SK=1, o SK=2, down SK=3) for RDNA4!
template <int SPLIT_K, bool UsePDL = false>
__global__ void __launch_bounds__(256, 4) k_dfl_lin_q8_tc_m8(
    const int8_t* __restrict__ Wq, const __half* __restrict__ Ws,
    const int8_t* __restrict__ qx_in, const float* __restrict__ xs_in,
    float* __restrict__ Y_out, int N, int K) {
  const int warp   = threadIdx.x >> 5;
  const int lane   = threadIdx.x & 31;
  const int b_lane = lane >> 1;
  const int h      = lane & 1;
  const int row    = static_cast<int>(blockIdx.x) * 8 + warp;
  const int sk     = static_cast<int>(blockIdx.y);
  if (row >= N) return;

  const int blks       = K >> 5;
  const int u4_stride  = blks * 2;
  const int blks_per_k = blks / SPLIT_K;
  const int b_beg      = sk * blks_per_k;
  const int b_end      = b_beg + blks_per_k;

  const int4*   wp   = reinterpret_cast<const int4*>(Wq) + static_cast<size_t>(row) * u4_stride;
  const __half* sp   = Ws + static_cast<size_t>(row) * blks;
  const int4*   X_i4 = reinterpret_cast<const int4*>(qx_in);

  int4  w_cur = dfl_nt_i4_hip(wp + (b_beg + b_lane) * 2 + h);
  float s_cur = __half2float(__ldg(sp + b_beg + b_lane));

  float acc[DFL_B] = {};

  for (int b = b_beg; b < b_end; b += 16) {
    int4  w_nxt;
    float s_nxt = 0.0f;
    if (b + 16 < b_end) {
      const int nbk = b + 16 + b_lane;
      w_nxt = dfl_nt_i4_hip(wp + nbk * 2 + h);
      s_nxt = __half2float(__ldg(sp + nbk));
    }
    const int bk  = b + b_lane;
    const int off = bk * 2 + h;
    #pragma unroll
    for (int m = 0; m < DFL_B; ++m) {
      const int4 xv = X_i4[static_cast<size_t>(m) * u4_stride + off];
      const float xs = xs_in[static_cast<size_t>(m) * blks + bk];
      int d = 0;
      d = yskn_hip::dp4a_ss(w_cur.x, xv.x, d);
      d = yskn_hip::dp4a_ss(w_cur.y, xv.y, d);
      d = yskn_hip::dp4a_ss(w_cur.z, xv.z, d);
      d = yskn_hip::dp4a_ss(w_cur.w, xv.w, d);
      d += __shfl_xor_sync(0xffffffffu, d, 1);
      acc[m] = fmaf(static_cast<float>(d), s_cur * xs, acc[m]);
    }
    if (b + 16 < b_end) {
      w_cur = w_nxt;
      s_cur = s_nxt;
    }
  }

  #pragma unroll
  for (int m = 0; m < DFL_B; ++m) {
    float s = acc[m];
    s += __shfl_xor_sync(0xffffffffu, s, 16);
    s += __shfl_xor_sync(0xffffffffu, s, 8);
    s += __shfl_xor_sync(0xffffffffu, s, 4);
    s += __shfl_xor_sync(0xffffffffu, s, 2);
    if (lane == 0) {
      Y_out[static_cast<size_t>(sk * DFL_B + m) * N + row] = s;
    }
  }
}
#else
// 768-CTA x 128-thr Fused `gate_up` ([12288, 2048] Q8) + SiLU*mul via Double-Buffered SMEM INT8 TC!
// 14.8 KB SMEM + MaxShared (100 KB) -> 6 CTAs/SM (1020 > 768 CTAs = 1 SINGLE WAVE, 1 barrier/tile!)
template <bool UsePDL = false>
__global__ void __launch_bounds__(128, 6) k_dfl_gate_up_swiglu_q8_tc_m8(
    const int8_t* __restrict__ Wq, const __half* __restrict__ Ws,
    const int8_t* qx_in, const float* xs_in,
    float* __restrict__ act_out, int I_dim) {
  __shared__ __align__(16) union {
    struct {
      uint32_t W[2][16][68];
      uint32_t X[2][8][68];
      float ws[2][16][9];
      float xs[2][8][9];
    } b;
    float red[4][16][8];
  } sm;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gi = lane >> 2;
  const int tig = lane & 3;
  const int c0 = 2 * tig;
  const int c1 = c0 + 1;

  const int row0 = blockIdx.x * 16;  // 8 (gate, up) pairs = 16 rows
  if (row0 >= 2 * I_dim) return;

  const int r_ld = tid >> 4;   // 0..7
  const int c_i4 = tid & 15;   // 0..15 (16 x int4 = 256B contiguous per half-warp!)
  const int ws_r = tid >> 3;   // 0..15
  const int ws_b = tid & 7;    // 0..7
  const int xs_m = tid >> 3;   // 0..7 (when tid < 64)
  const int xs_b = tid & 7;    // 0..7

  const int4* Wq_i4 = reinterpret_cast<const int4*>(Wq);
  const int4* qx_i4 = reinterpret_cast<const int4*>(qx_in);
  const int4* w0_base = Wq_i4 + static_cast<size_t>(row0 + r_ld) * 128 + c_i4;
  const int4* w1_base = Wq_i4 + static_cast<size_t>(row0 + r_ld + 8) * 128 + c_i4;
  const int4* x_base  = qx_i4 + static_cast<size_t>(r_ld) * 128 + c_i4;
  const __half* ws_base = Ws + static_cast<size_t>(row0 + ws_r) * 64 + ws_b;
  const float* xs_base  = xs_in + static_cast<size_t>(xs_m) * 64 + xs_b;

  // Prologue: preload static kt=0 weights BEFORE PDL wait!
  *reinterpret_cast<int4*>(&sm.b.W[0][r_ld][c_i4 * 4])     = dfl_ldl2pf_i4(w0_base);
  *reinterpret_cast<int4*>(&sm.b.W[0][r_ld + 8][c_i4 * 4]) = dfl_ldl2pf_i4(w1_base);
  sm.b.ws[0][ws_r][ws_b] = __half2float(__ldg(ws_base));
  if constexpr (UsePDL) dfl_pdl_wait();
  *reinterpret_cast<int4*>(&sm.b.X[0][r_ld][c_i4 * 4])     = dfl_ldca_i4(x_base);
  if (tid < 64) sm.b.xs[0][xs_m][xs_b] = dfl_ldca_f32(xs_base);
  __syncthreads();

  float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;

  #pragma unroll 1
  for (int kt = 0; kt < 8; ++kt) {
    const int cur = kt & 1;
    const int nxt = cur ^ 1;
    int4 w0_reg = make_int4(0, 0, 0, 0), w1_reg = make_int4(0, 0, 0, 0), x_reg = make_int4(0, 0, 0, 0);
    float ws_reg = 0.0f, xs_reg = 0.0f;
    if (kt < 7) {
      const int nkt = kt + 1;
      w0_reg = dfl_ldl2pf_i4(w0_base + nkt * 16);
      w1_reg = dfl_ldl2pf_i4(w1_base + nkt * 16);
      x_reg  = dfl_ldca_i4(x_base + nkt * 16);
      ws_reg = __half2float(__ldg(ws_base + nkt * 8));
      if (tid < 64) xs_reg = dfl_ldca_f32(xs_base + nkt * 8);
    }

    #pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int b = warp * 2 + u;
      const int kb = b * 8;
      const uint32_t a0 = sm.b.W[cur][gi][kb + tig];
      const uint32_t a2 = sm.b.W[cur][gi][kb + 4 + tig];
      const uint32_t a1 = sm.b.W[cur][gi + 8][kb + tig];
      const uint32_t a3 = sm.b.W[cur][gi + 8][kb + 4 + tig];
      const uint32_t b0 = sm.b.X[cur][gi][kb + tig];
      const uint32_t b1 = sm.b.X[cur][gi][kb + 4 + tig];
      int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
      dfl_mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
      const float sw0 = sm.b.ws[cur][gi][b];
      const float sw1 = sm.b.ws[cur][gi + 8][b];
      const float sx0 = sm.b.xs[cur][c0][b];
      const float sx1 = sm.b.xs[cur][c1][b];
      f0 = fmaf(static_cast<float>(d0), sw0 * sx0, f0);
      f1 = fmaf(static_cast<float>(d1), sw0 * sx1, f1);
      f2 = fmaf(static_cast<float>(d2), sw1 * sx0, f2);
      f3 = fmaf(static_cast<float>(d3), sw1 * sx1, f3);
    }

    if (kt < 7) {
      *reinterpret_cast<int4*>(&sm.b.W[nxt][r_ld][c_i4 * 4])     = w0_reg;
      *reinterpret_cast<int4*>(&sm.b.W[nxt][r_ld + 8][c_i4 * 4]) = w1_reg;
      *reinterpret_cast<int4*>(&sm.b.X[nxt][r_ld][c_i4 * 4])     = x_reg;
      sm.b.ws[nxt][ws_r][ws_b] = ws_reg;
      if (tid < 64) sm.b.xs[nxt][xs_m][xs_b] = xs_reg;
      __syncthreads();
    }
  }

  __syncthreads();
  sm.red[warp][gi][c0]     = f0;
  sm.red[warp][gi][c1]     = f1;
  sm.red[warp][gi + 8][c0] = f2;
  sm.red[warp][gi + 8][c1] = f3;
  __syncthreads();

  if (tid < 64) {
    const int p = tid >> 3;  // 0..7
    const int m = tid & 7;   // 0..7
    const float gv = (sm.red[0][2 * p][m] + sm.red[1][2 * p][m]) +
                     (sm.red[2][2 * p][m] + sm.red[3][2 * p][m]);
    const float uv = (sm.red[0][2 * p + 1][m] + sm.red[1][2 * p + 1][m]) +
                     (sm.red[2][2 * p + 1][m] + sm.red[3][2 * p + 1][m]);
    act_out[static_cast<size_t>(m) * I_dim + (blockIdx.x * 8 + p)] = (gv / (1.0f + __expf(-gv))) * uv;
  }
  if constexpr (UsePDL) dfl_pdl_trigger();
}

// Unified Double-Buffered SMEM 256B LDG.128 + INT8 TC Linear for M=8 (`qkv` SPLIT_K=1, `o` SPLIT_K=2, `down` SPLIT_K=3)!
template <int SPLIT_K, bool UsePDL = false>
__global__ void __launch_bounds__(128, 6) k_dfl_lin_q8_tc_m8(
    const int8_t* __restrict__ Wq, const __half* __restrict__ Ws,
    const int8_t* qx_in, const float* xs_in,
    float* __restrict__ Y_out, int N, int K) {
  __shared__ __align__(16) union {
    struct {
      uint32_t W[2][16][68];
      uint32_t X[2][8][68];
      float ws[2][16][9];
      float xs[2][8][9];
    } b;
    float red[4][16][8];
  } sm;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gi = lane >> 2;
  const int tig = lane & 3;
  const int c0 = 2 * tig;
  const int c1 = c0 + 1;

  const int row0 = blockIdx.x * 16;
  const int sk = blockIdx.y;  // 0..SPLIT_K-1
  if (row0 >= N) return;

  const int k_i4 = K >> 4;
  const int k_blk = K >> 5;
  const int ntiles = K >> 8;
  const int t_per_sk = ntiles / SPLIT_K;
  const int kt_beg = sk * t_per_sk;

  const int r_ld = tid >> 4;
  const int c_i4 = tid & 15;
  const int ws_r = tid >> 3;
  const int ws_b = tid & 7;
  const int xs_m = tid >> 3;
  const int xs_b = tid & 7;

  const int4* Wq_i4 = reinterpret_cast<const int4*>(Wq);
  const int4* qx_i4 = reinterpret_cast<const int4*>(qx_in);
  const int4* w0_base = Wq_i4 + static_cast<size_t>(row0 + r_ld) * k_i4 + c_i4;
  const int4* w1_base = Wq_i4 + static_cast<size_t>(row0 + r_ld + 8) * k_i4 + c_i4;
  const int4* x_base  = qx_i4 + static_cast<size_t>(r_ld) * k_i4 + c_i4;
  const __half* ws_base = Ws + static_cast<size_t>(row0 + ws_r) * k_blk + ws_b;
  const float* xs_base  = xs_in + static_cast<size_t>(xs_m) * k_blk + xs_b;

  // Preload static kt_beg weights BEFORE PDL wait!
  *reinterpret_cast<int4*>(&sm.b.W[0][r_ld][c_i4 * 4])     = dfl_ldl2pf_i4(w0_base + kt_beg * 16);
  *reinterpret_cast<int4*>(&sm.b.W[0][r_ld + 8][c_i4 * 4]) = dfl_ldl2pf_i4(w1_base + kt_beg * 16);
  sm.b.ws[0][ws_r][ws_b] = __half2float(__ldg(ws_base + kt_beg * 8));
  if constexpr (UsePDL) dfl_pdl_wait();
  *reinterpret_cast<int4*>(&sm.b.X[0][r_ld][c_i4 * 4])     = dfl_ldca_i4(x_base + kt_beg * 16);
  if (tid < 64) sm.b.xs[0][xs_m][xs_b] = dfl_ldca_f32(xs_base + kt_beg * 8);
  __syncthreads();

  float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;

  #pragma unroll 1
  for (int it = 0; it < t_per_sk; ++it) {
    const int cur = it & 1;
    const int nxt = cur ^ 1;
    int4 w0_reg = make_int4(0, 0, 0, 0), w1_reg = make_int4(0, 0, 0, 0), x_reg = make_int4(0, 0, 0, 0);
    float ws_reg = 0.0f, xs_reg = 0.0f;
    if (it + 1 < t_per_sk) {
      const int nkt = kt_beg + it + 1;
      w0_reg = dfl_ldl2pf_i4(w0_base + nkt * 16);
      w1_reg = dfl_ldl2pf_i4(w1_base + nkt * 16);
      x_reg  = dfl_ldca_i4(x_base + nkt * 16);
      ws_reg = __half2float(__ldg(ws_base + nkt * 8));
      if (tid < 64) xs_reg = dfl_ldca_f32(xs_base + nkt * 8);
    }

    #pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int b = warp * 2 + u;
      const int kb = b * 8;
      const uint32_t a0 = sm.b.W[cur][gi][kb + tig];
      const uint32_t a2 = sm.b.W[cur][gi][kb + 4 + tig];
      const uint32_t a1 = sm.b.W[cur][gi + 8][kb + tig];
      const uint32_t a3 = sm.b.W[cur][gi + 8][kb + 4 + tig];
      const uint32_t b0 = sm.b.X[cur][gi][kb + tig];
      const uint32_t b1 = sm.b.X[cur][gi][kb + 4 + tig];
      int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
      dfl_mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
      const float sw0 = sm.b.ws[cur][gi][b];
      const float sw1 = sm.b.ws[cur][gi + 8][b];
      const float sx0 = sm.b.xs[cur][c0][b];
      const float sx1 = sm.b.xs[cur][c1][b];
      f0 = fmaf(static_cast<float>(d0), sw0 * sx0, f0);
      f1 = fmaf(static_cast<float>(d1), sw0 * sx1, f1);
      f2 = fmaf(static_cast<float>(d2), sw1 * sx0, f2);
      f3 = fmaf(static_cast<float>(d3), sw1 * sx1, f3);
    }

    if (it + 1 < t_per_sk) {
      *reinterpret_cast<int4*>(&sm.b.W[nxt][r_ld][c_i4 * 4])     = w0_reg;
      *reinterpret_cast<int4*>(&sm.b.W[nxt][r_ld + 8][c_i4 * 4]) = w1_reg;
      *reinterpret_cast<int4*>(&sm.b.X[nxt][r_ld][c_i4 * 4])     = x_reg;
      sm.b.ws[nxt][ws_r][ws_b] = ws_reg;
      if (tid < 64) sm.b.xs[nxt][xs_m][xs_b] = xs_reg;
      __syncthreads();
    }
  }

  __syncthreads();
  sm.red[warp][gi][c0]     = f0;
  sm.red[warp][gi][c1]     = f1;
  sm.red[warp][gi + 8][c0] = f2;
  sm.red[warp][gi + 8][c1] = f3;
  __syncthreads();

  const int r_loc = tid >> 3;  // 0..15
  const int m = tid & 7;       // 0..7
  const float tot = (sm.red[0][r_loc][m] + sm.red[1][r_loc][m]) +
                    (sm.red[2][r_loc][m] + sm.red[3][r_loc][m]);
  Y_out[static_cast<size_t>(sk * DFL_B + m) * N + (row0 + r_loc)] = tot;
  if constexpr (UsePDL) dfl_pdl_trigger();
}
#endif

// Device-Parameterized K=10240 Q8 `fc` Projection (2048 CTAs x 160 thr = WPR=5 warps/row!):
// Each warp owns EXACTLY 2 full 32B blocks/lane (2048B contiguous), 0 loop over K, `__ldcs` + `dp4a_32`!
__global__ void DFL_LAUNCH_BOUNDS(160, 6) k_dfl_fc_q8_k10240_dyn(
    const int8_t* __restrict__ Wq, const __half* __restrict__ Ws,
    const int8_t* qx, const float* xs,
    float* __restrict__ Y, int M, const int32_t* d_M, int N) {
  __shared__ float s_red[5][DFL_B];
  const int mc = d_M ? min(8, dfl_ldca_i32(d_M)) : M;
  const int row = blockIdx.x;
  if (row >= N || mc <= 0) return;

  const int warp = threadIdx.x >> 5;  // 0..4
  const int lane = threadIdx.x & 31;
  const int b0 = warp * 64;
  const int i0 = warp * 128;

  const int4* wp = reinterpret_cast<const int4*>(Wq + static_cast<size_t>(row) * (5 * DFL_H)) + i0;
  const __half* sp = Ws + static_cast<size_t>(row) * 320 + b0;

  const int4 w0 = dfl_ldcs_i4(wp + 2 * lane + 0);
  const int4 w1 = dfl_ldcs_i4(wp + 2 * lane + 1);
  const int4 w2 = dfl_ldcs_i4(wp + 64 + 2 * lane + 0);
  const int4 w3 = dfl_ldcs_i4(wp + 64 + 2 * lane + 1);
  const float s0 = __half2float(__ldg(sp + lane));
  const float s1 = __half2float(__ldg(sp + 32 + lane));

  for (int m = 0; m < mc; ++m) {
    const int4* xp = reinterpret_cast<const int4*>(qx + static_cast<size_t>(m) * (5 * DFL_H)) + i0;
    const int4 x0 = dfl_ldca_i4(xp + 2 * lane + 0);
    const int4 x1 = dfl_ldca_i4(xp + 2 * lane + 1);
    const int4 x2 = dfl_ldca_i4(xp + 64 + 2 * lane + 0);
    const int4 x3 = dfl_ldca_i4(xp + 64 + 2 * lane + 1);
    const float sx0 = dfl_ldca_f32(xs + static_cast<size_t>(m) * 320 + b0 + lane);
    const float sx1 = dfl_ldca_f32(xs + static_cast<size_t>(m) * 320 + b0 + 32 + lane);
    float acc = static_cast<float>(dfl_dp4a_32(w0, w1, x0, x1)) * (s0 * sx0);
    acc = fmaf(static_cast<float>(dfl_dp4a_32(w2, w3, x2, x3)), s1 * sx1, acc);
    const float sum = warp_sum(acc);
    if (lane == 0) s_red[warp][m] = sum;
  }
  __syncthreads();
  if (warp == 0 && lane < mc) {
    Y[static_cast<size_t>(lane) * N + row] =
        (s_red[0][lane] + s_red[1][lane]) + (s_red[2][lane] + s_red[3][lane]) + s_red[4][lane];
  }
}

// Fused ALL-5-LAYER Context KV Q8 Projection + Direct BF16 V-Ring Write!
// Grid: dim3(DFL_KV / 2, 5) = 1280 CTAs x 64 thr (0 SMEM, 0 __syncthreads(), 0 spills, 100% SM saturation for 5.2 MB!)
struct DflCtxKvArgs {
  const int8_t* wq[5];
  const __half* ws[5];
  uint16_t* rv[5];
};

template <typename T>
__device__ __forceinline__ T dfl_pick5(T a0, T a1, T a2, T a3, T a4, int l) {
  return (l == 0) ? a0 : ((l == 1) ? a1 : ((l == 2) ? a2 : ((l == 3) ? a3 : a4)));
}

__global__ void DFL_LAUNCH_BOUNDS(64, 16) k_dfl_ctx_kv_all5_q8_dyn(
    DflCtxKvArgs args, const int8_t* qx, const float* xs,
    const int32_t* d_cpos, int M, const int32_t* d_M, float* __restrict__ k_all5_out) {
  const int mc = d_M ? min(8, dfl_ldca_i32(d_M)) : M;
  if (mc <= 0) return;

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 2 + warp;  // 0..511 (0..255 = K, 256..511 = V)
  const int l = blockIdx.y;               // 0..4
  if (row >= DFL_KV) return;

  const int8_t* wq_l = dfl_pick5(args.wq[0], args.wq[1], args.wq[2], args.wq[3], args.wq[4], l);
  const __half* ws_l = dfl_pick5(args.ws[0], args.ws[1], args.ws[2], args.ws[3], args.ws[4], l);
  uint16_t* rv_l = dfl_pick5(args.rv[0], args.rv[1], args.rv[2], args.rv[3], args.rv[4], l);
  const int4* wp = reinterpret_cast<const int4*>(wq_l + static_cast<size_t>(row) * DFL_H);
  const __half* sp = ws_l + static_cast<size_t>(row) * 64;

  const int4 w0 = dfl_ldcs_i4(wp + 2 * lane + 0);
  const int4 w1 = dfl_ldcs_i4(wp + 2 * lane + 1);
  const int4 w2 = dfl_ldcs_i4(wp + 64 + 2 * lane + 0);
  const int4 w3 = dfl_ldcs_i4(wp + 64 + 2 * lane + 1);
  const float s0 = __half2float(__ldg(sp + lane));
  const float s1 = __half2float(__ldg(sp + 32 + lane));
  const int cpos = dfl_ldca_i32(d_cpos);

  for (int m = 0; m < mc; ++m) {
    const int4* xp = reinterpret_cast<const int4*>(qx + static_cast<size_t>(m) * DFL_H);
    const int4 x0 = dfl_ldca_i4(xp + 2 * lane + 0);
    const int4 x1 = dfl_ldca_i4(xp + 2 * lane + 1);
    const int4 x2 = dfl_ldca_i4(xp + 64 + 2 * lane + 0);
    const int4 x3 = dfl_ldca_i4(xp + 64 + 2 * lane + 1);
    const float sx0 = dfl_ldca_f32(xs + static_cast<size_t>(m) * 64 + lane);
    const float sx1 = dfl_ldca_f32(xs + static_cast<size_t>(m) * 64 + 32 + lane);
    float acc = static_cast<float>(dfl_dp4a_32(w0, w1, x0, x1)) * (s0 * sx0);
    acc = fmaf(static_cast<float>(dfl_dp4a_32(w2, w3, x2, x3)), s1 * sx1, acc);
    const float sum = warp_sum(acc);
    if (lane == 0) {
      if (row < DFL_NKV * DFL_HD) {
        k_all5_out[(static_cast<size_t>(l) * DFL_B + m) * (DFL_NKV * DFL_HD) + row] = sum;
      } else {
        const int v_idx = row - DFL_NKV * DFL_HD;
        const int h = v_idx >> 7;
        const int d = v_idx & 127;
        const int pm = cpos + m;
        rv_l[(static_cast<size_t>(h) * DFL_WIN + (pm & (DFL_WIN - 1))) * DFL_HD + d] = f2bf(sum);
      }
    }
  }
}

// Generic fallback for dynamic M (non-standard shapes)
__global__ void DFL_LAUNCH_BOUNDS(128, 6) k_dfl_lin_q8_gen(
    const int8_t* __restrict__ Wq, const __half* __restrict__ Ws,
    const int8_t* qx, const float* xs,
    float* __restrict__ Y, int M, const int32_t* d_M, int N, int K) {
  const int mc = d_M ? min(8, dfl_ldca_i32(d_M)) : M;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + warp;
  if (row >= N || mc <= 0) return;

  const int nblks = K >> 5;
  const int4* wp = reinterpret_cast<const int4*>(Wq + static_cast<size_t>(row) * K);
  const __half* sp = Ws + static_cast<size_t>(row) * nblks;
  float acc[DFL_B] = {};
  for (int blk = lane; blk < nblks; blk += 32) {
    const int4 w0 = dfl_ldcs_i4(wp + 2 * blk + 0);
    const int4 w1 = dfl_ldcs_i4(wp + 2 * blk + 1);
    const float wsc = __half2float(__ldg(sp + blk));
    #pragma unroll
    for (int m = 0; m < DFL_B; ++m) {
      if (m < mc) {
        const int4* xp = reinterpret_cast<const int4*>(qx + static_cast<size_t>(m) * K);
        const int4 x0 = dfl_ldca_i4(xp + 2 * blk + 0);
        const int4 x1 = dfl_ldca_i4(xp + 2 * blk + 1);
        acc[m] = fmaf(static_cast<float>(dfl_dp4a_32(w0, w1, x0, x1)),
                      wsc * dfl_ldca_f32(xs + static_cast<size_t>(m) * nblks + blk), acc[m]);
      }
    }
  }
  #pragma unroll
  for (int m = 0; m < DFL_B; ++m) {
    if (m < mc) {
      const float sum = warp_sum(acc[m]);
      if (lane == 0) Y[static_cast<size_t>(m) * N + row] = sum;
    }
  }
}

static void launch_dfl_linear_prepped(const DFlashWeight& w, int mc, const int32_t* d_mc,
                                      const uint16_t* x_bf16, const int8_t* qx, const float* xs,
                                      float* y, cudaStream_t st) {
  const int N = w.rows, K = w.cols;
  if (w.dtype == DT_BF16) {
    const auto* wb = static_cast<const uint16_t*>(w.data);
    const int n16 = (N + 15) / 16;
    const int m_use = d_mc ? 8 : mc;
    if (n16 <= 256) {
      k_dfl_mma_bf16<8><<<n16, 256, 0, st>>>(wb, x_bf16, y, m_use, N, K);
    } else {
      k_dfl_mma_bf16<4><<<(n16 + 1) / 2, 256, 0, st>>>(wb, x_bf16, y, m_use, N, K);
    }
  } else {
    const auto* wq = static_cast<const int8_t*>(w.data);
    const auto* ws = static_cast<const __half*>(w.scale);
    if (!d_mc && mc == DFL_B && K == DFL_H) {
      k_dfl_lin_q8_k2048_m8<<<(N + 1) / 2, 64, 0, st>>>(wq, ws, qx, xs, y, N);
    } else if (!d_mc && mc == DFL_B && K == 6144) {
      k_dfl_down_q8_k6144_m8<<<N, 96, 0, st>>>(wq, ws, qx, xs, y, N);
    } else if (K == 5 * DFL_H) {
      k_dfl_fc_q8_k10240_dyn<<<N, 160, 0, st>>>(wq, ws, qx, xs, y, mc, d_mc, N);
    } else {
      k_dfl_lin_q8_gen<<<(N + 3) / 4, 128, 0, st>>>(wq, ws, qx, xs, y, mc, d_mc, N, K);
    }
  }
}

// ---------------------------------------------------------------------------
// QK-Norm + NeoX RoPE (HD=128)
// ---------------------------------------------------------------------------
__device__ __forceinline__ float dfl_norm_rope128(
    float x, const uint16_t* __restrict__ w, const float* __restrict__ rope_inv,
    int pos, float eps, float* sh4, float* v128) {
  const int d = threadIdx.x;
  float s = warp_sum(x * x);
  if ((d & 31) == 0) sh4[d >> 5] = s;
  __syncthreads();
  const float rr = rsqrtf((sh4[0] + sh4[1] + sh4[2] + sh4[3]) * (1.0f / 128.0f) + eps);
  v128[d] = rr * x * bf2f(w[d]);
  __syncthreads();
  const int i = d & 63;
  float sn, cs;
  sincosf(static_cast<float>(pos) * __ldg(rope_inv + i), &sn, &cs);
  return (d < 64) ? (v128[d] * cs - v128[d + 64] * sn) : (v128[d] * cs + v128[d - 64] * sn);
}

__global__ void __launch_bounds__(128) k_dfl_qkv_norm_rope(
    const float* qkv, const uint16_t* __restrict__ qn, const uint16_t* __restrict__ kn,
    const float* __restrict__ rope_inv, const int32_t* d_pos, float eps,
    float* __restrict__ q_out, float* __restrict__ k_out, float* __restrict__ v_out) {
  __shared__ float sh4[4];
  __shared__ float v128[DFL_HD];
  const int m = blockIdx.x;
  const int h = blockIdx.y;
  const int d = threadIdx.x;
  const float* src = qkv + static_cast<size_t>(m) * DFL_QKV;
  const int pm = dfl_ldca_i32(d_pos) + m;
  if (h >= DFL_NH + DFL_NKV) {
    const int hv = h - (DFL_NH + DFL_NKV);
    v_out[(static_cast<size_t>(m) * DFL_NKV + hv) * DFL_HD + d] =
        src[DFL_NH * DFL_HD + DFL_NKV * DFL_HD + hv * DFL_HD + d];
    return;
  }
  if (h < DFL_NH) {
    const float x = src[h * DFL_HD + d];
    q_out[(static_cast<size_t>(m) * DFL_NH + h) * DFL_HD + d] =
        dfl_norm_rope128(x, qn, rope_inv, pm, eps, sh4, v128);
  } else {
    const int hk = h - DFL_NH;
    const float x = src[DFL_NH * DFL_HD + hk * DFL_HD + d];
    k_out[(static_cast<size_t>(m) * DFL_NKV + hk) * DFL_HD + d] =
        dfl_norm_rope128(x, kn, rope_inv, pm, eps, sh4, v128);
  }
}

__global__ void __launch_bounds__(128) k_dfl_ctx_kv_ring(
    const float* kv_ctx, const uint16_t* __restrict__ kn, const float* __restrict__ rope_inv,
    const int32_t* d_cpos, const int32_t* d_mc, float eps,
    uint16_t* __restrict__ rk, uint16_t* __restrict__ rv) {
  __shared__ float sh4[4];
  __shared__ float v128[DFL_HD];
  const int m = blockIdx.x;
  if (d_mc && m >= min(8, dfl_ldca_i32(d_mc))) return;
  const int y = blockIdx.y;
  const int h = y & 1;
  const int d = threadIdx.x;
  const int pm = dfl_ldca_i32(d_cpos) + m;
  const size_t dst_off = (static_cast<size_t>(h) * DFL_WIN + (pm & (DFL_WIN - 1))) * DFL_HD + d;
  const float* src = kv_ctx + static_cast<size_t>(m) * DFL_KV;
  if (y >= DFL_NKV) {
    rv[dst_off] = f2bf(src[DFL_NKV * DFL_HD + h * DFL_HD + d]);
    return;
  }
  const float x = src[h * DFL_HD + d];
  rk[dst_off] = f2bf(dfl_norm_rope128(x, kn, rope_inv, pm, eps, sh4, v128));
}

// Fused ALL-5-LAYER K RMSNorm + NeoX RoPE -> Circular BF16 rk[0..4] in 1 launch!
// Grid: dim3(8, kNKV, kLayers) = 80 CTAs x 128 thr
struct DflCtxKArgs {
  const uint16_t* kn[5];
  uint16_t* rk[5];
};

__global__ void __launch_bounds__(128) k_dfl_ctx_k_norm_rope_all5(
    const float* k_all5, DflCtxKArgs args, const float* __restrict__ rope_inv,
    const int32_t* d_cpos, int M, const int32_t* d_M, float eps) {
  __shared__ float sh4[4];
  __shared__ float v128[DFL_HD];
  const int mc = d_M ? min(8, dfl_ldca_i32(d_M)) : M;
  const int m = blockIdx.x;
  if (m >= mc) return;
  const int h = blockIdx.y;  // 0..DFL_NKV-1
  const int l = blockIdx.z;  // 0..4
  const int d = threadIdx.x;
  const int pm = dfl_ldca_i32(d_cpos) + m;
  const size_t dst_off = (static_cast<size_t>(h) * DFL_WIN + (pm & (DFL_WIN - 1))) * DFL_HD + d;
  const float x = dfl_ldca_f32(k_all5 + (static_cast<size_t>(l) * DFL_B + m) * (DFL_NKV * DFL_HD) + h * DFL_HD + d);
  const uint16_t* kn_l = dfl_pick5(args.kn[0], args.kn[1], args.kn[2], args.kn[3], args.kn[4], l);
  uint16_t* rk_l = dfl_pick5(args.rk[0], args.rk[1], args.rk[2], args.rk[3], args.rk[4], l);
  rk_l[dst_off] = f2bf(dfl_norm_rope128(x, kn_l, rope_inv, pm, eps, sh4, v128));
}

// ---------------------------------------------------------------------------
// 2-Pass Split-K Sliding-Window GQA Attention + Fused Combine-and-Prep
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) k_dfl_attn_part(
    const float* __restrict__ q, const float* __restrict__ kb, const float* __restrict__ vb,
    const uint16_t* __restrict__ rk, const uint16_t* __restrict__ rv,
    const int32_t* d_pos, int is_causal, float* __restrict__ part) {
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

  const int p = dfl_ldca_i32(d_pos);
  const int k0 = max(0, p - (DFL_WIN - 1));
  const int nctx = max(0, p - k0);
  const int chunk = max(32, (nctx + DFL_DCTX - 1) / DFL_DCTX);
  const int j0 = s * chunk;
  const int cnt = max(0, min(nctx, j0 + chunk) - j0);

  if (s < DFL_DCTX && cnt == 0) {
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
#if Q4_IS_HIP
    // All 8 warps reach this point uniformly (s = blockIdx.y, cnt is CTA-uniform);
    // __syncthreads() drains DS stores (s_waitcnt lgkmcnt(0) / s_wait_dscnt 0) before cross-lane s_p reads.
    __syncthreads();
#else
    __syncwarp();
#endif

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

// Fused attention combine + direct Q8_32 / BF16 activation prep (only visits active splits + self!)
__global__ void __launch_bounds__(128) k_dfl_attn_comb_prep(
    const float* part, const int32_t* d_pos, uint16_t* __restrict__ x_bf16,
    int8_t* __restrict__ qx, float* __restrict__ xs) {
  const int h = blockIdx.x;
  const int m = blockIdx.y;
  const int d = threadIdx.x;  // 0..127 (4 warps = 4 Q8_32 blocks!)
  const int warp = d >> 5;
  const int lane = d & 31;

  const int p = dfl_ldca_i32(d_pos);
  const int k0 = max(0, p - (DFL_WIN - 1));
  const int nctx = max(0, p - k0);
  const int chunk = max(32, (nctx + DFL_DCTX - 1) / DFL_DCTX);
  const int n_act = (nctx > 0) ? ((nctx + chunk - 1) / chunk) : 0;

  const size_t hm_off = (static_cast<size_t>(h) * DFL_B + m) * DFL_DPART;
  const size_t s_stride = static_cast<size_t>(DFL_NH) * DFL_B * DFL_DPART;

  float mx = dfl_ldca_f32(part + static_cast<size_t>(DFL_DCTX) * s_stride + hm_off);
  for (int s = 0; s < n_act; ++s) {
    mx = fmaxf(mx, dfl_ldca_f32(part + static_cast<size_t>(s) * s_stride + hm_off));
  }
  float L = 0.0f, O = 0.0f;
  for (int s = 0; s < n_act; ++s) {
    const float* pp = part + static_cast<size_t>(s) * s_stride + hm_off;
    const float ms = dfl_ldca_f32(pp);
    if (ms == neg_inf()) continue;
    const float cf = __expf(ms - mx);
    L = fmaf(dfl_ldca_f32(pp + 1), cf, L);
    O = fmaf(dfl_ldca_f32(pp + 4 + d), cf, O);
  }
  {
    const float* pp = part + static_cast<size_t>(DFL_DCTX) * s_stride + hm_off;
    const float ms = dfl_ldca_f32(pp);
    if (ms != neg_inf()) {
      const float cf = __expf(ms - mx);
      L = fmaf(dfl_ldca_f32(pp + 1), cf, L);
      O = fmaf(dfl_ldca_f32(pp + 4 + d), cf, O);
    }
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
// Fused LM Head + Per-CTA Warp-Level Top-16 (LMH_GROUPS=1020 = 170 SMs x 6 exact, cnt<=256!):
//   - Zero-barrier warp-level Top-16 across all 7 draft tokens simultaneously (224 barriers -> 0!)
//   - BF16     : Native Tensor Core `mma.sync.m16n8k16` zero-SHFL LDG.32
//   - Q8_32    : Zero-SHFL LDG.32 INT8 TC `mma.sync.m16n8k32` + 2-stage prefetch (9.2 KB SMEM -> 6 CTAs/SM!)
//   - LNORD K8 : 128-thr + 1-block nx[4] prefetch + L1-cached qx (15.5 KB SMEM -> 6 CTAs/SM!)
// ---------------------------------------------------------------------------
template <int NWARPS>
__device__ __forceinline__ void cta_extract_top16_all7_warp(
    const float s_lg[DFL_J][LMH_MAX_CNT], int cnt, int v0, int g_cta,
    float* __restrict__ part_val, int32_t* __restrict__ part_id) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;

  for (int j = warp; j < DFL_J; j += NWARPS) {
    float v[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int r = lane + (k << 5);
      v[k] = (r < cnt) ? s_lg[j][r] : neg_inf();
    }
    float lv = v[0];
    int best_k = 0;
    #pragma unroll
    for (int k = 1; k < 8; ++k) {
      if (v[k] > lv) { lv = v[k]; best_k = k; }
    }
    int32_t li = (lv > neg_inf()) ? (v0 + lane + (best_k << 5)) : 0x7fffffff;

    float out_v = neg_inf();
    int32_t out_i = 0x7fffffff;
    #pragma unroll
    for (int t = 0; t < DFL_TOPK; ++t) {
      float bv = lv;
      int32_t bi = li;
      #pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
      }
      if (lane == t) {
        out_v = bv;
        out_i = bi;
      }
      if (li == bi && bi != 0x7fffffff) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
          if (k == best_k) v[k] = neg_inf();
        }
        lv = v[0];
        best_k = 0;
        #pragma unroll
        for (int k = 1; k < 8; ++k) {
          if (v[k] > lv) { lv = v[k]; best_k = k; }
        }
        li = (lv > neg_inf()) ? (v0 + lane + (best_k << 5)) : 0x7fffffff;
      }
    }
    if (lane < DFL_TOPK) {
      const size_t off = (static_cast<size_t>(j) * LMH_GROUPS + g_cta) * DFL_TOPK + lane;
      part_val[off] = out_v;
      part_id[off] = out_i;
    }
  }
}

__global__ void __launch_bounds__(256) k_dfl_lmhead_top16_mma_bf16(
    const uint16_t* __restrict__ W, const uint16_t* hf_bf16_pad8, int V, float mul,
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
#if Q4_HAS_SM80
    #pragma unroll 4
#else
    #pragma unroll 1
#endif
    for (int k2 = 0; k2 < K2; k2 += 8) {
      const uint32_t a0 = ok0 ? dfl_ldl2pf_u32(wp0 + k2 + tid4) : 0u;
      const uint32_t a2 = ok0 ? dfl_ldl2pf_u32(wp0 + k2 + 4 + tid4) : 0u;
      const uint32_t a1 = ok1 ? dfl_ldl2pf_u32(wp1 + k2 + tid4) : 0u;
      const uint32_t a3 = ok1 ? dfl_ldl2pf_u32(wp1 + k2 + 4 + tid4) : 0u;
      const uint32_t b0 = dfl_ldca_u32(xp + k2 + tid4);
      const uint32_t b1 = dfl_ldca_u32(xp + k2 + 4 + tid4);
      dfl_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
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

  cta_extract_top16_all7_warp<8>(s_lg, cnt, v0, g, part_val, part_id);
}

// 1020-CTA 128-thr 6-CTA/SM (1.00 EXACT WAVE!) 2-Stage Prefetch + PDL Q8_32 Draft LM Head + Warp Top-16!
//   - 8.9 KiB SMEM -> 6 CTAs/SM (1020/1020 = 1.00 exact wave on RTX 5090, 0 tail wave!)
//   - 1-row-ahead register prefetch overlaps 508 MB DRAM fetch with 7-token dp4a_32 compute + pre-PDL row-0 prefetch!
//   - 100% BIT-EXACT logits & tau with original dp4a_32 draft LM head!
template <bool UsePDL = false>
__global__ void DFL_LAUNCH_BOUNDS(128, 6) k_dfl_lmhead_top16_q8_smem(
    const int8_t* __restrict__ Wq, const __half* __restrict__ Ws,
    const int8_t* qx, const float* xs, int V, float mul,
    float* __restrict__ part_val, int32_t* __restrict__ part_id) {
  constexpr int NBLKS = DFL_H >> 5;  // 64
  __shared__ float s_xs[DFL_J][NBLKS];       // 1.75 KiB
  __shared__ float s_lg[DFL_J][LMH_MAX_CNT]; // 7.00 KiB

  const int g = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int rpc = (V + LMH_GROUPS - 1) / LMH_GROUPS;
  const int v0 = g * rpc;
  const int v1 = min(V, v0 + rpc);
  const int cnt = max(0, v1 - v0);

  // Preload first row's 2048B weight burst BEFORE PDL wait (100% hidden behind Layer-4 final RMSNorm!)
  int4 w0 = make_int4(0, 0, 0, 0), w1 = make_int4(0, 0, 0, 0);
  int4 w2 = make_int4(0, 0, 0, 0), w3 = make_int4(0, 0, 0, 0);
  float s0 = 0.0f, s1 = 0.0f;
  if (warp < cnt) {
    const int v = v0 + warp;
    const int4* wp = reinterpret_cast<const int4*>(Wq + static_cast<size_t>(v) * DFL_H);
    const __half* sp = Ws + static_cast<size_t>(v) * NBLKS;
    w0 = dfl_ldcs_i4(wp + 2 * lane + 0);
    w1 = dfl_ldcs_i4(wp + 2 * lane + 1);
    w2 = dfl_ldcs_i4(wp + 64 + 2 * lane + 0);
    w3 = dfl_ldcs_i4(wp + 64 + 2 * lane + 1);
    s0 = __half2float(__ldg(sp + lane));
    s1 = __half2float(__ldg(sp + 32 + lane));
  }
  if constexpr (UsePDL) dfl_pdl_wait();

  for (int i = tid; i < DFL_J * NBLKS; i += 128) {
    s_xs[i >> 6][i & 63] = dfl_ldca_f32(xs + i) * mul;
  }
  __syncthreads();

  for (int r = warp; r < cnt; r += 4) {
    // Issue next row's 2048B DRAM burst BEFORE computing current row's 7 dp4a_32 dot products!
    int4 nw0 = make_int4(0, 0, 0, 0), nw1 = make_int4(0, 0, 0, 0);
    int4 nw2 = make_int4(0, 0, 0, 0), nw3 = make_int4(0, 0, 0, 0);
    float ns0 = 0.0f, ns1 = 0.0f;
    if (r + 4 < cnt) {
      const int vn = v0 + r + 4;
      const int4* wpn = reinterpret_cast<const int4*>(Wq + static_cast<size_t>(vn) * DFL_H);
      const __half* spn = Ws + static_cast<size_t>(vn) * NBLKS;
      nw0 = dfl_ldcs_i4(wpn + 2 * lane + 0);
      nw1 = dfl_ldcs_i4(wpn + 2 * lane + 1);
      nw2 = dfl_ldcs_i4(wpn + 64 + 2 * lane + 0);
      nw3 = dfl_ldcs_i4(wpn + 64 + 2 * lane + 1);
      ns0 = __half2float(__ldg(spn + lane));
      ns1 = __half2float(__ldg(spn + 32 + lane));
    }

    #pragma unroll
    for (int j = 0; j < DFL_J; ++j) {
      const int4* xp = reinterpret_cast<const int4*>(qx + static_cast<size_t>(j) * DFL_H);
      const int4 x0 = dfl_ldca_i4(xp + 2 * lane + 0);
      const int4 x1 = dfl_ldca_i4(xp + 2 * lane + 1);
      const int4 x2 = dfl_ldca_i4(xp + 64 + 2 * lane + 0);
      const int4 x3 = dfl_ldca_i4(xp + 64 + 2 * lane + 1);
      float acc = static_cast<float>(dfl_dp4a_32(w0, w1, x0, x1)) * (s0 * s_xs[j][lane]);
      acc = fmaf(static_cast<float>(dfl_dp4a_32(w2, w3, x2, x3)), s1 * s_xs[j][32 + lane], acc);
      const float s = warp_sum(acc);
      if (lane == 0) s_lg[j][r] = s;
    }
    w0 = nw0; w1 = nw1; w2 = nw2; w3 = nw3;
    s0 = ns0; s1 = ns1;
  }
  __syncthreads();

  cta_extract_top16_all7_warp<4>(s_lg, cnt, v0, g, part_val, part_id);
  if constexpr (UsePDL) dfl_pdl_trigger();
}

__global__ void __launch_bounds__(256) k_dfl_lmhead_top16_nvfp4_smem(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ Ws, const float* __restrict__ Wout,
    const float* hf_f32, int V, float mul,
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
    const float4 fv = dfl_ldca_f4(reinterpret_cast<const float4*>(hf_f32 + static_cast<size_t>(j) * DFL_H) + k);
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
    const uint4 w0 = dfl_ldl2pf_u4(wp + lane);
    const uint4 w1 = dfl_ldl2pf_u4(wp + lane + 32);
    const float2 sc0 = dfl_e4m3x2_f2(__ldg(sp + lane));
    const float2 sc1 = dfl_e4m3x2_f2(__ldg(sp + lane + 32));

    float acc[DFL_J] = {};
    auto accum_word = [&](uint32_t word, int h2_off, float sc) {
      const __half2 d0 = dfl_e2m1x2_h2(word);
      const __half2 d1 = dfl_e2m1x2_h2(word >> 8);
      const __half2 d2 = dfl_e2m1x2_h2(word >> 16);
      const __half2 d3 = dfl_e2m1x2_h2(word >> 24);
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

  cta_extract_top16_all7_warp<8>(s_lg, cnt, v0, g, part_val, part_id);
}

// 1020-CTA 128-thr LNORD K=8 LM Head + Pre-PDL s_lut & nx[4] Register Prefetch + Warp Top-16
// Removes 14 KiB s_qx (L1-resident via q4_ldca_u4 while lno uses L1::no_allocate) -> 15.5 KiB SMEM -> 6 CTAs/SM = 1 wave!
template <bool UsePDL = false>
__global__ void DFL_LAUNCH_BOUNDS(128, 6) k_dfl_lmhead_top16_lnord_k8_smem(
    const uint4* __restrict__ lno, const uint16_t* __restrict__ lut8, const float* __restrict__ tau,
    const int8_t* qx, const float* alpha, int V, float mul,
    float* __restrict__ part_val, int32_t* __restrict__ part_id) {
  __shared__ __align__(16) uint16_t s_lut[4096];
  __shared__ float s_al[DFL_J][4];
  __shared__ float s_lg[DFL_J][LMH_MAX_CNT];

  const int g_cta = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gi = lane >> 2;
  const int tig = lane & 3;
  const int c0 = 2 * tig;
  const int c1 = c0 + 1;
  const int src = (lane & ~3) | ((tig + 3) & 3);

  const int ntiles = V >> 4;
  const int base_t = ntiles / LMH_GROUPS;
  const int rem_t = ntiles % LMH_GROUPS;
  const int t0 = g_cta * base_t + min(g_cta, rem_t);
  const int t_cnt = base_t + (g_cta < rem_t ? 1 : 0);
  const int t_end = t0 + t_cnt;

  // Preload static s_lut[4096] AND first tile's nx[4] BEFORE PDL wait (100% hidden behind rot_in!)
  for (int i = tid; i < 512; i += 128) {
    reinterpret_cast<uint4*>(s_lut)[i] = __ldg(reinterpret_cast<const uint4*>(lut8) + i);
  }
  const int first_tile = t0 + warp;
  uint4 nx[4];
  if (first_tile < t_end) {
    const uint4* sp0 = lno + static_cast<size_t>(first_tile) * 8 * 4 * 32 + lane;
    #pragma unroll
    for (int u = 0; u < 4; ++u) nx[u] = dfl_ldl2pf_u4(sp0 + 32 * u);
  }
  if constexpr (UsePDL) dfl_pdl_wait();
  if (tid < DFL_J * 4) {
    s_al[tid >> 2][tid & 3] = dfl_ldca_f32(alpha + tid) * mul;
  }
  __syncthreads();

  auto pair_a = [&](unsigned p, unsigned q) -> unsigned {
    const unsigned W = q | (p << 4);
    return static_cast<unsigned>(s_lut[W & 0xFFFu]) |
           (static_cast<unsigned>(s_lut[(W >> 8) & 0xFFFu]) << 16);
  };

  for (int tile = first_tile; tile < t_end; tile += 4) {
    const int tile_nxt = tile + 4;
    const uint4* sp = lno + static_cast<size_t>(tile) * 8 * 4 * 32 + lane;
    float pacc0 = 0.0f, pacc1 = 0.0f, pacc2 = 0.0f, pacc3 = 0.0f;
    int d[4] = {0, 0, 0, 0};
#if !Q4_HAS_SM80
    int acc0[DFL_J];
    int acc1[DFL_J];
#endif

    #pragma unroll 1
    for (int bi = 0; bi < 8; ++bi) {
      const int grp = bi >> 1;
      const int blk = bi & 1;
#if !Q4_HAS_SM80
      if (blk == 0) {
        #pragma unroll
        for (int t = 0; t < DFL_J; ++t) { acc0[t] = 0; acc1[t] = 0; }
      }
#endif
      unsigned w[16];
      #pragma unroll
      for (int u = 0; u < 4; ++u) {
        w[4 * u + 0] = nx[u].x; w[4 * u + 1] = nx[u].y;
        w[4 * u + 2] = nx[u].z; w[4 * u + 3] = nx[u].w;
      }
#if Q4_HAS_SM80
      if (bi < 7) {
        const uint4* sp_n = sp + static_cast<size_t>(bi + 1) * 128;
        #pragma unroll
        for (int u = 0; u < 4; ++u) nx[u] = dfl_ldl2pf_u4(sp_n + 32 * u);
      } else if (tile_nxt < t_end) {
        const uint4* sp_n = lno + static_cast<size_t>(tile_nxt) * 8 * 4 * 32 + lane;
        #pragma unroll
        for (int u = 0; u < 4; ++u) nx[u] = dfl_ldl2pf_u4(sp_n + 32 * u);
      }
#endif

      const uint4* xp = (gi < DFL_J)
          ? reinterpret_cast<const uint4*>(qx + static_cast<size_t>(gi) * DFL_H + grp * 512 + blk * 256 + 64 * tig)
          : nullptr;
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
        if ((m & 1) == 0) xb = xp ? dfl_ldca_u4(xp + (m >> 1)) : make_uint4(0u, 0u, 0u, 0u);
        uint2 b = (m & 1) ? make_uint2(xb.z, xb.w) : make_uint2(xb.x, xb.y);
#if Q4_HAS_SM80
        dfl_mma_m16n8k32_s8(d[0], d[1], d[2], d[3], A[0], A[1], A[2], A[3], b.x, b.y);
#else
        // Deferred K-slice direct __dp4a accumulation across all 16 steps of the H512 group
        // (eliminates 32 shfl_xor per m-step on V100 sm_70 & AMD RDNA 3/4, bit-exact integer dot).
        #pragma unroll
        for (int t = 0; t < DFL_J; ++t) {
          const int src_b = (t << 2) | tig;
          const int bx = static_cast<int>(__shfl_sync(0xffffffffu, b.x, src_b));
          const int by = static_cast<int>(__shfl_sync(0xffffffffu, b.y, src_b));
          acc0[t] = __dp4a(static_cast<int>(A[0]), bx, __dp4a(static_cast<int>(A[2]), by, acc0[t]));
          acc1[t] = __dp4a(static_cast<int>(A[1]), bx, __dp4a(static_cast<int>(A[3]), by, acc1[t]));
        }
#endif
      }
#if !Q4_HAS_SM80
      if (bi < 7) {
        const uint4* sp_n = sp + static_cast<size_t>(bi + 1) * 128;
        #pragma unroll
        for (int u = 0; u < 4; ++u) nx[u] = dfl_ldl2pf_u4(sp_n + 32 * u);
      } else if (tile_nxt < t_end) {
        const uint4* sp_n = lno + static_cast<size_t>(tile_nxt) * 8 * 4 * 32 + lane;
        #pragma unroll
        for (int u = 0; u < 4; ++u) nx[u] = dfl_ldl2pf_u4(sp_n + 32 * u);
      }
#endif
      if (blk == 1) {
#if !Q4_HAS_SM80
        d[0] = d[1] = d[2] = d[3] = 0;
        #pragma unroll
        for (int t = 0; t < DFL_J; ++t) {
          acc0[t] += __shfl_xor_sync(0xffffffffu, acc0[t], 1);
          acc0[t] += __shfl_xor_sync(0xffffffffu, acc0[t], 2);
          acc1[t] += __shfl_xor_sync(0xffffffffu, acc1[t], 1);
          acc1[t] += __shfl_xor_sync(0xffffffffu, acc1[t], 2);
          if (t == c0) { d[0] = acc0[t]; d[2] = acc1[t]; }
          if (t == c1) { d[1] = acc0[t]; d[3] = acc1[t]; }
        }
#endif
        if (c0 < DFL_J) {
          const float a0 = s_al[c0][grp];
          pacc0 = __fadd_rn(pacc0, __fmul_rn(a0, static_cast<float>(d[0])));
          pacc2 = __fadd_rn(pacc2, __fmul_rn(a0, static_cast<float>(d[2])));
        }
        if (c1 < DFL_J) {
          const float a1 = s_al[c1][grp];
          pacc1 = __fadd_rn(pacc1, __fmul_rn(a1, static_cast<float>(d[1])));
          pacc3 = __fadd_rn(pacc3, __fmul_rn(a1, static_cast<float>(d[3])));
        }
        d[0] = d[1] = d[2] = d[3] = 0;
      }
    }
    const int n0 = tile * 16 + gi;
    const int n1 = n0 + 8;
    const float s0 = __ldg(tau + n0);
    const float s1 = __ldg(tau + n1);
    const int lr0 = (tile - t0) * 16 + gi;
    const int lr1 = lr0 + 8;
    if (c0 < DFL_J) { s_lg[c0][lr0] = __fmul_rn(pacc0, s0); s_lg[c0][lr1] = __fmul_rn(pacc2, s1); }
    if (c1 < DFL_J) { s_lg[c1][lr0] = __fmul_rn(pacc1, s0); s_lg[c1][lr1] = __fmul_rn(pacc3, s1); }
  }
  __syncthreads();

  cta_extract_top16_all7_warp<4>(s_lg, t_cnt * 16, t0 * 16, g_cta, part_val, part_id);
  if constexpr (UsePDL) dfl_pdl_trigger();
}

template <bool UsePDL = false>
__global__ void __launch_bounds__(256) k_dfl_top16_merge(
    const float* part_val, const int32_t* part_id,
    float* __restrict__ top_val, int32_t* __restrict__ top_id) {
  static_assert(LMH_GROUPS <= 1024, "up to 4 lists per thread for 256 threads");
  __shared__ float s_wv[8];
  __shared__ int32_t s_wi[8];
  __shared__ int32_t s_win;

  const int j = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  if constexpr (UsePDL) dfl_pdl_wait();

  const float* pv = part_val + static_cast<size_t>(j) * LMH_GROUPS * DFL_TOPK;
  const int32_t* pi = part_id + static_cast<size_t>(j) * LMH_GROUPS * DFL_TOPK;
  int p[4] = {0, 0, 0, 0};
  float cv[4];
  int32_t ci[4];
  #pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int g = tid + k * 256;
    if (g < LMH_GROUPS) {
      cv[k] = dfl_ldca_f32(pv + g * DFL_TOPK);
      ci[k] = dfl_ldca_i32(pi + g * DFL_TOPK);
    } else {
      cv[k] = neg_inf();
      ci[k] = 0x7fffffff;
    }
  }

  for (int t = 0; t < DFL_TOPK; ++t) {
    float bv = cv[0];
    int32_t bi = ci[0];
    #pragma unroll
    for (int k = 1; k < 4; ++k) {
      if (cv[k] > bv || (cv[k] == bv && ci[k] < bi)) { bv = cv[k]; bi = ci[k]; }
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
      if (ci[k] == win && win != 0x7fffffff) {
        ++p[k];
        const int g = tid + k * 256;
        if (g < LMH_GROUPS && p[k] < DFL_TOPK) {
          cv[k] = dfl_ldca_f32(pv + g * DFL_TOPK + p[k]);
          ci[k] = dfl_ldca_i32(pi + g * DFL_TOPK + p[k]);
        } else {
          cv[k] = neg_inf();
          ci[k] = 0x7fffffff;
        }
      }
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
    const float* hp, const float* top_val,
    const int32_t* top_id, DFlashWeight pred_cb, DFlashWeight succ_cb,
    const int32_t* d_prev_tok, float* __restrict__ sel_scores,
    int32_t* __restrict__ out_toks, int V) {
  __shared__ float s_a[DFL_RANK];
  __shared__ float s_sc[DFL_TOPK];
  __shared__ int32_t s_cand[DFL_TOPK];
  __shared__ int32_t s_pred;

  const int tid = threadIdx.x;
  const int w = tid >> 5;
  const int lane = tid & 31;
  const int v_pred = (pred_cb.rows > 0 && pred_cb.rows < V) ? pred_cb.rows : V;
  const int v_succ = (succ_cb.rows > 0 && succ_cb.rows < V) ? succ_cb.rows : V;

  if (tid == 0) {
    const int32_t p0 = dfl_ldca_i32(d_prev_tok);
    s_pred = (p0 >= 0 && p0 < v_pred) ? p0 : -1;
  }
  __syncthreads();

  for (int j = 0; j < DFL_J; ++j) {
    const int32_t pred = s_pred;
    const bool pred_ok = (pred >= 0 && pred < v_pred);
    if (tid < DFL_RANK) {
      s_a[tid] = pred_ok ? (cb_load(pred_cb, pred, tid) * hp[static_cast<size_t>(j) * DFL_RANK + tid]) : 0.0f;
    }
    __syncthreads();

    const int32_t cand = top_id[j * DFL_TOPK + w];
    const bool cand_ok = (cand >= 0 && cand < v_succ);
    float sm = 0.0f;
    if (cand_ok) {
      #pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int r = lane + k * 32;
        sm += s_a[r] * cb_load(succ_cb, cand, r);
      }
    }
    sm = warp_sum(sm);
    if (lane == 0) {
      const float sc = cand_ok ? (top_val[j * DFL_TOPK + w] + sm) : neg_inf();
      s_sc[w] = sc;
      s_cand[w] = cand_ok ? cand : -1;
      if (sel_scores) sel_scores[j * DFL_TOPK + w] = sc;
    }
    __syncthreads();

    if (tid == 0) {
      int best = -1;
      float bv = neg_inf();
      for (int c = 0; c < DFL_TOPK; ++c) {
        if (s_cand[c] >= 0) {
          const float v = s_sc[c];
          if (best < 0 || v > bv || (!(bv == bv) && (v == v))) {
            bv = v;
            best = c;
          }
        }
      }
      const int32_t chosen = (best >= 0) ? s_cand[best] : 0;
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
  dfl_erase_rope_inv(this);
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
  float* d_rope_inv = static_cast<float*>(alloc_gpu(sizeof(h_inv)));
  cuda_chk(cudaMemcpy(d_rope_inv, h_inv, sizeof(h_inv), cudaMemcpyHostToDevice), "cudaMemcpy(d_rope_inv)");
  dfl_set_rope_inv(this, d_rope_inv);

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
    cuda_chk(q4_h2d_staged(d, mf.base + e.offset, e.bytes), "upload_bf16");
    return static_cast<const uint16_t*>(d);
  };

  auto upload_weight = [&](const std::string& name) -> DFlashWeight {
    const auto& e = get_e(name);
    DFlashWeight w{};
    w.dtype = e.dtype;
    w.rows = e.shape[0];
    w.cols = e.shape[1];
    void* d = alloc_gpu(e.bytes);
    cuda_chk(q4_h2d_staged(d, mf.base + e.offset, e.bytes), "upload_w_data");
    w.data = d;
    if (e.dtype == DT_Q8_32) {
      void* s = alloc_gpu(e.scale_bytes);
      cuda_chk(q4_h2d_staged(s, mf.base + e.scale_offset, e.scale_bytes), "upload_w_scale");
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
  d_kv_ctx_ = static_cast<float*>(alloc_gpu(std::max<size_t>(max_cap_t_, 20) * DFL_KV * sizeof(float)));
  d_cpos_ = static_cast<int32_t*>(alloc_gpu(sizeof(int32_t)));
#if defined(YSKN_HIP_RDNA4)
  d_n0_ = static_cast<int32_t*>(alloc_gpu(sizeof(int32_t)));
  d_n1_ = static_cast<int32_t*>(alloc_gpu(sizeof(int32_t)));
  d_cpos1_ = static_cast<int32_t*>(alloc_gpu(sizeof(int32_t)));
#endif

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
#if !Q4_IS_HIP
  auto set_max_smem = [](const void* fn) {
    cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
  };
  set_max_smem(reinterpret_cast<const void*>(k_dfl_lmhead_top16_q8_smem<false>));
  set_max_smem(reinterpret_cast<const void*>(k_dfl_lmhead_top16_q8_smem<true>));
  set_max_smem(reinterpret_cast<const void*>(k_dfl_lmhead_top16_lnord_k8_smem<false>));
  set_max_smem(reinterpret_cast<const void*>(k_dfl_lmhead_top16_lnord_k8_smem<true>));
  set_max_smem(reinterpret_cast<const void*>(k_dfl_lmhead_top16_nvfp4_smem));
  set_max_smem(reinterpret_cast<const void*>(k_dfl_gate_up_swiglu_q8_tc_m8<false>));
  set_max_smem(reinterpret_cast<const void*>(k_dfl_gate_up_swiglu_q8_tc_m8<true>));
  set_max_smem(reinterpret_cast<const void*>(k_dfl_lin_q8_tc_m8<1, false>));
  set_max_smem(reinterpret_cast<const void*>(k_dfl_lin_q8_tc_m8<1, true>));
  set_max_smem(reinterpret_cast<const void*>(k_dfl_lin_q8_tc_m8<2, false>));
  set_max_smem(reinterpret_cast<const void*>(k_dfl_lin_q8_tc_m8<2, true>));
  set_max_smem(reinterpret_cast<const void*>(k_dfl_lin_q8_tc_m8<3, false>));
  set_max_smem(reinterpret_cast<const void*>(k_dfl_lin_q8_tc_m8<3, true>));
  set_max_smem(reinterpret_cast<const void*>(k_dfl_attn_part));
#endif
  cuda_chk(cudaStreamSynchronize(nullptr), "Q4DFlash2::init legacy stream sync");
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

void Q4DFlash2::set_int_async(int32_t* d0, int32_t v0, cudaStream_t s) {
  k_set_int<<<1, 1, 0, s>>>(d0, v0);
}

void Q4DFlash2::set_two_ints_async(int32_t* d0, int32_t v0, int32_t* d1, int32_t v1, cudaStream_t s) {
  k_set_two_ints<<<1, 1, 0, s>>>(d0, v0, d1, v1);
}

void Q4DFlash2::set_verify_ids8_pos_async(int32_t* d_ids8, const int32_t ids8[8],
                                          int32_t* d_pos, int32_t pos, cudaStream_t s) {
  Int8Pack pack{};
  for (int i = 0; i < 8; ++i) pack.v[i] = ids8[i];
  k_set_ids8_pos<<<1, 9, 0, s>>>(d_ids8, pack, d_pos, pos);
}

#if defined(YSKN_HIP_RDNA4)
void Q4DFlash2::set_verify_ids16_pos_async(int32_t* d_ids16, const int32_t ids16[16],
                                           int32_t* d_pos, int32_t pos, cudaStream_t s) {
  Int16Pack pack{};
  for (int i = 0; i < 16; ++i) pack.v[i] = ids16[i];
  k_set_ids16_pos<<<1, 17, 0, s>>>(d_ids16, pack, d_pos, pos);
}
#endif

void Q4DFlash2::run_commit_chunk(int row_off, int m, const int32_t* d_cpos, cudaStream_t s) {
  const float* tap_in = d_tap_buf_ + static_cast<size_t>(row_off) * (5 * kH);
  const bool is_bf16 = (fc_.dtype == DT_BF16);
  if (is_bf16) {
    k_dfl_f32_to_bf16_pad8<<<dim3((5 * kH / 4 + 255) / 256, 8), 256, 0, s>>>(tap_in, d_x_bf16_, m, 5 * kH);
  } else {
    k_dfl_quant_x_q8<<<dim3(((5 * kH) / 32 + 3) / 4, m), 128, 0, s>>>(tap_in, d_qx_, d_xs_, 5 * kH);
  }
  launch_dfl_linear_prepped(fc_, m, nullptr, d_x_bf16_, d_qx_, d_xs_, d_yfc_, s);

  // Fused hidden_norm + activation prep for all 5 layers' kv_slice!
  k_dfl_rmsnorm2048_prep<<<8, 256, 0, s>>>(
      d_yfc_, hidden_norm_, cfg_.eps, m, nullptr, d_ctx_h_,
      is_bf16 ? d_x_bf16_ : nullptr, is_bf16 ? nullptr : d_qx_, is_bf16 ? nullptr : d_xs_);

  const float* d_rope_inv = dfl_get_rope_inv(this);
  if (!is_bf16) {
    DflCtxKvArgs kv_args;
    DflCtxKArgs k_args;
    for (int l = 0; l < kLayers; ++l) {
      kv_args.wq[l] = static_cast<const int8_t*>(layers_[l].kv_slice.data);
      kv_args.ws[l] = static_cast<const __half*>(layers_[l].kv_slice.scale);
      kv_args.rv[l] = rv_[l];
      k_args.kn[l] = layers_[l].k_norm;
      k_args.rk[l] = rk_[l];
    }
    k_dfl_ctx_kv_all5_q8_dyn<<<dim3(DFL_KV / 2, kLayers), 64, 0, s>>>(
        kv_args, d_qx_, d_xs_, d_cpos, m, nullptr, d_kv_ctx_);
    k_dfl_ctx_k_norm_rope_all5<<<dim3(m, kNKV, kLayers), kHD, 0, s>>>(
        d_kv_ctx_, k_args, d_rope_inv, d_cpos, m, nullptr, cfg_.eps);
  } else {
    for (int l = 0; l < kLayers; ++l) {
      launch_dfl_linear_prepped(layers_[l].kv_slice, m, nullptr, d_x_bf16_, d_qx_, d_xs_, d_kv_ctx_, s);
      k_dfl_ctx_kv_ring<<<dim3(m, 2 * kNKV), kHD, 0, s>>>(
          d_kv_ctx_, layers_[l].k_norm, d_rope_inv, d_cpos, nullptr, cfg_.eps, rk_[l], rv_[l]);
    }
  }
}

void Q4DFlash2::record_commit_kv_dyn(const int32_t* d_n_commit, const int32_t* d_cpos, cudaStream_t s) {
  const bool is_bf16 = (fc_.dtype == DT_BF16);
  if (is_bf16) {
    k_dfl_f32_to_bf16_pad8_dyn<<<dim3((5 * kH / 4 + 255) / 256, 8), 256, 0, s>>>(d_tap_buf_, d_x_bf16_, d_n_commit, 5 * kH);
  } else {
    k_dfl_quant_x_q8_dyn<<<dim3(((5 * kH) / 32 + 3) / 4, 8), 128, 0, s>>>(d_tap_buf_, d_qx_, d_xs_, 5 * kH, d_n_commit);
  }
  launch_dfl_linear_prepped(fc_, 8, d_n_commit, d_x_bf16_, d_qx_, d_xs_, d_yfc_, s);

  k_dfl_rmsnorm2048_prep<<<8, 256, 0, s>>>(
      d_yfc_, hidden_norm_, cfg_.eps, 8, d_n_commit, d_ctx_h_,
      is_bf16 ? d_x_bf16_ : nullptr, is_bf16 ? nullptr : d_qx_, is_bf16 ? nullptr : d_xs_);

  const float* d_rope_inv = dfl_get_rope_inv(this);
  if (!is_bf16) {
    DflCtxKvArgs kv_args;
    DflCtxKArgs k_args;
    for (int l = 0; l < kLayers; ++l) {
      kv_args.wq[l] = static_cast<const int8_t*>(layers_[l].kv_slice.data);
      kv_args.ws[l] = static_cast<const __half*>(layers_[l].kv_slice.scale);
      kv_args.rv[l] = rv_[l];
      k_args.kn[l] = layers_[l].k_norm;
      k_args.rk[l] = rk_[l];
    }
    k_dfl_ctx_kv_all5_q8_dyn<<<dim3(DFL_KV / 2, kLayers), 64, 0, s>>>(
        kv_args, d_qx_, d_xs_, d_cpos, 8, d_n_commit, d_kv_ctx_);
    k_dfl_ctx_k_norm_rope_all5<<<dim3(8, kNKV, kLayers), kHD, 0, s>>>(
        d_kv_ctx_, k_args, d_rope_inv, d_cpos, 8, d_n_commit, cfg_.eps);
  } else {
    for (int l = 0; l < kLayers; ++l) {
      launch_dfl_linear_prepped(layers_[l].kv_slice, 8, d_n_commit, d_x_bf16_, d_qx_, d_xs_, d_kv_ctx_, s);
      k_dfl_ctx_kv_ring<<<dim3(8, 2 * kNKV), kHD, 0, s>>>(
          d_kv_ctx_, layers_[l].k_norm, d_rope_inv, d_cpos, d_n_commit, cfg_.eps, rk_[l], rv_[l]);
    }
  }
}

#if defined(YSKN_HIP_RDNA4)
void Q4DFlash2::record_commit_kv_dyn16(const int32_t* d_n_commit, const int32_t* d_cpos, cudaStream_t s) {
  const bool is_bf16 = (fc_.dtype == DT_BF16);
  const float* d_rope_inv = dfl_get_rope_inv(this);
  auto record_half = [&](const float* tap_in, const int32_t* d_mc, const int32_t* d_pos_ptr) {
    if (is_bf16) {
      k_dfl_f32_to_bf16_pad8_dyn<<<dim3((5 * kH / 4 + 255) / 256, 8), 256, 0, s>>>(tap_in, d_x_bf16_, d_mc, 5 * kH);
    } else {
      k_dfl_quant_x_q8_dyn<<<dim3(((5 * kH) / 32 + 3) / 4, 8), 128, 0, s>>>(tap_in, d_qx_, d_xs_, 5 * kH, d_mc);
    }
    launch_dfl_linear_prepped(fc_, 8, d_mc, d_x_bf16_, d_qx_, d_xs_, d_yfc_, s);

    k_dfl_rmsnorm2048_prep<<<8, 256, 0, s>>>(
        d_yfc_, hidden_norm_, cfg_.eps, 8, d_mc, d_ctx_h_,
        is_bf16 ? d_x_bf16_ : nullptr, is_bf16 ? nullptr : d_qx_, is_bf16 ? nullptr : d_xs_);

    if (!is_bf16) {
      DflCtxKvArgs kv_args;
      DflCtxKArgs k_args;
      for (int l = 0; l < kLayers; ++l) {
        kv_args.wq[l] = static_cast<const int8_t*>(layers_[l].kv_slice.data);
        kv_args.ws[l] = static_cast<const __half*>(layers_[l].kv_slice.scale);
        kv_args.rv[l] = rv_[l];
        k_args.kn[l] = layers_[l].k_norm;
        k_args.rk[l] = rk_[l];
      }
      k_dfl_ctx_kv_all5_q8_dyn<<<dim3(DFL_KV / 2, kLayers), 64, 0, s>>>(
          kv_args, d_qx_, d_xs_, d_pos_ptr, 8, d_mc, d_kv_ctx_);
      k_dfl_ctx_k_norm_rope_all5<<<dim3(8, kNKV, kLayers), kHD, 0, s>>>(
          d_kv_ctx_, k_args, d_rope_inv, d_pos_ptr, 8, d_mc, cfg_.eps);
    } else {
      for (int l = 0; l < kLayers; ++l) {
        launch_dfl_linear_prepped(layers_[l].kv_slice, 8, d_mc, d_x_bf16_, d_qx_, d_xs_, d_kv_ctx_, s);
        k_dfl_ctx_kv_ring<<<dim3(8, 2 * kNKV), kHD, 0, s>>>(
            d_kv_ctx_, layers_[l].k_norm, d_rope_inv, d_pos_ptr, d_mc, cfg_.eps, rk_[l], rv_[l]);
      }
    }
  };
  k_dfl_split_commit16<<<1, 1, 0, s>>>(d_n_commit, d_cpos, d_n0_, d_n1_, d_cpos1_);
  record_half(d_tap_buf_, d_n0_, d_cpos);
  record_half(d_tap_buf_ + static_cast<size_t>(8) * (5 * kH), d_n1_, d_cpos1_);
}
#endif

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
      run_commit_chunk(0, n_accept, d_cpos_, st_);
      cuda_chk(cudaStreamEndCapture(st_, &g), "commit EndCapture");
      cuda_chk(cudaGraphInstantiate(&ge, g, 0), "commit GraphInstantiate");
      cudaGraphDestroy(g);
    }
    cuda_chk(cudaGraphLaunch(ge, st_), "commit GraphLaunch");
  } else {
    for (int off = 0; off < n_accept; off += 8) {
      const int mc = std::min(8, n_accept - off);
      k_set_int<<<1, 1, 0, st_>>>(d_cpos_, start_pos + off);
      run_commit_chunk(off, mc, d_cpos_, st_);
    }
  }
  kv_pos_ = start_pos + n_accept;
}

void Q4DFlash2::run_backbone_body(const int32_t* d_prev_tok, const int32_t* d_pos) {
  const bool is_bf16 = (layers_[0].akp.dtype == DT_BF16);
  uint16_t* p_bf16 = is_bf16 ? d_x_bf16_ : nullptr;
  int8_t* p_qx = is_bf16 ? nullptr : d_qx_;
  float* p_xs = is_bf16 ? nullptr : d_xs_;
  // Non-overlapping slot 1 of d_qx_/d_xs_ (5 slots allocated!) for fused kp+gconv_in_prep output!
  int8_t* qx_s1 = d_qx_ + static_cast<size_t>(kBlockSize) * kH;
  float* xs_s1 = d_xs_ + static_cast<size_t>(kBlockSize) * (kH >> 5);

  // 1. Fused Block ID + Embed + Layer-0 input_layernorm + Activation Prep!
  k_dfl_embed_ln0_prep<<<kBlockSize, 256, 0, st_>>>(
      embed_, d_prev_tok, cfg_.mask_token_id, layers_[0].ln1, cfg_.eps,
      d_h_, d_x1_, p_bf16, p_qx, p_xs);

  // 2. 5 Fused Transformer Layers (PDL-overlapped Q8 TC on sm_80+; direct __dp4a on V100 sm_70 & AMD HIP!)
  const bool use_pdl_bb = dfl_pdl_enabled(8);
  const bool use_tc_q8 = q4_runtime_has_sm80(k_dfl_lin_q8_tc_m8<1, false>);
  const float* d_rope_inv = dfl_get_rope_inv(this);
  for (int l = 0; l < kLayers; ++l) {
    const auto& lw = layers_[l];
    // Attention Conv prepare -> directly preps QKV input!
    if (is_bf16) {
      launch_dfl_linear_prepped(lw.akp, kBlockSize, nullptr, d_x_bf16_, d_qx_, d_xs_, d_dyn_, st_);
      k_dfl_gconv_in_prep<<<dim3(kH / 256, kBlockSize), 256, 0, st_>>>(
          d_x1_, d_dyn_, lw.abase, p_bf16, p_qx, p_xs);
      launch_dfl_linear_prepped(lw.qkv, kBlockSize, nullptr, d_x_bf16_, d_qx_, d_xs_, d_qkv_, st_);
    } else if (!use_tc_q8) {
      k_dfl_kp_gconv_in_prep_q8<false><<<kH / 32, 256, 0, st_>>>(
          static_cast<const int8_t*>(lw.akp.data), static_cast<const __half*>(lw.akp.scale),
          d_qx_, d_xs_, d_x1_, lw.abase, d_dyn_, qx_s1, xs_s1);
      k_dfl_lin_q8_k2048_m8<<<(DFL_QKV + 1) / 2, 64, 0, st_>>>(
          static_cast<const int8_t*>(lw.qkv.data), static_cast<const __half*>(lw.qkv.scale),
          qx_s1, xs_s1, d_qkv_, DFL_QKV);
    } else if (use_pdl_bb) {
      dfl_launch_pdl<8>(dim3(kH / 32), dim3(256), 0, st_, k_dfl_kp_gconv_in_prep_q8<true>,
                       static_cast<const int8_t*>(lw.akp.data), static_cast<const __half*>(lw.akp.scale),
                       d_qx_, d_xs_, d_x1_, lw.abase, d_dyn_, qx_s1, xs_s1);
      dfl_launch_pdl<8>(dim3(DFL_QKV / 16, 1), dim3(128), 0, st_, k_dfl_lin_q8_tc_m8<1, true>,
                       static_cast<const int8_t*>(lw.qkv.data), static_cast<const __half*>(lw.qkv.scale),
                       qx_s1, xs_s1, d_qkv_, DFL_QKV, kH);
    } else {
      k_dfl_kp_gconv_in_prep_q8<false><<<kH / 32, 256, 0, st_>>>(
          static_cast<const int8_t*>(lw.akp.data), static_cast<const __half*>(lw.akp.scale),
          d_qx_, d_xs_, d_x1_, lw.abase, d_dyn_, qx_s1, xs_s1);
#if defined(YSKN_HIP_RDNA4)
      k_dfl_lin_q8_tc_m8<1, false><<<dim3(DFL_QKV / 8, 1), 256, 0, st_>>>(
          static_cast<const int8_t*>(lw.qkv.data), static_cast<const __half*>(lw.qkv.scale),
          qx_s1, xs_s1, d_qkv_, DFL_QKV, kH);
#else
      k_dfl_lin_q8_tc_m8<1, false><<<dim3(DFL_QKV / 16, 1), 128, 0, st_>>>(
          static_cast<const int8_t*>(lw.qkv.data), static_cast<const __half*>(lw.qkv.scale),
          qx_s1, xs_s1, d_qkv_, DFL_QKV, kH);
#endif
    }
    k_dfl_qkv_norm_rope<<<dim3(kBlockSize, kNH + 2 * kNKV), kHD, 0, st_>>>(
        d_qkv_, lw.q_norm, lw.k_norm, d_rope_inv, d_pos, cfg_.eps, d_q_, d_kblk_, d_vblk_);

    // 2-Pass Split-K Sliding-Window Causal GQA + Fused Combine-and-Prep for o_proj!
    k_dfl_attn_part<<<dim3(kNKV, DFL_DSPLIT, 2), 256, 0, st_>>>(
        d_q_, d_kblk_, d_vblk_, rk_[l], rv_[l], d_pos, cfg_.is_causal ? 1 : 0, d_apart_);
    k_dfl_attn_comb_prep<<<dim3(kNH, kBlockSize), kHD, 0, st_>>>(d_apart_, d_pos, p_bf16, p_qx, p_xs);

    // O Proj + Fused(splitK_sum + gconv_out_res + post_attention_layernorm + prep for mkp)!
    if (is_bf16) {
      launch_dfl_linear_prepped(lw.o, kBlockSize, nullptr, d_x_bf16_, d_qx_, d_xs_, d_proj_out_, st_);
      k_dfl_gconv_res_rmsnorm_prep<false><<<kBlockSize, 256, 0, st_>>>(
          d_proj_out_, 1, d_dyn_, lw.abase, d_h_, lw.ln2, cfg_.eps, 0,
          d_x1_, p_bf16, p_qx, p_xs);
    } else if (!use_tc_q8) {
      k_dfl_lin_q8_k2048_m8<<<(kH + 1) / 2, 64, 0, st_>>>(
          static_cast<const int8_t*>(lw.o.data), static_cast<const __half*>(lw.o.scale),
          d_qx_, d_xs_, d_proj_out_, kH);
      k_dfl_gconv_res_rmsnorm_prep<false><<<kBlockSize, 256, 0, st_>>>(
          d_proj_out_, 1, d_dyn_, lw.abase, d_h_, lw.ln2, cfg_.eps, 0,
          d_x1_, p_bf16, p_qx, p_xs);
    } else if (use_pdl_bb) {
      dfl_launch_pdl<8>(dim3(kH / 16, 2), dim3(128), 0, st_, k_dfl_lin_q8_tc_m8<2, true>,
                       static_cast<const int8_t*>(lw.o.data), static_cast<const __half*>(lw.o.scale),
                       d_qx_, d_xs_, d_act_, kH, kH);
      dfl_launch_pdl<8>(dim3(kBlockSize), dim3(256), 0, st_, k_dfl_gconv_res_rmsnorm_prep<true>,
                       d_act_, 2, d_dyn_, lw.abase, d_h_, lw.ln2, cfg_.eps, 0,
                       d_x1_, p_bf16, p_qx, p_xs);
    } else {
      // Split-K=2 -> 256 CTAs (100% SM saturation!) writes 2 partials into d_act_, summed in gconv epilogue!
#if defined(YSKN_HIP_RDNA4)
      k_dfl_lin_q8_tc_m8<2, false><<<dim3(kH / 8, 2), 256, 0, st_>>>(
          static_cast<const int8_t*>(lw.o.data), static_cast<const __half*>(lw.o.scale),
          d_qx_, d_xs_, d_act_, kH, kH);
#else
      k_dfl_lin_q8_tc_m8<2, false><<<dim3(kH / 16, 2), 128, 0, st_>>>(
          static_cast<const int8_t*>(lw.o.data), static_cast<const __half*>(lw.o.scale),
          d_qx_, d_xs_, d_act_, kH, kH);
#endif
      k_dfl_gconv_res_rmsnorm_prep<false><<<kBlockSize, 256, 0, st_>>>(
          d_act_, 2, d_dyn_, lw.abase, d_h_, lw.ln2, cfg_.eps, 0,
          d_x1_, p_bf16, p_qx, p_xs);
    }

    // MLP Conv prepare -> directly preps gate_up input!
    uint16_t* act_bf16 = d_x_bf16_ + static_cast<size_t>(kBlockSize) * kH;
    int8_t* act_qx = qx_s1;
    float* act_xs = xs_s1;
    if (is_bf16) {
      launch_dfl_linear_prepped(lw.mkp, kBlockSize, nullptr, d_x_bf16_, d_qx_, d_xs_, d_dyn_, st_);
      k_dfl_gconv_in_prep<<<dim3(kH / 256, kBlockSize), 256, 0, st_>>>(
          d_x1_, d_dyn_, lw.mbase, p_bf16, p_qx, p_xs);
      const int n16 = (2 * kI + 15) / 16;
      k_dfl_gate_up_swiglu_mma_bf16<<<(n16 + 1) / 2, 256, 0, st_>>>(
          static_cast<const uint16_t*>(lw.gate_up.data), d_x_bf16_, act_bf16, kI, kH);
      launch_dfl_linear_prepped(lw.down, kBlockSize, nullptr, act_bf16, act_qx, act_xs, d_proj_out_, st_);
      if (l + 1 < kLayers) {
        k_dfl_gconv_res_rmsnorm_prep<false><<<kBlockSize, 256, 0, st_>>>(
            d_proj_out_, 1, d_dyn_, lw.mbase, d_h_, layers_[l + 1].ln1, cfg_.eps, 0,
            d_x1_, p_bf16, p_qx, p_xs);
      } else {
        k_dfl_gconv_res_rmsnorm_prep<false><<<kBlockSize, 256, 0, st_>>>(
            d_proj_out_, 1, d_dyn_, lw.mbase, d_h_, final_norm_, cfg_.eps, 1,
            d_hf_, d_x_bf16_, d_qx_, d_xs_);
      }
    } else if (!use_tc_q8) {
      k_dfl_kp_gconv_in_prep_q8<false><<<kH / 32, 256, 0, st_>>>(
          static_cast<const int8_t*>(lw.mkp.data), static_cast<const __half*>(lw.mkp.scale),
          d_qx_, d_xs_, d_x1_, lw.mbase, d_dyn_, qx_s1, xs_s1);
      k_dfl_gate_up_swiglu_q8_dp4a_m8<<<(kI + 3) / 4, 256, 0, st_>>>(
          static_cast<const int8_t*>(lw.gate_up.data), static_cast<const __half*>(lw.gate_up.scale),
          qx_s1, xs_s1, d_act_, kI);
      k_dfl_quant_x_q8<false><<<dim3(((kI / 32) + 3) / 4, kBlockSize), 128, 0, st_>>>(
          d_act_, act_qx, act_xs, kI);
      k_dfl_down_q8_k6144_m8<<<kH, 96, 0, st_>>>(
          static_cast<const int8_t*>(lw.down.data), static_cast<const __half*>(lw.down.scale),
          act_qx, act_xs, d_proj_out_, kH);
      if (l + 1 < kLayers) {
        k_dfl_gconv_res_rmsnorm_prep<false><<<kBlockSize, 256, 0, st_>>>(
            d_proj_out_, 1, d_dyn_, lw.mbase, d_h_, layers_[l + 1].ln1, cfg_.eps, 0,
            d_x1_, p_bf16, p_qx, p_xs);
      } else {
        k_dfl_gconv_res_rmsnorm_prep<false><<<kBlockSize, 256, 0, st_>>>(
            d_proj_out_, 1, d_dyn_, lw.mbase, d_h_, final_norm_, cfg_.eps, 1,
            d_hf_, d_x_bf16_, d_qx_, d_xs_);
      }
    } else if (use_pdl_bb) {
      dfl_launch_pdl<8>(dim3(kH / 32), dim3(256), 0, st_, k_dfl_kp_gconv_in_prep_q8<true>,
                       static_cast<const int8_t*>(lw.mkp.data), static_cast<const __half*>(lw.mkp.scale),
                       d_qx_, d_xs_, d_x1_, lw.mbase, d_dyn_, qx_s1, xs_s1);
      dfl_launch_pdl<8>(dim3(kI / 8), dim3(128), 0, st_, k_dfl_gate_up_swiglu_q8_tc_m8<true>,
                       static_cast<const int8_t*>(lw.gate_up.data), static_cast<const __half*>(lw.gate_up.scale),
                       qx_s1, xs_s1, d_act_, kI);
      dfl_launch_pdl<8>(dim3(((kI / 32) + 3) / 4, kBlockSize), dim3(128), 0, st_, k_dfl_quant_x_q8<true>,
                       d_act_, act_qx, act_xs, kI);
      dfl_launch_pdl<8>(dim3(kH / 16, 3), dim3(128), 0, st_, k_dfl_lin_q8_tc_m8<3, true>,
                       static_cast<const int8_t*>(lw.down.data), static_cast<const __half*>(lw.down.scale),
                       act_qx, act_xs, d_act_, kH, kI);
      if (l + 1 < kLayers) {
        dfl_launch_pdl<8>(dim3(kBlockSize), dim3(256), 0, st_, k_dfl_gconv_res_rmsnorm_prep<true>,
                         d_act_, 3, d_dyn_, lw.mbase, d_h_, layers_[l + 1].ln1, cfg_.eps, 0,
                         d_x1_, p_bf16, p_qx, p_xs);
      } else {
        dfl_launch_pdl<8>(dim3(kBlockSize), dim3(256), 0, st_, k_dfl_gconv_res_rmsnorm_prep<true>,
                         d_act_, 3, d_dyn_, lw.mbase, d_h_, final_norm_, cfg_.eps, 1,
                         d_hf_, d_x_bf16_, d_qx_, d_xs_);
      }
    } else {
      k_dfl_kp_gconv_in_prep_q8<false><<<kH / 32, 256, 0, st_>>>(
          static_cast<const int8_t*>(lw.mkp.data), static_cast<const __half*>(lw.mkp.scale),
          d_qx_, d_xs_, d_x1_, lw.mbase, d_dyn_, qx_s1, xs_s1);
      // 768-CTA 256B-LDG.128 INT8 Tensor Core gate_up + SiLU*mul!
#if defined(YSKN_HIP_RDNA4)
      k_dfl_gate_up_swiglu_q8_tc_m8<false><<<kI / 8, 256, 0, st_>>>(
          static_cast<const int8_t*>(lw.gate_up.data), static_cast<const __half*>(lw.gate_up.scale),
          qx_s1, xs_s1, d_act_, kI);
#else
      k_dfl_gate_up_swiglu_q8_tc_m8<false><<<kI / 8, 128, 0, st_>>>(
          static_cast<const int8_t*>(lw.gate_up.data), static_cast<const __half*>(lw.gate_up.scale),
          qx_s1, xs_s1, d_act_, kI);
#endif
      k_dfl_quant_x_q8<false><<<dim3(((kI / 32) + 3) / 4, kBlockSize), 128, 0, st_>>>(
          d_act_, act_qx, act_xs, kI);
      // 384-CTA Split-K=3 INT8 Tensor Core down_proj -> 3 partials in d_act_, summed in gconv epilogue!
#if defined(YSKN_HIP_RDNA4)
      k_dfl_lin_q8_tc_m8<3, false><<<dim3(kH / 8, 3), 256, 0, st_>>>(
          static_cast<const int8_t*>(lw.down.data), static_cast<const __half*>(lw.down.scale),
          act_qx, act_xs, d_act_, kH, kI);
#else
      k_dfl_lin_q8_tc_m8<3, false><<<dim3(kH / 16, 3), 128, 0, st_>>>(
          static_cast<const int8_t*>(lw.down.data), static_cast<const __half*>(lw.down.scale),
          act_qx, act_xs, d_act_, kH, kI);
#endif
      if (l + 1 < kLayers) {
        k_dfl_gconv_res_rmsnorm_prep<false><<<kBlockSize, 256, 0, st_>>>(
            d_act_, 3, d_dyn_, lw.mbase, d_h_, layers_[l + 1].ln1, cfg_.eps, 0,
            d_x1_, p_bf16, p_qx, p_xs);
      } else {
        k_dfl_gconv_res_rmsnorm_prep<false><<<kBlockSize, 256, 0, st_>>>(
            d_act_, 3, d_dyn_, lw.mbase, d_h_, final_norm_, cfg_.eps, 1,
            d_hf_, d_x_bf16_, d_qx_, d_xs_);
      }
    }
  }
}

void Q4DFlash2::run_head_select_body(const DFlashWeight& lm_head, const int32_t* d_prev_tok,
                                     int32_t* d_out_toks) {
  // Both d_x_bf16_[0..7] and d_qx_/d_xs_[0..6] are ALREADY prepped by Layer 4's fused epilogue!
  const bool pdl_head = dfl_pdl_enabled(32);
  bool screen_merged = false;
  if (lm_head.dtype == DT_BF16) {
    k_dfl_lmhead_top16_mma_bf16<<<kLmHeadGroups, 256, 0, st_>>>(
        static_cast<const uint16_t*>(lm_head.data), d_x_bf16_, lm_head.rows,
        cfg_.output_multiplier, d_part_val_, d_part_id_);
  } else if (lm_head.dtype == DT_Q8_32) {
#if defined(YSKN_HIP_RDNA4)
    if (head_screen_ && head_screen_->ready() && lm_head.rows == head_screen_->V && lm_head.cols == 2048) {
      Q4Q8WeightView wv{static_cast<const int8_t*>(lm_head.data),
                        static_cast<const __half*>(lm_head.scale),
                        lm_head.rows, lm_head.cols};
      cuda_chk(q4_dfl_lm_head_top16_q8_screen_hip(
                   *head_screen_, wv, d_hf_, d_qx_, d_xs_, cfg_.output_multiplier,
                   d_part_val_, d_part_id_, d_top_vals_, d_top_ids_, st_),
               "dfl_lmhead_q8_screen");
      screen_merged = true;
    } else
#endif
    if (pdl_head) {
      dfl_launch_pdl<32>(dim3(kLmHeadGroups), dim3(128), 0, st_, k_dfl_lmhead_top16_q8_smem<true>,
                        static_cast<const int8_t*>(lm_head.data), static_cast<const __half*>(lm_head.scale),
                        d_qx_, d_xs_, lm_head.rows, cfg_.output_multiplier, d_part_val_, d_part_id_);
    } else {
      k_dfl_lmhead_top16_q8_smem<false><<<kLmHeadGroups, 128, 0, st_>>>(
          static_cast<const int8_t*>(lm_head.data), static_cast<const __half*>(lm_head.scale),
          d_qx_, d_xs_, lm_head.rows, cfg_.output_multiplier, d_part_val_, d_part_id_);
    }
  } else if (lm_head.dtype == DT_NVFP4) {
    k_dfl_lmhead_top16_nvfp4_smem<<<kLmHeadGroups, 256, 0, st_>>>(
        static_cast<const uint8_t*>(lm_head.data), static_cast<const uint8_t*>(lm_head.scale),
        lm_head.outer, d_hf_, lm_head.rows, cfg_.output_multiplier, d_part_val_, d_part_id_);
  } else if (lm_head.dtype == DT_LNORD_K8) {
    q4_dense_lnord_rot_in(d_hf_, lm_head.sg_in, d_qx_, d_xs_, kNumDraft, kH, pdl_head, st_);
    if (pdl_head) {
      dfl_launch_pdl<32>(dim3(kLmHeadGroups), dim3(128), 0, st_, k_dfl_lmhead_top16_lnord_k8_smem<true>,
                        static_cast<const uint4*>(lm_head.data), lm_head.lut8,
                        static_cast<const float*>(lm_head.scale), d_qx_, d_xs_, lm_head.rows,
                        cfg_.output_multiplier, d_part_val_, d_part_id_);
    } else {
      k_dfl_lmhead_top16_lnord_k8_smem<false><<<kLmHeadGroups, 128, 0, st_>>>(
          static_cast<const uint4*>(lm_head.data), lm_head.lut8,
          static_cast<const float*>(lm_head.scale), d_qx_, d_xs_, lm_head.rows,
          cfg_.output_multiplier, d_part_val_, d_part_id_);
    }
  } else {
    throw std::runtime_error("Q4DFlash2: unsupported lm_head dtype");
  }
  if (!screen_merged) {
    if (pdl_head && (lm_head.dtype == DT_Q8_32 || lm_head.dtype == DT_LNORD_K8)) {
      dfl_launch_pdl<32>(dim3(kNumDraft), dim3(256), 0, st_, k_dfl_top16_merge<true>,
                        d_part_val_, d_part_id_, d_top_vals_, d_top_ids_);
    } else {
      k_dfl_top16_merge<false><<<kNumDraft, 256, 0, st_>>>(d_part_val_, d_part_id_, d_top_vals_, d_top_ids_);
    }
  }

  // sel.hp ([256, 2048] BF16) uses d_x_bf16_ ALREADY ready from Layer 4's fused epilogue!
  k_dfl_mma_bf16<8><<<kSelRank / 16, 256, 0, st_>>>(sel_hp_, d_x_bf16_, d_hp_, kNumDraft, kSelRank, kH);
  k_dfl_sel_walk<<<1, 32 * kSelTopK, 0, st_>>>(
      d_hp_, d_top_vals_, d_top_ids_, sel_pred_, sel_succ_,
      d_prev_tok, d_sel_scores_, d_out_toks, cfg_.vocab);
}

void Q4DFlash2::draft_backbone_async(int32_t prev_tok, int pos, bool use_graph) {
  k_set_two_ints<<<1, 1, 0, st_>>>(d_prev_tok_, prev_tok, d_pos_, pos);
  if (!use_graph) {
    run_backbone_body(d_prev_tok_, d_pos_);
    return;
  }
  if (!backbone_graph_) {
    cudaGraph_t g = nullptr;
    cuda_chk(cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal), "backbone BeginCapture");
    run_backbone_body(d_prev_tok_, d_pos_);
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
    run_backbone_body(d_prev_tok, d_pos);
    run_head_select_body(d_lm_head, d_prev_tok, d_out_toks_7);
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
#if defined(YSKN_HIP_RDNA4)
    cuda_chk(cudaStreamBeginCapture(st_, cudaStreamCaptureModeRelaxed), "draft BeginCapture");
#else
    cuda_chk(cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal), "draft BeginCapture");
#endif
    run_backbone_body(d_prev_tok, d_pos);
    run_head_select_body(d_lm_head, d_prev_tok, d_out_toks_7);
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
