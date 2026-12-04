// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
// ============================================================================
// gpu_compat.hpp — Clean-Room Portable Wave32 CUDA / AMD ROCm HIP Abstraction
//
// Targets:
//   - NVIDIA CUDA: Volta (sm_70), Ampere (sm_86), Ada (sm_89), Blackwell (sm_120)
//   - AMD ROCm HIP (Wave32): RDNA 3 (gfx1100 / RX 7900 XTX), RDNA 4 (gfx1201 / RX 9070 XT)
//
// Unifies:
//   1. Runtime API (malloc, memcpy, stream, event, P2P, device properties)
//   2. Wave32 warp shuffles & ballots (warpSize == 32 on CUDA & RDNA 3/4)
//   3. Hardware 4x INT8 dot product (__dp4a <-> v_dot4_i32_i8)
//   4. Native FP16x2 arithmetic & portable RNE BF16 conversion
//   5. Hardware 16x16x16 FP16->FP32 Matrix Core (nvcuda::wmma <-> v_wmma_f32_16x16x16_f16)
// ============================================================================
#pragma once

#include <cstdint>
#include <cstring>

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  #define YSKN_HIP 1
  #include <hip/hip_runtime.h>
  #include <hip/hip_fp16.h>
#else
  #define YSKN_HIP 0
  #include <cuda_runtime.h>
  #include <cuda_fp16.h>
  #include <mma.h>
#endif

namespace yskn_gpu {

// ----------------------------------------------------------------------------
// 1. Unified Host/Runtime API types & helpers
// ----------------------------------------------------------------------------
#if YSKN_HIP
using Stream_t = hipStream_t;
using Event_t  = hipEvent_t;
using Error_t  = hipError_t;
constexpr Error_t kSuccess = hipSuccess;

inline Error_t gpu_get_device_count(int* n) { return hipGetDeviceCount(n); }
inline Error_t gpu_set_device(int dev) { return hipSetDevice(dev); }
inline Error_t gpu_get_device(int* dev) { return hipGetDevice(dev); }
inline Error_t gpu_malloc(void** p, size_t n) { return hipMalloc(p, n); }
inline Error_t gpu_free(void* p) { return hipFree(p); }
inline Error_t gpu_memset_async(void* p, int v, size_t n, Stream_t s) { return hipMemsetAsync(p, v, n, s); }
inline Error_t gpu_memcpy_h2d_async(void* d, const void* s, size_t n, Stream_t st) { return hipMemcpyAsync(d, s, n, hipMemcpyHostToDevice, st); }
inline Error_t gpu_memcpy_d2h_async(void* d, const void* s, size_t n, Stream_t st) { return hipMemcpyAsync(d, s, n, hipMemcpyDeviceToHost, st); }
inline Error_t gpu_memcpy_d2d_async(void* d, const void* s, size_t n, Stream_t st) { return hipMemcpyAsync(d, s, n, hipMemcpyDeviceToDevice, st); }
inline Error_t gpu_memcpy_peer_async(void* d, int dd, const void* s, int sd, size_t n, Stream_t st) { return hipMemcpyPeerAsync(d, dd, s, sd, n, st); }
inline Error_t gpu_stream_sync(Stream_t st) { return hipStreamSynchronize(st); }
inline Error_t gpu_device_sync() { return hipDeviceSynchronize(); }
inline Error_t gpu_can_access_peer(int* ok, int a, int b) { return hipDeviceCanAccessPeer(ok, a, b); }
inline Error_t gpu_enable_peer(int peer) { return hipDeviceEnablePeerAccess(peer, 0); }
inline Error_t gpu_event_record(Event_t e, Stream_t st) { return hipEventRecord(e, st); }
inline Error_t gpu_stream_wait_event(Stream_t st, Event_t e) { return hipStreamWaitEvent(st, e, 0); }
inline const char* gpu_err_str(Error_t e) { return hipGetErrorString(e); }
#else
using Stream_t = cudaStream_t;
using Event_t  = cudaEvent_t;
using Error_t  = cudaError_t;
constexpr Error_t kSuccess = cudaSuccess;

inline Error_t gpu_get_device_count(int* n) { return cudaGetDeviceCount(n); }
inline Error_t gpu_set_device(int dev) { return cudaSetDevice(dev); }
inline Error_t gpu_get_device(int* dev) { return cudaGetDevice(dev); }
inline Error_t gpu_malloc(void** p, size_t n) { return cudaMalloc(p, n); }
inline Error_t gpu_free(void* p) { return cudaFree(p); }
inline Error_t gpu_memset_async(void* p, int v, size_t n, Stream_t s) { return cudaMemsetAsync(p, v, n, s); }
inline Error_t gpu_memcpy_h2d_async(void* d, const void* s, size_t n, Stream_t st) { return cudaMemcpyAsync(d, s, n, cudaMemcpyHostToDevice, st); }
inline Error_t gpu_memcpy_d2h_async(void* d, const void* s, size_t n, Stream_t st) { return cudaMemcpyAsync(d, s, n, cudaMemcpyDeviceToHost, st); }
inline Error_t gpu_memcpy_d2d_async(void* d, const void* s, size_t n, Stream_t st) { return cudaMemcpyAsync(d, s, n, cudaMemcpyDeviceToDevice, st); }
inline Error_t gpu_memcpy_peer_async(void* d, int dd, const void* s, int sd, size_t n, Stream_t st) { return cudaMemcpyPeerAsync(d, dd, s, sd, n, st); }
inline Error_t gpu_stream_sync(Stream_t st) { return cudaStreamSynchronize(st); }
inline Error_t gpu_device_sync() { return cudaDeviceSynchronize(); }
inline Error_t gpu_can_access_peer(int* ok, int a, int b) { return cudaDeviceCanAccessPeer(ok, a, b); }
inline Error_t gpu_enable_peer(int peer) { return cudaDeviceEnablePeerAccess(peer, 0); }
inline Error_t gpu_event_record(Event_t e, Stream_t st) { return cudaEventRecord(e, st); }
inline Error_t gpu_stream_wait_event(Stream_t st, Event_t e) { return cudaStreamWaitEvent(st, e, 0); }
inline const char* gpu_err_str(Error_t e) { return cudaGetErrorString(e); }
#endif

// ----------------------------------------------------------------------------
// 2. Wave32 Device Intrinsics (CUDA Warp32 <-> AMD RDNA 3/4 Wave32)
// ----------------------------------------------------------------------------
#if YSKN_HIP
  #define YSKN_LDG(ptr) (*(ptr))
  #define YSKN_SYNCWARP() __builtin_amdgcn_wave_barrier()

  template <typename T>
  __device__ __forceinline__ T yskn_shfl_xor(T v, int mask) {
    return __shfl_xor(v, mask, 32);
  }
  template <typename T>
  __device__ __forceinline__ T yskn_shfl(T v, int src_lane) {
    return __shfl(v, src_lane, 32);
  }
  __device__ __forceinline__ int yskn_any(int pred) {
    return __any(pred);
  }
  __device__ __forceinline__ float yskn_fadd_rn(float a, float b) { return a + b; }
  __device__ __forceinline__ float yskn_fmul_rn(float a, float b) { return a * b; }
  __device__ __forceinline__ float yskn_fdiv_rn(float a, float b) { return a / b; }
  __device__ __forceinline__ int yskn_f2i_rn(float a) { return __float2int_rn(a); }
  __device__ __forceinline__ float yskn_ll2f_rn(long long a) { return static_cast<float>(a); }

  __device__ __forceinline__ unsigned yskn_funnelshift_r(unsigned lo, unsigned hi, unsigned sh) {
    return (lo >> sh) | (hi << (32u - sh));
  }

  // Native AMD RDNA 3/4 INT8x4 signed dot-product (`v_dot4_i32_iu8` / `v_dot4_i32_i8`)!
  __device__ __forceinline__ int yskn_dp4a(int a, int b, int c) {
  #if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
      defined(__gfx1150__) || defined(__gfx1151__) || \
      defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
  #elif defined(__gfx906__) || defined(__gfx908__) || defined(__gfx90a__) || defined(__gfx942__)
    return __builtin_amdgcn_sdot4(a, b, c, false);
  #else
    int s = c;
    s += static_cast<int>(static_cast<signed char>(a & 0xFF)) * static_cast<int>(static_cast<signed char>(b & 0xFF));
    s += static_cast<int>(static_cast<signed char>((a >> 8) & 0xFF)) * static_cast<int>(static_cast<signed char>((b >> 8) & 0xFF));
    s += static_cast<int>(static_cast<signed char>((a >> 16) & 0xFF)) * static_cast<int>(static_cast<signed char>((b >> 16) & 0xFF));
    s += static_cast<int>(static_cast<signed char>((a >> 24) & 0xFF)) * static_cast<int>(static_cast<signed char>((b >> 24) & 0xFF));
    return s;
  #endif
  }

  __device__ __forceinline__ void yskn_i8x4_to_h2x2(unsigned packed, __half2& lo, __half2& hi) {
    const float f0 = static_cast<float>(static_cast<int>(static_cast<signed char>(packed & 0xFFu)));
    const float f1 = static_cast<float>(static_cast<int>(static_cast<signed char>((packed >> 8) & 0xFFu)));
    const float f2 = static_cast<float>(static_cast<int>(static_cast<signed char>((packed >> 16) & 0xFFu)));
    const float f3 = static_cast<float>(static_cast<int>(static_cast<signed char>((packed >> 24) & 0xFFu)));
    lo = __floats2half2_rn(f0, f1);
    hi = __floats2half2_rn(f2, f3);
  }

#else // CUDA
  #define YSKN_LDG(ptr) __ldg(ptr)
  #define YSKN_SYNCWARP() __syncwarp()

  template <typename T>
  __device__ __forceinline__ T yskn_shfl_xor(T v, int mask) {
    return __shfl_xor_sync(0xffffffffu, v, mask);
  }
  template <typename T>
  __device__ __forceinline__ T yskn_shfl(T v, int src_lane) {
    return __shfl_sync(0xffffffffu, v, src_lane);
  }
  __device__ __forceinline__ int yskn_any(int pred) {
    return __any_sync(0xffffffffu, pred);
  }
  __device__ __forceinline__ float yskn_fadd_rn(float a, float b) { return __fadd_rn(a, b); }
  __device__ __forceinline__ float yskn_fmul_rn(float a, float b) { return __fmul_rn(a, b); }
  __device__ __forceinline__ float yskn_fdiv_rn(float a, float b) { return __fdiv_rn(a, b); }
  __device__ __forceinline__ int yskn_f2i_rn(float a) { return __float2int_rn(a); }
  __device__ __forceinline__ float yskn_ll2f_rn(long long a) { return __ll2float_rn(a); }

  __device__ __forceinline__ unsigned yskn_funnelshift_r(unsigned lo, unsigned hi, unsigned sh) {
    return __funnelshift_r(lo, hi, sh);
  }

  __device__ __forceinline__ int yskn_dp4a(int a, int b, int c) {
    return __dp4a(a, b, c);
  }

  __device__ __forceinline__ void yskn_i8x4_to_h2x2(unsigned packed, __half2& lo, __half2& hi) {
    const unsigned x = packed ^ 0x80808080u;
    const unsigned p0 = __byte_perm(x, 0x64006400u, 0x7150u);
    const unsigned p1 = __byte_perm(x, 0x64006400u, 0x7352u);
    const unsigned bias_u = 0xE480E480u;
    __half2 h0, h1, hb;
    memcpy(&h0, &p0, 4);
    memcpy(&h1, &p1, 4);
    memcpy(&hb, &bias_u, 4);
    lo = __hadd2(h0, hb);
    hi = __hadd2(h1, hb);
  }
#endif

// Portable exact RNE float32 -> BF16 uint16 (identical on sm_70, sm_120, gfx1100, gfx1201!)
__device__ __forceinline__ uint16_t yskn_f2bf_rne(float f) {
  const uint32_t u = __float_as_uint(f);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
  return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ float yskn_bf2f(uint16_t u) {
  return __uint_as_float(static_cast<uint32_t>(u) << 16);
}

__device__ __forceinline__ float yskn_rbf(float f) {
  return yskn_bf2f(yskn_f2bf_rne(f));
}

__device__ __forceinline__ __half2 yskn_bf2_to_h2(unsigned bf2) {
  float lo = __uint_as_float(bf2 << 16);
  float hi = __uint_as_float(bf2 & 0xFFFF0000u);
  lo = fminf(fmaxf(lo, -65504.0f), 65504.0f);
  hi = fminf(fmaxf(hi, -65504.0f), 65504.0f);
  return __floats2half2_rn(lo, hi);
}

// ----------------------------------------------------------------------------
// 3. Portable 16x16x16 FP16->FP32 Wave32 Matrix Core (WMMA)
//    Computes C[16x16] += A[16x16, row-major] * B^T[16x16, row-major]
//    (i.e. B stored as [16 cols x 16 K] = col-major 16x16) OR A * B (row-major).
//
//    - RDNA 3 (gfx1100): __builtin_amdgcn_wmma_f32_16x16x16_f16_w32
//    - RDNA 4 (gfx1201): __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12
//    - NVIDIA CUDA:      nvcuda::wmma::mma_sync (sm_70 HMMA.884 & sm_120 HMMA.1688)
// ----------------------------------------------------------------------------
struct WmmaAcc16x16 {
#if YSKN_HIP
  using float8_t = float __attribute__((ext_vector_type(8)));
  using half16_t = _Float16 __attribute__((ext_vector_type(16)));
  using half8_t  = _Float16 __attribute__((ext_vector_type(8)));
  float8_t c;

  __device__ __forceinline__ void zero() {
    c = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  }

  // A: row-major [16 x K] with stride ldA; B_t: col-major [16(N) x K] with stride ldB (i.e. B_t[n*ldB + k])
  __device__ __forceinline__ void mma_row_col(const __half* A, int ldA, const __half* B_t, int ldB) {
    const int lane = threadIdx.x & 31;
    const int rc   = lane & 15;
  #if defined(__gfx1200__) || defined(__gfx1201__)
    // Verified via AMD matrix_calculator.py (rdna4 v_wmma_f32_16x16x16_f16 w32):
    // Lanes 0..15 hold k=0..3 (idx 0..3) and k=8..11 (idx 4..7);
    // Lanes 16..31 hold k=4..7 (idx 0..3) and k=12..15 (idx 4..7).
    const int kb = (lane >> 4) * 4;
    half8_t af, bf;
    const _Float16* const pa = reinterpret_cast<const _Float16*>(A + rc * ldA);
    const _Float16* const pb = reinterpret_cast<const _Float16*>(B_t + rc * ldB);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      af[k]     = pa[kb + k];
      af[k + 4] = pa[kb + 8 + k];
      bf[k]     = pb[kb + k];
      bf[k + 4] = pb[kb + 8 + k];
    }
    c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af, bf, c);
  #elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
        defined(__gfx1150__) || defined(__gfx1151__)
    half16_t af, bf;
    const _Float16* const pa = reinterpret_cast<const _Float16*>(A + rc * ldA);
    const _Float16* const pb = reinterpret_cast<const _Float16*>(B_t + rc * ldB);
    #pragma unroll
    for (int k = 0; k < 16; ++k) { af[k] = pa[k]; bf[k] = pb[k]; }
    c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, c);
  #else
    // Generic fallback for non-WMMA targets
    const int half_w = lane >> 4;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int r = half_w * 8 + i;
      float acc = c[i];
      for (int k = 0; k < 16; ++k) {
        acc += __half2float(A[r * ldA + k]) * __half2float(B_t[rc * ldB + k]);
      }
      c[i] = acc;
    }
  #endif
  }

  // A: row-major [16 x K] (stride ldA); B: row-major [K x 16] (stride ldB, i.e. B[k*ldB + n])
  __device__ __forceinline__ void mma_row_row(const __half* A, int ldA, const __half* B, int ldB) {
    const int lane = threadIdx.x & 31;
    const int rc   = lane & 15;
  #if defined(__gfx1200__) || defined(__gfx1201__)
    const int kb = (lane >> 4) * 4;
    half8_t af, bf;
    const _Float16* const pa = reinterpret_cast<const _Float16*>(A + rc * ldA);
    const _Float16* const pb = reinterpret_cast<const _Float16*>(B);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      af[k]     = pa[kb + k];
      af[k + 4] = pa[kb + 8 + k];
      bf[k]     = pb[(kb + k) * ldB + rc];
      bf[k + 4] = pb[(kb + 8 + k) * ldB + rc];
    }
    c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af, bf, c);
  #elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
        defined(__gfx1150__) || defined(__gfx1151__)
    half16_t af, bf;
    const _Float16* const pa = reinterpret_cast<const _Float16*>(A + rc * ldA);
    const _Float16* const pb = reinterpret_cast<const _Float16*>(B);
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
      af[k] = pa[k];
      bf[k] = pb[k * ldB + rc];
    }
    c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, c);
  #else
    const int half_w = lane >> 4;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int r = half_w * 8 + i;
      float acc = c[i];
      for (int k = 0; k < 16; ++k) {
        acc += __half2float(A[r * ldA + k]) * __half2float(B[k * ldB + rc]);
      }
      c[i] = acc;
    }
  #endif
  }

  // Store 16x16 row-major float result to `dst` with stride `ldD`
  __device__ __forceinline__ void store_row_major(float* dst, int ldD) const {
    const int lane   = threadIdx.x & 31;
    const int col    = lane & 15;
    const int half_w = lane >> 4;
  #if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
      defined(__gfx1150__) || defined(__gfx1151__)
    #pragma unroll
    for (int i = 0; i < 8; ++i) dst[(half_w + 2 * i) * ldD + col] = c[i];
  #else
    // RDNA 4 (gfx12) & fallback: lanes 0..15 own rows 0..7, lanes 16..31 own rows 8..15
    #pragma unroll
    for (int i = 0; i < 8; ++i) dst[(half_w * 8 + i) * ldD + col] = c[i];
  #endif
  }

#else // CUDA (sm_70 Volta HMMA.884 & sm_120 Blackwell HMMA.1688)
  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> frag;

  __device__ __forceinline__ void zero() {
    nvcuda::wmma::fill_fragment(frag, 0.0f);
  }

  __device__ __forceinline__ void mma_row_col(const __half* A, int ldA, const __half* B_t, int ldB) {
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> af;
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::col_major> bf;
    nvcuda::wmma::load_matrix_sync(af, A, ldA);
    nvcuda::wmma::load_matrix_sync(bf, B_t, ldB);
    nvcuda::wmma::mma_sync(frag, af, bf, frag);
  }

  __device__ __forceinline__ void mma_row_row(const __half* A, int ldA, const __half* B, int ldB) {
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> af;
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::row_major> bf;
    nvcuda::wmma::load_matrix_sync(af, A, ldA);
    nvcuda::wmma::load_matrix_sync(bf, B, ldB);
    nvcuda::wmma::mma_sync(frag, af, bf, frag);
  }

  __device__ __forceinline__ void store_row_major(float* dst, int ldD) const {
    nvcuda::wmma::store_matrix_sync(dst, frag, ldD, nvcuda::wmma::mem_row_major);
  }
#endif
};

} // namespace yskn_gpu
