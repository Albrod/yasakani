// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
#include "tp2_comm.cuh"
#include "../prim/bf16_math.cuh"
#include "../prim/gpu_barrier.cuh"

#include <cfloat>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace yskn::tp {
namespace {

inline void tp_chk(cudaError_t e, const char* msg) {
  if (e != cudaSuccess) {
    throw std::runtime_error(std::string("Tp2Comm: ") + msg + " (" + cudaGetErrorString(e) + ")");
  }
}

struct ScopedDevRestore {
  int prev = -1;
  ScopedDevRestore() noexcept {
    if (cudaGetDevice(&prev) != cudaSuccess) {
      (void)cudaGetLastError();
      prev = -1;
    }
  }
  ~ScopedDevRestore() noexcept {
    if (prev >= 0) (void)cudaSetDevice(prev);
  }
};

template <typename ElemT>
__device__ __forceinline__ ElemT tp_add_elem(ElemT a, ElemT b) noexcept {
  if constexpr (std::is_same_v<ElemT, float>) {
    return yskn::prim::fadd_rn(a, b);
  } else if constexpr (std::is_same_v<ElemT, long long>) {
    return a + b;
  } else {
    // uint16_t BF16: exact FP32 accumulation + RNE round back to BF16
    const float fa = yskn::prim::bf16_to_f32(a);
    const float fb = yskn::prim::bf16_to_f32(b);
    return yskn::prim::f32_to_bf16_rne(yskn::prim::fadd_rn(fa, fb));
  }
}

// ---- Vectorized AllReduce & Staging Kernels (sm_70..sm_121 & AMD ROCm HIP safe) ----

template <typename ElemT>
__global__ void k_tp2_allreduce_same_gpu(ElemT* __restrict__ a, ElemT* __restrict__ b, size_t n) {
  yskn::prim::pdl_wait();
  yskn::prim::pdl_launch_dependents();
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  if constexpr (std::is_same_v<ElemT, float>) {
    const size_t n4 = n >> 2;
    auto* a4 = reinterpret_cast<float4*>(a);
    auto* b4 = reinterpret_cast<float4*>(b);
    for (size_t i = tid; i < n4; i += stride) {
      const float4 va = a4[i];
      const float4 vb = b4[i];
      const float4 s = make_float4(
          yskn::prim::fadd_rn(va.x, vb.x), yskn::prim::fadd_rn(va.y, vb.y),
          yskn::prim::fadd_rn(va.z, vb.z), yskn::prim::fadd_rn(va.w, vb.w));
      a4[i] = s;
      b4[i] = s;
    }
    for (size_t i = (n4 << 2) + tid; i < n; i += stride) {
      const float s = yskn::prim::fadd_rn(a[i], b[i]);
      a[i] = s;
      b[i] = s;
    }
  } else if constexpr (std::is_same_v<ElemT, long long>) {
    const size_t n2 = n >> 1;
    auto* a2 = reinterpret_cast<longlong2*>(a);
    auto* b2 = reinterpret_cast<longlong2*>(b);
    for (size_t i = tid; i < n2; i += stride) {
      const longlong2 va = a2[i];
      const longlong2 vb = b2[i];
      const longlong2 s = make_longlong2(va.x + vb.x, va.y + vb.y);
      a2[i] = s;
      b2[i] = s;
    }
    for (size_t i = (n2 << 1) + tid; i < n; i += stride) {
      const long long s = a[i] + b[i];
      a[i] = s;
      b[i] = s;
    }
  } else {
    for (size_t i = tid; i < n; i += stride) {
      const uint16_t s = tp_add_elem<uint16_t>(a[i], b[i]);
      a[i] = s;
      b[i] = s;
    }
  }
}

template <typename ElemT>
__global__ void k_tp2_p2p_pull_add(
    ElemT* __restrict__ dst, const ElemT* __restrict__ local_src,
    const ElemT* __restrict__ peer_src, size_t n) {
  yskn::prim::pdl_wait();
  yskn::prim::pdl_launch_dependents();
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  if constexpr (std::is_same_v<ElemT, float>) {
    const size_t n4 = n >> 2;
    auto* d4 = reinterpret_cast<float4*>(dst);
    const auto* l4 = reinterpret_cast<const float4*>(local_src);
    const auto* p4 = reinterpret_cast<const float4*>(peer_src);
    for (size_t i = tid; i < n4; i += stride) {
      const float4 vl = l4[i];
      const float4 vp = p4[i];
      d4[i] = make_float4(
          yskn::prim::fadd_rn(vl.x, vp.x), yskn::prim::fadd_rn(vl.y, vp.y),
          yskn::prim::fadd_rn(vl.z, vp.z), yskn::prim::fadd_rn(vl.w, vp.w));
    }
    for (size_t i = (n4 << 2) + tid; i < n; i += stride) {
      dst[i] = yskn::prim::fadd_rn(local_src[i], peer_src[i]);
    }
  } else if constexpr (std::is_same_v<ElemT, long long>) {
    const size_t n2 = n >> 1;
    auto* d2 = reinterpret_cast<longlong2*>(dst);
    const auto* l2 = reinterpret_cast<const longlong2*>(local_src);
    const auto* p2 = reinterpret_cast<const longlong2*>(peer_src);
    for (size_t i = tid; i < n2; i += stride) {
      const longlong2 vl = l2[i];
      const longlong2 vp = p2[i];
      d2[i] = make_longlong2(vl.x + vp.x, vl.y + vp.y);
    }
    for (size_t i = (n2 << 1) + tid; i < n; i += stride) {
      dst[i] = local_src[i] + peer_src[i];
    }
  } else {
    for (size_t i = tid; i < n; i += stride) {
      dst[i] = tp_add_elem<uint16_t>(local_src[i], peer_src[i]);
    }
  }
}

template <typename ElemT>
__global__ void k_tp2_add_inplace(
    ElemT* __restrict__ dst_inout, const ElemT* __restrict__ peer_src, size_t n) {
  yskn::prim::pdl_wait();
  yskn::prim::pdl_launch_dependents();
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  if constexpr (std::is_same_v<ElemT, float>) {
    const size_t n4 = n >> 2;
    auto* d4 = reinterpret_cast<float4*>(dst_inout);
    const auto* p4 = reinterpret_cast<const float4*>(peer_src);
    for (size_t i = tid; i < n4; i += stride) {
      const float4 vl = d4[i];
      const float4 vp = p4[i];
      d4[i] = make_float4(
          yskn::prim::fadd_rn(vl.x, vp.x), yskn::prim::fadd_rn(vl.y, vp.y),
          yskn::prim::fadd_rn(vl.z, vp.z), yskn::prim::fadd_rn(vl.w, vp.w));
    }
    for (size_t i = (n4 << 2) + tid; i < n; i += stride) {
      dst_inout[i] = yskn::prim::fadd_rn(dst_inout[i], peer_src[i]);
    }
  } else if constexpr (std::is_same_v<ElemT, long long>) {
    const size_t n2 = n >> 1;
    auto* d2 = reinterpret_cast<longlong2*>(dst_inout);
    const auto* p2 = reinterpret_cast<const longlong2*>(peer_src);
    for (size_t i = tid; i < n2; i += stride) {
      const longlong2 vl = d2[i];
      const longlong2 vp = p2[i];
      d2[i] = make_longlong2(vl.x + vp.x, vl.y + vp.y);
    }
    for (size_t i = (n2 << 1) + tid; i < n; i += stride) {
      dst_inout[i] = dst_inout[i] + peer_src[i];
    }
  } else {
    for (size_t i = tid; i < n; i += stride) {
      dst_inout[i] = tp_add_elem<uint16_t>(dst_inout[i], peer_src[i]);
    }
  }
}

template <typename ElemT>
__global__ void k_tp2_copy_elem(ElemT* __restrict__ dst, const ElemT* __restrict__ src, size_t n) {
  yskn::prim::pdl_wait();
  yskn::prim::pdl_launch_dependents();
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = tid; i < n; i += stride) {
    dst[i] = src[i];
  }
}

__global__ void k_tp2_f32_to_bf16(const float* __restrict__ src, uint16_t* __restrict__ dst, size_t n) {
  yskn::prim::pdl_wait();
  yskn::prim::pdl_launch_dependents();
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  const size_t n4 = n >> 2;
  const auto* s4 = reinterpret_cast<const float4*>(src);
  auto* d2 = reinterpret_cast<uint2*>(dst);
  for (size_t i = tid; i < n4; i += stride) {
    const float4 a = s4[i];
    const uint32_t p0 = yskn::prim::f32x2_to_bf16x2_rne(a.x, a.y);
    const uint32_t p1 = yskn::prim::f32x2_to_bf16x2_rne(a.z, a.w);
    d2[i] = make_uint2(p0, p1);
  }
  for (size_t i = (n4 << 2) + tid; i < n; i += stride) {
    dst[i] = yskn::prim::f32_to_bf16_rne(src[i]);
  }
}

__global__ void k_tp2_add_bf16_to_f32(
    float* __restrict__ dst_inout, const uint16_t* __restrict__ peer_bf16, size_t n) {
  yskn::prim::pdl_wait();
  yskn::prim::pdl_launch_dependents();
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  const size_t n4 = n >> 2;
  auto* d4 = reinterpret_cast<float4*>(dst_inout);
  const auto* p2 = reinterpret_cast<const uint2*>(peer_bf16);
  for (size_t i = tid; i < n4; i += stride) {
    const float4 a = d4[i];
    const uint2 p = p2[i];
    const float2 b0 = yskn::prim::bf16x2_to_f32x2(p.x);
    const float2 b1 = yskn::prim::bf16x2_to_f32x2(p.y);
    d4[i] = make_float4(
        yskn::prim::fadd_rn(a.x, b0.x), yskn::prim::fadd_rn(a.y, b0.y),
        yskn::prim::fadd_rn(a.z, b1.x), yskn::prim::fadd_rn(a.w, b1.y));
  }
  for (size_t i = (n4 << 2) + tid; i < n; i += stride) {
    dst_inout[i] = yskn::prim::fadd_rn(dst_inout[i], yskn::prim::bf16_to_f32(peer_bf16[i]));
  }
}

// ---- Sharded-Vocab Merge Kernels ----

__device__ __forceinline__ bool tp_better(float a, int ia, float b, int ib) noexcept {
  return a > b || (a == b && ia < ib);
}

__global__ void k_tp2_merge_argmax(
    const float* __restrict__ v0, const int* __restrict__ i0,
    const float* __restrict__ v1, const int* __restrict__ i1,
    int rows, int* __restrict__ out_idx, float* __restrict__ out_val) {
  yskn::prim::pdl_wait();
  yskn::prim::pdl_launch_dependents();
  const int r = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (r >= rows) return;
  const bool pick0 = tp_better(v0[r], i0[r], v1[r], i1[r]);
  out_idx[r] = pick0 ? i0[r] : i1[r];
  if (out_val) out_val[r] = pick0 ? v0[r] : v1[r];
}

__global__ void k_tp2_merge_topk(
    const float* __restrict__ v0, const int* __restrict__ i0,
    const float* __restrict__ v1, const int* __restrict__ i1,
    int rows, int K, int* __restrict__ out_idx, float* __restrict__ out_val) {
  yskn::prim::pdl_wait();
  yskn::prim::pdl_launch_dependents();
  const int r = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (r >= rows) return;
  const size_t base = static_cast<size_t>(r) * static_cast<size_t>(K);
  const float* av = v0 + base;
  const int*   ai = i0 + base;
  const float* bv = v1 + base;
  const int*   bi = i1 + base;
  int*   oi = out_idx + base;
  float* ov = out_val ? (out_val + base) : nullptr;
  int ia = 0, ib = 0;
  for (int k = 0; k < K; ++k) {
    const float va = (ia < K) ? av[ia] : -FLT_MAX;
    const int   ja = (ia < K) ? ai[ia] : 0x7fffffff;
    const float vb = (ib < K) ? bv[ib] : -FLT_MAX;
    const int   jb = (ib < K) ? bi[ib] : 0x7fffffff;
    if (tp_better(va, ja, vb, jb)) {
      oi[k] = ja;
      if (ov) ov[k] = va;
      ++ia;
    } else {
      oi[k] = jb;
      if (ov) ov[k] = vb;
      ++ib;
    }
  }
}

__global__ void k_tp2_merge_nll(
    const float* __restrict__ max0, const float* __restrict__ sum0, const float* __restrict__ tlog0,
    const float* __restrict__ max1, const float* __restrict__ sum1, const float* __restrict__ tlog1,
    int rows, float* __restrict__ out_nll) {
  yskn::prim::pdl_wait();
  yskn::prim::pdl_launch_dependents();
  const int r = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (r >= rows) return;
  const float m = fmaxf(max0[r], max1[r]);
  const float s = sum0[r] * expf(max0[r] - m) + sum1[r] * expf(max1[r] - m);
  const float tl = (tlog0[r] > -1e30f) ? tlog0[r] : tlog1[r];
  out_nll[r] = (m + logf(s)) - tl;
}

inline int calc_grid(size_t elems, int threads = 256) noexcept {
  const size_t vec = (elems + 3u) >> 2;
  size_t g = (vec + static_cast<size_t>(threads) - 1u) / static_cast<size_t>(threads);
  if (g < 1u) g = 1u;
  if (g > 1024u) g = 1024u;
  return static_cast<int>(g);
}

}  // namespace

// ============================================================================
// Standalone Launchers
// ============================================================================

void launch_tp2_merge_argmax(
    const float* v0, const int* i0, const float* v1, const int* i1,
    int rows, int* out_idx, float* out_val, cudaStream_t stream) {
  if (rows <= 0) return;
  const int blocks = (rows + 255) / 256;
  k_tp2_merge_argmax<<<dim3(static_cast<unsigned>(blocks)), 256, 0, stream>>>(
      v0, i0, v1, i1, rows, out_idx, out_val);
}

void launch_tp2_merge_topk(
    const float* v0, const int* i0, const float* v1, const int* i1,
    int rows, int K, int* out_idx, float* out_val, cudaStream_t stream) {
  if (rows <= 0 || K <= 0) return;
  const int blocks = (rows + 255) / 256;
  k_tp2_merge_topk<<<dim3(static_cast<unsigned>(blocks)), 256, 0, stream>>>(
      v0, i0, v1, i1, rows, K, out_idx, out_val);
}

void launch_tp2_merge_nll(
    const float* max0, const float* sum0, const float* tlog0,
    const float* max1, const float* sum1, const float* tlog1,
    int rows, float* out_nll, cudaStream_t stream) {
  if (rows <= 0) return;
  const int blocks = (rows + 255) / 256;
  k_tp2_merge_nll<<<dim3(static_cast<unsigned>(blocks)), 256, 0, stream>>>(
      max0, sum0, tlog0, max1, sum1, tlog1, rows, out_nll);
}

// ============================================================================
// Tp2Comm<ElemT> Implementation
// ============================================================================

template <typename ElemT>
void Tp2Comm<ElemT>::init(int dev0, int dev1, size_t max_elems, bool allow_p2p, bool prefer_bf16_host) {
  destroy();
  ScopedDevRestore dev_guard;

  dev0_ = dev0;
  dev1_ = dev1;
  max_elems_ = (max_elems > 256u) ? max_elems : 256u;

  try {
    tp_chk(cudaSetDevice(dev0_), "set dev0");
    tp_chk(cudaEventCreateWithFlags(&ev0_, cudaEventDisableTiming), "create ev0");
    tp_chk(cudaEventCreateWithFlags(&ev0_done_, cudaEventDisableTiming), "create ev0_done");

    tp_chk(cudaSetDevice(dev1_), "set dev1");
    tp_chk(cudaEventCreateWithFlags(&ev1_, cudaEventDisableTiming), "create ev1");
    tp_chk(cudaEventCreateWithFlags(&ev1_done_, cudaEventDisableTiming), "create ev1_done");

    // Determine transport mode
    if (allow_p2p && dev0_ == dev1_) {
      mode_ = TpMode::SameGpu;
    } else {
      bool p2p_ok = false;
      if (allow_p2p && dev0_ != dev1_) {
        int can01 = 0, can10 = 0;
        (void)cudaDeviceCanAccessPeer(&can01, dev0_, dev1_);
        (void)cudaDeviceCanAccessPeer(&can10, dev1_, dev0_);
        if (can01 && can10) {
          (void)cudaSetDevice(dev0_);
          cudaError_t e0 = cudaDeviceEnablePeerAccess(dev1_, 0);
          if (e0 == cudaErrorPeerAccessAlreadyEnabled) {
            (void)cudaGetLastError();
            e0 = cudaSuccess;
          }
          (void)cudaSetDevice(dev1_);
          cudaError_t e1 = cudaDeviceEnablePeerAccess(dev0_, 0);
          if (e1 == cudaErrorPeerAccessAlreadyEnabled) {
            (void)cudaGetLastError();
            e1 = cudaSuccess;
          }
          p2p_ok = (e0 == cudaSuccess && e1 == cudaSuccess);
        }
      }
      if (p2p_ok) {
        mode_ = TpMode::P2P;
      } else if constexpr (std::is_same_v<ElemT, float>) {
        mode_ = prefer_bf16_host ? TpMode::PinnedHostBf16 : TpMode::PinnedHost;
      } else {
        mode_ = TpMode::PinnedHost;
      }
    }

    const size_t elem_bytes = max_elems_ * sizeof(ElemT);
    if (mode_ == TpMode::P2P || mode_ == TpMode::PinnedHost) {
      tp_chk(cudaSetDevice(dev0_), "set dev0 tmp0");
      tp_chk(cudaMalloc(&tmp0_, elem_bytes), "alloc tmp0");
      tp_chk(cudaSetDevice(dev1_), "set dev1 tmp1");
      tp_chk(cudaMalloc(&tmp1_, elem_bytes), "alloc tmp1");
    }

    if (mode_ == TpMode::PinnedHostBf16) {
      const size_t bf16_bytes = max_elems_ * sizeof(uint16_t);
      tp_chk(cudaSetDevice(dev0_), "set dev0 bf16");
      tp_chk(cudaMalloc(&bf16_tx0_, bf16_bytes), "alloc bf16_tx0");
      tp_chk(cudaMalloc(&bf16_rx0_, bf16_bytes), "alloc bf16_rx0");
      tp_chk(cudaSetDevice(dev1_), "set dev1 bf16");
      tp_chk(cudaMalloc(&bf16_tx1_, bf16_bytes), "alloc bf16_tx1");
      tp_chk(cudaMalloc(&bf16_rx1_, bf16_bytes), "alloc bf16_rx1");
    }

    if (mode_ == TpMode::PinnedHost || mode_ == TpMode::PinnedHostBf16) {
      const size_t host_bytes = (mode_ == TpMode::PinnedHostBf16)
                                    ? (max_elems_ * sizeof(uint16_t))
                                    : elem_bytes;
      tp_chk(cudaSetDevice(dev0_), "set dev0 host");
      if (mode_ == TpMode::PinnedHost) {
        int m0 = 0, m1 = 0;
        (void)cudaDeviceGetAttribute(&m0, cudaDevAttrCanMapHostMemory, dev0_);
        (void)cudaDeviceGetAttribute(&m1, cudaDevAttrCanMapHostMemory, dev1_);
        if (m0 && m1) {
          cudaError_t ha0 = cudaHostAlloc(&h0_, host_bytes, cudaHostAllocMapped | cudaHostAllocPortable);
          cudaError_t ha1 = (ha0 == cudaSuccess)
                                ? cudaHostAlloc(&h1_, host_bytes, cudaHostAllocMapped | cudaHostAllocPortable)
                                : ha0;
          if (ha0 == cudaSuccess && ha1 == cudaSuccess) {
            const cudaError_t g0 = cudaHostGetDevicePointer(&d_h0_r0_, h0_, 0);
            const cudaError_t g1 = cudaHostGetDevicePointer(&d_h1_r0_, h1_, 0);
            (void)cudaSetDevice(dev1_);
            const cudaError_t g2 = cudaHostGetDevicePointer(&d_h0_r1_, h0_, 0);
            const cudaError_t g3 = cudaHostGetDevicePointer(&d_h1_r1_, h1_, 0);
            mapped_zc_ = (g0 == cudaSuccess && g1 == cudaSuccess && g2 == cudaSuccess && g3 == cudaSuccess);
            if (!mapped_zc_) (void)cudaGetLastError();
          } else {
            (void)cudaGetLastError();
            if (h0_) { (void)cudaFreeHost(h0_); h0_ = nullptr; }
            if (h1_) { (void)cudaFreeHost(h1_); h1_ = nullptr; }
          }
        }
      }
      if (!h0_) {
        tp_chk(cudaSetDevice(dev0_), "set dev0 pinned");
        tp_chk(cudaMallocHost(&h0_, host_bytes), "alloc pinned h0");
        tp_chk(cudaMallocHost(&h1_, host_bytes), "alloc pinned h1");
      }

      tp_chk(cudaSetDevice(dev0_), "set dev0 dma");
      tp_chk(cudaStreamCreateWithFlags(&s0_d2h_, cudaStreamNonBlocking), "create s0_d2h");
      tp_chk(cudaStreamCreateWithFlags(&s0_h2d_, cudaStreamNonBlocking), "create s0_h2d");
      for (int k = 0; k < kChunks; ++k) {
        tp_chk(cudaEventCreateWithFlags(&ev0_d2h_[k], cudaEventDisableTiming), "create ev0_d2h");
        tp_chk(cudaEventCreateWithFlags(&ev0_h2d_[k], cudaEventDisableTiming), "create ev0_h2d");
      }

      tp_chk(cudaSetDevice(dev1_), "set dev1 dma");
      tp_chk(cudaStreamCreateWithFlags(&s1_d2h_, cudaStreamNonBlocking), "create s1_d2h");
      tp_chk(cudaStreamCreateWithFlags(&s1_h2d_, cudaStreamNonBlocking), "create s1_h2d");
      for (int k = 0; k < kChunks; ++k) {
        tp_chk(cudaEventCreateWithFlags(&ev1_d2h_[k], cudaEventDisableTiming), "create ev1_d2h");
        tp_chk(cudaEventCreateWithFlags(&ev1_h2d_[k], cudaEventDisableTiming), "create ev1_h2d");
      }
    }

    initialized_ = true;
  } catch (...) {
    destroy();
    throw;
  }
}

template <typename ElemT>
void Tp2Comm<ElemT>::destroy() noexcept {
  if (!initialized_ && !ev0_ && !ev1_ && !tmp0_ && !tmp1_ && !h0_ && !h1_ && !h_merge_ && !d_merge0_) {
    return;
  }
  ScopedDevRestore dev_guard;

  (void)cudaSetDevice(dev0_);
  if (s0_d2h_) { (void)cudaStreamSynchronize(s0_d2h_); (void)cudaStreamDestroy(s0_d2h_); s0_d2h_ = nullptr; }
  if (s0_h2d_) { (void)cudaStreamSynchronize(s0_h2d_); (void)cudaStreamDestroy(s0_h2d_); s0_h2d_ = nullptr; }
  for (int k = 0; k < kChunks; ++k) {
    if (ev0_d2h_[k]) { (void)cudaEventDestroy(ev0_d2h_[k]); ev0_d2h_[k] = nullptr; }
    if (ev0_h2d_[k]) { (void)cudaEventDestroy(ev0_h2d_[k]); ev0_h2d_[k] = nullptr; }
  }
  if (ev0_) { (void)cudaEventDestroy(ev0_); ev0_ = nullptr; }
  if (ev0_done_) { (void)cudaEventDestroy(ev0_done_); ev0_done_ = nullptr; }
  if (tmp0_) { (void)cudaFree(tmp0_); tmp0_ = nullptr; }
  if (bf16_tx0_) { (void)cudaFree(bf16_tx0_); bf16_tx0_ = nullptr; }
  if (bf16_rx0_) { (void)cudaFree(bf16_rx0_); bf16_rx0_ = nullptr; }
  if (d_merge0_) { (void)cudaFree(d_merge0_); d_merge0_ = nullptr; }
  if (h0_) { (void)cudaFreeHost(h0_); h0_ = nullptr; }
  if (h1_) { (void)cudaFreeHost(h1_); h1_ = nullptr; }
  if (h_merge_) { (void)cudaFreeHost(h_merge_); h_merge_ = nullptr; }

  (void)cudaSetDevice(dev1_);
  if (s1_d2h_) { (void)cudaStreamSynchronize(s1_d2h_); (void)cudaStreamDestroy(s1_d2h_); s1_d2h_ = nullptr; }
  if (s1_h2d_) { (void)cudaStreamSynchronize(s1_h2d_); (void)cudaStreamDestroy(s1_h2d_); s1_h2d_ = nullptr; }
  for (int k = 0; k < kChunks; ++k) {
    if (ev1_d2h_[k]) { (void)cudaEventDestroy(ev1_d2h_[k]); ev1_d2h_[k] = nullptr; }
    if (ev1_h2d_[k]) { (void)cudaEventDestroy(ev1_h2d_[k]); ev1_h2d_[k] = nullptr; }
  }
  if (ev1_) { (void)cudaEventDestroy(ev1_); ev1_ = nullptr; }
  if (ev1_done_) { (void)cudaEventDestroy(ev1_done_); ev1_done_ = nullptr; }
  if (tmp1_) { (void)cudaFree(tmp1_); tmp1_ = nullptr; }
  if (bf16_tx1_) { (void)cudaFree(bf16_tx1_); bf16_tx1_ = nullptr; }
  if (bf16_rx1_) { (void)cudaFree(bf16_rx1_); bf16_rx1_ = nullptr; }

  d_h0_r0_ = d_h1_r0_ = d_h0_r1_ = d_h1_r1_ = nullptr;
  merge_bytes_ = 0;
  max_elems_ = 0;
  mapped_zc_ = false;
  initialized_ = false;
}

template <typename ElemT>
void Tp2Comm<ElemT>::allreduce_sum(
    ElemT* buf0, ElemT* buf1, size_t count, cudaStream_t st0, cudaStream_t st1) {
  if (count == 0) return;
  if (!initialized_) throw std::runtime_error("Tp2Comm::allreduce_sum: not initialized");
  if (count > max_elems_) {
    throw std::runtime_error("Tp2Comm::allreduce_sum: count exceeds max_elems");
  }

  ScopedDevRestore dev_guard;
  constexpr int kThreads = 256;
  const int grid = calc_grid(count, kThreads);

  if (mode_ == TpMode::SameGpu) {
    tp_chk(cudaSetDevice(dev0_), "same_gpu set dev");
    tp_chk(cudaEventRecord(ev1_, st1), "same_gpu rec ev1");
    tp_chk(cudaStreamWaitEvent(st0, ev1_, 0), "same_gpu wait ev1");
    k_tp2_allreduce_same_gpu<ElemT><<<dim3(static_cast<unsigned>(grid)), kThreads, 0, st0>>>(buf0, buf1, count);
    tp_chk(cudaEventRecord(ev0_, st0), "same_gpu rec ev0");
    tp_chk(cudaStreamWaitEvent(st1, ev0_, 0), "same_gpu wait ev0");
    return;
  }

  if (mode_ == TpMode::P2P) {
    tp_chk(cudaSetDevice(dev0_), "p2p set dev0");
    tp_chk(cudaEventRecord(ev0_, st0), "p2p rec ev0");
    tp_chk(cudaSetDevice(dev1_), "p2p set dev1");
    tp_chk(cudaEventRecord(ev1_, st1), "p2p rec ev1");

    tp_chk(cudaSetDevice(dev0_), "p2p pull dev0");
    tp_chk(cudaStreamWaitEvent(st0, ev1_, 0), "p2p wait ev1");
    k_tp2_p2p_pull_add<ElemT><<<dim3(static_cast<unsigned>(grid)), kThreads, 0, st0>>>(tmp0_, buf0, buf1, count);
    tp_chk(cudaEventRecord(ev0_done_, st0), "p2p rec ev0_done");

    tp_chk(cudaSetDevice(dev1_), "p2p pull dev1");
    tp_chk(cudaStreamWaitEvent(st1, ev0_, 0), "p2p wait ev0");
    k_tp2_p2p_pull_add<ElemT><<<dim3(static_cast<unsigned>(grid)), kThreads, 0, st1>>>(tmp1_, buf1, buf0, count);
    tp_chk(cudaEventRecord(ev1_done_, st1), "p2p rec ev1_done");

    const size_t bytes = count * sizeof(ElemT);
    tp_chk(cudaSetDevice(dev0_), "p2p commit dev0");
    tp_chk(cudaStreamWaitEvent(st0, ev1_done_, 0), "p2p wait ev1_done");
    tp_chk(cudaMemcpyAsync(buf0, tmp0_, bytes, cudaMemcpyDeviceToDevice, st0), "p2p d2d dev0");

    tp_chk(cudaSetDevice(dev1_), "p2p commit dev1");
    tp_chk(cudaStreamWaitEvent(st1, ev0_done_, 0), "p2p wait ev0_done");
    tp_chk(cudaMemcpyAsync(buf1, tmp1_, bytes, cudaMemcpyDeviceToDevice, st1), "p2p d2d dev1");
    return;
  }

  const size_t bytes = count * sizeof(ElemT);

  // Small-buffer zero-copy mapped host fast path (0 DMA queue stalls, 0 CPU sync)
  if (mode_ == TpMode::PinnedHost && mapped_zc_ && bytes <= (64u << 10)) {
    tp_chk(cudaSetDevice(dev0_), "zc set dev0");
    k_tp2_copy_elem<ElemT><<<dim3(static_cast<unsigned>(grid)), kThreads, 0, st0>>>(d_h0_r0_, buf0, count);
    tp_chk(cudaEventRecord(ev0_, st0), "zc rec ev0");

    tp_chk(cudaSetDevice(dev1_), "zc set dev1");
    k_tp2_copy_elem<ElemT><<<dim3(static_cast<unsigned>(grid)), kThreads, 0, st1>>>(d_h1_r1_, buf1, count);
    tp_chk(cudaEventRecord(ev1_, st1), "zc rec ev1");
    tp_chk(cudaStreamWaitEvent(st1, ev0_, 0), "zc wait ev0");
    k_tp2_add_inplace<ElemT><<<dim3(static_cast<unsigned>(grid)), kThreads, 0, st1>>>(buf1, d_h0_r1_, count);
    tp_chk(cudaEventRecord(ev1_done_, st1), "zc rec ev1_done");

    tp_chk(cudaSetDevice(dev0_), "zc add dev0");
    tp_chk(cudaStreamWaitEvent(st0, ev1_, 0), "zc wait ev1");
    k_tp2_add_inplace<ElemT><<<dim3(static_cast<unsigned>(grid)), kThreads, 0, st0>>>(buf0, d_h1_r0_, count);
    tp_chk(cudaEventRecord(ev0_done_, st0), "zc rec ev0_done");
    tp_chk(cudaStreamWaitEvent(st0, ev1_done_, 0), "zc sync dev0");

    tp_chk(cudaSetDevice(dev1_), "zc sync dev1");
    tp_chk(cudaStreamWaitEvent(st1, ev0_done_, 0), "zc sync dev1");
    return;
  }

  // 8-chunk full-duplex pipelined async DMA (D2H overlaps peer H2D) + GPU-side add
  const int K = (bytes >= (1u << 20)) ? kChunks : 1;
  const size_t chunk = (((count + static_cast<size_t>(K) - 1u) / static_cast<size_t>(K)) + 3u) & ~size_t(3u);

  if constexpr (std::is_same_v<ElemT, float>) {
    if (mode_ == TpMode::PinnedHostBf16) {
      tp_chk(cudaSetDevice(dev0_), "bf16 cvt dev0");
      k_tp2_f32_to_bf16<<<dim3(static_cast<unsigned>(grid)), kThreads, 0, st0>>>(buf0, bf16_tx0_, count);
      tp_chk(cudaEventRecord(ev0_, st0), "bf16 rec ev0");
      tp_chk(cudaStreamWaitEvent(s0_d2h_, ev0_, 0), "bf16 wait s0_d2h");
      tp_chk(cudaStreamWaitEvent(s0_h2d_, ev0_, 0), "bf16 wait s0_h2d");

      tp_chk(cudaSetDevice(dev1_), "bf16 cvt dev1");
      k_tp2_f32_to_bf16<<<dim3(static_cast<unsigned>(grid)), kThreads, 0, st1>>>(buf1, bf16_tx1_, count);
      tp_chk(cudaEventRecord(ev1_, st1), "bf16 rec ev1");
      tp_chk(cudaStreamWaitEvent(s1_d2h_, ev1_, 0), "bf16 wait s1_d2h");
      tp_chk(cudaStreamWaitEvent(s1_h2d_, ev1_, 0), "bf16 wait s1_h2d");

      auto* h0_b = static_cast<uint16_t*>(h0_);
      auto* h1_b = static_cast<uint16_t*>(h1_);
      int last_k = 0;
      for (int k = 0; k < K; ++k) {
        const size_t off = static_cast<size_t>(k) * chunk;
        if (off >= count) break;
        const size_t cnt = (off + chunk <= count) ? chunk : (count - off);
        const size_t cb = cnt * sizeof(uint16_t);
        const int cg = calc_grid(cnt, kThreads);
        last_k = k;

        tp_chk(cudaSetDevice(dev0_), "bf16 d2h dev0");
        tp_chk(cudaMemcpyAsync(h0_b + off, bf16_tx0_ + off, cb, cudaMemcpyDeviceToHost, s0_d2h_), "bf16 d2h0");
        tp_chk(cudaEventRecord(ev0_d2h_[k], s0_d2h_), "bf16 rec ev0_d2h");

        tp_chk(cudaSetDevice(dev1_), "bf16 d2h dev1");
        tp_chk(cudaMemcpyAsync(h1_b + off, bf16_tx1_ + off, cb, cudaMemcpyDeviceToHost, s1_d2h_), "bf16 d2h1");
        tp_chk(cudaEventRecord(ev1_d2h_[k], s1_d2h_), "bf16 rec ev1_d2h");

        tp_chk(cudaStreamWaitEvent(s1_h2d_, ev0_d2h_[k], 0), "bf16 wait s1_h2d");
        tp_chk(cudaMemcpyAsync(bf16_rx1_ + off, h0_b + off, cb, cudaMemcpyHostToDevice, s1_h2d_), "bf16 h2d1");
        tp_chk(cudaEventRecord(ev1_h2d_[k], s1_h2d_), "bf16 rec ev1_h2d");
        tp_chk(cudaStreamWaitEvent(st1, ev1_h2d_[k], 0), "bf16 wait st1");
        k_tp2_add_bf16_to_f32<<<dim3(static_cast<unsigned>(cg)), kThreads, 0, st1>>>(buf1 + off, bf16_rx1_ + off, cnt);

        tp_chk(cudaSetDevice(dev0_), "bf16 h2d dev0");
        tp_chk(cudaStreamWaitEvent(s0_h2d_, ev1_d2h_[k], 0), "bf16 wait s0_h2d");
        tp_chk(cudaMemcpyAsync(bf16_rx0_ + off, h1_b + off, cb, cudaMemcpyHostToDevice, s0_h2d_), "bf16 h2d0");
        tp_chk(cudaEventRecord(ev0_h2d_[k], s0_h2d_), "bf16 rec ev0_h2d");
        tp_chk(cudaStreamWaitEvent(st0, ev0_h2d_[k], 0), "bf16 wait st0");
        k_tp2_add_bf16_to_f32<<<dim3(static_cast<unsigned>(cg)), kThreads, 0, st0>>>(buf0 + off, bf16_rx0_ + off, cnt);
      }
      tp_chk(cudaSetDevice(dev0_), "bf16 sync dev0");
      tp_chk(cudaStreamWaitEvent(st0, ev1_h2d_[last_k], 0), "bf16 final wait dev0");
      tp_chk(cudaSetDevice(dev1_), "bf16 sync dev1");
      tp_chk(cudaStreamWaitEvent(st1, ev0_h2d_[last_k], 0), "bf16 final wait dev1");
      return;
    }
  }

  // Standard full-precision 8-chunk pipelined DMA
  tp_chk(cudaSetDevice(dev0_), "dma prep dev0");
  tp_chk(cudaEventRecord(ev0_, st0), "dma rec ev0");
  tp_chk(cudaStreamWaitEvent(s0_d2h_, ev0_, 0), "dma wait s0_d2h");
  tp_chk(cudaStreamWaitEvent(s0_h2d_, ev0_, 0), "dma wait s0_h2d");

  tp_chk(cudaSetDevice(dev1_), "dma prep dev1");
  tp_chk(cudaEventRecord(ev1_, st1), "dma rec ev1");
  tp_chk(cudaStreamWaitEvent(s1_d2h_, ev1_, 0), "dma wait s1_d2h");
  tp_chk(cudaStreamWaitEvent(s1_h2d_, ev1_, 0), "dma wait s1_h2d");

  auto* h0_e = static_cast<ElemT*>(h0_);
  auto* h1_e = static_cast<ElemT*>(h1_);
  int last_k = 0;
  for (int k = 0; k < K; ++k) {
    const size_t off = static_cast<size_t>(k) * chunk;
    if (off >= count) break;
    const size_t cnt = (off + chunk <= count) ? chunk : (count - off);
    const size_t cb = cnt * sizeof(ElemT);
    const int cg = calc_grid(cnt, kThreads);
    last_k = k;

    tp_chk(cudaSetDevice(dev0_), "dma d2h dev0");
    tp_chk(cudaMemcpyAsync(h0_e + off, buf0 + off, cb, cudaMemcpyDeviceToHost, s0_d2h_), "dma d2h0");
    tp_chk(cudaEventRecord(ev0_d2h_[k], s0_d2h_), "dma rec ev0_d2h");

    tp_chk(cudaSetDevice(dev1_), "dma d2h dev1");
    tp_chk(cudaMemcpyAsync(h1_e + off, buf1 + off, cb, cudaMemcpyDeviceToHost, s1_d2h_), "dma d2h1");
    tp_chk(cudaEventRecord(ev1_d2h_[k], s1_d2h_), "dma rec ev1_d2h");

    tp_chk(cudaStreamWaitEvent(s1_h2d_, ev0_d2h_[k], 0), "dma wait s1_h2d");
    tp_chk(cudaMemcpyAsync(tmp1_ + off, h0_e + off, cb, cudaMemcpyHostToDevice, s1_h2d_), "dma h2d1");
    tp_chk(cudaEventRecord(ev1_h2d_[k], s1_h2d_), "dma rec ev1_h2d");
    tp_chk(cudaStreamWaitEvent(st1, ev1_h2d_[k], 0), "dma wait st1");
    k_tp2_add_inplace<ElemT><<<dim3(static_cast<unsigned>(cg)), kThreads, 0, st1>>>(buf1 + off, tmp1_ + off, cnt);

    tp_chk(cudaSetDevice(dev0_), "dma h2d dev0");
    tp_chk(cudaStreamWaitEvent(s0_h2d_, ev1_d2h_[k], 0), "dma wait s0_h2d");
    tp_chk(cudaMemcpyAsync(tmp0_ + off, h1_e + off, cb, cudaMemcpyHostToDevice, s0_h2d_), "dma h2d0");
    tp_chk(cudaEventRecord(ev0_h2d_[k], s0_h2d_), "dma rec ev0_h2d");
    tp_chk(cudaStreamWaitEvent(st0, ev0_h2d_[k], 0), "dma wait st0");
    k_tp2_add_inplace<ElemT><<<dim3(static_cast<unsigned>(cg)), kThreads, 0, st0>>>(buf0 + off, tmp0_ + off, cnt);
  }
  tp_chk(cudaSetDevice(dev0_), "dma sync dev0");
  tp_chk(cudaStreamWaitEvent(st0, ev1_h2d_[last_k], 0), "dma final wait dev0");
  tp_chk(cudaSetDevice(dev1_), "dma sync dev1");
  tp_chk(cudaStreamWaitEvent(st1, ev0_h2d_[last_k], 0), "dma final wait dev1");
}

template <typename ElemT>
void Tp2Comm<ElemT>::ensure_merge_staging(size_t bytes) {
  if (bytes <= merge_bytes_) return;
  const size_t aligned = (bytes + 4095u) & ~size_t(4095u);
  tp_chk(cudaSetDevice(dev0_), "merge staging set dev0");
  void* new_h = nullptr;
  void* new_d = nullptr;
  tp_chk(cudaMallocHost(&new_h, aligned), "merge staging alloc host");
  const cudaError_t de = cudaMalloc(&new_d, aligned);
  if (de != cudaSuccess) {
    (void)cudaFreeHost(new_h);
    tp_chk(de, "merge staging alloc dev0");
  }
  if (h_merge_) (void)cudaFreeHost(h_merge_);
  if (d_merge0_) (void)cudaFree(d_merge0_);
  h_merge_ = new_h;
  d_merge0_ = new_d;
  merge_bytes_ = aligned;
}

template <typename ElemT>
void Tp2Comm<ElemT>::merge_argmax(
    const float* v0, const int* i0, const float* v1, const int* i1,
    int rows, int* out_idx, float* out_val, cudaStream_t st0, cudaStream_t st1) {
  if (rows <= 0) return;
  if (!initialized_) throw std::runtime_error("Tp2Comm::merge_argmax: not initialized");
  ScopedDevRestore dev_guard;

  if (mode_ == TpMode::SameGpu || mode_ == TpMode::P2P) {
    tp_chk(cudaSetDevice(dev1_), "merge_argmax set dev1");
    tp_chk(cudaEventRecord(ev1_, st1), "merge_argmax rec ev1");
    tp_chk(cudaSetDevice(dev0_), "merge_argmax set dev0");
    tp_chk(cudaStreamWaitEvent(st0, ev1_, 0), "merge_argmax wait ev1");
    launch_tp2_merge_argmax(v0, i0, v1, i1, rows, out_idx, out_val, st0);
    return;
  }

  const size_t fbytes = static_cast<size_t>(rows) * sizeof(float);
  const size_t ibytes = static_cast<size_t>(rows) * sizeof(int);
  const size_t off_i = (fbytes + 15u) & ~size_t(15u);
  ensure_merge_staging(off_i + ibytes);

  auto* hv1 = static_cast<uint8_t*>(h_merge_);
  auto* dv1 = static_cast<uint8_t*>(d_merge0_);
  tp_chk(cudaSetDevice(dev1_), "merge_argmax d2h dev1");
  tp_chk(cudaMemcpyAsync(hv1, v1, fbytes, cudaMemcpyDeviceToHost, st1), "merge_argmax d2h v1");
  tp_chk(cudaMemcpyAsync(hv1 + off_i, i1, ibytes, cudaMemcpyDeviceToHost, st1), "merge_argmax d2h i1");
  tp_chk(cudaEventRecord(ev1_, st1), "merge_argmax rec ev1");

  tp_chk(cudaSetDevice(dev0_), "merge_argmax h2d dev0");
  tp_chk(cudaStreamWaitEvent(st0, ev1_, 0), "merge_argmax wait ev1");
  tp_chk(cudaMemcpyAsync(dv1, hv1, off_i + ibytes, cudaMemcpyHostToDevice, st0), "merge_argmax h2d");
  launch_tp2_merge_argmax(v0, i0, reinterpret_cast<const float*>(dv1),
                          reinterpret_cast<const int*>(dv1 + off_i), rows, out_idx, out_val, st0);
}

template <typename ElemT>
void Tp2Comm<ElemT>::merge_topk(
    const float* v0, const int* i0, const float* v1, const int* i1,
    int rows, int K, int* out_idx, float* out_val, cudaStream_t st0, cudaStream_t st1) {
  if (rows <= 0 || K <= 0) return;
  if (!initialized_) throw std::runtime_error("Tp2Comm::merge_topk: not initialized");
  ScopedDevRestore dev_guard;

  if (mode_ == TpMode::SameGpu || mode_ == TpMode::P2P) {
    tp_chk(cudaSetDevice(dev1_), "merge_topk set dev1");
    tp_chk(cudaEventRecord(ev1_, st1), "merge_topk rec ev1");
    tp_chk(cudaSetDevice(dev0_), "merge_topk set dev0");
    tp_chk(cudaStreamWaitEvent(st0, ev1_, 0), "merge_topk wait ev1");
    launch_tp2_merge_topk(v0, i0, v1, i1, rows, K, out_idx, out_val, st0);
    return;
  }

  const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(K);
  const size_t fbytes = total * sizeof(float);
  const size_t ibytes = total * sizeof(int);
  const size_t off_i = (fbytes + 15u) & ~size_t(15u);
  ensure_merge_staging(off_i + ibytes);

  auto* hv1 = static_cast<uint8_t*>(h_merge_);
  auto* dv1 = static_cast<uint8_t*>(d_merge0_);
  tp_chk(cudaSetDevice(dev1_), "merge_topk d2h dev1");
  tp_chk(cudaMemcpyAsync(hv1, v1, fbytes, cudaMemcpyDeviceToHost, st1), "merge_topk d2h v1");
  tp_chk(cudaMemcpyAsync(hv1 + off_i, i1, ibytes, cudaMemcpyDeviceToHost, st1), "merge_topk d2h i1");
  tp_chk(cudaEventRecord(ev1_, st1), "merge_topk rec ev1");

  tp_chk(cudaSetDevice(dev0_), "merge_topk h2d dev0");
  tp_chk(cudaStreamWaitEvent(st0, ev1_, 0), "merge_topk wait ev1");
  tp_chk(cudaMemcpyAsync(dv1, hv1, off_i + ibytes, cudaMemcpyHostToDevice, st0), "merge_topk h2d");
  launch_tp2_merge_topk(v0, i0, reinterpret_cast<const float*>(dv1),
                        reinterpret_cast<const int*>(dv1 + off_i), rows, K, out_idx, out_val, st0);
}

template <typename ElemT>
void Tp2Comm<ElemT>::merge_nll(
    const float* max0, const float* sum0, const float* tlog0,
    const float* max1, const float* sum1, const float* tlog1,
    int rows, float* out_nll, cudaStream_t st0, cudaStream_t st1) {
  if (rows <= 0) return;
  if (!initialized_) throw std::runtime_error("Tp2Comm::merge_nll: not initialized");
  ScopedDevRestore dev_guard;

  if (mode_ == TpMode::SameGpu || mode_ == TpMode::P2P) {
    tp_chk(cudaSetDevice(dev1_), "merge_nll set dev1");
    tp_chk(cudaEventRecord(ev1_, st1), "merge_nll rec ev1");
    tp_chk(cudaSetDevice(dev0_), "merge_nll set dev0");
    tp_chk(cudaStreamWaitEvent(st0, ev1_, 0), "merge_nll wait ev1");
    launch_tp2_merge_nll(max0, sum0, tlog0, max1, sum1, tlog1, rows, out_nll, st0);
    return;
  }

  const size_t fbytes = static_cast<size_t>(rows) * sizeof(float);
  const size_t stride = (fbytes + 15u) & ~size_t(15u);
  ensure_merge_staging(stride * 3u);

  auto* hm = static_cast<uint8_t*>(h_merge_);
  auto* dm = static_cast<uint8_t*>(d_merge0_);
  tp_chk(cudaSetDevice(dev1_), "merge_nll d2h dev1");
  tp_chk(cudaMemcpyAsync(hm, max1, fbytes, cudaMemcpyDeviceToHost, st1), "merge_nll d2h max1");
  tp_chk(cudaMemcpyAsync(hm + stride, sum1, fbytes, cudaMemcpyDeviceToHost, st1), "merge_nll d2h sum1");
  tp_chk(cudaMemcpyAsync(hm + 2u * stride, tlog1, fbytes, cudaMemcpyDeviceToHost, st1), "merge_nll d2h tlog1");
  tp_chk(cudaEventRecord(ev1_, st1), "merge_nll rec ev1");

  tp_chk(cudaSetDevice(dev0_), "merge_nll h2d dev0");
  tp_chk(cudaStreamWaitEvent(st0, ev1_, 0), "merge_nll wait ev1");
  tp_chk(cudaMemcpyAsync(dm, hm, stride * 3u, cudaMemcpyHostToDevice, st0), "merge_nll h2d");
  launch_tp2_merge_nll(max0, sum0, tlog0,
                       reinterpret_cast<const float*>(dm),
                       reinterpret_cast<const float*>(dm + stride),
                       reinterpret_cast<const float*>(dm + 2u * stride),
                       rows, out_nll, st0);
}

template class Tp2Comm<float>;
template class Tp2Comm<long long>;
template class Tp2Comm<uint16_t>;

}  // namespace yskn::tp
