// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
// CUDA backend: the kernels of ink2_kernels.inc as CUDA kernels.
// Build with -fmad=false: plain a * b + c stays unfused, KFMA is the fused form.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#if !defined(__HIP_PLATFORM_AMD__)
#include <cuda_fp8.h>
#endif

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <string>

#include "ink2_kargs.h"
#include "ink2_fast.h"  // fast kernels

// Programmatic dependent launch (fast kernels, sm_90 and later): every kernel first waits for the kernel before it
// in the stream (griddepcontrol.wait: a no-op when it was not launched as a dependent), then lets the next one be
// scheduled (griddepcontrol.launch_dependents). The arithmetic of the kernels is unchanged. The backend launches with
// the attribute only when the engine asks for it (fast path, option "pdl").
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define KPDL()                                             \
  do {                                                     \
    asm volatile("griddepcontrol.wait;" ::: "memory");     \
    asm volatile("griddepcontrol.launch_dependents;" :::); \
  } while (0)
#else
#define KPDL() \
  do {         \
  } while (0)
#endif
#define KERNEL(name, A)                                  \
  __device__ __forceinline__ void kb_##name(const A& a); \
  __global__ void kk_##name(A a) {                       \
    KPDL();                                              \
    kb_##name(a);                                        \
  }                                                      \
  __device__ __forceinline__ void kb_##name(const A& a)
// the same with a bound on the block size and the blocks per SM it must fit (registers); the same kb_/PDL split
#define KERNELB(name, A, nthr, nblk)                             \
  __device__ __forceinline__ void kb_##name(const A& a);         \
  __global__ void __launch_bounds__(nthr, nblk) kk_##name(A a) { \
    KPDL();                                                      \
    kb_##name(a);                                                \
  }                                                              \
  __device__ __forceinline__ void kb_##name(const A& a)
#define KINL __device__ __forceinline__
#define KCTXP
#define KCTXA
#define KTID ((int)threadIdx.x)
#define KBID ((int)blockIdx.x)
#define KNT ((int)blockDim.x)
#define KSYNC() __syncthreads()
#define KSHFL_DOWN(v, d) __shfl_down_sync(0xffffffffu, (v), (d))
#define KSHFL(v, src) __shfl_sync(0xffffffffu, (v), (src))
#define KSHFL_XOR(v, m) __shfl_xor_sync(0xffffffffu, (v), (m))
#define KSHFL_XOR_U(v, m) __shfl_xor_sync(0xffffffffu, (v), (m))
#define KSHARED(T, name, n) __shared__ T name[n]
#define KLOAD64(p) (*(const unsigned long long*)(p))
#define KLOAD32(p) (*(const unsigned*)(p))
#define KLOAD16(p) (*(const unsigned short*)(p))
#define KF4 float4
#define KLOADF4(p) (*(const float4*)(p))
#define KF4ZERO make_float4(0.0f, 0.0f, 0.0f, 0.0f)
#define KFMA(a, b, c) fmaf((a), (b), (c))
#define KBITS2F(u) __uint_as_float(u)
#define KUNROLL _Pragma("unroll")
#define KNOUNROLL _Pragma("unroll 1")

#include "ink2_kernels.inc"
#include "ink2_packed_prefill.cuh"
#include "ink2_decode_experts.cuh"
#include "ink2_volta.cuh"
#include "ink2_flash_tc.cuh"

#ifdef INK2_WITH_NVFP4_TC
bool ink2_nvfp4_available();
cudaError_t ink2_nvfp4_experts(const ExpMArgs& a, bool gate_up, cudaStream_t stream);
#endif
#include "ink2_fast2_gen.inc"  // fast kernels, second set

namespace {

static bool env_volta_path() {
  const char* v = getenv("YSKN_VOLTA_PATH");
  return v && v[0] && v[0] != '0';
}

struct CudaBackend : Backend {
  int dev_id = 0;
  bool use_volta = false;
  int max_block_cache[KID_COUNT] = {};
  size_t used = 0;
  bool failed = false;
  int multiprocessors = 0;
  size_t draft_l2_bytes = 0;

  void bind_dev() const { cudaSetDevice(dev_id); }

  ~CudaBackend() override {
    bind_dev();
    if (stream) cudaStreamDestroy(stream);
  }
  int device_id() override { return dev_id; }
  bool volta_path() override { return use_volta; }

  bool set_draft_l2(int mib) override {
#if defined(__HIP_PLATFORM_AMD__)
    (void)mib;
    draft_l2_bytes = 0;
    return mib == 0;
#else
    bind_dev();
    if (!mib) {
      draft_l2_bytes = 0;
      return true;
    }
    int window = 0;
    size_t reserved = 0;
    if (cudaDeviceGetAttribute(&window, cudaDevAttrMaxAccessPolicyWindowSize, dev_id) != cudaSuccess ||
        cudaDeviceGetLimit(&reserved, cudaLimitPersistingL2CacheSize) != cudaSuccess ||
        window <= 0 || !reserved) return false;
    size_t bytes = static_cast<size_t>(mib) << 20;
    if (reserved < bytes) bytes = reserved;
    if (static_cast<size_t>(window) < bytes) bytes = static_cast<size_t>(window);
    draft_l2_bytes = bytes;
    return true;
#endif
  }
  int packed_prompt = 0;  // 0 off, 1 TC GEMM (BF16 on sm_80+, FP16 WMMA on Volta), 2 legacy scalar prompt_packed
  bool set_packed_prompt(int mode) override {
    bind_dev();
    if (mode < 0 || mode > 2) return false;
    if (mode && !multiprocessors) {
      if (cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, dev_id) != cudaSuccess) return false;
    }
    packed_prompt = mode;
    return true;
  }
  std::string err;
  cudaStream_t stream = nullptr;  // every kernel runs here; copies use the default stream, which waits for it
  void* native_stream() override { return stream; }  // the image tower (ink2_vision.cu) queues its work here too

  void fail(const char* what, cudaError_t e) {
    if (failed) return;
    failed = true;
    char msg[300];
    snprintf(msg, sizeof msg, "cuda backend (dev %d): %s: %s", dev_id, what, cudaGetErrorString(e));
    err = msg;
  }
  const char* name() override { return "cuda"; }
  int sm_count() override {
    bind_dev();
    int n = 0;
    cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev_id);
    return n;
  }
  void* alloc(size_t bytes) override {
    bind_dev();
    size_t n = (bytes + 255) & ~(size_t)255;
    if (n == 0) n = 256;
    void* p = nullptr;
    cudaError_t e = cudaMalloc(&p, n);
    if (e != cudaSuccess) {
      fail("cudaMalloc", e);
      return nullptr;
    }
    e = cudaMemset(p, 0, n);
    if (e != cudaSuccess) fail("cudaMemset", e);
    used += n;
    return p;
  }
  void release(void* p) override {
    if (!p) return;
    bind_dev();
    cudaFree(p);
  }
  void upload(void* dst, const void* src, size_t bytes) override {
    bind_dev();
    cudaError_t e = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream);
    if (e == cudaSuccess) e = cudaStreamSynchronize(stream);
    if (e != cudaSuccess) fail("cudaMemcpy to device", e);
  }
  void download(void* dst, const void* src, size_t bytes) override {
    bind_dev();
    cudaError_t e = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, stream);
    if (e == cudaSuccess) e = cudaStreamSynchronize(stream);
    if (e != cudaSuccess) fail("cudaMemcpy to host", e);
  }
  void zero(void* dst, size_t bytes) override {
    bind_dev();
    cudaError_t e = cudaMemsetAsync(dst, 0, bytes, stream);
    if (e != cudaSuccess) fail("cudaMemset", e);
  }
  void sync() override {
    bind_dev();
    cudaError_t e = cudaStreamSynchronize(stream);
    if (e != cudaSuccess) fail("cudaStreamSynchronize", e);
  }
  void run(int kid, const void* args, int grid, int block) override {
    if (failed) return;
    bind_dev();
#if !defined(__HIP_PLATFORM_AMD__)
    if (kid == KID_dfold && draft_l2_bytes) {
      const auto& a = *static_cast<const DFoldArgs*>(args);
      const void* weights = a.fp ? static_cast<const void*>(a.fp) : a.f16 ? static_cast<const void*>(a.f16) : a.f32;
      const int bits = a.fp ? (a.fpfmt == INK2_DFMT_Q3 ? 3 : a.fpfmt == INK2_DFMT_NVFP4 ? 4 : 8) : a.f16 ? 16 : 32;
      const size_t bytes = static_cast<size_t>(a.V) * a.rank * bits / 8;
      cudaLaunchAttribute attr{};
      attr.id = cudaLaunchAttributeAccessPolicyWindow;
      auto& policy = attr.val.accessPolicyWindow;
      policy.base_ptr = const_cast<void*>(weights);
      policy.num_bytes = bytes < draft_l2_bytes ? bytes : draft_l2_bytes;
      policy.hitRatio = 1.0f;
      policy.hitProp = cudaAccessPropertyPersisting;
      policy.missProp = cudaAccessPropertyNormal;
      cudaLaunchConfig_t cfg{};
      cfg.gridDim = dim3(grid);
      cfg.blockDim = dim3(block);
      cfg.stream = stream;
      cfg.attrs = &attr;
      cfg.numAttrs = 1;
      cudaError_t error = cudaLaunchKernelEx(&cfg, kk_dfold, a);
      if (error != cudaSuccess) fail("drafter cache hint", error);
      return;
    }
#endif
    if (packed_prompt == 1 &&
        (kid == KID_pgemvcm || kid == KID_pgemvcm8 || kid == KID_pgemvcm4 || kid == KID_pgemvcm2 ||
         kid == KID_pgemvc || kid == KID_pgemvc8 || kid == KID_pgemvc4 || kid == KID_pgemvc2 ||
         kid == KID_pgemv || kid == KID_pgemvw || kid == KID_pgemvn ||
         kid == KID_gemvcm || kid == KID_gemvm || kid == KID_gemvwm)) {
      const auto& a = *static_cast<const GemvArgs*>(args);
      int total_ntiles = 0;
      if (packed_prompt_tc_shape(a, total_ntiles)) {
        const int total_mtiles = (a.nrhs + pp_bm - 1) / pp_bm;
        if (use_volta) {
          ink2_volta::prompt_packed_tc_volta<<<dim3(total_mtiles, total_ntiles), 256, 0, stream>>>(a);
        } else {
          prompt_packed_tc<<<dim3(total_mtiles, total_ntiles), 256, 0, stream>>>(a);
        }
        cudaError_t error = cudaGetLastError();
        if (error != cudaSuccess) fail("packed prompt TC product", error);
        return;
      }
    }
    if (packed_prompt == 2 && (kid == KID_pgemvcm || kid == KID_pgemvcm8 || kid == KID_pgemvcm4 || kid == KID_pgemvcm2)) {
      auto a = *static_cast<const GemvArgs*>(args);
      if (packed_prompt_shape(a, block)) {
        int groups = a.nrhs / prompt_in;
        a.blocks = a.total_rows / prompt_out;
        if (a.blocks > 0) {
          int tiles = (2 * multiprocessors + groups - 1) / groups;
          if (tiles > a.blocks) tiles = a.blocks;
          prompt_packed<<<tiles * groups, block, 0, stream>>>(a);
          cudaError_t error = cudaGetLastError();
          if (error != cudaSuccess) fail("packed prompt product", error);
          return;
        }
      }
    }
    if (kid == KID_exp2m || kid == KID_exp2s) {
      const auto& a = *static_cast<const ExpMArgs*>(args);
      if (a.register_down && a.fmt == INK2_FMT_NVFP4 && a.cols == 1152 && a.rows % 16 == 0) {
        decode_expert_down<<<dim3(a.rows / 16, a.expert_slots), 256, 0, stream>>>(a);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) fail("short expert down projection", err);
        return;
      }
    }
    if (use_volta && (kid == KID_exp13cm || kid == KID_exp2m)) {
      const auto& a = *static_cast<const ExpMArgs*>(args);
      if (a.input_rows > 0 && a.expert_slots > 0 && a.cols % 64 == 0 && a.rows > 0) {
        cudaError_t err = ink2_volta::launch_exp_wmma_volta(a, kid == KID_exp13cm, stream);
        if (err != cudaSuccess) fail("Volta WMMA expert product", err);
        return;
      }
    }
#ifdef INK2_WITH_NVFP4_TC
    if (!use_volta && (kid == KID_exp13cm || kid == KID_exp2m)) {
      const auto& a = *static_cast<const ExpMArgs*>(args);
      if (a.nvfp4_planes && a.fmt == INK2_FMT_NVFP4 && a.cols % 64 == 0 && a.rows % 8 == 0) {
        cudaError_t err = ink2_nvfp4_experts(a, kid == KID_exp13cm, stream);
        if (err != cudaSuccess) fail("NVFP4 expert product", err);
        return;
      }
    }
#endif
    if (kid == KID_attn_flash && static_cast<const AttnArgs*>(args)->flash_tc) {
      if (!ink2_flash_tc_launch(*static_cast<const AttnArgs*>(args), grid, stream, use_volta))
        fail("flash attention", cudaErrorInvalidValue);
      cudaError_t error = cudaGetLastError();
      if (error != cudaSuccess) fail("flash attention (tensor cores)", error);
      return;
    }
    if (use_volta) {
      if (kid == KID_pgemvc || kid == KID_pgemvc8 || kid == KID_pgemvc4 || kid == KID_pgemvc2) {
        const auto& a = *static_cast<const GemvArgs*>(args);
        if (ink2_volta::volta_pgemvc_dp4a_ok(a, block)) {
          if (kid == KID_pgemvc) ink2_volta::volta_pgemvc_dp4a<16><<<grid, block, 0, stream>>>(a);
          else if (kid == KID_pgemvc8) ink2_volta::volta_pgemvc_dp4a<8><<<grid, block, 0, stream>>>(a);
          else if (kid == KID_pgemvc4) ink2_volta::volta_pgemvc_dp4a<4><<<grid, block, 0, stream>>>(a);
          else ink2_volta::volta_pgemvc_dp4a<2><<<grid, block, 0, stream>>>(a);
          cudaError_t error = cudaGetLastError();
          if (error != cudaSuccess) fail("Volta dp4a pgemvc", error);
          return;
        }
      } else if (kid == KID_gemvc && block <= 384) {
        const auto& a = *static_cast<const GemvArgs*>(args);
        ink2_volta::volta_gemvc_h2<<<grid, block, 0, stream>>>(a);
        cudaError_t error = cudaGetLastError();
        if (error != cudaSuccess) fail("Volta half2 gemvc", error);
        return;
      }
    }
    if (pdl && f2on && ink2_f2_run(kid, args, grid, block, stream, pdl, f2)) {  // fast kernels, second set
      cudaError_t e = cudaGetLastError();
      if (e != cudaSuccess) fail("kernel launch (second set)", e);
      return;
    }
    switch (kid) {
#define X(name, A)                                   \
  case KID_##name:                                   \
    launch(kk_##name, *(const A*)args, grid, block); \
    break;
      INK2_KERNEL_LIST(X)
#undef X
      default:
        break;
    }
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) fail("kernel launch", e);
  }
  int max_block(int kid) override {
    if (kid < 0 || kid >= KID_COUNT) return 0;
    if (max_block_cache[kid] == 0) {
      bind_dev();
      cudaFuncAttributes fa{};
      cudaError_t e = cudaErrorInvalidValue;
      switch (kid) {
#define X(name, A)                                   \
  case KID_##name:                                   \
    e = cudaFuncGetAttributes(&fa, kk_##name);       \
    break;
        INK2_KERNEL_LIST(X)
#undef X
        default:
          break;
      }
      max_block_cache[kid] = e == cudaSuccess ? fa.maxThreadsPerBlock : 256;
    }
    return max_block_cache[kid];
  }
  size_t bytes_allocated() override { return used; }
  bool device_memory(long long* free_bytes, long long* total_bytes) override {
    bind_dev();
    size_t f = 0, t = 0;
    if (cudaMemGetInfo(&f, &t) != cudaSuccess) return false;
    if (free_bytes) *free_bytes = (long long)f;
    if (total_bytes) *total_bytes = (long long)t;
    return true;
  }
  const char* error() override { return failed ? err.c_str() : nullptr; }

  bool graph_supported() override { return true; }
#ifdef INK2_WITH_NVFP4_TC
  bool supports_nvfp4_prefill() override {
    if (use_volta) return false;
    bind_dev();
    return ink2_nvfp4_available();
  }
#endif
  void graph_begin() override {
    bind_dev();
    cudaError_t e = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
    if (e != cudaSuccess) fail("cudaStreamBeginCapture", e);
  }
  void* graph_end() override {
    bind_dev();
    cudaGraph_t graph = nullptr;
    cudaError_t e = cudaStreamEndCapture(stream, &graph);
    if (e != cudaSuccess) {
      fail("cudaStreamEndCapture", e);
      return nullptr;
    }
    cudaGraphExec_t exec = nullptr;
    e = cudaGraphInstantiate(&exec, graph, 0);
    cudaGraphDestroy(graph);
    if (e != cudaSuccess) {
      fail("cudaGraphInstantiate", e);
      return nullptr;
    }
    return exec;
  }
  void graph_launch(void* g) override {
    bind_dev();
    cudaError_t e = cudaGraphLaunch((cudaGraphExec_t)g, stream);
    if (e != cudaSuccess) fail("cudaGraphLaunch", e);
  }
  void graph_free(void* g) override {
    bind_dev();
    if (g) cudaGraphExecDestroy((cudaGraphExec_t)g);
  }
  // fast kernels (ink2_fast.cu)
  bool pdl = false;  // launch with programmatic stream serialization (sm_90 and later)
  template <class A>
  void launch(void (*k)(A), const A& a, int grid, int block) {
#if defined(__HIP_PLATFORM_AMD__)
    k<<<grid, block, 0, stream>>>(a);
#else
    if (!pdl) {
      k<<<grid, block, 0, stream>>>(a);
      return;
    }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned)grid);
    cfg.blockDim = dim3((unsigned)block);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    cudaLaunchKernelEx(&cfg, k, a);
#endif
  }
  // Only when the code that runs was compiled for sm_90 or later (it then has the griddepcontrol prologue): a library
  // with PTX for an older target compiled at load time on a new card must not be launched as dependents.
  bool set_pdl(bool on) override {
    bind_dev();
#if defined(__HIP_PLATFORM_AMD__)
    (void)on;
    pdl = false;
    return false;
#else
    if (use_volta) {
      pdl = false;
      return false;
    }
    int maj = 0;
    cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev_id);
    cudaFuncAttributes fa{};
    bool code90 = cudaFuncGetAttributes(&fa, kk_norm) == cudaSuccess && fa.ptxVersion >= 90 && ink2_fast_ptx_version() >= 90;
    cudaGetLastError();
    pdl = on && maj >= 9 && code90;
    return pdl;
#endif
  }
  int fast_cc = -1;
  int fast_level() override {
    bind_dev();
    if (fast_cc < 0) fast_cc = ink2_fast_probe();
    return fast_cc;
  }
  void run_fast(int fid, const void* args, int grid, int block, int smem) override {
    if (failed) return;
    bind_dev();
    int rc = ink2_fast_run(fid, args, grid, block, smem, stream, pdl);
    if (rc) fail("fast kernel launch", (cudaError_t)rc);
  }
  int fast_smem() override {
    bind_dev();
    return fast_level() ? ink2_fast_smem_max() : 0;
  }
  // fast kernels, second set (ink2_fast2_gen.inc)
  F2Opts f2 = {};
  bool f2on = false;
  void set_f2(const F2Opts* o) override {
    bind_dev();
    f2 = o ? *o : F2Opts{};
    f2on = o != nullptr;
    ink2_fast_set_f2(o);
  }
  int run_f2(int fid, const void* args, int grid, int block) override {
    if (failed) return 0;
    bind_dev();
    int rc = ink2_f2_run_own(fid, args, grid, block, stream, pdl, f2);
    if (rc) fail("kernel launch (second set)", (cudaError_t)rc);
    return rc;
  }
  int f2_gemvm_block() override {
    bind_dev();
    return ink2_f2_gemvm_max_block();
  }
};

// ============================================================================
// 2-GPU Tensor Parallelism AllReduce kernels (Mode 1 same-GPU, Mode 2 P2P)
// ============================================================================
__global__ void kk_tp_allreduce_same_gpu(float* __restrict__ a, float* __restrict__ b, size_t n) {
  const size_t n4 = n >> 2;
  const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t stride = (size_t)gridDim.x * blockDim.x;
  float4* a4 = reinterpret_cast<float4*>(a);
  float4* b4 = reinterpret_cast<float4*>(b);
  for (size_t i = tid; i < n4; i += stride) {
    const float4 va = a4[i];
    const float4 vb = b4[i];
    const float4 s = make_float4(va.x + vb.x, va.y + vb.y, va.z + vb.z, va.w + vb.w);
    a4[i] = s;
    b4[i] = s;
  }
  for (size_t i = (n4 << 2) + tid; i < n; i += stride) {
    const float s = a[i] + b[i];
    a[i] = s;
    b[i] = s;
  }
}

__global__ void kk_tp_p2p_pull_add(float* __restrict__ dst, const float* __restrict__ local_src,
                                   const float* __restrict__ peer_src, size_t n) {
  const size_t n4 = n >> 2;
  const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t stride = (size_t)gridDim.x * blockDim.x;
  float4* d4 = reinterpret_cast<float4*>(dst);
  const float4* l4 = reinterpret_cast<const float4*>(local_src);
  const float4* p4 = reinterpret_cast<const float4*>(peer_src);
  for (size_t i = tid; i < n4; i += stride) {
    const float4 vl = l4[i];
    const float4 vp = p4[i];
    d4[i] = make_float4(__fadd_rn(vl.x, vp.x), __fadd_rn(vl.y, vp.y), __fadd_rn(vl.z, vp.z), __fadd_rn(vl.w, vp.w));
  }
  for (size_t i = (n4 << 2) + tid; i < n; i += stride) {
    dst[i] = __fadd_rn(local_src[i], peer_src[i]);
  }
}

__global__ void kk_tp_add_inplace(float* __restrict__ dst_inout, const float* __restrict__ peer_src, size_t n) {
  const size_t n4 = n >> 2;
  const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t stride = (size_t)gridDim.x * blockDim.x;
  float4* d4 = reinterpret_cast<float4*>(dst_inout);
  const float4* p4 = reinterpret_cast<const float4*>(peer_src);
  for (size_t i = tid; i < n4; i += stride) {
    const float4 vl = d4[i];
    const float4 vp = p4[i];
    d4[i] = make_float4(__fadd_rn(vl.x, vp.x), __fadd_rn(vl.y, vp.y), __fadd_rn(vl.z, vp.z), __fadd_rn(vl.w, vp.w));
  }
  for (size_t i = (n4 << 2) + tid; i < n; i += stride) {
    dst_inout[i] = __fadd_rn(dst_inout[i], peer_src[i]);
  }
}

__global__ void kk_tp_copy_f32(float* __restrict__ dst, const float* __restrict__ src, size_t n) {
  const size_t n4 = n >> 2;
  const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t stride = (size_t)gridDim.x * blockDim.x;
  float4* d4 = reinterpret_cast<float4*>(dst);
  const float4* s4 = reinterpret_cast<const float4*>(src);
  for (size_t i = tid; i < n4; i += stride) d4[i] = s4[i];
  for (size_t i = (n4 << 2) + tid; i < n; i += stride) dst[i] = src[i];
}

}  // namespace

struct Ink2TpComm {
  static constexpr int kChunks = 8;
  int dev0 = 0, dev1 = 0;
  int mode = 3;  // 1 = same-GPU zero-copy, 2 = physical P2P pull-add, 3 = pinned-host fallback
  bool legacy_host = false;
  bool mapped_zc = false;
  cudaStream_t s0 = nullptr, s1 = nullptr;
  cudaStream_t s0_d2h = nullptr, s0_h2d = nullptr, s1_d2h = nullptr, s1_h2d = nullptr;
  cudaEvent_t ev0 = nullptr, ev1 = nullptr, ev0_b = nullptr, ev1_b = nullptr;
  cudaEvent_t ev0_d2h[kChunks]{}, ev0_h2d[kChunks]{}, ev1_d2h[kChunks]{}, ev1_h2d[kChunks]{};
  float *tmp0 = nullptr, *tmp1 = nullptr;
  float *h0 = nullptr, *h1 = nullptr;
  float *d_h0_r0 = nullptr, *d_h1_r0 = nullptr, *d_h0_r1 = nullptr, *d_h1_r1 = nullptr;
  size_t cap_floats = 0;
};

Ink2TpComm* ink2_tp_comm_create(int dev0, void* stream0, int dev1, void* stream1, size_t max_floats, int p2p_opt,
                                int* mode_out, char* err, int err_cap) {
  Ink2TpComm* c = new Ink2TpComm();
  c->dev0 = dev0;
  c->dev1 = dev1;
  c->s0 = reinterpret_cast<cudaStream_t>(stream0);
  c->s1 = reinterpret_cast<cudaStream_t>(stream1);
  c->cap_floats = max_floats > 256 ? max_floats : 256;
  {
    const char* le = std::getenv("YASAKANI_INK2_TP_HOST_LEGACY");
    c->legacy_host = (le && le[0] && std::atoi(le) != 0);
  }

  cudaError_t e = cudaSuccess;
  cudaSetDevice(dev0);
  e = cudaEventCreateWithFlags(&c->ev0, cudaEventDisableTiming);
  if (e == cudaSuccess) e = cudaEventCreateWithFlags(&c->ev0_b, cudaEventDisableTiming);
  if (e == cudaSuccess) {
    cudaSetDevice(dev1);
    e = cudaEventCreateWithFlags(&c->ev1, cudaEventDisableTiming);
    if (e == cudaSuccess) e = cudaEventCreateWithFlags(&c->ev1_b, cudaEventDisableTiming);
  }
  if (e != cudaSuccess) {
    snprintf(err, err_cap, "tp comm: event create (%s)", cudaGetErrorString(e));
    ink2_tp_comm_destroy(c);
    return nullptr;
  }

  if (p2p_opt == 0) {
    c->mode = 3;
  } else if (dev0 == dev1) {
    c->mode = 1;
  } else {
    int can01 = 0, can10 = 0;
    cudaDeviceCanAccessPeer(&can01, dev0, dev1);
    cudaDeviceCanAccessPeer(&can10, dev1, dev0);
    bool p2p_ok = false;
    if (can01 && can10) {
      cudaSetDevice(dev0);
      cudaError_t e0 = cudaDeviceEnablePeerAccess(dev1, 0);
      if (e0 == cudaErrorPeerAccessAlreadyEnabled) { cudaGetLastError(); e0 = cudaSuccess; }
      cudaSetDevice(dev1);
      cudaError_t e1 = cudaDeviceEnablePeerAccess(dev0, 0);
      if (e1 == cudaErrorPeerAccessAlreadyEnabled) { cudaGetLastError(); e1 = cudaSuccess; }
      p2p_ok = (e0 == cudaSuccess && e1 == cudaSuccess);
    }
    c->mode = p2p_ok ? 2 : 3;
  }

  const size_t bytes = c->cap_floats * sizeof(float);
  if (c->mode == 2 || c->mode == 3) {
    cudaSetDevice(dev0);
    e = cudaMalloc(&c->tmp0, bytes);
    if (e == cudaSuccess) {
      cudaSetDevice(dev1);
      e = cudaMalloc(&c->tmp1, bytes);
    }
    if (e != cudaSuccess) {
      cudaGetLastError();
      if (c->tmp0) { cudaSetDevice(dev0); cudaFree(c->tmp0); c->tmp0 = nullptr; }
      if (c->tmp1) { cudaSetDevice(dev1); cudaFree(c->tmp1); c->tmp1 = nullptr; }
      if (c->mode == 2) c->mode = 3;
    }
  }
  if (c->mode == 3) {
    int m0 = 0, m1 = 0;
    cudaDeviceGetAttribute(&m0, cudaDevAttrCanMapHostMemory, dev0);
    cudaDeviceGetAttribute(&m1, cudaDevAttrCanMapHostMemory, dev1);
    cudaSetDevice(dev0);
    bool want_zc = (m0 && m1);
    {
      const char* ze = std::getenv("YASAKANI_INK2_TP_HOST_ZC");
      if (ze && ze[0] && std::atoi(ze) == 0) want_zc = false;
    }
    if (want_zc) {
      e = cudaHostAlloc(&c->h0, bytes, cudaHostAllocMapped | cudaHostAllocPortable);
      if (e == cudaSuccess) e = cudaHostAlloc(&c->h1, bytes, cudaHostAllocMapped | cudaHostAllocPortable);
      if (e == cudaSuccess) {
        cudaError_t g0 = cudaHostGetDevicePointer(&c->d_h0_r0, c->h0, 0);
        cudaError_t g1 = cudaHostGetDevicePointer(&c->d_h1_r0, c->h1, 0);
        cudaSetDevice(dev1);
        cudaError_t g2 = cudaHostGetDevicePointer(&c->d_h0_r1, c->h0, 0);
        cudaError_t g3 = cudaHostGetDevicePointer(&c->d_h1_r1, c->h1, 0);
        c->mapped_zc = (g0 == cudaSuccess && g1 == cudaSuccess && g2 == cudaSuccess && g3 == cudaSuccess);
        if (!c->mapped_zc) cudaGetLastError();
      } else {
        cudaGetLastError();
        if (c->h0) { cudaFreeHost(c->h0); c->h0 = nullptr; }
        if (c->h1) { cudaFreeHost(c->h1); c->h1 = nullptr; }
      }
    }
    if (!c->h0) {
      cudaSetDevice(dev0);
      e = cudaMallocHost(&c->h0, bytes);
      if (e == cudaSuccess) e = cudaMallocHost(&c->h1, bytes);
      if (e != cudaSuccess) {
        snprintf(err, err_cap, "tp comm: cudaMallocHost (%s)", cudaGetErrorString(e));
        ink2_tp_comm_destroy(c);
        return nullptr;
      }
    }
    if (!c->legacy_host && c->tmp0 && c->tmp1) {
      cudaSetDevice(dev0);
      cudaError_t se = cudaStreamCreateWithFlags(&c->s0_d2h, cudaStreamNonBlocking);
      if (se == cudaSuccess) se = cudaStreamCreateWithFlags(&c->s0_h2d, cudaStreamNonBlocking);
      for (int k = 0; k < Ink2TpComm::kChunks && se == cudaSuccess; ++k) {
        se = cudaEventCreateWithFlags(&c->ev0_d2h[k], cudaEventDisableTiming);
        if (se == cudaSuccess) se = cudaEventCreateWithFlags(&c->ev0_h2d[k], cudaEventDisableTiming);
      }
      if (se == cudaSuccess) {
        cudaSetDevice(dev1);
        se = cudaStreamCreateWithFlags(&c->s1_d2h, cudaStreamNonBlocking);
        if (se == cudaSuccess) se = cudaStreamCreateWithFlags(&c->s1_h2d, cudaStreamNonBlocking);
        for (int k = 0; k < Ink2TpComm::kChunks && se == cudaSuccess; ++k) {
          se = cudaEventCreateWithFlags(&c->ev1_d2h[k], cudaEventDisableTiming);
          if (se == cudaSuccess) se = cudaEventCreateWithFlags(&c->ev1_h2d[k], cudaEventDisableTiming);
        }
      }
      if (se != cudaSuccess) {
        cudaGetLastError();
        c->legacy_host = true;
      }
    }
  }
  if (mode_out) *mode_out = c->mode;
  return c;
}

void ink2_tp_comm_destroy(Ink2TpComm* c) {
  if (!c) return;
  cudaSetDevice(c->dev0);
  if (c->s0_d2h) { cudaStreamSynchronize(c->s0_d2h); cudaStreamDestroy(c->s0_d2h); }
  if (c->s0_h2d) { cudaStreamSynchronize(c->s0_h2d); cudaStreamDestroy(c->s0_h2d); }
  for (int k = 0; k < Ink2TpComm::kChunks; ++k) {
    if (c->ev0_d2h[k]) cudaEventDestroy(c->ev0_d2h[k]);
    if (c->ev0_h2d[k]) cudaEventDestroy(c->ev0_h2d[k]);
  }
  if (c->ev0) cudaEventDestroy(c->ev0);
  if (c->ev0_b) cudaEventDestroy(c->ev0_b);
  if (c->tmp0) cudaFree(c->tmp0);
  if (c->h0) cudaFreeHost(c->h0);
  if (c->h1) cudaFreeHost(c->h1);
  cudaSetDevice(c->dev1);
  if (c->s1_d2h) { cudaStreamSynchronize(c->s1_d2h); cudaStreamDestroy(c->s1_d2h); }
  if (c->s1_h2d) { cudaStreamSynchronize(c->s1_h2d); cudaStreamDestroy(c->s1_h2d); }
  for (int k = 0; k < Ink2TpComm::kChunks; ++k) {
    if (c->ev1_d2h[k]) cudaEventDestroy(c->ev1_d2h[k]);
    if (c->ev1_h2d[k]) cudaEventDestroy(c->ev1_h2d[k]);
  }
  if (c->ev1) cudaEventDestroy(c->ev1);
  if (c->ev1_b) cudaEventDestroy(c->ev1_b);
  if (c->tmp1) cudaFree(c->tmp1);
  delete c;
}

int ink2_tp_comm_allreduce_sum(Ink2TpComm* c, float* buf0, float* buf1, size_t n) {
  if (!c || n == 0) return 0;
  const int threads = 256;
  const size_t n4 = (n + 3) >> 2;
  int grid = (int)((n4 + threads - 1) / threads);
  if (grid < 1) grid = 1;
  if (grid > 1024) grid = 1024;

  if (c->mode == 1) {
    cudaSetDevice(c->dev0);
    cudaEventRecord(c->ev1, c->s1);
    cudaStreamWaitEvent(c->s0, c->ev1, 0);
    kk_tp_allreduce_same_gpu<<<grid, threads, 0, c->s0>>>(buf0, buf1, n);
    cudaEventRecord(c->ev0, c->s0);
    cudaStreamWaitEvent(c->s1, c->ev0, 0);
    return (int)cudaGetLastError();
  }
  if (c->mode == 2) {
    cudaSetDevice(c->dev0);
    cudaEventRecord(c->ev0, c->s0);
    cudaSetDevice(c->dev1);
    cudaEventRecord(c->ev1, c->s1);

    cudaSetDevice(c->dev0);
    cudaStreamWaitEvent(c->s0, c->ev1, 0);
    kk_tp_p2p_pull_add<<<grid, threads, 0, c->s0>>>(c->tmp0, buf0, buf1, n);
    cudaEventRecord(c->ev0_b, c->s0);

    cudaSetDevice(c->dev1);
    cudaStreamWaitEvent(c->s1, c->ev0, 0);
    kk_tp_p2p_pull_add<<<grid, threads, 0, c->s1>>>(c->tmp1, buf1, buf0, n);
    cudaEventRecord(c->ev1_b, c->s1);

    cudaSetDevice(c->dev0);
    cudaStreamWaitEvent(c->s0, c->ev1_b, 0);
    cudaMemcpyAsync(buf0, c->tmp0, n * sizeof(float), cudaMemcpyDeviceToDevice, c->s0);

    cudaSetDevice(c->dev1);
    cudaStreamWaitEvent(c->s1, c->ev0_b, 0);
    cudaMemcpyAsync(buf1, c->tmp1, n * sizeof(float), cudaMemcpyDeviceToDevice, c->s1);
    return (int)cudaGetLastError();
  }
  // Mode 3: pinned-host fallback (zero CPU arithmetic, zero CPU sync unless legacy_host).
  const size_t bytes = n * sizeof(float);
  if (!c->legacy_host && c->mapped_zc && bytes <= (64u << 10)) {
    // Small decode/verify buffer: zero-copy mapped host write + GPU pull-add (0 CPU sync, 0 DMA overhead).
    cudaSetDevice(c->dev0);
    kk_tp_copy_f32<<<grid, threads, 0, c->s0>>>(c->d_h0_r0, buf0, n);
    cudaEventRecord(c->ev0, c->s0);

    cudaSetDevice(c->dev1);
    kk_tp_copy_f32<<<grid, threads, 0, c->s1>>>(c->d_h1_r1, buf1, n);
    cudaEventRecord(c->ev1, c->s1);
    cudaStreamWaitEvent(c->s1, c->ev0, 0);
    kk_tp_add_inplace<<<grid, threads, 0, c->s1>>>(buf1, c->d_h0_r1, n);
    cudaEventRecord(c->ev1_b, c->s1);

    cudaSetDevice(c->dev0);
    cudaStreamWaitEvent(c->s0, c->ev1, 0);
    kk_tp_add_inplace<<<grid, threads, 0, c->s0>>>(buf0, c->d_h1_r0, n);
    cudaEventRecord(c->ev0_b, c->s0);
    cudaStreamWaitEvent(c->s0, c->ev1_b, 0);

    cudaSetDevice(c->dev1);
    cudaStreamWaitEvent(c->s1, c->ev0_b, 0);
    return (int)cudaGetLastError();
  }
  if (!c->legacy_host && c->tmp0 && c->tmp1 && c->s0_d2h && c->s1_d2h) {
    // Chunked full-duplex async DMA + GPU-side IEEE-754 add (0 CPU arithmetic, 0 CPU sync).
    const int K = (bytes >= (1u << 20)) ? Ink2TpComm::kChunks : 1;
    const size_t chunk = (((n + (size_t)K - 1) / (size_t)K) + 3u) & ~size_t(3);
    cudaSetDevice(c->dev0);
    cudaEventRecord(c->ev0, c->s0);
    cudaStreamWaitEvent(c->s0_d2h, c->ev0, 0);
    cudaStreamWaitEvent(c->s0_h2d, c->ev0, 0);
    cudaSetDevice(c->dev1);
    cudaEventRecord(c->ev1, c->s1);
    cudaStreamWaitEvent(c->s1_d2h, c->ev1, 0);
    cudaStreamWaitEvent(c->s1_h2d, c->ev1, 0);

    int last_k = 0;
    for (int k = 0; k < K; ++k) {
      const size_t off = (size_t)k * chunk;
      if (off >= n) break;
      const size_t cnt = (off + chunk <= n) ? chunk : (n - off);
      const size_t cb = cnt * sizeof(float);
      const size_t cn4 = (cnt + 3) >> 2;
      int cg = (int)((cn4 + threads - 1) / threads);
      if (cg < 1) cg = 1;
      if (cg > 1024) cg = 1024;
      last_k = k;

      cudaSetDevice(c->dev0);
      cudaMemcpyAsync(c->h0 + off, buf0 + off, cb, cudaMemcpyDeviceToHost, c->s0_d2h);
      cudaEventRecord(c->ev0_d2h[k], c->s0_d2h);

      cudaSetDevice(c->dev1);
      cudaMemcpyAsync(c->h1 + off, buf1 + off, cb, cudaMemcpyDeviceToHost, c->s1_d2h);
      cudaEventRecord(c->ev1_d2h[k], c->s1_d2h);

      cudaStreamWaitEvent(c->s1_h2d, c->ev0_d2h[k], 0);
      cudaMemcpyAsync(c->tmp1 + off, c->h0 + off, cb, cudaMemcpyHostToDevice, c->s1_h2d);
      cudaEventRecord(c->ev1_h2d[k], c->s1_h2d);
      cudaStreamWaitEvent(c->s1, c->ev1_h2d[k], 0);
      kk_tp_add_inplace<<<cg, threads, 0, c->s1>>>(buf1 + off, c->tmp1 + off, cnt);

      cudaSetDevice(c->dev0);
      cudaStreamWaitEvent(c->s0_h2d, c->ev1_d2h[k], 0);
      cudaMemcpyAsync(c->tmp0 + off, c->h1 + off, cb, cudaMemcpyHostToDevice, c->s0_h2d);
      cudaEventRecord(c->ev0_h2d[k], c->s0_h2d);
      cudaStreamWaitEvent(c->s0, c->ev0_h2d[k], 0);
      kk_tp_add_inplace<<<cg, threads, 0, c->s0>>>(buf0 + off, c->tmp0 + off, cnt);
    }
    // Ensure both host staging buffers are completely consumed before returning.
    cudaSetDevice(c->dev0);
    cudaStreamWaitEvent(c->s0, c->ev1_h2d[last_k], 0);
    cudaSetDevice(c->dev1);
    cudaStreamWaitEvent(c->s1, c->ev0_h2d[last_k], 0);
    return (int)cudaGetLastError();
  }
  // Legacy CPU fallback (opt-in via YASAKANI_INK2_TP_HOST_LEGACY=1 or OOM fallback).
  cudaSetDevice(c->dev0);
  cudaError_t e = cudaMemcpyAsync(c->h0, buf0, bytes, cudaMemcpyDeviceToHost, c->s0);
  if (e != cudaSuccess) return (int)e;
  cudaSetDevice(c->dev1);
  e = cudaMemcpyAsync(c->h1, buf1, bytes, cudaMemcpyDeviceToHost, c->s1);
  if (e != cudaSuccess) return (int)e;
  cudaSetDevice(c->dev0);
  e = cudaStreamSynchronize(c->s0);
  if (e != cudaSuccess) return (int)e;
  cudaSetDevice(c->dev1);
  e = cudaStreamSynchronize(c->s1);
  if (e != cudaSuccess) return (int)e;

  float* p0 = c->h0;
  float* p1 = c->h1;
  for (size_t i = 0; i < n; ++i) {
    const float v = p0[i] + p1[i];
    p0[i] = v;
    p1[i] = v;
  }

  cudaSetDevice(c->dev0);
  e = cudaMemcpyAsync(buf0, c->h0, bytes, cudaMemcpyHostToDevice, c->s0);
  if (e != cudaSuccess) return (int)e;
  cudaSetDevice(c->dev1);
  e = cudaMemcpyAsync(buf1, c->h1, bytes, cudaMemcpyHostToDevice, c->s1);
  return (int)e;
}

Backend* ink2_make_cuda_backend_dev(int device_id, char* errbuf, int err_cap) {
  int count = 0;
  cudaError_t e = cudaGetDeviceCount(&count);
  if (e != cudaSuccess || count < 1) {
    snprintf(errbuf, err_cap, "cuda backend: no device (%s)", cudaGetErrorString(e));
    return nullptr;
  }
  if (device_id < 0 || device_id >= count) {
    snprintf(errbuf, err_cap, "cuda backend: device %d out of range (0..%d)", device_id, count - 1);
    return nullptr;
  }
  e = cudaSetDevice(device_id);
  if (e == cudaSuccess) e = cudaFree(0);  // creates the context
  if (e != cudaSuccess) {
    snprintf(errbuf, err_cap, "cuda backend: cannot start device %d (%s)", device_id, cudaGetErrorString(e));
    return nullptr;
  }
  CudaBackend* b = new CudaBackend();
  b->dev_id = device_id;
  e = cudaStreamCreate(&b->stream);
  if (e != cudaSuccess) {
    snprintf(errbuf, err_cap, "cuda backend: cudaStreamCreate (%s)", cudaGetErrorString(e));
    delete b;
    return nullptr;
  }
#if defined(__HIP_PLATFORM_AMD__)
  b->use_volta = true;
#else
  int maj = 0, mnr = 0;
  cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, device_id);
  cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, device_id);
  cudaFuncAttributes fa{};
  int ptx_ver = (cudaFuncGetAttributes(&fa, kk_norm) == cudaSuccess) ? fa.ptxVersion : 0;
  cudaGetLastError();
  b->use_volta = env_volta_path() || (maj * 10 + mnr < 80) || (ptx_ver > 0 && ptx_ver < 80);
#endif
  return b;
}

Backend* ink2_make_cuda_backend(char* errbuf, int err_cap) {
  return ink2_make_cuda_backend_dev(0, errbuf, err_cap);
}

int ink2_cuda_nvfp4_prompt() {
  if (env_volta_path()) return 0;
#ifdef INK2_WITH_NVFP4_TC
  return ink2_nvfp4_available() ? 1 : 0;
#else
  return 0;
#endif
}
