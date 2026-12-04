// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
//
// Which GPUs the engine runs on, and whether the optional sm_90+ features may be used.
//
// The release DLL carries machine code for sm_86 (RTX 30), sm_89 (RTX 40) and sm_120 (RTX 50). Programmatic dependent
// launch (griddepcontrol) and the bulk L2 prefetch (cp.async.bulk.prefetch) exist only from compute capability 9.0, so the
// sm_86 / sm_89 code is built without them (pdl.cuh, q35_kernels.cu) and the host must not ask for them there. The switch
// follows the code the GPU actually runs (the PTX version of a probe kernel), not the GPU's compute capability alone: code
// built for an older architecture and JIT-compiled for a newer GPU has no griddepcontrol either.
#include "gpu_caps.hpp"
#include <cuda_runtime.h>
#include <atomic>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace yskn {
namespace {
__global__ void gpu_caps_probe_kernel() {}   // never launched; only its attributes are read

// -1: no GPU opened yet; 1: every GPU opened in this process runs sm_90+ code; 0: at least one does not.
std::atomic<int> g_sm90{-1};
// -1: unset; 1: Volta path active (sm_70/ptx<80 or YSKN_VOLTA_PATH=1); 0: sm_80+ native path.
std::atomic<int> g_volta{-1};

bool volta_env_forced() {
  const char* e = std::getenv("YSKN_VOLTA_PATH");
  return e && e[0] && std::atoi(e) != 0;
}

std::string cuda_error(cudaError_t e) { return std::string(cudaGetErrorName(e)) + ": " + cudaGetErrorString(e); }
}  // namespace

void select_gpu(int device) {
  cudaError_t e = cudaSetDevice(device);
  if (e != cudaSuccess) throw std::runtime_error("GPU device " + std::to_string(device) + " cannot be used (" + cuda_error(e) + ")");
  cudaDeviceProp p{};
  e = cudaGetDeviceProperties(&p, device);
  if (e != cudaSuccess) throw std::runtime_error("GPU device " + std::to_string(device) + " cannot be used (" + cuda_error(e) + ")");
#if defined(__HIP_PLATFORM_AMD__)
  if (p.warpSize != 32) {
    throw std::runtime_error("this AMD GPU (" + std::string(p.name) + ", warpSize=" + std::to_string(p.warpSize) +
                             ") is not Wave32; YASAKANI HIP requires RDNA 3/4 (gfx11xx/gfx12xx) Wave32.");
  }
  g_sm90.store(0, std::memory_order_relaxed);
  g_volta.store(1, std::memory_order_relaxed);
  return;
#else
  const std::string gpu = std::string(p.name) + " (compute capability " + std::to_string(p.major) + "." + std::to_string(p.minor) + ")";
  if (p.major * 10 + p.minor < 70)
    throw std::runtime_error("this GPU is not supported: " + gpu + ". YASAKANI needs compute capability 7.0 (Volta V100) or newer.");
  cudaFuncAttributes fa{};
  e = cudaFuncGetAttributes(&fa, gpu_caps_probe_kernel);
  if (e != cudaSuccess) {
    (void)cudaGetLastError();   // clear the (non-sticky) error
    throw std::runtime_error("this build of the engine has no GPU code for " + gpu + " (" + cuda_error(e) + "). Build with "
                             "-DCMAKE_CUDA_ARCHITECTURES=70 for Volta V100, 86;89;120 for RTX 30/40/50 or 121 for RTX Spark / GB10.");
  }
  const bool forced = volta_env_forced();
  const int volta = (forced || fa.ptxVersion < 80 || (p.major * 10 + p.minor) < 80) ? 1 : 0;
  const int sm90 = (!volta && fa.ptxVersion >= 90) ? 1 : 0;
  int cur = g_sm90.load();
  while (!g_sm90.compare_exchange_weak(cur, cur == 0 ? 0 : sm90)) {}
  int vcur = g_volta.load();
  while (!g_volta.compare_exchange_weak(vcur, vcur == 1 ? 1 : volta)) {}
#endif
}

bool gpu_sm90_features() {
#if defined(__HIP_PLATFORM_AMD__)
  return false;
#else
  return g_sm90.load(std::memory_order_relaxed) == 1;
#endif
}

bool gpu_volta_path() {
#if defined(__HIP_PLATFORM_AMD__)
  return true;
#else
  if (volta_env_forced()) return true;
  const int v = g_volta.load(std::memory_order_relaxed);
  if (v >= 0) return v == 1;
  cudaFuncAttributes fa{};
  if (cudaFuncGetAttributes(&fa, gpu_caps_probe_kernel) == cudaSuccess) {
    return fa.ptxVersion < 80;
  }
  (void)cudaGetLastError();
  return false;
#endif
}

void gpu_code_arch(int* ptx, int* sass) {
#if defined(__HIP_PLATFORM_AMD__)
  if (ptx) *ptx = 70;
  if (sass) *sass = 70;
#else
  cudaFuncAttributes fa{};
  const cudaError_t e = cudaFuncGetAttributes(&fa, gpu_caps_probe_kernel);
  if (e != cudaSuccess) { (void)cudaGetLastError(); throw std::runtime_error("gpu_code_arch: " + cuda_error(e)); }
  if (ptx) *ptx = fa.ptxVersion;
  if (sass) *sass = fa.binaryVersion;
#endif
}
}  // namespace yskn
