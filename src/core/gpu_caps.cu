// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
#include "gpu_caps.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace yskn::core {
namespace {

__global__ void yskn_core_caps_probe_kernel() {}

bool env_flag_enabled(const char* name) noexcept {
  const char* v = std::getenv(name);
  return v && v[0] && std::atoi(v) != 0;
}

std::string format_cuda_error(cudaError_t e) {
  const char* nm = cudaGetErrorName(e);
  const char* ds = cudaGetErrorString(e);
  return std::string(nm ? nm : "cudaError") + ": " + (ds ? ds : "unknown");
}

struct ScopedDeviceRestore {
  int prev = -1;
  bool changed = false;

  explicit ScopedDeviceRestore(int target) noexcept {
    if (cudaGetDevice(&prev) == cudaSuccess && prev != target) {
      if (cudaSetDevice(target) == cudaSuccess) {
        changed = true;
      } else {
        (void)cudaGetLastError();
      }
    }
  }
  ~ScopedDeviceRestore() noexcept {
    if (changed && prev >= 0) {
      (void)cudaSetDevice(prev);
    }
  }
};

std::mutex& caps_mu() {
  static std::mutex m;
  return m;
}

std::unordered_map<int, std::unique_ptr<DeviceCaps>>& caps_map() {
  static std::unordered_map<int, std::unique_ptr<DeviceCaps>> m;
  return m;
}

std::unique_ptr<DeviceCaps> probe_device_caps(int device_id) {
  auto c = std::make_unique<DeviceCaps>();
  c->device_id = device_id;

  cudaDeviceProp p{};
  const cudaError_t pe = cudaGetDeviceProperties(&p, device_id);
  if (pe != cudaSuccess) {
    (void)cudaGetLastError();
    throw std::runtime_error("GPU device " + std::to_string(device_id) +
                             " properties query failed (" + format_cuda_error(pe) + ")");
  }

  std::strncpy(c->name, p.name, sizeof(c->name) - 1);
  c->name[sizeof(c->name) - 1] = '\0';
  c->sm_count = p.multiProcessorCount;
  c->warp_size = p.warpSize;
  c->integrated = (p.integrated != 0);
  c->pci_bus[0] = p.pciDomainID;
  c->pci_bus[1] = p.pciBusID;
  c->pci_bus[2] = p.pciDeviceID;
  std::memcpy(c->uuid, p.uuid.bytes, sizeof(c->uuid));

#if defined(__HIP_PLATFORM_AMD__) || defined(YSKN_HIP)
  c->backend = BackendKind::Hip;
  c->sm_arch = 0;
  c->code_arch = 0;
  c->sass_arch = 0;
  c->amd_sim_path = true;
  c->volta_path = true;
  c->has_sm80 = false;
  c->has_sm90_pdl = false;
  c->has_nvfp4_tc = false;
  size_t smem = p.sharedMemPerBlock;
  if (smem == 0) smem = kAmdLdsLimitBytes;
  c->max_smem_optin = std::min<size_t>(smem, kAmdLdsLimitBytes);
#else
  c->backend = BackendKind::Cuda;
  c->sm_arch = p.major * 10 + p.minor;

  {
    ScopedDeviceRestore guard(device_id);
    cudaFuncAttributes fa{};
    if (cudaFuncGetAttributes(&fa, yskn_core_caps_probe_kernel) == cudaSuccess) {
      c->code_arch = fa.ptxVersion;
      c->sass_arch = fa.binaryVersion;
    } else {
      (void)cudaGetLastError();
    }
  }

#if defined(YSKN_FORCE_AMD_SIM_PATH)
  const bool amd_sim_compile = true;
#else
  const bool amd_sim_compile = false;
#endif
#if defined(YSKN_FORCE_SM70_PATH)
  const bool sm70_compile = true;
#else
  const bool sm70_compile = false;
#endif

  const bool amd_sim_env = env_flag_enabled("YSKN_FORCE_AMD_SIM_PATH") || env_flag_enabled("YSKN_AMD_SIM_PATH");
  const bool volta_env   = env_flag_enabled("YSKN_VOLTA_PATH") || env_flag_enabled("YSKN_FORCE_SM70_PATH");

  c->amd_sim_path = amd_sim_compile || amd_sim_env;
  c->volta_path   = sm70_compile || volta_env || (c->sm_arch < 80) || (c->code_arch > 0 && c->code_arch < 80);

  c->has_sm80     = !c->volta_path && !c->amd_sim_path && (c->sm_arch >= 80) &&
                    (c->code_arch == 0 || c->code_arch >= 80);
  c->has_sm90_pdl = c->has_sm80 && (c->sm_arch >= 90) && (c->code_arch >= 90);
  c->has_nvfp4_tc = c->has_sm80 && (c->sm_arch == 120 || c->sm_arch == 121) && (c->code_arch >= 120);

  int optin = 0;
  size_t smem = p.sharedMemPerBlock;
  if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device_id) == cudaSuccess && optin > 0) {
    smem = static_cast<size_t>(optin);
  } else {
    (void)cudaGetLastError();
  }
  if (c->volta_path) {
    smem = std::min<size_t>(smem, kVoltaSmemLimitBytes);
  }
  if (c->amd_sim_path) {
    smem = std::min<size_t>(smem, kAmdLdsLimitBytes);
  }
  c->max_smem_optin = smem;
#endif
  return c;
}

}  // namespace

const DeviceCaps& device_caps(int device_id) {
  if (device_id < 0) {
    int cur = 0;
    if (cudaGetDevice(&cur) == cudaSuccess) {
      device_id = cur;
    } else {
      (void)cudaGetLastError();
      device_id = 0;
    }
  }
  std::lock_guard<std::mutex> lock(caps_mu());
  auto& map = caps_map();
  auto it = map.find(device_id);
  if (it != map.end()) {
    return *it->second;
  }
  auto probed = probe_device_caps(device_id);
  const DeviceCaps& ref = *probed;
  map.emplace(device_id, std::move(probed));
  return ref;
}

void reset_device_caps_cache() noexcept {
  std::lock_guard<std::mutex> lock(caps_mu());
  caps_map().clear();
}

int select_gpu(int device_id) {
  const cudaError_t se = cudaSetDevice(device_id);
  if (se != cudaSuccess) {
    throw std::runtime_error("GPU device " + std::to_string(device_id) +
                             " cannot be selected (" + format_cuda_error(se) + ")");
  }

  // Re-probe fresh capabilities after selecting device.
  auto probed = probe_device_caps(device_id);

#if defined(__HIP_PLATFORM_AMD__) || defined(YSKN_HIP)
  if (probed->warp_size != 32) {
    throw std::runtime_error("AMD GPU (" + std::string(probed->name) + ", warpSize=" +
                             std::to_string(probed->warp_size) +
                             ") is not Wave32; YASAKANI HIP requires RDNA 3/4 Wave32.");
  }
#else
  const int major = probed->sm_arch / 10;
  const int minor = probed->sm_arch % 10;
  const std::string desc = std::string(probed->name) + " (compute capability " +
                           std::to_string(major) + "." + std::to_string(minor) + ")";
  if (probed->sm_arch < 70) {
    throw std::runtime_error("Unsupported GPU: " + desc +
                             ". YASAKANI requires compute capability 7.0 (Volta V100) or newer.");
  }
  cudaFuncAttributes fa{};
  const cudaError_t fe = cudaFuncGetAttributes(&fa, yskn_core_caps_probe_kernel);
  if (fe != cudaSuccess) {
    (void)cudaGetLastError();
    throw std::runtime_error("This build has no GPU code for " + desc + " (" +
                             format_cuda_error(fe) + "). Rebuild with matching CUDA architecture "
                             "(70 for V100, 86/89/120a for RTX 30/40/50, 121 for RTX Spark / GB10).");
  }
  probed->code_arch = fa.ptxVersion;
  probed->sass_arch = fa.binaryVersion;
#endif

  {
    std::lock_guard<std::mutex> lock(caps_mu());
    caps_map()[device_id] = std::move(probed);
  }
  return device_id;
}

bool validate_dynamic_smem(const DeviceCaps& c, size_t bytes, const char* kernel_name,
                           bool fatal_throw) {
  if (bytes <= c.max_smem_optin) return true;
  const char* site = kernel_name ? kernel_name : "(unknown)";
  const char* reason = c.amd_sim_path
                           ? "AMD RDNA 64 KiB LDS limit (65536 B)"
                           : (c.volta_path ? "Volta V100 96 KiB SMEM limit (98304 B)"
                                           : "device max dynamic shared memory limit");
  std::fprintf(stderr,
               "[YASAKANI][SMEM GUARD] ERROR: %s requested %zu B dynamic shared memory, "
               "exceeding %s (max=%zu B)\n",
               site, bytes, reason, c.max_smem_optin);
  std::fflush(stderr);
  if (fatal_throw) {
    throw std::runtime_error(std::string("Dynamic shared memory limit exceeded at ") + site +
                             ": requested " + std::to_string(bytes) + " B > limit " +
                             std::to_string(c.max_smem_optin) + " B (" + reason + ")");
  }
  return false;
}

}  // namespace yskn::core
