// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace yskn::core {

constexpr size_t kAmdLdsLimitBytes   = 65536u;  // 64 KiB AMD RDNA LDS hard cap
constexpr size_t kVoltaSmemLimitBytes = 98304u; // 96 KiB NVIDIA Volta V100 SMEM hard cap

enum class BackendKind : uint8_t {
  Cuda    = 0,
  Hip     = 1,
  HostEmu = 2,
};

struct DeviceCaps {
  int device_id = 0;
  BackendKind backend = BackendKind::Cuda;
  int sm_arch = 0;            // 70, 86, 89, 90, 120, 121 (HIP = 0)
  int code_arch = 0;          // PTX arch of loaded binary (0 on HIP)
  int sass_arch = 0;          // Native SASS arch of loaded binary (0 on HIP)
  int sm_count = 0;
  int warp_size = 32;         // NVIDIA=32, AMD RDNA=32, CDNA=64
  bool integrated = false;    // cudaDevAttrIntegrated / hipDeviceProp_t::integrated
  bool has_sm80 = false;      // Native BF16 / cp.async
  bool has_sm90_pdl = false;  // Programmatic Dependent Launch (griddepcontrol)
  bool has_nvfp4_tc = false;  // sm_120a / sm_121a block-scaled FP4 Tensor Cores
  bool volta_path = false;    // sm < 80 || code_arch < 80 || YSKN_FORCE_SM70_PATH || YSKN_VOLTA_PATH=1
  bool amd_sim_path = false;  // HIP || YSKN_FORCE_AMD_SIM_PATH || YSKN_AMD_SIM_PATH=1
  size_t max_smem_optin = 0;  // Device limit capped at 96 KiB (volta_path) / 64 KiB (amd_sim_path)
  int pci_bus[3] = {0, 0, 0}; // {domain, bus, device}
  uint8_t uuid[16] = {};
  char name[256] = {};
};

/// Thread-safe per-device capability query (caches probe result per device ID).
/// Pass `device_id < 0` to query the currently active device.
const DeviceCaps& device_caps(int device_id = -1);

/// Clear cached DeviceCaps entries (intended for unit tests toggling simulation env vars).
void reset_device_caps_cache() noexcept;

/// Select `device_id` as the active GPU and validate backend/architecture compatibility.
/// Throws `std::runtime_error` on unsupported GPUs (< sm_70, non-Wave32 AMD, missing SASS/PTX).
int select_gpu(int device_id);

/// Validate that `bytes` of dynamic shared memory fits within `c.max_smem_optin`.
/// Logs a diagnostic to stderr on violation; throws if `fatal_throw` is true, else returns false.
bool validate_dynamic_smem(const DeviceCaps& c, size_t bytes, const char* kernel_name,
                           bool fatal_throw = false);

/// Checked wrapper around `cudaFuncSetAttribute(..., cudaFuncAttributeMaxDynamicSharedMemorySize, ...)`.
template <typename KernelFn>
inline cudaError_t set_max_dynamic_smem_checked(KernelFn fn, const DeviceCaps& c,
                                                size_t bytes, const char* kernel_name) {
  if (!validate_dynamic_smem(c, bytes, kernel_name, /*fatal_throw=*/false)) {
    return cudaErrorInvalidValue;
  }
  return cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                              static_cast<int>(bytes));
}

}  // namespace yskn::core
