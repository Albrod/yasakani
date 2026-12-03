// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
#pragma once
namespace yskn {
// Makes `device` the current CUDA device and checks that this build can run on it. Throws std::runtime_error with a
// readable message for GPUs older than compute capability 7.0 and for GPUs this build has no code for.
void select_gpu(int device);
// True when every GPU opened in this process runs code built for compute capability 9.0 or newer. Only then may the
// engine use programmatic dependent launch and the bulk L2 prefetch (cp.async.bulk.prefetch).
bool gpu_sm90_features();
// True when the current GPU runs Volta/pre-Ampere code (ptxVersion < 80, e.g. V100 sm_70) OR YSKN_VOLTA_PATH=1 is set
// for virtual Volta verification on newer GPUs.
bool gpu_volta_path();
// The architecture of the code the current GPU runs: *ptx = the PTX version of a probe kernel (70, 86, 89 or 120;
// code built for an older architecture and compiled for this GPU at load time keeps the older number) and *sass = the machine code
// it runs as (the GPU's own architecture). Per call, for the current device: two GPUs in one process may run different code.
void gpu_code_arch(int* ptx, int* sass);
}
