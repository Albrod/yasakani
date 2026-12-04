// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
#pragma once



#include <cuda_runtime.h>
#include <cstddef>
namespace yskn {
cudaError_t tracked_malloc(void** p, size_t n);
cudaError_t tracked_free(void* p);
cudaError_t tracked_malloc_host(void** p, size_t n);
cudaError_t tracked_free_host(void* p);
cudaError_t copy_weight_to_device(void* dst, const void* src, size_t bytes);
// True on the integrated GPU of the RTX Spark / DGX Spark (GB10, N1X: compute capability 12.1) on Arm64 Linux, including WSL2.
// There host memory is short (the GPU has its own share of the memory, Windows keeps the rest), so model files are dropped from
// the page cache once they are on the GPU (copy_weight_to_device, drop_file_cache).
bool gb10_integrated_gpu();
// Drop a file that has been read to the end from the page cache (on gb10_integrated_gpu() only; a no-op elsewhere).
void drop_file_cache(int fd);
void* devmem_owner();
void devmem_set_owner(void* owner);
size_t devmem_release(void* owner);           
struct DevMemScope {                           
  void* prev;
  explicit DevMemScope(void* owner) : prev(devmem_owner()) { devmem_set_owner(owner); }
  ~DevMemScope() { devmem_set_owner(prev); }
  DevMemScope(const DevMemScope&) = delete; DevMemScope& operator=(const DevMemScope&) = delete;
};
}
#define cudaMalloc(pp, n) ::yskn::tracked_malloc(reinterpret_cast<void**>(pp), (n))
#define cudaFree(p) ::yskn::tracked_free((void*)(p))
#define cudaMallocHost(pp, n) ::yskn::tracked_malloc_host(reinterpret_cast<void**>(pp), (n))
#define cudaFreeHost(p) ::yskn::tracked_free_host((void*)(p))
