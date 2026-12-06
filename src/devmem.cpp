// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors

#include <cuda_runtime.h>
#include "mapped_file.hpp"
#include "core/h2d_stage.hpp"
#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>
#if defined(__linux__)
#  include <fcntl.h>
#endif
namespace yskn {
namespace {
struct Rec { void* owner; size_t bytes; bool host; int device; };
std::mutex g_mu;
std::unordered_map<void*, Rec>& reg() { static std::unordered_map<void*, Rec> r; return r; }
thread_local void* t_owner = nullptr;


int fill_byte() { static const int f = [] { const char* e = std::getenv("YSKN_DEVMEM_FILL"); return e && e[0] ? std::atoi(e) : 0; }(); return f; }
}
void* devmem_owner() { return t_owner; }
void devmem_set_owner(void* owner) { t_owner = owner; }

bool gb10_integrated_gpu() {
#if defined(__linux__) && defined(__aarch64__)
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess) return false;
  // Asked once per device (-1: not asked yet): this is called for every 4 MiB of weights.
  static std::atomic<int> known[64] = {};
  static std::once_flag init;
  std::call_once(init, [] { for (auto& k : known) k.store(-1); });
  if (device < 0 || device >= 64) return false;
  int v = known[device].load();
  if (v < 0) {
    cudaDeviceProp props{};
    v = (cudaGetDeviceProperties(&props, device) == cudaSuccess && props.integrated && props.major == 12 && props.minor == 1) ? 1 : 0;
    known[device].store(v);
  }
  return v == 1;
#else
  return false;
#endif
}

void drop_file_cache(int fd) {
#if defined(__linux__) && defined(POSIX_FADV_DONTNEED)
  if (fd >= 0 && gb10_integrated_gpu()) posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#else
  (void)fd;
#endif
}

cudaError_t copy_weight_to_device(void* dst, const void* src, size_t bytes) {
  if (bytes == 0) return cudaSuccess;
  const yskn::core::H2DStageConfig cfg = yskn::core::read_h2d_stage_config();
  const bool gb10 = gb10_integrated_gpu();
  const bool use_staging = cfg.force_mode_set ? cfg.force_enable : (gb10 || yskn::core::device_is_integrated());
  const bool evict_pages = use_staging || gb10;
  // Preserve 4 MiB default staging slices on GB10 (sm_121) unless YSKN_H2D_STAGE_MIB overrides it.
  const char* chunk_env = std::getenv("YSKN_H2D_STAGE_MIB");
  const size_t chunk_bytes = (gb10 && (!chunk_env || !chunk_env[0])) ? (4ull << 20) : cfg.chunk_bytes;
  auto copy_chunk = [](void* cdst, const void* csrc, size_t n) -> cudaError_t {
    return cudaMemcpy(cdst, csrc, n, cudaMemcpyHostToDevice);
  };
  auto on_done = [src, evict_pages](size_t off, size_t n) noexcept {
    // Drop copied model pages from the OS page cache on unified-memory / GB10 systems so WSL2 does not pin host RAM.
    if (evict_pages) {
      ysknio::release_file_pages(static_cast<const unsigned char*>(src) + off, n);
    }
  };
  return yskn::core::staged_h2d_with(dst, src, bytes, use_staging, chunk_bytes, copy_chunk, on_done);
}

cudaError_t tracked_malloc(void** p, size_t n) {
  int dev = 0;
  ::cudaGetDevice(&dev);
  const cudaError_t e = ::cudaMalloc(p, n);
  if (e == cudaSuccess && *p && t_owner) {
    { std::lock_guard<std::mutex> l(g_mu); reg()[*p] = Rec{t_owner, n, false, dev}; }
    ::cudaMemset(*p, fill_byte(), n); ::cudaDeviceSynchronize();      
  }
  return e;
}
cudaError_t tracked_malloc_host(void** p, size_t n) {
  const cudaError_t e = ::cudaMallocHost(p, n);
  if (e == cudaSuccess && *p && t_owner) { { std::lock_guard<std::mutex> l(g_mu); reg()[*p] = Rec{t_owner, n, true, -1}; } std::memset(*p, fill_byte(), n); }
  return e;
}
cudaError_t tracked_free(void* p) {
  int dev = -1;
  if (p) {
    std::lock_guard<std::mutex> l(g_mu);
    auto it = reg().find(p);
    if (it != reg().end()) { dev = it->second.device; reg().erase(it); }
  }
  int cur = -1;
  if (dev >= 0 && ::cudaGetDevice(&cur) == cudaSuccess && cur != dev) {
    ::cudaSetDevice(dev);
    const cudaError_t e = ::cudaFree(p);
    ::cudaSetDevice(cur);
    return e;
  }
  return ::cudaFree(p);
}
cudaError_t tracked_free_host(void* p) {
  if (p) { std::lock_guard<std::mutex> l(g_mu); reg().erase(p); }
  return ::cudaFreeHost(p);
}
size_t devmem_release(void* owner) {
  std::vector<std::pair<void*, Rec>> mine;
  { std::lock_guard<std::mutex> l(g_mu);
    for (auto it = reg().begin(); it != reg().end();) { if (it->second.owner == owner) { mine.emplace_back(*it); it = reg().erase(it); } else ++it; } }
  int orig_dev = -1, cur_dev = -1;
  ::cudaGetDevice(&orig_dev);
  cur_dev = orig_dev;
  size_t bytes = 0;
  for (auto& [p, r] : mine) {
    if (r.host) {
      ::cudaFreeHost(p);
    } else {
      if (r.device >= 0 && r.device != cur_dev) { ::cudaSetDevice(r.device); cur_dev = r.device; }
      ::cudaFree(p);
      bytes += r.bytes;
    }
  }
  if (orig_dev >= 0 && cur_dev != orig_dev) ::cudaSetDevice(orig_dev);
  return bytes;
}
}
