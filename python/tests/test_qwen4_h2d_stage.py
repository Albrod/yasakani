# SPDX-License-Identifier: Apache-2.0
"""CPU-only unit tests for src/qwen4/q4_h2d_stage.hpp and its Qwen4 call sites."""
from __future__ import annotations

from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
HEADER_PATH = REPO_ROOT / "src" / "qwen4" / "q4_h2d_stage.hpp"

_CPP_DRIVER = r"""
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define YSKN_Q4_H2D_STAGE_CUDA_PROVIDED 1

enum cudaError_t {
  cudaSuccess = 0,
  cudaErrorInvalidValue = 1,
  cudaErrorMemoryAllocation = 2,
  cudaErrorUnknown = 999,
};

enum cudaMemcpyKind {
  cudaMemcpyHostToHost = 0,
  cudaMemcpyHostToDevice = 1,
};

#if !defined(YSKN_HIP) && !defined(__HIP_PLATFORM_AMD__)
enum cudaDeviceAttr {
  cudaDevAttrIntegrated = 18,
};
#endif

struct CUstream_st {
  int id;
};
typedef CUstream_st* cudaStream_t;

namespace {

struct MockCudaState {
  int current_dev = 0;
  int integrated_by_dev[8] = {1, 0, 0, 0, 0, 0, 0, 0};
  int attr_queries = 0;
  int get_last_error_calls = 0;
  int memcpy_calls = 0;
  int memcpy_async_calls = 0;
  int stream_sync_calls = 0;
  int direct_calls = 0;
  int staged_calls = 0;
  int fail_on_copy_call = 0;
  cudaError_t fail_copy_err = cudaSuccess;
  int fail_on_sync_call = 0;
  cudaError_t fail_sync_err = cudaSuccess;
  const void* expected_raw_src_begin = nullptr;
  const void* expected_raw_src_end = nullptr;
  std::vector<size_t> chunk_sizes;
  std::vector<const void*> chunk_srcs;
  std::vector<int> event_log;  // 1 = async copy, 2 = stream sync

  void reset_counters() {
    memcpy_calls = 0;
    memcpy_async_calls = 0;
    stream_sync_calls = 0;
    direct_calls = 0;
    staged_calls = 0;
    fail_on_copy_call = 0;
    fail_copy_err = cudaSuccess;
    fail_on_sync_call = 0;
    fail_sync_err = cudaSuccess;
    expected_raw_src_begin = nullptr;
    expected_raw_src_end = nullptr;
    chunk_sizes.clear();
    chunk_srcs.clear();
    event_log.clear();
  }
} g_cuda;

inline bool ptr_inside_raw_src(const void* p) {
  if (!g_cuda.expected_raw_src_begin || !g_cuda.expected_raw_src_end) return false;
  const auto addr = reinterpret_cast<uintptr_t>(p);
  return addr >= reinterpret_cast<uintptr_t>(g_cuda.expected_raw_src_begin) &&
         addr < reinterpret_cast<uintptr_t>(g_cuda.expected_raw_src_end);
}

inline cudaError_t record_copy(void* dst, const void* src, size_t count, cudaMemcpyKind kind) {
  assert(kind == cudaMemcpyHostToDevice);
  g_cuda.chunk_sizes.push_back(count);
  g_cuda.chunk_srcs.push_back(src);
  if (ptr_inside_raw_src(src)) {
    ++g_cuda.direct_calls;
  } else {
    ++g_cuda.staged_calls;
  }
  const int call_idx = g_cuda.memcpy_calls + g_cuda.memcpy_async_calls;
  if (g_cuda.fail_on_copy_call > 0 && call_idx == g_cuda.fail_on_copy_call) {
    return g_cuda.fail_copy_err;
  }
  std::memcpy(dst, src, count);
  return cudaSuccess;
}

}  // namespace

inline cudaError_t cudaGetDevice(int* dev) {
  if (!dev) return cudaErrorInvalidValue;
  *dev = g_cuda.current_dev;
  return cudaSuccess;
}

inline cudaError_t cudaGetLastError() {
  ++g_cuda.get_last_error_calls;
  return cudaSuccess;
}

#if !defined(YSKN_HIP) && !defined(__HIP_PLATFORM_AMD__)
inline cudaError_t cudaDeviceGetAttribute(int* val, cudaDeviceAttr attr, int dev) {
  assert(attr == cudaDevAttrIntegrated);
  assert(dev >= 0 && dev < 8);
  ++g_cuda.attr_queries;
  *val = g_cuda.integrated_by_dev[dev];
  return cudaSuccess;
}
#endif

inline cudaError_t cudaMemcpy(void* dst, const void* src, size_t count, cudaMemcpyKind kind) {
  ++g_cuda.memcpy_calls;
  return record_copy(dst, src, count, kind);
}

inline cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t count, cudaMemcpyKind kind, cudaStream_t) {
  ++g_cuda.memcpy_async_calls;
  g_cuda.event_log.push_back(1);
  return record_copy(dst, src, count, kind);
}

inline cudaError_t cudaStreamSynchronize(cudaStream_t) {
  ++g_cuda.stream_sync_calls;
  g_cuda.event_log.push_back(2);
  if (g_cuda.fail_on_sync_call > 0 && g_cuda.stream_sync_calls == g_cuda.fail_on_sync_call) {
    return g_cuda.fail_sync_err;
  }
  return cudaSuccess;
}

#include "q4_h2d_stage.hpp"

static void set_env_str(const char* k, const char* v) {
  if (v == nullptr) {
    unsetenv(k);
  } else {
    setenv(k, v, 1);
  }
}

static void fill_pattern(std::vector<uint8_t>& v) {
  for (size_t i = 0; i < v.size(); ++i) {
    v[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);
  }
}

int main() {
  using namespace yskn_q4;

  // 1. Env parsing coverage
  assert(q4_parse_h2d_stage_env(nullptr) == Q4H2dStageMode::Auto);
  assert(q4_parse_h2d_stage_env("") == Q4H2dStageMode::Auto);
  assert(q4_parse_h2d_stage_env("   \t ") == Q4H2dStageMode::Auto);
  assert(q4_parse_h2d_stage_env("auto") == Q4H2dStageMode::Auto);
  assert(q4_parse_h2d_stage_env("AUTO") == Q4H2dStageMode::Auto);
  assert(q4_parse_h2d_stage_env("bogus") == Q4H2dStageMode::Auto);
  assert(q4_parse_h2d_stage_env("0") == Q4H2dStageMode::Off);
  assert(q4_parse_h2d_stage_env("off") == Q4H2dStageMode::Off);
  assert(q4_parse_h2d_stage_env(" FALSE ") == Q4H2dStageMode::Off);
  assert(q4_parse_h2d_stage_env("No") == Q4H2dStageMode::Off);
  assert(q4_parse_h2d_stage_env("1") == Q4H2dStageMode::On);
  assert(q4_parse_h2d_stage_env("on") == Q4H2dStageMode::On);
  assert(q4_parse_h2d_stage_env(" True ") == Q4H2dStageMode::On);
  assert(q4_parse_h2d_stage_env("YES") == Q4H2dStageMode::On);

  // 2. Null pointer and zero-byte guards
  uint8_t dummy_src[16] = {1};
  uint8_t dummy_dst[16] = {0};
  g_cuda.reset_counters();
  assert(q4_h2d_staged(nullptr, nullptr, 0) == cudaSuccess);
  assert(q4_h2d_staged(dummy_dst, dummy_src, 0) == cudaSuccess);
  assert(q4_h2d_staged(nullptr, dummy_src, 8) == cudaErrorInvalidValue);
  assert(q4_h2d_staged(dummy_dst, nullptr, 8) == cudaErrorInvalidValue);
  assert(g_cuda.memcpy_calls == 0 && g_cuda.memcpy_async_calls == 0);

  // 3. Auto-gate + per-device caching + env overrides
  set_env_str("YSKN_Q4_H2D_STAGE", nullptr);
  std::vector<uint8_t> small_src(64);
  std::vector<uint8_t> small_dst(64, 0);
  fill_pattern(small_src);

#if defined(YSKN_HIP) || defined(__HIP_PLATFORM_AMD__)
  g_cuda.reset_counters();
  g_cuda.expected_raw_src_begin = small_src.data();
  g_cuda.expected_raw_src_end = small_src.data() + small_src.size();
  assert(!q4_should_stage_h2d());
  assert(q4_h2d_staged(small_dst.data(), small_src.data(), small_src.size()) == cudaSuccess);
  assert(g_cuda.direct_calls == 1 && g_cuda.staged_calls == 0);

  set_env_str("YSKN_Q4_H2D_STAGE", "1");
  g_cuda.reset_counters();
  g_cuda.expected_raw_src_begin = small_src.data();
  g_cuda.expected_raw_src_end = small_src.data() + small_src.size();
  assert(q4_should_stage_h2d());
  assert(q4_h2d_staged(small_dst.data(), small_src.data(), small_src.size()) == cudaSuccess);
  assert(g_cuda.direct_calls == 0 && g_cuda.staged_calls == 1);
  set_env_str("YSKN_Q4_H2D_STAGE", nullptr);
#else
  // Device 0: integrated = 1 -> caches after 1st attribute query and stages
  g_cuda.current_dev = 0;
  g_cuda.reset_counters();
  g_cuda.expected_raw_src_begin = small_src.data();
  g_cuda.expected_raw_src_end = small_src.data() + small_src.size();
  assert(q4_h2d_staged(small_dst.data(), small_src.data(), small_src.size()) == cudaSuccess);
  assert(g_cuda.attr_queries == 1);
  assert(g_cuda.staged_calls == 1 && g_cuda.direct_calls == 0);
  assert(small_dst == small_src);

  std::fill(small_dst.begin(), small_dst.end(), 0);
  assert(q4_h2d_staged(small_dst.data(), small_src.data(), small_src.size()) == cudaSuccess);
  assert(g_cuda.attr_queries == 1);  // cached per device
  assert(g_cuda.staged_calls == 2 && g_cuda.direct_calls == 0);

  // Device 1: discrete = 0 -> queries once and passes directly
  g_cuda.current_dev = 1;
  g_cuda.reset_counters();
  g_cuda.expected_raw_src_begin = small_src.data();
  g_cuda.expected_raw_src_end = small_src.data() + small_src.size();
  assert(q4_h2d_staged(small_dst.data(), small_src.data(), small_src.size()) == cudaSuccess);
  assert(g_cuda.attr_queries == 2);
  assert(g_cuda.direct_calls == 1 && g_cuda.staged_calls == 0);
  CUstream_st st{1};
  assert(q4_h2d_staged(small_dst.data(), small_src.data(), small_src.size(), &st) == cudaSuccess);
  assert(g_cuda.attr_queries == 2);
  assert(g_cuda.direct_calls == 2 && g_cuda.staged_calls == 0 && g_cuda.stream_sync_calls == 0);

  // Env overrides without disturbing per-device cache
  set_env_str("YSKN_Q4_H2D_STAGE", "0");
  g_cuda.current_dev = 0;
  g_cuda.reset_counters();
  g_cuda.expected_raw_src_begin = small_src.data();
  g_cuda.expected_raw_src_end = small_src.data() + small_src.size();
  assert(q4_h2d_staged(small_dst.data(), small_src.data(), small_src.size()) == cudaSuccess);
  assert(g_cuda.attr_queries == 2 && g_cuda.direct_calls == 1 && g_cuda.staged_calls == 0);

  set_env_str("YSKN_Q4_H2D_STAGE", "1");
  g_cuda.current_dev = 1;
  g_cuda.reset_counters();
  g_cuda.expected_raw_src_begin = small_src.data();
  g_cuda.expected_raw_src_end = small_src.data() + small_src.size();
  assert(q4_h2d_staged(small_dst.data(), small_src.data(), small_src.size()) == cudaSuccess);
  assert(g_cuda.attr_queries == 2 && g_cuda.staged_calls == 1 && g_cuda.direct_calls == 0);

  set_env_str("YSKN_Q4_H2D_STAGE", "auto");
  g_cuda.current_dev = 0;
  assert(q4_should_stage_h2d());
  g_cuda.current_dev = 1;
  assert(!q4_should_stage_h2d());
  assert(g_cuda.attr_queries == 2);
#endif

  // 4. Chunk boundary checks at real default 32 MiB boundary (< 32 MiB, == 32 MiB, > 32 MiB)
  set_env_str("YSKN_Q4_H2D_STAGE", "1");
  constexpr size_t k32M = kQ4H2dStageChunkBytes;
  assert(k32M == (32u << 20));
  const size_t boundary_sizes[] = {k32M - 1, k32M, k32M + 123};
  std::vector<uint8_t> big_src(k32M + 123);
  std::vector<uint8_t> big_dst(k32M + 123);
  fill_pattern(big_src);
  for (size_t sz : boundary_sizes) {
    std::fill(big_dst.begin(), big_dst.end(), 0);
    g_cuda.reset_counters();
    g_cuda.expected_raw_src_begin = big_src.data();
    g_cuda.expected_raw_src_end = big_src.data() + sz;
    assert(q4_h2d_staged(big_dst.data(), big_src.data(), sz) == cudaSuccess);
    assert(g_cuda.direct_calls == 0);
    if (sz <= k32M) {
      assert(g_cuda.chunk_sizes.size() == 1 && g_cuda.chunk_sizes[0] == sz);
    } else {
      assert(g_cuda.chunk_sizes.size() == 2);
      assert(g_cuda.chunk_sizes[0] == k32M && g_cuda.chunk_sizes[1] == 123);
    }
    assert(std::memcmp(big_dst.data(), big_src.data(), sz) == 0);
  }

  // 5. Async stream chunk ordering (async copy + sync per chunk) + multi-chunk small slice
  CUstream_st st2{2};
  std::vector<uint8_t> slice_src(22);
  std::vector<uint8_t> slice_dst(22, 0);
  fill_pattern(slice_src);
  g_cuda.reset_counters();
  g_cuda.expected_raw_src_begin = slice_src.data();
  g_cuda.expected_raw_src_end = slice_src.data() + slice_src.size();
  assert(q4_h2d_staged(slice_dst.data(), slice_src.data(), slice_src.size(), &st2, 7) == cudaSuccess);
  assert(g_cuda.chunk_sizes == (std::vector<size_t>{7, 7, 7, 1}));
  assert(g_cuda.event_log == (std::vector<int>{1, 2, 1, 2, 1, 2, 1, 2}));
  assert(slice_dst == slice_src);

  // 6. Error propagation stops remaining chunks
  g_cuda.reset_counters();
  g_cuda.fail_on_copy_call = 2;
  g_cuda.fail_copy_err = cudaErrorMemoryAllocation;
  assert(q4_h2d_staged(slice_dst.data(), slice_src.data(), slice_src.size(), nullptr, 8) ==
         cudaErrorMemoryAllocation);
  assert(g_cuda.memcpy_calls == 2);

  g_cuda.reset_counters();
  g_cuda.fail_on_sync_call = 1;
  g_cuda.fail_sync_err = cudaErrorUnknown;
  assert(q4_h2d_staged(slice_dst.data(), slice_src.data(), slice_src.size(), &st2, 8) ==
         cudaErrorUnknown);
  assert(g_cuda.memcpy_async_calls == 1 && g_cuda.stream_sync_calls == 1);

  std::printf("OK\n");
  return 0;
}
"""


class Qwen4H2dStageTests(unittest.TestCase):
    def _compile_and_run(self, extra_flags: list[str]) -> str:
        cxx = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
        if not cxx or sys.platform == "win32":
            self.skipTest("no POSIX C++ compiler available for q4_h2d_stage.hpp unit test")
        with tempfile.TemporaryDirectory(prefix="yskn_h2d_stage_") as td:
            src = Path(td) / "test_h2d_stage.cpp"
            exe = Path(td) / "test_h2d_stage"
            src.write_text(_CPP_DRIVER, encoding="utf-8")
            cmd = [
                cxx,
                "-std=c++17",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-I",
                str(HEADER_PATH.parent),
                *extra_flags,
                str(src),
                "-o",
                str(exe),
            ]
            subprocess.run(cmd, check=True)
            out = subprocess.run([str(exe)], check=True, capture_output=True, text=True)
            return out.stdout.strip()

    def test_cuda_auto_gate_env_and_chunk_boundaries(self):
        self.assertEqual(self._compile_and_run([]), "OK")

    def test_hip_build_compatibility(self):
        self.assertEqual(self._compile_and_run(["-DYSKN_HIP=1", "-D__HIP_PLATFORM_AMD__=1"]), "OK")

    def test_qwen4_mmap_h2d_call_sites_use_q4_h2d_staged(self):
        q4_dir = REPO_ROOT / "src" / "qwen4"
        direct_mmap_re = re.compile(r"cudaMemcpy(?:Async)?\s*\([^;]*(?:c\.ptr|mf\.base)")
        for fname in ("engine_qwen4.cpp", "q4_dflash2.cu", "q4_vision.cu"):
            text = (q4_dir / fname).read_text(encoding="utf-8")
            self.assertIn('#include "q4_h2d_stage.hpp"', text, fname)
            self.assertIn("q4_h2d_staged(", text, fname)
            self.assertIsNone(direct_mmap_re.search(text), f"direct mmap cudaMemcpy left in {fname}")


if __name__ == "__main__":
    unittest.main()
