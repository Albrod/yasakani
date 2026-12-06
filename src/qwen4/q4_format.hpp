// SPDX-License-Identifier: Apache-2.0
// YASAKANI Qwen4-35B-A3B Binary Container Loader (`YQK4` & `PLE8`, Windows + POSIX mmap)
#pragma once

#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <nlohmann/json.hpp>

namespace yskn_q4 {

enum Q4Dtype : int {
  DT_F32       = 0,
  DT_BF16      = 1,
  DT_Q8_32     = 2,
  DT_NVFP4     = 3,
  DT_U8        = 4,
  DT_I64       = 5,
  // Phase 2B YASAKANI LNORD / MXFP8 extensions (LNORD_FORMAT_SPEC.md)
  DT_MXFP8     = 6,
  DT_LNORD_K4  = 7,
  DT_LNORD_K6  = 8,
  DT_LNORD_K8  = 9,
  DT_LNORD_ROW = 10,
  DT_F16       = 11,
};

inline bool is_lnord_dtype(int dt) {
  return dt == DT_LNORD_K4 || dt == DT_LNORD_K6 || dt == DT_LNORD_K8;
}
inline int lnord_k_from_dtype(int dt) {
  return dt == DT_LNORD_K4 ? 4 : (dt == DT_LNORD_K6 ? 6 : (dt == DT_LNORD_K8 ? 8 : 0));
}

struct MmapFile {
  const uint8_t* base = nullptr;
  size_t size = 0;
#ifdef _WIN32
  HANDLE hFile = INVALID_HANDLE_VALUE;
  HANDLE hMap = nullptr;
#else
  int fd = -1;
#endif

  MmapFile() = default;
  ~MmapFile() { close(); }
  MmapFile(const MmapFile&) = delete;
  MmapFile& operator=(const MmapFile&) = delete;

  void open(const std::string& path) {
    close();
#ifdef _WIN32
    hFile = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                        FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (hFile == INVALID_HANDLE_VALUE) throw std::runtime_error("Cannot open file: " + path);
    LARGE_INTEGER li{};
    if (!GetFileSizeEx(hFile, &li) || li.QuadPart <= 0) {
      close();
      throw std::runtime_error("Empty or unreadable file: " + path);
    }
    size = static_cast<size_t>(li.QuadPart);
    hMap = CreateFileMappingA(hFile, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!hMap) {
      close();
      throw std::runtime_error("CreateFileMapping failed: " + path);
    }
    base = static_cast<const uint8_t*>(MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, 0));
    if (!base) {
      close();
      throw std::runtime_error("MapViewOfFile failed: " + path);
    }
#else
    fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("Cannot open file: " + path);
    struct stat st{};
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
      close();
      throw std::runtime_error("fstat failed or empty file: " + path);
    }
    size = static_cast<size_t>(st.st_size);
    void* p = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (p == MAP_FAILED) {
      close();
      throw std::runtime_error("mmap failed: " + path);
    }
    base = static_cast<const uint8_t*>(p);
#endif
  }

  void close() noexcept {
#ifdef _WIN32
    if (base) { UnmapViewOfFile(base); base = nullptr; }
    if (hMap) { CloseHandle(hMap); hMap = nullptr; }
    if (hFile != INVALID_HANDLE_VALUE) { CloseHandle(hFile); hFile = INVALID_HANDLE_VALUE; }
#else
    if (base) { munmap(const_cast<uint8_t*>(base), size); base = nullptr; }
    if (fd >= 0) { ::close(fd); fd = -1; }
#endif
    size = 0;
  }
};

struct Yqk4Entry {
  std::string name;
  int dtype = DT_F32;
  std::vector<int> shape;
  uint64_t offset = 0;
  uint64_t bytes = 0;
};

struct Yqk4Container {
  MmapFile mf;
  nlohmann::json meta;
  std::unordered_map<std::string, Yqk4Entry> map;

  void open(const std::string& path) {
    mf.open(path);
    if (mf.size < 32 || std::memcmp(mf.base, "YQK4", 4) != 0)
      throw std::runtime_error("Invalid YQK4 magic: " + path);
    uint32_t ver = 0;
    uint64_t jlen = 0, data_off = 0, data_sz = 0;
    std::memcpy(&ver, mf.base + 4, 4);
    std::memcpy(&jlen, mf.base + 8, 8);
    std::memcpy(&data_off, mf.base + 16, 8);
    std::memcpy(&data_sz, mf.base + 24, 8);
    if (ver != 1 || 32 + jlen > mf.size)
      throw std::runtime_error("Unsupported or truncated YQK4 header");
    auto root = nlohmann::json::parse(mf.base + 32, mf.base + 32 + jlen);
    meta = root.at("model");
    map.clear();
    for (const auto& t : root.at("tensors")) {
      Yqk4Entry e;
      e.name = t.at("name").get<std::string>();
      e.dtype = t.at("dtype").get<int>();
      e.shape = t.at("shape").get<std::vector<int>>();
      e.offset = t.at("offset").get<uint64_t>();
      e.bytes = t.at("bytes").get<uint64_t>();
      map.emplace(e.name, std::move(e));
    }
  }

  bool has(const std::string& name) const { return map.find(name) != map.end(); }
  const Yqk4Entry& entry(const std::string& name) const {
    auto it = map.find(name);
    if (it == map.end()) throw std::runtime_error("Missing YQK4 tensor: " + name);
    return it->second;
  }
  const uint8_t* ptr(const std::string& name) const { return mf.base + entry(name).offset; }
};

struct Ple8Header {
  uint64_t total_rows = 0;
  uint32_t dim = 128;
  int32_t eos_token_id = 248044;
  float weight_scale = 1.0f;
  int64_t multipliers[3] = {};
  int64_t vocab_sizes[16] = {};
  int64_t offsets[16] = {};
};

inline Ple8Header parse_ple8_header(const uint8_t* base, size_t size) {
  if (size < 512 || std::memcmp(base, "PLE8", 4) != 0)
    throw std::runtime_error("Invalid PLE8 header");
  uint32_t ver = 0;
  Ple8Header h{};
  std::memcpy(&ver, base + 4, 4);
  if (ver != 1) throw std::runtime_error("Unsupported PLE8 version");
  std::memcpy(&h.total_rows, base + 8, 8);
  std::memcpy(&h.dim, base + 16, 4);
  std::memcpy(&h.eos_token_id, base + 20, 4);
  std::memcpy(&h.weight_scale, base + 24, 4);
  std::memcpy(h.multipliers, base + 32, 3 * 8);
  std::memcpy(h.vocab_sizes, base + 56, 16 * 8);
  std::memcpy(h.offsets, base + 184, 16 * 8);
  if (512ull + h.total_rows * h.dim > size)
    throw std::runtime_error("Truncated PLE8 table");
  return h;
}

inline Ple8Header parse_ple_header_any(const uint8_t* base, size_t size, bool& is_ple4) {
  if (size < 512) throw std::runtime_error("Truncated PLE header");
  if (std::memcmp(base, "PLE8", 4) == 0) {
    is_ple4 = false;
    return parse_ple8_header(base, size);
  }
  if (std::memcmp(base, "PLE4", 4) == 0) {
    is_ple4 = true;
    uint32_t ver = 0;
    Ple8Header h{};
    std::memcpy(&ver, base + 4, 4);
    if (ver != 1) throw std::runtime_error("Unsupported PLE4 version");
    std::memcpy(&h.total_rows, base + 8, 8);
    std::memcpy(&h.dim, base + 16, 4);
    std::memcpy(&h.eos_token_id, base + 20, 4);
    std::memcpy(&h.weight_scale, base + 24, 4);
    std::memcpy(h.multipliers, base + 32, 3 * 8);
    std::memcpy(h.vocab_sizes, base + 56, 16 * 8);
    std::memcpy(h.offsets, base + 184, 16 * 8);
    if (512ull + h.total_rows * 66ull > size)
      throw std::runtime_error("Truncated PLE4 table");
    return h;
  }
  throw std::runtime_error("Invalid PLE magic (expected PLE8 or PLE4)");
}

}  // namespace yskn_q4
