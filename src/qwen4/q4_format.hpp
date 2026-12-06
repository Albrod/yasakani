// SPDX-License-Identifier: Apache-2.0
// YASAKANI Qwen4-35B-A3B Binary Container Loader (`YQK4` & `PLE8`, Windows + POSIX mmap)
#pragma once

#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "../core/mapped_file.hpp"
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

  MmapFile() = default;
  ~MmapFile() { close(); }
  MmapFile(const MmapFile&) = delete;
  MmapFile& operator=(const MmapFile&) = delete;
  MmapFile(MmapFile&& o) noexcept : base(o.base), size(o.size), mapped_(std::move(o.mapped_)) {
    o.base = nullptr;
    o.size = 0;
  }
  MmapFile& operator=(MmapFile&& o) noexcept {
    if (this != &o) {
      close();
      mapped_ = std::move(o.mapped_);
      base = mapped_.data();
      size = mapped_.size();
      o.base = nullptr;
      o.size = 0;
    }
    return *this;
  }

  void open(const std::string& path) {
    close();
    try {
      mapped_.open(path);
    } catch (const std::exception& ex) {
      throw std::runtime_error(std::string("Cannot open file: ") + path + " (" + ex.what() + ")");
    }
    if (mapped_.size() == 0 || !mapped_.data()) {
      close();
      throw std::runtime_error("Empty or unreadable file: " + path);
    }
    base = mapped_.data();
    size = mapped_.size();
  }

  void close() noexcept {
    mapped_.close();
    base = nullptr;
    size = 0;
  }

  void release_file_pages(size_t offset = 0, size_t len = 0) const noexcept {
    mapped_.release_file_pages(offset, len);
  }

  const uint8_t* data() const noexcept { return base; }
  bool is_open() const noexcept { return base != nullptr; }
  const yskn::core::MappedFile& core() const noexcept { return mapped_; }

 private:
  yskn::core::MappedFile mapped_;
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
