// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
// Self-contained UTF-8 safe MappedFile loader & validator for .yskn v2 and .safetensors files.
// Zero cuBLAS; handles non-ASCII Windows paths cleanly via yskn::core::MappedFile.
#define INK2_BUILD
#include "ink2_ext_api.h"

#include "../core/mapped_file.hpp"

#include <nlohmann/json.hpp>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

namespace {

constexpr size_t kYsknV2PrefixBytes = 40;
constexpr uint32_t kYsknV2Version = 2;

void write_err(char* err_out, int err_cap, const std::string& msg) noexcept {
  if (err_out && err_cap > 0) {
    std::snprintf(err_out, static_cast<size_t>(err_cap), "%s", msg.c_str());
  }
}

struct Crc32Table {
  uint32_t v[256]{};
  constexpr Crc32Table() noexcept {
    for (uint32_t i = 0; i < 256u; ++i) {
      uint32_t c = i;
      for (int k = 0; k < 8; ++k) c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
      v[i] = c;
    }
  }
};

constexpr Crc32Table kCrc32Table{};

uint32_t crc32_ieee(const uint8_t* data, size_t len) noexcept {
  uint32_t crc = 0xFFFFFFFFu;
  for (size_t i = 0; i < len; ++i) {
    crc = kCrc32Table.v[(crc ^ data[i]) & 0xFFu] ^ (crc >> 8);
  }
  return crc ^ 0xFFFFFFFFu;
}

uint32_t rd_u32_le(const uint8_t* p) noexcept {
  uint32_t v = 0;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

uint64_t rd_u64_le(const uint8_t* p) noexcept {
  uint64_t v = 0;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

size_t st_dtype_bytes(const std::string& dt) noexcept {
  if (dt == "F64" || dt == "I64" || dt == "U64") return 8;
  if (dt == "F32" || dt == "I32" || dt == "U32") return 4;
  if (dt == "BF16" || dt == "F16" || dt == "I16" || dt == "U16") return 2;
  if (dt == "F8_E4M3" || dt == "F8_E5M2" || dt == "F8_E8M0" || dt == "U8" || dt == "I8" || dt == "BOOL") return 1;
  return 0;
}

bool is_yskn_magic(const yskn::core::MappedFile& mf) noexcept {
  return mf.data() != nullptr && mf.size() >= 4 && std::memcmp(mf.data(), "YSKN", 4) == 0;
}

nlohmann::json parse_and_validate_yskn_v2(const yskn::core::MappedFile& mf, Ink2FileProbe& probe) {
  if (mf.size() < kYsknV2PrefixBytes) {
    throw std::runtime_error("yskn v2: file shorter than 40-byte prefix");
  }
  const uint8_t* b = mf.data();
  const uint32_t ver = rd_u32_le(b + 4);
  if (ver != kYsknV2Version) {
    throw std::runtime_error("yskn v2: unsupported container version " + std::to_string(ver));
  }
  const uint64_t json_len = rd_u64_le(b + 8);
  const uint64_t data_off = rd_u64_le(b + 16);
  const uint64_t file_len = rd_u64_le(b + 24);
  const uint32_t want_crc = rd_u32_le(b + 32);

  if (file_len != static_cast<uint64_t>(mf.size())) {
    throw std::runtime_error("yskn v2: header file_length mismatch");
  }
  if (json_len == 0 || kYsknV2PrefixBytes + json_len > data_off || data_off > file_len) {
    throw std::runtime_error("yskn v2: header/data_offset out of bounds");
  }
  const uint32_t got_crc = crc32_ieee(b + kYsknV2PrefixBytes, static_cast<size_t>(json_len));
  if (got_crc != want_crc) {
    throw std::runtime_error("yskn v2: header CRC-32 mismatch");
  }
  nlohmann::json hdr = nlohmann::json::parse(b + kYsknV2PrefixBytes, b + kYsknV2PrefixBytes + json_len);
  if (!hdr.is_object() || hdr.value("format", "") != "yskn" || hdr.value("version", 0) != 2) {
    throw std::runtime_error("yskn v2: JSON header does not describe YSKN version 2");
  }
  if (!hdr.contains("tensors") || !hdr.at("tensors").is_array()) {
    throw std::runtime_error("yskn v2: missing tensors array in header");
  }
  int count = 0;
  for (const auto& entry : hdr.at("tensors")) {
    if (!entry.is_object() || !entry.contains("parts") || !entry.at("parts").is_array()) {
      throw std::runtime_error("yskn v2: malformed tensor entry");
    }
    for (const auto& part : entry.at("parts")) {
      const uint64_t off = part.at("offset").get<uint64_t>();
      const uint64_t nb = part.at("nbytes").get<uint64_t>();
      if (off < data_off || nb > file_len || off > file_len - nb) {
        throw std::runtime_error("yskn v2: part span out of file bounds");
      }
    }
    ++count;
  }
  probe.format = INK2_FILE_YSKN_V2;
  probe.version = 2;
  probe.tensor_count = count;
  probe.crc_ok = 1;
  probe.file_bytes = static_cast<long long>(mf.size());
  probe.header_bytes = static_cast<long long>(json_len);
  probe.data_offset = static_cast<long long>(data_off);
  return hdr;
}

nlohmann::json parse_and_validate_safetensors(const yskn::core::MappedFile& mf, Ink2FileProbe& probe) {
  if (!mf.data() || mf.size() < 10) {
    throw std::runtime_error("safetensors: file too short");
  }
  const uint64_t hdr_len = rd_u64_le(mf.data());
  if (hdr_len == 0 || hdr_len > 64ull * 1024ull * 1024ull || 8ull + hdr_len > mf.size()) {
    throw std::runtime_error("safetensors: invalid header length");
  }
  nlohmann::json hdr = nlohmann::json::parse(mf.data() + 8, mf.data() + 8 + hdr_len);
  if (!hdr.is_object()) {
    throw std::runtime_error("safetensors: header is not a JSON object");
  }
  const uint64_t payload_bytes = static_cast<uint64_t>(mf.size()) - (8ull + hdr_len);
  int count = 0;
  for (auto it = hdr.begin(); it != hdr.end(); ++it) {
    if (it.key() == "__metadata__") continue;
    const auto& t = it.value();
    if (!t.is_object() || !t.contains("dtype") || !t.at("dtype").is_string() ||
        !t.contains("shape") || !t.at("shape").is_array() ||
        !t.contains("data_offsets") || !t.at("data_offsets").is_array() ||
        t.at("data_offsets").size() != 2) {
      throw std::runtime_error("safetensors: invalid entry for " + it.key());
    }
    const size_t elem_b = st_dtype_bytes(t.at("dtype").get<std::string>());
    size_t numel = 1;
    for (const auto& dv : t.at("shape")) {
      if (!dv.is_number_integer()) throw std::runtime_error("safetensors: non-integer dim for " + it.key());
      const int64_t d = dv.get<int64_t>();
      if (d < 0) throw std::runtime_error("safetensors: negative dim for " + it.key());
      if (d == 0) numel = 0;
      else if (numel > SIZE_MAX / static_cast<size_t>(d)) throw std::runtime_error("safetensors: shape overflow");
      else numel *= static_cast<size_t>(d);
    }
    const uint64_t off0 = t.at("data_offsets").at(0).get<uint64_t>();
    const uint64_t off1 = t.at("data_offsets").at(1).get<uint64_t>();
    if (off1 < off0 || off1 > payload_bytes) {
      throw std::runtime_error("safetensors: data_offsets out of bounds for " + it.key());
    }
    if (elem_b > 0 && (off1 - off0) != static_cast<uint64_t>(numel) * elem_b) {
      throw std::runtime_error("safetensors: byte length mismatch for " + it.key());
    }
    ++count;
  }
  probe.format = INK2_FILE_SAFETENSORS;
  probe.version = 1;
  probe.tensor_count = count;
  probe.crc_ok = 1;
  probe.file_bytes = static_cast<long long>(mf.size());
  probe.header_bytes = static_cast<long long>(hdr_len);
  probe.data_offset = static_cast<long long>(8ull + hdr_len);
  return hdr;
}

}  // namespace

INK2_API int ink2_probe_file(const char* utf8_path, Ink2FileProbe* out_probe, char* err_out, int err_cap) {
  if (err_out && err_cap > 0) err_out[0] = '\0';
  if (out_probe) std::memset(out_probe, 0, sizeof(*out_probe));
  try {
    if (!utf8_path || !utf8_path[0]) throw std::runtime_error("ink2_probe_file: empty path");
    yskn::core::MappedFile mf;
    mf.open(utf8_path);
    Ink2FileProbe probe{};
    if (is_yskn_magic(mf)) {
      (void)parse_and_validate_yskn_v2(mf, probe);
    } else {
      (void)parse_and_validate_safetensors(mf, probe);
    }
    if (out_probe) *out_probe = probe;
    return 0;
  } catch (const std::exception& ex) {
    write_err(err_out, err_cap, ex.what());
    return -1;
  }
}

INK2_API int ink2_load_safetensors_manifest(const char* utf8_path, char* json_out, int json_cap,
                                            int* tensor_count_out, char* err_out, int err_cap) {
  if (err_out && err_cap > 0) err_out[0] = '\0';
  if (tensor_count_out) *tensor_count_out = 0;
  try {
    if (!utf8_path || !utf8_path[0]) throw std::runtime_error("ink2_load_safetensors_manifest: empty path");
    yskn::core::MappedFile mf;
    mf.open(utf8_path);
    Ink2FileProbe probe{};
    (void)parse_and_validate_safetensors(mf, probe);
    if (tensor_count_out) *tensor_count_out = probe.tensor_count;
    if (json_out && json_cap > 0) {
      const size_t hlen = static_cast<size_t>(probe.header_bytes);
      const size_t copy_n = hlen < static_cast<size_t>(json_cap - 1) ? hlen : static_cast<size_t>(json_cap - 1);
      std::memcpy(json_out, mf.data() + 8, copy_n);
      json_out[copy_n] = '\0';
    }
    return 0;
  } catch (const std::exception& ex) {
    write_err(err_out, err_cap, ex.what());
    return -1;
  }
}

INK2_API int ink2_load_file(void* h, const char* utf8_path, const char* prefix_filter,
                            char* err_out, int err_cap) {
  if (err_out && err_cap > 0) err_out[0] = '\0';
  try {
    if (!h) throw std::runtime_error("ink2_load_file: null engine handle");
    if (!utf8_path || !utf8_path[0]) throw std::runtime_error("ink2_load_file: empty path");
    yskn::core::MappedFile mf;
    mf.open(utf8_path);
    const std::string pfx = prefix_filter ? std::string(prefix_filter) : std::string();
    Ink2FileProbe probe{};
    int uploaded = 0;

    if (is_yskn_magic(mf)) {
      const nlohmann::json hdr = parse_and_validate_yskn_v2(mf, probe);
      for (const auto& entry : hdr.at("tensors")) {
        const std::string tname = entry.at("name").get<std::string>();
        if (!pfx.empty() && tname.compare(0, pfx.size(), pfx) != 0) continue;
        const std::string enc = entry.value("encoding", "");
        const std::string role = entry.value("role", "");
        const bool is_experts =
            (role == "experts") ||
            (entry.contains("shape") && entry.at("shape").is_array() && entry.at("shape").size() == 3);
        bool saw_factor = false;
        bool have_amax = false, have_den = false;
        float amax_val = 0.0f, den_val = 0.0f;
        for (const auto& part : entry.at("parts")) {
          const std::string pname = part.at("part").get<std::string>();
          const uint64_t off = part.at("offset").get<uint64_t>();
          const uint64_t nb = part.at("nbytes").get<uint64_t>();
          std::string reg = tname;
          if (pname == "factor") {
            reg += "_factor";
            saw_factor = true;
          } else if (pname == "format") {
            reg += "_format";
          } else if (enc != "bf16" && enc != "f32") {
            if (pname == "scale") reg += "_scale";
            else if (pname == "amax") {
              reg += "_amax";
              if (!is_experts && nb == sizeof(float)) {
                std::memcpy(&amax_val, mf.data() + off, sizeof(float));
                have_amax = true;
              }
            } else if (pname == "denominator") {
              reg += "_den";
              if (!is_experts && nb == sizeof(float)) {
                std::memcpy(&den_val, mf.data() + off, sizeof(float));
                have_den = true;
              }
            }
          }
          if (ink2_set_tensor(h, reg.c_str(), mf.data() + off, static_cast<long long>(nb)) != 0) {
            const char* le = ink2_last_error(h);
            throw std::runtime_error(le && le[0] ? le : ("ink2_set_tensor failed for " + reg));
          }
          mf.release_file_pages(static_cast<size_t>(off), static_cast<size_t>(nb));
          ++uploaded;
        }
        if (enc == "nvfp4" && !is_experts && !saw_factor && have_amax && have_den && den_val != 0.0f) {
          const float fac = amax_val / den_val;
          const std::string fac_name = tname + "_factor";
          if (ink2_set_tensor(h, fac_name.c_str(), &fac, static_cast<long long>(sizeof(float))) != 0) {
            const char* le = ink2_last_error(h);
            throw std::runtime_error(le && le[0] ? le : ("ink2_set_tensor failed for " + fac_name));
          }
          ++uploaded;
        }
      }
    } else {
      const nlohmann::json hdr = parse_and_validate_safetensors(mf, probe);
      const uint64_t data_off = static_cast<uint64_t>(probe.data_offset);
      for (auto it = hdr.begin(); it != hdr.end(); ++it) {
        if (it.key() == "__metadata__") continue;
        if (!pfx.empty() && it.key().compare(0, pfx.size(), pfx) != 0) continue;
        const auto& t = it.value();
        const uint64_t off0 = t.at("data_offsets").at(0).get<uint64_t>();
        const uint64_t off1 = t.at("data_offsets").at(1).get<uint64_t>();
        const uint64_t nb = off1 - off0;
        if (nb == 0) continue;
        if (ink2_set_tensor(h, it.key().c_str(), mf.data() + data_off + off0, static_cast<long long>(nb)) != 0) {
          const char* le = ink2_last_error(h);
          throw std::runtime_error(le && le[0] ? le : ("ink2_set_tensor failed for " + it.key()));
        }
        mf.release_file_pages(static_cast<size_t>(data_off + off0), static_cast<size_t>(nb));
        ++uploaded;
      }
    }
    return uploaded;
  } catch (const std::exception& ex) {
    write_err(err_out, err_cap, ex.what());
    return -1;
  }
}
