// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
//
// Header-only UTF-8 <-> Windows wide-path helpers shared by `src/qwen4` and `src/qwen4_vk`.
// Avoids ANSI codepage (`CreateFileA` / `std::fopen` / narrow `std::filesystem::path`) breakage
// when model/adapter/image paths contain Japanese or other non-ASCII characters on Windows.
#pragma once

#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace yskn_q4_path {

#if defined(_WIN32)
inline std::wstring utf8_to_wide(const std::string& utf8) {
  if (utf8.empty()) return std::wstring();
  int needed = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS,
                                   utf8.data(), static_cast<int>(utf8.size()),
                                   nullptr, 0);
  DWORD flags = MB_ERR_INVALID_CHARS;
  if (needed <= 0) {
    flags = 0;
    needed = MultiByteToWideChar(CP_UTF8, 0,
                                 utf8.data(), static_cast<int>(utf8.size()),
                                 nullptr, 0);
    if (needed <= 0) {
      throw std::runtime_error("utf8_to_wide: MultiByteToWideChar failed");
    }
  }
  std::wstring out(static_cast<size_t>(needed), L'\0');
  const int written = MultiByteToWideChar(CP_UTF8, flags,
                                          utf8.data(), static_cast<int>(utf8.size()),
                                          out.data(), needed);
  if (written != needed) {
    throw std::runtime_error("utf8_to_wide: MultiByteToWideChar length mismatch");
  }
  return out;
}

inline std::string wide_to_utf8(const std::wstring& wide) {
  if (wide.empty()) return std::string();
  const int needed = WideCharToMultiByte(CP_UTF8, 0,
                                         wide.data(), static_cast<int>(wide.size()),
                                         nullptr, 0, nullptr, nullptr);
  if (needed <= 0) {
    throw std::runtime_error("wide_to_utf8: WideCharToMultiByte failed");
  }
  std::string out(static_cast<size_t>(needed), '\0');
  const int written = WideCharToMultiByte(CP_UTF8, 0,
                                          wide.data(), static_cast<int>(wide.size()),
                                          out.data(), needed, nullptr, nullptr);
  if (written != needed) {
    throw std::runtime_error("wide_to_utf8: WideCharToMultiByte length mismatch");
  }
  return out;
}
#endif

inline std::FILE* fopen_rb(const std::string& utf8_path) {
  if (utf8_path.empty()) return nullptr;
#if defined(_WIN32)
  std::wstring wpath;
  try {
    wpath = utf8_to_wide(utf8_path);
  } catch (...) {
    return nullptr;
  }
  return _wfopen(wpath.c_str(), L"rb");
#else
  return std::fopen(utf8_path.c_str(), "rb");
#endif
}

inline std::filesystem::path fs_path_from_utf8(const std::string& utf8_path) {
#if defined(_WIN32)
  return std::filesystem::path(utf8_to_wide(utf8_path));
#else
  return std::filesystem::path(utf8_path);
#endif
}

inline std::string fs_path_to_utf8(const std::filesystem::path& p) {
#if defined(_WIN32)
  return wide_to_utf8(p.wstring());
#else
  return p.string();
#endif
}

}  // namespace yskn_q4_path
