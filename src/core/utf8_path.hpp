// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
#pragma once

#include <cerrno>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>

#if defined(_WIN32)
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#  ifndef WC_ERR_INVALID_CHARS
#    define WC_ERR_INVALID_CHARS 0x00000080
#  endif
#endif

namespace yskn::core {

#if defined(_WIN32)
inline bool utf8_to_wide_nothrow(const char* s, std::wstring& out) noexcept {
  out.clear();
  if (!s) return false;
  if (*s == '\0') return true;
  const int wn = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s, -1, nullptr, 0);
  if (wn <= 0) return false;
  out.resize(static_cast<size_t>(wn - 1));
  if (wn > 1) {
    if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s, static_cast<int>(std::char_traits<char>::length(s)),
                            &out[0], wn - 1) <= 0) {
      out.clear();
      return false;
    }
  }
  return true;
}
#endif

/// UTF-8-aware `fopen` across Windows (`_wfopen` via UTF-16 conversion) and POSIX (`std::fopen`).
inline std::FILE* fopen_utf8(const char* path_utf8, const char* mode_ascii) noexcept {
  if (!path_utf8 || !mode_ascii) {
    errno = EINVAL;
    return nullptr;
  }
#if defined(_WIN32)
  std::wstring wpath;
  std::wstring wmode;
  if (!utf8_to_wide_nothrow(path_utf8, wpath) || !utf8_to_wide_nothrow(mode_ascii, wmode)) {
    errno = EINVAL;
    return nullptr;
  }
  return ::_wfopen(wpath.c_str(), wmode.c_str());
#else
  return std::fopen(path_utf8, mode_ascii);
#endif
}

/// Construct `std::filesystem::path` from a UTF-8 `std::string` on both Windows and POSIX.
inline std::filesystem::path path_from_utf8(const std::string& utf8_path) {
  if (utf8_path.empty()) return std::filesystem::path{};
#if defined(_WIN32)
  std::wstring wpath;
  if (!utf8_to_wide_nothrow(utf8_path.c_str(), wpath)) {
    throw std::runtime_error("Invalid UTF-8 filesystem path");
  }
  return std::filesystem::path(wpath);
#else
  return std::filesystem::path(utf8_path);
#endif
}

/// Convert `std::filesystem::path` back to a UTF-8 `std::string` on both Windows and POSIX.
inline std::string path_to_utf8(const std::filesystem::path& p) {
#if defined(_WIN32)
  const std::wstring& w = p.native();
  if (w.empty()) return std::string{};
  const int n = WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, w.data(), static_cast<int>(w.size()),
                                    nullptr, 0, nullptr, nullptr);
  if (n <= 0) {
    throw std::runtime_error("Invalid wide filesystem path for UTF-8 conversion");
  }
  std::string out(static_cast<size_t>(n), '\0');
  if (WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, w.data(), static_cast<int>(w.size()),
                          &out[0], n, nullptr, nullptr) <= 0) {
    throw std::runtime_error("Wide-to-UTF-8 filesystem path conversion failed");
  }
  return out;
#else
  return p.string();
#endif
}

}  // namespace yskn::core
