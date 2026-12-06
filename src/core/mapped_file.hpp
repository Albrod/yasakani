// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

#if defined(_WIN32)
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#else
#  include <fcntl.h>
#  include <sys/mman.h>
#  include <sys/stat.h>
#  include <unistd.h>
#  include <mutex>
#  include <vector>
#endif

namespace yskn::core {

#if !defined(_WIN32)
namespace detail {

struct MappingRec {
  const uint8_t* data;
  size_t size;
  int fd;
};

inline std::mutex& mapping_mu() {
  static std::mutex m;
  return m;
}

inline std::vector<MappingRec>& mappings() {
  static std::vector<MappingRec> v;
  return v;
}

inline void advise_drop_pages(const uint8_t* base, size_t file_size, int fd,
                              size_t offset, size_t len) noexcept {
  if (!base || file_size == 0 || offset >= file_size) return;
  const size_t avail = file_size - offset;
  const size_t n = (len == 0 || len > avail) ? avail : len;
  if (n == 0) return;
  const long ps = sysconf(_SC_PAGESIZE);
  const size_t page = (ps > 0) ? static_cast<size_t>(ps) : 4096u;
  const size_t lo = (offset / page) * page;
  const size_t hi = (offset + n == file_size) ? file_size : ((offset + n) / page) * page;
  if (hi <= lo) return;
  (void)madvise(const_cast<uint8_t*>(base + lo), hi - lo, MADV_DONTNEED);
#if defined(POSIX_FADV_DONTNEED)
  if (fd >= 0) {
    (void)posix_fadvise(fd, static_cast<off_t>(lo), static_cast<off_t>(hi - lo), POSIX_FADV_DONTNEED);
  }
#else
  (void)fd;
#endif
}

}  // namespace detail
#endif

/// Drop page-cache pages backing `[p, p + n)` if the address lies within an open `MappedFile`.
/// Returns true when the range belonged to a registered file mapping; always false on Windows.
inline bool release_file_pages(const void* p, size_t n) noexcept {
#if defined(_WIN32)
  (void)p;
  (void)n;
  return false;
#else
  if (!p || n == 0) return false;
  const auto* b = static_cast<const uint8_t*>(p);
  std::lock_guard<std::mutex> lock(detail::mapping_mu());
  for (const detail::MappingRec& m : detail::mappings()) {
    if (b < m.data || b + n > m.data + m.size) continue;
    const size_t off = static_cast<size_t>(b - m.data);
    detail::advise_drop_pages(m.data, m.size, m.fd, off, n);
    return true;
  }
  return false;
#endif
}

/// Read-only memory-mapped file with full Windows UTF-8 path support and POSIX page-cache eviction.
class MappedFile {
 public:
  MappedFile() noexcept = default;
  explicit MappedFile(const std::string& utf8_path) { open(utf8_path); }
  ~MappedFile() noexcept { close(); }

  MappedFile(const MappedFile&) = delete;
  MappedFile& operator=(const MappedFile&) = delete;

  MappedFile(MappedFile&& o) noexcept { swap(o); }
  MappedFile& operator=(MappedFile&& o) noexcept {
    if (this != &o) {
      close();
      swap(o);
    }
    return *this;
  }

  /// Open and map `utf8_path` read-only.
  /// Windows: UTF-8 -> UTF-16 (`MultiByteToWideChar`) + `CreateFileW(FILE_FLAG_SEQUENTIAL_SCAN)` + `CreateFileMappingW`.
  /// POSIX:   `open(O_RDONLY)` + `fstat` + `mmap(PROT_READ, MAP_PRIVATE)` + `madvise(MADV_SEQUENTIAL)`.
  void open(const std::string& utf8_path) {
    close();
    if (utf8_path.empty()) {
      throw std::runtime_error("MappedFile::open: empty path");
    }
#if defined(_WIN32)
    const int wn = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, utf8_path.c_str(), -1, nullptr, 0);
    if (wn <= 0) {
      throw std::runtime_error("MappedFile::open: invalid UTF-8 path: " + utf8_path);
    }
    std::wstring wpath(static_cast<size_t>(wn), L'\0');
    if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, utf8_path.c_str(), -1, &wpath[0], wn) <= 0) {
      throw std::runtime_error("MappedFile::open: UTF-8 conversion failed: " + utf8_path);
    }
    fh_ = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                      FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (fh_ == INVALID_HANDLE_VALUE) {
      fh_ = nullptr;
      throw std::runtime_error("MappedFile::open: CreateFileW failed: " + utf8_path);
    }
    LARGE_INTEGER sz{};
    if (!GetFileSizeEx(fh_, &sz) || sz.QuadPart < 0) {
      close();
      throw std::runtime_error("MappedFile::open: GetFileSizeEx failed: " + utf8_path);
    }
    size_ = static_cast<size_t>(sz.QuadPart);
    if (size_ == 0) return;

    fm_ = CreateFileMappingW(fh_, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!fm_) {
      close();
      throw std::runtime_error("MappedFile::open: CreateFileMappingW failed: " + utf8_path);
    }
    void* view = MapViewOfFile(fm_, FILE_MAP_READ, 0, 0, 0);
    if (!view) {
      close();
      throw std::runtime_error("MappedFile::open: MapViewOfFile failed: " + utf8_path);
    }
    base_ = static_cast<const uint8_t*>(view);
#else
    fd_ = ::open(utf8_path.c_str(), O_RDONLY);
    if (fd_ < 0) {
      throw std::runtime_error("MappedFile::open: open failed: " + utf8_path);
    }
    struct stat st{};
    if (fstat(fd_, &st) != 0 || st.st_size < 0) {
      close();
      throw std::runtime_error("MappedFile::open: fstat failed: " + utf8_path);
    }
    size_ = static_cast<size_t>(st.st_size);
    if (size_ == 0) return;

    void* p = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (p == MAP_FAILED) {
      close();
      throw std::runtime_error("MappedFile::open: mmap failed: " + utf8_path);
    }
    (void)madvise(p, size_, MADV_SEQUENTIAL);
    base_ = static_cast<const uint8_t*>(p);
    {
      std::lock_guard<std::mutex> lock(detail::mapping_mu());
      detail::mappings().push_back(detail::MappingRec{base_, size_, fd_});
    }
#endif
  }

  void close() noexcept {
#if defined(_WIN32)
    if (base_) UnmapViewOfFile(base_);
    if (fm_) CloseHandle(fm_);
    if (fh_) CloseHandle(fh_);
    fm_ = nullptr;
    fh_ = nullptr;
#else
    if (base_) {
      {
        std::lock_guard<std::mutex> lock(detail::mapping_mu());
        auto& v = detail::mappings();
        for (size_t i = 0; i < v.size(); ++i) {
          if (v[i].data == base_) {
            v.erase(v.begin() + static_cast<std::ptrdiff_t>(i));
            break;
          }
        }
      }
      (void)munmap(const_cast<uint8_t*>(base_), size_);
    }
    if (fd_ >= 0) ::close(fd_);
    fd_ = -1;
#endif
    base_ = nullptr;
    size_ = 0;
  }

  /// Evict `[offset, offset + len)` (or through EOF when `len == 0`) from process mapping & OS page cache.
  /// Prevents double residency on unified-memory / WSL2 systems; no-op on Windows.
  void release_file_pages(size_t offset = 0, size_t len = 0) const noexcept {
#if defined(_WIN32)
    (void)offset;
    (void)len;
#else
    detail::advise_drop_pages(base_, size_, fd_, offset, len);
#endif
  }

  const uint8_t* data() const noexcept { return base_; }
  size_t size() const noexcept { return size_; }
  bool is_open() const noexcept { return base_ != nullptr; }

 private:
  void swap(MappedFile& o) noexcept {
    std::swap(base_, o.base_);
    std::swap(size_, o.size_);
#if defined(_WIN32)
    std::swap(fh_, o.fh_);
    std::swap(fm_, o.fm_);
#else
    std::swap(fd_, o.fd_);
#endif
  }

  const uint8_t* base_ = nullptr;
  size_t size_ = 0;
#if defined(_WIN32)
  HANDLE fh_ = nullptr;
  HANDLE fm_ = nullptr;
#else
  int fd_ = -1;
#endif
};

}  // namespace yskn::core
