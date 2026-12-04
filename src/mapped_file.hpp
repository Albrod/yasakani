// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
#pragma once


#include <cstdint>
#include <cstddef>
#include <string>
#include <stdexcept>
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
#  include <sys/mman.h>
#  include <sys/stat.h>
#  include <fcntl.h>
#  include <unistd.h>
#  include <mutex>
#  include <vector>
#endif

namespace ysknio {

#if !defined(_WIN32)
// The read-only file mappings of this process, so that the pages of a file region that has been copied to the GPU can be
// dropped from the page cache (release_file_pages). Needed on the RTX Spark under WSL2: there the page cache of a 12-16 GB
// model is memory Windows does not get back, and Windows itself has only about 30 GB beside the GPU's share (devmem.cpp).
struct MappingRec { const uint8_t* data; size_t size; int fd; };
inline std::mutex& mapping_mu() { static std::mutex m; return m; }
inline std::vector<MappingRec>& mappings() { static std::vector<MappingRec> v; return v; }

// Drop the pages of [p, p + n) from this process and from the page cache, if the range lies in a file mapping of a MappedFile.
// Later reads of the range read the file again (the mappings are read-only and private, so nothing is lost). Other memory is
// left alone. Returns true when the range was in a file mapping.
inline bool release_file_pages(const void* p, size_t n) {
  if (!p || n == 0) return false;
  const uint8_t* b = static_cast<const uint8_t*>(p);
  std::lock_guard<std::mutex> l(mapping_mu());
  for (const MappingRec& m : mappings()) {
    if (b < m.data || b + n > m.data + m.size) continue;
    const size_t page = (size_t)sysconf(_SC_PAGESIZE);
    const size_t off = (size_t)(b - m.data);
    const size_t lo = off / page * page;                              // whole pages that lie inside the range ...
    const size_t hi = off + n == m.size ? m.size : (off + n) / page * page;
    if (hi <= lo) return true;
    madvise((void*)(m.data + lo), hi - lo, MADV_DONTNEED);            // ... unmapped here (a page still mapped is not dropped)
#if defined(POSIX_FADV_DONTNEED)
    posix_fadvise(m.fd, (off_t)lo, (off_t)(hi - lo), POSIX_FADV_DONTNEED);  // ... and dropped from the page cache
#endif
    return true;
  }
  return false;
}
#endif

class MappedFile {
public:
  MappedFile() = default;
  explicit MappedFile(const std::string& path) { open(path); }
  MappedFile(const MappedFile&) = delete;
  MappedFile& operator=(const MappedFile&) = delete;
  MappedFile(MappedFile&& o) noexcept { swap(o); }
  MappedFile& operator=(MappedFile&& o) noexcept { if (this != &o) { close(); swap(o); } return *this; }
  ~MappedFile() { close(); }

  const uint8_t* data() const { return data_; }
  size_t size() const { return size_; }

  void open(const std::string& path) {
    close();
#if defined(_WIN32)
    const int wn = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
    if (wn <= 0) throw std::runtime_error("bad UTF-8 path: " + path);
    std::wstring w((size_t)wn, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, &w[0], wn);
    file_ = CreateFileW(w.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file_ == INVALID_HANDLE_VALUE) { file_ = nullptr; throw std::runtime_error("open failed: " + path); }
    LARGE_INTEGER sz; if (!GetFileSizeEx(file_, &sz)) { close(); throw std::runtime_error("size failed: " + path); }
    size_ = (size_t)sz.QuadPart;
    if (size_ == 0) return;
    map_ = CreateFileMappingW(file_, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!map_) { close(); throw std::runtime_error("CreateFileMapping failed: " + path); }
    data_ = (const uint8_t*)MapViewOfFile(map_, FILE_MAP_READ, 0, 0, 0);
    if (!data_) { close(); throw std::runtime_error("MapViewOfFile failed: " + path); }
#else
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) throw std::runtime_error("open failed: " + path);
    struct stat st; if (fstat(fd_, &st) != 0) { close(); throw std::runtime_error("fstat failed: " + path); }
    size_ = (size_t)st.st_size;
    if (size_ == 0) return;
    void* p = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (p == MAP_FAILED) { close(); throw std::runtime_error("mmap failed: " + path); }
    data_ = (const uint8_t*)p;
    { std::lock_guard<std::mutex> l(mapping_mu()); mappings().push_back(MappingRec{data_, size_, fd_}); }
#endif
  }

  void close() {
#if defined(_WIN32)
    if (data_) UnmapViewOfFile(data_);
    if (map_) CloseHandle(map_);
    if (file_) CloseHandle(file_);
    map_ = nullptr; file_ = nullptr;
#else
    if (data_) {
      std::lock_guard<std::mutex> l(mapping_mu());
      auto& v = mappings();
      for (size_t i = 0; i < v.size(); ++i) if (v[i].data == data_) { v.erase(v.begin() + (std::ptrdiff_t)i); break; }
    }
    if (data_) munmap((void*)data_, size_);
    if (fd_ >= 0) ::close(fd_);
    fd_ = -1;
#endif
    data_ = nullptr; size_ = 0;
  }

private:
  void swap(MappedFile& o) noexcept {
    std::swap(data_, o.data_); std::swap(size_, o.size_);
#if defined(_WIN32)
    std::swap(file_, o.file_); std::swap(map_, o.map_);
#else
    std::swap(fd_, o.fd_);
#endif
  }
  const uint8_t* data_ = nullptr;
  size_t size_ = 0;
#if defined(_WIN32)
  HANDLE file_ = nullptr;
  HANDLE map_ = nullptr;
#else
  int fd_ = -1;
#endif
};

} 
