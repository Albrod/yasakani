// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <functional>
#include <list>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>

namespace yskn::core {

/// RAII CUDA/HIP stream capture guard. Guarantees `cudaStreamEndCapture` and
/// `cudaGraphDestroy` on stack unwind if an exception occurs before `end()`.
class ScopedGraphCapture {
 public:
  explicit ScopedGraphCapture(cudaStream_t stream,
                              cudaStreamCaptureMode mode = cudaStreamCaptureModeThreadLocal)
      : stream_(stream), active_(false) {
    const cudaError_t e = cudaStreamBeginCapture(stream_, mode);
    if (e != cudaSuccess) {
      throw std::runtime_error(std::string("ScopedGraphCapture: cudaStreamBeginCapture failed: ") +
                               cudaGetErrorString(e));
    }
    active_ = true;
  }

  ScopedGraphCapture(const ScopedGraphCapture&) = delete;
  ScopedGraphCapture& operator=(const ScopedGraphCapture&) = delete;
  ScopedGraphCapture(ScopedGraphCapture&&) = delete;
  ScopedGraphCapture& operator=(ScopedGraphCapture&&) = delete;

  ~ScopedGraphCapture() noexcept {
    if (active_) {
      cudaGraph_t partial = nullptr;
      (void)cudaStreamEndCapture(stream_, &partial);
      if (partial) (void)cudaGraphDestroy(partial);
      active_ = false;
    }
  }

  /// Finalize stream capture and return the captured `cudaGraph_t` (caller owns it).
  cudaGraph_t end() {
    if (!active_) {
      throw std::runtime_error("ScopedGraphCapture::end: capture is not active");
    }
    active_ = false;
    cudaGraph_t graph = nullptr;
    const cudaError_t e = cudaStreamEndCapture(stream_, &graph);
    if (e != cudaSuccess) {
      if (graph) (void)cudaGraphDestroy(graph);
      throw std::runtime_error(std::string("ScopedGraphCapture: cudaStreamEndCapture failed: ") +
                               cudaGetErrorString(e));
    }
    return graph;
  }

  bool active() const noexcept { return active_; }

 private:
  cudaStream_t stream_ = nullptr;
  bool active_ = false;
};

/// Exception-safe CUDA/HIP Graph cache with optional bounded LRU eviction (`MaxEntries == 0` = unbounded).
template <typename KeyT, size_t MaxEntries = 32, typename Compare = std::less<KeyT>>
class GraphCache {
 public:
  GraphCache() = default;
  ~GraphCache() noexcept { invalidate_all(); }

  GraphCache(const GraphCache&) = delete;
  GraphCache& operator=(const GraphCache&) = delete;

  GraphCache(GraphCache&& o) noexcept : lru_(std::move(o.lru_)), index_(std::move(o.index_)) {
    o.lru_.clear();
    o.index_.clear();
  }

  GraphCache& operator=(GraphCache&& o) noexcept {
    if (this != &o) {
      invalidate_all();
      lru_ = std::move(o.lru_);
      index_ = std::move(o.index_);
      o.lru_.clear();
      o.index_.clear();
    }
    return *this;
  }

  /// Look up a cached executable graph (updates LRU recency on hit). Returns `nullptr` on miss.
  cudaGraphExec_t find(const KeyT& key) noexcept {
    auto it = index_.find(key);
    if (it == index_.end()) return nullptr;
    lru_.splice(lru_.begin(), lru_, it->second);
    return it->second->exec;
  }

  /// Return cached `cudaGraphExec_t` for `key`, or capture + instantiate via `record_fn()` on miss.
  template <class RecordFn>
  cudaGraphExec_t get_or_capture(
      const KeyT& key, cudaStream_t stream, RecordFn&& record_fn,
      cudaStreamCaptureMode mode = cudaStreamCaptureModeThreadLocal) {
    if (cudaGraphExec_t hit = find(key)) {
      return hit;
    }

    const cudaError_t se = cudaStreamSynchronize(stream);
    if (se != cudaSuccess) {
      throw std::runtime_error(std::string("GraphCache: cudaStreamSynchronize before capture failed: ") +
                               cudaGetErrorString(se));
    }

    cudaGraph_t graph = nullptr;
    {
      ScopedGraphCapture cap(stream, mode);
      record_fn();
      graph = cap.end();
    }

    cudaGraphExec_t exec = nullptr;
    const cudaError_t ie = cudaGraphInstantiate(&exec, graph, 0);
    (void)cudaGraphDestroy(graph);
    if (ie != cudaSuccess) {
      if (exec) (void)cudaGraphExecDestroy(exec);
      throw std::runtime_error(std::string("GraphCache: cudaGraphInstantiate failed: ") +
                               cudaGetErrorString(ie));
    }

    if constexpr (MaxEntries > 0) {
      while (lru_.size() >= MaxEntries) {
        Entry& victim = lru_.back();
        if (victim.exec) (void)cudaGraphExecDestroy(victim.exec);
        index_.erase(victim.key);
        lru_.pop_back();
      }
    }

    try {
      lru_.push_front(Entry{key, exec});
      index_.emplace(lru_.front().key, lru_.begin());
    } catch (...) {
      if (!lru_.empty() && lru_.front().exec == exec) {
        lru_.pop_front();
      }
      (void)cudaGraphExecDestroy(exec);
      throw;
    }
    return exec;
  }

  /// Capture if missing and launch immediately on `stream`.
  template <class RecordFn>
  void launch(const KeyT& key, cudaStream_t stream, RecordFn&& record_fn,
              cudaStreamCaptureMode mode = cudaStreamCaptureModeThreadLocal) {
    cudaGraphExec_t exec = get_or_capture(key, stream, std::forward<RecordFn>(record_fn), mode);
    const cudaError_t le = cudaGraphLaunch(exec, stream);
    if (le != cudaSuccess) {
      throw std::runtime_error(std::string("GraphCache: cudaGraphLaunch failed: ") +
                               cudaGetErrorString(le));
    }
  }

  void invalidate(const KeyT& key) noexcept {
    auto it = index_.find(key);
    if (it == index_.end()) return;
    if (it->second->exec) (void)cudaGraphExecDestroy(it->second->exec);
    lru_.erase(it->second);
    index_.erase(it);
  }

  void invalidate_all() noexcept {
    for (auto& e : lru_) {
      if (e.exec) (void)cudaGraphExecDestroy(e.exec);
    }
    lru_.clear();
    index_.clear();
  }

  size_t size() const noexcept { return lru_.size(); }
  bool empty() const noexcept { return lru_.empty(); }

 private:
  struct Entry {
    KeyT key;
    cudaGraphExec_t exec = nullptr;
  };

  using ListType = std::list<Entry>;
  using MapType = std::map<KeyT, typename ListType::iterator, Compare>;

  ListType lru_;
  MapType index_;
};

}  // namespace yskn::core
