// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
// Universal stackable subblock directional steering (`steer_v1`, `steer_v2` CAST & raw `.f32`)
// for FP32 (`float`) and BF16 (`uint16_t`) activations across all YASAKANI engines.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace yskn::core {

struct SteerSpec {
  std::string raw;
  std::string path;
  float scale = 1.0f;
  bool has_attn = false;
  float attn = 1.0f;
  bool has_ffn = false;
  float ffn = 1.0f;
  bool has_norm = false;
  bool preserve_norm = false;
  bool has_alpha = false;
  float alpha = 1.0f;
  bool has_tau_shift = false;
  float tau_shift = 0.0f;
};

/// Parse `FILE[:scale=S,attn=A,ffn=F,norm=0|1,alpha=A,tau_shift=T]` (preserves Windows `C:\...` drive prefixes).
SteerSpec parse_steer_spec(const std::string& raw);

/// Device descriptor for one stacked steering entry at a single `(layer, site)`.
struct SteerLayerOp {
  const float* d_in = nullptr;     // [K, D]
  const float* d_out = nullptr;    // [K, D] (may alias d_in when symmetric)
  const float* d_scale = nullptr;  // [K] effective scale (global_scale * block_mult * layer_scale)
  int32_t K = 0;
  int32_t preserve_norm = 0;       // 0 or 1
  // Optional steer_v2 CAST (Conditional Activation Steering) tensors:
  const float* d_gate = nullptr;   // [M, D] unit detector vectors
  const float* d_add = nullptr;    // [M, D] additive steering vectors
  const float* d_tau = nullptr;    // [M] cosine thresholds (with tau_shift applied)
  const float* d_cap = nullptr;    // [M] clamp ceilings
  const float* d_alpha = nullptr;  // [M] effective alphas
  int32_t M = 0;
  unsigned long long* d_fired_cnt = nullptr;
  unsigned long long* d_total_cnt = nullptr;
};

/// Launch directional projection across `n_ops` stacked entries in-place on `d_y [T, D]`.
/// Supported `ActT`: `float` (FP32, 0-ULP parity with Qwen4) and `uint16_t` (BF16, FP32 internal math).
/// Uses SMEM path for `D <= 4096` (up to 32 KiB) and scratch path for `D > 4096` (32 B static SMEM).
template <typename ActT>
void launch_steer_subblock(
    ActT* d_y, int T, int D, const SteerLayerOp* d_ops, int n_ops,
    float* d_scratch_opt, size_t scratch_floats, cudaStream_t stream);

extern template void launch_steer_subblock<float>(
    float*, int, int, const SteerLayerOp*, int, float*, size_t, cudaStream_t);
extern template void launch_steer_subblock<uint16_t>(
    uint16_t*, int, int, const SteerLayerOp*, int, float*, size_t, cudaStream_t);

/// Engine-agnostic stackable directional steering manager.
/// Zero hot-path overhead when disabled (`any_active_ == false` -> 0 kernels, 0 VRAM, 0 Graph nodes).
class SteerHook {
 public:
  SteerHook() = default;
  ~SteerHook() noexcept { clear(); }

  SteerHook(const SteerHook&) = delete;
  SteerHook& operator=(const SteerHook&) = delete;

  void clear() noexcept;

  /// Parse, validate, and append one `--steer` spec onto the active stack.
  /// Allocates GPU memory ONLY for active (nonzero-scale, nonzero-vector) layer subblocks.
  void add_spec(const std::string& raw_spec, int hidden_size, int num_layers,
                cudaStream_t stream, int max_tokens = 512);

  bool has_any() const noexcept { return any_active_; }
  bool has_attn(int layer) const noexcept {
    return any_active_ && layer >= 0 && layer < num_layers_ &&
           attn_cnt_[static_cast<size_t>(layer)] > 0;
  }
  bool has_ffn(int layer) const noexcept {
    return any_active_ && layer >= 0 && layer < num_layers_ &&
           ffn_cnt_[static_cast<size_t>(layer)] > 0;
  }
  int count() const noexcept { return static_cast<int>(entries_.size()); }
  size_t vram_bytes() const noexcept { return total_vram_bytes_; }
  /// Deterministic 64-bit FNV-1a hash over all loaded steering entries (0 when `count() == 0`).
  uint64_t state_hash() const noexcept;
  void stats(uint64_t* out_fired, uint64_t* out_total, cudaStream_t stream) const;
  void reset_stats(cudaStream_t stream);

  template <typename ActT>
  void apply_attn(int layer, ActT* d_y, int T, cudaStream_t stream) const {
    apply_site(attn_off_, attn_cnt_, layer, d_y, T, stream);
  }

  template <typename ActT>
  void apply_ffn(int layer, ActT* d_y, int T, cudaStream_t stream) const {
    apply_site(ffn_off_, ffn_cnt_, layer, d_y, T, stream);
  }

 private:
  struct GpuAlloc {
    void* ptr = nullptr;
    size_t bytes = 0;
  };

  struct LayerSlice {
    const float* d_in = nullptr;
    const float* d_out = nullptr;
    const float* d_scale = nullptr;
    int32_t K = 0;
    int32_t preserve_norm = 0;
    const float* d_gate = nullptr;
    const float* d_add = nullptr;
    const float* d_tau = nullptr;
    const float* d_cap = nullptr;
    const float* d_alpha = nullptr;
    int32_t M = 0;
  };

  struct LoadedEntry {
    SteerSpec spec;
    uint64_t content_hash = 0;
    std::vector<GpuAlloc> gpu_allocs;
    std::vector<LayerSlice> attn_slices;  // [L]
    std::vector<LayerSlice> ffn_slices;   // [L]
  };

  void rebuild_device_table(cudaStream_t stream);

  template <typename ActT>
  void apply_site(const std::vector<int>& offs, const std::vector<int>& cnts,
                  int layer, ActT* d_y, int T, cudaStream_t stream) const {
    if (!any_active_ || layer < 0 || layer >= num_layers_ || T <= 0 || !d_all_ops_) return;
    const int cnt = cnts[static_cast<size_t>(layer)];
    if (cnt <= 0) return;
    const int off = offs[static_cast<size_t>(layer)];
    launch_steer_subblock<ActT>(
        d_y, T, hidden_size_, d_all_ops_ + off, cnt,
        d_large_scratch_, d_large_scratch_floats_, stream);
  }

  int hidden_size_ = 0;
  int num_layers_ = 0;
  int max_tokens_ = 512;
  bool any_active_ = false;
  size_t total_vram_bytes_ = 0;

  std::vector<std::unique_ptr<LoadedEntry>> entries_;
  SteerLayerOp* d_all_ops_ = nullptr;
  size_t d_all_ops_bytes_ = 0;
  float* d_large_scratch_ = nullptr;
  size_t d_large_scratch_floats_ = 0;
  unsigned long long* d_stats_ = nullptr;  // [0]=fired, [1]=total
  std::vector<int> attn_off_;
  std::vector<int> attn_cnt_;
  std::vector<int> ffn_off_;
  std::vector<int> ffn_cnt_;
};

}  // namespace yskn::core
