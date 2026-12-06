// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
// Unified 2-GPU Tensor Parallelism AllReduce & Sharded-Vocab Merge communicator (CUDA & HIP).
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace yskn::tp {

enum class TpMode : uint8_t {
  SameGpu        = 1,
  P2P            = 2,
  PinnedHost     = 3,
  PinnedHostBf16 = 4,
};

/// 2-GPU Tensor Parallelism communicator supporting Same-GPU zero-copy, direct P2P Pull-Add,
/// and 8-chunk full-duplex pipelined Pinned-Host (optionally BF16-compressed) async DMA.
/// Explicitly instantiated for `ElemT` = `float`, `long long`, and `uint16_t` (BF16).
template <typename ElemT>
class Tp2Comm {
 public:
  static constexpr int kChunks = 8;

  Tp2Comm() noexcept = default;
  ~Tp2Comm() noexcept { destroy(); }

  Tp2Comm(const Tp2Comm&) = delete;
  Tp2Comm& operator=(const Tp2Comm&) = delete;

  /// Initialize communicator for devices `(dev0, dev1)` with capacity `max_elems` elements.
  /// Selects SameGpu (dev0==dev1 && allow_p2p), P2P (bidirectional peer access), or PinnedHost / PinnedHostBf16.
  void init(int dev0, int dev1, size_t max_elems, bool allow_p2p = true, bool prefer_bf16_host = false);

  /// Release all CUDA/HIP streams, events, device buffers, and pinned host staging memory.
  void destroy() noexcept;

  TpMode mode() const noexcept { return mode_; }
  int dev0() const noexcept { return dev0_; }
  int dev1() const noexcept { return dev1_; }
  size_t max_elems() const noexcept { return max_elems_; }
  bool is_initialized() const noexcept { return initialized_; }

  /// Asynchronous AllReduce-Sum: `buf0[i] = buf1[i] = buf0[i] + buf1[i]` for `i in [0, count)`.
  /// `buf0` resides on `dev0` (stream `st0`), `buf1` resides on `dev1` (stream `st1`).
  /// 100% Volta `sm_70` and AMD ROCm HIP safe; zero host synchronization on active async paths.
  void allreduce_sum(ElemT* buf0, ElemT* buf1, size_t count, cudaStream_t st0, cudaStream_t st1);

  /// Sharded-Vocab Argmax merge (rank 0 `[rows]` on `dev0` + rank 1 `[rows]` on `dev1` -> `dev0`).
  /// Breaks ties deterministically by smaller global token index. `out_val` is optional (`nullptr` allowed).
  void merge_argmax(const float* v0, const int* i0, const float* v1, const int* i1,
                    int rows, int* out_idx, float* out_val, cudaStream_t st0, cudaStream_t st1);

  /// Sharded-Vocab Top-K merge (each rank supplies `[rows, K]` sorted descending -> global `[rows, K]` on `dev0`).
  /// `out_val` is optional (`nullptr` allowed).
  void merge_topk(const float* v0, const int* i0, const float* v1, const int* i1,
                  int rows, int K, int* out_idx, float* out_val, cudaStream_t st0, cudaStream_t st1);

  /// Sharded-Vocab exact NLL merge (per-row `(max_logit, sum_exp, target_logit)` from ranks 0 & 1 -> `dev0`).
  void merge_nll(const float* max0, const float* sum0, const float* tlog0,
                 const float* max1, const float* sum1, const float* tlog1,
                 int rows, float* out_nll, cudaStream_t st0, cudaStream_t st1);

 private:
  void ensure_merge_staging(size_t bytes);

  int dev0_ = 0;
  int dev1_ = 0;
  size_t max_elems_ = 0;
  TpMode mode_ = TpMode::PinnedHost;
  bool initialized_ = false;
  bool mapped_zc_ = false;

  cudaStream_t s0_d2h_ = nullptr;
  cudaStream_t s0_h2d_ = nullptr;
  cudaStream_t s1_d2h_ = nullptr;
  cudaStream_t s1_h2d_ = nullptr;

  cudaEvent_t ev0_ = nullptr;
  cudaEvent_t ev1_ = nullptr;
  cudaEvent_t ev0_done_ = nullptr;
  cudaEvent_t ev1_done_ = nullptr;
  cudaEvent_t ev0_d2h_[kChunks] = {};
  cudaEvent_t ev0_h2d_[kChunks] = {};
  cudaEvent_t ev1_d2h_[kChunks] = {};
  cudaEvent_t ev1_h2d_[kChunks] = {};

  ElemT* tmp0_ = nullptr;
  ElemT* tmp1_ = nullptr;
  uint16_t* bf16_tx0_ = nullptr;
  uint16_t* bf16_rx0_ = nullptr;
  uint16_t* bf16_tx1_ = nullptr;
  uint16_t* bf16_rx1_ = nullptr;

  void* h0_ = nullptr;
  void* h1_ = nullptr;
  ElemT* d_h0_r0_ = nullptr;
  ElemT* d_h1_r0_ = nullptr;
  ElemT* d_h0_r1_ = nullptr;
  ElemT* d_h1_r1_ = nullptr;

  // Lazy pinned-host / device staging buffers for non-P2P cross-device sharded-vocab merges.
  void* h_merge_ = nullptr;
  void* d_merge0_ = nullptr;
  size_t merge_bytes_ = 0;
};

extern template class Tp2Comm<float>;
extern template class Tp2Comm<long long>;
extern template class Tp2Comm<uint16_t>;

// Standalone single-stream merge launchers (usable directly when peer buffers are local or P2P-accessible).
void launch_tp2_merge_argmax(const float* v0, const int* i0, const float* v1, const int* i1,
                             int rows, int* out_idx, float* out_val, cudaStream_t stream);
void launch_tp2_merge_topk(const float* v0, const int* i0, const float* v1, const int* i1,
                           int rows, int K, int* out_idx, float* out_val, cudaStream_t stream);
void launch_tp2_merge_nll(const float* max0, const float* sum0, const float* tlog0,
                          const float* max1, const float* sum1, const float* tlog1,
                          int rows, float* out_nll, cudaStream_t stream);

}  // namespace yskn::tp
