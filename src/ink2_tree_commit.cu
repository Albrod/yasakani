// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
// The tree commit of the Inkling-2 engine on the GPU, run after every verified tree step: the short-convolution history
// commit of all layer visits along the accepted path (launch_tree_commit_sconv), the compaction of the drafter's tap
// rows to the accepted nodes (launch_tree_compact_taps), and the switch that tells the engine whether both exist
// (tree_commit_ready).
//
// Both parts only move 32-bit values.  The kernels below therefore see every buffer as raw 32-bit words (or as groups of
// four words for 16-byte accesses) and never as floats, so that no floating-point operation can touch a value: NaN
// payloads, infinities, signed zeros and subnormal numbers are copied as they are.
//
// Both launchers only enqueue kernels on the given stream.  They do not allocate, synchronize, read device memory on the
// host or call anything that is illegal during stream capture.
#include "ink2_kernels.cuh"

#include <cstddef>
#include <cstdint>

namespace yskn::ink2 {

namespace {

// Threads per block of the history commit and of the tap compaction.
constexpr int kHistThreads = 128;
constexpr int kTapThreads = 128;
// Most blocks along x and along y of one launch; larger problems are covered by grid-stride loops.
constexpr long long kMaxBlocksX = 1LL << 16;
constexpr int kMaxBlocksY = 65535;
// Tree capacity: rows of the tap buffers that a path of the tree step can name, and the longest committed path.
constexpr int kTreeRows = 12;
// Number of tap buffers that the compaction moves.
constexpr int kTapBuffers = 4;

bool aligned_16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; }

unsigned int blocks_for(long long items, int threads) {
  long long b = (items + threads - 1) / threads;
  if (b < 1) b = 1;
  if (b > kMaxBlocksX) b = kMaxBlocksX;
  return static_cast<unsigned int>(b);
}

// ---- Short-convolution history commit -------------------------------------------------------------------------------
//
// Each visit has four short-convolution streams (K, V, A, F: the inputs of the key, value, attention-output and
// expert-output convolutions), and its history holds three rows of each stream: row 2 the newest input, row 0 the
// oldest.  The verification stages every tree node's inputs instead of changing the history.  The commit then makes
// every channel's rows 0, 1 and 2 the last three elements of the sequence a0, a1, a2, x_0, ..., x_{n-1}, where a0, a1
// and a2 are the rows before the call and x_k is the staged value of path entry k: what sequential decoding of the
// accepted tokens would have left.  So two calls over the two parts of a split path give the same history as one call
// over the whole path.
//
// One thread owns one copy unit W (one word, or four consecutive words) of one channel group of one visit, in all three
// history rows.  It reads everything its three new rows need (the newest kKeep staged values of the path, and for
// kKeep < 3 the old rows that survive), then writes the three rows.  No other thread touches these words, so the
// in-place update has no race and needs no synchronization.
//
// Units of the arguments: kv and hd are the key/value width and the hidden width in copy units, rec = 2 kv + 2 hd is
// the length of a staging record (the inputs of one node at one visit), and a visit's history block is 3 rec long.
// Inside a record the streams K, V, A and F follow each other, so channel ch of the record belongs to the stream that
// starts at "first" (0, kv, 2 kv or 2 kv + hd) with width w, and its history row r sits at 2 first + ch + r w inside
// the visit's block (the stream offsets of the history are three times those of the record).
//
// newest: the last kKeep entries of the path, oldest first.  The sequence above then ends in
//   kKeep 1 (n = 1):  a1, a2, x_{n-1}
//   kKeep 2 (n = 2):  a2, x_{n-2}, x_{n-1}
//   kKeep 3 (n >= 3): x_{n-3}, x_{n-2}, x_{n-1}
template <int kKeep, typename W>
__global__ void __launch_bounds__(kHistThreads)
commit_history_rows(W* __restrict__ hist, const W* __restrict__ stage, const int32_t* __restrict__ newest,
                    int visits, int records_per_visit, long long kv, long long hd) {
  int node[kKeep];
#pragma unroll
  for (int k = 0; k < kKeep; ++k) node[k] = __ldg(newest + k);

  const long long rec = 2 * kv + 2 * hd;
  const long long ch_step = static_cast<long long>(gridDim.x) * blockDim.x;
  for (long long v = blockIdx.y; v < visits; v += gridDim.y) {
    W* block = hist + v * 3 * rec;
    const W* records = stage + v * static_cast<long long>(records_per_visit) * rec;
    for (long long ch = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; ch < rec; ch += ch_step) {
      long long first;
      long long w;
      if (ch < kv) {
        first = 0;
        w = kv;
      } else if (ch < 2 * kv) {
        first = kv;
        w = kv;
      } else if (ch < 2 * kv + hd) {
        first = 2 * kv;
        w = hd;
      } else {
        first = 2 * kv + hd;
        w = hd;
      }
      W* row0 = block + 2 * first + ch;

      W x[kKeep];
#pragma unroll
      for (int k = 0; k < kKeep; ++k) x[k] = records[static_cast<long long>(node[k]) * rec + ch];

      if constexpr (kKeep == 1) {
        const W a1 = row0[w];
        const W a2 = row0[2 * w];
        row0[0] = a1;
        row0[w] = a2;
        row0[2 * w] = x[0];
      } else if constexpr (kKeep == 2) {
        const W a2 = row0[2 * w];
        row0[0] = a2;
        row0[w] = x[0];
        row0[2 * w] = x[1];
      } else {
        row0[0] = x[0];
        row0[w] = x[1];
        row0[2 * w] = x[2];
      }
    }
  }
}

template <int kKeep, typename W>
void enqueue_history_commit(float* conv_hist, const float* stage, const int32_t* newest, int visits,
                            int records_per_visit, long long kv, long long hd, cudaStream_t s) {
  const long long rec = 2 * kv + 2 * hd;
  const dim3 grid(blocks_for(rec, kHistThreads), static_cast<unsigned int>(visits < kMaxBlocksY ? visits : kMaxBlocksY));
  commit_history_rows<kKeep, W><<<grid, kHistThreads, 0, s>>>(reinterpret_cast<W*>(conv_hist),
                                                              reinterpret_cast<const W*>(stage), newest, visits,
                                                              records_per_visit, kv, hd);
}

template <typename W>
void dispatch_history_commit(float* conv_hist, const float* stage, const int32_t* path, int n, int visits,
                             int records_per_visit, long long kv, long long hd, cudaStream_t s) {
  if (n == 1) {
    enqueue_history_commit<1, W>(conv_hist, stage, path, visits, records_per_visit, kv, hd, s);
  } else if (n == 2) {
    enqueue_history_commit<2, W>(conv_hist, stage, path, visits, records_per_visit, kv, hd, s);
  } else {
    enqueue_history_commit<3, W>(conv_hist, stage, path + (n - 3), visits, records_per_visit, kv, hd, s);
  }
}

// ---- Compaction of the tap rows -------------------------------------------------------------------------------------
//
// After a verification, row u of each of the four tap buffers belongs to tree node u, while the drafter's context
// commit reads the accepted nodes' rows as rows 0 .. n-1 in path order.  So row k (k < n) takes the value that row
// path[k] held before the call, as if every source row were read before any row is written, for any path whose
// entries are below kTreeRows (repeated and decreasing entries included); rows n and above stay unchanged.
//
// One thread owns one copy unit of one column of one tap buffer (blockIdx.y picks the buffer).  It first reads the
// source rows path[k] of every destination row k < n, then writes the destination rows, so every source is read before
// any row of its column is written.  A destination row whose source is the row itself keeps its value and is neither
// read nor written; for the identity path of a repeat tree nothing is moved at all.  A negative entry is outside the
// contract; it leaves its destination row unchanged instead of reading outside the buffer.

struct TapBuffers {
  void* buf[kTapBuffers];
};

// Paths of at most kTreeRows entries (every path of the tree step).
template <typename W>
__global__ void __launch_bounds__(kTapThreads)
compact_tap_rows(TapBuffers taps, const int32_t* __restrict__ path, int n, long long cols) {
  int src[kTreeRows];
  bool moves = false;
#pragma unroll
  for (int k = 0; k < kTreeRows; ++k) {
    src[k] = (k < n) ? __ldg(path + k) : k;
    if (src[k] < 0) src[k] = k;
    moves = moves || (src[k] != k);
  }
  if (!moves) return;

  W* buf = static_cast<W*>(taps.buf[blockIdx.y]);
  const long long step = static_cast<long long>(gridDim.x) * blockDim.x;
  for (long long c = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; c < cols; c += step) {
    W val[kTreeRows];
#pragma unroll
    for (int k = 0; k < kTreeRows; ++k) {
      if (src[k] != k) val[k] = buf[static_cast<long long>(src[k]) * cols + c];
    }
#pragma unroll
    for (int k = 0; k < kTreeRows; ++k) {
      if (src[k] != k) buf[static_cast<long long>(k) * cols + c] = val[k];
    }
  }
}

// Longer paths (outside today's callers, whose paths have at most kTreeRows entries).  Every source row is below
// kTreeRows by the contract, so the thread snapshots rows 0 .. kTreeRows-1 of its column first and then writes all n
// destination rows from that snapshot.  Entries outside 0 .. kTreeRows-1 leave their destination row unchanged.
template <typename W>
__global__ void __launch_bounds__(kTapThreads)
compact_tap_rows_long(TapBuffers taps, const int32_t* __restrict__ path, int n, long long cols) {
  W* buf = static_cast<W*>(taps.buf[blockIdx.y]);
  const long long step = static_cast<long long>(gridDim.x) * blockDim.x;
  for (long long c = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; c < cols; c += step) {
    W snap[kTreeRows];
#pragma unroll
    for (int r = 0; r < kTreeRows; ++r) snap[r] = buf[static_cast<long long>(r) * cols + c];
    for (int k = 0; k < n; ++k) {
      const int r = __ldg(path + k);
      if (r < 0 || r >= kTreeRows || r == k) continue;
      buf[static_cast<long long>(k) * cols + c] = snap[r];
    }
  }
}

template <typename W>
void enqueue_tap_compaction(const TapBuffers& taps, const int32_t* path, int n, long long cols, cudaStream_t s) {
  const dim3 grid(blocks_for(cols, kTapThreads), kTapBuffers);
  if (n <= kTreeRows) {
    compact_tap_rows<W><<<grid, kTapThreads, 0, s>>>(taps, path, n, cols);
  } else {
    compact_tap_rows_long<W><<<grid, kTapThreads, 0, s>>>(taps, path, n, cols);
  }
}

}  // namespace

// Short-convolution history commit of all visit_count visits along the accepted path path[0..n-1] (device memory, only
// 4-byte aligned; every entry below rows_per_visit).  conv_hist holds visit_count history blocks of 3 S floats and
// stage visit_count x rows_per_visit records of S = 2 kv_width + 2 hidden floats, the record of visit v and node u
// starting at (v x rows_per_visit + u) x S; in both the streams K, V, A and F (widths kv_width, kv_width, hidden,
// hidden) follow each other, with three rows per stream in the history.  The values are copied as bit patterns, and
// nothing but the history rows is written.  n = 0 changes nothing.
void launch_tree_commit_sconv(float* conv_hist, const float* stage, const int32_t* path, int n, int visit_count,
                              int rows_per_visit, int kv_width, int hidden, cudaStream_t s) {
  // n = 0 (or less), no visits, no channels: nothing changes.  A path entry must be below rows_per_visit, so without
  // records there is no valid path either.
  if (n <= 0 || visit_count <= 0 || rows_per_visit <= 0 || kv_width < 0 || hidden < 0) return;
  if (kv_width == 0 && hidden == 0) return;
  // 16-byte copies when every stream width is a multiple of four words and both bases are 16-byte aligned (then every
  // block, record, stream and row offset is a multiple of four words too); single words otherwise.
  const bool wide = (kv_width % 4 == 0) && (hidden % 4 == 0) && aligned_16(conv_hist) && aligned_16(stage);
  if (wide) {
    dispatch_history_commit<uint4>(conv_hist, stage, path, n, visit_count, rows_per_visit, kv_width / 4, hidden / 4, s);
  } else {
    dispatch_history_commit<uint32_t>(conv_hist, stage, path, n, visit_count, rows_per_visit, kv_width, hidden, s);
  }
}

// Moves tap row path[k] of each of the four tap buffers (row stride hidden) to row k for k < n, as if every row were
// read first; rows n and above stay unchanged.  The values are copied as bit patterns.  n = 0 changes nothing.
void launch_tree_compact_taps(float* tap_buf0, float* tap_buf1, float* tap_buf2, float* tap_buf3, float* work,
                              const int32_t* path, int n, int hidden, cudaStream_t s) {
  (void)work;  // the per-column design needs no work area
  if (n <= 0 || hidden <= 0) return;
  TapBuffers taps{{tap_buf0, tap_buf1, tap_buf2, tap_buf3}};
  const bool wide = (hidden % 4 == 0) && aligned_16(tap_buf0) && aligned_16(tap_buf1) && aligned_16(tap_buf2) &&
                    aligned_16(tap_buf3);
  if (wide) {
    enqueue_tap_compaction<uint4>(taps, path, n, hidden / 4, s);
  } else {
    enqueue_tap_compaction<uint32_t>(taps, path, n, hidden, s);
  }
}

// True: launch_tree_commit_sconv and launch_tree_compact_taps are implemented, and they match host models of the two
// commits above byte for byte.  While this returns false the engine builds no repeat tree and discards every proposed
// tree, so that nothing is committed through a missing commit.  A constant: no environment variables, no CUDA calls.
bool tree_commit_ready() { return true; }

}  // namespace yskn::ink2
