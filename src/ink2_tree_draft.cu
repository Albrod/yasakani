// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
// The drafter tree of the Inkling-2 engine on the GPU: the 8-bit vocabulary table that the drafter scores with (built
// once at load time) and the eight launchers of the drafter's beam search, which EngineInk2::propose_draft_tree
// (src/engine_ink2_tree_draft.cpp) runs once per draft, in this order: the first-pass scores of the whole vocabulary at
// the seven depths, the candidates of each depth, the reset of the search, then for each depth the recurrent cell
// inputs, the gated state update, the scoring vectors, the rescoring of the depth's candidates and the expansion, which
// records the depth's nodes in the node table and chooses the beams of the next depth.
//
// Every launcher only enqueues kernels on the stream it is given: no allocation, no synchronization, no host read of
// device data, and nothing that depends on device data on the host, so each call is safe inside a CUDA graph capture.
// All results are deterministic: integer sums are exact, every floating-point reduction runs in one fixed order, and no
// result depends on which thread runs first.
//
// Numerics: every value is binary32.  fl(.) below is one rounding to binary32, to nearest with ties to even; each
// addition, subtraction, multiplication and division is rounded on its own, in the order written (the library builds
// its CUDA code with --fmad=false, and the explicit __fadd_rn, __fsub_rn and __fmul_rn forms are never contracted
// either), and subnormal numbers are kept.  exp, tanh and log are the full-accuracy expf, tanhf and logf, except the
// exponentials of the softmax normalizer in the expansion, which use the fast __expf.
#include "ink2_kernels.cuh"

#include <cassert>
#include <cstddef>
#include <cstdint>

namespace yskn::ink2 {
namespace {

constexpr int kDepthRows = 7;           // depths of one draft: the drafter block of eight positions minus the root
constexpr int kGroupCount = 1024;       // candidate selection, first stage: index groups, g(v) = bits 5..14 of v
constexpr int kSurvivorCount = 2048;    // candidate selection, first stage: two survivors per group
constexpr int kStateWidth = 256;        // beam state width of the reset and the expansion (they have no size argument)
constexpr int kNodeCapacity = 64;       // node-table slots
constexpr int kRescoreHidden = 2304;    // the rescoring has no hidden-size argument: the hidden size is fixed
constexpr int kRescoreChunks = kRescoreHidden / 16;
constexpr int kMaxDotChunks = 256;      // fast first-pass path: hidden sizes up to 4096 (16-byte chunks per table row)
constexpr int kMaxRescoreRows = 4;      // rescoring: active beams
constexpr int kMaxExpandRows = 8;       // expansion: active beams (one warp each); their continuations fit in one warp
constexpr int kContinuations = 4;       // continuations taken from each beam

// Argument limits of three launchers, which follow from the shapes of their kernels: launch_tree_draft_candidates
// picks at most kSurvivorCount candidates per depth (two survivors in each of the kGroupCount groups, sorted by one
// block of 1024 threads with two each), launch_tree_draft_rescore scores for at most kMaxRescoreRows beams (its kernel
// keeps the running maxima of four beams), and launch_tree_draft_expand expands at most kMaxExpandRows beams (one warp
// of its 256 threads per beam, and all continuations ranked by one warp).  Beyond its limit a launcher enqueues
// nothing, and a debug build stops at an assert there.  The engine checks the constants it passes against these limits
// at compile time (src/engine_ink2_tree_draft.cpp).
static_assert(kSurvivorCount == 2 * kGroupCount && kSurvivorCount == 2 * 1024,
              "two survivors in each index group, and two in each of the 1024 threads that sort them");
static_assert(kMaxRescoreRows == 4, "the rescoring kernel keeps the running maxima of four beams");
static_assert(kMaxExpandRows * 32 <= 256, "the expansion kernel runs one warp per beam in a block of 256 threads");
static_assert(kMaxExpandRows * kContinuations <= 32, "the expansion kernel ranks all continuations in one warp");

// Sentinels and constants as exact binary32 bit patterns.  MASKED marks a suppressed token or a missing continuation,
// FLOOR lies below every usable score, and TINY keeps the logarithm of the softmax normalizer finite.
constexpr uint32_t kMaskedBits = 0xF149F2CAu;    // MASKED = fl(-1e30)
constexpr uint32_t kFloorBits = 0xFF61B1E6u;     // FLOOR = fl(-3e38)
constexpr uint32_t kTinyBits = 0x0DA24260u;      // TINY = fl(1e-30)
constexpr uint32_t kRecip127Bits = 0x3C010204u;  // the binary32 value nearest to 1/127

constexpr unsigned kFullMask = 0xffffffffu;

// ---------------------------------------------------------------------------------------------------------------------
// Shared device helpers
// ---------------------------------------------------------------------------------------------------------------------

__device__ __forceinline__ float bf16_low_half(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bf16_high_half(uint32_t w) { return __uint_as_float(w & 0xFFFF0000u); }

// The 8-bit rule, used for the rows of the vocabulary table, the seven depth vectors and the beams' scoring vectors.
// With m the largest magnitude of the vector (starting from +0, NaN elements ignored; exact in any order):
//   scale = fl(m x c), where c is the binary32 value nearest to 1/127: a multiplication, not a division by 127;
//   inv   = fl(127 / m), correctly rounded, when m > 0, and 0 when m = 0: computed from m, not as 1 / scale;
//   code  = fl(x x inv) rounded to the nearest integer, ties to even, clamped to [-127, 127]; a NaN product gives 0.
// The vector is then approximately scale x codes.  (When m is below about 3.7e-37, inv overflows to infinity: nonzero
// elements get +-127 and zero elements 0.)

// The 8-bit code of one value.  Clamping before the conversion gives the same integer as converting first and
// clamping after.
__device__ __forceinline__ int code_of(float x, float inv) {
  const float y = __fmul_rn(x, inv);
  if (y != y) return 0;
  return __float2int_rn(fminf(fmaxf(y, -127.0f), 127.0f));
}

__device__ __forceinline__ uint32_t pack_codes4(float a, float b, float c, float d, float inv) {
  return (static_cast<uint32_t>(code_of(a, inv)) & 0xFFu) | ((static_cast<uint32_t>(code_of(b, inv)) & 0xFFu) << 8) |
         ((static_cast<uint32_t>(code_of(c, inv)) & 0xFFu) << 16) |
         ((static_cast<uint32_t>(code_of(d, inv)) & 0xFFu) << 24);
}

// The quantization scale and reciprocal of a vector whose largest magnitude is m (m >= +0, never NaN).
__device__ __forceinline__ float quant_scale_of(float m) { return __fmul_rn(m, __uint_as_float(kRecip127Bits)); }
__device__ __forceinline__ float quant_inverse_of(float m) { return (m > 0.0f) ? __fdiv_rn(127.0f, m) : 0.0f; }

// IEEE maximum over a warp; operands are never NaN, so the result is exact and independent of the order.
__device__ __forceinline__ float warp_max_exact(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(kFullMask, v, off));
  return v;
}

__device__ __forceinline__ int warp_sum_int(int v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(kFullMask, v, off);
  return v;
}

// Largest |x| of a block, from each thread's partial maximum.  Every thread gets the result.  The block must have at
// most 32 warps; s_part needs one float per warp plus one.
__device__ float block_max_exact(float v, float* s_part) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nwarps = (blockDim.x + 31) >> 5;
  v = warp_max_exact(v);
  if (lane == 0) s_part[warp] = v;
  __syncthreads();
  if (warp == 0) {
    float w = (lane < nwarps) ? s_part[lane] : 0.0f;
    w = warp_max_exact(w);
    if (lane == 0) s_part[32] = w;
  }
  __syncthreads();
  const float r = s_part[32];
  __syncthreads();
  return r;
}

__device__ __forceinline__ void dot4_codes(const uint4& r, const uint4& q, int& acc) {
  acc = __dp4a(static_cast<int>(r.x), static_cast<int>(q.x), acc);
  acc = __dp4a(static_cast<int>(r.y), static_cast<int>(q.y), acc);
  acc = __dp4a(static_cast<int>(r.z), static_cast<int>(q.z), acc);
  acc = __dp4a(static_cast<int>(r.w), static_cast<int>(q.w), acc);
}

bool is_aligned(const void* p, size_t a) { return (reinterpret_cast<uintptr_t>(p) % a) == 0; }

int multiprocessor_count() {
  int dev = 0, sms = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return 128;
  if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms <= 0) return 128;
  return sms;
}

// ---------------------------------------------------------------------------------------------------------------------
// The 8-bit vocabulary table.  One warp per row: the largest magnitude, then the codes; rows are independent.
// ---------------------------------------------------------------------------------------------------------------------

__global__ void __launch_bounds__(256) table_codes_kernel(const __nv_bfloat16* __restrict__ W, int8_t* __restrict__ codes,
                                                          float* __restrict__ row_scale, int V, int H, int wide) {
  const int lane = threadIdx.x & 31;
  const long long warps_per_block = blockDim.x >> 5;
  const long long stride = static_cast<long long>(gridDim.x) * warps_per_block;
  for (long long row = static_cast<long long>(blockIdx.x) * warps_per_block + (threadIdx.x >> 5); row < V;
       row += stride) {
    const size_t base = static_cast<size_t>(row) * static_cast<size_t>(H);
    float a = 0.0f;
    if (wide) {
      const uint4* src = reinterpret_cast<const uint4*>(W + base);
      const int n8 = H >> 3;
      for (int j = lane; j < n8; j += 32) {
        const uint4 u = src[j];
        a = fmaxf(a, fabsf(bf16_low_half(u.x)));
        a = fmaxf(a, fabsf(bf16_high_half(u.x)));
        a = fmaxf(a, fabsf(bf16_low_half(u.y)));
        a = fmaxf(a, fabsf(bf16_high_half(u.y)));
        a = fmaxf(a, fabsf(bf16_low_half(u.z)));
        a = fmaxf(a, fabsf(bf16_high_half(u.z)));
        a = fmaxf(a, fabsf(bf16_low_half(u.w)));
        a = fmaxf(a, fabsf(bf16_high_half(u.w)));
      }
    } else {
      for (int k = lane; k < H; k += 32) a = fmaxf(a, fabsf(__bfloat162float(W[base + static_cast<size_t>(k)])));
    }
    a = warp_max_exact(a);
    const float scale = quant_scale_of(a);
    const float rho = quant_inverse_of(a);
    if (wide) {
      const uint4* src = reinterpret_cast<const uint4*>(W + base);
      uint2* dst = reinterpret_cast<uint2*>(codes + base);
      const int n8 = H >> 3;
      for (int j = lane; j < n8; j += 32) {
        const uint4 u = src[j];
        uint2 o;
        o.x = pack_codes4(bf16_low_half(u.x), bf16_high_half(u.x), bf16_low_half(u.y), bf16_high_half(u.y), rho);
        o.y = pack_codes4(bf16_low_half(u.z), bf16_high_half(u.z), bf16_low_half(u.w), bf16_high_half(u.w), rho);
        dst[j] = o;
      }
    } else {
      for (int k = lane; k < H; k += 32) {
        codes[base + static_cast<size_t>(k)] =
            static_cast<int8_t>(code_of(__bfloat162float(W[base + static_cast<size_t>(k)]), rho));
      }
    }
    if (lane == 0) row_scale[row] = scale;
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// First-pass scores of every vocabulary row at the seven depths.  The score of row v at depth t is
// fl(fl(float(S) x row_scale[v]) x h_t): S is the exact integer dot product of the row's codes with the codes of depth
// vector t (at most H x 127 x 127 in magnitude, so a 32-bit sum is exact in any order), multiplied first by the row's
// scale and then by the depth vector's scale h_t.  A suppressed token scores MASKED.  No soft-cap here.
// ---------------------------------------------------------------------------------------------------------------------

// The 8-bit rule on each of the seven depth vectors (one block per depth): codes and scales into the scratch.
__global__ void __launch_bounds__(256) depth_quantize_kernel(const float* __restrict__ vecs, int8_t* __restrict__ qvecs,
                                                             float* __restrict__ qscales, int H) {
  __shared__ float s_part[33];
  const int row = blockIdx.x;
  const float* x = vecs + static_cast<size_t>(row) * static_cast<size_t>(H);
  float m = 0.0f;
  for (int i = threadIdx.x; i < H; i += blockDim.x) m = fmaxf(m, fabsf(x[i]));  // NaN elements are ignored
  m = block_max_exact(m, s_part);
  const float inv = quant_inverse_of(m);
  int8_t* q = qvecs + static_cast<size_t>(row) * static_cast<size_t>(H);
  for (int i = threadIdx.x; i < H; i += blockDim.x) q[i] = static_cast<int8_t>(code_of(x[i], inv));
  if (threadIdx.x == 0) qscales[row] = quant_scale_of(m);
}

// The table sweep.  A warp scores four consecutive rows at a time, eight lanes per row; each lane takes every eighth
// 16-byte chunk of its row and multiplies it with the same chunk of all seven quantized vectors, which sit in shared
// memory (lanes of the four rows read the same chunks, a broadcast).  kChunks: 16-byte chunks per row when known at
// compile time (a multiple of 8), 0 for any H that is a multiple of 16 up to 4096.
template <int kChunks>
__global__ void __launch_bounds__(256, 2)
    vocab_sweep_kernel(const int8_t* __restrict__ codes, const float* __restrict__ row_scale,
                       const int8_t* __restrict__ qvecs, const float* __restrict__ qscales,
                       const uint8_t* __restrict__ suppress, float* __restrict__ out, int V, int H) {
  __shared__ uint4 s_q[kDepthRows * kMaxDotChunks];
  const int nch = (kChunks > 0) ? kChunks : (H >> 4);
  {
    const uint4* src = reinterpret_cast<const uint4*>(qvecs);
    for (int i = threadIdx.x; i < kDepthRows * nch; i += blockDim.x) s_q[i] = src[i];
  }
  float hscale[kDepthRows];
#pragma unroll
  for (int t = 0; t < kDepthRows; ++t) hscale[t] = qscales[t];
  __syncthreads();

  const int lane = threadIdx.x & 31, grp = lane >> 3, sub = lane & 7;
  const int warps_per_block = blockDim.x >> 5;
  const int nquads = (V + 3) >> 2;
  const float masked_value = __uint_as_float(kMaskedBits);
  for (int quad = blockIdx.x * warps_per_block + (threadIdx.x >> 5); quad < nquads;
       quad += gridDim.x * warps_per_block) {
    const int v = quad * 4 + grp;
    const bool valid = v < V;
    const bool masked = valid && suppress != nullptr && suppress[v] != 0;
    int acc[kDepthRows];
#pragma unroll
    for (int t = 0; t < kDepthRows; ++t) acc[t] = 0;
    if (valid && !masked) {
      const uint4* row = reinterpret_cast<const uint4*>(codes + static_cast<size_t>(v) * static_cast<size_t>(H));
      if (kChunks > 0) {
#pragma unroll
        for (int k = 0; k < kChunks / 8; ++k) {
          const int c = sub + 8 * k;
          const uint4 r = __ldcs(row + c);
#pragma unroll
          for (int t = 0; t < kDepthRows; ++t) dot4_codes(r, s_q[t * nch + c], acc[t]);
        }
      } else {
        const int iters = (nch + 7) >> 3;
        for (int k = 0; k < iters; ++k) {
          const int c = sub + 8 * k;
          if (c < nch) {
            const uint4 r = __ldcs(row + c);
#pragma unroll
            for (int t = 0; t < kDepthRows; ++t) dot4_codes(r, s_q[t * nch + c], acc[t]);
          }
        }
      }
    }
    // Exact integer sums over the eight lanes of each row (the order does not matter).
#pragma unroll
    for (int t = 0; t < kDepthRows; ++t) {
      acc[t] += __shfl_xor_sync(kFullMask, acc[t], 4);
      acc[t] += __shfl_xor_sync(kFullMask, acc[t], 2);
      acc[t] += __shfl_xor_sync(kFullMask, acc[t], 1);
    }
    if (valid && sub < kDepthRows) {  // lane sub writes depth sub
      int sum = acc[0];
      float h = hscale[0];
#pragma unroll
      for (int t = 1; t < kDepthRows; ++t) {
        if (sub == t) {
          sum = acc[t];
          h = hscale[t];
        }
      }
      const float val =
          masked ? masked_value : __fmul_rn(__fmul_rn(__int2float_rn(sum), row_scale[v]), h);
      out[static_cast<size_t>(sub) * static_cast<size_t>(V) + static_cast<size_t>(v)] = val;
    }
  }
}

// Any other H (or unaligned buffers): one warp per row, byte by byte.  Slow; the engine never takes it.
__global__ void __launch_bounds__(256)
    vocab_sweep_plain_kernel(const int8_t* __restrict__ codes, const float* __restrict__ row_scale,
                             const int8_t* __restrict__ qvecs, const float* __restrict__ qscales,
                             const uint8_t* __restrict__ suppress, float* __restrict__ out, int V, int H) {
  const int lane = threadIdx.x & 31;
  const int warps_per_block = blockDim.x >> 5;
  for (int v = blockIdx.x * warps_per_block + (threadIdx.x >> 5); v < V; v += gridDim.x * warps_per_block) {
    const bool masked = suppress != nullptr && suppress[v] != 0;
    int acc[kDepthRows];
#pragma unroll
    for (int t = 0; t < kDepthRows; ++t) acc[t] = 0;
    if (!masked) {
      const int8_t* row = codes + static_cast<size_t>(v) * static_cast<size_t>(H);
      for (int i = lane; i < H; i += 32) {
        const int c = row[i];
#pragma unroll
        for (int t = 0; t < kDepthRows; ++t) acc[t] += c * static_cast<int>(qvecs[static_cast<size_t>(t) * H + i]);
      }
    }
#pragma unroll
    for (int t = 0; t < kDepthRows; ++t) acc[t] = warp_sum_int(acc[t]);
    if (lane < kDepthRows) {
      int sum = acc[0];
#pragma unroll
      for (int t = 1; t < kDepthRows; ++t) {
        if (lane == t) sum = acc[t];
      }
      const float val = masked ? __uint_as_float(kMaskedBits)
                               : __fmul_rn(__fmul_rn(__int2float_rn(sum), row_scale[v]), qscales[lane]);
      out[static_cast<size_t>(lane) * static_cast<size_t>(V) + static_cast<size_t>(v)] = val;
    }
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// Candidates of each depth: two survivors per index group, then the n_pick best survivors by their 32-bit keys.
// First stage: vocabulary index v belongs to group (v mod 32768) / 32 (bits 5 to 14 of v); in each of the 1024 groups
// only scores strictly above FLOOR take part (so -inf and NaN never do), and the group keeps its best and second-best
// entry by the first-stage order below; a missing survivor is the placeholder (index 0, value FLOOR).  Second stage:
// the n_pick best of the 2048 survivors by the second-stage key, among equal keys the lower index first, each survivor
// at most once, listed in that order.  This is deliberately not an exact top-n_pick of the vocabulary: a group that
// holds more than two of the best entries passes on only two of them.
// ---------------------------------------------------------------------------------------------------------------------

// First-stage order: larger value first; equal values (float equality, so -0 equals +0): lower index first.  Index < 0
// marks "no entry".
__device__ __forceinline__ bool o1_before(float av, int ai, float bv, int bi) {
  if (ai < 0) return false;
  if (bi < 0) return true;
  return av > bv || (av == bv && ai < bi);
}

// One warp per (group, depth): lane b looks at the indices 32768 a + 32 g + b.
__global__ void __launch_bounds__(256) group_survivors_kernel(const float* __restrict__ scores, int V,
                                                              int32_t* __restrict__ surv_ids,
                                                              float* __restrict__ surv_vals) {
  const int depth = blockIdx.y;
  const int group = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (group >= kGroupCount) return;  // whole warps only
  const int lane = threadIdx.x & 31;
  const float* row = scores + static_cast<size_t>(depth) * static_cast<size_t>(V);
  const float floor_value = __uint_as_float(kFloorBits);
  float v1 = floor_value, v2 = floor_value;
  int i1 = -1, i2 = -1;
  // Up to eight of the lane's indices per round, all loaded before any is compared (seven cover 200,058 entries).
  constexpr int kBatch = 8;
  for (long long base = static_cast<long long>(group) * 32 + lane; base < V; base += kBatch * 32768LL) {
    float vals[kBatch];
#pragma unroll
    for (int a = 0; a < kBatch; ++a) {
      const long long idx = base + a * 32768LL;
      vals[a] = (idx < V) ? row[idx] : floor_value;
    }
#pragma unroll
    for (int a = 0; a < kBatch; ++a) {
      const float s = vals[a];
      if (s > floor_value) {  // strictly above FLOOR: excludes -inf and NaN (and the indices beyond V)
        const int ii = static_cast<int>(base + a * 32768LL);
        if (o1_before(s, ii, v1, i1)) {
          v2 = v1;
          i2 = i1;
          v1 = s;
          i1 = ii;
        } else if (o1_before(s, ii, v2, i2)) {
          v2 = s;
          i2 = ii;
        }
      }
    }
  }
  // Merge the per-lane pairs; the first-stage order is a strict total order on the entries, so every lane ends with
  // the same pair.
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float w1 = __shfl_xor_sync(kFullMask, v1, off);
    const int j1 = __shfl_xor_sync(kFullMask, i1, off);
    const float w2 = __shfl_xor_sync(kFullMask, v2, off);
    const int j2 = __shfl_xor_sync(kFullMask, i2, off);
    if (o1_before(w1, j1, v1, i1)) {
      if (o1_before(w2, j2, v1, i1)) {
        v2 = w2;
        i2 = j2;
      } else {
        v2 = v1;
        i2 = i1;
      }
      v1 = w1;
      i1 = j1;
    } else if (o1_before(w1, j1, v2, i2)) {
      v2 = w1;
      i2 = j1;
    }
  }
  if (lane == 0) {
    const size_t o = static_cast<size_t>(depth) * kSurvivorCount + static_cast<size_t>(group) * 2;
    surv_ids[o] = (i1 >= 0) ? i1 : 0;
    surv_vals[o] = (i1 >= 0) ? v1 : floor_value;
    surv_ids[o + 1] = (i2 >= 0) ? i2 : 0;
    surv_vals[o + 1] = (i2 >= 0) ? v2 : floor_value;
  }
}

// Second-stage key of a value: the bit pattern, complemented when its sign bit is set and with the sign bit set
// otherwise.  Compared as unsigned integers, the keys follow the numeric order, except that -0 ranks below +0.
__device__ __forceinline__ uint32_t o2_key(float v) {
  const uint32_t b = __float_as_uint(v);
  return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

__device__ __forceinline__ float value_of_o2_key(uint32_t k) {
  return __uint_as_float((k & 0x80000000u) ? (k & 0x7FFFFFFFu) : ~k);
}

__device__ __forceinline__ unsigned long long shfl_xor_u64(unsigned long long v, int lanemask) {
  const unsigned lo = __shfl_xor_sync(kFullMask, static_cast<unsigned>(v), lanemask);
  const unsigned hi = __shfl_xor_sync(kFullMask, static_cast<unsigned>(v >> 32), lanemask);
  return (static_cast<unsigned long long>(hi) << 32) | lo;
}

// One compare-exchange of a bitonic network, seen from element e of the pair (e, e ^ j) in the merge stage of size k:
// in a descending block ((e & k) == 0) the lower position keeps the larger key, in an ascending block the smaller.
__device__ __forceinline__ unsigned long long bitonic_keep(unsigned long long mine, unsigned long long other,
                                                           unsigned e, unsigned j, unsigned k) {
  const bool lower = (e & j) == 0;
  const bool descending = (e & k) == 0;
  const unsigned long long big = (mine > other) ? mine : other;
  const unsigned long long small = (mine > other) ? other : mine;
  return (lower == descending) ? big : small;
}

// One block of 1024 threads per depth: the 2048 survivors as 64-bit keys (value key above, complemented index below)
// sorted into descending order by a bitonic network, then the first n_pick: descending key, equal keys by ascending
// index.  Thread t holds elements 2t and 2t + 1 in registers; exchanges over a distance of 1 stay in the thread, over
// 2 to 32 they go through warp shuffles, longer ones through shared memory.
__global__ void __launch_bounds__(1024) survivor_pick_kernel(const int32_t* __restrict__ surv_ids,
                                                             const float* __restrict__ surv_vals, int n_pick,
                                                             int32_t* __restrict__ pick_ids,
                                                             float* __restrict__ pick_vals) {
  __shared__ unsigned long long s_key[kSurvivorCount];
  const int depth = blockIdx.x;
  const unsigned tid = threadIdx.x;
  const unsigned e0 = 2 * tid, e1 = 2 * tid + 1;
  const size_t o0 = static_cast<size_t>(depth) * kSurvivorCount + e0;
  unsigned long long a = (static_cast<unsigned long long>(o2_key(surv_vals[o0])) << 32) |
                         (~static_cast<uint32_t>(surv_ids[o0]));
  unsigned long long b = (static_cast<unsigned long long>(o2_key(surv_vals[o0 + 1])) << 32) |
                         (~static_cast<uint32_t>(surv_ids[o0 + 1]));
  for (unsigned k = 2; k <= static_cast<unsigned>(kSurvivorCount); k <<= 1) {
    for (unsigned j = k >> 1; j > 0; j >>= 1) {
      if (j >= 64) {  // partner in another warp
        s_key[e0] = a;
        s_key[e1] = b;
        __syncthreads();
        const unsigned long long pa = s_key[e0 ^ j], pb = s_key[e1 ^ j];
        __syncthreads();
        a = bitonic_keep(a, pa, e0, j, k);
        b = bitonic_keep(b, pb, e1, j, k);
      } else if (j >= 2) {  // partner element e ^ j sits in the same slot of lane (t ^ j / 2)
        const unsigned long long pa = shfl_xor_u64(a, static_cast<int>(j >> 1));
        const unsigned long long pb = shfl_xor_u64(b, static_cast<int>(j >> 1));
        a = bitonic_keep(a, pa, e0, j, k);
        b = bitonic_keep(b, pb, e1, j, k);
      } else {  // j == 1: the pair of this thread
        const unsigned long long na = bitonic_keep(a, b, e0, 1u, k);
        const unsigned long long nb = bitonic_keep(b, a, e1, 1u, k);
        a = na;
        b = nb;
      }
    }
  }
  s_key[e0] = a;
  s_key[e1] = b;
  __syncthreads();
  for (int e = static_cast<int>(tid); e < n_pick; e += static_cast<int>(blockDim.x)) {
    const unsigned long long key = s_key[e];
    const size_t o = static_cast<size_t>(depth) * static_cast<size_t>(n_pick) + static_cast<size_t>(e);
    pick_ids[o] = static_cast<int32_t>(~static_cast<uint32_t>(key & 0xFFFFFFFFull));
    if (pick_vals != nullptr) pick_vals[o] = value_of_o2_key(static_cast<uint32_t>(key >> 32));
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// Reset of the search: one live beam at the root, three dead beams, a node table with the root only.
// ---------------------------------------------------------------------------------------------------------------------

__global__ void __launch_bounds__(256) search_reset_kernel(const int32_t* __restrict__ root, float* __restrict__ hyp_state,
                                                           int32_t* __restrict__ hyp_tok, float* __restrict__ hyp_logp,
                                                           int32_t* __restrict__ hyp_slot, int32_t* __restrict__ node_tok,
                                                           int8_t* __restrict__ node_parent,
                                                           uint8_t* __restrict__ node_depth,
                                                           float* __restrict__ node_logp,
                                                           int32_t* __restrict__ node_count) {
  const int tid = threadIdx.x;
  const int32_t r = root[0];
  for (int i = tid; i < 4 * kStateWidth; i += blockDim.x) hyp_state[i] = 0.0f;
  if (tid < 4) {
    hyp_tok[tid] = r;
    hyp_logp[tid] = (tid == 0) ? 0.0f : __uint_as_float(kMaskedBits);
    hyp_slot[tid] = 0;
  }
  if (tid == 0) {
    node_tok[0] = r;
    node_parent[0] = -1;
    node_depth[0] = 0;
    node_logp[0] = 0.0f;
    node_count[0] = 1;
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// The recurrent cell input, the gated update and the scoring vectors of the active beams (formulas at the launchers).
// ---------------------------------------------------------------------------------------------------------------------

__global__ void __launch_bounds__(256) cell_input_kernel(const int32_t* __restrict__ hyp_tok,
                                                         const float* __restrict__ hyp_state,
                                                         const float* __restrict__ depth_vec,
                                                         const float* __restrict__ ctx_feat,
                                                         const __nv_bfloat16* __restrict__ tok_table,
                                                         float* __restrict__ cell_in, int R, int H) {
  const int b = blockIdx.y;
  const int width = 2 * R + 2 * H;
  const size_t tok = static_cast<size_t>(hyp_tok[b]);
  float* dst = cell_in + static_cast<size_t>(b) * static_cast<size_t>(width);
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < width; i += gridDim.x * blockDim.x) {
    float v;
    if (i < R) {
      v = hyp_state[static_cast<size_t>(b) * static_cast<size_t>(R) + static_cast<size_t>(i)];
    } else if (i < 2 * R) {
      v = __bfloat162float(tok_table[tok * static_cast<size_t>(R) + static_cast<size_t>(i - R)]);
    } else if (i < 2 * R + H) {
      v = depth_vec[i - 2 * R];
    } else {
      v = ctx_feat[i - 2 * R - H];
    }
    dst[i] = v;
  }
}

__global__ void __launch_bounds__(256) cell_update_kernel(const float* __restrict__ cell_proj,
                                                          const __nv_bfloat16* __restrict__ proj_bias,
                                                          const float* __restrict__ hyp_state,
                                                          float* __restrict__ upd_state, float* __restrict__ readout,
                                                          int n_rows, int R) {
  const int total = n_rows * R;
  for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += gridDim.x * blockDim.x) {
    const int b = idx / R, j = idx - b * R;
    const float* p = cell_proj + static_cast<size_t>(b) * 3 * static_cast<size_t>(R);
    const float p0 = __fadd_rn(p[j], __bfloat162float(proj_bias[j]));
    const float p1 = __fadd_rn(p[R + j], __bfloat162float(proj_bias[R + j]));
    const float p2 = __fadd_rn(p[2 * R + j], __bfloat162float(proj_bias[2 * R + j]));
    const float gate = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-p0)));
    const float proposal = tanhf(p1);
    const float out = tanhf(p2);
    const float s = hyp_state[idx];
    upd_state[idx] = __fadd_rn(__fmul_rn(gate, s), __fmul_rn(__fsub_rn(1.0f, gate), proposal));
    readout[idx] = out;
  }
}

__global__ void __launch_bounds__(256) score_vector_kernel(float* __restrict__ score_vec,
                                                           const float* __restrict__ out_bias,
                                                           const float* __restrict__ depth_vec, int n_rows, int H) {
  const int total = n_rows * H;
  for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += gridDim.x * blockDim.x) {
    const int i = idx % H;
    score_vec[idx] = __fadd_rn(score_vec[idx], __fadd_rn(out_bias[i], depth_vec[i]));
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// Rescoring: the depth's candidates scored with every active beam's quantized scoring vector, then soft-capped.  With
// the scoring vector of beam b quantized by the 8-bit rule (codes, scale e_b) and S the exact integer dot product with
// the candidate's table row: raw = fl(fl(float(S) x row_scale[v]) x e_b), and the score is
// fl(softcap x tanh(fl(raw x fl(1 / softcap)))) when softcap > 0, raw otherwise; a suppressed token scores MASKED,
// without the soft-cap.
// ---------------------------------------------------------------------------------------------------------------------

// Each block scores 32 candidates: eight warps of four candidates, eight lanes per candidate, every candidate row read
// once for all beams.  The candidate ids, masks, row scales and table rows are loaded first, so that their latency
// overlaps the quantization of the (at most four) scoring vectors, which every block does for itself into shared
// memory: thread t holds the float4 groups t + 256 j (j < 9) of the 4 x 576 groups of the scoring vectors.  Needs 256
// threads.  wide: the table rows and the scoring vectors are 16-byte aligned (always so in the engine).
constexpr int kRescoreGroups = kRescoreHidden / 4;                               // float4 groups per scoring vector
constexpr int kRescoreGroupsPerThread = kMaxRescoreRows * kRescoreGroups / 256;  // 9

__global__ void __launch_bounds__(256)
    candidate_rescore_kernel(const int8_t* __restrict__ codes, const float* __restrict__ row_scale,
                             const float* __restrict__ score_vec, const int32_t* __restrict__ pick_ids,
                             const uint8_t* __restrict__ suppress, int n_pick, int n_rows, float softcap,
                             float* __restrict__ hyp_scores, int wide) {
  __shared__ uint4 s_q[kMaxRescoreRows * kRescoreChunks];
  __shared__ float s_part[kMaxRescoreRows][8];
  __shared__ float s_scale[kMaxRescoreRows];
  __shared__ float s_inv[kMaxRescoreRows];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int grp = lane >> 3, sub = lane & 7;

  // 1. This lane's candidate and its share of the table row (chunks sub + 8 j).
  const int k = (blockIdx.x * 8 + warp) * 4 + grp;
  const bool valid = k < n_pick;
  const int v = valid ? pick_ids[k] : 0;
  const bool masked = valid && suppress != nullptr && suppress[v] != 0;
  const bool live = valid && !masked;
  const float srow = live ? row_scale[v] : 0.0f;
  uint4 r[kRescoreChunks / 8];
#pragma unroll
  for (int j = 0; j < kRescoreChunks / 8; ++j) r[j] = make_uint4(0u, 0u, 0u, 0u);
  if (live && wide) {
    const uint4* row4 = reinterpret_cast<const uint4*>(codes + static_cast<size_t>(v) * kRescoreHidden);
#pragma unroll
    for (int j = 0; j < kRescoreChunks / 8; ++j) r[j] = __ldg(row4 + sub + 8 * j);
  }

  // 2. The scoring vectors: largest magnitudes (NaN elements ignored), scales and reciprocals, codes.
  float4 x[kRescoreGroupsPerThread];
  float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
#pragma unroll
  for (int j = 0; j < kRescoreGroupsPerThread; ++j) {
    const int f = tid + 256 * j;
    const int b = f / kRescoreGroups;
    float4 g = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (b < n_rows) {
      if (wide) {
        g = reinterpret_cast<const float4*>(score_vec)[f];
      } else {
        const float* q = score_vec + 4 * static_cast<size_t>(f);
        g = make_float4(q[0], q[1], q[2], q[3]);
      }
    }
    x[j] = g;
    const float mm = fmaxf(fmaxf(fabsf(g.x), fabsf(g.y)), fmaxf(fabsf(g.z), fabsf(g.w)));
    if (b == 0) {
      m0 = fmaxf(m0, mm);
    } else if (b == 1) {
      m1 = fmaxf(m1, mm);
    } else if (b == 2) {
      m2 = fmaxf(m2, mm);
    } else {
      m3 = fmaxf(m3, mm);
    }
  }
  m0 = warp_max_exact(m0);
  m1 = warp_max_exact(m1);
  m2 = warp_max_exact(m2);
  m3 = warp_max_exact(m3);
  if (lane == 0) {
    s_part[0][warp] = m0;
    s_part[1][warp] = m1;
    s_part[2][warp] = m2;
    s_part[3][warp] = m3;
  }
  __syncthreads();
  if (tid < kMaxRescoreRows) {
    float w = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) w = fmaxf(w, s_part[tid][i]);
    s_scale[tid] = quant_scale_of(w);
    s_inv[tid] = quant_inverse_of(w);
  }
  __syncthreads();
  uint32_t* s_words = reinterpret_cast<uint32_t*>(s_q);  // word f: the codes of the four values of group f
#pragma unroll
  for (int j = 0; j < kRescoreGroupsPerThread; ++j) {
    const int f = tid + 256 * j;
    const int b = f / kRescoreGroups;
    s_words[f] = (b < n_rows) ? pack_codes4(x[j].x, x[j].y, x[j].z, x[j].w, s_inv[b]) : 0u;
  }
  __syncthreads();

  // 3. Exact dot products with all four quantized vectors (rows beyond n_rows are zero).
  int acc[kMaxRescoreRows];
#pragma unroll
  for (int b = 0; b < kMaxRescoreRows; ++b) acc[b] = 0;
  if (live) {
    if (wide) {
#pragma unroll
      for (int j = 0; j < kRescoreChunks / 8; ++j) {
        const int c = sub + 8 * j;
#pragma unroll
        for (int b = 0; b < kMaxRescoreRows; ++b) dot4_codes(r[j], s_q[b * kRescoreChunks + c], acc[b]);
      }
    } else {
      const int8_t* row = codes + static_cast<size_t>(v) * kRescoreHidden;
      const int8_t* qb = reinterpret_cast<const int8_t*>(s_q);
      for (int i = sub; i < kRescoreHidden; i += 8) {
        const int c = row[i];
#pragma unroll
        for (int b = 0; b < kMaxRescoreRows; ++b) acc[b] += c * static_cast<int>(qb[b * kRescoreHidden + i]);
      }
    }
  }
#pragma unroll
  for (int b = 0; b < kMaxRescoreRows; ++b) {
    acc[b] += __shfl_xor_sync(kFullMask, acc[b], 4);
    acc[b] += __shfl_xor_sync(kFullMask, acc[b], 2);
    acc[b] += __shfl_xor_sync(kFullMask, acc[b], 1);
  }
  if (valid && sub < n_rows) {  // lane sub writes beam sub
    int sum = acc[0];
#pragma unroll
    for (int b = 1; b < kMaxRescoreRows; ++b) {
      if (sub == b) sum = acc[b];
    }
    float score;
    if (masked) {
      score = __uint_as_float(kMaskedBits);
    } else {
      const float raw = __fmul_rn(__fmul_rn(__int2float_rn(sum), srow), s_scale[sub]);
      if (softcap > 0.0f) {
        const float rc = __fdiv_rn(1.0f, softcap);
        score = __fmul_rn(softcap, tanhf(__fmul_rn(raw, rc)));
      } else {
        score = raw;
      }
    }
    hyp_scores[static_cast<size_t>(sub) * static_cast<size_t>(n_pick) + static_cast<size_t>(k)] = score;
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// Expansion: log-probabilities, four continuations per beam, ranking, node recording and the next beams.
//
// For active beam b with log-probability lambda and node nu on entry: mu = the maximum of FLOOR and its n_pick scores
// (NaN ignored), zeta = the sum of __expf(fl(score - mu)) over its scores in one fixed order, and the normalizer
// Lambda = fl(mu + log(max(zeta, TINY))).  The best score contributes exactly 1, so zeta >= 1 and Lambda >= every
// score: a continuation's log-probability fl(lambda + fl(score - Lambda)) never exceeds its parent's.  The beam's four
// continuations are its best eligible positions (score neither NaN nor below FLOOR) by the beam order below; one that
// is missing gets token 0 and log-probability MASKED.  All continuations of the depth are then ranked by the depth
// order below.  The first n = max(0, min(4 x n_rows, q, 64 - count)) of them, with q = 4 at depth 1 and 8 deeper, go
// to the node-table slots count, count + 1, ... (token, parent node, depth, log-probability), so every parent slot is
// below its child's, a child's depth is its parent's plus one, and the count never exceeds 64.  The first
// min(n_hyp, n) of them become the beams of the next depth (beam j at slot count + j), each with an exact copy of its
// parent beam's updated state; any further beam is a dead copy (log-probability MASKED, slot count) of the first.
// ---------------------------------------------------------------------------------------------------------------------

// Beam order of one beam's continuations, between eligible entries (scores are never NaN here): higher score first,
// equal scores lower token id first.  ok = false marks "no entry".
__device__ __forceinline__ bool o3_before(float as, int at, bool aok, float bs, int bt, bool bok) {
  if (!aok) return false;
  if (!bok) return true;
  return as > bs || (as == bs && at < bt);
}

// Depth order of all continuations of a depth: higher log-probability first, equal values lower continuation number
// first (4 x beam + rank within the beam).  NaN log-probabilities (outside normal operation) rank last, so that the
// order stays total.
__device__ __forceinline__ bool o4_before(float alp, int anum, float blp, int bnum) {
  const bool an = alp != alp, bn = blp != blp;
  if (an != bn) return bn;
  if (an) return anum < bnum;
  if (alp > blp) return true;
  if (alp < blp) return false;
  return anum < bnum;
}

// A sorted list of the four best entries under the beam order.
struct BestFour {
  float s[kContinuations];
  int t[kContinuations];
  bool ok[kContinuations];
};

__device__ __forceinline__ void best4_insert(BestFour& l, float s, int t) {
  // The new entry goes after every entry that is not behind it (stable) and the fifth drops out.  Since the list is
  // sorted, "new before entry p" is false for a prefix of the positions and true after it; positions are fixed at
  // compile time, so the list stays in registers.
  bool before[kContinuations];
#pragma unroll
  for (int p = 0; p < kContinuations; ++p) before[p] = o3_before(s, t, true, l.s[p], l.t[p], l.ok[p]);
#pragma unroll
  for (int q = kContinuations - 1; q >= 0; --q) {
    if (before[q]) {
      if (q > 0 && before[q - 1]) {  // shift one place back
        l.s[q] = l.s[q - 1];
        l.t[q] = l.t[q - 1];
        l.ok[q] = l.ok[q - 1];
      } else {  // the insertion place
        l.s[q] = s;
        l.t[q] = t;
        l.ok[q] = true;
      }
    }
  }
}

// One block of 256 threads; warp b handles active beam b.
__global__ void __launch_bounds__(256)
    beam_expand_kernel(const float* __restrict__ hyp_scores, const int32_t* __restrict__ pick_ids,
                       const float* __restrict__ upd_state, int n_pick, int n_rows, int n_hyp, int depth,
                       float* __restrict__ hyp_state, int32_t* __restrict__ hyp_tok, float* __restrict__ hyp_logp,
                       int32_t* __restrict__ hyp_slot, int32_t* __restrict__ node_tok,
                       int8_t* __restrict__ node_parent, uint8_t* __restrict__ node_depth,
                       float* __restrict__ node_logp, int32_t* __restrict__ node_count) {
  __shared__ int s_ctok[kMaxExpandRows * kContinuations];
  __shared__ float s_clp[kMaxExpandRows * kContinuations];
  __shared__ int s_cnode[kMaxExpandRows * kContinuations];
  __shared__ int s_cbeam[kMaxExpandRows * kContinuations];
  __shared__ int s_order[kMaxExpandRows * kContinuations];
  __shared__ int s_n0;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  if (tid == 0) s_n0 = node_count[0];

  if (warp < n_rows) {
    const int b = warp;
    const float lambda = hyp_logp[b];
    const int nu = hyp_slot[b];
    const float* row = hyp_scores + static_cast<size_t>(b) * static_cast<size_t>(n_pick);
    const float floor_value = __uint_as_float(kFloorBits);
    // mu: the maximum of FLOOR and all scores (NaN ignored); exact.
    float mu = floor_value;
    for (int k = lane; k < n_pick; k += 32) mu = fmaxf(mu, row[k]);
    mu = warp_max_exact(mu);
    // zeta: each lane adds its positions in increasing order, then a fixed butterfly over the lanes.
    float zeta = 0.0f;
    for (int k = lane; k < n_pick; k += 32) zeta = __fadd_rn(zeta, __expf(__fsub_rn(row[k], mu)));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) zeta = __fadd_rn(zeta, __shfl_xor_sync(kFullMask, zeta, off));
    const float norm = __fadd_rn(mu, logf(fmaxf(zeta, __uint_as_float(kTinyBits))));
    // The four best eligible positions under the beam order (eligible: not NaN, not below FLOOR).
    BestFour best;
#pragma unroll
    for (int p = 0; p < kContinuations; ++p) {
      best.s[p] = floor_value;
      best.t[p] = 0;
      best.ok[p] = false;
    }
    for (int k = lane; k < n_pick; k += 32) {
      const float s = row[k];
      if (s == s && s >= floor_value) best4_insert(best, s, pick_ids[k]);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      BestFour other;
#pragma unroll
      for (int p = 0; p < kContinuations; ++p) {
        other.s[p] = __shfl_xor_sync(kFullMask, best.s[p], off);
        other.t[p] = __shfl_xor_sync(kFullMask, best.t[p], off);
        other.ok[p] = __shfl_xor_sync(kFullMask, best.ok[p] ? 1 : 0, off) != 0;
      }
      // Merge two sorted lists, keep the first four.  The result is the same in both partners.
      BestFour merged;
      int ia = 0, ib = 0;
#pragma unroll
      for (int p = 0; p < kContinuations; ++p) {
        float as = floor_value, bs = floor_value;
        int at = 0, bt = 0;
        bool aok = false, bok = false;
#pragma unroll
        for (int q = 0; q < kContinuations; ++q) {
          if (q == ia) {
            as = best.s[q];
            at = best.t[q];
            aok = best.ok[q];
          }
          if (q == ib) {
            bs = other.s[q];
            bt = other.t[q];
            bok = other.ok[q];
          }
        }
        if (o3_before(bs, bt, bok, as, at, aok)) {
          merged.s[p] = bs;
          merged.t[p] = bt;
          merged.ok[p] = bok;
          ++ib;
        } else {
          merged.s[p] = as;
          merged.t[p] = at;
          merged.ok[p] = aok;
          ++ia;
        }
      }
      best = merged;
    }
    if (lane < kContinuations) {
      float s = best.s[0];
      int t = best.t[0];
      bool ok = best.ok[0];
#pragma unroll
      for (int p = 1; p < kContinuations; ++p) {
        if (lane == p) {
          s = best.s[p];
          t = best.t[p];
          ok = best.ok[p];
        }
      }
      float lp;
      if (ok) {
        // fl(lambda + fl(score - norm)); the increment is never positive (normalizer at least 1).  The guard only
        // acts outside normal operation (NaN or infinite scores) and keeps log-probabilities from increasing.
        float inc = __fsub_rn(s, norm);
        if (!(inc <= 0.0f)) inc = 0.0f;
        lp = __fadd_rn(lambda, inc);
      } else {
        t = 0;
        lp = __uint_as_float(kMaskedBits);
      }
      const int c = b * kContinuations + lane;
      s_ctok[c] = t;
      s_clp[c] = lp;
      s_cnode[c] = nu;
      s_cbeam[c] = b;
    }
  }
  __syncthreads();

  // Rank of every continuation under the depth order (a strict total order, so the ranks are a permutation).
  const int nc = n_rows * kContinuations;
  if (warp == 0 && lane < nc) {
    const float my = s_clp[lane];
    int rank = 0;
    for (int o = 0; o < nc; ++o) {
      if (o != lane && o4_before(s_clp[o], o, my, lane)) ++rank;
    }
    s_order[rank] = lane;
  }
  __syncthreads();

  const int n0 = s_n0;
  const int per_depth = (depth == 1) ? 4 : 8;
  int n = nc < per_depth ? nc : per_depth;
  if (n > kNodeCapacity - n0) n = kNodeCapacity - n0;
  if (n < 0 || n0 < 0) n = 0;
  if (tid < n) {
    const int c = s_order[tid];
    node_tok[n0 + tid] = s_ctok[c];
    node_parent[n0 + tid] = static_cast<int8_t>(s_cnode[c]);
    node_depth[n0 + tid] = static_cast<uint8_t>(depth);
    node_logp[n0 + tid] = s_clp[c];
  }
  if (tid == 0) node_count[0] = n0 + n;
  const int live = (n_hyp < n) ? n_hyp : n;
  if (tid < n_hyp) {
    if (tid < live) {
      const int c = s_order[tid];
      hyp_tok[tid] = s_ctok[c];
      hyp_logp[tid] = s_clp[c];
      hyp_slot[tid] = n0 + tid;
    } else {  // a dead beam that repeats the first continuation
      const int c = s_order[0];
      hyp_tok[tid] = s_ctok[c];
      hyp_logp[tid] = __uint_as_float(kMaskedBits);
      hyp_slot[tid] = n0;
    }
  }
  for (int i = tid; i < n_hyp * kStateWidth; i += blockDim.x) {
    const int j = i / kStateWidth, col = i - j * kStateWidth;
    const int c = (j < live) ? s_order[j] : s_order[0];
    hyp_state[i] = upd_state[static_cast<size_t>(s_cbeam[c]) * kStateWidth + static_cast<size_t>(col)];
  }
}

}  // namespace

// The drafter tree's 8-bit vocabulary table, built once at load time from the BF16 unembedding matrix W (row-major,
// row stride H; only rows 0..V-1 are read): codes[V x H] (row r at byte r x H, no padding) and row_scale[V], by the
// 8-bit rule above, exactly.  Row r of the unembedding is then approximately row_scale[r] x codes of row r.
void launch_tree_build_vocab_table(const __nv_bfloat16* W, int8_t* codes, float* row_scale, int V, int H,
                                   cudaStream_t s) {
  if (V <= 0 || H <= 0) return;
  const int wide = ((H % 8) == 0 && is_aligned(W, 16) && is_aligned(codes, 8)) ? 1 : 0;
  const long long warps = V;
  long long blocks = (warps + 7) / 8;
  if (blocks > 65535) blocks = 65535;
  table_codes_kernel<<<static_cast<unsigned>(blocks), 256, 0, s>>>(W, codes, row_scale, V, H, wide);
}

// First-pass score of every vocabulary row at each of the seven depths, as described above: row t - 1 of
// vocab_scores[7 x V] (row stride V) holds depth t.  depth_vecs holds the seven depth vectors (row stride H), suppress
// is the suppression mask (a nonzero byte for each suppressed token) or null, and quant_vecs[7 x H] and
// quant_scales[7] are scratch.
void launch_tree_draft_vocab_scores(const int8_t* codes, const float* row_scale, const float* depth_vecs,
                                    int8_t* quant_vecs, float* quant_scales, const uint8_t* suppress,
                                    float* vocab_scores, int V, int H, cudaStream_t s) {
  if (V <= 0 || H <= 0) return;
  depth_quantize_kernel<<<kDepthRows, 256, 0, s>>>(depth_vecs, quant_vecs, quant_scales, H);
  const bool fast = (H % 16) == 0 && (H / 16) <= kMaxDotChunks && is_aligned(codes, 16) && is_aligned(quant_vecs, 16);
  if (fast) {
    const int nquads = (V + 3) / 4;
    const int needed = (nquads + 7) / 8;  // eight warps per block, at least one quad each
    int blocks = multiprocessor_count() * 2;
    if (blocks > needed) blocks = needed;
    if (H == kRescoreHidden) {
      vocab_sweep_kernel<kRescoreChunks><<<blocks, 256, 0, s>>>(codes, row_scale, quant_vecs, quant_scales, suppress,
                                                                vocab_scores, V, H);
    } else {
      vocab_sweep_kernel<0><<<blocks, 256, 0, s>>>(codes, row_scale, quant_vecs, quant_scales, suppress, vocab_scores,
                                                   V, H);
    }
  } else {
    long long blocks = (static_cast<long long>(V) + 7) / 8;
    if (blocks > 65535) blocks = 65535;
    vocab_sweep_plain_kernel<<<static_cast<unsigned>(blocks), 256, 0, s>>>(codes, row_scale, quant_vecs, quant_scales,
                                                                          suppress, vocab_scores, V, H);
  }
}

// n_pick candidate token ids per depth (1 to kSurvivorCount), chosen in the two stages described above: row t - 1 of
// pick_ids[7 x n_pick] (row stride n_pick) holds depth t.  surv_ids and surv_vals (7 x kSurvivorCount each) are
// scratch; pick_vals, unless null, receives the first-pass score of each candidate at the same position.
void launch_tree_draft_candidates(const float* vocab_scores, int V, int n_pick, int32_t* surv_ids, float* surv_vals,
                                  int32_t* pick_ids, float* pick_vals, cudaStream_t s) {
  // More candidates than survivors: the launcher would enqueue nothing and leave pick_ids as it was, so a debug build
  // stops here.
  assert(n_pick <= kSurvivorCount && "launch_tree_draft_candidates: n_pick above the survivor count");
  if (V <= 0 || n_pick < 1 || n_pick > kSurvivorCount) return;
  group_survivors_kernel<<<dim3(kGroupCount / 8, kDepthRows), 256, 0, s>>>(vocab_scores, V, surv_ids, surv_vals);
  survivor_pick_kernel<<<kDepthRows, 1024, 0, s>>>(surv_ids, surv_vals, n_pick, pick_ids, pick_vals);
}

// Reset of the search before depth 1, with the root token read from d_root_tok[0] on the device: all 4 x 256 beam
// states +0; beam 0 holds the root token with log-probability 0 at slot 0, beams 1 to 3 the same token with
// log-probability MASKED at slot 0; node-table slot 0 becomes (root token, parent -1, depth 0, log-probability 0) and
// the count 1.  Slots 1 to 63 are not written.
void launch_tree_draft_reset(const int32_t* d_root_tok, float* hyp_state, int32_t* hyp_tok, float* hyp_logp,
                             int32_t* hyp_slot, int32_t* node_tok, int8_t* node_parent, uint8_t* node_depth,
                             float* node_logp, int32_t* node_count, cudaStream_t s) {
  search_reset_kernel<<<1, 256, 0, s>>>(d_root_tok, hyp_state, hyp_tok, hyp_logp, hyp_slot, node_tok, node_parent,
                                        node_depth, node_logp, node_count);
}

// Recurrent cell input of each of the first n_rows beams, row b of cell_in[n_rows x (2 R + 2 H)]: [0, R) the beam's
// state (hyp_state, row stride R), [R, 2 R) the tok_table row of the beam's previous token (BF16, widened exactly),
// [2 R, 2 R + H) depth_vec and [2 R + H, 2 R + 2 H) ctx_feat.  The order of the four parts follows the columns of the
// recurrent head's projection matrix, which multiplies these rows next.
void launch_tree_draft_cell_input(const int32_t* hyp_tok, const float* hyp_state, const float* depth_vec,
                                  const float* ctx_feat, const __nv_bfloat16* tok_table, float* cell_in, int n_rows,
                                  int R, int H, cudaStream_t s) {
  if (n_rows <= 0 || R < 0 || H < 0 || (R == 0 && H == 0)) return;
  const int width = 2 * R + 2 * H;
  int bx = (width + 255) / 256;
  if (bx > 64) bx = 64;
  cell_input_kernel<<<dim3(bx, n_rows), 256, 0, s>>>(hyp_tok, hyp_state, depth_vec, ctx_feat, tok_table, cell_in, R, H);
}

// Gated state update and readout of each of the first n_rows beams from p = cell_proj[n_rows x 3 R] and the BF16 bias
// (widened exactly).  For channel j, with P_i = fl(p[b][i R + j] + bias[i R + j]): gate = fl(1 / fl(1 + expf(-P_0))),
// next = fl(fl(gate x state) + fl(fl(1 - gate) x tanhf(P_1))) into upd_state, and tanhf(P_2) into readout (both
// n_rows x R; upd_state is a different buffer from hyp_state).
void launch_tree_draft_cell_update(const float* cell_proj, const __nv_bfloat16* proj_bias, const float* hyp_state,
                                   float* upd_state, float* readout, int n_rows, int R, cudaStream_t s) {
  if (n_rows <= 0 || R <= 0) return;
  const int blocks = (n_rows * R + 255) / 256;
  cell_update_kernel<<<blocks, 256, 0, s>>>(cell_proj, proj_bias, hyp_state, upd_state, readout, n_rows, R);
}

// Scoring vector of each of the first n_rows beams, in place: score_vec[b][i] = fl(score_vec[b][i] +
// fl(out_bias[i] + depth_vec[i])) for score_vec[n_rows x H] (the bias and the depth vector are added first).
void launch_tree_draft_score_vectors(float* score_vec, const float* out_bias, const float* depth_vec, int n_rows,
                                     int H, cudaStream_t s) {
  if (n_rows <= 0 || H <= 0) return;
  const int blocks = (n_rows * H + 255) / 256;
  score_vector_kernel<<<blocks, 256, 0, s>>>(score_vec, out_bias, depth_vec, n_rows, H);
}

// Capped score of each of the depth's n_pick candidates (pick_ids) for each of the first n_rows beams (1 to
// kMaxRescoreRows), as described above: hyp_scores[b x n_pick + k].  The scoring vectors have a row stride of 2304,
// suppress is the suppression mask or null, and softcap <= 0 means no soft-cap.
void launch_tree_draft_rescore(const int8_t* codes, const float* row_scale, const float* score_vec,
                               const int32_t* pick_ids, const uint8_t* suppress, int n_pick, int n_rows,
                               float softcap, float* hyp_scores, cudaStream_t s) {
  // More beams than the kernel handles: the launcher would enqueue nothing and leave hyp_scores as it was, for the
  // expansion to read, so a debug build stops here.
  assert(n_rows <= kMaxRescoreRows && "launch_tree_draft_rescore: n_rows above kMaxRescoreRows");
  if (n_pick <= 0 || n_rows <= 0 || n_rows > kMaxRescoreRows) return;
  const int wide = (is_aligned(codes, 16) && is_aligned(score_vec, 16)) ? 1 : 0;
  const int blocks = (n_pick + 31) / 32;
  candidate_rescore_kernel<<<blocks, 256, 0, s>>>(codes, row_scale, score_vec, pick_ids, suppress, n_pick, n_rows,
                                                  softcap, hyp_scores, wide);
}

// Extends the first n_rows beams (1 to kMaxExpandRows) by one depth, as described above: it reads their scores
// hyp_scores[n_rows x n_pick] of the candidates pick_ids and their updated states upd_state (row stride 256), writes
// the n_hyp beams of the next depth (hyp_state, a different buffer from upd_state, and hyp_tok, hyp_logp, hyp_slot)
// and appends the depth's nodes to the node table (node_tok, node_parent, node_depth, node_logp, node_count).
void launch_tree_draft_expand(const float* hyp_scores, const int32_t* pick_ids, const float* upd_state, int n_pick,
                              int n_rows, int n_hyp, int depth, float* hyp_state, int32_t* hyp_tok, float* hyp_logp,
                              int32_t* hyp_slot, int32_t* node_tok, int8_t* node_parent, uint8_t* node_depth,
                              float* node_logp, int32_t* node_count, cudaStream_t s) {
  // More beams than the kernel handles: the launcher would enqueue nothing and leave the beams and the node table as
  // they were, so a debug build stops here.
  assert(n_rows <= kMaxExpandRows && "launch_tree_draft_expand: n_rows above kMaxExpandRows");
  if (n_rows < 1 || n_rows > kMaxExpandRows || n_hyp < 1 || n_pick < 0) return;
  beam_expand_kernel<<<1, 256, 0, s>>>(hyp_scores, pick_ids, upd_state, n_pick, n_rows, n_hyp, depth, hyp_state,
                                       hyp_tok, hyp_logp, hyp_slot, node_tok, node_parent, node_depth, node_logp,
                                       node_count);
}

}  // namespace yskn::ink2
