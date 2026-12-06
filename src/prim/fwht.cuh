// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
#pragma once

#include "bf16_math.cuh"

#include <cstdint>

namespace yskn::prim {

/// Ordering of inter-group (local registers) vs intra-group (32-lane warp shuffle) stages.
/// - `WarpThenLocal`: flat butterfly order h = 1,2,4,8,16,32,64,128 (matches Qwen3.5 / Gemma4 / Qwen4 0-ULP).
/// - `LocalThenWarp`: local 4-elem butterfly then warp shuffle 1..16 (matches Inkling-2 RHT-128 0-ULP).
enum class FwhtOrder : uint8_t {
  WarpThenLocal = 0,
  LocalThenWarp = 1,
};

template <int N>
YSKN_PRIM_HD constexpr float fwht_inv_sqrt() noexcept {
  static_assert(N == 32 || N == 64 || N == 128 || N == 256, "FWHT N must be 32, 64, 128, or 256");
  if constexpr (N == 32)  return 0.17677669529663688f;  // 1 / sqrt(32)
  if constexpr (N == 64)  return 0.125f;                // 1 / sqrt(64)
  if constexpr (N == 128) return 0.08838834764831844f;  // 1 / sqrt(128)
  return 0.0625f;                                       // 1 / sqrt(256)
}

/// Compile-time local radix-2 Walsh-Hadamard butterfly on `G` register values (`G` in {1, 2, 4, 8}).
template <int G>
YSKN_PRIM_HD void fwht_local(float (&v)[G]) noexcept {
  static_assert(G == 1 || G == 2 || G == 4 || G == 8, "fwht_local G must be 1, 2, 4, or 8");
  if constexpr (G == 2) {
    const float a0 = fadd_rn(v[0], v[1]);
    const float a1 = fsub_rn(v[0], v[1]);
    v[0] = a0;
    v[1] = a1;
  } else if constexpr (G == 4) {
    const float a0 = fadd_rn(v[0], v[1]);
    const float a1 = fsub_rn(v[0], v[1]);
    const float a2 = fadd_rn(v[2], v[3]);
    const float a3 = fsub_rn(v[2], v[3]);
    v[0] = fadd_rn(a0, a2);
    v[1] = fadd_rn(a1, a3);
    v[2] = fsub_rn(a0, a2);
    v[3] = fsub_rn(a1, a3);
  } else if constexpr (G == 8) {
    YSKN_PRIM_UNROLL
    for (int h = 1; h < 8; h <<= 1) {
      YSKN_PRIM_UNROLL
      for (int i = 0; i < 8; ++i) {
        if ((i & h) == 0) {
          const float a = v[i];
          const float b = v[i + h];
          v[i]     = fadd_rn(a, b);
          v[i + h] = fsub_rn(a, b);
        }
      }
    }
  }
}

#if defined(__CUDACC__) || defined(__HIPCC__)

/// 32-lane warp butterfly (5 XOR shuffle stages: 1, 2, 4, 8, 16), Wave32 Volta/Ampere/Blackwell/RDNA safe.
YSKN_PRIM_D void fwht_warp32_stages(float& x, int lane) noexcept {
  YSKN_PRIM_UNROLL
  for (int st = 1; st < 32; st <<= 1) {
    const float other = __shfl_xor_sync(0xffffffffu, x, st);
    x = (lane & st) ? fsub_rn(other, x) : fadd_rn(x, other);
  }
}

/// Warp-cooperative orthonormal FWHT for `N` in {32, 64, 128, 256} in strided warp layout:
/// lane `l` owns elements `{l + 32 * g | g = 0 .. N/32 - 1}`.
template <int N, bool ApplyInvSqrt = true,
          FwhtOrder Order = (N == 128 ? FwhtOrder::LocalThenWarp : FwhtOrder::WarpThenLocal)>
YSKN_PRIM_D void fwht_warp(float (&v)[N / 32], int lane) noexcept {
  static_assert(N == 32 || N == 64 || N == 128 || N == 256, "FWHT N must be 32, 64, 128, or 256");
  constexpr int G = N / 32;

  if constexpr (Order == FwhtOrder::LocalThenWarp) {
    fwht_local<G>(v);
    YSKN_PRIM_UNROLL
    for (int g = 0; g < G; ++g) {
      fwht_warp32_stages(v[g], lane);
    }
  } else {
    YSKN_PRIM_UNROLL
    for (int g = 0; g < G; ++g) {
      fwht_warp32_stages(v[g], lane);
    }
    fwht_local<G>(v);
  }

  if constexpr (ApplyInvSqrt) {
    constexpr float kScale = fwht_inv_sqrt<N>();
    YSKN_PRIM_UNROLL
    for (int g = 0; g < G; ++g) {
      v[g] = fmul_rn(v[g], kScale);
    }
  }
}

/// Spec entry-point alias: array form for `N = 32, 64, 128, 256`.
template <int N, bool ApplyInvSqrt = true,
          FwhtOrder Order = (N == 128 ? FwhtOrder::LocalThenWarp : FwhtOrder::WarpThenLocal)>
YSKN_PRIM_D void fwht_thread_or_warp(float (&v)[N / 32], int lane) noexcept {
  fwht_warp<N, ApplyInvSqrt, Order>(v, lane);
}

/// Scalar convenience overload for `N = 32` (1 element per lane).
template <int N = 32, bool ApplyInvSqrt = true>
YSKN_PRIM_D void fwht_thread_or_warp(float& x, int lane) noexcept {
  static_assert(N == 32, "Scalar fwht_thread_or_warp overload requires N == 32");
  fwht_warp32_stages(x, lane);
  if constexpr (ApplyInvSqrt) {
    x = fmul_rn(x, fwht_inv_sqrt<32>());
  }
}

/// Block / sub-block 1-element-per-thread FWHT (`N` in {32, 64, 128, 256}).
/// Matches `kvx_fwht256_halfblk`, `kvx_fwht64_halfblk`, and `block_fwht256` 0-ULP.
/// `d_in_vec` is `threadIdx.x & (N - 1)`; `smem` holds at least `smem_base + N` floats.
template <int N, bool ApplyInvSqrt = true>
YSKN_PRIM_D float fwht_block(float x, float* smem, int d_in_vec, int smem_base = 0) noexcept {
  static_assert(N == 32 || N == 64 || N == 128 || N == 256, "fwht_block N must be 32, 64, 128, or 256");
  const int lane = d_in_vec & 31;
  fwht_warp32_stages(x, lane);
  if constexpr (N > 32) {
    smem[smem_base + d_in_vec] = x;
    __syncthreads();
    YSKN_PRIM_UNROLL
    for (int st = 32; st < N; st <<= 1) {
      const float other = smem[smem_base + (d_in_vec ^ st)];
      __syncthreads();
      x = (d_in_vec & st) ? fsub_rn(other, x) : fadd_rn(x, other);
      if (st << 1 < N) {
        smem[smem_base + d_in_vec] = x;
        __syncthreads();
      }
    }
  }
  if constexpr (ApplyInvSqrt) {
    x = fmul_rn(x, fwht_inv_sqrt<N>());
  }
  return x;
}

#endif  // defined(__CUDACC__) || defined(__HIPCC__)

/// Host reference FWHT with exact stage ordering matching `fwht_warp<N, ApplyInvSqrt, Order>` 0-ULP.
template <int N, bool ApplyInvSqrt = true,
          FwhtOrder Order = (N == 128 ? FwhtOrder::LocalThenWarp : FwhtOrder::WarpThenLocal)>
inline void fwht_host(float* x) noexcept {
  static_assert(N == 32 || N == 64 || N == 128 || N == 256, "FWHT N must be 32, 64, 128, or 256");

  auto do_warp_stages = [&]() {
    constexpr int kG = N / 32;
    for (int g = 0; g < kG; ++g) {
      float* seg = x + g * 32;
      for (int st = 1; st < 32; st <<= 1) {
        float tmp[32];
        for (int lane = 0; lane < 32; ++lane) {
          const float a = seg[lane];
          const float b = seg[lane ^ st];
          tmp[lane] = (lane & st) ? (b - a) : (a + b);
        }
        for (int lane = 0; lane < 32; ++lane) seg[lane] = tmp[lane];
      }
    }
  };

  auto do_local_stages = [&]() {
    constexpr int kG = N / 32;
    for (int lane = 0; lane < 32; ++lane) {
      float v[kG];
      for (int g = 0; g < kG; ++g) v[g] = x[g * 32 + lane];
      fwht_local<kG>(v);
      for (int g = 0; g < kG; ++g) x[g * 32 + lane] = v[g];
    }
  };

  if constexpr (Order == FwhtOrder::LocalThenWarp) {
    do_local_stages();
    do_warp_stages();
  } else {
    do_warp_stages();
    do_local_stages();
  }

  if constexpr (ApplyInvSqrt) {
    constexpr float kScale = fwht_inv_sqrt<N>();
    for (int i = 0; i < N; ++i) x[i] *= kScale;
  }
}

}  // namespace yskn::prim
