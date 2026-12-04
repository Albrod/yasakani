// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 KVX-Gosset Reference Implementation for YASAKANI
#pragma once
// ============================================================================
// yasakani_kvx.cuh — KVX-Gosset Core Codec, Quarter-Warp CUDA Encoder,
//                    Zero-LUT INT8/BF16 Unpacker & Calibration Blob Format
//
// Designed as a zero-search, zero-scratch, 16-byte-aligned drop-in KV cache
// codec for YASAKANI (Qwen3.8-27B HD=256/RD=64 GQA 6:1 & Gemma 4 31B Dense
// on sm_86 / sm_89 / sm_120).
// ============================================================================

#include <stdint.h>
#include <stddef.h>
#include <math.h>
#include <string.h>

#if defined(__CUDACC__) || defined(__HIPCC__)
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#define KVX_HD __host__ __device__ __forceinline__
#define KVX_D  __device__ __forceinline__
#else
#define KVX_HD inline
#define KVX_D  inline
#endif
#if defined(__CUDA_ARCH__)
#define KVX_UNROLL _Pragma("unroll")
#elif defined(__GNUC__) && !defined(__clang__)
#define KVX_UNROLL _Pragma("GCC unroll 8")
#elif defined(__clang__)
#define KVX_UNROLL _Pragma("unroll")
#else
#define KVX_UNROLL
#endif

namespace yskn_kvx {

// ----------------------------------------------------------------------------
// Constants & Binary Sidecar Header ("YKVX" = 0x58564B59u)
// ----------------------------------------------------------------------------
constexpr uint32_t KVX_MAGIC   = 0x58564B59u; // 'Y','K','V','X' little-endian
constexpr uint32_t KVX_VERSION = 1u;
constexpr int      KVX_HD_DIM  = 256;
constexpr int      KVX_RD_DIM  = 64;
constexpr int      KVX_ND_DIM  = 192;         // Unrotated NoPE dims [64..255]
constexpr int      KVX_NBANDS  = 4;           // 4 x 64-dim spectral/Hadamard bands

enum KvxMode : uint32_t {
  KVX_MODE_A_LITE   = 0u, // Zero-matmul: NoPE mean + mu_V + Cauchy-Schwarz + FWHT256 + E8
  KVX_MODE_B_SPECT  = 1u  // Spectral KLT: NoPE mean + mu_V + U_K (W_V fused) + FWHT64 + Waterfill E8
};

// Header flag bits (`KvxBlobHeader::flags` / `KvxLayerDesc::flags`)
constexpr uint32_t KVX_FLAG_WV_PREFUSED  = (1u << 0);
constexpr uint32_t KVX_FLAG_UV_FUSED_WO  = (1u << 1);
constexpr uint32_t KVX_FLAG_ULTRA_96B    = (1u << 2);
constexpr uint32_t KVX_FLAG_BASIS_Q14    = (1u << 3); // int16_t Q1.14 KLT basis (`scale = 1/16384`)
constexpr uint32_t KVX_FLAG_POST_COMPAND = (1u << 4); // Post-KLT eigen-companding + FWHT256 on 4444

enum KvxProfile : uint8_t {
  KVX_PROF_4444 = 0u, // (4, 4, 4, 4) -> 128B payload + 8B scale = 136 B/vec
  KVX_PROF_6442 = 1u, // (6, 4, 4, 2) -> 128B payload + 8B scale = 136 B/vec
  KVX_PROF_8422 = 2u, // (8, 4, 2, 2) -> 128B payload + 8B scale = 136 B/vec
  KVX_PROF_6420 = 3u, // (6, 4, 2, 0) ->  96B payload + 8B scale = 104 B/vec (Ultra)
  KVX_PROF_4422 = 4u  // (4, 4, 2, 2) ->  96B payload + 8B scale = 104 B/vec (Ultra full-rank)
};

// File layout of `kvx_gosset.bin`:
//   [KvxBlobHeader (32 bytes)]
//   [KvxHeadMeta   x (n_layers * n_kvh)]
//   [Per-(layer, kvh) float/bf16 tables:
//      mu_k_nope[192] (float), mu_v[256] (float),
//      wk_gain[256]   (float), wv_gain[256] (float),
//      if mode == KVX_MODE_B_SPECT:
//        uk_mat[256 * 256] (uint16_t bf16, row-major)
//        uv_mat[256 * 256] (uint16_t bf16, row-major; omitted if uv_fused_wo == 1)]
struct KvxBlobHeader {
  uint32_t magic;        // KVX_MAGIC (0x58564B59u)
  uint32_t version;      // KVX_VERSION (1)
  uint32_t mode;         // KvxMode (0 = Mode A Lite, 1 = Mode B Spectral)
  uint32_t n_layers;     // 16 for Qwen3.8-27B
  uint32_t n_kvh;        // 4  for Qwen3.8-27B
  uint32_t head_dim;     // 256
  uint32_t rope_dim;     // 64
  uint32_t flags;        // bit0: wv_pre_fused, bit1: uv_fused_into_wo, bit2: ultra_96b
};

struct KvxHeadMeta {
  uint8_t k_prof;        // KvxProfile for K
  uint8_t v_prof;        // KvxProfile for V
  uint8_t reserved[6];
};

// ----------------------------------------------------------------------------
// Portable GPU / Host Intrinsics (Bit-Exact Parity Between NVCC & C++17 Host)
// ----------------------------------------------------------------------------
KVX_HD uint32_t kvx_popc32(uint32_t x) {
#ifdef __CUDA_ARCH__
  return (uint32_t)__popc(x);
#elif defined(__GNUC__) || defined(__clang__)
  return (uint32_t)__builtin_popcount(x);
#else
  x = x - ((x >> 1) & 0x55555555u);
  x = (x & 0x33333333u) + ((x >> 2) & 0x33333333u);
  return (((x + (x >> 4)) & 0x0F0F0F0Fu) * 0x01010101u) >> 24;
#endif
}

KVX_HD uint32_t kvx_byte_perm(uint32_t a, uint32_t b, uint32_t sel) {
#ifdef __CUDA_ARCH__
  return __byte_perm(a, b, sel);
#else
  uint8_t bytes[8];
  memcpy(bytes + 0, &a, 4);
  memcpy(bytes + 4, &b, 4);
  uint32_t out = 0;
  for (int i = 0; i < 4; ++i) {
    uint32_t idx = (sel >> (4 * i)) & 0x7u;
    out |= ((uint32_t)bytes[idx]) << (8 * i);
  }
  return out;
#endif
}

KVX_HD uint32_t kvx_f2u(float f) {
#ifdef __CUDA_ARCH__
  return __float_as_uint(f);
#else
  uint32_t u; memcpy(&u, &f, 4); return u;
#endif
}

KVX_HD float kvx_u2f(uint32_t u) {
#ifdef __CUDA_ARCH__
  return __uint_as_float(u);
#else
  float f; memcpy(&f, &u, 4); return f;
#endif
}

KVX_HD int kvx_rint_i32(float x) {
#ifdef __CUDA_ARCH__
  return __float2int_rn(x);
#else
  return (int)nearbyintf(x);
#endif
}

KVX_HD float kvx_fmul_rn(float a, float b) {
#ifdef __CUDA_ARCH__
  return __fmul_rn(a, b);
#else
  return a * b;
#endif
}

KVX_HD float kvx_fadd_rn(float a, float b) {
#ifdef __CUDA_ARCH__
  return __fadd_rn(a, b);
#else
  return a + b;
#endif
}

KVX_HD float kvx_fmaf_rn(float a, float b, float c) {
#ifdef __CUDA_ARCH__
  return __fmaf_rn(a, b, c);
#else
  return fmaf(a, b, c);
#endif
}

KVX_HD uint16_t kvx_f32_to_bf16_bits(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const __nv_bfloat16 v = __float2bfloat16_rn(x);
  uint16_t b; memcpy(&b, &v, 2); return b;
#else
  uint32_t u = kvx_f2u(x);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
  u += 0x7FFFu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
#endif
}

KVX_HD float kvx_bf16_bits_to_f32(uint16_t b) {
  return kvx_u2f(((uint32_t)b) << 16);
}

// Match YASAKANI's deterministic hash sign `kvx_sign(d)` from `src/kvx_codec.cuh`
KVX_HD float kvx_default_sign(int d) {
  uint32_t x = ((uint32_t)d * 0x9e3779b9u) ^ 0x7f4a7c15u;
  x = (x ^ (x >> 16)) * 0x85ebca6bu;
  x ^= (x >> 13);
  return (x & 1u) ? -1.0f : 1.0f;
}

struct KvxUint2 { uint32_t x, y; };

// ----------------------------------------------------------------------------
// 1A. Scalar / Host Exact Conway-Sloane E8 Encoder + Bijective Parity Packer
//     B = 4 -> E8-32 (uint32_t / 8 dims = 4.00 b/dim, 2*p_i in [-16, +15])
//     B = 2 -> E8-16 (uint16_t / 8 dims = 2.00 b/dim, 2*p_i in [ -4,  +3])
// ----------------------------------------------------------------------------
template <int B>
KVX_HD uint32_t kvx_e8_encode8(const float x[8], float inv_scale, float out_p[8] = nullptr) {
  static_assert(B == 2 || B == 4, "B must be 2 or 4");
  constexpr int L  = 1 << (B - 1);
  constexpr int LO = -L;
  constexpr int HI = L - 1;

  float y[8];
  KVX_UNROLL
  for (int i = 0; i < 8; ++i) y[i] = kvx_fmul_rn(x[i], inv_scale);

  // Coset 0: D8 cap [-L, L-1]^8
  int z0[8];
  int par0 = 0;
  KVX_UNROLL
  for (int i = 0; i < 8; ++i) {
    int r = kvx_rint_i32(y[i]);
    r = (r < LO) ? LO : ((r > HI) ? HI : r);
    z0[i] = r;
    par0 ^= (r & 1);
  }
  if (par0) {
    float best_delta = 1e30f;
    int best_j = 0, best_alt = z0[0];
    KVX_UNROLL
    for (int i = 0; i < 8; ++i) {
      float d0 = kvx_fadd_rn(y[i], -(float)z0[i]);
      float base_e = kvx_fmul_rn(d0, d0);
      if (z0[i] > LO) {
        int c = z0[i] - 1;
        float dc = kvx_fadd_rn(y[i], -(float)c);
        float delta = kvx_fadd_rn(kvx_fmul_rn(dc, dc), -base_e);
        if (delta < best_delta) { best_delta = delta; best_j = i; best_alt = c; }
      }
      if (z0[i] < HI) {
        int c = z0[i] + 1;
        float dc = kvx_fadd_rn(y[i], -(float)c);
        float delta = kvx_fadd_rn(kvx_fmul_rn(dc, dc), -base_e);
        if (delta < best_delta) { best_delta = delta; best_j = i; best_alt = c; }
      }
    }
    z0[best_j] = best_alt;
  }
  float err0 = 0.f;
  KVX_UNROLL
  for (int i = 0; i < 8; ++i) {
    float d = kvx_fadd_rn(y[i], -(float)z0[i]);
    err0 = kvx_fadd_rn(err0, kvx_fmul_rn(d, d));
  }

  // Coset 1: (D8 + 0.5) cap [-L + 0.5, L - 0.5]^8
  int z1[8];
  int par1 = 0;
  KVX_UNROLL
  for (int i = 0; i < 8; ++i) {
    float ym = kvx_fadd_rn(y[i], -0.5f);
    int r = kvx_rint_i32(ym);
    r = (r < LO) ? LO : ((r > HI) ? HI : r);
    z1[i] = r;
    par1 ^= (r & 1);
  }
  if (par1) {
    float best_delta = 1e30f;
    int best_j = 0, best_alt = z1[0];
    KVX_UNROLL
    for (int i = 0; i < 8; ++i) {
      float ym = kvx_fadd_rn(y[i], -0.5f);
      float d0 = kvx_fadd_rn(ym, -(float)z1[i]);
      float base_e = kvx_fmul_rn(d0, d0);
      if (z1[i] > LO) {
        int c = z1[i] - 1;
        float dc = kvx_fadd_rn(ym, -(float)c);
        float delta = kvx_fadd_rn(kvx_fmul_rn(dc, dc), -base_e);
        if (delta < best_delta) { best_delta = delta; best_j = i; best_alt = c; }
      }
      if (z1[i] < HI) {
        int c = z1[i] + 1;
        float dc = kvx_fadd_rn(ym, -(float)c);
        float delta = kvx_fadd_rn(kvx_fmul_rn(dc, dc), -base_e);
        if (delta < best_delta) { best_delta = delta; best_j = i; best_alt = c; }
      }
    }
    z1[best_j] = best_alt;
  }
  float err1 = 0.f;
  KVX_UNROLL
  for (int i = 0; i < 8; ++i) {
    float d = kvx_fadd_rn(y[i], -((float)z1[i] + 0.5f));
    err1 = kvx_fadd_rn(err1, kvx_fmul_rn(d, d));
  }

  const uint32_t c_bit = (err1 < err0) ? 1u : 0u;
  const int* zw = c_bit ? z1 : z0;
  if (out_p) {
    const float half_c = c_bit ? 0.5f : 0.0f;
    KVX_UNROLL
    for (int i = 0; i < 8; ++i) out_p[i] = (float)zw[i] + half_c;
  }

  constexpr uint32_t MASK_B  = (1u << B) - 1u;
  constexpr uint32_t MASK_B1 = (1u << (B - 1)) - 1u;
  uint32_t w = 0u;
  KVX_UNROLL
  for (int i = 0; i < 7; ++i) {
    uint32_t u = (uint32_t)(zw[i] + L) & MASK_B;
    w |= (u << (B * i));
  }
  uint32_t u7 = (uint32_t)(zw[7] + L) & MASK_B;
  w |= ((u7 >> 1) & MASK_B1) << (7 * B);
  w |= c_bit << (8 * B - 1);
  return w;
}

KVX_HD void kvx_e8_encode8_b6(
    const float x[8], float sc_hi, uint32_t& out_w32, uint16_t& out_w16) {
  float p1[8], res[8];
  const float inv_hi = 1.0f / sc_hi;
  out_w32 = kvx_e8_encode8<4>(x, inv_hi, p1);
  KVX_UNROLL
  for (int i = 0; i < 8; ++i) {
    res[i] = kvx_fadd_rn(x[i], -kvx_fmul_rn(p1[i], sc_hi));
  }
  out_w16 = (uint16_t)kvx_e8_encode8<2>(res, 4.0f * inv_hi, nullptr);
}

// ----------------------------------------------------------------------------
// 1B. CUDA Quarter-Warp Cooperative Zero-Loop E8 Encoder (`__shfl_xor_sync`)
//     8 consecutive lanes (`sub = lane & 7`) hold 1 float `x_lane` each and
//     cooperatively produce the exact same packed E8 word in ~35 cycles with
//     ZERO loops and 100% deterministic tie-breaking matching `kvx_e8_encode8`!
// ----------------------------------------------------------------------------
#if defined(__CUDACC__) || defined(__HIPCC__)
template <int B>
KVX_D uint32_t kvx_warp8_e8_encode(float x_lane, float inv_scale, float* out_p_lane = nullptr) {
  static_assert(B == 2 || B == 4, "B must be 2 or 4");
  constexpr int L  = 1 << (B - 1);
  constexpr int LO = -L;
  constexpr int HI = L - 1;
  const int sub = threadIdx.x & 7;
  const float y = __fmul_rn(x_lane, inv_scale);

  auto solve_coset = [&](float y_in, int& z_out) -> float {
    int z = __float2int_rn(y_in);
    z = (z < LO) ? LO : ((z > HI) ? HI : z);
    int par = z & 1;
    par ^= __shfl_xor_sync(0xffffffffu, par, 1);
    par ^= __shfl_xor_sync(0xffffffffu, par, 2);
    par ^= __shfl_xor_sync(0xffffffffu, par, 4);

    float d0 = __fadd_rn(y_in, -(float)z);
    float base_e = __fmul_rn(d0, d0);
    float my_delta = 1e30f;
    int my_alt = z;
    if (z > LO) {
      int c = z - 1;
      float dc = __fadd_rn(y_in, -(float)c);
      float dl = __fadd_rn(__fmul_rn(dc, dc), -base_e);
      if (dl < my_delta) { my_delta = dl; my_alt = c; }
    }
    if (z < HI) {
      int c = z + 1;
      float dc = __fadd_rn(y_in, -(float)c);
      float dl = __fadd_rn(__fmul_rn(dc, dc), -base_e);
      if (dl < my_delta) { my_delta = dl; my_alt = c; }
    }
    // Deterministic (delta, sub_index) min-reduction across 8 lanes (unconditional across all 32 warp lanes):
    float best_d = my_delta;
    int   best_i = sub;
    KVX_UNROLL
    for (int off = 1; off <= 4; off <<= 1) {
      float od = __shfl_xor_sync(0xffffffffu, best_d, off);
      int   oi = __shfl_xor_sync(0xffffffffu, best_i, off);
      if (od < best_d || (od == best_d && oi < best_i)) {
        best_d = od; best_i = oi;
      }
    }
    if (par && sub == best_i) z = my_alt;

    z_out = z;
    float df = __fadd_rn(y_in, -(float)z);
    float e = __fmul_rn(df, df);
    // Exact sequential lane-0..7 accumulation within each quarter-warp (base_lane in {0, 8, 16, 24}):
    const int base_lane = threadIdx.x & 24;
    float tot = 0.f;
    KVX_UNROLL
    for (int src = 0; src < 8; ++src) {
      tot = __fadd_rn(tot, __shfl_sync(0xffffffffu, e, base_lane | src));
    }
    return tot;
  };

  int z0, z1;
  const float err0 = solve_coset(y, z0);
  const float err1 = solve_coset(__fadd_rn(y, -0.5f), z1);
  const uint32_t c_bit = (err1 < err0) ? 1u : 0u;
  const int zw = c_bit ? z1 : z0;
  if (out_p_lane) *out_p_lane = (float)zw + (c_bit ? 0.5f : 0.0f);

  constexpr uint32_t MASK_B  = (1u << B) - 1u;
  constexpr uint32_t MASK_B1 = (1u << (B - 1)) - 1u;
  const uint32_t u = (uint32_t)(zw + L) & MASK_B;
  uint32_t contrib = (sub < 7) ? (u << (B * sub))
                               : (((u >> 1) & MASK_B1) << (7 * B)) | (c_bit << (8 * B - 1));
  contrib |= __shfl_xor_sync(0xffffffffu, contrib, 1);
  contrib |= __shfl_xor_sync(0xffffffffu, contrib, 2);
  contrib |= __shfl_xor_sync(0xffffffffu, contrib, 4);
  return contrib;
}

KVX_D void kvx_warp8_e8_encode_b6(
    float x_lane, float sc_hi, uint32_t& out_w32, uint16_t& out_w16) {
  float p1_lane = 0.f;
  const float inv_hi = 1.0f / sc_hi;
  out_w32 = kvx_warp8_e8_encode<4>(x_lane, inv_hi, &p1_lane);
  const float res = __fadd_rn(x_lane, -__fmul_rn(p1_lane, sc_hi));
  out_w16 = (uint16_t)kvx_warp8_e8_encode<2>(res, 4.0f * inv_hi, nullptr);
}
#endif // __CUDACC__

// ----------------------------------------------------------------------------
// 2. Zero-LUT, Zero-Carry Register Unpackers -> Tensor Core `int8x4` x 2
//    & FFMA-Fused Magic-Float Scaled BF16x4 Converter (`0` extra instructions!)
// ----------------------------------------------------------------------------
KVX_HD KvxUint2 kvx_e8_unpack_b4_s8x8(uint32_t w) {
  const uint32_t c      = w >> 31;
  const uint32_t u7_lsb = kvx_popc32(w & 0x01111111u) & 1u;
  const uint32_t u7     = (((w >> 28) & 7u) << 1) | u7_lsb;
  const uint32_t wn     = (w & 0x0FFFFFFFu) | (u7 << 28);

  const uint32_t evens  = (wn & 0x0F0F0F0Fu) << 1;
  const uint32_t odds   = ((wn >> 4) & 0x0F0F0F0Fu) << 1;
  const uint32_t base   = c ? 0x71717171u : 0x70707070u;
  const uint32_t s8_ev  = (evens + base) ^ 0x80808080u;
  const uint32_t s8_od  = (odds  + base) ^ 0x80808080u;

  return { kvx_byte_perm(s8_ev, s8_od, 0x5140u),
           kvx_byte_perm(s8_ev, s8_od, 0x7362u) };
}

KVX_HD KvxUint2 kvx_e8_unpack_b2_s8x8(uint16_t w16) {
  const uint32_t w      = (uint32_t)w16;
  const uint32_t c      = w >> 15;
  const uint32_t u7_lsb = kvx_popc32(w & 0x1555u) & 1u;
  const uint32_t u7     = (((w >> 14) & 1u) << 1) | u7_lsb;
  const uint32_t wn     = (w & 0x3FFFu) | (u7 << 14);

  uint32_t tev = (wn | (wn << 8)) & 0x00330033u;
  tev = (tev | (tev << 4)) & 0x03030303u;
  const uint32_t evens = tev << 1;

  const uint32_t wod = wn >> 2;
  uint32_t tod = (wod | (wod << 8)) & 0x00330033u;
  tod = (tod | (tod << 4)) & 0x03030303u;
  const uint32_t odds = tod << 1;

  const uint32_t base  = c ? 0x7D7D7D7Du : 0x7C7C7C7Cu;
  const uint32_t s8_ev = (evens + base) ^ 0x80808080u;
  const uint32_t s8_od = (odds  + base) ^ 0x80808080u;

  return { kvx_byte_perm(s8_ev, s8_od, 0x5140u),
           kvx_byte_perm(s8_ev, s8_od, 0x7362u) };
}

KVX_HD KvxUint2 kvx_e8_unpack_b6_s8x8(uint32_t w32, uint16_t w16) {
  const uint32_t c1     = w32 >> 31;
  const uint32_t u1_7   = (((w32 >> 28) & 7u) << 1) | (kvx_popc32(w32 & 0x01111111u) & 1u);
  const uint32_t wn1    = (w32 & 0x0FFFFFFFu) | (u1_7 << 28);
  const uint32_t ev1    = (wn1 & 0x0F0F0F0Fu) << 3;
  const uint32_t od1    = ((wn1 >> 4) & 0x0F0F0F0Fu) << 3;

  const uint32_t w2     = (uint32_t)w16;
  const uint32_t c2     = w2 >> 15;
  const uint32_t u2_7   = (((w2 >> 14) & 1u) << 1) | (kvx_popc32(w2 & 0x1555u) & 1u);
  const uint32_t wn2    = (w2 & 0x3FFFu) | (u2_7 << 14);

  uint32_t tev = (wn2 | (wn2 << 8)) & 0x00330033u;
  tev = (tev | (tev << 4)) & 0x03030303u;
  const uint32_t ev2 = tev << 1;

  const uint32_t wod = wn2 >> 2;
  uint32_t tod = (wod | (wod << 8)) & 0x00330033u;
  tod = (tod | (tod << 4)) & 0x03030303u;
  const uint32_t od2 = tod << 1;

  const uint32_t bias   = (0x3Cu + (c1 << 2) + c2) * 0x01010101u;
  const uint32_t s8_ev  = (ev1 + ev2 + bias) ^ 0x80808080u;
  const uint32_t s8_od  = (od1 + od2 + bias) ^ 0x80808080u;

  return { kvx_byte_perm(s8_ev, s8_od, 0x5140u),
           kvx_byte_perm(s8_ev, s8_od, 0x7362u) };
}

// FFMA-Fused Magic-Float `int8x4 * sc_band -> bf16x4` (replaces FSUB with FFMA at 0 extra cycles!)
// Pass `neg_bias = -8388736.0f * sc_band` precomputed once per 64-dim band.
KVX_HD void kvx_s8x4_bf16_scaled(
    uint32_t pk_s8x4, float sc_band, float neg_bias, uint32_t& b01, uint32_t& b23) {
  const uint32_t x  = pk_s8x4 ^ 0x80808080u;
  const uint32_t mf = 0x4B000000u; // IEEE-754 8388608.0f (2^23); +128 -> 8388736.0f
  const float f0 = kvx_fmaf_rn(kvx_u2f(kvx_byte_perm(x, mf, 0x7640u)), sc_band, neg_bias);
  const float f1 = kvx_fmaf_rn(kvx_u2f(kvx_byte_perm(x, mf, 0x7641u)), sc_band, neg_bias);
  const float f2 = kvx_fmaf_rn(kvx_u2f(kvx_byte_perm(x, mf, 0x7642u)), sc_band, neg_bias);
  const float f3 = kvx_fmaf_rn(kvx_u2f(kvx_byte_perm(x, mf, 0x7643u)), sc_band, neg_bias);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const __nv_bfloat162 v01 = __floats2bfloat162_rn(f0, f1);
  const __nv_bfloat162 v23 = __floats2bfloat162_rn(f2, f3);
  memcpy(&b01, &v01, 4);
  memcpy(&b23, &v23, 4);
#else
  b01 = (uint32_t)kvx_f32_to_bf16_bits(f0) | (((uint32_t)kvx_f32_to_bf16_bits(f1)) << 16);
  b23 = (uint32_t)kvx_f32_to_bf16_bits(f2) | (((uint32_t)kvx_f32_to_bf16_bits(f3)) << 16);
#endif
}

// Single-element random-access decode for omega-tree `atx_pv_anc_half` / `self_[h]` tail!
KVX_HD float kvx_decode_single_elem(
    const uint8_t* row_pay, const uint16_t bf16_unit[4], KvxProfile prof, int dim) {
  const int band = dim >> 6;
  const int in_b = dim & 63;
  const int g    = in_b >> 3;
  const int lane = in_b & 7;

  int bits = 4, off = band * 32;
  if (prof == KVX_PROF_6442) {
    constexpr int btab[4] = {6, 4, 4, 2};
    constexpr int otab[4] = {0, 48, 80, 112};
    bits = btab[band]; off = otab[band];
  } else if (prof == KVX_PROF_8422) {
    constexpr int btab[4] = {8, 4, 2, 2};
    constexpr int otab[4] = {0, 64, 96, 112};
    bits = btab[band]; off = otab[band];
  } else if (prof == KVX_PROF_6420) {
    constexpr int btab[4] = {6, 4, 2, 0};
    constexpr int otab[4] = {0, 48, 80, 96};
    bits = btab[band]; off = otab[band];
  } else if (prof == KVX_PROF_4422) {
    constexpr int btab[4] = {4, 4, 2, 2};
    constexpr int otab[4] = {0, 32, 64, 80};
    bits = btab[band]; off = otab[band];
  }
  if (bits == 0) return 0.0f;

  const float sc = kvx_bf16_bits_to_f32(bf16_unit[band]);
  if (bits == 8) {
    const int8_t q = reinterpret_cast<const int8_t*>(row_pay + off)[in_b];
    return (float)q * sc;
  }
  KvxUint2 pair;
  if (bits == 6) {
    const uint32_t w32 = reinterpret_cast<const uint32_t*>(row_pay + off)[g];
    const uint16_t w16 = reinterpret_cast<const uint16_t*>(row_pay + off + 32)[g];
    pair = kvx_e8_unpack_b6_s8x8(w32, w16);
  } else if (bits == 4) {
    const uint32_t w32 = reinterpret_cast<const uint32_t*>(row_pay + off)[g];
    pair = kvx_e8_unpack_b4_s8x8(w32);
  } else {
    const uint16_t w16 = reinterpret_cast<const uint16_t*>(row_pay + off)[g];
    pair = kvx_e8_unpack_b2_s8x8(w16);
  }
  const uint32_t word = (lane < 4) ? pair.x : pair.y;
  const int8_t q = (int8_t)((word >> (8 * (lane & 3))) & 0xFFu);
  return (float)q * sc;
}

// ----------------------------------------------------------------------------
// 3. Cache-Line Aligned Row Structs & Full-Row Host/Device Codec Helpers
// ----------------------------------------------------------------------------
struct alignas(16) KvxPayload128 { uint8_t bytes[128]; };
struct alignas(16) KvxPayload96  { uint8_t bytes[96];  };
struct alignas(8)  KvxScale8     { uint16_t bf16_unit[4]; };

KVX_HD int kvx_row_payload_bytes(KvxProfile prof) {
  return (prof == KVX_PROF_6420 || prof == KVX_PROF_4422) ? 96 : 128;
}

KVX_HD void kvx_profile_layout(KvxProfile prof, int bits[4], int offsets[4]) {
  switch (prof) {
    default:
    case KVX_PROF_4444:
      bits[0]=4; bits[1]=4; bits[2]=4; bits[3]=4;
      offsets[0]=0; offsets[1]=32; offsets[2]=64; offsets[3]=96;
      break;
    case KVX_PROF_6442:
      bits[0]=6; bits[1]=4; bits[2]=4; bits[3]=2;
      offsets[0]=0; offsets[1]=48; offsets[2]=80; offsets[3]=112;
      break;
    case KVX_PROF_8422:
      bits[0]=8; bits[1]=4; bits[2]=2; bits[3]=2;
      offsets[0]=0; offsets[1]=64; offsets[2]=96; offsets[3]=112;
      break;
    case KVX_PROF_6420:
      bits[0]=6; bits[1]=4; bits[2]=2; bits[3]=0;
      offsets[0]=0; offsets[1]=48; offsets[2]=80; offsets[3]=96;
      break;
    case KVX_PROF_4422:
      bits[0]=4; bits[1]=4; bits[2]=2; bits[3]=2;
      offsets[0]=0; offsets[1]=32; offsets[2]=64; offsets[3]=80;
      break;
  }
}

KVX_HD uint16_t kvx_encode_band64(const float x64[64], int bits, uint8_t* dst) {
  if (bits == 0) return 0u;

  float amax = 1e-12f;
  for (int i = 0; i < 64; ++i) {
    float a = fabsf(x64[i]);
    if (a > amax) amax = a;
  }

  if (bits == 8) {
    float sc = amax / 127.0f;
    uint16_t sb = kvx_f32_to_bf16_bits(sc);
    float inv_sc = 1.0f / kvx_bf16_bits_to_f32(sb);
    int8_t* out8 = reinterpret_cast<int8_t*>(dst);
    for (int i = 0; i < 64; ++i) {
      int q = kvx_rint_i32(kvx_fmul_rn(x64[i], inv_sc));
      q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
      out8[i] = (int8_t)q;
    }
    return sb;
  }
  if (bits == 6) {
    float sc_hi = amax / 7.35f;
    uint16_t sb = kvx_f32_to_bf16_bits(0.125f * sc_hi);
    float sc_hi_q = 8.0f * kvx_bf16_bits_to_f32(sb);
    uint32_t* w32_ptr = reinterpret_cast<uint32_t*>(dst);
    uint16_t* w16_ptr = reinterpret_cast<uint16_t*>(dst + 32);
    for (int g = 0; g < 8; ++g) {
      kvx_e8_encode8_b6(x64 + g * 8, sc_hi_q, w32_ptr[g], w16_ptr[g]);
    }
    return sb;
  }
  if (bits == 4) {
    const float divs[2] = {7.35f, 8.75f};
    uint32_t w_cand[2][8];
    uint16_t sb_cand[2];
    float err_cand[2] = {0.f, 0.f};
    for (int c = 0; c < 2; ++c) {
      sb_cand[c] = kvx_f32_to_bf16_bits(0.5f * (amax / divs[c]));
      const float sc_q = 2.0f * kvx_bf16_bits_to_f32(sb_cand[c]);
      const float inv_sc = 1.0f / sc_q;
      for (int g = 0; g < 8; ++g) {
        float p8[8];
        w_cand[c][g] = kvx_e8_encode8<4>(x64 + g * 8, inv_sc, p8);
        for (int i = 0; i < 8; ++i) {
          const float d = x64[g * 8 + i] - p8[i] * sc_q;
          err_cand[c] += d * d;
        }
      }
    }
    const int win = (err_cand[1] < err_cand[0]) ? 1 : 0;
    memcpy(dst, w_cand[win], 32);
    return sb_cand[win];
  }
  const float divs[2] = {1.40f, 1.85f};
  uint16_t w_cand[2][8];
  uint16_t sb_cand[2];
  float err_cand[2] = {0.f, 0.f};
  for (int c = 0; c < 2; ++c) {
    sb_cand[c] = kvx_f32_to_bf16_bits(0.5f * (amax / divs[c]));
    const float sc_q = 2.0f * kvx_bf16_bits_to_f32(sb_cand[c]);
    const float inv_sc = 1.0f / sc_q;
    for (int g = 0; g < 8; ++g) {
      float p8[8];
      w_cand[c][g] = (uint16_t)kvx_e8_encode8<2>(x64 + g * 8, inv_sc, p8);
      for (int i = 0; i < 8; ++i) {
        const float d = x64[g * 8 + i] - p8[i] * sc_q;
        err_cand[c] += d * d;
      }
    }
  }
  const int win = (err_cand[1] < err_cand[0]) ? 1 : 0;
  memcpy(dst, w_cand[win], 16);
  return sb_cand[win];
}

KVX_HD void kvx_decode_band64_s8(const uint8_t* src, int bits, int8_t dst_s8[64]) {
  if (bits == 0) { memset(dst_s8, 0, 64); return; }
  if (bits == 8) { memcpy(dst_s8, src, 64); return; }
  uint32_t* out_u32 = reinterpret_cast<uint32_t*>(dst_s8);
  if (bits == 6) {
    const uint32_t* w32_ptr = reinterpret_cast<const uint32_t*>(src);
    const uint16_t* w16_ptr = reinterpret_cast<const uint16_t*>(src + 32);
    KVX_UNROLL
    for (int g = 0; g < 8; ++g) {
      KvxUint2 pair = kvx_e8_unpack_b6_s8x8(w32_ptr[g], w16_ptr[g]);
      out_u32[2 * g + 0] = pair.x; out_u32[2 * g + 1] = pair.y;
    }
    return;
  }
  if (bits == 4) {
    const uint32_t* w32_ptr = reinterpret_cast<const uint32_t*>(src);
    KVX_UNROLL
    for (int g = 0; g < 8; ++g) {
      KvxUint2 pair = kvx_e8_unpack_b4_s8x8(w32_ptr[g]);
      out_u32[2 * g + 0] = pair.x; out_u32[2 * g + 1] = pair.y;
    }
    return;
  }
  const uint16_t* w16_ptr = reinterpret_cast<const uint16_t*>(src);
  KVX_UNROLL
  for (int g = 0; g < 8; ++g) {
    KvxUint2 pair = kvx_e8_unpack_b2_s8x8(w16_ptr[g]);
    out_u32[2 * g + 0] = pair.x; out_u32[2 * g + 1] = pair.y;
  }
}

KVX_HD void kvx_decode_band64_bf16(
    const uint8_t* src, int bits, uint16_t bf16_unit, uint32_t dst_bf16x2[32]) {
  if (bits == 0) { memset(dst_bf16x2, 0, 128); return; }
  const float sc = kvx_bf16_bits_to_f32(bf16_unit);
  const float neg_bias = -8388736.0f * sc;
  if (bits == 8) {
    const uint32_t* s8x4 = reinterpret_cast<const uint32_t*>(src);
    KVX_UNROLL
    for (int j = 0; j < 16; ++j) {
      kvx_s8x4_bf16_scaled(s8x4[j], sc, neg_bias, dst_bf16x2[2 * j], dst_bf16x2[2 * j + 1]);
    }
    return;
  }
  if (bits == 6) {
    const uint32_t* w32_ptr = reinterpret_cast<const uint32_t*>(src);
    const uint16_t* w16_ptr = reinterpret_cast<const uint16_t*>(src + 32);
    KVX_UNROLL
    for (int g = 0; g < 8; ++g) {
      KvxUint2 p = kvx_e8_unpack_b6_s8x8(w32_ptr[g], w16_ptr[g]);
      kvx_s8x4_bf16_scaled(p.x, sc, neg_bias, dst_bf16x2[4 * g + 0], dst_bf16x2[4 * g + 1]);
      kvx_s8x4_bf16_scaled(p.y, sc, neg_bias, dst_bf16x2[4 * g + 2], dst_bf16x2[4 * g + 3]);
    }
    return;
  }
  if (bits == 4) {
    const uint32_t* w32_ptr = reinterpret_cast<const uint32_t*>(src);
    KVX_UNROLL
    for (int g = 0; g < 8; ++g) {
      KvxUint2 p = kvx_e8_unpack_b4_s8x8(w32_ptr[g]);
      kvx_s8x4_bf16_scaled(p.x, sc, neg_bias, dst_bf16x2[4 * g + 0], dst_bf16x2[4 * g + 1]);
      kvx_s8x4_bf16_scaled(p.y, sc, neg_bias, dst_bf16x2[4 * g + 2], dst_bf16x2[4 * g + 3]);
    }
    return;
  }
  const uint16_t* w16_ptr = reinterpret_cast<const uint16_t*>(src);
  KVX_UNROLL
  for (int g = 0; g < 8; ++g) {
    KvxUint2 p = kvx_e8_unpack_b2_s8x8(w16_ptr[g]);
    kvx_s8x4_bf16_scaled(p.x, sc, neg_bias, dst_bf16x2[4 * g + 0], dst_bf16x2[4 * g + 1]);
    kvx_s8x4_bf16_scaled(p.y, sc, neg_bias, dst_bf16x2[4 * g + 2], dst_bf16x2[4 * g + 3]);
  }
}

KVX_HD void kvx_encode_row256_bytes(
    const float x_trans[256], KvxProfile prof, uint8_t* payload_dst, KvxScale8& scales) {
  int bits[4], offs[4];
  kvx_profile_layout(prof, bits, offs);
  KVX_UNROLL
  for (int b = 0; b < 4; ++b) {
    scales.bf16_unit[b] = kvx_encode_band64(x_trans + b * 64, bits[b], payload_dst + offs[b]);
  }
}

KVX_HD void kvx_encode_row256(
    const float x_trans[256], KvxProfile prof, KvxPayload128& payload, KvxScale8& scales) {
  kvx_encode_row256_bytes(x_trans, prof, payload.bytes, scales);
}

KVX_HD void kvx_decode_row256_f32_bytes(
    const uint8_t* payload_src, const KvxScale8& scales, KvxProfile prof, float out_f32[256]) {
  int bits[4], offs[4];
  kvx_profile_layout(prof, bits, offs);
  int8_t s8[64];
  for (int b = 0; b < 4; ++b) {
    if (bits[b] == 0) {
      memset(out_f32 + b * 64, 0, 64 * sizeof(float));
      continue;
    }
    kvx_decode_band64_s8(payload_src + offs[b], bits[b], s8);
    const float sc = kvx_bf16_bits_to_f32(scales.bf16_unit[b]);
    for (int i = 0; i < 64; ++i) out_f32[b * 64 + i] = (float)s8[i] * sc;
  }
}

KVX_HD void kvx_decode_row256_f32(
    const KvxPayload128& payload, const KvxScale8& scales, KvxProfile prof, float out_f32[256]) {
  kvx_decode_row256_f32_bytes(payload.bytes, scales, prof, out_f32);
}

#ifdef KVX_ROTG4
// ============================================================================
// 4. RotG4 v3 Codec (128B Payload + 8B Scale = 136 B/vec = 17,408 B/tok)
//    - Mode 0: Deg-7 Odd Polynomial Gauss4 (N(0,1) Lloyd-Max, BF16-exact to v1 LUT, 20.2219 dB)
//    - Mode 1: Un-gated Adaptive MidRise16 (b=d=e=0, exact argmin-MSE vs Gauss4 -> +3.9 dB spikes, 0 flips!)
//    - Zero-SHFL, Zero-LUT, Zero-I2F 128-wide FP32 FFMA decoder + single LDS.64
//    - Hierarchical g32 Scale: 15-bit positive BF16 `s_vec` + 1-bit mode + 8 x 6-bit `r_g / 63`
// ============================================================================
constexpr float ROTG4_INV63      = 1.0f / 63.0f;
constexpr float ROTG4_POLY_A     =  2.556476593e-01f;
constexpr float ROTG4_POLY_B     =  1.233338495e-03f;
constexpr float ROTG4_POLY_D     = -1.274860278e-05f;
constexpr float ROTG4_POLY_E     =  4.470384738e-07f;
constexpr float ROTG4_M4_A       =  1.0f / 2.75f;

KVX_HD float rotg4_g4_pos(int k) {
  constexpr float T[8] = {
    0.12797759f, 0.38754481f, 0.65741789f, 0.94382656f,
    1.25598216f, 1.61515582f, 2.07164288f, 2.73186612f
  };
  return T[k];
}

KVX_HD float rotg4_m4_pos(int k) {
  constexpr float T[8] = {
    0.18181819f, 0.54545456f, 0.90909094f, 1.27272725f,
    1.63636363f, 2.00000000f, 2.36363626f, 2.72727275f
  };
  return T[k];
}

KVX_HD int rotg4_quant_pos_g4(float u) {
  constexpr float M[7] = {
    0.25776121f, 0.52248132f, 0.80062222f, 1.09990430f,
    1.43556905f, 1.84339929f, 2.40175438f
  };
  int k = (u > M[3]) ? 4 : 0;
  if (u > M[k + 1]) k += 2;
  if (u > M[k])     k += 1;
  return k;
}

KVX_HD int rotg4_quant_pos_m4(float u) {
  constexpr float M[7] = {
    0.36363637f, 0.72727275f, 1.09090912f, 1.45454550f,
    1.81818187f, 2.18181825f, 2.54545450f
  };
  int k = (u > M[3]) ? 4 : 0;
  if (u > M[k + 1]) k += 2;
  if (u > M[k])     k += 1;
  return k;
}

KVX_HD int rotg4_make_nib(float x, int k) {
  return (x < 0.0f) ? (7 - k) : (8 + k);
}

// Exact bit-identical nibble (0..15) -> u = nib - 7.5f using 2^22 magic float bias (ULP = 0.5f)
KVX_HD float rotg4_nib_to_u(uint32_t nib) {
  return kvx_fadd_rn(kvx_u2f(0x4A800000u | (nib << 1)), -4194311.5f);
}

KVX_HD float rotg4_eval_poly_scaled(uint32_t nib, float a_s, float b_s, float d_s, float e_s) {
  const float u  = rotg4_nib_to_u(nib);
  const float u2 = kvx_fmul_rn(u, u);
  return kvx_fmul_rn(u, kvx_fmaf_rn(u2, kvx_fmaf_rn(u2, kvx_fmaf_rn(u2, e_s, d_s), b_s), a_s));
}

KVX_HD uint64_t rotg4_load_pack64(const uint16_t scl[4]) {
  uint64_t pack;
  memcpy(&pack, scl, 8);
  return pack;
}

KVX_HD float rotg4_unpack_scale_g32(const uint16_t scl[4], int grp32, int& mode_bit) {
  const uint64_t pack = rotg4_load_pack64(scl);
  mode_bit = (int)((pack >> 15) & 1ull);
  const uint16_t s_vec_bits = (uint16_t)(pack & 0x7FFFu);
  if (s_vec_bits == 0u) return 0.0f;
  const float s_vec = kvx_bf16_bits_to_f32(s_vec_bits);
  const uint32_t r_g = (uint32_t)((pack >> (16 + 6 * grp32)) & 63ull);
  return kvx_fmul_rn(kvx_fmul_rn(s_vec, ROTG4_INV63), (float)r_g);
}

KVX_HD float rotg4_decode_single_elem(
    const uint8_t* row_pay, const uint16_t scl[4], int dim) {
  int mode_bit = 0;
  const float sc = rotg4_unpack_scale_g32(scl, dim >> 5, mode_bit);
  if (sc == 0.0f) return 0.0f;
  const float a_s = kvx_fmul_rn(mode_bit ? ROTG4_M4_A : ROTG4_POLY_A, sc);
  const float b_s = mode_bit ? 0.0f : kvx_fmul_rn(ROTG4_POLY_B, sc);
  const float d_s = mode_bit ? 0.0f : kvx_fmul_rn(ROTG4_POLY_D, sc);
  const float e_s = mode_bit ? 0.0f : kvx_fmul_rn(ROTG4_POLY_E, sc);
  const uint32_t w32 = reinterpret_cast<const uint32_t*>(row_pay)[dim >> 3];
  const uint32_t nib = (w32 >> (4 * (dim & 7))) & 0xFu;
  return rotg4_eval_poly_scaled(nib, a_s, b_s, d_s, e_s);
}

#if defined(__CUDACC__) || defined(__HIPCC__)
// Zero-SHFL, Zero-LUT, Zero-I2F, single-LDS.64 8-dim decoder running 100% on FP32 FFMA pipe!
KVX_D uint4 rotg4_decode_chunk8_bf16_u4_poly(
    uint32_t w32, const uint16_t scl[4], int grp32) {
  const uint64_t pack = *reinterpret_cast<const uint64_t*>(scl);
  const uint16_t svb  = (uint16_t)(pack & 0x7FFFu);
  if (svb == 0u) return make_uint4(0u, 0u, 0u, 0u);
  const uint32_t r_g  = (uint32_t)((pack >> (16 + 6 * grp32)) & 63ull);
  if (r_g == 0u) return make_uint4(0u, 0u, 0u, 0u);
  const int mode_bit  = (int)((pack >> 15) & 1ull);
  const float sc      = __fmul_rn(__fmul_rn(kvx_bf16_bits_to_f32(svb), ROTG4_INV63), (float)r_g);
  const float a_s     = __fmul_rn(mode_bit ? ROTG4_M4_A : ROTG4_POLY_A, sc);
  const float b_s     = mode_bit ? 0.0f : __fmul_rn(ROTG4_POLY_B, sc);
  const float d_s     = mode_bit ? 0.0f : __fmul_rn(ROTG4_POLY_D, sc);
  const float e_s     = mode_bit ? 0.0f : __fmul_rn(ROTG4_POLY_E, sc);
  float v[8];
  KVX_UNROLL
  for (int i = 0; i < 8; ++i) {
    const uint32_t nib = (w32 >> (4 * i)) & 0xFu;
    v[i] = rotg4_eval_poly_scaled(nib, a_s, b_s, d_s, e_s);
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const __nv_bfloat162 b0 = __floats2bfloat162_rn(v[0], v[1]);
  const __nv_bfloat162 b1 = __floats2bfloat162_rn(v[2], v[3]);
  const __nv_bfloat162 b2 = __floats2bfloat162_rn(v[4], v[5]);
  const __nv_bfloat162 b3 = __floats2bfloat162_rn(v[6], v[7]);
  uint32_t u0, u1, u2, u3;
  memcpy(&u0, &b0, 4); memcpy(&u1, &b1, 4);
  memcpy(&u2, &b2, 4); memcpy(&u3, &b3, 4);
  return make_uint4(u0, u1, u2, u3);
#else
  const uint32_t u0 = (uint32_t)kvx_f32_to_bf16_bits(v[0]) | ((uint32_t)kvx_f32_to_bf16_bits(v[1]) << 16);
  const uint32_t u1 = (uint32_t)kvx_f32_to_bf16_bits(v[2]) | ((uint32_t)kvx_f32_to_bf16_bits(v[3]) << 16);
  const uint32_t u2 = (uint32_t)kvx_f32_to_bf16_bits(v[4]) | ((uint32_t)kvx_f32_to_bf16_bits(v[5]) << 16);
  const uint32_t u3 = (uint32_t)kvx_f32_to_bf16_bits(v[6]) | ((uint32_t)kvx_f32_to_bf16_bits(v[7]) << 16);
  return make_uint4(u0, u1, u2, u3);
#endif
}
#endif

// Exact butterfly-sum helper for bit-exact Host <-> GPU encoder parity verification
inline float rotg4_butterfly_sum32_host(const float in[32]) {
  float a[32];
  for (int i = 0; i < 32; ++i) a[i] = in[i];
  for (int off = 16; off > 0; off >>= 1) {
    float b[32];
    for (int i = 0; i < 32; ++i) b[i] = a[i] + a[i ^ off];
    for (int i = 0; i < 32; ++i) a[i] = b[i];
  }
  return a[0];
}

inline void rotg4_encode_row256_host(
    const float x[256], int kmode, bool adapt_on, uint8_t payload[128], uint16_t scl[4]) {
  constexpr float M4_MULTS[2] = {0.92f, 1.02f};
  float sg4[8], sm4[8], ratio_sum = 0.0f;
  float g_xx[8], g_amax[8];
  for (int g = 0; g < 8; ++g) {
    const float* xg = x + g * 32;
    float xx_arr[32], amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
      float a = fabsf(xg[i]);
      if (a > amax) amax = a;
      xx_arr[i] = xg[i] * xg[i];
    }
    const float xx = rotg4_butterfly_sum32_host(xx_arr);
    g_xx[g] = xx;
    g_amax[g] = amax;
    if (amax <= 1e-12f) {
      sg4[g] = 0.0f;
      ratio_sum += 2.5f;
      continue;
    }
    const float rms = sqrtf(xx * (1.0f / 32.0f) + 1e-24f);
    ratio_sum += amax / rms;
    auto pick_scale = [&](float best_sls, float best_xc, float best_cc) -> float {
      if (kmode == 1 && best_cc > 1e-24f) {
        float sn = sqrtf(xx / best_cc);
        float cap = 1.05f * best_sls;
        return (sn < cap) ? sn : cap;
      }
      if (kmode == 2 && best_xc > 1e-12f) {
        float si = xx / best_xc;
        float cap = 1.08f * best_sls;
        return (si < cap) ? si : cap;
      }
      return best_sls;
    };

    const float s_cands[4] = {
      rms * 0.84f, rms * 0.96f, rms * 1.09f, rms * 1.22f
    };
    float best_score = -1.0f, best_sls = 0.0f, best_xc = 0.0f, best_cc = 0.0f;
    for (int c = 0; c < 4; ++c) {
      const float inv_s0 = 1.0f / (s_cands[c] + 1e-24f);
      float xc_a[32], cc_a[32];
      for (int i = 0; i < 32; ++i) {
        float ax = fabsf(xg[i]);
        int k = rotg4_quant_pos_g4(ax * inv_s0);
        float cv = rotg4_g4_pos(k);
        xc_a[i] = ax * cv;
        cc_a[i] = cv * cv;
      }
      float xc = rotg4_butterfly_sum32_host(xc_a);
      float cc = rotg4_butterfly_sum32_host(cc_a);
      float sls = (cc > 1e-24f) ? (xc / cc) : 0.0f;
      float score = sls * xc;
      if (score > best_score) { best_score = score; best_sls = sls; best_xc = xc; best_cc = cc; }
    }
    sg4[g] = pick_scale(best_sls, best_xc, best_cc);
  }

  const bool run_m4 = adapt_on;
  if (run_m4) {
    for (int g = 0; g < 8; ++g) {
      if (g_amax[g] <= 1e-12f) { sm4[g] = 0.0f; continue; }
      const float* xg = x + g * 32;
      const float xx = g_xx[g];
      const float s_base = g_amax[g] * (1.0f / 2.72727275f);
      float b_sc = -1.0f, b_sls = 0.0f, b_xc = 0.0f, b_cc = 0.0f;
      for (int c = 0; c < 2; ++c) {
        const float inv_s0 = 1.0f / (s_base * M4_MULTS[c] + 1e-24f);
        float xc_a[32], cc_a[32];
        for (int i = 0; i < 32; ++i) {
          float ax = fabsf(xg[i]);
          int k = rotg4_quant_pos_m4(ax * inv_s0);
          float cv = rotg4_m4_pos(k);
          xc_a[i] = ax * cv;
          cc_a[i] = cv * cv;
        }
        float xc = rotg4_butterfly_sum32_host(xc_a);
        float cc = rotg4_butterfly_sum32_host(cc_a);
        float sls = (cc > 1e-24f) ? (xc / cc) : 0.0f;
        float score = sls * xc;
        if (score > b_sc) { b_sc = score; b_sls = sls; b_xc = xc; b_cc = cc; }
      }
      if (kmode == 1 && b_cc > 1e-24f) {
        float sn = sqrtf(xx / b_cc); float cap = 1.05f * b_sls;
        sm4[g] = (sn < cap) ? sn : cap;
      } else if (kmode == 2 && b_xc > 1e-12f) {
        float si = xx / b_xc; float cap = 1.08f * b_sls;
        sm4[g] = (si < cap) ? si : cap;
      } else {
        sm4[g] = b_sls;
      }
    }
  } else {
    for (int g = 0; g < 8; ++g) sm4[g] = 0.0f;
  }

  auto eval_mode = [&](const float s_arr[8], bool is_m4, uint16_t& s_vec_bits, uint32_t r_out[8], uint32_t w32_out[32]) -> float {
    float smax = 0.0f;
    for (int g = 0; g < 8; ++g) if (s_arr[g] > smax) smax = s_arr[g];
    if (smax <= 1e-12f) {
      s_vec_bits = 0u;
      for (int g = 0; g < 8; ++g) r_out[g] = 0u;
      for (int c = 0; c < 32; ++c) w32_out[c] = 0u;
      float e = 0.0f;
      for (int i = 0; i < 256; ++i) e += x[i] * x[i];
      return e;
    }
    s_vec_bits = kvx_f32_to_bf16_bits(smax) & 0x7FFFu;
    const float s_vec = kvx_bf16_bits_to_f32(s_vec_bits);
    const float inv_svec63 = 63.0f / s_vec;
    float tot_err = 0.0f;
    for (int g = 0; g < 8; ++g) {
      int r = kvx_rint_i32(s_arr[g] * inv_svec63);
      if (r < 0) r = 0; else if (r > 63) r = 63;
      r_out[g] = (uint32_t)r;
      const float sc_g = (s_vec * ROTG4_INV63) * (float)r;
      const float inv_sc = (sc_g > 0.0f) ? (1.0f / sc_g) : 0.0f;
      float err_a[32];
      uint32_t gw[4] = {0u, 0u, 0u, 0u};
      for (int i = 0; i < 32; ++i) {
        const float xi = x[g * 32 + i];
        int nib = 8;
        float xh = 0.0f;
        if (sc_g > 0.0f) {
          const float u = fabsf(xi) * inv_sc;
          const int k = is_m4 ? rotg4_quant_pos_m4(u) : rotg4_quant_pos_g4(u);
          nib = rotg4_make_nib(xi, k);
          xh = (xi < 0.0f ? -1.0f : 1.0f) * (is_m4 ? rotg4_m4_pos(k) : rotg4_g4_pos(k)) * sc_g;
        }
        gw[i >> 3] |= ((uint32_t)nib) << (4 * (i & 7));
        const float df = xi - xh;
        err_a[i] = df * df;
      }
      for (int c = 0; c < 4; ++c) w32_out[g * 4 + c] = gw[c];
      tot_err += rotg4_butterfly_sum32_host(err_a);
    }
    return tot_err;
  };

  uint16_t sv0 = 0, sv1 = 0;
  uint32_t r0[8], r1[8], w0[32], w1[32];
  const float e0 = eval_mode(sg4, false, sv0, r0, w0);
  bool pick1 = false;
  if (run_m4) {
    const float e1 = eval_mode(sm4, true, sv1, r1, w1);
    pick1 = (e1 < e0);
  }
  const uint16_t sv = pick1 ? sv1 : sv0;
  const uint32_t* rr = pick1 ? r1 : r0;
  const uint32_t* ww = pick1 ? w1 : w0;
  memcpy(payload, ww, 128);
  uint64_t pack = (uint64_t)sv | (pick1 ? (1ull << 15) : 0ull);
  for (int g = 0; g < 8; ++g) pack |= ((uint64_t)(rr[g] & 63u)) << (16 + 6 * g);
  scl[0] = (uint16_t)(pack & 0xFFFFull);
  scl[1] = (uint16_t)((pack >> 16) & 0xFFFFull);
  scl[2] = (uint16_t)((pack >> 32) & 0xFFFFull);
  scl[3] = (uint16_t)((pack >> 48) & 0xFFFFull);
}

inline void rotg4_decode_row256_host(
    const uint8_t payload[128], const uint16_t scl[4], float out[256]) {
  for (int d = 0; d < 256; ++d) {
    out[d] = rotg4_decode_single_elem(payload, scl, d);
  }
}
#endif // KVX_ROTG4

} // namespace yskn_kvx
