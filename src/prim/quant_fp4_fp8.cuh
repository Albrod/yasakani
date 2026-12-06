// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
#pragma once

#include "bf16_math.cuh"

#include <cmath>
#include <cstdint>
#include <cstring>

#if YSKN_PRIM_HAS_CUDA_TYPES
#  if defined(__has_include)
#    if __has_include(<cuda_fp8.h>)
#      include <cuda_fp8.h>
#      define YSKN_PRIM_HAS_CUDA_FP8_H 1
#    else
#      define YSKN_PRIM_HAS_CUDA_FP8_H 0
#    endif
#    if __has_include(<cuda_fp4.h>)
#      include <cuda_fp4.h>
#      define YSKN_PRIM_HAS_CUDA_FP4_H 1
#    else
#      define YSKN_PRIM_HAS_CUDA_FP4_H 0
#    endif
#  else
#    include <cuda_fp8.h>
#    define YSKN_PRIM_HAS_CUDA_FP8_H 1
#    define YSKN_PRIM_HAS_CUDA_FP4_H 0
#  endif
#else
#  define YSKN_PRIM_HAS_CUDA_FP8_H 0
#  define YSKN_PRIM_HAS_CUDA_FP4_H 0
#endif

#if !defined(__HIP_PLATFORM_AMD__) && !defined(YSKN_HIP) && \
    !defined(YSKN_FORCE_SM70_PATH) && !defined(YSKN_FORCE_AMD_SIM_PATH) && \
    defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
#  define YSKN_PRIM_HAS_SM89 1
#else
#  define YSKN_PRIM_HAS_SM89 0
#endif

#if !defined(__HIP_PLATFORM_AMD__) && !defined(YSKN_HIP) && \
    !defined(YSKN_FORCE_SM70_PATH) && !defined(YSKN_FORCE_AMD_SIM_PATH) && \
    defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
#  define YSKN_PRIM_HAS_SM120 1
#else
#  define YSKN_PRIM_HAS_SM120 0
#endif

namespace yskn::prim {

// ============================================================================
// 1. OCP NVFP4 E2M1 (4-bit floating point: +/-{0, 0.5, 1, 1.5, 2, 3, 4, 6})
// ============================================================================

YSKN_PRIM_HD float e2m1_to_f32(uint32_t nib) noexcept {
  const uint32_t n = nib & 7u;
  const uint32_t bits = (n < 2u) ? (n ? 0x3F000000u : 0u) : ((n << 22) + 0x3F000000u);
  return bits_to_f32(bits | ((nib & 8u) << 28));
}

YSKN_PRIM_HD uint16_t e2m1_to_f16_bits(uint32_t nib) noexcept {
  const uint32_t n = nib & 7u;
  const uint32_t mag = (n < 2u) ? (n ? 0x3800u : 0u) : ((n << 9) + 0x3800u);
  return static_cast<uint16_t>(mag | ((nib & 8u) << 12));
}

/// Bit-exact float32 -> E2M1 (4-bit) with round-to-nearest-even and saturation to +/-6.0.
YSKN_PRIM_HD uint8_t f32_to_e2m1_rn(float f) noexcept {
  const uint32_t u = f32_to_bits(f);
  const uint8_t sign = static_cast<uint8_t>((u >> 28) & 8u);
  const uint32_t abs_u = u & 0x7FFFFFFFu;
  if (abs_u > 0x7F800000u) return static_cast<uint8_t>(sign | 7u);
  const float a = (f < 0.0f) ? -f : f;
  uint8_t code = 0u;
  if (a <= 0.25f)      code = 0u;  // 0.0 (tie 0.25 -> even 0)
  else if (a < 0.75f)  code = 1u;  // 0.5
  else if (a <= 1.25f) code = 2u;  // 1.0 (ties 0.75, 1.25 -> even 2)
  else if (a < 1.75f)  code = 3u;  // 1.5
  else if (a <= 2.5f)  code = 4u;  // 2.0 (ties 1.75, 2.5 -> even 4)
  else if (a < 3.5f)   code = 5u;  // 3.0
  else if (a <= 5.0f)  code = 6u;  // 4.0 (ties 3.5, 5.0 -> even 6)
  else                 code = 7u;  // 6.0
  return static_cast<uint8_t>(sign | code);
}

YSKN_PRIM_HD uint8_t f32x2_to_e2m1x2_rn(float lo, float hi) noexcept {
#if YSKN_PRIM_HAS_SM120
  unsigned short storage = 0;
  asm("{ .reg .b8 q;                                 \n"
      "  cvt.rn.satfinite.e2m1x2.f32 q, %2, %1;      \n"
      "  mov.b16 %0, {q, 0};                        }\n"
      : "=h"(storage)
      : "f"(lo), "f"(hi));
  return static_cast<uint8_t>(storage & 0xFFu);
#else
  const uint8_t q0 = f32_to_e2m1_rn(lo);
  const uint8_t q1 = f32_to_e2m1_rn(hi);
  return static_cast<uint8_t>((q1 << 4) | (q0 & 0x0Fu));
#endif
}

#if YSKN_PRIM_HAS_CUDA_TYPES
YSKN_PRIM_HD float2 e2m1x2_to_f32x2(uint8_t byte) noexcept {
  return make_float2(e2m1_to_f32(byte), e2m1_to_f32(static_cast<uint32_t>(byte) >> 4));
}

#if defined(__CUDACC__) || defined(__HIPCC__)
YSKN_PRIM_D __half2 e2m1x2_to_h2(uint32_t byte) noexcept {
#if YSKN_PRIM_HAS_SM120
  uint32_t h2u = 0u;
  const unsigned short tmp = static_cast<unsigned short>(byte & 0xFFu);
  asm("{ .reg .b8 b0, bz;                \n"
      "  mov.b16 {b0, bz}, %1;           \n"
      "  cvt.rn.f16x2.e2m1x2 %0, b0;    }\n"
      : "=r"(h2u)
      : "h"(tmp));
  __half2 h2;
  std::memcpy(&h2, &h2u, sizeof(uint32_t));
  return h2;
#else
  return __halves2half2(__ushort_as_half(e2m1_to_f16_bits(byte)),
                        __ushort_as_half(e2m1_to_f16_bits(byte >> 4)));
#endif
}

/// Dot product of 16 NVFP4 weights (uint2 = 8 bytes) with 16 FP16 activations (8 x __half2).
/// On sm_120a: emits `cvt.rn.f16x2.e2m1x2` + `hfma2`. On sm_70/86/89/HIP: bit-exact software decode + `hfma2`.
YSKN_PRIM_D float fp4_dot16_h2(uint2 w64, const __half2* x8) noexcept {
#if YSKN_PRIM_HAS_SM120
  uint32_t h0, h1, h2, h3, h4, h5, h6, h7;
  asm("{ .reg .b8 b0, b1, b2, b3;         \n"
      "  mov.b32 {b0, b1, b2, b3}, %4;    \n"
      "  cvt.rn.f16x2.e2m1x2 %0, b0;      \n"
      "  cvt.rn.f16x2.e2m1x2 %1, b1;      \n"
      "  cvt.rn.f16x2.e2m1x2 %2, b2;      \n"
      "  cvt.rn.f16x2.e2m1x2 %3, b3;     }\n"
      : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3)
      : "r"(w64.x));
  asm("{ .reg .b8 b0, b1, b2, b3;         \n"
      "  mov.b32 {b0, b1, b2, b3}, %4;    \n"
      "  cvt.rn.f16x2.e2m1x2 %0, b0;      \n"
      "  cvt.rn.f16x2.e2m1x2 %1, b1;      \n"
      "  cvt.rn.f16x2.e2m1x2 %2, b2;      \n"
      "  cvt.rn.f16x2.e2m1x2 %3, b3;     }\n"
      : "=r"(h4), "=r"(h5), "=r"(h6), "=r"(h7)
      : "r"(w64.y));
  __half2 w0, w1, w2, w3, w4, w5, w6, w7;
  std::memcpy(&w0, &h0, 4); std::memcpy(&w1, &h1, 4);
  std::memcpy(&w2, &h2, 4); std::memcpy(&w3, &h3, 4);
  std::memcpy(&w4, &h4, 4); std::memcpy(&w5, &h5, 4);
  std::memcpy(&w6, &h6, 4); std::memcpy(&w7, &h7, 4);
  __half2 a0 = __hmul2(w0, x8[0]);
  __half2 a1 = __hmul2(w1, x8[1]);
  a0 = __hfma2(w2, x8[2], a0);
  a1 = __hfma2(w3, x8[3], a1);
  a0 = __hfma2(w4, x8[4], a0);
  a1 = __hfma2(w5, x8[5], a1);
  a0 = __hfma2(w6, x8[6], a0);
  a1 = __hfma2(w7, x8[7], a1);
  const __half2 s = __hadd2(a0, a1);
  return __half2float(s.x) + __half2float(s.y);
#else
  __half2 a0 = __hmul2(e2m1x2_to_h2(w64.x),       x8[0]);
  __half2 a1 = __hmul2(e2m1x2_to_h2(w64.x >> 8),  x8[1]);
  a0 = __hfma2(e2m1x2_to_h2(w64.x >> 16), x8[2], a0);
  a1 = __hfma2(e2m1x2_to_h2(w64.x >> 24), x8[3], a1);
  a0 = __hfma2(e2m1x2_to_h2(w64.y),       x8[4], a0);
  a1 = __hfma2(e2m1x2_to_h2(w64.y >> 8),  x8[5], a1);
  a0 = __hfma2(e2m1x2_to_h2(w64.y >> 16), x8[6], a0);
  a1 = __hfma2(e2m1x2_to_h2(w64.y >> 24), x8[7], a1);
  const __half2 s = __hadd2(a0, a1);
  return __half2float(s.x) + __half2float(s.y);
#endif
}
#endif
#endif  // YSKN_PRIM_HAS_CUDA_TYPES

// ============================================================================
// 2. OCP FP8 E4M3FN (NVFP4 g=16 scales & MXFP8 data)
// ============================================================================

/// Portable bit-exact OCP FP8 E4M3FN -> FP32 (handles normals, subnormals, signed zero, and NaN 0x7F/0xFF).
YSKN_PRIM_HD float e4m3_to_f32_sw(uint8_t b) noexcept {
  const uint32_t s = (static_cast<uint32_t>(b) >> 7) & 1u;
  const uint32_t e = (static_cast<uint32_t>(b) >> 3) & 15u;
  const uint32_t m = static_cast<uint32_t>(b) & 7u;
  if (e == 15u && m == 7u) return bits_to_f32((s << 31) | 0x7FC00000u);  // NaN
  if (e == 0u) {
    const float v = static_cast<float>(m) * (1.0f / 512.0f);
    return s ? -v : v;
  }
  return bits_to_f32((s << 31) | ((e + 120u) << 23) | (m << 20));
}

/// Fast non-NaN E4M3FN -> FP32 (matches `k_e4m3v` / `q4_e4m3_f32` in 2 ops; 0x7F/0xFF map to +/-480).
YSKN_PRIM_HD float e4m3_to_f32_fast(uint8_t b) noexcept {
  const uint32_t u = ((static_cast<uint32_t>(b) & 0x7Fu) << 20) | ((static_cast<uint32_t>(b) & 0x80u) << 24);
  return fmul_rn(bits_to_f32(u), bits_to_f32(0x7B800000u));
}

YSKN_PRIM_HD float e4m3_to_f32(uint8_t b) noexcept {
#if YSKN_PRIM_HAS_SM89 && YSKN_PRIM_HAS_CUDA_FP8_H
  __nv_fp8_e4m3 v;
  v.__x = b;
  return static_cast<float>(v);
#else
  return e4m3_to_f32_sw(b);
#endif
}

/// Bit-exact RNE saturate FP32 -> OCP FP8 E4M3FN (matches `__nv_fp8_e4m3` with `__NV_SATFINITE`).
YSKN_PRIM_HD uint8_t f32_to_e4m3_rn(float x) noexcept {
#if YSKN_PRIM_HAS_SM89 && YSKN_PRIM_HAS_CUDA_FP8_H
  const __nv_fp8_e4m3 q8(x);
  return q8.__x;
#else
  const uint32_t u = f32_to_bits(x);
  const uint8_t sign = static_cast<uint8_t>((u >> 24) & 0x80u);
  const uint32_t abs_u = u & 0x7FFFFFFFu;
  if (abs_u > 0x7F800000u) return static_cast<uint8_t>(sign | 0x7Fu);  // NaN
  if (abs_u >= 0x43E00000u) return static_cast<uint8_t>(sign | 0x7Eu); // >= 448.0f -> saturate
  if (abs_u >= 0x3C800000u) {
    // Normal E4M3FN (|x| >= 2^-6): exp bias 127 -> 7 (subtract 120)
    const uint32_t e4 = (abs_u >> 23) - 120u;
    const uint32_t mant = abs_u & 0x7FFFFFu;
    const uint32_t val = (e4 << 23) | mant;
    const uint32_t rb = 0x7FFFFu + ((val >> 20) & 1u);
    uint32_t r = (val + rb) >> 20;
    if (r > 0x7Eu) r = 0x7Eu;
    return static_cast<uint8_t>(sign | r);
  }
  if (abs_u < 0x3A800000u) return sign;  // < 2^-10 -> rounds to +/-0
  const uint32_t m = static_cast<uint32_t>(f32_to_i32_rn(fabsf(x) * 512.0f));
  return static_cast<uint8_t>(sign | m);
#endif
}

#if YSKN_PRIM_HAS_CUDA_TYPES
YSKN_PRIM_HD float2 e4m3x2_to_f32x2(uint16_t s16) noexcept {
#if YSKN_PRIM_HAS_SM120
  uint32_t h2u = 0u;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2u) : "h"(s16));
  __half2 h2;
  std::memcpy(&h2, &h2u, sizeof(uint32_t));
  return __half22float2(h2);
#elif YSKN_PRIM_HAS_SM89 && YSKN_PRIM_HAS_CUDA_FP8_H
  return __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(s16, __NV_E4M3)));
#else
  return make_float2(e4m3_to_f32_sw(static_cast<uint8_t>(s16 & 0xFFu)),
                     e4m3_to_f32_sw(static_cast<uint8_t>(s16 >> 8)));
#endif
}
#endif

// ============================================================================
// 3. OCP MXFP8 UE8M0 Shared Exponent Block Scale (g=32)
// ============================================================================

/// Decode UE8M0 byte `e` -> `2^(e - 127)` (0 -> 2^-127, 255 -> NaN).
YSKN_PRIM_HD float ue8m0_to_f32(uint8_t e) noexcept {
  if (e == 0xFFu) return bits_to_f32(0x7FC00000u);
  return bits_to_f32(e ? (static_cast<uint32_t>(e) << 23) : 0x00400000u);
}

/// Fast table-free UE8M0 decode (matches `k_exp2v`, treats 0..254 as exact powers of two).
YSKN_PRIM_HD float ue8m0_to_f32_fast(uint8_t e) noexcept {
  return bits_to_f32(e ? (static_cast<uint32_t>(e) << 23) : 0x00400000u);
}

/// Exact reciprocal `2^(127 - e)` for finite `e in [1, 254]`.
YSKN_PRIM_HD float ue8m0_inv_to_f32(uint8_t e) noexcept {
  if (e == 0u) return bits_to_f32(0x7F000000u);  // 2^127
  if (e >= 254u) return bits_to_f32(0x00800000u); // 2^-126 (clamp to smallest normal)
  return bits_to_f32(static_cast<uint32_t>(254u - e) << 23);
}

/// Compute smallest UE8M0 exponent `e in [0, 254]` such that `2^(e - 127) >= amax / max_representable`.
YSKN_PRIM_HD uint8_t f32_to_ue8m0_ceil(float amax, float max_representable = 448.0f) noexcept {
  if (!(amax > 0.0f)) return 0u;
  const float req = amax / max_representable;
  const uint32_t u = f32_to_bits(req);
  if ((u & 0x7FFFFFFFu) >= 0x7F000000u) return 254u;
  uint32_t exp = (u >> 23) & 0xFFu;
  const uint32_t mant = u & 0x7FFFFFu;
  if (exp == 0u) return 0u;
  if (mant != 0u && exp < 254u) ++exp;
  return static_cast<uint8_t>(exp > 254u ? 254u : exp);
}

// ============================================================================
// 4. Symmetric INT8 Dynamic Quantization (`A8`: g=32 / g=64 / per-row) & dp4a
// ============================================================================

YSKN_PRIM_HD int8_t quant_s8_sym(float x, float inv_scale) noexcept {
  int32_t q = f32_to_i32_rn(fmul_rn(x, inv_scale));
  q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
  return static_cast<int8_t>(q);
}

#if defined(__CUDACC__) || defined(__HIPCC__)

/// Portable signed int8x4 dot-product-accumulate (`__dp4a` on CUDA, `v_dot4` on AMD RDNA3/4 & CDNA).
YSKN_PRIM_D int dp4a_s8(int a, int b, int c) noexcept {
#if defined(__HIP_PLATFORM_AMD__) || defined(YSKN_HIP)
#  if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
      defined(__gfx1150__) || defined(__gfx1151__) || \
      defined(__gfx1200__) || defined(__gfx1201__)
  return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#  elif defined(__gfx906__) || defined(__gfx908__) || defined(__gfx90a__) || defined(__gfx942__)
  return __builtin_amdgcn_sdot4(a, b, c, false);
#  else
  return __dp4a(a, b, c);
#  endif
#else
  return __dp4a(a, b, c);
#endif
}

YSKN_PRIM_D int dp4a_32(int4 w0, int4 w1, int4 x0, int4 x1) noexcept {
  int d = 0;
  d = dp4a_s8(w0.x, x0.x, d);
  d = dp4a_s8(w0.y, x0.y, d);
  d = dp4a_s8(w0.z, x0.z, d);
  d = dp4a_s8(w0.w, x0.w, d);
  d = dp4a_s8(w1.x, x1.x, d);
  d = dp4a_s8(w1.y, x1.y, d);
  d = dp4a_s8(w1.z, x1.z, d);
  d = dp4a_s8(w1.w, x1.w, d);
  return d;
}

/// Bit-exact 5-op lossless `int8x4 -> 2 x __half2` (IEEE-754 FP16 magic bias 1024.0h + -1152.0h).
YSKN_PRIM_D void i8x4_to_h2x2(uint32_t packed_s8x4, __half2& h01, __half2& h23) noexcept {
  const uint32_t u = packed_s8x4 ^ 0x80808080u;
#if !defined(__HIP_PLATFORM_AMD__) && !defined(YSKN_HIP) && !defined(YSKN_FORCE_AMD_SIM_PATH)
  const uint32_t p01 = __byte_perm(u, 0x64006400u, 0x7150u);
  const uint32_t p23 = __byte_perm(u, 0x64006400u, 0x7352u);
#elif (defined(__HIP_PLATFORM_AMD__) || defined(YSKN_HIP)) && defined(__HIP_DEVICE_COMPILE__)
  const uint32_t p01 = __builtin_amdgcn_perm(0x64006400u, u, 0x07010500u);
  const uint32_t p23 = __builtin_amdgcn_perm(0x64006400u, u, 0x07030502u);
#else
  const uint32_t p01 = 0x64006400u | (u & 0x000000FFu) | ((u & 0x0000FF00u) << 8);
  const uint32_t p23 = 0x64006400u | ((u >> 16) & 0x000000FFu) | ((u >> 8) & 0x00FF0000u);
#endif
  const uint32_t neg = 0xE480E480u;  // {-1152.0h, -1152.0h}
  __half2 t01, t23, bias;
  std::memcpy(&t01, &p01, 4);
  std::memcpy(&t23, &p23, 4);
  std::memcpy(&bias, &neg, 4);
  h01 = __hadd2(t01, bias);
  h23 = __hadd2(t23, bias);
}

/// Warp-cooperative g=32 symmetric INT8 quantization (1 float per lane).
/// Returns packed 4x int8 in lanes with `(lane & 3) == 0`; `out_scale` is uniform across the warp.
YSKN_PRIM_D int32_t quant_a8_warp32(float v, int lane, float& out_scale) noexcept {
  float am = fabsf(v);
  YSKN_PRIM_UNROLL
  for (int o = 16; o > 0; o >>= 1) {
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
  }
  const float sc = fmul_rn(am, 1.0f / 127.0f);
  out_scale = sc;
  const float inv = (sc > 0.0f) ? fdiv_rn(1.0f, sc) : 0.0f;
  const uint32_t q0 = static_cast<uint32_t>(static_cast<uint8_t>(quant_s8_sym(v, inv)));
  const uint32_t q1 = __shfl_down_sync(0xffffffffu, q0, 1);
  const uint32_t q2 = __shfl_down_sync(0xffffffffu, q0, 2);
  const uint32_t q3 = __shfl_down_sync(0xffffffffu, q0, 3);
  (void)lane;
  return static_cast<int32_t>(q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
}

/// Warp-cooperative g=64 symmetric INT8 quantization (2 floats per lane: v0 at lane, v1 at lane+32).
YSKN_PRIM_D void quant_a8_warp64(float v0, float v1, int lane,
                                 float& out_scale, int32_t& out_pk0, int32_t& out_pk1) noexcept {
  float am = fmaxf(fabsf(v0), fabsf(v1));
  YSKN_PRIM_UNROLL
  for (int o = 16; o > 0; o >>= 1) {
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
  }
  const float sc = fmul_rn(am, 1.0f / 127.0f);
  out_scale = sc;
  const float inv = (sc > 0.0f) ? fdiv_rn(1.0f, sc) : 0.0f;
  auto pack4 = [inv](float x) -> int32_t {
    const uint32_t q0 = static_cast<uint32_t>(static_cast<uint8_t>(quant_s8_sym(x, inv)));
    const uint32_t q1 = __shfl_down_sync(0xffffffffu, q0, 1);
    const uint32_t q2 = __shfl_down_sync(0xffffffffu, q0, 2);
    const uint32_t q3 = __shfl_down_sync(0xffffffffu, q0, 3);
    return static_cast<int32_t>(q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
  };
  out_pk0 = pack4(v0);
  out_pk1 = pack4(v1);
  (void)lane;
}

/// Block-cooperative per-row symmetric INT8 quantization (`smem_red` needs at least `blockDim.x / 32` floats).
YSKN_PRIM_D void quant_a8_block_row(
    const float* __restrict__ src, int cols,
    int8_t* __restrict__ dst_q8, float* __restrict__ dst_scale,
    float* __restrict__ smem_red) noexcept {
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int nwarps = static_cast<int>(blockDim.x) >> 5;

  float am = 0.0f;
  for (int i = tid; i < cols; i += static_cast<int>(blockDim.x)) {
    am = fmaxf(am, fabsf(src[i]));
  }
  YSKN_PRIM_UNROLL
  for (int o = 16; o > 0; o >>= 1) {
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
  }
  if (lane == 0) smem_red[warp] = am;
  __syncthreads();
  if (tid == 0) {
    float mx = 0.0f;
    for (int w = 0; w < nwarps; ++w) mx = fmaxf(mx, smem_red[w]);
    smem_red[0] = fdiv_rn(mx, 127.0f);
  }
  __syncthreads();
  const float sc = smem_red[0];
  if (tid == 0 && dst_scale) *dst_scale = sc;
  const float inv = (sc > 0.0f) ? fdiv_rn(1.0f, sc) : 0.0f;
  for (int i = tid; i < cols; i += static_cast<int>(blockDim.x)) {
    dst_q8[i] = quant_s8_sym(src[i], inv);
  }
}

#endif  // defined(__CUDACC__) || defined(__HIPCC__)

}  // namespace yskn::prim
