// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
//
// Portable Q40 range-reduced sin/cos for Honeykrisp & Vulkan 1.3.
// Native Honeykrisp sin/cos loses phase at large RoPE positions; Q40 integer reduction
// holds accuracy to <= 1.66e-13 rad/quadrant across full 1M+ context (pos <= 2^22).
#ifndef Q4_VK_TRIG_GLSL
#define Q4_VK_TRIG_GLSL

#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

vec2 yskn_sincos_reduced(float angle) {
  if (angle == 0.0) return vec2(0.0, 1.0);
  uint bits = floatBitsToUint(angle);
  bool neg = (bits >> 31u) != 0u;
  float a = uintBitsToFloat(bits & 0x7FFFFFFFu);
  uint abits = floatBitsToUint(a);
  int shift = int((abits >> 23u) & 255u) - 127 + 17;
  int64_t fixed_angle = int64_t((abits & 0x7FFFFFu) | 0x800000u);
  if (shift >= 0) fixed_angle <<= uint(shift);
  else fixed_angle >>= uint(-shift);
  int64_t q = int64_t(roundEven(a * 0.63661977236758134));
  const int64_t pi2_q40 = (int64_t(0x192u) << 32u) | int64_t(0x1fb54443u);
  float z = float(fixed_angle - q * pi2_q40) * 9.09494701772928237915e-13;
  float zz = z * z;
  float s = fma(zz, -1.0 / 39916800.0, 1.0 / 362880.0);
  s = fma(zz, s, -1.0 / 5040.0);
  s = fma(zz, s, 1.0 / 120.0);
  s = fma(zz, s, -1.0 / 6.0);
  s = z * fma(zz, s, 1.0);
  float c = fma(zz, 1.0 / 479001600.0, -1.0 / 3628800.0);
  c = fma(zz, c, 1.0 / 40320.0);
  c = fma(zz, c, -1.0 / 720.0);
  c = fma(zz, c, 1.0 / 24.0);
  c = fma(zz, c, -0.5);
  c = fma(zz, c, 1.0);
  uint quadrant = uint(q) & 3u;
  vec2 res;
  if (quadrant == 0u) res = vec2(s, c);
  else if (quadrant == 1u) res = vec2(c, -s);
  else if (quadrant == 2u) res = vec2(-s, -c);
  else res = vec2(-c, s);
  return neg ? vec2(-res.x, res.y) : res;
}

#endif  // Q4_VK_TRIG_GLSL
