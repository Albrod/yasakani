// SPDX-License-Identifier: Apache-2.0
// Zero-calibration RotG4-128 4-bit KV cache codec and relative-bias helper,
// shared by CUDA kernels and the CPU block emulator.
//
// 1. RotG4-128 (head_dim = 128, 4 groups of 32):
//    - Pure warp-shuffle orthogonal RHT-128 (1/sqrt(128), deterministic +-1 sign mask).
//    - Mode 0: Gauss4 (N(0,1) Lloyd-Max 16-level, deg-7 odd polynomial decode).
//    - Mode 1: Adaptive MidRise16 (exact argmin-MSE vs Gauss4).
//    - Storage per 128-dim head: 64 B 4-bit payload + 8 B uint64_t scale
//      ([15b positive BF16 s_vec | 1b mode | 4 x 6b r_g/63]) = 72 B (4.50 bpw).
//    - Rotated (R K, R V) stored in both BF16 near_k/near_v (sinks=16, hot=256)
//      and RotG4-128 cold storage; inverse R^T applied once to attention output before gate.
// 2. kv_rel_bias: relative-position bias of lane (< drel) at distance dist (< rel_extent).

#define ROTG4_INV_SQRT128 0.08838834764831844f
#define ROTG4_INV63       (1.0f / 63.0f)
#define ROTG4_POLY_A      2.556476593e-01f
#define ROTG4_POLY_B      1.233338495e-03f
#define ROTG4_POLY_D     -1.274860278e-05f
#define ROTG4_POLY_E      4.470384738e-07f
#define ROTG4_M4_A        (1.0f / 2.75f)

KINL float rotg4_sign128(int d) {
  unsigned x = ((unsigned)d * 0x9e3779b9u) ^ 0x7f4a7c15u;
  x = (x ^ (x >> 16)) * 0x85ebca6bu;
  x ^= (x >> 13);
  return (x & 1u) ? -1.0f : 1.0f;
}

KINL float rotg4_g4_pos(int k) {
  constexpr float T[8] = {
      0.12797759f, 0.38754481f, 0.65741789f, 0.94382656f,
      1.25598216f, 1.61515582f, 2.07164288f, 2.73186612f};
  return T[k];
}

KINL float rotg4_m4_pos(int k) {
  constexpr float T[8] = {
      0.18181819f, 0.54545456f, 0.90909094f, 1.27272725f,
      1.63636363f, 2.00000000f, 2.36363626f, 2.72727275f};
  return T[k];
}

KINL int rotg4_quant_pos_g4(float u) {
  constexpr float M[7] = {
      0.25776121f, 0.52248132f, 0.80062222f, 1.09990430f,
      1.43556905f, 1.84339929f, 2.40175438f};
  int k = (u > M[3]) ? 4 : 0;
  if (u > M[k + 1]) k += 2;
  if (u > M[k]) k += 1;
  return k;
}

KINL int rotg4_quant_pos_m4(float u) {
  constexpr float M[7] = {
      0.36363637f, 0.72727275f, 1.09090912f, 1.45454550f,
      1.81818187f, 2.18181825f, 2.54545450f};
  int k = (u > M[3]) ? 4 : 0;
  if (u > M[k + 1]) k += 2;
  if (u > M[k]) k += 1;
  return k;
}

KINL int rotg4_make_nib(float x, int k) { return (x < 0.0f) ? (7 - k) : (8 + k); }

KINL float rotg4_eval_poly(unsigned nib, float a_s, float b_s, float d_s, float e_s) {
  const float u = KBITS2F(0x4A800000u | (nib << 1)) - 4194311.5f;
  const float u2 = u * u;
  return u * KFMA(u2, KFMA(u2, KFMA(u2, e_s, d_s), b_s), a_s);
}

// Warp-wide butterfly sum / max (bit-identical between CUDA and CPU block emulator).
KINL float rotg4_wsum(KCTXP float v) {
  v = v + KSHFL_XOR(v, 16);
  v = v + KSHFL_XOR(v, 8);
  v = v + KSHFL_XOR(v, 4);
  v = v + KSHFL_XOR(v, 2);
  v = v + KSHFL_XOR(v, 1);
  return v;
}

KINL float rotg4_wmax(KCTXP float v) {
  v = fmaxf(v, KSHFL_XOR(v, 16));
  v = fmaxf(v, KSHFL_XOR(v, 8));
  v = fmaxf(v, KSHFL_XOR(v, 4));
  v = fmaxf(v, KSHFL_XOR(v, 2));
  v = fmaxf(v, KSHFL_XOR(v, 1));
  return v;
}

// Forward orthogonal RHT-128 on strided warp layout: lane owns dims {lane, lane+32, lane+64, lane+96}.
KINL void rotg4_rht128_fwd_strided(KCTXP float v[4]) {
  const int lane = KTID & 31;
  KUNROLL
  for (int g = 0; g < 4; ++g) v[g] = v[g] * rotg4_sign128(g * 32 + lane);
  {
    const float a0 = v[0] + v[1], a1 = v[0] - v[1];
    const float a2 = v[2] + v[3], a3 = v[2] - v[3];
    v[0] = a0 + a2;
    v[1] = a1 + a3;
    v[2] = a0 - a2;
    v[3] = a1 - a3;
  }
  KUNROLL
  for (int g = 0; g < 4; ++g) {
    float x = v[g], o;
    o = KSHFL_XOR(x, 1);  x = (lane & 1)  ? (o - x) : (x + o);
    o = KSHFL_XOR(x, 2);  x = (lane & 2)  ? (o - x) : (x + o);
    o = KSHFL_XOR(x, 4);  x = (lane & 4)  ? (o - x) : (x + o);
    o = KSHFL_XOR(x, 8);  x = (lane & 8)  ? (o - x) : (x + o);
    o = KSHFL_XOR(x, 16); x = (lane & 16) ? (o - x) : (x + o);
    v[g] = x * ROTG4_INV_SQRT128;
  }
}

// Inverse orthogonal RHT-128 on contiguous 4-per-lane warp layout: lane owns dims {4*lane .. 4*lane+3}.
KINL void rotg4_inv_rht128_w32(KCTXP KF4& v) {
  const int lane = KTID & 31;
  const float a0 = v.x + v.y, a1 = v.x - v.y;
  const float a2 = v.z + v.w, a3 = v.z - v.w;
  float c[4] = {a0 + a2, a1 + a3, a0 - a2, a1 - a3};
  KUNROLL
  for (int i = 0; i < 4; ++i) {
    float x = c[i], o;
    o = KSHFL_XOR(x, 1);  x = (lane & 1)  ? (o - x) : (x + o);
    o = KSHFL_XOR(x, 2);  x = (lane & 2)  ? (o - x) : (x + o);
    o = KSHFL_XOR(x, 4);  x = (lane & 4)  ? (o - x) : (x + o);
    o = KSHFL_XOR(x, 8);  x = (lane & 8)  ? (o - x) : (x + o);
    o = KSHFL_XOR(x, 16); x = (lane & 16) ? (o - x) : (x + o);
    c[i] = x * (ROTG4_INV_SQRT128 * rotg4_sign128(lane * 4 + i));
  }
  v.x = c[0];
  v.y = c[1];
  v.z = c[2];
  v.w = c[3];
}

// Decode 4 adjacent rotated elements at column col (multiple of 4) of cache slot `slot` (head_dim = 128).
// Issue scale and payload loads unconditionally so both memory requests overlap in flight.
KINL KF4 rotg4_read4(const u8* payload, const u64* scales, int slot, int C, int col) {
  const int nkv = C >> 7;
  const int hk = col >> 7;
  const int grp = (col >> 5) & 3;
  const u64 pack = KLOAD64(scales + (size_t)slot * nkv + hk);
  const unsigned w16 = KLOAD16(payload + (size_t)slot * (C >> 1) + (col >> 1));
  const unsigned svb = (unsigned)(pack & 0x7FFFu);
  const unsigned rg = (unsigned)((pack >> (16 + 6 * grp)) & 63ull);
  const unsigned mode = (unsigned)((pack >> 15) & 1ull);
  const float sc = (k_bf(svb) * ROTG4_INV63) * (float)rg;
  const float a_s = (mode ? ROTG4_M4_A : ROTG4_POLY_A) * sc;
  const float b_s = mode ? 0.0f : (ROTG4_POLY_B * sc);
  const float d_s = mode ? 0.0f : (ROTG4_POLY_D * sc);
  const float e_s = mode ? 0.0f : (ROTG4_POLY_E * sc);
  KF4 out;
  out.x = rotg4_eval_poly(w16 & 0xFu, a_s, b_s, d_s, e_s);
  out.y = rotg4_eval_poly((w16 >> 4) & 0xFu, a_s, b_s, d_s, e_s);
  out.z = rotg4_eval_poly((w16 >> 8) & 0xFu, a_s, b_s, d_s, e_s);
  out.w = rotg4_eval_poly((w16 >> 12) & 0xFu, a_s, b_s, d_s, e_s);
  return out;
}

KINL float kv_rel_bias(const AttnArgs& a, int lane, int dist) {
  return k_bf(a.rel_proj_t ? a.rel_proj_t[(size_t)dist * a.drel + lane]
                           : a.rel_proj[(size_t)lane * a.rel_extent + dist]);
}
