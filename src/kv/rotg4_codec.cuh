// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
// Unified 0-cost, 0-ULP RotG4 4-bit KV cache codec for all 4 YASAKANI engines:
//   - RotG4Qwen35 (D=256, LegacySignHash, Always M4,      LsSearch, PlutBf16)
//   - RotG4Gemma4 (D=256, LegacySignHash, Always M4,      LsSearch, PlutBf16; D=512 invokes D=256 twice)
//   - RotG4Ink2   (D=128, LegacySignHash, PeakGated29 M4, LsSearch, PolyDeg7)
//   - RotG4Qwen4  (D=256, Qwen4SignHash,  Always M4,      FastMax,  LutF32)
#pragma once

#include "../prim/bf16_math.cuh"
#include "../prim/fwht.cuh"

#include <cmath>
#include <cstdint>
#include <cstring>

namespace yskn::kv {

// ============================================================================
// 1. Deterministic +/-1 Sign Hash Policies (0-ULP Bit-Identical to Engines)
// ============================================================================

/// Matches `yskn_kvx::kvx_default_sign` (Qwen3.5 / Gemma4) & `rotg4_sign128` (Inkling-2).
struct LegacySignHash {
  static YSKN_PRIM_HD float sign(int d) noexcept {
    uint32_t x = (static_cast<uint32_t>(d) * 0x9e3779b9u) ^ 0x7f4a7c15u;
    x = (x ^ (x >> 16)) * 0x85ebca6bu;
    x ^= (x >> 13);
    return (x & 1u) ? -1.0f : 1.0f;
  }
};

/// Matches `yskn_q4::q4_kvx_sign` (Qwen4) & `yskn::kvx_sign`.
struct Qwen4SignHash {
  static YSKN_PRIM_HD float sign(int d) noexcept {
    uint32_t x = static_cast<uint32_t>(d) + 1u;
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return (x & 1u) ? -1.0f : 1.0f;
  }
};

// ============================================================================
// 2. Static Policy Enums & Exact Codebook Tables
// ============================================================================

enum class ScalePolicy  : uint8_t { LsSearch = 0, FastMax = 1 };
enum class TryM4Policy  : uint8_t { Always = 0, PeakGated29 = 1, Never = 2 };
enum class DecodePolicy : uint8_t { PolyDeg7 = 0, PlutBf16 = 1, LutF32 = 2 };

namespace detail {

constexpr float kInv63    = 1.0f / 63.0f;
constexpr float kInv63M4  = (1.0f / 63.0f) * (1.0f / 5.5f);
constexpr float kPolyA    =  2.556476593e-01f;
constexpr float kPolyB    =  1.233338495e-03f;
constexpr float kPolyD    = -1.274860278e-05f;
constexpr float kPolyE    =  4.470384738e-07f;
constexpr float kM4A      =  1.0f / 2.75f;

YSKN_PRIM_HD float g4_pos(int k) noexcept {
  constexpr float kT[8] = {
      0.12797759f, 0.38754481f, 0.65741789f, 0.94382656f,
      1.25598216f, 1.61515582f, 2.07164288f, 2.73186612f};
  return kT[k];
}

YSKN_PRIM_HD float m4_pos(int k) noexcept {
  constexpr float kT[8] = {
      0.18181819f, 0.54545456f, 0.90909094f, 1.27272725f,
      1.63636363f, 2.00000000f, 2.36363626f, 2.72727275f};
  return kT[k];
}

YSKN_PRIM_HD int quant_pos_g4(float u) noexcept {
  constexpr float kM[7] = {
      0.25776121f, 0.52248132f, 0.80062222f, 1.09990430f,
      1.43556905f, 1.84339929f, 2.40175438f};
  int k = (u > kM[3]) ? 4 : 0;
  if (u > kM[k + 1]) k += 2;
  if (u > kM[k])     k += 1;
  return k;
}

YSKN_PRIM_HD int quant_pos_m4(float u) noexcept {
  constexpr float kM[7] = {
      0.36363637f, 0.72727275f, 1.09090912f, 1.45454550f,
      1.81818187f, 2.18181825f, 2.54545450f};
  int k = (u > kM[3]) ? 4 : 0;
  if (u > kM[k + 1]) k += 2;
  if (u > kM[k])     k += 1;
  return k;
}

YSKN_PRIM_HD int make_nib(float x, int k) noexcept {
  return (x < 0.0f) ? (7 - k) : (8 + k);
}

/// Exact BF16 Gauss4 16-level codebook (matches `R4_G4_BF16` in `q35_atx_rotg4.cuh`).
YSKN_PRIM_HD uint16_t g4_bf16_code(uint32_t nib) noexcept {
  constexpr uint16_t kT[16] = {
      0xC02Fu, 0xC005u, 0xBFCFu, 0xBFA1u, 0xBF72u, 0xBF28u, 0xBEC6u, 0xBE03u,
      0x3E03u, 0x3EC6u, 0x3F28u, 0x3F72u, 0x3FA1u, 0x3FCFu, 0x4005u, 0x402Fu};
  return kT[nib & 15u];
}

/// Exact BF16 odd integers -15..+15 for MidRise16 (matches `R4_M4_BF16`; 1/5.5 applied in FP32 scale).
YSKN_PRIM_HD uint16_t m4_bf16_code(uint32_t nib) noexcept {
  constexpr uint16_t kT[16] = {
      0xC170u, 0xC150u, 0xC130u, 0xC110u, 0xC0E0u, 0xC0A0u, 0xC040u, 0xBF80u,
      0x3F80u, 0x4040u, 0x40A0u, 0x40E0u, 0x4110u, 0x4130u, 0x4150u, 0x4170u};
  return kT[nib & 15u];
}

/// Exact BF16x2 pairs for 6-bit integer `r_g in [0, 63]` (matches `R4_RG_BF2`).
YSKN_PRIM_HD uint32_t rg_bf16x2(uint32_t rg) noexcept {
  constexpr uint32_t kT[64] = {
      0x00000000u, 0x3F803F80u, 0x40004000u, 0x40404040u, 0x40804080u, 0x40A040A0u, 0x40C040C0u, 0x40E040E0u,
      0x41004100u, 0x41104110u, 0x41204120u, 0x41304130u, 0x41404140u, 0x41504150u, 0x41604160u, 0x41704170u,
      0x41804180u, 0x41884188u, 0x41904190u, 0x41984198u, 0x41A041A0u, 0x41A841A8u, 0x41B041B0u, 0x41B841B8u,
      0x41C041C0u, 0x41C841C8u, 0x41D041D0u, 0x41D841D8u, 0x41E041E0u, 0x41E841E8u, 0x41F041F0u, 0x41F841F8u,
      0x42004200u, 0x42044204u, 0x42084208u, 0x420C420Cu, 0x42104210u, 0x42144214u, 0x42184218u, 0x421C421Cu,
      0x42204220u, 0x42244224u, 0x42284228u, 0x422C422Cu, 0x42304230u, 0x42344234u, 0x42384238u, 0x423C423Cu,
      0x42404240u, 0x42444244u, 0x42484248u, 0x424C424Cu, 0x42504250u, 0x42544254u, 0x42584258u, 0x425C425Cu,
      0x42604260u, 0x42644264u, 0x42684268u, 0x426C426Cu, 0x42704270u, 0x42744274u, 0x42784278u, 0x427C427Cu};
  return kT[rg & 63u];
}

/// Exact Qwen4 F32 codebooks (matches `R4_G4` and `R4_M4` in `q4_qsa_rotg4.cu`).
YSKN_PRIM_HD float q4_g4_lut(uint32_t nib) noexcept {
  constexpr float kT[16] = {
      -2.734375f, -2.078125f, -1.6171875f, -1.2578125f, -0.9453125f, -0.65625f, -0.38671875f, -0.126953125f,
       0.126953125f, 0.38671875f, 0.65625f, 0.9453125f, 1.2578125f, 1.6171875f, 2.078125f, 2.734375f};
  return kT[nib & 15u];
}

YSKN_PRIM_HD float q4_m4_lut(uint32_t nib) noexcept {
  constexpr float kT[16] = {
      -15.f / 5.5f, -13.f / 5.5f, -11.f / 5.5f, -9.f / 5.5f, -7.f / 5.5f, -5.f / 5.5f, -3.f / 5.5f, -1.f / 5.5f,
        1.f / 5.5f,   3.f / 5.5f,   5.f / 5.5f,  7.f / 5.5f,  9.f / 5.5f, 11.f / 5.5f, 13.f / 5.5f, 15.f / 5.5f};
  return kT[nib & 15u];
}

/// Bit-identical nibble (0..15) -> `u = nib - 7.5f` via 2^22 magic float bias.
YSKN_PRIM_HD float nib_to_u(uint32_t nib) noexcept {
  return yskn::prim::fadd_rn(yskn::prim::bits_to_f32(0x4A800000u | ((nib & 15u) << 1)), -4194311.5f);
}

YSKN_PRIM_HD float eval_poly_scaled(uint32_t nib, float a_s, float b_s, float d_s, float e_s) noexcept {
  using namespace yskn::prim;
  const float u  = nib_to_u(nib);
  const float u2 = fmul_rn(u, u);
  return fmul_rn(u, fmaf_rn(u2, fmaf_rn(u2, fmaf_rn(u2, e_s, d_s), b_s), a_s));
}

YSKN_PRIM_HD float pick_kmode_scale(int kmode, float xx, float best_sls, float best_xc, float best_cc) noexcept {
  using namespace yskn::prim;
  if (kmode == 1 && best_cc > 1e-24f) {
    const float sn  = sqrtf(fdiv_rn(xx, best_cc));
    const float cap = fmul_rn(1.05f, best_sls);
    return (sn < cap) ? sn : cap;
  }
  if (kmode == 2 && best_xc > 1e-12f) {
    const float si  = fdiv_rn(xx, best_xc);
    const float cap = fmul_rn(1.08f, best_sls);
    return (si < cap) ? si : cap;
  }
  return best_sls;
}

inline float butterfly_sum32_host(const float in[32]) noexcept {
  float a[32];
  for (int i = 0; i < 32; ++i) a[i] = in[i];
  for (int off = 16; off > 0; off >>= 1) {
    float b[32];
    for (int i = 0; i < 32; ++i) b[i] = a[i] + a[i ^ off];
    for (int i = 0; i < 32; ++i) a[i] = b[i];
  }
  return a[0];
}

#if defined(__CUDACC__) || defined(__HIPCC__)
YSKN_PRIM_D float warp_sum32(float v) noexcept {
  YSKN_PRIM_UNROLL
  for (int off = 16; off > 0; off >>= 1) {
    v = yskn::prim::fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, off));
  }
  return v;
}

YSKN_PRIM_D float warp_max32(float v) noexcept {
  YSKN_PRIM_UNROLL
  for (int off = 16; off > 0; off >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
  }
  return v;
}
#endif

}  // namespace detail

// ============================================================================
// 3. Unified Header-Template RotG4Codec
// ============================================================================

template <
    int D,                          // 128 or 256 (Gemma4 D=512 invokes D=256 twice)
    typename SignPolicy,            // LegacySignHash | Qwen4SignHash
    TryM4Policy EnableTryM4 = TryM4Policy::Always,
    ScalePolicy ScalePol    = ScalePolicy::LsSearch,
    DecodePolicy DecodePol  = DecodePolicy::PolyDeg7>
struct RotG4Codec {
  static_assert(D == 128 || D == 256, "RotG4Codec supports D == 128 or D == 256");

  static constexpr int kDim       = D;
  static constexpr int kGroups    = D / 32;  // 4 (D=128) or 8 (D=256)
  static constexpr int kPackBytes = D / 2;   // 64B (D=128) or 128B (D=256)

  static YSKN_PRIM_HD float sign(int d) noexcept { return SignPolicy::sign(d); }

  /// Pack canonical 64-bit RotG4 header:
  ///   bits [14:0]  = 15-bit positive BF16 s_vec
  ///   bit  [15]    = mode (0 = Gauss4, 1 = MidRise16)
  ///   bits [16+6g..21+6g] = 6-bit group ratio r_g in [0, 63]
  static YSKN_PRIM_HD uint64_t pack_header(uint16_t sv_bf16, bool is_m4, const uint8_t rg[kGroups]) noexcept {
    uint64_t pk = static_cast<uint64_t>(sv_bf16 & 0x7FFFu) | (is_m4 ? (1ull << 15) : 0ull);
    YSKN_PRIM_UNROLL
    for (int g = 0; g < kGroups; ++g) {
      pk |= (static_cast<uint64_t>(rg[g] & 63u)) << (16 + 6 * g);
    }
    return pk;
  }

  /// Unpack group-`grp32` FP32 scale and `is_m4` flag from a 64-bit RotG4 header.
  static YSKN_PRIM_HD float unpack_group_scale(uint64_t pk, int grp32, bool& out_is_m4) noexcept {
    out_is_m4 = ((pk >> 15) & 1ull) != 0ull;
    const uint16_t svb = static_cast<uint16_t>(pk & 0x7FFFu);
    if (svb == 0u) return 0.0f;
    const uint32_t rg = static_cast<uint32_t>((pk >> (16 + 6 * grp32)) & 63ull);
    if (rg == 0u) return 0.0f;
    const float sv = yskn::prim::bf16_to_f32(svb);
    return yskn::prim::fmul_rn(yskn::prim::fmul_rn(sv, detail::kInv63), static_cast<float>(rg));
  }

  /// Decode single 4-bit nibble -> unscaled normalized float according to `DecodePol`.
  static YSKN_PRIM_HD float decode_nibble(uint32_t nib, bool is_m4) noexcept {
    const uint32_t n = nib & 15u;
    if constexpr (DecodePol == DecodePolicy::PolyDeg7) {
      return detail::eval_poly_scaled(
          n,
          is_m4 ? detail::kM4A : detail::kPolyA,
          is_m4 ? 0.0f : detail::kPolyB,
          is_m4 ? 0.0f : detail::kPolyD,
          is_m4 ? 0.0f : detail::kPolyE);
    } else if constexpr (DecodePol == DecodePolicy::PlutBf16) {
      if (is_m4) {
        return yskn::prim::fmul_rn(yskn::prim::bf16_to_f32(detail::m4_bf16_code(n)), 1.0f / 5.5f);
      }
      return yskn::prim::bf16_to_f32(detail::g4_bf16_code(n));
    } else {
      return is_m4 ? detail::q4_m4_lut(n) : detail::q4_g4_lut(n);
    }
  }

  /// Decode a single element at `dim` from `payload [kPackBytes]` + packed 64-bit scale `pk`.
  static YSKN_PRIM_HD float decode_elem(const uint8_t* payload, uint64_t pk, int dim) noexcept {
    bool is_m4 = false;
    const float sc = unpack_group_scale(pk, dim >> 5, is_m4);
    if (sc == 0.0f) return 0.0f;
    const uint8_t byte = payload[dim >> 1];
    const uint32_t nib = (dim & 1) ? ((static_cast<uint32_t>(byte) >> 4) & 15u)
                                   : (static_cast<uint32_t>(byte) & 15u);
    if constexpr (DecodePol == DecodePolicy::PolyDeg7) {
      using namespace yskn::prim;
      const float a_s = fmul_rn(is_m4 ? detail::kM4A : detail::kPolyA, sc);
      const float b_s = is_m4 ? 0.0f : fmul_rn(detail::kPolyB, sc);
      const float d_s = is_m4 ? 0.0f : fmul_rn(detail::kPolyD, sc);
      const float e_s = is_m4 ? 0.0f : fmul_rn(detail::kPolyE, sc);
      return detail::eval_poly_scaled(nib, a_s, b_s, d_s, e_s);
    } else {
      return yskn::prim::fmul_rn(decode_nibble(nib, is_m4), sc);
    }
  }

#if defined(__CUDACC__) || defined(__HIPCC__)
  /// Populate shared 2 KB `plut[2][256]` BF16x2 lookup table (for `DecodePolicy::PlutBf16` kernels).
  static YSKN_PRIM_D void init_plut(uint32_t* plut) noexcept {
    for (int idx = static_cast<int>(threadIdx.x); idx < 512; idx += static_cast<int>(blockDim.x)) {
      const int mode = idx >> 8;
      const uint32_t byte = static_cast<uint32_t>(idx & 255);
      const uint16_t lo = mode ? detail::m4_bf16_code(byte & 15u) : detail::g4_bf16_code(byte & 15u);
      const uint16_t hi = mode ? detail::m4_bf16_code(byte >> 4)  : detail::g4_bf16_code(byte >> 4);
      plut[idx] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
    }
  }

  /// Decode 1 byte (2 nibbles) -> packed BF16x2 (`uint32_t`) scaled by `rg` using `plut`.
  static YSKN_PRIM_D uint32_t decode_byte_plut_bf16x2(
      uint8_t byte, uint32_t rg, bool is_m4, const uint32_t* plut) noexcept {
    const uint32_t raw = plut[(is_m4 ? 256u : 0u) | static_cast<uint32_t>(byte)];
    return yskn::prim::bf16x2_mul_rn(raw, detail::rg_bf16x2(rg));
  }

  /// 1) Forward orthogonal rotation: sign flip + orthonormal FWHT-D (strided warp layout).
  static YSKN_PRIM_D void rotate(float (&v)[kGroups], int lane) noexcept {
    YSKN_PRIM_UNROLL
    for (int g = 0; g < kGroups; ++g) {
      v[g] = yskn::prim::fmul_rn(v[g], SignPolicy::sign(g * 32 + lane));
    }
    yskn::prim::fwht_warp<D, true>(v, lane);
  }

  /// Inverse orthogonal rotation: orthonormal FWHT-D + sign flip (strided warp layout).
  static YSKN_PRIM_D void inv_rotate(float (&v)[kGroups], int lane) noexcept {
    yskn::prim::fwht_warp<D, true>(v, lane);
    YSKN_PRIM_UNROLL
    for (int g = 0; g < kGroups; ++g) {
      v[g] = yskn::prim::fmul_rn(v[g], SignPolicy::sign(g * 32 + lane));
    }
  }

  /// 2) Warp-cooperative RotG4 encoder (lane owns `{lane + 32*g | g = 0..kGroups-1}`).
  /// Writes packed 4-bit payload to `dst_q4[kPackBytes]`, positive BF16 `out_sv_bf16`,
  /// and `dst_rg[kGroups]` (low 6 bits = r_g in 0..63, bit 6 = 1 iff MidRise16 selected).
  static YSKN_PRIM_D void encode_lane(
      const float (&r)[kGroups], int lane, int kmode,
      uint8_t* dst_q4, uint16_t& out_sv_bf16, uint8_t* dst_rg) noexcept {
    using namespace yskn::prim;
    const int sub8 = lane & 7;
    const int c8   = lane >> 3;
    auto* pay32 = reinterpret_cast<uint32_t*>(dst_q4);

    if constexpr (ScalePol == ScalePolicy::FastMax) {
      (void)kmode;
      float gmax[kGroups];
      float vmax = 0.0f;
      YSKN_PRIM_UNROLL
      for (int g = 0; g < kGroups; ++g) {
        gmax[g] = detail::warp_max32(fabsf(r[g]));
        vmax = fmaxf(vmax, gmax[g]);
      }
      const float sv_f = fmaxf(vmax / 2.734375f, 1e-12f);
      const uint16_t sv_b = f32_to_bf16_rne(sv_f) & 0x7FFFu;
      const float sv = bf16_to_f32(sv_b);

      uint32_t rg_arr[kGroups];
      uint32_t w_g4[kGroups], w_m4[kGroups];
      float tg4 = 0.0f, tm4 = 0.0f;

      YSKN_PRIM_UNROLL
      for (int g = 0; g < kGroups; ++g) {
        int r_i = (sv > 0.0f) ? f32_to_i32_rn((gmax[g] / (2.734375f * sv)) * 63.0f) : 0;
        r_i = (r_i < 0) ? 0 : ((r_i > 63) ? 63 : r_i);
        rg_arr[g] = static_cast<uint32_t>(r_i);
        const float gscale = sv * (static_cast<float>(r_i) * detail::kInv63);
        const float inv = (gscale > 0.0f) ? (1.0f / gscale) : 0.0f;
        const float xn = r[g] * inv;

        int q_g4 = 0;
        float best_g4 = 1e30f;
        YSKN_PRIM_UNROLL
        for (int c = 0; c < 16; ++c) {
          const float e = fabsf(xn - detail::q4_g4_lut(static_cast<uint32_t>(c)));
          if (e < best_g4) { best_g4 = e; q_g4 = c; }
        }
        int q_m4 = static_cast<int>(floorf(xn * 2.75f + 8.0f));
        q_m4 = (q_m4 < 0) ? 0 : ((q_m4 > 15) ? 15 : q_m4);

        if constexpr (EnableTryM4 != TryM4Policy::Never) {
          const float dg = xn - detail::q4_g4_lut(static_cast<uint32_t>(q_g4));
          const float dm = xn - detail::q4_m4_lut(static_cast<uint32_t>(q_m4));
          const float sc2 = gscale * gscale;
          tg4 += detail::warp_sum32(dg * dg * sc2);
          tm4 += detail::warp_sum32(dm * dm * sc2);
        }

        uint32_t wg = static_cast<uint32_t>(q_g4) << (4 * sub8);
        wg |= __shfl_xor_sync(0xffffffffu, wg, 1);
        wg |= __shfl_xor_sync(0xffffffffu, wg, 2);
        wg |= __shfl_xor_sync(0xffffffffu, wg, 4);
        w_g4[g] = wg;

        uint32_t wm = static_cast<uint32_t>(q_m4) << (4 * sub8);
        wm |= __shfl_xor_sync(0xffffffffu, wm, 1);
        wm |= __shfl_xor_sync(0xffffffffu, wm, 2);
        wm |= __shfl_xor_sync(0xffffffffu, wm, 4);
        w_m4[g] = wm;
      }

      const bool pick1 = (EnableTryM4 != TryM4Policy::Never) && (tm4 < tg4);
      if (sub8 == 0) {
        YSKN_PRIM_UNROLL
        for (int g = 0; g < kGroups; ++g) {
          pay32[g * 4 + c8] = pick1 ? w_m4[g] : w_g4[g];
        }
      }
      out_sv_bf16 = sv_b;
      if (lane == 0 && dst_rg) {
        const uint8_t m4_bit = pick1 ? 0x40u : 0x00u;
        YSKN_PRIM_UNROLL
        for (int g = 0; g < kGroups; ++g) {
          dst_rg[g] = static_cast<uint8_t>((rg_arr[g] & 63u) | m4_bit);
        }
      }
    } else {
      // ScalePolicy::LsSearch (exact parity with Qwen3.5 / Gemma4 / Inkling-2)
      float sg4[kGroups], g_xx[kGroups], g_amax[kGroups];
      bool try_m4 = (EnableTryM4 == TryM4Policy::Always);

      YSKN_PRIM_UNROLL
      for (int g = 0; g < kGroups; ++g) {
        const float x = r[g];
        const float ax = fabsf(x);
        const float xx = detail::warp_sum32(fmul_rn(x, x));
        const float amax = detail::warp_max32(ax);
        g_xx[g] = xx;
        g_amax[g] = amax;
        if (amax <= 1e-12f) {
          sg4[g] = 0.0f;
          continue;
        }
        const float rms = sqrtf(fadd_rn(fmul_rn(xx, 1.0f / 32.0f), 1e-24f));
        if constexpr (EnableTryM4 == TryM4Policy::PeakGated29) {
          if (amax >= fmul_rn(2.9f, rms)) try_m4 = true;
        }
        const float s_cands[4] = {
            fmul_rn(rms, 0.84f), fmul_rn(rms, 0.96f),
            fmul_rn(rms, 1.09f), fmul_rn(rms, 1.22f)};
        float best_score = -1.0f, best_sls = 0.0f, best_xc = 0.0f, best_cc = 0.0f;
        YSKN_PRIM_UNROLL
        for (int c = 0; c < 4; ++c) {
          const float inv_s0 = fdiv_rn(1.0f, fadd_rn(s_cands[c], 1e-24f));
          const int kk = detail::quant_pos_g4(fmul_rn(ax, inv_s0));
          const float cv = detail::g4_pos(kk);
          const float xc = detail::warp_sum32(fmul_rn(ax, cv));
          const float cc = detail::warp_sum32(fmul_rn(cv, cv));
          const float sls = (cc > 1e-24f) ? fdiv_rn(xc, cc) : 0.0f;
          const float score = fmul_rn(sls, xc);
          if (score > best_score) {
            best_score = score;
            best_sls = sls;
            best_xc = xc;
            best_cc = cc;
          }
        }
        sg4[g] = detail::pick_kmode_scale(kmode, xx, best_sls, best_xc, best_cc);
      }

      uint16_t sv0 = 0u, sv1 = 0u;
      uint32_t r0[kGroups], r1[kGroups], w0[kGroups], w1[kGroups];
      float err0 = 0.0f, err1 = 0.0f;

      auto eval_mode = [&](const float (&s_arr)[kGroups], bool is_m4, bool need_err,
                           uint16_t& sv_out, uint32_t (&r_out)[kGroups], uint32_t (&w_out)[kGroups]) -> float {
        float smax = 0.0f;
        YSKN_PRIM_UNROLL
        for (int g = 0; g < kGroups; ++g) smax = fmaxf(smax, s_arr[g]);
        if (smax <= 1e-12f) {
          sv_out = 0u;
          float e = 0.0f;
          YSKN_PRIM_UNROLL
          for (int g = 0; g < kGroups; ++g) {
            r_out[g] = 0u;
            w_out[g] = 0u;
            if (need_err) e = fadd_rn(e, g_xx[g]);
          }
          return e;
        }
        sv_out = f32_to_bf16_rne(smax) & 0x7FFFu;
        const float s_vec = bf16_to_f32(sv_out);
        const float inv_svec63 = (s_vec > 0.0f) ? fdiv_rn(63.0f, s_vec) : 0.0f;
        float tot_err = 0.0f;
        YSKN_PRIM_UNROLL
        for (int g = 0; g < kGroups; ++g) {
          int ri = f32_to_i32_rn(fmul_rn(s_arr[g], inv_svec63));
          ri = (ri < 0) ? 0 : ((ri > 63) ? 63 : ri);
          r_out[g] = static_cast<uint32_t>(ri);
          const float sc_g = fmul_rn(fmul_rn(s_vec, detail::kInv63), static_cast<float>(ri));
          const float x = r[g];
          int nib = 8;
          float xh = 0.0f;
          if (sc_g > 0.0f) {
            const float u = fmul_rn(fabsf(x), fdiv_rn(1.0f, sc_g));
            const int kk = is_m4 ? detail::quant_pos_m4(u) : detail::quant_pos_g4(u);
            nib = detail::make_nib(x, kk);
            if (need_err) {
              const float cv = is_m4 ? detail::m4_pos(kk) : detail::g4_pos(kk);
              xh = fmul_rn(fmul_rn((x < 0.0f ? -1.0f : 1.0f), cv), sc_g);
            }
          }
          if (need_err) {
            const float df = fadd_rn(x, -xh);
            tot_err = fadd_rn(tot_err, detail::warp_sum32(fmul_rn(df, df)));
          }
          uint32_t w = static_cast<uint32_t>(nib) << (4 * sub8);
          w |= __shfl_xor_sync(0xffffffffu, w, 1);
          w |= __shfl_xor_sync(0xffffffffu, w, 2);
          w |= __shfl_xor_sync(0xffffffffu, w, 4);
          w_out[g] = w;
        }
        return tot_err;
      };

      err0 = eval_mode(sg4, false, try_m4, sv0, r0, w0);

      bool pick1 = false;
      if (try_m4) {
        float sm4[kGroups];
        constexpr float kM4Mults[2] = {0.92f, 1.02f};
        YSKN_PRIM_UNROLL
        for (int g = 0; g < kGroups; ++g) {
          const float amax = g_amax[g];
          if (amax <= 1e-12f) {
            sm4[g] = 0.0f;
            continue;
          }
          const float ax = fabsf(r[g]);
          const float s_base = fmul_rn(amax, 1.0f / 2.72727275f);
          float b_sc = -1.0f, b_sls = 0.0f, b_xc = 0.0f, b_cc = 0.0f;
          YSKN_PRIM_UNROLL
          for (int c = 0; c < 2; ++c) {
            const float inv_s0 = fdiv_rn(1.0f, fadd_rn(fmul_rn(s_base, kM4Mults[c]), 1e-24f));
            const int kk = detail::quant_pos_m4(fmul_rn(ax, inv_s0));
            const float cv = detail::m4_pos(kk);
            const float xc = detail::warp_sum32(fmul_rn(ax, cv));
            const float cc = detail::warp_sum32(fmul_rn(cv, cv));
            const float sls = (cc > 1e-24f) ? fdiv_rn(xc, cc) : 0.0f;
            const float score = fmul_rn(sls, xc);
            if (score > b_sc) {
              b_sc = score;
              b_sls = sls;
              b_xc = xc;
              b_cc = cc;
            }
          }
          sm4[g] = detail::pick_kmode_scale(kmode, g_xx[g], b_sls, b_xc, b_cc);
        }
        err1 = eval_mode(sm4, true, true, sv1, r1, w1);
        pick1 = (err1 < err0);
      }

      if (sub8 == 0) {
        YSKN_PRIM_UNROLL
        for (int g = 0; g < kGroups; ++g) {
          pay32[g * 4 + c8] = pick1 ? w1[g] : w0[g];
        }
      }
      out_sv_bf16 = pick1 ? sv1 : sv0;
      if (lane == 0 && dst_rg) {
        const uint32_t* rr = pick1 ? r1 : r0;
        const uint8_t m4_bit = pick1 ? 0x40u : 0x00u;
        YSKN_PRIM_UNROLL
        for (int g = 0; g < kGroups; ++g) {
          dst_rg[g] = static_cast<uint8_t>((rr[g] & 63u) | m4_bit);
        }
      }
    }
  }

  /// Convenience device wrapper that writes the canonical 64-bit packed scale header directly.
  static YSKN_PRIM_D void encode_lane_packed(
      const float (&r)[kGroups], int lane, int kmode,
      uint8_t* dst_q4, uint64_t* dst_scl_pack) noexcept {
    uint16_t sv_b = 0u;
    uint8_t rg[kGroups];
    encode_lane(r, lane, kmode, dst_q4, sv_b, rg);
    if (lane == 0 && dst_scl_pack) {
      const bool is_m4 = (rg[0] & 0x40u) != 0u;
      *dst_scl_pack = pack_header(sv_b, is_m4, rg);
    }
  }
#endif  // defined(__CUDACC__) || defined(__HIPCC__)

  // ---- Host Reference Encoder / Decoder (Bit-Exact Parity Verification) ----

  static inline void rotate_host(float x[D]) noexcept {
    for (int d = 0; d < D; ++d) x[d] *= SignPolicy::sign(d);
    yskn::prim::fwht_host<D, true>(x);
  }

  static inline void inv_rotate_host(float x[D]) noexcept {
    yskn::prim::fwht_host<D, true>(x);
    for (int d = 0; d < D; ++d) x[d] *= SignPolicy::sign(d);
  }

  static inline void encode_row_host(
      const float x[D], int kmode, uint8_t payload[kPackBytes], uint64_t& out_pack) noexcept {
    using namespace yskn::prim;
    if constexpr (ScalePol == ScalePolicy::FastMax) {
      (void)kmode;
      float gmax[kGroups];
      float vmax = 0.0f;
      for (int g = 0; g < kGroups; ++g) {
        float am = 0.0f;
        for (int i = 0; i < 32; ++i) {
          const float a = fabsf(x[g * 32 + i]);
          if (a > am) am = a;
        }
        gmax[g] = am;
        if (am > vmax) vmax = am;
      }
      const float sv_f = fmaxf(vmax / 2.734375f, 1e-12f);
      const uint16_t sv_b = f32_to_bf16_rne(sv_f) & 0x7FFFu;
      const float sv = bf16_to_f32(sv_b);

      uint8_t rg[kGroups];
      uint8_t qg[D], qm[D];
      float tg4 = 0.0f, tm4 = 0.0f;
      for (int g = 0; g < kGroups; ++g) {
        int ri = (sv > 0.0f) ? f32_to_i32_rn((gmax[g] / (2.734375f * sv)) * 63.0f) : 0;
        ri = (ri < 0) ? 0 : ((ri > 63) ? 63 : ri);
        rg[g] = static_cast<uint8_t>(ri);
        const float gscale = sv * (static_cast<float>(ri) * detail::kInv63);
        const float inv = (gscale > 0.0f) ? (1.0f / gscale) : 0.0f;
        float eg_a[32], em_a[32];
        for (int i = 0; i < 32; ++i) {
          const float xn = x[g * 32 + i] * inv;
          int q_g4 = 0;
          float best = 1e30f;
          for (int c = 0; c < 16; ++c) {
            const float e = fabsf(xn - detail::q4_g4_lut(static_cast<uint32_t>(c)));
            if (e < best) { best = e; q_g4 = c; }
          }
          int q_m4 = static_cast<int>(floorf(xn * 2.75f + 8.0f));
          q_m4 = (q_m4 < 0) ? 0 : ((q_m4 > 15) ? 15 : q_m4);
          qg[g * 32 + i] = static_cast<uint8_t>(q_g4);
          qm[g * 32 + i] = static_cast<uint8_t>(q_m4);
          const float dg = xn - detail::q4_g4_lut(static_cast<uint32_t>(q_g4));
          const float dm = xn - detail::q4_m4_lut(static_cast<uint32_t>(q_m4));
          eg_a[i] = dg * dg * (gscale * gscale);
          em_a[i] = dm * dm * (gscale * gscale);
        }
        tg4 += detail::butterfly_sum32_host(eg_a);
        tm4 += detail::butterfly_sum32_host(em_a);
      }
      const bool pick1 = (EnableTryM4 != TryM4Policy::Never) && (tm4 < tg4);
      const uint8_t* qs = pick1 ? qm : qg;
      for (int i = 0; i < kPackBytes; ++i) {
        payload[i] = static_cast<uint8_t>((qs[2 * i + 1] << 4) | qs[2 * i]);
      }
      out_pack = pack_header(sv_b, pick1, rg);
    } else {
      float sg4[kGroups], g_xx[kGroups], g_amax[kGroups];
      bool try_m4 = (EnableTryM4 == TryM4Policy::Always);
      for (int g = 0; g < kGroups; ++g) {
        const float* xg = x + g * 32;
        float xx_a[32], amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
          const float a = fabsf(xg[i]);
          if (a > amax) amax = a;
          xx_a[i] = xg[i] * xg[i];
        }
        const float xx = detail::butterfly_sum32_host(xx_a);
        g_xx[g] = xx;
        g_amax[g] = amax;
        if (amax <= 1e-12f) {
          sg4[g] = 0.0f;
          continue;
        }
        const float rms = sqrtf(xx * (1.0f / 32.0f) + 1e-24f);
        if constexpr (EnableTryM4 == TryM4Policy::PeakGated29) {
          if (amax >= 2.9f * rms) try_m4 = true;
        }
        const float s_cands[4] = {rms * 0.84f, rms * 0.96f, rms * 1.09f, rms * 1.22f};
        float best_score = -1.0f, best_sls = 0.0f, best_xc = 0.0f, best_cc = 0.0f;
        for (int c = 0; c < 4; ++c) {
          const float inv_s0 = 1.0f / (s_cands[c] + 1e-24f);
          float xc_a[32], cc_a[32];
          for (int i = 0; i < 32; ++i) {
            const float ax = fabsf(xg[i]);
            const int kk = detail::quant_pos_g4(ax * inv_s0);
            const float cv = detail::g4_pos(kk);
            xc_a[i] = ax * cv;
            cc_a[i] = cv * cv;
          }
          const float xc = detail::butterfly_sum32_host(xc_a);
          const float cc = detail::butterfly_sum32_host(cc_a);
          const float sls = (cc > 1e-24f) ? (xc / cc) : 0.0f;
          const float score = sls * xc;
          if (score > best_score) {
            best_score = score; best_sls = sls; best_xc = xc; best_cc = cc;
          }
        }
        sg4[g] = detail::pick_kmode_scale(kmode, xx, best_sls, best_xc, best_cc);
      }

      auto eval_mode = [&](const float s_arr[kGroups], bool is_m4,
                           uint16_t& sv_out, uint8_t r_out[kGroups], uint32_t w_out[kGroups * 4]) -> float {
        float smax = 0.0f;
        for (int g = 0; g < kGroups; ++g) if (s_arr[g] > smax) smax = s_arr[g];
        if (smax <= 1e-12f) {
          sv_out = 0u;
          for (int g = 0; g < kGroups; ++g) r_out[g] = 0u;
          for (int c = 0; c < kGroups * 4; ++c) w_out[c] = 0u;
          float e = 0.0f;
          for (int g = 0; g < kGroups; ++g) e += g_xx[g];
          return e;
        }
        sv_out = f32_to_bf16_rne(smax) & 0x7FFFu;
        const float s_vec = bf16_to_f32(sv_out);
        const float inv_svec63 = 63.0f / s_vec;
        float tot_err = 0.0f;
        for (int g = 0; g < kGroups; ++g) {
          int ri = f32_to_i32_rn(s_arr[g] * inv_svec63);
          ri = (ri < 0) ? 0 : ((ri > 63) ? 63 : ri);
          r_out[g] = static_cast<uint8_t>(ri);
          const float sc_g = (s_vec * detail::kInv63) * static_cast<float>(ri);
          const float inv_sc = (sc_g > 0.0f) ? (1.0f / sc_g) : 0.0f;
          float err_a[32];
          uint32_t gw[4] = {0u, 0u, 0u, 0u};
          for (int i = 0; i < 32; ++i) {
            const float xi = x[g * 32 + i];
            int nib = 8;
            float xh = 0.0f;
            if (sc_g > 0.0f) {
              const float u = fabsf(xi) * inv_sc;
              const int kk = is_m4 ? detail::quant_pos_m4(u) : detail::quant_pos_g4(u);
              nib = detail::make_nib(xi, kk);
              xh = (xi < 0.0f ? -1.0f : 1.0f) * (is_m4 ? detail::m4_pos(kk) : detail::g4_pos(kk)) * sc_g;
            }
            gw[i >> 3] |= static_cast<uint32_t>(nib) << (4 * (i & 7));
            const float df = xi - xh;
            err_a[i] = df * df;
          }
          for (int c = 0; c < 4; ++c) w_out[g * 4 + c] = gw[c];
          tot_err += detail::butterfly_sum32_host(err_a);
        }
        return tot_err;
      };

      uint16_t sv0 = 0u, sv1 = 0u;
      uint8_t r0[kGroups], r1[kGroups];
      uint32_t w0[kGroups * 4], w1[kGroups * 4];
      const float e0 = eval_mode(sg4, false, sv0, r0, w0);

      bool pick1 = false;
      if (try_m4) {
        float sm4[kGroups];
        constexpr float kM4Mults[2] = {0.92f, 1.02f};
        for (int g = 0; g < kGroups; ++g) {
          if (g_amax[g] <= 1e-12f) { sm4[g] = 0.0f; continue; }
          const float* xg = x + g * 32;
          const float s_base = g_amax[g] * (1.0f / 2.72727275f);
          float b_sc = -1.0f, b_sls = 0.0f, b_xc = 0.0f, b_cc = 0.0f;
          for (int c = 0; c < 2; ++c) {
            const float inv_s0 = 1.0f / (s_base * kM4Mults[c] + 1e-24f);
            float xc_a[32], cc_a[32];
            for (int i = 0; i < 32; ++i) {
              const float ax = fabsf(xg[i]);
              const int kk = detail::quant_pos_m4(ax * inv_s0);
              const float cv = detail::m4_pos(kk);
              xc_a[i] = ax * cv;
              cc_a[i] = cv * cv;
            }
            const float xc = detail::butterfly_sum32_host(xc_a);
            const float cc = detail::butterfly_sum32_host(cc_a);
            const float sls = (cc > 1e-24f) ? (xc / cc) : 0.0f;
            const float score = sls * xc;
            if (score > b_sc) {
              b_sc = score; b_sls = sls; b_xc = xc; b_cc = cc;
            }
          }
          sm4[g] = detail::pick_kmode_scale(kmode, g_xx[g], b_sls, b_xc, b_cc);
        }
        const float e1 = eval_mode(sm4, true, sv1, r1, w1);
        pick1 = (e1 < e0);
      }

      std::memcpy(payload, pick1 ? w1 : w0, kPackBytes);
      out_pack = pack_header(pick1 ? sv1 : sv0, pick1, pick1 ? r1 : r0);
    }
  }

  static inline void decode_row_host(const uint8_t payload[kPackBytes], uint64_t pack, float out[D]) noexcept {
    for (int d = 0; d < D; ++d) {
      out[d] = decode_elem(payload, pack, d);
    }
  }
};

// Exact per-engine instantiations (0-ULP bit-identical to each engine's existing RotG4 codec):
using RotG4Qwen35 = RotG4Codec<256, LegacySignHash, TryM4Policy::Always,      ScalePolicy::LsSearch, DecodePolicy::PlutBf16>;
using RotG4Gemma4 = RotG4Codec<256, LegacySignHash, TryM4Policy::Always,      ScalePolicy::LsSearch, DecodePolicy::PlutBf16>;
using RotG4Ink2   = RotG4Codec<128, LegacySignHash, TryM4Policy::PeakGated29, ScalePolicy::LsSearch, DecodePolicy::PolyDeg7>;
using RotG4Qwen4  = RotG4Codec<256, Qwen4SignHash,  TryM4Policy::Always,      ScalePolicy::FastMax,  DecodePolicy::LutF32>;

}  // namespace yskn::kv
