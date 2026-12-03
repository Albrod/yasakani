// SPDX-License-Identifier: Apache-2.0
// RotG4-128 KV cache encoding and reading; the same code runs in CUDA and the block emulator.
KINL unsigned kv_bits(float x) {
#if defined(__CUDA_ARCH__)
  return __float_as_uint(x);
#else
  unsigned bits;
  memcpy(&bits, &x, sizeof(bits));
  return bits;
#endif
}
KINL u16 kv_bfloat(float x) {
  unsigned u = kv_bits(x);
  return (u16)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
KINL int kv_rne(float x) {  // nonnegative and small
  int i = (int)x;
  float f = x - (float)i;
  return i + (f > 0.5f || (f == 0.5f && (i & 1)));
}
#include "ink2_kv_rotg4.inc"

// Store one already-rotated 128-dim KV head (held across the warp as v[g] at dim g*32 + lane)
// into RotG4-128 cold storage (64 B payload + 8 B u64 scale) and BF16 near_k/near_v (sinks + hot ring).
KINL void kv_store_rotg4(KCTXP const KvStorage& k, int isv, int pos, int slot, int nkv, int hk, const float v[4]) {
  const int lane = KTID & 31;
  const int C = nkv * 128;
  int near_slot = -1;
  if (pos < k.sinks) {
    near_slot = pos;
  } else if (k.hot_slots) {
    int h = pos % k.hot_slots;
    if (!isv && hk == 0 && lane == 0) k.tags[h] = pos + 1;
    near_slot = k.sinks + h;
  }
  if (near_slot >= 0) {
    u16* np = (isv ? k.near_v : k.near_k) + (size_t)near_slot * C + hk * 128;
    KUNROLL
    for (int g = 0; g < 4; ++g) np[g * 32 + lane] = kv_bfloat(v[g]);
  }

  float sg4[4], g_xx[4], g_amax[4];
  bool try_m4 = false;  // warp-uniform: only evaluate MidRise16 when peak/rms >= 2.9 in any group
  KUNROLL
  for (int g = 0; g < 4; ++g) {
    const float x = v[g];
    const float ax = fabsf(x);
    const float xx = rotg4_wsum(KCTXA x * x);
    const float amax = rotg4_wmax(KCTXA ax);
    g_xx[g] = xx;
    g_amax[g] = amax;
    if (amax <= 1.0e-12f) {
      sg4[g] = 0.0f;
      continue;
    }
    const float rms = sqrtf(xx * (1.0f / 32.0f) + 1.0e-24f);
    if (amax >= 2.9f * rms) try_m4 = true;
    const float s_cands[4] = {rms * 0.84f, rms * 0.96f, rms * 1.09f, rms * 1.22f};
    float best_score = -1.0f, best_sls = 0.0f;
    KUNROLL
    for (int c = 0; c < 4; ++c) {
      const float inv_s0 = 1.0f / (s_cands[c] + 1.0e-24f);
      const int kk = rotg4_quant_pos_g4(ax * inv_s0);
      const float cv = rotg4_g4_pos(kk);
      const float xc = rotg4_wsum(KCTXA ax * cv);
      const float cc = rotg4_wsum(KCTXA cv * cv);
      const float sls = (cc > 1.0e-24f) ? (xc / cc) : 0.0f;
      const float score = sls * xc;
      if (score > best_score) {
        best_score = score;
        best_sls = sls;
      }
    }
    sg4[g] = best_sls;
  }

  const int sub8 = lane & 7;
  const int c8 = lane >> 3;
  u16 sv0 = 0, sv1 = 0;
  unsigned r0[4] = {}, r1[4] = {}, w0[4] = {}, w1[4] = {};
  float err0 = 0.0f, err1 = 0.0f;

  // Mode 0: Gauss4
  {
    const float smax = fmaxf(fmaxf(sg4[0], sg4[1]), fmaxf(sg4[2], sg4[3]));
    if (smax <= 1.0e-12f) {
      sv0 = 0;
      KUNROLL
      for (int g = 0; g < 4; ++g) {
        r0[g] = 0;
        w0[g] = 0;
        err0 += g_xx[g];
      }
    } else {
      sv0 = (u16)(kv_bfloat(smax) & 0x7FFFu);
      const float s_vec = k_bf(sv0);
      const float inv_svec63 = (s_vec > 0.0f) ? (63.0f / s_vec) : 0.0f;
      KUNROLL
      for (int g = 0; g < 4; ++g) {
        int r = kv_rne(sg4[g] * inv_svec63);
        if (r < 0) r = 0;
        else if (r > 63) r = 63;
        r0[g] = (unsigned)r;
        const float sc_g = (s_vec * ROTG4_INV63) * (float)r;
        const float x = v[g];
        int nib = 8;
        float xh = 0.0f;
        if (sc_g > 0.0f) {
          const int kk = rotg4_quant_pos_g4(fabsf(x) * (1.0f / sc_g));
          nib = rotg4_make_nib(x, kk);
          if (try_m4) xh = ((x < 0.0f) ? -1.0f : 1.0f) * rotg4_g4_pos(kk) * sc_g;
        }
        if (try_m4) {
          const float df = x - xh;
          err0 += rotg4_wsum(KCTXA df * df);
        }
        unsigned w = ((unsigned)nib) << (4 * sub8);
        w |= KSHFL_XOR_U(w, 1);
        w |= KSHFL_XOR_U(w, 2);
        w |= KSHFL_XOR_U(w, 4);
        w0[g] = w;
      }
    }
  }

  // Mode 1: Adaptive MidRise16 (peak-ratio gated: skipped for ~95% smooth WHT blocks)
  bool pick1 = false;
  if (try_m4) {
    float sm4[4];
    KUNROLL
    for (int g = 0; g < 4; ++g) {
      const float amax = g_amax[g];
      if (amax <= 1.0e-12f) {
        sm4[g] = 0.0f;
        continue;
      }
      const float ax = fabsf(v[g]);
      const float s_base = amax * (1.0f / 2.72727275f);
      const float m4_mults[2] = {0.92f, 1.02f};
      float b_sc = -1.0f, b_sls = 0.0f;
      KUNROLL
      for (int c = 0; c < 2; ++c) {
        const float inv_s0 = 1.0f / (s_base * m4_mults[c] + 1.0e-24f);
        const int kk = rotg4_quant_pos_m4(ax * inv_s0);
        const float cv = rotg4_m4_pos(kk);
        const float xc = rotg4_wsum(KCTXA ax * cv);
        const float cc = rotg4_wsum(KCTXA cv * cv);
        const float sls = (cc > 1.0e-24f) ? (xc / cc) : 0.0f;
        const float score = sls * xc;
        if (score > b_sc) {
          b_sc = score;
          b_sls = sls;
        }
      }
      sm4[g] = b_sls;
    }

    const float smax = fmaxf(fmaxf(sm4[0], sm4[1]), fmaxf(sm4[2], sm4[3]));
    if (smax <= 1.0e-12f) {
      sv1 = 0;
      KUNROLL
      for (int g = 0; g < 4; ++g) {
        r1[g] = 0;
        w1[g] = 0;
        err1 += g_xx[g];
      }
    } else {
      sv1 = (u16)(kv_bfloat(smax) & 0x7FFFu);
      const float s_vec = k_bf(sv1);
      const float inv_svec63 = (s_vec > 0.0f) ? (63.0f / s_vec) : 0.0f;
      KUNROLL
      for (int g = 0; g < 4; ++g) {
        int r = kv_rne(sm4[g] * inv_svec63);
        if (r < 0) r = 0;
        else if (r > 63) r = 63;
        r1[g] = (unsigned)r;
        const float sc_g = (s_vec * ROTG4_INV63) * (float)r;
        const float x = v[g];
        int nib = 8;
        float xh = 0.0f;
        if (sc_g > 0.0f) {
          const int kk = rotg4_quant_pos_m4(fabsf(x) * (1.0f / sc_g));
          nib = rotg4_make_nib(x, kk);
          xh = ((x < 0.0f) ? -1.0f : 1.0f) * rotg4_m4_pos(kk) * sc_g;
        }
        const float df = x - xh;
        err1 += rotg4_wsum(KCTXA df * df);
        unsigned w = ((unsigned)nib) << (4 * sub8);
        w |= KSHFL_XOR_U(w, 1);
        w |= KSHFL_XOR_U(w, 2);
        w |= KSHFL_XOR_U(w, 4);
        w1[g] = w;
      }
    }
    pick1 = (err1 < err0);
  }
  unsigned* pay = (unsigned*)((isv ? k.value : k.key) + ((size_t)slot * nkv + hk) * 64);
  if (sub8 == 0) {
    KUNROLL
    for (int g = 0; g < 4; ++g) pay[g * 4 + c8] = pick1 ? w1[g] : w0[g];
  }
  if (lane == 0) {
    u64 pack = (u64)(pick1 ? sv1 : sv0) | (pick1 ? (1ull << 15) : 0ull);
    const unsigned* rr = pick1 ? r1 : r0;
    pack |= ((u64)(rr[0] & 63u)) << 16;
    pack |= ((u64)(rr[1] & 63u)) << 22;
    pack |= ((u64)(rr[2] & 63u)) << 28;
    pack |= ((u64)(rr[3] & 63u)) << 34;
    (isv ? k.vs : k.ks)[(size_t)slot * nkv + hk] = pack;
  }
}

// Use the logical query position to choose precision. The larger physical ring
// preserves the previous tail while a pass writes future rows or rolls back.
KINL int kv_near(const KvStorage& k, int t, int pos) {
  if (t < k.sinks) return t;
  if (!k.hot_slots || t <= pos - k.hot) return -1;
  int slot = t % k.hot_slots;
  return k.tags[slot] == t + 1 ? k.sinks + slot : -1;
}
KINL KF4 kv_bf4(const u16* p) {
  u64 v = KLOAD64(p);
  KF4 a;
  a.x = k_bf((u16)v); a.y = k_bf((u16)(v >> 16));
  a.z = k_bf((u16)(v >> 32)); a.w = k_bf((u16)(v >> 48));
  return a;
}
// Four adjacent values at column col of cache slot `slot`: FP32 from fp, else rotated BF16 near copy or RotG4-128.
KINL KF4 kv_read4(const KvStorage& k, const float* fp, int isv, int slot, int near_slot, int C, int col) {
  if (k.mode == INK2_KV_FP32) return KLOADF4(fp + (size_t)slot * C + col);
  if (near_slot >= 0)
    return kv_bf4((isv ? k.near_v : k.near_k) + (size_t)near_slot * C + col);
  return rotg4_read4(isv ? k.value : k.key, isv ? k.vs : k.ks, slot, C, col);
}
