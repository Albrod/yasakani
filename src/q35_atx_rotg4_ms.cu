// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
//
// Multi-stream RotG4 attention kernel (`q35_atxpk3_rotg4_ms_kernel`) in its own
// translation unit so single-request kernel code generation in `q35_atx_kvx.cu`
// remains completely unchanged.
#define YSKN_ROTG4_MS_TU 1
#include "q35_atx_kvx.cu"

namespace yskn {
#ifdef KVX_ROTG4

namespace {

template <int TPC>
__device__ __forceinline__ R4Row r4_row_ms(
    const Q35AtxKvxArgs& U, const Q35RotG4Ms& X, int base, bool has_ring,
    int t0, int tile, int gi, int h, int kvh, int split) {
  const Q35AttnArgs& A = U.a;
  constexpr int G = Q35_NH / Q35_KVH;
  R4Row r;
  const int i = 16 * tile + gi + 8 * h;
  r.tk = t0 + i / G;
  r.hd = kvh * G + i % G;
  r.v  = (i < G * TPC) && (r.tk < A.M);
  if (r.v) r.v = (X.ms.tl[t0] % TPC == 0) && (X.ms.tl[r.tk] == X.ms.tl[t0] + (r.tk - t0));
  const int dp = r.v ? X.ms.tl[r.tk] : -1;
  r.len = r.v ? (base + dp + 1) : 0;
  r.own = base + dp;
  const int S = (A.splits_short > 0 && r.len < A.long_len) ? A.splits_short : A.splits;
  r.act = r.v && (split < S);
  if (r.v && has_ring) {
    const int qb = (r.len - 1) >> U.local_shift;
    r.loc_thr = (qb > 1) ? ((qb - 1) << U.local_shift) : 0;
  } else {
    r.loc_thr = 0x7fffffff;
  }
  int hi = 0;
  kvx_split_bounds(r.len, S, split, r.loc_thr, has_ring, r.lo, hi);
  r.ph    = max(r.lo, min(hi, r.len - 1));
  r.self_ = r.v && (r.lo <= r.len - 1) && (r.len - 1 < hi);
  return r;
}

template <int RT, int WPT, int NST, bool SKEW, int XW>
__global__ void __launch_bounds__((RT * WPT + XW) * 32, 1)
q35_atxpk3_rotg4_ms_kernel(Q35AtxKvxArgs U, Q35RotG4Ms X) {
  constexpr int TPC = (16 * RT) / 6;
  constexpr int JW  = 4 / WPT;
  constexpr int NB  = 32 / WPT;
  constexpr int NWM = RT * WPT;
  constexpr int NW  = NWM + XW;
  constexpr int D   = R4_D;

  static_assert(RT == 1 && WPT == 4 && NST == 3 && SKEW && XW == 4, "MS RotG4 uses 1x4 + 4 converter warps");
  static_assert(r4_pk3_smem<NST>() + r4_static_smem<RT>() <= 101376, "SMEM exceeds 99 KB limit");

  const Q35AttnArgs& A = U.a;
  extern __shared__ __align__(16) uint16_t usm[];
  __shared__ int s_lo, s_hi, s_tmin, s_tmax;
  __shared__ float2 x_mx[RT][4][32];
  __shared__ float2 x_sm[RT][4][32];
  __shared__ uint2  x_p[RT][4][32];

  const int t0    = (int)blockIdx.x;
  const int split = blockIdx.y;
  const int kvh   = blockIdx.z;
  const int warp  = threadIdx.x >> 5;
  const int lane  = threadIdx.x & 31;
  const int tile  = warp / WPT;
  const int part  = warp % WPT;
  const int gi    = lane >> 2;
  const int tig   = lane & 3;
  const bool early = (A.early != 0);
  const bool is_compute = (warp < NWM);
  const bool grpB = (warp >> 2) == 1;
  constexpr int NCONV = 128;
  const int cid = threadIdx.x - 128;

  uint16_t* const vt_b  = usm;
  uint8_t*  const stg   = reinterpret_cast<uint8_t*>(vt_b + 2 * R4_KT * D);
  uint64_t* const s_scl = reinterpret_cast<uint64_t*>(stg + (size_t)NST * R4_SREG);
  float*    const vsc2  = reinterpret_cast<float*>(s_scl + (size_t)NST * 2 * R4_KT);
  uint32_t* const plut  = reinterpret_cast<uint32_t*>(vsc2 + 2 * R4_KT);

  r4_init_plut(plut);

  if (!early) { pdl_wait(); pdl_trigger(); }
  const int base = X.ms.pos[t0] - X.ms.tl[t0];
  const int msl  = X.ms.slot[t0];
  const size_t kvh_off_pay  = (size_t)kvh * A.max_ctx * R4_PB;
  const size_t kvh_off_scl  = (size_t)kvh * A.max_ctx * 4;
  const size_t kvh_off_sink = (size_t)kvh * U.sink_cap * D;
  const size_t kvh_off_ring = (size_t)kvh * U.ring_cap * D;

  const uint8_t*  const kpg     = X.kp[msl]       + kvh_off_pay;
  const uint8_t*  const vpg     = X.vp[msl]       + kvh_off_pay;
  const uint16_t* const ksg     = X.kps_bf16[msl] + kvh_off_scl;
  const uint16_t* const vsg     = X.vps_bf16[msl] + kvh_off_scl;
  const uint16_t* const ksink_h = (X.ksink && X.ksink[msl]) ? (X.ksink[msl] + kvh_off_sink) : nullptr;
  const uint16_t* const vsink_h = (X.vsink && X.vsink[msl]) ? (X.vsink[msl] + kvh_off_sink) : nullptr;
  const uint16_t* const kring_h = (X.kring && X.kring[msl]) ? (X.kring[msl] + kvh_off_ring) : nullptr;
  const uint16_t* const vring_h = (X.vring && X.vring[msl]) ? (X.vring[msl] + kvh_off_ring) : nullptr;
  const bool has_ring = (U.local_shift > 0 && kring_h != nullptr);

  R4Row r0_init{}, r1_init{};
  if (is_compute) {
    r0_init = r4_row_ms<TPC>(U, X, base, has_ring, t0, tile, gi, 0, kvh, split);
    r1_init = r4_row_ms<TPC>(U, X, base, has_ring, t0, tile, gi, 1, kvh, split);
  }
  if (!__syncthreads_or(r0_init.act || r1_init.act)) {
    if (early) { pdl_wait(); pdl_trigger(); }
    return;
  }

  if (threadIdx.x == 0) { s_tmin = 0x7fffffff; s_tmax = 0; }
  __syncthreads();
  if (has_ring) {
    if (r0_init.v) { atomicMin(&s_tmin, r0_init.loc_thr); atomicMax(&s_tmax, r0_init.loc_thr); }
    if (r1_init.v) { atomicMin(&s_tmin, r1_init.loc_thr); atomicMax(&s_tmax, r1_init.loc_thr); }
  } else if (threadIdx.x == 0) {
    s_tmin = 0x7fffffff; s_tmax = 0x7fffffff;
  }
  __syncthreads();
  const int tmin_cta = s_tmin;
  const int tmax_cta = s_tmax;
  const int n_phases = (tmin_cta == tmax_cta) ? 1 : 2;

  unsigned qa[16][4];

  for (int phase = 0; phase < n_phases; ++phase) {
    const int  phase_thr = (phase == 0) ? tmin_cta : tmax_cta;
    const bool early_p   = early && (phase == 0);

    R4Row rp0{}, rp1{};
    if (is_compute) {
      rp0 = r4_row_ms<TPC>(U, X, base, has_ring, t0, tile, gi, 0, kvh, split);
      rp1 = r4_row_ms<TPC>(U, X, base, has_ring, t0, tile, gi, 1, kvh, split);
    }
    const bool vrow0 = is_compute && rp0.v && (n_phases == 1 || rp0.loc_thr == phase_thr);
    const bool vrow1 = is_compute && rp1.v && (n_phases == 1 || rp1.loc_thr == phase_thr);
    const int lo0 = vrow0 ? rp0.lo : 0;
    const int ph0 = vrow0 ? rp0.ph : 0;
    const int lo1 = vrow1 ? rp1.lo : 0;
    const int ph1 = vrow1 ? rp1.ph : 0;

    if (threadIdx.x == 0) { s_lo = 0x7fffffff; s_hi = 0; }
    __syncthreads();
    if (vrow0 && ph0 > lo0) { atomicMin(&s_lo, lo0); atomicMax(&s_hi, ph0); }
    if (vrow1 && ph1 > lo1) { atomicMin(&s_lo, lo1); atomicMax(&s_hi, ph1); }
    __syncthreads();

    const int klo    = s_lo;
    const int khi    = s_hi;
    const int tbeg   = (khi > klo) ? (klo / R4_KT) * R4_KT : 0;
    const int ntiles = (khi > klo) ? (khi - tbeg + R4_KT - 1) / R4_KT : 0;

    auto tile_is_ring = [&](int t_idx) -> bool {
      if (kring_h == nullptr) return false;
      const int k0 = tbeg + t_idx * R4_KT;
      return (k0 >= phase_thr) && (U.sink_n == 0 || k0 >= U.sink_n);
    };

    auto load_tile = [&](int t_idx, int pt) {
      if (tile_is_ring(t_idx)) return;
      const int k0 = tbeg + t_idx * R4_KT;
      const int st = t_idx % NST;
      uint8_t*  const sb = stg   + (size_t)st * R4_SREG;
      uint64_t* const sc = s_scl + (size_t)st * 2 * R4_KT;
      auto mine = [&](int kidx) { return pt == 0 || (pt == 1 ? kidx < base : kidx >= base); };

      for (int c = threadIdx.x; c < 2 * R4_KT * 8; c += blockDim.x) {
        const int kv    = c >> 8;
        const int key   = (c >> 3) & 31;
        const int g     = c & 7;
        const int kidx  = k0 + key;
        const int dst_g = kv ? g : (g ^ (key & 7));
        uint8_t* const dst = sb + (kv ? R4_KREG : 0) + (size_t)key * R4_PB + (dst_g << 4);
        if (kidx >= klo && kidx < khi && (U.sink_n == 0 || kidx >= U.sink_n)) {
          if (mine(kidx)) kvx_cp16(dst, (kv ? vpg : kpg) + (size_t)kidx * R4_PB + (g << 4));
        } else if (pt != 2) {
          *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      for (int c = threadIdx.x; c < 2 * R4_KT; c += blockDim.x) {
        const int kv   = c >> 5;
        const int key  = c & 31;
        const int kidx = k0 + key;
        uint64_t* const dst = sc + kv * R4_KT + key;
        if (kidx >= klo && kidx < khi && (U.sink_n == 0 || kidx >= U.sink_n)) {
          if (mine(kidx)) kvx_cp8(dst, (kv ? vsg : ksg) + (size_t)kidx * 4);
        } else if (pt != 2) {
          *dst = 0ull;
        }
      }
    };

    auto convert_v = [&](int t_idx) {
      const int b  = t_idx & 1;
      const int k0 = tbeg + t_idx * R4_KT;
      uint16_t* const vbuf  = vt_b + (size_t)b * R4_KT * D;
      float*    const vsc_b = vsc2 + (size_t)b * R4_KT;
      const bool is_ring  = tile_is_ring(t_idx);
      const bool has_sink = (U.sink_n > 0 && vsink_h != nullptr && k0 < U.sink_n);
      const int st = t_idx % NST;
      const uint8_t*  const sv = stg   + (size_t)st * R4_SREG + R4_KREG;
      const uint64_t* const vs = s_scl + (size_t)st * 2 * R4_KT + R4_KT;

      if (!is_ring && !has_sink) {
        for (int idx = cid; idx < R4_KT * 32; idx += NCONV) {
          const int key = idx >> 5;
          const int c   = idx & 31;
          const uint64_t pk = vs[key];
          const uint32_t* tab = plut + (((pk >> 15) & 1u) << 8);
          const unsigned rg_bf2 = R4_RG_BF2[(pk >> (16 + 6 * (c >> 2))) & 63ull];
          const uint32_t w32 = reinterpret_cast<const uint32_t*>(sv + (size_t)key * R4_PB)[c];
          const uint4 u4 = make_uint4(
              r4_hmul2(tab[ w32        & 0xFFu], rg_bf2),
              r4_hmul2(tab[(w32 >>  8) & 0xFFu], rg_bf2),
              r4_hmul2(tab[(w32 >> 16) & 0xFFu], rg_bf2),
              r4_hmul2(tab[(w32 >> 24) & 0xFFu], rg_bf2));
          uint16_t* const row = vbuf + (size_t)key * D;
          *reinterpret_cast<uint4*>(row + 8 * (c ^ (key & 7))) = u4;
        }
        for (int key = cid; key < R4_KT; key += NCONV) {
          vsc_b[key] = r4_scale_base(vs[key], 1.0f);
        }
      } else {
        const int r0 = (vring_h != nullptr) ? (k0 % U.ring_cap) : 0;
        for (int idx = cid; idx < R4_KT * 32; idx += NCONV) {
          const int key  = idx >> 5;
          const int c    = idx & 31;
          const int kidx = k0 + key;
          uint4 u4;
          if (kidx < klo || kidx >= khi) {
            u4 = make_uint4(0u, 0u, 0u, 0u);
          } else if (has_sink && kidx < U.sink_n) {
            u4 = __ldg(reinterpret_cast<const uint4*>(vsink_h + (size_t)kidx * D + 8 * c));
          } else if (is_ring || (vring_h != nullptr && kidx >= phase_thr)) {
            u4 = __ldg(reinterpret_cast<const uint4*>(vring_h + (size_t)(r0 + key) * D + 8 * c));
          } else {
            const uint64_t pk = vs[key];
            const uint32_t* tab = plut + (((pk >> 15) & 1u) << 8);
            const unsigned rg_bf2 = R4_RG_BF2[(pk >> (16 + 6 * (c >> 2))) & 63ull];
            const uint32_t w32 = reinterpret_cast<const uint32_t*>(sv + (size_t)key * R4_PB)[c];
            u4 = make_uint4(
                r4_hmul2(tab[ w32        & 0xFFu], rg_bf2),
                r4_hmul2(tab[(w32 >>  8) & 0xFFu], rg_bf2),
                r4_hmul2(tab[(w32 >> 16) & 0xFFu], rg_bf2),
                r4_hmul2(tab[(w32 >> 24) & 0xFFu], rg_bf2));
          }
          uint16_t* const row = vbuf + (size_t)key * D;
          *reinterpret_cast<uint4*>(row + 8 * (c ^ (key & 7))) = u4;
        }
        for (int key = cid; key < R4_KT; key += NCONV) {
          const int kidx = k0 + key;
          if (kidx < klo || kidx >= khi) vsc_b[key] = 0.0f;
          else if ((has_sink && kidx < U.sink_n) || is_ring || (vring_h != nullptr && kidx >= phase_thr)) vsc_b[key] = 1.0f;
          else vsc_b[key] = r4_scale_base(vs[key], 1.0f);
        }
      }
    };

    if (0 < ntiles) load_tile(0, early_p ? 1 : 0);
    kvx_commit();
    if (early_p) {
      pdl_wait(); pdl_trigger();
      if (0 < ntiles) load_tile(0, 2);
      kvx_commit();
    }
    #pragma unroll
    for (int p = 1; p < NST; ++p) {
      if (p < ntiles) load_tile(p, 0);
      kvx_commit();
    }
    if (phase == 0 && is_compute) {
      const unsigned* q0 = reinterpret_cast<const unsigned*>(
          A.q16 + ((size_t)(rp0.v ? rp0.tk : 0) * Q35_NH + rp0.hd) * D);
      const unsigned* q1 = reinterpret_cast<const unsigned*>(
          A.q16 + ((size_t)(rp1.v ? rp1.tk : 0) * Q35_NH + rp1.hd) * D);
      #pragma unroll
      for (int ks = 0; ks < 16; ++ks) {
        qa[ks][0] = rp0.v ? q0[ks * 8 + tig]     : 0u;
        qa[ks][1] = rp1.v ? q1[ks * 8 + tig]     : 0u;
        qa[ks][2] = rp0.v ? q0[ks * 8 + 4 + tig] : 0u;
        qa[ks][3] = rp1.v ? q1[ks * 8 + 4 + tig] : 0u;
      }
    }
    kvx_waitn<NST - 1>();
    __syncthreads();

    const bool busy = is_compute && __any_sync(0xffffffffu, vrow0 || vrow1);
    float o[NB][4];
    #pragma unroll
    for (int n = 0; n < NB; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
    float s[JW][4], c0 = 1.f, c1 = 1.f;

    for (int t = 0; t <= ntiles; ++t) {
      __syncthreads();
      if (grpB && t < ntiles) convert_v(t);

      if (busy && t >= 1) {
        float r0s = 0.f, r1s = 0.f;
        #pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
          const float2 q = x_sm[tile][jj][lane];
          r0s += q.x; r1s += q.y;
        }
        r0s += __shfl_xor_sync(0xffffffffu, r0s, 1);
        r0s += __shfl_xor_sync(0xffffffffu, r0s, 2);
        r1s += __shfl_xor_sync(0xffffffffu, r1s, 1);
        r1s += __shfl_xor_sync(0xffffffffu, r1s, 2);
        l0 = l0 * c0 + r0s;
        l1 = l1 * c1 + r1s;
        if (__any_sync(0xffffffffu, c0 != 1.f || c1 != 1.f)) {
          #pragma unroll
          for (int n = 0; n < NB; ++n) {
            o[n][0] *= c0; o[n][1] *= c0;
            o[n][2] *= c1; o[n][3] *= c1;
          }
        }
        const uint16_t* const vs = vt_b + (size_t)((t - 1) & 1) * R4_KT * D;
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
          const uint2 pA = x_p[tile][2 * kk][lane];
          const uint2 pB = x_p[tile][2 * kk + 1][lane];
          const unsigned pa[4] = {pA.x, pA.y, pB.x, pB.y};
          #pragma unroll
          for (int q = 0; q < NB / 2; ++q) {
            const int np = (NB / 2) * part + q;
            unsigned bb[4];
            const int r = 16 * kk + ((lane >> 3) & 1) * 8 + (lane & 7);
            const int c = 2 * np + (lane >> 4);
            kvx_ldm4t(bb, vs + r * D + 8 * (c ^ (r & 7)));
            kvx_atx_mma_bf16(o[2 * q],     pa, bb[0], bb[1]);
            kvx_atx_mma_bf16(o[2 * q + 1], pa, bb[2], bb[3]);
          }
        }
      }

      if (t == ntiles) break;

      if (busy) {
        const int kt0 = tbeg + t * R4_KT;
        const bool is_ring  = tile_is_ring(t);
        const bool has_sink = (U.sink_n > 0 && ksink_h != nullptr && kt0 < U.sink_n);
        const int st = t % NST;
        const uint8_t*  const sk   = stg   + (size_t)st * R4_SREG;
        const uint64_t* const kscl = s_scl + (size_t)st * 2 * R4_KT;

        if (!is_ring && !has_sink) {
          #pragma unroll
          for (int w = 0; w < JW; ++w) {
            const int j = JW * part + w;
            const uint8_t*  const krow  = sk + (size_t)(8 * j + gi) * R4_PB;
            const uint64_t pk_in        = kscl[8 * j + gi];
            const uint32_t* const tab_k = plut + (((pk_in >> 15) & 1u) << 8);
            s[w][0] = s[w][1] = s[w][2] = s[w][3] = 0.f;
            #pragma unroll
            for (int g = 0; g < 8; ++g) {
              const unsigned rg_bf2 = R4_RG_BF2[(pk_in >> (16 + 6 * g)) & 63ull];
              const uint8_t* const kp = krow + ((g ^ gi) << 4);
              const unsigned b00 = r4_hmul2(tab_k[kp[tig]],      rg_bf2);
              const unsigned b01 = r4_hmul2(tab_k[kp[4 + tig]],  rg_bf2);
              const unsigned b10 = r4_hmul2(tab_k[kp[8 + tig]],  rg_bf2);
              const unsigned b11 = r4_hmul2(tab_k[kp[12 + tig]], rg_bf2);
              kvx_atx_mma_bf16(s[w], qa[2 * g + 0], b00, b01);
              kvx_atx_mma_bf16(s[w], qa[2 * g + 1], b10, b11);
            }
            const float sv0 = r4_scale_base(kscl[8 * j + 2 * tig],     0.0625f);
            const float sv1 = r4_scale_base(kscl[8 * j + 2 * tig + 1], 0.0625f);
            s[w][0] = __fmul_rn(s[w][0], sv0);
            s[w][1] = __fmul_rn(s[w][1], sv1);
            s[w][2] = __fmul_rn(s[w][2], sv0);
            s[w][3] = __fmul_rn(s[w][3], sv1);
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
              const int kk = 8 * j + 2 * tig + (c & 1), key = kt0 + kk, h = c >> 1;
              s[w][c] = (key >= (h ? lo1 : lo0) && key < (h ? ph1 : ph0)) ? s[w][c] : -__int_as_float(0x7f800000u);
            }
            x_mx[tile][j][lane] = make_float2(fmaxf(s[w][0], s[w][1]), fmaxf(s[w][2], s[w][3]));
          }
        } else {
          const int r0 = (kring_h != nullptr) ? (kt0 % U.ring_cap) : 0;
          #pragma unroll
          for (int w = 0; w < JW; ++w) {
            const int j = JW * part + w;
            const int kin = kt0 + 8 * j + gi;
            const bool in_sink  = has_sink && (kin < U.sink_n);
            const bool in_ring  = !in_sink && (is_ring || (kring_h != nullptr && kin >= phase_thr));
            const bool in_bf16  = in_sink || in_ring;
            const bool in_valid = (kin >= klo && kin < khi);
            const uint32_t* const kbf32 = in_sink
                ? reinterpret_cast<const uint32_t*>(ksink_h + (size_t)kin * D)
                : (in_ring ? reinterpret_cast<const uint32_t*>(kring_h + (size_t)(r0 + 8 * j + gi) * D) : nullptr);
            const uint8_t*  const krow_q = sk + (size_t)(8 * j + gi) * R4_PB;
            const uint64_t pk_in = in_bf16 ? 0ull : kscl[8 * j + gi];
            const uint32_t* const tab_q  = plut + (((pk_in >> 15) & 1u) << 8);
            s[w][0] = s[w][1] = s[w][2] = s[w][3] = 0.f;
            #pragma unroll
            for (int g = 0; g < 8; ++g) {
              unsigned b00 = 0u, b01 = 0u, b10 = 0u, b11 = 0u;
              if (in_bf16) {
                if (in_valid) {
                  b00 = __ldg(kbf32 + 16 * g + tig);
                  b01 = __ldg(kbf32 + 16 * g + 4 + tig);
                  b10 = __ldg(kbf32 + 16 * g + 8 + tig);
                  b11 = __ldg(kbf32 + 16 * g + 12 + tig);
                }
              } else {
                const unsigned rg_bf2 = R4_RG_BF2[(pk_in >> (16 + 6 * g)) & 63ull];
                const uint8_t* const kp = krow_q + ((g ^ gi) << 4);
                b00 = r4_hmul2(tab_q[kp[tig]],      rg_bf2);
                b01 = r4_hmul2(tab_q[kp[4 + tig]],  rg_bf2);
                b10 = r4_hmul2(tab_q[kp[8 + tig]],  rg_bf2);
                b11 = r4_hmul2(tab_q[kp[12 + tig]], rg_bf2);
              }
              kvx_atx_mma_bf16(s[w], qa[2 * g + 0], b00, b01);
              kvx_atx_mma_bf16(s[w], qa[2 * g + 1], b10, b11);
            }
            const int kout0 = kt0 + 8 * j + 2 * tig;
            const int kout1 = kout0 + 1;
            const bool o0_bf16 = (has_sink && kout0 < U.sink_n) || is_ring || (kring_h != nullptr && kout0 >= phase_thr);
            const bool o1_bf16 = (has_sink && kout1 < U.sink_n) || is_ring || (kring_h != nullptr && kout1 >= phase_thr);
            const float sv0 = o0_bf16 ? 0.0625f : r4_scale_base(kscl[8 * j + 2 * tig],     0.0625f);
            const float sv1 = o1_bf16 ? 0.0625f : r4_scale_base(kscl[8 * j + 2 * tig + 1], 0.0625f);
            s[w][0] = __fmul_rn(s[w][0], sv0);
            s[w][1] = __fmul_rn(s[w][1], sv1);
            s[w][2] = __fmul_rn(s[w][2], sv0);
            s[w][3] = __fmul_rn(s[w][3], sv1);
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
              const int kk = 8 * j + 2 * tig + (c & 1), key = kt0 + kk, h = c >> 1;
              s[w][c] = (key >= (h ? lo1 : lo0) && key < (h ? ph1 : ph0)) ? s[w][c] : -__int_as_float(0x7f800000u);
            }
            x_mx[tile][j][lane] = make_float2(fmaxf(s[w][0], s[w][1]), fmaxf(s[w][2], s[w][3]));
          }
        }
      }

      kvx_waitn<NST - 2>();
      __syncthreads();
      if (t + NST < ntiles) load_tile(t + NST, 0);
      kvx_commit();

      if (busy) {
        const float* const vsc = vsc2 + (size_t)(t & 1) * R4_KT;
        float x0 = m0, x1 = m1;
        #pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
          const float2 q = x_mx[tile][jj][lane];
          x0 = fmaxf(x0, q.x);
          x1 = fmaxf(x1, q.y);
        }
        x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 1));
        x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 2));
        x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 1));
        x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 2));
        c0 = exp2f((m0 - x0) * R4_LOG2E);
        c1 = exp2f((m1 - x1) * R4_LOG2E);
        m0 = x0; m1 = x1;
        const float y0 = x0 * R4_LOG2E, y1 = x1 * R4_LOG2E;
        #pragma unroll
        for (int w = 0; w < JW; ++w) {
          const int j = JW * part + w;
          s[w][0] = exp2f(s[w][0] * R4_LOG2E - y0);
          s[w][1] = exp2f(s[w][1] * R4_LOG2E - y0);
          s[w][2] = exp2f(s[w][2] * R4_LOG2E - y1);
          s[w][3] = exp2f(s[w][3] * R4_LOG2E - y1);
          x_sm[tile][j][lane] = make_float2(s[w][0] + s[w][1], s[w][2] + s[w][3]);
          const int kk0 = 8 * j + 2 * tig;
          const float va = vsc[kk0], vb = vsc[kk0 + 1];
          x_p[tile][j][lane] = make_uint2(
              kvx_pack_bf16x2(s[w][0] * va, s[w][1] * vb),
              kvx_pack_bf16x2(s[w][2] * va, s[w][3] * vb));
        }
      }
    }

    if (is_compute) {
      const int base2 = X.ms.pos[t0] - X.ms.tl[t0];
      #pragma unroll
      for (int h = 0; h < 2; ++h) {
        const R4Row r = r4_row_ms<TPC>(U, X, base2, has_ring, t0, tile, gi, h, kvh, split);
        const bool vr = r.v && (n_phases == 1 || r.loc_thr == phase_thr);
        float& m = h ? m1 : m0;
        float& l = h ? l1 : l0;
        if (busy) {
          const bool sf = vr && r.self_;
          float pt = 0.f;
          if (sf) {
            const size_t row = (size_t)r.own;
            const int self_log = r.len - 1;
            const bool use_ks_sink = (U.sink_n > 0) && (ksink_h != nullptr) && (self_log < U.sink_n);
            const bool use_ks_ring = (!use_ks_sink) && (kring_h != nullptr) && (self_log >= phase_thr);
            const bool use_ks = use_ks_sink || use_ks_ring;
            const uint16_t* kr_sk = use_ks_sink ? (ksink_h + row * D)
                                                : (use_ks_ring ? (kring_h + (size_t)((int)row % U.ring_cap) * D) : nullptr);
            const uint8_t*  kr_pay = kpg + row * R4_PB;
            const uint16_t* kr_scl = ksg + row * 4;
            #pragma unroll
            for (int kq = 0; kq < 16; ++kq) {
              const unsigned qlo = qa[kq][h], qhi = qa[kq][2 + h];
              const int d0 = 16 * kq + 2 * tig;
              const float k0 = use_ks ? yskn_kvx::kvx_bf16_bits_to_f32(kr_sk[d0 + 0]) : r4_decode_elem_plut(kr_pay, kr_scl, d0 + 0, plut);
              const float k1 = use_ks ? yskn_kvx::kvx_bf16_bits_to_f32(kr_sk[d0 + 1]) : r4_decode_elem_plut(kr_pay, kr_scl, d0 + 1, plut);
              const float k2 = use_ks ? yskn_kvx::kvx_bf16_bits_to_f32(kr_sk[d0 + 8]) : r4_decode_elem_plut(kr_pay, kr_scl, d0 + 8, plut);
              const float k3 = use_ks ? yskn_kvx::kvx_bf16_bits_to_f32(kr_sk[d0 + 9]) : r4_decode_elem_plut(kr_pay, kr_scl, d0 + 9, plut);
              pt = __fadd_rn(pt, __fmul_rn(kvx_bf_lo(qlo), k0));
              pt = __fadd_rn(pt, __fmul_rn(kvx_bf_hi(qlo), k1));
              pt = __fadd_rn(pt, __fmul_rn(kvx_bf_lo(qhi), k2));
              pt = __fadd_rn(pt, __fmul_rn(kvx_bf_hi(qhi), k3));
            }
          }
          pt = __fadd_rn(pt, __shfl_xor_sync(0xffffffffu, pt, 1));
          pt = __fadd_rn(pt, __shfl_xor_sync(0xffffffffu, pt, 2));
          if (sf) {
            const float sc = pt * 0.0625f;
            const float mn = fmaxf(m, sc);
            const float c  = exp2f((m - mn)  * R4_LOG2E);
            const float p  = exp2f((sc - mn) * R4_LOG2E);
            m = mn;
            l = l * c + p;
            const size_t row = (size_t)r.own;
            const int self_log_v = r.len - 1;
            const bool use_vs_sink = (U.sink_n > 0) && (vsink_h != nullptr) && (self_log_v < U.sink_n);
            const bool use_vs_ring = (!use_vs_sink) && (vring_h != nullptr) && (self_log_v >= phase_thr);
            const bool use_vs = use_vs_sink || use_vs_ring;
            const uint16_t* vr_sk = use_vs_sink ? (vsink_h + row * D)
                                                : (use_vs_ring ? (vring_h + (size_t)((int)row % U.ring_cap) * D) : nullptr);
            const uint8_t*  vr_pay = vpg + row * R4_PB;
            const uint16_t* vr_scl = vsg + row * 4;
            #pragma unroll
            for (int n = 0; n < NB; ++n) {
              const int d0 = 8 * (NB * part + n) + 2 * tig;
              const float v0 = use_vs ? yskn_kvx::kvx_bf16_bits_to_f32(vr_sk[d0 + 0]) : r4_decode_elem_plut(vr_pay, vr_scl, d0 + 0, plut);
              const float v1 = use_vs ? yskn_kvx::kvx_bf16_bits_to_f32(vr_sk[d0 + 1]) : r4_decode_elem_plut(vr_pay, vr_scl, d0 + 1, plut);
              o[n][2 * h + 0] = o[n][2 * h + 0] * c + p * v0;
              o[n][2 * h + 1] = o[n][2 * h + 1] * c + p * v1;
            }
          }
        }
        if (!vr) continue;
        const size_t pidx = ((size_t)r.tk * A.splits + split) * Q35_NH + r.hd;
        if (tig == 0 && part == 0) { A.pm[pidx] = m; A.pl[pidx] = l; }
        float* const pa = A.pacc + pidx * D + 2 * tig;
        #pragma unroll
        for (int n = 0; n < NB; ++n) {
          *reinterpret_cast<float2*>(pa + 8 * (NB * part + n)) =
              make_float2(o[n][2 * h], o[n][2 * h + 1]);
        }
      }
    }
    if (phase + 1 < n_phases) { kvx_waitn<0>(); __syncthreads(); }
  }
}

} // anonymous namespace

void launch_q35_atx_rotg4_ms(const Q35AtxKvxArgs& U, const Q35RotG4Ms& X, cudaStream_t st) {
  static bool attr = false;
  constexpr size_t sm3 = r4_pk3_smem<3>();
  if (!attr) {
    const cudaError_t e = cudaFuncSetAttribute(
        (const void*)q35_atxpk3_rotg4_ms_kernel<1, 4, 3, true, 4>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm3);
    if (e != cudaSuccess)
      throw std::runtime_error(std::string("launch_q35_atx_rotg4_ms: cudaFuncSetAttribute failed: ") + cudaGetErrorString(e));
    attr = true;
  }
  if (U.a.M < 1 || U.a.M > 16)
    throw std::runtime_error("launch_q35_atx_rotg4_ms: 1..16 rows");
  if (!X.ms.pos || !X.ms.slot || !X.ms.tl || !X.kp || !X.vp || !X.kps_bf16 || !X.vps_bf16)
    throw std::runtime_error("launch_q35_atx_rotg4_ms: needs RotG4 stream KV tables");
  launch_k(q35_atxpk3_rotg4_ms_kernel<1, 4, 3, true, 4>,
           dim3(U.a.M, U.a.splits, Q35_KVH), dim3(256), sm3, st, U, X);
}

#endif // KVX_ROTG4
} // namespace yskn
