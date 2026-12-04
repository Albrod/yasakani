// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RotG4 v4 — Dual-Engine (pk3 + pk4) Zero-Spill 4-bit Attention Kernel
#pragma once

// ============================================================================
// q35_atx_rotg4.cuh — High-Occupancy, Register-Direct + 3-Group Pipelined RotG4 Attention
//
// Architecture (100% bit-exact across M = 1, 2, 8, 16, 64, WITH_WK, Sink16/32, Local256/512):
//   - Unified BF16x2 arithmetic across both engines:
//       * 2 KB `plut[2][256]` (mode 0 = exact 16-level Gauss4 BF16,
//         mode 1 = exact odd integers -15..+15 BF16 with 1/5.5 in FP32 scale)
//       * 256 B `__constant__ R4_RG_BF2[64]` exact integer `r_g in 0..63` BF16x2 table
//       * Pre-group scaling `r4_hmul2(plut[byte], R4_RG_BF2[r_g])` keeps per-key
//         `s_vec / 63` in full FP32 (0% MidRise16 error, 0 `HMUL2` in PV, 0 `rg` FMA in QK^T!).
//   - Engine 1 (`M <= 2`, decode): `q35_atxpk3_rotg4_kernel<1, 4, 3, SKEW=true, XW=4>`
//       * 256 threads, 3-stage `cp.async` ring, warp-specialized V unpack (`grpB`),
//         register-direct K decode (`0` `kt_b` SMEM!), `STACK: 0` -> full GDDR7 BW (`-21%` vs KV5!).
//   - Engine 2 (`M >= 3`, M=16/64/PF): `q35_atxpk4_rotg4_kernel<RT, WPT, WITH_WK, HEAD_FIRST>`
//       * 384 threads = 3 warp groups of 4 warps (`isK` / `isV` / compute overlap via `bar.sync`),
//         single-pass `plut`+`hmul2` K & V conversion into XOR-swizzled `kt_b`/`vt_b`,
//         pure `ldmatrix.x4` + `mma.sync.m16n8k16` in BOTH `QK^T` and `PV` (ZERO bank conflicts,
//         ZERO redundant K decode across 6 Q-tiles, `HeadFirst` combine for M=64 prefill!).
// ============================================================================

#ifdef KVX_ROTG4

namespace {

constexpr int R4_KT   = 32;
constexpr int R4_D    = Q35_HD;            // 256
constexpr int R4_PB   = 128;               // 128 B/vec payload
constexpr int R4_KREG = R4_KT * R4_PB;     // 4,096 B
constexpr int R4_VREG = R4_KT * R4_PB;     // 4,096 B
constexpr int R4_SREG = R4_KREG + R4_VREG; // 8,192 B per stage
constexpr float R4_LOG2E    = 1.4426950408889634f;
constexpr float R4_INV63    = 1.0f / 63.0f;
constexpr float R4_INV63_M4 = (1.0f / 63.0f) * (1.0f / 5.5f);

__device__ __constant__ uint16_t R4_G4_BF16[16] = {
  0xC02Fu, 0xC005u, 0xBFCFu, 0xBFA1u, 0xBF72u, 0xBF28u, 0xBEC6u, 0xBE03u,
  0x3E03u, 0x3EC6u, 0x3F28u, 0x3F72u, 0x3FA1u, 0x3FCFu, 0x4005u, 0x402Fu
};

// Exact odd integers -15..+15 in BF16 (0% rounding error; 1/5.5 applied in FP32 scale!)
__device__ __constant__ uint16_t R4_M4_BF16[16] = {
  0xC170u, 0xC150u, 0xC130u, 0xC110u, 0xC0E0u, 0xC0A0u, 0xC040u, 0xBF80u,
  0x3F80u, 0x4040u, 0x40A0u, 0x40E0u, 0x4110u, 0x4130u, 0x4150u, 0x4170u
};

// Exact BF16x2 pairs for all 6-bit integers `r_g in 0..63` (zero I2F/pack cost!)
__device__ __constant__ uint32_t R4_RG_BF2[64] = {
  0x00000000u, 0x3F803F80u, 0x40004000u, 0x40404040u, 0x40804080u, 0x40A040A0u, 0x40C040C0u, 0x40E040E0u,
  0x41004100u, 0x41104110u, 0x41204120u, 0x41304130u, 0x41404140u, 0x41504150u, 0x41604160u, 0x41704170u,
  0x41804180u, 0x41884188u, 0x41904190u, 0x41984198u, 0x41A041A0u, 0x41A841A8u, 0x41B041B0u, 0x41B841B8u,
  0x41C041C0u, 0x41C841C8u, 0x41D041D0u, 0x41D841D8u, 0x41E041E0u, 0x41E841E8u, 0x41F041F0u, 0x41F841F8u,
  0x42004200u, 0x42044204u, 0x42084208u, 0x420C420Cu, 0x42104210u, 0x42144214u, 0x42184218u, 0x421C421Cu,
  0x42204220u, 0x42244224u, 0x42284228u, 0x422C422Cu, 0x42304230u, 0x42344234u, 0x42384238u, 0x423C423Cu,
  0x42404240u, 0x42444244u, 0x42484248u, 0x424C424Cu, 0x42504250u, 0x42544254u, 0x42584258u, 0x425C425Cu,
  0x42604260u, 0x42644264u, 0x42684268u, 0x426C426Cu, 0x42704270u, 0x42744274u, 0x42784278u, 0x427C427Cu
};

template <int NST>
__host__ __device__ constexpr size_t r4_pk3_smem() {
  return (size_t)2 * R4_KT * R4_D * sizeof(uint16_t)   // vt_b[2][32][256]    = 32,768 B
       + (size_t)NST * R4_SREG                          // stg[NST][K+V]       = 24,576 B (NST=3)
       + (size_t)NST * 2 * R4_KT * sizeof(uint64_t)     // s_scl[NST][64]      =  1,536 B (NST=3)
       + (size_t)2 * R4_KT * sizeof(float)              // vsc2[2][32]         =    256 B
       + (size_t)2 * 256 * sizeof(uint32_t);            // plut[2][256]        =  2,048 B
}

__host__ __device__ constexpr size_t r4_pk4_smem() {
  return (size_t)2 * R4_KT * R4_D * sizeof(uint16_t)   // kt_b[2][32][256]    = 32,768 B
       + (size_t)2 * R4_KT * R4_D * sizeof(uint16_t)   // vt_b[2][32][256]    = 32,768 B
       + (size_t)R4_SREG                                // stg[K+V]            =  8,192 B
       + (size_t)2 * R4_KT * sizeof(uint64_t)           // s_scl[2][32]        =    512 B
       + (size_t)2 * 256 * sizeof(uint32_t);            // plut[2][256]        =  2,048 B
}

template <int RT>
__host__ __device__ constexpr size_t r4_static_smem() {
  return (size_t)RT * 3072 + 512 + 32;
}

__device__ __forceinline__ void r4_bar(int id, int nthreads) {
#if defined(__HIP_PLATFORM_AMD__)
  (void)id; (void)nthreads; __syncthreads();
#else
  asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(nthreads) : "memory");
#endif
}

__device__ __forceinline__ void r4_init_plut(uint32_t* plut) {
  for (int idx = threadIdx.x; idx < 512; idx += blockDim.x) {
    const int mode = idx >> 8;
    const int byte = idx & 255;
    const uint16_t* tbl = mode ? R4_M4_BF16 : R4_G4_BF16;
    plut[idx] = (uint32_t)tbl[byte & 15] | ((uint32_t)tbl[byte >> 4] << 16);
  }
}

__device__ __forceinline__ float r4_scale_base(uint64_t pk, float extra_mul) {
  const uint16_t svb = (uint16_t)(pk & 0x7FFFu);
  if (svb == 0u) return 0.0f;
  const int mode = (int)((pk >> 15) & 1ull);
  const float sv = yskn_kvx::kvx_bf16_bits_to_f32(svb);
  return __fmul_rn(sv, mode ? (R4_INV63_M4 * extra_mul) : (R4_INV63 * extra_mul));
}

__device__ __forceinline__ unsigned r4_hmul2(unsigned a, unsigned b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  __nv_bfloat162 va, vb, vc;
  memcpy(&va, &a, 4);
  memcpy(&vb, &b, 4);
  vc = __hmul2(va, vb);
  unsigned out;
  memcpy(&out, &vc, 4);
  return out;
#else
  const float lo = __fmul_rn(__uint_as_float(a << 16), __uint_as_float(b << 16));
  const float hi = __fmul_rn(__uint_as_float(a & 0xFFFF0000u), __uint_as_float(b & 0xFFFF0000u));
  return yskn::yskn_f2bf2_rne(lo, hi);
#endif
}

__device__ __forceinline__ float r4_decode_elem_plut(
    const uint8_t* pay, const uint16_t scl[4], int dim, const uint32_t* plut) {
  uint64_t pk;
  memcpy(&pk, scl, 8);
  const float base = r4_scale_base(pk, 1.0f);
  if (base == 0.0f) return 0.0f;
  const uint32_t rg = (uint32_t)((pk >> (16 + 6 * (dim >> 5))) & 63ull);
  if (rg == 0u) return 0.0f;
  const int mode = (int)((pk >> 15) & 1ull);
  const uint32_t b2 = plut[(mode << 8) | pay[dim >> 1]];
  const float cv = (dim & 1) ? kvx_bf_hi(b2) : kvx_bf_lo(b2);
  return __fmul_rn(cv, __fmul_rn(base, (float)rg));
}

struct R4Row {
  int  tk, hd, lo, ph, own, len, loc_thr;
  bool v, act, self_;
};

template <int TPC, bool WITH_WK>
__device__ __forceinline__ R4Row r4_row(
    const Q35AtxKvxArgs& U, int base, int t0, int tile, int gi, int h, int kvh, int split) {
  const Q35AttnArgs& A = U.a;
  constexpr int G = Q35_NH / Q35_KVH;
  R4Row r;
  const int i = 16 * tile + gi + 8 * h;
  r.tk = t0 + i / G;
  r.hd = kvh * G + i % G;
  r.v  = (i < G * TPC) && (r.tk < A.M);
  const int dp = r.v ? ((WITH_WK && U.wk) ? (int)U.wk[r.tk] : r.tk) : -1;
  r.len = r.v ? (base + dp + 1) : 0;
  r.own = base + r.tk;
  const int S = (A.splits_short > 0 && r.len < A.long_len) ? A.splits_short : A.splits;
  r.act = r.v && (split < S);
  const bool has_ring = (U.local_shift > 0 && U.kring != nullptr);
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

// Lean bit-exact speculative PV anchor patch (pa already holds per-row exact `s[w] * vsc(apos)`!)
__device__ __forceinline__ float4 r4_pv_anc_patch(
    float4 o_in,
    const unsigned pa[4],
    unsigned b0, unsigned b1,
    const uint8_t* vp_h, const uint16_t* vps_h,
    const uint16_t* vsink_h, int sink_n,
    const uint16_t* vring_h, int ring_cap, int phase_thr,
    const uint32_t* plut,
    int base, int k0_kk, int dim, int tig,
    unsigned sig0, unsigned sig1, unsigned m0_init, unsigned m1_init) {
  float res[4] = {o_in.x, o_in.y, o_in.z, o_in.w};
  kvx_atx_mma_bf16(res, pa, b0, b1);

  unsigned r0 = m0_init, r1 = m1_init;
  while (r0 | r1) {
    const int src = __ffs(r0 ? r0 : r1) - 1;
    const unsigned gsig = __shfl_sync(0xffffffffu, r0 ? sig0 : sig1, src);
    const int gmend = base + (int)(gsig >> 8);
    const int ganc  = (int)(gsig & 0xffu);
    const int ga0 = ganc & 0xf, ga1 = ganc >> 4;
    unsigned ba0 = b0, ba1 = b1;

    auto patch1 = [&](int arow, int akey) {
      if (arow && akey >= k0_kk && akey < k0_kk + 16) {
        const size_t apos = (size_t)(base + arow);
        unsigned vb_bits;
        if (sink_n > 0 && vsink_h != nullptr && akey < sink_n) {
          vb_bits = (unsigned)vsink_h[apos * R4_D + dim];
        } else if (vring_h != nullptr && akey >= phase_thr) {
          vb_bits = (unsigned)vring_h[(size_t)((int)apos % ring_cap) * R4_D + dim];
        } else {
          uint64_t pk;
          memcpy(&pk, vps_h + apos * 4, 8);
          const int mode = (int)((pk >> 15) & 1ull);
          const unsigned rg_bf2 = R4_RG_BF2[(pk >> (16 + 6 * (dim >> 5))) & 63ull];
          const uint32_t b2 = r4_hmul2(plut[(mode << 8) | vp_h[apos * R4_PB + (dim >> 1)]], rg_bf2);
          vb_bits = (dim & 1) ? (b2 >> 16) : (b2 & 0xFFFFu);
        }
        const int kl = akey - k0_kk;
        if      (kl == 2 * tig)      ba0 = (ba0 & 0xffff0000u) | vb_bits;
        else if (kl == 2 * tig + 1)  ba0 = (ba0 & 0x0000ffffu) | (vb_bits << 16);
        else if (kl == 8 + 2 * tig)  ba1 = (ba1 & 0xffff0000u) | vb_bits;
        else if (kl == 9 + 2 * tig)  ba1 = (ba1 & 0x0000ffffu) | (vb_bits << 16);
      }
    };
    patch1(ga0, gmend);
    patch1(ga1, gmend + 1);

    float og[4] = {o_in.x, o_in.y, o_in.z, o_in.w};
    kvx_atx_mma_bf16(og, pa, ba0, ba1);
    if (sig0 == gsig) { res[0] = og[0]; res[1] = og[1]; }
    if (sig1 == gsig) { res[2] = og[2]; res[3] = og[3]; }
    r0 &= ~__ballot_sync(0xffffffffu, sig0 == gsig);
    r1 &= ~__ballot_sync(0xffffffffu, sig1 == gsig);
  }
  return make_float4(res[0], res[1], res[2], res[3]);
}

// Bit-exact speculative QK^T anchor score helper (identical `r4_hmul2` + MMA to main path!)
__device__ __forceinline__ void r4_qk_anc_scores(
    float anc_sc[2][2],
    const unsigned qa[16][4],
    const Q35AtxKvxArgs& U,
    size_t kvh_off_pay, size_t kvh_off_scl, size_t kvh_off_sink, size_t kvh_off_ring,
    const uint32_t* plut,
    uint32_t anc_pack, int base, int phase_thr, int lo0, int ph0, int lo1, int ph1,
    int wlo, int whi, int tig) {
  int arow_in[2][2];
  #pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int ah = (int)((anc_pack >> (8 * h)) & 0xffu);
    const int mh = base + (int)((anc_pack >> (16 + 5 * h)) & 31u);
    const int lh = h ? lo1 : lo0, phh = h ? ph1 : ph0;
    #pragma unroll
    for (int ai = 0; ai < 2; ++ai) {
      const int arow = (ai == 0) ? (ah & 0xf) : (ah >> 4);
      const int akey = mh + ai;
      arow_in[h][ai] = (arow && akey >= lh && akey < phh && akey >= wlo && akey < whi) ? arow : 0;
    }
  }
  unsigned rem = __ballot_sync(0xffffffffu,
      (arow_in[0][0] | arow_in[0][1] | arow_in[1][0] | arow_in[1][1]) != 0);
  if (!rem) return;

  const uint8_t*  const kp_h    = U.kp       + kvh_off_pay;
  const uint16_t* const kps_h   = U.kps_bf16 + kvh_off_scl;
  const uint16_t* const ksink_h = U.ksink ? (U.ksink + kvh_off_sink) : nullptr;
  const uint16_t* const kring_h = U.kring ? (U.kring + kvh_off_ring) : nullptr;
  while (rem) {
    const int src = __ffs(rem) - 1;
    const int loc_r = arow_in[0][0] ? arow_in[0][0]
                    : (arow_in[0][1] ? arow_in[0][1]
                    : (arow_in[1][0] ? arow_in[1][0] : arow_in[1][1]));
    const int garow = __shfl_sync(0xffffffffu, loc_r, src);
    const size_t apos = (size_t)(base + garow);
    const int gakey = base + (int)U.wk[garow];
    const bool use_ks = (U.sink_n > 0 && ksink_h != nullptr && gakey < U.sink_n);
    const bool use_kr = (!use_ks && kring_h != nullptr && gakey >= phase_thr);
    const bool use_bf = use_ks || use_kr;
    const uint32_t* kbf32 = use_ks
        ? reinterpret_cast<const uint32_t*>(ksink_h + apos * R4_D)
        : (use_kr ? reinterpret_cast<const uint32_t*>(kring_h + (size_t)((int)apos % U.ring_cap) * R4_D) : nullptr);
    const uint8_t* arow_pay = kp_h + apos * R4_PB;
    uint64_t pk = 0ull;
    const uint32_t* tab = plut;
    if (!use_bf) { memcpy(&pk, kps_h + apos * 4, 8); tab = plut + (((pk >> 15) & 1u) << 8); }
    float sa[4] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
      unsigned b00, b01, b10, b11;
      if (use_bf) {
        b00 = __ldg(kbf32 + 16 * g + tig);
        b01 = __ldg(kbf32 + 16 * g + 4 + tig);
        b10 = __ldg(kbf32 + 16 * g + 8 + tig);
        b11 = __ldg(kbf32 + 16 * g + 12 + tig);
      } else {
        const unsigned rg_bf2 = R4_RG_BF2[(pk >> (16 + 6 * g)) & 63ull];
        const uint8_t* kp = arow_pay + g * 16;
        b00 = r4_hmul2(tab[kp[tig]],      rg_bf2);
        b01 = r4_hmul2(tab[kp[4 + tig]],  rg_bf2);
        b10 = r4_hmul2(tab[kp[8 + tig]],  rg_bf2);
        b11 = r4_hmul2(tab[kp[12 + tig]], rg_bf2);
      }
      kvx_atx_mma_bf16(sa, qa[2 * g + 0], b00, b01);
      kvx_atx_mma_bf16(sa, qa[2 * g + 1], b10, b11);
    }
    const float sv = use_bf ? 0.0625f : r4_scale_base(pk, 0.0625f);
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
      const float sh = __fmul_rn(h ? sa[2] : sa[0], sv);
      #pragma unroll
      for (int ai = 0; ai < 2; ++ai) {
        if (arow_in[h][ai] == garow) { anc_sc[h][ai] = sh; arow_in[h][ai] = 0; }
      }
    }
    rem = __ballot_sync(0xffffffffu,
        (arow_in[0][0] | arow_in[0][1] | arow_in[1][0] | arow_in[1][1]) != 0);
  }
}

template <bool WITH_WK>
__device__ __forceinline__ float r4_anc_vsc(
    const Q35AtxKvxArgs& U, size_t kvh_off_scl,
    uint32_t anc_pack, int base, int phase_thr, int kt0,
    int h, int key, int lh, int phh, float def_v) {
  if constexpr (!WITH_WK) {
    return def_v;
  } else {
    if ((anc_pack & 0x80000000u) == 0u || kt0 + R4_KT <= base) return def_v;
    if (key < lh || key >= phh) return def_v;
    const int ah = (int)((anc_pack >> (8 * h)) & 0xffu);
    if (!ah) return def_v;
    const int mh = base + (int)((anc_pack >> (16 + 5 * h)) & 31u);
    int arow = 0;
    if (key == mh)          arow = ah & 0xf;
    else if (key == mh + 1) arow = ah >> 4;
    if (!arow) return def_v;
    if ((U.sink_n > 0 && U.vsink != nullptr && key < U.sink_n) ||
        (U.vring != nullptr && key >= phase_thr)) {
      return 1.0f;
    }
    uint64_t pk;
    memcpy(&pk, U.vps_bf16 + kvh_off_scl + (size_t)(base + arow) * 4, 8);
    return r4_scale_base(pk, 1.0f);
  }
}

} // anonymous namespace

#ifndef YSKN_ROTG4_MS_TU
// ============================================================================
// Engine 1: `q35_atxpk3_rotg4_kernel` (M <= 2 Decode — Register-Direct K, STACK: 0!)
// ============================================================================
template <int RT, int WPT, int NST, bool SKEW, int XW, bool WITH_WK>
__global__ void __launch_bounds__((RT * WPT + XW) * 32, 1)
q35_atxpk3_rotg4_kernel(Q35AtxKvxArgs U) {
  constexpr int TPC = (16 * RT) / 6;
  constexpr int JW  = 4 / WPT;
  constexpr int NB  = 32 / WPT;
  constexpr int NWM = RT * WPT;
  constexpr int NW  = NWM + XW;
  constexpr int D   = R4_D;

  static_assert(NST >= 2 && NST <= 3, "NST must be 2 or 3");
  static_assert(XW == 0 || (RT == 1 && WPT == 4 && XW == 4 && SKEW), "XW=4 only with RT=1,WPT=4,SKEW");
  static_assert(r4_pk3_smem<NST>() + r4_static_smem<RT>() <= 101376, "SMEM exceeds sm_120 99 KB limit");

  const Q35AttnArgs& A = U.a;
  extern __shared__ __align__(16) uint16_t usm[];
  __shared__ int s_lo, s_hi, s_tmin, s_tmax;
  __shared__ float2 x_mx[RT][4][32];
  __shared__ float2 x_sm[RT][4][32];
  __shared__ uint2  x_p[RT][4][32];

  const int t0    = blockIdx.x * TPC;
  const int split = blockIdx.y;
  const int kvh   = blockIdx.z;
  const int warp  = threadIdx.x >> 5;
  const int lane  = threadIdx.x & 31;
  const int tile  = warp / WPT;
  const int part  = warp % WPT;
  const int gi    = lane >> 2;
  const int tig   = lane & 3;
  const bool early = (A.early != 0);
  const bool is_compute = (XW == 0) || (warp < NWM);
  const bool grpB = SKEW && ((warp >> 2) == 1);
  constexpr int NCONV = SKEW ? 128 : (NW * 32);
  const int cid = SKEW ? (threadIdx.x - 128) : threadIdx.x;

  // Dynamic SMEM partitioning (59.75 KB for NST=3)
  uint16_t* const vt_b  = usm;                                                      // 32,768 B
  uint8_t*  const stg   = reinterpret_cast<uint8_t*>(vt_b + 2 * R4_KT * D);         // NST * 8,192 B
  uint64_t* const s_scl = reinterpret_cast<uint64_t*>(stg + (size_t)NST * R4_SREG); // NST * 512 B
  float*    const vsc2  = reinterpret_cast<float*>(s_scl + (size_t)NST * 2 * R4_KT);// 256 B
  uint32_t* const plut  = reinterpret_cast<uint32_t*>(vsc2 + 2 * R4_KT);            // 2,048 B

  r4_init_plut(plut);

  if (!early) { pdl_wait(); pdl_trigger(); }
  const int base = *A.d_pos;

  R4Row r0_init{}, r1_init{};
  if (is_compute) {
    r0_init = r4_row<TPC, WITH_WK>(U, base, t0, tile, gi, 0, kvh, split);
    r1_init = r4_row<TPC, WITH_WK>(U, base, t0, tile, gi, 1, kvh, split);
  }
  if (!__syncthreads_or(r0_init.act || r1_init.act)) {
    if (early) { pdl_wait(); pdl_trigger(); }
    return;
  }

  uint32_t anc_pack = 0u;
  if constexpr (WITH_WK) {
    if (is_compute && U.wk && U.wk[48] == 2) {
      const uint32_t a0  = r0_init.v ? (uint32_t)U.wk[112 + r0_init.tk] : 0u;
      const uint32_t a1  = r1_init.v ? (uint32_t)U.wk[112 + r1_init.tk] : 0u;
      const uint32_t m0o = r0_init.v ? ((uint32_t)U.wk[96 + r0_init.tk] & 31u) : 0u;
      const uint32_t m1o = r1_init.v ? ((uint32_t)U.wk[96 + r1_init.tk] & 31u) : 0u;
      anc_pack = a0 | (a1 << 8) | (m0o << 16) | (m1o << 21)
               | (__any_sync(0xffffffffu, (a0 | a1) != 0u) ? 0x80000000u : 0u);
    }
  }

  if (threadIdx.x == 0) { s_tmin = 0x7fffffff; s_tmax = 0; }
  __syncthreads();
  if (U.local_shift > 0 && U.kring != nullptr) {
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
  const size_t kvh_off_pay  = (size_t)kvh * A.max_ctx * R4_PB;
  const size_t kvh_off_scl  = (size_t)kvh * A.max_ctx * 4;
  const size_t kvh_off_sink = (size_t)kvh * U.sink_cap * D;
  const size_t kvh_off_ring = (size_t)kvh * U.ring_cap * D;

  for (int phase = 0; phase < n_phases; ++phase) {
    const int  phase_thr = (phase == 0) ? tmin_cta : tmax_cta;
    const bool early_p   = early && (phase == 0);

    R4Row rp0{}, rp1{};
    if (is_compute) {
      rp0 = r4_row<TPC, WITH_WK>(U, base, t0, tile, gi, 0, kvh, split);
      rp1 = r4_row<TPC, WITH_WK>(U, base, t0, tile, gi, 1, kvh, split);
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
      if (U.kring == nullptr) return false;
      const int k0 = tbeg + t_idx * R4_KT;
      return (k0 >= phase_thr) && (U.sink_n == 0 || k0 >= U.sink_n);
    };

    auto load_tile = [&](int t_idx, int pt) {
      if (tile_is_ring(t_idx)) return;
      const int k0 = tbeg + t_idx * R4_KT;
      const int st = t_idx % NST;
      uint8_t*  const sb = stg   + (size_t)st * R4_SREG;
      uint64_t* const sc = s_scl + (size_t)st * 2 * R4_KT;
      const uint8_t*  const kpg = U.kp       + kvh_off_pay;
      const uint8_t*  const vpg = U.vp       + kvh_off_pay;
      const uint16_t* const ksg = U.kps_bf16 + kvh_off_scl;
      const uint16_t* const vsg = U.vps_bf16 + kvh_off_scl;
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
      const bool has_sink = (U.sink_n > 0 && U.vsink != nullptr && k0 < U.sink_n);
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
        const uint16_t* const vsink_h = U.vsink ? (U.vsink + kvh_off_sink) : nullptr;
        const uint16_t* const vring_h = U.vring ? (U.vring + kvh_off_ring) : nullptr;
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
      const int nh = (A.tp == 2) ? (Q35_NH / 2) : Q35_NH;
      const unsigned* q0 = reinterpret_cast<const unsigned*>(
          A.q16 + ((size_t)(rp0.v ? rp0.tk : 0) * nh + rp0.hd) * D);
      const unsigned* q1 = reinterpret_cast<const unsigned*>(
          A.q16 + ((size_t)(rp1.v ? rp1.tk : 0) * nh + rp1.hd) * D);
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
    if (!SKEW && 0 < ntiles) convert_v(0);

    const bool busy = is_compute && __any_sync(0xffffffffu, vrow0 || vrow1);
    float o[NB][4];
    #pragma unroll
    for (int n = 0; n < NB; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
    float s[JW][4], c0 = 1.f, c1 = 1.f;

    for (int t = 0; t <= ntiles; ++t) {
      __syncthreads();
      if (SKEW && grpB && t < ntiles) convert_v(t);

      // 1. PV MMA for tile `t - 1` (ZERO HMUL2, ZERO vsc_bf2 — identical to KV5!)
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

          if constexpr (!WITH_WK) {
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
          } else {
            const int kt0_prev = tbeg + (t - 1) * R4_KT;
            unsigned sig0 = 0u, sig1 = 0u, m0_init = 0u, m1_init = 0u;
            const int k0_kk = kt0_prev + 16 * kk;
            if (((anc_pack & 0x80000000u) != 0u) && (kt0_prev + R4_KT > base)) {
              auto mk_sig = [&](int h) -> unsigned {
                const int ah = (int)((anc_pack >> (8 * h)) & 0xffu);
                if (!ah) return 0u;
                const int mo = (int)((anc_pack >> (16 + 5 * h)) & 31u);
                const int mh = base + mo;
                const int lh = h ? lo1 : lo0, phh = h ? ph1 : ph0;
                const bool h0 = (ah & 0xf) && mh >= lh && mh < phh && mh >= k0_kk && mh < k0_kk + 16;
                const bool h1 = (ah >> 4)  && (mh + 1) >= lh && (mh + 1) < phh && (mh + 1) >= k0_kk && (mh + 1) < k0_kk + 16;
                return (h0 || h1) ? (((unsigned)mo << 8) | (unsigned)ah) : 0u;
              };
              sig0 = mk_sig(0); sig1 = mk_sig(1);
              m0_init = __ballot_sync(0xffffffffu, sig0 != 0u);
              m1_init = __ballot_sync(0xffffffffu, sig1 != 0u);
            }
            #pragma unroll
            for (int q = 0; q < NB / 2; ++q) {
              const int np = (NB / 2) * part + q;
              unsigned bb[4];
              const int r = 16 * kk + ((lane >> 3) & 1) * 8 + (lane & 7);
              const int c = 2 * np + (lane >> 4);
              kvx_ldm4t(bb, vs + r * D + 8 * (c ^ (r & 7)));
              if ((m0_init | m1_init) == 0u) {
                kvx_atx_mma_bf16(o[2 * q],     pa, bb[0], bb[1]);
                kvx_atx_mma_bf16(o[2 * q + 1], pa, bb[2], bb[3]);
              } else {
                const uint8_t*  const vp_h    = U.vp       + kvh_off_pay;
                const uint16_t* const vps_h   = U.vps_bf16 + kvh_off_scl;
                const uint16_t* const vsink_h = U.vsink ? (U.vsink + kvh_off_sink) : nullptr;
                const uint16_t* const vring_h = U.vring ? (U.vring + kvh_off_ring) : nullptr;
                float4 r0 = r4_pv_anc_patch(
                    make_float4(o[2 * q][0], o[2 * q][1], o[2 * q][2], o[2 * q][3]),
                    pa, bb[0], bb[1], vp_h, vps_h, vsink_h, U.sink_n, vring_h, U.ring_cap, phase_thr, plut,
                    base, k0_kk, 16 * np + gi, tig, sig0, sig1, m0_init, m1_init);
                o[2 * q][0] = r0.x; o[2 * q][1] = r0.y; o[2 * q][2] = r0.z; o[2 * q][3] = r0.w;
                float4 r1 = r4_pv_anc_patch(
                    make_float4(o[2 * q + 1][0], o[2 * q + 1][1], o[2 * q + 1][2], o[2 * q + 1][3]),
                    pa, bb[2], bb[3], vp_h, vps_h, vsink_h, U.sink_n, vring_h, U.ring_cap, phase_thr, plut,
                    base, k0_kk, 16 * np + 8 + gi, tig, sig0, sig1, m0_init, m1_init);
                o[2 * q + 1][0] = r1.x; o[2 * q + 1][1] = r1.y; o[2 * q + 1][2] = r1.z; o[2 * q + 1][3] = r1.w;
              }
            }
          }
        }
      }

      if (t == ntiles) break;

      // 2. Register-Direct QK^T MMA for tile `t` (direct `r4_hmul2` + `s[w]` accumulation!)
      if (busy) {
        const int kt0 = tbeg + t * R4_KT;
        const bool is_ring  = tile_is_ring(t);
        const bool has_sink = (U.sink_n > 0 && U.ksink != nullptr && kt0 < U.sink_n);

        float anc_sc[2][2];
        bool qk_tile_anc = false;
        if constexpr (WITH_WK) {
          anc_sc[0][0] = anc_sc[0][1] = anc_sc[1][0] = anc_sc[1][1] = -__int_as_float(0x7f800000u);
          qk_tile_anc = ((anc_pack & 0x80000000u) != 0u) && (kt0 + R4_KT > base);
          if (qk_tile_anc) {
            const int wlo = kt0 + 8 * JW * part, whi = wlo + 8 * JW;
            r4_qk_anc_scores(anc_sc, qa, U, kvh_off_pay, kvh_off_scl, kvh_off_sink, kvh_off_ring,
                             plut, anc_pack, base, phase_thr, lo0, ph0, lo1, ph1, wlo, whi, tig);
          }
        }
        (void)anc_sc; (void)qk_tile_anc;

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
              float v = s[w][c];
              if (key >= (h ? lo1 : lo0) && key < (h ? ph1 : ph0)) {
                if constexpr (WITH_WK) {
                  if (qk_tile_anc) {
                    const int mh = base + (int)((anc_pack >> (16 + 5 * h)) & 31u);
                    if (key >= mh) v = (key == mh) ? anc_sc[h][0] : anc_sc[h][1];
                  }
                }
              } else {
                v = -__int_as_float(0x7f800000u);
              }
              s[w][c] = v;
            }
            x_mx[tile][j][lane] = make_float2(fmaxf(s[w][0], s[w][1]), fmaxf(s[w][2], s[w][3]));
          }
        } else {
          const uint16_t* const ksink_h = U.ksink ? (U.ksink + kvh_off_sink) : nullptr;
          const uint16_t* const kring_h = U.kring ? (U.kring + kvh_off_ring) : nullptr;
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
              float v = s[w][c];
              if (key >= (h ? lo1 : lo0) && key < (h ? ph1 : ph0)) {
                if constexpr (WITH_WK) {
                  if (qk_tile_anc) {
                    const int mh = base + (int)((anc_pack >> (16 + 5 * h)) & 31u);
                    if (key >= mh) v = (key == mh) ? anc_sc[h][0] : anc_sc[h][1];
                  }
                }
              } else {
                v = -__int_as_float(0x7f800000u);
              }
              s[w][c] = v;
            }
            x_mx[tile][j][lane] = make_float2(fmaxf(s[w][0], s[w][1]), fmaxf(s[w][2], s[w][3]));
          }
        }
      }

      kvx_waitn<NST - 2>();
      __syncthreads();
      if (t + NST < ntiles) load_tile(t + NST, 0);
      kvx_commit();

      // 3. Online Softmax + FP32 `vsc` folding (exact match to Engine 2 & KV5!)
      if (busy) {
        const float* const vsc = vsc2 + (size_t)(t & 1) * R4_KT;
        const int kt0 = tbeg + t * R4_KT;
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
          float va0 = vsc[kk0], vb0 = vsc[kk0 + 1];
          float va1 = va0,      vb1 = vb0;
          if constexpr (WITH_WK) {
            if (((anc_pack & 0x80000000u) != 0u) && (kt0 + R4_KT > base)) {
              va0 = r4_anc_vsc<true>(U, kvh_off_scl, anc_pack, base, phase_thr, kt0, 0, kt0 + kk0,     lo0, ph0, va0);
              vb0 = r4_anc_vsc<true>(U, kvh_off_scl, anc_pack, base, phase_thr, kt0, 0, kt0 + kk0 + 1, lo0, ph0, vb0);
              va1 = r4_anc_vsc<true>(U, kvh_off_scl, anc_pack, base, phase_thr, kt0, 1, kt0 + kk0,     lo1, ph1, va1);
              vb1 = r4_anc_vsc<true>(U, kvh_off_scl, anc_pack, base, phase_thr, kt0, 1, kt0 + kk0 + 1, lo1, ph1, vb1);
            }
          }
          x_p[tile][j][lane] = make_uint2(
              kvx_pack_bf16x2(s[w][0] * va0, s[w][1] * vb0),
              kvx_pack_bf16x2(s[w][2] * va1, s[w][3] * vb1));
        }
      }
      if (!SKEW && t + 1 < ntiles) convert_v(t + 1);
    }

    // 4. Exact causal diagonal `self_` + partial writeback
    if (is_compute) {
      const uint8_t*  const kp_h    = U.kp       + kvh_off_pay;
      const uint8_t*  const vp_h    = U.vp       + kvh_off_pay;
      const uint16_t* const kps_h   = U.kps_bf16 + kvh_off_scl;
      const uint16_t* const vps_h   = U.vps_bf16 + kvh_off_scl;
      const uint16_t* const ksink_h = U.ksink ? (U.ksink + kvh_off_sink) : nullptr;
      const uint16_t* const vsink_h = U.vsink ? (U.vsink + kvh_off_sink) : nullptr;
      const uint16_t* const kring_h = U.kring ? (U.kring + kvh_off_ring) : nullptr;
      const uint16_t* const vring_h = U.vring ? (U.vring + kvh_off_ring) : nullptr;

      #pragma unroll
      for (int h = 0; h < 2; ++h) {
        const R4Row r = r4_row<TPC, WITH_WK>(U, base, t0, tile, gi, h, kvh, split);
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
            const uint8_t*  kr_pay = kp_h  + row * R4_PB;
            const uint16_t* kr_scl = kps_h + row * 4;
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
            const uint8_t*  vr_pay = vp_h  + row * R4_PB;
            const uint16_t* vr_scl = vps_h + row * 4;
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
        const int nh = (A.tp == 2) ? (Q35_NH / 2) : Q35_NH;
        const size_t pidx = ((size_t)r.tk * A.splits + split) * nh + r.hd;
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

// ============================================================================
// Engine 2: `q35_atxpk4_rotg4_kernel` (M >= 3 — 3-Group 12-Warp Pipelined K/V + Pure `ldmatrix.x4`!)
// ============================================================================
template <int RT, int WPT, bool WITH_WK, bool HEAD_FIRST = false>
__global__ void __launch_bounds__(RT * WPT * 32, 1)
q35_atxpk4_rotg4_kernel(Q35AtxKvxArgs U) {
  constexpr int TPC = (16 * RT) / 6;
  constexpr int JW  = 4 / WPT;
  constexpr int NB  = 32 / WPT;
  constexpr int NW  = RT * WPT;
  constexpr int D   = R4_D;

  static_assert(NW == 12, "pk4 requires 12 warps (3 pipeline groups of 4 warps)");
  static_assert(r4_pk4_smem() + r4_static_smem<RT>() <= 101376, "pk4 SMEM exceeds sm_120 99 KB limit");

  const Q35AttnArgs& A = U.a;
  extern __shared__ __align__(16) uint16_t usm[];
  __shared__ int s_lo, s_hi, s_tmin, s_tmax;
  __shared__ float2 x_mx[RT][4][32];
  __shared__ float2 x_sm[RT][4][32];
  __shared__ uint2  x_p[RT][4][32];
  __shared__ float  sc2[2][2][R4_KT];

  const int t0    = blockIdx.x * TPC;
  const int split = blockIdx.y;
  const int kvh   = blockIdx.z;
  const int warp  = threadIdx.x >> 5;
  const int lane  = threadIdx.x & 31;
  const int tile  = warp / WPT;
  const int part  = warp % WPT;
  const int gi    = lane >> 2;
  const int tig   = lane & 3;
  const int grp   = warp >> 2;
  const int cid   = threadIdx.x & 127;
  const bool early = (A.early != 0);

  // Dynamic SMEM partitioning (74.5 KB; total with static RT=6 = 93.0 KB <= 99 KB!)
  uint16_t* const kt_b  = usm;                                                // 32,768 B
  uint16_t* const vt_b  = kt_b + (size_t)2 * R4_KT * D;                       // 32,768 B
  uint8_t*  const stg   = reinterpret_cast<uint8_t*>(vt_b + (size_t)2 * R4_KT * D); // 8,192 B
  uint64_t* const s_scl = reinterpret_cast<uint64_t*>(stg + R4_SREG);         // 512 B
  uint32_t* const plut  = reinterpret_cast<uint32_t*>(s_scl + 2 * R4_KT);     // 2,048 B

  r4_init_plut(plut);

  if (!early) { pdl_wait(); pdl_trigger(); }
  const int base = *A.d_pos;

  const R4Row r0_init = r4_row<TPC, WITH_WK>(U, base, t0, tile, gi, 0, kvh, split);
  const R4Row r1_init = r4_row<TPC, WITH_WK>(U, base, t0, tile, gi, 1, kvh, split);
  if (!__syncthreads_or(r0_init.act || r1_init.act)) {
    if (early) { pdl_wait(); pdl_trigger(); }
    return;
  }

  uint32_t anc_pack = 0u;
  if constexpr (WITH_WK) {
    if (U.wk && U.wk[48] == 2) {
      const uint32_t a0  = r0_init.v ? (uint32_t)U.wk[112 + r0_init.tk] : 0u;
      const uint32_t a1  = r1_init.v ? (uint32_t)U.wk[112 + r1_init.tk] : 0u;
      const uint32_t m0o = r0_init.v ? ((uint32_t)U.wk[96 + r0_init.tk] & 31u) : 0u;
      const uint32_t m1o = r1_init.v ? ((uint32_t)U.wk[96 + r1_init.tk] & 31u) : 0u;
      anc_pack = a0 | (a1 << 8) | (m0o << 16) | (m1o << 21)
               | (__any_sync(0xffffffffu, (a0 | a1) != 0u) ? 0x80000000u : 0u);
    }
  }

  if (threadIdx.x == 0) { s_tmin = 0x7fffffff; s_tmax = 0; }
  __syncthreads();
  if (U.local_shift > 0 && U.kring != nullptr) {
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
  const size_t kvh_off_pay  = (size_t)kvh * A.max_ctx * R4_PB;
  const size_t kvh_off_scl  = (size_t)kvh * A.max_ctx * 4;
  const size_t kvh_off_sink = (size_t)kvh * U.sink_cap * D;
  const size_t kvh_off_ring = (size_t)kvh * U.ring_cap * D;

  for (int phase = 0; phase < n_phases; ++phase) {
    const int  phase_thr = (phase == 0) ? tmin_cta : tmax_cta;
    const bool early_p   = early && (phase == 0);

    const R4Row rp0 = r4_row<TPC, WITH_WK>(U, base, t0, tile, gi, 0, kvh, split);
    const R4Row rp1 = r4_row<TPC, WITH_WK>(U, base, t0, tile, gi, 1, kvh, split);
    const bool vrow0 = rp0.v && (n_phases == 1 || rp0.loc_thr == phase_thr);
    const bool vrow1 = rp1.v && (n_phases == 1 || rp1.loc_thr == phase_thr);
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
      if (U.kring == nullptr) return false;
      const int k0 = tbeg + t_idx * R4_KT;
      return (k0 >= phase_thr) && (U.sink_n == 0 || k0 >= U.sink_n);
    };

    auto load_part = [&](int kv, int t_idx, int pt, int tid, int nthr) {
      if (tile_is_ring(t_idx)) return;
      const int k0 = tbeg + t_idx * R4_KT;
      uint8_t*  const sb = stg   + (kv ? R4_KREG : 0);
      uint64_t* const sc = s_scl + kv * R4_KT;
      const uint8_t*  const pg = (kv ? U.vp       : U.kp)       + kvh_off_pay;
      const uint16_t* const sg = (kv ? U.vps_bf16 : U.kps_bf16) + kvh_off_scl;
      auto mine = [&](int kidx) { return pt == 0 || (pt == 1 ? kidx < base : kidx >= base); };

      for (int c = tid; c < R4_KT * 8; c += nthr) {
        const int key  = c >> 3;
        const int g    = c & 7;
        const int kidx = k0 + key;
        uint8_t* const dst = sb + (size_t)key * R4_PB + (g << 4);
        if (kidx >= klo && kidx < khi && (U.sink_n == 0 || kidx >= U.sink_n)) {
          if (mine(kidx)) kvx_cp16(dst, pg + (size_t)kidx * R4_PB + (g << 4));
        } else if (pt != 2) {
          *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      for (int key = tid; key < R4_KT; key += nthr) {
        const int kidx = k0 + key;
        uint64_t* const dst = sc + key;
        if (kidx >= klo && kidx < khi && (U.sink_n == 0 || kidx >= U.sink_n)) {
          if (mine(kidx)) kvx_cp8(dst, sg + (size_t)kidx * 4);
        } else if (pt != 2) {
          *dst = 0ull;
        }
      }
    };

    auto convert_part = [&](int kv, int t_idx, int b, int tid, int nthr) {
      const int k0 = tbeg + t_idx * R4_KT;
      uint16_t* const dst_buf = (kv ? vt_b : kt_b) + (size_t)b * R4_KT * D;
      const uint8_t*  const src_pay = stg   + (kv ? R4_KREG : 0);
      const uint64_t* const src_scl = s_scl + kv * R4_KT;
      const float extra_mul = kv ? 1.0f : 0.0625f;
      const bool is_ring  = tile_is_ring(t_idx);
      const bool has_sink = (U.sink_n > 0 && (kv ? U.vsink : U.ksink) != nullptr && k0 < U.sink_n);

      if (!is_ring && !has_sink) {
        for (int idx = tid; idx < R4_KT * 32; idx += nthr) {
          const int key = idx >> 5;
          const int c   = idx & 31;
          const uint64_t pk = src_scl[key];
          const uint32_t* tab = plut + (((pk >> 15) & 1u) << 8);
          const unsigned rg_bf2 = R4_RG_BF2[(pk >> (16 + 6 * (c >> 2))) & 63ull];
          const uint32_t w32 = reinterpret_cast<const uint32_t*>(src_pay + (size_t)key * R4_PB)[c];
          const uint4 u4 = make_uint4(
              r4_hmul2(tab[ w32        & 0xFFu], rg_bf2),
              r4_hmul2(tab[(w32 >>  8) & 0xFFu], rg_bf2),
              r4_hmul2(tab[(w32 >> 16) & 0xFFu], rg_bf2),
              r4_hmul2(tab[(w32 >> 24) & 0xFFu], rg_bf2));
          uint16_t* const row = dst_buf + (size_t)key * D;
          *reinterpret_cast<uint4*>(row + 8 * (c ^ (key & 7))) = u4;
        }
        for (int key = tid; key < R4_KT; key += nthr) {
          sc2[b][kv][key] = r4_scale_base(src_scl[key], extra_mul);
        }
      } else {
        const uint16_t* const sink_h = (kv ? U.vsink : U.ksink) ? ((kv ? U.vsink : U.ksink) + kvh_off_sink) : nullptr;
        const uint16_t* const ring_h = (kv ? U.vring : U.kring) ? ((kv ? U.vring : U.kring) + kvh_off_ring) : nullptr;
        const int r0 = (ring_h != nullptr) ? (k0 % U.ring_cap) : 0;
        for (int idx = tid; idx < R4_KT * 32; idx += nthr) {
          const int key  = idx >> 5;
          const int c    = idx & 31;
          const int kidx = k0 + key;
          uint4 u4;
          if (kidx < klo || kidx >= khi) {
            u4 = make_uint4(0u, 0u, 0u, 0u);
          } else if (has_sink && kidx < U.sink_n) {
            u4 = __ldg(reinterpret_cast<const uint4*>(sink_h + (size_t)kidx * D + 8 * c));
          } else if (is_ring || (ring_h != nullptr && kidx >= phase_thr)) {
            u4 = __ldg(reinterpret_cast<const uint4*>(ring_h + (size_t)(r0 + key) * D + 8 * c));
          } else {
            const uint64_t pk = src_scl[key];
            const uint32_t* tab = plut + (((pk >> 15) & 1u) << 8);
            const unsigned rg_bf2 = R4_RG_BF2[(pk >> (16 + 6 * (c >> 2))) & 63ull];
            const uint32_t w32 = reinterpret_cast<const uint32_t*>(src_pay + (size_t)key * R4_PB)[c];
            u4 = make_uint4(
                r4_hmul2(tab[ w32        & 0xFFu], rg_bf2),
                r4_hmul2(tab[(w32 >>  8) & 0xFFu], rg_bf2),
                r4_hmul2(tab[(w32 >> 16) & 0xFFu], rg_bf2),
                r4_hmul2(tab[(w32 >> 24) & 0xFFu], rg_bf2));
          }
          uint16_t* const row = dst_buf + (size_t)key * D;
          *reinterpret_cast<uint4*>(row + 8 * (c ^ (key & 7))) = u4;
        }
        for (int key = tid; key < R4_KT; key += nthr) {
          const int kidx = k0 + key;
          if (kidx < klo || kidx >= khi) sc2[b][kv][key] = 0.0f;
          else if ((has_sink && kidx < U.sink_n) || is_ring || (ring_h != nullptr && kidx >= phase_thr)) sc2[b][kv][key] = extra_mul;
          else sc2[b][kv][key] = r4_scale_base(src_scl[key], extra_mul);
        }
      }
    };

    // Prologue: load tile 0 (K + V), run pdl_wait, load Q, convert K(0), prefetch K(1)!
    if (0 < ntiles) {
      load_part(0, 0, early_p ? 1 : 0, threadIdx.x, NW * 32);
      load_part(1, 0, early_p ? 1 : 0, threadIdx.x, NW * 32);
    }
    kvx_commit();
    if (early_p) {
      pdl_wait(); pdl_trigger();
      if (0 < ntiles) {
        load_part(0, 0, 2, threadIdx.x, NW * 32);
        load_part(1, 0, 2, threadIdx.x, NW * 32);
      }
      kvx_commit();
    }
    if (phase == 0) {
      const int nh = (A.tp == 2) ? (Q35_NH / 2) : Q35_NH;
      const unsigned* q0 = reinterpret_cast<const unsigned*>(
          A.q16 + ((size_t)(rp0.v ? rp0.tk : 0) * nh + rp0.hd) * D);
      const unsigned* q1 = reinterpret_cast<const unsigned*>(
          A.q16 + ((size_t)(rp1.v ? rp1.tk : 0) * nh + rp1.hd) * D);
      #pragma unroll
      for (int ks = 0; ks < 16; ++ks) {
        qa[ks][0] = rp0.v ? q0[ks * 8 + tig]     : 0u;
        qa[ks][1] = rp1.v ? q1[ks * 8 + tig]     : 0u;
        qa[ks][2] = rp0.v ? q0[ks * 8 + 4 + tig] : 0u;
        qa[ks][3] = rp1.v ? q1[ks * 8 + 4 + tig] : 0u;
      }
    }
    kvx_waitn<0>();
    __syncthreads();
    if (0 < ntiles) convert_part(0, 0, 0, threadIdx.x, NW * 32);
    __syncthreads();
    if (1 < ntiles) load_part(0, 1, 0, threadIdx.x, NW * 32);
    kvx_commit();
    kvx_waitn<0>();

    const bool busy = __any_sync(0xffffffffu, vrow0 || vrow1);
    float o[NB][4];
    #pragma unroll
    for (int n = 0; n < NB; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
    float s[JW][4], c0 = 1.f, c1 = 1.f;

    for (int t = 0; t <= ntiles; ++t) {
      __syncthreads();
      const bool isK = (grp == t % 3);
      const bool isV = (grp == (t + 1) % 3);

      if (isK) {
        if (t + 1 < ntiles) convert_part(0, t + 1, (t + 1) & 1, cid, 128);
        r4_bar(1 + grp, 128);
        if (t + 2 < ntiles) load_part(0, t + 2, 0, cid, 128);
        kvx_commit();
      }

      // 1. PV MMA for tile `t - 1` (pure `ldmatrix.x4` + `mma`, overlapped with `isK`!)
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

          if constexpr (!WITH_WK) {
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
          } else {
            const int kt0_prev = tbeg + (t - 1) * R4_KT;
            unsigned sig0 = 0u, sig1 = 0u, m0_init = 0u, m1_init = 0u;
            const int k0_kk = kt0_prev + 16 * kk;
            if (((anc_pack & 0x80000000u) != 0u) && (kt0_prev + R4_KT > base)) {
              auto mk_sig = [&](int h) -> unsigned {
                const int ah = (int)((anc_pack >> (8 * h)) & 0xffu);
                if (!ah) return 0u;
                const int mo = (int)((anc_pack >> (16 + 5 * h)) & 31u);
                const int mh = base + mo;
                const int lh = h ? lo1 : lo0, phh = h ? ph1 : ph0;
                const bool h0 = (ah & 0xf) && mh >= lh && mh < phh && mh >= k0_kk && mh < k0_kk + 16;
                const bool h1 = (ah >> 4)  && (mh + 1) >= lh && (mh + 1) < phh && (mh + 1) >= k0_kk && (mh + 1) < k0_kk + 16;
                return (h0 || h1) ? (((unsigned)mo << 8) | (unsigned)ah) : 0u;
              };
              sig0 = mk_sig(0); sig1 = mk_sig(1);
              m0_init = __ballot_sync(0xffffffffu, sig0 != 0u);
              m1_init = __ballot_sync(0xffffffffu, sig1 != 0u);
            }
            #pragma unroll
            for (int q = 0; q < NB / 2; ++q) {
              const int np = (NB / 2) * part + q;
              unsigned bb[4];
              const int r = 16 * kk + ((lane >> 3) & 1) * 8 + (lane & 7);
              const int c = 2 * np + (lane >> 4);
              kvx_ldm4t(bb, vs + r * D + 8 * (c ^ (r & 7)));
              if ((m0_init | m1_init) == 0u) {
                kvx_atx_mma_bf16(o[2 * q],     pa, bb[0], bb[1]);
                kvx_atx_mma_bf16(o[2 * q + 1], pa, bb[2], bb[3]);
              } else {
                const uint8_t*  const vp_h    = U.vp       + kvh_off_pay;
                const uint16_t* const vps_h   = U.vps_bf16 + kvh_off_scl;
                const uint16_t* const vsink_h = U.vsink ? (U.vsink + kvh_off_sink) : nullptr;
                const uint16_t* const vring_h = U.vring ? (U.vring + kvh_off_ring) : nullptr;
                float4 r0 = r4_pv_anc_patch(
                    make_float4(o[2 * q][0], o[2 * q][1], o[2 * q][2], o[2 * q][3]),
                    pa, bb[0], bb[1], vp_h, vps_h, vsink_h, U.sink_n, vring_h, U.ring_cap, phase_thr, plut,
                    base, k0_kk, 16 * np + gi, tig, sig0, sig1, m0_init, m1_init);
                o[2 * q][0] = r0.x; o[2 * q][1] = r0.y; o[2 * q][2] = r0.z; o[2 * q][3] = r0.w;
                float4 r1 = r4_pv_anc_patch(
                    make_float4(o[2 * q + 1][0], o[2 * q + 1][1], o[2 * q + 1][2], o[2 * q + 1][3]),
                    pa, bb[2], bb[3], vp_h, vps_h, vsink_h, U.sink_n, vring_h, U.ring_cap, phase_thr, plut,
                    base, k0_kk, 16 * np + 8 + gi, tig, sig0, sig1, m0_init, m1_init);
                o[2 * q + 1][0] = r1.x; o[2 * q + 1][1] = r1.y; o[2 * q + 1][2] = r1.z; o[2 * q + 1][3] = r1.w;
              }
            }
          }
        }
      }

      if (t == ntiles) break;

      if (isV) {
        convert_part(1, t, t & 1, cid, 128);
        r4_bar(1 + grp, 128);
        if (t + 1 < ntiles) load_part(1, t + 1, 0, cid, 128);
        kvx_commit();
      }

      const int b = t & 1;

      // 2. QK^T MMA for tile `t` (pure `ldmatrix.x4` + `mma`, ZERO `plut`, ZERO bank conflicts!)
      if (busy) {
        const uint16_t* const ks  = kt_b + (size_t)b * R4_KT * D;
        const float*    const ksc = sc2[b][0];
        const int kt0 = tbeg + t * R4_KT;

        float anc_sc[2][2];
        bool qk_tile_anc = false;
        if constexpr (WITH_WK) {
          anc_sc[0][0] = anc_sc[0][1] = anc_sc[1][0] = anc_sc[1][1] = -__int_as_float(0x7f800000u);
          qk_tile_anc = ((anc_pack & 0x80000000u) != 0u) && (kt0 + R4_KT > base);
          if (qk_tile_anc) {
            const int wlo = kt0 + 8 * JW * part, whi = wlo + 8 * JW;
            r4_qk_anc_scores(anc_sc, qa, U, kvh_off_pay, kvh_off_scl, kvh_off_sink, kvh_off_ring,
                             plut, anc_pack, base, phase_thr, lo0, ph0, lo1, ph1, wlo, whi, tig);
          }
        }
        (void)anc_sc; (void)qk_tile_anc;

        #pragma unroll
        for (int w = 0; w < JW; ++w) {
          const int j = JW * part + w;
          s[w][0] = s[w][1] = s[w][2] = s[w][3] = 0.f;
          #pragma unroll
          for (int kp = 0; kp < 8; ++kp) {
            unsigned bb[4];
            const int r = 8 * j + (lane & 7);
            const int c = 4 * kp + (lane >> 3);
            kvx_ldm4(bb, ks + r * D + 8 * (c ^ (r & 7)));
            kvx_atx_mma_bf16(s[w], qa[2 * kp + 0], bb[0], bb[1]);
            kvx_atx_mma_bf16(s[w], qa[2 * kp + 1], bb[2], bb[3]);
          }
          const float sv0 = ksc[8 * j + 2 * tig];
          const float sv1 = ksc[8 * j + 2 * tig + 1];
          s[w][0] = __fmul_rn(s[w][0], sv0);
          s[w][1] = __fmul_rn(s[w][1], sv1);
          s[w][2] = __fmul_rn(s[w][2], sv0);
          s[w][3] = __fmul_rn(s[w][3], sv1);
          #pragma unroll
          for (int c = 0; c < 4; ++c) {
            const int kk = 8 * j + 2 * tig + (c & 1), key = kt0 + kk, h = c >> 1;
            float v = s[w][c];
            if (key >= (h ? lo1 : lo0) && key < (h ? ph1 : ph0)) {
              if constexpr (WITH_WK) {
                if (qk_tile_anc) {
                  const int mh = base + (int)((anc_pack >> (16 + 5 * h)) & 31u);
                  if (key >= mh) v = (key == mh) ? anc_sc[h][0] : anc_sc[h][1];
                }
              }
            } else {
              v = -__int_as_float(0x7f800000u);
            }
            s[w][c] = v;
          }
          x_mx[tile][j][lane] = make_float2(fmaxf(s[w][0], s[w][1]), fmaxf(s[w][2], s[w][3]));
        }
      }

      __syncthreads();

      // 3. Online Softmax + FP32 `vsc` folding
      if (busy) {
        const float* const vsc = sc2[b][1];
        const int kt0 = tbeg + t * R4_KT;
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
          float va0 = vsc[kk0], vb0 = vsc[kk0 + 1];
          float va1 = va0,      vb1 = vb0;
          if constexpr (WITH_WK) {
            if (((anc_pack & 0x80000000u) != 0u) && (kt0 + R4_KT > base)) {
              va0 = r4_anc_vsc<true>(U, kvh_off_scl, anc_pack, base, phase_thr, kt0, 0, kt0 + kk0,     lo0, ph0, va0);
              vb0 = r4_anc_vsc<true>(U, kvh_off_scl, anc_pack, base, phase_thr, kt0, 0, kt0 + kk0 + 1, lo0, ph0, vb0);
              va1 = r4_anc_vsc<true>(U, kvh_off_scl, anc_pack, base, phase_thr, kt0, 1, kt0 + kk0,     lo1, ph1, va1);
              vb1 = r4_anc_vsc<true>(U, kvh_off_scl, anc_pack, base, phase_thr, kt0, 1, kt0 + kk0 + 1, lo1, ph1, vb1);
            }
          }
          x_p[tile][j][lane] = make_uint2(
              kvx_pack_bf16x2(s[w][0] * va0, s[w][1] * vb0),
              kvx_pack_bf16x2(s[w][2] * va1, s[w][3] * vb1));
        }
      }
      kvx_waitn<0>();
    }

    // 4. Exact causal diagonal `self_` + partial writeback
    const uint8_t*  const kp_h    = U.kp       + kvh_off_pay;
    const uint8_t*  const vp_h    = U.vp       + kvh_off_pay;
    const uint16_t* const kps_h   = U.kps_bf16 + kvh_off_scl;
    const uint16_t* const vps_h   = U.vps_bf16 + kvh_off_scl;
    const uint16_t* const ksink_h = U.ksink ? (U.ksink + kvh_off_sink) : nullptr;
    const uint16_t* const vsink_h = U.vsink ? (U.vsink + kvh_off_sink) : nullptr;
    const uint16_t* const kring_h = U.kring ? (U.kring + kvh_off_ring) : nullptr;
    const uint16_t* const vring_h = U.vring ? (U.vring + kvh_off_ring) : nullptr;

    #pragma unroll
    for (int h = 0; h < 2; ++h) {
      const R4Row r = r4_row<TPC, WITH_WK>(U, base, t0, tile, gi, h, kvh, split);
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
          const uint8_t*  kr_pay = kp_h  + row * R4_PB;
          const uint16_t* kr_scl = kps_h + row * 4;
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
          const uint8_t*  vr_pay = vp_h  + row * R4_PB;
          const uint16_t* vr_scl = vps_h + row * 4;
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
      const int nh = (A.tp == 2) ? (Q35_NH / 2) : Q35_NH;
      const size_t pidx = HEAD_FIRST
          ? ((size_t)r.tk * nh + r.hd) * A.splits + split
          : ((size_t)r.tk * A.splits + split) * nh + r.hd;
      if (tig == 0 && part == 0) { A.pm[pidx] = m; A.pl[pidx] = l; }
      float* const pa = A.pacc + pidx * D + 2 * tig;
      #pragma unroll
      for (int n = 0; n < NB; ++n) {
        *reinterpret_cast<float2*>(pa + 8 * (NB * part + n)) =
            make_float2(o[n][2 * h], o[n][2 * h + 1]);
      }
    }
    if (phase + 1 < n_phases) { kvx_waitn<0>(); __syncthreads(); }
  }
}

static void init_q35_atx_rotg4_attrs() {
  constexpr int sm3 = (int)r4_pk3_smem<3>();
  constexpr int sm4 = (int)r4_pk4_smem();
  auto set = [&](const void* fn, int sm) {
    cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, sm);
  };
  set((const void*)q35_atxpk3_rotg4_kernel<1, 4, 3, true, 4, false>, sm3);
  set((const void*)q35_atxpk3_rotg4_kernel<1, 4, 3, true, 4, true>,  sm3);
  set((const void*)q35_atxpk4_rotg4_kernel<3, 4, false, false>, sm4);
  set((const void*)q35_atxpk4_rotg4_kernel<3, 4, true,  false>, sm4);
  set((const void*)q35_atxpk4_rotg4_kernel<6, 2, false, false>, sm4);
  set((const void*)q35_atxpk4_rotg4_kernel<6, 2, true,  false>, sm4);
  set((const void*)q35_atxpk4_rotg4_kernel<6, 2, false, true>,  sm4);
}

static bool launch_q35_atx_rotg4_impl(const Q35AtxKvxArgs& U, cudaStream_t st, bool allow_head_first) {
  constexpr size_t sm3 = r4_pk3_smem<3>();
  constexpr size_t sm4 = r4_pk4_smem();
  const int M  = U.a.M;
  const int sp = U.a.splits;
  const int kvh_n = (U.a.tp == 2) ? (Q35_KVH / 2) : Q35_KVH;
  const bool with_wk = (U.wk != nullptr);

  if (allow_head_first && M == 64 && !with_wk && sp == 42 &&
      (U.a.splits_short == 0 || U.a.splits_short == 31)) {
    launch_k(q35_atxpk4_rotg4_kernel<6, 2, false, true>,
             dim3(4, sp, kvh_n), dim3(384), sm4, st, U);
    return true;
  }
  if (M <= 2) {
    const dim3 grid((M + 1) / 2, sp, kvh_n);
    if (with_wk) launch_k(q35_atxpk3_rotg4_kernel<1, 4, 3, true, 4, true>,  grid, dim3(256), sm3, st, U);
    else         launch_k(q35_atxpk3_rotg4_kernel<1, 4, 3, true, 4, false>, grid, dim3(256), sm3, st, U);
  } else if (M <= 8) {
    const dim3 grid((M + 7) / 8, sp, kvh_n);
    if (with_wk) launch_k(q35_atxpk4_rotg4_kernel<3, 4, true,  false>, grid, dim3(384), sm4, st, U);
    else         launch_k(q35_atxpk4_rotg4_kernel<3, 4, false, false>, grid, dim3(384), sm4, st, U);
  } else {
    const dim3 grid((M + 15) / 16, sp, kvh_n);
    if (with_wk) launch_k(q35_atxpk4_rotg4_kernel<6, 2, true,  false>, grid, dim3(384), sm4, st, U);
    else         launch_k(q35_atxpk4_rotg4_kernel<6, 2, false, false>, grid, dim3(384), sm4, st, U);
  }
  return false;
}
#endif // !YSKN_ROTG4_MS_TU

#endif // KVX_ROTG4
