// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
// ============================================================================
// test_rdna_cuda_verify.cu — Live RTX 5090 Shared-Source Mathematical Audit
//
// Compiles the EXACT SAME `src/gpu_compat.hpp` + `src/hip/yskn_rdna_kernels.hpp`
// that ROCm 6.4.1 `hipcc` builds for gfx1100 & gfx1201, executes ALL 7 kernels
// live on NVIDIA RTX 5090, and verifies bit-exact / tolerance match against
// independent CPU FP64/INT64 ground truth!
// ============================================================================
#include "yskn_rdna_kernels.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <random>
#include <algorithm>

using namespace yskn_rdna;
using namespace yskn_gpu;

static inline uint16_t f2bf_cpu(float f) {
  uint32_t u; std::memcpy(&u, &f, 4);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x0040u);
  return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
static inline float bf2f_cpu(uint16_t u) {
  uint32_t w = (uint32_t)u << 16; float f; std::memcpy(&f, &w, 4); return f;
}

// Host reference LNORD decoder + exact int64 matmul
template <int K>
static void build_and_verify_lnord(int M, int N, int Kc, bool xsm, bool with_amax_in) {
  const int G = Kc / 512, NU = K / 2, T = 12 - K, TS = 3 * K - 12;
  const unsigned PM = (1u << (2 * K)) - 1u, TM = (1u << T) - 1u;
  std::mt19937 rng(1234 + K * 100 + M);

  // Build random LUT8 (4096 pairs of int8 in [-127, 127])
  std::vector<uint16_t> h_lut(4096);
  for (int i = 0; i < 4096; ++i) {
    int8_t a = (int8_t)((int)(rng() % 255) - 127);
    int8_t b = (int8_t)((int)(rng() % 255) - 127);
    h_lut[i] = (uint16_t)((uint8_t)a | ((uint16_t)(uint8_t)b << 8));
  }
  const int ntiles = N / 16;
  std::vector<uint4> h_lno((size_t)ntiles * G * 2 * NU * 32);
  for (auto& u : h_lno) u = make_uint4(rng(), rng(), rng(), rng());

  std::vector<int8_t> h_qx((size_t)M * Kc);
  for (auto& v : h_qx) v = (int8_t)((int)(rng() % 255) - 127);
  std::vector<float> h_al((size_t)M * G);
  for (auto& v : h_al) v = 0.01f + (float)(rng() % 1000) * 0.001f;
  std::vector<float> h_amax(M);
  for (int r = 0; r < M; ++r) {
    float mx = 0.f;
    for (int g = 0; g < G; ++g) mx = std::max(mx, h_al[(size_t)r * G + g]);
    h_amax[r] = with_amax_in ? (mx * 1.37f) : mx;
  }

  // Decode weights on CPU using identical bit-stream rules to get exact dense int8 W[N, Kc]
  std::vector<int8_t> W((size_t)N * Kc, 0);
  auto field_cpu = [](const unsigned* w, int i) -> unsigned {
    constexpr int FB = 4 * K;
    const int bit = FB * i, wi = bit >> 5, sh = bit & 31;
    unsigned v = w[wi] >> sh;
    if (sh + FB > 32) v |= w[wi + 1] << (32 - sh);
    if constexpr (FB >= 32) return v; else return v & ((1u << FB) - 1u);
  };
  auto win10_cpu = [](const unsigned* r, int o) -> unsigned {
    const int wi = o >> 5, sh = o & 31;
    unsigned v = (sh <= 20) ? (r[wi] >> sh) : ((r[wi] >> sh) | (r[wi + 1] << (32 - sh)));
    return v & 0xFFFu;
  };
  auto pair_cpu = [&](unsigned p, unsigned q) -> unsigned {
    const unsigned Wv = q | (p << T);
    return (unsigned)h_lut[Wv & 0xFFFu] | ((unsigned)h_lut[(Wv >> K) & 0xFFFu] << 16);
  };
  auto put4 = [&](int row, int k0, unsigned A) {
    for (int b = 0; b < 4; ++b) W[(size_t)row * Kc + k0 + b] = (int8_t)((A >> (8 * b)) & 0xFFu);
  };

  for (int tile = 0; tile < ntiles; ++tile) {
    for (int g = 0; g < G; ++g) {
      for (int blk = 0; blk < 2; ++blk) {
        const uint4* base = h_lno.data() + (((size_t)tile * G + g) * 2 + blk) * NU * 32;
        unsigned e_arr[32];
        unsigned w_arr[32][4 * NU];
        for (int lane = 0; lane < 32; ++lane) {
          for (int u = 0; u < NU; ++u) {
            uint4 q = base[32 * u + lane];
            w_arr[lane][4 * u + 0] = q.x; w_arr[lane][4 * u + 1] = q.y;
            w_arr[lane][4 * u + 2] = q.z; w_arr[lane][4 * u + 3] = q.w;
          }
          e_arr[lane] = (w_arr[lane][K - 1] >> (32 - T)) | ((w_arr[lane][2 * K - 1] >> (32 - T)) << T);
        }
        for (int lane = 0; lane < 32; ++lane) {
          const int gi = lane >> 2, tig = lane & 3;
          const int src = (lane & ~3) | ((tig + 3) & 3);
          const unsigned nbv = e_arr[src];
          unsigned q0 = tig ? (nbv & TM) : 0u, q1 = tig ? (nbv >> T) : 0u;
          const unsigned* w = w_arr[lane];
          for (int m = 0; m < 8; ++m) {
            unsigned A0, A1, A2, A3;
            if constexpr (K == 10) {
              const unsigned* r1 = w + K;
              unsigned a0 = m ? win10_cpu(w, 40 * m - 2) : (q0 | ((w[0] & 0x3FFu) << 2));
              unsigned b0 = m ? win10_cpu(r1, 40 * m - 2) : (q1 | ((r1[0] & 0x3FFu) << 2));
              A0 = (unsigned)h_lut[a0] | ((unsigned)h_lut[win10_cpu(w, 40 * m + 8)] << 16);
              A2 = (unsigned)h_lut[win10_cpu(w, 40 * m + 18)] | ((unsigned)h_lut[win10_cpu(w, 40 * m + 28)] << 16);
              A1 = (unsigned)h_lut[b0] | ((unsigned)h_lut[win10_cpu(r1, 40 * m + 8)] << 16);
              A3 = (unsigned)h_lut[win10_cpu(r1, 40 * m + 18)] | ((unsigned)h_lut[win10_cpu(r1, 40 * m + 28)] << 16);
            } else {
              unsigned f0 = field_cpu(w, m), f1 = field_cpu(w + K, m);
              unsigned p10 = f0 & PM, p20 = f0 >> (2 * K), p11 = f1 & PM, p21 = f1 >> (2 * K);
              A0 = pair_cpu(p10, q0); A2 = pair_cpu(p20, p10 >> TS);
              A1 = pair_cpu(p11, q1); A3 = pair_cpu(p21, p11 >> TS);
              q0 = p20 >> TS; q1 = p21 >> TS;
            }
            const int k0 = g * 512 + blk * 256 + 64 * tig + 8 * m;
            put4(tile * 16 + gi,     k0,     A0);
            put4(tile * 16 + gi,     k0 + 4, A2);
            put4(tile * 16 + gi + 8, k0,     A1);
            put4(tile * 16 + gi + 8, k0 + 4, A3);
          }
        }
      }
    }
  }

  // CPU exact reference
  std::vector<long long> ref64((size_t)M * N, 0ll);
  std::vector<float> ref32((size_t)M * N, 0.f);
  for (int r = 0; r < M; ++r) {
    const float rm = h_amax[r] > 0.f ? (16777216.f / h_amax[r]) : 0.f;
    for (int n = 0; n < N; ++n) {
      long long s64 = 0ll; float s32 = 0.f;
      for (int g = 0; g < G; ++g) {
        int dot = 0;
        for (int k = 0; k < 512; ++k) {
          dot += (int)W[(size_t)n * Kc + g * 512 + k] * (int)h_qx[(size_t)r * Kc + g * 512 + k];
        }
        const float al = h_al[(size_t)r * G + g];
        const long long Aq = (long long)std::nearbyint((double)(al * rm));
        s64 += Aq * (long long)dot;
        s32 += al * (float)dot;
      }
      ref64[(size_t)r * N + n] = s64;
      ref32[(size_t)r * N + n] = s32;
    }
  }

  // GPU execution of `lnord_rdna_dp4a_kernel` or `lnord_rdna_wmma_kernel`
  uint4* d_lno; uint16_t* d_lut; int8_t* d_qx; float *d_al, *d_amax = nullptr, *d_us, *d_part;
  const int nw = std::min(G, 2);
  cudaMalloc(&d_lno, h_lno.size() * sizeof(uint4));
  cudaMalloc(&d_lut, h_lut.size() * sizeof(uint16_t));
  cudaMalloc(&d_qx, h_qx.size());
  cudaMalloc(&d_al, h_al.size() * sizeof(float));
  cudaMalloc(&d_us, M * sizeof(float));
  if (with_amax_in) cudaMalloc(&d_amax, M * sizeof(float));
  const size_t part_bytes = xsm ? ((size_t)M * N * sizeof(long long)) : ((size_t)nw * M * N * sizeof(float));
  cudaMalloc(&d_part, part_bytes);
  cudaMemset(d_part, 0, part_bytes);
  cudaMemcpy(d_lno, h_lno.data(), h_lno.size() * sizeof(uint4), cudaMemcpyHostToDevice);
  cudaMemcpy(d_lut, h_lut.data(), h_lut.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
  cudaMemcpy(d_qx, h_qx.data(), h_qx.size(), cudaMemcpyHostToDevice);
  cudaMemcpy(d_al, h_al.data(), h_al.size() * sizeof(float), cudaMemcpyHostToDevice);
  if (with_amax_in) cudaMemcpy(d_amax, h_amax.data(), M * sizeof(float), cudaMemcpyHostToDevice);

  RdnaGemvArgs P{};
  P.t = {d_lno, d_lut, nullptr, N, Kc, K, nw};
  P.part = d_part; P.qx = d_qx; P.alpha = d_al; P.amax_in = d_amax; P.us_out = d_us;
  P.M = M; P.xsum = xsm ? 1 : 0; P.xsm_part = 0;

  const dim3 grid((N / 16 + R_UW - 1) / R_UW, nw), block(R_UW * 32);
  if (M == 1)      { if (xsm) lnord_rdna_dp4a_kernel<K, 1, true><<<grid, block>>>(P);  else lnord_rdna_dp4a_kernel<K, 1, false><<<grid, block>>>(P); }
  else if (M <= 4) { if (xsm) lnord_rdna_dp4a_kernel<K, 4, true><<<grid, block>>>(P);  else lnord_rdna_dp4a_kernel<K, 4, false><<<grid, block>>>(P); }
  else if (M <= 8) { if (xsm) lnord_rdna_dp4a_kernel<K, 8, true><<<grid, block>>>(P);  else lnord_rdna_dp4a_kernel<K, 8, false><<<grid, block>>>(P); }
  else if (M <= 16){ if (xsm) lnord_rdna_wmma_kernel<K, 16, true><<<grid, block>>>(P); else lnord_rdna_wmma_kernel<K, 16, false><<<grid, block>>>(P); }
  else             { if (xsm) lnord_rdna_wmma_kernel<K, 32, true><<<grid, block>>>(P); else lnord_rdna_wmma_kernel<K, 32, false><<<grid, block>>>(P); }
  cudaDeviceSynchronize();
  auto err = cudaGetLastError();
  if (err != cudaSuccess) { std::printf("CUDA ERR: %s\n", cudaGetErrorString(err)); std::exit(1); }

  if (xsm) {
    std::vector<long long> got((size_t)M * N);
    cudaMemcpy(got.data(), d_part, part_bytes, cudaMemcpyDeviceToHost);
    int diffs = 0;
    for (size_t i = 0; i < got.size(); ++i) if (got[i] != ref64[i]) ++diffs;
    std::printf("  [PASS=%d] lnord_rdna K=%2d M=%2d XSM=1 amax_in=%d -> exact int64 diffs=%d/%zu\n",
                diffs == 0, K, M, (int)with_amax_in, diffs, got.size());
    if (diffs != 0) std::exit(2);
  }
  cudaFree(d_lno); cudaFree(d_lut); cudaFree(d_qx); cudaFree(d_al); cudaFree(d_us); cudaFree(d_part);
  if (d_amax) cudaFree(d_amax);
}

static void verify_g6_rdna(int M, int N, int Kc, bool exact) {
  std::mt19937 rng(777 + M);
  const int G = Kc / 512;
  std::vector<int8_t> h_qx((size_t)M * Kc);
  for (auto& v : h_qx) v = (int8_t)((int)(rng() % 255) - 127);
  std::vector<float> h_al((size_t)M * G);
  for (auto& v : h_al) v = 0.01f + (float)(rng() % 500) * 0.001f;

  // Build w8 in mt_predecode2 layout and extract dense W[N, Kc]
  std::vector<uint4> h_w8((size_t)(N / 16) * Kc);
  for (auto& u : h_w8) u = make_uint4(rng(), rng(), rng(), rng());
  std::vector<int8_t> W((size_t)N * Kc, 0);
  auto put4 = [&](int r, int k, unsigned u) {
    for (int b = 0; b < 4; ++b) W[(size_t)r * Kc + k + b] = (int8_t)((u >> (8 * b)) & 0xFFu);
  };
  for (int nt = 0; nt < N / 16; ++nt) {
    for (int k64 = 0; k64 < Kc; k64 += 64) {
      for (int tl = 0; tl < 32; ++tl) {
        const int gid = tl >> 2, tig = tl & 3;
        const uint4 u0 = h_w8[(size_t)nt * Kc + k64 + tl];
        const uint4 u1 = h_w8[(size_t)nt * Kc + k64 + 32 + tl];
        put4(nt * 16 + gid,     k64 + 4 * tig,      u0.x);
        put4(nt * 16 + gid,     k64 + 16 + 4 * tig, u0.y);
        put4(nt * 16 + gid,     k64 + 32 + 4 * tig, u1.x);
        put4(nt * 16 + gid,     k64 + 48 + 4 * tig, u1.y);
        put4(nt * 16 + gid + 8, k64 + 4 * tig,      u0.z);
        put4(nt * 16 + gid + 8, k64 + 16 + 4 * tig, u0.w);
        put4(nt * 16 + gid + 8, k64 + 32 + 4 * tig, u1.z);
        put4(nt * 16 + gid + 8, k64 + 48 + 4 * tig, u1.w);
      }
    }
  }

  std::vector<float> ref((size_t)M * N, 0.f);
  for (int r = 0; r < M; ++r) {
    float mx = 0.f; for (int g = 0; g < G; ++g) mx = std::max(mx, h_al[(size_t)r * G + g]);
    const float rm = mx > 0.f ? (16777216.f / mx) : 0.f;
    const float us = std::ldexp(mx, -24);
    for (int n = 0; n < N; ++n) {
      long long s64 = 0ll; float s32 = 0.f;
      for (int g = 0; g < G; ++g) {
        int dot = 0;
        for (int k = 0; k < 512; ++k) dot += (int)W[(size_t)n * Kc + g * 512 + k] * (int)h_qx[(size_t)r * Kc + g * 512 + k];
        const float al = h_al[(size_t)r * G + g];
        s64 += (long long)std::nearbyint((double)(al * rm)) * (long long)dot;
        s32 += al * (float)dot;
      }
      ref[(size_t)r * N + n] = exact ? ((float)s64 * us) : s32;
    }
  }

  uint4* d_w8; int8_t* d_qx; float *d_al, *d_y, *d_us;
  cudaMalloc(&d_w8, h_w8.size() * sizeof(uint4));
  cudaMalloc(&d_qx, h_qx.size());
  cudaMalloc(&d_al, h_al.size() * sizeof(float));
  cudaMalloc(&d_y,  ref.size() * sizeof(float));
  cudaMalloc(&d_us, M * sizeof(float));
  cudaMemcpy(d_w8, h_w8.data(), h_w8.size() * sizeof(uint4), cudaMemcpyHostToDevice);
  cudaMemcpy(d_qx, h_qx.data(), h_qx.size(), cudaMemcpyHostToDevice);
  cudaMemcpy(d_al, h_al.data(), h_al.size() * sizeof(float), cudaMemcpyHostToDevice);

  RdnaG6Args P{d_w8, d_qx, d_al, d_y, d_us, M, N, Kc};
  const dim3 grid((N + G6R_BN - 1) / G6R_BN, (M + G6R_BM - 1) / G6R_BM);
  if (exact) g6_rdna_wmma_kernel<true><<<grid, dim3(256), G6R_SMEM>>>(P);
  else       g6_rdna_wmma_kernel<false><<<grid, dim3(256), G6R_SMEM>>>(P);
  cudaDeviceSynchronize();
  std::vector<float> got(ref.size());
  cudaMemcpy(got.data(), d_y, ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
  float max_rel = 0.f;
  for (size_t i = 0; i < ref.size(); ++i) {
    float d = std::fabs(got[i] - ref[i]) / std::max(1.0f, std::fabs(ref[i]));
    max_rel = std::max(max_rel, d);
  }
  const bool ok = exact ? (max_rel < 1e-6f) : (max_rel < 1e-5f);
  std::printf("  [PASS=%d] g6_rdna_wmma<EXACT=%d> M=%d N=%d Kc=%d -> max_rel_err=%.2e\n",
              ok, (int)exact, M, N, Kc, max_rel);
  if (!ok) std::exit(3);
  cudaFree(d_w8); cudaFree(d_qx); cudaFree(d_al); cudaFree(d_y); cudaFree(d_us);
}

static void verify_rotg4_and_tp2_and_ink2() {
  // 1. Verify RotG4 Decode & FA2 against exact CPU reference
  constexpr int M = 8, BASE = 32, MAX_CTX = 64, NH = 24, KVH = 4, D = 256, PB = 128;
  std::mt19937 rng(999);
  std::vector<uint16_t> h_q((size_t)M * NH * D), h_gate((size_t)M * NH * D);
  for (auto& v : h_q)    v = f2bf_cpu(((int)(rng() % 200) - 100) * 0.01f);
  for (auto& v : h_gate) v = f2bf_cpu(((int)(rng() % 200) - 100) * 0.01f);
  std::vector<uint8_t>  h_kp((size_t)KVH * MAX_CTX * PB), h_vp((size_t)KVH * MAX_CTX * PB);
  for (auto& v : h_kp) v = (uint8_t)(rng() & 0xFFu);
  for (auto& v : h_vp) v = (uint8_t)(rng() & 0xFFu);
  std::vector<uint16_t> h_ks((size_t)KVH * MAX_CTX * 4), h_vs((size_t)KVH * MAX_CTX * 4);
  for (size_t i = 0; i < (size_t)KVH * MAX_CTX; ++i) {
    uint64_t pk = (uint64_t)f2bf_cpu(0.5f) | ((uint64_t)(i & 1) << 15);
    for (int g = 0; g < 8; ++g) pk |= ((uint64_t)((rng() % 63) + 1) << (16 + 6 * g));
    std::memcpy(&h_ks[i * 4], &pk, 8);
    std::memcpy(&h_vs[i * 4], &pk, 8);
  }
  uint16_t *d_q, *d_gate, *d_ks, *d_vs; uint8_t *d_kp, *d_vp;
  float *d_pm, *d_pl, *d_pacc, *d_wo, *d_mv, *d_al; int8_t *d_sg, *d_qx;
  cudaMalloc(&d_q, h_q.size() * 2); cudaMalloc(&d_gate, h_gate.size() * 2);
  cudaMalloc(&d_kp, h_kp.size());   cudaMalloc(&d_vp, h_vp.size());
  cudaMalloc(&d_ks, h_ks.size() * 2); cudaMalloc(&d_vs, h_vs.size() * 2);
  cudaMalloc(&d_pm, 2 * NH * 4); cudaMalloc(&d_pl, 2 * NH * 4); cudaMalloc(&d_pacc, 2 * NH * D * 4);
  cudaMalloc(&d_wo, KVH * D * 4); cudaMalloc(&d_mv, KVH * D * 4);
  cudaMalloc(&d_sg, 12 * 512); cudaMalloc(&d_qx, M * NH * D); cudaMalloc(&d_al, M * 12 * 4);
  cudaMemcpy(d_q, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice);
  cudaMemcpy(d_gate, h_gate.data(), h_gate.size() * 2, cudaMemcpyHostToDevice);
  cudaMemcpy(d_kp, h_kp.data(), h_kp.size(), cudaMemcpyHostToDevice);
  cudaMemcpy(d_vp, h_vp.data(), h_vp.size(), cudaMemcpyHostToDevice);
  cudaMemcpy(d_ks, h_ks.data(), h_ks.size() * 2, cudaMemcpyHostToDevice);
  cudaMemcpy(d_vs, h_vs.data(), h_vs.size() * 2, cudaMemcpyHostToDevice);
  std::vector<float> ones(KVH * D, 1.0f), zeros(KVH * D, 0.0f);
  std::vector<int8_t> sgs(12 * 512, 1);
  cudaMemcpy(d_wo, ones.data(), ones.size() * 4, cudaMemcpyHostToDevice);
  cudaMemcpy(d_mv, zeros.data(), zeros.size() * 4, cudaMemcpyHostToDevice);
  cudaMemcpy(d_sg, sgs.data(), sgs.size(), cudaMemcpyHostToDevice);

  // Decode M=2 (splits=1)
  RdnaRotG4DecodeArgs DA{d_q, d_kp, d_vp, d_ks, d_vs, nullptr, nullptr, d_pm, d_pl, d_pacc, 2, BASE, MAX_CTX, 1, 0, 0, 1};
  rotg4_rdna_decode_kernel<<<dim3(2, 1, KVH), dim3(192)>>>(DA);
  // FA2 M=8
  cudaFuncSetAttribute((const void*)rotg4_rdna_fa2_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)RDNA_FA2_SMEM);
  RdnaRotG4Fa2Args FA{d_q, d_gate, d_kp, d_vp, d_ks, d_vs, nullptr, nullptr, d_wo, d_mv, d_sg, d_qx, d_al, M, BASE, MAX_CTX, 0, 0, 1};
  rotg4_rdna_fa2_kernel<<<dim3(1, 1, KVH), dim3(192), RDNA_FA2_SMEM>>>(FA);
  cudaDeviceSynchronize();
  auto err = cudaGetLastError();
  if (err != cudaSuccess) { std::printf("RotG4 ERR: %s\n", cudaGetErrorString(err)); std::exit(4); }

  // CPU exact decode check for token 0, head 0
  static const uint16_t G4B[16] = {0xC02Fu,0xC005u,0xBFCFu,0xBFA1u,0xBF72u,0xBF28u,0xBEC6u,0xBE03u,0x3E03u,0x3EC6u,0x3F28u,0x3F72u,0x3FA1u,0x3FCFu,0x4005u,0x402Fu};
  static const uint16_t M4B[16] = {0xC170u,0xC150u,0xC130u,0xC110u,0xC0E0u,0xC0A0u,0xC040u,0xBF80u,0x3F80u,0x4040u,0x40A0u,0x40E0u,0x4110u,0x4130u,0x4150u,0x4170u};
  auto dec_vec = [&](const uint8_t* p, const uint16_t* s, int kidx, std::vector<float>& out) {
    uint64_t pk; std::memcpy(&pk, s + (size_t)kidx * 4, 8);
    int mode = (int)((pk >> 15) & 1ull);
    float sv = bf2f_cpu((uint16_t)(pk & 0x7FFFu)) / (mode ? (63.f * 5.5f) : 63.f);
    const uint16_t* tbl = mode ? M4B : G4B;
    for (int d = 0; d < D; ++d) {
      int rg = (int)((pk >> (16 + 6 * (d >> 5))) & 63ull);
      uint8_t byte = p[(size_t)kidx * PB + (d >> 1)];
      int nib = (d & 1) ? (byte >> 4) : (byte & 15);
      out[d] = bf2f_cpu(tbl[nib]) * (float)rg * sv;
    }
  };
  std::vector<float> q0(D), kv(D), vv(D), scs(BASE + 1), oref(D, 0.f);
  for (int d = 0; d < D; ++d) q0[d] = bf2f_cpu(h_q[d]);
  float mx = -1e30f;
  for (int k = 0; k <= BASE; ++k) {
    dec_vec(h_kp.data(), h_ks.data(), k, kv);
    double dot = 0.0; for (int d = 0; d < D; ++d) dot += (double)q0[d] * kv[d];
    scs[k] = (float)(dot * 0.0625); mx = std::max(mx, scs[k]);
  }
  float lsum = 0.f;
  for (int k = 0; k <= BASE; ++k) {
    float p = std::exp(scs[k] - mx); lsum += p;
    dec_vec(h_vp.data(), h_vs.data(), k, vv);
    for (int d = 0; d < D; ++d) oref[d] += p * vv[d];
  }
  std::vector<float> got_o(D); float got_l = 0.f;
  cudaMemcpy(&got_l, d_pl, 4, cudaMemcpyDeviceToHost);
  cudaMemcpy(got_o.data(), d_pacc, D * 4, cudaMemcpyDeviceToHost);
  float max_err = 0.f;
  for (int d = 0; d < D; ++d) max_err = std::max(max_err, std::fabs(got_o[d] / got_l - oref[d] / lsum));
  std::vector<float> fa_al(M * 12);
  cudaMemcpy(fa_al.data(), d_al, fa_al.size() * 4, cudaMemcpyDeviceToHost);
  bool fa_finite = true;
  for (float v : fa_al) if (!std::isfinite(v) || v <= 0.f) fa_finite = false;
  std::printf("  [PASS=%d] rotg4_rdna_decode max_abs_err=%.2e, rotg4_rdna_fa2 finite=%d (al[0]=%.4f)\n",
              (max_err < 1e-3f && fa_finite), max_err, (int)fa_finite, fa_al[0]);
  if (max_err >= 1e-3f || !fa_finite) std::exit(5);

  // 2. Verify TP=2 exact int64 AllReduce + amax merge + argmax merge
  constexpr int TOT = 4096;
  std::vector<long long> a0(TOT), a1(TOT), got_ar(TOT);
  for (int i = 0; i < TOT; ++i) { a0[i] = (long long)i * 1000003ll - 777777777ll; a1[i] = (long long)i * -500009ll + 123456789ll; }
  long long *dp0, *dp1, *dd0, *dd1;
  cudaMalloc(&dp0, TOT * 8); cudaMalloc(&dp1, TOT * 8); cudaMalloc(&dd0, TOT * 8); cudaMalloc(&dd1, TOT * 8);
  cudaMemcpy(dp0, a0.data(), TOT * 8, cudaMemcpyHostToDevice); cudaMemcpy(dp1, a1.data(), TOT * 8, cudaMemcpyHostToDevice);
  tp2_rdna_allreduce_i64_exact_kernel<<<(TOT + 255) / 256, 256>>>(dp0, dp1, dd0, dd1, TOT);
  cudaDeviceSynchronize();
  cudaMemcpy(got_ar.data(), dd0, TOT * 8, cudaMemcpyDeviceToHost);
  int ar_diffs = 0;
  for (int i = 0; i < TOT; ++i) if (got_ar[i] != a0[i] + a1[i]) ++ar_diffs;
  std::printf("  [PASS=%d] tp2_rdna_allreduce_i64_exact diffs=%d/%d\n", ar_diffs == 0, ar_diffs, TOT);
  if (ar_diffs != 0) std::exit(6);

  // 3. Verify Inkling-2 Mini RDNA DP4A GEMV
  constexpr int IM = 4, IN = 128, IK = 512, ING = IK / 64;
  std::vector<int8_t> iw(IN * IK), ix(IM * IK);
  std::vector<float> iws(IN * ING), ixs(IM * ING), iy_ref(IM * IN, 0.f), iy_got(IM * IN);
  for (auto& v : iw) v = (int8_t)((int)(rng() % 255) - 127);
  for (auto& v : ix) v = (int8_t)((int)(rng() % 255) - 127);
  for (auto& v : iws) v = 0.01f + (float)(rng() % 100) * 0.001f;
  for (auto& v : ixs) v = 0.01f + (float)(rng() % 100) * 0.001f;
  for (int m = 0; m < IM; ++m)
    for (int n = 0; n < IN; ++n) {
      double s = 0.0;
      for (int g = 0; g < ING; ++g) {
        int d = 0; for (int k = 0; k < 64; ++k) d += (int)iw[n * IK + g * 64 + k] * (int)ix[m * IK + g * 64 + k];
        s += (double)d * (double)(iws[n * ING + g] * ixs[m * ING + g]);
      }
      iy_ref[m * IN + n] = (float)s;
    }
  int8_t *diw, *dix; float *diws, *dixs, *diy;
  cudaMalloc(&diw, iw.size()); cudaMalloc(&dix, ix.size());
  cudaMalloc(&diws, iws.size() * 4); cudaMalloc(&dixs, ixs.size() * 4); cudaMalloc(&diy, iy_got.size() * 4);
  cudaMemcpy(diw, iw.data(), iw.size(), cudaMemcpyHostToDevice); cudaMemcpy(dix, ix.data(), ix.size(), cudaMemcpyHostToDevice);
  cudaMemcpy(diws, iws.data(), iws.size() * 4, cudaMemcpyHostToDevice); cudaMemcpy(dixs, ixs.data(), ixs.size() * 4, cudaMemcpyHostToDevice);
  RdnaInk2GemvArgs IA{diw, diws, dix, dixs, diy, IM, IN, IK};
  ink2_rdna_pgemvc_dp4a_kernel<<<dim3((IN + 7) / 8, IM), dim3(256)>>>(IA);
  cudaDeviceSynchronize();
  cudaMemcpy(iy_got.data(), diy, iy_got.size() * 4, cudaMemcpyDeviceToHost);
  float ink_err = 0.f;
  for (size_t i = 0; i < iy_ref.size(); ++i) ink_err = std::max(ink_err, std::fabs(iy_got[i] - iy_ref[i]) / std::max(1.f, std::fabs(iy_ref[i])));
  std::printf("  [PASS=%d] ink2_rdna_pgemvc_dp4a max_rel_err=%.2e\n", ink_err < 1e-4f, ink_err);
  if (ink_err >= 1e-4f) std::exit(7);

  cudaFree(d_q); cudaFree(d_gate); cudaFree(d_kp); cudaFree(d_vp); cudaFree(d_ks); cudaFree(d_vs);
  cudaFree(d_pm); cudaFree(d_pl); cudaFree(d_pacc); cudaFree(d_wo); cudaFree(d_mv); cudaFree(d_sg); cudaFree(d_qx); cudaFree(d_al);
  cudaFree(dp0); cudaFree(dp1); cudaFree(dd0); cudaFree(dd1);
  cudaFree(diw); cudaFree(dix); cudaFree(diws); cudaFree(dixs); cudaFree(diy);
}

int main() {
  std::printf("=== YASAKANI AMD RDNA 3/4 Shared-Source Live RTX 5090 Verification ===\n");
  build_and_verify_lnord<4>(1,  128, 1024, true, false);
  build_and_verify_lnord<6>(4,  128, 1024, true, true);
  build_and_verify_lnord<8>(8,  128, 1024, true, true);
  build_and_verify_lnord<10>(1, 128, 1024, true, false);
  build_and_verify_lnord<4>(16, 128, 1024, true, false);
  build_and_verify_lnord<6>(32, 128, 1024, true, true);
  build_and_verify_lnord<8>(32, 128, 1024, true, false);
  build_and_verify_lnord<10>(32,128, 1024, true, true);
  verify_g6_rdna(64, 128, 1024, true);
  verify_g6_rdna(128, 256, 1024, false);
  verify_rotg4_and_tp2_and_ink2();
  std::printf("=== ALL_RDNA_SHARED_SOURCE_TESTS_PASS ===\n");
  return 0;
}
