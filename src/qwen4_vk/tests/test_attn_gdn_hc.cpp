// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
//
// Module 2 (`vk-attn-gdn-hc`) G1 Unit Test Suite:
//   1. 4-Stream HC (all 5 ops: norm, down_inj_act Q8+BF16, up_mix_mean Q8+BF16, combine_norm, stream_mean)
//   2. Layer-1 PLE gate + dilated Conv1d + verify_m8 commit
//   3. Host-UMA PLE8 synthetic + optional real qwen4.ple4 from YASAKANI_TEST_MODEL_DIR (0 B Vulkan VA!)
//   4. 30L GDN (conv_l2_ab, state_recur, wy_chunk32 vs state_recur at T=1,8,16,24,32,45,64, norm_gate, commit_layer)
//   5. 10L QSA (3D interleaved mRoPE, RotG4-256 bit-exact encode/decode, BF16 KV, FP8 indexer + top-512 at pos>2048,
//               Split-K GQA-8 dense & sparse, verify_snap & verify_restore)
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "q4_vk_gdn.hpp"
#include "q4_vk_hc_ple.hpp"
#include "q4_vk_qsa.hpp"

using namespace yskn_q4_vk;

namespace {

// Deterministic SplitMix64 PRNG for reproducible synthetic tensors
struct TestRng {
  uint64_t s;
  explicit TestRng(uint64_t seed) : s(seed) {}
  uint64_t next_u64() {
    uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
  }
  float uniform(float lo = -1.0f, float hi = 1.0f) {
    const double u = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    return static_cast<float>(lo + (hi - lo) * u);
  }
  int32_t randint(int32_t lo, int32_t hi) {
    return lo + static_cast<int32_t>(next_u64() % static_cast<uint64_t>(hi - lo + 1));
  }
};

double rel_l2(const std::vector<float>& got, const std::vector<float>& ref) {
  if (got.size() != ref.size()) throw std::runtime_error("rel_l2 size mismatch");
  double num = 0.0, den = 0.0;
  for (size_t i = 0; i < got.size(); ++i) {
    if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
      throw std::runtime_error("rel_l2 encountered non-finite value at idx=" + std::to_string(i));
    }
    const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
    num += d * d;
    den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
  }
  return (den > 1e-24) ? std::sqrt(num / den) : std::sqrt(num);
}

void require(bool cond, const std::string& msg) {
  if (!cond) throw std::runtime_error("CHECK FAILED: " + msg);
}

// Quantize FP32 weight [N, K] into Q8_32 (int8[N, K] + fp16[N, K/32])
void make_q8_weight(const std::vector<float>& w_f32, int N, int K,
                    std::vector<int8_t>& out_q, std::vector<uint16_t>& out_s) {
  out_q.resize(static_cast<size_t>(N) * K);
  out_s.resize(static_cast<size_t>(N) * (K / 32));
  for (int r = 0; r < N; ++r) {
    for (int b = 0; b < K / 32; ++b) {
      float am = 0.0f;
      for (int i = 0; i < 32; ++i) {
        am = std::max(am, std::fabs(w_f32[static_cast<size_t>(r) * K + b * 32 + i]));
      }
      const uint16_t s16 = q4_vk_f32_to_f16(am / 127.0f);
      const float sc = q4_vk_f16_to_f32(s16);
      const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
      out_s[static_cast<size_t>(r) * (K / 32) + b] = s16;
      for (int i = 0; i < 32; ++i) {
        int q = static_cast<int>(std::nearbyint(w_f32[static_cast<size_t>(r) * K + b * 32 + i] * inv));
        q = std::max(-127, std::min(127, q));
        out_q[static_cast<size_t>(r) * K + b * 32 + i] = static_cast<int8_t>(q);
      }
    }
  }
}

void make_bf16_weight(const std::vector<float>& w_f32, std::vector<uint16_t>& out_bf16) {
  out_bf16.resize(w_f32.size());
  for (size_t i = 0; i < w_f32.size(); ++i) out_bf16[i] = q4_vk_f32_to_bf16(w_f32[i]);
}

void host_quant_q8_act(const std::vector<float>& x, int T, int K,
                       std::vector<int32_t>& qx, std::vector<float>& xsc) {
  qx.resize(static_cast<size_t>(T) * (K / 4));
  xsc.resize(static_cast<size_t>(T) * (K / 32));
  for (int t = 0; t < T; ++t) {
    for (int b = 0; b < K / 32; ++b) {
      float am = 0.0f;
      for (int i = 0; i < 32; ++i) am = std::max(am, std::fabs(x[static_cast<size_t>(t) * K + b * 32 + i]));
      const float sc = am * (1.0f / 127.0f);
      const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
      xsc[static_cast<size_t>(t) * (K / 32) + b] = sc;
      for (int w = 0; w < 8; ++w) {
        uint32_t pk = 0;
        for (int k = 0; k < 4; ++k) {
          const float v = x[static_cast<size_t>(t) * K + b * 32 + w * 4 + k];
          int qi = static_cast<int>(std::nearbyint(v * inv));
          qi = std::max(-127, std::min(127, qi));
          pk |= (static_cast<uint32_t>(qi) & 0xFFu) << (k * 8);
        }
        qx[static_cast<size_t>(t) * (K / 4) + b * 8 + w] = static_cast<int32_t>(pk);
      }
    }
  }
}

float host_kvx_sign(uint32_t d) {
  uint32_t x = d + 1u;
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  x ^= x >> 16;
  return (x & 1u) ? -1.0f : 1.0f;
}

void host_fwht256(std::vector<float>& v, bool inverse) {
  if (!inverse) {
    for (uint32_t d = 0; d < 256; ++d) v[d] *= host_kvx_sign(d);
  }
  for (uint32_t h = 1; h < 256; h <<= 1) {
    std::vector<float> nxt(256);
    for (uint32_t d = 0; d < 256; ++d) {
      const float a = v[d], b = v[d ^ h];
      nxt[d] = (d & h) ? (b - a) : (a + b);
    }
    v.swap(nxt);
  }
  for (uint32_t d = 0; d < 256; ++d) {
    v[d] *= 0.0625f;
    if (inverse) v[d] *= host_kvx_sign(d);
  }
}

void host_mrope64(float* vec, int pt, int ph, int pw, float rope_theta) {
  float out[64];
  for (int d = 0; d < 64; ++d) {
    const int i = d & 31;
    const int rem = i % 3;
    const int pos = (rem == 0) ? pt : ((rem == 1) ? ph : pw);
    const double inv_freq = (i == 0) ? 1.0 : std::pow(static_cast<double>(rope_theta), -double(2 * i) / 64.0);
    const double ang = static_cast<double>(pos) * inv_freq;
    const double sn = std::sin(ang), cs = std::cos(ang);
    const double vs = vec[d], vp = vec[d ^ 32];
    out[d] = static_cast<float>((d < 32) ? (vs * cs - vp * sn) : (vs * cs + vp * sn));
  }
  std::memcpy(vec, out, sizeof(out));
}

static constexpr float kHostR4G4[16] = {
    -2.734375f, -2.078125f, -1.6171875f, -1.2578125f, -0.9453125f, -0.65625f, -0.38671875f, -0.126953125f,
     0.126953125f, 0.38671875f, 0.65625f, 0.9453125f, 1.2578125f, 1.6171875f, 2.078125f, 2.734375f};
static constexpr float kHostR4M4[16] = {
    -15.f / 5.5f, -13.f / 5.5f, -11.f / 5.5f, -9.f / 5.5f, -7.f / 5.5f, -5.f / 5.5f, -3.f / 5.5f, -1.f / 5.5f,
      1.f / 5.5f,   3.f / 5.5f,   5.f / 5.5f,  7.f / 5.5f,  9.f / 5.5f, 11.f / 5.5f, 13.f / 5.5f, 15.f / 5.5f};

void host_rotg4_encode(const float xr[256], uint8_t dst_pay[128], uint64_t& dst_scl) {
  float gmax[8] = {};
  float vmax = 0.0f;
  for (int g = 0; g < 8; ++g) {
    for (int j = 0; j < 32; ++j) gmax[g] = std::max(gmax[g], std::fabs(xr[g * 32 + j]));
    vmax = std::max(vmax, gmax[g]);
  }
  const float sv_f = std::max(vmax / 2.734375f, 1e-12f);
  const uint16_t sv_b = q4_vk_f32_to_bf16(sv_f) & 0x7FFFu;
  const float sv = q4_vk_bf16_to_f32(sv_b);
  uint8_t qg[256], qm[256];
  double tg4 = 0.0, tm4 = 0.0;
  uint32_t rg_arr[8];
  for (int g = 0; g < 8; ++g) {
    const uint32_t rg = (sv > 0.0f)
                            ? static_cast<uint32_t>(std::max(0, std::min(63, static_cast<int>(std::nearbyint((gmax[g] / (2.734375f * sv)) * 63.0f)))))
                            : 0u;
    rg_arr[g] = rg;
    const float gscale = sv * (static_cast<float>(rg) * (1.0f / 63.0f));
    const float inv = (gscale > 0.0f) ? (1.0f / gscale) : 0.0f;
    for (int j = 0; j < 32; ++j) {
      const int d = g * 32 + j;
      const float xn = xr[d] * inv;
      int best_c = 0;
      float best_e = 1e30f;
      for (int c = 0; c < 16; ++c) {
        const float e = std::fabs(xn - kHostR4G4[c]);
        if (e < best_e) { best_e = e; best_c = c; }
      }
      qg[d] = static_cast<uint8_t>(best_c);
      qm[d] = static_cast<uint8_t>(std::max(0, std::min(15, static_cast<int>(std::floor(xn * 2.75f + 8.0f)))));
      const float dg = (xn - kHostR4G4[qg[d]]) * gscale;
      const float dm = (xn - kHostR4M4[qm[d]]) * gscale;
      tg4 += double(dg) * double(dg);
      tm4 += double(dm) * double(dm);
    }
  }
  const uint32_t mode = (tm4 < tg4) ? 1u : 0u;
  const uint8_t* qs = mode ? qm : qg;
  for (int i = 0; i < 128; ++i) {
    dst_pay[i] = static_cast<uint8_t>((qs[2 * i + 1] << 4) | qs[2 * i]);
  }
  uint64_t pk = static_cast<uint64_t>(sv_b) | (static_cast<uint64_t>(mode) << 15);
  for (int g = 0; g < 8; ++g) pk |= (static_cast<uint64_t>(rg_arr[g]) << (16 + 6 * g));
  dst_scl = pk;
}

void host_rotg4_decode_bf16(const uint8_t pay[128], uint64_t pk, float out[256]) {
  const uint16_t svb = static_cast<uint16_t>(pk & 0x7FFFu);
  const int mode = static_cast<int>((pk >> 15) & 1ull);
  const float* lut = mode ? kHostR4M4 : kHostR4G4;
  for (int d = 0; d < 256; ++d) {
    const uint32_t rg = static_cast<uint32_t>((pk >> (16 + 6 * (d >> 5))) & 63ull);
    if (svb == 0u || rg == 0u) {
      out[d] = 0.0f;
      continue;
    }
    const float gsc = q4_vk_bf16_to_f32(svb) * (static_cast<float>(rg) * (1.0f / 63.0f));
    const uint8_t b = pay[d >> 1];
    const int code = (d & 1) ? (b >> 4) : (b & 15);
    out[d] = q4_vk_bf16_to_f32(q4_vk_f32_to_bf16(lut[code] * gsc));
  }
}

// ============================================================================
// TEST 1: 4-Stream HC (all 5 ops, Q8_32 & BF16, T=1 & T=5)
// ============================================================================
void test_hc_ops(yskn_vk::rt::Context& ctx, yskn_vk::rt::PipelineSet& ps,
                 yskn_vk::rt::Transfer& xfer, yskn_vk::rt::CommandBatch& cb) {
  std::printf("[Test 1] 4-Stream HC (norm, down_inj_act Q8/BF16, up_mix_mean Q8/BF16, combine_norm, stream_mean)...\n");
  TestRng rng(1001);
  yskn_vk::rt::Arena arena(ctx, 64ull << 20, "hc_test");

  const int T = 5;
  const int H_dim = kH;
  const int hc = kHc;
  const int hc_dim = kHcDim;
  const int lr = kHcLowRank;
  const float eps = kDefaultEps;

  std::vector<float> h_H(T * hc_dim), h_w1p(hc_dim), h_y(T * H_dim), h_next_w1p(hc_dim);
  for (auto& v : h_H) v = rng.uniform(-1.5f, 1.5f);
  for (auto& v : h_w1p) v = rng.uniform(0.5f, 1.5f);
  for (auto& v : h_y) v = rng.uniform(-1.0f, 1.0f);
  for (auto& v : h_next_w1p) v = rng.uniform(0.5f, 1.5f);

  std::vector<float> h_wdown_f(lr * hc_dim), h_winj_f(hc * hc_dim), h_wup_f(hc_dim * lr);
  for (auto& v : h_wdown_f) v = rng.uniform(-0.15f, 0.15f);
  for (auto& v : h_winj_f) v = rng.uniform(-0.15f, 0.15f);
  for (auto& v : h_wup_f) v = rng.uniform(-0.15f, 0.15f);

  std::vector<int8_t> h_wdown_q, h_wup_q;
  std::vector<uint16_t> h_wdown_s, h_wup_s, h_wdown_bf, h_winj_bf, h_wup_bf;
  make_q8_weight(h_wdown_f, lr, hc_dim, h_wdown_q, h_wdown_s);
  make_q8_weight(h_wup_f, hc_dim, lr, h_wup_q, h_wup_s);
  make_bf16_weight(h_wdown_f, h_wdown_bf);
  make_bf16_weight(h_winj_f, h_winj_bf);
  make_bf16_weight(h_wup_f, h_wup_bf);

  auto d_H = arena.alloc(h_H.size() * 4);
  auto d_w1p = arena.alloc(h_w1p.size() * 4);
  auto d_Hn = arena.alloc(h_H.size() * 4);
  auto d_Hn_qx = arena.alloc(static_cast<size_t>(T) * (hc_dim / 4) * 4);
  auto d_Hn_xsc = arena.alloc(static_cast<size_t>(T) * (hc_dim / 32) * 4);
  auto d_lo = arena.alloc(static_cast<size_t>(T) * lr * 4);
  auto d_inj = arena.alloc(static_cast<size_t>(T) * hc * 4);
  auto d_x = arena.alloc(static_cast<size_t>(T) * H_dim * 4);
  auto d_y = arena.alloc(h_y.size() * 4);
  auto d_next_w1p = arena.alloc(h_next_w1p.size() * 4);
  auto d_mean = arena.alloc(static_cast<size_t>(T) * H_dim * 4);

  auto d_wd_q = arena.alloc(h_wdown_q.size());
  auto d_wd_s = arena.alloc(h_wdown_s.size() * 2);
  auto d_wd_bf = arena.alloc(h_wdown_bf.size() * 2);
  auto d_wi_bf = arena.alloc(h_winj_bf.size() * 2);
  auto d_wu_q = arena.alloc(h_wup_q.size());
  auto d_wu_s = arena.alloc(h_wup_s.size() * 2);
  auto d_wu_bf = arena.alloc(h_wup_bf.size() * 2);

  xfer.upload(d_H, h_H.data(), h_H.size() * 4);
  xfer.upload(d_w1p, h_w1p.data(), h_w1p.size() * 4);
  xfer.upload(d_y, h_y.data(), h_y.size() * 4);
  xfer.upload(d_next_w1p, h_next_w1p.data(), h_next_w1p.size() * 4);
  xfer.upload(d_wd_q, h_wdown_q.data(), h_wdown_q.size());
  xfer.upload(d_wd_s, h_wdown_s.data(), h_wdown_s.size() * 2);
  xfer.upload(d_wd_bf, h_wdown_bf.data(), h_wdown_bf.size() * 2);
  xfer.upload(d_wi_bf, h_winj_bf.data(), h_winj_bf.size() * 2);
  xfer.upload(d_wu_q, h_wup_q.data(), h_wup_q.size());
  xfer.upload(d_wu_s, h_wup_s.data(), h_wup_s.size() * 2);
  xfer.upload(d_wu_bf, h_wup_bf.data(), h_wup_bf.size() * 2);

  Q4VkWeight wdown_q8{yskn_q4::DT_Q8_32, lr, hc_dim, d_wd_q, d_wd_s, {}, {}, {}, {}, {}, 0};
  Q4VkWeight wdown_bf{yskn_q4::DT_BF16, lr, hc_dim, d_wd_bf, {}, {}, {}, {}, {}, {}, 0};
  Q4VkWeight winj_bf{yskn_q4::DT_BF16, hc, hc_dim, d_wi_bf, {}, {}, {}, {}, {}, {}, 0};
  Q4VkWeight wup_q8{yskn_q4::DT_Q8_32, hc_dim, lr, d_wu_q, d_wu_s, {}, {}, {}, {}, {}, 0};
  Q4VkWeight wup_bf{yskn_q4::DT_BF16, hc_dim, lr, d_wu_bf, {}, {}, {}, {}, {}, {}, 0};
  Q4VkScratch sc{};
  sc.Hn_qx = d_Hn_qx;
  sc.Hn_xsc = d_Hn_xsc;

  // CPU FP64 oracle for hc_norm + q8
  std::vector<float> ref_Hn(T * hc_dim);
  for (int t = 0; t < T; ++t) {
    for (int s = 0; s < hc; ++s) {
      double ss = 0.0;
      const size_t base = (static_cast<size_t>(t) * hc + s) * H_dim;
      for (int c = 0; c < H_dim; ++c) ss += double(h_H[base + c]) * double(h_H[base + c]);
      const double r = 1.0 / std::sqrt(ss / H_dim + eps);
      for (int c = 0; c < H_dim; ++c) {
        ref_Hn[base + c] = static_cast<float>(double(h_H[base + c]) * r * double(h_w1p[static_cast<size_t>(s) * H_dim + c]));
      }
    }
  }
  std::vector<int32_t> ref_qx;
  std::vector<float> ref_xsc;
  host_quant_q8_act(ref_Hn, T, hc_dim, ref_qx, ref_xsc);

  // GPU hc_norm
  cb.begin();
  q4_vk_hc_norm(cb, ps, d_H, d_w1p, d_Hn, d_Hn_qx, d_Hn_xsc, T, H_dim, hc, eps);
  cb.submit_and_wait();

  std::vector<float> got_Hn(T * hc_dim), got_xsc(ref_xsc.size());
  std::vector<int32_t> got_qx(ref_qx.size());
  xfer.download(d_Hn, got_Hn.data(), got_Hn.size() * 4);
  xfer.download(d_Hn_qx, got_qx.data(), got_qx.size() * 4);
  xfer.download(d_Hn_xsc, got_xsc.data(), got_xsc.size() * 4);

  const double err_norm = rel_l2(got_Hn, ref_Hn);
  const double err_xsc = rel_l2(got_xsc, ref_xsc);
  require(err_norm < 1e-5, "hc_norm relL2=" + std::to_string(err_norm));
  require(err_xsc < 1e-5, "hc_norm xsc relL2=" + std::to_string(err_xsc));

  // GPU hc_down_inj_act (Q8_32 + BF16 inj, pre-quantized)
  cb.begin();
  q4_vk_hc_down_inj_act(cb, ps, wdown_q8, &winj_bf, d_Hn, d_Hn_qx, d_Hn_xsc, d_lo, d_inj, T, sc);
  cb.submit_and_wait();

  std::vector<float> got_lo(T * lr), got_inj(T * hc);
  xfer.download(d_lo, got_lo.data(), got_lo.size() * 4);
  xfer.download(d_inj, got_inj.data(), got_inj.size() * 4);

  // CPU oracle for Q8 down + BF16 inj
  std::vector<float> ref_lo_q8(T * lr), ref_inj(T * hc);
  for (int t = 0; t < T; ++t) {
    for (int r = 0; r < lr; ++r) {
      double acc = 0.0;
      for (int b = 0; b < hc_dim / 32; ++b) {
        int32_t dp = 0;
        for (int w = 0; w < 8; ++w) {
          const uint32_t xw = static_cast<uint32_t>(got_qx[static_cast<size_t>(t) * (hc_dim / 4) + b * 8 + w]);
          for (int k = 0; k < 4; ++k) {
            const int8_t x8 = static_cast<int8_t>((xw >> (k * 8)) & 0xFFu);
            const int8_t w8 = h_wdown_q[static_cast<size_t>(r) * hc_dim + b * 32 + w * 4 + k];
            dp += int32_t(w8) * int32_t(x8);
          }
        }
        const double ws = q4_vk_f16_to_f32(h_wdown_s[static_cast<size_t>(r) * (hc_dim / 32) + b]);
        acc += double(dp) * (ws * double(got_xsc[static_cast<size_t>(t) * (hc_dim / 32) + b]));
      }
      const double v = acc * 0.25;
      ref_lo_q8[static_cast<size_t>(t) * lr + r] = static_cast<float>(v / (1.0 + std::exp(-v)));
    }
    for (int r = 0; r < hc; ++r) {
      double acc = 0.0;
      for (int c = 0; c < hc_dim; ++c) {
        acc += double(q4_vk_bf16_to_f32(h_winj_bf[static_cast<size_t>(r) * hc_dim + c])) * double(got_Hn[static_cast<size_t>(t) * hc_dim + c]);
      }
      const double v = acc * 0.25;
      ref_inj[static_cast<size_t>(t) * hc + r] = static_cast<float>(2.0 / (1.0 + std::exp(-v)));
    }
  }
  const double err_lo_q8 = rel_l2(got_lo, ref_lo_q8);
  const double err_inj = rel_l2(got_inj, ref_inj);
  require(err_lo_q8 < 1e-5, "hc_down Q8 relL2=" + std::to_string(err_lo_q8));
  require(err_inj < 1e-5, "hc_inj BF16 relL2=" + std::to_string(err_inj));

  // Also test Q8 fallback when Hn_qx_opt is omitted!
  cb.begin();
  q4_vk_hc_down_inj_act(cb, ps, wdown_q8, nullptr, d_Hn, {}, {}, d_lo, {}, T, sc);
  cb.submit_and_wait();
  std::vector<float> got_lo_fb(T * lr);
  xfer.download(d_lo, got_lo_fb.data(), got_lo_fb.size() * 4);
  require(rel_l2(got_lo_fb, ref_lo_q8) < 1e-5, "hc_down Q8 fallback quant failed");

  // Test BF16 down_w
  cb.begin();
  q4_vk_hc_down_inj_act(cb, ps, wdown_bf, &winj_bf, d_Hn, {}, {}, d_lo, d_inj, T, sc);
  cb.submit_and_wait();
  xfer.download(d_lo, got_lo.data(), got_lo.size() * 4);
  std::vector<float> ref_lo_bf(T * lr);
  for (int t = 0; t < T; ++t) {
    for (int r = 0; r < lr; ++r) {
      double acc = 0.0;
      for (int c = 0; c < hc_dim; ++c) {
        acc += double(q4_vk_bf16_to_f32(h_wdown_bf[static_cast<size_t>(r) * hc_dim + c])) * double(got_Hn[static_cast<size_t>(t) * hc_dim + c]);
      }
      const double v = acc * 0.25;
      ref_lo_bf[static_cast<size_t>(t) * lr + r] = static_cast<float>(v / (1.0 + std::exp(-v)));
    }
  }
  require(rel_l2(got_lo, ref_lo_bf) < 1e-5, "hc_down BF16 relL2 mismatch");

  // GPU hc_up_mix_mean (Q8_32)
  cb.begin();
  q4_vk_hc_up_mix_mean(cb, ps, wup_q8, d_Hn, d_lo, d_x, T, sc);
  cb.submit_and_wait();
  std::vector<float> got_x_q8(T * H_dim);
  xfer.download(d_x, got_x_q8.data(), got_x_q8.size() * 4);

  std::vector<int32_t> lo_qx;
  std::vector<float> lo_xsc;
  host_quant_q8_act(got_lo, T, lr, lo_qx, lo_xsc);
  std::vector<float> ref_x_q8(T * H_dim);
  for (int t = 0; t < T; ++t) {
    for (int c = 0; c < H_dim; ++c) {
      double sum = 0.0;
      for (int s = 0; s < hc; ++s) {
        const int row = s * H_dim + c;
        double acc = 0.0;
        for (int b = 0; b < lr / 32; ++b) {
          int32_t dp = 0;
          for (int w = 0; w < 8; ++w) {
            const uint32_t xw = static_cast<uint32_t>(lo_qx[static_cast<size_t>(t) * (lr / 4) + b * 8 + w]);
            for (int k = 0; k < 4; ++k) {
              dp += int32_t(h_wup_q[static_cast<size_t>(row) * lr + b * 32 + w * 4 + k]) *
                    int32_t(static_cast<int8_t>((xw >> (k * 8)) & 0xFFu));
            }
          }
          acc += double(dp) * double(q4_vk_f16_to_f32(h_wup_s[static_cast<size_t>(row) * (lr / 32) + b])) *
                 double(lo_xsc[static_cast<size_t>(t) * (lr / 32) + b]);
        }
        const double g = 1.0 / (1.0 + std::exp(-acc));
        sum += g * double(got_Hn[(static_cast<size_t>(t) * hc + s) * H_dim + c]);
      }
      ref_x_q8[static_cast<size_t>(t) * H_dim + c] = static_cast<float>(sum * 0.25);
    }
  }
  const double err_up_q8 = rel_l2(got_x_q8, ref_x_q8);
  require(err_up_q8 < 1e-5, "hc_up Q8 relL2=" + std::to_string(err_up_q8));

  // GPU hc_up_mix_mean (BF16)
  cb.begin();
  q4_vk_hc_up_mix_mean(cb, ps, wup_bf, d_Hn, d_lo, d_x, T, sc);
  cb.submit_and_wait();
  std::vector<float> got_x_bf(T * H_dim);
  xfer.download(d_x, got_x_bf.data(), got_x_bf.size() * 4);
  std::vector<float> ref_x_bf(T * H_dim);
  for (int t = 0; t < T; ++t) {
    for (int c = 0; c < H_dim; ++c) {
      double sum = 0.0;
      for (int s = 0; s < hc; ++s) {
        const int row = s * H_dim + c;
        double acc = 0.0;
        for (int k = 0; k < lr; ++k) {
          acc += double(q4_vk_bf16_to_f32(h_wup_bf[static_cast<size_t>(row) * lr + k])) *
                 double(got_lo[static_cast<size_t>(t) * lr + k]);
        }
        sum += (1.0 / (1.0 + std::exp(-acc))) * double(got_Hn[(static_cast<size_t>(t) * hc + s) * H_dim + c]);
      }
      ref_x_bf[static_cast<size_t>(t) * H_dim + c] = static_cast<float>(sum * 0.25);
    }
  }
  const double err_up_bf = rel_l2(got_x_bf, ref_x_bf);
  require(err_up_bf < 1e-5, "hc_up BF16 relL2=" + std::to_string(err_up_bf));

  // GPU hc_combine_norm + stream_mean
  cb.begin();
  q4_vk_hc_combine_norm(cb, ps, d_H, d_y, d_inj, d_next_w1p, d_Hn, d_Hn_qx, d_Hn_xsc, T, H_dim, hc, eps);
  q4_vk_stream_mean(cb, ps, d_H, d_mean, T);
  cb.submit_and_wait();

  std::vector<float> got_H_after(T * hc_dim), got_Hn_next(T * hc_dim), got_mean(T * H_dim);
  xfer.download(d_H, got_H_after.data(), got_H_after.size() * 4);
  xfer.download(d_Hn, got_Hn_next.data(), got_Hn_next.size() * 4);
  xfer.download(d_mean, got_mean.data(), got_mean.size() * 4);

  std::vector<float> ref_H_after(T * hc_dim), ref_Hn_next(T * hc_dim), ref_mean(T * H_dim);
  for (int t = 0; t < T; ++t) {
    for (int s = 0; s < hc; ++s) {
      double ss = 0.0;
      const size_t base = (static_cast<size_t>(t) * hc + s) * H_dim;
      const double a = got_inj[static_cast<size_t>(t) * hc + s];
      for (int c = 0; c < H_dim; ++c) {
        const double hv = double(h_H[base + c]) + a * double(h_y[static_cast<size_t>(t) * H_dim + c]);
        ref_H_after[base + c] = static_cast<float>(hv);
        ss += hv * hv;
      }
      const double r = 1.0 / std::sqrt(ss / H_dim + eps);
      for (int c = 0; c < H_dim; ++c) {
        ref_Hn_next[base + c] = static_cast<float>(double(ref_H_after[base + c]) * r * double(h_next_w1p[static_cast<size_t>(s) * H_dim + c]));
      }
    }
    for (int c = 0; c < H_dim; ++c) {
      double m = 0.0;
      for (int s = 0; s < hc; ++s) m += double(ref_H_after[(static_cast<size_t>(t) * hc + s) * H_dim + c]);
      ref_mean[static_cast<size_t>(t) * H_dim + c] = static_cast<float>(m * 0.25);
    }
  }
  const double err_comb_H = rel_l2(got_H_after, ref_H_after);
  const double err_comb_Hn = rel_l2(got_Hn_next, ref_Hn_next);
  const double err_mean = rel_l2(got_mean, ref_mean);
  require(err_comb_H < 1e-5, "hc_combine H relL2=" + std::to_string(err_comb_H));
  require(err_comb_Hn < 1e-5, "hc_combine Hn relL2=" + std::to_string(err_comb_Hn));
  require(err_mean < 1e-5, "stream_mean relL2=" + std::to_string(err_mean));

  // Also test combine-only mode (no next_norm)
  xfer.upload(d_H, h_H.data(), h_H.size() * 4);
  cb.begin();
  q4_vk_hc_combine_norm(cb, ps, d_H, d_y, d_inj, {}, {}, {}, {}, T, H_dim, hc, eps);
  cb.submit_and_wait();
  std::vector<float> got_H_only(T * hc_dim);
  xfer.download(d_H, got_H_only.data(), got_H_only.size() * 4);
  require(rel_l2(got_H_only, ref_H_after) < 1e-5, "hc_combine (no-norm) H mismatch");

  std::printf("  PASS Test 1: norm=%.2e down_q8=%.2e inj=%.2e up_q8=%.2e up_bf=%.2e comb=%.2e mean=%.2e\n",
              err_norm, err_lo_q8, err_inj, err_up_q8, err_up_bf, err_comb_Hn, err_mean);
}

// ============================================================================
// TEST 2: Layer-1 PLE Gate + Dilated Conv1d + Verify Commit
// ============================================================================
void test_ple_gate_conv(yskn_vk::rt::Context& ctx, yskn_vk::rt::PipelineSet& ps,
                        yskn_vk::rt::Transfer& xfer, yskn_vk::rt::CommandBatch& cb) {
  std::printf("[Test 2] Layer-1 PLE gate + dilated Conv1d (dilation=3) + verify_m8 commit...\n");
  TestRng rng(2002);
  yskn_vk::rt::Arena arena(ctx, 16ull << 20, "ple_conv_test");

  const int T = 8;
  const int n_commit = 5;
  const float eps = kDefaultEps;

  std::vector<float> h_H0(T * 8192), h_pk(T * 8192), h_pv(T * 2048);
  std::vector<float> h_wk(8192), h_wq(8192), h_wc(8192), h_cw(8192 * 4), h_st0(8192 * 9);
  for (auto& v : h_H0) v = rng.uniform(-1.0f, 1.0f);
  for (auto& v : h_pk) v = rng.uniform(-1.0f, 1.0f);
  for (auto& v : h_pv) v = rng.uniform(-1.0f, 1.0f);
  for (auto& v : h_wk) v = rng.uniform(0.5f, 1.5f);
  for (auto& v : h_wq) v = rng.uniform(0.5f, 1.5f);
  for (auto& v : h_wc) v = rng.uniform(0.5f, 1.5f);
  for (auto& v : h_cw) v = rng.uniform(-0.5f, 0.5f);
  for (auto& v : h_st0) v = rng.uniform(-0.5f, 0.5f);

  auto d_H = arena.alloc(h_H0.size() * 4);
  auto d_pk = arena.alloc(h_pk.size() * 4);
  auto d_pv = arena.alloc(h_pv.size() * 4);
  auto d_wk = arena.alloc(h_wk.size() * 4);
  auto d_wq = arena.alloc(h_wq.size() * 4);
  auto d_wc = arena.alloc(h_wc.size() * 4);
  auto d_cw = arena.alloc(h_cw.size() * 4);
  auto d_st = arena.alloc(h_st0.size() * 4);
  auto d_gv = arena.alloc(T * 8192 * 4);
  auto d_gvn = arena.alloc(T * 8192 * 4);

  xfer.upload(d_H, h_H0.data(), h_H0.size() * 4);
  xfer.upload(d_pk, h_pk.data(), h_pk.size() * 4);
  xfer.upload(d_pv, h_pv.data(), h_pv.size() * 4);
  xfer.upload(d_wk, h_wk.data(), h_wk.size() * 4);
  xfer.upload(d_wq, h_wq.data(), h_wq.size() * 4);
  xfer.upload(d_wc, h_wc.data(), h_wc.size() * 4);
  xfer.upload(d_cw, h_cw.data(), h_cw.size() * 4);
  xfer.upload(d_st, h_st0.data(), h_st0.size() * 4);

  // CPU FP64 oracle for T=8
  std::vector<float> ref_H = h_H0, ref_gv(T * 8192), ref_gvn(T * 8192), ref_st = h_st0;
  for (int t = 0; t < T; ++t) {
    for (int s = 0; s < 4; ++s) {
      const size_t base = (static_cast<size_t>(t) * 4 + s) * 2048;
      double sk = 0.0, sq = 0.0;
      for (int c = 0; c < 2048; ++c) {
        sk += double(h_pk[base + c]) * double(h_pk[base + c]);
        sq += double(h_H0[base + c]) * double(h_H0[base + c]);
      }
      const double rk = 1.0 / std::sqrt(sk / 2048.0 + eps);
      const double rq = 1.0 / std::sqrt(sq / 2048.0 + eps);
      double td = 0.0, tv = 0.0;
      for (int c = 0; c < 2048; ++c) {
        const double kn = double(h_pk[base + c]) * rk * double(h_wk[s * 2048 + c]);
        const double qn = double(h_H0[base + c]) * rq * double(h_wq[s * 2048 + c]);
        td += kn * qn;
        const double vv = h_pv[static_cast<size_t>(t) * 2048 + c];
        tv += vv * vv;
      }
      const double sc = td * double(kInvSqrt2048);
      const double sg_in = std::copysign(std::sqrt(std::max(std::fabs(sc), 1e-6)), sc);
      const double g = 1.0 / (1.0 + std::exp(-sg_in));
      const double rgv = 1.0 / std::sqrt(g * g * (tv / 2048.0) + eps);
      for (int c = 0; c < 2048; ++c) {
        const double gv = g * double(h_pv[static_cast<size_t>(t) * 2048 + c]);
        ref_gv[base + c] = static_cast<float>(gv);
        ref_gvn[base + c] = static_cast<float>(gv * rgv * double(h_wc[s * 2048 + c]));
      }
    }
  }
  std::vector<float> ref_st_after_5;
  for (int t = 0; t < T; ++t) {
    for (int c = 0; c < 8192; ++c) {
      float* st = ref_st.data() + c * 9;
      const double x = ref_gvn[static_cast<size_t>(t) * 8192 + c];
      const double y = double(h_cw[c * 4 + 0]) * st[0] + double(h_cw[c * 4 + 1]) * st[3] +
                       double(h_cw[c * 4 + 2]) * st[6] + double(h_cw[c * 4 + 3]) * x;
      const double act = y / (1.0 + std::exp(-y));
      ref_H[static_cast<size_t>(t) * 8192 + c] += static_cast<float>(double(ref_gv[static_cast<size_t>(t) * 8192 + c]) + act);
      for (int i = 0; i < 8; ++i) st[i] = st[i + 1];
      st[8] = static_cast<float>(x);
    }
    if (t + 1 == n_commit) ref_st_after_5 = ref_st;
  }

  // First run verify_m8 non-destructive (write_state = false)
  cb.begin();
  q4_vk_ple_gate_conv(cb, ps, d_H, d_pk, d_pv, d_wk, d_wq, d_wc, d_cw, d_st, d_gv, d_gvn, T, eps, /*write_state=*/false);
  cb.submit_and_wait();

  std::vector<float> got_H(T * 8192), got_st_nodest(8192 * 9), got_gvn(T * 8192);
  xfer.download(d_H, got_H.data(), got_H.size() * 4);
  xfer.download(d_st, got_st_nodest.data(), got_st_nodest.size() * 4);
  xfer.download(d_gvn, got_gvn.data(), got_gvn.size() * 4);
  require(std::memcmp(got_st_nodest.data(), h_st0.data(), h_st0.size() * 4) == 0,
          "ple_gate_conv write_state=false mutated conv_state");
  const double err_ple_H = rel_l2(got_H, ref_H);
  require(err_ple_H < 1e-5, "ple_gate_conv H relL2=" + std::to_string(err_ple_H));

  // Commit n_commit=5 tokens and verify exact state match against T=5 oracle
  cb.begin();
  q4_vk_ple_commit_conv(cb, ps, d_st, d_gvn, n_commit);
  cb.submit_and_wait();
  std::vector<float> got_st_c5(8192 * 9);
  xfer.download(d_st, got_st_c5.data(), got_st_c5.size() * 4);
  const double err_st5 = rel_l2(got_st_c5, ref_st_after_5);
  require(err_st5 < 1e-5, "ple_commit_conv(5) relL2=" + std::to_string(err_st5));

  // Also verify write_state=true for full T=8
  xfer.upload(d_H, h_H0.data(), h_H0.size() * 4);
  xfer.upload(d_st, h_st0.data(), h_st0.size() * 4);
  cb.begin();
  q4_vk_ple_gate_conv(cb, ps, d_H, d_pk, d_pv, d_wk, d_wq, d_wc, d_cw, d_st, d_gv, d_gvn, T, eps, /*write_state=*/true);
  cb.submit_and_wait();
  std::vector<float> got_st8(8192 * 9);
  xfer.download(d_st, got_st8.data(), got_st8.size() * 4);
  const double err_st8 = rel_l2(got_st8, ref_st);
  require(err_st8 < 1e-5, "ple_gate_conv write_state=true state relL2=" + std::to_string(err_st8));

  std::printf("  PASS Test 2: ple_H=%.2e commit5_st=%.2e full8_st=%.2e\n", err_ple_H, err_st5, err_st8);
}

// ============================================================================
// TEST 3: Host-UMA PLE (Synthetic PLE8 + Real qwen4.ple4 with 0 B Vulkan VA!)
// ============================================================================
void test_host_uma_ple(yskn_vk::rt::Context& ctx) {
  std::printf("[Test 3] Host-UMA PLE (synthetic PLE8 eos-reset + real qwen4.ple4 0 B Vulkan VA)...\n");

  // 3a. Synthetic PLE8 in-memory check (eos reset, bigram vs trigram, ctx2 updates)
  {
    const uint64_t rows_per_tbl = 17;
    const uint64_t total_rows = 16 * rows_per_tbl;
    std::vector<uint8_t> ple8_data(total_rows * 128);
    TestRng rng(3003);
    for (size_t i = 0; i < ple8_data.size(); ++i) {
      // valid non-NaN E4M3 codes (avoid 0x7F and 0xFF)
      uint8_t b = static_cast<uint8_t>(rng.next_u64() & 0xFFu);
      if ((b & 0x7Fu) == 0x7Fu) b = 0x38u;
      ple8_data[i] = b;
    }
    Q4VkPleMeta meta{};
    meta.host_table = ple8_data.data();
    meta.total_rows = total_rows;
    meta.table_bytes = ple8_data.size();
    meta.is_ple4 = false;
    meta.weight_scale = 0.25f;
    meta.eos_id = 999;
    meta.mult[0] = 2654435761LL;
    meta.mult[1] = 2246822519LL;
    meta.mult[2] = 3266489917LL;
    for (int h = 0; h < 16; ++h) {
      meta.vsizes[h] = static_cast<int64_t>(rows_per_tbl);
      meta.offsets[h] = static_cast<int64_t>(h) * static_cast<int64_t>(rows_per_tbl);
    }
    for (int b = 0; b < 256; ++b) {
      meta.e4m3_lut[b] = q4_vk_e4m3_to_f32(static_cast<uint8_t>(b)) * meta.weight_scale;
    }

    const int32_t ids[4] = {10, 999, 42, 77};
    int32_t ctx2_a[2] = {999, 999};
    std::vector<float> out_batch(4 * 2048);
    q4_vk_ple_gather_host(meta, ids, 4, ctx2_a, out_batch.data(), /*update_ctx2=*/true);
    require(ctx2_a[0] == 42 && ctx2_a[1] == 77, "PLE8 batch ctx2 update mismatch");

    // Step-by-step T=1 gather MUST be bit-exact with T=4 batch gather!
    int32_t ctx2_b[2] = {999, 999};
    std::vector<float> out_step(4 * 2048);
    for (int t = 0; t < 4; ++t) {
      q4_vk_ple_gather_host(meta, &ids[t], 1, ctx2_b, out_step.data() + t * 2048, /*update_ctx2=*/true);
    }
    require(ctx2_b[0] == ctx2_a[0] && ctx2_b[1] == ctx2_a[1], "PLE8 step ctx2 mismatch");
    require(std::memcmp(out_batch.data(), out_step.data(), out_batch.size() * 4) == 0,
            "PLE8 batch vs step gather not bit-exact");

    // Verify eos reset at t=2 (c1 == eos => c2 also becomes eos, independent of ids[0]=10)
    int32_t ctx2_eos1[2] = {10, 999};
    int32_t ctx2_eos2[2] = {12345, 999};
    std::vector<float> e1(2048), e2(2048);
    q4_vk_ple_gather_host(meta, &ids[2], 1, ctx2_eos1, e1.data(), false);
    q4_vk_ple_gather_host(meta, &ids[2], 1, ctx2_eos2, e2.data(), false);
    require(std::memcmp(e1.data(), e2.data(), 2048 * 4) == 0, "PLE8 eos c1 reset failed");
  }

  // 3b. Optional real qwen4.ple4 from YASAKANI_TEST_MODEL_DIR
  const char* model_dir_env = std::getenv("YASAKANI_TEST_MODEL_DIR");
  if (!model_dir_env || !model_dir_env[0]) {
    std::printf("  PASS Test 3: synthetic PLE8 OK; SKIP real qwen4.ple4 (YASAKANI_TEST_MODEL_DIR unset)\n");
    return;
  }
  std::filesystem::path ple4_fs = std::filesystem::path(model_dir_env) / "qwen4.ple4";
  {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(ple4_fs, ec) && std::filesystem::is_directory(model_dir_env, ec)) {
      for (const auto& entry : std::filesystem::directory_iterator(model_dir_env, ec)) {
        if (entry.is_regular_file(ec) && entry.path().extension() == ".ple4") {
          ple4_fs = entry.path();
          break;
        }
      }
    }
  }
  const std::string ple4_path = ple4_fs.string();
  std::ifstream probe(ple4_path, std::ios::binary);
  if (!probe.good()) {
    std::printf("  PASS Test 3: synthetic PLE8 OK; SKIP real qwen4.ple4 (not found in YASAKANI_TEST_MODEL_DIR=%s)\n",
                model_dir_env);
    return;
  }
  probe.close();

  const uint64_t va_before = ctx.allocated_device_bytes();
  Q4VkPleMeta meta{};
  yskn_q4::MmapFile mf;
  std::vector<uint8_t> owned_ram;
  q4_vk_ple_open_host(ple4_path, YSKN_Q4_PLE_MMAP, meta, mf, owned_ram);
  const uint64_t va_after = ctx.allocated_device_bytes();

  require(va_after == va_before, "q4_vk_ple_open_host allocated Vulkan VA!");
  require(meta.is_ple4, "qwen4.ple4 expected is_ple4 == true");
  require(meta.is_mmap, "qwen4.ple4 requested MMAP expected is_mmap == true");
  require(meta.total_rows > 1000000ull, "qwen4.ple4 total_rows sanity check failed");
  require(meta.table_bytes == static_cast<size_t>(meta.total_rows) * kPle4RowBytes,
          "qwen4.ple4 table_bytes mismatch");
  require(meta.eos_id == kPleEosDefault, "qwen4.ple4 eos_id != 248044");

  // Allocate a HostCoherent Vulkan buffer for d_ple_emb [8, 2048] and gather directly into it
  yskn_vk::rt::Arena host_arena(ctx, 1ull << 20, "ple_host_emb", yskn_vk::rt::MemKind::HostCoherent);
  auto d_ple_emb = host_arena.alloc(8u * 2048u * sizeof(float));
  float* mapped = static_cast<float*>(d_ple_emb.mapped());
  require(mapped != nullptr, "HostCoherent d_ple_emb must be mapped");

  const int32_t real_ids[8] = {151644, 872, 198, 9707, meta.eos_id, 3555, 525, 30};
  int32_t ctx2[2] = {meta.eos_id, meta.eos_id};
  q4_vk_ple_gather_host(meta, real_ids, 8, ctx2, mapped, /*update_ctx2=*/true);

  // Independent CPU reference reading directly from mf.base + 512
  std::vector<float> ref_ple(8 * 2048);
  int32_t c_prev0 = meta.eos_id, c_prev1 = meta.eos_id;
  for (int t = 0; t < 8; ++t) {
    const int32_t c0 = real_ids[t];
    int32_t c1 = (t >= 1) ? real_ids[t - 1] : c_prev1;
    int32_t c2 = (t >= 2) ? real_ids[t - 2] : ((t == 1) ? c_prev1 : c_prev0);
    if (c1 == meta.eos_id) { c1 = meta.eos_id; c2 = meta.eos_id; }
    else if (c2 == meta.eos_id) { c2 = meta.eos_id; }
    for (int h = 0; h < 16; ++h) {
      uint64_t mx = (uint64_t(uint32_t(c0)) * uint64_t(meta.mult[0])) ^
                    (uint64_t(uint32_t(c1)) * uint64_t(meta.mult[1]));
      if (h >= 8) mx ^= (uint64_t(uint32_t(c2)) * uint64_t(meta.mult[2]));
      const uint64_t row = (mx % uint64_t(meta.vsizes[h])) + uint64_t(meta.offsets[h]);
      const uint8_t* rec = mf.base + 512 + row * 66ull;
      const uint16_t s16 = uint16_t(rec[0]) | (uint16_t(rec[1]) << 8);
      const float sc = q4_vk_f16_to_f32(s16);
      for (int d = 0; d < 128; ++d) {
        const uint8_t qb = rec[2 + (d >> 1)];
        const int nib = (d & 1) ? int(qb >> 4) : int(qb & 0x0Fu);
        ref_ple[t * 2048 + h * 128 + d] = float(nib - 8) * sc;
      }
    }
  }

  double ss = 0.0;
  for (size_t i = 0; i < ref_ple.size(); ++i) {
    require(std::isfinite(mapped[i]), "real PLE4 produced non-finite value");
    require(std::memcmp(&mapped[i], &ref_ple[i], 4) == 0, "real PLE4 bit mismatch at i=" + std::to_string(i));
    ss += double(mapped[i]) * double(mapped[i]);
  }
  const double rms = std::sqrt(ss / double(ref_ple.size()));
  require(rms > 1e-4, "real PLE4 gathered RMS unexpectedly ~0");

  // Repeat gather determinism check
  std::vector<float> repeat_buf(8 * 2048);
  int32_t ctx2_rep[2] = {meta.eos_id, meta.eos_id};
  q4_vk_ple_gather_host(meta, real_ids, 8, ctx2_rep, repeat_buf.data(), true);
  require(std::memcmp(repeat_buf.data(), mapped, repeat_buf.size() * 4) == 0, "real PLE4 non-deterministic");

  std::printf("  PASS Test 3: real qwen4.ple4 rows=%llu (%.2f GiB host, 0 B Vulkan VA), eos=%d, gather_rms=%.5f, bit-exact=OK\n",
              static_cast<unsigned long long>(meta.total_rows),
              double(meta.table_bytes) / (1024.0 * 1024.0 * 1024.0),
              meta.eos_id, rms);
}

// ============================================================================
// TEST 4: 30L GDN (conv_l2_ab, state_recur, wy_chunk32 vs recur, norm_gate, commit_layer)
// ============================================================================
void test_gdn_ops(yskn_vk::rt::Context& ctx, yskn_vk::rt::PipelineSet& ps,
                  yskn_vk::rt::Transfer& xfer, yskn_vk::rt::CommandBatch& cb) {
  std::printf("[Test 4] 30L GDN (conv_l2_ab, state_recur, chunk32-vs-recur T=1,8,16,24,32,45,64, norm_gate, commit_layer)...\n");
  TestRng rng(4004);
  yskn_vk::rt::Arena arena(ctx, 64ull << 20, "gdn_test");

  const int maxT = 64;
  std::vector<float> h_qkvz(maxT * 12288), h_ab(maxT * 64);
  std::vector<float> h_cw(8192 * 4), h_st0(8192 * 3), h_Alog(32), h_dtb(32), h_norm_w(128);
  std::vector<float> h_S0(32 * 128 * 128);

  for (auto& v : h_qkvz) v = rng.uniform(-1.0f, 1.0f);
  for (auto& v : h_ab) v = rng.uniform(-1.5f, 1.5f);
  for (auto& v : h_cw) v = rng.uniform(-0.5f, 0.5f);
  for (auto& v : h_st0) v = rng.uniform(-0.5f, 0.5f);
  for (auto& v : h_Alog) v = rng.uniform(-3.0f, -0.5f);
  for (auto& v : h_dtb) v = rng.uniform(-1.0f, 1.0f);
  for (auto& v : h_norm_w) v = rng.uniform(0.3f, 1.8f);
  for (auto& v : h_S0) v = rng.uniform(-0.25f, 0.25f);

  auto d_qkvz = arena.alloc(h_qkvz.size() * 4);
  auto d_ab = arena.alloc(h_ab.size() * 4);
  auto d_cw = arena.alloc(h_cw.size() * 4);
  auto d_st = arena.alloc(h_st0.size() * 4);
  auto d_Alog = arena.alloc(h_Alog.size() * 4);
  auto d_dtb = arena.alloc(h_dtb.size() * 4);
  auto d_norm_w = arena.alloc(h_norm_w.size() * 4);
  auto d_q = arena.alloc(maxT * 2048 * 4);
  auto d_k = arena.alloc(maxT * 2048 * 4);
  auto d_v = arena.alloc(maxT * 4096 * 4);
  auto d_beta = arena.alloc(maxT * 32 * 4);
  auto d_g = arena.alloc(maxT * 32 * 4);
  auto d_qkvz8 = arena.alloc(8 * 8192 * 4);
  auto d_S_rec = arena.alloc(h_S0.size() * 4);
  auto d_S_wy = arena.alloc(h_S0.size() * 4);
  auto d_core_rec = arena.alloc(maxT * 4096 * 4);
  auto d_core_wy = arena.alloc(maxT * 4096 * 4);
  auto d_gout = arena.alloc(maxT * 4096 * 4);
  auto d_wy_w = arena.alloc(32 * 32 * 128 * 4);
  auto d_wy_u = arena.alloc(32 * 32 * 128 * 4);
  auto d_wy_a = arena.alloc(32 * 32 * 32 * 4);

  xfer.upload(d_qkvz, h_qkvz.data(), h_qkvz.size() * 4);
  xfer.upload(d_ab, h_ab.data(), h_ab.size() * 4);
  xfer.upload(d_cw, h_cw.data(), h_cw.size() * 4);
  xfer.upload(d_Alog, h_Alog.data(), h_Alog.size() * 4);
  xfer.upload(d_dtb, h_dtb.data(), h_dtb.size() * 4);
  xfer.upload(d_norm_w, h_norm_w.data(), h_norm_w.size() * 4);

  // 4a. Test gdn_conv_l2_ab at T=64 vs CPU FP64 oracle
  xfer.upload(d_st, h_st0.data(), h_st0.size() * 4);
  cb.begin();
  q4_vk_gdn_conv_l2_ab(cb, ps, d_qkvz, d_ab, d_cw, d_st, d_Alog, d_dtb,
                       d_q, d_k, d_v, d_beta, d_g, maxT, /*write_state=*/true);
  cb.submit_and_wait();

  std::vector<float> got_q(maxT * 2048), got_k(maxT * 2048), got_v(maxT * 4096);
  std::vector<float> got_beta(maxT * 32), got_g(maxT * 32), got_st(8192 * 3);
  xfer.download(d_q, got_q.data(), got_q.size() * 4);
  xfer.download(d_k, got_k.data(), got_k.size() * 4);
  xfer.download(d_v, got_v.data(), got_v.size() * 4);
  xfer.download(d_beta, got_beta.data(), got_beta.size() * 4);
  xfer.download(d_g, got_g.data(), got_g.size() * 4);
  xfer.download(d_st, got_st.data(), got_st.size() * 4);

  std::vector<float> ref_q(maxT * 2048), ref_k(maxT * 2048), ref_v(maxT * 4096);
  std::vector<float> ref_beta(maxT * 32), ref_g(maxT * 32), ref_st = h_st0;
  for (int t = 0; t < maxT; ++t) {
    for (int h = 0; h < 32; ++h) {
      const double a = h_ab[t * 64 + h];
      const double b = h_ab[t * 64 + 32 + h];
      ref_beta[t * 32 + h] = static_cast<float>(1.0 / (1.0 + std::exp(-b)));
      const double x = a + double(h_dtb[h]);
      const double sp = (x > 20.0) ? x : std::log1p(std::exp(x));
      ref_g[t * 32 + h] = static_cast<float>(-std::exp(double(h_Alog[h])) * sp);
    }
    std::vector<double> act(8192);
    for (int c = 0; c < 8192; ++c) {
      float* st = ref_st.data() + c * 3;
      const double xv = h_qkvz[t * 12288 + c];
      const double y = double(h_cw[c * 4 + 0]) * st[0] + double(h_cw[c * 4 + 1]) * st[1] +
                       double(h_cw[c * 4 + 2]) * st[2] + double(h_cw[c * 4 + 3]) * xv;
      st[0] = st[1]; st[1] = st[2]; st[2] = static_cast<float>(xv);
      act[c] = y / (1.0 + std::exp(-y));
    }
    for (int h = 0; h < 16; ++h) {
      double ssq = 0.0, ssk = 0.0;
      for (int d = 0; d < 128; ++d) {
        ssq += act[h * 128 + d] * act[h * 128 + d];
        ssk += act[2048 + h * 128 + d] * act[2048 + h * 128 + d];
      }
      const double invq = double(kInvSqrt128) / std::sqrt(ssq + 1e-6);
      const double invk = 1.0 / std::sqrt(ssk + 1e-6);
      for (int d = 0; d < 128; ++d) {
        ref_q[(t * 16 + h) * 128 + d] = static_cast<float>(act[h * 128 + d] * invq);
        ref_k[(t * 16 + h) * 128 + d] = static_cast<float>(act[2048 + h * 128 + d] * invk);
      }
    }
    for (int d = 0; d < 4096; ++d) ref_v[t * 4096 + d] = static_cast<float>(act[4096 + d]);
  }
  require(rel_l2(got_q, ref_q) < 1e-5, "gdn_conv q mismatch");
  require(rel_l2(got_k, ref_k) < 1e-5, "gdn_conv k mismatch");
  require(rel_l2(got_v, ref_v) < 1e-5, "gdn_conv v mismatch");
  require(rel_l2(got_beta, ref_beta) < 1e-5, "gdn_conv beta mismatch");
  require(rel_l2(got_g, ref_g) < 1e-5, "gdn_conv g mismatch");
  require(rel_l2(got_st, ref_st) < 1e-6, "gdn_conv state mismatch");

  // 4b. Test gdn_state_recur vs CPU FP64 oracle at T=8
  {
    const int T8 = 8;
    xfer.upload(d_S_rec, h_S0.data(), h_S0.size() * 4);
    cb.begin();
    q4_vk_gdn_state_recur(cb, ps, d_q, d_k, d_v, d_beta, d_g, d_S_rec, d_core_rec, T8, /*write_state=*/true);
    cb.submit_and_wait();

    std::vector<float> got_core8(T8 * 4096), got_S8(h_S0.size());
    xfer.download(d_core_rec, got_core8.data(), got_core8.size() * 4);
    xfer.download(d_S_rec, got_S8.data(), got_S8.size() * 4);

    std::vector<double> ref_S(h_S0.begin(), h_S0.end());
    std::vector<float> ref_core8(T8 * 4096);
    for (int t = 0; t < T8; ++t) {
      for (int h = 0; h < 32; ++h) {
        const int kh = h >> 1;
        const double dec = std::exp(double(got_g[t * 32 + h]));
        const double bt = double(got_beta[t * 32 + h]);
        double* Sh = ref_S.data() + size_t(h) * 128 * 128;
        for (int vc = 0; vc < 128; ++vc) {
          double pred = 0.0;
          for (int kr = 0; kr < 128; ++kr) {
            Sh[kr * 128 + vc] *= dec;
            pred += Sh[kr * 128 + vc] * double(got_k[(t * 16 + kh) * 128 + kr]);
          }
          const double delta = (double(got_v[(t * 32 + h) * 128 + vc]) - pred) * bt;
          double o = 0.0;
          for (int kr = 0; kr < 128; ++kr) {
            Sh[kr * 128 + vc] += double(got_k[(t * 16 + kh) * 128 + kr]) * delta;
            o += Sh[kr * 128 + vc] * double(got_q[(t * 16 + kh) * 128 + kr]);
          }
          ref_core8[(t * 32 + h) * 128 + vc] = static_cast<float>(o);
        }
      }
    }
    std::vector<float> ref_Sf(ref_S.begin(), ref_S.end());
    const double err_c = rel_l2(got_core8, ref_core8);
    const double err_s = rel_l2(got_S8, ref_Sf);
    require(err_c < 1e-5, "gdn_state_recur(T=8) core relL2=" + std::to_string(err_c));
    require(err_s < 1e-5, "gdn_state_recur(T=8) S relL2=" + std::to_string(err_s));
  }

  // 4c. Chunk-32 WY vs state_recur equivalence across T = {1, 8, 16, 24, 32, 45, 64}
  const int test_Ts[] = {1, 8, 16, 24, 32, 45, 64};
  double max_wy_core_err = 0.0, max_wy_S_err = 0.0;
  for (int T : test_Ts) {
    xfer.upload(d_S_rec, h_S0.data(), h_S0.size() * 4);
    xfer.upload(d_S_wy, h_S0.data(), h_S0.size() * 4);

    cb.begin();
    q4_vk_gdn_state_recur(cb, ps, d_q, d_k, d_v, d_beta, d_g, d_S_rec, d_core_rec, T, true);
    q4_vk_gdn_wy_chunk32(cb, ps, d_q, d_k, d_v, d_beta, d_g, d_S_wy, d_core_wy, d_wy_w, d_wy_u, d_wy_a, T);
    cb.submit_and_wait();

    std::vector<float> c_rec(T * 4096), c_wy(T * 4096), s_rec(h_S0.size()), s_wy(h_S0.size());
    xfer.download(d_core_rec, c_rec.data(), c_rec.size() * 4);
    xfer.download(d_core_wy, c_wy.data(), c_wy.size() * 4);
    xfer.download(d_S_rec, s_rec.data(), s_rec.size() * 4);
    xfer.download(d_S_wy, s_wy.data(), s_wy.size() * 4);

    const double ec = rel_l2(c_wy, c_rec);
    const double es = rel_l2(s_wy, s_rec);
    max_wy_core_err = std::max(max_wy_core_err, ec);
    max_wy_S_err = std::max(max_wy_S_err, es);
    require(ec < 1e-4, "gdn_wy_chunk32 core mismatch at T=" + std::to_string(T) + " relL2=" + std::to_string(ec));
    require(es < 1e-4, "gdn_wy_chunk32 S mismatch at T=" + std::to_string(T) + " relL2=" + std::to_string(es));
  }

  // 4d. Test gdn_norm_gate (RAW w * sigmoid(z)) vs CPU FP64 oracle
  {
    const int T = 8;
    cb.begin();
    q4_vk_gdn_norm_gate(cb, ps, d_core_rec, d_qkvz, d_norm_w, d_gout, T, kDefaultEps);
    cb.submit_and_wait();

    std::vector<float> c_in(T * 4096), got_out(T * 4096), ref_out(T * 4096);
    xfer.download(d_core_rec, c_in.data(), c_in.size() * 4);
    xfer.download(d_gout, got_out.data(), got_out.size() * 4);

    for (int t = 0; t < T; ++t) {
      for (int h = 0; h < 32; ++h) {
        double ss = 0.0;
        const size_t base = (static_cast<size_t>(t) * 32 + h) * 128;
        for (int d = 0; d < 128; ++d) ss += double(c_in[base + d]) * double(c_in[base + d]);
        const double r = 1.0 / std::sqrt(ss / 128.0 + kDefaultEps);
        for (int d = 0; d < 128; ++d) {
          const double z = h_qkvz[static_cast<size_t>(t) * 12288 + 8192 + h * 128 + d];
          const double sg = double(h_norm_w[d]) / (1.0 + std::exp(-z));
          ref_out[base + d] = static_cast<float>(double(c_in[base + d]) * r * sg);
        }
      }
    }
    const double err_ng = rel_l2(got_out, ref_out);
    require(err_ng < 1e-5, "gdn_norm_gate relL2=" + std::to_string(err_ng));
  }

  // 4e. Test verify_m8 non-destructive + gdn_commit_layer(n_commit = 5) bit-exact vs T=5 direct!
  {
    const int n_commit = 5;
    xfer.upload(d_st, h_st0.data(), h_st0.size() * 4);
    xfer.upload(d_S_rec, h_S0.data(), h_S0.size() * 4);

    cb.begin();
    q4_vk_gdn_conv_l2_ab(cb, ps, d_qkvz, d_ab, d_cw, d_st, d_Alog, d_dtb,
                         d_q, d_k, d_v, d_beta, d_g, 8, /*write_state=*/false, d_qkvz8);
    q4_vk_gdn_state_recur(cb, ps, d_q, d_k, d_v, d_beta, d_g, d_S_rec, d_core_rec, 8, /*write_state=*/false);
    cb.submit_and_wait();

    std::vector<float> st_chk(h_st0.size()), S_chk(h_S0.size());
    xfer.download(d_st, st_chk.data(), st_chk.size() * 4);
    xfer.download(d_S_rec, S_chk.data(), S_chk.size() * 4);
    require(std::memcmp(st_chk.data(), h_st0.data(), h_st0.size() * 4) == 0, "gdn verify mutated conv_state");
    require(std::memcmp(S_chk.data(), h_S0.data(), h_S0.size() * 4) == 0, "gdn verify mutated S_state");

    // Commit n_commit = 5
    cb.begin();
    q4_vk_gdn_commit_layer(cb, ps, d_qkvz8, d_q, d_k, d_v, d_beta, d_g, d_st, d_S_rec, n_commit);
    cb.submit_and_wait();
    std::vector<float> st_committed(h_st0.size()), S_committed(h_S0.size());
    xfer.download(d_st, st_committed.data(), st_committed.size() * 4);
    xfer.download(d_S_rec, S_committed.data(), S_committed.size() * 4);

    // Direct T=5 run with write_state=true
    xfer.upload(d_st, h_st0.data(), h_st0.size() * 4);
    xfer.upload(d_S_wy, h_S0.data(), h_S0.size() * 4);
    cb.begin();
    q4_vk_gdn_conv_l2_ab(cb, ps, d_qkvz, d_ab, d_cw, d_st, d_Alog, d_dtb,
                         d_q, d_k, d_v, d_beta, d_g, n_commit, /*write_state=*/true);
    q4_vk_gdn_state_recur(cb, ps, d_q, d_k, d_v, d_beta, d_g, d_S_wy, d_core_wy, n_commit, /*write_state=*/true);
    cb.submit_and_wait();
    std::vector<float> st_direct(h_st0.size()), S_direct(h_S0.size());
    xfer.download(d_st, st_direct.data(), st_direct.size() * 4);
    xfer.download(d_S_wy, S_direct.data(), S_direct.size() * 4);

    require(std::memcmp(st_committed.data(), st_direct.data(), st_direct.size() * 4) == 0,
            "gdn_commit_layer conv_state not bit-exact vs direct T=5");
    require(std::memcmp(S_committed.data(), S_direct.data(), S_direct.size() * 4) == 0,
            "gdn_commit_layer S_state not bit-exact vs direct T=5");
  }

  std::printf("  PASS Test 4: max_wy_core=%.2e max_wy_S=%.2e commit_layer=bit-exact\n",
              max_wy_core_err, max_wy_S_err);
}

// ============================================================================
// TEST 5: 10L QSA (3D mRoPE, RotG4-256 bit-exact, BF16 KV, FP8 Indexer + Top-512 at pos>2048,
//                  Split-K GQA-8 dense & sparse, verify_snap & verify_restore)
// ============================================================================
void test_qsa_ops(yskn_vk::rt::Context& ctx, yskn_vk::rt::PipelineSet& ps,
                  yskn_vk::rt::Transfer& xfer, yskn_vk::rt::CommandBatch& cb) {
  std::printf("[Test 5] 10L QSA (3D mRoPE, RotG4-256 bit-pack, BF16 KV, FP8 idx+top512 @ pos>2048, GQA-8, verify snap/restore)...\n");
  TestRng rng(5005);
  yskn_vk::rt::Arena arena(ctx, 128ull << 20, "qsa_test");

  const int max_ctx = 2560;
  const int max_groups = (max_ctx + 3) / 4;  // 640
  const int chunkT = 64;
  const float rope_theta = kDefaultRopeTheta;
  const float eps = kDefaultEps;

  std::vector<float> h_qn(256), h_kn(256), h_iqn(128), h_ikn(128);
  for (auto& v : h_qn) v = rng.uniform(0.6f, 1.4f);
  for (auto& v : h_kn) v = rng.uniform(0.6f, 1.4f);
  for (auto& v : h_iqn) v = rng.uniform(0.6f, 1.4f);
  for (auto& v : h_ikn) v = rng.uniform(0.6f, 1.4f);

  auto d_qn = arena.alloc(256 * 4);
  auto d_kn = arena.alloc(256 * 4);
  auto d_iqn = arena.alloc(128 * 4);
  auto d_ikn = arena.alloc(128 * 4);
  xfer.upload(d_qn, h_qn.data(), 256 * 4);
  xfer.upload(d_kn, h_kn.data(), 256 * 4);
  xfer.upload(d_iqn, h_iqn.data(), 128 * 4);
  xfer.upload(d_ikn, h_ikn.data(), 128 * 4);

  auto d_qkv_idx = arena.alloc(chunkT * 9856 * 4);
  auto d_q = arena.alloc(chunkT * 4096 * 4);
  auto d_gate = arena.alloc(chunkT * 4096 * 4);
  auto d_iq = arena.alloc(chunkT * 512 * 4);
  auto d_out = arena.alloc(chunkT * 4096 * 4);
  auto d_pm = arena.alloc(256 * 16 * 4);
  auto d_pl = arena.alloc(256 * 16 * 4);
  auto d_po = arena.alloc(256 * 16 * 256 * 4);
  auto d_sel = arena.alloc(chunkT * 2051 * 4);
  auto d_scores = arena.alloc(chunkT * max_groups * 4);
  auto d_mrope = arena.alloc(3 * chunkT * 4);

  auto d_k_bf16 = arena.alloc(size_t(2) * max_ctx * 256 * 2);
  auto d_v_bf16 = arena.alloc(size_t(2) * max_ctx * 256 * 2);

  Q4VkRotG4Layer rotg4{};
  rotg4.enabled = true;
  rotg4.max_ctx = max_ctx;
  rotg4.kp = arena.alloc(size_t(2) * max_ctx * 128);
  rotg4.vp = arena.alloc(size_t(2) * max_ctx * 128);
  rotg4.ks = arena.alloc(size_t(2) * max_ctx * 8);
  rotg4.vs = arena.alloc(size_t(2) * max_ctx * 8);
  rotg4.ksink = arena.alloc(size_t(2) * 16 * 256 * 2);
  rotg4.vsink = arena.alloc(size_t(2) * 16 * 256 * 2);
  rotg4.kring = arena.alloc(size_t(2) * 512 * 256 * 2);
  rotg4.vring = arena.alloc(size_t(2) * 512 * 256 * 2);
  rotg4.rtag = arena.alloc(512 * 4);

  Q4VkRotG4Layer rotg4_off{};
  rotg4_off.enabled = false;
  rotg4_off.max_ctx = max_ctx;

  auto d_idx_kp_fp8 = arena.alloc(size_t(max_groups) * 128);
  auto d_idx_kp_sc = arena.alloc(size_t(max_groups) * 4);
  auto d_idx_tail_k = arena.alloc(128 * 4);
  auto d_idx_tail_pos0 = arena.alloc(4);
  auto d_idx_tail_len = arena.alloc(4);

  Q4VkQsaVerifyBufs snap{};
  snap.snap_rtag8 = arena.alloc(8 * 4);
  snap.snap_rk8 = arena.alloc(8 * 2 * 256 * 2);
  snap.snap_rv8 = arena.alloc(8 * 2 * 256 * 2);
  snap.snap_idx_k8 = arena.alloc(8 * 128 * 4);
  snap.snap_idx_m8 = arena.alloc(8 * 2 * 4);

  auto zero_states = [&]() {
    cb.begin();
    cb.fill(rotg4.rtag, 0);
    cb.fill(d_idx_tail_k, 0);
    cb.fill(d_idx_tail_pos0, 0);
    cb.fill(d_idx_tail_len, 0);
    cb.barrier_transfer_to_compute();
    cb.submit_and_wait();
  };

  // ---- 5a. Bit-exact RotG4-256 + 3D mRoPE + FP8 indexer pool at T=4 ----
  {
    zero_states();
    const int T = 4;
    const int pos0 = 0;
    std::vector<float> h_in(T * 9856);
    for (auto& v : h_in) v = rng.uniform(-1.5f, 1.5f);
    std::vector<int32_t> h_mrope = {
        10, 11, 12, 13,   // pt
        20, 22, 24, 26,   // ph
        30, 35, 40, 45};  // pw
    xfer.upload(d_qkv_idx, h_in.data(), h_in.size() * 4);
    xfer.upload(d_mrope, h_mrope.data(), h_mrope.size() * 4);

    cb.begin();
    q4_vk_qsa_prep(cb, ps, d_qkv_idx, d_qn, d_kn, d_iqn, d_ikn,
                   pos0, T, max_ctx, rope_theta, eps,
                   d_q, d_gate, d_iq, d_k_bf16, d_v_bf16, rotg4,
                   d_idx_kp_fp8, d_idx_kp_sc, d_idx_tail_k, d_idx_tail_pos0, d_idx_tail_len,
                   {}, {}, d_mrope, 0);
    cb.submit_and_wait();

    std::vector<float> got_q(T * 4096), got_iq(T * 512);
    std::vector<uint8_t> got_kp(size_t(2) * max_ctx * 128), got_vp(size_t(2) * max_ctx * 128);
    std::vector<uint64_t> got_ks(size_t(2) * max_ctx), got_vs(size_t(2) * max_ctx);
    std::vector<int32_t> got_rtag(512);
    std::vector<uint8_t> got_fp8(128);
    std::vector<float> got_sc(1);
    xfer.download(d_q, got_q.data(), got_q.size() * 4);
    xfer.download(d_iq, got_iq.data(), got_iq.size() * 4);
    xfer.download(rotg4.kp, got_kp.data(), got_kp.size());
    xfer.download(rotg4.vp, got_vp.data(), got_vp.size());
    xfer.download(rotg4.ks, got_ks.data(), got_ks.size() * 8);
    xfer.download(rotg4.vs, got_vs.data(), got_vs.size() * 8);
    xfer.download(rotg4.rtag, got_rtag.data(), 512 * 4);
    xfer.download(d_idx_kp_fp8, got_fp8.data(), 128);
    xfer.download(d_idx_kp_sc, got_sc.data(), 4);

    // CPU reference check for Q, K RotG4 pack, V RotG4 pack, and FP8 idx group 0
    std::vector<float> ref_q(T * 4096), ref_iq(T * 512);
    for (int t = 0; t < T; ++t) {
      const int pt = h_mrope[t], ph = h_mrope[T + t], pw = h_mrope[2 * T + t];
      require(got_rtag[t] == t + 1, "rtag mismatch at t=" + std::to_string(t));
      for (int qh = 0; qh < 16; ++qh) {
        std::vector<float> v(256);
        double ss = 0.0;
        for (int d = 0; d < 256; ++d) {
          v[d] = h_in[t * 9856 + qh * 512 + d];
          ss += double(v[d]) * double(v[d]);
        }
        const float r = static_cast<float>(1.0 / std::sqrt(ss / 256.0 + eps));
        for (int d = 0; d < 256; ++d) v[d] = v[d] * r * h_qn[d];
        host_mrope64(v.data(), pt, ph, pw, rope_theta);
        host_fwht256(v, false);
        std::memcpy(&ref_q[(t * 16 + qh) * 256], v.data(), 256 * 4);
      }
      for (int kh = 0; kh < 2; ++kh) {
        std::vector<float> kv(256), vv(256);
        double ss = 0.0;
        for (int d = 0; d < 256; ++d) {
          kv[d] = h_in[t * 9856 + 8192 + kh * 256 + d];
          vv[d] = h_in[t * 9856 + 8192 + 512 + kh * 256 + d];
          ss += double(kv[d]) * double(kv[d]);
        }
        const float r = static_cast<float>(1.0 / std::sqrt(ss / 256.0 + eps));
        for (int d = 0; d < 256; ++d) kv[d] = kv[d] * r * h_kn[d];
        host_mrope64(kv.data(), pt, ph, pw, rope_theta);
        host_fwht256(kv, false);
        host_fwht256(vv, false);
        uint8_t exp_kp[128], exp_vp[128];
        uint64_t exp_ks = 0, exp_vs = 0;
        host_rotg4_encode(kv.data(), exp_kp, exp_ks);
        host_rotg4_encode(vv.data(), exp_vp, exp_vs);
        const size_t kv_idx = size_t(kh) * max_ctx + t;
        require(got_ks[kv_idx] == exp_ks, "RotG4 ks bit-pack mismatch");
        require(got_vs[kv_idx] == exp_vs, "RotG4 vs bit-pack mismatch");
        require(std::memcmp(&got_kp[kv_idx * 128], exp_kp, 128) == 0, "RotG4 kp bit-pack mismatch");
        require(std::memcmp(&got_vp[kv_idx * 128], exp_vp, 128) == 0, "RotG4 vp bit-pack mismatch");
      }
      for (int h = 0; h < 4; ++h) {
        std::vector<float> v(128);
        double ss = 0.0;
        for (int d = 0; d < 128; ++d) {
          v[d] = h_in[t * 9856 + 9216 + h * 128 + d];
          ss += double(v[d]) * double(v[d]);
        }
        const float r = static_cast<float>(1.0 / std::sqrt(ss / 128.0 + eps));
        for (int d = 0; d < 128; ++d) v[d] = v[d] * r * h_iqn[d];
        host_mrope64(v.data(), pt, ph, pw, rope_theta);
        std::memcpy(&ref_iq[(t * 4 + h) * 128], v.data(), 128 * 4);
      }
    }
    require(rel_l2(got_q, ref_q) < 1e-5, "qsa_prep 3D mRoPE Q mismatch");
    require(rel_l2(got_iq, ref_iq) < 1e-5, "qsa_prep 3D mRoPE iQ mismatch");

    // Verify FP8 indexer group 0 (mean of 4 tokens, mRoPE at t=0's (pt,ph,pw))
    std::vector<float> ik(128, 0.0f);
    for (int t = 0; t < 4; ++t) {
      for (int d = 0; d < 128; ++d) ik[d] += h_in[t * 9856 + 9216 + 512 + d];
    }
    double ss = 0.0;
    for (int d = 0; d < 128; ++d) { ik[d] *= 0.25f; ss += double(ik[d]) * double(ik[d]); }
    const float r = static_cast<float>(1.0 / std::sqrt(ss / 128.0 + eps));
    for (int d = 0; d < 128; ++d) ik[d] = ik[d] * r * h_ikn[d];
    host_mrope64(ik.data(), h_mrope[0], h_mrope[T], h_mrope[2 * T], rope_theta);
    float vmax = 0.0f;
    for (int d = 0; d < 128; ++d) vmax = std::max(vmax, std::fabs(ik[d]));
    const float exp_sc = std::max(vmax / 448.0f, 1e-12f);
    require(std::fabs(got_sc[0] - exp_sc) / exp_sc < 1e-5f, "FP8 idx kp_sc mismatch");
    int fp8_diffs = 0;
    for (int d = 0; d < 128; ++d) {
      if (got_fp8[d] != q4_vk_f32_to_e4m3(ik[d] / exp_sc)) ++fp8_diffs;
    }
    require(fp8_diffs == 0, "FP8 idx kp_fp8 not bit-exact, diffs=" + std::to_string(fp8_diffs));
  }

  // ---- 5b. BF16 KV path dense attention (T=12 prefill + T=1 decode) vs CPU FP64 oracle ----
  {
    zero_states();
    const int T = 12;
    std::vector<float> h_in(T * 9856);
    for (auto& v : h_in) v = rng.uniform(-1.0f, 1.0f);
    xfer.upload(d_qkv_idx, h_in.data(), h_in.size() * 4);

    cb.begin();
    q4_vk_qsa_prep(cb, ps, d_qkv_idx, d_qn, d_kn, d_iqn, d_ikn,
                   0, T, max_ctx, rope_theta, eps,
                   d_q, d_gate, d_iq, d_k_bf16, d_v_bf16, rotg4_off,
                   d_idx_kp_fp8, d_idx_kp_sc, d_idx_tail_k, d_idx_tail_pos0, d_idx_tail_len);
    q4_vk_qsa_attn(cb, ps, d_q, d_gate, d_k_bf16, d_v_bf16, rotg4_off,
                   {}, /*sparse_now=*/false, 0, T, max_ctx, d_pm, d_pl, d_po, d_out);
    cb.submit_and_wait();

    std::vector<float> got_q(T * 4096), got_gate(T * 4096), got_out(T * 4096);
    std::vector<uint16_t> got_kb(size_t(2) * max_ctx * 256), got_vb(size_t(2) * max_ctx * 256);
    xfer.download(d_q, got_q.data(), got_q.size() * 4);
    xfer.download(d_gate, got_gate.data(), got_gate.size() * 4);
    xfer.download(d_out, got_out.data(), got_out.size() * 4);
    xfer.download(d_k_bf16, got_kb.data(), got_kb.size() * 2);
    xfer.download(d_v_bf16, got_vb.data(), got_vb.size() * 2);

    std::vector<float> ref_out(T * 4096);
    for (int t = 0; t < T; ++t) {
      for (int qh = 0; qh < 16; ++qh) {
        const int kvh = qh / 8;
        std::vector<double> scores(t + 1);
        double m = -1e30;
        for (int kp = 0; kp <= t; ++kp) {
          double dot = 0.0;
          for (int d = 0; d < 256; ++d) {
            dot += double(got_q[(t * 16 + qh) * 256 + d]) *
                   double(q4_vk_bf16_to_f32(got_kb[(size_t(kvh) * max_ctx + kp) * 256 + d]));
          }
          scores[kp] = dot * 0.0625;
          m = std::max(m, scores[kp]);
        }
        double lsum = 0.0;
        std::vector<double> acc(256, 0.0);
        for (int kp = 0; kp <= t; ++kp) {
          const double w = std::exp(scores[kp] - m);
          lsum += w;
          for (int d = 0; d < 256; ++d) {
            acc[d] += w * double(q4_vk_bf16_to_f32(got_vb[(size_t(kvh) * max_ctx + kp) * 256 + d]));
          }
        }
        for (int d = 0; d < 256; ++d) {
          const double g = 1.0 / (1.0 + std::exp(-double(got_gate[(t * 16 + qh) * 256 + d])));
          ref_out[(t * 16 + qh) * 256 + d] = static_cast<float>((acc[d] / lsum) * g);
        }
      }
    }
    const double err_bf16_attn = rel_l2(got_out, ref_out);
    require(err_bf16_attn < 1e-5, "qsa_attn BF16 relL2=" + std::to_string(err_bf16_attn));
  }

  // ---- 5c. Long-context pos = 2101 (> 2048!): Sink16 + Evicted RotG4-4bit + Ring512 + Indexer Top-512 + Sparse GQA-8 ----
  {
    zero_states();
    const int total_prefill = 2101;  // 525 complete groups (> 512!) + 1 tail token (pos=2100)
    std::vector<float> h_chunk(chunkT * 9856);

    for (int pos = 0; pos < total_prefill; pos += chunkT) {
      const int curT = std::min(chunkT, total_prefill - pos);
      for (int i = 0; i < curT * 9856; ++i) h_chunk[i] = rng.uniform(-0.8f, 0.8f);
      xfer.upload(d_qkv_idx, h_chunk.data(), static_cast<size_t>(curT) * 9856 * 4);
      cb.begin();
      q4_vk_qsa_prep(cb, ps, d_qkv_idx, d_qn, d_kn, d_iqn, d_ikn,
                     pos, curT, max_ctx, rope_theta, eps,
                     d_q, d_gate, d_iq, d_k_bf16, d_v_bf16, rotg4,
                     d_idx_kp_fp8, d_idx_kp_sc, d_idx_tail_k, d_idx_tail_pos0, d_idx_tail_len);
      cb.submit_and_wait();
    }

    // Now decode 2 tokens at pos0 = 2101 (q_count = 2102 -> 525 groups + 2 tail; q_count = 2103 -> 525 groups + 3 tail!)
    const int dec_pos0 = total_prefill;
    const int decT = 2;
    for (int i = 0; i < decT * 9856; ++i) h_chunk[i] = rng.uniform(-0.8f, 0.8f);
    xfer.upload(d_qkv_idx, h_chunk.data(), static_cast<size_t>(decT) * 9856 * 4);

    const int g_cap = (dec_pos0 + decT + 3) / 4;
    cb.begin();
    q4_vk_qsa_prep(cb, ps, d_qkv_idx, d_qn, d_kn, d_iqn, d_ikn,
                   dec_pos0, decT, max_ctx, rope_theta, eps,
                   d_q, d_gate, d_iq, d_k_bf16, d_v_bf16, rotg4,
                   d_idx_kp_fp8, d_idx_kp_sc, d_idx_tail_k, d_idx_tail_pos0, d_idx_tail_len);
    q4_vk_qsa_index_select(cb, ps, d_iq, d_idx_kp_fp8, d_idx_kp_sc,
                           dec_pos0, decT, g_cap, d_sel, d_scores);
    q4_vk_qsa_attn(cb, ps, d_q, d_gate, d_k_bf16, d_v_bf16, rotg4,
                   d_sel, /*sparse_now=*/true, dec_pos0, decT, max_ctx, d_pm, d_pl, d_po, d_out);
    cb.submit_and_wait();

    // Verify indexer scores & BIT-EXACT top-512 selection
    std::vector<float> got_iq(decT * 512), got_scores(decT * g_cap), got_kp_sc(g_cap);
    std::vector<uint8_t> got_kp_fp8(size_t(g_cap) * 128);
    std::vector<int32_t> got_sel(decT * 2051);
    xfer.download(d_iq, got_iq.data(), got_iq.size() * 4);
    xfer.download(d_idx_kp_fp8, got_kp_fp8.data(), got_kp_fp8.size());
    xfer.download(d_idx_kp_sc, got_kp_sc.data(), got_kp_sc.size() * 4);
    xfer.download(d_scores, got_scores.data(), got_scores.size() * 4);
    xfer.download(d_sel, got_sel.data(), got_sel.size() * 4);

    for (int t = 0; t < decT; ++t) {
      const int q_count = dec_pos0 + t + 1;
      const int complete_g = q_count >> 2;
      require(complete_g > 512, "expected complete_g > 512");
      std::vector<float> ref_sc(complete_g);
      for (int g = 0; g < complete_g; ++g) {
        const float sc = got_kp_sc[g];
        double tot = 0.0;
        for (int h = 0; h < 4; ++h) {
          double d = 0.0;
          for (int k = 0; k < 128; ++k) {
            d += double(got_iq[(t * 4 + h) * 128 + k]) * double(q4_vk_e4m3_to_f32(got_kp_fp8[g * 128 + k]) * sc);
          }
          if (d > 0.0) tot += d;
        }
        ref_sc[g] = static_cast<float>(tot * double(kInvSqrt128));
      }
      std::vector<float> gpu_sc_valid(got_scores.begin() + t * g_cap, got_scores.begin() + t * g_cap + complete_g);
      require(rel_l2(gpu_sc_valid, ref_sc) < 1e-5, "qsa_idx_score relL2 mismatch");

      // Exact top-512 from GPU scores (testing radix top-512 algorithm bit-exactness)
      std::vector<int> order(complete_g);
      std::iota(order.begin(), order.end(), 0);
      auto key_u = [&](int g) -> uint32_t {
        float sv = gpu_sc_valid[g];
        if (sv <= 0.0f) return 0u;
        uint32_t u = 0;
        std::memcpy(&u, &sv, 4);
        return u;
      };
      std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        const uint32_t ua = key_u(a), ub = key_u(b);
        return (ua != ub) ? (ua > ub) : (a < b);
      });
      order.resize(512);
      std::sort(order.begin(), order.end());
      for (int slot = 0; slot < 512; ++slot) {
        for (int k = 0; k < 4; ++k) {
          const int exp_tok = order[slot] * 4 + k;
          const int got_tok = got_sel[t * 2051 + slot * 4 + k];
          require(got_tok == exp_tok, "topk512 bit mismatch at slot=" + std::to_string(slot));
        }
      }
      for (int k = 0; k < 3; ++k) {
        const int p = complete_g * 4 + k;
        const int exp_tail = (p < q_count) ? p : -1;
        require(got_sel[t * 2051 + 2048 + k] == exp_tail, "topk512 tail mismatch");
      }
    }

    // Verify sparse RotG4-256 GQA-8 attention (exercises Sink16 + evicted 4-bit RotG4 + Ring512 + inv-FWHT256!)
    std::vector<float> got_q(decT * 4096), got_gate(decT * 4096), got_out(decT * 4096);
    std::vector<uint8_t> got_kp(size_t(2) * max_ctx * 128), got_vp(size_t(2) * max_ctx * 128);
    std::vector<uint64_t> got_ks(size_t(2) * max_ctx), got_vs(size_t(2) * max_ctx);
    std::vector<uint16_t> got_ksink(2 * 16 * 256), got_vsink(2 * 16 * 256);
    std::vector<uint16_t> got_kring(2 * 512 * 256), got_vring(2 * 512 * 256);
    std::vector<int32_t> got_rtag(512);
    xfer.download(d_q, got_q.data(), got_q.size() * 4);
    xfer.download(d_gate, got_gate.data(), got_gate.size() * 4);
    xfer.download(d_out, got_out.data(), got_out.size() * 4);
    xfer.download(rotg4.kp, got_kp.data(), got_kp.size());
    xfer.download(rotg4.vp, got_vp.data(), got_vp.size());
    xfer.download(rotg4.ks, got_ks.data(), got_ks.size() * 8);
    xfer.download(rotg4.vs, got_vs.data(), got_vs.size() * 8);
    xfer.download(rotg4.ksink, got_ksink.data(), got_ksink.size() * 2);
    xfer.download(rotg4.vsink, got_vsink.data(), got_vsink.size() * 2);
    xfer.download(rotg4.kring, got_kring.data(), got_kring.size() * 2);
    xfer.download(rotg4.vring, got_vring.data(), got_vring.size() * 2);
    xfer.download(rotg4.rtag, got_rtag.data(), 512 * 4);

    // Check that all 3 tiers (Sink16, Evicted RotG4, Ring512) are actually hit by sel_idx!
    int hit_sink = 0, hit_ring = 0, hit_rotg4 = 0;
    for (int j = 0; j < 2051; ++j) {
      const int kp = got_sel[j];
      if (kp < 0) continue;
      if (kp < 16) ++hit_sink;
      else if (got_rtag[kp & 511] == kp + 1) ++hit_ring;
      else ++hit_rotg4;
    }
    require(hit_sink > 0 && hit_ring > 0 && hit_rotg4 > 0,
            "expected hits across all 3 RotG4 tiers (sink=" + std::to_string(hit_sink) +
            " ring=" + std::to_string(hit_ring) + " rotg4=" + std::to_string(hit_rotg4) + ")");

    // CPU reference for sparse RotG4 attention at t=0..decT-1
    std::vector<float> ref_out(decT * 4096);
    auto fetch_cpu_kv = [&](int kvh, int kp, bool is_v, float out256[256]) {
      if (kp < 16) {
        const auto& src = is_v ? got_vsink : got_ksink;
        for (int d = 0; d < 256; ++d) out256[d] = q4_vk_bf16_to_f32(src[(kvh * 16 + kp) * 256 + d]);
      } else if (got_rtag[kp & 511] == kp + 1) {
        const auto& src = is_v ? got_vring : got_kring;
        for (int d = 0; d < 256; ++d) out256[d] = q4_vk_bf16_to_f32(src[(kvh * 512 + (kp & 511)) * 256 + d]);
      } else {
        const size_t idx = size_t(kvh) * max_ctx + kp;
        host_rotg4_decode_bf16(is_v ? &got_vp[idx * 128] : &got_kp[idx * 128],
                               is_v ? got_vs[idx] : got_ks[idx], out256);
      }
    };
    for (int t = 0; t < decT; ++t) {
      for (int kvh = 0; kvh < 2; ++kvh) {
        // Pre-decode selected KV once for the 8 Q heads
        std::vector<int> valid_kps;
        for (int j = 0; j < 2051; ++j) {
          if (got_sel[t * 2051 + j] >= 0) valid_kps.push_back(got_sel[t * 2051 + j]);
        }
        std::vector<float> ks_dec(valid_kps.size() * 256), vs_dec(valid_kps.size() * 256);
        for (size_t i = 0; i < valid_kps.size(); ++i) {
          fetch_cpu_kv(kvh, valid_kps[i], false, &ks_dec[i * 256]);
          fetch_cpu_kv(kvh, valid_kps[i], true, &vs_dec[i * 256]);
        }
        for (int w = 0; w < 8; ++w) {
          const int qh = kvh * 8 + w;
          std::vector<double> sc(valid_kps.size());
          double m = -1e30;
          for (size_t i = 0; i < valid_kps.size(); ++i) {
            double dp = 0.0;
            for (int d = 0; d < 256; ++d) {
              dp += double(got_q[(t * 16 + qh) * 256 + d]) * double(ks_dec[i * 256 + d]);
            }
            sc[i] = dp * 0.0625;
            m = std::max(m, sc[i]);
          }
          double lsum = 0.0;
          std::vector<double> acc(256, 0.0);
          for (size_t i = 0; i < valid_kps.size(); ++i) {
            const double p = std::exp(sc[i] - m);
            lsum += p;
            for (int d = 0; d < 256; ++d) acc[d] += p * double(vs_dec[i * 256 + d]);
          }
          std::vector<float> ov(256);
          for (int d = 0; d < 256; ++d) ov[d] = static_cast<float>(acc[d] / lsum);
          host_fwht256(ov, /*inverse=*/true);
          for (int d = 0; d < 256; ++d) {
            const double g = 1.0 / (1.0 + std::exp(-double(got_gate[(t * 16 + qh) * 256 + d])));
            ref_out[(t * 16 + qh) * 256 + d] = static_cast<float>(double(ov[d]) * g);
          }
        }
      }
    }
    const double err_rotg4_sparse = rel_l2(got_out, ref_out);
    require(err_rotg4_sparse < 1e-4, "qsa_attn RotG4 sparse relL2=" + std::to_string(err_rotg4_sparse));

    // Also test topk512 tie-breaking directly when 100+ groups tie at exact threshold score!
    {
      const int tie_pos0 = 2400;  // q_count = 2401 -> complete_g = 600 (> 512)
      const int tie_gcap = 600;
      std::vector<float> tie_scores(tie_gcap, 0.0f);
      // 400 groups strictly above 1.5, 150 groups tied at exact 1.5, 50 groups below 1.5
      for (int g = 0; g < tie_gcap; ++g) {
        if (g % 3 == 0 && g < 3 * 200) tie_scores[g] = 2.0f + float(g) * 1e-4f;
        else if (g % 3 == 1 && g < 3 * 200) tie_scores[g] = 3.0f + float(g) * 1e-4f;
        else if (g < 550) tie_scores[g] = 1.5f;
        else tie_scores[g] = 0.5f;
      }
      xfer.upload(d_scores, tie_scores.data(), tie_scores.size() * 4);
      const auto& p_topk = ps.embedded("shaders/qsa/qsa_idx_topk512", 2, 8);
      struct { int32_t pos0; uint32_t g_cap; } tpc{tie_pos0, static_cast<uint32_t>(tie_gcap)};
      cb.begin();
      cb.dispatch(p_topk, {d_scores.view(), d_sel.view()}, &tpc, sizeof(tpc), 1u, 1u, 1u);
      cb.barrier_compute_to_compute();
      cb.submit_and_wait();
      std::vector<int32_t> tie_sel(2051);
      xfer.download(d_sel, tie_sel.data(), 2051 * 4);

      std::vector<int> ord(tie_gcap);
      std::iota(ord.begin(), ord.end(), 0);
      std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) {
        return (tie_scores[a] != tie_scores[b]) ? (tie_scores[a] > tie_scores[b]) : (a < b);
      });
      ord.resize(512);
      std::sort(ord.begin(), ord.end());
      for (int slot = 0; slot < 512; ++slot) {
        for (int k = 0; k < 4; ++k) {
          require(tie_sel[slot * 4 + k] == ord[slot] * 4 + k,
                  "topk512 tie-break mismatch at slot=" + std::to_string(slot));
        }
      }
      require(tie_sel[2048] == 2400 && tie_sel[2049] == -1 && tie_sel[2050] == -1,
              "topk512 tie-break tail mismatch");
    }


    // ---- 5d. Verify snap & restore at pos0 = 2103 (Ring512 fully populated!) ----
    const int v_pos0 = dec_pos0 + decT;  // 2103 (tlen currently 3!)
    const int n_commit = 3;

    // Save pre-verify ring and indexer states on host
    std::vector<int32_t> pre_rtag(512);
    std::vector<uint16_t> pre_kring(2 * 512 * 256), pre_vring(2 * 512 * 256);
    std::vector<float> pre_tail_k(128);
    int32_t pre_tail_pos0 = 0, pre_tail_len = 0;
    xfer.download(rotg4.rtag, pre_rtag.data(), 512 * 4);
    xfer.download(rotg4.kring, pre_kring.data(), pre_kring.size() * 2);
    xfer.download(rotg4.vring, pre_vring.data(), pre_vring.size() * 2);
    xfer.download(d_idx_tail_k, pre_tail_k.data(), 128 * 4);
    xfer.download(d_idx_tail_pos0, &pre_tail_pos0, 4);
    xfer.download(d_idx_tail_len, &pre_tail_len, 4);

    // Prepare 8 speculative tokens
    std::vector<float> h_ver8(8 * 9856);
    for (auto& v : h_ver8) v = rng.uniform(-0.8f, 0.8f);
    xfer.upload(d_qkv_idx, h_ver8.data(), h_ver8.size() * 4);

    cb.begin();
    q4_vk_qsa_verify_snap(cb, ps, rotg4, snap, v_pos0);
    q4_vk_qsa_prep(cb, ps, d_qkv_idx, d_qn, d_kn, d_iqn, d_ikn,
                   v_pos0, 8, max_ctx, rope_theta, eps,
                   d_q, d_gate, d_iq, d_k_bf16, d_v_bf16, rotg4,
                   d_idx_kp_fp8, d_idx_kp_sc, d_idx_tail_k, d_idx_tail_pos0, d_idx_tail_len,
                   snap.snap_idx_k8, snap.snap_idx_m8);
    q4_vk_qsa_verify_restore(cb, ps, rotg4, d_idx_tail_k, d_idx_tail_pos0, d_idx_tail_len,
                             snap, v_pos0, n_commit);
    cb.submit_and_wait();

    std::vector<int32_t> res_rtag(512);
    std::vector<uint16_t> res_kring(2 * 512 * 256), res_vring(2 * 512 * 256);
    std::vector<float> res_tail_k(128);
    int32_t res_tail_pos0 = 0, res_tail_len = 0;
    xfer.download(rotg4.rtag, res_rtag.data(), 512 * 4);
    xfer.download(rotg4.kring, res_kring.data(), res_kring.size() * 2);
    xfer.download(rotg4.vring, res_vring.data(), res_vring.size() * 2);
    xfer.download(d_idx_tail_k, res_tail_k.data(), 128 * 4);
    xfer.download(d_idx_tail_pos0, &res_tail_pos0, 4);
    xfer.download(d_idx_tail_len, &res_tail_len, 4);

    // Check slots 0..n_commit-1 have NEW rtags, and slots n_commit..7 match pre-verify BIT-EXACT!
    for (int t = 0; t < 8; ++t) {
      const int rslot = (v_pos0 + t) & 511;
      if (t < n_commit) {
        require(res_rtag[rslot] == v_pos0 + t + 1, "committed rtag mismatch at t=" + std::to_string(t));
      } else {
        require(res_rtag[rslot] == pre_rtag[rslot], "restored rtag mismatch at t=" + std::to_string(t));
        for (int kh = 0; kh < 2; ++kh) {
          const size_t off = (size_t(kh) * 512 + rslot) * 256;
          require(std::memcmp(&res_kring[off], &pre_kring[off], 256 * 2) == 0, "restored kring mismatch");
          require(std::memcmp(&res_vring[off], &pre_vring[off], 256 * 2) == 0, "restored vring mismatch");
        }
      }
    }

    // Re-run clean T=n_commit from pre-verify indexer state and verify BIT-EXACT match!
    xfer.upload(d_idx_tail_k, pre_tail_k.data(), 128 * 4);
    xfer.upload(d_idx_tail_pos0, &pre_tail_pos0, 4);
    xfer.upload(d_idx_tail_len, &pre_tail_len, 4);
    cb.begin();
    q4_vk_qsa_prep(cb, ps, d_qkv_idx, d_qn, d_kn, d_iqn, d_ikn,
                   v_pos0, n_commit, max_ctx, rope_theta, eps,
                   d_q, d_gate, d_iq, d_k_bf16, d_v_bf16, rotg4,
                   d_idx_kp_fp8, d_idx_kp_sc, d_idx_tail_k, d_idx_tail_pos0, d_idx_tail_len);
    cb.submit_and_wait();

    std::vector<float> dir_tail_k(128);
    int32_t dir_tail_pos0 = 0, dir_tail_len = 0;
    xfer.download(d_idx_tail_k, dir_tail_k.data(), 128 * 4);
    xfer.download(d_idx_tail_pos0, &dir_tail_pos0, 4);
    xfer.download(d_idx_tail_len, &dir_tail_len, 4);

    require(res_tail_pos0 == dir_tail_pos0 && res_tail_len == dir_tail_len,
            "restored idx_tail meta mismatch vs direct T=3");
    require(std::memcmp(res_tail_k.data(), dir_tail_k.data(), 128 * 4) == 0,
            "restored idx_tail_k not bit-exact vs direct T=3");

    // ---- 5e. Dense RotG4 prefill (T=16, n_splits=2) vs BF16 dense prefill (orthogonal FWHT exact on Sink16!) ----
    {
      const int pfT = 16;
      std::vector<float> h_pf(pfT * 9856);
      for (auto& v : h_pf) v = rng.uniform(-0.8f, 0.8f);
      xfer.upload(d_qkv_idx, h_pf.data(), h_pf.size() * 4);

      zero_states();
      cb.begin();
      q4_vk_qsa_prep(cb, ps, d_qkv_idx, d_qn, d_kn, d_iqn, d_ikn,
                     0, pfT, max_ctx, rope_theta, eps,
                     d_q, d_gate, d_iq, d_k_bf16, d_v_bf16, rotg4,
                     d_idx_kp_fp8, d_idx_kp_sc, d_idx_tail_k, d_idx_tail_pos0, d_idx_tail_len);
      q4_vk_qsa_attn(cb, ps, d_q, d_gate, d_k_bf16, d_v_bf16, rotg4,
                     {}, /*sparse_now=*/false, 0, pfT, max_ctx, d_pm, d_pl, d_po, d_out);
      cb.submit_and_wait();
      std::vector<float> pf_rotg4(pfT * 4096);
      xfer.download(d_out, pf_rotg4.data(), pf_rotg4.size() * 4);

      zero_states();
      cb.begin();
      q4_vk_qsa_prep(cb, ps, d_qkv_idx, d_qn, d_kn, d_iqn, d_ikn,
                     0, pfT, max_ctx, rope_theta, eps,
                     d_q, d_gate, d_iq, d_k_bf16, d_v_bf16, rotg4_off,
                     d_idx_kp_fp8, d_idx_kp_sc, d_idx_tail_k, d_idx_tail_pos0, d_idx_tail_len);
      q4_vk_qsa_attn(cb, ps, d_q, d_gate, d_k_bf16, d_v_bf16, rotg4_off,
                     {}, /*sparse_now=*/false, 0, pfT, max_ctx, d_pm, d_pl, d_po, d_out);
      cb.submit_and_wait();
      std::vector<float> pf_bf16(pfT * 4096);
      xfer.download(d_out, pf_bf16.data(), pf_bf16.size() * 4);

      // On pos 0..15 (Sink16 BF16), RotG4 differs from BF16 ONLY by BF16 rounding in FWHT-rotated space (~3e-3)!
      const double err_fwht_equiv = rel_l2(pf_rotg4, pf_bf16);
      require(err_fwht_equiv < 1e-2, "RotG4 vs BF16 Sink16 FWHT orthogonality relL2=" + std::to_string(err_fwht_equiv));

      std::printf("  PASS Test 5: rotg4_sparse=%.2e tiers=(sink=%d,ring=%d,rotg4=%d) fwht_vs_bf16=%.2e topk512+ties=bit-exact snap_restore=bit-exact\n",
                  err_rotg4_sparse, hit_sink, hit_ring, hit_rotg4, err_fwht_equiv);
    }
  }
}

}  // namespace

int main() {
  try {
    yskn_vk::rt::ContextOptions opt{};
    opt.validation = 0;  // validation layer optional on Pro; enabled if YSKN_VK_VALIDATION=1 or --validation
    auto ctx = yskn_vk::rt::Context::create(opt);
    yskn_vk::rt::PipelineSet ps(*ctx);
    yskn_vk::rt::Transfer xfer(*ctx, 16ull << 20);
    yskn_vk::rt::CommandBatch cb(*ctx, /*timestamps=*/false);

    std::printf("=== test_attn_gdn_hc (Module 2 G1 Verification) on '%s' ===\n",
                ctx->caps().device_name.c_str());

    test_hc_ops(*ctx, ps, xfer, cb);
    test_ple_gate_conv(*ctx, ps, xfer, cb);
    test_host_uma_ple(*ctx);
    test_gdn_ops(*ctx, ps, xfer, cb);
    test_qsa_ops(*ctx, ps, xfer, cb);

    require(ctx->validation_errors() == 0, "0 Vulkan validation errors");
    std::printf("ALL MODULE 2 G1 TESTS PASSED (%zu pipelines compiled, 0 validation errors)!\n", ps.size());
    return 0;
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "FAIL test_attn_gdn_hc: %s\n", ex.what());
    return 1;
  }
}
