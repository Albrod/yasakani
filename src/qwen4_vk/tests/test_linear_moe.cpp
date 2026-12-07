// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
//
// Module 1 (`vk-linear-moe`) Gate G1 Unit Tests + Real 18 GiB YQK4 Model Load & Layer-0 Smoke Test.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "q4_vk_linear.hpp"
#include "q4_vk_moe.hpp"
#include "q4_vk_types.hpp"
#include "q4_vk_weights.hpp"

namespace {

using namespace yskn_q4_vk;

struct XorShift32 {
  uint32_t s = 0x12345678u;
  explicit XorShift32(uint32_t seed) : s(seed ? seed : 1u) {}
  uint32_t next_u32() {
    uint32_t x = s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    s = x;
    return x;
  }
  float next_f32(float lo = -1.0f, float hi = 1.0f) {
    const double u = static_cast<double>(next_u32()) / 4294967296.0;
    return static_cast<float>(lo + u * (hi - lo));
  }
};

double rel_l2(const std::vector<float>& got, const std::vector<double>& ref) {
  if (got.size() != ref.size()) throw std::runtime_error("rel_l2 size mismatch");
  double num = 0.0, den = 0.0;
  for (size_t i = 0; i < got.size(); ++i) {
    if (!std::isfinite(got[i])) return 1e9;
    const double d = static_cast<double>(got[i]) - ref[i];
    num += d * d;
    den += ref[i] * ref[i];
  }
  return std::sqrt(num) / std::max(std::sqrt(den), 1e-12);
}

void require(bool cond, const std::string& msg) {
  if (!cond) throw std::runtime_error("ASSERT FAILED: " + msg);
}

// Pure-CPU exact FWHT-512 (matches `wfwht512` in `vk_common.glsl` / `lno_wfwht512`)
void cpu_fwht512(double* v) {
  for (int h = 1; h < 512; h <<= 1) {
    for (int i = 0; i < 512; i += 2 * h) {
      for (int j = 0; j < h; ++j) {
        const double a = v[i + j];
        const double b = v[i + j + h];
        v[i + j] = a + b;
        v[i + j + h] = a - b;
      }
    }
  }
}

void cpu_h512_quant(const float* x, const int8_t* sg_in, int T, int K,
                    std::vector<int8_t>& qx_out, std::vector<float>& al_out) {
  const int G = K / 512;
  qx_out.resize(static_cast<size_t>(T) * K);
  al_out.resize(static_cast<size_t>(T) * G);
  for (int t = 0; t < T; ++t) {
    for (int g = 0; g < G; ++g) {
      double v[512];
      for (int c = 0; c < 512; ++c) {
        v[c] = static_cast<double>(x[static_cast<size_t>(t) * K + g * 512 + c]) *
               static_cast<double>(sg_in[g * 512 + c]);
      }
      cpu_fwht512(v);
      float vf[512];
      float mx = 0.0f;
      for (int c = 0; c < 512; ++c) {
        vf[c] = q4_vk_f16_to_f32(q4_vk_f32_to_f16(static_cast<float>(v[c]) * kLnordK512));
        mx = std::max(mx, std::fabs(vf[c]));
      }
      const float al = mx / 127.0f;
      al_out[static_cast<size_t>(t) * G + g] = al;
      for (int c = 0; c < 512; ++c) {
        const float r = (al > 0.0f) ? (vf[c] / al) : 0.0f;
        int q = static_cast<int>(std::nearbyint(r));
        q = std::max(-127, std::min(127, q));
        qx_out[static_cast<size_t>(t) * K + g * 512 + c] = static_cast<int8_t>(q);
      }
    }
  }
}

// Pack row-major trellis stream `row_words[E, N, Kc/256, 4*K]` -> LNORD `lno` uint4 layout
// Exact CPU mirror of `q4_moe_lnord.cu::k_q4_lnord_pack_row`!
std::vector<uint32_t> cpu_pack_lnord_lno(const std::vector<uint32_t>& row_words, int E, int N, int Kc, int K) {
  const int NU = K / 2;
  const int G = Kc / 512;
  const int KS = Kc / 256;
  const int ntiles = N / 16;
  const int wps = 4 * K;
  const size_t e_lno_u4 = static_cast<size_t>(ntiles) * G * 2 * NU * 32;
  std::vector<uint32_t> lno(static_cast<size_t>(E) * e_lno_u4 * 4u, 0u);

  for (int e = 0; e < E; ++e) {
    const uint32_t* ew = row_words.data() + static_cast<size_t>(e) * N * KS * wps;
    for (int tile16 = 0; tile16 < ntiles; ++tile16) {
      for (int g = 0; g < G; ++g) {
        for (int blk = 0; blk < 2; ++blk) {
          const int ks = 2 * g + blk;
          for (int lane = 0; lane < 32; ++lane) {
            const int gi = lane >> 2;
            const int tig = lane & 3;
            std::vector<uint32_t> w(static_cast<size_t>(2 * K));
            for (int rr = 0; rr < 2; ++rr) {
              const int row = tile16 * 16 + gi + 8 * rr;
              const uint32_t* seqp = ew + (static_cast<size_t>(row) * KS + ks) * wps;
              for (int k = 0; k < K; ++k) {
                w[static_cast<size_t>(rr * K + k)] = seqp[K * tig + k];
              }
            }
            const size_t base_u4 = static_cast<size_t>(e) * e_lno_u4 +
                                   ((static_cast<size_t>(tile16) * G + g) * 2 + blk) * NU * 32 + lane;
            for (int u = 0; u < NU; ++u) {
              const size_t off = (base_u4 + static_cast<size_t>(32 * u)) * 4u;
              lno[off + 0] = w[static_cast<size_t>(4 * u + 0)];
              lno[off + 1] = w[static_cast<size_t>(4 * u + 1)];
              lno[off + 2] = w[static_cast<size_t>(4 * u + 2)];
              lno[off + 3] = w[static_cast<size_t>(4 * u + 3)];
            }
          }
        }
      }
    }
  }
  return lno;
}

// Decode one row-major trellis sequence (256 weights) using `lut8[4096]` (packed 2xi8) -> int8[256]
void cpu_decode_trellis_seq_i8(const uint32_t* seqp, int K, const uint16_t* lut8, int8_t out256[256]) {
  uint32_t st = 0u;
  const uint32_t kmask = (1u << K) - 1u;
  for (int j = 0; j < 128; ++j) {
    const int bit = j * K;
    const int wi = bit >> 5;
    const int sh = bit & 31;
    uint32_t sym = seqp[wi] >> sh;
    if (sh + K > 32) sym |= seqp[wi + 1] << (32 - sh);
    sym &= kmask;
    st = ((st >> K) | (sym << (12 - K))) & 0xFFFu;
    const uint16_t pair = lut8[st];
    out256[2 * j + 0] = static_cast<int8_t>(pair & 0xFFu);
    out256[2 * j + 1] = static_cast<int8_t>((pair >> 8) & 0xFFu);
  }
}

void cpu_decode_trellis_seq_f16(const uint32_t* seqp, int K, const uint16_t* lut_f16, float row_sc, float out256[256]) {
  uint32_t st = 0u;
  const uint32_t kmask = (1u << K) - 1u;
  for (int j = 0; j < 128; ++j) {
    const int bit = j * K;
    const int wi = bit >> 5;
    const int sh = bit & 31;
    uint32_t sym = seqp[wi] >> sh;
    if (sh + K > 32) sym |= seqp[wi + 1] << (32 - sh);
    sym &= kmask;
    st = ((st >> K) | (sym << (12 - K))) & 0xFFFu;
    out256[2 * j + 0] = q4_vk_f16_to_f32(lut_f16[st * 2 + 0]) * row_sc;
    out256[2 * j + 1] = q4_vk_f16_to_f32(lut_f16[st * 2 + 1]) * row_sc;
  }
}

// Helper to create a minimal Q4VkScratch for synthetic tests
Q4VkScratch make_test_scratch(yskn_vk::rt::Arena& dev, yskn_vk::rt::Arena& host, int max_T = 32) {
  Q4VkScratch sc{};
  sc.max_tokens = max_T;
  const size_t T = static_cast<size_t>(max_T);
  sc.q8_qx = dev.alloc(T * 4096u * sizeof(int32_t));
  sc.q8_xsc = dev.alloc(T * 512u * sizeof(float));
  sc.lnord_qx = dev.alloc(T * 4096u);
  sc.lnord_al = dev.alloc(T * 8u * sizeof(float));
  sc.sh_gu = dev.alloc(T * 2048u * sizeof(float));
  sc.sh_act = dev.alloc(T * 1024u * sizeof(float));
  sc.sh_out = dev.alloc(T * 2048u * sizeof(float));
  sc.moe_gcount = dev.alloc(16);
  sc.moe_gexp = dev.alloc(256u * sizeof(int32_t));
  sc.moe_goff = dev.alloc(257u * sizeof(int32_t));
  sc.moe_gpairs = dev.alloc(T * 8u * sizeof(int32_t));
  sc.moe_qx_in = dev.alloc(T * 2048u);
  sc.moe_alpha_in = dev.alloc(T * 4u * sizeof(float));
  sc.moe_gu_rot = dev.alloc(T * 8u * 1024u * sizeof(float));
  sc.moe_qx_act = dev.alloc(T * 8u * 512u);
  sc.moe_alpha_act = dev.alloc(T * 8u * sizeof(float));
  sc.moe_pair_out = dev.alloc(T * 8u * 2048u * sizeof(float));
  sc.arg_val = dev.alloc(8u * 1024u * sizeof(float));
  sc.arg_idx = dev.alloc(8u * 1024u * sizeof(int32_t));
  sc.suppress_bits = host.alloc(static_cast<size_t>(kSuppressWords) * sizeof(uint32_t));
  return sc;
}

// ---- Test 1: Embed Broadcast (BF16, Q8_32, LNORD_ROW K=4/6/8) + Vision Inject ----
void test_embed(yskn_vk::rt::Context& ctx, yskn_vk::rt::PipelineSet& ps, yskn_vk::rt::Transfer& xfer) {
  yskn_vk::rt::Arena dev(ctx, 16ull << 20, "t1_dev");
  yskn_vk::rt::CommandBatch cb(ctx);
  XorShift32 rng(101);

  const int V = 32, H = 512, T = 4;
  std::vector<int32_t> h_ids = {0, 7, 31, 999};  // 999 -> clamped to 0
  auto sl_ids = dev.alloc(h_ids.size() * sizeof(int32_t));
  xfer.upload(sl_ids, h_ids.data(), h_ids.size() * sizeof(int32_t));
  auto sl_H = dev.alloc(static_cast<size_t>(T) * 4 * H * sizeof(float));

  // 1a. BF16 embed
  {
    std::vector<uint16_t> w_bf16(static_cast<size_t>(V) * H);
    for (auto& u : w_bf16) u = q4_vk_f32_to_bf16(rng.next_f32(-2.0f, 2.0f));
    Q4VkWeight emb{};
    emb.dtype = yskn_q4::DT_BF16;
    emb.rows = V;
    emb.cols = H;
    emb.data = dev.alloc(w_bf16.size() * sizeof(uint16_t));
    xfer.upload(emb.data, w_bf16.data(), w_bf16.size() * sizeof(uint16_t));

    cb.begin();
    q4_vk_embed_broadcast(cb, ps, emb, sl_ids, sl_H, T);
    cb.barrier_compute_to_transfer();
    cb.submit_and_wait();

    std::vector<float> got(static_cast<size_t>(T) * 4 * H);
    xfer.download(sl_H, got.data(), got.size() * sizeof(float));
    for (int t = 0; t < T; ++t) {
      const int id = (h_ids[t] >= 0 && h_ids[t] < V) ? h_ids[t] : 0;
      for (int s = 0; s < 4; ++s) {
        for (int c = 0; c < H; ++c) {
          const float exp = q4_vk_bf16_to_f32(w_bf16[static_cast<size_t>(id) * H + c]);
          require(got[(static_cast<size_t>(t) * 4 + s) * H + c] == exp, "BF16 embed mismatch");
        }
      }
    }
  }

  // 1b. Q8_32 embed + vision inject
  {
    std::vector<int8_t> w_q(static_cast<size_t>(V) * H);
    std::vector<uint16_t> w_s(static_cast<size_t>(V) * (H / 32));
    for (auto& q : w_q) q = static_cast<int8_t>(static_cast<int>(rng.next_u32() % 255u) - 127);
    for (auto& s : w_s) s = q4_vk_f32_to_f16(rng.next_f32(0.01f, 0.25f));

    Q4VkWeight emb{};
    emb.dtype = yskn_q4::DT_Q8_32;
    emb.rows = V;
    emb.cols = H;
    emb.data = dev.alloc(w_q.size());
    emb.scale = dev.alloc(w_s.size() * sizeof(uint16_t));
    xfer.upload(emb.data, w_q.data(), w_q.size());
    xfer.upload(emb.scale, w_s.data(), w_s.size() * sizeof(uint16_t));

    std::vector<uint16_t> vis_bf16(static_cast<size_t>(2) * H);
    for (auto& u : vis_bf16) u = q4_vk_f32_to_bf16(rng.next_f32(-3.0f, 3.0f));
    std::vector<int32_t> vis_pos = {1, 3};
    auto sl_vis = dev.alloc(vis_bf16.size() * sizeof(uint16_t));
    auto sl_vpos = dev.alloc(vis_pos.size() * sizeof(int32_t));
    xfer.upload(sl_vis, vis_bf16.data(), vis_bf16.size() * sizeof(uint16_t));
    xfer.upload(sl_vpos, vis_pos.data(), vis_pos.size() * sizeof(int32_t));

    cb.begin();
    q4_vk_embed_broadcast(cb, ps, emb, sl_ids, sl_H, T);
    q4_vk_embed_inject_vision(cb, ps, sl_H, sl_vis, sl_vpos, 2, H);
    cb.barrier_compute_to_transfer();
    cb.submit_and_wait();

    std::vector<float> got(static_cast<size_t>(T) * 4 * H);
    xfer.download(sl_H, got.data(), got.size() * sizeof(float));
    for (int t = 0; t < T; ++t) {
      const int vis_k = (t == 1) ? 0 : ((t == 3) ? 1 : -1);
      const int id = (h_ids[t] >= 0 && h_ids[t] < V) ? h_ids[t] : 0;
      for (int s = 0; s < 4; ++s) {
        for (int c = 0; c < H; ++c) {
          const float exp = (vis_k >= 0)
                                ? q4_vk_bf16_to_f32(vis_bf16[static_cast<size_t>(vis_k) * H + c])
                                : (static_cast<float>(w_q[static_cast<size_t>(id) * H + c]) *
                                   q4_vk_f16_to_f32(w_s[static_cast<size_t>(id) * (H / 32) + (c >> 5)]));
          require(std::fabs(got[(static_cast<size_t>(t) * 4 + s) * H + c] - exp) < 1e-6f,
                  "Q8 embed / vision inject mismatch");
        }
      }
    }
  }

  // 1c. DT_LNORD_ROW embed for K = 4, 6, 8
  for (int K : {4, 6, 8}) {
    const int seqs = H / 256;
    const int wps = 4 * K;
    std::vector<uint32_t> row_words(static_cast<size_t>(V) * seqs * wps);
    for (auto& w : row_words) w = rng.next_u32();
    std::vector<uint16_t> sc_f16(V);
    for (auto& s : sc_f16) s = q4_vk_f32_to_f16(rng.next_f32(0.05f, 0.5f));
    std::vector<uint16_t> lut_f16(4096 * 2);
    for (auto& h : lut_f16) h = q4_vk_f32_to_f16(rng.next_f32(-1.5f, 1.5f));
    auto sg_in = q4_vk_mulberry32_signs(H, 0, 7u);

    Q4VkWeight emb{};
    emb.dtype = yskn_q4::DT_LNORD_ROW;
    emb.rows = V;
    emb.cols = H;
    emb.lnord_k = K;
    emb.data = dev.alloc(row_words.size() * sizeof(uint32_t));
    emb.scale = dev.alloc(sc_f16.size() * sizeof(uint16_t));
    emb.lut_f16 = dev.alloc(lut_f16.size() * sizeof(uint16_t));
    emb.sg_in = dev.alloc(sg_in.size());
    xfer.upload(emb.data, row_words.data(), row_words.size() * sizeof(uint32_t));
    xfer.upload(emb.scale, sc_f16.data(), sc_f16.size() * sizeof(uint16_t));
    xfer.upload(emb.lut_f16, lut_f16.data(), lut_f16.size() * sizeof(uint16_t));
    xfer.upload(emb.sg_in, sg_in.data(), sg_in.size());

    cb.begin();
    q4_vk_embed_broadcast(cb, ps, emb, sl_ids, sl_H, T);
    cb.barrier_compute_to_transfer();
    cb.submit_and_wait();

    std::vector<float> got(static_cast<size_t>(T) * 4 * H);
    xfer.download(sl_H, got.data(), got.size() * sizeof(float));

    std::vector<double> ref(static_cast<size_t>(T) * 4 * H, 0.0);
    for (int t = 0; t < T; ++t) {
      const int id = (h_ids[t] >= 0 && h_ids[t] < V) ? h_ids[t] : 0;
      const float rsc = q4_vk_f16_to_f32(sc_f16[id]);
      for (int g = 0; g < H / 512; ++g) {
        float tmp[512];
        cpu_decode_trellis_seq_f16(row_words.data() + (static_cast<size_t>(id) * seqs + 2 * g + 0) * wps,
                                   K, lut_f16.data(), rsc, tmp);
        cpu_decode_trellis_seq_f16(row_words.data() + (static_cast<size_t>(id) * seqs + 2 * g + 1) * wps,
                                   K, lut_f16.data(), rsc, tmp + 256);
        double vd[512];
        for (int c = 0; c < 512; ++c) vd[c] = tmp[c];
        cpu_fwht512(vd);
        for (int c = 0; c < 512; ++c) {
          const double val = vd[c] * static_cast<double>(kLnordK512) * static_cast<double>(sg_in[g * 512 + c]);
          for (int s = 0; s < 4; ++s) {
            ref[(static_cast<size_t>(t) * 4 + s) * H + g * 512 + c] = val;
          }
        }
      }
    }
    const double err = rel_l2(got, ref);
    require(err < 1e-5, "LNORD_ROW embed K=" + std::to_string(K) + " relL2=" + std::to_string(err));
  }
  std::printf("  [PASS] test_embed (BF16, Q8_32, vision_inject, LNORD_ROW K=4/6/8)\n");
}

// ---- Test 2: BF16 & Q8_32 Linear + quant_q8 (T=1, 8, 32; add=false/true) ----
void test_bf16_q8_linear(yskn_vk::rt::Context& ctx, yskn_vk::rt::PipelineSet& ps, yskn_vk::rt::Transfer& xfer) {
  yskn_vk::rt::Arena dev(ctx, 32ull << 20, "t2_dev");
  yskn_vk::rt::Arena host(ctx, 1ull << 20, "t2_host", yskn_vk::rt::MemKind::HostCoherent);
  auto sc = make_test_scratch(dev, host, 32);
  yskn_vk::rt::CommandBatch cb(ctx);
  XorShift32 rng(202);

  const int N = 132, K = 512;
  std::vector<uint16_t> w_bf16(static_cast<size_t>(N) * K);
  for (auto& u : w_bf16) u = q4_vk_f32_to_bf16(rng.next_f32(-0.5f, 0.5f));
  Q4VkWeight w_bf{};
  w_bf.dtype = yskn_q4::DT_BF16;
  w_bf.rows = N;
  w_bf.cols = K;
  w_bf.data = dev.alloc(w_bf16.size() * sizeof(uint16_t));
  xfer.upload(w_bf.data, w_bf16.data(), w_bf16.size() * sizeof(uint16_t));

  std::vector<int8_t> w_q(static_cast<size_t>(N) * K);
  std::vector<uint16_t> w_s(static_cast<size_t>(N) * (K / 32));
  for (auto& q : w_q) q = static_cast<int8_t>(static_cast<int>(rng.next_u32() % 255u) - 127);
  for (auto& s : w_s) s = q4_vk_f32_to_f16(rng.next_f32(0.005f, 0.05f));
  Q4VkWeight w_q8{};
  w_q8.dtype = yskn_q4::DT_Q8_32;
  w_q8.rows = N;
  w_q8.cols = K;
  w_q8.data = dev.alloc(w_q.size());
  w_q8.scale = dev.alloc(w_s.size() * sizeof(uint16_t));
  xfer.upload(w_q8.data, w_q.data(), w_q.size());
  xfer.upload(w_q8.scale, w_s.data(), w_s.size() * sizeof(uint16_t));

  for (int T : {1, 8, 32}) {
    std::vector<float> h_x(static_cast<size_t>(T) * K);
    std::vector<float> h_y0(static_cast<size_t>(T) * N);
    for (auto& v : h_x) v = rng.next_f32(-2.0f, 2.0f);
    for (auto& v : h_y0) v = rng.next_f32(-1.0f, 1.0f);
    auto sl_x = dev.alloc(h_x.size() * sizeof(float));
    auto sl_y = dev.alloc(h_y0.size() * sizeof(float));
    xfer.upload(sl_x, h_x.data(), h_x.size() * sizeof(float));

    // BF16 linear (add=false, then add=true)
    for (bool add : {false, true}) {
      xfer.upload(sl_y, h_y0.data(), h_y0.size() * sizeof(float));
      cb.begin();
      q4_vk_linear(cb, ps, w_bf, sl_x, sl_y, T, sc, add);
      cb.barrier_compute_to_transfer();
      cb.submit_and_wait();

      std::vector<float> got(h_y0.size());
      xfer.download(sl_y, got.data(), got.size() * sizeof(float));
      std::vector<double> ref(h_y0.size(), 0.0);
      for (int t = 0; t < T; ++t) {
        for (int n = 0; n < N; ++n) {
          double acc = add ? h_y0[static_cast<size_t>(t) * N + n] : 0.0;
          for (int k = 0; k < K; ++k) {
            acc += static_cast<double>(q4_vk_bf16_to_f32(w_bf16[static_cast<size_t>(n) * K + k])) *
                   static_cast<double>(h_x[static_cast<size_t>(t) * K + k]);
          }
          ref[static_cast<size_t>(t) * N + n] = acc;
        }
      }
      const double err = rel_l2(got, ref);
      require(err < 1e-5, "BF16 linear T=" + std::to_string(T) + " relL2=" + std::to_string(err));
    }

    // Q8_32 linear (matches CPU quantized-activation dot product to < 1e-5!)
    for (bool add : {false, true}) {
      xfer.upload(sl_y, h_y0.data(), h_y0.size() * sizeof(float));
      cb.begin();
      q4_vk_linear(cb, ps, w_q8, sl_x, sl_y, T, sc, add);
      cb.barrier_compute_to_transfer();
      cb.submit_and_wait();

      std::vector<float> got(h_y0.size());
      xfer.download(sl_y, got.data(), got.size() * sizeof(float));

      // Exact CPU Q8 activation quant + dot product
      std::vector<int8_t> qx_ref(h_x.size());
      std::vector<float> xsc_ref(static_cast<size_t>(T) * (K / 32));
      for (int t = 0; t < T; ++t) {
        for (int b = 0; b < K / 32; ++b) {
          float am = 0.0f;
          for (int i = 0; i < 32; ++i) am = std::max(am, std::fabs(h_x[static_cast<size_t>(t) * K + b * 32 + i]));
          const float scale = am / 127.0f;
          const float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
          xsc_ref[static_cast<size_t>(t) * (K / 32) + b] = scale;
          for (int i = 0; i < 32; ++i) {
            int q = static_cast<int>(std::nearbyint(h_x[static_cast<size_t>(t) * K + b * 32 + i] * inv));
            qx_ref[static_cast<size_t>(t) * K + b * 32 + i] = static_cast<int8_t>(std::max(-127, std::min(127, q)));
          }
        }
      }
      std::vector<double> ref(h_y0.size(), 0.0);
      for (int t = 0; t < T; ++t) {
        for (int n = 0; n < N; ++n) {
          double acc = add ? h_y0[static_cast<size_t>(t) * N + n] : 0.0;
          for (int b = 0; b < K / 32; ++b) {
            int dp = 0;
            for (int i = 0; i < 32; ++i) {
              dp += static_cast<int>(w_q[static_cast<size_t>(n) * K + b * 32 + i]) *
                    static_cast<int>(qx_ref[static_cast<size_t>(t) * K + b * 32 + i]);
            }
            const double wsc = q4_vk_f16_to_f32(w_s[static_cast<size_t>(n) * (K / 32) + b]);
            const double xsc = xsc_ref[static_cast<size_t>(t) * (K / 32) + b];
            acc += static_cast<double>(dp) * (wsc * xsc);
          }
          ref[static_cast<size_t>(t) * N + n] = acc;
        }
      }
      const double err = rel_l2(got, ref);
      require(err < 1e-5, "Q8_32 linear T=" + std::to_string(T) + " relL2=" + std::to_string(err));
    }
  }
  std::printf("  [PASS] test_bf16_q8_linear (BF16 & Q8_32, T=1/8/32, add=false/true)\n");
}

// ---- Test 3: Dense LNORD K=4/6/8 + H512 Quant & Inv-Rot ----
void test_dense_lnord(yskn_vk::rt::Context& ctx, yskn_vk::rt::PipelineSet& ps, yskn_vk::rt::Transfer& xfer) {
  yskn_vk::rt::Arena dev(ctx, 32ull << 20, "t3_dev");
  yskn_vk::rt::Arena host(ctx, 1ull << 20, "t3_host", yskn_vk::rt::MemKind::HostCoherent);
  auto sc = make_test_scratch(dev, host, 32);
  yskn_vk::rt::CommandBatch cb(ctx);
  XorShift32 rng(303);

  const int N = 512, Kc = 1024;
  auto sg_in = q4_vk_mulberry32_signs(Kc, 0, 7u);
  auto sg_out = q4_vk_mulberry32_signs(N, Kc, 7u);
  auto sl_sgin = dev.alloc(sg_in.size());
  auto sl_sgout = dev.alloc(sg_out.size());
  xfer.upload(sl_sgin, sg_in.data(), sg_in.size());
  xfer.upload(sl_sgout, sg_out.data(), sg_out.size());

  std::vector<uint16_t> lut8(4096);
  for (int i = 0; i < 4096; ++i) {
    const int8_t a = static_cast<int8_t>(static_cast<int>(rng.next_u32() % 201u) - 100);
    const int8_t b = static_cast<int8_t>(static_cast<int>(rng.next_u32() % 201u) - 100);
    lut8[i] = static_cast<uint16_t>((static_cast<uint16_t>(static_cast<uint8_t>(a))) |
                                    (static_cast<uint16_t>(static_cast<uint8_t>(b)) << 8));
  }
  auto sl_lut8 = dev.alloc(lut8.size() * sizeof(uint16_t));
  xfer.upload(sl_lut8, lut8.data(), lut8.size() * sizeof(uint16_t));

  for (int K : {4, 6, 8}) {
    const int KS = Kc / 256;
    const int wps = 4 * K;
    std::vector<uint32_t> row_words(static_cast<size_t>(N) * KS * wps);
    for (auto& w : row_words) w = rng.next_u32();
    auto lno = cpu_pack_lnord_lno(row_words, 1, N, Kc, K);

    std::vector<float> tau(N);
    for (auto& t : tau) t = rng.next_f32(0.001f, 0.02f);

    // Pre-decode full int8 weight matrix for CPU oracle
    std::vector<int8_t> W_i8(static_cast<size_t>(N) * Kc);
    for (int n = 0; n < N; ++n) {
      for (int ks = 0; ks < KS; ++ks) {
        cpu_decode_trellis_seq_i8(row_words.data() + (static_cast<size_t>(n) * KS + ks) * wps,
                                  K, lut8.data(), W_i8.data() + static_cast<size_t>(n) * Kc + ks * 256);
      }
    }

    Q4VkWeight w{};
    w.dtype = (K == 4) ? yskn_q4::DT_LNORD_K4 : ((K == 6) ? yskn_q4::DT_LNORD_K6 : yskn_q4::DT_LNORD_K8);
    w.rows = N;
    w.cols = Kc;
    w.lnord_k = K;
    w.data = dev.alloc(lno.size() * sizeof(uint32_t));
    w.scale = dev.alloc(tau.size() * sizeof(float));
    w.lut8 = sl_lut8;
    w.sg_in = sl_sgin;
    xfer.upload(w.data, lno.data(), lno.size() * sizeof(uint32_t));
    xfer.upload(w.scale, tau.data(), tau.size() * sizeof(float));

    for (bool with_rot_out : {false, true}) {
      w.sg_out = with_rot_out ? sl_sgout : VkBufSlice{};
      for (int T : {1, 7}) {
        std::vector<float> h_x(static_cast<size_t>(T) * Kc);
        for (auto& v : h_x) v = rng.next_f32(-1.5f, 1.5f);
        auto sl_x = dev.alloc(h_x.size() * sizeof(float));
        auto sl_y = dev.alloc(static_cast<size_t>(T) * N * sizeof(float));
        xfer.upload(sl_x, h_x.data(), h_x.size() * sizeof(float));

        cb.begin();
        q4_vk_linear(cb, ps, w, sl_x, sl_y, T, sc, /*add=*/false);
        cb.barrier_compute_to_transfer();
        cb.submit_and_wait();

        std::vector<float> got(static_cast<size_t>(T) * N);
        xfer.download(sl_y, got.data(), got.size() * sizeof(float));

        std::vector<int8_t> qx;
        std::vector<float> al;
        cpu_h512_quant(h_x.data(), sg_in.data(), T, Kc, qx, al);
        std::vector<double> ref(static_cast<size_t>(T) * N, 0.0);
        const int G = Kc / 512;
        for (int t = 0; t < T; ++t) {
          for (int n = 0; n < N; ++n) {
            double acc = 0.0;
            for (int g = 0; g < G; ++g) {
              int dp = 0;
              for (int c = 0; c < 512; ++c) {
                dp += static_cast<int>(W_i8[static_cast<size_t>(n) * Kc + g * 512 + c]) *
                      static_cast<int>(qx[static_cast<size_t>(t) * Kc + g * 512 + c]);
              }
              acc += static_cast<double>(al[static_cast<size_t>(t) * G + g]) * static_cast<double>(dp);
            }
            ref[static_cast<size_t>(t) * N + n] = acc * static_cast<double>(tau[n]);
          }
          if (with_rot_out) {
            double tmp[512];
            for (int c = 0; c < 512; ++c) tmp[c] = ref[static_cast<size_t>(t) * N + c];
            cpu_fwht512(tmp);
            for (int c = 0; c < 512; ++c) {
              ref[static_cast<size_t>(t) * N + c] = tmp[c] * static_cast<double>(kLnordK512) *
                                                    static_cast<double>(sg_out[c]);
            }
          }
        }
        const double err = rel_l2(got, ref);
        require(err < 1e-4, "Dense LNORD K=" + std::to_string(K) + " T=" + std::to_string(T) +
                                " rot_out=" + std::to_string(with_rot_out) + " relL2=" + std::to_string(err));
      }
    }
  }
  std::printf("  [PASS] test_dense_lnord (K=4/6/8, T=1/7, rot_out=false/true)\n");
}

// ---- Test 4: LM Head + Suppress Mask + Batched Argmax + QSA Concat ----
void test_head_suppress_argmax_concat(yskn_vk::rt::Context& ctx, yskn_vk::rt::PipelineSet& ps,
                                      yskn_vk::rt::Transfer& xfer) {
  yskn_vk::rt::Arena dev(ctx, 32ull << 20, "t4_dev");
  yskn_vk::rt::Arena host(ctx, 1ull << 20, "t4_host", yskn_vk::rt::MemKind::HostCoherent);
  auto sc = make_test_scratch(dev, host, 8);
  yskn_vk::rt::CommandBatch cb(ctx);
  XorShift32 rng(404);

  const int V = 10000, T = 8;
  std::vector<float> h_lg(static_cast<size_t>(T) * V);
  for (auto& v : h_lg) v = rng.next_f32(-10.0f, 10.0f);
  // Plant exact winners & ties & suppressed tokens
  h_lg[0 * V + 42] = 99.0f;
  h_lg[0 * V + 100] = 99.0f;  // tie -> 42 must win!
  h_lg[1 * V + 5000] = 100.0f;  // will be suppressed
  h_lg[1 * V + 7777] = 50.0f;   // next highest unsuppressed -> must win!
  for (int v = 0; v < V; ++v) h_lg[2 * V + v] = -50.0f - static_cast<float>(v % 10);
  h_lg[2 * V + 3333] = -20.0f;  // all-negative row -> 3333 must win!

  auto sl_lg = dev.alloc(h_lg.size() * sizeof(float));
  auto sl_out = host.alloc(static_cast<size_t>(T) * sizeof(int32_t));
  xfer.upload(sl_lg, h_lg.data(), h_lg.size() * sizeof(float));

  std::vector<uint32_t> sup_bits(kSuppressWords, 0u);
  sup_bits[5000u >> 5u] |= (1u << (5000u & 31u));
  std::memcpy(sc.suppress_bits.mapped(), sup_bits.data(), sup_bits.size() * sizeof(uint32_t));
  sc.suppress_bits.buffer->flush(sc.suppress_bits.offset, sc.suppress_bits.size);

  // Test inline suppress inside argmax_batch (without mutating logits)
  cb.begin();
  cb.barrier_host_to_compute();
  q4_vk_argmax_batch(cb, ps, sl_lg, sc.suppress_bits, /*suppress_active=*/true,
                     sc.arg_val, sc.arg_idx, sl_out, T, V);
  cb.barrier_compute_to_host();
  cb.submit_and_wait();

  std::vector<int32_t> got_toks(T);
  std::memcpy(got_toks.data(), sl_out.mapped(), static_cast<size_t>(T) * sizeof(int32_t));
  require(got_toks[0] == 42, "argmax tie-break lowest index failed");
  require(got_toks[1] == 7777, "argmax inline suppress failed (leaked 5000!)");
  require(got_toks[2] == 3333, "argmax all-negative row failed");

  // Also test in-place apply_suppress_mask -> verifies -INFINITY written
  cb.begin();
  q4_vk_apply_suppress_mask(cb, ps, sl_lg, sc.suppress_bits, T, V);
  cb.barrier_compute_to_transfer();
  cb.submit_and_wait();
  std::vector<float> lg_after(h_lg.size());
  xfer.download(sl_lg, lg_after.data(), lg_after.size() * sizeof(float));
  for (int t = 0; t < T; ++t) {
    require(std::isinf(lg_after[static_cast<size_t>(t) * V + 5000]) &&
                lg_after[static_cast<size_t>(t) * V + 5000] < 0.0f,
            "apply_suppress_mask did not write -INFINITY");
  }

  // Test qsa_concat_qkv_idx
  std::vector<float> h_qkv(static_cast<size_t>(T) * kQsaQkvDim);
  std::vector<float> h_idx(static_cast<size_t>(T) * kQsaIdxQkDim);
  for (size_t i = 0; i < h_qkv.size(); ++i) h_qkv[i] = static_cast<float>(i % 997);
  for (size_t i = 0; i < h_idx.size(); ++i) h_idx[i] = -static_cast<float>((i % 313) + 1);
  auto sl_qkv = dev.alloc(h_qkv.size() * sizeof(float));
  auto sl_idx = dev.alloc(h_idx.size() * sizeof(float));
  auto sl_uni = dev.alloc(static_cast<size_t>(T) * kQsaUnifiedDim * sizeof(float));
  xfer.upload(sl_qkv, h_qkv.data(), h_qkv.size() * sizeof(float));
  xfer.upload(sl_idx, h_idx.data(), h_idx.size() * sizeof(float));

  cb.begin();
  q4_vk_qsa_concat_qkv_idx(cb, ps, sl_qkv, sl_idx, sl_uni, T);
  cb.barrier_compute_to_transfer();
  cb.submit_and_wait();
  std::vector<float> got_uni(static_cast<size_t>(T) * kQsaUnifiedDim);
  xfer.download(sl_uni, got_uni.data(), got_uni.size() * sizeof(float));
  for (int t = 0; t < T; ++t) {
    for (int c = 0; c < kQsaQkvDim; ++c) {
      require(got_uni[static_cast<size_t>(t) * kQsaUnifiedDim + c] ==
                  h_qkv[static_cast<size_t>(t) * kQsaQkvDim + c],
              "qsa_concat qkv mismatch");
    }
    for (int c = 0; c < kQsaIdxQkDim; ++c) {
      require(got_uni[static_cast<size_t>(t) * kQsaUnifiedDim + kQsaQkvDim + c] ==
                  h_idx[static_cast<size_t>(t) * kQsaIdxQkDim + c],
              "qsa_concat idx mismatch");
    }
  }
  std::printf("  [PASS] test_head_suppress_argmax_concat (suppress 0 leaks, argmax ties, qsa_concat)\n");
}

// ---- Test 5: MoE Router Top-K + LNORD MoE (T=1, 8, 32; K=4/6/8 & asym) + Shared Expert ----
void test_moe_and_shared(yskn_vk::rt::Context& ctx, yskn_vk::rt::PipelineSet& ps, yskn_vk::rt::Transfer& xfer) {
  yskn_vk::rt::Arena dev(ctx, 64ull << 20, "t5_dev");
  yskn_vk::rt::Arena host(ctx, 1ull << 20, "t5_host", yskn_vk::rt::MemKind::HostCoherent);
  auto sc = make_test_scratch(dev, host, 32);
  yskn_vk::rt::CommandBatch cb(ctx);
  XorShift32 rng(505);

  // 5a. MoE Router Top-8 + sh_g
  {
    const int E = 256, K_top = 8, H = 2048, T = 8;
    std::vector<uint16_t> r_bf16(static_cast<size_t>(E) * H);
    for (auto& u : r_bf16) u = q4_vk_f32_to_bf16(rng.next_f32(-0.1f, 0.1f));
    std::vector<float> sh_gate(H);
    for (auto& v : sh_gate) v = rng.next_f32(-0.1f, 0.1f);
    std::vector<float> h_x(static_cast<size_t>(T) * H);
    for (auto& v : h_x) v = rng.next_f32(-1.0f, 1.0f);

    Q4VkWeight router{};
    router.dtype = yskn_q4::DT_BF16;
    router.rows = E;
    router.cols = H;
    router.data = dev.alloc(r_bf16.size() * sizeof(uint16_t));
    xfer.upload(router.data, r_bf16.data(), r_bf16.size() * sizeof(uint16_t));

    auto sl_x = dev.alloc(h_x.size() * sizeof(float));
    auto sl_shw = dev.alloc(sh_gate.size() * sizeof(float));
    auto sl_rlog = dev.alloc(static_cast<size_t>(T) * E * sizeof(float));
    auto sl_eid = dev.alloc(static_cast<size_t>(T) * K_top * sizeof(uint32_t));
    auto sl_ew = dev.alloc(static_cast<size_t>(T) * K_top * sizeof(float));
    auto sl_shg = dev.alloc(static_cast<size_t>(T) * sizeof(float));
    xfer.upload(sl_x, h_x.data(), h_x.size() * sizeof(float));
    xfer.upload(sl_shw, sh_gate.data(), sh_gate.size() * sizeof(float));

    cb.begin();
    q4_vk_moe_router_topk(cb, ps, router, sl_x, sl_shw, sl_rlog, sl_eid, sl_ew, sl_shg, T, E, K_top, H);
    cb.barrier_compute_to_transfer();
    cb.submit_and_wait();

    std::vector<uint32_t> got_eid(static_cast<size_t>(T) * K_top);
    std::vector<float> got_ew(static_cast<size_t>(T) * K_top);
    std::vector<float> got_shg(T);
    xfer.download(sl_eid, got_eid.data(), got_eid.size() * sizeof(uint32_t));
    xfer.download(sl_ew, got_ew.data(), got_ew.size() * sizeof(float));
    xfer.download(sl_shg, got_shg.data(), got_shg.size() * sizeof(float));

    for (int t = 0; t < T; ++t) {
      std::vector<double> lg(E, 0.0);
      double mx = -1e300;
      for (int e = 0; e < E; ++e) {
        double acc = 0.0;
        for (int c = 0; c < H; ++c) {
          acc += static_cast<double>(q4_vk_bf16_to_f32(r_bf16[static_cast<size_t>(e) * H + c])) *
                 static_cast<double>(h_x[static_cast<size_t>(t) * H + c]);
        }
        lg[e] = acc;
        mx = std::max(mx, acc);
      }
      std::vector<double> p(E);
      double sm = 0.0;
      for (int e = 0; e < E; ++e) { p[e] = std::exp(lg[e] - mx); sm += p[e]; }
      for (int e = 0; e < E; ++e) p[e] /= sm;
      std::vector<int> idx(E);
      std::iota(idx.begin(), idx.end(), 0);
      std::partial_sort(idx.begin(), idx.begin() + K_top, idx.end(), [&](int a, int b) {
        return (p[a] != p[b]) ? (p[a] > p[b]) : (a < b);
      });
      double wsum = 0.0;
      for (int k = 0; k < K_top; ++k) wsum += p[idx[k]];
      for (int k = 0; k < K_top; ++k) {
        require(got_eid[t * K_top + k] == static_cast<uint32_t>(idx[k]), "router top-8 eid mismatch");
        require(std::fabs(static_cast<double>(got_ew[t * K_top + k]) - p[idx[k]] / wsum) < 1e-5,
                "router top-8 ew mismatch");
      }
      double sh_dot = 0.0;
      for (int c = 0; c < H; ++c) sh_dot += static_cast<double>(h_x[static_cast<size_t>(t) * H + c]) * sh_gate[c];
      const double sh_ref = 1.0 / (1.0 + std::exp(-sh_dot));
      require(std::fabs(static_cast<double>(got_shg[t]) - sh_ref) < 1e-5, "router sh_g mismatch");
    }
  }

  // 5b. Full LNORD MoE Forward (E=16 small synthetic pool, H=1024, I=512, K_top=8)
  // Tests K=8, K=6, K=4, AND asymmetric K_w13=6 / K_w2=8 across T=1, T=8, T=32!
  {
    const int E = 16, H = 1024, I = 512, K_top = 8;
    std::vector<uint16_t> lut8(4096);
    for (int i = 0; i < 4096; ++i) {
      const int8_t a = static_cast<int8_t>(static_cast<int>(rng.next_u32() % 121u) - 60);
      const int8_t b = static_cast<int8_t>(static_cast<int>(rng.next_u32() % 121u) - 60);
      lut8[i] = static_cast<uint16_t>(static_cast<uint8_t>(a) | (static_cast<uint16_t>(static_cast<uint8_t>(b)) << 8));
    }
    auto sl_lut8 = dev.alloc(lut8.size() * sizeof(uint16_t));
    xfer.upload(sl_lut8, lut8.data(), lut8.size() * sizeof(uint16_t));

    auto sg_in_w13 = q4_vk_mulberry32_signs(H, 0, 7u);
    auto sg_out_g = q4_vk_mulberry32_signs(I, H, 7u);
    auto sg_out_u = q4_vk_mulberry32_signs(I, H + I, 7u);
    auto sg_in_w2 = q4_vk_mulberry32_signs(I, 0, 7u);
    auto sg_out_w2 = q4_vk_mulberry32_signs(H, I, 7u);

    auto up_sg = [&](const std::vector<int8_t>& v) {
      auto sl = dev.alloc(v.size());
      xfer.upload(sl, v.data(), v.size());
      return sl;
    };
    const VkBufSlice sl_sg_in_w13 = up_sg(sg_in_w13);
    const VkBufSlice sl_sg_out_g = up_sg(sg_out_g);
    const VkBufSlice sl_sg_out_u = up_sg(sg_out_u);
    const VkBufSlice sl_sg_in_w2 = up_sg(sg_in_w2);
    const VkBufSlice sl_sg_out_w2 = up_sg(sg_out_w2);

    const std::array<std::pair<int, int>, 4> k_pairs = {{{8, 8}, {6, 6}, {4, 4}, {6, 8}}};
    for (auto [k13, k2] : k_pairs) {
      yskn_vk::rt::Arena kdev(ctx, 64ull << 20, "t5_moe_k");
      const int ks13 = H / 256, wps13 = 4 * k13;
      const int ks2 = I / 256, wps2 = 4 * k2;
      std::vector<uint32_t> rw13(static_cast<size_t>(E) * (2 * I) * ks13 * wps13);
      std::vector<uint32_t> rw2(static_cast<size_t>(E) * H * ks2 * wps2);
      for (auto& w : rw13) w = rng.next_u32();
      for (auto& w : rw2) w = rng.next_u32();
      auto lno13 = cpu_pack_lnord_lno(rw13, E, 2 * I, H, k13);
      auto lno2 = cpu_pack_lnord_lno(rw2, E, H, I, k2);
      std::vector<float> tau13(static_cast<size_t>(E) * 2 * I);
      std::vector<float> tau2(static_cast<size_t>(E) * H);
      for (auto& v : tau13) v = rng.next_f32(0.0005f, 0.005f);
      for (auto& v : tau2) v = rng.next_f32(0.0005f, 0.005f);

      std::vector<int8_t> W13_i8(static_cast<size_t>(E) * (2 * I) * H);
      std::vector<int8_t> W2_i8(static_cast<size_t>(E) * H * I);
      for (int e = 0; e < E; ++e) {
        for (int n = 0; n < 2 * I; ++n) {
          for (int ks = 0; ks < ks13; ++ks) {
            cpu_decode_trellis_seq_i8(
                rw13.data() + ((static_cast<size_t>(e) * (2 * I) + n) * ks13 + ks) * wps13,
                k13, lut8.data(), W13_i8.data() + (static_cast<size_t>(e) * (2 * I) + n) * H + ks * 256);
          }
        }
        for (int n = 0; n < H; ++n) {
          for (int ks = 0; ks < ks2; ++ks) {
            cpu_decode_trellis_seq_i8(
                rw2.data() + ((static_cast<size_t>(e) * H + n) * ks2 + ks) * wps2,
                k2, lut8.data(), W2_i8.data() + (static_cast<size_t>(e) * H + n) * I + ks * 256);
          }
        }
      }

      Q4VkMoeLnordWeights W{};
      W.K = k13;
      W.K_w13 = k13;
      W.K_w2 = k2;
      W.E = E;
      W.H = H;
      W.I = I;
      W.w13_lno = kdev.alloc(lno13.size() * sizeof(uint32_t));
      W.w13_lut8 = sl_lut8;
      W.w13_tau = kdev.alloc(tau13.size() * sizeof(float));
      W.w2_lno = kdev.alloc(lno2.size() * sizeof(uint32_t));
      W.w2_lut8 = sl_lut8;
      W.w2_tau = kdev.alloc(tau2.size() * sizeof(float));
      W.sg_in_w13 = sl_sg_in_w13;
      W.sg_out_g = sl_sg_out_g;
      W.sg_out_u = sl_sg_out_u;
      W.sg_in_w2 = sl_sg_in_w2;
      W.sg_out_w2 = sl_sg_out_w2;
      xfer.upload(W.w13_lno, lno13.data(), lno13.size() * sizeof(uint32_t));
      xfer.upload(W.w13_tau, tau13.data(), tau13.size() * sizeof(float));
      xfer.upload(W.w2_lno, lno2.data(), lno2.size() * sizeof(uint32_t));
      xfer.upload(W.w2_tau, tau2.data(), tau2.size() * sizeof(float));

      for (int T : {1, 8, 32}) {
        std::vector<float> h_x(static_cast<size_t>(T) * H);
        for (auto& v : h_x) v = rng.next_f32(-1.0f, 1.0f);
        std::vector<uint32_t> h_eid(static_cast<size_t>(T) * K_top);
        std::vector<float> h_ew(static_cast<size_t>(T) * K_top);
        for (int t = 0; t < T; ++t) {
          float wsum = 0.0f;
          for (int k = 0; k < K_top; ++k) {
            h_eid[t * K_top + k] = static_cast<uint32_t>((t * 3 + k * 2) % E);
            h_ew[t * K_top + k] = rng.next_f32(0.05f, 0.3f);
            wsum += h_ew[t * K_top + k];
          }
          for (int k = 0; k < K_top; ++k) h_ew[t * K_top + k] /= wsum;
        }

        auto sl_x = kdev.alloc(h_x.size() * sizeof(float));
        auto sl_eid = kdev.alloc(h_eid.size() * sizeof(uint32_t));
        auto sl_ew = kdev.alloc(h_ew.size() * sizeof(float));
        auto sl_out = kdev.alloc(static_cast<size_t>(T) * H * sizeof(float));
        xfer.upload(sl_x, h_x.data(), h_x.size() * sizeof(float));
        xfer.upload(sl_eid, h_eid.data(), h_eid.size() * sizeof(uint32_t));
        xfer.upload(sl_ew, h_ew.data(), h_ew.size() * sizeof(float));

        cb.begin();
        q4_vk_moe_lnord_forward(cb, ps, sl_x, sl_eid, sl_ew, W, sl_out, T, K_top, sc);
        cb.barrier_compute_to_transfer();
        cb.submit_and_wait();

        std::vector<float> got(static_cast<size_t>(T) * H);
        xfer.download(sl_out, got.data(), got.size() * sizeof(float));

        std::vector<float> got_gu(static_cast<size_t>(T) * K_top * 2 * I);
        xfer.download(sc.moe_gu_rot, got_gu.data(), got_gu.size() * sizeof(float));
        std::vector<int8_t> got_qact(static_cast<size_t>(T) * K_top * I);
        xfer.download(sc.moe_qx_act, got_qact.data(), got_qact.size());
        std::vector<float> got_alact(static_cast<size_t>(T) * K_top);
        xfer.download(sc.moe_alpha_act, got_alact.data(), got_alact.size() * sizeof(float));

        // Exact CPU FP64 reference matching LNORD pipeline (verifying EVERY stage:
        // W13 gu_rot < 1e-5, SwiGLU+H512 qx_act <= 1 boundary tie, W2+combine < 1e-5, end-to-end < 2.5e-4)
        std::vector<int8_t> qx_in;
        std::vector<float> al_in;
        cpu_h512_quant(h_x.data(), sg_in_w13.data(), T, H, qx_in, al_in);

        std::vector<double> ref(static_cast<size_t>(T) * H, 0.0);
        std::vector<double> ref_from_gpu_q(static_cast<size_t>(T) * H, 0.0);
        double gu_num = 0.0, gu_den = 0.0;
        double al_num = 0.0, al_den = 0.0;
        int qact_diff_cnt = 0;
        int qact_max_diff = 0;
        const int G13 = H / 512;
        for (int t = 0; t < T; ++t) {
          std::vector<double> sum_rot(H, 0.0);
          std::vector<double> sum_rot_gq(H, 0.0);
          for (int k = 0; k < K_top; ++k) {
            const int pair = t * K_top + k;
            const int e = static_cast<int>(h_eid[pair]);
            const double ew_k = h_ew[pair];
            double g_vec[512], u_vec[512];
            for (int n = 0; n < 2 * I; ++n) {
              double acc = 0.0;
              for (int g = 0; g < G13; ++g) {
                int dp = 0;
                for (int c = 0; c < 512; ++c) {
                  dp += static_cast<int>(W13_i8[(static_cast<size_t>(e) * (2 * I) + n) * H + g * 512 + c]) *
                        static_cast<int>(qx_in[static_cast<size_t>(t) * H + g * 512 + c]);
                }
                acc += static_cast<double>(al_in[static_cast<size_t>(t) * G13 + g]) * dp;
              }
              const double val = acc * tau13[static_cast<size_t>(e) * (2 * I) + n];
              const double gd = static_cast<double>(got_gu[static_cast<size_t>(pair) * (2 * I) + n]) - val;
              gu_num += gd * gd;
              gu_den += val * val;
              if (n < I) g_vec[n] = val;
              else u_vec[n - I] = val;
            }
            cpu_fwht512(g_vec);
            cpu_fwht512(u_vec);
            float act_f[512];
            for (int c = 0; c < 512; ++c) {
              const double gv = g_vec[c] * kLnordK512 * sg_out_g[c];
              const double uv = u_vec[c] * kLnordK512 * sg_out_u[c];
              act_f[c] = static_cast<float>((gv / (1.0 + std::exp(-gv))) * uv);
            }
            std::vector<int8_t> qx_act;
            std::vector<float> al_act;
            cpu_h512_quant(act_f, sg_in_w2.data(), 1, I, qx_act, al_act);
            const double ad = static_cast<double>(got_alact[pair]) - static_cast<double>(al_act[0]);
            al_num += ad * ad;
            al_den += static_cast<double>(al_act[0]) * static_cast<double>(al_act[0]);
            for (int c = 0; c < I; ++c) {
              const int qd = std::abs(static_cast<int>(got_qact[static_cast<size_t>(pair) * I + c]) -
                                      static_cast<int>(qx_act[c]));
              if (qd > 0) {
                qact_diff_cnt++;
                qact_max_diff = std::max(qact_max_diff, qd);
              }
            }

            for (int n = 0; n < H; ++n) {
              int dp = 0, dp_gq = 0;
              for (int c = 0; c < I; ++c) {
                const int w = static_cast<int>(W2_i8[(static_cast<size_t>(e) * H + n) * I + c]);
                dp += w * static_cast<int>(qx_act[c]);
                dp_gq += w * static_cast<int>(got_qact[static_cast<size_t>(pair) * I + c]);
              }
              const double t2 = tau2[static_cast<size_t>(e) * H + n] * ew_k;
              sum_rot[n] += static_cast<double>(al_act[0]) * dp * t2;
              sum_rot_gq[n] += static_cast<double>(got_alact[pair]) * dp_gq * t2;
            }
          }
          for (int g = 0; g < H / 512; ++g) {
            double blk[512], blk_gq[512];
            for (int c = 0; c < 512; ++c) {
              blk[c] = sum_rot[g * 512 + c];
              blk_gq[c] = sum_rot_gq[g * 512 + c];
            }
            cpu_fwht512(blk);
            cpu_fwht512(blk_gq);
            for (int c = 0; c < 512; ++c) {
              const double s = static_cast<double>(kLnordK512) * static_cast<double>(sg_out_w2[g * 512 + c]);
              ref[static_cast<size_t>(t) * H + g * 512 + c] = blk[c] * s;
              ref_from_gpu_q[static_cast<size_t>(t) * H + g * 512 + c] = blk_gq[c] * s;
            }
          }
        }
        const double err_gu = std::sqrt(gu_num) / std::max(std::sqrt(gu_den), 1e-12);
        const double err_al = std::sqrt(al_num) / std::max(std::sqrt(al_den), 1e-12);
        const double err_w2 = rel_l2(got, ref_from_gpu_q);
        const double err = rel_l2(got, ref);
        const std::string tag = "MoE LNORD K=(" + std::to_string(k13) + "," + std::to_string(k2) +
                                ") T=" + std::to_string(T);
        require(err_gu < 1e-5, tag + " W13 gu_rot relL2=" + std::to_string(err_gu));
        require(err_al < 1e-5, tag + " alpha_act relL2=" + std::to_string(err_al));
        require(qact_max_diff <= 1 && qact_diff_cnt <= std::max(2, (T * K_top * I) / 4096),
                tag + " qx_act diff_cnt=" + std::to_string(qact_diff_cnt) + " max=" + std::to_string(qact_max_diff));
        require(err_w2 < 1e-5, tag + " W2+combine relL2=" + std::to_string(err_w2));
        require(err < 2.5e-4, tag + " end2end relL2=" + std::to_string(err));
      }
    }
  }

  // 5c. Shared Expert Add (contiguous_gu = true & false, BF16 & Q8_32)
  {
    const int H = 512, I = 256, T = 8;
    std::vector<uint16_t> gu_bf(static_cast<size_t>(2 * I) * H);
    std::vector<uint16_t> dn_bf(static_cast<size_t>(H) * I);
    for (auto& u : gu_bf) u = q4_vk_f32_to_bf16(rng.next_f32(-0.2f, 0.2f));
    for (auto& u : dn_bf) u = q4_vk_f32_to_bf16(rng.next_f32(-0.2f, 0.2f));

    Q4VkWeight w_gu{}, w_dn{};
    w_gu.dtype = yskn_q4::DT_BF16; w_gu.rows = 2 * I; w_gu.cols = H;
    w_gu.data = dev.alloc(gu_bf.size() * sizeof(uint16_t));
    xfer.upload(w_gu.data, gu_bf.data(), gu_bf.size() * sizeof(uint16_t));

    w_dn.dtype = yskn_q4::DT_BF16; w_dn.rows = H; w_dn.cols = I;
    w_dn.data = dev.alloc(dn_bf.size() * sizeof(uint16_t));
    xfer.upload(w_dn.data, dn_bf.data(), dn_bf.size() * sizeof(uint16_t));

    std::vector<float> h_x(static_cast<size_t>(T) * H);
    std::vector<float> h_shg(T);
    std::vector<float> h_moe0(static_cast<size_t>(T) * H);
    for (auto& v : h_x) v = rng.next_f32(-1.0f, 1.0f);
    for (auto& v : h_shg) v = rng.next_f32(0.1f, 0.9f);
    for (auto& v : h_moe0) v = rng.next_f32(-1.0f, 1.0f);

    auto sl_x = dev.alloc(h_x.size() * sizeof(float));
    auto sl_shg = dev.alloc(h_shg.size() * sizeof(float));
    auto sl_moe = dev.alloc(h_moe0.size() * sizeof(float));
    xfer.upload(sl_x, h_x.data(), h_x.size() * sizeof(float));
    xfer.upload(sl_shg, h_shg.data(), h_shg.size() * sizeof(float));

    for (bool contig : {false, true}) {
      xfer.upload(sl_moe, h_moe0.data(), h_moe0.size() * sizeof(float));
      cb.begin();
      q4_vk_shared_expert_add(cb, ps, w_gu, w_dn, contig, sl_x, sl_shg, sl_moe, T, sc);
      cb.barrier_compute_to_transfer();
      cb.submit_and_wait();

      std::vector<float> got(h_moe0.size());
      xfer.download(sl_moe, got.data(), got.size() * sizeof(float));
      std::vector<double> ref(h_moe0.size(), 0.0);
      for (int t = 0; t < T; ++t) {
        std::vector<double> gu(2 * I, 0.0);
        for (int n = 0; n < 2 * I; ++n) {
          for (int c = 0; c < H; ++c) {
            gu[n] += static_cast<double>(q4_vk_bf16_to_f32(gu_bf[static_cast<size_t>(n) * H + c])) *
                     h_x[static_cast<size_t>(t) * H + c];
          }
        }
        std::vector<double> act(I, 0.0);
        for (int j = 0; j < I; ++j) {
          const double g = contig ? gu[j] : gu[2 * j];
          const double u = contig ? gu[I + j] : gu[2 * j + 1];
          act[j] = (g / (1.0 + std::exp(-g))) * u;
        }
        for (int n = 0; n < H; ++n) {
          double acc = 0.0;
          for (int j = 0; j < I; ++j) {
            acc += static_cast<double>(q4_vk_bf16_to_f32(dn_bf[static_cast<size_t>(n) * I + j])) * act[j];
          }
          ref[static_cast<size_t>(t) * H + n] = h_moe0[static_cast<size_t>(t) * H + n] + h_shg[t] * acc;
        }
      }
      const double err = rel_l2(got, ref);
      require(err < 1e-5, "shared_expert_add contig=" + std::to_string(contig) + " relL2=" + std::to_string(err));
    }
  }
  std::printf("  [PASS] test_moe_and_shared (router top-8, LNORD MoE K=8/6/4/asym T=1/8/32, shared_expert)\n");
}

// ---- Test 6: Real 18 GiB Qwen4 YQK4 Load & Layer-0 End-to-End Dispatch Smoke Test ----
void test_real_model_load(yskn_vk::rt::Context& ctx, yskn_vk::rt::PipelineSet& ps,
                          yskn_vk::rt::Transfer& xfer, const std::string& model_path) {
  if (model_path.empty()) {
    std::printf("  [SKIP] real model test skipped (YASAKANI_TEST_MODEL_DIR unset and --model not passed)\n");
    return;
  }
  if (!std::filesystem::exists(model_path)) {
    std::printf("  [SKIP] real model file not found at %s\n", model_path.c_str());
    return;
  }

  const auto t0 = std::chrono::steady_clock::now();
  Q4VkModelWeights m{};
  q4_vk_load_model(ctx, xfer, model_path, /*max_ctx=*/131072, /*use_rotg4=*/true,
                   /*extra_loop_passes=*/0, 0, 0, m);
  const double load_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

  const uint64_t total_vk = ctx.allocated_device_bytes();
  const double total_gib = static_cast<double>(total_vk) / (1024.0 * 1024.0 * 1024.0);
  const double wt_gib = static_cast<double>(m.weight_arena->alloc_bytes()) / (1024.0 * 1024.0 * 1024.0);
  const double st_gib = static_cast<double>(m.state_arena->alloc_bytes()) / (1024.0 * 1024.0 * 1024.0);
  const double sc_gib = static_cast<double>(m.scratch_arena->alloc_bytes()) / (1024.0 * 1024.0 * 1024.0);

  std::printf(
      "  [INFO] Loaded %s in %.2fs: L=%d (GDN=%d, QSA=%d) V=%d H=%d max_ctx=131072 RotG4\n"
      "         Vulkan alloc_bytes = %.2f GiB (weights=%.2f GiB [%zu pages], states=%.2f GiB [%zu pages], "
      "scratch=%.2f GiB [%zu pages], host_coherent=%.2f MiB)\n",
      model_path.c_str(), load_sec, m.cfg.L, m.cfg.n_gdn_base, m.cfg.n_qsa_base, m.cfg.V, m.cfg.H,
      total_gib, wt_gib, m.weight_arena->pages(), st_gib, m.state_arena->pages(),
      sc_gib, m.scratch_arena->pages(),
      static_cast<double>(m.host_arena->alloc_bytes()) / (1024.0 * 1024.0));

  require(m.cfg.L == 40 && m.cfg.n_gdn_base == 30 && m.cfg.n_qsa_base == 10, "real model geometry");
  require(m.cfg.V == 248320 && m.cfg.H == 2048, "real model V/H");
  require(m.scratch.ple_emb.mapped() != nullptr, "HostCoherent ple_emb mapped pointer valid");
  require(total_gib < 21.0, "total Vulkan VRAM at 128K RotG4 must be < 21 GiB");

  yskn_vk::rt::CommandBatch cb(ctx, /*timestamps=*/true);
  cb.begin();
  q4_vk_reset_model_states(cb, m);

  // Feed token 785 ("The") into real embed -> RMS-normalize to unit scale (realistic pre-MoE norm)
  // -> L0 router + L0 LNORD MoE + L0 shared expert, and cross-check EVERY piece against raw YQK4 file on CPU!
  int32_t tok0 = 785;
  std::memcpy(m.scratch.ids.mapped(), &tok0, sizeof(int32_t));
  m.scratch.ids.buffer->flush(m.scratch.ids.offset, sizeof(int32_t));
  cb.barrier_host_to_compute();
  q4_vk_embed_broadcast(cb, ps, m.embed, m.scratch.ids, m.scratch.H, /*T=*/1);
  cb.barrier_compute_to_transfer();
  cb.submit_and_wait();

  std::vector<float> emb_x(kH);
  xfer.download(m.scratch.H.sub(0, kH * sizeof(float)), emb_x.data(), kH * sizeof(float));
  double emb_ss = 0.0;
  for (float v : emb_x) { require(std::isfinite(v), "real embed non-finite"); emb_ss += double(v) * v; }
  const double emb_rms = std::sqrt(emb_ss / kH);
  require(emb_rms > 1e-4, "real embed[785] RMS unexpectedly near zero");

  // Unit-RMS input matching real Layer-0 post-RMSNorm MoE input distribution
  std::vector<float> x_in(kH);
  for (int i = 0; i < kH; ++i) x_in[i] = static_cast<float>(double(emb_x[i]) / emb_rms);
  xfer.upload(m.scratch.x.sub(0, kH * sizeof(float)), x_in.data(), kH * sizeof(float));

  const auto& L0 = m.layers[0];
  cb.begin();
  q4_vk_moe_router_topk(cb, ps, L0.moe_router, m.scratch.x, L0.sh_gate,
                        m.scratch.rlog, m.scratch.eid, m.scratch.ew, m.scratch.sh_g,
                        /*T=*/1, kMoeE, kMoeTopK, kH);
  q4_vk_moe_lnord_forward(cb, ps, m.scratch.x, m.scratch.eid, m.scratch.ew,
                          L0.moe_lnord, m.scratch.y, /*T=*/1, kMoeTopK, m.scratch);
  cb.barrier_compute_to_transfer();
  cb.submit_and_wait();

  std::vector<float> moe_only_y(kH);
  xfer.download(m.scratch.y.sub(0, kH * sizeof(float)), moe_only_y.data(), kH * sizeof(float));

  cb.begin();
  q4_vk_shared_expert_add(cb, ps, L0.sh_gu, L0.sh_down, L0.sh_gu_contiguous,
                          m.scratch.x, m.scratch.sh_g, m.scratch.y, /*T=*/1, m.scratch);
  cb.barrier_compute_to_transfer();
  cb.submit_and_wait();

  std::vector<float> moe_y(kH);
  std::array<uint32_t, 8> eid{};
  std::array<float, 8> ew{};
  float sh_g = 0.0f;
  xfer.download(m.scratch.y.sub(0, kH * sizeof(float)), moe_y.data(), kH * sizeof(float));
  xfer.download(m.scratch.eid.sub(0, 8 * sizeof(uint32_t)), eid.data(), 8 * sizeof(uint32_t));
  xfer.download(m.scratch.ew.sub(0, 8 * sizeof(float)), ew.data(), 8 * sizeof(float));
  xfer.download(m.scratch.sh_g.sub(0, sizeof(float)), &sh_g, sizeof(float));

  double moe_ss = 0.0, ew_sum = 0.0;
  for (float v : moe_y) { require(std::isfinite(v), "real L0 MoE output non-finite"); moe_ss += double(v) * v; }
  for (int k = 0; k < 8; ++k) {
    require(eid[k] < 256u, "real L0 eid out of range");
    require(std::isfinite(ew[k]) && ew[k] > 0.0f, "real L0 ew invalid");
    ew_sum += ew[k];
    for (int j = 0; j < k; ++j) require(eid[k] != eid[j], "duplicate eid in top-8");
  }
  require(std::fabs(ew_sum - 1.0) < 1e-4, "real L0 ew sum != 1.0");
  require(std::isfinite(sh_g) && sh_g > 0.0f && sh_g < 1.0f, "real L0 sh_g out of (0,1)");

  const double moe_rms = std::sqrt(moe_ss / kH);
  require(moe_rms > 1e-2, "real L0 unit-RMS MoE output RMS unexpectedly small");

  // Direct raw-YQK4 CPU oracle cross-check on embed[785], L0.moe.router, L0.sh.gate,
  // L0.moe.{w13,w2}.lno (all 8 selected K=8 experts!), and L0.sh.{gu,down}.q!
  double real_embed_err = 0.0, real_moe_sh_err = 0.0;
  {
    yskn_q4::Yqk4Container c;
    c.open(model_path);

    // 1. embed[785] Q8_32 dequant oracle
    const auto* eq = reinterpret_cast<const int8_t*>(c.ptr("embed.q")) + static_cast<size_t>(tok0) * kH;
    const auto* es = reinterpret_cast<const uint16_t*>(c.ptr("embed.s")) + static_cast<size_t>(tok0) * (kH / 32);
    std::vector<double> emb_ref(kH);
    for (int i = 0; i < kH; ++i) {
      emb_ref[i] = static_cast<double>(eq[i]) * static_cast<double>(q4_vk_f16_to_f32(es[i / 32]));
    }
    real_embed_err = rel_l2(emb_x, emb_ref);
    require(real_embed_err < 1e-6, "real embed[785] mismatch vs YQK4 CPU oracle: " + std::to_string(real_embed_err));

    // 2. L0.moe.router + L0.sh.gate oracle
    const auto* r_bf16 = reinterpret_cast<const uint16_t*>(c.ptr("L0.moe.router"));
    const auto* sh_w = reinterpret_cast<const float*>(c.ptr("L0.sh.gate"));
    std::vector<double> lg(256, 0.0);
    double mx = -1e300;
    for (int e = 0; e < 256; ++e) {
      double acc = 0.0;
      for (int i = 0; i < kH; ++i) acc += static_cast<double>(q4_vk_bf16_to_f32(r_bf16[e * kH + i])) * x_in[i];
      lg[e] = acc;
      mx = std::max(mx, acc);
    }
    std::vector<double> p(256);
    double sm = 0.0;
    for (int e = 0; e < 256; ++e) { p[e] = std::exp(lg[e] - mx); sm += p[e]; }
    for (int e = 0; e < 256; ++e) p[e] /= sm;
    std::vector<int> idx(256);
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + 8, idx.end(), [&](int a, int b) {
      return (p[a] != p[b]) ? (p[a] > p[b]) : (a < b);
    });
    for (int k = 0; k < 8; ++k) {
      require(eid[k] == static_cast<uint32_t>(idx[k]), "real L0 router eid mismatch vs CPU file oracle");
    }
    double sh_dot = 0.0;
    for (int i = 0; i < kH; ++i) sh_dot += static_cast<double>(x_in[i]) * sh_w[i];
    const double sh_ref = 1.0 / (1.0 + std::exp(-sh_dot));
    require(std::fabs(static_cast<double>(sh_g) - sh_ref) < 1e-5, "real L0 sh_g mismatch vs CPU file oracle");

    // 3. Real L0 LNORD K=8 MoE (8 selected experts) + Shared Expert Q8_32 CPU oracle!
    const auto* lut8 = reinterpret_cast<const uint16_t*>(c.ptr("lnord.lut8_k8"));
    float gamma8 = 1.0f;
    std::memcpy(&gamma8, c.ptr("lnord.gamma_k8"), sizeof(float));
    const auto* w13_lno = reinterpret_cast<const uint32_t*>(c.ptr("L0.moe.w13.lno"));
    const auto* w13_sc = reinterpret_cast<const uint16_t*>(c.ptr("L0.moe.w13.sc"));
    const auto* w2_lno = reinterpret_cast<const uint32_t*>(c.ptr("L0.moe.w2.lno"));
    const auto* w2_sc = reinterpret_cast<const uint16_t*>(c.ptr("L0.moe.w2.sc"));

    auto unpack_k8_expert = [&](const uint32_t* lno, int e, int N, int Kc, std::vector<int8_t>& out_w) {
      out_w.resize(static_cast<size_t>(N) * Kc);
      const int ntiles = N / 16, G = Kc / 512, NU = 4;
      const size_t e_u4 = static_cast<size_t>(ntiles) * G * 2 * NU * 32;
      for (int row = 0; row < N; ++row) {
        const int tile16 = row >> 4;
        const int gi = row & 7;
        const int rr = (row >> 3) & 1;
        for (int ks = 0; ks < 2 * G; ++ks) {
          const int g = ks >> 1, blk = ks & 1;
          uint32_t seqp[32];
          for (int tig = 0; tig < 4; ++tig) {
            const int lane = gi * 4 + tig;
            const size_t base_u4 = static_cast<size_t>(e) * e_u4 +
                                   ((static_cast<size_t>(tile16) * G + g) * 2 + blk) * NU * 32 + lane;
            for (int k = 0; k < 8; ++k) {
              const int wi = rr * 8 + k;
              const int u = wi >> 2, cc = wi & 3;
              seqp[8 * tig + k] = lno[(base_u4 + static_cast<size_t>(32 * u)) * 4 + cc];
            }
          }
          cpu_decode_trellis_seq_i8(seqp, 8, lut8, out_w.data() + static_cast<size_t>(row) * Kc + ks * 256);
        }
      }
    };

    const auto sg_in_w13 = q4_vk_mulberry32_signs(kH, 0, m.cfg.lnord_sign_seed);
    const auto sg_out_g = q4_vk_mulberry32_signs(kMoeI, kH, m.cfg.lnord_sign_seed);
    const auto sg_out_u = q4_vk_mulberry32_signs(kMoeI, kH + kMoeI, m.cfg.lnord_sign_seed);
    const auto sg_in_w2 = q4_vk_mulberry32_signs(kMoeI, 0, m.cfg.lnord_sign_seed);
    const auto sg_out_w2 = q4_vk_mulberry32_signs(kH, kMoeI, m.cfg.lnord_sign_seed);

    std::vector<int8_t> qx_in;
    std::vector<float> al_in;
    cpu_h512_quant(x_in.data(), sg_in_w13.data(), 1, kH, qx_in, al_in);

    std::vector<double> sum_rot(kH, 0.0);
    std::vector<int8_t> w13_e, w2_e;
    for (int k = 0; k < 8; ++k) {
      const int e = static_cast<int>(eid[k]);
      unpack_k8_expert(w13_lno, e, 2 * kMoeI, kH, w13_e);
      unpack_k8_expert(w2_lno, e, kH, kMoeI, w2_e);
      double g_vec[512], u_vec[512];
      for (int n = 0; n < 2 * kMoeI; ++n) {
        double acc = 0.0;
        for (int g = 0; g < kH / 512; ++g) {
          int dp = 0;
          for (int cc = 0; cc < 512; ++cc) {
            dp += static_cast<int>(w13_e[static_cast<size_t>(n) * kH + g * 512 + cc]) *
                  static_cast<int>(qx_in[g * 512 + cc]);
          }
          acc += static_cast<double>(al_in[g]) * dp;
        }
        const double tau = static_cast<double>(q4_vk_f16_to_f32(w13_sc[static_cast<size_t>(e) * 2 * kMoeI + n]) * gamma8);
        if (n < kMoeI) g_vec[n] = acc * tau;
        else u_vec[n - kMoeI] = acc * tau;
      }
      cpu_fwht512(g_vec);
      cpu_fwht512(u_vec);
      float act_f[512];
      for (int cc = 0; cc < 512; ++cc) {
        const double gv = g_vec[cc] * kLnordK512 * sg_out_g[cc];
        const double uv = u_vec[cc] * kLnordK512 * sg_out_u[cc];
        act_f[cc] = static_cast<float>((gv / (1.0 + std::exp(-gv))) * uv);
      }
      std::vector<int8_t> qx_act;
      std::vector<float> al_act;
      cpu_h512_quant(act_f, sg_in_w2.data(), 1, kMoeI, qx_act, al_act);
      for (int n = 0; n < kH; ++n) {
        int dp = 0;
        for (int cc = 0; cc < kMoeI; ++cc) {
          dp += static_cast<int>(w2_e[static_cast<size_t>(n) * kMoeI + cc]) * static_cast<int>(qx_act[cc]);
        }
        const double tau = static_cast<double>(q4_vk_f16_to_f32(w2_sc[static_cast<size_t>(e) * kH + n]) * gamma8);
        sum_rot[n] += static_cast<double>(al_act[0]) * dp * tau * static_cast<double>(ew[k]);
      }
    }
    std::vector<double> ref_y(kH, 0.0);
    for (int g = 0; g < kH / 512; ++g) {
      double blk[512];
      for (int cc = 0; cc < 512; ++cc) blk[cc] = sum_rot[g * 512 + cc];
      cpu_fwht512(blk);
      for (int cc = 0; cc < 512; ++cc) {
        ref_y[g * 512 + cc] = blk[cc] * kLnordK512 * sg_out_w2[g * 512 + cc];
      }
    }
    const double real_moe_only_err = rel_l2(moe_only_y, ref_y);
    // Add shared expert Q8_32 oracle
    auto cpu_q8_quant = [](const std::vector<float>& xv, std::vector<int8_t>& qv, std::vector<float>& sv) {
      const size_t K = xv.size();
      qv.resize(K);
      sv.resize(K / 32);
      for (size_t b = 0; b < K / 32; ++b) {
        float am = 0.0f;
        for (size_t j = 0; j < 32; ++j) am = std::max(am, std::fabs(xv[b * 32 + j]));
        const float sc = am * (1.0f / 127.0f);
        sv[b] = sc;
        const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        for (size_t j = 0; j < 32; ++j) {
          int q = static_cast<int>(std::nearbyint(xv[b * 32 + j] * inv));
          qv[b * 32 + j] = static_cast<int8_t>(std::max(-127, std::min(127, q)));
        }
      }
    };
    std::vector<int8_t> sh_qx;
    std::vector<float> sh_xs;
    cpu_q8_quant(x_in, sh_qx, sh_xs);
    const auto* gu_q = reinterpret_cast<const int8_t*>(c.ptr("L0.sh.gu.q"));
    const auto* gu_s = reinterpret_cast<const uint16_t*>(c.ptr("L0.sh.gu.s"));
    std::vector<double> sh_gu(2 * kShI, 0.0);
    for (int n = 0; n < 2 * kShI; ++n) {
      double acc = 0.0;
      for (int b = 0; b < kH / 32; ++b) {
        int dp = 0;
        for (int j = 0; j < 32; ++j) dp += int(gu_q[size_t(n) * kH + b * 32 + j]) * int(sh_qx[b * 32 + j]);
        acc += double(dp) * double(q4_vk_f16_to_f32(gu_s[size_t(n) * (kH / 32) + b])) * double(sh_xs[b]);
      }
      sh_gu[n] = acc;
    }
    std::vector<float> sh_act(kShI);
    for (int j = 0; j < kShI; ++j) {
      const double g = L0.sh_gu_contiguous ? sh_gu[j] : sh_gu[2 * j];
      const double u = L0.sh_gu_contiguous ? sh_gu[kShI + j] : sh_gu[2 * j + 1];
      sh_act[j] = static_cast<float>((g / (1.0 + std::exp(-g))) * u);
    }
    std::vector<int8_t> act_q;
    std::vector<float> act_s;
    cpu_q8_quant(sh_act, act_q, act_s);
    const auto* dn_q = reinterpret_cast<const int8_t*>(c.ptr("L0.sh.down.q"));
    const auto* dn_s = reinterpret_cast<const uint16_t*>(c.ptr("L0.sh.down.s"));
    for (int n = 0; n < kH; ++n) {
      double acc = 0.0;
      for (int b = 0; b < kShI / 32; ++b) {
        int dp = 0;
        for (int j = 0; j < 32; ++j) dp += int(dn_q[size_t(n) * kShI + b * 32 + j]) * int(act_q[b * 32 + j]);
        acc += double(dp) * double(q4_vk_f16_to_f32(dn_s[size_t(n) * (kShI / 32) + b])) * double(act_s[b]);
      }
      ref_y[n] += sh_ref * acc;
    }
    real_moe_sh_err = rel_l2(moe_y, ref_y);
    std::printf("  [INFO] Real L0 raw-file cross-check: embed=%.2e moe_lnord_only=%.2e moe+sh=%.2e\n",
                real_embed_err, real_moe_only_err, real_moe_sh_err);
    require(real_moe_only_err < 2e-4, "real L0 MoE-only mismatch vs raw YQK4 CPU oracle: " + std::to_string(real_moe_only_err));
    require(real_moe_sh_err < 2e-4, "real L0 MoE+Shared mismatch vs raw YQK4 CPU oracle: " + std::to_string(real_moe_sh_err));
  }

  std::printf(
      "  [PASS] test_real_model_load: L0 tok=785 emb_rms=%.5f (cpu_relL2=%.2e) moe+sh_rms=%.5f (cpu_relL2=%.2e) "
      "sh_g=%.5f top8=[%u,%u,%u,%u,%u,%u,%u,%u] gpu_ms=%.3f\n",
      emb_rms, real_embed_err, moe_rms, real_moe_sh_err, sh_g,
      eid[0], eid[1], eid[2], eid[3], eid[4], eid[5], eid[6], eid[7], cb.last_gpu_ms());
}

}  // namespace

int main(int argc, char** argv) {
  bool skip_real = false;
  std::string model_path;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--skip-real-model") == 0) skip_real = true;
    else if (std::strcmp(argv[i], "--model") == 0 && i + 1 < argc) model_path = argv[++i];
  }
  if (!skip_real && model_path.empty()) {
    if (const char* env = std::getenv("YASAKANI_TEST_MODEL_DIR"); env && env[0]) {
      namespace fs = std::filesystem;
      std::error_code ec;
      const fs::path p(env);
      if (fs::is_regular_file(p, ec)) {
        model_path = p.string();
      } else if (fs::is_directory(p, ec)) {
        const fs::path preferred = p / "qwen4-35b-a3b-max-quality-32gb-v2.yskn";
        if (fs::is_regular_file(preferred, ec)) {
          model_path = preferred.string();
        } else {
          for (const auto& entry : fs::directory_iterator(p, ec)) {
            if (!entry.is_regular_file(ec)) continue;
            const auto ext = entry.path().extension().string();
            if (ext != ".yskn" && ext != ".yq4") continue;
            char magic[4] = {};
            if (std::FILE* f = std::fopen(entry.path().string().c_str(), "rb")) {
              const size_t n = std::fread(magic, 1, 4, f);
              std::fclose(f);
              if (n == 4 && std::memcmp(magic, "YQK4", 4) == 0) {
                model_path = entry.path().string();
                break;
              }
            }
          }
        }
      }
    }
  }

  try {
    auto ctx = yskn_vk::rt::Context::create();
    yskn_vk::rt::PipelineSet ps(*ctx);
    yskn_vk::rt::Transfer xfer(*ctx, 64ull << 20);

    std::printf("=== test_linear_moe (Module 1 G1) on '%s' (heap=%.2f GiB) ===\n",
                ctx->caps().device_name.c_str(),
                static_cast<double>(ctx->caps().device_local_heap_bytes) / (1024.0 * 1024.0 * 1024.0));

    test_embed(*ctx, ps, xfer);
    test_bf16_q8_linear(*ctx, ps, xfer);
    test_dense_lnord(*ctx, ps, xfer);
    test_head_suppress_argmax_concat(*ctx, ps, xfer);
    test_moe_and_shared(*ctx, ps, xfer);

    if (!skip_real) {
      test_real_model_load(*ctx, ps, xfer, model_path);
    }

    require(ctx->validation_errors() == 0, "0 Vulkan validation errors");
    std::printf("ALL MODULE 1 (vk-linear-moe) TESTS PASSED!\n");
    return 0;
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "FAIL test_linear_moe: %s\n", ex.what());
    return 1;
  }
}
