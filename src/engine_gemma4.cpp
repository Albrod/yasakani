// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
#include "engine_gemma4.hpp"
#include "gemma4_kernels.hpp"
#include "signs.hpp"
#include "devmem.hpp"
#include "gpu_caps.hpp"
#include "core/utf8_path.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>

#ifndef _WIN32
#define _fseeki64 fseeko
#define _ftelli64 ftello
#endif

namespace yskn {

extern thread_local int g_pdl_rows;

// Host-stub forward declarations for the 11-CTA cooperative RMSNorm kernels in gemma4_kernels.cu,
// used solely to query real per-SM/CU resident occupancy via cudaOccupancyMaxActiveBlocksPerMultiprocessor.
// MSVC includes pointer __restrict qualifiers in C++ name mangling, so match gemma4_kernels.cu exactly.
#if defined(_MSC_VER)
#define YSKN_G4_RESTRICT __restrict
#else
#define YSKN_G4_RESTRICT __restrict__
#endif

void g4_embed_ln1_a8_11_kernel(
    const uint32_t* YSKN_G4_RESTRICT codes, int K, const uint16_t* YSKN_G4_RESTRICT lut16,
    const uint16_t* YSKN_G4_RESTRICT scale16, const int8_t* YSKN_G4_RESTRICT emb_sg,
    const int* YSKN_G4_RESTRICT d_toks, float* YSKN_G4_RESTRICT h,
    const uint16_t* YSKN_G4_RESTRICT ln1, float eps, const int8_t* YSKN_G4_RESTRICT q_sg_in,
    int8_t* YSKN_G4_RESTRICT qx, float* YSKN_G4_RESTRICT alpha,
    float* norm_ss, unsigned* norm_cnt, unsigned* norm_ep, int lo);

void g4_post_attn_pre_mlp_a8_11_kernel(
    long long* YSKN_G4_RESTRICT ao, const float* YSKN_G4_RESTRICT us,
    const float* YSKN_G4_RESTRICT tau_o, const int8_t* YSKN_G4_RESTRICT sg_o_out,
    float* YSKN_G4_RESTRICT h, const uint16_t* YSKN_G4_RESTRICT post_attn_ln,
    const uint16_t* YSKN_G4_RESTRICT pre_ffn_ln, float eps,
    const int8_t* YSKN_G4_RESTRICT sg_gu_in, int8_t* YSKN_G4_RESTRICT qx,
    float* YSKN_G4_RESTRICT alpha, float* norm_ss, unsigned* norm_cnt,
    unsigned* norm_ep, int lo, int M);

void g4_post_mlp_next_ln_a8_11_kernel(
    long long* YSKN_G4_RESTRICT ad, const float* YSKN_G4_RESTRICT us,
    const float* YSKN_G4_RESTRICT tau_d, const int8_t* YSKN_G4_RESTRICT sg_d_out,
    float* YSKN_G4_RESTRICT h, const uint16_t* YSKN_G4_RESTRICT post_ffn_ln,
    const uint16_t* YSKN_G4_RESTRICT layer_scalar, const uint16_t* YSKN_G4_RESTRICT next_ln,
    float eps, const int8_t* YSKN_G4_RESTRICT sg_next_in,
    int8_t* YSKN_G4_RESTRICT qx, float* YSKN_G4_RESTRICT alpha,
    float* YSKN_G4_RESTRICT cap_dst, float* norm_ss, unsigned* norm_cnt,
    unsigned* norm_ep, int lo, int M);

#undef YSKN_G4_RESTRICT

namespace {

template <class T2>
T2* dz_g4(size_t bytes) {
  T2* p = nullptr;
  if (cudaMalloc(&p, bytes) != cudaSuccess) throw std::runtime_error("EngineGemma4: cudaMalloc failed");
  cudaMemset(p, 0, bytes);
  cudaDeviceSynchronize();
  return p;
}

void upload_g4(void* dst, const void* src, size_t bytes) {
  const cudaError_t e = copy_weight_to_device(dst, src, bytes);
  if (e != cudaSuccess) throw std::runtime_error(std::string("EngineGemma4: weight upload failed: ") + cudaGetErrorString(e));
}

constexpr int G4_PIN_IDS = 0, G4_PIN_AM = 2048, G4_PIN_TI = 4096, G4_PIN_VT = 22528, G4_PIN_GT = 22800, G4_PIN_HB = 22900, G4_PIN_N = 23040;
constexpr int G4_PINF_TV = 0, G4_PINF_NLL = 16384, G4_PINF_N = 18432;
constexpr int G4_HEAD_NONE = 0, G4_HEAD_LAST = 1, G4_HEAD_ALL = 2;

int g4_nw_override(const std::string& name, int cols, bool is_bdr, int* out_big = nullptr) {
  auto ends = [&](const char* s) {
    const size_t n = std::strlen(s);
    return name.size() >= n && name.compare(name.size() - n, n, s) == 0;
  };
  if (is_bdr) {
    if (name == "bdraft2.fc") return 8;
    if (ends(".q") || ends(".k") || ends(".v") || ends(".o") || ends(".akp") || ends(".mkp")) return 4;
    if (ends(".gate") || ends(".up")) return 3;
    if (ends(".down")) return 8;
    return 0;
  }
  if (name == "lm_head") { if (out_big) *out_big = 2; return 6; }
  if (ends("self_attn.q_proj") || ends("self_attn.k_proj") || ends("self_attn.v_proj")) { if (out_big) *out_big = 4; return 4; }
  if (ends("self_attn.o_proj")) { const int w = (cols / 512 >= 32) ? 6 : 4; if (out_big) *out_big = w; return w; }
  if (ends("mlp.gate_proj") || ends("mlp.up_proj")) { if (out_big) *out_big = 3; return 5; }
  if (ends("mlp.down_proj")) { if (out_big) *out_big = 9; return 9; }
  return 0;
}

}  // namespace

DevTensor EngineGemma4::up(const std::string& name, int force_workers, const Container* src) {
  const Container& C = src ? *src : m_.c;
  const TensorDesc& d = C.tensor(name);
  int nw_big = 0;
  if (!force_workers) force_workers = g4_nw_override(name, d.cols, src != nullptr, &nw_big);
  DevTensor t = m_.upload_linear(d, 1, want_, force_workers, src);
  if (t.tile_k || t.dev.tile_u4off) throw std::runtime_error("EngineGemma4: RAR tensors not supported (" + name + ")");
  if (t.part) { cudaFree(t.part); t.part = nullptr; }
  const size_t sz = lnord_bytes(t.dev.N, t.dev.Kc, t.bits);
  if (cudaMalloc(&t.lno, sz) != cudaSuccess) throw std::runtime_error("EngineGemma4: out of memory (LNORD " + name + ")");
  lnord_build(t.frag, t.dev.N, t.dev.Kc, t.bits, t.lno, st_);
  cudaStreamSynchronize(st_);
  cudaFree(t.frag); t.frag = nullptr; t.dev.frag = nullptr; t.dev.lno = t.lno;
  t.nw_big = nw_big;
  lno_bytes_ += sz;
  return t;
}

uint16_t* EngineGemma4::vec(const std::string& name, size_t n, const Container* src) {
  const Container& C = src ? *src : m_.c;
  const VectorDesc& v = C.vector(name);
  if ((size_t)v.n != n || v.dtype != "bf16") {
    throw std::runtime_error("EngineGemma4 vector " + name + ": expected bf16 [" + std::to_string(n) + "]");
  }
  uint16_t* d = nullptr;
  if (cudaMalloc(&d, n * 2) != cudaSuccess) throw std::runtime_error("EngineGemma4: out of memory (" + name + ")");
  try { upload_g4(d, C.at<uint16_t>(v.off), n * 2); } catch (...) { cudaFree(d); throw; }
  return d;
}

EngineGemma4::EngineGemma4(const std::string& path, int max_ctx, int flags) : flags_(flags) {
  DevMemScope dm_scope(this);
  cudaStreamCreateWithFlags(&st_, cudaStreamNonBlocking);

  auto ienv = [](const char* k, int d) { const char* e = std::getenv(k); return (e && e[0]) ? std::atoi(e) : d; };
  edit_copy_ = ienv("YSKN_EDIT_COPY", 0) != 0;
  sh_max_ = std::max(0, std::min(64, ienv("YSKN_SNAP_SLOTS", 4)));
  sh_step_ = std::max(1, ienv("YSKN_SNAP_STEP", 1024));
  if (sh_step_ % Pmax_) sh_step_ = ((sh_step_ + Pmax_ - 1) / Pmax_) * Pmax_;
  sh_tail_ = std::max(0, ienv("YSKN_SNAP_TAIL", 4096));
  sh_sparse_ = ienv("YSKN_SNAP_SPARSE", 65536);
  if (sh_sparse_ > 0 && sh_sparse_ % sh_step_) sh_sparse_ = ((sh_sparse_ + sh_step_ - 1) / sh_step_) * sh_step_;
  sh_min_ = std::max(0, ienv("YSKN_SNAP_MIN", 8192));
  sh_fill_gaps_ = ienv("YSKN_SNAP_FILL_GAPS", 1) != 0;

  int dev = 0; cudaGetDevice(&dev);
  { cudaDeviceProp dp{}; if (cudaGetDeviceProperties(&dp, dev) == cudaSuccess) {
      cc_ = dp.major * 10 + dp.minor; pci_[0] = dp.pciDomainID; pci_[1] = dp.pciBusID; pci_[2] = dp.pciDeviceID;
      std::memcpy(uuid_, dp.uuid.bytes, 16); } }
  gpu_code_arch(&code_arch_, &sass_arch_);
  wide_pref_ = ienv("YSKN_WIDE", -1);
  wide_ok_ = wide_pref_ != 0;
  wide_mask_ = wide_ok_ ? 7 : 0;

  m_.c.open(path); m_.cfg = m_.c.model; const ModelDesc& c = m_.cfg;
  if (c.arch != "gemma4") throw std::runtime_error("EngineGemma4: unsupported arch " + c.arch);
  const json& J = m_.c.raw.at("model");
  LH_ = J.value("logical_hidden", G4_LH);
  if (c.hidden != G4_H || LH_ != G4_LH || c.ffn != G4_FFN || c.heads != G4_NH) {
    throw std::runtime_error("EngineGemma4: built for Gemma 4 31B shapes (hidden 5376->5632, ffn 21504, 32 heads)");
  }
  V_ = c.vocab; H_ = c.hidden; F_ = c.ffn; nlayers_ = c.layers; eps_ = c.eps;
  sl_theta_ = c.rope_theta;
  gl_theta_ = J.value("global_rope_theta", 1000000.f);
  softcap_ = J.value("final_logit_softcapping", 30.f);

  max_ctx_ = ((std::max(max_ctx, 2048) + 63) / 64) * 64;
  m_.max_ctx = max_ctx_;
  cudaDeviceGetAttribute(&m_.sm_count, cudaDevAttrMultiProcessorCount, dev);
  want_ = m_.sm_count * 8;
  if (const int w = ienv("YSKN_G4_WANT", 0); w > 0) want_ = w;

  const json& types = J.at("layer_types");
  if ((int)types.size() != nlayers_) throw std::runtime_error("EngineGemma4: layer_types size mismatch");
  L_.resize(nlayers_);

  int n_global = 0;
  for (int l = 0; l < nlayers_; ++l) {
    if (types[l].get<std::string>() == "full_attention") ++n_global;
  }
  n_global_ = n_global;
  n_sliding_ = nlayers_ - n_global;
  const size_t sl_stride = (size_t)G4_SL_KVH * G4_SW_RING * G4_SL_HD;
  const size_t sink_stride = (size_t)G4_GL_KVH * G4_ROTG4_SINK_CAP * G4_GL_HD;
  const size_t ring_stride = (size_t)G4_GL_KVH * G4_ROTG4_RING_CAP * G4_GL_HD;
  size_t kv_bytes = 0;
  if (n_sliding_ > 0) {
    const size_t sl_bytes = (size_t)n_sliding_ * 2 * sl_stride * sizeof(uint16_t);
    sl_kv_pool_ = dz_g4<uint16_t>(sl_bytes);
    kv_bytes += sl_bytes;
  }
  if (n_global > 0) {
    const size_t sink_bytes = (size_t)n_global * 2 * sink_stride * sizeof(uint16_t);
    const size_t ring_bytes = (size_t)n_global * 2 * ring_stride * sizeof(uint16_t);
    gl_sink_pool_ = dz_g4<uint16_t>(sink_bytes);
    gl_ring_pool_ = dz_g4<uint16_t>(ring_bytes);
    kv_bytes += sink_bytes + ring_bytes;
  }

  int sl_idx = 0, gl_idx = 0;
  for (int l = 0; l < nlayers_; ++l) {
    G4Layer& Y = L_[l];
    const std::string p = "layers." + std::to_string(l) + ".";
    Y.global = types[l].get<std::string>() == "full_attention";
    Y.q = up(p + "self_attn.q_proj");
    Y.k = up(p + "self_attn.k_proj");
    if (!Y.global) Y.v = up(p + "self_attn.v_proj");
    Y.o = up(p + "self_attn.o_proj");
    Y.gate = up(p + "mlp.gate_proj");
    Y.up = up(p + "mlp.up_proj");
    Y.down = up(p + "mlp.down_proj");

    Y.ln1 = vec(p + "input_layernorm", H_);
    Y.post_attn_ln = vec(p + "post_attention_layernorm", H_);
    Y.pre_ffn_ln = vec(p + "pre_feedforward_layernorm", H_);
    Y.post_ffn_ln = vec(p + "post_feedforward_layernorm", H_);
    const int hd = Y.global ? G4_GL_HD : G4_SL_HD;
    Y.qn = vec(p + "self_attn.q_norm", hd);
    Y.kn = vec(p + "self_attn.k_norm", hd);
    Y.scalar = vec(p + "layer_scalar", 1);

    if (!Y.global) {
      Y.kc = sl_kv_pool_ + (size_t)(2 * sl_idx) * sl_stride;
      Y.vc = sl_kv_pool_ + (size_t)(2 * sl_idx + 1) * sl_stride;
      ++sl_idx;
    } else {
      const size_t rows = (size_t)G4_GL_KVH * max_ctx_;
      Y.kp = dz_g4<uint8_t>(rows * 256);
      Y.kps = dz_g4<uint16_t>(rows * 8 * sizeof(uint16_t));
      Y.vp = dz_g4<uint8_t>(rows * 256);
      Y.vps = dz_g4<uint16_t>(rows * 8 * sizeof(uint16_t));
      Y.ksink = gl_sink_pool_ + (size_t)(2 * gl_idx) * sink_stride;
      Y.vsink = gl_sink_pool_ + (size_t)(2 * gl_idx + 1) * sink_stride;
      Y.kring = gl_ring_pool_ + (size_t)(2 * gl_idx) * ring_stride;
      Y.vring = gl_ring_pool_ + (size_t)(2 * gl_idx + 1) * ring_stride;
      kv_bytes += rows * (2 * 256 + 2 * 16);
      ++gl_idx;
    }
  }

  head_ = up("lm_head");
  fnorm_ = vec("norm", H_);

  // Coded embedding (row layout)
  {
    const TensorDesc& d = m_.c.tensor("embed_tokens");
    const size_t nwords = (size_t)V_ * (H_ / 256) * 4 * d.bits;
    if (d.role != "embedding" || d.layout != "row" || d.rows != V_ || d.cols != H_ || d.bits > 8) {
      throw std::runtime_error("EngineGemma4: unsupported embed_tokens layout");
    }
    emb_K_ = d.bits;
    emb_codes_ = dz_g4<uint32_t>(nwords * 4); upload_g4(emb_codes_, m_.c.at<uint32_t>(d.stream_off), nwords * 4);
    emb_lut_ = dz_g4<uint16_t>(4096 * 2 * 2); upload_g4(emb_lut_, m_.c.at<uint16_t>(d.lut_off), 4096 * 2 * 2);
    emb_sc_ = dz_g4<uint16_t>((size_t)V_ * 2); upload_g4(emb_sc_, m_.c.at<uint16_t>(d.scale_off), (size_t)V_ * 2);
    const std::vector<int8_t> sg = sign_stream_rule(d.rot_in.rule, d.rot_in.sign_seed, d.rot_in.sign_offset, (size_t)H_);
    emb_sg_ = dz_g4<int8_t>((size_t)H_);
    cudaMemcpy(emb_sg_, sg.data(), (size_t)H_, cudaMemcpyHostToDevice);
  }

  // Exact-sum int64 partial accumulators (Mmax_ = 64; prefill runs in slices of HM_ = 16 for exact width invariance!)
  {
    auto n64 = [&](const DevTensor& t) { return (size_t)Mmax_ * t.dev.N; };
    size_t need = 0;
    for (const G4Layer& Y : L_) {
      const size_t qkv = Y.global ? (n64(Y.q) + n64(Y.k)) : (n64(Y.q) + n64(Y.k) + n64(Y.v));
      need = std::max({need, qkv, n64(Y.o), n64(Y.gate) + n64(Y.up), n64(Y.down)});
    }
    part_i64_ = need;
    part_ = dz_g4<long long>(need * sizeof(long long));
    for (G4Layer& Y : L_) {
      Y.q.part = reinterpret_cast<float*>(part_);
      Y.k.part = reinterpret_cast<float*>(part_ + n64(Y.q));
      if (!Y.global) Y.v.part = reinterpret_cast<float*>(part_ + n64(Y.q) + n64(Y.k));
      Y.o.part = reinterpret_cast<float*>(part_);
      Y.gate.part = reinterpret_cast<float*>(part_);
      Y.up.part = reinterpret_cast<float*>(part_ + n64(Y.gate));
      Y.down.part = reinterpret_cast<float*>(part_);
    }
    head_part_ = dz_g4<long long>((size_t)Mmax_ * V_ * sizeof(long long));
    head_.part = reinterpret_cast<float*>(head_part_);
  }

  const int M = Pmax_;
  // Query true resident occupancy across all three 11-CTA spin-barrier RMSNorm kernels (256 threads/CTA).
  // Assuming 5 CTA/SM deadlocks AMD RDNA 3/4 GPUs where 256-thread max residency is <= 2 CTA/CU.
  {
    int b0 = 0, b1 = 0, b2 = 0;
    const bool ok0 = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b0, g4_embed_ln1_a8_11_kernel, 256, 0) == cudaSuccess && b0 > 0;
    const bool ok1 = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b1, g4_post_attn_pre_mlp_a8_11_kernel, 256, 0) == cudaSuccess && b1 > 0;
    const bool ok2 = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b2, g4_post_mlp_next_ln_a8_11_kernel, 256, 0) == cudaSuccess && b2 > 0;
    cudaGetLastError();
#if defined(__HIP_PLATFORM_AMD__) || defined(YSKN_HIP)
    const int fallback_blk = 1;
#else
    const int fallback_blk = 5;
#endif
    int occ_blk = fallback_blk;
    if (ok0 || ok1 || ok2) {
      occ_blk = std::min({ok0 ? b0 : fallback_blk, ok1 ? b1 : fallback_blk, ok2 ? b2 : fallback_blk});
    }
#if defined(__HIP_PLATFORM_AMD__) || defined(YSKN_HIP)
    // Reserve 1 CTA/CU headroom on AMD RDNA WGP scheduling when occupancy >= 2 so 11-CTA barriers never stall.
    const int eff_blk = (occ_blk > 1) ? (occ_blk - 1) : occ_blk;
    max_co_m_ = std::max(0, std::min(Pmax_, (m_.sm_count * eff_blk) / 11));
#else
    // Keep NVIDIA RTX 30/40/50 & V100 behavior identical (capped at 5 CTA/SM matching __launch_bounds__(256, 5)).
    const int eff_blk = std::min(occ_blk, 5);
    max_co_m_ = std::max(0, std::min(Pmax_, (m_.sm_count * eff_blk) / 11));
#endif
  }
  norm_ss_ = dz_g4<float>((size_t)M * 32 * sizeof(float));
  norm_cnt_ = dz_g4<unsigned>((size_t)M * sizeof(unsigned));
  norm_ep_ = dz_g4<unsigned>((size_t)M * sizeof(unsigned));
  h_ = dz_g4<float>((size_t)M * H_ * 4);
  us_ = dz_g4<float>((size_t)M * 4);
  qx_ = dz_g4<int8_t>((size_t)M * F_);
  alpha_ = dz_g4<float>((size_t)M * (F_ / 512) * 4);
  q16_ = dz_g4<uint16_t>((size_t)M * G4_NH * G4_GL_HD * 2);

  const int nsp_max = G4_SPLITS_GL + 1;
  pm_ = dz_g4<float>((size_t)Mmax_ * nsp_max * G4_NH * 4);
  pl_ = dz_g4<float>((size_t)Mmax_ * nsp_max * G4_NH * 4);
  pacc_ = dz_g4<float>((size_t)Mmax_ * nsp_max * G4_NH * G4_GL_HD * 4);

  inv_sl_ = dz_g4<float>(128 * 4);
  inv_gl_ = dz_g4<float>(256 * 4);
  launch_g4_init_rope(inv_sl_, sl_theta_, inv_gl_, gl_theta_, st_);

  logits_ = dz_g4<float>((size_t)HM_ * V_ * 4);
  blk_val_ = dz_g4<float>((size_t)HM_ * 256 * 4);
  blk_idx_ = dz_g4<int>((size_t)HM_ * 256 * 4);
  blk_max_ = dz_g4<float>((size_t)HM_ * 256 * 4);
  blk_sum_ = dz_g4<float>((size_t)HM_ * 256 * 4);
  tk_val_ = dz_g4<float>((size_t)HM_ * 256 * 8 * 4);
  tk_idx_ = dz_g4<int>((size_t)HM_ * 256 * 8 * 4);
  top_val_ = dz_g4<float>((size_t)M * 8 * 4);
  top_idx_ = dz_g4<int>((size_t)M * 8 * 4);

  d_pos_ = dz_g4<int>(4);
  d_toks_ = dz_g4<int>((size_t)M * 4);
  d_next8_ = dz_g4<int>((size_t)M * 4);
  d_target8_ = dz_g4<int>((size_t)M * 4);
  d_nll8_ = dz_g4<float>((size_t)M * 4);
  am_cnt_ = dz_g4<unsigned>((size_t)HM_ * 4);
  tk_cnt_ = dz_g4<unsigned>((size_t)HM_ * 4);
  kj_cnt_ = dz_g4<unsigned>((size_t)HM_ * 4);

  d_smp_ = dz_g4<Q35SmpParams>(sizeof(Q35SmpParams));
  kj_val_ = dz_g4<float>((size_t)HM_ * 256 * Q35_SMP_K * 4);
  kj_idx_ = dz_g4<int>((size_t)HM_ * 256 * Q35_SMP_K * 4);
  cudaMemcpy(d_smp_, &smp_p_, sizeof(Q35SmpParams), cudaMemcpyHostToDevice);

  d_wk_ = dz_g4<uint8_t>(128);
  cudaMallocHost(&h_wk_, 4 * 128);
  cudaMallocHost(&h_pin_, (size_t)G4_PIN_N * 4);
  cudaMallocHost(&h_pinf_, (size_t)G4_PINF_N * 4);
  {
    std::vector<G4KvPromoteEntry> ent;
    ent.reserve(nlayers_);
    for (G4Layer& Y : L_) {
      if (!Y.global) {
        ent.push_back(G4KvPromoteEntry{Y.kc, Y.vc, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                       G4_SW_RING, G4_SL_KVH, G4_SL_HD, 1, 0});
      } else {
        ent.push_back(G4KvPromoteEntry{Y.kp, Y.vp, Y.kps, Y.vps, Y.ksink, Y.vsink, Y.kring, Y.vring,
                                       max_ctx_, G4_GL_KVH, G4_GL_HD, 0, 1});
      }
    }
    d_promote_ = dz_g4<G4KvPromoteEntry>(ent.size() * sizeof(G4KvPromoteEntry));
    cudaMemcpy(d_promote_, ent.data(), ent.size() * sizeof(G4KvPromoteEntry), cudaMemcpyHostToDevice);
  }

  cudaStreamSynchronize(st_);
  const cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) throw std::runtime_error(std::string("EngineGemma4 load: ") + cudaGetErrorString(e));
  size_t fr = 0, tot = 0; cudaMemGetInfo(&fr, &tot);
  std::fprintf(stderr, "[gemma4] %d layers loaded (50 sliding + 10 global K=V), LNORD %.2f GB, KV %.2f GB (%s), free %.1f / %.1f GB\n",
               nlayers_, lno_bytes_ / 1e9, kv_bytes / 1e9, "gl-rotg4+sl-bf16", fr / 1e9, tot / 1e9);
}

EngineGemma4::~EngineGemma4() {
  cudaStreamSynchronize(st_);
  drop_graphs();
  snap_free();
  steer_.clear();
  if (steer_buf_) { cudaFree(steer_buf_); steer_buf_ = nullptr; }
  for (auto& row : bdr_.sgraph) for (cudaGraphExec_t& ge : row) if (ge) { cudaGraphExecDestroy(ge); ge = nullptr; }
  if (h_wk_) cudaFreeHost(h_wk_);
  if (h_pin_) cudaFreeHost(h_pin_);
  if (h_pinf_) cudaFreeHost(h_pinf_);
  devmem_release(this);
  cudaStreamDestroy(st_);
}

void EngineGemma4::drop_graphs() {
  for (auto& kv : pgraph_) cudaGraphExecDestroy(kv.second);
  pgraph_.clear();
}

void EngineGemma4::reset() {
  cancel_.clear();
  cudaStreamSynchronize(st_);
  snap_drop();
  live_drop();
  pos_ = 0; last_M_ = 0; wk_set_ = false; ++sh_epoch_;
  launch_set_int(d_pos_, 0, st_);
  cudaMemsetAsync(part_, 0, part_i64_ * sizeof(long long), st_);
  cudaMemsetAsync(head_part_, 0, (size_t)Mmax_ * V_ * sizeof(long long), st_);
  cudaMemsetAsync(norm_cnt_, 0, (size_t)Pmax_ * sizeof(unsigned), st_);
  cudaMemsetAsync(norm_ep_, 0, (size_t)Pmax_ * sizeof(unsigned), st_);
  if (bdr_.on) {
    for (int i = 0; i < 5; ++i) {
      cudaMemsetAsync(bdr_.rk[i], 0, (size_t)16 * 2048 * 256 * 2, st_);
      cudaMemsetAsync(bdr_.rv[i], 0, (size_t)16 * 2048 * 256 * 2, st_);
    }
  }
  cudaStreamSynchronize(st_);
}

int EngineGemma4::xw_pick(const GemvLaunch& P, int cols_per_cta, int slots) {
  const int G = P.seg[0].t.Kc / 512;
  std::vector<int> key{G, cols_per_cta, slots};
  std::vector<int> ctas;
  for (int s = 0; s < P.n_seg; ++s) {
    const int c = (P.seg[s].t.N + cols_per_cta - 1) / cols_per_cta;
    ctas.push_back(c);
    key.push_back(c);
  }
  const auto it = xw_pick_cache_.find(key);
  if (it != xw_pick_cache_.end()) return it->second;
  int best = 1;
  double best_t = 1e300;
  for (int nw = 1; nw <= G; ++nw) {
    std::vector<double> h((size_t)std::max(1, slots), 0.0);
    auto later = [](double a, double b) { return a > b; };
    long long n = 0;
    for (int w = 0; w < nw; ++w) {
      const double work = (double)((G - w + nw - 1) / nw);
      for (int c : ctas) {
        for (int i = 0; i < c; ++i) {
          std::pop_heap(h.begin(), h.end(), later);
          h.back() += work;
          std::push_heap(h.begin(), h.end(), later);
          ++n;
        }
      }
    }
    const double span = *std::max_element(h.begin(), h.end());
    const double waves = (double)((n + slots - 1) / std::max(1, slots));
    const double t = span + 0.08 * waves;
    if (t < best_t - 1e-9) { best_t = t; best = nw; }
  }
  xw_pick_cache_.emplace(key, best);
  return best;
}

void EngineGemma4::gemv_xsm(std::initializer_list<DevTensor*> ts, int M) {
  const int in_cols = (*ts.begin())->dev.Kc;
  // Width-invariant exact-sum execution: M <= 16 uses launch_lnord (with LO when M <= 8 and !gpu_volta_path()),
  // M = 17..64 uses launch_lnord_xw on Volta/AMD HIP and launch_pfa_xw on Ampere+.
  for (int r0 = 0; r0 < M; r0 += 64) {
    const int mr = std::min(64, M - r0);
    GemvLaunch P{};
    P.M = mr;
    P.stage_bytes = 0;
    for (DevTensor* t : ts) {
      const int ctas = (t->dev.N / 64 + GEMV_WARPS - 1) / GEMV_WARPS;
      float* p_off = reinterpret_cast<float*>(reinterpret_cast<long long*>(t->part) + (size_t)r0 * t->dev.N);
      P.seg[P.n_seg] = GemvSeg{t->dev, p_off, P.n_ctas};
      if (mr <= 16 && mr >= 4 && t->nw_big > 0) P.seg[P.n_seg].t.n_workers = t->nw_big;
      P.max_workers = std::max(P.max_workers, P.seg[P.n_seg].t.n_workers);
      P.n_seg++;
      P.n_ctas += ctas;
    }
    P.qx = qx_ + (size_t)r0 * in_cols;
    P.alpha = alpha_ + (size_t)r0 * (in_cols / 512);
    P.xsum = 1;
    P.us_out = us_ + r0;
    if (mr <= 16) {
      if (r0 == 0 && lo_now_) P.lo = 1;
      launch_lnord(P, st_);
    } else {
      const int nw = xw_pick(P, 64, 2 * m_.sm_count);
      P.max_workers = 0;
      for (int s = 0; s < P.n_seg; ++s) {
        P.seg[s].t.n_workers = std::min(nw, P.seg[s].t.Kc / 512);
        P.max_workers = std::max(P.max_workers, P.seg[s].t.n_workers);
      }
      if (gpu_volta_path()) launch_lnord_xw(P, st_);
      else launch_pfa_xw(P, 4, st_);
    }
  }
}

void EngineGemma4::head_rows(int row0, int rows, bool advance, bool topk, bool nll) {
  GemvLaunch P{};
  P.M = rows;
  P.stage_bytes = 0;
  P.seg[0] = GemvSeg{head_.dev, head_.part, 0};
  if (rows >= 4 && head_.nw_big > 0) P.seg[0].t.n_workers = head_.nw_big;
  P.n_seg = 1;
  P.n_ctas = (head_.dev.N / 64 + GEMV_WARPS - 1) / GEMV_WARPS;
  P.max_workers = P.seg[0].t.n_workers;
  P.qx = qx_ + (size_t)row0 * H_;
  P.alpha = alpha_ + (size_t)row0 * (H_ / 512);
  if (lo_now_) { P.qx = qx_; P.lo = 1; P.lo_t0 = row0; }
  P.xsum = 1;
  P.us_out = us_ + row0;
  launch_lnord(P, st_);

  const bool adv_g = advance && smp_ == 0;
  launch_g4_argmax_softcap(head_part_, us_, head_.tau, V_, softcap_,
                           suppress_on_ ? suppressed_ : nullptr, row0, rows,
                           logits_, d_next8_ + row0, blk_val_, blk_idx_, am_cnt_,
                           adv_g ? d_pos_ : nullptr, adv_g ? d_toks_ : nullptr, adv_g ? 1 : 0, st_);

  if (smp_ != 0) {
    Q35SmpArgs KA{logits_, V_, rows, row0, d_next8_ + row0, d_pos_, wk_now_ ? d_wk_ : nullptr, d_smp_, kj_val_, kj_idx_, kj_cnt_};
    if (advance) { KA.adv_pos = d_pos_; KA.adv_tok = d_toks_; }
    if (topk && q35_smp2_on()) { KA.top_val = top_val_ + (size_t)row0 * 8; KA.top_idx = top_idx_ + (size_t)row0 * 8; }
    launch_q35_smp(KA, st_);
  }
  if (topk && !(smp_ != 0 && q35_smp2_on())) {
    TopkArgs TA{logits_, V_, tk_val_, tk_idx_, top_val_ + (size_t)row0 * 8, top_idx_ + (size_t)row0 * 8, rows};
    TA.cnt = tk_cnt_;
    launch_topk8(TA, st_);
  }
  if (nll) {
    launch_nll(NllArgs{logits_, V_, d_target8_ + row0, d_nll8_ + row0, blk_max_, blk_sum_, rows}, st_);
  }
}

void EngineGemma4::pass_body(int M, bool advance, int upto, int head_mode, bool topk, bool nll) {
  snap_note_dirty(pos_ + M);
  g_pdl_rows = M;
  lo_now_ = !gpu_volta_path() && (M >= 1 && M <= 8 && M <= max_co_m_);
  const int lo = lo_now_ ? 1 : 0;
  const uint8_t* wk = wk_now_ ? d_wk_ : nullptr;
  const uint16_t* ln0 = (upto > 0) ? L_[0].ln1 : (head_mode != G4_HEAD_NONE ? fnorm_ : nullptr);
  const int8_t* sg0 = (upto > 0) ? L_[0].q.signs_in : head_.signs_in;
  launch_g4_embed_ln1_a8(emb_codes_, emb_K_, emb_lut_, emb_sc_, emb_sg_, d_toks_, M, h_, ln0, eps_, sg0, qx_, alpha_,
                         norm_ss_, norm_cnt_, norm_ep_, max_co_m_, lo, st_);

  for (int l = 0; l < upto; ++l) {
    G4Layer& Y = L_[l];
    if (!Y.global) {
      gemv_xsm({&Y.q, &Y.k, &Y.v}, M);
      launch_g4_qkv_sl_post(reinterpret_cast<long long*>(Y.q.part), reinterpret_cast<long long*>(Y.k.part),
                            reinterpret_cast<long long*>(Y.v.part), us_, Y.q.tau, Y.k.tau, Y.v.tau,
                            Y.q.signs_out, Y.k.signs_out, Y.v.signs_out, Y.qn, Y.kn, eps_,
                            inv_sl_, d_pos_, wk, M, q16_, Y.kc, Y.vc, st_);
      launch_g4_attn_sl(q16_, Y.kc, Y.vc, d_pos_, wk, M, pm_, pl_, pacc_, Y.o.signs_in, qx_, alpha_, lo, st_);
    } else {
      gemv_xsm({&Y.q, &Y.k}, M);
      launch_g4_qkv_gl_post(reinterpret_cast<long long*>(Y.q.part), reinterpret_cast<long long*>(Y.k.part),
                            us_, Y.q.tau, Y.k.tau, Y.q.signs_out, Y.k.signs_out, Y.qn, Y.kn, eps_,
                            inv_gl_, d_pos_, wk, M, max_ctx_, q16_,
                            Y.kp, Y.kps, Y.vp, Y.vps, Y.ksink, Y.vsink, Y.kring, Y.vring, st_);
      launch_g4_attn_gl(q16_, Y.kp, Y.kps, Y.vp, Y.vps, Y.ksink, Y.vsink, Y.kring, Y.vring,
                        d_pos_, wk, M, max_ctx_, pm_, pl_, pacc_,
                        Y.o.signs_in, qx_, alpha_, lo, st_);
    }
    gemv_xsm({&Y.o}, M);
    launch_g4_post_attn_pre_mlp_a8(reinterpret_cast<long long*>(Y.o.part), us_, Y.o.tau, Y.o.signs_out,
                                   h_, Y.post_attn_ln, Y.pre_ffn_ln, eps_, Y.gate.signs_in, qx_, alpha_,
                                   norm_ss_, norm_cnt_, norm_ep_, max_co_m_, lo, M, st_);
    if (YSKN_UNLIKELY(steer_.has_attn(l))) {
      apply_steer_site(l, /*is_ffn=*/false, M);
      // Y.o.part was already zeroed by xsum_combine above; re-running computes pre_ffn_ln(steered h_) -> qx_, alpha_.
      launch_g4_post_attn_pre_mlp_a8(reinterpret_cast<long long*>(Y.o.part), us_, Y.o.tau, Y.o.signs_out,
                                     h_, Y.post_attn_ln, Y.pre_ffn_ln, eps_, Y.gate.signs_in, qx_, alpha_,
                                     norm_ss_, norm_cnt_, norm_ep_, max_co_m_, lo, M, st_);
    }

    gemv_xsm({&Y.gate, &Y.up}, M);
    launch_g4_gelu_mul_a8(reinterpret_cast<long long*>(Y.gate.part), reinterpret_cast<long long*>(Y.up.part),
                          us_, Y.gate.tau, Y.up.tau, Y.gate.signs_out, Y.up.signs_out, Y.down.signs_in, qx_, alpha_, lo, M, st_);

    gemv_xsm({&Y.down}, M);
    float* cap_dst = nullptr;
    if (cap_) {
      for (size_t k = 0; k < cap_layers_.size(); ++k) {
        if (cap_layers_[k] == l) { cap_dst = cap_ + k * (size_t)Pmax_ * H_; break; }
      }
    }
    const uint16_t* next_ln = (l + 1 < upto) ? L_[l + 1].ln1 : ((l + 1 == nlayers_ && head_mode != G4_HEAD_NONE) ? fnorm_ : nullptr);
    const int8_t* sg_next = (l + 1 < upto) ? L_[l + 1].q.signs_in : head_.signs_in;
    const bool st_ffn = YSKN_UNLIKELY(steer_.has_ffn(l));
    launch_g4_post_mlp_next_ln_a8(reinterpret_cast<long long*>(Y.down.part), us_, Y.down.tau, Y.down.signs_out,
                                  h_, Y.post_ffn_ln, Y.scalar, st_ffn ? nullptr : next_ln, eps_, sg_next, qx_, alpha_,
                                  st_ffn ? nullptr : cap_dst,
                                  norm_ss_, norm_cnt_, norm_ep_, max_co_m_, lo, M, st_);
    if (st_ffn) {
      apply_steer_site(l, /*is_ffn=*/true, M);
      if (cap_dst) {
        cudaMemcpyAsync(cap_dst, h_, (size_t)M * H_ * sizeof(float), cudaMemcpyDeviceToDevice, st_);
      }
      if (next_ln) {
        // Y.down.part was already zeroed by xsum_combine above; computes next_ln(steered h_) -> qx_, alpha_ without re-applying layer_scalar.
        launch_g4_post_attn_pre_mlp_a8(reinterpret_cast<long long*>(Y.down.part), us_, Y.down.tau, Y.down.signs_out,
                                       h_, Y.post_ffn_ln, next_ln, eps_, sg_next, qx_, alpha_,
                                       norm_ss_, norm_cnt_, norm_ep_, max_co_m_, lo, M, st_);
      }
    }
  }

  g_pdl_rows = std::min(M, HM_);
  if (head_mode == G4_HEAD_LAST) {
    head_rows(M - 1, 1, advance, topk, nll);
  } else if (head_mode == G4_HEAD_ALL) {
    for (int c0 = 0; c0 < M; c0 += 64) {
      const int mc = std::min(64, M - c0);
      if (mc <= HM_) {
        head_rows(c0, mc, advance && (c0 + mc == M), topk, nll);
      } else {
        GemvLaunch P{};
        P.M = mc;
        P.stage_bytes = 0;
        P.seg[0] = GemvSeg{head_.dev, head_.part, 0};
        P.n_seg = 1;
        P.n_ctas = (head_.dev.N / 64 + GEMV_WARPS - 1) / GEMV_WARPS;
        const int nw = xw_pick(P, 64, 2 * m_.sm_count);
        P.seg[0].t.n_workers = std::min(nw, head_.dev.Kc / 512);
        P.max_workers = P.seg[0].t.n_workers;
        P.qx = qx_ + (size_t)c0 * H_;
        P.alpha = alpha_ + (size_t)c0 * (H_ / 512);
        P.xsum = 1;
        P.us_out = us_ + c0;
        if (gpu_volta_path()) launch_lnord_xw(P, st_);
        else launch_pfa_xw(P, 4, st_);

        for (int s = 0; s < mc; s += HM_) {
          const int rows = std::min(HM_, mc - s);
          const int row0 = c0 + s;
          const bool adv_s = advance && (row0 + rows == M);
          const bool adv_g = adv_s && smp_ == 0;
          launch_g4_argmax_softcap(head_part_ + (size_t)s * V_, us_, head_.tau, V_, softcap_,
                                   suppress_on_ ? suppressed_ : nullptr, row0, rows,
                                   logits_, d_next8_ + row0, blk_val_, blk_idx_, am_cnt_,
                                   adv_g ? d_pos_ : nullptr, adv_g ? d_toks_ : nullptr, adv_g ? 1 : 0, st_);
          if (smp_ != 0) {
            Q35SmpArgs KA{logits_, V_, rows, row0, d_next8_ + row0, d_pos_, wk_now_ ? d_wk_ : nullptr, d_smp_, kj_val_, kj_idx_, kj_cnt_};
            if (adv_s) { KA.adv_pos = d_pos_; KA.adv_tok = d_toks_; }
            if (topk && q35_smp2_on()) { KA.top_val = top_val_ + (size_t)row0 * 8; KA.top_idx = top_idx_ + (size_t)row0 * 8; }
            launch_q35_smp(KA, st_);
          }
          if (topk && !(smp_ != 0 && q35_smp2_on())) {
            TopkArgs TA{logits_, V_, tk_val_, tk_idx_, top_val_ + (size_t)row0 * 8, top_idx_ + (size_t)row0 * 8, rows};
            TA.cnt = tk_cnt_;
            launch_topk8(TA, st_);
          }
          if (nll) {
            launch_nll(NllArgs{logits_, V_, d_target8_ + row0, d_nll8_ + row0, blk_max_, blk_sum_, rows}, st_);
          }
        }
      }
    }
  }
  lo_now_ = false;
}

void EngineGemma4::run_pass(int M, bool advance, int head_mode, bool topk, bool nll, bool use_graph) {
  snap_note_dirty(pos_ + M);
  wk_now_ = opt_lo_ && M <= 16 && head_mode == G4_HEAD_ALL && !advance && !nll;
  if (!use_graph || M > Mmax_ || nll) {
    pass_body(M, advance, nlayers_, head_mode, topk, nll);
    return;
  }
  const int key = M * 64 + head_mode * 8 + (advance ? 4 : 0) + (topk ? 2 : 0) + (wk_now_ ? 1 : 0)
                  + (smp_ ? (1 << 20) : 0) + (suppress_on_ ? (1 << 21) : 0);
  auto it = pgraph_.find(key);
  if (it == pgraph_.end()) {
    cudaGraph_t g; cudaGraphExec_t ge;
    cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal);
    pass_body(M, advance, nlayers_, head_mode, topk, false);
    cudaStreamEndCapture(st_, &g);
    if (cudaGraphInstantiate(&ge, g, 0) != cudaSuccess) throw std::runtime_error("EngineGemma4: graph instantiate failed");
    cudaGraphDestroy(g);
    it = pgraph_.emplace(key, ge).first;
  }
  cudaGraphLaunch(it->second, st_);
}

int EngineGemma4::prefill(const int32_t* ids, int n) {
  if (!ids || n < 1 || pos_ + n > max_ctx_) throw std::runtime_error("EngineGemma4::prefill: bad length or context overflow");
  last_M_ = 0;
  wk_set_ = false;
  ++sh_epoch_;
  int last_m = 0;
  for (int done = 0; done < n;) {
    check_prefill_cancel("prefill");
    const int m = std::min(Mmax_, n - done);
    const bool last = (done + m == n);
    std::memcpy(h_pin_ + G4_PIN_IDS, ids + done, (size_t)m * 4);
    cudaMemcpyAsync(d_toks_, h_pin_ + G4_PIN_IDS, (size_t)m * 4, cudaMemcpyHostToDevice, st_);
    launch_set_int(d_pos_, pos_, st_);
    run_pass(m, false, last ? G4_HEAD_LAST : G4_HEAD_NONE, false, false, false);
    if (bdr_.on) bdraft_ctx(0, m, pos_);
    pos_ += m;
    done += m;
    last_m = m;
    if (!last) {
      cudaStreamSynchronize(st_);
      check_prefill_cancel("prefill");
    }
  }
  cudaMemcpyAsync(h_pin_ + G4_PIN_AM, d_next8_ + (last_m - 1), 4, cudaMemcpyDeviceToHost, st_);
  cudaMemcpyAsync(d_toks_, d_next8_ + (last_m - 1), 4, cudaMemcpyDeviceToDevice, st_);
  launch_set_int(d_pos_, pos_, st_);
  cudaStreamSynchronize(st_);
  check_prefill_cancel("prefill");
  const cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) throw std::runtime_error(std::string("EngineGemma4::prefill: ") + cudaGetErrorString(e));
  last_M_ = 0;
  return h_pin_[G4_PIN_AM];
}

int EngineGemma4::prefill_rows(const int32_t* ids, int n, int32_t* out_argmax, int32_t* top_ids, float* top_vals) {
  if (!ids || n < 1 || pos_ + n > max_ctx_) throw std::runtime_error("EngineGemma4::prefill_rows: bad length or context overflow");
  last_M_ = 0;
  wk_set_ = false;
  ++sh_epoch_;
  int32_t first = 0;
  int last_chunk_m = 0;
  for (int done = 0; done < n;) {
    check_prefill_cancel("prefill_rows");
    const int m = std::min(Mmax_, n - done);
    std::memcpy(h_pin_ + G4_PIN_IDS, ids + done, (size_t)m * 4);
    cudaMemcpyAsync(d_toks_, h_pin_ + G4_PIN_IDS, (size_t)m * 4, cudaMemcpyHostToDevice, st_);
    launch_set_int(d_pos_, pos_, st_);
    run_pass(m, false, G4_HEAD_ALL, top_ids != nullptr, false, false);
    if (bdr_.on) bdraft_ctx(0, m, pos_);
    cudaMemcpyAsync(h_pin_ + G4_PIN_AM, d_next8_, (size_t)m * 4, cudaMemcpyDeviceToHost, st_);
    if (top_ids) cudaMemcpyAsync(h_pin_ + G4_PIN_TI, top_idx_, (size_t)m * 32, cudaMemcpyDeviceToHost, st_);
    if (top_vals) cudaMemcpyAsync(h_pinf_ + G4_PINF_TV, top_val_, (size_t)m * 32, cudaMemcpyDeviceToHost, st_);
    cudaStreamSynchronize(st_);
    pos_ += m;
    done += m;
    last_chunk_m = m;
    check_prefill_cancel("prefill_rows");
    if (out_argmax) std::memcpy(out_argmax + (done - m), h_pin_ + G4_PIN_AM, (size_t)m * 4);
    if (top_ids) std::memcpy(top_ids + (size_t)(done - m) * 8, h_pin_ + G4_PIN_TI, (size_t)m * 32);
    if (top_vals) std::memcpy(top_vals + (size_t)(done - m) * 8, h_pinf_ + G4_PINF_TV, (size_t)m * 32);
    first = h_pin_[G4_PIN_AM + m - 1];
  }
  if (last_chunk_m > 0) {
    const int tail_row = (last_chunk_m - 1) % HM_;
    if (tail_row != 0) {
      cudaMemcpyAsync(logits_, logits_ + (size_t)tail_row * V_, (size_t)V_ * sizeof(float),
                      cudaMemcpyDeviceToDevice, st_);
    }
  }
  cudaMemcpyAsync(d_toks_, &first, 4, cudaMemcpyHostToDevice, st_);
  launch_set_int(d_pos_, pos_, st_);
  cudaStreamSynchronize(st_);
  const cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) throw std::runtime_error(std::string("EngineGemma4::prefill_rows: ") + cudaGetErrorString(e));
  last_M_ = 0;
  return first;
}

void EngineGemma4::decode(int32_t* out, int steps) {
  if (steps < 0 || (steps > 0 && !out) || pos_ + steps > max_ctx_) throw std::runtime_error("EngineGemma4::decode: context overflow");
  last_M_ = 0;
  wk_set_ = false;
  ++sh_epoch_;
  launch_set_int(d_pos_, pos_, st_);
  for (int s = 0; s < steps; ++s) {
    run_pass(1, true, G4_HEAD_LAST, false, false, true);
    cudaMemcpyAsync(h_pin_ + G4_PIN_AM + (s % 1024), d_toks_, 4, cudaMemcpyDeviceToHost, st_);
    if ((s % 1024) == 1023 || s + 1 == steps) {
      cudaStreamSynchronize(st_);
      const int base = (s / 1024) * 1024, cnt = s - base + 1;
      std::memcpy(out + base, h_pin_ + G4_PIN_AM, (size_t)cnt * 4);
    }
    ++pos_;
  }
  last_M_ = 0;
}

void EngineGemma4::verify(const int32_t* ids, int M, int use_graph, int32_t* out_argmax, int32_t* top_ids, float* top_vals,
                          const int32_t* targets, float* out_nll) {
  if (!ids || M < 1 || M > Mmax_ || pos_ + M > max_ctx_) throw std::runtime_error("EngineGemma4::verify: bad M or context overflow");
  last_M_ = 0;
  std::memcpy(h_pin_ + G4_PIN_IDS, ids, (size_t)M * 4);
  cudaMemcpyAsync(d_toks_, h_pin_ + G4_PIN_IDS, (size_t)M * 4, cudaMemcpyHostToDevice, st_);
  if (targets) {
    std::memcpy(h_pin_ + G4_PIN_VT, targets, (size_t)M * 4);
    cudaMemcpyAsync(d_target8_, h_pin_ + G4_PIN_VT, (size_t)M * 4, cudaMemcpyHostToDevice, st_);
  }
  launch_set_int(d_pos_, pos_, st_);
  if (opt_lo_ && M <= 16 && !wk_set_) {
    uint8_t plain[128] = {};
    for (int r = 0; r < 16; ++r) { plain[r] = (uint8_t)r; plain[64 + r] = (uint8_t)(r > 0 ? r - 1 : 0); }
    std::memcpy(h_wk_, plain, 128);
    cudaMemcpyAsync(d_wk_, h_wk_, 128, cudaMemcpyHostToDevice, st_);
  }
  run_pass(M, false, G4_HEAD_ALL, top_ids != nullptr, targets != nullptr, use_graph != 0 && targets == nullptr);
  wk_set_ = false;
  cudaMemcpyAsync(h_pin_ + G4_PIN_AM, d_next8_, (size_t)M * 4, cudaMemcpyDeviceToHost, st_);
  if (top_ids) cudaMemcpyAsync(h_pin_ + G4_PIN_TI, top_idx_, (size_t)M * 32, cudaMemcpyDeviceToHost, st_);
  if (top_vals) cudaMemcpyAsync(h_pinf_ + G4_PINF_TV, top_val_, (size_t)M * 32, cudaMemcpyDeviceToHost, st_);
  if (out_nll) cudaMemcpyAsync(h_pinf_ + G4_PINF_NLL, d_nll8_, (size_t)M * 4, cudaMemcpyDeviceToHost, st_);
  cudaStreamSynchronize(st_);
  const cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) throw std::runtime_error(std::string("EngineGemma4::verify: ") + cudaGetErrorString(e));
  if (out_argmax) std::memcpy(out_argmax, h_pin_ + G4_PIN_AM, (size_t)M * 4);
  if (top_ids) std::memcpy(top_ids, h_pin_ + G4_PIN_TI, (size_t)M * 32);
  if (top_vals) std::memcpy(top_vals, h_pinf_ + G4_PINF_TV, (size_t)M * 32);
  if (out_nll) std::memcpy(out_nll, h_pinf_ + G4_PINF_NLL, (size_t)M * 4);
  last_M_ = M;
}

void EngineGemma4::verify_device(int M, int use_graph, int32_t* out_argmax, int32_t* out_toks, int32_t* top_ids, float* top_vals) {
  if (M < 1 || M > HM_ || pos_ + M > max_ctx_) throw std::runtime_error("EngineGemma4::verify_device: bad M or context overflow");
  last_M_ = 0;
  launch_set_int(d_pos_, pos_, st_);
  if (opt_lo_ && !wk_set_) {
    uint8_t plain[128] = {};
    for (int r = 0; r < 16; ++r) { plain[r] = (uint8_t)r; plain[64 + r] = (uint8_t)(r > 0 ? r - 1 : 0); }
    std::memcpy(h_wk_, plain, 128);
    cudaMemcpyAsync(d_wk_, h_wk_, 128, cudaMemcpyHostToDevice, st_);
  }
  run_pass(M, false, G4_HEAD_ALL, top_ids != nullptr, false, use_graph != 0);
  wk_set_ = false;
  cudaMemcpyAsync(h_pin_ + G4_PIN_AM, d_next8_, (size_t)M * 4, cudaMemcpyDeviceToHost, st_);
  cudaMemcpyAsync(h_pin_ + G4_PIN_IDS, d_toks_, (size_t)M * 4, cudaMemcpyDeviceToHost, st_);
  if (top_ids) cudaMemcpyAsync(h_pin_ + G4_PIN_TI, top_idx_, (size_t)M * 32, cudaMemcpyDeviceToHost, st_);
  if (top_vals) cudaMemcpyAsync(h_pinf_ + G4_PINF_TV, top_val_, (size_t)M * 32, cudaMemcpyDeviceToHost, st_);
  if (bdr_.on && bdr_.hb_on) cudaMemcpyAsync(h_pin_ + G4_PIN_HB, bdr_.hb_cfg, 16 * 4, cudaMemcpyDeviceToHost, st_);
  cudaStreamSynchronize(st_);
  const cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) throw std::runtime_error(std::string("EngineGemma4::verify_device: ") + cudaGetErrorString(e));
  if (out_argmax) std::memcpy(out_argmax, h_pin_ + G4_PIN_AM, (size_t)M * 4);
  if (out_toks) std::memcpy(out_toks, h_pin_ + G4_PIN_IDS, (size_t)M * 4);
  if (top_ids) std::memcpy(top_ids, h_pin_ + G4_PIN_TI, (size_t)M * 32);
  if (top_vals) std::memcpy(top_vals, h_pinf_ + G4_PINF_TV, (size_t)M * 32);
  last_M_ = M;
}

void EngineGemma4::commit(int n_accept) {
  if (last_M_ <= 0 || n_accept < 0 || n_accept >= last_M_) {
    throw std::runtime_error("EngineGemma4::commit: n_accept out of range of the last verify pass");
  }
  if (pos_ + n_accept + 1 > max_ctx_) {
    throw std::runtime_error("EngineGemma4::commit: context overflow");
  }
  ++sh_epoch_;
  pos_ += n_accept + 1;
  launch_set_int(d_pos_, pos_, st_);
  cudaMemcpyAsync(d_toks_, d_next8_ + n_accept, 4, cudaMemcpyDeviceToDevice, st_);
  const int last_s0 = ((last_M_ - 1) / HM_) * HM_;
  if (n_accept >= last_s0) {
    const int src_row = n_accept - last_s0;
    if (src_row != 0) {
      cudaMemcpyAsync(logits_, logits_ + (size_t)src_row * V_, (size_t)V_ * sizeof(float),
                      cudaMemcpyDeviceToDevice, st_);
    }
  } else {
    lo_now_ = false;
    wk_now_ = false;
    head_rows(n_accept, 1, false, false, false);
  }
  last_M_ = 0;
}

void EngineGemma4::set_verify_tokens(const int32_t* ids, int first_row, int n) {
  if (first_row < 0 || n < 0 || first_row + n > kVerifyMax) throw std::runtime_error("set_verify_tokens: out of range");
  if (n == 0) return;
  if (!ids) throw std::runtime_error("set_verify_tokens: null ids");
  int32_t* stg = h_pin_ + G4_PIN_VT + 64 * (vt_slot_++ & 3);
  std::memcpy(stg, ids, (size_t)n * 4);
  cudaMemcpyAsync(d_toks_ + first_row, stg, (size_t)n * 4, cudaMemcpyHostToDevice, st_);
}

int32_t EngineGemma4::get_verify_token(int row) {
  if (row < 0 || row >= kVerifyMax) throw std::runtime_error("EngineGemma4::get_verify_token: row out of range");
  cudaMemcpyAsync(h_pin_ + G4_PIN_GT, d_toks_ + row, 4, cudaMemcpyDeviceToHost, st_);
  cudaStreamSynchronize(st_);
  return h_pin_[G4_PIN_GT];
}

void EngineGemma4::nll(const int32_t* ids, int n, float* out) {
  if (n < 2) return;
  if (!ids || !out || n - 1 > max_ctx_) throw std::runtime_error("EngineGemma4::nll: bad args or context overflow");
  reset();
  int done = 0;
  while (done < n - 1) {
    const int rem = (n - 1) - done;
    int m = std::min(HM_, rem);
    if (rem > HM_ && rem - m == 1) m -= 1;
    std::vector<int32_t> dummy(m);
    verify(ids + done, m, 0, dummy.data(), nullptr, nullptr, ids + done + 1, out + done);
    pos_ += m;
    done += m;
  }
  last_M_ = 0;
}

void EngineGemma4::logits(float* out) {
  cudaStreamSynchronize(st_);
  const int r = (last_M_ > 0 && last_M_ <= HM_) ? (last_M_ - 1) : 0;
  cudaMemcpy(out, logits_ + (size_t)r * V_, (size_t)V_ * 4, cudaMemcpyDeviceToHost);
}

void EngineGemma4::hidden_rows(int n, float* out) {
  if (n < 1 || n > Pmax_) throw std::runtime_error("hidden_rows: out of range");
  cudaStreamSynchronize(st_);
  cudaMemcpy(out, h_, (size_t)n * H_ * 4, cudaMemcpyDeviceToHost);
}

void EngineGemma4::logits_rows(int row0, int n, float* out) {
  if (row0 < 0 || n < 1 || row0 + n > HM_) throw std::runtime_error("logits_rows: out of range");
  cudaStreamSynchronize(st_);
  cudaMemcpy(out, logits_ + (size_t)row0 * V_, (size_t)n * V_ * 4, cudaMemcpyDeviceToHost);
}

int EngineGemma4::state_hash(uint64_t* out, int max_out) {
  if (!out || max_out < 1) {
    throw std::runtime_error("EngineGemma4::state_hash: invalid output buffer");
  }
  cudaStreamSynchronize(st_);
  auto fnv1a_raw = [](uint64_t h, const void* data, size_t nbytes) noexcept -> uint64_t {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < nbytes; ++i) {
      h ^= static_cast<uint64_t>(p[i]);
      h *= 1099511628211ULL;
    }
    return h;
  };
  int n = 0;
  out[n++] = static_cast<uint64_t>(pos_);
  if (n < max_out) {
    uint64_t h = 14695981039346656037ULL;
    h = fnv1a_raw(h, "gemma4", 6);
    const int32_t meta[3] = {pos_, V_, max_ctx_};
    h = fnv1a_raw(h, meta, sizeof(meta));
    if (pos_ > 0) {
      std::vector<float> buf(static_cast<size_t>(V_));
      logits(buf.data());
      h = fnv1a_raw(h, buf.data(), buf.size() * sizeof(float));
    }
    if (steer_.count() > 0) {
      const uint64_t sh = steer_.state_hash();
      h = fnv1a_raw(h, &sh, sizeof(sh));
    }
    out[n++] = h;
  }
  const cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) throw std::runtime_error(std::string("EngineGemma4::state_hash: ") + cudaGetErrorString(e));
  return n;
}

bool EngineGemma4::snap_alloc(SnapSlot& sl) {
  DevMemScope dm_scope(this);
  auto pin = [](auto** p, size_t bytes) {
    if (bytes == 0 || *p) return true;
    if (cudaMallocHost(p, bytes) != cudaSuccess) {
      *p = nullptr;
      cudaGetLastError();
      return false;
    }
    return true;
  };
  const size_t sl_bytes = (size_t)n_sliding_ * 2 * G4_SL_KVH * G4_SW * G4_SL_HD * sizeof(uint16_t);
  const size_t gl_bytes = (size_t)n_global_ * 2 * G4_GL_KVH * G4_ROTG4_RING_CAP * G4_GL_HD * sizeof(uint16_t);
  const size_t lg_bytes = (size_t)V_ * sizeof(float);
  const size_t bdr_bytes = (size_t)10 * 16 * 2048 * 256 * sizeof(uint16_t);
  bool ok = pin(&sl.sl_kv, sl_bytes) && pin(&sl.gl_ring, gl_bytes) && pin(&sl.logits, lg_bytes);
  if (ok && bdr_.on) ok = pin(&sl.bdr_ring, bdr_bytes);
  return ok;
}

void EngineGemma4::snap_free() {
  for (SnapSlot& sl : sh_slots_) {
    if (sl.sl_kv) cudaFreeHost(sl.sl_kv);
    if (sl.gl_ring) cudaFreeHost(sl.gl_ring);
    if (sl.bdr_ring) cudaFreeHost(sl.bdr_ring);
    if (sl.logits) cudaFreeHost(sl.logits);
    sl = SnapSlot{};
  }
  sh_slots_.clear();
}

int EngineGemma4::snap_best(int L) const {
  int b = -1;
  for (int i = 0; i < (int)sh_slots_.size(); ++i) {
    const int p = sh_slots_[(size_t)i].pos;
    if (p > 0 && p <= L && (b < 0 || p > sh_slots_[(size_t)b].pos)) b = i;
  }
  return b;
}

void EngineGemma4::snap_trim(int L) {
  for (SnapSlot& sl : sh_slots_) {
    if (sl.pos > L) sl.pos = -1;
  }
}

bool EngineGemma4::snap_grow() {
  if ((int)sh_slots_.size() >= sh_max_) return false;
  SnapSlot sl;
  if (snap_alloc(sl)) {
    sh_slots_.push_back(sl);
    return true;
  }
  if (sl.sl_kv) cudaFreeHost(sl.sl_kv);
  if (sl.gl_ring) cudaFreeHost(sl.gl_ring);
  if (sl.bdr_ring) cudaFreeHost(sl.bdr_ring);
  if (sl.logits) cudaFreeHost(sl.logits);
  sh_max_ = (int)sh_slots_.size();
  if (!sh_warned_) {
    std::fprintf(stderr, "[gemma4] prompt snapshots: pinned host memory for %d slot(s) only\n", sh_max_);
    sh_warned_ = true;
  }
  return false;
}

void EngineGemma4::snap_add_gap_cuts(int n, std::vector<int>& cuts, std::vector<int>& extra) {
  if (!sh_fill_gaps_ || !sh_sparse_ || n < sh_min_ || (int)cuts.size() >= sh_max_) return;
  const int required = (int)cuts.size();
  std::vector<int> anchors = cuts;
  const long long gap = std::max(4LL * std::min(sh_step_, 1024), (long long)sh_tail_);
  while ((int)anchors.size() < sh_max_) {
    int left = 0, best = 0, width = 0;
    for (size_t i = 0; i <= anchors.size(); ++i) {
      const int right = i < anchors.size() ? anchors[i] : n;
      const int mid = ((left + (right - left) / 2) / sh_step_) * sh_step_;
      if (right - left > width && mid - left >= gap && right - mid >= gap) {
        best = mid;
        width = right - left;
      }
      left = right;
    }
    if (!best) break;
    extra.push_back(best);
    anchors.insert(std::lower_bound(anchors.begin(), anchors.end(), best), best);
  }
  if (extra.empty()) return;
  const int wanted = required + (int)extra.size();
  while ((int)sh_slots_.size() < wanted && snap_grow()) {}
  extra.resize(std::min((int)extra.size(), std::max(0, (int)sh_slots_.size() - required)));
  cuts.insert(cuts.end(), extra.begin(), extra.end());
  std::sort(cuts.begin(), cuts.end());
}

bool EngineGemma4::snap_save_at(int n, bool extra) {
  if (n != pos_ || n < 1 || n > (int)sh_seq_.size()) {
    throw std::runtime_error("snap_save: the slot must be at the current position, inside the prompt ids");
  }
  if (sh_max_ < 1) return false;
  int pick = -1;
  for (int i = 0; i < (int)sh_slots_.size(); ++i) {
    if (sh_slots_[(size_t)i].pos == n) pick = i;
  }
  if (pick < 0) {
    for (int i = 0; i < (int)sh_slots_.size(); ++i) {
      if (sh_slots_[(size_t)i].pos < 0 && sh_slots_[(size_t)i].logits) { pick = i; break; }
    }
  }
  if (pick < 0 && snap_grow()) pick = (int)sh_slots_.size() - 1;
  if (pick < 0) {
    for (int i = 0; i < (int)sh_slots_.size(); ++i) {
      if (i == sh_last_ && sh_slots_.size() > 1) continue;
      const SnapSlot& s = sh_slots_[(size_t)i];
      if (extra && !s.extra) continue;
      if (pick < 0 || (s.extra != sh_slots_[pick].extra ? s.extra : s.tick < sh_slots_[pick].tick)) pick = i;
    }
  }
  if (pick < 0) return false;
  SnapSlot& sl = sh_slots_[(size_t)pick];
  if (!snap_alloc(sl)) { sl.pos = -1; return false; }

  if (n_sliding_ > 0 && sl_kv_pool_ && sl.sl_kv) {
    const int p0 = std::max(0, n - G4_SW);
    const int len = n - p0;
    const int n_heads = n_sliding_ * 2 * G4_SL_KVH;
    const size_t host_pitch = (size_t)G4_SW * G4_SL_HD * sizeof(uint16_t);
    const size_t dev_pitch = (size_t)G4_SW_RING * G4_SL_HD * sizeof(uint16_t);
    const int c1 = std::min(len, G4_SW - (p0 & (G4_SW - 1)));
    cudaMemcpy2DAsync(sl.sl_kv + (size_t)(p0 & (G4_SW - 1)) * G4_SL_HD, host_pitch,
                      sl_kv_pool_ + (size_t)(p0 & (G4_SW_RING - 1)) * G4_SL_HD, dev_pitch,
                      (size_t)c1 * G4_SL_HD * sizeof(uint16_t), (size_t)n_heads,
                      cudaMemcpyDeviceToHost, st_);
    const int c2 = len - c1;
    if (c2 > 0) {
      const int q2 = p0 + c1;
      cudaMemcpy2DAsync(sl.sl_kv, host_pitch,
                        sl_kv_pool_ + (size_t)(q2 & (G4_SW_RING - 1)) * G4_SL_HD, dev_pitch,
                        (size_t)c2 * G4_SL_HD * sizeof(uint16_t), (size_t)n_heads,
                        cudaMemcpyDeviceToHost, st_);
    }
  }
  if (n_global_ > 0 && gl_ring_pool_ && sl.gl_ring) {
    const size_t gl_bytes = (size_t)n_global_ * 2 * G4_GL_KVH * G4_ROTG4_RING_CAP * G4_GL_HD * sizeof(uint16_t);
    cudaMemcpyAsync(sl.gl_ring, gl_ring_pool_, gl_bytes, cudaMemcpyDeviceToHost, st_);
  }
  if (bdr_.on && bdr_ring_pool_ && sl.bdr_ring) {
    const size_t bdr_bytes = (size_t)10 * 16 * 2048 * 256 * sizeof(uint16_t);
    cudaMemcpyAsync(sl.bdr_ring, bdr_ring_pool_, bdr_bytes, cudaMemcpyDeviceToHost, st_);
  }
  const int r = (last_M_ > 0 && last_M_ <= HM_) ? (last_M_ - 1) : 0;
  cudaMemcpyAsync(sl.logits, logits_ + (size_t)r * V_, (size_t)V_ * sizeof(float), cudaMemcpyDeviceToHost, st_);
  cudaMemcpyAsync(h_pin_ + G4_PIN_GT, d_toks_, sizeof(int32_t), cudaMemcpyDeviceToHost, st_);
  cudaStreamSynchronize(st_);
  const cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) throw std::runtime_error(std::string("snap_save: ") + cudaGetErrorString(e));
  sl.front_tok = h_pin_[G4_PIN_GT];
  sl.pos = n;
  sl.max_dirty = n;
  sl.bdr_max_dirty = n;
  sl.tick = ++sh_tick_;
  sl.born = sl.tick;
  sl.extra = extra;
  return true;
}

void EngineGemma4::snap_load_slot(int i) {
  if (i < 0 || i >= (int)sh_slots_.size() || sh_slots_[(size_t)i].pos < 1) {
    throw std::runtime_error("snap_load: no snapshot");
  }
  SnapSlot& sl = sh_slots_[(size_t)i];
  if (bdr_.on && !sl.bdr_ring) {
    throw std::runtime_error("snap_load: the snapshot has no drafter state");
  }
  ++sh_epoch_;
  const int P = sl.pos;

  const int p0_sl = std::max(0, P - G4_SW);
  const int end_sl = std::min(P, sl.max_dirty - G4_SW_RING);
  if (n_sliding_ > 0 && sl_kv_pool_ && sl.sl_kv && end_sl > p0_sl) {
    const int len = end_sl - p0_sl;
    const int n_heads = n_sliding_ * 2 * G4_SL_KVH;
    const size_t host_pitch = (size_t)G4_SW * G4_SL_HD * sizeof(uint16_t);
    const size_t dev_pitch = (size_t)G4_SW_RING * G4_SL_HD * sizeof(uint16_t);
    const int c1 = std::min(len, G4_SW - (p0_sl & (G4_SW - 1)));
    cudaMemcpy2DAsync(sl_kv_pool_ + (size_t)(p0_sl & (G4_SW_RING - 1)) * G4_SL_HD, dev_pitch,
                      sl.sl_kv + (size_t)(p0_sl & (G4_SW - 1)) * G4_SL_HD, host_pitch,
                      (size_t)c1 * G4_SL_HD * sizeof(uint16_t), (size_t)n_heads,
                      cudaMemcpyHostToDevice, st_);
    const int c2 = len - c1;
    if (c2 > 0) {
      const int q2 = p0_sl + c1;
      cudaMemcpy2DAsync(sl_kv_pool_ + (size_t)(q2 & (G4_SW_RING - 1)) * G4_SL_HD, dev_pitch,
                        sl.sl_kv, host_pitch,
                        (size_t)c2 * G4_SL_HD * sizeof(uint16_t), (size_t)n_heads,
                        cudaMemcpyHostToDevice, st_);
    }
  }

  const int p0_gl = std::max(0, P - G4_SW);
  const int end_gl = std::min(P, sl.max_dirty - G4_ROTG4_RING_CAP);
  if (n_global_ > 0 && gl_ring_pool_ && sl.gl_ring && end_gl > p0_gl) {
    const int cnt = end_gl - p0_gl;
    const int n_heads = n_global_ * 2 * G4_GL_KVH;
    const size_t pitch = (size_t)G4_ROTG4_RING_CAP * G4_GL_HD * sizeof(uint16_t);
    const int s0 = p0_gl % G4_ROTG4_RING_CAP;
    const int c1 = std::min(cnt, G4_ROTG4_RING_CAP - s0);
    cudaMemcpy2DAsync(gl_ring_pool_ + (size_t)s0 * G4_GL_HD, pitch,
                      sl.gl_ring + (size_t)s0 * G4_GL_HD, pitch,
                      (size_t)c1 * G4_GL_HD * sizeof(uint16_t), (size_t)n_heads,
                      cudaMemcpyHostToDevice, st_);
    const int c2 = cnt - c1;
    if (c2 > 0) {
      cudaMemcpy2DAsync(gl_ring_pool_, pitch,
                        sl.gl_ring, pitch,
                        (size_t)c2 * G4_GL_HD * sizeof(uint16_t), (size_t)n_heads,
                        cudaMemcpyHostToDevice, st_);
    }
  }

  const int p0_bdr = std::max(0, P - 2048);
  const int end_bdr = std::min(P, sl.bdr_max_dirty - 2048);
  if (bdr_.on && bdr_ring_pool_ && sl.bdr_ring && end_bdr > p0_bdr) {
    const int cnt = end_bdr - p0_bdr;
    if (cnt >= 2048) {
      cudaMemcpyAsync(bdr_ring_pool_, sl.bdr_ring, (size_t)10 * 16 * 2048 * 256 * sizeof(uint16_t),
                      cudaMemcpyHostToDevice, st_);
    } else {
      const int n_heads = 10 * 16;
      const size_t pitch = (size_t)2048 * 256 * sizeof(uint16_t);
      const int s0 = p0_bdr & 2047;
      const int c1 = std::min(cnt, 2048 - s0);
      cudaMemcpy2DAsync(bdr_ring_pool_ + (size_t)s0 * 256, pitch,
                        sl.bdr_ring + (size_t)s0 * 256, pitch,
                        (size_t)c1 * 256 * sizeof(uint16_t), (size_t)n_heads,
                        cudaMemcpyHostToDevice, st_);
      const int c2 = cnt - c1;
      if (c2 > 0) {
        cudaMemcpy2DAsync(bdr_ring_pool_, pitch,
                          sl.bdr_ring, pitch,
                          (size_t)c2 * 256 * sizeof(uint16_t), (size_t)n_heads,
                          cudaMemcpyHostToDevice, st_);
      }
    }
  }

  cudaMemcpyAsync(logits_, sl.logits, (size_t)V_ * sizeof(float), cudaMemcpyHostToDevice, st_);
  h_pin_[G4_PIN_GT] = sl.front_tok;
  cudaMemcpyAsync(d_toks_, h_pin_ + G4_PIN_GT, sizeof(int32_t), cudaMemcpyHostToDevice, st_);
  pos_ = P;
  last_M_ = 0;
  wk_set_ = false;
  launch_set_int(d_pos_, pos_, st_);
  sl.max_dirty = P;
  sl.bdr_max_dirty = P;
  sl.tick = ++sh_tick_;
  sh_last_ = i;
  for (size_t j = 0; j < sh_slots_.size(); ++j) {
    if ((int)j != i && sh_slots_[j].pos > P) {
      sh_slots_[j].max_dirty = std::max(sh_slots_[j].max_dirty, sh_slots_[j].pos + G4_SW_RING);
      sh_slots_[j].bdr_max_dirty = std::max(sh_slots_[j].bdr_max_dirty, sh_slots_[j].pos + 2048);
    }
  }
  cudaStreamSynchronize(st_);
  const cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) throw std::runtime_error(std::string("snap_load: ") + cudaGetErrorString(e));
}

void EngineGemma4::set_capture(const int* layers, int n) {
  if (n < 0 || (n > 0 && !layers)) throw std::runtime_error("EngineGemma4::set_capture: bad args");
  drop_graphs();
  if (cap_) { cudaFree(cap_); cap_ = nullptr; }
  cap_layers_.assign(layers, layers + n);
  if (n > 0) cap_ = dz_g4<float>((size_t)n * Pmax_ * H_ * 4);
}

void EngineGemma4::capture_rows(int k, int n, float* out) {
  if (k < 0 || k >= (int)cap_layers_.size() || n < 1 || n > Pmax_) throw std::runtime_error("capture_rows: bad args");
  cudaStreamSynchronize(st_);
  cudaMemcpy(out, cap_ + (size_t)k * Pmax_ * H_, (size_t)n * H_ * 4, cudaMemcpyDeviceToHost);
}

void EngineGemma4::debug_hidden(const int32_t* ids, int n, int upto, int, float* out) {
  if (n < 1 || n > Pmax_ || upto < 0 || upto > nlayers_) throw std::runtime_error("debug_hidden: bad args");
  reset();
  for (int done = 0; done < n;) {
    const int m = std::min(Mmax_, n - done);
    cudaMemcpy(d_toks_, ids + done, (size_t)m * 4, cudaMemcpyHostToDevice);
    launch_set_int(d_pos_, pos_, st_);
    pass_body(m, false, upto, G4_HEAD_NONE, false, false);
    cudaStreamSynchronize(st_);
    cudaMemcpy(out + (size_t)done * H_, h_, (size_t)m * H_ * 4, cudaMemcpyDeviceToHost);
    pos_ += m;
    done += m;
  }
}

void EngineGemma4::set_suppress(const int32_t* ids, int n) {
  drop_graphs();
  if (n <= 0 || !ids) { suppress_on_ = false; return; }
  if (!suppressed_) suppressed_ = dz_g4<uint8_t>((size_t)V_);
  std::vector<uint8_t> mask((size_t)V_, 0);
  for (int i = 0; i < n; ++i) if (ids[i] >= 0 && ids[i] < V_) mask[(size_t)ids[i]] = 1;
  cudaMemcpy(suppressed_, mask.data(), (size_t)V_, cudaMemcpyHostToDevice);
  suppress_on_ = true;
}

void EngineGemma4::steer_add(const std::string& raw_spec) {
  cudaStreamSynchronize(st_);
  drop_graphs();
  steer_.add_spec(raw_spec, LH_, nlayers_, st_, std::max(Pmax_, 512));
  if (steer_.has_any() && !steer_buf_) {
    const size_t bytes = (size_t)Pmax_ * (size_t)LH_ * sizeof(float);
    const cudaError_t e = cudaMalloc(&steer_buf_, bytes);
    if (e != cudaSuccess) {
      steer_.clear();
      snap_drop();
      live_drop();
      ++sh_epoch_;
      throw std::runtime_error(std::string("EngineGemma4::steer_add: ") + cudaGetErrorString(e));
    }
  }
  snap_drop();
  live_drop();
  ++sh_epoch_;
}

void EngineGemma4::steer_clear() noexcept {
  if (st_) (void)cudaStreamSynchronize(st_);
  drop_graphs();
  steer_.clear();
  snap_drop();
  live_drop();
  ++sh_epoch_;
  if (steer_buf_) {
    (void)cudaFree(steer_buf_);
    steer_buf_ = nullptr;
  }
}

size_t EngineGemma4::steer_vram_bytes() const noexcept {
  return steer_.vram_bytes() + (steer_buf_ ? (size_t)Pmax_ * (size_t)LH_ * sizeof(float) : 0u);
}

void EngineGemma4::apply_steer_site(int layer, bool is_ffn, int M) {
  if (M <= 0) return;
  if (M == 1) {
    if (is_ffn) steer_.apply_ffn<float>(layer, h_, 1, st_);
    else steer_.apply_attn<float>(layer, h_, 1, st_);
    return;
  }
  const size_t row_bytes = (size_t)LH_ * sizeof(float);
  const size_t h_pitch = (size_t)H_ * sizeof(float);
  cudaMemcpy2DAsync(steer_buf_, row_bytes, h_, h_pitch, row_bytes, (size_t)M, cudaMemcpyDeviceToDevice, st_);
  if (is_ffn) steer_.apply_ffn<float>(layer, steer_buf_, M, st_);
  else steer_.apply_attn<float>(layer, steer_buf_, M, st_);
  cudaMemcpy2DAsync(h_, h_pitch, steer_buf_, row_bytes, row_bytes, (size_t)M, cudaMemcpyDeviceToDevice, st_);
}

void EngineGemma4::abort_prefill_cancelled(const char* where) {
  (void)cudaStreamSynchronize(st_);
  live_drop();
  last_M_ = 0;
  wk_set_ = false;
  ++sh_epoch_;
  launch_set_int(d_pos_, pos_, st_);
  (void)cudaStreamSynchronize(st_);
  throw std::runtime_error(std::string("EngineGemma4::") + where + " cancelled");
}

void EngineGemma4::set_opt(int key, int value) {
  if (key == 6) {
    if (value != opt_lo_) drop_graphs();
    opt_lo_ = value;
  } else if (key == 10) {
    const double t = value / 1000.0;
    const int ns = value > 0 ? 1 : 0;
    if (ns != smp_) drop_graphs();
    smp_ = ns;
    smp_p_.temp = ns ? t : 1.0;
    bdr_.cpl_pm = ns ? value : -1;
    cudaStreamSynchronize(st_);
    cudaMemcpy(d_smp_, &smp_p_, sizeof(Q35SmpParams), cudaMemcpyHostToDevice);
  } else if (key == 11) {
    if (value <= 0 || value > 1000) throw std::runtime_error("set_opt: top-p x 1000 must be 1..1000");
    smp_p_.top_p = value / 1000.0;
    cudaStreamSynchronize(st_);
    cudaMemcpy(d_smp_, &smp_p_, sizeof(Q35SmpParams), cudaMemcpyHostToDevice);
  } else if (key == 12) {
    smp_p_.top_k = std::max(1, std::min(Q35_SMP_K, value));
    cudaStreamSynchronize(st_);
    cudaMemcpy(d_smp_, &smp_p_, sizeof(Q35SmpParams), cudaMemcpyHostToDevice);
  } else if (key == 13) {
    smp_p_.seed = (unsigned long long)(uint32_t)value;
    cudaStreamSynchronize(st_);
    cudaMemcpy(d_smp_, &smp_p_, sizeof(Q35SmpParams), cudaMemcpyHostToDevice);
  } else if (key == 16) {
    if (value != 2 && value != 3) throw std::runtime_error("set_opt: SMP version must be 2 or 3");
    smp_p_.version = value;
    cudaStreamSynchronize(st_);
    cudaMemcpy(d_smp_, &smp_p_, sizeof(Q35SmpParams), cudaMemcpyHostToDevice);
  } else if (key == 20) {
    bdr_.cpl_pm = value;
  } else if (key == 24) {
    if (value && !bdr_.on) throw std::runtime_error("set_opt 24: HCAP needs block drafter");
    if (value != bdr_.hb_on) drop_graphs();
    bdr_.hb_on = value;
  } else if (key == 29) {
    if (value < 0 || value > 1000) throw std::runtime_error("set_opt 29: min-p x 1000 must be 0..1000");
    smp_p_.min_p = value / 1000.0;
    cudaStreamSynchronize(st_);
    cudaMemcpy(d_smp_, &smp_p_, sizeof(Q35SmpParams), cudaMemcpyHostToDevice);
  } else if (key == 30) {
    if (value && !bdr_.sk_a) throw std::runtime_error("set_opt 30: no SHEAD loaded");
    for (auto& row : bdr_.sgraph) for (cudaGraphExec_t& ge : row) if (ge) { cudaGraphExecDestroy(ge); ge = nullptr; }
    bdr_.sk_m = value;
  } else if (key == 31) {
    // exact wide is always on in EngineGemma4
  } else if (key == 38) {
    wide_mask_ = wide_ok_ ? (value & 7) : 0;
  } else if (key >= 39 && key <= 42) {
    wide_t_us_[key - 39] = std::max(0, value);
  }
}

void EngineGemma4::hcap_cfg(int* out16) const {
  std::memcpy(out16, h_pin_ + G4_PIN_HB, 16 * 4);
}

void EngineGemma4::lfrow_table(const uint8_t* tab48) {
  uint8_t t[128] = {};
  std::memcpy(t, tab48, 48);
  for (int r = 0; r < 16; ++r) {
    if (r == 0) t[64 + r] = 0xffu;
    else if (t[32 + r] != 0) t[64 + r] = (uint8_t)(t[r] > 0 ? t[r] - 1 : 0);
    else if (t[r] == r) t[64 + r] = (uint8_t)(r - 1);
    else t[64 + r] = 0xffu;
  }
  std::memcpy(h_wk_, t, 128);
  cudaMemcpyAsync(d_wk_, h_wk_, 128, cudaMemcpyHostToDevice, st_);
  wk_set_ = true;
}

void EngineGemma4::lfrow_device_table() {
  wk_set_ = true;  // d_wk_ already populated on device by launch_g4_bdr_hcap
}

void EngineGemma4::lfrow_promote(int src, int dst) {
  if (src == dst) return;
  if (src < 0 || src >= Mmax_ || dst < 0 || dst >= Mmax_ || pos_ + src >= max_ctx_ || pos_ + dst >= max_ctx_) {
    throw std::runtime_error("EngineGemma4::lfrow_promote: row out of range");
  }
  snap_note_dirty(pos_ + std::max(src, dst) + 1);
  launch_g4_kv_promote(d_promote_, nlayers_, cap_, (int)cap_layers_.size(), Pmax_,
                       d_next8_, d_toks_, pos_, src, dst, st_);
}

void EngineGemma4::prepare_wide(int max_rows) {
  if (!wide_ok_ || max_rows <= HM_ || !wide_mask_) return;
  cudaStreamSynchronize(st_);
  for (int M : {32, 48, 64}) {
    if (M > max_rows) continue;
    if (!(wide_mask_ & (M == 32 ? 1 : (M == 48 ? 2 : 4)))) continue;
    wk_now_ = false;
    const int key = M * 64 + G4_HEAD_ALL * 8 + 2 + (smp_ ? (1 << 20) : 0) + (suppress_on_ ? (1 << 21) : 0);
    if (pgraph_.count(key)) continue;
    cudaGraph_t g; cudaGraphExec_t ge;
    cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal);
    pass_body(M, false, nlayers_, G4_HEAD_ALL, true, false);
    cudaStreamEndCapture(st_, &g);
    if (cudaGraphInstantiate(&ge, g, 0) != cudaSuccess) throw std::runtime_error("prepare_wide: instantiate failed");
    cudaGraphDestroy(g);
    pgraph_.emplace(key, ge);
  }
}

void EngineGemma4::time_cycle(const int32_t* ids, int M, int iters, float* ms) {
  const int p0 = pos_;
  if (!ids || !ms || M < 1 || M > Mmax_ || iters < 1 || iters > 4096) throw std::runtime_error("time_cycle: bad args");
  if (p0 < 1 || p0 + M > max_ctx_) throw std::runtime_error("time_cycle: read a prompt first");
  using clk = std::chrono::steady_clock;
  std::vector<int32_t> am((size_t)M), ti((size_t)M * 8);
  std::vector<clk::time_point> t((size_t)iters + 1);
  for (int i = 0; i < iters; ++i) {
    t[(size_t)i] = clk::now();
    verify(ids, M, 1, am.data(), ti.data(), nullptr);
    commit(M - 1);
    if (bdr_.on) { if (M > HM_) bdraft_ctx(0, M, p0); else bdraft_step(M, p0, 0, 1); }
    pos_ = p0; launch_set_int(d_pos_, pos_, st_);
  }
  cudaStreamSynchronize(st_);
  t[(size_t)iters] = clk::now();
  for (int i = 0; i < iters; ++i) ms[i] = (float)std::chrono::duration<double, std::milli>(t[(size_t)i + 1] - t[(size_t)i]).count();
}

int EngineGemma4::wide_state(int32_t* out, int n) const {
  size_t fr = 0, tot = 0; cudaMemGetInfo(&fr, &tot);
  int32_t v[32] = {};
  v[0] = 1; v[1] = code_arch_; v[2] = cc_; v[3] = m_.sm_count; v[4] = wide_ok_ ? 1 : 0;
  v[5] = 1; v[6] = 64; v[7] = wide_mask(); v[8] = wide_pref_; v[9] = 1;
  for (int i = 0; i < 4; ++i) v[10 + i] = wide_t_us_[i];
  v[14] = (int32_t)(fr >> 20); v[15] = (int32_t)(tot >> 20);
  v[16] = pci_[0]; v[17] = pci_[1]; v[18] = pci_[2];
  for (int i = 0; i < 4; ++i) { uint32_t w = 0; for (int b = 0; b < 4; ++b) w = (w << 8) | uuid_[4 * i + b]; v[19 + i] = (int32_t)w; }
  v[23] = 0; v[24] = sass_arch_; v[25] = 0; v[26] = bdr_.on ? 1 : 0;
  const int k = std::max(0, std::min(n, 27));
  for (int i = 0; i < k; ++i) out[i] = v[i];
  return k;
}

float EngineGemma4::time_verify(int M, int, int iters) {
  if (M < 1 || M > Mmax_ || pos_ + M > max_ctx_ || iters < 1) throw std::runtime_error("EngineGemma4::time_verify: bad M or iters");
  std::vector<int32_t> ids(M, 2), am(M);
  verify(ids.data(), M, 1, am.data(), nullptr, nullptr);
  using clk = std::chrono::steady_clock;
  const auto t0 = clk::now();
  for (int i = 0; i < iters; ++i) verify(ids.data(), M, 1, am.data(), nullptr, nullptr);
  cudaStreamSynchronize(st_);
  last_M_ = 0;
  return (float)(std::chrono::duration<double, std::milli>(clk::now() - t0).count() / std::max(1, iters));
}

// ---------------- Block Drafter (Gemma 4 31B speculator) ----------------
void EngineGemma4::load_draft(const std::string& path, const std::string&) {
  load_bdraft(path);
}

void EngineGemma4::load_bdraft(const std::string& path) {
  DevMemScope dm_scope(this);
  bdr_.c.open(path);
  if (bdr_.c.model.arch != "gemma4_bdraft2") {
    throw std::runtime_error("EngineGemma4::load_bdraft: expected gemma4_bdraft2 container: " + path);
  }
  const json& J = bdr_.c.raw.at("model");
  bdr_.mask_id = J.value("mask_token_id", 4);
  if (J.contains("target_layer_ids")) {
    const auto& tl = J.at("target_layer_ids");
    if (tl.size() != 5) throw std::runtime_error("load_bdraft: expected 5 target_layer_ids");
    for (int k = 0; k < 5; ++k) bdr_.tap_layers[k] = tl[k].get<int>();
  }

  static const char* FN[9] = {"q", "k", "v", "o", "gate", "up", "down", "akp", "mkp"};
  auto mk = [&](const std::string& name) {
    DevTensor t = up(name, 0, &bdr_.c);
    t.part = reinterpret_cast<float*>(dz_g4<long long>((size_t)16 * t.dev.N * sizeof(long long)));
    return t;
  };
  bdr_.fc = mk("bdraft2.fc");
  for (int i = 0; i < 5; ++i) {
    for (int k = 0; k < 9; ++k) bdr_.L[i][k] = mk("bdraft2.layers." + std::to_string(i) + "." + FN[k]);
  }
  bdr_.hnorm = vec("bdraft2.hidden_norm", G4_H, &bdr_.c);
  bdr_.fnorm = vec("bdraft2.norm", G4_H, &bdr_.c);
  const size_t bdr_stride = (size_t)16 * 2048 * 256;
  bdr_ring_pool_ = dz_g4<uint16_t>((size_t)10 * bdr_stride * sizeof(uint16_t));
  for (int i = 0; i < 5; ++i) {
    const std::string pf = "bdraft2.layers." + std::to_string(i) + ".";
    bdr_.ln1[i] = vec(pf + "ln1", G4_H, &bdr_.c);
    bdr_.ln2[i] = vec(pf + "ln2", G4_H, &bdr_.c);
    bdr_.qn[i] = vec(pf + "q_norm", 256, &bdr_.c);
    bdr_.kn[i] = vec(pf + "k_norm", 256, &bdr_.c);
    bdr_.abase[i] = vec(pf + "abase", 4 * G4_H, &bdr_.c);
    bdr_.mbase[i] = vec(pf + "mbase", 4 * G4_H, &bdr_.c);
    bdr_.rk[i] = bdr_ring_pool_ + (size_t)(2 * i) * bdr_stride;
    bdr_.rv[i] = bdr_ring_pool_ + (size_t)(2 * i + 1) * bdr_stride;
  }
  bdr_.hp = vec("bdraft2.sel.hp", (size_t)256 * G4_H, &bdr_.c);
  bdr_.pc = vec("bdraft2.sel.pred", (size_t)V_ * 256, &bdr_.c);
  bdr_.sc = vec("bdraft2.sel.succ", (size_t)V_ * 256, &bdr_.c);
  bdr_.signs = bdr_.fc.signs_in;

  bdr_.qx = dz_g4<int8_t>((size_t)16 * 5 * G4_H);
  bdr_.alpha = dz_g4<float>((size_t)16 * 55 * 4);
  bdr_.us = dz_g4<float>(16 * 4);
  bdr_.yfc = dz_g4<float>((size_t)16 * G4_H * 4);
  bdr_.x1 = dz_g4<float>((size_t)BDR_B * G4_H * 4);
  bdr_.h = dz_g4<float>((size_t)BDR_B * G4_H * 4);
  bdr_.dyn = dz_g4<float>((size_t)BDR_B * 1344 * 4);
  bdr_.yq = dz_g4<float>((size_t)BDR_B * 8192 * 4);
  bdr_.yk = dz_g4<float>((size_t)16 * 4096 * 4);
  bdr_.yv = dz_g4<float>((size_t)16 * 4096 * 4);
  bdr_.apart = dz_g4<float>(g4_bdr_attn_part_bytes());
  bdr_.hf = dz_g4<float>((size_t)BDR_J * G4_H * 4);
  bdr_.lg = dz_g4<float>((size_t)BDR_J * V_ * 4);
  bdr_.hacc = dz_g4<long long>((size_t)BDR_B * V_ * sizeof(long long));
  bdr_.tval = dz_g4<float>(BDR_J * 16 * 4);
  bdr_.tidx = dz_g4<int>(BDR_J * 16 * 4);
  bdr_.hpv = dz_g4<float>(BDR_J * 256 * 4);
  bdr_.tcv = dz_g4<float>(BDR_J * bdr_topk_cand() * 4);
  bdr_.tci = dz_g4<int>(BDR_J * bdr_topk_cand() * 4);
  bdr_.ids = dz_g4<int>(BDR_B * 4);
  bdr_.pos = dz_g4<int>(4);
  bdr_.cpos = dz_g4<int>(4);
  bdr_.out = dz_g4<int>(BDR_B * 4);
  bdr_.cpl = dz_g4<int>(4);
  launch_set_int(bdr_.cpl, -1, st_);

  set_capture(bdr_.tap_layers, 5);

  // Optional SHEAD001 head (off by default on Gemma 4: target LNORD 3-bit lm_head is already in VRAM,
  // costs 0 extra memory vs +1.62 GB, and doubles block-drafter acceptance on 262k vocab).
  {
    const char* s = std::getenv("YSKN_BDR_SHEAD");
    const char* m = std::getenv("YSKN_BDR_SHEAD_M");
    const bool off = !s || !s[0] || std::strcmp(s, "0") == 0;
    const int M = (m && m[0]) ? std::atoi(m) : 512;
    std::string fn = off ? std::string() : std::string(s);
    if (!fn.empty() && M > 0) {
      std::FILE* tf = yskn::core::fopen_utf8(fn.c_str(), "rb");
      if (tf) {
        std::fclose(tf);
        size_t fr = 0, tot = 0; cudaMemGetInfo(&fr, &tot);
        const size_t need = (size_t)BDR_SHEAD_R * G4_H * 4 + (size_t)V_ * (BDR_SHEAD_R + G4_H + 8) + ((size_t)2 << 30);
        if (fr >= need) {
          try { load_shead(fn.c_str()); bdr_.sk_m = M; }
          catch (const std::exception& ex) { free_shead(); cudaGetLastError(); std::fprintf(stderr, "[gemma4] SHEAD skipped: %s\n", ex.what()); }
        } else {
          std::fprintf(stderr, "[gemma4] SHEAD skipped: %.1f GB free, %.1f GB needed (using target head)\n", fr / 1e9, need / 1e9);
        }
      }
    }
  }

  // Multi-branch tree HCAP tables
  {
    bdr_.alt = dz_g4<int>(BDR_B * 4);
    bdr_.alt3 = dz_g4<int>(BDR_B * 4);
    bdr_.marg = dz_g4<float>(BDR_B * 4);
    bdr_.hb_cfg = dz_g4<int>(16 * 4);
    bdr_.hb_go = dz_g4<int>(4);
    #include "hcap_tables.inc"
    std::vector<float> tb;
    tb.insert(tb.end(), HB_EDGES, HB_EDGES + 11);
    tb.insert(tb.end(), HB_PI, HB_PI + 84);
    tb.insert(tb.end(), HB_RHO, HB_RHO + 84);
    tb.insert(tb.end(), HB_RHO3, HB_RHO3 + 84);
    bdr_.hb_tab = dz_g4<float>(tb.size() * 4);
    cudaMemcpy(bdr_.hb_tab, tb.data(), tb.size() * 4, cudaMemcpyHostToDevice);
    const char* h = std::getenv("YSKN_HCAP");
    bdr_.hb_on = (h && h[0]) ? std::atoi(h) : 1;
  }

  bdr_.on = true;
  cudaStreamSynchronize(st_);
  const cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) throw std::runtime_error(std::string("EngineGemma4::load_bdraft: ") + cudaGetErrorString(e));
  size_t fr = 0, tot = 0; cudaMemGetInfo(&fr, &tot);
  std::fprintf(stderr, "[gemma4] block drafter loaded (taps [%d,%d,%d,%d,%d], mask %d, SHEAD M=%d, HCAP=%d), free %.1f / %.1f GB\n",
               bdr_.tap_layers[0], bdr_.tap_layers[1], bdr_.tap_layers[2], bdr_.tap_layers[3], bdr_.tap_layers[4],
               bdr_.mask_id, bdr_.sk_m, bdr_.hb_on, fr / 1e9, tot / 1e9);
}

void EngineGemma4::load_shead(const char* path) {
  DevMemScope dm_scope(this);
  std::FILE* f = yskn::core::fopen_utf8(path, "rb");
  if (!f) throw std::runtime_error(std::string("SHEAD: cannot open ") + path);
  // RTX Spark: drop the file (1.4 GB) from the page cache once it is on the GPU (devmem.hpp, drop_file_cache).
#if defined(_WIN32)
  struct Closer { std::FILE* f; ~Closer() { std::fclose(f); } } closer{f};
#else
  struct Closer { std::FILE* f; ~Closer() { drop_file_cache(fileno(f)); std::fclose(f); } } closer{f};
#endif
  char magic[8]; int32_t hd[4];
  if (std::fread(magic, 1, 8, f) != 8 || std::memcmp(magic, "SHEAD001", 8) != 0 || std::fread(hd, 4, 4, f) != 4) {
    throw std::runtime_error("SHEAD: bad header");
  }
  if (hd[0] != V_ || hd[1] != G4_H || hd[2] != BDR_SHEAD_R) {
    throw std::runtime_error("SHEAD: (V, H, R) mismatch");
  }
  const size_t V = (size_t)V_, R = BDR_SHEAD_R, H = G4_H, BUF = (size_t)16 << 20;
  char* buf = nullptr;
  if (cudaMallocHost(&buf, BUF) != cudaSuccess || !buf) throw std::runtime_error("SHEAD: pinned alloc failed");
  struct Pin { char* p; ~Pin() { cudaFreeHost(p); } } pin{buf};
  auto alloc_rd = [&](size_t bytes) {
    void* dst = dz_g4<char>(bytes);
    for (size_t done = 0; done < bytes;) {
      const size_t n = std::min(BUF, bytes - done);
      if (std::fread(buf, 1, n, f) != n) throw std::runtime_error("SHEAD: truncated");
      cudaMemcpy(static_cast<char*>(dst) + done, buf, n, cudaMemcpyHostToDevice);
      done += n;
    }
    return dst;
  };
  bdr_.sk_bt = static_cast<float*>(alloc_rd(R * H * 4));
  bdr_.sk_a = static_cast<int8_t*>(alloc_rd(V * R));
  bdr_.sk_as = static_cast<float*>(alloc_rd(V * 4));
  bdr_.sk_w = static_cast<int8_t*>(alloc_rd(V * H));
  bdr_.sk_ws = static_cast<float*>(alloc_rd(V * 4));
  bdr_.sk_q = dz_g4<float>((BDR_J + 1) * R * 4);
  bdr_.sk_s = dz_g4<float>((BDR_J + 1) * V * 4);
  bdr_.sk_hist = dz_g4<unsigned>((size_t)BDR_SHEAD_HIST * 4);
  bdr_.sk_thr = dz_g4<int>(4 * BDR_J * 4);
  bdr_.sk_ci = dz_g4<int>((size_t)BDR_J * BDR_SHEAD_CAP * 4);
  bdr_.sk_cv = dz_g4<float>((size_t)BDR_J * BDR_SHEAD_CAP * 4);
  bdr_.sk_grid = g4_bdr_shead_grid();
  cudaDeviceSynchronize();
}

void EngineGemma4::free_shead() {
  for (void* p : {(void*)bdr_.sk_bt, (void*)bdr_.sk_a, (void*)bdr_.sk_as, (void*)bdr_.sk_w, (void*)bdr_.sk_ws,
                  (void*)bdr_.sk_q, (void*)bdr_.sk_s, (void*)bdr_.sk_hist, (void*)bdr_.sk_thr, (void*)bdr_.sk_ci, (void*)bdr_.sk_cv}) {
    if (p) cudaFree(p);
  }
  bdr_.sk_bt = bdr_.sk_as = bdr_.sk_ws = bdr_.sk_q = bdr_.sk_s = bdr_.sk_cv = nullptr;
  bdr_.sk_a = bdr_.sk_w = nullptr; bdr_.sk_hist = nullptr; bdr_.sk_thr = bdr_.sk_ci = nullptr;
  bdr_.sk_m = 0; bdr_.sk_grid = 0;
}

void EngineGemma4::bdr_gemv(std::initializer_list<DevTensor*> ts, int M) {
  GemvLaunch P{}; P.M = M; P.stage_bytes = 0;
  for (DevTensor* t : ts) {
    const int ctas = (t->dev.N / 64 + GEMV_WARPS - 1) / GEMV_WARPS;
    P.seg[P.n_seg] = GemvSeg{t->dev, t->part, P.n_ctas};
    P.max_workers = std::max(P.max_workers, t->dev.n_workers);
    P.n_seg++; P.n_ctas += ctas;
  }
  P.qx = bdr_.qx; P.alpha = bdr_.alpha; P.xsum = 1; P.us_out = bdr_.us;
  P.lo = (!gpu_volta_path() && M <= 8) ? 1 : 0;
  launch_lnord(P, st_);
}

void EngineGemma4::bdr_ctx_rows(const float*, int row0, int m) {
  auto acc = [](DevTensor& t) { return reinterpret_cast<long long*>(t.part); };
  const int lo = (!gpu_volta_path() && m <= 8) ? 1 : 0;
  launch_g4_bdr_a8_cap(cap_, Pmax_, row0, bdr_.signs, bdr_.qx, bdr_.alpha, lo, m, st_);
  bdr_gemv({&bdr_.fc}, m);
  launch_g4_bdr_post(acc(bdr_.fc), bdr_.us, bdr_.fc.tau, G4_H, bdr_.yfc, G4_H, m, st_);
  launch_g4_bdr_a8n(bdr_.yfc, G4_H, eps_, bdr_.hnorm, bdr_.signs, nullptr, bdr_.qx, bdr_.alpha, lo, m, st_);
  for (int i = 0; i < 5; ++i) {
    DevTensor* L = bdr_.L[i];
    bdr_gemv({&L[1], &L[2]}, m);
    launch_g4_bdr_kv_ring(acc(L[1]), acc(L[2]), bdr_.us, L[1].tau, L[2].tau, bdr_.kn[i], bdr_.cpos, eps_, bdr_.rk[i], bdr_.rv[i], m, st_);
  }
}

void EngineGemma4::bdraft_ctx(int row0, int n, int pos0) {
  if (!bdr_.on) return;
  if (row0 < 0 || n < 0 || (n > 0 && (row0 + n > Pmax_ || pos0 < 0 || pos0 + n > max_ctx_))) {
    throw std::runtime_error("EngineGemma4::bdraft_ctx: bad context range");
  }
  ++sh_epoch_;
  if (n > 0) snap_note_bdr_dirty(pos0 + n);
  for (int s = 0; s < n; s += 16) {
    launch_set_int(bdr_.cpos, pos0 + s, st_);
    bdr_ctx_rows(nullptr, row0 + s, std::min(16, n - s));
  }
}

void EngineGemma4::bdr_block(int rows) {
  if (rows < 2 || rows > BDR_B) throw std::runtime_error("g4_bdraft: rows must be 2..BDR_B");
  const int R = rows, J = rows - 1;
  const int lo_r = (!gpu_volta_path() && R <= 8) ? 1 : 0, lo_j = (!gpu_volta_path() && J <= 8) ? 1 : 0;
  auto acc = [](DevTensor& t) { return reinterpret_cast<long long*>(t.part); };

  launch_bdr_block_ids(d_toks_, bdr_.mask_id, bdr_.ids, R, st_);
  launch_g4_bdr_embed(emb_codes_, emb_K_, emb_lut_, emb_sc_, emb_sg_, bdr_.ids, bdr_.h, R, st_);

  for (int i = 0; i < 5; ++i) {
    DevTensor* L = bdr_.L[i];
    launch_g4_bdr_a8n(bdr_.h, G4_H, eps_, bdr_.ln1[i], bdr_.signs, bdr_.x1, bdr_.qx, bdr_.alpha, lo_r, R, st_);
    bdr_gemv({&L[7]}, R);
    launch_g4_bdr_dynconv_a8(acc(L[7]), bdr_.us, L[7].tau, bdr_.dyn, bdr_.x1, bdr_.abase[i], bdr_.signs, bdr_.qx, bdr_.alpha, lo_r, R, st_);
    bdr_gemv({&L[0], &L[1], &L[2]}, R);
    launch_g4_bdr_qkv_post(acc(L[0]), acc(L[1]), acc(L[2]), bdr_.us, L[0].tau, L[1].tau, L[2].tau,
                           bdr_.qn[i], bdr_.kn[i], bdr_.pos, eps_, bdr_.yq, bdr_.yk, bdr_.yv, R, st_);
    launch_g4_bdr_attn_part(bdr_.yq, bdr_.yk, bdr_.yv, bdr_.rk[i], bdr_.rv[i], bdr_.pos, R, bdr_.apart, st_);
    launch_g4_bdr_attn_comb_a8(bdr_.apart, bdr_.signs, bdr_.qx, bdr_.alpha, lo_r, R, st_);
    bdr_gemv({&L[3]}, R);
    launch_g4_bdr_post_conv_res(acc(L[3]), bdr_.us, L[3].tau, bdr_.dyn, bdr_.abase[i] + 2 * G4_H, R, bdr_.h, st_);

    launch_g4_bdr_a8n(bdr_.h, G4_H, eps_, bdr_.ln2[i], bdr_.signs, bdr_.x1, bdr_.qx, bdr_.alpha, lo_r, R, st_);
    bdr_gemv({&L[8]}, R);
    launch_g4_bdr_dynconv_a8(acc(L[8]), bdr_.us, L[8].tau, bdr_.dyn, bdr_.x1, bdr_.mbase[i], bdr_.signs, bdr_.qx, bdr_.alpha, lo_r, R, st_);
    bdr_gemv({&L[4], &L[5]}, R);
    launch_g4_bdr_glu_a8(acc(L[4]), acc(L[5]), bdr_.us, L[4].tau, L[5].tau, G4_FFN, bdr_.signs, bdr_.qx, bdr_.alpha, lo_r, R, st_);
    bdr_gemv({&L[6]}, R);
    launch_g4_bdr_post_conv_res(acc(L[6]), bdr_.us, L[6].tau, bdr_.dyn, bdr_.mbase[i] + 2 * G4_H, R, bdr_.h, st_);
  }

  launch_g4_bdr_a8n(bdr_.h + G4_H, G4_H, eps_, bdr_.fnorm, bdr_.signs, bdr_.hf, bdr_.qx, bdr_.alpha, lo_j, J, st_);
  if (bdr_.sk_m > 0) {
    launch_g4_bdr_shead(bdr_.hf, bdr_.sk_bt, bdr_.sk_a, bdr_.sk_as, bdr_.sk_w, bdr_.sk_ws, V_, bdr_.sk_m, bdr_.sk_grid,
                        bdr_.sk_q, bdr_.sk_s, bdr_.sk_hist, bdr_.sk_thr, bdr_.sk_ci, bdr_.sk_cv, bdr_.tval, bdr_.tidx, J, st_);
  } else {
    GemvLaunch P{}; P.M = J; P.stage_bytes = 0;
    P.seg[0] = GemvSeg{head_.dev, reinterpret_cast<float*>(bdr_.hacc), 0};
    P.seg[0].t.n_workers = (head_.nw_big > 0) ? head_.nw_big : 2;
    P.n_seg = 1;
    P.n_ctas = (head_.dev.N / 64 + GEMV_WARPS - 1) / GEMV_WARPS;
    P.max_workers = P.seg[0].t.n_workers;
    P.qx = bdr_.qx; P.alpha = bdr_.alpha; P.xsum = 1; P.us_out = bdr_.us;
    P.lo = lo_j;
    launch_lnord(P, st_);
    launch_g4_bdr_post(bdr_.hacc, bdr_.us, head_.tau, V_, bdr_.lg, V_, J, st_);
    launch_bdr_topk16(bdr_.lg, V_, bdr_.tval, bdr_.tidx, J, bdr_.tcv, bdr_.tci, st_);
  }
  launch_g4_bdr_hproj(bdr_.hf, bdr_.hp, bdr_.hpv, J, st_);
  launch_bdr_select(bdr_.hpv, bdr_.tval, bdr_.tidx, bdr_.pc, bdr_.sc, d_toks_, bdr_.out, d_smp_, bdr_.cpl, bdr_.pos, J, st_,
                    bdr_.alt, bdr_.marg, bdr_.alt3);
  if (bdr_.hb_on) {
    launch_g4_bdr_hcap(bdr_.hpv, bdr_.tval, bdr_.tidx, bdr_.pc, bdr_.sc, d_toks_, bdr_.alt, bdr_.alt3, bdr_.marg,
                       bdr_.hb_tab, d_wk_, bdr_.hb_cfg, bdr_.cpl, bdr_.hb_go, J, st_);
  }
}

void EngineGemma4::bdraft_draft(int use_graph) { bdraft_step(0, 0, 1, use_graph); }

void EngineGemma4::bdraft_step(int n_ctx, int pos_ctx, int draft, int use_graph) {
  if (!bdr_.on) throw std::runtime_error("bdraft_step: no drafter loaded");
  constexpr int kSgraphCtxCap = (int)(sizeof(bdr_.sgraph) / sizeof(bdr_.sgraph[0]));
  constexpr int kSgraphDraftCap = (int)(sizeof(bdr_.sgraph[0]) / sizeof(bdr_.sgraph[0][0]));
  static_assert(kSgraphCtxCap == 17 && kSgraphDraftCap == 3, "G4Bdraft::sgraph[17][3] dimensions changed");
  if (n_ctx < 0 || n_ctx >= kSgraphCtxCap || (n_ctx && (pos_ctx < 0 || pos_ctx + n_ctx > max_ctx_))) {
    throw std::runtime_error("bdraft_step: bad context rows");
  }
  if (draft < 0 || draft >= kSgraphDraftCap) {
    throw std::runtime_error("bdraft_step: bad draft mode");
  }
  if (!n_ctx && !draft) return;
  ++sh_epoch_;
  if (n_ctx > 0) snap_note_bdr_dirty(pos_ctx + n_ctx);
  SetInts S;
  if (n_ctx) S.set(bdr_.cpos, pos_ctx);
  if (draft) {
    S.set(bdr_.pos, pos_);
    if (bdr_.hb_on) S.set(bdr_.hb_go, bdr_.hb_pass);
    S.set(bdr_.cpl, (smp_ && smp_p_.version == 3) ? bdr_.cpl_pm : -1);
  }
  launch_set_ints(S, st_);

  const int rows = (draft == 2) ? BDR_B : 8;
  auto body = [&]() {
    g_pdl_rows = 1;
    if (n_ctx) bdr_ctx_rows(nullptr, 0, n_ctx);
    if (draft) bdr_block(rows);
  };
  if (!use_graph) { body(); return; }
  cudaGraphExec_t& ge = bdr_.sgraph[n_ctx][draft];
  if (!ge) {
    cudaGraph_t g;
    cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal);
    body();
    cudaStreamEndCapture(st_, &g);
    if (cudaGraphInstantiate(&ge, g, 0) != cudaSuccess) throw std::runtime_error("bdraft_step: graph instantiate failed");
    cudaGraphDestroy(g);
  }
  cudaGraphLaunch(ge, st_);
}

int EngineGemma4::bdraft_out(int32_t* drafts) {
  if (!bdr_.on) throw std::runtime_error("EngineGemma4::bdraft_out: no drafter loaded");
  if (!drafts) throw std::runtime_error("EngineGemma4::bdraft_out: null output");
  cudaMemcpyAsync(h_pin_ + G4_PIN_GT, bdr_.out, BDR_J * 4, cudaMemcpyDeviceToHost, st_);
  cudaStreamSynchronize(st_);
  std::memcpy(drafts, h_pin_ + G4_PIN_GT, BDR_J * 4);
  return BDR_J;
}

int EngineGemma4::bdraft_cands(int32_t* ids, float* vals) {
  if (!bdr_.on) throw std::runtime_error("EngineGemma4::bdraft_cands: no drafter loaded");
  cudaStreamSynchronize(st_);
  if (ids) cudaMemcpy(ids, bdr_.tidx, BDR_J * 16 * 4, cudaMemcpyDeviceToHost);
  if (vals) cudaMemcpy(vals, bdr_.tval, BDR_J * 16 * 4, cudaMemcpyDeviceToHost);
  return BDR_J;
}

}  // namespace yskn
