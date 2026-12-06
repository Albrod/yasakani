// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
#include "engine35.hpp"
#include <algorithm>
#include <iterator>
#include <chrono>
#include <map>
#include <mutex>
#include <filesystem>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include "q35_flow.hpp"
#include "signs.hpp"
#include "devmem.hpp"   
#include "gpu_caps.hpp"
#include "yskn_abi.h"
#include <cuda_fp16.h>
#include <cmath>

#ifndef _WIN32
// 64-bit file offsets: MSVC names them _fseeki64 / _ftelli64, POSIX names them fseeko / ftello.
#define _fseeki64 fseeko
#define _ftelli64 ftello
#endif

#if YSKN_KVX_MODE == 3
#include <vector>
#include <string>
#include "kvq_fast.hpp"
#include "kvq_atxpk.hpp"
#endif
#include "prefill_mode.hpp"
#include "q35_atxpk.hpp"   // all modes: attn_block names Q35PkArgs and launch_q35_atx_pk
#if YSKN_KVX_MODE == 3

static std::vector<unsigned char> g_tb_host; static unsigned char* g_tb_rec = nullptr; static int g_tb_kb = 4;
static bool tb_cap_packable(int ord, int kind) { return yskn::kvqaxpk_packable(g_tb_host.data(), g_tb_host.size(), ord, kind, g_tb_kb); }
static const unsigned char* tb_dev_ptr() {
  static unsigned char* dev = nullptr; static bool tried = false;
  if (tried) return dev;
  tried = true;
  const char* e = std::getenv("YSKN_TB_PROFILE");
  if (!e || !e[0]) throw std::runtime_error("YSKN_KVX_MODE=3 needs YSKN_TB_PROFILE=<KVQP profile blob>");
  FILE* f = std::fopen(e, "rb");
  if (!f) throw std::runtime_error(std::string("YSKN_TB_PROFILE: cannot open ") + e);
  std::vector<unsigned char> b; unsigned char tmp[65536]; size_t n;
  while ((n = std::fread(tmp, 1, sizeof tmp, f)) > 0) b.insert(b.end(), tmp, tmp + n);
  std::fclose(f);
  auto u16 = [&](size_t o) { return (unsigned)b[o] | ((unsigned)b[o + 1] << 8); };
  auto u32 = [&](size_t o) { return u16(o) | (u16(o + 2) << 16); };
  if (b.size() < 100 || std::memcmp(b.data(), "KVQP", 4) != 0 || u16(4) != 1 || u16(6) != 96 || u32(8) != b.size()) throw std::runtime_error("YSKN_TB_PROFILE: not a KVQP v1 blob");
  if (u16(16) != 256 || u16(18) != 16 || u16(20) != 4 || u32(28) != 128u) throw std::runtime_error("YSKN_TB_PROFILE: needs D 256, 16 layers, 4 kv heads");
  const unsigned nt = u16(22), off_t = u32(36);
  for (unsigned t = 0; t < nt; ++t) { const size_t o = u32(off_t + 4 * t); if (o + 12 > b.size() || b[o] != 8 || b[o + 2] != 64 || b[o + 3] != 8) throw std::runtime_error("YSKN_TB_PROFILE: GPU codec needs CDQ tables with L 8, chain 64, F 8"); }
  if ((cudaMalloc)((void**)&dev, b.size()) != cudaSuccess || cudaMemcpy(dev, b.data(), b.size(), cudaMemcpyHostToDevice) != cudaSuccess) throw std::runtime_error("YSKN_TB_PROFILE: device upload failed");
  g_tb_host = b; g_tb_kb = yskn::kvqaxpk_kb(b.data(), b.size());
  { std::vector<unsigned char> rec;
    if (yskn::kvqaxpk_build(b.data(), b.size(), rec) && ((cudaMalloc)((void**)&g_tb_rec, rec.size()) != cudaSuccess || cudaMemcpy(g_tb_rec, rec.data(), rec.size(), cudaMemcpyHostToDevice) != cudaSuccess)) throw std::runtime_error("YSKN_TB_PROFILE: decode record upload failed"); }
  {                                                                          
    yskn::TbHost& H = yskn::tbf_host(); int nm = 0, has = 0;
    if (!yskn::tbf_parse_blob(b.data(), b.size(), nm, has) || nm < 1 || nm > yskn::TBF_MAXNM) throw std::runtime_error("YSKN_TB_PROFILE: bad scale-multiplier count");
    const char* f = std::getenv("YSKN_TB_FAST"); const bool fast = !f || !f[0] || std::atoi(f) != 0;
    H.nm = nm; H.has_cdq = has; H.scr = nullptr;
    if (fast && (cudaMalloc)((void**)&H.scr, yskn::tbf_scratch_bytes()) != cudaSuccess) throw std::runtime_error("YSKN_TB_PROFILE: scratch allocation failed");
  }
  return dev;
}
#endif
namespace yskn {


struct Shared35Weights {
  std::mutex mutex;
  std::map<std::string, DevTensor> tensors;
  std::map<std::string, void*> blobs;
  std::string draft_path;
  ~Shared35Weights() { devmem_release(this); }
};
static std::shared_ptr<Shared35Weights> get_shared35(const std::string& path, int want, bool xsm) {
  const char* enabled = std::getenv("YSKN_Q35_SHARED_WEIGHTS");
  if (!enabled || enabled[0] != '1') return {};
  static std::mutex mutex;
  static std::map<std::string, std::weak_ptr<Shared35Weights>> registry;
  const auto file = std::filesystem::canonical(path);
  const std::string key = file.string() + ":" + std::to_string(std::filesystem::file_size(file)) +
    ":" + std::to_string(std::filesystem::last_write_time(file).time_since_epoch().count()) +
    ":" + std::to_string(want) + ":" + std::to_string(xsm);
  std::lock_guard<std::mutex> guard(mutex);
  auto p = registry[key].lock();
  if (!p) { p = std::make_shared<Shared35Weights>(); registry[key] = p; }
  return p;
}
void Engine35::shared_info(uint64_t* out) const {
  out[0] = shared_weights_ ? shared_weights_->tensors.size() : 0;
  out[1] = shared_weights_ ? shared_weights_.use_count() : 0;
  out[2] = reinterpret_cast<uint64_t>(head_.lno);
  out[3] = reinterpret_cast<uint64_t>(part_);
  out[4] = reinterpret_cast<uint64_t>(L_[0].S);
  out[5] = 0;
  for (const auto& l : L_) if (l.full) { out[5] = reinterpret_cast<uint64_t>(l.kp ? (void*)l.kp : (void*)l.kc); break; }
  out[6] = bdr_.sk_m;
  out[7] = reinterpret_cast<uint64_t>(bdr_.sk_w);
}
template<class Upload> static void* shared35_buffer(const std::shared_ptr<Shared35Weights>& pool,
    const std::string& key, size_t bytes, Upload upload) {
  std::unique_lock<std::mutex> lock;
  if (pool) {
    lock = std::unique_lock<std::mutex>(pool->mutex);
    auto it = pool->blobs.find(key);
    if (it != pool->blobs.end()) return it->second;
  }
  DevMemScope owner(pool ? static_cast<void*>(pool.get()) : devmem_owner());
  void* p = nullptr;
  if (cudaMalloc(&p, bytes) != cudaSuccess) throw std::runtime_error("shared35: out of memory");
  try { upload(p); } catch (...) { cudaFree(p); throw; }
  if (pool) pool->blobs.emplace(key, p);
  return p;
}

extern thread_local int g_pdl_rows;                                   



template <class T2> static T2* dz35(size_t bytes) { T2* p = nullptr; if (cudaMalloc(&p, bytes) != cudaSuccess) throw std::runtime_error("Engine35: cudaMalloc failed");
                                                    cudaMemset(p, 0, bytes); cudaDeviceSynchronize(); return p; }

static constexpr int PIN_HB = 22900;
static constexpr int PIN_MST = 22832;                                     // the tokens of the rows of a multi-stream pass, read back
static constexpr int MS_ROWS = 16;                                       // rows of a multi-stream pass at most (all GPUs)
// device tables of the multi-stream drafter: arrays of 16 ints (block rows, groups, draft rows; then the context rows)
static constexpr int MSD_TL = 0, MSD_POS = 16, MSD_GRP = 32, MSD_GB0 = 48, MSD_GLEN = 64, MSD_GSLOT = 80, MSD_GTOK = 96, MSD_GD0 = 112, MSD_DROW = 128,
                     MSD_GCPL = 144, MSD_CROW = 160, MSD_CPOS = 176, MSD_CSLOT = 192, MSD_N = 208;   // GCPL: per group, the draft temperature (cpl)
namespace {
// the device and pinned buffers that one step of ms_bind makes: freed again unless the step completes and takes them (taken = true),
// so that a failed bind leaves nothing half made (the next bind makes it again)
struct MsNew {
  std::vector<void*> dev, host; bool taken = false;
  template <class T> T* d(size_t bytes) { T* p = dz35<T>(bytes); dev.push_back((void*)p); return p; }
  template <class T> T* h(size_t bytes) {
    T* p = nullptr; if (cudaMallocHost(&p, bytes) != cudaSuccess) throw std::runtime_error("ms_bind: no pinned staging memory");
    host.push_back((void*)p); return p; }
  MsNew() = default; MsNew(const MsNew&) = delete; MsNew& operator=(const MsNew&) = delete;
  ~MsNew() { if (taken) return; for (void* p : dev) cudaFree(p); for (void* p : host) cudaFreeHost(p); }
};
}
static constexpr int PIN_IDS = 0, PIN_AM = 2048, PIN_TI = 4096, PIN_TG = 20480, PIN_VT = 22528, PIN_GT = 22800, PIN_N = 23040, PINF_TV = 0, PINF_NLL = 16384, PINF_N = 18432;



static int q35_nw_override(const std::string& name) {
  static std::map<std::string, int> tab = [] {                       
    std::map<std::string, int> t{{"down", 9}, {"out", 4}, {"o", 4}, {"gate", 5}, {"up", 5}, {"qkv", 8}, {"z", 8}, {"q", 4}, {"k", 4}, {"v", 4}};
    const char* e = std::getenv("YSKN_Q35_NW"); if (!e) return t;
    std::string s(e); size_t i = 0; while (i < s.size()) { size_t j = s.find(',', i); if (j == std::string::npos) j = s.size();
      const std::string kv = s.substr(i, j - i); const size_t q = kv.find('='); if (q != std::string::npos) t[kv.substr(0, q)] = std::atoi(kv.c_str() + q + 1); i = j + 1; }
    return t; }();
  static const std::pair<const char*, const char*> kinds[] = {{"mlp.down_proj", "down"}, {"mlp.gate_proj", "gate"}, {"mlp.up_proj", "up"},
    {"linear_attn.out_proj", "out"}, {"linear_attn.in_proj_qkv", "qkv"}, {"linear_attn.in_proj_z", "z"}, {"self_attn.q_proj", "q"},
    {"self_attn.k_proj", "k"}, {"self_attn.v_proj", "v"}, {"self_attn.o_proj", "o"}};
  if (name.rfind("layers.", 0) != 0) return 0;
  for (const auto& kv : kinds) if (name.size() >= std::strlen(kv.first) && name.compare(name.size() - std::strlen(kv.first), std::string::npos, kv.first) == 0) {
    const auto it = tab.find(kv.second); return it == tab.end() ? 0 : it->second; }
  return 0;
}
DevTensor Engine35::up(const std::string& name, int force_workers, const Container* src) {
  const Container& C = src ? *src : m_.c;
  int nw_big = 0;
  if (xsm_ && !force_workers && !src) {                                
    force_workers = q35_nw_override(name);
    const TensorDesc& d = C.tensor(name); const int G = d.cols / 512, nt = d.physical_rows / 64;
    nw_big = std::max(1, std::min(G, (want_ + nt - 1) / nt)); }
  const bool pooled = shared_weights_ && (!src || src == &bdr_.c);
  std::unique_lock<std::mutex> lock;
  const std::string cache_key = (src ? "draft/" : "target/") + name + ":" + std::to_string(force_workers);
  if (pooled) {
    lock = std::unique_lock<std::mutex>(shared_weights_->mutex);
    auto it = shared_weights_->tensors.find(cache_key);
    if (it != shared_weights_->tensors.end()) {
      DevTensor t = it->second;
      t.part = nullptr; 
      lno_bytes_ += lnord_bytes(t.dev.N, t.dev.Kc, t.bits);
      return t;
    }
  }
  DevMemScope payload_owner(pooled ? static_cast<void*>(shared_weights_.get()) : devmem_owner());
  DevTensor t = m_.upload_linear(C.tensor(name), 1, want_, force_workers, src);
  if (t.tile_k || t.dev.tile_u4off) throw std::runtime_error("qwen3_5 engine: RAR tensors are not supported (" + name + ")");
  if (t.part) { cudaFree(t.part); t.part = nullptr; }
  const size_t sz = lnord_bytes(t.dev.N, t.dev.Kc, t.bits);                 
  if (cudaMalloc(&t.lno, sz) != cudaSuccess) throw std::runtime_error("Engine35: out of memory (LNORD " + name + ")");
  lnord_build(t.frag, t.dev.N, t.dev.Kc, t.bits, t.lno, st_); cudaStreamSynchronize(st_);
  cudaFree(t.frag); t.frag = nullptr; t.dev.frag = nullptr; t.dev.lno = t.lno; lno_bytes_ += sz;
  t.nw_big = nw_big;
  if (pooled) shared_weights_->tensors.emplace(cache_key, t);
  return t;
}
static void upload_weight35(void* dst, const void* src, size_t bytes) {
  const cudaError_t e = copy_weight_to_device(dst, src, bytes);
  if (e != cudaSuccess) throw std::runtime_error(std::string("Engine35: weight upload failed: ") + cudaGetErrorString(e));
}

uint16_t* Engine35::vec(const std::string& name, size_t n, const Container* src, bool host) {
  const Container& C = src ? *src : m_.c; const VectorDesc& v = C.vector(name);
  if ((size_t)v.n != n || v.dtype != "bf16") throw std::runtime_error("qwen3_5 vector " + name + ": expected bf16 [" + std::to_string(n) + "]");
  if (host) {                                                          
    uint16_t* h = nullptr; if (cudaMallocHost(&h, n * 2) != cudaSuccess) throw std::runtime_error("Engine35: out of pinned memory (" + name + ")");
    std::memcpy(h, C.at<uint16_t>(v.off), n * 2);
    void* d = nullptr; if (cudaHostGetDevicePointer(&d, h, 0) != cudaSuccess) throw std::runtime_error("Engine35: no device pointer for " + name);
    return static_cast<uint16_t*>(d); }
  uint16_t* d = nullptr; if (cudaMalloc(&d, n * 2) != cudaSuccess) throw std::runtime_error("Engine35: out of memory (" + name + ")");
  try { upload_weight35(d, C.at<uint16_t>(v.off), n * 2); }
  catch (...) { cudaFree(d); throw; }
  return d;
}
void Engine35::ensure_part(size_t floats) {                          
  if (floats <= part_floats_) return;
  throw std::runtime_error("Engine35: partial-sum scratch too small for " + std::to_string(floats) + " floats");
}

struct DevGuard {
  int prev = -1;
  explicit DevGuard(int d) {
    if (d >= 0) {
      cudaGetDevice(&prev);
      if (prev != d) cudaSetDevice(d);
    }
  }
  ~DevGuard() {
    if (prev >= 0) cudaSetDevice(prev);
  }
};

static std::vector<int> parse_tp_env_devices() {
  std::vector<int> out;
  if (const char* e = std::getenv("YSKN_DEVICES"); e && e[0]) {
    const char* p = e;
    while (*p) {
      while (*p == ' ' || *p == ',' || *p == ';') ++p;
      if (!*p) break;
      char* end = nullptr;
      long v = std::strtol(p, &end, 10);
      if (end == p) throw std::runtime_error(std::string("YSKN_DEVICES: invalid device list: ") + e);
      out.push_back((int)v);
      p = end;
    }
    return out;
  }
  if (const char* t = std::getenv("YSKN_TP"); t && t[0]) {
    const int tp = std::atoi(t);
    if (tp == 2) return {0, 1};
    if (tp != 1) throw std::runtime_error("YSKN_TP: only 1 or 2 is supported");
  }
  return out;
}

static float h2f_host35(uint16_t u) {
  __half h = *reinterpret_cast<__half*>(&u);
  return __half2float(h);
}

static void build_lut8_tau35(const uint16_t* lut16, const uint16_t* s16, int rows,
                             std::vector<uint16_t>& lut8, std::vector<float>& tau, int S) {
  float mx = 0.f;
  for (int i = 0; i < S * 2; ++i) mx = std::max(mx, std::fabs(h2f_host35(lut16[i])));
  const float gamma = mx / 127.f;
  lut8.resize(S);
  for (int s = 0; s < S; ++s) {
    int q0 = (int)std::nearbyint(h2f_host35(lut16[2 * s]) / gamma);
    int q1 = (int)std::nearbyint(h2f_host35(lut16[2 * s + 1]) / gamma);
    q0 = std::max(-127, std::min(127, q0));
    q1 = std::max(-127, std::min(127, q1));
    lut8[s] = (uint16_t)((uint8_t)(int8_t)q0 | ((uint16_t)(uint8_t)(int8_t)q1 << 8));
  }
  tau.resize(rows);
  for (int r = 0; r < rows; ++r) tau[r] = h2f_host35(s16[r]) * gamma;
}

DevTensor Engine35::up_tp(const std::string& name, SliceKind slice, int force_workers, const Container* src) {
  if (tp_size_ == 1 || slice == SliceKind::None) return up(name, force_workers, src);
  const Container& C = src ? *src : m_.c;
  const TensorDesc& d = C.tensor(name);
  if (d.has_rar) throw std::runtime_error("qwen3_5 TP=2: RAR tensors are not supported (" + name + ")");
  if (d.L != 12) throw std::runtime_error("qwen3_5 TP=2: only L=12 LUT8 tensors are supported (" + name + ")");
  if (d.layout != "warp") throw std::runtime_error("qwen3_5 TP=2: expected warp layout (" + name + ")");
  if (d.rot_in.kind == "AYA") throw std::runtime_error("qwen3_5 TP=2: AYA rotation not supported (" + name + ")");

  const int S = 1 << d.L;
  const int rows = d.physical_rows, cols = d.cols, seqs = cols / 256, wps = 4 * d.bits;
  const int r = tp_rank_;
  std::vector<uint16_t> lut8;
  std::vector<float> full_tau;
  build_lut8_tau35(C.at<uint16_t>(d.lut_off), C.at<uint16_t>(d.scale_off), rows, lut8, full_tau, S);
  const std::vector<int8_t> full_sg_in = sign_stream_rule(d.rot_in.rule, d.rot_in.sign_seed, d.rot_in.sign_offset, cols);
  std::vector<int8_t> full_sg_out;
  if (d.has_rot_out) full_sg_out = sign_stream_rule(d.rot_out.rule, d.rot_out.sign_seed, d.rot_out.sign_offset, rows);

  int new_rows = rows, new_cols = cols, new_seqs = seqs;
  std::vector<float> tau_s;
  std::vector<int8_t> sg_in_s, sg_out_s;
  std::vector<uint32_t> host_words;
  const uint32_t* src_words = C.at<uint32_t>(d.stream_off);
  const uint32_t* upload_ptr = nullptr;

  if (slice == SliceKind::ColSplit) {
    if (cols % 1024 != 0) throw std::runtime_error("qwen3_5 TP=2 ColSplit: cols not divisible by 1024 (" + name + ")");
    new_cols = cols / 2;
    new_seqs = seqs / 2;
    tau_s = full_tau;
    sg_in_s.assign(full_sg_in.begin() + (ptrdiff_t)r * new_cols, full_sg_in.begin() + (ptrdiff_t)(r + 1) * new_cols);
    if (d.has_rot_out) sg_out_s = full_sg_out;
    upload_ptr = src_words + (size_t)r * rows * new_seqs * wps;
  } else if (slice == SliceKind::RowSplit) {
    if (rows % 128 != 0) throw std::runtime_error("qwen3_5 TP=2 RowSplit: rows not divisible by 128 (" + name + ")");
    new_rows = rows / 2;
    const int row0 = r * new_rows;
    tau_s.assign(full_tau.begin() + row0, full_tau.begin() + row0 + new_rows);
    sg_in_s = full_sg_in;
    if (d.has_rot_out) sg_out_s.assign(full_sg_out.begin() + row0, full_sg_out.begin() + row0 + new_rows);
    host_words.resize((size_t)new_rows * seqs * wps);
    for (int sq = 0; sq < seqs; ++sq) {
      std::memcpy(host_words.data() + (size_t)sq * new_rows * wps,
                  src_words + ((size_t)sq * rows + row0) * wps,
                  (size_t)new_rows * wps * 4);
    }
    upload_ptr = host_words.data();
  } else { // Qkv3Seg: [Q(2048), K(2048), V(6144)] -> [Q(1024), K(1024), V(3072)]
    if (rows != Q35_CONV) throw std::runtime_error("qwen3_5 TP=2 Qkv3Seg: expected 10240 rows (" + name + ")");
    new_rows = Q35_CONV / 2;
    const int seg_orig[3] = { r * 1024, 2048 + r * 1024, 4096 + r * 3072 };
    const int seg_len[3]  = { 1024, 1024, 3072 };
    const int seg_dst[3]  = { 0, 1024, 2048 };
    tau_s.resize(new_rows);
    sg_in_s = full_sg_in;
    if (d.has_rot_out) sg_out_s.resize(new_rows);
    for (int s = 0; s < 3; ++s) {
      std::memcpy(tau_s.data() + seg_dst[s], full_tau.data() + seg_orig[s], (size_t)seg_len[s] * 4);
      if (d.has_rot_out) std::memcpy(sg_out_s.data() + seg_dst[s], full_sg_out.data() + seg_orig[s], (size_t)seg_len[s]);
    }
    host_words.resize((size_t)new_rows * seqs * wps);
    for (int sq = 0; sq < seqs; ++sq) {
      for (int s = 0; s < 3; ++s) {
        std::memcpy(host_words.data() + ((size_t)sq * new_rows + seg_dst[s]) * wps,
                    src_words + ((size_t)sq * rows + seg_orig[s]) * wps,
                    (size_t)seg_len[s] * wps * 4);
      }
    }
    upload_ptr = host_words.data();
  }

  auto dev_up = [&](const void* src_p, size_t bytes) -> void* {
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) throw std::runtime_error("Engine35 TP=2: out of memory (" + name + ")");
    try { upload_weight35(p, src_p, bytes); } catch (...) { cudaFree(p); throw; }
    return p;
  };
  DevTensor t;
  t.bits = d.bits; t.kmax = d.bits; t.m_in = d.rot_in.m;
  t.lut8 = static_cast<uint16_t*>(dev_up(lut8.data(), lut8.size() * 2));
  t.tau = static_cast<float*>(dev_up(tau_s.data(), tau_s.size() * 4));
  t.signs_in = static_cast<int8_t*>(dev_up(sg_in_s.data(), sg_in_s.size()));
  if (d.has_rot_out) t.signs_out = static_cast<int8_t*>(dev_up(sg_out_s.data(), sg_out_s.size()));

  const size_t nwords = (size_t)new_rows * new_seqs * wps;
  uint32_t* dw = static_cast<uint32_t*>(dev_up(upload_ptr, nwords * 4));
  if (cudaMalloc(&t.frag, nwords * 4) != cudaSuccess) { cudaFree(dw); throw std::runtime_error("Engine35 TP=2: out of memory frag (" + name + ")"); }
  if (yskn_repack_warp_to_frag(dw, reinterpret_cast<uint32_t*>(t.frag), new_rows, new_seqs, wps, st_) != 0 ||
      cudaStreamSynchronize(st_) != cudaSuccess) {
    cudaFree(dw); cudaFree(t.frag); throw std::runtime_error("Engine35 TP=2: repack failed (" + name + ")");
  }
  cudaFree(dw);

  const int G = new_cols / 512, ntiles = new_rows / 64;
  int nw_big = 0;
  if (xsm_ && !force_workers && !src) {
    force_workers = q35_nw_override(name);
    nw_big = std::max(1, std::min(G, (want_ + ntiles - 1) / ntiles));
  }
  const int nw = force_workers > 0 ? std::min(G, force_workers) : std::max(1, std::min(G, (int)std::ceil((double)want_ / ntiles)));
  t.tiles_by_k.assign(11, {});
  for (int i = 0; i < ntiles; ++i) t.tiles_by_k[d.bits].push_back(i);
  t.dev = TensorDev{t.frag, nullptr, nullptr, d.bits, t.lut8, t.tau, new_rows, new_cols, nullptr, nw};
  const size_t sz = lnord_bytes(t.dev.N, t.dev.Kc, t.bits);
  if (cudaMalloc(&t.lno, sz) != cudaSuccess) throw std::runtime_error("Engine35 TP=2: out of memory LNORD (" + name + ")");
  lnord_build(t.frag, t.dev.N, t.dev.Kc, t.bits, t.lno, st_);
  cudaStreamSynchronize(st_);
  cudaFree(t.frag); t.frag = nullptr; t.dev.frag = nullptr; t.dev.lno = t.lno;
  lno_bytes_ += sz;
  t.nw_big = nw_big;
  return t;
}

uint16_t* Engine35::vec_tp(const std::string& name, size_t full_rows, size_t row_elems, SliceKind slice, const Container* src) {
  if (tp_size_ == 1 || slice == SliceKind::None) return vec(name, full_rows * row_elems, src, false);
  const Container& C = src ? *src : m_.c;
  const VectorDesc& v = C.vector(name);
  if ((size_t)v.n != full_rows * row_elems || v.dtype != "bf16")
    throw std::runtime_error("qwen3_5 TP=2 vector " + name + ": expected bf16 [" + std::to_string(full_rows * row_elems) + "]");
  const uint16_t* raw = C.at<uint16_t>(v.off);
  const int r = tp_rank_;
  const size_t half_rows = full_rows / 2;
  std::vector<uint16_t> buf(half_rows * row_elems);
  if (slice == SliceKind::RowSplit) {
    std::memcpy(buf.data(), raw + (size_t)r * half_rows * row_elems, half_rows * row_elems * 2);
  } else if (slice == SliceKind::Qkv3Seg) {
    if (full_rows != Q35_CONV) throw std::runtime_error("qwen3_5 TP=2 vec Qkv3Seg: expected 10240 rows (" + name + ")");
    const size_t seg_orig[3] = { (size_t)r * 1024, (size_t)(2048 + r * 1024), (size_t)(4096 + r * 3072) };
    const size_t seg_len[3]  = { 1024, 1024, 3072 };
    const size_t seg_dst[3]  = { 0, 1024, 2048 };
    for (int s = 0; s < 3; ++s) {
      std::memcpy(buf.data() + seg_dst[s] * row_elems, raw + seg_orig[s] * row_elems, seg_len[s] * row_elems * 2);
    }
  } else {
    throw std::runtime_error("qwen3_5 TP=2 vec_tp: unsupported slice kind");
  }
  uint16_t* d = nullptr;
  if (cudaMalloc(&d, buf.size() * 2) != cudaSuccess) throw std::runtime_error("Engine35 TP=2: out of memory (" + name + ")");
  try { upload_weight35(d, buf.data(), buf.size() * 2); } catch (...) { cudaFree(d); throw; }
  return d;
}

Engine35::Engine35(const std::string& path, int max_ctx, int flags) {
  const std::vector<int> devs = parse_tp_env_devices();
  TpConfig tp{};
  if (devs.size() == 2) {
    tp.tp_size = 2; tp.tp_rank = 0; tp.dev_id = devs[0]; tp.peer_dev_id = devs[1]; tp.same_gpu = (devs[0] == devs[1]);
    const char* hs = std::getenv("YSKN_TP_HEAD_SHARD");
    tp.head_shard = (!hs || !hs[0] || std::atoi(hs) != 0);
  } else if (devs.size() == 1) {
    tp.tp_size = 1; tp.tp_rank = 0; tp.dev_id = devs[0];
  } else if (devs.size() > 2) {
    throw std::runtime_error("Engine35: only 1 or 2 GPUs (TP=1 or TP=2) are supported");
  } else {
    cudaGetDevice(&tp.dev_id);
  }
  init(path, max_ctx, flags, tp);
}

Engine35::Engine35(const std::string& path, int max_ctx, int flags, const std::vector<int>& devices) {
  TpConfig tp{};
  if (devices.size() == 2) {
    tp.tp_size = 2; tp.tp_rank = 0; tp.dev_id = devices[0]; tp.peer_dev_id = devices[1]; tp.same_gpu = (devices[0] == devices[1]);
    const char* hs = std::getenv("YSKN_TP_HEAD_SHARD");
    tp.head_shard = (!hs || !hs[0] || std::atoi(hs) != 0);
  } else if (devices.size() == 1) {
    tp.tp_size = 1; tp.tp_rank = 0; tp.dev_id = devices[0];
  } else {
    throw std::runtime_error("Engine35: devices must contain 1 or 2 CUDA device indices");
  }
  init(path, max_ctx, flags, tp);
}

Engine35::Engine35(const std::string& path, int max_ctx, int flags, const TpConfig& tp) {
  init(path, max_ctx, flags, tp);
}

void Engine35::init(const std::string& path, int max_ctx, int flags, const TpConfig& tp) {
  flags_ = flags;
  tp_size_ = tp.tp_size;
  tp_rank_ = tp.tp_rank;
  tp_same_gpu_ = tp.same_gpu;
  tp_head_shard_ = (tp_size_ == 2) && tp.head_shard;
  { const char* p2p_e = std::getenv("YSKN_TP_P2P"); tp_p2p_opt_ = (!p2p_e || !p2p_e[0] || std::atoi(p2p_e) != 0); }
  { const char* le = std::getenv("YSKN_TP_HOST_LEGACY"); tp_host_legacy_ = (le && le[0] && std::atoi(le) != 0); }
  { const char* ze = std::getenv("YSKN_TP_HOST_ZC"); tp_host_zc_ = (!ze || !ze[0] || std::atoi(ze) != 0); }
  { const char* be = std::getenv("YSKN_TP_HOST_BF16"); tp_host_bf16_ = (be && be[0] && std::atoi(be) != 0); }
  {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1) throw std::runtime_error("Engine35: no CUDA device found");
    dev_id_ = tp.dev_id >= 0 ? tp.dev_id : 0;
    peer_dev_id_ = tp.peer_dev_id;
    if (dev_id_ < 0 || dev_id_ >= ndev) throw std::runtime_error("Engine35: invalid CUDA device " + std::to_string(dev_id_));
    if (tp_size_ == 2 && (peer_dev_id_ < 0 || peer_dev_id_ >= ndev))
      throw std::runtime_error("Engine35: invalid peer CUDA device " + std::to_string(peer_dev_id_));
    if (cudaSetDevice(dev_id_) != cudaSuccess)
      throw std::runtime_error("Engine35: cudaSetDevice(" + std::to_string(dev_id_) + ") failed");
  }
  if (tp_size_ == 2 && tp_rank_ == 0 && !tp_same_gpu_ && tp_p2p_opt_) {
    int c01 = 0, c10 = 0;
    cudaDeviceCanAccessPeer(&c01, dev_id_, peer_dev_id_);
    cudaDeviceCanAccessPeer(&c10, peer_dev_id_, dev_id_);
    if (c01 && c10) {
      cudaError_t e0 = cudaDeviceEnablePeerAccess(peer_dev_id_, 0);
      if (e0 == cudaErrorPeerAccessAlreadyEnabled) { cudaGetLastError(); e0 = cudaSuccess; }
      cudaError_t e1 = cudaSuccess;
      { DevGuard g(peer_dev_id_); e1 = cudaDeviceEnablePeerAccess(dev_id_, 0);
        if (e1 == cudaErrorPeerAccessAlreadyEnabled) { cudaGetLastError(); e1 = cudaSuccess; } }
      tp_p2p_ = (e0 == cudaSuccess && e1 == cudaSuccess);
    }
  }
  if (const char* e = std::getenv("YSKN_Q35_YARN2"); e && e[0]) {
    if (std::string(e) == "1") yarn2_ = true;
    else if (std::string(e) != "0") throw std::runtime_error("YSKN_Q35_YARN2 must be 0 or 1");
  }
  if (yarn2_ && max_ctx > 524288) throw std::runtime_error("2x YaRN supports at most 524288 context tokens");
  DevMemScope dm_scope(this);
  cudaStreamCreateWithFlags(&st_, cudaStreamNonBlocking);
  cudaStreamCreateWithFlags(&st2_, cudaStreamNonBlocking); cudaEventCreateWithFlags(&ev_v_, cudaEventDisableTiming); cudaEventCreateWithFlags(&ev_rp_, cudaEventDisableTiming);
  { const char* e = std::getenv("YSKN_Q35_RP_ASYNC"); if (e && e[0]) opt_rp_async_ = std::atoi(e); }
  { const char* e = std::getenv("YSKN_RP_DEFER"); if (e && e[0]) opt_rp_defer_ = std::atoi(e); }
  cudaStreamCreateWithFlags(&st3_, cudaStreamNonBlocking); cudaEventCreateWithFlags(&ev_g_, cudaEventDisableTiming); cudaEventCreateWithFlags(&ev_pf_, cudaEventDisableTiming);
  { const char* e = std::getenv("YSKN_L2PF2"); if (e && e[0]) l2pf2_mb_ = std::atof(e); }
  { const char* e = std::getenv("YSKN_Q35_LO"); if (e && e[0]) opt_lo_ = std::atoi(e); }
  { const char* e = std::getenv("YSKN_PFA"); if (e && e[0]) pfa_ = std::atoi(e); const char* w = std::getenv("YSKN_PFA_WPC"); if (w && w[0]) pfa_wpc_ = std::atoi(w); }
  Pmax_ = pfa_ ? 512 : Mmax_;
  { const char* e = std::getenv("YSKN_Q35_PMAX"); if (e && pfa_) { const int n=std::atoi(e);
      if (n >= 512 && n <= 2048 && n % 64 == 0) Pmax_=n; } }
  if (!q35_prefill_v2()) Pmax_ = std::min(Pmax_, 1024);
  PM_ = Pmax_;
  {const char* e=std::getenv("YSKN_Q35_LAYER_ROWS");if(e)layer_rows_=std::max(0,std::min(16384,std::atoi(e)));
   if (!q35_prefill_v2()) layer_rows_ = std::min(layer_rows_, 4096);
   const char* o=std::getenv("YSKN_Q35_LAYER_OVERLAP");if(o)ovl_=std::atoi(o)!=0;}                              
  // Unified RotG4 4-bit KV cache (legacy YSKN_Q35_KV8 / YSKN_Q35_KV_FP16 / YSKN_TB_CAP env vars are silently ignored).
  kvx_on_ = true;
  kvx_mode_name_ = "rotg4";
  kv8_ = 1;
  kv_fp16_ = 0;
  tbcap_ = 0;
  { const char* e = std::getenv("YSKN_Q35_XSUM"); if (e && e[0]) xsm_ = std::atoi(e) != 0;
    const char* p = std::getenv("YSKN_Q35_XSM_PART"); if (p && p[0]) xsm_part_ = std::atoi(p) != 0; }
  { const char* e = std::getenv("YSKN_Q35_PM"); if (e && std::atoi(e) > 0) PM_ = std::min(Pmax_, std::atoi(e)); }
  { auto ienv = [](const char* k, int d) { const char* e = std::getenv(k); return (e && e[0]) ? std::atoi(e) : d; };
    sh_max_ = std::max(0, std::min(64, ienv("YSKN_SNAP_SLOTS", 1)));
    sh_step_ = std::max(1, ienv("YSKN_SNAP_STEP", 1024)); if (sh_step_ % PM_) sh_step_ = ((sh_step_ + PM_ - 1) / PM_) * PM_;   // on the prefill grid
    sh_tail_ = std::max(0, ienv("YSKN_SNAP_TAIL", 4096));
    sh_sparse_ = ienv("YSKN_SNAP_SPARSE", 65536); if (sh_sparse_ > 0 && sh_sparse_ % sh_step_) sh_sparse_ = ((sh_sparse_ + sh_step_ - 1) / sh_step_) * sh_step_;
    sh_min_ = std::max(0, ienv("YSKN_SNAP_MIN", 8192));
    sh_fill_gaps_ = q35_prefill_v2() && ienv("YSKN_SNAP_FILL_GAPS", 1) != 0;
    int dev = 0; cudaGetDevice(&dev);
    { cudaDeviceProp dp{}; if (cudaGetDeviceProperties(&dp, dev) == cudaSuccess) {
        cc_ = dp.major * 10 + dp.minor; pci_[0] = dp.pciDomainID; pci_[1] = dp.pciBusID; pci_[2] = dp.pciDeviceID;
        std::memcpy(uuid_, dp.uuid.bytes, 16); } }
    // 0.1.7: the wide copy passes follow the code the GPU runs (the release build: sm_86, sm_89 or sm_120), not the GPU's compute
    // capability alone, so that code built for 8.6 / 8.9 and compiled at load time on a newer GPU takes the 8.x decisions too.
    gpu_code_arch(&code_arch_, &sass_arch_);
#if defined(YSKN_TEST_EXPORTS)
    { const int t = ienv("YSKN_TEST_CODE_ARCH", 0); if (t > 0) { code_arch_ = t; code_arch_test_ = 1; } }   // test builds only
#endif
    { const char* w = std::getenv("YSKN_WIDE"); if (w && w[0]) wide_pref_ = std::max(0, std::min(2, std::atoi(w))); }
    // wide copy passes (17..64 rows): measured on compute capability 12.x (RTX 5090); 8.6 / 8.9 only when asked (YSKN_WIDE=1 or 2)
    wide_ok_ = wide_pref_ > 0 || (wide_pref_ < 0 && (wide_native() || ienv("YSKN_COPY_WIDE_ANYARCH", 0) != 0));
    edit_copy_ = ienv("YSKN_EDIT_COPY", 0) != 0;
    if (ienv("YSKN_COPY_WIDE_OFF", 0)) wide_ok_ = false;
    // widths allowed at open: all on 12.x and with YSKN_WIDE=2; with YSKN_WIDE=1 on 8.x none until the caller opens them (set_opt 38)
    wide_mask_ = !wide_ok_ ? 0 : ((wide_native() || wide_pref_ != 1) ? 7 : 0);
    xw_arch_ = (wide_native() || wide_pref_ > 0) ? 1 : 0;              // the exact-sum wide GEMV (8.x: only when asked)
    xw_v32_ = ienv("YSKN_Q35_XW_V32", xw_v32_); xw_v64_ = ienv("YSKN_Q35_XW_V64", xw_v64_);
    xw_wpc_ = std::max(1, std::min(8, ienv("YSKN_Q35_XW_WPC", xw_wpc_))); xw_nws_ = std::max(0, std::min(64, ienv("YSKN_Q35_XW_NWS", xw_nws_)));
    xw_gamma_ = std::max(0, ienv("YSKN_Q35_XW_GAMMA", xw_gamma_));
    xw_head_ = ienv("YSKN_Q35_XW_HEAD", xw_head_) != 0;
    if (!xsm_ || xsm_part_) xw_arch_ = 0;                             // exact sums with atomic int64 partials only
    xw_env_ = ienv("YSKN_Q35_XW", 1) != 0;
    // 8.x: passes of 17..64 rows (also the ends of prompt reads) use the exact-sum GEMV only while some width is open, so that with
    // none open the engine computes exactly as 0.1.6 did there
    xw_rows_ = (xw_arch_ && xw_env_ && (wide_native() || wide_mask_)) ? 64 : 16;
    if (gpu_volta_path()) {
      opt_lo_ = 0;
      xw_v32_ = 1;
      xw_v64_ = 1;
      if (xsm_ && !xsm_part_) {
        xw_arch_ = 1;
        if (xw_env_) xw_rows_ = 64;
      }
    }
    std::fprintf(stderr, "[wide] code sm_%d (machine code sm_%d%s), compute capability %d.%d: wide copy passes %s, widths 0x%x%s\n",
                 code_arch_, sass_arch_, code_arch_test_ ? ", set by YSKN_TEST_CODE_ARCH" : "", cc_ / 10, cc_ % 10,
                 wide_ok_ ? "allowed" : "off", wide_mask_, wide_pref_ < 0 ? "" : (wide_pref_ == 0 ? " (YSKN_WIDE=0)" : (wide_pref_ == 1 ? " (YSKN_WIDE=1)" : " (YSKN_WIDE=2)"))); }
  m_.c.open(path); m_.cfg = m_.c.model; const ModelDesc& c = m_.cfg;
  if (c.arch != "qwen3_5") throw std::runtime_error("Engine35: arch " + c.arch);
  if (c.hidden != Q35_H || c.heads != Q35_NH || c.kv_heads != Q35_KVH || c.head_dim != Q35_HD || c.ffn % 512)
    throw std::runtime_error("Engine35: kernels are built for the 27B shapes (hidden 5120, 24 / 4 heads of 256)");
  V_ = c.vocab; H_ = c.hidden; F_ = c.ffn / tp_size_; nlayers_ = c.layers; eps_ = c.eps;
  nh_ = Q35_NH / tp_size_; kvh_ = Q35_KVH / tp_size_; ngk_ = Q35_GK / tp_size_; ngv_ = Q35_GV / tp_size_;
  conv_dim_ = Q35_CONV / tp_size_; z_dim_ = Q35_Z / tp_size_; ab_dim_ = 2 * ngv_;
  V_local_ = tp_head_shard_ ? (V_ / 2) : V_;
  V_offset_ = tp_head_shard_ ? (tp_rank_ * V_local_) : 0;
  if (tp_size_ > 1) {
    if (!xsm_) throw std::runtime_error("Engine35 TP=2 requires YSKN_Q35_XSUM=1");
    if (xsm_part_) throw std::runtime_error("Engine35 TP=2 requires YSKN_Q35_XSM_PART=0");
    if (V_ % 128 != 0) throw std::runtime_error("Engine35 TP=2: vocab must be divisible by 128");
    opt_lo_ = 0; opt_rp_async_ = 0; opt_rp_defer_ = 0; ovl_ = 0;
  }
  max_ctx_ = ((max_ctx + 63) / 64) * 64; m_.max_ctx = max_ctx_;
  { int dev = 0; cudaGetDevice(&dev); cudaDeviceGetAttribute(&m_.sm_count, cudaDevAttrMultiProcessorCount, dev); }   // the GPU being opened, not device 0
  want_ = m_.sm_count * 8;
  if (gb10_integrated_gpu()) want_ = m_.sm_count * 32;              // RTX Spark / DGX Spark (48 SMs): more K-workers for the 4..8-row verify passes
  { const char* e = std::getenv("YSKN_Q35_WANT"); if (e && std::atoi(e) > 0) want_ = std::atoi(e); }   
  shared_weights_ = (tp_size_ == 1) ? get_shared35(path, want_, xsm_ != 0) : std::shared_ptr<Shared35Weights>{};
  const json& J = m_.c.raw.at("model");
  const json& types = J.at("layer_types");
  if ((int)types.size() != nlayers_) throw std::runtime_error("Engine35: layer_types size");
  L_.resize(nlayers_);
  int n_full_total = 0;
  for (int l = 0; l < nlayers_; ++l) if (types[l].get<std::string>() == "full_attention") ++n_full_total;
  if (kvx_on_) {
    // Zero-calibration deterministic Pure-RHT RotG4 v4 (no external calibration blob needed).
    kvx_rt_.init_uncalibrated_lite((uint32_t)n_full_total, (uint32_t)kvh_);
    kvx_mode_name_ = "rotg4";
    kvx_rt_.upload_to_gpu(st_, [&](size_t nb) { return dz35<uint8_t>(nb); });
    kvx_stride_ = kvx_rt_.row_stride_bytes();
#ifdef KVX_ROTG4
    rotg4_sink_ = 16;
    if (const char* s = std::getenv("YSKN_ROTG4_SINK"); s && s[0]) rotg4_sink_ = std::atoi(s);
    rotg4_sink_ = std::max(0, std::min(rotg4_sink_, std::min(64, max_ctx_)));
    rotg4_sink_cap_ = (rotg4_sink_ > 0) ? (rotg4_sink_ + 16) : 0;
    rotg4_kmode_ = 0;
    if (const char* s = std::getenv("YSKN_ROTG4_KMODE"); s && s[0]) rotg4_kmode_ = std::atoi(s);
    rotg4_kmode_ = std::max(0, std::min(2, rotg4_kmode_));
    rotg4_adapt_ = 1;
    if (const char* s = std::getenv("YSKN_ROTG4_ADAPT"); s && s[0]) rotg4_adapt_ = std::atoi(s) ? 1 : 0;
    rotg4_local_ = 512;
    if (const char* s = std::getenv("YSKN_ROTG4_LOCAL"); s && s[0]) rotg4_local_ = std::atoi(s);
    if (rotg4_local_ <= 0) {
      rotg4_local_ = 0; rotg4_local_shift_ = 0; rotg4_ring_cap_ = 0;
    } else if (rotg4_local_ <= 128) {
      rotg4_local_ = 128; rotg4_local_shift_ = 7;
    } else if (rotg4_local_ <= 256) {
      rotg4_local_ = 256; rotg4_local_shift_ = 8;
    } else {
      rotg4_local_ = 512; rotg4_local_shift_ = 9;
    }
    if (rotg4_local_ > 0) {
      const int need_r = Mmax_ + 2 * rotg4_local_;
      rotg4_ring_cap_ = ((need_r + 31) / 32) * 32;
      if (Pmax_ > Mmax_) {
        const size_t pf_rbytes = (size_t)kvh_ * Pmax_ * Q35_HD * 2;
        rotg4_pf_kring_ = dz35<uint16_t>(pf_rbytes);
        rotg4_pf_vring_ = dz35<uint16_t>(pf_rbytes);
      }
    }
#endif
    init_q35_atx_kvx_attrs();
  }
  int cap_ord = 0, cap_pk_k = 0, cap_pk_v = 0, cap_nfull = 0; size_t cap_bytes = 0, cap_bytes_i8ref = 0;
#ifdef KVX_ROTG4
  uint16_t* rotg4_sink_pool = nullptr;
  uint16_t* rotg4_ring_pool = nullptr;
  const size_t rotg4_sink_elems = (rotg4_sink_ > 0) ? ((size_t)kvh_ * rotg4_sink_cap_ * Q35_HD) : 0;
  const size_t rotg4_ring_elems = (rotg4_ring_cap_ > 0) ? ((size_t)kvh_ * rotg4_ring_cap_ * Q35_HD) : 0;
  if (kvx_on_ && n_full_total > 0) {
    if (rotg4_sink_elems > 0) rotg4_sink_pool = dz35<uint16_t>((size_t)n_full_total * 2 * rotg4_sink_elems * 2);
    if (rotg4_ring_elems > 0) rotg4_ring_pool = dz35<uint16_t>((size_t)n_full_total * 2 * rotg4_ring_elems * 2);
  }
#endif
#if YSKN_KVX_MODE == 3
  if (tbcap_) {                                                       
    stg_rows_ = std::max({Pmax_, layer_rows_, 512});
    stg_k8_ = dz35<int8_t>((size_t)kvh_ * stg_rows_ * Q35_HD); stg_v8_ = dz35<int8_t>((size_t)kvh_ * stg_rows_ * Q35_HD);
    stg_ks_ = dz35<float>((size_t)kvh_ * stg_rows_ * 4); stg_vs_ = dz35<float>((size_t)kvh_ * stg_rows_ * 4);
  }
#endif
  for (int l = 0; l < nlayers_; ++l) {
    Q35Layer& Y = L_[l]; const std::string p = "layers." + std::to_string(l) + ".";
    Y.full = types[l].get<std::string>() == "full_attention";
    if (Y.full) {
      Y.q = up_tp(p + "self_attn.q_proj", SliceKind::RowSplit); Y.k = up_tp(p + "self_attn.k_proj", SliceKind::RowSplit);
      Y.v = up_tp(p + "self_attn.v_proj", SliceKind::RowSplit); Y.o = up_tp(p + "self_attn.o_proj", SliceKind::ColSplit);
      Y.qn = vec(p + "self_attn.q_norm", Q35_HD); Y.kn = vec(p + "self_attn.k_norm", Q35_HD);
      if (kvx_on_) {
        Y.kvx_ord = cap_ord++; ++cap_nfull;
        const size_t rows = (size_t)kvh_ * max_ctx_;
        Y.kp = dz35<uint8_t>(rows * (size_t)kvx_stride_);
        Y.vp = dz35<uint8_t>(rows * (size_t)kvx_stride_);
        Y.kps_bf16 = dz35<uint16_t>(rows * 8);
        Y.vps_bf16 = dz35<uint16_t>(rows * 8);
        cap_bytes += rows * (size_t)(2 * (kvx_stride_ + 8));
#ifdef KVX_ROTG4
        if (rotg4_sink_ > 0 && rotg4_sink_pool) {
          const size_t sbytes = rotg4_sink_elems * 2;
          Y.ksink = rotg4_sink_pool + (size_t)(2 * Y.kvx_ord + 0) * rotg4_sink_elems;
          Y.vsink = rotg4_sink_pool + (size_t)(2 * Y.kvx_ord + 1) * rotg4_sink_elems;
          cap_bytes += 2 * sbytes;
        }
        if (rotg4_ring_cap_ > 0 && rotg4_ring_pool) {
          const size_t rbytes = rotg4_ring_elems * 2;
          Y.kring = rotg4_ring_pool + (size_t)(2 * Y.kvx_ord + 0) * rotg4_ring_elems;
          Y.vring = rotg4_ring_pool + (size_t)(2 * Y.kvx_ord + 1) * rotg4_ring_elems;
          cap_bytes += 2 * rbytes;
        }
#endif
        cap_bytes_i8ref += rows * 520;
      } else if (kv8_) {
        bool pk_k = false, pk_v = false;
#if YSKN_KVX_MODE == 3
        if (tbcap_) { pk_k = tb_cap_packable(cap_ord, 0); pk_v = tb_cap_packable(cap_ord, 1); }
#endif
        ++cap_ord; ++cap_nfull; cap_pk_k += pk_k; cap_pk_v += pk_v;
        const size_t rows = (size_t)kvh_ * max_ctx_;
        const size_t pkb = (size_t)32 * tbcap_kb_;
        if (pk_k) { Y.kp = dz35<uint8_t>(rows * pkb); Y.kps = dz35<float>(rows * 4); cap_bytes += rows * (pkb + 4); } else { Y.k8 = dz35<int8_t>(rows * Q35_HD); Y.ks = dz35<float>(rows * 4); cap_bytes += rows * 260; }
        if (pk_v) { Y.vp = dz35<uint8_t>(rows * pkb); Y.vps = dz35<float>(rows * 4); cap_bytes += rows * (pkb + 4); } else { Y.v8 = dz35<int8_t>(rows * Q35_HD); Y.vs = dz35<float>(rows * 4); cap_bytes += rows * 260; }
        cap_bytes_i8ref += rows * 520;
      }
      else { Y.kc = dz35<uint16_t>((size_t)kvh_ * max_ctx_ * Q35_HD * 2); Y.vc = dz35<uint16_t>((size_t)kvh_ * max_ctx_ * Q35_HD * 2); }
    } else {
      Y.qkv = up_tp(p + "linear_attn.in_proj_qkv", SliceKind::Qkv3Seg); Y.z = up_tp(p + "linear_attn.in_proj_z", SliceKind::RowSplit);
      Y.out = up_tp(p + "linear_attn.out_proj", SliceKind::ColSplit);
      Y.wa = vec_tp(p + "linear_attn.in_proj_a", Q35_GV, H_, SliceKind::RowSplit); Y.wb = vec_tp(p + "linear_attn.in_proj_b", Q35_GV, H_, SliceKind::RowSplit);
      Y.conv = vec_tp(p + "linear_attn.conv1d", Q35_CONV, 4, SliceKind::Qkv3Seg); Y.A_log = vec_tp(p + "linear_attn.A_log", Q35_GV, 1, SliceKind::RowSplit);
      Y.dt_bias = vec_tp(p + "linear_attn.dt_bias", Q35_GV, 1, SliceKind::RowSplit); Y.gnorm = vec(p + "linear_attn.norm", Q35_GD);
      Y.S = dz35<float>((size_t)ngv_ * Q35_GD * Q35_GD * 4); Y.hist = dz35<uint16_t>((size_t)3 * conv_dim_ * 2);
      Y.pmix = dz35<uint16_t>((size_t)Mmax_ * conv_dim_ * 2); Y.pab = dz35<float>((size_t)Mmax_ * ab_dim_ * 4);
      Y.tq = dz35<float>((size_t)HM_ * ngk_ * Q35_GD * 4); Y.tk = dz35<float>((size_t)HM_ * ngk_ * Q35_GD * 4);   
      Y.tv = dz35<float>((size_t)HM_ * z_dim_ * 4); Y.tbeta = dz35<float>((size_t)HM_ * ngv_ * 4); Y.tg = dz35<float>((size_t)HM_ * ngv_ * 4);
    }
    Y.gate = up_tp(p + "mlp.gate_proj", SliceKind::RowSplit); Y.up = up_tp(p + "mlp.up_proj", SliceKind::RowSplit);
    Y.down = up_tp(p + "mlp.down_proj", SliceKind::ColSplit);
    Y.ln1 = vec(p + "input_layernorm", H_); Y.ln2 = vec(p + "post_attention_layernorm", H_);
  }
  { int hw = m_.c.tensor("lm_head").cols / 512; const char* e = std::getenv("YSKN_Q35_HEAD_W"); if (e && std::atoi(e) > 0) hw = std::atoi(e);   
    head_ = up_tp("lm_head", tp_head_shard_ ? SliceKind::RowSplit : SliceKind::None, hw); }
  { const char* e = std::getenv("YSKN_Q35_EMB_HOST"); if (e && e[0]) emb_host_ = std::atoi(e); }
  fnorm_ = vec("norm", H_);
  { bool coded = false; for (const TensorDesc& t : m_.c.tensors) if (t.name == "embed_tokens") coded = true;
    if (coded) {                                                         
      const TensorDesc& d = m_.c.tensor("embed_tokens"); const size_t nwords = (size_t)V_ * (H_ / 256) * 4 * d.bits;
      if (d.role != "embedding" || d.layout != "row" || d.rows != V_ || d.cols != H_ || d.physical_rows != V_ || d.L != 12 || d.start != "zero" ||
          d.has_rot_out || d.rot_in.kind != "H512" || d.has_rar || d.stream_bytes != nwords * 4)
        throw std::runtime_error("qwen3_5 engine: unsupported coded embedding (role embedding, row layout, L 12, zero start, H512 input rotation)");
      if (d.bits > 8) throw std::runtime_error("qwen3_5 engine: K = 10 is read for matrices only, not for the embedding");
      emb_K_ = d.bits;
      emb_codes_ = static_cast<uint32_t*>(shared35_buffer(shared_weights_, "embedding/codes", nwords * 4, [&](void* p) {
        upload_weight35(p, m_.c.at<uint32_t>(d.stream_off), nwords * 4); }));
      emb_lut_ = dz35<uint16_t>((size_t)4096 * 2 * 2); upload_weight35(emb_lut_, m_.c.at<uint16_t>(d.lut_off), (size_t)4096 * 2 * 2);
      emb_sc_ = dz35<uint16_t>((size_t)V_ * 2); upload_weight35(emb_sc_, m_.c.at<uint16_t>(d.scale_off), (size_t)V_ * 2);
      const std::vector<int8_t> sg = sign_stream_rule(d.rot_in.rule, d.rot_in.sign_seed, d.rot_in.sign_offset, (size_t)H_);
      emb_sg_ = dz35<int8_t>((size_t)H_); cudaMemcpy(emb_sg_, sg.data(), (size_t)H_, cudaMemcpyHostToDevice);
      emb_rows_ = dz35<uint16_t>((size_t)Pmax_ * H_ * 2); emb_iota_ = dz35<int>((size_t)Pmax_ * 4); launch_q35_iota(emb_iota_, Pmax_, st_);
      for (const TensorDesc& t : m_.c.tensors) if (t.name == "embed_tokens.res" || t.name == "embed_tokens.res2") {   
        const size_t nw2 = (size_t)V_ * (H_ / 256) * 4 * t.bits;                                               
        if (t.role != "embedding" || t.layout != "row" || t.rows != V_ || t.cols != H_ || t.physical_rows != V_ || t.L != 12 || t.start != "zero" ||
            t.has_rot_out || t.rot_in.kind != d.rot_in.kind || t.rot_in.sign_offset != d.rot_in.sign_offset || t.has_rar || t.stream_bytes != nw2 * 4)
          throw std::runtime_error("qwen3_5 engine: unsupported residual embedding table");
        if (t.bits > 8) throw std::runtime_error("qwen3_5 engine: K = 10 is read for matrices only, not for the embedding");
        const bool third = t.name == "embed_tokens.res2";
        uint32_t*& codes = third ? emb3_codes_ : emb2_codes_; uint16_t*& lut = third ? emb3_lut_ : emb2_lut_; uint16_t*& sc = third ? emb3_sc_ : emb2_sc_;
        (third ? emb3_K_ : emb2_K_) = t.bits; codes = dz35<uint32_t>(nw2 * 4); upload_weight35(codes, m_.c.at<uint32_t>(t.stream_off), nw2 * 4);
        lut = dz35<uint16_t>((size_t)4096 * 2 * 2); upload_weight35(lut, m_.c.at<uint16_t>(t.lut_off), (size_t)4096 * 2 * 2);
        sc = dz35<uint16_t>((size_t)V_ * 2); upload_weight35(sc, m_.c.at<uint16_t>(t.scale_off), (size_t)V_ * 2); }
      if (emb3_codes_ && !emb2_codes_) throw std::runtime_error("qwen3_5 engine: embed_tokens.res2 needs embed_tokens.res");
      emb_coded_ = true; }
    else emb_ = vec("embed_tokens", (size_t)V_ * H_, nullptr, emb_host_ != 0); }   
  
  
  { auto sz = [&](const DevTensor& t, int rows) { return std::max((size_t)t.dev.n_workers * rows, (size_t)Pmax_) * t.dev.N; };   
    size_t need = 0;
    for (const Q35Layer& Y : L_) need = std::max({need, Y.full ? sz(Y.q, Mmax_) + sz(Y.k, Mmax_) + sz(Y.v, Mmax_) : sz(Y.qkv, Mmax_) + sz(Y.z, Mmax_),
                                                   Y.full ? sz(Y.o, Mmax_) : sz(Y.out, Mmax_), sz(Y.gate, Mmax_) + sz(Y.up, Mmax_), sz(Y.down, Mmax_)});
    part_ = dz35<float>(need * 4); part_floats_ = need;
    for (Q35Layer& Y : L_) {
      if (Y.full) { Y.q.part = part_; Y.k.part = part_ + sz(Y.q, Mmax_); Y.v.part = part_ + sz(Y.q, Mmax_) + sz(Y.k, Mmax_); Y.o.part = part_; }
      else { Y.qkv.part = part_; Y.z.part = part_ + sz(Y.qkv, Mmax_); Y.out.part = part_; }
      Y.gate.part = part_; Y.up.part = part_ + sz(Y.gate, Mmax_); Y.down.part = part_;
    }
    head_.part = dz35<float>((size_t)head_.dev.n_workers * HM_ * head_.dev.N * 4); }
  if (const char* le = std::getenv("YSKN_LOOP_ADAPTER"); le && le[0]) {
    if (tp_size_ > 1) throw std::runtime_error("Engine35: YSKN_LOOP_ADAPTER is not supported with TP=2");
    if (!xsm_) throw std::runtime_error("Engine35: YSKN_LOOP_ADAPTER requires YSKN_Q35_XSUM=1");
    std::vector<bool> lfull((size_t)nlayers_, false);
    for (int l = 0; l < nlayers_; ++l) lfull[(size_t)l] = L_[(size_t)l].full;
    size_t abytes = 0;
    q35_loop_load(loop_, le, lfull, Pmax_, H_, F_, &abytes);
    if (loop_.on) {
      const int n_extra = loop_.T - 1, n_core = loop_.core_end - loop_.core_start;
      size_t cbytes = 0;
      loop_L_.assign((size_t)n_extra, std::vector<Q35Layer>((size_t)n_core));
#ifdef KVX_ROTG4
      int n_loop_full = 0;
      for (int i = 0; i < n_core; ++i) if (L_[(size_t)(loop_.core_start + i)].full) ++n_loop_full;
      n_loop_full *= n_extra;
      uint16_t* loop_sink_pool = nullptr;
      uint16_t* loop_ring_pool = nullptr;
      if (kvx_on_ && n_loop_full > 0) {
        if (rotg4_sink_elems > 0) {
          loop_sink_pool = dz35<uint16_t>((size_t)n_loop_full * 2 * rotg4_sink_elems * 2);
          cbytes += (size_t)n_loop_full * 2 * rotg4_sink_elems * 2;
        }
        if (rotg4_ring_elems > 0) {
          loop_ring_pool = dz35<uint16_t>((size_t)n_loop_full * 2 * rotg4_ring_elems * 2);
          cbytes += (size_t)n_loop_full * 2 * rotg4_ring_elems * 2;
        }
      }
      int loop_full_idx = 0;
#endif
      for (int e = 0; e < n_extra; ++e) {
        for (int i = 0; i < n_core; ++i) {
          const int lid = loop_.core_start + i;
          Q35Layer E = L_[(size_t)lid];
          if (E.full) {
            E.kp = E.vp = nullptr; E.kps = E.vps = nullptr; E.kps_bf16 = E.vps_bf16 = nullptr;
            E.ksink = E.vsink = nullptr; E.kring = E.vring = nullptr;
            const size_t rows = (size_t)Q35_KVH * max_ctx_;
            if (kvx_on_) {
              E.kc = E.vc = nullptr; E.k8 = E.v8 = nullptr; E.ks = E.vs = nullptr;
              E.kp = dz35<uint8_t>(rows * (size_t)kvx_stride_);
              E.vp = dz35<uint8_t>(rows * (size_t)kvx_stride_);
              E.kps_bf16 = dz35<uint16_t>(rows * 8);
              E.vps_bf16 = dz35<uint16_t>(rows * 8);
              cbytes += rows * (size_t)(2 * (kvx_stride_ + 8));
#ifdef KVX_ROTG4
              if (loop_sink_pool && rotg4_sink_elems > 0) {
                E.ksink = loop_sink_pool + (size_t)(2 * loop_full_idx + 0) * rotg4_sink_elems;
                E.vsink = loop_sink_pool + (size_t)(2 * loop_full_idx + 1) * rotg4_sink_elems;
              }
              if (loop_ring_pool && rotg4_ring_elems > 0) {
                E.kring = loop_ring_pool + (size_t)(2 * loop_full_idx + 0) * rotg4_ring_elems;
                E.vring = loop_ring_pool + (size_t)(2 * loop_full_idx + 1) * rotg4_ring_elems;
              }
              ++loop_full_idx;
#endif
            } else if (kv8_) {
              E.kc = E.vc = nullptr;
              E.k8 = dz35<int8_t>(rows * Q35_HD); E.ks = dz35<float>(rows * 4);
              E.v8 = dz35<int8_t>(rows * Q35_HD); E.vs = dz35<float>(rows * 4);
              cbytes += rows * 520;
            } else {
              E.k8 = E.v8 = nullptr; E.ks = E.vs = nullptr;
              E.kc = dz35<uint16_t>(rows * Q35_HD * 2); E.vc = dz35<uint16_t>(rows * Q35_HD * 2);
              cbytes += rows * Q35_HD * 4;
            }
          } else {
            E.S = dz35<float>((size_t)Q35_GV * Q35_GD * Q35_GD * 4);
            E.hist = dz35<uint16_t>((size_t)3 * Q35_CONV * 2);
            E.pmix = dz35<uint16_t>((size_t)Mmax_ * Q35_CONV * 2);
            E.pab = dz35<float>((size_t)Mmax_ * 96 * 4);
            E.tq = dz35<float>((size_t)HM_ * Q35_GK * Q35_GD * 4);
            E.tk = dz35<float>((size_t)HM_ * Q35_GK * Q35_GD * 4);
            E.tv = dz35<float>((size_t)HM_ * Q35_Z * 4);
            E.tbeta = dz35<float>((size_t)HM_ * Q35_GV * 4);
            E.tg = dz35<float>((size_t)HM_ * Q35_GV * 4);
            cbytes += (size_t)Q35_GV * Q35_GD * Q35_GD * 4 + (size_t)3 * Q35_CONV * 2 +
                      (size_t)Mmax_ * (Q35_CONV * 2 + 96 * 4) +
                      (size_t)HM_ * (2 * Q35_GK * Q35_GD + Q35_Z + 2 * Q35_GV) * 4;
          }
          loop_L_[(size_t)e][(size_t)i] = E;
        }
      }
      layer_rows_ = 0; mlp_stripe_rows_ = 0; sh_max_ = 0;
      std::fprintf(stderr, "[loop] loaded %s: T=%d core=%d..%d coda_lora=%d omega=%.3f ref=%s rms=%d think_only=%d%s (adapter %.1f MiB, extra_caches %.1f MiB)\n",
                   le, loop_.T, loop_.core_start, loop_.core_end, (int)loop_.coda_w.size(),
                   loop_.cd_omega, loop_.cd_ref_first ? "first" : "prev", loop_.cd_rms_match, loop_.cd_think_only,
                   loop_.zero_mode ? " [ZERO]" : "", abytes / 1048576.0, cbytes / 1048576.0);
    }
  }
  
  { const char* e = std::getenv("YSKN_Q35_G6");
    const bool g6_want = gpu_volta_path() ? (!e || !e[0] || std::atoi(e) != 0) : (e && std::atoi(e) != 0);
    if (g6_want && xsm_ && !xsm_part_) {
      auto n = [](const DevTensor& t) { return (size_t)t.dev.N * t.dev.Kc; };
      for (const Q35Layer& Y : L_) g6_.weight_bytes = std::max({g6_.weight_bytes,
        n(Y.q), n(Y.k), n(Y.v), n(Y.qkv), n(Y.z), n(Y.o), n(Y.out), n(Y.gate), n(Y.up), n(Y.down)});
      if (q35_prefill_v2()) {
        if (const char* tile = std::getenv("YSKN_Q35_G6_TILE"); tile && tile[0]) g6_.tile = std::atoi(tile);
        else if (wide_native()) g6_.tile = 4;
      }
      if (const char* stripe = std::getenv("YSKN_Q35_PF_MLP_STRIPE"); stripe && q35_prefill_v2()) {
        const int rows = std::atoi(stripe);
        if (rows == 256 || rows == 512 || rows == 1024) mlp_stripe_rows_ = rows;
      }
      q35_g6_prepare(g6_, m_.sm_count);
      g6_.weights = dz35<uint4>(g6_.weight_bytes); g6_.partial = dz35<long long>(g6_.partial_bytes); g6_.flags = dz35<int>(g6_.flags_bytes);
      std::fprintf(stderr, "[q35_g6] prefill only, temporary workspace %zu bytes\n", g6_.weight_bytes + g6_.partial_bytes + g6_.flags_bytes);
    } }
  const int M = Pmax_;
  h_ = dz35<float>((size_t)M * H_ * 4); xn_ = dz35<uint16_t>((size_t)M * H_ * 2);
  qx_ = dz35<int8_t>((size_t)M * std::max(F_, std::max(H_, z_dim_))); alpha_ = dz35<float>((size_t)M * (std::max(F_, std::max(H_, z_dim_)) / 512) * 4);
  z_ = dz35<float>((size_t)M * z_dim_ * 4); core_ = dz35<float>((size_t)M * z_dim_ * 4);
  gq_ = dz35<float>((size_t)M * ngk_ * Q35_GD * 4); gk_ = dz35<float>((size_t)M * ngk_ * Q35_GD * 4); gv_ = dz35<float>((size_t)M * z_dim_ * 4);
  gbeta_ = dz35<float>((size_t)M * ngv_ * 4); gg_ = dz35<float>((size_t)M * ngv_ * 4);
  if (M >= 128) {
    const char* e_gdn = std::getenv("YSKN_Q35_PF_CHUNK_GDN");
    const bool gdn_on = !gpu_volta_path() && (!e_gdn || !e_gdn[0] || std::atoi(e_gdn) != 0);
    if (gdn_on) {
      size_t fr_g = 0, tot_g = 0;
      const int nc = M / 64;
      const size_t wy_wu = (size_t)nc * ngv_ * 64 * Q35_GD * sizeof(float);
      const size_t wy_a  = (size_t)nc * ngv_ * 64 * 64 * sizeof(float);
      if (cudaMemGetInfo(&fr_g, &tot_g) == cudaSuccess && fr_g > (wy_wu * 2 + wy_a) + ((size_t)512 << 20)) {
        wy_w_ = dz35<float>(wy_wu);
        wy_u_ = dz35<float>(wy_wu);
        wy_a_ = dz35<float>(wy_a);
      }
    }
  }
#ifdef KVX_ROTG4
  if (kvx_on_ && M >= 128) {
    const char* e_fa3 = std::getenv("YSKN_Q35_PF_FA3");
    const bool fa3_on = (cc_ >= 89) && !gpu_volta_path() && (!e_fa3 || !e_fa3[0] || std::atoi(e_fa3) != 0);
    if (fa3_on) {
      size_t fr_f = 0, tot_f = 0;
      if (cudaMemGetInfo(&fr_f, &tot_f) == cudaSuccess) {
        const int want_cap = ((std::min(max_ctx_, 131072) + 63) / 64) * 64;
        for (int try_cap : {want_cap, 65536, 32768}) {
          if (try_cap > want_cap || try_cap <= 0) continue;
          const int c64 = ((try_cap + 63) / 64) * 64;
          const size_t kv_bytes = (size_t)kvh_ * c64 * Q35_HD;
          const size_t sc_bytes = (size_t)kvh_ * c64 * sizeof(float);
          const size_t total_sc = 2 * kv_bytes + 2 * sc_bytes;
          if (fr_f > total_sc + ((size_t)768 << 20)) {
            fa2_sc_k_   = dz35<uint8_t>(kv_bytes);
            fa2_sc_vt_  = dz35<uint8_t>(kv_bytes);
            fa2_sc_ksc_ = dz35<float>(sc_bytes);
            fa2_sc_vsc_ = dz35<float>(sc_bytes);
            fa2_sc_cap_ = c64;
            std::fprintf(stderr, "[q35_fa3] ephemeral fp8 scratch cap=%d tokens (%.1f MiB, 4-bit KV unchanged)\n",
                         fa2_sc_cap_, total_sc / 1048576.0);
            break;
          }
        }
      }
    }
  }
#endif
  q16_ = dz35<uint16_t>((size_t)M * nh_ * Q35_HD * 2); gate16_ = dz35<uint16_t>((size_t)M * nh_ * Q35_HD * 2);
  { const char* u = std::getenv("YSKN_Q35_ATX_SPLITS"); if (u && std::atoi(u) > 0) atx_splits_ = std::min(64, std::atoi(u));   
    const char* l = std::getenv("YSKN_Q35_ATX_LONG"); if (l) atx_long_ = std::atoi(l); }
  atx_short_ = std::min(atx_short_, atx_splits_);
  { const int ns = std::max(splits_, atx_splits_);
    pm_ = dz35<float>((size_t)Mmax_ * ns * nh_ * 4); pl_ = dz35<float>((size_t)Mmax_ * ns * nh_ * 4); pacc_ = dz35<float>((size_t)Mmax_ * ns * nh_ * Q35_HD * 4); }
  pos_slices_ = dz35<int>(64 * 4); mtp_pos_slices_ = dz35<int>(64 * 4);
  if (Pmax_ > Mmax_) { pmix_big_ = dz35<uint16_t>((size_t)Pmax_ * conv_dim_ * 2); pab_big_ = dz35<float>((size_t)Pmax_ * ab_dim_ * 4); }
  rope_ = dz35<float2>((size_t)max_ctx_ * (Q35_RD / 2) * sizeof(float2)); launch_q35_rope_table(rope_, max_ctx_, st_, 0, yarn2_);
  logits_ = dz35<float>((size_t)HM_ * V_local_ * 4); blk_val_ = dz35<float>((size_t)HM_ * 256 * 4); blk_idx_ = dz35<int>((size_t)HM_ * 256 * 4);
  blk_max_ = dz35<float>((size_t)HM_ * 256 * 4); blk_sum_ = dz35<float>((size_t)HM_ * 256 * 4);
  tk_val_ = dz35<float>((size_t)HM_ * 256 * 8 * 4); tk_idx_ = dz35<int>((size_t)HM_ * 256 * 8 * 4);
  d_pos_ = dz35<int>(4); d_toks_ = dz35<int>((size_t)M * 4); d_next8_ = dz35<int>((size_t)M * 4); d_target8_ = dz35<int>((size_t)M * 4); d_nll8_ = dz35<float>((size_t)M * 4);
  top_val_ = dz35<float>((size_t)M * 8 * 4); top_idx_ = dz35<int>((size_t)M * 8 * 4);
  cnt_ = dz35<unsigned>((size_t)M * 4); am_cnt_ = dz35<unsigned>((size_t)HM_ * 4); tk_cnt_ = dz35<unsigned>((size_t)HM_ * 4);
  qx2_ = dz35<int8_t>((size_t)Mmax_ * H_); alpha2_ = dz35<float>((size_t)Mmax_ * (H_ / 512) * 4); fin_cnt_ = dz35<unsigned>(64 * 4);   
  d_smp_ = dz35<Q35SmpParams>(sizeof(Q35SmpParams)); kj_val_ = dz35<float>((size_t)HM_ * 256 * Q35_SMP_K * 4);   
  kj_idx_ = dz35<int>((size_t)HM_ * 256 * Q35_SMP_K * 4); kj_cnt_ = dz35<unsigned>((size_t)HM_ * 4);
  { const char* v = std::getenv("YSKN_SMP_VERSION"); smp_p_.version = (v && v[0] == '2') ? 2 : 3; }   
                                                                       
  cudaMemcpy(d_smp_, &smp_p_, sizeof(Q35SmpParams), cudaMemcpyHostToDevice);
  { const char* f = std::getenv("YSKN_Q35_FIN"); if (f && f[0]) opt_fin_ = std::atoi(f); }
  { const char* f = std::getenv("YSKN_Q35_FLOW"); if (f && f[0]) opt_flow_ = std::atoi(f); }
  if (loop_.on || tp_size_ > 1 || gpu_volta_path()) { opt_fin_ = 0; opt_flow_ = 0; if (loop_.on) { mlp_stripe_rows_ = 0; layer_rows_ = 0; sh_max_ = 0; } }
  qxd_ = dz35<int8_t>((size_t)8 * F_); ald_ = dz35<float>((size_t)8 * (F_ / 512) * 4); usd_ = dz35<float>(64 * 4);   
  flow_cnt_ = dz35<unsigned>((size_t)nlayers_ * 64 * 4);
  { const char* f = std::getenv("YSKN_Q35_FLOW_TRACE"); if (f && f[0] == '1') flow_trace_ = dz35<unsigned long long>((size_t)4 * 16384 * 8); }
  flow_prepare();
  { const char* u = std::getenv("YSKN_Q35_ATX"); if (u && u[0]) atx_ = std::atoi(u); }
  if (kv_fp16_ && !atx_) throw std::runtime_error("FP16 KV requires ATX attention");
  if (kvx_on_) {
    if (!atx_) throw std::runtime_error("RotG4 requires ATX attention (YSKN_Q35_ATX=1)");
#ifdef KVX_ROTG4
    const size_t pf_ring_bytes = (rotg4_pf_kring_ != nullptr) ? ((size_t)2 * kvh_ * Pmax_ * Q35_HD * 2) : 0;
    std::fprintf(stderr, "[KV-PROTOCOL] target_kv=rotg4 (sink=%d local=%d ring=%d pf_stage=%.1fMiB; %dB payload + 8B scale = %d B/tok; %.1f MiB KV vs %.1f MiB INT8)\n",
                 rotg4_sink_, rotg4_local_, rotg4_ring_cap_,
                 pf_ring_bytes / 1048576.0,
                 kvx_stride_, cap_nfull * kvh_ * 2 * (kvx_stride_ + 8),
                 (cap_bytes + pf_ring_bytes) / 1048576.0, cap_bytes_i8ref / 1048576.0);
#endif
  } else {
    std::fprintf(stderr, "[KV-PROTOCOL] target_kv=%s\n", kv8_ ? "int8-row-f32-scale" : (kv_fp16_ ? "fp16" : "bf16"));
  }
  { const char* u = std::getenv("YSKN_ATX_VSP"); if (u && u[0]) atx_vsp_ = std::atoi(u); }
  if (tbcap_) std::fprintf(stderr, "[TB-CAP] capacity mode (k=%d): packed K streams %d/%d, packed V streams %d/%d; KV of the attention layers %.1f MiB (INT8 containers: %.1f MiB); staging %d rows\n",
                           tbcap_kb_, cap_pk_k, cap_nfull, cap_pk_v, cap_nfull, cap_bytes / 1048576.0, cap_bytes_i8ref / 1048576.0, stg_rows_);
  { const char* u = std::getenv("YSKN_L2PF"); if (u && u[0]) l2pf_ = std::atoi(u);
    const char* nm[3] = {"YSKN_L2PF_GU", "YSKN_L2PF_DN", "YSKN_L2PF_IN"};
    for (int i = 0; i < 3; ++i) { const char* v = std::getenv(nm[i]); if (v && v[0]) l2pf_mb_[i] = std::atof(v); } }
  if (!gpu_sm90_features()) { l2pf_ = 0; l2pf2_mb_ = 0.0; }   // the bulk L2 prefetch needs sm_90+ code (q35_kernels.cu)
  { const char* u = std::getenv("YSKN_Q35_PMATH"); if (u && u[0]) kz_ = std::atoi(u); }
  if (kvx_on_ && kz_) throw std::runtime_error("RotG4 does not support PMATH");
  apply_kz();
  { const char* f = std::getenv("YSKN_Q35_FA"); if (f && f[0]) fa_ = std::atoi(f); const char* s = std::getenv("YSKN_Q35_FA_SPLITS"); if (s && std::atoi(s) > 0) fa_splits_ = std::min(32, std::atoi(s)); }
  if (xsm_) { us_ = dz35<float>((size_t)M * 4); S_ = dz35<float>((size_t)M * Q35_SST * 4); ybuf_ = dz35<float>(part_floats_ * 4); }
  if (tp_size_ == 2) {
    const size_t ar_bytes = std::max((size_t)M * H_ * 4, (size_t)64 * H_ * sizeof(long long));
    ar_buf_ = dz35<float>(ar_bytes);
    ar_tmp_ = dz35<long long>((size_t)64 * H_ * sizeof(long long));
    amax_buf_ = dz35<float>((size_t)64 * sizeof(float));
    amax_tmp_ = dz35<float>((size_t)64 * sizeof(float));
    if (tp_host_bf16_) {
      const size_t bf_bytes = (size_t)M * H_ * sizeof(uint16_t);
      bf16_tx_ = dz35<uint16_t>(bf_bytes);
      bf16_rx_ = dz35<uint16_t>(bf_bytes);
    }
    cudaStreamCreateWithFlags(&st_tp_d2h_, cudaStreamNonBlocking);
    cudaStreamCreateWithFlags(&st_tp_h2d_, cudaStreamNonBlocking);
    cudaEventCreateWithFlags(&ev_tp0_, cudaEventDisableTiming);
    cudaEventCreateWithFlags(&ev_tp1_, cudaEventDisableTiming);
    cudaEventCreateWithFlags(&ev_ar_done0_, cudaEventDisableTiming);
    cudaEventCreateWithFlags(&ev_ar_done1_, cudaEventDisableTiming);
    for (int k = 0; k < kTpChunks; ++k) {
      cudaEventCreateWithFlags(&ev_tp_d2h_[k], cudaEventDisableTiming);
      cudaEventCreateWithFlags(&ev_tp_h2d_[k], cudaEventDisableTiming);
    }
    if (tp_head_shard_) {
      tp_val_ = dz35<float>((size_t)HM_ * 4); tp_idx_ = dz35<int>((size_t)HM_ * 4);
      tp_k20v_ = dz35<float>((size_t)HM_ * Q35_SMP_K * 4); tp_k20i_ = dz35<int>((size_t)HM_ * Q35_SMP_K * 4);
      tp_nll_max_ = dz35<float>((size_t)HM_ * 4); tp_nll_sum_ = dz35<float>((size_t)HM_ * 4); tp_nll_tlog_ = dz35<float>((size_t)HM_ * 4);
      if (tp_rank_ == 0) {
        tp_val1_ = dz35<float>((size_t)HM_ * 4); tp_idx1_ = dz35<int>((size_t)HM_ * 4);
        tp_tv1_ = dz35<float>((size_t)M * 8 * 4); tp_ti1_ = dz35<int>((size_t)M * 8 * 4);
        tp_k20v1_ = dz35<float>((size_t)HM_ * Q35_SMP_K * 4); tp_k20i1_ = dz35<int>((size_t)HM_ * Q35_SMP_K * 4);
        tp_nll_max1_ = dz35<float>((size_t)HM_ * 4); tp_nll_sum1_ = dz35<float>((size_t)HM_ * 4); tp_nll_tlog1_ = dz35<float>((size_t)HM_ * 4);
      }
    }
    if (tp_rank_ == 0) {
      int m0 = 0, m1 = 0;
      cudaDeviceGetAttribute(&m0, cudaDevAttrCanMapHostMemory, dev_id_);
      cudaDeviceGetAttribute(&m1, cudaDevAttrCanMapHostMemory, peer_dev_id_);
      if (m0 && m1 && !tp_host_legacy_) {
        cudaError_t he0 = cudaHostAlloc(&h_ar0_, ar_bytes, cudaHostAllocMapped | cudaHostAllocPortable);
        cudaError_t he1 = (he0 == cudaSuccess)
                              ? cudaHostAlloc(&h_ar1_, ar_bytes, cudaHostAllocMapped | cudaHostAllocPortable)
                              : he0;
        if (he0 == cudaSuccess && he1 == cudaSuccess) {
          tp_host_mapped_ = true;
        } else {
          cudaGetLastError();
          if (h_ar0_) { cudaFreeHost(h_ar0_); h_ar0_ = nullptr; }
          if (h_ar1_) { cudaFreeHost(h_ar1_); h_ar1_ = nullptr; }
        }
      }
      if (!h_ar0_) {
        cudaMallocHost(&h_ar0_, ar_bytes);
        cudaMallocHost(&h_ar1_, ar_bytes);
      }
      cudaMallocHost(&h_tp_tmp_, (size_t)256 * 1024);
    }
  }
  cudaMallocHost(&h_pin_, (size_t)PIN_N * 4); cudaMallocHost(&h_pinf_, (size_t)PINF_N * 4); cudaMallocHost(&h_dec_, (size_t)max_ctx_ * 4);
  d_wk_ = dz35<uint8_t>(128); cudaMallocHost(&h_wk_, 4 * 128);           
  cudaStreamSynchronize(st_);
  const cudaError_t e = cudaGetLastError(); if (e != cudaSuccess) throw std::runtime_error(std::string("Engine35 load: ") + cudaGetErrorString(e));
  size_t fr = 0, tot = 0; cudaMemGetInfo(&fr, &tot);
  std::fprintf(stderr, "[qwen3_5] %d layers loaded (tp=%d rank=%d dev=%d%s), LNORD codes %.2f GB, free %.1f / %.1f GB\n",
               nlayers_, tp_size_, tp_rank_, dev_id_, gpu_volta_path() ? " volta=1" : "", lno_bytes_ / 1e9, fr / 1e9, tot / 1e9);
  if (tp_size_ == 2 && tp_rank_ == 0) {
    TpConfig pcfg{};
    pcfg.tp_size = 2; pcfg.tp_rank = 1; pcfg.dev_id = peer_dev_id_; pcfg.peer_dev_id = dev_id_;
    pcfg.same_gpu = tp_same_gpu_; pcfg.head_shard = tp_head_shard_;
    { DevGuard g(peer_dev_id_); peer_.reset(new Engine35(path, max_ctx, flags, pcfg)); }
    peer_->tp_p2p_ = tp_p2p_;
    if (tp_host_mapped_) {
      cudaError_t g0 = cudaHostGetDevicePointer(&d_h_ar0_, h_ar0_, 0);
      cudaError_t g1 = cudaHostGetDevicePointer(&d_h_ar1_, h_ar1_, 0);
      cudaError_t g2 = cudaErrorUnknown, g3 = cudaErrorUnknown;
      {
        DevGuard g(peer_dev_id_);
        g2 = cudaHostGetDevicePointer(&peer_->d_h_ar0_, h_ar0_, 0);
        g3 = cudaHostGetDevicePointer(&peer_->d_h_ar1_, h_ar1_, 0);
      }
      if (g0 != cudaSuccess || g1 != cudaSuccess || g2 != cudaSuccess || g3 != cudaSuccess) {
        cudaGetLastError();
        tp_host_mapped_ = false;
        d_h_ar0_ = d_h_ar1_ = nullptr;
        peer_->d_h_ar0_ = peer_->d_h_ar1_ = nullptr;
      }
    }
    const char* mode_s = (tp_same_gpu_ && tp_p2p_opt_)
                             ? "same-gpu-fused"
                             : (tp_p2p_ ? "p2p-pull"
                                        : (tp_host_legacy_
                                               ? "pinned-host-legacy"
                                               : (tp_host_bf16_
                                                      ? "pinned-host-async-bf16"
                                                      : (tp_host_mapped_ && tp_host_zc_ ? "pinned-host-async-zc"
                                                                                         : "pinned-host-async"))));
    std::fprintf(stderr, "[qwen3_5] TP=2 ready (dev %d + dev %d, mode=%s, head=%s, rank0=%.2f GB, rank1=%.2f GB)\n",
                 dev_id_, peer_dev_id_, mode_s, tp_head_shard_ ? "sharded" : "replicated",
                 lno_bytes_ / 1e9, peer_->lno_bytes_ / 1e9);
  }
}
Engine35::~Engine35() {
  if (peer_) {
    DevGuard g(peer_->dev_id_);
    peer_.reset();
  }
  DevGuard self_g(dev_id_);
  cudaStreamSynchronize(st2_); cudaStreamSynchronize(st_);
  if (kz_) { q35_set_pm(0, st_); q35_flow_set_pm(0, st_); pfa_set_pm(0, st_); cudaStreamSynchronize(st_); }   
                                                                       
  if (gexec_) cudaGraphExecDestroy(gexec_);
  if (gexec_alt_) cudaGraphExecDestroy(gexec_alt_);
  for (auto& kv : pgraph_) cudaGraphExecDestroy(kv.second);
  for (auto& kv : mtp_.graphs) cudaGraphExecDestroy(kv.second);
  for (auto& kv : rgraph_) cudaGraphExecDestroy(kv.second);
  for (auto& kv : ms_graph_) cudaGraphExecDestroy(kv.second);
  for (auto& kv : ms_dgraph_) cudaGraphExecDestroy(kv.second);
  for (auto& kv : ms_cgraph_) cudaGraphExecDestroy(kv.second);
  if (msd_h_) cudaFreeHost(msd_h_);
  if (msd_hseed_) cudaFreeHost(msd_hseed_);
  if (ms_hgrp_) cudaFreeHost(ms_hgrp_);
  if (ms_hprm_) cudaFreeHost(ms_hprm_);
  if (h_ar0_) cudaFreeHost(h_ar0_);
  if (h_ar1_) cudaFreeHost(h_ar1_);
  if (h_tp_tmp_) cudaFreeHost(h_tp_tmp_);
  if (h_pin_) cudaFreeHost(h_pin_);
  if (h_pinf_) cudaFreeHost(h_pinf_);
  if (h_dec_) cudaFreeHost(h_dec_);
  if (h_wk_) cudaFreeHost(h_wk_);
  snap_free();
  if(nb_st_){cudaStreamSynchronize(nb_st_);cudaStreamDestroy(nb_st_);}
  for(int i=0;i<2;++i){if(nb_e1_[i])cudaEventDestroy(nb_e1_[i]);if(nb_e2_[i])cudaEventDestroy(nb_e2_[i]);}
  if (st_tp_d2h_) { cudaStreamSynchronize(st_tp_d2h_); cudaStreamDestroy(st_tp_d2h_); }
  if (st_tp_h2d_) { cudaStreamSynchronize(st_tp_h2d_); cudaStreamDestroy(st_tp_h2d_); }
  for (int k = 0; k < kTpChunks; ++k) {
    if (ev_tp_d2h_[k]) cudaEventDestroy(ev_tp_d2h_[k]);
    if (ev_tp_h2d_[k]) cudaEventDestroy(ev_tp_h2d_[k]);
  }
  if (ev_tp0_) cudaEventDestroy(ev_tp0_);
  if (ev_tp1_) cudaEventDestroy(ev_tp1_);
  if (ev_ar_done0_) cudaEventDestroy(ev_ar_done0_);
  if (ev_ar_done1_) cudaEventDestroy(ev_ar_done1_);
  devmem_release(this);                                                 
  cudaStreamDestroy(st_);
  cudaEventDestroy(ev_v_); cudaEventDestroy(ev_rp_); cudaStreamDestroy(st2_);
  cudaStreamSynchronize(st3_); cudaEventDestroy(ev_g_); cudaEventDestroy(ev_pf_); cudaStreamDestroy(st3_);
}
void Engine35::reset() {
  replay_fence();
  snap_drop(); ++sh_epoch_;
  fa2_sc_layer_ = -1; fa2_sc_rot_end_ = 0;                                           
  pos_ = 0; last_M_ = 0; pre_committed_ = false; launch_set_int(d_pos_, 0, st_);
  if (xsm_) { cudaMemsetAsync(part_, 0, part_floats_ * 4, st_);          
              cudaMemsetAsync(head_.part, 0, (size_t)head_.dev.n_workers * HM_ * head_.dev.N * 4, st_); }
  for (Q35Layer& Y : L_) if (!Y.full) { cudaMemsetAsync(Y.S, 0, (size_t)ngv_ * Q35_GD * Q35_GD * 4, st_); cudaMemsetAsync(Y.hist, 0, (size_t)3 * conv_dim_ * 2, st_); }
  for (auto& passL : loop_L_) for (Q35Layer& E : passL) if (!E.full) {
    cudaMemsetAsync(E.S, 0, (size_t)ngv_ * Q35_GD * Q35_GD * 4, st_);
    cudaMemsetAsync(E.hist, 0, (size_t)3 * conv_dim_ * 2, st_);
  }
  if (loop_.on && loop_.d_think_state) cudaMemsetAsync(loop_.d_think_state, 0, 4, st_);
  if (mtp_.on) cudaMemsetAsync(mtp_.pend, 0, (size_t)H_ * 2, st_);   
  if (peer_) { DevGuard g(peer_->dev_id_); peer_->reset(); }
  cudaStreamSynchronize(st_);
}
void Engine35::gemv(std::initializer_list<DevTensor*> ts, int M) { gemv(ts, M, false); }
void Engine35::gemv(std::initializer_list<DevTensor*> ts, int M, bool normed, const GemvLaunch* fin) {
  GemvLaunch P{}; P.M = M; P.stage_bytes = 0;
  const bool xw = xsmc_ && !xsm_part_ && M > 16 && M <= xw_rows_;   // exact-sum pass of 17..64 rows (int64 partials, mode 0)
  for (DevTensor* t : ts) { const int ctas = (t->dev.N / 64 + GEMV_WARPS - 1) / GEMV_WARPS;
    P.seg[P.n_seg] = GemvSeg{t->dev, pt(*t, M), P.n_ctas};
    if (xsmc_ && !xsm_part_ && M >= 4 && t->nw_big > 0) P.seg[P.n_seg].t.n_workers = t->nw_big;   
    if (xw) P.seg[P.n_seg].t.n_workers = xw_nw(*t, M);
    P.max_workers = std::max(P.max_workers, P.seg[P.n_seg].t.n_workers); P.n_seg++; P.n_ctas += ctas; }
  P.qx = in2_ ? qx2_ : qx_; P.alpha = in2_ ? alpha2_ : alpha_; in2_ = false;   
  P.lo = lo_now_ ? 1 : 0;                                                
  if (fin) { P.f_mode = fin->f_mode; P.f_tau = fin->f_tau; P.f_sg_out = fin->f_sg_out; P.f_h = fin->f_h; P.f_w = fin->f_w; P.f_sg_in = fin->f_sg_in;
             P.f_qx = fin->f_qx; P.f_alpha = fin->f_alpha; P.f_S = fin->f_S; P.f_xu = fin->f_xu; P.f_cnt = fin->f_cnt; }
  if (xsmc_) { P.xsum = 1; P.us_out = us_; P.amax_in = amax_in_; amax_in_ = nullptr; P.xsm_part = xsm_part_;    
    if (normed && M > xw_rows_) { P.xsm_S = S_; P.xsm_sst = Q35_SST; P.xsm_nb = H_ / 512; P.xsm_n = (float)H_; P.xsm_eps = eps_; }
    if (xsm_part_ && M <= 16) for (DevTensor* t : ts) if (t->dev.n_workers > 24) throw std::runtime_error("Engine35: XSUM partials need <= 24 workers"); }
  else amax_in_ = nullptr;
  if (xw) { gemv_xw(P); return; }
  if ((pfa_ && M > Mmax_) || (xsmc_ && M > 16)) {                       
    if (!pfa_eligible(P)) throw std::runtime_error("Engine35: GEMM launch not PFA-eligible");
    if (launch_q35_g6(P, g6_, smp_p_.pm, st_)) return;
    launch_pfa(P, pfa_, pfa_wpc_, st_); return; }
  if (!lnord_eligible(P)) throw std::runtime_error("Engine35: GEMV launch not LNORD-eligible");
  if (pf2_live_) {                                                       
    Q35Pf f; int s = 0; const size_t cap = (size_t)(l2pf2_mb_ * 1048576.0 / (double)std::max<size_t>(1, std::min<size_t>(2, ts.size())));
    for (DevTensor* t : ts) { if (s >= 2 || !t->dev.lno) continue;
      const size_t n = (size_t)(t->dev.N / 16) * (size_t)(t->dev.Kc / 512) * (size_t)t->dev.k_default * 512;
      f.p[s] = t->dev.lno; f.n[s] = std::min(n, cap) & ~(size_t)15; ++s; }
    cudaStreamWaitEvent(st3_, ev_g_, 0); launch_l2pf(f, st3_); }
  launch_lnord(P, st_);
  if (pf2_live_) cudaEventRecord(ev_g_, st_);
  if (xsmc_ && !xsm_part_ && M <= 16 && !P.f_mode) chk_after(ts, M, P.qx, P.alpha);   
}
int Engine35::xw_nw(const DevTensor& t, int M) const {
  const int G = t.dev.Kc / 512, base = t.nw_big > 0 ? t.nw_big : t.dev.n_workers;
  return std::max(1, std::min(G, (base * std::max(1, xw_nws_) + M - 1) / M));
}
// The K split of an exact-sum wide GEMV launch (one worker count for its segments): the count with the shortest estimated time when
// the CTAs (worker 0 first, as the grid is dispatched) go greedily to `slots` places, the work of a CTA being its 512-column groups,
// plus xw_gamma_ / 100 group times per wave of CTAs.  Any split gives the same int64 sums; this only balances the GPU.
int Engine35::xw_pick(const GemvLaunch& P, int cols_per_cta, int slots) {
  const int G = P.seg[0].t.Kc / 512;
  std::vector<int> key{G, cols_per_cta, slots, xw_gamma_};
  std::vector<int> ctas;
  for (int s = 0; s < P.n_seg; ++s) { const int c = (P.seg[s].t.N + cols_per_cta - 1) / cols_per_cta; ctas.push_back(c); key.push_back(c); }
  const auto it = xw_pick_cache_.find(key); if (it != xw_pick_cache_.end()) return it->second;
  int best = 1; double best_t = 1e300;
  for (int nw = 1; nw <= G; ++nw) {
    std::vector<double> h((size_t)std::max(1, slots), 0.0);              // finish times of the places (a min-heap)
    auto later = [](double a, double b) { return a > b; };
    long long n = 0;
    for (int w = 0; w < nw; ++w) { const double work = (double)((G - w + nw - 1) / nw);
      for (int c : ctas) for (int i = 0; i < c; ++i) { std::pop_heap(h.begin(), h.end(), later); h.back() += work; std::push_heap(h.begin(), h.end(), later); ++n; } }
    const double span = *std::max_element(h.begin(), h.end()), waves = (double)((n + slots - 1) / std::max(1, slots));
    const double t = span + xw_gamma_ / 100.0 * waves;
    if (t < best_t - 1e-9) { best_t = t; best = nw; }
  }
  xw_pick_cache_.emplace(key, best);
  return best;
}
// One exact-sum GEMV of 17..64 rows; P has xsum set and the worker counts of its segments.  Any kernel and any K split give the
// same int64 sums.
void Engine35::gemv_xw(GemvLaunch& P) {
  P.xsm_S = nullptr;
  if (P.M < 17 || P.M > 64 || !P.xsum || P.xsm_part || P.lo || !P.us_out) throw std::runtime_error("Engine35: exact-sum wide GEMV: bad launch");
  const int v = P.M <= 32 ? xw_v32_ : xw_v64_;
  if (xw_nws_ == 0) {                                                   // K split for this launch shape
    const int nw = v == 1 ? xw_pick(P, 64, 2 * m_.sm_count) : xw_pick(P, 16 * xw_wpc_, (xw_wpc_ <= 4 ? 2 : 1) * m_.sm_count);
    P.max_workers = 0;
    for (int s = 0; s < P.n_seg; ++s) { P.seg[s].t.n_workers = std::min(nw, P.seg[s].t.Kc / 512); P.max_workers = std::max(P.max_workers, P.seg[s].t.n_workers); }
  }
  if (v == 1) {                                                         // the 32-row GEMV (twice for 33..64 rows: rows 0..31, 32..)
    for (int r0 = 0; r0 < P.M; r0 += 32) {
      GemvLaunch Q = P; Q.M = std::min(32, P.M - r0);
      if (r0) { for (int s = 0; s < Q.n_seg; ++s) Q.seg[s].part = reinterpret_cast<float*>(reinterpret_cast<long long*>(P.seg[s].part) + (size_t)r0 * P.seg[s].t.N);
                Q.qx = P.qx + (size_t)r0 * P.seg[0].t.Kc; Q.alpha = P.alpha + (size_t)r0 * (P.seg[0].t.Kc / 512); Q.us_out = P.us_out + r0;
                if (Q.amax_in) Q.amax_in = P.amax_in + r0; }
      if (Q.M <= 16) { if (!lnord_eligible(Q)) throw std::runtime_error("Engine35: exact-sum GEMV tail not LNORD-eligible"); launch_lnord(Q, st_); }   // a short tail
      else { if (!lnord_xw_eligible(Q)) throw std::runtime_error("Engine35: exact-sum wide GEMV not LNORD-eligible"); launch_lnord_xw(Q, st_); }
    }
    return; }
  if (!pfa_eligible(P)) throw std::runtime_error("Engine35: exact-sum wide GEMV not PFA-eligible");
  launch_pfa_xw(P, xw_wpc_, st_);
}
// Test hook: the exact-sum wide GEMV of tensor `name` ("L<l>.<field>" or "head") for M rows against 16-row launches of the same
// inputs (random int8 rows, scales with zeros and wide ranges).  variant 0 = the current setting, 1 = the staged-input kernel,
// 2 = the 32/64-row GEMV.  out4 = {int64 sums that differ, row scales that differ, first differing sum (or -1), sums compared}.
int Engine35::test_xsum(const std::string& name, int M, unsigned seed, int variant, long long* out4) {
  if (M < 17 || M > 64 || !xsm_ || xsm_part_) throw std::runtime_error("test_xsum: M must be 17..64 (exact-sum mode)");
  DevTensor* t = name == "head" ? &head_ : tensor_by_name(name);
  const int N = t->dev.N, Kc = t->dev.Kc, G = Kc / 512;
  replay_fence(); cudaStreamSynchronize(st_);
  std::vector<int8_t> hq((size_t)M * Kc); std::vector<float> ha((size_t)M * G);
  unsigned long long r = 0x9E3779B97F4A7C15ull ^ seed;
  auto nx = [&]() { r ^= r << 13; r ^= r >> 7; r ^= r << 17; return r; };
  for (int i = 0; i < M; ++i) {
    for (int k = 0; k < Kc; ++k) { int v = (int)(nx() % 255) - 127; hq[(size_t)i * Kc + k] = (int8_t)v; }
    for (int g = 0; g < G; ++g) { const double u = (double)(nx() % 1000000) / 1e6; ha[(size_t)i * G + g] = (float)(1e-3 + u); }
    if (i % 5 == 1) for (int k = 0; k < 512; ++k) hq[(size_t)i * Kc + (size_t)((i * 7) % G) * 512 + k] = 0;   // a zero group
    if (i % 7 == 2) ha[(size_t)i * G + (i % G)] = 3.0e4f;                                                       // one large scale
    if (i % 11 == 3) ha[(size_t)i * G + ((i + 3) % G)] = 0.f;                                                   // a zero scale
    if (i % 13 == 4) ha[(size_t)i * G + ((i + 5) % G)] = 1.0e-30f;                                              // a tiny scale
    if (i == M - 1 && M > 20) for (int g = 0; g < G; ++g) ha[(size_t)i * G + g] = 0.f;                          // a row of zero scales
    if (i % 3 == 0) for (int k = 0; k < 64; ++k) hq[(size_t)i * Kc + k] = (int8_t)((k & 1) ? 127 : -127);       // extreme values
  }
  int8_t* dq = nullptr; float* da = nullptr; long long *pa = nullptr, *pb = nullptr; float *ua = nullptr, *ub = nullptr;
  const size_t nsum = (size_t)M * N;
  if (cudaMalloc(&dq, hq.size()) != cudaSuccess || cudaMalloc(&da, ha.size() * 4) != cudaSuccess || cudaMalloc(&pa, nsum * 8) != cudaSuccess ||
      cudaMalloc(&pb, nsum * 8) != cudaSuccess || cudaMalloc(&ua, 64 * 4) != cudaSuccess || cudaMalloc(&ub, 64 * 4) != cudaSuccess) {
    cudaFree(dq); cudaFree(da); cudaFree(pa); cudaFree(pb); cudaFree(ua); cudaFree(ub); cudaGetLastError(); throw std::runtime_error("test_xsum: out of memory"); }
  cudaMemcpy(dq, hq.data(), hq.size(), cudaMemcpyHostToDevice); cudaMemcpy(da, ha.data(), ha.size() * 4, cudaMemcpyHostToDevice);
  cudaMemsetAsync(pa, 0, nsum * 8, st_); cudaMemsetAsync(pb, 0, nsum * 8, st_); cudaMemsetAsync(ua, 0xff, 64 * 4, st_); cudaMemsetAsync(ub, 0xfe, 64 * 4, st_);
  cudaDeviceSynchronize();                                                // st_ does not wait for the legacy stream
  for (int c = 0; c < M; c += 16) {                                       // reference: the 16-row launches of gemv()
    const int rows = std::min(16, M - c);
    GemvLaunch P{}; P.M = rows; P.stage_bytes = 0; P.seg[0] = GemvSeg{t->dev, reinterpret_cast<float*>(pa + (size_t)c * N), 0}; P.n_seg = 1;
    if (rows >= 4 && t->nw_big > 0) P.seg[0].t.n_workers = t->nw_big;
    P.max_workers = P.seg[0].t.n_workers; P.n_ctas = (N / 64 + GEMV_WARPS - 1) / GEMV_WARPS;
    P.qx = dq + (size_t)c * Kc; P.alpha = da + (size_t)c * G; P.xsum = 1; P.us_out = ua + c;
    if (!lnord_eligible(P)) throw std::runtime_error("test_xsum: reference launch not eligible");
    launch_lnord(P, st_);
  }
  const int sv32 = xw_v32_, sv64 = xw_v64_;
  if (variant == 1) xw_v32_ = xw_v64_ = 0; else if (variant == 2) xw_v32_ = xw_v64_ = 1;
  try {
    GemvLaunch P{}; P.M = M; P.stage_bytes = 0; P.seg[0] = GemvSeg{t->dev, reinterpret_cast<float*>(pb), 0}; P.n_seg = 1;
    P.seg[0].t.n_workers = xw_nw(*t, M); P.max_workers = P.seg[0].t.n_workers; P.n_ctas = (N / 64 + GEMV_WARPS - 1) / GEMV_WARPS;
    P.qx = dq; P.alpha = da; P.xsum = 1; P.us_out = ub;
    gemv_xw(P);
  } catch (...) { xw_v32_ = sv32; xw_v64_ = sv64; cudaFree(dq); cudaFree(da); cudaFree(pa); cudaFree(pb); cudaFree(ua); cudaFree(ub); throw; }
  xw_v32_ = sv32; xw_v64_ = sv64;
  cudaStreamSynchronize(st_);
  const cudaError_t e = cudaGetLastError();
  std::vector<long long> A(nsum), B(nsum); std::vector<float> UA(64), UB(64);
  cudaMemcpy(A.data(), pa, nsum * 8, cudaMemcpyDeviceToHost); cudaMemcpy(B.data(), pb, nsum * 8, cudaMemcpyDeviceToHost);
  cudaMemcpy(UA.data(), ua, 64 * 4, cudaMemcpyDeviceToHost); cudaMemcpy(UB.data(), ub, 64 * 4, cudaMemcpyDeviceToHost);
  cudaFree(dq); cudaFree(da); cudaFree(pa); cudaFree(pb); cudaFree(ua); cudaFree(ub);
  if (e != cudaSuccess) throw std::runtime_error(std::string("test_xsum: ") + cudaGetErrorString(e));
  long long nd = 0, first = -1, nu = 0;
  for (size_t i = 0; i < nsum; ++i) if (A[i] != B[i]) { if (first < 0) first = (long long)i; ++nd; }
  for (int i = 0; i < M; ++i) if (std::memcmp(&UA[(size_t)i], &UB[(size_t)i], 4) != 0) {
    if (nu < 4 && std::getenv("YSKN_TEST_XSUM_LOG")) std::fprintf(stderr, "[test_xsum] %s M=%d row %d scale %a vs %a\n", name.c_str(), M, i, UA[(size_t)i], UB[(size_t)i]);
    ++nu; }
  out4[0] = nd; out4[1] = nu; out4[2] = first; out4[3] = (long long)nsum;
  return nd == 0 && nu == 0 ? 0 : 1;
}
void Engine35::chk_after(std::initializer_list<DevTensor*> ts, int M, const int8_t* qx, const float* alpha) {
  if (!chk_on_ || chk_.empty()) return;
  for (DevTensor* t : ts) {
    const auto it = chk_.find(t); if (it == chk_.end()) continue;
    unsigned long long* acc = reinterpret_cast<unsigned long long*>(t->part);
    if (mm_kind_ && mm_t_ == t) { launch_q35_chk_fault(acc, mm_kind_, mm_row_, mm_bit_, st_); mm_kind_ = 0; }
    launch_q35_chk(Q35ChkArgs{acc, qx, alpha, it->second.c, t->dev.N, t->dev.Kc, it->second.key, it->second.w_max, it->second.idx, d_mstats_}, M, st_);
  }
}
DevTensor* Engine35::tensor_by_name(const std::string& name) {
  if (name == "D.fc") { if (!bdr_.on) throw std::runtime_error("chk: no drafter loaded"); return &bdr_.fc; }
  if (name.size() > 1 && name[0] == 'D') {                               
    int i = -1; char fld[16] = {0}; static const char* F[9] = {"q", "k", "v", "o", "gate", "up", "down", "akp", "mkp"};
    if (!bdr_.on || std::sscanf(name.c_str(), "D%d.%15s", &i, fld) != 2 || i < 0 || i > 4) throw std::runtime_error("chk: bad drafter tensor " + name);
    for (int k = 0; k < 9; ++k) if (std::string(fld) == F[k]) return &bdr_.L[i][k];
    throw std::runtime_error("chk: bad drafter tensor " + name);
  }
  int l = -1; char field[16] = {0};
  if (std::sscanf(name.c_str(), "L%d.%15s", &l, field) != 2 || l < 0 || l >= (int)L_.size()) throw std::runtime_error("chk: bad tensor name " + name);
  Q35Layer& Y = L_[l]; const std::string f = field;
  DevTensor* t = f == "qkv" ? &Y.qkv : f == "z" ? &Y.z : f == "out" ? &Y.out : f == "q" ? &Y.q : f == "k" ? &Y.k : f == "v" ? &Y.v : f == "o" ? &Y.o :
                 f == "gate" ? &Y.gate : f == "up" ? &Y.up : f == "down" ? &Y.down : nullptr;
  if (!t || !t->lno) throw std::runtime_error("chk: no such tensor in this layer: " + name);
  return t;
}


void Engine35::apply_kz() {
  int on = kz_ ? 1 : 0;
  { const char* p = std::getenv("YSKN_Q35_PM"); if (p && p[0]) on = std::atoi(p) ? 1 : 0; }   
  cudaStreamSynchronize(st_);
  q35_set_pm(on, st_); q35_flow_set_pm(on, st_); pfa_set_pm(on, st_);
  if (visual_on_) launch_q35_visual_rope(rope_, max_ctx_, visual_positions_, visual_prompt_, visual_delta_, st_, on, yarn2_);
  else launch_q35_rope_table(rope_, max_ctx_, st_, on, yarn2_);
  smp_p_.pm = on; cudaStreamSynchronize(st_); cudaMemcpy(d_smp_, &smp_p_, sizeof(Q35SmpParams), cudaMemcpyHostToDevice);
  if (peer_) { DevGuard g(peer_->dev_id_); peer_->kz_ = kz_; peer_->apply_kz(); }
}
void Engine35::drop_pass_graphs() {
  rp_launch(); cudaStreamSynchronize(st2_); replay_fence(); cudaStreamSynchronize(st_);
  for (auto& kv : pgraph_) cudaGraphExecDestroy(kv.second);
  pgraph_.clear();
  ms_drop_graphs();
  if (gexec_) { cudaGraphExecDestroy(gexec_); gexec_ = nullptr; }
  if (gexec_alt_) { cudaGraphExecDestroy(gexec_alt_); gexec_alt_ = nullptr; }
  for (auto& kv : mtp_.graphs) cudaGraphExecDestroy(kv.second);
  mtp_.graphs.clear();
  for (auto& row : bdr_.sgraph) for (cudaGraphExec_t& ge : row) if (ge) { cudaGraphExecDestroy(ge); ge = nullptr; }
}
int Engine35::chk_set(const std::string& name, const long long* c, int Kc, unsigned long long key, int w_max) {
  DevTensor* t = tensor_by_name(name);
  if (Kc != t->dev.Kc) throw std::runtime_error("chk: Kc mismatch for " + name);
  if (!d_mstats_) d_mstats_ = dz35<Q35ChkStats>(sizeof(Q35ChkStats));
  ChkEntry& E = chk_[t];
  if (!E.c) { E.c = dz35<long long>((size_t)Kc * 8); E.idx = (int)chk_.size() - 1; }
  cudaMemcpyAsync(E.c, c, (size_t)Kc * 8, cudaMemcpyHostToDevice, st_); cudaStreamSynchronize(st_); E.key = key; E.w_max = w_max;
  drop_pass_graphs();
  return E.idx;
}
void Engine35::chk_stats(unsigned long long* out, int reset) {
  replay_fence(); cudaStreamSynchronize(st_);
  Q35ChkStats s{};
  if (d_mstats_) cudaMemcpy(&s, d_mstats_, sizeof s, cudaMemcpyDeviceToHost);
  out[0] = s.checks; out[1] = s.eq_fail; out[2] = s.range_fail; out[3] = s.first_set; out[4] = (unsigned long long)(long long)s.first_tensor;
  out[5] = (unsigned long long)(long long)s.first_row; out[6] = s.first_lhs; out[7] = s.first_rhs; out[8] = s.first_viol;
  if (reset && d_mstats_) { cudaMemsetAsync(d_mstats_, 0, sizeof(Q35ChkStats), st_); cudaStreamSynchronize(st_); }   
}
void Engine35::chk_fault(int kind, const std::string& name, int a, int b) {
  DevTensor* t = tensor_by_name(name);
  if (kind == 1 || kind == 2) { mm_kind_ = kind; mm_row_ = a; mm_bit_ = b; mm_t_ = t; return; }
  if (kind == 3) {
    const size_t nw = lnord_bytes(t->dev.N, t->dev.Kc, t->bits) / 4;
    if (a < 0 || (size_t)a >= nw || b < 0 || b > 31) throw std::runtime_error("chk: code word / bit out of range");
    cudaStreamSynchronize(st_); uint32_t w = 0; uint32_t* p = reinterpret_cast<uint32_t*>(t->lno) + a;
    cudaMemcpy(&w, p, 4, cudaMemcpyDeviceToHost); w ^= 1u << b; cudaMemcpyAsync(p, &w, 4, cudaMemcpyHostToDevice, st_); cudaStreamSynchronize(st_); return;
  }
  throw std::runtime_error("chk: unknown fault kind");
}
void Engine35::chk_enable(int on) { chk_on_ = on; drop_pass_graphs(); }
void Engine35::set_capture(const int* layers, int n) {
  drop_pass_graphs();                                                    
  if (cap_) { cudaFree(cap_); cap_ = nullptr; }
  if (d_wkcopy_) { cudaFree(d_wkcopy_); d_wkcopy_ = nullptr; n_wkcopy_ = 0; }   
  cap_layers_.assign(layers, layers + n);
  if (n > 0) cap_ = dz35<float>((size_t)n * Pmax_ * H_ * 4);
}
void Engine35::set_kz_debug(int layer) {
  drop_pass_graphs();                                                    
  kz_dbg_layer_ = layer; kz_dbg_rows_ = 0;
  if (layer >= 0 && !kz_dbg_) { kz_dbg_ = dz35<float>((size_t)Pmax_ * Q35_NH * Q35_HD * 4); kz_dbgq_ = dz35<uint16_t>((size_t)Pmax_ * Q35_NH * Q35_HD * 2); }
}
void Engine35::kz_debug_read(int n, float* o, uint16_t* q) {
  if (!kz_dbg_ || n < 1 || n > kz_dbg_rows_) throw std::runtime_error("kz_debug_read: no debug rows (set_kz_debug + a PMATH pass first)");
  replay_fence(); cudaStreamSynchronize(st_);
  cudaMemcpy(o, kz_dbg_, (size_t)n * Q35_NH * Q35_HD * 4, cudaMemcpyDeviceToHost); cudaMemcpy(q, kz_dbgq_, (size_t)n * Q35_NH * Q35_HD * 2, cudaMemcpyDeviceToHost);
}
void Engine35::kv8_read(int layer, int pos0, int n, int8_t* k8, float* ks, int8_t* v8, float* vs) {
  if (layer < 0 || layer >= (int)L_.size() || !L_[layer].full || !L_[layer].k8) throw std::runtime_error("kv8_read: not a KV8 attention layer");
  if (pos0 < 0 || n < 1 || pos0 + n > max_ctx_) throw std::runtime_error("kv8_read: bad rows");
  const Q35Layer& Y = L_[layer]; replay_fence(); cudaStreamSynchronize(st_);
  for (int h = 0; h < Q35_KVH; ++h) {                                     
    const size_t row = (size_t)h * max_ctx_ + pos0;
    cudaMemcpy(k8 + (size_t)h * n * Q35_HD, Y.k8 + row * Q35_HD, (size_t)n * Q35_HD, cudaMemcpyDeviceToHost);
    cudaMemcpy(v8 + (size_t)h * n * Q35_HD, Y.v8 + row * Q35_HD, (size_t)n * Q35_HD, cudaMemcpyDeviceToHost);
    cudaMemcpy(ks + (size_t)h * n, Y.ks + row, (size_t)n * 4, cudaMemcpyDeviceToHost); cudaMemcpy(vs + (size_t)h * n, Y.vs + row, (size_t)n * 4, cudaMemcpyDeviceToHost);
  }
}
void Engine35::kv16_read(int layer, int pos0, int n, uint16_t* k, uint16_t* v) {
  if (layer < 0 || layer >= (int)L_.size() || !L_[layer].full || !L_[layer].kc)
    throw std::runtime_error("kv16_read: not a 16-bit attention layer");
  if (pos0 < 0 || n < 1 || pos0 + n > pos_) throw std::runtime_error("kv16_read: bad rows");
  const Q35Layer& Y = L_[layer]; replay_fence(); cudaStreamSynchronize(st_);
  for (int h = 0; h < Q35_KVH; ++h) {
    const size_t row = (size_t)h * max_ctx_ + pos0;
    cudaMemcpy(k + (size_t)h * n * Q35_HD, Y.kc + row * Q35_HD, (size_t)n * Q35_HD * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(v + (size_t)h * n * Q35_HD, Y.vc + row * Q35_HD, (size_t)n * Q35_HD * 2, cudaMemcpyDeviceToHost);
  }
}
void Engine35::capture_rows(int k, int n, float* out) {
  if (k < 0 || k >= (int)cap_layers_.size() || n < 1 || n > Pmax_) throw std::runtime_error("capture_rows: no such capture slot / rows");
  replay_fence(); cudaStreamSynchronize(st_); cudaMemcpy(out, cap_ + (size_t)k * Pmax_ * H_, (size_t)n * H_ * 4, cudaMemcpyDeviceToHost);
}



Q35Pf Engine35::pf_of(std::initializer_list<const DevTensor*> ts, double mb) const {
  Q35Pf f; int s = 0; const size_t cap = mb < 0 ? ~(size_t)0 : (size_t)(mb * 1048576.0 / (double)std::max<size_t>(1, std::min<size_t>(2, ts.size())));
  for (const DevTensor* t : ts) { if (s >= 2 || !t->dev.lno) continue;
    const size_t n = (size_t)(t->dev.N / 16) * (size_t)(t->dev.Kc / 512) * (size_t)t->dev.k_default * 512;
    f.p[s] = t->dev.lno; f.n[s] = std::min(n, cap) & ~(size_t)15; ++s; }
  return f; }
void Engine35::res_norm(const DevTensor* src, int M, const uint16_t* w, const int8_t* sg_in, uint16_t* xn_out, const float* lora_add) {
  const Q35Pf pf = next_pf_; next_pf_ = Q35Pf{};                         
  if (ks(64)) return;
  if (xsmc_) {                                                           
    const uint16_t* E = nullptr; const int* I = d_toks_; if (!src) emb_src(d_toks_, M, E, I);
    launch_q35_res_norm_xsm(Q35XsmResArgs{src ? pt(*src, M) : nullptr, us_, src ? src->tau : nullptr, src ? src->signs_out : nullptr,
                                          E, I, M, h_, w, sg_in, qx_, alpha_, S_, nmode(M), src ? src->dev.n_workers : 0, xn_out, pf, lo_now_ ? 1 : 0, lora_add}, st_);
    return; }
  Q35ResNormArgs A{}; A.M = M; A.N = H_; A.h = h_; A.w = w; A.eps = eps_; A.sg_in = sg_in; A.qx = qx_; A.alpha = alpha_; A.xn = xn_out; A.cnt = cnt_; A.lora_add = lora_add;
  if (src) { A.part = src->part; A.tau = src->tau; A.nw = nwk(*src, M); A.sg_out = src->signs_out; }
  else emb_src(d_toks_, M, A.emb, A.ids);
  if (M > Mmax_) { launch_q35_res_norm_row(A, st_); return; }            
  if (src && M > 16) { launch_q35_residual(A, st_); A.part = nullptr; }
  launch_q35_res_norm(A, st_);
}
void Engine35::norm_from_h(int M, const uint16_t* w, const int8_t* sg_in, uint16_t* xn_out) {
  const Q35Pf pf = next_pf_; next_pf_ = Q35Pf{};
  if (ks(64)) return;
  launch_q35_res_norm_xsm(Q35XsmResArgs{nullptr, us_, nullptr, nullptr, nullptr, nullptr,
                                        M, h_, w, sg_in, qx_, alpha_, S_, nmode(M), 0, xn_out, pf, lo_now_ ? 1 : 0, nullptr}, st_);
}


void Engine35::emb_src(const int* ids, int M, const uint16_t*& emb, const int*& gids) {
  if (visual_on_ && ids == d_toks_) {
    if (M > Pmax_) throw std::runtime_error("visual: embedding pass exceeds scratch");
    if (emb_coded_) launch_q35_embed(Q35EmbArgs{emb_codes_, emb_K_, emb_lut_, emb_sc_, emb_sg_, ids, emb_rows_, emb2_codes_, emb2_K_, emb2_lut_, emb2_sc_,
                                               emb3_codes_, emb3_K_, emb3_lut_, emb3_sc_}, M, st_);
    launch_q35_visual_embed(emb_rows_, emb_coded_ ? nullptr : emb_, ids, visual_features_, visual_map_, d_pos_, M, max_ctx_, st_);
    emb = emb_rows_; gids = emb_iota_; return;
  }
  if (!emb_coded_) { emb = emb_; gids = ids; return; }
  if (M > Pmax_) throw std::runtime_error("Engine35: embedding pass larger than the decoded-row scratch");
  if (M > 0) launch_q35_embed(Q35EmbArgs{emb_codes_, emb_K_, emb_lut_, emb_sc_, emb_sg_, ids, emb_rows_, emb2_codes_, emb2_K_, emb2_lut_, emb2_sc_,
                                         emb3_codes_, emb3_K_, emb3_lut_, emb3_sc_}, M, st_);
  emb = emb_rows_; gids = emb_iota_;
}

static unsigned long long vis_row_hash(const uint16_t* row, int H) {
  unsigned long long h = 1469598103934665603ULL; const unsigned char* b = reinterpret_cast<const unsigned char*>(row);
  const size_t n = (size_t)H * 2;
  for (size_t i = 0; i + 8 <= n; i += 8) { unsigned long long w; std::memcpy(&w, b + i, 8); h ^= w; h *= 1099511628211ULL; }
  for (size_t i = n & ~(size_t)7; i < n; ++i) { h ^= b[i]; h *= 1099511628211ULL; }
  return h;
}



bool Engine35::visual_prefix_agrees(const std::vector<int>& map, const int32_t* positions, int n_prompt, int delta,
                                    const std::vector<unsigned long long>& hash) const {
  if (pos_ <= 0 || pos_ > max_ctx_) return false;
  if (visual_on_ && ((int)vis_map_.size() != max_ctx_ || (int)vis_pos_.size() != 3 * vis_n_)) return false;
  for (int p = 0; p < pos_; ++p) {
    const int om = visual_on_ ? vis_map_[p] : -1, nm = map[p];
    if ((om < 0) != (nm < 0)) return false;
    if (nm >= 0 && (om >= (int)vis_hash_.size() || nm >= (int)hash.size() || vis_hash_[om] != hash[nm])) return false;
    for (int a = 0; a < 3; ++a) {
      const int op = !visual_on_ ? p : (p < vis_n_ ? vis_pos_[(size_t)a * vis_n_ + p] : p + vis_delta_);
      const int np = p < n_prompt ? positions[(size_t)a * n_prompt + p] : p + delta;
      if (op != np) return false;
    }
  }
  return true;
}
void Engine35::set_visual(const uint16_t* features, const int32_t* slots, int n_image,
                          const int32_t* positions, int n_prompt, int delta) {
  DevMemScope mem_scope(this);
  if (n_image < 0 || n_image > n_prompt || n_prompt < 0 || n_prompt >= max_ctx_)
    throw std::runtime_error("visual: invalid image token count or prompt length");
  if (n_image && (!features || !slots || !positions || !n_prompt))
    throw std::runtime_error("visual: missing input");
  if (n_image && mtp_.on) throw std::runtime_error("visual: MTP drafter is not supported; use Bdraft or plain decode");
  std::vector<int> map(max_ctx_, -1);
  for (int i = 0; i < n_image; ++i) {
    if (slots[i] < 0 || slots[i] >= n_prompt || map[slots[i]] != -1) throw std::runtime_error("visual: invalid slot");
    map[slots[i]] = i;
  }
  if (n_image) {
    for (int i = 0; i < 3 * n_prompt; ++i) if (positions[i] < 0 || positions[i] >= max_ctx_)
      throw std::runtime_error("visual: invalid position");
    if (n_prompt + delta < 0 || max_ctx_ - 1LL + delta < 0) throw std::runtime_error("visual: invalid position delta");
  }
  
  std::vector<unsigned long long> hash((size_t)n_image, 0ULL);
  for (int i = 0; i < n_image; ++i) hash[i] = vis_row_hash(features + (size_t)i * H_, H_);
  const bool keep = n_image > 0 && visual_prefix_agrees(map, positions, n_prompt, delta, hash);
  drop_pass_graphs();
  if (!keep) reset();
  visual_on_ = n_image > 0; visual_prompt_ = n_prompt; visual_delta_ = delta;
  vis_n_ = n_image ? n_prompt : 0; vis_delta_ = n_image ? delta : 0; vis_map_ = map; vis_hash_.swap(hash);
  if (n_image) vis_pos_.assign(positions, positions + (size_t)3 * n_prompt); else vis_pos_.clear();
  if (visual_on_) {
    if (!visual_map_) visual_map_ = dz35<int>((size_t)max_ctx_ * 4);
    if (!visual_positions_) visual_positions_ = dz35<int>((size_t)max_ctx_ * 3 * 4);
    if (!emb_rows_) emb_rows_ = dz35<uint16_t>((size_t)Pmax_ * H_ * 2);
    if (!emb_iota_) { emb_iota_ = dz35<int>((size_t)Pmax_ * 4); launch_q35_iota(emb_iota_, Pmax_, st_); }
    if (n_image > visual_cap_) {
      if (visual_features_) cudaFree(visual_features_);
      visual_features_ = nullptr; visual_cap_ = 0;
      visual_features_ = dz35<uint16_t>((size_t)n_image * H_ * 2); visual_cap_ = n_image;
    }
    cudaMemcpyAsync(visual_map_, map.data(), (size_t)max_ctx_ * 4, cudaMemcpyHostToDevice, st_);
    cudaMemcpyAsync(visual_positions_, positions, (size_t)3 * n_prompt * 4, cudaMemcpyHostToDevice, st_);
    cudaMemcpyAsync(visual_features_, features, (size_t)n_image * H_ * 2, cudaMemcpyHostToDevice, st_);
  }
  int pm = kz_ ? 1 : 0; const char* e = std::getenv("YSKN_Q35_PM"); if (e && e[0]) pm = std::atoi(e) ? 1 : 0;
  if (visual_on_) launch_q35_visual_rope(rope_, max_ctx_, visual_positions_, n_prompt, delta, st_, pm, yarn2_);
  else launch_q35_rope_table(rope_, max_ctx_, st_, pm, yarn2_);
  cudaStreamSynchronize(st_);
  const auto err = cudaGetLastError();
  if (err != cudaSuccess) throw std::runtime_error(std::string("visual: ") + cudaGetErrorString(err));
  if (peer_) { DevGuard g(peer_->dev_id_); peer_->set_visual(features, slots, n_image, positions, n_prompt, delta); }
}
void Engine35::set_suppress(const int32_t* ids, int n) {
  if (n < 0) throw std::runtime_error("set_suppress: n must be >= 0");
  if (n > 0 && !ids) throw std::runtime_error("set_suppress: missing token IDs");
  rp_launch(); cudaStreamSynchronize(st2_); replay_fence(); cudaStreamSynchronize(st_);
  const bool was_on = suppress_on_;
  if (n == 0) {
    suppress_on_ = false;
    if (was_on) drop_pass_graphs();
    if (peer_) { DevGuard g(peer_->dev_id_); peer_->set_suppress(nullptr, 0); }
    return;
  }
  std::vector<uint8_t> mask((size_t)V_, 0);
  int unique = 0;
  for (int i = 0; i < n; ++i) {
    const int id = ids[i];
    if (id < 0 || id >= V_) throw std::runtime_error("set_suppress: token ID out of range");
    if (!mask[(size_t)id]) { mask[(size_t)id] = 1; ++unique; }
  }
  if (V_ - unique < Q35_SMP_K)
    throw std::runtime_error("set_suppress: at least " + std::to_string(Q35_SMP_K) + " unmasked token IDs must remain");
  if (!suppressed_) {
    DevMemScope dm_scope(this);
    suppressed_ = dz35<uint8_t>((size_t)V_local_);
  }
  const cudaError_t err = cudaMemcpy(suppressed_, mask.data() + V_offset_, (size_t)V_local_, cudaMemcpyHostToDevice);
  if (err != cudaSuccess) throw std::runtime_error(std::string("set_suppress: upload failed: ") + cudaGetErrorString(err));
  suppress_on_ = true;
  if (!was_on) drop_pass_graphs();
  if (peer_) { DevGuard g(peer_->dev_id_); peer_->set_suppress(ids, n); }
}
void Engine35::gemv_res(DevTensor& src, int M, const uint16_t* w, const int8_t* sg_in, uint16_t* xn_out, const float* lora_add) {
  const bool G = !(kskip_ & 16), S = !(kskip_ & 32);
  if (opt_fin_ && !loop_.on && !lora_add && w && !tq_qx_ && M == 1 && xsmc_ && nmode(M) == 0 && !in2_ && G && S && !ks(64) && src.dev.N == H_) {
    GemvLaunch F{}; F.f_mode = opt_fin_; F.f_tau = src.tau; F.f_sg_out = src.signs_out; F.f_h = h_; F.f_w = w; F.f_sg_in = sg_in;
    F.f_qx = qx2_; F.f_alpha = alpha2_; F.f_S = S_; F.f_xu = xn_out; F.f_cnt = fin_cnt_;
    next_pf_ = Q35Pf{}; gemv({&src}, M, false, &F); in2_ = true; return; }
  if (G) gemv({&src}, M);
  if (tq_qx_ && src.dev.N==H_ && src.dev.Kc==F_) { qx_=tq_qx_;alpha_=tq_al_; }
  if (S) res_norm(&src, M, w, sg_in, xn_out, lora_add);
}
void Engine35::res_norm_ar(const DevTensor& src, int M, const uint16_t* w, const int8_t* sg_in, uint16_t* xn_out, int mode) {
  const Q35Pf pf = next_pf_; next_pf_ = Q35Pf{};
  if (ks(64)) return;
  launch_q35_res_norm_xsm(Q35XsmResArgs{ar_buf_, us_, src.tau, src.signs_out,
                                        nullptr, d_toks_, M, h_, w, sg_in, qx_, alpha_, S_, mode, 1, xn_out, pf, 0, nullptr}, st_);
}

void Engine35::tp2_copy_to_peer(void* dst_peer, const void* src_self, size_t bytes) {
  if (!peer_ || bytes == 0) return;
  if (tp_same_gpu_ && tp_p2p_opt_) {
    cudaEventRecord(ev_tp0_, st_);
    cudaStreamWaitEvent(peer_->st_, ev_tp0_, 0);
    cudaMemcpyAsync(dst_peer, src_self, bytes, cudaMemcpyDeviceToDevice, peer_->st_);
    cudaEventRecord(peer_->ev_tp1_, peer_->st_);
    cudaStreamWaitEvent(st_, peer_->ev_tp1_, 0);
  } else if (!tp_same_gpu_ && tp_p2p_) {
    cudaEventRecord(ev_tp0_, st_);
    {
      DevGuard g(peer_->dev_id_);
      cudaStreamWaitEvent(peer_->st_, ev_tp0_, 0);
      cudaMemcpyPeerAsync(dst_peer, peer_->dev_id_, src_self, dev_id_, bytes, peer_->st_);
      cudaEventRecord(peer_->ev_tp1_, peer_->st_);
    }
    cudaStreamWaitEvent(st_, peer_->ev_tp1_, 0);
  } else if (tp_host_legacy_) {
    cudaMemcpyAsync(h_tp_tmp_, src_self, bytes, cudaMemcpyDeviceToHost, st_);
    cudaStreamSynchronize(st_);
    DevGuard g(peer_->dev_id_);
    cudaMemcpyAsync(dst_peer, h_tp_tmp_, bytes, cudaMemcpyHostToDevice, peer_->st_);
    cudaStreamSynchronize(peer_->st_);
  } else {
    cudaMemcpyAsync(h_tp_tmp_, src_self, bytes, cudaMemcpyDeviceToHost, st_);
    cudaEventRecord(ev_tp0_, st_);
    {
      DevGuard g(peer_->dev_id_);
      cudaStreamWaitEvent(peer_->st_, ev_tp0_, 0);
      cudaMemcpyAsync(dst_peer, h_tp_tmp_, bytes, cudaMemcpyHostToDevice, peer_->st_);
      cudaEventRecord(peer_->ev_tp1_, peer_->st_);
    }
    cudaStreamWaitEvent(st_, peer_->ev_tp1_, 0);
  }
}

void Engine35::tp2_copy_from_peer(void* dst_self, const void* src_peer, size_t bytes) {
  if (!peer_ || bytes == 0) return;
  if (tp_same_gpu_ && tp_p2p_opt_) {
    cudaEventRecord(peer_->ev_tp1_, peer_->st_);
    cudaStreamWaitEvent(st_, peer_->ev_tp1_, 0);
    cudaMemcpyAsync(dst_self, src_peer, bytes, cudaMemcpyDeviceToDevice, st_);
    cudaEventRecord(ev_tp0_, st_);
    cudaStreamWaitEvent(peer_->st_, ev_tp0_, 0);
  } else if (!tp_same_gpu_ && tp_p2p_) {
    { DevGuard g(peer_->dev_id_); cudaEventRecord(peer_->ev_tp1_, peer_->st_); }
    cudaStreamWaitEvent(st_, peer_->ev_tp1_, 0);
    cudaMemcpyPeerAsync(dst_self, dev_id_, src_peer, peer_->dev_id_, bytes, st_);
    cudaEventRecord(ev_tp0_, st_);
    { DevGuard g(peer_->dev_id_); cudaStreamWaitEvent(peer_->st_, ev_tp0_, 0); }
  } else if (tp_host_legacy_) {
    { DevGuard g(peer_->dev_id_);
      cudaMemcpyAsync(h_tp_tmp_, src_peer, bytes, cudaMemcpyDeviceToHost, peer_->st_);
      cudaStreamSynchronize(peer_->st_); }
    cudaMemcpyAsync(dst_self, h_tp_tmp_, bytes, cudaMemcpyHostToDevice, st_);
    cudaStreamSynchronize(st_);
  } else {
    {
      DevGuard g(peer_->dev_id_);
      cudaMemcpyAsync(h_tp_tmp_, src_peer, bytes, cudaMemcpyDeviceToHost, peer_->st_);
      cudaEventRecord(peer_->ev_tp1_, peer_->st_);
    }
    cudaStreamWaitEvent(st_, peer_->ev_tp1_, 0);
    cudaMemcpyAsync(dst_self, h_tp_tmp_, bytes, cudaMemcpyHostToDevice, st_);
    cudaEventRecord(ev_tp0_, st_);
    { DevGuard g(peer_->dev_id_); cudaStreamWaitEvent(peer_->st_, ev_tp0_, 0); }
  }
}

void Engine35::tp2_sync_amax(int M, int G) {
  if (!peer_ || M > xw_rows_ || (kskip_ & 16)) return;
  if (tp_same_gpu_ && tp_p2p_opt_) {
    cudaEventRecord(peer_->ev_tp1_, peer_->st_);
    cudaStreamWaitEvent(st_, peer_->ev_tp1_, 0);
    launch_tp2_amax_same_gpu(alpha_, peer_->alpha_, amax_buf_, peer_->amax_buf_, M, G, st_);
    cudaEventRecord(ev_tp0_, st_);
    cudaStreamWaitEvent(peer_->st_, ev_tp0_, 0);
  } else if (!tp_same_gpu_ && tp_p2p_) {
    launch_tp2_amax_local(alpha_, amax_tmp_, M, G, st_);
    cudaEventRecord(ev_tp0_, st_);
    {
      DevGuard g(peer_->dev_id_);
      launch_tp2_amax_local(peer_->alpha_, peer_->amax_tmp_, M, G, peer_->st_);
      cudaEventRecord(peer_->ev_tp1_, peer_->st_);
      cudaStreamWaitEvent(peer_->st_, ev_tp0_, 0);
      launch_tp2_amax_merge(peer_->amax_tmp_, amax_tmp_, peer_->amax_buf_, M, peer_->st_);
      cudaEventRecord(peer_->ev_ar_done1_, peer_->st_);
    }
    cudaStreamWaitEvent(st_, peer_->ev_tp1_, 0);
    launch_tp2_amax_merge(amax_tmp_, peer_->amax_tmp_, amax_buf_, M, st_);
    cudaEventRecord(ev_ar_done0_, st_);
    cudaStreamWaitEvent(st_, peer_->ev_ar_done1_, 0);
    { DevGuard g(peer_->dev_id_); cudaStreamWaitEvent(peer_->st_, ev_ar_done0_, 0); }
  } else if (tp_host_legacy_) {
    const size_t ab = (size_t)M * sizeof(float);
    launch_tp2_amax_local(alpha_, amax_tmp_, M, G, st_);
    cudaMemcpyAsync(h_ar0_, amax_tmp_, ab, cudaMemcpyDeviceToHost, st_);
    {
      DevGuard g(peer_->dev_id_);
      launch_tp2_amax_local(peer_->alpha_, peer_->amax_tmp_, M, G, peer_->st_);
      cudaMemcpyAsync(h_ar1_, peer_->amax_tmp_, ab, cudaMemcpyDeviceToHost, peer_->st_);
      cudaStreamSynchronize(peer_->st_);
    }
    cudaStreamSynchronize(st_);
    for (int i = 0; i < M; ++i) {
      const float mx = std::max(h_ar0_[i], h_ar1_[i]);
      h_ar0_[i] = mx; h_ar1_[i] = mx;
    }
    cudaMemcpyAsync(amax_buf_, h_ar0_, ab, cudaMemcpyHostToDevice, st_);
    { DevGuard g(peer_->dev_id_); cudaMemcpyAsync(peer_->amax_buf_, h_ar1_, ab, cudaMemcpyHostToDevice, peer_->st_); }
  } else if (tp_host_mapped_ && tp_host_zc_) {
    launch_tp2_amax_local_dual(alpha_, amax_tmp_, d_h_ar0_, M, G, st_);
    cudaEventRecord(ev_tp0_, st_);
    {
      DevGuard g(peer_->dev_id_);
      launch_tp2_amax_local_dual(peer_->alpha_, peer_->amax_tmp_, peer_->d_h_ar1_, M, G, peer_->st_);
      cudaEventRecord(peer_->ev_tp1_, peer_->st_);
      cudaStreamWaitEvent(peer_->st_, ev_tp0_, 0);
      launch_tp2_amax_merge(peer_->amax_tmp_, peer_->d_h_ar0_, peer_->amax_buf_, M, peer_->st_);
      cudaEventRecord(peer_->ev_ar_done1_, peer_->st_);
    }
    cudaStreamWaitEvent(st_, peer_->ev_tp1_, 0);
    launch_tp2_amax_merge(amax_tmp_, d_h_ar1_, amax_buf_, M, st_);
    cudaEventRecord(ev_ar_done0_, st_);
    cudaStreamWaitEvent(st_, peer_->ev_ar_done1_, 0);
    { DevGuard g(peer_->dev_id_); cudaStreamWaitEvent(peer_->st_, ev_ar_done0_, 0); }
  } else {
    const size_t ab = (size_t)M * sizeof(float);
    launch_tp2_amax_local(alpha_, amax_tmp_, M, G, st_);
    cudaMemcpyAsync(h_ar0_, amax_tmp_, ab, cudaMemcpyDeviceToHost, st_);
    cudaEventRecord(ev_tp0_, st_);
    {
      DevGuard g(peer_->dev_id_);
      launch_tp2_amax_local(peer_->alpha_, peer_->amax_tmp_, M, G, peer_->st_);
      cudaMemcpyAsync(h_ar1_, peer_->amax_tmp_, ab, cudaMemcpyDeviceToHost, peer_->st_);
      cudaEventRecord(peer_->ev_tp1_, peer_->st_);
      cudaStreamWaitEvent(peer_->st_, ev_tp0_, 0);
      cudaMemcpyAsync(peer_->amax_buf_, h_ar0_, ab, cudaMemcpyHostToDevice, peer_->st_);
      launch_tp2_amax_merge(peer_->amax_tmp_, peer_->amax_buf_, peer_->amax_buf_, M, peer_->st_);
      cudaEventRecord(peer_->ev_ar_done1_, peer_->st_);
    }
    cudaStreamWaitEvent(st_, peer_->ev_tp1_, 0);
    cudaMemcpyAsync(amax_buf_, h_ar1_, ab, cudaMemcpyHostToDevice, st_);
    launch_tp2_amax_merge(amax_tmp_, amax_buf_, amax_buf_, M, st_);
    cudaEventRecord(ev_ar_done0_, st_);
    cudaStreamWaitEvent(st_, peer_->ev_ar_done1_, 0);
    { DevGuard g(peer_->dev_id_); cudaStreamWaitEvent(peer_->st_, ev_ar_done0_, 0); }
  }
  amax_in_ = amax_buf_;
  peer_->amax_in_ = peer_->amax_buf_;
}

void Engine35::tp2_allreduce_res(DevTensor& s0, DevTensor& s1, int M,
                                 const uint16_t* w0, const int8_t* sg0, uint16_t* xn0,
                                 const uint16_t* w1, const int8_t* sg1, uint16_t* xn1) {
  const bool S = !(kskip_ & 32);
  if (!S) return;
  const bool is_i64 = (M <= xw_rows_);
  const size_t total = (size_t)M * H_;
  const size_t bytes = total * (is_i64 ? sizeof(long long) : sizeof(float));

  if (tp_same_gpu_ && tp_p2p_opt_) {
    cudaEventRecord(peer_->ev_tp1_, peer_->st_);
    cudaStreamWaitEvent(st_, peer_->ev_tp1_, 0);
    if (is_i64) {
      launch_tp2_allreduce_same_gpu_i64_exact(s0.part, s1.part, ar_buf_, peer_->ar_buf_, M, H_, st_);
    } else {
      launch_tp2_allreduce_same_gpu(pt(s0, M), peer_->pt(s1, M), nullptr, nullptr, nullptr, nullptr, ar_buf_, peer_->ar_buf_, M, H_, st_);
    }
    cudaEventRecord(ev_tp0_, st_);
    cudaStreamWaitEvent(peer_->st_, ev_tp0_, 0);
  } else if (!tp_same_gpu_ && tp_p2p_) {
    if (is_i64) {
      launch_tp2_copy_zero_i64(s0.part, ar_tmp_, M, H_, st_);
      cudaEventRecord(ev_tp0_, st_);
      {
        DevGuard g(peer_->dev_id_);
        launch_tp2_copy_zero_i64(s1.part, peer_->ar_tmp_, M, H_, peer_->st_);
        cudaEventRecord(peer_->ev_tp1_, peer_->st_);
        cudaStreamWaitEvent(peer_->st_, ev_tp0_, 0);
        launch_tp2_allreduce_p2p_pull_i64(peer_->ar_tmp_, ar_tmp_, reinterpret_cast<long long*>(peer_->ar_buf_), (int)total, peer_->st_);
        cudaEventRecord(peer_->ev_ar_done1_, peer_->st_);
      }
      cudaStreamWaitEvent(st_, peer_->ev_tp1_, 0);
      launch_tp2_allreduce_p2p_pull_i64(ar_tmp_, peer_->ar_tmp_, reinterpret_cast<long long*>(ar_buf_), (int)total, st_);
      cudaEventRecord(ev_ar_done0_, st_);
      cudaStreamWaitEvent(st_, peer_->ev_ar_done1_, 0);
      { DevGuard g(peer_->dev_id_); cudaStreamWaitEvent(peer_->st_, ev_ar_done0_, 0); }
    } else {
      const float* src0 = pt(s0, M);
      const float* src1 = peer_->pt(s1, M);
      cudaEventRecord(ev_tp0_, st_);
      {
        DevGuard g(peer_->dev_id_);
        cudaEventRecord(peer_->ev_tp1_, peer_->st_);
        cudaStreamWaitEvent(peer_->st_, ev_tp0_, 0);
        launch_tp2_allreduce_p2p_pull(src1, src0, peer_->ar_buf_, (int)total, peer_->st_);
        cudaEventRecord(peer_->ev_ar_done1_, peer_->st_);
      }
      cudaStreamWaitEvent(st_, peer_->ev_tp1_, 0);
      launch_tp2_allreduce_p2p_pull(src0, src1, ar_buf_, (int)total, st_);
      cudaEventRecord(ev_ar_done0_, st_);
      cudaStreamWaitEvent(st_, peer_->ev_ar_done1_, 0);
      { DevGuard g(peer_->dev_id_); cudaStreamWaitEvent(peer_->st_, ev_ar_done0_, 0); }
    }
  } else if (tp_host_legacy_) {
    if (is_i64) {
      launch_tp2_copy_zero_i64(s0.part, ar_tmp_, M, H_, st_);
      cudaMemcpyAsync(h_ar0_, ar_tmp_, bytes, cudaMemcpyDeviceToHost, st_);
      {
        DevGuard g(peer_->dev_id_);
        launch_tp2_copy_zero_i64(s1.part, peer_->ar_tmp_, M, H_, peer_->st_);
        cudaMemcpyAsync(h_ar1_, peer_->ar_tmp_, bytes, cudaMemcpyDeviceToHost, peer_->st_);
        cudaStreamSynchronize(peer_->st_);
      }
      cudaStreamSynchronize(st_);
      auto* p0 = reinterpret_cast<long long*>(h_ar0_);
      auto* p1 = reinterpret_cast<long long*>(h_ar1_);
      for (size_t i = 0; i < total; ++i) {
        const long long sum = p0[i] + p1[i];
        p0[i] = sum; p1[i] = sum;
      }
      cudaMemcpyAsync(ar_buf_, h_ar0_, bytes, cudaMemcpyHostToDevice, st_);
      { DevGuard g(peer_->dev_id_); cudaMemcpyAsync(peer_->ar_buf_, h_ar1_, bytes, cudaMemcpyHostToDevice, peer_->st_); }
    } else {
      const float* src0 = pt(s0, M);
      const float* src1 = peer_->pt(s1, M);
      cudaMemcpyAsync(h_ar0_, src0, bytes, cudaMemcpyDeviceToHost, st_);
      {
        DevGuard g(peer_->dev_id_);
        cudaMemcpyAsync(h_ar1_, src1, bytes, cudaMemcpyDeviceToHost, peer_->st_);
        cudaStreamSynchronize(peer_->st_);
      }
      cudaStreamSynchronize(st_);
      for (size_t i = 0; i < total; ++i) {
        const float sum = h_ar0_[i] + h_ar1_[i];
        h_ar0_[i] = sum; h_ar1_[i] = sum;
      }
      cudaMemcpyAsync(ar_buf_, h_ar0_, bytes, cudaMemcpyHostToDevice, st_);
      { DevGuard g(peer_->dev_id_); cudaMemcpyAsync(peer_->ar_buf_, h_ar1_, bytes, cudaMemcpyHostToDevice, peer_->st_); }
    }
  } else {
    // Optimized non-P2P pinned-host fallback: zero CPU arithmetic, zero CPU stream syncs.
    if (is_i64) {
      if (tp_host_mapped_ && tp_host_zc_) {
        // Zero-copy mapped host exchange + GPU int64 pull-add (0-ULP bit-exact, 0 DMA queue stalls).
        launch_tp2_copy_zero_i64_dual(s0.part, ar_tmp_, reinterpret_cast<long long*>(d_h_ar0_), M, H_, st_);
        cudaEventRecord(ev_tp0_, st_);
        {
          DevGuard g(peer_->dev_id_);
          launch_tp2_copy_zero_i64_dual(s1.part, peer_->ar_tmp_, reinterpret_cast<long long*>(peer_->d_h_ar1_), M, H_, peer_->st_);
          cudaEventRecord(peer_->ev_tp1_, peer_->st_);
          cudaStreamWaitEvent(peer_->st_, ev_tp0_, 0);
          launch_tp2_allreduce_p2p_pull_i64(peer_->ar_tmp_, reinterpret_cast<const long long*>(peer_->d_h_ar0_),
                                            reinterpret_cast<long long*>(peer_->ar_buf_), (int)total, peer_->st_);
          cudaEventRecord(peer_->ev_ar_done1_, peer_->st_);
        }
        cudaStreamWaitEvent(st_, peer_->ev_tp1_, 0);
        launch_tp2_allreduce_p2p_pull_i64(ar_tmp_, reinterpret_cast<const long long*>(d_h_ar1_),
                                          reinterpret_cast<long long*>(ar_buf_), (int)total, st_);
        cudaEventRecord(ev_ar_done0_, st_);
        cudaStreamWaitEvent(st_, peer_->ev_ar_done1_, 0);
        { DevGuard g(peer_->dev_id_); cudaStreamWaitEvent(peer_->st_, ev_ar_done0_, 0); }
      } else {
        // Async DMA + GPU int64 add (0-ULP bit-exact, 0 CPU sync).
        launch_tp2_copy_zero_i64(s0.part, ar_tmp_, M, H_, st_);
        cudaMemcpyAsync(h_ar0_, ar_tmp_, bytes, cudaMemcpyDeviceToHost, st_);
        cudaEventRecord(ev_tp0_, st_);
        {
          DevGuard g(peer_->dev_id_);
          launch_tp2_copy_zero_i64(s1.part, peer_->ar_tmp_, M, H_, peer_->st_);
          cudaMemcpyAsync(h_ar1_, peer_->ar_tmp_, bytes, cudaMemcpyDeviceToHost, peer_->st_);
          cudaEventRecord(peer_->ev_tp1_, peer_->st_);
          cudaStreamWaitEvent(peer_->st_, ev_tp0_, 0);
          cudaMemcpyAsync(peer_->ar_buf_, h_ar0_, bytes, cudaMemcpyHostToDevice, peer_->st_);
          launch_tp2_add_inplace_i64(peer_->ar_tmp_, reinterpret_cast<long long*>(peer_->ar_buf_), (int)total, peer_->st_);
          cudaEventRecord(peer_->ev_ar_done1_, peer_->st_);
        }
        cudaStreamWaitEvent(st_, peer_->ev_tp1_, 0);
        cudaMemcpyAsync(ar_buf_, h_ar1_, bytes, cudaMemcpyHostToDevice, st_);
        launch_tp2_add_inplace_i64(ar_tmp_, reinterpret_cast<long long*>(ar_buf_), (int)total, st_);
        cudaEventRecord(ev_ar_done0_, st_);
        cudaStreamWaitEvent(st_, peer_->ev_ar_done1_, 0);
        { DevGuard g(peer_->dev_id_); cudaStreamWaitEvent(peer_->st_, ev_ar_done0_, 0); }
      }
    } else {
      // Prefill float32: chunked full-duplex pipelined DMA (D2H overlaps peer H2D) + GPU IEEE-754 add.
      const float* src0 = pt(s0, M);
      const float* src1 = peer_->pt(s1, M);
      const bool use_bf16 = (tp_host_bf16_ && bf16_tx_ && bf16_rx_ && peer_->bf16_tx_ && peer_->bf16_rx_);
      const int K = (bytes >= (1u << 20)) ? kTpChunks : 1;

      if (use_bf16) launch_tp2_f32_to_bf16(src0, bf16_tx_, (int)total, st_);
      cudaEventRecord(ev_tp0_, st_);
      cudaStreamWaitEvent(st_tp_d2h_, ev_tp0_, 0);
      cudaStreamWaitEvent(st_tp_h2d_, ev_tp0_, 0);
      {
        DevGuard g(peer_->dev_id_);
        if (use_bf16) launch_tp2_f32_to_bf16(src1, peer_->bf16_tx_, (int)total, peer_->st_);
        cudaEventRecord(peer_->ev_tp1_, peer_->st_);
        cudaStreamWaitEvent(peer_->st_tp_d2h_, peer_->ev_tp1_, 0);
        cudaStreamWaitEvent(peer_->st_tp_h2d_, peer_->ev_tp1_, 0);
      }

      int last_c = 0;
      for (int c = 0; c < K; ++c) {
        const int r0 = (M * c) / K;
        const int r1 = (M * (c + 1)) / K;
        if (r1 <= r0) continue;
        const size_t off = (size_t)r0 * H_;
        const size_t cnt = (size_t)(r1 - r0) * H_;
        const size_t cbytes = cnt * (use_bf16 ? sizeof(uint16_t) : sizeof(float));
        last_c = c;

        if (use_bf16) {
          uint16_t* h0_b = reinterpret_cast<uint16_t*>(h_ar0_) + off;
          uint16_t* h1_b = reinterpret_cast<uint16_t*>(h_ar1_) + off;
          cudaMemcpyAsync(h0_b, bf16_tx_ + off, cbytes, cudaMemcpyDeviceToHost, st_tp_d2h_);
          cudaEventRecord(ev_tp_d2h_[c], st_tp_d2h_);
          {
            DevGuard g(peer_->dev_id_);
            cudaMemcpyAsync(h1_b, peer_->bf16_tx_ + off, cbytes, cudaMemcpyDeviceToHost, peer_->st_tp_d2h_);
            cudaEventRecord(peer_->ev_tp_d2h_[c], peer_->st_tp_d2h_);
            cudaStreamWaitEvent(peer_->st_tp_h2d_, ev_tp_d2h_[c], 0);
            cudaMemcpyAsync(peer_->bf16_rx_ + off, h0_b, cbytes, cudaMemcpyHostToDevice, peer_->st_tp_h2d_);
            cudaEventRecord(peer_->ev_tp_h2d_[c], peer_->st_tp_h2d_);
            cudaStreamWaitEvent(peer_->st_, peer_->ev_tp_h2d_[c], 0);
            launch_tp2_add_bf16_to_f32(src1 + off, peer_->bf16_rx_ + off, peer_->ar_buf_ + off, (int)cnt, peer_->st_);
          }
          cudaStreamWaitEvent(st_tp_h2d_, peer_->ev_tp_d2h_[c], 0);
          cudaMemcpyAsync(bf16_rx_ + off, h1_b, cbytes, cudaMemcpyHostToDevice, st_tp_h2d_);
          cudaEventRecord(ev_tp_h2d_[c], st_tp_h2d_);
          cudaStreamWaitEvent(st_, ev_tp_h2d_[c], 0);
          launch_tp2_add_bf16_to_f32(src0 + off, bf16_rx_ + off, ar_buf_ + off, (int)cnt, st_);
        } else {
          cudaMemcpyAsync(h_ar0_ + off, src0 + off, cbytes, cudaMemcpyDeviceToHost, st_tp_d2h_);
          cudaEventRecord(ev_tp_d2h_[c], st_tp_d2h_);
          {
            DevGuard g(peer_->dev_id_);
            cudaMemcpyAsync(h_ar1_ + off, src1 + off, cbytes, cudaMemcpyDeviceToHost, peer_->st_tp_d2h_);
            cudaEventRecord(peer_->ev_tp_d2h_[c], peer_->st_tp_d2h_);
            cudaStreamWaitEvent(peer_->st_tp_h2d_, ev_tp_d2h_[c], 0);
            cudaMemcpyAsync(peer_->ar_buf_ + off, h_ar0_ + off, cbytes, cudaMemcpyHostToDevice, peer_->st_tp_h2d_);
            cudaEventRecord(peer_->ev_tp_h2d_[c], peer_->st_tp_h2d_);
            cudaStreamWaitEvent(peer_->st_, peer_->ev_tp_h2d_[c], 0);
            launch_tp2_add_inplace_f32(src1 + off, peer_->ar_buf_ + off, (int)cnt, peer_->st_);
          }
          cudaStreamWaitEvent(st_tp_h2d_, peer_->ev_tp_d2h_[c], 0);
          cudaMemcpyAsync(ar_buf_ + off, h_ar1_ + off, cbytes, cudaMemcpyHostToDevice, st_tp_h2d_);
          cudaEventRecord(ev_tp_h2d_[c], st_tp_h2d_);
          cudaStreamWaitEvent(st_, ev_tp_h2d_[c], 0);
          launch_tp2_add_inplace_f32(src0 + off, ar_buf_ + off, (int)cnt, st_);
        }
      }
      // Fence: both host buffers are completely consumed by peer H2D before returning.
      cudaStreamWaitEvent(st_, peer_->ev_tp_h2d_[last_c], 0);
      { DevGuard g(peer_->dev_id_); cudaStreamWaitEvent(peer_->st_, ev_tp_h2d_[last_c], 0); }
    }
  }

  if (tq_qx_ && s0.dev.N == H_ && s0.dev.Kc == F_) {
    qx_ = tq_qx_; alpha_ = tq_al_;
    peer_->qx_ = peer_->tq_qx_; peer_->alpha_ = peer_->tq_al_;
  }
  const int rmode = is_i64 ? 0 : 1;
  res_norm_ar(s0, M, w0, sg0, xn0, rmode);
  {
    DevGuard g(peer_->dev_id_);
    peer_->res_norm_ar(s1, M, w1, sg1, xn1, rmode);
  }
}

void Engine35::sync_peer_control(int M) {
  if (!peer_) return;
  tp2_copy_to_peer(peer_->d_toks_, d_toks_, (size_t)M * 4);
  if (wk_set_ || opt_lfrow_) tp2_copy_to_peer(peer_->d_wk_, d_wk_, 128);
  DevGuard g(peer_->dev_id_);
  peer_->pos_ = pos_;
  peer_->wk_set_ = wk_set_;
  peer_->run_nc_ = run_nc_;
  launch_set_int(peer_->d_pos_, pos_, peer_->st_);
}

void Engine35::attn_block(Q35Layer& Y, int l, int M, const int* dpos, int* slices, const LoopLayerPass* lp, bool do_o_res) {
  const bool use_kvx = kvx_on_ && Y.kps_bf16 != nullptr && Y.kvx_ord >= 0;
  yskn_kvx::KvxLayerDesc kvx_desc = use_kvx
      ? (lp ? kvx_rt_.loop_layer_descs[(size_t)Y.kvx_ord] : kvx_rt_.layer_descs[(size_t)Y.kvx_ord])
      : yskn_kvx::KvxLayerDesc{};
#ifdef KVX_ROTG4
  const bool rotg4_pf_stage = use_kvx && (rotg4_ring_cap_ > 0) && (Y.kring != nullptr) && (rotg4_pf_kring_ != nullptr) && (M > Mmax_);
  if (use_kvx) {
    kvx_desc.d_ksink    = Y.ksink;
    kvx_desc.d_vsink    = Y.vsink;
    kvx_desc.sink_n     = rotg4_sink_;
    kvx_desc.sink_cap   = rotg4_sink_cap_;
    if (rotg4_pf_stage) {
      kvx_desc.d_kring   = rotg4_pf_kring_;
      kvx_desc.d_vring   = rotg4_pf_vring_;
      kvx_desc.ring_cap  = Pmax_;
      kvx_desc.ring_mask = -1; // staged linear write by `tok` (0..M-1)
    } else {
      kvx_desc.d_kring   = Y.kring;
      kvx_desc.d_vring   = Y.vring;
      kvx_desc.ring_cap  = rotg4_ring_cap_;
      kvx_desc.ring_mask = 0;
    }
    kvx_desc.rotg4_opts = (uint32_t)(rotg4_kmode_ & 3) | ((uint32_t)(rotg4_adapt_ & 1) << 2);
  }
#endif
  int cap_ord = -1;                                                    
  if (!use_kvx && tbcap_ && (Y.kp || Y.vp) && l >= 0 && l < (int)L_.size() && L_[(size_t)l].full) { cap_ord = 0; for (int i = 0; i < l; ++i) if (L_[(size_t)i].full) ++cap_ord; if (kz_) throw std::runtime_error("YSKN_TB_CAP=1 does not support PMATH"); }
#if YSKN_KVX_MODE == 2 || YSKN_KVX_MODE == 3
  if (!atx_ || kz_) throw std::runtime_error("Rotated INT8 requires ATX attention");
#endif
  const bool G = !(kskip_ & 16), S = !(kskip_ & 32);
  if (G) gemv({&Y.q, &Y.k, &Y.v}, M, true);
  if(tq_qx_) {qx_=scr_qx_;alpha_=scr_al_;}
  float *dq = nullptr, *dk = nullptr, *dv = nullptr;
  if (lp && S && !ks(8192)) {
    const float* sptr = xsmc_ ? S_ : nullptr;
    dq = loop_.delta_buf;
    dk = dq + (size_t)M * (2 * Q35_NH * Q35_HD);
    dv = dk + (size_t)M * (Q35_KVH * Q35_HD);
    launch_loop_lora_write_f32(xn_, sptr, eps_, lp->w->q, lp->g_q, loop_.ws_mid, dq, M, st_);
    launch_loop_lora_write_f32(xn_, sptr, eps_, lp->w->k, lp->g_k, loop_.ws_mid, dk, M, st_);
    launch_loop_lora_write_f32(xn_, sptr, eps_, lp->w->v, lp->g_v, loop_.ws_mid, dv, M, st_);
  }
  if (S && !ks(8192)) { Q35AttnPostArgs X{pt(Y.q, M), pt(Y.k, M), pt(Y.v, M), Y.q.tau, Y.k.tau, Y.v.tau, nwk(Y.q, M), nwk(Y.k, M), nwk(Y.v, M),
                                        Y.q.signs_out, Y.k.signs_out, Y.v.signs_out, Y.qn, Y.kn, eps_, M, dpos, rope_, q16_, gate16_, Y.kc, Y.vc, max_ctx_};
    if (xsmc_) X.xsm = Q35Xsm{us_, S_, eps_, nmode(M, true)};
    X.k8 = Y.k8; X.v8 = Y.v8; X.ks = Y.ks; X.vs = Y.vs; X.kv_fp16 = kv_fp16_; X.tp = tp_size_;
    X.lora_q = dq; X.lora_k = dk; X.lora_v = dv;   
    if (use_kvx) {
      X.kp = Y.kp; X.vp = Y.vp; X.kps_bf16 = Y.kps_bf16; X.vps_bf16 = Y.vps_bf16; X.pks = kvx_stride_; X.kvx = kvx_desc;
    } else {
#if YSKN_KVX_MODE == 3
    { int ord = -1;
      if (l >= 0 && l < (int)L_.size() && L_[(size_t)l].full) { ord = 0; for (int i = 0; i < l; ++i) if (L_[(size_t)i].full) ++ord; }
      X.tb = ord >= 0 ? tb_dev_ptr() : nullptr; X.tb_layer = ord < 0 ? 0 : ord; X.tb_scr = tb_scr_; }
#endif
#if YSKN_KVX_MODE == 3
    if (cap_ord >= 0) {                                                
      if (M > stg_rows_) throw std::runtime_error("YSKN_TB_CAP=1: a pass has more rows than the staging container");
      X.pks = 32 * tbcap_kb_;
      if (Y.kp) { X.k8 = stg_k8_; X.ks = stg_ks_; X.kstg = stg_rows_; X.kp = Y.kp; X.kps = Y.kps; }
      if (Y.vp) { X.v8 = stg_v8_; X.vs = stg_vs_; X.vstg = stg_rows_; X.vp = Y.vp; X.vps = Y.vps; }
    }
#endif
    }
    if (pf_on(2, M)) X.pf = pf_of({&Y.o}, -1.0);                          
    if (ms_now_) ms_attn_post(Y, X);                                     // multi-stream pass: its own kernels
    else {
    if (wk_now_) launch_wk_attn_post(X, d_wk_, st_); else launch_q35_attn_post(X, st_);
#if YSKN_KVX_MODE == 3
    if (!use_kvx && X.tb && X.k8 && X.v8) launch_tb_requant(X, st_);                  
#endif
    }
  }
  if (cap_ && cap_stage_ == 3) for (size_t k = 0; k < cap_layers_.size(); ++k) if (cap_layers_[k] == l)
    cudaMemcpyAsync(cap_ + k * (size_t)Pmax_ * H_, q16_, (size_t)M * H_ * 2, cudaMemcpyDeviceToDevice, st_);
  const bool fa = fa_ && M > HM_; const int sp = atx_ ? atx_splits_ : (fa ? fa_splits_ : splits_);   
  const bool kz = kz_ && atx_ && Y.k8;                                    
  float* const kdbg = (kz && kz_dbg_ && l == kz_dbg_layer_) ? kz_dbg_ : nullptr;
  if (kdbg && S) { cudaMemcpyAsync(kz_dbgq_, q16_, (size_t)M * Q35_NH * Q35_HD * 2, cudaMemcpyDeviceToDevice, st_); kz_dbg_rows_ = M; }
  if (S && M <= Mmax_) {
    bool head_first = false;
    if (!ks(16384)) { Q35AttnArgs AT{q16_, Y.kc, Y.vc, max_ctx_, M, dpos, sp, pm_, pl_, pacc_, 1}; AT.k8 = Y.k8; AT.v8 = Y.v8; AT.ks = Y.ks; AT.vs = Y.vs; AT.kv_fp16 = kv_fp16_; AT.tp = tp_size_;
                      if (atx_ && atx_long_ > 0 && sp != atx_short_) { AT.splits_short = atx_short_; AT.long_len = atx_long_; }
                      AT.vsp = atx_vsp_;
                      if (ms_now_) ms_attention(Y, AT, cap_ord, kz);         // multi-stream pass: its own kernels
                      else if (use_kvx) head_first = launch_q35_prefill_atx_kvx(Q35AtxKvxArgs{AT, wk_now_ ? d_wk_ : nullptr, Y.kp, Y.vp, Y.kps_bf16, Y.vps_bf16, kvx_desc.d_k_prof, kvx_desc.d_v_prof, kvx_stride_, Y.ksink, Y.vsink, rotg4_sink_, rotg4_sink_cap_, Y.kring, Y.vring, rotg4_ring_cap_, rotg4_ring_cap_ ? (rotg4_ring_cap_ - 1) : 0, rotg4_local_shift_}, st_);
                      else if (kz) launch_q35_kz(AT, wk_now_ ? d_wk_ : nullptr, st_);
                      else if (atx_) { if (cap_ord >= 0) head_first = launch_q35_prefill_atx_pk(AT, wk_now_ ? d_wk_ : nullptr, Q35PkArgs{Y.kp, Y.vp, Y.kps, Y.vps, tb_rec_, cap_ord, tbcap_kb_}, st_); else launch_q35_atx(AT, wk_now_ ? d_wk_ : nullptr, st_); }
                      else if (wk_now_) launch_wk_attention(AT, d_wk_, st_);
                      else if (fa) launch_q35_fa(AT, st_); else launch_q35_attention(AT, st_); }
    if (!ks(16384)) { Q35CombineArgs CB{pm_, pl_, pacc_, sp, M, gate16_, Y.o.signs_in, qx_, alpha_}; CB.lo = lo_now_ ? 1 : 0; CB.tp = tp_size_;
                      if (lp) CB.x_out = loop_.x_act;
                      if (use_kvx) CB.kvx = kvx_desc;
                      if (atx_ && atx_long_ > 0 && sp != atx_short_) { CB.d_pos = dpos; CB.wk = wk_now_ ? d_wk_ : nullptr; CB.splits_short = atx_short_; CB.long_len = atx_long_; }
                      if (ms_now_) launch_q35_combine_ms(CB, ms_pos_, st_);
                      else if (kz) launch_q35_kz_combine(CB, kdbg, st_); else if (head_first) launch_q35_head_first_combine(CB, st_); else launch_q35_combine(CB, st_); }
  } else if (S) {                                                       
    bool fa2_done = false;
#ifdef KVX_ROTG4
    const char* e_fa2 = std::getenv("YSKN_Q35_PF_FA2");
    const bool pf_fa2_on = !e_fa2 || !e_fa2[0] || std::atoi(e_fa2) != 0;
    const char* e_fp8 = std::getenv("YSKN_Q35_PF_FP8");
    const bool pf_fp8_on = !e_fp8 || !e_fp8[0] || std::atoi(e_fp8) != 0;
    const char* e_fa3 = std::getenv("YSKN_Q35_PF_FA3");
    const bool pf_fa3_on = !e_fa3 || !e_fa3[0] || std::atoi(e_fa3) != 0;
    if (pf_fa2_on && M >= 128 && M <= Pmax_ && use_kvx && !lp && !kz && !ms_now_ && !wk_now_ && !lo_now_ && !ks(16384) &&
        kvx_desc.enabled && kvx_desc.mode == yskn_kvx::KVX_MODE_A_LITE &&
        (kvx_desc.flags & yskn_kvx::KVX_FLAG_UV_FUSED_WO) == 0u &&
        Y.kp && Y.vp && Y.kps_bf16 && Y.vps_bf16) {
      Q35PfFa2Args FA{};
      FA.q16         = q16_;
      FA.gate16      = gate16_;
      FA.kp          = Y.kp;
      FA.vp          = Y.vp;
      FA.kps_bf16    = Y.kps_bf16;
      FA.vps_bf16    = Y.vps_bf16;
      FA.ksink       = Y.ksink;
      FA.vsink       = Y.vsink;
      FA.kring       = Y.kring;
      FA.vring       = Y.vring;
      FA.pf_kring    = rotg4_pf_stage ? rotg4_pf_kring_ : nullptr;
      FA.pf_vring    = rotg4_pf_stage ? rotg4_pf_vring_ : nullptr;
      FA.d_wo_gain   = kvx_desc.d_wo_gain;
      FA.d_mu_v_raw  = kvx_desc.d_mu_v_raw;
      FA.sg_in       = Y.o.signs_in;
      FA.qx          = qx_;
      FA.alpha       = alpha_;
      FA.d_pos       = dpos;
      FA.M           = M;
      FA.max_ctx     = max_ctx_;
      FA.sink_n      = rotg4_sink_;
      FA.sink_cap    = rotg4_sink_cap_;
      FA.ring_cap    = rotg4_ring_cap_;
      FA.pf_cap      = Pmax_;
      FA.local_shift = rotg4_local_shift_;
      FA.use_fp8     = pf_fp8_on ? 1 : 0;
      FA.tp          = tp_size_;
      cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
      const bool stream_cap = (cudaStreamIsCapturing(st_, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone);
      if (pf_fa3_on && pf_fp8_on && !stream_cap && host_pos_ >= 0 && fa2_sc_cap_ >= host_pos_ + M) {
        const int base_h = host_pos_;
        const bool has_ring = (rotg4_local_shift_ > 0 && (Y.kring != nullptr || rotg4_pf_stage));
        int lt_unpack = 0x7fffffff;
        if (has_ring) {
          const int qb = base_h >> rotg4_local_shift_;
          lt_unpack = (qb > 1) ? ((qb - 1) << rotg4_local_shift_) : 0;
        }
        int t_start = 0;
        if (fa2_sc_layer_ == l && fa2_sc_rot_end_ <= base_h && fa2_sc_rot_end_ <= lt_unpack) {
          t_start = fa2_sc_rot_end_ / 64;
        }
        FA.sc_k_fp8      = fa2_sc_k_;
        FA.sc_v_fp8_t    = fa2_sc_vt_;
        FA.sc_k_sc       = fa2_sc_ksc_;
        FA.sc_v_sc       = fa2_sc_vsc_;
        FA.sc_cap_tokens = fa2_sc_cap_;
        FA.sc_t_start    = t_start;
        FA.sc_lt_unpack  = lt_unpack;
        FA.sc_base_host  = base_h;
        FA.use_fa3       = 1;
      }
      if (launch_q35_pf_fa2_rotg4(FA, st_)) {
        if (FA.use_fa3) {
          fa2_sc_layer_ = l;
          fa2_sc_rot_end_ = (FA.sc_lt_unpack < FA.sc_base_host + M)
                                ? ((FA.sc_lt_unpack / 64) * 64)
                                : (((FA.sc_base_host + M) / 64) * 64);
        }
        if (rotg4_pf_stage) {
          const int n_tail = std::min(M, rotg4_ring_cap_);
          const int off    = M - n_tail;
          launch_rotg4_ring_commit(rotg4_pf_kring_, rotg4_pf_vring_, Y.kring, Y.vring,
                                   dpos, off, n_tail, Pmax_, rotg4_ring_cap_, st_, off, kvh_);
        }
        fa2_done = true;
      }
    }
#endif
    if (!fa2_done) {
      launch_q35_pos_slices(dpos, slices, (M + Mmax_ - 1) / Mmax_, Mmax_, st_);
      for (int s = 0; s < M; s += Mmax_) {
        const int Ms = std::min(Mmax_, M - s); const size_t qo = (size_t)s * nh_ * Q35_HD;
        bool head_first = false;
        Q35AttnArgs AS{q16_ + qo, Y.kc, Y.vc, max_ctx_, Ms, slices + s / Mmax_, sp, pm_, pl_, pacc_}; AS.k8 = Y.k8; AS.v8 = Y.v8; AS.ks = Y.ks; AS.vs = Y.vs; AS.kv_fp16 = kv_fp16_; AS.tp = tp_size_;
        if (atx_ && atx_long_ > 0 && sp != atx_short_) { AS.splits_short = atx_short_; AS.long_len = atx_long_; }
        AS.vsp = atx_vsp_;
#ifdef KVX_ROTG4
        if (rotg4_pf_stage) {
          launch_rotg4_ring_commit(rotg4_pf_kring_, rotg4_pf_vring_, Y.kring, Y.vring,
                                   slices + s / Mmax_, s, Ms, Pmax_, rotg4_ring_cap_, st_, 0, kvh_);
        }
#endif
        if (use_kvx) head_first = launch_q35_prefill_atx_kvx(Q35AtxKvxArgs{AS, nullptr, Y.kp, Y.vp, Y.kps_bf16, Y.vps_bf16, kvx_desc.d_k_prof, kvx_desc.d_v_prof, kvx_stride_, Y.ksink, Y.vsink, rotg4_sink_, rotg4_sink_cap_, Y.kring, Y.vring, rotg4_ring_cap_, rotg4_ring_cap_ ? (rotg4_ring_cap_ - 1) : 0, rotg4_local_shift_}, st_);
        else if (kz) launch_q35_kz(AS, nullptr, st_); else if (atx_) { if (cap_ord >= 0) head_first = launch_q35_prefill_atx_pk(AS, nullptr, Q35PkArgs{Y.kp, Y.vp, Y.kps, Y.vps, tb_rec_, cap_ord, tbcap_kb_}, st_); else launch_q35_atx(AS, nullptr, st_); } else if (fa) launch_q35_fa(AS, st_); else launch_q35_attention(AS, st_);
        Q35CombineArgs CB{pm_, pl_, pacc_, sp, Ms, gate16_ + qo, Y.o.signs_in, qx_ + qo, alpha_ + (size_t)s * (nh_ * Q35_HD / 512)}; CB.tp = tp_size_;
        if (lp) CB.x_out = loop_.x_act + qo;
        if (use_kvx) CB.kvx = kvx_desc;
        if (atx_ && atx_long_ > 0 && sp != atx_short_) { CB.d_pos = slices + s / Mmax_; CB.splits_short = atx_short_; CB.long_len = atx_long_; }
        if (kz) launch_q35_kz_combine(CB, kdbg ? kdbg + qo : nullptr, st_); else if (head_first) launch_q35_head_first_combine(CB, st_); else launch_q35_combine(CB, st_);
      }
    }
  }
  if (!do_o_res) {
    return;
  }
  if (pf_on(4, M)) next_pf_ = pf_of({&Y.gate, &Y.up}, l2pf_mb_[0]);
  if (lp) {
    launch_loop_lora_write_f32(loop_.x_act, nullptr, eps_, lp->w->o, lp->g_o, loop_.ws_mid, loop_.delta_buf, M, st_);
    gemv_res(Y.o, M, Y.ln2, Y.gate.signs_in, xn_, loop_.delta_buf);
  } else {
    gemv_res(Y.o, M, Y.ln2, Y.gate.signs_in, nullptr);
  }
}
void Engine35::flow_mlp(Q35Layer& Y, int M, int l, bool prepare_only) {
  Q35FlowMlpArgs A;
  auto mk = [&](std::initializer_list<DevTensor*> ts, const int8_t* qx, const float* alpha, float* us_out) {   
    GemvLaunch P{}; P.M = M; P.stage_bytes = 0;
    for (DevTensor* t : ts) { P.seg[P.n_seg] = GemvSeg{t->dev, pt(*t, M), 0};
      if (M >= 4 && t->nw_big > 0) P.seg[P.n_seg].t.n_workers = t->nw_big;
      P.max_workers = std::max(P.max_workers, P.seg[P.n_seg].t.n_workers); P.n_seg++; }
    P.qx = qx; P.alpha = alpha; P.xsum = 1; P.us_out = us_out; P.xsm_part = 0; return P; };
  A.gu = mk({&Y.gate, &Y.up}, qx_, alpha_, us_); A.dn = mk({&Y.down}, qxd_, ald_, usd_); A.M = M; A.F = F_;
  A.tau_g = Y.gate.tau; A.tau_u = Y.up.tau; A.sg_g = Y.gate.signs_out; A.sg_u = Y.up.signs_out; A.sg_dn_in = Y.down.signs_in;
  A.S = S_; A.eps = eps_; A.qxd = qxd_; A.ald = ald_; A.tau_dn = Y.down.tau; A.sg_dn_out = Y.down.signs_out; A.h = h_;
  if (l + 1 < nlayers_) { const Q35Layer& Nx = L_[l + 1]; A.w = Nx.ln1; A.sg_next = Nx.full ? Nx.q.signs_in : Nx.qkv.signs_in; A.xu = Nx.full ? nullptr : xn_; }
  else { A.w = fnorm_; A.sg_next = head_.signs_in; A.xu = mtp_.on ? xn_ : nullptr; }
  A.qx = qx_; A.alpha = alpha_; A.S_out = S_;
  A.cnt = flow_cnt_ + (size_t)l * 64; A.cnt_next = flow_cnt_ + (size_t)((l + 1) % nlayers_) * 64;
  if (prepare_only) { prepare_q35_flow_mlp(A); return; }
  if (l == 0) A.trace = flow_trace_;
  launch_q35_flow_mlp(A, st_);
}
bool Engine35::prefill_mlp_stripes(Q35Layer& Y, int M) {
  const int rows = mlp_stripe_rows_;
  if (!rows || M <= rows || M % rows || rows <= xw_rows_ || !g6_.weights ||
      !xsmc_ || xsm_part_ || lo_now_ || kskip_ || F_ < H_ ||
      !g6_.cached.count(Y.gate.dev.lno) || !g6_.cached.count(Y.up.dev.lno))
    return false;

  // A row's gate and up floats are used only by the activation transform.
  // Keep two row stripes hot and consume them before producing the next pair.
  const int input_groups = H_ / 512, output_groups = F_ / 512;
  const auto* const input = in2_ ? qx2_ : qx_;
  const auto* const input_scales = in2_ ? alpha2_ : alpha_;
  GemvLaunch P{};
  P.M = rows; P.xsum = 1; P.n_seg = 2;
  P.seg[0] = GemvSeg{Y.gate.dev, pt(Y.gate, M), 0};
  P.seg[1] = GemvSeg{Y.up.dev, pt(Y.up, M), 0};
  P.xsm_sst = Q35_SST; P.xsm_nb = input_groups; P.xsm_n = float(H_); P.xsm_eps = eps_;
  Q35MlpArgs X{P.seg[0].part, P.seg[1].part, Y.gate.tau, Y.up.tau, nwk(Y.gate, rows), nwk(Y.up, rows),
               Y.gate.signs_out, Y.up.signs_out, rows, F_, Y.down.signs_in, nullptr, nullptr};
  // The output can share the input allocation. F >= H, so expanding from the
  // highest row towards zero preserves all as-yet unread activations and scales.
  for (int start = M - rows; start >= 0; start -= rows) {
    const size_t offset = size_t(start);
    P.qx = input + offset * H_; P.alpha = input_scales + offset * input_groups;
    P.xsm_S = S_ + offset * Q35_SST; P.us_out = us_ + offset;
    if (!launch_q35_g6(P, g6_, smp_p_.pm, st_)) {
      if (start == M - rows) return false;
      throw std::runtime_error("prefill MLP stripe lost GEMM eligibility");
    }
    X.qx = qx_ + offset * F_; X.alpha = alpha_ + offset * output_groups;
    X.xsm = Q35Xsm{P.us_out, P.xsm_S, eps_, nmode(rows, true)};
    launch_q35_mlp(X, st_);
  }
  in2_ = false;
  return true;
}

void Engine35::mlp_block(Q35Layer& Y, int M, bool down, const LoopLayerPass* lp) {
  if (!lp && mlp_stripe_rows_ && prefill_mlp_stripes(Y, M)) {
    if (down) gemv({&Y.down}, M);
    return;
  }
  const bool G = !(kskip_ & 16), S = !(kskip_ & 32);
  if (G) gemv({&Y.gate, &Y.up}, M, true);
  if (lp && S && !ks(128)) {
    launch_loop_lora_write_f32(xn_, xsmc_ ? S_ : nullptr, eps_, lp->w->up, lp->g_up, loop_.ws_mid, loop_.delta_buf, M, st_);
  }
  if (S && !ks(128)) { Q35MlpArgs X{pt(Y.gate, M), pt(Y.up, M), Y.gate.tau, Y.up.tau, nwk(Y.gate, M), nwk(Y.up, M), Y.gate.signs_out, Y.up.signs_out, M, F_,
                            Y.down.signs_in, qx_, alpha_};
    if (xsmc_) X.xsm = Q35Xsm{us_, S_, eps_, nmode(M, true)};
    if (pf_on(8, M)) X.pf = pf_of({&Y.down}, l2pf_mb_[1]);
    X.lo = lo_now_ ? 1 : 0;
    if (lp) { X.lora_u = loop_.delta_buf; X.x_out = loop_.x_act; }
    launch_q35_mlp(X, st_); }
  if (G && down) gemv({&Y.down}, M);
}
void Engine35::layer(int l, int M, int n_commit) {
  if (tp_size_ == 2 && peer_) { layer_tp2(l, M, n_commit); return; }
  const Q35Layer* nx = (l + 1 < nlayers_) ? &L_[l + 1] : nullptr;
  layer_run(L_[l], l, M, n_commit, nullptr, nx, true, nx ? !nx->full : mtp_.on);
}
void Engine35::layer_half1_tp(int l, int M, int n_commit) {
  Q35Layer& Y = L_[l];
  const bool G = !(kskip_ & 16), S = !(kskip_ & 32);
  if (!Y.full) {
    uint16_t* const pmx = M > Mmax_ ? pmix_big_ : Y.pmix; float* const pab = M > Mmax_ ? pab_big_ : Y.pab;
    const bool fuse_ab = M <= 32 || (M <= xw_rows_ && xsmc_);
    Q35AbArgs AB{xn_, Y.wb, Y.wa, M, pab}; AB.tp = tp_size_;
    if (xsmc_) { AB.S = S_; AB.eps = eps_; }
    if (S && !ks(256) && !fuse_ab) launch_q35_ab(AB, st_);
    if (G) gemv({&Y.qkv, &Y.z}, M, true);
    if (tq_qx_) { qx_ = scr_qx_; alpha_ = scr_al_; }
    if (S && !ks(512)) {
      Q35MixArgs X{pt(Y.qkv, M), pt(Y.z, M), Y.qkv.tau, Y.z.tau, nwk(Y.qkv, M), nwk(Y.z, M), Y.qkv.signs_out, Y.z.signs_out, M, pmx, z_};
      X.tp = tp_size_;
      if (fuse_ab && !ks(256)) { X.ab = AB; X.with_ab = 1; }
      if (xsmc_) X.xsm = Q35Xsm{us_, S_, eps_, nmode(M, true)};
      launch_q35_mix(X, st_);
    } else if (S && fuse_ab && !ks(256)) launch_q35_ab(AB, st_);
    const bool keep = opt_kconv_ && M <= HM_;
    float *cq = keep ? Y.tq : gq_, *ck = keep ? Y.tk : gk_, *cv = keep ? Y.tv : gv_, *cb = keep ? Y.tbeta : gbeta_, *cg = keep ? Y.tg : gg_;
    if (S && !ks(1024)) {
      Q35ConvArgs CA{pmx, Y.conv, Y.hist, pab, Y.A_log, Y.dt_bias, M, n_commit, cq, ck, cv, cb, cg}; CA.tp = tp_size_;
      if (wk_now_) launch_wk_conv(CA, d_wk_, st_); else launch_q35_conv(CA, st_);
    }
    if (S && !ks(2048)) {
      Q35StateArgs SA{cq, ck, cv, cb, cg, Y.S, M, n_commit, core_, pmx, Y.hist}; SA.tp = tp_size_;
      if (M >= 64 && M <= Pmax_ && n_commit == M && !wk_now_) { SA.wy_w = wy_w_; SA.wy_u = wy_u_; SA.wy_a = wy_a_; }
      if (wk_now_) launch_wk_state(SA, d_wk_, st_); else launch_q35_state(SA, st_);
    }
    if (S && !ks(4096)) {
      Q35GdnOutArgs GO{core_, z_, Y.gnorm, eps_, M, Y.out.signs_in, qx_, alpha_, 0, nullptr}; GO.tp = tp_size_;
      launch_q35_gdn_out(GO, st_);
    }
  } else {
    attn_block(Y, l, M, d_pos_, pos_slices_, nullptr, false);
  }
}
void Engine35::layer_tp2(int l, int M, int n_commit) {
  Q35Layer& Y0 = L_[l];
  Q35Layer& Y1 = peer_->L_[l];
  const bool G = !(kskip_ & 16);
  // Half 1: Attention or GDN up through activation quant (qx_, alpha_) concurrently on both GPUs.
  layer_half1_tp(l, M, n_commit);
  {
    DevGuard g(peer_->dev_id_);
    g_pdl_rows = M;
    peer_->xsmc_ = xsmc_; peer_->wk_now_ = wk_now_; peer_->lo_now_ = false; peer_->in2_ = false;
    peer_->layer_half1_tp(l, M, n_commit);
  }
  if (M <= xw_rows_) tp2_sync_amax(M, (Y0.full ? (nh_ * Q35_HD) : z_dim_) / 512);
  if (G) {
    gemv({Y0.full ? &Y0.o : &Y0.out}, M);
    DevGuard g(peer_->dev_id_);
    peer_->gemv({Y1.full ? &Y1.o : &Y1.out}, M);
  }
  // AllReduce 1 + residual + ln2 norm on both GPUs.
  tp2_allreduce_res(Y0.full ? Y0.o : Y0.out, Y1.full ? Y1.o : Y1.out, M,
                    Y0.ln2, Y0.gate.signs_in, nullptr,
                    Y1.ln2, Y1.gate.signs_in, nullptr);
  if (cap_ && cap_stage_ == 1) for (size_t k = 0; k < cap_layers_.size(); ++k) if (cap_layers_[k] == l)
    cudaMemcpyAsync(cap_ + k * (size_t)Pmax_ * H_, h_, (size_t)M * H_ * 4, cudaMemcpyDeviceToDevice, st_);
  // Half 2: MLP gate/up + activation concurrently on both GPUs, then exact amax sync + down GEMV.
  mlp_block(Y0, M, false, nullptr);
  {
    DevGuard g(peer_->dev_id_);
    peer_->mlp_block(Y1, M, false, nullptr);
  }
  if (M <= xw_rows_) tp2_sync_amax(M, F_ / 512);
  if (G) {
    gemv({&Y0.down}, M);
    DevGuard g(peer_->dev_id_);
    peer_->gemv({&Y1.down}, M);
  }
  // AllReduce 2 + residual + next layer ln1 (or fnorm) on both GPUs.
  const Q35Layer* nx0 = (l + 1 < nlayers_) ? &L_[l + 1] : nullptr;
  const Q35Layer* nx1 = (l + 1 < nlayers_) ? &peer_->L_[l + 1] : nullptr;
  const uint16_t* w0 = nx0 ? nx0->ln1 : fnorm_;
  const uint16_t* w1 = nx1 ? nx1->ln1 : peer_->fnorm_;
  const int8_t* sg0 = nx0 ? (nx0->full ? nx0->q.signs_in : nx0->qkv.signs_in) : head_.signs_in;
  const int8_t* sg1 = nx1 ? (nx1->full ? nx1->q.signs_in : nx1->qkv.signs_in) : peer_->head_.signs_in;
  uint16_t* xn0 = nx0 ? (!nx0->full ? xn_ : nullptr) : (mtp_.on ? xn_ : nullptr);
  uint16_t* xn1 = nx1 ? (!nx1->full ? peer_->xn_ : nullptr) : nullptr;
  tp2_allreduce_res(Y0.down, Y1.down, M, w0, sg0, xn0, w1, sg1, xn1);
}
void Engine35::layer_run(Q35Layer& Y, int l, int M, int n_commit, const LoopLayerPass* lp, const Q35Layer* next_Y, bool do_next_norm, bool next_need_xn) {
  const bool G = !(kskip_ & 16), S = !(kskip_ & 32);
  if (!Y.full) {
    uint16_t* const pmx = M > Mmax_ ? pmix_big_ : Y.pmix; float* const pab = M > Mmax_ ? pab_big_ : Y.pab;
    const bool fuse_ab = M <= 32 || (M <= xw_rows_ && xsmc_);             // exact-sum wide passes: the gates in the mix launch up to 64 rows
    Q35AbArgs AB{xn_, Y.wb, Y.wa, M, pab}; AB.tp = tp_size_;
    if (xsmc_) { AB.S = S_; AB.eps = eps_; }                               
    if (S && !ks(256) && !fuse_ab) launch_q35_ab(AB, st_);
    if (G) gemv({&Y.qkv, &Y.z}, M, true);
    if(tq_qx_) {qx_=scr_qx_;alpha_=scr_al_;}
    if (S && !ks(512)) {
      Q35MixArgs X{pt(Y.qkv, M), pt(Y.z, M), Y.qkv.tau, Y.z.tau, nwk(Y.qkv, M), nwk(Y.z, M), Y.qkv.signs_out, Y.z.signs_out, M, pmx, z_}; X.tp = tp_size_;
      if (fuse_ab && !ks(256)) { X.ab = AB; X.with_ab = 1; }
      if (xsmc_) X.xsm = Q35Xsm{us_, S_, eps_, nmode(M, true)};
      if (pf_on(1, M)) X.pf = pf_of({&Y.out}, -1.0);                       
      launch_q35_mix(X, st_);
    } else if (S && fuse_ab && !ks(256)) launch_q35_ab(AB, st_);
    if (lp && S) {
      const float* sptr = xsmc_ ? S_ : nullptr;
      if (!ks(512)) launch_loop_lora_add_bf16(xn_, sptr, eps_, lp->w->qkv, lp->g_qkv, loop_.ws_mid, pmx, Q35_CONV, 0, M, st_);
      if (!ks(256)) {
        launch_loop_lora_add_f32(xn_, sptr, eps_, lp->w->b, lp->g_b, loop_.ws_mid, pab, 96, 0, M, st_);
        launch_loop_lora_add_f32(xn_, sptr, eps_, lp->w->a, lp->g_a, loop_.ws_mid, pab, 96, 48, M, st_);
      }
    }
    const bool keep = opt_kconv_ && M <= HM_;                         
    float *cq = keep ? Y.tq : gq_, *ck = keep ? Y.tk : gk_, *cv = keep ? Y.tv : gv_, *cb = keep ? Y.tbeta : gbeta_, *cg = keep ? Y.tg : gg_;
    if (ms_now_) { if (!keep) throw std::runtime_error("multi-stream pass: needs the kept conv outputs (set_opt 5)");
                   const MsKeep& K = ms_keep_[ms_par_][(size_t)l]; cq = K.tq; ck = K.tk; cv = K.tv; cb = K.tbeta; cg = K.tg; }   // this pass's set (never Y.tq..)
    if (S && !ks(1024)) { Q35ConvArgs CA{pmx, Y.conv, Y.hist, pab, Y.A_log, Y.dt_bias, M, n_commit, cq, ck, cv, cb, cg}; CA.tp = tp_size_;
                          if (ms_now_) launch_q35_conv_ms(CA, Q35ConvMs{ms_rows(), ms_tab_[l].hist}, st_);
                          else if (wk_now_) launch_wk_conv(CA, d_wk_, st_); else launch_q35_conv(CA, st_); }
    if (S && !ks(2048)) { Q35StateArgs SA{cq, ck, cv, cb, cg, Y.S, M, n_commit, core_, pmx, Y.hist}; SA.tp = tp_size_;
                          if (M >= 64 && M <= Pmax_ && n_commit == M && !ms_now_ && !wk_now_) { SA.wy_w = wy_w_; SA.wy_u = wy_u_; SA.wy_a = wy_a_; }
                          if (ms_now_) { const MsKeep& Kp = ms_keep_[ms_par_ ^ 1][(size_t)l];   // the accepted rows of the pass before
                                         launch_q35_state_ms(SA, Q35StateMs{ms_rows(), ms_tab_[l].S, ms_tab_[l].hist, Kp.tk, Kp.tv, Kp.tbeta, Kp.tg}, st_); }
                          else if (wk_now_) launch_wk_state(SA, d_wk_, st_); else launch_q35_state(SA, st_); }
    if (S && !ks(4096)) { Q35GdnOutArgs GO{core_, z_, Y.gnorm, eps_, M, Y.out.signs_in, qx_, alpha_, lo_now_ ? 1 : 0, lp ? loop_.x_act : nullptr}; GO.tp = tp_size_; launch_q35_gdn_out(GO, st_); }
    if (cap_ && cap_stage_ == 2) for (size_t k = 0; k < cap_layers_.size(); ++k) if (cap_layers_[k] == l) {
      for (int rr = 0; rr < M; ++rr) cudaMemcpyAsync(cap_ + k * (size_t)Pmax_ * H_ + (size_t)rr * H_, core_ + (size_t)rr * Q35_Z,
                                                 (size_t)H_ * 4, cudaMemcpyDeviceToDevice, st_); }
    if (pf_on(4, M)) next_pf_ = pf_of({&Y.gate, &Y.up}, l2pf_mb_[0]);
    if (lp) {
      launch_loop_lora_write_f32(loop_.x_act, nullptr, eps_, lp->w->out, lp->g_out, loop_.ws_mid, loop_.delta_buf, M, st_);
      gemv_res(Y.out, M, Y.ln2, Y.gate.signs_in, xn_, loop_.delta_buf);
    } else {
      gemv_res(Y.out, M, Y.ln2, Y.gate.signs_in, nullptr);
    }
  } else attn_block(Y, l, M, d_pos_, pos_slices_, lp);
  if (cap_ && cap_stage_ == 1) for (size_t k = 0; k < cap_layers_.size(); ++k) if (cap_layers_[k] == l)
    cudaMemcpyAsync(cap_ + k * (size_t)Pmax_ * H_, h_, (size_t)M * H_ * 4, cudaMemcpyDeviceToDevice, st_);
  if (!lp && !tq_qx_ && flow_ok(M)) { flow_mlp(Y, M, l); return; }                       
  mlp_block(Y, M, false, lp);
  if (do_next_norm && next_Y && pf_on(16, M)) { next_pf_ = next_Y->full ? pf_of({&next_Y->q, &next_Y->k}, l2pf_mb_[2]) : pf_of({&next_Y->qkv, &next_Y->z}, l2pf_mb_[2]); }
  const float* dn_lora = nullptr;
  if (lp) {
    launch_loop_lora_write_f32(loop_.x_act, nullptr, eps_, lp->w->down, lp->g_down, loop_.ws_mid, loop_.delta_buf, M, st_);
    dn_lora = loop_.delta_buf;
  }
  if (!do_next_norm) {
    gemv_res(Y.down, M, nullptr, nullptr, nullptr, dn_lora);
  } else if (next_Y) {
    gemv_res(Y.down, M, next_Y->ln1, next_Y->full ? next_Y->q.signs_in : next_Y->qkv.signs_in, next_need_xn ? xn_ : nullptr, dn_lora);
  } else {
    gemv_res(Y.down, M, fnorm_, head_.signs_in, mtp_.on ? xn_ : nullptr, dn_lora);
  }
}


void Engine35::head_slice_local(int row0, int rows, bool topk, bool nll) {
  GemvLaunch P{}; P.M = rows; P.stage_bytes = 0; P.seg[0] = GemvSeg{head_.dev, head_.part, 0}; P.n_seg = 1;
  P.n_ctas = (head_.dev.N / 64 + GEMV_WARPS - 1) / GEMV_WARPS; P.max_workers = head_.dev.n_workers;
  P.qx = qx_ + (size_t)row0 * H_; P.alpha = alpha_ + (size_t)row0 * (H_ / 512);
  if (xsmc_) { P.xsum = 1; P.us_out = us_; }
  launch_lnord(P, st_);
  ArgmaxArgs AA{head_.part, head_.tau, V_local_, logits_, d_next8_ + row0, blk_val_, blk_idx_, head_.dev.n_workers, rows, 0, rows}; AA.cnt = am_cnt_;
  AA.suppressed = suppress_on_ ? suppressed_ : nullptr;
  if (xsmc_) { AA.us = us_; AA.rr = S_ + (size_t)row0 * Q35_SST; AA.xsm_eps = eps_; AA.xsm_nb = H_ / 512; AA.xsm_stride = Q35_SST; AA.xsm_n = (float)H_; }
  launch_argmax(AA, st_);
  if (!smp_) {
    launch_tp2_reduce_local_argmax(blk_val_, blk_idx_, tp_val_, tp_idx_, rows, V_offset_, st_);
  } else {
    launch_tp2_local_topk20(logits_, V_local_, rows, smp_p_.top_k, V_offset_, kj_val_, kj_idx_, tp_k20v_, tp_k20i_, st_);
  }
  if (topk) {
    TopkArgs TA{logits_, V_local_, tk_val_, tk_idx_, top_val_ + (size_t)row0 * 8, top_idx_ + (size_t)row0 * 8, rows}; TA.cnt = tk_cnt_;
    launch_topk8(TA, st_);
  }
  if (nll) {
    launch_tp2_local_nll_stats(logits_, d_target8_ + row0, V_local_, rows, V_offset_, tp_nll_max_, tp_nll_sum_, tp_nll_tlog_, st_);
  }
}

void Engine35::head_slice(int row0, int rows, bool advance, bool topk, bool nll) {
  if (tp_size_ == 2 && tp_head_shard_ && peer_) {
    head_slice_local(row0, rows, topk, nll);
    {
      DevGuard g(peer_->dev_id_);
      g_pdl_rows = rows;
      peer_->xsmc_ = xsmc_; peer_->wk_now_ = wk_now_; peer_->lo_now_ = false; peer_->in2_ = false;
      peer_->head_slice_local(row0, rows, topk, nll);
    }
    if (!smp_) {
      tp2_copy_from_peer(tp_val1_, peer_->tp_val_, (size_t)rows * 4);
      tp2_copy_from_peer(tp_idx1_, peer_->tp_idx_, (size_t)rows * 4);
      launch_tp2_merge_argmax(tp_val_, tp_idx_, tp_val1_, tp_idx1_, d_next8_ + row0, rows,
                              advance ? d_pos_ : nullptr, advance ? d_toks_ : nullptr, 1, st_);
    } else {
      tp2_copy_from_peer(tp_k20v1_, peer_->tp_k20v_, (size_t)rows * Q35_SMP_K * 4);
      tp2_copy_from_peer(tp_k20i1_, peer_->tp_k20i_, (size_t)rows * Q35_SMP_K * 4);
      launch_tp2_merge_sample(tp_k20v_, tp_k20i_, tp_k20v1_, tp_k20i1_, d_smp_, d_pos_, wk_now_ ? d_wk_ : nullptr,
                              row0, rows, d_next8_ + row0,
                              advance ? d_pos_ : nullptr, advance ? d_toks_ : nullptr, st_,
                              k20_on_ ? (d_k20v_ + (size_t)row0 * Q35_SMP_K) : nullptr,
                              k20_on_ ? (d_k20i_ + (size_t)row0 * Q35_SMP_K) : nullptr);
    }
    if (topk) {
      tp2_copy_from_peer(tp_tv1_, peer_->top_val_ + (size_t)row0 * 8, (size_t)rows * 8 * 4);
      tp2_copy_from_peer(tp_ti1_, peer_->top_idx_ + (size_t)row0 * 8, (size_t)rows * 8 * 4);
      launch_tp2_merge_topk8(top_val_ + (size_t)row0 * 8, top_idx_ + (size_t)row0 * 8, tp_tv1_, tp_ti1_,
                             top_val_ + (size_t)row0 * 8, top_idx_ + (size_t)row0 * 8, nullptr, rows, V_local_, st_);
    }
    if (nll) {
      tp2_copy_from_peer(tp_nll_max1_, peer_->tp_nll_max_, (size_t)rows * 4);
      tp2_copy_from_peer(tp_nll_sum1_, peer_->tp_nll_sum_, (size_t)rows * 4);
      tp2_copy_from_peer(tp_nll_tlog1_, peer_->tp_nll_tlog_, (size_t)rows * 4);
      launch_tp2_merge_nll(tp_nll_max_, tp_nll_sum_, tp_nll_tlog_, tp_nll_max1_, tp_nll_sum1_, tp_nll_tlog1_,
                           d_nll8_ + row0, rows, st_);
    }
    if (advance) {
      tp2_copy_to_peer(peer_->d_pos_, d_pos_, 4);
      tp2_copy_to_peer(peer_->d_toks_, d_toks_, 4);
    }
    return;
  }
  GemvLaunch P{}; P.M = rows; P.stage_bytes = 0; P.seg[0] = GemvSeg{head_.dev, head_.part, 0}; P.n_seg = 1;
  P.n_ctas = (head_.dev.N / 64 + GEMV_WARPS - 1) / GEMV_WARPS; P.max_workers = head_.dev.n_workers;
  P.qx = (in2_ ? qx2_ : qx_) + (size_t)row0 * H_; P.alpha = (in2_ ? alpha2_ : alpha_) + (size_t)row0 * (H_ / 512);   
  if (lo_now_) { P.qx = qx_; P.lo = 1; P.lo_t0 = row0; }                
  if (xsmc_) { P.xsum = 1; P.us_out = us_; }
  launch_lnord(P, st_);
  ArgmaxArgs AA{head_.part, head_.tau, V_, logits_, d_next8_ + row0, blk_val_, blk_idx_, head_.dev.n_workers, rows, 0, rows}; AA.cnt = am_cnt_;
  AA.suppressed = suppress_on_ ? suppressed_ : nullptr;
  if (xsmc_) { AA.us = us_; AA.rr = S_ + (size_t)row0 * Q35_SST; AA.xsm_eps = eps_; AA.xsm_nb = H_ / 512; AA.xsm_stride = Q35_SST; AA.xsm_n = (float)H_; }
  if (advance && !smp_) { AA.adv_pos = d_pos_; AA.adv_tok = d_toks_; AA.adv_greedy = 1; }
  launch_argmax(AA, st_);
  // sampling: this engine's setting; in a multi-stream pass the slots' (rows of slots with temperature 0 keep the argmax above)
  const bool smp = ms_now_ ? ms_smp_now_ : smp_ != 0;
  if (smp) {
    Q35SmpArgs KA{logits_, V_, rows, row0, d_next8_ + row0, d_pos_, wk_now_ ? d_wk_ : nullptr, d_smp_, kj_val_, kj_idx_, kj_cnt_};
    if (advance) { KA.adv_pos = d_pos_; KA.adv_tok = d_toks_; }
    if (topk && q35_smp2_on()) { KA.top_val = top_val_ + (size_t)row0 * 8; KA.top_idx = top_idx_ + (size_t)row0 * 8; }
    if (k20_on_ && q35_smp2_on()) { KA.topk_val = d_k20v_ + (size_t)row0 * Q35_SMP_K; KA.topk_idx = d_k20i_ + (size_t)row0 * Q35_SMP_K; }
    if (ms_now_) launch_q35_smp_ms(KA, ms_pos_, ms_prm_, st_); else launch_q35_smp(KA, st_);
  }
  if (topk && !(smp && q35_smp2_on())) { TopkArgs TA{logits_, V_, tk_val_, tk_idx_, top_val_ + (size_t)row0 * 8, top_idx_ + (size_t)row0 * 8, rows}; TA.cnt = tk_cnt_; launch_topk8(TA, st_); }
  if (nll) launch_nll(NllArgs{logits_, V_, d_target8_ + row0, d_nll8_ + row0, blk_max_, blk_sum_, rows}, st_);
  if (advance && peer_) {
    tp2_copy_to_peer(peer_->d_pos_, d_pos_, 4);
    tp2_copy_to_peer(peer_->d_toks_, d_toks_, 4);
  }
}
// The output layer of a pass of 17..64 rows: one exact-sum GEMV of all rows, then the same per-16-row argmax / sampling / top-8 / NLL
// launches as head_slice, reading rows row0.. of the int64 partials, us_ and S_.
void Engine35::head_wide(int M, bool topk, bool nll, int first, bool prompt) {
  GemvLaunch P{}; P.M = M; P.stage_bytes = 0; P.seg[0] = GemvSeg{head_.dev, head_.part, 0}; P.n_seg = 1;
  P.seg[0].t.n_workers = xw_nw(head_, M); P.max_workers = P.seg[0].t.n_workers;
  P.n_ctas = (head_.dev.N / 64 + GEMV_WARPS - 1) / GEMV_WARPS;
  P.qx = qx_ + (size_t)first * H_; P.alpha = alpha_ + (size_t)first * (H_ / 512); P.xsum = 1; P.us_out = us_;
  gemv_xw(P);
  for (int row0 = 0; row0 < M; row0 += HM_) {
    const int rows = std::min(HM_, M - row0);
    const int pos = first + row0;
    ArgmaxArgs AA{head_.part, head_.tau, V_, logits_, d_next8_ + pos, blk_val_, blk_idx_, head_.dev.n_workers, M, row0, rows}; AA.cnt = am_cnt_;
    AA.suppressed = suppress_on_ ? suppressed_ : nullptr;
    AA.us = us_; AA.rr = S_ + (size_t)first * Q35_SST; AA.xsm_eps = eps_; AA.xsm_nb = H_ / 512; AA.xsm_stride = Q35_SST; AA.xsm_n = (float)H_;
    if (prompt && smp_) launch_prompt_logits(AA, st_);
    else launch_argmax(AA, st_);
    if (smp_) {
      Q35SmpArgs KA{logits_, V_, rows, pos, d_next8_ + pos, d_pos_, wk_now_ ? d_wk_ : nullptr, d_smp_, kj_val_, kj_idx_, kj_cnt_};
      if (topk && q35_smp2_on()) { KA.top_val = top_val_ + (size_t)pos * 8; KA.top_idx = top_idx_ + (size_t)pos * 8; }
      if (k20_on_ && q35_smp2_on()) { KA.topk_val = d_k20v_ + (size_t)pos * Q35_SMP_K; KA.topk_idx = d_k20i_ + (size_t)pos * Q35_SMP_K; }
      launch_q35_smp(KA, st_);
    }
    if (topk && !(smp_ && q35_smp2_on())) { TopkArgs TA{logits_, V_, tk_val_, tk_idx_, top_val_ + (size_t)pos * 8, top_idx_ + (size_t)pos * 8, rows}; TA.cnt = tk_cnt_; launch_topk8(TA, st_); }
    if (nll) launch_nll(NllArgs{logits_, V_, d_target8_ + pos, d_nll8_ + pos, blk_max_, blk_sum_, rows}, st_);
  }
}
bool Engine35::head_all_rows_g6_local(int M) {
  static const int head_g6_env = [] { const char* e = std::getenv("YSKN_Q35_HEAD_G6"); return (e && e[0]) ? std::atoi(e) : 1; }();
  static const int head_stripe_env = [] { const char* e = std::getenv("YSKN_Q35_HEAD_STRIPE"); return (e && e[0]) ? std::atoi(e) : 0; }();
  if (!(head_g6_env && M >= 256 && M <= Pmax_ && q35_prefill_v2() &&
        !smp_ && !ms_now_ && !k20_on_ && xsmc_ && !xsm_part_ && !in2_ && !lo_now_ &&
        g6_.weights && ybuf_ && !head_.signs_out &&
        head_.dev.lno && head_.dev.lut8 && !head_.dev.tile_k && !head_.dev.group_worker &&
        head_.dev.N == V_local_ && head_.dev.N % 16 == 0 && head_.dev.Kc == H_ && head_.dev.Kc % 512 == 0 &&
        (head_.dev.k_default == 4 || head_.dev.k_default == 6 || head_.dev.k_default == 8 || head_.dev.k_default == 10)))
    return false;
  const int align = std::max(128, g6_.tile_cols > 0 ? g6_.tile_cols : 128);
  const size_t max_ns_w = g6_.weight_bytes / (size_t)head_.dev.Kc;
  const size_t max_ns_y = part_floats_ / (size_t)M;
  const size_t max_ns = std::min(max_ns_w, max_ns_y);
  const int target = head_stripe_env > 0 ? head_stripe_env : (m_.sm_count == 170 ? 10880 : 16384);
  int ns_cap = (int)(std::min<size_t>((size_t)target, max_ns) / (size_t)align) * align;
  if (ns_cap < align) ns_cap = (int)(std::min<size_t>((size_t)target, max_ns) / 16u) * 16;
  if (ns_cap < 16) return false;
  const size_t lno_tile_u4 = (size_t)(head_.dev.Kc / 512) * (size_t)head_.dev.k_default * 32u;
  const int last_start = ((M - 1) / HM_) * HM_;
  for (int n0 = 0; n0 < V_local_; n0 += ns_cap) {
    const int ns = std::min(ns_cap, V_local_ - n0);
    TensorDev sub = head_.dev;
    sub.N = ns;
    sub.tau = head_.dev.tau + n0;
    sub.lno = head_.dev.lno + (size_t)(n0 / 16) * lno_tile_u4;
    GemvLaunch P{};
    P.M = M;
    P.stage_bytes = 0;
    P.seg[0] = GemvSeg{sub, ybuf_, 0};
    P.n_seg = 1;
    P.qx = qx_;
    P.alpha = alpha_;
    P.xsum = 1;
    P.us_out = us_;
    P.xsm_S = S_;
    P.xsm_sst = Q35_SST;
    P.xsm_nb = H_ / 512;
    P.xsm_n = (float)H_;
    P.xsm_eps = eps_;
    if (!launch_q35_g6(P, g6_, 0, st_, true)) {
      if (n0 == 0) return false;
      throw std::runtime_error("head_all_rows: striped q35_g6 lost eligibility mid-vocab");
    }
    TopkStripeArgs TA{};
    TA.y = ybuf_;
    TA.tau = head_.tau;
    TA.suppressed = suppress_on_ ? suppressed_ : nullptr;
    TA.top_val = top_val_;
    TA.top_idx = top_idx_;
    TA.d_next = d_next8_;
    TA.logits_tail = logits_;
    TA.rows = M;
    TA.n0 = n0;
    TA.ns = ns;
    TA.V = V_local_;
    TA.last_start = last_start;
    TA.first_stripe = (n0 == 0) ? 1 : 0;
    TA.last_stripe = (n0 + ns == V_local_) ? 1 : 0;
    launch_topk8_stripe_merge(TA, st_);
  }
  return true;
}

void Engine35::head_all_rows(int M, bool topk, bool nll) {
  if (tp_size_ == 2 && tp_head_shard_ && peer_) {
    if (topk && !nll && !smp_) {
      const bool ok0 = head_all_rows_g6_local(M);
      if (ok0) {
        bool ok1 = false;
        {
          DevGuard g(peer_->dev_id_);
          g_pdl_rows = M;
          peer_->xsmc_ = xsmc_; peer_->wk_now_ = wk_now_; peer_->lo_now_ = false; peer_->in2_ = false;
          ok1 = peer_->head_all_rows_g6_local(M);
        }
        if (ok1) {
          tp2_copy_from_peer(tp_tv1_, peer_->top_val_, (size_t)M * 8 * 4);
          tp2_copy_from_peer(tp_ti1_, peer_->top_idx_, (size_t)M * 8 * 4);
          launch_tp2_merge_topk8(top_val_, top_idx_, tp_tv1_, tp_ti1_, top_val_, top_idx_, d_next8_, M, V_local_, st_);
          return;
        }
      }
    }
    for (int s = 0; s < M; s += HM_) head_slice(s, std::min(HM_, M - s), false, topk, nll);
    return;
  }
  if (topk && !nll && head_all_rows_g6_local(M)) return;
  const bool wide = xw_head_ && xsmc_ && !in2_ && !lo_now_ && xw_rows_ > HM_;
  if (!q35_prefill_v2() && !(wide && M <= xw_rows_)) {                 // as 0.1.7: more than xw_rows_ rows in 16-row launches
    for (int s = 0; s < M; s += HM_) head_slice(s, std::min(HM_, M - s), false, topk, nll);
    return;
  }
  for (int first = 0; first < M;) {
    const int rows = std::min(wide ? xw_rows_ : HM_, M - first);
    if (rows > HM_ && (size_t)head_.dev.n_workers * HM_ * sizeof(float) >= (size_t)rows * sizeof(long long)) {
      head_wide(rows, topk, nll, first, M > 64);
      first += rows;
    } else {
      const int small = std::min(HM_, rows);
      head_slice(first, small, false, topk, nll);
      first += small;
    }
  }
}
void Engine35::pass_body(int M, bool commit, int upto, int head_mode, bool topk, bool nll, bool advance) {
  g_pdl_rows = M; xsmc_ = xsm_ != 0; wk_now_ = wk_pass(M, commit, head_mode);
  pf2_live_ = l2pf2_mb_ > 0 && xsmc_ && M <= 16 && tp_size_ == 1; if (pf2_live_) cudaEventRecord(ev_g_, st_);   
  lo_now_ = tp_size_ == 1 && opt_lo_ && xsmc_ && M <= 8 && !opt_flow_ && !(opt_fin_ && M == 1) && !(chk_on_ && !chk_.empty());   
  const int pass_nc = run_nc_ >= 0 ? run_nc_ : (commit ? M : 0);
  const Q35Layer& L0 = L_[0];
  res_norm(nullptr, M, L0.ln1, L0.full ? L0.q.signs_in : L0.qkv.signs_in, L0.full ? nullptr : xn_);
  if (peer_) {
    DevGuard g(peer_->dev_id_);
    g_pdl_rows = M; peer_->xsmc_ = xsmc_; peer_->wk_now_ = wk_now_; peer_->lo_now_ = false; peer_->in2_ = false;
    const Q35Layer& P0 = peer_->L_[0];
    peer_->res_norm(nullptr, M, P0.ln1, P0.full ? P0.q.signs_in : P0.qkv.signs_in, P0.full ? nullptr : peer_->xn_);
  }
  if (!loop_.on) {
    for (int l = 0; l < upto; ++l) {
      layer(l, M, pass_nc);
      if (cap_ && cap_stage_ == 0) for (size_t k = 0; k < cap_layers_.size(); ++k) if (cap_layers_[k] == l)   
        cudaMemcpyAsync(cap_ + k * (size_t)Pmax_ * H_, h_, (size_t)M * H_ * 4, cudaMemcpyDeviceToDevice, st_);
    }
  } else {
    auto do_cap = [&](int l) {
      if (cap_ && cap_stage_ == 0) for (size_t k = 0; k < cap_layers_.size(); ++k) if (cap_layers_[k] == l)
        cudaMemcpyAsync(cap_ + k * (size_t)Pmax_ * H_, h_, (size_t)M * H_ * 4, cudaMemcpyDeviceToDevice, st_);
    };
    const int cs = loop_.core_start, ce = loop_.core_end, n_core = ce - cs;
    const int pre_end = std::min(upto, cs);
    for (int l = 0; l < pre_end; ++l) {
      layer(l, M, pass_nc);
      do_cap(l);
    }
    if (upto > cs) {
      const size_t hbytes = (size_t)M * H_ * 4;
      cudaMemcpyAsync(loop_.anchor, h_, hbytes, cudaMemcpyDeviceToDevice, st_);
      const int p0_end = std::min(upto, ce);
      for (int l = cs; l < p0_end; ++l) {
        if (l + 1 < ce) {
          layer_run(L_[l], l, M, pass_nc, nullptr, &L_[l + 1], true, !L_[l + 1].full);
        } else {
          layer_run(L_[l], l, M, pass_nc, nullptr, nullptr, false, false);
        }
      }
      if (upto >= ce) {
        cudaMemcpyAsync(loop_.m0, h_, hbytes, cudaMemcpyDeviceToDevice, st_);
        cudaMemcpyAsync(loop_.m_prev, h_, hbytes, cudaMemcpyDeviceToDevice, st_);
        cudaMemcpyAsync(loop_.m_penult, h_, hbytes, cudaMemcpyDeviceToDevice, st_);
        for (int e = 0; e < loop_.T - 1; ++e) {
          if (e >= 1) cudaMemcpyAsync(loop_.m_penult, loop_.m_prev, hbytes, cudaMemcpyDeviceToDevice, st_);
          launch_loop_workspace_entry(loop_.anchor, loop_.m_prev, loop_.ws, e, h_, loop_.ws_cat, loop_.ws_scale, loop_.ws_mid, M, st_);
          for (int i = 0; i < n_core; ++i) {
            const int lid = cs + i;
            Q35Layer& E = loop_L_[(size_t)e][(size_t)i];
            launch_loop_cross_mixer(h_, loop_.m_prev, loop_.mixers[(size_t)i], e, loop_.ws_cat, loop_.ws_mid, M, st_);
            norm_from_h(M, E.ln1, E.full ? E.q.signs_in : E.qkv.signs_in, xn_);
            layer_run(E, lid, M, pass_nc, &loop_.core_p[(size_t)e][(size_t)i], nullptr, false, false);
            if (e == loop_.T - 2) do_cap(lid);
          }
          if (e + 1 < loop_.T - 1) cudaMemcpyAsync(loop_.m_prev, h_, hbytes, cudaMemcpyDeviceToDevice, st_);
        }
        launch_loop_think_mask(d_toks_, wk_now_ ? d_wk_ : nullptr, M, pass_nc,
                               loop_.think_start_id, loop_.think_end_id,
                               loop_.d_think_state, loop_.d_row_think_mask, st_);
        if (loop_.cd_omega != 0.f) {
          const float* m_ref = loop_.cd_ref_first ? loop_.m0 : loop_.m_penult;
          const int32_t* rmask = loop_.cd_think_only ? loop_.d_row_think_mask : nullptr;
          launch_loop_cd_hidden(h_, m_ref, loop_.cd_omega, loop_.cd_rms_match, rmask, M, st_);
        }
        if (upto > ce) {
          const Q35Layer& Lce = L_[ce];
          const bool ce_has_lora = !loop_.coda_p.empty();
          norm_from_h(M, Lce.ln1, Lce.full ? Lce.q.signs_in : Lce.qkv.signs_in, (!Lce.full || ce_has_lora) ? xn_ : nullptr);
          for (int l = ce; l < upto; ++l) {
            const int cidx = l - ce;
            const LoopLayerPass* clp = (cidx >= 0 && cidx < (int)loop_.coda_p.size()) ? &loop_.coda_p[(size_t)cidx] : nullptr;
            const bool nx_has_lora = (cidx + 1 >= 0 && cidx + 1 < (int)loop_.coda_p.size());
            const Q35Layer* nx = (l + 1 < nlayers_) ? &L_[l + 1] : nullptr;
            const bool nx_xn = nx ? (!nx->full || nx_has_lora) : mtp_.on;
            layer_run(L_[l], l, M, pass_nc, clp, nx, true, nx_xn);
            do_cap(l);
          }
        }
      }
    }
  }
  g_pdl_rows = std::min(M, HM_);
  if (head_mode == HEAD_LAST) head_slice(M - 1, 1, advance, topk, nll);
  else if (head_mode == HEAD_ALL) head_all_rows(M, topk, nll);
  if (xsmc_ && mtp_.on && upto == nlayers_ && !ks(32)) { g_pdl_rows = M; launch_q35_xsm_xn(h_, S_, fnorm_, eps_, M, xn_, st_); }   
  if (pf2_live_) { cudaEventRecord(ev_pf_, st3_); cudaStreamWaitEvent(st_, ev_pf_, 0); pf2_live_ = false; }   
  lo_now_ = false;
  xsmc_ = false; wk_now_ = false; in2_ = false;
}
void Engine35::replay_body(int rows, bool keep) {
  g_pdl_rows = rows;
  auto replay_one = [&](Q35Layer& Y) {
    if (Y.full) return;
    if (keep) {
      Q35StateArgs SA{Y.tq, Y.tk, Y.tv, Y.tbeta, Y.tg, Y.S, rows, rows, core_, Y.pmix, Y.hist}; SA.tp = tp_size_;
      launch_q35_state(SA, st_); return; }
    Q35ConvArgs CA{Y.pmix, Y.conv, Y.hist, Y.pab, Y.A_log, Y.dt_bias, rows, rows, gq_, gk_, gv_, gbeta_, gg_}; CA.tp = tp_size_;
    launch_q35_conv(CA, st_);
    Q35StateArgs SA{gq_, gk_, gv_, gbeta_, gg_, Y.S, rows, rows, core_, Y.pmix, Y.hist}; SA.tp = tp_size_;
    launch_q35_state(SA, st_);
  };
  for (Q35Layer& Y : L_) replay_one(Y);
  for (auto& passL : loop_L_) for (Q35Layer& E : passL) replay_one(E);
  if (loop_.on && rows > 0) {
    launch_loop_think_commit(loop_.d_row_think_mask, rows - 1, loop_.d_think_state, st_);
  }
}
void Engine35::replay_commit(int rows) {
  const bool keep = last_keep_ != 0;                                    // the conv outputs of the last pass are in Y.tq.. (rows <= 16)
  if (keep && rows > HM_) throw std::runtime_error("replay_commit: kept conv outputs cover 16 rows");
  if (rows > Mmax_) throw std::runtime_error("replay_commit: rows out of range");
  auto body = [&] { replay_body(rows, keep); };
  if (peer_) {
    replay_fence(); body();
    { DevGuard g(peer_->dev_id_); peer_->last_keep_ = last_keep_; peer_->replay_commit(rows); }
    return;
  }
  if (!opt_replay_graph_ || tp_size_ > 1) { replay_fence(); body(); return; }
  const int rkey = rows + (keep ? 1000 : 0);
  auto it = rgraph_.find(rkey);                                         
  if (it == rgraph_.end()) {
    cudaGraph_t g; cudaGraphExec_t ge; cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal); body(); cudaStreamEndCapture(st_, &g);
    if (cudaGraphInstantiate(&ge, g, 0) != cudaSuccess) throw std::runtime_error("Engine35: replay graph instantiate failed");
    cudaGraphDestroy(g); it = rgraph_.emplace(rkey, ge).first;
  }
  if (opt_rp_async_) {                                                 
    if (opt_rp_defer_) { rp_launch(); cudaEventRecord(ev_v_, st_); rp_graph_ = it->second; rp_deferred_ = true; rp_pending_ = true; return; }   
    cudaEventRecord(ev_v_, st_); cudaStreamWaitEvent(st2_, ev_v_, 0); cudaGraphLaunch(it->second, st2_); cudaEventRecord(ev_rp_, st2_); rp_pending_ = true; return; }
  replay_fence(); cudaGraphLaunch(it->second, st_);
}
void Engine35::lfrow_table(const uint8_t* tab48) {
  uint8_t* stg = h_wk_ + 128 * (wk_slot_++ & 3); std::memset(stg, 0, 128); std::memcpy(stg, tab48, 48);
  cudaMemcpyAsync(d_wk_, stg, 128, cudaMemcpyHostToDevice, st_); wk_set_ = true;
  if (peer_) { DevGuard g(peer_->dev_id_); peer_->lfrow_table(tab48); }
}
void Engine35::wk_plain_table() {
  uint8_t t[48] = {}; for (int i = 0; i < 16; ++i) { t[i] = (uint8_t)i; t[16 + i] = (uint8_t)i; }
  lfrow_table(t);
}
void Engine35::lfrow_fill(int k, int M) { if (mtp_.on) launch_wk_fill(d_toks_, d_wk_, mtp_.lg_idx, k, M, st_); }
void Engine35::hcap_cfg(int* out16) const { std::memcpy(out16, h_pin_ + PIN_HB, 16 * 4); }
void Engine35::lfrow_promote(int src, int dst) {
  if (!d_wkcopy_) {                                                   
    std::vector<WkCopy> v;
    auto push_wk = [&](Q35Layer& Y) {
      if (!Y.full) {
        v.push_back({(unsigned long long)Y.pmix, conv_dim_ * 2, 0}); v.push_back({(unsigned long long)Y.pab, ab_dim_ * 4, 0});
        v.push_back({(unsigned long long)Y.tq, ngk_ * Q35_GD * 4, 0}); v.push_back({(unsigned long long)Y.tk, ngk_ * Q35_GD * 4, 0});
        v.push_back({(unsigned long long)Y.tv, z_dim_ * 4, 0}); v.push_back({(unsigned long long)Y.tbeta, ngv_ * 4, 0});
        v.push_back({(unsigned long long)Y.tg, ngv_ * 4, 0});
      } else if (Y.kps_bf16) {
        v.push_back({(unsigned long long)Y.kp, kvx_stride_, 4});
        v.push_back({(unsigned long long)Y.kps_bf16, 8, 4});
        v.push_back({(unsigned long long)Y.vp, kvx_stride_, 4});
        v.push_back({(unsigned long long)Y.vps_bf16, 8, 4});
#ifdef KVX_ROTG4
        if (Y.ksink && rotg4_sink_ > 0) {
          v.push_back({(unsigned long long)Y.ksink, rotg4_sink_cap_, 5});
          v.push_back({(unsigned long long)Y.vsink, rotg4_sink_cap_, 5});
        }
        if (Y.kring && rotg4_ring_cap_ > 0) {
          v.push_back({(unsigned long long)Y.kring, rotg4_ring_cap_, 6});
          v.push_back({(unsigned long long)Y.vring, rotg4_ring_cap_, 6});
        }
#endif
      } else if (Y.kp || Y.vp) {                                          
        if (Y.kp) { v.push_back({(unsigned long long)Y.kp, 32 * tbcap_kb_, 4}); v.push_back({(unsigned long long)Y.kps, 0, 3}); } else { v.push_back({(unsigned long long)Y.k8, 0, 2}); v.push_back({(unsigned long long)Y.ks, 0, 3}); }
        if (Y.vp) { v.push_back({(unsigned long long)Y.vp, 32 * tbcap_kb_, 4}); v.push_back({(unsigned long long)Y.vps, 0, 3}); } else { v.push_back({(unsigned long long)Y.v8, 0, 2}); v.push_back({(unsigned long long)Y.vs, 0, 3}); }
      } else if (Y.k8) { v.push_back({(unsigned long long)Y.k8, 0, 2}); v.push_back({(unsigned long long)Y.v8, 0, 2});
                         v.push_back({(unsigned long long)Y.ks, 0, 3}); v.push_back({(unsigned long long)Y.vs, 0, 3}); }
      else { v.push_back({(unsigned long long)Y.kc, 0, 1}); v.push_back({(unsigned long long)Y.vc, 0, 1}); }
    };
    for (Q35Layer& Y : L_) push_wk(Y);
    for (auto& passL : loop_L_) for (Q35Layer& E : passL) push_wk(E);
    v.push_back({(unsigned long long)xn_, H_ * 2, 0}); v.push_back({(unsigned long long)d_next8_, 4, 0}); v.push_back({(unsigned long long)d_toks_, 4, 0});
    if (loop_.on && loop_.d_row_think_mask) v.push_back({(unsigned long long)loop_.d_row_think_mask, 4, 0});
    for (size_t k = 0; cap_ && k < cap_layers_.size(); ++k)            
      v.push_back({(unsigned long long)(cap_ + k * (size_t)Pmax_ * H_), H_ * 4, 0});
    { DevMemScope dm_scope(this); d_wkcopy_ = dz35<WkCopy>(v.size() * sizeof(WkCopy)); }
    cudaMemcpy(d_wkcopy_, v.data(), v.size() * sizeof(WkCopy), cudaMemcpyHostToDevice); n_wkcopy_ = (int)v.size();
  }
  launch_wk_promote(d_wkcopy_, n_wkcopy_, src, dst, pos_, max_ctx_, st_, kvh_);
  if (peer_) { DevGuard g(peer_->dev_id_); peer_->pos_ = pos_; peer_->lfrow_promote(src, dst); }
}
void Engine35::mtp_log_reset() { if (mtp_.on) cudaMemsetAsync(mtp_.lg_cnt, 0, 4, st_); }
int Engine35::mtp_log_read(int32_t* ids, float* vals, int max_steps) {
  if (!mtp_.on) return 0;
  cudaStreamSynchronize(st_); int n = 0; cudaMemcpy(&n, mtp_.lg_cnt, 4, cudaMemcpyDeviceToHost); n = std::min(std::min(n, 16), max_steps);
  if (n > 0) { cudaMemcpy(ids, mtp_.lg_idx, (size_t)n * 32, cudaMemcpyDeviceToHost); cudaMemcpy(vals, mtp_.lg_val, (size_t)n * 32, cudaMemcpyDeviceToHost); }
  return n;
}
void Engine35::set_opt(int key, int value) {
  if (kv_fp16_ && key == 9 && value == 0) throw std::runtime_error("FP16 KV requires ATX attention");
  rp_launch(); cudaStreamSynchronize(st2_); replay_fence();           
  if (tp_size_ > 1 && (key == 7 || key == 14 || key == 15 || key == 26 || key == 28)) value = 0;
  auto fwd_peer = [&]() {
    if (peer_ && key != 20 && key != 23 && key != 24 && key != 30) {
      DevGuard g(peer_->dev_id_);
      peer_->set_opt(key, value);
    }
  };
  if (key == 15) { opt_rp_async_ = value; fwd_peer(); return; }
  if (key == 26) { opt_rp_defer_ = value; fwd_peer(); return; }                   
  if ((key == 25 || key == 27) && value && !gpu_sm90_features()) value = 0;   // bulk L2 prefetch: sm_90+ code only
  if (key == 27) { if (value != (int)l2pf2_mb_) drop_pass_graphs(); l2pf2_mb_ = value; fwd_peer(); return; }   
  if (key == 28) { if (value != opt_lo_) drop_pass_graphs(); opt_lo_ = value; fwd_peer(); return; }   
  if (key == 1) opt_replay_graph_ = value; else if (key == 2) opt_single_commit_ = value; else if (key == 3) opt_catchup_nosync_ = value;
  else if (key == 4) opt_mtp_log_ = value;
  else if (key == 6) opt_lfrow_ = value;
  else if (key == 8) { if (value != fa_) {                         
                         ms_drop_graphs();
                         for (auto& kv : pgraph_) cudaGraphExecDestroy(kv.second);
                         pgraph_.clear(); if (gexec_) { cudaGraphExecDestroy(gexec_); gexec_ = nullptr; } if (gexec_alt_) { cudaGraphExecDestroy(gexec_alt_); gexec_alt_ = nullptr; }
                         for (auto& kv : mtp_.graphs) cudaGraphExecDestroy(kv.second); mtp_.graphs.clear(); }
                       fa_ = value; }
  else if (key == 9) { if (value != atx_) { std::swap(gexec_, gexec_alt_); ms_drop_graphs(); }   
                       atx_ = value; }
  else if (key == 14) { if (loop_.on) value = 0;
                        if (value != opt_flow_) {                  
                          ms_drop_graphs();
                          for (auto& kv : pgraph_) cudaGraphExecDestroy(kv.second);
                          pgraph_.clear(); if (gexec_) { cudaGraphExecDestroy(gexec_); gexec_ = nullptr; } if (gexec_alt_) { cudaGraphExecDestroy(gexec_alt_); gexec_alt_ = nullptr; } }
                        opt_flow_ = value; flow_prepare(); }
  else if (key == 7) { if (loop_.on) value = 0;
                       if (value != opt_fin_) {                     
                         ms_drop_graphs();
                         for (auto& kv : pgraph_) cudaGraphExecDestroy(kv.second);
                         pgraph_.clear(); if (gexec_) { cudaGraphExecDestroy(gexec_); gexec_ = nullptr; } if (gexec_alt_) { cudaGraphExecDestroy(gexec_alt_); gexec_alt_ = nullptr; } }
                       opt_fin_ = value; }
  else if (key == 5) { if (value != opt_kconv_) ms_drop_graphs();
                       if (value != opt_kconv_ && gexec_) { cudaGraphExecDestroy(gexec_); gexec_ = nullptr; }
                       if (value != opt_kconv_ && gexec_alt_) { cudaGraphExecDestroy(gexec_alt_); gexec_alt_ = nullptr; }   
                       opt_kconv_ = value; }
  else if (key == 25) { if (value != l2pf_) drop_pass_graphs(); l2pf_ = value; }   
  else if (key == 24) { if (value && !bdr_.on) throw std::runtime_error("set_opt 24: HCAP needs the Bdraft 2 drafter");
                       if (value != bdr_.hb_on) drop_pass_graphs(); bdr_.hb_on = value; }   
  else if (key == 23) { if (value && !bdr_.nsub) throw std::runtime_error("set_opt 23: no drafter sub-head (YSKN_BDR_SUB)");
                       if (value != bdr_.sub_on) drop_pass_graphs(); bdr_.sub_on = value; }   
  else if (key == 30) { if (value && !bdr_.sk_a) throw std::runtime_error("set_opt 30: no SHEAD head (YSKN_BDR_SHEAD)");   
                       if (value && (value < 16 || value > BDR_SHEAD_CAP || value % 8)) throw std::runtime_error("set_opt 30: M must be 0 or 16..2048, a multiple of 8");
                       if (value != bdr_.sk_m) drop_pass_graphs(); bdr_.sk_m = value; }
  else if (key == 22) { if (value != atx_vsp_) drop_pass_graphs(); atx_vsp_ = value; }   
  else if (key == 21) { if (value != kz_) drop_pass_graphs(); kz_ = value; apply_kz(); }   
  else if (key == 29) { if (value < 0 || value > 1000) throw std::runtime_error("set_opt 29: min-p x 1000 must be 0..1000");   
                       smp_p_.min_p = value / 1000.0; cudaStreamSynchronize(st_); cudaMemcpy(d_smp_, &smp_p_, sizeof(Q35SmpParams), cudaMemcpyHostToDevice); }
  else if (key == 31) { const int r = (value && xw_arch_) ? 64 : 16; if (r != xw_rows_) drop_pass_graphs(); xw_rows_ = r; }   // exact-sum wide passes
  else if (key == 32) { if (value != xw_v32_) drop_pass_graphs(); xw_v32_ = value ? 1 : 0; }
  else if (key == 33) { if (value != xw_v64_) drop_pass_graphs(); xw_v64_ = value ? 1 : 0; }
  else if (key == 34) { const int w = std::max(1, std::min(8, value)); if (w != xw_wpc_) drop_pass_graphs(); xw_wpc_ = w; }
  else if (key == 35) { const int w = std::max(0, std::min(64, value)); if (w != xw_nws_) drop_pass_graphs(); xw_nws_ = w; }
  else if (key == 37) { const int g = std::max(0, value); if (g != xw_gamma_) drop_pass_graphs(); xw_gamma_ = g; }
  else if (key == 36) { if ((value != 0) != (xw_head_ != 0)) drop_pass_graphs(); xw_head_ = value != 0; }
  else if (key == 38) { if (value < 0 || value > 7) throw std::runtime_error("set_opt 38: widths of copy passes must be 0..7 (bit 0 = 32 rows, 1 = 48, 2 = 64)");
                        set_wide_mask(value); }
  else if (key >= 39 && key <= 42) { if (value < 0 || value > 10000000) throw std::runtime_error("set_opt 39..42: the time of a copy cycle must be 0..10,000,000 us");
                        wide_t_us_[key - 39] = value; }
  else if (key == 20) bdr_.cpl_pm = value;                            
  else if (key == 16) {                                                
    if (value != 2 && value != 3) throw std::runtime_error("set_opt: SMP version must be 2 or 3");
    smp_p_.version = value; cudaStreamSynchronize(st_); cudaMemcpy(d_smp_, &smp_p_, sizeof(Q35SmpParams), cudaMemcpyHostToDevice); }
  else if (key >= 10 && key <= 13) {                                  
    if (key == 10) { const int on = value > 0 ? 1 : 0;
                     if (on != smp_) { if (gexec_) { cudaGraphExecDestroy(gexec_); gexec_ = nullptr; } if (gexec_alt_) { cudaGraphExecDestroy(gexec_alt_); gexec_alt_ = nullptr; } }
                     smp_ = on; if (on) smp_p_.temp = value / 1000.0; }
    else if (key == 11) { if (value <= 0 || value > 1000) throw std::runtime_error("set_opt: top-p x 1000 must be 1..1000"); smp_p_.top_p = value / 1000.0; }
    else if (key == 12) { if (value < 1 || value > Q35_SMP_K) throw std::runtime_error("set_opt: top-k must be 1..20"); smp_p_.top_k = value; }
    else smp_p_.seed = (unsigned long long)(unsigned)value;
    cudaStreamSynchronize(st_); cudaMemcpy(d_smp_, &smp_p_, sizeof(Q35SmpParams), cudaMemcpyHostToDevice);
  }
  else if (key == 45) { if (value < 0 || value > 3) throw std::runtime_error("set_opt 45: capture stage must be 0..3");
  else if (value != cap_stage_) drop_pass_graphs(); cap_stage_ = value; }
  else if (key == 44) { const int n = std::max(0, std::min(HM_, value)); if (n != decl_nc_) drop_pass_graphs(); decl_nc_ = n; }
  else if (key == 46) { if (value < -1000 || value > 1000) throw std::runtime_error("set_opt 46: loop_cd_omega x 1000 must be -1000..1000");
                        const float om = loop_.zero_mode ? 0.f : (value / 1000.0f);
                        if (om != loop_.cd_omega) drop_pass_graphs(); loop_.cd_omega = om; }
  else if (key == 47) { const int on = value ? 1 : 0; if (on != loop_.cd_think_only) drop_pass_graphs(); loop_.cd_think_only = on; }
  else throw std::runtime_error("set_opt: unknown key " + std::to_string(key));
  fwd_peer();
}

// ---- multi-stream pass (experimental) ---------------------------------------------------------------------------------------
// Rows of several streams ride in one pass of this engine.  A stream slot is a light slot (only the state containers of a stream)
// or, for tests, an engine that shares the weights.  A stream has one or more rows next to each other in the pass: its last token
// (certain) and, after it, draft tokens.  The first row is committed inside the pass.  The caller then says how many drafts the pass
// confirmed (ms_commit); those rows go into the stream's recurrent state at the start of the next pass (or in ms_flush), in the
// order a replay would apply them.  The kernels that carry state (the recurrent state and its history, the KV containers) get the
// buffers of the row's stream from tables; everything else is the ordinary pass with M rows.  A pass has at most 16 rows (MS_ROWS):
// the 16-row kernels and the kept conv outputs; wider passes take other kernels that know nothing of streams.
static uint64_t fnv_words(uint64_t h, const std::vector<uint8_t>& b);
// the graphs of the multi-stream pass and of its drafter (they hold the addresses and the settings they were captured with)
void Engine35::ms_drop_graphs() {
  for (auto& kv : ms_graph_) cudaGraphExecDestroy(kv.second);
  ms_graph_.clear();
  for (auto& kv : ms_dgraph_) cudaGraphExecDestroy(kv.second);
  ms_dgraph_.clear();
  for (auto& kv : ms_cgraph_) cudaGraphExecDestroy(kv.second);
  ms_cgraph_.clear();
}
// the attention post (rope, the KV store of each row into its stream's containers, the KV encode) and the attention of a pass
void Engine35::ms_attn_post(Q35Layer& Y, const Q35AttnPostArgs& X) {
  const MsTab& T = ms_tab_[(size_t)(&Y - L_.data())];
  Q35AttnPostMs XM; XM.ms = ms_rows();
  XM.k8 = T.k8; XM.ks = T.ks; XM.v8 = T.v8; XM.vs = T.vs;
  XM.kp = T.kp; XM.kps = T.kps; XM.vp = T.vp; XM.vps = T.vps;
  XM.kps_bf16 = T.kps_bf16; XM.vps_bf16 = T.vps_bf16;
  XM.ksink = T.ksink; XM.vsink = T.vsink; XM.kring = T.kring; XM.vring = T.vring;
  launch_q35_attn_post_ms(X, XM, st_);
}
void Engine35::ms_attention(Q35Layer& Y, const Q35AttnArgs& AT, int cap_ord, bool kz) {
  (void)cap_ord;
  if (kz || !atx_) throw std::runtime_error("multi-stream pass: needs RotG4 KV with ATX attention");
  const MsTab& T = ms_tab_[(size_t)(&Y - L_.data())];
  Q35AtxKvxArgs U{AT, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, kvx_stride_,
                  nullptr, nullptr, rotg4_sink_, rotg4_sink_cap_,
                  nullptr, nullptr, rotg4_ring_cap_, rotg4_ring_cap_ ? (rotg4_ring_cap_ - 1) : 0, rotg4_local_shift_};
  Q35RotG4Ms X; X.ms = ms_rows();
  X.kp = T.kp; X.vp = T.vp; X.kps_bf16 = T.kps_bf16; X.vps_bf16 = T.vps_bf16;
  X.ksink = T.ksink; X.vsink = T.vsink; X.kring = T.kring; X.vring = T.vring;
  launch_q35_atx_rotg4_ms(U, X, st_);
}
void Engine35::ms_bind(Engine35* const* eng, int n, int n_light) {
  if (tp_size_ > 1) throw std::runtime_error("ms_bind: multi-stream batching is not supported with TP=2");
  if (n < 0 || n_light < 0 || n + n_light < 1 || n + n_light > 64) throw std::runtime_error("ms_bind: 1..64 streams");
  if (n > 0 && !eng) throw std::runtime_error("ms_bind: no engine list");
  { std::string why; if (ms_unsupported(&why)) throw std::runtime_error("ms_bind: " + why); }
  for (int i = 0; i < n; ++i) { Engine35* e = eng[i];
    if (!e || e->shared_weights_ != shared_weights_ || e->max_ctx_ != max_ctx_ || e->nlayers_ != nlayers_ || e->tbcap_ != tbcap_ || e->tbcap_kb_ != tbcap_kb_ ||
        e->visual_on_ || e->mtp_.on || e->kv8_ != kv8_ || e->kv_fp16_ != kv_fp16_ || e->suppress_on_ != suppress_on_ || e->yarn2_ != yarn2_)
      throw std::runtime_error("ms_bind: every stream must be an engine of the same model file, context size and settings in this process");
    for (int j = 0; j < i; ++j) if (eng[j] == e) throw std::runtime_error("ms_bind: an engine is listed twice");
    if (e == this) throw std::runtime_error("ms_bind: the carrier cannot be one of its own streams");
    for (int l = 0; l < nlayers_; ++l) { const Q35Layer& A = L_[l]; const Q35Layer& B = e->L_[l];
      if (A.full != B.full || !A.kp != !B.kp || !A.vp != !B.vp || !A.kps_bf16 != !B.kps_bf16 || !A.vps_bf16 != !B.vps_bf16)
        throw std::runtime_error("ms_bind: the layer containers differ"); }
  }
  if (ms_ns_ > 0) ms_flush();                                              // rows the old streams accepted go into their states first
  rp_launch(); cudaStreamSynchronize(st2_); replay_fence(); cudaStreamSynchronize(st_);
  for (int i = 0; i < n; ++i) { Engine35* e = eng[i]; e->rp_launch(); cudaStreamSynchronize(e->st2_); e->replay_fence(); cudaStreamSynchronize(e->st_); }
  DevMemScope dm_scope(this);
  // From here the binding is made again.  Until it is complete there is none: an error below leaves the engine without a binding
  // (the light slots keep their states), and the next ms_bind makes what is missing.  A step below takes its buffers only when it has
  // made all of them (MsNew).
  ms_ns_ = 0; ms_eng_.clear(); ms_open_ = false; ms_dtoks_ = false; ms_ctx_pending_ = false; ms_dlay_.clear();
  live_drop();                                                             // a new binding: no read continues what this engine held
  const size_t light0 = ms_light_.size(), ring0 = ms_dring_.size();        // slots made before this call keep their states
  try {
  if (!ms_rows_) {                                                         // per-row tables, staging, the two sets of kept conv outputs
    MsNew A;
    int32_t* const hgrp = A.h<int32_t>((size_t)3 * HM_ * 4);
    Q35SmpParams* const hprm = A.h<Q35SmpParams>((size_t)HM_ * sizeof(Q35SmpParams));
    int* const rows = A.d<int>((size_t)6 * HM_ * 4); int* const grp = A.d<int>((size_t)3 * HM_ * 4);
    Q35SmpParams* const prm = A.d<Q35SmpParams>((size_t)HM_ * sizeof(Q35SmpParams));
    std::vector<MsKeep> keep[2];
    for (int p = 0; p < 2; ++p) {
      keep[p].assign((size_t)nlayers_, MsKeep{});
      for (int l = 0; l < nlayers_; ++l) if (!L_[l].full) { MsKeep& K = keep[p][(size_t)l];
        K.tq = A.d<float>((size_t)HM_ * Q35_GK * Q35_GD * 4); K.tk = A.d<float>((size_t)HM_ * Q35_GK * Q35_GD * 4);
        K.tv = A.d<float>((size_t)HM_ * Q35_Z * 4); K.tbeta = A.d<float>((size_t)HM_ * Q35_GV * 4); K.tg = A.d<float>((size_t)HM_ * Q35_GV * 4); } }
    ms_keep_[0].swap(keep[0]); ms_keep_[1].swap(keep[1]); A.taken = true;
    ms_hgrp_ = hgrp; ms_hprm_ = hprm; ms_grp_ = grp; ms_prm_ = prm;
    ms_rows_ = rows; ms_pos_ = rows; ms_slot_ = rows + HM_; ms_tl_ = rows + 2 * HM_; ms_len_ = rows + 3 * HM_; ms_pend0_ = rows + 4 * HM_; ms_pendn_ = rows + 5 * HM_;
  }
  const size_t rotg4_sink_elems = (rotg4_sink_ > 0) ? ((size_t)Q35_KVH * rotg4_sink_cap_ * Q35_HD) : 0;
  const size_t rotg4_ring_elems = (rotg4_ring_cap_ > 0) ? ((size_t)Q35_KVH * rotg4_ring_cap_ * Q35_HD) : 0;
  int n_full_ms = 0;
  for (int l = 0; l < nlayers_; ++l) if (L_[l].full) ++n_full_ms;
  while ((int)ms_light_.size() < n_light) {                                // light slots: the containers an engine holds for its own stream
    MsNew A; MsLight X; X.L.assign((size_t)nlayers_, MsLay{}); X.smp = MsSmp{smp_, smp_p_};
    const size_t rows = (size_t)Q35_KVH * max_ctx_;
    if (n_full_ms > 0) {
      if (rotg4_sink_elems > 0) X.sink_pool = A.d<uint16_t>((size_t)n_full_ms * 2 * rotg4_sink_elems * 2);
      if (rotg4_ring_elems > 0) X.ring_pool = A.d<uint16_t>((size_t)n_full_ms * 2 * rotg4_ring_elems * 2);
    }
    int fi = 0;
    for (int l = 0; l < nlayers_; ++l) { const Q35Layer& Y = L_[l]; MsLay& Z = X.L[(size_t)l];
      if (!Y.full) { Z.S = A.d<float>((size_t)Q35_GV * Q35_GD * Q35_GD * 4); Z.hist = A.d<uint16_t>((size_t)3 * Q35_CONV * 2); continue; }
      Z.kp = A.d<uint8_t>(rows * (size_t)kvx_stride_);
      Z.vp = A.d<uint8_t>(rows * (size_t)kvx_stride_);
      Z.kps_bf16 = A.d<uint16_t>(rows * 8);
      Z.vps_bf16 = A.d<uint16_t>(rows * 8);
      if (X.sink_pool && rotg4_sink_elems > 0) {
        Z.ksink = X.sink_pool + (size_t)(2 * fi + 0) * rotg4_sink_elems;
        Z.vsink = X.sink_pool + (size_t)(2 * fi + 1) * rotg4_sink_elems;
      }
      if (X.ring_pool && rotg4_ring_elems > 0) {
        Z.kring = X.ring_pool + (size_t)(2 * fi + 0) * rotg4_ring_elems;
        Z.vring = X.ring_pool + (size_t)(2 * fi + 1) * rotg4_ring_elems;
      }
      ++fi;
    }
    ms_light_.push_back(std::move(X)); A.taken = true;
  }
  const int nt = n + n_light;
  if (nt > ms_cap_) {                                                    // new tables: the pass graphs hold the old addresses
    ms_drop_graphs();
    MsNew A;
    const int cap = std::max(nt, 16); const size_t b = (size_t)cap * sizeof(void*);
    std::vector<MsTab> tab((size_t)nlayers_, MsTab{});
    for (int l = 0; l < nlayers_; ++l) { MsTab& T = tab[(size_t)l]; const Q35Layer& Y = L_[l];
      if (!Y.full) { T.S = A.d<float*>(b); T.hist = A.d<uint16_t*>(b); continue; }
      T.kp = A.d<uint8_t*>(b); T.vp = A.d<uint8_t*>(b);
      T.kps_bf16 = A.d<uint16_t*>(b); T.vps_bf16 = A.d<uint16_t*>(b);
      if (rotg4_sink_elems > 0) { T.ksink = A.d<uint16_t*>(b); T.vsink = A.d<uint16_t*>(b); }
      if (rotg4_ring_elems > 0) { T.kring = A.d<uint16_t*>(b); T.vring = A.d<uint16_t*>(b); }
    }
    std::vector<const uint16_t*> mx; std::vector<uint16_t**> ht;         // per recurrent layer: the mixed rows of a pass, the history table
    for (int l = 0; l < nlayers_; ++l) if (!L_[l].full) { mx.push_back(L_[l].pmix); ht.push_back(tab[(size_t)l].hist); }
    const uint16_t** const mixed = ms_mixed_tab_ ? ms_mixed_tab_ : A.d<const uint16_t*>(mx.size() * sizeof(void*));
    uint16_t*** const hist = ms_hist_tab_ ? ms_hist_tab_ : A.d<uint16_t**>(ht.size() * sizeof(void*));
    if (cudaMemcpy(mixed, mx.data(), mx.size() * sizeof(void*), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(hist, ht.data(), ht.size() * sizeof(void*), cudaMemcpyHostToDevice) != cudaSuccess) throw std::runtime_error("ms_bind: table upload failed");
    A.taken = true;
    for (MsTab& T : ms_tab_)                                             // the old tables: no graph holds them any more
      for (void* p : {(void*)T.S, (void*)T.hist, (void*)T.k8, (void*)T.ks, (void*)T.v8, (void*)T.vs, (void*)T.kp, (void*)T.kps, (void*)T.vp, (void*)T.vps,
                      (void*)T.kps_bf16, (void*)T.vps_bf16, (void*)T.ksink, (void*)T.vsink, (void*)T.kring, (void*)T.vring})
        if (p) cudaFree(p);
    ms_tab_.swap(tab); ms_ngdn_ = (int)mx.size(); ms_mixed_tab_ = mixed; ms_hist_tab_ = hist; ms_cap_ = cap;
  }
  auto lay = [&](int i, int l) -> MsLay {
    if (i >= n) return ms_light_[(size_t)(i - n)].L[(size_t)l];
    const Q35Layer& Y = eng[i]->L_[l]; MsLay Z;
    Z.S = Y.S; Z.hist = Y.hist; Z.kp = Y.kp; Z.vp = Y.vp;
    Z.kps_bf16 = Y.kps_bf16; Z.vps_bf16 = Y.vps_bf16;
    Z.ksink = Y.ksink; Z.vsink = Y.vsink; Z.kring = Y.kring; Z.vring = Y.vring;
    return Z; };
  std::vector<void*> v((size_t)nt);
  auto put = [&](void* dst) { if (cudaMemcpy(dst, v.data(), (size_t)nt * sizeof(void*), cudaMemcpyHostToDevice) != cudaSuccess) throw std::runtime_error("ms_bind: table upload failed"); };
  for (int l = 0; l < nlayers_; ++l) { MsTab& T = ms_tab_[l];
    if (T.S)        { for (int i = 0; i < nt; ++i) v[(size_t)i] = lay(i, l).S;        put(T.S); }
    if (T.hist)     { for (int i = 0; i < nt; ++i) v[(size_t)i] = lay(i, l).hist;     put(T.hist); }
    if (T.kp)       { for (int i = 0; i < nt; ++i) v[(size_t)i] = lay(i, l).kp;       put(T.kp); }
    if (T.vp)       { for (int i = 0; i < nt; ++i) v[(size_t)i] = lay(i, l).vp;       put(T.vp); }
    if (T.kps_bf16) { for (int i = 0; i < nt; ++i) v[(size_t)i] = lay(i, l).kps_bf16; put(T.kps_bf16); }
    if (T.vps_bf16) { for (int i = 0; i < nt; ++i) v[(size_t)i] = lay(i, l).vps_bf16; put(T.vps_bf16); }
    if (T.ksink)    { for (int i = 0; i < nt; ++i) v[(size_t)i] = lay(i, l).ksink;    put(T.ksink); }
    if (T.vsink)    { for (int i = 0; i < nt; ++i) v[(size_t)i] = lay(i, l).vsink;    put(T.vsink); }
    if (T.kring)    { for (int i = 0; i < nt; ++i) v[(size_t)i] = lay(i, l).kring;    put(T.kring); }
    if (T.vring)    { for (int i = 0; i < nt; ++i) v[(size_t)i] = lay(i, l).vring;    put(T.vring); }
  }
  msd_ok_ = false;
  if (bdr_.on) {                                                         // the drafter: its rings per stream slot
    const size_t RB = (size_t)8 * 2048 * 128 * 2;                        // one ring: 8 heads x 2048 positions x 128 values of 16 bit
    while ((int)ms_dring_.size() < n_light) {
      MsNew A; MsRing X; for (int i = 0; i < 5; ++i) { X.rk[i] = A.d<uint16_t>(RB); X.rv[i] = A.d<uint16_t>(RB); }
      ms_dring_.push_back(X); A.taken = true; }
    if (!msd_tab_) {
      MsNew A; int* const tab = A.d<int>((size_t)MSD_N * 4); unsigned long long* const seed = A.d<unsigned long long>((size_t)16 * 8);
      int32_t* const h = A.h<int32_t>((size_t)MSD_N * 4); unsigned long long* const hs = A.h<unsigned long long>((size_t)16 * 8);
      A.taken = true; msd_tab_ = tab; msd_seed_ = seed; msd_h_ = h; msd_hseed_ = hs; }
    if (nt > msd_cap_) {
      ms_drop_graphs();
      MsNew A; const int cap = std::max(nt, 16); uint16_t** rk[5]; uint16_t** rv[5];
      for (int i = 0; i < 5; ++i) { rk[i] = A.d<uint16_t*>((size_t)cap * sizeof(void*)); rv[i] = A.d<uint16_t*>((size_t)cap * sizeof(void*)); }
      A.taken = true;
      for (int i = 0; i < 5; ++i) { if (msd_rk_[i]) cudaFree(msd_rk_[i]); if (msd_rv_[i]) cudaFree(msd_rv_[i]); msd_rk_[i] = rk[i]; msd_rv_[i] = rv[i]; }
      msd_cap_ = cap; }
    bool all = true; for (int i = 0; i < n; ++i) all = all && eng[i]->bdr_.on;
    if (all) {
      for (int i = 0; i < 5; ++i) {
        for (int s = 0; s < nt; ++s) v[(size_t)s] = s < n ? (void*)eng[s]->bdr_.rk[i] : (void*)ms_dring_[(size_t)(s - n)].rk[i];
        put(msd_rk_[i]);
        for (int s = 0; s < nt; ++s) v[(size_t)s] = s < n ? (void*)eng[s]->bdr_.rv[i] : (void*)ms_dring_[(size_t)(s - n)].rv[i];
        put(msd_rv_[i]); }
      msd_ok_ = true; }
  }
  const cudaError_t e = cudaGetLastError(); if (e != cudaSuccess) throw std::runtime_error(std::string("ms_bind: ") + cudaGetErrorString(e));
  ms_last_acc_.assign((size_t)nt, 0);
  ms_eng_.assign(eng, eng + n); ms_esmp_.assign((size_t)n, MsSmp{smp_, smp_p_});   // engine slots: this engine's sampling (light slots keep theirs)
  ms_pend_.assign((size_t)nt, MsPend{}); ms_last_r0_.assign((size_t)nt, -1); ms_last_len_.assign((size_t)nt, 0); ms_last_toks_.clear(); ms_last_am_.clear();
  ms_ns_ = nt;
  } catch (...) {
    // out of memory (device or pinned host memory).  The slots this call made hold no stream yet and no table or graph uses them (there
    // is no binding): give their memory back, so that a smaller binding fits.  The runtime keeps the error as the last error of this
    // thread, and the next call that reads it (a pass, the next ms_bind) would fail on it: clear it (errors that stick stay anyway).
    for (size_t i = light0; i < ms_light_.size(); ++i) {
      if (ms_light_[i].sink_pool) cudaFree(ms_light_[i].sink_pool);
      if (ms_light_[i].ring_pool) cudaFree(ms_light_[i].ring_pool);
      for (MsLay& Z : ms_light_[i].L)
        for (void* p : {(void*)Z.S, (void*)Z.hist, (void*)Z.kp, (void*)Z.kps, (void*)Z.vp, (void*)Z.vps,
                        (void*)Z.kps_bf16, (void*)Z.vps_bf16, (void*)Z.k8, (void*)Z.ks, (void*)Z.v8, (void*)Z.vs})
          if (p) cudaFree(p);
    }
    if (ms_light_.size() > light0) ms_light_.resize(light0);
    for (size_t i = ring0; i < ms_dring_.size(); ++i)
      for (int k = 0; k < 5; ++k) { if (ms_dring_[i].rk[k]) cudaFree(ms_dring_[i].rk[k]); if (ms_dring_[i].rv[k]) cudaFree(ms_dring_[i].rv[k]); }
    if (ms_dring_.size() > ring0) ms_dring_.resize(ring0);
    if (cudaPeekAtLastError() == cudaErrorMemoryAllocation) cudaGetLastError();
    throw;
  }
}
// copy the state of an engine (its recurrent states, histories and the KV rows below its position) into a light slot
void Engine35::ms_load(int slot, Engine35* src) {
  const int ne = (int)ms_eng_.size();
  if (slot < ne || slot >= ms_ns_) throw std::runtime_error("ms_load: not a light stream slot of the current binding");
  if (!src || src->shared_weights_ != shared_weights_ || src->max_ctx_ != max_ctx_ || src->nlayers_ != nlayers_ || src->tbcap_ != tbcap_ ||
      src->tbcap_kb_ != tbcap_kb_ || src->kv8_ != kv8_ || src->kv_fp16_ != kv_fp16_ || src->suppress_on_ != suppress_on_ || src->yarn2_ != yarn2_)
    throw std::runtime_error("ms_load: the source must be an engine of the same model file, context size and settings in this process");
  // the streams of a pass share this engine's position table (rope_): a source that reads image input has other positions
  if (src->visual_on_) throw std::runtime_error("ms_load: the source engine has image input on (a multi-stream pass takes text only)");
  if (src->mtp_.on) throw std::runtime_error("ms_load: the source engine has the built-in draft head loaded");
  if (src->last_M_ != 0) throw std::runtime_error("ms_load: the source engine has a verify pass that is not committed");
  for (int i = 0; i < ne; ++i) if (ms_eng_[(size_t)i] == src && ms_pend_[(size_t)i].n > 0) ms_settle(std::vector<int>(1, i));   // a bound stream: its accepted rows first
  // drafts that ms_draft made for the next pass and that include this slot belong to the stream that leaves it: drop them, so that
  // ms_step without tokens cannot run the old stream's last token at the new stream's position
  if (ms_dtoks_ && std::find(ms_dlay_.begin(), ms_dlay_.end(), slot) != ms_dlay_.end()) { cudaStreamSynchronize(st_); ms_dtoks_ = false; ms_dlay_.clear(); }
  src->rp_launch(); cudaStreamSynchronize(src->st2_); src->replay_fence(); cudaStreamSynchronize(src->st_);
  replay_fence(); cudaStreamSynchronize(st_);
  MsLight& X = ms_light_[(size_t)(slot - ne)]; const size_t pos = (size_t)src->pos_;
  const size_t rotg4_sink_bytes = (rotg4_sink_ > 0) ? ((size_t)Q35_KVH * rotg4_sink_cap_ * Q35_HD * 2) : 0;
  const size_t rotg4_ring_bytes = (rotg4_ring_cap_ > 0) ? ((size_t)Q35_KVH * rotg4_ring_cap_ * Q35_HD * 2) : 0;
  auto cp = [&](void* d, const void* s, size_t bytes) { if (bytes) cudaMemcpyAsync(d, s, bytes, cudaMemcpyDeviceToDevice, st_); };
  for (int l = 0; l < nlayers_; ++l) { const Q35Layer& Y = src->L_[l]; MsLay& Z = X.L[(size_t)l];
    if (!Y.full) { cp(Z.S, Y.S, (size_t)Q35_GV * Q35_GD * Q35_GD * 4); cp(Z.hist, Y.hist, (size_t)3 * Q35_CONV * 2); continue; }
    if (!Y.kp != !Z.kp || !Y.vp != !Z.vp || !Y.kps_bf16 != !Z.kps_bf16 || !Y.vps_bf16 != !Z.vps_bf16)
      throw std::runtime_error("ms_load: the layer containers differ");
    for (int kh = 0; kh < Q35_KVH; ++kh) { const size_t r = (size_t)kh * max_ctx_;
      cp(Z.kp + r * (size_t)kvx_stride_, Y.kp + r * (size_t)kvx_stride_, pos * (size_t)kvx_stride_);
      cp(Z.kps_bf16 + r * 4, Y.kps_bf16 + r * 4, pos * 8);
      cp(Z.vp + r * (size_t)kvx_stride_, Y.vp + r * (size_t)kvx_stride_, pos * (size_t)kvx_stride_);
      cp(Z.vps_bf16 + r * 4, Y.vps_bf16 + r * 4, pos * 8);
    }
    if (rotg4_sink_bytes && Z.ksink && Y.ksink) { cp(Z.ksink, Y.ksink, rotg4_sink_bytes); cp(Z.vsink, Y.vsink, rotg4_sink_bytes); }
    if (rotg4_ring_bytes && Z.kring && Y.kring) { cp(Z.kring, Y.kring, rotg4_ring_bytes); cp(Z.vring, Y.vring, rotg4_ring_bytes); }
  }
  // what the drafter remembers of the stream.  A source without the drafter has no memory to give: the slot's is cleared (zeros), so
  // that the memory of the stream that used the slot before is never read.  The ids do not depend on it (a pass gives the same token
  // at every position whatever the drafts were); only how many drafts the first passes confirm does.
  if (bdr_.on && (size_t)(slot - ne) < ms_dring_.size()) {
    const size_t RB = (size_t)8 * 2048 * 128 * 2; MsRing& R = ms_dring_[(size_t)(slot - ne)];
    for (int i = 0; i < 5; ++i) {
      if (src->bdr_.on) { cp(R.rk[i], src->bdr_.rk[i], RB); cp(R.rv[i], src->bdr_.rv[i], RB); }
      else { cudaMemsetAsync(R.rk[i], 0, RB, st_); cudaMemsetAsync(R.rv[i], 0, RB, st_); } } }
  cudaStreamSynchronize(st_);
  const cudaError_t e = cudaGetLastError(); if (e != cudaSuccess) throw std::runtime_error(std::string("ms_load: ") + cudaGetErrorString(e));
  X.pos = (int)pos; ms_pend_[(size_t)slot] = MsPend{};
  X.smp = MsSmp{src->smp_, src->smp_p_};                                   // the stream goes on with the sampling it was read with
  if ((size_t)slot < ms_last_r0_.size()) { ms_last_r0_[(size_t)slot] = -1; ms_last_len_[(size_t)slot] = 0; }   // its rows of the last pass were the stream's before
  if ((size_t)slot < ms_last_acc_.size()) ms_last_acc_[(size_t)slot] = 0;
  // what ms_unload needs to know of the stream's start (see MsLight), then: the stream lives in the slot now, so no read continues
  // the source's live sequence (it would go on from a point the stream has left)
  X.out = false; X.ring = bdr_.on && src->bdr_.on; X.src_self = src == this; X.src_tick = sh_tick_; X.src_known = src->snap_live_ok();
  if (X.src_known) X.src_ids = src->snap_live(); else X.src_ids.clear();
  X.load_pos = (int)pos; X.tail.clear();
  // the stream's frontier: the token the source emitted last (known with its live sequence; else the first pass sets it)
  X.front = X.src_known ? src->snap_front() : -1; X.filled = true;
  live_drop(); if (src != this) src->live_drop();
}
// The inverse of ms_load: this engine takes the stream of a light slot, so that its own entries (yskn_spec_generate: a read of ids +
// more tokens, the frontier form) continue it, and ms_load can move it back.  What this engine had is overwritten: its recurrent states
// and histories, its KV rows below the slot's position, its drafter memory (cleared when the slot has none from its source) and its
// sampling (the slot's, as set_opt would set it); its own pending work goes first (a replay still running) or is dropped (a verify pass
// that is not committed).  Its saved states (prompt snapshots) are kept only when they were taken on the KV
// rows the slot copied from this engine: taken before the slot's ms_load from this engine (and not taken again since), at a position
// inside the tokens this engine held then.  The others are dropped (a later read cannot restore them: it restores another state or
// reads from the start, which is slower and may cut its passes elsewhere; see yskn_ms.h).  Last, the live sequence becomes ids:
// nothing after this point moves sh_epoch_.  ids is checked token by token: the tail against the rows the slot took in its passes,
// the head against the source's live sequence at the load.  When the source had none, the head cannot be checked: then the live
// sequence stays dropped and no saved state stays (the next read is from the start; the frontier form is refused).
void Engine35::ms_unload(int slot, const int32_t* ids, int n) {
  const int ne = (int)ms_eng_.size();
  if (ms_ns_ < 1) throw std::runtime_error("ms_unload: ms_bind first");
  if (slot < ne || slot >= ms_ns_) throw std::runtime_error("ms_unload: not a light stream slot of the current binding");
  MsLight& X = ms_light_[(size_t)(slot - ne)];
  if (X.out) throw std::runtime_error("ms_unload: the slot's stream was moved to this engine already (ms_load a stream into the slot first)");
  if (ms_open_) throw std::runtime_error("ms_unload: the last pass is not committed (call ms_commit first)");
  if (X.pos < 1) throw std::runtime_error("ms_unload: the slot holds no tokens");
  if (!ids || n != X.pos) throw std::runtime_error("ms_unload: ids must be the " + std::to_string(X.pos) + " tokens the slot holds (n = its position)");
  if (X.load_pos < 0 || X.load_pos + (int)X.tail.size() != X.pos) throw std::runtime_error("ms_unload: the slot's token record does not match its position");
  if (X.src_known && ((int)X.src_ids.size() != X.load_pos || !std::equal(X.src_ids.begin(), X.src_ids.end(), ids)))
    throw std::runtime_error("ms_unload: ids do not start with the tokens the slot was loaded with");
  if (!std::equal(X.tail.begin(), X.tail.end(), ids + X.load_pos))
    throw std::runtime_error("ms_unload: ids do not end with the tokens of the slot's passes (ids must be the tokens the slot holds)");
  if (visual_on_) throw std::runtime_error("ms_unload: image input is on (this engine's positions are those of a request with images)");
  if (mtp_.on) throw std::runtime_error("ms_unload: the built-in draft head is loaded");
  for (int l = 0; l < nlayers_; ++l) { const Q35Layer& Y = L_[l]; const MsLay& Z = X.L[(size_t)l];
    if (Y.full && (!Y.kp != !Z.kp || !Y.vp != !Z.vp || !Y.kps_bf16 != !Z.kps_bf16 || !Y.vps_bf16 != !Z.vps_bf16))
      throw std::runtime_error("ms_unload: the layer containers differ"); }
  // a verify pass of this engine that is not committed is dropped (all it wrote is overwritten below, and its position is the slot's)
  // the slot's own pending work: its accepted rows into its states; drafts made for a pass with rows of the slot are dropped
  if (ms_ctx_pending_) { ms_ctx_push(ms_last_graph_); ms_ctx_pending_ = false; }
  if (ms_pend_[(size_t)slot].n > 0) ms_settle(std::vector<int>(1, slot));
  if (ms_dtoks_ && std::find(ms_dlay_.begin(), ms_dlay_.end(), slot) != ms_dlay_.end()) { cudaStreamSynchronize(st_); ms_dtoks_ = false; ms_dlay_.clear(); }
  rp_launch(); cudaStreamSynchronize(st2_); replay_fence(); cudaStreamSynchronize(st_);   // this engine's own replay must not land afterwards
  // From here this engine's KV rows change.  What a later read may continue is settled first, so that a failure below leaves no
  // live sequence and no saved state that the rows no longer match (the kept states lie on rows the copy rewrites with equal bytes).
  live_drop();
  for (SnapSlot& sl : sh_slots_) if (sl.pos > 0 && !(X.src_self && X.src_known && sl.born <= X.src_tick && sl.pos <= (int)X.src_ids.size())) sl.pos = -1;
  if (X.src_known) sh_seq_.assign(ids, ids + n); else sh_seq_.clear();   // (no saved state stays when the head is not known)
  sh_last_ = -1;
  const size_t pos = (size_t)X.pos;
  const size_t rotg4_sink_bytes = (rotg4_sink_ > 0) ? ((size_t)Q35_KVH * rotg4_sink_cap_ * Q35_HD * 2) : 0;
  const size_t rotg4_ring_bytes = (rotg4_ring_cap_ > 0) ? ((size_t)Q35_KVH * rotg4_ring_cap_ * Q35_HD * 2) : 0;
  auto cp = [&](void* d, const void* s, size_t bytes) { if (bytes) cudaMemcpyAsync(d, s, bytes, cudaMemcpyDeviceToDevice, st_); };
  for (int l = 0; l < nlayers_; ++l) { Q35Layer& Y = L_[l]; const MsLay& Z = X.L[(size_t)l];
    if (!Y.full) { cp(Y.S, Z.S, (size_t)Q35_GV * Q35_GD * Q35_GD * 4); cp(Y.hist, Z.hist, (size_t)3 * Q35_CONV * 2); continue; }
    for (int kh = 0; kh < Q35_KVH; ++kh) { const size_t r = (size_t)kh * max_ctx_;
      cp(Y.kp + r * (size_t)kvx_stride_, Z.kp + r * (size_t)kvx_stride_, pos * (size_t)kvx_stride_);
      cp(Y.kps_bf16 + r * 4, Z.kps_bf16 + r * 4, pos * 8);
      cp(Y.vp + r * (size_t)kvx_stride_, Z.vp + r * (size_t)kvx_stride_, pos * (size_t)kvx_stride_);
      cp(Y.vps_bf16 + r * 4, Z.vps_bf16 + r * 4, pos * 8);
    }
    if (rotg4_sink_bytes && Z.ksink && Y.ksink) { cp(Y.ksink, Z.ksink, rotg4_sink_bytes); cp(Y.vsink, Z.vsink, rotg4_sink_bytes); }
    if (rotg4_ring_bytes && Z.kring && Y.kring) { cp(Y.kring, Z.kring, rotg4_ring_bytes); cp(Y.vring, Z.vring, rotg4_ring_bytes); }
  }
  if (bdr_.on) {                                                         // the drafter memory: the slot's, or none (zeros)
    const size_t RB = (size_t)8 * 2048 * 128 * 2; const bool have = X.ring && (size_t)(slot - ne) < ms_dring_.size();
    for (int i = 0; i < 5; ++i) {
      if (have) { const MsRing& R = ms_dring_[(size_t)(slot - ne)]; cp(bdr_.rk[i], R.rk[i], RB); cp(bdr_.rv[i], R.rv[i], RB); }
      else { cudaMemsetAsync(bdr_.rk[i], 0, RB, st_); cudaMemsetAsync(bdr_.rv[i], 0, RB, st_); } } }
  pos_ = (int)pos; last_M_ = 0; pre_committed_ = false; launch_set_int(d_pos_, pos_, st_);
  cudaStreamSynchronize(st_);
  const cudaError_t e = cudaGetLastError(); if (e != cudaSuccess) throw std::runtime_error(std::string("ms_unload: ") + cudaGetErrorString(e));
  smp_assign(X.smp.on, X.smp.p);                                         // the stream goes on with its own sampling
  if ((size_t)slot < ms_last_r0_.size()) { ms_last_r0_[(size_t)slot] = -1; ms_last_len_[(size_t)slot] = 0; }
  if ((size_t)slot < ms_last_acc_.size()) ms_last_acc_[(size_t)slot] = 0;
  X.out = true;
  if (X.src_known) snap_note(ids, n, X.front);                             // else the live sequence stays dropped (see above)
}
// this engine's sampling, with the conversions and the graph handling of set_opt 10 (temperature; <= 0 = greedy), 11, 12, 13, 16, 29
void Engine35::smp_assign(int on, const Q35SmpParams& p) {
  rp_launch(); cudaStreamSynchronize(st2_); replay_fence();
  if (on != smp_) { if (gexec_) { cudaGraphExecDestroy(gexec_); gexec_ = nullptr; } if (gexec_alt_) { cudaGraphExecDestroy(gexec_alt_); gexec_alt_ = nullptr; } }
  smp_ = on ? 1 : 0; if (smp_) smp_p_.temp = p.temp;
  smp_p_.top_p = p.top_p; smp_p_.top_k = p.top_k; smp_p_.seed = p.seed; smp_p_.version = p.version; smp_p_.min_p = p.min_p;   // pm stays this engine's
  cudaStreamSynchronize(st_); cudaMemcpy(d_smp_, &smp_p_, sizeof(Q35SmpParams), cudaMemcpyHostToDevice);
}
// what a caller needs to plan the slots (yskn_ms_info in yskn_ms.h)
int Engine35::ms_info(int64_t* out, int max_out) const {
  int ng = 0, nf = 0;
  for (const Q35Layer& Y : L_) { if (Y.full) ++nf; else ++ng; }
  int64_t kvb = 0;                                                       // KV bytes of one position, all attention layers, K and V with their scales
  for (const Q35Layer& Y : L_) if (Y.full) {
    kvb += (int64_t)Q35_KVH * 2 * (kvx_stride_ + 8);
  }
  const int64_t RB = (int64_t)8 * 2048 * 128 * 2;
  const int64_t rec = (int64_t)ng * ((int64_t)Q35_GV * Q35_GD * Q35_GD * 4 + (int64_t)3 * Q35_CONV * 2);
  const int64_t slot_sr = (int64_t)nf * 2 * Q35_KVH * ((int64_t)rotg4_sink_cap_ + (int64_t)rotg4_ring_cap_) * Q35_HD * 2;
  const int64_t snap_ring = (rotg4_ring_cap_ > 0) ? ((int64_t)nf * 2 * Q35_KVH * (int64_t)rotg4_ring_cap_ * Q35_HD * 2) : 0;
  const int64_t v[] = {1, ms_unsupported(nullptr), 4, 4, kvb, rec + slot_sr + (bdr_.on ? 10 * RB : 0),
                       max_ctx_, MS_ROWS, 64, bdr_.on ? 1 : 0, bdr_.sk_a ? 1 : 0, (int64_t)ms_light_.size(), ms_ns_,
                       rec + (bdr_.on ? 10 * RB : 0) + (mtp_.on ? (int64_t)H_ * 2 : 0) + snap_ring, sh_max_};
  const int nv = (int)(sizeof v / sizeof v[0]), k = std::max(0, std::min(nv, max_out));
  for (int i = 0; i < k; ++i) out[i] = v[i];
  return k;
}
int Engine35::ms_slot_pos(int slot) {
  if (slot < 0 || slot >= ms_ns_) throw std::runtime_error("ms_slot_pos: no such stream slot");
  return ms_posr(slot);
}
int Engine35::ms_slot_hash(int slot, uint64_t* out, int max_out) {
  const int ne = (int)ms_eng_.size();
  if (slot < 0 || slot >= ms_ns_) throw std::runtime_error("ms_slot_hash: no such stream slot");
  if (ms_pend_[(size_t)slot].n > 0) ms_settle(std::vector<int>(1, slot));
  if (slot < ne) return ms_eng_[(size_t)slot]->state_hash(out, max_out);
  replay_fence(); cudaStreamSynchronize(st_);
  const MsLight& X = ms_light_[(size_t)(slot - ne)]; const size_t pos = (size_t)X.pos;
  std::vector<uint8_t> b; int n = 0; const uint64_t H0 = 0xcbf29ce484222325ull;
  auto put = [&](uint64_t v) { if (n >= max_out) throw std::runtime_error("ms_slot_hash: output array too small"); out[n++] = v; };
  auto dev = [&](uint64_t h, const void* p, size_t bytes) { b.resize(bytes); if (bytes) cudaMemcpy(b.data(), p, bytes, cudaMemcpyDeviceToHost); return fnv_words(h, b); };
  put((uint64_t)X.pos);
  for (int l = 0; l < nlayers_; ++l) { const MsLay& Z = X.L[(size_t)l];
    if (!L_[l].full) { put(dev(H0, Z.S, (size_t)Q35_GV * Q35_GD * Q35_GD * 4)); put(dev(H0, Z.hist, (size_t)3 * Q35_CONV * 2)); continue; }
    uint64_t hk = H0, hv = H0, hks = H0, hvs = H0;
    for (int kh = 0; kh < Q35_KVH; ++kh) { const size_t r = (size_t)kh * max_ctx_;
      hk  = dev(hk,  Z.kp + r * (size_t)kvx_stride_, pos * (size_t)kvx_stride_);
      hks = dev(hks, Z.kps_bf16 + r * 4,             pos * 8);
      hv  = dev(hv,  Z.vp + r * (size_t)kvx_stride_, pos * (size_t)kvx_stride_);
      hvs = dev(hvs, Z.vps_bf16 + r * 4,             pos * 8);
      if (Z.ksink && rotg4_sink_ > 0) {
        const int n_live = std::min(X.pos, rotg4_sink_);
        hk = dev(hk, Z.ksink + (size_t)kh * rotg4_sink_cap_ * Q35_HD, (size_t)n_live * Q35_HD * 2);
        hv = dev(hv, Z.vsink + (size_t)kh * rotg4_sink_cap_ * Q35_HD, (size_t)n_live * Q35_HD * 2);
      }
      if (Z.kring && rotg4_ring_cap_ > 0 && X.pos > 0) {
        const int start = std::max(0, X.pos - 2 * rotg4_local_);
        for (int p = start; p < X.pos; ++p) {
          const size_t sl = (size_t)kh * rotg4_ring_cap_ + (p % rotg4_ring_cap_);
          hk = dev(hk, Z.kring + sl * Q35_HD, Q35_HD * 2);
          hv = dev(hv, Z.vring + sl * Q35_HD, Q35_HD * 2);
        }
      }
    }
    put(hk); put(hv); put(hks); put(hvs);
  }
  const cudaError_t e = cudaGetLastError(); if (e != cudaSuccess) throw std::runtime_error(std::string("ms_slot_hash: ") + cudaGetErrorString(e));
  return n;
}
// ---- saved light slots (the conversation cache of serve --parallel) ------------------------------------------------------------
// Layout: a fixed header, the source tokens (src_ids), the tokens of the passes (tail), then per layer: recurrent S + hist; for an
// attention layer, per KV head: the RotG4 K rows [0, pos) and their bf16 scales, the V rows and their scales; then the layer's sink and
// local ring (whole); last the drafter rings.  The same ranges ms_load copies from an engine into a slot.
namespace { struct MsSaveHdr { uint32_t magic, version; int32_t max_ctx, nlayers, kvx_stride, sink_cap, ring_cap, pos, load_pos, front,
                               src_known, ring, smp_on, n_src, n_tail, has_ring; Q35SmpParams smp; };
            constexpr uint32_t MS_SAVE_MAGIC = 0x5653534Bu, MS_SAVE_VERSION = 2; }
// the bytes of one attention layer of a light slot at position pos (the ranges of ms_load), and its sink / ring bytes
size_t Engine35::ms_layer_bytes(const MsLay& Z, size_t pos) const {
  const size_t sink = (rotg4_sink_ > 0 && Z.ksink) ? (size_t)Q35_KVH * rotg4_sink_cap_ * Q35_HD * 2 : 0;
  const size_t ring = (rotg4_ring_cap_ > 0 && Z.kring) ? (size_t)Q35_KVH * rotg4_ring_cap_ * Q35_HD * 2 : 0;
  return (size_t)Q35_KVH * pos * 2 * ((size_t)kvx_stride_ + 8) + 2 * sink + 2 * ring;
}
size_t Engine35::ms_save_bytes(int slot) {
  const int ne = (int)ms_eng_.size();
  if (ms_ns_ < 1) throw std::runtime_error("ms_save: ms_bind first");
  if (slot < ne || slot >= ms_ns_) throw std::runtime_error("ms_save: not a light stream slot of the current binding");
  const MsLight& X = ms_light_[(size_t)(slot - ne)];
  if (!X.filled || X.out) throw std::runtime_error("ms_save: the slot holds no stream");
  const size_t pos = (size_t)X.pos;                    // ms_settle (run by ms_save) updates the recurrent states only, not pos
  size_t n = sizeof(MsSaveHdr) + 4 * (X.src_ids.size() + X.tail.size());
  for (int l = 0; l < nlayers_; ++l) { const MsLay& Z = X.L[(size_t)l];
    if (!L_[l].full) { n += (size_t)Q35_GV * Q35_GD * Q35_GD * 4 + (size_t)3 * Q35_CONV * 2; continue; }
    n += ms_layer_bytes(Z, pos); }
  if (bdr_.on && (size_t)(slot - ne) < ms_dring_.size()) n += (size_t)10 * 8 * 2048 * 128 * 2;
  return n;
}
size_t Engine35::ms_save(int slot, uint8_t* host, size_t cap) {
  const int ne = (int)ms_eng_.size();
  if (ms_ns_ < 1) throw std::runtime_error("ms_save: ms_bind first");
  if (slot < ne || slot >= ms_ns_) throw std::runtime_error("ms_save: not a light stream slot of the current binding");
  MsLight& X = ms_light_[(size_t)(slot - ne)];
  if (!X.filled || X.out) throw std::runtime_error("ms_save: the slot holds no stream");
  if (ms_open_) throw std::runtime_error("ms_save: the last pass is not committed (call ms_commit first)");
  if (ms_ctx_pending_) { ms_ctx_push(ms_last_graph_); ms_ctx_pending_ = false; }
  if (ms_pend_[(size_t)slot].n > 0) ms_settle(std::vector<int>(1, slot));
  replay_fence(); cudaStreamSynchronize(st_);
  const size_t need = ms_save_bytes(slot);
  if (!host || cap < need) throw std::runtime_error("ms_save: the buffer needs " + std::to_string(need) + " bytes");
  for (int l = 0; l < nlayers_; ++l) { const MsLay& Z = X.L[(size_t)l];             // every container before the first copy
    if (L_[l].full ? (!Z.kp || !Z.vp || !Z.kps_bf16 || !Z.vps_bf16) : (!Z.S || !Z.hist))
      throw std::runtime_error("ms_save: the slot has no state containers for layer " + std::to_string(l)); }
  const bool ring = bdr_.on && (size_t)(slot - ne) < ms_dring_.size();
  MsSaveHdr H{MS_SAVE_MAGIC, MS_SAVE_VERSION, max_ctx_, nlayers_, kvx_stride_, rotg4_sink_ > 0 ? rotg4_sink_cap_ : 0, rotg4_ring_cap_,
              X.pos, X.load_pos, X.front, X.src_known ? 1 : 0, X.ring ? 1 : 0, X.smp.on, (int32_t)X.src_ids.size(), (int32_t)X.tail.size(),
              ring ? 1 : 0, X.smp.p};
  uint8_t* w = host; std::memcpy(w, &H, sizeof H); w += sizeof H;
  std::memcpy(w, X.src_ids.data(), 4 * X.src_ids.size()); w += 4 * X.src_ids.size();
  std::memcpy(w, X.tail.data(), 4 * X.tail.size()); w += 4 * X.tail.size();
  const size_t pos = (size_t)X.pos, ks = (size_t)kvx_stride_;
  const size_t sinkb = rotg4_sink_ > 0 ? (size_t)Q35_KVH * rotg4_sink_cap_ * Q35_HD * 2 : 0;
  const size_t ringb = rotg4_ring_cap_ > 0 ? (size_t)Q35_KVH * rotg4_ring_cap_ * Q35_HD * 2 : 0;
  cudaError_t ce = cudaSuccess;                       // the first failed enqueue; later copies are skipped
  auto cp = [&](const void* s, size_t bytes) {
    if (bytes && ce == cudaSuccess) ce = cudaMemcpyAsync(w, s, bytes, cudaMemcpyDeviceToHost, st_);
    w += bytes; };
  for (int l = 0; l < nlayers_; ++l) { const MsLay& Z = X.L[(size_t)l];
    if (!L_[l].full) { cp(Z.S, (size_t)Q35_GV * Q35_GD * Q35_GD * 4); cp(Z.hist, (size_t)3 * Q35_CONV * 2); continue; }
    for (int kh = 0; kh < Q35_KVH; ++kh) { const size_t r = (size_t)kh * max_ctx_;
      cp(Z.kp + r * ks, pos * ks); cp(Z.kps_bf16 + r * 4, pos * 8);
      cp(Z.vp + r * ks, pos * ks); cp(Z.vps_bf16 + r * 4, pos * 8); }
    if (sinkb && Z.ksink) { cp(Z.ksink, sinkb); cp(Z.vsink, sinkb); }
    if (ringb && Z.kring) { cp(Z.kring, ringb); cp(Z.vring, ringb); } }
  if (ring) { const size_t RB = (size_t)8 * 2048 * 128 * 2; const MsRing& R = ms_dring_[(size_t)(slot - ne)];
    for (int i = 0; i < 5; ++i) { cp(R.rk[i], RB); cp(R.rv[i], RB); } }
  const cudaError_t se = cudaStreamSynchronize(st_);  // the copies already queued are over before the buffer goes back to the caller
  if (ce == cudaSuccess) ce = se;
  if (ce == cudaSuccess) ce = cudaGetLastError();
  if (ce != cudaSuccess) throw std::runtime_error(std::string("ms_save: ") + cudaGetErrorString(ce));
  if ((size_t)(w - host) != need) throw std::runtime_error("ms_save: size mismatch");
  return need;
}
void Engine35::ms_restore(int slot, const uint8_t* host, size_t n) {
  const int ne = (int)ms_eng_.size();
  if (ms_ns_ < 1) throw std::runtime_error("ms_restore: ms_bind first");
  if (slot < ne || slot >= ms_ns_) throw std::runtime_error("ms_restore: not a light stream slot of the current binding");
  if (ms_open_) throw std::runtime_error("ms_restore: the last pass is not committed (call ms_commit first)");
  if (!host || n < sizeof(MsSaveHdr)) throw std::runtime_error("ms_restore: no saved state");
  MsSaveHdr H; std::memcpy(&H, host, sizeof H);
  if (H.magic != MS_SAVE_MAGIC || H.version != MS_SAVE_VERSION) throw std::runtime_error("ms_restore: not a saved stream of this version");
  if (H.max_ctx != max_ctx_ || H.nlayers != nlayers_ || H.kvx_stride != kvx_stride_ || H.sink_cap != (rotg4_sink_ > 0 ? rotg4_sink_cap_ : 0) ||
      H.ring_cap != rotg4_ring_cap_) throw std::runtime_error("ms_restore: saved with other engine settings");
  if (H.pos < 1 || H.pos > max_ctx_ || H.load_pos < 0 || H.load_pos > H.pos || H.n_tail != H.pos - H.load_pos ||
      H.n_src != (H.src_known ? H.load_pos : 0)) throw std::runtime_error("ms_restore: bad header");   // src_ids: the load_pos tokens ms_load saw
  const bool ring = bdr_.on && (size_t)(slot - ne) < ms_dring_.size();
  if (ring != (H.has_ring != 0)) throw std::runtime_error("ms_restore: drafter memory does not match");
  MsLight& X = ms_light_[(size_t)(slot - ne)];
  {                                                    // the whole size, before anything is read past the header or overwritten
    size_t need = sizeof H + 4 * ((size_t)H.n_src + (size_t)H.n_tail);
    for (int l = 0; l < nlayers_; ++l) { const MsLay& Z = X.L[(size_t)l];
      if (!L_[l].full) { if (!Z.S || !Z.hist) throw std::runtime_error("ms_restore: the slot has no state containers");
                         need += (size_t)Q35_GV * Q35_GD * Q35_GD * 4 + (size_t)3 * Q35_CONV * 2; continue; }
      if (!Z.kp || !Z.vp || !Z.kps_bf16 || !Z.vps_bf16) throw std::runtime_error("ms_restore: the slot has no RotG4 KV containers");
      need += ms_layer_bytes(Z, (size_t)H.pos); }
    if (ring) need += (size_t)10 * 8 * 2048 * 128 * 2;
    if (n != need) throw std::runtime_error("ms_restore: the saved state has " + std::to_string(n) + " bytes, expected " + std::to_string(need));
  }
  // rows of this slot still pending belong to the conversation that leaves: dropped as in ms_load
  if (ms_dtoks_ && std::find(ms_dlay_.begin(), ms_dlay_.end(), slot) != ms_dlay_.end()) { cudaStreamSynchronize(st_); ms_dtoks_ = false; ms_dlay_.clear(); }
  if (ms_ctx_pending_) { ms_ctx_push(ms_last_graph_); ms_ctx_pending_ = false; }
  if (ms_pend_[(size_t)slot].n > 0) ms_settle(std::vector<int>(1, slot));
  replay_fence(); cudaStreamSynchronize(st_);
  const uint8_t* r = host + sizeof H;
  std::vector<int32_t> src((size_t)H.n_src), tail((size_t)H.n_tail);
  std::memcpy(src.data(), r, 4 * src.size()); r += 4 * src.size();
  std::memcpy(tail.data(), r, 4 * tail.size()); r += 4 * tail.size();
  const size_t pos = (size_t)H.pos, ks = (size_t)kvx_stride_;
  // from here on the slot's rows are overwritten: it holds no stream until the copy is complete, so that a failure below leaves an
  // empty slot (ms_load one into it), never the old stream with part of the new rows
  X.filled = false; X.pos = 0; X.load_pos = 0; X.front = -1; X.src_known = false; X.src_ids.clear(); X.tail.clear();
  const size_t sinkb = rotg4_sink_ > 0 ? (size_t)Q35_KVH * rotg4_sink_cap_ * Q35_HD * 2 : 0;
  const size_t ringb = rotg4_ring_cap_ > 0 ? (size_t)Q35_KVH * rotg4_ring_cap_ * Q35_HD * 2 : 0;
  cudaError_t ce = cudaSuccess;
  auto cp = [&](void* d, size_t bytes) { if (bytes && ce == cudaSuccess) ce = cudaMemcpyAsync(d, r, bytes, cudaMemcpyHostToDevice, st_); r += bytes; };
  for (int l = 0; l < nlayers_; ++l) { MsLay& Z = X.L[(size_t)l];
    if (!L_[l].full) { cp(Z.S, (size_t)Q35_GV * Q35_GD * Q35_GD * 4); cp(Z.hist, (size_t)3 * Q35_CONV * 2); continue; }
    for (int kh = 0; kh < Q35_KVH; ++kh) { const size_t o = (size_t)kh * max_ctx_;
      cp(Z.kp + o * ks, pos * ks); cp(Z.kps_bf16 + o * 4, pos * 8);
      cp(Z.vp + o * ks, pos * ks); cp(Z.vps_bf16 + o * 4, pos * 8); }
    if (sinkb && Z.ksink) { cp(Z.ksink, sinkb); cp(Z.vsink, sinkb); }
    if (ringb && Z.kring) { cp(Z.kring, ringb); cp(Z.vring, ringb); } }
  if (ring) { const size_t RB = (size_t)8 * 2048 * 128 * 2; MsRing& R = ms_dring_[(size_t)(slot - ne)];
    for (int i = 0; i < 5; ++i) { cp(R.rk[i], RB); cp(R.rv[i], RB); } }
  const cudaError_t se = cudaStreamSynchronize(st_);  // the copies already queued are over before the caller may reuse the buffer
  if (ce == cudaSuccess) ce = se;
  if (ce == cudaSuccess) ce = cudaGetLastError();
  if (ce != cudaSuccess) throw std::runtime_error(std::string("ms_restore: ") + cudaGetErrorString(ce));   // the slot stays empty
  X.pos = H.pos; X.load_pos = H.load_pos; X.front = H.front; X.src_known = H.src_known != 0; X.ring = H.ring != 0;
  X.src_ids.swap(src); X.tail.swap(tail); X.smp = MsSmp{H.smp_on, H.smp};
  X.src_self = false; X.src_tick = 0;                 // the carrier's saved states are not kept for it when it goes back (ms_unload)
  X.out = false; X.filled = true;
  ms_pend_[(size_t)slot] = MsPend{};
  if ((size_t)slot < ms_last_r0_.size()) { ms_last_r0_[(size_t)slot] = -1; ms_last_len_[(size_t)slot] = 0; }
  if ((size_t)slot < ms_last_acc_.size()) ms_last_acc_[(size_t)slot] = 0;
}
// the seed of every slot (the rest of each slot's sampling stays)
void Engine35::ms_seeds(const uint32_t* seeds, int n) {
  if (ms_ns_ < 1 || n != ms_ns_ || !seeds) throw std::runtime_error("ms_seeds: one seed per bound stream");
  for (int i = 0; i < n; ++i) ms_smpr(i).p.seed = (unsigned long long)seeds[i];
}
// The sampling of one slot, from its next ms_draft / ms_step on.  The values, their checks and their conversion are those of set_opt:
// temperature x 1000 (key 10; <= 0 = greedy, the argmax), top-p x 1000 (11), top-k (12), min-p x 1000 (29), the sampler (16) and the
// seed (13), so that a stream samples what this engine samples alone with the same settings.  Nothing changes when a value is refused.
void Engine35::ms_set_sampling(int slot, int temp_x1000, int top_p_x1000, int top_k, int min_p_x1000, int sampler, uint32_t seed) {
  if (ms_ns_ < 1) throw std::runtime_error("ms_set_sampling: ms_bind first");
  if (slot < 0 || slot >= ms_ns_) throw std::runtime_error("ms_set_sampling: no such stream slot");
  if (top_p_x1000 <= 0 || top_p_x1000 > 1000) throw std::runtime_error("ms_set_sampling: top-p x 1000 must be 1..1000");
  if (top_k < 1 || top_k > Q35_SMP_K) throw std::runtime_error("ms_set_sampling: top-k must be 1..20");
  if (min_p_x1000 < 0 || min_p_x1000 > 1000) throw std::runtime_error("ms_set_sampling: min-p x 1000 must be 0..1000");
  if (sampler != 2 && sampler != 3) throw std::runtime_error("ms_set_sampling: the sampler must be 2 or 3");
  MsSmp& z = ms_smpr(slot);
  z.p.top_p = top_p_x1000 / 1000.0;                                        // set_opt 11
  z.p.top_k = top_k;                                                       // set_opt 12
  z.p.seed = (unsigned long long)seed;                                     // set_opt 13: (unsigned long long)(unsigned)value
  z.p.version = sampler;                                                   // set_opt 16
  z.p.min_p = min_p_x1000 / 1000.0;                                        // set_opt 29
  z.on = temp_x1000 > 0 ? 1 : 0; if (z.on) z.p.temp = temp_x1000 / 1000.0;   // set_opt 10
}
// streams that accepted rows of the last pass and have no row in the next one: those rows go into their recurrent states now
void Engine35::ms_settle(const std::vector<int>& slots) {
  replay_fence();
  for (size_t i0 = 0; i0 < slots.size(); i0 += (size_t)HM_) {
    const int m = (int)std::min(slots.size() - i0, (size_t)HM_);
    int32_t* const P = h_pin_ + PIN_TG; std::memset(P, 0, (size_t)6 * HM_ * 4);
    for (int i = 0; i < m; ++i) { const int s = slots[i0 + (size_t)i]; P[HM_ + i] = s; P[4 * HM_ + i] = ms_pend_[(size_t)s].row0; P[5 * HM_ + i] = ms_pend_[(size_t)s].n; }
    cudaMemcpyAsync(ms_rows_, P, (size_t)6 * HM_ * 4, cudaMemcpyHostToDevice, st_);
    g_pdl_rows = m;
    for (int l = 0; l < nlayers_; ++l) { Q35Layer& Y = L_[l]; if (Y.full) continue;
      const MsKeep& K = ms_keep_[ms_par_ ^ 1][(size_t)l];                  // the rows are those of the last pass: the set the next pass does not write
      const Q35StateArgs SA{nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, m, 0, core_, Y.pmix, nullptr};
      launch_q35_state_ms(SA, Q35StateMs{ms_rows(), ms_tab_[l].S, ms_tab_[l].hist, K.tk, K.tv, K.tbeta, K.tg}, st_); }
    cudaStreamSynchronize(st_);
    for (int i = 0; i < m; ++i) ms_pend_[(size_t)slots[i0 + (size_t)i]] = MsPend{};
  }
  const cudaError_t e = cudaGetLastError(); if (e != cudaSuccess) throw std::runtime_error(std::string("ms_settle: ") + cudaGetErrorString(e));
}
// Finish the pending work of the streams, so that this engine can run anything else.  A pass that was not committed counts as
// "no draft accepted" (a later ms_commit fails); drafts made for a pass that did not run are dropped (ms_step then needs toks).
void Engine35::ms_flush() {
  if (ms_ctx_pending_) { ms_ctx_push(ms_last_graph_); ms_ctx_pending_ = false; }   // read the capture of the last pass while it is there
  ms_open_ = false; ms_dtoks_ = false;
  std::vector<int> v; for (int s = 0; s < (int)ms_pend_.size(); ++s) if (ms_pend_[(size_t)s].n > 0) v.push_back(s);
  if (!v.empty()) ms_settle(v);
  cudaStreamSynchronize(st_);
  for (Engine35* e : ms_eng_) { launch_set_int(e->d_pos_, e->pos_, e->st_); cudaStreamSynchronize(e->st_); }
}
// The settings the multi-stream pass is built for.  0 = all of them; else a code (the reason is written to *why):
//   1 16-bit KV, 2 8-bit KV (KV5 off), 3 image input on, 4 built-in draft head, 5 attention settings, 6 exact-sum GEMV off,
//   7 debug skips, 8 kept conv outputs off, 9 no shared weights, 10 rows of a pass, 11 attention profile (environment)
int Engine35::ms_unsupported(std::string* why, bool profile) const {
  (void)profile;
  auto no = [&](int code, const std::string& s) { if (why) *why = s; return code; };
  if (loop_.on) return no(12, "looped reasoning is on (YSKN_LOOP_ADAPTER); serve one request at a time");
  if (visual_on_) return no(3, "image input is on (the streams share this engine's position table; a request with images runs alone)");
  if (mtp_.on) return no(4, "the built-in draft head is loaded (the multi-stream pass drafts with the block drafter only)");
  if (!atx_ || kz_) return no(5, "the attention settings are not the package's (YSKN_Q35_ATX=1, YSKN_Q35_PMATH unset)");
  if (!xsm_ || xsm_part_) return no(6, "the exact-sum GEMV is off (YSKN_Q35_XSUM=1 and YSKN_Q35_XSM_PART=0 are needed)");
  if (kskip_) return no(7, "a debug skip mask is set");
  if (!opt_kconv_) return no(8, "the kept conv outputs are off (set_opt 5 = 0)");
  if (!shared_weights_) return no(9, "needs shared weights (YSKN_Q35_SHARED_WEIGHTS=1)");
  if (HM_ != MS_ROWS) return no(10, "the pass tables are made for 16 rows");
  return 0;
}
// settings of this engine that may change after ms_bind and that a multi-stream pass cannot follow
void Engine35::ms_carrier_check(const char* what) const {
  { std::string why; if (ms_unsupported(&why, false)) throw std::runtime_error(std::string(what) + ": " + why); }
  if (last_M_ != 0) throw std::runtime_error(std::string(what) + ": this engine has a verify pass that is not committed");
}
// The first row of a light slot in a pass (checked before anything changes): the slot holds a stream (an ms_load filled it), and when
// the stream's frontier (the token it emitted last) is known, the row's token is that token.  Another token would go into the stream's
// KV as if the stream had emitted it (e.g. the token after drafts that were never committed), and its ids would differ from the
// same request alone without any error.  toks == nullptr: the tokens of ms_draft, checked there.
static void ms_check_first(const char* what, int slot, bool filled, int32_t front, const int32_t* toks, int r) {
  if (!filled) throw std::runtime_error(std::string(what) + ": slot " + std::to_string(slot) + " holds no stream (ms_load one into it first)");
  if (toks && front >= 0 && toks[r] != front)
    throw std::runtime_error(std::string(what) + ": the first row of slot " + std::to_string(slot) + " is token " + std::to_string(toks[r]) +
                             ", but its stream emitted " + std::to_string(front) + " last (the first row must be that token)");
}
void Engine35::ms_step(int M, const int32_t* slots, const int32_t* toks, int use_graph, int32_t* out_argmax, int32_t* top_ids, float* top_vals, int32_t* out_toks) {
  if (ms_ns_ < 1) throw std::runtime_error("ms_step: ms_bind first");
  if (M < 1 || M > MS_ROWS || M > HM_) throw std::runtime_error("ms_step: 1..16 rows");
  if (!slots) throw std::runtime_error("ms_step: no slot array");
  ms_carrier_check("ms_step");
  const int ns = ms_ns_, ne = (int)ms_eng_.size();
  std::vector<int> r0((size_t)ns, -1), len((size_t)ns, 0);
  for (int r = 0; r < M; ++r) {
    const int s = slots[r];
    if (s < 0 || s >= ns) throw std::runtime_error("ms_step: no such stream slot");
    if (s >= ne && ms_light_[(size_t)(s - ne)].out) throw std::runtime_error("ms_step: slot " + std::to_string(s) + " was moved to the carrier (ms_unload); ms_load a stream into it first");
    if (r > 0 && slots[r - 1] == s) { ++len[(size_t)s]; continue; }
    if (r0[(size_t)s] >= 0) throw std::runtime_error("ms_step: the rows of a stream must be next to each other");
    r0[(size_t)s] = r; len[(size_t)s] = 1;
    if (s >= ne) { const MsLight& X = ms_light_[(size_t)(s - ne)]; ms_check_first("ms_step", s, X.filled, X.front, toks, r); }
  }
  std::vector<int> settle;
  for (int s = 0; s < ns; ++s) {
    if (r0[(size_t)s] < 0) { if (ms_pend_[(size_t)s].n > 0) settle.push_back(s); continue; }
    if (ms_posr(s) + len[(size_t)s] > max_ctx_) throw std::runtime_error("ms_step: context overflow");
    if (s < ne) { Engine35* e = ms_eng_[(size_t)s];
      if (e->rp_pending_ || e->rp_deferred_) { e->rp_launch(); cudaStreamSynchronize(e->st2_); e->replay_fence(); cudaStreamSynchronize(e->st_); } }
  }
  if (!settle.empty()) ms_settle(settle);
  if (!toks && (!ms_dtoks_ || (int)ms_dlay_.size() != M || !std::equal(slots, slots + M, ms_dlay_.begin())))
    throw std::runtime_error("ms_step: no tokens (give toks, or call ms_draft with the same rows first)");
  if (toks && ms_dtoks_) cudaStreamSynchronize(st_);                       // the staging of ms_draft's tokens is rewritten below
  int32_t* const P = h_pin_ + PIN_TG;
  bool smp = false;                                                        // a row of this pass samples
  for (int r = 0; r < HM_; ++r) {
    if (r >= M) { for (int k = 0; k < 6; ++k) P[k * HM_ + r] = 0; ms_hprm_[r] = Q35SmpParams{0.0, 1.0, 1, 0, 0ull}; continue; }
    const int s = slots[r], tl = r - r0[(size_t)s];
    if (toks) h_pin_[PIN_IDS + r] = toks[r];
    P[r] = ms_posr(s) + tl; P[HM_ + r] = s; P[2 * HM_ + r] = tl; P[3 * HM_ + r] = tl == 0 ? len[(size_t)s] : 0;
    P[4 * HM_ + r] = tl == 0 ? ms_pend_[(size_t)s].row0 : 0; P[5 * HM_ + r] = tl == 0 ? ms_pend_[(size_t)s].n : 0;
    // the row samples with its slot's settings (pm: this engine's, as for its own rows); a greedy slot: temperature 0 = the argmax
    const MsSmp& z = ms_smpr(s); Q35SmpParams q = z.p; q.pm = smp_p_.pm;
    if (z.on) smp = true; else q.temp = 0.0;
    ms_hprm_[r] = q;
  }
  replay_fence(); ++sh_epoch_;
  if (ms_ctx_pending_) { ms_ctx_push(use_graph); ms_ctx_pending_ = false; }   // (ms_draft has done this already when it was called)
  if (toks) cudaMemcpyAsync(d_toks_, h_pin_ + PIN_IDS, (size_t)M * 4, cudaMemcpyHostToDevice, st_);
  ms_dtoks_ = false;
  cudaMemcpyAsync(ms_rows_, P, (size_t)6 * HM_ * 4, cudaMemcpyHostToDevice, st_);
  if (smp) cudaMemcpyAsync(ms_prm_, ms_hprm_, (size_t)HM_ * sizeof(Q35SmpParams), cudaMemcpyHostToDevice, st_);
  const bool topk = top_ids != nullptr || top_vals != nullptr;
  struct Off { bool& f; bool& g; ~Off() { f = false; g = false; } } off{ms_now_, ms_smp_now_};
  ms_now_ = true; ms_smp_now_ = smp;
  if (!use_graph) pass_body(M, true, nlayers_, HEAD_ALL, topk, false, false);
  else {
    const int key = ((M * 2 + (topk ? 1 : 0)) * 2 + ms_par_) * 2 + (smp ? 1 : 0); auto it = ms_graph_.find(key);
    if (it == ms_graph_.end()) {
      cudaGraph_t g; cudaGraphExec_t ge; cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal); pass_body(M, true, nlayers_, HEAD_ALL, topk, false, false);
      cudaStreamEndCapture(st_, &g);
      if (cudaGraphInstantiate(&ge, g, 0) != cudaSuccess) throw std::runtime_error("ms_step: graph instantiate failed");
      cudaGraphDestroy(g); it = ms_graph_.emplace(key, ge).first;
    }
    cudaGraphLaunch(it->second, st_);
  }
  ms_now_ = false; ms_smp_now_ = false;
  cudaMemcpyAsync(h_pin_ + PIN_AM, d_next8_, (size_t)M * 4, cudaMemcpyDeviceToHost, st_);
  cudaMemcpyAsync(h_pin_ + PIN_MST, d_toks_, (size_t)M * 4, cudaMemcpyDeviceToHost, st_);
  if (top_ids) cudaMemcpyAsync(h_pin_ + PIN_TI, top_idx_, (size_t)M * 32, cudaMemcpyDeviceToHost, st_);
  if (top_vals) cudaMemcpyAsync(h_pinf_ + PINF_TV, top_val_, (size_t)M * 32, cudaMemcpyDeviceToHost, st_);
  cudaStreamSynchronize(st_);
  const cudaError_t e = cudaGetLastError(); if (e != cudaSuccess) throw std::runtime_error(std::string("ms_step: ") + cudaGetErrorString(e));
  if (out_toks) std::memcpy(out_toks, h_pin_ + PIN_MST, (size_t)M * 4);
  if (out_argmax) std::memcpy(out_argmax, h_pin_ + PIN_AM, (size_t)M * 4);
  if (top_ids) std::memcpy(top_ids, h_pin_ + PIN_TI, (size_t)M * 32);
  if (top_vals) std::memcpy(top_vals, h_pinf_ + PINF_TV, (size_t)M * 32);
  for (int s = 0; s < ns; ++s) if (r0[(size_t)s] >= 0) {                   // the first row of each stream is in its state now; its accepted rows of the pass before too
    ms_posr(s) += 1; ms_pend_[(size_t)s] = MsPend{};
    if (s < ne) { Engine35* x = ms_eng_[(size_t)s]; x->last_M_ = 0; x->pre_committed_ = false; ++x->sh_epoch_; }
    else { MsLight& X = ms_light_[(size_t)(s - ne)];
           X.tail.push_back(h_pin_[PIN_MST + r0[(size_t)s]]);                // the token of that row (for ms_unload)
           X.front = h_pin_[PIN_AM + r0[(size_t)s]]; } }                    // the frontier until ms_commit says more rows were right
  ms_last_r0_ = r0; ms_last_len_ = len; ms_last_toks_.assign(h_pin_ + PIN_MST, h_pin_ + PIN_MST + M); ms_last_am_.assign(h_pin_ + PIN_AM, h_pin_ + PIN_AM + M);
  ms_last_acc_.assign((size_t)ns, 0); ms_ctx_pending_ = ms_drafter_ && msd_ok_ && bdr_.on; ms_last_graph_ = use_graph;
  ms_open_ = true; ms_par_ ^= 1;
  last_M_ = 0; pre_committed_ = false;
}
void Engine35::ms_commit(int n, const int32_t* slots, const int32_t* n_accept) {
  if (!ms_open_) throw std::runtime_error("ms_commit: no pass to commit (call it once, right after ms_step)");
  // Every item is checked before anything changes.  A refused call changes nothing: the pass stays open, so it can be committed again
  // with right values; a pass that is not committed counts as "no draft accepted" (ms_step, ms_draft and ms_flush close it).
  if (n < 0 || n > ms_ns_ || (n > 0 && (!slots || !n_accept))) throw std::runtime_error("ms_commit: bad stream list");
  for (int i = 0; i < n; ++i) {
    const int s = slots[i], a = n_accept[i];
    if (s < 0 || s >= ms_ns_ || ms_last_r0_[(size_t)s] < 0) throw std::runtime_error("ms_commit: the stream had no row in the last pass");
    for (int q = 0; q < i; ++q) if (slots[q] == s) throw std::runtime_error("ms_commit: a stream is listed twice");
    if (a < 0 || a >= ms_last_len_[(size_t)s]) throw std::runtime_error("ms_commit: more accepted rows than the stream had drafts");
    const int r0 = ms_last_r0_[(size_t)s];
    for (int j = 0; j < a; ++j) if (ms_last_toks_[(size_t)(r0 + j + 1)] != ms_last_am_[(size_t)(r0 + j)]) throw std::runtime_error("ms_commit: a draft the pass did not confirm");
  }
  int ng = 0;                                                              // the conv histories of the streams with accepted rows
  for (int i = 0; i < n; ++i) { const int s = slots[i], a = n_accept[i]; if (a == 0) continue;
    ms_hgrp_[3 * ng] = s; ms_hgrp_[3 * ng + 1] = ms_last_r0_[(size_t)s] + 1; ms_hgrp_[3 * ng + 2] = a; ++ng; }
  if (ng) {
    cudaMemcpyAsync(ms_grp_, ms_hgrp_, (size_t)ng * 12, cudaMemcpyHostToDevice, st_);
    g_pdl_rows = 1;
    launch_q35_ms_hist(Q35MsHistArgs{ms_mixed_tab_, ms_hist_tab_, ms_grp_, ms_ngdn_, ng}, st_);
  }
  ms_open_ = false;
  const int ne = (int)ms_eng_.size();
  for (int i = 0; i < n; ++i) { const int s = slots[i], a = n_accept[i]; if (a == 0) continue;
    ms_posr(s) += a; if (s < ne) ++ms_eng_[(size_t)s]->sh_epoch_;
    else { MsLight& X = ms_light_[(size_t)(s - ne)]; std::vector<int32_t>& t = X.tail; const size_t r1 = (size_t)ms_last_r0_[(size_t)s] + 1;   // the accepted drafts
           t.insert(t.end(), ms_last_toks_.begin() + (std::ptrdiff_t)r1, ms_last_toks_.begin() + (std::ptrdiff_t)(r1 + (size_t)a));
           X.front = ms_last_am_[(size_t)ms_last_r0_[(size_t)s] + (size_t)a]; }   // the token after the last accepted draft
    ms_last_acc_[(size_t)s] = a;
    ms_pend_[(size_t)s] = MsPend{ms_last_r0_[(size_t)s] + 1, a}; }
  if (ms_ctx_pending_) { ms_ctx_push(ms_last_graph_); ms_ctx_pending_ = false; }   // the drafter rings: the rows the streams accepted, now
}

// ---- the drafter for the streams of a multi-stream pass ------------------------------------------------------------------------
// One block for the rows of all streams that want drafts (the drafter weights are read once).  Tables give, per block row, its place
// in its stream's block and its position, and per stream ("group") its rows, its ring and where its tokens stand in the pass.
static int bdr_lno_cfg();
void Engine35::ms_opt(int key, int value) {
  if (key != 1) throw std::runtime_error("ms_opt: unknown key");
  if (value && (!bdr_.on || !msd_ok_)) throw std::runtime_error("ms_opt 1: needs the drafter loaded (for every engine of the binding) before ms_bind");
  ms_drafter_ = value ? 1 : 0; if (!ms_drafter_) ms_ctx_pending_ = false;
}
void Engine35::bdr_ctx_ms(int m) {
  constexpr int D = 5120;
  auto acc = [](DevTensor& t) { return reinterpret_cast<long long*>(t.part); };
  BdrMsCtx X; X.row = msd_tab_ + MSD_CROW; X.pos = msd_tab_ + MSD_CPOS; X.slot = msd_tab_ + MSD_CSLOT;
  launch_bdr_a8_cap_rows(cap_, Pmax_, X.row, bdr_.signs, bdr_.qx, bdr_.alpha, m, st_);
  bdr_gemv({&bdr_.fc}, m);
  launch_bdr_post(acc(bdr_.fc), bdr_.us, bdr_.fc.tau, D, bdr_.yfc, D, m, st_);
  launch_bdr_a8n(bdr_.yfc, D, D, eps_, bdr_.hnorm, bdr_.signs, nullptr, bdr_.qx, bdr_.alpha, m, st_);
  for (int i = 0; i < 5; ++i) {
    DevTensor* L = bdr_.L[i];
    bdr_gemv({&L[1], &L[2]}, m);
    X.rk = msd_rk_[i]; X.rv = msd_rv_[i];
    launch_bdr_kv_ring_ms(acc(L[1]), acc(L[2]), bdr_.us, L[1].tau, L[2].tau, bdr_.kn[i], eps_, m, X, st_);
  }
}
// the rows the streams accepted in the last pass (its first row and the confirmed drafts) go into their drafter rings
void Engine35::ms_ctx_push(int use_graph) {
  if (!bdr_.on || !msd_ok_ || !cap_) return;
  int32_t* const C = msd_h_ + MSD_CROW; int m = 0;
  for (int s = 0; s < ms_ns_ && s < (int)ms_last_r0_.size(); ++s) {
    const int r0 = ms_last_r0_[(size_t)s]; if (r0 < 0) continue;
    const int a = ms_last_acc_[(size_t)s], p0 = ms_posr(s) - 1 - a;
    for (int k = 0; k <= a && m < BDR_B; ++k) { C[m] = r0 + k; C[16 + m] = p0 + k; C[32 + m] = s; ++m; }
  }
  if (!m) return;
  cudaMemcpyAsync(msd_tab_ + MSD_CROW, C, (size_t)48 * 4, cudaMemcpyHostToDevice, st_);
  if (!use_graph) { bdr_ctx_ms(m); return; }
  auto it = ms_cgraph_.find(m);
  if (it == ms_cgraph_.end()) {
    cudaGraph_t g = nullptr; cudaGraphExec_t ge = nullptr; cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal); bdr_ctx_ms(m); cudaStreamEndCapture(st_, &g);
    if (!g || cudaGraphInstantiate(&ge, g, 0) != cudaSuccess) throw std::runtime_error("ms_ctx_push: graph capture failed");
    cudaGraphDestroy(g); it = ms_cgraph_.emplace(m, ge).first;
  }
  cudaGraphLaunch(it->second, st_);
}
void Engine35::bdr_block_ms(int R, int ng, int J) {
  constexpr int D = 5120, FF = 17408;
  auto acc = [](DevTensor& t) { return reinterpret_cast<long long*>(t.part); };
  BdrMs X; X.tl = msd_tab_ + MSD_TL; X.pos = msd_tab_ + MSD_POS; X.grp = msd_tab_ + MSD_GRP; X.g_b0 = msd_tab_ + MSD_GB0; X.g_len = msd_tab_ + MSD_GLEN;
  X.g_slot = msd_tab_ + MSD_GSLOT; X.g_tok = msd_tab_ + MSD_GTOK; X.g_d0 = msd_tab_ + MSD_GD0; X.d_row = msd_tab_ + MSD_DROW; X.g_seed = msd_seed_; X.ng = ng;
  launch_bdr_block_ids_ms(d_toks_, 248070, bdr_.ids, R, X, st_);
  const uint16_t* emb = nullptr; const int* gids = nullptr; emb_src(bdr_.ids, R, emb, gids);
  launch_bdr_embed(emb, gids, bdr_.h, R, st_);
  for (int i = 0; i < 5; ++i) {
    DevTensor* L = bdr_.L[i];
    launch_bdr_a8n(bdr_.h, D, D, eps_, bdr_.ln1[i], bdr_.signs, bdr_.x1, bdr_.qx, bdr_.alpha, R, st_);
    bdr_gemv({&L[7]}, R);
    launch_bdr_dynconv_a8_ms(acc(L[7]), bdr_.us, L[7].tau, bdr_.dyn, bdr_.x1, bdr_.abase[i], bdr_.signs, bdr_.qx, bdr_.alpha, R, X.tl, st_);
    bdr_gemv({&L[0], &L[1], &L[2]}, R);
    launch_bdr_qkv_post_ms(acc(L[0]), acc(L[1]), acc(L[2]), bdr_.us, L[0].tau, L[1].tau, L[2].tau, bdr_.qn[i], bdr_.kn[i], X.pos, eps_, bdr_.yq, bdr_.yk, bdr_.yv, R, st_);
    X.rk = msd_rk_[i]; X.rv = msd_rv_[i];
    launch_bdr_attn_part_ms(bdr_.yq, bdr_.yk, bdr_.yv, bdr_.apart, X, st_);
    launch_bdr_attn_comb_a8(bdr_.apart, bdr_.signs, bdr_.qx, bdr_.alpha, R, st_);
    bdr_gemv({&L[3]}, R);
    launch_bdr_post_conv_res_ms(acc(L[3]), bdr_.us, L[3].tau, bdr_.dyn, bdr_.abase[i] + 2 * D, R, bdr_.h, X.tl, st_);
    launch_bdr_a8n(bdr_.h, D, D, eps_, bdr_.ln2[i], bdr_.signs, bdr_.x1, bdr_.qx, bdr_.alpha, R, st_);
    bdr_gemv({&L[8]}, R);
    launch_bdr_dynconv_a8_ms(acc(L[8]), bdr_.us, L[8].tau, bdr_.dyn, bdr_.x1, bdr_.mbase[i], bdr_.signs, bdr_.qx, bdr_.alpha, R, X.tl, st_);
    bdr_gemv({&L[4], &L[5]}, R);
    launch_bdr_glu_a8(acc(L[4]), acc(L[5]), bdr_.us, L[4].tau, L[5].tau, FF, bdr_.signs, bdr_.qx, bdr_.alpha, R, st_);
    bdr_gemv({&L[6]}, R);
    launch_bdr_post_conv_res_ms(acc(L[6]), bdr_.us, L[6].tau, bdr_.dyn, bdr_.mbase[i] + 2 * D, R, bdr_.h, X.tl, st_);
  }
  launch_bdr_a8n_rows(bdr_.h, D, D, eps_, bdr_.fnorm, bdr_.signs, bdr_.hf, bdr_.qx, bdr_.alpha, J, X.d_row, st_);   // the draft rows of all streams, gathered
  if (bdr_.sk_m > 0) {
    launch_bdr_shead(bdr_.hf, bdr_.sk_bt, bdr_.sk_a, bdr_.sk_as, bdr_.sk_w, bdr_.sk_ws, V_, bdr_.sk_m, bdr_.sk_grid, bdr_.sk_q, bdr_.sk_s, bdr_.sk_hist,
                     bdr_.sk_thr, bdr_.sk_ci, bdr_.sk_cv, bdr_.tval, bdr_.tidx, J, st_);
  } else {
    const bool sub = bdr_.sub_on && bdr_.nsub > 0; const DevTensor& HT = sub ? bdr_.hsub : head_; const int NV = sub ? bdr_.nsub : V_;
    GemvLaunch P{}; P.M = J; P.stage_bytes = 0; P.seg[0] = GemvSeg{HT.dev, reinterpret_cast<float*>(bdr_.hacc), 0}; P.n_seg = 1;
    P.n_ctas = (HT.dev.N / 64 + GEMV_WARPS - 1) / GEMV_WARPS; P.max_workers = HT.dev.n_workers;
    P.qx = bdr_.qx; P.alpha = bdr_.alpha; P.xsum = 1; P.us_out = bdr_.us; P.lno_cfg = bdr_lno_cfg();
    if (!lnord_eligible(P)) throw std::runtime_error("bdraft: head GEMV not LNORD-eligible");
    launch_lnord(P, st_);
    launch_bdr_post(bdr_.hacc, bdr_.us, HT.tau, NV, bdr_.lg, NV, J, st_);
    launch_bdr_topk16(bdr_.lg, NV, bdr_.tval, bdr_.tidx, J, bdr_.tcv, bdr_.tci, st_);
    if (sub) launch_bdr_map_ids(bdr_.tidx, bdr_.sub_ids, J * 16, st_);
  }
  launch_bdr_hproj(bdr_.hf, bdr_.hp, bdr_.hpv, J, st_);
  launch_bdr_select_ms(bdr_.hpv, bdr_.tval, bdr_.tidx, bdr_.pc, bdr_.sc, d_toks_, d_smp_, msd_tab_ + MSD_GCPL, X, st_);
}
void Engine35::ms_draft(int M, const int32_t* slots, const int32_t* toks, const int32_t* dev, int use_graph) {
  if (ms_ns_ < 1) throw std::runtime_error("ms_draft: ms_bind first");
  if (!bdr_.on || !msd_ok_ || !ms_drafter_) throw std::runtime_error("ms_draft: needs the drafter (load it before ms_bind, then ms_opt(1, 1))");
  if (M < 1 || M > MS_ROWS || M > HM_) throw std::runtime_error("ms_draft: 1..16 rows");
  if (!slots || !toks) throw std::runtime_error("ms_draft: no slot or token array");
  ms_carrier_check("ms_draft");
  const int ns = ms_ns_, ne = (int)ms_eng_.size();
  std::vector<int> r0((size_t)ns, -1), len((size_t)ns, 0);
  for (int r = 0; r < M; ++r) {
    const int s = slots[r];
    if (s < 0 || s >= ns) throw std::runtime_error("ms_draft: no such stream slot");
    if (s >= ne && ms_light_[(size_t)(s - ne)].out) throw std::runtime_error("ms_draft: slot " + std::to_string(s) + " was moved to the carrier (ms_unload); ms_load a stream into it first");
    if (r > 0 && slots[r - 1] == s) { ++len[(size_t)s]; continue; }
    if (r0[(size_t)s] >= 0) throw std::runtime_error("ms_draft: the rows of a stream must be next to each other");
    r0[(size_t)s] = r; len[(size_t)s] = 1;
    if (s >= ne) { const MsLight& X = ms_light_[(size_t)(s - ne)]; ms_check_first("ms_draft", s, X.filled, X.front, toks, r); }
  }
  for (int s = 0; s < ns; ++s) if (r0[(size_t)s] >= 0 && ms_posr(s) + len[(size_t)s] > max_ctx_) throw std::runtime_error("ms_draft: context overflow");
  if (ms_dtoks_) cudaStreamSynchronize(st_);                               // a second call without a pass in between: the staging memory is reused
  ms_open_ = false;                                                        // the pass before can no longer be committed
  replay_fence(); ++sh_epoch_;
  if (ms_ctx_pending_) { ms_ctx_push(use_graph); ms_ctx_pending_ = false; }
  int32_t* const T = msd_h_; std::memset(T, 0, (size_t)MSD_CROW * 4);
  int R = 0, ng = 0, J = 0;
  for (int r = 0; r < M;) {
    const int s = slots[r], L = len[(size_t)s];
    if (L >= 2 && (!dev || dev[r])) {
      T[MSD_GB0 + ng] = R; T[MSD_GLEN + ng] = L; T[MSD_GSLOT + ng] = s; T[MSD_GTOK + ng] = r; T[MSD_GD0 + ng] = J;
      // the stream's sampling, as bdraft_step sets it for this engine's own drafts: its seed, and its draft temperature when it
      // samples with sampler 3 (else -1: the drafts are the drafter's argmax)
      const MsSmp& z = ms_smpr(s); msd_hseed_[ng] = z.p.seed; T[MSD_GCPL + ng] = (z.on && z.p.version == 3) ? bdr_.cpl_pm : -1;
      for (int k = 0; k < L; ++k) { T[MSD_TL + R] = k; T[MSD_POS + R] = ms_posr(s) + k; T[MSD_GRP + R] = ng; if (k) T[MSD_DROW + J++] = R; ++R; }
      ++ng;
    }
    r += L;
  }
  std::memcpy(h_pin_ + PIN_IDS, toks, (size_t)M * 4);
  cudaMemcpyAsync(d_toks_, h_pin_ + PIN_IDS, (size_t)M * 4, cudaMemcpyHostToDevice, st_);
  ms_dlay_.assign(slots, slots + M); ms_dtoks_ = true;
  if (ng) {
    cudaMemcpyAsync(msd_tab_, T, (size_t)MSD_CROW * 4, cudaMemcpyHostToDevice, st_);
    cudaMemcpyAsync(msd_seed_, msd_hseed_, (size_t)16 * 8, cudaMemcpyHostToDevice, st_);
    if (!use_graph) bdr_block_ms(R, ng, J);
    else {
      const int key = (R * 32 + ng) * 32 + J; auto it = ms_dgraph_.find(key);
      if (it == ms_dgraph_.end()) {
        cudaGraph_t g = nullptr; cudaGraphExec_t ge = nullptr; cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal); bdr_block_ms(R, ng, J); cudaStreamEndCapture(st_, &g);
        if (!g || cudaGraphInstantiate(&ge, g, 0) != cudaSuccess) throw std::runtime_error("ms_draft: graph capture failed");
        cudaGraphDestroy(g); it = ms_dgraph_.emplace(key, ge).first;
      }
      cudaGraphLaunch(it->second, st_);
    }
  }
  const cudaError_t e = cudaGetLastError(); if (e != cudaSuccess) throw std::runtime_error(std::string("ms_draft: ") + cudaGetErrorString(e));
}

void Engine35::run_pass(int M, bool commit, int head_mode, bool topk, bool nll, bool use_graph) {
  replay_fence(); ++sh_epoch_;
  if (!commit) last_keep_ = (opt_kconv_ && M <= HM_) ? 1 : 0;          // what layer() does; the commit replay must match it
  if (!use_graph || tp_size_ > 1) { pass_body(M, commit, nlayers_, head_mode, topk, nll, false); return; }
  const int key = M * 64 + (commit ? 32 : 0) + head_mode * 4 + (topk ? 2 : 0) + (nll ? 1 : 0) + (opt_kconv_ ? (1 << 30) : 0)
                  + (wk_pass(M, commit, head_mode) ? (1 << 29) : 0) + ((!commit && decl_nc_ > 0) ? (decl_nc_ << 20) : 0) + (atx_ ? (1 << 28) : 0) + (smp_ ? (1 << 27) : 0); auto it = pgraph_.find(key);
  const bool rd = commit && M > HM_;                                     // a pass of a read (its graphs are kept LRU, read_graph_room)
  if (it == pgraph_.end()) {
    if (rd) read_graph_room();
    cudaGraph_t g; cudaGraphExec_t ge; cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal); pass_body(M, commit, nlayers_, head_mode, topk, nll, false);
    cudaStreamEndCapture(st_, &g);
    if (cudaGraphInstantiate(&ge, g, 0) != cudaSuccess) throw std::runtime_error("Engine35: graph instantiate failed");
    cudaGraphDestroy(g); it = pgraph_.emplace(key, ge).first;
  }
  if (rd) pg_use_[key] = ++pg_tick_;
  cudaGraphLaunch(it->second, st_);
}
// Room for one more graph of a read pass: when kReadGraphs are kept, the one used longest ago is destroyed.  A server reads prompts of
// every length, one graph per length, and without a bound their GPU memory grows for hours.  A graph made again replays the same
// kernels with the same arguments: only its capture is paid again.  Keys whose graph was dropped elsewhere are forgotten first.
void Engine35::read_graph_room() {
  for (auto u = pg_use_.begin(); u != pg_use_.end();) u = pgraph_.count(u->first) ? std::next(u) : pg_use_.erase(u);
  if ((int)pg_use_.size() < kReadGraphs) return;
  auto old = pg_use_.begin();
  for (auto u = pg_use_.begin(); u != pg_use_.end(); ++u) if (u->second < old->second) old = u;
  const auto g = pgraph_.find(old->first);
  cudaStreamSynchronize(st_);                                            // its last launch has ended (a read waits for each pass anyway)
  cudaGraphExecDestroy(g->second); pgraph_.erase(g); pg_use_.erase(old);
}
void Engine35::upload_rows(const int32_t* ids, int M, const int32_t* targets) {
  std::memcpy(h_pin_ + PIN_IDS, ids, (size_t)M * 4); cudaMemcpyAsync(d_toks_, h_pin_ + PIN_IDS, (size_t)M * 4, cudaMemcpyHostToDevice, st_);
  if (targets) { std::memcpy(h_pin_ + PIN_TG, targets, (size_t)M * 4); cudaMemcpyAsync(d_target8_, h_pin_ + PIN_TG, (size_t)M * 4, cudaMemcpyHostToDevice, st_); }
  launch_set_int(d_pos_, pos_, st_);
  if (peer_) {
    DevGuard g(peer_->dev_id_);
    peer_->pos_ = pos_;
    peer_->upload_rows(ids, M, targets);
  }
}
int Engine35::prefill(const int32_t* ids,int n) {
  if (n<1 || pos_+n>max_ctx_) throw std::runtime_error("prefill: context overflow");
  if(!loop_.on && layer_rows_>0 && n>=1024 && !mtp_.on && !visual_on_ && xsm_ && !xsm_part_ && !kz_ && atx_ && !kskip_ && layer_prepare())
    return prefill_vsp(ids,n);
  return prefill_chunks(ids,n);
}





bool Engine35::layer_prepare() {
  
  
  if (layer_ready_) return !(bdr_.on && cap_ && !tc_dq_);
  if (layer_unavailable_ || !g6_.weights) return false;
  size_t extra=0;
  for (Q35Layer& Y:L_) {
    std::vector<DevTensor*> ts=Y.full ? std::vector<DevTensor*>{&Y.q,&Y.k,&Y.v,&Y.o,&Y.gate,&Y.up,&Y.down}
                                      : std::vector<DevTensor*>{&Y.qkv,&Y.z,&Y.out,&Y.gate,&Y.up,&Y.down};
    size_t sum=0,big=0;
    for (auto* t:ts) { const auto& d=t->dev;
      if (!d.lno || !d.lut8 || d.tile_k || d.group_worker || d.N%16 || d.Kc%512 || (d.k_default!=4 && d.k_default!=6 && d.k_default!=8 && d.k_default!=10)) {
        layer_unavailable_=true; return false;
      }
      size_t z=(size_t)d.N*d.Kc;sum+=z;big=std::max(big,z);
    }
    if (big>g6_.weight_bytes) {layer_unavailable_=true;return false;}
    extra=std::max(extra,sum-big);
  }
  const int ncap=bdr_.on && cap_ ? (int)cap_layers_.size() : 0;
  if(ncap && ncap!=5){layer_unavailable_=true;return false;}
  const size_t capbytes=(size_t)ncap*2048*(H_+(H_/512)*4);
  const size_t rowbytes=(size_t)H_*7+(H_/512)*4+Q35_SST*4+4;
  const size_t nbbytes=(size_t)PM_*(conv_dim_*2+z_dim_*8+2*ngk_*Q35_GD*4+ngv_*Q35_GD*4+2*ngv_*4);
  size_t free=0,total=0; if(cudaMemGetInfo(&free,&total)!=cudaSuccess) throw std::runtime_error("layer memory query failed");
  const size_t margin = q35_prefill_v2() ? ((size_t)384 << 20) : ((size_t)1 << 30);
  int sc=std::max(PM_*2,layer_rows_);sc=((sc+PM_-1)/PM_)*PM_;
  const bool ovl_req = (tp_size_ == 1) && (ovl_ != 0);
  bool overlap=ovl_req, cache_w=true; size_t need=0;
  while (true) {
    need=(cache_w?extra:0)+capbytes+rowbytes*sc+(overlap?nbbytes:0);
    if(free>margin && need<=free-margin) break;
    if(sc>PM_*2) {sc=std::max(PM_*2,(sc/2/PM_)*PM_);continue;}
    if(overlap) {overlap=false;continue;}
    if(q35_prefill_v2() && cache_w) {cache_w=false;sc=PM_;continue;}
    layer_unavailable_=true;
    std::fprintf(stderr,"[q35_layer] capacity fallback; no context reduction\n");return false;
  }
  DevMemScope dm_scope(this);
  if (cache_w) { layer_weights_=dz35<uint4>(extra); layer_weight_bytes_=extra; }
  else { layer_weights_=nullptr; layer_weight_bytes_=0; }
  tc_h_=dz35<float>((size_t)sc*H_*4);tc_xn_=dz35<uint16_t>((size_t)sc*H_*2);
  tc_qx_=dz35<int8_t>((size_t)sc*H_);tc_al_=dz35<float>((size_t)sc*(H_/512)*4);
  tc_S_=dz35<float>((size_t)sc*Q35_SST*4);tc_ids_=dz35<int>((size_t)sc*4);tc_rows_=sc;
  if(ncap){tc_dq_=dz35<int8_t>((size_t)ncap*2048*H_);tc_da_=dz35<float>((size_t)ncap*2048*(H_/512)*4);}
  ovl_=overlap?1:0;
  if(ovl_req) {
    int lo=0,hi=0;cudaDeviceGetStreamPriorityRange(&lo,&hi);cudaStreamCreateWithPriority(&nb_st_,cudaStreamNonBlocking,hi);
    for(int i=0;i<2;++i){cudaEventCreateWithFlags(&nb_e1_[i],cudaEventDisableTiming);cudaEventCreateWithFlags(&nb_e2_[i],cudaEventDisableTiming);}
    nb_pmx_[0]=pmix_big_;nb_z_[0]=z_;nb_cq_[0]=gq_;nb_ck_[0]=gk_;nb_cv_[0]=gv_;nb_cb_[0]=gbeta_;nb_cg_[0]=gg_;nb_core_[0]=core_;
  }
  if(overlap) {
    const size_t R=(size_t)PM_;
    nb_pmx_[1]=dz35<uint16_t>(R*conv_dim_*2);nb_z_[1]=dz35<float>(R*z_dim_*4);
    nb_cq_[1]=dz35<float>(R*ngk_*Q35_GD*4);nb_ck_[1]=dz35<float>(R*ngk_*Q35_GD*4);
    nb_cv_[1]=dz35<float>(R*z_dim_*4);nb_cb_[1]=dz35<float>(R*ngv_*4);nb_cg_[1]=dz35<float>(R*ngv_*4);
    nb_core_[1]=dz35<float>(R*z_dim_*4);nb_rows_=PM_;
  }
  layer_ready_=true;
  if (peer_) {
    bool pok = false;
    { DevGuard g(peer_->dev_id_); pok = peer_->layer_prepare(); }
    if (!pok) { layer_unavailable_ = true; layer_ready_ = false; return false; }
    tc_rows_ = std::min(tc_rows_, peer_->tc_rows_);
    peer_->tc_rows_ = tc_rows_;
  }
  std::fprintf(stderr,"[q35_layer] rows=%d overlap=%d cache_w=%d extra=%zu bytes\n",tc_rows_,ovl_,cache_w?1:0,need);
  return true;
}
void Engine35::layer_decode(int l) {
  g6_.cached.clear();
  if (!layer_weights_) return;
  auto& Y=L_[l];
  std::vector<DevTensor*> ts=Y.full ? std::vector<DevTensor*>{&Y.q,&Y.k,&Y.v,&Y.o,&Y.gate,&Y.up,&Y.down}
                                    : std::vector<DevTensor*>{&Y.qkv,&Y.z,&Y.out,&Y.gate,&Y.up,&Y.down};
  auto largest=*std::max_element(ts.begin(),ts.end(),[](auto* a,auto* b){return (size_t)a->dev.N*a->dev.Kc<(size_t)b->dev.N*b->dev.Kc;});
  size_t off=0;
  for(auto* t:ts) {
    uint4* dst=t==largest?g6_.weights:reinterpret_cast<uint4*>(reinterpret_cast<char*>(layer_weights_)+off);
    if(t!=largest)off+=(size_t)t->dev.N*t->dev.Kc;
    if(off>layer_weight_bytes_)throw std::runtime_error("layer decoded storage overflow");
    q35_g6_decode(t->dev,dst,st_);g6_.cached[t->dev.lno]=dst;
  }
}
void Engine35::gdn_a(int l, int M, int b, const uint16_t* prev) {
  Q35Layer& Y = L_[l];
  Q35AbArgs AB{xn_, Y.wb, Y.wa, M, pab_big_};
  if (xsmc_) { AB.S = S_; AB.eps = eps_; }
  launch_q35_ab(AB, st_);
  gemv({&Y.qkv, &Y.z}, M, true);
  if (tq_qx_) { qx_ = scr_qx_; alpha_ = scr_al_; }                      
  { Q35MixArgs X{pt(Y.qkv, M), pt(Y.z, M), Y.qkv.tau, Y.z.tau, nwk(Y.qkv, M), nwk(Y.z, M), Y.qkv.signs_out, Y.z.signs_out, M, nb_pmx_[b], nb_z_[b]};
    if (xsmc_) X.xsm = Q35Xsm{us_, S_, eps_, nmode(M, true)};
    if (pf_on(1, M)) X.pf = pf_of({&Y.out}, -1.0);
    launch_q35_mix(X, st_); }
  const Q35ConvArgs CA{nb_pmx_[b], Y.conv, prev ? const_cast<uint16_t*>(prev) : Y.hist, pab_big_, Y.A_log, Y.dt_bias, M, M,
                       nb_cq_[b], nb_ck_[b], nb_cv_[b], nb_cb_[b], nb_cg_[b]};
  launch_q35_conv(CA, st_);
}

void Engine35::gdn_s(int l, int M, int b, bool allow_chunk) {
  Q35Layer& Y = L_[l];
  Q35StateArgs SA{nb_cq_[b], nb_ck_[b], nb_cv_[b], nb_cb_[b], nb_cg_[b], Y.S, M, M, nb_core_[b], nb_pmx_[b], Y.hist};
  if (allow_chunk && M >= 64 && M <= Pmax_) { SA.wy_w = wy_w_; SA.wy_u = wy_u_; SA.wy_a = wy_a_; }
  launch_q35_state_nb(SA, nb_st_);
}

void Engine35::gdn_b(int l, int M, int b) {
  Q35Layer& Y = L_[l];
  if (tq_qx_) { qx_ = scr_qx_; alpha_ = scr_al_; }
  launch_q35_gdn_out(Q35GdnOutArgs{nb_core_[b], nb_z_[b], Y.gnorm, eps_, M, Y.out.signs_in, qx_, alpha_, lo_now_ ? 1 : 0}, st_);
  if (pf_on(4, M)) next_pf_ = pf_of({&Y.gate, &Y.up}, l2pf_mb_[0]);
  gemv_res(Y.out, M, Y.ln2, Y.gate.signs_in, nullptr);
  if (flow_ok(M)) { flow_mlp(Y, M, l); return; }
  mlp_block(Y, M, false);
  if (l + 1 < nlayers_ && pf_on(16, M)) { const Q35Layer& Nx = L_[l + 1]; next_pf_ = Nx.full ? pf_of({&Nx.q, &Nx.k}, l2pf_mb_[2]) : pf_of({&Nx.qkv, &Nx.z}, l2pf_mb_[2]); }
  if (l + 1 < nlayers_) { const Q35Layer& Nx = L_[l + 1]; gemv_res(Y.down, M, Nx.ln1, Nx.full ? Nx.q.signs_in : Nx.qkv.signs_in, Nx.full ? nullptr : xn_); }
  else gemv_res(Y.down, M, fnorm_, head_.signs_in, mtp_.on ? xn_ : nullptr);
}
int Engine35::prefill_vsp(const int32_t* ids, int n, int32_t* prediction, int32_t* top_ids, float* top_vals, const uint8_t* keep) {
  if (n < 1 || pos_ + n > max_ctx_) throw std::runtime_error("prefill_vsp: context overflow");
  replay_fence(); ++sh_epoch_;
  const int SC = peer_ ? std::min(tc_rows_, peer_->tc_rows_) : tc_rows_, G0 = H_ / 512;
  const int ncap=(bdr_.on && cap_) ? (int)cap_layers_.size() : 0;
  const int TW=ncap ? std::min(2048,n) : 0;
  struct ScopedVspBind {
    struct Saved {
      float* h = nullptr;
      uint16_t* xn = nullptr;
      float* S = nullptr;
      int8_t* qx = nullptr;
      float* alpha = nullptr;
      int8_t* scr_qx = nullptr;
      float* scr_al = nullptr;
      const int8_t* dctx_q = nullptr;
      const float* dctx_a = nullptr;
    };
    Engine35* e = nullptr;
    Saved self{};
    Saved peer{};
    bool has_peer = false;
    int pdl_rows = 1;

    static Saved capture(Engine35* eng) noexcept {
      Saved s{eng->h_, eng->xn_, eng->S_, eng->qx_, eng->alpha_,
              eng->scr_qx_, eng->scr_al_, eng->dctx_q_, eng->dctx_a_};
      eng->scr_qx_ = eng->qx_;
      eng->scr_al_ = eng->alpha_;
      eng->fa2_sc_layer_ = -1;
      eng->fa2_sc_rot_end_ = 0;
      return s;
    }

    static void restore(Engine35* eng, const Saved& s) noexcept {
      eng->h_ = s.h;
      eng->xn_ = s.xn;
      eng->S_ = s.S;
      eng->qx_ = s.qx;
      eng->alpha_ = s.alpha;
      eng->scr_qx_ = s.scr_qx;
      eng->scr_al_ = s.scr_al;
      eng->tq_qx_ = nullptr;
      eng->tq_al_ = nullptr;
      eng->dctx_q_ = s.dctx_q;
      eng->dctx_a_ = s.dctx_a;
      eng->xsmc_ = false;
      eng->wk_now_ = false;
      eng->lo_now_ = false;
      eng->in2_ = false;
      eng->pf2_live_ = false;
      eng->host_pos_ = -1;
      eng->fa2_sc_layer_ = -1;
      eng->fa2_sc_rot_end_ = 0;
      eng->g6_.cached.clear();
    }

    static void bind_view(Engine35* eng, int s0, int m, int G0) noexcept {
      g_pdl_rows = m;
      eng->xsmc_ = true;
      eng->wk_now_ = false;
      eng->lo_now_ = false;
      eng->in2_ = false;
      eng->pf2_live_ = false;
      eng->h_ = eng->tc_h_ + (size_t)s0 * eng->H_;
      eng->xn_ = eng->tc_xn_ + (size_t)s0 * eng->H_;
      eng->S_ = eng->tc_S_ + (size_t)s0 * Q35_SST;
      eng->tq_qx_ = eng->tc_qx_ + (size_t)s0 * eng->H_;
      eng->tq_al_ = eng->tc_al_ + (size_t)s0 * G0;
      eng->qx_ = eng->tq_qx_;
      eng->alpha_ = eng->tq_al_;
    }

    static void bind_head(Engine35* eng, int s, int G0) noexcept {
      eng->qx_ = eng->tc_qx_ + (size_t)s * eng->H_;
      eng->alpha_ = eng->tc_al_ + (size_t)s * G0;
      eng->S_ = eng->tc_S_ + (size_t)s * Q35_SST;
    }

    static void bind_scratch_head(Engine35* eng, float* S_orig) noexcept {
      eng->qx_ = eng->scr_qx_;
      eng->alpha_ = eng->scr_al_;
      eng->S_ = S_orig;
    }

    explicit ScopedVspBind(Engine35* eng) noexcept
        : e(eng), self(capture(eng)), has_peer(eng->peer_ != nullptr), pdl_rows(g_pdl_rows) {
      if (has_peer) peer = capture(eng->peer_.get());
    }
    ScopedVspBind(const ScopedVspBind&) = delete;
    ScopedVspBind& operator=(const ScopedVspBind&) = delete;
    ScopedVspBind(ScopedVspBind&&) = delete;
    ScopedVspBind& operator=(ScopedVspBind&&) = delete;
    ~ScopedVspBind() noexcept {
      restore(e, self);
      if (has_peer && e->peer_) restore(e->peer_.get(), peer);
      g_pdl_rows = pdl_rows;
    }
  } vsp_bind(this);
  float* const S_scr = vsp_bind.self.S;
  float* const pS_scr = vsp_bind.peer.S;
  const char* e_gdn = std::getenv("YSKN_Q35_PF_CHUNK_GDN");
  const int gdn_mode = (e_gdn && e_gdn[0]) ? std::atoi(e_gdn) : 1; // 0=off, 1=unoverlapped-only, 2=sequential-chunk
  const int pos0 = pos_; int last_m = 0;
  for (int r0 = 0; r0 < n; r0 += SC) {
    const int nsc = std::min(SC, n - r0), nsub = (nsc + PM_ - 1) / PM_;
    const int per = top_ids ? PM_ : std::min(PM_, ((nsc + nsub - 1) / nsub + 63) / 64 * 64);
    const int ns_chk = (nsc + per - 1) / per;
    const int tail_m = nsc - (ns_chk - 1) * per;
    cudaStreamSynchronize(st_);                                          
    if (cudaMemcpy(tc_ids_, ids + r0, (size_t)nsc * 4, cudaMemcpyHostToDevice) != cudaSuccess) throw std::runtime_error("prefill_vsp: id upload");
    if (peer_) {
      DevGuard g(peer_->dev_id_);
      cudaStreamSynchronize(peer_->st_);
      if (cudaMemcpy(peer_->tc_ids_, ids + r0, (size_t)nsc * 4, cudaMemcpyHostToDevice) != cudaSuccess) throw std::runtime_error("prefill_vsp: peer id upload");
    }
    const bool nb_go = (tp_size_ == 1) && !(gdn_mode == 2 && wy_w_) && ovl_ && nb_rows_ >= per && kskip_ == 0 && per > 64 && tail_m >= 64 && nsub >= 2 && pmix_big_;
    const bool nb_z_go = (tp_size_ == 1) && !(gdn_mode == 2 && wy_w_) && q35_prefill_v2() && nb_st_ && kskip_ == 0 && nsub == 1 && nsc > xw_rows_ && pmix_big_;
    auto cap_rows = [&](int l, int s0, int m) {
      for (int k = 0; k < ncap; ++k) if (cap_layers_[k] == l) {        
        const int g0 = r0 + s0, a = std::max(g0, n - TW), b = std::min(g0 + m, n);
        if(b>a)launch_q35_capture_a8(h_+(size_t)(a-g0)*H_,k,a-(n-TW),ncap,bdr_.signs,tc_dq_,tc_da_,b-a,st_);
      } };
    for (int l = 0; l < nlayers_; ++l) {
      layer_decode(l);
      if (peer_) { DevGuard g(peer_->dev_id_); peer_->layer_decode(l); }
      if (nb_z_go && !L_[l].full) {
        Q35Layer& Y = L_[l];
        const int m = nsc;
        launch_set_int(d_pos_, pos_, st_);
        ScopedVspBind::bind_view(this, 0, m, G0);
        if (l == 0) {
          cudaMemcpyAsync(d_toks_, tc_ids_, (size_t)m * 4, cudaMemcpyDeviceToDevice, st_);
          res_norm(nullptr, m, Y.ln1, Y.qkv.signs_in, xn_);
        }
        Q35AbArgs AB{xn_, Y.wb, Y.wa, m, pab_big_};
        AB.S = S_; AB.eps = eps_;
        launch_q35_ab(AB, st_);
        gemv({&Y.qkv}, m, true);
        {
          Q35MixArgs X{pt(Y.qkv, m), nullptr, Y.qkv.tau, nullptr, nwk(Y.qkv, m), 0, Y.qkv.signs_out, nullptr, m, nb_pmx_[0], nullptr};
          X.xsm = Q35Xsm{us_, S_, eps_, nmode(m, true)};
          launch_q35_mix(X, st_);
        }
        const Q35ConvArgs CA{nb_pmx_[0], Y.conv, Y.hist, pab_big_, Y.A_log, Y.dt_bias, m, m,
                             nb_cq_[0], nb_ck_[0], nb_cv_[0], nb_cb_[0], nb_cg_[0]};
        launch_q35_conv(CA, st_);
        cudaEventRecord(nb_e1_[0], st_);
        cudaStreamWaitEvent(nb_st_, nb_e1_[0], 0);
        gdn_s(l, m, 0, gdn_mode != 0);
        cudaEventRecord(nb_e2_[0], nb_st_);
        gemv({&Y.z}, m, true);
        qx_ = scr_qx_; alpha_ = scr_al_;
        {
          Q35MixArgs XZ{nullptr, pt(Y.z, m), nullptr, Y.z.tau, 0, nwk(Y.z, m), nullptr, Y.z.signs_out, m, nullptr, nb_z_[0]};
          XZ.xsm = Q35Xsm{us_, S_, eps_, nmode(m, true)};
          launch_q35_mix(XZ, st_);
        }
        cudaStreamWaitEvent(st_, nb_e2_[0], 0);
        gdn_b(l, m, 0);
        cap_rows(l, 0, m);
        last_m = m;
        continue;
      }
      if (nb_go && !L_[l].full) {                                      
        const int ns = (nsc + per - 1) / per;
        auto sub_m = [&](int i) { return std::min(per, nsc - i * per); };
        auto views = [&](int i) {
          const int s0 = i * per, m = sub_m(i);
          launch_set_int(d_pos_, pos_ + s0, st_);
          ScopedVspBind::bind_view(this, s0, m, G0); };
        auto part_a = [&](int i) {
          const int s0 = i * per, m = sub_m(i);
          views(i);
          if (l == 0) { cudaMemcpyAsync(d_toks_, tc_ids_ + s0, (size_t)m * 4, cudaMemcpyDeviceToDevice, st_);
                        const Q35Layer& L0 = L_[0]; res_norm(nullptr, m, L0.ln1, L0.full ? L0.q.signs_in : L0.qkv.signs_in, L0.full ? nullptr : xn_); }
          gdn_a(l, m, i & 1, i > 0 ? nb_pmx_[(i - 1) & 1] + (size_t)(sub_m(i - 1) - 3) * Q35_CONV : nullptr);
          cudaEventRecord(nb_e1_[i & 1], st_); };
        part_a(0);
        cudaStreamWaitEvent(nb_st_, nb_e1_[0], 0);
        gdn_s(l, sub_m(0), 0, false);
        cudaEventRecord(nb_e2_[0], nb_st_);
        for (int i = 0; i < ns; ++i) {
          const int s0 = i * per, m = sub_m(i);
          if (i + 1 < ns) {
            part_a(i + 1);
            const int nb = (i + 1) & 1;
            cudaStreamWaitEvent(nb_st_, nb_e1_[nb], 0);
            gdn_s(l, sub_m(i + 1), nb, false);
            cudaEventRecord(nb_e2_[nb], nb_st_);
          }
          cudaStreamWaitEvent(st_, nb_e2_[i & 1], 0);
          views(i); gdn_b(l, m, i & 1);
          cap_rows(l, s0, m);
          last_m = m;
        }
        continue;
      }
      for (int s0 = 0; s0 < nsc; s0 += per) {
        const int m = std::min(per, nsc - s0);
        host_pos_ = pos_ + s0;
        launch_set_int(d_pos_, pos_ + s0, st_);
        ScopedVspBind::bind_view(this, s0, m, G0);
        if (l == 0) {                                                    
          cudaMemcpyAsync(d_toks_, tc_ids_ + s0, (size_t)m * 4, cudaMemcpyDeviceToDevice, st_);
          const Q35Layer& L0 = L_[0]; res_norm(nullptr, m, L0.ln1, L0.full ? L0.q.signs_in : L0.qkv.signs_in, L0.full ? nullptr : xn_);
        }
        if (peer_) {
          DevGuard g(peer_->dev_id_);
          peer_->host_pos_ = pos_ + s0;
          launch_set_int(peer_->d_pos_, pos_ + s0, peer_->st_);
          ScopedVspBind::bind_view(peer_.get(), s0, m, G0);
          if (l == 0) {
            cudaMemcpyAsync(peer_->d_toks_, peer_->tc_ids_ + s0, (size_t)m * 4, cudaMemcpyDeviceToDevice, peer_->st_);
            const Q35Layer& P0 = peer_->L_[0]; peer_->res_norm(nullptr, m, P0.ln1, P0.full ? P0.q.signs_in : P0.qkv.signs_in, P0.full ? nullptr : peer_->xn_);
          }
        }
        layer(l, m, m);
        cap_rows(l, s0, m);
        last_m = m;
      }
    }
    g6_.cached.clear();
    if (peer_) peer_->g6_.cached.clear();
    if (top_ids) {
      // All body rows are retained. Emit exactly the same per-row heads on the original sampling-position grid.
      for (int s = 0; s < nsc; s += PM_) {
        const int m = std::min(PM_, nsc - s), dest = r0 + s;
        ScopedVspBind::bind_head(this, s, G0);
        if (peer_) ScopedVspBind::bind_head(peer_.get(), s, G0);
        int count = m;
        if (keep) {
          int selected = 0;
          for (int j = 0; j < m; ++j)
            if (keep[dest + j] || j == m - 1) h_pin_[PIN_IDS + selected++] = j;
          // Keep the contiguous launch when the gather would save too few rows.
          if (selected <= m - m / 8) count = selected;
        }
        if (count < m) {
          cudaMemcpyAsync(d_toks_, h_pin_ + PIN_IDS, (size_t)count * sizeof(int), cudaMemcpyHostToDevice, st_);
          launch_prompt_head_rows({d_toks_, qx_, alpha_, S_, scr_qx_, scr_al_, S_scr, count, H_, Q35_SST}, st_);
          ScopedVspBind::bind_scratch_head(this, S_scr);
          if (peer_) {
            DevGuard g(peer_->dev_id_);
            cudaMemcpyAsync(peer_->d_toks_, h_pin_ + PIN_IDS, (size_t)count * sizeof(int), cudaMemcpyHostToDevice, peer_->st_);
            launch_prompt_head_rows({peer_->d_toks_, peer_->qx_, peer_->alpha_, peer_->S_, peer_->scr_qx_, peer_->scr_al_, pS_scr, count, H_, Q35_SST}, peer_->st_);
            ScopedVspBind::bind_scratch_head(peer_.get(), pS_scr);
          }
        }
        // Only the last sample is consumed. Its depth is unchanged by the gather.
        launch_set_int(d_pos_, pos_ + s + m - count, st_);
        if (peer_) { DevGuard g(peer_->dev_id_); launch_set_int(peer_->d_pos_, pos_ + s + m - count, peer_->st_); }
        g_pdl_rows = std::min(HM_, count);
        head_all_rows(count, true, false);
        cudaMemcpyAsync(h_pin_ + PIN_AM, d_next8_, (size_t)count * sizeof(int), cudaMemcpyDeviceToHost, st_);
        cudaMemcpyAsync(h_pin_ + PIN_TI, top_idx_, (size_t)count * 8 * sizeof(int), cudaMemcpyDeviceToHost, st_);
        cudaMemcpyAsync(h_pinf_ + PINF_TV, top_val_, (size_t)count * 8 * sizeof(float), cudaMemcpyDeviceToHost, st_);
        if (cudaStreamSynchronize(st_) != cudaSuccess) throw std::runtime_error("prefill_vsp: prompt head transfer failed");
        if (count < m) {
          for (int j = 0; j < count; ++j) {
            const int row = dest + h_pin_[PIN_IDS + j];
            prediction[row] = h_pin_[PIN_AM + j];
            std::copy_n(h_pin_ + PIN_TI + (size_t)j * 8, 8, top_ids + (size_t)row * 8);
            std::copy_n(h_pinf_ + PINF_TV + (size_t)j * 8, 8, top_vals + (size_t)row * 8);
          }
        } else {
          std::copy_n(h_pin_ + PIN_AM, m, prediction + dest);
          std::copy_n(h_pin_ + PIN_TI, (size_t)m * 8, top_ids + (size_t)dest * 8);
          std::copy_n(h_pinf_ + PINF_TV, (size_t)m * 8, top_vals + (size_t)dest * 8);
        }
        last_m = count;
      }
    } else if (r0 + nsc == n) { g_pdl_rows = 1; head_slice(last_m - 1, 1, false, false, false); }
    xsmc_ = false;
    pos_ += nsc;
    if (peer_) { peer_->xsmc_ = false; peer_->pos_ = pos_; }
  }
  if(TW){dctx_q_=tc_dq_;dctx_a_=tc_da_;bdraft_ctx(0,TW,pos0+n-TW);dctx_q_=nullptr;dctx_a_=nullptr;}
  cudaMemcpyAsync(h_pin_ + PIN_AM, d_next8_ + last_m - 1, 4, cudaMemcpyDeviceToHost, st_);
  cudaStreamSynchronize(st_);
  const int next = h_pin_[PIN_AM];
  h_pin_[PIN_IDS] = next; cudaMemcpyAsync(d_toks_, h_pin_ + PIN_IDS, 4, cudaMemcpyHostToDevice, st_); launch_set_int(d_pos_, pos_, st_); cudaStreamSynchronize(st_);
  if (peer_) {
    DevGuard g(peer_->dev_id_);
    peer_->pos_ = pos_;
    cudaMemcpyAsync(peer_->d_toks_, h_pin_ + PIN_IDS, 4, cudaMemcpyHostToDevice, peer_->st_);
    launch_set_int(peer_->d_pos_, pos_, peer_->st_);
    cudaStreamSynchronize(peer_->st_);
  }
  const cudaError_t e = cudaGetLastError(); if (e != cudaSuccess) throw std::runtime_error(std::string("prefill_vsp: ") + cudaGetErrorString(e));
  last_M_ = 0; pre_committed_ = false;
  return next;
}
void Engine35::nll_layer(const int32_t* ids, int n, float* out) {
  if (n < 2) return;
  const int r = n - 1;
  if (smp_ || !layer_prepare() || r>tc_rows_) throw std::runtime_error("nll_layer: needs one supported super-chunk and greedy heads");
  prefill_vsp(ids, r);
  const int G0 = H_ / 512;
  struct ScopedNllBind {
    Engine35* e;
    int8_t* qx;
    float* al;
    float* S;
    int8_t* pqx;
    float* pal;
    float* pS;
    explicit ScopedNllBind(Engine35* eng) noexcept
        : e(eng),
          qx(eng->qx_),
          al(eng->alpha_),
          S(eng->S_),
          pqx(eng->peer_ ? eng->peer_->qx_ : nullptr),
          pal(eng->peer_ ? eng->peer_->alpha_ : nullptr),
          pS(eng->peer_ ? eng->peer_->S_ : nullptr) {}
    ScopedNllBind(const ScopedNllBind&) = delete;
    ScopedNllBind& operator=(const ScopedNllBind&) = delete;
    ScopedNllBind(ScopedNllBind&&) = delete;
    ScopedNllBind& operator=(ScopedNllBind&&) = delete;
    ~ScopedNllBind() noexcept {
      e->qx_ = qx;
      e->alpha_ = al;
      e->S_ = S;
      e->xsmc_ = false;
      e->in2_ = false;
      e->lo_now_ = false;
      e->wk_now_ = false;
      g_pdl_rows = 1;
      if (e->peer_) {
        e->peer_->qx_ = pqx;
        e->peer_->alpha_ = pal;
        e->peer_->S_ = pS;
        e->peer_->xsmc_ = false;
      }
    }
  } nll_bind(this);
  xsmc_ = true; in2_ = false; lo_now_ = false; wk_now_ = false;
  for (int c = 0; c < r; c += HM_) {
    const int rows = std::min(HM_, r - c);
    g_pdl_rows = rows;
    qx_ = tc_qx_ + (size_t)c * H_; alpha_ = tc_al_ + (size_t)c * G0; S_ = tc_S_ + (size_t)c * Q35_SST;
    std::memcpy(h_pin_ + PIN_TG, ids + c + 1, (size_t)rows * 4); cudaMemcpyAsync(d_target8_, h_pin_ + PIN_TG, (size_t)rows * 4, cudaMemcpyHostToDevice, st_);
    if (peer_) {
      DevGuard g(peer_->dev_id_);
      peer_->qx_ = peer_->tc_qx_ + (size_t)c * H_; peer_->alpha_ = peer_->tc_al_ + (size_t)c * G0; peer_->S_ = peer_->tc_S_ + (size_t)c * Q35_SST;
      cudaMemcpyAsync(peer_->d_target8_, h_pin_ + PIN_TG, (size_t)rows * 4, cudaMemcpyHostToDevice, peer_->st_);
    }
    head_slice(0, rows, false, false, true);
    cudaMemcpyAsync(h_pinf_ + PINF_NLL, d_nll8_, (size_t)rows * 4, cudaMemcpyDeviceToHost, st_);
    cudaStreamSynchronize(st_);
    std::memcpy(out + c, h_pinf_ + PINF_NLL, (size_t)rows * 4);
  }
  const cudaError_t e = cudaGetLastError(); if (e != cudaSuccess) throw std::runtime_error(std::string("nll_layer: ") + cudaGetErrorString(e));
  last_M_ = 0; pre_committed_ = false;
}

int Engine35::prefill_chunks(const int32_t* ids, int n) {
  if (n < 1 || pos_ + n > max_ctx_) throw std::runtime_error("prefill: context overflow");
  for (int done = 0; done < n;) {
    const int M = std::min(PM_, n - done); const bool last = done + M == n;
    upload_rows(ids + done, M, nullptr);
    run_pass(M, true, last ? HEAD_LAST : HEAD_NONE, false, false, true);
    if (mtp_.on) mtp_catchup(M);
    if (bdr_.on) bdraft_ctx(0, M, pos_);                               
    if (last) cudaMemcpyAsync(h_pin_ + PIN_AM, d_next8_ + M - 1, 4, cudaMemcpyDeviceToHost, st_);
    cudaStreamSynchronize(st_);                                          
    pos_ += M; done += M;
  }
  const int next = h_pin_[PIN_AM];
  h_pin_[PIN_IDS] = next; cudaMemcpyAsync(d_toks_, h_pin_ + PIN_IDS, 4, cudaMemcpyHostToDevice, st_); launch_set_int(d_pos_, pos_, st_); cudaStreamSynchronize(st_);
  if (peer_) {
    DevGuard g(peer_->dev_id_);
    peer_->pos_ = pos_;
    cudaMemcpyAsync(peer_->d_toks_, h_pin_ + PIN_IDS, 4, cudaMemcpyHostToDevice, peer_->st_);
    launch_set_int(peer_->d_pos_, pos_, peer_->st_);
    cudaStreamSynchronize(peer_->st_);
  }
  const cudaError_t e = cudaGetLastError(); if (e != cudaSuccess) throw std::runtime_error(std::string("prefill: ") + cudaGetErrorString(e));
  last_M_ = 0; pre_committed_ = false;
  return next;
}
int Engine35::prefill_rows_k20(const int32_t* ids, int n, int32_t* out_argmax, int32_t* k20_ids, float* k20_vals) {
  if (!smp_ || !q35_smp2_on()) throw std::runtime_error("prefill_rows_k20: needs SMP on (set_sampling T > 0) and SMP 2");
  if (!d_k20v_) { d_k20v_ = dz35<float>((size_t)Pmax_ * Q35_SMP_K * 4); d_k20i_ = dz35<int>((size_t)Pmax_ * Q35_SMP_K * 4); }
  drop_pass_graphs(); k20_on_ = true;                                    
  struct Off { Engine35* e; ~Off() { e->drop_pass_graphs(); e->k20_on_ = false; } } off{this};
  replay_fence();
  if (n < 1 || pos_ + n > max_ctx_) throw std::runtime_error("prefill_rows_k20: context overflow");
  int next = 0;
  for (int done = 0; done < n;) {
    const int M = std::min(PM_, n - done);
    upload_rows(ids + done, M, nullptr);
    run_pass(M, true, HEAD_ALL, true, false, true);
    if (mtp_.on) mtp_catchup(M);
    if (bdr_.on) bdraft_ctx(0, M, pos_);
    cudaMemcpyAsync(h_pin_ + PIN_AM, d_next8_, (size_t)M * 4, cudaMemcpyDeviceToHost, st_);
    cudaStreamSynchronize(st_);
    if (out_argmax) std::memcpy(out_argmax + done, h_pin_ + PIN_AM, (size_t)M * 4);
    cudaMemcpy(k20_ids + (size_t)done * Q35_SMP_K, d_k20i_, (size_t)M * Q35_SMP_K * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(k20_vals + (size_t)done * Q35_SMP_K, d_k20v_, (size_t)M * Q35_SMP_K * 4, cudaMemcpyDeviceToHost);
    next = h_pin_[PIN_AM + M - 1]; pos_ += M; done += M;
  }
  h_pin_[PIN_IDS] = next; cudaMemcpyAsync(d_toks_, h_pin_ + PIN_IDS, 4, cudaMemcpyHostToDevice, st_); launch_set_int(d_pos_, pos_, st_); cudaStreamSynchronize(st_);
  if (peer_) {
    DevGuard g(peer_->dev_id_);
    peer_->pos_ = pos_;
    cudaMemcpyAsync(peer_->d_toks_, h_pin_ + PIN_IDS, 4, cudaMemcpyHostToDevice, peer_->st_);
    launch_set_int(peer_->d_pos_, pos_, peer_->st_);
    cudaStreamSynchronize(peer_->st_);
  }
  const cudaError_t e = cudaGetLastError(); if (e != cudaSuccess) throw std::runtime_error(std::string("prefill_rows_k20: ") + cudaGetErrorString(e));
  last_M_ = 0; pre_committed_ = false;
  return next;
}
int Engine35::prefill_rows(const int32_t* ids, int n, int32_t* out_argmax, int32_t* top_ids, float* top_vals) {
  replay_fence();
  if (n < 1 || pos_ + n > max_ctx_) throw std::runtime_error("prefill_rows: context overflow");
  int next = 0;
  for (int done = 0; done < n;) {
    const int M = std::min(PM_, n - done);
    upload_rows(ids + done, M, nullptr);
    run_pass(M, true, HEAD_ALL, true, false, true);
    if (mtp_.on) mtp_catchup(M);
    if (bdr_.on) bdraft_ctx(0, M, pos_);
    cudaMemcpyAsync(h_pin_ + PIN_AM, d_next8_, (size_t)M * 4, cudaMemcpyDeviceToHost, st_);
    cudaMemcpyAsync(h_pin_ + PIN_TI, top_idx_, (size_t)M * 32, cudaMemcpyDeviceToHost, st_);
    cudaMemcpyAsync(h_pinf_ + PINF_TV, top_val_, (size_t)M * 32, cudaMemcpyDeviceToHost, st_);
    cudaStreamSynchronize(st_);
    if (out_argmax) std::memcpy(out_argmax + done, h_pin_ + PIN_AM, (size_t)M * 4);
    if (top_ids) std::memcpy(top_ids + (size_t)done * 8, h_pin_ + PIN_TI, (size_t)M * 32);
    if (top_vals) std::memcpy(top_vals + (size_t)done * 8, h_pinf_ + PINF_TV, (size_t)M * 32);
    next = h_pin_[PIN_AM + M - 1]; pos_ += M; done += M;
  }
  h_pin_[PIN_IDS] = next; cudaMemcpyAsync(d_toks_, h_pin_ + PIN_IDS, 4, cudaMemcpyHostToDevice, st_); launch_set_int(d_pos_, pos_, st_); cudaStreamSynchronize(st_);
  if (peer_) {
    DevGuard g(peer_->dev_id_);
    peer_->pos_ = pos_;
    cudaMemcpyAsync(peer_->d_toks_, h_pin_ + PIN_IDS, 4, cudaMemcpyHostToDevice, peer_->st_);
    launch_set_int(peer_->d_pos_, pos_, peer_->st_);
    cudaStreamSynchronize(peer_->st_);
  }
  const cudaError_t e = cudaGetLastError(); if (e != cudaSuccess) throw std::runtime_error(std::string("prefill_rows: ") + cudaGetErrorString(e));
  last_M_ = 0; pre_committed_ = false;
  return next;
}
int Engine35::prefill_prompt_rows(const int32_t* ids, int n, int grid, int32_t* prediction, int32_t* top_ids, float* top_vals,
                                  const uint8_t* keep) {
  if (n < 1 || n > max_ctx_ - pos_) throw std::runtime_error("prefill_prompt_rows: context overflow");
  int done = 0, next = 0;
  while (done < n) {
    const int left = n - done;
    const int grid_left = grid > 0 ? grid - pos_ % grid : PM_;
    int count = std::min(grid_left, left);
    const bool multiple = grid_left == PM_ && left >= 2 * PM_;
    const bool sparse_pass = keep && count >= 1024 &&
        std::count(keep + done, keep + done + count, uint8_t(1)) <= count - count / 8;
    const bool wide_single = count >= 512;
    if (!loop_.on && (multiple || sparse_pass || wide_single) && layer_rows_ && !mtp_.on && !visual_on_ &&
        (!cap_ || (bdr_.on && cap_layers_.size() == 5)) &&
        xsm_ && !xsm_part_ && !kz_ && atx_ && !kskip_ && layer_prepare()) {
      // A saved-state boundary is always the end of this call. Keep exact PM_-grid body passes
      // (per = PM_ when top_ids != nullptr), including a trailing >= 128 sub-chunk in the same super-chunk.
      if (multiple) {
        const int rem = left % PM_;
        count = (rem >= 128) ? left : ((left / PM_) * PM_);
      }
      next = prefill_vsp(ids + done, count, prediction + done, top_ids + (size_t)done * 8, top_vals + (size_t)done * 8,
                         keep ? keep + done : nullptr);
    } else {
      next = prefill_rows(ids + done, count, prediction + done, top_ids + (size_t)done * 8, top_vals + (size_t)done * 8);
    }
    done += count;
  }
  return next;
}
void Engine35::decode(int32_t* out, int steps) {
  replay_fence(); ++sh_epoch_;
  if (tp_size_ > 1) {
    launch_set_int(d_pos_, pos_, st_);
    if (peer_) { DevGuard g(peer_->dev_id_); peer_->pos_ = pos_; launch_set_int(peer_->d_pos_, pos_, peer_->st_); }
    for (int i = 0; i < steps; ++i) {
      if (pos_ + 1 > max_ctx_) throw std::runtime_error("decode: context overflow");
      pass_body(1, true, nlayers_, HEAD_LAST, false, false, true);
      pos_++; if (peer_) peer_->pos_ = pos_;
      cudaMemcpyAsync(h_dec_ + i, d_next8_, 4, cudaMemcpyDeviceToHost, st_);
    }
    cudaStreamSynchronize(st_);
    if (peer_) { DevGuard g(peer_->dev_id_); cudaStreamSynchronize(peer_->st_); }
    std::memcpy(out, h_dec_, (size_t)steps * 4);
    const cudaError_t e = cudaGetLastError(); if (e != cudaSuccess) throw std::runtime_error(std::string("decode: ") + cudaGetErrorString(e));
    last_M_ = 0; pre_committed_ = false;
    return;
  }
  if (!gexec_) {
    cudaGraph_t g; cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal); pass_body(1, true, nlayers_, HEAD_LAST, false, false, true); cudaStreamEndCapture(st_, &g);
    if (cudaGraphInstantiate(&gexec_, g, 0) != cudaSuccess) throw std::runtime_error("decode: graph instantiate failed");
    cudaGraphDestroy(g);
  }
  launch_set_int(d_pos_, pos_, st_);
  for (int i = 0; i < steps; ++i) {
    if (pos_ + 1 > max_ctx_) throw std::runtime_error("decode: context overflow");
    cudaGraphLaunch(gexec_, st_); pos_++;
    cudaMemcpyAsync(h_dec_ + i, d_next8_, 4, cudaMemcpyDeviceToHost, st_);   
  }
  cudaStreamSynchronize(st_); std::memcpy(out, h_dec_, (size_t)steps * 4);
  const cudaError_t e = cudaGetLastError(); if (e != cudaSuccess) throw std::runtime_error(std::string("decode: ") + cudaGetErrorString(e));
  last_M_ = 0; pre_committed_ = false;
}
void Engine35::nll(const int32_t* ids, int n, float* out) {
  replay_fence();
  for (int i = 0; i + 1 < n;) {
    const int M = std::min(PM_, n - 1 - i);
    upload_rows(ids + i, M, ids + i + 1);
    run_pass(M, true, HEAD_ALL, false, true, true);
    cudaMemcpyAsync(h_pinf_ + PINF_NLL, d_nll8_, (size_t)M * 4, cudaMemcpyDeviceToHost, st_);
    cudaStreamSynchronize(st_);
    std::memcpy(out + i, h_pinf_ + PINF_NLL, (size_t)M * 4);
    pos_ += M; i += M;
  }
  const cudaError_t e = cudaGetLastError(); if (e != cudaSuccess) throw std::runtime_error(std::string("nll: ") + cudaGetErrorString(e));
  last_M_ = 0; pre_committed_ = false;
}
void Engine35::verify(const int32_t* ids, int M, int use_graph, int32_t* out_argmax, int32_t* top_ids, float* top_vals, const int32_t* targets, float* out_nll) {
  if (M < 1 || M > kVerifyMax || (M > HM_ && (!wide_ok_ || mtp_.on))) throw std::runtime_error("verify: M must be 1..16 (1..64 where wide passes are on)");
  if (pos_ + M > max_ctx_) throw std::runtime_error("verify: context overflow");
  upload_rows(ids, M, targets);
  const bool c1 = M == 1 && (opt_single_commit_ == 2 || (opt_single_commit_ == 1 && specx_scope_));   
  if (wk_pass(M, c1, HEAD_ALL) && !wk_set_) wk_plain_table();          
  run_nc_ = (!c1 && decl_nc_ > 0 && decl_nc_ <= M) ? decl_nc_ : -1;
  run_pass(M, c1, HEAD_ALL, true, targets != nullptr, use_graph != 0); pre_committed_ = c1; wk_set_ = false;
  run_nc_ = -1;
  if (mtp_.on) cudaMemcpyAsync(mtp_.vtoks, d_toks_, (size_t)M * 4, cudaMemcpyDeviceToDevice, st_);
  if (targets) cudaMemcpyAsync(h_pinf_ + PINF_NLL, d_nll8_, (size_t)M * 4, cudaMemcpyDeviceToHost, st_);
  cudaMemcpyAsync(h_pin_ + PIN_AM, d_next8_, (size_t)M * 4, cudaMemcpyDeviceToHost, st_);
  if (top_ids) cudaMemcpyAsync(h_pin_ + PIN_TI, top_idx_, (size_t)M * 32, cudaMemcpyDeviceToHost, st_);
  if (top_vals) cudaMemcpyAsync(h_pinf_ + PINF_TV, top_val_, (size_t)M * 32, cudaMemcpyDeviceToHost, st_);
  cudaStreamSynchronize(st_);
  const cudaError_t e = cudaGetLastError(); if (e != cudaSuccess) throw std::runtime_error(std::string("verify: ") + cudaGetErrorString(e));
  if (out_argmax) std::memcpy(out_argmax, h_pin_ + PIN_AM, (size_t)M * 4);
  if (top_ids) std::memcpy(top_ids, h_pin_ + PIN_TI, (size_t)M * 32);
  if (top_vals) std::memcpy(top_vals, h_pinf_ + PINF_TV, (size_t)M * 32);
  if (out_nll) std::memcpy(out_nll, h_pinf_ + PINF_NLL, (size_t)M * 4);
  last_M_ = M;
}
void Engine35::commit(int n_accept) {
  ++sh_epoch_;
  if (n_accept < 0 || n_accept >= last_M_) throw std::runtime_error("commit: n_accept out of range of the last verify pass");
  if (pre_committed_) { if (n_accept != 0) throw std::runtime_error("commit: the 1-row verify pass committed already"); }
  else if (!(decl_nc_ > 0 && n_accept + 1 == decl_nc_)) replay_commit(n_accept + 1);   // in-pass state write (set_opt 44)                                     
  pre_committed_ = false;
  pos_ += n_accept + 1;
  if (opt_rp_defer_) { SetInts S; S.set(d_pos_, pos_); S.copy(d_toks_, d_next8_ + n_accept); launch_set_ints(S, st_); }   
  else { launch_set_int(d_pos_, pos_, st_);
  cudaMemcpyAsync(d_toks_, d_next8_ + n_accept, 4, cudaMemcpyDeviceToDevice, st_); }
  if (peer_) {
    { DevGuard g(peer_->dev_id_); peer_->pos_ = pos_; launch_set_int(peer_->d_pos_, pos_, peer_->st_); }
    tp2_copy_to_peer(peer_->d_toks_, d_toks_, 4);
  }
  last_M_ = 0;
}
void Engine35::flow_trace_read(float* out, int n) { cudaStreamSynchronize(st_); if (flow_trace_) cudaMemcpy(out, flow_trace_, (size_t)n * 8, cudaMemcpyDeviceToHost); }
void Engine35::hidden_rows(int n, float* out) { cudaStreamSynchronize(st_); cudaMemcpy(out, h_, (size_t)n * H_ * 4, cudaMemcpyDeviceToHost); }
void Engine35::logits_rows(int row0, int n, float* out) {
  if (row0 < 0 || row0 + n > HM_) throw std::runtime_error("logits_rows: the logits buffer holds the last head slice (16 rows)");
  cudaStreamSynchronize(st_);
  if (tp_size_ == 2 && tp_head_shard_ && peer_) {
    { DevGuard g(peer_->dev_id_); cudaStreamSynchronize(peer_->st_); }
    for (int r = 0; r < n; ++r) {
      cudaMemcpy(out + (size_t)r * V_, logits_ + (size_t)(row0 + r) * V_local_, (size_t)V_local_ * 4, cudaMemcpyDeviceToHost);
      DevGuard g(peer_->dev_id_);
      cudaMemcpy(out + (size_t)r * V_ + V_local_, peer_->logits_ + (size_t)(row0 + r) * V_local_, (size_t)V_local_ * 4, cudaMemcpyDeviceToHost);
    }
    return;
  }
  cudaMemcpy(out, logits_ + (size_t)row0 * V_, (size_t)n * V_ * 4, cudaMemcpyDeviceToHost); }
void Engine35::logits(float* out) {
  cudaStreamSynchronize(st_);
  if (tp_size_ == 2 && tp_head_shard_ && peer_) {
    cudaMemcpy(out, logits_, (size_t)V_local_ * 4, cudaMemcpyDeviceToHost);
    DevGuard g(peer_->dev_id_);
    cudaStreamSynchronize(peer_->st_);
    cudaMemcpy(out + V_local_, peer_->logits_, (size_t)V_local_ * 4, cudaMemcpyDeviceToHost);
    return;
  }
  cudaMemcpy(out, logits_, (size_t)V_ * 4, cudaMemcpyDeviceToHost); }
float Engine35::time_verify(int M, int mask, int iters) {
  replay_fence();
  if (M < 1 || M > Pmax_ || pos_ + M > max_ctx_) throw std::runtime_error("time_verify: bad M");
  for (int i = 0; i < M; ++i) h_pin_[PIN_IDS + i] = 0;
  cudaMemcpyAsync(d_toks_, h_pin_ + PIN_IDS, (size_t)M * 4, cudaMemcpyHostToDevice, st_); launch_set_int(d_pos_, pos_, st_);
  if (peer_) { DevGuard g(peer_->dev_id_); peer_->pos_ = pos_; cudaMemcpyAsync(peer_->d_toks_, h_pin_ + PIN_IDS, (size_t)M * 4, cudaMemcpyHostToDevice, peer_->st_); launch_set_int(peer_->d_pos_, pos_, peer_->st_); }
  const bool all = M <= HM_ || ((mask & 2) && M <= kVerifyMax);         // mask bit 2: every row through the output layer (M <= 64)
  const int hm = all ? HEAD_ALL : HEAD_LAST; const bool topk = (mask & 1) != 0 && all;
  kskip_ = mask & ~15; const int key = M * 64 + hm * 4 + (topk ? 2 : 0) + 100000 * (kskip_ >> 4) + (opt_kconv_ ? (1 << 30) : 0)
                                       + (wk_pass(M, false, hm) ? (1 << 29) : 0) + (atx_ ? (1 << 28) : 0);
  if (kskip_ && !pgraph_.count(key)) {                                  
    cudaGraph_t g; cudaGraphExec_t ge; cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal); pass_body(M, false, nlayers_, hm, topk, false, false);
    cudaStreamEndCapture(st_, &g); cudaGraphInstantiate(&ge, g, 0); cudaGraphDestroy(g); pgraph_.emplace(key, ge); }
  kskip_ = 0;
  auto run = [&]() { if (mask & ~15) cudaGraphLaunch(pgraph_.at(key), st_); else run_pass(M, false, hm, topk, false, true); };
  for (int i = 0; i < 3; ++i) run();
  cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
  cudaEventRecord(a, st_); for (int i = 0; i < iters; ++i) run(); cudaEventRecord(b, st_); cudaEventSynchronize(b);
  float ms = 0.f; cudaEventElapsedTime(&ms, a, b); cudaEventDestroy(a); cudaEventDestroy(b);
  const cudaError_t e = cudaGetLastError(); if (e != cudaSuccess) throw std::runtime_error(std::string("time_verify: ") + cudaGetErrorString(e));
  return ms / (float)iters;
}

void Engine35::load_draft(const std::string& path, const std::string&) {
  if (tp_size_ > 1) throw std::runtime_error("load_draft: MTP draft head is not supported with TP=2 (use Bdraft 2)");
  DevMemScope dm_scope(this);
  Q35Mtp& T = mtp_; if (T.on) throw std::runtime_error("load_draft: an MTP draft is already loaded");
  T.c.open(path); const Container* C = &T.c;
  if (T.c.model.arch != "qwen3_5_mtp" || T.c.model.hidden != H_) throw std::runtime_error("load_draft: not a qwen3_5 MTP container");
  T.fc = up("mtp.fc", 0, C);
  T.L.full = true;
  T.L.q = up("mtp.self_attn.q_proj", 0, C); T.L.k = up("mtp.self_attn.k_proj", 0, C); T.L.v = up("mtp.self_attn.v_proj", 0, C); T.L.o = up("mtp.self_attn.o_proj", 0, C);
  T.L.gate = up("mtp.mlp.gate_proj", 0, C); T.L.up = up("mtp.mlp.up_proj", 0, C); T.L.down = up("mtp.mlp.down_proj", 0, C);
  T.head = up("mtp.head", C->tensor("mtp.head").cols / 512, C); T.nsub = T.head.dev.N;
  T.L.qn = vec("mtp.self_attn.q_norm", Q35_HD, C); T.L.kn = vec("mtp.self_attn.k_norm", Q35_HD, C);
  T.L.ln1 = vec("mtp.input_layernorm", H_, C); T.L.ln2 = vec("mtp.post_attention_layernorm", H_, C);
  T.en = vec("mtp.pre_fc_norm_embedding", H_, C); T.hn = vec("mtp.pre_fc_norm_hidden", H_, C); T.norm = vec("mtp.norm", H_, C);
  { const VectorDesc& v = C->vector("mtp.head_ids"); if (v.dtype != "i32" || v.n != T.nsub) throw std::runtime_error("load_draft: mtp.head_ids");
    T.ids = dz35<int>((size_t)T.nsub * 4); upload_weight35(T.ids, C->at<int32_t>(v.off), (size_t)T.nsub * 4); }
  {
    const size_t rows = (size_t)Q35_KVH * max_ctx_;
    T.L.kvx_ord = 0;
    T.L.kp = dz35<uint8_t>(rows * (size_t)kvx_stride_);
    T.L.vp = dz35<uint8_t>(rows * (size_t)kvx_stride_);
    T.L.kps_bf16 = dz35<uint16_t>(rows * 8);
    T.L.vps_bf16 = dz35<uint16_t>(rows * 8);
    if (rotg4_sink_ > 0) {
      const size_t s_el = (size_t)Q35_KVH * rotg4_sink_cap_ * Q35_HD;
      uint16_t* sp_buf = dz35<uint16_t>(2 * s_el * 2);
      T.L.ksink = sp_buf; T.L.vsink = sp_buf + s_el;
    }
    if (rotg4_ring_cap_ > 0) {
      const size_t r_el = (size_t)Q35_KVH * rotg4_ring_cap_ * Q35_HD;
      uint16_t* rp_buf = dz35<uint16_t>(2 * r_el * 2);
      T.L.kring = rp_buf; T.L.vring = rp_buf + r_el;
    }
  }
  auto sz = [&](const DevTensor& t, int rows) { return std::max((size_t)t.dev.n_workers * rows, (size_t)Pmax_) * t.dev.N; };
  ensure_part(std::max({sz(T.fc, Mmax_), sz(T.L.q, Mmax_) + sz(T.L.k, Mmax_) + sz(T.L.v, Mmax_), sz(T.L.o, Mmax_), sz(T.L.gate, Mmax_) + sz(T.L.up, Mmax_), sz(T.L.down, Mmax_)}));
  float* tp = part_;                                                    
  if (xsm_) { const size_t nd = std::max({sz(T.fc, Mmax_), sz(T.L.q, Mmax_) + sz(T.L.k, Mmax_) + sz(T.L.v, Mmax_), sz(T.L.o, Mmax_), sz(T.L.gate, Mmax_) + sz(T.L.up, Mmax_), sz(T.L.down, Mmax_)});
              mtp_part_ = dz35<float>(nd * 4); tp = mtp_part_; }
  T.fc.part = tp; T.L.q.part = tp; T.L.k.part = tp + sz(T.L.q, Mmax_); T.L.v.part = tp + sz(T.L.q, Mmax_) + sz(T.L.k, Mmax_); T.L.o.part = tp;
  T.L.gate.part = tp; T.L.up.part = tp + sz(T.L.gate, Mmax_); T.L.down.part = tp;
  T.head.part = dz35<float>((size_t)T.head.dev.n_workers * T.head.dev.N * 4);
  T.hin = dz35<uint16_t>((size_t)Pmax_ * H_ * 2); T.hout = dz35<uint16_t>((size_t)Pmax_ * H_ * 2); T.pend = dz35<uint16_t>((size_t)H_ * 2);
  T.toks = dz35<int>((size_t)Pmax_ * 4); T.d_pos = dz35<int>(4); T.idx = dz35<int>(4); T.out = dz35<int>(4); T.vtoks = dz35<int>((size_t)HM_ * 4);
  T.iota = dz35<int>((size_t)Pmax_ * 4); launch_q35_iota(T.iota, Pmax_, st_);
  T.tkv = dz35<float>((size_t)256 * 8 * 4); T.tki = dz35<int>((size_t)256 * 8 * 4); T.top_v = dz35<float>(8 * 4); T.top_i = dz35<int>(8 * 4);
  T.tkc = dz35<unsigned>(4); T.lg_idx = dz35<int>(16 * 8 * 4); T.lg_val = dz35<float>(16 * 8 * 4); T.lg_cnt = dz35<int>(4);
  T.hist = dz35<uint16_t>((size_t)max_ctx_ * H_ * 2); T.ctoks = dz35<int>((size_t)max_ctx_ * 4); cudaMallocHost(&T.h_ctoks, (size_t)max_ctx_ * 4);
  for (auto& kv : pgraph_) cudaGraphExecDestroy(kv.second);            
  pgraph_.clear(); if (gexec_) { cudaGraphExecDestroy(gexec_); gexec_ = nullptr; } if (gexec_alt_) { cudaGraphExecDestroy(gexec_alt_); gexec_alt_ = nullptr; }
  T.on = true; cudaStreamSynchronize(st_);
  const cudaError_t e = cudaGetLastError(); if (e != cudaSuccess) throw std::runtime_error(std::string("load_draft: ") + cudaGetErrorString(e));
  std::fprintf(stderr, "[qwen3_5] MTP draft loaded: sub-vocabulary %d, LNORD codes now %.2f GB\n", T.nsub, lno_bytes_ / 1e9);
}
void Engine35::mtp_pass(int M, bool head) {
  Q35Mtp& T = mtp_; g_pdl_rows = M;
  
  Q35ResNormArgs A{}; A.M = M; A.N = H_; A.h = h_; A.eps = eps_; A.qx = qx_; A.alpha = alpha_; A.cnt = cnt_; A.keep_h = 1;
  A.qx_stride = 2 * H_; A.al_stride = 2 * H_ / 512;
  emb_src(T.toks, M, A.emb, A.ids); A.w = T.en; A.sg_in = T.fc.signs_in; launch_q35_res_norm(A, st_);
  A.emb = T.hin; A.ids = T.iota; A.w = T.hn; A.sg_in = T.fc.signs_in + H_; A.qx = qx_ + H_; A.alpha = alpha_ + H_ / 512; launch_q35_res_norm(A, st_);
  cudaMemsetAsync(h_, 0, (size_t)M * H_ * 4, st_);
  gemv({&T.fc}, M);
  res_norm(&T.fc, M, T.L.ln1, T.L.q.signs_in, nullptr);                 
  attn_block(T.L, -1, M, T.d_pos, mtp_pos_slices_);
  mlp_block(T.L, M);
  res_norm(&T.L.down, M, T.norm, T.head.signs_in, T.hout);             
  if (head) {
    g_pdl_rows = 1;
    GemvLaunch P{}; P.M = 1; P.seg[0] = GemvSeg{T.head.dev, T.head.part, 0}; P.n_seg = 1; P.n_ctas = (T.nsub / 64 + GEMV_WARPS - 1) / GEMV_WARPS;
    P.max_workers = T.head.dev.n_workers; P.qx = qx_ + (size_t)(M - 1) * H_; P.alpha = alpha_ + (size_t)(M - 1) * (H_ / 512);
    launch_lnord(P, st_);
    ArgmaxArgs AA{T.head.part, T.head.tau, T.nsub, logits_, T.idx, blk_val_, blk_idx_, T.head.dev.n_workers, 1, 0, 1}; AA.cnt = am_cnt_;
    launch_argmax(AA, st_);
    launch_q35_pick(T.idx, T.ids, T.out, T.toks, st_);                 
    if (opt_mtp_log_) {                                               
      TopkArgs TA{logits_, T.nsub, T.tkv, T.tki, T.top_v, T.top_i, 1}; TA.cnt = T.tkc; launch_topk8(TA, st_);
      launch_q35_mtp_log(T.top_i, T.top_v, T.ids, T.lg_idx, T.lg_val, T.lg_cnt, st_);
    }
  }
}
void Engine35::run_mtp(int M, bool head, bool use_graph) {
  if (!use_graph) { mtp_pass(M, head); return; }
  const int key = M * 2 + (head ? 1 : 0) + (opt_mtp_log_ ? 1000000 : 0) + (atx_ ? 2000000 : 0); auto it = mtp_.graphs.find(key);
  if (it == mtp_.graphs.end()) {
    cudaGraph_t g; cudaGraphExec_t ge; cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal); mtp_pass(M, head); cudaStreamEndCapture(st_, &g);
    if (cudaGraphInstantiate(&ge, g, 0) != cudaSuccess) throw std::runtime_error("Engine35: MTP graph instantiate failed");
    cudaGraphDestroy(g); it = mtp_.graphs.emplace(key, ge).first;
  }
  cudaGraphLaunch(it->second, st_);
}


void Engine35::mtp_catchup(int M) {
  Q35Mtp& T = mtp_; const size_t row = (size_t)H_ * 2;
  cudaMemcpyAsync(T.toks, d_toks_, (size_t)M * 4, cudaMemcpyDeviceToDevice, st_);
  cudaMemcpyAsync(T.hin, T.pend, row, cudaMemcpyDeviceToDevice, st_);
  if (M > 1) cudaMemcpyAsync(T.hin + H_, xn_, (M - 1) * row, cudaMemcpyDeviceToDevice, st_);
  cudaMemcpyAsync(T.pend, xn_ + (size_t)(M - 1) * H_, row, cudaMemcpyDeviceToDevice, st_);
  cudaMemcpyAsync(T.hist + (size_t)pos_ * H_, xn_, M * row, cudaMemcpyDeviceToDevice, st_);   
  launch_set_int(T.d_pos, pos_, st_);
  run_mtp(M, false, true);
}
void Engine35::draft_round(int mode, int a, int steps, int use_graph) {
  Q35Mtp& T = mtp_; if (!T.on) throw std::runtime_error("draft_round: no MTP draft loaded");
  const size_t row = (size_t)H_ * 2; int rows, p0;
  if (mode == 0) {                                                      
    rows = 1; p0 = pos_;
    cudaMemcpyAsync(T.toks, d_toks_, 4, cudaMemcpyDeviceToDevice, st_);
    cudaMemcpyAsync(T.hin, T.pend, row, cudaMemcpyDeviceToDevice, st_);
  } else {                                                              
    if (a < 0 || a + 2 > Mmax_ || pos_ - a - 1 < 0) throw std::runtime_error("draft_round: bad accepted count");
    rows = a + 2; p0 = pos_ - a - 1;
    cudaMemcpyAsync(T.toks, T.vtoks, (size_t)(a + 1) * 4, cudaMemcpyDeviceToDevice, st_);
    cudaMemcpyAsync(T.toks + a + 1, d_toks_, 4, cudaMemcpyDeviceToDevice, st_);
    cudaMemcpyAsync(T.hin, T.pend, row, cudaMemcpyDeviceToDevice, st_);
    cudaMemcpyAsync(T.hin + H_, xn_, (size_t)(a + 1) * row, cudaMemcpyDeviceToDevice, st_);
    cudaMemcpyAsync(T.pend, xn_ + (size_t)a * H_, row, cudaMemcpyDeviceToDevice, st_);
  }
  if (pos_ + steps > max_ctx_) steps = std::max(0, max_ctx_ - pos_);
  launch_set_int(T.d_pos, p0, st_);
  run_mtp(rows, steps > 0, use_graph != 0);                             
  if (steps > 0) cudaMemcpyAsync(d_toks_ + 1, T.out, 4, cudaMemcpyDeviceToDevice, st_);
  int last = rows;
  for (int k = 2; k <= steps; ++k) {                                    
    cudaMemcpyAsync(T.hin, T.hout + (size_t)(last - 1) * H_, row, cudaMemcpyDeviceToDevice, st_);
    launch_set_int(T.d_pos, pos_ + k - 1, st_);
    run_mtp(1, true, use_graph != 0); last = 1;
    cudaMemcpyAsync(d_toks_ + k, T.out, 4, cudaMemcpyDeviceToDevice, st_);
  }
}
void Engine35::hist_store(int pos0, int n) {
  Q35Mtp& T = mtp_; if (!T.on || n <= 0) return;
  cudaMemcpyAsync(T.hist + (size_t)pos0 * H_, xn_, (size_t)n * H_ * 2, cudaMemcpyDeviceToDevice, st_);
}
void Engine35::draft_catchup(int p0, int n, const int32_t* toks, int use_graph) {
  Q35Mtp& T = mtp_; if (!T.on) throw std::runtime_error("draft_catchup: no MTP draft loaded");
  if (n <= 0) return;
  if (p0 < 0 || p0 + n > max_ctx_) throw std::runtime_error("draft_catchup: positions out of range");
  int base = 0;
  if (opt_catchup_nosync_) {                                           
    base = p0;                                                         
    std::memcpy(T.h_ctoks + p0, toks, (size_t)n * 4); cudaMemcpyAsync(T.ctoks + p0, T.h_ctoks + p0, (size_t)n * 4, cudaMemcpyHostToDevice, st_);
  } else {
    cudaStreamSynchronize(st_);                                        
    std::memcpy(T.h_ctoks, toks, (size_t)n * 4); cudaMemcpyAsync(T.ctoks, T.h_ctoks, (size_t)n * 4, cudaMemcpyHostToDevice, st_);
  }
  const size_t row = (size_t)H_ * 2;
  for (int done = 0; done < n;) {
    const int m = std::min(Pmax_, n - done), q0 = p0 + done; const bool last = done + m == n;
    cudaMemcpyAsync(T.toks, T.ctoks + base + done, (size_t)m * 4, cudaMemcpyDeviceToDevice, st_);
    if (q0 == 0) { cudaMemsetAsync(T.hin, 0, row, st_); if (m > 1) cudaMemcpyAsync(T.hin + H_, T.hist, (m - 1) * row, cudaMemcpyDeviceToDevice, st_); }
    else cudaMemcpyAsync(T.hin, T.hist + (size_t)(q0 - 1) * H_, m * row, cudaMemcpyDeviceToDevice, st_);
    launch_set_int(T.d_pos, q0, st_);
    run_mtp(m, last, use_graph != 0);
    T.last_rows = m; done += m;
  }
  cudaMemcpyAsync(d_toks_ + 1, T.out, 4, cudaMemcpyDeviceToDevice, st_);   
}
void Engine35::draft_steps(int steps, int use_graph) {
  Q35Mtp& T = mtp_; const size_t row = (size_t)H_ * 2;
  if (pos_ + steps > max_ctx_) steps = std::max(0, max_ctx_ - pos_);
  for (int k = 2; k <= steps; ++k) {
    cudaMemcpyAsync(T.hin, T.hout + (size_t)(T.last_rows - 1) * H_, row, cudaMemcpyDeviceToDevice, st_);
    launch_set_int(T.d_pos, pos_ + k - 1, st_);
    run_mtp(1, true, use_graph != 0); T.last_rows = 1;
    cudaMemcpyAsync(d_toks_ + k, T.out, 4, cudaMemcpyDeviceToDevice, st_);
  }
}
void Engine35::set_verify_tokens(const int32_t* ids, int first_row, int n) {
  if (first_row < 0 || n < 0 || first_row + n > kVerifyMax) throw std::runtime_error("set_verify_tokens: rows out of range");
  int32_t* stg = h_pin_ + PIN_VT + 64 * (vt_slot_++ & 3);                  
  std::memcpy(stg, ids, (size_t)n * 4); cudaMemcpyAsync(d_toks_ + first_row, stg, (size_t)n * 4, cudaMemcpyHostToDevice, st_);
  if (peer_) { DevGuard g(peer_->dev_id_); peer_->set_verify_tokens(ids, first_row, n); }
}
int32_t Engine35::get_verify_token(int row) {
  cudaMemcpyAsync(h_pin_ + PIN_GT, d_toks_ + row, 4, cudaMemcpyDeviceToHost, st_); cudaStreamSynchronize(st_); return h_pin_[PIN_GT];
}
void Engine35::verify_device(int M, int use_graph, int32_t* out_argmax, int32_t* out_toks, int32_t* top_ids, float* top_vals) {
  if (M < 1 || M > HM_) throw std::runtime_error("verify_device: M must be 1..16");
  if (pos_ + M > max_ctx_) throw std::runtime_error("verify_device: context overflow");
  launch_set_int(d_pos_, pos_, st_);
  const bool c1 = M == 1 && (opt_single_commit_ == 2 || (opt_single_commit_ == 1 && specx_scope_));   
  if (wk_pass(M, c1, HEAD_ALL) && !wk_set_) wk_plain_table();          
  if (peer_) sync_peer_control(M);
  run_pass(M, c1, HEAD_ALL, true, false, use_graph != 0); pre_committed_ = c1; wk_set_ = false;
  if (mtp_.on) cudaMemcpyAsync(mtp_.vtoks, d_toks_, (size_t)M * 4, cudaMemcpyDeviceToDevice, st_);
  cudaMemcpyAsync(h_pin_ + PIN_AM, d_next8_, (size_t)M * 4, cudaMemcpyDeviceToHost, st_);
  cudaMemcpyAsync(h_pin_ + PIN_IDS, d_toks_, (size_t)M * 4, cudaMemcpyDeviceToHost, st_);
  if (top_ids) cudaMemcpyAsync(h_pin_ + PIN_TI, top_idx_, (size_t)M * 32, cudaMemcpyDeviceToHost, st_);
  if (top_vals) cudaMemcpyAsync(h_pinf_ + PINF_TV, top_val_, (size_t)M * 32, cudaMemcpyDeviceToHost, st_);
  if (bdr_.on && bdr_.hb_on) cudaMemcpyAsync(h_pin_ + PIN_HB, bdr_.hb_cfg, 16 * 4, cudaMemcpyDeviceToHost, st_);   
  cudaStreamSynchronize(st_);
  const cudaError_t e = cudaGetLastError(); if (e != cudaSuccess) throw std::runtime_error(std::string("verify_device: ") + cudaGetErrorString(e));
  if (out_argmax) std::memcpy(out_argmax, h_pin_ + PIN_AM, (size_t)M * 4);
  if (out_toks) std::memcpy(out_toks, h_pin_ + PIN_IDS, (size_t)M * 4);
  if (top_ids) std::memcpy(top_ids, h_pin_ + PIN_TI, (size_t)M * 32);
  if (top_vals) std::memcpy(top_vals, h_pinf_ + PINF_TV, (size_t)M * 32);
  last_M_ = M;
}
static uint64_t fnv_words(uint64_t h, const std::vector<uint8_t>& b) {
  const size_t n8 = b.size() / 8; const uint64_t* w = reinterpret_cast<const uint64_t*>(b.data());
  for (size_t i = 0; i < n8; ++i) { h ^= w[i]; h *= 0x100000001b3ull; }
  for (size_t i = n8 * 8; i < b.size(); ++i) { h ^= b[i]; h *= 0x100000001b3ull; }
  return h;
}




// Prompt snapshots: a few saved states in pinned host memory.  All slots are prefixes of sh_seq_, and the KV rows of their positions
// stay on the GPU (every later write is at a position >= the slot it continues from; slots after a divergence are trimmed first).
bool Engine35::snap_alloc(SnapSlot& sl) {
  const size_t SB = (size_t)ngv_ * Q35_GD * Q35_GD, HB = (size_t)3 * conv_dim_, RB = (size_t)8 * 2048 * 128;
  int ng = 0; for (const Q35Layer& Y : L_) if (!Y.full) ++ng;
  DevMemScope dm_scope(this);
  auto pin = [](auto** p, size_t bytes) { if (*p) return true; if (cudaMallocHost(p, bytes) != cudaSuccess) { *p = nullptr; cudaGetLastError(); return false; } return true; };
  bool ok = pin(&sl.S, ng * SB * 4) && pin(&sl.hist, ng * HB * 2);
  if (ok && bdr_.on) ok = pin(&sl.ring, 10 * RB * 2);
  if (ok && mtp_.on) ok = pin(&sl.pend, (size_t)H_ * 2);
#ifdef KVX_ROTG4
  if (ok && kvx_on_ && rotg4_ring_cap_ > 0) {
    int nf = 0; for (const Q35Layer& Y : L_) if (Y.full) ++nf;
    ok = pin(&sl.kvx_ring, (size_t)nf * 2 * kvh_ * rotg4_ring_cap_ * Q35_HD * 2);
  }
#endif
  return ok;
}
void Engine35::snap_free() {
  for (SnapSlot& sl : sh_slots_) { if (sl.S) cudaFreeHost(sl.S); if (sl.hist) cudaFreeHost(sl.hist); if (sl.ring) cudaFreeHost(sl.ring); if (sl.pend) cudaFreeHost(sl.pend); if (sl.kvx_ring) cudaFreeHost(sl.kvx_ring); sl = SnapSlot{}; }
  sh_slots_.clear();
}
int Engine35::snap_best(int L) const {
  int b = -1;
  for (int i = 0; i < (int)sh_slots_.size(); ++i) { const int p = sh_slots_[(size_t)i].pos; if (p > 0 && p <= L && (b < 0 || p > sh_slots_[(size_t)b].pos)) b = i; }
  return b;
}
void Engine35::snap_trim(int L) { for (SnapSlot& sl : sh_slots_) if (sl.pos > L) sl.pos = -1; if (peer_) peer_->snap_trim(L); }
bool Engine35::snap_grow() {
  if ((int)sh_slots_.size() >= sh_max_) return false;
  SnapSlot sl;
  if (snap_alloc(sl)) { sh_slots_.push_back(sl); return true; }
  if (sl.S) cudaFreeHost(sl.S);
  if (sl.hist) cudaFreeHost(sl.hist);
  if (sl.ring) cudaFreeHost(sl.ring);
  if (sl.pend) cudaFreeHost(sl.pend);
  if (sl.kvx_ring) cudaFreeHost(sl.kvx_ring);
  sh_max_ = (int)sh_slots_.size();
  if (!sh_warned_) {
    std::fprintf(stderr, "[yskn] prompt snapshots: pinned host memory for %d slot(s) only\n", sh_max_);
    sh_warned_ = true;
  }
  return false;
}
void Engine35::snap_add_gap_cuts(int n, std::vector<int>& cuts, std::vector<int>& extra) {
  if (!sh_fill_gaps_ || !sh_sparse_ || n < sh_min_ || (int)cuts.size() >= sh_max_) return;
  // Fill the largest uncovered spans on the same absolute input grid. Reserve the
  // ordinary chat/tail checkpoints first even if pinned host memory runs short.
  const int required = (int)cuts.size();
  std::vector<int> anchors = cuts;
  // A wider GPU pass should not remove the interior checkpoints for long edits.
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
bool Engine35::snap_save_at(int n, bool extra) {
  if (n != pos_ || n < 1 || n > (int)sh_seq_.size()) throw std::runtime_error("snap_save: the slot must be at the current position, inside the prompt ids");
  if (sh_max_ < 1) return false;
  replay_fence();
  int pick = -1;
  for (int i = 0; i < (int)sh_slots_.size(); ++i) if (sh_slots_[(size_t)i].pos == n) pick = i;          // same position: refresh it
  if (pick < 0) for (int i = 0; i < (int)sh_slots_.size(); ++i) if (sh_slots_[(size_t)i].pos < 0 && sh_slots_[(size_t)i].S) { pick = i; break; }
  if (pick < 0 && snap_grow()) pick = (int)sh_slots_.size() - 1;
  if (pick < 0) {                                                       // reuse the least recently used slot (not the one just restored)
    for (int i = 0; i < (int)sh_slots_.size(); ++i) { if (i == sh_last_ && sh_slots_.size() > 1) continue;
      const SnapSlot& s = sh_slots_[(size_t)i];
      if (extra && !s.extra) continue;
      if (pick < 0 || (s.extra != sh_slots_[pick].extra ? s.extra : s.tick < sh_slots_[pick].tick)) pick = i; } }
  if (pick < 0) return false;
  SnapSlot& sl = sh_slots_[(size_t)pick];
  if (!snap_alloc(sl)) { sl.pos = -1; return false; }                   // e.g. the drafter was loaded after this slot was made
  const size_t SB = (size_t)ngv_ * Q35_GD * Q35_GD, HB = (size_t)3 * conv_dim_, RB = (size_t)8 * 2048 * 128;
  int g = 0;
  for (const Q35Layer& Y : L_) if (!Y.full) {
    cudaMemcpyAsync(sl.S + g * SB, Y.S, SB * 4, cudaMemcpyDeviceToHost, st_); cudaMemcpyAsync(sl.hist + g * HB, Y.hist, HB * 2, cudaMemcpyDeviceToHost, st_); ++g; }
  if (bdr_.on) for (int i = 0; i < 5; ++i) { cudaMemcpyAsync(sl.ring + (2 * i) * RB, bdr_.rk[i], RB * 2, cudaMemcpyDeviceToHost, st_);
                                            cudaMemcpyAsync(sl.ring + (2 * i + 1) * RB, bdr_.rv[i], RB * 2, cudaMemcpyDeviceToHost, st_); }
  if (mtp_.on) cudaMemcpyAsync(sl.pend, mtp_.pend, (size_t)H_ * 2, cudaMemcpyDeviceToHost, st_);
#ifdef KVX_ROTG4
  if (kvx_on_ && rotg4_ring_cap_ > 0 && sl.kvx_ring) {
    const size_t r_el = (size_t)kvh_ * rotg4_ring_cap_ * Q35_HD;
    int fi = 0;
    for (const Q35Layer& Y : L_) if (Y.full && Y.kring && Y.vring) {
      cudaMemcpyAsync(sl.kvx_ring + (size_t)(2 * fi + 0) * r_el, Y.kring, r_el * 2, cudaMemcpyDeviceToHost, st_);
      cudaMemcpyAsync(sl.kvx_ring + (size_t)(2 * fi + 1) * r_el, Y.vring, r_el * 2, cudaMemcpyDeviceToHost, st_);
      ++fi;
    }
  }
#endif
  cudaStreamSynchronize(st_);
  const cudaError_t e = cudaGetLastError(); if (e != cudaSuccess) throw std::runtime_error(std::string("snap_save: ") + cudaGetErrorString(e));
  sl.pos = n; sl.tick = ++sh_tick_; sl.born = sl.tick; sl.extra = extra;
  if (peer_) {
    DevGuard gp(peer_->dev_id_);
    peer_->pos_ = pos_;
    if (!peer_->snap_save_at(n, extra)) { sl.pos = -1; return false; }
  }
  return true;
}
void Engine35::snap_load_slot(int i) {
  if (i < 0 || i >= (int)sh_slots_.size() || sh_slots_[(size_t)i].pos < 1) throw std::runtime_error("snap_load: no snapshot");
  SnapSlot& sl = sh_slots_[(size_t)i];
  if ((bdr_.on && !sl.ring) || (mtp_.on && !sl.pend)) throw std::runtime_error("snap_load: the snapshot has no drafter state");
  replay_fence(); ++sh_epoch_;
  const size_t SB = (size_t)ngv_ * Q35_GD * Q35_GD, HB = (size_t)3 * conv_dim_, RB = (size_t)8 * 2048 * 128;
  int g = 0;
  for (Q35Layer& Y : L_) if (!Y.full) {
    cudaMemcpyAsync(Y.S, sl.S + g * SB, SB * 4, cudaMemcpyHostToDevice, st_); cudaMemcpyAsync(Y.hist, sl.hist + g * HB, HB * 2, cudaMemcpyHostToDevice, st_); ++g; }
  if (bdr_.on) for (int k = 0; k < 5; ++k) { cudaMemcpyAsync(bdr_.rk[k], sl.ring + (2 * k) * RB, RB * 2, cudaMemcpyHostToDevice, st_);
                                            cudaMemcpyAsync(bdr_.rv[k], sl.ring + (2 * k + 1) * RB, RB * 2, cudaMemcpyHostToDevice, st_); }
  if (mtp_.on) cudaMemcpyAsync(mtp_.pend, sl.pend, (size_t)H_ * 2, cudaMemcpyHostToDevice, st_);
#ifdef KVX_ROTG4
  if (kvx_on_ && rotg4_ring_cap_ > 0 && sl.kvx_ring) {
    const size_t r_el = (size_t)kvh_ * rotg4_ring_cap_ * Q35_HD;
    int fi = 0;
    for (Q35Layer& Y : L_) if (Y.full && Y.kring && Y.vring) {
      cudaMemcpyAsync(Y.kring, sl.kvx_ring + (size_t)(2 * fi + 0) * r_el, r_el * 2, cudaMemcpyHostToDevice, st_);
      cudaMemcpyAsync(Y.vring, sl.kvx_ring + (size_t)(2 * fi + 1) * r_el, r_el * 2, cudaMemcpyHostToDevice, st_);
      ++fi;
    }
  }
#endif
  fa2_sc_layer_ = -1; fa2_sc_rot_end_ = 0;
  pos_ = sl.pos; last_M_ = 0; pre_committed_ = false; launch_set_int(d_pos_, pos_, st_);
  sl.tick = ++sh_tick_; sh_last_ = i;
  cudaStreamSynchronize(st_);
  if (peer_) {
    DevGuard gp(peer_->dev_id_);
    const int pi = peer_->snap_best(sl.pos);
    if (pi < 0 || peer_->snap_slot_pos(pi) != sl.pos) throw std::runtime_error("snap_load: peer missing matching snapshot");
    peer_->snap_load_slot(pi);
  }
  const cudaError_t e = cudaGetLastError(); if (e != cudaSuccess) throw std::runtime_error(std::string("snap_load: ") + cudaGetErrorString(e));
}
// Build the graphs of the wide copy passes (32 with the exact-sum GEMV, 48 and 64 rows, current sampling mode) and of the commit replays that recompute the conv
// outputs (1..64 rows), so that the first wide pass of a request does not pay for the capture.  Nothing is run.
void Engine35::prepare_wide(int max_rows) {
  if (tp_size_ > 1 || !wide_ok_ || mtp_.on || max_rows <= HM_ || !wide_mask_) return;   // 0.1.7: only the widths that are open (set_opt 38)
  max_rows = std::min(max_rows, (wide_mask_ & 4) ? 64 : ((wide_mask_ & 2) ? 48 : 32));
  replay_fence(); cudaStreamSynchronize(st_); cudaStreamSynchronize(st2_);
  for (int M : {32, 48, 64}) {
    if (!(wide_mask_ & (M == 32 ? 1 : (M == 48 ? 2 : 4)))) continue;
    if (M > max_rows || M > kVerifyMax || (M == 32 && xw_rows_ < 32)) continue;   // 32-row copy passes only with the exact-sum GEMV
    const int key = M * 64 + HEAD_ALL * 4 + 2 + (opt_kconv_ ? (1 << 30) : 0) + (wk_pass(M, false, HEAD_ALL) ? (1 << 29) : 0) + (atx_ ? (1 << 28) : 0) + (smp_ ? (1 << 27) : 0);
    if (pgraph_.count(key)) continue;
    cudaGraph_t g; cudaGraphExec_t ge; cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal); pass_body(M, false, nlayers_, HEAD_ALL, true, false, false);
    cudaStreamEndCapture(st_, &g);
    if (cudaGraphInstantiate(&ge, g, 0) != cudaSuccess) throw std::runtime_error("prepare_wide: graph instantiate failed");
    cudaGraphDestroy(g); pgraph_.emplace(key, ge);
  }
  if (opt_replay_graph_) {
    for (int rows = 1; rows <= std::min(max_rows, (int)kVerifyMax); ++rows) {
      if (rgraph_.count(rows)) continue;
      cudaGraph_t g; cudaGraphExec_t ge; cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal);
      replay_body(rows, /*keep=*/false);
      cudaStreamEndCapture(st_, &g);
      if (cudaGraphInstantiate(&ge, g, 0) != cudaSuccess) throw std::runtime_error("prepare_wide: replay graph instantiate failed");
      cudaGraphDestroy(g); rgraph_.emplace(rows, ge);
    }
  }
  const cudaError_t e = cudaGetLastError(); if (e != cudaSuccess) throw std::runtime_error(std::string("prepare_wide: ") + cudaGetErrorString(e));
}
// 0.1.7: open or close widths of copy passes. On 8.x the passes of 17..64 rows use the exact-sum GEMV only while a width is open.
void Engine35::set_wide_mask(int mask) {
  const int m = wide_ok_ ? (mask & 7) : 0;
  if (!wide_native()) {
    const int r = (xw_arch_ && xw_env_ && m) ? 64 : 16;
    if (r != xw_rows_) { drop_pass_graphs(); xw_rows_ = r; }
  }
  if (!m && wide_mask_) {                                               // no wide copy pass will run: free the commit graphs that
    for (auto it = rgraph_.begin(); it != rgraph_.end();)               // recompute the conv outputs (rebuilt if ever needed)
      if (it->first < 1000) { cudaGraphExecDestroy(it->second); it = rgraph_.erase(it); } else ++it;
  }
  wide_mask_ = m;
}
void Engine35::time_cycle(const int32_t* ids, int M, int iters, float* ms) {
  if (M < 2 || M > kVerifyMax || (M > HM_ && (!wide_ok_ || mtp_.on))) throw std::runtime_error("time_cycle: M must be 2..16 (2..64 where wide passes are allowed)");
  if (iters < 1 || iters > 4096) throw std::runtime_error("time_cycle: iters must be 1..4096");
  const int p0 = pos_;
  if (p0 < 1 || p0 + M > max_ctx_) throw std::runtime_error("time_cycle: read a prompt first; the position plus M must fit the context");
  using clk = std::chrono::steady_clock;
  std::vector<int32_t> am((size_t)M), ti((size_t)M * 8);
  std::vector<clk::time_point> t((size_t)iters + 1);
  for (int i = 0; i < iters; ++i) {
    t[(size_t)i] = clk::now();
    verify(ids, M, 1, am.data(), ti.data(), nullptr);                   // as the copy loop: graph, all rows through the head, top-8
    commit(M - 1);                                                      // all rows accepted (16 rows: the kept conv outputs)
    if (bdr_.on) { if (M > HM_) bdraft_ctx(0, M, p0); else bdraft_step(M, p0, 0, 1); }   // the drafter reads the committed rows
    pos_ = p0; launch_set_int(d_pos_, pos_, st_);                       // back to the same position for the next cycle
    if (peer_) { DevGuard g(peer_->dev_id_); peer_->pos_ = p0; launch_set_int(peer_->d_pos_, p0, peer_->st_); }
  }
  replay_fence(); cudaStreamSynchronize(st_);
  t[(size_t)iters] = clk::now();
  for (int i = 0; i < iters; ++i) ms[i] = (float)std::chrono::duration<double, std::milli>(t[(size_t)i + 1] - t[(size_t)i]).count();
  const cudaError_t e = cudaGetLastError(); if (e != cudaSuccess) throw std::runtime_error(std::string("time_cycle: ") + cudaGetErrorString(e));
}
int Engine35::wide_state(int32_t* out, int n) const {
  size_t fr = 0, tot = 0; cudaMemGetInfo(&fr, &tot);
  int32_t v[32] = {};
  v[0] = 1; v[1] = code_arch_; v[2] = cc_; v[3] = m_.sm_count; v[4] = wide_ok_ ? 1 : 0; v[5] = xw_arch_; v[6] = xw_rows_; v[7] = wide_mask();
  v[8] = wide_pref_; v[9] = wide_native() ? 1 : 0;
  for (int i = 0; i < 4; ++i) v[10 + i] = wide_t_us_[i];
  v[14] = (int32_t)(fr >> 20); v[15] = (int32_t)(tot >> 20); v[16] = pci_[0]; v[17] = pci_[1]; v[18] = pci_[2];
  for (int i = 0; i < 4; ++i) { uint32_t w = 0; for (int b = 0; b < 4; ++b) w = (w << 8) | uuid_[4 * i + b]; v[19 + i] = (int32_t)w; }
  v[23] = code_arch_test_; v[24] = sass_arch_; v[25] = mtp_.on ? 1 : 0; v[26] = bdr_.on ? 1 : 0;
  const int k = std::max(0, std::min(n, 27));
  for (int i = 0; i < k; ++i) out[i] = v[i];
  return k;
}
int Engine35::state_hash(uint64_t* out, int max_out) {
  replay_fence(); cudaStreamSynchronize(st_);
  std::vector<uint8_t> b; int n = 0; const uint64_t H0 = 0xcbf29ce484222325ull;
  auto put = [&](uint64_t v) { if (n >= max_out) throw std::runtime_error("state_hash: output array too small"); out[n++] = v; };
  auto dev = [&](uint64_t h, const void* p, size_t bytes) { b.resize(bytes); if (bytes) cudaMemcpy(b.data(), p, bytes, cudaMemcpyDeviceToHost); return fnv_words(h, b); };
  put((uint64_t)pos_);
  for (Q35Layer& Y : L_) {
    if (!Y.full) { put(dev(H0, Y.S, (size_t)ngv_ * Q35_GD * Q35_GD * 4)); put(dev(H0, Y.hist, (size_t)3 * conv_dim_ * 2)); continue; }
    uint64_t hk = H0, hv = H0, hks = H0, hvs = H0;
    for (int kh = 0; kh < kvh_; ++kh) {
      const size_t r = (size_t)kh * max_ctx_;
      if (Y.kps_bf16) {
        hk  = dev(hk,  Y.kp + r * (size_t)kvx_stride_, (size_t)pos_ * (size_t)kvx_stride_);
        hks = dev(hks, Y.kps_bf16 + r * 4,             (size_t)pos_ * 8);
        hv  = dev(hv,  Y.vp + r * (size_t)kvx_stride_, (size_t)pos_ * (size_t)kvx_stride_);
        hvs = dev(hvs, Y.vps_bf16 + r * 4,             (size_t)pos_ * 8);
#ifdef KVX_ROTG4
        if (Y.ksink && rotg4_sink_ > 0) {
          const int n_live = std::min(pos_, rotg4_sink_);
          hk = dev(hk, Y.ksink + (size_t)kh * rotg4_sink_cap_ * Q35_HD, (size_t)n_live * Q35_HD * 2);
          hv = dev(hv, Y.vsink + (size_t)kh * rotg4_sink_cap_ * Q35_HD, (size_t)n_live * Q35_HD * 2);
        }
        if (Y.kring && rotg4_ring_cap_ > 0 && pos_ > 0) {
          const int start = std::max(0, pos_ - 2 * rotg4_local_);
          for (int p = start; p < pos_; ++p) {
            const size_t sl = (size_t)kh * rotg4_ring_cap_ + (p % rotg4_ring_cap_);
            hk = dev(hk, Y.kring + sl * Q35_HD, Q35_HD * 2);
            hv = dev(hv, Y.vring + sl * Q35_HD, Q35_HD * 2);
          }
        }
#endif
      } else if (kv8_) {
        if (Y.kp) { hk = dev(hk, Y.kp + r * (32 * tbcap_kb_), (size_t)pos_ * (32 * tbcap_kb_)); hks = dev(hks, Y.kps + r, (size_t)pos_ * 4); }
        else { hk = dev(hk, Y.k8 + r * Q35_HD, (size_t)pos_ * Q35_HD); hks = dev(hks, Y.ks + r, (size_t)pos_ * 4); }
        if (Y.vp) { hv = dev(hv, Y.vp + r * (32 * tbcap_kb_), (size_t)pos_ * (32 * tbcap_kb_)); hvs = dev(hvs, Y.vps + r, (size_t)pos_ * 4); }
        else { hv = dev(hv, Y.v8 + r * Q35_HD, (size_t)pos_ * Q35_HD); hvs = dev(hvs, Y.vs + r, (size_t)pos_ * 4); } }
      else { hk = dev(hk, Y.kc + r * Q35_HD, (size_t)pos_ * Q35_HD * 2); hv = dev(hv, Y.vc + r * Q35_HD, (size_t)pos_ * Q35_HD * 2); }
    }
    put(hk); put(hv); if (kv8_) { put(hks); put(hvs); }
  }
  if (mtp_.on && mtp_.hist) put(dev(H0, mtp_.hist, (size_t)pos_ * H_ * 2));
  for (auto& passL : loop_L_) {
    for (Q35Layer& E : passL) {
      if (!E.full) {
        put(dev(H0, E.S, (size_t)ngv_ * Q35_GD * Q35_GD * 4));
        put(dev(H0, E.hist, (size_t)3 * conv_dim_ * 2));
      }
    }
  }
  if (loop_.on && loop_.d_think_state) put(dev(H0, loop_.d_think_state, sizeof(int32_t)));
  const cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) throw std::runtime_error(std::string("state_hash: ") + cudaGetErrorString(e));
  return n;
}

int Engine35::hist_dump(int layer, uint16_t* out, int max_words) {
  if (layer < 0 || layer >= (int)L_.size()) throw std::runtime_error("hist_dump: layer");
  const int n = 3 * conv_dim_;
  if (!out || max_words < n) throw std::runtime_error("hist_dump: buffer too small");
  cudaStreamSynchronize(st_);        // no replay_fence: it disturbs the pass that follows the dump
  if (cudaMemcpy(out, L_[(size_t)layer].hist, (size_t)n * 2, cudaMemcpyDeviceToHost) != cudaSuccess)
    throw std::runtime_error("hist_dump: copy failed");
  return n;
}

int Engine35::layer_hash(int layer, int which, uint64_t* out) {
  if (layer < 0 || layer >= (int)L_.size()) throw std::runtime_error("layer_hash: layer");
  if (!out) throw std::runtime_error("layer_hash: out");
  const Q35Layer& Y = L_[(size_t)layer];
  const void* p = which == 0 ? (const void*)Y.hist : (const void*)Y.S;
  const size_t bytes = which == 0 ? (size_t)3 * conv_dim_ * 2 : (size_t)ngv_ * Q35_GD * Q35_GD * 4;
  if (!p) { *out = 0ull; return 0; }        // a layer without this buffer (never a failure)
  std::vector<uint8_t> b(bytes);
  cudaStreamSynchronize(st_);
  if (cudaMemcpy(b.data(), p, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) throw std::runtime_error("layer_hash: copy failed");
  *out = fnv_words(0xcbf29ce484222325ull, b);
  return 0;
}

void Engine35::load_bdraft(const std::string& path) {
  DevMemScope instance_owner(this);
  if (shared_weights_) {
    const auto f = std::filesystem::canonical(path);
    const std::string id = f.string() + ":" + std::to_string(std::filesystem::file_size(f)) + ":" +
      std::to_string(std::filesystem::last_write_time(f).time_since_epoch().count());
    std::lock_guard<std::mutex> guard(shared_weights_->mutex);
    if (!shared_weights_->draft_path.empty() && shared_weights_->draft_path != id)
      throw std::runtime_error("shared instances require the same drafter file");
    shared_weights_->draft_path = id;
  }
  bdr_.c.open(path);
  if (bdr_.c.model.arch != "bdraft2") throw std::runtime_error("load_bdraft: not a bdraft2 container: " + path);
  static const char* FN[9] = {"q", "k", "v", "o", "gate", "up", "down", "akp", "mkp"};
  auto mk = [&](const std::string& name) { DevTensor t = up(name, 0, &bdr_.c); t.part = reinterpret_cast<float*>(dz35<long long>((size_t)16 * t.dev.N * 8)); return t; };
  bdr_.fc = mk("bdraft2.fc");
  for (int i = 0; i < 5; ++i) for (int k = 0; k < 9; ++k) bdr_.L[i][k] = mk("bdraft2.layers." + std::to_string(i) + "." + FN[k]);
  bdr_.hnorm = vec("bdraft2.hidden_norm", 5120, &bdr_.c); bdr_.fnorm = vec("bdraft2.norm", 5120, &bdr_.c);
  for (int i = 0; i < 5; ++i) {
    const std::string pf = "bdraft2.layers." + std::to_string(i) + ".";
    bdr_.ln1[i] = vec(pf + "ln1", 5120, &bdr_.c); bdr_.ln2[i] = vec(pf + "ln2", 5120, &bdr_.c);
    bdr_.qn[i] = vec(pf + "q_norm", 128, &bdr_.c); bdr_.kn[i] = vec(pf + "k_norm", 128, &bdr_.c);
    bdr_.abase[i] = vec(pf + "abase", 4 * 5120, &bdr_.c); bdr_.mbase[i] = vec(pf + "mbase", 4 * 5120, &bdr_.c);
    bdr_.rk[i] = dz35<uint16_t>((size_t)8 * 2048 * 128 * 2); bdr_.rv[i] = dz35<uint16_t>((size_t)8 * 2048 * 128 * 2);
  }
  bdr_.hp = vec("bdraft2.sel.hp", (size_t)256 * 5120, &bdr_.c);
  bdr_.pc = vec("bdraft2.sel.pred", (size_t)V_ * 256, &bdr_.c); bdr_.sc = vec("bdraft2.sel.succ", (size_t)V_ * 256, &bdr_.c);
  bdr_.signs = bdr_.fc.signs_in;                                       
  bdr_.x = dz35<float>((size_t)16 * 25600 * 4); bdr_.x1 = dz35<float>((size_t)BDR_B * 5120 * 4); bdr_.x2 = dz35<float>((size_t)BDR_B * 5120 * 4);
  bdr_.r = dz35<float>(16 * 4); bdr_.alpha = dz35<float>((size_t)16 * 50 * 4); bdr_.us = dz35<float>(16 * 4); bdr_.qx = dz35<int8_t>((size_t)16 * 25600);
  bdr_.h = dz35<float>((size_t)BDR_B * 5120 * 4); bdr_.dyn = dz35<float>((size_t)BDR_B * 1280 * 4); bdr_.att = dz35<float>((size_t)BDR_B * 4096 * 4);
  bdr_.yq = dz35<float>((size_t)BDR_B * 4096 * 4); bdr_.yk = dz35<float>((size_t)16 * 1024 * 4); bdr_.yv = dz35<float>((size_t)16 * 1024 * 4);
  bdr_.yo = dz35<float>((size_t)BDR_B * 5120 * 4); bdr_.yd = dz35<float>((size_t)BDR_B * 5120 * 4); bdr_.yfc = dz35<float>((size_t)16 * 5120 * 4);
  bdr_.yg = dz35<float>((size_t)BDR_B * 17408 * 4); bdr_.yu = dz35<float>((size_t)BDR_B * 17408 * 4); bdr_.ys = dz35<float>((size_t)BDR_B * 17408 * 4);
  bdr_.hf = dz35<float>((size_t)BDR_J * 5120 * 4); bdr_.lg = dz35<float>((size_t)BDR_J * V_ * 4); bdr_.hacc = dz35<long long>((size_t)BDR_B * V_ * 8);
  bdr_.tval = dz35<float>(BDR_J * 16 * 4); bdr_.tidx = dz35<int>(BDR_J * 16 * 4); bdr_.hpv = dz35<float>(BDR_J * 256 * 4);
  bdr_.ids = dz35<int>(BDR_B * 4); bdr_.pos = dz35<int>(4); bdr_.out = dz35<int>(BDR_B * 4); bdr_.cpos = dz35<int>(4);
  bdr_.apart = dz35<float>(bdr_attn_part_bytes()); bdr_.tcv = dz35<float>(BDR_J * bdr_topk_cand() * 4); bdr_.tci = dz35<int>(BDR_J * bdr_topk_cand() * 4);
  bdr_.cpl = dz35<int>(4); launch_set_int(bdr_.cpl, -1, st_);
  const int caps[5] = {5, 19, 33, 47, 61}; set_capture(caps, 5);
  { bool own = false; for (const auto& t : bdr_.c.tensors) own |= t.name == "bdraft2.head_sub";          
    const char* s = std::getenv("YSKN_BDR_SUB");                      
    if (own || (s && s[0])) {
      const Container* C = &bdr_.c; std::string hn = "bdraft2.head_sub", in = "bdraft2.head_sub_ids";
      if (!own) { bdr_.csub.open(s); C = &bdr_.csub; hn = "mtp.head"; in = "mtp.head_ids"; }
      bdr_.hsub = up(hn, C->tensor(hn).cols / 512, C); bdr_.nsub = bdr_.hsub.dev.N;
      const VectorDesc& v = C->vector(in); if (v.dtype != "i32" || v.n != bdr_.nsub) throw std::runtime_error("load_bdraft: " + in);
      bdr_.sub_ids = dz35<int>((size_t)bdr_.nsub * 4); upload_weight35(bdr_.sub_ids, C->at<int32_t>(v.off), (size_t)bdr_.nsub * 4);
      const char* o = std::getenv("YSKN_BDR_SUB_ON"); bdr_.sub_on = (o && o[0]) ? std::atoi(o) : 1; } }
  { 
    
    
    
    const char* s = std::getenv("YSKN_BDR_SHEAD"); const char* m = std::getenv("YSKN_BDR_SHEAD_M");
    const bool off = s && std::strcmp(s, "0") == 0, expl = s && s[0] && !off;
    auto bad_m = [](int M) { return M && (M < 16 || M > BDR_SHEAD_CAP || M % 8); };
    if (expl) {
      load_shead(s);
      const int M = (m && m[0]) ? std::atoi(m) : 0;
      if (bad_m(M)) throw std::runtime_error("load_bdraft: YSKN_BDR_SHEAD_M must be 0 or 16..2048, a multiple of 8");
      bdr_.sk_m = M;
    } else if (!off) {
      std::string fn = path; const size_t sl = fn.find_last_of("/\\"), dot = fn.find_last_of('.');
      fn = (dot != std::string::npos && (sl == std::string::npos || dot > sl) ? fn.substr(0, dot) : fn) + ".shead";
      const int M = (m && m[0]) ? std::atoi(m) : 512;
      if (bad_m(M)) throw std::runtime_error("load_bdraft: YSKN_BDR_SHEAD_M must be 0 or 16..2048, a multiple of 8");
      std::FILE* t = M > 0 ? std::fopen(fn.c_str(), "rb") : nullptr;
      if (t) {
        std::fclose(t);
        size_t fr = 0, tot = 0; cudaMemGetInfo(&fr, &tot);
        const size_t need = (size_t)BDR_SHEAD_R * 5120 * 4 + (size_t)V_ * (BDR_SHEAD_R + 5120 + 8) + ((size_t)2 << 30);
        if (fr < need) std::fprintf(stderr, "[qwen3_5] SHEAD skipped: %.1f GB free on the GPU, %.1f GB needed\n", fr / 1e9, need / 1e9);
        else {
          try { load_shead(fn.c_str()); bdr_.sk_m = M; }
          catch (const std::exception& ex) { free_shead(); cudaGetLastError(); std::fprintf(stderr, "[qwen3_5] SHEAD skipped: %s\n", ex.what()); }
        }
      }
    } }
  { bdr_.alt = dz35<int>(BDR_B * 4); bdr_.alt3 = dz35<int>(BDR_B * 4); bdr_.marg = dz35<float>(BDR_B * 4); bdr_.hb_cfg = dz35<int>(16 * 4); bdr_.hb_go = dz35<int>(4);   
    #include "hcap_tables.inc"
    std::vector<float> tb; tb.insert(tb.end(), HB_EDGES, HB_EDGES + 11); tb.insert(tb.end(), HB_PI, HB_PI + 84); tb.insert(tb.end(), HB_RHO, HB_RHO + 84); tb.insert(tb.end(), HB_RHO3, HB_RHO3 + 84);
    bdr_.hb_tab = dz35<float>(tb.size() * 4); cudaMemcpy(bdr_.hb_tab, tb.data(), tb.size() * 4, cudaMemcpyHostToDevice);
    const char* h = std::getenv("YSKN_HCAP"); bdr_.hb_on = (h && h[0]) ? std::atoi(h) : 1; }   
  bdr_.on = true;
  cudaStreamSynchronize(st_);
  const cudaError_t e = cudaGetLastError(); if (e != cudaSuccess) throw std::runtime_error(std::string("load_bdraft: ") + cudaGetErrorString(e));
}


void Engine35::load_shead(const char* path) {
  DevMemScope dm_scope(this);
  std::FILE* f = std::fopen(path, "rb");
  if (!f) throw std::runtime_error(std::string("SHEAD: cannot open ") + path);
  // RTX Spark: drop the file (1.4 GB) from the page cache once it is on the GPU (devmem.hpp, drop_file_cache).
#if defined(_WIN32)
  struct Closer { std::FILE* f; ~Closer() { std::fclose(f); } } closer{f};
#else
  struct Closer { std::FILE* f; ~Closer() { drop_file_cache(fileno(f)); std::fclose(f); } } closer{f};
#endif
  char magic[8]; int32_t hd[4];
  if (std::fread(magic, 1, 8, f) != 8 || std::memcmp(magic, "SHEAD001", 8) != 0 || std::fread(hd, 4, 4, f) != 4) throw std::runtime_error("SHEAD: bad header");
  if (hd[0] != V_ || hd[1] != 5120 || hd[2] != BDR_SHEAD_R) throw std::runtime_error("SHEAD: (V, H, r) of the file do not match the engine");
  const size_t V = (size_t)V_, R = BDR_SHEAD_R, H = 5120, BUF = (size_t)16 << 20;
  char* buf = nullptr;                                                   
  if (cudaMallocHost(&buf, BUF) != cudaSuccess || !buf) throw std::runtime_error("SHEAD: no pinned staging buffer");
  struct Pin { char* p; ~Pin() { cudaFreeHost(p); } } pin{buf};
  auto rd = [&](void* dst, size_t bytes) {
    for (size_t done = 0; done < bytes;) {
      const size_t n = std::min(BUF, bytes - done);
      if (std::fread(buf, 1, n, f) != n) throw std::runtime_error("SHEAD: file too short");
      const cudaError_t ce = cudaMemcpy(static_cast<char*>(dst) + done, buf, n, cudaMemcpyHostToDevice);
      if (ce != cudaSuccess) throw std::runtime_error(std::string("SHEAD: upload failed: ") + cudaGetErrorString(ce));
      done += n;
    } };
  const auto sk_file = std::filesystem::canonical(path);
  const std::string sk_key = sk_file.string() + ":" + std::to_string(std::filesystem::file_size(sk_file)) + ":" +
    std::to_string(std::filesystem::last_write_time(sk_file).time_since_epoch().count());
  auto payload = [&](const char* name, size_t bytes) {
    const auto offset = _ftelli64(f);
    void* p = shared35_buffer(shared_weights_, sk_key + name, bytes, [&](void* dst) { rd(dst, bytes); });
    if (_fseeki64(f, offset + bytes, SEEK_SET)) throw std::runtime_error("shared head seek failed");
    return p;
  };
  bdr_.sk_bt = static_cast<float*>(payload("/bt", R * H * 4));
  bdr_.sk_a = static_cast<int8_t*>(payload("/a", V * R));
  bdr_.sk_as = static_cast<float*>(payload("/as", V * 4));
  bdr_.sk_w = static_cast<int8_t*>(payload("/w", V * H));
  bdr_.sk_ws = static_cast<float*>(payload("/ws", V * 4));
  if (std::fgetc(f) != EOF) throw std::runtime_error("SHEAD: trailing bytes after w_s");
  bdr_.sk_q = dz35<float>((BDR_J + 1) * R * 4); bdr_.sk_s = dz35<float>((BDR_J + 1) * V * 4); bdr_.sk_hist = dz35<unsigned>((size_t)BDR_SHEAD_HIST * 4);
  bdr_.sk_thr = dz35<int>(4 * BDR_J * 4); bdr_.sk_ci = dz35<int>((size_t)BDR_J * BDR_SHEAD_CAP * 4); bdr_.sk_cv = dz35<float>((size_t)BDR_J * BDR_SHEAD_CAP * 4);
  bdr_.sk_grid = bdr_shead_grid();
  cudaDeviceSynchronize();                                               
  const cudaError_t e = cudaGetLastError(); if (e != cudaSuccess) throw std::runtime_error(std::string("SHEAD: ") + cudaGetErrorString(e));
  size_t fr = 0, tot = 0; cudaMemGetInfo(&fr, &tot);
  std::fprintf(stderr, "[qwen3_5] SHEAD drafter head loaded (%s): rank %d, %.2f GB, score grid %d blocks; GPU free %.1f / %.1f GB\n", path, (int)R,
               (double)(R * H * 4 + V * (R + H + 8)) / 1e9, bdr_.sk_grid, fr / 1e9, tot / 1e9);
}
void Engine35::free_shead() {                                            
  for (void* p : {(void*)bdr_.sk_bt, (void*)bdr_.sk_a, (void*)bdr_.sk_as, (void*)bdr_.sk_w, (void*)bdr_.sk_ws, (void*)bdr_.sk_q, (void*)bdr_.sk_s,
                  (void*)bdr_.sk_hist, (void*)bdr_.sk_thr, (void*)bdr_.sk_ci, (void*)bdr_.sk_cv}) if (p) {
    bool shared = false;
    if (shared_weights_) for (const auto& kv : shared_weights_->blobs) if (kv.second == p) shared = true;
    if (!shared) cudaFree(p);
  }
  bdr_.sk_bt = bdr_.sk_as = bdr_.sk_ws = bdr_.sk_q = bdr_.sk_s = bdr_.sk_cv = nullptr; bdr_.sk_a = bdr_.sk_w = nullptr; bdr_.sk_hist = nullptr;
  bdr_.sk_thr = bdr_.sk_ci = nullptr; bdr_.sk_m = 0; bdr_.sk_grid = 0;
}
static int bdr_lno_cfg() { static const int v = [] { const char* e = std::getenv("YSKN_BDR_CFG"); return e && e[0] ? std::atoi(e) : -1; }(); return v; }   
void Engine35::bdr_gemv(std::initializer_list<DevTensor*> ts, int M) {
  GemvLaunch P{}; P.M = M; P.stage_bytes = 0;
  for (DevTensor* t : ts) {
    const int ctas = (t->dev.N / 64 + GEMV_WARPS - 1) / GEMV_WARPS;
    P.seg[P.n_seg] = GemvSeg{t->dev, t->part, P.n_ctas}; P.max_workers = std::max(P.max_workers, t->dev.n_workers); P.n_seg++; P.n_ctas += ctas;
  }
  P.qx = bdr_.qx; P.alpha = bdr_.alpha; P.xsum = 1; P.us_out = bdr_.us;
  P.lno_cfg = bdr_lno_cfg();   
  if (!lnord_eligible(P)) throw std::runtime_error("bdraft: GEMV launch not LNORD-eligible");
  launch_lnord(P, st_);
  chk_after(ts, M, bdr_.qx, bdr_.alpha);
}
void Engine35::bdr_ctx_rows(const float* x_dev, int row0, int m) {   
  constexpr int D = 5120;
  auto acc = [](DevTensor& t) { return reinterpret_cast<long long*>(t.part); };
  if (x_dev) launch_bdr_a8(x_dev, 25600, 25600, nullptr, nullptr, bdr_.signs, nullptr, bdr_.qx, bdr_.alpha, m, st_);
  else if(dctx_q_){
    cudaMemcpyAsync(bdr_.qx,dctx_q_+(size_t)row0*25600,(size_t)m*25600,cudaMemcpyDeviceToDevice,st_);
    cudaMemcpyAsync(bdr_.alpha,dctx_a_+(size_t)row0*50,(size_t)m*50*4,cudaMemcpyDeviceToDevice,st_);
  }
  else launch_bdr_a8_cap(dctx_cap_ ? dctx_cap_ : cap_, dctx_cap_ ? dctx_rows_ : Pmax_, row0, bdr_.signs, bdr_.qx, bdr_.alpha, m, st_);
  bdr_gemv({&bdr_.fc}, m);
  launch_bdr_post(acc(bdr_.fc), bdr_.us, bdr_.fc.tau, D, bdr_.yfc, D, m, st_);
  launch_bdr_a8n(bdr_.yfc, D, D, eps_, bdr_.hnorm, bdr_.signs, nullptr, bdr_.qx, bdr_.alpha, m, st_);
  for (int i = 0; i < 5; ++i) {
    DevTensor* L = bdr_.L[i];
    bdr_gemv({&L[1], &L[2]}, m);
    launch_bdr_kv_ring(acc(L[1]), acc(L[2]), bdr_.us, L[1].tau, L[2].tau, bdr_.kn[i], bdr_.cpos, eps_, bdr_.rk[i], bdr_.rv[i], m, st_);
  }
}
void Engine35::bdraft_ctx(int row0, int n, int pos0) {
  if (!bdr_.on) return;
  ++sh_epoch_;
  for (int s = 0; s < n; s += 16) { launch_set_int(bdr_.cpos, pos0 + s, st_); bdr_ctx_rows(nullptr, row0 + s, std::min(16, n - s)); }
}
void Engine35::bdr_block(int rows) { bdr_block_impl(d_toks_, true, rows); }
void Engine35::bdr_block_impl(int* toks, bool hcap, int rows) {   
  constexpr int D = 5120, FF = 17408;
  if (rows < 2 || rows > BDR_B) throw std::runtime_error("bdraft: block rows must be 2..BDR_B");   
  const int R = rows, J = rows - 1;
  auto acc = [](DevTensor& t) { return reinterpret_cast<long long*>(t.part); };
  launch_bdr_block_ids(toks, 248070, bdr_.ids, R, st_);
  const uint16_t* emb = nullptr; const int* gids = nullptr; emb_src(bdr_.ids, R, emb, gids);
  launch_bdr_embed(emb, gids, bdr_.h, R, st_);
  for (int i = 0; i < 5; ++i) {
    DevTensor* L = bdr_.L[i];
    launch_bdr_a8n(bdr_.h, D, D, eps_, bdr_.ln1[i], bdr_.signs, bdr_.x1, bdr_.qx, bdr_.alpha, R, st_);
    bdr_gemv({&L[7]}, R);
    launch_bdr_dynconv_a8(acc(L[7]), bdr_.us, L[7].tau, bdr_.dyn, bdr_.x1, bdr_.abase[i], bdr_.signs, bdr_.qx, bdr_.alpha, R, st_);
    bdr_gemv({&L[0], &L[1], &L[2]}, R);
    launch_bdr_qkv_post(acc(L[0]), acc(L[1]), acc(L[2]), bdr_.us, L[0].tau, L[1].tau, L[2].tau, bdr_.qn[i], bdr_.kn[i], bdr_.pos, eps_, bdr_.yq, bdr_.yk, bdr_.yv, R, st_);
    launch_bdr_attn_part(bdr_.yq, bdr_.yk, bdr_.yv, bdr_.rk[i], bdr_.rv[i], bdr_.pos, R, bdr_.apart, st_);
    launch_bdr_attn_comb_a8(bdr_.apart, bdr_.signs, bdr_.qx, bdr_.alpha, R, st_);
    bdr_gemv({&L[3]}, R);
    launch_bdr_post_conv_res(acc(L[3]), bdr_.us, L[3].tau, bdr_.dyn, bdr_.abase[i] + 2 * D, R, bdr_.h, st_);
    launch_bdr_a8n(bdr_.h, D, D, eps_, bdr_.ln2[i], bdr_.signs, bdr_.x1, bdr_.qx, bdr_.alpha, R, st_);
    bdr_gemv({&L[8]}, R);
    launch_bdr_dynconv_a8(acc(L[8]), bdr_.us, L[8].tau, bdr_.dyn, bdr_.x1, bdr_.mbase[i], bdr_.signs, bdr_.qx, bdr_.alpha, R, st_);
    bdr_gemv({&L[4], &L[5]}, R);
    launch_bdr_glu_a8(acc(L[4]), acc(L[5]), bdr_.us, L[4].tau, L[5].tau, FF, bdr_.signs, bdr_.qx, bdr_.alpha, R, st_);
    bdr_gemv({&L[6]}, R);
    launch_bdr_post_conv_res(acc(L[6]), bdr_.us, L[6].tau, bdr_.dyn, bdr_.mbase[i] + 2 * D, R, bdr_.h, st_);
  }
  launch_bdr_a8n(bdr_.h + D, D, D, eps_, bdr_.fnorm, bdr_.signs, bdr_.hf, bdr_.qx, bdr_.alpha, J, st_);   
  if (bdr_.sk_m > 0) {                                                  
    launch_bdr_shead(bdr_.hf, bdr_.sk_bt, bdr_.sk_a, bdr_.sk_as, bdr_.sk_w, bdr_.sk_ws, V_, bdr_.sk_m, bdr_.sk_grid, bdr_.sk_q, bdr_.sk_s, bdr_.sk_hist,
                     bdr_.sk_thr, bdr_.sk_ci, bdr_.sk_cv, bdr_.tval, bdr_.tidx, J, st_);
  } else {
  const bool sub = bdr_.sub_on && bdr_.nsub > 0;
  if (!sub && tp_head_shard_) throw std::runtime_error("bdraft: sharded lm_head in TP=2 requires drafter sub-head or SHEAD (or YSKN_TP_HEAD_SHARD=0)");
  const DevTensor& HT = sub ? bdr_.hsub : head_; const int NV = sub ? bdr_.nsub : V_;   
  GemvLaunch P{}; P.M = J; P.stage_bytes = 0; P.seg[0] = GemvSeg{HT.dev, reinterpret_cast<float*>(bdr_.hacc), 0}; P.n_seg = 1;   
  P.n_ctas = (HT.dev.N / 64 + GEMV_WARPS - 1) / GEMV_WARPS; P.max_workers = HT.dev.n_workers;
  P.qx = bdr_.qx; P.alpha = bdr_.alpha; P.xsum = 1; P.us_out = bdr_.us; P.lno_cfg = bdr_lno_cfg();
  if (!lnord_eligible(P)) throw std::runtime_error("bdraft: head GEMV not LNORD-eligible");
  launch_lnord(P, st_);
  launch_bdr_post(bdr_.hacc, bdr_.us, HT.tau, NV, bdr_.lg, NV, J, st_);
  launch_bdr_topk16(bdr_.lg, NV, bdr_.tval, bdr_.tidx, J, bdr_.tcv, bdr_.tci, st_);
  if (sub) launch_bdr_map_ids(bdr_.tidx, bdr_.sub_ids, J * 16, st_);   
  }
  launch_bdr_hproj(bdr_.hf, bdr_.hp, bdr_.hpv, J, st_);
  launch_bdr_select(bdr_.hpv, bdr_.tval, bdr_.tidx, bdr_.pc, bdr_.sc, toks, bdr_.out, d_smp_, bdr_.cpl, bdr_.pos, J, st_, bdr_.alt, bdr_.marg, bdr_.alt3);
  if (hcap && bdr_.hb_on) launch_bdr_hcap(bdr_.hpv, bdr_.tval, bdr_.tidx, bdr_.pc, bdr_.sc, toks, bdr_.alt, bdr_.alt3, bdr_.marg, bdr_.hb_tab, d_wk_, bdr_.hb_cfg, bdr_.cpl, bdr_.hb_go, J, st_);   
}
void Engine35::bdraft_draft(int use_graph) { bdraft_step(0, 0, 1, use_graph); }
void Engine35::bdraft_step(int n_ctx, int pos_ctx, int draft, int use_graph) {
  if (!bdr_.on) throw std::runtime_error("bdraft_step: no drafter loaded");
  if (n_ctx < 0 || n_ctx > 16 || (n_ctx && (pos_ctx < 0 || pos_ctx + n_ctx > max_ctx_))) throw std::runtime_error("bdraft_step: bad context rows");
  if (!n_ctx && !draft) return;
  ++sh_epoch_;
  if (opt_rp_defer_) {                                                  
    SetInts S; if (n_ctx) S.set(bdr_.cpos, pos_ctx);
    if (draft) { S.set(bdr_.pos, pos_); if (bdr_.hb_on) S.set(bdr_.hb_go, bdr_.hb_pass); S.set(bdr_.cpl, (smp_ && smp_p_.version == 3) ? bdr_.cpl_pm : -1); }
    launch_set_ints(S, st_); } else {
  if (n_ctx) launch_set_int(bdr_.cpos, pos_ctx, st_);
  if (draft) { launch_set_int(bdr_.pos, pos_, st_);                    
               if (bdr_.hb_on) launch_set_int(bdr_.hb_go, bdr_.hb_pass, st_);   
               launch_set_int(bdr_.cpl, (smp_ && smp_p_.version == 3) ? bdr_.cpl_pm : -1, st_); } }   
  auto body = [&] { if (n_ctx) bdr_ctx_rows(nullptr, 0, n_ctx); if (draft) bdr_block(draft >= 2 ? BDR_B : 8); };   
  if (!use_graph) { body(); rp_launch(); return; }
  cudaGraphExec_t& ge = bdr_.sgraph[draft >= 2 ? 2 : (draft ? 1 : 0)][n_ctx];
  if (!ge) {
    cudaGraph_t g = nullptr; cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal); body(); cudaStreamEndCapture(st_, &g);
    if (!g || cudaGraphInstantiate(&ge, g, 0) != cudaSuccess) throw std::runtime_error("bdraft_step: graph capture failed");
    cudaGraphDestroy(g);
  }
  cudaGraphLaunch(ge, st_); rp_launch();                               
}
void Engine35::bdraft_ring(int layer, int slot0, int n, uint16_t* k_out, uint16_t* v_out) {
  cudaStreamSynchronize(st_);
  for (int hh = 0; hh < 8; ++hh) {
    cudaMemcpy(k_out + (size_t)hh * n * 128, bdr_.rk[layer] + ((size_t)hh * 2048 + slot0) * 128, (size_t)n * 128 * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(v_out + (size_t)hh * n * 128, bdr_.rv[layer] + ((size_t)hh * 2048 + slot0) * 128, (size_t)n * 128 * 2, cudaMemcpyDeviceToHost);
  }
}
int Engine35::bdraft_cands(int32_t* ids, float* vals) {
  if (!bdr_.on) throw std::runtime_error("bdraft_cands: no drafter loaded");
  cudaStreamSynchronize(st_);
  const cudaError_t e = cudaGetLastError(); if (e != cudaSuccess) throw std::runtime_error(std::string("bdraft_cands: ") + cudaGetErrorString(e));
  cudaMemcpy(ids, bdr_.tidx, (size_t)BDR_J * 16 * 4, cudaMemcpyDeviceToHost);
  cudaMemcpy(vals, bdr_.tval, (size_t)BDR_J * 16 * 4, cudaMemcpyDeviceToHost);
  return BDR_J;
}
int Engine35::bdraft_out(int32_t* drafts) {
  cudaMemcpyAsync(h_pin_ + PIN_GT, bdr_.out, BDR_J * 4, cudaMemcpyDeviceToHost, st_); cudaStreamSynchronize(st_);
  std::memcpy(drafts, h_pin_ + PIN_GT, BDR_J * 4); return BDR_J;
}
void Engine35::bdraft_debug(const float* feats, int n, int pos0, int32_t anchor, float* hidden, int32_t* top_ids, float* top_vals, int32_t* path) {
  if (!bdr_.on) throw std::runtime_error("bdraft_debug: no drafter loaded");
  replay_fence(); cudaStreamSynchronize(st_); ++sh_epoch_; snap_drop();
  static const int chunk = [] { const char* v = std::getenv("YSKN_BDR_CHUNK"); const int c = v ? std::atoi(v) : 16; return c >= 1 && c <= 16 ? c : 16; }();   
  for (int s = 0; s < n; s += chunk) {
    const int m = std::min(chunk, n - s);
    
    
    cudaMemcpyAsync(bdr_.x, feats + (size_t)s * 25600, (size_t)m * 25600 * 4, cudaMemcpyHostToDevice, st_);
    launch_set_int(bdr_.cpos, pos0 + s, st_); bdr_ctx_rows(bdr_.x, 0, m); cudaStreamSynchronize(st_);
  }
  cudaMemcpyAsync(d_toks_, &anchor, 4, cudaMemcpyHostToDevice, st_); cudaStreamSynchronize(st_);
  launch_set_int(bdr_.pos, pos0 + n, st_); launch_set_int(bdr_.cpl, -1, st_); bdr_block(8); cudaStreamSynchronize(st_);
  cudaMemcpy(hidden, bdr_.hf, (size_t)7 * 5120 * 4, cudaMemcpyDeviceToHost);
  cudaMemcpy(top_ids, bdr_.tidx, 7 * 16 * 4, cudaMemcpyDeviceToHost); cudaMemcpy(top_vals, bdr_.tval, 7 * 16 * 4, cudaMemcpyDeviceToHost);
  cudaMemcpy(path, bdr_.out, 7 * 4, cudaMemcpyDeviceToHost);
  const cudaError_t e = cudaGetLastError(); if (e != cudaSuccess) throw std::runtime_error(std::string("bdraft_debug: ") + cudaGetErrorString(e));
}
void Engine35::debug_hidden(const int32_t* ids, int n, int upto, int mode, float* out) {
  reset();
  if (upto < 0 || upto > nlayers_) throw std::runtime_error("debug_hidden: upto out of range");
  if (mode == 99) { flow_trace_read(out, n); return; }                   
  if (mode == 0) {
    if (n < 1 || n > Pmax_) throw std::runtime_error("debug_hidden: mode 0 needs 1..Pmax tokens");
    upload_rows(ids, n, nullptr);
    pass_body(n, true, upto, HEAD_NONE, false, false, false);
    cudaMemcpyAsync(out, h_, (size_t)n * H_ * 4, cudaMemcpyDeviceToHost, st_);
  } else {
    for (int i = 0; i < n; ++i) {
      h_pin_[PIN_IDS] = ids[i]; cudaMemcpyAsync(d_toks_, h_pin_ + PIN_IDS, 4, cudaMemcpyHostToDevice, st_); launch_set_int(d_pos_, i, st_);
      if (peer_) { DevGuard g(peer_->dev_id_); cudaMemcpyAsync(peer_->d_toks_, h_pin_ + PIN_IDS, 4, cudaMemcpyHostToDevice, peer_->st_); launch_set_int(peer_->d_pos_, i, peer_->st_); }
      pass_body(1, true, upto, HEAD_NONE, false, false, false);
      cudaStreamSynchronize(st_);
      if (peer_) { DevGuard g(peer_->dev_id_); cudaStreamSynchronize(peer_->st_); }
    }
    cudaMemcpyAsync(out, h_, (size_t)H_ * 4, cudaMemcpyDeviceToHost, st_);
  }
  cudaStreamSynchronize(st_);
  const cudaError_t e = cudaGetLastError(); if (e != cudaSuccess) throw std::runtime_error(std::string("debug_hidden: ") + cudaGetErrorString(e));
}
} 
