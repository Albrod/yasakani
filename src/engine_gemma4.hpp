// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
#pragma once

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <map>
#include <string>
#include <vector>
#include <cuda_runtime.h>
#include "model.hpp"
#include "q35.hpp"
#include "args.hpp"
#include "core/cancel_token.hpp"
#include "core/steer_hook.cuh"

#ifndef YSKN_UNLIKELY
#  if defined(__GNUC__) || defined(__clang__)
#    define YSKN_UNLIKELY(x) __builtin_expect(!!(x), 0)
#  else
#    define YSKN_UNLIKELY(x) (!!(x))
#  endif
#endif

namespace yskn {

constexpr int G4_H = 5632;          // padded physical width (11 * 512)
constexpr int G4_LH = 5376;         // logical Gemma 4 31B hidden_size (21 * 256)
constexpr int G4_FFN = 21504;       // 42 * 512
constexpr int G4_NH = 32;
constexpr int G4_SL_KVH = 16;
constexpr int G4_GL_KVH = 4;
constexpr int G4_SL_HD = 256;
constexpr int G4_GL_HD = 512;
constexpr int G4_SW = 1024;
constexpr int G4_SW_RING = 2048;    // power-of-2 ring >= SW + kVerifyMax (1024 + 64)
constexpr int G4_SPLITS_SL = 16;
constexpr int G4_SPLITS_GL = 32;
constexpr int G4_ROTG4_SINK = 16;
constexpr int G4_ROTG4_SINK_CAP = 32;
constexpr int G4_ROTG4_LOCAL_SHIFT = 9;    // 512..1023 exact BF16 recent window
constexpr int G4_ROTG4_RING_CAP = 1088;    // ceil32(Mmax=64 + 2*512) = 34 * 32

struct G4Layer {
  bool global = false;              // false = sliding_attention (50), true = full_attention k_eq_v (10)
  DevTensor q, k, v, o, gate, up, down;
  uint16_t *ln1 = nullptr, *post_attn_ln = nullptr, *pre_ffn_ln = nullptr, *post_ffn_ln = nullptr;
  uint16_t *qn = nullptr, *kn = nullptr, *scalar = nullptr;
  // Sliding-window KV cache: BF16 [G4_SL_KVH, G4_SW_RING, G4_SL_HD]
  uint16_t *kc = nullptr, *vc = nullptr;
  // Global RotG4 4-bit KV cache (G4_GL_HD = 512 = 2x256):
  //   kp/vp: [G4_GL_KVH * max_ctx * 256] B, kps/vps: [G4_GL_KVH * max_ctx * 8] uint16_t
  //   ksink/vsink: [G4_GL_KVH * G4_ROTG4_SINK_CAP * 512] BF16 exact sink sidecar
  //   kring/vring: [G4_GL_KVH * G4_ROTG4_RING_CAP * 512] BF16 exact recent-window ring
  uint8_t *kp = nullptr, *vp = nullptr;
  uint16_t *kps = nullptr, *vps = nullptr;
  uint16_t *ksink = nullptr, *vsink = nullptr;
  uint16_t *kring = nullptr, *vring = nullptr;
};

struct G4Bdraft {
  bool on = false;
  Container c;
  DevTensor fc;
  DevTensor L[5][9];                // q, k, v, o, gate, up, down, akp, mkp
  uint16_t *hnorm = nullptr, *fnorm = nullptr;
  uint16_t *ln1[5] = {}, *ln2[5] = {}, *qn[5] = {}, *kn[5] = {}, *abase[5] = {}, *mbase[5] = {};
  uint16_t *rk[5] = {}, *rv[5] = {};
  uint16_t *hp = nullptr, *pc = nullptr, *sc = nullptr;
  const int8_t* signs = nullptr;
  int mask_id = 4;
  int tap_layers[5] = {0, 16, 28, 46, 58};

  float *x1 = nullptr, *yfc = nullptr, *h = nullptr, *dyn = nullptr;
  float *yq = nullptr, *yk = nullptr, *yv = nullptr, *apart = nullptr;
  float *hf = nullptr, *lg = nullptr, *tval = nullptr, *hpv = nullptr, *tcv = nullptr;
  long long *hacc = nullptr;
  int *tidx = nullptr, *tci = nullptr, *ids = nullptr, *pos = nullptr, *cpos = nullptr, *out = nullptr, *cpl = nullptr;
  float *alpha = nullptr, *us = nullptr;
  int8_t *qx = nullptr;

  // SHEAD001 fast rank-512 + INT8 rescore head
  int sk_m = 0, sk_grid = 0;
  float *sk_bt = nullptr, *sk_as = nullptr, *sk_ws = nullptr, *sk_q = nullptr, *sk_s = nullptr, *sk_cv = nullptr;
  int8_t *sk_a = nullptr, *sk_w = nullptr;
  unsigned *sk_hist = nullptr;
  int *sk_thr = nullptr, *sk_ci = nullptr;

  // HCAP / branch-tree support
  int hb_on = 0, hb_pass = 0, cpl_pm = -1;
  int *alt = nullptr, *alt3 = nullptr, *hb_cfg = nullptr, *hb_go = nullptr;
  float *marg = nullptr, *hb_tab = nullptr;

  cudaGraphExec_t sgraph[17][3] = {};
};

class EngineGemma4 {
public:
  static constexpr bool kVerifyRows = false;
  static constexpr int kVerifyMax = 64;

  EngineGemma4(const std::string& path, int max_ctx, int flags);
  ~EngineGemma4();

  void reset();
  int  prefill(const int32_t* ids, int n);
  int  prefill_rows(const int32_t* ids, int n, int32_t* out_argmax, int32_t* top_ids, float* top_vals);
  void decode(int32_t* out, int steps);
  void nll(const int32_t* ids, int n, float* out);
  void logits(float* out);
  void hidden_rows(int n, float* out);
  void logits_rows(int row0, int n, float* out);

  int  position() const { return pos_; }
  int  vocab() const { return V_; }
  int  max_ctx() const { return max_ctx_; }
  int  state_hash(uint64_t* out, int max_out);

  void verify(const int32_t* ids, int M, int use_graph, int32_t* out_argmax, int32_t* top_ids, float* top_vals,
              const int32_t* targets = nullptr, float* out_nll = nullptr);
  void commit(int n_accept);

  void set_verify_tokens(const int32_t* ids, int first_row, int n);
  int32_t get_verify_token(int row);
  void verify_device(int M, int use_graph, int32_t* out_argmax, int32_t* out_toks, int32_t* top_ids, float* top_vals = nullptr);

  // Stubs & SpecxT interface compatibility with Engine35
  bool has_draft() const { return false; }
  void load_draft(const std::string& path, const std::string& head_ids_path);
  void draft_round(int, int, int, int) {}
  void draft_catchup(int, int, const int32_t*, int) {}
  void draft_steps(int, int) {}
  void hist_store(int, int) {}
  void set_specx_scope(bool on) { specx_scope_ = on; }
  void set_opt(int key, int value);
  void set_suppress(const int32_t* ids, int n);
  void request_cancel() noexcept { cancel_.request(); }
  void clear_cancel() noexcept { cancel_.clear(); }
  bool is_cancelled() const noexcept { return cancel_.is_cancelled(); }
  void steer_add(const std::string& raw_spec);
  void steer_clear() noexcept;
  int  steer_count() const noexcept { return steer_.count(); }
  bool steer_active() const noexcept { return steer_.has_any(); }
  size_t steer_vram_bytes() const noexcept;
  float time_verify(int M, int mask, int iters);

  // Block drafter
  void load_bdraft(const std::string& path);
  bool has_bdraft() const { return bdr_.on; }
  void bdraft_ctx(int row0, int n, int pos0);
  void bdraft_draft(int use_graph);
  void bdraft_step(int n_ctx, int pos_ctx, int draft, int use_graph);
  int  bdraft_out(int32_t* drafts);
  int  bdraft_cands(int32_t* ids, float* vals);

  // Wide copy & branch-tree hooks used by SpecxT
  bool wide_ok() const { return wide_ok_; }
  int  wide_mask() const { return wide_ok_ ? wide_mask_ : 0; }
  int  wide_t_init_us(int i) const { return (i >= 0 && i < 4) ? wide_t_us_[i] : 0; }
  int  xw_rows() const { return 64; }
  bool edit_copy_enabled() const { return edit_copy_; }
  void prepare_wide(int max_rows);
  void time_cycle(const int32_t* ids, int M, int iters, float* ms);
  int  wide_state(int32_t* out, int n) const;
  bool greedy_on() const { return smp_ == 0; }
  bool hcap_on() const { return bdr_.on && bdr_.hb_on != 0; }
  void hcap_pass(int m) { bdr_.hb_pass = m; }
  void hcap_cfg(int* out16) const;
  void lfrow_table(const uint8_t* tab48);
  void lfrow_device_table();
  void lfrow_fill(int, int) {}
  void lfrow_promote(int src, int dst);

  // Prompt snapshots: up to YSKN_SNAP_SLOTS saved states in pinned host memory (0 extra VRAM)
  int  prefill_chunk() const { return Pmax_; }
  void snap_set_seq(const int32_t* ids, int n) { sh_seq_.assign(ids, ids + n); }
  const std::vector<int32_t>& snap_seq() const { return sh_seq_; }
  bool snap_save_at(int n, bool extra = false);
  void snap_add_gap_cuts(int n, std::vector<int>& cuts, std::vector<int>& extra);
  void snap_load_slot(int i);
  void snap_restore(int i) { snap_load_slot(i); }
  int  snap_best(int L) const;
  int  snap_slot_pos(int i) const { return sh_slots_[(size_t)i].pos; }
  void snap_trim(int L);
  int  snap_count() const { int c = 0; for (const SnapSlot& s : sh_slots_) c += s.pos > 0; return c; }
  int  snap_pos() const { int p = -1; for (const SnapSlot& s : sh_slots_) p = std::max(p, s.pos); return p; }
  void snap_note(const int32_t* ids, int n, int32_t front) { sh_cur_.assign(ids, ids + n); sh_front_ = front; sh_note_ = sh_epoch_; }
  void live_drop() { sh_cur_.clear(); sh_front_ = -1; sh_note_ = 0; }
  bool snap_live_ok() const { return sh_note_ == sh_epoch_ && !sh_cur_.empty() && (int)sh_cur_.size() == pos_; }
  const std::vector<int32_t>& snap_live() const { return sh_cur_; }
  int32_t snap_front() const { return snap_live_ok() ? sh_front_ : -1; }
  void snap_drop() { for (SnapSlot& s : sh_slots_) s.pos = -1; sh_seq_.clear(); sh_last_ = -1; }
  int  snap_slots_max() const { return sh_max_; }
  int  snap_step() const { return sh_step_; }
  int  snap_tail() const { return sh_tail_; }
  int  snap_sparse() const { return sh_sparse_; }
  int  snap_min() const { return sh_min_; }
  int  mtp_log_read(int32_t*, float*, int) { return 0; }
  void mtp_log_reset() {}

  void set_capture(const int* layers, int n);
  void capture_rows(int k, int n, float* out);
  void debug_hidden(const int32_t* ids, int n, int upto, int mode, float* out);

  // Accessors for gemma4_bdraft.cu
  uint32_t* emb_codes() const { return emb_codes_; }
  int emb_K() const { return emb_K_; }
  uint16_t* emb_lut() const { return emb_lut_; }
  uint16_t* emb_sc() const { return emb_sc_; }
  int8_t* emb_sg() const { return emb_sg_; }

private:
  DevTensor up(const std::string& name, int force_workers = 0, const Container* src = nullptr);
  uint16_t* vec(const std::string& name, size_t n, const Container* src = nullptr);
  void gemv_xsm(std::initializer_list<DevTensor*> ts, int M);
  int  xw_pick(const GemvLaunch& P, int cols_per_cta, int slots);
  void pass_body(int M, bool advance, int upto, int head_mode, bool topk, bool nll);
  void run_pass(int M, bool advance, int head_mode, bool topk, bool nll, bool use_graph);
  void head_rows(int row0, int rows, bool advance, bool topk, bool nll);
  void drop_graphs();

  void load_shead(const char* path);
  void free_shead();
  void bdr_gemv(std::initializer_list<DevTensor*> ts, int M);
  void bdr_ctx_rows(const float* x_dev, int row0, int m);
  void bdr_block(int rows);

  Model m_;
  int flags_ = 0, V_ = 262144, H_ = G4_H, LH_ = G4_LH, F_ = G4_FFN, nlayers_ = 60;
  float eps_ = 1e-6f, softcap_ = 30.f, sl_theta_ = 10000.f, gl_theta_ = 1000000.f;
  int max_ctx_ = 8192, pos_ = 0, last_M_ = 0, want_ = 0;
  int Mmax_ = 64, HM_ = 16, Pmax_ = 256;
  bool specx_scope_ = false;
  int n_sliding_ = 0, n_global_ = 0;
  uint16_t *sl_kv_pool_ = nullptr;
  uint16_t *gl_sink_pool_ = nullptr, *gl_ring_pool_ = nullptr;
  uint16_t *bdr_ring_pool_ = nullptr;
  int cc_ = 0, code_arch_ = 0, sass_arch_ = 0, pci_[3] = {};
  uint8_t uuid_[16] = {};
  bool wide_ok_ = true, edit_copy_ = false;
  int wide_pref_ = -1, wide_mask_ = 7, wide_t_us_[4] = {};
  size_t lno_bytes_ = 0;

  std::vector<G4Layer> L_;
  DevTensor head_;
  uint16_t* fnorm_ = nullptr;

  // Coded embedding (row layout, K=6)
  int emb_K_ = 6;
  uint32_t* emb_codes_ = nullptr;
  uint16_t *emb_lut_ = nullptr, *emb_sc_ = nullptr;
  int8_t* emb_sg_ = nullptr;

  // Scratch buffers
  long long *part_ = nullptr, *head_part_ = nullptr;
  size_t part_i64_ = 0;
  float *h_ = nullptr, *us_ = nullptr, *alpha_ = nullptr;
  int8_t *qx_ = nullptr;
  uint16_t *q16_ = nullptr;         // [Pmax, 16384] bf16 (holds both 8192 sliding and 16384 global Q)
  float *pm_ = nullptr, *pl_ = nullptr, *pacc_ = nullptr;
  float *inv_sl_ = nullptr, *inv_gl_ = nullptr;

  float *logits_ = nullptr, *blk_val_ = nullptr, *blk_max_ = nullptr, *blk_sum_ = nullptr;
  int *blk_idx_ = nullptr, *tk_idx_ = nullptr, *top_idx_ = nullptr;
  float *tk_val_ = nullptr, *top_val_ = nullptr;
  int *d_pos_ = nullptr, *d_toks_ = nullptr, *d_next8_ = nullptr, *d_target8_ = nullptr;
  float *d_nll8_ = nullptr;
  unsigned *am_cnt_ = nullptr, *tk_cnt_ = nullptr, *kj_cnt_ = nullptr;

  // Sampling & suppression
  int smp_ = 0;
  Q35SmpParams smp_p_{1.0, 0.95, 20, 3, 0ull, 0, 0.0};
  Q35SmpParams* d_smp_ = nullptr;
  float* kj_val_ = nullptr;
  int* kj_idx_ = nullptr;
  bool suppress_on_ = false;
  uint8_t* suppressed_ = nullptr;

  // Branch-tree / wk table
  uint8_t* d_wk_ = nullptr;
  int32_t* h_wk_ = nullptr;
  bool wk_now_ = false, wk_set_ = false, lo_now_ = false;
  int opt_lo_ = 0;

  // Multi-CTA norm barrier & exact-wide K-split cache
  int max_co_m_ = 64;
  float* norm_ss_ = nullptr;
  unsigned *norm_cnt_ = nullptr, *norm_ep_ = nullptr;
  std::map<std::vector<int>, int> xw_pick_cache_;
  struct G4KvPromoteEntry* d_promote_ = nullptr;

  // Capture for block-drafter taps
  std::vector<int> cap_layers_;
  float* cap_ = nullptr;

  G4Bdraft bdr_;

  // Pinned host staging & CUDA Graphs
  int32_t* h_pin_ = nullptr;
  float* h_pinf_ = nullptr;
  int vt_slot_ = 0;
  uint64_t sh_epoch_ = 1, sh_note_ = 0;
  std::vector<int32_t> sh_seq_, sh_cur_;
  int32_t sh_front_ = -1;
  struct SnapSlot {
    uint16_t* sl_kv = nullptr;     // [n_sliding_ * 2 * G4_SL_KVH, G4_SW, G4_SL_HD]
    uint16_t* gl_ring = nullptr;   // [n_global_ * 2 * G4_GL_KVH, G4_ROTG4_RING_CAP, G4_GL_HD]
    uint16_t* bdr_ring = nullptr;  // [5 * 2 * 16, 2048, 256] when bdr_.on
    float* logits = nullptr;       // [V_] frontier logits at row 0
    int32_t front_tok = 0;         // d_toks_[0] at snapshot position
    int pos = -1;
    int max_dirty = 0;
    int bdr_max_dirty = 0;
    unsigned long long tick = 0;
    unsigned long long born = 0;
    bool extra = false;
  };
  std::vector<SnapSlot> sh_slots_;
  int sh_max_ = 4, sh_step_ = 1024, sh_tail_ = 4096, sh_sparse_ = 65536, sh_min_ = 8192, sh_last_ = -1;
  unsigned long long sh_tick_ = 0;
  bool sh_warned_ = false, sh_fill_gaps_ = true;
  bool snap_alloc(SnapSlot& sl);
  bool snap_grow();
  void snap_free();
  void snap_note_dirty(int end_pos) noexcept {
    for (SnapSlot& sl : sh_slots_) {
      if (sl.pos > 0 && end_pos > sl.max_dirty) sl.max_dirty = end_pos;
    }
  }
  void snap_note_bdr_dirty(int end_pos) noexcept {
    for (SnapSlot& sl : sh_slots_) {
      if (sl.pos > 0 && end_pos > sl.bdr_max_dirty) sl.bdr_max_dirty = end_pos;
    }
  }

  cudaStream_t st_ = nullptr;
  std::map<int, cudaGraphExec_t> pgraph_;

  yskn::core::CancelToken cancel_;
  yskn::core::SteerHook steer_;
  float* steer_buf_ = nullptr;
  void apply_steer_site(int layer, bool is_ffn, int M);
  void check_prefill_cancel(const char* where) {
    if (YSKN_UNLIKELY(cancel_.is_cancelled())) abort_prefill_cancelled(where);
  }
  [[noreturn]] void abort_prefill_cancelled(const char* where);
};

}  // namespace yskn
