// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
#pragma once

#include <cstdint>
#include <cuda_runtime.h>
#include "engine_gemma4.hpp"

namespace yskn {

void launch_g4_init_rope(float* inv_sl, float sl_theta, float* inv_gl, float gl_theta, cudaStream_t st);

void launch_g4_embed_ln1_a8(const uint32_t* codes, int K, const uint16_t* lut16, const uint16_t* scale16,
                            const int8_t* emb_sg, const int* d_toks, int M, float* h,
                            const uint16_t* ln1, float eps, const int8_t* q_sg_in, int8_t* qx, float* alpha,
                            float* norm_ss, unsigned* norm_cnt, unsigned* norm_ep, int max_co_m, int lo,
                            cudaStream_t st);

void launch_g4_qkv_sl_post(long long* aq, long long* ak, long long* av, const float* us,
                           const float* tq, const float* tk, const float* tv,
                           const int8_t* sg_q, const int8_t* sg_k, const int8_t* sg_v,
                           const uint16_t* qn_w, const uint16_t* kn_w, float eps,
                           const float* inv_sl, const int* d_pos, const uint8_t* wk, int M,
                           uint16_t* q16, uint16_t* kc, uint16_t* vc, cudaStream_t st);

void launch_g4_qkv_gl_post(long long* aq, long long* ak, const float* us,
                           const float* tq, const float* tk,
                           const int8_t* sg_q, const int8_t* sg_k,
                           const uint16_t* qn_w, const uint16_t* kn_w, float eps,
                           const float* inv_gl, const int* d_pos, const uint8_t* wk, int M, int max_ctx,
                           uint16_t* q16, uint8_t* kp, uint16_t* kps, uint8_t* vp, uint16_t* vps,
                           uint16_t* ksink, uint16_t* vsink, uint16_t* kring, uint16_t* vring, cudaStream_t st);

void launch_g4_attn_sl(const uint16_t* q16, const uint16_t* kc, const uint16_t* vc,
                       const int* d_pos, const uint8_t* wk, int M,
                       float* pm, float* pl, float* pacc,
                       const int8_t* sg_o_in, int8_t* qx, float* alpha, int lo, cudaStream_t st);

void launch_g4_attn_gl(const uint16_t* q16,
                       const uint8_t* kp, const uint16_t* kps, const uint8_t* vp, const uint16_t* vps,
                       const uint16_t* ksink, const uint16_t* vsink, const uint16_t* kring, const uint16_t* vring,
                       const int* d_pos, const uint8_t* wk, int M, int max_ctx,
                       float* pm, float* pl, float* pacc,
                       const int8_t* sg_o_in, int8_t* qx, float* alpha, int lo, cudaStream_t st);

void launch_g4_post_attn_pre_mlp_a8(long long* ao, const float* us, const float* tau_o, const int8_t* sg_o_out,
                                    float* h, const uint16_t* post_attn_ln, const uint16_t* pre_ffn_ln,
                                    float eps, const int8_t* sg_gu_in, int8_t* qx, float* alpha,
                                    float* norm_ss, unsigned* norm_cnt, unsigned* norm_ep, int max_co_m, int lo,
                                    int M, cudaStream_t st);

void launch_g4_gelu_mul_a8(long long* ag, long long* au, const float* us,
                           const float* tau_g, const float* tau_u,
                           const int8_t* sg_g_out, const int8_t* sg_u_out,
                           const int8_t* sg_dn_in, int8_t* qx, float* alpha, int lo,
                           int M, cudaStream_t st);

void launch_g4_post_mlp_next_ln_a8(long long* ad, const float* us, const float* tau_d, const int8_t* sg_d_out,
                                   float* h, const uint16_t* post_ffn_ln, const uint16_t* layer_scalar,
                                   const uint16_t* next_ln, float eps, const int8_t* sg_next_in,
                                   int8_t* qx, float* alpha, float* cap_dst,
                                   float* norm_ss, unsigned* norm_cnt, unsigned* norm_ep, int max_co_m, int lo,
                                   int M, cudaStream_t st);

void launch_g4_argmax_softcap(long long* ahead, const float* us, const float* tau_h, int V, float softcap,
                              const uint8_t* suppressed, int row0, int rows,
                              float* logits, int* d_tok_out, float* blk_val, int* blk_idx, unsigned* cnt,
                              int* adv_pos, int* adv_tok, int adv_greedy, cudaStream_t st);

struct G4KvPromoteEntry {
  void* ptr1;
  void* ptr2;
  uint16_t* sc1;
  uint16_t* sc2;
  uint16_t* ksink;
  uint16_t* vsink;
  uint16_t* kring;
  uint16_t* vring;
  int max_slots;
  int kvh;
  int hd;
  int is_ring;
  int is_rotg4;
};

void launch_g4_kv_promote(const G4KvPromoteEntry* entries, int n_layers,
                          float* cap, int n_cap, int pmax, int* d_next8, int* d_toks,
                          int pos0, int src, int dst, cudaStream_t st);

// Block drafter launchers for Gemma 4 31B (src/gemma4_bdraft.cu)
size_t g4_bdr_attn_part_bytes();
int    g4_bdr_shead_grid();
void launch_g4_bdr_embed(const uint32_t* codes, int K, const uint16_t* lut16, const uint16_t* scale16,
                         const int8_t* emb_sg, const int* ids, float* h, int M, cudaStream_t st);
void launch_g4_bdr_a8_cap(const float* cap, int pmax, int row0, const int8_t* signs,
                          int8_t* qx, float* alpha, int lo, int M, cudaStream_t st);
void launch_g4_bdr_post(long long* acc, const float* us, const float* tau, int N, float* y, int ldy, int M, cudaStream_t st);
void launch_g4_bdr_a8n(const float* x, int ld, float eps, const uint16_t* w, const int8_t* signs,
                       float* xn, int8_t* qx, float* alpha, int lo, int M, cudaStream_t st);
void launch_g4_bdr_kv_ring(long long* ak, long long* av, const float* us, const float* tk, const float* tv,
                           const uint16_t* kn, const int* pos, float eps, uint16_t* rk, uint16_t* rv, int M, cudaStream_t st);
void launch_g4_bdr_dynconv_a8(long long* acc, const float* us, const float* tau, float* dyn, const float* x,
                              const uint16_t* base, const int8_t* signs, int8_t* qx, float* alpha, int lo, int M, cudaStream_t st);
void launch_g4_bdr_qkv_post(long long* aq, long long* ak, long long* av, const float* us,
                            const float* tq, const float* tk, const float* tv,
                            const uint16_t* qn, const uint16_t* kn, const int* pos, float eps,
                            float* yq, float* yk, float* yv, int M, cudaStream_t st);
void launch_g4_bdr_attn_part(const float* q, const float* kb, const float* vb,
                             const uint16_t* rk, const uint16_t* rv, const int* pos, int M, float* part, cudaStream_t st);
void launch_g4_bdr_attn_comb_a8(const float* part, const int8_t* signs, int8_t* qx, float* alpha, int lo, int M, cudaStream_t st);
void launch_g4_bdr_post_conv_res(long long* acc, const float* us, const float* tau, const float* dyn,
                                 const uint16_t* base, int M, float* h, cudaStream_t st);
void launch_g4_bdr_glu_a8(long long* ag, long long* au, const float* us, const float* tg, const float* tu,
                          int FF, const int8_t* signs, int8_t* qx, float* alpha, int lo, int M, cudaStream_t st);
void launch_g4_bdr_hproj(const float* hf, const uint16_t* w, float* hp, int rows, cudaStream_t st);
void launch_g4_bdr_shead(const float* hf, const float* bt, const int8_t* a, const float* as,
                         const int8_t* w8, const float* ws, int V, int M, int grid,
                         float* q, float* s, unsigned* hist, int* thr, int* ci, float* cv,
                         float* val, int* idx, int rows, cudaStream_t st);
void launch_g4_bdr_hcap(const float* hp, const float* val, const int* idx, const uint16_t* pc, const uint16_t* sc,
                        int* toks, const int* alt, const int* alt3, const float* marg, const float* tab,
                        uint8_t* wk, int* cfg, const int* cpl, const int* go, int nj, cudaStream_t st);

}  // namespace yskn
