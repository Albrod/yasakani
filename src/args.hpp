// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
#pragma once


#include <cuda_runtime.h>
#include <cstdint>
namespace yskn {
struct ArgmaxArgs { const float* part; const float* tau; int V; float* logits; int* d_tok_out; float* blk_val; int* blk_idx; int nw = 1; int M = 1; int row = 0; int rows = 1;
                    const float* us = nullptr; const float* rr = nullptr; float xsm_eps = 1e-6f;
                    unsigned* cnt = nullptr; int* adv_pos = nullptr; int* adv_tok = nullptr; int adv_greedy = 0;
                    int xsm_nb = 7, xsm_stride = 8; float xsm_n = 3584.f;
                    const uint8_t* suppressed = nullptr; };
struct NllArgs { const float* logits; int V; const int* d_target; float* out_nll; float* blk_max; float* blk_sum; int rows = 1; };

struct TopkArgs { const float* logits; int V; float* cand_val; int* cand_idx; float* top_val; int* top_idx; int rows; unsigned* cnt = nullptr; };
struct TopkStripeArgs {
  const float* y;
  const float* tau;
  const uint8_t* suppressed;
  float* top_val;
  int* top_idx;
  int* d_next;
  float* logits_tail;
  int rows, n0, ns, V, last_start;
  int first_stripe, last_stripe;
};
void launch_argmax(const ArgmaxArgs&, cudaStream_t);
void launch_prompt_logits(const ArgmaxArgs&, cudaStream_t);
struct PromptHeadRows {
  const int* rows;
  const int8_t* input;
  const float* scales;
  const float* norms;
  int8_t* compact_input;
  float* compact_scales;
  float* compact_norms;
  int count, hidden, norm_stride;
};
void launch_prompt_head_rows(const PromptHeadRows&, cudaStream_t);
void launch_nll(const NllArgs&, cudaStream_t);
void launch_topk8(const TopkArgs&, cudaStream_t);
void launch_topk8_stripe_merge(const TopkStripeArgs&, cudaStream_t);
void launch_set_int(int* p, int v, cudaStream_t);

struct SetInts { int* p[6] = {}; const int* src[6] = {}; int v[6] = {}; int n = 0;
                 void set(int* q, int x) { p[n] = q; src[n] = nullptr; v[n] = x; ++n; } void copy(int* q, const int* s) { p[n] = q; src[n] = s; v[n] = 0; ++n; } };
void launch_set_ints(const SetInts& s, cudaStream_t);
}
