// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include "q35.hpp"

namespace yskn {

// Synchronize exact-sum row activation maxima across TP=2 ranks (M <= 64).
void launch_tp2_amax_local(const float* alpha, float* out_amax, int M, int G, cudaStream_t st);
void launch_tp2_amax_local_dual(const float* alpha, float* out_local, float* out_mapped, int M, int G, cudaStream_t st);
void launch_tp2_amax_same_gpu(const float* alpha0, const float* alpha1,
                              float* dst0, float* dst1, int M, int G, cudaStream_t st);
void launch_tp2_amax_merge(const float* a0, const float* a1, float* dst, int M, cudaStream_t st);

// Exact int64 partial copy + zero, same-GPU exact int64 AllReduce, and P2P/host int64 Pull-Add.
void launch_tp2_copy_zero_i64(const float* part, long long* dst, int M, int H, cudaStream_t st);
void launch_tp2_copy_zero_i64_dual(const float* part, long long* dst_local, long long* dst_mapped, int M, int H, cudaStream_t st);
void launch_tp2_allreduce_same_gpu_i64_exact(const float* part0, const float* part1,
                                             float* dst0, float* dst1,
                                             int M, int H, cudaStream_t st);
void launch_tp2_allreduce_p2p_pull_i64(const long long* local_src, const long long* peer_src,
                                       long long* dst, int total_elems, cudaStream_t st);
void launch_tp2_add_inplace_i64(const long long* local_src, long long* dst_inout, int total_elems, cudaStream_t st);
void launch_tp2_add_inplace_f32(const float* local_src, float* dst_inout, int total_floats, cudaStream_t st);
void launch_tp2_f32_to_bf16(const float* src, uint16_t* dst, int total_floats, cudaStream_t st);
void launch_tp2_add_bf16_to_f32(const float* local_src, const uint16_t* peer_bf16, float* dst, int total_floats, cudaStream_t st);

// Convert exact-sum int64 partials (scaled by us[row]) into float32 ybuf[M, H],
// atomically/cached-globally zeroing part[] in the same pass (100% Volta sm_70 safe).
void launch_tp2_dequant_zero(const float* part, const float* us, float* ybuf,
                             int M, int H, cudaStream_t st);

// Virtual same-GPU (devices=[d, d]) fused AllReduce:
// Reads either float32 (when part0/part1 == nullptr) or int64 partials + us (zeroing part0/part1),
// computes sum = z0 + z1, and writes identical sum to BOTH dst0 and dst1.
void launch_tp2_allreduce_same_gpu(const float* src0, const float* src1,
                                   const float* part0, const float* us0,
                                   const float* part1, const float* us1,
                                   float* dst0, float* dst1,
                                   int M, int H, cudaStream_t st);

// Physical 2-GPU P2P symmetric Pull-Add kernel:
// Runs on local GPU (NVLink or PCIe P2P enabled), reads local_src and peer_src via float4,
// writes dst[i] = local_src[i] + peer_src[i].
void launch_tp2_allreduce_p2p_pull(const float* local_src, const float* peer_src,
                                   float* dst, int total_floats, cudaStream_t st);

// Merge local argmax from Rank 0 (vocab [0, v_half)) and Rank 1 (vocab [v_half, 2*v_half)).
// Each rank's local argmax comes from blk_val[r*256..], blk_idx[r*256..] or a single (val, idx) pair.
void launch_tp2_reduce_local_argmax(const float* blk_val, const int* blk_idx,
                                    float* out_val, int* out_idx,
                                    int rows, int idx_offset, cudaStream_t st);

void launch_tp2_merge_argmax(const float* val0, const int* idx0,
                             const float* val1, const int* idx1,
                             int* d_tok_out, int rows,
                             int* adv_pos, int* adv_tok, int adv_greedy,
                             cudaStream_t st);

// Merge local top-8 from Rank 0 and Rank 1 (idx1 already shifted or shifted by v_half).
void launch_tp2_merge_topk8(const float* tv0, const int* ti0,
                            const float* tv1, const int* ti1,
                            float* out_tv, int* out_ti, int* out_argmax,
                            int rows, int idx1_offset, cudaStream_t st);

// Extract local top-K (K <= Q35_SMP_K = 20) from logits[rows, V_local] with global index offset.
void launch_tp2_local_topk20(const float* logits, int V_local, int rows, int k,
                             int idx_offset, float* cand_val, int* cand_idx,
                             float* out_val, int* out_idx, cudaStream_t st);

// Merge 2x top-K candidates from Rank 0 & Rank 1 and execute exact q35_sample stage 2.
void launch_tp2_merge_sample(const float* v0, const int* i0,
                             const float* v1, const int* i1,
                             const Q35SmpParams* prm, const int* d_pos,
                             const uint8_t* wk, int row0, int rows,
                             int* d_tok_out, int* adv_pos, int* adv_tok,
                             cudaStream_t st,
                             float* out_k20v = nullptr, int* out_k20i = nullptr);

// Compute local (max_logit, sum_exp, target_logit) per row over logits[rows, V_local].
void launch_tp2_local_nll_stats(const float* logits, const int* targets,
                                int V_local, int rows, int idx_offset,
                                float* out_max, float* out_sum, float* out_tlog,
                                cudaStream_t st);

// Merge local NLL stats from Rank 0 and Rank 1 into final exact NLL[rows].
void launch_tp2_merge_nll(const float* max0, const float* sum0, const float* tlog0,
                          const float* max1, const float* sum1, const float* tlog1,
                          float* out_nll, int rows, cudaStream_t st);

} // namespace yskn
