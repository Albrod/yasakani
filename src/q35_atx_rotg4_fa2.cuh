// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
#pragma once

// ============================================================================
// q35_atx_rotg4_fa2.cuh — Zero-Spill Wide-Step FlashAttention-2 RotG4 Prefill
//
// Two high-throughput prefill-only (M >= 128) kernels sharing the same
// cooperative SMEM KV pipeline, causal scheduling, and fused epilogue
// (256-pt WHT + wo_gain + mu_v_raw + sigmoid gate + 512-pt WHT + INT8 quant):
//   1. `q35_fa2_rotg4_fp8_kernel`  (YSKN_Q35_PF_FP8=1, default on sm_89+/sm_120):
//        - Blackwell/Ada FP8 E4M3 Tensor Core `mma.sync.aligned.m16n8k32` (510 TFLOPS)
//        - BM = 96 Q-rows (16 tokens x 6 GQA heads), BN = 64 KV tokens, 12 warps (384 thr)
//        - Q quantized per-row to E4M3 ONCE into SMEM (24 KB), never reloaded from L2
//        - K & V decoded cooperatively into SMEM once per j-step (16 KB each, 0-conflict XOR)
//        - Per-half-tile (32-key) P*vsc E4M3 quantization -> zero dynamic range loss
//        - 0 B stack / 0 B spill!
//   2. `q35_fa2_rotg4_bf16_kernel` (YSKN_Q35_PF_FP8=0):
//        - Exact BF16 Tensor Core `mma.sync.aligned.m16n8k16` (255 TFLOPS)
//        - BM = 96 Q-rows (16 tokens x 6 GQA heads), BN = 32 KV tokens, 12 warps (384 thr)
//        - Q cached in SMEM (48 KB) ONCE, K & V decoded cooperatively (16 KB each)
//        - 0 B stack / 0 B spill!
// ============================================================================

#if defined(KVX_ROTG4) && !defined(YSKN_ROTG4_MS_TU)

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdlib>

namespace {

constexpr int R4_FA2_RT   = 6;    // 6 x 16 = 96 Q-rows = 16 tokens x 6 GQA heads
constexpr int R4_FA2_WPT  = 2;    // 2 warps per 16-row Q-tile (D split: 128 dims/warp)
constexpr int R4_FA2_NW   = R4_FA2_RT * R4_FA2_WPT; // 12 warps = 384 threads
constexpr int R4_FA2_NT   = R4_FA2_NW * 32;         // 384 threads
constexpr int R4_FA2_BQ   = 16;   // 16 tokens per CTA
constexpr int R4_FA2_BM   = 96;   // 96 Q-rows per CTA
constexpr int R4_FA2_BN8  = 64;   // 64 KV tokens per tile (FP8 mode)
constexpr int R4_FA2_BN16 = 32;   // 32 KV tokens per tile (BF16 mode)
constexpr float R4_FA2_K512 = 0.044194173824159216f; // 1 / sqrt(512)
constexpr float R4_FA2_INV63_M4_X4 = (4.0f / (63.0f * 5.5f));

// Mode-1 odd integers [-15..+15] divided by 4.0 (exact in BF16!) so r_g * val <= 236.25 <= 448.0 (E4M3 max).
__device__ __constant__ uint16_t R4_M4_Q4_BF16[16] = {
  0xC070u, 0xC050u, 0xC030u, 0xC010u, 0xBFE0u, 0xBFA0u, 0xBF40u, 0xBE80u,
  0x3E80u, 0x3F40u, 0x3FA0u, 0x3FE0u, 0x4010u, 0x4030u, 0x4050u, 0x4070u
};

__host__ __device__ constexpr size_t r4_fa2_fp8_smem() {
  return (size_t)R4_FA2_BM * R4_D            // sQ   [96][256]  = 24,576 B
       + (size_t)R4_FA2_BN8 * R4_D           // sK   [64][256]  = 16,384 B
       + (size_t)R4_D * R4_FA2_BN8           // sV_T [256][64]  = 16,384 B
       + (size_t)R4_FA2_BN8 * R4_PB          // stg_k[64][128]  =  8,192 B
       + (size_t)R4_FA2_BN8 * R4_PB          // stg_v[64][128]  =  8,192 B
       + (size_t)R4_FA2_BM * R4_FA2_BN8      // sP   [96][64]   =  6,144 B
       + (size_t)2 * R4_FA2_BN8 * sizeof(uint64_t) // s_scl[2][64] = 1,024 B
       + (size_t)2 * 256 * sizeof(uint32_t); // plut [2][256]   =  2,048 B
} // = 82,944 B (81.0 KB) + 3,200 B static = 86,144 B <= 101,376 B!

__host__ __device__ constexpr size_t r4_fa2_bf16_smem() {
  return (size_t)R4_FA2_BM * R4_D * sizeof(uint16_t)   // sQ    [96][256] = 49,152 B
       + (size_t)R4_FA2_BN16 * R4_D * sizeof(uint16_t) // sK    [32][256] = 16,384 B
       + (size_t)R4_FA2_BN16 * R4_D * sizeof(uint16_t) // sV    [32][256] = 16,384 B
       + (size_t)R4_FA2_BN16 * R4_PB                   // stg_k [32][128] =  4,096 B
       + (size_t)R4_FA2_BN16 * R4_PB                   // stg_v [32][128] =  4,096 B
       + (size_t)2 * R4_FA2_BN16 * sizeof(uint64_t)    // s_scl [2][32]   =    512 B
       + (size_t)2 * 256 * sizeof(uint32_t);           // plut  [2][256]  =  2,048 B
} // = 92,672 B (90.5 KB) + 7,168 B static = 99,840 B <= 101,376 B!

__device__ __forceinline__ float r4_fa2_bf2f(uint16_t u) {
  return __uint_as_float((unsigned)u << 16);
}
__device__ __forceinline__ uint16_t r4_fa2_f2bf(float f) {
  return yskn_f2bf_rne(f);
}
__device__ __forceinline__ float r4_fa2_rbf(float f) {
  return r4_fa2_bf2f(r4_fa2_f2bf(f));
}
__device__ __forceinline__ float r4_fa2_round_f16(float f) {
  return __half2float(__float2half_rn(f));
}
__device__ __forceinline__ float r4_fa2_sigmoid(float x) {
  return __fdiv_rn(1.f, __fadd_rn(1.f, expf(-x)));
}

__device__ __forceinline__ uint16_t r4_f32x2_to_e4m3x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint16_t out;
  asm("{cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;}\n" : "=h"(out) : "f"(lo), "f"(hi));
  return out;
#else
  (void)lo; (void)hi;
  return 0u;
#endif
}

__device__ __forceinline__ uint16_t r4_bf16x2_to_e4m3x2(unsigned bf2) {
  return r4_f32x2_to_e4m3x2(kvx_bf_lo(bf2), kvx_bf_hi(bf2));
}

__device__ __forceinline__ uint32_t r4_bf16x4_to_e4m3x4(unsigned bf0, unsigned bf1) {
  const uint16_t p0 = r4_bf16x2_to_e4m3x2(bf0);
  const uint16_t p1 = r4_bf16x2_to_e4m3x2(bf1);
  return (uint32_t)p0 | ((uint32_t)p1 << 16);
}

__device__ __forceinline__ void r4_mma_e4m3(float* c, const unsigned* a, unsigned b0, unsigned b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  (void)c; (void)a; (void)b0; (void)b1;
#endif
}

// Fused FP8 MMA + scaled accumulate into `o` with strictly local temp regs %t0..%t3
// so ptxas never batches 16 unrolled MMAs simultaneously and keeps 0 B stack / 0 B spill!
__device__ __forceinline__ void r4_mma_e4m3_scaled_acc(
    float* o, const unsigned* a, unsigned b0, unsigned b1, float ps_lo, float ps_hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  asm volatile(
      "{\n"
      "  .reg .f32 %%t0, %%t1, %%t2, %%t3;\n"
      "  mov.f32 %%t0, 0f00000000; mov.f32 %%t1, 0f00000000;\n"
      "  mov.f32 %%t2, 0f00000000; mov.f32 %%t3, 0f00000000;\n"
      "  mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "    {%%t0,%%t1,%%t2,%%t3}, {%4,%5,%6,%7}, {%8,%9}, {%%t0,%%t1,%%t2,%%t3};\n"
      "  fma.rn.f32 %0, %%t0, %10, %0;\n"
      "  fma.rn.f32 %1, %%t1, %10, %1;\n"
      "  fma.rn.f32 %2, %%t2, %11, %2;\n"
      "  fma.rn.f32 %3, %%t3, %11, %3;\n"
      "}\n"
      : "+f"(o[0]), "+f"(o[1]), "+f"(o[2]), "+f"(o[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(ps_lo), "f"(ps_hi));
#else
  (void)o; (void)a; (void)b0; (void)b1; (void)ps_lo; (void)ps_hi;
#endif
}

__device__ __forceinline__ float r4_scale_base_fp8(uint64_t pk, float extra_mul) {
  const uint16_t svb = (uint16_t)(pk & 0x7FFFu);
  if (svb == 0u) return 0.0f;
  const int mode = (int)((pk >> 15) & 1ull);
  const float sv = yskn_kvx::kvx_bf16_bits_to_f32(svb);
  return __fmul_rn(sv, mode ? (R4_FA2_INV63_M4_X4 * extra_mul) : (R4_INV63 * extra_mul));
}

__device__ __forceinline__ void r4_init_plut_fp8(uint32_t* plut) {
  for (int idx = threadIdx.x; idx < 512; idx += blockDim.x) {
    const int mode = idx >> 8;
    const int byte = idx & 255;
    const uint16_t* tbl = mode ? R4_M4_Q4_BF16 : R4_G4_BF16;
    plut[idx] = (uint32_t)tbl[byte & 15] | ((uint32_t)tbl[byte >> 4] << 16);
  }
}

// ============================================================================
// Fused Combine + WHT256 + Gate + WHT512 + INT8 Quant Epilogue (splits == 1)
// Reuses `usm` (>= 24 KB) across 4 passes of 4 tokens (= 24 rows = 12 head-pairs,
// exactly 1 head-pair per warp across all 12 warps!).
// Bit-exact match to `q35_combine_kernel` (KVX_MODE_A_LITE)!
// ============================================================================
__device__ __forceinline__ void r4_fa2_fused_epilogue(
    const Q35PfFa2Args& A,
    float* s_out, // [24][256] in SMEM (reuses dynamic SMEM after KV loop)
    const float o[16][4],
    float l0, float l1,
    int t0, int kvh, int warp, int lane, int tile, int part, int gi, int tig) {
  constexpr int G = Q35_NH / Q35_KVH; // 6
  const int row0 = 16 * tile + gi;
  const int row1 = row0 + 8;
  const int tk0 = t0 + row0 / G;
  const int tk1 = t0 + row1 / G;
  const bool v0 = (tk0 < A.M);
  const bool v1 = (tk1 < A.M);

  #pragma unroll 1
  for (int pass = 0; pass < 4; ++pass) {
    const int r_lo = 24 * pass;
    const int r_hi = r_lo + 24;
    __syncthreads();
    if (v0 && row0 >= r_lo && row0 < r_hi) {
      float* const dst = s_out + (size_t)(row0 - r_lo) * R4_D + 128 * part + 2 * tig;
      #pragma unroll
      for (int n = 0; n < 16; ++n) {
        dst[8 * n + 0] = __fdiv_rn(o[n][0], l0);
        dst[8 * n + 1] = __fdiv_rn(o[n][1], l0);
      }
    }
    if (v1 && row1 >= r_lo && row1 < r_hi) {
      float* const dst = s_out + (size_t)(row1 - r_lo) * R4_D + 128 * part + 2 * tig;
      #pragma unroll
      for (int n = 0; n < 16; ++n) {
        dst[8 * n + 0] = __fdiv_rn(o[n][2], l1);
        dst[8 * n + 1] = __fdiv_rn(o[n][3], l1);
      }
    }
    __syncthreads();

    const int w_tok  = warp / 3;       // 0..3
    const int pair_i = warp % 3;       // 0..2
    const int tk     = t0 + 4 * pass + w_tok;
    if (tk < A.M) {
      const int rl0   = 6 * w_tok + 2 * pair_i;
      const int head0 = kvh * G + 2 * pair_i;
      const int head1 = head0 + 1;
      const int blk   = kvh * 3 + pair_i; // 0..11

      float x[16];
      const float* const p0 = s_out + (size_t)rl0 * R4_D;
      const float* const p1 = s_out + (size_t)(rl0 + 1) * R4_D;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        x[j]     = p0[lane + 32 * j];
        x[8 + j] = p1[lane + 32 * j];
      }

      // 1. In-warp 256-pt WHT on head0 (`x[0..7]`) & head1 (`x[8..15]`)
      #pragma unroll
      for (int st = 1; st < 32; st <<= 1) {
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
          const float other = __shfl_xor_sync(0xffffffffu, x[j], st);
          x[j] = (lane & st) ? __fadd_rn(other, -x[j]) : __fadd_rn(x[j], other);
        }
      }
      #pragma unroll
      for (int hb = 1; hb < 8; hb <<= 1) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          if (!(j & hb)) {
            const float a0 = x[j], b0 = x[j | hb];
            x[j] = __fadd_rn(a0, b0);
            x[j | hb] = __fadd_rn(a0, -b0);
            const float a1 = x[8 + j], b1 = x[8 + (j | hb)];
            x[8 + j] = __fadd_rn(a1, b1);
            x[8 + (j | hb)] = __fadd_rn(a1, -b1);
          }
        }
      }

      // 2. Restore wo_gain + mu_v_raw, gate16 sigmoid, multiply sg_in
      const int nh = (A.tp == 2) ? (Q35_NH / 2) : Q35_NH;
      const float* const wo_p  = A.d_wo_gain  + (size_t)kvh * R4_D;
      const float* const mv_p  = A.d_mu_v_raw + (size_t)kvh * R4_D;
      const int8_t* const si_p = A.sg_in      + (size_t)blk * 512;
      const uint16_t* const g0_p = A.gate16 + ((size_t)tk * nh + head0) * R4_D;
      const uint16_t* const g1_p = A.gate16 + ((size_t)tk * nh + head1) * R4_D;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int d = lane + 32 * j;
        const float wo = __ldg(wo_p + d);
        const float mv = __ldg(mv_p + d);
        float y0 = r4_fa2_rbf(__fadd_rn(__fmul_rn(__fmul_rn(x[j], 0.0625f), wo), mv));
        const float sg0 = r4_fa2_rbf(r4_fa2_sigmoid(r4_fa2_bf2f(__ldg(g0_p + d))));
        y0 = r4_fa2_rbf(__fmul_rn(y0, sg0));
        x[j] = __fmul_rn(y0, (float)__ldg(si_p + d));

        float y1 = r4_fa2_rbf(__fadd_rn(__fmul_rn(__fmul_rn(x[8 + j], 0.0625f), wo), mv));
        const float sg1 = r4_fa2_rbf(r4_fa2_sigmoid(r4_fa2_bf2f(__ldg(g1_p + d))));
        y1 = r4_fa2_rbf(__fmul_rn(y1, sg1));
        x[8 + j] = __fmul_rn(y1, (float)__ldg(si_p + 256 + d));
      }

      // 3. In-warp 512-pt WHT + round_f16 + INT8 group-512 quantization
      #pragma unroll
      for (int st = 1; st < 32; st <<= 1) {
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
          const float q = __shfl_xor_sync(0xffffffffu, x[j], st);
          x[j] = (lane & st) ? (q - x[j]) : (x[j] + q);
        }
      }
      #pragma unroll
      for (int hb = 1; hb < 16; hb <<= 1) {
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
          if (!(j & hb)) {
            const float a = x[j], b = x[j | hb];
            x[j] = a + b;
            x[j | hb] = a - b;
          }
        }
      }
      unsigned mx = 0u;
      #pragma unroll
      for (int j = 0; j < 16; ++j) {
        x[j] = r4_fa2_round_f16(__fmul_rn(x[j], R4_FA2_K512));
        mx = max(mx, __float_as_uint(fabsf(x[j])));
      }
      #pragma unroll
      for (int o2 = 16; o2; o2 >>= 1) mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, o2));
      const float al = __fdiv_rn(__uint_as_float(mx), 127.f);
      if (lane == 0) A.alpha[(size_t)tk * (nh * R4_D / 512) + blk] = al;
      int8_t* const qx_dst = A.qx + (size_t)tk * (nh * R4_D) + blk * 512;
      #pragma unroll
      for (int j = 0; j < 16; ++j) {
        const float r = (al > 0.f) ? __fdiv_rn(x[j], al) : 0.f;
        int q = __float2int_rn(r);
        q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
        qx_dst[lane + 32 * j] = (int8_t)q;
      }
    }
  }
}

// ============================================================================
// Kernel 1: Blackwell/Ada FP8 E4M3 FlashAttention-2 RotG4 Prefill (`YSKN_Q35_PF_FP8=1`)
// ============================================================================
__global__ void __launch_bounds__(R4_FA2_NT, 1)
q35_fa2_rotg4_fp8_kernel(const __grid_constant__ Q35PfFa2Args A) {
  constexpr int BN = R4_FA2_BN8; // 64
  constexpr int BM = R4_FA2_BM;  // 96
  constexpr int D  = R4_D;       // 256
  constexpr int G  = Q35_NH / Q35_KVH; // 6

  static_assert(r4_fa2_fp8_smem() + 3968 <= 101376, "FP8 FA2 SMEM exceeds sm_120 99 KB limit");

  extern __shared__ __align__(16) uint8_t sm_dyn[];
  __shared__ float sQ_scale[BM];
  __shared__ float s_ksc[BN];
  __shared__ float s_vsc[BN];
  __shared__ float x_mx[R4_FA2_RT][16][2];
  __shared__ float x_sm[R4_FA2_RT][16][2];
  __shared__ float s_ps[R4_FA2_RT][16][2];   // per-half-tile (32-key) P*vsc scale
  __shared__ int   s_meta[4];                // [0]=base, [1]=khi, [2]=ntiles, [3]=loc_thr

  uint8_t*  const sQ      = sm_dyn;                           // 24,576 B
  uint8_t*  const sK      = sQ + BM * D;                      // 16,384 B
  uint8_t*  const sV_T    = sK + BN * D;                      // 16,384 B
  uint8_t*  const stg_k   = sV_T + D * BN;                    //  8,192 B
  uint8_t*  const stg_v   = stg_k + BN * R4_PB;               //  8,192 B
  uint8_t*  const sP      = stg_v + BN * R4_PB;               //  6,144 B
  uint64_t* const s_scl_k = reinterpret_cast<uint64_t*>(sP + BM * BN); // 512 B
  uint64_t* const s_scl_v = s_scl_k + BN;                     //    512 B
  uint32_t* const plut    = reinterpret_cast<uint32_t*>(s_scl_v + BN); // 2,048 B

  const int tid   = threadIdx.x;
  const int warp  = tid >> 5;
  const int lane  = tid & 31;
  const int tile  = warp >> 1; // 0..5
  const int part  = warp & 1;  // 0..1
  const int gi    = lane >> 2; // 0..7
  const int tig   = lane & 3;  // 0..3

  // Reverse Q-block schedule so longest causal rows run on wave 1
  const int q_blk = (int)gridDim.x - 1 - (int)blockIdx.x;
  const int t0    = q_blk * R4_FA2_BQ;
  const int kvh   = (int)blockIdx.z;

  r4_init_plut_fp8(plut);
  pdl_wait(); pdl_trigger();
  const int base = *A.d_pos;

  const int nh = (A.tp == 2) ? (Q35_NH / 2) : Q35_NH;
  // 1. Load & quantize all 96 Q-rows ONCE into sQ[96][256] (E4M3, swizzle c16 ^ (r & 7))
  for (int r = warp; r < BM; r += R4_FA2_NW) {
    const int tk = t0 + r / G;
    const int hd = kvh * G + (r % G);
    uint4 q_u4 = make_uint4(0u, 0u, 0u, 0u);
    float amax = 0.0f;
    if (tk < A.M) {
      q_u4 = __ldg(reinterpret_cast<const uint4*>(
          A.q16 + ((size_t)tk * nh + hd) * D + 8 * lane));
      amax = fmaxf(fmaxf(fabsf(kvx_bf_lo(q_u4.x)), fabsf(kvx_bf_hi(q_u4.x))),
                   fmaxf(fabsf(kvx_bf_lo(q_u4.y)), fabsf(kvx_bf_hi(q_u4.y))));
      amax = fmaxf(amax, fmaxf(fmaxf(fabsf(kvx_bf_lo(q_u4.z)), fabsf(kvx_bf_hi(q_u4.z))),
                               fmaxf(fabsf(kvx_bf_lo(q_u4.w)), fabsf(kvx_bf_hi(q_u4.w)))));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    const float qsc = __fmul_rn(amax, 1.0f / 448.0f);
    const float inv = (amax > 0.0f) ? __fdiv_rn(448.0f, amax) : 0.0f;
    if (lane == 0) sQ_scale[r] = qsc;

    const uint16_t p0 = r4_f32x2_to_e4m3x2(__fmul_rn(kvx_bf_lo(q_u4.x), inv), __fmul_rn(kvx_bf_hi(q_u4.x), inv));
    const uint16_t p1 = r4_f32x2_to_e4m3x2(__fmul_rn(kvx_bf_lo(q_u4.y), inv), __fmul_rn(kvx_bf_hi(q_u4.y), inv));
    const uint16_t p2 = r4_f32x2_to_e4m3x2(__fmul_rn(kvx_bf_lo(q_u4.z), inv), __fmul_rn(kvx_bf_hi(q_u4.z), inv));
    const uint16_t p3 = r4_f32x2_to_e4m3x2(__fmul_rn(kvx_bf_lo(q_u4.w), inv), __fmul_rn(kvx_bf_hi(q_u4.w), inv));
    const uint2 packed8 = make_uint2((uint32_t)p0 | ((uint32_t)p1 << 16),
                                     (uint32_t)p2 | ((uint32_t)p3 << 16));
    const int c16 = lane >> 1;
    const int swz_c16 = c16 ^ (r & 7);
    *reinterpret_cast<uint2*>(sQ + (size_t)r * D + (swz_c16 << 4) + ((lane & 1) << 3)) = packed8;
  }

  const bool has_ring = (A.local_shift > 0 && (A.kring != nullptr || A.pf_kring != nullptr));
  if (tid == 0) {
    const int tk_max  = min(t0 + R4_FA2_BQ - 1, A.M - 1);
    const int khi_v   = base + tk_max + 1;
    const int ntil_v  = (khi_v + BN - 1) / BN;
    int lt_v = 0x7fffffff;
    if (has_ring) {
      const int qb = (base + t0) >> A.local_shift;
      lt_v = (qb > 1) ? ((qb - 1) << A.local_shift) : 0;
    }
    s_meta[0] = base;
    s_meta[1] = khi_v;
    s_meta[2] = ntil_v;
    s_meta[3] = lt_v;
  }
  __syncthreads();

  auto tile_has_sink = [&](int k0, const uint16_t* sink_base) -> bool {
    return (A.sink_n > 0 && sink_base != nullptr && k0 < A.sink_n);
  };
  auto tile_has_ring = [&](int k0) -> bool {
    return has_ring && (k0 + BN > s_meta[3]);
  };
  auto tile_all_bf16 = [&](int k0, const uint16_t* sink_base) -> bool {
    if (has_ring && k0 >= s_meta[3]) return true;
    if (A.sink_n > 0 && sink_base != nullptr && k0 + BN <= A.sink_n) return true;
    return false;
  };

  auto load_part = [&](int kv, int t_idx) {
    const int k0 = t_idx * BN;
    const int khi_l = s_meta[1];
    const int lt_l  = s_meta[3];
    const uint16_t* const sink_base = kv ? A.vsink : A.ksink;
    if (tile_all_bf16(k0, sink_base)) return;
    uint8_t*  const sb = kv ? stg_v   : stg_k;
    uint64_t* const sc = kv ? s_scl_v : s_scl_k;
    const uint8_t*  const pg = (kv ? A.vp       : A.kp)       + (size_t)kvh * A.max_ctx * R4_PB;
    const uint16_t* const sg = (kv ? A.vps_bf16 : A.kps_bf16) + (size_t)kvh * A.max_ctx * 4;
    for (int c = tid; c < BN * 8; c += R4_FA2_NT) {
      const int key  = c >> 3;
      const int g    = c & 7;
      const int kidx = k0 + key;
      uint8_t* const dst = sb + (size_t)key * R4_PB + (g << 4);
      const bool in_sink = (A.sink_n > 0 && sink_base != nullptr && kidx < A.sink_n);
      const bool in_ring = (!in_sink && has_ring && kidx >= lt_l);
      if (kidx < khi_l && !in_sink && !in_ring) {
        kvx_cp16(dst, pg + (size_t)kidx * R4_PB + (g << 4));
      } else {
        *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    if (tid < BN) {
      const int kidx = k0 + tid;
      const bool in_sink = (A.sink_n > 0 && sink_base != nullptr && kidx < A.sink_n);
      const bool in_ring = (!in_sink && has_ring && kidx >= lt_l);
      if (kidx < khi_l && !in_sink && !in_ring) {
        kvx_cp8(sc + tid, sg + (size_t)kidx * 4);
      } else {
        sc[tid] = 0ull;
      }
    }
  };

  auto convert_k = [&](int t_idx) {
    const int k0 = t_idx * BN;
    const int base_l = s_meta[0];
    const int khi_l  = s_meta[1];
    const int lt_l   = s_meta[3];
    const bool hs = tile_has_sink(k0, A.ksink);
    const bool hr = tile_has_ring(k0);
    if (!hs && !hr) {
      for (int idx = tid; idx < BN * 16; idx += R4_FA2_NT) {
        const int key = idx >> 4;
        const int c16 = idx & 15;
        const uint64_t pk = s_scl_k[key];
        const uint32_t* const tab = plut + (((pk >> 15) & 1u) << 8);
        const unsigned rg_bf2 = R4_RG_BF2[(pk >> (16 + 6 * (c16 >> 1))) & 63ull];
        const uint2 raw8 = reinterpret_cast<const uint2*>(stg_k + (size_t)key * R4_PB)[c16];
        const uint32_t w0 = r4_bf16x4_to_e4m3x4(
            r4_hmul2(tab[ raw8.x        & 0xFFu], rg_bf2),
            r4_hmul2(tab[(raw8.x >>  8) & 0xFFu], rg_bf2));
        const uint32_t w1 = r4_bf16x4_to_e4m3x4(
            r4_hmul2(tab[(raw8.x >> 16) & 0xFFu], rg_bf2),
            r4_hmul2(tab[(raw8.x >> 24) & 0xFFu], rg_bf2));
        const uint32_t w2 = r4_bf16x4_to_e4m3x4(
            r4_hmul2(tab[ raw8.y        & 0xFFu], rg_bf2),
            r4_hmul2(tab[(raw8.y >>  8) & 0xFFu], rg_bf2));
        const uint32_t w3 = r4_bf16x4_to_e4m3x4(
            r4_hmul2(tab[(raw8.y >> 16) & 0xFFu], rg_bf2),
            r4_hmul2(tab[(raw8.y >> 24) & 0xFFu], rg_bf2));
        const int swz_c16 = c16 ^ (key & 7);
        *reinterpret_cast<uint4*>(sK + (size_t)key * D + (swz_c16 << 4)) = make_uint4(w0, w1, w2, w3);
      }
      if (tid < BN) {
        s_ksc[tid] = (k0 + tid < khi_l) ? r4_scale_base_fp8(s_scl_k[tid], 0.0625f) : 0.0f;
      }
    } else {
      for (int key = warp; key < BN; key += R4_FA2_NW) {
        const int kidx = k0 + key;
        const int c16 = lane >> 1;
        const int swz_c16 = c16 ^ (key & 7);
        uint2* const dst_k = reinterpret_cast<uint2*>(sK + (size_t)key * D + (swz_c16 << 4) + ((lane & 1) << 3));
        if (kidx >= khi_l) {
          if (lane == 0) s_ksc[key] = 0.0f;
          *dst_k = make_uint2(0u, 0u);
          continue;
        }
        const bool in_sink = (A.sink_n > 0 && A.ksink != nullptr && kidx < A.sink_n);
        const bool in_ring = (!in_sink && has_ring && kidx >= lt_l);
        if (in_sink || in_ring) {
          const uint16_t* src_row = in_sink
              ? (A.ksink + ((size_t)kvh * A.sink_cap + kidx) * D)
              : ((A.pf_kring != nullptr && kidx >= base_l)
                     ? (A.pf_kring + ((size_t)kvh * A.pf_cap + (kidx - base_l)) * D)
                     : (A.kring + ((size_t)kvh * A.ring_cap + (kidx % A.ring_cap)) * D));
          const uint4 u4 = __ldg(reinterpret_cast<const uint4*>(src_row + 8 * lane));
          float amax = fmaxf(fmaxf(fabsf(kvx_bf_lo(u4.x)), fabsf(kvx_bf_hi(u4.x))),
                             fmaxf(fabsf(kvx_bf_lo(u4.y)), fabsf(kvx_bf_hi(u4.y))));
          amax = fmaxf(amax, fmaxf(fmaxf(fabsf(kvx_bf_lo(u4.z)), fabsf(kvx_bf_hi(u4.z))),
                                   fmaxf(fabsf(kvx_bf_lo(u4.w)), fabsf(kvx_bf_hi(u4.w)))));
          #pragma unroll
          for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
          const float ksc = __fmul_rn(amax, 0.0625f / 448.0f);
          const float inv = (amax > 0.0f) ? __fdiv_rn(448.0f, amax) : 0.0f;
          if (lane == 0) s_ksc[key] = ksc;
          const uint16_t p0 = r4_f32x2_to_e4m3x2(__fmul_rn(kvx_bf_lo(u4.x), inv), __fmul_rn(kvx_bf_hi(u4.x), inv));
          const uint16_t p1 = r4_f32x2_to_e4m3x2(__fmul_rn(kvx_bf_lo(u4.y), inv), __fmul_rn(kvx_bf_hi(u4.y), inv));
          const uint16_t p2 = r4_f32x2_to_e4m3x2(__fmul_rn(kvx_bf_lo(u4.z), inv), __fmul_rn(kvx_bf_hi(u4.z), inv));
          const uint16_t p3 = r4_f32x2_to_e4m3x2(__fmul_rn(kvx_bf_lo(u4.w), inv), __fmul_rn(kvx_bf_hi(u4.w), inv));
          *dst_k = make_uint2((uint32_t)p0 | ((uint32_t)p1 << 16), (uint32_t)p2 | ((uint32_t)p3 << 16));
        } else {
          const uint64_t pk = s_scl_k[key];
          if (lane == 0) s_ksc[key] = r4_scale_base_fp8(pk, 0.0625f);
          const uint32_t* const tab = plut + (((pk >> 15) & 1u) << 8);
          const unsigned rg_bf2 = R4_RG_BF2[(pk >> (16 + 6 * (lane >> 2))) & 63ull];
          const uint32_t w32 = reinterpret_cast<const uint32_t*>(stg_k + (size_t)key * R4_PB)[lane];
          const uint32_t q0 = r4_bf16x4_to_e4m3x4(
              r4_hmul2(tab[ w32        & 0xFFu], rg_bf2),
              r4_hmul2(tab[(w32 >>  8) & 0xFFu], rg_bf2));
          const uint32_t q1 = r4_bf16x4_to_e4m3x4(
              r4_hmul2(tab[(w32 >> 16) & 0xFFu], rg_bf2),
              r4_hmul2(tab[(w32 >> 24) & 0xFFu], rg_bf2));
          *dst_k = make_uint2(q0, q1);
        }
      }
    }
  };

  auto convert_v = [&](int t_idx) {
    const int k0 = t_idx * BN;
    const int base_l = s_meta[0];
    const int khi_l  = s_meta[1];
    const int lt_l   = s_meta[3];
    const bool hs = tile_has_sink(k0, A.vsink);
    const bool hr = tile_has_ring(k0);
    if (!hs && !hr) {
      for (int idx = tid; idx < (BN / 4) * R4_PB; idx += R4_FA2_NT) {
        const int kq  = idx >> 7;
        const int c   = idx & 127;
        const int g   = c >> 4;
        const int kb  = kq << 2;
        auto dec1 = [&](int s) -> uint16_t {
          const uint64_t pk = s_scl_v[kb + s];
          const uint32_t* const tab = plut + (((pk >> 15) & 1u) << 8);
          const unsigned rg_bf2 = R4_RG_BF2[(pk >> (16 + 6 * g)) & 63ull];
          return r4_bf16x2_to_e4m3x2(r4_hmul2(tab[stg_v[(size_t)(kb + s) * R4_PB + c]], rg_bf2));
        };
        const uint32_t p01 = (uint32_t)dec1(0) | ((uint32_t)dec1(1) << 16);
        const uint32_t p23 = (uint32_t)dec1(2) | ((uint32_t)dec1(3) << 16);
        const uint32_t w_even = __byte_perm(p01, p23, 0x6420u);
        const uint32_t w_odd  = __byte_perm(p01, p23, 0x7531u);
        const int d0 = c << 1;
        const int c4 = kq >> 2;
        const int sub = kq & 3;
        const int swz0 = c4 ^ ((d0 >> 1) & 3);
        *reinterpret_cast<uint32_t*>(sV_T + (size_t)d0 * BN       + (swz0 << 4) + (sub << 2)) = w_even;
        *reinterpret_cast<uint32_t*>(sV_T + (size_t)(d0 + 1) * BN + (swz0 << 4) + (sub << 2)) = w_odd;
      }
      if (tid < BN) {
        s_vsc[tid] = (k0 + tid < khi_l) ? r4_scale_base_fp8(s_scl_v[tid], 1.0f) : 0.0f;
      }
    } else {
      for (int key = warp; key < BN; key += R4_FA2_NW) {
        const int kidx = k0 + key;
        const int c4 = key >> 4;
        const int ksub = key & 15;
        uint32_t q0 = 0u, q1 = 0u;
        if (kidx >= khi_l) {
          if (lane == 0) s_vsc[key] = 0.0f;
        } else {
          const bool in_sink = (A.sink_n > 0 && A.vsink != nullptr && kidx < A.sink_n);
          const bool in_ring = (!in_sink && has_ring && kidx >= lt_l);
          if (in_sink || in_ring) {
            const uint16_t* src_row = in_sink
                ? (A.vsink + ((size_t)kvh * A.sink_cap + kidx) * D)
                : ((A.pf_vring != nullptr && kidx >= base_l)
                       ? (A.pf_vring + ((size_t)kvh * A.pf_cap + (kidx - base_l)) * D)
                       : (A.vring + ((size_t)kvh * A.ring_cap + (kidx % A.ring_cap)) * D));
            const uint4 u4 = __ldg(reinterpret_cast<const uint4*>(src_row + 8 * lane));
            float amax = fmaxf(fmaxf(fabsf(kvx_bf_lo(u4.x)), fabsf(kvx_bf_hi(u4.x))),
                               fmaxf(fabsf(kvx_bf_lo(u4.y)), fabsf(kvx_bf_hi(u4.y))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(kvx_bf_lo(u4.z)), fabsf(kvx_bf_hi(u4.z))),
                                     fmaxf(fabsf(kvx_bf_lo(u4.w)), fabsf(kvx_bf_hi(u4.w)))));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            const float vsc = __fmul_rn(amax, 1.0f / 448.0f);
            const float inv = (amax > 0.0f) ? __fdiv_rn(448.0f, amax) : 0.0f;
            if (lane == 0) s_vsc[key] = vsc;
            const uint16_t p0 = r4_f32x2_to_e4m3x2(__fmul_rn(kvx_bf_lo(u4.x), inv), __fmul_rn(kvx_bf_hi(u4.x), inv));
            const uint16_t p1 = r4_f32x2_to_e4m3x2(__fmul_rn(kvx_bf_lo(u4.y), inv), __fmul_rn(kvx_bf_hi(u4.y), inv));
            const uint16_t p2 = r4_f32x2_to_e4m3x2(__fmul_rn(kvx_bf_lo(u4.z), inv), __fmul_rn(kvx_bf_hi(u4.z), inv));
            const uint16_t p3 = r4_f32x2_to_e4m3x2(__fmul_rn(kvx_bf_lo(u4.w), inv), __fmul_rn(kvx_bf_hi(u4.w), inv));
            q0 = (uint32_t)p0 | ((uint32_t)p1 << 16);
            q1 = (uint32_t)p2 | ((uint32_t)p3 << 16);
          } else {
            const uint64_t pk = s_scl_v[key];
            if (lane == 0) s_vsc[key] = r4_scale_base_fp8(pk, 1.0f);
            const uint32_t* const tab = plut + (((pk >> 15) & 1u) << 8);
            const unsigned rg_bf2 = R4_RG_BF2[(pk >> (16 + 6 * (lane >> 2))) & 63ull];
            const uint32_t w32 = reinterpret_cast<const uint32_t*>(stg_v + (size_t)key * R4_PB)[lane];
            q0 = r4_bf16x4_to_e4m3x4(
                r4_hmul2(tab[ w32        & 0xFFu], rg_bf2),
                r4_hmul2(tab[(w32 >>  8) & 0xFFu], rg_bf2));
            q1 = r4_bf16x4_to_e4m3x4(
                r4_hmul2(tab[(w32 >> 16) & 0xFFu], rg_bf2),
                r4_hmul2(tab[(w32 >> 24) & 0xFFu], rg_bf2));
          }
        }
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int d0 = 8 * lane + e;
          const int swz0 = c4 ^ ((d0 >> 1) & 3);
          sV_T[(size_t)d0 * BN + (swz0 << 4) + ksub] = (uint8_t)((q0 >> (8 * e)) & 0xFFu);
          const int d1 = 8 * lane + 4 + e;
          const int swz1 = c4 ^ ((d1 >> 1) & 3);
          sV_T[(size_t)d1 * BN + (swz1 << 4) + ksub] = (uint8_t)((q1 >> (8 * e)) & 0xFFu);
        }
      }
    }
  };

  // Prologue: prefetch K(0) and V(0)
  const int ntiles = s_meta[2];
  if (ntiles > 0) {
    load_part(0, 0);
    kvx_commit();
    load_part(1, 0);
    kvx_commit();
  }

  float o[16][4];
  #pragma unroll
  for (int n = 0; n < 16; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;
  float m0 = -1e30f, m1 = -1e30f, l0 = 0.0f, l1 = 0.0f;

  // Main KV loop: 64 keys per iteration, 0-spill, cp.async overlapped with FP8 MMA!
  for (int t = 0; t < ntiles; ++t) {
    // 1. Wait for K(t) arrival & convert K(t) -> sK (single convert_k call site!)
    kvx_waitn<1>();
    __syncthreads();
    convert_k(t);
    __syncthreads();

    // 2. Prefetch K(t+1) into stg_k while QK^T(t) executes on sK
    if (t + 1 < ntiles) {
      load_part(0, t + 1);
      kvx_commit();
    }

    // 3. QK^T(t): part 0 owns keys 0..31 (4 m16n8 tiles), part 1 owns keys 32..63
    float s[4][4];
    #pragma unroll
    for (int w = 0; w < 4; ++w) s[w][0] = s[w][1] = s[w][2] = s[w][3] = 0.0f;

    #pragma unroll 1
    for (int kp = 0; kp < 8; ++kp) { // 8 * 32 = 256 dims
      unsigned qa[4];
      {
        const int r   = 16 * tile + (lane & 15);
        const int c16 = 2 * kp + (lane >> 4);
        kvx_ldm4(qa, sQ + (size_t)r * D + ((c16 ^ (r & 7)) << 4));
      }
      #pragma unroll
      for (int h2 = 0; h2 < 2; ++h2) {
        unsigned kb[4];
        const int r   = 32 * part + 16 * h2 + (lane & 7) + 8 * (lane >> 4);
        const int c16 = 2 * kp + ((lane >> 3) & 1);
        kvx_ldm4(kb, sK + (size_t)r * D + ((c16 ^ (r & 7)) << 4));
        r4_mma_e4m3(s[2 * h2 + 0], qa, kb[0], kb[1]);
        r4_mma_e4m3(s[2 * h2 + 1], qa, kb[2], kb[3]);
      }
    }

    // Scale scores, apply causal mask, compute local max across 32 keys
    const int k0 = t * BN;
    const int base_l = s_meta[0];
    const int row0 = 16 * tile + gi;
    const int row1 = row0 + 8;
    const int tk0 = t0 + row0 / G;
    const int tk1 = t0 + row1 / G;
    const int qend0 = (tk0 < A.M) ? (base_l + tk0 + 1) : 0;
    const int qend1 = (tk1 < A.M) ? (base_l + tk1 + 1) : 0;
    const float qsc0 = sQ_scale[row0];
    const float qsc1 = sQ_scale[row1];
    float mx0 = -1e30f, mx1 = -1e30f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
      const int kk0 = 32 * part + 8 * w + 2 * tig;
      const int kk1 = kk0 + 1;
      const float ks0 = s_ksc[kk0];
      const float ks1 = s_ksc[kk1];
      s[w][0] = (k0 + kk0 < qend0) ? __fmul_rn(s[w][0], __fmul_rn(qsc0, ks0)) : -__int_as_float(0x7f800000u);
      s[w][1] = (k0 + kk1 < qend0) ? __fmul_rn(s[w][1], __fmul_rn(qsc0, ks1)) : -__int_as_float(0x7f800000u);
      s[w][2] = (k0 + kk0 < qend1) ? __fmul_rn(s[w][2], __fmul_rn(qsc1, ks0)) : -__int_as_float(0x7f800000u);
      s[w][3] = (k0 + kk1 < qend1) ? __fmul_rn(s[w][3], __fmul_rn(qsc1, ks1)) : -__int_as_float(0x7f800000u);
      mx0 = fmaxf(mx0, fmaxf(s[w][0], s[w][1]));
      mx1 = fmaxf(mx1, fmaxf(s[w][2], s[w][3]));
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
    if (tig == 0) {
      x_mx[tile][gi][part]     = mx0;
      x_mx[tile][gi + 8][part] = mx1;
    }

    // 4. Wait for V(t) arrival + sync x_mx; convert V(t) -> sV_T & s_vsc
    if (t + 1 < ntiles) kvx_waitn<1>();
    else                kvx_waitn<0>();
    __syncthreads();
    convert_v(t);
    __syncthreads();

    // 5. Prefetch V(t+1) into stg_v while Softmax + PV(t) execute!
    if (t + 1 < ntiles) {
      load_part(1, t + 1);
      kvx_commit();
    }

    // 6. Online Softmax + per-half-tile (32-key) P*vsc E4M3 quantization into sP
    const float x0 = fmaxf(m0, fmaxf(x_mx[tile][gi][0],     x_mx[tile][gi][1]));
    const float x1 = fmaxf(m1, fmaxf(x_mx[tile][gi + 8][0], x_mx[tile][gi + 8][1]));
    const float c0 = exp2f((m0 - x0) * R4_LOG2E);
    const float c1 = exp2f((m1 - x1) * R4_LOG2E);
    m0 = x0; m1 = x1;
    const float y0 = x0 * R4_LOG2E;
    const float y1 = x1 * R4_LOG2E;

    float r0s = 0.0f, r1s = 0.0f;
    float pm0 = 0.0f, pm1 = 0.0f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
      const float p0 = exp2f(s[w][0] * R4_LOG2E - y0);
      const float p1 = exp2f(s[w][1] * R4_LOG2E - y0);
      const float p2 = exp2f(s[w][2] * R4_LOG2E - y1);
      const float p3 = exp2f(s[w][3] * R4_LOG2E - y1);
      r0s += (p0 + p1);
      r1s += (p2 + p3);
      const int kk0 = 32 * part + 8 * w + 2 * tig;
      const float va = s_vsc[kk0];
      const float vb = s_vsc[kk0 + 1];
      s[w][0] = __fmul_rn(p0, va);
      s[w][1] = __fmul_rn(p1, vb);
      s[w][2] = __fmul_rn(p2, va);
      s[w][3] = __fmul_rn(p3, vb);
      pm0 = fmaxf(pm0, fmaxf(s[w][0], s[w][1]));
      pm1 = fmaxf(pm1, fmaxf(s[w][2], s[w][3]));
    }
    r0s += __shfl_xor_sync(0xffffffffu, r0s, 1);
    r0s += __shfl_xor_sync(0xffffffffu, r0s, 2);
    r1s += __shfl_xor_sync(0xffffffffu, r1s, 1);
    r1s += __shfl_xor_sync(0xffffffffu, r1s, 2);
    pm0 = fmaxf(pm0, __shfl_xor_sync(0xffffffffu, pm0, 1));
    pm0 = fmaxf(pm0, __shfl_xor_sync(0xffffffffu, pm0, 2));
    pm1 = fmaxf(pm1, __shfl_xor_sync(0xffffffffu, pm1, 1));
    pm1 = fmaxf(pm1, __shfl_xor_sync(0xffffffffu, pm1, 2));

    const float ps0_loc = __fmul_rn(pm0, 1.0f / 448.0f);
    const float ps1_loc = __fmul_rn(pm1, 1.0f / 448.0f);
    const float pinv0   = (pm0 > 0.0f) ? __fdiv_rn(448.0f, pm0) : 0.0f;
    const float pinv1   = (pm1 > 0.0f) ? __fdiv_rn(448.0f, pm1) : 0.0f;

    uint8_t* const sP_tile = sP + (size_t)tile * 16 * BN;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
      const int col = 32 * part + 8 * w + 2 * tig;
      const int c4  = col >> 4;
      const int csub = col & 15;
      const int swz_r0 = c4 ^ ((gi >> 1) & 3);
      const int swz_r1 = c4 ^ (((gi + 8) >> 1) & 3);
      *reinterpret_cast<uint16_t*>(sP_tile + (size_t)gi       * BN + (swz_r0 << 4) + csub) =
          r4_f32x2_to_e4m3x2(__fmul_rn(s[w][0], pinv0), __fmul_rn(s[w][1], pinv0));
      *reinterpret_cast<uint16_t*>(sP_tile + (size_t)(gi + 8) * BN + (swz_r1 << 4) + csub) =
          r4_f32x2_to_e4m3x2(__fmul_rn(s[w][2], pinv1), __fmul_rn(s[w][3], pinv1));
    }
    if (tig == 0) {
      x_sm[tile][gi][part]     = r0s;
      x_sm[tile][gi + 8][part] = r1s;
      s_ps[tile][gi][part]     = ps0_loc;
      s_ps[tile][gi + 8][part] = ps1_loc;
    }
    __syncthreads();

    // 7. PV(t): rescale o once, then accumulate Half 0 and Half 1 sequentially (minimal live regs!)
    l0 = l0 * c0 + (x_sm[tile][gi][0]     + x_sm[tile][gi][1]);
    l1 = l1 * c1 + (x_sm[tile][gi + 8][0] + x_sm[tile][gi + 8][1]);
    #pragma unroll
    for (int n = 0; n < 16; ++n) {
      o[n][0] = __fmul_rn(o[n][0], c0);
      o[n][1] = __fmul_rn(o[n][1], c0);
      o[n][2] = __fmul_rn(o[n][2], c1);
      o[n][3] = __fmul_rn(o[n][3], c1);
    }

    const int d_warp = 128 * part;
    const int pr_row = lane & 15;
    #pragma unroll 1
    for (int kh = 0; kh < 2; ++kh) {
      const float ps0_h = s_ps[tile][gi][kh];
      const float ps1_h = s_ps[tile][gi + 8][kh];
      unsigned pa[4];
      const int c4_p = 2 * kh + (lane >> 4);
      kvx_ldm4(pa, sP_tile + (size_t)pr_row * BN + ((c4_p ^ ((pr_row >> 1) & 3)) << 4));
      #pragma unroll
      for (int blk = 0; blk < 8; ++blk) {
        const int vr = d_warp + 16 * blk + (lane & 7) + 8 * (lane >> 4);
        const int swz_k = (2 * kh + ((lane >> 3) & 1)) ^ ((vr >> 1) & 3);
        unsigned vb[4];
        kvx_ldm4(vb, sV_T + (size_t)vr * BN + (swz_k << 4));
        r4_mma_e4m3_scaled_acc(o[2 * blk + 0], pa, vb[0], vb[1], ps0_h, ps1_h);
        r4_mma_e4m3_scaled_acc(o[2 * blk + 1], pa, vb[2], vb[3], ps0_h, ps1_h);
        if (blk < 7) __syncwarp();
      }
    }
  }

  // 8. Fused Epilogue (reuses sm_dyn as float[24][256])
  r4_fa2_fused_epilogue(A, reinterpret_cast<float*>(sm_dyn), o, l0, l1,
                        t0, kvh, warp, lane, tile, part, gi, tig);
}

// ============================================================================
// Kernel 2: Exact BF16 FlashAttention-2 RotG4 Prefill (`YSKN_Q35_PF_FP8=0`)
// ============================================================================
__global__ void __launch_bounds__(R4_FA2_NT, 1)
q35_fa2_rotg4_bf16_kernel(Q35PfFa2Args A) {
  constexpr int BN = R4_FA2_BN16; // 32
  constexpr int BM = R4_FA2_BM;   // 96
  constexpr int D  = R4_D;        // 256
  constexpr int G  = Q35_NH / Q35_KVH; // 6

  static_assert(r4_fa2_bf16_smem() + R4_FA2_RT * 4 * 32 * sizeof(uint2) + 2 * R4_FA2_RT * 16 * 2 * sizeof(float) + 2 * BN * sizeof(float) <= 101376,
                "BF16 FA2 SMEM exceeds sm_120 99 KB limit");

  extern __shared__ __align__(16) uint16_t sm_bf[];
  __shared__ uint2 x_p[R4_FA2_RT][4][32];  // 6,144 B
  __shared__ float x_mx[R4_FA2_RT][16][2]; //   768 B
  __shared__ float x_sm[R4_FA2_RT][16][2]; //   768 B
  __shared__ float s_ksc[BN];              //   128 B
  __shared__ float s_vsc[BN];              //   128 B

  uint16_t* const sQ      = sm_bf;                                      // 49,152 B
  uint16_t* const sK      = sQ + BM * D;                                // 16,384 B
  uint16_t* const sV      = sK + BN * D;                                // 16,384 B
  uint8_t*  const stg_k   = reinterpret_cast<uint8_t*>(sV + BN * D);    //  4,096 B
  uint8_t*  const stg_v   = stg_k + BN * R4_PB;                         //  4,096 B
  uint64_t* const s_scl_k = reinterpret_cast<uint64_t*>(stg_v + BN * R4_PB); // 256 B
  uint64_t* const s_scl_v = s_scl_k + BN;                               //    256 B
  uint32_t* const plut    = reinterpret_cast<uint32_t*>(s_scl_v + BN);  //  2,048 B

  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int tile = warp >> 1; // 0..5
  const int part = warp & 1;  // 0..1
  const int gi   = lane >> 2; // 0..7
  const int tig  = lane & 3;  // 0..3

  const int q_blk = (int)gridDim.x - 1 - (int)blockIdx.x;
  const int t0    = q_blk * R4_FA2_BQ;
  const int kvh   = (int)blockIdx.z;

  r4_init_plut(plut);
  pdl_wait(); pdl_trigger();
  const int base = *A.d_pos;

  const int nh = (A.tp == 2) ? (Q35_NH / 2) : Q35_NH;
  // 1. Load all 96 Q-rows ONCE into sQ[96][256] (BF16, XOR swizzle c ^ (r & 7))
  for (int idx = tid; idx < BM * 32; idx += R4_FA2_NT) {
    const int r  = idx >> 5;
    const int c  = idx & 31;
    const int tk = t0 + r / G;
    const int hd = kvh * G + (r % G);
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (tk < A.M) {
      v = __ldg(reinterpret_cast<const uint4*>(A.q16 + ((size_t)tk * nh + hd) * D + 8 * c));
    }
    *reinterpret_cast<uint4*>(sQ + (size_t)r * D + 8 * (c ^ (r & 7))) = v;
  }

  const int tk_max = min(t0 + R4_FA2_BQ - 1, A.M - 1);
  const int khi    = base + tk_max + 1;
  const int ntiles = (khi + BN - 1) / BN;

  const bool has_ring = (A.local_shift > 0 && (A.kring != nullptr || A.pf_kring != nullptr));
  int loc_thr = 0x7fffffff;
  if (has_ring) {
    const int qb = (base + t0) >> A.local_shift;
    loc_thr = (qb > 1) ? ((qb - 1) << A.local_shift) : 0;
  }

  const uint8_t*  const kp_h      = A.kp       + (size_t)kvh * A.max_ctx * R4_PB;
  const uint8_t*  const vp_h      = A.vp       + (size_t)kvh * A.max_ctx * R4_PB;
  const uint16_t* const kps_h     = A.kps_bf16 + (size_t)kvh * A.max_ctx * 4;
  const uint16_t* const vps_h     = A.vps_bf16 + (size_t)kvh * A.max_ctx * 4;
  const uint16_t* const ksink_h   = A.ksink    ? (A.ksink    + (size_t)kvh * A.sink_cap * D) : nullptr;
  const uint16_t* const vsink_h   = A.vsink    ? (A.vsink    + (size_t)kvh * A.sink_cap * D) : nullptr;
  const uint16_t* const kring_h   = A.kring    ? (A.kring    + (size_t)kvh * A.ring_cap * D) : nullptr;
  const uint16_t* const vring_h   = A.vring    ? (A.vring    + (size_t)kvh * A.ring_cap * D) : nullptr;
  const uint16_t* const pfkring_h = A.pf_kring ? (A.pf_kring + (size_t)kvh * A.pf_cap   * D) : nullptr;
  const uint16_t* const pfvring_h = A.pf_vring ? (A.pf_vring + (size_t)kvh * A.pf_cap   * D) : nullptr;

  auto tile_all_bf16 = [&](int k0, const uint16_t* sink_p) -> bool {
    if (has_ring && k0 >= loc_thr) return true;
    if (A.sink_n > 0 && sink_p != nullptr && k0 + BN <= A.sink_n) return true;
    return false;
  };

  auto load_part = [&](int kv, int t_idx) {
    const int k0 = t_idx * BN;
    const uint16_t* const sink_p = kv ? vsink_h : ksink_h;
    if (tile_all_bf16(k0, sink_p)) return;
    uint8_t*  const sb = kv ? stg_v   : stg_k;
    uint64_t* const sc = kv ? s_scl_v : s_scl_k;
    const uint8_t*  const pg = kv ? vp_h  : kp_h;
    const uint16_t* const sg = kv ? vps_h : kps_h;
    // 32 keys x 8 uint4s = 256 cp.async.16 (< 384 threads!)
    if (tid < BN * 8) {
      const int key  = tid >> 3;
      const int g    = tid & 7;
      const int kidx = k0 + key;
      uint8_t* const dst = sb + (size_t)key * R4_PB + (g << 4);
      const bool in_sink = (A.sink_n > 0 && sink_p != nullptr && kidx < A.sink_n);
      const bool in_ring = (!in_sink && has_ring && kidx >= loc_thr);
      if (kidx < khi && !in_sink && !in_ring) {
        kvx_cp16(dst, pg + (size_t)kidx * R4_PB + (g << 4));
      } else {
        *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    if (tid < BN) {
      const int kidx = k0 + tid;
      const bool in_sink = (A.sink_n > 0 && sink_p != nullptr && kidx < A.sink_n);
      const bool in_ring = (!in_sink && has_ring && kidx >= loc_thr);
      if (kidx < khi && !in_sink && !in_ring) {
        kvx_cp8(sc + tid, sg + (size_t)kidx * 4);
      } else {
        sc[tid] = 0ull;
      }
    }
  };

  auto convert_part = [&](int kv, int t_idx) {
    const int k0 = t_idx * BN;
    uint16_t*       const dst_buf = kv ? sV      : sK;
    const uint8_t*  const src_pay = kv ? stg_v   : stg_k;
    const uint64_t* const src_scl = kv ? s_scl_v : s_scl_k;
    float*          const dst_sc  = kv ? s_vsc   : s_ksc;
    const uint16_t* const sink_p  = kv ? vsink_h   : ksink_h;
    const uint16_t* const ring_p  = kv ? vring_h   : kring_h;
    const uint16_t* const pfr_p   = kv ? pfvring_h : pfkring_h;
    const float extra_mul = kv ? 1.0f : 0.0625f;
    const bool hs = (A.sink_n > 0 && sink_p != nullptr && k0 < A.sink_n);
    const bool hr = has_ring && (k0 + BN > loc_thr);

    if (!hs && !hr) {
      for (int idx = tid; idx < BN * 32; idx += R4_FA2_NT) {
        const int key = idx >> 5;
        const int c   = idx & 31;
        const uint64_t pk = src_scl[key];
        const uint32_t* const tab = plut + (((pk >> 15) & 1u) << 8);
        const unsigned rg_bf2 = R4_RG_BF2[(pk >> (16 + 6 * (c >> 2))) & 63ull];
        const uint32_t w32 = reinterpret_cast<const uint32_t*>(src_pay + (size_t)key * R4_PB)[c];
        const uint4 u4 = make_uint4(
            r4_hmul2(tab[ w32        & 0xFFu], rg_bf2),
            r4_hmul2(tab[(w32 >>  8) & 0xFFu], rg_bf2),
            r4_hmul2(tab[(w32 >> 16) & 0xFFu], rg_bf2),
            r4_hmul2(tab[(w32 >> 24) & 0xFFu], rg_bf2));
        *reinterpret_cast<uint4*>(dst_buf + (size_t)key * D + 8 * (c ^ (key & 7))) = u4;
      }
      if (tid < BN) dst_sc[tid] = (k0 + tid < khi) ? r4_scale_base(src_scl[tid], extra_mul) : 0.0f;
    } else {
      for (int idx = tid; idx < BN * 32; idx += R4_FA2_NT) {
        const int key  = idx >> 5;
        const int c    = idx & 31;
        const int kidx = k0 + key;
        uint4 u4;
        if (kidx >= khi) {
          u4 = make_uint4(0u, 0u, 0u, 0u);
        } else if (A.sink_n > 0 && sink_p != nullptr && kidx < A.sink_n) {
          u4 = __ldg(reinterpret_cast<const uint4*>(sink_p + (size_t)kidx * D + 8 * c));
        } else if (has_ring && kidx >= loc_thr) {
          const uint16_t* rsrc = (pfr_p != nullptr && kidx >= base)
              ? (pfr_p + (size_t)(kidx - base) * D)
              : (ring_p + (size_t)(kidx % A.ring_cap) * D);
          u4 = __ldg(reinterpret_cast<const uint4*>(rsrc + 8 * c));
        } else {
          const uint64_t pk = src_scl[key];
          const uint32_t* const tab = plut + (((pk >> 15) & 1u) << 8);
          const unsigned rg_bf2 = R4_RG_BF2[(pk >> (16 + 6 * (c >> 2))) & 63ull];
          const uint32_t w32 = reinterpret_cast<const uint32_t*>(src_pay + (size_t)key * R4_PB)[c];
          u4 = make_uint4(
              r4_hmul2(tab[ w32        & 0xFFu], rg_bf2),
              r4_hmul2(tab[(w32 >>  8) & 0xFFu], rg_bf2),
              r4_hmul2(tab[(w32 >> 16) & 0xFFu], rg_bf2),
              r4_hmul2(tab[(w32 >> 24) & 0xFFu], rg_bf2));
        }
        *reinterpret_cast<uint4*>(dst_buf + (size_t)key * D + 8 * (c ^ (key & 7))) = u4;
      }
      if (tid < BN) {
        const int kidx = k0 + tid;
        if (kidx >= khi) dst_sc[tid] = 0.0f;
        else if ((A.sink_n > 0 && sink_p != nullptr && kidx < A.sink_n) || (has_ring && kidx >= loc_thr)) dst_sc[tid] = extra_mul;
        else dst_sc[tid] = r4_scale_base(src_scl[tid], extra_mul);
      }
    }
  };

  if (ntiles > 0) {
    load_part(0, 0);
    kvx_commit();
    load_part(1, 0);
    kvx_commit();
    kvx_waitn<1>();
    __syncthreads();
    convert_part(0, 0);
    __syncthreads();
  }

  const int row0  = 16 * tile + gi;
  const int row1  = row0 + 8;
  const int tk0   = t0 + row0 / G;
  const int tk1   = t0 + row1 / G;
  const int qend0 = (tk0 < A.M) ? (base + tk0 + 1) : 0;
  const int qend1 = (tk1 < A.M) ? (base + tk1 + 1) : 0;

  float o[16][4];
  #pragma unroll
  for (int n = 0; n < 16; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;
  float m0 = -1e30f, m1 = -1e30f, l0 = 0.0f, l1 = 0.0f;

  for (int t = 0; t < ntiles; ++t) {
    if (t + 1 < ntiles) {
      load_part(0, t + 1);
      kvx_commit();
    }

    // QK^T(t): part 0 owns keys 0..15 (2 m16n8 tiles), part 1 owns keys 16..31
    float s[2][4];
    s[0][0] = s[0][1] = s[0][2] = s[0][3] = 0.0f;
    s[1][0] = s[1][1] = s[1][2] = s[1][3] = 0.0f;

    #pragma unroll
    for (int kp = 0; kp < 8; ++kp) { // 8 * 32 = 256 dims (2 x m16n8k16 per kp!)
      unsigned qa0[4], qa1[4];
      {
        const int r  = 16 * tile + (lane & 15);
        const int c0 = 4 * kp + (lane >> 4);
        const int c1 = 4 * kp + 2 + (lane >> 4);
        kvx_ldm4(qa0, sQ + (size_t)r * D + 8 * (c0 ^ (r & 7)));
        kvx_ldm4(qa1, sQ + (size_t)r * D + 8 * (c1 ^ (r & 7)));
      }
      #pragma unroll
      for (int w = 0; w < 2; ++w) {
        unsigned kb[4];
        const int r = 16 * part + 8 * w + (lane & 7);
        const int c = 4 * kp + (lane >> 3);
        kvx_ldm4(kb, sK + (size_t)r * D + 8 * (c ^ (r & 7)));
        kvx_atx_mma_bf16(s[w], qa0, kb[0], kb[1]);
        kvx_atx_mma_bf16(s[w], qa1, kb[2], kb[3]);
      }
    }

    const int k0 = t * BN;
    float mx0 = -1e30f, mx1 = -1e30f;
    #pragma unroll
    for (int w = 0; w < 2; ++w) {
      const int kk0 = 16 * part + 8 * w + 2 * tig;
      const int kk1 = kk0 + 1;
      const float ks0 = s_ksc[kk0];
      const float ks1 = s_ksc[kk1];
      s[w][0] = (k0 + kk0 < qend0) ? __fmul_rn(s[w][0], ks0) : -__int_as_float(0x7f800000u);
      s[w][1] = (k0 + kk1 < qend0) ? __fmul_rn(s[w][1], ks1) : -__int_as_float(0x7f800000u);
      s[w][2] = (k0 + kk0 < qend1) ? __fmul_rn(s[w][2], ks0) : -__int_as_float(0x7f800000u);
      s[w][3] = (k0 + kk1 < qend1) ? __fmul_rn(s[w][3], ks1) : -__int_as_float(0x7f800000u);
      mx0 = fmaxf(mx0, fmaxf(s[w][0], s[w][1]));
      mx1 = fmaxf(mx1, fmaxf(s[w][2], s[w][3]));
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
    if (tig == 0) {
      x_mx[tile][gi][part]     = mx0;
      x_mx[tile][gi + 8][part] = mx1;
    }

    if (t + 1 < ntiles) kvx_waitn<1>();
    else                kvx_waitn<0>();
    __syncthreads();
    convert_part(1, t);
    __syncthreads();

    if (t + 1 < ntiles) {
      load_part(1, t + 1);
      kvx_commit();
    }

    const float x0 = fmaxf(m0, fmaxf(x_mx[tile][gi][0],     x_mx[tile][gi][1]));
    const float x1 = fmaxf(m1, fmaxf(x_mx[tile][gi + 8][0], x_mx[tile][gi + 8][1]));
    const float c0 = exp2f((m0 - x0) * R4_LOG2E);
    const float c1 = exp2f((m1 - x1) * R4_LOG2E);
    m0 = x0; m1 = x1;
    const float y0 = x0 * R4_LOG2E;
    const float y1 = x1 * R4_LOG2E;

    float r0s = 0.0f, r1s = 0.0f;
    #pragma unroll
    for (int w = 0; w < 2; ++w) {
      const float p0 = exp2f(s[w][0] * R4_LOG2E - y0);
      const float p1 = exp2f(s[w][1] * R4_LOG2E - y0);
      const float p2 = exp2f(s[w][2] * R4_LOG2E - y1);
      const float p3 = exp2f(s[w][3] * R4_LOG2E - y1);
      r0s += (p0 + p1);
      r1s += (p2 + p3);
      const int kk0 = 16 * part + 8 * w + 2 * tig;
      const float va = s_vsc[kk0];
      const float vb = s_vsc[kk0 + 1];
      x_p[tile][2 * part + w][lane] = make_uint2(
          kvx_pack_bf16x2(__fmul_rn(p0, va), __fmul_rn(p1, vb)),
          kvx_pack_bf16x2(__fmul_rn(p2, va), __fmul_rn(p3, vb)));
    }
    r0s += __shfl_xor_sync(0xffffffffu, r0s, 1);
    r0s += __shfl_xor_sync(0xffffffffu, r0s, 2);
    r1s += __shfl_xor_sync(0xffffffffu, r1s, 1);
    r1s += __shfl_xor_sync(0xffffffffu, r1s, 2);
    if (tig == 0) {
      x_sm[tile][gi][part]     = r0s;
      x_sm[tile][gi + 8][part] = r1s;
    }
    __syncthreads();

    l0 = l0 * c0 + (x_sm[tile][gi][0]     + x_sm[tile][gi][1]);
    l1 = l1 * c1 + (x_sm[tile][gi + 8][0] + x_sm[tile][gi + 8][1]);
    if (__any_sync(0xffffffffu, c0 != 1.f || c1 != 1.f)) {
      #pragma unroll
      for (int n = 0; n < 16; ++n) {
        o[n][0] *= c0; o[n][1] *= c0;
        o[n][2] *= c1; o[n][3] *= c1;
      }
    }

    #pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const uint2 pA = x_p[tile][2 * kk][lane];
      const uint2 pB = x_p[tile][2 * kk + 1][lane];
      const unsigned pa[4] = {pA.x, pA.y, pB.x, pB.y};
      #pragma unroll
      for (int q = 0; q < 8; ++q) {
        const int np = 8 * part + q;
        unsigned bb[4];
        const int r = 16 * kk + ((lane >> 3) & 1) * 8 + (lane & 7);
        const int c = 2 * np + (lane >> 4);
        kvx_ldm4t(bb, sV + (size_t)r * D + 8 * (c ^ (r & 7)));
        kvx_atx_mma_bf16(o[2 * q],     pa, bb[0], bb[1]);
        kvx_atx_mma_bf16(o[2 * q + 1], pa, bb[2], bb[3]);
      }
    }

    if (t + 1 < ntiles) {
      kvx_waitn<1>();
      __syncthreads();
      convert_part(0, t + 1);
      __syncthreads();
    }
  }

  r4_fa2_fused_epilogue(A, reinterpret_cast<float*>(sm_bf), o, l0, l1,
                        t0, kvh, warp, lane, tile, part, gi, tig);
}

static int g_fa2_fp8_ready[32]  = {-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1};
static int g_fa2_bf16_ready[32] = {-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1};
static int g_fa3_fp8_ready[32]  = {-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1};

// ============================================================================
// Wave 3 (W3-A): Pre-Unpacked Ephemeral FP8 Scratch + Pre-Transposed V_fp8_T
//              + BM=128 (BQ=21) Register-P Double-Buffered Pure-FP8 FA2
// ============================================================================
constexpr int R4_FA3_UNPACK_NW = 8;
constexpr int R4_FA3_UNPACK_NT = R4_FA3_UNPACK_NW * 32; // 256 threads
constexpr int R4_FA3_NW        = 8;                     // 8 warps = 256 threads
constexpr int R4_FA3_NT        = R4_FA3_NW * 32;        // 256 threads
constexpr int R4_FA3_BQ        = 21;                    // 21 tokens/CTA -> 126 active Q-rows
constexpr int R4_FA3_BM        = 128;                   // 8 warps x 16 rows/warp (rows 126..127 masked)

__host__ __device__ constexpr size_t r4_unpack_fp8_smem() {
  return (size_t)R4_FA2_BN8 * R4_PB                 // stg_v     [64][128] =  8,192 B
       + (size_t)R4_D * R4_FA2_BN8                  // sV_T      [256][64] = 16,384 B (first 8 KB reused as stg_k)
       + (size_t)2 * R4_FA2_BN8 * sizeof(uint64_t)  // s_scl_k/v [2][64]   =  1,024 B
       + (size_t)2 * 256 * sizeof(uint32_t);        // plut      [2][256]  =  2,048 B
} // = 27,648 B (27.0 KB -> 3 CTAs/SM on sm_89/sm_120)

__host__ __device__ constexpr size_t r4_fa3_fp8_smem() {
  return (size_t)R4_FA3_BM * R4_D         // sQ      [128][256]   = 32,768 B
       + (size_t)2 * R4_FA2_BN8 * R4_D    // sK[2]   [2][64][256] = 32,768 B
       + (size_t)2 * R4_D * R4_FA2_BN8;   // sV_T[2] [2][256][64] = 32,768 B
} // = 98,304 B (96.0 KB) + 1,552 B static = 99,856 B <= 101,376 B!

// ============================================================================
// Kernel 3: Pre-Unpack RotG4/Sink/BF16-Ring -> Ephemeral Swizzled FP8 Scratch
//   - sc_k_fp8   : [Q35_KVH][sc_cap_tokens/64][64][256], swizzle c16 ^ (key & 7)
//   - sc_v_fp8_t : [Q35_KVH][sc_cap_tokens/64][256][64], swizzle c4 ^ ((d >> 1) & 3)
//   - sc_k_sc / sc_v_sc : [Q35_KVH][sc_cap_tokens]
//   - Grid: (n_unpack, Q35_KVH), Block: 256 threads (8 warps)
// ============================================================================
__global__ void __launch_bounds__(R4_FA3_UNPACK_NT)
q35_rotg4_unpack_fp8_kernel(const __grid_constant__ Q35PfFa2Args A) {
  constexpr int BN = R4_FA2_BN8;       // 64
  constexpr int D  = R4_D;             // 256
  constexpr int NT = R4_FA3_UNPACK_NT; // 256
  constexpr int NW = R4_FA3_UNPACK_NW; // 8

  static_assert(r4_unpack_fp8_smem() <= 49152, "Unpack FP8 SMEM exceeds 48 KB");

  extern __shared__ __align__(16) uint8_t sm_dyn[];
  uint8_t*  const stg_v   = sm_dyn;                                     //  8,192 B
  uint8_t*  const sV_T    = stg_v + BN * R4_PB;                         // 16,384 B
  uint8_t*  const stg_k   = sV_T;                                       //  8,192 B (aliases first half of sV_T during K phase)
  uint64_t* const s_scl_k = reinterpret_cast<uint64_t*>(sV_T + D * BN); //    512 B
  uint64_t* const s_scl_v = s_scl_k + BN;                               //    512 B
  uint32_t* const plut    = reinterpret_cast<uint32_t*>(s_scl_v + BN);  //  2,048 B

  const int tid    = threadIdx.x;
  const int warp   = tid >> 5;
  const int lane   = tid & 31;
  const int t_idx  = A.sc_t_start + (int)blockIdx.x;
  const int kvh    = (int)blockIdx.y;
  const int k0     = t_idx * BN;
  const int base_l = A.sc_base_host;
  const int khi_l  = base_l + A.M;
  const int lt_l   = A.sc_lt_unpack;
  const bool has_ring = (A.local_shift > 0 && (A.kring != nullptr || A.pf_kring != nullptr));

  r4_init_plut_fp8(plut);
  pdl_wait(); pdl_trigger();

  auto tile_has_sink = [&](const uint16_t* sink_base) -> bool {
    return (A.sink_n > 0 && sink_base != nullptr && k0 < A.sink_n);
  };
  auto tile_has_ring = [&]() -> bool {
    return has_ring && (k0 + BN > lt_l);
  };
  auto tile_all_bf16 = [&](const uint16_t* sink_base) -> bool {
    if (has_ring && k0 >= lt_l) return true;
    if (A.sink_n > 0 && sink_base != nullptr && k0 + BN <= A.sink_n) return true;
    return false;
  };

  auto load_part = [&](int kv) {
    const uint16_t* const sink_base = kv ? A.vsink : A.ksink;
    if (tile_all_bf16(sink_base)) return;
    uint8_t*  const sb = kv ? stg_v   : stg_k;
    uint64_t* const sc = kv ? s_scl_v : s_scl_k;
    const uint8_t*  const pg = (kv ? A.vp       : A.kp)       + (size_t)kvh * A.max_ctx * R4_PB;
    const uint16_t* const sg = (kv ? A.vps_bf16 : A.kps_bf16) + (size_t)kvh * A.max_ctx * 4;
    #pragma unroll
    for (int c = tid; c < BN * 8; c += NT) {
      const int key  = c >> 3;
      const int g    = c & 7;
      const int kidx = k0 + key;
      uint8_t* const dst = sb + (size_t)key * R4_PB + (g << 4);
      const bool in_sink = (A.sink_n > 0 && sink_base != nullptr && kidx < A.sink_n);
      const bool in_ring = (!in_sink && has_ring && kidx >= lt_l);
      if (kidx < khi_l && !in_sink && !in_ring) {
        kvx_cp16(dst, pg + (size_t)kidx * R4_PB + (g << 4));
      } else {
        *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    if (tid < BN) {
      const int kidx = k0 + tid;
      const bool in_sink = (A.sink_n > 0 && sink_base != nullptr && kidx < A.sink_n);
      const bool in_ring = (!in_sink && has_ring && kidx >= lt_l);
      if (kidx < khi_l && !in_sink && !in_ring) {
        kvx_cp8(sc + tid, sg + (size_t)kidx * 4);
      } else {
        sc[tid] = 0ull;
      }
    }
  };

  // Issue K and V cp.async concurrently (K into stg_k, V into stg_v)
  load_part(0);
  kvx_commit();
  load_part(1);
  kvx_commit();

  // Wait for K + plut initialization
  kvx_waitn<1>();
  __syncthreads();

  const size_t ntiles_cap = (size_t)(A.sc_cap_tokens / BN);
  const size_t tile_off   = ((size_t)kvh * ntiles_cap + (size_t)t_idx) * (size_t)(BN * D);
  uint8_t* const dst_k_tile = A.sc_k_fp8   + tile_off;
  uint8_t* const dst_v_tile = A.sc_v_fp8_t + tile_off;
  float*   const dst_k_sc   = A.sc_k_sc    + (size_t)kvh * (size_t)A.sc_cap_tokens + (size_t)k0;
  float*   const dst_v_sc   = A.sc_v_sc    + (size_t)kvh * (size_t)A.sc_cap_tokens + (size_t)k0;

  // 1. Unpack K -> global sc_k_fp8 (XOR-swizzled c16 ^ (key & 7), coalesced) + sc_k_sc
  {
    const bool hs = tile_has_sink(A.ksink);
    const bool hr = tile_has_ring();
    if (!hs && !hr) {
      #pragma unroll
      for (int idx = tid; idx < BN * 16; idx += NT) {
        const int key = idx >> 4;
        const int c16 = idx & 15;
        const int swz_c16 = c16 ^ (key & 7);
        uint4 out_u4;
        if (k0 + key < khi_l) {
          const uint64_t pk = s_scl_k[key];
          const uint32_t* const tab = plut + (((pk >> 15) & 1u) << 8);
          const unsigned rg_bf2 = R4_RG_BF2[(pk >> (16 + 6 * (c16 >> 1))) & 63ull];
          const uint2 raw8 = reinterpret_cast<const uint2*>(stg_k + (size_t)key * R4_PB)[c16];
          const uint32_t w0 = r4_bf16x4_to_e4m3x4(
              r4_hmul2(tab[ raw8.x        & 0xFFu], rg_bf2),
              r4_hmul2(tab[(raw8.x >>  8) & 0xFFu], rg_bf2));
          const uint32_t w1 = r4_bf16x4_to_e4m3x4(
              r4_hmul2(tab[(raw8.x >> 16) & 0xFFu], rg_bf2),
              r4_hmul2(tab[(raw8.x >> 24) & 0xFFu], rg_bf2));
          const uint32_t w2 = r4_bf16x4_to_e4m3x4(
              r4_hmul2(tab[ raw8.y        & 0xFFu], rg_bf2),
              r4_hmul2(tab[(raw8.y >>  8) & 0xFFu], rg_bf2));
          const uint32_t w3 = r4_bf16x4_to_e4m3x4(
              r4_hmul2(tab[(raw8.y >> 16) & 0xFFu], rg_bf2),
              r4_hmul2(tab[(raw8.y >> 24) & 0xFFu], rg_bf2));
          out_u4 = make_uint4(w0, w1, w2, w3);
        } else {
          out_u4 = make_uint4(0u, 0u, 0u, 0u);
        }
        *reinterpret_cast<uint4*>(dst_k_tile + (size_t)key * D + (swz_c16 << 4)) = out_u4;
      }
      if (tid < BN) {
        dst_k_sc[tid] = (k0 + tid < khi_l) ? r4_scale_base_fp8(s_scl_k[tid], 0.0625f) : 0.0f;
      }
    } else {
      for (int key = warp; key < BN; key += NW) {
        const int kidx = k0 + key;
        const int c16 = lane >> 1;
        const int swz_c16 = c16 ^ (key & 7);
        uint2* const dst_k = reinterpret_cast<uint2*>(
            dst_k_tile + (size_t)key * D + (swz_c16 << 4) + ((lane & 1) << 3));
        if (kidx >= khi_l) {
          if (lane == 0) dst_k_sc[key] = 0.0f;
          *dst_k = make_uint2(0u, 0u);
          continue;
        }
        const bool in_sink = (A.sink_n > 0 && A.ksink != nullptr && kidx < A.sink_n);
        const bool in_ring = (!in_sink && has_ring && kidx >= lt_l);
        if (in_sink || in_ring) {
          const uint16_t* src_row = in_sink
              ? (A.ksink + ((size_t)kvh * A.sink_cap + kidx) * D)
              : ((A.pf_kring != nullptr && kidx >= base_l)
                     ? (A.pf_kring + ((size_t)kvh * A.pf_cap + (kidx - base_l)) * D)
                     : (A.kring + ((size_t)kvh * A.ring_cap + (kidx % A.ring_cap)) * D));
          const uint4 u4 = __ldg(reinterpret_cast<const uint4*>(src_row + 8 * lane));
          float amax = fmaxf(fmaxf(fabsf(kvx_bf_lo(u4.x)), fabsf(kvx_bf_hi(u4.x))),
                             fmaxf(fabsf(kvx_bf_lo(u4.y)), fabsf(kvx_bf_hi(u4.y))));
          amax = fmaxf(amax, fmaxf(fmaxf(fabsf(kvx_bf_lo(u4.z)), fabsf(kvx_bf_hi(u4.z))),
                                   fmaxf(fabsf(kvx_bf_lo(u4.w)), fabsf(kvx_bf_hi(u4.w)))));
          #pragma unroll
          for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
          const float ksc = __fmul_rn(amax, 0.0625f / 448.0f);
          const float inv = (amax > 0.0f) ? __fdiv_rn(448.0f, amax) : 0.0f;
          if (lane == 0) dst_k_sc[key] = ksc;
          const uint16_t p0 = r4_f32x2_to_e4m3x2(__fmul_rn(kvx_bf_lo(u4.x), inv), __fmul_rn(kvx_bf_hi(u4.x), inv));
          const uint16_t p1 = r4_f32x2_to_e4m3x2(__fmul_rn(kvx_bf_lo(u4.y), inv), __fmul_rn(kvx_bf_hi(u4.y), inv));
          const uint16_t p2 = r4_f32x2_to_e4m3x2(__fmul_rn(kvx_bf_lo(u4.z), inv), __fmul_rn(kvx_bf_hi(u4.z), inv));
          const uint16_t p3 = r4_f32x2_to_e4m3x2(__fmul_rn(kvx_bf_lo(u4.w), inv), __fmul_rn(kvx_bf_hi(u4.w), inv));
          *dst_k = make_uint2((uint32_t)p0 | ((uint32_t)p1 << 16), (uint32_t)p2 | ((uint32_t)p3 << 16));
        } else {
          const uint64_t pk = s_scl_k[key];
          if (lane == 0) dst_k_sc[key] = r4_scale_base_fp8(pk, 0.0625f);
          const uint32_t* const tab = plut + (((pk >> 15) & 1u) << 8);
          const unsigned rg_bf2 = R4_RG_BF2[(pk >> (16 + 6 * (lane >> 2))) & 63ull];
          const uint32_t w32 = reinterpret_cast<const uint32_t*>(stg_k + (size_t)key * R4_PB)[lane];
          const uint32_t q0 = r4_bf16x4_to_e4m3x4(
              r4_hmul2(tab[ w32        & 0xFFu], rg_bf2),
              r4_hmul2(tab[(w32 >>  8) & 0xFFu], rg_bf2));
          const uint32_t q1 = r4_bf16x4_to_e4m3x4(
              r4_hmul2(tab[(w32 >> 16) & 0xFFu], rg_bf2),
              r4_hmul2(tab[(w32 >> 24) & 0xFFu], rg_bf2));
          *dst_k = make_uint2(q0, q1);
        }
      }
    }
  }

  // Wait for V cp.async + ensure all threads finished reading stg_k before reusing it as sV_T
  kvx_waitn<0>();
  __syncthreads();

  // 2. Unpack & transpose V -> SMEM sV_T (XOR-swizzled c4 ^ ((d >> 1) & 3)) + sc_v_sc
  {
    const bool hs = tile_has_sink(A.vsink);
    const bool hr = tile_has_ring();
    if (!hs && !hr) {
      for (int idx = tid; idx < (BN / 4) * R4_PB; idx += NT) {
        const int kq  = idx >> 7;
        const int c   = idx & 127;
        const int g   = c >> 4;
        const int kb  = kq << 2;
        auto dec1 = [&](int s) -> uint16_t {
          if (k0 + kb + s >= khi_l) return 0u;
          const uint64_t pk = s_scl_v[kb + s];
          const uint32_t* const tab = plut + (((pk >> 15) & 1u) << 8);
          const unsigned rg_bf2 = R4_RG_BF2[(pk >> (16 + 6 * g)) & 63ull];
          return r4_bf16x2_to_e4m3x2(r4_hmul2(tab[stg_v[(size_t)(kb + s) * R4_PB + c]], rg_bf2));
        };
        const uint32_t p01 = (uint32_t)dec1(0) | ((uint32_t)dec1(1) << 16);
        const uint32_t p23 = (uint32_t)dec1(2) | ((uint32_t)dec1(3) << 16);
        const uint32_t w_even = __byte_perm(p01, p23, 0x6420u);
        const uint32_t w_odd  = __byte_perm(p01, p23, 0x7531u);
        const int d0  = c << 1;
        const int c4  = kq >> 2;
        const int sub = kq & 3;
        const int swz0 = c4 ^ ((d0 >> 1) & 3);
        *reinterpret_cast<uint32_t*>(sV_T + (size_t)d0       * BN + (swz0 << 4) + (sub << 2)) = w_even;
        *reinterpret_cast<uint32_t*>(sV_T + (size_t)(d0 + 1) * BN + (swz0 << 4) + (sub << 2)) = w_odd;
      }
      if (tid < BN) {
        dst_v_sc[tid] = (k0 + tid < khi_l) ? r4_scale_base_fp8(s_scl_v[tid], 1.0f) : 0.0f;
      }
    } else {
      for (int key = warp; key < BN; key += NW) {
        const int kidx = k0 + key;
        const int c4   = key >> 4;
        const int ksub = key & 15;
        uint32_t q0 = 0u, q1 = 0u;
        if (kidx >= khi_l) {
          if (lane == 0) dst_v_sc[key] = 0.0f;
        } else {
          const bool in_sink = (A.sink_n > 0 && A.vsink != nullptr && kidx < A.sink_n);
          const bool in_ring = (!in_sink && has_ring && kidx >= lt_l);
          if (in_sink || in_ring) {
            const uint16_t* src_row = in_sink
                ? (A.vsink + ((size_t)kvh * A.sink_cap + kidx) * D)
                : ((A.pf_vring != nullptr && kidx >= base_l)
                       ? (A.pf_vring + ((size_t)kvh * A.pf_cap + (kidx - base_l)) * D)
                       : (A.vring + ((size_t)kvh * A.ring_cap + (kidx % A.ring_cap)) * D));
            const uint4 u4 = __ldg(reinterpret_cast<const uint4*>(src_row + 8 * lane));
            float amax = fmaxf(fmaxf(fabsf(kvx_bf_lo(u4.x)), fabsf(kvx_bf_hi(u4.x))),
                               fmaxf(fabsf(kvx_bf_lo(u4.y)), fabsf(kvx_bf_hi(u4.y))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(kvx_bf_lo(u4.z)), fabsf(kvx_bf_hi(u4.z))),
                                     fmaxf(fabsf(kvx_bf_lo(u4.w)), fabsf(kvx_bf_hi(u4.w)))));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            const float vsc = __fmul_rn(amax, 1.0f / 448.0f);
            const float inv = (amax > 0.0f) ? __fdiv_rn(448.0f, amax) : 0.0f;
            if (lane == 0) dst_v_sc[key] = vsc;
            const uint16_t p0 = r4_f32x2_to_e4m3x2(__fmul_rn(kvx_bf_lo(u4.x), inv), __fmul_rn(kvx_bf_hi(u4.x), inv));
            const uint16_t p1 = r4_f32x2_to_e4m3x2(__fmul_rn(kvx_bf_lo(u4.y), inv), __fmul_rn(kvx_bf_hi(u4.y), inv));
            const uint16_t p2 = r4_f32x2_to_e4m3x2(__fmul_rn(kvx_bf_lo(u4.z), inv), __fmul_rn(kvx_bf_hi(u4.z), inv));
            const uint16_t p3 = r4_f32x2_to_e4m3x2(__fmul_rn(kvx_bf_lo(u4.w), inv), __fmul_rn(kvx_bf_hi(u4.w), inv));
            q0 = (uint32_t)p0 | ((uint32_t)p1 << 16);
            q1 = (uint32_t)p2 | ((uint32_t)p3 << 16);
          } else {
            const uint64_t pk = s_scl_v[key];
            if (lane == 0) dst_v_sc[key] = r4_scale_base_fp8(pk, 1.0f);
            const uint32_t* const tab = plut + (((pk >> 15) & 1u) << 8);
            const unsigned rg_bf2 = R4_RG_BF2[(pk >> (16 + 6 * (lane >> 2))) & 63ull];
            const uint32_t w32 = reinterpret_cast<const uint32_t*>(stg_v + (size_t)key * R4_PB)[lane];
            q0 = r4_bf16x4_to_e4m3x4(
                r4_hmul2(tab[ w32        & 0xFFu], rg_bf2),
                r4_hmul2(tab[(w32 >>  8) & 0xFFu], rg_bf2));
            q1 = r4_bf16x4_to_e4m3x4(
                r4_hmul2(tab[(w32 >> 16) & 0xFFu], rg_bf2),
                r4_hmul2(tab[(w32 >> 24) & 0xFFu], rg_bf2));
          }
        }
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int d0   = 8 * lane + e;
          const int swz0 = c4 ^ ((d0 >> 1) & 3);
          sV_T[(size_t)d0 * BN + (swz0 << 4) + ksub] = (uint8_t)((q0 >> (8 * e)) & 0xFFu);
          const int d1   = 8 * lane + 4 + e;
          const int swz1 = c4 ^ ((d1 >> 1) & 3);
          sV_T[(size_t)d1 * BN + (swz1 << 4) + ksub] = (uint8_t)((q1 >> (8 * e)) & 0xFFu);
        }
      }
    }
  }

  // 3. Flush SMEM sV_T -> global sc_v_fp8_t via 100% coalesced 16-byte uint4 stores
  __syncthreads();
  #pragma unroll
  for (int idx = tid; idx < (D * BN) / 16; idx += NT) {
    reinterpret_cast<uint4*>(dst_v_tile)[idx] = reinterpret_cast<const uint4*>(sV_T)[idx];
  }
}

// ============================================================================
// 2-Pass Fused Epilogue for BM=128 (BQ=21 -> 126 active rows, 8 warps = 256 thr)
// Reuses `sm_dyn` (98,304 B) as `float s_out[64][256]` (65,536 B).
// Bit-exact match to `r4_fa2_fused_epilogue` / `q35_combine_kernel`!
// ============================================================================
__device__ __forceinline__ void r4_fa3_fused_epilogue(
    const Q35PfFa2Args& A,
    float* s_out, // [64][256] in SMEM (reuses sm_dyn after KV loop)
    const float o[32][4],
    float l0, float l1) {
  constexpr int G = Q35_NH / Q35_KVH; // 6
  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gi   = lane >> 2;
  const int tig  = lane & 3;
  const int t0   = ((int)gridDim.x - 1 - (int)blockIdx.x) * R4_FA3_BQ;
  const int kvh  = (int)blockIdx.z;
  const int row0 = 16 * warp + gi;
  const int row1 = row0 + 8;
  const int tk0  = t0 + row0 / G;
  const int tk1  = t0 + row1 / G;
  const bool v0  = (row0 < R4_FA3_BQ * G) && (tk0 < A.M);
  const bool v1  = (row1 < R4_FA3_BQ * G) && (tk1 < A.M);

  #pragma unroll 1
  for (int pass = 0; pass < 2; ++pass) {
    __syncthreads();
    if ((warp >> 2) == pass) {
      if (v0) {
        float* const dst = s_out + (size_t)(row0 - 64 * pass) * R4_D + 2 * tig;
        #pragma unroll
        for (int n = 0; n < 32; ++n) {
          dst[8 * n + 0] = __fdiv_rn(o[n][0], l0);
          dst[8 * n + 1] = __fdiv_rn(o[n][1], l0);
        }
      }
      if (v1) {
        float* const dst = s_out + (size_t)(row1 - 64 * pass) * R4_D + 2 * tig;
        #pragma unroll
        for (int n = 0; n < 32; ++n) {
          dst[8 * n + 0] = __fdiv_rn(o[n][2], l1);
          dst[8 * n + 1] = __fdiv_rn(o[n][3], l1);
        }
      }
    }
    __syncthreads();

    #pragma unroll 1
    for (int pi = warp; pi < 32; pi += R4_FA3_NW) {
      const int r_global = 64 * pass + 2 * pi;
      if (r_global >= R4_FA3_BQ * G) continue;
      const int tk = t0 + r_global / G;
      if (tk >= A.M) continue;
      const int pair_i = (r_global % G) >> 1; // 0..2
      const int head0  = kvh * G + 2 * pair_i;
      const int head1  = head0 + 1;
      const int blk    = kvh * 3 + pair_i;    // 0..11

      float x[16];
      const float* const p0 = s_out + (size_t)(2 * pi)     * R4_D;
      const float* const p1 = s_out + (size_t)(2 * pi + 1) * R4_D;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        x[j]     = p0[lane + 32 * j];
        x[8 + j] = p1[lane + 32 * j];
      }

      // 1. In-warp 256-pt WHT on head0 (`x[0..7]`) & head1 (`x[8..15]`)
      #pragma unroll
      for (int st = 1; st < 32; st <<= 1) {
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
          const float other = __shfl_xor_sync(0xffffffffu, x[j], st);
          x[j] = (lane & st) ? __fadd_rn(other, -x[j]) : __fadd_rn(x[j], other);
        }
      }
      #pragma unroll
      for (int hb = 1; hb < 8; hb <<= 1) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          if (!(j & hb)) {
            const float a0 = x[j], b0 = x[j | hb];
            x[j]      = __fadd_rn(a0, b0);
            x[j | hb] = __fadd_rn(a0, -b0);
            const float a1 = x[8 + j], b1 = x[8 + (j | hb)];
            x[8 + j]      = __fadd_rn(a1, b1);
            x[8 + (j | hb)] = __fadd_rn(a1, -b1);
          }
        }
      }

      // 2. Restore wo_gain + mu_v_raw, gate16 sigmoid, multiply sg_in
      const int nh = (A.tp == 2) ? (Q35_NH / 2) : Q35_NH;
      const float* const wo_p    = A.d_wo_gain  + (size_t)kvh * R4_D;
      const float* const mv_p    = A.d_mu_v_raw + (size_t)kvh * R4_D;
      const int8_t* const si_p   = A.sg_in      + (size_t)blk * 512;
      const uint16_t* const g0_p = A.gate16 + ((size_t)tk * nh + head0) * R4_D;
      const uint16_t* const g1_p = A.gate16 + ((size_t)tk * nh + head1) * R4_D;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int d = lane + 32 * j;
        const float wo = __ldg(wo_p + d);
        const float mv = __ldg(mv_p + d);
        float y0 = r4_fa2_rbf(__fadd_rn(__fmul_rn(__fmul_rn(x[j], 0.0625f), wo), mv));
        const float sg0 = r4_fa2_rbf(r4_fa2_sigmoid(r4_fa2_bf2f(__ldg(g0_p + d))));
        y0 = r4_fa2_rbf(__fmul_rn(y0, sg0));
        x[j] = __fmul_rn(y0, (float)__ldg(si_p + d));

        float y1 = r4_fa2_rbf(__fadd_rn(__fmul_rn(__fmul_rn(x[8 + j], 0.0625f), wo), mv));
        const float sg1 = r4_fa2_rbf(r4_fa2_sigmoid(r4_fa2_bf2f(__ldg(g1_p + d))));
        y1 = r4_fa2_rbf(__fmul_rn(y1, sg1));
        x[8 + j] = __fmul_rn(y1, (float)__ldg(si_p + 256 + d));
      }

      // 3. In-warp 512-pt WHT + round_f16 + INT8 group-512 quantization
      #pragma unroll
      for (int st = 1; st < 32; st <<= 1) {
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
          const float q = __shfl_xor_sync(0xffffffffu, x[j], st);
          x[j] = (lane & st) ? (q - x[j]) : (x[j] + q);
        }
      }
      #pragma unroll
      for (int hb = 1; hb < 16; hb <<= 1) {
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
          if (!(j & hb)) {
            const float a = x[j], b = x[j | hb];
            x[j]      = a + b;
            x[j | hb] = a - b;
          }
        }
      }
      unsigned mx = 0u;
      #pragma unroll
      for (int j = 0; j < 16; ++j) {
        x[j] = r4_fa2_round_f16(__fmul_rn(x[j], R4_FA2_K512));
        mx = max(mx, __float_as_uint(fabsf(x[j])));
      }
      #pragma unroll
      for (int o2 = 16; o2; o2 >>= 1) mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, o2));
      const float al = __fdiv_rn(__uint_as_float(mx), 127.f);
      if (lane == 0) A.alpha[(size_t)tk * (nh * R4_D / 512) + blk] = al;
      int8_t* const qx_dst = A.qx + (size_t)tk * (nh * R4_D) + blk * 512;
      #pragma unroll
      for (int j = 0; j < 16; ++j) {
        const float r = (al > 0.f) ? __fdiv_rn(x[j], al) : 0.f;
        int q = __float2int_rn(r);
        q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
        qx_dst[lane + 32 * j] = (int8_t)q;
      }
    }
  }
}

// ============================================================================
// Kernel 4: BM=128 (BQ=21) Register-P Double-Buffered Pure-FP8 FA2 (`use_fa3=1`)
//   - 8 warps (256 thr): 1 warp = 16 Q-rows x ALL 64 keys x ALL 256 dims
//   - ZERO part split, ZERO sP in SMEM, ZERO cross-warp reductions, 1 sync/tile!
//   - Reads pre-unpacked XOR-swizzled FP8 scratch (`sc_k_fp8`, `sc_v_fp8_t`)
// ============================================================================
__global__ void __launch_bounds__(R4_FA3_NT, 1)
q35_fa2_fp8_fast_kernel(const __grid_constant__ Q35PfFa2Args A) {
  constexpr int BN = R4_FA2_BN8; // 64
  constexpr int BM = R4_FA3_BM;  // 128
  constexpr int D  = R4_D;       // 256
  constexpr int G  = Q35_NH / Q35_KVH; // 6

  static_assert(r4_fa3_fp8_smem() + 1552 <= 101376, "FA3 FP8 SMEM exceeds sm_120 99 KB limit");

  extern __shared__ __align__(16) uint8_t sm_dyn[];
  __shared__ float sQ_scale[BM];
  __shared__ __align__(16) float s_ksc[2][BN];
  __shared__ __align__(16) float s_vsc[2][BN];
  __shared__ int   s_meta[4]; // [0]=base, [1]=t0, [2]=ntiles, [3]=kvh

  uint8_t* const sQ   = sm_dyn;                // 32,768 B
  uint8_t* const sK   = sQ + BM * D;           // 32,768 B (2 x 16,384 B)
  uint8_t* const sV_T = sK + 2 * BN * D;       // 32,768 B (2 x 16,384 B)

  const int tid  = threadIdx.x;
  const int warp = tid >> 5; // 0..7
  const int lane = tid & 31; // 0..31

  // Reverse Q-block schedule so longest causal rows launch on wave 1
  const int q_blk = (int)gridDim.x - 1 - (int)blockIdx.x;
  const int t0    = q_blk * R4_FA3_BQ;
  const int kvh   = (int)blockIdx.z;

  pdl_wait(); pdl_trigger();
  const int base   = *A.d_pos;
  const int tk_max = min(t0 + R4_FA3_BQ - 1, A.M - 1);
  const int khi_v  = base + tk_max + 1;
  const int ntiles = (khi_v + BN - 1) / BN;
  if (tid == 0) {
    s_meta[0] = base;
    s_meta[1] = t0;
    s_meta[2] = ntiles;
    s_meta[3] = kvh;
  }

  auto load_kv = [&](int slot, int t_idx) {
    const size_t ntiles_cap = (size_t)(A.sc_cap_tokens / BN);
    const size_t tile_off   = ((size_t)kvh * ntiles_cap + (size_t)t_idx) * (size_t)(BN * D);
    const size_t sc_off     = (size_t)kvh * (size_t)A.sc_cap_tokens + (size_t)t_idx * BN;
    uint8_t*       const sK_dst = sK   + (size_t)slot * (size_t)(BN * D);
    uint8_t*       const sV_dst = sV_T + (size_t)slot * (size_t)(D * BN);
    const uint8_t* const src_k  = A.sc_k_fp8   + tile_off;
    const uint8_t* const src_v  = A.sc_v_fp8_t + tile_off;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int idx = tid + i * R4_FA3_NT;
      kvx_cp16(sK_dst + (size_t)idx * 16, src_k + (size_t)idx * 16);
      kvx_cp16(sV_dst + (size_t)idx * 16, src_v + (size_t)idx * 16);
    }
    if (tid < 16) {
      kvx_cp16(s_ksc[slot] + tid * 4, A.sc_k_sc + sc_off + tid * 4);
    } else if (tid < 32) {
      const int j = tid - 16;
      kvx_cp16(s_vsc[slot] + j * 4, A.sc_v_sc + sc_off + j * 4);
    }
  };

  // Overlap tile-0 KV cp.async with Q load & E4M3 quantization
  if (ntiles > 0) {
    load_kv(0, 0);
    kvx_commit();
  }

  // 1. Load & quantize all 128 Q-rows ONCE into sQ[128][256] (rows 126..127 zeroed)
  const int nh = (A.tp == 2) ? (Q35_NH / 2) : Q35_NH;
  for (int r = warp; r < BM; r += R4_FA3_NW) {
    const int tk = t0 + r / G;
    const int hd = kvh * G + (r % G);
    uint4 q_u4 = make_uint4(0u, 0u, 0u, 0u);
    float amax = 0.0f;
    if (r < R4_FA3_BQ * G && tk < A.M) {
      q_u4 = __ldg(reinterpret_cast<const uint4*>(
          A.q16 + ((size_t)tk * nh + hd) * D + 8 * lane));
      amax = fmaxf(fmaxf(fabsf(kvx_bf_lo(q_u4.x)), fabsf(kvx_bf_hi(q_u4.x))),
                   fmaxf(fabsf(kvx_bf_lo(q_u4.y)), fabsf(kvx_bf_hi(q_u4.y))));
      amax = fmaxf(amax, fmaxf(fmaxf(fabsf(kvx_bf_lo(q_u4.z)), fabsf(kvx_bf_hi(q_u4.z))),
                               fmaxf(fabsf(kvx_bf_lo(q_u4.w)), fabsf(kvx_bf_hi(q_u4.w)))));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    const float qsc = __fmul_rn(amax, 1.0f / 448.0f);
    const float inv = (amax > 0.0f) ? __fdiv_rn(448.0f, amax) : 0.0f;
    if (lane == 0) sQ_scale[r] = qsc;

    const uint16_t p0 = r4_f32x2_to_e4m3x2(__fmul_rn(kvx_bf_lo(q_u4.x), inv), __fmul_rn(kvx_bf_hi(q_u4.x), inv));
    const uint16_t p1 = r4_f32x2_to_e4m3x2(__fmul_rn(kvx_bf_lo(q_u4.y), inv), __fmul_rn(kvx_bf_hi(q_u4.y), inv));
    const uint16_t p2 = r4_f32x2_to_e4m3x2(__fmul_rn(kvx_bf_lo(q_u4.z), inv), __fmul_rn(kvx_bf_hi(q_u4.z), inv));
    const uint16_t p3 = r4_f32x2_to_e4m3x2(__fmul_rn(kvx_bf_lo(q_u4.w), inv), __fmul_rn(kvx_bf_hi(q_u4.w), inv));
    const uint2 packed8 = make_uint2((uint32_t)p0 | ((uint32_t)p1 << 16),
                                     (uint32_t)p2 | ((uint32_t)p3 << 16));
    const int c16     = lane >> 1;
    const int swz_c16 = c16 ^ (r & 7);
    *reinterpret_cast<uint2*>(sQ + (size_t)r * D + (swz_c16 << 4) + ((lane & 1) << 3)) = packed8;
  }

  float o[32][4];
  #pragma unroll
  for (int n = 0; n < 32; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;
  float m0 = -1e30f, m1 = -1e30f, l0 = 0.0f, l1 = 0.0f;

  // 2. Main Double-Buffered KV Loop: 64 keys/iter, 1 __syncthreads()/iter, Register-P!
  for (int t = 0; t < ntiles; ++t) {
    const int cur = t & 1;
    const int nxt = cur ^ 1;
    kvx_waitn<0>();
    __syncthreads();
    if (t + 1 < ntiles) {
      load_kv(nxt, t + 1);
      kvx_commit();
    }

    const uint8_t* const sK_cur   = sK   + (size_t)cur * (size_t)(BN * D);
    const uint8_t* const sV_T_cur = sV_T + (size_t)cur * (size_t)(D * BN);

    // 2a. QK^T: 16 Q-rows x 64 keys (qa loaded once per kp, reused across all 8 m16n8 tiles)
    float s[8][4];
    #pragma unroll
    for (int w = 0; w < 8; ++w) s[w][0] = s[w][1] = s[w][2] = s[w][3] = 0.0f;

    #pragma unroll 1
    for (int kp = 0; kp < 8; ++kp) {
      unsigned qa[4];
      {
        const int r   = 16 * warp + (lane & 15);
        const int c16 = 2 * kp + (lane >> 4);
        kvx_ldm4(qa, sQ + (size_t)r * D + ((c16 ^ (r & 7)) << 4));
      }
      #pragma unroll
      for (int h2 = 0; h2 < 4; ++h2) {
        unsigned kb[4];
        const int r   = 16 * h2 + (lane & 7) + 8 * (lane >> 4);
        const int c16 = 2 * kp + ((lane >> 3) & 1);
        kvx_ldm4(kb, sK_cur + (size_t)r * D + ((c16 ^ (r & 7)) << 4));
        r4_mma_e4m3(s[2 * h2 + 0], qa, kb[0], kb[1]);
        r4_mma_e4m3(s[2 * h2 + 1], qa, kb[2], kb[3]);
      }
    }

    // 2b. Causal Mask + Row Max across ALL 64 keys (pure in-warp, zero SMEM!)
    const int gi     = lane >> 2;
    const int tig    = lane & 3;
    const int k0     = t * BN;
    const int base_l = s_meta[0];
    const int t0_l   = s_meta[1];
    const int row0   = 16 * warp + gi;
    const int row1   = row0 + 8;
    const int tk0    = t0_l + row0 / G;
    const int tk1    = t0_l + row1 / G;
    const int qend0  = (row0 < R4_FA3_BQ * G && tk0 < A.M) ? (base_l + tk0 + 1) : 0;
    const int qend1  = (row1 < R4_FA3_BQ * G && tk1 < A.M) ? (base_l + tk1 + 1) : 0;
    const float qsc0 = sQ_scale[row0];
    const float qsc1 = sQ_scale[row1];
    float mx0 = -1e30f, mx1 = -1e30f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
      const int kk0 = 8 * w + 2 * tig;
      const int kk1 = kk0 + 1;
      const float ks0 = s_ksc[cur][kk0];
      const float ks1 = s_ksc[cur][kk1];
      s[w][0] = (k0 + kk0 < qend0) ? __fmul_rn(s[w][0], __fmul_rn(qsc0, ks0)) : -__int_as_float(0x7f800000u);
      s[w][1] = (k0 + kk1 < qend0) ? __fmul_rn(s[w][1], __fmul_rn(qsc0, ks1)) : -__int_as_float(0x7f800000u);
      s[w][2] = (k0 + kk0 < qend1) ? __fmul_rn(s[w][2], __fmul_rn(qsc1, ks0)) : -__int_as_float(0x7f800000u);
      s[w][3] = (k0 + kk1 < qend1) ? __fmul_rn(s[w][3], __fmul_rn(qsc1, ks1)) : -__int_as_float(0x7f800000u);
      mx0 = fmaxf(mx0, fmaxf(s[w][0], s[w][1]));
      mx1 = fmaxf(mx1, fmaxf(s[w][2], s[w][3]));
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));

    // 2c. Online Softmax Update + Rescale o[32][4]
    const float x0 = fmaxf(m0, mx0);
    const float x1 = fmaxf(m1, mx1);
    const float c0 = exp2f((m0 - x0) * R4_LOG2E);
    const float c1 = exp2f((m1 - x1) * R4_LOG2E);
    m0 = x0;
    m1 = x1;
    const float y0 = x0 * R4_LOG2E;
    const float y1 = x1 * R4_LOG2E;

    l0 = __fmul_rn(l0, c0);
    l1 = __fmul_rn(l1, c1);
    if (__any_sync(0xffffffffu, c0 != 1.0f || c1 != 1.0f)) {
      #pragma unroll
      for (int n = 0; n < 32; ++n) {
        o[n][0] = __fmul_rn(o[n][0], c0);
        o[n][1] = __fmul_rn(o[n][1], c0);
        o[n][2] = __fmul_rn(o[n][2], c1);
        o[n][3] = __fmul_rn(o[n][3], c1);
      }
    }

    // 2d. Per-32-Key-Half P*vsc Quantization + Convergent Register-P Shuffle -> pa0[4], pa1[4]
    const int base4 = lane & ~3;
    const int src_a = base4 + ((tig & 1) << 1);
    const uint32_t perm_sel = (tig < 2) ? 0x5410u : 0x7632u;
    auto pack4 = [&](uint16_t v_even_w, uint16_t v_odd_w) -> uint32_t {
      const uint32_t pair   = (uint32_t)v_even_w | ((uint32_t)v_odd_w << 16);
      const uint32_t pa_raw = __shfl_sync(0xffffffffu, pair, src_a);
      const uint32_t pb_raw = __shfl_sync(0xffffffffu, pair, src_a + 1);
      return __byte_perm(pa_raw, pb_raw, perm_sel);
    };

    float r0s = 0.0f, r1s = 0.0f;
    unsigned pa0[4], pa1[4];
    float ps0_h0, ps1_h0, ps0_h1, ps1_h1;

    // Half 0 (keys 0..31 -> pa0)
    {
      float pm0 = 0.0f, pm1 = 0.0f;
      #pragma unroll
      for (int w = 0; w < 4; ++w) {
        const float p0 = exp2f(s[w][0] * R4_LOG2E - y0);
        const float p1 = exp2f(s[w][1] * R4_LOG2E - y0);
        const float p2 = exp2f(s[w][2] * R4_LOG2E - y1);
        const float p3 = exp2f(s[w][3] * R4_LOG2E - y1);
        r0s += (p0 + p1);
        r1s += (p2 + p3);
        const int kk0 = 8 * w + 2 * tig;
        const float va = s_vsc[cur][kk0];
        const float vb = s_vsc[cur][kk0 + 1];
        s[w][0] = __fmul_rn(p0, va);
        s[w][1] = __fmul_rn(p1, vb);
        s[w][2] = __fmul_rn(p2, va);
        s[w][3] = __fmul_rn(p3, vb);
        pm0 = fmaxf(pm0, fmaxf(s[w][0], s[w][1]));
        pm1 = fmaxf(pm1, fmaxf(s[w][2], s[w][3]));
      }
      pm0 = fmaxf(pm0, __shfl_xor_sync(0xffffffffu, pm0, 1));
      pm0 = fmaxf(pm0, __shfl_xor_sync(0xffffffffu, pm0, 2));
      pm1 = fmaxf(pm1, __shfl_xor_sync(0xffffffffu, pm1, 1));
      pm1 = fmaxf(pm1, __shfl_xor_sync(0xffffffffu, pm1, 2));
      ps0_h0 = __fmul_rn(pm0, 1.0f / 448.0f);
      ps1_h0 = __fmul_rn(pm1, 1.0f / 448.0f);
      const float pinv0 = (pm0 > 0.0f) ? __fdiv_rn(448.0f, pm0) : 0.0f;
      const float pinv1 = (pm1 > 0.0f) ? __fdiv_rn(448.0f, pm1) : 0.0f;

      uint16_t p_lo[4], p_hi[4];
      #pragma unroll
      for (int w = 0; w < 4; ++w) {
        p_lo[w] = r4_f32x2_to_e4m3x2(__fmul_rn(s[w][0], pinv0), __fmul_rn(s[w][1], pinv0));
        p_hi[w] = r4_f32x2_to_e4m3x2(__fmul_rn(s[w][2], pinv1), __fmul_rn(s[w][3], pinv1));
      }
      pa0[0] = pack4(p_lo[0], p_lo[1]);
      pa0[1] = pack4(p_hi[0], p_hi[1]);
      pa0[2] = pack4(p_lo[2], p_lo[3]);
      pa0[3] = pack4(p_hi[2], p_hi[3]);
    }

    // Half 1 (keys 32..63 -> pa1)
    {
      float pm0 = 0.0f, pm1 = 0.0f;
      #pragma unroll
      for (int w = 4; w < 8; ++w) {
        const float p0 = exp2f(s[w][0] * R4_LOG2E - y0);
        const float p1 = exp2f(s[w][1] * R4_LOG2E - y0);
        const float p2 = exp2f(s[w][2] * R4_LOG2E - y1);
        const float p3 = exp2f(s[w][3] * R4_LOG2E - y1);
        r0s += (p0 + p1);
        r1s += (p2 + p3);
        const int kk0 = 8 * w + 2 * tig;
        const float va = s_vsc[cur][kk0];
        const float vb = s_vsc[cur][kk0 + 1];
        s[w][0] = __fmul_rn(p0, va);
        s[w][1] = __fmul_rn(p1, vb);
        s[w][2] = __fmul_rn(p2, va);
        s[w][3] = __fmul_rn(p3, vb);
        pm0 = fmaxf(pm0, fmaxf(s[w][0], s[w][1]));
        pm1 = fmaxf(pm1, fmaxf(s[w][2], s[w][3]));
      }
      pm0 = fmaxf(pm0, __shfl_xor_sync(0xffffffffu, pm0, 1));
      pm0 = fmaxf(pm0, __shfl_xor_sync(0xffffffffu, pm0, 2));
      pm1 = fmaxf(pm1, __shfl_xor_sync(0xffffffffu, pm1, 1));
      pm1 = fmaxf(pm1, __shfl_xor_sync(0xffffffffu, pm1, 2));
      ps0_h1 = __fmul_rn(pm0, 1.0f / 448.0f);
      ps1_h1 = __fmul_rn(pm1, 1.0f / 448.0f);
      const float pinv0 = (pm0 > 0.0f) ? __fdiv_rn(448.0f, pm0) : 0.0f;
      const float pinv1 = (pm1 > 0.0f) ? __fdiv_rn(448.0f, pm1) : 0.0f;

      uint16_t p_lo[4], p_hi[4];
      #pragma unroll
      for (int w = 0; w < 4; ++w) {
        p_lo[w] = r4_f32x2_to_e4m3x2(__fmul_rn(s[w + 4][0], pinv0), __fmul_rn(s[w + 4][1], pinv0));
        p_hi[w] = r4_f32x2_to_e4m3x2(__fmul_rn(s[w + 4][2], pinv1), __fmul_rn(s[w + 4][3], pinv1));
      }
      pa1[0] = pack4(p_lo[0], p_lo[1]);
      pa1[1] = pack4(p_hi[0], p_hi[1]);
      pa1[2] = pack4(p_lo[2], p_lo[3]);
      pa1[3] = pack4(p_hi[2], p_hi[3]);
    }

    r0s += __shfl_xor_sync(0xffffffffu, r0s, 1);
    r0s += __shfl_xor_sync(0xffffffffu, r0s, 2);
    r1s += __shfl_xor_sync(0xffffffffu, r1s, 1);
    r1s += __shfl_xor_sync(0xffffffffu, r1s, 2);
    l0 = __fadd_rn(l0, r0s);
    l1 = __fadd_rn(l1, r1s);

    // 2e. PV: 16 blocks x 16 dims = 256 dims, Register-P pa0/pa1, zero sP reads!
    #pragma unroll
    for (int blk = 0; blk < 16; ++blk) {
      const int vr   = 16 * blk + (lane & 7) + 8 * (lane >> 4);
      const int swz0 = (0 + ((lane >> 3) & 1)) ^ ((vr >> 1) & 3);
      unsigned vb[4];
      kvx_ldm4(vb, sV_T_cur + (size_t)vr * BN + (swz0 << 4));
      r4_mma_e4m3_scaled_acc(o[2 * blk + 0], pa0, vb[0], vb[1], ps0_h0, ps1_h0);
      r4_mma_e4m3_scaled_acc(o[2 * blk + 1], pa0, vb[2], vb[3], ps0_h0, ps1_h0);
      const int swz1 = (2 + ((lane >> 3) & 1)) ^ ((vr >> 1) & 3);
      kvx_ldm4(vb, sV_T_cur + (size_t)vr * BN + (swz1 << 4));
      r4_mma_e4m3_scaled_acc(o[2 * blk + 0], pa1, vb[0], vb[1], ps0_h1, ps1_h1);
      r4_mma_e4m3_scaled_acc(o[2 * blk + 1], pa1, vb[2], vb[3], ps0_h1, ps1_h1);
      if (blk < 15) __syncwarp();
    }
  }

  // 3. 2-Pass Fused Epilogue (reuses sm_dyn as float[64][256])
  r4_fa3_fused_epilogue(A, reinterpret_cast<float*>(sm_dyn), o, l0, l1);
}

static void init_q35_atx_rotg4_fa2_attrs() {
  const int dev = q35_cur_dev();
  cudaDeviceProp dp{};
  bool sm89_ok = false;
  if (cudaGetDeviceProperties(&dp, dev) == cudaSuccess) {
    sm89_ok = (dp.major * 10 + dp.minor) >= 89;
  }
  constexpr int sm_fp8  = (int)r4_fa2_fp8_smem();
  constexpr int sm_bf16 = (int)r4_fa2_bf16_smem();
  constexpr int sm_unp  = (int)r4_unpack_fp8_smem();
  constexpr int sm_fa3  = (int)r4_fa3_fp8_smem();
  if (sm89_ok &&
      cudaFuncSetAttribute((const void*)q35_fa2_rotg4_fp8_kernel,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, sm_fp8) == cudaSuccess) {
    int occ = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, q35_fa2_rotg4_fp8_kernel, R4_FA2_NT, sm_fp8) == cudaSuccess && occ >= 1) {
      g_fa2_fp8_ready[dev] = 1;
    } else {
      g_fa2_fp8_ready[dev] = 0;
    }
  } else {
    g_fa2_fp8_ready[dev] = 0;
  }
  if (cudaFuncSetAttribute((const void*)q35_fa2_rotg4_bf16_kernel,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, sm_bf16) == cudaSuccess) {
    int occ = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, q35_fa2_rotg4_bf16_kernel, R4_FA2_NT, sm_bf16) == cudaSuccess && occ >= 1) {
      g_fa2_bf16_ready[dev] = 1;
    } else {
      g_fa2_bf16_ready[dev] = 0;
    }
  } else {
    g_fa2_bf16_ready[dev] = 0;
  }
  if (sm89_ok &&
      cudaFuncSetAttribute((const void*)q35_rotg4_unpack_fp8_kernel,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, sm_unp) == cudaSuccess &&
      cudaFuncSetAttribute((const void*)q35_fa2_fp8_fast_kernel,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, sm_fa3) == cudaSuccess) {
    int occ_u = 0, occ_f = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_u, q35_rotg4_unpack_fp8_kernel, R4_FA3_UNPACK_NT, sm_unp) == cudaSuccess && occ_u >= 1 &&
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_f, q35_fa2_fp8_fast_kernel, R4_FA3_NT, sm_fa3) == cudaSuccess && occ_f >= 1) {
      g_fa3_fp8_ready[dev] = 1;
    } else {
      g_fa3_fp8_ready[dev] = 0;
    }
  } else {
    g_fa3_fp8_ready[dev] = 0;
  }
}

} // anonymous namespace

static bool launch_q35_pf_fa2_rotg4_volta(const Q35PfFa2Args& A, cudaStream_t st);

bool launch_q35_pf_fa2_rotg4(const Q35PfFa2Args& A, cudaStream_t st) {
  if (A.M < 128 || !A.q16 || !A.gate16 || !A.kp || !A.vp || !A.kps_bf16 || !A.vps_bf16 ||
      !A.d_wo_gain || !A.d_mu_v_raw || !A.sg_in || !A.qx || !A.alpha || !A.d_pos) {
    return false;
  }
  if (gpu_volta_path()) {
    return launch_q35_pf_fa2_rotg4_volta(A, st);
  }
  const int dev = q35_cur_dev();
  if (g_fa2_fp8_ready[dev] < 0 || g_fa2_bf16_ready[dev] < 0 || g_fa3_fp8_ready[dev] < 0) {
    init_q35_atx_rotg4_fa2_attrs();
  }
  const int kvh_n = (A.tp == 2) ? (Q35_KVH / 2) : Q35_KVH;
  if (A.use_fp8 && A.use_fa3 && g_fa3_fp8_ready[dev] == 1 &&
      A.sc_k_fp8 && A.sc_v_fp8_t && A.sc_k_sc && A.sc_v_sc &&
      A.sc_base_host >= 0 && (A.sc_cap_tokens & (R4_FA2_BN8 - 1)) == 0 &&
      A.sc_cap_tokens >= A.sc_base_host + A.M) {
    const int khi          = A.sc_base_host + A.M;
    const int ntiles_total = (khi + R4_FA2_BN8 - 1) / R4_FA2_BN8;
    const int t_start      = (A.sc_t_start < 0) ? 0 : ((A.sc_t_start > ntiles_total) ? ntiles_total : A.sc_t_start);
    const int n_unpack     = ntiles_total - t_start;
    if (n_unpack > 0) {
      Q35PfFa2Args Au = A;
      Au.sc_t_start = t_start;
      launch_k(q35_rotg4_unpack_fp8_kernel, dim3(n_unpack, kvh_n), dim3(R4_FA3_UNPACK_NT),
               r4_unpack_fp8_smem(), st, Au);
    }
    const dim3 grid_fa3((A.M + R4_FA3_BQ - 1) / R4_FA3_BQ, 1, kvh_n);
    launch_k(q35_fa2_fp8_fast_kernel, grid_fa3, dim3(R4_FA3_NT), r4_fa3_fp8_smem(), st, A);
    return true;
  }
  const dim3 grid((A.M + R4_FA2_BQ - 1) / R4_FA2_BQ, 1, kvh_n);
  if (A.use_fp8 && g_fa2_fp8_ready[dev] == 1) {
    launch_k(q35_fa2_rotg4_fp8_kernel, grid, dim3(R4_FA2_NT), r4_fa2_fp8_smem(), st, A);
    return true;
  }
  if (g_fa2_bf16_ready[dev] == 1) {
    launch_k(q35_fa2_rotg4_bf16_kernel, grid, dim3(R4_FA2_NT), r4_fa2_bf16_smem(), st, A);
    return true;
  }
  return false;
}

#endif // KVX_ROTG4 && !YSKN_ROTG4_MS_TU
