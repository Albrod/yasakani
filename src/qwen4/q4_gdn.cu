// SPDX-License-Identifier: Apache-2.0
// YASAKANI Qwen4-35B-A3B v5-PDL Gated DeltaNet (GDN) Kernels (128B-Coalesced S + Full Blackwell PDL)
#include "q4_kernels.cuh"
#include "q4_quant_dev.cuh"
#include "q4_gdn_chunk64.cuh"
#include <cmath>
#include <stdexcept>

namespace yskn_q4 {
namespace {

// Step 1: Fused Conv1d(k=4, 8192ch) + SiLU + L2-norm Q/K + beta/g with Pre-Wait State/Weight Prefetch!
template <bool UsePDL, bool WriteState = true>
__global__ void __launch_bounds__(128, 8) k_gdn_conv_l2_ab_pdl(
    const float* qkvz,  // [T, 12288] (mutable! MUST NOT be __restrict__ -> avoids LDG.E.CONSTANT on Blackwell PDL)
    const float* ab,    // [T, 64]
    const float* __restrict__ cw,    // [8192, 4]
    float* __restrict__ state,       // [8192, 3]
    const float* __restrict__ A_log, const float* __restrict__ dt_bias,
    float* __restrict__ q_out, float* __restrict__ k_out, float* __restrict__ v_out,
    float* __restrict__ beta_out, float* __restrict__ g_out, int T) {
  __shared__ float sm[4];
  const int blk = blockIdx.x;
  const int d = threadIdx.x;  // 0..127

  if (blk == 64) {
    float a_exp = 0.0f, dtb = 0.0f;
    if (d < 32) {
      a_exp = -expf(__ldg(A_log + d));
      dtb = __ldg(dt_bias + d);
    }
    if constexpr (UsePDL) q4_pdl_wait();
    if (d < 32) {
      for (int t = 0; t < T; ++t) {
        const float a = q4_ldca_f32(ab + size_t(t) * 64 + d);
        const float b = q4_ldca_f32(ab + size_t(t) * 64 + 32 + d);
        beta_out[size_t(t) * 32 + d] = 1.0f / (1.0f + expf(-b));
        const float x = a + dtb;
        const float sp = (x > 20.0f) ? x : log1pf(expf(x));
        g_out[size_t(t) * 32 + d] = a_exp * sp;
      }
    }
    if constexpr (UsePDL) q4_pdl_trigger();
    return;
  }

  // Prefetch conv weights & conv_state BEFORE PDL wait!
  const int c = blk * 128 + d;
  const float w0 = __ldg(cw + c * 4 + 0);
  const float w1 = __ldg(cw + c * 4 + 1);
  const float w2 = __ldg(cw + c * 4 + 2);
  const float w3 = __ldg(cw + c * 4 + 3);
  float* sp = state + size_t(c) * 3;
  float s0 = UsePDL ? q4_ldcg_f32(sp + 0) : sp[0];
  float s1 = UsePDL ? q4_ldcg_f32(sp + 1) : sp[1];
  float s2 = UsePDL ? q4_ldcg_f32(sp + 2) : sp[2];

  if constexpr (UsePDL) q4_pdl_wait();

  if (blk < 32) {
    const bool is_q = (blk < 16);
    const int head = is_q ? blk : (blk - 16);
    const float qscale = is_q ? 0.08838834764831845f : 1.0f;
    float* dst_base = is_q ? q_out : k_out;
    for (int t = 0; t < T; ++t) {
      const float x = q4_ldca_f32(qkvz + size_t(t) * 12288 + c);
      const float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
      const float act = y / (1.0f + expf(-y));
      s0 = s1; s1 = s2; s2 = x;
      float ss = q4_warp_sum(act * act);
      if ((d & 31) == 0) sm[d >> 5] = ss;
      __syncthreads();
      const float inv = rsqrtf(sm[0] + sm[1] + sm[2] + sm[3] + 1e-6f) * qscale;
      dst_base[(size_t(t) * 16 + head) * 128 + d] = act * inv;
      if (T > 1) __syncthreads();
    }
  } else {
    const int head = blk - 32;
    for (int t = 0; t < T; ++t) {
      const float x = q4_ldca_f32(qkvz + size_t(t) * 12288 + c);
      const float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
      v_out[(size_t(t) * 32 + head) * 128 + d] = y / (1.0f + expf(-y));
      s0 = s1; s1 = s2; s2 = x;
    }
  }
  if constexpr (WriteState) {
    sp[0] = s0; sp[1] = s1; sp[2] = s2;
  }
  if constexpr (UsePDL) q4_pdl_trigger();
}

// Step 2: 128-CTA x 256-Thread 128B-Coalesced Recurrent Delta Rule Update!
//   - Streaming L1::no_allocate.L2::256B load & st.global.cs store on 60 MiB S -> zero L1 thrash!
//   - At T <= 8 read-only verify (`!WriteState`): preloads ALL T tokens into SMEM (9.2 KB) -> -8 barriers/L!
template <bool UsePDL, bool WriteState = true>
__global__ void __launch_bounds__(256, 2) k_gdn_state_reg128_pdl(
    const float* q, const float* k, const float* v,
    const float* beta, const float* g,
    float* __restrict__ S, float* __restrict__ core, int T) {
  __shared__ float s_k[128];
  __shared__ float s_q[128];
  __shared__ float s_v[32];
  __shared__ float s_kv[8][32];
  __shared__ float s_out[8][32];

  const int h = blockIdx.x;        // 0..31 (V head)
  const int kh = h >> 1;           // 0..15 (QK head)
  const int vc0 = blockIdx.y * 32; // 0, 32, 64, 96
  const int tid = threadIdx.x;     // 0..255
  const int rg = tid >> 5;         // 0..7 (8 K-row groups of 16)
  const int col = tid & 31;        // 0..31 (32 contiguous V-cols = full 128B cache line!)

  // Streaming load of 2.0 MB state S BEFORE PDL wait (L1::no_allocate + L2::256B prefetch!)
  float sreg[16];
  float* S_h = S + size_t(h) * 128 * 128 + vc0;
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    sreg[i] = UsePDL ? q4_ldcg_f32(S_h + (rg * 16 + i) * 128 + col)
                     : q4_ldl2pf_f32(S_h + (rg * 16 + i) * 128 + col);
  }

  if constexpr (UsePDL) q4_pdl_wait();

  for (int t = 0; t < T; ++t) {
    if (tid < 128) {
      s_k[tid] = q4_ldca_f32(k + (size_t(t) * 16 + kh) * 128 + tid);
      s_q[tid] = q4_ldca_f32(q + (size_t(t) * 16 + kh) * 128 + tid);
    } else if (tid < 160) {
      s_v[tid - 128] = q4_ldca_f32(v + (size_t(t) * 32 + h) * 128 + vc0 + (tid - 128));
    }
    __syncthreads();

    const float dec = expf(q4_ldca_f32(g + size_t(t) * 32 + h));
    const float bt = q4_ldca_f32(beta + size_t(t) * 32 + h);

    float kv_p = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      sreg[i] *= dec;
      kv_p += sreg[i] * s_k[rg * 16 + i];
    }
    s_kv[rg][col] = kv_p;
    __syncthreads();

    float kv_mem = 0.0f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) kv_mem += s_kv[r][col];
    const float delta = (s_v[col] - kv_mem) * bt;

    float o_p = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      const float kr = s_k[rg * 16 + i];
      sreg[i] += kr * delta;
      o_p += sreg[i] * s_q[rg * 16 + i];
    }
    s_out[rg][col] = o_p;
    __syncthreads();

    if (rg == 0) {
      float ot = 0.0f;
      #pragma unroll
      for (int r = 0; r < 8; ++r) ot += s_out[r][col];
      core[(size_t(t) * 32 + h) * 128 + vc0 + col] = ot;
    }
    if (T > 1) __syncthreads();
  }

  // Trigger GDN_norm_gate BEFORE draining 2.0 MB S writeback! (core[] is already written above)
  if constexpr (UsePDL) q4_pdl_trigger();

  if constexpr (WriteState) {
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      q4_stcs_f32(S_h + (rg * 16 + i) * 128 + col, sreg[i]);
    }
  }
}

// Fast T<=8 Read-Only Verify GDN State: preloads ALL T tokens of q/k/v/g/beta into 9.5 KB SMEM -> -8 barriers/L!
__global__ void __launch_bounds__(256, 2) k_gdn_state_verify_m8(
    const float* q, const float* k, const float* v,
    const float* beta, const float* g,
    const float* __restrict__ S, float* __restrict__ core, int T) {
  __shared__ float s_k[8][128];
  __shared__ float s_q[8][128];
  __shared__ float s_v[8][32];
  __shared__ float s_dec[8];
  __shared__ float s_bt[8];
  __shared__ float s_kv[8][32];
  __shared__ float s_out[8][32];

  const int h = blockIdx.x;        // 0..31
  const int kh = h >> 1;           // 0..15
  const int vc0 = blockIdx.y * 32; // 0, 32, 64, 96
  const int tid = threadIdx.x;     // 0..255
  const int rg = tid >> 5;         // 0..7
  const int col = tid & 31;        // 0..31

  float sreg[16];
  const float* S_h = S + size_t(h) * 128 * 128 + vc0;
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    sreg[i] = q4_ldl2pf_f32(S_h + (rg * 16 + i) * 128 + col);
  }

  // Preload ALL T <= 8 tokens in 1 single barrier!
  for (int idx = tid; idx < T * 128; idx += 256) {
    const int t = idx >> 7;
    const int d = idx & 127;
    s_k[t][d] = q4_ldca_f32(k + (size_t(t) * 16 + kh) * 128 + d);
    s_q[t][d] = q4_ldca_f32(q + (size_t(t) * 16 + kh) * 128 + d);
  }
  if (tid < T * 32) {
    const int t = tid >> 5;
    const int c = tid & 31;
    s_v[t][c] = q4_ldca_f32(v + (size_t(t) * 32 + h) * 128 + vc0 + c);
  }
  if (tid < T) {
    s_dec[tid] = expf(q4_ldca_f32(g + size_t(tid) * 32 + h));
    s_bt[tid]  = q4_ldca_f32(beta + size_t(tid) * 32 + h);
  }
  __syncthreads();

  for (int t = 0; t < T; ++t) {
    const float dec = s_dec[t];
    const float bt  = s_bt[t];
    float kv_p = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      sreg[i] *= dec;
      kv_p += sreg[i] * s_k[t][rg * 16 + i];
    }
    s_kv[rg][col] = kv_p;
    __syncthreads();

    float kv_mem = 0.0f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) kv_mem += s_kv[r][col];
    const float delta = (s_v[t][col] - kv_mem) * bt;

    float o_p = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      const float kr = s_k[t][rg * 16 + i];
      sreg[i] += kr * delta;
      o_p += sreg[i] * s_q[t][rg * 16 + i];
    }
    s_out[rg][col] = o_p;
    __syncthreads();

    if (rg == 0) {
      float ot = 0.0f;
      #pragma unroll
      for (int r = 0; r < 8; ++r) ot += s_out[r][col];
      core[(size_t(t) * 32 + h) * 128 + vc0 + col] = ot;
    }
  }
}

// Step 3b: Fused GDN Norm+Gate + LNORD H512 rot_in_a8 (dim3(8, T), 128 thr -> ZERO d_gout round-trip & -30 launches!)
template <bool UsePDL>
__global__ void __launch_bounds__(128, 6) k_gdn_norm_gate_lnord_rot_pdl(
    const float* core, const float* qkvz, const float* __restrict__ raw_w,
    const int8_t* __restrict__ sg_in, int8_t* __restrict__ qx_out, float* __restrict__ alpha_out, float eps) {
  __shared__ float s_512[512];
  const int g    = blockIdx.x;    // 0..7 (each block = 4 heads = 512 dims)
  const int t    = blockIdx.y;
  const int w    = threadIdx.x >> 5;  // 0..3
  const int lane = threadIdx.x & 31;  // 0..31
  const int h    = g * 4 + w;         // 0..31

  const size_t base4  = (size_t(t) * 32 + h) * 32 + lane;
  const size_t z4_idx = size_t(t) * 3072 + 2048 + size_t(h) * 32 + lane;
  const float4 rw = __ldg(reinterpret_cast<const float4*>(raw_w) + lane);
  const float4 zv = UsePDL ? q4_ldcg_f4(reinterpret_cast<const float4*>(qkvz) + z4_idx)
                           : reinterpret_cast<const float4*>(qkvz)[z4_idx];
  const float4 sg = make_float4(
      rw.x / (1.0f + expf(-zv.x)),
      rw.y / (1.0f + expf(-zv.y)),
      rw.z / (1.0f + expf(-zv.z)),
      rw.w / (1.0f + expf(-zv.w)));

  if constexpr (UsePDL) q4_pdl_wait();

  const float4 xv = q4_ldca_f4(reinterpret_cast<const float4*>(core) + base4);
  float ss = q4_warp_sum(xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w);
  const float r = rsqrtf(ss * (1.0f / 128.0f) + eps);
  float4* s4 = reinterpret_cast<float4*>(s_512 + w * 128);
  s4[lane] = make_float4(xv.x * r * sg.x, xv.y * r * sg.y, xv.z * r * sg.z, xv.w * r * sg.w);
  __syncthreads();

  if (w == 0) {
    const int8_t* sp = sg_in + g * 512;
    float v[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      const int c = lane + 32 * i;
      v[i] = __fmul_rn(s_512[c], static_cast<float>(__ldg(sp + c)));
    }
    #pragma unroll
    for (int step = 1; step < 32; step <<= 1) {
      #pragma unroll
      for (int i = 0; i < 16; ++i) {
        const float q = __shfl_xor_sync(0xffffffffu, v[i], step);
        v[i] = (lane & step) ? __fsub_rn(q, v[i]) : __fadd_rn(v[i], q);
      }
    }
    #pragma unroll
    for (int k = 1; k < 16; k <<= 1) {
      #pragma unroll
      for (int i = 0; i < 16; ++i) {
        if (!(i & k)) {
          const float a = v[i], b = v[i | k];
          v[i]     = __fadd_rn(a, b);
          v[i | k] = __fsub_rn(a, b);
        }
      }
    }
    unsigned mx = 0u;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      v[i] = __half2float(__float2half_rn(__fmul_rn(v[i], 0.044194173824159216f)));
      mx = max(mx, __float_as_uint(fabsf(v[i])));
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    const float al = __fdiv_rn(__uint_as_float(mx), 127.0f);
    if (lane == 0) alpha_out[size_t(t) * 8 + g] = al;
    int8_t* dst = qx_out + size_t(t) * 4096 + g * 512;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      const float ratio = (al > 0.0f) ? __fdiv_rn(v[i], al) : 0.0f;
      int qi = __float2int_rn(ratio);
      qi = (qi < -127) ? -127 : ((qi > 127) ? 127 : qi);
      dst[lane + 32 * i] = static_cast<int8_t>(qi);
    }
  }
  if constexpr (UsePDL) q4_pdl_trigger();
}

// Step 3c: Fused GDN Norm+Gate + Per-32 Q8_32 Quant (ZERO SMEM, ZERO SYNC, 8-lane sub-warp max -> -30 launches!)
template <bool UsePDL>
__global__ void __launch_bounds__(32, 12) k_gdn_norm_gate_q8_pdl(
    const float* core, const float* qkvz, const float* __restrict__ raw_w,
    int32_t* __restrict__ qx_out, float* __restrict__ xsc_out, float eps) {
  const int h = blockIdx.x;
  const int t = blockIdx.y;
  const int lane = threadIdx.x;  // 0..31 -> 4 contiguous floats = 1/8 of a Q8_32 block!
  const size_t base4  = (size_t(t) * 32 + h) * 32 + lane;
  const size_t z4_idx = size_t(t) * 3072 + 2048 + size_t(h) * 32 + lane;

  const float4 rw = __ldg(reinterpret_cast<const float4*>(raw_w) + lane);
  const float4 zv = UsePDL ? q4_ldcg_f4(reinterpret_cast<const float4*>(qkvz) + z4_idx)
                           : reinterpret_cast<const float4*>(qkvz)[z4_idx];
  const float4 sg = make_float4(
      rw.x / (1.0f + expf(-zv.x)),
      rw.y / (1.0f + expf(-zv.y)),
      rw.z / (1.0f + expf(-zv.z)),
      rw.w / (1.0f + expf(-zv.w)));

  if constexpr (UsePDL) q4_pdl_wait();

  const float4 xv = q4_ldca_f4(reinterpret_cast<const float4*>(core) + base4);
  const float ss = q4_warp_sum(xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w);
  const float r  = rsqrtf(ss * (1.0f / 128.0f) + eps);
  const float y0 = xv.x * r * sg.x;
  const float y1 = xv.y * r * sg.y;
  const float y2 = xv.z * r * sg.z;
  const float y3 = xv.w * r * sg.w;

  // 8-lane sub-warp max (lanes 0..7, 8..15, 16..23, 24..31 = 4 Q8_32 blocks of 32 floats!)
  float am = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
  am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
  am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
  am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
  const float sc  = am * (1.0f / 127.0f);
  const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  const uint32_t q0 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(y0 * inv)))) & 0xFFu;
  const uint32_t q1 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(y1 * inv)))) & 0xFFu;
  const uint32_t q2 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(y2 * inv)))) & 0xFFu;
  const uint32_t q3 = static_cast<uint32_t>(max(-127, min(127, __float2int_rn(y3 * inv)))) & 0xFFu;
  qx_out[base4] = static_cast<int32_t>(q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
  if ((lane & 7) == 0) {
    xsc_out[(size_t(t) * 32 + h) * 4 + (lane >> 3)] = sc;
  }
  if constexpr (UsePDL) q4_pdl_trigger();
}

// Step 3: 0-SMEM 0-SYNC 1-Warp-Per-Head float4 Qwen4MoeTextRMSNormGated(core, z, raw_w, sigmoid)!
// Grid: (32 heads, T), Block: 32 threads (1 warp/head, 4 floats/lane = 128 dims!)
template <bool UsePDL>
__global__ void __launch_bounds__(32, 12) k_gdn_norm_sigmoid_gate_pdl(
    const float* core, const float* qkvz, const float* __restrict__ raw_w,
    float* __restrict__ out, __half* __restrict__ out_h, float eps) {
  const int h = blockIdx.x;
  const int t = blockIdx.y;
  const int lane = threadIdx.x;  // 0..31 -> dims [lane*4 .. lane*4+3]
  const size_t base4 = (size_t(t) * 32 + h) * 32 + lane;
  const size_t z4_idx = size_t(t) * 3072 + 2048 + size_t(h) * 32 + lane;

  // Prefetch raw_w (static) and z (L2-coherent ldcg from qkvz written 2 kernels ago!) BEFORE PDL wait!
  const float4 rw = __ldg(reinterpret_cast<const float4*>(raw_w) + lane);
  const float4 zv = UsePDL ? q4_ldcg_f4(reinterpret_cast<const float4*>(qkvz) + z4_idx)
                           : reinterpret_cast<const float4*>(qkvz)[z4_idx];
  const float4 sg = make_float4(
      rw.x / (1.0f + expf(-zv.x)),
      rw.y / (1.0f + expf(-zv.y)),
      rw.z / (1.0f + expf(-zv.z)),
      rw.w / (1.0f + expf(-zv.w)));

  if constexpr (UsePDL) q4_pdl_wait();

  const float4 xv = q4_ldca_f4(reinterpret_cast<const float4*>(core) + base4);
  float ss = xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
  ss = q4_warp_sum(ss);
  const float r = rsqrtf(ss * (1.0f / 128.0f) + eps);
  const float4 yv = make_float4(xv.x * r * sg.x, xv.y * r * sg.y, xv.z * r * sg.z, xv.w * r * sg.w);
  reinterpret_cast<float4*>(out)[base4] = yv;
  if (out_h) {
    const __half2 h0 = __float22half2_rn(make_float2(yv.x, yv.y));
    const __half2 h1 = __float22half2_rn(make_float2(yv.z, yv.w));
    uint2 pk;
    memcpy(&pk.x, &h0, 4);
    memcpy(&pk.y, &h1, 4);
    reinterpret_cast<uint2*>(out_h)[base4] = pk;
  }
  if constexpr (UsePDL) q4_pdl_trigger();
}

}  // namespace

void launch_q4_gdn_conv_l2_ab(
    const float* qkvz, const float* ab, const float* conv_w, float* conv_state,
    const float* A_log, const float* dt_bias,
    float* q_out, float* k_out, float* v_out, float* beta_out, float* g_out,
    int T, cudaStream_t s, bool write_state) {
  if (!write_state) {
    k_gdn_conv_l2_ab_pdl<false, false><<<65, 128, 0, s>>>(
        qkvz, ab, conv_w, conv_state, A_log, dt_bias, q_out, k_out, v_out, beta_out, g_out, T);
    return;
  }
  if (T == 1 && q4_pdl_enabled(2)) {
    q4_launch_pdl<2>(dim3(65), dim3(128), 0, s, k_gdn_conv_l2_ab_pdl<true, true>,
                     qkvz, ab, conv_w, conv_state, A_log, dt_bias, q_out, k_out, v_out, beta_out, g_out, 1);
  } else {
    k_gdn_conv_l2_ab_pdl<false, true><<<65, 128, 0, s>>>(
        qkvz, ab, conv_w, conv_state, A_log, dt_bias, q_out, k_out, v_out, beta_out, g_out, T);
  }
}

void launch_q4_gdn_state(
    const float* q, const float* k, const float* v, const float* beta, const float* g,
    float* S_state, float* core_out, int T, cudaStream_t s, bool write_state) {
  if (!write_state) {
    if (T >= 2 && T <= 8) {
      k_gdn_state_verify_m8<<<dim3(32, 4), 256, 0, s>>>(q, k, v, beta, g, S_state, core_out, T);
    } else {
      k_gdn_state_reg128_pdl<false, false><<<dim3(32, 4), 256, 0, s>>>(q, k, v, beta, g, S_state, core_out, T);
    }
    return;
  }
  if (T == 1 && q4_pdl_enabled(2)) {
    q4_launch_pdl<2>(dim3(32, 4), dim3(256), 0, s, k_gdn_state_reg128_pdl<true, true>,
                     q, k, v, beta, g, S_state, core_out, 1);
  } else {
    k_gdn_state_reg128_pdl<false, true><<<dim3(32, 4), 256, 0, s>>>(q, k, v, beta, g, S_state, core_out, T);
  }
}

void launch_q4_gdn_norm_gate(
    const float* core, const float* qkvz_12288, const float* raw_norm_w,
    float* out4096, __half* out4096_h, int T, float eps, cudaStream_t s) {
  if (T == 1 && q4_pdl_enabled(2)) {
    q4_launch_pdl<2>(dim3(32, 1), dim3(32), 0, s, k_gdn_norm_sigmoid_gate_pdl<true>,
                     core, qkvz_12288, raw_norm_w, out4096, out4096_h, eps);
  } else {
    k_gdn_norm_sigmoid_gate_pdl<false><<<dim3(32, T), 32, 0, s>>>(core, qkvz_12288, raw_norm_w, out4096, out4096_h, eps);
  }
}

void launch_q4_gdn_norm_gate_lnord_rot(
    const float* core, const float* qkvz_12288, const float* raw_norm_w,
    const int8_t* sg_in_4096, int8_t* qx_out, float* alpha_out, int T, float eps, cudaStream_t s) {
  if (T == 1 && q4_pdl_enabled(2)) {
    q4_launch_pdl<2>(dim3(8, 1), dim3(128), 0, s, k_gdn_norm_gate_lnord_rot_pdl<true>,
                     core, qkvz_12288, raw_norm_w, sg_in_4096, qx_out, alpha_out, eps);
  } else {
    k_gdn_norm_gate_lnord_rot_pdl<false><<<dim3(8, T), 128, 0, s>>>(
        core, qkvz_12288, raw_norm_w, sg_in_4096, qx_out, alpha_out, eps);
  }
}

void launch_q4_gdn_norm_gate_q8(
    const float* core, const float* qkvz_12288, const float* raw_norm_w,
    int32_t* qx_out, float* xsc_out, int T, float eps, cudaStream_t s) {
  if (T == 1 && q4_pdl_enabled(2)) {
    q4_launch_pdl<2>(dim3(32, 1), dim3(32), 0, s, k_gdn_norm_gate_q8_pdl<true>,
                     core, qkvz_12288, raw_norm_w, qx_out, xsc_out, eps);
  } else {
    k_gdn_norm_gate_q8_pdl<false><<<dim3(32, T), 32, 0, s>>>(
        core, qkvz_12288, raw_norm_w, qx_out, xsc_out, eps);
  }
}

struct Q4GdnChunkHandle {
  Q4GdnChunkWorkspace ws;
};

Q4GdnChunkHandle* q4_gdn_chunk_create(int max_chunks) {
  auto* h = new Q4GdnChunkHandle();
  if (h->ws.allocate(max_chunks) != cudaSuccess) {
    delete h;
    throw std::runtime_error("q4_gdn_chunk_create: cudaMalloc failed");
  }
  return h;
}

void q4_gdn_chunk_destroy(Q4GdnChunkHandle* h) {
  if (!h) return;
  h->ws.free_all();
  delete h;
}

void launch_q4_gdn_prefill_chunk64(
    const float* qkvz, const float* ab, const float* conv_w, float* conv_state,
    const float* A_log, const float* dt_bias,
    float* q_buf, float* k_buf, float* v_buf, float* z_buf, float* beta_buf, float* g_buf,
    float* S_state, float* core_out, int T, Q4GdnChunkHandle* wy_handle, cudaStream_t s) {
  launch_q4_gdn_conv_prep_fast(qkvz, ab, conv_w, conv_state, A_log, dt_bias,
                               q_buf, k_buf, v_buf, z_buf, beta_buf, g_buf, T, s);
  launch_q4_gdn_state_chunk64(q_buf, k_buf, v_buf, beta_buf, g_buf, S_state, core_out,
                              T, wy_handle->ws, s, /*force_min_chunk_T=*/64, /*max_l2_chunks=*/8);
}

namespace {
__global__ void k_gdn_save_qkvz8(const float* __restrict__ qkvz, float* __restrict__ dst, int T) {
  const int c4 = blockIdx.x * blockDim.x + threadIdx.x;  // 0..2047 (2048 float4 = 8192 floats)
  const int t = blockIdx.y;
  if (c4 >= 2048 || t >= T) return;
  reinterpret_cast<float4*>(dst + size_t(t) * 8192)[c4] =
      reinterpret_cast<const float4*>(qkvz + size_t(t) * 12288)[c4];
}

__global__ void k_gdn_conv_rollback(const float* __restrict__ orig_st, const float* __restrict__ qkvz8,
                                    float* __restrict__ conv_st, int n_commit) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= 8192) return;
  const float* o = orig_st + size_t(c) * 3;
  float* d = conv_st + size_t(c) * 3;
  auto pick = [&](int k) -> float {
    const int r = n_commit - 3 + k;  // index into qkvz8 (if >= 0) else into orig_st[3 + r]
    if (r >= 0) return qkvz8[size_t(r) * 8192 + c];
    return o[3 + r];
  };
  const float s0 = pick(0), s1 = pick(1), s2 = pick(2);
  d[0] = s0; d[1] = s1; d[2] = s2;
}
// 1-Kernel All-30-Layer Device-Parameterized GDN S Commit (replaces 60 MB D2D + 30x launches!)
__global__ void __launch_bounds__(256, 2) k_gdn_commit_all30(
    const float* k8_pool, const float* v8_pool,
    const float* b8_pool, const float* g8_pool,
    float* __restrict__ S_pool, const int32_t* d_n_commit) {
  __shared__ float s_k[128];
  __shared__ float s_v[32];
  __shared__ float s_kv[8][32];

  const int n_commit = q4_ldca_i32(d_n_commit);
  if (n_commit <= 0) return;

  const int h = blockIdx.x;        // 0..31 (V head)
  const int kh = h >> 1;           // 0..15 (QK head)
  const int vc0 = blockIdx.y * 32; // 0, 32, 64, 96
  const int g_idx = blockIdx.z;    // 0..n_gdn-1
  const int tid = threadIdx.x;     // 0..255
  const int rg = tid >> 5;         // 0..7
  const int col = tid & 31;        // 0..31

  float* S_h = S_pool + size_t(g_idx) * 32ull * 128 * 128 + size_t(h) * 128 * 128 + vc0;
  const float* k_g = k8_pool + size_t(g_idx) * 8ull * 2048;
  const float* v_g = v8_pool + size_t(g_idx) * 8ull * 4096;
  const float* b_g = b8_pool + size_t(g_idx) * 8ull * 32;
  const float* g_g = g8_pool + size_t(g_idx) * 8ull * 32;

  float sreg[16];
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    sreg[i] = S_h[(rg * 16 + i) * 128 + col];
  }

  for (int t = 0; t < n_commit; ++t) {
    if (tid < 128) {
      s_k[tid] = q4_ldca_f32(k_g + (size_t(t) * 16 + kh) * 128 + tid);
    } else if (tid < 160) {
      s_v[tid - 128] = q4_ldca_f32(v_g + (size_t(t) * 32 + h) * 128 + vc0 + (tid - 128));
    }
    __syncthreads();

    const float dec = expf(q4_ldca_f32(g_g + size_t(t) * 32 + h));
    const float bt = q4_ldca_f32(b_g + size_t(t) * 32 + h);

    float kv_p = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      sreg[i] *= dec;
      kv_p += sreg[i] * s_k[rg * 16 + i];
    }
    s_kv[rg][col] = kv_p;
    __syncthreads();

    float kv_mem = 0.0f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) kv_mem += s_kv[r][col];
    const float delta = (s_v[col] - kv_mem) * bt;

    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      sreg[i] += s_k[rg * 16 + i] * delta;
    }
    if (t + 1 < n_commit) __syncthreads();
  }

  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    S_h[(rg * 16 + i) * 128 + col] = sreg[i];
  }
}

// 1-Kernel All-30-Layer In-Place GDN Conv Commit (replaces 2.8 MB snap + 30x launches!)
__global__ void __launch_bounds__(256) k_gdn_conv_commit_all30(
    const float* qkvz8_pool, float* __restrict__ conv_pool, const int32_t* d_n_commit) {
  const int n_commit = q4_ldca_i32(d_n_commit);
  if (n_commit <= 0) return;
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int g_idx = blockIdx.y;
  if (c >= 8192) return;
  float* st = conv_pool + size_t(g_idx) * 8192ull * 3 + size_t(c) * 3;
  const float* q8 = qkvz8_pool + size_t(g_idx) * 8ull * 8192;
  const float o0 = st[0], o1 = st[1], o2 = st[2];
  auto pick = [&](int k) -> float {
    const int r = n_commit - 3 + k;
    if (r >= 0) return q4_ldca_f32(q8 + size_t(r) * 8192 + c);
    const int oi = 3 + r;
    return (oi == 0) ? o0 : ((oi == 1) ? o1 : o2);
  };
  st[0] = pick(0);
  st[1] = pick(1);
  st[2] = pick(2);
}
}  // namespace

void launch_q4_gdn_commit_all(
    const float* /*q8_pool*/, const float* k8_pool, const float* v8_pool,
    const float* b8_pool, const float* g8_pool,
    float* S_pool, const int32_t* d_n_commit, int n_gdn, cudaStream_t s) {
  if (n_gdn <= 0) return;
  k_gdn_commit_all30<<<dim3(32, 4, n_gdn), 256, 0, s>>>(
      k8_pool, v8_pool, b8_pool, g8_pool, S_pool, d_n_commit);
}

void launch_q4_gdn_conv_commit_all(
    const float* qkvz8_pool, float* conv_pool, const int32_t* d_n_commit, int n_gdn, cudaStream_t s) {
  if (n_gdn <= 0) return;
  k_gdn_conv_commit_all30<<<dim3(8192 / 256, n_gdn), 256, 0, s>>>(qkvz8_pool, conv_pool, d_n_commit);
}

void launch_q4_gdn_verify_save_qkvz8(const float* qkvz_12288, float* dst_8x8192, int T, cudaStream_t s) {
  k_gdn_save_qkvz8<<<dim3(2048 / 256, T), 256, 0, s>>>(qkvz_12288, dst_8x8192, T);
}

void launch_q4_gdn_conv_rollback_layer(const float* orig_conv_st, const float* qkvz_8x8192,
                                       float* conv_state, int n_commit, cudaStream_t s) {
  k_gdn_conv_rollback<<<8192 / 256, 256, 0, s>>>(orig_conv_st, qkvz_8x8192, conv_state, n_commit);
}

}  // namespace yskn_q4
