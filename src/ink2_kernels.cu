// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
#include "ink2_kernels.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace yskn::ink2 {
namespace {

__device__ __forceinline__ float ink2_e4m3(uint8_t b) {
  const uint16_t h = uint16_t(((uint32_t(b) & 0x80u) << 8) | ((uint32_t(b) & 0x7Fu) << 7));
  return __half2float(__ushort_as_half(h)) * 256.0f;
}

__device__ __forceinline__ float ink2_ue8m0(uint8_t b) {
  const uint32_t bits = (b == 0u) ? 0x00400000u : (uint32_t(b) << 23);
  return __uint_as_float(bits);
}

__device__ __forceinline__ float e2m1_bit(uint32_t nib) {
  const uint32_t n = nib & 7u;
  const uint32_t bits = (n < 2u) ? (n ? 0x3f000000u : 0u) : ((n << 22) + 0x3f000000u);
  return __uint_as_float(bits | ((nib & 8u) << 28));
}

__device__ __forceinline__ float ink2_bf16_lo(uint32_t u) {
  return __uint_as_float(u << 16);
}

__device__ __forceinline__ float ink2_bf16_hi(uint32_t u) {
  return __uint_as_float(u & 0xFFFF0000u);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint32_t cvt_smem_ptr(const void* ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}
#endif

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t addr = cvt_smem_ptr(ptr);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
#else
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int g = lane >> 2, t = lane & 3;
  const unsigned long long p = static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(ptr));
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const unsigned long long rp = __shfl_sync(0xffffffffu, p, 8 * i + g);
    r[i] = reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(rp))[t];
  }
#endif
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t (&r)[2], const void* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t addr = cvt_smem_ptr(ptr);
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(r[0]), "=r"(r[1]) : "r"(addr));
#else
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int g = lane >> 2, t = lane & 3;
  const unsigned long long p = static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(ptr));
  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    const unsigned long long rp = __shfl_sync(0xffffffffu, p, 8 * i + g);
    r[i] = reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(rp))[t];
  }
#endif
}

__device__ __forceinline__ void mma_m16n8k16_bf16(float (&d)[4], const uint32_t (&a)[4],
                                                   const uint32_t (&b)[2], const float (&c)[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
               : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
                 "r"(b[0]), "r"(b[1]),
                 "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
#else
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int g = lane >> 2, t = lane & 3;
  float d0 = c[0], d1 = c[1], d2 = c[2], d3 = c[3];
  auto dot2 = [](uint32_t x, uint32_t y) -> float {
    return ink2_bf16_lo(x) * ink2_bf16_lo(y) + ink2_bf16_hi(x) * ink2_bf16_hi(y);
  };
  #pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int la = 4 * g + q;
    const int lb0 = 8 * t + q;
    const int lb1 = 8 * t + 4 + q;
    const uint32_t A0 = __shfl_sync(0xffffffffu, a[0], la);
    const uint32_t A1 = __shfl_sync(0xffffffffu, a[1], la);
    const uint32_t A2 = __shfl_sync(0xffffffffu, a[2], la);
    const uint32_t A3 = __shfl_sync(0xffffffffu, a[3], la);
    const uint32_t B0c0 = __shfl_sync(0xffffffffu, b[0], lb0);
    const uint32_t B1c0 = __shfl_sync(0xffffffffu, b[1], lb0);
    const uint32_t B0c1 = __shfl_sync(0xffffffffu, b[0], lb1);
    const uint32_t B1c1 = __shfl_sync(0xffffffffu, b[1], lb1);
    d0 += dot2(A0, B0c0) + dot2(A2, B1c0);
    d1 += dot2(A0, B0c1) + dot2(A2, B1c1);
    d2 += dot2(A1, B0c0) + dot2(A3, B1c0);
    d3 += dot2(A1, B0c1) + dot2(A3, B1c1);
  }
  d[0] = d0; d[1] = d1; d[2] = d2; d[3] = d3;
#endif
}

__device__ __forceinline__ uint32_t pack_bf2_f32(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const __nv_bfloat162 v = __float22bfloat162_rn(make_float2(a, b));
  uint32_t u;
  memcpy(&u, &v, sizeof(u));
  return u;
#else
  auto f2bf = [](float f) -> uint32_t {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
    u += 0x7FFFu + ((u >> 16) & 1u);
    return u >> 16;
  };
  return f2bf(a) | (f2bf(b) << 16);
#endif
}

__device__ __forceinline__ float warp_sum(float v) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__device__ __forceinline__ float block_sum(float v, float* sh) {
  const uint32_t tid = threadIdx.x;
  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31;
  const uint32_t nsg = (blockDim.x + 31) >> 5;
  v = warp_sum(v);
  if (lane == 0) sh[sg] = v;
  __syncthreads();
  if (sg == 0) {
    float s = lane < nsg ? sh[lane] : 0.0f;
    s = warp_sum(s);
    if (lane == 0) sh[0] = s;
  }
  __syncthreads();
  const float res = sh[0];
  __syncthreads();
  return res;
}

__device__ __forceinline__ float block_sum_6w(float v, float* sh) {
  const uint32_t tid = threadIdx.x;
  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31;
  v = warp_sum(v);
  if (lane == 0) sh[sg] = v;
  __syncthreads();
  if (sg == 0) {
    float s = lane < 6 ? sh[lane] : 0.0f;
    for (int o = 4; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (lane == 0) sh[0] = s;
  }
  __syncthreads();
  const float res = sh[0];
  __syncthreads();
  return res;
}

struct Ptrs6 {
  const float* p[6];
};

struct Ptrs3 {
  const float* p[3];
};

struct VoidPtrs3 {
  const void* p[3];
};

struct FltMutPtrs3 {
  float* p[3];
};

// ---- 1. Embed + RMSNorm ----
__global__ void k_embed_norm(const int32_t* tokens, int tok_off, const __nv_bfloat16* embed,
                             const __nv_bfloat16* norm_w, float* out, int H, float eps,
                             const __nv_bfloat16* vis_feats, const int32_t* vis_idx, int32_t img_tok_id) {
  __shared__ float sh[32];
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  const int ntg = blockDim.x;
  const int id = tokens[tok_off + t];
  float* dst = out + size_t(t) * size_t(H);
  if (vis_feats && vis_idx && id == img_tok_id) {
    const int vrow = vis_idx[t];
    if (vrow >= 0) {
      const __nv_bfloat16* vptr = vis_feats + size_t(vrow) * size_t(H);
      if (H == 2304 && ntg == 192) {
        const uint2* r2 = reinterpret_cast<const uint2*>(vptr);
        const uint2 u0 = __ldg(r2 + tid), u1 = __ldg(r2 + tid + 192), u2 = __ldg(r2 + tid + 384);
        float4* d4 = reinterpret_cast<float4*>(dst);
        d4[tid] = make_float4(ink2_bf16_lo(u0.x), ink2_bf16_hi(u0.x), ink2_bf16_lo(u0.y), ink2_bf16_hi(u0.y));
        d4[tid + 192] = make_float4(ink2_bf16_lo(u1.x), ink2_bf16_hi(u1.x), ink2_bf16_lo(u1.y), ink2_bf16_hi(u1.y));
        d4[tid + 384] = make_float4(ink2_bf16_lo(u2.x), ink2_bf16_hi(u2.x), ink2_bf16_lo(u2.y), ink2_bf16_hi(u2.y));
        return;
      }
      for (int c = tid; c < H; c += ntg) dst[c] = __bfloat162float(vptr[c]);
      return;
    }
  }
  const __nv_bfloat16* row = embed + size_t(id) * size_t(H);
  if (H == 2304 && ntg == 192) {
    const uint2* r2 = reinterpret_cast<const uint2*>(row);
    const uint2* w2 = reinterpret_cast<const uint2*>(norm_w);
    const uint2 u0 = __ldg(r2 + tid), u1 = __ldg(r2 + tid + 192), u2 = __ldg(r2 + tid + 384);
    const float4 v0 = make_float4(ink2_bf16_lo(u0.x), ink2_bf16_hi(u0.x), ink2_bf16_lo(u0.y), ink2_bf16_hi(u0.y));
    const float4 v1 = make_float4(ink2_bf16_lo(u1.x), ink2_bf16_hi(u1.x), ink2_bf16_lo(u1.y), ink2_bf16_hi(u1.y));
    const float4 v2 = make_float4(ink2_bf16_lo(u2.x), ink2_bf16_hi(u2.x), ink2_bf16_lo(u2.y), ink2_bf16_hi(u2.y));
    const float ss = block_sum_6w(
        (v0.x * v0.x + v0.y * v0.y + v0.z * v0.z + v0.w * v0.w) +
        (v1.x * v1.x + v1.y * v1.y + v1.z * v1.z + v1.w * v1.w) +
        (v2.x * v2.x + v2.y * v2.y + v2.z * v2.z + v2.w * v2.w), sh);
    const float inv = rsqrtf(ss / 2304.0f + eps);
    const uint2 n0 = __ldg(w2 + tid), n1 = __ldg(w2 + tid + 192), n2 = __ldg(w2 + tid + 384);
    float4* d4 = reinterpret_cast<float4*>(dst);
    d4[tid] = make_float4(v0.x * inv * ink2_bf16_lo(n0.x), v0.y * inv * ink2_bf16_hi(n0.x),
                          v0.z * inv * ink2_bf16_lo(n0.y), v0.w * inv * ink2_bf16_hi(n0.y));
    d4[tid + 192] = make_float4(v1.x * inv * ink2_bf16_lo(n1.x), v1.y * inv * ink2_bf16_hi(n1.x),
                                v1.z * inv * ink2_bf16_lo(n1.y), v1.w * inv * ink2_bf16_hi(n1.y));
    d4[tid + 384] = make_float4(v2.x * inv * ink2_bf16_lo(n2.x), v2.y * inv * ink2_bf16_hi(n2.x),
                                v2.z * inv * ink2_bf16_lo(n2.y), v2.w * inv * ink2_bf16_hi(n2.y));
    return;
  }
  float xs[24];
  float ss = 0.0f;
  int k = 0;
  for (int c = tid; c < H; c += ntg, ++k) {
    const float v = __bfloat162float(row[c]);
    xs[k] = v;
    ss += v * v;
  }
  ss = block_sum(ss, sh);
  const float inv = rsqrtf(ss / float(H) + eps);
  k = 0;
  for (int c = tid; c < H; c += ntg, ++k) dst[c] = xs[k] * inv * __bfloat162float(norm_w[c]);
}

// ---- 2. Generic RMSNorm (zero-stack 192-thread fast path for H==2304 + x3 batch) ----
__device__ __forceinline__ void rmsnorm_192(const float* src, const void* w, bool w_f32, float* dst, float eps, float* sh) {
  const int tid = threadIdx.x;
  const float4* s4 = reinterpret_cast<const float4*>(src);
  float4* d4 = reinterpret_cast<float4*>(dst);
  const float4 v0 = s4[tid], v1 = s4[tid + 192], v2 = s4[tid + 384];
  const float ss = block_sum_6w(
      (v0.x * v0.x + v0.y * v0.y + v0.z * v0.z + v0.w * v0.w) +
      (v1.x * v1.x + v1.y * v1.y + v1.z * v1.z + v1.w * v1.w) +
      (v2.x * v2.x + v2.y * v2.y + v2.z * v2.z + v2.w * v2.w), sh);
  const float inv = rsqrtf(ss / 2304.0f + eps);
  float4 y0 = make_float4(v0.x * inv, v0.y * inv, v0.z * inv, v0.w * inv);
  float4 y1 = make_float4(v1.x * inv, v1.y * inv, v1.z * inv, v1.w * inv);
  float4 y2 = make_float4(v2.x * inv, v2.y * inv, v2.z * inv, v2.w * inv);
  if (w) {
    if (w_f32) {
      const float4* wf = reinterpret_cast<const float4*>(w);
      const float4 w0 = wf[tid], w1 = wf[tid + 192], w2 = wf[tid + 384];
      y0.x *= w0.x; y0.y *= w0.y; y0.z *= w0.z; y0.w *= w0.w;
      y1.x *= w1.x; y1.y *= w1.y; y1.z *= w1.z; y1.w *= w1.w;
      y2.x *= w2.x; y2.y *= w2.y; y2.z *= w2.z; y2.w *= w2.w;
    } else {
      const uint2* wb = reinterpret_cast<const uint2*>(w);
      const uint2 u0 = wb[tid], u1 = wb[tid + 192], u2 = wb[tid + 384];
      y0.x *= ink2_bf16_lo(u0.x); y0.y *= ink2_bf16_hi(u0.x); y0.z *= ink2_bf16_lo(u0.y); y0.w *= ink2_bf16_hi(u0.y);
      y1.x *= ink2_bf16_lo(u1.x); y1.y *= ink2_bf16_hi(u1.x); y1.z *= ink2_bf16_lo(u1.y); y1.w *= ink2_bf16_hi(u1.y);
      y2.x *= ink2_bf16_lo(u2.x); y2.y *= ink2_bf16_hi(u2.x); y2.z *= ink2_bf16_lo(u2.y); y2.w *= ink2_bf16_hi(u2.y);
    }
  }
  d4[tid] = y0; d4[tid + 192] = y1; d4[tid + 384] = y2;
}

__global__ void k_rmsnorm(const float* x, const void* w, bool w_f32, float* out, int H, float eps) {
  __shared__ float sh[32];
  const int t = blockIdx.x, tid = threadIdx.x, ntg = blockDim.x;
  const float* src = x + size_t(t) * size_t(H);
  float* dst = out + size_t(t) * size_t(H);
  if (H == 2304 && ntg == 192) {
    rmsnorm_192(src, w, w_f32, dst, eps, sh);
    return;
  }
  float xs[24];
  float ss = 0.0f;
  int k = 0;
  for (int c = tid; c < H; c += ntg, ++k) { const float v = src[c]; xs[k] = v; ss += v * v; }
  ss = block_sum(ss, sh);
  const float inv = rsqrtf(ss / float(H) + eps);
  k = 0;
  for (int c = tid; c < H; c += ntg, ++k) {
    float y = xs[k] * inv;
    if (w) y *= w_f32 ? static_cast<const float*>(w)[c] : __bfloat162float(static_cast<const __nv_bfloat16*>(w)[c]);
    dst[c] = y;
  }
}

__global__ void k_rmsnorm_x3(Ptrs3 xs_in, VoidPtrs3 ws, bool w_f32, FltMutPtrs3 outs, int H, float eps) {
  __shared__ float sh[32];
  const int t = blockIdx.x, s = blockIdx.y, tid = threadIdx.x, ntg = blockDim.x;
  const float* src = xs_in.p[s] + size_t(t) * size_t(H);
  float* dst = outs.p[s] + size_t(t) * size_t(H);
  const void* w = ws.p[s];
  if (H == 2304 && ntg == 192) {
    rmsnorm_192(src, w, w_f32, dst, eps, sh);
    return;
  }
  float xv[24];
  float ss = 0.0f;
  int k = 0;
  for (int c = tid; c < H; c += ntg, ++k) { const float v = src[c]; xv[k] = v; ss += v * v; }
  ss = block_sum(ss, sh);
  const float inv = rsqrtf(ss / float(H) + eps);
  k = 0;
  for (int c = tid; c < H; c += ntg, ++k) {
    float y = xv[k] * inv;
    if (w) y *= w_f32 ? static_cast<const float*>(w)[c] : __bfloat162float(static_cast<const __nv_bfloat16*>(w)[c]);
    dst[c] = y;
  }
}

// ---- 3. Block Attention Residual (zero-stack 192-thread fast path + optional fused post_norm_w) ----
__device__ __forceinline__ float4 load_q4(const void* queries, bool q_f32, int q, int H, int c4) {
  const size_t idx = size_t(q) * size_t(H) + size_t(c4) * 4;
  if (q_f32) return *reinterpret_cast<const float4*>(static_cast<const float*>(queries) + idx);
  const uint2 u = *reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(queries) + idx);
  return make_float4(ink2_bf16_lo(u.x), ink2_bf16_hi(u.x), ink2_bf16_lo(u.y), ink2_bf16_hi(u.y));
}

__global__ void k_attn_res_q1_h2304(Ptrs6 st, int M, uint32_t norm_mask, const void* queries, bool q_f32,
                                    float* out, int T, float eps, float scale, const void* post_norm_w, bool post_w_f32) {
  __shared__ float sh[32], sh_d[6][6], tw[6];
  const int t = blockIdx.x, q_idx = blockIdx.y, tid = threadIdx.x, sg = tid >> 5, lane = tid & 31;
  const float4 q0 = load_q4(queries, q_f32, q_idx, 2304, tid);
  const float4 q1 = load_q4(queries, q_f32, q_idx, 2304, tid + 192);
  const float4 q2 = load_q4(queries, q_f32, q_idx, 2304, tid + 384);

  float tinv0 = 1.f, tinv1 = 1.f, tinv2 = 1.f, tinv3 = 1.f, tinv4 = 1.f, tinv5 = 1.f;
  #define DO_M(M_IDX, VAR_TINV) \
    if (M_IDX < M) { \
      const float4* sr = reinterpret_cast<const float4*>(st.p[M_IDX] + size_t(t) * 2304); \
      const float4 v0 = sr[tid], v1 = sr[tid + 192], v2 = sr[tid + 384]; \
      float dot = (v0.x*q0.x + v0.y*q0.y + v0.z*q0.z + v0.w*q0.w) + \
                  (v1.x*q1.x + v1.y*q1.y + v1.z*q1.z + v1.w*q1.w) + \
                  (v2.x*q2.x + v2.y*q2.y + v2.z*q2.z + v2.w*q2.w); \
      float inv = 1.0f; \
      if ((norm_mask & (1u << M_IDX)) == 0u) { \
        const float ss = block_sum_6w( \
            (v0.x*v0.x + v0.y*v0.y + v0.z*v0.z + v0.w*v0.w) + \
            (v1.x*v1.x + v1.y*v1.y + v1.z*v1.z + v1.w*v1.w) + \
            (v2.x*v2.x + v2.y*v2.y + v2.z*v2.z + v2.w*v2.w), sh); \
        inv = rsqrtf(ss / 2304.0f + eps); \
        dot *= inv; \
      } \
      VAR_TINV = inv; \
      dot = warp_sum(dot); \
      if (lane == 0) sh_d[M_IDX][sg] = dot; \
    }
  DO_M(0, tinv0); DO_M(1, tinv1); DO_M(2, tinv2); DO_M(3, tinv3); DO_M(4, tinv4); DO_M(5, tinv5);
  #undef DO_M
  __syncthreads();
  if (tid == 0) {
    const float tsc0 = (sh_d[0][0]+sh_d[0][1]+sh_d[0][2]+sh_d[0][3]+sh_d[0][4]+sh_d[0][5]) * scale;
    const float tsc1 = (1<M)? (sh_d[1][0]+sh_d[1][1]+sh_d[1][2]+sh_d[1][3]+sh_d[1][4]+sh_d[1][5])*scale : -INFINITY;
    const float tsc2 = (2<M)? (sh_d[2][0]+sh_d[2][1]+sh_d[2][2]+sh_d[2][3]+sh_d[2][4]+sh_d[2][5])*scale : -INFINITY;
    const float tsc3 = (3<M)? (sh_d[3][0]+sh_d[3][1]+sh_d[3][2]+sh_d[3][3]+sh_d[3][4]+sh_d[3][5])*scale : -INFINITY;
    const float tsc4 = (4<M)? (sh_d[4][0]+sh_d[4][1]+sh_d[4][2]+sh_d[4][3]+sh_d[4][4]+sh_d[4][5])*scale : -INFINITY;
    const float tsc5 = (5<M)? (sh_d[5][0]+sh_d[5][1]+sh_d[5][2]+sh_d[5][3]+sh_d[5][4]+sh_d[5][5])*scale : -INFINITY;
    const float mx = fmaxf(fmaxf(fmaxf(tsc0, tsc1), fmaxf(tsc2, tsc3)), fmaxf(tsc4, tsc5));
    const float e0 = expf(tsc0 - mx);
    const float e1 = (1<M)? expf(tsc1 - mx) : 0.f;
    const float e2 = (2<M)? expf(tsc2 - mx) : 0.f;
    const float e3 = (3<M)? expf(tsc3 - mx) : 0.f;
    const float e4 = (4<M)? expf(tsc4 - mx) : 0.f;
    const float e5 = (5<M)? expf(tsc5 - mx) : 0.f;
    const float isum = 1.0f / (e0 + e1 + e2 + e3 + e4 + e5);
    tw[0] = e0 * isum * tinv0; tw[1] = e1 * isum * tinv1; tw[2] = e2 * isum * tinv2;
    tw[3] = e3 * isum * tinv3; tw[4] = e4 * isum * tinv4; tw[5] = e5 * isum * tinv5;
  }
  __syncthreads();
  float4 a0 = make_float4(0,0,0,0), a1 = make_float4(0,0,0,0), a2 = make_float4(0,0,0,0);
  #define ACC_M(M_IDX) \
    if (M_IDX < M) { \
      const float w = tw[M_IDX]; \
      const float4* sr = reinterpret_cast<const float4*>(st.p[M_IDX] + size_t(t) * 2304); \
      const float4 v0 = sr[tid], v1 = sr[tid + 192], v2 = sr[tid + 384]; \
      a0.x += w*v0.x; a0.y += w*v0.y; a0.z += w*v0.z; a0.w += w*v0.w; \
      a1.x += w*v1.x; a1.y += w*v1.y; a1.z += w*v1.z; a1.w += w*v1.w; \
      a2.x += w*v2.x; a2.y += w*v2.y; a2.z += w*v2.z; a2.w += w*v2.w; \
    }
  ACC_M(0); ACC_M(1); ACC_M(2); ACC_M(3); ACC_M(4); ACC_M(5);
  #undef ACC_M
  if (post_norm_w) {
    const float ss = block_sum_6w(
        (a0.x*a0.x + a0.y*a0.y + a0.z*a0.z + a0.w*a0.w) +
        (a1.x*a1.x + a1.y*a1.y + a1.z*a1.z + a1.w*a1.w) +
        (a2.x*a2.x + a2.y*a2.y + a2.z*a2.z + a2.w*a2.w), sh);
    const float inv = rsqrtf(ss / 2304.0f + eps);
    a0.x *= inv; a0.y *= inv; a0.z *= inv; a0.w *= inv;
    a1.x *= inv; a1.y *= inv; a1.z *= inv; a1.w *= inv;
    a2.x *= inv; a2.y *= inv; a2.z *= inv; a2.w *= inv;
    if (post_w_f32) {
      const float4* wf = reinterpret_cast<const float4*>(post_norm_w);
      const float4 w0 = wf[tid], w1 = wf[tid + 192], w2 = wf[tid + 384];
      a0.x *= w0.x; a0.y *= w0.y; a0.z *= w0.z; a0.w *= w0.w;
      a1.x *= w1.x; a1.y *= w1.y; a1.z *= w1.z; a1.w *= w1.w;
      a2.x *= w2.x; a2.y *= w2.y; a2.z *= w2.z; a2.w *= w2.w;
    } else {
      const uint2* wb = reinterpret_cast<const uint2*>(post_norm_w);
      const uint2 u0 = wb[tid], u1 = wb[tid + 192], u2 = wb[tid + 384];
      a0.x *= ink2_bf16_lo(u0.x); a0.y *= ink2_bf16_hi(u0.x); a0.z *= ink2_bf16_lo(u0.y); a0.w *= ink2_bf16_hi(u0.y);
      a1.x *= ink2_bf16_lo(u1.x); a1.y *= ink2_bf16_hi(u1.x); a1.z *= ink2_bf16_lo(u1.y); a1.w *= ink2_bf16_hi(u1.y);
      a2.x *= ink2_bf16_lo(u2.x); a2.y *= ink2_bf16_hi(u2.x); a2.z *= ink2_bf16_lo(u2.y); a2.w *= ink2_bf16_hi(u2.y);
    }
  }
  float4* dst4 = reinterpret_cast<float4*>(out + (size_t(q_idx) * size_t(T) + size_t(t)) * 2304);
  dst4[tid] = a0; dst4[tid + 192] = a1; dst4[tid + 384] = a2;
}

__global__ void k_attn_res(Ptrs6 st, int M, uint32_t norm_mask, const void* queries, bool q_f32, int Q, float* out,
                           int T, int H, float eps, float scale, const void* post_norm_w, bool post_w_f32) {
  __shared__ float sh[32], sh_d[6][4][8], tw[6][4];
  const int t = blockIdx.x, tid = threadIdx.x, ntg = blockDim.x;
  const int sg = tid >> 5, lane = tid & 31;
  if (H == 2304 && ntg == 192) {
    float4 qv[4][3];
    for (int q = 0; q < Q; ++q) {
      qv[q][0] = load_q4(queries, q_f32, q, 2304, tid);
      qv[q][1] = load_q4(queries, q_f32, q, 2304, tid + 192);
      qv[q][2] = load_q4(queries, q_f32, q, 2304, tid + 384);
    }
    float tinv_loc[6];
    for (int m = 0; m < M; ++m) {
      const float4* sr = reinterpret_cast<const float4*>(st.p[m] + size_t(t) * 2304);
      const float4 v0 = sr[tid], v1 = sr[tid + 192], v2 = sr[tid + 384];
      float inv = 1.0f;
      if ((norm_mask & (1u << m)) == 0u) {
        const float ss = block_sum_6w(
            (v0.x*v0.x + v0.y*v0.y + v0.z*v0.z + v0.w*v0.w) +
            (v1.x*v1.x + v1.y*v1.y + v1.z*v1.z + v1.w*v1.w) +
            (v2.x*v2.x + v2.y*v2.y + v2.z*v2.z + v2.w*v2.w), sh);
        inv = rsqrtf(ss / 2304.0f + eps);
      }
      tinv_loc[m] = inv;
      for (int q = 0; q < Q; ++q) {
        float dot = ((v0.x*qv[q][0].x + v0.y*qv[q][0].y + v0.z*qv[q][0].z + v0.w*qv[q][0].w) +
                     (v1.x*qv[q][1].x + v1.y*qv[q][1].y + v1.z*qv[q][1].z + v1.w*qv[q][1].w) +
                     (v2.x*qv[q][2].x + v2.y*qv[q][2].y + v2.z*qv[q][2].z + v2.w*qv[q][2].w)) * inv;
        dot = warp_sum(dot);
        if (lane == 0) sh_d[m][q][sg] = dot;
      }
    }
    __syncthreads();
    if (tid < Q) {
      float tsc[6], mx = -INFINITY, exps[6], sum = 0.0f;
      for (int m = 0; m < M; ++m) {
        tsc[m] = (sh_d[m][tid][0]+sh_d[m][tid][1]+sh_d[m][tid][2]+sh_d[m][tid][3]+sh_d[m][tid][4]+sh_d[m][tid][5]) * scale;
        mx = fmaxf(mx, tsc[m]);
      }
      for (int m = 0; m < M; ++m) { exps[m] = expf(tsc[m] - mx); sum += exps[m]; }
      const float isum = 1.0f / sum;
      for (int m = 0; m < M; ++m) tw[m][tid] = exps[m] * isum * tinv_loc[m];
    }
    __syncthreads();
    float4 acc0[4], acc1[4], acc2[4];
    for (int q = 0; q < Q; ++q) {
      acc0[q] = make_float4(0,0,0,0); acc1[q] = make_float4(0,0,0,0); acc2[q] = make_float4(0,0,0,0);
    }
    for (int m = 0; m < M; ++m) {
      const float4* sr = reinterpret_cast<const float4*>(st.p[m] + size_t(t) * 2304);
      const float4 v0 = sr[tid], v1 = sr[tid + 192], v2 = sr[tid + 384];
      for (int q = 0; q < Q; ++q) {
        const float w = tw[m][q];
        acc0[q].x += w*v0.x; acc0[q].y += w*v0.y; acc0[q].z += w*v0.z; acc0[q].w += w*v0.w;
        acc1[q].x += w*v1.x; acc1[q].y += w*v1.y; acc1[q].z += w*v1.z; acc1[q].w += w*v1.w;
        acc2[q].x += w*v2.x; acc2[q].y += w*v2.y; acc2[q].z += w*v2.z; acc2[q].w += w*v2.w;
      }
    }
    for (int q = 0; q < Q; ++q) {
      float4* d4 = reinterpret_cast<float4*>(out + (size_t(q) * size_t(T) + size_t(t)) * 2304);
      d4[tid] = acc0[q]; d4[tid + 192] = acc1[q]; d4[tid + 384] = acc2[q];
    }
    return;
  }

  __shared__ float tinv[6], tsc[6][4];
  float qv[4][24];
  for (int q = 0; q < Q; ++q) {
    int k = 0;
    for (int c = tid; c < H; c += ntg, ++k) {
      const size_t idx = size_t(q) * size_t(H) + size_t(c);
      qv[q][k] = q_f32 ? static_cast<const float*>(queries)[idx]
                       : __bfloat162float(static_cast<const __nv_bfloat16*>(queries)[idx]);
    }
  }
  for (int m = 0; m < M; ++m) {
    const float* sr = st.p[m] + size_t(t) * size_t(H);
    const bool normed = (norm_mask & (1u << m)) != 0u;
    float sv[24], ss = 0.0f;
    int k = 0;
    for (int c = tid; c < H; c += ntg, ++k) { const float v = sr[c]; sv[k] = v; if (!normed) ss += v * v; }
    float inv = 1.0f;
    if (!normed) { ss = block_sum(ss, sh); inv = rsqrtf(ss / float(H) + eps); }
    if (tid == 0) tinv[m] = inv;
    for (int q = 0; q < Q; ++q) {
      float dot = 0.0f;
      for (int kk = 0; kk < k; ++kk) dot += (sv[kk] * inv) * qv[q][kk];
      dot = block_sum(dot, sh);
      if (tid == 0) tsc[m][q] = dot * scale;
    }
  }
  __syncthreads();
  if (tid < Q) {
    float mx = -INFINITY, exps[6], sum = 0.0f;
    for (int m = 0; m < M; ++m) mx = fmaxf(mx, tsc[m][tid]);
    for (int m = 0; m < M; ++m) { exps[m] = expf(tsc[m][tid] - mx); sum += exps[m]; }
    const float isum = 1.0f / sum;
    for (int m = 0; m < M; ++m) tw[m][tid] = exps[m] * isum * tinv[m];
  }
  __syncthreads();
  if (Q == 1 && post_norm_w != nullptr) {
    float acc_v[24], ss = 0.0f;
    int kk = 0;
    for (int c = tid; c < H; c += ntg, ++kk) {
      float a = 0.0f;
      for (int m = 0; m < M; ++m) a += tw[m][0] * st.p[m][size_t(t) * size_t(H) + size_t(c)];
      acc_v[kk] = a; ss += a * a;
    }
    ss = block_sum(ss, sh);
    const float inv = rsqrtf(ss / float(H) + eps);
    kk = 0;
    for (int c = tid; c < H; c += ntg, ++kk) {
      const float pw = post_w_f32 ? static_cast<const float*>(post_norm_w)[c]
                                  : __bfloat162float(static_cast<const __nv_bfloat16*>(post_norm_w)[c]);
      out[size_t(t) * size_t(H) + size_t(c)] = acc_v[kk] * inv * pw;
    }
    return;
  }
  for (int c = tid; c < H; c += ntg) {
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int m = 0; m < M; ++m) {
      const float kv = st.p[m][size_t(t) * size_t(H) + size_t(c)];
      for (int q = 0; q < Q; ++q) acc[q] += tw[m][q] * kv;
    }
    for (int q = 0; q < Q; ++q) out[(size_t(q) * size_t(T) + size_t(t)) * size_t(H) + size_t(c)] = acc[q];
  }
}

// ---- 4. Cross-Pass MessageGate (Multi-CTA Vectorized / Batch-x3 / Tensor Core) ----
__global__ void k_msg_prep(const float* h, const float* m, float* nhm_f32, __nv_bfloat16* nhm_bf16,
                           int H, float eps) {
  __shared__ float sh[32];
  const int t = blockIdx.x, tid = threadIdx.x, ntg = blockDim.x, H4 = H >> 2;
  const float4* h4 = reinterpret_cast<const float4*>(h + size_t(t) * size_t(H));
  const float4* m4 = reinterpret_cast<const float4*>(m + size_t(t) * size_t(H));
  float4 hs[6], ms[6];
  float ssh = 0.0f, ssm = 0.0f;
  int k = 0;
  for (int c4 = tid; c4 < H4; c4 += ntg, ++k) {
    const float4 hv = h4[c4], mv = m4[c4];
    hs[k] = hv; ms[k] = mv;
    ssh += hv.x * hv.x + hv.y * hv.y + hv.z * hv.z + hv.w * hv.w;
    ssm += mv.x * mv.x + mv.y * mv.y + mv.z * mv.z + mv.w * mv.w;
  }
  ssh = block_sum(ssh, sh);
  ssm = block_sum(ssm, sh);
  const float invh = rsqrtf(ssh / float(H) + eps);
  const float invm = rsqrtf(ssm / float(H) + eps);

  if (nhm_f32) {
    float4* dst_h = reinterpret_cast<float4*>(nhm_f32 + size_t(t) * size_t(2 * H));
    float4* dst_m = reinterpret_cast<float4*>(nhm_f32 + size_t(t) * size_t(2 * H) + size_t(H));
    k = 0;
    for (int c4 = tid; c4 < H4; c4 += ntg, ++k) {
      dst_h[c4] = make_float4(hs[k].x * invh, hs[k].y * invh, hs[k].z * invh, hs[k].w * invh);
      dst_m[c4] = make_float4(ms[k].x * invm, ms[k].y * invm, ms[k].z * invm, ms[k].w * invm);
    }
  }
  if (nhm_bf16) {
    __nv_bfloat162* dst_h = reinterpret_cast<__nv_bfloat162*>(nhm_bf16 + size_t(t) * size_t(2 * H));
    __nv_bfloat162* dst_m = reinterpret_cast<__nv_bfloat162*>(nhm_bf16 + size_t(t) * size_t(2 * H) + size_t(H));
    k = 0;
    for (int c4 = tid; c4 < H4; c4 += ntg, ++k) {
      dst_h[c4 * 2 + 0] = __float22bfloat162_rn(make_float2(hs[k].x * invh, hs[k].y * invh));
      dst_h[c4 * 2 + 1] = __float22bfloat162_rn(make_float2(hs[k].z * invh, hs[k].w * invh));
      dst_m[c4 * 2 + 0] = __float22bfloat162_rn(make_float2(ms[k].x * invm, ms[k].y * invm));
      dst_m[c4 * 2 + 1] = __float22bfloat162_rn(make_float2(ms[k].z * invm, ms[k].w * invm));
    }
  }
}

template <int MC>
__global__ void k_msg_down_tm(const float* __restrict__ nhm_f32, const __nv_bfloat16* __restrict__ down_w,
                              float* __restrict__ g_f32, int H, int R) {
  __shared__ float sh[MC][4];
  const int r = blockIdx.x, tid = threadIdx.x, ntg = blockDim.x;
  const int sg = tid >> 5, lane = tid & 31, H8 = H >> 3;
  const size_t row_off = size_t(r) * size_t(2 * H);
  const uint4* d0p = reinterpret_cast<const uint4*>(down_w + row_off);
  const uint4* d1p = reinterpret_cast<const uint4*>(down_w + row_off + size_t(H));
  float acc[MC];
  #pragma unroll
  for (int m = 0; m < MC; ++m) acc[m] = 0.0f;
  for (int c8 = tid; c8 < H8; c8 += ntg) {
    const uint4 u0 = __ldg(d0p + c8), u1 = __ldg(d1p + c8);
    const float w0=ink2_bf16_lo(u0.x), w1=ink2_bf16_hi(u0.x), w2=ink2_bf16_lo(u0.y), w3=ink2_bf16_hi(u0.y);
    const float w4=ink2_bf16_lo(u0.z), w5=ink2_bf16_hi(u0.z), w6=ink2_bf16_lo(u0.w), w7=ink2_bf16_hi(u0.w);
    const float v0=ink2_bf16_lo(u1.x), v1=ink2_bf16_hi(u1.x), v2=ink2_bf16_lo(u1.y), v3=ink2_bf16_hi(u1.y);
    const float v4=ink2_bf16_lo(u1.z), v5=ink2_bf16_hi(u1.z), v6=ink2_bf16_lo(u1.w), v7=ink2_bf16_hi(u1.w);
    #pragma unroll
    for (int m = 0; m < MC; ++m) {
      const float4* nh = reinterpret_cast<const float4*>(nhm_f32 + size_t(m) * size_t(2 * H));
      const float4* nm = reinterpret_cast<const float4*>(nhm_f32 + size_t(m) * size_t(2 * H) + size_t(H));
      const float4 h0 = __ldg(nh + c8 * 2), h1 = __ldg(nh + c8 * 2 + 1);
      const float4 m0 = __ldg(nm + c8 * 2), m1 = __ldg(nm + c8 * 2 + 1);
      acc[m] += (h0.x*w0 + h0.y*w1 + h0.z*w2 + h0.w*w3 + h1.x*w4 + h1.y*w5 + h1.z*w6 + h1.w*w7) +
                (m0.x*v0 + m0.y*v1 + m0.z*v2 + m0.w*v3 + m1.x*v4 + m1.y*v5 + m1.z*v6 + m1.w*v7);
    }
  }
  #pragma unroll
  for (int m = 0; m < MC; ++m) {
    const float s = warp_sum(acc[m]);
    if (lane == 0) sh[m][sg] = s;
  }
  __syncthreads();
  if (sg == 0 && lane < MC) {
    g_f32[size_t(lane) * size_t(R) + size_t(r)] = sh[lane][0] + sh[lane][1] + sh[lane][2] + sh[lane][3];
  }
}

__global__ void k_msg_down(const float* nhm_f32, const __nv_bfloat16* down_w, float* g_f32, int T, int H, int R) {
  __shared__ float sh[32];
  const int r = blockIdx.x, tid = threadIdx.x, ntg = blockDim.x;
  const size_t row_off = size_t(r) * size_t(2 * H);
  if (T == 1 && (H & 7) == 0) {
    const int H8 = H >> 3;
    const float4* nh = reinterpret_cast<const float4*>(nhm_f32);
    const float4* nm = reinterpret_cast<const float4*>(nhm_f32 + size_t(H));
    const uint4* d0p = reinterpret_cast<const uint4*>(down_w + row_off);
    const uint4* d1p = reinterpret_cast<const uint4*>(down_w + row_off + size_t(H));
    float acc = 0.0f;
    for (int c8 = tid; c8 < H8; c8 += ntg) {
      const uint4 u0 = __ldg(d0p + c8), u1 = __ldg(d1p + c8);
      const float4 h0 = nh[c8 * 2 + 0], h1 = nh[c8 * 2 + 1];
      const float4 m0 = nm[c8 * 2 + 0], m1 = nm[c8 * 2 + 1];
      acc += h0.x * ink2_bf16_lo(u0.x) + h0.y * ink2_bf16_hi(u0.x) +
             h0.z * ink2_bf16_lo(u0.y) + h0.w * ink2_bf16_hi(u0.y) +
             h1.x * ink2_bf16_lo(u0.z) + h1.y * ink2_bf16_hi(u0.z) +
             h1.z * ink2_bf16_lo(u0.w) + h1.w * ink2_bf16_hi(u0.w);
      acc += m0.x * ink2_bf16_lo(u1.x) + m0.y * ink2_bf16_hi(u1.x) +
             m0.z * ink2_bf16_lo(u1.y) + m0.w * ink2_bf16_hi(u1.y) +
             m1.x * ink2_bf16_lo(u1.z) + m1.y * ink2_bf16_hi(u1.z) +
             m1.z * ink2_bf16_lo(u1.w) + m1.w * ink2_bf16_hi(u1.w);
    }
    acc = block_sum(acc, sh);
    if (tid == 0) g_f32[size_t(r)] = acc;
    return;
  }
  for (int t = 0; t < T; ++t) {
    const float4* nh = reinterpret_cast<const float4*>(nhm_f32 + size_t(t) * size_t(2 * H));
    const float4* nm = reinterpret_cast<const float4*>(nhm_f32 + size_t(t) * size_t(2 * H) + size_t(H));
    float acc = 0.0f;
    if ((H & 7) == 0) {
      const int H8 = H >> 3;
      const uint4* d0p = reinterpret_cast<const uint4*>(down_w + row_off);
      const uint4* d1p = reinterpret_cast<const uint4*>(down_w + row_off + size_t(H));
      for (int c8 = tid; c8 < H8; c8 += ntg) {
        const uint4 u0 = __ldg(d0p + c8), u1 = __ldg(d1p + c8);
        const float4 h0 = nh[c8 * 2 + 0], h1 = nh[c8 * 2 + 1];
        const float4 m0 = nm[c8 * 2 + 0], m1 = nm[c8 * 2 + 1];
        acc += h0.x * ink2_bf16_lo(u0.x) + h0.y * ink2_bf16_hi(u0.x) +
               h0.z * ink2_bf16_lo(u0.y) + h0.w * ink2_bf16_hi(u0.y) +
               h1.x * ink2_bf16_lo(u0.z) + h1.y * ink2_bf16_hi(u0.z) +
               h1.z * ink2_bf16_lo(u0.w) + h1.w * ink2_bf16_hi(u0.w);
        acc += m0.x * ink2_bf16_lo(u1.x) + m0.y * ink2_bf16_hi(u1.x) +
               m0.z * ink2_bf16_lo(u1.y) + m0.w * ink2_bf16_hi(u1.y) +
               m1.x * ink2_bf16_lo(u1.z) + m1.y * ink2_bf16_hi(u1.z) +
               m1.z * ink2_bf16_lo(u1.w) + m1.w * ink2_bf16_hi(u1.w);
      }
    } else {
      for (int c = tid; c < H; c += ntg) {
        const float hv = reinterpret_cast<const float*>(nh)[c];
        const float mv = reinterpret_cast<const float*>(nm)[c];
        acc += hv * __bfloat162float(down_w[row_off + c]) + mv * __bfloat162float(down_w[row_off + H + c]);
      }
    }
    acc = block_sum(acc, sh);
    if (tid == 0) g_f32[size_t(t) * size_t(R) + size_t(r)] = acc;
  }
}

__global__ void k_msg_up_blend(const float* h, const float* m, const float* g_f32, const __nv_bfloat16* forget_w,
                               const __nv_bfloat16* gain_w, float* out, int H, int R) {
  __shared__ float sg_sh[256];
  const int tid = threadIdx.x, t = blockIdx.y;
  for (int r = tid; r < R; r += blockDim.x) sg_sh[r] = g_f32[size_t(t) * size_t(R) + size_t(r)];
  __syncthreads();
  if (R == 64) {
    const int c_local = tid >> 3, sub = tid & 7, c = blockIdx.x * 16 + c_local;
    if (c >= H) return;
    const size_t off = size_t(c) * 64 + size_t(sub) * 8;
    const uint4 uf = __ldg(reinterpret_cast<const uint4*>(forget_w + off));
    const uint4 ug = __ldg(reinterpret_cast<const uint4*>(gain_w + off));
    const float4 g0 = *reinterpret_cast<const float4*>(sg_sh + size_t(sub) * 8 + 0);
    const float4 g1 = *reinterpret_cast<const float4*>(sg_sh + size_t(sub) * 8 + 4);
    float df = g0.x * ink2_bf16_lo(uf.x) + g0.y * ink2_bf16_hi(uf.x) +
               g0.z * ink2_bf16_lo(uf.y) + g0.w * ink2_bf16_hi(uf.y) +
               g1.x * ink2_bf16_lo(uf.z) + g1.y * ink2_bf16_hi(uf.z) +
               g1.z * ink2_bf16_lo(uf.w) + g1.w * ink2_bf16_hi(uf.w);
    float dg = g0.x * ink2_bf16_lo(ug.x) + g0.y * ink2_bf16_hi(ug.x) +
               g0.z * ink2_bf16_lo(ug.y) + g0.w * ink2_bf16_hi(ug.y) +
               g1.x * ink2_bf16_lo(ug.z) + g1.y * ink2_bf16_hi(ug.z) +
               g1.z * ink2_bf16_lo(ug.w) + g1.w * ink2_bf16_hi(ug.w);
    for (int o = 4; o > 0; o >>= 1) {
      df += __shfl_xor_sync(0xffffffffu, df, o);
      dg += __shfl_xor_sync(0xffffffffu, dg, o);
    }
    if (sub == 0) {
      const size_t ioff = size_t(t) * size_t(H) + size_t(c);
      out[ioff] = (1.0f - tanhf(df)) * h[ioff] + tanhf(dg) * m[ioff];
    }
    return;
  }
  const int c = blockIdx.x * 4 + (tid >> 5), lane = tid & 31;
  if (c >= H) return;
  const size_t off = size_t(c) * size_t(R);
  float df = 0.0f, dg = 0.0f;
  for (int r = lane; r < R; r += 32) {
    df += sg_sh[r] * __bfloat162float(forget_w[off + r]);
    dg += sg_sh[r] * __bfloat162float(gain_w[off + r]);
  }
  df = warp_sum(df); dg = warp_sum(dg);
  if (lane == 0) {
    const size_t ioff = size_t(t) * size_t(H) + size_t(c);
    out[ioff] = (1.0f - tanhf(df)) * h[ioff] + tanhf(dg) * m[ioff];
  }
}

struct MsgItem3 {
  const float* h[3];
  const float* m[3];
  const __nv_bfloat16* dw[3];
  const __nv_bfloat16* fw[3];
  const __nv_bfloat16* gw[3];
  float* out[3];
};

__global__ void k_msg_prep_x3(MsgItem3 items, float* nhm3_f32, int T, int H, float eps) {
  __shared__ float sh[32];
  const int t = blockIdx.x, s = blockIdx.y, tid = threadIdx.x, ntg = blockDim.x, H4 = H >> 2;
  const float4* h4 = reinterpret_cast<const float4*>(items.h[s] + size_t(t) * size_t(H));
  const float4* m4 = reinterpret_cast<const float4*>(items.m[s] + size_t(t) * size_t(H));
  float4 hs[6], ms[6];
  float ssh = 0.0f, ssm = 0.0f;
  int k = 0;
  for (int c4 = tid; c4 < H4; c4 += ntg, ++k) {
    const float4 hv = h4[c4], mv = m4[c4];
    hs[k] = hv; ms[k] = mv;
    ssh += hv.x * hv.x + hv.y * hv.y + hv.z * hv.z + hv.w * hv.w;
    ssm += mv.x * mv.x + mv.y * mv.y + mv.z * mv.z + mv.w * mv.w;
  }
  ssh = block_sum(ssh, sh);
  ssm = block_sum(ssm, sh);
  const float invh = rsqrtf(ssh / float(H) + eps);
  const float invm = rsqrtf(ssm / float(H) + eps);
  float* base = nhm3_f32 + (size_t(s) * size_t(T) + size_t(t)) * size_t(2 * H);
  float4* dst_h = reinterpret_cast<float4*>(base);
  float4* dst_m = reinterpret_cast<float4*>(base + size_t(H));
  k = 0;
  for (int c4 = tid; c4 < H4; c4 += ntg, ++k) {
    dst_h[c4] = make_float4(hs[k].x * invh, hs[k].y * invh, hs[k].z * invh, hs[k].w * invh);
    dst_m[c4] = make_float4(ms[k].x * invm, ms[k].y * invm, ms[k].z * invm, ms[k].w * invm);
  }
}

template <int MC>
__global__ void k_msg_down_x3_tm(MsgItem3 items, const float* __restrict__ nhm3_f32, float* __restrict__ g3_f32,
                                 int H, int R) {
  __shared__ float sh[MC][4];
  const int r = blockIdx.x, s = blockIdx.y, tid = threadIdx.x, ntg = blockDim.x;
  const int sg = tid >> 5, lane = tid & 31, H8 = H >> 3;
  const __nv_bfloat16* down_w = items.dw[s];
  const size_t row_off = size_t(r) * size_t(2 * H);
  const uint4* d0p = reinterpret_cast<const uint4*>(down_w + row_off);
  const uint4* d1p = reinterpret_cast<const uint4*>(down_w + row_off + size_t(H));
  float acc[MC];
  #pragma unroll
  for (int m = 0; m < MC; ++m) acc[m] = 0.0f;
  for (int c8 = tid; c8 < H8; c8 += ntg) {
    const uint4 u0 = __ldg(d0p + c8), u1 = __ldg(d1p + c8);
    const float w0=ink2_bf16_lo(u0.x), w1=ink2_bf16_hi(u0.x), w2=ink2_bf16_lo(u0.y), w3=ink2_bf16_hi(u0.y);
    const float w4=ink2_bf16_lo(u0.z), w5=ink2_bf16_hi(u0.z), w6=ink2_bf16_lo(u0.w), w7=ink2_bf16_hi(u0.w);
    const float v0=ink2_bf16_lo(u1.x), v1=ink2_bf16_hi(u1.x), v2=ink2_bf16_lo(u1.y), v3=ink2_bf16_hi(u1.y);
    const float v4=ink2_bf16_lo(u1.z), v5=ink2_bf16_hi(u1.z), v6=ink2_bf16_lo(u1.w), v7=ink2_bf16_hi(u1.w);
    #pragma unroll
    for (int m = 0; m < MC; ++m) {
      const float* base = nhm3_f32 + (size_t(s) * size_t(MC) + size_t(m)) * size_t(2 * H);
      const float4* nh = reinterpret_cast<const float4*>(base);
      const float4* nm = reinterpret_cast<const float4*>(base + size_t(H));
      const float4 h0 = __ldg(nh + c8 * 2), h1 = __ldg(nh + c8 * 2 + 1);
      const float4 m0 = __ldg(nm + c8 * 2), m1 = __ldg(nm + c8 * 2 + 1);
      acc[m] += (h0.x*w0 + h0.y*w1 + h0.z*w2 + h0.w*w3 + h1.x*w4 + h1.y*w5 + h1.z*w6 + h1.w*w7) +
                (m0.x*v0 + m0.y*v1 + m0.z*v2 + m0.w*v3 + m1.x*v4 + m1.y*v5 + m1.z*v6 + m1.w*v7);
    }
  }
  #pragma unroll
  for (int m = 0; m < MC; ++m) {
    const float sv = warp_sum(acc[m]);
    if (lane == 0) sh[m][sg] = sv;
  }
  __syncthreads();
  if (sg == 0 && lane < MC) {
    g3_f32[(size_t(s) * size_t(MC) + size_t(lane)) * size_t(R) + size_t(r)] =
        sh[lane][0] + sh[lane][1] + sh[lane][2] + sh[lane][3];
  }
}

__global__ void k_msg_down_x3(MsgItem3 items, const float* nhm3_f32, float* g3_f32, int T, int H, int R) {
  __shared__ float sh[32];
  const int r = blockIdx.x, s = blockIdx.y, tid = threadIdx.x, ntg = blockDim.x;
  const __nv_bfloat16* down_w = items.dw[s];
  const size_t row_off = size_t(r) * size_t(2 * H);
  const int H8 = H >> 3;
  const uint4* d0p = reinterpret_cast<const uint4*>(down_w + row_off);
  const uint4* d1p = reinterpret_cast<const uint4*>(down_w + row_off + size_t(H));
  for (int t = 0; t < T; ++t) {
    const float* base = nhm3_f32 + (size_t(s) * size_t(T) + size_t(t)) * size_t(2 * H);
    const float4* nh = reinterpret_cast<const float4*>(base);
    const float4* nm = reinterpret_cast<const float4*>(base + size_t(H));
    float acc = 0.0f;
    for (int c8 = tid; c8 < H8; c8 += ntg) {
      const uint4 u0 = __ldg(d0p + c8), u1 = __ldg(d1p + c8);
      const float4 h0 = nh[c8 * 2 + 0], h1 = nh[c8 * 2 + 1];
      const float4 m0 = nm[c8 * 2 + 0], m1 = nm[c8 * 2 + 1];
      acc += h0.x * ink2_bf16_lo(u0.x) + h0.y * ink2_bf16_hi(u0.x) +
             h0.z * ink2_bf16_lo(u0.y) + h0.w * ink2_bf16_hi(u0.y) +
             h1.x * ink2_bf16_lo(u0.z) + h1.y * ink2_bf16_hi(u0.z) +
             h1.z * ink2_bf16_lo(u0.w) + h1.w * ink2_bf16_hi(u0.w);
      acc += m0.x * ink2_bf16_lo(u1.x) + m0.y * ink2_bf16_hi(u1.x) +
             m0.z * ink2_bf16_lo(u1.y) + m0.w * ink2_bf16_hi(u1.y) +
             m1.x * ink2_bf16_lo(u1.z) + m1.y * ink2_bf16_hi(u1.z) +
             m1.z * ink2_bf16_lo(u1.w) + m1.w * ink2_bf16_hi(u1.w);
    }
    acc = block_sum(acc, sh);
    if (tid == 0) g3_f32[(size_t(s) * size_t(T) + size_t(t)) * size_t(R) + size_t(r)] = acc;
  }
}

__global__ void k_msg_up_blend_x3(MsgItem3 items, const float* g3_f32, int T, int H, int R) {
  __shared__ float sg_sh[256];
  const int tid = threadIdx.x, t = blockIdx.y, s = blockIdx.z;
  const float* g_row = g3_f32 + (size_t(s) * size_t(T) + size_t(t)) * size_t(R);
  for (int r = tid; r < R; r += blockDim.x) sg_sh[r] = g_row[r];
  __syncthreads();
  const float* h = items.h[s];
  const float* m = items.m[s];
  float* out = items.out[s];
  const __nv_bfloat16* forget_w = items.fw[s];
  const __nv_bfloat16* gain_w = items.gw[s];
  if (R == 64) {
    const int c_local = tid >> 3, sub = tid & 7, c = blockIdx.x * 16 + c_local;
    if (c >= H) return;
    const size_t off = size_t(c) * 64 + size_t(sub) * 8;
    const uint4 uf = __ldg(reinterpret_cast<const uint4*>(forget_w + off));
    const uint4 ug = __ldg(reinterpret_cast<const uint4*>(gain_w + off));
    const float4 g0 = *reinterpret_cast<const float4*>(sg_sh + size_t(sub) * 8 + 0);
    const float4 g1 = *reinterpret_cast<const float4*>(sg_sh + size_t(sub) * 8 + 4);
    float df = g0.x * ink2_bf16_lo(uf.x) + g0.y * ink2_bf16_hi(uf.x) +
               g0.z * ink2_bf16_lo(uf.y) + g0.w * ink2_bf16_hi(uf.y) +
               g1.x * ink2_bf16_lo(uf.z) + g1.y * ink2_bf16_hi(uf.z) +
               g1.z * ink2_bf16_lo(uf.w) + g1.w * ink2_bf16_hi(uf.w);
    float dg = g0.x * ink2_bf16_lo(ug.x) + g0.y * ink2_bf16_hi(ug.x) +
               g0.z * ink2_bf16_lo(ug.y) + g0.w * ink2_bf16_hi(ug.y) +
               g1.x * ink2_bf16_lo(ug.z) + g1.y * ink2_bf16_hi(ug.z) +
               g1.z * ink2_bf16_lo(ug.w) + g1.w * ink2_bf16_hi(ug.w);
    for (int o = 4; o > 0; o >>= 1) {
      df += __shfl_xor_sync(0xffffffffu, df, o);
      dg += __shfl_xor_sync(0xffffffffu, dg, o);
    }
    if (sub == 0) {
      const size_t ioff = size_t(t) * size_t(H) + size_t(c);
      out[ioff] = (1.0f - tanhf(df)) * h[ioff] + tanhf(dg) * m[ioff];
    }
    return;
  }
  const int c = blockIdx.x * 4 + (tid >> 5), lane = tid & 31;
  if (c >= H) return;
  const size_t off = size_t(c) * size_t(R);
  float df = 0.0f, dg = 0.0f;
  for (int r = lane; r < R; r += 32) {
    df += sg_sh[r] * __bfloat162float(forget_w[off + r]);
    dg += sg_sh[r] * __bfloat162float(gain_w[off + r]);
  }
  df = warp_sum(df); dg = warp_sum(dg);
  if (lane == 0) {
    const size_t ioff = size_t(t) * size_t(H) + size_t(c);
    out[ioff] = (1.0f - tanhf(df)) * h[ioff] + tanhf(dg) * m[ioff];
  }
}

__global__ void k_msg_blend(const float* h, const float* m, const float* df, const float* dg, float* out, int n) {
  const int i4 = blockIdx.x * blockDim.x + threadIdx.x;
  const int n4 = n >> 2;
  if (i4 < n4) {
    const float4 hv = reinterpret_cast<const float4*>(h)[i4];
    const float4 mv = reinterpret_cast<const float4*>(m)[i4];
    const float4 fv = reinterpret_cast<const float4*>(df)[i4];
    const float4 gv = reinterpret_cast<const float4*>(dg)[i4];
    reinterpret_cast<float4*>(out)[i4] = make_float4(
        (1.0f - tanhf(fv.x)) * hv.x + tanhf(gv.x) * mv.x,
        (1.0f - tanhf(fv.y)) * hv.y + tanhf(gv.y) * mv.y,
        (1.0f - tanhf(fv.z)) * hv.z + tanhf(gv.z) * mv.z,
        (1.0f - tanhf(fv.w)) * hv.w + tanhf(gv.w) * mv.w);
    return;
  }
  const int i = (n4 << 2) + (i4 - n4);
  if (i < n) out[i] = (1.0f - tanhf(df[i])) * h[i] + tanhf(dg[i]) * m[i];
}

// ---- 5. Linear Projections (SMEM-free __ldg MV for M=1..8, cuBLAS TC for M>32) ----
struct SegSpec6 {
  float* d0; float* d1; float* d2; float* d3; float* d4; float* d5;
  int s0; int s1; int s2; int s3; int s4; int s5;
  int r0; int r1; int r2; int r3; int r4; int r5;
  int n_segs;
  int total_rows;
};

__device__ __forceinline__ float* seg_ptr(const SegSpec6& g, int n, int& local_n, int& seg_rows) {
  if (g.n_segs > 5 && n >= g.s5) { local_n = n - g.s5; seg_rows = g.r5; return g.d5; }
  if (g.n_segs > 4 && n >= g.s4) { local_n = n - g.s4; seg_rows = g.r4; return g.d4; }
  if (g.n_segs > 3 && n >= g.s3) { local_n = n - g.s3; seg_rows = g.r3; return g.d3; }
  if (g.n_segs > 2 && n >= g.s2) { local_n = n - g.s2; seg_rows = g.r2; return g.d2; }
  if (g.n_segs > 1 && n >= g.s1) { local_n = n - g.s1; seg_rows = g.r1; return g.d1; }
  local_n = n; seg_rows = g.r0; return g.d0;
}

__global__ void k_bf16_mv_cta_row(const float* x, const __nv_bfloat16* w, float* y, int N, int K, bool add) {
  __shared__ float sh[32];
  const int n = blockIdx.x;
  if (n >= N) return;
  const int tid = threadIdx.x, K8 = K >> 3;
  const uint4* w16 = reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(w) + size_t(n) * size_t(K));
  const float4* x4 = reinterpret_cast<const float4*>(x);
  float acc = 0.0f;
  for (int k8 = tid; k8 < K8; k8 += 128) {
    const uint4 u = __ldg(w16 + k8);
    const float4 xv0 = x4[k8 * 2 + 0], xv1 = x4[k8 * 2 + 1];
    acc += xv0.x * ink2_bf16_lo(u.x) + xv0.y * ink2_bf16_hi(u.x) +
           xv0.z * ink2_bf16_lo(u.y) + xv0.w * ink2_bf16_hi(u.y) +
           xv1.x * ink2_bf16_lo(u.z) + xv1.y * ink2_bf16_hi(u.z) +
           xv1.z * ink2_bf16_lo(u.w) + xv1.w * ink2_bf16_hi(u.w);
  }
  acc = block_sum(acc, sh);
  if (tid == 0) y[n] = add ? (y[n] + acc) : acc;
}

__global__ void k_bf16_mv_m1_1row_4w(const float* x, const __nv_bfloat16* w, float* y, int N, int K, bool add) {
  __shared__ float sh[4];
  const int n = blockIdx.x;
  if (n >= N) return;
  const int tid = threadIdx.x, sg = tid >> 5, lane = tid & 31, K8 = K >> 3;
  const uint4* w0 = reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(w) + size_t(n) * size_t(K));
  const float4* x4 = reinterpret_cast<const float4*>(x);
  float acc = 0.0f;
  for (int k8 = tid; k8 < K8; k8 += 128) {
    const float4 xv0 = x4[k8 * 2 + 0], xv1 = x4[k8 * 2 + 1];
    const uint4 u0 = __ldg(w0 + k8);
    acc += xv0.x * ink2_bf16_lo(u0.x) + xv0.y * ink2_bf16_hi(u0.x) +
           xv0.z * ink2_bf16_lo(u0.y) + xv0.w * ink2_bf16_hi(u0.y) +
           xv1.x * ink2_bf16_lo(u0.z) + xv1.y * ink2_bf16_hi(u0.z) +
           xv1.z * ink2_bf16_lo(u0.w) + xv1.w * ink2_bf16_hi(u0.w);
  }
  acc = warp_sum(acc);
  if (lane == 0) sh[sg] = acc;
  __syncthreads();
  if (sg == 0 && lane < 4) {
    float v = sh[lane];
    v += __shfl_xor_sync(0xfu, v, 2);
    v += __shfl_xor_sync(0xfu, v, 1);
    if (lane == 0) y[n] = add ? (y[n] + v) : v;
  }
}

__global__ void k_bf16_mv_multi_m1_1row_4w(const float* x, const __nv_bfloat16* w, SegSpec6 seg, int K) {
  __shared__ float sh[4];
  const int n = blockIdx.x;
  if (n >= seg.total_rows) return;
  const int tid = threadIdx.x, sg = tid >> 5, lane = tid & 31, K8 = K >> 3;
  const uint4* w0 = reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(w) + size_t(n) * size_t(K));
  const float4* x4 = reinterpret_cast<const float4*>(x);
  float acc = 0.0f;
  for (int k8 = tid; k8 < K8; k8 += 128) {
    const float4 xv0 = x4[k8 * 2 + 0], xv1 = x4[k8 * 2 + 1];
    const uint4 u0 = __ldg(w0 + k8);
    acc += xv0.x * ink2_bf16_lo(u0.x) + xv0.y * ink2_bf16_hi(u0.x) +
           xv0.z * ink2_bf16_lo(u0.y) + xv0.w * ink2_bf16_hi(u0.y) +
           xv1.x * ink2_bf16_lo(u0.z) + xv1.y * ink2_bf16_hi(u0.z) +
           xv1.z * ink2_bf16_lo(u0.w) + xv1.w * ink2_bf16_hi(u0.w);
  }
  acc = warp_sum(acc);
  if (lane == 0) sh[sg] = acc;
  __syncthreads();
  if (sg == 0 && lane < 4) {
    float v = sh[lane];
    v += __shfl_xor_sync(0xfu, v, 2);
    v += __shfl_xor_sync(0xfu, v, 1);
    if (lane == 0) {
      int ln, sr;
      float* dp = seg_ptr(seg, n, ln, sr);
      dp[ln] = v;
    }
  }
}

__global__ void k_bf16_mv_m1_2row(const float* x, const __nv_bfloat16* w, float* y, int N, int K, bool add) {
  const int n0 = (blockIdx.x * 4 + (threadIdx.x >> 5)) * 2;
  if (n0 >= N) return;
  const bool has1 = (n0 + 1) < N;
  const int lane = threadIdx.x & 31, K8 = K >> 3;
  const uint4* w0 = reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(w) + size_t(n0) * size_t(K));
  const uint4* w1 = has1 ? reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(w) + size_t(n0 + 1) * size_t(K)) : nullptr;
  const float4* x4 = reinterpret_cast<const float4*>(x);
  float acc0 = 0.0f, acc1 = 0.0f;
  for (int k8 = lane; k8 < K8; k8 += 32) {
    const float4 xv0 = x4[k8 * 2 + 0], xv1 = x4[k8 * 2 + 1];
    const uint4 u0 = __ldg(w0 + k8);
    acc0 += xv0.x * ink2_bf16_lo(u0.x) + xv0.y * ink2_bf16_hi(u0.x) +
            xv0.z * ink2_bf16_lo(u0.y) + xv0.w * ink2_bf16_hi(u0.y) +
            xv1.x * ink2_bf16_lo(u0.z) + xv1.y * ink2_bf16_hi(u0.z) +
            xv1.z * ink2_bf16_lo(u0.w) + xv1.w * ink2_bf16_hi(u0.w);
    if (has1) {
      const uint4 u1 = __ldg(w1 + k8);
      acc1 += xv0.x * ink2_bf16_lo(u1.x) + xv0.y * ink2_bf16_hi(u1.x) +
              xv0.z * ink2_bf16_lo(u1.y) + xv0.w * ink2_bf16_hi(u1.y) +
              xv1.x * ink2_bf16_lo(u1.z) + xv1.y * ink2_bf16_hi(u1.z) +
              xv1.z * ink2_bf16_lo(u1.w) + xv1.w * ink2_bf16_hi(u1.w);
    }
  }
  acc0 = warp_sum(acc0);
  if (has1) acc1 = warp_sum(acc1);
  if (lane == 0) {
    y[n0] = add ? (y[n0] + acc0) : acc0;
    if (has1) y[n0 + 1] = add ? (y[n0 + 1] + acc1) : acc1;
  }
}

template <int MC>
__global__ void k_router_mw_tm(const float* __restrict__ x, const __nv_bfloat16* __restrict__ w, float* __restrict__ y,
                               int N, int K, bool add) {
  __shared__ float sh_acc[MC][8];
  const int n = blockIdx.x, tid = threadIdx.x, sg = tid >> 5, lane = tid & 31, K8 = K >> 3;
  const uint4* w16 = reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(w) + size_t(n) * size_t(K));
  float acc[MC];
  #pragma unroll
  for (int m = 0; m < MC; ++m) acc[m] = 0.0f;
  for (int k8 = tid; k8 < K8; k8 += 256) {
    const uint4 u = __ldg(w16 + k8);
    const float4 wv0 = make_float4(ink2_bf16_lo(u.x), ink2_bf16_hi(u.x), ink2_bf16_lo(u.y), ink2_bf16_hi(u.y));
    const float4 wv1 = make_float4(ink2_bf16_lo(u.z), ink2_bf16_hi(u.z), ink2_bf16_lo(u.w), ink2_bf16_hi(u.w));
    #pragma unroll
    for (int m = 0; m < MC; ++m) {
      const float4* xp = reinterpret_cast<const float4*>(x + size_t(m) * size_t(K) + size_t(k8) * 8);
      const float4 xv0 = __ldg(xp), xv1 = __ldg(xp + 1);
      acc[m] += (xv0.x * wv0.x + xv0.y * wv0.y + xv0.z * wv0.z + xv0.w * wv0.w) +
                (xv1.x * wv1.x + xv1.y * wv1.y + xv1.z * wv1.z + xv1.w * wv1.w);
    }
  }
  #pragma unroll
  for (int m = 0; m < MC; ++m) {
    const float s = warp_sum(acc[m]);
    if (lane == 0) sh_acc[m][sg] = s;
  }
  __syncthreads();
  if (sg == 0 && lane < MC) {
    float tot = 0.0f;
    #pragma unroll
    for (int wi = 0; wi < 8; ++wi) tot += sh_acc[lane][wi];
    float* dst = y + size_t(lane) * size_t(N) + size_t(n);
    *dst = add ? (*dst + tot) : tot;
  }
}

template <int MC, int ROWS_PER_WARP, int NWARPS>
__global__ void k_bf16_mv_ldg(const float* __restrict__ x, const __nv_bfloat16* __restrict__ w, float* __restrict__ y,
                              int N, int K, bool add) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int base_n = (blockIdx.x * NWARPS + warp) * ROWS_PER_WARP;
  float acc[ROWS_PER_WARP][MC];
  #pragma unroll
  for (int r = 0; r < ROWS_PER_WARP; ++r)
    #pragma unroll
    for (int m = 0; m < MC; ++m) acc[r][m] = 0.0f;
  const int K8 = K >> 3;
  for (int k8 = lane; k8 < K8; k8 += 32) {
    uint4 uw[ROWS_PER_WARP];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
      const int n = base_n + r;
      uw[r] = (n < N) ? __ldg(reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(w) + size_t(n) * size_t(K)) + k8)
                      : make_uint4(0, 0, 0, 0);
    }
    #pragma unroll
    for (int m = 0; m < MC; ++m) {
      const float4* xp = reinterpret_cast<const float4*>(x + size_t(m) * size_t(K) + size_t(k8) * 8);
      const float4 x0 = __ldg(xp), x1 = __ldg(xp + 1);
      #pragma unroll
      for (int r = 0; r < ROWS_PER_WARP; ++r) {
        const uint4 u = uw[r];
        acc[r][m] += (x0.x*ink2_bf16_lo(u.x) + x0.y*ink2_bf16_hi(u.x) + x0.z*ink2_bf16_lo(u.y) + x0.w*ink2_bf16_hi(u.y)) +
                     (x1.x*ink2_bf16_lo(u.z) + x1.y*ink2_bf16_hi(u.z) + x1.z*ink2_bf16_lo(u.w) + x1.w*ink2_bf16_hi(u.w));
      }
    }
  }
  #pragma unroll
  for (int r = 0; r < ROWS_PER_WARP; ++r) {
    const int n = base_n + r;
    if (n < N) {
      #pragma unroll
      for (int m = 0; m < MC; ++m) {
        const float s = warp_sum(acc[r][m]);
        if (lane == 0) {
          float* dst = y + size_t(m) * size_t(N) + size_t(n);
          *dst = add ? (*dst + s) : s;
        }
      }
    }
  }
}

template <int MC, int ROWS_PER_WARP, int NWARPS>
__global__ void k_bf16_mv_multi_ldg(const float* __restrict__ x, const __nv_bfloat16* __restrict__ w, SegSpec6 seg, int K) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int base_n = (blockIdx.x * NWARPS + warp) * ROWS_PER_WARP;
  float acc[ROWS_PER_WARP][MC];
  #pragma unroll
  for (int r = 0; r < ROWS_PER_WARP; ++r)
    #pragma unroll
    for (int m = 0; m < MC; ++m) acc[r][m] = 0.0f;
  const int K8 = K >> 3;
  for (int k8 = lane; k8 < K8; k8 += 32) {
    uint4 uw[ROWS_PER_WARP];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
      const int n = base_n + r;
      uw[r] = (n < seg.total_rows)
                  ? __ldg(reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(w) + size_t(n) * size_t(K)) + k8)
                  : make_uint4(0, 0, 0, 0);
    }
    #pragma unroll
    for (int m = 0; m < MC; ++m) {
      const float4* xp = reinterpret_cast<const float4*>(x + size_t(m) * size_t(K) + size_t(k8) * 8);
      const float4 x0 = __ldg(xp), x1 = __ldg(xp + 1);
      #pragma unroll
      for (int r = 0; r < ROWS_PER_WARP; ++r) {
        const uint4 u = uw[r];
        acc[r][m] += (x0.x*ink2_bf16_lo(u.x) + x0.y*ink2_bf16_hi(u.x) + x0.z*ink2_bf16_lo(u.y) + x0.w*ink2_bf16_hi(u.y)) +
                     (x1.x*ink2_bf16_lo(u.z) + x1.y*ink2_bf16_hi(u.z) + x1.z*ink2_bf16_lo(u.w) + x1.w*ink2_bf16_hi(u.w));
      }
    }
  }
  #pragma unroll
  for (int r = 0; r < ROWS_PER_WARP; ++r) {
    const int n = base_n + r;
    if (n < seg.total_rows) {
      int local_n, seg_rows;
      float* seg_dst = seg_ptr(seg, n, local_n, seg_rows);
      #pragma unroll
      for (int m = 0; m < MC; ++m) {
        const float val = warp_sum(acc[r][m]);
        if (lane == 0) seg_dst[size_t(m) * size_t(seg_rows) + size_t(local_n)] = val;
      }
    }
  }
}

template <int MC, bool EPILOGUE = false>
__global__ void __launch_bounds__(128) k_bf16_mv_smem(
    const float* __restrict__ x, const __nv_bfloat16* __restrict__ w, float* __restrict__ y,
    int N, int K, bool add, float softcap = 0.0f, const uint8_t* __restrict__ suppress = nullptr) {
  const int tid = threadIdx.x, sub = tid >> 4, lg = tid & 15;
  const int n = blockIdx.x * 8 + sub;
  const bool valid = (n < N);
  const uint4* w16 = valid
      ? reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(w) + size_t(n) * size_t(K))
      : nullptr;
  __shared__ alignas(16) float s_x[MC][2][128];
  float acc[MC];
  #pragma unroll
  for (int m = 0; m < MC; ++m) acc[m] = 0.0f;

  for (int k0 = 0; k0 < K; k0 += 256) {
    for (int i = tid; i < MC * 64; i += 128) {
      const int m = i >> 6, v = i & 63;
      const int p = v >> 5, vp = v & 31, half = vp & 1, lg_idx = vp >> 1;
      const int s_off = (half << 6) + ((lg_idx ^ (half << 2)) << 2);
      *reinterpret_cast<float4*>(&s_x[m][p][s_off]) =
          *reinterpret_cast<const float4*>(x + size_t(m) * size_t(K) + size_t(k0) + size_t(v << 2));
    }
    __syncthreads();
    if (valid) {
      #pragma unroll
      for (int p = 0; p < 2; ++p) {
        const int k_tile = p * 128 + lg * 8;
        const uint4 u = __ldg(w16 + ((k0 + k_tile) >> 3));
        const float4 wv0 = make_float4(ink2_bf16_lo(u.x), ink2_bf16_hi(u.x), ink2_bf16_lo(u.y), ink2_bf16_hi(u.y));
        const float4 wv1 = make_float4(ink2_bf16_lo(u.z), ink2_bf16_hi(u.z), ink2_bf16_lo(u.w), ink2_bf16_hi(u.w));
        const int off0 = lg << 2;
        const int off1 = 64 + ((lg ^ 4) << 2);
        #pragma unroll
        for (int m = 0; m < MC; ++m) {
          const float4 x0 = *reinterpret_cast<const float4*>(&s_x[m][p][off0]);
          const float4 x1 = *reinterpret_cast<const float4*>(&s_x[m][p][off1]);
          float s0 = x0.x * wv0.x;
          s0 = fmaf(x0.y, wv0.y, s0);
          s0 = fmaf(x0.z, wv0.z, s0);
          s0 = fmaf(x0.w, wv0.w, s0);
          float s1 = x1.x * wv1.x;
          s1 = fmaf(x1.y, wv1.y, s1);
          s1 = fmaf(x1.z, wv1.z, s1);
          s1 = fmaf(x1.w, wv1.w, s1);
          acc[m] += s0 + s1;
        }
      }
    }
    if (k0 + 256 < K) __syncthreads();
  }
  #pragma unroll
  for (int m = 0; m < MC; ++m) {
    float v = acc[m];
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    if (valid && lg == 0) {
      float* dst = y + size_t(m) * size_t(N) + size_t(n);
      if constexpr (EPILOGUE) {
        if (suppress && suppress[n]) {
          *dst = -INFINITY;
        } else {
          if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
          *dst = add ? (*dst + v) : v;
        }
      } else {
        *dst = add ? (*dst + v) : v;
      }
    }
  }
}

template <int MC>
__global__ void __launch_bounds__(128) k_bf16_mv_smem_multi(
    const float* __restrict__ x, const __nv_bfloat16* __restrict__ w, SegSpec6 seg, int K) {
  const int tid = threadIdx.x, sub = tid >> 4, lg = tid & 15;
  const int n = blockIdx.x * 8 + sub;
  const bool valid = (n < seg.total_rows);
  const uint4* w16 = valid
      ? reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(w) + size_t(n) * size_t(K))
      : nullptr;
  __shared__ alignas(16) float s_x[MC][2][128];
  float acc[MC];
  #pragma unroll
  for (int m = 0; m < MC; ++m) acc[m] = 0.0f;

  for (int k0 = 0; k0 < K; k0 += 256) {
    for (int i = tid; i < MC * 64; i += 128) {
      const int m = i >> 6, v = i & 63;
      const int p = v >> 5, vp = v & 31, half = vp & 1, lg_idx = vp >> 1;
      const int s_off = (half << 6) + ((lg_idx ^ (half << 2)) << 2);
      *reinterpret_cast<float4*>(&s_x[m][p][s_off]) =
          *reinterpret_cast<const float4*>(x + size_t(m) * size_t(K) + size_t(k0) + size_t(v << 2));
    }
    __syncthreads();
    if (valid) {
      #pragma unroll
      for (int p = 0; p < 2; ++p) {
        const int k_tile = p * 128 + lg * 8;
        const uint4 u = __ldg(w16 + ((k0 + k_tile) >> 3));
        const float4 wv0 = make_float4(ink2_bf16_lo(u.x), ink2_bf16_hi(u.x), ink2_bf16_lo(u.y), ink2_bf16_hi(u.y));
        const float4 wv1 = make_float4(ink2_bf16_lo(u.z), ink2_bf16_hi(u.z), ink2_bf16_lo(u.w), ink2_bf16_hi(u.w));
        const int off0 = lg << 2;
        const int off1 = 64 + ((lg ^ 4) << 2);
        #pragma unroll
        for (int m = 0; m < MC; ++m) {
          const float4 x0 = *reinterpret_cast<const float4*>(&s_x[m][p][off0]);
          const float4 x1 = *reinterpret_cast<const float4*>(&s_x[m][p][off1]);
          float s0 = x0.x * wv0.x;
          s0 = fmaf(x0.y, wv0.y, s0);
          s0 = fmaf(x0.z, wv0.z, s0);
          s0 = fmaf(x0.w, wv0.w, s0);
          float s1 = x1.x * wv1.x;
          s1 = fmaf(x1.y, wv1.y, s1);
          s1 = fmaf(x1.z, wv1.z, s1);
          s1 = fmaf(x1.w, wv1.w, s1);
          acc[m] += s0 + s1;
        }
      }
    }
    if (k0 + 256 < K) __syncthreads();
  }
  int local_n = 0, seg_rows = 1;
  float* seg_dst = valid ? seg_ptr(seg, n, local_n, seg_rows) : nullptr;
  #pragma unroll
  for (int m = 0; m < MC; ++m) {
    float v = acc[m];
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    if (valid && lg == 0) seg_dst[size_t(m) * size_t(seg_rows) + size_t(local_n)] = v;
  }
}

__global__ void k_bf16_mv(const float* x, const void* w, bool w_f32, float* y,
                          int M, int N, int K, bool add) {
  const int n = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (n >= N) return;
  const int lane = threadIdx.x & 31;
  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  const size_t woff = size_t(n) * size_t(K);
  if (!w_f32 && ((K & 7) == 0)) {
    const uint4* w16 = reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(w) + woff);
    const int K8 = K >> 3;
    for (int k8 = lane; k8 < K8; k8 += 32) {
      const uint4 u = __ldg(w16 + k8);
      const float4 wv0 = make_float4(ink2_bf16_lo(u.x), ink2_bf16_hi(u.x), ink2_bf16_lo(u.y), ink2_bf16_hi(u.y));
      const float4 wv1 = make_float4(ink2_bf16_lo(u.z), ink2_bf16_hi(u.z), ink2_bf16_lo(u.w), ink2_bf16_hi(u.w));
      for (int m = 0; m < M; ++m) {
        const float4* xp = reinterpret_cast<const float4*>(x + size_t(m) * size_t(K) + size_t(k8) * 8);
        const float4 xv0 = xp[0], xv1 = xp[1];
        acc[m] += (xv0.x * wv0.x + xv0.y * wv0.y + xv0.z * wv0.z + xv0.w * wv0.w) +
                  (xv1.x * wv1.x + xv1.y * wv1.y + xv1.z * wv1.z + xv1.w * wv1.w);
      }
    }
  } else {
    for (int k = lane * 4; k < K; k += 128) {
      float4 wv;
      if (w_f32) {
        wv = *reinterpret_cast<const float4*>(static_cast<const float*>(w) + woff + k);
      } else {
        const uint2 u = *reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(w) + woff + k);
        wv = make_float4(ink2_bf16_lo(u.x), ink2_bf16_hi(u.x), ink2_bf16_lo(u.y), ink2_bf16_hi(u.y));
      }
      for (int m = 0; m < M; ++m) {
        const float4 xv = *reinterpret_cast<const float4*>(x + size_t(m) * size_t(K) + k);
        acc[m] += xv.x * wv.x + xv.y * wv.y + xv.z * wv.z + xv.w * wv.w;
      }
    }
  }
  for (int m = 0; m < M; ++m) {
    const float s = warp_sum(acc[m]);
    if (lane == 0) {
      float* dst = y + size_t(m) * size_t(N) + n;
      *dst = add ? (*dst + s) : s;
    }
  }
}

__global__ void k_bf16_mv_multi(const float* x, const __nv_bfloat16* w, SegSpec6 seg, int M, int K) {
  const int n = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (n >= seg.total_rows) return;
  const int lane = threadIdx.x & 31;
  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  const uint4* w16 = reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(w) + size_t(n) * size_t(K));
  const int K8 = K >> 3;
  for (int k8 = lane; k8 < K8; k8 += 32) {
    const uint4 u = __ldg(w16 + k8);
    const float4 wv0 = make_float4(ink2_bf16_lo(u.x), ink2_bf16_hi(u.x), ink2_bf16_lo(u.y), ink2_bf16_hi(u.y));
    const float4 wv1 = make_float4(ink2_bf16_lo(u.z), ink2_bf16_hi(u.z), ink2_bf16_lo(u.w), ink2_bf16_hi(u.w));
    for (int m = 0; m < M; ++m) {
      const float4* xp = reinterpret_cast<const float4*>(x + size_t(m) * size_t(K) + size_t(k8) * 8);
      const float4 xv0 = xp[0], xv1 = xp[1];
      acc[m] += (xv0.x * wv0.x + xv0.y * wv0.y + xv0.z * wv0.z + xv0.w * wv0.w) +
                (xv1.x * wv1.x + xv1.y * wv1.y + xv1.z * wv1.z + xv1.w * wv1.w);
    }
  }
  int local_n, seg_rows;
  float* seg_dst = seg_ptr(seg, n, local_n, seg_rows);
  for (int m = 0; m < M; ++m) {
    const float val = warp_sum(acc[m]);
    if (lane == 0) seg_dst[size_t(m) * size_t(seg_rows) + size_t(local_n)] = val;
  }
}

__global__ void k_split_multi(const float* tmp_y, SegSpec6 seg, int M) {
  if ((seg.total_rows & 3) == 0) {
    const size_t idx4 = size_t(blockIdx.x) * size_t(blockDim.x) + size_t(threadIdx.x);
    const int tot4 = seg.total_rows >> 2;
    const size_t total4 = size_t(M) * size_t(tot4);
    if (idx4 >= total4) return;
    const int m = int(idx4 / size_t(tot4));
    const int n4 = int(idx4 % size_t(tot4));
    const int n = n4 << 2;
    int ln, sr;
    float* dp = seg_ptr(seg, n, ln, sr);
    const float4 v = reinterpret_cast<const float4*>(tmp_y)[idx4];
    *reinterpret_cast<float4*>(dp + size_t(m) * size_t(sr) + size_t(ln)) = v;
    return;
  }
  const size_t idx = size_t(blockIdx.x) * size_t(blockDim.x) + size_t(threadIdx.x);
  const size_t total = size_t(M) * size_t(seg.total_rows);
  if (idx >= total) return;
  const int m = int(idx / size_t(seg.total_rows));
  const int n = int(idx % size_t(seg.total_rows));
  int ln, sr;
  float* dp = seg_ptr(seg, n, ln, sr);
  dp[size_t(m) * size_t(sr) + size_t(ln)] = tmp_y[idx];
}

__global__ void k_quantize_q8_32(const __nv_bfloat16* w, int8_t* q, __half* sc, int N, int K) {
  const int warp = int(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int blocks = K >> 5;
  const int total_warps = N * blocks;
  if (warp >= total_warps) return;
  const int lane = threadIdx.x & 31;
  const int row = warp / blocks;
  const int blk = warp - row * blocks;
  const size_t idx = size_t(row) * size_t(K) + size_t(blk) * 32 + size_t(lane);
  const float v = __bfloat162float(w[idx]);
  float amax = fabsf(v);
  for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
  const float scale = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
  const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
  int qi = __float2int_rn(v * inv);
  if (qi > 127) qi = 127;
  if (qi < -127) qi = -127;
  q[idx] = int8_t(qi);
  if (lane == 0) sc[size_t(row) * size_t(blocks) + size_t(blk)] = __float2half(scale);
}

template <int MC, int ROWS_PER_WARP>
__global__ void k_q8_32_mv_tm(const float* __restrict__ x, const int8_t* __restrict__ w_q,
                              const __half* __restrict__ w_sc, float* __restrict__ y, int N, int K) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int base_n = (blockIdx.x * 4 + warp) * ROWS_PER_WARP;
  const int blocks = K >> 5, K16 = K >> 4;
  float acc[ROWS_PER_WARP][MC];
  #pragma unroll
  for (int r = 0; r < ROWS_PER_WARP; ++r)
    #pragma unroll
    for (int m = 0; m < MC; ++m) acc[r][m] = 0.0f;

  for (int idx = lane; idx < K16; idx += 32) {
    const int blk = idx >> 1;
    int4 wv[ROWS_PER_WARP];
    float scv[ROWS_PER_WARP];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
      const int n = base_n + r;
      if (n < N) {
        wv[r] = __ldg(reinterpret_cast<const int4*>(w_q + size_t(n) * size_t(K)) + idx);
        scv[r] = __half2float(__ldg(w_sc + size_t(n) * size_t(blocks) + size_t(blk)));
      } else {
        wv[r] = make_int4(0, 0, 0, 0);
        scv[r] = 0.0f;
      }
    }
    #pragma unroll
    for (int m = 0; m < MC; ++m) {
      const float4* xp = reinterpret_cast<const float4*>(x + size_t(m) * size_t(K) + size_t(idx) * 16);
      const float4 x0 = __ldg(xp + 0), x1 = __ldg(xp + 1), x2 = __ldg(xp + 2), x3 = __ldg(xp + 3);
      #pragma unroll
      for (int r = 0; r < ROWS_PER_WARP; ++r) {
        const int4 w = wv[r];
        const float d =
            (x0.x * float(int8_t(w.x)) + x0.y * float(int8_t(w.x >> 8)) +
             x0.z * float(int8_t(w.x >> 16)) + x0.w * float(int8_t(w.x >> 24))) +
            (x1.x * float(int8_t(w.y)) + x1.y * float(int8_t(w.y >> 8)) +
             x1.z * float(int8_t(w.y >> 16)) + x1.w * float(int8_t(w.y >> 24))) +
            (x2.x * float(int8_t(w.z)) + x2.y * float(int8_t(w.z >> 8)) +
             x2.z * float(int8_t(w.z >> 16)) + x2.w * float(int8_t(w.z >> 24))) +
            (x3.x * float(int8_t(w.w)) + x3.y * float(int8_t(w.w >> 8)) +
             x3.z * float(int8_t(w.w >> 16)) + x3.w * float(int8_t(w.w >> 24)));
        acc[r][m] += d * scv[r];
      }
    }
  }
  #pragma unroll
  for (int r = 0; r < ROWS_PER_WARP; ++r) {
    const int n = base_n + r;
    if (n < N) {
      #pragma unroll
      for (int m = 0; m < MC; ++m) {
        const float s = warp_sum(acc[r][m]);
        if (lane == 0) y[size_t(m) * size_t(N) + size_t(n)] = s;
      }
    }
  }
}

__global__ void k_f32_to_bf16(const float* src, __nv_bfloat16* dst, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __float2bfloat16(src[i]);
}

// ---- 6. Short Convolutions (fused residual add, paired K/V, T-parallel prefill) ----
__global__ void k_sconv_static(const float* x, const void* w, bool w_f32, float* hist, float* out,
                               int T, int C, float scale, const float* res_add,
                               bool save_snap, float* snap, int snap_stride) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  float w0, w1, w2, w3;
  if (w_f32) {
    const float4 wf = *reinterpret_cast<const float4*>(static_cast<const float*>(w) + size_t(c) * 4);
    w0 = wf.x; w1 = wf.y; w2 = wf.z; w3 = wf.w;
  } else {
    const __nv_bfloat16* wb = static_cast<const __nv_bfloat16*>(w) + size_t(c) * 4;
    w0 = __bfloat162float(wb[0]); w1 = __bfloat162float(wb[1]);
    w2 = __bfloat162float(wb[2]); w3 = __bfloat162float(wb[3]);
  }
  float h0 = hist[0 * size_t(C) + c], h1 = hist[1 * size_t(C) + c], h2 = hist[2 * size_t(C) + c];
  if (T == 1) {
    const float xt = x[c];
    const float y = ((w0 * h0 + w1 * h1 + w2 * h2 + w3 * xt) + xt) * scale;
    out[c] = res_add ? (res_add[c] + y) : y;
    hist[0 * size_t(C) + c] = h1;
    hist[1 * size_t(C) + c] = h2;
    hist[2 * size_t(C) + c] = xt;
    if (save_snap) {
      snap[0 * size_t(C) + c] = h1;
      snap[1 * size_t(C) + c] = h2;
      snap[2 * size_t(C) + c] = xt;
    }
    return;
  }
  for (int t = 0; t < T; ++t) {
    const size_t idx = size_t(t) * size_t(C) + size_t(c);
    const float xt = x[idx];
    const float y = ((w0 * h0 + w1 * h1 + w2 * h2 + w3 * xt) + xt) * scale;
    out[idx] = res_add ? (res_add[idx] + y) : y;
    h0 = h1; h1 = h2; h2 = xt;
    if (save_snap) {
      const size_t sb = size_t(t) * size_t(snap_stride) + size_t(c);
      snap[sb + 0 * size_t(C)] = h0;
      snap[sb + 1 * size_t(C)] = h1;
      snap[sb + 2 * size_t(C)] = h2;
    }
  }
  hist[0 * size_t(C) + c] = h0;
  hist[1 * size_t(C) + c] = h1;
  hist[2 * size_t(C) + c] = h2;
}

__global__ void k_moe_reduce8_sconv_static(
    const float* __restrict__ pair_out, const void* __restrict__ w, bool w_f32,
    float* __restrict__ hist, float* __restrict__ out,
    int T, int C, int K_top, float scale, const float* __restrict__ res_add,
    bool save_snap, float* __restrict__ snap, int snap_stride) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  float w0, w1, w2, w3;
  if (w_f32) {
    const float4 wf = *reinterpret_cast<const float4*>(static_cast<const float*>(w) + size_t(c) * 4);
    w0 = wf.x; w1 = wf.y; w2 = wf.z; w3 = wf.w;
  } else {
    const __nv_bfloat16* wb = static_cast<const __nv_bfloat16*>(w) + size_t(c) * 4;
    w0 = __bfloat162float(wb[0]); w1 = __bfloat162float(wb[1]);
    w2 = __bfloat162float(wb[2]); w3 = __bfloat162float(wb[3]);
  }
  float h0 = hist[0 * size_t(C) + c], h1 = hist[1 * size_t(C) + c], h2 = hist[2 * size_t(C) + c];
  if (T == 1) {
    float xt = 0.0f;
    for (int k = 0; k < K_top; ++k) xt += pair_out[size_t(k) * size_t(C) + size_t(c)];
    const float y = ((w0 * h0 + w1 * h1 + w2 * h2 + w3 * xt) + xt) * scale;
    out[c] = res_add ? (res_add[c] + y) : y;
    hist[0 * size_t(C) + c] = h1;
    hist[1 * size_t(C) + c] = h2;
    hist[2 * size_t(C) + c] = xt;
    if (save_snap) {
      snap[0 * size_t(C) + c] = h1;
      snap[1 * size_t(C) + c] = h2;
      snap[2 * size_t(C) + c] = xt;
    }
    return;
  }
  for (int t = 0; t < T; ++t) {
    const size_t idx = size_t(t) * size_t(C) + size_t(c);
    float xt = 0.0f;
    const size_t pbase = size_t(t) * size_t(K_top) * size_t(C) + size_t(c);
    for (int k = 0; k < K_top; ++k) xt += pair_out[pbase + size_t(k) * size_t(C)];
    const float y = ((w0 * h0 + w1 * h1 + w2 * h2 + w3 * xt) + xt) * scale;
    out[idx] = res_add ? (res_add[idx] + y) : y;
    h0 = h1; h1 = h2; h2 = xt;
    if (save_snap) {
      const size_t sb = size_t(t) * size_t(snap_stride) + size_t(c);
      snap[sb + 0 * size_t(C)] = h0;
      snap[sb + 1 * size_t(C)] = h1;
      snap[sb + 2 * size_t(C)] = h2;
    }
  }
  hist[0 * size_t(C) + c] = h0;
  hist[1 * size_t(C) + c] = h1;
  hist[2 * size_t(C) + c] = h2;
}

__global__ void k_sconv_static_pf(const float* x_ro, const void* w, bool w_f32, const float* hist,
                                  float* out, int T, int C, float scale, const float* res_add) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  float w0, w1, w2, w3;
  if (w_f32) {
    const float4 wf = *reinterpret_cast<const float4*>(static_cast<const float*>(w) + size_t(c) * 4);
    w0 = wf.x; w1 = wf.y; w2 = wf.z; w3 = wf.w;
  } else {
    const __nv_bfloat16* wb = static_cast<const __nv_bfloat16*>(w) + size_t(c) * 4;
    w0 = __bfloat162float(wb[0]); w1 = __bfloat162float(wb[1]);
    w2 = __bfloat162float(wb[2]); w3 = __bfloat162float(wb[3]);
  }
  const int t0 = blockIdx.y * 64;
  const int t1 = min(T, t0 + 64);
  float h0 = (t0 >= 3) ? x_ro[size_t(t0 - 3) * size_t(C) + c] : hist[size_t(t0) * size_t(C) + c];
  float h1 = (t0 >= 2) ? x_ro[size_t(t0 - 2) * size_t(C) + c] : hist[size_t(t0 + 1) * size_t(C) + c];
  float h2 = (t0 >= 1) ? x_ro[size_t(t0 - 1) * size_t(C) + c] : hist[size_t(t0 + 2) * size_t(C) + c];
  for (int t = t0; t < t1; ++t) {
    const size_t idx = size_t(t) * size_t(C) + size_t(c);
    const float xt = x_ro[idx];
    const float y = ((w0 * h0 + w1 * h1 + w2 * h2 + w3 * xt) + xt) * scale;
    out[idx] = res_add ? (res_add[idx] + y) : y;
    h0 = h1; h1 = h2; h2 = xt;
  }
}

__global__ void k_sconv_static_kv(const float* xk, const void* wk, bool wk_f32, float* hk,
                                  const float* xv, const void* wv, bool wv_f32, float* hv,
                                  int T, int C, float scale, bool save_snap, float* snap_k, float* snap_v,
                                  int snap_stride) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  const bool is_v = (blockIdx.y != 0);
  const float* x = is_v ? xv : xk;
  const void* w = is_v ? wv : wk;
  const bool w_f32 = is_v ? wv_f32 : wk_f32;
  float* hist = is_v ? hv : hk;
  float* snap = is_v ? snap_v : snap_k;
  float* out = const_cast<float*>(x);
  float w0, w1, w2, w3;
  if (w_f32) {
    const float4 wf = *reinterpret_cast<const float4*>(static_cast<const float*>(w) + size_t(c) * 4);
    w0 = wf.x; w1 = wf.y; w2 = wf.z; w3 = wf.w;
  } else {
    const __nv_bfloat16* wb = static_cast<const __nv_bfloat16*>(w) + size_t(c) * 4;
    w0 = __bfloat162float(wb[0]); w1 = __bfloat162float(wb[1]);
    w2 = __bfloat162float(wb[2]); w3 = __bfloat162float(wb[3]);
  }
  float h0 = hist[0 * size_t(C) + c], h1 = hist[1 * size_t(C) + c], h2 = hist[2 * size_t(C) + c];
  if (T == 1) {
    const float xt = x[c];
    out[c] = ((w0 * h0 + w1 * h1 + w2 * h2 + w3 * xt) + xt) * scale;
    hist[0 * size_t(C) + c] = h1;
    hist[1 * size_t(C) + c] = h2;
    hist[2 * size_t(C) + c] = xt;
    if (save_snap) {
      snap[0 * size_t(C) + c] = h1;
      snap[1 * size_t(C) + c] = h2;
      snap[2 * size_t(C) + c] = xt;
    }
    return;
  }
  for (int t = 0; t < T; ++t) {
    const size_t idx = size_t(t) * size_t(C) + size_t(c);
    const float xt = x[idx];
    out[idx] = ((w0 * h0 + w1 * h1 + w2 * h2 + w3 * xt) + xt) * scale;
    h0 = h1; h1 = h2; h2 = xt;
    if (save_snap) {
      const size_t sb = size_t(t) * size_t(snap_stride) + size_t(c);
      snap[sb + 0 * size_t(C)] = h0;
      snap[sb + 1 * size_t(C)] = h1;
      snap[sb + 2 * size_t(C)] = h2;
    }
  }
  hist[0 * size_t(C) + c] = h0;
  hist[1 * size_t(C) + c] = h1;
  hist[2 * size_t(C) + c] = h2;
}

__global__ void k_sconv_static_kv_pf(const float* xk_ro, const void* wk, bool wk_f32, const float* hk, float* ok,
                                     const float* xv_ro, const void* wv, bool wv_f32, const float* hv, float* ov,
                                     int T, int C, float scale) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  const bool is_v = (blockIdx.z != 0);
  const float* x_ro = is_v ? xv_ro : xk_ro;
  const void* w = is_v ? wv : wk;
  const bool w_f32 = is_v ? wv_f32 : wk_f32;
  const float* hist = is_v ? hv : hk;
  float* out = is_v ? ov : ok;
  float w0, w1, w2, w3;
  if (w_f32) {
    const float4 wf = *reinterpret_cast<const float4*>(static_cast<const float*>(w) + size_t(c) * 4);
    w0 = wf.x; w1 = wf.y; w2 = wf.z; w3 = wf.w;
  } else {
    const __nv_bfloat16* wb = static_cast<const __nv_bfloat16*>(w) + size_t(c) * 4;
    w0 = __bfloat162float(wb[0]); w1 = __bfloat162float(wb[1]);
    w2 = __bfloat162float(wb[2]); w3 = __bfloat162float(wb[3]);
  }
  const int t0 = blockIdx.y * 64;
  const int t1 = min(T, t0 + 64);
  float h0 = (t0 >= 3) ? x_ro[size_t(t0 - 3) * size_t(C) + c] : hist[size_t(t0) * size_t(C) + c];
  float h1 = (t0 >= 2) ? x_ro[size_t(t0 - 2) * size_t(C) + c] : hist[size_t(t0 + 1) * size_t(C) + c];
  float h2 = (t0 >= 1) ? x_ro[size_t(t0 - 1) * size_t(C) + c] : hist[size_t(t0 + 2) * size_t(C) + c];
  for (int t = t0; t < t1; ++t) {
    const size_t idx = size_t(t) * size_t(C) + size_t(c);
    const float xt = x_ro[idx];
    out[idx] = ((w0 * h0 + w1 * h1 + w2 * h2 + w3 * xt) + xt) * scale;
    h0 = h1; h1 = h2; h2 = xt;
  }
}

__global__ void k_sconv_dynamic(const float* x, const float* dyn, const void* static_w, bool sw_f32,
                                float* hist, float* out, int T, int C, int n_heads,
                                bool save_snap, float* snap, int snap_stride) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  const int head_dim = C / n_heads, h = c / head_dim;
  float sw[4];
  for (int lag = 0; lag < 4; ++lag) {
    const size_t idx = size_t(lag) * size_t(C) + size_t(c);
    sw[lag] = sw_f32 ? static_cast<const float*>(static_w)[idx]
                     : __bfloat162float(static_cast<const __nv_bfloat16*>(static_w)[idx]);
  }
  float h0 = hist[0 * size_t(C) + c], h1 = hist[1 * size_t(C) + c], h2 = hist[2 * size_t(C) + c];
  for (int t = 0; t < T; ++t) {
    const float xt = x[size_t(t) * size_t(C) + c];
    const float4 d = *reinterpret_cast<const float4*>(dyn + (size_t(t) * size_t(n_heads) + size_t(h)) * 4);
    const float conv = (sw[0] + d.x) * xt + (sw[1] + d.y) * h2 + (sw[2] + d.z) * h1 + (sw[3] + d.w) * h0;
    out[size_t(t) * size_t(C) + c] = (conv + xt) * (1.0f / 3.0f);
    h0 = h1; h1 = h2; h2 = xt;
    if (save_snap) {
      const size_t sb = size_t(t) * size_t(snap_stride) + size_t(c);
      snap[sb + 0 * size_t(C)] = h0;
      snap[sb + 1 * size_t(C)] = h1;
      snap[sb + 2 * size_t(C)] = h2;
    }
  }
  hist[0 * size_t(C) + c] = h0;
  hist[1 * size_t(C) + c] = h1;
  hist[2 * size_t(C) + c] = h2;
}

__global__ void k_sconv_dynamic_pf(const float* x_ro, const float* dyn, const void* static_w, bool sw_f32,
                                   const float* hist, float* out, int T, int C, int n_heads) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  const int head_dim = C / n_heads, h = c / head_dim;
  float sw[4];
  for (int lag = 0; lag < 4; ++lag) {
    const size_t idx = size_t(lag) * size_t(C) + size_t(c);
    sw[lag] = sw_f32 ? static_cast<const float*>(static_w)[idx]
                     : __bfloat162float(static_cast<const __nv_bfloat16*>(static_w)[idx]);
  }
  const int t0 = blockIdx.y * 64;
  const int t1 = min(T, t0 + 64);
  float h0 = (t0 >= 3) ? x_ro[size_t(t0 - 3) * size_t(C) + c] : hist[size_t(t0) * size_t(C) + c];
  float h1 = (t0 >= 2) ? x_ro[size_t(t0 - 2) * size_t(C) + c] : hist[size_t(t0 + 1) * size_t(C) + c];
  float h2 = (t0 >= 1) ? x_ro[size_t(t0 - 1) * size_t(C) + c] : hist[size_t(t0 + 2) * size_t(C) + c];
  for (int t = t0; t < t1; ++t) {
    const size_t idx = size_t(t) * size_t(C) + size_t(c);
    const float xt = x_ro[idx];
    const float4 d = *reinterpret_cast<const float4*>(dyn + (size_t(t) * size_t(n_heads) + size_t(h)) * 4);
    const float conv = (sw[0] + d.x) * xt + (sw[1] + d.y) * h2 + (sw[2] + d.z) * h1 + (sw[3] + d.w) * h0;
    out[idx] = (conv + xt) * (1.0f / 3.0f);
    h0 = h1; h1 = h2; h2 = xt;
  }
}

// ---- 7. QKVR Prep (BF16 or FP32 KV cache) ----
template <bool KV_BF16>
__device__ __forceinline__ float4 kv_load4(const void* base, size_t off) {
  if constexpr (KV_BF16) {
    const uint2 u = __ldg(reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(base) + off));
    return make_float4(ink2_bf16_lo(u.x), ink2_bf16_hi(u.x), ink2_bf16_lo(u.y), ink2_bf16_hi(u.y));
  } else {
    return __ldg(reinterpret_cast<const float4*>(static_cast<const float*>(base) + off));
  }
}

template <bool KV_BF16>
__device__ __forceinline__ void kv_store1(void* base, size_t off, float v) {
  if constexpr (KV_BF16) {
    static_cast<__nv_bfloat16*>(base)[off] = __float2bfloat16_rn(v);
  } else {
    static_cast<float*>(base)[off] = v;
  }
}

// ---- 7b. Zero-calibration RotG4-128 KV Cache Codec (head_dim = 128, 4 groups of 32) ----
__device__ __forceinline__ float rotg4_sign128(int d) {
  uint32_t x = (uint32_t(d) * 0x9e3779b9u) ^ 0x7f4a7c15u;
  x = (x ^ (x >> 16)) * 0x85ebca6bu;
  x ^= (x >> 13);
  return (x & 1u) ? -1.0f : 1.0f;
}

__device__ __forceinline__ uint16_t rotg4_f32_to_bf16_bits(float x) {
  const uint32_t u = __float_as_uint(x);
  return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ int rotg4_rne(float x) {
  const int i = static_cast<int>(x);
  const float f = x - static_cast<float>(i);
  return i + ((f > 0.5f || (f == 0.5f && (i & 1))) ? 1 : 0);
}

__device__ __forceinline__ float rotg4_g4_pos(int k) {
  constexpr float T[8] = {
      0.12797759f, 0.38754481f, 0.65741789f, 0.94382656f,
      1.25598216f, 1.61515582f, 2.07164288f, 2.73186612f};
  return T[k];
}

__device__ __forceinline__ float rotg4_m4_pos(int k) {
  constexpr float T[8] = {
      0.18181819f, 0.54545456f, 0.90909094f, 1.27272725f,
      1.63636363f, 2.00000000f, 2.36363626f, 2.72727275f};
  return T[k];
}

__device__ __forceinline__ int rotg4_quant_pos_g4(float u) {
  constexpr float M[7] = {
      0.25776121f, 0.52248132f, 0.80062222f, 1.09990430f,
      1.43556905f, 1.84339929f, 2.40175438f};
  int k = (u > M[3]) ? 4 : 0;
  if (u > M[k + 1]) k += 2;
  if (u > M[k]) k += 1;
  return k;
}

__device__ __forceinline__ int rotg4_quant_pos_m4(float u) {
  constexpr float M[7] = {
      0.36363637f, 0.72727275f, 1.09090912f, 1.45454550f,
      1.81818187f, 2.18181825f, 2.54545450f};
  int k = (u > M[3]) ? 4 : 0;
  if (u > M[k + 1]) k += 2;
  if (u > M[k]) k += 1;
  return k;
}

__device__ __forceinline__ int rotg4_make_nib(float x, int k) {
  return (x < 0.0f) ? (7 - k) : (8 + k);
}

__device__ __forceinline__ float rotg4_eval_poly(uint32_t nib, float a_s, float b_s, float d_s, float e_s) {
  const float u = __uint_as_float(0x4A800000u | (nib << 1)) - 4194311.5f;
  const float u2 = u * u;
  return u * fmaf(u2, fmaf(u2, fmaf(u2, e_s, d_s), b_s), a_s);
}

__device__ __forceinline__ float rotg4_wmax(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
  return v;
}

// Forward orthogonal RHT-128 on strided warp layout: lane owns dims {lane, lane+32, lane+64, lane+96}.
__device__ __forceinline__ void rotg4_rht128_fwd_strided(float v[4]) {
  constexpr float kInvSqrt128 = 0.08838834764831844f;
  const int lane = threadIdx.x & 31;
  #pragma unroll
  for (int g = 0; g < 4; ++g) v[g] *= rotg4_sign128(g * 32 + lane);
  {
    const float a0 = v[0] + v[1], a1 = v[0] - v[1];
    const float a2 = v[2] + v[3], a3 = v[2] - v[3];
    v[0] = a0 + a2;
    v[1] = a1 + a3;
    v[2] = a0 - a2;
    v[3] = a1 - a3;
  }
  #pragma unroll
  for (int g = 0; g < 4; ++g) {
    float x = v[g], o;
    o = __shfl_xor_sync(0xffffffffu, x, 1);  x = (lane & 1)  ? (o - x) : (x + o);
    o = __shfl_xor_sync(0xffffffffu, x, 2);  x = (lane & 2)  ? (o - x) : (x + o);
    o = __shfl_xor_sync(0xffffffffu, x, 4);  x = (lane & 4)  ? (o - x) : (x + o);
    o = __shfl_xor_sync(0xffffffffu, x, 8);  x = (lane & 8)  ? (o - x) : (x + o);
    o = __shfl_xor_sync(0xffffffffu, x, 16); x = (lane & 16) ? (o - x) : (x + o);
    v[g] = x * kInvSqrt128;
  }
}

// Inverse orthogonal RHT-128 on contiguous 4-per-lane warp layout: lane owns dims {4*lane .. 4*lane+3}.
__device__ __forceinline__ void rotg4_inv_rht128_w32(float4& v) {
  constexpr float kInvSqrt128 = 0.08838834764831844f;
  const int lane = threadIdx.x & 31;
  const float a0 = v.x + v.y, a1 = v.x - v.y;
  const float a2 = v.z + v.w, a3 = v.z - v.w;
  float c[4] = {a0 + a2, a1 + a3, a0 - a2, a1 - a3};
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    float x = c[i], o;
    o = __shfl_xor_sync(0xffffffffu, x, 1);  x = (lane & 1)  ? (o - x) : (x + o);
    o = __shfl_xor_sync(0xffffffffu, x, 2);  x = (lane & 2)  ? (o - x) : (x + o);
    o = __shfl_xor_sync(0xffffffffu, x, 4);  x = (lane & 4)  ? (o - x) : (x + o);
    o = __shfl_xor_sync(0xffffffffu, x, 8);  x = (lane & 8)  ? (o - x) : (x + o);
    o = __shfl_xor_sync(0xffffffffu, x, 16); x = (lane & 16) ? (o - x) : (x + o);
    c[i] = x * (kInvSqrt128 * rotg4_sign128(lane * 4 + i));
  }
  v = make_float4(c[0], c[1], c[2], c[3]);
}

// Inverse orthogonal RHT-128 in place on m16n8k16 accumulator layout: 4 lanes (t4 = 0..3) hold
// dims d = 8*nt + 2*t4 + {0, 1} for nt = 0..15. Executes unconditionally across all 32 warp lanes.
__device__ __forceinline__ void rotg4_inv_rht128_tc4(float O[16][4], int row_half, float inv_l, int t4) {
  constexpr float kInvSqrt128 = 0.08838834764831844f;
  const int c0 = 2 * row_half, c1 = 2 * row_half + 1;
  #pragma unroll
  for (int nt = 0; nt < 16; ++nt) {
    const float a = O[nt][c0], b = O[nt][c1];
    O[nt][c0] = a + b;
    O[nt][c1] = a - b;
  }
  #pragma unroll
  for (int st = 1; st <= 8; st <<= 1) {
    #pragma unroll
    for (int base = 0; base < 16; base += 2 * st) {
      #pragma unroll
      for (int j = 0; j < st; ++j) {
        const int i0 = base + j, i1 = i0 + st;
        const float a0 = O[i0][c0], b0 = O[i1][c0];
        O[i0][c0] = a0 + b0;
        O[i1][c0] = a0 - b0;
        const float a1 = O[i0][c1], b1 = O[i1][c1];
        O[i0][c1] = a1 + b1;
        O[i1][c1] = a1 - b1;
      }
    }
  }
  const float sc = inv_l * kInvSqrt128;
  #pragma unroll
  for (int nt = 0; nt < 16; ++nt) {
    float v0 = O[nt][c0], v1 = O[nt][c1];
    float t0 = __shfl_xor_sync(0xffffffffu, v0, 1);
    v0 = (t4 & 1) ? (t0 - v0) : (v0 + t0);
    t0 = __shfl_xor_sync(0xffffffffu, v0, 2);
    v0 = (t4 & 2) ? (t0 - v0) : (v0 + t0);
    float t1 = __shfl_xor_sync(0xffffffffu, v1, 1);
    v1 = (t4 & 1) ? (t1 - v1) : (v1 + t1);
    t1 = __shfl_xor_sync(0xffffffffu, v1, 2);
    v1 = (t4 & 2) ? (t1 - v1) : (v1 + t1);
    const int d = nt * 8 + t4 * 2;
    O[nt][c0] = v0 * (sc * rotg4_sign128(d));
    O[nt][c1] = v1 * (sc * rotg4_sign128(d + 1));
  }
}

__device__ __forceinline__ void rotg4_store_head(const Ink2RotG4Visit& gv, bool isv, int pos,
                                                 int Hkv, int hk, const float v[4]) {
  constexpr float kInv63 = 1.0f / 63.0f;
  const int lane = threadIdx.x & 31;
  int near_slot = -1;
  if (pos < gv.sinks) {
    near_slot = pos;
  } else if (gv.hot_slots > 0) {
    const int h = pos % gv.hot_slots;
    if (!isv && hk == 0 && lane == 0) gv.tags[h] = pos + 1;
    near_slot = gv.sinks + h;
  }
  if (near_slot >= 0) {
    uint16_t* np = (isv ? gv.v_near : gv.k_near) + (size_t(near_slot) * size_t(Hkv) + size_t(hk)) * 128;
    #pragma unroll
    for (int g = 0; g < 4; ++g) np[g * 32 + lane] = rotg4_f32_to_bf16_bits(v[g]);
  }

  float sg4[4], sm4[4], g_xx[4];
  #pragma unroll
  for (int g = 0; g < 4; ++g) {
    const float x = v[g];
    const float ax = fabsf(x);
    const float xx = warp_sum(x * x);
    const float amax = rotg4_wmax(ax);
    g_xx[g] = xx;
    if (amax <= 1.0e-12f) {
      sg4[g] = 0.0f;
      sm4[g] = 0.0f;
      continue;
    }
    const float rms = sqrtf(xx * (1.0f / 32.0f) + 1.0e-24f);
    const float s_cands[4] = {rms * 0.84f, rms * 0.96f, rms * 1.09f, rms * 1.22f};
    float best_score = -1.0f, best_sls = 0.0f;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
      const float inv_s0 = 1.0f / (s_cands[c] + 1.0e-24f);
      const int kk = rotg4_quant_pos_g4(ax * inv_s0);
      const float cv = rotg4_g4_pos(kk);
      const float xc = warp_sum(ax * cv);
      const float cc = warp_sum(cv * cv);
      const float sls = (cc > 1.0e-24f) ? (xc / cc) : 0.0f;
      const float score = sls * xc;
      if (score > best_score) {
        best_score = score;
        best_sls = sls;
      }
    }
    sg4[g] = best_sls;

    const float s_base = amax * (1.0f / 2.72727275f);
    const float m4_mults[2] = {0.92f, 1.02f};
    float b_sc = -1.0f, b_sls = 0.0f;
    #pragma unroll
    for (int c = 0; c < 2; ++c) {
      const float inv_s0 = 1.0f / (s_base * m4_mults[c] + 1.0e-24f);
      const int kk = rotg4_quant_pos_m4(ax * inv_s0);
      const float cv = rotg4_m4_pos(kk);
      const float xc = warp_sum(ax * cv);
      const float cc = warp_sum(cv * cv);
      const float sls = (cc > 1.0e-24f) ? (xc / cc) : 0.0f;
      const float score = sls * xc;
      if (score > b_sc) {
        b_sc = score;
        b_sls = sls;
      }
    }
    sm4[g] = b_sls;
  }

  const int sub8 = lane & 7;
  const int c8 = lane >> 3;
  uint16_t sv0 = 0, sv1 = 0;
  uint32_t r0[4], r1[4], w0[4], w1[4];
  float err0 = 0.0f, err1 = 0.0f;

  // Mode 0: Gauss4
  {
    const float smax = fmaxf(fmaxf(sg4[0], sg4[1]), fmaxf(sg4[2], sg4[3]));
    if (smax <= 1.0e-12f) {
      sv0 = 0;
      #pragma unroll
      for (int g = 0; g < 4; ++g) {
        r0[g] = 0;
        w0[g] = 0;
        err0 += g_xx[g];
      }
    } else {
      sv0 = static_cast<uint16_t>(rotg4_f32_to_bf16_bits(smax) & 0x7FFFu);
      const float s_vec = ink2_bf16_lo(sv0);
      const float inv_svec63 = (s_vec > 0.0f) ? (63.0f / s_vec) : 0.0f;
      #pragma unroll
      for (int g = 0; g < 4; ++g) {
        int r = rotg4_rne(sg4[g] * inv_svec63);
        if (r < 0) r = 0;
        else if (r > 63) r = 63;
        r0[g] = static_cast<uint32_t>(r);
        const float sc_g = (s_vec * kInv63) * static_cast<float>(r);
        const float x = v[g];
        int nib = 8;
        float xh = 0.0f;
        if (sc_g > 0.0f) {
          const int kk = rotg4_quant_pos_g4(fabsf(x) * (1.0f / sc_g));
          nib = rotg4_make_nib(x, kk);
          xh = ((x < 0.0f) ? -1.0f : 1.0f) * rotg4_g4_pos(kk) * sc_g;
        }
        const float df = x - xh;
        err0 += warp_sum(df * df);
        uint32_t w = static_cast<uint32_t>(nib) << (4 * sub8);
        w |= __shfl_xor_sync(0xffffffffu, w, 1);
        w |= __shfl_xor_sync(0xffffffffu, w, 2);
        w |= __shfl_xor_sync(0xffffffffu, w, 4);
        w0[g] = w;
      }
    }
  }

  // Mode 1: Adaptive MidRise16
  {
    const float smax = fmaxf(fmaxf(sm4[0], sm4[1]), fmaxf(sm4[2], sm4[3]));
    if (smax <= 1.0e-12f) {
      sv1 = 0;
      #pragma unroll
      for (int g = 0; g < 4; ++g) {
        r1[g] = 0;
        w1[g] = 0;
        err1 += g_xx[g];
      }
    } else {
      sv1 = static_cast<uint16_t>(rotg4_f32_to_bf16_bits(smax) & 0x7FFFu);
      const float s_vec = ink2_bf16_lo(sv1);
      const float inv_svec63 = (s_vec > 0.0f) ? (63.0f / s_vec) : 0.0f;
      #pragma unroll
      for (int g = 0; g < 4; ++g) {
        int r = rotg4_rne(sm4[g] * inv_svec63);
        if (r < 0) r = 0;
        else if (r > 63) r = 63;
        r1[g] = static_cast<uint32_t>(r);
        const float sc_g = (s_vec * kInv63) * static_cast<float>(r);
        const float x = v[g];
        int nib = 8;
        float xh = 0.0f;
        if (sc_g > 0.0f) {
          const int kk = rotg4_quant_pos_m4(fabsf(x) * (1.0f / sc_g));
          nib = rotg4_make_nib(x, kk);
          xh = ((x < 0.0f) ? -1.0f : 1.0f) * rotg4_m4_pos(kk) * sc_g;
        }
        const float df = x - xh;
        err1 += warp_sum(df * df);
        uint32_t w = static_cast<uint32_t>(nib) << (4 * sub8);
        w |= __shfl_xor_sync(0xffffffffu, w, 1);
        w |= __shfl_xor_sync(0xffffffffu, w, 2);
        w |= __shfl_xor_sync(0xffffffffu, w, 4);
        w1[g] = w;
      }
    }
  }

  const bool pick1 = (err1 < err0);
  const size_t head_idx = size_t(pos) * size_t(Hkv) + size_t(hk);
  uint32_t* pay = reinterpret_cast<uint32_t*>((isv ? gv.v_pay : gv.k_pay) + head_idx * 64);
  if (sub8 == 0) {
    #pragma unroll
    for (int g = 0; g < 4; ++g) pay[g * 4 + c8] = pick1 ? w1[g] : w0[g];
  }
  if (lane == 0) {
    uint64_t pack = uint64_t(pick1 ? sv1 : sv0) | (pick1 ? (1ull << 15) : 0ull);
    const uint32_t* rr = pick1 ? r1 : r0;
    pack |= (uint64_t(rr[0] & 63u)) << 16;
    pack |= (uint64_t(rr[1] & 63u)) << 22;
    pack |= (uint64_t(rr[2] & 63u)) << 28;
    pack |= (uint64_t(rr[3] & 63u)) << 34;
    (isv ? gv.v_scl : gv.k_scl)[head_idx] = pack;
  }
}

__device__ __forceinline__ int rotg4_near_slot(const Ink2RotG4Visit& gv, int kp, int qpos) {
  if (kp < gv.sinks) return kp;
  if (gv.hot_slots <= 0 || kp <= qpos - gv.hot) return -1;
  const int h = kp % gv.hot_slots;
  return (gv.tags[h] == kp + 1) ? (gv.sinks + h) : -1;
}

__device__ __forceinline__ float4 rotg4_decode4(const uint8_t* payload, const uint64_t* scales,
                                                int pos, int Hkv, int hkv, int d0) {
  constexpr float kInv63 = 1.0f / 63.0f;
  const size_t head_idx = size_t(pos) * size_t(Hkv) + size_t(hkv);
  const uint64_t pack = __ldg(scales + head_idx);
  const uint16_t w16 = __ldg(reinterpret_cast<const uint16_t*>(payload + head_idx * 64 + size_t(d0 >> 1)));
  const uint32_t svb = static_cast<uint32_t>(pack & 0x7FFFu);
  const int grp = (d0 >> 5) & 3;
  const uint32_t rg = static_cast<uint32_t>((pack >> (16 + 6 * grp)) & 63ull);
  const uint32_t mode = static_cast<uint32_t>((pack >> 15) & 1ull);
  const float sc = (ink2_bf16_lo(svb) * kInv63) * static_cast<float>(rg);
  const float a_s = (mode ? (1.0f / 2.75f) : 2.556476593e-01f) * sc;
  const float b_s = mode ? 0.0f : (1.233338495e-03f * sc);
  const float d_s = mode ? 0.0f : (-1.274860278e-05f * sc);
  const float e_s = mode ? 0.0f : (4.470384738e-07f * sc);
  return make_float4(
      rotg4_eval_poly(w16 & 0xFu, a_s, b_s, d_s, e_s),
      rotg4_eval_poly((w16 >> 4) & 0xFu, a_s, b_s, d_s, e_s),
      rotg4_eval_poly((w16 >> 8) & 0xFu, a_s, b_s, d_s, e_s),
      rotg4_eval_poly((w16 >> 12) & 0xFu, a_s, b_s, d_s, e_s));
}

__device__ __forceinline__ float4 rotg4_load4(const Ink2RotG4Visit& gv, bool isv,
                                              int pos, int near_slot, int Hkv, int hkv, int d0) {
  if (near_slot >= 0) {
    const size_t off = (size_t(near_slot) * size_t(Hkv) + size_t(hkv)) * 128 + size_t(d0);
    const uint2 u = __ldg(reinterpret_cast<const uint2*>((isv ? gv.v_near : gv.k_near) + off));
    return make_float4(ink2_bf16_lo(u.x), ink2_bf16_hi(u.x), ink2_bf16_lo(u.y), ink2_bf16_hi(u.y));
  }
  return rotg4_decode4(isv ? gv.v_pay : gv.k_pay, isv ? gv.v_scl : gv.k_scl, pos, Hkv, hkv, d0);
}

__global__ void __launch_bounds__(32) k_qkvr_prep_rotg4(
    float* q, const float* k, const float* v, float* r,
    const void* q_scale, const void* r_scale, bool sc_f32,
    Ink2RotG4Visit gv, int Hq, int Hkv, int d_rel,
    int pos0, const int32_t* d_pos_ptr,
    float qk_clip, float r_clip, float v_eps, float log_floor, float log_alpha) {
  const int kind_h = blockIdx.x, t = blockIdx.y, lane = threadIdx.x;
  const int pos = (d_pos_ptr ? *d_pos_ptr : pos0) + t;
  const float tau = 1.0f + log_alpha * logf(fmaxf(1.0f, float(pos + 1) / log_floor));

  if (kind_h < Hq) {
    const int h = kind_h;
    const size_t off = (size_t(t) * size_t(Hq) + size_t(h)) * 128;
    const size_t soff = size_t(h) * 128;
    float vv[4];
    float ss = 0.0f;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
      const int d = g * 32 + lane;
      const float sc = sc_f32 ? static_cast<const float*>(q_scale)[soff + d]
                              : __bfloat162float(static_cast<const __nv_bfloat16*>(q_scale)[soff + d]);
      vv[g] = q[off + d] * sc;
      ss += vv[g] * vv[g];
    }
    ss = warp_sum(ss);
    const float mult = fminf(1.0f, qk_clip / (sqrtf(ss) + 1e-6f)) * tau;
    #pragma unroll
    for (int g = 0; g < 4; ++g) vv[g] *= mult;
    rotg4_rht128_fwd_strided(vv);
    #pragma unroll
    for (int g = 0; g < 4; ++g) q[off + g * 32 + lane] = vv[g];
    return;
  }
  int rem = kind_h - Hq;
  if (rem < Hkv) {
    const int h = rem;
    const size_t off = (size_t(t) * size_t(Hkv) + size_t(h)) * 128;
    float vv[4];
    float ss = 0.0f;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
      vv[g] = k[off + g * 32 + lane];
      ss += vv[g] * vv[g];
    }
    ss = warp_sum(ss);
    const float mult = fminf(1.0f, qk_clip / (sqrtf(ss) + 1e-6f));
    #pragma unroll
    for (int g = 0; g < 4; ++g) vv[g] *= mult;
    rotg4_rht128_fwd_strided(vv);
    rotg4_store_head(gv, false, pos, Hkv, h, vv);
    return;
  }
  rem -= Hkv;
  if (rem < Hkv) {
    const int h = rem;
    const size_t off = (size_t(t) * size_t(Hkv) + size_t(h)) * 128;
    float vv[4];
    float ss = 0.0f;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
      vv[g] = v[off + g * 32 + lane];
      ss += vv[g] * vv[g];
    }
    ss = warp_sum(ss);
    const float inv = rsqrtf(ss * (1.0f / 128.0f) + v_eps);
    #pragma unroll
    for (int g = 0; g < 4; ++g) vv[g] *= inv;
    rotg4_rht128_fwd_strided(vv);
    rotg4_store_head(gv, true, pos, Hkv, h, vv);
    return;
  }
  // r (d_rel = 16) is never rotated.
  const int h = rem - Hkv;
  const size_t off = (size_t(t) * size_t(Hq) + size_t(h)) * size_t(d_rel);
  const size_t soff = size_t(h) * size_t(d_rel);
  float val = 0.0f;
  if (lane < d_rel) {
    const float sc = sc_f32 ? static_cast<const float*>(r_scale)[soff + lane]
                            : __bfloat162float(static_cast<const __nv_bfloat16*>(r_scale)[soff + lane]);
    val = r[off + lane] * sc;
  }
  const float ss = warp_sum(val * val);
  if (lane < d_rel) {
    const float mult = fminf(1.0f, r_clip / (sqrtf(ss) + 1e-6f)) * tau;
    r[off + lane] = val * mult;
  }
}

template <bool KV_BF16>
__global__ void k_qkvr_prep(float* q, const float* k, const float* v, float* r,
                            const void* q_scale, const void* r_scale, bool sc_f32,
                            void* kc, void* vc, int Hq, int Hkv, int D, int d_rel,
                            int pos0, const int32_t* d_pos_ptr, int kv_cap, bool is_swa,
                            float qk_clip, float r_clip, float v_eps, float log_floor, float log_alpha) {
  __shared__ float sh[32];
  const int kind_h = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
  const int pos = (d_pos_ptr ? *d_pos_ptr : pos0) + t;
  const int slot = is_swa ? (pos % kv_cap) : pos;
  const float tau = is_swa ? 1.0f : (1.0f + log_alpha * logf(fmaxf(1.0f, float(pos + 1) / log_floor)));

  if (kind_h < Hq) {
    const int h = kind_h;
    const size_t off = (size_t(t) * size_t(Hq) + size_t(h)) * size_t(D) + size_t(tid);
    const size_t soff = size_t(h) * size_t(D) + size_t(tid);
    const float sc = sc_f32 ? static_cast<const float*>(q_scale)[soff]
                            : __bfloat162float(static_cast<const __nv_bfloat16*>(q_scale)[soff]);
    const float val = q[off] * sc;
    const float ss = block_sum(val * val, sh);
    const float mult = fminf(1.0f, qk_clip / (sqrtf(ss) + 1e-6f)) * tau;
    q[off] = val * mult;
    return;
  }
  int rem = kind_h - Hq;
  if (rem < Hkv) {
    const int h = rem;
    const float val = k[(size_t(t) * size_t(Hkv) + size_t(h)) * size_t(D) + size_t(tid)];
    const float ss = block_sum(val * val, sh);
    const float mult = fminf(1.0f, qk_clip / (sqrtf(ss) + 1e-6f));
    kv_store1<KV_BF16>(kc, (size_t(slot) * size_t(Hkv) + size_t(h)) * size_t(D) + size_t(tid), val * mult);
    return;
  }
  rem -= Hkv;
  if (rem < Hkv) {
    const int h = rem;
    const float val = v[(size_t(t) * size_t(Hkv) + size_t(h)) * size_t(D) + size_t(tid)];
    const float ss = block_sum(val * val, sh);
    const float inv = rsqrtf(ss / float(D) + v_eps);
    kv_store1<KV_BF16>(vc, (size_t(slot) * size_t(Hkv) + size_t(h)) * size_t(D) + size_t(tid), val * inv);
    return;
  }
  const int h = rem - Hkv;
  const size_t off = (size_t(t) * size_t(Hq) + size_t(h)) * size_t(d_rel) + size_t(tid);
  const size_t soff = size_t(h) * size_t(d_rel) + size_t(tid);
  float val = 0.0f;
  if (tid < d_rel) {
    const float sc = sc_f32 ? static_cast<const float*>(r_scale)[soff]
                            : __bfloat162float(static_cast<const __nv_bfloat16*>(r_scale)[soff]);
    val = r[off] * sc;
  }
  const float ss = block_sum(val * val, sh);
  if (tid < d_rel) {
    const float mult = fminf(1.0f, r_clip / (sqrtf(ss) + 1e-6f)) * tau;
    r[off] = val * mult;
  }
}

// ---- 8. Rel Bias (coalesced shared r + __ldg) ----
__global__ void k_rel_bias(const float* r, const void* rel_proj, bool proj_f32, float* rb,
                           int Hq, int d_rel, int extent) {
  __shared__ float sr[32];
  const int tid = threadIdx.x, h = blockIdx.y, t = blockIdx.z;
  const float* rv = r + (size_t(t) * size_t(Hq) + size_t(h)) * size_t(d_rel);
  if (tid < d_rel) sr[tid] = rv[tid];
  __syncthreads();
  const int col = blockIdx.x * blockDim.x + tid;
  if (col >= extent) return;
  float acc = 0.0f;
  for (int d = 0; d < d_rel; ++d) {
    const size_t pidx = size_t(d) * size_t(extent) + size_t(col);
    const float pv = proj_f32 ? __ldg(static_cast<const float*>(rel_proj) + pidx)
                              : ink2_bf16_lo(__ldg(reinterpret_cast<const uint16_t*>(rel_proj) + pidx));
    acc += sr[d] * pv;
  }
  rb[(size_t(t) * size_t(Hq) + size_t(h)) * size_t(extent) + size_t(col)] = acc;
}

// ---- 9. Attention (BF16/FP32 KV cache: T=1 decode, T=2..8 templatized verify, TC mma prefill) ----
template <bool KV_BF16>
__global__ void k_attn_decode(const float* q, const void* kc, const void* vc, const float* rb,
                              float* pm, float* pl, float* po, int pos, const int32_t* d_pos_ptr,
                              int kv_cap, int Hq, int Hkv, int D, int rel_extent, bool is_swa,
                              int swa, int chunk, int nchunks, float scale) {
  __shared__ float tgm[4], tgl[4], tgo[4][128];
  const int h = blockIdx.x, cid = blockIdx.y;
  const int sg = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int cur_pos = d_pos_ptr ? *d_pos_ptr : pos;
  const int lk = is_swa ? min(cur_pos + 1, swa) : (cur_pos + 1);
  int eff_chunk = chunk;
  if (d_pos_ptr) {
    eff_chunk = max(32, (lk + nchunks - 1) / nchunks);
    eff_chunk = (eff_chunk + 3) / 4 * 4;
  }
  const int c0 = (cur_pos + 1 - lk) + cid * eff_chunk;
  const int c1 = min(cur_pos + 1, c0 + eff_chunk);
  if (c0 >= c1) {
    if (sg == 0 && lane == 0) {
      const size_t idx = size_t(h) * size_t(nchunks) + size_t(cid);
      pm[idx] = -INFINITY;
      pl[idx] = 0.0f;
    }
    return;
  }
  const int hkv = h / (Hq / Hkv);
  const int d0 = lane * 4;
  const float4 qv = *reinterpret_cast<const float4*>(q + size_t(h) * size_t(D) + size_t(d0));
  float mw = -INFINITY, lw = 0.0f;
  float4 ow = make_float4(0, 0, 0, 0);
  for (int kp = c0 + sg; kp < c1; kp += 4) {
    const int slot = is_swa ? (kp % kv_cap) : kp;
    const size_t koff = (size_t(slot) * size_t(Hkv) + size_t(hkv)) * size_t(D) + size_t(d0);
    const float4 kf = kv_load4<KV_BF16>(kc, koff);
    const float dot = qv.x * kf.x + qv.y * kf.y + qv.z * kf.z + qv.w * kf.w;
    float sc = warp_sum(dot) * scale;
    const int dist = cur_pos - kp;
    if (dist < rel_extent) sc += rb[size_t(h) * size_t(rel_extent) + size_t(dist)];
    const float4 vv = kv_load4<KV_BF16>(vc, koff);
    if (lw == 0.0f) {
      mw = sc; lw = 1.0f; ow = vv;
    } else {
      const float nm = fmaxf(mw, sc);
      const float e1 = expf(mw - nm), e2 = expf(sc - nm);
      ow = make_float4(ow.x * e1 + vv.x * e2, ow.y * e1 + vv.y * e2,
                       ow.z * e1 + vv.z * e2, ow.w * e1 + vv.w * e2);
      lw = lw * e1 + e2;
      mw = nm;
    }
  }
  if (lane == 0) { tgm[sg] = mw; tgl[sg] = lw; }
  *reinterpret_cast<float4*>(&tgo[sg][d0]) = ow;
  __syncthreads();
  if (sg == 0) {
    float mm = -INFINITY, ll = 0.0f;
    float4 oo = make_float4(0, 0, 0, 0);
    for (int s = 0; s < 4; ++s) {
      const float l2 = tgl[s];
      if (l2 == 0.0f) continue;
      const float m2 = tgm[s];
      const float4 o2 = *reinterpret_cast<const float4*>(&tgo[s][d0]);
      if (ll == 0.0f) {
        mm = m2; ll = l2; oo = o2;
      } else {
        const float nm = fmaxf(mm, m2);
        const float e1 = expf(mm - nm), e2 = expf(m2 - nm);
        oo = make_float4(oo.x * e1 + o2.x * e2, oo.y * e1 + o2.y * e2,
                         oo.z * e1 + o2.z * e2, oo.w * e1 + o2.w * e2);
        ll = ll * e1 + l2 * e2;
        mm = nm;
      }
    }
    const size_t idx = size_t(h) * size_t(nchunks) + size_t(cid);
    if (lane == 0) { pm[idx] = mm; pl[idx] = ll; }
    *reinterpret_cast<float4*>(po + idx * size_t(D) + size_t(d0)) = oo;
  }
}

template <bool ROT_INV>
__global__ void __launch_bounds__(32) k_attn_decode_reduce(const float* pm, const float* pl, const float* po,
                                                           const float* sinks, const float* gate, float* out,
                                                           int D, int nchunks) {
  const int h = blockIdx.x, lane = threadIdx.x, d0 = lane * 4;
  float mm = sinks[h], ll = 1.0f;
  float4 oo = make_float4(0, 0, 0, 0);
  for (int cid = 0; cid < nchunks; ++cid) {
    const size_t idx = size_t(h) * size_t(nchunks) + size_t(cid);
    const float l2 = pl[idx];
    if (l2 == 0.0f) continue;
    const float m2 = pm[idx];
    const float4 o2 = *reinterpret_cast<const float4*>(po + idx * size_t(D) + size_t(d0));
    const float nm = fmaxf(mm, m2);
    const float e1 = expf(mm - nm), e2 = expf(m2 - nm);
    oo = make_float4(oo.x * e1 + o2.x * e2, oo.y * e1 + o2.y * e2,
                     oo.z * e1 + o2.z * e2, oo.w * e1 + o2.w * e2);
    ll = ll * e1 + l2 * e2;
    mm = nm;
  }
  const float invl = 1.0f / ll;
  float4 outv = make_float4(oo.x * invl, oo.y * invl, oo.z * invl, oo.w * invl);
  if constexpr (ROT_INV) {
    rotg4_inv_rht128_w32(outv);
  }
  const float4 g4 = *reinterpret_cast<const float4*>(gate + size_t(h) * size_t(D) + size_t(d0));
  *reinterpret_cast<float4*>(out + size_t(h) * size_t(D) + size_t(d0)) = make_float4(
      outv.x / (1.0f + expf(-g4.x)), outv.y / (1.0f + expf(-g4.y)),
      outv.z / (1.0f + expf(-g4.z)), outv.w / (1.0f + expf(-g4.w)));
}

__global__ void __launch_bounds__(128) k_attn_decode_rotg4(
    const float* q, Ink2RotG4Visit gv, const float* rb,
    float* pm, float* pl, float* po, int pos, const int32_t* d_pos_ptr,
    int Hq, int Hkv, int rel_extent, int chunk, int nchunks, float scale) {
  __shared__ float tgm[4], tgl[4], tgo[4][128];
  const int h = blockIdx.x, cid = blockIdx.y;
  const int sg = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int cur_pos = d_pos_ptr ? *d_pos_ptr : pos;
  const int lk = cur_pos + 1;
  int eff_chunk = chunk;
  if (d_pos_ptr) {
    eff_chunk = max(32, (lk + nchunks - 1) / nchunks);
    eff_chunk = (eff_chunk + 3) / 4 * 4;
  }
  const int c0 = cid * eff_chunk;
  const int c1 = min(cur_pos + 1, c0 + eff_chunk);
  if (c0 >= c1) {
    if (sg == 0 && lane == 0) {
      const size_t idx = size_t(h) * size_t(nchunks) + size_t(cid);
      pm[idx] = -INFINITY;
      pl[idx] = 0.0f;
    }
    return;
  }
  const int hkv = h / (Hq / Hkv);
  const int d0 = lane * 4;
  const float4 qv = *reinterpret_cast<const float4*>(q + size_t(h) * 128 + size_t(d0));
  float mw = -INFINITY, lw = 0.0f;
  float4 ow = make_float4(0, 0, 0, 0);
  for (int kp = c0 + sg; kp < c1; kp += 4) {
    const int ns = rotg4_near_slot(gv, kp, cur_pos);
    const float4 kf = rotg4_load4(gv, false, kp, ns, Hkv, hkv, d0);
    const float dot = qv.x * kf.x + qv.y * kf.y + qv.z * kf.z + qv.w * kf.w;
    float sc = warp_sum(dot) * scale;
    const int dist = cur_pos - kp;
    if (dist < rel_extent) sc += rb[size_t(h) * size_t(rel_extent) + size_t(dist)];
    const float4 vv = rotg4_load4(gv, true, kp, ns, Hkv, hkv, d0);
    if (lw == 0.0f) {
      mw = sc; lw = 1.0f; ow = vv;
    } else {
      const float nm = fmaxf(mw, sc);
      const float e1 = expf(mw - nm), e2 = expf(sc - nm);
      ow = make_float4(ow.x * e1 + vv.x * e2, ow.y * e1 + vv.y * e2,
                       ow.z * e1 + vv.z * e2, ow.w * e1 + vv.w * e2);
      lw = lw * e1 + e2;
      mw = nm;
    }
  }
  if (lane == 0) { tgm[sg] = mw; tgl[sg] = lw; }
  *reinterpret_cast<float4*>(&tgo[sg][d0]) = ow;
  __syncthreads();
  if (sg == 0) {
    float mm = -INFINITY, ll = 0.0f;
    float4 oo = make_float4(0, 0, 0, 0);
    for (int s = 0; s < 4; ++s) {
      const float l2 = tgl[s];
      if (l2 == 0.0f) continue;
      const float m2 = tgm[s];
      const float4 o2 = *reinterpret_cast<const float4*>(&tgo[s][d0]);
      if (ll == 0.0f) {
        mm = m2; ll = l2; oo = o2;
      } else {
        const float nm = fmaxf(mm, m2);
        const float e1 = expf(mm - nm), e2 = expf(m2 - nm);
        oo = make_float4(oo.x * e1 + o2.x * e2, oo.y * e1 + o2.y * e2,
                         oo.z * e1 + o2.z * e2, oo.w * e1 + o2.w * e2);
        ll = ll * e1 + l2 * e2;
        mm = nm;
      }
    }
    const size_t idx = size_t(h) * size_t(nchunks) + size_t(cid);
    if (lane == 0) { pm[idx] = mm; pl[idx] = ll; }
    *reinterpret_cast<float4*>(po + idx * 128 + size_t(d0)) = oo;
  }
}

template <int TT, bool KV_BF16>
__global__ void k_attn_verify_tm(const float* q, const void* kc, const void* vc, const float* rb,
                                 float* pm, float* pl, float* po, int pos0, const int32_t* d_pos_ptr,
                                 int kv_cap, int Hq, int Hkv, int D, int rel_extent, bool is_swa,
                                 int swa, int nchunks, float scale) {
  __shared__ float tgm[4], tgl[4], tgo[4][128];
  const int h = blockIdx.x, cid = blockIdx.y;
  const int sg = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int cur_pos = d_pos_ptr ? *d_pos_ptr : pos0;
  const int k_min = (is_swa && cur_pos + 1 > swa) ? (cur_pos + 1 - swa) : 0;
  const int k_max = cur_pos + TT;
  const int lk = k_max - k_min;
  int eff_chunk = max(32, (lk + nchunks - 1) / nchunks);
  eff_chunk = (eff_chunk + 3) / 4 * 4;
  const int c0 = k_min + cid * eff_chunk;
  const int c1 = min(k_max, c0 + eff_chunk);
  if (c0 >= c1) {
    if (sg == 0 && lane == 0) {
      #pragma unroll
      for (int t = 0; t < TT; ++t) {
        const size_t idx = (size_t(t) * size_t(Hq) + size_t(h)) * size_t(nchunks) + size_t(cid);
        pm[idx] = -INFINITY;
        pl[idx] = 0.0f;
      }
    }
    return;
  }

  const int hkv = h / (Hq / Hkv);
  const int d0 = lane * 4;
  float4 qv[TT], ow[TT];
  float mw[TT], lw[TT];
  #pragma unroll
  for (int t = 0; t < TT; ++t) {
    qv[t] = *reinterpret_cast<const float4*>(q + (size_t(t) * size_t(Hq) + size_t(h)) * size_t(D) + size_t(d0));
    mw[t] = -INFINITY;
    lw[t] = 0.0f;
    ow[t] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  }

  for (int kp = c0 + sg; kp < c1; kp += 4) {
    const int slot = is_swa ? (kp % kv_cap) : kp;
    const size_t koff = (size_t(slot) * size_t(Hkv) + size_t(hkv)) * size_t(D) + size_t(d0);
    const float4 kv = kv_load4<KV_BF16>(kc, koff);
    const float4 vv = kv_load4<KV_BF16>(vc, koff);
    #pragma unroll
    for (int t = 0; t < TT; ++t) {
      const int qpos = cur_pos + t;
      const int t_min = (is_swa && qpos + 1 > swa) ? (qpos + 1 - swa) : 0;
      if (kp < t_min || kp > qpos) continue;
      float sc = warp_sum(qv[t].x * kv.x + qv[t].y * kv.y + qv[t].z * kv.z + qv[t].w * kv.w) * scale;
      const int dist = qpos - kp;
      if (dist < rel_extent) sc += rb[(size_t(t) * size_t(Hq) + size_t(h)) * size_t(rel_extent) + size_t(dist)];
      if (lw[t] == 0.0f) {
        mw[t] = sc; lw[t] = 1.0f; ow[t] = vv;
      } else {
        const float nm = fmaxf(mw[t], sc);
        const float e1 = expf(mw[t] - nm), e2 = expf(sc - nm);
        ow[t] = make_float4(ow[t].x * e1 + vv.x * e2, ow[t].y * e1 + vv.y * e2,
                            ow[t].z * e1 + vv.z * e2, ow[t].w * e1 + vv.w * e2);
        lw[t] = lw[t] * e1 + e2;
        mw[t] = nm;
      }
    }
  }

  #pragma unroll
  for (int t = 0; t < TT; ++t) {
    if (lane == 0) { tgm[sg] = mw[t]; tgl[sg] = lw[t]; }
    *reinterpret_cast<float4*>(&tgo[sg][d0]) = ow[t];
    __syncthreads();
    if (sg == 0) {
      float mm = -INFINITY, ll = 0.0f;
      float4 oo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      for (int s = 0; s < 4; ++s) {
        const float l2 = tgl[s];
        if (l2 == 0.0f) continue;
        const float m2 = tgm[s];
        const float4 o2 = *reinterpret_cast<const float4*>(&tgo[s][d0]);
        if (ll == 0.0f) { mm = m2; ll = l2; oo = o2; }
        else {
          const float nm = fmaxf(mm, m2);
          const float e1 = expf(mm - nm), e2 = expf(m2 - nm);
          oo = make_float4(oo.x * e1 + o2.x * e2, oo.y * e1 + o2.y * e2,
                           oo.z * e1 + o2.z * e2, oo.w * e1 + o2.w * e2);
          ll = ll * e1 + l2 * e2;
          mm = nm;
        }
      }
      const size_t out_idx = (size_t(t) * size_t(Hq) + size_t(h)) * size_t(nchunks) + size_t(cid);
      if (lane == 0) { pm[out_idx] = mm; pl[out_idx] = ll; }
      *reinterpret_cast<float4*>(po + out_idx * size_t(D) + size_t(d0)) = oo;
    }
    __syncthreads();
  }
}

template <bool ROT_INV>
__global__ void __launch_bounds__(32) k_attn_verify_reduce(const float* pm, const float* pl, const float* po,
                                                           const float* sinks, const float* gate, float* out,
                                                           int Hq, int D, int nchunks) {
  const int h = blockIdx.x, t = blockIdx.y, d0 = (threadIdx.x & 31) * 4;
  float mm = sinks[size_t(t) * size_t(Hq) + size_t(h)], ll = 1.0f;
  float4 oo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  const size_t row_base = (size_t(t) * size_t(Hq) + size_t(h)) * size_t(nchunks);
  for (int cid = 0; cid < nchunks; ++cid) {
    const size_t idx = row_base + size_t(cid);
    const float l2 = pl[idx];
    if (l2 == 0.0f) continue;
    const float m2 = pm[idx];
    const float4 o2 = *reinterpret_cast<const float4*>(po + idx * size_t(D) + size_t(d0));
    const float nm = fmaxf(mm, m2);
    const float e1 = expf(mm - nm), e2 = expf(m2 - nm);
    oo = make_float4(oo.x * e1 + o2.x * e2, oo.y * e1 + o2.y * e2,
                     oo.z * e1 + o2.z * e2, oo.w * e1 + o2.w * e2);
    ll = ll * e1 + l2 * e2;
    mm = nm;
  }
  const size_t qoff = (size_t(t) * size_t(Hq) + size_t(h)) * size_t(D) + size_t(d0);
  const float invl = 1.0f / ll;
  float4 outv = make_float4(oo.x * invl, oo.y * invl, oo.z * invl, oo.w * invl);
  if constexpr (ROT_INV) {
    rotg4_inv_rht128_w32(outv);
  }
  const float4 g4 = *reinterpret_cast<const float4*>(gate + qoff);
  *reinterpret_cast<float4*>(out + qoff) = make_float4(
      outv.x / (1.0f + expf(-g4.x)), outv.y / (1.0f + expf(-g4.y)),
      outv.z / (1.0f + expf(-g4.z)), outv.w / (1.0f + expf(-g4.w)));
}

template <int TT>
__global__ void __launch_bounds__(128) k_attn_verify_tm_rotg4(
    const float* q, Ink2RotG4Visit gv, const float* rb,
    float* pm, float* pl, float* po, int pos0, const int32_t* d_pos_ptr,
    int Hq, int Hkv, int rel_extent, int nchunks, float scale) {
  __shared__ float tgm[4], tgl[4], tgo[4][128];
  const int h = blockIdx.x, cid = blockIdx.y;
  const int sg = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int cur_pos = d_pos_ptr ? *d_pos_ptr : pos0;
  const int k_max = cur_pos + TT;
  int eff_chunk = max(32, (k_max + nchunks - 1) / nchunks);
  eff_chunk = (eff_chunk + 3) / 4 * 4;
  const int c0 = cid * eff_chunk;
  const int c1 = min(k_max, c0 + eff_chunk);
  if (c0 >= c1) {
    if (sg == 0 && lane == 0) {
      #pragma unroll
      for (int t = 0; t < TT; ++t) {
        const size_t idx = (size_t(t) * size_t(Hq) + size_t(h)) * size_t(nchunks) + size_t(cid);
        pm[idx] = -INFINITY;
        pl[idx] = 0.0f;
      }
    }
    return;
  }

  const int hkv = h / (Hq / Hkv);
  const int d0 = lane * 4;
  float4 qv[TT], ow[TT];
  float mw[TT], lw[TT];
  #pragma unroll
  for (int t = 0; t < TT; ++t) {
    qv[t] = *reinterpret_cast<const float4*>(q + (size_t(t) * size_t(Hq) + size_t(h)) * 128 + size_t(d0));
    mw[t] = -INFINITY;
    lw[t] = 0.0f;
    ow[t] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  }

  for (int kp = c0 + sg; kp < c1; kp += 4) {
    const int near_min = rotg4_near_slot(gv, kp, cur_pos);
    const int near_max = rotg4_near_slot(gv, kp, cur_pos + TT - 1);
    const bool straddle = (near_min != near_max);
    float4 kv_near_v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 vv_near_v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 kv_cold_v, vv_cold_v;
    if (!straddle) {
      kv_cold_v = rotg4_load4(gv, false, kp, near_max, Hkv, hkv, d0);
      vv_cold_v = rotg4_load4(gv, true, kp, near_max, Hkv, hkv, d0);
    } else {
      kv_near_v = rotg4_load4(gv, false, kp, near_min, Hkv, hkv, d0);
      vv_near_v = rotg4_load4(gv, true, kp, near_min, Hkv, hkv, d0);
      kv_cold_v = rotg4_load4(gv, false, kp, -1, Hkv, hkv, d0);
      vv_cold_v = rotg4_load4(gv, true, kp, -1, Hkv, hkv, d0);
    }
    #pragma unroll
    for (int t = 0; t < TT; ++t) {
      const int qpos = cur_pos + t;
      if (kp > qpos) continue;
      const bool use_near = straddle && (kp > qpos - gv.hot);
      const float4 kv = use_near ? kv_near_v : kv_cold_v;
      const float4 vv = use_near ? vv_near_v : vv_cold_v;
      float sc = warp_sum(qv[t].x * kv.x + qv[t].y * kv.y + qv[t].z * kv.z + qv[t].w * kv.w) * scale;
      const int dist = qpos - kp;
      if (dist < rel_extent) sc += rb[(size_t(t) * size_t(Hq) + size_t(h)) * size_t(rel_extent) + size_t(dist)];
      if (lw[t] == 0.0f) {
        mw[t] = sc; lw[t] = 1.0f; ow[t] = vv;
      } else {
        const float nm = fmaxf(mw[t], sc);
        const float e1 = expf(mw[t] - nm), e2 = expf(sc - nm);
        ow[t] = make_float4(ow[t].x * e1 + vv.x * e2, ow[t].y * e1 + vv.y * e2,
                            ow[t].z * e1 + vv.z * e2, ow[t].w * e1 + vv.w * e2);
        lw[t] = lw[t] * e1 + e2;
        mw[t] = nm;
      }
    }
  }

  #pragma unroll
  for (int t = 0; t < TT; ++t) {
    if (lane == 0) { tgm[sg] = mw[t]; tgl[sg] = lw[t]; }
    *reinterpret_cast<float4*>(&tgo[sg][d0]) = ow[t];
    __syncthreads();
    if (sg == 0) {
      float mm = -INFINITY, ll = 0.0f;
      float4 oo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      for (int s = 0; s < 4; ++s) {
        const float l2 = tgl[s];
        if (l2 == 0.0f) continue;
        const float m2 = tgm[s];
        const float4 o2 = *reinterpret_cast<const float4*>(&tgo[s][d0]);
        if (ll == 0.0f) { mm = m2; ll = l2; oo = o2; }
        else {
          const float nm = fmaxf(mm, m2);
          const float e1 = expf(mm - nm), e2 = expf(m2 - nm);
          oo = make_float4(oo.x * e1 + o2.x * e2, oo.y * e1 + o2.y * e2,
                           oo.z * e1 + o2.z * e2, oo.w * e1 + o2.w * e2);
          ll = ll * e1 + l2 * e2;
          mm = nm;
        }
      }
      const size_t out_idx = (size_t(t) * size_t(Hq) + size_t(h)) * size_t(nchunks) + size_t(cid);
      if (lane == 0) { pm[out_idx] = mm; pl[out_idx] = ll; }
      *reinterpret_cast<float4*>(po + out_idx * 128 + size_t(d0)) = oo;
    }
    __syncthreads();
  }
}

template <bool KV_BF16>
__global__ void k_attn_prefill(const float* q, const void* kc, const void* vc, const float* rb,
                               const float* sinks, const float* gate, float* out, int pos0, int kv_cap,
                               int Hq, int Hkv, int D, int rel_extent, bool is_swa, int swa, float scale) {
  __shared__ float tgm[4], tgl[4], tgo[4][128];
  const int h = blockIdx.x, t = blockIdx.y;
  const int sg = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int hkv = h / (Hq / Hkv), qpos = pos0 + t, d0 = lane * 4;
  const size_t qoff = (size_t(t) * size_t(Hq) + size_t(h)) * size_t(D) + size_t(d0);
  const float4 qv = *reinterpret_cast<const float4*>(q + qoff);
  const float* rbh = rb + (size_t(t) * size_t(Hq) + size_t(h)) * size_t(rel_extent);
  const int lk = is_swa ? min(qpos + 1, swa) : (qpos + 1);
  const int c0 = qpos + 1 - lk;
  float mw = -INFINITY, lw = 0.0f;
  float4 ow = make_float4(0, 0, 0, 0);
  for (int kp = c0 + sg; kp <= qpos; kp += 4) {
    const int slot = is_swa ? (kp % kv_cap) : kp;
    const size_t koff = (size_t(slot) * size_t(Hkv) + size_t(hkv)) * size_t(D) + size_t(d0);
    const float4 kf = kv_load4<KV_BF16>(kc, koff);
    const float dot = qv.x * kf.x + qv.y * kf.y + qv.z * kf.z + qv.w * kf.w;
    float sc = warp_sum(dot) * scale;
    const int dist = qpos - kp;
    if (dist < rel_extent) sc += rbh[dist];
    const float4 vv = kv_load4<KV_BF16>(vc, koff);
    if (lw == 0.0f) {
      mw = sc; lw = 1.0f; ow = vv;
    } else {
      const float nm = fmaxf(mw, sc);
      const float e1 = expf(mw - nm), e2 = expf(sc - nm);
      ow = make_float4(ow.x * e1 + vv.x * e2, ow.y * e1 + vv.y * e2,
                       ow.z * e1 + vv.z * e2, ow.w * e1 + vv.w * e2);
      lw = lw * e1 + e2;
      mw = nm;
    }
  }
  if (lane == 0) { tgm[sg] = mw; tgl[sg] = lw; }
  *reinterpret_cast<float4*>(&tgo[sg][d0]) = ow;
  __syncthreads();
  if (sg == 0) {
    float mm = sinks[size_t(t) * size_t(Hq) + size_t(h)], ll = 1.0f;
    float4 oo = make_float4(0, 0, 0, 0);
    for (int s = 0; s < 4; ++s) {
      const float l2 = tgl[s];
      if (l2 == 0.0f) continue;
      const float m2 = tgm[s];
      const float4 o2 = *reinterpret_cast<const float4*>(&tgo[s][d0]);
      const float nm = fmaxf(mm, m2);
      const float e1 = expf(mm - nm), e2 = expf(m2 - nm);
      oo = make_float4(oo.x * e1 + o2.x * e2, oo.y * e1 + o2.y * e2,
                       oo.z * e1 + o2.z * e2, oo.w * e1 + o2.w * e2);
      ll = ll * e1 + l2 * e2;
      mm = nm;
    }
    const float4 g4 = *reinterpret_cast<const float4*>(gate + qoff);
    const float invl = 1.0f / ll;
    *reinterpret_cast<float4*>(out + qoff) = make_float4(
        (oo.x * invl) / (1.0f + expf(-g4.x)), (oo.y * invl) / (1.0f + expf(-g4.y)),
        (oo.z * invl) / (1.0f + expf(-g4.z)), (oo.w * invl) / (1.0f + expf(-g4.w)));
  }
}

// Blackwell Tensor Core BF16 FlashAttention prefill (BM_Q=16, BN_KV=32, GQA=3, D=128) reading BF16/FP32 KV cache
template <bool KV_BF16>
__global__ void k_attn_prefill_tc(const float* q, const void* kc, const void* vc, const float* rb,
                                  const float* sinks, const float* gate, float* out, int T, int pos0, int kv_cap,
                                  int Hq, int Hkv, int rel_extent, bool is_swa, int swa, float scale) {
  __shared__ __nv_bfloat16 sh_K[32][136];
  __shared__ __nv_bfloat16 sh_V[128][34];
  const int t0 = blockIdx.x * 16;
  const int hkv = blockIdx.y;
  const int tid = threadIdx.x;  // 96 threads = 3 warps (1 per GQA Q head)
  const int wg = tid >> 5, lane = tid & 31;
  const int h = hkv * 3 + wg;
  const int gid = lane >> 2, t4 = lane & 3;
  const int r0 = t0 + gid, r1 = t0 + gid + 8;

  uint32_t q_reg[8][4];
  #pragma unroll
  for (int kd = 0; kd < 8; ++kd) {
    const int k0 = kd * 16;
    if (r0 < T) {
      const float* qr0 = q + (size_t(r0) * size_t(Hq) + size_t(h)) * 128 + k0;
      q_reg[kd][0] = pack_bf2_f32(qr0[t4 * 2], qr0[t4 * 2 + 1]);
      q_reg[kd][2] = pack_bf2_f32(qr0[8 + t4 * 2], qr0[8 + t4 * 2 + 1]);
    } else {
      q_reg[kd][0] = 0u; q_reg[kd][2] = 0u;
    }
    if (r1 < T) {
      const float* qr1 = q + (size_t(r1) * size_t(Hq) + size_t(h)) * 128 + k0;
      q_reg[kd][1] = pack_bf2_f32(qr1[t4 * 2], qr1[t4 * 2 + 1]);
      q_reg[kd][3] = pack_bf2_f32(qr1[8 + t4 * 2], qr1[8 + t4 * 2 + 1]);
    } else {
      q_reg[kd][1] = 0u; q_reg[kd][3] = 0u;
    }
  }

  const int qpos0 = pos0 + t0;
  const int qpos_last = pos0 + min(T, t0 + 16) - 1;
  const int kp_start = is_swa ? max(0, qpos0 + 1 - swa) : 0;
  const int kp_end = qpos_last;
  const int qp0 = pos0 + r0, qp1 = pos0 + r1;

  float m0 = (r0 < T) ? sinks[size_t(r0) * size_t(Hq) + size_t(h)] : 0.0f;
  float m1 = (r1 < T) ? sinks[size_t(r1) * size_t(Hq) + size_t(h)] : 0.0f;
  float l0 = 1.0f, l1 = 1.0f;
  float O[16][4];
  #pragma unroll
  for (int nt = 0; nt < 16; ++nt) O[nt][0] = O[nt][1] = O[nt][2] = O[nt][3] = 0.0f;

  const float* rbp0 = (r0 < T) ? (rb + (size_t(r0) * size_t(Hq) + size_t(h)) * size_t(rel_extent)) : nullptr;
  const float* rbp1 = (r1 < T) ? (rb + (size_t(r1) * size_t(Hq) + size_t(h)) * size_t(rel_extent)) : nullptr;

  for (int kp_blk = kp_start; kp_blk <= kp_end; kp_blk += 32) {
    // Load 32x128 FP32 K and V across 96 threads (1024 float4s), packing into BF16 SMEM
    for (int idx = tid; idx < 1024; idx += 96) {
      const int kp_loc = idx >> 5;
      const int d4 = (idx & 31) * 4;
      const int kp = kp_blk + kp_loc;
      if (kp <= kp_end) {
        const int slot = is_swa ? (kp % kv_cap) : kp;
        const size_t koff = (size_t(slot) * size_t(Hkv) + size_t(hkv)) * 128 + size_t(d4);
        if constexpr (KV_BF16) {
          const uint2 kv_u = __ldg(reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(kc) + koff));
          uint32_t* sk = reinterpret_cast<uint32_t*>(&sh_K[kp_loc][d4]);
          sk[0] = kv_u.x;
          sk[1] = kv_u.y;
          const uint2 vv_u = __ldg(reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(vc) + koff));
          const __nv_bfloat16* vb = reinterpret_cast<const __nv_bfloat16*>(&vv_u);
          sh_V[d4 + 0][kp_loc] = vb[0];
          sh_V[d4 + 1][kp_loc] = vb[1];
          sh_V[d4 + 2][kp_loc] = vb[2];
          sh_V[d4 + 3][kp_loc] = vb[3];
        } else {
          const float4 kv = *reinterpret_cast<const float4*>(static_cast<const float*>(kc) + koff);
          uint32_t* sk = reinterpret_cast<uint32_t*>(&sh_K[kp_loc][d4]);
          sk[0] = pack_bf2_f32(kv.x, kv.y);
          sk[1] = pack_bf2_f32(kv.z, kv.w);
          const float4 vv = *reinterpret_cast<const float4*>(static_cast<const float*>(vc) + koff);
          sh_V[d4 + 0][kp_loc] = __float2bfloat16_rn(vv.x);
          sh_V[d4 + 1][kp_loc] = __float2bfloat16_rn(vv.y);
          sh_V[d4 + 2][kp_loc] = __float2bfloat16_rn(vv.z);
          sh_V[d4 + 3][kp_loc] = __float2bfloat16_rn(vv.w);
        }
      } else {
        *reinterpret_cast<uint2*>(&sh_K[kp_loc][d4]) = make_uint2(0u, 0u);
        sh_V[d4 + 0][kp_loc] = __float2bfloat16_rn(0.0f);
        sh_V[d4 + 1][kp_loc] = __float2bfloat16_rn(0.0f);
        sh_V[d4 + 2][kp_loc] = __float2bfloat16_rn(0.0f);
        sh_V[d4 + 3][kp_loc] = __float2bfloat16_rn(0.0f);
      }
    }
    __syncthreads();

    float S[4][4];
    #pragma unroll
    for (int kt = 0; kt < 4; ++kt) S[kt][0] = S[kt][1] = S[kt][2] = S[kt][3] = 0.0f;
    #pragma unroll
    for (int kd = 0; kd < 8; ++kd) {
      const int k0 = kd * 16;
      #pragma unroll
      for (int kt = 0; kt < 4; ++kt) {
        uint32_t b_frag[2];
        const int br = kt * 8 + (lane & 7);
        const int bc = k0 + ((lane & 8) ? 8 : 0);
        ldmatrix_x2(b_frag, &sh_K[br][bc]);
        mma_m16n8k16_bf16(S[kt], q_reg[kd], b_frag, S[kt]);
      }
    }

    #pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
      const int c0 = kp_blk + kt * 8 + t4 * 2;
      const int c1 = c0 + 1;
      if (r0 < T && c0 <= qp0 && (!is_swa || (qp0 - c0) < swa)) {
        const int d = qp0 - c0;
        S[kt][0] = S[kt][0] * scale + (d < rel_extent ? rbp0[d] : 0.0f);
      } else {
        S[kt][0] = -INFINITY;
      }
      if (r0 < T && c1 <= qp0 && (!is_swa || (qp0 - c1) < swa)) {
        const int d = qp0 - c1;
        S[kt][1] = S[kt][1] * scale + (d < rel_extent ? rbp0[d] : 0.0f);
      } else {
        S[kt][1] = -INFINITY;
      }
      if (r1 < T && c0 <= qp1 && (!is_swa || (qp1 - c0) < swa)) {
        const int d = qp1 - c0;
        S[kt][2] = S[kt][2] * scale + (d < rel_extent ? rbp1[d] : 0.0f);
      } else {
        S[kt][2] = -INFINITY;
      }
      if (r1 < T && c1 <= qp1 && (!is_swa || (qp1 - c1) < swa)) {
        const int d = qp1 - c1;
        S[kt][3] = S[kt][3] * scale + (d < rel_extent ? rbp1[d] : 0.0f);
      } else {
        S[kt][3] = -INFINITY;
      }
    }

    float rm0 = fmaxf(fmaxf(S[0][0], S[0][1]), fmaxf(S[1][0], S[1][1]));
    rm0 = fmaxf(rm0, fmaxf(fmaxf(S[2][0], S[2][1]), fmaxf(S[3][0], S[3][1])));
    rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
    rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));

    float rm1 = fmaxf(fmaxf(S[0][2], S[0][3]), fmaxf(S[1][2], S[1][3]));
    rm1 = fmaxf(rm1, fmaxf(fmaxf(S[2][2], S[2][3]), fmaxf(S[3][2], S[3][3])));
    rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
    rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));

    const float nm0 = fmaxf(m0, rm0), nm1 = fmaxf(m1, rm1);
    const float eo0 = expf(m0 - nm0), eo1 = expf(m1 - nm1);

    float lp0 = 0.0f, lp1 = 0.0f;
    #pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
      S[kt][0] = expf(S[kt][0] - nm0);
      S[kt][1] = expf(S[kt][1] - nm0);
      S[kt][2] = expf(S[kt][2] - nm1);
      S[kt][3] = expf(S[kt][3] - nm1);
      lp0 += S[kt][0] + S[kt][1];
      lp1 += S[kt][2] + S[kt][3];
    }
    lp0 += __shfl_xor_sync(0xffffffffu, lp0, 1);
    lp0 += __shfl_xor_sync(0xffffffffu, lp0, 2);
    lp1 += __shfl_xor_sync(0xffffffffu, lp1, 1);
    lp1 += __shfl_xor_sync(0xffffffffu, lp1, 2);

    l0 = l0 * eo0 + lp0;
    l1 = l1 * eo1 + lp1;
    m0 = nm0; m1 = nm1;

    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
      O[nt][0] *= eo0; O[nt][1] *= eo0;
      O[nt][2] *= eo1; O[nt][3] *= eo1;
    }

    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      uint32_t a_frag[4];
      const int k0_p = ks * 2;
      a_frag[0] = pack_bf2_f32(S[k0_p][0], S[k0_p][1]);
      a_frag[1] = pack_bf2_f32(S[k0_p][2], S[k0_p][3]);
      a_frag[2] = pack_bf2_f32(S[k0_p + 1][0], S[k0_p + 1][1]);
      a_frag[3] = pack_bf2_f32(S[k0_p + 1][2], S[k0_p + 1][3]);
      const int kp_base = ks * 16;
      #pragma unroll
      for (int nt = 0; nt < 16; ++nt) {
        uint32_t b_frag[2];
        const int d_row = nt * 8 + gid;
        memcpy(&b_frag[0], &sh_V[d_row][kp_base + t4 * 2], 4);
        memcpy(&b_frag[1], &sh_V[d_row][kp_base + 8 + t4 * 2], 4);
        mma_m16n8k16_bf16(O[nt], a_frag, b_frag, O[nt]);
      }
    }
    __syncthreads();
  }

  const float invl0 = 1.0f / l0, invl1 = 1.0f / l1;
  if (r0 < T) {
    const size_t base0 = (size_t(r0) * size_t(Hq) + size_t(h)) * 128 + size_t(t4 * 2);
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
      const float g0 = gate[base0 + nt * 8 + 0], g1 = gate[base0 + nt * 8 + 1];
      out[base0 + nt * 8 + 0] = (O[nt][0] * invl0) / (1.0f + expf(-g0));
      out[base0 + nt * 8 + 1] = (O[nt][1] * invl0) / (1.0f + expf(-g1));
    }
  }
  if (r1 < T) {
    const size_t base1 = (size_t(r1) * size_t(Hq) + size_t(h)) * 128 + size_t(t4 * 2);
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
      const float g0 = gate[base1 + nt * 8 + 0], g1 = gate[base1 + nt * 8 + 1];
      out[base1 + nt * 8 + 0] = (O[nt][2] * invl1) / (1.0f + expf(-g0));
      out[base1 + nt * 8 + 1] = (O[nt][3] * invl1) / (1.0f + expf(-g1));
    }
  }
}

__global__ void __launch_bounds__(128) k_attn_prefill_rotg4(
    const float* q, Ink2RotG4Visit gv, const float* rb,
    const float* sinks, const float* gate, float* out, int pos0,
    int Hq, int Hkv, int rel_extent, float scale) {
  __shared__ float tgm[4], tgl[4], tgo[4][128];
  const int h = blockIdx.x, t = blockIdx.y;
  const int sg = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int hkv = h / (Hq / Hkv), qpos = pos0 + t, d0 = lane * 4;
  const size_t qoff = (size_t(t) * size_t(Hq) + size_t(h)) * 128 + size_t(d0);
  const float4 qv = *reinterpret_cast<const float4*>(q + qoff);
  const float* rbh = rb + (size_t(t) * size_t(Hq) + size_t(h)) * size_t(rel_extent);
  float mw = -INFINITY, lw = 0.0f;
  float4 ow = make_float4(0, 0, 0, 0);
  for (int kp = sg; kp <= qpos; kp += 4) {
    const int ns = rotg4_near_slot(gv, kp, qpos);
    const float4 kf = rotg4_load4(gv, false, kp, ns, Hkv, hkv, d0);
    const float dot = qv.x * kf.x + qv.y * kf.y + qv.z * kf.z + qv.w * kf.w;
    float sc = warp_sum(dot) * scale;
    const int dist = qpos - kp;
    if (dist < rel_extent) sc += rbh[dist];
    const float4 vv = rotg4_load4(gv, true, kp, ns, Hkv, hkv, d0);
    if (lw == 0.0f) {
      mw = sc; lw = 1.0f; ow = vv;
    } else {
      const float nm = fmaxf(mw, sc);
      const float e1 = expf(mw - nm), e2 = expf(sc - nm);
      ow = make_float4(ow.x * e1 + vv.x * e2, ow.y * e1 + vv.y * e2,
                       ow.z * e1 + vv.z * e2, ow.w * e1 + vv.w * e2);
      lw = lw * e1 + e2;
      mw = nm;
    }
  }
  if (lane == 0) { tgm[sg] = mw; tgl[sg] = lw; }
  *reinterpret_cast<float4*>(&tgo[sg][d0]) = ow;
  __syncthreads();
  if (sg == 0) {
    float mm = sinks[size_t(t) * size_t(Hq) + size_t(h)], ll = 1.0f;
    float4 oo = make_float4(0, 0, 0, 0);
    for (int s = 0; s < 4; ++s) {
      const float l2 = tgl[s];
      if (l2 == 0.0f) continue;
      const float m2 = tgm[s];
      const float4 o2 = *reinterpret_cast<const float4*>(&tgo[s][d0]);
      const float nm = fmaxf(mm, m2);
      const float e1 = expf(mm - nm), e2 = expf(m2 - nm);
      oo = make_float4(oo.x * e1 + o2.x * e2, oo.y * e1 + o2.y * e2,
                       oo.z * e1 + o2.z * e2, oo.w * e1 + o2.w * e2);
      ll = ll * e1 + l2 * e2;
      mm = nm;
    }
    const float invl = 1.0f / ll;
    float4 outv = make_float4(oo.x * invl, oo.y * invl, oo.z * invl, oo.w * invl);
    rotg4_inv_rht128_w32(outv);
    const float4 g4 = *reinterpret_cast<const float4*>(gate + qoff);
    *reinterpret_cast<float4*>(out + qoff) = make_float4(
        outv.x / (1.0f + expf(-g4.x)), outv.y / (1.0f + expf(-g4.y)),
        outv.z / (1.0f + expf(-g4.z)), outv.w / (1.0f + expf(-g4.w)));
  }
}

// Tensor Core BF16 FlashAttention prefill (BM_Q=16, BN_KV=32, GQA=3, D=128) reading RotG4-128 + BF16 near KV cache.
__global__ void __launch_bounds__(96) k_attn_prefill_tc_rotg4(
    const float* q, Ink2RotG4Visit gv, const float* rb,
    const float* sinks, const float* gate, float* out, int T, int pos0,
    int Hq, int Hkv, int rel_extent, float scale) {
  __shared__ __nv_bfloat16 sh_K[32][136];
  __shared__ __nv_bfloat16 sh_V[128][34];
  const int t0 = blockIdx.x * 16;
  const int hkv = blockIdx.y;
  const int tid = threadIdx.x;  // 96 threads = 3 warps (1 per GQA Q head)
  const int wg = tid >> 5, lane = tid & 31;
  const int h = hkv * 3 + wg;
  const int gid = lane >> 2, t4 = lane & 3;
  const int r0 = t0 + gid, r1 = t0 + gid + 8;

  uint32_t q_reg[8][4];
  #pragma unroll
  for (int kd = 0; kd < 8; ++kd) {
    const int k0 = kd * 16;
    if (r0 < T) {
      const float* qr0 = q + (size_t(r0) * size_t(Hq) + size_t(h)) * 128 + k0;
      q_reg[kd][0] = pack_bf2_f32(qr0[t4 * 2], qr0[t4 * 2 + 1]);
      q_reg[kd][2] = pack_bf2_f32(qr0[8 + t4 * 2], qr0[8 + t4 * 2 + 1]);
    } else {
      q_reg[kd][0] = 0u; q_reg[kd][2] = 0u;
    }
    if (r1 < T) {
      const float* qr1 = q + (size_t(r1) * size_t(Hq) + size_t(h)) * 128 + k0;
      q_reg[kd][1] = pack_bf2_f32(qr1[t4 * 2], qr1[t4 * 2 + 1]);
      q_reg[kd][3] = pack_bf2_f32(qr1[8 + t4 * 2], qr1[8 + t4 * 2 + 1]);
    } else {
      q_reg[kd][1] = 0u; q_reg[kd][3] = 0u;
    }
  }

  const int qpos_last = pos0 + min(T, t0 + 16) - 1;
  const int kp_end = qpos_last;
  const int qp0 = pos0 + r0, qp1 = pos0 + r1;

  float m0 = (r0 < T) ? sinks[size_t(r0) * size_t(Hq) + size_t(h)] : 0.0f;
  float m1 = (r1 < T) ? sinks[size_t(r1) * size_t(Hq) + size_t(h)] : 0.0f;
  float l0 = 1.0f, l1 = 1.0f;
  float O[16][4];
  #pragma unroll
  for (int nt = 0; nt < 16; ++nt) O[nt][0] = O[nt][1] = O[nt][2] = O[nt][3] = 0.0f;

  const float* rbp0 = (r0 < T) ? (rb + (size_t(r0) * size_t(Hq) + size_t(h)) * size_t(rel_extent)) : nullptr;
  const float* rbp1 = (r1 < T) ? (rb + (size_t(r1) * size_t(Hq) + size_t(h)) * size_t(rel_extent)) : nullptr;

  for (int kp_blk = 0; kp_blk <= kp_end; kp_blk += 32) {
    for (int idx = tid; idx < 1024; idx += 96) {
      const int kp_loc = idx >> 5;
      const int d4 = (idx & 31) * 4;
      const int kp = kp_blk + kp_loc;
      if (kp <= kp_end) {
        const int ns = rotg4_near_slot(gv, kp, qpos_last);
        uint2 kv_u, vv_u;
        if (ns >= 0) {
          const size_t noff = (size_t(ns) * size_t(Hkv) + size_t(hkv)) * 128 + size_t(d4);
          kv_u = __ldg(reinterpret_cast<const uint2*>(gv.k_near + noff));
          vv_u = __ldg(reinterpret_cast<const uint2*>(gv.v_near + noff));
        } else {
          const float4 kv = rotg4_decode4(gv.k_pay, gv.k_scl, kp, Hkv, hkv, d4);
          const float4 vv = rotg4_decode4(gv.v_pay, gv.v_scl, kp, Hkv, hkv, d4);
          kv_u = make_uint2(pack_bf2_f32(kv.x, kv.y), pack_bf2_f32(kv.z, kv.w));
          vv_u = make_uint2(pack_bf2_f32(vv.x, vv.y), pack_bf2_f32(vv.z, vv.w));
        }
        uint32_t* sk = reinterpret_cast<uint32_t*>(&sh_K[kp_loc][d4]);
        sk[0] = kv_u.x;
        sk[1] = kv_u.y;
        const __nv_bfloat16* vb = reinterpret_cast<const __nv_bfloat16*>(&vv_u);
        sh_V[d4 + 0][kp_loc] = vb[0];
        sh_V[d4 + 1][kp_loc] = vb[1];
        sh_V[d4 + 2][kp_loc] = vb[2];
        sh_V[d4 + 3][kp_loc] = vb[3];
      } else {
        *reinterpret_cast<uint2*>(&sh_K[kp_loc][d4]) = make_uint2(0u, 0u);
        sh_V[d4 + 0][kp_loc] = __float2bfloat16_rn(0.0f);
        sh_V[d4 + 1][kp_loc] = __float2bfloat16_rn(0.0f);
        sh_V[d4 + 2][kp_loc] = __float2bfloat16_rn(0.0f);
        sh_V[d4 + 3][kp_loc] = __float2bfloat16_rn(0.0f);
      }
    }
    __syncthreads();

    float S[4][4];
    #pragma unroll
    for (int kt = 0; kt < 4; ++kt) S[kt][0] = S[kt][1] = S[kt][2] = S[kt][3] = 0.0f;
    #pragma unroll
    for (int kd = 0; kd < 8; ++kd) {
      const int k0 = kd * 16;
      #pragma unroll
      for (int kt = 0; kt < 4; ++kt) {
        uint32_t b_frag[2];
        const int br = kt * 8 + (lane & 7);
        const int bc = k0 + ((lane & 8) ? 8 : 0);
        ldmatrix_x2(b_frag, &sh_K[br][bc]);
        mma_m16n8k16_bf16(S[kt], q_reg[kd], b_frag, S[kt]);
      }
    }

    #pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
      const int c0 = kp_blk + kt * 8 + t4 * 2;
      const int c1 = c0 + 1;
      if (r0 < T && c0 <= qp0) {
        const int d = qp0 - c0;
        S[kt][0] = S[kt][0] * scale + (d < rel_extent ? rbp0[d] : 0.0f);
      } else {
        S[kt][0] = -INFINITY;
      }
      if (r0 < T && c1 <= qp0) {
        const int d = qp0 - c1;
        S[kt][1] = S[kt][1] * scale + (d < rel_extent ? rbp0[d] : 0.0f);
      } else {
        S[kt][1] = -INFINITY;
      }
      if (r1 < T && c0 <= qp1) {
        const int d = qp1 - c0;
        S[kt][2] = S[kt][2] * scale + (d < rel_extent ? rbp1[d] : 0.0f);
      } else {
        S[kt][2] = -INFINITY;
      }
      if (r1 < T && c1 <= qp1) {
        const int d = qp1 - c1;
        S[kt][3] = S[kt][3] * scale + (d < rel_extent ? rbp1[d] : 0.0f);
      } else {
        S[kt][3] = -INFINITY;
      }
    }

    float rm0 = fmaxf(fmaxf(S[0][0], S[0][1]), fmaxf(S[1][0], S[1][1]));
    rm0 = fmaxf(rm0, fmaxf(fmaxf(S[2][0], S[2][1]), fmaxf(S[3][0], S[3][1])));
    rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
    rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));

    float rm1 = fmaxf(fmaxf(S[0][2], S[0][3]), fmaxf(S[1][2], S[1][3]));
    rm1 = fmaxf(rm1, fmaxf(fmaxf(S[2][2], S[2][3]), fmaxf(S[3][2], S[3][3])));
    rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
    rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));

    const float nm0 = fmaxf(m0, rm0), nm1 = fmaxf(m1, rm1);
    const float eo0 = expf(m0 - nm0), eo1 = expf(m1 - nm1);

    float lp0 = 0.0f, lp1 = 0.0f;
    #pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
      S[kt][0] = expf(S[kt][0] - nm0);
      S[kt][1] = expf(S[kt][1] - nm0);
      S[kt][2] = expf(S[kt][2] - nm1);
      S[kt][3] = expf(S[kt][3] - nm1);
      lp0 += S[kt][0] + S[kt][1];
      lp1 += S[kt][2] + S[kt][3];
    }
    lp0 += __shfl_xor_sync(0xffffffffu, lp0, 1);
    lp0 += __shfl_xor_sync(0xffffffffu, lp0, 2);
    lp1 += __shfl_xor_sync(0xffffffffu, lp1, 1);
    lp1 += __shfl_xor_sync(0xffffffffu, lp1, 2);

    l0 = l0 * eo0 + lp0;
    l1 = l1 * eo1 + lp1;
    m0 = nm0; m1 = nm1;

    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
      O[nt][0] *= eo0; O[nt][1] *= eo0;
      O[nt][2] *= eo1; O[nt][3] *= eo1;
    }

    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      uint32_t a_frag[4];
      const int k0_p = ks * 2;
      a_frag[0] = pack_bf2_f32(S[k0_p][0], S[k0_p][1]);
      a_frag[1] = pack_bf2_f32(S[k0_p][2], S[k0_p][3]);
      a_frag[2] = pack_bf2_f32(S[k0_p + 1][0], S[k0_p + 1][1]);
      a_frag[3] = pack_bf2_f32(S[k0_p + 1][2], S[k0_p + 1][3]);
      const int kp_base = ks * 16;
      #pragma unroll
      for (int nt = 0; nt < 16; ++nt) {
        uint32_t b_frag[2];
        const int d_row = nt * 8 + gid;
        memcpy(&b_frag[0], &sh_V[d_row][kp_base + t4 * 2], 4);
        memcpy(&b_frag[1], &sh_V[d_row][kp_base + 8 + t4 * 2], 4);
        mma_m16n8k16_bf16(O[nt], a_frag, b_frag, O[nt]);
      }
    }
    __syncthreads();
  }

  // Inverse RHT-128 executes unconditionally across all 32 warp lanes before guarded store.
  const float invl0 = 1.0f / l0, invl1 = 1.0f / l1;
  rotg4_inv_rht128_tc4(O, 0, invl0, t4);
  rotg4_inv_rht128_tc4(O, 1, invl1, t4);
  if (r0 < T) {
    const size_t base0 = (size_t(r0) * size_t(Hq) + size_t(h)) * 128 + size_t(t4 * 2);
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
      const float g0 = gate[base0 + nt * 8 + 0], g1 = gate[base0 + nt * 8 + 1];
      out[base0 + nt * 8 + 0] = O[nt][0] / (1.0f + expf(-g0));
      out[base0 + nt * 8 + 1] = O[nt][1] / (1.0f + expf(-g1));
    }
  }
  if (r1 < T) {
    const size_t base1 = (size_t(r1) * size_t(Hq) + size_t(h)) * 128 + size_t(t4 * 2);
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
      const float g0 = gate[base1 + nt * 8 + 0], g1 = gate[base1 + nt * 8 + 1];
      out[base1 + nt * 8 + 0] = O[nt][2] / (1.0f + expf(-g0));
      out[base1 + nt * 8 + 1] = O[nt][3] / (1.0f + expf(-g1));
    }
  }
}

// ---- 10. MoE Router & Experts ----
__global__ void k_moe_route(const float* logits, const void* bias, bool bias_f32,
                            uint32_t* eid, float* ew, int E, int K, float route_scale) {
  __shared__ float ss[128], sh_v[4], sh_scale;
  __shared__ uint32_t sh_i[4], sh_win;
  const int t = blockIdx.x, tid = threadIdx.x, sg = tid >> 5, lane = tid & 31;
  const float l = logits[size_t(t) * size_t(E) + size_t(tid)];
  const float s = 1.0f / (1.0f + expf(-l));
  const float b = bias_f32 ? static_cast<const float*>(bias)[tid]
                           : __bfloat162float(static_cast<const __nv_bfloat16*>(bias)[tid]);
  ss[tid] = s;
  float v = s + b;
  __syncthreads();
  uint32_t chosen_reg = 0;
  float wsum = 0.0f;
  for (int slot = 0; slot < K; ++slot) {
    float bv = v;
    uint32_t bi = uint32_t(tid);
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      const uint32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { sh_v[sg] = bv; sh_i[sg] = bi; }
    __syncthreads();
    if (sg == 0) {
      float gv = lane < 4 ? sh_v[lane] : -INFINITY;
      uint32_t gi = lane < 4 ? sh_i[lane] : 0xffffffffu;
      for (int o = 2; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xfu, gv, o);
        const uint32_t oi = __shfl_xor_sync(0xfu, gi, o);
        if (ov > gv || (ov == gv && oi < gi)) { gv = ov; gi = oi; }
      }
      if (lane == 0) sh_win = gi;
    }
    __syncthreads();
    const uint32_t win = sh_win;
    if (tid == int(win)) v = -INFINITY;
    if (tid == slot) chosen_reg = win;
    if (tid == 0) wsum += ss[win];
    __syncthreads();
  }
  if (tid == 0) sh_scale = route_scale / (wsum + 1e-20f);
  __syncthreads();
  if (tid < K) {
    eid[size_t(t) * size_t(K) + size_t(tid)] = chosen_reg;
    ew[size_t(t) * size_t(K) + size_t(tid)] = ss[chosen_reg] * sh_scale;
  }
}

__device__ __forceinline__ float nvfp4_bit_dot8(uint32_t w, float4 a, float4 b) {
  float s = e2m1_bit(w) * a.x;
  s = fmaf(e2m1_bit(w >> 4), a.y, s);
  s = fmaf(e2m1_bit(w >> 8), a.z, s);
  s = fmaf(e2m1_bit(w >> 12), a.w, s);
  s = fmaf(e2m1_bit(w >> 16), b.x, s);
  s = fmaf(e2m1_bit(w >> 20), b.y, s);
  s = fmaf(e2m1_bit(w >> 24), b.z, s);
  s = fmaf(e2m1_bit(w >> 28), b.w, s);
  return s;
}

__device__ __forceinline__ float mxfp8_dot4(uint32_t w, const float4 x) {
  float s = ink2_e4m3(uint8_t(w)) * x.x;
  s = fmaf(ink2_e4m3(uint8_t(w >> 8)), x.y, s);
  s = fmaf(ink2_e4m3(uint8_t(w >> 16)), x.z, s);
  s = fmaf(ink2_e4m3(uint8_t(w >> 24)), x.w, s);
  return s;
}

__global__ void k_moe_reduce8(const float4* pair_out, float4* out, int H, int K_top) {
  const int h4 = H >> 2, col = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
  if (col >= h4) return;
  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  for (int k = 0; k < K_top; ++k) {
    const float4 v = pair_out[(size_t(t) * size_t(K_top) + size_t(k)) * size_t(h4) + size_t(col)];
    acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
  }
  out[size_t(t) * size_t(h4) + size_t(col)] = acc;
}

__global__ void k_moe_route_bucket_small(
    const float* __restrict__ logits, const void* __restrict__ bias, bool bias_f32,
    uint32_t* __restrict__ eid, float* __restrict__ ew,
    int32_t* __restrict__ tile_exp, int32_t* __restrict__ tile_m0, int32_t* __restrict__ tile_cnt,
    int32_t* __restrict__ num_tiles, int32_t* __restrict__ st_tok, int32_t* __restrict__ st_pair,
    float* __restrict__ st_ew, int T, int K_top, int E, float route_scale) {
  __shared__ float sh_b[128], sh_ss[12][128], sh_ew[128];
  __shared__ uint32_t sh_eid[128];
  __shared__ int32_t sh_off[4], sh_act[4];
  const int tid = threadIdx.x, sg = tid >> 5, lane = tid & 31;
  if (tid < 128) {
    sh_b[tid] = bias_f32 ? static_cast<const float*>(bias)[tid]
                         : __bfloat162float(static_cast<const __nv_bfloat16*>(bias)[tid]);
  }
  __syncthreads();

  if (sg < T) {
    const float* lg_t = logits + size_t(sg) * size_t(E);
    const int e0 = lane, e1 = lane + 32, e2 = lane + 64, e3 = lane + 96;
    const float s0 = 1.0f / (1.0f + expf(-lg_t[e0]));
    const float s1 = 1.0f / (1.0f + expf(-lg_t[e1]));
    const float s2 = 1.0f / (1.0f + expf(-lg_t[e2]));
    const float s3 = 1.0f / (1.0f + expf(-lg_t[e3]));
    sh_ss[sg][e0] = s0; sh_ss[sg][e1] = s1; sh_ss[sg][e2] = s2; sh_ss[sg][e3] = s3;
    __syncwarp();
    float v0 = s0 + sh_b[e0], v1 = s1 + sh_b[e1], v2 = s2 + sh_b[e2], v3 = s3 + sh_b[e3];
    uint32_t chosen_reg = 0;
    float wsum = 0.0f;
    for (int slot = 0; slot < K_top; ++slot) {
      float bv = v0;
      uint32_t bi = uint32_t(e0);
      if (v1 > bv || (v1 == bv && uint32_t(e1) < bi)) { bv = v1; bi = uint32_t(e1); }
      if (v2 > bv || (v2 == bv && uint32_t(e2) < bi)) { bv = v2; bi = uint32_t(e2); }
      if (v3 > bv || (v3 == bv && uint32_t(e3) < bi)) { bv = v3; bi = uint32_t(e3); }
      #pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const uint32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
      }
      const uint32_t win = bi;
      if (uint32_t(e0) == win) v0 = -INFINITY;
      if (uint32_t(e1) == win) v1 = -INFINITY;
      if (uint32_t(e2) == win) v2 = -INFINITY;
      if (uint32_t(e3) == win) v3 = -INFINITY;
      if (lane == slot) chosen_reg = win;
      if (lane == 0) wsum += sh_ss[sg][win];
    }
    const float total_w = __shfl_sync(0xffffffffu, wsum, 0);
    const float scale = route_scale / (total_w + 1e-20f);
    if (lane < K_top) {
      const int p = sg * K_top + lane;
      const float wv = sh_ss[sg][chosen_reg] * scale;
      sh_eid[p] = chosen_reg;
      sh_ew[p] = wv;
      eid[p] = chosen_reg;
      ew[p] = wv;
    }
  }
  __syncthreads();

  const int r_tot = T * K_top;
  int32_t count = 0;
  int32_t is_act = 0;
  int32_t p_incl = 0, e_incl = 0;
  if (tid < 128) {
    if (tid < E) {
      for (int i = 0; i < r_tot; ++i) count += (sh_eid[i] == uint32_t(tid)) ? 1 : 0;
    }
    is_act = (count > 0) ? 1 : 0;
    p_incl = count;
    e_incl = is_act;
    #pragma unroll
    for (int off = 1; off <= 16; off <<= 1) {
      const int32_t up = __shfl_up_sync(0xffffffffu, p_incl, off);
      const int32_t ue = __shfl_up_sync(0xffffffffu, e_incl, off);
      if (lane >= off) { p_incl += up; e_incl += ue; }
    }
    if (lane == 31) { sh_off[sg] = p_incl; sh_act[sg] = e_incl; }
  }
  __syncthreads();
  if (tid < 128) {
    int32_t p_base = 0, e_base = 0;
    for (int s = 0; s < sg; ++s) { p_base += sh_off[s]; e_base += sh_act[s]; }
    const int32_t p_pos0 = p_base + (p_incl - count), e_pos = e_base + (e_incl - is_act);
    if (is_act) {
      tile_exp[e_pos] = tid;
      tile_m0[e_pos] = p_pos0;
      tile_cnt[e_pos] = count;
      int32_t wp = p_pos0;
      for (int i = 0; i < r_tot; ++i) {
        if (sh_eid[i] == uint32_t(tid)) {
          st_tok[wp] = i / K_top;
          st_pair[wp] = i;
          st_ew[wp] = sh_ew[i];
          ++wp;
        }
      }
    }
    if (tid == 0) *num_tiles = sh_act[0] + sh_act[1] + sh_act[2] + sh_act[3];
  }
}

__global__ void k_moe_nvfp4_w13_situ(const float* x, const uint32_t* eid, const uint8_t* w13,
                                     const uint8_t* sc, const float* outer, float* act,
                                     int H, int I, int K_top) {
  const int hw = threadIdx.x >> 4, sub = threadIdx.x & 15, j = blockIdx.x * 16 + hw;
  if (j >= I) return;
  const int slot = blockIdx.y, t = blockIdx.z;
  const uint32_t e = eid[size_t(t) * size_t(K_top) + size_t(slot)];
  const int two_i = 2 * I, half_h = H / 2, blocks = H / 16;
  const size_t wg_row = size_t(e) * size_t(two_i) + size_t(2 * j), wu_row = wg_row + 1;
  const float4* x4 = reinterpret_cast<const float4*>(x + size_t(t) * size_t(H));
  const uint2* wgp = reinterpret_cast<const uint2*>(w13 + wg_row * size_t(half_h));
  const uint2* wup = reinterpret_cast<const uint2*>(w13 + wu_row * size_t(half_h));
  float ag = 0.0f, au = 0.0f;
  for (int blk = sub; blk < blocks; blk += 16) {
    const float sg_b = ink2_e4m3(__ldg(sc + wg_row * size_t(blocks) + size_t(blk)));
    const float su_b = ink2_e4m3(__ldg(sc + wu_row * size_t(blocks) + size_t(blk)));
    const uint2 g64 = __ldg(wgp + blk), u64 = __ldg(wup + blk);
    const float4 xv0 = x4[blk*4+0], xv1 = x4[blk*4+1], xv2 = x4[blk*4+2], xv3 = x4[blk*4+3];
    ag += (nvfp4_bit_dot8(g64.x, xv0, xv1) + nvfp4_bit_dot8(g64.y, xv2, xv3)) * sg_b;
    au += (nvfp4_bit_dot8(u64.x, xv0, xv1) + nvfp4_bit_dot8(u64.y, xv2, xv3)) * su_b;
  }
  ag += __shfl_xor_sync(0xffffffffu, ag, 8); au += __shfl_xor_sync(0xffffffffu, au, 8);
  ag += __shfl_xor_sync(0xffffffffu, ag, 4); au += __shfl_xor_sync(0xffffffffu, au, 4);
  ag += __shfl_xor_sync(0xffffffffu, ag, 2); au += __shfl_xor_sync(0xffffffffu, au, 2);
  ag += __shfl_xor_sync(0xffffffffu, ag, 1); au += __shfl_xor_sync(0xffffffffu, au, 1);
  if (sub == 0) {
    const float os = outer[e], g = ag * os, u = au * os;
    act[(size_t(t) * size_t(K_top) + size_t(slot)) * size_t(I) + size_t(j)] =
        (4.0f * tanhf(g * 0.25f)) * (1.0f / (1.0f + expf(-g))) * (25.0f * tanhf(u * 0.04f));
  }
}

__global__ void k_moe_nvfp4_w2_par(const float* act, const uint32_t* eid, const float* ew,
                                   const uint8_t* w2, const uint8_t* sc, const float* outer,
                                   float* pair_out, int H, int I, int K_top) {
  const int n = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31, slot = blockIdx.y, t = blockIdx.z;
  if (n >= H) return;
  const uint32_t e = eid[size_t(t) * size_t(K_top) + size_t(slot)];
  const int half_i = I / 2, blocks = I / 16;
  const size_t wrow = size_t(e) * size_t(H) + size_t(n);
  const float4* a4 = reinterpret_cast<const float4*>(act + (size_t(t) * size_t(K_top) + size_t(slot)) * size_t(I));
  const uint2* wp = reinterpret_cast<const uint2*>(w2 + wrow * size_t(half_i));
  float sum = 0.0f;
  for (int blk = lane; blk < blocks; blk += 32) {
    const float sb = ink2_e4m3(__ldg(sc + wrow * size_t(blocks) + size_t(blk)));
    const uint2 w64 = __ldg(wp + blk);
    sum += (nvfp4_bit_dot8(w64.x, a4[blk * 4 + 0], a4[blk * 4 + 1]) +
            nvfp4_bit_dot8(w64.y, a4[blk * 4 + 2], a4[blk * 4 + 3])) * sb;
  }
  sum = warp_sum(sum);
  if (lane == 0) {
    pair_out[(size_t(t) * size_t(K_top) + size_t(slot)) * size_t(H) + size_t(n)] =
        ew[size_t(t) * size_t(K_top) + size_t(slot)] * outer[e] * sum;
  }
}

// MXFP8 __ldg decode (T=1 & fallback)
__global__ void k_moe_mxfp8_w13_situ(const float* x, const uint32_t* eid, const uint8_t* w13,
                                     const uint8_t* sc, float* act, int H, int I, int K_top) {
  const int hw = threadIdx.x >> 4, sub = threadIdx.x & 15, j = blockIdx.x * 16 + hw;
  if (j >= I) return;
  const int slot = blockIdx.y, t = blockIdx.z;
  const uint32_t e = eid[size_t(t) * size_t(K_top) + size_t(slot)];
  const int two_i = 2 * I, blocks = H / 32;
  const size_t wg_row = size_t(e) * size_t(two_i) + size_t(2 * j), wu_row = wg_row + 1;
  const float4* x4 = reinterpret_cast<const float4*>(x + size_t(t) * size_t(H));
  const uint4* wgp = reinterpret_cast<const uint4*>(w13 + wg_row * size_t(H));
  const uint4* wup = reinterpret_cast<const uint4*>(w13 + wu_row * size_t(H));
  float ag = 0.0f, au = 0.0f;
  for (int blk = sub; blk < blocks; blk += 16) {
    const float sg_b = ink2_ue8m0(__ldg(sc + wg_row * size_t(blocks) + size_t(blk)));
    const float su_b = ink2_ue8m0(__ldg(sc + wu_row * size_t(blocks) + size_t(blk)));
    const uint4 g0 = __ldg(wgp + blk * 2 + 0), g1 = __ldg(wgp + blk * 2 + 1);
    const uint4 u0 = __ldg(wup + blk * 2 + 0), u1 = __ldg(wup + blk * 2 + 1);
    const float4 xv0 = x4[blk*8+0], xv1 = x4[blk*8+1], xv2 = x4[blk*8+2], xv3 = x4[blk*8+3];
    const float4 xv4 = x4[blk*8+4], xv5 = x4[blk*8+5], xv6 = x4[blk*8+6], xv7 = x4[blk*8+7];
    ag += (mxfp8_dot4(g0.x, xv0) + mxfp8_dot4(g0.y, xv1) + mxfp8_dot4(g0.z, xv2) + mxfp8_dot4(g0.w, xv3) +
           mxfp8_dot4(g1.x, xv4) + mxfp8_dot4(g1.y, xv5) + mxfp8_dot4(g1.z, xv6) + mxfp8_dot4(g1.w, xv7)) * sg_b;
    au += (mxfp8_dot4(u0.x, xv0) + mxfp8_dot4(u0.y, xv1) + mxfp8_dot4(u0.z, xv2) + mxfp8_dot4(u0.w, xv3) +
           mxfp8_dot4(u1.x, xv4) + mxfp8_dot4(u1.y, xv5) + mxfp8_dot4(u1.z, xv6) + mxfp8_dot4(u1.w, xv7)) * su_b;
  }
  ag += __shfl_xor_sync(0xffffffffu, ag, 8); au += __shfl_xor_sync(0xffffffffu, au, 8);
  ag += __shfl_xor_sync(0xffffffffu, ag, 4); au += __shfl_xor_sync(0xffffffffu, au, 4);
  ag += __shfl_xor_sync(0xffffffffu, ag, 2); au += __shfl_xor_sync(0xffffffffu, au, 2);
  ag += __shfl_xor_sync(0xffffffffu, ag, 1); au += __shfl_xor_sync(0xffffffffu, au, 1);
  if (sub == 0) {
    act[(size_t(t) * size_t(K_top) + size_t(slot)) * size_t(I) + size_t(j)] =
        (4.0f * tanhf(ag * 0.25f)) * (1.0f / (1.0f + expf(-ag))) * (25.0f * tanhf(au * 0.04f));
  }
}

__global__ void k_moe_mxfp8_w2_fused8(const float* act, const uint32_t* eid, const float* ew,
                                      const uint8_t* w2, const uint8_t* sc, float* out, int H, int I) {
  __shared__ uint32_t sh_eid[8];
  __shared__ float sh_ew[8];
  __shared__ float4 sh_s[8];
  const int tid = threadIdx.x, slot = tid >> 5, lane = tid & 31, t = blockIdx.y, n0 = blockIdx.x * 4;
  if (lane == 0) {
    sh_eid[slot] = eid[size_t(t) * 8 + size_t(slot)];
    sh_ew[slot] = ew[size_t(t) * 8 + size_t(slot)];
  }
  __syncthreads();
  const uint32_t e = sh_eid[slot];
  const float wt = sh_ew[slot];
  const int blocks = I / 32;
  const float4* a4 = reinterpret_cast<const float4*>(act + (size_t(t) * 8 + size_t(slot)) * size_t(I));
  float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
  for (int blk = lane; blk < blocks; blk += 32) {
    const float4 xv0 = a4[blk*8+0], xv1 = a4[blk*8+1], xv2 = a4[blk*8+2], xv3 = a4[blk*8+3];
    const float4 xv4 = a4[blk*8+4], xv5 = a4[blk*8+5], xv6 = a4[blk*8+6], xv7 = a4[blk*8+7];
    auto one_r = [&](int nr, float& acc) {
      const size_t wrow = size_t(e) * size_t(H) + size_t(n0 + nr);
      const float sb = ink2_ue8m0(__ldg(sc + wrow * size_t(blocks) + size_t(blk)));
      const uint4* wp = reinterpret_cast<const uint4*>(w2 + wrow * size_t(I));
      const uint4 w0 = __ldg(wp + blk * 2 + 0), w1 = __ldg(wp + blk * 2 + 1);
      acc += (mxfp8_dot4(w0.x, xv0) + mxfp8_dot4(w0.y, xv1) + mxfp8_dot4(w0.z, xv2) + mxfp8_dot4(w0.w, xv3) +
              mxfp8_dot4(w1.x, xv4) + mxfp8_dot4(w1.y, xv5) + mxfp8_dot4(w1.z, xv6) + mxfp8_dot4(w1.w, xv7)) * sb;
    };
    one_r(0, s0); one_r(1, s1); one_r(2, s2); one_r(3, s3);
  }
  s0 = warp_sum(s0) * wt; s1 = warp_sum(s1) * wt; s2 = warp_sum(s2) * wt; s3 = warp_sum(s3) * wt;
  if (lane == 0) sh_s[slot] = make_float4(s0, s1, s2, s3);
  __syncthreads();
  if (slot == 0 && lane == 0) {
    float4 tot = make_float4(0, 0, 0, 0);
    for (int k = 0; k < 8; ++k) {
      tot.x += sh_s[k].x; tot.y += sh_s[k].y; tot.z += sh_s[k].z; tot.w += sh_s[k].w;
    }
    *reinterpret_cast<float4*>(out + size_t(t) * size_t(H) + size_t(n0)) = tot;
  }
}

__global__ void k_moe_mxfp8_w2_par(const float* act, const uint32_t* eid, const float* ew,
                                   const uint8_t* w2, const uint8_t* sc, float* pair_out, int H, int I, int K_top) {
  const int n = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31, slot = blockIdx.y, t = blockIdx.z;
  if (n >= H) return;
  const uint32_t e = eid[size_t(t) * size_t(K_top) + size_t(slot)];
  const int blocks = I / 32;
  const size_t wrow = size_t(e) * size_t(H) + size_t(n);
  const float4* a4 = reinterpret_cast<const float4*>(act + (size_t(t) * size_t(K_top) + size_t(slot)) * size_t(I));
  const uint4* wp = reinterpret_cast<const uint4*>(w2 + wrow * size_t(I));
  float sum = 0.0f;
  for (int blk = lane; blk < blocks; blk += 32) {
    const float sb = ink2_ue8m0(__ldg(sc + wrow * size_t(blocks) + size_t(blk)));
    const uint4 w0 = __ldg(wp + blk * 2 + 0), w1 = __ldg(wp + blk * 2 + 1);
    sum += (mxfp8_dot4(w0.x, a4[blk*8+0]) + mxfp8_dot4(w0.y, a4[blk*8+1]) +
            mxfp8_dot4(w0.z, a4[blk*8+2]) + mxfp8_dot4(w0.w, a4[blk*8+3]) +
            mxfp8_dot4(w1.x, a4[blk*8+4]) + mxfp8_dot4(w1.y, a4[blk*8+5]) +
            mxfp8_dot4(w1.z, a4[blk*8+6]) + mxfp8_dot4(w1.w, a4[blk*8+7])) * sb;
  }
  sum = warp_sum(sum);
  if (lane == 0) {
    pair_out[(size_t(t) * size_t(K_top) + size_t(slot)) * size_t(H) + size_t(n)] =
        ew[size_t(t) * size_t(K_top) + size_t(slot)] * sum;
  }
}

// SMEM-free Small-Batch Grouped MoE Verify (T = 2..12, deduplicating unique active experts)
__global__ void k_moe_bucket_small(const uint32_t* eid, const float* ew,
                                   int32_t* tile_exp, int32_t* tile_m0, int32_t* tile_cnt, int32_t* num_tiles,
                                   int32_t* st_tok, int32_t* st_pair, float* st_ew,
                                   int T, int K_top, int E) {
  __shared__ uint32_t sh_eid[128];
  __shared__ float sh_ew[128];
  __shared__ int32_t sh_off[4], sh_act[4];
  const int tid = threadIdx.x, r_tot = T * K_top;
  if (tid < r_tot) { sh_eid[tid] = eid[tid]; sh_ew[tid] = ew[tid]; }
  __syncthreads();
  int32_t count = 0;
  if (tid < E) {
    for (int i = 0; i < r_tot; ++i) count += (sh_eid[i] == uint32_t(tid)) ? 1 : 0;
  }
  const int32_t is_act = (count > 0) ? 1 : 0;
  const int sg = tid >> 5, lane = tid & 31;
  int32_t p_incl = count, e_incl = is_act;
  #pragma unroll
  for (int off = 1; off <= 16; off <<= 1) {
    const int32_t up = __shfl_up_sync(0xffffffffu, p_incl, off);
    const int32_t ue = __shfl_up_sync(0xffffffffu, e_incl, off);
    if (lane >= off) { p_incl += up; e_incl += ue; }
  }
  if (lane == 31) { sh_off[sg] = p_incl; sh_act[sg] = e_incl; }
  __syncthreads();
  int32_t p_base = 0, e_base = 0;
  for (int s = 0; s < sg; ++s) { p_base += sh_off[s]; e_base += sh_act[s]; }
  const int32_t p_pos0 = p_base + (p_incl - count), e_pos = e_base + (e_incl - is_act);
  if (is_act) {
    tile_exp[e_pos] = tid;
    tile_m0[e_pos] = p_pos0;
    tile_cnt[e_pos] = count;
    int32_t wp = p_pos0;
    for (int i = 0; i < r_tot; ++i) {
      if (sh_eid[i] == uint32_t(tid)) {
        st_tok[wp] = i / K_top;
        st_pair[wp] = i;
        st_ew[wp] = sh_ew[i];
        ++wp;
      }
    }
  }
  if (tid == 0) *num_tiles = sh_act[0] + sh_act[1] + sh_act[2] + sh_act[3];
}

__global__ void __launch_bounds__(128) k_moe_nvfp4_w13_g(
    const float* __restrict__ x, const uint8_t* __restrict__ w13, const uint8_t* __restrict__ sc,
    const float* __restrict__ outer,
    const int32_t* __restrict__ tile_exp, const int32_t* __restrict__ tile_m0,
    const int32_t* __restrict__ tile_cnt, const int32_t* __restrict__ num_tiles,
    const int32_t* __restrict__ st_tok, const int32_t* __restrict__ st_pair,
    float* __restrict__ act, int H, int I) {
  const int eidx = blockIdx.y;
  if (eidx >= *num_tiles) return;
  static constexpr float kE2M1Lut[16] = {
      0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
      -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
  const int tid = threadIdx.x, j = blockIdx.x * 16 + (tid >> 3), sub = tid & 7;
  const float e2m1_lut = kE2M1Lut[tid & 15];
  auto e2m1_lut_at = [&](uint32_t nib) {
    return __shfl_sync(0xffffffffu, e2m1_lut, nib & 15u);
  };
  auto dot8_shfl = [&](uint32_t w32, float4 a, float4 b) {
    float s = e2m1_lut_at(w32) * a.x;
    s = fmaf(e2m1_lut_at(w32 >> 4), a.y, s);
    s = fmaf(e2m1_lut_at(w32 >> 8), a.z, s);
    s = fmaf(e2m1_lut_at(w32 >> 12), a.w, s);
    s = fmaf(e2m1_lut_at(w32 >> 16), b.x, s);
    s = fmaf(e2m1_lut_at(w32 >> 20), b.y, s);
    s = fmaf(e2m1_lut_at(w32 >> 24), b.z, s);
    s = fmaf(e2m1_lut_at(w32 >> 28), b.w, s);
    return s;
  };
  const bool valid = (j < I);
  const int count = tile_cnt[eidx], start = tile_m0[eidx], e = tile_exp[eidx];
  const int two_i = 2 * I;
  const size_t wg_row = size_t(e) * size_t(two_i) + size_t(2 * j), wu_row = wg_row + 1;
  const uint4* wgp = valid ? reinterpret_cast<const uint4*>(w13 + wg_row * size_t(H / 2)) : nullptr;
  const uint4* wup = valid ? reinterpret_cast<const uint4*>(w13 + wu_row * size_t(H / 2)) : nullptr;
  const uint16_t* gscp = valid ? reinterpret_cast<const uint16_t*>(sc + wg_row * size_t(H / 16)) : nullptr;
  const uint16_t* uscp = valid ? reinterpret_cast<const uint16_t*>(sc + wu_row * size_t(H / 16)) : nullptr;

  if (count == 1) {
    const int32_t tok0 = st_tok[start];
    const float4* x4 = reinterpret_cast<const float4*>(x + size_t(tok0) * size_t(H));
    float ag0 = 0.0f, au0 = 0.0f;
    for (int k0 = 0; k0 < H; k0 += 256) {
      const int blk2 = (k0 >> 5) + sub;
      const int xoff = (k0 >> 2) + (sub << 3);
      const uint4 gw = valid ? __ldg(wgp + blk2) : make_uint4(0u, 0u, 0u, 0u);
      const uint16_t gsc = valid ? __ldg(gscp + blk2) : uint16_t(0);
      const uint4 uw = valid ? __ldg(wup + blk2) : make_uint4(0u, 0u, 0u, 0u);
      const uint16_t usc = valid ? __ldg(uscp + blk2) : uint16_t(0);
      const float sg0 = ink2_e4m3(uint8_t(gsc & 0xFFu)), sg1 = ink2_e4m3(uint8_t(gsc >> 8));
      const float su0 = ink2_e4m3(uint8_t(usc & 0xFFu)), su1 = ink2_e4m3(uint8_t(usc >> 8));
      const float4 a0 = __ldg(x4 + xoff + 0), a1 = __ldg(x4 + xoff + 1);
      const float4 a2 = __ldg(x4 + xoff + 2), a3 = __ldg(x4 + xoff + 3);
      ag0 = fmaf(dot8_shfl(gw.x, a0, a1) + dot8_shfl(gw.y, a2, a3), sg0, ag0);
      au0 = fmaf(dot8_shfl(uw.x, a0, a1) + dot8_shfl(uw.y, a2, a3), su0, au0);
      const float4 a4 = __ldg(x4 + xoff + 4), a5 = __ldg(x4 + xoff + 5);
      const float4 a6 = __ldg(x4 + xoff + 6), a7 = __ldg(x4 + xoff + 7);
      ag0 = fmaf(dot8_shfl(gw.z, a4, a5) + dot8_shfl(gw.w, a6, a7), sg1, ag0);
      au0 = fmaf(dot8_shfl(uw.z, a4, a5) + dot8_shfl(uw.w, a6, a7), su1, au0);
    }
    ag0 += __shfl_xor_sync(0xffffffffu, ag0, 4); au0 += __shfl_xor_sync(0xffffffffu, au0, 4);
    ag0 += __shfl_xor_sync(0xffffffffu, ag0, 2); au0 += __shfl_xor_sync(0xffffffffu, au0, 2);
    ag0 += __shfl_xor_sync(0xffffffffu, ag0, 1); au0 += __shfl_xor_sync(0xffffffffu, au0, 1);
    if (valid && sub == 0) {
      const float os = outer[e];
      const float g = ag0 * os, u = au0 * os;
      act[size_t(st_pair[start]) * size_t(I) + size_t(j)] =
          (4.0f * tanhf(g * 0.25f)) * (1.0f / (1.0f + expf(-g))) * (25.0f * tanhf(u * 0.04f));
    }
    return;
  }

  __shared__ alignas(16) float s_x[8][288];
  __shared__ int32_t s_tok[8];

  for (int p0 = 0; p0 < count; p0 += 8) {
    const int pc = min(8, count - p0);
    if (tid < pc) s_tok[tid] = st_tok[start + p0 + tid];
    __syncthreads();

    float ag[8], au[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
      ag[m] = 0.0f;
      au[m] = 0.0f;
    }

    for (int k0 = 0; k0 < H; k0 += 256) {
      for (int idx = tid; idx < pc * 64; idx += 128) {
        const int m = idx >> 6, v = idx & 63;
        *reinterpret_cast<float4*>(&s_x[m][(v >> 3) * 36 + ((v & 7) << 2)]) =
            __ldg(reinterpret_cast<const float4*>(x + size_t(s_tok[m]) * size_t(H) + size_t(k0) + size_t(v << 2)));
      }
      __syncthreads();
      const int blk2 = (k0 >> 5) + sub;
      const uint4 gw = valid ? __ldg(wgp + blk2) : make_uint4(0u, 0u, 0u, 0u);
      const uint16_t gsc = valid ? __ldg(gscp + blk2) : uint16_t(0);
      const uint4 uw = valid ? __ldg(wup + blk2) : make_uint4(0u, 0u, 0u, 0u);
      const uint16_t usc = valid ? __ldg(uscp + blk2) : uint16_t(0);
      const float sg0 = ink2_e4m3(uint8_t(gsc & 0xFFu)), sg1 = ink2_e4m3(uint8_t(gsc >> 8));
      const float su0 = ink2_e4m3(uint8_t(usc & 0xFFu)), su1 = ink2_e4m3(uint8_t(usc >> 8));
      auto chunk8_gu = [&](uint32_t wg32, uint32_t wu32, float sg, float su, int col_off) {
        const float g0 = e2m1_lut_at(wg32),       g1 = e2m1_lut_at(wg32 >> 4);
        const float g2 = e2m1_lut_at(wg32 >> 8),  g3 = e2m1_lut_at(wg32 >> 12);
        const float g4 = e2m1_lut_at(wg32 >> 16), g5 = e2m1_lut_at(wg32 >> 20);
        const float g6 = e2m1_lut_at(wg32 >> 24), g7 = e2m1_lut_at(wg32 >> 28);
        const float u0 = e2m1_lut_at(wu32),       u1 = e2m1_lut_at(wu32 >> 4);
        const float u2 = e2m1_lut_at(wu32 >> 8),  u3 = e2m1_lut_at(wu32 >> 12);
        const float u4 = e2m1_lut_at(wu32 >> 16), u5 = e2m1_lut_at(wu32 >> 20);
        const float u6 = e2m1_lut_at(wu32 >> 24), u7 = e2m1_lut_at(wu32 >> 28);
        const int scol = sub * 36 + col_off;
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
          if (m < pc) {
            const float4 a = *reinterpret_cast<const float4*>(&s_x[m][scol]);
            const float4 b = *reinterpret_cast<const float4*>(&s_x[m][scol + 4]);
            float dg = g0 * a.x;
            dg = fmaf(g1, a.y, dg);
            dg = fmaf(g2, a.z, dg);
            dg = fmaf(g3, a.w, dg);
            dg = fmaf(g4, b.x, dg);
            dg = fmaf(g5, b.y, dg);
            dg = fmaf(g6, b.z, dg);
            dg = fmaf(g7, b.w, dg);
            float du = u0 * a.x;
            du = fmaf(u1, a.y, du);
            du = fmaf(u2, a.z, du);
            du = fmaf(u3, a.w, du);
            du = fmaf(u4, b.x, du);
            du = fmaf(u5, b.y, du);
            du = fmaf(u6, b.z, du);
            du = fmaf(u7, b.w, du);
            ag[m] = fmaf(dg, sg, ag[m]);
            au[m] = fmaf(du, su, au[m]);
          }
        }
      };
      chunk8_gu(gw.x, uw.x, sg0, su0, 0);
      chunk8_gu(gw.y, uw.y, sg0, su0, 8);
      chunk8_gu(gw.z, uw.z, sg1, su1, 16);
      chunk8_gu(gw.w, uw.w, sg1, su1, 24);
      if (k0 + 256 < H) __syncthreads();
    }

    const float os = valid ? outer[e] : 0.0f;
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
      if (m < pc) {
        float vg = ag[m], vu = au[m];
        vg += __shfl_xor_sync(0xffffffffu, vg, 4); vu += __shfl_xor_sync(0xffffffffu, vu, 4);
        vg += __shfl_xor_sync(0xffffffffu, vg, 2); vu += __shfl_xor_sync(0xffffffffu, vu, 2);
        vg += __shfl_xor_sync(0xffffffffu, vg, 1); vu += __shfl_xor_sync(0xffffffffu, vu, 1);
        if (valid && sub == 0) {
          const float g = vg * os, u = vu * os;
          act[size_t(st_pair[start + p0 + m]) * size_t(I) + size_t(j)] =
              (4.0f * tanhf(g * 0.25f)) * (1.0f / (1.0f + expf(-g))) * (25.0f * tanhf(u * 0.04f));
        }
      }
    }
    if (p0 + 8 < count) __syncthreads();
  }
}

__global__ void __launch_bounds__(128) k_moe_nvfp4_w2_g(
    const float* __restrict__ act, const uint8_t* __restrict__ w2, const uint8_t* __restrict__ sc,
    const float* __restrict__ outer,
    const int32_t* __restrict__ tile_exp, const int32_t* __restrict__ tile_m0,
    const int32_t* __restrict__ tile_cnt, const int32_t* __restrict__ num_tiles,
    const int32_t* __restrict__ st_pair, const float* __restrict__ st_ew,
    float* __restrict__ pair_out, int H, int I) {
  const int eidx = blockIdx.y;
  if (eidx >= *num_tiles) return;
  static constexpr float kE2M1Lut[16] = {
      0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
      -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
  const int tid = threadIdx.x, n = blockIdx.x * 32 + (tid >> 2), sub = tid & 3;
  const float e2m1_lut = kE2M1Lut[tid & 15];
  auto e2m1_lut_at = [&](uint32_t nib) {
    return __shfl_sync(0xffffffffu, e2m1_lut, nib & 15u);
  };
  auto dot8_shfl = [&](uint32_t w32, float4 a, float4 b) {
    float s = e2m1_lut_at(w32) * a.x;
    s = fmaf(e2m1_lut_at(w32 >> 4), a.y, s);
    s = fmaf(e2m1_lut_at(w32 >> 8), a.z, s);
    s = fmaf(e2m1_lut_at(w32 >> 12), a.w, s);
    s = fmaf(e2m1_lut_at(w32 >> 16), b.x, s);
    s = fmaf(e2m1_lut_at(w32 >> 20), b.y, s);
    s = fmaf(e2m1_lut_at(w32 >> 24), b.z, s);
    s = fmaf(e2m1_lut_at(w32 >> 28), b.w, s);
    return s;
  };
  const bool valid = (n < H);
  const int count = tile_cnt[eidx], start = tile_m0[eidx], e = tile_exp[eidx];
  const size_t wrow = size_t(e) * size_t(H) + size_t(n);
  const uint4* wp = valid ? reinterpret_cast<const uint4*>(w2 + wrow * size_t(I / 2)) : nullptr;
  const uint16_t* scp = valid ? reinterpret_cast<const uint16_t*>(sc + wrow * size_t(I / 16)) : nullptr;

  if (count == 1) {
    const int32_t pair0 = st_pair[start];
    const float4* a4 = reinterpret_cast<const float4*>(act + size_t(pair0) * size_t(I));
    float sm0 = 0.0f;
    for (int k0 = 0; k0 < I; k0 += 128) {
      const int blk2 = (k0 >> 5) + sub;
      const int aoff = (k0 >> 2) + (sub << 3);
      const uint4 wv = valid ? __ldg(wp + blk2) : make_uint4(0u, 0u, 0u, 0u);
      const uint16_t sc2 = valid ? __ldg(scp + blk2) : uint16_t(0);
      const float s0 = ink2_e4m3(uint8_t(sc2 & 0xFFu)), s1 = ink2_e4m3(uint8_t(sc2 >> 8));
      const float4 a0 = __ldg(a4 + aoff + 0), a1 = __ldg(a4 + aoff + 1);
      const float4 a2 = __ldg(a4 + aoff + 2), a3 = __ldg(a4 + aoff + 3);
      sm0 = fmaf(dot8_shfl(wv.x, a0, a1) + dot8_shfl(wv.y, a2, a3), s0, sm0);
      const float4 a4v = __ldg(a4 + aoff + 4), a5 = __ldg(a4 + aoff + 5);
      const float4 a6 = __ldg(a4 + aoff + 6), a7 = __ldg(a4 + aoff + 7);
      sm0 = fmaf(dot8_shfl(wv.z, a4v, a5) + dot8_shfl(wv.w, a6, a7), s1, sm0);
    }
    sm0 += __shfl_xor_sync(0xffffffffu, sm0, 2);
    sm0 += __shfl_xor_sync(0xffffffffu, sm0, 1);
    if (valid && sub == 0) {
      pair_out[size_t(pair0) * size_t(H) + size_t(n)] = st_ew[start] * outer[e] * sm0;
    }
    return;
  }

  __shared__ alignas(16) float s_a[8][144];
  __shared__ int32_t s_pair[8];

  for (int p0 = 0; p0 < count; p0 += 8) {
    const int pc = min(8, count - p0);
    if (tid < pc) s_pair[tid] = st_pair[start + p0 + tid];
    __syncthreads();

    float sm[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) sm[m] = 0.0f;

    for (int k0 = 0; k0 < I; k0 += 128) {
      for (int idx = tid; idx < pc * 32; idx += 128) {
        const int m = idx >> 5, v = idx & 31;
        *reinterpret_cast<float4*>(&s_a[m][(v >> 3) * 36 + ((v & 7) << 2)]) =
            __ldg(reinterpret_cast<const float4*>(act + size_t(s_pair[m]) * size_t(I) + size_t(k0) + size_t(v << 2)));
      }
      __syncthreads();
      const int blk2 = (k0 >> 5) + sub;
      const uint4 wv = valid ? __ldg(wp + blk2) : make_uint4(0u, 0u, 0u, 0u);
      const uint16_t sc2 = valid ? __ldg(scp + blk2) : uint16_t(0);
      const float s0 = ink2_e4m3(uint8_t(sc2 & 0xFFu)), s1 = ink2_e4m3(uint8_t(sc2 >> 8));
      auto chunk8 = [&](uint32_t w32, float scv, int col_off) {
        const float d0 = e2m1_lut_at(w32),       d1 = e2m1_lut_at(w32 >> 4);
        const float d2 = e2m1_lut_at(w32 >> 8),  d3 = e2m1_lut_at(w32 >> 12);
        const float d4 = e2m1_lut_at(w32 >> 16), d5 = e2m1_lut_at(w32 >> 20);
        const float d6 = e2m1_lut_at(w32 >> 24), d7 = e2m1_lut_at(w32 >> 28);
        const int scol = sub * 36 + col_off;
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
          if (m < pc) {
            const float4 a = *reinterpret_cast<const float4*>(&s_a[m][scol]);
            const float4 b = *reinterpret_cast<const float4*>(&s_a[m][scol + 4]);
            float dot = d0 * a.x;
            dot = fmaf(d1, a.y, dot);
            dot = fmaf(d2, a.z, dot);
            dot = fmaf(d3, a.w, dot);
            dot = fmaf(d4, b.x, dot);
            dot = fmaf(d5, b.y, dot);
            dot = fmaf(d6, b.z, dot);
            dot = fmaf(d7, b.w, dot);
            sm[m] = fmaf(dot, scv, sm[m]);
          }
        }
      };
      chunk8(wv.x, s0, 0);
      chunk8(wv.y, s0, 8);
      chunk8(wv.z, s1, 16);
      chunk8(wv.w, s1, 24);
      if (k0 + 128 < I) __syncthreads();
    }

    const float os = valid ? outer[e] : 0.0f;
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
      if (m < pc) {
        float vs = sm[m];
        vs += __shfl_xor_sync(0xffffffffu, vs, 2);
        vs += __shfl_xor_sync(0xffffffffu, vs, 1);
        if (valid && sub == 0) {
          pair_out[size_t(s_pair[m]) * size_t(H) + size_t(n)] = st_ew[start + p0 + m] * os * vs;
        }
      }
    }
    if (p0 + 8 < count) __syncthreads();
  }
}

__global__ void __launch_bounds__(128) k_moe_mxfp8_w13_g(
    const float* __restrict__ x, const uint8_t* __restrict__ w13, const uint8_t* __restrict__ sc,
    const int32_t* __restrict__ tile_exp, const int32_t* __restrict__ tile_m0,
    const int32_t* __restrict__ tile_cnt, const int32_t* __restrict__ num_tiles,
    const int32_t* __restrict__ st_tok, const int32_t* __restrict__ st_pair,
    float* __restrict__ act, int H, int I) {
  const int eidx = blockIdx.y;
  if (eidx >= *num_tiles) return;
  const int tid = threadIdx.x, j = blockIdx.x * 16 + (tid >> 3), sub = tid & 7;
  const bool valid = (j < I);
  const int count = tile_cnt[eidx], start = tile_m0[eidx], e = tile_exp[eidx];
  const int two_i = 2 * I, blocks = H / 32;
  const size_t wg_row = size_t(e) * size_t(two_i) + size_t(2 * j), wu_row = wg_row + 1;
  const uint4* wgp = valid ? reinterpret_cast<const uint4*>(w13 + wg_row * size_t(H)) : nullptr;
  const uint4* wup = valid ? reinterpret_cast<const uint4*>(w13 + wu_row * size_t(H)) : nullptr;
  const uint8_t* scgp = valid ? (sc + wg_row * size_t(blocks)) : nullptr;
  const uint8_t* scup = valid ? (sc + wu_row * size_t(blocks)) : nullptr;

  if (count == 1) {
    const int32_t tok0 = st_tok[start];
    const float4* x4 = reinterpret_cast<const float4*>(x + size_t(tok0) * size_t(H));
    float ag0 = 0.0f, au0 = 0.0f;
    if (valid) {
      for (int k0 = 0; k0 < H; k0 += 256) {
        const int blk = (k0 >> 5) + sub;
        const int xoff = (k0 >> 2) + (sub << 3);
        const float sg_b = ink2_ue8m0(__ldg(scgp + blk));
        const float su_b = ink2_ue8m0(__ldg(scup + blk));
        const uint4 g0 = __ldg(wgp + blk * 2 + 0), g1 = __ldg(wgp + blk * 2 + 1);
        const uint4 u0 = __ldg(wup + blk * 2 + 0), u1 = __ldg(wup + blk * 2 + 1);
        const float4 xv0 = __ldg(x4 + xoff + 0), xv1 = __ldg(x4 + xoff + 1);
        const float4 xv2 = __ldg(x4 + xoff + 2), xv3 = __ldg(x4 + xoff + 3);
        const float4 xv4 = __ldg(x4 + xoff + 4), xv5 = __ldg(x4 + xoff + 5);
        const float4 xv6 = __ldg(x4 + xoff + 6), xv7 = __ldg(x4 + xoff + 7);
        const float dg = (mxfp8_dot4(g0.x, xv0) + mxfp8_dot4(g0.y, xv1) + mxfp8_dot4(g0.z, xv2) + mxfp8_dot4(g0.w, xv3)) +
                         (mxfp8_dot4(g1.x, xv4) + mxfp8_dot4(g1.y, xv5) + mxfp8_dot4(g1.z, xv6) + mxfp8_dot4(g1.w, xv7));
        const float du = (mxfp8_dot4(u0.x, xv0) + mxfp8_dot4(u0.y, xv1) + mxfp8_dot4(u0.z, xv2) + mxfp8_dot4(u0.w, xv3)) +
                         (mxfp8_dot4(u1.x, xv4) + mxfp8_dot4(u1.y, xv5) + mxfp8_dot4(u1.z, xv6) + mxfp8_dot4(u1.w, xv7));
        ag0 = fmaf(dg, sg_b, ag0);
        au0 = fmaf(du, su_b, au0);
      }
    }
    ag0 += __shfl_xor_sync(0xffffffffu, ag0, 4); au0 += __shfl_xor_sync(0xffffffffu, au0, 4);
    ag0 += __shfl_xor_sync(0xffffffffu, ag0, 2); au0 += __shfl_xor_sync(0xffffffffu, au0, 2);
    ag0 += __shfl_xor_sync(0xffffffffu, ag0, 1); au0 += __shfl_xor_sync(0xffffffffu, au0, 1);
    if (valid && sub == 0) {
      act[size_t(st_pair[start]) * size_t(I) + size_t(j)] =
          (4.0f * tanhf(ag0 * 0.25f)) * (1.0f / (1.0f + expf(-ag0))) * (25.0f * tanhf(au0 * 0.04f));
    }
    return;
  }

  __shared__ alignas(16) float s_x[8][288];
  __shared__ int32_t s_tok[8];

  for (int p0 = 0; p0 < count; p0 += 8) {
    const int pc = min(8, count - p0);
    if (tid < pc) s_tok[tid] = st_tok[start + p0 + tid];
    __syncthreads();

    float ag[8], au[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
      ag[m] = 0.0f;
      au[m] = 0.0f;
    }

    for (int k0 = 0; k0 < H; k0 += 256) {
      for (int idx = tid; idx < pc * 64; idx += 128) {
        const int m = idx >> 6, v = idx & 63;
        *reinterpret_cast<float4*>(&s_x[m][(v >> 3) * 36 + ((v & 7) << 2)]) =
            __ldg(reinterpret_cast<const float4*>(x + size_t(s_tok[m]) * size_t(H) + size_t(k0) + size_t(v << 2)));
      }
      __syncthreads();
      if (valid) {
        const int blk = (k0 >> 5) + sub;
        const float sg_b = ink2_ue8m0(__ldg(scgp + blk));
        const float su_b = ink2_ue8m0(__ldg(scup + blk));
        const uint4 g0 = __ldg(wgp + blk * 2 + 0), g1 = __ldg(wgp + blk * 2 + 1);
        const uint4 u0 = __ldg(wup + blk * 2 + 0), u1 = __ldg(wup + blk * 2 + 1);
        auto chunk4_gu = [&](uint32_t wg32, uint32_t wu32, int col_off) {
          const float g_0 = ink2_e4m3(uint8_t(wg32)),       g_1 = ink2_e4m3(uint8_t(wg32 >> 8));
          const float g_2 = ink2_e4m3(uint8_t(wg32 >> 16)), g_3 = ink2_e4m3(uint8_t(wg32 >> 24));
          const float u_0 = ink2_e4m3(uint8_t(wu32)),       u_1 = ink2_e4m3(uint8_t(wu32 >> 8));
          const float u_2 = ink2_e4m3(uint8_t(wu32 >> 16)), u_3 = ink2_e4m3(uint8_t(wu32 >> 24));
          const int scol = sub * 36 + col_off;
          #pragma unroll
          for (int m = 0; m < 8; ++m) {
            if (m < pc) {
              const float4 xv = *reinterpret_cast<const float4*>(&s_x[m][scol]);
              float dg = g_0 * xv.x;
              dg = fmaf(g_1, xv.y, dg);
              dg = fmaf(g_2, xv.z, dg);
              dg = fmaf(g_3, xv.w, dg);
              float du = u_0 * xv.x;
              du = fmaf(u_1, xv.y, du);
              du = fmaf(u_2, xv.z, du);
              du = fmaf(u_3, xv.w, du);
              ag[m] = fmaf(dg, sg_b, ag[m]);
              au[m] = fmaf(du, su_b, au[m]);
            }
          }
        };
        chunk4_gu(g0.x, u0.x, 0);  chunk4_gu(g0.y, u0.y, 4);  chunk4_gu(g0.z, u0.z, 8);  chunk4_gu(g0.w, u0.w, 12);
        chunk4_gu(g1.x, u1.x, 16); chunk4_gu(g1.y, u1.y, 20); chunk4_gu(g1.z, u1.z, 24); chunk4_gu(g1.w, u1.w, 28);
      }
      if (k0 + 256 < H) __syncthreads();
    }

    #pragma unroll
    for (int m = 0; m < 8; ++m) {
      if (m < pc) {
        float vg = ag[m], vu = au[m];
        vg += __shfl_xor_sync(0xffffffffu, vg, 4); vu += __shfl_xor_sync(0xffffffffu, vu, 4);
        vg += __shfl_xor_sync(0xffffffffu, vg, 2); vu += __shfl_xor_sync(0xffffffffu, vu, 2);
        vg += __shfl_xor_sync(0xffffffffu, vg, 1); vu += __shfl_xor_sync(0xffffffffu, vu, 1);
        if (valid && sub == 0) {
          act[size_t(st_pair[start + p0 + m]) * size_t(I) + size_t(j)] =
              (4.0f * tanhf(vg * 0.25f)) * (1.0f / (1.0f + expf(-vg))) * (25.0f * tanhf(vu * 0.04f));
        }
      }
    }
    if (p0 + 8 < count) __syncthreads();
  }
}

__global__ void __launch_bounds__(128) k_moe_mxfp8_w2_g(
    const float* __restrict__ act, const uint8_t* __restrict__ w2, const uint8_t* __restrict__ sc,
    const int32_t* __restrict__ tile_exp, const int32_t* __restrict__ tile_m0,
    const int32_t* __restrict__ tile_cnt, const int32_t* __restrict__ num_tiles,
    const int32_t* __restrict__ st_pair, const float* __restrict__ st_ew,
    float* __restrict__ pair_out, int H, int I) {
  const int eidx = blockIdx.y;
  if (eidx >= *num_tiles) return;
  const int tid = threadIdx.x, n = blockIdx.x * 32 + (tid >> 2), sub = tid & 3;
  const bool valid = (n < H);
  const int count = tile_cnt[eidx], start = tile_m0[eidx], e = tile_exp[eidx];
  const int blocks = I / 32;
  const size_t wrow = size_t(e) * size_t(H) + size_t(n);
  const uint4* wp = valid ? reinterpret_cast<const uint4*>(w2 + wrow * size_t(I)) : nullptr;
  const uint8_t* scp = valid ? (sc + wrow * size_t(blocks)) : nullptr;

  if (count == 1) {
    const int32_t pair0 = st_pair[start];
    const float4* a4 = reinterpret_cast<const float4*>(act + size_t(pair0) * size_t(I));
    float sm0 = 0.0f;
    if (valid) {
      for (int k0 = 0; k0 < I; k0 += 128) {
        const int blk = (k0 >> 5) + sub;
        const int aoff = (k0 >> 2) + (sub << 3);
        const float sb = ink2_ue8m0(__ldg(scp + blk));
        const uint4 w0 = __ldg(wp + blk * 2 + 0), w1 = __ldg(wp + blk * 2 + 1);
        const float4 a0 = __ldg(a4 + aoff + 0), a1 = __ldg(a4 + aoff + 1);
        const float4 a2 = __ldg(a4 + aoff + 2), a3 = __ldg(a4 + aoff + 3);
        const float4 a4v = __ldg(a4 + aoff + 4), a5 = __ldg(a4 + aoff + 5);
        const float4 a6 = __ldg(a4 + aoff + 6), a7 = __ldg(a4 + aoff + 7);
        const float ds = (mxfp8_dot4(w0.x, a0) + mxfp8_dot4(w0.y, a1) + mxfp8_dot4(w0.z, a2) + mxfp8_dot4(w0.w, a3)) +
                         (mxfp8_dot4(w1.x, a4v) + mxfp8_dot4(w1.y, a5) + mxfp8_dot4(w1.z, a6) + mxfp8_dot4(w1.w, a7));
        sm0 = fmaf(ds, sb, sm0);
      }
    }
    sm0 += __shfl_xor_sync(0xffffffffu, sm0, 2);
    sm0 += __shfl_xor_sync(0xffffffffu, sm0, 1);
    if (valid && sub == 0) {
      pair_out[size_t(pair0) * size_t(H) + size_t(n)] = st_ew[start] * sm0;
    }
    return;
  }

  __shared__ alignas(16) float s_a[8][144];
  __shared__ int32_t s_pair[8];

  for (int p0 = 0; p0 < count; p0 += 8) {
    const int pc = min(8, count - p0);
    if (tid < pc) s_pair[tid] = st_pair[start + p0 + tid];
    __syncthreads();

    float sm[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) sm[m] = 0.0f;

    for (int k0 = 0; k0 < I; k0 += 128) {
      for (int idx = tid; idx < pc * 32; idx += 128) {
        const int m = idx >> 5, v = idx & 31;
        *reinterpret_cast<float4*>(&s_a[m][(v >> 3) * 36 + ((v & 7) << 2)]) =
            __ldg(reinterpret_cast<const float4*>(act + size_t(s_pair[m]) * size_t(I) + size_t(k0) + size_t(v << 2)));
      }
      __syncthreads();
      if (valid) {
        const int blk = (k0 >> 5) + sub;
        const float sb = ink2_ue8m0(__ldg(scp + blk));
        const uint4 w0 = __ldg(wp + blk * 2 + 0), w1 = __ldg(wp + blk * 2 + 1);
        auto chunk4 = [&](uint32_t w32, int col_off) {
          const float d0 = ink2_e4m3(uint8_t(w32)),       d1 = ink2_e4m3(uint8_t(w32 >> 8));
          const float d2 = ink2_e4m3(uint8_t(w32 >> 16)), d3 = ink2_e4m3(uint8_t(w32 >> 24));
          const int scol = sub * 36 + col_off;
          #pragma unroll
          for (int m = 0; m < 8; ++m) {
            if (m < pc) {
              const float4 a = *reinterpret_cast<const float4*>(&s_a[m][scol]);
              float dot = d0 * a.x;
              dot = fmaf(d1, a.y, dot);
              dot = fmaf(d2, a.z, dot);
              dot = fmaf(d3, a.w, dot);
              sm[m] = fmaf(dot, sb, sm[m]);
            }
          }
        };
        chunk4(w0.x, 0);  chunk4(w0.y, 4);  chunk4(w0.z, 8);  chunk4(w0.w, 12);
        chunk4(w1.x, 16); chunk4(w1.y, 20); chunk4(w1.z, 24); chunk4(w1.w, 28);
      }
      if (k0 + 128 < I) __syncthreads();
    }

    #pragma unroll
    for (int m = 0; m < 8; ++m) {
      if (m < pc) {
        float vs = sm[m];
        vs += __shfl_xor_sync(0xffffffffu, vs, 2);
        vs += __shfl_xor_sync(0xffffffffu, vs, 1);
        if (valid && sub == 0) {
          pair_out[size_t(s_pair[m]) * size_t(H) + size_t(n)] = st_ew[start + p0 + m] * vs;
        }
      }
    }
    if (p0 + 8 < count) __syncthreads();
  }
}

// Blackwell Tensor Core Grouped MoE Prefill (BM=16/32/64)
template <int BM>
__global__ void k_moe_group_build(const uint32_t* eid, int P, int E, int32_t* pair_idx,
                                  int32_t* tile_exp, int32_t* tile_m0, int32_t* tile_cnt, int32_t* num_tiles) {
  __shared__ int32_t sh_cnt[128], sh_cur[128], sh_off[128], sh_toff[128];
  const int tid = threadIdx.x;
  if (tid < E) sh_cnt[tid] = 0;
  __syncthreads();
  for (int i = tid; i < P; i += 256) atomicAdd(&sh_cnt[eid[i]], 1);
  __syncthreads();
  if (tid == 0) {
    int acc = 0, tacc = 0;
    for (int e = 0; e < E; ++e) {
      const int c = sh_cnt[e];
      sh_off[e] = acc; sh_cur[e] = acc; acc += c;
      sh_toff[e] = tacc; tacc += (c + BM - 1) / BM;
    }
    *num_tiles = tacc;
  }
  __syncthreads();
  for (int i = tid; i < P; i += 256) {
    const int pos = atomicAdd(&sh_cur[eid[i]], 1);
    pair_idx[pos] = i;
  }
  if (tid < E) {
    const int c = sh_cnt[tid], nt = (c + BM - 1) / BM, t0 = sh_toff[tid], m0 = sh_off[tid];
    for (int k = 0; k < nt; ++k) {
      tile_exp[t0 + k] = tid;
      tile_m0[t0 + k] = m0 + k * BM;
      const int rem = c - k * BM;
      tile_cnt[t0 + k] = rem < BM ? rem : BM;
    }
  }
}

template <int BM, bool IS_MXFP8>
__global__ void k_moe_group_w13_tc(const float* x, const float* w13_outer,
                                   const uint8_t* w13, const uint8_t* sc,
                                   const int32_t* pair_idx, const int32_t* tile_exp,
                                   const int32_t* tile_m0, const int32_t* tile_cnt, const int32_t* num_tiles,
                                   float* act, int H, int I, int K_top) {
  const int tile_id = blockIdx.x;
  if (tile_id >= *num_tiles) return;
  __shared__ __nv_bfloat16 sh_A[BM][64];
  __shared__ __nv_bfloat16 sh_Bg[64][64];
  __shared__ __nv_bfloat16 sh_Bu[64][64];
  __shared__ int sh_pair[BM];
  __shared__ int sh_tok[BM];

  const int tid = threadIdx.x, wg = tid >> 5, lane = tid & 31;
  const int wm = wg >> 2, wn = wg & 3, j0 = blockIdx.y * 64;
  const int e = tile_exp[tile_id], m0 = tile_m0[tile_id], cnt = tile_cnt[tile_id];

  if (tid < BM) {
    if (tid < cnt) {
      const int pr = pair_idx[m0 + tid];
      sh_pair[tid] = pr;
      sh_tok[tid] = pr / K_top;
    } else {
      sh_pair[tid] = -1;
      sh_tok[tid] = -1;
    }
  }
  __syncthreads();

  constexpr int NB = 2;
  float acc_g[2][2][4], acc_u[2][2][4];
  #pragma unroll
  for (int mt = 0; mt < 2; ++mt) for (int nt = 0; nt < 2; ++nt) {
    acc_g[mt][nt][0] = acc_g[mt][nt][1] = acc_g[mt][nt][2] = acc_g[mt][nt][3] = 0.0f;
    acc_u[mt][nt][0] = acc_u[mt][nt][1] = acc_u[mt][nt][2] = acc_u[mt][nt][3] = 0.0f;
  }

  const int two_i = 2 * I;
  const size_t exp_w_base = size_t(e) * size_t(two_i);
  const int w_stride = IS_MXFP8 ? H : (H / 2);
  const int sc_stride = IS_MXFP8 ? (H / 32) : (H / 16);

  for (int k0 = 0; k0 < H; k0 += 64) {
    for (int idx8 = tid; idx8 < BM * 8; idx8 += 256) {
      const int r = idx8 >> 3, c8 = idx8 & 7, csw = c8 ^ (r & 7);
      uint32_t* da = reinterpret_cast<uint32_t*>(&sh_A[r][csw * 8]);
      const int tok = sh_tok[r];
      if (tok >= 0) {
        const float* xp = x + size_t(tok) * size_t(H) + k0 + c8 * 8;
        const float4 v0 = *reinterpret_cast<const float4*>(xp);
        const float4 v1 = *reinterpret_cast<const float4*>(xp + 4);
        da[0] = pack_bf2_f32(v0.x, v0.y); da[1] = pack_bf2_f32(v0.z, v0.w);
        da[2] = pack_bf2_f32(v1.x, v1.y); da[3] = pack_bf2_f32(v1.z, v1.w);
      } else {
        da[0] = 0u; da[1] = 0u; da[2] = 0u; da[3] = 0u;
      }
    }

    for (int idx16 = tid; idx16 < 128 * 4; idx16 += 256) {
      const int r_loc = idx16 >> 2, k_q = idx16 & 3;
      const int j_loc = r_loc >> 1, is_up = r_loc & 1;
      const size_t wrow = exp_w_base + size_t(2 * j0 + r_loc);
      __nv_bfloat16* b_row = is_up ? &sh_Bu[j_loc][0] : &sh_Bg[j_loc][0];
      const int c8_a = (k_q * 2 + 0) ^ (j_loc & 7);
      const int c8_b = (k_q * 2 + 1) ^ (j_loc & 7);
      uint32_t* d0 = reinterpret_cast<uint32_t*>(b_row + c8_a * 8);
      uint32_t* d1 = reinterpret_cast<uint32_t*>(b_row + c8_b * 8);
      if (!IS_MXFP8) {
        const int blk = (k0 >> 4) + k_q;
        const float sc_v = ink2_e4m3(__ldg(sc + wrow * size_t(sc_stride) + size_t(blk)));
        const uint2 w64 = __ldg(reinterpret_cast<const uint2*>(w13 + wrow * size_t(w_stride) + size_t(blk) * 8));
        d0[0] = pack_bf2_f32(e2m1_bit(w64.x) * sc_v, e2m1_bit(w64.x >> 4) * sc_v);
        d0[1] = pack_bf2_f32(e2m1_bit(w64.x >> 8) * sc_v, e2m1_bit(w64.x >> 12) * sc_v);
        d0[2] = pack_bf2_f32(e2m1_bit(w64.x >> 16) * sc_v, e2m1_bit(w64.x >> 20) * sc_v);
        d0[3] = pack_bf2_f32(e2m1_bit(w64.x >> 24) * sc_v, e2m1_bit(w64.x >> 28) * sc_v);
        d1[0] = pack_bf2_f32(e2m1_bit(w64.y) * sc_v, e2m1_bit(w64.y >> 4) * sc_v);
        d1[1] = pack_bf2_f32(e2m1_bit(w64.y >> 8) * sc_v, e2m1_bit(w64.y >> 12) * sc_v);
        d1[2] = pack_bf2_f32(e2m1_bit(w64.y >> 16) * sc_v, e2m1_bit(w64.y >> 20) * sc_v);
        d1[3] = pack_bf2_f32(e2m1_bit(w64.y >> 24) * sc_v, e2m1_bit(w64.y >> 28) * sc_v);
      } else {
        const int blk = (k0 >> 5) + (k_q >> 1);
        const float sc_v = ink2_ue8m0(__ldg(sc + wrow * size_t(sc_stride) + size_t(blk)));
        const uint4 w128 = __ldg(reinterpret_cast<const uint4*>(w13 + wrow * size_t(w_stride) + k0 + k_q * 16));
        d0[0] = pack_bf2_f32(ink2_e4m3(uint8_t(w128.x)) * sc_v, ink2_e4m3(uint8_t(w128.x >> 8)) * sc_v);
        d0[1] = pack_bf2_f32(ink2_e4m3(uint8_t(w128.x >> 16)) * sc_v, ink2_e4m3(uint8_t(w128.x >> 24)) * sc_v);
        d0[2] = pack_bf2_f32(ink2_e4m3(uint8_t(w128.y)) * sc_v, ink2_e4m3(uint8_t(w128.y >> 8)) * sc_v);
        d0[3] = pack_bf2_f32(ink2_e4m3(uint8_t(w128.y >> 16)) * sc_v, ink2_e4m3(uint8_t(w128.y >> 24)) * sc_v);
        d1[0] = pack_bf2_f32(ink2_e4m3(uint8_t(w128.z)) * sc_v, ink2_e4m3(uint8_t(w128.z >> 8)) * sc_v);
        d1[1] = pack_bf2_f32(ink2_e4m3(uint8_t(w128.z >> 16)) * sc_v, ink2_e4m3(uint8_t(w128.z >> 24)) * sc_v);
        d1[2] = pack_bf2_f32(ink2_e4m3(uint8_t(w128.w)) * sc_v, ink2_e4m3(uint8_t(w128.w >> 8)) * sc_v);
        d1[3] = pack_bf2_f32(ink2_e4m3(uint8_t(w128.w >> 16)) * sc_v, ink2_e4m3(uint8_t(w128.w >> 24)) * sc_v);
      }
    }
    __syncthreads();

    if (BM >= 64 || wm == 0) {
      const int m_warp_off = (BM >= 64) ? (wm * 32) : 0;
      const int n_mt = (BM >= 64) ? 2 : (BM / 16);
      #pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        uint32_t bg_frag[NB][2], bu_frag[NB][2];
        #pragma unroll
        for (int nt = 0; nt < NB; ++nt) {
          const int br = wn * 16 + nt * 8 + (lane & 7);
          const int bc = (ks * 2 + ((lane >> 3) & 1)) ^ (br & 7);
          ldmatrix_x2(bg_frag[nt], &sh_Bg[br][bc * 8]);
          ldmatrix_x2(bu_frag[nt], &sh_Bu[br][bc * 8]);
        }
        #pragma unroll
        for (int mt = 0; mt < n_mt; ++mt) {
          uint32_t a_frag[4];
          const int ar = m_warp_off + mt * 16 + (lane & 15);
          const int ac = (ks * 2 + (lane >> 4)) ^ (ar & 7);
          ldmatrix_x4(a_frag, &sh_A[ar][ac * 8]);
          #pragma unroll
          for (int nt = 0; nt < NB; ++nt) {
            mma_m16n8k16_bf16(acc_g[mt][nt], a_frag, bg_frag[nt], acc_g[mt][nt]);
            mma_m16n8k16_bf16(acc_u[mt][nt], a_frag, bu_frag[nt], acc_u[mt][nt]);
          }
        }
      }
    }
    __syncthreads();
  }

  if (BM < 64 && wm != 0) return;
  const int m_warp_off = (BM >= 64) ? (wm * 32) : 0;
  const int n_mt = (BM >= 64) ? 2 : (BM / 16);
  const float os = IS_MXFP8 ? 1.0f : w13_outer[e];
  const int gid = lane >> 2, t4 = lane & 3;
  #pragma unroll
  for (int mt = 0; mt < n_mt; ++mt) {
    const int r0 = m_warp_off + mt * 16 + gid, r1 = r0 + 8;
    const int pr0 = (r0 < cnt) ? sh_pair[r0] : -1;
    const int pr1 = (r1 < cnt) ? sh_pair[r1] : -1;
    #pragma unroll
    for (int nt = 0; nt < NB; ++nt) {
      const int j_col = j0 + wn * 16 + nt * 8 + t4 * 2;
      if (pr0 >= 0) {
        const float g0 = acc_g[mt][nt][0] * os, u0 = acc_u[mt][nt][0] * os;
        const float g1 = acc_g[mt][nt][1] * os, u1 = acc_u[mt][nt][1] * os;
        act[size_t(pr0) * size_t(I) + size_t(j_col + 0)] =
            (4.0f * tanhf(g0 * 0.25f)) * (1.0f / (1.0f + expf(-g0))) * (25.0f * tanhf(u0 * 0.04f));
        act[size_t(pr0) * size_t(I) + size_t(j_col + 1)] =
            (4.0f * tanhf(g1 * 0.25f)) * (1.0f / (1.0f + expf(-g1))) * (25.0f * tanhf(u1 * 0.04f));
      }
      if (pr1 >= 0) {
        const float g0 = acc_g[mt][nt][2] * os, u0 = acc_u[mt][nt][2] * os;
        const float g1 = acc_g[mt][nt][3] * os, u1 = acc_u[mt][nt][3] * os;
        act[size_t(pr1) * size_t(I) + size_t(j_col + 0)] =
            (4.0f * tanhf(g0 * 0.25f)) * (1.0f / (1.0f + expf(-g0))) * (25.0f * tanhf(u0 * 0.04f));
        act[size_t(pr1) * size_t(I) + size_t(j_col + 1)] =
            (4.0f * tanhf(g1 * 0.25f)) * (1.0f / (1.0f + expf(-g1))) * (25.0f * tanhf(u1 * 0.04f));
      }
    }
  }
}

template <int BM, bool IS_MXFP8>
__global__ void k_moe_group_w2_tc(const float* act, const float* ew, const float* w2_outer,
                                  const uint8_t* w2, const uint8_t* sc,
                                  const int32_t* pair_idx, const int32_t* tile_exp,
                                  const int32_t* tile_m0, const int32_t* tile_cnt, const int32_t* num_tiles,
                                  float* pair_out, int H, int I) {
  const int tile_id = blockIdx.x;
  if (tile_id >= *num_tiles) return;
  __shared__ __nv_bfloat16 sh_A[BM][64];
  __shared__ __nv_bfloat16 sh_B[128][64];
  __shared__ int sh_pair[BM];

  const int tid = threadIdx.x, wg = tid >> 5, lane = tid & 31;
  const int wm = wg >> 2, wn = wg & 3, n0 = blockIdx.y * 128;
  const int e = tile_exp[tile_id], m0 = tile_m0[tile_id], cnt = tile_cnt[tile_id];

  if (tid < BM) sh_pair[tid] = (tid < cnt) ? pair_idx[m0 + tid] : -1;
  __syncthreads();

  float acc[2][4][4];
  #pragma unroll
  for (int mt = 0; mt < 2; ++mt) for (int nt = 0; nt < 4; ++nt)
    acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;

  const size_t exp_w_base = size_t(e) * size_t(H);
  const int w_stride = IS_MXFP8 ? I : (I / 2);
  const int sc_stride = IS_MXFP8 ? (I / 32) : (I / 16);

  for (int k0 = 0; k0 < I; k0 += 64) {
    for (int idx8 = tid; idx8 < BM * 8; idx8 += 256) {
      const int r = idx8 >> 3, c8 = idx8 & 7, csw = c8 ^ (r & 7);
      uint32_t* da = reinterpret_cast<uint32_t*>(&sh_A[r][csw * 8]);
      const int pr = sh_pair[r];
      if (pr >= 0) {
        const float* ap = act + size_t(pr) * size_t(I) + k0 + c8 * 8;
        const float4 v0 = *reinterpret_cast<const float4*>(ap);
        const float4 v1 = *reinterpret_cast<const float4*>(ap + 4);
        da[0] = pack_bf2_f32(v0.x, v0.y); da[1] = pack_bf2_f32(v0.z, v0.w);
        da[2] = pack_bf2_f32(v1.x, v1.y); da[3] = pack_bf2_f32(v1.z, v1.w);
      } else {
        da[0] = 0u; da[1] = 0u; da[2] = 0u; da[3] = 0u;
      }
    }

    for (int idx16 = tid; idx16 < 128 * 4; idx16 += 256) {
      const int r_loc = idx16 >> 2, k_q = idx16 & 3;
      const size_t wrow = exp_w_base + size_t(n0 + r_loc);
      const int c8_a = (k_q * 2 + 0) ^ (r_loc & 7);
      const int c8_b = (k_q * 2 + 1) ^ (r_loc & 7);
      uint32_t* d0 = reinterpret_cast<uint32_t*>(&sh_B[r_loc][c8_a * 8]);
      uint32_t* d1 = reinterpret_cast<uint32_t*>(&sh_B[r_loc][c8_b * 8]);
      if (!IS_MXFP8) {
        const int blk = (k0 >> 4) + k_q;
        const float sc_v = ink2_e4m3(__ldg(sc + wrow * size_t(sc_stride) + size_t(blk)));
        const uint2 w64 = __ldg(reinterpret_cast<const uint2*>(w2 + wrow * size_t(w_stride) + size_t(blk) * 8));
        d0[0] = pack_bf2_f32(e2m1_bit(w64.x) * sc_v, e2m1_bit(w64.x >> 4) * sc_v);
        d0[1] = pack_bf2_f32(e2m1_bit(w64.x >> 8) * sc_v, e2m1_bit(w64.x >> 12) * sc_v);
        d0[2] = pack_bf2_f32(e2m1_bit(w64.x >> 16) * sc_v, e2m1_bit(w64.x >> 20) * sc_v);
        d0[3] = pack_bf2_f32(e2m1_bit(w64.x >> 24) * sc_v, e2m1_bit(w64.x >> 28) * sc_v);
        d1[0] = pack_bf2_f32(e2m1_bit(w64.y) * sc_v, e2m1_bit(w64.y >> 4) * sc_v);
        d1[1] = pack_bf2_f32(e2m1_bit(w64.y >> 8) * sc_v, e2m1_bit(w64.y >> 12) * sc_v);
        d1[2] = pack_bf2_f32(e2m1_bit(w64.y >> 16) * sc_v, e2m1_bit(w64.y >> 20) * sc_v);
        d1[3] = pack_bf2_f32(e2m1_bit(w64.y >> 24) * sc_v, e2m1_bit(w64.y >> 28) * sc_v);
      } else {
        const int blk = (k0 >> 5) + (k_q >> 1);
        const float sc_v = ink2_ue8m0(__ldg(sc + wrow * size_t(sc_stride) + size_t(blk)));
        const uint4 w128 = __ldg(reinterpret_cast<const uint4*>(w2 + wrow * size_t(w_stride) + k0 + k_q * 16));
        d0[0] = pack_bf2_f32(ink2_e4m3(uint8_t(w128.x)) * sc_v, ink2_e4m3(uint8_t(w128.x >> 8)) * sc_v);
        d0[1] = pack_bf2_f32(ink2_e4m3(uint8_t(w128.x >> 16)) * sc_v, ink2_e4m3(uint8_t(w128.x >> 24)) * sc_v);
        d0[2] = pack_bf2_f32(ink2_e4m3(uint8_t(w128.y)) * sc_v, ink2_e4m3(uint8_t(w128.y >> 8)) * sc_v);
        d0[3] = pack_bf2_f32(ink2_e4m3(uint8_t(w128.y >> 16)) * sc_v, ink2_e4m3(uint8_t(w128.y >> 24)) * sc_v);
        d1[0] = pack_bf2_f32(ink2_e4m3(uint8_t(w128.z)) * sc_v, ink2_e4m3(uint8_t(w128.z >> 8)) * sc_v);
        d1[1] = pack_bf2_f32(ink2_e4m3(uint8_t(w128.z >> 16)) * sc_v, ink2_e4m3(uint8_t(w128.z >> 24)) * sc_v);
        d1[2] = pack_bf2_f32(ink2_e4m3(uint8_t(w128.w)) * sc_v, ink2_e4m3(uint8_t(w128.w >> 8)) * sc_v);
        d1[3] = pack_bf2_f32(ink2_e4m3(uint8_t(w128.w >> 16)) * sc_v, ink2_e4m3(uint8_t(w128.w >> 24)) * sc_v);
      }
    }
    __syncthreads();

    if (BM >= 64 || wm == 0) {
      const int m_warp_off = (BM >= 64) ? (wm * 32) : 0;
      const int n_mt = (BM >= 64) ? 2 : (BM / 16);
      #pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        uint32_t b_frag[4][2];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int br = wn * 32 + nt * 8 + (lane & 7);
          const int bc = (ks * 2 + ((lane >> 3) & 1)) ^ (br & 7);
          ldmatrix_x2(b_frag[nt], &sh_B[br][bc * 8]);
        }
        #pragma unroll
        for (int mt = 0; mt < n_mt; ++mt) {
          uint32_t a_frag[4];
          const int ar = m_warp_off + mt * 16 + (lane & 15);
          const int ac = (ks * 2 + (lane >> 4)) ^ (ar & 7);
          ldmatrix_x4(a_frag, &sh_A[ar][ac * 8]);
          #pragma unroll
          for (int nt = 0; nt < 4; ++nt) mma_m16n8k16_bf16(acc[mt][nt], a_frag, b_frag[nt], acc[mt][nt]);
        }
      }
    }
    __syncthreads();
  }

  if (BM < 64 && wm != 0) return;
  const int m_warp_off = (BM >= 64) ? (wm * 32) : 0;
  const int n_mt = (BM >= 64) ? 2 : (BM / 16);
  const float os = IS_MXFP8 ? 1.0f : w2_outer[e];
  const int gid = lane >> 2, t4 = lane & 3;
  #pragma unroll
  for (int mt = 0; mt < n_mt; ++mt) {
    const int r0 = m_warp_off + mt * 16 + gid, r1 = r0 + 8;
    const int pr0 = (r0 < cnt) ? sh_pair[r0] : -1;
    const int pr1 = (r1 < cnt) ? sh_pair[r1] : -1;
    const float wt0 = (pr0 >= 0) ? (ew[pr0] * os) : 0.0f;
    const float wt1 = (pr1 >= 0) ? (ew[pr1] * os) : 0.0f;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int n_col = n0 + wn * 32 + nt * 8 + t4 * 2;
      if (pr0 >= 0) {
        pair_out[size_t(pr0) * size_t(H) + size_t(n_col + 0)] = acc[mt][nt][0] * wt0;
        pair_out[size_t(pr0) * size_t(H) + size_t(n_col + 1)] = acc[mt][nt][1] * wt0;
      }
      if (pr1 >= 0) {
        pair_out[size_t(pr1) * size_t(H) + size_t(n_col + 0)] = acc[mt][nt][2] * wt1;
        pair_out[size_t(pr1) * size_t(H) + size_t(n_col + 1)] = acc[mt][nt][3] * wt1;
      }
    }
  }
}

__global__ void k_add(const float* src, float* dst, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] += src[i];
}

__global__ void k_add3(const float* a, const float* b, float* dst, int n) {
  const int i4 = blockIdx.x * blockDim.x + threadIdx.x;
  const int n4 = n >> 2;
  if (i4 < n4) {
    const float4 av = reinterpret_cast<const float4*>(a)[i4];
    const float4 bv = reinterpret_cast<const float4*>(b)[i4];
    reinterpret_cast<float4*>(dst)[i4] = make_float4(av.x + bv.x, av.y + bv.y, av.z + bv.z, av.w + bv.w);
    return;
  }
  const int i = (n4 << 2) + (i4 - n4);
  if (i < n) dst[i] = a[i] + b[i];
}

__global__ void k_softcap(float* x, int n, float cap, float inv_cap) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] = cap * tanhf(x[i] * inv_cap);
}

__global__ void k_suppress_mask(float* logits, int V, const uint8_t* mask_bits) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < V && mask_bits[i]) logits[i] = -INFINITY;
}

__global__ void k_suppress_mask_rows(float* logits, int V, const uint8_t* mask_bits) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < V && mask_bits[i]) logits[size_t(blockIdx.y) * size_t(V) + size_t(i)] = -INFINITY;
}

__global__ void k_argmax_p1(const float* logits, int V, float* blk_v, int32_t* blk_i) {
  __shared__ float sv[32];
  __shared__ int32_t si[32];
  const int tid = threadIdx.x, ntg = blockDim.x, sg = tid >> 5, lane = tid & 31;
  const int bid = blockIdx.x, nblk = gridDim.x, row = blockIdx.y;
  const float* src = logits + size_t(row) * size_t(V);
  float best_v = -INFINITY;
  int32_t best_i = 0x7fffffff;
  for (int i = bid * ntg + tid; i < V; i += nblk * ntg) {
    const float v = src[i];
    if (v > best_v || (v == best_v && i < best_i)) { best_v = v; best_i = i; }
  }
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, best_v, o);
    const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, o);
    if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
  }
  if (lane == 0) { sv[sg] = best_v; si[sg] = best_i; }
  __syncthreads();
  if (sg == 0) {
    const int nsg = ntg >> 5;
    float v = lane < nsg ? sv[lane] : -INFINITY;
    int32_t id = lane < nsg ? si[lane] : 0x7fffffff;
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, v, o);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, id, o);
      if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
    }
    if (lane == 0) {
      const size_t idx = size_t(row) * size_t(nblk) + size_t(bid);
      blk_v[idx] = v;
      blk_i[idx] = id;
    }
  }
}

__global__ void k_argmax_p2(const float* blk_v, const int32_t* blk_i, int nblk, int32_t* d_toks) {
  __shared__ float sv[32];
  __shared__ int32_t si[32];
  const int tid = threadIdx.x, ntg = blockDim.x, sg = tid >> 5, lane = tid & 31;
  const int row = blockIdx.y;
  const size_t base = size_t(row) * size_t(nblk);
  float best_v = -INFINITY;
  int32_t best_i = 0x7fffffff;
  for (int i = tid; i < nblk; i += ntg) {
    const float v = blk_v[base + i];
    const int32_t id = blk_i[base + i];
    if (v > best_v || (v == best_v && id < best_i)) { best_v = v; best_i = id; }
  }
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, best_v, o);
    const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, o);
    if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
  }
  if (lane == 0) { sv[sg] = best_v; si[sg] = best_i; }
  __syncthreads();
  if (sg == 0) {
    const int nsg = ntg >> 5;
    float v = lane < nsg ? sv[lane] : -INFINITY;
    int32_t id = lane < nsg ? si[lane] : 0x7fffffff;
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, v, o);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, id, o);
      if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
    }
    if (lane == 0) d_toks[row] = id;
  }
}

// ---- 12. MTP Drafter Kernels ----
__global__ void k_mtp_fuse_norm(const float* t0, const float* t1, const float* t2, const float* t3, int row_off,
                                float w0, float w1, float w2, float w3,
                                const void* norm_w, bool norm_f32, float* out, int H, float eps) {
  __shared__ float sh[32];
  const int t = blockIdx.x, tid = threadIdx.x, ntg = blockDim.x;
  const size_t src_base = size_t(row_off + t) * size_t(H);
  const size_t dst_base = size_t(t) * size_t(H);
  if (H == 2304 && ntg == 192) {
    const int c0 = tid * 4, c1 = (tid + 192) * 4, c2 = (tid + 384) * 4;
    auto ld4 = [](const float* p, size_t off) { return *reinterpret_cast<const float4*>(p + off); };
    const float4 a0 = ld4(t0, src_base + c0), b0 = ld4(t1, src_base + c0), g0 = ld4(t2, src_base + c0), d0 = ld4(t3, src_base + c0);
    const float4 a1 = ld4(t0, src_base + c1), b1 = ld4(t1, src_base + c1), g1 = ld4(t2, src_base + c1), d1 = ld4(t3, src_base + c1);
    const float4 a2 = ld4(t0, src_base + c2), b2 = ld4(t1, src_base + c2), g2 = ld4(t2, src_base + c2), d2 = ld4(t3, src_base + c2);
    const float4 s0 = make_float4(w0*a0.x + w1*b0.x + w2*g0.x + w3*d0.x, w0*a0.y + w1*b0.y + w2*g0.y + w3*d0.y,
                                  w0*a0.z + w1*b0.z + w2*g0.z + w3*d0.z, w0*a0.w + w1*b0.w + w2*g0.w + w3*d0.w);
    const float4 s1 = make_float4(w0*a1.x + w1*b1.x + w2*g1.x + w3*d1.x, w0*a1.y + w1*b1.y + w2*g1.y + w3*d1.y,
                                  w0*a1.z + w1*b1.z + w2*g1.z + w3*d1.z, w0*a1.w + w1*b1.w + w2*g1.w + w3*d1.w);
    const float4 s2 = make_float4(w0*a2.x + w1*b2.x + w2*g2.x + w3*d2.x, w0*a2.y + w1*b2.y + w2*g2.y + w3*d2.y,
                                  w0*a2.z + w1*b2.z + w2*g2.z + w3*d2.z, w0*a2.w + w1*b2.w + w2*g2.w + w3*d2.w);
    const float ss = block_sum_6w(
        (s0.x*s0.x + s0.y*s0.y + s0.z*s0.z + s0.w*s0.w) +
        (s1.x*s1.x + s1.y*s1.y + s1.z*s1.z + s1.w*s1.w) +
        (s2.x*s2.x + s2.y*s2.y + s2.z*s2.z + s2.w*s2.w), sh);
    const float inv = rsqrtf(ss / 2304.0f + eps);
    float4 nw0, nw1, nw2;
    if (norm_f32) {
      const float4* wf = reinterpret_cast<const float4*>(norm_w);
      nw0 = wf[tid]; nw1 = wf[tid + 192]; nw2 = wf[tid + 384];
    } else {
      const uint2* wb = reinterpret_cast<const uint2*>(norm_w);
      const uint2 u0 = __ldg(wb + tid), u1 = __ldg(wb + tid + 192), u2 = __ldg(wb + tid + 384);
      nw0 = make_float4(ink2_bf16_lo(u0.x), ink2_bf16_hi(u0.x), ink2_bf16_lo(u0.y), ink2_bf16_hi(u0.y));
      nw1 = make_float4(ink2_bf16_lo(u1.x), ink2_bf16_hi(u1.x), ink2_bf16_lo(u1.y), ink2_bf16_hi(u1.y));
      nw2 = make_float4(ink2_bf16_lo(u2.x), ink2_bf16_hi(u2.x), ink2_bf16_lo(u2.y), ink2_bf16_hi(u2.y));
    }
    float4* dst4 = reinterpret_cast<float4*>(out + dst_base);
    dst4[tid] = make_float4(s0.x * inv * nw0.x, s0.y * inv * nw0.y, s0.z * inv * nw0.z, s0.w * inv * nw0.w);
    dst4[tid + 192] = make_float4(s1.x * inv * nw1.x, s1.y * inv * nw1.y, s1.z * inv * nw1.z, s1.w * inv * nw1.w);
    dst4[tid + 384] = make_float4(s2.x * inv * nw2.x, s2.y * inv * nw2.y, s2.z * inv * nw2.z, s2.w * inv * nw2.w);
    return;
  }
  float xs[24], ss = 0.0f;
  int k = 0;
  for (int c = tid; c < H; c += ntg, ++k) {
    const float v = w0 * t0[src_base + c] + w1 * t1[src_base + c] + w2 * t2[src_base + c] + w3 * t3[src_base + c];
    xs[k] = v; ss += v * v;
  }
  ss = block_sum(ss, sh);
  const float inv = rsqrtf(ss / float(H) + eps);
  k = 0;
  for (int c = tid; c < H; c += ntg, ++k) {
    const float nw = norm_f32 ? static_cast<const float*>(norm_w)[c]
                              : __bfloat162float(static_cast<const __nv_bfloat16*>(norm_w)[c]);
    out[dst_base + c] = xs[k] * inv * nw;
  }
}

__global__ void k_mtp_prep_block(const int32_t* d_anchor_tok, const __nv_bfloat16* embed,
                                 const __nv_bfloat16* embed_norm, const __nv_bfloat16* mask_embed,
                                 float* out, int H, float eps) {
  __shared__ float sh[32];
  const int t = blockIdx.x, tid = threadIdx.x, ntg = blockDim.x;
  float* dst = out + size_t(t) * size_t(H);
  if (t == 0) {
    const int id = d_anchor_tok[0];
    const __nv_bfloat16* row = embed + size_t(id) * size_t(H);
    if (H == 2304 && ntg == 192) {
      const uint2* r2 = reinterpret_cast<const uint2*>(row);
      const uint2* w2 = reinterpret_cast<const uint2*>(embed_norm);
      const uint2 u0 = __ldg(r2 + tid), u1 = __ldg(r2 + tid + 192), u2 = __ldg(r2 + tid + 384);
      const float4 v0 = make_float4(ink2_bf16_lo(u0.x), ink2_bf16_hi(u0.x), ink2_bf16_lo(u0.y), ink2_bf16_hi(u0.y));
      const float4 v1 = make_float4(ink2_bf16_lo(u1.x), ink2_bf16_hi(u1.x), ink2_bf16_lo(u1.y), ink2_bf16_hi(u1.y));
      const float4 v2 = make_float4(ink2_bf16_lo(u2.x), ink2_bf16_hi(u2.x), ink2_bf16_lo(u2.y), ink2_bf16_hi(u2.y));
      const float ss = block_sum_6w(
          (v0.x*v0.x + v0.y*v0.y + v0.z*v0.z + v0.w*v0.w) +
          (v1.x*v1.x + v1.y*v1.y + v1.z*v1.z + v1.w*v1.w) +
          (v2.x*v2.x + v2.y*v2.y + v2.z*v2.z + v2.w*v2.w), sh);
      const float inv = rsqrtf(ss / 2304.0f + eps);
      const uint2 n0 = __ldg(w2 + tid), n1 = __ldg(w2 + tid + 192), n2 = __ldg(w2 + tid + 384);
      float4* d4 = reinterpret_cast<float4*>(dst);
      d4[tid] = make_float4(v0.x*inv*ink2_bf16_lo(n0.x), v0.y*inv*ink2_bf16_hi(n0.x), v0.z*inv*ink2_bf16_lo(n0.y), v0.w*inv*ink2_bf16_hi(n0.y));
      d4[tid + 192] = make_float4(v1.x*inv*ink2_bf16_lo(n1.x), v1.y*inv*ink2_bf16_hi(n1.x), v1.z*inv*ink2_bf16_lo(n1.y), v1.w*inv*ink2_bf16_hi(n1.y));
      d4[tid + 384] = make_float4(v2.x*inv*ink2_bf16_lo(n2.x), v2.y*inv*ink2_bf16_hi(n2.x), v2.z*inv*ink2_bf16_lo(n2.y), v2.w*inv*ink2_bf16_hi(n2.y));
      return;
    }
    float xs[24], ss = 0.0f;
    int k = 0;
    for (int c = tid; c < H; c += ntg, ++k) { const float v = __bfloat162float(row[c]); xs[k] = v; ss += v * v; }
    ss = block_sum(ss, sh);
    const float inv = rsqrtf(ss / float(H) + eps);
    k = 0;
    for (int c = tid; c < H; c += ntg, ++k) dst[c] = xs[k] * inv * __bfloat162float(embed_norm[c]);
    return;
  }
  if (H == 2304 && ntg == 192) {
    const uint2* m2 = reinterpret_cast<const uint2*>(mask_embed);
    const uint2 u0 = __ldg(m2 + tid), u1 = __ldg(m2 + tid + 192), u2 = __ldg(m2 + tid + 384);
    float4* d4 = reinterpret_cast<float4*>(dst);
    d4[tid] = make_float4(ink2_bf16_lo(u0.x), ink2_bf16_hi(u0.x), ink2_bf16_lo(u0.y), ink2_bf16_hi(u0.y));
    d4[tid + 192] = make_float4(ink2_bf16_lo(u1.x), ink2_bf16_hi(u1.x), ink2_bf16_lo(u1.y), ink2_bf16_hi(u1.y));
    d4[tid + 384] = make_float4(ink2_bf16_lo(u2.x), ink2_bf16_hi(u2.x), ink2_bf16_lo(u2.y), ink2_bf16_hi(u2.y));
    return;
  }
  for (int c = tid; c < H; c += ntg) dst[c] = __bfloat162float(mask_embed[c]);
}

template <bool KV_BF16>
__global__ void k_mtp_qk_rope_cache(float* q, float* k, const float* v,
                                    const __nv_bfloat16* q_norm, const __nv_bfloat16* k_norm,
                                    void* kc, void* vc, int Hq, int Hkv, int D, int pos0,
                                    const int32_t* d_pos_ptr, int kv_cap, bool is_swa,
                                    bool draft_mode, float eps, float theta) {
  __shared__ float sh[32];
  __shared__ float sh_vec[128];
  const int tid = threadIdx.x, t = blockIdx.y;
  const int base_pos = d_pos_ptr ? *d_pos_ptr : pos0;
  const int pos = base_pos + t;
  const int half_d = D >> 1, pair = tid < half_d ? tid : (tid - half_d);
  const float inv_freq = expf(-float(2 * pair) / float(D) * logf(theta));
  const float ang = float(pos) * inv_freq;
  const float ca = cosf(ang), sa = sinf(ang);

  if (!draft_mode) {
    const int h = blockIdx.x;
    const size_t off = (size_t(t) * size_t(Hkv) + size_t(h)) * size_t(D) + size_t(tid);
    const float kv = k[off];
    const float ss = block_sum(kv * kv, sh);
    sh_vec[tid] = kv * rsqrtf(ss / float(D) + eps) * __bfloat162float(k_norm[tid]);
    __syncthreads();
    const float cur = sh_vec[tid];
    const float partner = sh_vec[tid < half_d ? (tid + half_d) : (tid - half_d)];
    const float rot = tid < half_d ? (cur * ca - partner * sa) : (partner * sa + cur * ca);
    const int slot = is_swa ? (pos % kv_cap) : pos;
    const size_t dst = (size_t(slot) * size_t(Hkv) + size_t(h)) * size_t(D) + size_t(tid);
    kv_store1<KV_BF16>(kc, dst, rot);
    kv_store1<KV_BF16>(vc, dst, v[off]);
    return;
  }

  if (blockIdx.x < Hq) {
    const int h = blockIdx.x;
    const size_t off = (size_t(t) * size_t(Hq) + size_t(h)) * size_t(D) + size_t(tid);
    const float qv = q[off];
    const float ss = block_sum(qv * qv, sh);
    sh_vec[tid] = qv * rsqrtf(ss / float(D) + eps) * __bfloat162float(q_norm[tid]);
    __syncthreads();
    const float cur = sh_vec[tid];
    const float partner = sh_vec[tid < half_d ? (tid + half_d) : (tid - half_d)];
    q[off] = tid < half_d ? (cur * ca - partner * sa) : (partner * sa + cur * ca);
  } else {
    const int h = blockIdx.x - Hq;
    const size_t off = (size_t(t) * size_t(Hkv) + size_t(h)) * size_t(D) + size_t(tid);
    const float kv = k[off];
    const float ss = block_sum(kv * kv, sh);
    sh_vec[tid] = kv * rsqrtf(ss / float(D) + eps) * __bfloat162float(k_norm[tid]);
    __syncthreads();
    const float cur = sh_vec[tid];
    const float partner = sh_vec[tid < half_d ? (tid + half_d) : (tid - half_d)];
    k[off] = tid < half_d ? (cur * ca - partner * sa) : (partner * sa + cur * ca);
  }
}

template <bool KV_BF16>
__global__ void k_mtp_attn(const float* q, const void* kc, const void* vc,
                           const float* k_blk, const float* v_blk, float* out,
                           int B, int P, const int32_t* d_pos_ptr, int kv_cap,
                           int Hq, int Hkv, int D, bool is_swa, int swa, float scale) {
  __shared__ float tgm[8], tgl[8], tgo[8][128];
  const int h = blockIdx.x, b = blockIdx.y;
  const int sg = threadIdx.x >> 5, lane = threadIdx.x & 31, nsg = blockDim.x >> 5;
  const int hkv = h / (Hq / Hkv), d0 = lane * 4;
  const size_t qoff = (size_t(b) * size_t(Hq) + size_t(h)) * size_t(D) + size_t(d0);
  const float4 qv = *reinterpret_cast<const float4*>(q + qoff);
  const int P_val = d_pos_ptr ? *d_pos_ptr : P;
  const int k_start = (is_swa && P_val > swa) ? (P_val - swa) : 0;

  float mw = -INFINITY, lw = 0.0f;
  float4 ow = make_float4(0, 0, 0, 0);
  for (int kp = k_start + sg; kp < P_val; kp += nsg) {
    const int slot = is_swa ? (kp % kv_cap) : kp;
    const size_t koff = (size_t(slot) * size_t(Hkv) + size_t(hkv)) * size_t(D) + size_t(d0);
    const float4 kv = kv_load4<KV_BF16>(kc, koff);
    const float sc = warp_sum(qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w) * scale;
    const float4 vv = kv_load4<KV_BF16>(vc, koff);
    if (lw == 0.0f) {
      mw = sc; lw = 1.0f; ow = vv;
    } else {
      const float nm = fmaxf(mw, sc);
      const float e1 = expf(mw - nm), e2 = expf(sc - nm);
      ow = make_float4(ow.x * e1 + vv.x * e2, ow.y * e1 + vv.y * e2,
                       ow.z * e1 + vv.z * e2, ow.w * e1 + vv.w * e2);
      lw = lw * e1 + e2;
      mw = nm;
    }
  }
  for (int kb = sg; kb < B; kb += nsg) {
    const size_t koff = (size_t(kb) * size_t(Hkv) + size_t(hkv)) * size_t(D) + size_t(d0);
    const float4 kv = *reinterpret_cast<const float4*>(k_blk + koff);
    const float sc = warp_sum(qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w) * scale;
    const float4 vv = *reinterpret_cast<const float4*>(v_blk + koff);
    if (lw == 0.0f) {
      mw = sc; lw = 1.0f; ow = vv;
    } else {
      const float nm = fmaxf(mw, sc);
      const float e1 = expf(mw - nm), e2 = expf(sc - nm);
      ow = make_float4(ow.x * e1 + vv.x * e2, ow.y * e1 + vv.y * e2,
                       ow.z * e1 + vv.z * e2, ow.w * e1 + vv.w * e2);
      lw = lw * e1 + e2;
      mw = nm;
    }
  }
  if (lane == 0) { tgm[sg] = mw; tgl[sg] = lw; }
  *reinterpret_cast<float4*>(&tgo[sg][d0]) = ow;
  __syncthreads();
  if (sg == 0) {
    float mm = -INFINITY, ll = 0.0f;
    float4 oo = make_float4(0, 0, 0, 0);
    for (int s = 0; s < nsg; ++s) {
      const float l2 = tgl[s];
      if (l2 == 0.0f) continue;
      const float m2 = tgm[s];
      const float4 o2 = *reinterpret_cast<const float4*>(&tgo[s][d0]);
      if (ll == 0.0f) {
        mm = m2; ll = l2; oo = o2;
      } else {
        const float nm = fmaxf(mm, m2);
        const float e1 = expf(mm - nm), e2 = expf(m2 - nm);
        oo = make_float4(oo.x * e1 + o2.x * e2, oo.y * e1 + o2.y * e2,
                         oo.z * e1 + o2.z * e2, oo.w * e1 + o2.w * e2);
        ll = ll * e1 + l2 * e2;
        mm = nm;
      }
    }
    const float invl = 1.0f / ll;
    *reinterpret_cast<float4*>(out + qoff) = make_float4(oo.x * invl, oo.y * invl, oo.z * invl, oo.w * invl);
  }
}

template <int MC>
__global__ void k_mtp_gate_up_swiglu_tm(const float* __restrict__ x, const __nv_bfloat16* __restrict__ w_gu_interleaved,
                                        float* __restrict__ out, int N, int K) {
  __shared__ float xs[MC][256];
  float ag[MC], au[MC];
  #pragma unroll
  for (int m = 0; m < MC; ++m) { ag[m] = 0.0f; au[m] = 0.0f; }
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, j0 = blockIdx.x * 4 + warp;
  const bool valid = (j0 < N);
  const uint16_t* wb = reinterpret_cast<const uint16_t*>(w_gu_interleaved);
  const size_t woff_g = size_t(2 * j0) * size_t(K), woff_u = woff_g + size_t(K);
  const int total_v4 = MC * 64;
  for (int kbase = 0; kbase < K; kbase += 256) {
    for (int idx = tid; idx < total_v4; idx += 128) {
      const int m = idx >> 6, c4 = (idx & 63) << 2;
      *reinterpret_cast<float4*>(xs[m] + c4) = __ldg(reinterpret_cast<const float4*>(x + size_t(m) * size_t(K) + kbase + c4));
    }
    __syncthreads();
    if (valid) {
      const int kl = lane * 8;
      const uint4 qg = __ldg(reinterpret_cast<const uint4*>(wb + woff_g + kbase + kl));
      const uint4 qu = __ldg(reinterpret_cast<const uint4*>(wb + woff_u + kbase + kl));
      const float g0=ink2_bf16_lo(qg.x), g1=ink2_bf16_hi(qg.x), g2=ink2_bf16_lo(qg.y), g3=ink2_bf16_hi(qg.y);
      const float g4=ink2_bf16_lo(qg.z), g5=ink2_bf16_hi(qg.z), g6=ink2_bf16_lo(qg.w), g7=ink2_bf16_hi(qg.w);
      const float u0=ink2_bf16_lo(qu.x), u1=ink2_bf16_hi(qu.x), u2=ink2_bf16_lo(qu.y), u3=ink2_bf16_hi(qu.y);
      const float u4=ink2_bf16_lo(qu.z), u5=ink2_bf16_hi(qu.z), u6=ink2_bf16_lo(qu.w), u7=ink2_bf16_hi(qu.w);
      #pragma unroll
      for (int m = 0; m < MC; ++m) {
        const float4 x0 = *reinterpret_cast<const float4*>(xs[m] + kl);
        const float4 x1 = *reinterpret_cast<const float4*>(xs[m] + kl + 4);
        ag[m] += (x0.x*g0 + x0.y*g1 + x0.z*g2 + x0.w*g3) + (x1.x*g4 + x1.y*g5 + x1.z*g6 + x1.w*g7);
        au[m] += (x0.x*u0 + x0.y*u1 + x0.z*u2 + x0.w*u3) + (x1.x*u4 + x1.y*u5 + x1.z*u6 + x1.w*u7);
      }
    }
    __syncthreads();
  }
  if (!valid) return;
  #pragma unroll
  for (int m = 0; m < MC; ++m) {
    const float vg = warp_sum(ag[m]), vu = warp_sum(au[m]);
    if (lane == 0) out[size_t(m) * size_t(N) + size_t(j0)] = (vg / (1.0f + expf(-vg))) * vu;
  }
}

__global__ void k_mtp_res_add_bf16(const float* res, const float* upd, float* out, int n) {
  const int i4 = blockIdx.x * blockDim.x + threadIdx.x;
  const int n4 = n >> 2;
  if (i4 < n4) {
    const float4 r = reinterpret_cast<const float4*>(res)[i4];
    const float4 u = reinterpret_cast<const float4*>(upd)[i4];
    auto rbf = [](float v) { return __bfloat162float(__float2bfloat16_rn(v)); };
    reinterpret_cast<float4*>(out)[i4] = make_float4(rbf(r.x) + u.x, rbf(r.y) + u.y, rbf(r.z) + u.z, rbf(r.w) + u.w);
    return;
  }
  const int i = (n4 << 2) + (i4 - n4);
  if (i < n) out[i] = __bfloat162float(__float2bfloat16_rn(res[i])) + upd[i];
}

__global__ void k_mtp_rnn_prep(const float* state, const __nv_bfloat16* markov_w1, const int32_t* d_tok_id,
                                 const float* hidden, const float* rec_feat, float* rnn_in,
                                 int rank, int H, bool first_step) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int tot = 2 * rank + 2 * H;
  if (i >= tot) return;
  if (i < rank) {
    rnn_in[i] = first_step ? 0.0f : state[i];
  } else if (i < 2 * rank) {
    const int id = d_tok_id[0];
    const uint16_t u = __ldg(reinterpret_cast<const uint16_t*>(markov_w1) + size_t(id) * size_t(rank) + size_t(i - rank));
    rnn_in[i] = ink2_bf16_lo(uint32_t(u));
  } else if (i < 2 * rank + H) {
    rnn_in[i] = hidden[i - 2 * rank];
  } else {
    rnn_in[i] = rec_feat[i - (2 * rank + H)];
  }
}

__global__ void k_mtp_rnn_update(const float* gates, float* state, float* latent, int rank, bool first_step) {
  const int c = threadIdx.x;
  if (c >= rank) return;
  const float prev_s = first_step ? 0.0f : state[c];
  const float k = 1.0f / (1.0f + expf(-gates[c]));
  const float u = tanhf(gates[rank + c]);
  const float l = tanhf(gates[2 * rank + c]);
  state[c] = k * prev_s + (1.0f - k) * u;
  latent[c] = l;
}

__global__ void k_linear_bf16_bias(const float* x, const __nv_bfloat16* w, const __nv_bfloat16* bias,
                                     float* y, int N, int K) {
  const int n = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31, k8 = K >> 3;
  if (n >= N) return;
  const uint4* w8 = reinterpret_cast<const uint4*>(w + size_t(n) * size_t(K));
  const float4* x4 = reinterpret_cast<const float4*>(x);
  float acc = 0.0f;
  for (int i = lane; i < k8; i += 32) {
    const uint4 wv = __ldg(w8 + i);
    const float4 a = __ldg(x4 + i * 2 + 0), b = __ldg(x4 + i * 2 + 1);
    acc += a.x * ink2_bf16_lo(wv.x) + a.y * ink2_bf16_hi(wv.x) +
           a.z * ink2_bf16_lo(wv.y) + a.w * ink2_bf16_hi(wv.y) +
           b.x * ink2_bf16_lo(wv.z) + b.y * ink2_bf16_hi(wv.z) +
           b.z * ink2_bf16_lo(wv.w) + b.w * ink2_bf16_hi(wv.w);
  }
  acc = warp_sum(acc);
  if (lane == 0) y[n] = acc + __bfloat162float(bias[n]);
}

__global__ void k_mtp_fold_add_bf16(const float* x, const __nv_bfloat16* fold_w, const float* fold_b,
                                      float* y, int V, int R, float softcap) {
  __shared__ float sh_x[256];
  for (int k = threadIdx.x; k < R; k += blockDim.x) sh_x[k] = x[k];
  __syncthreads();
  const int v = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31, r8 = R >> 3;
  if (v >= V) return;
  const uint4* w8 = reinterpret_cast<const uint4*>(fold_w + size_t(v) * size_t(R));
  const float4* x4 = reinterpret_cast<const float4*>(sh_x);
  float acc = 0.0f;
  for (int i = lane; i < r8; i += 32) {
    const uint4 wv = __ldg(w8 + i);
    const float4 a = x4[i * 2 + 0], b = x4[i * 2 + 1];
    acc += a.x * ink2_bf16_lo(wv.x) + a.y * ink2_bf16_hi(wv.x) +
           a.z * ink2_bf16_lo(wv.y) + a.w * ink2_bf16_hi(wv.y) +
           b.x * ink2_bf16_lo(wv.z) + b.y * ink2_bf16_hi(wv.z) +
           b.z * ink2_bf16_lo(wv.w) + b.w * ink2_bf16_hi(wv.w);
  }
  acc = warp_sum(acc);
  if (lane == 0) {
    float val = y[v] + acc + fold_b[v];
    if (softcap > 0.0f) val = softcap * tanhf(val / softcap);
    y[v] = val;
  }
}

__global__ void k_mtp_fold_add_q8(const float* x, const int8_t* fold_q, const __half* fold_s, const float* fold_b,
                                    float* y, int V, int R, float softcap) {
  __shared__ float sh_x[256];
  for (int k = threadIdx.x; k < R; k += blockDim.x) sh_x[k] = x[k];
  __syncthreads();
  const int sg = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int v = (blockIdx.x * 4 + sg) * 4 + (lane >> 3), blk = lane & 7;
  float acc = 0.0f;
  if (v < V) {
    const size_t woff = size_t(v) * size_t(R) + size_t(blk * 32);
    const uint4 q0 = __ldg(reinterpret_cast<const uint4*>(fold_q + woff + 0));
    const uint4 q1 = __ldg(reinterpret_cast<const uint4*>(fold_q + woff + 16));
    const float sc = __half2float(__ldg(fold_s + size_t(v) * size_t(R >> 5) + size_t(blk)));
    const float4* x4 = reinterpret_cast<const float4*>(sh_x + blk * 32);
    auto d4 = [](uint32_t u, float4 f) {
      return float(int8_t(u & 0xff)) * f.x + float(int8_t((u >> 8) & 0xff)) * f.y +
             float(int8_t((u >> 16) & 0xff)) * f.z + float(int8_t((u >> 24) & 0xff)) * f.w;
    };
    acc = (d4(q0.x, x4[0]) + d4(q0.y, x4[1]) + d4(q0.z, x4[2]) + d4(q0.w, x4[3]) +
           d4(q1.x, x4[4]) + d4(q1.y, x4[5]) + d4(q1.z, x4[6]) + d4(q1.w, x4[7])) * sc;
  }
  acc += __shfl_xor_sync(0xffffffffu, acc, 1);
  acc += __shfl_xor_sync(0xffffffffu, acc, 2);
  acc += __shfl_xor_sync(0xffffffffu, acc, 4);
  if (blk == 0 && v < V) {
    float val = y[v] + acc + fold_b[v];
    if (softcap > 0.0f) val = softcap * tanhf(val / softcap);
    y[v] = val;
  }
}

template <int BM, bool IS_MXFP8>
static void dispatch_moe_tc(const float* x, const uint32_t* eid, const float* ew,
                            const uint8_t* w13, const uint8_t* w13_sc, const float* w13_outer,
                            const uint8_t* w2, const uint8_t* w2_sc, const float* w2_outer,
                            float* act_scratch, float* pair_out, float* out, int T, int H, int I, int K_top,
                            const MoeGroupBufs* gbuf, int n_experts, cudaStream_t s) {
  const int P = T * K_top;
  const int max_m = n_experts + P / BM;
  k_moe_group_build<BM><<<1, 256, 0, s>>>(eid, P, n_experts, gbuf->pair_idx, gbuf->tile_exp, gbuf->tile_m0,
                                          gbuf->tile_cnt, gbuf->num_tiles);
  k_moe_group_w13_tc<BM, IS_MXFP8><<<dim3(max_m, I / 64, 1), 256, 0, s>>>(
      x, w13_outer, w13, w13_sc, gbuf->pair_idx, gbuf->tile_exp, gbuf->tile_m0, gbuf->tile_cnt, gbuf->num_tiles,
      act_scratch, H, I, K_top);
  k_moe_group_w2_tc<BM, IS_MXFP8><<<dim3(max_m, H / 128, 1), 256, 0, s>>>(
      act_scratch, ew, w2_outer, w2, w2_sc, gbuf->pair_idx, gbuf->tile_exp, gbuf->tile_m0, gbuf->tile_cnt,
      gbuf->num_tiles, pair_out, H, I);
  k_moe_reduce8<<<dim3(((H >> 2) + 63) / 64, T, 1), 64, 0, s>>>(
      reinterpret_cast<const float4*>(pair_out), reinterpret_cast<float4*>(out), H, K_top);
}

// ---- 13. Tree verification: short convolutions over tree rows (lag sources from the ancestors, staged inputs),
// QKVR prep and attention with tree depths and ancestor masks, and the key/value commit of all visits ----
__global__ void k_sconv_static_tree(
    const float* __restrict__ x, const void* __restrict__ w, bool w_f32, const float* __restrict__ hist,
    float* __restrict__ out, float* __restrict__ stage_raw, int stage_stride, int stage_ch_off,
    const int8_t* __restrict__ p1, const int8_t* __restrict__ p2, const int8_t* __restrict__ p3,
    int M, int C, float scale, const float* __restrict__ res_add) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  float w0, w1, w2, w3;
  if (w_f32) {
    const float4 wf = *reinterpret_cast<const float4*>(static_cast<const float*>(w) + size_t(c) * 4);
    w0 = wf.x; w1 = wf.y; w2 = wf.z; w3 = wf.w;
  } else {
    const __nv_bfloat16* wb = static_cast<const __nv_bfloat16*>(w) + size_t(c) * 4;
    w0 = __bfloat162float(wb[0]); w1 = __bfloat162float(wb[1]);
    w2 = __bfloat162float(wb[2]); w3 = __bfloat162float(wb[3]);
  }
  const float h0 = hist[0 * size_t(C) + c];
  const float h1 = hist[1 * size_t(C) + c];
  const float h2 = hist[2 * size_t(C) + c];
  float xv[12];
  for (int u = 0; u < M; ++u) {
    const float xt = x[size_t(u) * size_t(C) + size_t(c)];
    xv[u] = xt;
    stage_raw[size_t(u) * size_t(stage_stride) + size_t(stage_ch_off) + size_t(c)] = xt;
  }
  for (int u = 0; u < M; ++u) {
    const int a1 = p1[u], a2 = p2[u], a3 = p3[u];
    const float v1 = (a1 >= 0) ? xv[a1] : h2;
    const float v2 = (a2 >= 0) ? xv[a2] : ((a1 >= 0) ? h2 : h1);
    const float v3 = (a3 >= 0) ? xv[a3] : ((a2 >= 0) ? h2 : ((a1 >= 0) ? h1 : h0));
    const float xt = xv[u];
    const float y = ((w0 * v3 + w1 * v2 + w2 * v1 + w3 * xt) + xt) * scale;
    const size_t idx = size_t(u) * size_t(C) + size_t(c);
    out[idx] = res_add ? (res_add[idx] + y) : y;
  }
}

__global__ void k_moe_reduce8_sconv_static_tree(
    const float* __restrict__ pair_out, const void* __restrict__ w, bool w_f32, const float* __restrict__ hist,
    float* __restrict__ out, float* __restrict__ stage_raw, int stage_stride, int stage_ch_off,
    const int8_t* __restrict__ p1, const int8_t* __restrict__ p2, const int8_t* __restrict__ p3,
    int M, int C, int K_top, float scale, const float* __restrict__ res_add) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  float w0, w1, w2, w3;
  if (w_f32) {
    const float4 wf = *reinterpret_cast<const float4*>(static_cast<const float*>(w) + size_t(c) * 4);
    w0 = wf.x; w1 = wf.y; w2 = wf.z; w3 = wf.w;
  } else {
    const __nv_bfloat16* wb = static_cast<const __nv_bfloat16*>(w) + size_t(c) * 4;
    w0 = __bfloat162float(wb[0]); w1 = __bfloat162float(wb[1]);
    w2 = __bfloat162float(wb[2]); w3 = __bfloat162float(wb[3]);
  }
  const float h0 = hist[0 * size_t(C) + c];
  const float h1 = hist[1 * size_t(C) + c];
  const float h2 = hist[2 * size_t(C) + c];
  float xv[12];
  for (int u = 0; u < M; ++u) {
    float xt = 0.0f;
    const size_t pbase = size_t(u) * size_t(K_top) * size_t(C) + size_t(c);
    for (int k = 0; k < K_top; ++k) xt += pair_out[pbase + size_t(k) * size_t(C)];
    xv[u] = xt;
    stage_raw[size_t(u) * size_t(stage_stride) + size_t(stage_ch_off) + size_t(c)] = xt;
  }
  for (int u = 0; u < M; ++u) {
    const int a1 = p1[u], a2 = p2[u], a3 = p3[u];
    const float v1 = (a1 >= 0) ? xv[a1] : h2;
    const float v2 = (a2 >= 0) ? xv[a2] : ((a1 >= 0) ? h2 : h1);
    const float v3 = (a3 >= 0) ? xv[a3] : ((a2 >= 0) ? h2 : ((a1 >= 0) ? h1 : h0));
    const float xt = xv[u];
    const float y = ((w0 * v3 + w1 * v2 + w2 * v1 + w3 * xt) + xt) * scale;
    const size_t idx = size_t(u) * size_t(C) + size_t(c);
    out[idx] = res_add ? (res_add[idx] + y) : y;
  }
}

__global__ void k_sconv_static_kv_tree(
    float* __restrict__ xk, const void* __restrict__ wk, bool wk_f32, const float* __restrict__ hk,
    float* __restrict__ xv, const void* __restrict__ wv, bool wv_f32, const float* __restrict__ hv,
    float* __restrict__ stage_raw, int stage_stride,
    const int8_t* __restrict__ p1, const int8_t* __restrict__ p2, const int8_t* __restrict__ p3,
    int M, int C, float scale) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  const bool is_v = (blockIdx.y != 0);
  float* x = is_v ? xv : xk;
  const void* w = is_v ? wv : wk;
  const bool w_f32 = is_v ? wv_f32 : wk_f32;
  const float* hist = is_v ? hv : hk;
  float* out = x;
  const int ch_off = is_v ? C : 0;

  float w0, w1, w2, w3;
  if (w_f32) {
    const float4 wf = *reinterpret_cast<const float4*>(static_cast<const float*>(w) + size_t(c) * 4);
    w0 = wf.x; w1 = wf.y; w2 = wf.z; w3 = wf.w;
  } else {
    const __nv_bfloat16* wb = static_cast<const __nv_bfloat16*>(w) + size_t(c) * 4;
    w0 = __bfloat162float(wb[0]); w1 = __bfloat162float(wb[1]);
    w2 = __bfloat162float(wb[2]); w3 = __bfloat162float(wb[3]);
  }
  const float h0 = hist[0 * size_t(C) + c];
  const float h1 = hist[1 * size_t(C) + c];
  const float h2 = hist[2 * size_t(C) + c];
  float xarr[12];
  for (int u = 0; u < M; ++u) {
    const float xt = x[size_t(u) * size_t(C) + size_t(c)];
    xarr[u] = xt;
    stage_raw[size_t(u) * size_t(stage_stride) + size_t(ch_off) + size_t(c)] = xt;
  }
  for (int u = 0; u < M; ++u) {
    const int a1 = p1[u], a2 = p2[u], a3 = p3[u];
    const float v1 = (a1 >= 0) ? xarr[a1] : h2;
    const float v2 = (a2 >= 0) ? xarr[a2] : ((a1 >= 0) ? h2 : h1);
    const float v3 = (a3 >= 0) ? xarr[a3] : ((a2 >= 0) ? h2 : ((a1 >= 0) ? h1 : h0));
    const float xt = xarr[u];
    out[size_t(u) * size_t(C) + size_t(c)] = ((w0 * v3 + w1 * v2 + w2 * v1 + w3 * xt) + xt) * scale;
  }
}

__global__ void k_sconv_dynamic_tree(
    const float* __restrict__ x, const float* __restrict__ dyn, const void* __restrict__ static_w, bool sw_f32,
    const float* __restrict__ hist, float* __restrict__ out, float* __restrict__ stage_raw, int stage_stride,
    int stage_ch_off, const int8_t* __restrict__ p1, const int8_t* __restrict__ p2, const int8_t* __restrict__ p3,
    int M, int C, int n_heads) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  const int head_dim = C / n_heads, h = c / head_dim;
  float sw[4];
  for (int lag = 0; lag < 4; ++lag) {
    const size_t idx = size_t(lag) * size_t(C) + size_t(c);
    sw[lag] = sw_f32 ? static_cast<const float*>(static_w)[idx]
                     : __bfloat162float(static_cast<const __nv_bfloat16*>(static_w)[idx]);
  }
  const float h0 = hist[0 * size_t(C) + c];
  const float h1 = hist[1 * size_t(C) + c];
  const float h2 = hist[2 * size_t(C) + c];
  float xv[12];
  for (int u = 0; u < M; ++u) {
    const float xt = x[size_t(u) * size_t(C) + size_t(c)];
    xv[u] = xt;
    stage_raw[size_t(u) * size_t(stage_stride) + size_t(stage_ch_off) + size_t(c)] = xt;
  }
  for (int u = 0; u < M; ++u) {
    const int a1 = p1[u], a2 = p2[u], a3 = p3[u];
    const float v1 = (a1 >= 0) ? xv[a1] : h2;
    const float v2 = (a2 >= 0) ? xv[a2] : ((a1 >= 0) ? h2 : h1);
    const float v3 = (a3 >= 0) ? xv[a3] : ((a2 >= 0) ? h2 : ((a1 >= 0) ? h1 : h0));
    const float xt = xv[u];
    const float4 d = *reinterpret_cast<const float4*>(dyn + (size_t(u) * size_t(n_heads) + size_t(h)) * 4);
    const float conv = (sw[0] + d.x) * xt + (sw[1] + d.y) * v1 + (sw[2] + d.z) * v2 + (sw[3] + d.w) * v3;
    out[size_t(u) * size_t(C) + size_t(c)] = (conv + xt) * (1.0f / 3.0f);
  }
}

__global__ void k_qkvr_prep_tree(
    float* q, const float* k, const float* v, float* r, const void* q_scale, const void* r_scale, bool sc_f32,
    float* stage_k, float* stage_v, int Hq, int Hkv, int D, int d_rel, int pos0,
    const int32_t* d_pos_ptr, const uint8_t* d_depth, float qk_clip, float r_clip, float v_eps,
    float log_floor, float log_alpha, bool is_swa) {
  __shared__ float sh[32];
  const int kind_h = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
  const int pos = (d_pos_ptr ? *d_pos_ptr : pos0) + int(d_depth[t]);
  const float tau = is_swa ? 1.0f : (1.0f + log_alpha * logf(fmaxf(1.0f, float(pos + 1) / log_floor)));

  if (kind_h < Hq) {
    const int h = kind_h;
    const size_t off = (size_t(t) * size_t(Hq) + size_t(h)) * size_t(D) + size_t(tid);
    const size_t soff = size_t(h) * size_t(D) + size_t(tid);
    const float sc = sc_f32 ? static_cast<const float*>(q_scale)[soff]
                            : __bfloat162float(static_cast<const __nv_bfloat16*>(q_scale)[soff]);
    const float val = q[off] * sc;
    const float ss = block_sum(val * val, sh);
    q[off] = val * fminf(1.0f, qk_clip / (sqrtf(ss) + 1e-6f)) * tau;
    return;
  }
  int rem = kind_h - Hq;
  if (rem < Hkv) {
    const int h = rem;
    const size_t off = (size_t(t) * size_t(Hkv) + size_t(h)) * size_t(D) + size_t(tid);
    const float val = k[off];
    const float ss = block_sum(val * val, sh);
    stage_k[off] = val * fminf(1.0f, qk_clip / (sqrtf(ss) + 1e-6f));
    return;
  }
  rem -= Hkv;
  if (rem < Hkv) {
    const int h = rem;
    const size_t off = (size_t(t) * size_t(Hkv) + size_t(h)) * size_t(D) + size_t(tid);
    const float val = v[off];
    const float ss = block_sum(val * val, sh);
    stage_v[off] = val * rsqrtf(ss / float(D) + v_eps);
    return;
  }
  const int h = rem - Hkv;
  const size_t off = (size_t(t) * size_t(Hq) + size_t(h)) * size_t(d_rel) + size_t(tid);
  const size_t soff = size_t(h) * size_t(d_rel) + size_t(tid);
  float val = 0.0f;
  if (tid < d_rel) {
    const float sc = sc_f32 ? static_cast<const float*>(r_scale)[soff]
                            : __bfloat162float(static_cast<const __nv_bfloat16*>(r_scale)[soff]);
    val = r[off] * sc;
  }
  const float ss = block_sum(val * val, sh);
  if (tid < d_rel) r[off] = val * fminf(1.0f, r_clip / (sqrtf(ss) + 1e-6f)) * tau;
}

__global__ void __launch_bounds__(32) k_qkvr_prep_tree_rotg4(
    float* q, const float* k, const float* v, float* r, const void* q_scale, const void* r_scale, bool sc_f32,
    float* stage_k, float* stage_v, int Hq, int Hkv, int d_rel, int pos0,
    const int32_t* d_pos_ptr, const uint8_t* d_depth, float qk_clip, float r_clip, float v_eps,
    float log_floor, float log_alpha) {
  const int kind_h = blockIdx.x, t = blockIdx.y, lane = threadIdx.x;
  const int pos = (d_pos_ptr ? *d_pos_ptr : pos0) + int(d_depth[t]);
  const float tau = 1.0f + log_alpha * logf(fmaxf(1.0f, float(pos + 1) / log_floor));

  if (kind_h < Hq) {
    const int h = kind_h;
    const size_t off = (size_t(t) * size_t(Hq) + size_t(h)) * 128;
    const size_t soff = size_t(h) * 128;
    float vv[4];
    float ss = 0.0f;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
      const int d = g * 32 + lane;
      const float sc = sc_f32 ? static_cast<const float*>(q_scale)[soff + d]
                              : __bfloat162float(static_cast<const __nv_bfloat16*>(q_scale)[soff + d]);
      vv[g] = q[off + d] * sc;
      ss += vv[g] * vv[g];
    }
    ss = warp_sum(ss);
    const float mult = fminf(1.0f, qk_clip / (sqrtf(ss) + 1e-6f)) * tau;
    #pragma unroll
    for (int g = 0; g < 4; ++g) vv[g] *= mult;
    rotg4_rht128_fwd_strided(vv);
    #pragma unroll
    for (int g = 0; g < 4; ++g) q[off + g * 32 + lane] = vv[g];
    return;
  }
  int rem = kind_h - Hq;
  if (rem < Hkv) {
    const int h = rem;
    const size_t off = (size_t(t) * size_t(Hkv) + size_t(h)) * 128;
    float vv[4];
    float ss = 0.0f;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
      vv[g] = k[off + g * 32 + lane];
      ss += vv[g] * vv[g];
    }
    ss = warp_sum(ss);
    const float mult = fminf(1.0f, qk_clip / (sqrtf(ss) + 1e-6f));
    #pragma unroll
    for (int g = 0; g < 4; ++g) vv[g] *= mult;
    rotg4_rht128_fwd_strided(vv);
    #pragma unroll
    for (int g = 0; g < 4; ++g) stage_k[off + g * 32 + lane] = vv[g];
    return;
  }
  rem -= Hkv;
  if (rem < Hkv) {
    const int h = rem;
    const size_t off = (size_t(t) * size_t(Hkv) + size_t(h)) * 128;
    float vv[4];
    float ss = 0.0f;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
      vv[g] = v[off + g * 32 + lane];
      ss += vv[g] * vv[g];
    }
    ss = warp_sum(ss);
    const float inv = rsqrtf(ss * (1.0f / 128.0f) + v_eps);
    #pragma unroll
    for (int g = 0; g < 4; ++g) vv[g] *= inv;
    rotg4_rht128_fwd_strided(vv);
    #pragma unroll
    for (int g = 0; g < 4; ++g) stage_v[off + g * 32 + lane] = vv[g];
    return;
  }
  const int h = rem - Hkv;
  const size_t off = (size_t(t) * size_t(Hq) + size_t(h)) * size_t(d_rel);
  const size_t soff = size_t(h) * size_t(d_rel);
  float val = 0.0f;
  if (lane < d_rel) {
    const float sc = sc_f32 ? static_cast<const float*>(r_scale)[soff + lane]
                            : __bfloat162float(static_cast<const __nv_bfloat16*>(r_scale)[soff + lane]);
    val = r[off + lane] * sc;
  }
  const float ss = warp_sum(val * val);
  if (lane < d_rel) r[off + lane] = val * fminf(1.0f, r_clip / (sqrtf(ss) + 1e-6f)) * tau;
}

template <int TILE, bool KV_BF16>
__global__ void k_attn_tree_tm(
    const float* __restrict__ q, const void* __restrict__ kc, const void* __restrict__ vc,
    const float* __restrict__ stage_k, const float* __restrict__ stage_v, const float* __restrict__ rb,
    float* __restrict__ pm, float* __restrict__ pl, float* __restrict__ po,
    int M, int pos0, const int32_t* __restrict__ d_pos_ptr,
    const uint8_t* __restrict__ d_depth, const uint32_t* __restrict__ d_anc_mask,
    int kv_cap, int Hq, int Hkv, int D, int rel_extent, bool is_swa, int swa, int nchunks, float scale) {
  __shared__ float tgm[4], tgl[4], tgo[4][128];
  const int h = blockIdx.x, cid = blockIdx.y, q_base = blockIdx.z * TILE;
  const int nt = min(TILE, M - q_base);
  if (nt <= 0) return;
  const int sg = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int cur_pos = d_pos_ptr ? *d_pos_ptr : pos0;
  const int k_min = (is_swa && cur_pos + 1 > swa) ? (cur_pos + 1 - swa) : 0;
  const int k_max = cur_pos;
  const int lk = max(0, k_max - k_min);
  int eff_chunk = max(32, (lk + nchunks - 1) / nchunks);
  eff_chunk = (eff_chunk + 3) / 4 * 4;
  const int c0 = k_min + cid * eff_chunk;
  const int c1 = min(k_max, c0 + eff_chunk);
  if (cid > 0 && c0 >= c1) {
    if (sg == 0 && lane == 0) {
      for (int t = 0; t < nt; ++t) {
        const size_t idx = (size_t(q_base + t) * size_t(Hq) + size_t(h)) * size_t(nchunks) + size_t(cid);
        pm[idx] = -INFINITY;
        pl[idx] = 0.0f;
      }
    }
    return;
  }

  const int hkv = h / (Hq / Hkv);
  const int d0 = lane * 4;
  float4 qv[TILE], ow[TILE];
  float mw[TILE], lw[TILE];
  int q_depth[TILE];
  uint32_t q_mask[TILE];
  for (int t = 0; t < TILE; ++t) {
    if (t < nt) {
      qv[t] = *reinterpret_cast<const float4*>(q + (size_t(q_base + t) * size_t(Hq) + size_t(h)) * size_t(D) + size_t(d0));
      q_depth[t] = int(d_depth[q_base + t]);
      q_mask[t] = d_anc_mask[q_base + t];
    } else {
      qv[t] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      q_depth[t] = 0;
      q_mask[t] = 0u;
    }
    mw[t] = -INFINITY;
    lw[t] = 0.0f;
    ow[t] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  }

  for (int kp = c0 + sg; kp < c1; kp += 4) {
    const int slot = is_swa ? (kp % kv_cap) : kp;
    const size_t koff = (size_t(slot) * size_t(Hkv) + size_t(hkv)) * size_t(D) + size_t(d0);
    const float4 kv = kv_load4<KV_BF16>(kc, koff);
    const float4 vv = kv_load4<KV_BF16>(vc, koff);
    for (int t = 0; t < nt; ++t) {
      const int qpos = cur_pos + q_depth[t];
      const int t_min = (is_swa && qpos + 1 > swa) ? (qpos + 1 - swa) : 0;
      if (kp < t_min) continue;
      float sc = warp_sum(qv[t].x * kv.x + qv[t].y * kv.y + qv[t].z * kv.z + qv[t].w * kv.w) * scale;
      const int dist = qpos - kp;
      if (dist < rel_extent) sc += rb[(size_t(q_base + t) * size_t(Hq) + size_t(h)) * size_t(rel_extent) + size_t(dist)];
      if (lw[t] == 0.0f) {
        mw[t] = sc; lw[t] = 1.0f; ow[t] = vv;
      } else {
        const float nm = fmaxf(mw[t], sc);
        const float e1 = expf(mw[t] - nm), e2 = expf(sc - nm);
        ow[t] = make_float4(ow[t].x * e1 + vv.x * e2, ow[t].y * e1 + vv.y * e2,
                            ow[t].z * e1 + vv.z * e2, ow[t].w * e1 + vv.w * e2);
        lw[t] = lw[t] * e1 + e2;
        mw[t] = nm;
      }
    }
  }

  if (cid == 0) {
    for (int a = sg; a < M; a += 4) {
      const size_t skoff = (size_t(a) * size_t(Hkv) + size_t(hkv)) * size_t(D) + size_t(d0);
      const float4 kv = *reinterpret_cast<const float4*>(stage_k + skoff);
      const float4 vv = *reinterpret_cast<const float4*>(stage_v + skoff);
      const int adepth = int(d_depth[a]);
      for (int t = 0; t < nt; ++t) {
        if (!((q_mask[t] >> a) & 1u)) continue;
        const int dist = q_depth[t] - adepth;
        if (dist < 0 || (is_swa && dist >= swa)) continue;
        float sc = warp_sum(qv[t].x * kv.x + qv[t].y * kv.y + qv[t].z * kv.z + qv[t].w * kv.w) * scale;
        if (dist < rel_extent) sc += rb[(size_t(q_base + t) * size_t(Hq) + size_t(h)) * size_t(rel_extent) + size_t(dist)];
        if (lw[t] == 0.0f) {
          mw[t] = sc; lw[t] = 1.0f; ow[t] = vv;
        } else {
          const float nm = fmaxf(mw[t], sc);
          const float e1 = expf(mw[t] - nm), e2 = expf(sc - nm);
          ow[t] = make_float4(ow[t].x * e1 + vv.x * e2, ow[t].y * e1 + vv.y * e2,
                              ow[t].z * e1 + vv.z * e2, ow[t].w * e1 + vv.w * e2);
          lw[t] = lw[t] * e1 + e2;
          mw[t] = nm;
        }
      }
    }
  }

  for (int t = 0; t < nt; ++t) {
    if (lane == 0) { tgm[sg] = mw[t]; tgl[sg] = lw[t]; }
    *reinterpret_cast<float4*>(&tgo[sg][d0]) = ow[t];
    __syncthreads();
    if (sg == 0) {
      float mm = -INFINITY, ll = 0.0f;
      float4 oo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      for (int s = 0; s < 4; ++s) {
        const float l2 = tgl[s];
        if (l2 == 0.0f) continue;
        const float m2 = tgm[s];
        const float4 o2 = *reinterpret_cast<const float4*>(&tgo[s][d0]);
        if (ll == 0.0f) { mm = m2; ll = l2; oo = o2; }
        else {
          const float nm = fmaxf(mm, m2);
          const float e1 = expf(mm - nm), e2 = expf(m2 - nm);
          oo = make_float4(oo.x * e1 + o2.x * e2, oo.y * e1 + o2.y * e2,
                           oo.z * e1 + o2.z * e2, oo.w * e1 + o2.w * e2);
          ll = ll * e1 + l2 * e2;
          mm = nm;
        }
      }
      const size_t out_idx = (size_t(q_base + t) * size_t(Hq) + size_t(h)) * size_t(nchunks) + size_t(cid);
      if (lane == 0) { pm[out_idx] = mm; pl[out_idx] = ll; }
      *reinterpret_cast<float4*>(po + out_idx * size_t(D) + size_t(d0)) = oo;
    }
    __syncthreads();
  }
}

template <int TILE>
__global__ void __launch_bounds__(128) k_attn_tree_tm_rotg4(
    const float* __restrict__ q, Ink2RotG4Visit gv,
    const float* __restrict__ stage_k, const float* __restrict__ stage_v, const float* __restrict__ rb,
    float* __restrict__ pm, float* __restrict__ pl, float* __restrict__ po,
    int M, int pos0, const int32_t* __restrict__ d_pos_ptr,
    const uint8_t* __restrict__ d_depth, const uint32_t* __restrict__ d_anc_mask,
    int Hq, int Hkv, int rel_extent, int nchunks, float scale) {
  __shared__ float tgm[4], tgl[4], tgo[4][128];
  const int h = blockIdx.x, cid = blockIdx.y, q_base = blockIdx.z * TILE;
  const int nt = min(TILE, M - q_base);
  if (nt <= 0) return;
  const int sg = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int cur_pos = d_pos_ptr ? *d_pos_ptr : pos0;
  const int k_max = cur_pos;
  const int lk = max(0, k_max);
  int eff_chunk = max(32, (lk + nchunks - 1) / nchunks);
  eff_chunk = (eff_chunk + 3) / 4 * 4;
  const int c0 = cid * eff_chunk;
  const int c1 = min(k_max, c0 + eff_chunk);
  if (cid > 0 && c0 >= c1) {
    if (sg == 0 && lane == 0) {
      for (int t = 0; t < nt; ++t) {
        const size_t idx = (size_t(q_base + t) * size_t(Hq) + size_t(h)) * size_t(nchunks) + size_t(cid);
        pm[idx] = -INFINITY;
        pl[idx] = 0.0f;
      }
    }
    return;
  }

  const int hkv = h / (Hq / Hkv);
  const int d0 = lane * 4;
  float4 qv[TILE], ow[TILE];
  float mw[TILE], lw[TILE];
  int q_depth[TILE];
  uint32_t q_mask[TILE];
  int min_depth = 1000000, max_depth = 0;
  for (int t = 0; t < TILE; ++t) {
    if (t < nt) {
      qv[t] = *reinterpret_cast<const float4*>(q + (size_t(q_base + t) * size_t(Hq) + size_t(h)) * 128 + size_t(d0));
      q_depth[t] = int(d_depth[q_base + t]);
      q_mask[t] = d_anc_mask[q_base + t];
      min_depth = min(min_depth, q_depth[t]);
      max_depth = max(max_depth, q_depth[t]);
    } else {
      qv[t] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      q_depth[t] = 0;
      q_mask[t] = 0u;
    }
    mw[t] = -INFINITY;
    lw[t] = 0.0f;
    ow[t] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  }

  for (int kp = c0 + sg; kp < c1; kp += 4) {
    const int near_min = rotg4_near_slot(gv, kp, cur_pos + min_depth);
    const int near_max = rotg4_near_slot(gv, kp, cur_pos + max_depth);
    const bool straddle = (near_min != near_max);
    float4 kv_near_v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 vv_near_v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 kv_cold_v, vv_cold_v;
    if (!straddle) {
      kv_cold_v = rotg4_load4(gv, false, kp, near_max, Hkv, hkv, d0);
      vv_cold_v = rotg4_load4(gv, true, kp, near_max, Hkv, hkv, d0);
    } else {
      kv_near_v = rotg4_load4(gv, false, kp, near_min, Hkv, hkv, d0);
      vv_near_v = rotg4_load4(gv, true, kp, near_min, Hkv, hkv, d0);
      kv_cold_v = rotg4_load4(gv, false, kp, -1, Hkv, hkv, d0);
      vv_cold_v = rotg4_load4(gv, true, kp, -1, Hkv, hkv, d0);
    }
    for (int t = 0; t < nt; ++t) {
      const int qpos = cur_pos + q_depth[t];
      const bool use_near = straddle && (kp > qpos - gv.hot);
      const float4 kv = use_near ? kv_near_v : kv_cold_v;
      const float4 vv = use_near ? vv_near_v : vv_cold_v;
      float sc = warp_sum(qv[t].x * kv.x + qv[t].y * kv.y + qv[t].z * kv.z + qv[t].w * kv.w) * scale;
      const int dist = qpos - kp;
      if (dist < rel_extent) sc += rb[(size_t(q_base + t) * size_t(Hq) + size_t(h)) * size_t(rel_extent) + size_t(dist)];
      if (lw[t] == 0.0f) {
        mw[t] = sc; lw[t] = 1.0f; ow[t] = vv;
      } else {
        const float nm = fmaxf(mw[t], sc);
        const float e1 = expf(mw[t] - nm), e2 = expf(sc - nm);
        ow[t] = make_float4(ow[t].x * e1 + vv.x * e2, ow[t].y * e1 + vv.y * e2,
                            ow[t].z * e1 + vv.z * e2, ow[t].w * e1 + vv.w * e2);
        lw[t] = lw[t] * e1 + e2;
        mw[t] = nm;
      }
    }
  }

  if (cid == 0) {
    for (int a = sg; a < M; a += 4) {
      const size_t skoff = (size_t(a) * size_t(Hkv) + size_t(hkv)) * 128 + size_t(d0);
      const float4 kv = *reinterpret_cast<const float4*>(stage_k + skoff);
      const float4 vv = *reinterpret_cast<const float4*>(stage_v + skoff);
      const int adepth = int(d_depth[a]);
      for (int t = 0; t < nt; ++t) {
        if (!((q_mask[t] >> a) & 1u)) continue;
        const int dist = q_depth[t] - adepth;
        if (dist < 0) continue;
        float sc = warp_sum(qv[t].x * kv.x + qv[t].y * kv.y + qv[t].z * kv.z + qv[t].w * kv.w) * scale;
        if (dist < rel_extent) sc += rb[(size_t(q_base + t) * size_t(Hq) + size_t(h)) * size_t(rel_extent) + size_t(dist)];
        if (lw[t] == 0.0f) {
          mw[t] = sc; lw[t] = 1.0f; ow[t] = vv;
        } else {
          const float nm = fmaxf(mw[t], sc);
          const float e1 = expf(mw[t] - nm), e2 = expf(sc - nm);
          ow[t] = make_float4(ow[t].x * e1 + vv.x * e2, ow[t].y * e1 + vv.y * e2,
                              ow[t].z * e1 + vv.z * e2, ow[t].w * e1 + vv.w * e2);
          lw[t] = lw[t] * e1 + e2;
          mw[t] = nm;
        }
      }
    }
  }

  for (int t = 0; t < nt; ++t) {
    if (lane == 0) { tgm[sg] = mw[t]; tgl[sg] = lw[t]; }
    *reinterpret_cast<float4*>(&tgo[sg][d0]) = ow[t];
    __syncthreads();
    if (sg == 0) {
      float mm = -INFINITY, ll = 0.0f;
      float4 oo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      for (int s = 0; s < 4; ++s) {
        const float l2 = tgl[s];
        if (l2 == 0.0f) continue;
        const float m2 = tgm[s];
        const float4 o2 = *reinterpret_cast<const float4*>(&tgo[s][d0]);
        if (ll == 0.0f) { mm = m2; ll = l2; oo = o2; }
        else {
          const float nm = fmaxf(mm, m2);
          const float e1 = expf(mm - nm), e2 = expf(m2 - nm);
          oo = make_float4(oo.x * e1 + o2.x * e2, oo.y * e1 + o2.y * e2,
                           oo.z * e1 + o2.z * e2, oo.w * e1 + o2.w * e2);
          ll = ll * e1 + l2 * e2;
          mm = nm;
        }
      }
      const size_t out_idx = (size_t(q_base + t) * size_t(Hq) + size_t(h)) * size_t(nchunks) + size_t(cid);
      if (lane == 0) { pm[out_idx] = mm; pl[out_idx] = ll; }
      *reinterpret_cast<float4*>(po + out_idx * 128 + size_t(d0)) = oo;
    }
    __syncthreads();
  }
}

template <bool KV_BF16>
__global__ void __launch_bounds__(32) k_commit_kv_all48(
    void* const* __restrict__ d_kc_ptrs, void* const* __restrict__ d_vc_ptrs,
    const int32_t* __restrict__ d_kv_cap, const uint8_t* __restrict__ d_kv_is_swa,
    const Ink2RotG4Visit* __restrict__ d_rotg4_visits,
    const float* __restrict__ d_stage_k, const float* __restrict__ d_stage_v,
    const int32_t* __restrict__ d_path, int p0, int n_acc, int tree_cap, int Hkv, int D) {
  const int v = blockIdx.x, h = blockIdx.y, lane = threadIdx.x;
  const bool is_swa = (d_kv_is_swa[v] != 0);
  const int kv_dim = Hkv * D;
  if (!is_swa && d_rotg4_visits && d_rotg4_visits[v].k_pay && D == 128) {
    const Ink2RotG4Visit gv = d_rotg4_visits[v];
    for (int k = 0; k < n_acc; ++k) {
      const int node = d_path[k];
      const int p = p0 + k;
      const size_t sbase = (size_t(v) * size_t(tree_cap) + size_t(node)) * size_t(kv_dim) + size_t(h) * 128;
      float vk[4], vv[4];
      #pragma unroll
      for (int g = 0; g < 4; ++g) {
        vk[g] = d_stage_k[sbase + g * 32 + lane];
        vv[g] = d_stage_v[sbase + g * 32 + lane];
      }
      rotg4_store_head(gv, false, p, Hkv, h, vk);
      rotg4_store_head(gv, true, p, Hkv, h, vv);
    }
    return;
  }
  void* kc = d_kc_ptrs[v];
  void* vc = d_vc_ptrs[v];
  const int cap = d_kv_cap[v];
  for (int k = 0; k < n_acc; ++k) {
    const int node = d_path[k];
    const int p = p0 + k;
    const int slot = is_swa ? (p % cap) : p;
    const size_t sbase = (size_t(v) * size_t(tree_cap) + size_t(node)) * size_t(kv_dim) + size_t(h) * size_t(D);
    const size_t dbase = (size_t(slot) * size_t(Hkv) + size_t(h)) * size_t(D);
    for (int d = lane; d < D; d += 32) {
      kv_store1<KV_BF16>(kc, dbase + size_t(d), d_stage_k[sbase + size_t(d)]);
      kv_store1<KV_BF16>(vc, dbase + size_t(d), d_stage_v[sbase + size_t(d)]);
    }
  }
}

}  // namespace

void launch_embed_norm(const int32_t* tokens, int tok_off, const __nv_bfloat16* embed,
                       const __nv_bfloat16* norm_w, float* out, int T, int H, float eps, cudaStream_t s,
                       const __nv_bfloat16* vis_feats, const int32_t* vis_idx, int32_t img_tok_id) {
  k_embed_norm<<<T, (H == 2304) ? 192 : 128, 0, s>>>(tokens, tok_off, embed, norm_w, out, H, eps,
                                                      vis_feats, vis_idx, img_tok_id);
}

void launch_rmsnorm(const float* x, const void* w, bool w_f32, float* out, int T, int H, float eps, cudaStream_t s) {
  k_rmsnorm<<<T, (H == 2304) ? 192 : 128, 0, s>>>(x, w, w_f32, out, H, eps);
}

void launch_rmsnorm_x3(const float* x0, const float* x1, const float* x2,
                       const void* w0, const void* w1, const void* w2, bool w_f32,
                       float* out0, float* out1, float* out2, int T, int H, float eps, cudaStream_t s) {
  Ptrs3 xs{x0, x1, x2};
  VoidPtrs3 ws{w0, w1, w2};
  FltMutPtrs3 outs{out0, out1, out2};
  k_rmsnorm_x3<<<dim3(T, 3, 1), (H == 2304) ? 192 : 128, 0, s>>>(xs, ws, w_f32, outs, H, eps);
}

void launch_attn_res(const float* const* states, int M, uint32_t norm_mask, const void* queries, bool q_f32, int Q,
                     float* out, int T, int H, float eps, float scale, cudaStream_t s,
                     const void* post_norm_w, bool post_w_f32) {
  Ptrs6 p{};
  for (int m = 0; m < 6; ++m) p.p[m] = m < M ? states[m] : states[0];
  if (H == 2304 && (Q == 1 || !post_norm_w)) {
    k_attn_res_q1_h2304<<<dim3(T, Q, 1), 192, 0, s>>>(p, M, norm_mask, queries, q_f32, out, T, eps, scale,
                                                      post_norm_w, post_w_f32);
  } else {
    k_attn_res<<<T, (H == 2304) ? 192 : 128, 0, s>>>(p, M, norm_mask, queries, q_f32, Q, out, T, H, eps, scale,
                                                     post_norm_w, post_w_f32);
  }
}

void launch_msg_gate(cublasHandle_t cublas, const float* h, const float* m, const __nv_bfloat16* down_w,
                     const __nv_bfloat16* forget_w, const __nv_bfloat16* gain_w,
                     float* nhm_f32, __nv_bfloat16* nhm_bf16, float* g_f32, __nv_bfloat16* g_bf16,
                     float* df_f32, float* dg_f32, float* out, int T, int H, int R, float eps, cudaStream_t s) {
  if (T <= 32 || !cublas || !nhm_bf16 || !g_bf16 || !df_f32 || !dg_f32) {
    k_msg_prep<<<T, 128, 0, s>>>(h, m, nhm_f32, nullptr, H, eps);
    if (T >= 2 && T <= 12 && (H & 7) == 0) {
      switch (T) {
        case 2: k_msg_down_tm<2><<<R, 128, 0, s>>>(nhm_f32, down_w, g_f32, H, R); break;
        case 3: k_msg_down_tm<3><<<R, 128, 0, s>>>(nhm_f32, down_w, g_f32, H, R); break;
        case 4: k_msg_down_tm<4><<<R, 128, 0, s>>>(nhm_f32, down_w, g_f32, H, R); break;
        case 5: k_msg_down_tm<5><<<R, 128, 0, s>>>(nhm_f32, down_w, g_f32, H, R); break;
        case 6: k_msg_down_tm<6><<<R, 128, 0, s>>>(nhm_f32, down_w, g_f32, H, R); break;
        case 7: k_msg_down_tm<7><<<R, 128, 0, s>>>(nhm_f32, down_w, g_f32, H, R); break;
        case 8: k_msg_down_tm<8><<<R, 128, 0, s>>>(nhm_f32, down_w, g_f32, H, R); break;
        case 9: k_msg_down_tm<9><<<R, 128, 0, s>>>(nhm_f32, down_w, g_f32, H, R); break;
        case 10: k_msg_down_tm<10><<<R, 128, 0, s>>>(nhm_f32, down_w, g_f32, H, R); break;
        case 11: k_msg_down_tm<11><<<R, 128, 0, s>>>(nhm_f32, down_w, g_f32, H, R); break;
        case 12: k_msg_down_tm<12><<<R, 128, 0, s>>>(nhm_f32, down_w, g_f32, H, R); break;
      }
    } else {
      k_msg_down<<<R, 128, 0, s>>>(nhm_f32, down_w, g_f32, T, H, R);
    }
    const int up_bx = (R == 64) ? ((H + 15) / 16) : ((H + 3) / 4);
    k_msg_up_blend<<<dim3(up_bx, T, 1), 128, 0, s>>>(h, m, g_f32, forget_w, gain_w, out, H, R);
    return;
  }
  k_msg_prep<<<T, 256, 0, s>>>(h, m, nullptr, nhm_bf16, H, eps);
  cublasSetStream(cublas, s);
  const float alpha = 1.0f, beta = 0.0f;
  cublasStatus_t st = cublasGemmEx(
      cublas, CUBLAS_OP_T, CUBLAS_OP_N, R, T, 2 * H, &alpha, down_w, CUDA_R_16BF, 2 * H,
      nhm_bf16, CUDA_R_16BF, 2 * H, &beta, g_f32, CUDA_R_32F, R, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
  if (st != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cublasGemmEx failed in msg_gate down");
  const int n_g = T * R;
  k_f32_to_bf16<<<(n_g + 255) / 256, 256, 0, s>>>(g_f32, g_bf16, n_g);
  st = cublasGemmEx(
      cublas, CUBLAS_OP_T, CUBLAS_OP_N, H, T, R, &alpha, forget_w, CUDA_R_16BF, R,
      g_bf16, CUDA_R_16BF, R, &beta, df_f32, CUDA_R_32F, H, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
  if (st != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cublasGemmEx failed in msg_gate forget");
  st = cublasGemmEx(
      cublas, CUBLAS_OP_T, CUBLAS_OP_N, H, T, R, &alpha, gain_w, CUDA_R_16BF, R,
      g_bf16, CUDA_R_16BF, R, &beta, dg_f32, CUDA_R_32F, H, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
  if (st != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cublasGemmEx failed in msg_gate gain");
  const int n_out = T * H;
  k_msg_blend<<<((n_out + 3) / 4 + 255) / 256, 256, 0, s>>>(h, m, df_f32, dg_f32, out, n_out);
}

void launch_msg_gate_x3(const MsgGateItem* items, float* nhm3_f32, float* g3_f32,
                        int T, int H, int R, float eps, cudaStream_t s) {
  MsgItem3 it{};
  for (int i = 0; i < 3; ++i) {
    it.h[i] = items[i].h; it.m[i] = items[i].m;
    it.dw[i] = items[i].down_w; it.fw[i] = items[i].forget_w;
    it.gw[i] = items[i].gain_w; it.out[i] = items[i].out;
  }
  k_msg_prep_x3<<<dim3(T, 3, 1), 128, 0, s>>>(it, nhm3_f32, T, H, eps);
  if (T >= 2 && T <= 12 && (H & 7) == 0) {
    switch (T) {
      case 2: k_msg_down_x3_tm<2><<<dim3(R, 3, 1), 128, 0, s>>>(it, nhm3_f32, g3_f32, H, R); break;
      case 3: k_msg_down_x3_tm<3><<<dim3(R, 3, 1), 128, 0, s>>>(it, nhm3_f32, g3_f32, H, R); break;
      case 4: k_msg_down_x3_tm<4><<<dim3(R, 3, 1), 128, 0, s>>>(it, nhm3_f32, g3_f32, H, R); break;
      case 5: k_msg_down_x3_tm<5><<<dim3(R, 3, 1), 128, 0, s>>>(it, nhm3_f32, g3_f32, H, R); break;
      case 6: k_msg_down_x3_tm<6><<<dim3(R, 3, 1), 128, 0, s>>>(it, nhm3_f32, g3_f32, H, R); break;
      case 7: k_msg_down_x3_tm<7><<<dim3(R, 3, 1), 128, 0, s>>>(it, nhm3_f32, g3_f32, H, R); break;
      case 8: k_msg_down_x3_tm<8><<<dim3(R, 3, 1), 128, 0, s>>>(it, nhm3_f32, g3_f32, H, R); break;
      case 9: k_msg_down_x3_tm<9><<<dim3(R, 3, 1), 128, 0, s>>>(it, nhm3_f32, g3_f32, H, R); break;
      case 10: k_msg_down_x3_tm<10><<<dim3(R, 3, 1), 128, 0, s>>>(it, nhm3_f32, g3_f32, H, R); break;
      case 11: k_msg_down_x3_tm<11><<<dim3(R, 3, 1), 128, 0, s>>>(it, nhm3_f32, g3_f32, H, R); break;
      case 12: k_msg_down_x3_tm<12><<<dim3(R, 3, 1), 128, 0, s>>>(it, nhm3_f32, g3_f32, H, R); break;
    }
  } else {
    k_msg_down_x3<<<dim3(R, 3, 1), 128, 0, s>>>(it, nhm3_f32, g3_f32, T, H, R);
  }
  const int up_bx = (R == 64) ? ((H + 15) / 16) : ((H + 3) / 4);
  k_msg_up_blend_x3<<<dim3(up_bx, T, 3), 128, 0, s>>>(it, g3_f32, T, H, R);
}

void launch_linear(cublasHandle_t cublas, const float* x, const void* w, bool w_f32, __nv_bfloat16* x_bf16_scratch,
                   float* y, int M, int N, int K, bool add, cudaStream_t s) {
  if (M == 1 && !w_f32 && ((K & 7) == 0)) {
    const auto* wb = static_cast<const __nv_bfloat16*>(w);
    if (N <= 384) {
      k_bf16_mv_cta_row<<<N, 128, 0, s>>>(x, wb, y, N, K, add);
    } else if (N <= 4096) {
      k_bf16_mv_m1_1row_4w<<<N, 128, 0, s>>>(x, wb, y, N, K, add);
    } else {
      k_bf16_mv_m1_2row<<<(N + 7) / 8, 128, 0, s>>>(x, wb, y, N, K, add);
    }
    return;
  }
  if (M >= 2 && M <= 12 && N <= 256 && !w_f32 && ((K & 7) == 0)) {
    const auto* wb = static_cast<const __nv_bfloat16*>(w);
    switch (M) {
      case 2: k_router_mw_tm<2><<<N, 256, 0, s>>>(x, wb, y, N, K, add); break;
      case 3: k_router_mw_tm<3><<<N, 256, 0, s>>>(x, wb, y, N, K, add); break;
      case 4: k_router_mw_tm<4><<<N, 256, 0, s>>>(x, wb, y, N, K, add); break;
      case 5: k_router_mw_tm<5><<<N, 256, 0, s>>>(x, wb, y, N, K, add); break;
      case 6: k_router_mw_tm<6><<<N, 256, 0, s>>>(x, wb, y, N, K, add); break;
      case 7: k_router_mw_tm<7><<<N, 256, 0, s>>>(x, wb, y, N, K, add); break;
      case 8: k_router_mw_tm<8><<<N, 256, 0, s>>>(x, wb, y, N, K, add); break;
      case 9: k_router_mw_tm<9><<<N, 256, 0, s>>>(x, wb, y, N, K, add); break;
      case 10: k_router_mw_tm<10><<<N, 256, 0, s>>>(x, wb, y, N, K, add); break;
      case 11: k_router_mw_tm<11><<<N, 256, 0, s>>>(x, wb, y, N, K, add); break;
      case 12: k_router_mw_tm<12><<<N, 256, 0, s>>>(x, wb, y, N, K, add); break;
    }
    return;
  }
  if (M >= 2 && M <= 12 && !w_f32 && ((K & 7) == 0)) {
    const auto* wb = static_cast<const __nv_bfloat16*>(w);
    if (N >= 128 && (K & 255) == 0) {
      const int gxs = (N + 7) / 8;
      switch (M) {
        case 2: k_bf16_mv_smem<2><<<gxs, 128, 0, s>>>(x, wb, y, N, K, add); break;
        case 3: k_bf16_mv_smem<3><<<gxs, 128, 0, s>>>(x, wb, y, N, K, add); break;
        case 4: k_bf16_mv_smem<4><<<gxs, 128, 0, s>>>(x, wb, y, N, K, add); break;
        case 5: k_bf16_mv_smem<5><<<gxs, 128, 0, s>>>(x, wb, y, N, K, add); break;
        case 6: k_bf16_mv_smem<6><<<gxs, 128, 0, s>>>(x, wb, y, N, K, add); break;
        case 7: k_bf16_mv_smem<7><<<gxs, 128, 0, s>>>(x, wb, y, N, K, add); break;
        case 8: k_bf16_mv_smem<8><<<gxs, 128, 0, s>>>(x, wb, y, N, K, add); break;
        case 9: k_bf16_mv_smem<9><<<gxs, 128, 0, s>>>(x, wb, y, N, K, add); break;
        case 10: k_bf16_mv_smem<10><<<gxs, 128, 0, s>>>(x, wb, y, N, K, add); break;
        case 11: k_bf16_mv_smem<11><<<gxs, 128, 0, s>>>(x, wb, y, N, K, add); break;
        case 12: k_bf16_mv_smem<12><<<gxs, 128, 0, s>>>(x, wb, y, N, K, add); break;
      }
      return;
    }
    const int gx2 = (N + 7) / 8, gx1 = (N + 3) / 4;
    if (N >= 8192) {
      switch (M) {
        case 2: k_bf16_mv_ldg<2, 2, 4><<<gx2, 128, 0, s>>>(x, wb, y, N, K, add); break;
        case 3: k_bf16_mv_ldg<3, 2, 4><<<gx2, 128, 0, s>>>(x, wb, y, N, K, add); break;
        case 4: k_bf16_mv_ldg<4, 2, 4><<<gx2, 128, 0, s>>>(x, wb, y, N, K, add); break;
        case 5: k_bf16_mv_ldg<5, 1, 4><<<gx1, 128, 0, s>>>(x, wb, y, N, K, add); break;
        case 6: k_bf16_mv_ldg<6, 1, 4><<<gx1, 128, 0, s>>>(x, wb, y, N, K, add); break;
        case 7: k_bf16_mv_ldg<7, 1, 4><<<gx1, 128, 0, s>>>(x, wb, y, N, K, add); break;
        case 8: k_bf16_mv_ldg<8, 1, 4><<<gx1, 128, 0, s>>>(x, wb, y, N, K, add); break;
        case 9: k_bf16_mv_ldg<9, 1, 4><<<gx1, 128, 0, s>>>(x, wb, y, N, K, add); break;
        case 10: k_bf16_mv_ldg<10, 1, 4><<<gx1, 128, 0, s>>>(x, wb, y, N, K, add); break;
        case 11: k_bf16_mv_ldg<11, 1, 4><<<gx1, 128, 0, s>>>(x, wb, y, N, K, add); break;
        case 12: k_bf16_mv_ldg<12, 1, 4><<<gx1, 128, 0, s>>>(x, wb, y, N, K, add); break;
      }
    } else {
      switch (M) {
        case 2: k_bf16_mv_ldg<2, 2, 4><<<gx2, 128, 0, s>>>(x, wb, y, N, K, add); break;
        case 3: k_bf16_mv_ldg<3, 1, 4><<<gx1, 128, 0, s>>>(x, wb, y, N, K, add); break;
        case 4: k_bf16_mv_ldg<4, 1, 4><<<gx1, 128, 0, s>>>(x, wb, y, N, K, add); break;
        case 5: k_bf16_mv_ldg<5, 1, 4><<<gx1, 128, 0, s>>>(x, wb, y, N, K, add); break;
        case 6: k_bf16_mv_ldg<6, 1, 4><<<gx1, 128, 0, s>>>(x, wb, y, N, K, add); break;
        case 7: k_bf16_mv_ldg<7, 1, 4><<<gx1, 128, 0, s>>>(x, wb, y, N, K, add); break;
        case 8: k_bf16_mv_ldg<8, 1, 4><<<gx1, 128, 0, s>>>(x, wb, y, N, K, add); break;
        case 9: k_bf16_mv_ldg<9, 1, 4><<<gx1, 128, 0, s>>>(x, wb, y, N, K, add); break;
        case 10: k_bf16_mv_ldg<10, 1, 4><<<gx1, 128, 0, s>>>(x, wb, y, N, K, add); break;
        case 11: k_bf16_mv_ldg<11, 1, 4><<<gx1, 128, 0, s>>>(x, wb, y, N, K, add); break;
        case 12: k_bf16_mv_ldg<12, 1, 4><<<gx1, 128, 0, s>>>(x, wb, y, N, K, add); break;
      }
    }
    return;
  }
  const bool use_tc = !w_f32 && cublas && x_bf16_scratch && (M > 32);
  if (!use_tc) {
    for (int m0 = 0; m0 < M; m0 += 8) {
      const int mc = min(8, M - m0);
      k_bf16_mv<<<(N + 3) / 4, 128, 0, s>>>(x + size_t(m0) * size_t(K), w, w_f32,
                                             y + size_t(m0) * size_t(N), mc, N, K, add);
    }
    return;
  }
  const int n_elem = M * K;
  k_f32_to_bf16<<<(n_elem + 255) / 256, 256, 0, s>>>(x, x_bf16_scratch, n_elem);
  cublasSetStream(cublas, s);
  const float alpha = 1.0f, beta = add ? 1.0f : 0.0f;
  const cublasStatus_t st = cublasGemmEx(
      cublas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha, w, CUDA_R_16BF, K, x_bf16_scratch, CUDA_R_16BF, K,
      &beta, y, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
  if (st != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cublasGemmEx failed in ink2 launch_linear");
}

void launch_linear_unembed(cublasHandle_t cublas, const float* x, const void* w, bool w_f32,
                           __nv_bfloat16* x_bf16_scratch, float* y, int M, int N, int K,
                           float softcap, const uint8_t* suppress, cudaStream_t s) {
  if (M >= 2 && M <= 12 && !w_f32 && N >= 128 && (K & 255) == 0) {
    const auto* wb = static_cast<const __nv_bfloat16*>(w);
    const int gxs = (N + 7) / 8;
    switch (M) {
      case 2: k_bf16_mv_smem<2, true><<<gxs, 128, 0, s>>>(x, wb, y, N, K, false, softcap, suppress); break;
      case 3: k_bf16_mv_smem<3, true><<<gxs, 128, 0, s>>>(x, wb, y, N, K, false, softcap, suppress); break;
      case 4: k_bf16_mv_smem<4, true><<<gxs, 128, 0, s>>>(x, wb, y, N, K, false, softcap, suppress); break;
      case 5: k_bf16_mv_smem<5, true><<<gxs, 128, 0, s>>>(x, wb, y, N, K, false, softcap, suppress); break;
      case 6: k_bf16_mv_smem<6, true><<<gxs, 128, 0, s>>>(x, wb, y, N, K, false, softcap, suppress); break;
      case 7: k_bf16_mv_smem<7, true><<<gxs, 128, 0, s>>>(x, wb, y, N, K, false, softcap, suppress); break;
      case 8: k_bf16_mv_smem<8, true><<<gxs, 128, 0, s>>>(x, wb, y, N, K, false, softcap, suppress); break;
      case 9: k_bf16_mv_smem<9, true><<<gxs, 128, 0, s>>>(x, wb, y, N, K, false, softcap, suppress); break;
      case 10: k_bf16_mv_smem<10, true><<<gxs, 128, 0, s>>>(x, wb, y, N, K, false, softcap, suppress); break;
      case 11: k_bf16_mv_smem<11, true><<<gxs, 128, 0, s>>>(x, wb, y, N, K, false, softcap, suppress); break;
      case 12: k_bf16_mv_smem<12, true><<<gxs, 128, 0, s>>>(x, wb, y, N, K, false, softcap, suppress); break;
    }
    return;
  }
  launch_linear(cublas, x, w, w_f32, x_bf16_scratch, y, M, N, K, false, s);
  if (softcap > 0.0f) launch_softcap(y, M * N, softcap, s);
  if (suppress) launch_suppress_mask_rows(y, M, N, suppress, s);
}

void launch_linear_multi(cublasHandle_t cublas, const float* x, const __nv_bfloat16* w,
                         __nv_bfloat16* x_bf16_scratch, float* tmp_y,
                         const MultiLinearSeg* segs, int n_segs, int M, int K, cudaStream_t s) {
  SegSpec6 spec{};
  spec.n_segs = n_segs;
  int off = 0;
  float** d_arr[6] = {&spec.d0, &spec.d1, &spec.d2, &spec.d3, &spec.d4, &spec.d5};
  int* s_arr[6] = {&spec.s0, &spec.s1, &spec.s2, &spec.s3, &spec.s4, &spec.s5};
  int* r_arr[6] = {&spec.r0, &spec.r1, &spec.r2, &spec.r3, &spec.r4, &spec.r5};
  for (int i = 0; i < n_segs; ++i) {
    *d_arr[i] = segs[i].dst;
    *s_arr[i] = off;
    *r_arr[i] = segs[i].rows;
    off += segs[i].rows;
  }
  spec.total_rows = off;
  if (M == 1 && (K & 7) == 0) {
    k_bf16_mv_multi_m1_1row_4w<<<off, 128, 0, s>>>(x, w, spec, K);
    return;
  }
  if (M >= 2 && M <= 12 && ((K & 7) == 0)) {
    if (off >= 128 && (K & 255) == 0) {
      const int gxs = (off + 7) / 8;
      switch (M) {
        case 2: k_bf16_mv_smem_multi<2><<<gxs, 128, 0, s>>>(x, w, spec, K); break;
        case 3: k_bf16_mv_smem_multi<3><<<gxs, 128, 0, s>>>(x, w, spec, K); break;
        case 4: k_bf16_mv_smem_multi<4><<<gxs, 128, 0, s>>>(x, w, spec, K); break;
        case 5: k_bf16_mv_smem_multi<5><<<gxs, 128, 0, s>>>(x, w, spec, K); break;
        case 6: k_bf16_mv_smem_multi<6><<<gxs, 128, 0, s>>>(x, w, spec, K); break;
        case 7: k_bf16_mv_smem_multi<7><<<gxs, 128, 0, s>>>(x, w, spec, K); break;
        case 8: k_bf16_mv_smem_multi<8><<<gxs, 128, 0, s>>>(x, w, spec, K); break;
        case 9: k_bf16_mv_smem_multi<9><<<gxs, 128, 0, s>>>(x, w, spec, K); break;
        case 10: k_bf16_mv_smem_multi<10><<<gxs, 128, 0, s>>>(x, w, spec, K); break;
        case 11: k_bf16_mv_smem_multi<11><<<gxs, 128, 0, s>>>(x, w, spec, K); break;
        case 12: k_bf16_mv_smem_multi<12><<<gxs, 128, 0, s>>>(x, w, spec, K); break;
      }
      return;
    }
    const int gx2 = (off + 7) / 8, gx1 = (off + 3) / 4;
    switch (M) {
      case 2: k_bf16_mv_multi_ldg<2, 2, 4><<<gx2, 128, 0, s>>>(x, w, spec, K); break;
      case 3: k_bf16_mv_multi_ldg<3, 2, 4><<<gx2, 128, 0, s>>>(x, w, spec, K); break;
      case 4: k_bf16_mv_multi_ldg<4, 2, 4><<<gx2, 128, 0, s>>>(x, w, spec, K); break;
      case 5: k_bf16_mv_multi_ldg<5, 1, 4><<<gx1, 128, 0, s>>>(x, w, spec, K); break;
      case 6: k_bf16_mv_multi_ldg<6, 1, 4><<<gx1, 128, 0, s>>>(x, w, spec, K); break;
      case 7: k_bf16_mv_multi_ldg<7, 1, 4><<<gx1, 128, 0, s>>>(x, w, spec, K); break;
      case 8: k_bf16_mv_multi_ldg<8, 1, 4><<<gx1, 128, 0, s>>>(x, w, spec, K); break;
      case 9: k_bf16_mv_multi_ldg<9, 1, 4><<<gx1, 128, 0, s>>>(x, w, spec, K); break;
      case 10: k_bf16_mv_multi_ldg<10, 1, 4><<<gx1, 128, 0, s>>>(x, w, spec, K); break;
      case 11: k_bf16_mv_multi_ldg<11, 1, 4><<<gx1, 128, 0, s>>>(x, w, spec, K); break;
      case 12: k_bf16_mv_multi_ldg<12, 1, 4><<<gx1, 128, 0, s>>>(x, w, spec, K); break;
    }
    return;
  }
  const bool use_tc = cublas && x_bf16_scratch && tmp_y && (M > 32);
  if (!use_tc) {
    for (int m0 = 0; m0 < M; m0 += 8) {
      const int mc = min(8, M - m0);
      SegSpec6 sub = spec;
      if (n_segs > 0) sub.d0 += size_t(m0) * size_t(sub.r0);
      if (n_segs > 1) sub.d1 += size_t(m0) * size_t(sub.r1);
      if (n_segs > 2) sub.d2 += size_t(m0) * size_t(sub.r2);
      if (n_segs > 3) sub.d3 += size_t(m0) * size_t(sub.r3);
      if (n_segs > 4) sub.d4 += size_t(m0) * size_t(sub.r4);
      if (n_segs > 5) sub.d5 += size_t(m0) * size_t(sub.r5);
      k_bf16_mv_multi<<<(off + 3) / 4, 128, 0, s>>>(x + size_t(m0) * size_t(K), w, sub, mc, K);
    }
    return;
  }
  const int n_elem = M * K;
  k_f32_to_bf16<<<(n_elem + 255) / 256, 256, 0, s>>>(x, x_bf16_scratch, n_elem);
  cublasSetStream(cublas, s);
  const float alpha = 1.0f, beta = 0.0f;
  const cublasStatus_t st = cublasGemmEx(
      cublas, CUBLAS_OP_T, CUBLAS_OP_N, off, M, K, &alpha, w, CUDA_R_16BF, K,
      x_bf16_scratch, CUDA_R_16BF, K, &beta, tmp_y, CUDA_R_32F, off, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
  if (st != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cublasGemmEx failed in ink2 launch_linear_multi");
  const size_t total = ((off & 3) == 0) ? (size_t(M) * size_t(off >> 2)) : (size_t(M) * size_t(off));
  k_split_multi<<<int((total + 255) / 256), 256, 0, s>>>(tmp_y, spec, M);
}

void launch_quantize_q8_32(const __nv_bfloat16* w, int8_t* q, __half* sc, int N, int K, cudaStream_t s) {
  const int total_warps = N * (K >> 5), wpb = 8;
  k_quantize_q8_32<<<(total_warps + wpb - 1) / wpb, wpb * 32, 0, s>>>(w, q, sc, N, K);
}

void launch_linear_q8_32(const float* x, const int8_t* w_q, const __half* w_sc, float* y, int M, int N, int K,
                         cudaStream_t s) {
  const int gx2 = (N + 7) / 8, gx1 = (N + 3) / 4;
  if (M == 1 && N > 4096) {
    k_q8_32_mv_tm<1, 2><<<gx2, 128, 0, s>>>(x, w_q, w_sc, y, N, K);
    return;
  }
  for (int m0 = 0; m0 < M; m0 += 8) {
    const int mc = min(8, M - m0);
    const float* xm = x + size_t(m0) * size_t(K);
    float* ym = y + size_t(m0) * size_t(N);
    switch (mc) {
      case 1: k_q8_32_mv_tm<1, 1><<<gx1, 128, 0, s>>>(xm, w_q, w_sc, ym, N, K); break;
      case 2: k_q8_32_mv_tm<2, 2><<<gx2, 128, 0, s>>>(xm, w_q, w_sc, ym, N, K); break;
      case 3: k_q8_32_mv_tm<3, 2><<<gx2, 128, 0, s>>>(xm, w_q, w_sc, ym, N, K); break;
      case 4: k_q8_32_mv_tm<4, 2><<<gx2, 128, 0, s>>>(xm, w_q, w_sc, ym, N, K); break;
      case 5: k_q8_32_mv_tm<5, 1><<<gx1, 128, 0, s>>>(xm, w_q, w_sc, ym, N, K); break;
      case 6: k_q8_32_mv_tm<6, 1><<<gx1, 128, 0, s>>>(xm, w_q, w_sc, ym, N, K); break;
      case 7: k_q8_32_mv_tm<7, 1><<<gx1, 128, 0, s>>>(xm, w_q, w_sc, ym, N, K); break;
      case 8: k_q8_32_mv_tm<8, 1><<<gx1, 128, 0, s>>>(xm, w_q, w_sc, ym, N, K); break;
    }
  }
}

void launch_sconv_static(const float* x, const void* w, bool w_f32, float* hist, float* out,
                         int T, int C, float scale, cudaStream_t s, const float* res_add, float* pf_scratch,
                         bool save_snap, float* snap, int snap_stride) {
  if (T > 32 && !save_snap && (x != out || pf_scratch != nullptr)) {
    const float* x_ro = x;
    if (x == out) {
      cudaMemcpyAsync(pf_scratch, x, size_t(T) * size_t(C) * sizeof(float), cudaMemcpyDeviceToDevice, s);
      x_ro = pf_scratch;
    }
    k_sconv_static_pf<<<dim3((C + 63) / 64, (T + 63) / 64, 1), 64, 0, s>>>(x_ro, w, w_f32, hist, out, T, C, scale, res_add);
    cudaMemcpyAsync(hist, x_ro + size_t(T - 3) * size_t(C), 3 * size_t(C) * sizeof(float), cudaMemcpyDeviceToDevice, s);
    return;
  }
  k_sconv_static<<<(C + 63) / 64, 64, 0, s>>>(x, w, w_f32, hist, out, T, C, scale, res_add, save_snap, snap, snap_stride);
}

void launch_moe_reduce8_sconv_static(const float* pair_out, const void* w, bool w_f32, float* hist, float* out,
                                     int T, int C, int K_top, float scale, const float* res_add,
                                     bool save_snap, float* snap, int snap_stride, cudaStream_t s) {
  k_moe_reduce8_sconv_static<<<(C + 63) / 64, 64, 0, s>>>(
      pair_out, w, w_f32, hist, out, T, C, K_top, scale, res_add, save_snap, snap, snap_stride);
}

void launch_sconv_static_kv(const float* xk, const void* wk, bool wk_f32, float* hk,
                            const float* xv, const void* wv, bool wv_f32, float* hv,
                            int T, int C, float scale, cudaStream_t s, float* pf_scratch,
                            bool save_snap, float* snap_k, float* snap_v, int snap_stride) {
  if (T > 32 && !save_snap && pf_scratch != nullptr) {
    const size_t bytes = size_t(T) * size_t(C) * sizeof(float);
    float* xk_ro = pf_scratch;
    float* xv_ro = pf_scratch + size_t(T) * size_t(C);
    cudaMemcpyAsync(xk_ro, xk, bytes, cudaMemcpyDeviceToDevice, s);
    cudaMemcpyAsync(xv_ro, xv, bytes, cudaMemcpyDeviceToDevice, s);
    k_sconv_static_kv_pf<<<dim3((C + 63) / 64, (T + 63) / 64, 2), 64, 0, s>>>(
        xk_ro, wk, wk_f32, hk, const_cast<float*>(xk),
        xv_ro, wv, wv_f32, hv, const_cast<float*>(xv), T, C, scale);
    cudaMemcpyAsync(hk, xk_ro + size_t(T - 3) * size_t(C), 3 * size_t(C) * sizeof(float), cudaMemcpyDeviceToDevice, s);
    cudaMemcpyAsync(hv, xv_ro + size_t(T - 3) * size_t(C), 3 * size_t(C) * sizeof(float), cudaMemcpyDeviceToDevice, s);
    return;
  }
  k_sconv_static_kv<<<dim3((C + 63) / 64, 2, 1), 64, 0, s>>>(
      xk, wk, wk_f32, hk, xv, wv, wv_f32, hv, T, C, scale, save_snap, snap_k, snap_v, snap_stride);
}

void launch_sconv_dynamic(const float* x, const float* dyn, const void* static_w, bool sw_f32, float* hist,
                          float* out, int T, int C, int n_heads, cudaStream_t s, float* pf_scratch,
                          bool save_snap, float* snap, int snap_stride) {
  if (T > 32 && !save_snap && (x != out || pf_scratch != nullptr)) {
    const float* x_ro = x;
    if (x == out) {
      cudaMemcpyAsync(pf_scratch, x, size_t(T) * size_t(C) * sizeof(float), cudaMemcpyDeviceToDevice, s);
      x_ro = pf_scratch;
    }
    k_sconv_dynamic_pf<<<dim3((C + 63) / 64, (T + 63) / 64, 1), 64, 0, s>>>(x_ro, dyn, static_w, sw_f32, hist, out, T, C, n_heads);
    cudaMemcpyAsync(hist, x_ro + size_t(T - 3) * size_t(C), 3 * size_t(C) * sizeof(float), cudaMemcpyDeviceToDevice, s);
    return;
  }
  k_sconv_dynamic<<<(C + 63) / 64, 64, 0, s>>>(x, dyn, static_w, sw_f32, hist, out, T, C, n_heads, save_snap, snap, snap_stride);
}

void launch_qkvr_prep(float* q, const float* k, const float* v, float* r,
                      const void* q_scale, const void* r_scale, bool sc_f32,
                      void* kc, void* vc, int T, int Hq, int Hkv, int D, int d_rel,
                      int pos0, int kv_cap, bool is_swa, float qk_clip, float r_clip,
                      float v_eps, float log_floor, float log_alpha,
                      const int32_t* d_pos_ptr, bool kv_bf16, cudaStream_t s,
                      const Ink2RotG4Visit* rotg4) {
  dim3 grid(2 * Hq + 2 * Hkv, T, 1);
  if (!is_swa && rotg4 && rotg4->k_pay && D == 128) {
    k_qkvr_prep_rotg4<<<grid, 32, 0, s>>>(q, k, v, r, q_scale, r_scale, sc_f32, *rotg4, Hq, Hkv, d_rel,
                                          pos0, d_pos_ptr, qk_clip, r_clip, v_eps, log_floor, log_alpha);
    return;
  }
  if (kv_bf16) {
    k_qkvr_prep<true><<<grid, D, 0, s>>>(q, k, v, r, q_scale, r_scale, sc_f32, kc, vc, Hq, Hkv, D, d_rel,
                                         pos0, d_pos_ptr, kv_cap, is_swa, qk_clip, r_clip, v_eps, log_floor, log_alpha);
  } else {
    k_qkvr_prep<false><<<grid, D, 0, s>>>(q, k, v, r, q_scale, r_scale, sc_f32, kc, vc, Hq, Hkv, D, d_rel,
                                          pos0, d_pos_ptr, kv_cap, is_swa, qk_clip, r_clip, v_eps, log_floor, log_alpha);
  }
}

void launch_rel_bias(cublasHandle_t cublas, const float* r, const void* rel_proj, bool proj_f32,
                     __nv_bfloat16* r_bf16_scratch, float* rb, int T, int Hq, int d_rel, int extent, cudaStream_t s) {
  if (T > 32 && !proj_f32 && cublas && r_bf16_scratch) {
    const int n_elem = T * Hq * d_rel;
    k_f32_to_bf16<<<(n_elem + 255) / 256, 256, 0, s>>>(r, r_bf16_scratch, n_elem);
    cublasSetStream(cublas, s);
    const float alpha = 1.0f, beta = 0.0f;
    const cublasStatus_t st = cublasGemmEx(
        cublas, CUBLAS_OP_N, CUBLAS_OP_N, extent, T * Hq, d_rel, &alpha,
        rel_proj, CUDA_R_16BF, extent, r_bf16_scratch, CUDA_R_16BF, d_rel,
        &beta, rb, CUDA_R_32F, extent, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (st != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cublasGemmEx failed in ink2 launch_rel_bias");
    return;
  }
  dim3 grid((extent + 63) / 64, Hq, T);
  k_rel_bias<<<grid, 64, 0, s>>>(r, rel_proj, proj_f32, rb, Hq, d_rel, extent);
}

void launch_attn_decode(const float* q, const void* kc, const void* vc, const float* rb,
                        const float* sinks, const float* gate, float* part_m, float* part_l, float* part_o,
                        float* out, int pos, int kv_cap, int Hq, int Hkv, int D, int rel_extent,
                        bool is_swa, int swa, const int32_t* d_pos_ptr, bool kv_bf16, cudaStream_t s,
                        const Ink2RotG4Visit* rotg4) {
  int nchunks, chunk;
  if (d_pos_ptr) {
    nchunks = is_swa ? 12 : 24;
    chunk = 0;
  } else {
    const int lk = is_swa ? min(pos + 1, swa) : (pos + 1);
    chunk = max(32, (lk + 63) / 64);
    chunk = (chunk + 3) / 4 * 4;
    nchunks = max(1, (lk + chunk - 1) / chunk);
  }
  const float scale = 1.0f / std::sqrt(float(D));
  if (!is_swa && rotg4 && rotg4->k_pay && D == 128) {
    k_attn_decode_rotg4<<<dim3(Hq, nchunks, 1), 128, 0, s>>>(q, *rotg4, rb, part_m, part_l, part_o, pos, d_pos_ptr,
                                                             Hq, Hkv, rel_extent, chunk, nchunks, scale);
    k_attn_decode_reduce<true><<<Hq, 32, 0, s>>>(part_m, part_l, part_o, sinks, gate, out, D, nchunks);
    return;
  }
  if (kv_bf16) {
    k_attn_decode<true><<<dim3(Hq, nchunks, 1), 128, 0, s>>>(q, kc, vc, rb, part_m, part_l, part_o, pos, d_pos_ptr,
                                                             kv_cap, Hq, Hkv, D, rel_extent, is_swa, swa, chunk,
                                                             nchunks, scale);
  } else {
    k_attn_decode<false><<<dim3(Hq, nchunks, 1), 128, 0, s>>>(q, kc, vc, rb, part_m, part_l, part_o, pos, d_pos_ptr,
                                                              kv_cap, Hq, Hkv, D, rel_extent, is_swa, swa, chunk,
                                                              nchunks, scale);
  }
  k_attn_decode_reduce<false><<<Hq, 32, 0, s>>>(part_m, part_l, part_o, sinks, gate, out, D, nchunks);
}

void launch_attn_verify(const float* q, const void* kc, const void* vc, const float* rb,
                        const float* sinks, const float* gate, float* part_m, float* part_l, float* part_o,
                        float* out, int T, int pos0, int kv_cap, int Hq, int Hkv, int D, int rel_extent,
                        bool is_swa, int swa, const int32_t* d_pos_ptr, bool kv_bf16, cudaStream_t s,
                        const Ink2RotG4Visit* rotg4) {
  const int nchunks = is_swa ? 8 : 16;
  const float scale = 1.0f / std::sqrt(float(D));
  if (!is_swa && rotg4 && rotg4->k_pay && D == 128) {
    switch (T) {
      case 2: k_attn_verify_tm_rotg4<2><<<dim3(Hq, nchunks, 1), 128, 0, s>>>(q, *rotg4, rb, part_m, part_l, part_o, pos0, d_pos_ptr, Hq, Hkv, rel_extent, nchunks, scale); break;
      case 3: k_attn_verify_tm_rotg4<3><<<dim3(Hq, nchunks, 1), 128, 0, s>>>(q, *rotg4, rb, part_m, part_l, part_o, pos0, d_pos_ptr, Hq, Hkv, rel_extent, nchunks, scale); break;
      case 4: k_attn_verify_tm_rotg4<4><<<dim3(Hq, nchunks, 1), 128, 0, s>>>(q, *rotg4, rb, part_m, part_l, part_o, pos0, d_pos_ptr, Hq, Hkv, rel_extent, nchunks, scale); break;
      case 5: k_attn_verify_tm_rotg4<5><<<dim3(Hq, nchunks, 1), 128, 0, s>>>(q, *rotg4, rb, part_m, part_l, part_o, pos0, d_pos_ptr, Hq, Hkv, rel_extent, nchunks, scale); break;
      case 6: k_attn_verify_tm_rotg4<6><<<dim3(Hq, nchunks, 1), 128, 0, s>>>(q, *rotg4, rb, part_m, part_l, part_o, pos0, d_pos_ptr, Hq, Hkv, rel_extent, nchunks, scale); break;
      case 7: k_attn_verify_tm_rotg4<7><<<dim3(Hq, nchunks, 1), 128, 0, s>>>(q, *rotg4, rb, part_m, part_l, part_o, pos0, d_pos_ptr, Hq, Hkv, rel_extent, nchunks, scale); break;
      default: k_attn_verify_tm_rotg4<8><<<dim3(Hq, nchunks, 1), 128, 0, s>>>(q, *rotg4, rb, part_m, part_l, part_o, pos0, d_pos_ptr, Hq, Hkv, rel_extent, nchunks, scale); break;
    }
    k_attn_verify_reduce<true><<<dim3(Hq, T, 1), 32, 0, s>>>(part_m, part_l, part_o, sinks, gate, out, Hq, D, nchunks);
    return;
  }
  auto disp = [&](auto tag) {
    constexpr bool BF = decltype(tag)::value;
    switch (T) {
      case 2: k_attn_verify_tm<2, BF><<<dim3(Hq, nchunks, 1), 128, 0, s>>>(q, kc, vc, rb, part_m, part_l, part_o, pos0, d_pos_ptr, kv_cap, Hq, Hkv, D, rel_extent, is_swa, swa, nchunks, scale); break;
      case 3: k_attn_verify_tm<3, BF><<<dim3(Hq, nchunks, 1), 128, 0, s>>>(q, kc, vc, rb, part_m, part_l, part_o, pos0, d_pos_ptr, kv_cap, Hq, Hkv, D, rel_extent, is_swa, swa, nchunks, scale); break;
      case 4: k_attn_verify_tm<4, BF><<<dim3(Hq, nchunks, 1), 128, 0, s>>>(q, kc, vc, rb, part_m, part_l, part_o, pos0, d_pos_ptr, kv_cap, Hq, Hkv, D, rel_extent, is_swa, swa, nchunks, scale); break;
      case 5: k_attn_verify_tm<5, BF><<<dim3(Hq, nchunks, 1), 128, 0, s>>>(q, kc, vc, rb, part_m, part_l, part_o, pos0, d_pos_ptr, kv_cap, Hq, Hkv, D, rel_extent, is_swa, swa, nchunks, scale); break;
      case 6: k_attn_verify_tm<6, BF><<<dim3(Hq, nchunks, 1), 128, 0, s>>>(q, kc, vc, rb, part_m, part_l, part_o, pos0, d_pos_ptr, kv_cap, Hq, Hkv, D, rel_extent, is_swa, swa, nchunks, scale); break;
      case 7: k_attn_verify_tm<7, BF><<<dim3(Hq, nchunks, 1), 128, 0, s>>>(q, kc, vc, rb, part_m, part_l, part_o, pos0, d_pos_ptr, kv_cap, Hq, Hkv, D, rel_extent, is_swa, swa, nchunks, scale); break;
      default: k_attn_verify_tm<8, BF><<<dim3(Hq, nchunks, 1), 128, 0, s>>>(q, kc, vc, rb, part_m, part_l, part_o, pos0, d_pos_ptr, kv_cap, Hq, Hkv, D, rel_extent, is_swa, swa, nchunks, scale); break;
    }
  };
  if (kv_bf16) disp(std::true_type{});
  else disp(std::false_type{});
  k_attn_verify_reduce<false><<<dim3(Hq, T, 1), 32, 0, s>>>(part_m, part_l, part_o, sinks, gate, out, Hq, D, nchunks);
}

void launch_attn_prefill(const float* q, const void* kc, const void* vc, const float* rb,
                         const float* sinks, const float* gate, float* out, int T, int pos0, int kv_cap,
                         int Hq, int Hkv, int D, int rel_extent, bool is_swa, int swa, bool kv_bf16, cudaStream_t s,
                         const Ink2RotG4Visit* rotg4) {
  const float scale = 1.0f / std::sqrt(float(D));
  if (!is_swa && rotg4 && rotg4->k_pay && D == 128) {
    if (T > 32 && Hq == 24 && Hkv == 8) {
      k_attn_prefill_tc_rotg4<<<dim3((T + 15) / 16, Hkv, 1), 96, 0, s>>>(
          q, *rotg4, rb, sinks, gate, out, T, pos0, Hq, Hkv, rel_extent, scale);
    } else {
      k_attn_prefill_rotg4<<<dim3(Hq, T, 1), 128, 0, s>>>(
          q, *rotg4, rb, sinks, gate, out, pos0, Hq, Hkv, rel_extent, scale);
    }
    return;
  }
  if (T > 32 && Hq == 24 && Hkv == 8 && D == 128) {
    if (kv_bf16) {
      k_attn_prefill_tc<true><<<dim3((T + 15) / 16, Hkv, 1), 96, 0, s>>>(
          q, kc, vc, rb, sinks, gate, out, T, pos0, kv_cap, Hq, Hkv, rel_extent, is_swa, swa, scale);
    } else {
      k_attn_prefill_tc<false><<<dim3((T + 15) / 16, Hkv, 1), 96, 0, s>>>(
          q, kc, vc, rb, sinks, gate, out, T, pos0, kv_cap, Hq, Hkv, rel_extent, is_swa, swa, scale);
    }
    return;
  }
  if (kv_bf16) {
    k_attn_prefill<true><<<dim3(Hq, T, 1), 128, 0, s>>>(q, kc, vc, rb, sinks, gate, out, pos0, kv_cap,
                                                        Hq, Hkv, D, rel_extent, is_swa, swa, scale);
  } else {
    k_attn_prefill<false><<<dim3(Hq, T, 1), 128, 0, s>>>(q, kc, vc, rb, sinks, gate, out, pos0, kv_cap,
                                                         Hq, Hkv, D, rel_extent, is_swa, swa, scale);
  }
}

void launch_moe_route(const float* logits, const void* bias, bool bias_f32, uint32_t* eid, float* ew,
                      int T, int E, int K, float route_scale, cudaStream_t s) {
  k_moe_route<<<T, E, 0, s>>>(logits, bias, bias_f32, eid, ew, E, K, route_scale);
}

void launch_moe_route_bucket_small(const float* logits, const void* bias, bool bias_f32, uint32_t* eid, float* ew,
                                   const MoeGroupBufs* gbuf, int T, int E, int K, float route_scale, cudaStream_t s) {
  const int max_e = min(E, T * K);
  float* st_ew = reinterpret_cast<float*>(gbuf->pair_idx);
  int32_t* st_tok = gbuf->pair_idx + max_e;
  int32_t* st_pair = st_tok + max_e;
  const int nth = max(128, T * 32);
  k_moe_route_bucket_small<<<1, nth, 0, s>>>(
      logits, bias, bias_f32, eid, ew, gbuf->tile_exp, gbuf->tile_m0, gbuf->tile_cnt, gbuf->num_tiles,
      st_tok, st_pair, st_ew, T, K, E, route_scale);
}

void launch_moe_nvfp4(const float* x, const uint32_t* eid, const float* ew,
                      const uint8_t* w13, const uint8_t* w13_sc, const float* w13_outer,
                      const uint8_t* w2, const uint8_t* w2_sc, const float* w2_outer,
                      float* act_scratch, float* pair_out, float* out, int T, int H, int I, int K_top,
                      const MoeGroupBufs* gbuf, int n_experts, cudaStream_t s,
                      bool run_reduce8, bool pre_bucketed) {
  if (T > 32 && gbuf != nullptr && H == 2304 && I == 1152 && K_top == 8 && n_experts == 128) {
    if (T >= 768) dispatch_moe_tc<64, false>(x, eid, ew, w13, w13_sc, w13_outer, w2, w2_sc, w2_outer, act_scratch, pair_out, out, T, H, I, K_top, gbuf, n_experts, s);
    else if (T >= 256) dispatch_moe_tc<32, false>(x, eid, ew, w13, w13_sc, w13_outer, w2, w2_sc, w2_outer, act_scratch, pair_out, out, T, H, I, K_top, gbuf, n_experts, s);
    else dispatch_moe_tc<16, false>(x, eid, ew, w13, w13_sc, w13_outer, w2, w2_sc, w2_outer, act_scratch, pair_out, out, T, H, I, K_top, gbuf, n_experts, s);
    return;
  }
  static const int grouped_nvfp4 = []() {
    const char* env = std::getenv("YSKN_INK2_MOE_GROUPED_NVFP4");
    return (env && std::strcmp(env, "0") == 0) ? 0 : 1;
  }();
  if (grouped_nvfp4 && T >= 2 && T <= 12 && gbuf != nullptr && K_top == 8 && n_experts == 128 &&
      (H & 255) == 0 && (I & 127) == 0) {
    const int max_e = min(n_experts, T * K_top);
    float* st_ew = reinterpret_cast<float*>(gbuf->pair_idx);
    int32_t* st_tok = gbuf->pair_idx + max_e;
    int32_t* st_pair = st_tok + max_e;
    if (!pre_bucketed) {
      k_moe_bucket_small<<<1, 128, 0, s>>>(eid, ew, gbuf->tile_exp, gbuf->tile_m0, gbuf->tile_cnt, gbuf->num_tiles,
                                           st_tok, st_pair, st_ew, T, K_top, n_experts);
    }
    k_moe_nvfp4_w13_g<<<dim3((I + 15) / 16, max_e, 1), 128, 0, s>>>(
        x, w13, w13_sc, w13_outer, gbuf->tile_exp, gbuf->tile_m0, gbuf->tile_cnt, gbuf->num_tiles,
        st_tok, st_pair, act_scratch, H, I);
    k_moe_nvfp4_w2_g<<<dim3((H + 31) / 32, max_e, 1), 128, 0, s>>>(
        act_scratch, w2, w2_sc, w2_outer, gbuf->tile_exp, gbuf->tile_m0, gbuf->tile_cnt, gbuf->num_tiles,
        st_pair, st_ew, pair_out, H, I);
    if (run_reduce8) {
      k_moe_reduce8<<<dim3(((H >> 2) + 63) / 64, T, 1), 64, 0, s>>>(
          reinterpret_cast<const float4*>(pair_out), reinterpret_cast<float4*>(out), H, K_top);
    }
    return;
  }
  k_moe_nvfp4_w13_situ<<<dim3((I + 15) / 16, K_top, T), 256, 0, s>>>(x, eid, w13, w13_sc, w13_outer, act_scratch, H, I, K_top);
  k_moe_nvfp4_w2_par<<<dim3((H + 7) / 8, K_top, T), 256, 0, s>>>(act_scratch, eid, ew, w2, w2_sc, w2_outer, pair_out, H, I, K_top);
  if (run_reduce8) {
    k_moe_reduce8<<<dim3(((H >> 2) + 63) / 64, T, 1), 64, 0, s>>>(
        reinterpret_cast<const float4*>(pair_out), reinterpret_cast<float4*>(out), H, K_top);
  }
}

void launch_moe_mxfp8(const float* x, const uint32_t* eid, const float* ew,
                      const uint8_t* w13, const uint8_t* w13_sc,
                      const uint8_t* w2, const uint8_t* w2_sc,
                      float* act_scratch, float* pair_out, float* out, int T, int H, int I, int K_top,
                      const MoeGroupBufs* gbuf, int n_experts, cudaStream_t s,
                      bool run_reduce8, bool pre_bucketed) {
  if (T > 32 && gbuf != nullptr && H == 2304 && I == 1152 && K_top == 8 && n_experts == 128) {
    if (T >= 768) dispatch_moe_tc<64, true>(x, eid, ew, w13, w13_sc, nullptr, w2, w2_sc, nullptr, act_scratch, pair_out, out, T, H, I, K_top, gbuf, n_experts, s);
    else if (T >= 256) dispatch_moe_tc<32, true>(x, eid, ew, w13, w13_sc, nullptr, w2, w2_sc, nullptr, act_scratch, pair_out, out, T, H, I, K_top, gbuf, n_experts, s);
    else dispatch_moe_tc<16, true>(x, eid, ew, w13, w13_sc, nullptr, w2, w2_sc, nullptr, act_scratch, pair_out, out, T, H, I, K_top, gbuf, n_experts, s);
    return;
  }
  if (T >= 2 && T <= 12 && gbuf != nullptr && K_top == 8 && n_experts == 128 && (H & 255) == 0 && (I & 127) == 0) {
    const int max_e = min(n_experts, T * K_top);
    float* st_ew = reinterpret_cast<float*>(gbuf->pair_idx);
    int32_t* st_tok = gbuf->pair_idx + max_e;
    int32_t* st_pair = st_tok + max_e;
    if (!pre_bucketed) {
      k_moe_bucket_small<<<1, 128, 0, s>>>(eid, ew, gbuf->tile_exp, gbuf->tile_m0, gbuf->tile_cnt, gbuf->num_tiles,
                                           st_tok, st_pair, st_ew, T, K_top, n_experts);
    }
    k_moe_mxfp8_w13_g<<<dim3((I + 15) / 16, max_e, 1), 128, 0, s>>>(
        x, w13, w13_sc, gbuf->tile_exp, gbuf->tile_m0, gbuf->tile_cnt, gbuf->num_tiles,
        st_tok, st_pair, act_scratch, H, I);
    k_moe_mxfp8_w2_g<<<dim3((H + 31) / 32, max_e, 1), 128, 0, s>>>(
        act_scratch, w2, w2_sc, gbuf->tile_exp, gbuf->tile_m0, gbuf->tile_cnt, gbuf->num_tiles,
        st_pair, st_ew, pair_out, H, I);
    if (run_reduce8) {
      k_moe_reduce8<<<dim3(((H >> 2) + 63) / 64, T, 1), 64, 0, s>>>(
          reinterpret_cast<const float4*>(pair_out), reinterpret_cast<float4*>(out), H, K_top);
    }
    return;
  }
  k_moe_mxfp8_w13_situ<<<dim3((I + 15) / 16, K_top, T), 256, 0, s>>>(x, eid, w13, w13_sc, act_scratch, H, I, K_top);
  if (run_reduce8 && K_top == 8 && (H & 3) == 0 && (I % 32) == 0) {
    k_moe_mxfp8_w2_fused8<<<dim3(H / 4, T, 1), 256, 0, s>>>(act_scratch, eid, ew, w2, w2_sc, out, H, I);
    return;
  }
  k_moe_mxfp8_w2_par<<<dim3((H + 7) / 8, K_top, T), 256, 0, s>>>(act_scratch, eid, ew, w2, w2_sc, pair_out, H, I, K_top);
  if (run_reduce8) {
    k_moe_reduce8<<<dim3(((H >> 2) + 63) / 64, T, 1), 64, 0, s>>>(
        reinterpret_cast<const float4*>(pair_out), reinterpret_cast<float4*>(out), H, K_top);
  }
}

void launch_add(const float* src, float* dst, int n, cudaStream_t s) {
  k_add<<<(n + 255) / 256, 256, 0, s>>>(src, dst, n);
}

void launch_add3(const float* a, const float* b, float* dst, int n, cudaStream_t s) {
  const int n4 = n >> 2;
  const int work = n4 + (n & 3);
  k_add3<<<(work + 255) / 256, 256, 0, s>>>(a, b, dst, n);
}

void launch_softcap(float* x, int n, float cap, cudaStream_t s) {
  k_softcap<<<(n + 255) / 256, 256, 0, s>>>(x, n, cap, 1.0f / cap);
}

void launch_suppress_mask(float* logits, int V, const uint8_t* mask_bits, cudaStream_t s) {
  k_suppress_mask<<<(V + 255) / 256, 256, 0, s>>>(logits, V, mask_bits);
}

void launch_suppress_mask_rows(float* logits, int R, int V, const uint8_t* mask_bits, cudaStream_t s) {
  k_suppress_mask_rows<<<dim3((V + 255) / 256, R, 1), 256, 0, s>>>(logits, V, mask_bits);
}

void launch_argmax_one(const float* logits, int V, int32_t* d_tok, float* blk_v, int32_t* blk_i, cudaStream_t s) {
  constexpr int NB = 256;
  k_argmax_p1<<<NB, 256, 0, s>>>(logits, V, blk_v, blk_i);
  k_argmax_p2<<<1, 256, 0, s>>>(blk_v, blk_i, NB, d_tok);
}

void launch_argmax_rows(const float* logits, int R, int V, int32_t* d_toks, float* blk_v, int32_t* blk_i, cudaStream_t s) {
  constexpr int NB = 256;
  k_argmax_p1<<<dim3(NB, R, 1), 256, 0, s>>>(logits, V, blk_v, blk_i);
  k_argmax_p2<<<dim3(1, R, 1), 256, 0, s>>>(blk_v, blk_i, NB, d_toks);
}

void launch_mtp_fuse_norm(const float* t0, const float* t1, const float* t2, const float* t3, int row_off,
                          float w0, float w1, float w2, float w3,
                          const void* norm_w, bool norm_f32, float* out, int T, int H, float eps, cudaStream_t s) {
  k_mtp_fuse_norm<<<T, (H == 2304) ? 192 : 128, 0, s>>>(t0, t1, t2, t3, row_off, w0, w1, w2, w3, norm_w, norm_f32, out, H, eps);
}

void launch_mtp_prep_block(const int32_t* d_anchor_tok, const __nv_bfloat16* embed,
                           const __nv_bfloat16* embed_norm, const __nv_bfloat16* mask_embed,
                           float* out, int B, int H, float eps, cudaStream_t s) {
  k_mtp_prep_block<<<B, (H == 2304) ? 192 : 128, 0, s>>>(d_anchor_tok, embed, embed_norm, mask_embed, out, H, eps);
}

void launch_mtp_qk_rope_cache(float* q, float* k, const float* v, const __nv_bfloat16* q_norm,
                               const __nv_bfloat16* k_norm, void* kc, void* vc,
                               int T, int Hq, int Hkv, int D, int pos0, const int32_t* d_pos_ptr,
                               int kv_cap, bool is_swa, bool draft_mode, float eps, float theta,
                               bool kv_bf16, cudaStream_t s) {
  dim3 grid(draft_mode ? (Hq + Hkv) : Hkv, T, 1);
  if (kv_bf16) {
    k_mtp_qk_rope_cache<true><<<grid, D, 0, s>>>(q, k, v, q_norm, k_norm, kc, vc, Hq, Hkv, D, pos0, d_pos_ptr,
                                                 kv_cap, is_swa, draft_mode, eps, theta);
  } else {
    k_mtp_qk_rope_cache<false><<<grid, D, 0, s>>>(q, k, v, q_norm, k_norm, kc, vc, Hq, Hkv, D, pos0, d_pos_ptr,
                                                  kv_cap, is_swa, draft_mode, eps, theta);
  }
}

void launch_mtp_attn(const float* q, const void* kc, const void* vc, const float* k_blk, const float* v_blk,
                     float* out, int B, int P, const int32_t* d_pos_ptr, int kv_cap, int Hq, int Hkv, int D,
                     bool is_swa, int swa, bool kv_bf16, cudaStream_t s) {
  const float scale = 1.0f / std::sqrt(float(D));
  if (kv_bf16) {
    k_mtp_attn<true><<<dim3(Hq, B, 1), 256, 0, s>>>(q, kc, vc, k_blk, v_blk, out, B, P, d_pos_ptr, kv_cap,
                                                    Hq, Hkv, D, is_swa, swa, scale);
  } else {
    k_mtp_attn<false><<<dim3(Hq, B, 1), 256, 0, s>>>(q, kc, vc, k_blk, v_blk, out, B, P, d_pos_ptr, kv_cap,
                                                     Hq, Hkv, D, is_swa, swa, scale);
  }
}

void launch_mtp_gate_up_swiglu(const float* x, const __nv_bfloat16* gate_up_w, float* out,
                               int M, int F, int H, cudaStream_t s) {
  const int gx = (F + 3) / 4;
  switch (M) {
    case 1: k_mtp_gate_up_swiglu_tm<1><<<gx, 128, 0, s>>>(x, gate_up_w, out, F, H); break;
    case 2: k_mtp_gate_up_swiglu_tm<2><<<gx, 128, 0, s>>>(x, gate_up_w, out, F, H); break;
    case 3: k_mtp_gate_up_swiglu_tm<3><<<gx, 128, 0, s>>>(x, gate_up_w, out, F, H); break;
    case 4: k_mtp_gate_up_swiglu_tm<4><<<gx, 128, 0, s>>>(x, gate_up_w, out, F, H); break;
    case 5: k_mtp_gate_up_swiglu_tm<5><<<gx, 128, 0, s>>>(x, gate_up_w, out, F, H); break;
    case 6: k_mtp_gate_up_swiglu_tm<6><<<gx, 128, 0, s>>>(x, gate_up_w, out, F, H); break;
    case 7: k_mtp_gate_up_swiglu_tm<7><<<gx, 128, 0, s>>>(x, gate_up_w, out, F, H); break;
    default: k_mtp_gate_up_swiglu_tm<8><<<gx, 128, 0, s>>>(x, gate_up_w, out, F, H); break;
  }
}

void launch_mtp_res_add_bf16(const float* res, const float* upd, float* out, int n, cudaStream_t s) {
  const int n4 = n >> 2;
  const int work = n4 + (n & 3);
  k_mtp_res_add_bf16<<<(work + 255) / 256, 256, 0, s>>>(res, upd, out, n);
}

void launch_mtp_rnn_prep(const float* state, const __nv_bfloat16* markov_w1, const int32_t* d_tok_id,
                         const float* hidden, const float* rec_feat, float* rnn_in,
                         int rank, int H, bool first_step, cudaStream_t s) {
  const int tot = 2 * rank + 2 * H;
  k_mtp_rnn_prep<<<(tot + 255) / 256, 256, 0, s>>>(state, markov_w1, d_tok_id, hidden, rec_feat,
                                                    rnn_in, rank, H, first_step);
}

void launch_mtp_rnn_update(const float* gates, float* state, float* latent, int rank, bool first_step, cudaStream_t s) {
  k_mtp_rnn_update<<<1, 256, 0, s>>>(gates, state, latent, rank, first_step);
}

void launch_linear_bf16_bias(const float* x, const __nv_bfloat16* w, const __nv_bfloat16* bias,
                             float* y, int N, int K, cudaStream_t s) {
  k_linear_bf16_bias<<<(N + 3) / 4, 128, 0, s>>>(x, w, bias, y, N, K);
}

void launch_mtp_fold_add_bf16(const float* x, const __nv_bfloat16* fold_w, const float* fold_b,
                              float* y, int V, int R, float softcap, cudaStream_t s) {
  k_mtp_fold_add_bf16<<<(V + 3) / 4, 128, 0, s>>>(x, fold_w, fold_b, y, V, R, softcap);
}

void launch_mtp_fold_add_q8(const float* x, const int8_t* fold_q, const __half* fold_s, const float* fold_b,
                            float* y, int V, int R, float softcap, cudaStream_t s) {
  k_mtp_fold_add_q8<<<(V + 15) / 16, 128, 0, s>>>(x, fold_q, fold_s, fold_b, y, V, R, softcap);
}

void launch_f32_to_bf16_buf(const float* src, __nv_bfloat16* dst, int n, cudaStream_t s) {
  k_f32_to_bf16<<<(n + 255) / 256, 256, 0, s>>>(src, dst, n);
}

void launch_sconv_static_tree(const float* x, const void* w, bool w_f32, const float* hist, float* out,
                              float* stage_raw, int stage_stride, int stage_ch_off, const int8_t* p1,
                              const int8_t* p2, const int8_t* p3, int M, int C, float scale, const float* res_add,
                              cudaStream_t s) {
  k_sconv_static_tree<<<(C + 63) / 64, 64, 0, s>>>(x, w, w_f32, hist, out, stage_raw, stage_stride, stage_ch_off,
                                                    p1, p2, p3, M, C, scale, res_add);
}

void launch_moe_reduce8_sconv_static_tree(const float* pair_out, const void* w, bool w_f32, const float* hist,
                                          float* out, float* stage_raw, int stage_stride, int stage_ch_off,
                                          const int8_t* p1, const int8_t* p2, const int8_t* p3,
                                          int M, int C, int K_top, float scale, const float* res_add, cudaStream_t s) {
  k_moe_reduce8_sconv_static_tree<<<(C + 63) / 64, 64, 0, s>>>(
      pair_out, w, w_f32, hist, out, stage_raw, stage_stride, stage_ch_off, p1, p2, p3, M, C, K_top, scale, res_add);
}

void launch_sconv_static_kv_tree(float* xk, const void* wk, bool wk_f32, const float* hk,
                                 float* xv, const void* wv, bool wv_f32, const float* hv,
                                 float* stage_raw, int stage_stride, const int8_t* p1, const int8_t* p2,
                                 const int8_t* p3, int M, int C, float scale, cudaStream_t s) {
  k_sconv_static_kv_tree<<<dim3((C + 63) / 64, 2, 1), 64, 0, s>>>(
      xk, wk, wk_f32, hk, xv, wv, wv_f32, hv, stage_raw, stage_stride, p1, p2, p3, M, C, scale);
}

void launch_sconv_dynamic_tree(const float* x, const float* dyn, const void* static_w, bool sw_f32,
                               const float* hist, float* out, float* stage_raw, int stage_stride,
                               int stage_ch_off, const int8_t* p1, const int8_t* p2, const int8_t* p3, int M, int C,
                               int n_heads, cudaStream_t s) {
  k_sconv_dynamic_tree<<<(C + 63) / 64, 64, 0, s>>>(x, dyn, static_w, sw_f32, hist, out, stage_raw, stage_stride,
                                                     stage_ch_off, p1, p2, p3, M, C, n_heads);
}

void launch_qkvr_prep_tree(float* q, const float* k, const float* v, float* r,
                           const void* q_scale, const void* r_scale, bool sc_f32,
                           float* stage_k, float* stage_v, int M, int Hq, int Hkv, int D, int d_rel,
                           int pos0, const int32_t* d_pos_ptr, const uint8_t* d_depth,
                           float qk_clip, float r_clip, float v_eps, float log_floor, float log_alpha,
                           bool is_swa, cudaStream_t s) {
  if (!is_swa && D == 128) {
    k_qkvr_prep_tree_rotg4<<<dim3(2 * Hq + 2 * Hkv, M, 1), 32, 0, s>>>(
        q, k, v, r, q_scale, r_scale, sc_f32, stage_k, stage_v, Hq, Hkv, d_rel, pos0, d_pos_ptr, d_depth,
        qk_clip, r_clip, v_eps, log_floor, log_alpha);
    return;
  }
  k_qkvr_prep_tree<<<dim3(2 * Hq + 2 * Hkv, M, 1), D, 0, s>>>(
      q, k, v, r, q_scale, r_scale, sc_f32, stage_k, stage_v, Hq, Hkv, D, d_rel, pos0, d_pos_ptr, d_depth,
      qk_clip, r_clip, v_eps, log_floor, log_alpha, is_swa);
}

void launch_attn_tree(const float* q, const void* kc, const void* vc, const float* stage_k, const float* stage_v,
                      const float* rb, const float* sinks, const float* gate, float* part_m, float* part_l,
                      float* part_o, float* out, int M, int pos0, const int32_t* d_pos_ptr, const uint8_t* d_depth,
                      const uint32_t* d_anc_mask, int kv_cap, int Hq, int Hkv, int D, int rel_extent, bool is_swa,
                      int swa, bool kv_bf16, cudaStream_t s, const Ink2RotG4Visit* rotg4) {
  const int nchunks = is_swa ? 8 : 16;
  const float scale = 1.0f / std::sqrt(float(D));
  if (!is_swa && rotg4 && rotg4->k_pay && D == 128) {
    k_attn_tree_tm_rotg4<6><<<dim3(Hq, nchunks, (M + 5) / 6), 128, 0, s>>>(
        q, *rotg4, stage_k, stage_v, rb, part_m, part_l, part_o, M, pos0, d_pos_ptr, d_depth, d_anc_mask,
        Hq, Hkv, rel_extent, nchunks, scale);
    k_attn_verify_reduce<true><<<dim3(Hq, M, 1), 32, 0, s>>>(part_m, part_l, part_o, sinks, gate, out, Hq, D, nchunks);
    return;
  }
  if (kv_bf16) {
    k_attn_tree_tm<6, true><<<dim3(Hq, nchunks, (M + 5) / 6), 128, 0, s>>>(
        q, kc, vc, stage_k, stage_v, rb, part_m, part_l, part_o, M, pos0, d_pos_ptr, d_depth, d_anc_mask,
        kv_cap, Hq, Hkv, D, rel_extent, is_swa, swa, nchunks, scale);
  } else {
    k_attn_tree_tm<6, false><<<dim3(Hq, nchunks, (M + 5) / 6), 128, 0, s>>>(
        q, kc, vc, stage_k, stage_v, rb, part_m, part_l, part_o, M, pos0, d_pos_ptr, d_depth, d_anc_mask,
        kv_cap, Hq, Hkv, D, rel_extent, is_swa, swa, nchunks, scale);
  }
  k_attn_verify_reduce<false><<<dim3(Hq, M, 1), 32, 0, s>>>(part_m, part_l, part_o, sinks, gate, out, Hq, D, nchunks);
}

void launch_commit_kv_all48(void* const* d_kc_ptrs, void* const* d_vc_ptrs, const int32_t* d_kv_cap,
                            const uint8_t* d_kv_is_swa, const Ink2RotG4Visit* d_rotg4_visits,
                            const float* d_stage_k, const float* d_stage_v,
                            const int32_t* d_path, int p0, int n_acc, int nv, int tree_cap, int Hkv, int D,
                            bool kv_bf16, cudaStream_t s) {
  if (kv_bf16) {
    k_commit_kv_all48<true><<<dim3(nv, Hkv, 1), 32, 0, s>>>(
        d_kc_ptrs, d_vc_ptrs, d_kv_cap, d_kv_is_swa, d_rotg4_visits, d_stage_k, d_stage_v, d_path, p0, n_acc,
        tree_cap, Hkv, D);
  } else {
    k_commit_kv_all48<false><<<dim3(nv, Hkv, 1), 32, 0, s>>>(
        d_kc_ptrs, d_vc_ptrs, d_kv_cap, d_kv_is_swa, d_rotg4_visits, d_stage_k, d_stage_v, d_path, p0, n_acc,
        tree_cap, Hkv, D);
  }
}

// The drafter tree (src/ink2_tree_draft.cu) and the tree commit (src/ink2_tree_commit.cu) have files of their own.

namespace {

__device__ __forceinline__ bool better_cand(float va, int32_t ia, float vb, int32_t ib) {
  return va > vb || (va == vb && ia < ib);
}

__device__ __forceinline__ float warp_max(float v) {
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}

__global__ void k_dflash_concat_taps(const float* __restrict__ t0, const float* __restrict__ t1,
                                     const float* __restrict__ t2, const float* __restrict__ t3,
                                     int row_off, float* __restrict__ out_cat, int H4) {
  const int tap = blockIdx.x;
  const int r = blockIdx.y;
  const float* src = (tap == 0) ? t0 : ((tap == 1) ? t1 : ((tap == 2) ? t2 : t3));
  const float4* s4 = reinterpret_cast<const float4*>(src + size_t(row_off + r) * size_t(H4 * 4));
  float4* d4 = reinterpret_cast<float4*>(out_cat + (size_t(r) * 4 + size_t(tap)) * size_t(H4 * 4));
  for (int i = threadIdx.x; i < H4; i += blockDim.x) {
    d4[i] = s4[i];
  }
}

__global__ void k_dflash_prep_tokens(const int32_t* __restrict__ d_anchor_tok, int32_t* __restrict__ d_blk_toks,
                                     int B, int32_t mask_token_id) {
  const int i = threadIdx.x;
  if (i < B) d_blk_toks[i] = (i == 0) ? *d_anchor_tok : mask_token_id;
}

__global__ void k_dflash_dyn_conv(const float* __restrict__ in, const float* __restrict__ dyn,
                                  const __nv_bfloat16* __restrict__ base_kernel,
                                  const float* __restrict__ residual, float* __restrict__ out,
                                  int B, int H, int group_size, int conv_groups, bool finish) {
  const int elem = blockIdx.x * blockDim.x + threadIdx.x;
  if (elem >= B * H) return;
  const int row = elem / H;
  const int c = elem % H;
  const int g = c / group_size;
  const int kind = finish ? 1 : 0;
  const int dyn_stride = 4 * conv_groups;
  const float* drow = dyn + size_t(row) * size_t(dyn_stride) + size_t(kind * 2 * conv_groups);
  const __nv_bfloat16* brow0 = base_kernel + size_t(kind * 2 + 0) * size_t(H);
  float val = in[elem] * (__bfloat162float(brow0[c]) + drow[0 * conv_groups + g]);
  if (row > 0) {
    const __nv_bfloat16* brow1 = base_kernel + size_t(kind * 2 + 1) * size_t(H);
    val += in[(row - 1) * H + c] * (__bfloat162float(brow1[c]) + drow[1 * conv_groups + g]);
  }
  if (finish && residual) val += residual[elem];
  out[elem] = val;
}

template <bool KV_BF16>
__global__ void k_dflash_attn(const float* __restrict__ q, const void* __restrict__ kc, const void* __restrict__ vc,
                              const float* __restrict__ k_blk, const float* __restrict__ v_blk,
                              float* __restrict__ out, int B, int P, const int32_t* d_pos_ptr, int kv_cap,
                              int Hq, int Hkv, int D, int swa, float scale) {
  __shared__ float tgm[8], tgl[8], tgo[8][128];
  const int h = blockIdx.x, b = blockIdx.y;
  const int sg = threadIdx.x >> 5, lane = threadIdx.x & 31, nsg = blockDim.x >> 5;
  const int hkv = h / (Hq / Hkv), d0 = lane * 4;
  const size_t qoff = (size_t(b) * size_t(Hq) + size_t(h)) * size_t(D) + size_t(d0);
  const float4 qv = *reinterpret_cast<const float4*>(q + qoff);
  const int P_val = d_pos_ptr ? *d_pos_ptr : P;
  const int q_pos = P_val + b;
  const int k_start = (q_pos >= swa - 1) ? (q_pos - (swa - 1)) : 0;

  float mw = -INFINITY, lw = 0.0f;
  float4 ow = make_float4(0, 0, 0, 0);
  for (int kp = k_start + sg; kp < P_val; kp += nsg) {
    const int slot = kp % kv_cap;
    const size_t koff = (size_t(slot) * size_t(Hkv) + size_t(hkv)) * size_t(D) + size_t(d0);
    const float4 kv = kv_load4<KV_BF16>(kc, koff);
    const float sc = warp_sum(qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w) * scale;
    const float4 vv = kv_load4<KV_BF16>(vc, koff);
    if (lw == 0.0f) {
      mw = sc; lw = 1.0f; ow = vv;
    } else {
      const float nm = fmaxf(mw, sc);
      const float e1 = expf(mw - nm), e2 = expf(sc - nm);
      ow = make_float4(ow.x * e1 + vv.x * e2, ow.y * e1 + vv.y * e2,
                       ow.z * e1 + vv.z * e2, ow.w * e1 + vv.w * e2);
      lw = lw * e1 + e2;
      mw = nm;
    }
  }
  for (int kb = sg; kb < B; kb += nsg) {
    const size_t koff = (size_t(kb) * size_t(Hkv) + size_t(hkv)) * size_t(D) + size_t(d0);
    const float4 kv = *reinterpret_cast<const float4*>(k_blk + koff);
    const float sc = warp_sum(qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w) * scale;
    const float4 vv = *reinterpret_cast<const float4*>(v_blk + koff);
    if (lw == 0.0f) {
      mw = sc; lw = 1.0f; ow = vv;
    } else {
      const float nm = fmaxf(mw, sc);
      const float e1 = expf(mw - nm), e2 = expf(sc - nm);
      ow = make_float4(ow.x * e1 + vv.x * e2, ow.y * e1 + vv.y * e2,
                       ow.z * e1 + vv.z * e2, ow.w * e1 + vv.w * e2);
      lw = lw * e1 + e2;
      mw = nm;
    }
  }
  if (lane == 0) { tgm[sg] = mw; tgl[sg] = lw; }
  *reinterpret_cast<float4*>(&tgo[sg][d0]) = ow;
  __syncthreads();
  if (sg == 0) {
    float mm = -INFINITY, ll = 0.0f;
    float4 oo = make_float4(0, 0, 0, 0);
    for (int s = 0; s < nsg; ++s) {
      const float l2 = tgl[s];
      if (l2 == 0.0f) continue;
      const float m2 = tgm[s];
      const float4 o2 = *reinterpret_cast<const float4*>(&tgo[s][d0]);
      if (ll == 0.0f) {
        mm = m2; ll = l2; oo = o2;
      } else {
        const float nm = fmaxf(mm, m2);
        const float e1 = expf(mm - nm), e2 = expf(m2 - nm);
        oo = make_float4(oo.x * e1 + o2.x * e2, oo.y * e1 + o2.y * e2,
                         oo.z * e1 + o2.z * e2, oo.w * e1 + o2.w * e2);
        ll = ll * e1 + l2 * e2;
        mm = nm;
      }
    }
    const float inv = (ll > 0.0f) ? (1.0f / ll) : 0.0f;
    const size_t ooff = (size_t(b) * size_t(Hq) + size_t(h)) * size_t(D) + size_t(d0);
    *reinterpret_cast<float4*>(out + ooff) = make_float4(oo.x * inv, oo.y * inv, oo.z * inv, oo.w * inv);
  }
}

__global__ void __launch_bounds__(256) k_dflash_top16_p1(
    const float* __restrict__ logits, int V, float* __restrict__ tmp_vals, int32_t* __restrict__ tmp_ids) {
  __shared__ float sv[8];
  __shared__ int32_t si[8];
  __shared__ int32_t win_id;

  const int chunk = blockIdx.x;
  const int row = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int stride = gridDim.x * 256;
  const float* lrow = logits + size_t(row) * size_t(V);

  float lv[4];
  int32_t li[4];
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int idx = chunk * 256 + tid + j * stride;
    if (idx < V) {
      lv[j] = lrow[idx];
      li[j] = idx;
    } else {
      lv[j] = -INFINITY;
      li[j] = 0x7fffffff;
    }
  }

  const size_t out_base = (size_t(row) * size_t(gridDim.x) + size_t(chunk)) * 16;
  for (int k = 0; k < 16; ++k) {
    float mv = lv[0];
    int32_t mi = li[0];
    #pragma unroll
    for (int j = 1; j < 4; ++j) {
      if (better_cand(lv[j], li[j], mv, mi)) {
        mv = lv[j];
        mi = li[j];
      }
    }
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, mv, o);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, mi, o);
      if (better_cand(ov, oi, mv, mi)) {
        mv = ov;
        mi = oi;
      }
    }
    if (lane == 0) { sv[warp] = mv; si[warp] = mi; }
    __syncthreads();
    if (tid == 0) {
      float bv = sv[0];
      int32_t bi = si[0];
      for (int w = 1; w < 8; ++w) {
        if (better_cand(sv[w], si[w], bv, bi)) {
          bv = sv[w];
          bi = si[w];
        }
      }
      tmp_vals[out_base + k] = bv;
      tmp_ids[out_base + k] = bi;
      win_id = bi;
    }
    __syncthreads();
    const int32_t picked = win_id;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (li[j] == picked) {
        lv[j] = -INFINITY;
        li[j] = 0x7fffffff;
      }
    }
    __syncthreads();
  }
}

__global__ void __launch_bounds__(256) k_dflash_top16_p2(
    const float* __restrict__ tmp_vals, const int32_t* __restrict__ tmp_ids,
    float* __restrict__ out_vals, int32_t* __restrict__ out_ids, int n_cand_per_row) {
  __shared__ float sv[8];
  __shared__ int32_t si[8];
  __shared__ int32_t win_id;

  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const size_t in_base = size_t(row) * size_t(n_cand_per_row);

  float cv[16];
  int32_t ci[16];
  #pragma unroll
  for (int j = 0; j < 16; ++j) {
    const int idx = tid + j * 256;
    if (idx < n_cand_per_row) {
      cv[j] = tmp_vals[in_base + idx];
      ci[j] = tmp_ids[in_base + idx];
    } else {
      cv[j] = -INFINITY;
      ci[j] = 0x7fffffff;
    }
  }

  const size_t out_base = size_t(row) * 16;
  for (int k = 0; k < 16; ++k) {
    float mv = cv[0];
    int32_t mi = ci[0];
    #pragma unroll
    for (int j = 1; j < 16; ++j) {
      if (better_cand(cv[j], ci[j], mv, mi)) {
        mv = cv[j];
        mi = ci[j];
      }
    }
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, mv, o);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, mi, o);
      if (better_cand(ov, oi, mv, mi)) {
        mv = ov;
        mi = oi;
      }
    }
    if (lane == 0) { sv[warp] = mv; si[warp] = mi; }
    __syncthreads();
    if (tid == 0) {
      float bv = sv[0];
      int32_t bi = si[0];
      for (int w = 1; w < 8; ++w) {
        if (better_cand(sv[w], si[w], bv, bi)) {
          bv = sv[w];
          bi = si[w];
        }
      }
      out_vals[out_base + k] = bv;
      out_ids[out_base + k] = bi;
      win_id = bi;
    }
    __syncthreads();
    const int32_t picked = win_id;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
      if (ci[j] == picked) {
        cv[j] = -INFINITY;
        ci[j] = 0x7fffffff;
      }
    }
    __syncthreads();
  }
}

__global__ void __launch_bounds__(256) k_dflash_select_chain_greedy(
    const int32_t* __restrict__ d_anchor_tok, const int32_t* __restrict__ cand_ids,
    const float* __restrict__ cand_unary, const float* __restrict__ sel_h,
    const __nv_bfloat16* __restrict__ pred_cb, const __nv_bfloat16* __restrict__ succ_cb,
    int32_t* __restrict__ d_out_toks, int Kd, int K_sel, int R,
    float softcap, bool after_correction) {
  __shared__ float s_ctx[256];
  __shared__ float s_scores[32];
  __shared__ int32_t s_pred;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  if (tid == 0) s_pred = *d_anchor_tok;
  __syncthreads();

  for (int p = 0; p < Kd; ++p) {
    const int32_t pred_tok = s_pred;
    if (tid < R) {
      s_ctx[tid] = __bfloat162float(pred_cb[size_t(pred_tok) * size_t(R) + size_t(tid)]) *
                   sel_h[size_t(p) * size_t(R) + size_t(tid)];
    }
    __syncthreads();

    for (int k = warp; k < K_sel; k += 8) {
      const int32_t succ_tok = cand_ids[size_t(p) * size_t(K_sel) + size_t(k)];
      float acc = 0.0f;
      for (int d = lane; d < R; d += 32) {
        acc += s_ctx[d] * __bfloat162float(succ_cb[size_t(succ_tok) * size_t(R) + size_t(d)]);
      }
      acc = warp_sum(acc);
      if (lane == 0) {
        const float raw = cand_unary[size_t(p) * size_t(K_sel) + size_t(k)] + acc;
        s_scores[k] = (after_correction && softcap > 0.0f) ? (softcap * tanhf(raw / softcap)) : raw;
      }
    }
    __syncthreads();

    if (tid == 0) {
      int best_k = 0;
      float best_v = s_scores[0];
      for (int k = 1; k < K_sel; ++k) {
        if (s_scores[k] > best_v) {
          best_v = s_scores[k];
          best_k = k;
        }
      }
      const int32_t tok = cand_ids[size_t(p) * size_t(K_sel) + size_t(best_k)];
      d_out_toks[1 + p] = tok;
      s_pred = tok;
    }
    __syncthreads();
  }
}

__device__ __forceinline__ uint64_t d_splitmix64(uint64_t z) {
  z += 0x9E3779B97F4A7C15ULL;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

__device__ __forceinline__ double d_sample_uniform(uint64_t seed, int64_t pos) {
  const uint64_t h = d_splitmix64(d_splitmix64(seed) ^ uint64_t(pos));
  return double(h >> 11) * (1.0 / 9007199254740992.0);
}


__device__ __forceinline__ double warp_sum_d(double v) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__global__ void __launch_bounds__(256) k_dflash_select_chain_sampled(
    const int32_t* __restrict__ d_anchor_tok, const int32_t* __restrict__ cand_ids,
    const float* __restrict__ cand_unary, const float* __restrict__ sel_h,
    const __nv_bfloat16* __restrict__ pred_cb, const __nv_bfloat16* __restrict__ succ_cb,
    const Ink2SampleParams* __restrict__ d_params, int32_t* __restrict__ d_out_toks,
    float* __restrict__ d_out_probs, int Kd, int K_sel, int R,
    float softcap, bool after_correction) {
  __shared__ float s_ctx[256];
  __shared__ float s_scores[32];
  __shared__ int32_t s_pred;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int k_n = (K_sel <= 32) ? K_sel : 32;

  if (tid == 0) s_pred = *d_anchor_tok;
  __syncthreads();

  for (int p = 0; p < Kd; ++p) {
    const int32_t pred_tok = s_pred;
    for (int d = tid; d < R && d < 256; d += 256) {
      s_ctx[d] = __bfloat162float(pred_cb[size_t(pred_tok) * size_t(R) + size_t(d)]) *
                 sel_h[size_t(p) * size_t(R) + size_t(d)];
    }
    __syncthreads();

    for (int k = warp; k < k_n; k += 8) {
      const int32_t succ_tok = cand_ids[size_t(p) * size_t(K_sel) + size_t(k)];
      float acc = 0.0f;
      for (int d = lane; d < R; d += 32) {
        acc += s_ctx[d] * __bfloat162float(succ_cb[size_t(succ_tok) * size_t(R) + size_t(d)]);
      }
      acc = warp_sum(acc);
      if (lane == 0) {
        const float raw = cand_unary[size_t(p) * size_t(K_sel) + size_t(k)] + acc;
        s_scores[k] = (!isfinite(raw))
                          ? -INFINITY
                          : ((after_correction && softcap > 0.0f) ? (softcap * tanhf(raw / softcap)) : raw);
      }
    }
    __syncthreads();

    if (tid == 0) {
      const Ink2SampleParams prm = *d_params;
      const double temp_d = double(prm.temp);
      double max_s = -INFINITY;
      for (int k = 0; k < k_n; ++k) {
        const float sv = s_scores[k];
        if (isfinite(sv) && double(sv) > max_s) max_s = double(sv);
      }
      double w[32];
      double sum_w = 0.0;
      if (!isfinite(max_s)) {
        for (int k = 0; k < k_n; ++k) w[k] = 1.0;
        sum_w = double(k_n);
      } else {
        for (int k = 0; k < k_n; ++k) {
          const float sv = s_scores[k];
          w[k] = isfinite(sv) ? exp((double(sv) - max_s) / temp_d) : 0.0;
          sum_w += w[k];
        }
      }
      const double inv = sum_w > 0.0 ? (1.0 / sum_w) : 1.0;
      float* prow = d_out_probs + size_t(p) * size_t(K_sel);
      for (int k = 0; k < k_n; ++k) prow[k] = float(w[k] * inv);
      for (int k = k_n; k < K_sel; ++k) prow[k] = 0.0f;

      const double u = d_sample_uniform(prm.seed ^ 0x27D4EB2F165667C5ULL, prm.step_pos + p);
      double run = 0.0;
      int chosen = (k_n > 0) ? (k_n - 1) : 0;
      for (int k = 0; k + 1 < k_n; ++k) {
        run += double(prow[k]);
        if (u < run) {
          chosen = k;
          break;
        }
      }
      const int32_t tok = (k_n > 0) ? cand_ids[size_t(p) * size_t(K_sel) + size_t(chosen)] : 0;
      d_out_toks[1 + p] = tok;
      s_pred = tok;
    }
    __syncthreads();
  }
}

__global__ void __launch_bounds__(512) k_verify_row_stats(
    const float* __restrict__ verify_logits, const int32_t* __restrict__ d_draft_toks,
    int R, int Kd, int V, const Ink2SampleParams* __restrict__ d_params,
    float* __restrict__ d_row_max, double* __restrict__ d_row_sum,
    double* __restrict__ d_row_draft_p) {
  __shared__ float s_wmax[16];
  __shared__ double s_wsum[16];
  __shared__ float s_row_max;
  __shared__ double s_row_sum;

  const int r = blockIdx.x;
  if (r >= R) return;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const float* row = verify_logits + size_t(r) * size_t(V);

  float lmax = -INFINITY;
  for (int i = tid; i < V; i += 512) {
    const float v = row[i];
    if (isfinite(v) && v > lmax) lmax = v;
  }
  lmax = warp_max(lmax);
  if (lane == 0) s_wmax[warp] = lmax;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < 16) ? s_wmax[lane] : -INFINITY;
    for (int o = 8; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    if (lane == 0) s_row_max = v;
  }
  __syncthreads();

  const float row_max = s_row_max;
  if (!isfinite(row_max)) {
    if (tid == 0) {
      d_row_max[r] = -INFINITY;
      d_row_sum[r] = 0.0;
      d_row_draft_p[r] = 0.0;
    }
    return;
  }

  const float inv_temp = 1.0f / d_params->temp;
  float sum = 0.0f;
  float comp = 0.0f;
  for (int i = tid; i < V; i += 512) {
    const float v = row[i];
    if (isfinite(v)) {
      const float w = expf((v - row_max) * inv_temp);
      const float y = w - comp;
      const float t = sum + y;
      comp = (t - sum) - y;
      sum = t;
    }
  }
  double tsum = warp_sum_d(double(sum) + double(comp));
  if (lane == 0) s_wsum[warp] = tsum;
  __syncthreads();
  if (warp == 0) {
    double s = (lane < 16) ? s_wsum[lane] : 0.0;
    for (int o = 8; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (lane == 0) s_row_sum = s;
  }
  __syncthreads();

  if (tid == 0) {
    const double row_sum = s_row_sum;
    d_row_max[r] = row_max;
    d_row_sum[r] = row_sum;
    double dp = 0.0;
    if (r < Kd && d_draft_toks) {
      const int32_t dt = d_draft_toks[r];
      if (dt >= 0 && dt < V) {
        const float v_dt = row[dt];
        if (isfinite(v_dt) && row_sum > 0.0) {
          dp = double(expf((v_dt - row_max) * inv_temp)) / row_sum;
        }
      }
    }
    d_row_draft_p[r] = dp;
  }
}

__global__ void __launch_bounds__(512) k_sample_residual_row(
    const float* __restrict__ row, int V, float temp, float row_max_in, double row_sum_in,
    const int32_t* __restrict__ cand_ids, const float* __restrict__ cand_probs, int K_sel,
    double u, int32_t* __restrict__ d_out_tok) {
  __shared__ double s_tsum[512];
  __shared__ int32_t s_tlast[512];
  __shared__ float s_wmax[16];
  __shared__ int32_t s_wid[16];
  __shared__ double s_wsum[16];
  __shared__ int32_t s_u_id[32];
  __shared__ double s_u_q[32];
  __shared__ uint32_t s_lane_mask[16];
  __shared__ int s_u_cnt;
  __shared__ float s_row_max;
  __shared__ double s_inv_row_sum;
  __shared__ int32_t s_argmax_tok;
  __shared__ int s_win_t;
  __shared__ double s_win_rem;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const float inv_temp = 1.0f / temp;

  if (tid < 16) s_lane_mask[tid] = 0u;
  if (tid == 0) {
    int u_cnt = 0;
    if (K_sel > 0 && cand_ids && cand_probs) {
      const int k_n = (K_sel <= 32) ? K_sel : 32;
      for (int j = 0; j < k_n; ++j) {
        const int32_t cid = cand_ids[j];
        const float cp = cand_probs[j];
        if (cid < 0 || cid >= V || !isfinite(cp) || cp <= 0.0f) continue;
        int found = -1;
        for (int m = 0; m < u_cnt; ++m) {
          if (s_u_id[m] == cid) {
            found = m;
            break;
          }
        }
        if (found >= 0) {
          s_u_q[found] += double(cp);
        } else {
          s_u_id[u_cnt] = cid;
          s_u_q[u_cnt] = double(cp);
          ++u_cnt;
        }
      }
    }
    s_u_cnt = u_cnt;
    if (row_sum_in > 0.0) {
      s_row_max = row_max_in;
      s_inv_row_sum = 1.0 / row_sum_in;
    }
  }
  __syncthreads();
  if (tid == 0) {
    for (int m = 0; m < s_u_cnt; ++m) {
      const int slot = int(s_u_id[m] & 511);
      s_lane_mask[slot >> 5] |= (1u << (slot & 31));
    }
  }
  __syncthreads();

  if (!(row_sum_in > 0.0)) {
    float lmax = -INFINITY;
    int32_t lid = 0x7fffffff;
    for (int i = tid; i < V; i += 512) {
      const float v = row[i];
      if (isfinite(v) && (v > lmax || (v == lmax && i < lid))) {
        lmax = v;
        lid = i;
      }
    }
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, lmax, o);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, lid, o);
      if (ov > lmax || (ov == lmax && oi < lid)) {
        lmax = ov;
        lid = oi;
      }
    }
    if (lane == 0) {
      s_wmax[warp] = lmax;
      s_wid[warp] = lid;
    }
    __syncthreads();
    if (warp == 0) {
      float mv = (lane < 16) ? s_wmax[lane] : -INFINITY;
      int32_t mi = (lane < 16) ? s_wid[lane] : 0x7fffffff;
      for (int o = 8; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, mv, o);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, mi, o);
        if (ov > mv || (ov == mv && oi < mi)) {
          mv = ov;
          mi = oi;
        }
      }
      if (lane == 0) {
        s_row_max = mv;
        s_argmax_tok = mi;
      }
    }
    __syncthreads();

    if (!isfinite(s_row_max)) {
      if (tid == 0) *d_out_tok = -1;
      return;
    }
    if (s_u_cnt > 0) {
      const float row_max = s_row_max;
      float sum = 0.0f;
      float comp = 0.0f;
      for (int i = tid; i < V; i += 512) {
        const float v = row[i];
        if (isfinite(v)) {
          const float w = expf((v - row_max) * inv_temp);
          const float y = w - comp;
          const float t = sum + y;
          comp = (t - sum) - y;
          sum = t;
        }
      }
      double tsum = warp_sum_d(double(sum) + double(comp));
      if (lane == 0) s_wsum[warp] = tsum;
      __syncthreads();
      if (warp == 0) {
        double s = (lane < 16) ? s_wsum[lane] : 0.0;
        for (int o = 8; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (lane == 0) s_inv_row_sum = (s > 0.0) ? (1.0 / s) : 1.0;
      }
    } else {
      if (tid == 0) s_inv_row_sum = 1.0;
    }
    __syncthreads();
  }

  const float row_max = s_row_max;
  const int u_cnt = s_u_cnt;
  const double inv_sum = s_inv_row_sum;
  const bool has_cand = (u_cnt > 0) && (((s_lane_mask[tid >> 5] >> (tid & 31)) & 1u) != 0u);

  double dsum = 0.0;
  int32_t last_pos = -1;
  float best_v = -INFINITY;
  int32_t best_id = 0x7fffffff;

  for (int i = tid; i < V; i += 512) {
    const float v = row[i];
    if (!isfinite(v)) continue;
    if (row_sum_in > 0.0) {
      if (v > best_v || (v == best_v && i < best_id)) {
        best_v = v;
        best_id = i;
      }
    }
    const double wf = double(expf((v - row_max) * inv_temp));
    double r = (u_cnt > 0) ? (wf * inv_sum) : wf;
    if (has_cand) {
      for (int m = 0; m < u_cnt; ++m) {
        if (s_u_id[m] == i) {
          r -= s_u_q[m];
          break;
        }
      }
    }
    if (r > 0.0) {
      dsum += r;
      last_pos = i;
    }
  }
  s_tsum[tid] = dsum;
  s_tlast[tid] = last_pos;

  if (row_sum_in > 0.0) {
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, best_v, o);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, best_id, o);
      if (ov > best_v || (ov == best_v && oi < best_id)) {
        best_v = ov;
        best_id = oi;
      }
    }
    if (lane == 0) {
      s_wmax[warp] = best_v;
      s_wid[warp] = best_id;
    }
    __syncthreads();
    if (warp == 0) {
      float mv = (lane < 16) ? s_wmax[lane] : -INFINITY;
      int32_t mi = (lane < 16) ? s_wid[lane] : 0x7fffffff;
      for (int o = 8; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, mv, o);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, mi, o);
        if (ov > mv || (ov == mv && oi < mi)) {
          mv = ov;
          mi = oi;
        }
      }
      if (lane == 0) s_argmax_tok = mi;
    }
  }
  __syncthreads();

  if (tid == 0) {
    double rsum = 0.0;
    int last_valid_t = -1;
    for (int t = 0; t < 512; ++t) {
      if (s_tlast[t] >= 0 && s_tsum[t] > 0.0) {
        rsum += s_tsum[t];
        last_valid_t = t;
      }
    }
    if (!(rsum > 0.0) || last_valid_t < 0) {
      *d_out_tok = isfinite(s_row_max) ? s_argmax_tok : -1;
      s_win_t = -1;
      s_win_rem = 0.0;
    } else {
      const double target = u * rsum;
      double pref = 0.0;
      int win_t = last_valid_t;
      double win_rem = s_tsum[last_valid_t];
      for (int t = 0; t < 512; ++t) {
        const double st = s_tsum[t];
        if (s_tlast[t] >= 0 && st > 0.0) {
          if (pref + st > target) {
            win_t = t;
            win_rem = target - pref;
            break;
          }
          pref += st;
        }
      }
      s_win_t = win_t;
      s_win_rem = win_rem;
    }
  }
  __syncthreads();

  if (tid == s_win_t) {
    const double win_rem = s_win_rem;
    double run = 0.0;
    int32_t chosen = s_tlast[tid];
    for (int i = tid; i < V; i += 512) {
      const float v = row[i];
      if (!isfinite(v)) continue;
      const double wf = double(expf((v - row_max) * inv_temp));
      double r = (u_cnt > 0) ? (wf * inv_sum) : wf;
      if (has_cand) {
        for (int m = 0; m < u_cnt; ++m) {
          if (s_u_id[m] == i) {
            r -= s_u_q[m];
            break;
          }
        }
      }
      if (r > 0.0) {
        run += r;
        if (win_rem < run) {
          chosen = i;
          break;
        }
      }
    }
    *d_out_tok = chosen;
  }
}

constexpr int kCertMaxCand = 2048;

__device__ __forceinline__ int32_t float_to_ordered_int(float f) {
  const int32_t i = __float_as_int(f);
  return (i >= 0) ? i : (i ^ 0x7fffffff);
}

__device__ __forceinline__ float ordered_int_to_float(int32_t i) {
  const int32_t r = (i >= 0) ? i : (i ^ 0x7fffffff);
  return __int_as_float(r);
}

__global__ void __launch_bounds__(128) k_quantize_q8_32_bounds(
    const __nv_bfloat16* __restrict__ w, int8_t* __restrict__ q, __half* __restrict__ sc,
    float* __restrict__ row_err, float* __restrict__ row_norm, int N, int K) {
  __shared__ float s_err[4], s_norm[4];
  const int row = blockIdx.x;
  if (row >= N) return;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int blocks = K >> 5;
  float err2 = 0.0f, norm2 = 0.0f;

  for (int g = warp; g < blocks; g += 4) {
    const size_t idx = size_t(row) * size_t(K) + size_t(g) * 32 + size_t(lane);
    const float v = __bfloat162float(w[idx]);
    float amax = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const __half sh = __float2half((amax > 0.0f) ? (amax / 127.0f) : 0.0f);
    const float sf = __half2float(sh);
    const float inv = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
    int qi = __float2int_rn(v * inv);
    if (qi > 127) qi = 127;
    if (qi < -127) qi = -127;
    q[idx] = int8_t(qi);
    if (lane == 0) sc[size_t(row) * size_t(blocks) + size_t(g)] = sh;
    const float wh = float(qi) * sf;
    const float d = v - wh;
    err2 += d * d;
    norm2 += wh * wh;
  }
  err2 = warp_sum(err2);
  norm2 = warp_sum(norm2);
  if (lane == 0) {
    s_err[warp] = err2;
    s_norm[warp] = norm2;
  }
  __syncthreads();
  if (warp == 0) {
    float te = (lane < 4) ? s_err[lane] : 0.0f;
    float tn = (lane < 4) ? s_norm[lane] : 0.0f;
    te = warp_sum(te);
    tn = warp_sum(tn);
    if (lane == 0) {
      row_err[row] = sqrtf(te) * 1.001f + 1e-5f;
      row_norm[row] = sqrtf(tn) * 1.001f + 1e-5f;
    }
  }
}

__global__ void __launch_bounds__(256) k_quantize_x_q8_32(
    const float* __restrict__ x, int8_t* __restrict__ xq, float* __restrict__ xsc,
    float* __restrict__ x_norm, float* __restrict__ x_err,
    int32_t* __restrict__ cert_max_lb, int32_t* __restrict__ cert_cnt, int32_t* __restrict__ cert_ovf,
    int M, int K) {
  __shared__ float s_norm[8], s_err[8];
  __shared__ int32_t s_bad[8];
  const int m = blockIdx.x;
  if (m >= M) return;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int blocks = K >> 5;
  float err2 = 0.0f, norm2 = 0.0f;
  int bad = 0;

  for (int g = warp; g < blocks; g += 8) {
    const size_t idx = size_t(m) * size_t(K) + size_t(g) * 32 + size_t(lane);
    const float v = x[idx];
    if (!isfinite(v)) bad = 1;
    float amax = isfinite(v) ? fabsf(v) : 0.0f;
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float sf = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    const float inv = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
    int qi = isfinite(v) ? __float2int_rn(v * inv) : 0;
    if (qi > 127) qi = 127;
    if (qi < -127) qi = -127;
    xq[idx] = int8_t(qi);
    if (lane == 0) xsc[size_t(m) * size_t(blocks) + size_t(g)] = sf;
    const float dh = isfinite(v) ? (v - float(qi) * sf) : 0.0f;
    err2 += dh * dh;
    norm2 += isfinite(v) ? (v * v) : 0.0f;
  }
  if (x_norm || cert_max_lb) {
    err2 = warp_sum(err2);
    norm2 = warp_sum(norm2);
    const int wbad = __any_sync(0xffffffffu, bad != 0) ? 1 : 0;
    if (lane == 0) {
      s_err[warp] = err2;
      s_norm[warp] = norm2;
      s_bad[warp] = wbad;
    }
    __syncthreads();
    if (warp == 0) {
      float te = (lane < 8) ? s_err[lane] : 0.0f;
      float tn = (lane < 8) ? s_norm[lane] : 0.0f;
      int tb = (lane < 8) ? s_bad[lane] : 0;
      te = warp_sum(te);
      tn = warp_sum(tn);
      tb = __any_sync(0xffffffffu, tb != 0) ? 1 : 0;
      if (lane == 0) {
        if (x_norm) x_norm[m] = sqrtf(tn) * 1.001f + 1e-5f;
        if (x_err) x_err[m] = sqrtf(te) * 1.001f + 1e-5f;
        if (cert_max_lb) {
          cert_max_lb[m] = float_to_ordered_int(-INFINITY);
          cert_cnt[m] = 0;
          cert_ovf[m] = tb;
        }
      }
    }
  }
}

template <int MC>
__global__ void __launch_bounds__(128) k_linear_q8_32_dp4a(
    const int8_t* __restrict__ xq, const float* __restrict__ xsc,
    const int8_t* __restrict__ w_q, const __half* __restrict__ w_sc,
    float* __restrict__ y, int N, int K, float softcap, const uint8_t* __restrict__ suppress) {
  const int tid = threadIdx.x, sub = tid >> 4, lg = tid & 15;
  const int n = blockIdx.x * 8 + sub;
  const bool valid = (n < N);
  const int4* wp = valid ? reinterpret_cast<const int4*>(w_q + size_t(n) * size_t(K)) : nullptr;
  const __half* wscp = valid ? (w_sc + size_t(n) * size_t(K >> 5)) : nullptr;
  __shared__ alignas(16) int8_t s_xq[MC][256];
  __shared__ float s_xsc[MC][8];

  float acc[MC];
  #pragma unroll
  for (int m = 0; m < MC; ++m) acc[m] = 0.0f;

  for (int k0 = 0; k0 < K; k0 += 256) {
    for (int idx = tid; idx < MC * 16; idx += 128) {
      const int m = idx >> 4, q = idx & 15;
      *reinterpret_cast<int4*>(&s_xq[m][q << 4]) =
          *reinterpret_cast<const int4*>(xq + size_t(m) * size_t(K) + size_t(k0) + size_t(q << 4));
    }
    for (int idx = tid; idx < MC * 8; idx += 128) {
      const int m = idx >> 3, g = idx & 7;
      s_xsc[m][g] = xsc[size_t(m) * size_t(K >> 5) + size_t(k0 >> 5) + size_t(g)];
    }
    __syncthreads();
    if (valid) {
      const int4 wv = __ldg(wp + (k0 >> 4) + lg);
      const float wsc = __half2float(__ldg(wscp + (k0 >> 5) + (lg >> 1)));
      #pragma unroll
      for (int m = 0; m < MC; ++m) {
        const int4 xv = *reinterpret_cast<const int4*>(&s_xq[m][lg << 4]);
        int d = 0;
        d = __dp4a(wv.x, xv.x, d);
        d = __dp4a(wv.y, xv.y, d);
        d = __dp4a(wv.z, xv.z, d);
        d = __dp4a(wv.w, xv.w, d);
        acc[m] += float(d) * (wsc * s_xsc[m][lg >> 1]);
      }
    }
    if (k0 + 256 < K) __syncthreads();
  }

  #pragma unroll
  for (int m = 0; m < MC; ++m) {
    float v = acc[m];
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    if (valid && lg == 0) {
      if (suppress && suppress[n]) {
        y[size_t(m) * size_t(N) + size_t(n)] = -INFINITY;
      } else {
        if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
        y[size_t(m) * size_t(N) + size_t(n)] = v;
      }
    }
  }
}

template <int MC>
__global__ void __launch_bounds__(128) k_cert_scan_q8(
    const int8_t* __restrict__ xq, const float* __restrict__ xsc,
    const float* __restrict__ x_norm, const float* __restrict__ x_err,
    const int8_t* __restrict__ w_q, const __half* __restrict__ w_sc,
    const float* __restrict__ w_err, const float* __restrict__ w_norm,
    const uint8_t* __restrict__ suppress, float* __restrict__ ub_out,
    int32_t* __restrict__ cert_max_lb, int32_t* __restrict__ cert_ovf, int V, int K) {
  const int tid = threadIdx.x, sub = tid >> 4, lg = tid & 15;
  const int n = blockIdx.x * 8 + sub;
  const bool valid = (n < V);
  const int4* wp = valid ? reinterpret_cast<const int4*>(w_q + size_t(n) * size_t(K)) : nullptr;
  const __half* wscp = valid ? (w_sc + size_t(n) * size_t(K >> 5)) : nullptr;
  __shared__ alignas(16) int8_t s_xq[MC][256];
  __shared__ float s_xsc[MC][8];
  __shared__ float s_hnorm[MC], s_herr[MC], s_lb[MC][8];

  if (tid < MC) {
    s_hnorm[tid] = x_norm[tid];
    s_herr[tid] = x_err[tid];
  }
  float acc[MC];
  #pragma unroll
  for (int m = 0; m < MC; ++m) acc[m] = 0.0f;

  for (int k0 = 0; k0 < K; k0 += 256) {
    for (int idx = tid; idx < MC * 16; idx += 128) {
      const int m = idx >> 4, q = idx & 15;
      *reinterpret_cast<int4*>(&s_xq[m][q << 4]) =
          *reinterpret_cast<const int4*>(xq + size_t(m) * size_t(K) + size_t(k0) + size_t(q << 4));
    }
    for (int idx = tid; idx < MC * 8; idx += 128) {
      const int m = idx >> 3, g = idx & 7;
      s_xsc[m][g] = xsc[size_t(m) * size_t(K >> 5) + size_t(k0 >> 5) + size_t(g)];
    }
    __syncthreads();
    if (valid) {
      const int4 wv = __ldg(wp + (k0 >> 4) + lg);
      const float wsc = __half2float(__ldg(wscp + (k0 >> 5) + (lg >> 1)));
      #pragma unroll
      for (int m = 0; m < MC; ++m) {
        const int4 xv = *reinterpret_cast<const int4*>(&s_xq[m][lg << 4]);
        int d = 0;
        d = __dp4a(wv.x, xv.x, d);
        d = __dp4a(wv.y, xv.y, d);
        d = __dp4a(wv.z, xv.z, d);
        d = __dp4a(wv.w, xv.w, d);
        acc[m] += float(d) * (wsc * s_xsc[m][lg >> 1]);
      }
    }
    if (k0 + 256 < K) __syncthreads();
  }

  const float werr_n = valid ? __ldg(w_err + n) : 0.0f;
  const float wnorm_n = valid ? __ldg(w_norm + n) : 0.0f;
  const bool sup_n = (valid && suppress && suppress[n]);

  #pragma unroll
  for (int m = 0; m < MC; ++m) {
    float z = acc[m];
    z += __shfl_xor_sync(0xffffffffu, z, 8);
    z += __shfl_xor_sync(0xffffffffu, z, 4);
    z += __shfl_xor_sync(0xffffffffu, z, 2);
    z += __shfl_xor_sync(0xffffffffu, z, 1);
    if (lg == 0) {
      float lb_v = -INFINITY;
      if (valid) {
        if (sup_n) {
          ub_out[size_t(m) * size_t(V) + size_t(n)] = -INFINITY;
        } else if (!isfinite(z)) {
          ub_out[size_t(m) * size_t(V) + size_t(n)] = INFINITY;
          atomicExch(&cert_ovf[m], 1);
        } else {
          const float bnd = werr_n * s_hnorm[m] + wnorm_n * s_herr[m] + 1e-4f * fabsf(z) + 1e-4f;
          ub_out[size_t(m) * size_t(V) + size_t(n)] = z + bnd;
          lb_v = z - bnd;
        }
      }
      s_lb[m][sub] = lb_v;
    }
  }
  __syncthreads();
  if (tid < MC) {
    float mx = s_lb[tid][0];
    #pragma unroll
    for (int r = 1; r < 8; ++r) mx = fmaxf(mx, s_lb[tid][r]);
    if (isfinite(mx)) {
      const int32_t enc = float_to_ordered_int(mx);
      if (enc > cert_max_lb[tid]) atomicMax(&cert_max_lb[tid], enc);
    }
  }
}

__global__ void __launch_bounds__(256) k_cert_collect(
    const float* __restrict__ ub_out, const uint8_t* __restrict__ suppress,
    const int32_t* __restrict__ cert_max_lb, int32_t* __restrict__ cert_cnt,
    int32_t* __restrict__ cert_ovf, int32_t* __restrict__ cert_cands, int V) {
  const int r = blockIdx.y;
  if (cert_ovf[r]) return;
  const float thresh = ordered_int_to_float(cert_max_lb[r]);
  const float* ub = ub_out + size_t(r) * size_t(V);
  const int stride = gridDim.x * 256;
  for (int v = blockIdx.x * 256 + threadIdx.x; v < V; v += stride) {
    const float u = ub[v];
    if (u >= thresh && (!suppress || !suppress[v])) {
      const int slot = atomicAdd(&cert_cnt[r], 1);
      if (slot < kCertMaxCand) {
        cert_cands[size_t(r) * size_t(kCertMaxCand) + size_t(slot)] = v;
      } else {
        atomicExch(&cert_ovf[r], 1);
      }
    }
  }
}

__global__ void __launch_bounds__(256) k_cert_refine_bf16(
    const float* __restrict__ x, const __nv_bfloat16* __restrict__ w_bf16,
    const uint8_t* __restrict__ suppress, const int32_t* __restrict__ cert_cnt,
    const int32_t* __restrict__ cert_ovf, const int32_t* __restrict__ cert_cands,
    int32_t* __restrict__ d_toks, int V, int K, float softcap) {
  __shared__ alignas(16) float s_h[4096];
  __shared__ float sv[16];
  __shared__ int32_t si[16];
  const int r = blockIdx.y, tid = threadIdx.x, hw = tid >> 4, lg = tid & 15;
  const unsigned hmask = (hw & 1) ? 0xffff0000u : 0x0000ffffu;
  const float* x_row = x + size_t(r) * size_t(K);
  for (int i = tid; i < K; i += 256) s_h[i] = x_row[i];
  __syncthreads();

  const int cnt = cert_cnt[r];
  const bool ovf = (cert_ovf[r] != 0) || (cnt <= 0) || (cnt > kCertMaxCand);
  const int ncands = ovf ? V : cnt;
  float best_v = -INFINITY;
  int32_t best_i = 0x7fffffff;

  for (int c = hw; c < ncands; c += 16) {
    const int v = ovf ? c : cert_cands[size_t(r) * size_t(kCertMaxCand) + size_t(c)];
    if (suppress && suppress[v]) continue;
    const uint4* w16 = reinterpret_cast<const uint4*>(w_bf16 + size_t(v) * size_t(K));
    float acc = 0.0f;
    for (int k0 = 0; k0 < K; k0 += 256) {
      #pragma unroll
      for (int p = 0; p < 2; ++p) {
        const int k_tile = p * 128 + lg * 8;
        const uint4 u = __ldg(w16 + ((k0 + k_tile) >> 3));
        const float4 wv0 = make_float4(ink2_bf16_lo(u.x), ink2_bf16_hi(u.x), ink2_bf16_lo(u.y), ink2_bf16_hi(u.y));
        const float4 wv1 = make_float4(ink2_bf16_lo(u.z), ink2_bf16_hi(u.z), ink2_bf16_lo(u.w), ink2_bf16_hi(u.w));
        const float4 x0 = *reinterpret_cast<const float4*>(&s_h[k0 + k_tile]);
        const float4 x1 = *reinterpret_cast<const float4*>(&s_h[k0 + k_tile + 4]);
        float s0 = x0.x * wv0.x;
        s0 = fmaf(x0.y, wv0.y, s0);
        s0 = fmaf(x0.z, wv0.z, s0);
        s0 = fmaf(x0.w, wv0.w, s0);
        float s1 = x1.x * wv1.x;
        s1 = fmaf(x1.y, wv1.y, s1);
        s1 = fmaf(x1.z, wv1.z, s1);
        s1 = fmaf(x1.w, wv1.w, s1);
        acc += s0 + s1;
      }
    }
    acc += __shfl_xor_sync(hmask, acc, 8);
    acc += __shfl_xor_sync(hmask, acc, 4);
    acc += __shfl_xor_sync(hmask, acc, 2);
    acc += __shfl_xor_sync(hmask, acc, 1);
    if (lg == 0) {
      if (softcap > 0.0f) acc = softcap * tanhf(acc / softcap);
      if (better_cand(acc, v, best_v, best_i)) {
        best_v = acc;
        best_i = v;
      }
    }
  }
  if (lg == 0) {
    sv[hw] = best_v;
    si[hw] = best_i;
  }
  __syncthreads();
  if (tid == 0) {
    float bv = sv[0];
    int32_t bi = si[0];
    for (int i = 1; i < 16; ++i) {
      if (better_cand(sv[i], si[i], bv, bi)) {
        bv = sv[i];
        bi = si[i];
      }
    }
    d_toks[r] = (bi == 0x7fffffff) ? 0 : bi;
  }
}

}  // namespace

void launch_quantize_q8_32_bounds(const __nv_bfloat16* w, int8_t* q, __half* sc,
                                   float* row_err, float* row_norm, int N, int K, cudaStream_t s) {
  k_quantize_q8_32_bounds<<<N, 128, 0, s>>>(w, q, sc, row_err, row_norm, N, K);
}

void launch_linear_q8_32_dp4a(const float* x, int8_t* xq_tmp, float* xsc_tmp,
                              const int8_t* w_q, const __half* w_sc, float* y,
                              int M, int N, int K, float softcap, const uint8_t* suppress, cudaStream_t s) {
  if (M >= 1 && M <= 8 && (K & 255) == 0 && xq_tmp && xsc_tmp) {
    k_quantize_x_q8_32<<<M, 256, 0, s>>>(x, xq_tmp, xsc_tmp, nullptr, nullptr, nullptr, nullptr, nullptr, M, K);
    const int gx = (N + 7) / 8;
    switch (M) {
      case 1: k_linear_q8_32_dp4a<1><<<gx, 128, 0, s>>>(xq_tmp, xsc_tmp, w_q, w_sc, y, N, K, softcap, suppress); break;
      case 2: k_linear_q8_32_dp4a<2><<<gx, 128, 0, s>>>(xq_tmp, xsc_tmp, w_q, w_sc, y, N, K, softcap, suppress); break;
      case 3: k_linear_q8_32_dp4a<3><<<gx, 128, 0, s>>>(xq_tmp, xsc_tmp, w_q, w_sc, y, N, K, softcap, suppress); break;
      case 4: k_linear_q8_32_dp4a<4><<<gx, 128, 0, s>>>(xq_tmp, xsc_tmp, w_q, w_sc, y, N, K, softcap, suppress); break;
      case 5: k_linear_q8_32_dp4a<5><<<gx, 128, 0, s>>>(xq_tmp, xsc_tmp, w_q, w_sc, y, N, K, softcap, suppress); break;
      case 6: k_linear_q8_32_dp4a<6><<<gx, 128, 0, s>>>(xq_tmp, xsc_tmp, w_q, w_sc, y, N, K, softcap, suppress); break;
      case 7: k_linear_q8_32_dp4a<7><<<gx, 128, 0, s>>>(xq_tmp, xsc_tmp, w_q, w_sc, y, N, K, softcap, suppress); break;
      case 8: k_linear_q8_32_dp4a<8><<<gx, 128, 0, s>>>(xq_tmp, xsc_tmp, w_q, w_sc, y, N, K, softcap, suppress); break;
    }
    return;
  }
  launch_linear_q8_32(x, w_q, w_sc, y, M, N, K, s);
  if (softcap > 0.0f) launch_softcap(y, M * N, softcap, s);
  if (suppress) launch_suppress_mask_rows(y, M, N, suppress, s);
}

void launch_cert_argmax_bf16(const float* x, const __nv_bfloat16* w_bf16,
                             const int8_t* w_q, const __half* w_sc,
                             const float* w_err, const float* w_norm,
                             const uint8_t* suppress, float* ub_scratch,
                             int8_t* xq_tmp, float* xsc_tmp,
                             float* x_norm_tmp, float* x_err_tmp,
                             int32_t* cert_max_lb, int32_t* cert_cnt, int32_t* cert_ovf,
                             int32_t* cert_cands, int32_t* d_toks,
                             int R, int V, int K, float softcap, cudaStream_t s) {
  if (R < 1 || R > 8 || (K & 255) != 0 || K > 4096) {
    throw std::runtime_error("cert_argmax_bf16: unsupported geometry");
  }
  k_quantize_x_q8_32<<<R, 256, 0, s>>>(x, xq_tmp, xsc_tmp, x_norm_tmp, x_err_tmp,
                                       cert_max_lb, cert_cnt, cert_ovf, R, K);
  const int gx = (V + 7) / 8;
  switch (R) {
    case 1: k_cert_scan_q8<1><<<gx, 128, 0, s>>>(xq_tmp, xsc_tmp, x_norm_tmp, x_err_tmp, w_q, w_sc, w_err, w_norm, suppress, ub_scratch, cert_max_lb, cert_ovf, V, K); break;
    case 2: k_cert_scan_q8<2><<<gx, 128, 0, s>>>(xq_tmp, xsc_tmp, x_norm_tmp, x_err_tmp, w_q, w_sc, w_err, w_norm, suppress, ub_scratch, cert_max_lb, cert_ovf, V, K); break;
    case 3: k_cert_scan_q8<3><<<gx, 128, 0, s>>>(xq_tmp, xsc_tmp, x_norm_tmp, x_err_tmp, w_q, w_sc, w_err, w_norm, suppress, ub_scratch, cert_max_lb, cert_ovf, V, K); break;
    case 4: k_cert_scan_q8<4><<<gx, 128, 0, s>>>(xq_tmp, xsc_tmp, x_norm_tmp, x_err_tmp, w_q, w_sc, w_err, w_norm, suppress, ub_scratch, cert_max_lb, cert_ovf, V, K); break;
    case 5: k_cert_scan_q8<5><<<gx, 128, 0, s>>>(xq_tmp, xsc_tmp, x_norm_tmp, x_err_tmp, w_q, w_sc, w_err, w_norm, suppress, ub_scratch, cert_max_lb, cert_ovf, V, K); break;
    case 6: k_cert_scan_q8<6><<<gx, 128, 0, s>>>(xq_tmp, xsc_tmp, x_norm_tmp, x_err_tmp, w_q, w_sc, w_err, w_norm, suppress, ub_scratch, cert_max_lb, cert_ovf, V, K); break;
    case 7: k_cert_scan_q8<7><<<gx, 128, 0, s>>>(xq_tmp, xsc_tmp, x_norm_tmp, x_err_tmp, w_q, w_sc, w_err, w_norm, suppress, ub_scratch, cert_max_lb, cert_ovf, V, K); break;
    case 8: k_cert_scan_q8<8><<<gx, 128, 0, s>>>(xq_tmp, xsc_tmp, x_norm_tmp, x_err_tmp, w_q, w_sc, w_err, w_norm, suppress, ub_scratch, cert_max_lb, cert_ovf, V, K); break;
  }
  k_cert_collect<<<dim3(128, R, 1), 256, 0, s>>>(ub_scratch, suppress, cert_max_lb, cert_cnt, cert_ovf, cert_cands, V);
  k_cert_refine_bf16<<<dim3(1, R, 1), 256, 0, s>>>(x, w_bf16, suppress, cert_cnt, cert_ovf, cert_cands, d_toks, V, K, softcap);
}

void launch_dflash_concat_taps(const float* t0, const float* t1, const float* t2, const float* t3,
                               int row_off, float* out_cat, int m, int H, cudaStream_t s) {
  k_dflash_concat_taps<<<dim3(4, m, 1), 256, 0, s>>>(t0, t1, t2, t3, row_off, out_cat, H >> 2);
}

void launch_dflash_prep_tokens(const int32_t* d_anchor_tok, int32_t* d_blk_toks,
                               int B, int32_t mask_token_id, cudaStream_t s) {
  k_dflash_prep_tokens<<<1, 32, 0, s>>>(d_anchor_tok, d_blk_toks, B, mask_token_id);
}

void launch_dflash_dyn_conv(const float* in, const float* dyn, const __nv_bfloat16* base_kernel,
                            const float* residual, float* out, int B, int H, int group_size,
                            bool finish, cudaStream_t s) {
  const int total = B * H;
  const int conv_groups = H / group_size;
  k_dflash_dyn_conv<<<(total + 255) / 256, 256, 0, s>>>(in, dyn, base_kernel, residual, out, B, H, group_size,
                                                        conv_groups, finish);
}

void launch_dflash_attn(const float* q, const void* kc, const void* vc, const float* k_blk, const float* v_blk,
                        float* out, int B, int P, const int32_t* d_pos_ptr, int kv_cap, int Hq, int Hkv, int D,
                        int swa, bool kv_bf16, cudaStream_t s) {
  const float scale = 1.0f / std::sqrt(float(D));
  if (kv_bf16) {
    k_dflash_attn<true><<<dim3(Hq, B, 1), 256, 0, s>>>(q, kc, vc, k_blk, v_blk, out, B, P, d_pos_ptr, kv_cap,
                                                       Hq, Hkv, D, swa, scale);
  } else {
    k_dflash_attn<false><<<dim3(Hq, B, 1), 256, 0, s>>>(q, kc, vc, k_blk, v_blk, out, B, P, d_pos_ptr, kv_cap,
                                                        Hq, Hkv, D, swa, scale);
  }
}

void launch_dflash_top16(const float* logits, int rows, int V, float* tmp_vals, int32_t* tmp_ids,
                         float* out_vals, int32_t* out_ids, cudaStream_t s) {
  constexpr int kChunks = 256;
  k_dflash_top16_p1<<<dim3(kChunks, rows, 1), 256, 0, s>>>(logits, V, tmp_vals, tmp_ids);
  k_dflash_top16_p2<<<rows, 256, 0, s>>>(tmp_vals, tmp_ids, out_vals, out_ids, kChunks * 16);
}

void launch_dflash_select_chain_greedy(const int32_t* d_anchor_tok, const int32_t* cand_ids, const float* cand_unary,
                                       const float* sel_h, const __nv_bfloat16* pred_cb, const __nv_bfloat16* succ_cb,
                                       int32_t* d_out_toks, int Kd, int K_sel, int R,
                                       float softcap, bool after_correction, cudaStream_t s) {
  k_dflash_select_chain_greedy<<<1, 256, 0, s>>>(d_anchor_tok, cand_ids, cand_unary, sel_h, pred_cb, succ_cb,
                                                 d_out_toks, Kd, K_sel, R, softcap, after_correction);
}

void launch_dflash_select_chain_sampled(const int32_t* d_anchor_tok, const int32_t* cand_ids, const float* cand_unary,
                                        const float* sel_h, const __nv_bfloat16* pred_cb, const __nv_bfloat16* succ_cb,
                                        const Ink2SampleParams* d_params, int32_t* d_out_toks, float* d_out_probs,
                                        int Kd, int K_sel, int R,
                                        float softcap, bool after_correction, cudaStream_t s) {
  k_dflash_select_chain_sampled<<<1, 256, 0, s>>>(d_anchor_tok, cand_ids, cand_unary, sel_h, pred_cb, succ_cb,
                                                  d_params, d_out_toks, d_out_probs, Kd, K_sel, R,
                                                  softcap, after_correction);
}

void launch_verify_row_stats(const float* verify_logits, const int32_t* d_draft_toks, int R, int Kd, int V,
                             const Ink2SampleParams* d_params, float* d_row_max, double* d_row_sum,
                             double* d_row_draft_p, cudaStream_t s) {
  if (R <= 0) return;
  k_verify_row_stats<<<R, 512, 0, s>>>(verify_logits, d_draft_toks, R, Kd, V, d_params,
                                       d_row_max, d_row_sum, d_row_draft_p);
}

void launch_sample_residual_row(const float* row, int V, float temp, float row_max_in, double row_sum_in,
                                const int32_t* cand_ids, const float* cand_probs, int K_sel,
                                double u, int32_t* d_out_tok, cudaStream_t s) {
  k_sample_residual_row<<<1, 512, 0, s>>>(row, V, temp, row_max_in, row_sum_in, cand_ids, cand_probs, K_sel, u,
                                          d_out_tok);
}

namespace {

__device__ __forceinline__ int32_t warp_max_i32(int32_t v) {
  for (int o = 16; o > 0; o >>= 1) {
    const int32_t ov = __shfl_xor_sync(0xffffffffu, v, o);
    if (ov > v) v = ov;
  }
  return v;
}

__global__ void __launch_bounds__(256) k_verify_row_max_tiled(
    const float* __restrict__ verify_logits, int R, int V, float* __restrict__ d_tile_max) {
  __shared__ float s_wmax[8];
  const int tile = blockIdx.x, r = blockIdx.y;
  if (r >= R) return;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const float* row = verify_logits + size_t(r) * size_t(V);
  const int head = min(V, int((4u - (uint32_t(uintptr_t(row) >> 2) & 3u)) & 3u));
  const int V4 = (V - head) >> 2;
  const int b4_0 = (tile * V4) / 32;
  const int b4_1 = ((tile + 1) * V4) / 32;
  const float4* row4 = reinterpret_cast<const float4*>(row + head);

  float lmax = -INFINITY;
  if (tile == 0) {
    for (int i = tid; i < head; i += 256) {
      const float v = __ldg(row + i);
      if (isfinite(v) && v > lmax) lmax = v;
    }
  }
  for (int idx4 = b4_0 + tid; idx4 < b4_1; idx4 += 256) {
    const float4 v4 = __ldg(row4 + idx4);
    if (isfinite(v4.x) && v4.x > lmax) lmax = v4.x;
    if (isfinite(v4.y) && v4.y > lmax) lmax = v4.y;
    if (isfinite(v4.z) && v4.z > lmax) lmax = v4.z;
    if (isfinite(v4.w) && v4.w > lmax) lmax = v4.w;
  }
  if (tile == 31) {
    for (int i = head + (V4 << 2) + tid; i < V; i += 256) {
      const float v = __ldg(row + i);
      if (isfinite(v) && v > lmax) lmax = v;
    }
  }
  lmax = warp_max(lmax);
  if (lane == 0) s_wmax[warp] = lmax;
  __syncthreads();
  if (warp == 0) {
    float mv = (lane < 8) ? s_wmax[lane] : -INFINITY;
    for (int o = 4; o > 0; o >>= 1) mv = fmaxf(mv, __shfl_xor_sync(0xffffffffu, mv, o));
    if (lane == 0) d_tile_max[size_t(r) * 32 + size_t(tile)] = mv;
  }
}

__global__ void __launch_bounds__(32) k_verify_row_max_finish(
    const float* __restrict__ d_tile_max, float* __restrict__ d_row_max, int R) {
  const int r = blockIdx.x, lane = threadIdx.x & 31;
  if (r >= R) return;
  float v = d_tile_max[size_t(r) * 32 + size_t(lane)];
  v = warp_max(v);
  if (lane == 0) d_row_max[r] = v;
}

__global__ void __launch_bounds__(256) k_verify_row_sum_tiled(
    const float* __restrict__ verify_logits, const float* __restrict__ d_row_max,
    const Ink2SampleParams* __restrict__ d_params, int R, int V, double* __restrict__ d_tile_sum) {
  __shared__ double s_wsum[8];
  const int tile = blockIdx.x, r = blockIdx.y;
  if (r >= R) return;
  const float row_max = d_row_max[r];
  if (!isfinite(row_max)) {
    if (threadIdx.x == 0) d_tile_sum[size_t(r) * 32 + size_t(tile)] = 0.0;
    return;
  }
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const float inv_temp = 1.0f / d_params->temp;
  const float* row = verify_logits + size_t(r) * size_t(V);
  const int head = min(V, int((4u - (uint32_t(uintptr_t(row) >> 2) & 3u)) & 3u));
  const int V4 = (V - head) >> 2;
  const int b4_0 = (tile * V4) / 32;
  const int b4_1 = ((tile + 1) * V4) / 32;
  const float4* row4 = reinterpret_cast<const float4*>(row + head);

  double dsum = 0.0;
  if (tile == 0) {
    for (int i = tid; i < head; i += 256) {
      const float v = __ldg(row + i);
      if (isfinite(v)) dsum += double(expf((v - row_max) * inv_temp));
    }
  }
  for (int idx4 = b4_0 + tid; idx4 < b4_1; idx4 += 256) {
    const float4 v4 = __ldg(row4 + idx4);
    if (isfinite(v4.x)) dsum += double(expf((v4.x - row_max) * inv_temp));
    if (isfinite(v4.y)) dsum += double(expf((v4.y - row_max) * inv_temp));
    if (isfinite(v4.z)) dsum += double(expf((v4.z - row_max) * inv_temp));
    if (isfinite(v4.w)) dsum += double(expf((v4.w - row_max) * inv_temp));
  }
  if (tile == 31) {
    for (int i = head + (V4 << 2) + tid; i < V; i += 256) {
      const float v = __ldg(row + i);
      if (isfinite(v)) dsum += double(expf((v - row_max) * inv_temp));
    }
  }
  dsum = warp_sum_d(dsum);
  if (lane == 0) s_wsum[warp] = dsum;
  __syncthreads();
  if (warp == 0) {
    double s = (lane < 8) ? s_wsum[lane] : 0.0;
    for (int o = 4; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (lane == 0) d_tile_sum[size_t(r) * 32 + size_t(tile)] = s;
  }
}

__global__ void __launch_bounds__(32) k_verify_accept_decide(
    const float* __restrict__ verify_logits, const int32_t* __restrict__ d_draft_toks,
    const int32_t* __restrict__ df_cand_ids, const float* __restrict__ df_sparse_probs,
    const float* __restrict__ d_row_max, const double* __restrict__ d_tile_sum,
    double* __restrict__ d_row_sum, const Ink2SampleParams* __restrict__ d_params,
    double* __restrict__ d_res_u, int32_t* __restrict__ d_accept_out,
    int R, int Kd, int K_sel, int V) {
  const int lane = threadIdx.x & 31;
  for (int r = 0; r < R; ++r) {
    double s = d_tile_sum[size_t(r) * 32 + size_t(lane)];
    s = warp_sum_d(s);
    if (lane == 0) d_row_sum[r] = s;
  }
  if (lane != 0) return;

  const Ink2SampleParams prm = *d_params;
  const float inv_temp = 1.0f / prm.temp;
  int a = 0;
  for (; a < Kd; ++a) {
    const float rmax = d_row_max[a];
    const double rsum = d_row_sum[a];
    if (!(rsum > 0.0) || !isfinite(rmax)) {
      d_accept_out[0] = -1;
      return;
    }
    const int32_t dt = d_draft_toks[a];
    double dp = 0.0;
    if (dt >= 0 && dt < V) {
      const float v_dt = verify_logits[size_t(a) * size_t(V) + size_t(dt)];
      if (isfinite(v_dt)) dp = double(expf((v_dt - rmax) * inv_temp)) / rsum;
    }
    double qa = 0.0;
    const int32_t* ids = df_cand_ids + size_t(a) * size_t(K_sel);
    const float* ps = df_sparse_probs + size_t(a) * size_t(K_sel);
    for (int j = 0; j < K_sel; ++j) {
      if (ids[j] == dt) qa += double(ps[j]);
    }
    const double u_acc = d_sample_uniform(prm.seed ^ 0x9E3779B97F4A7C15ULL, prm.step_pos + a);
    if (qa > 0.0 && u_acc * qa < dp) {
      d_accept_out[1 + a] = dt;
      continue;
    }
    break;
  }
  if (!(d_row_sum[a] > 0.0) || !isfinite(d_row_max[a])) {
    d_accept_out[0] = -1;
    return;
  }
  d_accept_out[0] = a;
  *d_res_u = (a < Kd) ? d_sample_uniform(prm.seed ^ 0x517CC1B727220A95ULL, prm.step_pos + a)
                      : d_sample_uniform(prm.seed, prm.step_pos + Kd);
}

__global__ void __launch_bounds__(256) k_sample_residual_dev_p1(
    const float* __restrict__ verify_logits, const int32_t* __restrict__ df_cand_ids,
    const float* __restrict__ df_sparse_probs, const float* __restrict__ d_row_max,
    const double* __restrict__ d_row_sum, const Ink2SampleParams* __restrict__ d_params,
    const int32_t* __restrict__ d_accept_out, int Kd, int K_sel, int V,
    double* __restrict__ d_tile_sum, float* __restrict__ d_blk_v,
    int32_t* __restrict__ d_blk_i, int32_t* __restrict__ d_blk_last) {
  const int a = d_accept_out[0];
  if (a < 0) return;

  __shared__ int32_t s_uid[32];
  __shared__ double s_uq[32];
  __shared__ int s_ucnt;
  __shared__ double s_wsum[8];
  __shared__ float s_wmax[8];
  __shared__ int32_t s_wid[8];
  __shared__ int32_t s_wlast[8];

  const int b = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const float* row = verify_logits + size_t(a) * size_t(V);
  const int head = min(V, int((4u - (uint32_t(uintptr_t(row) >> 2) & 3u)) & 3u));
  const int V4 = (V - head) >> 2;
  const int b4_0 = (b * V4) / 64;
  const int b4_1 = ((b + 1) * V4) / 64;
  const int i0 = (b == 0) ? 0 : (head + (b4_0 << 2));
  const int i1 = (b == 63) ? V : (head + (b4_1 << 2));

  if (tid == 0) {
    int u_cnt = 0;
    if (a < Kd && df_cand_ids && df_sparse_probs) {
      const int k_n = (K_sel <= 32) ? K_sel : 32;
      const int32_t* ids = df_cand_ids + size_t(a) * size_t(K_sel);
      const float* ps = df_sparse_probs + size_t(a) * size_t(K_sel);
      for (int j = 0; j < k_n; ++j) {
        const int32_t cid = ids[j];
        const float cp = ps[j];
        if (cid < i0 || cid >= i1 || !isfinite(cp) || cp <= 0.0f) continue;
        int found = -1;
        for (int m = 0; m < u_cnt; ++m) {
          if (s_uid[m] == cid) {
            found = m;
            break;
          }
        }
        if (found >= 0) {
          s_uq[found] += double(cp);
        } else {
          s_uid[u_cnt] = cid;
          s_uq[u_cnt] = double(cp);
          ++u_cnt;
        }
      }
    }
    s_ucnt = u_cnt;
  }
  __syncthreads();

  const float row_max = d_row_max[a];
  const float inv_temp = 1.0f / d_params->temp;
  const bool is_residual = (a < Kd);
  const double inv_sum = (is_residual && d_row_sum[a] > 0.0) ? (1.0 / d_row_sum[a]) : 1.0;
  const int u_cnt = s_ucnt;
  const float4* row4 = reinterpret_cast<const float4*>(row + head);

  double dsum = 0.0;
  int32_t last_pos = -1;
  float best_v = -INFINITY;
  int32_t best_id = 0x7fffffff;

  auto step_elem = [&](int32_t idx, float v) {
    if (!isfinite(v)) return;
    if (v > best_v || (v == best_v && idx < best_id)) {
      best_v = v;
      best_id = idx;
    }
    double r = double(expf((v - row_max) * inv_temp)) * inv_sum;
    if (u_cnt > 0) {
      for (int m = 0; m < u_cnt; ++m) {
        if (s_uid[m] == idx) {
          r -= s_uq[m];
          break;
        }
      }
    }
    if (r > 0.0) {
      dsum += r;
      if (idx > last_pos) last_pos = idx;
    }
  };

  if (b == 0) {
    for (int i = tid; i < head; i += 256) {
      step_elem(i, __ldg(row + i));
    }
  }
  for (int idx4 = b4_0 + tid; idx4 < b4_1; idx4 += 256) {
    const float4 v4 = __ldg(row4 + idx4);
    const int32_t base = head + (idx4 << 2);
    step_elem(base + 0, v4.x);
    step_elem(base + 1, v4.y);
    step_elem(base + 2, v4.z);
    step_elem(base + 3, v4.w);
  }
  if (b == 63) {
    for (int i = head + (V4 << 2) + tid; i < V; i += 256) {
      step_elem(i, __ldg(row + i));
    }
  }

  dsum = warp_sum_d(dsum);
  last_pos = warp_max_i32(last_pos);
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, best_v, o);
    const int32_t oi = __shfl_xor_sync(0xffffffffu, best_id, o);
    if (better_cand(ov, oi, best_v, best_id)) {
      best_v = ov;
      best_id = oi;
    }
  }
  if (lane == 0) {
    s_wsum[warp] = dsum;
    s_wlast[warp] = last_pos;
    s_wmax[warp] = best_v;
    s_wid[warp] = best_id;
  }
  __syncthreads();
  if (warp == 0) {
    double s = (lane < 8) ? s_wsum[lane] : 0.0;
    int32_t lp = (lane < 8) ? s_wlast[lane] : -1;
    float mv = (lane < 8) ? s_wmax[lane] : -INFINITY;
    int32_t mi = (lane < 8) ? s_wid[lane] : 0x7fffffff;
    for (int o = 4; o > 0; o >>= 1) {
      s += __shfl_xor_sync(0xffffffffu, s, o);
      const int32_t olp = __shfl_xor_sync(0xffffffffu, lp, o);
      if (olp > lp) lp = olp;
      const float ov = __shfl_xor_sync(0xffffffffu, mv, o);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, mi, o);
      if (better_cand(ov, oi, mv, mi)) {
        mv = ov;
        mi = oi;
      }
    }
    if (lane == 0) {
      d_tile_sum[b] = s;
      d_blk_last[b] = lp;
      d_blk_v[b] = mv;
      d_blk_i[b] = mi;
    }
  }
}

__global__ void __launch_bounds__(256) k_sample_residual_dev_p2(
    const float* __restrict__ verify_logits, const int32_t* __restrict__ df_cand_ids,
    const float* __restrict__ df_sparse_probs, const float* __restrict__ d_row_max,
    const double* __restrict__ d_row_sum, const Ink2SampleParams* __restrict__ d_params,
    const double* __restrict__ d_tile_sum, const float* __restrict__ d_blk_v,
    const int32_t* __restrict__ d_blk_i, const int32_t* __restrict__ d_blk_last,
    const double* __restrict__ d_res_u, int32_t* __restrict__ d_accept_out,
    int Kd, int K_sel, int V) {
  const int a = d_accept_out[0];
  if (a < 0) return;

  __shared__ int32_t s_uid[32];
  __shared__ double s_uq[32];
  __shared__ int s_ucnt;
  __shared__ double s_tsum[256];
  __shared__ int32_t s_tlast[256];
  __shared__ int s_win_b;
  __shared__ int s_i0;
  __shared__ int s_i1;
  __shared__ double s_win_rem;
  __shared__ int32_t s_global_last;
  __shared__ int s_win_t;
  __shared__ double s_win_t_rem;

  const int tid = threadIdx.x;
  if (tid == 0) {
    double total_pos = 0.0;
    int32_t global_last = -1;
    int last_b = -1;
    float best_v = -INFINITY;
    int32_t best_id = 0x7fffffff;
    for (int b = 0; b < 64; ++b) {
      const double bs = d_tile_sum[b];
      const int32_t bl = d_blk_last[b];
      if (bl >= 0 && bs > 0.0) {
        total_pos += bs;
        if (bl > global_last) global_last = bl;
        last_b = b;
      }
      if (better_cand(d_blk_v[b], d_blk_i[b], best_v, best_id)) {
        best_v = d_blk_v[b];
        best_id = d_blk_i[b];
      }
    }
    s_global_last = (global_last >= 0) ? global_last : ((best_id == 0x7fffffff) ? -1 : best_id);
    if (!(total_pos > 0.0) || last_b < 0) {
      d_accept_out[1 + a] = (best_id == 0x7fffffff) ? -1 : best_id;
      s_win_b = -1;
    } else {
      const double target = (*d_res_u) * total_pos;
      double run = 0.0;
      int win_b = last_b;
      double win_rem = d_tile_sum[last_b];
      for (int b = 0; b < 64; ++b) {
        const double bs = d_tile_sum[b];
        if (d_blk_last[b] >= 0 && bs > 0.0) {
          if (run + bs > target) {
            win_b = b;
            win_rem = target - run;
            break;
          }
          run += bs;
        }
      }
      const float* row = verify_logits + size_t(a) * size_t(V);
      const int head = min(V, int((4u - (uint32_t(uintptr_t(row) >> 2) & 3u)) & 3u));
      const int V4 = (V - head) >> 2;
      const int b4_0 = (win_b * V4) / 64;
      const int b4_1 = ((win_b + 1) * V4) / 64;
      const int i0 = (win_b == 0) ? 0 : (head + (b4_0 << 2));
      const int i1 = (win_b == 63) ? V : (head + (b4_1 << 2));
      s_win_b = win_b;
      s_i0 = i0;
      s_i1 = i1;
      s_win_rem = win_rem;

      int u_cnt = 0;
      if (a < Kd && df_cand_ids && df_sparse_probs) {
        const int k_n = (K_sel <= 32) ? K_sel : 32;
        const int32_t* ids = df_cand_ids + size_t(a) * size_t(K_sel);
        const float* ps = df_sparse_probs + size_t(a) * size_t(K_sel);
        for (int j = 0; j < k_n; ++j) {
          const int32_t cid = ids[j];
          const float cp = ps[j];
          if (cid < i0 || cid >= i1 || !isfinite(cp) || cp <= 0.0f) continue;
          int found = -1;
          for (int m = 0; m < u_cnt; ++m) {
            if (s_uid[m] == cid) {
              found = m;
              break;
            }
          }
          if (found >= 0) {
            s_uq[found] += double(cp);
          } else {
            s_uid[u_cnt] = cid;
            s_uq[u_cnt] = double(cp);
            ++u_cnt;
          }
        }
      }
      s_ucnt = u_cnt;
    }
  }
  __syncthreads();
  if (s_win_b < 0) return;

  const int i0 = s_i0, i1 = s_i1;
  const int chunk = ((i1 - i0) + 255) / 256;
  const int t0 = i0 + tid * chunk;
  const int t1 = min(i1, t0 + chunk);
  const float row_max = d_row_max[a];
  const float inv_temp = 1.0f / d_params->temp;
  const bool is_residual = (a < Kd);
  const double inv_sum = (is_residual && d_row_sum[a] > 0.0) ? (1.0 / d_row_sum[a]) : 1.0;
  const int u_cnt = s_ucnt;
  const float* row = verify_logits + size_t(a) * size_t(V);

  auto eval_r = [&](int i) -> double {
    const float v = __ldg(row + i);
    if (!isfinite(v)) return 0.0;
    double r = double(expf((v - row_max) * inv_temp)) * inv_sum;
    if (u_cnt > 0) {
      for (int m = 0; m < u_cnt; ++m) {
        if (s_uid[m] == i) {
          r -= s_uq[m];
          break;
        }
      }
    }
    return r;
  };

  double tsum = 0.0;
  int32_t tlast = -1;
  for (int i = t0; i < t1; ++i) {
    const double r = eval_r(i);
    if (r > 0.0) {
      tsum += r;
      tlast = i;
    }
  }
  s_tsum[tid] = tsum;
  s_tlast[tid] = tlast;
  __syncthreads();

  if (tid == 0) {
    int last_valid_t = -1;
    for (int t = 0; t < 256; ++t) {
      if (s_tlast[t] >= 0 && s_tsum[t] > 0.0) last_valid_t = t;
    }
    if (last_valid_t < 0) {
      d_accept_out[1 + a] = s_global_last;
      s_win_t = -1;
    } else {
      const double target = s_win_rem;
      double pref = 0.0;
      int win_t = last_valid_t;
      double win_t_rem = s_tsum[last_valid_t];
      for (int t = 0; t < 256; ++t) {
        const double st = s_tsum[t];
        if (s_tlast[t] >= 0 && st > 0.0) {
          if (pref + st > target) {
            win_t = t;
            win_t_rem = target - pref;
            break;
          }
          pref += st;
        }
      }
      s_win_t = win_t;
      s_win_t_rem = win_t_rem;
    }
  }
  __syncthreads();

  if (tid == s_win_t) {
    const double rem = s_win_t_rem;
    double run = 0.0;
    int32_t chosen = tlast;
    for (int i = t0; i < t1; ++i) {
      const double r = eval_r(i);
      if (r > 0.0) {
        run += r;
        if (rem < run) {
          chosen = i;
          break;
        }
      }
    }
    d_accept_out[1 + a] = (chosen >= 0) ? chosen : s_global_last;
  }
}

}  // namespace

void launch_dflash_verify_accept_sample(
    const float* verify_logits, const int32_t* d_draft_toks,
    const int32_t* df_cand_ids, const float* df_sparse_probs,
    int R, int Kd, int K_sel, int V, const Ink2SampleParams* d_params,
    float* d_row_max, double* d_row_sum, float* d_tile_max, double* d_tile_sum,
    float* d_blk_v, int32_t* d_blk_i, int32_t* d_blk_last, double* d_res_u,
    int32_t* d_accept_out, cudaStream_t s) {
  if (R <= 0) return;
  k_verify_row_max_tiled<<<dim3(32, R, 1), 256, 0, s>>>(verify_logits, R, V, d_tile_max);
  k_verify_row_max_finish<<<R, 32, 0, s>>>(d_tile_max, d_row_max, R);
  k_verify_row_sum_tiled<<<dim3(32, R, 1), 256, 0, s>>>(verify_logits, d_row_max, d_params, R, V, d_tile_sum);
  k_verify_accept_decide<<<1, 32, 0, s>>>(verify_logits, d_draft_toks, df_cand_ids, df_sparse_probs,
                                          d_row_max, d_tile_sum, d_row_sum, d_params, d_res_u, d_accept_out,
                                          R, Kd, K_sel, V);
  k_sample_residual_dev_p1<<<64, 256, 0, s>>>(verify_logits, df_cand_ids, df_sparse_probs, d_row_max, d_row_sum,
                                              d_params, d_accept_out, Kd, K_sel, V, d_tile_sum,
                                              d_blk_v, d_blk_i, d_blk_last);
  k_sample_residual_dev_p2<<<1, 256, 0, s>>>(verify_logits, df_cand_ids, df_sparse_probs, d_row_max, d_row_sum,
                                             d_params, d_tile_sum, d_blk_v, d_blk_i, d_blk_last,
                                             d_res_u, d_accept_out, Kd, K_sel, V);
}

}  // namespace yskn::ink2
