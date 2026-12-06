// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
//
// AMD HIP versions of the PTX load / store / PDL helpers of src/qwen4/q4_quant_dev.cuh (included there under __HIP_PLATFORM_AMD__).
// Streaming weight loads are non-temporal; "cg" loads (data other blocks of the same kernel wrote) are device-coherent atomics;
// "ca" loads are plain loads. Programmatic dependent launch does not exist on AMD: the trigger and wait are empty and
// q4_pdl_mask() returns 0 (the compute capability is reported as 8.x for the Qwen4 engine, src/hip/qwen4/q4_hip.h).
template <typename T> __device__ __forceinline__ T q4_hip_nt(const T* p) { return __builtin_nontemporal_load(p); }
template <typename T> __device__ __forceinline__ T q4_hip_coh(const T* p) {
  return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
__device__ __forceinline__ uint4 q4_ldl2pf_u4(const uint4* p) {
  const unsigned* q = reinterpret_cast<const unsigned*>(p);
  return make_uint4(q4_hip_nt(q), q4_hip_nt(q + 1), q4_hip_nt(q + 2), q4_hip_nt(q + 3));
}
__device__ __forceinline__ int4 q4_ldl2pf_i4(const int4* p) {
  const int* q = reinterpret_cast<const int*>(p);
  return make_int4(q4_hip_nt(q), q4_hip_nt(q + 1), q4_hip_nt(q + 2), q4_hip_nt(q + 3));
}
__device__ __forceinline__ uint4 q4_ldcs_u4(const uint4* p) { return q4_ldl2pf_u4(p); }
__device__ __forceinline__ int4 q4_ldcs_i4(const int4* p) { return q4_ldl2pf_i4(p); }
__device__ __forceinline__ uint2 q4_ldcs_u2(const uint2* p) {
  const unsigned* q = reinterpret_cast<const unsigned*>(p);
  return make_uint2(q4_hip_nt(q), q4_hip_nt(q + 1));
}
__device__ __forceinline__ uint32_t q4_ldl2pf_u32(const uint32_t* p) { return q4_hip_nt(p); }
__device__ __forceinline__ float q4_ldl2pf_f32(const float* p) { return q4_hip_nt(p); }
__device__ __forceinline__ void q4_stcs_f32(float* p, float v) { __builtin_nontemporal_store(v, p); }
__device__ __forceinline__ uint16_t q4_ldcs_u16(const uint16_t* p) { return *p; }
__device__ __forceinline__ uint8_t q4_ldcs_u8(const uint8_t* p) { return *p; }
__device__ __forceinline__ uint4 q4_ldca_u4(const uint4* p) { return *p; }
__device__ __forceinline__ float4 q4_ldca_f4(const float4* p) { return *p; }
__device__ __forceinline__ float q4_ldca_f32(const float* p) { return *p; }
__device__ __forceinline__ uint32_t q4_ldca_u32(const uint32_t* p) { return *p; }
__device__ __forceinline__ int32_t q4_ldca_i32(const int32_t* p) { return *p; }
__device__ __forceinline__ uint64_t q4_ldca_u64(const uint64_t* p) { return *p; }
__device__ __forceinline__ int4 q4_ldca_i4(const int4* p) { return *p; }
__device__ __forceinline__ float q4_ldcg_f32(const float* p) { return q4_hip_coh(p); }
__device__ __forceinline__ uint32_t q4_ldcg_u32(const uint32_t* p) { return q4_hip_coh(p); }
__device__ __forceinline__ int32_t q4_ldcg_i32(const int32_t* p) { return q4_hip_coh(p); }
__device__ __forceinline__ float4 q4_ldcg_f4(const float4* p) {
  const float* q = reinterpret_cast<const float*>(p);
  return make_float4(q4_hip_coh(q), q4_hip_coh(q + 1), q4_hip_coh(q + 2), q4_hip_coh(q + 3));
}
__device__ __forceinline__ void q4_pdl_trigger() {}
__device__ __forceinline__ void q4_pdl_wait() {}
// 0.6.5 helpers: evict-first / read-only loads map to non-temporal and plain loads on RDNA 4.
__device__ __forceinline__ uint4 q4_ld_evict_u4(const uint4* p) { return q4_ldl2pf_u4(p); }
__device__ __forceinline__ uint2 q4_ld_evict_u2(const uint2* p) { return q4_ldcs_u2(p); }
__device__ __forceinline__ uint32_t q4_ld_evict_u32(const uint32_t* p) { return q4_hip_nt(reinterpret_cast<const unsigned*>(p)); }
__device__ __forceinline__ float2 q4_ldca_f2(const float2* p) { return *p; }
__device__ __forceinline__ float4 q4_ldro_f4(const float4* p) { return __ldg(p); }
__device__ __forceinline__ int32_t q4_ldro_s8(const int8_t* p) { return static_cast<int32_t>(__ldg(p)); }
__device__ __forceinline__ float q4_apply_sign_bit(float v, uint32_t mask, int i) {
  const uint32_t flip = (mask << (31 - i)) & 0x80000000u;
  return __uint_as_float(__float_as_uint(v) ^ flip);
}
__device__ __forceinline__ uint32_t q4_load_sign16_mask(const int8_t* __restrict__ sp, int lane) {
  if (!sp) return 0u;
  uint32_t mask = 0u;
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int32_t s = q4_ldro_s8(sp + lane + 32 * i);
    mask |= (static_cast<uint32_t>(s) >> 31) << i;
  }
  return mask;
}
__device__ __forceinline__ uint4 q4_transpose4x4_u4(uint4 v, int tig) {
  const bool p = (tig & 1) != 0;
  const uint32_t e0 = __shfl_xor_sync(0xffffffffu, p ? v.x : v.y, 1);
  const uint32_t e1 = __shfl_xor_sync(0xffffffffu, p ? v.z : v.w, 1);
  const uint32_t a = p ? e0 : v.x;
  const uint32_t b = p ? v.y : e0;
  const uint32_t c = p ? e1 : v.z;
  const uint32_t d = p ? v.w : e1;
  const bool q = (tig & 2) != 0;
  const uint32_t f0 = __shfl_xor_sync(0xffffffffu, q ? a : c, 2);
  const uint32_t f1 = __shfl_xor_sync(0xffffffffu, q ? b : d, 2);
  return make_uint4(q ? f0 : a, q ? f1 : b, q ? c : f0, q ? d : f1);
}
