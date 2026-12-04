// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
//
// Drop-in CUDA Runtime -> AMD ROCm HIP compatibility shim for -DYSKN_HIP=ON.
// Targets AMD RDNA 3 (gfx1100/1101/1102) and RDNA 4 (gfx1200/1201) Wave32 GPUs.
#pragma once

// ROCm 7 declares __activemask, __syncwarp and the __shfl_*_sync family itself (opt-out); this shim defines its own (32-bit masks,
// as CUDA), so the ROCm ones are turned off. ROCm 6.x only declares them on request, so this changes nothing there.
#ifndef HIP_DISABLE_WARP_SYNC_BUILTINS
#define HIP_DISABLE_WARP_SYNC_BUILTINS 1
#endif
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <cstring>

// Types
using cudaError_t = hipError_t;
using cudaStream_t = hipStream_t;
using cudaEvent_t = hipEvent_t;
using cudaGraph_t = hipGraph_t;
using cudaGraphExec_t = hipGraphExec_t;
using cudaGraphNode_t = hipGraphNode_t;
using cudaDeviceProp = hipDeviceProp_t;
using cudaFuncAttributes = hipFuncAttributes;
using cudaMemcpyKind = hipMemcpyKind;
using cudaStreamCaptureMode = hipStreamCaptureMode;
using cudaStreamCaptureStatus = hipStreamCaptureStatus;
using cudaPointerAttributes = hipPointerAttribute_t;

// Error codes
#define cudaSuccess                         hipSuccess
#define cudaErrorMemoryAllocation           hipErrorMemoryAllocation
#define cudaErrorInvalidValue               hipErrorInvalidValue
#define cudaErrorNotReady                   hipErrorNotReady
#define cudaErrorPeerAccessAlreadyEnabled   hipErrorPeerAccessAlreadyEnabled
#define cudaErrorNoDevice                   hipErrorNoDevice
#define cudaErrorInsufficientDriver         hipErrorInsufficientDriver
#define cudaErrorUnknown                    hipErrorUnknown

// Memcpy kinds
#define cudaMemcpyHostToHost                hipMemcpyHostToHost
#define cudaMemcpyHostToDevice              hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost              hipMemcpyDeviceToHost
#define cudaMemcpyDeviceToDevice            hipMemcpyDeviceToDevice
#define cudaMemcpyDefault                   hipMemcpyDefault

// Flags
#define cudaStreamDefault                   hipStreamDefault
#define cudaStreamNonBlocking               hipStreamNonBlocking
#define cudaEventDefault                    hipEventDefault
#define cudaEventDisableTiming              hipEventDisableTiming
#define cudaEventBlockingSync               hipEventBlockingSync
#define cudaHostAllocDefault                hipHostMallocDefault
#define cudaHostAllocPortable               hipHostMallocPortable
#define cudaHostAllocMapped                 hipHostMallocMapped
#define cudaHostAllocWriteCombined          hipHostMallocWriteCombined
#define cudaStreamCaptureModeGlobal         hipStreamCaptureModeGlobal
#define cudaStreamCaptureModeThreadLocal    hipStreamCaptureModeThreadLocal
#define cudaStreamCaptureModeRelaxed        hipStreamCaptureModeRelaxed
#define cudaStreamCaptureStatusNone         hipStreamCaptureStatusNone
#define cudaStreamCaptureStatusActive       hipStreamCaptureStatusActive
#define cudaFuncAttributeMaxDynamicSharedMemorySize hipFuncAttributeMaxDynamicSharedMemorySize
#define cudaFuncAttributePreferredSharedMemoryCarveout hipFuncAttributePreferredSharedMemoryCarveout

// Device attributes
#define cudaDevAttrComputeCapabilityMajor   hipDeviceAttributeComputeCapabilityMajor
#define cudaDevAttrComputeCapabilityMinor   hipDeviceAttributeComputeCapabilityMinor
#define cudaDevAttrMultiProcessorCount      hipDeviceAttributeMultiprocessorCount
#define cudaDevAttrMaxSharedMemoryPerBlockOptin hipDeviceAttributeMaxSharedMemoryPerBlock
#define cudaDevAttrCanMapHostMemory         hipDeviceAttributeCanMapHostMemory
#define cudaDevAttrWarpSize                 hipDeviceAttributeWarpSize
#define cudaDevAttrPciBusId                 hipDeviceAttributePciBusId
#define cudaDevAttrPciDeviceId              hipDeviceAttributePciDeviceId
#define cudaDevAttrPciDomainId              hipDeviceAttributePciDomainId

// Runtime API wrappers
inline cudaError_t cudaGetDeviceCount(int* n) { return hipGetDeviceCount(n); }
inline cudaError_t cudaSetDevice(int d) { return hipSetDevice(d); }
inline cudaError_t cudaGetDevice(int* d) { return hipGetDevice(d); }
inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp* p, int d) { return hipGetDeviceProperties(p, d); }
inline cudaError_t cudaDeviceGetAttribute(int* v, hipDeviceAttribute_t attr, int d) { return hipDeviceGetAttribute(v, attr, d); }
inline cudaError_t cudaDeviceGetStreamPriorityRange(int* lo, int* hi) { return hipDeviceGetStreamPriorityRange(lo, hi); }
inline cudaError_t cudaDeviceSynchronize() { return hipDeviceSynchronize(); }
inline cudaError_t cudaDeviceReset() { return hipDeviceReset(); }
inline cudaError_t cudaMemGetInfo(size_t* f, size_t* t) { return hipMemGetInfo(f, t); }
inline cudaError_t cudaDriverGetVersion(int* v) { return hipDriverGetVersion(v); }
inline cudaError_t cudaRuntimeGetVersion(int* v) { return hipRuntimeGetVersion(v); }
inline cudaError_t cudaGetLastError() { return hipGetLastError(); }
inline cudaError_t cudaPeekAtLastError() { return hipPeekAtLastError(); }
inline const char* cudaGetErrorString(cudaError_t e) { return hipGetErrorString(e); }
inline const char* cudaGetErrorName(cudaError_t e) { return hipGetErrorName(e); }

template <typename T>
inline cudaError_t cudaMalloc(T** p, size_t n) { return hipMalloc(reinterpret_cast<void**>(p), n); }
inline cudaError_t cudaFree(void* p) { return hipFree(p); }
template <typename T>
inline cudaError_t cudaMallocHost(T** p, size_t n) { return hipHostMalloc(reinterpret_cast<void**>(p), n, hipHostMallocDefault); }
template <typename T>
inline cudaError_t cudaHostAlloc(T** p, size_t n, unsigned flags) { return hipHostMalloc(reinterpret_cast<void**>(p), n, flags); }
inline cudaError_t cudaFreeHost(void* p) { return hipHostFree(p); }
template <typename T>
inline cudaError_t cudaHostGetDevicePointer(T** dp, void* hp, unsigned flags) {
  return hipHostGetDevicePointer(reinterpret_cast<void**>(dp), hp, flags);
}
inline cudaError_t cudaHostRegister(void* p, size_t n, unsigned flags) { return hipHostRegister(p, n, flags); }
inline cudaError_t cudaHostUnregister(void* p) { return hipHostUnregister(p); }
inline cudaError_t cudaMemset(void* p, int v, size_t n) { return hipMemset(p, v, n); }
inline cudaError_t cudaMemsetAsync(void* p, int v, size_t n, cudaStream_t s = 0) { return hipMemsetAsync(p, v, n, s); }
inline cudaError_t cudaMemcpy(void* d, const void* s, size_t n, cudaMemcpyKind k) { return hipMemcpy(d, s, n, k); }
inline cudaError_t cudaMemcpyAsync(void* d, const void* s, size_t n, cudaMemcpyKind k, cudaStream_t st = 0) {
  return hipMemcpyAsync(d, s, n, k, st);
}
inline cudaError_t cudaMemcpy2DAsync(void* d, size_t dp, const void* s, size_t sp, size_t w, size_t h, cudaMemcpyKind k, cudaStream_t st = 0) {
  return hipMemcpy2DAsync(d, dp, s, sp, w, h, k, st);
}
inline cudaError_t cudaMemcpyPeer(void* d, int dd, const void* s, int sd, size_t n) { return hipMemcpyPeer(d, dd, s, sd, n); }
inline cudaError_t cudaMemcpyPeerAsync(void* d, int dd, const void* s, int sd, size_t n, cudaStream_t st = 0) {
  return hipMemcpyPeerAsync(d, dd, s, sd, n, st);
}
#define cudaMemcpyToSymbolAsync hipMemcpyToSymbolAsync
#define cudaMemcpyToSymbol      hipMemcpyToSymbol

inline cudaError_t cudaDeviceCanAccessPeer(int* ok, int d, int peer) { return hipDeviceCanAccessPeer(ok, d, peer); }
inline cudaError_t cudaDeviceEnablePeerAccess(int peer, unsigned flags) { return hipDeviceEnablePeerAccess(peer, flags); }
inline cudaError_t cudaDeviceDisablePeerAccess(int peer) { return hipDeviceDisablePeerAccess(peer); }

inline cudaError_t cudaStreamCreate(cudaStream_t* s) { return hipStreamCreate(s); }
inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t* s, unsigned f) { return hipStreamCreateWithFlags(s, f); }
inline cudaError_t cudaStreamCreateWithPriority(cudaStream_t* s, unsigned f, int prio) {
  return hipStreamCreateWithPriority(s, f, prio);
}
inline cudaError_t cudaStreamDestroy(cudaStream_t s) { return hipStreamDestroy(s); }
inline cudaError_t cudaStreamSynchronize(cudaStream_t s) { return hipStreamSynchronize(s); }
inline cudaError_t cudaStreamQuery(cudaStream_t s) { return hipStreamQuery(s); }
inline cudaError_t cudaStreamWaitEvent(cudaStream_t s, cudaEvent_t e, unsigned f = 0) { return hipStreamWaitEvent(s, e, f); }
inline cudaError_t cudaStreamBeginCapture(cudaStream_t s, cudaStreamCaptureMode m) { return hipStreamBeginCapture(s, m); }
inline cudaError_t cudaStreamEndCapture(cudaStream_t s, cudaGraph_t* g) { return hipStreamEndCapture(s, g); }
inline cudaError_t cudaStreamIsCapturing(cudaStream_t s, cudaStreamCaptureStatus* st) { return hipStreamIsCapturing(s, st); }

inline cudaError_t cudaEventCreate(cudaEvent_t* e) { return hipEventCreate(e); }
inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t* e, unsigned f) { return hipEventCreateWithFlags(e, f); }
inline cudaError_t cudaEventDestroy(cudaEvent_t e) { return hipEventDestroy(e); }
inline cudaError_t cudaEventRecord(cudaEvent_t e, cudaStream_t s = 0) { return hipEventRecord(e, s); }
inline cudaError_t cudaEventSynchronize(cudaEvent_t e) { return hipEventSynchronize(e); }
inline cudaError_t cudaEventQuery(cudaEvent_t e) { return hipEventQuery(e); }
inline cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t a, cudaEvent_t b) { return hipEventElapsedTime(ms, a, b); }

inline cudaError_t cudaGraphDestroy(cudaGraph_t g) { return hipGraphDestroy(g); }
inline cudaError_t cudaGraphExecDestroy(cudaGraphExec_t ge) { return hipGraphExecDestroy(ge); }
inline cudaError_t cudaGraphLaunch(cudaGraphExec_t ge, cudaStream_t s) { return hipGraphLaunch(ge, s); }
inline cudaError_t cudaGraphInstantiate(cudaGraphExec_t* ge, cudaGraph_t g, unsigned long long flags = 0) {
  return hipGraphInstantiateWithFlags(ge, g, flags);
}
inline cudaError_t cudaGraphInstantiate(cudaGraphExec_t* ge, cudaGraph_t g, cudaGraphNode_t* err, char* log, size_t cap) {
  return hipGraphInstantiate(ge, g, err, log, cap);
}

template <typename F>
inline cudaError_t cudaFuncGetAttributes(cudaFuncAttributes* attr, F fn) {
  return hipFuncGetAttributes(attr, reinterpret_cast<const void*>(fn));
}
template <typename F>
inline cudaError_t cudaFuncSetAttribute(F fn, hipFuncAttribute attr, int val) {
  return hipFuncSetAttribute(reinterpret_cast<const void*>(fn), attr, val);
}
template <typename F>
inline cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessor(int* n, F fn, int bs, size_t smem) {
  return hipOccupancyMaxActiveBlocksPerMultiprocessor(n, reinterpret_cast<const void*>(fn), bs, smem);
}

// Device-side CUDA -> AMD RDNA 3/4 Wave32 intrinsic mappings (visible in both host and device passes of clang -x hip)
#if defined(__HIPCC__)

template <typename T>
__device__ __forceinline__ T __ldg(const T* ptr) { return *ptr; }

template <typename T>
__device__ __forceinline__ T __ldcg(const T* ptr) { return *ptr; }

template <typename T>
__device__ __forceinline__ T __ldcs(const T* ptr) { return *ptr; }

template <typename T>
__device__ __forceinline__ void __stcg(T* ptr, T val) { *ptr = val; }

__device__ __forceinline__ void __syncwarp(unsigned /*mask*/ = 0xffffffffu) {
#if defined(__HIP_DEVICE_COMPILE__)
  __builtin_amdgcn_wave_barrier();
#endif
}

__device__ __forceinline__ unsigned __activemask() {
  return static_cast<unsigned>(__ballot(1));
}

template <typename T>
__device__ __forceinline__ T __shfl_sync(unsigned /*mask*/, T v, int srcLane, int width = 32) {
  return __shfl(v, srcLane, width);
}
template <typename T>
__device__ __forceinline__ T __shfl_xor_sync(unsigned /*mask*/, T v, int laneMask, int width = 32) {
  return __shfl_xor(v, laneMask, width);
}
template <typename T>
__device__ __forceinline__ T __shfl_down_sync(unsigned /*mask*/, T v, unsigned delta, int width = 32) {
  return __shfl_down(v, delta, width);
}
template <typename T>
__device__ __forceinline__ T __shfl_up_sync(unsigned /*mask*/, T v, unsigned delta, int width = 32) {
  return __shfl_up(v, delta, width);
}
__device__ __forceinline__ int __any_sync(unsigned /*mask*/, int pred) { return __any(pred); }
__device__ __forceinline__ int __all_sync(unsigned /*mask*/, int pred) { return __all(pred); }
__device__ __forceinline__ unsigned __ballot_sync(unsigned /*mask*/, int pred) {
  return static_cast<unsigned>(__ballot(pred));
}

// Native AMD RDNA 3/4 INT8x4 signed dot-product (v_dot4_i32_iu8)
__device__ __forceinline__ int __dp4a(int a, int b, int c) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || \
    defined(__gfx1200__) || defined(__gfx1201__)
  return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#elif defined(__gfx906__) || defined(__gfx908__) || defined(__gfx90a__) || defined(__gfx942__)
  return __builtin_amdgcn_sdot4(a, b, c, false);
#else
  int s = c;
  s += static_cast<int>(static_cast<signed char>(a & 0xFF)) * static_cast<int>(static_cast<signed char>(b & 0xFF));
  s += static_cast<int>(static_cast<signed char>((a >> 8) & 0xFF)) * static_cast<int>(static_cast<signed char>((b >> 8) & 0xFF));
  s += static_cast<int>(static_cast<signed char>((a >> 16) & 0xFF)) * static_cast<int>(static_cast<signed char>((b >> 16) & 0xFF));
  s += static_cast<int>(static_cast<signed char>((a >> 24) & 0xFF)) * static_cast<int>(static_cast<signed char>((b >> 24) & 0xFF));
  return s;
#endif
}

__device__ __forceinline__ size_t __cvta_generic_to_shared(const void* ptr) {
  return reinterpret_cast<size_t>(ptr);
}

#define __grid_constant__

__device__ __forceinline__ void __trap() {
#if defined(__HIP_DEVICE_COMPILE__)
  __builtin_trap();
#endif
}

__device__ __forceinline__ void __nanosleep(unsigned ns) {
#if defined(__HIP_DEVICE_COMPILE__)
  (void)ns;
  __builtin_amdgcn_s_sleep(1);
#else
  (void)ns;
#endif
}

#endif  // __HIPCC__
