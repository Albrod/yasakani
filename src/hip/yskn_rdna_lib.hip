// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
// ============================================================================
// yskn_rdna_lib.hip — AMD ROCm/HIP RDNA 3 (gfx1100) & RDNA 4 (gfx1201)
//                     Shared Library Entry Points & Device Discovery
//
// Builds cleanly with:
//   /opt/rocm/bin/hipcc -O3 -shared -fPIC --offload-arch=gfx1100 --offload-arch=gfx1201 \
//     yskn_rdna_lib.hip -o libyskn_rdna_hip.so
// ============================================================================
#include "yskn_rdna_kernels.hpp"
#include <cstdio>
#include <cstring>

using namespace yskn_rdna;
using namespace yskn_gpu;

template <int K>
static void dispatch_lnord_rdna_k(const RdnaGemvArgs& P, Stream_t st) {
  const int ctas = (P.t.N / 16 + R_UW - 1) / R_UW;
  const dim3 grid(ctas, P.t.n_workers), block(R_UW * 32);
  const bool xsm = (P.xsum != 0);
  if (P.M == 1) {
    if (xsm) lnord_rdna_dp4a_kernel<K, 1, true><<<grid, block, 0, st>>>(P);
    else     lnord_rdna_dp4a_kernel<K, 1, false><<<grid, block, 0, st>>>(P);
  } else if (P.M <= 4) {
    if (xsm) lnord_rdna_dp4a_kernel<K, 4, true><<<grid, block, 0, st>>>(P);
    else     lnord_rdna_dp4a_kernel<K, 4, false><<<grid, block, 0, st>>>(P);
  } else if (P.M <= 16) {
    if (xsm) lnord_rdna_wmma_kernel<K, 16, true><<<grid, block, 0, st>>>(P);
    else     lnord_rdna_wmma_kernel<K, 16, false><<<grid, block, 0, st>>>(P);
  } else {
    if (xsm) lnord_rdna_wmma_kernel<K, 32, true><<<grid, block, 0, st>>>(P);
    else     lnord_rdna_wmma_kernel<K, 32, false><<<grid, block, 0, st>>>(P);
  }
}

extern "C" {

struct YsknHipDeviceInfo {
  int  device_id;
  int  wave_size;
  int  cu_count;
  int  lds_bytes;
  int  is_rdna3;
  int  is_rdna4;
  int  tp2_p2p_ok;
  long long vram_bytes;
  char name[128];
  char gcn_arch[64];
};

int yskn_hip_device_info(int dev, YsknHipDeviceInfo* out) {
  if (!out) return -1;
  std::memset(out, 0, sizeof(*out));
  out->device_id = dev;
#if YSKN_HIP
  hipDeviceProp_t prop{};
  if (hipGetDeviceProperties(&prop, dev) != hipSuccess) return -2;
  out->wave_size  = prop.warpSize;
  out->cu_count   = prop.multiProcessorCount;
  out->lds_bytes  = static_cast<int>(prop.sharedMemPerBlock);
  out->vram_bytes = static_cast<long long>(prop.totalGlobalMem);
  std::strncpy(out->name, prop.name, sizeof(out->name) - 1);
  std::strncpy(out->gcn_arch, prop.gcnArchName, sizeof(out->gcn_arch) - 1);
  out->is_rdna3 = (std::strncmp(prop.gcnArchName, "gfx11", 5) == 0) ? 1 : 0;
  out->is_rdna4 = (std::strncmp(prop.gcnArchName, "gfx12", 5) == 0) ? 1 : 0;
  int ndev = 0;
  if (hipGetDeviceCount(&ndev) == hipSuccess && ndev >= 2) {
    int p2p = 0;
    if (hipDeviceCanAccessPeer(&p2p, dev, dev ^ 1) == hipSuccess) out->tp2_p2p_ok = p2p;
  }
  return 0;
#else
  cudaDeviceProp prop{};
  if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) return -2;
  out->wave_size  = prop.warpSize;
  out->cu_count   = prop.multiProcessorCount;
  out->lds_bytes  = static_cast<int>(prop.sharedMemPerBlock);
  out->vram_bytes = static_cast<long long>(prop.totalGlobalMem);
  std::strncpy(out->name, prop.name, sizeof(out->name) - 1);
  std::snprintf(out->gcn_arch, sizeof(out->gcn_arch), "sm_%d%d", prop.major, prop.minor);
  return 0;
#endif
}

int yskn_rdna_launch_lnord(const RdnaGemvArgs* P, Stream_t st) {
  if (!P) return -1;
  switch (P->t.k_bits) {
    case 4:  dispatch_lnord_rdna_k<4>(*P, st);  return 0;
    case 6:  dispatch_lnord_rdna_k<6>(*P, st);  return 0;
    case 8:  dispatch_lnord_rdna_k<8>(*P, st);  return 0;
    case 10: dispatch_lnord_rdna_k<10>(*P, st); return 0;
    default: return -2;
  }
}

int yskn_rdna_launch_g6(const RdnaG6Args* P, int exact, Stream_t st) {
  if (!P) return -1;
  const dim3 grid((P->N + G6R_BN - 1) / G6R_BN, (P->M + G6R_BM - 1) / G6R_BM);
  if (exact) g6_rdna_wmma_kernel<true><<<grid, dim3(256), G6R_SMEM, st>>>(*P);
  else       g6_rdna_wmma_kernel<false><<<grid, dim3(256), G6R_SMEM, st>>>(*P);
  return 0;
}

int yskn_rdna_launch_rotg4_decode(const RdnaRotG4DecodeArgs* A, Stream_t st) {
  if (!A) return -1;
  const int kvh_n = (A->tp == 2) ? 2 : 4;
  rotg4_rdna_decode_kernel<<<dim3(A->M, A->splits, kvh_n), dim3(192), 0, st>>>(*A);
  return 0;
}

int yskn_rdna_launch_rotg4_fa2(const RdnaRotG4Fa2Args* A, Stream_t st) {
  if (!A) return -1;
  const int kvh_n = (A->tp == 2) ? 2 : 4;
  rotg4_rdna_fa2_kernel<<<dim3((A->M + 7) / 8, 1, kvh_n), dim3(192), RDNA_FA2_SMEM, st>>>(*A);
  return 0;
}

int yskn_rdna_launch_tp2_allreduce_i64(long long* p0, long long* p1, long long* d0, long long* d1, int total, Stream_t st) {
  tp2_rdna_allreduce_i64_exact_kernel<<<(total + 255) / 256, 256, 0, st>>>(p0, p1, d0, d1, total);
  return 0;
}

int yskn_rdna_launch_tp2_amax_merge(const float* a0, const float* a1, float* d0, float* d1, int M, int G, Stream_t st) {
  tp2_rdna_amax_merge_kernel<<<(M + 63) / 64, 64, 0, st>>>(a0, a1, d0, d1, M, G);
  return 0;
}

int yskn_rdna_launch_tp2_merge_argmax(const float* v0, const int* i0, const float* v1, const int* i1, int* out, int M, Stream_t st) {
  tp2_rdna_merge_argmax_kernel<<<(M + 63) / 64, 64, 0, st>>>(v0, i0, v1, i1, out, M);
  return 0;
}

int yskn_rdna_launch_ink2_dp4a(const RdnaInk2GemvArgs* A, Stream_t st) {
  if (!A) return -1;
  ink2_rdna_pgemvc_dp4a_kernel<<<dim3((A->N + 7) / 8, A->M), dim3(256), 0, st>>>(*A);
  return 0;
}

} // extern "C"
