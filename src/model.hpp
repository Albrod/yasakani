// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
#pragma once
#include <vector>
#include <cuda_runtime.h>
#include "format.hpp"
#include "kernels.hpp"
namespace yskn {
struct DevTensor {
  TensorDev dev{}; int bits = 6; int kmax = 6;
  uint4* frag = nullptr; uint16_t* lut8 = nullptr; float* tau = nullptr; uint64_t* tile_off = nullptr; uint8_t* tile_k = nullptr; int8_t* plan = nullptr;
  int8_t *signs_in = nullptr, *signs_out = nullptr; uint16_t* qm_in = nullptr; int m_in = 1;
  uint32_t* row_stream = nullptr; uint16_t* lut16 = nullptr; uint16_t* scale16 = nullptr;
  float* part = nullptr;
  uint4* lno = nullptr;
  int nw_big = 0;
  std::vector<std::vector<int>> tiles_by_k;
};
struct Model {
  Container c; ModelDesc cfg;
  int max_ctx = 2048, sm_count = 0;
  DevTensor upload_linear(const TensorDesc& d, int Mmax, int want_workers, int force_workers = 0, const Container* src = nullptr);
};
}
