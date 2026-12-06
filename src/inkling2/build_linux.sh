#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
# Builds libyskn_inkling2.so (Linux CUDA or AMD ROCm HIP; ZERO cuBLAS / ZERO rocBLAS / ZERO hipBLAS).
#   INK2_HIP       1 = build AMD ROCm HIP library (uses ROCM_PATH / /opt/rocm, INK2_HIP_ARCH default gfx1201)
#   INK2_ARCHS     nvcc -gencode list (default: sm_86, sm_89, sm_120 + PTX; supports sm_70 Volta V100)
#   INK2_NVFP4_TC  1 = also build RTX 50-only NVFP4 tensor-core prompt products (ink2_nvfp4.cu, sm_120a)
#   INK2_OUT       output directory (default: ../../build/inkling2)
#   CUDA_HOME      CUDA toolkit root (default: /usr/local/cuda)
#   ROCM_PATH      ROCm installation root when INK2_HIP=1 (default: /opt/rocm)
#   NVCC_EXTRA     extra nvcc flags (e.g. --ptxas-options=-v)
set -euo pipefail
cd "$(dirname "$0")"
OUT=${INK2_OUT:-../../build/inkling2}
mkdir -p "$OUT/obj"
rm -f "$OUT"/obj/*.o

HOST_SRCS=(ink2_engine.cpp ink2_selftest.cpp ink2_host_stub_linux.cpp ink2_tree.cpp ink2_dflash2.cpp ink2_accept.cpp ink2_loader.cpp)

if [ "${INK2_HIP:-0}" = 1 ]; then
  ROCM_ROOT="${ROCM_PATH:-/opt/rocm}"
  HIP_ARCH="${INK2_HIP_ARCH:-gfx1201}"
  HIP_CXX="${HIP_CXX:-}"
  if [ -z "$HIP_CXX" ]; then
    if [ -x "$ROCM_ROOT/lib/llvm/bin/clang++" ]; then
      HIP_CXX="$ROCM_ROOT/lib/llvm/bin/clang++"
    elif [ -x "$ROCM_ROOT/llvm/bin/clang++" ]; then
      HIP_CXX="$ROCM_ROOT/llvm/bin/clang++"
    else
      HIP_CXX="${ROCM_ROOT}/bin/hipcc"
    fi
  fi
  COMPAT_HDR="$(pwd)/../hip/compat/cuda_runtime.h"
  HIP_DEFS=(-D__HIP_PLATFORM_AMD__=1 -DYSKN_HIP=1 -DINK2_WITH_CUDA=1 -DINK2_WITH_VISION=1 -DINK2_WITH_STEER=1)
  if [[ "$HIP_ARCH" == gfx120* ]]; then
    HIP_DEFS+=(-DYSKN_HIP_RDNA4=1)
  fi
  HIP_INC=(-I../hip/compat -I. -I.. -I../../third_party -I"$ROCM_ROOT/include")
  HIP_GPU_COMMON=(-x hip "--rocm-path=$ROCM_ROOT" "--offload-arch=$HIP_ARCH" -include "$COMPAT_HDR" -std=c++17 -fPIC -fvisibility=hidden -Wno-unused-result "${HIP_DEFS[@]}" "${HIP_INC[@]}")

  "$HIP_CXX" "${HIP_GPU_COMMON[@]}" -O3 -ffp-contract=off -c ink2_cuda.cu         -o "$OUT/obj/ink2_cuda.o"
  "$HIP_CXX" "${HIP_GPU_COMMON[@]}" -O3 -ffp-contract=off -c ink2_micro.cu        -o "$OUT/obj/ink2_micro.o"
  "$HIP_CXX" "${HIP_GPU_COMMON[@]}" -O3 -ffp-contract=off -c ink2_vision.cu       -o "$OUT/obj/ink2_vision.o"
  "$HIP_CXX" "${HIP_GPU_COMMON[@]}" -O3 -ffp-contract=off -c ink2_tree.cu         -o "$OUT/obj/ink2_tree_gpu.o"
  "$HIP_CXX" "${HIP_GPU_COMMON[@]}" -O3 -ffp-contract=off -c ../core/steer_hook.cu -o "$OUT/obj/steer_hook.o"
  "$HIP_CXX" "${HIP_GPU_COMMON[@]}" -O3                   -c ink2_fast.cu         -o "$OUT/obj/ink2_fast.o"

  for src in "${HOST_SRCS[@]}"; do
    base="${src%.cpp}"
    "$HIP_CXX" -std=c++17 -O2 -fPIC -fvisibility=hidden -ffp-contract=off -Wno-unused-result \
      -include "$COMPAT_HDR" "${HIP_DEFS[@]}" "${HIP_INC[@]}" -c "$src" -o "$OUT/obj/${base}.o"
  done

  "$HIP_CXX" -shared "--rocm-path=$ROCM_ROOT" --hip-link "--offload-arch=$HIP_ARCH" \
    -L"$ROCM_ROOT/lib" "-Wl,-rpath,$ROCM_ROOT/lib" \
    -o "$OUT/libyskn_inkling2.so" "$OUT"/obj/*.o -lamdhip64 -lpthread -ldl -lrt
  echo "built $OUT/libyskn_inkling2.so (ROCm HIP $HIP_ARCH)"
  exit 0
fi

ARCHS=${INK2_ARCHS:-"-gencode arch=compute_86,code=sm_86
  -gencode arch=compute_89,code=sm_89
  -gencode arch=compute_120,code=[sm_120,compute_120]"}
CX="-std=c++17 -O2 -fPIC -fvisibility=hidden -ffp-contract=off -I.. -I../../third_party"
NVX="-std=c++17 -I.. -I../../third_party -Xcompiler -fPIC,-fvisibility=hidden ${NVCC_EXTRA:-}"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
CUDA_INC="$CUDA_HOME/include"
NVCC="${NVCC:-$CUDA_HOME/bin/nvcc}"
if [ ! -x "$NVCC" ]; then NVCC=nvcc; fi

TC=""
if [ "${INK2_NVFP4_TC:-0}" = 1 ]; then
  "$NVCC" -c -O3 -gencode arch=compute_120a,code=sm_120a -fmad=false $NVX \
       ink2_nvfp4.cu -o "$OUT/obj/ink2_nvfp4.o"
  TC="-DINK2_WITH_NVFP4_TC"
fi

"$NVCC" -c -O3 $ARCHS -fmad=false $NVX $TC ink2_cuda.cu         -o "$OUT/obj/ink2_cuda.o"
"$NVCC" -c -O3 $ARCHS -fmad=false $NVX     ink2_micro.cu        -o "$OUT/obj/ink2_micro.o"
"$NVCC" -c -O3 $ARCHS -fmad=false $NVX $TC ink2_vision.cu       -o "$OUT/obj/ink2_vision.o"
"$NVCC" -c -O3 $ARCHS -fmad=false $NVX -DINK2_WITH_CUDA ink2_tree.cu -o "$OUT/obj/ink2_tree_gpu.o"
"$NVCC" -c -O3 $ARCHS -fmad=false $NVX     ../core/steer_hook.cu -o "$OUT/obj/steer_hook.o"
"$NVCC" -c -O3 $ARCHS $NVX                 ink2_fast.cu         -o "$OUT/obj/ink2_fast.o"

for src in "${HOST_SRCS[@]}"; do
  base="${src%.cpp}"
  g++ $CX -DINK2_WITH_CUDA -DINK2_WITH_VISION -DINK2_WITH_STEER -I"$CUDA_INC" -c "$src" -o "$OUT/obj/${base}.o"
done

"$NVCC" -shared $ARCHS -cudart static -o "$OUT/libyskn_inkling2.so" "$OUT"/obj/*.o \
     -lpthread -ldl -lrt
echo "built $OUT/libyskn_inkling2.so"
