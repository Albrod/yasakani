cmake_minimum_required(VERSION 3.24)
# GPU code for Volta (sm_70), RTX 30 (sm_86), RTX 40 (sm_89) and RTX 50 (sm_120). To build one architecture, pass e.g.
# -DCMAKE_CUDA_ARCHITECTURES=70 (or 86, 89, 120).
# For AMD Radeon RDNA 3 / RDNA 4 (ROCm HIP, Wave32), pass -DYSKN_HIP=ON (no NVIDIA CUDA Toolkit required).
option(YSKN_HIP "Build full engine library with AMD ROCm HIP for Radeon RDNA 3/4 (gfx1100;gfx1201)" OFF)
set(ROCM_ROOT "/opt/rocm" CACHE PATH "ROCm installation root when YSKN_HIP=ON")
set(YSKN_HIP_ARCHITECTURES "gfx1100;gfx1101;gfx1102;gfx1200;gfx1201" CACHE STRING "AMD ROCm GPU architectures when YSKN_HIP=ON")

if(YSKN_HIP)
  if(NOT DEFINED CMAKE_CXX_COMPILER)
    # Prefer ROCm's clang++ directly (avoids hipcc's rocminfo probe hang on headless/CI/cross-compile hosts).
    find_program(_YSKN_HIP_CXX NAMES clang++ hipcc
      HINTS "${ROCM_ROOT}/lib/llvm/bin" "${ROCM_ROOT}/llvm/bin" "${ROCM_ROOT}/bin" ENV ROCM_PATH
      PATH_SUFFIXES lib/llvm/bin llvm/bin bin)
    if(_YSKN_HIP_CXX)
      set(CMAKE_CXX_COMPILER "${_YSKN_HIP_CXX}" CACHE FILEPATH "HIP C++ compiler" FORCE)
    endif()
  endif()
  project(yasakani_engine LANGUAGES CXX)
else()
  set(CMAKE_CUDA_ARCHITECTURES "86-real;89-real;120" CACHE STRING "CUDA architectures to build (supports 70, 86, 89, 120)")
  project(yasakani_engine LANGUAGES CXX CUDA)
endif()

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT YSKN_HIP)
  set(CMAKE_CUDA_STANDARD 17)
  foreach(arch IN LISTS CMAKE_CUDA_ARCHITECTURES)
    if(arch MATCHES "^([0-9]+)" AND CMAKE_MATCH_1 LESS 70)
      message(FATAL_ERROR "CMAKE_CUDA_ARCHITECTURES contains ${arch}: the engine needs compute capability 7.0 or newer (70, 86, 89, 120).")
    endif()
  endforeach()
  find_package(CUDAToolkit REQUIRED)
endif()

set(YSKN_GPU_SRCS
  src/attention_gqa.cu
  src/attention_kv4q.cu
  src/draft_kernels.cu
  src/gemma4_bdraft.cu
  src/gemma4_kernels.cu
  src/gemm_compressed.cu
  src/gemv_sigma_int.cu
  src/gpu_caps.cu
  src/kvx_probe.cu
  src/lnord.cu
  src/misc_kernels.cu
  src/pfa.cu
  src/pm_test.cu
  src/post_kernels.cu
  src/q35_atx.cu
  src/q35_atx_kvx.cu
  src/q35_atx_rotg4_ms.cu
  src/q35_atxpk.cu
  src/q35_atxpk_ms.cu
  src/q35_bdraft.cu
  src/q35_chk.cu
  src/q35_fa.cu
  src/q35_flow.cu
  src/q35_g6.cu
  src/q35_kernels.cu
  src/q35_kz.cu
  src/q35_loop.cu
  src/q35_prefill.cu
  src/q35_sample.cu
  src/q35_sample_ms.cu
  src/q35_tp.cu
  src/repack.cu
)
set(YSKN_HOST_SRCS
  src/c_api.cpp
  src/devmem.cpp
  src/engine.cpp
  src/engine35.cpp
  src/engine_gemma4.cpp
  src/loader.cpp
  src/specx.cpp
  src/test_hooks.cpp
)

add_library(yskn SHARED ${YSKN_GPU_SRCS} ${YSKN_HOST_SRCS})
target_include_directories(yskn PRIVATE src include third_party)
target_compile_definitions(yskn PRIVATE YSKN_BUILD YSKN_KVX_MODE=3 KVX_ROTG4=1 NOMINMAX _CRT_SECURE_NO_WARNINGS)

if(YSKN_HIP)
  target_include_directories(yskn BEFORE PRIVATE src/hip/compat)
  target_include_directories(yskn PRIVATE "${ROCM_ROOT}/include")
  target_compile_definitions(yskn PRIVATE __HIP_PLATFORM_AMD__=1 YSKN_HIP=1)
  set(_HIP_ARCH_FLAGS "")
  set(_YSKN_HIP_ALL_GFX12 ON)
  foreach(arch IN LISTS YSKN_HIP_ARCHITECTURES)
    list(APPEND _HIP_ARCH_FLAGS "--offload-arch=${arch}")
    if(NOT arch MATCHES "^gfx120[01]$")
      set(_YSKN_HIP_ALL_GFX12 OFF)
    endif()
  endforeach()
  # RDNA 4 only (-DYSKN_HIP_ARCHITECTURES="gfx1201", or "gfx1200;gfx1201"): the Volta-path kernels are replaced by the versions in
  # src/hip/rdna4, written for 64 KiB of LDS per workgroup and the gfx12 WMMA register layout (tested on a Radeon AI PRO R9700).
  if(_YSKN_HIP_ALL_GFX12)
    target_compile_definitions(yskn PRIVATE YSKN_HIP_RDNA4=1)
    message(STATUS "YSKN_HIP: RDNA 4 kernels (src/hip/rdna4)")
  endif()
  set_source_files_properties(${YSKN_GPU_SRCS} PROPERTIES
    LANGUAGE CXX
    COMPILE_OPTIONS "-x;hip;--rocm-path=${ROCM_ROOT};-include;${CMAKE_SOURCE_DIR}/src/hip/compat/cuda_runtime.h;-O3;-ffp-contract=off;-Wno-unused-result;${_HIP_ARCH_FLAGS}"
  )
  set_source_files_properties(${YSKN_HOST_SRCS} PROPERTIES
    COMPILE_OPTIONS "-O3;-Wno-unused-result"
  )
  set_target_properties(yskn PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
  target_link_directories(yskn PRIVATE "${ROCM_ROOT}/lib")
  target_link_libraries(yskn PRIVATE amdhip64)
  target_link_options(yskn PRIVATE "--rocm-path=${ROCM_ROOT}" --hip-link ${_HIP_ARCH_FLAGS} "-Wl,-rpath,${ROCM_ROOT}/lib")
elseif(MSVC)
  target_compile_options(yskn PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:/utf-8;/bigobj;/O2;/d1trimfile:${CMAKE_SOURCE_DIR}/>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8;-Xcompiler=/bigobj;-Xcompiler=/d1trimfile:${CMAKE_SOURCE_DIR}/;-O3;--fmad=false>)
  target_link_libraries(yskn PRIVATE CUDA::cudart)
else()
  # Same CUDA code generation as the MSVC build: --fmad=false keeps the output identical to the reference.
  target_compile_options(yskn PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3;--fmad=false>)
  # build/bin/libyskn.so is one of the places the Python package looks, so --dll is not needed.
  set_target_properties(yskn PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
  target_link_libraries(yskn PRIVATE CUDA::cudart)
endif()
# The Inkling-2 engine contributed in #28 (src/engine_ink2.cpp, src/ink2_kernels.cu): Linux only, off by default. With it the library
# needs cuBLAS (libcublas.so of the CUDA Toolkit) at run time, for every model. The released Windows yskn.dll is built without it.
option(YSKN_WITH_INK2 "Build the Inkling-2 engine of #28 into the library (Linux; needs cuBLAS at run time)" OFF)
if(YSKN_WITH_INK2)
  if(WIN32 OR YSKN_HIP)
    message(FATAL_ERROR "YSKN_WITH_INK2 builds on Linux CUDA only (src/safetensors.hpp uses POSIX file calls and cuBLAS). On Windows the Inkling-2 "
                        "engine is yskn_inkling2.dll (BUILDING.md).")
  endif()
  target_sources(yskn PRIVATE src/engine_ink2.cpp src/ink2_kernels.cu src/ink2_vision.cu
                              src/ink2_tree_draft.cu src/engine_ink2_tree_draft.cpp
                              src/ink2_tree_commit.cu src/engine_ink2_tree_select.cpp)
  target_compile_definitions(yskn PRIVATE YSKN_WITH_INK2=1)
  target_link_libraries(yskn PRIVATE CUDA::cublas)
endif()
