@echo off
rem SPDX-License-Identifier: Apache-2.0
rem Copyright (c) 2026 the YASAKANI authors
rem Builds the unified Inkling-2 Mini engine library (ZERO cuBLAS).
rem Run it in the "x64 Native Tools Command Prompt for VS 2022" with CUDA Toolkit installed.
rem   build.cmd cuda   ->  build\inkling2\yskn_inkling2.dll   (CUDA kernels + CPU emulation self-test)
rem   build.cmd host   ->  build\inkling2\ink2_host.dll       (CPU emulation only; for unit tests)
rem Set INK2_ARCHS to build other GPU generations, e.g. set INK2_ARCHS=-gencode arch=compute_120,code=sm_120
rem or set INK2_ARCHS=-gencode arch=compute_70,code=sm_70 with set INK2_NVFP4_TC=0 for Volta V100 (CUDA 12.x).
setlocal
set SRC=%~dp0
if "%INK2_OUT%"=="" (set OUT=%~dp0..\..\build\inkling2) else (set OUT=%INK2_OUT%)
where cl >nul 2>nul
if errorlevel 1 (
  echo build.cmd: cl.exe is not on the path. Open the "x64 Native Tools Command Prompt for VS 2022" and run it again.
  exit /b 1
)
set CLFLAGS=/nologo /std:c++17 /utf-8 /O2 /MD /EHsc /arch:AVX2 /openmp /fp:precise /W3 /wd4996 /I"%SRC%.." /I"%SRC%..\..\third_party"
set HOST_SRCS="%SRC%ink2_engine.cpp" "%SRC%ink2_selftest.cpp" "%SRC%ink2_emu.cpp" "%SRC%ink2_tree.cpp" "%SRC%ink2_dflash2.cpp" "%SRC%ink2_accept.cpp" "%SRC%ink2_loader.cpp"
if "%1"=="host" goto host
if "%1"=="cuda" goto cuda
echo usage: build.cmd cuda^|host
exit /b 2

:host
if not exist "%OUT%\host" mkdir "%OUT%\host"
cl %CLFLAGS% /LD %HOST_SRCS% /Fo"%OUT%\host\\" /Fe"%OUT%\ink2_host.dll" /link /IMPLIB:"%OUT%\host\ink2_host.lib"
if errorlevel 1 exit /b 1
echo built %OUT%\ink2_host.dll
exit /b 0

:cuda
set NVCC=nvcc
if not "%CUDA_PATH%"=="" set NVCC="%CUDA_PATH%\bin\nvcc.exe"
set CUDART=cudart_static.lib
if not "%CUDA_PATH%"=="" set CUDART="%CUDA_PATH%\lib\x64\cudart_static.lib"
set CUDAINC=
if not "%CUDA_PATH%"=="" set CUDAINC=/I"%CUDA_PATH%\include"
rem machine code for compute capability 8.6 (RTX 30), 8.9 (RTX 40) and 12.0 (RTX 50), PTX for compute_120
if "%INK2_ARCHS%"=="" set INK2_ARCHS=-gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_120,code=[sm_120,compute_120]
set NVINC=-I"%SRC%.." -I"%SRC%..\..\third_party"
set NVFLAGS=-c -O3 %INK2_ARCHS% -fmad=false -std=c++17 %NVINC% -Xcompiler "/MD,/EHsc,/O2,/utf-8,/wd4996,/wd4819,/Zc:preprocessor"
if not exist "%OUT%\cuda" mkdir "%OUT%\cuda"
set TCOBJ=
if "%INK2_NVFP4_TC%"=="0" goto notc
%NVCC% -c -O3 -gencode arch=compute_120a,code=sm_120a -fmad=false -std=c++17 %NVINC% -Xcompiler "/MD,/EHsc,/O2,/utf-8,/Zc:preprocessor" "%SRC%ink2_nvfp4.cu" -o "%OUT%\cuda\ink2_nvfp4.obj"
if errorlevel 1 exit /b 1
set TCOBJ="%OUT%\cuda\ink2_nvfp4.obj"
set NVFLAGS=%NVFLAGS% -DINK2_WITH_NVFP4_TC
:notc
%NVCC% %NVFLAGS% "%SRC%ink2_cuda.cu" -o "%OUT%\cuda\ink2_cuda.obj"
if errorlevel 1 exit /b 1
%NVCC% %NVFLAGS% "%SRC%ink2_micro.cu" -o "%OUT%\cuda\ink2_micro.obj"
if errorlevel 1 exit /b 1
%NVCC% %NVFLAGS% "%SRC%ink2_vision.cu" -o "%OUT%\cuda\ink2_vision.obj"
if errorlevel 1 exit /b 1
%NVCC% %NVFLAGS% -DINK2_WITH_CUDA "%SRC%ink2_tree.cu" -o "%OUT%\cuda\ink2_tree_gpu.obj"
if errorlevel 1 exit /b 1
%NVCC% %NVFLAGS% "%SRC%..\core\steer_hook.cu" -o "%OUT%\cuda\steer_hook.obj"
if errorlevel 1 exit /b 1
rem the fast kernels (ink2_fast.cu, default -fmad=true)
%NVCC% -c -O3 %INK2_ARCHS% -std=c++17 %NVINC% -Xcompiler "/MD,/EHsc,/O2,/utf-8,/wd4996,/wd4819,/Zc:preprocessor" "%SRC%ink2_fast.cu" -o "%OUT%\cuda\ink2_fast.obj"
if errorlevel 1 exit /b 1
cl %CLFLAGS% %CUDAINC% /c /DINK2_WITH_CUDA /DINK2_WITH_VISION /DINK2_WITH_STEER %HOST_SRCS% /Fo"%OUT%\cuda\\"
if errorlevel 1 exit /b 1
link /nologo /DLL /OUT:"%OUT%\yskn_inkling2.dll" /IMPLIB:"%OUT%\cuda\yskn_inkling2.lib" ^
  "%OUT%\cuda\ink2_engine.obj" "%OUT%\cuda\ink2_selftest.obj" "%OUT%\cuda\ink2_emu.obj" ^
  "%OUT%\cuda\ink2_tree.obj" "%OUT%\cuda\ink2_dflash2.obj" "%OUT%\cuda\ink2_accept.obj" "%OUT%\cuda\ink2_loader.obj" ^
  "%OUT%\cuda\ink2_cuda.obj" "%OUT%\cuda\ink2_micro.obj" "%OUT%\cuda\ink2_vision.obj" "%OUT%\cuda\ink2_fast.obj" ^
  "%OUT%\cuda\ink2_tree_gpu.obj" "%OUT%\cuda\steer_hook.obj" %TCOBJ% %CUDART% /NODEFAULTLIB:LIBCMT
if errorlevel 1 exit /b 1
echo built %OUT%\yskn_inkling2.dll
exit /b 0
