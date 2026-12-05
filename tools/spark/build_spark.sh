#!/usr/bin/env bash
# Build libyskn.so for the NVIDIA RTX Spark / DGX Spark (GB10, N1X: integrated Blackwell GPU, compute capability 12.1, sm_121)
# on Arm64 Linux or WSL2, without sudo.
#
#   tools/spark/build_spark.sh            check the machine, set up the toolchain, build build/bin/libyskn.so
#   tools/spark/build_spark.sh --check    only check the machine (GPU, memory settings), build nothing
#
# The CUDA 13 compiler comes from NVIDIA's own wheels on PyPI (nvidia-cuda-nvcc, -runtime, -crt, -cccl, nvvm), installed into a
# private virtual environment (.spark-toolchain/), so neither the CUDA Toolkit packages nor sudo are needed. CMake and Ninja come
# from PyPI as well. A C++ compiler (g++) must be installed.
#
# Apache License 2.0 - part of https://github.com/yasakani-dev/yasakani
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TC="${YSKN_SPARK_TOOLCHAIN:-$ROOT/.spark-toolchain}"
BUILD="${YSKN_SPARK_BUILD:-$ROOT/build}"
CHECK_ONLY=0
[[ "${1:-}" == "--check" ]] && CHECK_ONLY=1

say()  { printf '%s\n' "$*"; }
warn() { printf 'WARNING: %s\n' "$*" >&2; }
die()  { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

# ---- 1. machine ------------------------------------------------------------------------------------------------------------
arch="$(uname -m)"
[[ "$arch" == "aarch64" || "$arch" == "arm64" ]] || warn "this host is $arch, not aarch64: this script is meant for the RTX Spark."
command -v nvidia-smi >/dev/null || die "nvidia-smi was not found. Under WSL2 it comes with the Windows NVIDIA driver."
gpu="$(nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv,noheader 2>/dev/null | head -1)"
say "GPU: $gpu"
cc="$(cut -d, -f2 <<<"$gpu" | tr -d ' ')"
[[ "$cc" == "12.1" ]] || warn "compute capability $cc, not 12.1 (RTX Spark / GB10). The library is built for sm_121 only."

# Memory. On the RTX Spark most of the memory is set aside for the GPU, so Windows itself may have only ~30 GB. WSL2 keeps file
# data it has read (the page cache: a 12-16 GB model is read whole when it is loaded) and gives it back to Windows slowly. If the
# WSL2 memory limit is as large as Windows' own memory, WSL2 can take all of it; Windows then stops drawing the screen and stops
# with a blue screen (seen: bug check 0x19C, WIN32K_POWER_WATCHDOG_TIMEOUT, while loading the model). Keep the WSL2 limit well
# below Windows' memory, for example memory=20GB in %UserProfile%\.wslconfig, then run `wsl --shutdown`.
wsl_total_mib="$(awk '/MemTotal/{print int($2/1024)}' /proc/meminfo)"
if grep -qi microsoft /proc/version 2>/dev/null && command -v powershell.exe >/dev/null; then
  win_mib="$(powershell.exe -NoProfile -Command '[int]((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1MB)' 2>/dev/null | tr -d '\r ' || true)"
  if [[ "$win_mib" =~ ^[0-9]+$ ]]; then
    say "memory: WSL2 ${wsl_total_mib} MiB, Windows ${win_mib} MiB"
    if (( wsl_total_mib * 100 > win_mib * 75 )); then
      warn "WSL2 may use ${wsl_total_mib} MiB, more than 75 % of Windows' ${win_mib} MiB. Loading a model can then starve Windows"
      warn "and stop it with a blue screen. Set a lower limit in %UserProfile%\\.wslconfig, for example:"
      warn "    [wsl2]"
      warn "    memory=$(( win_mib * 65 / 100 / 1024 ))GB"
      warn "then run 'wsl --shutdown' in Windows and open WSL again."
      (( CHECK_ONLY )) && exit 2
      [[ "${YSKN_SPARK_IGNORE_MEMORY:-0}" == "1" ]] || die "stopping here (set YSKN_SPARK_IGNORE_MEMORY=1 to build anyway)."
    fi
  fi
else
  say "memory: ${wsl_total_mib} MiB"
fi
(( CHECK_ONLY )) && { say "check passed."; exit 0; }

# ---- 2. toolchain (no sudo) -----------------------------------------------------------------------------------------------
command -v g++ >/dev/null || die "g++ was not found (Ubuntu: sudo apt install build-essential)."
PKGS=(cmake ninja "nvidia-cuda-nvcc>=13,<14" "nvidia-cuda-runtime>=13,<14" "nvidia-cuda-crt>=13,<14"
      "nvidia-cuda-cccl>=13,<14" "nvidia-nvvm>=13,<14")
if [[ ! -x "$TC/bin/python" ]]; then
  say "setting up the toolchain in $TC ..."
  if command -v uv >/dev/null; then
    uv venv -q --python 3.12 "$TC" || uv venv -q "$TC"
  else
    python3 -m venv "$TC" || die "could not make a virtual environment: install uv (https://docs.astral.sh/uv/) or python3-venv."
  fi
fi
if command -v uv >/dev/null; then
  uv pip install -q --python "$TC/bin/python" "${PKGS[@]}"
else
  "$TC/bin/python" -m pip install -q "${PKGS[@]}"
fi
CUDA="$(ls -d "$TC"/lib/python3*/site-packages/nvidia/cu13 | head -1)"
[[ -x "$CUDA/bin/nvcc" ]] || die "nvcc was not found in $CUDA/bin."
# The wheel has only libcudart.so.13; CMake's FindCUDAToolkit looks for libcudart.so.
[[ -e "$CUDA/lib/libcudart.so" ]] || ln -s libcudart.so.13 "$CUDA/lib/libcudart.so"
export PATH="$TC/bin:$CUDA/bin:$PATH"
say "nvcc: $("$CUDA/bin/nvcc" --version | tail -1)"

# ---- 3. build ---------------------------------------------------------------------------------------------------------------
cmake -S "$ROOT" -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=121 \
      -DCMAKE_CUDA_COMPILER="$CUDA/bin/nvcc" -DCUDAToolkit_ROOT="$CUDA"
cmake --build "$BUILD" -j "$(nproc)"
LIB="$BUILD/bin/libyskn.so"
[[ -f "$LIB" ]] || die "the build did not make $LIB."
# The toolkit's library folder is written into the file (RUNPATH), so libcudart.so.13 is found without LD_LIBRARY_PATH.
ldd "$LIB" | grep -q "libcudart.so.13 => not found" && warn "libcudart.so.13 is not found: export LD_LIBRARY_PATH=$CUDA/lib"
say ""
say "built: $LIB"
say "next:"
say "  uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python ./python huggingface_hub"
say "  .venv/bin/hf download yasakani-dev/Qwen3.8-27B-YASAKANI-quality --local-dir ~/models/qwen38-quality"
say "  YASAKANI_DLL=$LIB .venv/bin/yasakani selfcheck --model-dir ~/models/qwen38-quality"
