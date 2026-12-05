# Running on the RTX Spark / DGX Spark (GB10, N1X, sm_121)

[日本語](RTX_SPARK.ja.md)

How to build and run `libyskn.so` on the integrated Blackwell GPU (compute capability 12.1) of the NVIDIA RTX Spark (N1X) and
DGX Spark (GB10), on Arm64 Linux or WSL2. Tested on an RTX Spark; not an official port.

## What it was tested with (2026-12-04)

| | |
|---|---|
| Machine | NVIDIA RTX Spark N1X (6144-core Blackwell RTX GPU, 98,304 MiB for the GPU, 30.5 GB for Windows) |
| OS | Windows 11 + WSL2 Ubuntu 24.04 (aarch64, kernel 6.18), Windows NVIDIA driver 621.24 |
| Build | GCC 13.3, CUDA 13.5 (nvcc 13.5.37 from NVIDIA's PyPI wheels), CMake 4.5, Ninja 1.13, `-DCMAKE_CUDA_ARCHITECTURES=121` |
| Model | Qwen3.8-27B quality (12.37 GB) |

Results:

* `yasakani selfcheck` with the default settings (context 262,144, drafter on, wide copy auto) passed: the most likely token matched
  the RTX 5090 reference at all 285 positions, and self-consistency (passes of 64 rows bit-identical to passes of 16) passed. Wide
  copy passes of 32, 48 and 64 rows were enabled.
* `yasakani bench --max-ctx 32768` (thinking off, 512 tokens x 4 tasks): **88.5 tokens/s** on average (explain 79.1, code 128.7,
  story 47.1, proof 99.1), about a fifth of the RTX 5090, as expected from the memory bandwidth.
* With the GEMV tuning for GB10 (below), the same bench gives **92.1 tokens/s** on average (86.8 before, three runs of each,
  alternating). Tokens per pass are unchanged and selfcheck still passes.
* Loading the model takes about 10-25 s; GPU memory in use peaked at about 24 GB during selfcheck.

## Steps

```sh
git clone https://github.com/yasakani-dev/yasakani && cd yasakani
tools/spark/build_spark.sh --check   # only check the GPU and the WSL2 memory setting
tools/spark/build_spark.sh           # toolchain (no sudo) and build -> build/bin/libyskn.so

uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python ./python huggingface_hub
.venv/bin/hf download yasakani-dev/Qwen3.8-27B-YASAKANI-quality --local-dir ~/models/qwen38-quality
YASAKANI_DLL=$PWD/build/bin/libyskn.so .venv/bin/yasakani selfcheck --model-dir ~/models/qwen38-quality
YASAKANI_DLL=$PWD/build/bin/libyskn.so .venv/bin/yasakani serve     --model-dir ~/models/qwen38-quality
```

`build_spark.sh` does not install the CUDA Toolkit with apt. It installs NVIDIA's wheels from PyPI (`nvidia-cuda-nvcc`, `-runtime`,
`-crt`, `-cccl`, `nvidia-nvvm`) with CMake and Ninja into a virtual environment, `.spark-toolchain/`, and builds with them. Only g++
and [uv](https://docs.astral.sh/uv/) (or python3-venv) are needed. The folder of `libcudart.so.13` is written into the library, so
`LD_LIBRARY_PATH` is not needed. The build takes about 3.5 minutes on 20 cores.

## WSL2 memory (important)

On the RTX Spark most of the memory is set aside for the GPU: **Windows itself has about 30 GB**. WSL2 keeps the files it reads in
its page cache and gives that memory back to Windows slowly. Reading a 12-16 GB model leaves all of it inside WSL2, and Windows runs
short of memory. The GPU driver's copies then crawl, loading the model stalls, and once Windows stopped with a blue screen (bug
check 0x19C, WIN32K_POWER_WATCHDOG_TIMEOUT).

Two things are done:

1. **Keep the WSL2 memory limit well below Windows' memory** in `%UserProfile%\.wslconfig` (for example `memory=20GB` on a 30 GB
   machine), then run `wsl --shutdown` in Windows and open WSL again. `build_spark.sh` stops when the limit is above 75 % of
   Windows' memory.

   ```ini
   [wsl2]
   memory=20GB
   ```

2. **On GB10 the engine drops the model files from the page cache once they are on the GPU** (`src/devmem.cpp`,
   `src/mapped_file.hpp`, the SHEAD loaders). On Arm64 Linux `yasakani verify` also drops what it has hashed
   (`python/yasakani/runtime.py`). Measured: the page cache peaked at 4.5 GB during selfcheck (15-17 GB, at the limit, before), and
   selfcheck run right after verify ended with 22.7 GB free in Windows (before: 4 GB free, and loading stalled).

If loading still stalls, dropping the model files from the cache inside WSL2 gives the memory back to Windows at once:

```sh
python3 -c "import os,sys
for p in sys.argv[1:]:
    fd=os.open(p,os.O_RDONLY); os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED); os.close(fd)" ~/models/qwen38-quality/*
```

## What the change does

* `CMakeLists.txt`: on an Arm64 host the default architecture is `121` (no other Arm64 machine has an RTX GPU); `121` is listed
  as supported.
* `src/devmem.cpp`, `src/devmem.hpp`, `src/mapped_file.hpp`, `src/engine35.cpp`, `src/engine_gemma4.cpp`: on GB10, drop model file
  regions from the page cache once they have been copied to the GPU. GB10 is detected once per device. Nothing changes on other GPUs.
* `python/yasakani/runtime.py`: on Arm64 Linux, `verify` drops what it has read from the page cache.
* `quickstart/quickstart.py`: the Linux engine search also looks at `build/bin/libyskn.so`, where CMake writes it.
* `src/gpu_caps.cu`: the "no GPU code" message mentions `121`.
* `tools/spark/build_spark.sh`: the steps above (check, toolchain without sudo, build).
* `src/lnord.cu`, `src/engine35.cpp`: GEMV tuning that is on for GB10 only (other GPUs are unchanged).
  * Verify passes of 1-8 rows put 4 K-workers of a tile in one block and sum them in shared memory before the atomics
    (`YSKN_LNO_NR8`, default 4), now also in the LO (layer overlap) passes. On the 48-SM GB10 the partial-sum atomics of an
    8-row pass took 1-2 ms.
  * The K-worker target `want` is 32 x the SM count instead of 8 x (384 -> 1536 on 48 SMs): a default that scales with the SM count
    leaves too little parallelism on a GPU with few SMs.
  * The sums are integers, so the order does not change the result: bit-identical output.
  * An 8-row verify pass goes from 53.6 to 51.2 ms, a 4-row pass from 49.4 to 47.6 ms.

## Not known yet

* Only the quality model was tried; fastest, max-quality, lightweight, Inkling-2 Mini and Gemma 4 were not.
* `START.sh` (the browser GUI) and `serve --parallel N` were not tried.
* The only speed tuning is the two GEMV points above. The kernels fit sm_121 as they are: it has the same 99 KB of shared memory
  per block as sm_120.
* Not tried on a DGX Spark under native Linux (the WSL2 memory problem should not arise there; the page cache dropping works there too).
