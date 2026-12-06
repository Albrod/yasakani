# Contributing

YASAKANI is a one-person project. Reports, test results and small fixes are welcome; this page says what helps most.
日本語の issue・プルリクエスト・Discussions での質問や雑談も歓迎します。

## Questions, ideas, and chat

For general questions, tips, showcase, or casual discussion, please use [GitHub Discussions](https://github.com/yasakani-dev/yasakani/discussions) instead of opening an issue.

## Bug reports and test results

Open an issue (using the Bug Report or GPU Report template) and include:

* the output of `yasakani info --model-dir ... --dll ...` (GPU, driver, file sizes). It does not print your user name, but check the command line you
  paste: a path may contain it. Replace it with `~`;
* what you ran, what you expected and what happened;
* for a crash or a wrong result: whether `yasakani selfcheck` passes.

A result from a GPU other than the RTX 5090 (RTX 4090, 3090, 5080, 5060 Ti, V100, AMD Radeon RDNA 3/4 via ROCm HIP, or 2-GPU `TP=2` setups) is very useful, also when it says "does not work": give
`yasakani info`, the output of `yasakani selfcheck` and the error text. The prebuilt Windows DLLs target RTX 30/40/50 (`sm_86 / sm_89 / sm_120`) and the source also supports Linux, V100 (`sm_70`), and AMD Radeon (`-DYSKN_HIP=ON`), but the developer only has one physical RTX 5090 to test on.
Please link large logs and model files instead of pasting them.

For a security problem, do not open an issue: see [SECURITY.md](SECURITY.md).

## Pull requests

* Small fixes (documentation, error messages, tests, portability, bug fixes) are welcome.
* For anything larger (a new feature, another model, a change to the file format or the kernels), open an issue or Discussion first and say what you want to do.
  One person cannot always take a large change, and it is better to learn that before you spend the time.
* Before making code changes, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the repository layout, API request flow, C99 ABI boundaries, and where common changes belong.
* The Python package and C99 ABI bindings have a one-command CPU-only verification script (no GPU required; the engine library is replaced by mocks/stubs). Run `python -B -X utf8 tools/ci/run_ci.py --full` (or `--fast` / `--abi-only` while iterating) before you send a change.
* Keep the scope in mind:
  * **Official prebuilt target**: Windows 11, NVIDIA RTX 30 / 40 / 50 series (12 GB+ with lightweight, 16 GB+ recommended; tested by the developer on one RTX 5090).
  * **Supported models**: Qwen3.8-27B (including `--loop`, `--parallel N`, and 2-GPU `TP=2`) and Qwen4-35B-A3B (including `--loop`, `--steer`, `--suppress-tokens`, and on-demand vision), plus experimental Inkling-2 Mini (text + vision + `TP=2`) and Gemma 4 31B Dense.
  * **Source-build targets**: Linux CUDA, NVIDIA V100 (`sm_70`, CUDA 12.x), and AMD Radeon RDNA 3 / RDNA 4 (`-DYSKN_HIP=ON`, ROCm HIP).
  * Changes that preserve bit-exact / `selfcheck`-verified behavior and include their own test results are easiest to merge.
* By sending a contribution you agree that it is licensed under the Apache License 2.0 like the rest of the project (see [LICENSE](LICENSE)).
  Do not send code or data you do not have the right to license that way.

## What to expect

I try to read everything, but I do this alone, so a reply can take days. I may decline a change that does not fit the project's small scope; that
is not a judgment of the work.

## Behaviour

Be kind and be specific. Harassment is not tolerated; I may close issues or block users who ignore this.
