# RTX Spark / DGX Spark（GB10・N1X、sm_121）で動かす

[English](RTX_SPARK.md)

NVIDIA RTX Spark（N1X）や DGX Spark（GB10）の内蔵 Blackwell GPU（compute capability 12.1）で、Arm64 Linux または WSL2 上で
`libyskn.so` をビルドして動かす手順です。RTX Spark の実機で確かめた方法で、公式の対応ではありません。

## 確かめた環境（2026-12-04）

| | |
|---|---|
| 機械 | NVIDIA RTX Spark N1X（6144 コア Blackwell RTX GPU、GPU 用 98,304 MiB、Windows 側メモリ 30.5 GB） |
| OS | Windows 11 + WSL2 Ubuntu 24.04（aarch64、カーネル 6.18）、Windows の NVIDIA ドライバー 621.24 |
| ビルド | GCC 13.3、CUDA 13.5（nvcc 13.5.37、PyPI の NVIDIA wheel）、CMake 4.5、Ninja 1.13、`-DCMAKE_CUDA_ARCHITECTURES=121` |
| モデル | Qwen3.8-27B quality（12.37 GB） |

結果:

* `yasakani selfcheck`（既定の設定：コンテキスト 262,144、draft あり、wide copy 自動）合格。RTX 5090 の参照出力と 285 位置すべてで最尤トークンが一致し、
  自己一致（64 行パスと 16 行パスのビット一致）も合格。wide copy は 32・48・64 行が有効になりました。
* `yasakani bench --max-ctx 32768`（思考なし、512 トークン×4 課題）: 平均 **88.5 tokens/s**（explain 79.1、code 128.7、story 47.1、proof 99.1）。
  RTX 5090 の約 2 割で、メモリ帯域の差によるものです。
* GB10 向けの GEMV の調整（下の「この変更の内容」）を入れると、同じ bench が平均 **92.1 tokens/s**（調整前 86.8、交互に 3 回ずつ）。
  1 パスあたりのトークン数は変わらず、selfcheck も合格のままです。
* モデルの読み込みは約 10〜25 秒、GPU メモリの使用は selfcheck で最大約 24 GB。

## 手順

```sh
git clone https://github.com/yasakani-dev/yasakani && cd yasakani
tools/spark/build_spark.sh --check   # GPU と WSL2 のメモリ設定を確かめるだけ
tools/spark/build_spark.sh           # ツール一式の用意（sudo 不要）とビルド → build/bin/libyskn.so

uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python ./python huggingface_hub
.venv/bin/hf download yasakani-dev/Qwen3.8-27B-YASAKANI-quality --local-dir ~/models/qwen38-quality
YASAKANI_DLL=$PWD/build/bin/libyskn.so .venv/bin/yasakani selfcheck --model-dir ~/models/qwen38-quality
YASAKANI_DLL=$PWD/build/bin/libyskn.so .venv/bin/yasakani serve     --model-dir ~/models/qwen38-quality
```

`build_spark.sh` は CUDA Toolkit を apt で入れず、NVIDIA が PyPI で配っている wheel（`nvidia-cuda-nvcc`・`-runtime`・`-crt`・`-cccl`・`nvidia-nvvm`）と
CMake・Ninja を `.spark-toolchain/` の仮想環境に入れてビルドします。要るのは g++ と、[uv](https://docs.astral.sh/uv/)（または python3-venv）だけです。
`libcudart.so.13` の場所はライブラリに書き込まれるので、`LD_LIBRARY_PATH` は要りません。ビルドは 20 コアで約 3 分半です。

## WSL2 のメモリ設定（大事）

RTX Spark では、メモリの大部分が GPU 用に分けられていて、**Windows 自身が使えるのは 30 GB ほど**です。一方 WSL2 は、読んだファイルを
ページキャッシュとして抱え込み、Windows になかなか返しません。12〜16 GB のモデルを読むとその分がまるごと WSL2 に残り、Windows のメモリが
足りなくなります。すると GPU ドライバーの転送が極端に遅くなってモデルの読み込みが止まり、ひどいときは Windows がブルースクリーン
（バグチェック 0x19C、WIN32K_POWER_WATCHDOG_TIMEOUT）で止まりました。

そこで次の 2 つを行います。

1. **`%UserProfile%\.wslconfig` で WSL2 のメモリ上限を Windows のメモリより十分小さくする**（例: 30 GB の機械なら `memory=20GB`）。
   変えたら Windows 側で `wsl --shutdown` を実行し、WSL を開き直します。`build_spark.sh` は上限が Windows のメモリの 75 % を超えていると止まります。

   ```ini
   [wsl2]
   memory=20GB
   ```

2. **エンジンは GB10 で、GPU に送り終えたモデルファイルをページキャッシュから捨てる**（`src/devmem.cpp`、`src/mapped_file.hpp`、SHEAD の読み込み）。
   `yasakani verify` も、Arm64 Linux ではハッシュを計算し終えた部分を捨てます（`python/yasakani/runtime.py`）。
   確かめた結果: selfcheck 中のページキャッシュは最大 4.5 GB（変更前は 15〜17 GB で上限に張り付いていた）。verify の直後に selfcheck を
   実行しても、終わった時点で Windows の空きメモリは 22.7 GB でした（変更前は 4 GB まで減って読み込みが止まった）。

それでも読み込みが止まったときは、WSL2 の中でモデルのキャッシュを捨てれば、すぐ Windows に返ります。

```sh
python3 -c "import os,sys
for p in sys.argv[1:]:
    fd=os.open(p,os.O_RDONLY); os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED); os.close(fd)" ~/models/qwen38-quality/*
```

## この変更の内容

* `CMakeLists.txt`: Arm64 ホストでは既定のアーキテクチャを `121` に（RTX Spark 以外の Arm64 機に RTX GPU はないため）。`121` を対応の一覧に追加。
* `src/devmem.cpp`, `src/devmem.hpp`, `src/mapped_file.hpp`, `src/engine35.cpp`, `src/engine_gemma4.cpp`: GB10 で、GPU に転送し終えたモデルファイルを
  ページキャッシュから捨てる。GB10 の判定はデバイスごとに 1 回だけ。GB10 以外の動作は変わりません。
* `python/yasakani/runtime.py`: Arm64 Linux の `verify` で、読み終えた部分をページキャッシュから捨てる。
* `quickstart/quickstart.py`: Linux のエンジン探索先に、CMake の出力先 `build/bin/libyskn.so` を追加。
* `src/gpu_caps.cu`: GPU コードがないときのメッセージに `121` を追加。
* `tools/spark/build_spark.sh`: 上の手順の自動化（確認・sudo 不要のツール一式・ビルド）。
* `src/lnord.cu`, `src/engine35.cpp`: GB10 だけで有効になる GEMV の調整（ほかの GPU は変わりません）。
  * 1〜8 行の検証パスで、K 方向の 4 ワーカーを 1 ブロックにまとめ、部分和を共有メモリで足してからアトミック加算する（`YSKN_LNO_NR8`、既定 4）。
    LO（層の重ね合わせ）のパスでも使えるようにしました。48 SM の GB10 では、8 行のパスで部分和のアトミック加算まわりに 1〜2 ms かかっていました。
  * K 方向の分割数の目安 `want` を SM 数 × 8 から × 32 に（48 SM で 384 → 1536）。SM 数に比例した既定値では、SM の少ない GB10 で並列度が足りません。
  * 和は整数なので、足す順番が変わっても結果はビット単位で同じです。
  * 8 行の検証パスは 53.6 → 51.2 ms、4 行は 49.4 → 47.6 ms。

## 分かっていないこと

* 試したのは quality モデルだけです。fastest・max-quality・lightweight・Inkling-2 Mini・Gemma 4 は試していません。
* `START.sh`（ブラウザー GUI）と `serve --parallel N` は試していません。
* 速さの調整は上の GEMV の 2 点だけです。カーネルは sm_120 と同じ共有メモリ上限（99 KB）で、そのまま動きます。
* ネイティブ Linux の DGX Spark では試していません（WSL2 のメモリの問題は起きないはずですが、ページキャッシュを捨てる処理はそこでも働きます）。
