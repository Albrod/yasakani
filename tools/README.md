# Tools for checking the published files

日本語：このフォルダーには、公開したモデルファイルと品質の数字をエンジンに頼らず自分で確認するための道具と、モデルファイルを作った変換プログラム（`convert/`）が入っています。ファイル形式の定義は [docs/FORMAT.ja.md](../docs/FORMAT.ja.md) にあります。

Everything here is for checking what this project publishes without having to trust the engine, and `convert/` is the program that made the model files.

| Path | Description |
|---|---|
| [`yskn_decode.py`](yskn_decode.py) | reads a `.yskn` model file without the engine: lists what is inside, turns a tensor back into ordinary weights, and compares every tensor with the original checkpoint (Python + NumPy, no GPU) |
| [`yskn_fixture.py`](yskn_fixture.py), [`testdata/`](testdata/) | a small test file in the same format, and the values a reader must get from it |
| [`records/`](records/) | what `yskn_decode.py compare` gives for the released Qwen3.8-27B models, tensor by tensor |
| [`inkling2/`](inkling2/) | inspection and verification scripts for converted Inkling-2 Mini `.yskn` files |
| [`speed/`](speed/) | the thinking-off speed table recomputed with a strict repetition rule across all engines, the 12 published prompts one by one, and `tables_0114.py` (0.1.2, 0.1.3 and 0.1.4 side by side) |
| [`quality/`](quality/) | the quality measurement: the 20 evaluation windows, a program that rebuilds the BF16 reference from the original model, and a program that scores a released model with the engine |
| [`convert/`](convert/) | the converters that made the released Qwen3.8-27B, Inkling-2 Mini, and Gemma 4 31B model files from the original weights, including CUDA search kernels and reproduction records |

The file format is defined in [docs/FORMAT.md](../docs/FORMAT.md).

```bat
python tools/yskn_decode.py selftest
python tools/yskn_decode.py info    qwen38_27b_quality.yskn
python tools/yskn_decode.py compare qwen38_27b_quality.yskn --original <folder with the *.safetensors of Qwen/Qwen3.8-27B>
```

Making a `.yskn` file from the original weights: [`convert/README.md`](convert/README.md).
