# ---- Catalog projection (generated from python/yasakani/models_catalog.json & inkling2.py)
# @GENERATED_CATALOG@

T = {
    "banner": {
        "ja": "YASAKANI クイックスタート {v}  -  Qwen3.8-27B を NVIDIA の RTX 1 枚で動かします（確かめたのは RTX 5090）",
        "en": "YASAKANI quickstart {v}  -  runs Qwen3.8-27B on one NVIDIA RTX card (tested on the RTX 5090)",
    },
    "support": {
        "ja": "開発を応援してください: CAMPFIRE のクラウドファンディング（2026 年 12 月 16 日まで）\n  {u}",
        "en": "Like it? A star on GitHub helps: {r}\n  (The crowdfunding at {u} is open to residents of Japan.)",
    },
    "not_windows": {
        "ja": "このソフトは Windows 11 および Linux（NVIDIA GPU / AMD ROCm GPU）専用です。",
        "en": "This software runs on Windows 11 and Linux (NVIDIA / AMD ROCm GPUs) only.",
    },
    "linux_engine_missing": {
        "ja": "Linux 用エンジン（libyskn.so）が見つかりません。BUILDING.md の手順でビルドするか、YASAKANI_DLL 環境変数でパスを指定してください:\n  {p}",
        "en": "Linux engine library (libyskn.so) was not found. Build it following BUILDING.md or set YASAKANI_DLL:\n  {p}",
    },
    "setup_open": {
        "ja": "\nブラウザーでセットアップ画面を開きます: {u}\n"
              "画面からモデル選択・ダウンロード・点検まで完結します。止める時は画面の終了ボタンか、この画面で Enter を押してください。",
        "en": "\nOpening the setup wizard in your browser: {u}\n"
              "Select a model, download, verify and launch from the page. To stop, press Quit in the page or Enter here.",
    },
    "setup_done": {
        "ja": "ブラウザーからのセットアップが完了しました（{m}）。サーバーを起動します。",
        "en": "Browser setup completed ({m}). Starting the server.",
    },
    "old_python": {
        "ja": "Python 3.10 以上が必要です（いまは {v}）。",
        "en": "Python 3.10 or newer is needed (this is {v}).",
    },
    "bad_path": {
        "ja": "このフォルダーの場所に、日本語などの英数字以外の文字が入っています:\n  {p}\n"
              "C:\\yasakani のような英数字だけの場所にフォルダーごと移して、もう一度 START.cmd をダブルクリックしてください。",
        "en": "The path of this folder contains characters outside plain ASCII:\n  {p}\n"
              "Move the folder to a plain path such as C:\\yasakani and double-click START.cmd again.",
    },
    "step": {"ja": "[{i}/{n}] {t}", "en": "[{i}/{n}] {t}"},
    "s_check": {"ja": "このパソコンの確認", "en": "Checking this computer"},
    "s_model": {"ja": "モデルを選ぶ", "en": "Choosing the model"},
    "s_engine": {"ja": "エンジンのダウンロードと確認", "en": "Downloading and checking the engine"},
    "s_venv": {"ja": "Python の環境を作って、パッケージを入れる", "en": "Making the Python environment and installing the package"},
    "s_dl": {"ja": "モデルのダウンロード", "en": "Downloading the model"},
    "s_verify": {"ja": "点検（info・verify・selfcheck）", "en": "Checks (info, verify, selfcheck)"},
    "s_menu": {"ja": "準備ができました", "en": "Ready"},
    "no_smi": {
        "ja": "nvidia-smi / rocm-smi が見つかりません。NVIDIA GPU または Linux の AMD ROCm GPU とドライバーが要ります。ドライバーを入れてから、もう一度試してください。\n"
              "Intel の GPU と Mac（および Windows 上の AMD GPU）には対応していません。",
        "en": "nvidia-smi / rocm-smi was not found. YASAKANI needs an NVIDIA GPU or Linux AMD ROCm GPU and its driver; install the driver and try again.\n"
              "Intel GPUs and Macs are not supported.",
    },
    "no_gpu": {
        "ja": "対応 GPU が見つかりません。YASAKANI は NVIDIA GPU（V100・RTX 30・40・50 シリーズ、12 GB 以上）および Linux の AMD Radeon ROCm GPU（12 GB 以上）向けです（確かめたのは RTX 5090 だけ）。\n"
              "Intel の GPU と Mac には対応していません。",
        "en": "No supported GPU was found. YASAKANI supports NVIDIA GPUs (V100, RTX 30/40/50 series, 12 GB+) and Linux AMD Radeon ROCm GPUs (12 GB+; tested on the RTX 5090 only).\n"
              "Intel GPUs and Macs are not supported.",
    },
    "gpu_is": {
        "ja": "GPU: {g}（計算能力 {c}、メモリ {t} MiB）",
        "en": "GPU: {g} (compute capability {c}, {t} MiB)",
    },
    "gpu_pick": {"ja": "GPU が {n} 枚あります。使うのは {g} です。", "en": "There are {n} GPUs. Using {g}."},
    "gpu_tested": {"ja": "動作を確かめてある GPU です。", "en": "This is the GPU YASAKANI is tested on."},
    "gpu_other": {
        "ja": "この GPU は動くように作ってありますが、最適化も動作の確認もしていません（確かめたのは RTX 5090 だけです）。\n"
              "速さは RTX 5090 より遅くなる見込みで、動作も保証しません。",
        "en": "YASAKANI is made to run on this GPU, but it has not been optimized or tested on it (only the RTX 5090 has been tested).\n"
              "It is expected to be slower than on the RTX 5090, and its operation is not guaranteed.",
    },
    "gpu_small": {
        "ja": "この GPU のメモリ（{t} MiB）では足りません。YASAKANI には GPU のメモリが 12 GB 以上要ります。",
        "en": "This GPU's memory ({t} MiB) is too small. YASAKANI needs a GPU with 12 GB or more.",
    },
    "gpu_old": {
        "ja": "この GPU（計算能力 {c}）では動きません。動くように作ってあるのは V100（7.0）・RTX 30・40・50 シリーズ（計算能力 8.6 以上）で、メモリが 12 GB 以上のカードです。",
        "en": "YASAKANI does not run on this GPU (compute capability {c}). It is built for V100 (7.0) and RTX 30, 40 and 50 series cards "
              "(compute capability 8.6 or higher) with 12 GB or more.",
    },
    "gpu_nocode": {
        "ja": "この GPU（計算能力 {c}）用のコードは、この版のエンジンに入っていません。動くのは V100（7.0）・RTX 30・40・50 シリーズ"
              "（計算能力 7.0・8.6・8.9・12.x）です。",
        "en": "The engine of this version has no code for this GPU (compute capability {c}). It runs on V100 (7.0) and RTX 30, 40 and 50 series "
              "cards (compute capability 7.0, 8.6, 8.9 and 12.x).",
    },
    "driver_ok": {
        "ja": "ドライバー: {d}（580 以上なので使えます）",
        "en": "Driver: {d} (580 or newer: fine)",
    },
    "driver_old": {
        "ja": "NVIDIA のドライバーが古いので止めました（今は {d}）。エンジンは CUDA 13 で作ってあり、ドライバー 580 以上が要ります。\n"
              "新しいドライバーを入れてパソコンを再起動してから、もう一度 START.cmd をダブルクリックしてください。\n"
              "  https://www.nvidia.com/ja-jp/drivers/\n"
              "（エンジンとモデルのダウンロードの前に確かめています）",
        "en": "Stopped: the NVIDIA driver is too old ({d}). The engine is built with CUDA 13 and needs driver 580 or newer.\n"
              "Install a current driver, restart the PC and double-click START.cmd again.\n"
              "  https://www.nvidia.com/en-us/drivers/\n"
              "(This is checked before the engine and the model are downloaded.)",
    },
    "driver_unknown": {
        "ja": "ドライバーの版を読み取れませんでした。エンジンにはドライバー 580 以上が要ります。このまま続けます。\n"
              "後の点検で止まるときは、新しいドライバーを入れてください: https://www.nvidia.com/ja-jp/drivers/",
        "en": "The driver version could not be read. The engine needs driver 580 or newer. Going on.\n"
              "If the checks fail later, install a current driver: https://www.nvidia.com/en-us/drivers/",
    },
    "driver_skip": {
        "ja": "ドライバーが 580 より古いようですが（{d}）、--skip-driver-check の指定があるので続けます。エンジンは恐らく起動できません。",
        "en": "The driver looks older than 580 ({d}), but --skip-driver-check was given, so going on. The engine will most likely not start.",
    },
    "light_only": {
        "ja": "GPU のメモリが 16 GB 未満なので、使えるのは軽量モデルだけです（ほかのモデルは入りません。12 GB カードではほかのアプリを閉じて空きメモリを確保してください）。",
        "en": "The GPU has less than 16 GB, so only the lightweight model can be used (other models do not fit; on 12 GB cards, close other GPU apps to leave enough free memory).",
    },
    "light_no": {
        "ja": "この GPU のメモリでは軽量モデルだけ使えます。--model light で軽量モデルを選んでください。",
        "en": "This GPU only has enough memory for the lightweight model. Choose it with --model light.",
    },
    "speed_only": {
        "ja": "GPU のメモリが 24 GB 未満なので、最速モデルを使います（品質モデル・最高品質モデル・Inkling-2 Mini は入りません。より小さい軽量モデルは --model light で選べます）。",
        "en": "The GPU has less than 24 GB, so using the fastest model (the quality and max-quality models and Inkling-2 Mini do not fit; --model light selects the smaller lightweight model).",
    },
    "quality_no": {
        "ja": "品質モデル・最高品質モデル・Inkling-2 Mini には GPU のメモリが 24 GB 以上要ります。--model speed または --model light を選んでください。",
        "en": "The quality and max-quality models and Inkling-2 Mini need a GPU with 24 GB or more. Choose --model speed or --model light.",
    },
    "ctx_ink": {
        "ja": "Inkling-2 Mini の文脈の長さは、起動のたびに GPU の空きメモリから決めます（いまの空きで {n} トークン。最大 32,768）。",
        "en": "The context length of Inkling-2 Mini is chosen from the free GPU memory each time it starts ({n} tokens with what is "
              "free now; at most 32,768).",
    },
    "ctx_gemma4": {
        "ja": "Gemma 4 31B の文脈の長さは、起動のたびに GPU の空きメモリから決めます（いまの空きで {n} トークン。最大 65,536）。",
        "en": "The context length of Gemma 4 31B is chosen from the free GPU memory each time it starts ({n} tokens with what is "
              "free now; at most 65,536).",
    },
    "ctx_qwen4": {
        "ja": "Qwen4-35B-A3B の文脈の長さは、起動のたびに GPU の空きメモリから決めます（いまの空きで {n} トークン。最大 1,048,576）。",
        "en": "The context length of Qwen4-35B-A3B is chosen from the free GPU memory each time it starts ({n} tokens with what is "
              "free now; at most 1,048,576).",
    },
    "q4_vram_32": {
        "ja": "このモデル（Qwen4 Max-Quality）には GPU のメモリが 32 GB 以上要ります。24 GB 帯は qwen4-35b-a3b-quality-24gb などを選んでください。",
        "en": "This model (Qwen4 Max-Quality) needs a GPU with 32 GB or more. On 24 GB cards choose qwen4-35b-a3b-quality-24gb.",
    },
    "path_short_ok": {
        "ja": "英数字以外の文字を含むパスを検出したため、安全な ASCII パス（{p}）で実行します。",
        "en": "Detected non-ASCII characters in folder path; running via ASCII path ({p}).",
    },
    "ctx_auto": {
        "ja": "文脈の長さは、起動のたびに GPU の空きメモリから決めます（いまの空きで {n} トークン。最大 262,144）。",
        "en": "The context length is chosen from the free GPU memory each time the model starts ({n} tokens with what is free now; "
              "at most 262,144).",
    },
    "ctx_head": {
        "ja": "文脈の場所を空けるため、補助モデルの出口の表（bdraft2_k8.shead）は読み込みません（1 回の計算が約 3% 長くなります）。",
        "en": "To make room for the context, the output head of the draft model (bdraft2_k8.shead) is not loaded "
              "(each pass takes about 3% longer).",
    },
    "ctx_short": {
        "ja": "いまの空きメモリでは足りません（GPU のメモリを {u} MiB 使用中）。GPU を使うほかのプログラムを閉じてから、もう一度試してください。",
        "en": "There is not enough free GPU memory now ({u} MiB in use). Close other programs that use the GPU and try again.",
    },
    "disk": {
        "ja": "空き容量: {f:.0f} GB（必要: 約 {n} GB）",
        "en": "Free disk space: {f:.0f} GB (needed: about {n} GB)",
    },
    "disk_short": {
        "ja": "空き容量が足りません。約 {n} GB を空けてから、もう一度試してください。",
        "en": "Not enough free disk space. Free about {n} GB and try again.",
    },
    "pick": {
        "ja": "どのモデルを使いますか？\n"
              "  1) 品質モデル〈おすすめ〉  元のモデルに近い。ファイル 12.4 GB\n"
              "  2) 最速モデル            速くて軽快（16 GB〜）。ファイル 10.3 GB\n"
              "  3) 最高品質モデル        元のモデルにいちばん近い。ファイル 15.7 GB。生成は品質モデルの約 0.8〜0.9 倍の速さ\n"
              "  4) 軽量モデル〈12 GB〜〉 最小サイズ・省VRAM。ファイル 8.4 GB（12 GB 実機は未検証）\n"
              "  5) Inkling-2 Mini〈試験的〉 " + ("文章と画像" if INK2_IMAGE else "文章だけ") + "。依頼は 1 件ずつ。GPU 24 GB 以上。"
              "ダウンロード約 " + MODELS["inkling2"]["get_gb"] + " GB\n"
              "  6) Gemma 4 31B〈3-bit・試験的〉 31B Dense・依頼は 1 件ずつ。GPU 24 GB 以上。ファイル 12.6 GB（ダウンロード約 14.3 GB）\n"
              "  7) Qwen4-35B-A3B 最高品質 (32 GB · 1M)  v2 Q8/BF16・重み 17.9 GiB（共通ファイル共有）\n"
              "  8) Qwen4-35B-A3B 高品質 (24 GB · 1M)    v2 非対称MoE・重み 16.6 GiB（共通ファイル共有）\n"
              "  9) Qwen4-35B-A3B バランス (16 GB · 64K) v2 非対称MoE・重み 14.6 GiB（共通ファイル共有）\n"
              " 10) Qwen4-35B-A3B コンパクト (12 GB · 32K) v2 非対称MoE・重み 10.8 GiB（共通ファイル共有）\n"
              "番号を入れて Enter [{d}]: ",
        "en": "Which model?\n"
              "  1) quality model (recommended)  close to the original. 12.4 GB file\n"
              "  2) fastest model                fast (16 GB+). 10.3 GB file\n"
              "  3) max-quality model            the closest to the original. 15.7 GB file; writes at about 0.8 to 0.9 times\n"
              "                                  the speed of the quality model\n"
              "  4) lightweight model (12 GB+)   smallest size for 12 GB cards. 8.4 GB file (untested on physical 12 GB cards)\n"
              "  5) Inkling-2 Mini (experimental) " + ("text and images" if INK2_IMAGE else "text only")
              + ", one request at a time, a GPU with 24 GB or more;\n"
              "                                  about " + MODELS["inkling2"]["get_gb"] + " GB download\n"
              "  6) Gemma 4 31B (3-bit, experimental) 31B Dense, one request at a time, 24 GB+ GPU; 12.6 GB file (about 14.3 GB download)\n"
              "  7) Qwen4-35B-A3B Max-Quality (32 GB, 1M)  v2 Q8/BF16, 17.9 GiB weights (shared sidecars)\n"
              "  8) Qwen4-35B-A3B Quality (24 GB, 1M)      v2 Asym MoE, 16.6 GiB weights (shared sidecars)\n"
              "  9) Qwen4-35B-A3B Balanced (16 GB, 64K)    v2 Asym MoE, 14.6 GiB weights (shared sidecars)\n"
              " 10) Qwen4-35B-A3B Compact (12 GB, 32K)     v2 Asym MoE, 10.8 GiB weights (shared sidecars)\n"
              "Type the number and press Enter [{d}]: ",
    },
    "picked": {"ja": "モデル: {m}", "en": "Model: {m}"},
    # image input of Inkling-2 Mini: said only while INK2_IMAGE is on
    "img_ask": {
        "ja": "Inkling-2 Mini で画像を読むには、ファイルがもう 1 つ要ります（約 {g} GB）。いまダウンロードしますか？ [Y/n]: ",
        "en": "Image input for Inkling-2 Mini needs one more file (about {g} GB). Download it now? [Y/n]: ",
    },
    "img_later": {
        "ja": "Inkling-2 Mini は文章だけで使います。画像も使う時は START.cmd --image-file（約 {g} GB）。",
        "en": "Inkling-2 Mini runs with text only. For image input: START.cmd --image-file (about {g} GB).",
    },
    "img_undone": {"ja": "前回は画像用のファイルを入れる途中で止まりました。フォルダーを前の状態に戻しました。",
                   "en": "The last start stopped while it put the file for image input in place. The folder was put back as it was."},
    "img_have": {"ja": "--image-file: 画像用のファイルはもう入っています。ダウンロードはしません。",
                 "en": "--image-file: the file for image input is already there. Nothing is downloaded."},
    "img_not_dir": {"ja": "--image-file: --model-dir のフォルダーは変えません。画像用のファイルはダウンロードしません。",
                    "en": "--image-file: a --model-dir folder is never changed. The file for image input is not downloaded."},
    "img_not_model": {"ja": "--image-file: 画像用のファイルは Inkling-2 Mini だけのものです。このモデルでは何もしません。",
                      "en": "--image-file: the file for image input is for Inkling-2 Mini only. Nothing to do for this model."},
    "img_get": {"ja": "画像用のファイルをダウンロードします（約 {g} GB）。", "en": "Downloading the file for image input (about {g} GB)."},
    "img_done": {"ja": "画像用のファイルを確かめて入れました。画像も使えます。",
                 "en": "The file for image input was checked and put in place. Images work now."},
    "img_fail": {
        "ja": "画像用のファイルをダウンロードできませんでした（{e}）。文章だけで続けます。",
        "en": "The file for image input could not be downloaded ({e}). Going on with text only.",
    },
    "img_bad": {
        "ja": "画像用のファイルが公開の値と違うので使いません（{e}）。文章だけで続けます。",
        "en": "The file for image input differs from the published values and was not used ({e}). Going on with text only.",
    },
    "img_disk": {
        "ja": "空き容量が足りないので、画像用のファイル（約 {g} GB）は入れません。文章だけで続けます。",
        "en": "Not enough free disk space for the file for image input (about {g} GB). Going on with text only.",
    },
    # @GENERATED_T_MODELS@
    "checks_done": {"ja": "点検は済んでいます（飛ばします）。", "en": "The checks were done before (skipped)."},
    "checks_skipped": {"ja": "--skip-checks なので点検はしません（出力が正しいかは確かめていません）。",
                       "en": "The checks are not run (--skip-checks): the output has not been checked."},
    "engine_have": {"ja": "エンジンは準備済みです。", "en": "The engine is already in place."},
    "engine_local": {"ja": "このフォルダーにある {z} を使います。", "en": "Using {z} from this folder."},
    "engine_get": {"ja": "ダウンロード中: {u}", "en": "Downloading: {u}"},
    "sha_ok": {"ja": "SHA-256 は公開ページの値と同じです。", "en": "The SHA-256 matches the published one."},
    "engine_wait": {"ja": "前のサーバーが終わるのを待っています（数秒かかることがあります）。",
                    "en": "Waiting for the server that ran before to end (this can take a few seconds)."},
    "engine_busy": {
        "ja": "エンジンのフォルダーを置き換えられませんでした。使用中のファイルがあります: {p}\n"
              "ほかの YASAKANI の画面を閉じて、もう一度 START.cmd を開いてください。",
        "en": "The engine folder could not be replaced: a file in it is in use: {p}\n"
              "Close the other YASAKANI windows and run START.cmd again."},
    "sha_bad": {
        "ja": "SHA-256 が違います（ダウンロードが壊れたか、別のファイルです）。使わずに止めました。もう一度試してください。\n  期待: {e}\n  実際: {a}",
        "en": "The SHA-256 differs (broken download or a different file). It was not used; please try again.\n  expected: {e}\n  got:      {a}",
    },
    "dl_fail": {
        "ja": "ダウンロードできませんでした: {e}\nインターネットの接続を確かめて、もう一度 START.cmd をダブルクリックしてください（続きから始まります）。",
        "en": "The download failed: {e}\nCheck the internet connection and double-click START.cmd again (it continues where it stopped).",
    },
    "venv_have": {"ja": "Python の環境は準備済みです。", "en": "The Python environment is already in place."},
    "pip_fail": {
        "ja": "パッケージを入れられませんでした。上のメッセージを確かめてください。",
        "en": "Installing the package failed. See the messages above.",
    },
    "pillow_none": {
        "ja": "画像の入力に使う Pillow を入れられませんでした。文章はこれまで通り使えます。画像も使う時は、"
              "コマンドプロンプトで次を実行してください（PowerShell では先頭に & と空白を付けます）:\n"
              "  \"{p}\" -m pip install Pillow",
        "en": "Pillow (needed for image input) could not be installed. Text works as before. For images, run this in a "
              "command prompt (in PowerShell, put & and a space in front):\n  \"{p}\" -m pip install Pillow",
    },
    "pillow_need": {
        "ja": "Python の環境に Pillow が無いので、画像はまだ使えません（文章は使えます）。"
              "コマンドプロンプトで次を実行すると使えます（PowerShell では先頭に & と空白を付けます）:\n"
              "  \"{p}\" -m pip install Pillow",
        "en": "Image input will not work until Pillow is added to the Python environment (text works). Run this in a "
              "command prompt (in PowerShell, put & and a space in front):\n  \"{p}\" -m pip install Pillow",
    },
    "pillow_add": {"ja": "画像の入力に使う Pillow を Python の環境に入れます。",
                   "en": "Adding Pillow (needed for image input) to the Python environment."},
    "model_have": {"ja": "モデルは準備済みです: {p}", "en": "The model is already in place: {p}"},
    "model_get": {
        "ja": "Hugging Face から {r} をダウンロードします（約 {g} GB。回線によっては時間がかかります）。",
        "en": "Downloading {r} from Hugging Face (about {g} GB; this can take a while).",
    },
    "model_test_src": {
        "ja": "試験用: モデルのファイルを {p} から入れます（{v}。Hugging Face には問い合わせません）。",
        "en": "Test only: the model files come from {p} ({v}; Hugging Face is not asked).",
    },
    "retry_dl": {"ja": "もう一度、別の方法で試します。", "en": "Trying once more with another transfer method."},
    "run": {"ja": "> yasakani {c}", "en": "> yasakani {c}"},
    "check_fail": {
        "ja": "「yasakani {c}」が失敗しました（終了コード {rc}）。上のメッセージを確かめてください。\n"
              "よくある原因: ほかのプログラムが GPU のメモリを使っている、ドライバーが古い、Visual C++ ランタイムが無い。\n"
              "FAQ: {r}/blob/main/docs/FAQ.ja.md",
        "en": "`yasakani {c}` failed (exit code {rc}). See the messages above.\n"
              "Common causes: another program is using the GPU memory, an old driver, or the Visual C++ runtime is missing.\n"
              "FAQ: {r}/blob/main/docs/FAQ.md",
    },
    "checks_ok": {
        "ja": "点検はすべて合格です。このパソコンは、公開されている基準と同じ出力を再現しました。",
        "en": "All checks passed. This computer reproduces the published reference output.",
    },
    "q4_check_skip": {
        "ja": "この Qwen4 フォルダーには基準・チェックサムが含まれないため、yasakani {c} は飛ばして続けます。",
        "en": "This Qwen4 folder has no checksum/reference file for `yasakani {c}`; skipping this check and continuing.",
    },
    "q4_checks_partial": {
        "ja": "利用可能な点検は合格しました（基準ファイルが無いため {s} は省略）。このまま続けます。",
        "en": "Available checks passed (skipped {s} because no checksum/reference file is in this folder). Continuing.",
    },
    "checks_other": {
        "ja": "info と verify は合格です。selfcheck の出力は RTX 5090 で作った基準と途中から違いましたが、基準の文章を読ませたときの予測は"
              "\nRTX 5090 と許容範囲内で一致し、この GPU 自身が生成した文章を読み直した結果も一致しました。"
              "\nこの GPU 向けの最適化と動作の確認はしていません。おかしな出力が続くときは、yasakani info の結果を添えて"
              "\nGitHub の Issues で知らせてください。このまま続けます。",
        "en": "info and verify passed. The output of selfcheck differs part-way from the reference, which was made on an RTX 5090, but when\n"
              "this GPU reads the reference text its predictions agree with the RTX 5090's within the tolerances, and it also agrees with\n"
              "itself when it reads its own output again. YASAKANI has not been optimized or tested on this GPU. If the output looks wrong,\n"
              "please report it on GitHub Issues with the output of yasakani info. Going on.",
    },
    "selfcheck_fail_other": {
        "ja": "selfcheck が不合格でした（終了コード {rc}）。この GPU の予測が、RTX 5090 の基準と許容範囲を超えて違うか、この GPU 自身が"
              "\n生成した文章と合いません（上の表示）。verify は合格なので、この GPU ではエンジンが正しく計算できていない恐れがあります。"
              "\nyasakani info と selfcheck の表示を添えて GitHub の Issues で知らせてください: {r}/issues"
              "\nそれでも使うときは、コマンドプロンプトで START.cmd --skip-checks と打つと点検を飛ばして進みます（出力が正しい保証はありません）。",
        "en": "selfcheck failed (exit code {rc}). This GPU's predictions differ from the RTX 5090's reference by more than the tolerances, or\n"
              "they do not agree with what this GPU generated itself (see above). verify passed, so the engine may not compute correctly\n"
              "on this GPU. Please report it on GitHub Issues with the output of yasakani info and of selfcheck: {r}/issues\n"
              "To use it anyway, type START.cmd --skip-checks in a command prompt: the checks are skipped (the output may be wrong).",
    },
    "menu": {
        "ja": "\n何をしますか？\n"
              "  1) ブラウザーで開く〈おすすめ〉 （チャット・速さの測定・モデルの切り替え）\n"
              "  2) 速さを測る                   （yasakani bench）\n"
              "  3) 先読みあり・なしを比べる     （技術の解説の数字を、このパソコンで確認します。1 分ほど）\n"
              "  4) この画面でチャット           （yasakani chat。終わる時は /exit）\n"
              "  5) サーバーを起動               （OpenAI 互換。http://127.0.0.1:8765/v1 。止める時は Ctrl+C）\n"
              "  6) 終わる\n"
              "番号を入れて Enter [{d}]: ",
        "en": "\nWhat next?\n"
              "  1) open in the browser (recommended)  (chat, speed test, model switch)\n"
              "  2) measure the speed                  (yasakani bench)\n"
              "  3) compare look-ahead on and off      (checks the numbers of the technical notes on this PC; about a minute)\n"
              "  4) chat in this window                (yasakani chat; type /exit to leave)\n"
              "  5) start the server                   (OpenAI-compatible, http://127.0.0.1:8765/v1 ; Ctrl+C stops it)\n"
              "  6) quit\n"
              "Type the number and press Enter [{d}]: ",
    },
    "direct": {
        "ja": "{m}で、ブラウザーの画面を開きます（このモデルの点検は済んでいます）。\n"
              "メニューを出す時は、このフォルダーで開いたコマンドプロンプトで START.cmd --menu と打ってください。",
        "en": "Opening the page in your browser with the {m} (this model passed its checks before).\n"
              "For the menu, type START.cmd --menu in a command prompt opened in this folder.",
    },
    "web_boot": {
        "ja": "サーバーを起動します（モデルの読み込みに 1 分ほどかかることがあります）。",
        "en": "Starting the server (loading the model can take about a minute).",
    },
    "web_ready": {
        "ja": "\nブラウザーの画面を開きます: {u}\n"
              "（開かない時は、上のアドレスをブラウザーに入れてください）\n"
              "モデルの読み込みが終わると、そのままチャットできます。\n"
              "終わる時は、ブラウザーの終了ボタンか、この画面で Enter を押してください。",
        "en": "\nOpening the page in your browser: {u}\n"
              "(If no browser window opens, type the address above into your browser.)\n"
              "The chat works as soon as the model is loaded.\n"
              "To stop, use the quit button of the page or press Enter in this window.",
    },
    "web_ready_manual": {
        "ja": "\nブラウザーで次のアドレスを開いてください: {u}\n"
              "モデルの読み込みが終わると、そのままチャットできます。\n"
              "終わる時は、ブラウザーの終了ボタンか、この画面で Enter を押してください。",
        "en": "\nOpen this address in your browser: {u}\n"
              "The chat works as soon as the model is loaded.\n"
              "To stop, use the quit button of the page or press Enter in this window.",
    },
    "web_again": {
        "ja": "\nブラウザーの画面はそのまま使えます: {u}\n"
              "終わる時は、ブラウザーの終了ボタンか、この画面で Enter を押してください。",
        "en": "\nThe page in your browser goes on at the same address: {u}\n"
              "To stop, use the quit button of the page or press Enter in this window.",
    },
    "web_moved": {
        "ja": "前のアドレスを使えないので、新しいアドレスで開きます。前のタブは閉じてください。",
        "en": "The address used before is not free, so the page opens at a new address. Please close the old tab.",
    },
    "web_loaded": {
        "ja": "モデルの読み込みが終わりました（{s} 秒）。ブラウザーでチャットできます。",
        "en": "The model is loaded ({s} s). The chat in the browser is ready.",
    },
    "web_quit": {
        "ja": "ブラウザーの終了ボタンが押されました。サーバーを止めます。",
        "en": "The quit button of the page was pressed. Stopping the server.",
    },
    "web_switch": {
        "ja": "ブラウザーの画面で{m}が選ばれました。サーバーを止めて、モデルを読み込み直します。",
        "en": "The page picked the {m}. Stopping the server and loading that model.",
    },
    "web_dl_switch": {
        "ja": "ブラウザーの画面で{m}の取得と切り替えが選ばれました。サーバーを止めてダウンロードします。",
        "en": "The page asked to download and switch to the {m}. Stopping the server and fetching that model.",
    },
    "web_loop_switch": {
        "ja": "ブラウザーの画面で LOOPthinkingモード（T={t}）への切り替えが選ばれました。サーバーを再起動します。",
        "en": "The page selected LOOPthinking mode (T={t}). Restarting the server.",
    },
    "loop_dl": {
        "ja": "LOOPthinkingモード用アダプター（Looped Qwen3.8-27B・約 251 MB・MIT）を取得しています…",
        "en": "Downloading optional LOOPthinking adapter (Looped Qwen3.8-27B, ~251 MB, MIT)...",
    },
    "loop_dl_qwen4": {
        "ja": "LOOPthinkingモード用アダプター（Looped-Qwen4-35B-A3B・約 48.9 MB・MIT・sliderforthewin/Looped-Qwen4-35B-A3B）を取得しています…",
        "en": "Downloading optional LOOPthinking adapter (Looped-Qwen4-35B-A3B, ~48.9 MB, MIT, sliderforthewin/Looped-Qwen4-35B-A3B)...",
    },
    "loop_dl_fail": {
        "ja": "LOOPthinkingモード用アダプターを取得できませんでした（{e}）。標準モード（T=1）のまま続けます。",
        "en": "Could not download the LOOPthinking adapter ({e}). Keeping standard mode (T=1).",
    },
    "dl_switch_back": {
        "ja": "{m}を取得できなかったので、{o}に戻します。",
        "en": "The {m} could not be fetched, so going back to the {o}.",
    },
    "switch_back": {
        "ja": "{m}は点検に合格しなかったので、{o}に戻します。",
        "en": "The {m} did not pass the checks, so going back to the {o}.",
    },
    "cmp_qwen_only": {
        "ja": "先読みあり・なしの比べは、Qwen3.8 のモデルだけで使えます。",
        "en": "The look-ahead comparison works with the Qwen3.8 models only.",
    },
    "cmp_nofile": {
        "ja": "lookahead_check.py が見つかりません: {p}\nzip をもう一度展開してください。",
        "en": "lookahead_check.py was not found: {p}\nUnpack the zip again.",
    },
    "web_fail": {
        "ja": "サーバーを起動できませんでした。上のメッセージを確かめてください。",
        "en": "The server did not start. See the messages above.",
    },
    "web_died": {
        "ja": "サーバーが途中で止まりました。上のメッセージを確認してください。",
        "en": "The server stopped while it was running. See the messages above.",
    },
    "web_nopage": {
        "ja": "chat.html が見つかりません: {p}\nzip をもう一度展開してください。",
        "en": "chat.html was not found: {p}\nUnpack the zip again.",
    },
    "web_end": {"ja": "チャットを終わりました。", "en": "The chat was stopped."},
    "load_note": {
        "ja": "（モデルを読み込みます。初回は 1 分ほどかかることがあります）",
        "en": "(loading the model; the first time this can take about a minute)",
    },
    "again": {
        "ja": "次からも START.cmd をダブルクリックするだけです（済んだ手順は飛ばします）。\n"
              "自分でコマンドを打つときの設定は {f} に書きました。",
        "en": "Next time just double-click START.cmd again (finished steps are skipped).\n"
              "The settings for typing commands yourself are in {f}.",
    },
    "again_direct": {
        "ja": "次からは START.cmd をダブルクリックすると、ブラウザーの画面が直接開きます。\n"
              "メニューを出す時は、このフォルダーで開いたコマンドプロンプトで START.cmd --menu と打ってください。\n"
              "自分でコマンドを打つ時の設定は {f} に書きました。",
        "en": "Next time, double-clicking START.cmd opens the page in your browser directly.\n"
              "For the menu, type START.cmd --menu in a command prompt opened in this folder.\n"
              "The settings for typing commands yourself are in {f}.",
    },
    "bye": {"ja": "終了します。", "en": "Bye."},
    "stopped": {"ja": "中止しました。", "en": "Stopped."},
    "menu_update": {
        "ja": "  7) 新しい版を確認する           （github.com に問い合わせます）\n",
        "en": "  7) check for a new version            (asks github.com)\n",
    },
    "upd_line": {
        "ja": "github.com に新しい版を問い合わせます（1 回だけ。このパソコンの情報は送りません。止めるときは --no-update-check）",
        "en": "Asking github.com for a new version (one request; nothing about this PC is sent; --no-update-check turns this off)",
    },
    "upd_latest": {"ja": "最新の版です（{v}）。", "en": "This is the latest version ({v})."},
    "upd_fail": {
        "ja": "新しい版を確かめられませんでした（{e}）。このまま続けます。",
        "en": "Could not check for a new version ({e}). Going on.",
    },
    "upd_found": {
        "ja": "新しい版があります: {o} → {n}\n  {u}",
        "en": "A new version is available: {o} -> {n}\n  {u}",
    },
    "upd_ask": {
        "ja": "いま更新しますか？（モデルはそのまま使います） [y/N]: ",
        "en": "Update now? (The models are kept.) [y/N]: ",
    },
    "upd_later": {
        "ja": "更新しません。あとで更新するときは、メニューの 7 か START.cmd --action update です。",
        "en": "Not updating. To update later, use 7 in the menu or START.cmd --action update.",
    },
    "upd_page": {
        "ja": "新しい版があります: {o} → {n}\n"
              "更新する時は、ブラウザーの画面の更新ボタンを押すか、START.cmd --action update を使ってください。",
        "en": "A new version is available: {o} -> {n}\n"
              "To update, press the update button of the page or use START.cmd --action update.",
    },
    "upd_get": {"ja": "ダウンロード中: {u}", "en": "Downloading: {u}"},
    "upd_sha_ok": {"ja": "SHA-256 は、その版の SHA256SUMS.txt の値と同じです。", "en": "The SHA-256 matches the release's SHA256SUMS.txt."},
    "upd_bad": {
        "ja": "更新をやめました: {e}\n今の版はそのままです。",
        "en": "The update was stopped: {e}\nThe current version is unchanged.",
    },
    "upd_backup": {"ja": "今の起動ファイルを控えました: {p}", "en": "The current start files were copied to {p}"},
    "upd_done": {
        "ja": "起動ファイルを {n} に入れ替えました。新しい版を起動します（エンジンとパッケージは新しい版が入れ直します）。\n"
              "元に戻すときは: START.cmd --action rollback",
        "en": "The start files are now those of {n}. Starting the new version (it installs its own engine and package).\n"
              "To go back: START.cmd --action rollback",
    },
    "upd_web": {
        "ja": "チャットの画面から更新が頼まれました。サーバーを止めて更新します。",
        "en": "The chat page asked for the update. Stopping the server and updating.",
    },
    "upd_off": {
        "ja": "新しい版の自動の確認を止めました（--update-check で戻せます）。",
        "en": "The automatic check for a new version is off now (--update-check turns it on again).",
    },
    "upd_on": {"ja": "新しい版の自動の確認を使います（起動のたび。1 時間に 1 回まで）。",
               "en": "The automatic check for a new version is on (at every start, at most once an hour)."},
    "upd_dev": {
        "ja": "開発用: 更新の問い合わせ先を {u} にしています（GitHub ではありません）。",
        "en": "Development only: updates are looked up at {u} (not GitHub).",
    },
    "rb_none": {"ja": "戻せる控えがありません。", "en": "There is no backup to go back to."},
    "rb_ask": {
        "ja": "起動ファイルを {o} に戻しますか？ [y/N]: ",
        "en": "Put the start files of {o} back? [y/N]: ",
    },
    "rb_done_model": {
        "ja": "起動ファイルを {o} に戻しました。{o} は{m}を使えません。START.cmd を起動して、モデルを選び直してください。",
        "en": "The start files of {o} are back. Version {o} cannot use the {m}. Start START.cmd again and choose a model.",
    },
    "rb_done": {
        "ja": "起動ファイルを {o} に戻しました。その版を起動します（エンジンとパッケージもその版のものに入れ直します）。",
        "en": "The start files of {o} are back. Starting that version (it installs its own engine and package again).",
    },
}


class Ui:
    def __init__(self, lang):
        self.lang = lang

    def t(self, key, **kw):
        s = T[key].get(self.lang) or T[key]["en"]
        return s.format(**kw) if kw else s

    def say(self, key, **kw):
        print(self.t(key, **kw), flush=True)

    def step(self, i, n, key):
        print("\n" + "=" * 72, flush=True)
        print(self.t("step", i=i, n=n, t=self.t(key)), flush=True)
        print("=" * 72, flush=True)

