YASAKANI harness 0.5.2
======================

日本語
------
このパソコンのモデルが動かす「エージェントの画面」を、ブラウザーで開くための起動ファイルです。
モデルが、作業フォルダーのファイルを読み書きしたり、コマンドを実行したりしながら、頼まれた作業を進めます。
（v0.5.2 では、クイックスタートのブラウザー画面「エージェント」タブからも直接起動できるようになりました。）

画面は DeepSeek Harness（DeepSeek 社が MIT ライセンスで公開しているソフト。https://github.com/deepseek-ai/deepseek-harness）
を、書きかえずにそのまま使っています。YASAKANI が足しているのは、設定のファイルと、日本語の表示だけです。
YASAKANI は DeepSeek 社とは関係のない個人の開発で、この組み合わせは公式の物ではありません。

使い方
  1. 先に、クイックスタート（yasakani-quickstart-0.5.2.zip の START.cmd）を最後まで済ませます。
  2. この zip を、クイックスタートのフォルダーの中か、その隣に展開します（英数字だけの場所）。
  3. START_HARNESS.cmd をダブルクリックします。ブラウザーに画面が開きます。
  4. 終わる時は、黒い窓で Ctrl+C を押します。

START_HARNESS.cmd がすること
  - クイックスタートが入れたエンジン、Python 環境（venv）、モデルのフォルダーを探す（クイックスタートの中身は書きかえません）
  - Node.js 24 以上が無ければ、nodejs.org から取ってきて、このフォルダーの中だけに置く（約 37 MB。SHA-256 を確認します）
  - 初めての起動の時、DeepSeek Harness 0.2.1-rc.2 を npm から入れる（約 600 個のパッケージ、約 730 MB。
    固定したロックファイルの版とチェックサムの通りに入れます）
  - クイックスタートの yasakani パッケージでモデルのサーバーを起動する
  - DeepSeek Harness を起動して、ブラウザーで画面を開く

知っておくこと
  - 入れた物は、全て「harness」フォルダーの中に置きます（DeepSeek Harness、Node.js、設定、会話の記録、作業フォルダー、
    一時ファイル）。パソコン全体には何も入れません。やめる時は、harness フォルダーを消すだけです。
  - すでに DeepSeek Harness を使っていても、その設定や会話には触りません（別のフォルダー、別のポート番号で動きます）。
  - モデルとのやりとりは、このパソコンの中だけで行われます（127.0.0.1）。DeepSeek 社への送信（OTel テレメトリ・利用状況解析・
    評価ボタン・セッションログのアップロード・DeepSeek アカウント連携・DeepSeek クラウド検索／API）は、環境変数
    `DSH_TELEMETRY_DISABLED=1` と 18 個のプラグイン無効化パッチで起動時に完全に停止しています（匿名ユーザー ID ファイルも
    作成しません）。ただし、モデルに Web のページを取りに行かせると、その通信は外に出ます。
  - `--loop 2..3`（LOOPthinkingモード）にも対応しています。クイックスタート側で設定したループ回数も引き継ぎます。
  - モデルがファイルを書きかえてよいかどうかは、入力欄の下で選べます（読み取り専用／作業フォルダーへの書き込み）。
    モデルはコマンドも実行できます。大事なファイルのある場所を作業フォルダーにする時は、気をつけてください。
  - 最初は、一番長く考える設定（思考量 high）です。入力欄の下のモデル名のボタンから変えられます。
  - クイックスタートで取得した全6モデル（品質・最速・最高品質・軽量〔12 GB〜〕・Inkling-2 Mini〔画像対応〕・Gemma 4 31B〔3-bit〕）に対応しています。
    モデルを 2 つ以上入れてある時は、入力欄の下のモデル名のボタンで切り替えられます（GPU に載せかえるので、10 秒ほどかかります）。
  - 1 回の返事は最大 98,304 トークンまで（短い文脈で開いた時はその半分まで、考える分も含みます）。考える量が上限の半分を超えると、
    そこで切り上げて答えに進みます。会話が長くなって入りきらなくなる前に、DeepSeek Harness が古い部分を要約して続けます。
  - 画面に出る速さ（tok/s）は DeepSeek Harness が計算した値で、YASAKANI の測定とは数え方が違います。
    速さは、クイックスタートの「速さを測る」で確認してください。
  - DeepSeek Harness は試験版（0.2.1-rc.2）に固定しています。配布元（npm）から消えると、入れられなくなります。
  - 配布ファイルにはコード署名がありません。Windows が警告を出したら、発行元と入手先を確認したうえで実行してください。

確認したこと（Windows 11 と RTX 5090 のパソコン 1 台）
  会話、ファイルの読み書きと編集、コマンドの実行、考えている様子の表示、書きかえの許可をたずねる動き、長い会話（要約と続行）、
  日本語の表示、複数モデルの切り替え、考える量の上限、Node.js の自動取得。通信を見張った試験では、このパソコンの外への接続は 0 件でした。

確認していないこと
  Python も Node.js も入っていないまっさらな Windows、RTX 5090 以外の GPU、1 回のツールの結果だけで文脈より大きくなる場合。

ライセンス
  YASAKANI の部分（START_HARNESS.cmd と harness_files\harness.py）は Apache License 2.0 です。
  日本語の表示プラグインは、DeepSeek Harness の画面の文を訳した物で、MIT License です（プラグインフォルダー内の LICENSE）。
  DeepSeek Harness と Node.js は同梱していません。それぞれのライセンスで、配布元から入ります。

English
-------
A starter that opens an agent screen in your browser, run by the model on this computer. The model reads and writes files
in a work folder and runs commands to do what you ask.

The screen is DeepSeek Harness (open-source software by DeepSeek, MIT license; https://github.com/deepseek-ai/deepseek-harness),
used unchanged. YASAKANI adds a settings file and a Japanese language pack, nothing else.
YASAKANI is an independent project, not affiliated with DeepSeek; this combination is not an official product.

How to use
  1. Run the quickstart first (START.cmd of yasakani-quickstart-0.5.2.zip), to the end.
     (Since v0.5.2, you can also start DeepSeek Harness directly from the "Agent" tab of the quickstart browser page.)
  2. Unpack this zip into the quickstart folder or next to it (a plain ASCII path).
  3. Double-click START_HARNESS.cmd. The screen opens in your browser.
  4. To stop, press Ctrl+C in the black window.

What START_HARNESS.cmd does
  - finds the engine, Python environment (venv) and models the quickstart installed (nothing of the quickstart is changed)
  - if there is no Node.js 24 or newer, fetches Node.js from nodejs.org into this folder only (about 37 MB, SHA-256 checked)
  - on first use, installs DeepSeek Harness 0.2.1-rc.2 from npm (about 600 packages, about 730 MB; pinned by lockfile and checksums)
  - starts the model server using the quickstart's installed yasakani package
  - starts DeepSeek Harness and opens the screen in your browser

Good to know
  - Everything is kept in the folder "harness" (DeepSeek Harness, Node.js, settings, session records, the work folder, temporary
    files). Nothing is installed system-wide. To remove it, delete the folder "harness".
  - A DeepSeek Harness you already use is not touched: this one has its own folders and its own port.
  - Everything between the screen and the model stays on this computer (127.0.0.1). All DeepSeek outbound features (OTel telemetry,
    product analytics, feedback buttons, session-log upload, package inventory upload, DeepSeek account login, and DeepSeek cloud
    LLM/search providers) are disabled at boot via `DSH_TELEMETRY_DISABLED=1` and 18 disabled plugin rows (no `.anonymous-user-id`
    is created). If you let the model fetch a web page, that request does leave the computer.
  - Supports `--loop 2..3` (LOOPthinking mode for Qwen3.8) and inherits the quickstart loop setting.
  - "Read Only / Workspace Write" under the message box decides whether the model may change files. The model can also run
    commands. Take care when the work folder holds files that matter.
  - A new session starts with the model's longest thinking setting (high). The button with the model name, under the message
    box, changes it.
  - All six models of the quickstart are supported (quality, fastest, max-quality, lightweight for 12 GB+, Inkling-2 Mini
    with image input when its vision file is present, and Gemma 4 31B 3-bit). With two or more models installed, the model button switches between
    them (reloading the GPU takes about 10 seconds).
  - One reply may take up to 98,304 tokens (or half of a smaller context), thinking included. A thinking longer than half the
    reply limit is closed there and the model goes on to the answer. Before a long conversation stops fitting, DeepSeek Harness
    summarizes the older part and continues.
  - The speed on the screen (tok/s) is computed by DeepSeek Harness and is not counted the way YASAKANI measures. Use "measure
    the speed" of the quickstart for that.
  - DeepSeek Harness is pinned to a release candidate (0.2.1-rc.2). If it is removed from npm, it can no longer be installed.
  - The files are not code-signed. If Windows shows a warning, check the publisher and the source before you run them.

What was checked (one PC with Windows 11 and an RTX 5090)
  Chat, reading, writing and editing files, running commands, the live view of the thinking, asking before a change, a long
  conversation (summary and continuation), the Japanese screen, switching across models, the limit on the thinking, fetching
  Node.js. In the tests that watched the network there were 0 connections to outside this computer.

What was not checked
  A fresh Windows with neither Python nor Node.js, GPUs other than the RTX 5090, a single tool result larger than the context.

License
  The YASAKANI parts (START_HARNESS.cmd and harness_files\harness.py): Apache License 2.0.
  The Japanese language pack plugin is a translation of the screen texts of DeepSeek Harness: MIT License (see LICENSE in the
  plugin folder). DeepSeek Harness and Node.js are not included; they are installed from their own sources under their own licenses.
