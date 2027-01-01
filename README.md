# 紡 TSUMUGI — llama.cpp 版（Daily-04）

ローカル LLM に「長期記憶」を持たせる個人実験プロジェクト **紡（TSUMUGI）** の、llama.cpp 上で日常利用するための実装です。
会話の内容を数値記憶（L5）として保存し、**推論サーバーを完全に再起動しても、新しいチャットで覚えています**。

ベースモデルは Gemma 4 12B（TrevorJS による uncensored 版の GGUF 変換、Q8_0）。推論は llama.cpp（CUDA 版）で、記憶の読み書きは llama.cpp 本体に組み込んだ Pure-L5 パッチ（Writer / Reader）が担います。
v1.1.0 から **Gemma 4 E4B** にも対応しました（後述「Gemma 4 E4B 対応」）。
v1.2.0 から **Gemma 4 31B** にも対応しました（後述「Gemma 4 31B 対応」）。

> これは研究・個人利用のための実験実装です。完成品ではありません。「既知の制限」を読んでから使ってください。

## できること

- **長期記憶**：会話の中で出た予定・好み・相談などを自動で記憶し、別チャットや再起動後にも想起します。予定の変更（延期・取消・場所だけの変更など）にも追従します。
- **再起動しても覚えている**：推論サーバーを停止→別プロセスで再起動→履歴ゼロの新規チャット、でも記憶が戻ります（実演動画1）。
- **紡自身の好み**：紡が自分で選んだこと（例：壁紙に「静かな森の中の湖」）を、本人の記憶とは別の持ち主として保存し、後の選択にも表れます（実演動画2）。
- **ネット検索と画像**：質問に応じて Web 検索し、出典 URL 付きで回答します。関連画像を検索してチャット内に表示することもできます。「深く調べて」モード（複数クエリ→本文取得→追加検索→出典付き統合）も実験的に入っています。
- **スマホ対応**：レスポンシブ UI＋PWA（ホーム画面に追加可能）。Tailscale Serve 経由で自分の端末だけから使う構成を想定しています。使っていないときは GPU を自動解放し、次に開いたときに自動で読み込みます。
- **画像認識**：写真を送ると内容を見て会話できます（mmproj 使用）。

## 実演動画

- 動画1「サーバーを落としても、AIは覚えてる？」— 予定を伝える→変更→サーバー停止（接続拒否）→別 PID で再起動→新規チャットで想起（約60秒）
- 動画2「AIは、自分で選んだ『好き』も覚えてる？」— 紡自身の好みの保存と再起動後の想起（約78秒）

（動画ファイルは本リポジトリの Release（v1.0.0）にアセットとして添付しています。どちらも台本なし・実プロセスの実録です）

## セットアップ（概要）

前提：Linux、NVIDIA GPU（検証環境は Tesla V100 32GB。モデル＋KV で約14GB の VRAM を使います）、CUDA 版 llama.cpp がビルドできる環境。

1. llama.cpp を b11177 相当で用意し、`patch/tsumugi_l5.patch`（14ファイル、+655行）と `patch/webui-harness.patch` を当てて CUDA でビルドします。
2. モデルの GGUF は本リポジトリには含めていません。原典の Hugging Face リポジトリ **TrevorJS/gemma-4-12B-it-uncensored** から Q8_0 の GGUF（約12.7GB）と、mmproj（Vision 用）を各自で取得してください。同じファイルの無改変ミラー（Apache 2.0）を Hugging Face の **kabe0515/tsumugi-gemma4-12b-gguf**（https://huggingface.co/kabe0515/tsumugi-gemma4-12b-gguf）でも配布しています。
3. 学習済みゲート重み `tsumugi_gates.npz`（L34 ゲート／L5 マッチャー、約4MB）は、本リポジトリの `models/tsumugi_gates.npz` に同梱しています（これがないと記憶の読み書きが動作しません）。E4B 用のゲート `tsumugi_gates_e4b.npz`（post-L28 ゲート／L5 マッチャー、約2.6MB）も `models/tsumugi_gates_e4b.npz` に同梱しています。31B 用のゲート `tsumugi_gates_31b.npz`（post-L42 ゲート／L5 マッチャー、約5.5MB）も `models/tsumugi_gates_31b.npz` に同梱しています。
4. `scripts/` の Coordinator を起動し、ブラウザで WebUI を開きます。詳しい手順と受け入れ検証結果は `docs/` を参照してください。

## Gemma 4 E4B 対応（v1.1.0〜）

12B と同じ Pure-L5 機構を、Gemma 4 E4B（42層、hidden 2560）でも動作させる対応です。層パラメータはモデルプロファイルとして切り替えられます（E4B の確定値：挿入 L5＝`l5_inp 6`、ゲート post-L28＝`gate_inp 29`、splice 層＝`5`、`n_embd 2560`）。

- **PLE の壁と対策**：E4B は per-layer embeddings（PLE）を持ち、splice 区間の PLE 入力がプレースホルダトークン由来だと、差し込んだ記憶の内容がモデルに読めませんでした。対策として、splice ペイロードに元のトークンID列を持たせ、**PLE 入力だけを元トークンから再計算**します（主残差と層0〜5の埋め込み／KV は 12B と同条件のまま）。この改修は `patch/tsumugi_l5.patch` に含まれます。
- **モデルの入手先**：GGUF は本リポジトリに含めていません。Hugging Face の **kabe0515/tsumugi-gemma4-e4b-gguf**（https://huggingface.co/kabe0515/tsumugi-gemma4-e4b-gguf）で、TrevorJS 版 Q8_0 の無改変ミラーと unsloth 公式の mmproj を配布しています。
- **ゲート**：E4B 用に新規学習した `models/tsumugi_gates_e4b.npz` を同梱しています（Release v1.1.0 のアセットにも添付）。
- **実測（Tesla V100 32GB）**：decode 約82 tok/s、VRAM 増分約7GB。受け入れ検証（復写・QA・記憶の保存と想起・再起動復元・訂正・削除・アイドル時の GPU 解放）は全項目合格し、12B 側の回帰もありませんでした。

起動はランチャーの環境変数でモデルプロファイルを切り替えます：

```bash
TSUMUGI_LCPP_MODEL=/path/to/gemma-4-E4B-it-uncensored-Q8_0.gguf \
TSUMUGI_LCPP_MMPROJ=/path/to/gemma-4-e4b-mmproj-f16.gguf \
TSUMUGI_LCPP_GATES="$PWD/models/tsumugi_gates_e4b.npz" \
TSUMUGI_LCPP_MODEL_FP=gemma4-e4b:96c455818ff64884:ddf46c21d707 \
TSUMUGI_LCPP_N_EMBD=2560 \
TSUMUGI_LCPP_GATE_INP=29 \
TSUMUGI_LCPP_LAYER_SPEC=gemma4-e4b:il=5:post_out_scale \
./tsumugi start --profile Daily-E4B
```

> **設計上の注意（token_ids）**：E4B では、記憶ごとに元のトークンID列を DB の `memories.token_ids` 列に保存します。トークンIDは語彙で文章へ可逆変換できるため、「生の記憶文をディスクに置かない」という従来原則とは緊張関係にありますが、PLE 再計算には構造上必須です（記憶一覧 API には含めていません）。12B の既存記憶は `token_ids = NULL` で無影響です。

## Gemma 4 31B 対応（v1.2.0〜）

12B と同じ Pure-L5 機構を、Gemma 4 31B（60層、hidden 5376）でも動作させる対応です。層パラメータはモデルプロファイルとして切り替えます（31B の確定値：挿入 L5＝`l5_inp 6`、ゲート post-L42＝`gate_inp 43`、splice 層＝`5`、`n_embd 5376`）。

- **追加改修は不要でした**：31B は E4B のような per-layer embeddings（PLE）を持たないため、splice は 12B と同型に通りました。v1.1.0 のプロファイル機構のまま、**コード変更なし**（環境変数＋ゲート＋プロファイルの追加のみ）で移植が成立しています。E4B で必要だった token_ids による PLE 再計算は、31B では有無で挙動が変わらないことを実測で確認しました。
- **量子化は Q4_K_M**：Q8_0 は約32.6GB で Tesla V100 32GB に載らないため、Q4_K_M（約18.7GB）を採用しています。
- **モデルの入手先**：GGUF は本リポジトリに含めていません。Hugging Face の **kabe0515/tsumugi-gemma4-31b-gguf**（https://huggingface.co/kabe0515/tsumugi-gemma4-31b-gguf）で、TrevorJS 版 Q4_K_M の無改変ミラー（Apache 2.0）と unsloth 公式の mmproj を配布しています。
- **ゲート**：31B 用に新規学習した `models/tsumugi_gates_31b.npz` を同梱しています（Release v1.2.0 のアセットにも添付）。ゲートの閾値 tau は 0.0039 と低めの値ですが、受け入れ検証の無関係質問では誤想起は観測されませんでした。
- **実測（Tesla V100 32GB）**：decode 約30.2 tok/s、VRAM 増分約24GB（ctx 16384）。受け入れ検証（復写・QA・記憶の保存と想起・再起動復元・訂正・削除・アイドル時の GPU 解放）は全項目合格しました。

起動はランチャーの環境変数でモデルプロファイルを切り替えます：

```bash
TSUMUGI_LCPP_MODEL=/path/to/gemma-4-31B-it-uncensored-Q4_K_M.gguf \
TSUMUGI_LCPP_MMPROJ=/path/to/gemma-4-31b-mmproj-f16.gguf \
TSUMUGI_LCPP_GATES="$PWD/models/tsumugi_gates_31b.npz" \
TSUMUGI_LCPP_MODEL_FP=gemma4-31b:14a465017c087e60:6edcca228213 \
TSUMUGI_LCPP_N_EMBD=5376 \
TSUMUGI_LCPP_GATE_INP=43 \
TSUMUGI_LCPP_LAYER_SPEC=gemma4-31b:il=5:post_out_scale \
./tsumugi start --profile Daily-31B
```

## 構成

| 部分 | 役割 |
|---|---|
| `patch/tsumugi_l5.patch` | llama.cpp への Pure-L5 組み込み（/tsumugi/encode、Layer-5 Reader 接続、モデルプロファイル切替、E4B の PLE 再計算） |
| `models/` | 学習済みゲート重み（12B 用 `tsumugi_gates.npz`／E4B 用 `tsumugi_gates_e4b.npz`／31B 用 `tsumugi_gates_31b.npz`） |
| `scripts/tsumugi_coord.py` | Coordinator：記憶の保存・想起の制御、検索連携、PWA 配信、アイドル時の GPU 解放 |
| `scripts/tsumugi_store.py` ほか | 記憶ストア、想起、自己記憶（好み）、対話ルーター、検索、深掘り検索 |
| `scripts/tsumugi-panel.js` | WebUI に記憶パネル・検索トグル等を追加する注入スクリプト |
| `scripts/pwa/` | PWA 用 manifest / Service Worker / アイコン |
| `tests/` | 単体テスト群 |
| `docs/` | 設計・受け入れ検証レポート（内部文書を一般化したもの） |

## 既知の制限（正直なところ）

- **読み出し→生成の変換が律速**です。想起した記憶を回答にうまく使えない場合があります（紡の研究全体を通じての主要な未解決課題）。
- **自己記憶（紡の好み）の保存は確率的**です。最初の発言だけでは保存されず、理由を聞くなど追加のやり取りで保存が成立することがあります。
- **検索・画像の品質は改善中**です。検索の発火判定やクエリ生成は改修を続けており、画像検索では検索エンジン側の結果次第で無関係な画像が混ざることがあります。ログイン必須・年齢制限のあるサイト（例：ピクシブの R-18）は直接閲覧できません。
- 記憶の自動保存は、仮定・否定・程度表現などを取り違えることがあります。記憶一覧から内容を確認・修正・削除できる仕組みはありますが、過信はしないでください。
- 検証は単一環境（V100 32GB、単一ユーザー、日本語の日常会話）での実測に基づきます。他環境での再現性は未確認です。
- ベースモデルは第三者による uncensored 版です。出力内容についての責任は利用者にあります。

## ライセンス

- 本プロジェクトのコード：**PolyForm Noncommercial License 1.0.0**（`LICENSE`）。非商用のみ許可します。紡 0.3 RC1（Qwen 版、別リポジトリで公開済み）と同一の方針です。
- llama.cpp 本体：MIT（上流のライセンスに従います）。本リポジトリはパッチ形式で提供します。
- ベースモデル（TrevorJS/gemma-4-12B-it-uncensored）：原典のライセンス表示は Apache-2.0 ですが、上流の Gemma の利用条件も関係し得ます。モデル重みは本リポジトリには含めていませんが、無改変ミラーを Hugging Face の kabe0515/tsumugi-gemma4-12b-gguf（https://huggingface.co/kabe0515/tsumugi-gemma4-12b-gguf）で Apache 2.0 の条件で再配布しています。取得と利用は原典の条件に従ってください。
  - 土台モデル：Gemma 4（Google）— https://huggingface.co/google/gemma-4-12B-it （ライセンス表示：Apache-2.0）
  - 使用する GGUF の原典：https://huggingface.co/TrevorJS/gemma-4-12B-it-uncensored

## 関連

- 紡 0.3 RC1（研究版、Qwen3.5-9B ベース）：https://github.com/kabedayo/tsumugi
