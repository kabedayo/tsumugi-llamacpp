# 紡（TSUMUGI）llama.cpp ネイティブ移植版

`llama.cpp`（公式 `b11177` / commit `1ab7e5ad2`）の C++ 計算グラフへ **紡（Pure-L5 数値記憶）** を直接移植し、`llama.cpp` 標準 WebUI 上でテキスト＋画像のマルチモーダル会話と永続記憶を 1 プロセス GPU 常駐で使えるローカルアプリです。

## 起動・停止・状態確認

どのディレクトリからでも実行できます。

```bash
# 起動（既定 personal プロファイル・標準 WebUI を http://127.0.0.1:18784 で開く）
~/tsumugi-llamacpp/tsumugi start

# ブラウザを自動で開かずに起動
~/tsumugi-llamacpp/tsumugi start --no-browser

# 状態確認（URL・PID・記憶件数・GPU VRAM）
~/tsumugi-llamacpp/tsumugi status

# 停止（coordinator と llama-server の両方を停止し、V100 の VRAM を解放）
~/tsumugi-llamacpp/tsumugi stop
```

- 公開 URL（ローカル限定）: `http://127.0.0.1:18784`
- 内部 C++ `llama-server`: `http://127.0.0.1:18785`（`127.0.0.1` のみバインド）
- プロファイル保存先: `~/tsumugi-llamacpp/profiles/personal/`（試験用の `acceptance` とは完全分離）

## 構成と Pure-L5 C++ 移植内容

- **ベース `llama.cpp`**: `ggml-org/llama.cpp` `b11177` (`1ab7e5ad2`)
  - ブランチ `baseline-b11177`: 無改造のロールバック用ベースライン（ビルド済み: `llama.cpp/build-baseline/bin/llama-server`）
  - ブランチ `tsumugi-l5`: 紡 Pure-L5 移植ブランチ（ビルド済み: `llama.cpp/build-tsumugi/bin/llama-server`）
  - 差分パッチ: `~/tsumugi-llamacpp/docs/tsumugi_l5.patch`（14ファイル、+655行）
- **C++ 計算グラフ内部での実装（PyTorch 12B 不使用）**:
  - **Pure-L5 Writer (`POST /tsumugi/encode`)**: Gemma 4 の Layer 5 出力（`t_layer_inp[6]`、`out_scale` 適用後）を fp16 数値テンソル `[T, 3840]` として抽出。クエリ時は Layer 34 出力（`t_layer_inp[35]`）の平均＋末尾ベクトルも同時抽出。
  - **Pure-L5 Reader（`src/models/gemma4.cpp` `il == 5`）**: GGML CUDA 計算グラフ内で `cur = ggml_add(ctx0, ggml_mul(ctx0, cur, inp_tsumugi->keep), inp_tsumugi->data)` を実行し、指定トークン位置の Layer 5 活性を数値記憶テンソルで直接置換。画像トークン（`ubatch->token == nullptr`）は上書きしない安全ガード付きで、`libmtmd` 画像処理と同一リクエスト内で共存。
  - **軽量 Coordinator (`scripts/tsumugi_coord.py`)**: NumPy + aiohttp のみ（PyTorch 不使用・VRAM 0 MiB）。Stage 1（L34 ゲート）と Stage 2a（L5 マッチャー）を CPU NumPy で実行し、Stage 2b（画像併用含む意味照合）・記憶判定・最終回答生成・L5 復元プレビューはすべて C++ `llama-server` に委譲。
- **標準 WebUI (`b11177` 公式 `llama-ui`)**:
  - クリップボタン・貼り付け（Ctrl+V）・ドラッグ＆ドロップによる画像添付、ストリーミング、停止、再生成、新しいチャットをそのまま維持。
  - 右上の紡コントロールバー（`scripts/tsumugi-panel.js`）から `思い出し ON/OFF`、`自動記憶 ON/OFF`、`プライベート ON/OFF`、`履歴保存 ON/OFF`（既定 OFF で再読込時にブラウザ IndexedDB を自動消去）、`記憶一覧`（C++ L5 復元確認・修正・削除）を操作可能。

## 使用モデル・量子化・出自

- **元モデル**: `~/models/TrevorJS-gemma-4-12B-it-uncensored`（`TrevorJS/gemma-4-12B-it-uncensored`、fingerprint: `gemma4-12b:e2f0ed5be6953ea5:78ae4c2903d5`）
- **テキスト＋統合本体 GGUF**: `~/tsumugi-llamacpp/models/trevorjs-gemma4-12b-q8_0.gguf`（`Q8_0`、約 12.7 GB、667 テンソル）
- **マルチモーダル投影 GGUF (`mmproj`)**: `~/tsumugi-llamacpp/models/trevorjs-gemma4-12b-mmproj-f16.gguf`（`F16`、約 117 MB、11 テンソル、`TrevorJS` 本体 `model.safetensors` 内の Gemma 4 Unified Vision 重みから変換）
- **NumPy ゲート重み**: `~/tsumugi-llamacpp/models/tsumugi_gates.npz`（Hybrid-02/03 学習済み L34 ゲート・L5 マッチャーを NumPy へ変換）
- **実測性能（Tesla V100-PCIE-32GB / CUDA 12.9 `sm_70` / `-ngl 99 -c 16384 -np 1 --reasoning off`）**:
  - VRAM 使用量: **13,868 MiB / 32,768 MiB**（停止後 **324 MiB** へ解放）
  - 生成速度: **約 44 tok/s**（テキスト単独・画像＋L5同時スプライスとも）

## 既存 Daily-03 との共存・記憶互換性

- **共存と同時起動注意**: 既存 `~/TSUMUGI-Daily03/`（ポート `18783`、PyTorch BF16 版）や `~/llama.cpp` には一切手を加えていません。ただし同一 V100（32GB）上で Daily-03 の PyTorch モデル（約 24 GB）と本アプリ（約 13.9 GB）を**同時に GPU ロードすると VRAM 不足**になります。`tsumugi start` は Daily-03 が GPU ロード中か自動検知して警告停止します（Daily-03 が待機中・アンロード済みならそのまま起動可能）。
- **旧 Daily-03 記憶との互換性（実測結果）**:
  - 検証の結果、旧 PyTorch BF16 で書き出した Pure-L5 テンソルと本 C++ Q8_0 の L5 表現のコサイン類似度は **`0.99945`** で、旧 BF16 テンソルを C++ Q8_0 に直接スプライスしても同一内容（「ミズナギ」）を正確に復元できることを確認しました。
  - ただし安全・独立運用のため、本アプリの `personal` プロファイルは旧 Daily-03 の保存先とは分離した空の状態で開始しています（移行が必要な場合も既存 Daily-03 データを上書きせずに別途インポート可能です）。

## ロールバック手順

無改造の `b11177` ベースラインに戻して動作確認したい場合:

```bash
~/tsumugi-llamacpp/tsumugi stop
LD_LIBRARY_PATH=/usr/local/cuda/lib64 \
~/tsumugi-llamacpp/llama.cpp/build-baseline/bin/llama-server \
  -m ~/tsumugi-llamacpp/models/trevorjs-gemma4-12b-q8_0.gguf \
  --mmproj ~/tsumugi-llamacpp/models/trevorjs-gemma4-12b-mmproj-f16.gguf \
  --host 127.0.0.1 --port 18785 -ngl 99 -c 16384 -np 1 --reasoning off
```

## プライバシーと残制約

- **保存するもの**: SQLite メタデータ（種別・短い分類タグ・ハッシュ・タイムスタンプ・互換情報）と fp16 `.l5.npy` 数値テンソルのみ。元の発言テキスト、トークン ID、KV キャッシュ、添付画像データ・OCR 結果は長期記憶に保存しません。運用ログにもユーザー発言や復元テキストを出力しません。
- **残制約**:
  - 単一スロット運用（`-np 1`）のため、1ターン中に記憶検索・回答生成・記憶判定を直列実行します（同時マルチタブ送信は順次待ちになります）。
  - 記憶スプライス使用ターンは KV 汚染防止のため `cache_prompt = false` で安全実行します（長会話の末尾では初回プロンプト評価に数百 ms〜数秒かかります）。
  - 既定ではブラウザ側の会話・画像履歴をリロード時に自動消去します（残したい場合は上部バーの `履歴保存: OFF` を `ON` に切り替えられます）。

## Daily-04 追加要件（2026-12-28 実施分）

- **本番プロファイル = `Daily-04`**：従来の `personal`（実記憶3件入り）を `profiles/Daily-04` へコピーして本番化し、`tsumugi` スクリプトの既定プロファイルを `Daily-04` に変更しました（`personal` は無変更で残置、Daily-03 には一切手を加えていません）。PC・スマホともこの単一プロファイル（PC上の実体）を共有します。
- **スマホ公開（Tailscale Serve、tailnet内限定）**: `https://<your-tailnet-host>:8443/` → `http://127.0.0.1:18784` へ Serve で中継（**Funnel なし**、`tailscale serve status` で `tailnet only` を確認済み）。operator は設定済みだったため sudo 不要でした。llama-server(18785) と Coordinator(18784) は従来どおり 127.0.0.1 のみバインド（tailnet IP 直叩きは到達不可を確認）。
  - スマホ側の手順：Tailscale アプリで自宅tailnetに接続 → 上記URLを開く → ブラウザメニュー「ホーム画面に追加」。
  - ⚠️ 同じホスト名の別ポートで無関係なサービスを公開している場合は混同に注意（本リポジトリの手順では Serve のみを使い、Funnel は有効化しない）。
- **PWA / レスポンシブ**: Coordinator が `/manifest.webmanifest`・`/sw.js`・`/pwa/icon-{192,512}.png`（docs/icon.svg から生成、maskable版含む）を配信し、WebUI の `<head>` に manifest・theme-color・apple-touch-icon・Service Worker 登録を注入します。会話・API は SW でキャッシュしません。紡バーには 640px 以下のコンパクト表示を追加（390×844 で実描画確認済み）。画像添付は WebUI 標準のクリップ／貼り付け／ドラッグ＆ドロップに加え、スマホでは添付ボタンからカメラ撮影・写真選択が可能です（OS標準のファイルピッカー経由）。
- **アイドルGPU解放＋自動ロード**: Coordinator が最終発話から **既定15分**（環境変数 `TSUMUGI_IDLE_TIMEOUT_SEC` で変更可）で llama-server の systemd ユニットを停止し VRAM を解放します（実測 13,868→324 MiB）。アンロード中に開くと「紡を起こしています…」ページが表示され、初回発話（またはページ表示）で自動的に再ロードして回答します（実測：完全アンロード状態からの発話→回答 7秒 ※ページキャッシュ温時、コールド時は約40秒）。
- 変更ファイルのバックアップ: `scripts/tsumugi_coord.py.bak-20261228` / `scripts/tsumugi-panel.js.bak-20261228` / `tsumugi.bak-20261228`。

## Gemma 4 31B 対応（v1.2.0〜、2027-01-02 実施分）

- **31B プロファイル追加**：Gemma 4 31B（60層、hidden 5376）でも Pure-L5 が動作するよう、プロファイル（`Daily-31B`）・ゲート・起動環境変数を追加しました。31B は PLE を持たないため splice は 12B と同型に通り、**C++／Python のコード変更はゼロ**です（v1.1.0 のプロファイル機構で全パラメータを賄えました）。token_ids の PLE 再計算経路は 31B では有無で挙動不変を実測しています。
- **確定パラメータ**：挿入 L5（`l5_inp 6`、`splice_layer 5`。31B の full attention は L5, 11, …, 59 の 5:1 パターンで、最初の full 層が 12B と構造対応）、ゲート post-L42（`gate_inp 43`、候補 {42, 43, 44} は全て dev balanced accuracy 1.0、マージン最大で 43 を採用）、`layer_spec = gemma4-31b:il=5:post_out_scale`、fingerprint `gemma4-31b:14a465017c087e60:6edcca228213`。
- **使用モデル**：`TrevorJS/gemma-4-31B-it-uncensored-GGUF` の **Q4_K_M**（約18.7GB）。Q8_0 は約32.6GB で V100 32GB に載らないため不採用。mmproj は unsloth 公式 Gemma 4 31B 用 F16。重みは本リポジトリに含めず、無改変ミラーを Hugging Face の kabe0515/tsumugi-gemma4-31b-gguf（https://huggingface.co/kabe0515/tsumugi-gemma4-31b-gguf）で Apache 2.0 の条件で配布しています。
- **ゲート**：`models/tsumugi_gates_31b.npz`（約5.5MB、post-L42 ゲート／L5 マッチャー）を同梱。tau は 0.0039 と低めですが、受け入れ検証の無関係質問で誤想起は観測されませんでした（再調整は npz の gate_tau 差し替えのみで可能）。
- **実測性能（Tesla V100-PCIE-32GB、`-ngl 99 -c 16384 -np 1 --reasoning off`）**：decode 約30.2 tok/s、VRAM 増分約24GB。受け入れ検証（復写・QA・記憶の保存と想起・再起動復元・訂正・削除・アイドル解放）は全項目合格し、既存テストの回帰はありませんでした。
- **起動例**：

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
