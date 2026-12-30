# Irodori-TTS v5 Small MF 音声合成実験

日本語テキスト（約300字）を Irodori-TTS v5 Small MF で読み上げ、GitHub Actions の
Public ランナー（CPU）で実行するための実験環境です。

## 実験結果（この devcontainer 上で検証済み）

| 項目 | 結果 |
| --- | --- |
| モデル | `Aratako/Irodori-TTS-v5-Small-MF`（MeanFlow 蒸留版、4ステップ生成） |
| 実行環境 | CPU のみ（GPU なし）、28 コア / RAM 31GB |
| 300字テキスト | 生成 49.5 秒の音声、推論 24.4 秒（モデルロード除く） |
| 短い文（25字） | 生成 2.9 秒の音声、推論 1.0〜1.8 秒 |
| 出力形式 | 48 kHz モノラル WAV |
| モデルサイズ | 約 4.8 GB（`model.safetensors`） |

内訳（300字）: duration 予測 0.75s / MeanFlow サンプリング 4.9s / デコード 18.7s。
CPU でも 1 チャンク（60秒以内）なら 30 秒程度で生成できます。

## 構成

```
.github/workflows/tts-experiment.yml   # GitHub Actions ワークフロー（workflow_dispatch）
texts/sample_300.txt                   # 300字のテスト原稿
integration/newspicker/agents/voice_irodori.py  # newspicker 組み込み用モジュール
Irodori-TTS/                           # 上流リポジトリのクローン（uv sync --extra cpu 済み）
models/model.safetensors               # ダウンロード済みモデル（4.8GB、git 管理外）
```

## GitHub Actions での実行

1. このワークスペースを GitHub リポジトリに push する
2. Actions タブ → **Irodori-TTS Experiment** → **Run workflow**
3. 完了後、Artifact `irodori-tts-sample` から `sample.wav` / `sample.mp3` を取得

ワークフローのポイント:
- `ubuntu-latest`（Public ランナー、CPU 4コア / RAM 16GB）で動作
- Irodori-TTS はコミット `ee0d11b3` に固定してクローン
- `uv sync --extra cpu` で CPU 版 PyTorch をインストール
- Hugging Face キャッシュを `actions/cache` で再利用（2回目以降は高速）
- モデル事前ダウンロードは 3 回リトライ付き
- 生成結果は Artifact として保存（14日保持）

## newspicker への組み込み

`integration/newspicker/agents/voice_irodori.py` を newspicker の
`agents/voice_irodori.py` にコピーし、以下を設定します。

### 1. `config/podcast_meta.yml` に追加

```yaml
tts_backend: "irodori"
irodori_repo_dir: "/tmp/Irodori-TTS"
irodori_checkpoint: "Aratako/Irodori-TTS-v5-Small-MF"
irodori_style_caption: "明るく落ち着いたニュースキャスターの話し方。テンポよく、明瞭に読み上げる。"
irodori_seed: 42
```

### 2. `agents/voice.py` の `synthesize()` 冒頭に委譲を追加

```python
def synthesize(script, output_path, meta_path="config/podcast_meta.yml",
               debug=False, output_format="mp3"):
    meta = _load_meta(meta_path)
    if meta.get("tts_backend") == "irodori":
        from agents.voice_irodori import synthesize as irodori_synthesize
        return irodori_synthesize(script, output_path, meta_path, debug, output_format)
    # ... 既存の Gemini TTS 処理
```

### 3. `.github/workflows/daily_podcast.yml` に追加

```yaml
      - name: Clone Irodori-TTS
        run: |
          git clone https://github.com/Aratako/Irodori-TTS.git /tmp/Irodori-TTS
          cd /tmp/Irodori-TTS && git checkout ee0d11b343646317a147f5ffc7afc01452ed309b

      - name: Install Irodori-TTS (CPU)
        working-directory: /tmp/Irodori-TTS
        run: uv sync --extra cpu

      - name: Cache Hugging Face models
        uses: actions/cache@v4
        with:
          path: ~/.cache/huggingface
          key: hf-irodori-v5-small-mf-${{ runner.os }}-v1
```

### 注意点

- **1回の生成は最大60秒**。newspicker は 2 分ごとに分割生成するため、1 チャンク
  （約250字）は 60 秒以内に収まります。
- **声質の固定**: MeanFlow 版は Voice caption（声の説明）非対応。`irodori_seed` を
  固定するか、`irodori_ref_wav` に参照音声を指定すると声質が安定します。
- **モデルロード時間**: プロセス内で 1 度だけロードしてキャッシュするため、
  複数チャンクの生成では 2 チャンク目以降が高速です。
- **ウォーターマーク**: SilentCipher モデルが取得できれば自動で埋め込まれます
  （取得できない場合は警告のみで生成は継続）。
- **ライセンス**: コードは MIT。モデル重みは Hugging Face のモデルカードを確認してください。

## ローカルでの再現手順

```bash
# 1. Irodori-TTS のセットアップ
git clone https://github.com/Aratako/Irodori-TTS.git
cd Irodori-TTS
uv sync --extra cpu

# 2. モデルをダウンロード（初回のみ、約4.8GB）
uv run --no-sync python -c "
from huggingface_hub import snapshot_download
snapshot_download('Aratako/Irodori-TTS-v5-Small-MF')
snapshot_download('Aratako/Semantic-DACVAE-Japanese-32dim')
snapshot_download('sony/silentcipher')
"

# 3. 音声合成
uv run --no-sync python infer.py \
  --hf-checkpoint Aratako/Irodori-TTS-v5-Small-MF \
  --text "$(cat ../texts/sample_300.txt)" \
  --style-caption "明るく落ち着いたニュースキャスターの話し方。テンポよく、明瞭に読み上げる。" \
  --output-wav outputs/sample.wav
```
