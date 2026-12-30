"""@voice_irodori: Irodori-TTS v5 Small MF によるローカル音声合成バックエンド

newspicker の ``agents/voice.py`` と同じ ``synthesize()`` インターフェースを
提供する。Gemini TTS の代わりに、GitHub Actions の Public ランナー (CPU) 上で
Irodori-TTS v5 Small MF を実行して音声を生成する。

使い方:
    config/podcast_meta.yml に以下を追加する::

        tts_backend: "irodori"          # 既定は "gemini"
        irodori_repo_dir: "/tmp/Irodori-TTS"
        irodori_checkpoint: "Aratako/Irodori-TTS-v5-Small-MF"
        irodori_style_caption: "明るく落ち着いたニュースキャスターの話し方。テンポよく、明瞭に読み上げる。"
        irodori_seed: 42                # 省略可。固定すると声質が安定する

    ``agents/voice.py`` の ``synthesize()`` 冒頭で
    ``meta.get("tts_backend") == "irodori"`` のときにこのモジュールへ委譲する。

注意:
    - Irodori-TTS は 1 回の生成が最大 60 秒。newspicker は 2 分ごとに分割して
      生成するため、1 チャンク (約 250 字) は 60 秒以内に収まる。
    - 声質は ``--ref-wav`` (参照音声) か ``--style-caption`` で制御する。
      MeanFlow 版は Voice caption (声の説明) には非対応。
    - 生成音声は 48 kHz モノラル WAV。newspicker 側で MP3 に変換する。
    - モデルはプロセス内で 1 度だけロードし、複数チャンクで再利用する。
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import yaml

# Irodori-TTS のリポジトリ (uv sync --extra cpu 済み) の既定パス
DEFAULT_REPO_DIR = "/tmp/Irodori-TTS"
DEFAULT_CHECKPOINT = "Aratako/Irodori-TTS-v5-Small-MF"
DEFAULT_STYLE_CAPTION = (
    "明るく落ち着いたニュースキャスターの話し方。テンポよく、明瞭に読み上げる。"
)

# プロセス内で再利用するランタイム (checkpoint パス -> InferenceRuntime)
_RUNTIME_CACHE: dict[str, object] = {}


def _load_meta(meta_path: str = "config/podcast_meta.yml") -> dict:
    with open(meta_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _wav_duration_sec(wav_path: str) -> float:
    with wave.open(wav_path, "rb") as f:
        return f.getnframes() / f.getframerate()


def _convert_wav_to_mp3(wav_path: str, output_path: str, bitrate: str = "128k") -> None:
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-y", "-i", wav_path, "-b:a", bitrate, output_path],
        check=True,
        capture_output=True,
    )


def _get_runtime(repo_dir: Path, checkpoint: str):
    """Irodori-TTS の InferenceRuntime を取得する (プロセス内でキャッシュ)。"""
    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))

    from irodori_tts.inference_runtime import (
        InferenceRuntime,
        RuntimeKey,
        download_hf_checkpoint,
    )

    key = f"{repo_dir}:{checkpoint}"
    runtime = _RUNTIME_CACHE.get(key)
    if runtime is None:
        ckpt_path = (
            checkpoint
            if os.path.isfile(checkpoint)
            else download_hf_checkpoint(checkpoint)
        )
        runtime = InferenceRuntime.from_key(
            RuntimeKey(checkpoint=ckpt_path, model_device="cpu")
        )
        _RUNTIME_CACHE[key] = runtime
    return runtime


def synthesize(
    script: str,
    output_path: str,
    meta_path: str = "config/podcast_meta.yml",
    debug: bool = False,
    output_format: str = "mp3",
) -> str:
    """台本テキストを Irodori-TTS で音声合成して保存する。output_path を返す。"""
    meta = _load_meta(meta_path)
    repo_dir = Path(meta.get("irodori_repo_dir", DEFAULT_REPO_DIR))
    checkpoint = meta.get("irodori_checkpoint", DEFAULT_CHECKPOINT)
    style_caption = meta.get("irodori_style_caption", DEFAULT_STYLE_CAPTION)
    seed = meta.get("irodori_seed")
    ref_wav = meta.get("irodori_ref_wav")

    if not (repo_dir / "irodori_tts").is_dir():
        raise RuntimeError(
            f"Irodori-TTS が見つかりません: {repo_dir}。"
            " ワークフローで git clone と uv sync --extra cpu を実行してください。"
        )

    # 台本の前処理 (ふりがな変換・サニタイズ) は Gemini 版と同じものを使う
    from agents.voice import _prepare_tts_script

    clean_script = _prepare_tts_script(script, meta)
    print(f"[voice][irodori] chars={len(clean_script)}", flush=True)

    runtime = _get_runtime(repo_dir, checkpoint)

    from irodori_tts.inference_runtime import SamplingRequest, save_wav
    request = SamplingRequest(
        text=clean_script,
        style_caption=style_caption,
        ref_wav=ref_wav,
        seed=int(seed) if seed is not None else None,
    )
    print("[voice][irodori] synthesizing ...", flush=True)
    result = runtime.synthesize(request)

    with tempfile.TemporaryDirectory() as tmpdir:
        wav_path = os.path.join(tmpdir, "out.wav")
        save_wav(wav_path, result.audio, result.sample_rate)
        duration = _wav_duration_sec(wav_path)
        print(f"[voice][irodori] generated {duration:.1f}s audio", flush=True)

        if output_format == "wav":
            os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
            with open(wav_path, "rb") as src, open(output_path, "wb") as dst:
                dst.write(src.read())
        else:
            _convert_wav_to_mp3(wav_path, output_path)

    size_kb = os.path.getsize(output_path) // 1024
    print(f"[voice][irodori] Saved {output_path} ({size_kb} KB, {duration:.1f}s)")
    return output_path
