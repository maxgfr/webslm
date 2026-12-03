# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch==2.15.0",
#   "transformers==5.24.1",
#   "huggingface_hub>=1.0",
#   "numpy>=2.0",
#   "pyarrow>=18",
#   "soundfile==0.13.1",
# ]
#
# [tool.uv]
# exclude-newer = "2026-11-30T00:00:00Z"
#
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
#
# [tool.uv.sources]
# torch = { index = "pytorch-cpu" }
# ///
"""Golden outputs of the speech models (Whisper).

Run with `uv run scripts/fixtures/make_audio_fixtures.py [--models a,b]
[--download-only]`. It:

1. extracts the first utterance of `hf-internal-testing/librispeech_asr_dummy`
   (LibriSpeech `1272-128104-0000`, CC BY 4.0, read from a LibriVox
   public-domain recording) into `fixtures/audio/librispeech_1272-128104-0000.wav`
   (committed: 16 kHz mono 16-bit PCM, 5.9 s);
2. writes `fixtures/golden/audio_mel.json`: the log-mel features of
   `WhisperFeatureExtractor` (80 and 128 bins, its torch path) on that
   clip, every bin of a set of frames;
3. downloads each checkpoint into `fixtures/cache/<org>__<name>/`
   (gitignored; a directory that already holds the weights is used as is);
4. runs `transformers` in float32 (eager attention) and writes
   `fixtures/golden/whisper_<model>.json`: a sample of the encoder's last
   hidden states, and the greedy token ids and text of several
   transcriptions (language given or detected, transcribe or translate,
   and a 36 s input cut into 30 s windows transcribed one after the other).
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "fixtures" / "cache"
GOLDEN_DIR = ROOT / "fixtures" / "golden"
AUDIO_DIR = ROOT / "fixtures" / "audio"
CLIP = AUDIO_DIR / "librispeech_1272-128104-0000.wav"

DATASET = ("hf-internal-testing/librispeech_asr_dummy", "5be91486e11a2d616f4ec5db8d3fd248585ac07a")

# Pinned revisions: goldens are only valid for these exact weights.
MODELS = {
    "tiny": ("openai/whisper-tiny", "169d4a4341b33bc18d8881c4b69c2e104e1cc0af"),
    "tiny_en": ("openai/whisper-tiny.en", "87c7102498dcde7456f24cfd30239ca606ed9063"),
    "base": ("openai/whisper-base", "e37978b90ca9030d5170a5c07aadb050351a65bb"),
}

FILES = [
    "config.json",
    "generation_config.json",
    "preprocessor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "added_tokens.json",
    "special_tokens_map.json",
    "normalizer.json",
    "model.safetensors",
]

SAMPLE_RATE = 16000
CHUNK = 30 * SAMPLE_RATE
# Frames of the mel golden: the speech (5.9 s = 586 frames), then a few in
# the padding.
MEL_FRAMES = list(range(0, 600, 7)) + [600, 1000, 2000, 2999]
HIDDEN_ROWS = [0, 1, 150, 293, 750, 1499]
HIDDEN_HEAD = 16


def floats(values, digits: int = 9) -> list[float]:
    return [float(f"{v:.{digits}g}") for v in values]


def write_clip() -> None:
    """Writes the test clip from the dataset's FLAC bytes (16-bit, so the
    WAV holds exactly the same samples)."""
    if CLIP.exists():
        return
    import pyarrow.parquet as pq
    import soundfile as sf
    from huggingface_hub import hf_hub_download

    repo, revision = DATASET
    path = hf_hub_download(
        repo, "clean/validation-00000-of-00001.parquet", repo_type="dataset", revision=revision
    )
    table = pq.read_table(path)
    row = table.slice(0, 1).to_pylist()[0]
    assert row["id"] == "1272-128104-0000", row["id"]
    data, rate = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="int16")
    assert rate == SAMPLE_RATE, rate
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    sf.write(str(CLIP), data, SAMPLE_RATE, subtype="PCM_16", format="WAV")
    print(f"wrote {CLIP.relative_to(ROOT)} ({row['text']})", flush=True)


def read_clip():
    import numpy as np
    import soundfile as sf

    data, rate = sf.read(str(CLIP), dtype="int16")
    assert rate == SAMPLE_RATE
    # The scale webslm's WAV reader uses: int16 / 32768.
    return data.astype(np.float32) / 32768.0


def long_input(clip):
    """The clip, a second of silence, repeated six times (36 s): two 30 s
    windows."""
    import numpy as np

    silence = np.zeros(SAMPLE_RATE, dtype=np.float32)
    return np.concatenate([np.concatenate([clip, silence]) for _ in range(6)])


def mel_golden(clip) -> dict:
    import numpy as np
    from transformers import WhisperFeatureExtractor

    out = {
        "reference": "transformers 5.24.1 WhisperFeatureExtractor (torch path)",
        "clip": CLIP.name,
        "samples": int(clip.shape[0]),
        "first_samples": floats(clip[:16].tolist()),
        "sum": float(f"{float(np.asarray(clip, dtype=np.float64).sum()):.9g}"),
        "frames": MEL_FRAMES,
        "cases": [],
    }
    for bins in (80, 128):
        extractor = WhisperFeatureExtractor(feature_size=bins)
        features = extractor(clip, sampling_rate=SAMPLE_RATE, return_tensors="pt").input_features[0]
        features = features.numpy()
        assert features.shape == (bins, 3000), features.shape
        out["cases"].append(
            {
                "bins": bins,
                "max": float(f"{float(features.max()):.9g}"),
                "min": float(f"{float(features.min()):.9g}"),
                "mean": float(f"{float(features.astype(np.float64).mean()):.9g}"),
                "values": [floats(features[:, f].tolist(), 8) for f in MEL_FRAMES],
            }
        )
    return out


def download(repo: str, revision: str) -> Path:
    from huggingface_hub import hf_hub_download

    target = CACHE_DIR / repo.replace("/", "__")
    if all((target / f).exists() for f in FILES):
        return target
    for f in FILES:
        hf_hub_download(repo, f, revision=revision, local_dir=target)
    return target


def model_golden(key: str, repo: str, revision: str, path: Path, clip) -> dict:
    import numpy as np
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    processor = WhisperProcessor.from_pretrained(str(path))
    model = WhisperForConditionalGeneration.from_pretrained(
        str(path), dtype=torch.float32, attn_implementation="eager"
    )
    model.eval()
    tokenizer = processor.tokenizer
    multilingual = bool(model.generation_config.is_multilingual)

    def features_of(audio):
        return processor.feature_extractor(
            audio, sampling_rate=SAMPLE_RATE, return_tensors="pt"
        ).input_features

    features = features_of(clip)
    with torch.no_grad():
        hidden = model.model.encoder(features).last_hidden_state[0].double()
    encoder = {
        "rows": HIDDEN_ROWS,
        "head": [floats(hidden[r, :HIDDEN_HEAD].tolist()) for r in HIDDEN_ROWS],
        "mean_abs": float(f"{float(hidden.abs().mean()):.9g}"),
        "row_norms": floats([float(hidden[r].norm()) for r in HIDDEN_ROWS]),
    }

    def transcribe(audio, language=None, task=None) -> dict:
        kwargs = {"do_sample": False, "num_beams": 1, "return_timestamps": False}
        if multilingual:
            kwargs["task"] = task or "transcribe"
            if language is not None:
                kwargs["language"] = language
        features = features_of(audio)
        detected = None
        if multilingual and language is None:
            with torch.no_grad():
                lang_id = int(model.detect_language(features)[0])
            detected = tokenizer.convert_ids_to_tokens(lang_id)
        with torch.no_grad():
            # The generated tokens: the prompt and the end of text are not
            # part of transformers' output.
            ids = model.generate(features, **kwargs)[0].tolist()
        return {
            "language": language,
            "detected_language": detected,
            "task": task,
            "sequence": ids,
            "text": tokenizer.decode(ids, skip_special_tokens=True),
        }

    cases = []
    if multilingual:
        cases.append({"name": "en_transcribe", **transcribe(clip, "en", "transcribe")})
        cases.append({"name": "detect_language", **transcribe(clip)})
        cases.append({"name": "translate", **transcribe(clip, None, "translate")})
    else:
        cases.append({"name": "transcribe", **transcribe(clip)})

    # Long input: 30 s windows, each transcribed on its own.
    audio = long_input(clip)
    windows = []
    for start in range(0, audio.shape[0], CHUNK):
        windows.append(transcribe(audio[start : start + CHUNK], "en" if multilingual else None))
    long_case = {
        "name": "long",
        "samples": int(audio.shape[0]),
        "windows": [{"sequence": w["sequence"], "text": w["text"]} for w in windows],
    }
    cases.append(long_case)

    return {
        "repo": repo,
        "revision": revision,
        "reference": "transformers 5.24.1, float32, eager attention, greedy",
        "multilingual": multilingual,
        "clip": CLIP.name,
        "encoder": encoder,
        "cases": cases,
    }


def dump(golden: dict, list_key: str) -> str:
    """JSON with one line per case (readable diffs)."""
    head = [
        f" {json.dumps(k)}: {json.dumps(v, ensure_ascii=False)},"
        for k, v in golden.items()
        if k != list_key
    ]
    cases = [json.dumps(c, ensure_ascii=False) for c in golden[list_key]]
    return (
        "\n".join(["{", *head, f' "{list_key}": [', "  " + ",\n  ".join(cases), " ]", "}"]) + "\n"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--models", help="comma-separated subset of " + ",".join(MODELS))
    parser.add_argument("--download-only", action="store_true")
    args = parser.parse_args()
    keys = args.models.split(",") if args.models else list(MODELS)
    for key in keys:
        if key not in MODELS:
            print(f"unknown model {key}", file=sys.stderr)
            return 1
    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    if args.download_only:
        for key in keys:
            download(*MODELS[key])
        return 0
    write_clip()
    clip = read_clip()
    (GOLDEN_DIR / "audio_mel.json").write_text(dump(mel_golden(clip), "cases"))
    print("wrote fixtures/golden/audio_mel.json", flush=True)
    for key in keys:
        repo, revision = MODELS[key]
        path = download(repo, revision)
        print(f"{key}: {repo}@{revision[:8]}", flush=True)
        golden = model_golden(key, repo, revision, path, clip)
        out = GOLDEN_DIR / f"whisper_{key}.json"
        out.write_text(dump(golden, "cases"))
        print(f"  wrote {out.relative_to(ROOT)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
