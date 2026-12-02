# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch==2.15.0",
#   "torchvision==0.29.2",
#   "transformers==5.24.1",
#   "huggingface_hub>=1.0",
#   "jinja2>=3.1",
#   "pillow==11.3.0",
#   "num2words==0.5.14",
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
# torchvision = { index = "pytorch-cpu" }
# ///
"""Golden outputs of the vision-language models.

Run with `uv run scripts/fixtures/make_vision_fixtures.py [--models a,b]
[--download-only]`. It:

1. draws the test image `fixtures/images/shapes.png` and the test clip
   `fixtures/images/clip.png` (committed; drawn here, so they are public
   domain): colored shapes on a light background, and 8 frames of a disc
   crossing the frame, side by side, played at 2 frames per second;
2. downloads each checkpoint into `fixtures/cache/<org>__<name>/`
   (gitignored; a directory that already holds the weights is used as
   is);
3. runs `transformers` in float32 on the image (or the clip) with a short
   question, the image processors on their Pillow backend where they have
   one, and writes `fixtures/golden/vision_<model>.json` (committed): the
   expanded prompt and its token ids, the runs of image or video tokens, a
   summary of the image embeddings of each run, the top-20 logits of the
   last prompt position, the argmax at every position after the first
   image token, and 32 greedy tokens (stop tokens ignored).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "fixtures" / "cache"
GOLDEN_DIR = ROOT / "fixtures" / "golden"
IMAGE = ROOT / "fixtures" / "images" / "shapes.png"
CLIP = ROOT / "fixtures" / "images" / "clip.png"
CLIP_FRAMES = 8
CLIP_FPS = 2.0

MODELS = {
    "smolvlm": ("HuggingFaceTB/SmolVLM-256M-Instruct", "d039ab0d4b9311b617e8ffec1d06c8464364aeb3"),
    "smolvlm2_video": (
        "HuggingFaceTB/SmolVLM2-256M-Video-Instruct",
        "9cda5c165b28c68a52e9bb542d2b89f0f6963709",
    ),
    "lfm2_vl": ("LiquidAI/LFM2.5-VL-450M", "fc6221ca597f3315e4f82fc2df606783267b34ba"),
    "qwen35": ("Qwen/Qwen3.5-0.8B", "2fc06364715b967f1860aea9cf38778875588b17"),
}

ALLOW_PATTERNS = [
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.jinja",
    "chat_template.json",
    "preprocessor_config.json",
    "processor_config.json",
    "video_preprocessor_config.json",
    "model.safetensors",
    "model.safetensors.index.json",
    "model-*.safetensors",
    "model.safetensors-*.safetensors",
    "merges.txt",
    "vocab.json",
]

QUESTION = "Describe this image in one sentence."
VIDEO_QUESTION = "Describe this video in one sentence."
GREEDY_TOKENS = 32
TOP_K = 20

# Per model: the cases, each with the processor settings it overrides
# (fewer tiles keep the reference run short).
# `media` is "image" (the test image) or "video" (the clip, sampled by the
# processor at its default rate unless `processor` says otherwise).
CASES = {
    "smolvlm": [
        {"name": "single_tile", "processor": {"size": {"longest_edge": 512}}},
        {"name": "tiles", "processor": {"size": {"longest_edge": 1024}}},
    ],
    "smolvlm2_video": [
        {"name": "image", "processor": {"size": {"longest_edge": 512}}},
        {"name": "video", "media": "video", "processor": {}},
    ],
    "lfm2_vl": [
        {"name": "single", "processor": {}},
        # Small tiles and a low token budget split the image.
        {
            "name": "tiles",
            "processor": {
                "min_image_tokens": 16,
                "max_image_tokens": 32,
                "max_tiles": 4,
                "tile_size": 256,
            },
        },
    ],
    "qwen35": [
        {"name": "image", "processor": {}},
        {"name": "video", "media": "video", "processor": {}},
    ],
}


def draw_image() -> None:
    """Draws the test image: a red disc, a blue square and a green triangle
    on a pale yellow background, 320x240."""
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (320, 240), (250, 245, 220))
    draw = ImageDraw.Draw(img)
    draw.ellipse((30, 60, 130, 160), fill=(220, 30, 30))
    draw.rectangle((160, 40, 260, 140), fill=(30, 60, 210))
    draw.polygon([(200, 220), (300, 220), (250, 150)], fill=(40, 170, 60))
    IMAGE.parent.mkdir(parents=True, exist_ok=True)
    img.save(IMAGE, optimize=True)


def draw_clip() -> None:
    """Draws the test clip: 8 frames of 160x120, side by side, of a red disc
    crossing a blue square from left to right."""
    from PIL import Image, ImageDraw

    w, h = 160, 120
    strip = Image.new("RGB", (w * CLIP_FRAMES, h), (250, 245, 220))
    draw = ImageDraw.Draw(strip)
    for i in range(CLIP_FRAMES):
        x0 = i * w
        draw.rectangle((x0 + 60, 30, x0 + 110, 80), fill=(30, 60, 210))
        cx = x0 + 15 + i * 18
        draw.ellipse((cx, 55, cx + 40, 95), fill=(220, 30, 30))
    CLIP.parent.mkdir(parents=True, exist_ok=True)
    strip.save(CLIP, optimize=True)


def clip_frames() -> list:
    """The frames of the test clip."""
    from PIL import Image

    strip = Image.open(CLIP).convert("RGB")
    w = strip.width // CLIP_FRAMES
    return [strip.crop((i * w, 0, (i + 1) * w, strip.height)) for i in range(CLIP_FRAMES)]


def download(repo: str, revision: str) -> Path:
    from huggingface_hub import snapshot_download

    target = CACHE_DIR / repo.replace("/", "__")
    if (target / "config.json").exists() and any(target.glob("*.safetensors")):
        return target
    snapshot_download(repo, revision=revision, local_dir=target, allow_patterns=ALLOW_PATTERNS)
    return target


def summary(t) -> dict:
    """Mean, standard deviation and the first and last 8 values."""
    flat = t.flatten().double()
    return {
        "mean": float(f"{flat.mean():.7g}"),
        "std": float(f"{flat.std(unbiased=False):.7g}"),
        "head": [float(f"{v:.7g}") for v in flat[:8].tolist()],
        "tail": [float(f"{v:.7g}") for v in flat[-8:].tolist()],
    }


def runs_of(ids: list[int], token: int) -> list[list[int]]:
    """`[start, len]` of each run of `token` in `ids`."""
    runs, i = [], 0
    while i < len(ids):
        if ids[i] == token:
            j = i
            while j < len(ids) and ids[j] == token:
                j += 1
            runs.append([i, j - i])
            i = j
        else:
            i += 1
    return runs


def media_features(model, inputs, video: bool):
    """The projected image (or video) embeddings, one row per media token,
    in prompt order."""
    import inspect

    import torch

    fn = model.model.get_video_features if video and "pixel_values_videos" in inputs else (
        model.model.get_image_features
    )
    params = inspect.signature(fn).parameters
    kwargs = {k: v for k, v in inputs.items() if k in params}
    out = fn(**kwargs)
    features = getattr(out, "pooler_output", out)
    if isinstance(features, (list, tuple)):
        return torch.cat([f.reshape(-1, f.shape[-1]) for f in features])
    return features.reshape(-1, features.shape[-1])


def load_processor(path: Path, overrides: dict):
    """The processor with its image processor on the Pillow backend when
    there is one (the video processors have none)."""
    from transformers import AutoImageProcessor, AutoProcessor

    try:
        return AutoProcessor.from_pretrained(path, backend="pil", **overrides)
    except (ImportError, TypeError, ValueError):
        processor = AutoProcessor.from_pretrained(path, **overrides)
    try:
        processor.image_processor = AutoImageProcessor.from_pretrained(
            path, backend="pil", **overrides
        )
    except (ImportError, TypeError, ValueError):
        pass
    print(f"    image processor: {type(processor.image_processor).__name__}")
    return processor


def make_golden(key: str, repo: str, revision: str, path: Path) -> dict:
    import numpy as np
    import torch
    import transformers
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from transformers.video_utils import VideoMetadata

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
    image = Image.open(IMAGE).convert("RGB")
    frames = clip_frames()
    model = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.float32)
    model.eval()
    cases = []
    for case in CASES[key]:
        video = case.get("media", "image") == "video"
        part, question = ("video", VIDEO_QUESTION) if video else ("image", QUESTION)
        messages = [
            {"role": "user", "content": [{"type": part}, {"type": "text", "text": question}]}
        ]
        processor = load_processor(path, case["processor"])
        prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
        if video:
            clip = np.stack([np.asarray(f) for f in frames])
            metadata = VideoMetadata(
                total_num_frames=len(frames),
                fps=CLIP_FPS,
                width=frames[0].width,
                height=frames[0].height,
                duration=len(frames) / CLIP_FPS,
            )
            inputs = processor(
                text=[prompt],
                videos=[clip],
                video_metadata=[metadata],
                do_sample_frames=True,
                return_tensors="pt",
            )
        else:
            inputs = processor(text=[prompt], images=[[image]], return_tensors="pt")
        ids = inputs["input_ids"][0].tolist()
        token = model.config.image_token_id
        if video and getattr(model.config, "video_token_id", None) is not None:
            token = model.config.video_token_id
        runs = runs_of(ids, token)
        with torch.no_grad():
            features = media_features(model, inputs, video)
            out = model(**inputs, use_cache=True)
            logits = out.logits[0]
            first = runs[0][0]
            top = torch.topk(logits[-1], TOP_K)
            greedy, margins = [], []
            cache = out.cache if hasattr(out, "cache") else out.past_key_values
            step = logits[-1]
            seq = list(ids)
            for n in range(GREEDY_TOKENS):
                if n > 0:
                    result = model(
                        input_ids=torch.tensor([seq[-1:]]), cache=cache, use_cache=True
                    )
                    cache = result.cache if hasattr(result, "cache") else result.past_key_values
                    step = result.logits[0, -1]
                best = torch.topk(step, 2)
                token_id = int(best.indices[0])
                greedy.append(token_id)
                margins.append(round(float(best.values[0] - best.values[1]), 6))
                seq.append(token_id)
        tokenizer = processor.tokenizer
        offsets, at = [], 0
        for _, n in runs:
            offsets.append((at, n))
            at += n
        assert at == features.shape[0], (at, features.shape)
        resizer = processor.video_processor if video else processor.image_processor
        entry = {
            "name": case["name"],
            "media": "video" if video else "image",
            # Pillow processors (`...Pil`) resize like webslm; torchvision's
            # filters differ slightly.
            "resize": "pillow" if type(resizer).__name__.endswith("Pil") else "torchvision",
            "processor": case["processor"],
            "messages": messages,
            "prompt": tokenizer.decode(ids),
            "input_ids": ids,
            "image_runs": runs,
            "image_features": [summary(features[s : s + n]) for s, n in offsets],
            "top_logits": [[int(i), float(v)] for v, i in zip(top.values, top.indices)],
            # Every position from the first image token on.
            "first_position": first,
            "position_argmax": [int(i) for i in logits[first:].argmax(dim=-1)],
            "greedy_ids": greedy,
            "greedy_margins": margins,
            "greedy_text": tokenizer.decode(greedy),
        }
        cases.append(entry)
        print(f"  {case['name']}: {len(ids)} tokens, {len(runs)} runs -> {entry['greedy_text']!r}")
    return {
        "model": key,
        "repo": repo,
        "revision": revision,
        "dtype": "float32",
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "image": str(IMAGE.relative_to(ROOT)),
        "image_sha256": hashlib.sha256(IMAGE.read_bytes()).hexdigest(),
        "clip": str(CLIP.relative_to(ROOT)),
        "clip_frames": CLIP_FRAMES,
        "clip_fps": CLIP_FPS,
        "clip_sha256": hashlib.sha256(CLIP.read_bytes()).hexdigest(),
        "cases": cases,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default=",".join(MODELS))
    parser.add_argument("--download-only", action="store_true")
    args = parser.parse_args()
    if not IMAGE.exists():
        draw_image()
    if not CLIP.exists():
        draw_clip()
    for key in args.models.split(","):
        repo, revision = MODELS[key]
        print(f"{key}: {repo}@{revision[:10]}")
        path = download(repo, revision)
        if args.download_only:
            continue
        golden = make_golden(key, repo, revision, path)
        GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
        out = GOLDEN_DIR / f"vision_{key}.json"
        out.write_text(json.dumps(golden, indent=1, ensure_ascii=False) + "\n")
        print(f"  wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    sys.exit(main())
