# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch==2.15.0",
#   "transformers==5.24.1",
#   "sentence-transformers==6.3.0",
#   "model2vec==0.11.0",
#   "huggingface_hub>=1.0",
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
"""Golden outputs of the encoders (embeddings).

Run with `uv run scripts/fixtures/make_encoder_fixtures.py [--models a,b]
[--download-only]`. For every model it:

1. downloads the files webslm reads (config, tokenizer, sentence-transformers
   settings, safetensors) into `fixtures/cache/<org>__<name>/` (gitignored);
2. embeds a few texts one at a time (no padding) in float32 and writes
   `fixtures/golden/encoder_<model>.json` (committed): for each text the
   token ids, the embedding as the reference library returns it, and for
   the transformers the unnormalized first-token vector (CLS pooling) and a
   sample of the last hidden states.

References: `sentence-transformers` for the transformer encoders (a plain
checkpoint gets its defaults: mean pooling, no normalization), `model2vec`
for static embeddings. The ModernBERT checkpoints publish only
`pytorch_model.bin` on `main`; their safetensors come from the conversion
pull requests of the Hub's bot (`refs/pr/5` and `refs/pr/12`), whose
commits are pinned here.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "fixtures" / "cache"
GOLDEN_DIR = ROOT / "fixtures" / "golden"

# Pinned revisions: goldens are only valid for these exact weights.
MODELS = {
    "minilm": ("sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"),
    # refs/pr/5: model.safetensors converted from pytorch_model.bin.
    "ettin": ("jhu-clsp/ettin-encoder-17m", "59c53d9a19ee484b200676d55e4ae240528b2bb9"),
    # refs/pr/12: model.safetensors converted from pytorch_model.bin.
    "mmbert": ("jhu-clsp/mmBERT-small", "461475a70b192efcbb760df5541d3825b07c4d5b"),
    "potion": ("minishlab/potion-base-2M", "389b9f64be5aa4ae7a6bc6fe95ef20ce485ae5da"),
}

ALLOW_PATTERNS = [
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "modules.json",
    "sentence_bert_config.json",
    "config_sentence_transformers.json",
    "1_Pooling/config.json",
    "model.safetensors",
]

# A paragraph long enough to cross ModernBERT's local band (64 tokens on
# each side), MiniLM's 256-token limit and model2vec's character limit.
LONG = " ".join(
    f"Sentence {i} of a long paragraph about tides, harbours and the people who read the sea "
    f"before sunrise, numbered so that no two sentences are the same."
    for i in range(1, 40)
)

TEXTS = [
    "The quick brown fox jumps over the lazy dog.",
    "webslm runs small models in the browser.",
    "Café, naïve façade: Ünïcödé and an emoji 🦀!",
    "Le chat dort sur le canapé depuis ce matin.",
    "",
    LONG,
]

HIDDEN_HEAD = 8


def download(repo: str, revision: str) -> Path:
    from huggingface_hub import snapshot_download

    target = CACHE_DIR / repo.replace("/", "__")
    if (target / "config.json").exists() and (target / "model.safetensors").exists():
        return target
    snapshot_download(repo, revision=revision, local_dir=target, allow_patterns=ALLOW_PATTERNS)
    return target


def floats(values) -> list[float]:
    return [float(f"{v:.9g}") for v in values]


def tie_decoder(model, path: Path) -> None:
    """Restores the tied token embeddings of a masked-LM checkpoint saved
    without them.

    The converted ModernBERT checkpoints keep the shared matrix only as
    `decoder.weight` (the masked-LM head, tied to the token embeddings), so
    loading the bare encoder, as sentence-transformers does, leaves its
    embeddings randomly initialized. The masked-LM class ties them back.
    """
    import torch
    from safetensors import safe_open
    from transformers import AutoModelForMaskedLM

    with safe_open(str(path / "model.safetensors"), "pt") as f:
        names = set(f.keys())
        if "model.embeddings.tok_embeddings.weight" in names or "decoder.weight" not in names:
            return
        decoder = f.get_tensor("decoder.weight")
    mlm = AutoModelForMaskedLM.from_pretrained(str(path), dtype=torch.float32)
    assert torch.equal(mlm.model.embeddings.tok_embeddings.weight, decoder)
    model[0].model = mlm.model


def transformer_golden(key: str, repo: str, revision: str, path: Path) -> dict:
    import torch
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(str(path), device="cpu", model_kwargs={"dtype": torch.float32})
    tie_decoder(model, path)
    model.eval()
    pooling = model[1]
    modes = pooling.pooling_mode
    modes = [modes] if isinstance(modes, str) else list(modes)
    normalize = any(type(m).__name__ == "Normalize" for m in model)
    cases = []
    for text in TEXTS:
        features = model.tokenize([text])
        ids = features["input_ids"][0].tolist()
        with torch.no_grad():
            embedding = model.encode([text], convert_to_tensor=True, batch_size=1)[0]
            tokens = model.encode(
                [text], output_value="token_embeddings", convert_to_tensor=False, batch_size=1
            )[0]
        tokens = tokens.double()
        n = tokens.shape[0]
        assert n == len(ids), (n, len(ids))
        rows = sorted({0, n // 2, n - 1})
        cases.append(
            {
                "text": text,
                "input_ids": ids,
                "embedding": floats(embedding.tolist()),
                "cls": floats(tokens[0].tolist()),
                "hidden_rows": rows,
                "hidden_head": [floats(tokens[r, :HIDDEN_HEAD].tolist()) for r in rows],
                "hidden_mean_abs": float(f"{tokens.abs().mean():.9g}"),
            }
        )
    return {
        "repo": repo,
        "revision": revision,
        "reference": "sentence-transformers 6.3.0, transformers 5.24.1, float32",
        "max_length": model.max_seq_length,
        "pooling": modes,
        "normalize": normalize,
        "cases": cases,
    }


def static_golden(key: str, repo: str, revision: str, path: Path) -> dict:
    import numpy as np
    from model2vec import StaticModel
    from tokenizers import Tokenizer

    model = StaticModel.from_pretrained(str(path))
    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    lengths = sorted(len(t.encode("utf-8")) for t in tokenizer.get_vocab(with_added_tokens=False))
    median = lengths[len(lengths) // 2]
    unk = tokenizer.token_to_id(json.loads(tokenizer.to_str())["model"]["unk_token"])
    max_length = model.max_length
    cases = []
    for text in TEXTS:
        embedding = model.encode([text])[0]
        # model2vec's rules (model2vec-rs): characters cut to max_length *
        # median token length, no special tokens, the first max_length
        # tokens, the unknown token skipped.
        cut = text[: max_length * median]
        ids = tokenizer.encode(cut, add_special_tokens=False).ids[:max_length]
        ids = [i for i in ids if i != unk]
        # Checks this reading of the rules against the library's output.
        if ids:
            mean = model.embedding[ids].astype(np.float64).mean(axis=0)
            if model.normalize:
                mean = mean / max(np.linalg.norm(mean), 1e-12)
        else:
            mean = np.zeros(model.dim)
        assert np.abs(mean - embedding).max() < 1e-6, (text, np.abs(mean - embedding).max())
        cases.append({"text": text, "input_ids": ids, "embedding": floats(embedding.tolist())})
    return {
        "repo": repo,
        "revision": revision,
        "reference": "model2vec 0.11.0 (model2vec-rs 0.5.1)",
        "max_length": max_length,
        "median_token_length": median,
        "pooling": ["mean"],
        "normalize": bool(model.normalize),
        "cases": cases,
    }


def dump(golden: dict) -> str:
    """JSON with one line per case (the vectors stay readable in diffs)."""
    head = [f" {json.dumps(k)}: {json.dumps(v, ensure_ascii=False)}," for k, v in golden.items() if k != "cases"]
    cases = [json.dumps(c, ensure_ascii=False) for c in golden["cases"]]
    return "\n".join(["{", *head, ' "cases": [', "  " + ",\n  ".join(cases), " ]", "}"]) + "\n"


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
    for key in keys:
        repo, revision = MODELS[key]
        path = download(repo, revision)
        if args.download_only:
            continue
        print(f"{key}: {repo}@{revision[:8]}", flush=True)
        if json.loads((path / "config.json").read_text()).get("model_type") == "model2vec":
            golden = static_golden(key, repo, revision, path)
        else:
            golden = transformer_golden(key, repo, revision, path)
        out = GOLDEN_DIR / f"encoder_{key}.json"
        out.write_text(dump(golden))
        print(f"  wrote {out.relative_to(ROOT)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
