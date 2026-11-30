# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch==2.15.0",
#   "transformers==5.24.1",
#   "peft==0.22.0",
#   "huggingface_hub>=1.0",
#   "jinja2>=3.1",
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
"""Download the reference checkpoints and write golden fixtures.

Run from anywhere with `uv run scripts/fixtures/make_fixtures.py` (or
`cargo xtask fixtures`). For every model it:

1. downloads the checkpoint files webslm reads (config, tokenizer, chat
   template, safetensors) into `fixtures/cache/<org>__<name>/` (gitignored);
2. runs the reference `transformers` implementation in float32 on three
   prompts and writes `fixtures/golden/<model>.json` (committed), holding the
   rendered prompt, its token ids, the top-20 logits of the last prompt
   position, the argmax at every prompt position, 32 greedy-decoded token
   ids, and for the first prompt a summary of the hidden states after a few
   layers.

LoRA entries (`smollm2_lora`, `smollm2_lora_b`) create a small random PEFT
adapter for their base model, deterministically (fixed seed), save it under
`fixtures/cache/adapters/<name>/` (gitignored) and write the same golden
outputs computed by `peft`'s `PeftModel` (unmerged, float32) loaded from the
saved files.

Options:
  --models a,b      subset of models to process (default: all)
  --download-only   only download the checkpoints and create the adapters,
                    keep the committed goldens
"""

from __future__ import annotations

import argparse
import json
import os
import sys

# Keep the machine responsive: two compute threads are plenty for these models.
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "fixtures" / "cache"
GOLDEN_DIR = ROOT / "fixtures" / "golden"

# Pinned revisions: goldens are only valid for these exact weights.
MODELS = {
    "smollm2": ("HuggingFaceTB/SmolLM2-135M-Instruct", "12fd25f77366fa6b3b4b768ec3050bf629380bac"),
    "qwen3": ("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca"),
    "lfm2": ("LiquidAI/LFM2.5-350M", "9921cd4d82c0e3986887aa4b376f9446729ef8a3"),
}

ALLOW_PATTERNS = [
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
    "chat_template.json",
    "model.safetensors",
    "model.safetensors.index.json",
    "model-*.safetensors",
    "model.safetensors-*.safetensors",
]

# Small random LoRA adapters on SmolLM2-135M (30 layers). `cases` limits the
# prompts kept in the golden file.
ADAPTERS = {
    # Rank 8 on the attention q/v and the MLP of the upper ten layers.
    "smollm2_lora": {
        "base": "smollm2",
        "dir": "adapters/smollm2-lora-upper",
        "seed": 13,
        "config": {
            "r": 8,
            "lora_alpha": 16,
            "target_modules": ["q_proj", "v_proj", "gate_proj", "up_proj", "down_proj"],
            "layers_to_transform": list(range(20, 30)),
            "layers_pattern": "layers",
        },
        "cases": None,
    },
    # A second adapter to swap to: attention of every layer through a
    # regex, rsLoRA scaling and per-module rank and alpha.
    "smollm2_lora_b": {
        "base": "smollm2",
        "dir": "adapters/smollm2-lora-attention",
        "seed": 34,
        "config": {
            "r": 8,
            "lora_alpha": 16,
            "target_modules": r".*\.self_attn\.(q_proj|v_proj|o_proj)",
            "use_rslora": True,
            "rank_pattern": {"o_proj": 4},
            "alpha_pattern": {"o_proj": 4},
        },
        "cases": ["chat"],
    },
}

# Standard deviation of the random lora_B factors (lora_A uses 1/sqrt(in)):
# large enough to change the greedy answers, small enough to keep them
# fluent.
LORA_B_STD = 0.02

TOP_K = 20
GREEDY_TOKENS = 32

CHAT = [{"role": "user", "content": "What is the capital of France? Answer in one sentence."}]
PLAIN = "The café on Rue de Rivoli serves naïve crêpes, 日本語 menus and 🙂 emoji. Once upon a time,"
MULTI_TURN = [
    {"role": "user", "content": "Give me one word that rhymes with cat."},
    {"role": "assistant", "content": "Hat."},
    {"role": "user", "content": "Now give me two more, as a comma-separated list."},
]


def cache_path(repo: str) -> Path:
    return CACHE_DIR / repo.replace("/", "__")


def download(repo: str, revision: str) -> Path:
    from huggingface_hub import snapshot_download

    target = cache_path(repo)
    snapshot_download(repo, revision=revision, local_dir=target, allow_patterns=ALLOW_PATTERNS)
    return target


def cases_for(key: str) -> list[dict]:
    # The multi-turn case also checks that template kwargs are passed through.
    multi_kwargs = {"enable_thinking": False} if key == "qwen3" else {}
    return [
        {"name": "chat", "messages": CHAT, "template_kwargs": {}},
        {"name": "plain", "text": PLAIN},
        {"name": "multi_turn", "messages": MULTI_TURN, "template_kwargs": multi_kwargs},
    ]


def hidden_state_summary(hidden_states) -> list[dict]:
    """Residual stream at a few depths, small enough to commit.

    Indices follow `output_hidden_states`: 0 is the embedding output and
    `i` the output of decoder layer `i - 1`. The last index is skipped
    because `transformers` applies the final norm to it. For each kept
    index: the full vector at the last prompt position and the L2 norm at
    every position.
    """
    num_layers = len(hidden_states) - 1
    summary = []
    for index in sorted({0, num_layers // 2, num_layers - 1}):
        h = hidden_states[index][0]
        summary.append(
            {
                "index": index,
                "last_position": [float(f"{v:.7g}") for v in h[-1].tolist()],
                "position_norms": [float(f"{v:.7g}") for v in h.norm(dim=-1).tolist()],
            }
        )
    return summary


def load_reference(path: Path):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(2)
    torch.manual_seed(0)
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32)
    model.eval()
    return tokenizer, model


def make_adapter(key: str, repo: str, path: Path) -> Path:
    """Creates the random adapter `key` for the checkpoint in `path`."""
    import torch
    from peft import LoraConfig, get_peft_model

    spec = ADAPTERS[key]
    _, model = load_reference(path)
    config = LoraConfig(lora_dropout=0.0, bias="none", task_type="CAUSAL_LM", **spec["config"])
    peft_model = get_peft_model(model, config)
    generator = torch.Generator().manual_seed(spec["seed"])
    with torch.no_grad():
        for name, param in sorted(peft_model.named_parameters()):
            if ".lora_A." in name:
                std = param.shape[1] ** -0.5
            elif ".lora_B." in name:
                std = LORA_B_STD
            else:
                continue
            param.copy_(torch.randn(param.shape, generator=generator) * std)
    # Name the base by repository, not by the local path it was read from.
    peft_model.peft_config["default"].base_model_name_or_path = repo
    target = CACHE_DIR / spec["dir"]
    peft_model.save_pretrained(target)
    size = sum(f.stat().st_size for f in target.iterdir())
    print(f"{key}: wrote adapter {target.relative_to(ROOT)} ({size} bytes)")
    return target


def make_golden(key: str, repo: str, revision: str, path: Path, adapter: Path | None = None) -> dict:
    import torch
    import transformers

    tokenizer, model = load_reference(path)
    extra = {}
    if adapter is not None:
        import peft
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
        model.eval()
        extra = {
            "adapter": {"dir": str(adapter.relative_to(CACHE_DIR)), "scale": 1.0},
            "peft_version": peft.__version__,
        }

    keep = ADAPTERS[key]["cases"] if key in ADAPTERS else None
    base_key = ADAPTERS[key]["base"] if key in ADAPTERS else key
    cases = []
    for case in cases_for(base_key):
        if keep is not None and case["name"] not in keep:
            continue
        out = dict(case)
        if "messages" in case:
            prompt = tokenizer.apply_chat_template(
                case["messages"],
                tokenize=False,
                add_generation_prompt=True,
                **case["template_kwargs"],
            )
            # The template already contains any BOS token.
            ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
            out["add_special_tokens"] = False
        else:
            prompt = case["text"]
            ids = tokenizer(prompt, add_special_tokens=True)["input_ids"]
            out["add_special_tokens"] = True
        out["prompt"] = prompt
        out["input_ids"] = ids

        with torch.no_grad():
            seq = list(ids)
            result = model(torch.tensor([seq]), output_hidden_states=True)
            all_logits = result.logits[0]
            logits = all_logits[-1]
            top = torch.topk(logits, TOP_K)
            out["top_logits"] = [[int(i), float(v)] for v, i in zip(top.values, top.indices)]
            # Every prompt position: checks per-position logits.
            out["position_argmax"] = [int(i) for i in all_logits.argmax(dim=-1)]
            if case["name"] == "chat":
                out["hidden_states"] = hidden_state_summary(result.hidden_states)

            # Full recompute at every step: no cache implementation involved.
            # Stop tokens are ignored so every model yields exactly 32 tokens.
            greedy, margins = [], []
            for _ in range(GREEDY_TOKENS):
                step = model(torch.tensor([seq])).logits[0, -1]
                best = torch.topk(step, 2)
                token = int(best.indices[0])
                greedy.append(token)
                margins.append(round(float(best.values[0] - best.values[1]), 6))
                seq.append(token)
        out["greedy_ids"] = greedy
        out["greedy_margins"] = margins
        out["greedy_text"] = tokenizer.decode(greedy)
        cases.append(out)
        print(f"  {case['name']}: {len(ids)} prompt tokens -> {out['greedy_text']!r}")

    return {
        "model": key,
        "repo": repo,
        "revision": revision,
        "dtype": "float32",
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        **extra,
        "cases": cases,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    everything = [*MODELS, *ADAPTERS]
    parser.add_argument("--models", default=",".join(everything), help="comma-separated subset of: " + ", ".join(everything))
    parser.add_argument("--download-only", action="store_true", help="only download checkpoints and create adapters")
    args = parser.parse_args()

    keys = [k.strip() for k in args.models.split(",") if k.strip()]
    unknown = [k for k in keys if k not in everything]
    if unknown:
        parser.error(f"unknown models: {', '.join(unknown)}")

    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    for key in keys:
        base = ADAPTERS[key]["base"] if key in ADAPTERS else key
        repo, revision = MODELS[base]
        print(f"{key}: downloading {repo}@{revision[:8]}")
        path = download(repo, revision)
        adapter = make_adapter(key, repo, path) if key in ADAPTERS else None
        if args.download_only:
            continue
        print(f"{key}: computing golden outputs in float32")
        golden = make_golden(key, repo, revision, path, adapter)
        dest = GOLDEN_DIR / f"{key}.json"
        dest.write_text(json.dumps(golden, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"{key}: wrote {dest.relative_to(ROOT)} ({dest.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
