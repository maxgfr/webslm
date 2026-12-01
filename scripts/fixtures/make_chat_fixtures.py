# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch==2.15.0",
#   "transformers==5.24.1",
#   "huggingface_hub>=1.0",
#   "jinja2>=3.1",
#   "tokenizers==0.23.3",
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
"""Write the multi-turn chat fixtures.

Run with `uv run scripts/fixtures/make_chat_fixtures.py` after
`cargo xtask fixtures --download-only` (the checkpoints in `fixtures/cache/`).

1. `fixtures/golden/chat_templates.json`: a few conversations per model (a
   system prompt, a follow-up that needs an earlier turn, assistant turns
   holding reasoning blocks, odd spacing) rendered by `transformers`'
   `apply_chat_template`, with the generation prompt and, for the history
   the next turn starts from, without it; thinking on and off for the
   reasoning models. Each case holds the text and its token ids (encoded
   with the checkpoint's tokenizer.json, see `template_cases`). No weights
   are read.
2. `fixtures/golden/chat_greedy.json` (`--greedy`): one conversation per
   model whose assistant turns are the model's own greedy answers in
   float32 (each answer, decoded, becomes the history of the next turn):
   the generated ids, their top-2 margins and the text.

Options:
  --models a,b   subset of models (default: all)
  --greedy       also write the greedy conversations (loads every model)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "fixtures" / "cache"
GOLDEN_DIR = ROOT / "fixtures" / "golden"

# Checkpoint directories under fixtures/cache (same revisions as
# make_fixtures.py; SmolLM2-360M shares the 135M tokenizer and template).
MODELS = {
    "smollm2": "HuggingFaceTB__SmolLM2-135M-Instruct",
    "smollm2_360m": "HuggingFaceTB__SmolLM2-360M-Instruct",
    "lfm2": "LiquidAI__LFM2.5-350M",
    "qwen3": "Qwen__Qwen3-0.6B",
    "qwen35": "Qwen__Qwen3.5-0.8B",
    "lfm3": "LiquidAI__LFM3-1.7B",
}
# Templates that read `enable_thinking`.
THINKING = {"qwen3", "qwen35", "lfm3"}
# Models whose greedy conversation is recorded by default (LFM3 1.7B in
# float32 needs about 7 GB).
GREEDY = ["smollm2", "smollm2_360m", "lfm2", "qwen3", "qwen35"]

SYSTEM = "You are a helpful assistant. Answer briefly."
CONVERSATIONS = {
    "name": [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": "My name is Ana and I live in Lisbon."},
        {"role": "assistant", "content": "Nice to meet you, Ana! Lisbon is a beautiful city."},
        {"role": "user", "content": "What is my name, and where do I live?"},
    ],
    "reasoning": [
        {"role": "user", "content": "What is 12 times 3?"},
        {"role": "assistant", "content": "<think>\n12 times 3 is 36.\n</think>\n\n12 × 3 = 36."},
        {"role": "user", "content": "Now add 4 to that."},
        {"role": "assistant", "content": "<think>\n36 plus 4 is 40.\n</think>\n\n36 + 4 = 40."},
        {"role": "user", "content": "And divide it by 8?"},
    ],
    "spacing": [
        {"role": "user", "content": "  List two colours, one per line.\n"},
        {"role": "assistant", "content": "Red\nBlue\n\n"},
        {"role": "user", "content": "Café? 日本語 🙂"},
    ],
}

GREEDY_TURNS = [
    "My name is Ana and I live in Lisbon.",
    "What is my name?",
    "Which city do I live in?",
]
GREEDY_MAX_TOKENS = 48


def kwargs_for(key: str) -> list[dict]:
    if key in THINKING:
        return [{}, {"enable_thinking": False}, {"enable_thinking": True}]
    return [{}]


def tokenizer_for(key: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(CACHE_DIR / MODELS[key])


def template_cases(key: str) -> list[dict]:
    import tokenizers

    tokenizer = tokenizer_for(key)
    # Token ids come from the checkpoint's own tokenizer.json, as
    # `tokenizers` runs it (and as transformers 4 did). transformers 5
    # rebuilds some pipelines from the tokenizer class instead: SmolLM2's
    # GPT2Tokenizer splits "\n\n" before a digit into two tokens where
    # tokenizer.json keeps one. Such cases also record `transformers_ids`.
    pipeline = tokenizers.Tokenizer.from_file(str(CACHE_DIR / MODELS[key] / "tokenizer.json"))
    cases = []
    for name, messages in CONVERSATIONS.items():
        # The prompt of the last turn, then the history the turn before
        # leaves (ending with an assistant message, no generation prompt).
        variants = [(messages, True), (messages[:-1], False)]
        for kwargs in kwargs_for(key):
            for msgs, add_generation_prompt in variants:
                text = tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=add_generation_prompt, **kwargs
                )
                ids = pipeline.encode(text, add_special_tokens=False).ids
                case = {
                    "conversation": name,
                    "messages": len(msgs),
                    "add_generation_prompt": add_generation_prompt,
                    "template_kwargs": kwargs,
                    "text": text,
                    "ids": ids,
                }
                transformers_ids = tokenizer(text, add_special_tokens=False)["input_ids"]
                if transformers_ids != ids:
                    case["transformers_ids"] = transformers_ids
                cases.append(case)
    return cases


def greedy_conversation(key: str) -> dict:
    import torch
    from transformers import AutoModelForCausalLM

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
    tokenizer = tokenizer_for(key)
    model = AutoModelForCausalLM.from_pretrained(CACHE_DIR / MODELS[key], dtype=torch.float32)
    model.eval()
    import tokenizers

    pipeline = tokenizers.Tokenizer.from_file(str(CACHE_DIR / MODELS[key] / "tokenizer.json"))
    kwargs = {"enable_thinking": False} if key in THINKING else {}
    stop = set()
    for source in (model.generation_config.eos_token_id, model.config.eos_token_id, tokenizer.eos_token_id):
        if isinstance(source, int):
            stop.add(source)
        elif source is not None:
            stop.update(source)

    messages = [{"role": "system", "content": SYSTEM}]
    turns = []
    for user in GREEDY_TURNS:
        messages.append({"role": "user", "content": user})
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kwargs)
        ids = pipeline.encode(text, add_special_tokens=False).ids
        generated, margins = [], []
        cache = None
        seq = torch.tensor([ids])
        with torch.no_grad():
            for _ in range(GREEDY_MAX_TOKENS):
                out = model(seq, cache=cache, use_cache=True)
                cache = out.cache
                logits = out.logits[0, -1]
                best = torch.topk(logits, 2)
                token = int(best.indices[0])
                generated.append(token)
                margins.append(round(float(best.values[0] - best.values[1]), 6))
                if token in stop:
                    break
                seq = torch.tensor([[token]])
        answer_ids = [t for t in generated if t not in stop]
        answer = tokenizer.decode(answer_ids, skip_special_tokens=True)
        turns.append(
            {
                "user": user,
                "prompt_ids": ids,
                "generated_ids": generated,
                "margins": margins,
                "answer": answer,
            }
        )
        messages.append({"role": "assistant", "content": answer})
        print(f"  {key}: {user!r} -> {answer!r}")
    return {
        "dir": MODELS[key],
        "system": SYSTEM,
        "template_kwargs": kwargs,
        "max_tokens": GREEDY_MAX_TOKENS,
        "stop_ids": sorted(stop),
        "turns": turns,
    }


NUMBER_LIST = re.compile(r"\[(\s*-?[0-9][0-9.e+-]*(?:,\s*-?[0-9][0-9.e+-]*)*\s*)\]")


def write(path: Path, document: dict) -> None:
    text = json.dumps(document, ensure_ascii=False, indent=1)
    # One line per list of numbers (token ids, margins).
    text = NUMBER_LIST.sub(lambda m: "[" + ", ".join(v.strip() for v in m.group(1).split(",")) + "]", text)
    path.write_text(text + "\n", encoding="utf-8")
    print(f"wrote {path.relative_to(ROOT)} ({path.stat().st_size} bytes)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", default=",".join(MODELS), help="comma-separated subset of: " + ", ".join(MODELS))
    parser.add_argument("--greedy", action="store_true", help="also record the greedy conversations")
    args = parser.parse_args()
    keys = [k.strip() for k in args.models.split(",") if k.strip()]
    unknown = [k for k in keys if k not in MODELS]
    if unknown:
        parser.error(f"unknown models: {', '.join(unknown)}")

    import transformers

    templates_path = GOLDEN_DIR / "chat_templates.json"
    templates = json.loads(templates_path.read_text()) if templates_path.exists() else {"models": {}}
    templates["transformers_version"] = transformers.__version__
    templates["conversations"] = CONVERSATIONS
    for key in keys:
        templates["models"][key] = {"dir": MODELS[key], "cases": template_cases(key)}
        print(f"{key}: {len(templates['models'][key]['cases'])} template cases")
    write(templates_path, templates)

    if args.greedy:
        import torch

        greedy_path = GOLDEN_DIR / "chat_greedy.json"
        greedy = json.loads(greedy_path.read_text()) if greedy_path.exists() else {"models": {}}
        greedy["transformers_version"] = transformers.__version__
        greedy["torch_version"] = torch.__version__
        for key in keys:
            if key not in GREEDY and args.models == ",".join(MODELS):
                continue
            greedy["models"][key] = greedy_conversation(key)
            write(greedy_path, greedy)
    return 0


if __name__ == "__main__":
    sys.exit(main())
