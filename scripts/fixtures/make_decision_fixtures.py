# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch==2.15.0",
#   "transformers==5.24.1",
#   "safetensors",
#   "huggingface_hub>=1.0",
# ]
# ///
"""Reference typed decisions, using Transformers and PyTorch's own head blocks.

Run: uv run scripts/fixtures/make_decision_fixtures.py
The checkpoint is pinned and downloaded into fixtures/cache. No weights ship
with webslm. The Rust test consumes the small JSON containing probabilities.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
MODELS = {
    "oscar": ("mgoeckel/oscar-1-17m", "a443c18107534cb3148941de601e15a89a2c6da3", "rl_agent_config.json"),
    "laya": ("convaiinnovations/laya", "ed6524f5ce8961e6b8dbd25004fa9b8ac8e80ec5", "rl_agent_config.json"),
    "julia": ("SupersonicLabs/Julia-1", "9c4e0c5870f7841fb74a23033eab723b3fea7bd7", "julia_config.json"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, default="oscar")
    args = parser.parse_args()
    repo, revision, config_name = MODELS[args.model]
    directory = ROOT / "fixtures/cache" / repo.replace("/", "__")
    files = [
        "config.json", "encoder/config.json", config_name, "tokenizer/tokenizer.json",
        "tokenizer/tokenizer_config.json", "model.safetensors",
    ]
    torch.set_num_threads(2)
    if not all((directory / f).exists() for f in files):
        snapshot_download(repo, revision=revision, local_dir=directory, allow_patterns=files)
    decision = json.loads((directory / config_name).read_text())
    config = AutoConfig.from_pretrained(directory / "encoder")
    model = AutoModel.from_config(config).float().eval()
    weights = load_file(directory / "model.safetensors")
    model.load_state_dict({k.removeprefix("encoder.").removeprefix("model."): v.float()
                           for k, v in weights.items() if k.startswith("encoder.")})
    head = torch.nn.TransformerEncoder(
        torch.nn.TransformerEncoderLayer(
            config.hidden_size, config.num_attention_heads,
            dim_feedforward=weights["head.layers.0.linear1.weight"].shape[0],
            dropout=0, activation="relu", batch_first=True, norm_first=True,
        ),
        decision["head_layers"], enable_nested_tensor=False,
    ).eval()
    head.load_state_dict({k.removeprefix("head."): v.float()
                          for k, v in weights.items() if k.startswith("head.")})
    scorer = torch.nn.Sequential(
        torch.nn.LayerNorm(config.hidden_size), torch.nn.Linear(config.hidden_size, config.hidden_size),
        torch.nn.GELU(), torch.nn.Linear(config.hidden_size, 1),
    ).eval()
    scorer.load_state_dict({k.removeprefix("scorer."): v.float()
                            for k, v in weights.items() if k.startswith("scorer.")})
    tokenizer = AutoTokenizer.from_pretrained(directory / "tokenizer")
    state = "A parcel arrived damaged. The customer wants a replacement before Friday."
    questions = [
        dict(type="choice", question="What is the requested remedy?", options=["refund", "replacement"]),
        dict(type="choice", question="What is the requested remedy?", options=["refund", "replacement", "tracking", "cancel"]),
        dict(type="choice", question="Which team should handle this?", options=["billing", "delivery", "sales", "support", "legal", "returns", "fraud"]),
        dict(type="choice", question="Which topic is this?", options=["billing", "delivery", "sales", "support", "legal", "returns", "fraud", "security", "accounts", "technical", "other"]),
        dict(type="score", question="How urgent is the request?", options=["low", "medium", "high"]),
        dict(type="noul", question="Is the parcel damaged?"),
    ]
    outputs = []
    with torch.inference_mode():
        for q in questions:
            kind = q["type"]
            col = ["choice", "score", "noul"].index(kind)
            choices = q.get("options", ["false", "true"])
            if args.model == "julia":
                options = choices
            elif kind == "score":
                options = [f"level {i}: {s}" for i, s in enumerate(choices)]
            elif kind == "noul":
                options = ["false: no, the statement does not hold", "true: yes, the statement holds"]
            else:
                options = choices
            text = (
                tokenizer.cls_token + f"{kind} question: {q['question']}" + tokenizer.sep_token
                + "".join(tokenizer.mask_token + " " + option for option in options)
                + tokenizer.sep_token + state + tokenizer.sep_token
            )
            tokens = tokenizer(text, add_special_tokens=False, return_tensors="pt")
            markers = tokens["input_ids"][0] == tokenizer.mask_token_id
            encoded = model(**tokens).last_hidden_state
            encoded = encoded + weights["type_emb.weight"][col].float()
            logits = scorer(head(encoded))[0, markers, 0]
            n = len(choices)
            bucket = "2" if n <= 2 else "3-5" if n <= 5 else "6-10" if n <= 10 else "11+"
            base = decision.get("temperature", [1.0, 1.0, 1.0])[col]
            temperature = decision.get("temperature_by_options", {}).get(f"{kind}:{bucket}", base)
            probs = torch.softmax(logits / temperature, 0)
            outputs.append(probs.tolist())
    golden = dict(repo=repo, revision=revision, reference="Transformers 5.24.1 and PyTorch 2.15.0, F32", state=state, questions=questions, probabilities=outputs)
    (ROOT / "fixtures/golden" / f"decision_{args.model}.json").write_text(json.dumps(golden, indent=2) + "\n")
    print(json.dumps(golden, indent=2))

if __name__ == "__main__":
    main()
