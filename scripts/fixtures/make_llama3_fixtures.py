# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch==2.15.0",
#   "transformers==5.24.1",
#   "numpy>=2.2.6",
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
"""Write the `transformers` reference of Llama 3 RoPE scaling.

Run with `uv run scripts/fixtures/make_llama3_fixtures.py`. It builds a tiny
random Llama 3-style model with `transformers` (float32, eager attention,
grouped-query attention, tied embeddings, `rope_type: llama3`) whose weights
come from the deterministic generator of `webslm_ops::conformance::random`,
so the Rust test rebuilds the same checkpoint from the seeds written in the
fixture, without any file. The RoPE parameters (`rope_theta` 10000,
`head_dim` 16, `original_max_position_embeddings` 64, `low_freq_factor` 1,
`high_freq_factor` 4) put the eight rotated frequencies in all three
regimes of Llama 3 scaling: kept, smoothed and divided by `factor`.

It writes `fixtures/golden/llama3_rope.json`: the `config.json` that
`save_pretrained` writes, the tensor seeds, the input ids, the inverse
frequencies of `transformers`' rotary embedding, the top-10 logits and the
argmax at every position, and how far the logits move without the scaling
(so the test knows its tolerance is far below what a missing scaling costs).

The vocabulary is SmolLM2's (49,152 tokens) so that
`make_gguf_fixtures.py` can convert the same checkpoint with llama.cpp's own
converter (which needs a tokenizer it knows) to
`fixtures/cache/gguf/tiny-llama3-f32.gguf`, where the scaling becomes the
`rope_freqs.weight` frequency factors: [`write_checkpoint`] is what it calls.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")

import numpy as np
import torch
from transformers import LlamaConfig, LlamaForCausalLM

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "fixtures" / "golden" / "llama3_rope.json"
SMOLLM2 = ROOT / "fixtures" / "cache" / "HuggingFaceTB__SmolLM2-135M-Instruct"
TOKENIZER_FILES = ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"]
MASK = (1 << 64) - 1
TOP_K = 10

torch.set_num_threads(2)


def random(n: int, seed: int, scale: float) -> np.ndarray:
    """`webslm_ops::conformance::random`, bit for bit (f32 arithmetic)."""
    state = ((seed * 0x9E3779B97F4A7C15) & MASK) | 1
    out = np.empty(n, dtype=np.float32)
    two24 = np.float32(1 << 24)
    for i in range(n):
        state = (state * 6364136223846793005 + 1442695040888963407) & MASK
        unit = np.float32(state >> 40) / two24
        out[i] = (unit * np.float32(2.0) - np.float32(1.0)) * np.float32(scale)
    return out


ROPE_SCALING = {
    "rope_type": "llama3",
    "factor": 8.0,
    "low_freq_factor": 1.0,
    "high_freq_factor": 4.0,
    "original_max_position_embeddings": 64,
}
CONFIG = {
    "model_type": "llama",
    "architectures": ["LlamaForCausalLM"],
    "hidden_size": 32,
    "intermediate_size": 48,
    "num_hidden_layers": 2,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 16,
    "vocab_size": 49152,
    "rms_norm_eps": 1e-5,
    "rope_theta": 10000.0,
    "rope_scaling": ROPE_SCALING,
    "tie_word_embeddings": True,
    "max_position_embeddings": 512,
    "attention_bias": False,
    "mlp_bias": False,
    "hidden_act": "silu",
    "bos_token_id": 1,
    "eos_token_id": 2,
}
PROJ = {
    "q_proj": "self_attn.q_proj",
    "k_proj": "self_attn.k_proj",
    "v_proj": "self_attn.v_proj",
    "o_proj": "self_attn.o_proj",
    "gate_proj": "mlp.gate_proj",
    "up_proj": "mlp.up_proj",
    "down_proj": "mlp.down_proj",
}
# 48 positions, spread over the vocabulary.
INPUT_IDS = [(i * 7919 + 13) % CONFIG["vocab_size"] for i in range(48)]


def tensor_specs() -> list[dict]:
    c = CONFIG
    d, f, v = c["hidden_size"], c["intermediate_size"], c["vocab_size"]
    q = c["num_attention_heads"] * c["head_dim"]
    kv = c["num_key_value_heads"] * c["head_dim"]
    specs = [
        {"name": "model.embed_tokens.weight", "shape": [v, d], "scale": 1.0, "offset": 0.0},
        {"name": "model.norm.weight", "shape": [d], "scale": 0.2, "offset": 1.0},
    ]
    for i in range(c["num_hidden_layers"]):
        p = f"model.layers.{i}"
        specs += [
            {"name": f"{p}.input_layernorm.weight", "shape": [d], "scale": 0.2, "offset": 1.0},
            {"name": f"{p}.post_attention_layernorm.weight", "shape": [d], "scale": 0.2, "offset": 1.0},
        ]
        shapes = {
            "q_proj": [q, d],
            "k_proj": [kv, d],
            "v_proj": [kv, d],
            "o_proj": [d, q],
            "gate_proj": [f, d],
            "up_proj": [f, d],
            "down_proj": [d, f],
        }
        for proj, shape in shapes.items():
            specs.append({"name": f"{p}.{PROJ[proj]}.weight", "shape": shape, "scale": 0.4, "offset": 0.0})
    for seed, spec in enumerate(specs, start=1000):
        spec["seed"] = seed
    return specs


def build(rope_scaling: dict | None = ROPE_SCALING) -> LlamaForCausalLM:
    """The tiny model, with `rope_scaling` (or plain RoPE for `None`)."""
    config = LlamaConfig(**{**CONFIG, "rope_scaling": rope_scaling})
    config._attn_implementation = "eager"
    model = LlamaForCausalLM(config).to(torch.float32).eval()
    state = {}
    for spec in tensor_specs():
        n = int(np.prod(spec["shape"]))
        values = random(n, spec["seed"], spec["scale"]) + np.float32(spec["offset"])
        state[spec["name"]] = torch.from_numpy(values.reshape(spec["shape"]))
    missing, unexpected = model.load_state_dict(state, strict=False)
    assert not unexpected, unexpected
    assert set(missing) <= {"lm_head.weight"}, missing
    model.tie_weights()
    return model


def write_checkpoint(directory: Path) -> None:
    """The tiny model as a Hugging Face checkpoint in `directory`, with
    SmolLM2's tokenizer files (llama.cpp's converter needs a tokenizer)."""
    directory.mkdir(parents=True, exist_ok=True)
    build().save_pretrained(directory, safe_serialization=True)
    for name in TOKENIZER_FILES:
        if (SMOLLM2 / name).is_file():
            shutil.copy(SMOLLM2 / name, directory / name)


@torch.no_grad()
def logits(model: LlamaForCausalLM) -> torch.Tensor:
    return model(torch.tensor([INPUT_IDS])).logits[0].float()


def main() -> None:
    model = build()
    with tempfile.TemporaryDirectory() as tmp:
        model.save_pretrained(tmp, safe_serialization=True)
        saved_config = json.loads((Path(tmp) / "config.json").read_text())
    scaled = logits(model)
    plain = logits(build(None))
    top = torch.topk(scaled, TOP_K, dim=-1)
    inv_freq = model.model.rotary_emb.inv_freq.float()
    out = {
        "config": saved_config,
        "tensors": tensor_specs(),
        "input_ids": INPUT_IDS,
        "inv_freq": inv_freq.tolist(),
        "top_logits": [
            [[int(i), float(v)] for i, v in zip(ids, values)]
            for ids, values in zip(top.indices.tolist(), top.values.tolist())
        ],
        "position_argmax": scaled.argmax(dim=-1).tolist(),
        "unscaled_max_diff": float((scaled - plain).abs().max()),
    }
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {OUT}: {len(INPUT_IDS)} positions, without the scaling the logits move by up to "
          f"{out['unscaled_max_diff']:.3f}")


if __name__ == "__main__":
    main()
