# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch==2.15.0",
#   "transformers==5.24.1",
#   "safetensors>=0.4",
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
"""Golden outputs of Qwen3.5's multi-token prediction (MTP) head.

Run with `uv run scripts/fixtures/make_mtp_fixtures.py` after
`cargo xtask fixtures --download-only` (it reads the Qwen3.5-0.8B
checkpoint from `fixtures/cache/Qwen__Qwen3.5-0.8B/`). Writes
`fixtures/golden/mtp_qwen35.json`, which
`crates/webslm-models/tests/mtp.rs` checks.

`transformers` loads Qwen3.5 checkpoints without their `mtp.*` tensors, so
the head is built here from `transformers`' own Qwen3.5 blocks (a
full-attention `Qwen3_5DecoderLayer`, `Qwen3_5RMSNorm`, the model's rotary
embedding), wired as vLLM's `Qwen3_5MultiTokenPredictor`
(`vllm/model_executor/models/qwen3_5_mtp.py`):

    x      = fc(cat([pre_fc_norm_embedding(embed(t[p + 1])),
                     pre_fc_norm_hidden(h[p])]))
    out    = norm(layer(x))      # RoPE position p, causal over the rows
    logits = lm_head(out)        # the model's tied output projection

where `h[p]` is the model's last hidden state at `p` after its final norm.
Everything runs in float32 on the CPU.

For the golden prompt (the first `qwen35` golden case) it records the
model's greedy next token, then runs the head over every prompt position
(`t[p + 1]` the next prompt token, and the greedy token after the last
one), and records the top-20 logits of the first draft (the last row), the
head's argmax at every row, and three drafts made autoregressively (each
draft's row reads the head's previous output as its hidden state).
"""

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = ROOT / "fixtures" / "cache" / "Qwen__Qwen3.5-0.8B"
GOLDEN = ROOT / "fixtures" / "golden" / "qwen35.json"
OUTPUT = ROOT / "fixtures" / "golden" / "mtp_qwen35.json"
TOP = 20
DRAFTS = 3


def main() -> None:
    import torch
    from safetensors import safe_open
    from transformers import AutoModelForCausalLM
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
    golden = json.loads(GOLDEN.read_text())
    case = golden["cases"][0]
    ids = case["input_ids"]

    model = AutoModelForCausalLM.from_pretrained(CHECKPOINT, dtype=torch.float32)
    model.eval()
    text_model = model.model
    # The loaded model's config: its attention implementation is set.
    text = text_model.config

    # The head, from the checkpoint's `mtp.*` tensors.
    full = text.layer_types.index("full_attention")
    hidden_size = text.hidden_size
    eps = text.rms_norm_eps
    layer = qwen.Qwen3_5DecoderLayer(text, full).float().eval()
    pre_fc_norm_embedding = qwen.Qwen3_5RMSNorm(hidden_size, eps=eps).float()
    pre_fc_norm_hidden = qwen.Qwen3_5RMSNorm(hidden_size, eps=eps).float()
    norm = qwen.Qwen3_5RMSNorm(hidden_size, eps=eps).float()
    fc = torch.nn.Linear(2 * hidden_size, hidden_size, bias=False).float()
    files = sorted(CHECKPOINT.glob("*.safetensors"))
    loaded = 0
    with torch.no_grad():
        for file in files:
            with safe_open(file, "pt") as f:
                for name in f.keys():
                    if not name.startswith("mtp."):
                        continue
                    value = f.get_tensor(name).float()
                    rest = name[len("mtp.") :]
                    if rest.startswith("layers.0."):
                        target = layer.get_parameter(rest[len("layers.0.") :])
                    else:
                        module = {
                            "fc.weight": fc,
                            "norm.weight": norm,
                            "pre_fc_norm_embedding.weight": pre_fc_norm_embedding,
                            "pre_fc_norm_hidden.weight": pre_fc_norm_hidden,
                        }[rest]
                        target = module.weight
                    assert target.shape == value.shape, (name, target.shape, value.shape)
                    target.copy_(value)
                    loaded += 1
    assert loaded == 15, f"{loaded} mtp tensors"
    embed = text_model.get_input_embeddings()
    lm_head = model.get_output_embeddings()

    def rope(positions):
        # Text tokens: the same position on the three M-RoPE axes.
        position_ids = torch.tensor(positions).view(1, 1, -1).expand(3, 1, -1)
        dummy = torch.zeros(1, len(positions), hidden_size)
        return text_model.rotary_emb(dummy, position_ids)

    def causal(n):
        mask = torch.full((n, n), float("-inf")).triu(1)
        return mask.view(1, 1, n, n)

    def head(hidden, tokens, positions):
        x = torch.cat(
            [
                pre_fc_norm_embedding(embed(torch.tensor([tokens]))),
                pre_fc_norm_hidden(hidden),
            ],
            dim=-1,
        )
        x = fc(x)
        out = layer(
            x,
            position_embeddings=rope(positions),
            attention_mask=causal(len(tokens)),
            position_ids=torch.tensor([positions]),
        )
        if isinstance(out, tuple):
            out = out[0]
        return norm(out)

    with torch.no_grad():
        out = text_model(input_ids=torch.tensor([ids]))
        hidden = out.last_hidden_state  # after the final norm
        logits = lm_head(hidden)[0]
        next_token = int(logits[-1].argmax())
        n = len(ids)
        tokens = ids[1:] + [next_token]
        rows = head(hidden, tokens, list(range(n)))
        first = lm_head(rows)[0]
        top = torch.topk(first[-1], TOP)
        argmax = [int(i) for i in first.argmax(-1)]
        # Autoregressive drafts: each new row reads the head's last output.
        drafts = [int(first[-1].argmax())]
        row_hidden, row_tokens = hidden, tokens
        last = rows[:, -1:]
        second_top = None
        while len(drafts) < DRAFTS:
            row_hidden = torch.cat([row_hidden, last], dim=1)
            row_tokens = row_tokens + [drafts[-1]]
            rows = head(row_hidden, row_tokens, list(range(len(row_tokens))))
            step = lm_head(rows)[0][-1]
            if second_top is None:
                second_top = torch.topk(step, TOP)
            drafts.append(int(step.argmax()))
            last = rows[:, -1:]

    result = {
        "repo": golden["repo"],
        "case": case["name"],
        "input_ids": ids,
        "next_token": next_token,
        "first_draft_top": {
            "ids": [int(i) for i in top.indices],
            "logits": [float(v) for v in top.values],
        },
        "second_draft_top": {
            "ids": [int(i) for i in second_top.indices],
            "logits": [float(v) for v in second_top.values],
        },
        "argmax": argmax,
        "drafts": drafts,
    }
    OUTPUT.write_text(json.dumps(result, indent=1) + "\n")
    print(f"wrote {OUTPUT.relative_to(ROOT)}: next {next_token}, drafts {drafts}")


if __name__ == "__main__":
    main()
