# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch==2.15.0",
#   "transformers==5.24.1",
#   "numpy>=2.0",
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
"""Write the PyTorch reference of on-device training (`webslm_models::train`).

Run with `uv run scripts/fixtures/make_train_fixtures.py`. It builds a tiny
random llama with `transformers` (float32, eager attention, grouped-query
attention, tied embeddings) whose weights come from the deterministic
generator of `webslm_ops::conformance::random`, so the Rust test rebuilds the
same checkpoint from the seeds written in the fixture, without any file.

For each case it attaches trainable deltas the way neoteny's `Habit` does
(forward hooks: LoRA `out + (x Aᵀ) Bᵀ · alpha / r`, or a dense `out + x ΔWᵀ`),
computes the training objective of `webslm_models::train` (cross-entropy and
KL divergence per token, top-k teachers with neoteny's `coarse_kl`, full
teacher logits, or the base model as teacher; per-sequence or per-token
reduction; weighted groups), its gradients, then one `torch.optim.AdamW` step
at the first learning rate of the cosine schedule followed by neoteny's norm
anchor, and writes everything to `fixtures/golden/train.json`.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")

import numpy as np
import torch
from transformers import LlamaConfig, LlamaForCausalLM

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "fixtures" / "golden" / "train.json"
MASK = (1 << 64) - 1

torch.manual_seed(0)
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


CONFIG = {
    "model_type": "llama",
    "architectures": ["LlamaForCausalLM"],
    "hidden_size": 32,
    "intermediate_size": 48,
    "num_hidden_layers": 3,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 8,
    "vocab_size": 64,
    "rms_norm_eps": 1e-5,
    "rope_theta": 10000.0,
    "tie_word_embeddings": True,
    "max_position_embeddings": 64,
    "attention_bias": False,
    "mlp_bias": False,
    "hidden_act": "silu",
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
        for name, out, inp in [
            ("self_attn.q_proj", q, d),
            ("self_attn.k_proj", kv, d),
            ("self_attn.v_proj", kv, d),
            ("self_attn.o_proj", d, q),
            ("mlp.gate_proj", f, d),
            ("mlp.up_proj", f, d),
            ("mlp.down_proj", d, f),
        ]:
            specs.append({"name": f"{p}.{name}.weight", "shape": [out, inp], "scale": 0.3, "offset": 0.0})
    for j, s in enumerate(specs):
        s["seed"] = 1000 + j
    return specs


def build_model(specs: list[dict]) -> LlamaForCausalLM:
    config = LlamaConfig(**{k: v for k, v in CONFIG.items() if k not in ("model_type", "architectures")})
    config._attn_implementation = "eager"
    model = LlamaForCausalLM(config).float().eval()
    state = {}
    for s in specs:
        n = int(np.prod(s["shape"]))
        values = random(n, s["seed"], s["scale"]) + np.float32(s["offset"])
        state[s["name"]] = torch.from_numpy(values.reshape(s["shape"]).copy())
    state["lm_head.weight"] = state["model.embed_tokens.weight"]
    missing, unexpected = model.load_state_dict(state, strict=False)
    assert not unexpected and all("rotary" in m for m in missing), (missing, unexpected)
    for p in model.parameters():
        p.requires_grad_(False)
    return model


class Deltas:
    """Trainable deltas attached with forward hooks (neoteny's `Habit`)."""

    def __init__(self, model, method: dict, init: dict):
        self.method = method
        self.enabled = True
        self.params: dict[str, torch.nn.Parameter] = {}
        self.base: dict[str, torch.Tensor] = {}
        self.handles = []
        lora = method["kind"] == "lora"
        self.scaling = method["alpha"] / method["rank"] if lora else 1.0
        for i in method["layers"]:
            for t in method["targets"]:
                module_name = f"model.layers.{i}.{PROJ[t]}"
                mod = model.get_submodule(module_name)
                out_f, in_f = mod.weight.shape
                spec = init[module_name]
                self.base[module_name] = mod.weight.detach().clone()
                if lora:
                    r = method["rank"]
                    a = random(r * in_f, spec["a_seed"], spec["a_scale"]).reshape(r, in_f)
                    b = random(out_f * r, spec["b_seed"], spec["b_scale"]).reshape(out_f, r)
                    self.params[f"{module_name}.lora_A"] = torch.nn.Parameter(torch.from_numpy(a.copy()))
                    self.params[f"{module_name}.lora_B"] = torch.nn.Parameter(torch.from_numpy(b.copy()))
                else:
                    d = random(out_f * in_f, spec["d_seed"], spec["d_scale"]).reshape(out_f, in_f)
                    self.params[f"{module_name}.delta"] = torch.nn.Parameter(torch.from_numpy(d.copy()))
                self.handles.append(mod.register_forward_hook(self.hook(module_name)))

    def hook(self, name):
        def fn(mod, inp, out):
            if not self.enabled:
                return out
            x = inp[0]
            if self.method["kind"] == "lora":
                a, b = self.params[f"{name}.lora_A"], self.params[f"{name}.lora_B"]
                return out + (x @ a.t()) @ b.t() * self.scaling
            return out + x @ self.params[f"{name}.delta"].t()

        return fn

    @torch.no_grad()
    def norm_anchor(self, ratio: float) -> int:
        """neoteny `Habit.norm_anchor`."""
        n = 0
        for name, w in self.base.items():
            lim = ratio * float(torch.linalg.matrix_norm(w.float()))
            if self.method["kind"] == "lora":
                b, a = self.params[f"{name}.lora_B"], self.params[f"{name}.lora_A"]
                nrm = self.scaling * math.sqrt(max(0.0, float(torch.trace((b.t() @ b) @ (a @ a.t())))))
                if nrm > lim:
                    b.mul_(lim / nrm)
                    n += 1
            else:
                d = self.params[f"{name}.delta"]
                nrm = float(torch.linalg.matrix_norm(d))
                if nrm > lim:
                    d.mul_(lim / nrm)
                    n += 1
        return n

    @torch.no_grad()
    def ratios(self) -> dict[str, float]:
        out = {}
        for name, w in self.base.items():
            if self.method["kind"] == "lora":
                b, a = self.params[f"{name}.lora_B"], self.params[f"{name}.lora_A"]
                delta = self.scaling * (b @ a)
            else:
                delta = self.params[f"{name}.delta"]
            out[name] = float(torch.linalg.matrix_norm(delta) / torch.linalg.matrix_norm(w))
        return out


def coarse_kl(prob: torch.Tensor, sup: torch.Tensor, logq: torch.Tensor) -> torch.Tensor:
    """neoteny `night.coarse_kl`, verbatim."""
    lq = logq.gather(-1, sup)
    p = prob.clamp(min=0)
    terms = torch.where(p > 0, p * (torch.log(p.clamp(min=1e-30)) - lq), torch.zeros_like(p))
    r = (1.0 - p.sum(-1)).clamp(min=0)
    q_tail = (1.0 - torch.exp(lq).sum(-1)).clamp(min=1e-12)
    tail = torch.where(r > 1e-9, r * (torch.log(r.clamp(min=1e-30)) - torch.log(q_tail)), torch.zeros_like(r))
    return terms.sum(-1) + tail


def objective(model, deltas: Deltas, groups: list[dict]) -> tuple[torch.Tensor, list[float]]:
    vocab = CONFIG["vocab_size"]
    total = torch.zeros(())
    group_losses = []
    for g in groups:
        per_seq = []
        weight_sum = 0.0
        for ex in g["examples"]:
            ids = torch.tensor([ex["ids"]])
            n = len(ex["ids"]) - 1
            logits = model(ids).logits[0, :n].float()
            logq = torch.log_softmax(logits, -1)
            tgt = ids[0, 1:]
            ce = -logq.gather(1, tgt[:, None])[:, 0]
            w = torch.tensor(ex.get("weights") or [1.0] * n, dtype=torch.float32)
            weight_sum += float(w.sum())
            teacher = ex.get("teacher")
            kl = torch.zeros(n)
            if teacher is not None and g["kl"] != 0:
                if teacher["kind"] == "topk":
                    k = teacher["k"]
                    sup = torch.tensor(teacher["ids"]).reshape(n, k)
                    prob = torch.tensor(teacher["probs"], dtype=torch.float32).reshape(n, k)
                    kl = coarse_kl(prob, sup, logq)
                else:
                    if teacher["kind"] == "logits":
                        t = torch.from_numpy(random(n * vocab, teacher["seed"], teacher["scale"]).reshape(n, vocab).copy())
                    else:  # the base model
                        with torch.no_grad():
                            deltas.enabled = False
                            t = model(ids).logits[0, :n].float()
                            deltas.enabled = True
                    lp = torch.log_softmax(t, -1)
                    kl = (torch.exp(lp) * (lp - logq)).sum(-1)
            per_seq.append((w * (g["ce"] * ce + g["kl"] * kl)).sum())
        s = torch.stack(per_seq).sum()
        loss = s / len(per_seq) if g["reduction"] == "sequence" else s / weight_sum
        group_losses.append(float(loss.detach()))
        total = total + g["weight"] * loss
    return total, group_losses


def topk_teacher(n: int, k: int, seed: int) -> dict:
    vocab = CONFIG["vocab_size"]
    logits = torch.from_numpy(random(n * vocab, seed, 4.0).reshape(n, vocab).copy())
    probs = torch.softmax(logits, -1)
    pr, sup = torch.topk(probs, k, dim=1)
    return {"kind": "topk", "k": k, "ids": sup.flatten().tolist(), "probs": [float(x) for x in pr.flatten()]}


def ids_of(seed: int, n: int) -> list[int]:
    v = CONFIG["vocab_size"]
    return [int((x + 1.0) * 0.5 * (v - 1)) for x in random(n, seed, 1.0)]


def round_list(t) -> list[float]:
    return [float(f"{x:.9g}") for x in np.asarray(t, dtype=np.float64).flatten()]


def case_lora() -> dict:
    method = {"kind": "lora", "rank": 4, "alpha": 8.0, "targets": ["q_proj", "v_proj", "gate_proj", "up_proj", "down_proj"], "layers": [1, 2]}
    fold = []
    for j, length in enumerate([9, 12, 6]):
        n = length - 1
        ids = ids_of(300 + j, length)
        mass = [float(x) for x in (random(n, 310 + j, 0.5) + np.float32(0.5))]
        mass[0] = 0.0  # the cue: out of the loss
        fold.append({"ids": ids, "weights": mass, "teacher": topk_teacher(n, 4, 320 + j)})
    keep = [{"ids": ids_of(330 + j, 10), "teacher": {"kind": "base"}} for j in range(2)]
    groups = [
        {"examples": fold, "weight": 1.0, "ce": 1.0, "kl": 1.0, "reduction": "sequence"},
        {"examples": keep, "weight": 0.5, "ce": 0.0, "kl": 1.0, "reduction": "sequence"},
    ]
    return {"name": "lora_topk_base", "method": method, "groups": groups,
            "optimizer": {"lr": 1e-2, "beta1": 0.9, "beta2": 0.999, "eps": 1e-8, "weight_decay": 0.0}}


def case_full() -> dict:
    method = {"kind": "full", "targets": ["k_proj", "o_proj", "down_proj"], "layers": [0, 2]}
    ex = []
    for j, length in enumerate([8, 11]):
        n = length - 1
        ex.append({"ids": ids_of(400 + j, length), "teacher": {"kind": "logits", "seed": 410 + j, "scale": 3.0}})
    ex.append({"ids": ids_of(420, 7)})  # no teacher: cross-entropy only
    groups = [{"examples": ex, "weight": 1.0, "ce": 0.7, "kl": 1.3, "reduction": "token"}]
    return {"name": "full_ce_logits", "method": method, "groups": groups,
            "optimizer": {"lr": 3e-3, "beta1": 0.9, "beta2": 0.98, "eps": 1e-6, "weight_decay": 0.01}}


def run_case(case: dict, specs: list[dict]) -> dict:
    model = build_model(specs)
    method = case["method"]
    init = {}
    s = 5000
    for i in method["layers"]:
        for t in method["targets"]:
            name = f"model.layers.{i}.{PROJ[t]}"
            in_f = model.get_submodule(name).weight.shape[1]
            if method["kind"] == "lora":
                init[name] = {"a_seed": s, "a_scale": 1.0 / math.sqrt(in_f), "b_seed": s + 1, "b_scale": 0.2}
            else:
                init[name] = {"d_seed": s, "d_scale": 0.05}
            s += 2
    deltas = Deltas(model, method, init)
    loss, group_losses = objective(model, deltas, case["groups"])
    loss.backward()
    grads = {k: round_list(p.grad) for k, p in deltas.params.items()}
    o = case["optimizer"]
    steps = 10
    lr = 0.5 * o["lr"] * (1 + math.cos(math.pi * 0 / steps))
    opt = torch.optim.AdamW(list(deltas.params.values()), lr=lr, betas=(o["beta1"], o["beta2"]),
                            eps=o["eps"], weight_decay=o["weight_decay"])
    opt.step()
    ratios = deltas.ratios()
    # A bound between the smallest and largest ratio, so that some clamp.
    srt = sorted(ratios.values())
    ratio = 0.5 * (srt[len(srt) // 2] + srt[len(srt) // 2 - 1])
    clamped = deltas.norm_anchor(ratio)
    after = {k: round_list(p.detach()) for k, p in deltas.params.items()}
    return {**case, "init": init, "steps": steps, "norm_ratio": ratio,
            "expected": {"loss": float(loss.detach()), "group_losses": group_losses, "grads": grads,
                         "after_step": after, "clamped": clamped}}


def main() -> None:
    specs = tensor_specs()
    fixture = {
        "config": CONFIG,
        "tensors": specs,
        "torch": torch.__version__,
        "cases": [run_case(case_lora(), specs), run_case(case_full(), specs)],
    }
    OUT.write_text(json.dumps(fixture, separators=(",", ":")) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size} bytes)")
    for c in fixture["cases"]:
        print(c["name"], "loss", c["expected"]["loss"], "clamped", c["expected"]["clamped"])


if __name__ == "__main__":
    main()
