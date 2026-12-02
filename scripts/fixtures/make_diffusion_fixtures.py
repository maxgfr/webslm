# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch==2.15.0",
#   "transformers==5.24.1",
#   "diffusers==0.43.0",
#   "huggingface_hub>=1.0",
#   "numpy",
#   "safetensors",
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
"""Golden outputs of the text-to-image pipelines, from `diffusers`.

Run with `uv run scripts/fixtures/make_diffusion_fixtures.py [--tiny]
[--sdxs] [--download-only]`.

- `--tiny` (the default) writes `fixtures/golden/diffusion_tiny.json`: tiny
  pipelines (a few thousand parameters) whose weights are not stored but
  drawn from a seeded generator that `crates/webslm-models/tests/
  diffusion.rs` reproduces, so the test runs anywhere (CI included) against
  `diffusers` outputs. Cases cover the Euler scheduler with and without
  classifier-free guidance, a UNet with and without a middle block, TAESD
  and the full VAE decoder, an LCM UNet with its guidance embedding, and
  the DEIS multistep scheduler (first to third order).
- `--sdxs` downloads `IDKiro/sdxs-512-dreamshaper` (1.8 GB, f32) into
  `fixtures/cache/` and writes `fixtures/golden/diffusion_sdxs.json`: a
  512x512 image for a fixed prompt and seed, stored downsampled to 128x128,
  and statistics of the intermediate tensors.

Initial latents come from webslm's own generator (`gaussian_noise` in
`crates/webslm-core/src/diffusion.rs`, reimplemented below) and are passed
to the pipeline, so both sides start from the same noise.
"""

import argparse
import base64
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
GOLDEN = ROOT / "fixtures" / "golden"
CACHE = ROOT / "fixtures" / "cache"
MASK = (1 << 64) - 1


def splitmix64(state):
    state = (state + 0x9E3779B97F4A7C15) & MASK
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
    return state, z ^ (z >> 31)


def gaussian_noise(seed, n):
    """webslm's `gaussian_noise`: splitmix64 pairs through Box-Muller."""
    out = []
    state = seed & MASK
    while len(out) < n:
        state, a = splitmix64(state)
        state, b = splitmix64(state)
        u = ((a >> 11) + 1) / float(1 << 53)
        v = (b >> 11) / float(1 << 53)
        r = math.sqrt(-2.0 * math.log(u))
        out.append(r * math.cos(2.0 * math.pi * v))
        out.append(r * math.sin(2.0 * math.pi * v))
    return np.array(out[:n], dtype=np.float32)


def fnv1a64(text):
    h = 0xCBF29CE484222325
    for byte in text.encode():
        h = ((h ^ byte) * 0x100000001B3) & MASK
    return h


def fill(name, shape):
    """The deterministic value of a tiny model's tensor (see the Rust test):
    1-D weights 1 + 0.1 g, 1-D biases (and other vectors) 0.1 g, matrices
    and kernels g / sqrt(fan_in), with g = gaussian_noise(fnv1a64(name))."""
    n = int(np.prod(shape))
    g = gaussian_noise(fnv1a64(name), n)
    if len(shape) == 1:
        values = 1.0 + 0.1 * g if name.endswith(".weight") else 0.1 * g
    else:
        fan_in = int(np.prod(shape[1:]))
        values = g / np.float32(math.sqrt(fan_in))
    return torch.from_numpy(values.astype(np.float32).reshape(shape))


def fill_model(model):
    state = model.state_dict()
    filled = {k: fill(k, list(v.shape)) for k, v in state.items()}
    model.load_state_dict(filled, strict=True)
    return [[k, list(v.shape)] for k, v in sorted(state.items())]


def bytes_to_unicode():
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return [chr(c) for c in cs]


def tiny_tokenizer_files():
    """A CLIP-style vocabulary: the 256 byte characters, the same with
    `</w>`, a few merges, then the two special tokens."""
    chars = bytes_to_unicode()
    vocab = chars + [c + "</w>" for c in chars]
    merges = ["r e", "re d</w>", "c a", "ca t</w>", "o n</w>", "t h", "th e</w>", "s k", "sk y</w>"]
    for m in merges:
        vocab.append(m.replace(" ", ""))
    vocab += ["<|startoftext|>", "<|endoftext|>"]
    return (
        {t: i for i, t in enumerate(vocab)},
        "#version: 0.2\n" + "\n".join(merges) + "\n",
    )


def jsonable(config):
    return json.loads(json.dumps(dict(config), default=list))


def to_channels_last(t):
    """[1, C, H, W] -> list, row-major [H * W, C], 7 significant digits."""
    return [float(f"{v:.7g}") for v in t[0].permute(1, 2, 0).reshape(-1).tolist()]


def run_pipeline(pipe, case, latents):
    """Final latents and the decoded image (`[-1, 1]`) of the pipeline."""
    kwargs = dict(
        prompt=case["prompt"],
        negative_prompt=case.get("negative_prompt") or None,
        height=case["height"],
        width=case["width"],
        num_inference_steps=case["steps"],
        guidance_scale=case["guidance"],
        latents=latents,
        output_type="latent",
    )
    with torch.no_grad():
        final = pipe(**kwargs).images
        vae = pipe.vae
        image = vae.decode(final / vae.config.scaling_factor, return_dict=False)[0]
    return final, image


def lcm_noise_patch(seed):
    """Makes `LCMScheduler.step` draw its noise from webslm's generator: the
    k-th draw (k = 1, 2...) uses seed `seed + 1 + k * 0x9E3779B97F4A7C15`."""
    import diffusers.schedulers.scheduling_lcm as lcm

    state = {"seed": (seed + 1) & MASK}

    def randn(shape, generator=None, device=None, dtype=None, layout=None):
        state["seed"] = (state["seed"] + 0x9E3779B97F4A7C15) & MASK
        n = int(np.prod(shape))
        values = torch.from_numpy(gaussian_noise(state["seed"], n).reshape(shape))
        return values.to(dtype=dtype or torch.float32)

    lcm.randn_tensor = randn


def tiny_cases():
    from diffusers import (
        AutoencoderKL,
        AutoencoderTiny,
        DEISMultistepScheduler,
        EulerDiscreteScheduler,
        LCMScheduler,
        StableDiffusionPipeline,
        UNet2DConditionModel,
    )
    from transformers import CLIPTextConfig, CLIPTextModel, CLIPTokenizer

    vocab, merges = tiny_tokenizer_files()
    tmp = Path(tempfile.mkdtemp())
    (tmp / "vocab.json").write_text(json.dumps(vocab))
    (tmp / "merges.txt").write_text(merges)
    special = {
        "bos_token": "<|startoftext|>",
        "eos_token": "<|endoftext|>",
        "unk_token": "<|endoftext|>",
        "pad_token": "<|endoftext|>",
    }
    tokenizer = CLIPTokenizer(
        str(tmp / "vocab.json"), str(tmp / "merges.txt"), model_max_length=77, **special
    )

    def text_encoder():
        config = CLIPTextConfig(
            vocab_size=len(vocab),
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            max_position_embeddings=77,
            hidden_act="quick_gelu",
            bos_token_id=vocab["<|startoftext|>"],
            eos_token_id=vocab["<|endoftext|>"],
            pad_token_id=vocab["<|endoftext|>"],
        )
        return CLIPTextModel(config).eval()

    def unet(mid, cond_dim=None, attention_head_dim=2):
        return UNet2DConditionModel(
            sample_size=8,
            in_channels=4,
            out_channels=4,
            down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"),
            up_block_types=("CrossAttnUpBlock2D", "UpBlock2D"),
            mid_block_type="UNetMidBlock2DCrossAttn" if mid else None,
            block_out_channels=(8, 16),
            layers_per_block=1,
            cross_attention_dim=16,
            attention_head_dim=attention_head_dim,
            norm_num_groups=4,
            time_cond_proj_dim=cond_dim,
        ).eval()

    def tiny_vae():
        vae = AutoencoderTiny(
            in_channels=3,
            out_channels=3,
            encoder_block_out_channels=(8, 8),
            decoder_block_out_channels=(8, 8),
            num_encoder_blocks=(1, 1),
            num_decoder_blocks=(1, 1),
            latent_channels=4,
            upsampling_scaling_factor=2,
            act_fn="relu",
            scaling_factor=1.0,
        ).eval()
        # Pipelines size latents from `block_out_channels`, which TAESD
        # checkpoints (SDXS, madebyollin/taesd) carry in their config.
        vae.register_to_config(block_out_channels=(8, 8))
        return vae

    def kl_vae():
        return AutoencoderKL(
            in_channels=3,
            out_channels=3,
            down_block_types=("DownEncoderBlock2D", "DownEncoderBlock2D"),
            up_block_types=("UpDecoderBlock2D", "UpDecoderBlock2D"),
            block_out_channels=(8, 16),
            layers_per_block=1,
            latent_channels=4,
            norm_num_groups=4,
            sample_size=16,
        ).eval()

    euler = dict(
        beta_start=0.00085,
        beta_end=0.012,
        beta_schedule="scaled_linear",
        prediction_type="epsilon",
    )
    cases = [
        # SDXS-like: no middle block, one step, no guidance, TAESD.
        dict(name="one_step_tiny_decoder", mid=False, vae="tiny", steps=1, guidance=0.0,
             scheduler=dict(euler, timestep_spacing="trailing"),
             prompt="a red cat on the sky", negative_prompt="", seed=7),
        # Classifier-free guidance over two steps, middle block, full VAE.
        dict(name="guided_kl_decoder", mid=True, vae="kl", steps=2, guidance=3.5,
             scheduler=dict(euler, timestep_spacing="leading", steps_offset=1),
             prompt="the sky", negative_prompt="red", seed=11),
        # v-prediction, linspace spacing, three steps.
        dict(name="v_prediction", mid=True, vae="tiny", steps=3, guidance=0.0,
             scheduler=dict(euler, timestep_spacing="linspace", prediction_type="v_prediction"),
             prompt="cat", negative_prompt="", seed=3),
        # LCM: guidance embedding, two steps with fresh noise in between.
        dict(name="lcm", mid=False, vae="tiny", steps=2, guidance=4.0, lcm=True,
             scheduler=dict(beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear",
                            original_inference_steps=50, timestep_scaling=10.0,
                            set_alpha_to_one=True),
             prompt="a cat", negative_prompt="", seed=5),
        # DEIS as SDXS ships it: `model_index.json` names DEIS while the
        # scheduler config says Euler; one step, trailing spacing.
        dict(name="deis_one_step", mid=False, vae="tiny", steps=1, guidance=0.0, deis=True,
             config_class="EulerDiscreteScheduler",
             scheduler=dict(euler, timestep_spacing="trailing", steps_offset=1),
             prompt="a red fox", negative_prompt="", seed=13),
        # Third-order DEIS with guidance: orders 1, 2, 3, 3.
        dict(name="deis_third_order", mid=True, vae="tiny", steps=4, guidance=2.0, deis=True,
             scheduler=dict(euler, timestep_spacing="linspace", solver_order=3,
                            lower_order_final=False),
             prompt="a sky", negative_prompt="cat", seed=17),
    ]
    out = []
    for case in cases:
        torch.manual_seed(0)
        te = text_encoder()
        un = unet(case["mid"], cond_dim=8 if case.get("lcm") else None)
        vae = tiny_vae() if case["vae"] == "tiny" else kl_vae()
        tensors = {
            "text_encoder": fill_model(te),
            "unet": fill_model(un),
            "vae": fill_model(vae),
        }
        if case.get("lcm"):
            scheduler = LCMScheduler(**case["scheduler"])
            lcm_noise_patch(case["seed"])
        elif case.get("deis"):
            scheduler = DEISMultistepScheduler(**case["scheduler"])
        else:
            scheduler = EulerDiscreteScheduler(**case["scheduler"])
        pipe = StableDiffusionPipeline(
            vae=vae,
            text_encoder=te,
            tokenizer=tokenizer,
            unet=un,
            scheduler=scheduler,
            safety_checker=None,
            feature_extractor=None,
            requires_safety_checker=False,
        )
        case.update(width=16, height=16)
        latents = torch.from_numpy(gaussian_noise(case["seed"], 4 * 8 * 8).reshape(1, 4, 8, 8))
        final, image = run_pipeline(pipe, case, latents)
        ids = tokenizer(
            case["prompt"], padding="max_length", max_length=77, truncation=True
        ).input_ids
        files = {
            "model_index.json": {
                "_class_name": "StableDiffusionPipeline",
                "text_encoder": ["transformers", "CLIPTextModel"],
                "tokenizer": ["transformers", "CLIPTokenizer"],
                "unet": ["diffusers", "UNet2DConditionModel"],
                "vae": ["diffusers", type(vae).__name__],
                "scheduler": ["diffusers", type(scheduler).__name__],
            },
            "scheduler/scheduler_config.json": jsonable(scheduler.config)
            | {"_class_name": case.get("config_class", type(scheduler).__name__)},
            "text_encoder/config.json": te.config.to_dict(),
            "unet/config.json": jsonable(un.config) | {"_class_name": "UNet2DConditionModel"},
            "vae/config.json": jsonable(vae.config) | {"_class_name": type(vae).__name__},
        }
        out.append(
            {
                "name": case["name"],
                "prompt": case["prompt"],
                "negative_prompt": case["negative_prompt"],
                "seed": case["seed"],
                "steps": case["steps"],
                "guidance": case["guidance"],
                "width": case["width"],
                "height": case["height"],
                "files": files,
                "tensors": tensors,
                "input_ids": ids,
                "latents": to_channels_last(final),
                "image": to_channels_last(image),
            }
        )
        print(f"{case['name']}: latents {final.abs().max():.3f}, image {image.mean():.4f}")
    shared = {
        "tokenizer/vocab.json": vocab,
        "tokenizer/merges.txt": merges,
        "tokenizer/special_tokens_map.json": special,
    }
    return shared, out


def downsample(rgb, factor):
    """Area downsampling of an `[H, W, 3]` uint8 image, means rounded."""
    h, w, _ = rgb.shape
    blocks = rgb.astype(np.float64).reshape(h // factor, factor, w // factor, factor, 3)
    return np.round(blocks.mean(axis=(1, 3))).astype(np.uint8)


def stats(t):
    t = t.double()
    return {"mean": t.mean().item(), "std": t.std().item(), "abs_max": t.abs().max().item()}


def sdxs(download_only):
    from huggingface_hub import snapshot_download

    repo = "IDKiro/sdxs-512-dreamshaper"
    local = CACHE / repo.replace("/", "__")
    files = [
        "model_index.json",
        "scheduler/scheduler_config.json",
        "tokenizer/vocab.json",
        "tokenizer/merges.txt",
        "tokenizer/special_tokens_map.json",
        "tokenizer/tokenizer_config.json",
        "text_encoder/config.json",
        "text_encoder/model.safetensors",
        "unet/config.json",
        "unet/diffusion_pytorch_model.safetensors",
        "vae/config.json",
        "vae/diffusion_pytorch_model.safetensors",
    ]
    if not all((local / f).exists() for f in files):
        snapshot_download(repo, local_dir=local, allow_patterns=files)
    if download_only:
        return
    from diffusers import StableDiffusionPipeline

    pipe = StableDiffusionPipeline.from_pretrained(
        local,
        torch_dtype=torch.float32,
        safety_checker=None,
        feature_extractor=None,
        requires_safety_checker=False,
    )
    case = dict(
        prompt="a photograph of a red fox sitting in a snowy forest",
        negative_prompt="",
        seed=42,
        steps=1,
        guidance=0.0,
        width=512,
        height=512,
    )
    latents = torch.from_numpy(gaussian_noise(case["seed"], 4 * 64 * 64).reshape(1, 4, 64, 64))
    captured = {}
    with torch.no_grad():
        ids = pipe.tokenizer(
            case["prompt"], padding="max_length", max_length=77, truncation=True,
            return_tensors="pt",
        ).input_ids
        context = pipe.text_encoder(ids)[0]
        captured["context"] = stats(context) | {"first": context[0, 1, :8].tolist()}
    final, image = run_pipeline(pipe, case, latents)
    rgb = ((image[0].permute(1, 2, 0).numpy() / 2 + 0.5).clip(0, 1) * 255).round().astype(np.uint8)
    small = downsample(rgb, 4)
    out = case | {
        "repo": repo,
        "input_ids": ids[0].tolist(),
        "context": captured["context"],
        "latents": stats(final) | {"first": to_channels_last(final)[:16]},
        "image_128": base64.b64encode(small.tobytes()).decode(),
    }
    path = GOLDEN / "diffusion_sdxs.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {path.relative_to(ROOT)}: latents {out['latents']}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--sdxs", action="store_true")
    parser.add_argument("--download-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.tiny or not args.sdxs:
        path = GOLDEN / "diffusion_tiny.json"
        shared, cases = tiny_cases()
        body = {"shared_files": shared, "cases": cases}
        path.write_text(json.dumps(body, separators=(",", ":")) + "\n")
        print(f"wrote {path.relative_to(ROOT)} ({path.stat().st_size} bytes)")
    if args.sdxs:
        sdxs(args.download_only)


if __name__ == "__main__":
    sys.exit(main())
