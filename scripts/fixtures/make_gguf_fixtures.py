# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch==2.15.0",
#   "transformers==5.24.1",
#   "numpy>=2.2.6",
#   "sentencepiece>=0.2,<0.3",
#   "protobuf>=4.21,<5",
#   "tqdm>=4.27",
#   "pyyaml>=5.1",
#   "requests>=2.25",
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
"""Convert SmolLM2-135M-Instruct to GGUF with llama.cpp's own converter.

Run with `uv run scripts/fixtures/make_gguf_fixtures.py`, after `make_fixtures.py` has downloaded the checkpoint
into `fixtures/cache/HuggingFaceTB__SmolLM2-135M-Instruct/`. It:

1. fetches llama.cpp's converter (`convert_hf_to_gguf.py`, `conversion/`
   and `gguf-py/`) at the pinned commit below into
   `fixtures/cache/llama.cpp/` (a sparse, blob-filtered checkout);
2. converts the checkpoint to `fixtures/cache/gguf/SmolLM2-135M-Instruct-f16.gguf`
   and `...-q8_0.gguf` (`--outtype f16` and `--outtype q8_0`);
3. converts the tiny Llama 3-style checkpoint of `make_llama3_fixtures.py`
   (rebuilt from its seeds, with SmolLM2's tokenizer) to
   `fixtures/cache/gguf/tiny-llama3-f32.gguf` (`--outtype f32`), where its
   `rope_type: llama3` scaling becomes the `rope_freqs.weight` factors.

`crates/webslm-models/tests/gguf.rs` loads both and compares them with the
safetensors checkpoint: the F16 file must give the logits of the
checkpoint loaded in F16, and the Q8_0 file those of the checkpoint
quantized to Q8_0 by webslm (the same blocks), bit for bit.
`crates/webslm-models/tests/llama3_rope.rs` checks the tiny Llama 3 file
against `transformers` (`fixtures/golden/llama3_rope.json`).
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

# llama.cpp at the 2026-11-26 release (MIT).
LLAMA_CPP_REPO = "https://github.com/ggml-org/llama.cpp"
LLAMA_CPP_COMMIT = "074f1f3f730c1d17f34645d62c1859c74bedbdd8"

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "fixtures" / "cache"
MODEL = CACHE / "HuggingFaceTB__SmolLM2-135M-Instruct"
OUT = CACHE / "gguf"
OUTTYPES = ["f16", "q8_0"]


def run(args: list[str], cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    print("+", " ".join(args), flush=True)
    subprocess.run(args, cwd=cwd, env=env, check=True)


def checkout() -> Path:
    """The converter at the pinned commit, fetched once."""
    repo = CACHE / "llama.cpp"
    marker = repo / ".webslm-commit"
    if marker.is_file() and marker.read_text().strip() == LLAMA_CPP_COMMIT:
        return repo
    repo.mkdir(parents=True, exist_ok=True)
    if not (repo / ".git").is_dir():
        run(["git", "init", "-q"], cwd=repo)
        run(["git", "remote", "add", "origin", LLAMA_CPP_REPO], cwd=repo)
    run(["git", "fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", LLAMA_CPP_COMMIT], cwd=repo)
    run(["git", "sparse-checkout", "set", "--no-cone", "/convert_hf_to_gguf.py", "/conversion/", "/gguf-py/"], cwd=repo)
    run(["git", "checkout", "-q", "FETCH_HEAD"], cwd=repo)
    marker.write_text(LLAMA_CPP_COMMIT + "\n")
    return repo


def main() -> None:
    if not (MODEL / "model.safetensors").is_file():
        sys.exit(f"{MODEL} is missing: run scripts/fixtures/make_fixtures.py first")
    repo = checkout()
    OUT.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    # The converter imports the `gguf` package next to it.
    env["PYTHONPATH"] = str(repo / "gguf-py")
    env.pop("NO_LOCAL_GGUF", None)
    for outtype in OUTTYPES:
        target = OUT / f"SmolLM2-135M-Instruct-{outtype}.gguf"
        if target.is_file():
            print(f"{target} exists, skipped")
            continue
        partial = target.with_suffix(".gguf.part")
        run(
            [sys.executable, str(repo / "convert_hf_to_gguf.py"), str(MODEL),
             "--outtype", outtype, "--outfile", str(partial)],
            env=env,
        )
        partial.rename(target)
        print(f"wrote {target} ({target.stat().st_size} bytes)")
    convert_tiny_llama3(repo, env)


def convert_tiny_llama3(repo: Path, env: dict[str, str]) -> None:
    """The tiny Llama 3-style checkpoint of `make_llama3_fixtures.py`, in F32."""
    target = OUT / "tiny-llama3-f32.gguf"
    if target.is_file():
        print(f"{target} exists, skipped")
        return
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from make_llama3_fixtures import write_checkpoint

    with tempfile.TemporaryDirectory() as tmp:
        checkpoint = Path(tmp) / "tiny-llama3"
        write_checkpoint(checkpoint)
        partial = target.with_suffix(".gguf.part")
        run(
            [sys.executable, str(repo / "convert_hf_to_gguf.py"), str(checkpoint),
             "--outtype", "f32", "--outfile", str(partial)],
            env=env,
        )
        partial.rename(target)
    print(f"wrote {target} ({target.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
