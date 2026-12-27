# webslm

Run small language and vision-language models (and small [embedding](#embeddings), [speech recognition](#speech-recognition) and [text-to-image](#image-generation) models) in the browser, straight from their original Hugging Face checkpoints, on WebGPU or the CPU (Rust compiled to WebAssembly).

```sh
npm install webslm
```

```ts
import { ask } from "webslm";

console.log(await ask("Write a haiku about the sea"));
```

This runs as is in a browser bundle, a plain Node 20+ script, Bun or Deno (in Node and Bun on the [native engine](#node-on-a-server-or-the-native-server), downloaded once from the release and checked: native SIMD kernels, Metal, Vulkan or DX12) (guides for [Next.js, Vite, webpack, Node servers, Bun, Deno and CDNs](#frameworks-bundlers-and-runtimes)). The first call downloads the default model (LFM2.5 350M, about 710 MB) into a local cache (OPFS in browsers, the [command-line tool's cache directory](#cache-and-hugging-face-tokens) in Node); later runs load it offline. Pick another model with `ask(prompt, { model: "Qwen/Qwen3-0.6B" })`.

No conversion step, no custom format: webslm reads `config.json`, `tokenizer.json` and `*.safetensors` from the Hub, streaming weights with HTTP Range requests. It also reads GGUF files and Q8_0 checkpoints as they are (see [GGUF and pre-quantized checkpoints](#gguf-and-pre-quantized-checkpoints)).

**Status: early development.** The engine runs SmolLM2, Qwen2/Qwen3, Qwen3.5, LFM2.5 and LFM3 on WebGPU (in the browser, and natively on Metal, Vulkan or DX12) and on the CPU, natively (multithreaded) and in the browser through WebAssembly, matching the `transformers` reference on both backends (golden tests). Beyond text, it runs vision-language models on images and video (SmolVLM / SmolVLM2, LFM2-VL / LFM2.5-VL, Qwen3.5), text encoders for embeddings (BERT / MiniLM, ModernBERT, model2vec), Whisper for speech recognition and small text-to-image pipelines (SDXS and other Stable Diffusion style UNets, Sana-Sprint), and [trains](#on-device-training) LoRA adapters or dense deltas on the device. The `webslm` and `webslm-react` npm packages wrap it in a worker with an offline cache; the `webslm` command-line tool searches, downloads and runs models and serves them over an OpenAI-compatible API. The CPU kernels use NEON, AVX2 and WebAssembly SIMD (relaxed SIMD and Web Worker threads where the browser allows). Demo: <https://webslm.maxgfr.fr/>.

## Command-line tool

`webslm` downloads models from Hugging Face by repository id, caches them, and runs them on the GPU (Metal, Vulkan or DX12) or the CPU (see [devices](#devices-and-gpu-memory)). It is a single binary: no Python, no OpenSSL; the GPU is optional and found at run time (the static Linux builds and the default Docker image run on the CPU; the `-vulkan` image adds the Vulkan loader and Mesa's drivers).

### Install

```sh
# Homebrew (macOS and Linux)
brew install maxgfr/tap/webslm

# Prebuilt binaries: aarch64/x86_64 macOS, Linux gnu and static musl, with SHA256SUMS
# https://github.com/maxgfr/webslm/releases
curl -fLo webslm https://github.com/maxgfr/webslm/releases/latest/download/webslm-x86_64-unknown-linux-musl
chmod +x webslm

# Docker (linux/amd64 and linux/arm64), serving the models listed in WEBSLM_MODELS
docker run --rm -p 8080:8080 -v webslm-cache:/cache \
  -e WEBSLM_MODELS=HuggingFaceTB/SmolLM2-360M-Instruct ghcr.io/maxgfr/webslm

# Docker with the GPU (Vulkan): NVIDIA through the NVIDIA Container Toolkit...
docker run --rm --gpus all -p 8080:8080 -v webslm-cache:/cache \
  -e WEBSLM_MODELS=Qwen/Qwen3-0.6B ghcr.io/maxgfr/webslm:vulkan
# ... AMD and Intel through Mesa (RADV, ANV) and the render node
docker run --rm --device /dev/dri --group-add "$(stat -c %g /dev/dri/renderD128)" -p 8080:8080 \
  -v webslm-cache:/cache -e WEBSLM_MODELS=Qwen/Qwen3-0.6B ghcr.io/maxgfr/webslm:vulkan

# From source (Rust toolchain from rust-toolchain.toml)
cargo install --locked --path crates/webslm-cli
```

### Usage

```sh
webslm search qwen                     # compatible models: parameters, size, estimated RAM in q8/q4
webslm search llama --max-params 1B --all   # --all also lists unsupported repos, with the reason
webslm info Qwen/Qwen3-0.6B            # config summary, size, supported or why not (no weights downloaded), devices
webslm info                            # the CPU (kernels, threads) and the GPU (adapter, memory budget)
webslm fit Qwen/Qwen3-0.6B --context 8192   # memory per format on the CPU and the GPU, tok/s ceiling, what auto picks
webslm pull Qwen/Qwen3-0.6B            # download into the cache (resumable, verified)
webslm pull Qwen/Qwen3-0.6B --quant q4 # ... and convert the weights once, so the first run does not (or --quant auto)
webslm pull HuggingFaceTB/SmolLM2-360M-Instruct@main
webslm ls                              # cached models
webslm rm Qwen/Qwen3-0.6B

webslm run Qwen/Qwen3-0.6B "Explain RoPE in two sentences." --no-think
webslm run HuggingFaceTB/SmolLM2-360M-Instruct "Write a haiku about the sea." \
  --system "You are a poet." --max-tokens 64 --temperature 0.7 --seed 1 --quant q4
webslm chat LiquidAI/LFM2.5-350M       # interactive; /reset clears the history, /exit quits
webslm run HuggingFaceTB/SmolVLM2-256M-Video-Instruct "What is in this picture?" --image photo.jpg
webslm run Qwen/Qwen3.5-0.8B "What happens in this clip?" --video clip.mp4 --video-fps 1 --max-frames 16
webslm run ./my-checkpoint "Hello"     # a local directory works anywhere a repo id does
webslm run ./model-Q8_0.gguf "Hello"   # so does a GGUF file
webslm run bartowski/SmolLM2-135M-Instruct-GGUF "Hi"   # a GGUF repository: its Q8_0 file
webslm run org/name/model-Q4_K_M.gguf "Hi"             # or the file named (also --file)
webslm export HuggingFaceTB/SmolLM2-135M-Instruct --quant q8 -o smollm2-q8/   # Q8_0 checkpoint
webslm run HuggingFaceTB/SmolLM2-135M-Instruct "Hi" --adapter user/my-lora --adapter-scale 0.8
webslm run Qwen/Qwen3-0.6B "Hi" --device cpu   # auto (default), gpu or cpu
webslm run HuggingFaceTB/SmolLM2-360M-Instruct "Fix the typo in: ..." --speculative auto   # see speculative decoding
webslm bench Qwen/Qwen3-0.6B --quant q4 --threads 4   # prefill / decode tokens/s, one JSON line
webslm embed sentence-transformers/all-MiniLM-L6-v2 "A cat sleeps." "A kitten naps."   # embeddings, as JSON
webslm image IDKiro/sdxs-512-dreamshaper "a red fox in the snow" -o fox.png --seed 7   # text to image, see below
webslm transcribe openai/whisper-tiny speech.wav   # speech to text (Whisper)
webslm train HuggingFaceTB/SmolLM2-135M-Instruct --data notes.jsonl --lora 8 --out my-lora/   # see on-device training
```

`run` streams the answer to stdout and prints the memory estimate, the device, load time, prefill and decode speeds to stderr. Models are pulled on first use, then loaded from the cache without any network access. Sampling defaults are those the model card recommends for the models webslm lists (see [multi-turn chat](#multi-turn-chat)), else the checkpoint's `generation_config.json` (greedy when it does not ask for sampling); `--temperature`, `--top-k`, `--top-p`, `--min-p`, `--repetition-penalty` and `--seed` override them, and `--temperature 0` decodes greedily without the recommended settings. `webslm serve` applies the same defaults to requests that set no sampling. `--quant` picks the weight format the BF16 checkpoint is converted to at load time: `auto` (default: `q8`, or `q4` when `q8` does not fit in memory, see [`webslm fit`](#will-it-fit-webslm-fit)), `q8`, `q4` (4-bit blocks of 16 values; `q4_0`, `q4_1` and `q4_k` select ggml's formats), `f32`, `f16` or `bf16` (`bench` defaults to `q8`). `--activations f32` keeps activations in f32 against quantized weights (see [f32 activations](#cpu-backend); `run`, `chat`, `serve` and `bench`). Supported architectures (`model_type`): `llama`, `mistral`, `qwen2`, `qwen3`, `qwen3_5` (and `qwen3_5_text`), `lfm2`, `lfm3`, and the vision-language `idefics3` / `smolvlm` and `lfm2_vl`. `--no-think` turns off the thinking phase of the reasoning models (Qwen3 and LFM3 think by default, Qwen3.5 only when asked: `--template-arg enable_thinking=true`). Vision-language models (`idefics3` / `smolvlm`, `lfm2_vl`, and Qwen3.5's own vision encoder) take `--image FILE` (PNG, JPEG, WebP or GIF; repeatable) and `--video FILE` (sampled with `ffmpeg`, which must be installed, at `--video-fps` frames per second, default 2, and at most `--max-frames`, default 32); in `webslm chat`, `/image FILE` and `/video FILE` attach to the next message. See [images and video](#images-and-video).

### Devices and GPU memory

`--device` (on `run`, `chat`, `serve` and `bench`, or `WEBSLM_DEVICE`) picks where a model runs (the npm package's native engine in Node follows the same rules for `device: "auto" | "gpu" | "cpu"`):

- `auto` (the default; `bench` defaults to `cpu`): the GPU for models above 100M parameters when a hardware adapter exists (software rasterizers such as llvmpipe are skipped), the CPU otherwise, and the CPU again when the memory estimate does not fit the GPU (decided before uploading anything, see [`webslm fit`](#will-it-fit-webslm-fit)) or the device fails while loading. The line `loaded ... on gpu (Apple M5, Metal)` or `on cpu (avx2, 4 threads)` says which, and the reason when `auto` chose the CPU.
- `gpu`: the GPU, or an error (no adapter, model too large).
- `cpu`: the CPU backend.

Before loading, webslm estimates the memory a model needs from `config.json` and the safetensors headers (weights in their load format, the KV cache of one sequence at the context length, activations of a prefill batch) and prints it with the peak while loading. On the GPU the estimate is checked against the device first: its largest buffer (`maxBufferSize`, `maxStorageBufferBindingSize`) and its memory budget, which is Metal's `recommendedMaxWorkingSetSize` on Apple GPUs, three quarters of physical memory for other integrated GPUs, and for discrete Vulkan or DX12 GPUs (wgpu does not report video memory) the VRAM the driver reports (`nvidia-smi`, sysfs, the Windows registry, read by [sift](https://github.com/maxgfr/sift)), unknown when it reports none. `WEBSLM_GPU_MEMORY_BUDGET` (e.g. `6G`) sets the budget by hand. Every GPU allocation, upload and submission also runs inside WebGPU error scopes, with the device's uncaptured-error handler and lost callback installed, so an allocation the device refuses fails the load or the request (`the GPU ran out of memory`, `the GPU device was lost`) instead of computing with zeros.

### Will it fit? `webslm fit`

```sh
webslm fit LiquidAI/LFM3-1.7B --context 32768
webslm fit ./my-checkpoint --json --no-measure
```

`fit` reads `config.json` and the safetensors headers (by HTTP range requests for a model that is not in the cache: no weights are downloaded) and prints, for `f32`, `f16`, `q8` and `q4`, the memory of the weights, the KV cache at the context length (default 4096) and the activations, whether it fits the CPU and the GPU, and a ceiling on decode speed from the measured memory bandwidth (decoding reads every weight once per token). The KV cache is sized layer by layer: full-attention layers grow with the context, sliding-window layers keep a ring of `2 × window - 1` positions, convolution (LFM2, LFM3) and Gated DeltaNet (Qwen3.5) layers a fixed state. A model fits below 80% of the usable memory and is tight up to 100%. The CPU may use the RAM less a reserve for the OS (a quarter, between 1 and 4 GiB), and no more than what the OS reports available (cgroup limits included); the GPU its budget (see above). The last line is what `--quant auto --device auto` (the defaults of `run`, `chat` and `serve`) load: `q8` unless it does not fit, then `q4`, trying the GPU then the CPU for each format before the next, with the longest context that fits. `--json` prints the same as one document. The machine is measured with [sift](https://github.com/maxgfr/sift)'s `sift-core` (memory, accelerator memory, read bandwidth: `--no-measure` skips the one-second bandwidth probe).

### KV cache memory

```sh
webslm chat Qwen/Qwen3-0.6B --ctx 32768 --kv-cache int8     # keys and values in 8 bits
webslm chat Qwen/Qwen3-0.6B --ctx 32768 --kv-cache int4     # in 4 bits
webslm run HuggingFaceTB/SmolLM2-360M-Instruct "..." --kv-budget 1024   # at most 1024 positions per layer
webslm fit Qwen/Qwen3-0.6B --context 32768 --kv-cache int8
```

The KV cache of the full-attention layers grows with every position, and for long contexts it outweighs a small model: Qwen3-0.6B holds 896 MiB of keys and values in f32 at 4096 positions, 7 GiB at 32768. Two opt-in settings shrink it (`run`, `chat`, `serve`, `bench` and `fit`; `kvCache`, `kvResidual` and `kvBudget` in the npm package and the Node addon; `LoadOptions::kv_cache` and `LoadOptions::kv_eviction` in Rust). Sliding-window rings, convolution histories and recurrent states keep their own small, fixed sizes.

- **`--kv-cache int8`** stores keys and values in 8 bits, in [KIVI](https://arxiv.org/abs/2402.02750)'s layout: keys quantized per channel over groups of 32 positions (their outlier channels keep their own scale), values per position and head, each with an f32 minimum and step, and the most recent `--kv-residual` positions (default 128) kept in f32, where attention looks most. A group is quantized once 128 newer positions follow it. Attention reads the 8-bit codes directly (on WebGPU) or a group at a time (on the CPU), so nothing is ever stored dequantized. About 3 times less memory at 4096 positions, 3.4 times for long contexts:

  | KV cache at | 1024 | 4096 | 8192 | 32768 positions |
  |---|---|---|---|---|
  | SmolLM2-135M, f32 | 45 MiB | 180 MiB | 360 MiB | 1440 MiB |
  | SmolLM2-135M, int8 | 18.7 MiB | 58.8 MiB | 112 MiB | 433 MiB |
  | Qwen3-0.6B, f32 | 224 MiB | 896 MiB | 1792 MiB | 7168 MiB |
  | Qwen3-0.6B, int8 | 91.7 MiB | 286 MiB | 545 MiB | 2099 MiB |

  On SmolLM2-135M's golden cases (33 to 67 prompt tokens, then 32 greedy tokens), the greedy tokens stay those of the f32 cache in every case on the CPU and on WebGPU, even with `--kv-residual 0` (every group quantized as soon as it fills), where the prompt logits move by at most 0.40 on the CPU and 0.44 on WebGPU (the default residual quantizes nothing in sequences that short: same logits bit for bit). Golden test `smollm2_int8_kv_cache`. It costs speed, more on the CPU's prefill: SmolLM2-135M in Q8_0 with a 2048-token prompt on an Apple M5 decodes at 196 tokens/s instead of 264 on the CPU and 119 instead of 167 on Metal, and prefills at 733 tokens/s instead of 1251 on the CPU and 693 instead of 910 on Metal (`webslm bench --prompt-tokens 2048 --kv-cache int8`): a setting for contexts that would not fit otherwise.

- **`--kv-cache int4`** stores them in 4 bits, with the groups and the f32 residual of int8. Keys are quantized per channel over each group of 32 positions, as in KIVI: a channel's offset and an outlier channel's range cost the other channels nothing, which is all that smoothing keys by their mean ([SageAttention](https://arxiv.org/abs/2410.02367)) would buy, so they are not smoothed. Values are rotated per head by a randomized Walsh–Hadamard transform (signs, then butterflies, as in [QuaRot](https://arxiv.org/abs/2404.00456) and [TurboQuant](https://arxiv.org/abs/2504.19874)), which spreads their outlier channels over the whole head, then quantized per position in groups of up to 64 channels. Every group has an f16 minimum and step. Attention never rotates a value back: it sums the weighted rotated values and rotates the sum back once per query and head. About 5.5 times less memory than f32 at 4096 positions, 6.5 times for long contexts:

  | KV cache at | 1024 | 4096 | 8192 | 32768 positions |
  |---|---|---|---|---|
  | SmolLM2-135M, int4 | 12.9 MiB | 32.9 MiB | 59.6 MiB | 220 MiB |
  | Qwen3-0.6B, int4 | 64.1 MiB | 164 MiB | 297 MiB | 1095 MiB |

  Accuracy against an f32 cache, measured with `examples/kv_study.rs` (Q8_0 weights, Pride and Prejudice: the first `L - 64` tokens prefilled, then 64 decode steps fed the text's tokens; Metal, Apple M5). KL is the mean KL divergence from the f32 cache's next-token distribution; top-1 how often the most likely token is the same:

  | Model | Context | int8 KL | int8 top-1 | int4 KL | int4 top-1 | Perplexity f32 → int4 |
  |---|---|---|---|---|---|---|
  | SmolLM2-360M | 512 | 0.00001 | 100% | 0.0025 | 100% | 9.95 → 10.16 |
  | SmolLM2-360M | 2048 | 0.00001 | 100% | 0.0016 | 98.4% | 7.28 → 7.32 |
  | SmolLM2-360M | 8192 | 0.00001 | 100% | 0.0016 | 96.9% | 22.58 → 22.51 |
  | Qwen3-0.6B | 512 | 0.00003 | 98.4% | 0.0058 | 95.3% | 19.11 → 19.42 |
  | Qwen3-0.6B | 2048 | 0.00002 | 100% | 0.0035 | 96.9% | 19.15 → 19.05 |
  | Qwen3-0.6B | 8192 | 0.00002 | 100% | 0.0025 | 98.4% | 31.04 → 30.87 |
  | LFM2.5-350M | 512 | 0.00006 | 100% | 0.0613 | 89.1% | |
  | LFM2.5-350M | 2048 | 0.00003 | 100% | 0.0079 | 93.8% | |
  | LFM2.5-350M | 8192 | 0.00002 | 96.9% | 0.0060 | 95.3% | |
  | Qwen3.5-0.8B | 512 | 0.00002 | 100% | 0.0006 | 96.9% | 16.73 → 16.68 |
  | Qwen3.5-0.8B | 2048 | 0.00006 | 98.4% | 0.0008 | 96.9% | 24.44 → 24.53 |
  | Qwen3.5-0.8B | 8192 | 0.00001 | 100% | 0.0006 | 100% | 15.80 → 15.88 |

  int4 costs one to two orders of magnitude more KL than int8 and keeps the most likely token about 96% of the time; perplexity moves by less than 3%. LFM2.5-350M is the most sensitive (its perplexity on this raw text is in the thousands with every cache type, so it is left out). A passphrase hidden at 10%, 50% and 90% of a 2048- and an 8192-token text is retrieved with int4 by all four models (`kv_study --needle`). On SmolLM2-135M's golden cases, the default residual quantizes nothing (same logits bit for bit); with `--kv-residual 32` the greedy tokens stay those of the f32 cache and the prompt logits move by at most 4.6 on the CPU and 4.9 on WebGPU; with `--kv-residual 0` two of the three cases change after 3 and 6 tokens (golden test `smollm2_int4_kv_cache`): keep the f32 residual. Decode speed (tokens/s, 64 teacher-forced steps; Metal at 8192 positions, CPU at 2048) sits between f32 and int8, since int4 reads half the bytes of int8:

  | Model | Metal f32 | Metal int8 | Metal int4 | CPU f32 | CPU int8 | CPU int4 |
  |---|---|---|---|---|---|---|
  | SmolLM2-360M | 39.2 | 29.9 | 36.6 | 114.9 | 74.9 | 88.5 |
  | Qwen3-0.6B | 27.5 | 16.4 | 23.9 | 59.7 | 37.5 | 51.7 |
  | LFM2.5-350M | 117.3 | 93.3 | 105.7 | 93.2 | 65.0 | 90.4 |
  | Qwen3.5-0.8B | 57.2 | 44.8 | 48.8 | 76.7 | 67.8 | 77.0 |

- **`--kv-budget N`** (at least 16) caps every full-attention cache at `N` positions: once full, a cache drops an eighth of the budget at once and fills up again. It keeps the first 4 positions ([attention sinks](https://arxiv.org/abs/2309.17453)), the most recent quarter of the budget, and fills the rest with the keys [KeyDiff](https://arxiv.org/abs/2504.15364) ranks highest: keys whose direction is furthest from their head's mean key, since the ones closest to it add least that the others do not already give. The score needs no query and no attention matrix, so it runs with the fused attention kernels on every backend; it is computed per KV head, and ties keep the earlier position, so eviction is deterministic. Kept keys stay rotated at their original positions and new ones keep counting, so generation goes on past the budget in bounded memory (`--ctx` still bounds the sequence). Eviction trades quality for memory: positions dropped are gone for every later token, so a question about a detail in the middle of a long prompt may lose it. Rewinding a session (a regenerated answer, a shared prefix) works after the last eviction; rewinding before it starts the session again. On SmolLM2-135M's golden cases, a budget of 128 changes nothing; with 64, the two cases that exceed it by a few positions keep all 32 greedy tokens of the full cache and the 99-position one changes after 2; with 32, after 2 to 20 tokens (golden test `smollm2_kv_eviction`).

Both combine. On WebGPU, KV caches are split into pages below the device's largest buffer (`maxBufferSize`, `maxStorageBufferBindingSize`), so a long context never needs a buffer the device cannot bind; attention runs page by page and merges the pages like the splits of one buffer. `run` and `chat` print the memory of the loaded model (`memory: weights 270 MB, KV cache 61.6 MB (int8 (128 positions in f32)) for 4096 tokens, scratch ...; device budget ..., largest buffer ...`), `serve` prints it per model and lists each model's `kv_cache` (`type`, `residual`, `budget`) in `/v1/models`, and `ModelInfo.memory` gives the same numbers in the npm package (`weights`, `kvCache`, `kvPerToken`, `kvCacheType`, `kvResidual`, `kvBudget`, `scratch`, `total`, `contextLength`, `deviceBudget`, `maxBuffer`).

### Prefix KV cache

```sh
webslm run HuggingFaceTB/SmolLM2-360M-Instruct --system "$(cat manual.txt)" "..." --prefix-cache   # on disk: the next run loads the system prompt
webslm serve Qwen/Qwen3-0.6B                                        # in memory (256M), shared by every request (the default for serve)
webslm serve Qwen/Qwen3-0.6B --prefix-cache disk --prefix-cache-size 2G --prefix-cache-disk-size 20G
webslm rm --prefix-cache                                            # removes every stored prefix
```

A session already reuses the KV cache of its previous turn (see [multi-turn chat](#multi-turn-chat)). The prefix cache keeps that work across sessions, requests and processes: at block boundaries of a prompt (multiples of 64 tokens, from 128 on), at the end of the system prompt, at the end of the history before the last message and at the end of the prompt, the engine stores the state of the model: the keys and values of every attention layer (as stored: codes and scales with `--kv-cache int8` or `int4`, only the window of a sliding-window layer), the convolution states of LFM2 and LFM2.5 and the recurrent states of Qwen3.5's Gated DeltaNet layers. A later prompt that starts with the same tokens loads the longest stored prefix and only prefills the rest; a long system prompt or a document shared by many questions is computed once. On SmolLM2-135M (Q8_0, CPU, 432-token prompt), the first token comes 4 to 5 times sooner from a stored prefix of 384 tokens; on LFM2.5-350M (453 tokens, 448 loaded), about 18 times sooner. Storing costs one copy of the state per boundary (SmolLM2-135M: 46 KB per token in f32, 25 KB with `--kv-cache int8`).

- **Exact.** Entries are keyed by a SHA-256 of a fingerprint and of the tokens. The fingerprint names everything that changes the values: the architecture and its shapes, the checkpoint (repository and commit, or the path, size and modification time of its files, and their SHA-256 when known), the weight format and activations, the KV cache type and residual, the context length, the backend and device, and deterministic kernels. An entry holds a versioned header, the fingerprint, its tokens and a CRC-32: one of another version or model, or that fails its check, is dropped and computed again. With an f32 KV cache, a hit generates the same tokens with the same log-probabilities, bit for bit, as a run without the cache (tests on SmolLM2-135M and LFM2.5-350M, and on tiny llama, LFM2, LFM3 and Qwen3.5 checkpoints; the GPU backend exports and loads its caches bit for bit too). With `--kv-cache int8` or `int4`, a prefill that stops at a block boundary quantizes its groups at other points than one that runs through, so the first run that stores a prefix may differ in the last bits from a run without the cache, as prefilling in pieces does; every later hit gives exactly what that run gave.
- **Where.** `--prefix-cache` alone (or `disk`) stores entries in `<cache>/prefix-kv/` (`--prefix-cache-dir`, `$WEBSLM_PREFIX_CACHE_DIR`), at most `--prefix-cache-disk-size` (default 4G), the least recently used removed first; several processes can share it. `memory` keeps them in the process, at most `--prefix-cache-size` (default 256M, `$WEBSLM_PREFIX_CACHE_SIZE`), which counts toward the memory of the process next to the model. `serve` keeps one in-memory cache shared by the requests to each model (in front of the directory with `disk`); `run` and `chat` default to `off`, `serve` to `memory`; `--prefix-cache off` or `WEBSLM_PREFIX_CACHE=off` turns it off.
- **Not stored**: prompts with images, video or audio, models loaded with `--kv-budget` (eviction), models with an adapter applied, and prompts shorter than 128 tokens. The npm package and the Node addon take `prefixCache` (see [the package's prefix cache](packages/webslm/README.md#prefix-kv-cache)); in Rust, `Session::set_prefix_cache` with a `PrefixCache` over a `PrefixStore` (`MemoryStore`, `webslm_native::prefix::DiskStore`, or your own).

### Threads

The CPU backend runs on as many threads as the machine allows: the available cores (and CPU affinity), capped by the cgroup CPU quota in a container (cgroup v2 `cpu.max`, cgroup v1 `cpu.cfs_quota_us` / `cpu.cfs_period_us`, the tightest of the process's cgroup and its parents, rounded down). A pod limited to 2 CPUs on a 64-core host runs 2 threads instead of 64 throttled ones. `--threads N` or `WEBSLM_THREADS` override it; `webslm info` shows the count and where it comes from.

### LoRA adapters

`--adapter <repo|dir>` (on `run`, `chat`, `serve` and `bench`) applies a PEFT LoRA adapter, as published on the Hub (`adapter_config.json` and `adapter_model.safetensors`), at load. `--adapter-scale` multiplies the adapter's effect (default 1); with `s = (lora_alpha / r) · scale` (`lora_alpha / sqrt(r)` with `use_rslora`), `--adapter-mode` chooses how it runs:

- `unmerged` (the default): the weights stay as loaded and every adapted linear layer adds the adapter's delta in f32, `y = W·x + s·B(A·x)`, like `peft`'s `PeftModel`. The weight format and the adapter each keep their precision, so the delta is the same f32 computation on every format: with `--quant q8 --activations f32`, a checkpoint whose matrices hold exact Q8_0 values gives the logits of `--quant f32` with the same adapter, bit for bit on the CPU. It costs two small matmuls per adapted layer: on SmolLM2-135M with one thread (Apple M-series, rank-8 adapters on 50 to 90 modules), Q8_0 and Q4 decode 3 to 5% slower than with a merged adapter, f32 weights within 1.5% and f32 activations within 1%.
- `merged`: `W' = W + s·B·A` is computed in f32 and merged into the weights before they are quantized, so decoding runs at the speed of the base model, but quantizing `W'` rounds the adapter's delta with the weights. On SmolLM2-135M with Q8_0-exact weights and f32 activations, the fixture adapters move the logits by up to 0.75 against f32 weights with the same adapter (unmerged: 0); merged and unmerged f32 differ by f32 rounding only (3e-5 to 5e-5).

An adapter repository is pulled like a model (only its two files). The configuration's `target_modules` (a list of module names, a regular expression or `"all-linear"`), `exclude_modules`, `layers_to_transform` / `layers_pattern`, `rank_pattern` and `alpha_pattern` are honoured; DoRA, LoRA biases, `modules_to_save` and embedding adapters are refused. Loading fails, naming the modules, when the adapter does not fit the model: a module the model does not have, other shapes, or a targeted layer without weights (an adapter for another base model). Any linear layer works, including LFM2's `self_attn.out_proj`, `conv.in_proj` / `conv.out_proj` and `feed_forward.w1` / `w2` / `w3`, LFM3's `self_attn.gate_proj`, and Qwen3.5's gated `self_attn.q_proj` and Gated DeltaNet projections (`linear_attn.in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b`, `out_proj`). Results match `peft`'s `PeftModel` (golden tests).

### Embeddings

Encoders run next to the language models: BERT and MiniLM (`model_type: "bert"`, e.g. `sentence-transformers/all-MiniLM-L6-v2`), ModernBERT and its descendants (`"modernbert"`: `jhu-clsp/ettin-encoder-17m`, `jhu-clsp/mmBERT-small`, with their alternating local and global attention and their two RoPE bases) and model2vec static embeddings (`"model2vec"`: `minishlab/potion-base-2M`). An embedding is pooled and normalized as the checkpoint's sentence-transformers files say (`modules.json`, `1_Pooling/config.json`, `sentence_bert_config.json`: CLS, mean, max, `mean_sqrt_len_tokens`, `weightedmean` or `lasttoken` pooling, a `Normalize` module, the sequence length), with mean pooling and no normalization for a plain checkpoint, as sentence-transformers does; model2vec models follow model2vec's own rules (texts cut to `max_length` tokens, the unknown token skipped, `normalize` from `config.json`). Texts longer than the model's limit are cut.

```sh
webslm embed sentence-transformers/all-MiniLM-L6-v2 "A cat sleeps." "A kitten naps."
echo "one text per line" | webslm embed minishlab/potion-base-2M --pooling mean --normalize false
```

`webslm embed` prints one JSON object: `model`, `dimensions`, `pooling`, `normalize` and `data`, a list of `{ index, tokens, embedding }`. Encoders load in f32 under `--quant auto` (the default; `q8` changes the vectors by about 1e-3) and on the CPU under `--device auto` (models up to 100M parameters). Against sentence-transformers 6.3.0 and model2vec 0.11.0 in float32 (`scripts/fixtures/make_encoder_fixtures.py`, `cargo test -p webslm-models --test encoder`), the largest difference of an embedding to the reference, relative to the reference's largest value, is:

| Model | `model_type` | Pooling | CPU | GPU (Metal) |
| --- | --- | --- | --- | --- |
| all-MiniLM-L6-v2 (22.7M) | `bert` | mean, normalized | 8.6e-7 | 9.4e-7 |
| ettin-encoder-17m (17M) | `modernbert` | mean | 7.4e-7 | 8.8e-7 |
| mmBERT-small (140M) | `modernbert` | mean | 1.3e-6 | 8.4e-7 |
| potion-base-2M (1.9M) | `model2vec` | mean, normalized | 1.2e-6 | (CPU only) |

The texts include an empty one, accents and an emoji, and a paragraph longer than MiniLM's 256 tokens and ModernBERT's 64-token local band; the token ids are the reference's exactly, and so are the CLS vectors and samples of the last hidden states. In Rust, `EncoderModel::load` and `EncoderModel::embed` (or `hidden_states` for the last hidden states) do the same; `LanguageModel::load` refuses an encoder with `UnsupportedTask`, and the bindings answer `UNSUPPORTED_TASK`.

### Typed decisions (System One)

A decision model maps a state and typed questions to option probabilities
without generating text. The same API runs on the CPU and WebGPU, natively,
in WebAssembly and inside a worker. Supported heads use the ModernBERT
Laya layout, described by GGUF metadata (`modern-bert.decision.*`) or a
safetensors checkpoint's metadata, including the original split encoder and
tokenizer layout.

```ts
import { loadModel } from "webslm";

const model = await loadModel("mgoeckel/oscar-1-17m");
const request = {
  state: "A parcel arrived damaged; the customer wants a new one.",
  questions: [
    { type: "choice" as const, question: "Requested remedy?", options: ["refund", "replacement"] },
    { type: "score" as const, question: "Urgency?", options: ["low", "medium", "high"] },
    { type: "noul" as const, question: "Is the parcel damaged?" },
  ],
};
const decisions = await model.decide(request);
model.info().decision; // { kind: "head", types: [...], temperatures: {...} }
await model.unload();

// Explicit, uncalibrated fallback for an ordinary causal language model.
const lm = await loadModel("HuggingFaceTB/SmolLM2-135M-Instruct");
await lm.decide(request, { mode: "lm-scoring", reduction: "mean" });
await lm.unload();
```

Each result has `probs: Float32Array` in input order and a `calibrated`
flag. A choice returns a zero-based `choice` and confidence above a uniform
baseline; a score returns the expected zero-based level; a noul returns
`pTrue` (probabilities are ordered false, true). Head metadata supplies the
block count, type embeddings, prompt template, option-token limit and
temperature table. The call batches all questions through the encoder and
runs the head once per question type, with independent attention segments.
Calibrated temperatures are used when declared, otherwise temperature one
is explicitly uncalibrated.

The fallback scores option continuations with the model's chat template
when available (the prompt is text otherwise), sharing each question's
prefix in a private session. `reduction: "sum"` is the default; `"mean"`
reduces length bias. Its probabilities are uncalibrated unless the
checkpoint explicitly declares temperatures fitted for this mode
(`decision.kind: "lm-scoring"` and `decision.temperatures` in config.json).
A temperature fitted for a different decision head is not reused. A model without
a head requires explicit opt-in to the fallback; incompatible calls reject
with `INVALID_ARGUMENT`.

Checkpoint examples (none bundled): [Oscar](https://huggingface.co/mgoeckel/oscar-1-17m)
(Apache-2.0), [Laya](https://huggingface.co/convaiinnovations/laya)
(Apache-2.0) and [Julia-1](https://huggingface.co/SupersonicLabs/Julia-1)
(Apache-2.0). GGUF: [Laya-GGUF](https://huggingface.co/ggml-org/Laya-GGUF)
and [Julia-1-GGUF](https://huggingface.co/ggml-org/Julia-1-GGUF).
Other decoder decision formats can use the explicit LM-scoring fallback;
their specialized heads and calibration are not implemented.

On an Apple M5, headless Chromium 159, one SIMD128 WebAssembly thread,
f32 and a dedicated worker, Oscar's median warm latency was 10.4 ms for
one question with two options and 66.9 ms for the six-question golden
batch (5 runs each, excluding loading; probabilities within 1.3e-6 of
PyTorch). These are measurements on one machine, not latency guarantees.

The independent PyTorch fixture is generated by
`uv run scripts/fixtures/make_decision_fixtures.py`; the llama.cpp fixtures
by `scripts/fixtures/make_decision_gguf_fixtures.py`. Run
`cargo test -p webslm-models --test decision -- --nocapture` after caching
the checkpoints. The synthetic GGUF and head-shape tests always run offline. In f32
compute, the original Oscar, Laya and Julia-1 safetensors checkpoints
agree with the independent PyTorch reference within 4.2e-6. Their Laya,
Julia-1 and converted Oscar GGUFs agree with
llama.cpp's `/v1/systemone` within 4e-6 on the six-question fixtures.
The reference uses F32-expanded weights (including the single-output
scorer), CPU computation and no offloading/flash attention. Separate
Q8_0 tests use the Metal reference's quantized kernels, with looser
tolerances because activation precision and reduction order differ.

### Speech recognition

Whisper checkpoints (`model_type: "whisper"`; tested: `openai/whisper-tiny`, `whisper-tiny.en` and `whisper-base`) transcribe speech, or translate it into English. Audio is read as 16 kHz mono (other rates are resampled with a band-limited sinc), turned into the log-mel features of `transformers`' `WhisperFeatureExtractor` (80 or 128 bins), encoded 30 s at a time and decoded greedily as `transformers`' `generate` does: the prompt of start, language, task and no-timestamps tokens, the checkpoint's `suppress_tokens` and `begin_suppress_tokens`, the language detected from the first window unless given. Longer audio is cut into 30 s windows, one segment each.

```sh
webslm transcribe openai/whisper-tiny speech.wav                       # the text, as it is generated
webslm transcribe openai/whisper-base interview.mp3 --language fr --json
webslm transcribe openai/whisper-base talk.ogg --task translate         # into English
```

WAV files (8- to 32-bit integer and float PCM, any channel count, sample rates from 4,000 to 768,000 Hz) are decoded natively; other formats go through `ffmpeg` when it is installed. `--json` prints `model`, `text`, `language`, `duration` and `segments` (`start`, `end`, `text`, `tokens`); the real-time factor goes to stderr. Speech models load in f32 under `--quant auto`; `--quant q8` stores the linear layers in Q8_0 (about a quarter of their f32 size; whisper-base gives the same text on the test clip).

Against `transformers` 5.24.1 in float32 (`scripts/fixtures/make_audio_fixtures.py` on a 5.9 s LibriSpeech clip, `cargo test --release -p webslm-models --test speech`), the log-mel features differ by at most 6.7e-6 (80 bins) and 8.3e-6 (128 bins), and the greedy token ids are the reference's exactly, on the CPU and on the GPU, for every case: the language given or detected, translation, and a 36 s input in two windows. Samples of the encoder's last hidden states, relative to each row's largest value:

| Model | CPU | GPU (Metal) | Real-time factor, CPU / GPU |
| --- | --- | --- | --- |
| whisper-tiny (39M) | 1.9e-6 | 1.8e-6 | 0.063 / 0.055 |
| whisper-tiny.en (39M) | 2.6e-6 | 1.3e-6 | 0.061 / 0.059 |
| whisper-base (74M) | 2.0e-6 | 6.1e-7 | 0.110 / 0.104 |

(Real-time factor: seconds of compute per second of audio, release build, Apple M5, the 5.9 s clip.) whisper-small (242M parameters) was not tested, but fits a browser's budget on paper: about 970 MB of f32 weights (about 300 MB with `quant: "q8"`) plus a few hundred MB of activations, under the 4 GB of WebAssembly memory, and within WebGPU's limits (its 51865 x 768 embedding, 159 MB, is split by rows like any matrix larger than one binding), for about 3 to 4 times the compute of whisper-base.

In Rust, `SpeechModel::load` and `SpeechModel::transcribe` do the same, and the pieces are public for other speech models: `webslm_core::audio` (`Audio`, `resample`, `MelExtractor`), `WhisperEncoder` (the encoder alone, a block like the others of the [extensible API](#custom-architectures): `encoder_states` gives its hidden states, for a classifier head such as [skycmd's](https://github.com/maxgfr/skycmd)), `WhisperDecoder`, and `Conv1d` among the blocks. `LanguageModel::load` and `EncoderModel::load` refuse a Whisper checkpoint with `UnsupportedTask`. In JavaScript, `model.transcribe(audio, { language, task, signal, onToken })` takes PCM samples or a file (see [packages/webslm](packages/webslm/README.md#speech-recognition)); the server answers `/v1/audio/transcriptions`.

### OpenAI-compatible server

```sh
webslm serve HuggingFaceTB/SmolLM2-360M-Instruct Qwen/Qwen3-0.6B \
  [--host 127.0.0.1] [--port 8080] [--api-key KEY] [--quant q8] [--activations f32] [--threads N] [--device auto] \
  [--max-concurrent 4] [--ctx 4096] [--kv-cache int8] [--kv-budget N] [--speculative auto] [--prefix-cache memory|disk|off] [--cors] [--allow-media-urls] [--adapter <repo|dir> [--adapter-scale 1] [--adapter-mode unmerged]]
```

Routes: `GET /v1/models` (each model with its `context_length`, the `device` it runs on and its `kv_cache` settings, see [KV cache memory](#kv-cache-memory)), `POST /v1/chat/completions`, `POST /v1/completions` (both with `stream: true` server-sent events ending with `data: [DONE]`, and `usage`), `POST /v1/images/generations` for text-to-image models (see [image generation](#image-generation)), `GET /health`, and `POST /v1/embeddings` for the [encoders](#embeddings) served (`input`: a string, a list of strings, token ids or lists of token ids, up to 2048; `encoding_format`: `float` or `base64`, the little-endian f32 bytes; `dimensions` only when it is the model's own; `usage.prompt_tokens`), and `POST /v1/audio/transcriptions` and `/v1/audio/translations` for the [speech models](#speech-recognition) served (OpenAI's multipart form: `file`, up to 25 MB, WAV or anything `ffmpeg` reads; `model`; `language`; `response_format` `json` with `usage.seconds`, `text`, `verbose_json` with the language's name, the duration and one segment per 30 s window, `srt` or `vtt`; `prompt` and `temperature` are ignored). Each route answers 400 (`param: "model"`) for a model of another kind, and `/v1/models` lists encoders with `"embedding": true` and their `dimensions`, speech models with `"transcription": true`. Chat and completion requests accept `model`, `messages`, `max_tokens` / `max_completion_tokens`, `temperature`, `top_p`, `seed`, `stop`, `presence_penalty`, `frequency_penalty`, `logprobs` / `top_logprobs` (chat: `logprobs: true` and up to 20 alternatives; completions: `logprobs: n`), `response_format` (`json_object`, or `json_schema` with the schema subset below), `n` (1 only), `stream_options.include_usage`, and the extras `top_k`, `min_p`, `repetition_penalty`, `stop_token_ids`, `thinking_budget` (close `<think>` after N tokens), `loop_detection`, `chat_template_kwargs` (e.g. `{"enable_thinking": false}`) and `speculative` (`"off"`, `"auto"`, a number of drafted tokens, or `"mtp"` / `"mtp:k"` when the server runs with `--speculative mtp`, see [speculative decoding](#speculative-decoding); the default is the server's `--speculative`, or `WEBSLM_SPECULATIVE`, itself `off` by default). With speculation, `usage.completion_tokens_details` reports `accepted_prediction_tokens` and `rejected_prediction_tokens`, as OpenAI's predicted outputs do. Message content can be a string or an array of `text`, `image_url` and `video_url` parts (an extension, as in vLLM) holding `data:` URLs, up to 64 MiB of files per request (videos are sampled with `ffmpeg` at 2 frames per second, at most 32). `http(s):` URLs are refused (400, `invalid_request_error`) unless the server runs with `--allow-media-urls` (or `WEBSLM_ALLOW_MEDIA_URLS=1`): a server that fetches URLs its clients choose can be pointed at the network it runs in. With the flag, the server fetches them without the Hugging Face token or a proxy, and only from public addresses: the host is resolved once, loopback, private (RFC 1918, `fc00::/7`), link-local (`169.254.0.0/16`, cloud metadata services included, `fe80::/10`), unspecified, CGNAT (`100.64.0.0/10`) and other reserved addresses are dropped, and the connection goes to one of the addresses checked; each redirect (at most 5) is checked the same way. The files are downloaded before the request takes its place in the queue, so a slow host only delays its own request, for at most 2 minutes in all; past them it gets a 400. Ports are not restricted, and a public host can still serve anything it likes: allow URLs only for clients you trust. Errors use the OpenAI error shape. A body past the limit of its route gets a 413 (`invalid_request_error`, `request_too_large`): 2 MiB, to which a chat request adds its images and videos in base64, and 25 MiB for audio. A body of which nothing comes for 30 seconds, or that takes more than 15 minutes, gets a 408 (`request_timeout`). With `--api-key` (or `WEBSLM_API_KEY`), `/v1` routes require `Authorization: Bearer <key>`; `--cors` allows browser clients from any origin. SIGINT or SIGTERM stops accepting connections and lets running requests finish. `--adapter` (or `WEBSLM_ADAPTER`, with `WEBSLM_ADAPTER_SCALE` and `WEBSLM_ADAPTER_MODE`) applies a LoRA adapter to every served model; `/v1/models` lists it under each model's `adapter` (`id`, `scale`, `rank`, `modules`, `mode`).

Each model runs on its own thread, on the device `--device` picks for it (with `auto`, a small model may stay on the CPU while a larger one uses the GPU). Requests to a model are taken in FIFO order and up to `--max-concurrent` generations run at once, interleaved token by token; later requests wait. The images, videos and audio of a request are decoded when its turn comes, since decoded media is many times larger than the files; the files of waiting requests, with the media being downloaded and the bodies of more than 2 MiB being received, take at most 256 MiB of the server's memory, and at most 64 requests download media at once; a request that would go past either is refused with a 503 (`type: "server_error"`, `code: "server_overloaded"`), which OpenAI's clients retry. A malformed `data:` URL or a file that is not an image still gets its 400 at once; an image, video or audio file that turns out to be damaged gets it when its turn comes. A client that disconnects cancels its generation. Each generation reuses the KV cache of an earlier request when it shares a prompt prefix, so a multi-turn conversation only prefills its new turn (models with recurrent layers too: see [multi-turn chat](#multi-turn-chat)). The [prefix KV cache](#prefix-kv-cache), on by default in memory, also shares prompt prefixes across sessions and clients: a system prompt sent by every request is computed once. It holds at most 256 MB per server by default, counted in the server's memory: raise it with `--prefix-cache-size 2G` (or `WEBSLM_PREFIX_CACHE_SIZE=2G`) when the machine or container has room, keep long prefixes on disk with `--prefix-cache disk` (its directory holds up to `--prefix-cache-disk-size`, default 4G), or turn it off with `--prefix-cache off`. `usage.prompt_tokens_details.cached_tokens` reports the prompt tokens a request did not compute.

```sh
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "HuggingFaceTB/SmolLM2-360M-Instruct",
  "messages": [{"role": "user", "content": "What is the capital of France?"}],
  "max_tokens": 64, "stream": true
}'
```

```js
import OpenAI from "openai";

const client = new OpenAI({ baseURL: "http://127.0.0.1:8080/v1", apiKey: "unused" });
const stream = await client.chat.completions.create({
  model: "Qwen/Qwen3-0.6B",
  messages: [{ role: "user", content: "Name three rivers in Europe." }],
  stream: true,
  // webslm extension, passed through as-is by the client
  chat_template_kwargs: { enable_thinking: false },
});
for await (const chunk of stream) process.stdout.write(chunk.choices[0]?.delta?.content ?? "");
```

```sh
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{
  "messages": [{"role": "user", "content": "Describe Paris."}],
  "logprobs": true, "top_logprobs": 3,
  "response_format": {"type": "json_schema", "json_schema": {"name": "city", "schema": {
    "type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}}}
}'
```

`run` and `chat` take the same controls as flags: `--stop TEXT`, `--presence-penalty`, `--frequency-penalty`, `--json`, `--json-schema FILE`, `--thinking-budget N`, `--loop-detection` and `--context-shift`.

### Cache and Hugging Face tokens

Models are stored in `$WEBSLM_CACHE_DIR`, else `~/Library/Caches/webslm` on macOS, `%LOCALAPPDATA%\webslm\cache` on Windows and `$XDG_CACHE_HOME/webslm` or `~/.cache/webslm` on Linux. The npm package uses the same directory and layout in Node, Bun and Deno, so a model pulled here loads there without a download and the reverse (earlier versions of the package used `~/.cache/webslm` on macOS: see [moving that directory](packages/webslm/README.md#node-bun-and-deno)):

```text
<cache>/<org>/<name>/<commit sha>/      config.json, tokenizer files, chat template, *.safetensors
<cache>/<org>/<name>/<commit sha>/quantized/<format>/weights.webslmq   converted weights
<cache>/<org>/<name>/refs/<revision>    the commit a branch or tag resolved to at the last pull
<cache>/<org>/<name>/defaults/<sha>     the GGUF file a commit runs when none is named
<cache>/prefix-kv/<sha-256>.kv          prefix KV cache entries (see prefix KV cache)
```

The first load of a Hub model in a format writes its converted (quantized) weights next to the snapshot; later loads memory-map that file instead of converting the BF16 checkpoint again (Qwen3-0.6B in Q8_0 on an Apple M5: 0.59 s to load, 0.22 s from the converted weights; writing them takes about 0.8 s once). The file has a versioned header and a CRC-32 per weight; a file of another layout or quantizer version, of another commit, or that fails a check is ignored and written again. Weights a merged adapter edits are never cached (an unmerged adapter leaves the weights, and the cache, as they are). A load that needs weights the file lacks (`--speculative mtp`, which loads Qwen3.5's multi-token prediction head, after a plain load) converts them and writes a new file with the old weights copied and the new ones, renamed over the old one, so the plain load's file is never thrown away. `WEBSLM_QUANT_CACHE=0` turns it off; `webslm rm` removes it with the model; local checkpoint directories are left untouched. The npm package keeps the same file in its own cache (OPFS in browsers, the cache directory in Node), see [the converted-weight cache](packages/webslm/README.md#converted-weight-cache).

Only the files a model needs are downloaded (configs, tokenizer, chat template, safetensors weights, or the one GGUF file a run names; never ONNX, other GGUF files or training artifacts). Downloads resume with HTTP Range requests after an interruption and are checked against the size and the SHA-256 (LFS) or git blob hash the Hub reports. `refs/` lets a model pulled once load offline; `WEBSLM_OFFLINE=1` (or `HF_HUB_OFFLINE=1`) forbids network access: cached models load, while `search`, `info` of an uncached repository and pulls fail with `offline mode is on` instead of trying. The npm package honours the same variables in Node. `HF_ENDPOINT` replaces `https://huggingface.co` (a mirror, or a local stand-in in tests), for the command-line tool and for the npm package in Node, Bun and Deno.

`webslm search` keeps the repositories webslm can run: a supported `model_type` (supported encoders are listed as embedding models, with a note; other embedding, reranker and classifier checkpoints are refused, even of a supported decoder architecture like `Qwen3-Embedding`) with plain F32, F16 or BF16 safetensors (pre-quantized MLX, GPTQ, AWQ or FP8 checkpoints are refused; webslm's own Q8_0 exports, tagged `webslm`, are not), or GGUF files of a supported architecture (`llama`, `qwen2`, `qwen3`, `lfm2`), and at most `--max-params` parameters; `--all` lists the others with the reason, and gated repositories are marked.

### GGUF and pre-quantized checkpoints

webslm reads llama.cpp's GGUF files (versions 2 and 3) next to safetensors, by HTTP Range requests like safetensors headers: from the Hub (`webslm run org/name --file x.gguf`, `org/name/x.gguf`, or a repository holding only GGUF files, which runs its Q8_0 file, else Q4_K_M, Q4_0, F16..., whichever files are in the cache; offline, it runs the cached one and says so), from a local file or directory, and in the npm package from `{ hub, file }`, `{ files }` or `{ fetch, file }` sources.

- **Tensors**: `F32`, `F16`, `BF16`, and the block types webslm computes with, `Q8_0`, `Q4_0`, `Q4_1` and `Q4_K`, whose ggml layouts are webslm's own: a `Q8_0` file loaded as `Q8_0` keeps its blocks bit for bit, no requantization. `Q5_0`, `Q5_1`, `Q5_K` and `Q6_K` (the tensors llama.cpp's `Q4_K_M` and `Q5_K_M` files mix in) are dequantized and converted to the load format. Without `--quant` (or with `--quant auto`, `quant: "auto"` in the npm package), a pre-quantized file loads in the format most of its matrices are stored in. `Q2_K`, `Q3_K`, the `IQ` and ternary types are refused, naming the tensor.
- **Architectures**: `llama` (Llama, Mistral, SmolLM2 files), `qwen2`, `qwen3`, `lfm2` and `modern-bert` (including decision heads). Tensor names are mapped back to the Hugging Face ones, and the query and key rows of `llama` files, which llama.cpp's converter reorders for its interleaved RoPE, are put back in the order of `transformers` (whole rows move, so quantized blocks stay as they are). The configuration comes from the metadata (`llama.embedding_length`, `llama.attention.head_count_kv`, LFM2's per-layer head counts...). Files of other architectures keep their names and metadata for [custom architectures](#custom-architectures). Llama 3.1/3.2 files carry their RoPE scaling as frequency factors (`rope_freqs.weight`, which llama.cpp's converter computes from `rope_scaling` with `rope_type: llama3`): each rotated frequency is divided by its factor, on the CPU and the GPU, as `transformers` does from the safetensors `config.json` (`factor`, `low_freq_factor`, `high_freq_factor`, `original_max_position_embeddings`).
- **Tokenizer and template**: a `tokenizer.json` next to the file (in the repository or directory) is used when there is one; otherwise the vocabulary of the metadata (`tokenizer.ggml.*`) becomes a `tokenizers` tokenizer: byte-level BPE with the pre-tokenizer `tokenizer.ggml.pre` names (`smollm`, `qwen2`, `qwen35`, `llama-bpe`, `lfm2`, `gpt-2`...), or SentencePiece BPE with byte fallback and merges derived from the scores, as `transformers` converts Llama 2 vocabularies. The chat template is `tokenizer.chat_template`, with the special tokens of the metadata.

SmolLM2-135M-Instruct converted by llama.cpp's own `convert_hf_to_gguf.py` (pinned commit, `scripts/fixtures/make_gguf_fixtures.py`) loads with the same tensors, the same tokens for every test string, the same rendered chat prompt and the same logits, bit for bit, as the safetensors checkpoint: the F16 file against the checkpoint loaded in F16, the Q8_0 file against the checkpoint quantized to Q8_0 by webslm (llama.cpp's quantizer and webslm's produce the same blocks; `cargo test --release -p webslm-models --test gguf`). A tiny Llama 3-style model (`scripts/fixtures/make_llama3_fixtures.py`, `rope_type: llama3`) gives the logits of `transformers` from its safetensors checkpoint and from its GGUF conversion (`--test llama3_rope`).

**Q8_0 checkpoints (safetensors).** `webslm export <repo|dir|file.gguf> --quant q8 -o dir/` writes a checkpoint that downloads at Q8_0 size and loads without being quantized again: each weight matrix `W` is stored as an `I8` tensor `W` (the values of its Q8_0 blocks) and an `F16` tensor `W_scale` (one scale per 32 values), and `__metadata__` has `"webslm.quant": "q8_0"`; norms, biases and other tensors keep their dtype, and `config.json`, the tokenizer files and a `README.md` tagged `webslm` are written next to it. The directory may hold an earlier export, which is replaced: an export refuses to write over its source or over checkpoint files it did not write, or to leave files of another model (a `chat_template.jinja`, say) beside the new weights, and keeps a `README.md` of yours. It is plain safetensors: any reader opens it, and webslm reads the pair as one Q8_0 matrix (in another format, it dequantizes first). Exporting a GGUF file writes Hugging Face names and a `config.json`. SmolLM2-135M-Instruct: 134.5M parameters, `model.safetensors` of 269 MB in BF16 (538 MB in F32), 143 MB exported in Q8_0, the same Q8_0 blocks (and logits) as quantizing the BF16 checkpoint at load.

### Custom architectures

A model webslm does not ship runs from a downstream crate, without forking webslm (`webslm_models::family`, `webslm_models::blocks`):

- **A decoder of webslm's blocks with other names or conventions**: implement `ModelFamily` (the `model_type` values it loads, a `DecoderLayout` of tensor names with `{i}` for the layer, the norms, RoPE and gate conventions, and optionally its own `TextConfig` parsing) and call `register_family`. Every loader then runs it (`TextModel::load`, `LanguageModel::load`, the memory estimate, generation, sessions, LoRA adapters), from safetensors or a GGUF file whose `general.architecture` is the `model_type` (its metadata is in `config.json` under `gguf_metadata`), on the CPU and the GPU, in every weight format.
- **Anything else**: the blocks are public (`Loader`, `Linear`, `RmsNorm`, `LayerNorm`, `Attention`, `ShortConv`, `DeltaNet`, `Mlp`, `DecoderLayer`, `Mixer`, `LayerState`), each with its `load` from tensor names and its `forward` on any `Backend`, and so are the backend ops, the encoder ones included (`layer_norm`, `gelu`, `encoder_attention` with an optional band); `ForwardOptions::hidden_states` hands a custom head the residual stream of any layer.

[`examples/custom-architecture`](examples/custom-architecture) demonstrates both patterns with a tiny synthetic decoder and a bidirectional classification head. Its tests generate GGUF weights in memory, compare outputs to an independent reference, and check CPU and GPU inference, incremental decoding, and prequantized Q8_0 loading. No external checkpoint is required. Real-world research formats explored with the same API include [maxgfr/neoteny](https://github.com/maxgfr/neoteny)'s Poucet and [maxgfr/skycmd](https://github.com/maxgfr/skycmd)'s turn detector.

Registration is a Rust API: the npm package and the wasm and Node bindings run webslm's own architectures; a downstream wasm crate links webslm's crates and exports its own bindings.

### Node on a server, or the native server?

Both run the same engine and answer the same models.

- **`webslm serve`** (native binary or Docker image): native CPU kernels (NEON with dotprod and i8mm, AVX2 with VNNI) instead of WebAssembly SIMD, every core rather than at most 8 Web Worker threads, a GPU when there is one, converted weights cached on disk, an OpenAI-compatible HTTP API with concurrent requests, and a thread count that follows the container's CPU quota. The choice for an API server, a sidecar next to any language, or a container with a CPU limit.
- **`webslm` in Node** (`npm install webslm`): the same native engine in-process, through a Node-API addon (attached to each GitHub Release for macOS, Linux gnu and musl on x64 and arm64, and Windows x64; webslm downloads the one of its platform on first use, checks it against the SHA-256 the npm package carries and keeps it in its cache): native CPU kernels on every core, the GPU (Metal, Vulkan, DX12) with the same `auto | gpu | cpu` rules, the converted-weight cache, and the TypeScript API (sessions, scoring, LoRA swapping, the AI SDK provider) in the application itself. When the addon is not available (offline before its first download, another platform) it runs on WebAssembly (relaxed SIMD on up to 8 `worker_threads`). The choice for a Node application that wants a model in-process, for scripts, and where only npm packages can be deployed (serverless functions). See [Node: native and WebAssembly](#node-native-and-webassembly) for the speeds.

Gated or private repositories need a Hugging Face token: `HF_TOKEN`, or the file `hf auth login` writes (`~/.cache/huggingface/token`, or `$HF_HOME/token`). The token is only sent to `huggingface.co`, never to the CDN downloads are redirected to.

## Stream

```ts
import { stream } from "webslm";

for await (const text of stream("Tell me a story")) process.stdout.write(text);
```

## Chat

```ts
import { load } from "webslm";

const llm = await load("HuggingFaceTB/SmolLM2-360M-Instruct", { onProgress: (p) => console.log(p.phase) });
const chat = llm.chat({ system: "You are concise." });
await chat.send("My name is Ana.");
console.log(await chat.send("What is my name?"));
await llm.unload();
```

Generation options are few and optional: `maxTokens`, `temperature` (`0` is greedy), `system`, `think` (the reasoning switch of Qwen3, Qwen3.5 and LFM3), `stop`, `seed`, `signal`, `onToken`. Reasoning models' `<think>` blocks are kept out of the answer; `{ withReasoning: true }` returns them. See [packages/webslm](packages/webslm/README.md).

### Multi-turn chat

Every turn re-sends the whole conversation (`chat.send`, `model.chat(messages)`, `useChat`, the OpenAI server), and the engine reuses the longest prefix it already computed, so a follow-up only runs its new tokens. Models whose layers cannot rewind (LFM2 and LFM3 convolutions, Qwen3.5's Gated DeltaNet, LFM3's sliding windows) keep checkpoints of those layers where the history ends and where the prompt ends, so they resume there even when the template renders the last answer differently from what was generated (Qwen3 and Qwen3.5 drop reasoning blocks and the empty one their non-thinking prompt ends with). On a three-turn conversation, Qwen3.5-0.8B's second and third turns compute 39 and 30 prompt positions instead of 68 and 91.

What the model sees is what `transformers` sees: `fixtures/golden/chat_templates.json` holds 72 renderings (a system prompt, a follow-up that needs an earlier turn, reasoning blocks in the history, odd spacing; thinking on and off) of SmolLM2, LFM2.5, Qwen3, Qwen3.5 and LFM3 by `apply_chat_template`, and webslm's text and token ids are identical (`cargo test -p webslm-core --test chat_templates`). `fixtures/golden/chat_greedy.json` holds a three-turn conversation per model ("My name is Ana and I live in Lisbon.", then "What is my name?" and "Which city do I live in?"), each answered greedily in float32 by `transformers`: webslm gives the same tokens, natively (`cargo test --release -p webslm-models --test chat`) and in WebAssembly (`packages/webslm/test/chat-wasm.test.ts`). So the context is kept; how well a model uses it depends on its size: with greedy decoding SmolLM2-135M and 360M answer the follow-ups by repeating their first answer, LFM2.5-350M answers "Ana" and "Lisbon", Qwen3.5-0.8B recalls the name.

The curated models (`CURATED_MODELS`) sample as their model cards recommend unless a call says otherwise, in the npm package, `webslm run`, `webslm chat` and `webslm serve` alike (the checkpoints of SmolLM2, LFM2.5 and Qwen3.5 ship no sampling settings, so they would decode greedily): SmolLM2 temperature 0.2 and top-p 0.9, LFM2.5 0.1 with top-k 50 and repetition penalty 1.05, LFM3 0.1 with top-k 50 and repetition penalty 1.1, Qwen3 0.7 / top-p 0.8 / top-k 20 when answering directly and 0.6 / 0.95 / 20 when thinking, Qwen3.5 the same with a presence penalty of 1.5. Other checkpoints of these families (`model_type` `qwen3`, `qwen3_5`, `lfm2`, `lfm3`) get their family's settings when their `generation_config.json` does not ask for sampling; everything else uses its `generation_config.json`. `temperature: 0` (`--temperature 0`) decodes greedily without them. The table is `crates/webslm-core/src/recommended_sampling.json` (`webslm_core::recommended_sampling` in Rust, `recommendedSampling(repo, think)` in TypeScript, whose tests check it matches the file).

## Images and video

Vision-language models read images and videos given as message parts. SmolVLM and SmolVLM2 (`idefics3` / `smolvlm`: SigLIP, image splitting into 512-pixel tiles plus a global view, pixel shuffle), LFM2-VL / LFM2.5-VL (`lfm2_vl`: SigLIP2 NaFlex at the image's own aspect ratio, tiles plus a thumbnail for large images) and Qwen3.5 (`qwen3_5`, which has a vision encoder of its own: 2x2 patch merging and 3-axis M-RoPE positions) run images; SmolVLM2 and Qwen3.5 also run videos, sampled to frames as their processors do. `info().vision` tells what a loaded model takes (`{ images, videos }`, or `undefined` for a text-only model).

```ts
import { ask, load } from "webslm";

console.log(await ask("What is in this picture?", {
  model: "HuggingFaceTB/SmolVLM2-256M-Video-Instruct",
  images: ["https://example.com/cat.jpg"],
}));

const llm = await load("Qwen/Qwen3.5-0.8B");
console.log(await llm.ask("What happens in this clip?", {
  video: document.querySelector("video")!,
  media: { fps: 1, maxFrames: 16 },
}));
const chat = llm.chat();
await chat.send("Describe this chart.", { images: [file] }); // a File from an <input type="file">
console.log(await chat.send("Which bar is the tallest?")); // the image stays in the conversation
```

Messages carry them in `media`, before their text: `{ role: "user", content: "What is this?", media: [{ type: "image", image }] }` (`model.chat(messages)`, `chat.history`, and `useChat`'s `send(text, media)` and `messages`), so `message.content` stays a string. `model.chat` also takes `content` as an array of `text`, `image` and `video` parts, to interleave them.

An image is a URL (`data:`, `blob:`, `http(s):`), bytes or a `Blob` of a PNG, JPEG, WebP or GIF file, an `ImageBitmap`, `ImageData`, an `<img>`, `<canvas>` or `<video>` element, an `OffscreenCanvas`, or raw pixels `{ data, width, height, channels }`. Browsers decode files with `createImageBitmap`; in Node the native engine decodes them, and the WebAssembly engine takes pixels. A video is a `<video>` element, a URL or a `Blob` (sampled by seeking a `<video>` element, so in browsers), or frames `{ frames, fps }` / `{ frames, timestamps, duration }` anywhere. `media` sets the sampling (`fps`, default 2, `maxFrames`, default 32) and overrides processor settings (`longestEdge`, or `processor: { max_image_tokens: 64 }` with the keys of the checkpoint's `preprocessor_config.json`). Transparent pixels are composited on white, as `transformers` does. The load option `vision: false` (Rust: `LoadOptions::vision`) loads the checkpoint as a text-only model, without its vision encoder's memory (Qwen3.5-0.8B's has 100M parameters). Memory estimates (`webslm fit`, `quant: "auto"`, `fitModel`) count the encoder and projector.

The image and video features enter the KV cache like any prompt, and the prefix cache tells images apart by their pixels: a follow-up question about the same image only runs its new tokens. The CLI (`--image`, `--video`, `/image`, `/video`), `webslm serve` (`image_url` and `video_url` parts) and the AI SDK provider (`image/*` and `video/*` file parts) take them too.

`fixtures/golden/vision_*.json` hold, for each family, the processor's output (token ids and the placement of the image tokens), the vision encoder's features and the logits and 32 greedy tokens of `transformers` in float32 for an image (and a short clip for SmolVLM2 and Qwen3.5): `cargo test --release -p webslm-models --test vision` compares the CPU and WebGPU backends against them (`scripts/fixtures/make_vision_fixtures.py` regenerates them). Image features match to 1e-4 of their standard deviation or better. SmolVLM2's video processor resizes with `torchvision`, whose Lanczos filter differs slightly from the Pillow one webslm follows (1.5% of the features' standard deviation), so its video case is checked with a looser tolerance.

## Image generation

webslm also runs small text-to-image models from their original `diffusers` checkpoints (a `model_index.json` and its `unet/` or `transformer/`, `text_encoder/`, `vae/`, `tokenizer/` and `scheduler/` folders), on WebGPU when there is one (Metal, Vulkan or DX12 natively) and on the CPU otherwise: SDXS and other Stable Diffusion 1.x / 2.x UNets, and Sana-Sprint.

```ts
import { generateImage, loadImageModel } from "webslm";

const image = await generateImage("a lighthouse on a cliff at dusk, oil painting", { seed: 42 });
canvas.getContext("2d")!.putImageData(image.toImageData(), 0, 0);

const model = await loadImageModel("IDKiro/sdxs-512-dreamshaper", { device: "auto", quant: "f16" });
const next = await model.generate("a red fox in the snow", {
  size: 512, // or "768x512", or width and height
  steps: 1,
  seed: 7, // random when omitted; image.seed reports it
  onProgress: (p) => console.log(p.phase, p.step, p.steps), // encoding, denoising, decoding
});
const bitmap = await next.toImageBitmap(); // also toImageData(), toPng(), toBlob(), and the RGBA bytes in `data`

// Sana-Sprint: 2 steps at 1024 x 1024 by default, Gemma 2 stored in 4 bits.
const sana = await loadImageModel("Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers", { textQuant: "q4" });
const fox = await sana.generate("a red fox in a snowy forest", { size: 512, seed: 42 });
```

`generateImage` loads its model (`DEFAULT_IMAGE_MODEL`, SDXS-512-DreamShaper: one step, a tiny autoencoder, 1.8 GB to download) on first use and keeps it, like `ask` (`unloadAll` frees it). `loadImageModel` takes `device` (`auto`, the default, takes the GPU whenever there is one: image models are compute-bound), `quant` (`f16`, the default, `f32` or `q8`), `textQuant` (the text encoder's format when it differs: `q8` or `q4` for Sana-Sprint's Gemma 2), `decoder` (a standalone autoencoder replacing the pipeline's own, e.g. `madebyollin/taesd` for fast previews), and the source options of `loadModel` (a Hub id, `files` or `fetch`, `revision`, `token`, `cacheDir`, `signal`, `onProgress`). `generate` takes `width`, `height` or `size` (multiples of `info().sizeMultiple`: 8 for SDXS, 32 for Sana-Sprint), `steps`, `guidance`, `seed` and `signal`, which stops a generation before its next step. Size, steps and guidance default to the model's (`info().defaultSize`, `defaultSteps` and `defaultGuidance`: 512, 1 and 0 for SDXS; 1024, 2 and 4.5 for Sana-Sprint). For UNets, `guidance` is classifier-free guidance (0 as distilled models expect; above 1 the model also runs on `negativePrompt`); Sana-Sprint's transformer reads it as an input and has no negative prompt. One model runs its generations one after the other. In Node it runs on the native engine (Metal, Vulkan, DX12 or the native CPU kernels), as language models do.

The command-line tool and the server take the same models:

```sh
webslm image IDKiro/sdxs-512-dreamshaper "a red fox in the snow" -o fox.png --seed 7
webslm image Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers "a red fox in the snow" --text-quant q8 --size 512
webslm serve IDKiro/sdxs-512-dreamshaper Qwen/Qwen3-0.6B    # image and language models side by side
curl http://127.0.0.1:8080/v1/images/generations -H "Content-Type: application/json" \
  -d '{"model": "IDKiro/sdxs-512-dreamshaper", "prompt": "a red fox in the snow", "n": 2, "seed": 7}'
```

`webslm image` takes `--steps`, `--seed` (random by default, printed), `--size` (`WIDTHxHEIGHT` or one number), `--guidance` (size, steps and guidance default to the model's), `--negative-prompt`, `--decoder`, `--device` (`auto`, `gpu` or `cpu`), `--quant` (`f16` by default) and `--text-quant` (the text encoder's format, `--quant` by default). `POST /v1/images/generations` follows OpenAI's format: `prompt`, `n` (1 to 4; image `i` uses seed `seed + i`), `size`, and `b64_json` PNG images (`response_format: "url"` is refused with a 400); the extras `seed`, `steps`, `guidance_scale` and `negative_prompt` set the generation (unset ones and `size: "auto"` take the model's defaults). Image models appear in `GET /v1/models`; a language model on the images route (or the reverse) gets an error that says so. The [AI SDK provider](#ai-sdk) has `webslm.imageModel(id)` for `generateImage` from `ai`.

Supported: Stable Diffusion style UNets (`UNet2DConditionModel`) with a CLIP text encoder, the full KL autoencoder or the tiny one (TAESD), and the Euler (`EulerDiscreteScheduler`), latent consistency (`LCMScheduler`) and DEIS (`DEISMultistepScheduler`, orders 1 to 3) schedulers; and Sana-Sprint (`SanaSprintPipeline`, e.g. `Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers`, Apache-2.0): a Gemma 2 text encoder (`Gemma2Model`, its 26 layers run once over the prompt with soft-capped causal attention), a 0.6B-parameter linear-attention transformer (`SanaTransformer2DModel` with its guidance embedding) and the DC-AE decoder (`AutoencoderDC`, 32 pixels per latent), sampled with `SCMScheduler` (TrigFlow) in 1 to 4 steps (2 by default, at the angles 1.5708, 1.3 and 0; other counts are evenly spaced). The scheduler is the class `model_index.json` names, as `diffusers` loads it. The initial noise, and the fresh noise of LCM and SCM steps, come from a portable seeded generator, identical on every target, so a seed gives the same image in the browser, in Node and in the CLI (up to GPU rounding). The full autoencoder's middle attention (one head of 512 channels) runs on WebGPU with a kernel for heads wider than 256 values, which accumulates the scores over the whole head and writes 256 output values per workgroup.

**Accuracy and speed.** `fixtures/golden/diffusion_tiny.json` holds six tiny pipelines (Euler, LCM and DEIS, both decoders) generated by `diffusers` in float32 (`scripts/fixtures/make_diffusion_fixtures.py`); the CPU and WebGPU backends match them to about 1e-6. `fixtures/golden/diffusion_sdxs.json` holds SDXS-512-DreamShaper at 512 × 512, one step, seed 42: against `diffusers`, a 128 × 128 area-downsampled PSNR of 77.4 dB on the CPU in f32 and 57.0 dB on Metal in f16 (the tests require 60 and 45 dB). On an Apple M5, the image takes 0.50 s on Metal (f16 weights; 0.72 s end to end with `webslm image`, after a 2.2 s load) and 2.6 s on the CPU in f32.

Sana-Sprint is checked the same way: `fixtures/golden/diffusion_sana_tiny.json` holds three tiny Sana-Sprint pipelines (Gemma 2, the transformer and DC-AE with seeded weights; 1, 2 and 4 steps), which the CPU and WebGPU match to about 1e-6 (the selected Gemma rows, the final latents and the decoded image). `fixtures/golden/diffusion_sana.json` holds the real model in f32 (`make_diffusion_fixtures.py --sana`, about 12 GB of memory, run on a CI runner by `.github/workflows/sana-fixtures.yml`): on Metal, Gemma 2 in q8 gives the transformer's rows within 6.8e-3 of the largest value, one transformer step in f16 is within 1.2e-5, a DC-AE decode in f16 within 3.3e-4, and the 512 × 512 two-step image (seed 42) has a 128 × 128 PSNR of 35.1 dB against `diffusers` (21.1 dB with Gemma in q4: the two steps amplify the change of the text embedding, though the image shows the same scene). The CPU in f16 (Gemma in q8) gives the same errors and 35.1 dB. On the M5, in a test build (webslm's crates unoptimized, their dependencies optimized), Metal makes the 512 × 512 image in 2.7 s and the 1024 × 1024 one in 8.5 s, and the CPU the 512 × 512 one in 10.5 s.

**Sana-Sprint's memory, and where it runs.** The weights take 5.2 GB in f16 for Gemma 2 (2.6B parameters; 2.8 GB in q8, 1.5 GB in q4), 1.2 GB for the transformer (0.6B) and 0.3 GB for the DC-AE decoder (f16). Activations are small for the transformer (one token per 32 × 32 pixels: 1024 tokens at 1024 × 1024) but not for the decoder, whose last level holds 128 channels per pixel: 128 MiB per activation at 512 × 512, 512 MiB at 1024 × 1024 (a few are alive at once, and the GPU backend reuses their buffers within a batch). Natively, with Gemma in q4, the process peaks at 7.5 GB at 512 × 512 and 10 GB at 1024 × 1024 on Metal (both include the load). In the browser, WebGPU is the target: the weights live in GPU memory and the 4 GB WebAssembly heap only holds the tensor being loaded (the largest, Gemma's embedding table, is 1.2 GB in bf16); 1024 × 1024 needs storage buffers of 512 MiB, which most desktop adapters allow (`maxStorageBufferBindingSize`). On the WebAssembly CPU backend every weight lives in that heap, so Gemma must be in q4 and the rest leaves little room: expect 512 × 512 at most, and minutes per image. Neither browser path has been measured yet.

## On-device training

webslm trains LoRA factors or dense deltas of chosen layers of llama-like models (`llama`, and `mistral` without sliding window: Llama, SmolLM2), everything else frozen, on WebGPU (Metal, Vulkan or DX12 natively) or the CPU, and exports what it trained as a PEFT adapter, which loads back through the [adapter path](#lora-adapters) at any scale (`base + a·delta`).

```ts
import { loadModel } from "webslm";

const model = await loadModel("HuggingFaceTB/SmolLM2-135M-Instruct");
const result = await model.train({
  steps: 200,
  params: { method: "lora", rank: 8, alpha: 16, targets: ["q_proj", "v_proj"], layers: [26, 27, 28, 29] },
  optimizer: { lr: 1e-3, warmupSteps: 10, schedule: "cosine", weightDecay: 0.01 },
  dataset: texts.map((text) => ({ text })), // or { ids }, with optional per-token weights and a teacher
  batchSize: 8,
  loss: { ce: 1, kl: 0 },
  onStep: (s) => console.log(s.step, s.loss, s.timeMs),
});
await model.applyAdapter({ files: result.files }, { scale: 0.5 }); // adapter_config.json, adapter_model.safetensors
```

- **What trains.** `params.method: "lora"` (default rank 8, `alpha` twice the rank, `A` Kaiming-uniform and `B` zero as in PEFT) or `"full"` (a dense delta of each whole matrix); `targets` names projections (`q_proj` ... `down_proj`, or `attention`, `mlp`, `all`) and `layers` the layer indices. Gradients flow through the frozen weights down to the lowest trained layer only.
- **Loss.** Per group of examples, `ce · CE + kl · KL(teacher ‖ model)` with per-token weights, reduced per token (mean, the default) or per sequence (`reduction: "sequence"`: summed over each sequence, averaged over sequences). A teacher is `"base"` (the frozen model without the delta, which keeps training close to it), the top `k` tokens of a teacher and their probabilities (the remaining mass forms one tail bucket, neoteny's coarse KL), or full teacher logits. `groups` mixes several groups, each with its batch size, weight, loss and sampling (random with replacement, weighted, or sequential).
- **Optimizer.** AdamW with `torch.optim.AdamW`'s formulas (bias correction, decoupled weight decay, f32 moments), linear warmup then cosine (or linear, or constant) decay, gradients accumulated over micro-batches of about 4096 tokens (`microBatch`), and an optional norm bound applied after each step (`maxNormRatio`: a matrix whose `‖ΔW‖` exceeds `ratio · ‖W‖` is scaled back onto the bound).
- **Memory.** The trainer loads its own f32 copy of the weights from the model's source (the loaded model keeps running, unchanged, until the adapter is applied). Only the input of each trained layer is kept during the forward pass; the backward pass recomputes one layer at a time. Attention keeps the log-sum-exp of each row instead of its weights (flash-style), and the logits are turned into gradients a chunk of rows at a time. Peak memory is the f32 weights, the trained parameters four times (values, two moments, gradients), the inputs of the trained layers and one layer's activations for one micro-batch.
- **Export.** `format: "peft"` (default) writes `adapter_config.json` and `adapter_model.safetensors`; dense deltas are written as exact full-rank factors (`B = ΔW`, `A = I`, scaling 1 through `rank_pattern` / `alpha_pattern`), so both methods load with `applyAdapter`, `--adapter`, and `peft`. `format: "dense"` writes `delta.safetensors`, one `<module>.weight` delta per matrix.

The command-line tool trains from a JSONL file (one `{"ids": [...]}` or `{"text": "..."}` per line, optional `"weights"`) and prints one JSON line per step:

```sh
webslm train HuggingFaceTB/SmolLM2-135M-Instruct --data notes.jsonl --lora 8 --targets q_proj,v_proj \
  --layers 26-29 --steps 200 --batch 8 --lr 1e-3 --warmup 10 --out my-lora/
webslm run HuggingFaceTB/SmolLM2-135M-Instruct "Hi" --adapter my-lora/ --adapter-scale 0.5
webslm train ./poucet --full --layers 4-7 --synthetic 48,256 --batch 48 --steps 5   # step time on random data
```

It also takes `--full`, `--alpha`, `--micro-batch`, `--max-len`, `--weight-decay`, `--schedule`, `--norm-ratio`, `--ce`, `--kl` (a KL term to the base model), `--seed` and `--device` (`auto`: the GPU when there is one). In Rust, `webslm_models::train::Trainer` (`load`, `set_groups`, `step`, `delta`) runs on any backend implementing `webslm_ops::train::TrainBackend` (the CPU and WebGPU backends do).

**Accuracy.** Every backward operation (matmul gradients, RMSNorm, RoPE, causal attention with grouped-query heads, SwiGLU, the token losses, AdamW) is checked against an f64 reference and finite differences, on the CPU and on WebGPU (`webslm_ops::train::conformance`). `scripts/fixtures/make_train_fixtures.py` runs one AdamW step of a tiny random llama in PyTorch 2.15 (`transformers` 5.24.1) in float32, with neoteny's loss (top-k teachers with a tail bucket, the base model as teacher, CE with per-token weights, sequence and token reductions) and its norm bound, for a LoRA case (rank 4 on q, v and the MLP of two layers) and a dense case (k, o and down of two layers, logits teacher, weight decay); `cargo test -p webslm-models --test train` compares:

| Case | Backend | Loss (relative difference) | Gradients (max diff / max value) | Parameters after the step (max diff) |
| --- | --- | --- | --- | --- |
| LoRA | CPU | < 1e-7 | 2.1e-6 | 3.0e-8 |
| LoRA | GPU (Metal) | < 1e-7 | 2.1e-6 | 4.5e-8 |
| Dense | CPU | < 1e-7 | 1.2e-6 | 2.9e-8 |
| Dense | GPU (Metal) | < 1e-7 | 1.1e-6 | 1.8e-8 |

The CPU cases pass in wasm32 too (`cargo xtask test-wasm`). The first AdamW step moves a value by `lr · g / (|g| + eps)`, about `lr · sign(g)`, so the parameters after the step are compared where that is not sensitive to f32 noise in `g`; the few values whose gradient is near `eps` (4 values in the dense case) get a tolerance scaled by that sensitivity. The matrices the norm bound scales back are PyTorch's. A trained delta applied through the adapter path at scale `a ∈ {1, ½, ¼}` gives the logits of a checkpoint holding `W + a·ΔW` (merged and unmerged, LoRA and dense).

**Speed** (Apple M5, 10 CPU cores, `webslm train --synthetic 48,256`: 48 sequences of 256 tokens per step, 12240 predictions, a 30M-parameter Poucet model with hidden size 512, 8 layers and an 8192-token vocabulary):

| Trained | Device | Step | Peak memory (process) |
| --- | --- | --- | --- |
| Layers 4-7 in full (12.8M parameters), CE | GPU (Metal) | 2.45 s | 1.6 GB |
| Layers 4-7 in full, KL to the base model | GPU (Metal) | 2.90 s | 1.7 GB |
| LoRA rank 16 on every projection of every layer (1.3M) | GPU (Metal) | 4.24 s | 1.5 GB |
| Layers 4-7 in full, CE | CPU | 10.3 s | 0.9 GB |

## Generation controls

Stop strings (matched across token boundaries, never emitted in part) and stop token ids, seeded sampling with top-k / top-p / min-p and repetition, presence and frequency penalties, per-token log-probabilities, a thinking budget, loop detection, context shifting, JSON output (a JSON Schema subset, enforced token by token), prefix forking and cancellation, in Rust, TypeScript and the server:

```ts
const answer = await ask("Describe Paris.", {
  schema: { type: "object", properties: { name: { type: "string" } }, required: ["name"] },
});
console.log(JSON.parse(answer).name);
```

```rust
let options = GenerateOptions {
    json: Some(Arc::new(JsonGrammar::from_schema(&schema)?)),
    logprobs: Some(5),
    thinking_budget: Some(ThinkingBudget::new(256)),
    ..GenerateOptions::default()
};
let scores = session.score_continuations(&prefix, &[paris, lyon]).await?; // the prefix runs once
```

See [packages/webslm](packages/webslm/README.md#generation-controls) for the details and the limits of the schema subset.

### Speculative decoding

`speculative` (`--speculative` on `run`, `chat` and `serve`; `GenerateOptions::speculative` in Rust; `speculative` in the JavaScript options) decodes several tokens per forward pass when the answer repeats its context: code edits, extraction, summaries that reuse the prompt's wording, structured output. There is no draft model. An n-gram model over the session's tokens (the prompt, earlier turns and the answer so far, contexts of 1 to 4 tokens) guesses how the latest tokens continue. One forward pass then checks the pending token and the guesses together, and keeps the guesses the model agrees with. A pass over a few positions reads the weights once, like a pass over one, so it costs little more on a GPU.

- **Same output.** Each position is sampled exactly as plain decoding samples it: same penalties, same random draw. The first token that differs from the guess is kept and ends the pass. Greedy decoding gives the same tokens as without speculation. Sampling keeps the model's distribution: this is standard speculative sampling for a draft that proposes one token. With a `seed`, it gives the same tokens as plain decoding with that seed, on the same backend. Tests check token identity on every golden model (SmolLM2, Qwen3, LFM2, LFM3, Qwen3.5) on the CPU and on the GPU, greedy and sampled. They also cover penalties, an int8 KV cache, KV eviction, a second turn, abort and forced tokens.
- **Rollback.** Attention caches drop the positions of rejected guesses. Layers that cannot rewind (LFM2/LFM3 convolutions, Qwen3.5's Gated DeltaNet, sliding-window rings) are copied before the pass. After a rejection, convolution histories and Gated DeltaNet states are restored and their updates run again over the accepted tokens from inputs the pass kept (the convolution inputs and the gates): no projection, attention or MLP runs again, and the state is the one the pass had at that token. Sliding-window rings (LFM3) are restored and the network runs again over the accepted tokens. A pass never crosses the point where an int8 or int4 cache quantizes a group or where `--kv-budget` evicts, so both happen at the same positions as in plain decoding.
- **Width.** `off` (default) decodes one token per pass. `auto` measures what a pass of each width costs on this device and how many guesses the model accepts in this answer, picks the number of guesses that gives the most tokens per second, and guesses nothing when no width pays off. A number from 1 to 15 always guesses up to that many tokens when the n-gram model proposes some.
- **MTP head (Qwen3.5).** Qwen3.5 checkpoints ship a multi-token prediction head: one extra attention layer that reads the model's last hidden state and the next token, and predicts the token after it (the layout of vLLM's `Qwen3_5MultiTokenPredictor`). `mtp` drafts with it, so it guesses free-form text too, where the n-gram model has nothing to copy; `mtp:N` always drafts N tokens. The head is loaded only on request: `--speculative auto` or `mtp` on `run`, `chat` and `serve` (for checkpoints that have one), the load option `mtp: true` in JavaScript, `LoadOptions::mtp` in Rust. Plain loads are unchanged. It costs about 57 MB on Qwen3.5-0.8B in Q8_0: 22 MB for its layer and 36 MB for a copy of the first 32768 rows of the output projection, which the drafts are restricted to (a draft step then costs under 1 ms on Metal instead of 3). Its attention cache adds 4 KiB per position in f32. Memory estimates (`webslm fit`, `fitModel`) count it when asked. `mtp` drafts while the head's confidence in the whole draft stays high, calibrated by the acceptance seen so far, then keeps the prefix that gives the most expected tokens per unit of pass cost. With the head loaded, `auto` uses the n-gram drafts where they pay and the head elsewhere. A rejection only runs the Gated DeltaNet recurrences again (see Rollback), so the head pays on free-form text too: on Qwen3.5-0.8B on Metal, `auto` with the head decodes a free-form answer 1.2x faster than `off` (0.99x without it); see [Performance](#speculative-decoding-1). Tests check the head's logits against a PyTorch reference and token identity against `off` on the CPU and the GPU.
- **Not combined** with `logprobs`, JSON output, logits processors or forced tokens: those steps decode one token at a time.
- **Stats.** `GenerationStats` (`speculative_passes`, `drafted_tokens`, `accepted_tokens`), the JavaScript result (`speculativePasses`, `draftedTokens`, `acceptedTokens`), the `run` summary line, and the server's `usage.completion_tokens_details` report how many guesses were accepted.

Measured speed-ups are in [Performance](#speculative-decoding-1), natively, and [in Chrome](#in-chrome). `off` stays the default because `auto` does not pay on every text. On free-form answers it falls back to plain decoding, but where its guesses are mostly wrong, its tries still cost a few percent (up to 5% on LFM2.5's extraction answer).

## React

```tsx
import { useLLM } from "webslm-react";

const { ask, stream, chat, status, progress } = useLLM();
```

`useModel` and `useChat` cover chat UIs with React state, `useEmbeddings` an encoder's `embed`, `useTranscription` Whisper's `transcribe`. See [packages/webslm-react](packages/webslm-react/README.md).

## AI SDK

`webslm/ai-sdk` plugs webslm into the [AI SDK](https://ai-sdk.dev) (`ai` v7): the model runs in the page or in Node, behind `generateText` and `streamText`, and `webslm.imageModel(id)` behind `generateImage` (see [image generation](#image-generation)).

```ts
import { webslm } from "webslm/ai-sdk";
import { generateText } from "ai";

const { text } = await generateText({ model: webslm("HuggingFaceTB/SmolLM2-360M-Instruct"), prompt: "Hello" });
```

Encoders are embedding models, behind `embed` and `embedMany`: `webslm.embeddingModel("sentence-transformers/all-MiniLM-L6-v2")`; Whisper checkpoints are transcription models, behind `transcribe`: `webslm.transcriptionModel("openai/whisper-tiny")`. Image and video file parts (`image/*` and `video/*`: URLs, bytes or base64) go to vision-language models. Streaming, stop sequences, max tokens, temperature, top-p, top-k, penalties, seed, abort signals, usage, finish reasons, reasoning parts (with a thinking budget per reasoning level), JSON output constrained to its schema and forced single-tool calls are supported. See [packages/webslm](packages/webslm/README.md#ai-sdk). For a server instead, `webslm serve` speaks the OpenAI API: point the AI SDK's `@ai-sdk/openai-compatible` (or any OpenAI client) at `http://127.0.0.1:8080/v1`.

## Frameworks, bundlers and runtimes

Guides, each with a project in [`examples/`](examples) whose end-to-end test runs in CI with SmolLM2-135M, installing the packed npm tarballs:

| Guide | Example | Covers |
| --- | --- | --- |
| [Next.js](docs/nextjs.md) | [`examples/nextjs`](examples/nextjs) | client component (`webslm-react`), route handler streaming from Node, AI SDK `useChat` + `streamText`; Turbopack and webpack, `next dev` and `next build` |
| [Vite](docs/vite.md) | [`examples/vite-vanilla`](examples/vite-vanilla) | TypeScript without a framework; dev server and production build |
| [webpack 5](docs/webpack.md) | [`examples/webpack5`](examples/webpack5) | no configuration needed; dev server and production build |
| [Node servers](docs/node-servers.md) | [`examples/express`](examples/express), [`examples/hono`](examples/hono), [`examples/openai-client`](examples/openai-client) | server-sent events from Express and Hono; the `openai` client against `webslm serve` |
| [Bun](docs/bun.md) | [`examples/bun`](examples/bun) | a plain script |
| [Deno](docs/deno.md) | [`examples/deno`](examples/deno) | `npm:webslm`, no install step |
| [CDN](docs/cdn.md) | [`examples/cdn`](examples/cdn) | a static page importing webslm from jsDelivr (or esm.sh) |

In short: bundlers need no plugin (the worker and the `.wasm` files are found through `new URL(..., import.meta.url)`); Vite needs `optimizeDeps.exclude: ["webslm"]` and `worker.format: "es"`; server bundles must keep webslm external (Next.js: `serverExternalPackages: ["webslm"]`); and pages that send `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp` get the multithreaded CPU build, the others a single-threaded one.

## Advanced API

`load`, `ask`, `stream` and `chat` are built on `loadModel`, `Model` and `Session`, which expose every sampling option, raw completions, `model.session()` for teacher-forced `score`, `step`, logits and hidden states, and sources other than the Hub (`{ files }` held by the page, a custom `{ fetch }` store). `searchModels`, `checkModel`, `fitModel`, `listCachedModels`, `deleteCachedModel` and `cacheUsage` cover the Hub and the cache: `fitModel(repo, { contextLength })` estimates the memory per weight format before downloading (the engine's own estimate, ported to TypeScript) and compares it with `navigator.deviceMemory`, the WebGPU adapter limits, the 4 GiB of WebAssembly and `navigator.storage.estimate()`; `quant: "auto"` loads `q8` unless it does not fit, then `q4`.

```ts
import { loadModel } from "webslm";

const model = await loadModel("HuggingFaceTB/SmolLM2-135M-Instruct", { quant: "q8" });
const answer = model.chat([{ role: "user", content: "Hi!" }], { temperature: 0.7, topP: 0.9 });
for await (const delta of answer) document.body.append(delta);
console.log((await answer.result).tokensPerSecond);
await model.unload();
```

The engine runs in a module Worker in browsers and a `worker_threads` worker in Node. Hub downloads are resumable and SHA-256 checked.

LoRA adapters (PEFT format, from the Hub, files or a custom store) are applied at load or later, swapped and removed without reloading the base model:

```ts
import { load, loadModel } from "webslm";

const llm = await load("HuggingFaceTB/SmolLM2-135M-Instruct", { adapter: "user/my-lora" });
const model = await loadModel("HuggingFaceTB/SmolLM2-135M-Instruct");
await model.applyAdapter("user/nightly-lora", { scale: 0.8 }); // its delta in f32, beside the quantized weights
await model.applyAdapter({ files: { "adapter_config.json": config, "adapter_model.safetensors": weights } }); // swap
await model.removeAdapter(); // the base model again, bit for bit
```

By default (`adapterMode: "unmerged"`) an adapter stays beside the weights and adds its delta in f32 (`y = W·x + s·B(A·x)`, as `peft` computes it): applying or removing one uploads or drops its small f32 factors without reading the base weights again, and `quant: "q8"` with `activations: "f32"` on Q8_0-exact weights gives the logits of `quant: "f32"` with the same adapter bit for bit. `adapterMode: "merged"` merges it into the weights before quantization instead (the base model's decode speed, but the quantization rounds the adapter with the weights): applying or removing it reads the affected base matrices again from the model's source (the cache for Hub models) and re-uploads them. Both work on the CPU and WebGPU; `model.info().lora.mode` says which runs; sessions start over at their next call. In Rust, `LoadOptions::adapter`, `LoadOptions::adapter_mode` (`AdapterMode::Unmerged` or `Merged`) and `LanguageModel::apply_adapter` / `remove_adapter` (with `webslm_core::LoraAdapter::load`) do the same.

## Models

Running today, from safetensors: SmolLM2 (and other Llama-style or Mistral checkpoints), Qwen2, Qwen3, Qwen3.5 (with its vision encoder), LFM2 / LFM2.5, LFM3, and the vision-language models SmolVLM / SmolVLM2 and LFM2-VL / LFM2.5-VL (see [images and video](#images-and-video)); the encoders of [embeddings](#embeddings): BERT / MiniLM, ModernBERT (Ettin, mmBERT) and model2vec; ModernBERT decision heads ([typed decisions](#typed-decisions-system-one)); and Whisper for [speech recognition](#speech-recognition).

| Model | `model_type` | Layers | Thinking | CPU, 1 thread | CPU, 4 threads | WebGPU (Metal) |
| --- | --- | --- | --- | --- | --- | --- |
| SmolLM2-135M-Instruct | `llama` | 30 attention | | 485 / 296 | 915 / 234 | 3,597 / 269 |
| SmolLM2-360M-Instruct | `llama` | 32 attention | | 193 / 117 | 426 / 121 | 1,654 / 152 |
| LFM2.5-350M | `lfm2` | 10 conv, 6 attention | | 225 / 136 | 498 / 160 | 2,352 / 147 |
| Qwen3-0.6B | `qwen3` | 28 attention | on by default | 130 / 70 | 270 / 85 | 1,086 / 92 |
| Qwen3.5-0.8B | `qwen3_5` | 18 Gated DeltaNet, 6 gated attention | when asked | 106 / 54 | 246 / 67 | 1,022 / 85 |
| LFM3-1.7B | `lfm3` | 13 conv, 5 sliding, 6 full attention | on by default | 46 / 24 | 117 / 38 | 492 / 54 |

Tokens per second in Q8_0, prefill / decode (128-token prompt then 64 tokens on the CPU, `cargo xtask bench`; 256 then 64 on the GPU, `examples/throughput.rs`), on an Apple M5 (16 GB), before the performance pass of [Performance](#performance), which makes most of these CPU numbers 1.3 to 2.6 times higher and GPU decode 1.2 to 1.6 times faster.

**Servers.** See [Performance](#performance) for webslm next to llama.cpp on GitHub's 4-vCPU x86_64 and arm64 runners.

**Memory per layer type.** Only full-attention layers keep a cache that grows with the sequence. LFM3's sliding-window layers (window 256) keep the last `2 × 256 - 1` positions in a fixed ring buffer (one batch of up to 256 new positions can be appended and attended at once; longer prefills run in batches of 256), its convolution layers a 6-position history, and Qwen3.5's Gated DeltaNet layers a 3-position convolution history and a `16 × 128 × 128` recurrent state (1 MiB in f32). For LFM3-1.7B and Qwen3.5-0.8B only 6 of 24 layers grow, 24 KiB per position in f32.

**Rewinding.** Attention caches rewind for free. Convolution histories, DeltaNet states and ring buffers cannot be rewound: `truncate` (and a chat whose new prompt diverges inside the cache) recomputes them from the kept tokens, a prefill of that length. Forks and snapshots copy them (`Backend::kv_copy`, `conv_copy`; the DeltaNet state is never modified in place, so a copy shares it until the next step).

**LFM3's partial RoPE.** Full-attention layers rotate half of each head (`partial_rotary_factor: 0.5`): the first 32 of the 64 frequencies keep the progression of the whole 128-wide head and the other 32 are zero (the checkpoint's own `modeling_lfm3.py` and llama.cpp do the same). `transformers` 5.24.1 ignores `partial_rotary_factor` for LFM3; the golden script patches its frequencies to match the checkpoint's code.

## Performance

### Against llama.cpp on servers

The `Bench` workflow (`.github/workflows/bench.yml`, run by hand from the Actions tab) measures `webslm bench` against llama.cpp's `llama-bench` on the same GitHub runner (4 vCPU, x86_64 and arm64): SmolLM2-360M, Qwen3-0.6B and LFM2.5-1.2B in webslm's `q8` (Q8_0), `q4` (`q4_0_16`, webslm's 4-bit default) and `q4_0` against GGUF Q8_0 and Q4_0 converted from the same checkpoints with llama.cpp's own script, at 1 and 4 threads. Its inputs narrow a run to some models, formats or thread counts, or skip llama.cpp; the CPU kernel tests run first on each runner. The tables land in the run's summary and in the `bench-x86_64` / `bench-arm64` artifacts. Latest run:

#### x86_64: AMD EPYC 9V74 80-Core Processor, 4 vCPU (ubuntu-latest), llama.cpp v1.1.0 1715275226

| Model | webslm format | Threads | webslm prefill | webslm decode | llama.cpp type | llama.cpp prefill | llama.cpp decode | prefill ratio | decode ratio |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| LFM2.5-1.2B-Instruct | q8_0 | 1 | 73.4 | 25.4 | Q8_0 | 57.9 | 16.4 | 1.27x | 1.55x |
| LFM2.5-1.2B-Instruct | q8_0 | 4 | 145.9 | 28.4 | Q8_0 | 109.6 | 28.1 | 1.33x | 1.01x |
| LFM2.5-1.2B-Instruct | q4_0_16 | 1 | 94.3 | 39.3 | Q4_0 | 68.7 | 28.6 | 1.37x | 1.37x |
| LFM2.5-1.2B-Instruct | q4_0_16 | 4 | 184.6 | 43.6 | Q4_0 | 147.0 | 49.4 | 1.26x | 0.88x |
| LFM2.5-1.2B-Instruct | q4_0 | 1 | 124.5 | 43.3 | Q4_0 | 68.7 | 28.6 | 1.81x | 1.51x |
| LFM2.5-1.2B-Instruct | q4_0 | 4 | 240.8 | 47.3 | Q4_0 | 147.0 | 49.4 | 1.64x | 0.96x |
| Qwen3-0.6B | q8_0 | 1 | 155.2 | 44.6 | Q8_0 | 118.9 | 31.7 | 1.30x | 1.40x |
| Qwen3-0.6B | q8_0 | 4 | 298.5 | 49.1 | Q8_0 | 226.6 | 51.2 | 1.32x | 0.96x |
| Qwen3-0.6B | q4_0_16 | 1 | 188.2 | 59.5 | Q4_0 | 143.6 | 50.5 | 1.31x | 1.18x |
| Qwen3-0.6B | q4_0_16 | 4 | 374.9 | 66.6 | Q4_0 | 303.4 | 80.8 | 1.24x | 0.82x |
| Qwen3-0.6B | q4_0 | 1 | 247.8 | 62.9 | Q4_0 | 143.6 | 50.5 | 1.73x | 1.25x |
| Qwen3-0.6B | q4_0 | 4 | 469.1 | 71.4 | Q4_0 | 303.4 | 80.8 | 1.55x | 0.88x |
| SmolLM2-360M-Instruct | q8_0 | 1 | 209.4 | 74.7 | Q8_0 | 168.5 | 53.9 | 1.24x | 1.38x |
| SmolLM2-360M-Instruct | q8_0 | 4 | 375.1 | 82.7 | Q8_0 | 318.8 | 83.8 | 1.18x | 0.99x |
| SmolLM2-360M-Instruct | q4_0_16 | 1 | 267.7 | 106.7 | Q4_0 | 205.2 | 80.5 | 1.30x | 1.33x |
| SmolLM2-360M-Instruct | q4_0_16 | 4 | 508.4 | 121.7 | Q4_0 | 428.3 | 130.7 | 1.19x | 0.93x |
| SmolLM2-360M-Instruct | q4_0 | 1 | 344.8 | 116.1 | Q4_0 | 205.2 | 80.5 | 1.68x | 1.44x |
| SmolLM2-360M-Instruct | q4_0 | 4 | 635.5 | 133.6 | Q4_0 | 428.3 | 130.7 | 1.48x | 1.02x |

#### arm64: Neoverse-N2, 4 vCPU (ubuntu-24.04-arm), llama.cpp v1.1.0 1715275226

| Model | webslm format | Threads | webslm prefill | webslm decode | llama.cpp type | llama.cpp prefill | llama.cpp decode | prefill ratio | decode ratio |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| LFM2.5-1.2B-Instruct | q8_0 | 1 | 41.5 | 14.4 | Q8_0 | 56.9 | 14.6 | 0.73x | 0.98x |
| LFM2.5-1.2B-Instruct | q8_0 | 4 | 154.2 | 39.2 | Q8_0 | 228.6 | 51.0 | 0.67x | 0.77x |
| LFM2.5-1.2B-Instruct | q4_0_16 | 1 | 45.9 | 16.1 | Q4_0 | 70.5 | 14.7 | 0.65x | 1.09x |
| LFM2.5-1.2B-Instruct | q4_0_16 | 4 | 172.2 | 49.2 | Q4_0 | 271.4 | 48.1 | 0.63x | 1.02x |
| LFM2.5-1.2B-Instruct | q4_0 | 1 | 62.6 | 19.0 | Q4_0 | 70.5 | 14.7 | 0.89x | 1.29x |
| LFM2.5-1.2B-Instruct | q4_0 | 4 | 233.2 | 66.0 | Q4_0 | 271.4 | 48.1 | 0.86x | 1.37x |
| Qwen3-0.6B | q8_0 | 1 | 86.0 | 25.5 | Q8_0 | 77.5 | 27.5 | 1.11x | 0.93x |
| Qwen3-0.6B | q8_0 | 4 | 309.4 | 81.0 | Q8_0 | 301.9 | 83.4 | 1.03x | 0.97x |
| Qwen3-0.6B | q4_0_16 | 1 | 93.9 | 26.9 | Q4_0 | 85.2 | 23.3 | 1.10x | 1.15x |
| Qwen3-0.6B | q4_0_16 | 4 | 337.6 | 87.0 | Q4_0 | 331.9 | 71.7 | 1.02x | 1.21x |
| Qwen3-0.6B | q4_0 | 1 | 123.1 | 31.1 | Q4_0 | 85.2 | 23.3 | 1.44x | 1.33x |
| Qwen3-0.6B | q4_0 | 4 | 433.8 | 97.7 | Q4_0 | 331.9 | 71.7 | 1.31x | 1.36x |
| SmolLM2-360M-Instruct | q8_0 | 1 | 122.9 | 44.7 | Q8_0 | 122.5 | 45.6 | 1.00x | 0.98x |
| SmolLM2-360M-Instruct | q8_0 | 4 | 422.6 | 128.1 | Q8_0 | 378.9 | 123.2 | 1.12x | 1.04x |
| SmolLM2-360M-Instruct | q4_0_16 | 1 | 133.9 | 46.1 | Q4_0 | 139.0 | 51.2 | 0.96x | 0.90x |
| SmolLM2-360M-Instruct | q4_0_16 | 4 | 477.6 | 120.0 | Q4_0 | 412.3 | 138.7 | 1.16x | 0.87x |
| SmolLM2-360M-Instruct | q4_0 | 1 | 175.3 | 54.1 | Q4_0 | 139.0 | 51.2 | 1.26x | 1.06x |
| SmolLM2-360M-Instruct | q4_0 | 4 | 617.7 | 156.5 | Q4_0 | 412.3 | 138.7 | 1.50x | 1.13x |

Tokens per second: prefill of a 128-token prompt, then 64 decoded tokens (best of 3 runs for webslm, mean of 3 for llama-bench). Ratios above 1 mean webslm is faster. GitHub's `ubuntu-latest` runners are Intel Xeon (AVX-512 VNNI) or AMD EPYC (Zen 3: AVX2 only; Zen 4: AVX-512 VNNI) machines; the CPU is in each table's heading.

Where webslm is behind: `q8` prefill where the matrices are large (LFM2.5-1.2B on arm64, about 0.7x) or the CPU has no VNNI (an AMD EPYC 7763, Zen 3, gave 0.79x to 0.92x in an earlier run of the same code), because Q8 activations are quantized to 14 bits (see [CPU backend](#cpu-backend)), twice the integer work of llama.cpp's 8-bit activations; and 4-bit decode of Qwen3 at 4 threads on x86_64 (0.88x), which is bound by memory bandwidth and reads Qwen3's 151936 x 1024 output matrix in Q8_0 where llama.cpp's Q4_0 file holds it in Q6_K. Four-thread decode varies by about 10% from run to run on these shared runners (LFM2.5 `q8` on arm64 measured 0.93x to 0.97x in the earlier runs).

### What makes the CPU fast

- **Packed weights.** `Q8_0`, `Q4_0` and `Q4_0_16` matrices are repacked once, when they are uploaded, into panels of interleaved rows (the layouts of ggml's `block_q4_0x4` / `block_q4_0x8`): four rows in 8-byte groups on aarch64, eight rows in 4-byte groups on x86_64 and wasm32. An integer dot product instruction then leaves each row's block sum in its own lane (`sdot`, `vpdpbusd`, `relaxed_dot`; SIMD128 widening multiplies), with no horizontal sum per block, and `smmla` multiplies two rows by two activation rows at once. A panel takes exactly the bytes of the rows it holds, so a matrix is repacked in its own buffer, one panel at a time: loading never holds a second copy of it.
- **Matrix products for prefill.** Tiles of 4 weight rows by 8 activation rows (`smmla`) or 8 by 4 (AVX2, AVX-512 VNNI) unpack each weight block once for the whole tile; each thread walks its panels in groups that stay in L2 against every tile, and long rows in chunks whose activations stay in L1.
- **f32 matrix products of several rows.** From three activation rows on (prefill with f32 or dequantized weights, encoders, the scores and outputs of encoder attention), f32 matmuls pack the activation rows into panels of eight and run outer-product register tiles in four passes over the values (NEON, AVX2, SIMD128 and relaxed SIMD), each output summed in the same 16-lane order as one row at a time, so a prefill gives the same bits as decoding its positions one by one: SmolLM2-135M's f32 prefill went from 324 to 482 tokens/s on one Apple M5 core. f32 weights are stored at upload in a lane layout (each 16-value chunk transposed 4 x 4, in place), so that a pass reads together the four lanes it combines and can end with their sum: no lane sum is then kept from one pass to the next, which V8 spills to memory (the skycmd-turn encoder runs 4 to 6% faster with relaxed SIMD). NEON tiles keep the sums until the last pass, which measured faster there; the decode kernels read the same layout.
- **A thread pool built for decode.** Persistent threads spin for half a millisecond after each job before parking, so the matrix products and the attention of each decoder layer start within about a microsecond instead of waking sleeping threads (4-thread decode was barely faster than 1 thread before); the calling thread works too and chunks are claimed from an atomic counter. Activation quantization, row-wise ops and attention (one task per query row and head) are split as well.
- **Exact results.** Every output is still the reference sum of per-block terms in block order, so the results do not depend on the kernel set, the packing or the thread count (`cargo xtask parity` checks native and wasm32 logits bit for bit), and SiLU, softmax and both GELUs use a portable `exp` polynomial that vectorizes and gives the same bits everywhere.

### Apple M5

| Model | Format | Device | Prefill before | Prefill after | Decode before | Decode after |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| SmolLM2-360M | q8_0 | CPU, 1 thread | 180 | 240 | 107 | 149 |
| SmolLM2-360M | q8_0 | CPU, 4 threads | 364 | 613 | 101 | 212 |
| SmolLM2-360M | q8_0 | Metal (GPU) | 1,929 | 1,883 | 137 | 199 |
| SmolLM2-360M | q4_0_16 | CPU, 1 thread | 192 | 296 | 113 | 159 |
| SmolLM2-360M | q4_0_16 | CPU, 4 threads | 295 | 673 | 117 | 241 |
| SmolLM2-360M | q4_0_16 | Metal (GPU) | 1,793 | 1,845 | 137 | 224 |
| SmolLM2-360M | q4_0 | CPU, 1 thread | 234 | 357 | 123 | 182 |
| SmolLM2-360M | q4_0 | CPU, 4 threads | 417 | 913 | 112 | 296 |
| SmolLM2-360M | q4_0 | Metal (GPU) | 1,767 | 1,544 | 137 | 158 |
| Qwen3-0.6B | q8_0 | CPU, 1 thread | 76 | 133 | 49 | 61 |
| Qwen3-0.6B | q8_0 | CPU, 4 threads | 189 | 189 | 57 | 77 |
| Qwen3-0.6B | q8_0 | Metal (GPU) | 1,201 | 1,233 | 89 | 125 |
| Qwen3-0.6B | q4_0_16 | CPU, 1 thread | 121 | 207 | 65 | 92 |
| Qwen3-0.6B | q4_0_16 | CPU, 4 threads | 235 | 552 | 93 | 165 |
| Qwen3-0.6B | q4_0_16 | Metal (GPU) | 1,262 | 1,245 | 97 | 142 |
| Qwen3-0.6B | q4_0 | CPU, 1 thread | 145 | 246 | 69 | 101 |
| Qwen3-0.6B | q4_0 | CPU, 4 threads | 246 | 618 | 86 | 153 |
| Qwen3-0.6B | q4_0 | Metal (GPU) | 1,241 | 1,262 | 90 | 141 |

Tokens per second, best of 3 runs of `webslm bench` (128-token prompt, 64 decoded tokens), before (main at `622a326`) and after this pass, the two builds alternating on each line on a machine with other load (so the absolute numbers are low, and a few lines are noisy). On the GPU (Metal), decode attention runs in one pass for caches up to 512 keys (one workgroup of 256 threads per head, instead of a split pass and a merge pass) and matrix-vector workgroups compute 16 rows; `cargo run --release -p webslm-gpu --example dispatch` measures the cost of one dispatch, the bandwidth of the matrix-vector kernels and decode attention.

### Dispatches per decoded token

At batch 1 every dispatch pays its validation and encoding on the CPU, which costs far more in a browser's WebGPU than natively, so the decode path fuses the small ops between its matrix-vector products:

| Apple M5, Metal, Q8_0 | dispatches / token | CPU µs to record a step | ms per step | decode tok/s |
| --- | ---: | ---: | ---: | ---: |
| SmolLM2-360M | 197 → 165 (−16%) | 128 → 122 | 5.2 → 5.2 | 196 → 194 |
| Qwen3-0.6B | 173 → 145 (−16%) | 126 → 117 | 7.7 → 7.6 | 139 → 136 |
| LFM2.5-350M | 100 → 84 (−16%) | 126 → 66 | 4.6 → 4.2 | 238 → 234 |
| Qwen3.5-0.8B | 208 → 160 (−23%) | 123 → 108 | 9.2 → 9.4 | 111 → 108 |
| LFM3-1.7B | 279 → 172 (−38%) | 139 → 114 | 17.4 → 17.5 | 58 → 58 |

`cargo run --release -p webslm-models --example dispatches -- MODEL_DIR...` (here a development build with the webslm crates at `opt-level = 3`), the build of main and this one alternating, two rounds each: decode tokens per second is the best of 3 greedy answers of 64 tokens, the counts are per decoded token, and the step times (recording the step's dispatches, and the whole step with its top-1 readback) are medians over 64 steps after a 64-token context. Every step is one compute pass and one submission; `--breakdown` lists the dispatches of each kernel.

- **What was fused.** The attention inputs of a decode position (query and key norms, RoPE, the KV-cache write) run inside the one-pass decode attention (`Backend::attend`): one dispatch per attention layer instead of two, and one instead of two for the inputs of a [speculative](#speculative-decoding) pass. A short convolution (LFM2, LFM3, Qwen3.5's DeltaNet) writes its new history in the same kernel, into a second buffer it swaps with the first, so warm steps also stop creating bind groups (LFM2.5: 926 created over 63 steps before, 38 to 62 after; Qwen3.5: 779 before, 94 after, with its DeltaNet state swapping between two buffers the same way). The attention output gate (Qwen3.5, LFM3) runs in the output projection's input (`Backend::sigmoid_mul_matmul`), LFM3's sandwich norms run with their residual add (`Backend::rms_norm_add`) and its SwiGLU in the down projection (`Backend::swiglu_matmul`), and Qwen3.5's DeltaNet output norm with its SiLU gate (`Backend::rms_norm_swiglu`). Every fusion has a conformance test against the ops it replaces (`check_dispatch_fusions`); the goldens, the CPU-against-GPU checks and speculative decoding's token identity pass unchanged.
- **What it changes natively.** Nothing measurable in tokens per second: on Metal a decode step is bound by the GPU's work, and recording it takes 1 to 3% of the step. Fusing cut that recording time by 5 to 48% (most on LFM2.5, whose convolutions also stopped creating bind groups), and the step times and decode speeds stayed within the run-to-run noise of this machine (±3%; a longer run of 128 tokens, 5 answers and 3 rounds gave SmolLM2-360M 188 → 189 and Qwen3.5-0.8B 106 → 105 tok/s). The gain is meant for browsers, where each dispatch costs more on the CPU; [In Chrome](#in-chrome) measures WebGPU in Chromium.
- **Counting them.** `GpuBackend::counters` (dispatches, pipeline and bind-group switches, passes, submissions, bind groups created) and `GpuBackend::kernel_dispatches`, `Backend::dispatches`, and per generation `GenerationStats::decode_dispatches` (`decodeDispatches` in the JavaScript result on WebGPU): the dispatches recorded for the tokens after the first.
- **Not fused yet.** Past 512 cached keys, decode attention still takes three dispatches (inputs, split pass, merge). The convolution and the DeltaNet recurrence still run apart from the projections around them, and LFM3's sandwich norm apart from the next layer's normed projection: these would need more storage bindings than WebGPU guarantees (8 per kernel) or a whole-row reduction in every workgroup of the next matrix-vector product.

### Speculative decoding

| Apple M5, Q8_0, decode tok/s, `off` → `auto` | code edit | extraction | summary | free-form |
| --- | ---: | ---: | ---: | ---: |
| SmolLM2-360M, Metal | 179 → 265 (1.48x) | 171 → 206 (1.20x) | 173 → 181 (1.05x) | 179 → 182 (1.01x) |
| Qwen3-0.6B (no thinking), Metal | 123 → 177 (1.44x) | 120 → 207 (1.72x) | 120 → 120 (1.00x) | 124 → 124 (1.00x) |
| LFM2.5-350M, Metal | 224 → 494 (2.21x) | 223 → 213 (0.95x) | 223 → 310 (1.39x) | 225 → 220 (0.98x) |
| Qwen3.5-0.8B, Metal | 102 → 175 (1.71x) | 103 → 129 (1.25x) | 102 → 143 (1.40x) | 104 → 104 (0.99x) |
| SmolLM2-360M, CPU, 4 threads | 188 → 244 (1.30x) | 180 → 218 (1.21x) | 182 → 202 (1.11x) | 194 → 194 (1.00x) |
| Qwen3-0.6B (no thinking), CPU, 4 threads | 120 → 133 (1.11x) | 119 → 160 (1.34x) | 118 → 125 (1.06x) | 127 → 127 (1.00x) |
| LFM2.5-350M, CPU, 4 threads | 223 → 298 (1.34x) | 217 → 211 (0.98x) | 220 → 244 (1.11x) | 227 → 226 (0.99x) |

`cargo run --release -p webslm-models --example speculative -- --backend gpu|cpu MODEL_DIR` gives 128 greedy tokens of a chat answer per prompt: rename a variable in a function, list the names and emails of a paragraph, summarize a paragraph "reusing its wording", and a short story. It runs one warm-up per mode and checks that every mode gives the same tokens. Decode speed runs from the first token to the last. The machine had other load, and runs vary by a few percent: LFM2.5's free-form `auto` drafted nothing and still reads 0.99x.

- **What a pass costs.** On Metal a pass over 2 / 4 / 8 positions costs 1.2–1.3x / 1.4–1.45x / 1.9–2.3x a decode step (SmolLM2-360M, Qwen3-0.6B, LFM2.5-350M, Qwen3.5-0.8B). Multi-row kernels make this possible: the matrix-vector products, the attention inputs and the split of the fused projections read the weights once for every row. With the tiled prefill kernels, 4 positions cost about 3x and speculation was slower than plain decoding. On 4 CPU threads, 2 positions cost 1.25–1.3x, but 3 cost 1.8–1.9x and 8 cost 3.6–4.1x, so wide windows lose there. `auto` measures this per device and keeps windows short on the CPU.
- **Where it pays.** Answers that copy their context gain the most: code edits gained 1.1–2.2x, and extraction or summaries 0.95–1.7x, depending on how literally the model copies. Free-form text drafts almost nothing, and `auto` then decodes plainly (0.98–1.01x).
- **Hybrid models.** A rejected window on a hybrid model also restores the recurrent layers and runs their updates again over the accepted tokens (LFM3's sliding-window rings run the network again). On LFM2.5's extraction answer, where few guesses are right, this cost 2–5% when the whole network ran again, but its code edit gains the most of all.
- **Fixed widths.** On Metal, `--speculative 7` beats `auto` by 2–13% on code edits, where guesses are mostly right. It loses 4–8% on free-form text, and 12–17% on the CPU. `3` is a safer fixed choice.

**MTP head.** Qwen3.5-0.8B, Apple M5, Metal, Q8_0, 128 greedy tokens, decode tok/s, with accepted / drafted tokens. Add `--mtp` (or an `mtp` mode in `--modes`) to the example to load the head. Two rounds, each speed-up against `off` in the same run (`off`: 90–108 tok/s); `auto` without the head comes from a separate run.

| Metal | code edit | extraction | summary | free-form |
| --- | ---: | ---: | ---: | ---: |
| `auto` (n-gram) | 1.97x (82/103) | 1.36x (46/68) | 1.61x (63/82) | 0.99x (2/14) |
| `mtp` | 1.71–1.77x (92/127) | 1.50–1.54x (83/116) | 1.51–1.53x (80/111) | 1.16–1.19x (52/95) |
| `auto` with the head | 1.84–1.92x (93/130) | 1.73–1.74x (86/116) | 1.64–1.67x (79/113) | 1.17–1.20x (55/104) |
| `mtp`, rejections re-running the network | 1.43–1.54x | 1.38–1.47x | 1.43–1.47x | 0.93–1.01x (24/28) |
| `auto` with the head, same | 1.64–1.67x | 1.36–1.44x | 1.47x | 0.88–0.97x (24/40) |

- **Where the head pays.** Where the answer echoes its context, 70–90% of the head's guesses are accepted. On free-form text about half are, and since a rejection now only runs the Gated DeltaNet recurrences again over the accepted rows (no projection, attention or MLP), the adaptive window drafts more and `mtp` gains 1.16–1.19x there, where re-running the network after each rejection gave 0.93–1.01x. `auto` with the head takes the n-gram drafts where they pay and the head elsewhere: the best or close to it on every prompt, which is why the command-line tool and the server load the head for `auto`.
- **CPU (4 threads).** The CPU's wide passes cost more (see above), and runs on this loaded machine varied by over 20% within one run (`off` 61–92 tok/s), so no CPU numbers are given here; `auto` measures pass costs per device and drafts less where windows do not pay.

[In Chrome](#in-chrome) has the same prompts on WebGPU and the WebAssembly builds in Chromium.

### Node: native and WebAssembly

| Apple M5, Q8_0, prefill / decode tok/s | SmolLM2-135M | SmolLM2-360M |
| --- | ---: | ---: |
| WebAssembly (relaxed SIMD, 1 thread) | 286 / 176 | 103 / 70 |
| native CPU, 1 thread | 677 / 366 | 251 / 155 |
| native CPU, 4 threads | 2,183 / 430 | 807 / 180 |
| native CPU, 10 threads (the default) | 2,596 / 474 | 1,147 / 220 |
| native GPU (Metal) | 3,254 / 357 | 1,392 / 167 |

The `webslm` package in Node 24, `loadModel(repo, { backend, device, quant: "q8", threads })` from the converted-weight cache: a 151-token chat prompt then 64 greedy tokens, best of 3 runs after a warm-up, on a machine with other load. Prefill is the prompt over the time to the first token, decode the tokens after the first one per second, as `GenerationResult` reports them, so they include the hop from the engine's thread to the calling one. `webslm bench` on SmolLM2-360M right after, on the same machine (128-token prompt): decode 120 / 183 / 164 tok/s on 1 / 4 / 10 threads and 193 on Metal, so the native engine in Node decodes as fast as the command-line tool on the CPU (runs vary by about 20% on this loaded machine) and about 15% slower on Metal, where each token also crosses to JavaScript. On one thread the native kernels (NEON with i8mm, packed panels) decode 2.1 to 2.2 times faster than the relaxed SIMD build; on the GPU, decode of these small models is bound by the per-step latency, so the CPU decodes them faster and `device: "auto"` only moves models above 100M parameters to the GPU, where prefill gains most. The WebAssembly `threads` build (up to 8 Web Worker threads, the default in Node without the native engine) was not measured here.

### WebAssembly under Node

| SmolLM2-360M, 1 thread, Node | SIMD128 prefill / decode | relaxed SIMD prefill / decode |
| --- | ---: | ---: |
| `q8` | 72 / 49 | 111 / 76 |
| `q4` (`q4_0_16`) | 79 / 63 | 152 / 95 |
| `q4_0` | 87 / 69 | 168 / 106 |

Tokens per second under Node 24 on the same M5 (`cargo xtask bench`: the `wasm32-wasip1` builds of the `simd` and `relaxed` flavours). Relaxed SIMD's `relaxed_dot` makes the 4-bit formats about 1.9 times and Q8 1.5 times faster than SIMD128; `q4_0` is about 10% faster than `q4` (`q4_0_16`: two scales per 32 values). The `threads` build (Web Workers) and WebGPU are measured in Chromium in [In Chrome](#in-chrome).

The WebAssembly builds repack `Q8_0`, `Q4_0` and `Q4_0_16` weights into panels of eight rows at upload, like x86_64 (the table above predates it):

| SmolLM2-135M, 1 thread, Node | SIMD128 prefill / decode | relaxed SIMD prefill / decode |
| --- | ---: | ---: |
| `q8` | 200 → 207 / 126 → 134 | 274 → 349 / 178 → 203 |
| `q4` (`q4_0_16`) | 227 → 346 / 164 → 187 | 370 → 465 / 214 → 244 |
| `f32` | 297 → 298 / 128 → 126 | 335 → 338 / 129 → 129 |

Tokens per second before and after, 64-token prompt and 32 decoded tokens (`cargo run -p webslm-models --example bench -- speed`, best of 3 runs), median of three runs of each build, alternating. The peak resident memory of a load is unchanged (`q8` 335 MB, `q4` 292 MB, `f32` 764 MB, both flavours): weights are repacked in place.

### In Chrome

Measured in the browser, apart from the native numbers above. `pnpm bench:browser` (Playwright) opens `apps/demo/bench.html` in headless Chromium, which loads each model with `loadModel` (checkpoints from `fixtures/cache/`, served by a local stand-in for the Hub and kept in OPFS like any download) and answers fixed prompts (`fixtures/bench/prompts.json`, the prompts of the native speculative decoding table) greedily, 128 tokens past stop tokens, median of 3 runs after a warm-up. Three configurations: WebGPU (`device: "gpu"`), the `threads` WebAssembly build (`device: "cpu"` on a cross-origin isolated page: 8 Web Worker threads) and the single-threaded `relaxed` build (the same page served without COOP/COEP). Every answer gave the same tokens with and without speculation, and with the prefix cache cold and warm.

Apple M5 (10 cores, 16 GB), macOS 27.2, Chromium 159.0.8154.6 (Playwright 1.65, headless, WebGPU on Metal: `apple metal-3`), 2026-12-04. The machine had other load (load average 4 to 13), and other work kept the GPU 40–52% busy before each WebGPU load: absolute numbers are a little low.

| Model | Weights | Runs on | Prompt tokens | Prefill tok/s | TTFT ms | Decode tok/s | Dispatches / token |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| SmolLM2-135M | q8 | WebGPU | 171 | 2,876 | 59.5 | 206 | 154 |
| SmolLM2-135M | q4 | WebGPU | 171 | 2,953 | 57.9 | 251 | 154 |
| SmolLM2-135M | q8 | wasm `threads`, 8 threads | 171 | 840 | 204 | 187 | – |
| SmolLM2-135M | q4 | wasm `threads`, 8 threads | 171 | 1,299 | 132 | 241 | – |
| SmolLM2-135M | q8 | wasm `relaxed`, 1 thread | 171 | 283 | 603 | 157 | – |
| SmolLM2-135M | q4 | wasm `relaxed`, 1 thread | 171 | 357 | 479 | 177 | – |
| SmolLM2-360M | q8 | WebGPU | 171 | 1,344 | 127 | 141 | 164 |
| SmolLM2-360M | q4 | WebGPU | 171 | 1,363 | 125 | 162 | 164 |
| SmolLM2-360M | q8 | wasm `threads`, 8 threads | 171 | 374 | 457 | 87.7 | – |
| SmolLM2-360M | q4 | wasm `threads`, 8 threads | 171 | 626 | 273 | 107 | – |
| SmolLM2-360M | q8 | wasm `relaxed`, 1 thread | 171 | 108 | 1,579 | 68.1 | – |
| SmolLM2-360M | q4 | wasm `relaxed`, 1 thread | 171 | 157 | 1,088 | 91.1 | – |
| Qwen3-0.6B | q8 | WebGPU | 128 | 1,055 | 121 | 95.4 | 144 |
| Qwen3-0.6B | q4 | WebGPU | 128 | 1,159 | 110 | 121 | 144 |
| Qwen3-0.6B | q8 | wasm `threads`, 8 threads | 128 | 284 | 451 | 55.2 | – |
| Qwen3-0.6B | q4 | wasm `threads`, 8 threads | 128 | 435 | 294 | 71.4 | – |
| Qwen3-0.6B | q8 | wasm `relaxed`, 1 thread | 128 | 80.8 | 1,584 | 44.5 | – |
| Qwen3-0.6B | q4 | wasm `relaxed`, 1 thread | 128 | 130 | 982 | 62.8 | – |
| LFM2.5-350M | q8 | WebGPU | 134 | 1,991 | 67.3 | 224 | 84.0 |
| LFM2.5-350M | q4 | WebGPU | 134 | 2,092 | 64.0 | 235 | 84.0 |
| LFM2.5-350M | q8 | wasm `threads`, 8 threads | 134 | 559 | 240 | 131 | – |
| LFM2.5-350M | q4 | wasm `threads`, 8 threads | 134 | 822 | 163 | 157 | – |
| LFM2.5-350M | q8 | wasm `relaxed`, 1 thread | 134 | 153 | 878 | 97.3 | – |
| LFM2.5-350M | q4 | wasm `relaxed`, 1 thread | 134 | 220 | 610 | 125 | – |
| Qwen3.5-0.8B | q8 | WebGPU | 129 | 831 | 155 | 91.0 | 178 |
| Qwen3.5-0.8B | q4 | WebGPU | 129 | 884 | 146 | 100 | 178 |
| Qwen3.5-0.8B | q8 | wasm `threads`, 8 threads | 129 | 264 | 488 | 58.3 | – |
| Qwen3.5-0.8B | q4 | wasm `threads`, 8 threads | 129 | 378 | 341 | 69.6 | – |
| Qwen3.5-0.8B | q8 | wasm `relaxed`, 1 thread | 129 | 76.3 | 1,690 | 40.5 | – |
| Qwen3.5-0.8B | q4 | wasm `relaxed`, 1 thread | 129 | 89.8 | 1,437 | 41.5 | – |

The `extract` prompt (128 to 171 tokens with the chat template) with speculation off. Prefill is the prompt over the time to the first token (TTFT), decode the tokens after the first per second, as `GenerationResult` reports them; dispatches per decoded token from `decodeDispatches`.

- **WebGPU or the CPU.** WebGPU prefills 2.2 to 3.7 times faster than the `threads` build (SmolLM2-360M `q8`: 1,344 against 374 tok/s) and decodes 1.4 to 1.7 times faster, except on SmolLM2-135M, where the 8-thread build decodes about as fast (187 against 206 tok/s in `q8`): the reason `device: "auto"` keeps models under 100M parameters on the CPU.
- **Threads.** The `threads` build prefills 3 to 4.2 times faster than one thread and decodes 1.1 to 1.7 times faster: decode is bound by memory bandwidth.
- **Against native Metal.** WebGPU decode in Chrome reaches 70 to 96% of the native decode of the same models on Metal ([Dispatches per decoded token](#dispatches-per-decoded-token): 194, 136, 234 and 108 tok/s in `q8`): LFM2.5-350M, with the fewest dispatches per token (84), loses the least; SmolLM2-360M and Qwen3-0.6B, with 144 to 164, about 30%, the cost of validating and encoding each dispatch in the browser. Qwen3.5-0.8B recorded 178 dispatches per token in Chrome in this run, against 160 natively: its Gated DeltaNet gate `a` starts 16 values after the gate `b` in the fused projection, an offset that WebGPU's 256-byte storage alignment cannot bind, so each of the 18 layers copied it out. Both gates are now read from one binding (`Backend::gated_delta_net_packed`), and a later run records 160 in Chrome too (107 tok/s decode in `q8`, with the GPU 86–94% busy with other work).
- **`q4`.** 4-bit weights decode 5 to 27% faster than `q8` on WebGPU and 13 to 41% faster on the CPU builds (less memory to read), except Qwen3.5 on one thread (2%).

**Speculative decoding** (`q8`, `speculative: "auto"`; `mtp` loads Qwen3.5's head with `mtp: true`):

| Model | Weights | Runs on | Mode | code | extract | free |
| --- | --- | --- | --- | ---: | ---: | ---: |
| SmolLM2-135M | q8 | WebGPU | `auto` | 243 → 289 (1.19x), 42/76 | 206 → 650 (3.15x), 105/114 | 229 → 235 (1.03x), 1/6 |
| SmolLM2-135M | q8 | wasm `threads`, 8 threads | `auto` | 191 → 191 (1.00x), 9/18 | 187 → 261 (1.39x), 83/92 | 208 → 208 (1.00x), 0/0 |
| SmolLM2-135M | q8 | wasm `relaxed`, 1 thread | `auto` | 168 → 161 (0.96x), 12/17 | 157 → 159 (1.02x), 71/79 | 158 → 159 (1.00x), 0/0 |
| SmolLM2-360M | q8 | WebGPU | `auto` | 142 → 198 (1.40x), 49/77 | 141 → 191 (1.36x), 46/90 | 149 → 149 (1.00x), 1/10 |
| SmolLM2-360M | q8 | wasm `threads`, 8 threads | `auto` | 93.4 → 92.4 (0.99x), 32/51 | 87.7 → 90.8 (1.04x), 38/75 | 84.2 → 87.5 (1.04x), 0/0 |
| SmolLM2-360M | q8 | wasm `relaxed`, 1 thread | `auto` | 70.3 → 73.6 (1.05x), 31/37 | 68.1 → 72.7 (1.07x), 7/10 | 82.1 → 83.5 (1.02x), 0/0 |
| Qwen3-0.6B | q8 | WebGPU | `auto` | 93.6 → 160 (1.70x), 60/83 | 95.4 → 185 (1.94x), 79/117 | 95.6 → 98.7 (1.03x), 4/20 |
| Qwen3-0.6B | q8 | wasm `threads`, 8 threads | `auto` | 57.9 → 75.5 (1.30x), 56/82 | 55.2 → 85.1 (1.54x), 65/87 | 65.0 → 64.7 (1.00x), 3/9 |
| Qwen3-0.6B | q8 | wasm `relaxed`, 1 thread | `auto` | 48.0 → 47.8 (1.00x), 12/19 | 44.5 → 49.7 (1.12x), 46/51 | 52.3 → 49.6 (0.95x), 0/0 |
| LFM2.5-350M | q8 | WebGPU | `auto` | 222 → 518 (2.34x), 92/104 | 224 → 210 (0.94x), 2/21 | 223 → 214 (0.96x), 2/15 |
| LFM2.5-350M | q8 | wasm `threads`, 8 threads | `auto` | 133 → 181 (1.36x), 62/71 | 131 → 135 (1.03x), 6/6 | 134 → 133 (1.00x), 0/0 |
| LFM2.5-350M | q8 | wasm `relaxed`, 1 thread | `auto` | 95.6 → 112 (1.17x), 50/51 | 97.3 → 98.6 (1.01x), 5/5 | 98.2 → 97.5 (0.99x), 0/0 |
| Qwen3.5-0.8B | q8 | WebGPU | `auto` | 89.1 → 170 (1.91x), 80/100 | 91.0 → 117 (1.28x), 46/69 | 90.8 → 88.1 (0.97x), 2/15 |
| Qwen3.5-0.8B | q8 | WebGPU | `mtp` | 89.1 → 153 (1.72x), 89/104 | 91.0 → 141 (1.55x), 81/103 | 90.8 → 100 (1.11x), 30/35 |
| Qwen3.5-0.8B | q8 | wasm `threads`, 8 threads | `auto` | 60.3 → 80.4 (1.33x), 74/91 | 58.3 → 61.5 (1.06x), 13/15 | 57.7 → 58.5 (1.01x), 0/0 |
| Qwen3.5-0.8B | q8 | wasm `threads`, 8 threads | `mtp` | 60.3 → 75.4 (1.25x), 84/96 | 58.3 → 65.2 (1.12x), 69/82 | 57.7 → 59.2 (1.03x), 15/17 |
| Qwen3.5-0.8B | q8 | wasm `relaxed`, 1 thread | `auto` | 40.0 → 39.8 (1.00x), 38/46 | 40.5 → 39.4 (0.97x), 6/8 | 39.8 → 39.4 (0.99x), 0/0 |
| Qwen3.5-0.8B | q8 | wasm `relaxed`, 1 thread | `mtp` | 40.0 → 36.1 (0.90x), 67/69 | 40.5 → 34.4 (0.85x), 58/63 | 39.8 → 31.2 (0.78x), 13/14 |

Decode tok/s with `off` → with the mode (speed-up), then accepted / drafted tokens (medians of 3).

- **WebGPU** gains the most, as natively: a pass over a few positions costs little more than one. Answers that copy their context gain 1.2 to 3.2 times (SmolLM2-135M's extraction, 105 of 114 guesses accepted, decodes at 650 tok/s), except LFM2.5's extraction (0.94x: few guesses are right, as natively); free-form text stays within 4%. The MTP head pays on free-form text here (1.11x, 30 of 35 guesses accepted) and beats the n-gram drafts on extraction (1.55x against 1.28x). Since a rejection only replays the Gated DeltaNet recurrences instead of the whole network, a later run (2 runs, GPU 86–94% busy with other work) gave `mtp` 1.74x on code, 1.44x on extraction and 1.17x on free-form text (54 of 96 guesses accepted, the adaptive window now drafting more), and `auto` 2.00x, 1.41x and 0.99x.
- **The `threads` build** gains up to 1.5x (Qwen3-0.6B's extraction) where many guesses are right; a wider pass costs more on the CPU, so `auto` keeps windows short.
- **One thread** gains at most 1.17x (LFM2.5's code edit): a pass over several positions costs nearly as many times one on a single core. `mtp` loses 10 to 22% there (the head's draft steps and the Gated DeltaNet re-runs after a rejection): leave it off on single-threaded pages. `q4` gives the same picture (full tables in the benchmark's report).

**Prefix cache on OPFS** (`prefixCache: true`; a system prompt of about 600 tokens and a short question, 32 tokens generated):

| Model | Weights | Runs on | Prompt tokens | Restored | Cold TTFT ms | Warm TTFT ms | Speed-up |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| SmolLM2-135M | q8 | WebGPU | 650 | 640 | 418 | 63.6 | 6.57x |
| SmolLM2-135M | q8 | wasm `threads`, 8 threads | 650 | 640 | 925 | 67.0 | 13.79x |
| SmolLM2-135M | q8 | wasm `relaxed`, 1 thread | 650 | 640 | 3,336 | 111 | 29.97x |
| SmolLM2-360M | q8 | WebGPU | 650 | 640 | 807 | 114 | 7.05x |
| SmolLM2-360M | q8 | wasm `threads`, 8 threads | 650 | 640 | 1,994 | 115 | 17.29x |
| SmolLM2-360M | q8 | wasm `relaxed`, 1 thread | 650 | 640 | 6,881 | 196 | 35.04x |
| Qwen3-0.6B | q8 | WebGPU | 622 | 576 | 921 | 240 | 3.83x |
| Qwen3-0.6B | q8 | wasm `threads`, 8 threads | 622 | 576 | 2,788 | 356 | 7.84x |
| Qwen3-0.6B | q8 | wasm `relaxed`, 1 thread | 622 | 576 | 8,023 | 809 | 9.92x |
| LFM2.5-350M | q8 | WebGPU | 639 | 576 | 336 | 62.3 | 5.40x |
| LFM2.5-350M | q8 | wasm `threads`, 8 threads | 639 | 576 | 1,163 | 142 | 8.17x |
| LFM2.5-350M | q8 | wasm `relaxed`, 1 thread | 639 | 576 | 4,353 | 466 | 9.34x |
| Qwen3.5-0.8B | q8 | WebGPU | 627 | 576 | 698 | 123 | 5.66x |
| Qwen3.5-0.8B | q8 | wasm `threads`, 8 threads | 627 | 576 | 2,331 | 248 | 9.41x |
| Qwen3.5-0.8B | q8 | wasm `relaxed`, 1 thread | 627 | 576 | 10,108 | 885 | 11.42x |

Cold: after `clearPrefixCache()`, the prompt is computed and its blocks stored in OPFS. Warm: an empty session (`reset()`) reads the longest stored prefix back from OPFS. A warm answer starts 3.8 to 7 times sooner on WebGPU and 8 to 35 times sooner on the CPU builds, where computing the prompt costs the most. States are stored at multiples of 64 tokens: SmolLM2 restores 640 of its 650 tokens, Qwen3, LFM2.5 and Qwen3.5 576 of their 622 to 639, and compute the other 46 to 63, which takes most of their warm time on the CPU.

`pnpm bench:browser --models smollm2-135m,qwen3.5-0.8b --configs webgpu,wasm-threads,wasm --quants q8,q4 --speculative off,auto --runs 3` narrows or widens the matrix (it writes a Markdown report and the raw JSON to `apps/demo/bench-results/`; `node apps/demo/bench/report.mjs a.json b.json` merges runs). On macOS it reads the GPU's utilization before each WebGPU load (`--gpu-idle 20` waits until it is below 20%): with another process keeping the GPU fully busy, WebGPU decode fell from about 230 to 5 tok/s in a first attempt. The `Bench` workflow (`browser` input) runs the WebAssembly part on a GitHub runner, which has no GPU.

## Architecture

```text
apps/demo            Vite + React demo (chat with copy and retry, model search, storage), deployed to GitHub Pages
packages/webslm      npm package: engine in a Web Worker, typed TS API
packages/webslm-react  npm package: React hooks
crates/webslm-wasm   wasm-bindgen entry point, built into packages/webslm/wasm/
crates/webslm-node   Node-API addon (napi-rs), attached to each release, downloaded by webslm in Node
crates/webslm-bindings  what both JavaScript bindings share: options, error codes, info, generation loop
crates/webslm-native native loading shared by the CLI and the addon: device rules, memory fit, weight cache
crates/webslm-models model architectures, written once against the Backend trait
crates/webslm-gpu    WebGPU backend (wgpu + WGSL kernels)
crates/webslm-cpu    CPU backend: scalar, NEON, AVX2, wasm SIMD128 / relaxed SIMD kernels, its own thread pool
crates/webslm-ops    Backend trait: the op set every backend implements
crates/webslm-core   checkpoints, config.json, tokenizer, chat templates, sampling, quantization
crates/webslm-hub    native Hugging Face client: resolve, search, verified resumable downloads, cache
crates/webslm-cli    the `webslm` command-line tool and OpenAI-compatible server
xtask                build automation (`cargo xtask build-wasm`, `fixtures`, `test-wasm`, `parity`, `bench`)
```

The engine runs in a Web Worker. `device: "auto"` (the default) runs models above ~100M parameters on WebGPU when an adapter is available and smaller ones on the CPU backend, and falls back to the CPU when the model does not fit in GPU memory; `"webgpu"` falls back to the CPU, with the reason in `ModelInfo.deviceNote`, when no GPU device can be created, and otherwise reports a model that does not fit with the error code `GPU_OUT_OF_MEMORY` (a lost device: `GPU_DEVICE_LOST`).

## WebGPU backend

The WebGPU backend (`crates/webslm-gpu`, on `wgpu`: the browser's WebGPU, natively Metal, Vulkan or DX12) runs the same model code as the CPU backend. Ops record compute passes into one command encoder and only reading a result submits; greedy and top-k sampling pick the next token on the GPU, so a decode step reads back a few bytes instead of the vocabulary's logits. Weights stay in their load format (f32, f16, bf16, Q8_0 and the 4-bit formats) and are decoded in registers by the WGSL kernels, which accumulate in f32; matrices larger than one storage binding (Qwen3's 151936 x 1024 embedding) are split by rows. Decode uses matrix-vector kernels fused with the RMSNorm before them, the residual add after them and the SwiGLU or attention output gate of their input, a single projection for query, key and value (and for gate and up), one kernel for a position's attention (head norms, RoPE, the KV-cache write and one-pass attention over caches up to 512 keys; split-K flash attention past that), convolutions that update their history in the same kernel, and norms fused with the residual add or SiLU gate after them, so a decoded token costs 5 to 7 dispatches per layer ([dispatches per decoded token](#dispatches-per-decoded-token)). Passes over 2 to 8 positions ([speculative](#speculative-decoding) verification, short prompts) use the same fusions in kernels that read the weights once for every row. Longer prefills use tiled matrix products. On an Apple M5 (Metal), Qwen3-0.6B in Q8 prefills about 1,200 tokens/s and decodes about 125 tokens/s (90 before the one-pass decode attention of [Performance](#performance)); in Chrome, about 80 tokens/s (measured before that change).

WebGPU reports errors after the call that caused them, and an allocation that does not fit hands back a buffer whose reads return zeros. The backend wraps allocations, uploads, submissions and readbacks in out-of-memory and validation error scopes and installs the device's uncaptured-error handler and lost callback; the first error is kept and every later read returns it (`GpuError::OutOfMemory`, `DeviceLost`, `Validation`). Natively a scope resolves at once and the failing call returns the error; in the browser the next read does, and loading ends with `Backend::synchronize`, so a model that does not fit fails to load. `Backend::memory_limits` gives loaders the budget and the largest buffer to check their estimate (`webslm_models::memory`) against before uploading.

## CPU backend

The CPU kernels come in one set per instruction set, chosen once at startup: NEON (with `dotprod`, and `i8mm` for prompt processing) and AVX2 (with AVX-VNNI or AVX-512 VNNI) natively, detected at run time; SIMD128 and relaxed SIMD in WebAssembly; a portable scalar set that defines the results. Quantized weights are multiplied against activations quantized once per matmul (14-bit for Q8, 8-bit for every 4-bit format: `q4`, `q4_0`, `q4_1`, `q4_k`) with exact integer dot products, so Q8 keeps the accuracy of f32 activations.

**f32 activations for quantized weights.** `loadModel(..., { quant: "q8", activations: "f32" })` (`--activations f32` in the CLI, `LoadOptions::activations = Activations::F32` in Rust) keeps the activations in f32: the weight blocks are dequantized (`d · q` in f32, as ggml's reference does; for decode, Q8_0 blocks are dequantized in registers inside the f32 tiles) and multiplied with the f32 kernels, in the f32 evaluation order (fixed 16-lane order without fused multiply-adds in deterministic mode, so bit-identical across kernel sets and targets there too). On a checkpoint whose matrices already hold exact Q8_0 values (a Q8_0 model dequantized to f32 safetensors), `q8` then gives the logits of `quant: "f32"` bit for bit, with a quarter of the memory, where quantized activations move them by a few 1e-2 (SmolLM2-135M made Q8_0-exact, every prompt position of its golden cases: max |Δlogit| 0 against up to 4.3e-2 natively, 0 against 2.4e-2 in Node; golden test `smollm2_q8_f32_activations_match_f32`, `test/activations-wasm.test.ts`). The 4-bit formats accept it too. It costs speed on the CPU, mostly in decode:

| SmolLM2-135M, 1 thread, Apple M5 | q8 | q8, f32 activations | f32 |
| --- | --- | --- | --- |
| native (NEON i8mm), prefill / decode tok/s | 487 / 298 | 299 / 93 | 303 / 121 |
| Node, relaxed SIMD build, prefill / decode tok/s | 263 / 165 | 272 / 89 | 280 / 116 |

WebGPU always multiplies dequantized weights by f32 activations, so the option changes nothing there (`ModelInfo.activations` reports `"f32"`; on Q8_0-exact SmolLM2 its `q8` logits equal its `f32` ones).

The `webslm` package ships three WebAssembly builds and picks one at run time (`model.info().cpu` reports it):

| build | needs | threads |
| --- | --- | --- |
| `threads` | relaxed SIMD and `SharedArrayBuffer`: a cross-origin isolated page (COOP/COEP; the demo uses [coi-serviceworker](https://github.com/gzuidhof/coi-serviceworker) on GitHub Pages), or Node | a pool of Web Workers, one per core up to 8 (`threads` load option) |
| `relaxed` | relaxed SIMD | 1 |
| `simd` | SIMD128 | 1 |

**Deterministic mode.** `loadModel(..., { deterministic: true })` (and `LoadOptions::deterministic` in Rust) selects kernels whose evaluation order and rounding are the same on every instruction set: dot products in a fixed 16-lane order with a fixed pairwise combination, multiplies and adds rounded separately (no fused multiply-add), exact integer arithmetic for quantized weights, and transcendental functions in plain IEEE arithmetic (`libm`, and a portable `exp` for SiLU and softmax). For the same weights, prompt and options, the logits are then bit-identical natively (x86_64, aarch64, any thread count) and in every WebAssembly build. Without it, results are still independent of the thread count, but fused multiply-adds (NEON, AVX2, relaxed SIMD) change the last bits of f32 dot products between machines. The cost is only on f32, f16 and bf16 weights (and attention), where fused multiply-adds are given up; quantized matmuls run the same kernels in both modes. WebGPU results are not covered.

## Build locally

Requirements: Rust (the toolchain in `rust-toolchain.toml` is installed automatically by rustup), the `wasm-bindgen` CLI matching the `wasm-bindgen` crate pinned in `Cargo.toml`, Node.js 22.12+ and pnpm (via `corepack enable`). `wasm-opt` from [binaryen](https://github.com/WebAssembly/binaryen) is optional and used for release builds when found.

```sh
cargo install --locked wasm-bindgen-cli --version 0.2.128
pnpm install && pnpm build:wasm && pnpm dev
```

The `threads` build needs a pinned nightly toolchain with `rust-src` (installed on first use). Without it, build the single-threaded ones only: `cargo xtask build-wasm --release --flavours simd,relaxed`, then `pnpm --filter webslm build`, which writes a placeholder module for each flavour that was not built (`simd` is required), so the package compiles and Vite, webpack and Turbopack bundle it as usual. At run time the automatic choice skips a missing build (`threads`, then `relaxed`, then `simd`) and says so in `ModelInfo.cpu.flavourNote`; asking for it (`wasmFlavour: "threads"`) fails with `UNSUPPORTED_DEVICE`, naming the command that builds it. Packing or publishing the package (`prepack`) checks that all three builds are real and fails otherwise.

Other commands:

```sh
pnpm build        # wasm + all packages + demo
pnpm test         # vitest in every package (wasm smoke and Node script tests run after a build, with fixtures)
pnpm --filter demo test:e2e   # Playwright: the built demo loads SmolLM2 from fixtures/cache
pnpm bench:browser            # the browser benchmark in headless Chromium (see Performance)
node examples/scripts/pack.mjs && pnpm --dir examples install && pnpm --dir examples test   # the examples, one at a time
pnpm typecheck    # tsc --noEmit in every package (run after a build)
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
```

### Run a model natively

```sh
cargo run -p webslm-cli --release -- run HuggingFaceTB/SmolLM2-135M-Instruct "Write a haiku about the sea."
cargo xtask fixtures --download-only   # every golden checkpoint into fixtures/cache/ (needs uv; --models smollm2,lfm3,qwen35... for a subset)
cargo run -p webslm-cli --release -- run fixtures/cache/HuggingFaceTB__SmolLM2-135M-Instruct "Hi" --quant f32
```

The earlier development syntax, `--model <dir> --prompt <text> [--format q8]`, still works and maps to `run`.

### CPU kernel checks

```sh
cargo xtask test-wasm   # core, ops, CPU kernels and golden tests built for wasm32-wasip1 (SIMD128, relaxed SIMD), run under Node
cargo xtask parity      # deterministic logits of SmolLM2 (f32, q8, q8 with f32 activations, q4): every native kernel set and wasm build, bit for bit
cargo xtask bench       # prefill and decode tokens/s natively (1 and 4 threads) and in wasm under Node
cargo xtask bench --speculative off,auto,mtp --prefix-cache   # plus speculative decoding on fixed chat prompts and the prefix KV cache, cold and warm
WEBSLM_CPU_KERNELS=scalar cargo test --release -p webslm-models --test golden   # force a kernel set natively
```

### Golden tests

`cargo xtask fixtures` downloads the reference checkpoints and regenerates `fixtures/golden/*.json` with `transformers` in float32 (rendered prompt, token ids, top-20 logits, per-position argmax, a few hidden states, 32 greedy tokens). LFM3 and Qwen3.5 also get a prompt of 700 to 1,100 tokens, so that sliding windows slide, ring buffers wrap and DeltaNet states run long; their multi-turn prompt switches thinking (off for LFM3, on for Qwen3.5). LFM3-1.7B is kept in bfloat16 and run in float32 one module at a time, which gives the float32 results with half the memory. `cargo test --release -p webslm-models --test golden -- --nocapture` compares the engine against them; tests whose checkpoint is not downloaded are skipped. The LoRA goldens (`smollm2_lora`, `smollm2_lora_b`) hold the outputs of `peft`'s `PeftModel` with random adapters that the script saves, from a fixed seed, under `fixtures/cache/adapters/`; `lora_swap_and_remove` applies, swaps and removes them on a loaded model, unmerged and merged, and requires the base logits back bit for bit, in f32, Q8_0 and Q4 on the CPU and on WebGPU; `smollm2_lora_q8_f32_activations_match_f32*` require, on SmolLM2's matrices made Q8_0-exact, the logits of f32 weights with the same unmerged adapter from Q8_0 with f32 activations, bit for bit. CI runs the SmolLM2 and LoRA tests, and the `webslm serve` integration tests (`cargo test --release -p webslm-cli --test serve`), which start a server on SmolLM2-135M and check its greedy answers against the engine.

### Releases

Releases are cut by [semantic-release](https://github.com/semantic-release/semantic-release) on every push to `main` (`.github/workflows/semantic-release.yml`, configured in `.releaserc.json`). Pull requests are squash-merged and their titles are [conventional commits](https://www.conventionalcommits.org/) (checked by `.github/workflows/pr-title.yml`); the commits since the last `v*` tag decide the version: `fix:` and `perf:` a patch, `feat:` a minor, `feat!:` or a `BREAKING CHANGE:` footer a major, anything else no release. The Rust crates, both npm packages and the CLI share one version. A release:

- sets it in `Cargo.toml`, `Cargo.lock`, `packages/webslm`, `packages/webslm-react` (and its peer range on `webslm`) and the docs that pin it (`scripts/release/bump-version.mjs`), commits that as `chore(release): x.y.z` and tags `vx.y.z`;
- **GitHub Release**: writes the release notes from the commits, in a draft;
- **binaries, Node addons and Docker**: calls `.github/workflows/release.yml`, which builds `webslm` for `aarch64-apple-darwin`, `x86_64-apple-darwin`, `x86_64-unknown-linux-gnu`, `aarch64-unknown-linux-gnu`, `x86_64-unknown-linux-musl` and `aarch64-unknown-linux-musl` (named `webslm-<target>`) and, through `.github/workflows/native.yml`, the Node-API addon for `darwin-arm64`, `darwin-x64`, `linux-x64-gnu`, `linux-arm64-gnu` (glibc 2.28 and later), `linux-x64-musl`, `linux-arm64-musl` and `win32-x64-msvc` (`webslm-node-<version>-<platform>.node.gz`, which `webslm` downloads in Node), attaches them with `SHA256SUMS` to the draft, publishes it as the latest release, and pushes `ghcr.io/maxgfr/webslm:<version>` and `:latest` (static, CPU) and `:<version>-vulkan` and `:vulkan` (Ubuntu 24.04 with the Vulkan loader and Mesa, `Dockerfile.vulkan`) for linux/amd64 and linux/arm64;
- **npm**, once those assets are on the release: writes `native-manifest.json` (their SHA-256) into `webslm`, builds the three WebAssembly flavours and both packages, and publishes [`webslm`](https://www.npmjs.com/package/webslm) and [`webslm-react`](https://www.npmjs.com/package/webslm-react) with provenance, through npm trusted publishing (no token);
- **Homebrew**: the formula in [maxgfr/homebrew-tap](https://github.com/maxgfr/homebrew-tap) follows the latest release with a daily workflow (`update-webslm`, which can also be run by hand).

`docker build .` compiles the image from source (`docker build -f Dockerfile.vulkan .` the GPU one).

## License

[MIT](LICENSE). Some kernels and model logic will be adapted from [huggingface/candle](https://github.com/huggingface/candle); see [THIRD_PARTY.md](THIRD_PARTY.md).
