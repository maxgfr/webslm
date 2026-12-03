# Third-party code

webslm is released under the MIT License (see [LICENSE](LICENSE)). It adapts
or redistributes code from the projects below, whose licenses and copyright
notices are preserved.

## huggingface/candle

- Source: <https://github.com/huggingface/candle>
- License: MIT OR Apache-2.0 (used here under MIT)
- Copyright: the candle authors

Some compute kernels (quantized matmul, normalization, RoPE, attention) and
model logic (architecture definitions, weight-name mappings, configuration
handling) will be adapted from candle. Every file containing adapted code
states it in a header comment that names the upstream file, for example:

```rust
// Adapted from huggingface/candle (candle-transformers/src/models/qwen3.rs),
// licensed under MIT OR Apache-2.0. See THIRD_PARTY.md.
```

When adding adapted code, keep that header and list the upstream files below.

| webslm file | Upstream file |
| ----------- | ------------- |
| `crates/webslm-models/src/blocks.rs` | `candle-transformers/src/models/lfm2.rs` (short convolution, conv state, attention with q/k norms), `qwen3.rs`, `llama.rs` |
| `crates/webslm-models/src/text.rs` | `candle-transformers/src/models/lfm2.rs` (LFM2 weight names, final `embedding_norm`, tied head), `llama.rs` |
| `crates/webslm-cpu/src/kernels/wasm.rs` | `candle-core/src/quantized/simd128.rs` (SIMD128 quantized dot products: nibble unpacking, widening multiply-adds) |
| `crates/webslm-models/src/vision/tower.rs` | `candle-transformers/src/models/siglip.rs` (SigLIP embeddings, encoder layers, weight names), `qwen2_5_vl` (vision rotary embeddings) |
| `crates/webslm-models/src/encoder/bert.rs` | `candle-transformers/src/models/bert.rs` (BERT embeddings, post-norm encoder layers, weight names) |
| `crates/webslm-models/src/diffusion/clip.rs` | `candle-transformers/src/models/stable_diffusion/clip.rs` (CLIP text encoder) |
| `crates/webslm-models/src/diffusion/unet.rs` | `candle-transformers/src/models/stable_diffusion/unet_2d.rs`, `unet_2d_blocks.rs` (UNet blocks, weight names) |
| `crates/webslm-models/src/diffusion/layers.rs` | `candle-transformers/src/models/stable_diffusion/resnet.rs`, `attention.rs` (ResNet blocks, spatial transformers) |
| `crates/webslm-models/src/diffusion/autoencoder.rs` | `candle-transformers/src/models/stable_diffusion/vae.rs` (KL decoder) |

## ggml

- Source: <https://github.com/ggml-org/ggml> (also vendored by llama.cpp)
- License: MIT
- Copyright: the ggml authors

`crates/webslm-core/src/quant.rs` follows ggml's `Q8_0`, `Q4_0`, `Q4_1` and
`Q4_K` block layouts and reference quantization rules
(`quantize_row_q8_0_ref`, `quantize_row_q4_0_ref`, `quantize_row_q4_1_ref`,
`quantize_row_q4_K_ref` with `make_qkx2_quants`, `get_scale_min_k4`,
`nearest_int`) so weights quantized by webslm match llama.cpp's.

The WGSL kernels of `crates/webslm-gpu/src/shaders/` follow the structure
of ggml's WebGPU backend (`ggml/src/ggml-webgpu/wgsl-shaders/`): no code is
copied verbatim, but the kernels named below adapt its designs and carry a
header saying so.

| webslm file | Upstream file |
| ----------- | ------------- |
| `crates/webslm-gpu/src/shaders/matvec.wgsl` | `mul_mat_vec.wgsl` (rows per workgroup, workgroup reduction) |
| `crates/webslm-gpu/src/shaders/matmul.wgsl` | `mul_mat_reg_tile.wgsl` (register-tiled matmul) |
| `crates/webslm-gpu/src/shaders/conv2d.wgsl` | `mul_mat_reg_tile.wgsl` (the register-tiled matmul of `matmul.wgsl`, with im2col loads) |
| `crates/webslm-gpu/src/shaders/attention.wgsl`, `attention_reduce.wgsl` | `flash_attn_vec_split.wgsl`, `flash_attn_vec_reduce.wgsl` (split-K flash decoding) |
| `crates/webslm-gpu/src/shaders/rms_norm.wgsl` | `rms_norm_mul.wgsl` |
| `crates/webslm-gpu/src/shaders/formats.wgsl` | `mul_mat_vec_acc.tmpl` (in-register `Q4_K` decoding) |

The CPU kernels adapt ggml's quantized dot products (`ggml/src/ggml-cpu/
arch/*/quants.c`): activations quantized once per matmul (`vec_dot_type`,
`quantize_row_q8_0`), Q4_0 nibble unpacking, the `|w| · (x · sign(w))`
form of `vpmaddubsw`, and NEON `sdot` / `smmla` usage.

| webslm file | Upstream file |
| ----------- | ------------- |
| `crates/webslm-cpu/src/kernels/neon.rs` | `ggml/src/ggml-cpu/arch/arm/quants.c` (`ggml_vec_dot_q8_0_q8_0`, `ggml_vec_dot_q4_0_q8_0`, `quantize_row_q8_0`) |
| `crates/webslm-cpu/src/kernels/x86.rs` | `ggml/src/ggml-cpu/arch/x86/quants.c` (`mul_sum_i8_pairs`, `bytes_from_nibbles_32`, `quantize_row_q8_0`) |
| `crates/webslm-cpu/src/kernels/wasm.rs` | `ggml/src/ggml-cpu/arch/wasm/quants.c` (`ggml_vec_dot_q4_0_q8_0`) |
| `crates/webslm-cpu/src/kernels/packed.rs` | `ggml/src/ggml-cpu/repack.cpp` (`block_q4_0x4`, `block_q4_0x8`, `block_q8_0x4` interleaved layouts, `make_block_q4_0x4` with its `0x88` XOR) |
| `crates/webslm-cpu/src/kernels/neon.rs` (packed panels) | `ggml/src/ggml-cpu/arch/arm/repack.cpp` (`ggml_gemv_q4_0_4x8_q8_0`, `ggml_gemm_q4_0_4x8_q8_0`: `sdot` and `smmla` on 4-row panels) |
| `crates/webslm-cpu/src/kernels/x86.rs` (packed panels) | `ggml/src/ggml-cpu/arch/x86/repack.cpp` (`ggml_gemv_q4_0_8x8_q8_0`, `ggml_gemm_q4_0_8x8_q8_0`: one row per 32-bit lane, broadcast activations) |

`crates/webslm-cpu/src/parallel.rs`'s thread pool (persistent workers that
spin before parking, tasks claimed from an atomic counter) follows the
design of ggml's CPU threadpool (`ggml/src/ggml-cpu/ggml-cpu.c`) without
copying its code. `kernels::exp` uses the polynomial and range reduction of
Cephes' `expf` (Stephen L. Moshier, public domain / BSD-style Cephes
license).

### GGUF (ggml and llama.cpp)

The GGUF reader follows ggml's GGUF specification and llama.cpp's
conventions (MIT, the ggml and llama.cpp authors); no code is copied
verbatim, but the files below adapt these designs and say so in a header.

| webslm file | Upstream |
| ----------- | -------- |
| `crates/webslm-core/src/gguf/mod.rs` | `ggml/docs/gguf.md`, `gguf-py/gguf/gguf_reader.py` (file layout, metadata value types, alignment) |
| `crates/webslm-core/src/ggml.rs` | `ggml/src/ggml-common.h` (block layouts), `ggml/src/ggml-quants.c` (`dequantize_row_q5_0`, `dequantize_row_q5_1`, `dequantize_row_q5_K`, `dequantize_row_q6_K`) |
| `crates/webslm-core/src/gguf/model.rs` | `gguf-py/gguf/constants.py` and `tensor_mapping.py` (tensor names, metadata keys), `conversion/llama.py` (`LlamaModel.permute`, undone here), `conversion/lfm2.py` |
| `crates/webslm-core/src/gguf/tokenizer.rs` | `gguf-py/gguf/constants.py` (`tokenizer.ggml.*` keys, token types), `src/llama-vocab.cpp` and `conversion/base.py` (pre-tokenizer names) |

`scripts/fixtures/make_gguf_fixtures.py` runs llama.cpp's
`convert_hf_to_gguf.py` at a pinned commit to make test fixtures; it is
downloaded, not redistributed.

## huggingface/transformers

- Source: <https://github.com/huggingface/transformers>
- License: Apache-2.0
- Copyright: the Hugging Face team

`crates/webslm-core/src/gguf/tokenizer.rs` builds the merges of a
SentencePiece BPE vocabulary in the order of transformers'
`SentencePieceExtractor.extract` (`convert_slow_tokenizer.py`), and the
normalizer and decoder of its `LlamaConverter`; no code is copied.

The image and video processors of `crates/webslm-models/src/vision/`
(`idefics3.rs`, `lfm2_vl.rs`, `qwen.rs`) reimplement the preprocessing of
transformers' `SmolVLMImageProcessor`, `SmolVLMVideoProcessor` and
`SmolVLMProcessor`, `Lfm2VlImageProcessor` and `Lfm2VlProcessor`,
`Qwen2VLImageProcessor`, `Qwen3VLVideoProcessor` and Qwen3.5's processor
(resizing rules, tiling, frame sampling, prompt expansion) so that their
outputs match; one string is copied verbatim:

| webslm file | Upstream file |
| ----------- | ------------- |
| `crates/webslm-models/src/vision/idefics3.rs` (`VIDEO_CHAT_TEMPLATE`) | `src/transformers/models/smolvlm/processing_smolvlm.py` (`DEFAULT_CHAT_TEMPLATE`) |

`crates/webslm-models/src/diffusion/clip.rs` follows transformers'
`models/clip/modeling_clip.py` (`CLIPTextModel`), and `clip_tokenizer` in
`crates/webslm-core/src/diffusion.rs` its `models/clip/tokenization_clip.py`
(byte-level BPE with `</w>` word ends, lowercasing); their headers say so.
`crates/webslm-models/src/diffusion/gemma.rs` follows
`models/gemma2/modeling_gemma2.py` (`Gemma2Model`: zero-centred RMSNorms,
sandwich norms, soft-capped attention scores, GELU-gated feed-forward), as
its header says.

The speech recognition code reimplements transformers' Whisper so that its
outputs match (golden tests); no code is copied.
`crates/webslm-core/src/audio.rs` computes the features of
`WhisperFeatureExtractor` (`models/whisper/feature_extraction_whisper.py`)
with the helpers of `audio_utils.py` (`mel_filter_bank` with Slaney scale
and norm, the periodic Hann `window_function`, `spectrogram` with reflect
padding). `crates/webslm-models/src/speech/` follows
`WhisperForConditionalGeneration` and its `generate` (the encoder and
decoder layers, the prompt of start, language, task and no-timestamps
tokens, `suppress_tokens` and `begin_suppress_tokens`, language detection,
30 s windows).

## huggingface/diffusers

- Source: <https://github.com/huggingface/diffusers>
- License: Apache-2.0
- Copyright: the Hugging Face team

The text-to-image pipeline follows diffusers so that its images match:
the UNet, ResNet and attention blocks and the autoencoders of
`crates/webslm-models/src/diffusion/` (`unet.rs`, `layers.rs`,
`autoencoder.rs`, after `models/unets/unet_2d_condition.py`,
`unet_2d_blocks.py`, `embeddings.py`, `resnet.py`, `attention.py`,
`transformers/transformer_2d.py`, `autoencoders/vae.py`,
`autoencoder_kl.py` and `autoencoder_tiny.py`), and the schedulers and
timestep embeddings of `crates/webslm-core/src/diffusion.rs` (after
`schedulers/scheduling_euler_discrete.py`, `scheduling_lcm.py` and
`scheduling_deis_multistep.py`, and `models/embeddings.py`), whose
arithmetic is reimplemented in diffusers' order. Sana-Sprint follows
`models/transformers/sana_transformer.py` (`sana.rs`: the
linear-attention transformer, AdaLN-single, `GLUMBConv`),
`models/autoencoders/autoencoder_dc.py` and `attention_processor.py`
(`dc_ae.rs`: DC-AE's decoder and `SanaMultiscaleLinearAttention`),
`schedulers/scheduling_scm.py` and `pipelines/sana/pipeline_sana_sprint.py`
(the SCM sampler in `diffusion/mod.rs`, the prompt handling of
`sana_prompt` in `crates/webslm-core/src/diffusion.rs`). Each file's header
names its upstream files. One string is copied verbatim:

| webslm file | Upstream file |
| ----------- | ------------- |
| `crates/webslm-core/src/diffusion.rs` (`SANA_INSTRUCTION`) | `src/diffusers/pipelines/sana/pipeline_sana_sprint.py` (`complex_human_instruction`) |

`scripts/fixtures/make_diffusion_fixtures.py` runs diffusers to produce
`fixtures/golden/diffusion_*.json`.

## mit-han-lab/efficientvit

- Source: <https://github.com/mit-han-lab/efficientvit>
- License: Apache-2.0
- Copyright: MIT HAN Lab

DC-AE and its EfficientViT blocks (multi-scale linear attention,
`GLUMBConv`) come from this repository; `dc_ae.rs` follows diffusers' port
of them (see above), as its header says. No weights are redistributed.

## madebyollin/taesd

- Source: <https://github.com/madebyollin/taesd>
- License: MIT
- Copyright: 2023 Ollin Boer Bohan

The tiny autoencoder decoder (`TinyDecoder` in
`crates/webslm-models/src/diffusion/autoencoder.rs`) follows `taesd.py`
(block layout, `tanh` latent clamp); its header says so. No weights are
redistributed: they are downloaded from the Hub like any checkpoint.

## openai/whisper

- Source: <https://github.com/openai/whisper>
- License: MIT
- Copyright: 2022 OpenAI

`crates/webslm-models/src/speech/languages.rs` copies the table of language
codes and names of `whisper/tokenizer.py` (`LANGUAGES`), in token order, and
says so in its header.

## Pillow

- Source: <https://github.com/python-pillow/Pillow>
- License: MIT-CMU (HPND)
- Copyright: 1997-2011 by Secret Labs AB, 1995-2011 by Fredrik Lundh and
  contributors, 2010 by Jeffrey A. Clark and contributors

`crates/webslm-core/src/vision.rs` ports Pillow's convolution resampling
(`src/libImaging/Resample.c`: the filters, `precompute_coeffs`,
`normalize_coeffs_8bpc` and the 8-bit fixed-point passes) and the rounding
of `src/libImaging/AlphaComposite.c`, so that images resized and
composited here match those of the `transformers` processors, which use
Pillow. Its header says so.

## maxgfr/neoteny

- Source: <https://github.com/maxgfr/neoteny>
- License: Apache-2.0
- Copyright: maxgfr

`examples/custom-architecture` ports Poucet's backbone layout and memory
port (`crates/poucet-engine/src/model.rs`, `port.rs`, `config.rs`) to
webslm's blocks; its test fixture `tests/fixtures/poucet_reference.json`
holds outputs of neoteny's engine on the published `maxgfr/poucet-demo`
file.

## maxgfr/skycmd

- Source: <https://github.com/maxgfr/skycmd>
- License: Apache-2.0
- Copyright: maxgfr

`examples/skycmd-turn` ports the `skycmd-turn` architecture of sky-infer
(`crates/sky-infer/src/turn/model.rs`, `turn/mod.rs`), its ternary weight
layout (`ternary.rs`) and its window normalization (`audio.rs`,
`normalize_window` and `normalize_hops`) to webslm's blocks. Its test
fixtures `tests/fixtures/turn_reference.json` and `speech_hops.f32` hold
outputs of sky-infer on the published `s6-ear2-nano.gguf` file and the
features of sky-infer's synthetic benchmark signal; `reference/` builds
against sky-infer at a pinned commit.

## coi-serviceworker

- Source: <https://github.com/gzuidhof/coi-serviceworker>
- License: MIT
- Copyright: Guido Zuidhof and contributors

`coi-serviceworker.min.js` is copied unmodified from the npm package into the
demo build (`apps/demo/public/`) so the GitHub Pages site can be
cross-origin isolated.

## maxgfr/sift

- Source: <https://github.com/maxgfr/sift>
- License: MIT
- Copyright: maxgfr

The `webslm` command-line tool depends on `sift-core` (a git dependency
pinned to a commit) to measure the machine: physical and available memory
with cgroup limits, the accelerator memory the OS reports, memory pressure
and read bandwidth. Its tests compare webslm's KV cache estimate with
sift's per-layer sizing of the same `config.json`.
`crates/webslm-cli/src/fit.rs` adapts two small functions of
`crates/sift-cli/src/main.rs` (`os_reserve_bytes`, and `usable_ram` without
the GPU wired limit) and says so in their doc comments; the fit thresholds
of `crates/webslm-models/src/fit.rs` (80% and 100% of the usable memory)
are those of sift's `Regime::classify`.

## Perplexity text

`fixtures/perplexity/pride-and-prejudice.txt` holds chapters I to III of
Jane Austen's *Pride and Prejudice* (1813, public domain), from the Project
Gutenberg transcription (eBook #1342) with the illustration captions and
italics markers removed and each paragraph on one line.

## Speech clip

`fixtures/audio/librispeech_1272-128104-0000.wav` (5.9 s, 16 kHz, 16-bit
mono) is utterance `1272-128104-0000` of LibriSpeech (Vassil Panayotov,
Guoguo Chen, Daniel Povey and Sanjeev Khudanpur; <https://www.openslr.org/12>),
licensed under CC BY 4.0, itself read from LibriVox recordings in the public
domain. It was taken unmodified (decoded to WAV) from the
`hf-internal-testing/librispeech_asr_dummy` dataset at the revision pinned in
`scripts/fixtures/make_audio_fixtures.py`, and is used by the Whisper golden
tests.

## Rust and npm dependencies

Crates and npm packages are pulled in as regular dependencies and keep their
own licenses (see `Cargo.lock` and `pnpm-lock.yaml`). The WebAssembly build
statically links Rust crates such as `serde`, `serde_json`, `wasm-bindgen`,
`wgpu`, `half`, `fancy-regex`, `libm`, `sha2` and `png`, available under MIT or
MIT OR Apache-2.0,
and `tokenizers`, `minijinja` and `minijinja-contrib`, available under
Apache-2.0 (compatible with distribution alongside MIT code; their license
and notices travel with the binary).

The native `webslm` binary and Docker image also statically link, among
others, `tokio`, `axum`, `hyper`, `clap`, `indicatif`, `rayon`, `ureq` and
`sift-core` (MIT or MIT OR Apache-2.0), `rustls` (Apache-2.0 OR ISC OR MIT),
`rustls-webpki` (ISC), `ring` (Apache-2.0 AND ISC), and the Mozilla root
certificates bundled by `webpki-roots` (CDLA-Permissive-2.0). `cargo tree -p webslm-cli -e normal` lists them all.
