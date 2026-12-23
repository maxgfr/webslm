# Contributing guide

Conventions for everyone working on this repository, human or automated.

## Language

- Everything in the repository is written in English: identifiers, comments, docs, commit messages, pull requests, issues, test names, log and error messages, UI text.
- User-facing text that needs other languages goes through an i18n layer, with English as the source and fallback locale. Never hard-code translated strings.

## Layout

| Path                     | Role                                                                    |
| ------------------------ | ----------------------------------------------------------------------- |
| `crates/webslm-core`     | Backend-independent code: weight sources, checkpoints (safetensors, GGUF files, Q8_0 exports), `config.json`, tokenizer, chat templates, sampling, constrained decoding (JSON grammar), quantization, PEFT LoRA adapters, the backend-independent parts of `diffusers` pipelines (`diffusion`: layout, schedulers, seeded noise, CLIP tokenizer) |
| `crates/webslm-ops`      | `Backend` trait, scalar reference ops and the backend conformance suite; `train`: the `TrainBackend` trait (matmul gradients, backward passes, token losses, AdamW), its f64 reference and conformance suite |
| `crates/webslm-models`   | Architectures and generation sessions (generation controls, forking, context shift, the persistent prefix KV cache: `prefix_cache`), generic over `Backend`, dispatched on `model_type`; public blocks and run-time registered families (`family`) for custom architectures; text-to-image pipelines (`diffusion`: CLIP text encoder, UNet, TAESD and KL decoders); on-device training of llama-like models (`train`: LoRA or dense deltas, CE/KL losses, AdamW, PEFT export) |
| `crates/webslm-gpu`      | WebGPU backend on `wgpu` (browser WebGPU on wasm32, Metal/Vulkan/DX12 natively) |
| `crates/webslm-cpu`      | CPU backend: a scalar reference and NEON / AVX2 / WebAssembly SIMD kernels chosen per instruction set (Q8_0, Q4_0 and Q4_0_16 weights repacked into interleaved panels at upload), split across a persistent thread pool natively and a rayon pool in the wasm `threads` build; deterministic mode bit-identical across targets |
| `crates/webslm-bindings` | What the two JavaScript bindings share: options (JSON), stable error codes, `info()` descriptions, the generation loop, image model options and progress (`image`), training options, data and the trainer on either backend (`train`) |
| `crates/webslm-wasm`     | wasm-bindgen bindings (browsers, and the WebAssembly engine in Node)    |
| `crates/webslm-node`     | Node-API addon (napi-rs): the native engine for the `webslm` package in Node and Bun; each model on its own thread; built into `target/native/<platform>/webslm.node`, attached to each GitHub Release and downloaded by `webslm` on first use |
| `crates/webslm-native`   | Native loading shared by the CLI and the Node addon: `auto | gpu | cpu` device rules, `quant: auto`, GPU fallback, memory fit (sift), converted-weight cache, prefix KV cache stores (`prefix`: directory, memory, tiered), thread count (not built for wasm32) |
| `crates/webslm-hub`      | Native Hugging Face client (ureq + rustls): resolve, search, resumable verified downloads, the model cache and its converted-weight files (not built for wasm32) |
| `crates/webslm-cli`      | The `webslm` binary: search, pull, ls, rm, info, fit, run, chat, bench, image, train, and the OpenAI-compatible `serve` (axum, `/v1/images/generations` included), on the CPU or the GPU (`--device`); measures the machine with `sift-core` (maxgfr/sift) (not built for wasm32) |
| `xtask`                  | Build automation: `cargo xtask build-wasm [--release]` (wasm flavours `simd`, `relaxed`, `threads`), `cargo xtask fixtures`, `test-wasm`, `parity`, `bench` (`--speculative`, `--prefix-cache`: the `chat` command of `crates/webslm-models/examples/bench.rs`) |
| `scripts/wasi`           | Node runner for `wasm32-wasip1` builds (CPU tests, parity checks and benchmarks in wasm) |
| `scripts/fixtures`       | `uv` scripts producing golden outputs with `transformers`: per-model goldens (`make_fixtures.py`), chat templates and multi-turn conversations (`make_chat_fixtures.py`), vision-language models' processors, encoders and answers on an image and a clip (`make_vision_fixtures.py`), text-to-image pipelines with `diffusers` (`make_diffusion_fixtures.py`), one training step of a tiny llama in PyTorch (`make_train_fixtures.py`: gradients, AdamW, norm bound), Llama 3 RoPE scaling on a tiny random llama (`make_llama3_fixtures.py`; `make_gguf_fixtures.py` converts it to GGUF with llama.cpp's converter) |
| `scripts/release`        | semantic-release tooling: the version bump, npm publishing and their tests (see [Releases](#releases)) |
| `fixtures/golden`        | Committed golden outputs; checkpoints go to the gitignored `fixtures/cache` |
| `packages/webslm`        | npm package: TypeScript API around the wasm engine                      |
| `packages/webslm-react`  | npm package: React hooks                                                |
| `apps/demo`              | Vite + React demo deployed to GitHub Pages at https://webslm.maxgfr.fr/; `bench.html` and `bench/` are the browser benchmark (`pnpm bench:browser`: Playwright, WebGPU and the WebAssembly builds with and without cross-origin isolation, fixed prompts from `fixtures/bench/prompts.json`) |
| `examples`               | Small real projects (Next.js, Express, Hono, the `openai` client, Bun, Deno, Vite, webpack, a CDN page), a pnpm workspace of their own installing the packed tarballs, each with an end-to-end test; `examples/custom-architecture` is a Rust workspace member (a custom architecture on the public API) |
| `docs`                   | Integration guides, one per framework or runtime                         |

Dependencies flow one way: `core` ← `ops` ← `models`/`gpu`/`cpu` ← `bindings` ← `wasm`/`node`, `core` ← `hub` ← `native` ← `cli`/`node`. `.github/workflows/bench.yml` (run by hand) compares `webslm bench` with llama.cpp on 4-vCPU runners; `scripts/bench/report.py` renders its table. Its `browser` input runs the WebAssembly part of `pnpm bench:browser` (runners have no GPU). Hub logic that both the CLI and the browser need (request paths, search filtering, compatibility, file selection) lives in `webslm-core::hub` without I/O; the memory estimate (`webslm-models::memory`) and the fit rules (`webslm-models::fit`) are ported to TypeScript (`packages/webslm/src/memory.ts`, `fit.ts`) and both sides check the cases of `fixtures/memory/estimates.json` (`WEBSLM_UPDATE_FIXTURES=1 cargo test -p webslm-models shared_fixture` rewrites the expected values after a change to the Rust estimate); HTTP stays in `webslm-hub` (native) and the JS packages (browser). The supported `model_type` list comes from `webslm_models::supported_model_types()`. Only `webslm-wasm` uses `wasm-bindgen` directly (and `webslm-bindings` behind its `wasm-bindgen` feature, for the error conversion; `tokenizers` pulls it in through `getrandom` on wasm32); the other library crates compile natively and for `wasm32-unknown-unknown`, except `webslm-hub`, `webslm-native`, `webslm-node` and `webslm-cli`. Options, error codes and `info()` fields the TypeScript engine reads live in `webslm-bindings`, so both engines answer `packages/webslm/src/engine.ts` the same way; a binding-specific difference (a promise instead of a value, a cancel token instead of a callback's return value) stays in `engine.ts`.

## Code standard

- **Rust**: edition 2024, toolchain pinned in `rust-toolchain.toml`. `cargo fmt` and `cargo clippy -- -D warnings` must be clean, natively and for `wasm32-unknown-unknown`. Errors use `thiserror`; no `unwrap()` outside tests. Every `unsafe` block carries a `// SAFETY:` comment.
- **TypeScript**: strict mode, ESM only, `tsc --noEmit` clean. No `any` in public types.
- **Tests are required.** Every change ships with tests: Rust unit tests next to the code (`#[cfg(test)]`), vitest for TypeScript. Kernels are tested against a scalar reference implementation (`webslm_ops::conformance`), models against `transformers` golden outputs (`crates/webslm-models/tests/golden.rs`).
- **Shapes come from the weights.** Models read tensor shapes from the safetensors header, never from `config.json` (configs can be wrong).
- **Third-party code**: code adapted from huggingface/candle or other projects keeps a header naming the upstream file and license, and is listed in `THIRD_PARTY.md`.
- **Generated files are not committed**: `packages/webslm/wasm/`, `packages/webslm/native-manifest.json`, `dist/`, `apps/demo/public/coi-serviceworker.min.js`, `docker-bin/`, `examples/.tarballs/`.
- **Bundler-friendly assets in `packages/webslm`**: browser workers are started as `new Worker(new URL("./file.js", import.meta.url), { type: "module", ... })` with literal options (Vite rejects others), and no worker script may start itself (Turbopack hangs on it: the `threads` build's pool runs `pool-worker.js`, see `pool.ts`). Node-only files are referenced through a variable base (`const base = import.meta.url`) so that browser bundlers do not emit them. The native engine is downloaded and loaded at run time, in Node only (`native.ts`); browser bundles never fetch it. `pnpm --dir examples test` checks Next.js (Turbopack and webpack), Vite, webpack and a CDN page.
- **Native threads keep results bit-identical**: kernels split outputs across threads (each output computed whole by one thread, same reduction order), never a reduction; `webslm-cpu` tests assert identical bits for 1 to 8 threads.
- **SIMD kernels reproduce the scalar reference**: every kernel set in `webslm-cpu` follows the evaluation order documented in `kernels/mod.rs`. Quantized kernels match the scalar reference bit for bit, and f32 kernels too in deterministic mode (no fused multiply-add); `cargo xtask parity` checks native and wasm32 logits bit for bit. `WEBSLM_CPU_KERNELS=<set>` (e.g. `scalar`, `neon-dotprod`, `avx2`) forces a kernel set natively, to run the tests on each.

## Checks

Run before pushing (CI runs the same):

```sh
cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings
cargo clippy --target wasm32-unknown-unknown -p webslm-core -p webslm-ops -p webslm-gpu -p webslm-cpu -p webslm-models -p webslm-bindings -p webslm-wasm -- -D warnings
cargo test --workspace
cargo test --release -p webslm-models --test golden   # after `cargo xtask fixtures --download-only`
cargo test --release -p webslm-models --test chat     # multi-turn greedy answers and cache reuse (same fixtures)
cargo test --release -p webslm-models --test vision   # vision-language models against fixtures/golden/vision_*.json (checkpoints from make_vision_fixtures.py)
cargo test --release -p webslm-models --test diffusion   # text-to-image against fixtures/golden/diffusion_*.json (tiny pipelines; SDXS when cached)
cargo test -p webslm-models --test llama3_rope   # Llama 3 RoPE scaling against fixtures/golden/llama3_rope.json (no checkpoint; the GGUF case after make_gguf_fixtures.py)
cargo test -p webslm-models --test train   # one training step against PyTorch (fixtures/golden/train.json, from make_train_fixtures.py; no checkpoint)
cargo test --release -p webslm-cli --test serve       # OpenAI server against SmolLM2-135M (same fixtures)
cargo xtask test-wasm                                  # core, ops, CPU kernels and golden tests in wasm32 under Node
cargo xtask parity                                     # deterministic logits: native = wasm32, bit for bit
cargo xtask build-wasm --release                       # the `threads` flavour installs a pinned nightly on first use
cargo xtask build-native --release                     # the Node addon into target/native/<platform>/webslm.node (the native engine tests then run in pnpm test; WEBSLM_NATIVE_PATH loads it anywhere)
pnpm install && pnpm -r build && pnpm -r typecheck && pnpm test
node --test scripts/release/*.test.mjs                 # the release version bump
pnpm --filter demo test:e2e                           # Playwright, after `pnpm -r build`
pnpm bench:browser --models smollm2-135m               # browser benchmark (Playwright, headless Chromium), after `pnpm -r build`; not a check, a measurement
node examples/scripts/pack.mjs && pnpm --dir examples install && pnpm --dir examples test   # examples, after the wasm and package builds (and the native addon, packed when built)
```

The `wasm-bindgen` CLI version must match the `wasm-bindgen` crate pinned in the root `Cargo.toml`; `cargo xtask build-wasm` checks it. When bumping the crate, bump the CLI version in `.github/workflows/` too.

## Git

- One issue, one branch: `issue-<number>-<slug>`.
- Commits must be signed (`git log --format='%h %G?' -1` shows `G`). Never disable signing to get a commit through.
- Commit messages and pull requests describe the change and its reason; no tool attribution trailers.

## Releases

Releases are automated: never bump a version or push a tag by hand.

- **Pull request titles are conventional commits**, because pull requests are squash-merged and the title becomes the commit message on `main`: `type(optional scope): summary`, e.g. `feat: stream tool calls`, `fix(cli): resume interrupted downloads`, `docs: Deno guide`. `.github/workflows/pr-title.yml` checks the title (and the commit of a single-commit pull request, which GitHub may suggest instead of the title). `fix:` and `perf:` release a patch, `feat:` a minor, `feat!:` (or a `BREAKING CHANGE:` footer) a major; `docs:`, `test:`, `refactor:`, `ci:`, `build:`, `chore:` and `style:` release nothing.
- **On every push to `main`**, `.github/workflows/semantic-release.yml` runs semantic-release (`.releaserc.json`; its dependencies live in `scripts/release/package.json`, outside the pnpm workspace). On a release it sets one version everywhere with `scripts/release/bump-version.mjs` (Cargo workspace, `Cargo.lock`, both npm packages, webslm-react's peer range on `webslm`, the versions pinned in `docs/` and `examples/`), commits `chore(release): x.y.z [skip ci]`, tags `vx.y.z` and writes the GitHub Release as a draft. It then calls `.github/workflows/release.yml` with the tag, which checks that the tag matches the workspace version, builds the six target binaries and the Node addons, adds them with `SHA256SUMS` to the draft, publishes it as the latest release once every file is there (until then the previous version stays latest) and pushes the Docker images to `ghcr.io/maxgfr/webslm`; after it, the `npm` job builds the WebAssembly and the packages and publishes both to npm (`scripts/release/publish-npm.mjs`: trusted publishing, provenance). The Homebrew formula in maxgfr/homebrew-tap follows the latest release daily (`update-webslm`, which can be run by hand).
- When a file starts pinning a webslm version, add it to `PINNED_FILES` in `scripts/release/bump-version.mjs` and to the `@semantic-release/git` assets in `.releaserc.json` (`node --test scripts/release/*.test.mjs` checks that both lists match).
- **A release job cancelled before it started** (GitHub cancels a job whose runner does not start in time, which happens with the capacity-constrained macOS arm64 runners: "The job was not acquired by Runner of type hosted even after multiple attempts") is re-run automatically: `.github/workflows/release-retry.yml` runs when a `Semantic release` run (or the `Release` run of a tag pushed by hand) ends in failure or cancellation, and runs `gh run rerun <run id> --failed` only if a job was cancelled with no steps and no runner, no job failed or was cancelled after it started (a real failure is left alone), the run was not cancelled by hand, and the run is at attempt 1 to 3 (at most 4 attempts); its log and job summary say what it decided. If it stops (a real failure, or still no runner after the fourth attempt), re-run by hand with `gh run rerun <run id> --failed --repo maxgfr/webslm` (the id of the `Semantic release` run, from `gh run list --workflow semantic-release.yml`, or of the `Release` run of a tag pushed by hand). A re-run re-runs the failed and cancelled jobs and the jobs that depend on them (the GitHub Release upload and the npm publish), keeping those that succeeded. For that reason the release asks for a single macOS runner: one job of `native.yml` builds the Node addons and, when `release.yml` calls it (`cli: true`), the `webslm` binaries of both macOS architectures (x86_64 is cross-compiled on Apple silicon); keep it that way rather than adding macOS jobs, and keep it on Apple silicon (`macos-latest`): an Intel runner (`macos-15-intel`, the last Intel image GitHub offers) could cross-compile the arm64 artifacts but not load the arm64 addon or smoke-test the arm64 binary.
- A release that failed after its tag was pushed is finished by hand: running `release.yml` for the tag, then `node scripts/release/native-manifest.mjs <version> --from-release` and `node scripts/release/publish-npm.mjs` (after the wasm and package builds; it skips versions already on npm).
- **The native engine** (`crates/webslm-node`) is not an npm package. `release.yml` calls `native.yml`, which builds the addon for the seven platforms (macOS on Apple silicon, Linux gnu with cargo-zigbuild against glibc 2.28, Linux musl in Alpine, Windows MSVC) and gzips each into `webslm-node-<version>-<platform>.node.gz`; the release job attaches them to the GitHub Release with the CLI binaries. Only then does the `npm` job of `semantic-release.yml` run `scripts/release/native-manifest.mjs <version> --from-dir <artifacts>` (the same bytes), which writes `packages/webslm/native-manifest.json` (SHA-256 of each asset and of the addon inside), and publish: `publish-npm.mjs` refuses to publish `webslm` without the manifest of its version. In Node, `webslm` downloads the asset of its platform into `<cache>/native/<version>/` on first use and loads it only when both hashes match. To finish a release by hand, `node scripts/release/native-manifest.mjs <version> --from-release` reads the assets back from the release. A new platform needs a row of the `native.yml` matrix (the macOS job builds both macOS platforms), `PLATFORMS` in `xtask/src/native.rs`, `NATIVE_PLATFORMS` in `packages/webslm/src/native.ts` and in `native-manifest.mjs` (`node --test scripts/release/*.test.mjs` checks they agree).
