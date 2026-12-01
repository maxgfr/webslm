# Contributing guide

Conventions for everyone working on this repository, human or automated.

## Language

- Everything in the repository is written in English: identifiers, comments, docs, commit messages, pull requests, issues, test names, log and error messages, UI text.
- User-facing text that needs other languages goes through an i18n layer, with English as the source and fallback locale. Never hard-code translated strings.

## Layout

| Path                     | Role                                                                    |
| ------------------------ | ----------------------------------------------------------------------- |
| `crates/webslm-core`     | Backend-independent code: weight sources, checkpoints, `config.json`, tokenizer, chat templates, sampling, constrained decoding (JSON grammar), quantization, PEFT LoRA adapters |
| `crates/webslm-ops`      | `Backend` trait, scalar reference ops and the backend conformance suite |
| `crates/webslm-models`   | Architectures and generation sessions (generation controls, forking, context shift), generic over `Backend`, dispatched on `model_type` |
| `crates/webslm-gpu`      | WebGPU backend on `wgpu` (browser WebGPU on wasm32, Metal/Vulkan/DX12 natively) |
| `crates/webslm-cpu`      | CPU backend: a scalar reference and NEON / AVX2 / WebAssembly SIMD kernels chosen per instruction set (Q8_0, Q4_0 and Q4_0_16 weights repacked into interleaved panels at upload), split across a persistent thread pool natively and a rayon pool in the wasm `threads` build; deterministic mode bit-identical across targets |
| `crates/webslm-wasm`     | wasm-bindgen bindings, the only crate that knows about JavaScript       |
| `crates/webslm-hub`      | Native Hugging Face client (ureq + rustls): resolve, search, resumable verified downloads, the model cache and its converted-weight files (not built for wasm32) |
| `crates/webslm-cli`      | The `webslm` binary: search, pull, ls, rm, info, fit, run, chat, bench, and the OpenAI-compatible `serve` (axum), on the CPU or the GPU (`--device`); measures the machine with `sift-core` (maxgfr/sift) (not built for wasm32) |
| `xtask`                  | Build automation: `cargo xtask build-wasm [--release]` (wasm flavours `simd`, `relaxed`, `threads`), `cargo xtask fixtures`, `test-wasm`, `parity`, `bench` |
| `scripts/wasi`           | Node runner for `wasm32-wasip1` builds (CPU tests, parity checks and benchmarks in wasm) |
| `scripts/fixtures`       | `uv` scripts producing golden outputs with `transformers`: per-model goldens (`make_fixtures.py`), chat templates and multi-turn conversations (`make_chat_fixtures.py`) |
| `scripts/release`        | semantic-release tooling: the version bump, npm publishing and their tests (see [Releases](#releases)) |
| `fixtures/golden`        | Committed golden outputs; checkpoints go to the gitignored `fixtures/cache` |
| `packages/webslm`        | npm package: TypeScript API around the wasm engine                      |
| `packages/webslm-react`  | npm package: React hooks                                                |
| `apps/demo`              | Vite + React demo deployed to GitHub Pages under `/webslm/`             |
| `examples`               | Small real projects (Next.js, Express, Hono, the `openai` client, Bun, Deno, Vite, webpack, a CDN page), a pnpm workspace of their own installing the packed tarballs, each with an end-to-end test |
| `docs`                   | Integration guides, one per framework or runtime                         |

Dependencies flow one way: `core` ← `ops` ← `models`/`gpu`/`cpu` ← `wasm`/`cli`, and `core` ← `hub` ← `cli`. `.github/workflows/bench.yml` (run by hand) compares `webslm bench` with llama.cpp on 4-vCPU runners; `scripts/bench/report.py` renders its table. Hub logic that both the CLI and the browser need (request paths, search filtering, compatibility, file selection) lives in `webslm-core::hub` without I/O; the memory estimate (`webslm-models::memory`) and the fit rules (`webslm-models::fit`) are ported to TypeScript (`packages/webslm/src/memory.ts`, `fit.ts`) and both sides check the cases of `fixtures/memory/estimates.json` (`WEBSLM_UPDATE_FIXTURES=1 cargo test -p webslm-models shared_fixture` rewrites the expected values after a change to the Rust estimate); HTTP stays in `webslm-hub` (native) and the JS packages (browser). The supported `model_type` list comes from `webslm_models::supported_model_types()`. Only `webslm-wasm` uses `wasm-bindgen` directly (`tokenizers` pulls it in through `getrandom` on wasm32); the other library crates compile natively and for `wasm32-unknown-unknown`.

## Code standard

- **Rust**: edition 2024, toolchain pinned in `rust-toolchain.toml`. `cargo fmt` and `cargo clippy -- -D warnings` must be clean, natively and for `wasm32-unknown-unknown`. Errors use `thiserror`; no `unwrap()` outside tests. Every `unsafe` block carries a `// SAFETY:` comment.
- **TypeScript**: strict mode, ESM only, `tsc --noEmit` clean. No `any` in public types.
- **Tests are required.** Every change ships with tests: Rust unit tests next to the code (`#[cfg(test)]`), vitest for TypeScript. Kernels are tested against a scalar reference implementation (`webslm_ops::conformance`), models against `transformers` golden outputs (`crates/webslm-models/tests/golden.rs`).
- **Shapes come from the weights.** Models read tensor shapes from the safetensors header, never from `config.json` (configs can be wrong).
- **Third-party code**: code adapted from huggingface/candle or other projects keeps a header naming the upstream file and license, and is listed in `THIRD_PARTY.md`.
- **Generated files are not committed**: `packages/webslm/wasm/`, `dist/`, `apps/demo/public/coi-serviceworker.min.js`, `docker-bin/`, `examples/.tarballs/`.
- **Bundler-friendly assets in `packages/webslm`**: browser workers are started as `new Worker(new URL("./file.js", import.meta.url), { type: "module", ... })` with literal options (Vite rejects others), and no worker script may start itself (Turbopack hangs on it: the `threads` build's pool runs `pool-worker.js`, see `pool.ts`). Node-only files are referenced through a variable base (`const base = import.meta.url`) so that browser bundlers do not emit them. `pnpm --dir examples test` checks Next.js (Turbopack and webpack), Vite, webpack and a CDN page.
- **Native threads keep results bit-identical**: kernels split outputs across threads (each output computed whole by one thread, same reduction order), never a reduction; `webslm-cpu` tests assert identical bits for 1 to 8 threads.
- **SIMD kernels reproduce the scalar reference**: every kernel set in `webslm-cpu` follows the evaluation order documented in `kernels/mod.rs`. Quantized kernels match the scalar reference bit for bit, and f32 kernels too in deterministic mode (no fused multiply-add); `cargo xtask parity` checks native and wasm32 logits bit for bit. `WEBSLM_CPU_KERNELS=<set>` (e.g. `scalar`, `neon-dotprod`, `avx2`) forces a kernel set natively, to run the tests on each.

## Checks

Run before pushing (CI runs the same):

```sh
cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings
cargo clippy --target wasm32-unknown-unknown -p webslm-core -p webslm-ops -p webslm-gpu -p webslm-cpu -p webslm-models -p webslm-wasm -- -D warnings
cargo test --workspace
cargo test --release -p webslm-models --test golden   # after `cargo xtask fixtures --download-only`
cargo test --release -p webslm-models --test chat     # multi-turn greedy answers and cache reuse (same fixtures)
cargo test --release -p webslm-cli --test serve       # OpenAI server against SmolLM2-135M (same fixtures)
cargo xtask test-wasm                                  # ops, CPU kernels and golden tests in wasm32 under Node
cargo xtask parity                                     # deterministic logits: native = wasm32, bit for bit
cargo xtask build-wasm --release                       # the `threads` flavour installs a pinned nightly on first use
pnpm install && pnpm -r build && pnpm -r typecheck && pnpm test
node --test scripts/release/*.test.mjs                 # the release version bump
pnpm --filter demo test:e2e                           # Playwright, after `pnpm -r build`
node examples/scripts/pack.mjs && pnpm --dir examples install && pnpm --dir examples test   # examples, after the wasm and package builds
```

The `wasm-bindgen` CLI version must match the `wasm-bindgen` crate pinned in the root `Cargo.toml`; `cargo xtask build-wasm` checks it. When bumping the crate, bump the CLI version in `.github/workflows/` too.

## Git

- One issue, one branch: `issue-<number>-<slug>`.
- Commits must be signed (`git log --format='%h %G?' -1` shows `G`). Never disable signing to get a commit through.
- Commit messages and pull requests describe the change and its reason; no tool attribution trailers.

## Releases

Releases are automated: never bump a version or push a tag by hand.

- **Pull request titles are conventional commits**, because pull requests are squash-merged and the title becomes the commit message on `main`: `type(optional scope): summary`, e.g. `feat: stream tool calls`, `fix(cli): resume interrupted downloads`, `docs: Deno guide`. `.github/workflows/pr-title.yml` checks the title (and the commit of a single-commit pull request, which GitHub may suggest instead of the title). `fix:` and `perf:` release a patch, `feat:` a minor, `feat!:` (or a `BREAKING CHANGE:` footer) a major; `docs:`, `test:`, `refactor:`, `ci:`, `build:`, `chore:` and `style:` release nothing.
- **On every push to `main`**, `.github/workflows/semantic-release.yml` runs semantic-release (`.releaserc.json`; its dependencies live in `scripts/release/package.json`, outside the pnpm workspace). On a release it sets one version everywhere with `scripts/release/bump-version.mjs` (Cargo workspace, `Cargo.lock`, both npm packages, webslm-react's peer range on `webslm`, the versions pinned in `docs/` and `examples/`), builds the WebAssembly and the packages, commits `chore(release): x.y.z [skip ci]`, tags `vx.y.z`, publishes both packages to npm (`scripts/release/publish-npm.mjs`: trusted publishing, provenance) and writes the GitHub Release. It then calls `.github/workflows/release.yml` with the tag, which checks that the tag matches the workspace version, builds the six target binaries, adds them with `SHA256SUMS` to the release and pushes the Docker image to `ghcr.io/maxgfr/webslm`. The Homebrew formula in maxgfr/homebrew-tap follows the latest release daily (`update-webslm`, which can be run by hand).
- When a file starts pinning a webslm version, add it to `PINNED_FILES` in `scripts/release/bump-version.mjs` and to the `@semantic-release/git` assets in `.releaserc.json` (`node --test scripts/release/*.test.mjs` checks that both lists match).
- A release that failed after its tag was pushed is finished by hand: `node scripts/release/publish-npm.mjs` (after the wasm and package builds; it skips versions already on npm) and running `release.yml` for the tag.
