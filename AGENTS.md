# Contributing guide

Conventions for everyone working on this repository, human or automated.

## Language

- Everything in the repository is written in English: identifiers, comments, docs, commit messages, pull requests, issues, test names, log and error messages, UI text.
- User-facing text that needs other languages goes through an i18n layer, with English as the source and fallback locale. Never hard-code translated strings.

## Layout

| Path                     | Role                                                                    |
| ------------------------ | ----------------------------------------------------------------------- |
| `crates/webslm-core`     | Backend-independent code: weight sources, checkpoints, `config.json`, tokenizer, chat templates, sampling, quantization |
| `crates/webslm-ops`      | `Backend` trait, scalar reference ops and the backend conformance suite |
| `crates/webslm-models`   | Architectures and generation sessions, generic over `Backend`, dispatched on `model_type` |
| `crates/webslm-gpu`      | WebGPU backend on `wgpu` (browser WebGPU on wasm32, Metal/Vulkan/DX12 natively) |
| `crates/webslm-cpu`      | CPU backend (wasm SIMD128, optional threads)                            |
| `crates/webslm-wasm`     | wasm-bindgen bindings, the only crate that knows about JavaScript       |
| `crates/webslm-cli`      | Native command-line runner for development and benchmarks (not built for wasm32) |
| `xtask`                  | Build automation: `cargo xtask build-wasm [--release]`, `cargo xtask fixtures` |
| `scripts/fixtures`       | `uv` script producing golden outputs with `transformers`                |
| `fixtures/golden`        | Committed golden outputs; checkpoints go to the gitignored `fixtures/cache` |
| `packages/webslm`        | npm package: TypeScript API around the wasm engine                      |
| `packages/webslm-react`  | npm package: React hooks                                                |
| `apps/demo`              | Vite + React demo deployed to GitHub Pages under `/webslm/`             |

Dependencies flow one way: `core` ← `ops` ← `models`/`gpu`/`cpu` ← `wasm`/`cli`. Only `webslm-wasm` uses `wasm-bindgen` directly (`tokenizers` pulls it in through `getrandom` on wasm32); the other library crates compile natively and for `wasm32-unknown-unknown`.

## Code standard

- **Rust**: edition 2024, toolchain pinned in `rust-toolchain.toml`. `cargo fmt` and `cargo clippy -- -D warnings` must be clean, natively and for `wasm32-unknown-unknown`. Errors use `thiserror`; no `unwrap()` outside tests. Every `unsafe` block carries a `// SAFETY:` comment.
- **TypeScript**: strict mode, ESM only, `tsc --noEmit` clean. No `any` in public types.
- **Tests are required.** Every change ships with tests: Rust unit tests next to the code (`#[cfg(test)]`), vitest for TypeScript. Kernels are tested against a scalar reference implementation (`webslm_ops::conformance`), models against `transformers` golden outputs (`crates/webslm-models/tests/golden.rs`).
- **Shapes come from the weights.** Models read tensor shapes from the safetensors header, never from `config.json` (configs can be wrong).
- **Third-party code**: code adapted from huggingface/candle or other projects keeps a header naming the upstream file and license, and is listed in `THIRD_PARTY.md`.
- **Generated files are not committed**: `packages/webslm/wasm/`, `dist/`, `apps/demo/public/coi-serviceworker.min.js`.

## Checks

Run before pushing (CI runs the same):

```sh
cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings
cargo clippy --target wasm32-unknown-unknown -p webslm-core -p webslm-ops -p webslm-gpu -p webslm-cpu -p webslm-models -p webslm-wasm -- -D warnings
cargo test --workspace
cargo test --release -p webslm-models --test golden   # after `cargo xtask fixtures --download-only`
cargo xtask build-wasm --release
pnpm install && pnpm -r build && pnpm -r typecheck && pnpm -r test
```

The `wasm-bindgen` CLI version must match the `wasm-bindgen` crate pinned in the root `Cargo.toml`; `cargo xtask build-wasm` checks it. When bumping the crate, bump the CLI version in `.github/workflows/` too.

## Git

- One issue, one branch: `issue-<number>-<slug>`.
- Commits must be signed (`git log --format='%h %G?' -1` shows `G`). Never disable signing to get a commit through.
- Commit messages and pull requests describe the change and its reason; no tool attribution trailers.
