# Contributing guide

Conventions for everyone working on this repository, human or automated.

## Language

- Everything in the repository is written in English: identifiers, comments, docs, commit messages, pull requests, issues, test names, log and error messages, UI text.
- User-facing text that needs other languages goes through an i18n layer, with English as the source and fallback locale. Never hard-code translated strings.

## Layout

| Path                     | Role                                                                    |
| ------------------------ | ----------------------------------------------------------------------- |
| `crates/webslm-core`     | Backend-independent code: safetensors header, `config.json`, errors     |
| `crates/webslm-ops`      | `Backend` trait: the op set shared by every backend                     |
| `crates/webslm-models`   | Architectures, generic over `Backend`, dispatched on `model_type`       |
| `crates/webslm-gpu`      | WebGPU backend on `wgpu` (browser WebGPU on wasm32, Metal/Vulkan/DX12 natively) |
| `crates/webslm-cpu`      | CPU backend (wasm SIMD128, optional threads)                            |
| `crates/webslm-wasm`     | wasm-bindgen bindings, the only crate that knows about JavaScript       |
| `xtask`                  | Build automation: `cargo xtask build-wasm [--release]`                  |
| `packages/webslm`        | npm package: TypeScript API around the wasm engine                      |
| `packages/webslm-react`  | npm package: React hooks                                                |
| `apps/demo`              | Vite + React demo deployed to GitHub Pages under `/webslm/`             |

Dependencies flow one way: `core` ← `ops` ← `models`/`gpu`/`cpu` ← `wasm`. Only `webslm-wasm` depends on `wasm-bindgen`; the other crates compile natively and for `wasm32-unknown-unknown`.

## Code standard

- **Rust**: edition 2024, toolchain pinned in `rust-toolchain.toml`. `cargo fmt` and `cargo clippy -- -D warnings` must be clean, natively and for `wasm32-unknown-unknown`. Errors use `thiserror`; no `unwrap()` outside tests. Every `unsafe` block carries a `// SAFETY:` comment.
- **TypeScript**: strict mode, ESM only, `tsc --noEmit` clean. No `any` in public types.
- **Tests are required.** Every change ships with tests: Rust unit tests next to the code (`#[cfg(test)]`), vitest for TypeScript. Kernels are tested against a scalar reference implementation.
- **Third-party code**: code adapted from huggingface/candle or other projects keeps a header naming the upstream file and license, and is listed in `THIRD_PARTY.md`.
- **Generated files are not committed**: `packages/webslm/wasm/`, `dist/`, `apps/demo/public/coi-serviceworker.min.js`.

## Checks

Run before pushing (CI runs the same):

```sh
cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings
cargo clippy --target wasm32-unknown-unknown -p webslm-core -p webslm-ops -p webslm-gpu -p webslm-cpu -p webslm-models -p webslm-wasm -- -D warnings
cargo test --workspace
cargo xtask build-wasm --release
pnpm install && pnpm -r build && pnpm -r typecheck && pnpm -r test
```

The `wasm-bindgen` CLI version must match the `wasm-bindgen` crate pinned in the root `Cargo.toml`; `cargo xtask build-wasm` checks it. When bumping the crate, bump the CLI version in `.github/workflows/` too.

## Git

- One issue, one branch: `issue-<number>-<slug>`.
- Commits must be signed (`git log --format='%h %G?' -1` shows `G`). Never disable signing to get a commit through.
- Commit messages and pull requests describe the change and its reason; no tool attribution trailers.
