# webslm

Run small language and vision-language models in the browser, straight from their original Hugging Face checkpoints, on WebGPU or the CPU (Rust compiled to WebAssembly).

No conversion step, no custom format: webslm reads `config.json`, `tokenizer.json` and `*.safetensors` from the Hub, streaming weights with HTTP Range requests.

**Status: early development.** The repository is scaffolded; no model runs yet. Demo: <https://maxgfr.github.io/webslm/>.

## Planned models

SmolLM2, Qwen3, Qwen3.5, LFM2.5, LFM3 and SmolVLM, starting with their smallest checkpoints.

## Planned architecture

```text
apps/demo            Vite + React demo, deployed to GitHub Pages
packages/webslm      npm package: engine in a Web Worker, typed TS API
packages/webslm-react  npm package: React hooks
crates/webslm-wasm   wasm-bindgen entry point, built into packages/webslm/wasm/
crates/webslm-models model architectures, written once against the Backend trait
crates/webslm-gpu    WebGPU backend (wgpu + WGSL kernels)
crates/webslm-cpu    CPU backend (wasm SIMD128, optional threads)
crates/webslm-ops    Backend trait: the op set every backend implements
crates/webslm-core   safetensors header parsing, config.json, shared types
xtask                build automation (`cargo xtask build-wasm`)
```

The engine runs in a Web Worker. It picks WebGPU when an adapter is available and falls back to the CPU backend otherwise; multithreaded CPU kernels need a cross-origin isolated page (the demo uses [coi-serviceworker](https://github.com/gzuidhof/coi-serviceworker) on GitHub Pages).

## Build locally

Requirements: Rust (the toolchain in `rust-toolchain.toml` is installed automatically by rustup), the `wasm-bindgen` CLI matching the `wasm-bindgen` crate pinned in `Cargo.toml`, Node.js 22.12+ and pnpm (via `corepack enable`). `wasm-opt` from [binaryen](https://github.com/WebAssembly/binaryen) is optional and used for release builds when found.

```sh
cargo install --locked wasm-bindgen-cli --version 0.2.128
pnpm install && pnpm build:wasm && pnpm dev
```

Other commands:

```sh
pnpm build        # wasm + all packages + demo
pnpm test         # vitest in every package
pnpm typecheck    # tsc --noEmit in every package (run after a build)
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
```

## License

[MIT](LICENSE). Some kernels and model logic will be adapted from [huggingface/candle](https://github.com/huggingface/candle); see [THIRD_PARTY.md](THIRD_PARTY.md).
