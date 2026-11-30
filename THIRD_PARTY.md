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
| _none yet_  |               |

## coi-serviceworker

- Source: <https://github.com/gzuidhof/coi-serviceworker>
- License: MIT
- Copyright: Guido Zuidhof and contributors

`coi-serviceworker.min.js` is copied unmodified from the npm package into the
demo build (`apps/demo/public/`) so the GitHub Pages site can be
cross-origin isolated.

## Rust and npm dependencies

Crates and npm packages are pulled in as regular dependencies and keep their
own licenses (see `Cargo.lock` and `pnpm-lock.yaml`). The WebAssembly build
statically links Rust crates such as `serde`, `serde_json`, `wasm-bindgen` and
`wgpu`, all available under MIT or MIT OR Apache-2.0.
