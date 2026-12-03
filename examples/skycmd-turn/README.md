# A skycmd model on webslm

A Rust crate that runs [maxgfr/skycmd](https://github.com/maxgfr/skycmd)'s
`s6-ear2-nano` on webslm's public API, from its own GGUF file
(`general.architecture = "skycmd-turn"`), without changing webslm.

`s6-ear2-nano` is an end-of-turn detector: it reads the last 4 s of audio as
400 hops of 43 features (40 log10 mel values, f0, voicing, energy), groups
them 8 by 8 into 50 positions and gives the probability that the speaker has
finished. Its network is a small encoder:

- a projection of each position, then four pre-norm blocks (LayerNorm
  without bias, fused QKV, rotate-half RoPE, full bidirectional attention,
  a GELU feed-forward) whose matrices are **ternary**: each weight is
  `t · γ_row` with `t ∈ {−1, 0, +1}`, stored 2 bits per weight in an `I8`
  tensor `{name}.tq` next to one scale per row `{name}.scale`;
- a final LayerNorm, attention pooling over the positions and a two-layer
  head; the probability is `σ(logit / temperature)`.

The encoder runs on webslm: the GGUF reader (`GgufSource`, metadata and
tensor directory), the `Loader`, the public blocks (`Linear`, `LayerNorm`)
and the backend ops (`matmul`, `matmul_add`, `rope`, `encoder_attention`,
`gelu`), so on the CPU (native or wasm32) or WebGPU. The crate adds what is
specific to skycmd: the configuration from the `skycmd-turn.*` keys, the
decoding of the ternary matrices (expanded to f32 at load: webslm has no
ternary format, and f32 is how sky-infer computes them by default), the
window normalization of skycmd's front end, and the pooling and head, a
few thousand operations computed on the host from the hidden states.

```rust
let model = TurnModel::load(LocalDirSource::new(dir), "s6-ear2-nano.gguf", CpuBackend, WeightFormat::F32).await?;
let out = model.decide_hops(&hops, n).await?; // the last 400 hops of [n, 43] features
let finished = model.is_end(&out, model.config.threshold_p85);
```

The audio front end (log-mel, f0 and voicing from 16 kHz PCM) is not
ported: the input is skycmd's hops.

## Tests

`tests/turn.rs` compares the decisions with sky-infer itself, at skycmd
commit `57993c58e7b3da78e64f674b10ed230921cd647a` in its default mode
(f32 compute), and is skipped without the model file:

```sh
dir=fixtures/cache/maxgfr__skycmd; mkdir -p $dir
curl -fL -o $dir/s6-ear2-nano.gguf \
  https://raw.githubusercontent.com/maxgfr/skycmd/57993c58e7b3da78e64f674b10ed230921cd647a/site/public/models/s6-ear2-nano.gguf
cargo test -p webslm-example-skycmd-turn -- --nocapture
```

On nine windows (pseudo-random features of 8, 13, 57, 200, 399, 400 and
640 hops, and the features of sky-infer's own benchmark signal, 447 hops):

- the same number of positions and the same decision at both thresholds of
  the file (0.5 and `threshold_p85`) on every window;
- the probability within 3.6e-7 on eight windows and 1.07e-6 on the
  one-position `remainder` window (13 hops). That window is ill-conditioned:
  its pooled vectors agree within 5.5e-7 relative, but its logit moves by
  about ten times as much. sky-infer's own two exact modes
  (`TernaryCompute::F32` and `Packed`, which differ only in summation
  order) are 9.5e-7 apart on it, and 1.8e-7 at most on the others;
- on the GPU (WebGPU through wgpu), the probability within 8.3e-7.

`cargo xtask test-wasm` runs the same test in wasm32 (SIMD128 and relaxed
SIMD).

`reference/` is the other side: a crate of its own (not in webslm's
workspace) that builds sky-infer at the pinned commit. `fixture` writes
`tests/fixtures/turn_reference.json` and `speech_hops.f32`; `bench` times
sky-infer like `examples/bench.rs` times webslm.

## Latency

One decision on a full window (the benchmark signal, 50 positions), median
of 1,000 after a warm-up, Apple M5, one thread, wasm32 under Node 24's WASI
(`scripts/wasi/run.mjs`); both engines alternated in the same session, the
median of three runs each:

| | webslm | sky-infer |
| --- | --- | --- |
| wasm32, SIMD128 | 2.66 ms | 2.54 ms |
| wasm32, relaxed SIMD | 2.32 ms | 2.05 ms |
| native, one thread (`WEBSLM_THREADS=1`) | 1.65 ms | 1.50 ms |
| native, webslm's threads | 0.70 ms | |

On a quieter machine sky-infer's SIMD128 time is the 2.39 ms skycmd
publishes for this model. Nearly
all of the time goes to f32 matmuls of 50 rows (about 65 million
multiply-adds per decision), which run on webslm's f32 GEMM tiles from
three activation rows on (`webslm_cpu::kernels::gemm`: activation rows
packed into panels, outer-product register tiles, each output summed in
the 16-lane order of the one-row kernels), as do the scores and outputs
of the encoder's attention. That order (16 sums per output, combined in
a fixed tree) is what keeps a matmul's bits independent of its row
count; it costs four passes per tile and 15 additions per four outputs,
where sky-infer sums each output in one chain. The weights are stored in
a lane layout so that each pass ends with the sum of its four lanes
rather than keeping them for the last pass: under V8, which spilled the
kept sums to memory, that made the relaxed SIMD build 4 to 6% faster
(2.47 to 2.32 ms; SIMD128 and native within 2%). With 160 values per row (most of
this model's matmuls) that is about a sixth of the GEMM's time natively,
more under V8, and up to two fifths for the attention's 80- and 50-value
rows; at 640 values the native tiles run as fast as sky-infer's. The last
`m % 4` rows (two of 50) go to the one-row tiles rather than to a vector
padded with zero rows. GELU, LayerNorm and RoPE are vectorized (a
polynomial normal tail for the erf GELU, sums in f64 lanes, RoPE tables
cached between calls) and write their outputs once.

```sh
cargo run --release -p webslm-example-skycmd-turn --example bench
RUSTFLAGS="-C target-feature=+simd128,+relaxed-simd" cargo build --release \
  -p webslm-example-skycmd-turn --example bench --target wasm32-wasip1
node scripts/wasi/run.mjs target/wasm32-wasip1/release/examples/bench.wasm
```
