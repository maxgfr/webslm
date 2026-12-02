//! Latency of one decision on a full window (400 hops, 50 positions): the
//! hops of sky-infer's benchmark signal (`tests/fixtures/speech_hops.f32`),
//! timed around `decide_hops` after a warm-up, on the CPU backend.
//! `reference/src/bin/bench.rs` times sky-infer the same way.
//!
//! ```sh
//! cargo run --release -p webslm-example-skycmd-turn --example bench -- [--iters N] [--warmup W]
//! # wasm32 (Node's WASI, one thread):
//! RUSTFLAGS="-C target-feature=+simd128" cargo build --release \
//!   -p webslm-example-skycmd-turn --example bench --target wasm32-wasip1
//! node scripts/wasi/run.mjs target/wasm32-wasip1/release/examples/bench.wasm
//! ```
//!
//! Prints one JSON line: median and p95 in microseconds, and the
//! probability of the last decision.

use std::path::Path;
use std::time::Instant;

use pollster::block_on;
use webslm_core::{LocalDirSource, WeightFormat};
use webslm_cpu::CpuBackend;
use webslm_example_skycmd_turn::{CHANNELS, TurnModel};

fn main() {
    let mut iters = 1000usize;
    let mut warmup = 50usize;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let value = args.next().and_then(|v| v.parse().ok());
        match arg.as_str() {
            "--iters" => iters = value.expect("--iters N"),
            "--warmup" => warmup = value.expect("--warmup N"),
            other => panic!("unexpected argument {other}"),
        }
    }
    let crate_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let dir = crate_dir.join("../../fixtures/cache/maxgfr__skycmd");
    let hops: Vec<f32> = std::fs::read(crate_dir.join("tests/fixtures/speech_hops.f32"))
        .expect("speech hops")
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    let n = hops.len() / CHANNELS;
    let model = block_on(TurnModel::load(
        LocalDirSource::new(&dir),
        "s6-ear2-nano.gguf",
        CpuBackend,
        WeightFormat::F32,
    ))
    .expect("load s6-ear2-nano.gguf from fixtures/cache/maxgfr__skycmd");
    let mut prob = 0.0;
    for _ in 0..warmup {
        prob = block_on(model.decide_hops(&hops, n)).unwrap().prob;
    }
    let mut times = Vec::with_capacity(iters);
    for _ in 0..iters {
        let start = Instant::now();
        prob = block_on(model.decide_hops(&hops, n)).unwrap().prob;
        times.push(start.elapsed().as_secs_f64() * 1e6);
    }
    times.sort_by(f64::total_cmp);
    let at = |q: f64| times[((times.len() - 1) as f64 * q).round() as usize];
    println!(
        "{{\"engine\": \"webslm\", \"iters\": {iters}, \"median_us\": {:.1}, \"p95_us\": {:.1}, \"prob\": {prob}}}",
        at(0.5),
        at(0.95)
    );
}
