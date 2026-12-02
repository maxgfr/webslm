//! Latency of one sky-infer decision on a full window, timed like
//! `examples/bench.rs` times webslm: the hops of sky-infer's benchmark
//! signal, `decide_hops` after a warm-up, the model prepared as
//! `TurnDetector` prepares it.
//!
//! Usage: `bench <s6-ear2-nano.gguf> [--iters N] [--warmup W]`

use std::time::Instant;

use sky_infer::TernaryCompute;
use sky_infer::turn::TurnModel;
use skycmd_turn_reference::speech_hops;

fn main() {
    let mut args = std::env::args().skip(1);
    let gguf = args.next().expect("usage: bench <s6-ear2-nano.gguf> [--iters N] [--warmup W]");
    let (mut iters, mut warmup) = (1000usize, 50usize);
    while let Some(arg) = args.next() {
        let value = args.next().and_then(|v| v.parse().ok());
        match arg.as_str() {
            "--iters" => iters = value.expect("--iters N"),
            "--warmup" => warmup = value.expect("--warmup N"),
            other => panic!("unexpected argument {other}"),
        }
    }
    let bytes = std::fs::read(gguf).expect("read the GGUF file");
    let mut model = TurnModel::from_bytes(&bytes).expect("load");
    model.prepare_compute(TernaryCompute::Auto);
    let (hops, n) = speech_hops();
    let mut prob = 0.0;
    for _ in 0..warmup {
        prob = model.decide_hops(&hops, n).unwrap().prob;
    }
    let mut times = Vec::with_capacity(iters);
    for _ in 0..iters {
        let start = Instant::now();
        prob = model.decide_hops(&hops, n).unwrap().prob;
        times.push(start.elapsed().as_secs_f64() * 1e6);
    }
    times.sort_by(f64::total_cmp);
    let at = |q: f64| times[((times.len() - 1) as f64 * q).round() as usize];
    println!(
        "{{\"engine\": \"sky-infer\", \"iters\": {iters}, \"median_us\": {:.1}, \"p95_us\": {:.1}, \"prob\": {prob}}}",
        at(0.5),
        at(0.95)
    );
}
