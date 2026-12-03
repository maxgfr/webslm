//! Single-threaded throughput of the matmul kernels of every supported
//! kernel set, in billions of multiply-adds per second (best of several
//! runs, so other load on the machine matters less).
//!
//! ```text
//! cargo run --release -p webslm-cpu --example kernels [-- n k [m]]
//! ```
//!
//! Runs natively and, built for `wasm32-wasip1`, under Node (see
//! `scripts/wasi/run.mjs`).

use std::time::Instant;

use webslm_core::{HostWeight, WeightFormat};
use webslm_cpu::{Activations, Isa, Kernels, kernels};

fn random(n: usize, seed: u64) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..n)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

/// Best time of `runs` calls of `f`, in seconds.
fn best(runs: usize, mut f: impl FnMut()) -> f64 {
    (0..runs)
        .map(|_| {
            let start = Instant::now();
            f();
            start.elapsed().as_secs_f64()
        })
        .fold(f64::INFINITY, f64::min)
}

fn main() {
    let args: Vec<usize> = std::env::args()
        .skip(1)
        .map(|a| a.parse().expect("n and k must be numbers"))
        .collect();
    let (n, k, rows) = match args[..] {
        [n, k] => (n, k, 64),
        [n, k, m] => (n, k, m),
        _ => (1536, 576, 64),
    };
    let w = random(n * k, 1);
    println!("matmul [m, {k}] x [{n}, {k}]^T, GMAC/s, 1 thread");
    println!(
        "{:<14} {:<10} {:>5} {:>9} {:>9}",
        "kernels",
        "format",
        "mode",
        "m=1",
        format!("m={rows}")
    );
    #[cfg(not(target_arch = "wasm32"))]
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("pool");
    for (format, activations) in [
        (WeightFormat::F32, Activations::Quantized),
        (WeightFormat::Q8_0, Activations::Quantized),
        (WeightFormat::Q8_0, Activations::F32),
        (WeightFormat::Q4_0, Activations::Quantized),
        (WeightFormat::Q4_0_16, Activations::Quantized),
    ] {
        let host = HostWeight::from_f32(n, k, &w, format).expect("weight");
        for isa in Isa::available() {
            for deterministic in [false, true] {
                let table: &Kernels = Kernels::get(isa, deterministic).expect("supported");
                // Quantized kernels, and every scalar kernel, are the same in
                // both modes.
                if deterministic
                    && (isa == Isa::Scalar
                        || (format.is_block_quantized() && activations == Activations::Quantized))
                {
                    continue;
                }
                // Packed panels where the table packs this format; f32
                // weights in the lane layout, as an upload stores them.
                let packed = table
                    .packing
                    .filter(|_| activations == Activations::Quantized)
                    .and_then(|p| kernels::PackedWeight::pack(&host, p));
                let lanes = kernels::LaneWeight::from_host(host.clone()).ok();
                let mut rates = Vec::new();
                for m in [1, rows] {
                    let x = random(m * k, 2);
                    let runs = if m == 1 { 200 } else { 100 };
                    let mut run = || {
                        std::hint::black_box(match (&packed, &lanes) {
                            (Some(w), _) => kernels::matmul_packed(table, activations, &x, m, w),
                            (_, Some(w)) => kernels::matmul_lanes(table, &x, m, w),
                            _ => kernels::matmul_with(table, activations, &x, m, &host),
                        });
                    };
                    #[cfg(not(target_arch = "wasm32"))]
                    let t = pool.install(|| best(runs, &mut run));
                    #[cfg(target_arch = "wasm32")]
                    let t = best(runs, &mut run);
                    rates.push((m * n * k) as f64 / t / 1e9);
                }
                println!(
                    "{:<14} {:<10} {:>5} {:>9.2} {:>9.2}",
                    isa.name(),
                    match (activations, &packed) {
                        (Activations::F32, _) => format!("{format}+f32"),
                        (_, Some(_)) => format!("{format}+pack"),
                        _ => format.to_string(),
                    },
                    if table.fused { "fma" } else { "det" },
                    rates[0],
                    rates[1]
                );
            }
        }
    }
}
