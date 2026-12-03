//! GPU decode micro-benchmark: the cost of one recorded dispatch and the
//! bandwidth of the matrix-vector kernels.
//!
//! ```sh
//! cargo run --release -p webslm-gpu --example dispatch
//! ```
//!
//! Records `N` dispatches of one op back to back, waits for them, and
//! prints the time per dispatch and the weight bytes read per second.

#[cfg(not(target_arch = "wasm32"))]
fn main() {
    use std::time::Instant;

    use pollster::block_on;
    use webslm_core::{HostWeight, WeightFormat};
    use webslm_gpu::GpuBackend;
    use webslm_ops::Backend;

    let b = block_on(GpuBackend::new()).expect("GPU");
    println!("{}", b.adapter_info().name);
    let time = |what: &str, n: usize, bytes: usize, f: &mut dyn FnMut()| {
        f();
        block_on(b.synchronize()).unwrap();
        let start = Instant::now();
        for _ in 0..n {
            f();
        }
        block_on(b.synchronize()).unwrap();
        let s = start.elapsed().as_secs_f64() / n as f64;
        println!(
            "{what:40} {:8.1} us/dispatch {:8.1} GB/s",
            s * 1e6,
            bytes as f64 / s / 1e9
        );
    };
    let x = b.tensor(&vec![0.01f32; 960], [1, 960]).unwrap();
    let small = b.tensor(&vec![0.01f32; 960], [1, 960]).unwrap();
    time("add [1, 960]", 2000, 0, &mut || {
        let _ = b.add(&small, &small).unwrap();
    });
    for (n, k, format) in [
        (960usize, 960usize, WeightFormat::Q4_0),
        (5120, 960, WeightFormat::Q4_0),
        (960, 2560, WeightFormat::Q4_0),
        (49152, 960, WeightFormat::Q8_0),
        (960, 960, WeightFormat::Q8_0),
    ] {
        let w = b
            .upload_weight(HostWeight::from_f32(n, k, &vec![0.01f32; n * k], format).unwrap())
            .unwrap();
        let xk = b.tensor(&vec![0.01f32; k], [1, k]).unwrap();
        let bytes = n * k * if format == WeightFormat::Q8_0 { 34 } else { 18 } / 32;
        time(
            &format!("matvec {format} [{n}, {k}]"),
            500,
            bytes,
            &mut || {
                let _ = b.matmul(&xk, &w).unwrap();
            },
        );
    }
    // A few activation rows at once (speculative verification passes):
    // the weights are read once for every row.
    for (n, k, format) in [
        (2560usize, 960usize, WeightFormat::Q8_0),
        (49152, 960, WeightFormat::Q8_0),
    ] {
        let w = b
            .upload_weight(HostWeight::from_f32(n, k, &vec![0.01f32; n * k], format).unwrap())
            .unwrap();
        let bytes = n * k * 34 / 32;
        for m in [1usize, 2, 3, 4, 8, 16] {
            let xm = b.tensor(&vec![0.01f32; m * k], [m, k]).unwrap();
            time(
                &format!("matvec {format} [{n}, {k}] x {m} rows"),
                500,
                bytes,
                &mut || {
                    let _ = b.matmul(&xm, &w).unwrap();
                },
            );
        }
    }
    drop(x);

    // Attention of one query against 192 cached positions (SmolLM2-360M:
    // 15 heads, 5 kv heads of 64), and its inputs (RoPE, cache append).
    let (h, kvh, d, len) = (15usize, 5usize, 64usize, 192usize);
    let mut cache = b.kv_cache(kvh, d, 4096).unwrap();
    let rows = b
        .tensor(&vec![0.01f32; len * kvh * d], [len, kvh * d])
        .unwrap();
    b.kv_append(&mut cache, &rows, &rows).unwrap();
    let q = b.tensor(&vec![0.01f32; h * d], [1, h * d]).unwrap();
    let params = webslm_ops::AttentionParams {
        num_heads: h,
        num_kv_heads: kvh,
        head_dim: d,
        scale: 0.125,
        start_pos: len - 1,
        sliding_window: None,
    };
    // Keep the cache at `len` positions: attention only reads it.
    let mut shorter = b.kv_cache(kvh, d, 4096).unwrap();
    let prefix = b
        .tensor(&vec![0.01f32; (len - 1) * kvh * d], [len - 1, kvh * d])
        .unwrap();
    b.kv_append(&mut shorter, &prefix, &prefix).unwrap();
    time("attention [1 x 192]", 1000, 0, &mut || {
        let _ = b.attention(&q, &cache, &params).unwrap();
    });
    let kv = b.tensor(&vec![0.01f32; kvh * d], [1, kvh * d]).unwrap();
    let rope = webslm_ops::Rope::new(d, vec![0.5; d / 2]);
    let qn = b.tensor(&vec![1.0f32; d], [1, d]).unwrap();
    time(
        "attention_inputs (norms, rope, append)",
        300,
        0,
        &mut || {
            b.kv_truncate(&mut shorter, len - 1);
            let _ = b
                .attention_inputs(
                    &q,
                    &kv,
                    &kv,
                    Some((&qn, &qn, 1e-6)),
                    &[191],
                    &rope,
                    &mut shorter,
                )
                .unwrap();
        },
    );
}

#[cfg(target_arch = "wasm32")]
fn main() {}
