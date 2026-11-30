//! A backend-agnostic test suite.
//!
//! [`run`] drives every op of a [`Backend`] on pseudo-random inputs and
//! compares the results with [`mod@reference`]. Backends call
//! it from their own tests (with whatever executor resolves their
//! [`Backend::read`] futures), so the CPU and GPU kernels are held to the
//! same ground truth.

use crate::reference;
use crate::{AttentionParams, Backend, HostWeight, Rope, WeightFormat};

/// Deterministic pseudo-random values in `[-scale, scale]`.
pub fn random(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..n)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let unit = (state >> 40) as f32 / (1u64 << 24) as f32;
            (unit * 2.0 - 1.0) * scale
        })
        .collect()
}

/// Fails with a description of the first element of `actual` that is
/// further than `atol + rtol * |expected|` from `expected`.
pub fn assert_close(
    what: &str,
    actual: &[f32],
    expected: &[f32],
    atol: f32,
    rtol: f32,
) -> Result<(), String> {
    if actual.len() != expected.len() {
        return Err(format!(
            "{what}: {} values, expected {}",
            actual.len(),
            expected.len()
        ));
    }
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        // Written so that NaN fails the check.
        let within = (a - e).abs() <= atol + rtol * e.abs();
        if !within {
            return Err(format!("{what}: element {i} is {a}, expected {e}"));
        }
    }
    Ok(())
}

fn err<E: std::fmt::Display>(what: &str) -> impl FnOnce(E) -> String + '_ {
    move |e| format!("{what}: {e}")
}

async fn read<B: Backend>(backend: &B, t: &B::Tensor) -> Result<Vec<f32>, String> {
    backend.read(t).await.map_err(err("read"))
}

/// Runs every check; returns the first failure.
pub async fn run<B: Backend>(backend: &B) -> Result<(), String> {
    check_matmul(backend).await?;
    check_embedding(backend).await?;
    check_elementwise(backend).await?;
    check_norms(backend).await?;
    check_rope(backend).await?;
    check_attention(backend).await?;
    check_conv(backend).await?;
    check_slicing(backend).await?;
    Ok(())
}

/// Matmul for every supported weight format, decode (`m = 1`) and prefill.
pub async fn check_matmul<B: Backend>(backend: &B) -> Result<(), String> {
    let (k, n) = (96, 40);
    let w = random(n * k, 1, 0.5);
    for format in WeightFormat::ALL {
        if !backend.supports_format(format) {
            continue;
        }
        let host = HostWeight::from_f32(n, k, &w, format).map_err(err("quantize"))?;
        // Compare against the dequantized weight: only the kernel is tested.
        let wq = host.dequantize();
        let weight = backend.upload_weight(host).map_err(err("upload"))?;
        if backend.weight_shape(&weight) != [n, k] {
            return Err(format!("{format}: wrong weight shape"));
        }
        for m in [1, 5] {
            let x = random(m * k, 2 + m as u64, 1.0);
            let xt = backend.tensor(&x, [m, k]).map_err(err("tensor"))?;
            let y = backend.matmul(&xt, &weight).map_err(err("matmul"))?;
            if backend.shape(&y) != [m, n] {
                return Err(format!("{format}: matmul shape {:?}", backend.shape(&y)));
            }
            let expected = reference::matmul(&x, &wq, m, k, n);
            let got = read(backend, &y).await?;
            let what = format!("matmul {format} m={m}");
            if format.is_block_quantized() {
                let bound = activation_rounding_bound(&x, &wq, m, k, n);
                for (i, ((&a, &e), &b)) in got.iter().zip(&expected).zip(&bound).enumerate() {
                    if (a - e).abs() > 1e-4 + 1e-4 * e.abs() + b {
                        return Err(format!("{what}: element {i} is {a}, expected {e}"));
                    }
                }
            } else {
                assert_close(&what, &got, &expected, 1e-4, 1e-4)?;
            }
        }
    }
    Ok(())
}

/// Largest error that quantizing the activations to 8-bit blocks of 32
/// (ggml's `vec_dot_type` for Q8_0 and Q4_0 weights) adds to each output of
/// `x · wᵀ`: half a quantization step per value, `Σ_b max|x_b| / 254 ·
/// Σ_{j ∈ b} |w_j|`. Backends may quantize activations this way for
/// block-quantized weights; exact f32 kernels stay far inside the bound.
fn activation_rounding_bound(x: &[f32], w: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    const BLOCK: usize = 32;
    let mut bound = vec![0f32; m * n];
    for i in 0..m {
        let xr = &x[i * k..(i + 1) * k];
        for j in 0..n {
            let wr = &w[j * k..(j + 1) * k];
            bound[i * n + j] = xr
                .chunks(BLOCK)
                .zip(wr.chunks(BLOCK))
                .map(|(xb, wb)| {
                    let amax = xb.iter().fold(0f32, |a, v| a.max(v.abs()));
                    amax / 254.0 * wb.iter().map(|v| v.abs()).sum::<f32>()
                })
                .sum::<f32>()
                * 1.001;
        }
    }
    bound
}

/// Embedding gather from a quantized table.
pub async fn check_embedding<B: Backend>(backend: &B) -> Result<(), String> {
    let (vocab, dim) = (10, 64);
    let table = random(vocab * dim, 3, 1.0);
    for format in [WeightFormat::F32, WeightFormat::Q8_0] {
        if !backend.supports_format(format) {
            continue;
        }
        let host = HostWeight::from_f32(vocab, dim, &table, format).map_err(err("quantize"))?;
        let deq = host.dequantize();
        let weight = backend.upload_weight(host).map_err(err("upload"))?;
        let ids = [3u32, 0, 9, 3];
        let y = backend.embedding(&weight, &ids).map_err(err("embedding"))?;
        let expected: Vec<f32> = ids
            .iter()
            .flat_map(|&i| deq[i as usize * dim..][..dim].to_vec())
            .collect();
        assert_close(
            &format!("embedding {format}"),
            &read(backend, &y).await?,
            &expected,
            0.0,
            0.0,
        )?;
        if backend.embedding(&weight, &[10]).is_ok() {
            return Err("embedding accepted an out-of-range id".to_owned());
        }
    }
    Ok(())
}

/// Add, mul (with row broadcasting), SwiGLU and softmax.
pub async fn check_elementwise<B: Backend>(backend: &B) -> Result<(), String> {
    let (m, c) = (3, 20);
    let a = random(m * c, 4, 2.0);
    let b = random(m * c, 5, 2.0);
    let row = random(c, 6, 2.0);
    let at = backend.tensor(&a, [m, c]).map_err(err("tensor"))?;
    let bt = backend.tensor(&b, [m, c]).map_err(err("tensor"))?;
    let rt = backend.tensor(&row, [1, c]).map_err(err("tensor"))?;

    let sum: Vec<f32> = a.iter().zip(&b).map(|(x, y)| x + y).collect();
    let y = backend.add(&at, &bt).map_err(err("add"))?;
    assert_close("add", &read(backend, &y).await?, &sum, 0.0, 0.0)?;
    let bias: Vec<f32> = a.iter().enumerate().map(|(i, x)| x + row[i % c]).collect();
    let y = backend.add(&at, &rt).map_err(err("add bias"))?;
    assert_close("add broadcast", &read(backend, &y).await?, &bias, 0.0, 0.0)?;
    let prod: Vec<f32> = a.iter().zip(&b).map(|(x, y)| x * y).collect();
    let y = backend.mul(&at, &bt).map_err(err("mul"))?;
    assert_close("mul", &read(backend, &y).await?, &prod, 0.0, 0.0)?;

    let y = backend.swiglu(&at, &bt).map_err(err("swiglu"))?;
    assert_close(
        "swiglu",
        &read(backend, &y).await?,
        &reference::swiglu(&a, &b),
        1e-6,
        1e-5,
    )?;
    let y = backend.softmax(&at).map_err(err("softmax"))?;
    assert_close(
        "softmax",
        &read(backend, &y).await?,
        &reference::softmax(&a, c),
        1e-7,
        1e-5,
    )?;

    let short = backend.tensor(&a[..c * 2], [2, c]).map_err(err("tensor"))?;
    if backend.add(&at, &short).is_ok() {
        return Err("add accepted mismatched shapes".to_owned());
    }
    Ok(())
}

/// Full-row and per-head RMSNorm, with and without the `1 + w` offset.
pub async fn check_norms<B: Backend>(backend: &B) -> Result<(), String> {
    let (m, c) = (4, 64);
    let x = random(m * c, 7, 3.0);
    let xt = backend.tensor(&x, [m, c]).map_err(err("tensor"))?;
    for (d, unit_offset) in [(64, false), (16, false), (64, true)] {
        let w = random(d, 8 + d as u64, 1.0);
        let wt = backend.tensor(&w, [1, d]).map_err(err("tensor"))?;
        let y = backend
            .rms_norm(&xt, &wt, 1e-6, unit_offset)
            .map_err(err("rms_norm"))?;
        let expected = reference::rms_norm(&x, &w, 1e-6, unit_offset);
        assert_close(
            &format!("rms_norm d={d} offset={unit_offset}"),
            &read(backend, &y).await?,
            &expected,
            1e-6,
            1e-5,
        )?;
    }
    Ok(())
}

/// Full and partial RoPE at arbitrary positions.
pub async fn check_rope<B: Backend>(backend: &B) -> Result<(), String> {
    let (heads, head_dim) = (3, 16);
    let c = heads * head_dim;
    let positions = [0u32, 7, 3, 1000];
    let x = random(positions.len() * c, 9, 1.0);
    let xt = backend
        .tensor(&x, [positions.len(), c])
        .map_err(err("tensor"))?;
    for rotary_dim in [16, 8] {
        let inv_freq = (0..rotary_dim)
            .step_by(2)
            .map(|i| 1.0 / 10_000f32.powf(i as f32 / rotary_dim as f32))
            .collect();
        let rope = Rope {
            head_dim,
            rotary_dim,
            inv_freq,
            attention_scaling: 1.0,
        };
        let y = backend.rope(&xt, &positions, &rope).map_err(err("rope"))?;
        let expected = reference::rope(&x, c, &positions, &rope);
        assert_close(
            &format!("rope rotary_dim={rotary_dim}"),
            &read(backend, &y).await?,
            &expected,
            1e-5,
            1e-5,
        )?;
    }
    Ok(())
}

/// GQA attention: prefill then decode, full and sliding window, plus
/// truncation of the cache.
pub async fn check_attention<B: Backend>(backend: &B) -> Result<(), String> {
    let (h, kvh, d) = (4, 2, 8);
    let total = 7;
    let q = random(total * h * d, 10, 1.0);
    let k = random(total * kvh * d, 11, 1.0);
    let v = random(total * kvh * d, 12, 1.0);
    for window in [None, Some(3)] {
        let mut cache = backend.kv_cache(kvh, d, 16).map_err(err("kv_cache"))?;
        // Prefill 5 positions, then decode 2 one by one.
        for (start, len) in [(0, 5), (5, 1), (6, 1)] {
            let qt = backend
                .tensor(&q[start * h * d..][..len * h * d], [len, h * d])
                .map_err(err("tensor"))?;
            let kt = backend
                .tensor(&k[start * kvh * d..][..len * kvh * d], [len, kvh * d])
                .map_err(err("tensor"))?;
            let vt = backend
                .tensor(&v[start * kvh * d..][..len * kvh * d], [len, kvh * d])
                .map_err(err("tensor"))?;
            backend
                .kv_append(&mut cache, &kt, &vt)
                .map_err(err("kv_append"))?;
            let params = AttentionParams {
                num_heads: h,
                num_kv_heads: kvh,
                head_dim: d,
                scale: 1.0 / (d as f32).sqrt(),
                start_pos: start,
                sliding_window: window,
            };
            let y = backend
                .attention(&qt, &cache, &params)
                .map_err(err("attention"))?;
            let expected = reference::attention(
                &q[start * h * d..][..len * h * d],
                &k[..(start + len) * kvh * d],
                &v[..(start + len) * kvh * d],
                &params,
            );
            assert_close(
                &format!("attention window={window:?} start={start}"),
                &read(backend, &y).await?,
                &expected,
                1e-5,
                1e-4,
            )?;
        }
        if backend.kv_len(&cache) != total {
            return Err("kv_len after appends".to_owned());
        }
        backend.kv_truncate(&mut cache, 2);
        if backend.kv_len(&cache) != 2 {
            return Err("kv_len after truncate".to_owned());
        }
    }
    Ok(())
}

/// Causal conv1d: a prefill split in two chunks must match one pass.
pub async fn check_conv<B: Backend>(backend: &B) -> Result<(), String> {
    let (c, kernel, m) = (6, 3, 5);
    let x = random(m * c, 13, 1.0);
    let w = random(c * kernel, 14, 1.0);
    let bias = random(c, 15, 1.0);
    let wt = backend.tensor(&w, [c, kernel]).map_err(err("tensor"))?;
    let bt = backend.tensor(&bias, [1, c]).map_err(err("tensor"))?;
    let (expected, _) =
        reference::causal_conv1d(&x, c, &w, kernel, Some(&bias), &vec![0.0; (kernel - 1) * c]);

    let mut state = backend.conv_state(c, kernel).map_err(err("conv_state"))?;
    let mut got = Vec::new();
    // Chunks of 1 (shorter than the history), then 3, then 1.
    for (start, len) in [(0, 1), (1, 3), (4, 1)] {
        let xt = backend
            .tensor(&x[start * c..][..len * c], [len, c])
            .map_err(err("tensor"))?;
        let y = backend
            .causal_conv1d(&xt, &wt, Some(&bt), &mut state)
            .map_err(err("conv1d"))?;
        got.extend(read(backend, &y).await?);
    }
    assert_close("causal_conv1d", &got, &expected, 1e-6, 1e-5)?;

    backend.conv_reset(&mut state);
    let xt = backend.tensor(&x, [m, c]).map_err(err("tensor"))?;
    let y = backend
        .causal_conv1d(&xt, &wt, None, &mut state)
        .map_err(err("conv1d"))?;
    let (expected, _) =
        reference::causal_conv1d(&x, c, &w, kernel, None, &vec![0.0; (kernel - 1) * c]);
    assert_close(
        "causal_conv1d after reset",
        &read(backend, &y).await?,
        &expected,
        1e-6,
        1e-5,
    )
}

/// Column and row slices.
pub async fn check_slicing<B: Backend>(backend: &B) -> Result<(), String> {
    let (m, c) = (3, 10);
    let x: Vec<f32> = (0..m * c).map(|i| i as f32).collect();
    let xt = backend.tensor(&x, [m, c]).map_err(err("tensor"))?;
    let parts = backend.split_cols(&xt, &[2, 5, 3]).map_err(err("split"))?;
    let mid = read(backend, &parts[1]).await?;
    let expected: Vec<f32> = (0..m)
        .flat_map(|r| (2..7).map(move |j| (r * c + j) as f32))
        .collect();
    assert_close("split_cols", &mid, &expected, 0.0, 0.0)?;
    let last = backend.slice_rows(&xt, 2, 1).map_err(err("slice_rows"))?;
    assert_close(
        "slice_rows",
        &read(backend, &last).await?,
        &x[20..],
        0.0,
        0.0,
    )?;
    if backend.slice_cols(&xt, 8, 3).is_ok() {
        return Err("slice_cols accepted an out-of-range slice".to_owned());
    }
    Ok(())
}
