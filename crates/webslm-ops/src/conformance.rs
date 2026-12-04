//! A backend-agnostic test suite.
//!
//! [`run`] drives every op of a [`Backend`] on pseudo-random inputs and
//! compares the results with [`mod@reference`]. Backends call
//! it from their own tests (with whatever executor resolves their
//! [`Backend::read`] futures), so the CPU and GPU kernels are held to the
//! same ground truth.

use crate::reference;
use crate::{
    Activations, AttentionParams, Backend, Conv2dParams, DeltaNetParams, EncoderAttentionParams,
    Gelu, HostWeight, KV_GROUP, KvCacheOptions, KvDtype, LinearAttentionParams, Rope,
    SequenceAttentionParams, Unary, WeightFormat,
};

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
    check_ring_attention(backend).await?;
    check_kv_layouts(backend).await?;
    check_kv_eviction(backend).await?;
    check_kv_export(backend).await?;
    check_conv(backend).await?;
    check_slicing(backend).await?;
    check_gating(backend).await?;
    check_delta_net(backend).await?;
    check_vision(backend).await?;
    check_image(backend).await?;
    check_sequence_attention(backend).await?;
    check_linear_attention(backend).await?;
    check_depthwise_conv(backend).await?;
    check_top_k(backend).await?;
    check_fusions(backend).await?;
    check_block_fusions(backend).await?;
    check_dispatch_fusions(backend).await?;
    check_synchronize(backend).await?;
    Ok(())
}

/// Attention over a whole sequence: causal and bidirectional, grouped
/// queries, soft-capped scores (caps small enough to change them), more
/// keys than queries, and heads of 8 to 300 values (above 256, the GPU's
/// wide-head kernel). Tolerance `1e-5` absolute and relative.
pub async fn check_sequence_attention<B: Backend>(backend: &B) -> Result<(), String> {
    for (m, n, h, kvh, d, causal, softcap, seed) in [
        (37, 37, 4, 2, 16, true, Some(2.0), 300),
        (5, 9, 2, 1, 64, true, None, 301),
        (10, 24, 3, 3, 8, false, None, 302),
        (70, 70, 2, 2, 256, true, Some(50.0), 303),
        (20, 33, 2, 1, 300, true, Some(1.5), 304),
        (12, 7, 2, 2, 300, false, None, 305),
        (1, 1, 1, 1, 4, true, None, 306),
    ] {
        let q = random(m * h * d, seed, 1.0);
        let k = random(n * kvh * d, seed + 10, 1.0);
        let v = random(n * kvh * d, seed + 20, 1.0);
        let p = SequenceAttentionParams {
            num_heads: h,
            num_kv_heads: kvh,
            head_dim: d,
            // Scores of a few units, so that the small caps bite.
            scale: 4.0 / (d as f32).sqrt(),
            causal,
            softcap,
        };
        let qt = backend.tensor(&q, [m, h * d]).map_err(err("tensor"))?;
        let kt = backend.tensor(&k, [n, kvh * d]).map_err(err("tensor"))?;
        let vt = backend.tensor(&v, [n, kvh * d]).map_err(err("tensor"))?;
        let y = backend
            .sequence_attention(&qt, &kt, &vt, &p)
            .map_err(err("sequence_attention"))?;
        if backend.shape(&y) != [m, h * d] {
            return Err(format!("sequence_attention shape {:?}", backend.shape(&y)));
        }
        assert_close(
            &format!(
                "sequence_attention {m}x{n} heads={h}/{kvh} d={d} causal={causal} cap={softcap:?}"
            ),
            &read(backend, &y).await?,
            &reference::sequence_attention(&q, &k, &v, &p),
            1e-5,
            1e-5,
        )?;
        let bad = SequenceAttentionParams {
            num_kv_heads: kvh + 1,
            ..p
        };
        if backend.sequence_attention(&qt, &kt, &vt, &bad).is_ok() {
            return Err("sequence_attention accepted mismatched heads".to_owned());
        }
    }
    Ok(())
}

/// Linear attention over non-negative queries and keys (what a ReLU
/// feature map yields): heads of 4 to 32 values, more keys than queries.
/// Tolerance `1e-5` absolute, `1e-4` relative (f32 sums over the keys).
pub async fn check_linear_attention<B: Backend>(backend: &B) -> Result<(), String> {
    for (m, n, h, d, seed) in [
        (50, 50, 3, 8, 310),
        (70, 130, 2, 32, 311),
        (1, 1, 1, 4, 312),
        (64, 64, 36, 32, 313),
    ] {
        let relu = |x: Vec<f32>| x.into_iter().map(|v| v.max(0.0)).collect::<Vec<_>>();
        let q = relu(random(m * h * d, seed, 1.0));
        let k = relu(random(n * h * d, seed + 10, 1.0));
        let v = random(n * h * d, seed + 20, 1.0);
        let p = LinearAttentionParams {
            num_heads: h,
            head_dim: d,
            eps: 1e-15,
        };
        let qt = backend.tensor(&q, [m, h * d]).map_err(err("tensor"))?;
        let kt = backend.tensor(&k, [n, h * d]).map_err(err("tensor"))?;
        let vt = backend.tensor(&v, [n, h * d]).map_err(err("tensor"))?;
        let y = backend
            .linear_attention(&qt, &kt, &vt, &p)
            .map_err(err("linear_attention"))?;
        if backend.shape(&y) != [m, h * d] {
            return Err(format!("linear_attention shape {:?}", backend.shape(&y)));
        }
        assert_close(
            &format!("linear_attention {m}x{n} heads={h} d={d}"),
            &read(backend, &y).await?,
            &reference::linear_attention(&q, &k, &v, &p),
            1e-5,
            1e-4,
        )?;
        let bad = LinearAttentionParams {
            num_heads: h + 1,
            ..p
        };
        if backend.linear_attention(&qt, &kt, &vt, &bad).is_ok() {
            return Err("linear_attention accepted mismatched heads".to_owned());
        }
    }
    Ok(())
}

/// Depthwise convolutions: 3x3 and 5x5 kernels with "same" padding, a
/// stride of 2, with and without bias. Tolerance `1e-5`.
pub async fn check_depthwise_conv<B: Backend>(backend: &B) -> Result<(), String> {
    for (h, w, c, k, stride, padding, seed) in [
        (5, 7, 6, 3, 1, 1, 320),
        (9, 4, 13, 5, 1, 2, 321),
        (6, 6, 4, 3, 2, 1, 322),
        (1, 1, 3, 3, 1, 1, 323),
    ] {
        let p = Conv2dParams {
            height: h,
            width: w,
            in_channels: c,
            kernel: k,
            stride,
            padding,
        };
        let x = random(h * w * c, seed, 1.0);
        let wt = random(c * k * k, seed + 1, 0.5);
        let b = random(c, seed + 2, 0.5);
        let xt = backend.tensor(&x, [h * w, c]).map_err(err("tensor"))?;
        let wgt = backend.tensor(&wt, [c, k * k]).map_err(err("tensor"))?;
        let bt = backend.tensor(&b, [1, c]).map_err(err("tensor"))?;
        for bias in [Some(&bt), None] {
            let y = backend
                .depthwise_conv2d(&xt, &wgt, bias, &p)
                .map_err(err("depthwise_conv2d"))?;
            let shape = [p.out_height() * p.out_width(), c];
            if backend.shape(&y) != shape {
                return Err(format!("depthwise_conv2d shape {:?}", backend.shape(&y)));
            }
            let expected = reference::depthwise_conv2d(&x, &wt, bias.map(|_| b.as_slice()), &p);
            assert_close(
                &format!(
                    "depthwise_conv2d {h}x{w}x{c} k={k} stride={stride} bias={}",
                    bias.is_some()
                ),
                &read(backend, &y).await?,
                &expected,
                1e-5,
                1e-5,
            )?;
        }
        let short = backend
            .tensor(&wt[..(c - 1) * k * k], [c - 1, k * k])
            .map_err(err("tensor"))?;
        if c > 1 && backend.depthwise_conv2d(&xt, &short, None, &p).is_ok() {
            return Err("depthwise_conv2d accepted a weight of the wrong size".to_owned());
        }
    }
    Ok(())
}

/// The vision encoder ops: LayerNorm with and without bias, both GELUs,
/// bidirectional attention (rows that do not fill a block of 64, heads of
/// 8 to 520 values) and reshapes.
///
/// Tolerances: LayerNorm `1e-5` (f32 sums of 64 to 200 values); GELU
/// `1e-6` absolute, `1e-5` relative (f32 `tanh` and `erf` approximations
/// are within a few ulps); attention `1e-5` absolute and relative.
pub async fn check_vision<B: Backend>(backend: &B) -> Result<(), String> {
    for (m, c) in [(3, 64), (5, 200)] {
        let x = random(m * c, 80 + c as u64, 4.0)
            .iter()
            .map(|v| v + 1.5)
            .collect::<Vec<_>>();
        let w = random(c, 81, 1.0);
        let b = random(c, 82, 1.0);
        let xt = backend.tensor(&x, [m, c]).map_err(err("tensor"))?;
        let wt = backend.tensor(&w, [1, c]).map_err(err("tensor"))?;
        let bt = backend.tensor(&b, [1, c]).map_err(err("tensor"))?;
        for bias in [Some(&bt), None] {
            let y = backend
                .layer_norm(&xt, &wt, bias, 1e-6)
                .map_err(err("layer_norm"))?;
            let expected = reference::layer_norm(&x, &w, bias.map(|_| b.as_slice()), 1e-6);
            assert_close(
                &format!("layer_norm {c} bias={}", bias.is_some()),
                &read(backend, &y).await?,
                &expected,
                1e-5,
                1e-5,
            )?;
        }
        let short = backend
            .tensor(&w[..c - 1], [1, c - 1])
            .map_err(err("tensor"))?;
        if backend.layer_norm(&xt, &short, None, 1e-6).is_ok() {
            return Err("layer_norm accepted a weight of the wrong width".to_owned());
        }
    }

    let x: Vec<f32> = random(4 * 50, 83, 6.0);
    let xt = backend.tensor(&x, [4, 50]).map_err(err("tensor"))?;
    for kind in [Gelu::Erf, Gelu::Tanh] {
        let y = backend.gelu(&xt, kind).map_err(err("gelu"))?;
        assert_close(
            &format!("gelu {kind:?}"),
            &read(backend, &y).await?,
            &reference::gelu(&x, kind),
            1e-6,
            1e-5,
        )?;
    }
    // Large inputs must not overflow the tanh.
    let big = backend
        .tensor(&[100.0, -100.0, 30.0, -30.0], [1, 4])
        .map_err(err("tensor"))?;
    for kind in [Gelu::Erf, Gelu::Tanh] {
        let y = backend.gelu(&big, kind).map_err(err("gelu"))?;
        assert_close(
            &format!("gelu {kind:?} large inputs"),
            &read(backend, &y).await?,
            &[100.0, 0.0, 30.0, 0.0],
            1e-6,
            0.0,
        )?;
    }

    for (rows, heads, head_dim, window, seed) in [
        (1, 2, 16, None, 84),
        (37, 3, 16, None, 85),
        (130, 2, 64, None, 86),
        // ModernBERT's local layers: a band of 64 rows on each side.
        (150, 2, 32, Some(64), 88),
        (5, 1, 8, Some(1), 89),
        // Heads wider than 256 values: the full VAE's single 512-channel
        // head, and a size that is not a multiple of a 256-value chunk.
        (70, 1, 512, None, 90),
        (33, 2, 300, None, 91),
        (40, 1, 520, Some(7), 92),
    ] {
        let width = heads * head_dim;
        let q = random(rows * width, seed, 1.0);
        let k = random(rows * width, seed + 10, 1.0);
        let v = random(rows * width, seed + 20, 1.0);
        let p = EncoderAttentionParams {
            num_heads: heads,
            head_dim,
            scale: 1.0 / (head_dim as f32).sqrt(),
            window,
        };
        let qt = backend.tensor(&q, [rows, width]).map_err(err("tensor"))?;
        let kt = backend.tensor(&k, [rows, width]).map_err(err("tensor"))?;
        let vt = backend.tensor(&v, [rows, width]).map_err(err("tensor"))?;
        let y = backend
            .encoder_attention(&qt, &kt, &vt, &p)
            .map_err(err("encoder_attention"))?;
        if backend.shape(&y) != [rows, width] {
            return Err(format!("encoder_attention shape {:?}", backend.shape(&y)));
        }
        assert_close(
            &format!("encoder_attention rows={rows} heads={heads} d={head_dim} window={window:?}"),
            &read(backend, &y).await?,
            &reference::encoder_attention(&q, &k, &v, &p),
            1e-5,
            1e-5,
        )?;
        let bad = EncoderAttentionParams {
            num_heads: heads + 1,
            ..p
        };
        if backend.encoder_attention(&qt, &kt, &vt, &bad).is_ok() {
            return Err("encoder_attention accepted mismatched heads".to_owned());
        }
    }

    // Reshape: the same values, other shape; a slice reshapes too.
    let x = random(6 * 8, 87, 1.0);
    let xt = backend.tensor(&x, [6, 8]).map_err(err("tensor"))?;
    let y = backend.reshape(&xt, [3, 16]).map_err(err("reshape"))?;
    if backend.shape(&y) != [3, 16] {
        return Err(format!("reshape shape {:?}", backend.shape(&y)));
    }
    assert_close("reshape", &read(backend, &y).await?, &x, 0.0, 0.0)?;
    let rows = backend.slice_rows(&xt, 2, 4).map_err(err("slice_rows"))?;
    let y = backend.reshape(&rows, [1, 32]).map_err(err("reshape"))?;
    assert_close(
        "reshape slice",
        &read(backend, &y).await?,
        &x[16..],
        0.0,
        0.0,
    )?;
    if backend.reshape(&xt, [5, 10]).is_ok() {
        return Err("reshape accepted a different number of values".to_owned());
    }
    Ok(())
}

/// The image generation ops: 2-D convolutions (3x3 and 1x1, strides 1
/// and 2, with and without bias, f32 and f16 weights, outputs that do not
/// fill a tile), group norm with and without SiLU (offset inputs, groups
/// of 1 to 16 channels, a large image), nearest upsampling, column
/// concatenation and the element-wise SiLU, ReLU and tanh.
///
/// Tolerances: convolutions `1e-4` absolute and relative against the f64
/// reference on the stored (rounded) weights; group norm `1e-4` (f32 sums
/// of up to 48000 values); upsampling and concatenation exact; unary
/// functions `1e-6` absolute, `1e-5` relative.
pub async fn check_image<B: Backend>(backend: &B) -> Result<(), String> {
    // (height, width, in, out, kernel, stride, padding)
    let convs = [
        (5, 7, 3, 10, 3, 1, 1),
        (8, 6, 16, 9, 3, 2, 1),
        (4, 4, 20, 70, 1, 1, 0),
        (9, 11, 4, 33, 3, 1, 1),
        (17, 13, 40, 70, 3, 1, 1),
        (6, 6, 8, 5, 3, 2, 0),
    ];
    for (i, &(height, width, cin, cout, kernel, stride, padding)) in convs.iter().enumerate() {
        let p = Conv2dParams {
            height,
            width,
            in_channels: cin,
            kernel,
            stride,
            padding,
        };
        let seed = 90 + 3 * i as u64;
        let x = random(height * width * cin, seed, 1.0);
        let w = random(cout * p.patch_len(), seed + 1, 0.5);
        let b = random(cout, seed + 2, 1.0);
        let xt = backend
            .tensor(&x, [height * width, cin])
            .map_err(err("tensor"))?;
        let bt = backend.tensor(&b, [1, cout]).map_err(err("tensor"))?;
        for format in [WeightFormat::F32, WeightFormat::F16] {
            if !backend.supports_format(format) {
                continue;
            }
            let host =
                HostWeight::from_f32(cout, p.patch_len(), &w, format).map_err(err("quantize"))?;
            let wq = host.dequantize();
            let weight = backend.upload_weight(host).map_err(err("upload"))?;
            for bias in [Some(&bt), None] {
                let y = backend
                    .conv2d(&xt, &weight, bias, &p)
                    .map_err(err("conv2d"))?;
                let out_shape = [p.out_height() * p.out_width(), cout];
                if backend.shape(&y) != out_shape {
                    return Err(format!("conv2d shape {:?}", backend.shape(&y)));
                }
                let expected = reference::conv2d(&x, &wq, bias.map(|_| b.as_slice()), &p);
                assert_close(
                    &format!("conv2d {p:?} {format} bias={}", bias.is_some()),
                    &read(backend, &y).await?,
                    &expected,
                    1e-4,
                    1e-4,
                )?;
            }
            let bad = Conv2dParams {
                in_channels: cin + 1,
                ..p
            };
            if backend.conv2d(&xt, &weight, None, &bad).is_ok() {
                return Err("conv2d accepted mismatched channels".to_owned());
            }
        }
    }

    // (pixels, channels, groups, offset)
    for (i, &(pixels, c, groups, offset)) in [
        (37, 64, 32, 3.0),
        (37, 64, 4, -2.0),
        (5, 6, 6, 0.0),
        (1500, 32, 2, 10.0),
    ]
    .iter()
    .enumerate()
    {
        let seed = 120 + 4 * i as u64;
        let x: Vec<f32> = random(pixels * c, seed, 2.0)
            .iter()
            .map(|v| v + offset)
            .collect();
        let w = random(c, seed + 1, 1.0);
        let b = random(c, seed + 2, 1.0);
        let xt = backend.tensor(&x, [pixels, c]).map_err(err("tensor"))?;
        let wt = backend.tensor(&w, [1, c]).map_err(err("tensor"))?;
        let bt = backend.tensor(&b, [1, c]).map_err(err("tensor"))?;
        for silu in [false, true] {
            let y = backend
                .group_norm(&xt, &wt, &bt, groups, 1e-5, silu)
                .map_err(err("group_norm"))?;
            assert_close(
                &format!("group_norm {pixels}x{c} groups={groups} silu={silu}"),
                &read(backend, &y).await?,
                &reference::group_norm(&x, &w, &b, groups, 1e-5, silu),
                1e-4,
                1e-4,
            )?;
        }
        if c % 5 != 0 && backend.group_norm(&xt, &wt, &bt, 5, 1e-5, false).is_ok() {
            return Err("group_norm accepted groups that do not divide the channels".to_owned());
        }
    }

    let (h, w, c) = (3, 5, 7);
    let x = random(h * w * c, 140, 1.0);
    let xt = backend.tensor(&x, [h * w, c]).map_err(err("tensor"))?;
    let y = backend
        .upsample_nearest(&xt, h, w, 2)
        .map_err(err("upsample_nearest"))?;
    if backend.shape(&y) != [4 * h * w, c] {
        return Err(format!("upsample_nearest shape {:?}", backend.shape(&y)));
    }
    assert_close(
        "upsample_nearest",
        &read(backend, &y).await?,
        &reference::upsample_nearest(&x, h, w, 2),
        0.0,
        0.0,
    )?;
    if backend.upsample_nearest(&xt, h, w + 1, 2).is_ok() {
        return Err("upsample_nearest accepted a wrong image size".to_owned());
    }

    let a = random(9 * 3, 141, 1.0);
    let b = random(9 * 64, 142, 1.0);
    let cc = random(9 * 5, 143, 1.0);
    let parts = [
        backend.tensor(&a, [9, 3]).map_err(err("tensor"))?,
        backend.tensor(&b, [9, 64]).map_err(err("tensor"))?,
        backend.tensor(&cc, [9, 5]).map_err(err("tensor"))?,
    ];
    let y = backend.concat_cols(&parts).map_err(err("concat_cols"))?;
    if backend.shape(&y) != [9, 72] {
        return Err(format!("concat_cols shape {:?}", backend.shape(&y)));
    }
    assert_close(
        "concat_cols",
        &read(backend, &y).await?,
        &reference::concat_cols(&[(&a, 3), (&b, 64), (&cc, 5)]),
        0.0,
        0.0,
    )?;
    // A slice concatenates too.
    let sliced = backend.slice_rows(&parts[1], 4, 5).map_err(err("slice"))?;
    let tail = backend.slice_rows(&parts[0], 4, 5).map_err(err("slice"))?;
    let y = backend
        .concat_cols(&[sliced, tail])
        .map_err(err("concat_cols"))?;
    assert_close(
        "concat_cols slices",
        &read(backend, &y).await?,
        &reference::concat_cols(&[(&b[4 * 64..], 64), (&a[4 * 3..], 3)]),
        0.0,
        0.0,
    )?;
    let short = backend.tensor(&a[..6], [2, 3]).map_err(err("tensor"))?;
    if backend.concat_cols(&[parts[0].clone(), short]).is_ok() {
        return Err("concat_cols accepted different row counts".to_owned());
    }

    let mut x = random(4 * 50, 144, 6.0);
    x.extend([100.0, -100.0, 30.0, -30.0]);
    let xt = backend.tensor(&x, [1, x.len()]).map_err(err("tensor"))?;
    for op in [Unary::Silu, Unary::Relu, Unary::Tanh] {
        let y = backend.unary(&xt, op).map_err(err("unary"))?;
        assert_close(
            &format!("unary {op:?}"),
            &read(backend, &y).await?,
            &reference::unary(&x, op),
            1e-6,
            1e-5,
        )?;
    }
    Ok(())
}

/// [`Backend::synchronize`] succeeds after uploads and ops that went well,
/// and leaves results intact; [`Backend::memory_limits`] is consistent.
pub async fn check_synchronize<B: Backend>(backend: &B) -> Result<(), String> {
    let limits = backend.memory_limits();
    if let (Some(budget), Some(max)) = (limits.budget, limits.max_buffer)
        && (budget == 0 || max == 0)
    {
        return Err(format!("memory_limits: zero limit in {limits:?}"));
    }
    let w = backend
        .upload_weight(
            HostWeight::from_f32(2, 4, &[1.0; 8], WeightFormat::F32).map_err(err("weight"))?,
        )
        .map_err(err("upload_weight"))?;
    let x = backend
        .tensor(&[1.0, 2.0, 3.0, 4.0], [1, 4])
        .map_err(err("tensor"))?;
    let y = backend.matmul(&x, &w).map_err(err("matmul"))?;
    backend.synchronize().await.map_err(err("synchronize"))?;
    let values = read(backend, &y).await?;
    if values != [10.0, 10.0] {
        return Err(format!(
            "synchronize: matmul read {values:?}, expected [10, 10]"
        ));
    }
    backend
        .synchronize()
        .await
        .map_err(err("synchronize after a read"))
}

/// Matmul for every supported weight format, decode (`m = 1`) and prefill,
/// with rows of 96 values (three 32-value blocks; `Q4_K` falls back to
/// `Q4_1`) and of 512 values (two `Q4_K` super-blocks).
///
/// Tolerance: `1e-4` absolute and relative. The reference sums in f64; a
/// backend summing at most 512 products of magnitude `<= 0.5` in f32, in
/// any order, is off by a few `1e-6`. Block-quantized weights may also be
/// multiplied against quantized activations (see
/// [`activation_rounding_bound`]); the GPU backend keeps f32 activations.
pub async fn check_matmul<B: Backend>(backend: &B) -> Result<(), String> {
    for (k, n) in [(96, 40), (512, 24)] {
        check_matmul_shape(backend, k, n, Activations::Quantized).await?;
    }
    Ok(())
}

/// For a backend switched to [`Activations::F32`] (callers check that
/// [`Backend::set_activations`] accepted it): matmuls ([`check_matmul`]'s)
/// and the fused matmuls ([`check_fusions`]') against block-quantized
/// weights within `1e-4` absolute and relative of the f64 reference on the
/// dequantized weights, without the allowance for quantized activations.
pub async fn check_f32_activations<B: Backend>(backend: &B) -> Result<(), String> {
    for (k, n) in [(96, 40), (512, 24)] {
        check_matmul_shape(backend, k, n, Activations::F32).await?;
    }
    fusions(backend, Activations::F32).await
}

async fn check_matmul_shape<B: Backend>(
    backend: &B,
    k: usize,
    n: usize,
    activations: Activations,
) -> Result<(), String> {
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
            let what = format!("matmul {format} k={k} m={m}");
            let close = (format, activations);
            assert_matmul_close(&what, &got, &expected, close, (&x, &wq), (m, k, n))?;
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

/// `got` against the matmul `expected = x · wᵀ` (`(m, k, n)`), within
/// `1e-4` absolute and relative, plus [`activation_rounding_bound`] for
/// block-quantized weights when the activations may be quantized.
fn assert_matmul_close(
    what: &str,
    got: &[f32],
    expected: &[f32],
    (format, activations): (WeightFormat, Activations),
    (x, w): (&[f32], &[f32]),
    (m, k, n): (usize, usize, usize),
) -> Result<(), String> {
    if !format.is_block_quantized() || activations == Activations::F32 {
        return assert_close(what, got, expected, 1e-4, 1e-4);
    }
    if got.len() != expected.len() {
        return Err(format!(
            "{what}: {} values, expected {}",
            got.len(),
            expected.len()
        ));
    }
    let bound = activation_rounding_bound(x, w, m, k, n);
    for (i, ((&a, &e), &b)) in got.iter().zip(expected).zip(&bound).enumerate() {
        // Written so that NaN fails the check.
        let within = (a - e).abs() <= 1e-4 + 1e-4 * e.abs() + b;
        if !within {
            return Err(format!("{what}: element {i} is {a}, expected {e}"));
        }
    }
    Ok(())
}

/// Embedding gather from a table in every supported format (rows of 256
/// values, so `Q4_K` is stored as such).
///
/// Tolerance: exact for formats whose dequantization is a single rounding
/// (`q·d`); for `Q4_1` (`q·d + m`) and `Q4_K` (`d·sc·q − dmin·mn`) a
/// backend may fuse the multiply-add (GPU compilers contract by default),
/// changing the last bit: `1e-6` relative.
pub async fn check_embedding<B: Backend>(backend: &B) -> Result<(), String> {
    let (vocab, dim) = (10, 256);
    let table = random(vocab * dim, 3, 1.0);
    for format in WeightFormat::ALL {
        if !backend.supports_format(format) {
            continue;
        }
        let rtol = if matches!(format, WeightFormat::Q4_1 | WeightFormat::Q4_K) {
            1e-6
        } else {
            0.0
        };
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
            rtol,
            rtol,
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
            position_axes: Vec::new(),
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
    // M-RoPE (Qwen3.5's interleaved layout over half of each head): the
    // three axes take different positions in each row.
    let rope = Rope {
        position_axes: (0..4).map(|i| [0, 1, 2][i % 3]).collect(),
        ..Rope::new(
            head_dim,
            (0..4)
                .map(|i| 1.0 / 1_000f32.powf(i as f32 / 4.0))
                .collect(),
        )
    };
    let positions3 = [0u32, 7, 3, 1000, 5, 9, 2, 1, 40, 0, 6, 999];
    let y = backend
        .rope(&xt, &positions3, &rope)
        .map_err(err("rope mrope"))?;
    assert_close(
        "rope mrope",
        &read(backend, &y).await?,
        &reference::rope(&x, c, &positions3, &rope),
        1e-5,
        1e-5,
    )?;
    if backend.rope(&xt, &positions, &rope).is_ok() {
        return Err("rope accepted one position per row for M-RoPE".to_owned());
    }
    Ok(())
}

/// Sliding-window attention over a ring buffer of 5 slots with a window of
/// 3, fed in batches of at most `5 - 3 + 1` positions: the ring wraps
/// several times and must give the same results as attention over every
/// position. Also through [`Backend::attention_inputs`] (the decode path a
/// GPU fuses).
pub async fn check_ring_attention<B: Backend>(backend: &B) -> Result<(), String> {
    let (h, kvh, d) = (4, 2, 8);
    let (slots, window) = (5, 3);
    let batches = [(0, 3), (3, 3), (6, 1), (7, 2), (9, 1), (10, 1), (11, 3)];
    let total = 14;
    let q = random(total * h * d, 60, 1.0);
    let k = random(total * kvh * d, 61, 1.0);
    let v = random(total * kvh * d, 62, 1.0);
    let rope = Rope::new(
        d,
        (0..d / 2)
            .map(|i| 1.0 / 10_000f32.powf(2.0 * i as f32 / d as f32))
            .collect(),
    );
    let positions: Vec<u32> = (0..total as u32).collect();
    let k_rot = reference::rope(&k, kvh * d, &positions, &rope);
    let q_rot = reference::rope(&q, h * d, &positions, &rope);
    for fused in [false, true] {
        let mut cache = backend
            .kv_cache_ring(kvh, d, slots, 64)
            .map_err(err("kv_cache_ring"))?;
        for (start, len) in batches {
            let t = |x: &[f32], w: usize| {
                backend
                    .tensor(&x[start * w..][..len * w], [len, w])
                    .map_err(err("tensor"))
            };
            let qt = if fused {
                backend
                    .attention_inputs(
                        &t(&q, h * d)?,
                        &t(&k, kvh * d)?,
                        &t(&v, kvh * d)?,
                        None,
                        &positions[start..start + len],
                        &rope,
                        &mut cache,
                    )
                    .map_err(err("attention_inputs"))?
            } else {
                backend
                    .kv_append(&mut cache, &t(&k, kvh * d)?, &t(&v, kvh * d)?)
                    .map_err(err("kv_append"))?;
                t(&q, h * d)?
            };
            let params = AttentionParams {
                num_heads: h,
                num_kv_heads: kvh,
                head_dim: d,
                scale: 1.0 / (d as f32).sqrt(),
                start_pos: start,
                sliding_window: Some(window),
            };
            let y = backend
                .attention(&qt, &cache, &params)
                .map_err(err("ring attention"))?;
            let (qs, ks) = if fused { (&q_rot, &k_rot) } else { (&q, &k) };
            let expected = reference::attention(
                &qs[start * h * d..][..len * h * d],
                &ks[..(start + len) * kvh * d],
                &v[..(start + len) * kvh * d],
                &params,
            );
            assert_close(
                &format!("ring attention fused={fused} start={start}"),
                &read(backend, &y).await?,
                &expected,
                1e-5,
                1e-4,
            )?;
        }
        if backend.kv_len(&cache) != total {
            return Err(format!(
                "ring kv_len {} after {total} positions",
                backend.kv_len(&cache)
            ));
        }
        // A copy of a wrapped ring attends like the original.
        if let Some(copy) = backend.kv_copy(&cache) {
            let copy = copy.map_err(err("kv_copy"))?;
            let qt = backend
                .tensor(&q[(total - 1) * h * d..], [1, h * d])
                .map_err(err("tensor"))?;
            let params = AttentionParams {
                num_heads: h,
                num_kv_heads: kvh,
                head_dim: d,
                scale: 1.0 / (d as f32).sqrt(),
                start_pos: total - 1,
                sliding_window: Some(window),
            };
            let original = backend
                .attention(&qt, &cache, &params)
                .map_err(err("attention"))?;
            let copied = backend
                .attention(&qt, &copy, &params)
                .map_err(err("attention"))?;
            assert_close(
                &format!("ring copy fused={fused}"),
                &read(backend, &copied).await?,
                &read(backend, &original).await?,
                0.0,
                0.0,
            )?;
        }
        backend.kv_truncate(&mut cache, 0);
        if backend.kv_len(&cache) != 0 {
            return Err("ring kv_len after reset".to_owned());
        }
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

/// The cache layouts a backend supports, for the KV checks: f32, then
/// int8 and int4 with no residual and with one group of residual.
fn kv_layouts<B: Backend>(backend: &B) -> Vec<KvCacheOptions> {
    let mut layouts = vec![KvCacheOptions::default()];
    for dtype in [KvDtype::Int8, KvDtype::Int4] {
        if backend.supports_kv_dtype(dtype) {
            for residual in [0, KV_GROUP] {
                layouts.push(KvCacheOptions { dtype, residual });
            }
        }
    }
    layouts
}

/// What a backend's cache of layout `options` should hold.
enum RefCache {
    F32 { keys: Vec<f32>, values: Vec<f32> },
    Int8(reference::KiviCache),
}

impl RefCache {
    fn new(options: &KvCacheOptions, kvh: usize, d: usize) -> Self {
        match options.dtype {
            KvDtype::F32 => Self::F32 {
                keys: Vec::new(),
                values: Vec::new(),
            },
            KvDtype::Int8 => Self::Int8(reference::KiviCache::new(kvh, d, options.residual)),
            KvDtype::Int4 => Self::Int8(reference::KiviCache::int4(kvh, d, options.residual)),
        }
    }

    fn append(&mut self, k: &[f32], v: &[f32]) {
        match self {
            Self::F32 { keys, values } => {
                keys.extend_from_slice(k);
                values.extend_from_slice(v);
            }
            Self::Int8(cache) => cache.append(k, v),
        }
    }

    fn truncate(&mut self, len: usize, width: usize) {
        match self {
            Self::F32 { keys, values } => {
                keys.truncate(len * width);
                values.truncate(len * width);
            }
            Self::Int8(cache) => cache.truncate(len),
        }
    }

    fn retain(&mut self, rows: &[u32], kvh: usize, d: usize) {
        match self {
            Self::F32 { keys, values } => {
                (*keys, *values) = reference::retain_rows(keys, values, kvh, d, rows);
            }
            Self::Int8(cache) => cache.retain(rows),
        }
    }

    fn keys(&self) -> &[f32] {
        match self {
            Self::F32 { keys, .. } => keys,
            Self::Int8(cache) => cache.keys(),
        }
    }

    fn values(&self) -> &[f32] {
        match self {
            Self::F32 { values, .. } => values,
            Self::Int8(cache) => cache.values(),
        }
    }
}

/// Tolerance of attention over a cache of layout `options`. Int8 codes are
/// computed in f32 on every backend; a GPU may fuse a multiply-add and
/// round a value sitting on a code boundary the other way (one step,
/// `range / 255`), which moves an output by far less than `1e-3`. An int4
/// step is 17 times larger (`range / 15`), and a GPU may also round a
/// scale to f16 the other way on a tie.
fn kv_tolerance(options: &KvCacheOptions) -> (f32, f32) {
    match options.dtype {
        KvDtype::F32 => (1e-5, 1e-4),
        KvDtype::Int8 => (1e-3, 1e-3),
        KvDtype::Int4 => (2e-3, 2e-3),
    }
}

/// Appends `k`/`v` rows `start..start + len` to both caches, then checks
/// the attention of queries at those positions against the reference.
#[allow(clippy::too_many_arguments)]
async fn kv_step<B: Backend>(
    backend: &B,
    what: &str,
    cache: &mut B::KvCache,
    expected_cache: &mut RefCache,
    options: &KvCacheOptions,
    (q, k, v): (&[f32], &[f32], &[f32]),
    (h, kvh, d): (usize, usize, usize),
    (start, len): (usize, usize),
) -> Result<(), String> {
    let w = kvh * d;
    let rows = |x: &[f32], cols: usize| x[start * cols..][..len * cols].to_vec();
    let (qs, ks, vs) = (rows(q, h * d), rows(k, w), rows(v, w));
    let t = |x: &[f32], cols: usize| backend.tensor(x, [len, cols]).map_err(err("tensor"));
    backend
        .kv_append(cache, &t(&ks, w)?, &t(&vs, w)?)
        .map_err(err("kv_append"))?;
    expected_cache.append(&ks, &vs);
    let at = backend.kv_len(cache) - len;
    let params = AttentionParams {
        num_heads: h,
        num_kv_heads: kvh,
        head_dim: d,
        scale: 1.0 / (d as f32).sqrt(),
        start_pos: at,
        sliding_window: None,
    };
    let y = backend
        .attention(&t(&qs, h * d)?, cache, &params)
        .map_err(err("attention"))?;
    let expected =
        reference::attention(&qs, expected_cache.keys(), expected_cache.values(), &params);
    let (atol, rtol) = kv_tolerance(options);
    assert_close(
        &format!("{what} ({}) at {at}+{len}", options.dtype),
        &read(backend, &y).await?,
        &expected,
        atol,
        rtol,
    )
}

/// KV caches of every supported layout ([`Backend::kv_cache_with`]):
/// prefills and decodes across int8 group boundaries, truncation into the
/// quantized positions, copies, and [`Backend::kv_bytes`]. Int8 caches
/// are checked against [`reference::KiviCache`], and loosely against f32
/// attention (quantization error stays small).
pub async fn check_kv_layouts<B: Backend>(backend: &B) -> Result<(), String> {
    let (h, kvh, d) = (4, 2, 16);
    let w = kvh * d;
    let total = 160;
    let q = random(total * h * d, 71, 1.0);
    let k = random(total * w, 72, 1.0);
    let v = random(total * w, 73, 1.0);
    let schedule = [
        (0, 40),
        (40, 1),
        (41, 1),
        (42, 30),
        (72, 1),
        (73, 33),
        (106, 2),
    ];
    let mut f32_bytes = None;
    for options in kv_layouts(backend) {
        let mut cache = backend
            .kv_cache_with(kvh, d, 256, &options)
            .map_err(err("kv_cache_with"))?;
        let mut expected = RefCache::new(&options, kvh, d);
        for (start, len) in schedule {
            kv_step(
                backend,
                "kv layouts",
                &mut cache,
                &mut expected,
                &options,
                (&q, &k, &v),
                (h, kvh, d),
                (start, len),
            )
            .await?;
        }
        let len = backend.kv_len(&cache);
        if len != 108 {
            return Err(format!("kv layouts ({}): kv_len {len}", options.dtype));
        }
        // Quantized attention stays close to f32 attention.
        if options.dtype.is_quantized() {
            let params = AttentionParams {
                num_heads: h,
                num_kv_heads: kvh,
                head_dim: d,
                scale: 1.0 / (d as f32).sqrt(),
                start_pos: len - 1,
                sliding_window: None,
            };
            let qs = &q[(len - 1) * h * d..][..h * d];
            let qt = backend.tensor(qs, [1, h * d]).map_err(err("tensor"))?;
            let y = backend
                .attention(&qt, &cache, &params)
                .map_err(err("attention"))?;
            let exact = reference::attention(qs, &k[..len * w], &v[..len * w], &params);
            let tolerance = if options.dtype == KvDtype::Int4 {
                0.1
            } else {
                0.02
            };
            assert_close(
                &format!(
                    "{} attention against f32 (residual {})",
                    options.dtype, options.residual
                ),
                &read(backend, &y).await?,
                &exact,
                tolerance,
                0.0,
            )?;
        }
        match (backend.kv_bytes(&cache), options.dtype) {
            (Some(bytes), KvDtype::F32) => f32_bytes = Some(bytes),
            // Allocation granularity (GPU pages, pooled buffers) blurs the
            // ratio for a cache this small: quantized caches must only take
            // less.
            (Some(bytes), dtype)
                if dtype.is_quantized()
                    && options.residual == 0
                    && f32_bytes.is_some_and(|f| bytes >= f) =>
            {
                return Err(format!(
                    "kv_bytes: {dtype} cache of {len} positions takes {bytes} bytes, f32 {f32_bytes:?}"
                ));
            }
            _ => {}
        }
        // A copy attends like the original, and is independent of it.
        if let Some(copy) = backend.kv_copy(&cache) {
            let mut copy = copy.map_err(err("kv_copy"))?;
            let mut expected_copy = match &expected {
                RefCache::F32 { keys, values } => RefCache::F32 {
                    keys: keys.clone(),
                    values: values.clone(),
                },
                RefCache::Int8(c) => RefCache::Int8(c.clone()),
            };
            kv_step(
                backend,
                "kv copy",
                &mut copy,
                &mut expected_copy,
                &options,
                (&q, &k, &v),
                (h, kvh, d),
                (108, 40),
            )
            .await?;
        }
        // Back into the quantized positions (the first 64 are quantized
        // with no residual), then forward again.
        backend.kv_truncate(&mut cache, 50);
        expected.truncate(50, w);
        if backend.kv_len(&cache) != 50 {
            return Err(format!(
                "kv layouts ({}): kv_len after truncate",
                options.dtype
            ));
        }
        for (start, len) in [(50, 1), (51, 20), (71, 1)] {
            kv_step(
                backend,
                "kv after truncate",
                &mut cache,
                &mut expected,
                &options,
                (&q, &k, &v),
                (h, kvh, d),
                (start, len),
            )
            .await?;
        }
        backend.kv_truncate(&mut cache, 0);
        expected.truncate(0, w);
        kv_step(
            backend,
            "kv after reset",
            &mut cache,
            &mut expected,
            &options,
            (&q, &k, &v),
            (h, kvh, d),
            (0, 3),
        )
        .await?;
    }
    Ok(())
}

/// [`Backend::kv_key_similarity`] and [`Backend::kv_retain`] (eviction),
/// for every supported layout; skipped when the backend has neither.
pub async fn check_kv_eviction<B: Backend>(backend: &B) -> Result<(), String> {
    let (h, kvh, d) = (4, 2, 16);
    let w = kvh * d;
    let total = 120;
    let q = random(total * h * d, 81, 1.0);
    // Keys with a shared offset, so that the mean key is far from zero.
    let k: Vec<f32> = random(total * w, 82, 1.0)
        .iter()
        .enumerate()
        .map(|(i, x)| x + if i % 3 == 0 { 0.8 } else { 0.0 })
        .collect();
    let v = random(total * w, 83, 1.0);
    for options in kv_layouts(backend) {
        let mut cache = backend
            .kv_cache_with(kvh, d, 256, &options)
            .map_err(err("kv_cache_with"))?;
        let mut expected = RefCache::new(&options, kvh, d);
        for (start, len) in [(0, 64), (64, 1), (65, 5)] {
            kv_step(
                backend,
                "eviction fill",
                &mut cache,
                &mut expected,
                &options,
                (&q, &k, &v),
                (h, kvh, d),
                (start, len),
            )
            .await?;
        }
        let len = backend.kv_len(&cache);
        if let Some(scores) = backend.kv_key_similarity(&cache) {
            let scores = scores.map_err(err("kv_key_similarity"))?;
            if backend.shape(&scores) != [kvh, len] {
                return Err(format!(
                    "kv_key_similarity shape {:?}, expected [{kvh}, {len}]",
                    backend.shape(&scores)
                ));
            }
            assert_close(
                &format!("kv_key_similarity ({})", options.dtype),
                &read(backend, &scores).await?,
                &reference::key_similarity(expected.keys(), kvh, d),
                1e-4,
                1e-4,
            )?;
        }
        // Head 0 keeps every third position, head 1 the first and last
        // ones: 24 each.
        let head0 = (0..len as u32).step_by(3).take(24);
        let head1 = (0..12).chain(len as u32 - 12..len as u32);
        let rows: Vec<u32> = head0.chain(head1).collect();
        let Some(retained) = backend.kv_retain(&mut cache, &rows) else {
            continue;
        };
        retained.map_err(err("kv_retain"))?;
        expected.retain(&rows, kvh, d);
        if backend.kv_len(&cache) != 24 {
            return Err(format!(
                "kv_retain ({}): kv_len {}",
                options.dtype,
                backend.kv_len(&cache)
            ));
        }
        // Positions appended after the eviction see the kept ones.
        for (start, len) in [(70, 1), (71, 40), (111, 1)] {
            kv_step(
                backend,
                "after kv_retain",
                &mut cache,
                &mut expected,
                &options,
                (&q, &k, &v),
                (h, kvh, d),
                (start, len),
            )
            .await?;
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

/// [`Backend::kv_export`] and [`Backend::kv_import`] (and their
/// convolution counterparts): a cache exported, imported into a fresh one
/// and grown further attends exactly like the original, bit for bit, for
/// every supported layout (f32, int8 across group boundaries, a wrapped
/// ring); importing into a cache of another shape fails. Convolution
/// histories and Gated DeltaNet states round-trip after an odd and an even
/// number of steps, since a backend may alternate them between two
/// buffers. Backends that export nothing pass.
pub async fn check_kv_export<B: Backend>(backend: &B) -> Result<(), String> {
    let (h, kvh, d) = (4, 2, 16);
    let w = kvh * d;
    let total = 110;
    let q = random(total * h * d, 90, 1.0);
    let k = random(total * w, 91, 1.0);
    let v = random(total * w, 92, 1.0);
    let t = |x: &[f32], start: usize, len: usize, cols: usize| {
        backend
            .tensor(&x[start * cols..][..len * cols], [len, cols])
            .map_err(err("tensor"))
    };
    // (layout, ring slots): every cache layout, then a ring of 7 slots
    // under a window of 4.
    let mut cases: Vec<(KvCacheOptions, usize)> =
        kv_layouts(backend).into_iter().map(|o| (o, 0)).collect();
    cases.push((KvCacheOptions::default(), 7));
    for (options, slots) in cases {
        let what = format!("kv_export {} slots={slots}", options.dtype);
        let make = || {
            if slots > 0 {
                backend.kv_cache_ring(kvh, d, slots, 256)
            } else {
                backend.kv_cache_with(kvh, d, 256, &options)
            }
            .map_err(err("kv_cache"))
        };
        let window = (slots > 0).then_some(4);
        // A ring takes at most `slots - window + 1` positions at a time.
        let batch = if slots > 0 { 4 } else { 37 };
        let split = if slots > 0 { 13 } else { 101 };
        let mut original = make()?;
        let mut at = 0;
        while at < split {
            let len = batch.min(split - at);
            backend
                .kv_append(&mut original, &t(&k, at, len, w)?, &t(&v, at, len, w)?)
                .map_err(err("kv_append"))?;
            at += len;
        }
        let Some(snapshot) = backend.kv_export(&original).await else {
            continue;
        };
        let snapshot = snapshot.map_err(err("kv_export"))?;
        snapshot.validate().map_err(|e| format!("{what}: {e}"))?;
        if snapshot.len != split {
            return Err(format!(
                "{what}: {} positions, expected {split}",
                snapshot.len
            ));
        }
        let mut imported = make()?;
        backend
            .kv_import(&mut imported, &snapshot)
            .ok_or_else(|| format!("{what}: exported but cannot import"))?
            .map_err(err("kv_import"))?;
        if backend.kv_len(&imported) != split {
            return Err(format!("{what}: kv_len after import"));
        }
        let again = backend
            .kv_export(&imported)
            .await
            .ok_or_else(|| format!("{what}: no export after import"))?
            .map_err(err("kv_export"))?;
        if again != snapshot {
            return Err(format!("{what}: the imported cache exports differently"));
        }
        // Both grow the same way and attend identically.
        let mut at = split;
        while at < total {
            let len = (if slots > 0 { 2 } else { 5 }).min(total - at);
            let params = AttentionParams {
                num_heads: h,
                num_kv_heads: kvh,
                head_dim: d,
                scale: 1.0 / (d as f32).sqrt(),
                start_pos: at,
                sliding_window: window,
            };
            let mut outputs = Vec::new();
            for cache in [&mut original, &mut imported] {
                backend
                    .kv_append(cache, &t(&k, at, len, w)?, &t(&v, at, len, w)?)
                    .map_err(err("kv_append"))?;
                let y = backend
                    .attention(&t(&q, at, len, h * d)?, cache, &params)
                    .map_err(err("attention"))?;
                outputs.push(read(backend, &y).await?);
            }
            let same = outputs[0]
                .iter()
                .zip(&outputs[1])
                .all(|(a, b)| a.to_bits() == b.to_bits());
            if !same {
                return Err(format!("{what}: attention differs after import at {at}"));
            }
            at += len;
        }
        // A cache of another shape refuses the snapshot.
        let mut other = backend
            .kv_cache_with(kvh, d / 2, 256, &options)
            .map_err(err("kv_cache"))?;
        if let Some(Ok(())) = backend.kv_import(&mut other, &snapshot) {
            return Err(format!(
                "{what}: imported into a cache of another head size"
            ));
        }
    }

    // Convolution histories, exported after an odd and an even number of
    // steps (a backend may alternate the history between two buffers),
    // then stepped further one position and two positions at a time.
    let (c, kernel) = (6, 4);
    let x = random(12 * c, 93, 1.0);
    let wt = backend
        .tensor(&random(c * kernel, 94, 1.0), [c, kernel])
        .map_err(err("tensor"))?;
    for steps in [1, 2] {
        let mut state = backend.conv_state(c, kernel).map_err(err("conv_state"))?;
        backend
            .causal_conv1d(&t(&x, 0, 3, c)?, &wt, None, &mut state)
            .map_err(err("conv1d"))?;
        for row in 3..3 + steps {
            backend
                .causal_conv1d(&t(&x, row, 1, c)?, &wt, None, &mut state)
                .map_err(err("conv1d"))?;
        }
        let Some(history) = backend.conv_export(&state).await else {
            return Ok(());
        };
        let history = history.map_err(err("conv_export"))?;
        if history.len() != (kernel - 1) * c {
            return Err(format!("conv_export: {} values", history.len()));
        }
        let mut imported = backend.conv_state(c, kernel).map_err(err("conv_state"))?;
        backend
            .conv_import(&mut imported, &history)
            .ok_or("conv_export without conv_import")?
            .map_err(err("conv_import"))?;
        let mut outputs = vec![Vec::new(), Vec::new()];
        let mut row = 3 + steps;
        for len in [1, 1, 1, 2] {
            for (state, out) in [&mut state, &mut imported].into_iter().zip(&mut outputs) {
                let y = backend
                    .causal_conv1d(&t(&x, row, len, c)?, &wt, None, state)
                    .map_err(err("conv1d"))?;
                out.extend(read(backend, &y).await?);
            }
            row += len;
        }
        if outputs[0]
            .iter()
            .zip(&outputs[1])
            .any(|(a, b)| a.to_bits() != b.to_bits())
        {
            return Err(format!("conv_import after {steps} steps: outputs differ"));
        }
        let again = backend
            .conv_export(&imported)
            .await
            .ok_or("conv_export stopped exporting")?
            .map_err(err("conv_export"))?;
        let original = backend
            .conv_export(&state)
            .await
            .ok_or("conv_export stopped exporting")?
            .map_err(err("conv_export"))?;
        if again
            .iter()
            .zip(&original)
            .any(|(a, b)| a.to_bits() != b.to_bits())
        {
            return Err(format!("conv_export after {steps} steps: histories differ"));
        }
        if let Some(Ok(())) = backend.conv_import(&mut imported, &history[1..]) {
            return Err("conv_import took a history of the wrong size".to_owned());
        }
    }

    // A Gated DeltaNet state read after an odd and an even number of
    // decode steps (a backend may alternate it between two buffers) and
    // uploaded again continues exactly like the original.
    let p = DeltaNetParams {
        num_k_heads: 2,
        num_v_heads: 4,
        k_head_dim: 16,
        v_head_dim: 8,
    };
    let (nv, width) = (p.num_v_heads, p.qkv_width());
    let qkv = random(10 * width, 95, 2.0);
    let a = random(10 * nv, 96, 3.0);
    let b = random(10 * nv, 97, 3.0);
    let shape = p.state_shape();
    let tensor = |x: &[f32], shape: [usize; 2]| backend.tensor(x, shape).map_err(err("tensor"));
    let a_log = tensor(&random(nv, 98, 1.0), [1, nv])?;
    let dt_bias = tensor(&random(nv, 99, 1.0), [1, nv])?;
    let step = |state: B::Tensor, start: usize, len: usize| {
        backend
            .gated_delta_net(
                &tensor(&qkv[start * width..][..len * width], [len, width])?,
                &tensor(&a[start * nv..][..len * nv], [len, nv])?,
                &tensor(&b[start * nv..][..len * nv], [len, nv])?,
                &a_log,
                &dt_bias,
                state,
                &p,
            )
            .map_err(err("gated_delta_net"))
    };
    for steps in [1, 2, 3] {
        let mut state = tensor(&vec![0.0; shape[0] * shape[1]], shape)?;
        for pos in 0..steps {
            state = step(state, pos, 1)?.1;
        }
        let saved = read(backend, &state).await?;
        let mut imported = tensor(&saved, shape)?;
        let mut outputs = [Vec::new(), Vec::new()];
        let mut pos = steps;
        for len in [1, 1, 1, 2] {
            let (y, next) = step(state, pos, len)?;
            outputs[0].extend(read(backend, &y).await?);
            state = next;
            let (y, next) = step(imported, pos, len)?;
            outputs[1].extend(read(backend, &y).await?);
            imported = next;
            pos += len;
        }
        outputs[0].extend(read(backend, &state).await?);
        outputs[1].extend(read(backend, &imported).await?);
        if outputs[0]
            .iter()
            .zip(&outputs[1])
            .any(|(a, b)| a.to_bits() != b.to_bits())
        {
            return Err(format!(
                "a Gated DeltaNet state read after {steps} steps and uploaded again diverged"
            ));
        }
    }
    Ok(())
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

/// `sigmoid_mul` per value and per group of columns, and `concat_rows`.
pub async fn check_gating<B: Backend>(backend: &B) -> Result<(), String> {
    let (m, c) = (3, 24);
    let x = random(m * c, 63, 2.0);
    let xt = backend.tensor(&x, [m, c]).map_err(err("tensor"))?;
    for groups in [c, 4, 1] {
        let g = random(m * groups, 64, 4.0);
        let gt = backend.tensor(&g, [m, groups]).map_err(err("tensor"))?;
        let y = backend.sigmoid_mul(&xt, &gt).map_err(err("sigmoid_mul"))?;
        assert_close(
            &format!("sigmoid_mul groups={groups}"),
            &read(backend, &y).await?,
            &reference::sigmoid_mul(&x, c, &g, groups),
            1e-6,
            1e-5,
        )?;
    }
    let bad = backend.tensor(&x[..m * 5], [m, 5]).map_err(err("tensor"))?;
    if backend.sigmoid_mul(&xt, &bad).is_ok() {
        return Err("sigmoid_mul accepted 5 groups of 24 columns".to_owned());
    }

    let parts: Vec<B::Tensor> = [(0, 1), (1, 0), (1, 2)]
        .iter()
        .map(|&(start, len)| backend.slice_rows(&xt, start, len))
        .collect::<Result<_, _>>()
        .map_err(err("slice_rows"))?;
    let y = backend.concat_rows(&parts).map_err(err("concat_rows"))?;
    if backend.shape(&y) != [m, c] {
        return Err(format!("concat_rows shape {:?}", backend.shape(&y)));
    }
    assert_close("concat_rows", &read(backend, &y).await?, &x, 0.0, 0.0)?;
    let narrow = backend.tensor(&x[..5], [1, 5]).map_err(err("tensor"))?;
    if backend.concat_rows(&[xt, narrow]).is_ok() {
        return Err("concat_rows accepted different widths".to_owned());
    }
    Ok(())
}

/// The Gated DeltaNet recurrence: a prefill split into batches of 3, 1 and
/// 4 positions must match the reference over all 8 at once, with two value
/// heads per key head; the state handle passed in keeps its values.
///
/// Tolerance: `1e-4` absolute and relative; the reference runs in f64.
pub async fn check_delta_net<B: Backend>(backend: &B) -> Result<(), String> {
    let p = DeltaNetParams {
        num_k_heads: 2,
        num_v_heads: 4,
        k_head_dim: 16,
        v_head_dim: 8,
    };
    let (nv, width) = (p.num_v_heads, p.qkv_width());
    let m = 8;
    let qkv = random(m * width, 65, 2.0);
    let a = random(m * nv, 66, 3.0);
    let b = random(m * nv, 67, 3.0);
    let a_log = random(nv, 68, 1.0);
    let dt_bias = random(nv, 69, 1.0);
    let [sr, sc] = p.state_shape();
    let initial = random(sr * sc, 70, 0.5);
    let (expected, expected_state) =
        reference::gated_delta_net(&qkv, &a, &b, &a_log, &dt_bias, &initial, &p);

    let t = |x: &[f32], shape: [usize; 2]| backend.tensor(x, shape).map_err(err("tensor"));
    let (a_log_t, dt_t) = (t(&a_log, [1, nv])?, t(&dt_bias, [1, nv])?);
    let first = t(&initial, [sr, sc])?;
    let mut state = first.clone();
    let mut got = Vec::new();
    for (start, len) in [(0, 3), (3, 1), (4, 4)] {
        let (y, next) = backend
            .gated_delta_net(
                &t(&qkv[start * width..][..len * width], [len, width])?,
                &t(&a[start * nv..][..len * nv], [len, nv])?,
                &t(&b[start * nv..][..len * nv], [len, nv])?,
                &a_log_t,
                &dt_t,
                state,
                &p,
            )
            .map_err(err("gated_delta_net"))?;
        if backend.shape(&y) != [len, nv * p.v_head_dim] {
            return Err(format!("gated_delta_net output {:?}", backend.shape(&y)));
        }
        got.extend(read(backend, &y).await?);
        state = next;
    }
    assert_close("gated_delta_net", &got, &expected, 1e-4, 1e-4)?;
    assert_close(
        "gated_delta_net state",
        &read(backend, &state).await?,
        &expected_state,
        1e-4,
        1e-4,
    )?;
    assert_close(
        "gated_delta_net input state untouched",
        &read(backend, &first).await?,
        &initial,
        0.0,
        0.0,
    )?;
    let wrong = t(&qkv[..width - 1], [1, width - 1])?;
    if backend
        .gated_delta_net(
            &wrong,
            &t(&a[..nv], [1, nv])?,
            &t(&b[..nv], [1, nv])?,
            &a_log_t,
            &dt_t,
            first,
            &p,
        )
        .is_ok()
    {
        return Err("gated_delta_net accepted a narrow input".to_owned());
    }
    Ok(())
}

/// Top-k selection, exact: a single row as wide as a small vocabulary
/// (several selection workgroups on a GPU), a tie on the maximum, and
/// several rows.
pub async fn check_top_k<B: Backend>(backend: &B) -> Result<(), String> {
    let cols = 20_000;
    let mut x = random(cols, 16, 10.0);
    x[17_000] = 11.0;
    x[123] = 11.0;
    let xt = backend.tensor(&x, [1, cols]).map_err(err("tensor"))?;
    for k in [1, 5, 40] {
        let got = backend.top_k(&xt, k).await.map_err(err("top_k"))?;
        let expected = reference::top_k(&x, cols, k);
        if got != expected {
            return Err(format!("top_k k={k}: {got:?}, expected {expected:?}"));
        }
    }
    let rows = random(3 * 50, 17, 1.0);
    let rt = backend.tensor(&rows, [3, 50]).map_err(err("tensor"))?;
    let got = backend.top_k(&rt, 4).await.map_err(err("top_k"))?;
    if got != reference::top_k(&rows, 50, 4) {
        return Err(format!("top_k of 3 rows: {got:?}"));
    }
    Ok(())
}

/// The optional fused ops against their unfused definitions, for the decode
/// row and a prefill: `rms_norm_matmul` (with and without `1 + w`) and
/// `matmul_add`, on F32 and Q8_0 weights. Same tolerances as
/// [`check_matmul`].
pub async fn check_fusions<B: Backend>(backend: &B) -> Result<(), String> {
    fusions(backend, Activations::Quantized).await
}

async fn fusions<B: Backend>(backend: &B, activations: Activations) -> Result<(), String> {
    let (k, n) = (256, 48);
    let w = random(n * k, 18, 0.5);
    let norm = random(k, 19, 1.0);
    let nt = backend.tensor(&norm, [1, k]).map_err(err("tensor"))?;
    for format in [WeightFormat::F32, WeightFormat::Q8_0] {
        if !backend.supports_format(format) {
            continue;
        }
        let host = HostWeight::from_f32(n, k, &w, format).map_err(err("quantize"))?;
        let wq = host.dequantize();
        let weight = backend.upload_weight(host).map_err(err("upload"))?;
        for m in [1, 3] {
            let x = random(m * k, 20 + m as u64, 2.0);
            let xt = backend.tensor(&x, [m, k]).map_err(err("tensor"))?;
            for unit_offset in [false, true] {
                let y = backend
                    .rms_norm_matmul(&xt, &nt, 1e-6, unit_offset, &weight)
                    .map_err(err("rms_norm_matmul"))?;
                let normed = reference::rms_norm(&x, &norm, 1e-6, unit_offset);
                assert_matmul_close(
                    &format!("rms_norm_matmul {format} m={m} offset={unit_offset}"),
                    &read(backend, &y).await?,
                    &reference::matmul(&normed, &wq, m, k, n),
                    (format, activations),
                    (&normed, &wq),
                    (m, k, n),
                )?;
            }
            let r = random(m * n, 30 + m as u64, 1.0);
            let rt = backend.tensor(&r, [m, n]).map_err(err("tensor"))?;
            let y = backend
                .matmul_add(&xt, &weight, &rt)
                .map_err(err("matmul_add"))?;
            let expected: Vec<f32> = reference::matmul(&x, &wq, m, k, n)
                .iter()
                .zip(&r)
                .map(|(a, b)| a + b)
                .collect();
            assert_matmul_close(
                &format!("matmul_add {format} m={m}"),
                &read(backend, &y).await?,
                &expected,
                (format, activations),
                (&x, &wq),
                (m, k, n),
            )?;
        }
    }
    Ok(())
}

/// The fused feed-forward tail, attention input preparation and gated
/// convolution against their unfused definitions (decode row and prefill).
pub async fn check_block_fusions<B: Backend>(backend: &B) -> Result<(), String> {
    let t = |data: &[f32], shape: [usize; 2]| backend.tensor(data, shape).map_err(err("tensor"));
    // SwiGLU, projection and residual.
    let (k, n) = (128, 40);
    let w = random(n * k, 40, 0.5);
    let host = HostWeight::from_f32(n, k, &w, WeightFormat::Q8_0).map_err(err("quantize"))?;
    let wq = host.dequantize();
    let weight = backend.upload_weight(host).map_err(err("upload"))?;
    for m in [1, 3] {
        let gate = random(m * k, 41, 2.0);
        let up = random(m * k, 42, 2.0);
        let r = random(m * n, 43, 1.0);
        let y = backend
            .swiglu_matmul_add(
                &t(&gate, [m, k])?,
                &t(&up, [m, k])?,
                &weight,
                &t(&r, [m, n])?,
            )
            .map_err(err("swiglu_matmul_add"))?;
        let h = reference::swiglu(&gate, &up);
        let expected: Vec<f32> = reference::matmul(&h, &wq, m, k, n)
            .iter()
            .zip(&r)
            .map(|(a, b)| a + b)
            .collect();
        assert_matmul_close(
            &format!("swiglu_matmul_add m={m}"),
            &read(backend, &y).await?,
            &expected,
            (WeightFormat::Q8_0, Activations::Quantized),
            (&h, &wq),
            (m, k, n),
        )?;
    }

    // Attention inputs: the rotated queries, and the attention over a cache
    // filled by `attention_inputs`, against normed and rotated references.
    let (h, kvh, d) = (4, 2, 16);
    let rope = Rope::new(
        d,
        (0..d / 2)
            .map(|i| 1.0 / 10_000f32.powf(2.0 * i as f32 / d as f32))
            .collect(),
    );
    let qn = random(d, 44, 1.0);
    let kn = random(d, 45, 1.0);
    let (qnt, knt) = (t(&qn, [1, d])?, t(&kn, [1, d])?);
    for with_norms in [false, true] {
        let mut cache = backend.kv_cache(kvh, d, 8).map_err(err("kv_cache"))?;
        let (mut keys, mut values) = (Vec::new(), Vec::new());
        for (start, len) in [(0, 3), (3, 1), (4, 1)] {
            let q = random(len * h * d, 46 + start as u64, 1.0);
            let k = random(len * kvh * d, 47 + start as u64, 1.0);
            let v = random(len * kvh * d, 48 + start as u64, 1.0);
            let positions: Vec<u32> = (start..start + len).map(|p| p as u32).collect();
            let norms = with_norms.then_some((&qnt, &knt, 1e-6));
            let qr = backend
                .attention_inputs(
                    &t(&q, [len, h * d])?,
                    &t(&k, [len, kvh * d])?,
                    &t(&v, [len, kvh * d])?,
                    norms,
                    &positions,
                    &rope,
                    &mut cache,
                )
                .map_err(err("attention_inputs"))?;
            let (q, k) = if with_norms {
                (
                    reference::rms_norm(&q, &qn, 1e-6, false),
                    reference::rms_norm(&k, &kn, 1e-6, false),
                )
            } else {
                (q, k)
            };
            let q = reference::rope(&q, h * d, &positions, &rope);
            keys.extend(reference::rope(&k, kvh * d, &positions, &rope));
            values.extend(v);
            assert_close(
                &format!("attention_inputs queries norms={with_norms} start={start}"),
                &read(backend, &qr).await?,
                &q,
                1e-5,
                1e-4,
            )?;
            let params = AttentionParams {
                num_heads: h,
                num_kv_heads: kvh,
                head_dim: d,
                scale: 0.25,
                start_pos: start,
                sliding_window: None,
            };
            let y = backend
                .attention(&qr, &cache, &params)
                .map_err(err("attention"))?;
            assert_close(
                &format!("attention_inputs cache norms={with_norms} start={start}"),
                &read(backend, &y).await?,
                &reference::attention(&q, &keys, &values, &params),
                1e-5,
                1e-4,
            )?;
        }
    }

    // Gated convolution, in chunks of 1, 3 and 1 rows.
    let (c, kernel, m) = (6, 3, 5);
    let gb = random(m * c, 50, 1.0);
    let gc = random(m * c, 51, 1.0);
    let x = random(m * c, 52, 1.0);
    let w = random(c * kernel, 53, 1.0);
    let bias = random(c, 54, 1.0);
    let bx: Vec<f32> = gb.iter().zip(&x).map(|(a, b)| a * b).collect();
    let (conv, _) = reference::causal_conv1d(
        &bx,
        c,
        &w,
        kernel,
        Some(&bias),
        &vec![0.0; (kernel - 1) * c],
    );
    let expected: Vec<f32> = gc.iter().zip(&conv).map(|(a, b)| a * b).collect();
    let (wt, bt) = (t(&w, [c, kernel])?, t(&bias, [1, c])?);
    let mut state = backend.conv_state(c, kernel).map_err(err("conv_state"))?;
    let mut got = Vec::new();
    for (start, len) in [(0, 1), (1, 3), (4, 1)] {
        let rows = |v: &[f32]| t(&v[start * c..][..len * c], [len, c]);
        let y = backend
            .gated_conv1d(
                &rows(&gb)?,
                &rows(&gc)?,
                &rows(&x)?,
                &wt,
                Some(&bt),
                &mut state,
            )
            .map_err(err("gated_conv1d"))?;
        got.extend(read(backend, &y).await?);
    }
    assert_close("gated_conv1d", &got, &expected, 1e-5, 1e-5)
}

/// The fusions that save dispatches per decoded token against the unfused
/// ops they replace, on the same backend: a norm and its residual add or
/// SiLU gate, a SwiGLU or an output gate fused into a projection, and
/// [`Backend::attend`] (attention inputs and attention) on decode rows and
/// short passes, on a growing cache and a ring, with the projections split
/// from one tensor as a model does. A decode row, three rows and nine
/// (past the decode kernels' row limit).
///
/// Tolerance: `1e-5` absolute and relative for the norms, `1e-5` absolute
/// and `1e-4` relative for the projections and attention (a backend may
/// contract the fused expressions into multiply-adds).
pub async fn check_dispatch_fusions<B: Backend>(backend: &B) -> Result<(), String> {
    let t = |data: &[f32], shape: [usize; 2]| backend.tensor(data, shape).map_err(err("tensor"));
    // Norms with their residual add or SiLU gate: whole rows and heads.
    for (m, cols, d) in [(1, 256, 256), (3, 256, 64), (9, 96, 32)] {
        let x = random(m * cols, 70, 2.0);
        let other = random(m * cols, 71, 2.0);
        let w = random(d, 72, 1.0);
        let (xt, ot, wt) = (t(&x, [m, cols])?, t(&other, [m, cols])?, t(&w, [1, d])?);
        for unit_offset in [false, true] {
            let what = format!("m={m} cols={cols} d={d} offset={unit_offset}");
            let normed = backend
                .rms_norm(&xt, &wt, 1e-6, unit_offset)
                .map_err(err("rms_norm"))?;
            let fused = backend
                .rms_norm_add(&xt, &wt, 1e-6, unit_offset, &ot)
                .map_err(err("rms_norm_add"))?;
            let plain = backend.add(&ot, &normed).map_err(err("add"))?;
            assert_close(
                &format!("rms_norm_add {what}"),
                &read(backend, &fused).await?,
                &read(backend, &plain).await?,
                1e-5,
                1e-5,
            )?;
            let fused = backend
                .rms_norm_swiglu(&xt, &wt, 1e-6, unit_offset, &ot)
                .map_err(err("rms_norm_swiglu"))?;
            let plain = backend.swiglu(&ot, &normed).map_err(err("swiglu"))?;
            assert_close(
                &format!("rms_norm_swiglu {what}"),
                &read(backend, &fused).await?,
                &read(backend, &plain).await?,
                1e-5,
                1e-5,
            )?;
        }
    }

    // SwiGLU and output gates fused into a projection.
    let (k, n) = (128, 40);
    let w = random(n * k, 73, 0.5);
    for format in [WeightFormat::F32, WeightFormat::Q8_0] {
        if !backend.supports_format(format) {
            continue;
        }
        let host = HostWeight::from_f32(n, k, &w, format).map_err(err("quantize"))?;
        let weight = backend.upload_weight(host).map_err(err("upload"))?;
        for m in [1, 3, 9] {
            let what = format!("{format} m={m}");
            let a = random(m * k, 74 + m as u64, 2.0);
            let up = random(m * k, 75 + m as u64, 2.0);
            let r = random(m * n, 76 + m as u64, 1.0);
            let (at, upt, rt) = (t(&a, [m, k])?, t(&up, [m, k])?, t(&r, [m, n])?);
            let fused = backend
                .swiglu_matmul(&at, &upt, &weight)
                .map_err(err("swiglu_matmul"))?;
            let h = backend.swiglu(&at, &upt).map_err(err("swiglu"))?;
            let plain = backend.matmul(&h, &weight).map_err(err("matmul"))?;
            assert_close(
                &format!("swiglu_matmul {what}"),
                &read(backend, &fused).await?,
                &read(backend, &plain).await?,
                1e-5,
                1e-4,
            )?;
            // One gate per value, and one per head of 32 values.
            for groups in [k, k / 32] {
                let g = random(m * groups, 77 + groups as u64, 4.0);
                let gt = t(&g, [m, groups])?;
                let gated = backend.sigmoid_mul(&at, &gt).map_err(err("sigmoid_mul"))?;
                for residual in [None, Some(&rt)] {
                    let fused = backend
                        .sigmoid_mul_matmul(&at, &gt, &weight, residual)
                        .map_err(err("sigmoid_mul_matmul"))?;
                    let plain = match residual {
                        Some(r) => backend.matmul_add(&gated, &weight, r),
                        None => backend.matmul(&gated, &weight),
                    }
                    .map_err(err("matmul"))?;
                    assert_close(
                        &format!(
                            "sigmoid_mul_matmul {what} groups={groups} residual={}",
                            residual.is_some()
                        ),
                        &read(backend, &fused).await?,
                        &read(backend, &plain).await?,
                        1e-5,
                        1e-4,
                    )?;
                }
            }
        }
    }

    // `attend` against `attention_inputs` then `attention`, both fed the
    // same projections, and against the reference. Heads of 16 values
    // fully rotated, and of 32 with half of them rotated; a full cache and
    // a ring of a 4-position window.
    for (d, rotary) in [(16, 16), (32, 16)] {
        let (h, kvh) = (4, 2);
        let rope = Rope::new(
            d,
            (0..rotary / 2)
                .map(|i| 1.0 / 10_000f32.powf(2.0 * i as f32 / rotary as f32))
                .collect(),
        );
        let qn = random(d, 78, 1.0);
        let kn = random(d, 79, 1.0);
        let (qnt, knt) = (t(&qn, [1, d])?, t(&kn, [1, d])?);
        for window in [None, Some(4)] {
            for with_norms in [false, true] {
                let what = format!("d={d} window={window:?} norms={with_norms}");
                let new_cache = || match window {
                    Some(w) => backend.kv_cache_ring(kvh, d, 2 * w - 1, 32),
                    None => backend.kv_cache(kvh, d, 32),
                };
                let mut fused_cache = new_cache().map_err(err("kv_cache"))?;
                let mut plain_cache = new_cache().map_err(err("kv_cache"))?;
                let (mut keys, mut values) = (Vec::new(), Vec::new());
                let widths = [h * d, kvh * d, kvh * d];
                let mut start = 0;
                // A short prompt, decode rows, a short pass, decode rows.
                for len in [3, 1, 1, 3, 1, 1, 2, 1] {
                    let proj = random(len * (h + 2 * kvh) * d, 80 + start as u64, 1.0);
                    let pt = t(&proj, [len, (h + 2 * kvh) * d])?;
                    let parts = backend.split_cols(&pt, &widths).map_err(err("split"))?;
                    let positions: Vec<u32> = (start..start + len).map(|p| p as u32).collect();
                    let norms = with_norms.then_some((&qnt, &knt, 1e-6));
                    let params = AttentionParams {
                        num_heads: h,
                        num_kv_heads: kvh,
                        head_dim: d,
                        scale: 0.25,
                        start_pos: start,
                        sliding_window: window,
                    };
                    if backend.kv_len(&fused_cache) != start {
                        return Err(format!("attend {what}: cache rows before {start}"));
                    }
                    let fused = backend
                        .attend(
                            &parts[0],
                            &parts[1],
                            &parts[2],
                            norms,
                            &positions,
                            &rope,
                            &mut fused_cache,
                            &params,
                        )
                        .map_err(err("attend"))?;
                    let q = backend
                        .attention_inputs(
                            &parts[0],
                            &parts[1],
                            &parts[2],
                            norms,
                            &positions,
                            &rope,
                            &mut plain_cache,
                        )
                        .map_err(err("attention_inputs"))?;
                    let plain = backend
                        .attention(&q, &plain_cache, &params)
                        .map_err(err("attention"))?;
                    let got = read(backend, &fused).await?;
                    assert_close(
                        &format!("attend {what} start={start} rows={len}"),
                        &got,
                        &read(backend, &plain).await?,
                        1e-5,
                        1e-4,
                    )?;
                    // The reference over every position so far.
                    let cols = (h + 2 * kvh) * d;
                    let piece = |from: usize, width: usize| -> Vec<f32> {
                        (0..len)
                            .flat_map(|r| proj[r * cols + from..][..width].to_vec())
                            .collect()
                    };
                    let (q, k, v) = (
                        piece(0, h * d),
                        piece(h * d, kvh * d),
                        piece((h + kvh) * d, kvh * d),
                    );
                    let (q, k) = if with_norms {
                        (
                            reference::rms_norm(&q, &qn, 1e-6, false),
                            reference::rms_norm(&k, &kn, 1e-6, false),
                        )
                    } else {
                        (q, k)
                    };
                    let q = reference::rope(&q, h * d, &positions, &rope);
                    keys.extend(reference::rope(&k, kvh * d, &positions, &rope));
                    values.extend(v);
                    assert_close(
                        &format!("attend {what} start={start} rows={len} against the reference"),
                        &got,
                        &reference::attention(&q, &keys, &values, &params),
                        1e-5,
                        1e-4,
                    )?;
                    start += len;
                }
            }
        }
    }

    // A Gated DeltaNet step reading its gates from one packed tensor (`b`
    // then `a`, as a column slice of a wider projection) equals the step
    // on the two gates apart, outputs and state.
    let p = DeltaNetParams {
        num_k_heads: 2,
        num_v_heads: 4,
        k_head_dim: 16,
        v_head_dim: 8,
    };
    let (nv, width) = (p.num_v_heads, p.qkv_width());
    let shape = p.state_shape();
    let a_log = t(&random(nv, 140, 1.0), [1, nv])?;
    let dt_bias = t(&random(nv, 141, 1.0), [1, nv])?;
    let initial = random(shape[0] * shape[1], 142, 0.5);
    for m in [1, 3, 9] {
        let qkv = t(&random(m * width, 143 + m as u64, 2.0), [m, width])?;
        // The projection's columns: 5 others, then b and a.
        let proj = random(m * (5 + 2 * nv), 150 + m as u64, 3.0);
        let projt = t(&proj, [m, 5 + 2 * nv])?;
        let parts = backend
            .split_cols(&projt, &[5, 2 * nv])
            .map_err(err("split_cols"))?;
        let gates = &parts[1];
        let column = |from: usize| {
            let v: Vec<f32> = proj
                .chunks_exact(5 + 2 * nv)
                .flat_map(|row| row[from..from + nv].to_vec())
                .collect();
            t(&v, [m, nv])
        };
        let (b, a) = (column(5)?, column(5 + nv)?);
        let (y, s) = backend
            .gated_delta_net(&qkv, &a, &b, &a_log, &dt_bias, t(&initial, shape)?, &p)
            .map_err(err("gated_delta_net"))?;
        let (py, ps) = backend
            .gated_delta_net_packed(&qkv, gates, &a_log, &dt_bias, t(&initial, shape)?, &p)
            .map_err(err("gated_delta_net_packed"))?;
        if backend.shape(&py) != backend.shape(&y) || backend.shape(&ps) != backend.shape(&s) {
            return Err(format!(
                "gated_delta_net_packed m={m}: shapes {:?} {:?}",
                backend.shape(&py),
                backend.shape(&ps)
            ));
        }
        assert_close(
            &format!("gated_delta_net_packed m={m} outputs"),
            &read(backend, &py).await?,
            &read(backend, &y).await?,
            0.0,
            0.0,
        )?;
        assert_close(
            &format!("gated_delta_net_packed m={m} state"),
            &read(backend, &ps).await?,
            &read(backend, &s).await?,
            0.0,
            0.0,
        )?;
    }
    Ok(())
}
