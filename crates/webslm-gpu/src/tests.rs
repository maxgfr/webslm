//! Native tests. They need a GPU adapter; without one (CI runners without
//! a GPU) each test prints a message and passes.

use pollster::block_on;
use webslm_cpu::CpuBackend;
use webslm_ops::conformance::{assert_close, random};

use super::*;

fn gpu(options: &GpuOptions) -> Option<GpuBackend> {
    match block_on(GpuBackend::with_options(options)) {
        Ok(b) => Some(b),
        Err(e) => {
            eprintln!("SKIPPED: no GPU ({e})");
            None
        }
    }
}

#[test]
fn selects_backends_for_target() {
    let backends = backends();
    assert!(!backends.is_empty());
    assert_eq!(
        backends.contains(wgpu::Backends::BROWSER_WEBGPU),
        cfg!(target_arch = "wasm32")
    );
}

#[test]
fn sizes_and_windows_do_not_wrap() {
    // Both products are 0 in 32 bits.
    assert_eq!(f32_size(&[1 << 15, 1 << 15]), 1 << 32);
    assert_eq!(f32_size(&[1 << 16, 1 << 16]), 1 << 34);
    assert_eq!(f32_size(&[usize::MAX, usize::MAX]), u64::MAX);
    assert_eq!(window_u32(None), 0);
    assert_eq!(window_u32(Some(4096)), 4096);
    assert_eq!(window_u32(Some(usize::MAX)), 1 << 30);
}

#[test]
fn size_classes_bound_the_waste() {
    for bytes in [
        1u64,
        255,
        256,
        257,
        1000,
        4096,
        5000,
        1 << 20,
        3 << 20,
        123_456_789,
    ] {
        let class = runtime::size_class(bytes);
        assert!(class >= bytes && class >= 256);
        assert!(
            class <= (bytes.max(256) * 5).div_ceil(4) + 1,
            "{bytes} -> {class}"
        );
        assert_eq!(runtime::size_class(class), class);
    }
}

/// Large activations are reused while a batch is recorded (two released at
/// once used to leave one out of the pool, alive until submission, and a
/// new one was created each time), and the pool goes back under its limit
/// once the batch is submitted.
#[test]
fn pool_reuses_large_activations() {
    let Some(b) = gpu(&GpuOptions::default()) else {
        return;
    };
    // 288 MiB each: two of them exceed the pool limit.
    let (rows, cols) = (72 << 10, 1 << 10);
    if (rows * cols * 4) as u64 > b.rt.max_chunk_bytes {
        eprintln!("SKIPPED: bindings of {} bytes", b.rt.max_chunk_bytes);
        return;
    }
    let x = b.tensor(&vec![0.5f32; rows * cols], [rows, cols]).unwrap();
    let before = b.rt.created_buffers();
    for _ in 0..4 {
        let first = b.unary(&x, Unary::Silu).unwrap();
        let second = b.unary(&x, Unary::Relu).unwrap();
        drop((first, second));
    }
    assert_eq!(b.rt.created_buffers() - before, 2);
    assert!(b.rt.pooled_bytes() > runtime::POOL_LIMIT);
    let y = b.unary(&x, Unary::Relu).unwrap();
    let values = block_on(b.read(&b.slice_rows(&y, 0, 1).unwrap())).unwrap();
    assert_eq!(values[0], 0.5);
    assert!(b.rt.pooled_bytes() <= runtime::POOL_LIMIT);
}

#[test]
fn passes_the_conformance_suite() {
    let Some(b) = gpu(&GpuOptions::default()) else {
        return;
    };
    eprintln!(
        "adapter: {} ({:?}), max binding {} MiB, shader-f16 {}",
        b.adapter_info().name,
        b.adapter_info().backend,
        b.limits().max_storage_buffer_binding_size >> 20,
        b.has_shader_f16()
    );
    assert_eq!(b.name(), "webgpu");
    block_on(webslm_ops::conformance::run(&b)).unwrap();
}

/// KV caches of several pages (4 KiB each: 32 positions of the suite's
/// caches) attend, append, rewind, copy and evict like one buffer.
#[test]
fn passes_the_conformance_suite_with_small_kv_pages() {
    let Some(b) = gpu(&GpuOptions {
        max_kv_page_bytes: Some(4096),
        ..GpuOptions::default()
    }) else {
        return;
    };
    block_on(webslm_ops::conformance::run(&b)).unwrap();
}

/// Caches exported to the host and imported back attend like the
/// original, bit for bit, over one page and over several.
#[test]
fn exports_and_imports_caches_bit_for_bit() {
    for max_kv_page_bytes in [None, Some(4096)] {
        let Some(b) = gpu(&GpuOptions {
            max_kv_page_bytes,
            ..GpuOptions::default()
        }) else {
            return;
        };
        block_on(webslm_ops::conformance::check_kv_export(&b)).unwrap();
    }
}

/// A long int8 cache takes about a third of the f32 one, an int4 cache
/// about half the int8 one, pages included.
#[test]
fn quantized_kv_caches_take_a_fraction_of_f32_ones() {
    let Some(b) = gpu(&GpuOptions::default()) else {
        return;
    };
    let (kvh, d, len) = (2, 64, 4096);
    let rows = random(512 * kvh * d, 5, 1.0);
    let chunk = b.tensor(&rows, [512, kvh * d]).unwrap();
    let mut bytes = Vec::new();
    for options in [
        webslm_ops::KvCacheOptions::default(),
        webslm_ops::KvCacheOptions::int8(),
        webslm_ops::KvCacheOptions::int4(),
    ] {
        let mut cache = b.kv_cache_with(kvh, d, len, &options).unwrap();
        for _ in 0..len / 512 {
            b.kv_append(&mut cache, &chunk, &chunk).unwrap();
        }
        assert_eq!(b.kv_len(&cache), len);
        bytes.push(b.kv_bytes(&cache).unwrap());
    }
    assert!(bytes[1] * 5 < bytes[0] * 2, "{bytes:?}");
    assert!(
        bytes[2] * 4 < bytes[0] && bytes[2] * 3 < bytes[1] * 2,
        "{bytes:?}"
    );
}

/// The kernels always multiply decoded weights by f32 activations: both
/// settings are accepted and pass the f32-activation checks.
#[test]
fn keeps_f32_activations_for_quantized_weights() {
    let Some(mut b) = gpu(&GpuOptions::default()) else {
        return;
    };
    assert!(b.set_activations(webslm_ops::Activations::Quantized));
    block_on(webslm_ops::conformance::check_f32_activations(&b)).unwrap();
    assert!(b.set_activations(webslm_ops::Activations::F32));
    block_on(webslm_ops::conformance::check_f32_activations(&b)).unwrap();
}

#[test]
fn chunked_weights_match_whole_weights() {
    // 4 KiB chunks: a 100 x 512 f32 matrix becomes 100 chunks, Q8_0 and
    // Q4_K several each, so matmul and embedding cross chunk boundaries.
    let Some(small) = gpu(&GpuOptions {
        max_weight_chunk_bytes: Some(4096),
        ..GpuOptions::default()
    }) else {
        return;
    };
    let (n, k) = (100, 512);
    let w = random(n * k, 21, 0.5);
    let cpu = CpuBackend;
    for format in WeightFormat::ALL {
        let host = HostWeight::from_f32(n, k, &w, format).unwrap();
        let gw = small.upload_weight(host.clone()).unwrap();
        assert!(
            gw.chunks.len() > 1,
            "{format}: {} chunk(s)",
            gw.chunks.len()
        );
        for m in [1, 3] {
            let x = random(m * k, 22 + m as u64, 1.0);
            // The f32 reference on the dequantized weight: the CPU backend
            // quantizes activations for block-quantized weights, the GPU
            // does not.
            let expected = webslm_ops::reference::matmul(&x, &host.dequantize(), m, k, n);
            let got = small
                .matmul(&small.tensor(&x, [m, k]).unwrap(), &gw)
                .unwrap();
            assert_close(
                &format!("chunked matmul {format} m={m}"),
                &block_on(small.read(&got)).unwrap(),
                &expected,
                1e-4,
                1e-4,
            )
            .unwrap();
        }
        let ids = [0u32, 99, 37, 64, 1];
        let expected = cpu
            .embedding(&cpu.upload_weight(host.clone()).unwrap(), &ids)
            .unwrap();
        let got = small.embedding(&gw, &ids).unwrap();
        assert_close(
            &format!("chunked embedding {format}"),
            &block_on(small.read(&got)).unwrap(),
            expected.data(),
            1e-6,
            1e-6,
        )
        .unwrap();
    }
}

/// Runs the same small layer (norm, projections, RoPE, attention over a
/// growing cache, SwiGLU MLP, conv) on both backends and compares every
/// intermediate result. Weight formats are those both backends multiply
/// against f32 activations (the CPU quantizes activations for the
/// block-quantized formats; `webslm_ops::conformance` covers those against
/// the reference).
#[test]
fn matches_the_cpu_backend_op_by_op() {
    let Some(g) = gpu(&GpuOptions::default()) else {
        return;
    };
    let c = CpuBackend;
    let (dim, heads, kv_heads, head_dim, ff) = (256, 4, 2, 64, 512);
    let check = |what: &str, a: &GpuTensor, b: &webslm_cpu::CpuTensor, tol: f32| {
        assert_eq!(g.shape(a), c.shape(b), "{what}: shape");
        assert_close(what, &block_on(g.read(a)).unwrap(), b.data(), tol, tol).unwrap();
    };
    let weight = |rows: usize, cols: usize, seed: u64, format: WeightFormat| {
        let host =
            HostWeight::from_f32(rows, cols, &random(rows * cols, seed, 0.2), format).unwrap();
        (
            g.upload_weight(host.clone()).unwrap(),
            c.upload_weight(host).unwrap(),
        )
    };
    for format in [WeightFormat::F32, WeightFormat::F16, WeightFormat::BF16] {
        let (wq, cq) = weight(heads * head_dim, dim, 30, format);
        let (wk, ck) = weight(kv_heads * head_dim, dim, 31, format);
        let (wg, cg) = weight(ff, dim, 32, format);
        let (wd, cd) = weight(dim, ff, 33, format);
        let norm = random(dim, 34, 1.0);
        let (gn, cn) = (
            g.tensor(&norm, [1, dim]).unwrap(),
            c.tensor(&norm, [1, dim]).unwrap(),
        );
        let rope = Rope::new(
            head_dim,
            (0..head_dim / 2)
                .map(|i| 1.0 / 10_000f32.powf(2.0 * i as f32 / head_dim as f32))
                .collect(),
        );
        let mut gcache = g.kv_cache(kv_heads, head_dim, 700).unwrap();
        let mut ccache = c.kv_cache(kv_heads, head_dim, 700).unwrap();
        // Prefill 70 tokens (crosses the 64-key blocks), then 230 more
        // after them, then decode 2 over 300+ keys (one-pass decode attention),
        // then 300 more and decode 1 over 600+ keys (split attention).
        let mut start = 0;
        for len in [70, 230, 1, 1, 300, 1] {
            let x = random(len * dim, 40 + start as u64, 1.0);
            let (gx, cx) = (
                g.tensor(&x, [len, dim]).unwrap(),
                c.tensor(&x, [len, dim]).unwrap(),
            );
            let tag = format!("{format} start={start}");
            let gh = g.rms_norm(&gx, &gn, 1e-6, false).unwrap();
            let ch = c.rms_norm(&cx, &cn, 1e-6, false).unwrap();
            check(&format!("norm {tag}"), &gh, &ch, 1e-5);
            let gq = g.matmul(&gh, &wq).unwrap();
            let cqv = c.matmul(&ch, &cq).unwrap();
            check(&format!("q {tag}"), &gq, &cqv, 1e-4);
            let gk = g.matmul(&gh, &wk).unwrap();
            let ckv = c.matmul(&ch, &ck).unwrap();
            let positions: Vec<u32> = (start..start + len).map(|p| p as u32).collect();
            let gq = g.rope(&gq, &positions, &rope).unwrap();
            let cqv = c.rope(&cqv, &positions, &rope).unwrap();
            check(&format!("rope {tag}"), &gq, &cqv, 1e-4);
            let gk = g.rope(&gk, &positions, &rope).unwrap();
            let ckv = c.rope(&ckv, &positions, &rope).unwrap();
            g.kv_append(&mut gcache, &gk, &gk).unwrap();
            c.kv_append(&mut ccache, &ckv, &ckv).unwrap();
            for window in [None, Some(16)] {
                let params = AttentionParams {
                    num_heads: heads,
                    num_kv_heads: kv_heads,
                    head_dim,
                    scale: 1.0 / (head_dim as f32).sqrt(),
                    start_pos: start,
                    sliding_window: window,
                };
                let ga = g.attention(&gq, &gcache, &params).unwrap();
                let ca = c.attention(&cqv, &ccache, &params).unwrap();
                check(
                    &format!("attention {tag} window={window:?}"),
                    &ga,
                    &ca,
                    1e-4,
                );
            }
            let gu = g.matmul(&gh, &wg).unwrap();
            let cu = c.matmul(&ch, &cg).unwrap();
            let gs = g.swiglu(&gu, &gu).unwrap();
            let cs = c.swiglu(&cu, &cu).unwrap();
            check(&format!("swiglu {tag}"), &gs, &cs, 1e-4);
            let go = g.matmul(&gs, &wd).unwrap();
            let co = c.matmul(&cs, &cd).unwrap();
            check(&format!("down {tag}"), &go, &co, 1e-3);
            let go = g.add(&gx, &go).unwrap();
            let co = c.add(&cx, &co).unwrap();
            check(&format!("residual {tag}"), &go, &co, 1e-3);
            start += len;
        }
    }
}

#[test]
fn reports_name_and_formats() {
    let Some(b) = gpu(&GpuOptions::default()) else {
        return;
    };
    assert!(WeightFormat::ALL.iter().all(|&f| b.supports_format(f)));
    // Top-k of k > 64 falls back to the host and still agrees.
    let x = random(1000, 50, 1.0);
    let t = b.tensor(&x, [1, 1000]).unwrap();
    assert_eq!(
        block_on(b.top_k(&t, 100)).unwrap(),
        webslm_ops::reference::top_k(&x, 1000, 100)
    );
}

/// A decode-like step (fused norm and projection, a split into views,
/// attention over a growing cache, fused residual projection, top-1) run
/// repeatedly: once warm, steps record dispatches but create no bind
/// group, and the views share the projection's buffer.
#[test]
fn warm_steps_reuse_bind_groups() {
    let Some(g) = gpu(&GpuOptions::default()) else {
        return;
    };
    let (dim, head_dim) = (256, 64);
    let host = HostWeight::from_f32(
        3 * dim,
        dim,
        &random(3 * dim * dim, 60, 0.1),
        WeightFormat::Q8_0,
    )
    .unwrap();
    let qkv = g.upload_weight(host).unwrap();
    let out = g
        .upload_weight(
            HostWeight::from_f32(dim, dim, &random(dim * dim, 61, 0.1), WeightFormat::Q8_0)
                .unwrap(),
        )
        .unwrap();
    let norm = g.tensor(&random(dim, 62, 1.0), [1, dim]).unwrap();
    let mut cache = g.kv_cache(4, head_dim, 64).unwrap();
    let mut x = g.tensor(&random(dim, 63, 1.0), [1, dim]).unwrap();
    let mut created = Vec::new();
    for step in 0..8 {
        let y = g.rms_norm_matmul(&x, &norm, 1e-6, false, &qkv).unwrap();
        let parts = g.split_cols(&y, &[dim, dim, dim]).unwrap();
        assert!(parts.iter().all(|p| Rc::ptr_eq(&p.buf, &y.buf)), "views");
        g.kv_append(&mut cache, &parts[1], &parts[2]).unwrap();
        let params = AttentionParams {
            num_heads: 4,
            num_kv_heads: 4,
            head_dim,
            scale: 0.125,
            start_pos: step,
            sliding_window: None,
        };
        let a = g.attention(&parts[0], &cache, &params).unwrap();
        x = g.matmul_add(&a, &out, &x).unwrap();
        block_on(g.top_k(&x, 1)).unwrap();
        created.push(g.counters().bind_groups_created);
    }
    // The cache grows at 64 positions: no reallocation here, so the last
    // steps bind exactly what earlier steps bound.
    assert_eq!(
        created[6], created[7],
        "bind groups created per step: {created:?}"
    );
}

/// Each fusion records one dispatch on the decode path (and the attention
/// of a short pass two), and a convolution step alternates between two
/// history buffers, so warm steps create no bind group.
#[test]
fn fusions_record_one_dispatch_each() {
    let Some(g) = gpu(&GpuOptions::default()) else {
        return;
    };
    let dispatches = |f: &mut dyn FnMut()| {
        let before = g.counters().dispatches;
        f();
        g.counters().dispatches - before
    };
    let (k, n) = (128, 64);
    let w = g
        .upload_weight(
            HostWeight::from_f32(n, k, &random(n * k, 1, 0.5), WeightFormat::Q8_0).unwrap(),
        )
        .unwrap();
    let x = g.tensor(&random(k, 2, 1.0), [1, k]).unwrap();
    let other = g.tensor(&random(k, 3, 1.0), [1, k]).unwrap();
    let norm = g.tensor(&random(k, 4, 1.0), [1, k]).unwrap();
    let head_norm = g.tensor(&random(32, 5, 1.0), [1, 32]).unwrap();
    let residual = g.tensor(&random(n, 6, 1.0), [1, n]).unwrap();
    let heads = g.tensor(&random(4, 7, 1.0), [1, 4]).unwrap();
    let one = |what: &str, f: &mut dyn FnMut()| assert_eq!(dispatches(f), 1, "{what}");
    one("rms_norm_add", &mut || {
        g.rms_norm_add(&x, &norm, 1e-6, false, &other).unwrap();
    });
    one("rms_norm_swiglu", &mut || {
        g.rms_norm_swiglu(&x, &head_norm, 1e-6, false, &other)
            .unwrap();
    });
    one("swiglu_matmul", &mut || {
        g.swiglu_matmul(&x, &other, &w).unwrap();
    });
    one("sigmoid_mul_matmul", &mut || {
        g.sigmoid_mul_matmul(&x, &heads, &w, Some(&residual))
            .unwrap();
    });

    // Attention from a fused projection: one dispatch per decode row, two
    // for a pass of three rows (inputs, then attention), after the split.
    let (h, kvh, d) = (4, 2, 32);
    let rope = Rope::new(d, (0..d / 2).map(|i| 1.0 / (i as f32 + 1.0)).collect());
    let mut cache = g.kv_cache(kvh, d, 64).unwrap();
    let width = (h + 2 * kvh) * d;
    for (start, len) in [(0, 3), (3, 1), (4, 1)] {
        let proj = g
            .tensor(&random(len * width, 8, 1.0), [len, width])
            .unwrap();
        let parts = g.split_cols(&proj, &[h * d, kvh * d, kvh * d]).unwrap();
        let positions: Vec<u32> = (start..start + len).map(|p| p as u32).collect();
        let params = AttentionParams {
            num_heads: h,
            num_kv_heads: kvh,
            head_dim: d,
            scale: 0.2,
            start_pos: start,
            sliding_window: None,
        };
        let n = dispatches(&mut || {
            g.attend(
                &parts[0],
                &parts[1],
                &parts[2],
                Some((&head_norm, &head_norm, 1e-6)),
                &positions,
                &rope,
                &mut cache,
                &params,
            )
            .unwrap();
        });
        assert_eq!(n, if len == 1 { 1 } else { 2 }, "attend of {len} rows");
    }

    // Convolution steps: one dispatch each, and no new bind group once
    // both history buffers have been bound.
    let (channels, kernel) = (24, 4);
    let weight = g
        .tensor(&random(channels * kernel, 9, 0.5), [channels, kernel])
        .unwrap();
    let input = g.tensor(&random(channels, 10, 1.0), [1, channels]).unwrap();
    let mut state = g.conv_state(channels, kernel).unwrap();
    let mut created = Vec::new();
    for _ in 0..6 {
        let n = dispatches(&mut || {
            let y = g
                .gated_conv1d(&input, &input, &input, &weight, None, &mut state)
                .unwrap();
            drop(y);
        });
        assert_eq!(n, 1, "convolution step");
        block_on(g.synchronize()).unwrap();
        created.push(g.counters().bind_groups_created);
    }
    assert_eq!(created[3], created[5], "bind groups created: {created:?}");

    // A DeltaNet state alternates between two buffers, unless a snapshot
    // still holds the older one.
    let p = DeltaNetParams {
        num_k_heads: 1,
        num_v_heads: 2,
        k_head_dim: 16,
        v_head_dim: 8,
    };
    let (nv, width) = (p.num_v_heads, p.qkv_width());
    let shape = p.state_shape();
    let gates = g.tensor(&random(nv, 11, 1.0), [1, nv]).unwrap();
    let qkv = g.tensor(&random(width, 12, 1.0), [1, width]).unwrap();
    let step = |state: GpuTensor| {
        g.gated_delta_net(&qkv, &gates, &gates, &gates, &gates, state, &p)
            .unwrap()
            .1
    };
    let s1 = step(g.tensor(&vec![0.0; shape[0] * shape[1]], shape).unwrap());
    let first = s1.buffer().clone();
    let s2 = step(s1);
    let s3 = step(s2);
    assert!(s3.buffer() == &first, "the state before last is reused");
    let snapshot = s3.clone();
    let s4 = step(s3);
    let s5 = step(s4);
    assert!(
        !Rc::ptr_eq(&s5.buf, &snapshot.buf),
        "a snapshot's buffer is never written"
    );
}

/// The attention inputs of a few positions (a speculative verification
/// pass) take one dispatch on int8 and int4 caches too when they land in
/// the f32 residual ring, and attend like the inputs appended op by op.
#[test]
fn quantized_caches_take_multi_row_attention_inputs() {
    let Some(g) = gpu(&GpuOptions::default()) else {
        return;
    };
    let (h, kvh, d) = (4, 2, 32);
    let rope = Rope::new(d, (0..d / 2).map(|i| 1.0 / (i as f32 + 1.0)).collect());
    let width = (h + 2 * kvh) * d;
    let qn = g.tensor(&random(d, 30, 1.0), [1, d]).unwrap();
    let kn = g.tensor(&random(d, 31, 1.0), [1, d]).unwrap();
    for dtype in [KvDtype::Int8, KvDtype::Int4] {
        let options = KvCacheOptions {
            dtype,
            residual: 32,
        };
        let mut fused = g.kv_cache_with(kvh, d, 256, &options).unwrap();
        let mut apart = g.kv_cache_with(kvh, d, 256, &options).unwrap();
        let (mut start, mut quantized) = (0, 0);
        // 70 positions quantize a group, then rows of 3 to 5 land in the
        // ring until 12 complete the next group (through the append).
        for (step, len) in [70, 3, 5, 1, 3, 4, 12, 3].into_iter().enumerate() {
            let data = random(len * width, 40 + step as u64, 1.0);
            let proj = g.tensor(&data, [len, width]).unwrap();
            let parts = g.split_cols(&proj, &[h * d, kvh * d, kvh * d]).unwrap();
            // The same values in separate buffers: the op-by-op path.
            let pieces: Vec<GpuTensor> = [(0, h * d), (h * d, kvh * d), (h * d + kvh * d, kvh * d)]
                .iter()
                .map(|&(at, cols)| {
                    let v: Vec<f32> = data
                        .chunks_exact(width)
                        .flat_map(|row| row[at..at + cols].to_vec())
                        .collect();
                    g.tensor(&v, [len, cols]).unwrap()
                })
                .collect();
            let positions: Vec<u32> = (start..start + len).map(|p| p as u32).collect();
            let norms = Some((&qn, &kn, 1e-6));
            let before = g.counters().dispatches;
            let q1 = g
                .attention_inputs(
                    &parts[0], &parts[1], &parts[2], norms, &positions, &rope, &mut fused,
                )
                .unwrap();
            let n = g.counters().dispatches - before;
            let in_ring = (2..=MATVEC_MAX_M).contains(&len) && start + len < quantized + 64;
            if in_ring {
                assert_eq!(n, 1, "{dtype:?}: {len} rows at {start}");
            }
            while start + len >= quantized + 64 {
                quantized += 32;
            }
            let q2 = g
                .attention_inputs(
                    &pieces[0], &pieces[1], &pieces[2], norms, &positions, &rope, &mut apart,
                )
                .unwrap();
            assert_eq!(g.kv_len(&fused), g.kv_len(&apart));
            let params = AttentionParams {
                num_heads: h,
                num_kv_heads: kvh,
                head_dim: d,
                scale: 0.2,
                start_pos: start,
                sliding_window: None,
            };
            let y1 = g.attention(&q1, &fused, &params).unwrap();
            let y2 = g.attention(&q2, &apart, &params).unwrap();
            assert_close(
                &format!("{dtype:?} {len} rows at {start}"),
                &block_on(g.read(&y1)).unwrap(),
                &block_on(g.read(&y2)).unwrap(),
                1e-5,
                1e-4,
            )
            .unwrap();
            start += len;
        }
    }
}

/// A Gated DeltaNet decode step from Qwen3.5-0.8B's stacked projection
/// takes two dispatches (convolution, recurrence) after the split, with
/// browser WebGPU's 256-byte storage offset alignment too: the gate `a`
/// starts 16 values after `b`, an offset no binding can take, so both
/// gates are read from one packed binding instead of copying `a` out.
#[test]
fn delta_net_decode_needs_no_gate_copy() {
    let Some(mut g) = gpu(&GpuOptions::default()) else {
        return;
    };
    // Browser WebGPU's default (and the most adapters give there).
    Rc::get_mut(&mut g.rt)
        .expect("no tensor holds the runtime yet")
        .limits
        .min_storage_buffer_offset_alignment = 256;
    let p = DeltaNetParams {
        num_k_heads: 16,
        num_v_heads: 16,
        k_head_dim: 128,
        v_head_dim: 128,
    };
    let (nv, qkv_width, z_width) = (p.num_v_heads, p.qkv_width(), p.num_v_heads * p.v_head_dim);
    let cols = qkv_width + z_width + 2 * nv;
    let proj = g.tensor(&random(cols, 20, 1.0), [1, cols]).unwrap();
    let weight = g
        .tensor(&random(qkv_width * 4, 21, 0.5), [qkv_width, 4])
        .unwrap();
    let a_log = g.tensor(&random(nv, 22, 1.0), [1, nv]).unwrap();
    let dt_bias = g.tensor(&random(nv, 23, 1.0), [1, nv]).unwrap();
    let shape = p.state_shape();
    let mut conv = g.conv_state(qkv_width, 4).unwrap();
    let state = g.tensor(&vec![0.0; shape[0] * shape[1]], shape).unwrap();
    let before = g.counters().dispatches;
    let parts = g.split_cols(&proj, &[qkv_width, z_width, 2 * nv]).unwrap();
    let qkv = g
        .causal_conv1d(&parts[0], &weight, None, &mut conv)
        .unwrap();
    let packed = g
        .gated_delta_net_packed(&qkv, &parts[2], &a_log, &dt_bias, state.clone(), &p)
        .unwrap();
    assert_eq!(
        g.counters().dispatches - before,
        2,
        "split, convolution and recurrence"
    );

    // The same step on the gates split apart (`a` is copied out here).
    let gates = g.split_cols(&parts[2], &[nv, nv]).unwrap();
    let mut conv = g.conv_state(qkv_width, 4).unwrap();
    let qkv = g
        .causal_conv1d(&parts[0], &weight, None, &mut conv)
        .unwrap();
    let apart = g
        .gated_delta_net(&qkv, &gates[1], &gates[0], &a_log, &dt_bias, state, &p)
        .unwrap();
    assert_eq!(
        block_on(g.read(&packed.0)).unwrap(),
        block_on(g.read(&apart.0)).unwrap()
    );
    assert_eq!(
        block_on(g.read(&packed.1)).unwrap(),
        block_on(g.read(&apart.1)).unwrap()
    );
}

/// Throughput of the main kernels (`cargo test --release -p webslm-gpu
/// kernel_throughput -- --ignored --nocapture`).
#[test]
#[ignore = "benchmark"]
fn kernel_throughput() {
    use std::time::Instant;
    let Some(g) = gpu(&GpuOptions::default()) else {
        return;
    };
    let time = |what: &str, work: f64, unit: &str, f: &dyn Fn() -> GpuTensor| {
        block_on(g.read(&f())).unwrap();
        let reps = 200;
        let start = Instant::now();
        let mut last = None;
        for _ in 0..reps {
            last = Some(f());
        }
        block_on(g.read(&last.unwrap())).unwrap();
        let s = start.elapsed().as_secs_f64() / reps as f64;
        eprintln!(
            "{what:<40} {:>8.3} ms  {:>8.1} {unit}",
            s * 1e3,
            work / s / 1e9
        );
    };
    let small = g.tensor(&random(1024, 74, 1.0), [1, 1024]).unwrap();
    time("add 1024 (dispatch floor)", 1.0, "G/s", &|| {
        g.add(&small, &small).unwrap()
    });
    let (k, n) = (1024, 3072);
    for format in [WeightFormat::F32, WeightFormat::Q8_0, WeightFormat::Q4_K] {
        let host = HostWeight::from_f32(n, k, &random(n * k, 70, 0.1), format).unwrap();
        let bytes = host.data.byte_len() as f64;
        let w = g.upload_weight(host).unwrap();
        for m in [1usize, 64, 512] {
            let x = g.tensor(&random(m * k, 71, 1.0), [m, k]).unwrap();
            if m == 1 {
                time(&format!("matvec {format} {n}x{k}"), bytes, "GB/s", &|| {
                    g.matmul(&x, &w).unwrap()
                });
            } else {
                let flops = 2.0 * (m * n * k) as f64;
                time(
                    &format!("matmul {format} m={m} {n}x{k}"),
                    flops,
                    "GFLOP/s",
                    &|| g.matmul(&x, &w).unwrap(),
                );
            }
        }
    }
    let (h, kvh, d) = (16, 8, 128);
    for (m, len) in [(1usize, 512usize), (1, 4096), (512, 512)] {
        let mut cache = g.kv_cache(kvh, d, len).unwrap();
        let kv = g
            .tensor(&random(len * kvh * d, 72, 1.0), [len, kvh * d])
            .unwrap();
        g.kv_append(&mut cache, &kv, &kv).unwrap();
        let q = g.tensor(&random(m * h * d, 73, 1.0), [m, h * d]).unwrap();
        let params = AttentionParams {
            num_heads: h,
            num_kv_heads: kvh,
            head_dim: d,
            scale: 0.088,
            start_pos: len - m,
            sliding_window: None,
        };
        let flops = 4.0 * (m * h * d * len) as f64 / if m > 1 { 2.0 } else { 1.0 };
        time(
            &format!("attention m={m} len={len}"),
            flops,
            "GFLOP/s",
            &|| g.attention(&q, &cache, &params).unwrap(),
        );
    }
}

/// The single-dispatch decode path of `attention_inputs` (q, k and v views
/// of one fused projection) against the CPU backend, with and without
/// head norms and with partial rotary.
#[test]
fn fused_attention_inputs_match_the_cpu() {
    let Some(g) = gpu(&GpuOptions::default()) else {
        return;
    };
    let c = CpuBackend;
    let (h, kvh, d) = (4, 2, 64);
    let width = (h + 2 * kvh) * d;
    let rope = Rope::new(
        d,
        (0..16)
            .map(|i| 1.0 / 10_000f32.powf(i as f32 / 16.0))
            .collect(),
    );
    let (qn, kn) = (random(d, 80, 1.0), random(d, 81, 1.0));
    for with_norms in [false, true] {
        let mut gcache = g.kv_cache(kvh, d, 8).unwrap();
        let mut ccache = c.kv_cache(kvh, d, 8).unwrap();
        let gn = (
            g.tensor(&qn, [1, d]).unwrap(),
            g.tensor(&kn, [1, d]).unwrap(),
        );
        let cn = (
            c.tensor(&qn, [1, d]).unwrap(),
            c.tensor(&kn, [1, d]).unwrap(),
        );
        for pos in 0..3u32 {
            let qkv = random(width, 82 + u64::from(pos), 1.0);
            let gt = g.tensor(&qkv, [1, width]).unwrap();
            let ct = c.tensor(&qkv, [1, width]).unwrap();
            let gp = g.split_cols(&gt, &[h * d, kvh * d, kvh * d]).unwrap();
            assert!(gp.iter().all(|p| Rc::ptr_eq(&p.buf, &gt.buf)));
            let cp = c.split_cols(&ct, &[h * d, kvh * d, kvh * d]).unwrap();
            let gq = g
                .attention_inputs(
                    &gp[0],
                    &gp[1],
                    &gp[2],
                    with_norms.then_some((&gn.0, &gn.1, 1e-6)),
                    &[pos],
                    &rope,
                    &mut gcache,
                )
                .unwrap();
            let cq = c
                .attention_inputs(
                    &cp[0],
                    &cp[1],
                    &cp[2],
                    with_norms.then_some((&cn.0, &cn.1, 1e-6)),
                    &[pos],
                    &rope,
                    &mut ccache,
                )
                .unwrap();
            let what = format!("queries norms={with_norms} pos={pos}");
            assert_close(
                &what,
                &block_on(g.read(&gq)).unwrap(),
                cq.data(),
                1e-5,
                1e-5,
            )
            .unwrap();
            let params = AttentionParams {
                num_heads: h,
                num_kv_heads: kvh,
                head_dim: d,
                scale: 0.125,
                start_pos: pos as usize,
                sliding_window: None,
            };
            let ga = g.attention(&gq, &gcache, &params).unwrap();
            let ca = c.attention(&cq, &ccache, &params).unwrap();
            let what = format!("attention norms={with_norms} pos={pos}");
            assert_close(
                &what,
                &block_on(g.read(&ga)).unwrap(),
                ca.data(),
                1e-5,
                1e-4,
            )
            .unwrap();
        }
    }
}

#[test]
fn copied_caches_and_histories_continue_independently() {
    let Some(g) = gpu(&GpuOptions::default()) else {
        return;
    };
    let (kvh, d, h) = (2, 16, 4);
    let width = kvh * d;
    let params = |start_pos: usize| AttentionParams {
        num_heads: h,
        num_kv_heads: kvh,
        head_dim: d,
        scale: 0.25,
        start_pos,
        sliding_window: None,
    };
    let rows = |n: usize, seed: u64| g.tensor(&random(n * width, seed, 1.0), [n, width]).unwrap();
    let query = g.tensor(&random(h * d, 99, 1.0), [1, h * d]).unwrap();

    // A cache of 70 positions (past the first allocation), copied.
    let mut cache = g.kv_cache(kvh, d, 128).unwrap();
    g.kv_append(&mut cache, &rows(70, 1), &rows(70, 2)).unwrap();
    let mut copy = g.kv_copy(&cache).unwrap().unwrap();
    assert_eq!(g.kv_len(&copy), 70);
    // Writing to the original afterwards does not reach the copy.
    g.kv_append(&mut cache, &rows(1, 3), &rows(1, 4)).unwrap();
    g.kv_append(&mut copy, &rows(1, 5), &rows(1, 6)).unwrap();
    let got = block_on(g.read(&g.attention(&query, &copy, &params(70)).unwrap())).unwrap();
    // The same 71 positions appended directly.
    let mut direct = g.kv_cache(kvh, d, 128).unwrap();
    g.kv_append(&mut direct, &rows(70, 1), &rows(70, 2))
        .unwrap();
    g.kv_append(&mut direct, &rows(1, 5), &rows(1, 6)).unwrap();
    let expected = block_on(g.read(&g.attention(&query, &direct, &params(70)).unwrap())).unwrap();
    assert_eq!(got, expected);
    let original = block_on(g.read(&g.attention(&query, &cache, &params(70)).unwrap())).unwrap();
    assert_ne!(original, expected);
    // An empty cache copies to an empty cache.
    let empty = g.kv_copy(&g.kv_cache(kvh, d, 8).unwrap()).unwrap().unwrap();
    assert_eq!(g.kv_len(&empty), 0);

    // Convolution histories.
    let (channels, kernel) = (24, 3);
    let weight = g
        .tensor(&random(channels * kernel, 7, 0.5), [channels, kernel])
        .unwrap();
    let input = |seed: u64| {
        g.tensor(&random(2 * channels, seed, 1.0), [2, channels])
            .unwrap()
    };
    let mut state = g.conv_state(channels, kernel).unwrap();
    g.causal_conv1d(&input(10), &weight, None, &mut state)
        .unwrap();
    let mut copied = g.conv_copy(&state).unwrap().unwrap();
    g.causal_conv1d(&input(11), &weight, None, &mut state)
        .unwrap();
    let a = block_on(
        g.read(
            &g.causal_conv1d(&input(12), &weight, None, &mut copied)
                .unwrap(),
        ),
    )
    .unwrap();
    let mut replay = g.conv_state(channels, kernel).unwrap();
    g.causal_conv1d(&input(10), &weight, None, &mut replay)
        .unwrap();
    let b = block_on(
        g.read(
            &g.causal_conv1d(&input(12), &weight, None, &mut replay)
                .unwrap(),
        ),
    )
    .unwrap();
    assert_eq!(a, b);
}

#[test]
fn errors_are_classified() {
    let oom = wgpu::Error::OutOfMemory {
        source: Box::new(std::io::Error::other("heap exhausted")),
    };
    let fault = runtime::Fault::from_wgpu(&oom);
    assert!(matches!(&fault, runtime::Fault::OutOfMemory(m) if m.contains("heap exhausted")));
    let error = GpuError::from(fault);
    assert!(error.is_out_of_memory());
    assert!(error.to_string().contains("out of memory"));
    let validation = wgpu::Error::Validation {
        source: Box::new(std::io::Error::other("x")),
        description: "buffer too large".to_owned(),
    };
    assert!(matches!(
        GpuError::from(runtime::Fault::from_wgpu(&validation)),
        GpuError::Validation(m) if m.contains("buffer too large")
    ));
    assert!(GpuError::from(runtime::Fault::Lost("gone".to_owned())).is_device_lost());
}

#[test]
fn reports_memory_limits() {
    let Some(b) = gpu(&GpuOptions::default()) else {
        return;
    };
    let limits = b.memory_limits();
    let max = limits.max_buffer.expect("buffer limit");
    assert!(max >= 128 << 20, "{limits:?}");
    eprintln!("memory limits: {limits:?}");
    if cfg!(target_os = "macos") {
        assert!(limits.budget.is_some_and(|b| b > max / 2), "{limits:?}");
    }
    let Some(capped) = gpu(&GpuOptions {
        memory_budget: Some(1 << 20),
        ..GpuOptions::default()
    }) else {
        return;
    };
    assert_eq!(capped.memory_limits().budget, Some(1 << 20));
}

/// A buffer above the device's size limit fails in an error scope: the
/// next read reports it instead of returning zeros, and so does every read
/// after it (the device is not trusted any more).
#[test]
fn failed_allocations_reach_the_next_read() {
    let Some(b) = gpu(&GpuOptions::default()) else {
        return;
    };
    let x = b.tensor(&[1.0, 2.0], [1, 2]).unwrap();
    assert_eq!(block_on(b.read(&x)).unwrap(), [1.0, 2.0]);
    block_on(b.synchronize()).unwrap();
    assert!(b.device_error().is_none());

    // Forced error: more than the device can allocate in one buffer.
    let too_big = b.rt.limits.max_buffer_size.saturating_add(1 << 20);
    let _buffer = b.rt.alloc(too_big);
    let error = block_on(b.read(&x)).unwrap_err();
    assert!(
        matches!(error, GpuError::Validation(_) | GpuError::OutOfMemory(_)),
        "{error}"
    );
    assert!(block_on(b.synchronize()).is_err());
    assert!(b.device_error().is_some());
    // Uploads stop too.
    assert!(b.tensor(&[1.0], [1, 1]).is_err());
}

#[test]
fn a_lost_device_fails_reads() {
    let Some(b) = gpu(&GpuOptions::default()) else {
        return;
    };
    let x = b.tensor(&[3.0], [1, 1]).unwrap();
    let w = b
        .upload_weight(HostWeight::from_f32(1, 1, &[2.0], WeightFormat::F32).unwrap())
        .unwrap();
    assert_eq!(block_on(b.read(&b.matmul(&x, &w).unwrap())).unwrap(), [6.0]);
    b.destroy();
    let y = b.matmul(&x, &w).unwrap();
    let error = block_on(b.read(&y)).unwrap_err();
    assert!(error.is_device_lost(), "{error}");
    assert!(matches!(
        block_on(b.top_k(&y, 1)),
        Err(GpuError::DeviceLost(_))
    ));
    assert!(block_on(b.synchronize()).unwrap_err().is_device_lost());
}

#[test]
fn passes_the_training_conformance_suite() {
    let Some(b) = gpu(&GpuOptions::default()) else {
        return;
    };
    block_on(webslm_ops::train::conformance::run(&b)).unwrap();
}
