//! The entire checkpoint is generated in memory. No network or fixture cache.
use pollster::block_on;
use webslm_core::gguf::{GgmlType, GgufValue, GgufWriter};
use webslm_core::quant::BlockQ8_0;
use webslm_core::{FilesSource, WeightFormat};
use webslm_cpu::CpuBackend;
use webslm_example_custom_architecture::{ARCHITECTURE, SyntheticModel};
use webslm_models::{Activations, ForwardOptions, LoadOptions, Logits};
use webslm_ops::Backend;

const D: usize = 32;
const VOCAB: usize = 4;
const FILE: &str = "model.gguf";
const IDS: &[u32] = &[0, 1, 2, 0];

fn embedding(token: usize, i: usize) -> f32 {
    (((i + token * 3) % 11) as f32 - 5.0) / 8.0
}

fn matrix(
    w: &mut GgufWriter,
    name: &str,
    rows: usize,
    f: impl Fn(usize, usize) -> f32,
    quantized: bool,
) {
    let values: Vec<_> = (0..rows)
        .flat_map(|r| (0..D).map(move |c| (r, c)))
        .map(|(r, c)| f(r, c))
        .collect();
    let (kind, bytes) = if quantized {
        let mut bytes = Vec::new();
        for row in values.as_chunks::<D>().0 {
            let block = BlockQ8_0::quantize(row);
            bytes.extend(block.d.to_le_bytes());
            bytes.extend(block.qs.map(|v| v as u8));
        }
        (GgmlType::Q8_0, bytes)
    } else {
        (
            GgmlType::F32,
            values.into_iter().flat_map(f32::to_le_bytes).collect(),
        )
    };
    w.tensor(name, &[rows, D], kind, bytes);
}

fn checkpoint(quantized: bool) -> FilesSource {
    let s = |v: &str| GgufValue::String(v.into());
    let mut w = GgufWriter::new();
    w.metadata("general.architecture", s(ARCHITECTURE))
        .metadata("tokenizer.ggml.model", s("gpt2"))
        .metadata(
            "tokenizer.ggml.tokens",
            GgufValue::Array(["a", "b", "c", "d"].map(s).to_vec()),
        )
        .metadata("tokenizer.ggml.merges", GgufValue::Array(vec![]));
    for (key, value) in [
        ("block_count", 1),
        ("embedding_length", D as u32),
        ("feed_forward_length", D as u32),
        ("attention.head_count", 1),
        ("attention.head_count_kv", 1),
        ("context_length", 32),
    ] {
        w.metadata(format!("{ARCHITECTURE}.{key}"), GgufValue::U32(value));
    }
    w.metadata(
        format!("{ARCHITECTURE}.attention.layer_norm_rms_epsilon"),
        GgufValue::F32(1e-5),
    );
    let identity = |r, c| f32::from(r == c);
    matrix(&mut w, "tokens.weight", VOCAB, embedding, quantized);
    // Zero Q and K imply a uniform causal average of normalized values.
    for name in ["query", "key", "gate", "up", "down"] {
        matrix(
            &mut w,
            &format!("block.0.{name}.weight"),
            D,
            |_, _| 0.0,
            quantized,
        );
    }
    for name in ["value", "projection"] {
        matrix(
            &mut w,
            &format!("block.0.{name}.weight"),
            D,
            identity,
            quantized,
        );
    }
    for name in [
        "norm.weight",
        "block.0.attention_norm.weight",
        "block.0.mlp_norm.weight",
        "head.norm.weight",
        "head.output_norm.weight",
    ] {
        w.tensor(
            name,
            &[D],
            GgmlType::F32,
            [1.0f32; D].into_iter().flat_map(f32::to_le_bytes).collect(),
        );
    }
    // The head's Q, K and V are identity projections. Its RoPE and full
    // attention therefore have a nontrivial, independently computed result.
    matrix(
        &mut w,
        "head.qkv.weight",
        3 * D,
        |r, c| identity(r % D, c),
        false,
    );
    matrix(&mut w, "head.output.weight", 2, identity, false);
    FilesSource::from_iter([(FILE, w.to_bytes())])
}

fn options(format: WeightFormat) -> LoadOptions {
    LoadOptions {
        weight_format: format,
        activations: Activations::F32,
        context_length: Some(16),
        ..LoadOptions::default()
    }
}

fn close(actual: &[f32], reference: &[f32], tol: f32) {
    assert_eq!(actual.len(), reference.len());
    for (i, (&a, &r)) in actual.iter().zip(reference).enumerate() {
        assert!((a - r).abs() <= tol, "{i}: {a} != {r}");
    }
}

fn normalize(x: &[f32], center: bool) -> Vec<f32> {
    let mean = if center {
        x.iter().sum::<f32>() / D as f32
    } else {
        0.0
    };
    let scale = (x.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / D as f32 + 1e-5).sqrt();
    x.iter().map(|v| (v - mean) / scale).collect()
}

fn reference() -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut hidden = Vec::new();
    let mut logits = Vec::new();
    let mut sum = [0.0; D];
    for (t, &id) in IDS.iter().enumerate() {
        let input: Vec<_> = (0..D).map(|i| embedding(id as usize, i)).collect();
        for (s, v) in sum.iter_mut().zip(normalize(&input, false)) {
            *s += v;
        }
        let row: Vec<_> = input
            .iter()
            .zip(sum)
            .map(|(v, s)| v + s / (t + 1) as f32)
            .collect();
        let norm = normalize(&row, false);
        for token in 0..VOCAB {
            logits.push(
                norm.iter()
                    .enumerate()
                    .map(|(i, v)| v * embedding(token, i))
                    .sum(),
            );
        }
        hidden.extend(row);
    }
    let rows: Vec<_> = hidden
        .as_chunks::<D>()
        .0
        .iter()
        .map(|x| normalize(x, true))
        .collect();
    let rotated: Vec<_> = rows
        .iter()
        .enumerate()
        .map(|(t, row)| {
            let mut out = row.clone();
            for i in 0..D / 2 {
                let angle = t as f32 * 10000f32.powf(-((2 * i) as f32) / D as f32);
                let (s, c) = angle.sin_cos();
                out[i] = row[i] * c - row[i + D / 2] * s;
                out[i + D / 2] = row[i + D / 2] * c + row[i] * s;
            }
            out
        })
        .collect();
    let mut pooled = vec![0.0; 2];
    for q in &rotated {
        let weights: Vec<_> = rotated
            .iter()
            .map(|k| (q.iter().zip(k).map(|(a, b)| a * b).sum::<f32>() / (D as f32).sqrt()).exp())
            .collect();
        let total = weights.iter().sum::<f32>();
        let x: Vec<_> = (0..D)
            .map(|i| {
                rows.iter()
                    .zip(&weights)
                    .map(|(r, w)| r[i] * w / total)
                    .sum::<f32>()
            })
            .map(|v| 0.5 * v * (1.0 + (0.7978846 * (v + 0.044715 * v.powi(3))).tanh()))
            .collect();
        for (p, v) in pooled.iter_mut().zip(normalize(&x, false)) {
            *p += v / IDS.len() as f32;
        }
    }
    (hidden, logits, pooled)
}

fn check<B: Backend>(b: B) {
    block_on(async {
        let model = SyntheticModel::load(checkpoint(false), FILE, b, &options(WeightFormat::F32))
            .await
            .unwrap();
        let decoder = &model.decoder.model;
        let b = decoder.backend();
        assert_eq!(
            model.decoder.tokenizer.encode("abcd", false).unwrap(),
            [0, 1, 2, 3]
        );
        assert!(webslm_models::family::registered_model_types().contains(&ARCHITECTURE.to_owned()));
        let mut state = decoder.new_state().unwrap();
        let opts = ForwardOptions {
            logits: Logits::All,
            hidden_states: vec![1],
        };
        let out = decoder.forward_tensors(&mut state, IDS, 0, &opts).unwrap();
        let (hidden, logits, head) = reference();
        close(
            &b.read(&out.hidden_states[0].1).await.unwrap(),
            &hidden,
            1e-4,
        );
        close(
            &b.read(out.logits.as_ref().unwrap()).await.unwrap(),
            &logits,
            1e-4,
        );
        close(
            &model
                .head
                .classify(b, &out.hidden_states[0].1)
                .await
                .unwrap(),
            &head,
            1e-4,
        );
        let mut stepwise = decoder.new_state().unwrap();
        let mut actual = Vec::new();
        for (i, &id) in IDS.iter().enumerate() {
            actual.extend(
                decoder
                    .forward_with(&mut stepwise, &[id], i, &opts)
                    .await
                    .unwrap()
                    .logits
                    .unwrap(),
            );
        }
        close(&actual, &logits, 1e-4);
        let wrong_width = b.tensor(&[1.0], [1, 1]).unwrap();
        assert!(model.head.classify(b, &wrong_width).await.is_err());
    });
}

#[test]
fn public_api_matches_independent_reference() {
    check(CpuBackend);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn public_api_on_gpu() {
    if let Ok(gpu) = block_on(webslm_gpu::GpuBackend::new()) {
        check(gpu);
    } else {
        eprintln!("skipping: no GPU adapter");
    }
}

#[test]
fn prequantized_gguf_matches_quantization_at_load() {
    let run = |quantized| {
        block_on(async {
            let model = SyntheticModel::load(
                checkpoint(quantized),
                FILE,
                CpuBackend,
                &options(WeightFormat::Q8_0),
            )
            .await
            .unwrap();
            assert_eq!(model.decoder.model.weight_format(), WeightFormat::Q8_0);
            let decoder = &model.decoder.model;
            let mut state = decoder.new_state().unwrap();
            decoder
                .forward_with(
                    &mut state,
                    IDS,
                    0,
                    &ForwardOptions {
                        logits: Logits::All,
                        hidden_states: vec![],
                    },
                )
                .await
                .unwrap()
                .logits
                .unwrap()
        })
    };
    assert_eq!(run(true), run(false));
}
