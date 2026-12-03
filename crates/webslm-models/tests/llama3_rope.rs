//! Llama 3 RoPE scaling (`rope_type: llama3`) against `transformers`.
//!
//! `fixtures/golden/llama3_rope.json` (`scripts/fixtures/make_llama3_fixtures.py`)
//! describes a tiny random Llama 3-style model (grouped-query attention,
//! tied embeddings, eight rotated frequencies spread over the three regimes
//! of the scaling) by its `config.json` and the seeds of its tensors,
//! rebuilt here with the same generator (`webslm_ops::conformance::random`).
//! It holds `transformers`' inverse frequencies and, at each of 48
//! positions, the top-10 logits.
//!
//! - The safetensors checkpoint, on the CPU and (when a GPU adapter exists)
//!   on the WebGPU backend: `rope_scaling` read from the `config.json`.
//! - The same checkpoint converted by llama.cpp's own converter
//!   (`make_gguf_fixtures.py`, `fixtures/cache/gguf/tiny-llama3-f32.gguf`,
//!   skipped with a message when missing), where the scaling is the
//!   `rope_freqs.weight` frequency factors.
//!
//! Tolerance: the golden bars of `golden.rs` (1e-3 absolute or 1e-4
//! relative); the fixture also records how far the logits move without the
//! scaling, which must be far above the differences seen.

use std::collections::BTreeMap;
use std::path::PathBuf;

use pollster::block_on;
use serde::Deserialize;
use webslm_core::gguf::GgufSource;
use webslm_core::{
    FilesSource, LocalDirSource, ModelConfig, RopeScaling, WeightFormat, WeightSource,
};
use webslm_cpu::CpuBackend;
#[cfg(not(target_arch = "wasm32"))]
use webslm_gpu::GpuBackend;
use webslm_models::train::write_safetensors;
use webslm_models::{ForwardOptions, LanguageModel, LoadOptions, Logits};
use webslm_ops::Backend;
use webslm_ops::conformance::random;

const ATOL: f32 = 1e-3;
const RTOL: f32 = 1e-4;
const GGUF_FILE: &str = "tiny-llama3-f32.gguf";

#[derive(Deserialize)]
struct Fixture {
    config: serde_json::Value,
    tensors: Vec<TensorSpec>,
    input_ids: Vec<u32>,
    inv_freq: Vec<f32>,
    /// `(id, logit)` of the ten largest logits, per position.
    top_logits: Vec<Vec<(u32, f32)>>,
    /// Largest logit change when the model runs without the scaling.
    unscaled_max_diff: f32,
}

#[derive(Deserialize)]
struct TensorSpec {
    name: String,
    shape: Vec<usize>,
    scale: f32,
    offset: f32,
    seed: u64,
}

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn fixture() -> Fixture {
    let path = root().join("fixtures/golden/llama3_rope.json");
    serde_json::from_slice(&std::fs::read(&path).expect("read llama3_rope.json"))
        .expect("parse llama3_rope.json")
}

/// The safetensors checkpoint the fixture describes.
fn checkpoint(f: &Fixture) -> FilesSource {
    let tensors: BTreeMap<String, (Vec<usize>, Vec<f32>)> = f
        .tensors
        .iter()
        .map(|t| {
            let n = t.shape.iter().product();
            let values = random(n, t.seed, t.scale)
                .into_iter()
                .map(|v| v + t.offset)
                .collect();
            (t.name.clone(), (t.shape.clone(), values))
        })
        .collect();
    // The test feeds token ids: any tokenizer does.
    let tokenizer = serde_json::json!({
        "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
        "normalizer": null, "pre_tokenizer": null, "post_processor": null, "decoder": null,
        "model": {"type": "WordLevel", "unk_token": "<unk>",
            "vocab": {"<unk>": 0, "<s>": 1, "</s>": 2}}
    });
    FilesSource::from_iter([
        ("config.json", f.config.to_string().into_bytes()),
        ("tokenizer.json", tokenizer.to_string().into_bytes()),
        (
            "model.safetensors",
            write_safetensors(&tensors, &BTreeMap::new()),
        ),
    ])
}

/// The GGUF conversion of the checkpoint, or `None` (with a message) when
/// it was not made.
fn gguf() -> Option<GgufSource<LocalDirSource>> {
    let dir = root().join("fixtures/cache/gguf");
    if !dir.join(GGUF_FILE).is_file() {
        eprintln!(
            "skipped: {GGUF_FILE} is missing (run `uv run scripts/fixtures/make_gguf_fixtures.py`)"
        );
        return None;
    }
    Some(block_on(GgufSource::open(LocalDirSource::new(dir), GGUF_FILE)).unwrap())
}

#[cfg(not(target_arch = "wasm32"))]
fn gpu_backend() -> Option<GpuBackend> {
    match block_on(GpuBackend::new()) {
        Ok(b) => Some(b),
        Err(e) => {
            eprintln!("skipped: no GPU ({e})");
            None
        }
    }
}

/// Logits of every position of the fixture's input.
fn logits<S: WeightSource, B: Backend>(source: S, backend: B, ids: &[u32]) -> Vec<f32> {
    let options = LoadOptions {
        weight_format: WeightFormat::F32,
        context_length: Some(64),
        ..LoadOptions::default()
    };
    let lm = block_on(LanguageModel::load(source, backend, &options)).unwrap();
    let mut state = lm.model.new_state().unwrap();
    let forward = ForwardOptions {
        logits: Logits::All,
        hidden_states: Vec::new(),
    };
    block_on(lm.model.forward_with(&mut state, ids, 0, &forward))
        .unwrap()
        .logits
        .unwrap()
}

/// Checks the top-10 logits of every position against the fixture.
fn check(label: &str, f: &Fixture, logits: &[f32]) {
    let vocab = logits.len() / f.input_ids.len();
    let mut max = 0f32;
    for (pos, top) in f.top_logits.iter().enumerate() {
        let row = &logits[pos * vocab..(pos + 1) * vocab];
        for &(id, expected) in top {
            let ours = row[id as usize];
            let diff = (ours - expected).abs();
            max = max.max(diff);
            assert!(
                diff <= ATOL || diff <= RTOL * expected.abs(),
                "{label}: position {pos}, token {id}: {ours} vs {expected}"
            );
        }
    }
    eprintln!(
        "{label}: largest logit difference {max} (without the scaling: {})",
        f.unscaled_max_diff
    );
    assert!(max * 100.0 < f.unscaled_max_diff, "{label}: not sensitive");
}

#[test]
fn config_gives_the_frequencies_of_transformers() {
    let f = fixture();
    let text = ModelConfig::from_json(&f.config.to_string())
        .unwrap()
        .text()
        .unwrap();
    assert!(
        matches!(text.rope.scaling, RopeScaling::Llama3 { .. }),
        "{:?}",
        text.rope.scaling
    );
    let ours = text.rope.inv_freq(text.head_dim());
    assert_eq!(ours.len(), f.inv_freq.len());
    for (a, b) in ours.iter().zip(&f.inv_freq) {
        assert!((a - b).abs() <= 1e-6 * b.abs(), "{a} vs {b}");
    }
}

#[test]
fn safetensors_cpu() {
    let f = fixture();
    let logits = logits(checkpoint(&f), CpuBackend, &f.input_ids);
    check("safetensors, CPU", &f, &logits);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn safetensors_gpu() {
    let Some(backend) = gpu_backend() else {
        return;
    };
    let f = fixture();
    let logits = logits(checkpoint(&f), backend, &f.input_ids);
    check("safetensors, GPU", &f, &logits);
}

#[test]
fn gguf_rope_freqs_cpu() {
    let Some(source) = gguf() else {
        return;
    };
    assert!(source.gguf().tensor("rope_freqs.weight").is_some());
    let config: serde_json::Value =
        serde_json::from_slice(&block_on(source.read("config.json", None)).unwrap()).unwrap();
    assert_eq!(config["rope_scaling"]["rope_type"], "freq_factors");
    let f = fixture();
    let logits = logits(source, CpuBackend, &f.input_ids);
    check("GGUF, CPU", &f, &logits);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn gguf_rope_freqs_gpu() {
    let Some(source) = gguf() else {
        return;
    };
    let Some(backend) = gpu_backend() else {
        return;
    };
    let f = fixture();
    let logits = logits(source, backend, &f.input_ids);
    check("GGUF, GPU", &f, &logits);
}
