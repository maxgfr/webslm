//! Encoders against sentence-transformers and model2vec goldens
//! (`scripts/fixtures/make_encoder_fixtures.py`): the token ids, the
//! embeddings with the repository's pooling and normalization, CLS pooling
//! without normalization, and samples of the last hidden states, on the
//! CPU and (natively, when an adapter is available) on the GPU.
//!
//! Tolerance: an embedding passes when its largest difference to the
//! reference is within `RTOL` of the reference's largest magnitude (the
//! vectors of ModernBERT have outlier dimensions far larger than the rest).
//! Both sides compute in f32 in different orders; the reported maxima are
//! a few 1e-7 to 1e-6 relative.
//!
//! Checkpoints are read from `fixtures/cache/` (`uv run
//! scripts/fixtures/make_encoder_fixtures.py --download-only`); a missing
//! one skips its test. Run with `cargo test --release -p webslm-models
//! --test encoder -- --nocapture` for the report.

use std::path::{Path, PathBuf};

use pollster::block_on;
use serde::Deserialize;
use webslm_core::{LocalDirSource, WeightFormat};
use webslm_cpu::CpuBackend;
use webslm_models::{EmbedOptions, EncoderModel, LoadOptions, Pooling};
use webslm_ops::Backend;

/// Largest difference, relative to the largest magnitude of the reference
/// vector, of f32 weights.
const RTOL: f64 = 1e-5;
/// The same bar for the GPU (other summation orders, an `erf`
/// approximation within 1.5e-7).
const GPU_RTOL: f64 = 1e-4;

#[derive(Deserialize)]
struct Case {
    text: String,
    input_ids: Vec<u32>,
    embedding: Vec<f32>,
    #[serde(default)]
    cls: Option<Vec<f32>>,
    #[serde(default)]
    hidden_rows: Vec<usize>,
    #[serde(default)]
    hidden_head: Vec<Vec<f32>>,
}

#[derive(Deserialize)]
struct Golden {
    repo: String,
    max_length: usize,
    pooling: Vec<String>,
    normalize: bool,
    cases: Vec<Case>,
}

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn golden(key: &str) -> Golden {
    let path = root().join(format!("fixtures/golden/encoder_{key}.json"));
    serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap()
}

/// The checkpoint directory, when downloaded.
fn checkpoint(repo: &str) -> Option<PathBuf> {
    let dir = root().join("fixtures/cache").join(repo.replace('/', "__"));
    (dir.join("config.json").exists() && dir.join("model.safetensors").exists()).then_some(dir)
}

/// Largest difference of `got` to `want`, relative to `want`'s largest
/// magnitude.
fn relative_error(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len(), "lengths differ");
    let scale = want.iter().fold(0f64, |m, &v| m.max(f64::from(v).abs()));
    let diff = got.iter().zip(want).fold(0f64, |m, (&a, &b)| {
        m.max((f64::from(a) - f64::from(b)).abs())
    });
    if scale == 0.0 { diff } else { diff / scale }
}

fn load<B: Backend>(dir: &Path, backend: B, format: WeightFormat) -> EncoderModel<B> {
    let options = LoadOptions {
        weight_format: format,
        ..LoadOptions::default()
    };
    block_on(EncoderModel::load(
        LocalDirSource::new(dir),
        backend,
        &options,
    ))
    .unwrap()
}

/// Runs every case of `key` on `model`; returns the largest relative error
/// of the embeddings, CLS vectors and hidden samples.
fn check<B: Backend>(key: &str, model: &EncoderModel<B>, rtol: f64) -> f64 {
    let golden = golden(key);
    assert_eq!(
        model.max_length(),
        Some(golden.max_length),
        "{key}: max length"
    );
    let pooling: Vec<String> = model
        .sentence
        .pooling
        .iter()
        .map(|p| p.as_str().to_owned())
        .collect();
    assert_eq!(pooling, golden.pooling, "{key}: pooling");
    assert_eq!(model.normalizes(), golden.normalize, "{key}: normalization");
    let texts: Vec<&str> = golden.cases.iter().map(|c| c.text.as_str()).collect();
    for (case, text) in golden.cases.iter().zip(&texts) {
        assert_eq!(
            model.tokenize(text).unwrap(),
            case.input_ids,
            "{key}: token ids of {text:?}"
        );
    }
    // All texts in one call: batched, attention kept within each text.
    let embeddings = block_on(model.embed(&texts, &EmbedOptions::default())).unwrap();
    assert_eq!(embeddings.len(), texts.len());
    let mut worst = 0f64;
    for (i, case) in golden.cases.iter().enumerate() {
        let err = relative_error(embeddings.get(i).unwrap(), &case.embedding);
        assert!(
            err <= rtol,
            "{key}: embedding of {:?}: relative error {err:e}",
            case.text
        );
        assert_eq!(embeddings.tokens[i], case.input_ids.len());
        worst = worst.max(err);
    }
    let with_cls: Vec<&Case> = golden.cases.iter().filter(|c| c.cls.is_some()).collect();
    if !with_cls.is_empty() {
        let texts: Vec<&str> = with_cls.iter().map(|c| c.text.as_str()).collect();
        let cls = block_on(model.embed(
            &texts,
            &EmbedOptions {
                pooling: Some(Pooling::Cls),
                normalize: Some(false),
            },
        ))
        .unwrap();
        let ids: Vec<Vec<u32>> = with_cls.iter().map(|c| c.input_ids.clone()).collect();
        let hidden = block_on(model.hidden_states(&ids)).unwrap();
        let dim = model.hidden_size();
        for (i, case) in with_cls.iter().enumerate() {
            let err = relative_error(cls.get(i).unwrap(), case.cls.as_ref().unwrap());
            assert!(err <= rtol, "{key}: CLS of {:?}: {err:e}", case.text);
            worst = worst.max(err);
            for (&row, head) in case.hidden_rows.iter().zip(&case.hidden_head) {
                let got = &hidden[i][row * dim..row * dim + head.len()];
                // Relative to the row's CLS-scale magnitude: the head of a
                // row may be tiny.
                let scale = case
                    .cls
                    .as_ref()
                    .unwrap()
                    .iter()
                    .fold(0f32, |m, &v| m.max(v.abs()));
                let diff = got
                    .iter()
                    .zip(head)
                    .fold(0f32, |m, (&a, &b)| m.max((a - b).abs()));
                assert!(
                    f64::from(diff / scale) <= rtol * 10.0,
                    "{key}: hidden row {row} of {:?}: {diff:e}",
                    case.text
                );
            }
        }
    }
    worst
}

fn run_cpu(key: &str) {
    let golden = golden(key);
    let Some(dir) = checkpoint(&golden.repo) else {
        eprintln!("skipping {key}: {} not in fixtures/cache", golden.repo);
        return;
    };
    let model = load(&dir, CpuBackend, WeightFormat::F32);
    let worst = check(key, &model, RTOL);
    eprintln!("{key} (cpu, f32): largest relative error {worst:.2e}");
}

#[test]
fn minilm() {
    run_cpu("minilm");
}

#[test]
fn ettin() {
    run_cpu("ettin");
}

#[test]
fn mmbert() {
    run_cpu("mmbert");
}

#[test]
fn potion() {
    run_cpu("potion");
}

/// Q8_0 weights: the same directions (cosine above 0.999 to the f32
/// reference).
#[test]
fn minilm_q8() {
    let golden = golden("minilm");
    let Some(dir) = checkpoint(&golden.repo) else {
        eprintln!("skipping minilm_q8: not in fixtures/cache");
        return;
    };
    let model = load(&dir, CpuBackend, WeightFormat::Q8_0);
    let texts: Vec<&str> = golden.cases.iter().map(|c| c.text.as_str()).collect();
    let embeddings = block_on(model.embed(&texts, &EmbedOptions::default())).unwrap();
    for (got, case) in embeddings.vectors().zip(&golden.cases) {
        let cosine: f32 = got.iter().zip(&case.embedding).map(|(a, b)| a * b).sum();
        assert!(cosine > 0.999, "{:?}: cosine {cosine}", case.text);
    }
}

#[cfg(not(target_arch = "wasm32"))]
mod gpu {
    use super::*;
    use webslm_gpu::GpuBackend;

    fn run_gpu(key: &str) {
        let golden = golden(key);
        let Some(dir) = checkpoint(&golden.repo) else {
            eprintln!("skipping {key}_gpu: not in fixtures/cache");
            return;
        };
        let Ok(gpu) = block_on(GpuBackend::new()) else {
            eprintln!("skipping {key}_gpu: no GPU adapter");
            return;
        };
        let model = load(&dir, gpu, WeightFormat::F32);
        let worst = check(key, &model, GPU_RTOL);
        eprintln!("{key} (gpu, f32): largest relative error {worst:.2e}");
    }

    #[test]
    fn minilm_gpu() {
        run_gpu("minilm");
    }

    #[test]
    fn ettin_gpu() {
        run_gpu("ettin");
    }

    #[test]
    fn mmbert_gpu() {
        run_gpu("mmbert");
    }
}
