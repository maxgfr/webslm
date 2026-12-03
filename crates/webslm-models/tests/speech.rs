//! Whisper against `transformers` goldens
//! (`scripts/fixtures/make_audio_fixtures.py`): samples of the encoder's
//! last hidden states, and the greedy token ids and text of each
//! transcription (language given or detected, transcribe or translate, a
//! 36 s input in two 30 s windows), on the CPU and (natively, when an
//! adapter is available) on the GPU.
//!
//! Checkpoints are read from `fixtures/cache/` (`uv run
//! scripts/fixtures/make_audio_fixtures.py --download-only`); a missing one
//! skips its test. Run with `cargo test --release -p webslm-models --test
//! speech -- --nocapture` for the report (errors, real-time factors).

use std::path::{Path, PathBuf};
use std::time::Instant;

use pollster::block_on;
use serde::Deserialize;
use webslm_core::{Audio, LocalDirSource, WeightFormat};
use webslm_cpu::CpuBackend;
use webslm_models::{LoadOptions, SpeechModel, Task, TranscribeOptions};
use webslm_ops::Backend;

/// Largest difference of an encoder state to the reference, relative to
/// the largest magnitude of its row.
const RTOL: f64 = 1e-4;

#[derive(Deserialize)]
struct Encoder {
    rows: Vec<usize>,
    head: Vec<Vec<f32>>,
    row_norms: Vec<f64>,
}

#[derive(Deserialize)]
struct Window {
    sequence: Vec<u32>,
    text: String,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    #[serde(default)]
    language: Option<String>,
    #[serde(default)]
    detected_language: Option<String>,
    #[serde(default)]
    task: Option<String>,
    #[serde(default)]
    sequence: Vec<u32>,
    #[serde(default)]
    text: String,
    #[serde(default)]
    samples: usize,
    #[serde(default)]
    windows: Vec<Window>,
}

#[derive(Deserialize)]
struct Golden {
    repo: String,
    multilingual: bool,
    clip: String,
    encoder: Encoder,
    cases: Vec<Case>,
}

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn golden(key: &str) -> Golden {
    let path = root().join(format!("fixtures/golden/whisper_{key}.json"));
    serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap()
}

fn checkpoint(repo: &str) -> Option<PathBuf> {
    let dir = root().join("fixtures/cache").join(repo.replace('/', "__"));
    (dir.join("config.json").exists() && dir.join("model.safetensors").exists()).then_some(dir)
}

fn clip(name: &str) -> Audio {
    Audio::decode_wav(&std::fs::read(root().join("fixtures/audio").join(name)).unwrap()).unwrap()
}

/// The clip and a second of silence, six times (the script's long input).
fn long_input(clip: &Audio) -> Audio {
    let mut samples = Vec::new();
    for _ in 0..6 {
        samples.extend_from_slice(&clip.samples);
        samples.extend(std::iter::repeat_n(0.0, 16000));
    }
    Audio::new(samples, 16000).unwrap()
}

fn load<B: Backend>(dir: &Path, backend: B) -> SpeechModel<B> {
    let options = LoadOptions {
        weight_format: WeightFormat::F32,
        ..LoadOptions::default()
    };
    block_on(SpeechModel::load(
        LocalDirSource::new(dir),
        backend,
        &options,
    ))
    .unwrap()
}

/// Checks every case of `key`; returns the largest relative error of the
/// encoder states and the real-time factor of the short transcription.
fn check<B: Backend>(key: &str, model: &SpeechModel<B>, rtol: f64) -> (f64, f64) {
    let golden = golden(key);
    assert_eq!(model.is_multilingual(), golden.multilingual, "{key}");
    let audio = clip(&golden.clip);

    let states = block_on(model.encoder_states(&audio.samples)).unwrap();
    let dim = model.hidden_size();
    assert_eq!(states.len(), 1500 * dim);
    let mut worst = 0f64;
    for ((&row, head), &norm) in golden
        .encoder
        .rows
        .iter()
        .zip(&golden.encoder.head)
        .zip(&golden.encoder.row_norms)
    {
        let got = &states[row * dim..(row + 1) * dim];
        let scale = got.iter().fold(0f64, |m, &v| m.max(f64::from(v).abs()));
        for (&a, &b) in got.iter().zip(head) {
            let err = (f64::from(a) - f64::from(b)).abs() / scale;
            worst = worst.max(err);
        }
        let got_norm = got
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            .sqrt();
        assert!(
            (got_norm - norm).abs() / norm < rtol,
            "{key}: norm of row {row}: {got_norm} vs {norm}"
        );
    }
    assert!(
        worst <= rtol,
        "{key}: encoder states: relative error {worst:e}"
    );

    let mut rtf = 0.0;
    for case in &golden.cases {
        if case.name == "long" {
            let long = long_input(&audio);
            assert_eq!(long.samples.len(), case.samples);
            let options = TranscribeOptions {
                language: golden.multilingual.then(|| "en".to_owned()),
                ..TranscribeOptions::default()
            };
            let result = block_on(model.transcribe(&long, &options, |_| true)).unwrap();
            assert_eq!(result.segments.len(), case.windows.len(), "{key}: windows");
            for (i, (segment, window)) in result.segments.iter().zip(&case.windows).enumerate() {
                assert_eq!(segment.tokens, window.sequence, "{key}: window {i}");
                assert_eq!(segment.text, window.text, "{key}: window {i}");
                assert_eq!(segment.start, 30.0 * i as f64);
            }
            let joined: String = case.windows.iter().map(|w| w.text.as_str()).collect();
            assert_eq!(result.text, joined.trim());
            continue;
        }
        let task = match case.task.as_deref() {
            Some(t) => t.parse::<Task>().unwrap(),
            None => Task::Transcribe,
        };
        let options = TranscribeOptions {
            language: case.language.clone(),
            task,
            max_new_tokens: None,
        };
        let mut streamed = String::new();
        let start = Instant::now();
        let result = block_on(model.transcribe(&audio, &options, |delta| {
            streamed.push_str(delta);
            true
        }))
        .unwrap();
        let elapsed = start.elapsed().as_secs_f64();
        if case.name == "en_transcribe" || case.name == "transcribe" {
            rtf = elapsed / audio.duration();
        }
        assert_eq!(result.segments.len(), 1);
        assert_eq!(
            result.segments[0].tokens, case.sequence,
            "{key}: {} tokens",
            case.name
        );
        assert_eq!(result.text, case.text.trim(), "{key}: {} text", case.name);
        assert_eq!(
            streamed.trim(),
            result.text,
            "{key}: {} streamed",
            case.name
        );
        if let Some(detected) = &case.detected_language {
            assert_eq!(
                result.language.as_deref().map(|l| format!("<|{l}|>")),
                Some(detected.clone()),
                "{key}: detected language"
            );
        }
        assert!(!result.stopped);
    }
    (worst, rtf)
}

fn run_cpu(key: &str) {
    let golden = golden(key);
    let Some(dir) = checkpoint(&golden.repo) else {
        eprintln!("skipping {key}: {} not in fixtures/cache", golden.repo);
        return;
    };
    let model = load(&dir, CpuBackend);
    let (worst, rtf) = check(key, &model, RTOL);
    eprintln!(
        "{key} (cpu, f32): encoder states within {worst:.2e}, tokens identical, real-time factor {rtf:.3}"
    );
}

#[test]
fn whisper_tiny() {
    run_cpu("tiny");
}

#[test]
fn whisper_tiny_en() {
    run_cpu("tiny_en");
}

#[test]
fn whisper_base() {
    run_cpu("base");
}

/// The callback stops the transcription; the English-only checkpoint
/// refuses other languages and translation; a 44.1 kHz input is resampled.
#[test]
fn whisper_options() {
    let golden = golden("tiny_en");
    let Some(dir) = checkpoint(&golden.repo) else {
        eprintln!("skipping whisper_options: not in fixtures/cache");
        return;
    };
    let model = load(&dir, CpuBackend);
    let audio = clip(&golden.clip);
    let mut calls = 0;
    let stopped = block_on(
        model.transcribe(&audio, &TranscribeOptions::default(), |_| {
            calls += 1;
            calls < 3
        }),
    )
    .unwrap();
    assert!(stopped.stopped);
    assert_eq!(calls, 3);
    assert!(stopped.segments[0].tokens.len() < golden.cases[0].sequence.len());

    let french = TranscribeOptions {
        language: Some("fr".to_owned()),
        ..TranscribeOptions::default()
    };
    assert!(block_on(model.transcribe(&audio, &french, |_| true)).is_err());
    let translate = TranscribeOptions {
        task: Task::Translate,
        ..TranscribeOptions::default()
    };
    assert!(block_on(model.transcribe(&audio, &translate, |_| true)).is_err());

    let resampled = audio.resampled(44100).unwrap();
    let result =
        block_on(model.transcribe(&resampled, &TranscribeOptions::default(), |_| true)).unwrap();
    assert_eq!(result.text, golden.cases[0].text.trim());

    let empty = Audio::new(Vec::new(), 16000).unwrap();
    let result =
        block_on(model.transcribe(&empty, &TranscribeOptions::default(), |_| true)).unwrap();
    assert!(result.text.is_empty() && result.segments.is_empty());
}

#[cfg(not(target_arch = "wasm32"))]
mod gpu {
    use super::*;
    use webslm_gpu::GpuBackend;

    /// [`RTOL`] for the GPU (other summation orders, an `erf`
    /// approximation).
    const GPU_RTOL: f64 = 1e-3;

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
        let model = load(&dir, gpu);
        let (worst, rtf) = check(key, &model, GPU_RTOL);
        eprintln!(
            "{key} (gpu, f32): encoder states within {worst:.2e}, tokens identical, real-time factor {rtf:.3}"
        );
    }

    #[test]
    fn whisper_tiny_gpu() {
        run_gpu("tiny");
    }

    #[test]
    fn whisper_tiny_en_gpu() {
        run_gpu("tiny_en");
    }

    #[test]
    fn whisper_base_gpu() {
        run_gpu("base");
    }
}
