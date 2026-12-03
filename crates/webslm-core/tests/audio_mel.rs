//! Whisper's log-mel features against `transformers`'
//! `WhisperFeatureExtractor`.
//!
//! `fixtures/golden/audio_mel.json` (written by
//! `scripts/fixtures/make_audio_fixtures.py`) holds the features of the
//! committed clip `fixtures/audio/librispeech_1272-128104-0000.wav` (its
//! torch path, float32) with 80 and 128 mel bins: every bin of a set of
//! frames, and the extremes and mean of the whole `[bins, 3000]` matrix.
//! The clip is read with webslm's WAV decoder, which must give the same
//! samples as the script's `int16 / 32768`.

use std::fs;
use std::path::PathBuf;

use serde::Deserialize;
use webslm_core::{Audio, MelConfig, MelExtractor};

#[derive(Deserialize)]
struct Golden {
    clip: String,
    samples: usize,
    first_samples: Vec<f32>,
    sum: f64,
    frames: Vec<usize>,
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    bins: usize,
    max: f32,
    min: f32,
    mean: f64,
    values: Vec<Vec<f32>>,
}

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

#[test]
fn mel_features_match_transformers() {
    let golden: Golden = serde_json::from_slice(
        &fs::read(root().join("fixtures/golden/audio_mel.json")).expect("golden"),
    )
    .expect("golden json");
    let bytes = fs::read(root().join("fixtures/audio").join(&golden.clip)).expect("clip");
    let audio = Audio::decode_wav(&bytes).expect("wav");
    assert_eq!(audio.sample_rate, 16000);
    assert_eq!(audio.samples.len(), golden.samples);
    assert_eq!(&audio.samples[..16], golden.first_samples.as_slice());
    let sum: f64 = audio.samples.iter().map(|&s| f64::from(s)).sum();
    assert!((sum - golden.sum).abs() < 1e-6, "{sum} vs {}", golden.sum);

    for case in &golden.cases {
        let mel = MelExtractor::new(MelConfig::whisper(case.bins)).expect("extractor");
        let features = mel.extract(&audio.samples);
        assert_eq!((features.n_mels, features.frames), (case.bins, 3000));
        let mut max_err = 0f32;
        for (&frame, values) in golden.frames.iter().zip(&case.values) {
            for (m, &expected) in values.iter().enumerate() {
                let err = (features.get(m, frame) - expected).abs();
                max_err = max_err.max(err);
            }
        }
        let max = features.data.iter().copied().fold(f32::MIN, f32::max);
        let min = features.data.iter().copied().fold(f32::MAX, f32::min);
        let mean =
            features.data.iter().map(|&v| f64::from(v)).sum::<f64>() / features.data.len() as f64;
        println!(
            "{} bins: max error {max_err:.2e} over {} frames; max {max} ({}), min {min} ({}), mean {mean:.7} ({:.7})",
            case.bins,
            golden.frames.len(),
            case.max,
            case.min,
            case.mean
        );
        // transformers computes in float32 (torch.stft, a float32 filter
        // matmul); webslm in float64, rounded once at the end.
        assert!(max_err < 2e-5, "{} bins: max error {max_err}", case.bins);
        assert!((max - case.max).abs() < 2e-5 && (min - case.min).abs() < 2e-5);
        assert!((mean - case.mean).abs() < 1e-5);
    }
}
