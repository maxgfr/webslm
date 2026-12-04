//! The multi-token prediction head of Qwen3.5 ([`webslm_models::mtp`])
//! against `fixtures/golden/mtp_qwen35.json`, written by
//! `scripts/fixtures/make_mtp_fixtures.py` from `transformers`' Qwen3.5
//! blocks wired as vLLM's MTP module: the logits of the first two drafts
//! (f32 weights, CPU), the head's argmax at every prompt position, and its
//! greedy drafts. Skipped (with a message) when the checkpoint is not in
//! `fixtures/cache/`.

use std::path::PathBuf;

use pollster::block_on;
use serde::Deserialize;
use webslm_core::{Checkpoint, LocalDirSource, ModelConfig, WeightFormat, WeightSource};
use webslm_cpu::CpuBackend;
use webslm_models::{ForwardOptions, LoadOptions, Logits, TextModel};
use webslm_ops::Backend;

#[derive(Deserialize)]
struct Golden {
    repo: String,
    input_ids: Vec<u32>,
    next_token: u32,
    first_draft_top: Top,
    second_draft_top: Top,
    argmax: Vec<u32>,
    drafts: Vec<u32>,
}

#[derive(Deserialize)]
struct Top {
    ids: Vec<u32>,
    logits: Vec<f32>,
}

const ATOL: f32 = 2e-3;
const RTOL: f32 = 2e-4;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn golden() -> Option<(PathBuf, Golden)> {
    let golden: Golden = serde_json::from_slice(
        &std::fs::read(root().join("fixtures/golden/mtp_qwen35.json")).expect("golden file"),
    )
    .expect("golden JSON");
    let dir = root()
        .join("fixtures/cache")
        .join(golden.repo.replace('/', "__"));
    if !dir.join("config.json").exists() {
        eprintln!("SKIPPED: checkpoint not found in {}", dir.display());
        return None;
    }
    Some((dir, golden))
}

fn load<B: Backend>(dir: &PathBuf, backend: B, format: WeightFormat, mtp: bool) -> TextModel<B> {
    let source = LocalDirSource::new(dir);
    let config =
        ModelConfig::from_slice(&block_on(source.read("config.json", None)).expect("config"))
            .expect("config.json");
    let checkpoint = block_on(Checkpoint::open(&source)).expect("checkpoint");
    let options = LoadOptions {
        weight_format: format,
        context_length: Some(256),
        vision: false,
        mtp,
        ..LoadOptions::default()
    };
    block_on(TextModel::load(&config, &checkpoint, backend, &options)).expect("load")
}

fn argmax(row: &[f32]) -> u32 {
    row.iter()
        .enumerate()
        .fold((0, f32::NEG_INFINITY), |(bi, bv), (i, &v)| {
            if v > bv { (i, v) } else { (bi, bv) }
        })
        .0 as u32
}

/// The head's logits of every prompt row, then of each further draft, and
/// the drafts.
struct Run {
    next_token: u32,
    /// Logits of the rows over the prompt, `[n, vocab]`.
    rows: Vec<f32>,
    /// Logits of the second draft.
    second: Vec<f32>,
    drafts: Vec<u32>,
}

fn run<B: Backend>(model: &TextModel<B>, golden: &Golden) -> Run {
    let b = model.backend();
    let ids = &golden.input_ids;
    let n = ids.len();
    let mut state = model.new_state().expect("state");
    let options = ForwardOptions {
        logits: Logits::Last,
        hidden_states: vec![model.layers().len()],
    };
    let out = model
        .forward_tensors(&mut state, ids, 0, &options)
        .expect("forward");
    let logits = block_on(b.read(&out.logits.expect("logits"))).expect("read");
    let next_token = argmax(&logits);
    let hidden = model
        .output_norm(&out.hidden_states[0].1)
        .expect("final norm");
    let mut mtp = model.new_mtp_state(64).expect("mtp state");
    let mut next: Vec<u32> = ids[1..].to_vec();
    next.push(next_token);
    let positions = model.rope_positions(&state, 0, n);
    let rows = model
        .mtp_forward(&mut mtp, &hidden, &next, &positions, 0)
        .expect("mtp forward");
    let logits = block_on(b.read(&model.mtp_logits(&rows).expect("mtp logits"))).expect("read");
    let vocab = logits.len() / n;
    let mut drafts = vec![argmax(&logits[(n - 1) * vocab..])];
    let mut last = b.slice_rows(&rows, n - 1, 1).expect("slice");
    let mut second = Vec::new();
    while drafts.len() < golden.drafts.len() {
        let at = n + drafts.len() - 1;
        let positions = model.rope_positions(&state, at, 1);
        last = model
            .mtp_forward(&mut mtp, &last, &[drafts[drafts.len() - 1]], &positions, at)
            .expect("draft step");
        let step = block_on(b.read(&model.mtp_logits(&last).expect("logits"))).expect("read");
        if second.is_empty() {
            second.clone_from(&step);
        }
        drafts.push(argmax(&step));
    }
    assert_eq!(mtp.len(), n + golden.drafts.len() - 1);
    Run {
        next_token,
        rows: logits,
        second,
        drafts,
    }
}

/// Largest difference to the reference top logits, and whether all are
/// within tolerance.
fn compare(what: &str, logits: &[f32], top: &Top) -> f32 {
    let mut worst = 0f32;
    for (&id, &expected) in top.ids.iter().zip(&top.logits) {
        let diff = (logits[id as usize] - expected).abs();
        worst = worst.max(diff);
        assert!(
            diff <= ATOL.max(RTOL * expected.abs()),
            "{what}: logit of {id} is {}, reference {expected}",
            logits[id as usize]
        );
    }
    worst
}

#[test]
fn first_draft_logits_match_the_reference() {
    let Some((dir, golden)) = golden() else {
        return;
    };
    let model = load(&dir, CpuBackend, WeightFormat::F32, true);
    assert!(model.has_mtp());
    let run = run(&model, &golden);
    assert_eq!(run.next_token, golden.next_token, "the model's next token");
    let n = golden.input_ids.len();
    let vocab = run.rows.len() / n;
    let first = compare(
        "first draft",
        &run.rows[(n - 1) * vocab..],
        &golden.first_draft_top,
    );
    let second = compare("second draft", &run.second, &golden.second_draft_top);
    let argmax: Vec<u32> = run.rows.chunks_exact(vocab).map(argmax).collect();
    assert_eq!(
        argmax, golden.argmax,
        "the head's argmax at each prompt row"
    );
    assert_eq!(run.drafts, golden.drafts, "greedy drafts");
    eprintln!(
        "REPORT mtp golden: max |logit diff| first draft {first:.2e}, second draft {second:.2e}"
    );
}

#[test]
fn the_head_loads_only_when_asked() {
    let Some((dir, _)) = golden() else {
        return;
    };
    let model = load(&dir, CpuBackend, WeightFormat::Q8_0, false);
    assert!(!model.has_mtp());
    assert!(model.new_mtp_state(8).is_err());
    let with = load(&dir, CpuBackend, WeightFormat::Q8_0, true);
    // The head's weights count in the estimate only when loaded.
    assert!(with.memory_estimate().weights > model.memory_estimate().weights);
}

#[cfg(not(target_arch = "wasm32"))]
mod gpu {
    use super::*;
    use webslm_gpu::GpuBackend;

    /// The head on the GPU (f32 weights): same drafts as the reference.
    #[test]
    fn drafts_match_the_reference_on_the_gpu() {
        let Some((dir, golden)) = golden() else {
            return;
        };
        let backend = match block_on(GpuBackend::new()) {
            Ok(b) => b,
            Err(e) => {
                eprintln!("SKIPPED: no GPU ({e})");
                return;
            }
        };
        let model = load(&dir, backend, WeightFormat::F32, true);
        let run = run(&model, &golden);
        assert_eq!(run.next_token, golden.next_token);
        assert_eq!(run.drafts, golden.drafts);
        let n = golden.input_ids.len();
        let vocab = run.rows.len() / n;
        let first = &run.rows[(n - 1) * vocab..];
        let worst = golden
            .first_draft_top
            .ids
            .iter()
            .zip(&golden.first_draft_top.logits)
            .fold(0f32, |m, (&id, &v)| m.max((first[id as usize] - v).abs()));
        eprintln!("REPORT mtp golden gpu: max |logit diff| first draft {worst:.2e}");
        assert!(worst < 5e-2, "first draft logits differ by {worst}");
    }
}
