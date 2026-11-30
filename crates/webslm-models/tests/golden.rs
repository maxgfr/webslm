//! Golden tests against the reference `transformers` implementation.
//!
//! `fixtures/golden/<model>.json` holds, for three prompts, the rendered chat
//! prompt, its token ids, the top-20 logits of the last prompt position and
//! 32 greedy tokens, all computed in float32 by
//! `scripts/fixtures/make_fixtures.py`. The checkpoints themselves live in
//! `fixtures/cache/` (gitignored, downloaded by `cargo xtask fixtures`); a
//! test whose checkpoint is missing is skipped with a message.
//!
//! Tolerance for F32 weights: a logit passes when it is within 1e-3
//! absolute *or* 1e-4 relative of the reference. Both sides compute in
//! f32 but sum in different orders (blocked BLAS versus eight-lane dot
//! products over up to 4608 terms), through 16 to 30 layers; the resulting
//! differences are a few 1e-5 on logits of magnitude 10 to 30 (see the
//! reported maxima), far from what a wrong kernel produces (> 0.1).
//!
//! Run with `cargo test --release -p webslm-models --test golden -- --nocapture`
//! to see the per-model report.

use std::collections::HashSet;
use std::path::PathBuf;
use std::rc::Rc;

use pollster::block_on;
use serde::Deserialize;
use webslm_core::sampling::argmax;
use webslm_core::{ChatMessage, LocalDirSource, WeightFormat};
use webslm_cpu::CpuBackend;
use webslm_models::{ForwardOptions, LanguageModel, LoadOptions, Logits};

const ATOL: f32 = 1e-3;
const RTOL: f32 = 1e-4;
/// Hidden states: difference relative to the largest magnitude of the
/// reference vector (residual streams have outlier dimensions far larger
/// than the rest, so a per-element relative bound would be meaningless).
const HIDDEN_RTOL: f32 = 1e-4;

#[derive(Deserialize)]
struct Golden {
    repo: String,
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    messages: Option<Vec<ChatMessage>>,
    #[serde(default)]
    template_kwargs: serde_json::Map<String, serde_json::Value>,
    add_special_tokens: bool,
    prompt: String,
    input_ids: Vec<u32>,
    top_logits: Vec<(u32, f32)>,
    greedy_ids: Vec<u32>,
    greedy_margins: Vec<f32>,
    /// Argmax of the logits at every prompt position.
    position_argmax: Vec<u32>,
    /// Hidden-state summaries (first case only).
    #[serde(default)]
    hidden_states: Vec<HiddenSummary>,
}

/// `output_hidden_states[index]` at the last position, and its L2 norm at
/// every position.
#[derive(Deserialize)]
struct HiddenSummary {
    index: usize,
    last_position: Vec<f32>,
    position_norms: Vec<f32>,
}

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// Per-case comparison results.
struct CaseReport {
    name: String,
    max_logit_diff: f32,
    logits_within_tolerance: bool,
    top20_ids_equal: bool,
    argmax_in_top5: bool,
    greedy_matching_prefix: usize,
    first_mismatch_margin: Option<f32>,
    /// Prompt positions whose argmax matches the reference.
    position_argmax_matches: usize,
    positions: usize,
    /// Largest difference on hidden-state values, relative to the largest
    /// magnitude of the reference vector, and on per-position norms
    /// (relative). `None` when the case has no hidden states.
    hidden_rel_diff: Option<(f32, f32)>,
}

/// Loads `model` with `format` and compares it with its golden file.
/// Returns `None` when the checkpoint is not downloaded.
fn compare(model: &str, format: WeightFormat) -> Option<Vec<CaseReport>> {
    let golden_path = root().join("fixtures/golden").join(format!("{model}.json"));
    let golden: Golden = serde_json::from_slice(&std::fs::read(&golden_path).expect("golden file"))
        .expect("golden JSON");
    let dir = root()
        .join("fixtures/cache")
        .join(golden.repo.replace('/', "__"));
    if !dir.join("config.json").exists() {
        eprintln!(
            "SKIPPED {model} ({format}): checkpoint not found in {}; run `cargo xtask fixtures --models {model}`",
            dir.display()
        );
        return None;
    }

    let options = LoadOptions {
        weight_format: format,
        context_length: Some(256),
        ..LoadOptions::default()
    };
    let lm = Rc::new(
        block_on(LanguageModel::load(
            LocalDirSource::new(&dir),
            CpuBackend,
            &options,
        ))
        .expect("load model"),
    );

    let mut reports = Vec::new();
    for case in &golden.cases {
        // Prompt rendering and tokenization are format-independent: check
        // them exactly every time.
        if let Some(messages) = &case.messages {
            let prompt = lm
                .render_chat(messages, &case.template_kwargs)
                .expect("render");
            assert_eq!(
                prompt, case.prompt,
                "{model}/{}: rendered prompt",
                case.name
            );
        }
        let ids = lm
            .tokenizer
            .encode(&case.prompt, case.add_special_tokens)
            .expect("encode");
        assert_eq!(ids, case.input_ids, "{model}/{}: token ids", case.name);

        // Prefill with the logits of every position and the hidden states.
        let mut state = lm.model.new_state().expect("state");
        let options = ForwardOptions {
            logits: Logits::All,
            hidden_states: case.hidden_states.iter().map(|h| h.index).collect(),
        };
        let prefill =
            block_on(lm.model.forward_with(&mut state, &ids, 0, &options)).expect("prefill");
        let all_logits = prefill.logits.expect("logits");
        let vocab = lm.model.vocab_size();
        let position_argmax_matches = all_logits
            .chunks_exact(vocab)
            .zip(&case.position_argmax)
            .filter(|(row, expected)| argmax(row) == **expected)
            .count();
        let hidden_rel_diff = (!case.hidden_states.is_empty()).then(|| {
            let hidden = lm.model.hidden_size();
            let mut values = 0f32;
            let mut norms = 0f32;
            for (summary, (index, ours)) in case.hidden_states.iter().zip(&prefill.hidden_states) {
                assert_eq!(summary.index, *index);
                let last = &ours[ours.len() - hidden..];
                let scale = summary
                    .last_position
                    .iter()
                    .fold(0f32, |m, v| m.max(v.abs()));
                for (a, b) in last.iter().zip(&summary.last_position) {
                    values = values.max((a - b).abs() / scale);
                }
                for (row, expected) in ours.chunks_exact(hidden).zip(&summary.position_norms) {
                    let norm = row.iter().map(|v| v * v).sum::<f32>().sqrt();
                    norms = norms.max((norm - expected).abs() / expected);
                }
            }
            (values, norms)
        });
        let mut logits = all_logits[all_logits.len() - vocab..].to_vec();

        let mut max_logit_diff = 0f32;
        let mut logits_within_tolerance = true;
        for &(id, expected) in &case.top_logits {
            let diff = (logits[id as usize] - expected).abs();
            max_logit_diff = max_logit_diff.max(diff);
            logits_within_tolerance &= diff <= ATOL.max(RTOL * expected.abs());
        }
        let mut order: Vec<u32> = (0..logits.len() as u32).collect();
        order.sort_by(|&a, &b| logits[b as usize].total_cmp(&logits[a as usize]));
        let ours: Vec<u32> = order[..case.top_logits.len()].to_vec();
        let theirs: Vec<u32> = case.top_logits.iter().map(|&(id, _)| id).collect();
        let top20_ids_equal = top_ids_agree(&ours, &case.top_logits);
        let argmax_in_top5 = ours[..5].contains(&theirs[0]);

        let mut greedy = Vec::new();
        for step in 0..case.greedy_ids.len() {
            let token = argmax(&logits);
            greedy.push(token);
            if step + 1 < case.greedy_ids.len() {
                let pos = state.len();
                logits = block_on(lm.model.forward(&mut state, &[token], pos)).expect("decode");
            }
        }
        let greedy_matching_prefix = greedy
            .iter()
            .zip(&case.greedy_ids)
            .take_while(|(a, b)| a == b)
            .count();
        let first_mismatch_margin = case
            .greedy_margins
            .get(greedy_matching_prefix)
            .copied()
            .filter(|_| greedy_matching_prefix < greedy.len());
        reports.push(CaseReport {
            name: case.name.clone(),
            max_logit_diff,
            logits_within_tolerance,
            top20_ids_equal,
            argmax_in_top5,
            greedy_matching_prefix,
            first_mismatch_margin,
            position_argmax_matches,
            positions: ids.len(),
            hidden_rel_diff,
        });
    }

    for r in &reports {
        eprintln!(
            "REPORT {model} {format} {:<10} max|Δlogit|={:.2e} top20_ids_equal={} argmax_in_top5={} position_argmax={}/{}{} greedy={}/32{}",
            r.name,
            r.max_logit_diff,
            r.top20_ids_equal,
            r.argmax_in_top5,
            r.position_argmax_matches,
            r.positions,
            r.hidden_rel_diff
                .map(|(v, n)| format!(" hidden rel|Δ|={v:.1e} norms rel|Δ|={n:.1e}"))
                .unwrap_or_default(),
            r.greedy_matching_prefix,
            r.first_mismatch_margin
                .map(|m| format!(" (reference top-2 margin at first mismatch: {m:.4})"))
                .unwrap_or_default()
        );
    }
    Some(reports)
}

/// The top ids agree when they are the same list, allowing neighbours whose
/// reference logits are within the tolerance of each other to swap places
/// (and the last place to be taken by such a near-tie).
fn top_ids_agree(ours: &[u32], reference: &[(u32, f32)]) -> bool {
    let tol = |v: f32| ATOL.max(RTOL * v.abs());
    let reference_ids: HashSet<u32> = reference.iter().map(|&(id, _)| id).collect();
    ours.iter()
        .zip(reference)
        .enumerate()
        .all(|(i, (&ours_id, &(ref_id, ref_logit)))| {
            if ours_id == ref_id {
                return true;
            }
            // A swap is acceptable only between near-equal reference logits.
            let near = |j: usize| {
                reference
                    .get(j)
                    .is_some_and(|&(_, l)| (l - ref_logit).abs() <= 2.0 * tol(ref_logit))
            };
            let ours_pos = reference.iter().position(|&(id, _)| id == ours_id);
            match ours_pos {
                Some(j) => near(j),
                // Only the last place may go to an id outside the reference list.
                None => i + 1 == reference.len() && !reference_ids.contains(&ours_id),
            }
        })
}

fn assert_f32(model: &str) {
    let Some(reports) = compare(model, WeightFormat::F32) else {
        return;
    };
    for r in reports {
        let name = &r.name;
        assert!(
            r.logits_within_tolerance,
            "{model}/{name}: top-20 logits differ by up to {} from the reference",
            r.max_logit_diff
        );
        assert!(r.top20_ids_equal, "{model}/{name}: top-20 ids differ");
        assert_eq!(
            r.position_argmax_matches, r.positions,
            "{model}/{name}: per-position argmax differs"
        );
        if let Some((values, norms)) = r.hidden_rel_diff {
            assert!(
                values <= HIDDEN_RTOL && norms <= HIDDEN_RTOL,
                "{model}/{name}: hidden states differ by {values:.2e} (values) / {norms:.2e} (norms)"
            );
        }
        assert_eq!(
            r.greedy_matching_prefix, 32,
            "{model}/{name}: greedy tokens diverge"
        );
    }
}

fn assert_q8(model: &str) {
    let Some(reports) = compare(model, WeightFormat::Q8_0) else {
        return;
    };
    for r in reports {
        let name = &r.name;
        assert!(
            r.argmax_in_top5,
            "{model}/{name}: reference argmax not in our top 5"
        );
        assert!(
            r.greedy_matching_prefix >= 16,
            "{model}/{name}: only {} greedy tokens match",
            r.greedy_matching_prefix
        );
    }
}

fn report_q4(model: &str) {
    // Q4_0 changes the model too much for token-exact agreement: report only.
    compare(model, WeightFormat::Q4_0);
}

#[test]
fn smollm2_f32() {
    assert_f32("smollm2");
}

#[test]
fn smollm2_q8() {
    assert_q8("smollm2");
}

#[test]
fn smollm2_q4() {
    report_q4("smollm2");
}

#[test]
fn qwen3_f32() {
    assert_f32("qwen3");
}

#[test]
fn qwen3_q8() {
    assert_q8("qwen3");
}

#[test]
fn qwen3_q4() {
    report_q4("qwen3");
}

#[test]
fn lfm2_f32() {
    assert_f32("lfm2");
}

#[test]
fn lfm2_q8() {
    assert_q8("lfm2");
}

#[test]
fn lfm2_q4() {
    report_q4("lfm2");
}
