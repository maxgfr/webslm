//! Golden tests against the reference `transformers` implementation.
//!
//! `fixtures/golden/<model>.json` holds, for three prompts (four for LFM3
//! and Qwen3.5, whose sliding windows and recurrent states also get a
//! prompt of about 600 tokens), the rendered chat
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
//! Every model runs on both backends: the CPU backend and, when a GPU
//! adapter exists, the WebGPU backend (`*_gpu` tests, skipped without a
//! GPU). Both are held to the same bars: the GPU also accumulates in f32,
//! in other orders (tiled and split-K reductions), with differences of the
//! same order as the CPU's. `cpu_gpu_agree` tests also compare the two
//! backends directly, position by position, on the same F32 weights (on
//! block-quantized weights the CPU quantizes activations and the GPU does
//! not, so only the golden bars apply there).
//!
//! LoRA goldens (`smollm2_lora`, `smollm2_lora_b`) hold the outputs of
//! `peft`'s `PeftModel` with a random adapter the fixture script saves under
//! `fixtures/cache/adapters/`; they run through the same tests with the
//! adapter applied at load (unmerged, the default), and
//! `lora_swap_and_remove` applies, swaps and removes adapters on a loaded
//! model, unmerged and merged (removal must give the base logits bit for
//! bit).
//!
//! `smollm2_q8_f32_activations*` cover `Activations::F32`: against the
//! goldens with the Q8_0 bars, and, on SmolLM2's matrices made `Q8_0`-exact
//! (quantized and dequantized as they load), Q8_0 with f32 activations
//! against f32 weights: the same logits bit for bit on the CPU.
//! `smollm2_lora_q8_f32_activations*` do the same with the LoRA adapters
//! (issue #44): unmerged, the identity holds with the adapter too.
//!
//! Run with `cargo test --release -p webslm-models --test golden -- --nocapture`
//! to see the per-model report.

use std::collections::HashSet;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;

use pollster::block_on;
use serde::Deserialize;
use webslm_core::quant::{BlockQ8_0, QK};
use webslm_core::sampling::argmax;
use webslm_core::{ChatMessage, LocalDirSource, LoraAdapter, TensorTransform, WeightFormat};
use webslm_cpu::CpuBackend;
#[cfg(not(target_arch = "wasm32"))]
use webslm_gpu::GpuBackend;
use webslm_models::{
    Activations, AdapterMode, AdapterOptions, ForwardOptions, LanguageModel, LoadOptions, Logits,
};
#[cfg(not(target_arch = "wasm32"))]
use webslm_models::{KvCacheOptions, KvDtype, KvEviction};
use webslm_ops::Backend;

const ATOL: f32 = 1e-3;
const RTOL: f32 = 1e-4;
/// Hidden states: difference relative to the largest magnitude of the
/// reference vector (residual streams have outlier dimensions far larger
/// than the rest, so a per-element relative bound would be meaningless).
const HIDDEN_RTOL: f32 = 1e-4;

#[derive(Deserialize)]
struct Golden {
    repo: String,
    /// The LoRA adapter the reference ran with (`peft`'s `PeftModel`).
    #[serde(default)]
    adapter: Option<GoldenAdapter>,
    cases: Vec<Case>,
}

/// A LoRA adapter under `fixtures/cache/`, made by the fixture script.
#[derive(Deserialize)]
struct GoldenAdapter {
    dir: String,
    scale: f32,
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

/// The backends a golden test can run on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
enum On {
    Cpu,
    Gpu,
}

fn golden(model: &str) -> Golden {
    let golden_path = root().join("fixtures/golden").join(format!("{model}.json"));
    serde_json::from_slice(&std::fs::read(&golden_path).expect("golden file")).expect("golden JSON")
}

/// The checkpoint directory of `model`, if downloaded (with its adapter,
/// for LoRA goldens).
fn checkpoint(model: &str, golden: &Golden) -> Option<PathBuf> {
    let dir = root()
        .join("fixtures/cache")
        .join(golden.repo.replace('/', "__"));
    if let Some(adapter) = &golden.adapter
        && !root()
            .join("fixtures/cache")
            .join(&adapter.dir)
            .join("adapter_model.safetensors")
            .exists()
    {
        eprintln!(
            "SKIPPED {model}: adapter {} not found; run `cargo xtask fixtures --download-only --models {model}`",
            adapter.dir
        );
        return None;
    }
    if dir.join("config.json").exists() {
        Some(dir)
    } else {
        eprintln!(
            "SKIPPED {model}: checkpoint not found in {}; run `cargo xtask fixtures --models {model}`",
            dir.display()
        );
        None
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn gpu_backend() -> Option<GpuBackend> {
    match block_on(GpuBackend::new()) {
        Ok(b) => Some(b),
        Err(e) => {
            eprintln!("SKIPPED: no GPU ({e})");
            None
        }
    }
}

/// The adapter of a LoRA golden, read from `fixtures/cache/`.
fn golden_adapter(golden: &Golden) -> Option<AdapterOptions> {
    golden.adapter.as_ref().map(|a| {
        let dir = root().join("fixtures/cache").join(&a.dir);
        let lora = block_on(LoraAdapter::load(LocalDirSource::new(dir))).expect("load adapter");
        AdapterOptions::new(lora).with_scale(a.scale)
    })
}

fn load<B: Backend>(
    dir: &PathBuf,
    backend: B,
    format: WeightFormat,
    adapter: Option<AdapterOptions>,
) -> Rc<LanguageModel<B>> {
    let options = LoadOptions {
        weight_format: format,
        // The long cases of LFM3 and Qwen3.5 hold up to about 1200 positions.
        context_length: Some(2048),
        adapter,
        ..LoadOptions::default()
    };
    Rc::new(
        block_on(LanguageModel::load(
            LocalDirSource::new(dir),
            backend,
            &options,
        ))
        .expect("load model"),
    )
}

/// Loads `model` with `format` on `on` and compares it with its golden
/// file. Returns `None` when the checkpoint is not downloaded, or when `on`
/// is the GPU and there is none.
fn compare(model: &str, format: WeightFormat, on: On) -> Option<Vec<CaseReport>> {
    // A wasm32 module addresses 4 GB: LFM3-1.7B and Qwen3.5-0.8B (with the
    // logits of a 1,100-token prompt) do not fit in f32.
    if cfg!(target_arch = "wasm32") && matches!(model, "lfm3" | "qwen35") {
        eprintln!("SKIPPED {model}: too large for a wasm32 address space");
        return None;
    }
    let golden = golden(model);
    let dir = checkpoint(model, &golden)?;
    Some(match on {
        On::Cpu => {
            let lm = load(&dir, CpuBackend, format, golden_adapter(&golden));
            compare_on(model, format, &golden, lm)
        }
        #[cfg(not(target_arch = "wasm32"))]
        On::Gpu => {
            let lm = load(&dir, gpu_backend()?, format, golden_adapter(&golden));
            compare_on(model, format, &golden, lm)
        }
        // The GPU backend is native-only in the wasm32 test builds.
        #[cfg(target_arch = "wasm32")]
        On::Gpu => return None,
    })
}

fn compare_on<B: Backend>(
    model: &str,
    format: WeightFormat,
    golden: &Golden,
    lm: Rc<LanguageModel<B>>,
) -> Vec<CaseReport> {
    let backend = lm.model.backend().name();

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
        let hidden_indices: Vec<usize> = case.hidden_states.iter().map(|h| h.index).collect();
        let (argmaxes, last_logits, prefill_hidden) =
            prefill(&lm, &mut state, &ids, &hidden_indices);
        let position_argmax_matches = argmaxes
            .iter()
            .zip(&case.position_argmax)
            .filter(|(ours, expected)| ours == expected)
            .count();
        let hidden_rel_diff = (!case.hidden_states.is_empty()).then(|| {
            let hidden = lm.model.hidden_size();
            let mut values = 0f32;
            let mut norms = 0f32;
            for (summary, (index, ours)) in case.hidden_states.iter().zip(&prefill_hidden) {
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
        let mut logits = last_logits;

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
            "REPORT {model} {format} {backend:<6} {:<10} max|Δlogit|={:.2e} top20_ids_equal={} argmax_in_top5={} position_argmax={}/{}{} greedy={}/32{}",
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
    reports
}

/// Positions per forward pass in golden prefills: long prompts run in
/// several passes (logits of every position for a 250k vocabulary would
/// not fit in one buffer), which also checks that states carry over
/// between passes.
const PREFILL_CHUNK: usize = 256;

/// Argmax of every position, last logits and hidden states of a prefill.
type Prefill = (Vec<u32>, Vec<f32>, Vec<(usize, Vec<f32>)>);

/// Prefills `ids` in passes of [`PREFILL_CHUNK`] positions. Returns the
/// argmax of every position's logits, the last position's logits and the
/// requested hidden states (only for prompts of a single pass).
fn prefill<B: Backend>(
    lm: &LanguageModel<B>,
    state: &mut webslm_models::State<B>,
    ids: &[u32],
    hidden_states: &[usize],
) -> Prefill {
    assert!(
        hidden_states.is_empty() || ids.len() <= PREFILL_CHUNK,
        "hidden states of a multi-pass prefill"
    );
    let vocab = lm.model.vocab_size();
    let options = ForwardOptions {
        logits: Logits::All,
        hidden_states: hidden_states.to_vec(),
    };
    let (mut argmaxes, mut last, mut hidden) = (Vec::new(), Vec::new(), Vec::new());
    for (i, chunk) in ids.chunks(PREFILL_CHUNK).enumerate() {
        let out = block_on(
            lm.model
                .forward_with(state, chunk, i * PREFILL_CHUNK, &options),
        )
        .expect("prefill");
        let logits = out.logits.expect("logits");
        argmaxes.extend(logits.chunks_exact(vocab).map(argmax));
        last = logits[logits.len() - vocab..].to_vec();
        hidden = out.hidden_states;
    }
    (argmaxes, last, hidden)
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

/// Weight format of the float32 checks: F32, except for LFM3-1.7B on the
/// GPU, where 7 GB of F32 weights do not fit next to everything else on a
/// 16 GB machine. Its checkpoint is bfloat16, which every kernel expands to
/// f32 exactly, so BF16 weights give the same f32 arithmetic with half the
/// memory.
fn f32_format(model: &str, on: On) -> WeightFormat {
    if model == "lfm3" && on == On::Gpu {
        WeightFormat::BF16
    } else {
        WeightFormat::F32
    }
}

fn assert_f32(model: &str, on: On) {
    if let Some(reports) = compare(model, f32_format(model, on), on) {
        check_f32(model, reports);
    }
}

/// The f32 bars: logits within tolerance, same top-20 ids, same argmax at
/// every position, close hidden states, 32 identical greedy tokens.
fn check_f32(model: &str, reports: Vec<CaseReport>) {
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

fn assert_q8(model: &str, on: On) {
    let Some(reports) = compare(model, WeightFormat::Q8_0, on) else {
        return;
    };
    check_q8(model, reports);
}

/// The Q8_0 bars: the reference argmax in our top 5, and greedy runs that
/// part from the reference only at near-ties.
fn check_q8(model: &str, reports: Vec<CaseReport>) {
    for r in reports {
        let name = &r.name;
        assert!(
            r.argmax_in_top5,
            "{model}/{name}: reference argmax not in our top 5"
        );
        // Q8_0 moves logits by up to a few tenths: a greedy run may part
        // from the reference early, but only where the reference itself
        // hesitates (Qwen3.5's plain case, at a 0.04 top-2 margin).
        assert!(
            r.greedy_matching_prefix >= 16 || r.first_mismatch_margin.is_some_and(|m| m < Q8_TIE),
            "{model}/{name}: only {} greedy tokens match",
            r.greedy_matching_prefix
        );
    }
}

/// Reference top-2 margin under which a Q8_0 greedy divergence is a tie.
const Q8_TIE: f32 = 0.1;

fn report_q4(model: &str, format: WeightFormat, on: On) {
    // 4-bit formats change the model too much for token-exact agreement:
    // report only (perplexity is measured by `examples/quant_study.rs`).
    compare(model, format, on);
}

/// CPU and GPU on the same F32 weights: logits of every prompt position
/// and the greedy continuation must agree. Both accumulate in f32 in
/// different orders (and the CPU may fuse multiply-adds), so logits differ
/// by about `1e-5` relative to the largest logit; the bound is `1e-4`, and
/// a position whose argmax differs must be a near-tie.
#[cfg(not(target_arch = "wasm32"))]
fn assert_backends_agree(model: &str) {
    let golden = golden(model);
    let Some(dir) = checkpoint(model, &golden) else {
        return;
    };
    let Some(gpu) = gpu_backend() else {
        return;
    };
    // One model in memory at a time.
    let cpu_runs = run_cases(
        &golden,
        &load(
            &dir,
            CpuBackend,
            f32_format(model, On::Gpu),
            golden_adapter(&golden),
        ),
    );
    let gpu_runs = run_cases(
        &golden,
        &load(
            &dir,
            gpu,
            f32_format(model, On::Gpu),
            golden_adapter(&golden),
        ),
    );
    for (case, ((cpu_logits, cpu_greedy), (gpu_logits, gpu_greedy))) in
        golden.cases.iter().zip(cpu_runs.iter().zip(&gpu_runs))
    {
        let positions = case.input_ids.len().min(PREFILL_CHUNK);
        let vocab = cpu_logits.len() / positions;
        let mut max_rel = 0f32;
        let mut argmax_mismatches = 0;
        for (c, g) in cpu_logits
            .chunks_exact(vocab)
            .zip(gpu_logits.chunks_exact(vocab))
        {
            let scale = c.iter().fold(0f32, |m, v| m.max(v.abs()));
            for (a, b) in c.iter().zip(g) {
                max_rel = max_rel.max((a - b).abs() / scale);
            }
            let (ca, ga) = (argmax(c), argmax(g));
            if ca != ga {
                let gap = (c[ca as usize] - c[ga as usize]).abs();
                assert!(
                    gap <= 1e-3 * scale,
                    "{model}/{}: argmax {ca} vs {ga} with a margin of {gap}",
                    case.name
                );
                argmax_mismatches += 1;
            }
        }
        let same_greedy = cpu_greedy
            .iter()
            .zip(gpu_greedy)
            .take_while(|(a, b)| a == b)
            .count();
        eprintln!(
            "REPORT {model} cpu-vs-gpu f32 {:<10} max|Δlogit|/max|logit|={max_rel:.1e} argmax mismatches={argmax_mismatches}/{} greedy agree={same_greedy}/{}",
            case.name,
            positions,
            cpu_greedy.len()
        );
        assert!(
            max_rel <= 1e-4,
            "{model}/{}: logits differ by {max_rel:.2e}",
            case.name
        );
        assert!(
            same_greedy == 32,
            "{model}/{}: CPU and GPU greedy agree on {same_greedy} tokens",
            case.name
        );
    }
}

/// Prefill logits of every position (of the last pass, for long prompts)
/// and 32 greedy tokens, per case.
#[cfg(not(target_arch = "wasm32"))]
fn run_cases<B: Backend>(golden: &Golden, lm: &LanguageModel<B>) -> Vec<(Vec<f32>, Vec<u32>)> {
    golden
        .cases
        .iter()
        .map(|case| {
            let mut state = lm.model.new_state().expect("state");
            let options = ForwardOptions {
                logits: Logits::All,
                hidden_states: Vec::new(),
            };
            let mut all = Vec::new();
            for (i, chunk) in case.input_ids.chunks(PREFILL_CHUNK).enumerate() {
                all =
                    block_on(
                        lm.model
                            .forward_with(&mut state, chunk, i * PREFILL_CHUNK, &options),
                    )
                    .expect("prefill")
                    .logits
                    .expect("logits");
            }
            let vocab = lm.model.vocab_size();
            let mut logits = all[all.len() - vocab..].to_vec();
            let mut greedy = Vec::new();
            for step in 0..32 {
                let token = argmax(&logits);
                greedy.push(token);
                if step + 1 < 32 {
                    let pos = state.len();
                    logits = block_on(lm.model.forward(&mut state, &[token], pos)).expect("decode");
                }
            }
            (all, greedy)
        })
        .collect()
}

macro_rules! golden_tests {
    ($($model:ident),*) => {
        $(
            mod $model {
                use super::*;

                #[test]
                fn f32() {
                    assert_f32(stringify!($model), On::Cpu);
                }

                #[test]
                fn q8() {
                    assert_q8(stringify!($model), On::Cpu);
                }

                #[test]
                fn q4() {
                    for format in [WeightFormat::Q4_0, WeightFormat::Q4_K, WeightFormat::Q4] {
                        report_q4(stringify!($model), format, On::Cpu);
                    }
                }

                #[test]
                #[cfg(not(target_arch = "wasm32"))]
                fn f32_gpu() {
                    assert_f32(stringify!($model), On::Gpu);
                }

                #[test]
                #[cfg(not(target_arch = "wasm32"))]
                fn q8_gpu() {
                    assert_q8(stringify!($model), On::Gpu);
                }

                #[test]
                #[cfg(not(target_arch = "wasm32"))]
                fn q4_gpu() {
                    for format in [WeightFormat::Q4_0, WeightFormat::Q4_K, WeightFormat::Q4] {
                        report_q4(stringify!($model), format, On::Gpu);
                    }
                }

                #[test]
                #[cfg(not(target_arch = "wasm32"))]
                fn cpu_gpu_agree() {
                    assert_backends_agree(stringify!($model));
                }
            }
        )*
    };
}

golden_tests!(
    smollm2,
    qwen3,
    lfm2,
    lfm3,
    qwen35,
    smollm2_lora,
    smollm2_lora_b
);

/// Logits of every prompt position of every case, as raw bits.
fn prompt_logit_bits<B: Backend>(golden: &Golden, lm: &LanguageModel<B>) -> Vec<u32> {
    let options = ForwardOptions {
        logits: Logits::All,
        hidden_states: Vec::new(),
    };
    let mut bits = Vec::new();
    for case in &golden.cases {
        let mut state = lm.model.new_state().expect("state");
        let out = block_on(
            lm.model
                .forward_with(&mut state, &case.input_ids, 0, &options),
        )
        .expect("prefill");
        bits.extend(out.logits.expect("logits").iter().map(|v| v.to_bits()));
    }
    bits
}

/// On a loaded base model: apply the first adapter (matches `PeftModel`),
/// swap to the second (matches its `PeftModel`), remove it (the base logits,
/// bit for bit). In f32 against the goldens, and the exact removal in Q8_0
/// and Q4 too.
fn assert_swap_and_remove<B: Backend>(on: On, backend: impl Fn() -> Option<B>) {
    let (golden_a, golden_b, base) = (
        golden("smollm2_lora"),
        golden("smollm2_lora_b"),
        golden("smollm2"),
    );
    let (Some(dir), Some(_)) = (
        checkpoint("smollm2_lora", &golden_a),
        checkpoint("smollm2_lora_b", &golden_b),
    ) else {
        return;
    };
    let adapter_a = Arc::clone(&golden_adapter(&golden_a).expect("adapter").adapter);
    let adapter_b = Arc::clone(&golden_adapter(&golden_b).expect("adapter").adapter);
    let source = || LocalDirSource::new(&dir);
    let modes = [AdapterMode::Unmerged, AdapterMode::Merged];
    for (mode, format) in modes
        .into_iter()
        .flat_map(|m| [WeightFormat::F32, WeightFormat::Q8_0, WeightFormat::Q4].map(|f| (m, f)))
    {
        let Some(b) = backend() else { return };
        let options = LoadOptions {
            weight_format: format,
            context_length: Some(2048),
            adapter_mode: mode,
            ..LoadOptions::default()
        };
        let lm = Rc::new(block_on(LanguageModel::load(source(), b, &options)).expect("load model"));
        let plain = prompt_logit_bits(&base, &lm);

        let report = block_on(lm.apply_adapter(source(), &adapter_a, 1.0)).expect("apply");
        assert_eq!(report.mode, mode);
        assert_eq!(
            report.modules.len(),
            50,
            "q, v, gate, up and down of ten layers"
        );
        if format == WeightFormat::F32 {
            check_f32(
                "smollm2_lora (applied)",
                compare_on("smollm2_lora", format, &golden_a, Rc::clone(&lm)),
            );
        }
        let report = block_on(lm.apply_adapter(source(), &adapter_b, 1.0)).expect("swap");
        assert_eq!(report.modules.len(), 90, "q, v and o of thirty layers");
        if format == WeightFormat::F32 {
            check_f32(
                "smollm2_lora_b (swapped)",
                compare_on("smollm2_lora_b", format, &golden_b, Rc::clone(&lm)),
            );
        }
        block_on(lm.remove_adapter(source())).expect("remove");
        assert!(lm.adapter().is_none());
        assert!(
            prompt_logit_bits(&base, &lm) == plain,
            "{on:?} {mode} {format}: logits after removal differ from the base"
        );
        eprintln!(
            "REPORT lora swap/remove {on:?} {mode} {format}: removal restores the base logits bit for bit"
        );
    }
}

#[test]
fn lora_swap_and_remove() {
    assert_swap_and_remove(On::Cpu, || Some(CpuBackend));
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn lora_swap_and_remove_gpu() {
    assert_swap_and_remove(On::Gpu, gpu_backend);
}

/// Quantizes and dequantizes every matrix in `Q8_0` blocks of 32 along its
/// rows as it loads: the f32 checkpoint of a `Q8_0` model.
struct Q8Exact;

impl TensorTransform for Q8Exact {
    fn applies_to(&self, _name: &str) -> bool {
        true
    }

    fn apply(
        &self,
        _name: &str,
        _rows: usize,
        cols: usize,
        values: &mut [f32],
    ) -> webslm_core::Result<()> {
        if cols.is_multiple_of(QK) {
            for block in values.as_chunks_mut::<QK>().0 {
                BlockQ8_0::quantize(block).dequantize(block);
            }
        }
        Ok(())
    }
}

/// Logits of every prompt position of SmolLM2's golden cases, its matrices
/// made `Q8_0`-exact, loaded in `format` with `activations`.
fn q8_exact_logits<B: Backend>(
    backend: B,
    dir: &PathBuf,
    golden: &Golden,
    format: WeightFormat,
    activations: Activations,
    deterministic: bool,
) -> Vec<f32> {
    let options = LoadOptions {
        weight_format: format,
        activations,
        deterministic,
        context_length: Some(2048),
        transform: Some(Rc::new(Q8Exact)),
        ..LoadOptions::default()
    };
    let lm = block_on(LanguageModel::load(
        LocalDirSource::new(dir),
        backend,
        &options,
    ))
    .expect("load model");
    prompt_logit_bits(golden, &lm)
        .into_iter()
        .map(f32::from_bits)
        .collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs()))
}

/// Issue #40: on weights that hold exact `Q8_0` values, `Q8_0` with f32
/// activations gives the logits of f32 weights bit for bit (the f32 kernels
/// on the same values, in the same order), where quantized activations
/// move them by about 1e-2. Natively and in wasm32, fast and deterministic.
fn assert_q8_f32_activations_match_f32(deterministic: bool) {
    let golden = golden("smollm2");
    let Some(dir) = checkpoint("smollm2", &golden) else {
        return;
    };
    // One model in memory at a time.
    let f32 = q8_exact_logits(
        CpuBackend,
        &dir,
        &golden,
        WeightFormat::F32,
        Activations::Quantized,
        deterministic,
    );
    let q8_f32 = q8_exact_logits(
        CpuBackend,
        &dir,
        &golden,
        WeightFormat::Q8_0,
        Activations::F32,
        deterministic,
    );
    let q8 = q8_exact_logits(
        CpuBackend,
        &dir,
        &golden,
        WeightFormat::Q8_0,
        Activations::Quantized,
        deterministic,
    );
    let (exact, quantized) = (max_abs_diff(&q8_f32, &f32), max_abs_diff(&q8, &f32));
    eprintln!(
        "REPORT smollm2 Q8_0-exact weights (deterministic={deterministic}, {} logits): \
         max |q8 f32-activations - f32| = {exact:e}, max |q8 quantized-activations - f32| = {quantized:e}",
        f32.len()
    );
    assert!(
        q8_f32
            .iter()
            .zip(&f32)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "Q8_0 with f32 activations differs from f32 weights by up to {exact}"
    );
    assert!(
        quantized > 1e-4,
        "quantized activations should move the logits"
    );
}

#[test]
fn smollm2_q8_f32_activations_match_f32() {
    assert_q8_f32_activations_match_f32(false);
}

#[test]
fn smollm2_q8_f32_activations_match_f32_deterministic() {
    assert_q8_f32_activations_match_f32(true);
}

/// WebGPU always multiplies dequantized weights by f32 activations: on
/// `Q8_0`-exact weights, `Q8_0` (either setting) stays within f32 rounding
/// of f32 weights (other kernels, so other summation orders, not the same
/// bits).
#[test]
#[cfg(not(target_arch = "wasm32"))]
fn smollm2_q8_f32_activations_match_f32_gpu() {
    let golden = golden("smollm2");
    let Some(dir) = checkpoint("smollm2", &golden) else {
        return;
    };
    let run = |format, activations| {
        Some(q8_exact_logits(
            gpu_backend()?,
            &dir,
            &golden,
            format,
            activations,
            false,
        ))
    };
    let Some(f32) = run(WeightFormat::F32, Activations::Quantized) else {
        return;
    };
    for activations in [Activations::F32, Activations::Quantized] {
        let q8 = run(WeightFormat::Q8_0, activations).expect("GPU");
        let diff = max_abs_diff(&q8, &f32);
        eprintln!(
            "REPORT smollm2 Q8_0-exact weights on WebGPU, {activations} activations: max |q8 - f32| = {diff:e}"
        );
        assert!(diff <= 1e-3, "{activations} activations: {diff}");
    }
}

/// `Q8_0` with f32 activations on the original weights, against the
/// `transformers` goldens: the Q8_0 bars.
#[test]
fn smollm2_q8_f32_activations() {
    let golden = golden("smollm2");
    let Some(dir) = checkpoint("smollm2", &golden) else {
        return;
    };
    let options = LoadOptions {
        weight_format: WeightFormat::Q8_0,
        activations: Activations::F32,
        context_length: Some(2048),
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
    check_q8(
        "smollm2 (f32 activations)",
        compare_on("smollm2", WeightFormat::Q8_0, &golden, lm),
    );
}

/// [`Q8Exact`], then, with an adapter, its delta merged into the
/// `Q8_0`-exact values in f32: the weights a merged adapter gives on a
/// `Q8_0`-exact checkpoint, before they are converted to the load format.
struct Q8ExactMerged(Arc<LoraAdapter>, f32);

impl TensorTransform for Q8ExactMerged {
    fn applies_to(&self, _name: &str) -> bool {
        true
    }

    fn apply(
        &self,
        name: &str,
        rows: usize,
        cols: usize,
        values: &mut [f32],
    ) -> webslm_core::Result<()> {
        Q8Exact.apply(name, rows, cols, values)?;
        let module = name.strip_suffix(".weight").and_then(|m| self.0.module(m));
        if let Some(module) = module {
            module.merge_into(values, self.1);
        }
        Ok(())
    }
}

/// Logits of every prompt position of SmolLM2's golden cases, its matrices
/// made `Q8_0`-exact, with the adapter `lora` applied in `mode` (for
/// [`AdapterMode::Merged`], merged into the `Q8_0`-exact values in f32,
/// then converted to `format`), loaded in `format` with `activations`.
fn q8_exact_lora_logits<B: Backend>(
    backend: B,
    dir: &PathBuf,
    golden: &Golden,
    lora: &AdapterOptions,
    (format, activations, mode): (WeightFormat, Activations, AdapterMode),
    deterministic: bool,
) -> Vec<f32> {
    let (transform, adapter): (Rc<dyn TensorTransform>, _) = match mode {
        AdapterMode::Unmerged => (Rc::new(Q8Exact), Some(lora.clone())),
        AdapterMode::Merged => (
            Rc::new(Q8ExactMerged(Arc::clone(&lora.adapter), lora.scale)),
            None,
        ),
    };
    let options = LoadOptions {
        weight_format: format,
        activations,
        deterministic,
        context_length: Some(2048),
        transform: Some(transform),
        adapter,
        adapter_mode: mode,
        ..LoadOptions::default()
    };
    let lm = block_on(LanguageModel::load(
        LocalDirSource::new(dir),
        backend,
        &options,
    ))
    .expect("load model");
    prompt_logit_bits(golden, &lm)
        .into_iter()
        .map(f32::from_bits)
        .collect()
}

/// Issue #44: with a LoRA adapter, `Q8_0` with f32 activations on
/// `Q8_0`-exact weights gives the logits of f32 weights with the same
/// adapter bit for bit, as long as the adapter runs unmerged (both sides
/// then compute `W·x` with the same f32 kernels on the same values, then
/// the same f32 delta `s·B(A·x)`). The merged adapter, quantized again
/// with the weights, leaves the f32 reference; merged and unmerged f32
/// differ by f32 rounding only (`W + s·B·A` rounded once, against two
/// sums). With the fast kernels for the adapters of both LoRA goldens, with
/// the deterministic ones for the first.
fn assert_lora_q8_f32_activations_match_f32(deterministic: bool, names: &[&str]) {
    let base = golden("smollm2");
    for &name in names {
        let lora_golden = golden(name);
        let Some(dir) = checkpoint(name, &lora_golden) else {
            return;
        };
        let lora = golden_adapter(&lora_golden).expect("adapter");
        // One model in memory at a time.
        let run = |format, activations, mode| {
            q8_exact_lora_logits(
                CpuBackend,
                &dir,
                &base,
                &lora,
                (format, activations, mode),
                deterministic,
            )
        };
        let f32 = run(
            WeightFormat::F32,
            Activations::Quantized,
            AdapterMode::Unmerged,
        );
        let q8 = run(WeightFormat::Q8_0, Activations::F32, AdapterMode::Unmerged);
        let f32_merged = run(
            WeightFormat::F32,
            Activations::Quantized,
            AdapterMode::Merged,
        );
        let q8_merged = run(WeightFormat::Q8_0, Activations::F32, AdapterMode::Merged);
        let identical = q8.iter().zip(&f32).all(|(a, b)| a.to_bits() == b.to_bits());
        let (unmerged, rounding) = (max_abs_diff(&q8, &f32), max_abs_diff(&f32, &f32_merged));
        let (merged, against_merged) = (
            max_abs_diff(&q8_merged, &f32_merged),
            max_abs_diff(&q8, &f32_merged),
        );
        eprintln!(
            "REPORT {name} on Q8_0-exact weights (deterministic={deterministic}, {} logits): \
             unmerged max |q8 f32-activations - f32| = {unmerged:e} (bit-identical: {identical}); \
             merged max |q8 f32-activations - f32| = {merged:e}; \
             max |f32 unmerged - f32 merged| = {rounding:e}; \
             max |q8 unmerged - f32 merged| = {against_merged:e}",
            f32.len()
        );
        assert!(
            identical,
            "{name}: unmerged, Q8_0 with f32 activations differs from f32 by up to {unmerged}"
        );
        assert!(
            rounding < 1e-3,
            "{name}: merged and unmerged f32 differ by {rounding}"
        );
        assert!(
            merged > 100.0 * rounding,
            "{name}: merged Q8_0 should leave the f32 reference ({merged})"
        );
    }
}

#[test]
fn smollm2_lora_q8_f32_activations_match_f32() {
    assert_lora_q8_f32_activations_match_f32(false, &["smollm2_lora", "smollm2_lora_b"]);
}

#[test]
fn smollm2_lora_q8_f32_activations_match_f32_deterministic() {
    assert_lora_q8_f32_activations_match_f32(true, &["smollm2_lora"]);
}

/// The same on WebGPU, whose `Q8_0` and f32 kernels sum in other orders:
/// unmerged, `Q8_0` stays within f32 rounding of f32 with the adapter, as
/// without one; merged, it moves further.
#[test]
#[cfg(not(target_arch = "wasm32"))]
fn smollm2_lora_q8_f32_activations_match_f32_gpu() {
    let base = golden("smollm2");
    for name in ["smollm2_lora", "smollm2_lora_b"] {
        let lora_golden = golden(name);
        let Some(dir) = checkpoint(name, &lora_golden) else {
            return;
        };
        let lora = golden_adapter(&lora_golden).expect("adapter");
        let run = |format, mode| {
            Some(q8_exact_lora_logits(
                gpu_backend()?,
                &dir,
                &base,
                &lora,
                (format, Activations::F32, mode),
                false,
            ))
        };
        let Some(f32) = run(WeightFormat::F32, AdapterMode::Unmerged) else {
            return;
        };
        let q8 = run(WeightFormat::Q8_0, AdapterMode::Unmerged).expect("GPU");
        let f32_merged = run(WeightFormat::F32, AdapterMode::Merged).expect("GPU");
        let q8_merged = run(WeightFormat::Q8_0, AdapterMode::Merged).expect("GPU");
        let (unmerged, merged) = (
            max_abs_diff(&q8, &f32),
            max_abs_diff(&q8_merged, &f32_merged),
        );
        eprintln!(
            "REPORT {name} on Q8_0-exact weights on WebGPU: unmerged max |q8 - f32| = {unmerged:e}, \
             merged max |q8 - f32| = {merged:e}"
        );
        assert!(unmerged <= 1e-3, "{name}: {unmerged}");
        assert!(merged > 10.0 * unmerged, "{name}: merged {merged}");
    }
}

/// Loads SmolLM2-135M in f32 on `backend` with `kv_cache` and `kv_eviction`.
#[cfg(not(target_arch = "wasm32"))]
fn smollm2_with_kv<B: Backend>(
    backend: B,
    kv_cache: KvCacheOptions,
    kv_eviction: Option<KvEviction>,
) -> Option<(Golden, Rc<LanguageModel<B>>)> {
    let golden = golden("smollm2");
    let dir = checkpoint("smollm2", &golden)?;
    let options = LoadOptions {
        weight_format: WeightFormat::F32,
        context_length: Some(2048),
        kv_cache,
        kv_eviction,
        ..LoadOptions::default()
    };
    let lm = block_on(LanguageModel::load(
        LocalDirSource::new(dir),
        backend,
        &options,
    ))
    .expect("load model");
    Some((golden, Rc::new(lm)))
}

/// Int8 and int4 KV caches on SmolLM2-135M's golden cases (33 to 67
/// prompt tokens, 32 greedy tokens): with the default residual of 128
/// positions nothing is quantized and the greedy tokens are the golden
/// ones; with 32 and 0, every group of 32 positions behind the residual is
/// quantized and the logits move by the reported error, below `tolerance`
/// (`[residual 32, residual 0]`; native only, like [`run_cases`]).
///
/// Measured on SmolLM2-135M (CPU and Metal): int8 moves the logits by at
/// most 0.44 and keeps every greedy token; int4 by at most 4.9 with 32
/// residual positions (every greedy token kept) and 8.6 with none, where
/// the greedy tokens of two cases change after 3 and 6 tokens. Over the
/// full vocabulary the largest moves are in the tail of the
/// distribution; see `examples/kv_study.rs` for KL and top-1 agreement on
/// longer contexts.
#[cfg(not(target_arch = "wasm32"))]
fn assert_quantized_kv_cache<B: Backend>(
    backend: impl Fn() -> Option<B>,
    dtype: KvDtype,
    tolerance: [f32; 2],
) {
    let Some((golden, exact)) =
        backend().and_then(|b| smollm2_with_kv(b, KvCacheOptions::default(), None))
    else {
        return;
    };
    let expected = run_cases(&golden, &exact);
    drop(exact);
    for residual in [128, 32, 0] {
        let Some(b) = backend() else { return };
        let options = KvCacheOptions { dtype, residual };
        let (_, lm) = smollm2_with_kv(b, options, None).expect("checkpoint");
        let got = run_cases(&golden, &lm);
        let mut same_greedy = 0;
        let mut worst = 0f32;
        for ((case, (logits, greedy)), (expected_logits, expected_greedy)) in
            golden.cases.iter().zip(&got).zip(&expected)
        {
            let diff = max_abs_diff(logits, expected_logits);
            worst = worst.max(diff);
            let agree = greedy
                .iter()
                .zip(expected_greedy)
                .take_while(|(a, b)| a == b)
                .count();
            same_greedy += usize::from(greedy == expected_greedy);
            eprintln!(
                "{} {dtype} KV (residual {residual}) {}: prompt logits max |diff| {diff:.3e}, {agree}/32 greedy tokens before the first change",
                lm.model.backend().name(),
                case.name
            );
            if residual >= 128 {
                assert_eq!(greedy, &case.greedy_ids, "{}", case.name);
            }
        }
        eprintln!(
            "{} {dtype} KV (residual {residual}): {same_greedy}/{} cases with the f32-cache greedy tokens, prompt logits within {worst:.3e}",
            lm.model.backend().name(),
            golden.cases.len()
        );
        // Quantized keys and values move the logits a little, never far.
        if residual < 128 {
            let bound = tolerance[usize::from(residual == 0)];
            assert!(worst < bound, "{dtype} residual {residual}: {worst}");
        }
    }
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn smollm2_int8_kv_cache() {
    assert_quantized_kv_cache(|| Some(CpuBackend), KvDtype::Int8, [1.0, 1.0]);
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn smollm2_int8_kv_cache_gpu() {
    assert_quantized_kv_cache(gpu_backend, KvDtype::Int8, [1.0, 1.0]);
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn smollm2_int4_kv_cache() {
    assert_quantized_kv_cache(|| Some(CpuBackend), KvDtype::Int4, [6.0, 12.0]);
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn smollm2_int4_kv_cache_gpu() {
    assert_quantized_kv_cache(gpu_backend, KvDtype::Int4, [6.0, 12.0]);
}

/// KV eviction on SmolLM2-135M's golden cases: a budget above every
/// sequence (99 positions at most) changes nothing; smaller ones keep
/// generating, and the greedy tokens are reported against the full cache.
#[test]
#[cfg(not(target_arch = "wasm32"))]
fn smollm2_kv_eviction() {
    let Some((golden, full)) = smollm2_with_kv(CpuBackend, KvCacheOptions::default(), None) else {
        return;
    };
    let expected = run_cases(&golden, &full);
    drop(full);
    for budget in [128, 64, 32] {
        let (_, lm) = smollm2_with_kv(
            CpuBackend,
            KvCacheOptions::default(),
            Some(KvEviction::new(budget)),
        )
        .expect("checkpoint");
        let got = run_cases(&golden, &lm);
        for ((case, (_, greedy)), (_, expected_greedy)) in
            golden.cases.iter().zip(&got).zip(&expected)
        {
            let agree = greedy
                .iter()
                .zip(expected_greedy)
                .take_while(|(a, b)| a == b)
                .count();
            eprintln!(
                "KV budget {budget} {} ({} prompt tokens): {agree}/32 greedy tokens before the first change",
                case.name,
                case.input_ids.len()
            );
            assert_eq!(greedy.len(), 32);
            if budget >= case.input_ids.len() + 32 {
                assert_eq!(greedy, expected_greedy, "{}", case.name);
            }
        }
    }
}
