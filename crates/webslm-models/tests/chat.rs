//! Multi-turn chat against `transformers`, and the cache reuse between
//! turns.
//!
//! `fixtures/golden/chat_greedy.json` (written by
//! `scripts/fixtures/make_chat_fixtures.py --greedy`) holds one conversation
//! per model: a system prompt and three user turns ("My name is Ana and I
//! live in Lisbon.", then questions that need it), each answered by the
//! reference model in float32 with greedy decoding, its answer becoming the
//! history of the next turn. Here the same conversation runs in one
//! [`Session`], each turn re-sending the whole history as
//! [`Session::chat`] callers do: every prompt must tokenize to the
//! reference ids, every answer must be the reference's greedy tokens, and
//! the session must only prefill what is new. Checkpoints live in
//! `fixtures/cache/`; a model that is not downloaded is skipped.
//!
//! Run with `cargo test --release -p webslm-models --test chat -- --nocapture`
//! to see the per-turn report (prompt tokens, reused tokens, positions
//! computed).

use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Mutex;

use pollster::block_on;
use serde::Deserialize;
use serde_json::{Map, Value};
use webslm_core::{ChatMessage, LocalDirSource, SamplingParams, WeightFormat};
use webslm_cpu::CpuBackend;
use webslm_models::{GenerateOptions, LanguageModel, LoadOptions, Session};

#[derive(Deserialize)]
struct Fixture {
    models: Map<String, Value>,
}

#[derive(Deserialize)]
struct Conversation {
    dir: String,
    system: String,
    template_kwargs: Map<String, Value>,
    max_tokens: usize,
    turns: Vec<Turn>,
}

#[derive(Deserialize)]
struct Turn {
    user: String,
    prompt_ids: Vec<u32>,
    /// Greedy ids, ending with the stop token when the answer ended.
    generated_ids: Vec<u32>,
    /// Top-2 logit margin of the reference at each generated position.
    margins: Vec<f32>,
    answer: String,
}

/// A reference margin under which an f32 sum-order difference may flip the
/// greedy choice (the f32 golden logits agree within 1e-3).
const TIE_MARGIN: f32 = 2e-3;

/// Most tokens of a generation prompt (`<|im_start|>assistant\n` and an
/// empty `<think>` block).
const GENERATION_PROMPT: usize = 8;

/// One model in memory at a time, whatever the test thread count.
static LOADED: Mutex<()> = Mutex::new(());

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn conversation(model: &str) -> Conversation {
    let path = root().join("fixtures/golden/chat_greedy.json");
    let fixture: Fixture =
        serde_json::from_slice(&std::fs::read(path).expect("chat_greedy.json")).unwrap();
    serde_json::from_value(fixture.models[model].clone()).expect("conversation")
}

/// What one turn cost.
#[derive(Debug)]
struct TurnReport {
    prompt_tokens: usize,
    reused_tokens: usize,
    /// Prompt positions run through the network, recomputations included.
    prompt_computed: usize,
    generated: usize,
}

/// Runs the conversation of `model` in one session; `None` when the
/// checkpoint is missing.
fn run(model: &str, format: WeightFormat) -> Option<Vec<TurnReport>> {
    // A wasm32 module addresses 4 GB: Qwen3.5-0.8B in f32 (3 GB of text
    // weights) does not fit with its loading buffers, as in `golden.rs`;
    // the native build of this test covers it.
    if cfg!(target_arch = "wasm32") && model == "qwen35" {
        eprintln!("SKIPPED {model}: too large for a wasm32 address space");
        return None;
    }
    let conv = conversation(model);
    let dir = root().join("fixtures/cache").join(&conv.dir);
    if !dir.join("config.json").exists() {
        eprintln!("SKIPPED {model}: checkpoint not found in {}", dir.display());
        return None;
    }
    let _one_at_a_time = LOADED.lock().unwrap_or_else(|e| e.into_inner());
    let options = LoadOptions {
        weight_format: format,
        context_length: Some(1024),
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
    let mut session = Session::new(Rc::clone(&lm)).unwrap();
    let mut messages = vec![ChatMessage::system(&conv.system)];
    let mut reports = Vec::new();
    for (index, turn) in conv.turns.iter().enumerate() {
        messages.push(ChatMessage::user(&turn.user));
        let prompt = lm.render_chat(&messages, &conv.template_kwargs).unwrap();
        assert_eq!(
            lm.tokenizer.encode(&prompt, false).unwrap(),
            turn.prompt_ids,
            "{model} turn {index}: prompt ids"
        );
        let before = session.state().computed();
        let generate = GenerateOptions {
            max_new_tokens: conv.max_tokens,
            sampling: SamplingParams::greedy(),
            template_kwargs: conv.template_kwargs.clone(),
            ..GenerateOptions::default()
        };
        let mut generation = session.chat(&messages, generate).unwrap();
        let (mut ids, mut text) = (Vec::new(), String::new());
        while let Some(step) = block_on(generation.next()).unwrap() {
            ids.push(step.token);
            text.push_str(&step.text);
        }
        let stats = generation.stats();
        drop(generation);
        let computed = session.state().computed() - before;
        // Every generated token but the last is run to produce the next.
        let decoded = ids.len().saturating_sub(1);

        let matching = ids
            .iter()
            .zip(&turn.generated_ids)
            .take_while(|(a, b)| a == b)
            .count();
        if matching < turn.generated_ids.len() {
            let margin = turn.margins.get(matching).copied().unwrap_or(f32::INFINITY);
            assert!(
                margin < TIE_MARGIN,
                "{model} turn {index}: greedy tokens diverge at {matching} (reference margin {margin}): \
                 {ids:?} vs {:?}",
                turn.generated_ids
            );
            eprintln!("{model} turn {index}: near-tie at {matching} (margin {margin})");
        } else {
            assert_eq!(ids.len(), turn.generated_ids.len(), "{model} turn {index}");
            assert_eq!(
                text.trim_end(),
                turn.answer.trim_end(),
                "{model} turn {index}: text"
            );
        }
        reports.push(TurnReport {
            prompt_tokens: stats.prompt_tokens,
            reused_tokens: stats.reused_tokens,
            prompt_computed: computed - decoded,
            generated: ids.len(),
        });
        // The reference answer is the history, as a chat UI sends it back.
        messages.push(ChatMessage::assistant(&turn.answer));
    }
    for (index, r) in reports.iter().enumerate() {
        eprintln!(
            "{model} turn {index}: {} prompt tokens, {} reused, {} prompt positions computed, {} generated",
            r.prompt_tokens, r.reused_tokens, r.prompt_computed, r.generated
        );
    }
    Some(reports)
}

/// Greedy answers equal the reference's, and every turn after the first
/// computes only the part of the prompt that is not already in the cache
/// (the new turn and the few template tokens that differ), recurrent
/// models included.
fn assert_conversation(model: &str) {
    let Some(reports) = run(model, WeightFormat::F32) else {
        return;
    };
    for (index, r) in reports.iter().enumerate().skip(1) {
        assert!(
            r.reused_tokens > 0,
            "{model} turn {index}: nothing reused from the previous turn"
        );
        // Models that cannot rewind resume from the checkpoint where the
        // previous history ended: they also rerun the previous generation
        // prompt, which the history renders differently (a few tokens).
        let new = r.prompt_tokens - r.reused_tokens;
        assert!(
            r.prompt_computed >= new && r.prompt_computed <= new + GENERATION_PROMPT,
            "{model} turn {index}: {} prompt positions computed for {new} new ones",
            r.prompt_computed
        );
    }
}

#[test]
fn smollm2_conversation() {
    assert_conversation("smollm2");
}

#[test]
fn smollm2_360m_conversation() {
    assert_conversation("smollm2_360m");
}

#[test]
fn lfm2_conversation() {
    assert_conversation("lfm2");
}

#[test]
fn qwen3_conversation() {
    assert_conversation("qwen3");
}

#[test]
fn qwen35_conversation() {
    assert_conversation("qwen35");
}
