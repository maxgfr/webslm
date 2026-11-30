//! Generation controls on real checkpoints, against the golden outputs of
//! `transformers` (`fixtures/golden/*.json`).
//!
//! The checkpoints live in `fixtures/cache/` (see `tests/golden.rs`); a test
//! whose checkpoint is missing is skipped with a message. F32 weights
//! reproduce the 32 reference greedy tokens exactly, so controls that must
//! not change the output (log-probabilities, prefill in pieces, forks) are
//! checked against them token for token.
//!
//! Run with `cargo test --release -p webslm-models --test controls`.

use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;

use pollster::block_on;
use serde::Deserialize;
use webslm_core::sampling::logsumexp;
use webslm_core::{
    ChatMessage, JsonGrammar, LocalDirSource, RenderOptions, SamplingParams, WeightFormat,
};
use webslm_cpu::CpuBackend;
use webslm_models::{
    ContextShift, FinishReason, ForwardOptions, GenerateOptions, LanguageModel, LoadOptions,
    Logits, LoopDetection, Session, Step, ThinkingBudget,
};

#[derive(Deserialize)]
struct Golden {
    repo: String,
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    input_ids: Vec<u32>,
    greedy_ids: Vec<u32>,
}

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

type Lm = Rc<LanguageModel<CpuBackend>>;

/// The model and golden cases of `fixtures/golden/<name>.json`, or `None`
/// (and a message) when the checkpoint is not downloaded.
fn load(name: &str, format: WeightFormat, context: usize) -> Option<(Lm, Vec<Case>)> {
    let golden: Golden = serde_json::from_slice(
        &std::fs::read(root().join("fixtures/golden").join(format!("{name}.json")))
            .expect("golden file"),
    )
    .expect("golden JSON");
    let dir = root()
        .join("fixtures/cache")
        .join(golden.repo.replace('/', "__"));
    if !dir.join("config.json").exists() {
        eprintln!("SKIPPED {name}: checkpoint not found in {}", dir.display());
        return None;
    }
    let options = LoadOptions {
        weight_format: format,
        context_length: Some(context),
        ..LoadOptions::default()
    };
    let lm = block_on(LanguageModel::load(
        LocalDirSource::new(&dir),
        CpuBackend,
        &options,
    ))
    .expect("load");
    Some((Rc::new(lm), golden.cases))
}

/// Greedy decoding past stop tokens, like the reference.
fn greedy(max_new_tokens: usize) -> GenerateOptions {
    GenerateOptions {
        max_new_tokens,
        ignore_stop_tokens: true,
        ..GenerateOptions::default()
    }
}

fn run(session: &mut Session<CpuBackend>, ids: &[u32], options: GenerateOptions) -> Vec<Step> {
    let mut generation = session.tokens(ids.to_vec(), options).expect("start");
    let mut steps = Vec::new();
    while let Some(step) = block_on(generation.next()).expect("step") {
        steps.push(step);
    }
    steps
}

fn ids(steps: &[Step]) -> Vec<u32> {
    steps.iter().map(|s| s.token).collect()
}

fn text(steps: &[Step]) -> String {
    steps.iter().map(|s| s.text.as_str()).collect()
}

#[test]
fn smollm2_logprobs_and_chunked_prefill_keep_the_greedy_tokens() {
    let Some((lm, cases)) = load("smollm2", WeightFormat::F32, 256) else {
        return;
    };
    for case in &cases {
        let mut session = Session::new(Rc::clone(&lm)).unwrap();
        let options = GenerateOptions {
            logprobs: Some(5),
            ..greedy(32)
        };
        let mut generation = session.tokens(case.input_ids.clone(), options).unwrap();
        // Prompt in pieces of 8 tokens.
        let mut done = 0;
        loop {
            let (now, total) = block_on(generation.prefill(8)).unwrap();
            assert_eq!(total, case.input_ids.len());
            if now == done {
                break;
            }
            done = now;
        }
        assert_eq!(done, case.input_ids.len() - 1);
        let mut steps = Vec::new();
        while let Some(step) = block_on(generation.next()).unwrap() {
            steps.push(step);
        }
        assert_eq!(ids(&steps), case.greedy_ids, "{}", case.name);
        for step in &steps {
            let top = &step.top_logprobs;
            assert_eq!(top.len(), 5);
            assert_eq!(top[0].token, step.token);
            assert!((step.logprob.unwrap() - top[0].logprob).abs() < 1e-6);
            assert!(step.logprob.unwrap() <= 0.0);
            assert!(top.windows(2).all(|w| w[0].logprob >= w[1].logprob));
        }
    }
}

#[test]
fn smollm2_stop_strings_and_stop_tokens() {
    let Some((lm, cases)) = load("smollm2", WeightFormat::F32, 256) else {
        return;
    };
    let case = &cases[0];
    let mut session = Session::new(Rc::clone(&lm)).unwrap();
    let full = text(&run(&mut session, &case.input_ids, greedy(32)));
    assert!(
        full.starts_with("The capital of France is Paris."),
        "{full:?}"
    );

    // "of Fr" spans three tokens (" of", " France" starts with " Fr").
    let stop = "of Fr".to_owned();
    let steps = run(
        &mut session,
        &case.input_ids,
        GenerateOptions {
            stop: vec![stop.clone()],
            ..greedy(32)
        },
    );
    assert_eq!(text(&steps), "The capital ");
    assert_eq!(steps.last().unwrap().finish, Some(FinishReason::StopString));
    // Nothing of the stop string was emitted along the way.
    let mut emitted = String::new();
    for step in &steps {
        emitted.push_str(&step.text);
        assert!("The capital ".starts_with(&emitted), "{emitted:?}");
    }

    // A stop token id: the period.
    let period = lm.tokenizer.token_to_id(".").unwrap();
    let steps = run(
        &mut session,
        &case.input_ids,
        GenerateOptions {
            stop_tokens: vec![period],
            ..greedy(32)
        },
    );
    assert_eq!(text(&steps), "The capital of France is Paris");
    assert_eq!(steps.last().unwrap().finish, Some(FinishReason::StopToken));
}

#[test]
fn smollm2_seeded_sampling_is_reproducible() {
    let Some((lm, cases)) = load("smollm2", WeightFormat::Q8_0, 256) else {
        return;
    };
    let sample = |seed: u64| {
        let options = GenerateOptions {
            sampling: SamplingParams {
                temperature: 0.9,
                top_k: 50,
                top_p: 0.95,
                min_p: 0.02,
                repetition_penalty: 1.1,
                presence_penalty: 0.3,
                frequency_penalty: 0.3,
                seed: Some(seed),
            },
            ..greedy(40)
        };
        let mut session = Session::new(Rc::clone(&lm)).unwrap();
        ids(&run(&mut session, &cases[0].input_ids, options))
    };
    let first = sample(1234);
    assert_eq!(first, sample(1234));
    assert_ne!(first, sample(4321));
}

#[test]
fn smollm2_loop_detection_cuts_a_repetition() {
    let Some((lm, cases)) = load("smollm2", WeightFormat::F32, 256) else {
        return;
    };
    // The reference answer to the multi-turn case is "Hat, cat, cat, ...".
    let case = cases.iter().find(|c| c.name == "multi_turn").unwrap();
    let mut session = Session::new(Rc::clone(&lm)).unwrap();
    let steps = run(
        &mut session,
        &case.input_ids,
        GenerateOptions {
            loop_detection: Some(LoopDetection::default()),
            ..greedy(200)
        },
    );
    assert_eq!(steps.last().unwrap().finish, Some(FinishReason::Loop));
    assert!(steps.len() < 64, "{} tokens", steps.len());
    assert_eq!(ids(&steps)[..32], case.greedy_ids[..]);
}

#[test]
fn smollm2_json_schema_output() {
    let Some((lm, _)) = load("smollm2", WeightFormat::Q8_0, 512) else {
        return;
    };
    let schema = serde_json::json!({
        "type": "object",
        "properties": {
            "city": {"type": "string"},
            "country": {"type": "string"},
            "population_millions": {"type": "number"},
            "capital": {"type": "boolean"}
        },
        "required": ["city", "country", "capital"]
    });
    let grammar = Arc::new(JsonGrammar::from_schema(&schema).unwrap());
    let mut session = Session::new(Rc::clone(&lm)).unwrap();
    let messages = [ChatMessage::user(
        "Describe Paris as a JSON object with the keys city, country, population_millions and capital.",
    )];
    let options = GenerateOptions {
        json: Some(Arc::clone(&grammar)),
        max_new_tokens: 120,
        ..GenerateOptions::default()
    };
    let out = block_on(session.generate(&messages, options, |_| {})).unwrap();
    assert_eq!(out.finish, Some(FinishReason::Complete), "{:?}", out.text);
    let value: serde_json::Value = serde_json::from_str(&out.text).unwrap();
    assert!(value["city"].is_string());
    assert!(value["country"].is_string());
    assert!(value["capital"].is_boolean());

    // Plain JSON object mode.
    let options = GenerateOptions {
        json: Some(Arc::new(JsonGrammar::any_object())),
        max_new_tokens: 120,
        ..GenerateOptions::default()
    };
    let out = block_on(session.generate(&messages, options, |_| {})).unwrap();
    if out.finish == Some(FinishReason::Complete) {
        assert!(
            serde_json::from_str::<serde_json::Value>(&out.text)
                .unwrap()
                .is_object()
        );
    } else {
        assert_eq!(out.finish, Some(FinishReason::MaxTokens), "{:?}", out.text);
        assert!(out.text.trim_start().starts_with('{'));
    }
}

#[test]
fn smollm2_continuations_reuse_one_prefix() {
    let Some((lm, cases)) = load("smollm2", WeightFormat::F32, 256) else {
        return;
    };
    let case = &cases[0];
    let prefix = &case.input_ids;
    let continuations = vec![
        case.greedy_ids[..8].to_vec(),
        lm.tokenizer
            .encode("The capital of France is Lyon.", false)
            .unwrap(),
        lm.tokenizer.encode("Paris.", false).unwrap(),
    ];
    let mut session = Session::new(Rc::clone(&lm)).unwrap();
    let scores = block_on(session.score_continuations(prefix, &continuations)).unwrap();
    let extra: usize = continuations.iter().map(|c| c.len() - 1).sum();
    assert_eq!(session.state().computed(), prefix.len() + extra);
    // Greedy tokens are the most likely ones: each log-probability is the
    // best of its row, and the reference answer beats the wrong one.
    let total = |s: &[f32]| s.iter().sum::<f32>();
    assert!(total(&scores[0]) > total(&scores[1]));
    let mut fresh = Session::new(Rc::clone(&lm)).unwrap();
    let mut sequence = prefix.clone();
    sequence.extend(&case.greedy_ids[..7]);
    let all = block_on(fresh.score(
        &sequence,
        &ForwardOptions {
            logits: Logits::All,
            hidden_states: Vec::new(),
        },
    ))
    .unwrap()
    .logits
    .unwrap();
    let vocab = lm.model.vocab_size();
    for (i, &token) in case.greedy_ids[..8].iter().enumerate() {
        let row = &all[(prefix.len() - 1 + i) * vocab..][..vocab];
        let expected = row[token as usize] - logsumexp(row);
        assert!((scores[0][i] - expected).abs() < 1e-3, "{i}");
    }

    // A fork of the prefix generates the reference answer, without
    // recomputing the prefix.
    let mut fork = session.fork().unwrap();
    let computed = fork.state().computed();
    let steps = run(&mut fork, prefix, greedy(16));
    assert_eq!(ids(&steps), case.greedy_ids[..16]);
    assert_eq!(fork.state().computed() - computed, 1 + 15);
}

#[test]
fn smollm2_context_shift_keeps_the_system_prompt() {
    let Some((lm, _)) = load("smollm2", WeightFormat::Q8_0, 96) else {
        return;
    };
    let messages = [
        ChatMessage::system("You are a storyteller."),
        ChatMessage::user("Tell me a very long story about a dragon."),
    ];
    let mut session = Session::new(Rc::clone(&lm)).unwrap();
    let options = GenerateOptions {
        max_new_tokens: 150,
        ignore_stop_tokens: true,
        context_shift: Some(ContextShift::default()),
        ..GenerateOptions::default()
    };
    // The tokens of the system message alone.
    let system = lm
        .chat_template
        .as_ref()
        .unwrap()
        .render(
            &messages[..1],
            &RenderOptions {
                add_generation_prompt: false,
                kwargs: Default::default(),
                now_unix_secs: None,
            },
        )
        .unwrap();
    let system = lm.tokenizer.encode(&system, false).unwrap();
    assert!(system.len() > 5);
    let mut generation = session.chat(&messages, options).unwrap();
    let mut count = 0;
    while block_on(generation.next()).unwrap().is_some() {
        count += 1;
    }
    assert_eq!(count, 150);
    assert_eq!(generation.finish_reason(), Some(FinishReason::MaxTokens));
    assert!(generation.stats().dropped_tokens > 0);
    drop(generation);
    // The system message is still at the start of the context.
    assert_eq!(session.state().tokens()[..system.len()], system[..]);
    assert!(session.len() <= 96);
}

#[test]
fn qwen3_thinking_budget_closes_the_reasoning() {
    let Some((lm, cases)) = load("qwen3", WeightFormat::Q8_0, 512) else {
        return;
    };
    let case = cases.iter().find(|c| c.name == "chat").unwrap();
    // Unbounded, the reference keeps reasoning for well over 24 tokens.
    assert_eq!(
        case.greedy_ids[0],
        lm.tokenizer.token_to_id("<think>").unwrap()
    );
    let mut session = Session::new(Rc::clone(&lm)).unwrap();
    let steps = run(
        &mut session,
        &case.input_ids,
        GenerateOptions {
            thinking_budget: Some(ThinkingBudget::new(24)),
            max_new_tokens: 64,
            ..GenerateOptions::default()
        },
    );
    let out = text(&steps);
    let close = out.find("</think>").expect("closed reasoning");
    let forced: Vec<&Step> = steps.iter().filter(|s| s.forced).collect();
    assert!(!forced.is_empty(), "{out:?}");
    // The block opened at the first token, ran 24 tokens, then was closed.
    let first_forced = steps.iter().position(|s| s.forced).unwrap();
    assert_eq!(first_forced, 1 + 24);
    let answer = out[close + "</think>".len()..].trim();
    assert!(!answer.is_empty(), "{out:?}");

    // JSON after the reasoning block.
    let options = GenerateOptions {
        thinking_budget: Some(ThinkingBudget::new(16)),
        json: Some(Arc::new(
            JsonGrammar::from_schema(&serde_json::json!({
                "properties": {"capital": {"type": "string"}},
                "required": ["capital"]
            }))
            .unwrap(),
        )),
        max_new_tokens: 80,
        ..GenerateOptions::default()
    };
    let steps = run(&mut session, &case.input_ids, options);
    let out = text(&steps);
    let close = out.find("</think>").expect("closed reasoning") + "</think>".len();
    let value: serde_json::Value = serde_json::from_str(out[close..].trim()).unwrap();
    assert!(value["capital"].is_string(), "{out:?}");
    assert_eq!(steps.last().unwrap().finish, Some(FinishReason::Complete));
}

/// On WebGPU, controls that need every logit (log-probabilities, JSON) read
/// them back; the others use the backend's top-k. Both paths agree.
#[cfg(not(target_arch = "wasm32"))]
#[test]
fn smollm2_controls_on_the_gpu() {
    let Some((cpu, cases)) = load("smollm2", WeightFormat::F32, 256) else {
        return;
    };
    let gpu = match block_on(webslm_gpu::GpuBackend::new()) {
        Ok(gpu) => gpu,
        Err(e) => {
            eprintln!("SKIPPED: no GPU ({e})");
            return;
        }
    };
    let dir = root()
        .join("fixtures/cache")
        .join("HuggingFaceTB/SmolLM2-135M-Instruct".replace('/', "__"));
    let options = LoadOptions {
        weight_format: WeightFormat::F32,
        context_length: Some(256),
        ..LoadOptions::default()
    };
    let lm = Rc::new(
        block_on(LanguageModel::load(
            LocalDirSource::new(&dir),
            gpu,
            &options,
        ))
        .expect("load"),
    );
    drop(cpu);
    let case = &cases[0];
    let run_gpu = |options: GenerateOptions| {
        let mut session = Session::new(Rc::clone(&lm)).unwrap();
        let mut generation = session.tokens(case.input_ids.clone(), options).unwrap();
        let mut steps = Vec::new();
        while let Some(step) = block_on(generation.next()).unwrap() {
            steps.push(step);
        }
        steps
    };
    let fast = ids(&run_gpu(greedy(16)));
    let with_logprobs = run_gpu(GenerateOptions {
        logprobs: Some(2),
        ..greedy(16)
    });
    assert_eq!(ids(&with_logprobs), fast);
    assert!(
        with_logprobs
            .iter()
            .all(|s| s.top_logprobs[0].token == s.token)
    );

    let json = run_gpu(GenerateOptions {
        json: Some(Arc::new(JsonGrammar::any_object())),
        max_new_tokens: 60,
        ..GenerateOptions::default()
    });
    let out = text(&json);
    assert!(out.trim_start().starts_with('{'), "{out:?}");
    if json.last().unwrap().finish == Some(FinishReason::Complete) {
        assert!(
            serde_json::from_str::<serde_json::Value>(&out)
                .unwrap()
                .is_object()
        );
    }
}

/// Forks, snapshots and continuation scoring on WebGPU (buffer copies of
/// the caches), for an attention model and a recurrent one, against the CPU.
#[cfg(not(target_arch = "wasm32"))]
#[test]
fn forks_and_continuations_on_the_gpu() {
    for name in ["smollm2", "lfm2"] {
        let Some((cpu, cases)) = load(name, WeightFormat::F32, 256) else {
            continue;
        };
        let gpu = match block_on(webslm_gpu::GpuBackend::new()) {
            Ok(gpu) => gpu,
            Err(e) => {
                eprintln!("SKIPPED: no GPU ({e})");
                return;
            }
        };
        let golden: serde_json::Value = serde_json::from_slice(
            &std::fs::read(root().join("fixtures/golden").join(format!("{name}.json"))).unwrap(),
        )
        .unwrap();
        let dir = root()
            .join("fixtures/cache")
            .join(golden["repo"].as_str().unwrap().replace('/', "__"));
        let options = LoadOptions {
            weight_format: WeightFormat::F32,
            context_length: Some(256),
            ..LoadOptions::default()
        };
        let lm = Rc::new(
            block_on(LanguageModel::load(
                LocalDirSource::new(&dir),
                gpu,
                &options,
            ))
            .expect("load"),
        );
        let case = &cases[0];
        let prefix = &case.input_ids;
        let continuations = vec![
            case.greedy_ids[..6].to_vec(),
            case.greedy_ids[2..5].to_vec(),
            vec![case.greedy_ids[0]],
        ];
        let mut on_cpu = Session::new(Rc::clone(&cpu)).unwrap();
        let expected = block_on(on_cpu.score_continuations(prefix, &continuations)).unwrap();
        let mut session = Session::new(Rc::clone(&lm)).unwrap();
        let got = block_on(session.score_continuations(prefix, &continuations)).unwrap();
        assert_eq!(session.state().computed(), prefix.len() + 5 + 2);
        for (g, e) in got.iter().flatten().zip(expected.iter().flatten()) {
            assert!((g - e).abs() < 1e-2, "{name}: {g} vs {e}");
        }

        // A fork and a restored snapshot continue like a fresh session.
        let decode = |session: &mut Session<webslm_gpu::GpuBackend>| {
            let mut generation = session.tokens(prefix.clone(), greedy(8)).unwrap();
            let mut tokens = Vec::new();
            while let Some(step) = block_on(generation.next()).unwrap() {
                tokens.push(step.token);
            }
            tokens
        };
        let snapshot = session.snapshot().unwrap();
        let mut fork = session.fork().unwrap();
        let reference = decode(&mut Session::new(Rc::clone(&lm)).unwrap());
        assert_eq!(decode(&mut fork), reference, "{name}");
        assert_eq!(decode(&mut session), reference, "{name}");
        session.restore(&snapshot).unwrap();
        assert_eq!(session.state().tokens(), &prefix[..]);
        assert_eq!(decode(&mut session), reference, "{name}");
    }
}
