//! Speculative decoding ([`GenerateOptions::speculative`]) against plain
//! decoding on the golden checkpoints: the same tokens, and the same
//! session state afterwards.
//!
//! Every golden model (`fixtures/golden/<model>.json`, checkpoints in
//! `fixtures/cache/`; missing ones are skipped with a message) generates
//! from its golden prompts and from a prompt that asks to copy text (where
//! drafts are long and mostly right), with greedy decoding and with seeded
//! sampling (top-k candidates, and penalties that need every logit), on
//! the CPU backend and, when a GPU adapter exists, the WebGPU backend.
//! SmolLM2 also runs with int8 and int4 KV caches, KV eviction, a second turn in
//! the same session, and generations cut short while confirmed tokens are
//! queued. Qwen3.5 also drafts with its multi-token prediction head
//! ([`Speculative::Mtp`]).
//!
//! Run with `cargo test --release -p webslm-models --test speculative -- --nocapture`
//! to see the acceptance rates.

use std::path::PathBuf;
use std::rc::Rc;

use pollster::block_on;
use serde::Deserialize;
use webslm_core::{ChatMessage, LocalDirSource, SamplingParams};
use webslm_cpu::CpuBackend;
use webslm_models::{
    GenerateOptions, GenerationStats, KvCacheOptions, KvEviction, LanguageModel, LoadOptions,
    Session, Speculative,
};
use webslm_ops::Backend;

#[derive(Deserialize)]
struct Golden {
    repo: String,
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    input_ids: Vec<u32>,
}

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// The checkpoint directory and golden cases of `name`, or `None` (and a
/// message) when the checkpoint is not downloaded.
fn golden(name: &str) -> Option<(PathBuf, Vec<Case>)> {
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
    Some((dir, golden.cases))
}

fn load<B: Backend>(dir: &PathBuf, backend: B, options: LoadOptions) -> Rc<LanguageModel<B>> {
    let options = LoadOptions {
        context_length: Some(options.context_length.unwrap_or(1024)),
        ..options
    };
    Rc::new(
        block_on(LanguageModel::load(
            LocalDirSource::new(dir),
            backend,
            &options,
        ))
        .expect("load"),
    )
}

/// A completion that repeats its prompt: drafts are long and mostly right.
const REPEAT: &str = "fn fibonacci(n: u64) -> u64 {\n    let (mut a, mut b) = (0, 1);\n    for _ in 0..n {\n        \
let next = a + b;\n        a = b;\n        b = next;\n    }\n    a\n}\n\n\
fn fibonacci_u32(n: u32) -> u32 {\n    let (mut a, mut b) = (0, 1);\n";

/// A chat request to copy text.
const COPY: &str = "Copy this Rust function exactly, then explain it in one sentence.\n\n\
fn fibonacci(n: u64) -> u64 {\n    let (mut a, mut b) = (0, 1);\n    for _ in 0..n {\n        \
let next = a + b;\n        a = b;\n        b = next;\n    }\n    a\n}";

/// What a generation produced, and the session state it left.
#[derive(Debug, PartialEq)]
struct Run {
    tokens: Vec<u32>,
    text: String,
    state: Vec<u32>,
}

fn generate<B: Backend>(
    session: &mut Session<B>,
    prompt: &Prompt,
    options: GenerateOptions,
) -> (Run, GenerationStats) {
    let mut generation = match prompt {
        Prompt::Ids(ids) => session.tokens(ids.clone(), options),
        Prompt::Text(text) => session.complete(text, true, options),
        Prompt::Chat(messages) => session.chat(messages, options),
    }
    .expect("start");
    let (mut tokens, mut text) = (Vec::new(), String::new());
    while let Some(step) = block_on(generation.next()).expect("step") {
        tokens.push(step.token);
        text.push_str(&step.text);
    }
    let stats = generation.stats();
    drop(generation);
    let state = session.state().tokens().to_vec();
    (
        Run {
            tokens,
            text,
            state,
        },
        stats,
    )
}

#[derive(Clone)]
enum Prompt {
    Ids(Vec<u32>),
    Text(&'static str),
    Chat(Vec<ChatMessage>),
}

fn sampling(kind: &str) -> SamplingParams {
    match kind {
        "greedy" => SamplingParams::greedy(),
        // Top-k candidates selected by the backend.
        "top-k" => SamplingParams {
            temperature: 0.8,
            top_k: 20,
            seed: Some(11),
            ..SamplingParams::greedy()
        },
        // Penalties need every logit of every position.
        _ => SamplingParams {
            temperature: 0.7,
            top_p: 0.9,
            repetition_penalty: 1.1,
            seed: Some(5),
            ..SamplingParams::greedy()
        },
    }
}

/// Generates from every prompt with speculation off and on, and checks
/// that tokens, text and session state match. Returns drafted and
/// accepted counts.
fn check<B: Backend>(
    what: &str,
    lm: &Rc<LanguageModel<B>>,
    prompts: &[(String, Prompt)],
    kinds: &[&str],
    modes: &[Speculative],
    max_new_tokens: usize,
) -> (usize, usize) {
    let (mut drafted, mut accepted) = (0, 0);
    for (name, prompt) in prompts {
        for kind in kinds {
            let options = |speculative| GenerateOptions {
                max_new_tokens,
                sampling: sampling(kind),
                speculative,
                ..GenerateOptions::default()
            };
            let mut session = Session::new(Rc::clone(lm)).expect("session");
            let (plain, _) = generate(&mut session, prompt, options(Speculative::Off));
            for &mode in modes {
                let mut session = Session::new(Rc::clone(lm)).expect("session");
                let (run, stats) = generate(&mut session, prompt, options(mode));
                assert_eq!(
                    run, plain,
                    "{what}/{name}/{kind}/{mode}: speculative output differs"
                );
                eprintln!(
                    "REPORT {what:<28} {name:<10} {kind:<8} {mode:<4} {} tokens, {} passes, accepted {}/{}",
                    run.tokens.len(),
                    stats.speculative_passes,
                    stats.accepted_tokens,
                    stats.drafted_tokens
                );
                drafted += stats.drafted_tokens;
                accepted += stats.accepted_tokens;
            }
        }
    }
    (drafted, accepted)
}

fn prompts(cases: &[Case]) -> Vec<(String, Prompt)> {
    let mut prompts: Vec<(String, Prompt)> = cases
        .iter()
        .map(|c| (c.name.clone(), Prompt::Ids(c.input_ids.clone())))
        .collect();
    prompts.push((
        "copy".to_owned(),
        Prompt::Chat(vec![ChatMessage::user(COPY)]),
    ));
    prompts.push(("repeat".to_owned(), Prompt::Text(REPEAT)));
    prompts
}

const MODES: [Speculative; 3] = [
    Speculative::Draft(3),
    Speculative::Draft(8),
    Speculative::Auto,
];

/// Greedy and seeded sampling on every golden model, CPU backend.
fn model_on_cpu(name: &str) {
    let Some((dir, cases)) = golden(name) else {
        return;
    };
    let lm = load(&dir, CpuBackend, LoadOptions::default());
    let (drafted, accepted) = check(
        &format!("{name} cpu"),
        &lm,
        &prompts(&cases),
        &["greedy", "top-k", "penalty"],
        &MODES,
        48,
    );
    assert!(
        accepted > 0 && accepted <= drafted,
        "{name}: {accepted} of {drafted} drafted tokens accepted"
    );
}

#[test]
fn smollm2_cpu() {
    model_on_cpu("smollm2");
}

#[test]
fn qwen3_cpu() {
    model_on_cpu("qwen3");
}

#[test]
fn lfm2_cpu() {
    model_on_cpu("lfm2");
}

#[test]
fn lfm3_cpu() {
    model_on_cpu("lfm3");
}

#[test]
fn qwen35_cpu() {
    model_on_cpu("qwen35");
}

/// A completion repeating its prompt is mostly drafted.
#[test]
fn repetition_is_mostly_accepted() {
    let Some((dir, _)) = golden("smollm2") else {
        return;
    };
    let lm = load(&dir, CpuBackend, LoadOptions::default());
    let prompt = Prompt::Text(REPEAT);
    let mut session = Session::new(Rc::clone(&lm)).expect("session");
    let options = GenerateOptions {
        max_new_tokens: 64,
        speculative: Speculative::Draft(8),
        ..GenerateOptions::default()
    };
    let (run, stats) = generate(&mut session, &prompt, options);
    eprintln!(
        "REPORT repetition: {} tokens, {} passes, accepted {}/{}",
        run.tokens.len(),
        stats.speculative_passes,
        stats.accepted_tokens,
        stats.drafted_tokens
    );
    // At least two tokens per pass on average, most drafts confirmed.
    let passes = run.tokens.len() - stats.accepted_tokens;
    assert!(
        passes * 2 <= run.tokens.len() && stats.accepted_tokens * 2 >= stats.drafted_tokens,
        "{passes} passes for {} tokens, {stats:?}",
        run.tokens.len()
    );
}

/// int8 and int4 KV caches quantize at the same positions, KV eviction
/// evicts at the same positions, with and without speculation.
#[test]
fn smollm2_int8_cache_and_eviction() {
    let Some((dir, cases)) = golden("smollm2") else {
        return;
    };
    let prompts = prompts(&cases);
    let int8 = load(
        &dir,
        CpuBackend,
        LoadOptions {
            // A short residual: generations cross several quantization
            // points.
            kv_cache: KvCacheOptions {
                residual: 32,
                ..KvCacheOptions::int8()
            },
            ..LoadOptions::default()
        },
    );
    check("smollm2 cpu int8", &int8, &prompts, &["greedy"], &MODES, 96);
    drop(int8);
    let int4 = load(
        &dir,
        CpuBackend,
        LoadOptions {
            kv_cache: KvCacheOptions {
                residual: 32,
                ..KvCacheOptions::int4()
            },
            ..LoadOptions::default()
        },
    );
    check("smollm2 cpu int4", &int4, &prompts, &["greedy"], &MODES, 96);
    drop(int4);
    let evicting = load(
        &dir,
        CpuBackend,
        LoadOptions {
            // Smaller than the prompts: generation evicts as it goes.
            kv_eviction: Some(KvEviction::new(96)),
            ..LoadOptions::default()
        },
    );
    check(
        "smollm2 cpu eviction",
        &evicting,
        &prompts,
        &["greedy"],
        &MODES,
        96,
    );
}

/// A second turn reuses the cache left by a speculative first turn.
#[test]
fn smollm2_second_turn() {
    let Some((dir, _)) = golden("smollm2") else {
        return;
    };
    let lm = load(&dir, CpuBackend, LoadOptions::default());
    let turns = |mode| {
        let mut session = Session::new(Rc::clone(&lm)).expect("session");
        let options = GenerateOptions {
            max_new_tokens: 40,
            speculative: mode,
            ..GenerateOptions::default()
        };
        let mut messages = vec![ChatMessage::user(COPY)];
        let (first, _) = generate(
            &mut session,
            &Prompt::Chat(messages.clone()),
            options.clone(),
        );
        messages.push(ChatMessage::assistant(first.text.clone()));
        messages.push(ChatMessage::user("Now copy it again."));
        let (second, stats) = generate(&mut session, &Prompt::Chat(messages), options);
        assert!(stats.reused_tokens > 0);
        (first, second, stats.reused_tokens)
    };
    let plain = turns(Speculative::Off);
    for mode in MODES {
        assert_eq!(turns(mode), plain, "{mode}");
    }
}

/// Aborting, forcing tokens or ending while confirmed tokens are queued
/// leaves the session as plain decoding would.
#[test]
fn smollm2_queue_is_dropped() {
    let Some((dir, _)) = golden("smollm2") else {
        return;
    };
    let lm = load(&dir, CpuBackend, LoadOptions::default());
    let messages = vec![ChatMessage::user(COPY)];
    let options = |speculative| GenerateOptions {
        max_new_tokens: 60,
        speculative,
        ..GenerateOptions::default()
    };
    // Abort after `n` tokens, or force a token after `n` and go on.
    let cut = |mode, n: usize, force: bool| {
        let mut session = Session::new(Rc::clone(&lm)).expect("session");
        let mut generation = session.chat(&messages, options(mode)).expect("start");
        let mut tokens = Vec::new();
        while let Some(step) = block_on(generation.next()).expect("step") {
            tokens.push(step.token);
            if tokens.len() == n {
                if force {
                    generation.force_tokens(&[step.token]);
                } else {
                    generation.abort();
                    break;
                }
            }
        }
        drop(generation);
        (tokens, session.state().tokens().to_vec())
    };
    for n in [3, 10, 25] {
        for force in [false, true] {
            let plain = cut(Speculative::Off, n, force);
            assert_eq!(
                cut(Speculative::Draft(8), n, force),
                plain,
                "n = {n}, force = {force}"
            );
        }
    }
    // Stop strings end the generation inside a confirmed run.
    let stop = |mode| {
        let mut session = Session::new(Rc::clone(&lm)).expect("session");
        let options = GenerateOptions {
            stop: vec!["b = next".to_owned()],
            ..options(mode)
        };
        let (run, _) = generate(&mut session, &Prompt::Chat(messages.clone()), options);
        run
    };
    assert_eq!(stop(Speculative::Draft(8)), stop(Speculative::Off));
}

const MTP_MODES: [Speculative; 3] = [
    Speculative::MtpDraft(1),
    Speculative::MtpDraft(4),
    Speculative::Mtp,
];

/// Qwen3.5 with its multi-token prediction head loaded.
fn qwen35_mtp<B: Backend>(backend: B) -> Option<(Rc<LanguageModel<B>>, Vec<Case>)> {
    let (dir, cases) = golden("qwen35")?;
    let options = LoadOptions {
        mtp: true,
        ..LoadOptions::default()
    };
    Some((load(&dir, backend, options), cases))
}

#[test]
fn qwen35_mtp_cpu() {
    let Some((lm, cases)) = qwen35_mtp(CpuBackend) else {
        return;
    };
    assert!(lm.model.has_mtp());
    let (drafted, accepted) = check(
        "qwen35 mtp cpu",
        &lm,
        &prompts(&cases),
        &["greedy", "top-k", "penalty"],
        &MTP_MODES,
        48,
    );
    // The head drafts free-form text too: most greedy drafts hold.
    assert!(
        accepted * 2 > drafted && accepted <= drafted,
        "{accepted} of {drafted} drafted tokens accepted"
    );
}

#[test]
fn mtp_needs_the_head() {
    let Some((dir, _)) = golden("qwen35") else {
        return;
    };
    let lm = load(&dir, CpuBackend, LoadOptions::default());
    let mut session = Session::new(lm).expect("session");
    let options = GenerateOptions {
        speculative: Speculative::Mtp,
        ..GenerateOptions::default()
    };
    let error = session
        .complete("Hello", true, options)
        .err()
        .expect("no MTP head");
    assert!(
        error.to_string().contains("multi-token prediction"),
        "{error}"
    );
}

#[cfg(not(target_arch = "wasm32"))]
mod gpu {
    use super::*;
    use webslm_gpu::GpuBackend;

    fn gpu_backend() -> Option<GpuBackend> {
        match block_on(GpuBackend::new()) {
            Ok(b) => Some(b),
            Err(e) => {
                eprintln!("SKIPPED: no GPU ({e})");
                None
            }
        }
    }

    fn model_on_gpu(name: &str) {
        let Some((dir, cases)) = golden(name) else {
            return;
        };
        let Some(backend) = gpu_backend() else {
            return;
        };
        let lm = load(&dir, backend, LoadOptions::default());
        check(
            &format!("{name} gpu"),
            &lm,
            &prompts(&cases),
            &["greedy", "top-k"],
            &MODES,
            48,
        );
    }

    #[test]
    fn smollm2_gpu() {
        model_on_gpu("smollm2");
    }

    #[test]
    fn qwen3_gpu() {
        model_on_gpu("qwen3");
    }

    #[test]
    fn lfm2_gpu() {
        model_on_gpu("lfm2");
    }

    #[test]
    fn lfm3_gpu() {
        model_on_gpu("lfm3");
    }

    #[test]
    fn qwen35_gpu() {
        model_on_gpu("qwen35");
    }

    /// Int8 and int4 caches on the GPU: verification passes write their
    /// rows into the residual ring in one dispatch, and windows stop short
    /// of each quantization point.
    #[test]
    fn smollm2_quantized_caches_gpu() {
        let Some((dir, cases)) = golden("smollm2") else {
            return;
        };
        let prompts = prompts(&cases);
        for kv_cache in [KvCacheOptions::int8(), KvCacheOptions::int4()] {
            let Some(backend) = gpu_backend() else {
                return;
            };
            let kv_cache = KvCacheOptions {
                residual: 32,
                ..kv_cache
            };
            let lm = load(
                &dir,
                backend,
                LoadOptions {
                    kv_cache,
                    ..LoadOptions::default()
                },
            );
            check(
                &format!("smollm2 gpu {}", kv_cache.dtype),
                &lm,
                &prompts,
                &["greedy"],
                &MODES,
                96,
            );
        }
    }

    #[test]
    fn qwen35_mtp_gpu() {
        let Some(backend) = gpu_backend() else {
            return;
        };
        let Some((lm, cases)) = qwen35_mtp(backend) else {
            return;
        };
        check(
            "qwen35 mtp gpu",
            &lm,
            &prompts(&cases),
            &["greedy", "top-k"],
            &MTP_MODES,
            48,
        );
    }
}
