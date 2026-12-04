//! The persistent prefix KV cache on real checkpoints: a llama-like model
//! (SmolLM2-135M-Instruct) and a hybrid one (LFM2.5-350M: short
//! convolutions and attention), on the CPU in deterministic mode.
//!
//! A conversation with a long system prompt runs without a prefix cache,
//! then twice with one (cold: it stores the state at the end of the system
//! prompt and of the prompt; warm: it loads the longest stored unit), then
//! with another question after the same system prompt (which loads the
//! system prompt's unit). Every run must generate the same tokens with the
//! same log-probabilities, bit for bit. The time to first token of the
//! cold and warm runs is printed.
//!
//! Checkpoints live in `fixtures/cache/`; a model that is not downloaded
//! is skipped. Run with
//! `cargo test --release -p webslm-models --test prefix_cache -- --nocapture`.

use std::path::PathBuf;
use std::rc::Rc;
use std::time::Instant;

use pollster::block_on;
use webslm_core::{ChatMessage, LocalDirSource, SamplingParams, WeightFormat};
use webslm_cpu::CpuBackend;
use webslm_models::prefix_cache::{MemoryStore, PrefixCache, PrefixStore};
use webslm_models::{
    GenerateOptions, GenerationStats, KvCacheOptions, KvDtype, LanguageModel, LoadOptions, Session,
};

fn model_dir(name: &str) -> Option<PathBuf> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/cache")
        .join(name);
    if dir.join("model.safetensors").is_file() && dir.join("tokenizer.json").is_file() {
        Some(dir)
    } else {
        eprintln!("skipping {name}: not in fixtures/cache");
        None
    }
}

const SYSTEM: &str = "You are the support assistant of a small bakery in Lisbon. \
The bakery opens at seven in the morning and closes at seven in the evening, every day \
except Monday. It sells sourdough bread, rye bread, croissants, pastéis de nata, almond \
cakes and seasonal fruit tarts. Orders for birthday cakes must be placed three days in \
advance, and the bakery delivers within five kilometres for a fee of three euros. \
Customers can pay in cash or by card. Gluten-free bread is baked on Wednesdays and \
Saturdays only. Answer politely, in one or two short sentences, and never invent \
products or opening hours that are not listed here. ";

/// Greedy tokens with the bits of their log-probabilities, the stats and
/// the time to first token.
type Run = (Vec<(u32, u32)>, GenerationStats, f64);

fn chat(lm: &Rc<LanguageModel<CpuBackend>>, cache: Option<&PrefixCache>, question: &str) -> Run {
    let mut session = Session::new(Rc::clone(lm)).unwrap();
    session.set_prefix_cache(cache.cloned());
    let messages = [
        ChatMessage::system(SYSTEM.repeat(3)),
        ChatMessage::user(question),
    ];
    let options = GenerateOptions {
        max_new_tokens: 16,
        sampling: SamplingParams::greedy(),
        ignore_stop_tokens: true,
        logprobs: Some(0),
        ..GenerateOptions::default()
    };
    let start = Instant::now();
    let mut generation = session.chat(&messages, options).unwrap();
    let mut out = Vec::new();
    let mut ttft = 0.0;
    while let Some(step) = block_on(generation.next()).unwrap() {
        if out.is_empty() {
            ttft = start.elapsed().as_secs_f64() * 1e3;
        }
        out.push((step.token, step.logprob.unwrap().to_bits()));
    }
    (out, generation.stats(), ttft)
}

fn check(name: &str, kv_cache: KvCacheOptions) {
    let Some(dir) = model_dir(name) else {
        return;
    };
    let options = LoadOptions {
        weight_format: WeightFormat::Q8_0,
        deterministic: true,
        context_length: Some(2048),
        kv_cache,
        ..LoadOptions::default()
    };
    let lm = Rc::new(
        block_on(LanguageModel::load(
            LocalDirSource::new(&dir),
            CpuBackend,
            &options,
        ))
        .unwrap(),
    );
    let store = Rc::new(MemoryStore::new(4 << 30));
    let cache = PrefixCache::new(
        Rc::clone(&store) as Rc<dyn PrefixStore>,
        lm.prefix_fingerprint(&[name, "q8_0", "deterministic"]),
    );
    let question = "Can I order a birthday cake for tomorrow?";
    let f32_kv = kv_cache.dtype == KvDtype::F32;

    let (baseline, stats, cold_plain) = chat(&lm, None, question);
    let prompt = stats.prompt_tokens;
    let (cold, stats, cold_ms) = chat(&lm, Some(&cache), question);
    assert_eq!(stats.restored_tokens, 0);
    if f32_kv {
        assert_eq!(cold, baseline, "{name}: storing units changed the output");
    }
    assert!(cache.stats().stored >= 1, "{:?}", cache.stats());
    let (warm, stats, warm_ms) = chat(&lm, Some(&cache), question);
    assert_eq!(warm, cold, "{name}: a cache hit changed the output");
    assert_eq!(stats.restored_tokens, (prompt - 1) / 64 * 64);

    // Another question after the same system prompt loads its unit.
    let other = "Do you sell gluten-free bread on Sundays?";
    let (expected, _, _) = chat(&lm, None, other);
    let (got, stats, _) = chat(&lm, Some(&cache), other);
    assert!(stats.restored_tokens >= 256, "{stats:?}");
    if f32_kv {
        assert_eq!(
            got, expected,
            "{name}: a system prompt hit changed the output"
        );
    }
    let (again, _, _) = chat(&lm, Some(&cache), other);
    assert_eq!(again, got);

    let usage = store.stats();
    eprintln!(
        "{name} ({} KV): prompt {prompt} tokens; first token {cold_plain:.0} ms without the cache, {cold_ms:.0} ms cold (storing), {warm_ms:.0} ms warm ({} tokens loaded); {} entries, {:.1} MB",
        kv_cache.dtype,
        (prompt - 1) / 64 * 64,
        usage.entries,
        usage.bytes as f64 / 1e6
    );
}

#[test]
fn smollm2_prefix_cache_hits_are_bit_identical() {
    check(
        "HuggingFaceTB__SmolLM2-135M-Instruct",
        KvCacheOptions::default(),
    );
    check(
        "HuggingFaceTB__SmolLM2-135M-Instruct",
        KvCacheOptions::int8(),
    );
    check(
        "HuggingFaceTB__SmolLM2-135M-Instruct",
        KvCacheOptions::int4(),
    );
}

#[test]
fn lfm2_prefix_cache_hits_are_bit_identical() {
    check("LiquidAI__LFM2.5-350M", KvCacheOptions::default());
}
