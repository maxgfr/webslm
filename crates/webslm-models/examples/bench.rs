//! CPU throughput and reproducibility harness, run natively or as a
//! `wasm32-wasip1` module under Node (see `cargo xtask bench`).
//!
//! ```text
//! bench speed  <checkpoint dir> [--format f32|q8|q4] [--activations quantized|f32] [--adapter DIR] [--adapter-mode unmerged|merged] [--threads N] [--prefill N] [--decode N] [--runs N] [--kernels ISA] [--deterministic]
//! bench logits <checkpoint dir> <golden.json> [--format f32|q8|q4] [--activations quantized|f32] [--adapter DIR] [--adapter-mode unmerged|merged] [--steps N] [--kernels ISA] [--deterministic]
//! bench chat   <checkpoint dir> [--format f32|q8|q4] [--threads N] [--decode N] [--runs N] [--kernels ISA] [--prompt code|extract|free] [--speculative off|auto|N|mtp|mtp:N] [--mtp] [--prefix-cache DIR]
//! ```
//!
//! `speed` prefills `--prefill` tokens then decodes `--decode` tokens greedily, and prints one JSON
//! line with prefill and decode tokens per second (best of `--runs`).
//! `--adapter` applies a PEFT LoRA adapter at load, in `--adapter-mode`.
//!
//! `chat` answers one of the fixed prompts of `fixtures/bench/prompts.json`
//! (shared with the browser benchmark, `apps/demo/bench.html`) through a
//! chat session, greedily, `--decode` tokens past stop tokens, with
//! `--speculative` decoding, and prints one JSON line: the time to the
//! first token, prefill (the prompt over that time) and decode tokens per
//! second, drafted and accepted tokens (medians of `--runs` after a
//! warm-up). With `--prefix-cache DIR` it measures the persistent prefix
//! KV cache instead, in files under `DIR`, on the long system prompt of
//! the prompt file: each run clears `DIR`, answers once (cold: computes the
//! prompt and stores its blocks) and again from a new session (warm: loads
//! the longest stored prefix).
//!
//! `logits` runs every golden prompt, then `--steps` greedy decode steps, and
//! prints one JSON line per case with an FNV-1a hash of the logit bits (to
//! compare builds bit for bit) and the largest difference from the reference
//! top-20 logits.

use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::time::Instant;

use pollster::block_on;
use webslm_core::sampling::argmax;
use webslm_core::{
    ChatMessage, Checkpoint, LocalDirSource, LoraAdapter, ModelConfig, WeightFormat, WeightSource,
};
use webslm_cpu::{CpuBackend, CpuOptions, Isa};
use webslm_models::prefix_cache::StoreFuture;
use webslm_models::{
    Activations, AdapterMode, AdapterOptions, GenerateOptions, LanguageModel, LoadOptions,
    PrefixCache, PrefixStore, Session, Speculative, TextModel,
};

/// The fixed prompts of `chat`, shared with the browser benchmark.
const PROMPTS: &str = include_str!("../../../fixtures/bench/prompts.json");

/// Prompt token ids for throughput runs: arbitrary ids below every
/// supported vocabulary size (speed does not depend on which tokens run).
fn filler(len: usize) -> Vec<u32> {
    (0..len as u32).map(|i| 100 + (i * 7919) % 20_000).collect()
}

struct Args {
    command: String,
    dir: PathBuf,
    golden: Option<PathBuf>,
    format: WeightFormat,
    activations: Activations,
    adapter: Option<PathBuf>,
    adapter_mode: AdapterMode,
    threads: Option<usize>,
    prefill: usize,
    decode: usize,
    runs: usize,
    steps: usize,
    kernels: Option<Isa>,
    deterministic: bool,
    prompt: String,
    speculative: Speculative,
    mtp: bool,
    prefix_cache: Option<PathBuf>,
}

fn parse() -> Result<Args, String> {
    let mut it = std::env::args().skip(1);
    let command = it.next().ok_or("missing command (speed or logits)")?;
    let dir = PathBuf::from(it.next().ok_or("missing checkpoint directory")?);
    let mut args = Args {
        golden: None,
        format: WeightFormat::Q8_0,
        activations: Activations::Quantized,
        adapter: None,
        adapter_mode: AdapterMode::Unmerged,
        threads: None,
        prefill: 128,
        decode: 64,
        runs: 3,
        steps: 8,
        kernels: None,
        deterministic: false,
        prompt: "code".to_owned(),
        speculative: Speculative::Off,
        mtp: false,
        prefix_cache: None,
        command,
        dir,
    };
    if args.command == "logits" {
        args.golden = Some(PathBuf::from(it.next().ok_or("missing golden file")?));
    }
    while let Some(flag) = it.next() {
        let mut value = || it.next().ok_or(format!("{flag} needs a value"));
        let number = |v: String| v.parse::<usize>().map_err(|e| format!("{flag}: {e}"));
        match flag.as_str() {
            // `q8` is Q8_0 and `q4` the default 4-bit format (Q4_0_16).
            "--format" => args.format = value()?.parse().map_err(|e| format!("--format: {e}"))?,
            "--activations" => {
                args.activations = value()?
                    .parse()
                    .map_err(|e| format!("--activations: {e}"))?
            }
            "--adapter" => args.adapter = Some(PathBuf::from(value()?)),
            "--adapter-mode" => {
                args.adapter_mode = value()?
                    .parse()
                    .map_err(|e| format!("--adapter-mode: {e}"))?
            }
            "--threads" => args.threads = Some(number(value()?)?),
            "--prefill" => args.prefill = number(value()?)?,
            "--decode" => args.decode = number(value()?)?,
            "--runs" => args.runs = number(value()?)?.max(1),
            "--steps" => args.steps = number(value()?)?,
            "--kernels" => args.kernels = Some(value()?.parse()?),
            "--deterministic" => args.deterministic = true,
            "--prompt" => args.prompt = value()?,
            "--speculative" => {
                args.speculative = value()?
                    .parse()
                    .map_err(|e| format!("--speculative: {e}"))?
            }
            "--mtp" => args.mtp = true,
            "--prefix-cache" => args.prefix_cache = Some(PathBuf::from(value()?)),
            other => return Err(format!("unknown flag {other}")),
        }
    }
    Ok(args)
}

fn load(args: &Args, context: usize) -> TextModel<CpuBackend> {
    let source = LocalDirSource::new(&args.dir);
    let config = ModelConfig::from_slice(
        &block_on(source.read("config.json", None)).expect("read config.json"),
    )
    .expect("parse config.json");
    let checkpoint = block_on(Checkpoint::open(source)).expect("open checkpoint");
    let options = LoadOptions {
        weight_format: args.format,
        context_length: Some(context),
        deterministic: args.deterministic,
        activations: args.activations,
        adapter: args.adapter.as_ref().map(|dir| {
            AdapterOptions::new(
                block_on(LoraAdapter::load(LocalDirSource::new(dir))).expect("load adapter"),
            )
        }),
        adapter_mode: args.adapter_mode,
        ..LoadOptions::default()
    };
    let backend = CpuBackend::new(CpuOptions {
        isa: args.kernels,
        deterministic: false,
        ..CpuOptions::default()
    })
    .expect("kernel set");
    block_on(TextModel::load(&config, &checkpoint, backend, &options)).expect("load model")
}

fn model_name(dir: &Path) -> String {
    dir.file_name()
        .map(|n| n.to_string_lossy().replace("__", "/"))
        .unwrap_or_default()
}

fn speed(args: &Args) {
    let model = load(args, args.prefill + args.decode + 1);
    let prompt = filler(args.prefill);
    let mut best_prefill = 0f64;
    let mut best_decode = 0f64;
    for _ in 0..args.runs {
        let mut state = model.new_state().expect("state");
        let start = Instant::now();
        let mut logits = block_on(model.forward(&mut state, &prompt, 0)).expect("prefill");
        let prefill = start.elapsed().as_secs_f64();
        let start = Instant::now();
        for _ in 0..args.decode {
            let token = argmax(&logits);
            let pos = state.len();
            logits = block_on(model.forward(&mut state, &[token], pos)).expect("decode");
        }
        let decode = start.elapsed().as_secs_f64();
        best_prefill = best_prefill.max(args.prefill as f64 / prefill);
        best_decode = best_decode.max(args.decode as f64 / decode);
    }
    println!(
        "{{\"model\":\"{}\",\"format\":\"{}\",\"activations\":\"{}\",\"adapter\":{:?},\"adapter_mode\":\"{}\",\"threads\":{},\"kernels\":\"{}\",\"deterministic\":{},\"prefill_tokens\":{},\"prefill_tok_s\":{:.2},\"decode_tokens\":{},\"decode_tok_s\":{:.2}}}",
        model_name(&args.dir),
        args.format,
        args.activations,
        args.adapter
            .as_ref()
            .map(|dir| model_name(dir))
            .unwrap_or_default(),
        model.adapter_mode(),
        webslm_cpu::num_threads(),
        model.backend().isa(),
        model.backend().is_deterministic(),
        args.prefill,
        best_prefill,
        args.decode,
        best_decode,
    );
}

/// FNV-1a over the bits of `values`.
fn hash(values: &[f32], mut h: u64) -> u64 {
    for v in values {
        for byte in v.to_bits().to_le_bytes() {
            h ^= u64::from(byte);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

fn logits(args: &Args) {
    let golden: serde_json::Value = serde_json::from_slice(
        &std::fs::read(args.golden.as_ref().expect("golden path")).expect("read golden file"),
    )
    .expect("golden JSON");
    let model = load(args, 512);
    for case in golden["cases"].as_array().expect("cases") {
        let ids: Vec<u32> = case["input_ids"]
            .as_array()
            .expect("input_ids")
            .iter()
            .map(|v| v.as_u64().expect("id") as u32)
            .collect();
        let mut state = model.new_state().expect("state");
        let mut logits = block_on(model.forward(&mut state, &ids, 0)).expect("prefill");
        let max_diff = case["top_logits"]
            .as_array()
            .expect("top_logits")
            .iter()
            .map(|pair| {
                let id = pair[0].as_u64().expect("id") as usize;
                let expected = pair[1].as_f64().expect("logit") as f32;
                (logits[id] - expected).abs()
            })
            .fold(0f32, f32::max);
        let mut h = hash(&logits, 0xcbf2_9ce4_8422_2325);
        let prompt_hash = h;
        let mut greedy = Vec::new();
        for _ in 0..args.steps {
            let token = argmax(&logits);
            greedy.push(token);
            let pos = state.len();
            logits = block_on(model.forward(&mut state, &[token], pos)).expect("decode");
            h = hash(&logits, h);
        }
        println!(
            "{{\"case\":\"{}\",\"format\":\"{}\",\"kernels\":\"{}\",\"deterministic\":{},\"prompt_hash\":\"{prompt_hash:016x}\",\"hash\":\"{h:016x}\",\"max_abs_diff_top20\":{max_diff:.3e},\"greedy\":{greedy:?}}}",
            case["name"].as_str().unwrap_or("?"),
            args.format,
            model.backend().isa(),
            model.backend().is_deterministic(),
        );
    }
}

/// A [`PrefixStore`] in a directory: one file per entry, `<key>.kv`.
struct DirStore(PathBuf);

impl DirStore {
    fn path(&self, key: &str) -> PathBuf {
        self.0.join(format!("{key}.kv"))
    }
}

impl PrefixStore for DirStore {
    fn contains<'a>(&'a self, key: &'a str) -> StoreFuture<'a, bool> {
        Box::pin(async move { self.path(key).is_file() })
    }
    fn get<'a>(&'a self, key: &'a str) -> StoreFuture<'a, Option<Vec<u8>>> {
        Box::pin(async move { std::fs::read(self.path(key)).ok() })
    }
    fn put<'a>(&'a self, key: &'a str, entry: Vec<u8>) -> StoreFuture<'a, ()> {
        Box::pin(async move {
            // Best-effort, like every store: a failed write is a later miss.
            let _ = std::fs::write(self.path(key), entry);
        })
    }
    fn remove<'a>(&'a self, key: &'a str) -> StoreFuture<'a, ()> {
        Box::pin(async move {
            let _ = std::fs::remove_file(self.path(key));
        })
    }
    fn clear(&self) -> StoreFuture<'_, ()> {
        Box::pin(async move {
            let _ = std::fs::remove_dir_all(&self.0);
            let _ = std::fs::create_dir_all(&self.0);
        })
    }
}

/// One measured answer.
struct Answer {
    tokens: Vec<u32>,
    prompt_tokens: usize,
    restored: usize,
    ttft_ms: f64,
    decode_tok_s: f64,
    drafted: usize,
    accepted: usize,
}

/// A greedy answer of `decode` tokens to `messages` from a new session.
fn answer(
    lm: &Rc<LanguageModel<CpuBackend>>,
    messages: &[ChatMessage],
    decode: usize,
    speculative: Speculative,
    cache: Option<&PrefixCache>,
) -> Answer {
    let mut session = Session::new(Rc::clone(lm)).expect("session");
    session.set_prefix_cache(cache.cloned());
    let mut options = GenerateOptions {
        max_new_tokens: decode,
        ignore_stop_tokens: true,
        speculative,
        ..GenerateOptions::default()
    };
    // Thinking off for Qwen3 and Qwen3.5 (other templates ignore it).
    options
        .template_kwargs
        .insert("enable_thinking".into(), false.into());
    let start = Instant::now();
    let mut generation = session.chat(messages, options).expect("start");
    let mut tokens = Vec::new();
    let mut first = None;
    while let Some(step) = block_on(generation.next()).expect("step") {
        first.get_or_insert_with(Instant::now);
        tokens.push(step.token);
    }
    let first = first.expect("no token generated");
    let ttft = first.duration_since(start).as_secs_f64();
    let decode_time = first.elapsed().as_secs_f64();
    let stats = generation.stats();
    Answer {
        decode_tok_s: tokens.len().saturating_sub(1) as f64 / decode_time.max(1e-9),
        tokens,
        prompt_tokens: stats.prompt_tokens,
        restored: stats.restored_tokens,
        ttft_ms: ttft * 1e3,
        drafted: stats.drafted_tokens,
        accepted: stats.accepted_tokens,
    }
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    let mid = values.len() / 2;
    if values.len() % 2 == 1 {
        values[mid]
    } else {
        (values[mid - 1] + values[mid]) / 2.0
    }
}

fn chat(args: &Args) {
    let prompts: serde_json::Value = serde_json::from_str(PROMPTS).expect("prompts.json");
    let text = |key: &str| {
        prompts[key]
            .as_str()
            .unwrap_or_else(|| panic!("no prompt {key} in prompts.json"))
            .to_owned()
    };
    let backend = CpuBackend::new(CpuOptions {
        isa: args.kernels,
        deterministic: false,
        ..CpuOptions::default()
    })
    .expect("kernel set");
    let options = LoadOptions {
        weight_format: args.format,
        activations: args.activations,
        deterministic: args.deterministic,
        mtp: args.mtp || args.speculative.uses_mtp(),
        ..LoadOptions::default()
    };
    let lm = Rc::new(
        block_on(LanguageModel::load(
            LocalDirSource::new(&args.dir),
            backend,
            &options,
        ))
        .expect("load model"),
    );
    let kernels = lm.model.backend().isa();
    let head = format!(
        "\"model\":\"{}\",\"format\":\"{}\",\"threads\":{},\"kernels\":\"{kernels}\"",
        model_name(&args.dir),
        args.format,
        webslm_cpu::num_threads(),
    );
    if let Some(dir) = &args.prefix_cache {
        let store = Rc::new(DirStore(dir.clone()));
        let cache = PrefixCache::new(
            Rc::clone(&store) as Rc<dyn PrefixStore>,
            lm.prefix_fingerprint(&["bench"]),
        );
        let messages = [
            ChatMessage::system(text("prefix_system")),
            ChatMessage::user(text("prefix_question")),
        ];
        let (mut cold, mut warm) = (Vec::new(), Vec::new());
        // One untimed round, then `runs`: clear, answer (cold), answer again
        // from a new session (warm).
        for run in 0..=args.runs {
            block_on(store.clear());
            let first = answer(&lm, &messages, args.decode, Speculative::Off, Some(&cache));
            let second = answer(&lm, &messages, args.decode, Speculative::Off, Some(&cache));
            assert_eq!(first.tokens, second.tokens, "warm answer differs");
            if run > 0 {
                cold.push(first);
                warm.push(second);
            }
        }
        block_on(store.clear());
        println!(
            "{{{head},\"prompt\":\"prefix\",\"prompt_tokens\":{},\"restored_tokens\":{},\"cold_ttft_ms\":{:.1},\"warm_ttft_ms\":{:.1}}}",
            cold[0].prompt_tokens,
            warm[0].restored,
            median(cold.iter().map(|a| a.ttft_ms).collect()),
            median(warm.iter().map(|a| a.ttft_ms).collect()),
        );
        return;
    }
    let messages = [ChatMessage::user(text(&args.prompt))];
    // Warm-up: kernels, and the cost profile of `auto`.
    answer(&lm, &messages, args.decode, args.speculative, None);
    let runs: Vec<Answer> = (0..args.runs)
        .map(|_| answer(&lm, &messages, args.decode, args.speculative, None))
        .collect();
    let pick = |f: fn(&Answer) -> f64| median(runs.iter().map(f).collect());
    let ttft = pick(|a| a.ttft_ms);
    println!(
        "{{{head},\"prompt\":\"{}\",\"speculative\":\"{}\",\"prompt_tokens\":{},\"generated_tokens\":{},\"ttft_ms\":{ttft:.1},\"prefill_tok_s\":{:.2},\"decode_tok_s\":{:.2},\"drafted\":{},\"accepted\":{}}}",
        args.prompt,
        args.speculative,
        runs[0].prompt_tokens,
        runs[0].tokens.len(),
        runs[0].prompt_tokens as f64 / (ttft / 1e3),
        pick(|a| a.decode_tok_s),
        pick(|a| a.drafted as f64),
        pick(|a| a.accepted as f64),
    );
}

fn main() {
    let args = match parse() {
        Ok(args) => args,
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(2);
        }
    };
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(threads) = args.threads {
        webslm_cpu::set_num_threads(threads).expect("thread pool");
    }
    match args.command.as_str() {
        "speed" => speed(&args),
        "logits" => logits(&args),
        "chat" => chat(&args),
        other => {
            eprintln!("error: unknown command {other}");
            std::process::exit(2);
        }
    }
}
