//! CPU throughput and reproducibility harness, run natively or as a
//! `wasm32-wasip1` module under Node (see `cargo xtask bench`).
//!
//! ```text
//! bench speed  <checkpoint dir> [--format f32|q8|q4] [--activations quantized|f32] [--adapter DIR] [--adapter-mode unmerged|merged] [--threads N] [--prefill N] [--decode N] [--runs N] [--kernels ISA] [--deterministic]
//! bench logits <checkpoint dir> <golden.json> [--format f32|q8|q4] [--activations quantized|f32] [--adapter DIR] [--adapter-mode unmerged|merged] [--steps N] [--kernels ISA] [--deterministic]
//! ```
//!
//! `speed` prefills `--prefill` tokens then decodes `--decode` tokens greedily, and prints one JSON
//! line with prefill and decode tokens per second (best of `--runs`).
//! `--adapter` applies a PEFT LoRA adapter at load, in `--adapter-mode`.
//!
//! `logits` runs every golden prompt, then `--steps` greedy decode steps, and
//! prints one JSON line per case with an FNV-1a hash of the logit bits (to
//! compare builds bit for bit) and the largest difference from the reference
//! top-20 logits.

use std::path::{Path, PathBuf};
use std::time::Instant;

use pollster::block_on;
use webslm_core::sampling::argmax;
use webslm_core::{
    Checkpoint, LocalDirSource, LoraAdapter, ModelConfig, WeightFormat, WeightSource,
};
use webslm_cpu::{CpuBackend, CpuOptions, Isa};
use webslm_models::{Activations, AdapterMode, AdapterOptions, LoadOptions, TextModel};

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
        other => {
            eprintln!("error: unknown command {other}");
            std::process::exit(2);
        }
    }
}
