//! `webslm bench`: prefill and decode speed on a fixed prompt.
//!
//! The prompt is a fixed English text, tokenized by the model's tokenizer
//! and repeated or cut to `--prompt-tokens` tokens, so every run and every
//! machine measures the same work. One run prefills it in one forward pass,
//! then decodes `--tokens` tokens greedily, one forward pass each (no stop
//! token, no sampling overhead beyond an argmax). The best of `--runs` is
//! printed as one JSON line on stdout:
//!
//! ```json
//! {"model":"Qwen/Qwen3-0.6B","quant":"q8_0","device":"cpu","backend":"cpu (avx2, 4 threads)",
//!  "threads":4,"prompt_tokens":128,"prefill_tok_s":270.1,"decode_tokens":64,
//!  "decode_tok_s":85.3,"load_s":0.61,"runs":3,"version":"0.1.0"}
//! ```

use std::time::Instant;

use serde_json::json;
use webslm_core::Tokenizer;
use webslm_core::sampling::argmax;
use webslm_models::LanguageModel;
use webslm_ops::Backend;

use crate::args::BenchArgs;
use crate::model::{Engine, LoadRequest, load, locate_adapter, locate_file};
use crate::{CliResult, with_engine};

/// The text the prompt is made of.
const PROMPT: &str = "The history of computing is a story of machines that learned to follow \
instructions faster and with less energy. Early mechanical calculators added and multiplied \
numbers with gears; electronic computers replaced the gears with vacuum tubes, then with \
transistors, and integrated circuits packed millions of transistors onto a chip of silicon. \
Programming languages grew from raw machine code to assemblers, compilers and interpreters, \
and networks connected the machines into a web that spans the planet. ";

/// `prompt_tokens` token ids of the fixed prompt.
pub fn prompt_ids(tokenizer: &Tokenizer, prompt_tokens: usize) -> CliResult<Vec<u32>> {
    let unit = tokenizer.encode(PROMPT, false)?;
    if unit.is_empty() {
        return Err("the tokenizer encodes the benchmark prompt to no tokens".into());
    }
    Ok(unit.iter().copied().cycle().take(prompt_tokens).collect())
}

/// Speeds of the best run.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Speeds {
    /// Prompt tokens per second.
    pub prefill: f64,
    /// Generated tokens per second.
    pub decode: f64,
}

/// Prefills `prompt` and decodes `tokens` tokens, `runs` times; returns
/// the best speeds.
pub fn measure<B: Backend>(
    lm: &LanguageModel<B>,
    prompt: &[u32],
    tokens: usize,
    runs: usize,
) -> CliResult<Speeds> {
    let mut best = Speeds {
        prefill: 0.0,
        decode: 0.0,
    };
    for _ in 0..runs.max(1) {
        let mut state = lm.model.new_state()?;
        let start = Instant::now();
        let mut logits = pollster::block_on(lm.model.forward(&mut state, prompt, 0))?;
        let prefill = start.elapsed().as_secs_f64();
        let start = Instant::now();
        for _ in 0..tokens {
            let token = argmax(&logits);
            let pos = state.len();
            logits = pollster::block_on(lm.model.forward(&mut state, &[token], pos))?;
        }
        let decode = start.elapsed().as_secs_f64();
        best.prefill = best.prefill.max(prompt.len() as f64 / prefill);
        best.decode = best.decode.max(tokens as f64 / decode);
    }
    Ok(best)
}

/// `webslm bench`.
pub fn run(args: BenchArgs) -> CliResult {
    let located = locate_file(&args.repo, args.file.as_deref())?;
    let prompt_tokens = args.prompt_tokens as usize;
    let tokens = args.tokens as usize;
    let adapter = args
        .adapter
        .adapter
        .as_deref()
        .map(|a| locate_adapter(a, args.adapter.adapter_scale, args.adapter.adapter_mode))
        .transpose()?;
    let started = Instant::now();
    let loaded = load(&LoadRequest {
        dir: located.dir.clone(),
        format: args.quant,
        activations: args.activations,
        context_length: Some(prompt_tokens + tokens + 1),
        kv_cache: args.kv.kv_cache(),
        kv_eviction: args.kv.kv_eviction(),
        adapter: adapter.clone(),
        device: args.device,
        quantized_dir: located.quantized_root(),
        deterministic: false,
        vision: true,
        mtp: false,
    })?;
    let load_s = started.elapsed().as_secs_f64();
    let device = match loaded.engine {
        Engine::Cpu(_) => "cpu",
        Engine::Gpu(_) => "gpu",
    };
    let (speeds, format, report) = with_engine!(&loaded.engine, lm => {
        let prompt = prompt_ids(&lm.tokenizer, prompt_tokens)?;
        (
            measure(lm, &prompt, tokens, args.runs as usize)?,
            lm.model.weight_format(),
            lm.adapter(),
        )
    });
    let line = json!({
        "model": args.label.as_deref().unwrap_or(&located.id),
        "quant": format.as_str(),
        "device": device,
        "backend": loaded.device,
        "threads": webslm_cpu::num_threads(),
        "prompt_tokens": prompt_tokens,
        "prefill_tok_s": (speeds.prefill * 100.0).round() / 100.0,
        "decode_tokens": tokens,
        "decode_tok_s": (speeds.decode * 100.0).round() / 100.0,
        "load_s": (load_s * 1000.0).round() / 1000.0,
        "runs": args.runs,
        "version": env!("CARGO_PKG_VERSION"),
    });
    let mut line = line;
    if let (Some(spec), Some(report)) = (&adapter, report) {
        line["adapter"] = json!({
            "id": spec.id,
            "mode": report.mode.as_str(),
            "rank": report.rank,
            "modules": report.modules.len(),
        });
    }
    println!("{line}");
    Ok(())
}
