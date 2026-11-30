//! Native command-line runner (development and benchmarks only; the product
//! runs in the browser).
//!
//! ```text
//! cargo run -p webslm-cli --release -- --model <dir> --prompt "..." \
//!     [--format q8|q4|f32|f16|bf16] [--max-tokens N] [--temperature T]
//! ```
//!
//! Streams the answer to stdout and prints load time, prompt tokens, time to
//! first token and decode speed to stderr. Runs on the single-threaded
//! scalar CPU backend.

use std::io::Write;
use std::path::PathBuf;
use std::process::ExitCode;
use std::rc::Rc;
use std::time::Instant;

use serde_json::{Map, Value};
use webslm_core::{ChatMessage, LocalDirSource, SamplingParams, WeightFormat};
use webslm_cpu::CpuBackend;
use webslm_models::{GenerateOptions, LanguageModel, LoadOptions, Session};

const USAGE: &str = "\
Usage: webslm-cli --model <dir> --prompt <text> [options]

Options:
  --model <dir>              Checkpoint directory (config.json, tokenizer.json, *.safetensors)
  --prompt <text>            User message (or raw text with --raw)
  --system <text>            System message
  --raw                      Complete the prompt as plain text, without the chat template
  --format <f>               Weight format: q8 (default), q4, f32, f16, bf16
  --max-tokens <n>           Maximum new tokens (default 256)
  --temperature <t>          Sampling temperature; 0 is greedy (default 0)
  --top-k <k>                Top-k filter (default off)
  --top-p <p>                Nucleus filter (default off)
  --min-p <p>                Min-p filter (default off)
  --repetition-penalty <r>   Repetition penalty (default 1, off)
  --seed <n>                 Random seed
  --template-arg <key=json>  Extra chat template variable, e.g. enable_thinking=false
  -h, --help                 Show this message";

#[derive(Debug)]
struct Args {
    model: PathBuf,
    prompt: String,
    system: Option<String>,
    raw: bool,
    format: WeightFormat,
    max_tokens: usize,
    sampling: SamplingParams,
    template_kwargs: Map<String, Value>,
}

fn parse_args(args: &[String]) -> Result<Option<Args>, String> {
    let mut model = None;
    let mut prompt = None;
    let mut system = None;
    let mut raw = false;
    let mut format = WeightFormat::Q8_0;
    let mut max_tokens = 256;
    let mut sampling = SamplingParams::greedy();
    let mut template_kwargs = Map::new();

    let mut it = args.iter();
    while let Some(flag) = it.next() {
        let mut value = || {
            it.next()
                .cloned()
                .ok_or_else(|| format!("missing value for {flag}"))
        };
        let number = |v: String| v.parse::<f64>().map_err(|e| format!("{flag}: {e}"));
        match flag.as_str() {
            "-h" | "--help" => return Ok(None),
            "--model" => model = Some(PathBuf::from(value()?)),
            "--prompt" => prompt = Some(value()?),
            "--system" => system = Some(value()?),
            "--raw" => raw = true,
            "--format" => format = value()?.parse().map_err(|e| format!("{e}"))?,
            "--max-tokens" => max_tokens = value()?.parse().map_err(|e| format!("{flag}: {e}"))?,
            "--temperature" => sampling.temperature = number(value()?)? as f32,
            "--top-k" => sampling.top_k = value()?.parse().map_err(|e| format!("{flag}: {e}"))?,
            "--top-p" => sampling.top_p = number(value()?)? as f32,
            "--min-p" => sampling.min_p = number(value()?)? as f32,
            "--repetition-penalty" => sampling.repetition_penalty = number(value()?)? as f32,
            "--seed" => sampling.seed = Some(value()?.parse().map_err(|e| format!("{flag}: {e}"))?),
            "--template-arg" => {
                let arg = value()?;
                let (key, json) = arg
                    .split_once('=')
                    .ok_or_else(|| format!("--template-arg expects key=value, got `{arg}`"))?;
                let parsed =
                    serde_json::from_str(json).unwrap_or_else(|_| Value::String(json.to_owned()));
                template_kwargs.insert(key.to_owned(), parsed);
            }
            other => return Err(format!("unknown argument `{other}`")),
        }
    }
    Ok(Some(Args {
        model: model.ok_or("--model is required")?,
        prompt: prompt.ok_or("--prompt is required")?,
        system,
        raw,
        format,
        max_tokens,
        sampling,
        template_kwargs,
    }))
}

fn run(args: Args) -> Result<(), Box<dyn std::error::Error>> {
    let started = Instant::now();
    let options = LoadOptions {
        weight_format: args.format,
        ..LoadOptions::default()
    };
    let lm = pollster::block_on(LanguageModel::load(
        LocalDirSource::new(&args.model),
        CpuBackend,
        &options,
    ))?;
    let lm = Rc::new(lm);
    eprintln!(
        "loaded {} ({:?}, {} layers, weights {}) in {:.2} s",
        args.model.display(),
        lm.model.architecture(),
        lm.model.layers().len(),
        lm.model.weight_format(),
        started.elapsed().as_secs_f64()
    );

    let mut session = Session::new(Rc::clone(&lm))?;
    let options = GenerateOptions {
        max_new_tokens: args.max_tokens,
        sampling: args.sampling,
        template_kwargs: args.template_kwargs,
        ..GenerateOptions::default()
    };
    let mut generation = if args.raw {
        session.complete(&args.prompt, true, options)?
    } else {
        let mut messages = Vec::new();
        if let Some(system) = args.system {
            messages.push(ChatMessage::system(system));
        }
        messages.push(ChatMessage::user(args.prompt));
        session.chat(&messages, options)?
    };

    let start = Instant::now();
    let mut first_token = None;
    let mut stdout = std::io::stdout();
    while let Some(step) = pollster::block_on(generation.next())? {
        first_token.get_or_insert_with(Instant::now);
        write!(stdout, "{}", step.text)?;
        stdout.flush()?;
    }
    let end = Instant::now();
    writeln!(stdout)?;

    let stats = generation.stats();
    eprintln!("prompt tokens: {}", stats.prompt_tokens);
    if let Some(first) = first_token {
        let ttft = first - start;
        eprintln!(
            "time to first token: {:.0} ms ({:.1} prompt tokens/s)",
            ttft.as_secs_f64() * 1e3,
            stats.prompt_tokens as f64 / ttft.as_secs_f64()
        );
        let decoded = stats.generated_tokens.saturating_sub(1);
        let decode_time = (end - first).as_secs_f64();
        if decoded > 0 && decode_time > 0.0 {
            eprintln!(
                "generated {} tokens, decode {:.2} tokens/s",
                stats.generated_tokens,
                decoded as f64 / decode_time
            );
        }
    }
    eprintln!("finish: {:?}", generation.finish_reason());
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let parsed = match parse_args(&args) {
        Ok(Some(parsed)) => parsed,
        Ok(None) => {
            println!("{USAGE}");
            return ExitCode::SUCCESS;
        }
        Err(message) => {
            eprintln!("error: {message}\n\n{USAGE}");
            return ExitCode::FAILURE;
        }
    };
    match run(parsed) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn parses_flags() {
        let parsed = parse_args(&args(&[
            "--model",
            "m",
            "--prompt",
            "hi",
            "--format",
            "q4",
            "--max-tokens",
            "8",
            "--temperature",
            "0.7",
            "--template-arg",
            "enable_thinking=false",
        ]))
        .unwrap()
        .unwrap();
        assert_eq!(parsed.model, PathBuf::from("m"));
        assert_eq!(parsed.format, WeightFormat::Q4_0);
        assert_eq!(parsed.max_tokens, 8);
        assert_eq!(parsed.sampling.temperature, 0.7);
        assert_eq!(
            parsed.template_kwargs["enable_thinking"],
            Value::Bool(false)
        );
    }

    #[test]
    fn rejects_bad_input() {
        assert!(parse_args(&args(&["--prompt", "hi"])).is_err());
        assert!(parse_args(&args(&["--model", "m", "--prompt", "x", "--bogus"])).is_err());
        assert!(parse_args(&args(&["--model"])).is_err());
        assert!(parse_args(&args(&["--help"])).unwrap().is_none());
    }
}
