//! `webslm train`: trains LoRA factors or dense deltas of a llama-like
//! model on token sequences and writes a PEFT adapter.
//!
//! Sequences come from a JSONL file, one object per line: `{"ids": [..]}`
//! (token ids) or `{"text": ".."}` (tokenized with the model's tokenizer),
//! with optional `"weights"` (one per prediction, `len - 1` values). Or
//! `--synthetic COUNT,LEN` draws random sequences, to measure step time.
//! Each step prints a JSON line (`step`, `lr`, `loss`, `tokens`, `clamped`,
//! `ms`); the adapter is written to `--out` (`adapter_config.json` and
//! `adapter_model.safetensors`), loadable with `--adapter`.

use std::io::BufRead;
use std::path::Path;
use std::time::Instant;

use serde_json::{Value, json};
use webslm_core::{Checkpoint, ModelConfig, Tokenizer, WeightSource};
use webslm_models::train::{
    Example, ExampleTeacher, Group, OptimizerOptions, Schedule, TrainMethod, TrainOptions,
    TrainParams, Trainer,
};
use webslm_native::Device;
use webslm_ops::train::TrainBackend;

use crate::CliResult;
use crate::args::TrainArgs;
use crate::model::{locate, open_source};

/// Parses `--layers`: indices and ranges, `4-7` or `0,2,5-6`.
pub fn parse_layers(spec: &str) -> Result<Vec<usize>, String> {
    let mut layers = Vec::new();
    for part in spec.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        let parse = |s: &str| {
            s.trim()
                .parse::<usize>()
                .map_err(|_| format!("invalid layer `{s}` in `{spec}`"))
        };
        match part.split_once('-') {
            Some((a, b)) => {
                let (a, b) = (parse(a)?, parse(b)?);
                if a > b {
                    return Err(format!("empty layer range `{part}`"));
                }
                layers.extend(a..=b);
            }
            None => layers.push(parse(part)?),
        }
    }
    if layers.is_empty() {
        return Err("no layer given".to_owned());
    }
    layers.sort_unstable();
    layers.dedup();
    Ok(layers)
}

/// Parses `--synthetic COUNT,LEN`.
pub fn parse_synthetic(spec: &str) -> Result<(usize, usize), String> {
    let invalid = || format!("expected COUNT,LEN, got `{spec}`");
    let (count, len) = spec.split_once(',').ok_or_else(invalid)?;
    let count = count.trim().parse::<usize>().map_err(|_| invalid())?;
    let len = len.trim().parse::<usize>().map_err(|_| invalid())?;
    if count == 0 || len < 2 {
        return Err("synthetic sequences need COUNT >= 1 and LEN >= 2".to_owned());
    }
    Ok((count, len))
}

/// Parses `--schedule`.
pub fn parse_schedule(name: &str) -> Result<Schedule, String> {
    match name {
        "cosine" => Ok(Schedule::Cosine),
        "linear" => Ok(Schedule::Linear),
        "constant" => Ok(Schedule::Constant),
        other => Err(format!(
            "unknown schedule `{other}` (cosine, linear or constant)"
        )),
    }
}

/// One sequence of the JSONL file.
fn example_from_line(
    line: &str,
    number: usize,
    tokenizer: &mut Option<Tokenizer>,
    dir: &Path,
    teacher: &ExampleTeacher,
) -> CliResult<Example> {
    let value: Value =
        serde_json::from_str(line).map_err(|e| format!("line {number}: invalid JSON: {e}"))?;
    let ids: Vec<u32> = if let Some(ids) = value.get("ids") {
        serde_json::from_value(ids.clone())
            .map_err(|e| format!("line {number}: `ids` must be token ids: {e}"))?
    } else if let Some(text) = value.get("text").and_then(Value::as_str) {
        if tokenizer.is_none() {
            let bytes = std::fs::read(dir.join("tokenizer.json"))
                .map_err(|e| format!("tokenizer.json is needed for `text` lines: {e}"))?;
            *tokenizer = Some(Tokenizer::from_bytes(&bytes)?);
        }
        let tokenizer = tokenizer.as_ref().expect("loaded above");
        tokenizer.encode(text, true)?
    } else {
        return Err(format!("line {number}: expected `ids` or `text`").into());
    };
    let weights = match value.get("weights") {
        Some(w) => Some(
            serde_json::from_value::<Vec<f32>>(w.clone())
                .map_err(|e| format!("line {number}: `weights` must be numbers: {e}"))?,
        ),
        None => None,
    };
    Ok(Example {
        ids,
        weights,
        teacher: teacher.clone(),
    })
}

/// Random sequences for timing, from a fixed xorshift generator.
fn synthetic(count: usize, len: usize, vocab: usize, seed: u64) -> Vec<Example> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    (0..count)
        .map(|_| Example {
            ids: (0..len).map(|_| (next() % vocab as u64) as u32).collect(),
            weights: None,
            teacher: ExampleTeacher::None,
        })
        .collect()
}

/// Loads the model onto `backend`, trains and writes the adapter.
async fn train<B: TrainBackend>(
    args: &TrainArgs,
    id: &str,
    dir: &Path,
    device: &str,
    backend: B,
) -> CliResult {
    let source = open_source(dir)?;
    let config = ModelConfig::from_slice(&source.read("config.json", None).await?)?;
    let checkpoint = Checkpoint::open(&source).await?;
    let method = match (args.lora, args.full) {
        (Some(rank), false) => TrainMethod::Lora {
            rank,
            alpha: args.alpha.unwrap_or(2.0 * rank as f32),
        },
        (None, true) => TrainMethod::Full,
        (None, false) => TrainMethod::Lora {
            rank: 8,
            alpha: args.alpha.unwrap_or(16.0),
        },
        (Some(_), true) => return Err("--lora and --full exclude each other".into()),
    };
    let mut options = TrainOptions::new(
        TrainParams {
            method,
            targets: args
                .targets
                .split(',')
                .map(|t| t.trim().to_owned())
                .collect(),
            layers: args.layers.as_deref().map(parse_layers).transpose()?,
        },
        args.steps,
    );
    options.optimizer = OptimizerOptions {
        lr: args.lr,
        weight_decay: args.weight_decay,
        warmup_steps: args.warmup,
        schedule: args.schedule,
        ..OptimizerOptions::default()
    };
    options.micro_batch = args.micro_batch;
    options.max_norm_ratio = args.norm_ratio;
    options.seed = args.seed;

    let started = Instant::now();
    let mut trainer = Trainer::load(&config, &checkpoint, backend, options).await?;
    let teacher = if args.kl > 0.0 {
        ExampleTeacher::Base
    } else {
        ExampleTeacher::None
    };
    let examples = match (args.synthetic, &args.data) {
        (Some((count, len)), None) => {
            let mut examples = synthetic(count, len, trainer.vocab_size(), args.seed);
            for e in &mut examples {
                e.teacher = teacher.clone();
            }
            examples
        }
        (None, Some(path)) => {
            let file = std::fs::File::open(path)
                .map_err(|e| format!("cannot open {}: {e}", path.display()))?;
            let mut tokenizer = None;
            let mut examples = Vec::new();
            for (i, line) in std::io::BufReader::new(file).lines().enumerate() {
                let line = line?;
                if line.trim().is_empty() {
                    continue;
                }
                let mut example = example_from_line(&line, i + 1, &mut tokenizer, dir, &teacher)?;
                if let Some(max) = args.max_len {
                    example.ids.truncate(max);
                    if let Some(w) = &mut example.weights {
                        w.truncate(max.saturating_sub(1));
                    }
                }
                examples.push(example);
            }
            examples
        }
        _ => return Err("pass either --data FILE.jsonl or --synthetic COUNT,LEN".into()),
    };
    let sequences = examples.len();
    let mut group = Group::new(examples, args.batch);
    group.ce = args.ce;
    group.kl = args.kl;
    trainer.set_groups(vec![group])?;
    eprintln!(
        "loaded {id} on {device} in {:.1}s: {} trainable parameters in {} modules, {sequences} sequences",
        started.elapsed().as_secs_f64(),
        trainer.trainable_parameters(),
        trainer.trained_modules().len(),
    );

    let mut times = Vec::with_capacity(args.steps);
    for _ in 0..args.steps {
        let t = Instant::now();
        let report = trainer.step().await?;
        let ms = t.elapsed().as_secs_f64() * 1e3;
        times.push(ms);
        println!(
            "{}",
            json!({
                "step": report.step,
                "lr": report.lr,
                "loss": report.loss,
                "tokens": report.tokens,
                "clamped": report.clamped,
                "ms": (ms * 10.0).round() / 10.0,
            })
        );
    }
    // The first step compiles the kernels: the steady state excludes it.
    let steady: Vec<f64> = if times.len() > 1 {
        times[1..].to_vec()
    } else {
        times.clone()
    };
    let mean = steady.iter().sum::<f64>() / steady.len().max(1) as f64;
    let delta = trainer.delta().await?;
    if let Some(out) = &args.out {
        std::fs::create_dir_all(out)?;
        let base = if Path::new(&args.repo).exists() {
            None
        } else {
            Some(args.repo.as_str())
        };
        for (name, bytes) in delta.peft_files(base)? {
            std::fs::write(out.join(&name), bytes)?;
        }
        eprintln!("wrote the adapter to {}", out.display());
    }
    eprintln!(
        "{}",
        json!({
            "model": id,
            "device": device,
            "trainable_parameters": trainer.trainable_parameters(),
            "steps": args.steps,
            "batch": args.batch,
            "mean_step_ms": (mean * 10.0).round() / 10.0,
        })
    );
    Ok(())
}

/// Runs `webslm train`.
pub fn run(args: TrainArgs) -> CliResult {
    let located = locate(&args.repo)?;
    let gpu = match args.device {
        Device::Cpu => None,
        Device::Gpu => Some(crate::model::open_gpu()?),
        Device::Auto => crate::model::open_gpu().ok(),
    };
    match gpu {
        Some(gpu) => {
            let name = format!("gpu ({})", gpu.adapter_info().name);
            pollster::block_on(train(&args, &located.id, &located.dir, &name, gpu))
        }
        None => pollster::block_on(train(
            &args,
            &located.id,
            &located.dir,
            "cpu",
            webslm_cpu::CpuBackend,
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_layer_specs() {
        assert_eq!(parse_layers("4-7").unwrap(), vec![4, 5, 6, 7]);
        assert_eq!(parse_layers("0, 2,5-6,2").unwrap(), vec![0, 2, 5, 6]);
        assert!(parse_layers("7-4").is_err());
        assert!(parse_layers("x").is_err());
        assert!(parse_layers("").is_err());
    }

    #[test]
    fn parses_synthetic_specs() {
        assert_eq!(parse_synthetic("48,256").unwrap(), (48, 256));
        assert!(parse_synthetic("48").is_err());
        assert!(parse_synthetic("0,8").is_err());
        assert!(parse_synthetic("4,1").is_err());
    }

    #[test]
    fn reads_jsonl_lines() {
        let mut tokenizer = None;
        let e = example_from_line(
            r#"{"ids":[1,2,3],"weights":[1,0]}"#,
            1,
            &mut tokenizer,
            Path::new("."),
            &ExampleTeacher::None,
        )
        .unwrap();
        assert_eq!(e.ids, vec![1, 2, 3]);
        assert_eq!(e.weights, Some(vec![1.0, 0.0]));
        assert!(
            example_from_line(
                "{}",
                2,
                &mut tokenizer,
                Path::new("."),
                &ExampleTeacher::None
            )
            .is_err()
        );
    }
}
