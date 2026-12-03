//! Kernel dispatches per decoded token on the GPU, and decode speed.
//!
//! ```sh
//! cargo run --release -p webslm-models --example dispatches -- \
//!     [--tokens 64] [--runs 3] [--format q8_0] [--breakdown] MODEL_DIR...
//! ```
//!
//! For each model: one untimed warm-up generation (kernels, pipelines and
//! bind groups), then `--runs` greedy chat answers of `--tokens` tokens to
//! a free-form prompt (thinking off where the template has it, stop
//! tokens ignored). Prints a Markdown row per model: decode tokens per
//! second (best run, from the first token to the last), then per decoded
//! token the dispatches, pipeline switches, bind-group switches, compute
//! passes and submissions, and bind groups created (0 once warm). Then the
//! CPU time to record one decode step (from the token to the recorded
//! logits, before the submission: what a browser's per-dispatch
//! validation adds to) and the whole step with its top-1 readback, median
//! of `--tokens` steps after a 64-token context.
//! `--breakdown` adds the dispatches per decoded token of each kernel.
//!
//! Native only: the GPU backend is not built for the wasm32 test targets.

#[cfg(not(target_arch = "wasm32"))]
mod native {
    use std::collections::BTreeMap;
    use std::path::PathBuf;
    use std::rc::Rc;
    use std::time::Instant;

    use pollster::block_on;
    use webslm_core::{ChatMessage, LocalDirSource, WeightFormat};
    use webslm_gpu::{Counters, GpuBackend};
    use webslm_models::{
        ForwardOptions, GenerateOptions, LanguageModel, LoadOptions, Logits, Session,
    };
    use webslm_ops::Backend;

    const PROMPT: &str =
        "Write a short story about a lighthouse keeper who finds a message in a bottle.";

    struct Args {
        tokens: usize,
        runs: usize,
        format: WeightFormat,
        breakdown: bool,
        dirs: Vec<PathBuf>,
    }

    fn parse() -> Args {
        let mut args = Args {
            tokens: 64,
            runs: 3,
            format: WeightFormat::Q8_0,
            breakdown: false,
            dirs: Vec::new(),
        };
        let mut it = std::env::args().skip(1);
        while let Some(arg) = it.next() {
            match arg.as_str() {
                "--tokens" => args.tokens = it.next().and_then(|t| t.parse().ok()).expect("tokens"),
                "--runs" => args.runs = it.next().and_then(|t| t.parse().ok()).expect("runs"),
                "--format" => {
                    args.format = it.next().expect("format").parse().expect("format");
                }
                "--breakdown" => args.breakdown = true,
                dir => args.dirs.push(PathBuf::from(dir)),
            }
        }
        assert!(!args.dirs.is_empty(), "no model directory");
        args
    }

    struct Run {
        decode_tps: f64,
        decoded: u64,
        counters: Counters,
        kernels: BTreeMap<String, u64>,
    }

    fn kernels(b: &GpuBackend) -> BTreeMap<String, u64> {
        b.kernel_dispatches().into_iter().collect()
    }

    fn generate(lm: &Rc<LanguageModel<GpuBackend>>, tokens: usize) -> Run {
        let b = lm.model.backend();
        let mut session = Session::new(Rc::clone(lm)).expect("session");
        let mut options = GenerateOptions {
            max_new_tokens: tokens,
            ignore_stop_tokens: true,
            ..GenerateOptions::default()
        };
        options
            .template_kwargs
            .insert("enable_thinking".into(), false.into());
        let mut generation = session
            .chat(&[ChatMessage::user(PROMPT)], options)
            .expect("start");
        let mut first = None;
        let mut steps = 0u64;
        while block_on(generation.next()).expect("step").is_some() {
            steps += 1;
            first.get_or_insert_with(|| (Instant::now(), b.counters(), kernels(b)));
        }
        let (start, counters, before) = first.expect("no token");
        let elapsed = start.elapsed().as_secs_f64();
        let decoded = steps - 1;
        let stats = generation.stats();
        let counters = b.counters() - counters;
        assert_eq!(stats.decode_dispatches, Some(counters.dispatches));
        let kernels = kernels(b)
            .into_iter()
            .map(|(name, n)| {
                let n = n - before.get(&name).copied().unwrap_or(0);
                (name, n)
            })
            .filter(|(_, n)| *n > 0)
            .collect();
        Run {
            decode_tps: decoded as f64 / elapsed.max(1e-9),
            decoded,
            counters,
            kernels,
        }
    }

    /// Median microseconds to record a decode step, and to run it with its
    /// top-1 readback.
    fn step_costs(lm: &Rc<LanguageModel<GpuBackend>>, steps: usize) -> (f64, f64) {
        let model = &lm.model;
        let b = model.backend();
        let mut state = model.new_state().expect("state");
        let context: Vec<u32> = (0..64).map(|i| 100 + i).collect();
        block_on(model.forward(&mut state, &context, 0)).expect("context");
        let options = ForwardOptions {
            logits: Logits::Last,
            hidden_states: Vec::new(),
        };
        let (mut record, mut total) = (Vec::new(), Vec::new());
        let mut token = 200;
        for _ in 0..steps.max(1) {
            let pos = state.len();
            let start = Instant::now();
            let logits = model
                .forward_tensors(&mut state, &[token], pos, &options)
                .expect("forward")
                .logits
                .expect("logits");
            record.push(start.elapsed().as_secs_f64() * 1e6);
            token = block_on(b.top_k(&logits, 1)).expect("top_k")[0][0].0;
            total.push(start.elapsed().as_secs_f64() * 1e6);
        }
        let median = |v: &mut Vec<f64>| {
            v.sort_by(f64::total_cmp);
            v[v.len() / 2]
        };
        (median(&mut record), median(&mut total))
    }

    pub fn main() {
        let args = parse();
        println!(
            "| model | format | decode tok/s | dispatches / token | pipeline switches | bind-group switches | passes | submits | bind groups created | record µs / step | step µs |"
        );
        println!("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
        let mut breakdowns = Vec::new();
        for dir in &args.dirs {
            let backend = block_on(GpuBackend::new()).expect("GPU");
            let options = LoadOptions {
                weight_format: args.format,
                ..LoadOptions::default()
            };
            let lm = Rc::new(
                block_on(LanguageModel::load(
                    LocalDirSource::new(dir),
                    backend,
                    &options,
                ))
                .expect("load"),
            );
            let name = dir
                .file_name()
                .map(|n| n.to_string_lossy().replace("__", "/"))
                .unwrap_or_default();
            generate(&lm, 16);
            let mut best: Option<Run> = None;
            for _ in 0..args.runs.max(1) {
                let run = generate(&lm, args.tokens);
                if best.as_ref().is_none_or(|b| run.decode_tps > b.decode_tps) {
                    best = Some(run);
                }
            }
            let run = best.expect("a run");
            let (record, step) = step_costs(&lm, args.tokens);
            let per = |n: u64| n as f64 / run.decoded as f64;
            let c = run.counters;
            println!(
                "| {name} | {} | {:.1} | {:.1} | {:.1} | {:.1} | {:.2} | {:.2} | {} | {record:.0} | {step:.0} |",
                args.format,
                run.decode_tps,
                per(c.dispatches),
                per(c.pipeline_switches),
                per(c.bind_group_switches),
                per(c.passes),
                per(c.submits),
                c.bind_groups_created,
            );
            if args.breakdown {
                let mut rows: Vec<_> = run.kernels.iter().collect();
                rows.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
                let mut text = format!("\n{name}: dispatches per decoded token by kernel\n");
                for (kernel, n) in rows {
                    text.push_str(&format!("  {:>7.2}  {kernel}\n", per(*n)));
                }
                breakdowns.push(text);
            }
            // One model holds the GPU at a time.
            drop(lm);
        }
        for text in breakdowns {
            print!("{text}");
        }
    }
}

fn main() {
    #[cfg(not(target_arch = "wasm32"))]
    native::main();
}
