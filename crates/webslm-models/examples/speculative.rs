//! Decode speed with and without speculative decoding.
//!
//! ```sh
//! cargo run --release -p webslm-models --example speculative -- \
//!     [--backend cpu|gpu] [--threads N] [--tokens 128] [--modes off,auto,4,mtp,mtp:2] [--format q8_0] [--no-think] [--mtp] MODEL_DIR
//! ```
//!
//! Modes that draft with the multi-token prediction head (`mtp`, `mtp:k`)
//! load it ([`LoadOptions::mtp`]), and so does `--mtp` (`auto` then drafts
//! with the head too); the cost of a draft step of the head is then
//! printed too.
//!
//! Greedy chat answers to prompts whose answers copy or echo their context
//! (code edit, extraction, summary of the prompt) and to a free-form one,
//! for each speculation mode: decode tokens per second (from the first
//! token to the last), forward passes, drafted and accepted tokens. Every
//! mode must produce the same tokens as `off` (checked). One untimed
//! warm-up generation compiles the kernels. Prints a Markdown table, after
//! the cost of a forward pass over 1 to 16 positions (logits of every
//! position reduced to their best token, as a verification pass does).
//!
//! Native only: the GPU backend is not built for the wasm32 test targets.

#[cfg(not(target_arch = "wasm32"))]
mod native {
    use std::path::PathBuf;
    use std::rc::Rc;
    use std::time::Instant;

    use pollster::block_on;
    use webslm_core::{ChatMessage, LocalDirSource, WeightFormat};
    use webslm_cpu::CpuBackend;
    use webslm_gpu::GpuBackend;
    use webslm_models::{
        ForwardOptions, GenerateOptions, LanguageModel, LoadOptions, Logits, Session, Speculative,
    };
    use webslm_ops::Backend;

    const CODE: &str = "Rename the variable `total` to `sum` in this function and return the whole function, nothing else.\n\n\
```python\ndef average(values):\n    total = 0\n    count = 0\n    for value in values:\n        if value is None:\n            continue\n        total += value\n        count += 1\n    if count == 0:\n        return 0.0\n    return total / count\n```";

    const EXTRACT: &str = "List every person and their email address from this text, one per line as `Name: email`.\n\n\
Hi team, the review is moved to Thursday. Alice Martin (alice.martin@example.com) will present the budget, \
Bob Chen (bob.chen@example.org) the roadmap, and Carla Diaz (carla.diaz@example.net) the hiring plan. \
Please send questions to David Okafor at david.okafor@example.com before Wednesday. \
Eve Laurent (eve.laurent@example.fr) and Frank Novak (frank.novak@example.de) will join remotely.";

    const SUMMARY: &str = "Summarize this text in three sentences, reusing its wording.\n\n\
WebGPU is a web standard that gives web pages access to the graphics processor of the computer. \
Unlike WebGL, it exposes compute shaders, which run general-purpose programs on the GPU. \
Language models need many matrix-vector products for every generated token, and compute shaders \
can run them in parallel. A browser can therefore run a small language model locally, without \
sending the user's text to a server. The main costs are the size of the weights, which must be \
downloaded once, and the time each token takes, which depends on the GPU's memory bandwidth.";

    const FREE: &str =
        "Write a short story about a lighthouse keeper who finds a message in a bottle.";

    struct Args {
        gpu: bool,
        threads: Option<usize>,
        tokens: usize,
        modes: Vec<Speculative>,
        format: WeightFormat,
        no_think: bool,
        mtp: bool,
        dir: PathBuf,
    }

    fn parse() -> Args {
        let mut args = Args {
            gpu: true,
            threads: None,
            tokens: 128,
            modes: vec![Speculative::Off, Speculative::Auto, Speculative::Draft(4)],
            format: WeightFormat::Q8_0,
            no_think: false,
            mtp: false,
            dir: PathBuf::new(),
        };
        let mut it = std::env::args().skip(1);
        while let Some(arg) = it.next() {
            match arg.as_str() {
                "--backend" => args.gpu = it.next().as_deref() != Some("cpu"),
                "--no-think" => args.no_think = true,
                "--mtp" => args.mtp = true,
                "--threads" => args.threads = it.next().and_then(|t| t.parse().ok()),
                "--tokens" => args.tokens = it.next().and_then(|t| t.parse().ok()).expect("tokens"),
                "--format" => args.format = it.next().unwrap_or_default().parse().expect("format"),
                "--modes" => {
                    args.modes = it
                        .next()
                        .unwrap_or_default()
                        .split(',')
                        .map(|m| m.parse().expect("mode"))
                        .collect();
                }
                _ => args.dir = PathBuf::from(arg),
            }
        }
        args
    }

    struct Measure {
        tokens: Vec<u32>,
        decode_tps: f64,
        passes: usize,
        drafted: usize,
        accepted: usize,
    }

    fn measure<B: Backend>(
        lm: &Rc<LanguageModel<B>>,
        prompt: &str,
        tokens: usize,
        mode: Speculative,
        no_think: bool,
    ) -> Measure {
        let mut session = Session::new(Rc::clone(lm)).expect("session");
        let mut options = GenerateOptions {
            max_new_tokens: tokens,
            ignore_stop_tokens: true,
            speculative: mode,
            ..GenerateOptions::default()
        };
        if no_think {
            options
                .template_kwargs
                .insert("enable_thinking".into(), false.into());
        }
        let mut generation = session
            .chat(&[ChatMessage::user(prompt)], options)
            .expect("start");
        let mut out = Vec::new();
        let mut first = None;
        while let Some(step) = block_on(generation.next()).expect("step") {
            first.get_or_insert_with(Instant::now);
            out.push(step.token);
        }
        let elapsed = first.map_or(0.0, |f| f.elapsed().as_secs_f64());
        let stats = generation.stats();
        Measure {
            decode_tps: (out.len().saturating_sub(1)) as f64 / elapsed.max(1e-9),
            tokens: out,
            passes: stats.generated_tokens - 1 - stats.accepted_tokens,
            drafted: stats.drafted_tokens,
            accepted: stats.accepted_tokens,
        }
    }

    fn bench<B: Backend>(backend: B, args: &Args) {
        let options = LoadOptions {
            weight_format: args.format,
            mtp: args.mtp || args.modes.iter().any(|m| m.uses_mtp()),
            ..LoadOptions::default()
        };
        let lm = Rc::new(
            block_on(LanguageModel::load(
                LocalDirSource::new(&args.dir),
                backend,
                &options,
            ))
            .expect("load"),
        );
        let name = args
            .dir
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        // Warm-up: kernels and pipelines for every pass width.
        for &mode in &args.modes {
            measure(&lm, CODE, 32, mode, args.no_think);
        }
        pass_costs(&lm);
        println!(
            "| model | backend | prompt | mode | decode tok/s | speed-up | passes | accepted / drafted |"
        );
        println!("|---|---|---|---|---:|---:|---:|---:|");
        let backend = if args.gpu { "gpu" } else { "cpu" };
        for (label, prompt) in [
            ("code", CODE),
            ("extract", EXTRACT),
            ("summary", SUMMARY),
            ("free", FREE),
        ] {
            let mut base: Option<Measure> = None;
            for &mode in &args.modes {
                let m = measure(&lm, prompt, args.tokens, mode, args.no_think);
                let speedup = base.as_ref().map_or(1.0, |b| m.decode_tps / b.decode_tps);
                if let Some(b) = &base {
                    assert_eq!(m.tokens, b.tokens, "{label}/{mode}: output differs");
                }
                println!(
                    "| {name} | {backend} | {label} | {mode} | {:.1} | {speedup:.2}x | {} | {} / {} |",
                    m.decode_tps, m.passes, m.accepted, m.drafted
                );
                base.get_or_insert(m);
            }
        }
    }

    /// Milliseconds of a forward pass over `rows` positions after a
    /// 64-token context, with the best token of every position read back.
    /// For hybrid models this is the pass alone: a speculative window also
    /// copies the recurrent state first and, after a rejection, restores it
    /// and runs the accepted tokens again.
    fn pass_costs<B: Backend>(lm: &Rc<LanguageModel<B>>) {
        let model = &lm.model;
        let b = model.backend();
        let mut state = model.new_state().expect("state");
        let context: Vec<u32> = (0..64).map(|i| 100 + i).collect();
        block_on(model.forward(&mut state, &context, 0)).expect("context");
        // Hybrid models rewind their recurrent layers from this copy
        // instead of running the context again.
        model.checkpoint_state(&mut state);
        let options = ForwardOptions {
            logits: Logits::All,
            hidden_states: Vec::new(),
        };
        let mut line = String::from("pass cost (ms) by positions:");
        let mut plain = 0.0;
        for rows in [1, 2, 3, 4, 5, 6, 8, 12, 16] {
            let tokens: Vec<u32> = (0..rows as u32).map(|i| 200 + i).collect();
            let runs = 20;
            let mut total = 0.0;
            for run in 0..=runs {
                let start = Instant::now();
                let logits = model
                    .forward_tensors(&mut state, &tokens, 64, &options)
                    .expect("forward")
                    .logits
                    .expect("logits");
                block_on(b.top_k(&logits, 1)).expect("top_k");
                if run > 0 {
                    total += start.elapsed().as_secs_f64() * 1e3;
                }
                model.truncate_state(&mut state, 64);
                // The rewind's GPU work is not part of the next pass.
                block_on(b.synchronize()).expect("synchronize");
            }
            let ms = total / runs as f64;
            if rows == 1 {
                plain = ms;
            }
            line.push_str(&format!(" {rows}: {ms:.2} ({:.2}x)", ms / plain));
        }
        println!("{line}\n");
        if model.has_mtp() {
            mtp_cost(lm, &mut state);
        }
    }

    /// Milliseconds of one draft step of the MTP head (the head's layer,
    /// the output projection and the readback of the best token).
    fn mtp_cost<B: Backend>(lm: &Rc<LanguageModel<B>>, state: &mut webslm_models::State<B>) {
        let model = &lm.model;
        let b = model.backend();
        let options = ForwardOptions {
            logits: Logits::None,
            hidden_states: vec![model.layers().len()],
        };
        model.truncate_state(state, 63);
        let out = model
            .forward_tensors(state, &[163], 63, &options)
            .expect("forward");
        let hidden = model.output_norm(&out.hidden_states[0].1).expect("norm");
        let mut mtp = model.new_mtp_state(256).expect("mtp");
        let runs = 20;
        let mut total = 0.0;
        for run in 0..=runs {
            let start = Instant::now();
            let positions = model.rope_positions(state, 63, 1);
            let rows = model
                .mtp_forward(&mut mtp, &hidden, &[164], &positions, 63)
                .expect("mtp");
            let logits = model.mtp_draft_logits(&rows).expect("logits");
            block_on(b.top_k(&logits, 1)).expect("top_k");
            if run > 0 {
                total += start.elapsed().as_secs_f64() * 1e3;
            }
            mtp.truncate(b, 0);
            block_on(b.synchronize()).expect("synchronize");
        }
        println!("mtp draft step (ms): {:.2}\n", total / runs as f64);
    }

    pub fn main() {
        let args = parse();
        if let Some(threads) = args.threads {
            webslm_cpu::set_num_threads(threads).expect("threads");
        }
        if args.gpu {
            bench(block_on(GpuBackend::new()).expect("GPU"), &args);
        } else {
            bench(CpuBackend, &args);
        }
    }
}

fn main() {
    #[cfg(not(target_arch = "wasm32"))]
    native::main();
}
