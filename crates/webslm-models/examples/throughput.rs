//! Prefill and decode throughput.
//!
//! ```sh
//! cargo run --release -p webslm-models --example throughput -- \
//!     [--backend cpu|gpu] [--format f32,q8_0,q4_k] [--prompt 256] [--decode 64] MODEL_DIR...
//! ```
//!
//! For each model and format: prefill of a `--prompt`-token prompt (taken
//! from the perplexity text), then `--decode` greedy steps, each one
//! picking the next token with `Backend::top_k` like `Session` does. One
//! untimed warm-up pass compiles the kernels. Prints a Markdown table.
//!
//! Native only: the GPU backend is not built for the wasm32 test targets.

#[cfg(not(target_arch = "wasm32"))]
mod native {
    use std::path::PathBuf;
    use std::time::Instant;

    use pollster::block_on;
    use webslm_core::{LocalDirSource, WeightFormat};
    use webslm_cpu::CpuBackend;
    use webslm_gpu::GpuBackend;
    use webslm_models::{LanguageModel, LoadOptions};
    use webslm_ops::Backend;

    struct Args {
        gpu: bool,
        formats: Vec<WeightFormat>,
        prompt: usize,
        decode: usize,
        /// Read every logit back at each step instead of the top-1 only.
        full_logits: bool,
        /// Feed the same token at every step and read only after the last one
        /// (GPU time without the per-token round trip).
        no_sync: bool,
        dirs: Vec<PathBuf>,
    }

    fn parse() -> Args {
        let mut args = Args {
            gpu: true,
            formats: vec![WeightFormat::F32, WeightFormat::Q8_0, WeightFormat::Q4_K],
            prompt: 256,
            decode: 64,
            full_logits: false,
            no_sync: false,
            dirs: Vec::new(),
        };
        let mut it = std::env::args().skip(1);
        while let Some(arg) = it.next() {
            match arg.as_str() {
                "--backend" => args.gpu = it.next().as_deref() != Some("cpu"),
                "--format" => {
                    args.formats = it
                        .next()
                        .unwrap_or_default()
                        .split(',')
                        .map(|f| f.parse().expect("format"))
                        .collect();
                }
                "--prompt" => {
                    args.prompt = it.next().and_then(|v| v.parse().ok()).expect("--prompt N")
                }
                "--decode" => {
                    args.decode = it.next().and_then(|v| v.parse().ok()).expect("--decode N")
                }
                "--full-logits" => args.full_logits = true,
                "--no-sync" => args.no_sync = true,
                _ => args.dirs.push(PathBuf::from(arg)),
            }
        }
        args
    }

    /// Runs one prefill and `decode` steps; returns (prefill s, decode s,
    /// seconds spent recording the decode steps on the host).
    fn pass<B: Backend>(
        lm: &LanguageModel<B>,
        prompt: &[u32],
        decode: usize,
        (full, no_sync): (bool, bool),
    ) -> (f64, f64, f64) {
        let model = &lm.model;
        let b = model.backend();
        let mut state = model.new_state().expect("state");
        let next = |logits: &B::Tensor| -> u32 {
            if full {
                webslm_core::sampling::argmax(&block_on(b.read(logits)).expect("read"))
            } else {
                block_on(b.top_k(logits, 1)).expect("top_k")[0][0].0
            }
        };
        let start = Instant::now();
        let logits = model
            .forward_tensor(&mut state, prompt, 0)
            .expect("prefill");
        let mut token = next(&logits);
        let prefill = start.elapsed().as_secs_f64();
        let start = Instant::now();
        let mut recording = 0.0;
        let mut last = None;
        for _ in 0..decode {
            let pos = state.len();
            let t = Instant::now();
            let logits = model
                .forward_tensor(&mut state, &[token], pos)
                .expect("decode");
            recording += t.elapsed().as_secs_f64();
            if no_sync {
                last = Some(logits);
            } else {
                token = next(&logits);
            }
        }
        if let Some(logits) = last {
            next(&logits);
        }
        (prefill, start.elapsed().as_secs_f64(), recording)
    }

    fn bench<B: Backend + Clone>(args: &Args, dir: &PathBuf, backend: B, text: &str) {
        let name = dir
            .file_name()
            .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
        for &format in &args.formats {
            let options = LoadOptions {
                weight_format: format,
                context_length: Some(args.prompt + args.decode + 8),
                ..LoadOptions::default()
            };
            let start = Instant::now();
            let lm = block_on(LanguageModel::load(
                LocalDirSource::new(dir),
                backend.clone(),
                &options,
            ))
            .expect("load");
            let load = start.elapsed().as_secs_f64();
            let ids = lm.tokenizer.encode(text, true).expect("encode");
            let prompt = &ids[..args.prompt.min(ids.len())];
            // Warm-up: compiles every kernel variant used below.
            let mode = (args.full_logits, args.no_sync);
            pass(&lm, &prompt[..prompt.len().min(16)], 4, mode);
            let (prefill, decode, recording) = pass(&lm, prompt, args.decode, mode);
            println!(
                "| {name} | {} | {format} | {:.0} | {:.1} | {:.2} | {load:.1} |",
                backend.name(),
                prompt.len() as f64 / prefill,
                args.decode as f64 / decode,
                recording * 1e3 / args.decode as f64,
            );
        }
    }

    pub fn main() {
        let args = parse();
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let text =
            std::fs::read_to_string(root.join("fixtures/perplexity/pride-and-prejudice.txt"))
                .expect("text");
        println!(
            "| model | backend | format | prefill tok/s | decode tok/s | host ms/token | load s |"
        );
        println!("| --- | --- | --- | --- | --- | --- | --- |");
        for dir in &args.dirs {
            if args.gpu {
                bench(&args, dir, block_on(GpuBackend::new()).expect("GPU"), &text);
            } else {
                bench(&args, dir, CpuBackend, &text);
            }
        }
    }
}

fn main() {
    #[cfg(not(target_arch = "wasm32"))]
    native::main();
}
