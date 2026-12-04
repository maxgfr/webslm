//! Accuracy, memory and decode speed of the KV cache types.
//!
//! ```sh
//! cargo run --release -p webslm-models --example kv_study -- \
//!     [--cpu] [--contexts 512,2048,8192] [--tail 128] [--only f32,int8,int4] \
//!     [--residual 128] [--text FILE] [--needle] [MODEL_DIR...]
//! ```
//!
//! For each model, context length `L` and KV cache type, prefills the first
//! `L - tail` tokens of a text in pieces of 512, then decodes the last
//! `tail` tokens one at a time, teacher-forced (each step is fed the text's
//! next token), as generation would. It prints a Markdown table comparing
//! the logits of those decode steps with the f32 cache's: the largest and
//! mean absolute difference, how often the most likely token matches, the
//! mean KL divergence `KL(f32 || type)` over the whole vocabulary, and the
//! perplexity of the text's tokens; then the KV cache bytes at `L`
//! positions, what one more position adds, and the decode speed of the
//! tail (tokens per second, logits read back every step).
//!
//! `--needle` runs a needle-in-a-haystack check instead: a passphrase
//! sentence inserted at 10%, 50% and 90% of `L - 64` tokens of the text,
//! followed by a question, answered greedily; the table says whether each
//! cache type's answer holds the passphrase.
//!
//! The text is `fixtures/perplexity/pride-and-prejudice.txt` (chapters I
//! to III, about 4,600 tokens) unless `--text` names another; a text
//! shorter than the context is repeated. Weights are Q8_0 (the default
//! load format). Runs on the GPU unless `--cpu` is given; without
//! directories it uses the golden-test checkpoints in `fixtures/cache/`.
//!
//! Native only: the GPU backend is not built for the wasm32 test targets.

#[cfg(not(target_arch = "wasm32"))]
mod native {
    use std::path::{Path, PathBuf};
    use std::time::Instant;

    use pollster::block_on;
    use webslm_core::LocalDirSource;
    use webslm_cpu::CpuBackend;
    use webslm_gpu::GpuBackend;
    use webslm_models::{KvCacheOptions, KvDtype, LanguageModel, LoadOptions};
    use webslm_ops::Backend;

    /// Tokens prefilled per forward pass.
    const PIECE: usize = 512;

    const PASSPHRASE: &str = "amber falcon 7342";

    struct Args {
        cpu: bool,
        contexts: Vec<usize>,
        tail: usize,
        only: Vec<KvDtype>,
        residual: usize,
        text: PathBuf,
        needle: bool,
        dirs: Vec<PathBuf>,
    }

    /// What decoding the tail with one cache type yields.
    struct Run {
        /// Logits of every tail step, `[tail, vocab]`.
        logits: Vec<f32>,
        kv_bytes: u64,
        kv_per_token: u64,
        tokens_per_second: f64,
    }

    fn load<B: Backend>(
        dir: &Path,
        backend: B,
        kv: KvCacheOptions,
        context: usize,
    ) -> LanguageModel<B> {
        let options = LoadOptions {
            context_length: Some(context),
            kv_cache: kv,
            ..LoadOptions::default()
        };
        block_on(LanguageModel::load(
            LocalDirSource::new(dir),
            backend,
            &options,
        ))
        .expect("load")
    }

    /// Prefills `ids` in pieces of [`PIECE`] tokens, returning the last
    /// logits.
    fn prefill<B: Backend>(
        lm: &LanguageModel<B>,
        state: &mut webslm_models::State<B>,
        ids: &[u32],
    ) -> Vec<f32> {
        let mut logits = Vec::new();
        for (i, piece) in ids.chunks(PIECE).enumerate() {
            logits = block_on(lm.model.forward(state, piece, i * PIECE)).expect("prefill");
        }
        logits
    }

    fn decode_tail<B: Backend>(lm: &LanguageModel<B>, ids: &[u32], tail: usize) -> Run {
        let mut state = lm.model.new_state().expect("state");
        let split = ids.len() - tail;
        prefill(lm, &mut state, &ids[..split]);
        let mut logits = Vec::with_capacity(tail * lm.model.vocab_size());
        let start = Instant::now();
        for (i, &id) in ids.iter().enumerate().skip(split) {
            logits.extend(block_on(lm.model.forward(&mut state, &[id], i)).expect("decode"));
        }
        let seconds = start.elapsed().as_secs_f64();
        Run {
            logits,
            kv_bytes: lm.model.state_kv_bytes(&state).unwrap_or(0),
            kv_per_token: lm.model.memory_report().estimate.kv_per_token,
            tokens_per_second: tail as f64 / seconds,
        }
    }

    /// Log-softmax of one row of logits, in f64.
    fn log_softmax(row: &[f32]) -> Vec<f64> {
        let max = row.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
        let lse = row
            .iter()
            .map(|&v| f64::from(v - max).exp())
            .sum::<f64>()
            .ln();
        row.iter().map(|&v| f64::from(v - max) - lse).collect()
    }

    fn argmax(row: &[f32]) -> usize {
        webslm_core::sampling::argmax(row) as usize
    }

    /// The first `n` tokens of the text, repeated as needed.
    fn text_ids<B: Backend>(lm: &LanguageModel<B>, text: &str, n: usize) -> Vec<u32> {
        let mut ids = lm.tokenizer.encode(text, true).expect("encode");
        let body = lm.tokenizer.encode(text, false).expect("encode");
        while ids.len() < n {
            ids.extend_from_slice(&body);
        }
        ids.truncate(n);
        ids
    }

    fn name(dir: &Path) -> String {
        dir.file_name()
            .map_or_else(String::new, |n| n.to_string_lossy().into_owned())
    }

    fn mb(bytes: u64) -> String {
        format!("{:.1}", bytes as f64 / 1e6)
    }

    fn study<B: Backend + Clone>(args: &Args, dir: &Path, backend: B, text: &str) {
        println!("\n### {} ({})\n", name(dir), backend.name());
        println!(
            "| context | KV | max abs | mean abs | top-1 = f32 | KL vs f32 | perplexity | KV MB | KV bytes/token | decode tok/s |"
        );
        println!("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |");
        for &context in &args.contexts {
            let tail = args.tail.min(context - 1);
            let mut reference: Option<Run> = None;
            let mut ids = Vec::new();
            for &dtype in &args.only {
                let kv = KvCacheOptions {
                    dtype,
                    residual: args.residual,
                };
                let lm = load(dir, backend.clone(), kv, context);
                if ids.is_empty() {
                    ids = text_ids(&lm, text, context);
                }
                let vocab = lm.model.vocab_size();
                let run = decode_tail(&lm, &ids, tail);
                drop(lm);
                // Perplexity of the tail's next tokens (the last step
                // predicts past the text).
                let mut nll = 0f64;
                for (t, row) in run.logits.chunks_exact(vocab).take(tail - 1).enumerate() {
                    let next = ids[context - tail + t + 1] as usize;
                    nll -= log_softmax(row)[next];
                }
                let ppl = (nll / (tail - 1) as f64).exp();
                let (max_abs, mean_abs, agree, kl) = match &reference {
                    None => (0f32, 0f64, tail, 0f64),
                    Some(r) => {
                        let mut max_abs = 0f32;
                        let mut sum = 0f64;
                        for (a, b) in run.logits.iter().zip(&r.logits) {
                            max_abs = max_abs.max((a - b).abs());
                            sum += f64::from((a - b).abs());
                        }
                        let mut agree = 0;
                        let mut kl = 0f64;
                        for (row, base) in run
                            .logits
                            .chunks_exact(vocab)
                            .zip(r.logits.chunks_exact(vocab))
                        {
                            agree += usize::from(argmax(row) == argmax(base));
                            let (p, q) = (log_softmax(base), log_softmax(row));
                            kl += p
                                .iter()
                                .zip(&q)
                                .map(|(lp, lq)| lp.exp() * (lp - lq))
                                .sum::<f64>();
                        }
                        (
                            max_abs,
                            sum / run.logits.len() as f64,
                            agree,
                            kl / tail as f64,
                        )
                    }
                };
                println!(
                    "| {context} | {dtype} | {max_abs:.3} | {mean_abs:.4} | {:.1}% | {kl:.5} | {ppl:.3} | {} | {} | {:.1} |",
                    agree as f64 * 100.0 / tail as f64,
                    mb(run.kv_bytes),
                    run.kv_per_token,
                    run.tokens_per_second
                );
                if reference.is_none() {
                    reference = Some(run);
                }
            }
        }
    }

    fn needle<B: Backend + Clone>(args: &Args, dir: &Path, backend: B, text: &str) {
        println!("\n### {} needle ({})\n", name(dir), backend.name());
        println!("| context | depth | KV | answer | found |");
        println!("| --- | --- | --- | --- | --- |");
        for &context in &args.contexts {
            for depth in [0.1, 0.5, 0.9] {
                for &dtype in &args.only {
                    let kv = KvCacheOptions {
                        dtype,
                        residual: args.residual,
                    };
                    let lm = load(dir, backend.clone(), kv, context);
                    let piece = |s: &str| lm.tokenizer.encode(s, false).expect("encode");
                    let needle = piece(&format!(
                        "\n\nThe secret passphrase is \"{PASSPHRASE}\". Remember it.\n\n"
                    ));
                    let question = piece(
                        "\n\nQuestion: what is the secret passphrase mentioned in the text above?\nAnswer: the secret passphrase is \"",
                    );
                    let room = context - 32 - needle.len() - question.len();
                    let filler = text_ids(&lm, text, room);
                    let at = (room as f64 * depth) as usize;
                    let mut ids = filler[..at].to_vec();
                    ids.extend(&needle);
                    ids.extend(&filler[at..]);
                    ids.extend(&question);
                    let mut state = lm.model.new_state().expect("state");
                    let mut logits = prefill(&lm, &mut state, &ids);
                    let mut answer = Vec::new();
                    for i in 0..12 {
                        let id = argmax(&logits) as u32;
                        answer.push(id);
                        logits = block_on(lm.model.forward(&mut state, &[id], ids.len() + i))
                            .expect("decode");
                    }
                    let answer = lm.tokenizer.decode(&answer, true).expect("decode");
                    let answer = answer.split('"').next().unwrap_or("").to_owned();
                    let found = answer.to_lowercase().contains(PASSPHRASE);
                    println!(
                        "| {context} | {:.0}% | {dtype} | {} | {} |",
                        depth * 100.0,
                        answer.replace('|', "/").replace('\n', " "),
                        if found { "yes" } else { "no" }
                    );
                }
            }
        }
    }

    pub fn main() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let mut args = Args {
            cpu: false,
            contexts: vec![512, 2048],
            tail: 128,
            only: vec![KvDtype::F32, KvDtype::Int8, KvDtype::Int4],
            residual: KvCacheOptions::default().residual,
            text: root.join("fixtures/perplexity/pride-and-prejudice.txt"),
            needle: false,
            dirs: Vec::new(),
        };
        let mut it = std::env::args().skip(1);
        let list = |v: Option<String>| -> Vec<String> {
            v.map(|v| v.split(',').map(str::to_owned).collect())
                .unwrap_or_default()
        };
        while let Some(arg) = it.next() {
            match arg.as_str() {
                "--cpu" => args.cpu = true,
                "--needle" => args.needle = true,
                "--contexts" => {
                    args.contexts = list(it.next())
                        .iter()
                        .map(|v| v.parse().expect("--contexts N,N"))
                        .collect();
                }
                "--only" => {
                    args.only = list(it.next())
                        .iter()
                        .map(|v| v.parse().expect("--only f32,int8,int4"))
                        .collect();
                }
                "--tail" => args.tail = it.next().and_then(|v| v.parse().ok()).expect("--tail N"),
                "--residual" => {
                    args.residual = it
                        .next()
                        .and_then(|v| v.parse().ok())
                        .expect("--residual N");
                }
                "--text" => args.text = PathBuf::from(it.next().expect("--text FILE")),
                _ => args.dirs.push(PathBuf::from(arg)),
            }
        }
        let text = std::fs::read_to_string(&args.text).expect("text");
        if args.dirs.is_empty() {
            for repo in [
                "HuggingFaceTB__SmolLM2-135M-Instruct",
                "Qwen__Qwen3-0.6B",
                "LiquidAI__LFM2.5-350M",
            ] {
                args.dirs.push(root.join("fixtures/cache").join(repo));
            }
        }
        for dir in &args.dirs {
            match (args.cpu, args.needle) {
                (true, false) => study(&args, dir, CpuBackend, &text),
                (true, true) => needle(&args, dir, CpuBackend, &text),
                (false, needle_mode) => {
                    let gpu = block_on(GpuBackend::new()).expect("GPU");
                    if needle_mode {
                        needle(&args, dir, gpu, &text);
                    } else {
                        study(&args, dir, gpu, &text);
                    }
                }
            }
        }
    }
}

fn main() {
    #[cfg(not(target_arch = "wasm32"))]
    native::main();
}
