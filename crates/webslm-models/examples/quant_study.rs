//! Perplexity of weight formats, to choose the 4-bit format.
//!
//! ```sh
//! cargo run --release -p webslm-models --example quant_study -- \
//!     [--cpu] [--rmse] [--only f32,q4_k] [--window 512] [--windows N] [MODEL_DIR...]
//! ```
//!
//! Scores `fixtures/perplexity/pride-and-prejudice.txt` (chapters I to III
//! of Jane Austen's *Pride and Prejudice*, public domain, from Project
//! Gutenberg eBook #1342) in non-overlapping windows of 512 tokens, for
//! every format below, and prints a Markdown table: perplexity, its change
//! relative to f32, the mean KL divergence from the f32 model's next-token
//! distribution, and how often the most likely next token matches f32.
//! Runs on the GPU unless `--cpu` is given; without directories it uses
//! the golden-test checkpoints in `fixtures/cache/`.
//!
//! Formats: the storage formats (`q8_0`, `q4_0`, `q4_1`, `q4_k` and
//! `q4_0_16`, the group-16 variant of `q4_0`) and the group-16 variant of
//! `q4_1` (f16 scale and minimum per 16 values), simulated by quantizing and
//! dequantizing the weights at load time. The embedding and output matrices stay in `q8_0`
//! for every 4-bit variant.
//!
//! Native only: the GPU backend is not built for the wasm32 test targets.

#[cfg(not(target_arch = "wasm32"))]
mod native {
    use std::path::PathBuf;
    use std::rc::Rc;
    use std::time::Instant;

    use half::f16;
    use pollster::block_on;
    use webslm_core::{LocalDirSource, TensorTransform, WeightFormat};
    use webslm_cpu::CpuBackend;
    use webslm_gpu::GpuBackend;
    use webslm_models::{ForwardOptions, LanguageModel, LoadOptions, Logits};
    use webslm_ops::Backend;

    const WINDOW: usize = 512;

    /// Group-16 4-bit quantization, applied in f32 at load time (`asymmetric`:
    /// the `Q4_1` rule, otherwise the `Q4_0` rule, which `Q4_0_16` stores).
    struct Group16 {
        asymmetric: bool,
    }

    impl TensorTransform for Group16 {
        fn applies_to(&self, name: &str) -> bool {
            !name.contains("embed_tokens") && !name.contains("lm_head")
        }

        fn apply(
            &self,
            _name: &str,
            _rows: usize,
            cols: usize,
            values: &mut [f32],
        ) -> webslm_core::Result<()> {
            if !cols.is_multiple_of(16) {
                return Ok(());
            }
            for group in values.chunks_mut(16) {
                if self.asymmetric {
                    // Q4_1 rule: [min, max] in 15 steps, f16 scale and minimum.
                    let min = group.iter().fold(f32::MAX, |m, &v| m.min(v));
                    let max = group.iter().fold(f32::MIN, |m, &v| m.max(v));
                    let d = (max - min) / 15.0;
                    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
                    let (dh, mh) = (round_f16(d), round_f16(min));
                    for v in group.iter_mut() {
                        let q = (((*v - min) * id + 0.5) as u8).min(15);
                        *v = f32::from(q) * dh + mh;
                    }
                } else {
                    // Q4_0 rule: the largest magnitude maps to -8, f16 scale.
                    let mut amax = 0f32;
                    let mut max = 0f32;
                    for &v in group.iter() {
                        if amax < v.abs() {
                            amax = v.abs();
                            max = v;
                        }
                    }
                    let d = max / -8.0;
                    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
                    let dh = round_f16(d);
                    for v in group.iter_mut() {
                        let q = (*v * id + 8.5).clamp(0.0, 15.0) as u8;
                        *v = (f32::from(q) - 8.0) * dh;
                    }
                }
            }
            Ok(())
        }
    }

    fn round_f16(v: f32) -> f32 {
        f16::from_f32(v).to_f32()
    }

    struct Variant {
        name: &'static str,
        format: WeightFormat,
        transform: Option<Rc<dyn TensorTransform>>,
        /// Bits per weight of the layer matrices.
        bits: f32,
    }

    fn variants() -> Vec<Variant> {
        let real = |name, format, bits| Variant {
            name,
            format,
            transform: None,
            bits,
        };
        vec![
            real("f32", WeightFormat::F32, 32.0),
            real("q8_0", WeightFormat::Q8_0, 8.5),
            real("q4_0", WeightFormat::Q4_0, 4.5),
            real("q4_1", WeightFormat::Q4_1, 5.0),
            real("q4_k", WeightFormat::Q4_K, 4.5),
            real("q4_0_16", WeightFormat::Q4_0_16, 5.0),
            Variant {
                name: "q4_1/g16",
                format: WeightFormat::F32,
                transform: Some(Rc::new(Group16 { asymmetric: true })),
                bits: 6.0,
            },
        ]
    }

    /// Log-probabilities of the f32 model kept per position for the KL
    /// divergence: the most likely tokens, and the mass of all others.
    const KL_TOP: usize = 64;

    /// What scoring a text yields.
    struct Scored {
        ppl: f64,
        argmaxes: Vec<u32>,
        /// Per position: the `KL_TOP` largest log-probabilities, and the
        /// probability of every other token together.
        tops: Vec<(Vec<(u32, f64)>, f64)>,
    }

    /// Scores `ids` in windows of `size` tokens. With a `reference`, also
    /// returns the mean KL divergence from it (`KL(reference || self)`, over the
    /// reference's top tokens plus one bucket for the rest).
    fn score<B: Backend>(
        lm: &LanguageModel<B>,
        ids: &[u32],
        size: usize,
        windows: usize,
        reference: Option<&Scored>,
    ) -> (Scored, f64) {
        let vocab = lm.model.vocab_size();
        let mut nll = 0f64;
        let mut kl = 0f64;
        let mut out = Scored {
            ppl: 0.0,
            argmaxes: Vec::new(),
            tops: Vec::new(),
        };
        for window in ids.chunks(size).filter(|w| w.len() > 1).take(windows) {
            let mut state = lm.model.new_state_with_capacity(size).expect("state");
            let options = ForwardOptions {
                logits: Logits::All,
                hidden_states: Vec::new(),
            };
            let logits = block_on(lm.model.forward_with(&mut state, window, 0, &options))
                .expect("forward")
                .logits
                .expect("logits");
            for (t, row) in logits
                .chunks_exact(vocab)
                .enumerate()
                .take(window.len() - 1)
            {
                let max = row.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
                let lse = row
                    .iter()
                    .map(|&v| f64::from(v - max).exp())
                    .sum::<f64>()
                    .ln();
                let logp = |id: u32| f64::from(row[id as usize] - max) - lse;
                nll -= logp(window[t + 1]);
                let position = out.argmaxes.len();
                out.argmaxes.push(webslm_core::sampling::argmax(row));
                match reference {
                    Some(r) => {
                        let (top, rest) = &r.tops[position];
                        let mut covered = 0f64;
                        for &(id, lp) in top {
                            let q = logp(id);
                            kl += lp.exp() * (lp - q);
                            covered += q.exp();
                        }
                        let rest_q = (1.0 - covered).max(1e-12);
                        if *rest > 0.0 {
                            kl += rest * (rest / rest_q).ln();
                        }
                    }
                    None => {
                        let top: Vec<(u32, f64)> = webslm_ops::reference::top_k(row, vocab, KL_TOP)
                            .remove(0)
                            .into_iter()
                            .map(|(id, _)| (id, logp(id)))
                            .collect();
                        let rest = (1.0 - top.iter().map(|(_, lp)| lp.exp()).sum::<f64>()).max(0.0);
                        out.tops.push((top, rest));
                    }
                }
            }
        }
        let count = out.argmaxes.len() as f64;
        out.ppl = (nll / count).exp();
        (out, kl / count)
    }

    struct Args {
        cpu: bool,
        rmse: bool,
        only: Option<Vec<String>>,
        windows: usize,
        window: usize,
        dirs: Vec<PathBuf>,
    }

    fn run<B: Backend + Clone>(args: &Args, dir: &PathBuf, backend: B, text: &str) {
        let name = dir
            .file_name()
            .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
        let mut baseline: Option<Scored> = None;
        println!("\n### {name} ({})\n", backend.name());
        println!(
            "| format | bits/weight | perplexity | Δ vs f32 | KL vs f32 | top-1 = f32 | load s | score s |"
        );
        println!("| --- | --- | --- | --- | --- | --- | --- | --- |");
        for v in variants() {
            if args
                .only
                .as_ref()
                .is_some_and(|o| !o.iter().any(|n| n == v.name))
            {
                continue;
            }
            let options = LoadOptions {
                weight_format: v.format,
                embedding_format: v.transform.as_ref().map(|_| WeightFormat::Q8_0),
                context_length: Some(args.window),
                transform: v.transform.clone(),
                ..LoadOptions::default()
            };
            let start = Instant::now();
            let lm = block_on(LanguageModel::load(
                LocalDirSource::new(dir),
                backend.clone(),
                &options,
            ))
            .expect("load");
            let loaded = start.elapsed().as_secs_f64();
            let ids = lm.tokenizer.encode(text, true).expect("encode");
            let start = Instant::now();
            let (scored, kl) = score(&lm, &ids, args.window, args.windows, baseline.as_ref());
            let seconds = start.elapsed().as_secs_f64();
            drop(lm);
            let ppl = scored.ppl;
            let (delta, kl, agree) = match &baseline {
                Some(base) => {
                    let same = scored
                        .argmaxes
                        .iter()
                        .zip(&base.argmaxes)
                        .filter(|(a, b)| a == b)
                        .count();
                    (
                        format!("{:+.2}%", (ppl / base.ppl - 1.0) * 100.0),
                        format!("{kl:.4}"),
                        format!("{:.1}%", same as f64 * 100.0 / scored.argmaxes.len() as f64),
                    )
                }
                None => (
                    String::new(),
                    String::new(),
                    format!("({} tokens)", scored.argmaxes.len()),
                ),
            };
            println!(
                "| {} | {} | {ppl:.3} | {delta} | {kl} | {agree} | {loaded:.1} | {seconds:.1} |",
                v.name, v.bits
            );
            if baseline.is_none() {
                baseline = Some(scored);
            }
        }
    }

    pub fn main() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let text =
            std::fs::read_to_string(root.join("fixtures/perplexity/pride-and-prejudice.txt"))
                .expect("perplexity text");
        let mut args = Args {
            cpu: false,
            rmse: false,
            only: None,
            windows: usize::MAX,
            window: WINDOW,
            dirs: Vec::new(),
        };
        let mut it = std::env::args().skip(1);
        while let Some(arg) = it.next() {
            match arg.as_str() {
                "--cpu" => args.cpu = true,
                "--rmse" => args.rmse = true,
                "--only" => {
                    args.only = it.next().map(|v| v.split(',').map(str::to_owned).collect());
                }
                "--window" => {
                    args.window = it.next().and_then(|v| v.parse().ok()).expect("--window N")
                }
                "--windows" => {
                    args.windows = it.next().and_then(|v| v.parse().ok()).expect("--windows N")
                }
                _ => args.dirs.push(PathBuf::from(arg)),
            }
        }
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
            if args.rmse {
                rmse(dir);
            } else if args.cpu {
                run(&args, dir, CpuBackend, &text);
            } else {
                run(&args, dir, block_on(GpuBackend::new()).expect("GPU"), &text);
            }
        }
    }

    /// Relative RMS error of each real format on a few weight matrices
    /// (`--rmse`): how well each one reconstructs the weights, independently
    /// of the network.
    fn rmse(dir: &PathBuf) {
        use webslm_core::checkpoint::Checkpoint;
        let checkpoint = block_on(Checkpoint::open(LocalDirSource::new(dir))).expect("checkpoint");
        let mut names: Vec<&str> = checkpoint
            .tensor_names()
            .filter(|n| n.contains("layers.3.") && n.ends_with("proj.weight"))
            .collect();
        names.sort_unstable();
        println!("\n### {} (relative RMS error)\n", dir.display());
        println!("| tensor | q4_0 | q4_1 | q4_k | q8_0 |");
        println!("| --- | --- | --- | --- | --- |");
        for name in names {
            let info = checkpoint.require(name).expect("tensor");
            let (rows, cols) = (info.shape[0], info.shape[1..].iter().product::<usize>());
            let values = block_on(checkpoint.read_f32(name)).expect("read");
            let norm = (values.iter().map(|v| v * v).sum::<f32>() / values.len() as f32).sqrt();
            let row: Vec<String> = [
                WeightFormat::Q4_0,
                WeightFormat::Q4_1,
                WeightFormat::Q4_K,
                WeightFormat::Q8_0,
            ]
            .iter()
            .map(|&f| {
                let w =
                    webslm_core::HostWeight::from_f32(rows, cols, &values, f).expect("quantize");
                let back = w.dequantize();
                let se: f32 = values
                    .iter()
                    .zip(&back)
                    .map(|(a, b)| (a - b) * (a - b))
                    .sum();
                format!(
                    "{:.4} ({})",
                    (se / values.len() as f32).sqrt() / norm,
                    w.format()
                )
            })
            .collect();
            println!("| {name} | {} |", row.join(" | "));
        }
    }
}

fn main() {
    #[cfg(not(target_arch = "wasm32"))]
    native::main();
}
