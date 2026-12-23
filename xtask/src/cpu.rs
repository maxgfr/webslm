//! CPU kernel checks and benchmarks across native and wasm32 builds.
//!
//! wasm32 runs use the `wasm32-wasip1` target under Node's WASI
//! (`scripts/wasi/run.mjs`), so tests and the `bench` example read the
//! same checkpoints as native builds. Each wasm flavour builds into its own
//! target directory because the flavours differ only by `RUSTFLAGS`.

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::{Result, run, workspace_root};

const WASI_TARGET: &str = "wasm32-wasip1";
const WASI_RUNNER: &str = "scripts/wasi/run.mjs";
const BENCH_EXAMPLE: &str = "bench";

/// A WebAssembly build flavour.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Flavour {
    /// SIMD128.
    Simd,
    /// SIMD128 and relaxed SIMD.
    Relaxed,
}

impl Flavour {
    pub const ALL: [Self; 2] = [Self::Simd, Self::Relaxed];

    pub fn name(self) -> &'static str {
        match self {
            Self::Simd => "simd",
            Self::Relaxed => "relaxed",
        }
    }

    fn rustflags(self) -> &'static str {
        match self {
            Self::Simd => "-C target-feature=+simd128",
            Self::Relaxed => "-C target-feature=+simd128,+relaxed-simd",
        }
    }

    fn target_dir(self, root: &Path) -> PathBuf {
        target_dir(root).join(format!("wasi-{}", self.name()))
    }
}

fn target_dir(root: &Path) -> PathBuf {
    env::var_os("CARGO_TARGET_DIR")
        .map(PathBuf::from)
        .map(|dir| {
            if dir.is_absolute() {
                dir
            } else {
                root.join(dir)
            }
        })
        .unwrap_or_else(|| root.join("target"))
}

fn cargo(root: &Path) -> Command {
    let mut command = Command::new(env::var("CARGO").unwrap_or_else(|_| "cargo".to_owned()));
    command.current_dir(root);
    command
}

fn node_runner(root: &Path) -> String {
    format!("node --no-warnings {}", root.join(WASI_RUNNER).display())
}

/// `cargo xtask test-wasm`: the core, op, CPU kernel and model tests (golden
/// tests included when checkpoints are present) and the synthetic custom architecture's
/// parity test of every wasm flavour, under Node, in release mode; then the
/// core and model unit tests with overflow checks.
pub fn test_wasm(args: &[String]) -> Result {
    if let Some(arg) = args.first() {
        return Err(format!("unexpected argument `{arg}` for test-wasm"));
    }
    let root = workspace_root();
    for flavour in Flavour::ALL {
        println!("== wasm32 {} ==", flavour.name());
        let mut test = cargo(&root);
        test.args(["test", "--release", "--target", WASI_TARGET])
            .args([
                "-p",
                "webslm-core",
                "-p",
                "webslm-ops",
                "-p",
                "webslm-cpu",
                "-p",
                "webslm-models",
                "-p",
                "webslm-example-custom-architecture",
            ])
            .env("RUSTFLAGS", flavour.rustflags())
            .env("CARGO_TARGET_DIR", flavour.target_dir(&root))
            .env("CARGO_TARGET_WASM32_WASIP1_RUNNER", node_runner(&root));
        run(&mut test)?;
    }
    // Release builds wrap silently. Here a size that does not fit in the 32
    // bits of a wasm `usize` panics instead: the native tests cannot see it.
    println!("== wasm32 overflow checks ==");
    let flavour = Flavour::Simd;
    let mut test = cargo(&root);
    test.args(["test", "--lib", "--target", WASI_TARGET])
        .args(["-p", "webslm-core", "-p", "webslm-models"])
        .env("RUSTFLAGS", flavour.rustflags())
        .env("CARGO_TARGET_DIR", flavour.target_dir(&root))
        .env("CARGO_TARGET_WASM32_WASIP1_RUNNER", node_runner(&root));
    run(&mut test)
}

/// Builds the `bench` example natively (release) and returns its path.
fn build_native_bench(root: &Path) -> Result<PathBuf> {
    let mut build = cargo(root);
    build.args([
        "build",
        "--release",
        "-p",
        "webslm-models",
        "--example",
        BENCH_EXAMPLE,
    ]);
    run(&mut build)?;
    Ok(target_dir(root)
        .join("release/examples")
        .join(BENCH_EXAMPLE))
}

/// Builds the `bench` example for `wasm32-wasip1` in `flavour` and returns
/// the module path.
fn build_wasm_bench(root: &Path, flavour: Flavour) -> Result<PathBuf> {
    let mut build = cargo(root);
    build
        .args([
            "build",
            "--release",
            "-p",
            "webslm-models",
            "--example",
            BENCH_EXAMPLE,
        ])
        .args(["--target", WASI_TARGET])
        .env("RUSTFLAGS", flavour.rustflags())
        .env("CARGO_TARGET_DIR", flavour.target_dir(root));
    run(&mut build)?;
    Ok(flavour
        .target_dir(root)
        .join(WASI_TARGET)
        .join("release/examples")
        .join(format!("{BENCH_EXAMPLE}.wasm")))
}

/// A way to run the bench harness.
struct Runner {
    label: String,
    program: String,
    prefix: Vec<String>,
    extra: Vec<String>,
}

impl Runner {
    fn native(bench: &Path, kernels: Option<&str>) -> Self {
        Self {
            label: format!("native {}", kernels.unwrap_or("default")),
            program: bench.display().to_string(),
            prefix: Vec::new(),
            extra: kernels
                .map(|k| vec!["--kernels".to_owned(), k.to_owned()])
                .unwrap_or_default(),
        }
    }

    fn wasm(root: &Path, module: &Path, flavour: Flavour, kernels: Option<&str>) -> Self {
        Self {
            label: format!("wasm32 {} {}", flavour.name(), kernels.unwrap_or("default")),
            program: "node".to_owned(),
            prefix: vec![
                "--no-warnings".to_owned(),
                root.join(WASI_RUNNER).display().to_string(),
                module.display().to_string(),
            ],
            extra: kernels
                .map(|k| vec!["--kernels".to_owned(), k.to_owned()])
                .unwrap_or_default(),
        }
    }

    fn output(&self, args: &[String]) -> Result<String> {
        let output = Command::new(&self.program)
            .args(&self.prefix)
            .args(args)
            .args(&self.extra)
            .output()
            .map_err(|e| format!("cannot run {}: {e}", self.program))?;
        if !output.status.success() {
            return Err(format!(
                "{} {args:?} failed with {}:\n{}",
                self.label,
                output.status,
                String::from_utf8_lossy(&output.stderr)
            ));
        }
        Ok(String::from_utf8_lossy(&output.stdout).into_owned())
    }
}

/// The string value of `"key":"..."` in a JSON line.
fn json_str<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    let start = line.find(&format!("\"{key}\":\""))? + key.len() + 4;
    let end = line[start..].find('"')? + start;
    Some(&line[start..end])
}

/// The numeric value of `"key":...` in a JSON line.
fn json_num(line: &str, key: &str) -> Option<f64> {
    let start = line.find(&format!("\"{key}\":"))? + key.len() + 3;
    let end = line[start..]
        .find([',', '}'])
        .map_or(line.len(), |e| e + start);
    line[start..end].parse().ok()
}

/// Native kernel sets this machine supports, as `bench --kernels` names.
fn native_kernel_sets() -> Vec<&'static str> {
    let mut sets = vec!["scalar"];
    #[cfg(target_arch = "aarch64")]
    {
        sets.push("neon");
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            sets.push("neon-dotprod");
            if std::arch::is_aarch64_feature_detected!("i8mm") {
                sets.push("neon-i8mm");
            }
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            sets.push("avx2");
            if std::arch::is_x86_feature_detected!("avxvnni") {
                sets.push("avx-vnni");
            }
            if std::arch::is_x86_feature_detected!("avx512vnni")
                && std::arch::is_x86_feature_detected!("avx512vl")
                && std::arch::is_x86_feature_detected!("avx512bw")
            {
                sets.push("avx512-vnni");
            }
        }
    }
    sets
}

/// Largest difference from `transformers` allowed for deterministic f32
/// logits (issue #15).
const F32_REFERENCE_TOLERANCE: f64 = 5e-4;

/// `cargo xtask parity [--model smollm2]`: deterministic logits of every
/// native kernel set and every wasm flavour must be bit-identical, for f32,
/// q8 (quantized and f32 activations) and q4 weights, and f32 logits within 5e-4 of `transformers`.
pub fn parity(args: &[String]) -> Result {
    let mut model = "smollm2".to_owned();
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--model" => model = it.next().ok_or("--model needs a name")?.clone(),
            other => return Err(format!("unexpected argument `{other}` for parity")),
        }
    }
    let root = workspace_root();
    let golden = root.join("fixtures/golden").join(format!("{model}.json"));
    let repo = std::fs::read_to_string(&golden)
        .map_err(|e| format!("cannot read {}: {e}", golden.display()))?;
    let repo = json_str(&repo.replace([' ', '\n'], ""), "repo")
        .ok_or("golden file without a repo")?
        .replace('/', "__");
    let checkpoint = root.join("fixtures/cache").join(repo);
    if !checkpoint.join("config.json").exists() {
        return Err(format!(
            "{} is missing; run `cargo xtask fixtures --download-only`",
            checkpoint.display()
        ));
    }

    let native = build_native_bench(&root)?;
    let mut runners: Vec<Runner> = native_kernel_sets()
        .into_iter()
        .map(|k| Runner::native(&native, Some(k)))
        .collect();
    for flavour in Flavour::ALL {
        let module = build_wasm_bench(&root, flavour)?;
        runners.push(Runner::wasm(&root, &module, flavour, Some("scalar")));
        runners.push(Runner::wasm(&root, &module, flavour, None));
    }

    let mut failures = Vec::new();
    // q8 twice: quantized activations (integer kernels) and f32 activations
    // (the f32 kernels on dequantized weights).
    for (format, activations) in [
        ("f32", "quantized"),
        ("q8", "quantized"),
        ("q8", "f32"),
        ("q4", "quantized"),
    ] {
        let args: Vec<String> = [
            "logits",
            &checkpoint.display().to_string(),
            &golden.display().to_string(),
            "--format",
            format,
            "--activations",
            activations,
            "--deterministic",
        ]
        .iter()
        .map(|s| (*s).to_owned())
        .collect();
        let what = if activations == "f32" {
            format!("{format}+f32-activations")
        } else {
            format.to_owned()
        };
        let mut reference: Option<(String, String)> = None;
        for runner in &runners {
            let output = runner.output(&args)?;
            let mut hashes = String::new();
            for line in output.lines() {
                let case = json_str(line, "case").unwrap_or("?");
                let hash = json_str(line, "hash").unwrap_or("?");
                let diff = json_num(line, "max_abs_diff_top20").unwrap_or(f64::NAN);
                hashes.push_str(&format!("{case}={hash} "));
                println!(
                    "{what} {:<28} {case:<10} hash {hash} max|Δ| vs transformers {diff:.2e}",
                    runner.label
                );
                if format == "f32" && (diff.is_nan() || diff > F32_REFERENCE_TOLERANCE) {
                    failures.push(format!(
                        "{what} {} {case}: {diff:.2e} from transformers",
                        runner.label
                    ));
                }
            }
            match &reference {
                None => reference = Some((runner.label.clone(), hashes)),
                Some((label, expected)) if *expected != hashes => {
                    failures.push(format!("{what}: {} differs from {label}", runner.label))
                }
                Some(_) => {}
            }
        }
    }
    if failures.is_empty() {
        println!("parity: every build and kernel set produced bit-identical logits");
        Ok(())
    } else {
        Err(format!("parity failures:\n  {}", failures.join("\n  ")))
    }
}

/// `cargo xtask bench [--models a,b] [--formats f32,q8,q4] [--threads 1,4]
/// [--prefill N] [--decode N] [--no-wasm] [--speculative off,auto,mtp]
/// [--prefix-cache]`: decode and prefill tokens per second, natively for
/// each thread count and single-threaded for each wasm flavour under Node,
/// as Markdown tables. `--speculative` adds chat answers to the fixed
/// prompts of `fixtures/bench/prompts.json` (code edit, extraction,
/// free-form) in each speculative mode (`mtp` modes only for checkpoints
/// with a multi-token prediction head); `--prefix-cache` adds the
/// persistent prefix KV cache, cold and warm, on its long system prompt
/// (entries in files under the target directory). Both run the `chat`
/// command of the `bench` example.
pub fn bench(args: &[String]) -> Result {
    let mut models = vec![
        "HuggingFaceTB__SmolLM2-135M-Instruct".to_owned(),
        "HuggingFaceTB__SmolLM2-360M-Instruct".to_owned(),
        "LiquidAI__LFM2.5-350M".to_owned(),
        "Qwen__Qwen3-0.6B".to_owned(),
    ];
    let mut wasm_models = vec!["HuggingFaceTB__SmolLM2-135M-Instruct".to_owned()];
    let mut formats = vec!["f32".to_owned(), "q8".to_owned(), "q4".to_owned()];
    let mut threads = vec!["1".to_owned(), "4".to_owned()];
    let mut prefill = "128".to_owned();
    let mut decode = "64".to_owned();
    let mut wasm = true;
    let mut speculative: Vec<String> = Vec::new();
    let mut prefix_cache = false;
    let list = |v: Option<&String>, flag: &str| -> Result<Vec<String>> {
        Ok(v.ok_or(format!("{flag} needs a comma-separated list"))?
            .split(',')
            .map(str::to_owned)
            .collect())
    };
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--models" => models = list(it.next(), arg)?,
            "--wasm-models" => wasm_models = list(it.next(), arg)?,
            "--formats" => formats = list(it.next(), arg)?,
            "--threads" => threads = list(it.next(), arg)?,
            "--prefill" => prefill = it.next().ok_or("--prefill needs a number")?.clone(),
            "--decode" => decode = it.next().ok_or("--decode needs a number")?.clone(),
            "--no-wasm" => wasm = false,
            "--speculative" => speculative = list(it.next(), arg)?,
            "--prefix-cache" => prefix_cache = true,
            other => return Err(format!("unexpected argument `{other}` for bench")),
        }
    }
    let root = workspace_root();
    let cache = root.join("fixtures/cache");
    let native = build_native_bench(&root)?;
    let mut flavours = Vec::new();
    if wasm {
        for flavour in Flavour::ALL {
            flavours.push((flavour, build_wasm_bench(&root, flavour)?));
        }
    }

    let speed = |runner: &Runner, model: &str, format: &str, extra: &[&str]| -> Result<String> {
        let mut args: Vec<String> = [
            "speed",
            &cache.join(model).display().to_string(),
            "--format",
            format,
            "--prefill",
            &prefill,
            "--decode",
            &decode,
            "--runs",
            "2",
        ]
        .iter()
        .map(|s| (*s).to_owned())
        .collect();
        args.extend(extra.iter().map(|s| (*s).to_owned()));
        let line = runner.output(&args)?;
        let num = |key| json_num(&line, key).unwrap_or(f64::NAN);
        Ok(format!(
            "{} | {:.1} | {:.1}",
            json_str(&line, "kernels").unwrap_or("?"),
            num("prefill_tok_s"),
            num("decode_tok_s")
        ))
    };

    println!("\n### Native\n");
    println!("| model | format | threads | kernels | prefill tok/s | decode tok/s |");
    println!("| --- | --- | --- | --- | --- | --- |");
    let runner = Runner::native(&native, None);
    for model in &models {
        for format in &formats {
            for t in &threads {
                let cells = speed(&runner, model, format, &["--threads", t])?;
                println!(
                    "| {} | {format} | {t} | {cells} |",
                    model.replace("__", "/")
                );
            }
        }
    }
    if !flavours.is_empty() {
        println!("\n### wasm32 under Node, 1 thread\n");
        println!("| model | format | build | kernels | prefill tok/s | decode tok/s |");
        println!("| --- | --- | --- | --- | --- | --- |");
        for model in &wasm_models {
            for format in &formats {
                for (flavour, module) in &flavours {
                    let runner = Runner::wasm(&root, module, *flavour, None);
                    let cells = speed(&runner, model, format, &[])?;
                    println!(
                        "| {} | {format} | {} | {cells} |",
                        model.replace("__", "/"),
                        flavour.name()
                    );
                }
            }
        }
    }
    // Chat answers (the `chat` command): native runs at each thread count,
    // then the wasm flavours on one thread.
    let mut chat_runners: Vec<(String, Runner, Vec<String>)> = threads
        .iter()
        .map(|t| {
            (
                format!("native, {t} threads"),
                Runner::native(&native, None),
                vec!["--threads".to_owned(), t.clone()],
            )
        })
        .collect();
    for (flavour, module) in &flavours {
        chat_runners.push((
            format!("wasm32 {}, 1 thread", flavour.name()),
            Runner::wasm(&root, module, *flavour, None),
            Vec::new(),
        ));
    }
    let chat = |runner: &Runner, model: &str, format: &str, extra: &[String]| -> Result<String> {
        let mut args: Vec<String> = [
            "chat",
            &cache.join(model).display().to_string(),
            "--format",
            format,
            "--decode",
            &decode,
            "--runs",
            "3",
        ]
        .iter()
        .map(|s| (*s).to_owned())
        .collect();
        args.extend(extra.iter().cloned());
        runner.output(&args)
    };
    if !speculative.is_empty() {
        println!("\n### Speculative decoding\n");
        println!(
            "| model | format | runs on | prompt | mode | prefill tok/s | decode tok/s | accepted / drafted |"
        );
        println!("| --- | --- | --- | --- | --- | ---: | ---: | ---: |");
        for (label, runner, extra) in &chat_runners {
            let chat_models = if label.starts_with("wasm32") {
                &wasm_models
            } else {
                &models
            };
            for model in chat_models {
                let mtp_head = has_mtp_head(&cache.join(model));
                for format in &formats {
                    for prompt in ["code", "extract", "free"] {
                        for mode in &speculative {
                            if mode.starts_with("mtp") && !mtp_head {
                                continue;
                            }
                            let mut extra = extra.clone();
                            extra.extend(
                                ["--prompt", prompt, "--speculative", mode].map(str::to_owned),
                            );
                            let line = chat(runner, model, format, &extra)?;
                            let num = |key| json_num(&line, key).unwrap_or(f64::NAN);
                            println!(
                                "| {} | {format} | {label} | {prompt} | {mode} | {:.1} | {:.1} | {} / {} |",
                                model.replace("__", "/"),
                                num("prefill_tok_s"),
                                num("decode_tok_s"),
                                num("accepted"),
                                num("drafted"),
                            );
                        }
                    }
                }
            }
        }
    }
    if prefix_cache {
        let store = target_dir(&root).join("bench-prefix-kv");
        println!("\n### Prefix cache\n");
        println!(
            "| model | format | runs on | prompt tokens | restored | cold TTFT ms | warm TTFT ms | speed-up |"
        );
        println!("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |");
        for (label, runner, extra) in &chat_runners {
            let chat_models = if label.starts_with("wasm32") {
                &wasm_models
            } else {
                &models
            };
            for model in chat_models {
                for format in &formats {
                    let mut extra = extra.clone();
                    extra.extend(["--prefix-cache".to_owned(), store.display().to_string()]);
                    let line = chat(runner, model, format, &extra)?;
                    let num = |key| json_num(&line, key).unwrap_or(f64::NAN);
                    println!(
                        "| {} | {format} | {label} | {} | {} | {:.1} | {:.1} | {:.2}x |",
                        model.replace("__", "/"),
                        num("prompt_tokens"),
                        num("restored_tokens"),
                        num("cold_ttft_ms"),
                        num("warm_ttft_ms"),
                        num("cold_ttft_ms") / num("warm_ttft_ms"),
                    );
                }
            }
        }
        let _ = std::fs::remove_dir_all(&store);
    }
    match Command::new("llama-bench").arg("--help").output() {
        Ok(_) => println!(
            "\nllama-bench is installed: compare with \
             `llama-bench -m <model.gguf> -p {prefill} -n {decode} -t 1,4`"
        ),
        Err(_) => println!("\nllama-bench is not installed: no llama.cpp comparison"),
    }
    Ok(())
}

/// Whether a checkpoint ships a multi-token prediction head (Qwen3.5's
/// `mtp_num_hidden_layers` in `config.json`).
fn has_mtp_head(dir: &Path) -> bool {
    std::fs::read_to_string(dir.join("config.json"))
        .ok()
        .and_then(|config| json_num(&config.replace([' ', '\n'], ""), "mtp_num_hidden_layers"))
        .is_some_and(|layers| layers > 0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_json_fields() {
        let line = r#"{"case":"chat","hash":"00ff","max_abs_diff_top20":1.5e-5,"x":3}"#;
        assert_eq!(json_str(line, "case"), Some("chat"));
        assert_eq!(json_str(line, "hash"), Some("00ff"));
        assert_eq!(json_num(line, "max_abs_diff_top20"), Some(1.5e-5));
        assert_eq!(json_num(line, "x"), Some(3.0));
        assert_eq!(json_str(line, "missing"), None);
    }

    #[test]
    fn detects_mtp_heads() {
        let dir = std::env::temp_dir().join(format!("xtask-mtp-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("config.json"),
            "{\"text_config\": {\"mtp_num_hidden_layers\": 1}}",
        )
        .unwrap();
        assert!(has_mtp_head(&dir));
        std::fs::write(dir.join("config.json"), "{\"num_hidden_layers\": 30}").unwrap();
        assert!(!has_mtp_head(&dir));
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(!has_mtp_head(&dir));
    }

    #[test]
    fn flavours_have_distinct_flags() {
        assert_ne!(Flavour::Simd.rustflags(), Flavour::Relaxed.rustflags());
        assert!(Flavour::Relaxed.rustflags().contains("relaxed-simd"));
    }
}
