//! Build automation for webslm, run as `cargo xtask <command>`.
//!
//! Commands:
//!
//! - `build-wasm [--release] [--flavours simd,relaxed,threads]`: compiles
//!   `webslm-wasm` for `wasm32-unknown-unknown` in each flavour (SIMD128;
//!   SIMD128 + relaxed SIMD; relaxed SIMD + threads on a pinned nightly), runs
//!   `wasm-bindgen --target web` into `packages/webslm/wasm/<flavour>/`, and,
//!   for release builds, optimizes the modules with `wasm-opt` when it is on
//!   PATH (see [`wasm`]).
//! - `fixtures [--models a,b] [--download-only]`: runs
//!   `scripts/fixtures/make_fixtures.py` with `uv`, which downloads the
//!   reference checkpoints into `fixtures/cache/` and regenerates the golden
//!   outputs in `fixtures/golden/`.
//! - `build-native [--release] [--target <triple>] [--zig <glibc>]`: builds the Node-API
//!   addon (`webslm-node`) into
//!   `target/native/<platform>/webslm.node` (see [`native`]).
//! - `test-wasm`, `parity`, `bench`: CPU kernel tests under Node, native /
//!   wasm32 bit-identity of deterministic logits, and throughput tables
//!   (see [`cpu`]).

use std::env;
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

mod cpu;
mod native;
mod wasm;

type Result<T = ()> = std::result::Result<T, String>;

const FIXTURES_SCRIPT: &str = "scripts/fixtures/make_fixtures.py";

const USAGE: &str = "\
Usage: cargo xtask <command>

Commands:
  build-wasm [--release] [--flavours simd,relaxed,threads]
                           Build webslm-wasm and generate JS bindings into packages/webslm/wasm/<flavour>/
  build-native [--release] [--target <triple>] [--zig <glibc>]
                           Build the Node-API addon into target/native/<platform>/webslm.node
  fixtures [--models a,b] [--download-only]
                           Download reference checkpoints and regenerate golden outputs (needs uv)
  test-wasm                Run the core, op, CPU and model tests for wasm32 (SIMD128 and relaxed SIMD) under Node
  parity [--model smollm2] Check that deterministic logits are bit-identical natively and in wasm32
  bench [--models a,b] [--formats f32,q8,q4] [--threads 1,4] [--no-wasm]
        [--speculative off,auto,mtp] [--prefix-cache]
                           Measure prefill and decode tokens/s natively and in wasm32 under Node,
                           speculative decoding on fixed chat prompts and the prefix KV cache
  help                     Show this message";

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let result = match args.first().map(String::as_str) {
        Some("build-wasm") => wasm::parse_build_wasm(&args[1..]).and_then(wasm::build_wasm),
        Some("build-native") => {
            native::parse_build_native(&args[1..]).and_then(native::build_native)
        }
        Some("fixtures") => parse_fixtures(&args[1..]).and_then(|a| fixtures(&a)),
        Some("test-wasm") => cpu::test_wasm(&args[1..]),
        Some("parity") => cpu::parity(&args[1..]),
        Some("bench") => cpu::bench(&args[1..]),
        Some("help" | "-h" | "--help") | None => {
            println!("{USAGE}");
            Ok(())
        }
        Some(other) => Err(format!("unknown command `{other}`\n\n{USAGE}")),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("error: {message}");
            ExitCode::FAILURE
        }
    }
}

/// Checks the `fixtures` arguments, which are forwarded to the script.
fn parse_fixtures(args: &[String]) -> Result<Vec<String>> {
    let mut forwarded = Vec::new();
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--download-only" => forwarded.push(arg.clone()),
            "--models" => {
                let models = it.next().ok_or("--models needs a comma-separated list")?;
                forwarded.extend(["--models".to_owned(), models.clone()]);
            }
            other => return Err(format!("unexpected argument `{other}` for fixtures")),
        }
    }
    Ok(forwarded)
}

/// Runs the fixture script with `uv run`, which installs its pinned
/// dependencies (CPU-only PyTorch, transformers) in an isolated environment.
fn fixtures(args: &[String]) -> Result {
    let root = workspace_root();
    let mut uv = Command::new("uv");
    uv.current_dir(&root)
        .arg("run")
        .arg(root.join(FIXTURES_SCRIPT))
        .args(args);
    match uv.status() {
        Ok(status) if status.success() => Ok(()),
        Ok(status) => Err(format!("{FIXTURES_SCRIPT} failed with {status}")),
        Err(e) if e.kind() == ErrorKind::NotFound => {
            Err("uv not found on PATH; install it from https://docs.astral.sh/uv/".to_owned())
        }
        Err(e) => Err(format!("cannot run uv: {e}")),
    }
}

/// Fails early with an actionable message when the `wasm-bindgen` CLI does
/// not match the `wasm-bindgen` crate locked in `Cargo.lock`.
pub(crate) fn check_wasm_bindgen_version(root: &Path) -> Result {
    let lock = fs::read_to_string(root.join("Cargo.lock"))
        .map_err(|e| format!("cannot read Cargo.lock: {e}"))?;
    let expected =
        locked_version(&lock, "wasm-bindgen").ok_or("wasm-bindgen is missing from Cargo.lock")?;

    let output = Command::new("wasm-bindgen")
        .arg("--version")
        .output()
        .map_err(|e| {
            format!(
                "cannot run wasm-bindgen ({e}); install it with \
                 `cargo install --locked wasm-bindgen-cli --version {expected}`"
            )
        })?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    let installed = stdout.split_whitespace().nth(1).unwrap_or_default();
    if installed != expected {
        return Err(format!(
            "wasm-bindgen CLI {installed} does not match the wasm-bindgen crate {expected}; \
             run `cargo install --locked wasm-bindgen-cli --version {expected}`"
        ));
    }
    Ok(())
}

/// Returns the version of `package` recorded in a `Cargo.lock` document.
fn locked_version<'a>(lock: &'a str, package: &str) -> Option<&'a str> {
    let name_line = format!("name = \"{package}\"");
    let mut lines = lock.lines();
    while let Some(line) = lines.next() {
        if line.trim() == name_line {
            return lines
                .next()?
                .trim()
                .strip_prefix("version = \"")?
                .strip_suffix('"');
        }
    }
    None
}

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("xtask lives one level below the workspace root")
        .to_path_buf()
}

fn run(command: &mut Command) -> Result {
    let status = command
        .status()
        .map_err(|e| format!("cannot run {command:?}: {e}"))?;
    if status.success() {
        Ok(())
    } else {
        Err(format!("{command:?} failed with {status}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_fixtures_flags() {
        let args = |list: &[&str]| list.iter().map(|s| (*s).to_owned()).collect::<Vec<_>>();
        assert_eq!(parse_fixtures(&[]), Ok(vec![]));
        assert_eq!(
            parse_fixtures(&args(&["--models", "smollm2", "--download-only"])),
            Ok(args(&["--models", "smollm2", "--download-only"]))
        );
        assert!(parse_fixtures(&args(&["--models"])).is_err());
        assert!(parse_fixtures(&args(&["--nope"])).is_err());
    }

    #[test]
    fn reads_locked_version() {
        let lock = r#"
[[package]]
name = "wasm-bindgen-macro"
version = "9.9.9"

[[package]]
name = "wasm-bindgen"
version = "0.2.128"
"#;
        assert_eq!(locked_version(lock, "wasm-bindgen"), Some("0.2.128"));
        assert_eq!(locked_version(lock, "serde"), None);
    }
}
