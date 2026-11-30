//! Build automation for webslm, run as `cargo xtask <command>`.
//!
//! Commands:
//!
//! - `build-wasm [--release]`: compiles `webslm-wasm` for
//!   `wasm32-unknown-unknown` (SIMD128 enabled by `.cargo/config.toml`), runs
//!   `wasm-bindgen --target web` into `packages/webslm/wasm/simd/`, and, for
//!   release builds, optimizes the module with `wasm-opt` when it is on PATH.
//! - `fixtures [--models a,b] [--download-only]`: runs
//!   `scripts/fixtures/make_fixtures.py` with `uv`, which downloads the
//!   reference checkpoints into `fixtures/cache/` and regenerates the golden
//!   outputs in `fixtures/golden/`.

use std::env;
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

type Result<T = ()> = std::result::Result<T, String>;

const WASM_TARGET: &str = "wasm32-unknown-unknown";
const WASM_CRATE: &str = "webslm-wasm";
const WASM_ARTIFACT: &str = "webslm_wasm";
const SIMD_OUT_DIR: &str = "packages/webslm/wasm/simd";
const FIXTURES_SCRIPT: &str = "scripts/fixtures/make_fixtures.py";

/// WebAssembly features the Rust target emits, passed to `wasm-opt` so it
/// validates and optimizes the module without stripping them.
const WASM_OPT_FEATURES: &[&str] = &[
    "--enable-simd",
    "--enable-bulk-memory",
    "--enable-sign-ext",
    "--enable-mutable-globals",
    "--enable-nontrapping-float-to-int",
    "--enable-reference-types",
    "--enable-multivalue",
];

const USAGE: &str = "\
Usage: cargo xtask <command>

Commands:
  build-wasm [--release]   Build webslm-wasm and generate JS bindings into packages/webslm/wasm/simd/
  fixtures [--models a,b] [--download-only]
                           Download reference checkpoints and regenerate golden outputs (needs uv)
  help                     Show this message";

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let result = match args.first().map(String::as_str) {
        Some("build-wasm") => parse_build_wasm(&args[1..]).and_then(build_wasm),
        Some("fixtures") => parse_fixtures(&args[1..]).and_then(|a| fixtures(&a)),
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

#[derive(Debug, PartialEq, Eq)]
struct BuildWasm {
    release: bool,
}

fn parse_build_wasm(args: &[String]) -> Result<BuildWasm> {
    let mut options = BuildWasm { release: false };
    for arg in args {
        match arg.as_str() {
            "--release" | "-r" => options.release = true,
            other => return Err(format!("unexpected argument `{other}` for build-wasm")),
        }
    }
    Ok(options)
}

fn build_wasm(options: BuildWasm) -> Result {
    let root = workspace_root();
    let profile = if options.release { "release" } else { "debug" };

    // 1. Compile the cdylib.
    let cargo = env::var("CARGO").unwrap_or_else(|_| "cargo".to_owned());
    let mut build = Command::new(cargo);
    build.current_dir(&root).args([
        "build",
        "--package",
        WASM_CRATE,
        "--lib",
        "--target",
        WASM_TARGET,
    ]);
    if options.release {
        build.arg("--release");
    }
    run(&mut build)?;

    let target_dir = env::var_os("CARGO_TARGET_DIR")
        .map(PathBuf::from)
        .map(|dir| {
            if dir.is_absolute() {
                dir
            } else {
                root.join(dir)
            }
        })
        .unwrap_or_else(|| root.join("target"));
    let wasm = target_dir
        .join(WASM_TARGET)
        .join(profile)
        .join(format!("{WASM_ARTIFACT}.wasm"));

    // 2. Generate the JS bindings with a CLI matching the crate version.
    check_wasm_bindgen_version(&root)?;
    let out_dir = root.join(SIMD_OUT_DIR);
    if out_dir.exists() {
        fs::remove_dir_all(&out_dir)
            .map_err(|e| format!("cannot clean {}: {e}", out_dir.display()))?;
    }
    let mut bindgen = Command::new("wasm-bindgen");
    bindgen
        .arg(&wasm)
        .args(["--target", "web", "--out-name", WASM_ARTIFACT, "--out-dir"])
        .arg(&out_dir);
    run(&mut bindgen)?;

    // 3. Optimize release builds when binaryen is available.
    if options.release {
        let module = out_dir.join(format!("{WASM_ARTIFACT}_bg.wasm"));
        let mut opt = Command::new("wasm-opt");
        opt.arg("-O3")
            .args(WASM_OPT_FEATURES)
            .arg(&module)
            .arg("-o")
            .arg(&module);
        match opt.status() {
            Ok(status) if status.success() => {}
            Ok(status) => return Err(format!("wasm-opt failed with {status}")),
            Err(e) if e.kind() == ErrorKind::NotFound => {
                println!("note: wasm-opt not found on PATH, skipping optimization");
            }
            Err(e) => return Err(format!("cannot run wasm-opt: {e}")),
        }
    }

    println!("wasm package written to {}", out_dir.display());
    Ok(())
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
fn check_wasm_bindgen_version(root: &Path) -> Result {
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
    fn parses_build_wasm_flags() {
        assert_eq!(parse_build_wasm(&[]), Ok(BuildWasm { release: false }));
        assert_eq!(
            parse_build_wasm(&["--release".to_owned()]),
            Ok(BuildWasm { release: true })
        );
        assert!(parse_build_wasm(&["--nope".to_owned()]).is_err());
    }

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
