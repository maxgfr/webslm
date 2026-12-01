//! `cargo xtask build-wasm`: the three WebAssembly builds of `webslm-wasm`.
//!
//! | flavour   | target features                                  | toolchain |
//! | --------- | ------------------------------------------------ | --------- |
//! | `simd`    | SIMD128                                          | pinned stable (`rust-toolchain.toml`) |
//! | `relaxed` | SIMD128, relaxed SIMD                            | pinned stable |
//! | `threads` | SIMD128, relaxed SIMD, atomics, bulk memory, shared memory; rayon on Web Workers (wasm-bindgen-rayon) | [`NIGHTLY`] with `-Z build-std` (the standard library must be rebuilt with atomics) |
//!
//! Each flavour is compiled into its own target directory, bound with
//! `wasm-bindgen --target web` into `packages/webslm/wasm/<flavour>/`, and,
//! for release builds, optimized with `wasm-opt` when it is on PATH. The
//! `webslm` package picks a flavour at run time.

use std::env;
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::{Result, check_wasm_bindgen_version, run, workspace_root};

const WASM_TARGET: &str = "wasm32-unknown-unknown";
const WASM_CRATE: &str = "webslm-wasm";
const WASM_ARTIFACT: &str = "webslm_wasm";
const WASM_MODULE: &str = "webslm_wasm_bg.wasm";
const OUT_ROOT: &str = "packages/webslm/wasm";

/// Nightly toolchain of the `threads` flavour, pinned so builds are
/// reproducible. Installed on first use (with `rust-src` and the wasm32
/// target) when missing.
pub const NIGHTLY: &str = "nightly-2026-11-25";

/// `--cfg` the workspace passes for wasm32 in `.cargo/config.toml`; repeated
/// here because `RUSTFLAGS` replaces the configured flags.
const GETRANDOM_CFG: &str = "--cfg getrandom_backend=\"wasm_js\"";

/// WebAssembly features every flavour emits, passed to `wasm-opt` so it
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

/// A WebAssembly build of the engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Flavour {
    Simd,
    Relaxed,
    Threads,
}

impl Flavour {
    pub const ALL: [Self; 3] = [Self::Simd, Self::Relaxed, Self::Threads];

    pub fn name(self) -> &'static str {
        match self {
            Self::Simd => "simd",
            Self::Relaxed => "relaxed",
            Self::Threads => "threads",
        }
    }

    fn parse(name: &str) -> Result<Self> {
        Self::ALL
            .into_iter()
            .find(|f| f.name() == name)
            .ok_or_else(|| format!("unknown flavour `{name}` (expected simd, relaxed or threads)"))
    }

    /// `RUSTFLAGS` of the flavour, or `None` to keep `.cargo/config.toml`'s.
    fn rustflags(self) -> Option<String> {
        match self {
            Self::Simd => None,
            Self::Relaxed => Some(format!(
                "-C target-feature=+simd128,+relaxed-simd {GETRANDOM_CFG}"
            )),
            // An imported shared memory (up to the 4 GiB a wasm32 module can
            // address) and the thread-local storage symbols wasm-bindgen's
            // thread support initializes in each worker.
            Self::Threads => Some(format!(
                "-C target-feature=+simd128,+relaxed-simd,+atomics,+bulk-memory,+mutable-globals \
                 -C link-arg=--shared-memory -C link-arg=--import-memory \
                 -C link-arg=--max-memory=4294967296 \
                 -C link-arg=--export=__wasm_init_tls -C link-arg=--export=__tls_size \
                 -C link-arg=--export=__tls_align -C link-arg=--export=__tls_base \
                 {GETRANDOM_CFG}"
            )),
        }
    }

    fn wasm_opt_features(self) -> Vec<&'static str> {
        let mut features = WASM_OPT_FEATURES.to_vec();
        if self != Self::Simd {
            features.push("--enable-relaxed-simd");
        }
        if self == Self::Threads {
            features.push("--enable-threads");
        }
        features
    }

    /// Target directory: the default one for `simd` (as before flavours
    /// existed), a separate one for the others since their flags differ.
    fn target_dir(self, root: &Path) -> PathBuf {
        let base = env::var_os("CARGO_TARGET_DIR")
            .map(PathBuf::from)
            .map(|dir| {
                if dir.is_absolute() {
                    dir
                } else {
                    root.join(dir)
                }
            })
            .unwrap_or_else(|| root.join("target"));
        match self {
            Self::Simd => base,
            other => base.join(format!("wasm-{}", other.name())),
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub struct BuildWasm {
    pub release: bool,
    pub flavours: Vec<Flavour>,
}

pub fn parse_build_wasm(args: &[String]) -> Result<BuildWasm> {
    let mut options = BuildWasm {
        release: false,
        flavours: Flavour::ALL.to_vec(),
    };
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--release" | "-r" => options.release = true,
            "--flavours" => {
                let list = it.next().ok_or("--flavours needs a comma-separated list")?;
                options.flavours = list.split(',').map(Flavour::parse).collect::<Result<_>>()?;
            }
            other => return Err(format!("unexpected argument `{other}` for build-wasm")),
        }
    }
    Ok(options)
}

pub fn build_wasm(options: BuildWasm) -> Result {
    let root = workspace_root();
    check_wasm_bindgen_version(&root)?;
    for &flavour in &options.flavours {
        println!("== wasm flavour {} ==", flavour.name());
        build_flavour(&root, flavour, options.release)?;
    }
    let absent: Vec<&str> = Flavour::ALL
        .into_iter()
        .filter(|f| {
            !root
                .join(OUT_ROOT)
                .join(f.name())
                .join(WASM_MODULE)
                .exists()
        })
        .map(Flavour::name)
        .collect();
    if !absent.is_empty() {
        println!(
            "note: not built: {}. `pnpm --filter webslm build` writes a placeholder for each \
             (the package compiles and bundles; the automatic choice skips them, asking for \
             one fails with UNSUPPORTED_DEVICE); packing or publishing the package needs all three.",
            absent.join(", ")
        );
    }
    Ok(())
}

fn build_flavour(root: &Path, flavour: Flavour, release: bool) -> Result {
    let profile = if release { "release" } else { "debug" };
    let target_dir = flavour.target_dir(root);

    // 1. Compile the cdylib.
    let mut build = if flavour == Flavour::Threads {
        ensure_nightly()?;
        let mut command = Command::new("rustup");
        command
            .args(["run", NIGHTLY, "cargo", "build"])
            .args(["-Z", "build-std=panic_abort,std"])
            .args(["--features", "threads"])
            // Let `rustup run` choose the toolchain, not the outer cargo.
            .env_remove("RUSTUP_TOOLCHAIN")
            .env_remove("RUSTC")
            .env_remove("CARGO");
        command
    } else {
        let mut command = Command::new(env::var("CARGO").unwrap_or_else(|_| "cargo".to_owned()));
        command.arg("build");
        command
    };
    build
        .current_dir(root)
        .args(["--package", WASM_CRATE, "--lib", "--target", WASM_TARGET])
        .env("CARGO_TARGET_DIR", &target_dir);
    if let Some(flags) = flavour.rustflags() {
        build.env("RUSTFLAGS", flags);
    }
    if release {
        build.arg("--release");
    }
    run(&mut build)?;
    let wasm = target_dir
        .join(WASM_TARGET)
        .join(profile)
        .join(format!("{WASM_ARTIFACT}.wasm"));

    // 2. Generate the JS bindings.
    let out_dir = root.join(OUT_ROOT).join(flavour.name());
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
    if flavour == Flavour::Threads {
        patch_worker_helpers(&out_dir)?;
    }

    // 3. Optimize release builds when binaryen is available.
    if release {
        let module = out_dir.join(format!("{WASM_ARTIFACT}_bg.wasm"));
        let mut opt = Command::new("wasm-opt");
        opt.arg("-O3")
            .args(flavour.wasm_opt_features())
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

/// Installs [`NIGHTLY`] with `rust-src` and the wasm32 target unless it is
/// already there.
fn ensure_nightly() -> Result {
    let installed = Command::new("rustup")
        .args(["run", NIGHTLY, "rustc", "--print", "sysroot"])
        .env_remove("RUSTUP_TOOLCHAIN")
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| PathBuf::from(String::from_utf8_lossy(&o.stdout).trim()));
    let ready = installed.is_some_and(|sysroot| {
        sysroot.join("lib/rustlib/src/rust/library").exists()
            && sysroot.join("lib/rustlib").join(WASM_TARGET).exists()
    });
    if ready {
        return Ok(());
    }
    println!("installing {NIGHTLY} (rust-src, {WASM_TARGET}) for the threads flavour");
    let mut install = Command::new("rustup");
    install
        .args(["toolchain", "install", NIGHTLY, "--profile", "minimal"])
        .args(["--component", "rust-src", "--target", WASM_TARGET])
        .env_remove("RUSTUP_TOOLCHAIN");
    run(&mut install)
}

/// Patches wasm-bindgen-rayon's worker script (see [`patch_worker_source`]).
fn patch_worker_helpers(out_dir: &Path) -> Result {
    let snippets = out_dir.join("snippets");
    let entries =
        fs::read_dir(&snippets).map_err(|e| format!("cannot read {}: {e}", snippets.display()))?;
    let mut patched = 0;
    for entry in entries.flatten() {
        let helpers = entry.path().join("src/workerHelpers.js");
        if !entry
            .file_name()
            .to_string_lossy()
            .starts_with("wasm-bindgen-rayon")
            || !helpers.exists()
        {
            continue;
        }
        let source = fs::read_to_string(&helpers)
            .map_err(|e| format!("cannot read {}: {e}", helpers.display()))?;
        let patched_source = patch_worker_source(&source)
            .map_err(|e| format!("{}: {e}; update patch_worker_source", helpers.display()))?;
        fs::write(&helpers, patched_source)
            .map_err(|e| format!("cannot write {}: {e}", helpers.display()))?;
        patched += 1;
    }
    if patched == 1 {
        Ok(())
    } else {
        Err(format!(
            "expected one wasm-bindgen-rayon worker script in {}, found {patched}",
            snippets.display()
        ))
    }
}

/// How wasm-bindgen-rayon's worker script starts each pool worker.
const WORKER_SPAWN: &str =
    "const worker = new Worker(new URL('./workerHelpers.js', import.meta.url), {
        type: 'module'
      });";

/// The spawn webslm does instead: `packages/webslm/src/pool.ts` registers the
/// function, which starts webslm's own `pool-worker.js`.
const WORKER_SPAWN_PATCHED: &str =
    "// webslm: pool workers run webslm's pool-worker.js (see pool.ts in the
      // webslm package): a worker script starting copies of itself cannot be
      // built by every bundler (Turbopack hangs on it).
      const worker = globalThis.__webslmStartPoolWorker();";

/// Patches wasm-bindgen-rayon's worker script:
///
/// - it imports the bindings as `'../../..'`, a directory, which bundlers
///   resolve through a `package.json` but Node's ES modules reject: point it
///   at the bindings file instead;
/// - it starts its pool workers as copies of itself, a worker referencing its
///   own module, which Turbopack cannot build: call the factory webslm
///   installs instead.
fn patch_worker_source(source: &str) -> Result<String> {
    // The crate ships the script with CRLF line endings.
    let source = source.replace("\r\n", "\n");
    let import = "import('../../..')";
    if !source.contains(import) {
        return Err(format!("no longer contains {import}"));
    }
    if !source.contains(WORKER_SPAWN) {
        return Err("no longer starts its workers as expected".to_owned());
    }
    Ok(source
        .replace(import, &format!("import('../../../{WASM_ARTIFACT}.js')"))
        .replace(WORKER_SPAWN, WORKER_SPAWN_PATCHED))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn parses_build_wasm_flags() {
        assert_eq!(
            parse_build_wasm(&[]),
            Ok(BuildWasm {
                release: false,
                flavours: Flavour::ALL.to_vec()
            })
        );
        assert_eq!(
            parse_build_wasm(&args(&["--release", "--flavours", "simd,threads"])),
            Ok(BuildWasm {
                release: true,
                flavours: vec![Flavour::Simd, Flavour::Threads]
            })
        );
        assert!(parse_build_wasm(&args(&["--nope"])).is_err());
        assert!(parse_build_wasm(&args(&["--flavours", "avx"])).is_err());
    }

    #[test]
    fn patches_the_worker_script() {
        let source = format!(
            "const pkg = await import('../../..');\n      {WORKER_SPAWN}\n      worker.postMessage(1);"
        );
        let patched = patch_worker_source(&source).unwrap();
        assert!(patched.contains(&format!("import('../../../{WASM_ARTIFACT}.js')")));
        // No worker script may start itself (Turbopack hangs).
        assert!(!patched.contains("new Worker"));
        assert!(patched.contains("const worker = globalThis.__webslmStartPoolWorker();"));
        assert!(patched.ends_with("worker.postMessage(1);"));
        let crlf = patch_worker_source(&source.replace('\n', "\r\n")).unwrap();
        assert_eq!(crlf, patched);
        assert!(patch_worker_source("import('../../..')").is_err());
        assert!(patch_worker_source(WORKER_SPAWN).is_err());
    }

    #[test]
    fn flavours_differ_in_features() {
        assert_eq!(Flavour::Simd.rustflags(), None);
        let relaxed = Flavour::Relaxed.rustflags().unwrap();
        assert!(relaxed.contains("+relaxed-simd") && relaxed.contains("getrandom_backend"));
        let threads = Flavour::Threads.rustflags().unwrap();
        assert!(threads.contains("+atomics") && threads.contains("--max-memory"));
        assert!(
            Flavour::Threads
                .wasm_opt_features()
                .contains(&"--enable-threads")
        );
        assert!(
            !Flavour::Simd
                .wasm_opt_features()
                .contains(&"--enable-relaxed-simd")
        );
    }
}
