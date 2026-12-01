//! `cargo xtask build-native [--release] [--target <triple>] [--zig <glibc>]`:
//! builds the Node-API addon (`crates/webslm-node`) and copies it into its
//! platform package, `packages/native/<platform>/webslm.<platform>.node`
//! (`@webslm/native-<platform>`, an optional dependency of `webslm`).
//!
//! `--zig 2.28` builds with `cargo zigbuild` against that glibc version, so
//! that a Linux gnu addon built on a recent runner loads on older
//! distributions (the release builds use it).
//!
//! Release builds use the `node` profile: the release profile (fat LTO, one
//! codegen unit) with unwinding panics, so that a panic on a model's thread
//! rejects the pending calls instead of aborting the Node process.
//!
//! Static musl targets link the C runtime dynamically
//! (`-C target-feature=-crt-static`): Node on Alpine is a dynamic musl
//! executable, and a static C runtime cannot be loaded into it.

use std::fs;
use std::path::PathBuf;
use std::process::Command;

use crate::{Result, workspace_root};

/// Targets with a platform package: `(rust target, npm platform)`.
pub const PLATFORMS: &[(&str, &str)] = &[
    ("aarch64-apple-darwin", "darwin-arm64"),
    ("x86_64-apple-darwin", "darwin-x64"),
    ("x86_64-unknown-linux-gnu", "linux-x64-gnu"),
    ("aarch64-unknown-linux-gnu", "linux-arm64-gnu"),
    ("x86_64-unknown-linux-musl", "linux-x64-musl"),
    ("aarch64-unknown-linux-musl", "linux-arm64-musl"),
    ("x86_64-pc-windows-msvc", "win32-x64-msvc"),
];

/// Options of `build-native`.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct BuildNative {
    pub release: bool,
    /// Rust target triple; the host's when absent.
    pub target: Option<String>,
    /// Build with `cargo zigbuild` against this glibc version (Linux gnu).
    pub zig_glibc: Option<String>,
}

pub fn parse_build_native(args: &[String]) -> Result<BuildNative> {
    let mut options = BuildNative::default();
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--release" => options.release = true,
            "--target" => {
                options.target = Some(it.next().ok_or("--target needs a target triple")?.clone());
            }
            "--zig" => {
                options.zig_glibc = Some(it.next().ok_or("--zig needs a glibc version")?.clone());
            }
            other => return Err(format!("unexpected argument `{other}` for build-native")),
        }
    }
    Ok(options)
}

/// The npm platform of a Rust target triple.
pub fn platform_of(target: &str) -> Result<&'static str> {
    PLATFORMS
        .iter()
        .find(|(triple, _)| *triple == target)
        .map(|(_, platform)| *platform)
        .ok_or_else(|| {
            let known: Vec<&str> = PLATFORMS.iter().map(|(t, _)| *t).collect();
            format!(
                "no platform package for {target} (known: {})",
                known.join(", ")
            )
        })
}

/// The file name of a `cdylib` named `name` on `target`.
fn library_file(name: &str, target: &str) -> String {
    if target.contains("windows") {
        format!("{name}.dll")
    } else if target.contains("apple") {
        format!("lib{name}.dylib")
    } else {
        format!("lib{name}.so")
    }
}

/// The host's target triple, from `rustc -vV`.
fn host_target() -> Result<String> {
    let output = Command::new("rustc")
        .arg("-vV")
        .output()
        .map_err(|e| format!("cannot run rustc: {e}"))?;
    String::from_utf8_lossy(&output.stdout)
        .lines()
        .find_map(|line| line.strip_prefix("host: "))
        .map(str::to_owned)
        .ok_or_else(|| "rustc -vV printed no host".to_owned())
}

pub fn build_native(options: BuildNative) -> Result {
    let root = workspace_root();
    let target = match options.target {
        Some(target) => target,
        None => host_target()?,
    };
    let platform = platform_of(&target)?;
    let profile = if options.release { "node" } else { "dev" };
    let mut cargo = Command::new(env_or("CARGO", "cargo"));
    cargo.current_dir(&root);
    match &options.zig_glibc {
        Some(glibc) => {
            if !target.ends_with("-linux-gnu") {
                return Err(format!(
                    "--zig sets a glibc version: {target} is not a Linux gnu target"
                ));
            }
            cargo
                .arg("zigbuild")
                .args(["--target", &format!("{target}.{glibc}")]);
        }
        None => {
            cargo.arg("build").args(["--target", &target]);
        }
    }
    cargo.args(["--locked", "-p", "webslm-node", "--profile", profile]);
    if target.ends_with("-musl") {
        let variable = format!(
            "CARGO_TARGET_{}_RUSTFLAGS",
            target.to_uppercase().replace('-', "_")
        );
        cargo.env(variable, "-C target-feature=-crt-static");
    }
    let status = cargo
        .status()
        .map_err(|e| format!("cannot run cargo: {e}"))?;
    if !status.success() {
        return Err(format!("cargo build -p webslm-node failed with {status}"));
    }
    let profile_dir = if options.release { "node" } else { "debug" };
    let built: PathBuf = root
        .join("target")
        .join(&target)
        .join(profile_dir)
        .join(library_file("webslm_node", &target));
    let package = root.join("packages/native").join(platform);
    if !package.join("package.json").is_file() {
        return Err(format!("{} has no package.json", package.display()));
    }
    let out = package.join(format!("webslm.{platform}.node"));
    fs::copy(&built, &out)
        .map_err(|e| format!("cannot copy {} to {}: {e}", built.display(), out.display()))?;
    println!("{} -> {}", built.display(), out.display());
    Ok(())
}

fn env_or(name: &str, default: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| default.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_arguments() {
        assert_eq!(parse_build_native(&[]).unwrap(), BuildNative::default());
        let args = ["--release", "--target", "x86_64-unknown-linux-musl"].map(String::from);
        let options = parse_build_native(&args).unwrap();
        assert!(options.release);
        assert_eq!(options.target.as_deref(), Some("x86_64-unknown-linux-musl"));
        let args = ["--zig", "2.28"].map(String::from);
        assert_eq!(
            parse_build_native(&args).unwrap().zig_glibc.as_deref(),
            Some("2.28")
        );
        assert!(parse_build_native(&["--target".to_owned()]).is_err());
        assert!(parse_build_native(&["--debug".to_owned()]).is_err());
    }

    #[test]
    fn every_target_has_a_package() {
        let root = workspace_root();
        for (target, platform) in PLATFORMS {
            assert_eq!(platform_of(target).unwrap(), *platform);
            let manifest = root
                .join("packages/native")
                .join(platform)
                .join("package.json");
            let text = fs::read_to_string(&manifest)
                .unwrap_or_else(|e| panic!("{}: {e}", manifest.display()));
            assert!(
                text.contains(&format!("\"name\": \"@webslm/native-{platform}\"")),
                "{platform}"
            );
            assert!(
                text.contains(&format!("\"main\": \"webslm.{platform}.node\"")),
                "{platform}"
            );
        }
        assert!(platform_of("riscv64gc-unknown-linux-gnu").is_err());
    }

    #[test]
    fn library_names() {
        assert_eq!(
            library_file("webslm_node", "aarch64-apple-darwin"),
            "libwebslm_node.dylib"
        );
        assert_eq!(
            library_file("webslm_node", "x86_64-unknown-linux-musl"),
            "libwebslm_node.so"
        );
        assert_eq!(
            library_file("webslm_node", "x86_64-pc-windows-msvc"),
            "webslm_node.dll"
        );
    }
}
