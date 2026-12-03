//! Node-API addon of webslm: the native engine for the `webslm` npm
//! package in Node (and Bun), instead of the WebAssembly build.
//!
//! Built with `cargo xtask build-native` into
//! `target/native/<platform>/webslm.node`. Each release attaches it to its
//! GitHub Release (`webslm-node-<version>-<platform>.node.gz`); `webslm` in
//! Node downloads the asset of its platform on first use, checks its SHA-256
//! against the `native-manifest.json` it ships, and loads it (or the file
//! `WEBSLM_NATIVE_PATH` names). The TypeScript engine drives it like the WebAssembly module (same options
//! as JSON, same descriptions, same error codes, through `webslm-bindings`),
//! with these differences:
//!
//! - models load from a checkpoint directory (the package's cache in Node
//!   holds Hub snapshots in the command-line tool's layout) and keep their
//!   converted weights next to it (`webslm_hub::QuantizedWeights`, the
//!   file the WebAssembly engine writes too);
//! - `device` is `auto`, `gpu` or `cpu` with the command-line tool's rules
//!   (`webslm_native`): Metal, Vulkan or DX12 through `wgpu`, the native
//!   CPU kernels (NEON, AVX2, AVX-512 VNNI) on every core otherwise;
//! - every call returns a promise: models run on threads of their own (see
//!   [`model`]), never on the JavaScript thread; tokens stream through a
//!   threadsafe function and a [`model::CancelToken`] stops a call.
//!
//! Text-to-image pipelines load as [`NativeImageModel`]s, on a thread of
//! their own too.
//!
//! Training runs in [`NativeTrainer`]s, each on a thread of its own as
//! well.
//!
//! Errors are JavaScript `Error`s named `"WebslmError"` with the stable
//! `code` of `webslm_bindings::error`.

use std::sync::OnceLock;

use napi_derive::napi;
use serde_json::{Value, json};

pub mod image;
pub mod model;
pub mod reply;
pub mod train;

pub use image::NativeImageModel;
pub use model::{CancelToken, NativeModel, NativeSession};
pub use train::NativeTrainer;

/// Version of the Rust engine, as declared in `Cargo.toml`: the platform
/// packages are published with the same version as `webslm`.
#[napi]
pub fn version() -> String {
    env!("CARGO_PKG_VERSION").to_owned()
}

/// `model_type` values of the architectures this build runs.
#[napi]
pub fn supported_model_types() -> Vec<String> {
    webslm_models::supported_model_types()
        .iter()
        .map(|s| (*s).to_owned())
        .collect()
}

/// `model_type` values of the encoders this build embeds with.
#[napi]
pub fn supported_encoder_types() -> Vec<String> {
    webslm_models::supported_encoder_types()
        .iter()
        .map(|s| (*s).to_owned())
        .collect()
}

/// The thread count chosen for the CPU kernels, once per process.
static THREADS: OnceLock<webslm_native::threads::ThreadChoice> = OnceLock::new();

/// Sizes the CPU thread pool the first time a model loads: `requested`
/// threads, else the available cores capped by the cgroup CPU quota. Later
/// calls keep the first choice (the pool is process-wide).
pub(crate) fn configure_threads(requested: Option<usize>) {
    THREADS.get_or_init(|| {
        let choice = webslm_native::threads::choose(requested);
        // Fails only when the pool already exists, with its own size.
        let _ = webslm_cpu::set_num_threads(choice.threads);
        webslm_native::threads::ThreadChoice {
            threads: webslm_cpu::num_threads(),
            reason: choice.reason,
        }
    });
}

/// How this build runs: `{ version, target, kernels, threads,
/// threadsReason? }` (`threads` is the pool size once a model loaded, else
/// what it would be).
#[napi(ts_return_type = "Record<string, unknown>")]
pub fn build_info() -> Value {
    let (threads, reason) = match THREADS.get() {
        Some(choice) => (choice.threads, Some(choice.reason.clone())),
        None => (webslm_native::threads::choose(None).threads, None),
    };
    json!({
        "version": version(),
        "target": format!("{}-{}", std::env::consts::ARCH, std::env::consts::OS),
        "kernels": webslm_cpu::Isa::default_for_process().name(),
        "threads": threads,
        "threadsReason": reason,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_matches_manifest() {
        assert_eq!(version(), env!("CARGO_PKG_VERSION"));
    }

    #[test]
    fn supports_the_engine_architectures() {
        assert_eq!(
            supported_model_types(),
            webslm_models::supported_model_types()
        );
    }

    #[test]
    fn build_info_names_the_kernels() {
        let info = build_info();
        assert!(info["kernels"].as_str().is_some_and(|k| !k.is_empty()));
        assert!(info["threads"].as_u64().is_some_and(|t| t >= 1));
    }
}
