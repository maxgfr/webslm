//! JavaScript bindings for webslm.
//!
//! Built with `cargo xtask build-wasm`, which runs `wasm-bindgen --target web`
//! into `packages/webslm/wasm/simd/`. The `webslm` npm package wraps these
//! exports in a worker and a typed API; they are not meant to be used
//! directly.
//!
//! - [`JsSource`]: checkpoint files served by a JavaScript function
//!   `(path, start?, end?) => Promise<Uint8Array>`;
//! - [`WasmModel`]: a loaded model (`load`, `info`, `chat`, `generate`,
//!   `tokenize`, `detokenize`, `renderChat`, `createSession`);
//! - [`WasmSession`]: an independent KV cache with low-level `score` and
//!   `step` returning logits and hidden states as `Float32Array`s;
//! - [`WasmImageModel`]: a text-to-image pipeline (`load`, `info`,
//!   `generate` returning RGBA pixels);
//! - [`WasmTrainer`]: on-device training of a llama-like model (`load`,
//!   `addGroup`, `addExample`, `commit`, `step`, `files` returning a PEFT
//!   adapter);
//! - [`Sha256Hasher`]: incremental SHA-256, used to hash downloaded files;
//! - [`version`], [`supported_model_types`], [`supported_encoder_types`],
//!   [`supported_speech_types`], [`parse_safetensors_header`].
//!
//! Errors are JavaScript `Error`s named `"WebslmError"` with a stable
//! `code` (see [`error`]). Options, error codes, model descriptions and the
//! generation loop are shared with the Node-API addon (`webslm-node`)
//! through `webslm-bindings`.

use serde::Serialize;
use sha2::{Digest, Sha256};
use wasm_bindgen::prelude::*;
use webslm_core::SafetensorsHeader;

pub mod image;
pub mod model;
mod prefix_store;
pub mod source;
pub mod train;
pub mod weight_cache;

/// Option parsing and error codes, shared with the Node-API addon.
pub use webslm_bindings::{error, options};

pub use image::WasmImageModel;
pub use model::{WasmModel, WasmSession};
pub use source::JsSource;
pub use train::WasmTrainer;
pub use weight_cache::JsWeightCache;

/// `model_type` values of the architectures this build runs: text models
/// and vision-language models.
pub const SUPPORTED_MODEL_TYPES: &[&str] = &[
    "llama",
    "mistral",
    "qwen2",
    "qwen3",
    "lfm2",
    "lfm3",
    "qwen3_5",
    "qwen3_5_text",
    "idefics3",
    "smolvlm",
    "lfm2_vl",
];

/// Gives speculative decoding a clock (`performance.now()`, else
/// `Date.now()`) to measure its passes with: `std::time::Instant` does not
/// exist on this target.
pub(crate) fn install_clock() {
    fn now() -> f64 {
        let global = js_sys::global();
        js_sys::Reflect::get(&global, &JsValue::from_str("performance"))
            .ok()
            .filter(|p| p.is_object())
            .and_then(|performance| {
                let now: js_sys::Function =
                    js_sys::Reflect::get(&performance, &JsValue::from_str("now"))
                        .ok()?
                        .dyn_into()
                        .ok()?;
                now.call0(&performance).ok()?.as_f64()
            })
            .unwrap_or_else(js_sys::Date::now)
    }
    webslm_models::speculative::set_clock(now);
}

/// Version of the Rust engine, as declared in `Cargo.toml`.
#[wasm_bindgen]
pub fn version() -> String {
    env!("CARGO_PKG_VERSION").to_owned()
}

/// How this module was built: `{ flavour, kernels, threads }`. `flavour`
/// is `"simd"`, `"relaxed"` (SIMD128 and relaxed SIMD) or `"threads"`
/// (relaxed SIMD with atomics and a Web Worker pool); `kernels` the CPU
/// kernel set; `threads` the size of the pool (1 until `startThreadPool`).
#[wasm_bindgen(js_name = buildInfo)]
pub fn build_info() -> Result<JsValue, JsError> {
    #[derive(Serialize)]
    struct BuildInfo {
        flavour: &'static str,
        kernels: &'static str,
        threads: usize,
    }
    let flavour = if cfg!(feature = "threads") {
        "threads"
    } else if webslm_cpu::relaxed_simd_enabled() {
        "relaxed"
    } else {
        "simd"
    };
    let info = BuildInfo {
        flavour,
        kernels: webslm_cpu::Isa::default_for_process().name(),
        threads: webslm_cpu::num_threads(),
    };
    Ok(info.serialize(&serde_wasm_bindgen::Serializer::json_compatible())?)
}

/// Starts a pool of `threads` Web Workers sharing this module's memory and
/// makes the CPU kernels split their work across it (the `threads` build
/// only). Must run in a worker (or Node), before any model runs.
#[cfg(feature = "threads")]
#[wasm_bindgen(js_name = startThreadPool)]
pub async fn start_thread_pool(threads: usize) -> Result<(), JsValue> {
    let threads = threads.max(1);
    wasm_bindgen_futures::JsFuture::from(wasm_bindgen_rayon::init_thread_pool(threads)).await?;
    webslm_cpu::set_wasm_threads(threads);
    Ok(())
}

/// `model_type` values (from `config.json`) of the architectures this build
/// can run.
#[wasm_bindgen(js_name = supportedModelTypes)]
pub fn supported_model_types() -> Vec<String> {
    SUPPORTED_MODEL_TYPES
        .iter()
        .map(|s| (*s).to_owned())
        .collect()
}

/// `model_type` values of the encoders this build embeds with (models
/// whose `WasmModel` answers `embed`).
#[wasm_bindgen(js_name = supportedEncoderTypes)]
pub fn supported_encoder_types() -> Vec<String> {
    webslm_models::supported_encoder_types()
        .iter()
        .map(|s| (*s).to_owned())
        .collect()
}

/// `model_type` values of the speech recognition models this build runs
/// (models whose `WasmModel` answers `transcribe`).
#[wasm_bindgen(js_name = supportedSpeechTypes)]
pub fn supported_speech_types() -> Vec<String> {
    webslm_models::supported_speech_types()
        .iter()
        .map(|s| (*s).to_owned())
        .collect()
}

/// Parses the header of a safetensors file.
///
/// `bytes` must hold at least the 8-byte length prefix and the whole JSON
/// header. Returns a plain object
/// `{ headerLen, dataStart, tensors: { [name]: { name, dtype, shape, dataOffsets } } }`
/// and throws an `Error` if the header is malformed.
#[wasm_bindgen(js_name = parseSafetensorsHeader)]
pub fn parse_safetensors_header(bytes: &[u8]) -> Result<JsValue, JsError> {
    let header = SafetensorsHeader::parse(bytes)?;
    // `json_compatible` maps Rust maps to plain JS objects and u64 to numbers.
    Ok(header.serialize(&serde_wasm_bindgen::Serializer::json_compatible())?)
}

/// Incremental SHA-256.
#[wasm_bindgen]
#[derive(Default)]
pub struct Sha256Hasher(Sha256);

#[wasm_bindgen]
impl Sha256Hasher {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Sha256Hasher {
        Sha256Hasher(Sha256::new())
    }

    /// Feeds bytes.
    pub fn update(&mut self, bytes: &[u8]) {
        self.0.update(bytes);
    }

    /// Lowercase hex digest of everything fed so far; resets the hasher.
    pub fn finish(&mut self) -> String {
        let digest = std::mem::take(&mut self.0).finalize();
        digest.iter().map(|b| format!("{b:02x}")).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use webslm_models::Architecture;

    #[test]
    fn version_matches_manifest() {
        assert_eq!(version(), env!("CARGO_PKG_VERSION"));
    }

    #[test]
    fn supported_model_types_are_implemented_architectures() {
        for model_type in SUPPORTED_MODEL_TYPES {
            let arch = Architecture::from_model_type(model_type)
                .unwrap_or_else(|| panic!("{model_type} is not a known architecture"));
            assert!(arch.is_implemented(), "{model_type}");
        }
        assert_eq!(supported_model_types().len(), SUPPORTED_MODEL_TYPES.len());
        assert_eq!(
            SUPPORTED_MODEL_TYPES,
            webslm_models::supported_model_types()
        );
    }

    #[test]
    fn hashes_incrementally() {
        let mut hasher = Sha256Hasher::new();
        hasher.update(b"a");
        hasher.update(b"bc");
        assert_eq!(
            hasher.finish(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        // Reset after finish: the digest of nothing.
        assert_eq!(
            hasher.finish(),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
    }
}
