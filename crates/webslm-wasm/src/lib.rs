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
//! - [`Sha256Hasher`]: incremental SHA-256, used to hash downloaded files;
//! - [`version`], [`supported_model_types`], [`parse_safetensors_header`].
//!
//! Errors are JavaScript `Error`s named `"WebslmError"` with a stable
//! `code` (see [`error`]).

use serde::Serialize;
use sha2::{Digest, Sha256};
use wasm_bindgen::prelude::*;
use webslm_core::SafetensorsHeader;

pub mod error;
pub mod model;
pub mod options;
pub mod source;

pub use model::{WasmModel, WasmSession};
pub use source::JsSource;

/// `model_type` values of the text architectures this build runs.
pub const SUPPORTED_MODEL_TYPES: &[&str] = &["llama", "mistral", "qwen2", "qwen3", "lfm2"];

/// Version of the Rust engine, as declared in `Cargo.toml`.
#[wasm_bindgen]
pub fn version() -> String {
    env!("CARGO_PKG_VERSION").to_owned()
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
    fn supported_model_types_are_text_architectures() {
        for model_type in SUPPORTED_MODEL_TYPES {
            let arch = Architecture::from_model_type(model_type)
                .unwrap_or_else(|| panic!("{model_type} is not a known architecture"));
            assert!(!arch.is_vision_language(), "{model_type}");
        }
        assert_eq!(supported_model_types().len(), SUPPORTED_MODEL_TYPES.len());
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
