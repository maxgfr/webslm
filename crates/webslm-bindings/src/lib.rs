//! What the JavaScript bindings of webslm share.
//!
//! The `webslm` npm package drives the engine through two bindings with the
//! same surface: `webslm-wasm` (wasm-bindgen, in browsers and as the
//! fallback in Node) and `webslm-node` (Node-API, the native engine in
//! Node). Both take their options as JSON documents, report the same
//! descriptions and stable error codes, and run generations with the same
//! loop; that common part lives here, free of `wasm-bindgen` and Node-API
//! types so it is tested natively:
//!
//! - [`options`]: load, generation, adapter, forward and embed options;
//! - [`error`]: [`BindingError`] and the stable codes of the engine's errors;
//! - [`info`]: what `info()` reports about a loaded model;
//! - [`generation`]: the generation loop and its summary;
//! - [`media`]: the images and videos of a `chat` call;
//! - [`image`]: text-to-image options, descriptions and PNG encoding.
//!
//! With the `wasm-bindgen` feature, a [`BindingError`] converts into a
//! JavaScript `Error` (for `webslm-wasm`).

pub mod error;
pub mod generation;
pub mod image;
pub mod info;
pub mod media;
pub mod options;

pub use error::BindingError;
pub use generation::{GenerationSink, GenerationSummary, PREFILL_CHUNK, drive};
pub use info::{EmbeddingInfo, LoraInfo, ModelInfo, VisionInfo, WeightCacheOutcome};
pub use media::{MediaOptionsJs, parse_media};
pub use webslm_models::fit::AUTO_GPU_MIN_PARAMETERS;

/// Whether `source` holds an encoder (`config.json` names a
/// `model_type` of [`webslm_models::supported_encoder_types`]): it loads as
/// an [`webslm_models::EncoderModel`] and answers `embed`, not `chat`.
pub async fn is_encoder_source<S: webslm_core::WeightSource + ?Sized>(
    source: &S,
) -> Result<bool, BindingError> {
    let Some(bytes) = webslm_core::source::read_optional(source, "config.json").await? else {
        return Ok(false);
    };
    let model_type = serde_json::from_slice::<serde_json::Value>(&bytes)
        .ok()
        .and_then(|config| config.get("model_type")?.as_str().map(str::to_owned));
    Ok(model_type.is_some_and(|t| webslm_models::is_encoder_type(&t)))
}

/// The error of a call a model of the other kind does not answer.
pub fn wrong_task(call: &str, encoder: bool) -> BindingError {
    let message = if encoder {
        format!("`{call}` needs a language model; this is an embedding model (call `embed`)")
    } else {
        format!("`{call}` needs an embedding model; this is a language model")
    };
    BindingError::new(error::UNSUPPORTED_TASK, message)
}
