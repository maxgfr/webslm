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
//! - [`options`]: load, generation, adapter and forward options;
//! - [`error`]: [`BindingError`] and the stable codes of the engine's errors;
//! - [`info`]: what `info()` reports about a loaded model;
//! - [`generation`]: the generation loop and its summary;
//! - [`media`]: the images and videos of a `chat` call.
//!
//! With the `wasm-bindgen` feature, a [`BindingError`] converts into a
//! JavaScript `Error` (for `webslm-wasm`).

pub mod error;
pub mod generation;
pub mod info;
pub mod media;
pub mod options;

pub use error::BindingError;
pub use generation::{GenerationSink, GenerationSummary, PREFILL_CHUNK, drive};
pub use info::{LoraInfo, ModelInfo, VisionInfo, WeightCacheOutcome};
pub use media::{MediaOptionsJs, parse_media};
pub use webslm_models::fit::AUTO_GPU_MIN_PARAMETERS;
