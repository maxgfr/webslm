//! Backend-independent building blocks for webslm.
//!
//! This crate holds everything that does not depend on where the math runs:
//!
//! - [`source`]: the async [`WeightSource`] files are read from;
//! - [`hub`]: Hugging Face Hub requests, search filtering, compatibility
//!   checks and file selection (the host performs the HTTP);
//! - [`safetensors`] and [`checkpoint`]: header parsing and per-tensor reads
//!   of single-file or sharded checkpoints, GGUF files ([`gguf`]) and
//!   webslm's pre-quantized checkpoints ([`prequant`]);
//! - [`ggml`]: ggml's block encodings;
//! - [`config`]: `config.json` and `generation_config.json`;
//! - [`tokenizer`]: `tokenizer.json` encoding and streaming decoding;
//! - [`chat`]: the checkpoint's Jinja chat template;
//! - [`sampling`]: next-token selection and log-probabilities;
//! - [`grammar`]: constrained decoding (JSON output, a JSON Schema subset);
//! - [`quant`]: weight formats and load-time quantization;
//! - [`size`]: products of untrusted dimensions, alike on every target;
//! - [`transform`]: hooks that edit weights in f32 before quantization;
//! - [`lora`]: PEFT LoRA adapters and their merge into the weights;
//! - [`audio`]: mono PCM, WAV decoding, resampling and Whisper's log-mel
//!   features;
//! - [`vision`]: decoded images and video frames, Pillow-compatible
//!   resizing and processor settings for vision-language models;
//! - [`diffusion`]: text-to-image pipelines in the diffusers layout
//!   (schedulers, seeded noise, timestep embeddings, CLIP tokenizer).
//!
//! It compiles for native targets and for `wasm32-unknown-unknown` alike.

pub mod audio;
pub mod chat;
pub mod checkpoint;
pub mod config;
pub mod decision;
pub mod diffusion;
pub mod error;
pub mod ggml;
pub mod gguf;
pub mod grammar;
pub mod hub;
pub mod lora;
pub mod prequant;
pub mod quant;
pub mod recommended;
pub mod safetensors;
pub mod sampling;
pub mod size;
pub mod source;
pub mod tokenizer;
pub mod transform;
pub mod vision;
pub mod weight_file;

pub use audio::{Audio, MelConfig, MelExtractor, MelFeatures};
pub use chat::{ChatMessage, ChatTemplate, ContentPart, RenderOptions};
pub use checkpoint::Checkpoint;
pub use config::{GenerationConfig, LayerType, ModelConfig, RopeConfig, RopeScaling, TextConfig};
pub use error::{Error, Result};
pub use grammar::{JsonGrammar, JsonMatcher, TokenTable};
pub use lora::{LoraAdapter, LoraConfig, LoraMerge};
pub use quant::{HostWeight, WeightData, WeightFormat};
pub use recommended::{SamplingDefaults, SamplingSet, SamplingTable, recommended_sampling};
pub use safetensors::{Dtype, SafetensorsHeader, TensorInfo};
pub use sampling::{Sampler, SamplingParams, TokenLogprob};
pub use source::{FileRecord, FilesSource, LocalDirSource, RecordingSource, WeightSource};
pub use tokenizer::{IncrementalDecoder, SpecialTokens, Tokenizer};
pub use transform::{LocalFuture, TensorTransform, WeightCache};
pub use vision::{Image, Media, ProcessorConfig, Resample, Video};
