//! Backend-independent building blocks for webslm.
//!
//! This crate holds everything that does not depend on where the math runs:
//! checkpoint parsing ([`safetensors`]), model configuration ([`config`]) and
//! the shared [`Error`] type. It compiles for native targets and for
//! `wasm32-unknown-unknown` alike.

pub mod config;
pub mod error;
pub mod safetensors;

pub use config::ModelConfig;
pub use error::{Error, Result};
pub use safetensors::{Dtype, SafetensorsHeader, TensorInfo};
