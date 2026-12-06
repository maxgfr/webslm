//! Model architectures and text generation.
//!
//! Architectures are written once, generically over [`webslm_ops::Backend`],
//! from reusable [`blocks`], and selected from the `model_type` field of the
//! checkpoint's `config.json`:
//!
//! - [`TextModel`]: the network, loaded tensor by tensor from a checkpoint
//!   with weights converted to the requested [`WeightFormat`]
//!   (`TextModel::forward` handles prefill and decode alike);
//! - [`State`]: KV caches (f32 or int8, optionally bounded by KV eviction,
//!   see [`eviction`]), convolution histories and recurrent states of one
//!   sequence;
//! - [`LanguageModel`] and [`Session`]: tokenizer, chat template, sampling
//!   and streaming generation with KV-cache reuse across turns, forking and
//!   context shifting;
//! - [`controls`]: logits processors, thinking budget, loop detection;
//! - [`speculative`]: speculative decoding (several tokens per forward
//!   pass, the same output), drafted from the text itself or by a
//!   checkpoint's multi-token prediction head ([`mtp`]);
//! - [`family`]: decoder families registered at run time (custom
//!   architectures built from the public [`blocks`]);
//! - [`vision`]: the image and video side of vision-language models
//!   (processors, vision encoders, projections);
//! - [`encoder`]: text encoders (BERT, ModernBERT, model2vec static
//!   embeddings) and sentence embeddings;
//! - [`diffusion`]: text-to-image pipelines (CLIP text encoder, UNet,
//!   TAESD and VAE decoders) in the diffusers layout;
//! - [`speech`]: speech recognition (Whisper: audio encoder, text decoder,
//!   greedy transcription and translation).
//!
//! [`WeightFormat`]: webslm_core::WeightFormat

use webslm_core::ModelConfig;

pub mod adapter;
pub mod blocks;
pub mod controls;
pub mod decision;
pub mod diffusion;
pub mod encoder;
pub mod error;
pub mod eviction;
pub mod family;
pub mod fit;
pub mod memory;
pub mod mtp;
pub mod prefix_cache;
pub mod session;
pub mod speculative;
pub mod speech;
pub mod text;
pub mod train;
pub mod vision;

pub use adapter::{AdapterMode, AdapterOptions, AdapterReport};
pub use controls::{ContextShift, LogitsProcessor, LoopDetection, ThinkingBudget};
pub use diffusion::{
    DiffusionInfo, DiffusionLoadOptions, DiffusionModel, GeneratedImage, ImageOptions,
    ImageProgress, encode_png,
};
pub use encoder::{
    EmbedOptions, Embeddings, EncoderArchitecture, EncoderModel, Pooling, SentenceConfig,
    is_encoder_type, supported_encoder_types,
};
pub use error::{ModelError, Result};
pub use eviction::{KvEviction, KvScorer};
pub use family::{DecoderLayout, ModelFamily, register_family};
pub use fit::FitLevel;
pub use memory::{
    KvBreakdown, MemoryEstimate, MemoryReport, estimate_from_shapes, estimate_memory,
};
pub use mtp::MtpState;
pub use prefix_cache::{MemoryStore, PrefixCache, PrefixCacheStats, PrefixStore, TieredStore};
pub use session::{
    FinishReason, GenerateOptions, Generation, GenerationOutput, GenerationStats, LanguageModel,
    MediaPrompt, Session, Snapshot, Step,
};
pub use speculative::{Drafter, Speculative};
pub use speech::{
    Segment, SpeechModel, Task, TranscribeOptions, Transcription, WhisperEncoder, is_speech_type,
    supported_speech_types,
};
pub use text::{
    ForwardOptions, ForwardOutput, ForwardTensors, LayerSnapshot, LoadOptions, Logits, MediaSpan,
    State, StateSnapshot, TextModel,
};
pub use vision::{MediaKind, MediaOptions, PreparedMedia, VisionModel};
pub use webslm_ops::{Activations, KvCacheOptions, KvDtype};

/// Architecture families, keyed by Hugging Face `model_type`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Architecture {
    /// Llama-style decoders, e.g. SmolLM2 (`model_type: "llama"`, `"mistral"`).
    Llama,
    /// Qwen2 / Qwen2.5 dense decoders (`model_type: "qwen2"`).
    Qwen2,
    /// Qwen3 dense decoders (`model_type: "qwen3"`).
    Qwen3,
    /// LFM2 / LFM2.5 conv + attention hybrids (`model_type: "lfm2"`).
    Lfm2,
    /// LFM3 conv + sliding/full attention hybrids (`model_type: "lfm3"`).
    Lfm3,
    /// Qwen3.5 Gated DeltaNet + attention hybrids, language model only
    /// (`model_type: "qwen3_5"`, `"qwen3_5_text"`).
    Qwen3_5,
    /// SmolVLM vision-language models (`model_type: "idefics3"` or `"smolvlm"`).
    SmolVlm,
    /// LFM2-VL and LFM2.5-VL vision-language models (`model_type: "lfm2_vl"`).
    Lfm2Vl,
    /// A family registered with [`register_family`] (never returned by
    /// [`Architecture::from_model_type`]).
    Custom,
}

impl Architecture {
    /// Every architecture known to this build.
    pub const ALL: &'static [Self] = &[
        Self::Llama,
        Self::Qwen2,
        Self::Qwen3,
        Self::Lfm2,
        Self::Lfm3,
        Self::Qwen3_5,
        Self::SmolVlm,
        Self::Lfm2Vl,
    ];

    /// Maps a `model_type` string to an architecture.
    pub fn from_model_type(model_type: &str) -> Option<Self> {
        match model_type {
            "llama" | "mistral" => Some(Self::Llama),
            "qwen2" => Some(Self::Qwen2),
            "qwen3" => Some(Self::Qwen3),
            "lfm2" => Some(Self::Lfm2),
            "lfm3" => Some(Self::Lfm3),
            "qwen3_5" | "qwen3_5_text" => Some(Self::Qwen3_5),
            "idefics3" | "smolvlm" => Some(Self::SmolVlm),
            "lfm2_vl" => Some(Self::Lfm2Vl),
            _ => None,
        }
    }

    /// Picks the architecture for a parsed `config.json`.
    pub fn from_config(config: &ModelConfig) -> Option<Self> {
        Self::from_model_type(&config.model_type)
    }

    /// Whether the architecture takes images as input (Qwen3.5 checkpoints
    /// may too: see `LanguageModel::is_vision_language`).
    pub const fn is_vision_language(self) -> bool {
        matches!(self, Self::SmolVlm | Self::Lfm2Vl)
    }

    /// Whether this build can load and run checkpoints of the architecture
    /// (known architectures may not be implemented yet).
    pub const fn is_implemented(self) -> bool {
        matches!(
            self,
            Self::Llama
                | Self::Qwen2
                | Self::Qwen3
                | Self::Lfm2
                | Self::Lfm3
                | Self::Qwen3_5
                | Self::SmolVlm
                | Self::Lfm2Vl
                | Self::Custom
        )
    }
}

/// The `config.json` `model_type` values this build can load and run, the
/// single list hub search and compatibility checks filter on. Families
/// registered at run time are listed by
/// [`family::registered_model_types`].
pub fn supported_model_types() -> &'static [&'static str] {
    &[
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
    ]
}

/// The architectures this build runs, for the Hub checks of
/// `webslm_core::hub` (`check_compatibility`, `filter_search`).
pub fn architectures() -> webslm_core::hub::Architectures<'static> {
    webslm_core::hub::Architectures {
        generative: supported_model_types(),
        encoders: supported_encoder_types(),
        speech: supported_speech_types(),
    }
}

#[cfg(test)]
mod tests;
