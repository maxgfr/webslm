//! Model architectures.
//!
//! Each architecture will be implemented once, generically over
//! [`webslm_ops::Backend`], and selected from the `model_type` field of the
//! checkpoint's `config.json`. Only the dispatch table exists for now.

use webslm_core::ModelConfig;

/// Architecture families on the roadmap, keyed by Hugging Face `model_type`.
///
/// More families (Qwen3.5, LFM3...) are added as their checkpoints are
/// validated.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Architecture {
    /// Llama-style decoders, e.g. SmolLM2 (`model_type: "llama"`).
    Llama,
    /// Qwen3 dense decoders (`model_type: "qwen3"`).
    Qwen3,
    /// LFM2 / LFM2.5 conv + attention hybrids (`model_type: "lfm2"`).
    Lfm2,
    /// SmolVLM vision-language models (`model_type: "idefics3"` or `"smolvlm"`).
    SmolVlm,
}

impl Architecture {
    /// Every architecture known to this build.
    pub const ALL: &'static [Self] = &[Self::Llama, Self::Qwen3, Self::Lfm2, Self::SmolVlm];

    /// Maps a `model_type` string to an architecture.
    pub fn from_model_type(model_type: &str) -> Option<Self> {
        match model_type {
            "llama" => Some(Self::Llama),
            "qwen3" => Some(Self::Qwen3),
            "lfm2" => Some(Self::Lfm2),
            "idefics3" | "smolvlm" => Some(Self::SmolVlm),
            _ => None,
        }
    }

    /// Picks the architecture for a parsed `config.json`.
    pub fn from_config(config: &ModelConfig) -> Option<Self> {
        Self::from_model_type(&config.model_type)
    }

    /// Whether the architecture takes images as input.
    pub const fn is_vision_language(self) -> bool {
        matches!(self, Self::SmolVlm)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dispatches_on_model_type() {
        let config = ModelConfig::from_json(r#"{"model_type": "qwen3"}"#).unwrap();
        assert_eq!(
            Architecture::from_config(&config),
            Some(Architecture::Qwen3)
        );
        assert_eq!(
            Architecture::from_model_type("idefics3"),
            Some(Architecture::SmolVlm)
        );
        assert_eq!(Architecture::from_model_type("gpt2"), None);
    }

    #[test]
    fn only_vlms_take_images() {
        let vlms: Vec<_> = Architecture::ALL
            .iter()
            .filter(|a| a.is_vision_language())
            .collect();
        assert_eq!(vlms, [&Architecture::SmolVlm]);
    }
}
