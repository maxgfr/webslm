//! Model configuration read from a Hugging Face `config.json`.
//!
//! Only the fields needed to pick an architecture are typed for now; every
//! other key is kept verbatim in [`ModelConfig::extra`] so later milestones
//! can read architecture-specific hyperparameters without re-parsing.

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};

/// The subset of `config.json` that webslm understands today.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelConfig {
    /// Architecture identifier, e.g. `"llama"`, `"qwen3"` or `"lfm2"`.
    pub model_type: String,

    /// Transformers class names, e.g. `["Qwen3ForCausalLM"]`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub architectures: Vec<String>,

    /// Every other key, untouched.
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

impl ModelConfig {
    /// Parses a `config.json` document.
    pub fn from_json(json: &str) -> Result<Self> {
        serde_json::from_str(json).map_err(Error::InvalidConfig)
    }

    /// Parses a `config.json` document from raw bytes.
    pub fn from_slice(bytes: &[u8]) -> Result<Self> {
        serde_json::from_slice(bytes).map_err(Error::InvalidConfig)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_model_type_and_keeps_other_keys() {
        let config = ModelConfig::from_json(
            r#"{
                "model_type": "qwen3",
                "architectures": ["Qwen3ForCausalLM"],
                "hidden_size": 1024,
                "rope_theta": 1000000.0
            }"#,
        )
        .unwrap();

        assert_eq!(config.model_type, "qwen3");
        assert_eq!(config.architectures, ["Qwen3ForCausalLM"]);
        assert_eq!(config.extra["hidden_size"], 1024);
        assert!(!config.extra.contains_key("model_type"));
    }

    #[test]
    fn architectures_are_optional() {
        let config = ModelConfig::from_slice(br#"{"model_type": "llama"}"#).unwrap();
        assert_eq!(config.model_type, "llama");
        assert!(config.architectures.is_empty());
    }

    #[test]
    fn missing_model_type_is_an_error() {
        let err = ModelConfig::from_json(r#"{"hidden_size": 64}"#).unwrap_err();
        assert!(matches!(err, Error::InvalidConfig(_)));
    }
}
