//! Error type shared by the webslm crates.

/// Convenience alias for results produced by `webslm-core`.
pub type Result<T, E = Error> = std::result::Result<T, E>;

/// Errors raised while reading checkpoints and model configuration.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// The buffer is shorter than the 8-byte safetensors length prefix.
    #[error("safetensors buffer is {len} bytes long, expected at least 8 for the header length")]
    MissingHeaderLength { len: usize },

    /// The declared header length exceeds the supported maximum.
    #[error("safetensors header length {len} exceeds the {max}-byte limit")]
    HeaderTooLarge { len: u64, max: u64 },

    /// The buffer ends before the declared header does.
    #[error("safetensors header is truncated: expected {expected} bytes, got {actual}")]
    TruncatedHeader { expected: u64, actual: u64 },

    /// The header is not valid JSON or does not follow the safetensors schema.
    #[error("invalid safetensors header: {0}")]
    InvalidHeader(#[source] serde_json::Error),

    /// A tensor entry is inconsistent (bad offsets, size mismatch, overflow...).
    #[error("invalid tensor `{name}`: {reason}")]
    InvalidTensor { name: String, reason: String },

    /// `config.json` could not be parsed.
    #[error("invalid model config: {0}")]
    InvalidConfig(#[source] serde_json::Error),
}
