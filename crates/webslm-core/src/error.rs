//! Error type shared by the webslm crates.

/// Convenience alias for results produced by `webslm-core`.
pub type Result<T, E = Error> = std::result::Result<T, E>;

/// Errors raised while reading checkpoints, configuration, tokenizers and
/// chat templates.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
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

    /// A `config.json` field is missing or has an unexpected value.
    #[error("invalid model config field `{field}`: {reason}")]
    ConfigField { field: String, reason: String },

    /// A checkpoint file does not exist in the weight source.
    #[error("file `{file}` not found")]
    NotFound { file: String },

    /// Reading a file from the weight source failed.
    #[error("cannot read `{file}`: {reason}")]
    Read { file: String, reason: String },

    /// No safetensors file could be found in the weight source.
    #[error("no safetensors weights found (looked for {looked_for})")]
    NoWeights { looked_for: String },

    /// A JSON side file (index, tokenizer config...) could not be parsed.
    #[error("invalid `{file}`: {reason}")]
    InvalidFile { file: String, reason: String },

    /// A tensor the model needs is absent from the checkpoint.
    #[error("tensor `{name}` not found in the checkpoint")]
    MissingTensor { name: String },

    /// The tokenizer failed to load, encode or decode.
    #[error("tokenizer error: {0}")]
    Tokenizer(String),

    /// The chat template failed to compile or render.
    #[error("chat template error: {0}")]
    Template(String),

    /// A weight cannot be converted to the requested format.
    #[error("cannot convert `{name}`: {reason}")]
    Quantization { name: String, reason: String },

    /// A LoRA adapter is malformed or does not fit the model.
    #[error("adapter: {0}")]
    Adapter(String),

    /// An image or video the host passed is malformed.
    #[error("invalid image or video: {0}")]
    Media(String),

    /// Audio the host passed is malformed or in an unsupported encoding.
    #[error("invalid audio: {0}")]
    Audio(String),

    /// The checkpoint uses a feature this build does not implement.
    #[error("unsupported: {0}")]
    Unsupported(String),

    /// A JSON schema cannot be used for constrained decoding.
    #[error("invalid or unsupported JSON schema: {0}")]
    Schema(String),
}

impl Error {
    /// Whether the error means "this file does not exist", as opposed to an
    /// I/O or network failure. Used to probe optional files.
    pub fn is_not_found(&self) -> bool {
        matches!(self, Self::NotFound { .. })
    }
}
