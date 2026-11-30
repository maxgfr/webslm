//! Errors raised while loading or running a model.

/// Convenience alias for results produced by `webslm-models`.
pub type Result<T, E = ModelError> = std::result::Result<T, E>;

/// Errors raised while loading or running a model.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ModelError {
    /// Reading the checkpoint, tokenizer or template failed.
    #[error(transparent)]
    Core(#[from] webslm_core::Error),

    /// A backend operation failed.
    #[error("backend error: {0}")]
    Backend(#[source] Box<dyn std::error::Error + Send + Sync>),

    /// The checkpoint's `model_type` is not implemented.
    #[error("unsupported architecture `{0}`")]
    UnsupportedArchitecture(String),

    /// The weights do not have the shapes the architecture expects.
    #[error("unexpected weights: {0}")]
    Weights(String),

    /// A call does not fit the model state (position mismatch...).
    #[error("invalid state: {0}")]
    State(String),

    /// The checkpoint has no chat template but a chat prompt was requested.
    #[error("the checkpoint has no chat template")]
    NoChatTemplate,

    /// Deterministic execution was requested on a backend without it.
    #[error("the `{0}` backend has no deterministic mode")]
    NoDeterministicMode(&'static str),
}

/// Wraps a backend error.
pub(crate) fn backend<E: std::error::Error + Send + Sync + 'static>(e: E) -> ModelError {
    ModelError::Backend(Box::new(e))
}
