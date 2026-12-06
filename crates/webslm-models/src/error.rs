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

    /// The checkpoint does not do what was asked of it: an encoder loaded
    /// for text generation, or a generative model asked for embeddings.
    #[error("{0}")]
    UnsupportedTask(String),

    /// The weights do not have the shapes the architecture expects.
    #[error("unexpected weights: {0}")]
    Weights(String),

    /// A call does not fit the model state (position mismatch...).
    #[error("invalid state: {0}")]
    State(String),

    /// The checkpoint has no chat template but a chat prompt was requested.
    #[error("the checkpoint has no chat template")]
    NoChatTemplate,

    /// The model does not fit the backend's memory, by the estimate made
    /// before loading ([`crate::memory`]).
    #[error("{message}")]
    InsufficientMemory {
        /// The backend's name, e.g. `"webgpu"`.
        backend: &'static str,
        /// Bytes needed (the total, or the largest buffer).
        needed: u64,
        /// Bytes available.
        available: u64,
        /// What does not fit and what to try.
        message: String,
    },

    /// The caller cancelled the operation (an image generation's progress
    /// callback returned `false`).
    #[error("cancelled")]
    Cancelled,

    /// Invalid typed-decision request.
    #[error("invalid decision input: {0}")]
    InvalidDecision(String),

    /// A training run was set up or fed wrongly (unknown target module,
    /// malformed example...).
    #[error("invalid training input: {0}")]
    InvalidTraining(String),

    /// Deterministic execution was requested on a backend without it.
    #[error("the `{0}` backend has no deterministic mode")]
    NoDeterministicMode(&'static str),

    /// The backend cannot run the requested activation precision.
    #[error("the `{backend}` backend cannot run {activations} activations for quantized weights")]
    UnsupportedActivations {
        /// The backend.
        backend: &'static str,
        /// The precision asked for.
        activations: webslm_ops::Activations,
    },
}

/// Wraps a backend error (for code built on the public blocks:
/// `b.matmul(x, w).map_err(backend)?`).
pub fn backend<E: std::error::Error + Send + Sync + 'static>(e: E) -> ModelError {
    ModelError::Backend(Box::new(e))
}
