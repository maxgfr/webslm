//! The compute backend abstraction.
//!
//! Model code in `webslm-models` is written once against [`Backend`] and runs
//! unchanged on WebGPU (`webslm-gpu`) or on the CPU (`webslm-cpu`).
//!
//! # Planned op set
//!
//! The trait is a placeholder for now. It will grow the following operations,
//! which together cover every architecture on the roadmap (SmolLM2, Qwen3,
//! Qwen3.5, LFM2.5, LFM3, SmolVLM):
//!
//! - **Embedding gather**: look up token rows in a (possibly quantized)
//!   embedding table.
//! - **Quantized matmul / matvec**: weights stored as BF16/F16/F32 or
//!   block-quantized on load; matvec is the hot path for single-token decode.
//! - **Normalization**: RMSNorm and LayerNorm.
//! - **Activations**: SiLU (with gating for SwiGLU MLPs) and GELU (tanh
//!   approximation).
//! - **Softmax** along the last axis, numerically stable.
//! - **RoPE variants**: standard, partial-rotary and multimodal position
//!   layouts, with configurable base and scaling.
//! - **Attention**: grouped-query attention reading and appending to a KV
//!   cache, causal for text, bidirectional for vision encoders.
//! - **Depthwise causal conv1d**: the short convolution blocks of LFM2-style
//!   hybrids, with a rolling state for decode.
//! - **Gated DeltaNet step**: the linear-attention recurrence used by
//!   Qwen3.5-style hybrids, with a per-layer recurrent state.
//! - **Conv2d / patchify**: image patch embedding for vision encoders.

pub use webslm_core::Dtype;

/// A compute backend able to run model graphs.
///
/// Placeholder: the operations listed in the crate documentation will be
/// added as the GPU and CPU backends are implemented.
pub trait Backend {
    /// Device-resident tensor handle.
    type Tensor;

    /// Error raised by backend operations.
    type Error: std::error::Error + Send + Sync + 'static;

    /// Short, stable identifier for logs and diagnostics, e.g. `"webgpu"`.
    fn name(&self) -> &'static str;

    /// Whether tensors of `dtype` can be stored and consumed natively.
    fn supports_dtype(&self, dtype: Dtype) -> bool;
}

#[cfg(test)]
mod tests {
    use super::*;

    struct NullBackend;

    #[derive(Debug)]
    enum NeverError {}

    impl std::fmt::Display for NeverError {
        fn fmt(&self, _: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            match *self {}
        }
    }

    impl std::error::Error for NeverError {}

    impl Backend for NullBackend {
        type Tensor = ();
        type Error = NeverError;

        fn name(&self) -> &'static str {
            "null"
        }

        fn supports_dtype(&self, dtype: Dtype) -> bool {
            dtype == Dtype::F32
        }
    }

    #[test]
    fn trait_is_implementable() {
        let backend = NullBackend;
        assert_eq!(backend.name(), "null");
        assert!(backend.supports_dtype(Dtype::F32));
        assert!(!backend.supports_dtype(Dtype::BF16));
    }
}
