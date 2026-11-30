//! CPU backend.
//!
//! Kernels will target wasm SIMD128 in the browser (with optional threads
//! when the page is cross-origin isolated) and fall back to portable scalar
//! code elsewhere. Only capability reporting exists for now.

use webslm_core::Dtype;
use webslm_ops::Backend;

/// Whether this build was compiled with wasm SIMD128 enabled.
///
/// The workspace enables `+simd128` for `wasm32-unknown-unknown` in
/// `.cargo/config.toml`; native builds report `false`.
pub const fn simd128_enabled() -> bool {
    cfg!(all(target_arch = "wasm32", target_feature = "simd128"))
}

/// The CPU backend. Placeholder until the kernels land.
#[derive(Debug, Default, Clone, Copy)]
pub struct CpuBackend;

/// Errors raised by the CPU backend.
#[derive(Debug)]
pub enum CpuError {}

impl std::fmt::Display for CpuError {
    fn fmt(&self, _: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {}
    }
}

impl std::error::Error for CpuError {}

impl Backend for CpuBackend {
    type Tensor = Vec<f32>;
    type Error = CpuError;

    fn name(&self) -> &'static str {
        "cpu"
    }

    fn supports_dtype(&self, dtype: Dtype) -> bool {
        matches!(dtype, Dtype::F32 | Dtype::F16 | Dtype::BF16)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reports_name_and_dtypes() {
        assert_eq!(CpuBackend.name(), "cpu");
        assert!(CpuBackend.supports_dtype(Dtype::BF16));
        assert!(!CpuBackend.supports_dtype(Dtype::I64));
    }

    #[test]
    fn simd128_matches_target() {
        assert_eq!(simd128_enabled(), cfg!(target_arch = "wasm32"));
    }
}
