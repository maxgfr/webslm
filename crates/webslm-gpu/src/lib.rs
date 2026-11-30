//! WebGPU backend, built on [`wgpu`].
//!
//! In the browser this talks to `navigator.gpu` directly; natively it uses
//! Metal, Vulkan or DX12 so kernels can be developed and tested outside the
//! browser. Only device discovery exists for now: the
//! [`webslm_ops::Backend`] implementation arrives with the WGSL kernels, and
//! will be validated with `webslm_ops::conformance`.

use webslm_core::WeightFormat;

pub use wgpu;

/// Errors raised by the GPU backend.
#[derive(Debug, thiserror::Error)]
pub enum GpuError {
    /// No adapter matched the request (no WebGPU, blocklisted GPU...).
    #[error("no compatible GPU adapter: {0}")]
    NoAdapter(#[from] wgpu::RequestAdapterError),
}

/// Graphics backends enabled for this target.
///
/// The browser's WebGPU implementation on wasm32, the platform's primary
/// native API (Metal, Vulkan or DX12) elsewhere.
pub fn backends() -> wgpu::Backends {
    if cfg!(target_arch = "wasm32") {
        wgpu::Backends::BROWSER_WEBGPU
    } else {
        // `PRIMARY` without `BROWSER_WEBGPU`, which only exists on the web.
        wgpu::Backends::PRIMARY.difference(wgpu::Backends::BROWSER_WEBGPU)
    }
}

/// Creates a headless `wgpu` instance restricted to [`backends`].
pub fn create_instance() -> wgpu::Instance {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = backends();
    wgpu::Instance::new(desc)
}

/// Requests a high-performance adapter suitable for compute.
pub async fn request_adapter(instance: &wgpu::Instance) -> Result<wgpu::Adapter, GpuError> {
    let options = wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    };
    Ok(instance.request_adapter(&options).await?)
}

/// The GPU backend. Placeholder until the kernels land.
#[derive(Debug, Default, Clone, Copy)]
pub struct GpuBackend;

impl GpuBackend {
    /// Short, stable identifier for logs and diagnostics.
    pub fn name(&self) -> &'static str {
        "webgpu"
    }

    /// Weight formats the kernels will consume directly.
    pub fn supports_format(&self, format: WeightFormat) -> bool {
        matches!(
            format,
            WeightFormat::F32 | WeightFormat::F16 | WeightFormat::Q8_0 | WeightFormat::Q4_0
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selects_backends_for_target() {
        let backends = backends();
        assert!(!backends.is_empty());
        assert_eq!(
            backends.contains(wgpu::Backends::BROWSER_WEBGPU),
            cfg!(target_arch = "wasm32")
        );
    }

    #[test]
    fn reports_name() {
        assert_eq!(GpuBackend.name(), "webgpu");
        assert!(GpuBackend.supports_format(WeightFormat::Q8_0));
        assert!(!GpuBackend.supports_format(WeightFormat::BF16));
    }
}
