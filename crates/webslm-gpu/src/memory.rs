//! How much memory a model may use on the device.
//!
//! WebGPU has no memory query: an allocation that does not fit fails
//! asynchronously (see [`crate::runtime`]), after the upload has started.
//! Loaders compare their estimate with [`webslm_ops::MemoryLimits`] first,
//! to fail early, or fall back to the CPU, with a clear message.
//!
//! - **Largest buffer**: the device's `maxBufferSize` and
//!   `maxStorageBufferBindingSize` (every buffer is bound whole as storage).
//! - **Budget**, the first that applies:
//!   1. [`GpuOptions::memory_budget`](crate::GpuOptions::memory_budget);
//!   2. Metal: the device's `recommendedMaxWorkingSetSize`, the memory it
//!      can use without paging (about two thirds of RAM on Apple silicon);
//!   3. other native adapters sharing system memory (integrated GPUs,
//!      software rasterizers): three quarters of physical RAM (Linux, from
//!      `/proc/meminfo`);
//!   4. otherwise (discrete GPUs on Vulkan or DX12, browsers) unknown:
//!      wgpu does not report video memory, so only the buffer limits are
//!      checked before loading and the error scopes catch the rest.

use webslm_ops::MemoryLimits;

use crate::runtime::Runtime;

/// The limits a model loaded on `rt` must respect.
pub fn limits(adapter: &wgpu::Adapter, rt: &Runtime, budget: Option<u64>) -> MemoryLimits {
    let max_buffer = rt
        .limits
        .max_buffer_size
        .min(rt.limits.max_storage_buffer_binding_size);
    let (budget, budget_source) = match budget {
        Some(bytes) => (
            Some(bytes),
            Some("the configured GPU memory budget".to_owned()),
        ),
        None => match device_budget(adapter, rt) {
            Some((bytes, source)) => (Some(bytes), Some(source)),
            None => (None, None),
        },
    };
    MemoryLimits {
        budget,
        budget_source,
        max_buffer: Some(max_buffer),
    }
}

/// The device's own budget, when the platform tells (see the module docs).
fn device_budget(adapter: &wgpu::Adapter, rt: &Runtime) -> Option<(u64, String)> {
    let _ = (adapter, rt);
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    if let Some(bytes) = metal_working_set(rt) {
        return Some((bytes, "Metal recommendedMaxWorkingSetSize".to_owned()));
    }
    #[cfg(not(target_arch = "wasm32"))]
    if shares_system_memory(adapter.get_info().device_type)
        && let Some(ram) = physical_memory()
    {
        return Some((
            ram / 4 * 3,
            "3/4 of physical memory (shared-memory GPU)".to_owned(),
        ));
    }
    None
}

/// Whether an adapter of this type allocates from system memory.
pub fn shares_system_memory(device_type: wgpu::DeviceType) -> bool {
    matches!(
        device_type,
        wgpu::DeviceType::IntegratedGpu | wgpu::DeviceType::Cpu | wgpu::DeviceType::VirtualGpu
    )
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
fn metal_working_set(rt: &Runtime) -> Option<u64> {
    use objc2_metal::MTLDevice as _;
    // SAFETY: the raw Metal device is only read (one property getter); wgpu's
    // state is not touched and the guard does not outlive this call.
    let device = unsafe { rt.device.as_hal::<wgpu::hal::api::Metal>() }?;
    let bytes = device.raw_device().recommendedMaxWorkingSetSize();
    (bytes > 0).then_some(bytes)
}

/// Total physical memory, where the OS reports it without a system call
/// binding (Linux).
#[cfg(not(target_arch = "wasm32"))]
pub fn physical_memory() -> Option<u64> {
    let meminfo = std::fs::read_to_string("/proc/meminfo").ok()?;
    parse_meminfo_total(&meminfo)
}

/// `MemTotal` of a `/proc/meminfo` document, in bytes.
pub fn parse_meminfo_total(meminfo: &str) -> Option<u64> {
    let line = meminfo.lines().find(|l| l.starts_with("MemTotal:"))?;
    let kib: u64 = line
        .trim_start_matches("MemTotal:")
        .trim()
        .trim_end_matches("kB")
        .trim()
        .parse()
        .ok()?;
    kib.checked_mul(1024)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_meminfo() {
        let text = "MemTotal:       16318284 kB\nMemFree:         1234 kB\n";
        assert_eq!(parse_meminfo_total(text), Some(16_318_284 * 1024));
        assert_eq!(parse_meminfo_total("MemFree: 1 kB\n"), None);
        assert_eq!(parse_meminfo_total("MemTotal: lots\n"), None);
    }

    #[test]
    fn integrated_gpus_share_memory() {
        assert!(shares_system_memory(wgpu::DeviceType::IntegratedGpu));
        assert!(shares_system_memory(wgpu::DeviceType::Cpu));
        assert!(!shares_system_memory(wgpu::DeviceType::DiscreteGpu));
    }
}
