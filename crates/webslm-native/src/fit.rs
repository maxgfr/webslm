//! The `auto` choices of the weight format and the device, for every
//! native front end (the command-line tool, the Node addon), and what
//! `webslm fit` reports.
//!
//! The machine is measured with maxgfr/sift's `sift-core` (MIT): physical
//! and available memory (cgroup limits included), the accelerator memory
//! the OS reports (Apple's GPU wired limit, a discrete GPU's VRAM) and the
//! memory bandwidth. Models are sized with webslm's own
//! [`MemoryEstimate`] (weights in the load format, KV cache per layer type,
//! activations), which describes what webslm allocates; the tests check it
//! against sift's reading of the same `config.json`.
//!
//! Every choice goes through [`plan`]: the formats to try (`auto`: Q8_0,
//! then the 4-bit format) outer, the devices (`auto`: the GPU, then the
//! CPU) inner, the first that fits (see [`webslm_models::fit`]).

use std::path::Path;

use serde::Serialize;
use sift_core::platform::{AccelMemory, MachineFacts};
use webslm_core::hub::{format_bytes, format_count};
use webslm_core::{Checkpoint, ModelConfig, WeightFormat, WeightSource};
use webslm_gpu::GpuBackend;
use webslm_models::fit::{self, AUTO_FORMATS, AUTO_GPU_MIN_PARAMETERS, Candidate, FitLevel};
use webslm_models::{LoadOptions, MemoryEstimate};
use webslm_ops::Backend;

use crate::load::{Device, Quant};

/// Formats `webslm fit` lists.
pub const FIT_FORMATS: [WeightFormat; 4] = [
    WeightFormat::F32,
    WeightFormat::F16,
    WeightFormat::Q8_0,
    WeightFormat::Q4,
];

const GIB: u64 = 1 << 30;

/// Memory left to the OS when it does not say what is available: a
/// quarter of RAM, between 1 and 4 GiB.
///
/// Adapted from maxgfr/sift (`crates/sift-cli/src/main.rs`,
/// `os_reserve_bytes`), MIT. See THIRD_PARTY.md.
pub fn os_reserve_bytes(ram_bytes: u64) -> u64 {
    (ram_bytes / 4).clamp(GIB, 4 * GIB)
}

/// Memory a model may use on the CPU: physical RAM minus
/// [`os_reserve_bytes`], and no more than what the OS reports available
/// (Linux and Windows; cgroup limits are folded in). `None` when the OS
/// does not report its memory.
///
/// Adapted from maxgfr/sift (`crates/sift-cli/src/main.rs`, `usable_ram`),
/// MIT, without the GPU wired limit: the CPU backend's buffers are not
/// wired. See THIRD_PARTY.md.
pub fn cpu_usable(facts: &MachineFacts) -> Option<u64> {
    if facts.ram_bytes == 0 {
        return None;
    }
    let estimate = facts
        .ram_bytes
        .saturating_sub(os_reserve_bytes(facts.ram_bytes));
    Some(match facts.available_bytes {
        Some(available) => estimate.min(available),
        None => estimate,
    })
}

/// A device a model can run on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Target {
    Cpu,
    Gpu,
}

impl Target {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Gpu => "gpu",
        }
    }
}

/// What a device can hold.
#[derive(Debug, Clone, PartialEq)]
pub struct DeviceLimits {
    pub target: Target,
    /// Bytes a model may use (`None`: unknown).
    pub usable: Option<u64>,
    /// Largest single buffer.
    pub max_buffer: Option<u64>,
    /// Where `usable` comes from.
    pub source: String,
    /// Whether the device reads system memory (the CPU, integrated and
    /// Apple GPUs), so that the measured memory bandwidth bounds it.
    pub system_memory: bool,
}

impl DeviceLimits {
    /// How `estimate` fits this device.
    pub fn level(&self, estimate: &MemoryEstimate) -> FitLevel {
        FitLevel::of(estimate, self.usable, self.max_buffer)
    }
}

/// The CPU's limits.
pub fn cpu_limits(facts: &MachineFacts) -> DeviceLimits {
    let source = if facts.cgroup_limit_bytes.is_some() {
        "the container's memory limit, less a reserve for the OS"
    } else if facts.available_bytes.is_some() {
        "available memory, at most RAM less a reserve for the OS"
    } else {
        "RAM less a reserve for the OS"
    };
    DeviceLimits {
        target: Target::Cpu,
        usable: cpu_usable(facts),
        max_buffer: None,
        source: source.to_owned(),
        system_memory: true,
    }
}

/// A GPU's limits: its own budget (`WEBSLM_GPU_MEMORY_BUDGET`, Metal's
/// working set, 3/4 of RAM for integrated GPUs on Linux), else the VRAM
/// the driver reports for a discrete GPU (sift looks it up), else unknown.
pub fn gpu_limits(gpu: &GpuBackend) -> DeviceLimits {
    let limits = gpu.memory_limits();
    let device_type = gpu.adapter_info().device_type;
    let system_memory = webslm_gpu::memory::shares_system_memory(device_type);
    let (usable, source) = match (limits.budget, limits.budget_source) {
        (Some(bytes), source) => (
            Some(bytes),
            source.unwrap_or_else(|| "the device".to_owned()),
        ),
        (None, _) if device_type == webslm_gpu::wgpu::DeviceType::DiscreteGpu => {
            match MachineFacts::collect_with_vram().accel_memory {
                AccelMemory::Discrete { bytes, vendor } => {
                    (Some(bytes), format!("{vendor} VRAM reported by the driver"))
                }
                _ => (None, "unknown (the driver does not report it)".to_owned()),
            }
        }
        (None, _) => (None, "unknown (the driver does not report it)".to_owned()),
    };
    DeviceLimits {
        target: Target::Gpu,
        usable,
        max_buffer: limits.max_buffer,
        source,
        system_memory,
    }
}

/// Where `--device auto` may run a model of `parameters` parameters: `Ok`
/// with the GPU (the memory estimate decides next), or `Err` with the
/// reason for the CPU.
pub fn auto_gpu(parameters: u64) -> Result<GpuBackend, String> {
    if parameters <= AUTO_GPU_MIN_PARAMETERS {
        return Err(format!(
            "auto: {} parameters, at most {} run on the CPU",
            format_count(parameters),
            format_count(AUTO_GPU_MIN_PARAMETERS)
        ));
    }
    let gpu = crate::load::open_gpu().map_err(|e| format!("auto: no GPU ({e})"))?;
    match auto_gpu_refusal(parameters, &gpu) {
        Some(reason) => Err(reason),
        None => Ok(gpu),
    }
}

/// Why `--device auto` keeps a model of `parameters` parameters off `gpu`,
/// if it does: small models decode about as fast on the CPU, without the
/// GPU's per-step latency, and software rasterizers are slower than the
/// CPU backend.
pub fn auto_gpu_refusal(parameters: u64, gpu: &GpuBackend) -> Option<String> {
    if parameters <= AUTO_GPU_MIN_PARAMETERS {
        return Some(format!(
            "auto: {} parameters, at most {} run on the CPU",
            format_count(parameters),
            format_count(AUTO_GPU_MIN_PARAMETERS)
        ));
    }
    if gpu.adapter_info().device_type == webslm_gpu::wgpu::DeviceType::Cpu {
        return Some(format!(
            "auto: the only GPU adapter is a software one ({})",
            gpu.adapter_info().name
        ));
    }
    None
}

/// Memory estimates of a checkpoint in several formats.
#[derive(Debug, Clone)]
pub struct Estimates {
    pub config: ModelConfig,
    /// Values in the checkpoint's tensors.
    pub parameters: u64,
    pub by_format: Vec<(WeightFormat, MemoryEstimate)>,
}

impl Estimates {
    /// The estimate of `format`.
    pub fn get(&self, format: WeightFormat) -> Option<&MemoryEstimate> {
        self.by_format
            .iter()
            .find(|(f, _)| *f == format)
            .map(|(_, e)| e)
    }
}

/// Estimates the memory of `source` in each of `formats` at `context`
/// positions (`None`: the model's default), from `config.json` and the
/// safetensors headers.
pub async fn estimates<S: WeightSource>(
    source: S,
    formats: &[WeightFormat],
    context: Option<usize>,
) -> webslm_models::Result<Estimates> {
    let base = LoadOptions {
        context_length: context,
        ..LoadOptions::default()
    };
    estimates_with(source, formats, &base).await
}

/// Like [`estimates`], with the context length and KV cache settings
/// (`kv_cache`, `kv_eviction`) of `base`.
pub async fn estimates_with<S: WeightSource>(
    source: S,
    formats: &[WeightFormat],
    base: &LoadOptions,
) -> webslm_models::Result<Estimates> {
    let config = ModelConfig::from_slice(&source.read("config.json", None).await?)?;
    let checkpoint = Checkpoint::open(source).await?;
    let parameters = checkpoint.num_parameters();
    let by_format = formats
        .iter()
        .map(|&format| {
            let options = LoadOptions {
                weight_format: format,
                context_length: base.context_length,
                kv_cache: base.kv_cache,
                kv_eviction: base.kv_eviction,
                ..LoadOptions::default()
            };
            webslm_models::estimate_memory(&config, &checkpoint, &options).map(|e| (format, e))
        })
        .collect::<webslm_models::Result<_>>()?;
    Ok(Estimates {
        config,
        parameters,
        by_format,
    })
}

/// A format on a device.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Plan {
    pub format: WeightFormat,
    /// Index in the `devices` given to [`plan`].
    pub device: usize,
    pub level: FitLevel,
    pub estimate: MemoryEstimate,
}

/// The first of `by_format` (in order) that fits one of `devices` (in
/// order), else the first that is tight (see [`fit::choose`]). `None`
/// when nothing loads.
pub fn plan(
    by_format: &[(WeightFormat, MemoryEstimate)],
    devices: &[DeviceLimits],
) -> Option<Plan> {
    let candidates: Vec<Candidate<usize>> = by_format
        .iter()
        .flat_map(|(format, estimate)| {
            devices.iter().enumerate().map(|(i, d)| Candidate {
                format: *format,
                device: i,
                level: d.level(estimate),
            })
        })
        .collect();
    let chosen = fit::choose(&candidates)?;
    let estimate = by_format.iter().find(|(f, _)| *f == chosen.format)?.1;
    Some(Plan {
        format: chosen.format,
        device: chosen.device,
        level: chosen.level,
        estimate,
    })
}

/// `"q8_0 needs 1.2 GiB (fits the gpu: 10.7 GiB, Metal ...)"`-style detail
/// of why the preferred options were passed over.
pub fn passed_over(
    by_format: &[(WeightFormat, MemoryEstimate)],
    devices: &[DeviceLimits],
    chosen: &Plan,
) -> Option<String> {
    let mut reasons = Vec::new();
    for (format, estimate) in by_format {
        for (i, device) in devices.iter().enumerate() {
            if *format == chosen.format && i == chosen.device {
                let note = reasons.join("; ");
                return (!note.is_empty()).then_some(note);
            }
            let level = device.level(estimate);
            let room = match device.usable {
                Some(bytes) => format!("{} usable", format_bytes(bytes)),
                None => "unknown memory".to_owned(),
            };
            let buffer = match device.max_buffer {
                Some(max) if estimate.largest_buffer > max => format!(
                    ", one buffer of {} above its {} limit",
                    format_bytes(estimate.largest_buffer),
                    format_bytes(max)
                ),
                _ => String::new(),
            };
            reasons.push(format!(
                "{format} needs {} on the {} ({room}{buffer}): {}",
                format_bytes(estimate.total()),
                device.target.as_str(),
                level.as_str()
            ));
        }
    }
    None
}

/// What [`load_plan`] decided.
#[derive(Debug, Clone, PartialEq)]
pub struct LoadPlan {
    pub format: WeightFormat,
    pub target: Target,
    pub estimate: MemoryEstimate,
    /// Why another format or device than the first choice, when so.
    pub note: Option<String>,
}

/// The format and device a load uses: `quant` (`auto`: Q8_0 unless it
/// does not fit, then the 4-bit format) on the devices `device` allows
/// (`gpu` is the GPU `--device auto` or `gpu` opened, if any), at the
/// context length and with the KV cache settings of `base`. `None` when
/// the checkpoint cannot be estimated (the load reports why).
pub fn load_plan(
    dir: &Path,
    quant: Quant,
    base: &LoadOptions,
    device: Device,
    gpu: Option<&GpuBackend>,
) -> Option<LoadPlan> {
    let formats = match quant {
        Quant::Auto => AUTO_FORMATS.to_vec(),
        Quant::Format(format) => vec![format],
    };
    let estimates = pollster::block_on(estimates_with(
        crate::source::open_source(dir).ok()?,
        &formats,
        base,
    ))
    .ok()?;
    let mut devices = Vec::new();
    if let Some(gpu) = gpu {
        devices.push(gpu_limits(gpu));
    }
    if gpu.is_none() || device == Device::Auto {
        devices.push(cpu_limits(&MachineFacts::collect()));
    }
    let Some(chosen) = plan(&estimates.by_format, &devices) else {
        // Nothing fits: try the first choice, which fails or swaps as it
        // would have without the estimate.
        let (format, estimate) = estimates.by_format[0];
        return Some(LoadPlan {
            format,
            target: devices[0].target,
            estimate,
            note: Some(format!(
                "the model needs about {} in {format}, more than this machine can hold ({})",
                format_bytes(estimate.total()),
                devices
                    .iter()
                    .map(|d| format!(
                        "{}: {}",
                        d.target.as_str(),
                        d.usable.map_or("unknown".to_owned(), format_bytes)
                    ))
                    .collect::<Vec<_>>()
                    .join(", ")
            )),
        });
    };
    let note = passed_over(&estimates.by_format, &devices, &chosen).map(|why| {
        format!(
            "auto: {} on the {} ({why})",
            chosen.format,
            devices[chosen.device].target.as_str()
        )
    });
    Some(LoadPlan {
        format: chosen.format,
        target: devices[chosen.device].target,
        estimate: chosen.estimate,
        note,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use webslm_core::LocalDirSource;

    fn facts(ram: u64, available: Option<u64>) -> MachineFacts {
        let mut facts = MachineFacts::collect();
        facts.ram_bytes = ram;
        facts.available_bytes = available;
        facts
    }

    #[test]
    fn cpu_memory_keeps_a_reserve_for_the_os() {
        assert_eq!(os_reserve_bytes(2 * GIB), GIB);
        assert_eq!(os_reserve_bytes(16 * GIB), 4 * GIB);
        assert_eq!(os_reserve_bytes(64 * GIB), 4 * GIB);
        assert_eq!(cpu_usable(&facts(16 * GIB, None)), Some(12 * GIB));
        assert_eq!(cpu_usable(&facts(16 * GIB, Some(3 * GIB))), Some(3 * GIB));
        assert_eq!(cpu_usable(&facts(0, None)), None);
        // The machine running the tests reports its memory.
        assert!(cpu_usable(&MachineFacts::collect()).is_some_and(|b| b > 0));
    }

    fn device(target: Target, usable: Option<u64>) -> DeviceLimits {
        DeviceLimits {
            target,
            usable,
            max_buffer: None,
            source: "test".to_owned(),
            system_memory: true,
        }
    }

    fn sized(total: u64) -> MemoryEstimate {
        MemoryEstimate {
            weights: total,
            largest_buffer: 1,
            context_length: 16,
            ..MemoryEstimate::default()
        }
    }

    #[test]
    fn auto_keeps_q8_unless_memory_is_short() {
        let by_format = [
            (WeightFormat::Q8_0, sized(1000)),
            (WeightFormat::Q4, sized(600)),
        ];
        let gpu = device(Target::Gpu, Some(1000));
        let cpu = device(Target::Cpu, Some(2000));
        // q8 is tight on the GPU (100%), fits the CPU: q8 on the CPU.
        let p = plan(&by_format, &[gpu.clone(), cpu.clone()]).unwrap();
        assert_eq!((p.format, p.device), (WeightFormat::Q8_0, 1));
        let note = passed_over(&by_format, &[gpu.clone(), cpu.clone()], &p).unwrap();
        assert!(
            note.contains("q8_0 needs") && note.contains("tight"),
            "{note}"
        );
        // Plenty everywhere: q8 on the GPU, nothing to explain.
        let big = device(Target::Gpu, Some(10_000));
        let p = plan(&by_format, &[big.clone(), cpu.clone()]).unwrap();
        assert_eq!((p.format, p.device), (WeightFormat::Q8_0, 0));
        assert!(passed_over(&by_format, &[big, cpu], &p).is_none());
        // Short everywhere: q4.
        let small = device(Target::Cpu, Some(800));
        let p = plan(&by_format, &[small]).unwrap();
        assert_eq!(p.format, WeightFormat::Q4);
        assert!(plan(&by_format, &[device(Target::Cpu, Some(500))]).is_none());
    }

    /// sift's verdicts on the same numbers: the thresholds are shared.
    #[test]
    fn levels_agree_with_sift() {
        use sift_core::engine::Regime;
        for (needed, usable) in [(5, 12), (11, 12), (30, 12), (80, 100), (100, 100), (1, 0)] {
            let ours = FitLevel::classify(needed, Some(usable));
            let sift = match Regime::classify(needed, usable) {
                Regime::Fits => FitLevel::Fits,
                Regime::Tight => FitLevel::Tight,
                Regime::Oversized => FitLevel::TooBig,
            };
            assert_eq!(ours, sift, "{needed} of {usable}");
        }
    }

    /// Cross-checks the KV cache of [`MemoryEstimate`] with sift's
    /// per-layer sizing of the same `config.json`, for the checkpoints of
    /// the fixtures cache (configs and headers only; skipped when absent).
    ///
    /// Both count the same layers of each kind. Full-attention layers
    /// cost the same per position, in f32 here and f16 in sift (llama.cpp's
    /// default): exactly twice. Sliding-window layers differ by design:
    /// webslm keeps a ring of `2 × window - 1` positions, llama.cpp the
    /// window plus a 512-token batch, padded to 256. sift leaves the fixed
    /// recurrent state of `config.json` models unsized; webslm counts it.
    #[test]
    fn kv_cache_matches_sift() {
        use sift_core::model::kv::{KV_F16_BYTES, kv_shape_from_facts};
        use sift_core::model::safetensors::facts_from_config;

        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/cache");
        let models = [
            ("HuggingFaceTB__SmolLM2-135M-Instruct", 30, 0, 0),
            ("HuggingFaceTB__SmolLM2-360M-Instruct", 32, 0, 0),
            ("Qwen__Qwen3-0.6B", 28, 0, 0),
            ("LiquidAI__LFM2.5-350M", 6, 0, 10),
            ("LiquidAI__LFM3-1.7B", 6, 5, 13),
            ("Qwen__Qwen3.5-0.8B", 6, 0, 18),
        ];
        let context = 4096u64;
        let mut checked = 0;
        for (dir, full, sliding, fixed) in models {
            let dir = root.join(dir);
            if !dir.join("config.json").is_file() {
                eprintln!("SKIPPED: {} not in the fixtures cache", dir.display());
                continue;
            }
            let bytes = std::fs::read(dir.join("config.json")).unwrap();
            let raw: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
            let shape = kv_shape_from_facts(&facts_from_config(&raw)).unwrap();
            let e = pollster::block_on(estimates(
                LocalDirSource::new(&dir),
                &[WeightFormat::Q8_0],
                Some(context as usize),
            ))
            .unwrap()
            .by_format[0]
                .1;
            let name = dir.display();
            assert_eq!(
                e.kv.full_attention.layers as u64, shape.full_layers,
                "{name}"
            );
            assert_eq!(e.kv.full_attention.layers, full, "{name}");
            assert_eq!(
                e.kv.sliding_attention.layers as u64, shape.sliding_layers,
                "{name}"
            );
            assert_eq!(e.kv.sliding_attention.layers, sliding, "{name}");
            assert_eq!(
                (e.kv.conv.layers + e.kv.linear_attention.layers) as u64,
                shape.recurrent_layers,
                "{name}"
            );
            assert_eq!(
                e.kv.conv.layers + e.kv.linear_attention.layers,
                fixed,
                "{name}"
            );
            // Full attention, per position: f32 here, f16 in sift.
            let sift_full: u64 = shape
                .per_layer
                .iter()
                .filter(|l| l.window.is_none())
                .map(|l| l.bytes_at(context, KV_F16_BYTES))
                .sum();
            assert_eq!(e.kv.full_attention.bytes, 2 * sift_full, "{name}");
            assert_eq!(e.kv_per_token * context, 2 * sift_full, "{name}");
            // Sliding layers: both hold far less than the context.
            if sliding > 0 {
                let window = shape.window.unwrap();
                let sift_sliding: u64 = shape
                    .per_layer
                    .iter()
                    .filter(|l| l.window.is_some())
                    .map(|l| l.bytes_at(context, KV_F16_BYTES))
                    .sum();
                let per_position = 2 * sift_sliding
                    / (window + sift_core::model::kv::SWA_BATCH_TOKENS).div_ceil(256)
                    / 256;
                assert_eq!(
                    e.kv.sliding_attention.bytes,
                    per_position * (2 * window - 1),
                    "{name}"
                );
            }
            checked += 1;
        }
        eprintln!("checked {checked} checkpoints against sift");
    }

    #[test]
    fn levels_of_a_real_checkpoint() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/cache/HuggingFaceTB__SmolLM2-135M-Instruct");
        if !dir.join("config.json").is_file() {
            eprintln!("SKIPPED: SmolLM2-135M not in the fixtures cache");
            return;
        }
        let e =
            pollster::block_on(estimates(LocalDirSource::new(&dir), &FIT_FORMATS, None)).unwrap();
        assert_eq!(e.by_format.len(), 4);
        assert!(e.parameters > 100_000_000 && e.parameters < 200_000_000);
        let q8 = e.get(WeightFormat::Q8_0).unwrap();
        let f32 = e.get(WeightFormat::F32).unwrap();
        assert!(q8.weights * 3 < f32.weights);
        assert_eq!(q8.context_length, 4096);
        // On a 1 GiB device q8 fits; on 256 MiB it is too big.
        assert_eq!(device(Target::Cpu, Some(GIB)).level(q8), FitLevel::Fits);
        assert_eq!(
            device(Target::Cpu, Some(256 << 20)).level(q8),
            FitLevel::TooBig
        );
        let base = LoadOptions {
            context_length: Some(512),
            ..LoadOptions::default()
        };
        let plan = load_plan(&dir, Quant::Auto, &base, Device::Cpu, None).unwrap();
        assert_eq!(plan.target, Target::Cpu);
        assert_eq!(plan.estimate.context_length, 512);
    }
}
