//! Loading a checkpoint natively: on the device `--device` / `device`
//! asks for (`auto`: the GPU for models above 100M parameters when a
//! hardware adapter holds them, else the CPU), in the weight format asked
//! for (`auto`: Q8_0 unless it does not fit), with a LoRA adapter, reading
//! or writing the converted-weight cache, and falling back to the CPU when
//! the GPU fails under `auto`.

use std::path::{Path, PathBuf};
use std::rc::Rc;

use webslm_core::checkpoint::Checkpoint;
use webslm_core::hub::format_bytes;
use webslm_core::{LocalDirSource, LoraAdapter, WeightCache, WeightFormat, WeightSource};

use crate::source::{open_source, prequantized_format};
use webslm_cpu::CpuBackend;
use webslm_gpu::{GpuBackend, GpuOptions};
use webslm_hub::{QuantizedOutcome, QuantizedWeights};
use webslm_models::{
    Activations, AdapterMode, AdapterOptions, EncoderModel, KvCacheOptions, KvEviction,
    LanguageModel, LoadOptions, ModelError, SpeechModel,
};

use crate::fit::{Target, auto_gpu, load_plan};

/// Where a model runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "clap", derive(clap::ValueEnum))]
pub enum Device {
    /// The GPU for models above 100M parameters when a hardware adapter
    /// exists (falling back to the CPU when the model does not fit in GPU
    /// memory), else the CPU.
    #[default]
    Auto,
    /// The GPU (Metal, Vulkan or DX12); fails when there is none or the
    /// model does not fit.
    Gpu,
    /// The CPU backend.
    Cpu,
}

/// Weight format, or `auto`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Quant {
    /// Q8_0, or the 4-bit format when Q8_0 does not fit in memory (see
    /// `webslm fit`).
    #[default]
    Auto,
    /// This format.
    Format(WeightFormat),
}

impl std::str::FromStr for Quant {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        if s.eq_ignore_ascii_case("auto") {
            return Ok(Self::Auto);
        }
        s.parse()
            .map(Self::Format)
            .map_err(|e: webslm_core::Error| format!("{e}, or auto"))
    }
}

impl std::fmt::Display for Quant {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Auto => f.write_str("auto"),
            Self::Format(format) => format.fmt(f),
        }
    }
}

/// A LoRA adapter to apply at load.
#[derive(Debug, Clone, PartialEq)]
pub struct AdapterSpec {
    /// Repository, or directory name for a local adapter.
    pub id: String,
    /// Directory holding `adapter_config.json` and
    /// `adapter_model.safetensors`.
    pub dir: PathBuf,
    /// Multiplies the adapter's delta.
    pub scale: f32,
    /// Merged into the weights or kept unmerged (`--adapter-mode`).
    pub mode: AdapterMode,
}

/// Where the converted weights of a Hub snapshot are cached, one
/// directory per format: `<snapshot>/quantized/<format>/weights.webslmq`
/// (the layout of the command-line tool's cache and of the npm package's
/// cache in Node).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QuantizedRoot {
    /// `<snapshot>/quantized`.
    pub dir: PathBuf,
    /// `repo@sha`.
    pub key: String,
}

impl QuantizedRoot {
    /// The cache directory and key of `format`.
    pub fn for_format(&self, format: WeightFormat) -> (PathBuf, String) {
        (
            self.dir.join(format.as_str()),
            format!("{} {}", self.key, format.as_str()),
        )
    }
}

/// A loaded model, on the backend it runs on.
pub enum Engine {
    Cpu(LanguageModel<CpuBackend>),
    Gpu(LanguageModel<GpuBackend>),
}

/// Runs `$body` with `$lm` bound to the model, whatever its backend.
#[macro_export]
macro_rules! with_engine {
    ($engine:expr, $lm:ident => $body:expr) => {
        match $engine {
            $crate::load::Engine::Cpu($lm) => $body,
            $crate::load::Engine::Gpu($lm) => $body,
        }
    };
}

/// What to load and where.
#[derive(Debug, Clone)]
pub struct LoadRequest {
    /// Checkpoint directory, or the path of a GGUF file (whose directory
    /// may hold its `tokenizer.json`).
    pub dir: PathBuf,
    /// Weight format, or `auto` (Q8_0 unless it does not fit in memory).
    pub format: Quant,
    /// Activations against quantized weights.
    pub activations: Activations,
    /// Context length (`None`: the model's default).
    pub context_length: Option<usize>,
    /// How full-attention layers store their KV caches (f32 by default).
    pub kv_cache: KvCacheOptions,
    /// Opt-in KV eviction past a budget of positions.
    pub kv_eviction: Option<KvEviction>,
    /// LoRA adapter applied at load.
    pub adapter: Option<AdapterSpec>,
    /// Device to run on.
    pub device: Device,
    /// The converted-weight cache (Hub snapshots only; `None` converts
    /// every time).
    pub quantized_dir: Option<QuantizedRoot>,
    /// Kernels whose results are bit-identical across machines (see
    /// `webslm_cpu`); runs on the CPU whatever `device` asks for.
    pub deterministic: bool,
    /// Load the vision encoder of a vision-language checkpoint (`false`:
    /// text only).
    pub vision: bool,
    /// Load the multi-token prediction head of checkpoints that have one
    /// (see `webslm_models::mtp`).
    pub mtp: bool,
}

/// A model loaded by [`load`].
pub struct Loaded {
    pub engine: Engine,
    /// The device it runs on, e.g. `"cpu (neon-dotprod, 10 threads)"` or
    /// `"gpu (Apple M5, Metal)"`.
    pub device: String,
    /// Why `auto` picked another device or format, if it did.
    pub note: Option<String>,
    /// The weight format it was loaded in.
    pub format: WeightFormat,
    /// What the converted-weight cache did.
    pub quantized: Option<QuantizedOutcome>,
    /// Writing the converted-weight cache failed (the load itself
    /// succeeded).
    pub quantized_error: Option<String>,
}

/// Why a load failed.
#[derive(Debug, thiserror::Error)]
pub enum LoadError {
    /// The engine refused or failed to load the checkpoint.
    #[error(transparent)]
    Model(#[from] ModelError),
    /// `device: gpu` without a usable GPU.
    #[error("--device gpu: {0}")]
    NoGpu(String),
    /// The adapter could not be read.
    #[error("adapter {id}: {source}")]
    Adapter {
        id: String,
        source: webslm_core::Error,
    },
    /// Bad settings (`WEBSLM_GPU_MEMORY_BUDGET`...).
    #[error("{0}")]
    Settings(String),
}

/// GPU settings from the environment: `WEBSLM_GPU_MEMORY_BUDGET` (bytes,
/// `K`/`M`/`G` suffixes) replaces the device's own budget estimate.
pub fn gpu_options() -> Result<GpuOptions, LoadError> {
    let memory_budget = match std::env::var("WEBSLM_GPU_MEMORY_BUDGET") {
        Ok(v) if !v.trim().is_empty() => Some(webslm_core::hub::parse_count(&v).map_err(|_| {
            LoadError::Settings(format!("WEBSLM_GPU_MEMORY_BUDGET `{v}` (e.g. 6G or 512M)"))
        })?),
        _ => None,
    };
    Ok(GpuOptions {
        memory_budget,
        ..GpuOptions::default()
    })
}

/// Opens the GPU, or says why not.
pub fn open_gpu() -> Result<GpuBackend, String> {
    let options = gpu_options().map_err(|e| e.to_string())?;
    pollster::block_on(GpuBackend::with_options(&options)).map_err(|e| e.to_string())
}

/// `"gpu (name, backend)"`.
pub fn gpu_label(gpu: &GpuBackend) -> String {
    let info = gpu.adapter_info();
    format!("gpu ({}, {:?})", info.name, info.backend)
}

/// `"cpu (kernels, N threads)"`.
pub fn cpu_label() -> String {
    format!(
        "cpu ({}, {} threads)",
        CpuBackend.isa(),
        webslm_cpu::num_threads()
    )
}

/// Total number of values in the checkpoint's tensors, from their headers
/// (`dir` a checkpoint directory or a GGUF file).
pub fn checkpoint_parameters(dir: &Path) -> Result<u64, ModelError> {
    let checkpoint = pollster::block_on(Checkpoint::open(open_source(dir)?))?;
    Ok(checkpoint.num_parameters())
}

/// The largest tensor of the checkpoint in bytes, as stored: what loading
/// holds in memory next to the converted weights.
fn largest_tensor_bytes(dir: &Path) -> u64 {
    let Ok(source) = open_source(dir) else {
        return 0;
    };
    pollster::block_on(Checkpoint::open(source))
        .map(|c| c.tensors().map(|t| t.byte_len()).max().unwrap_or(0))
        .unwrap_or(0)
}

/// Whether a failed GPU load should be retried on the CPU under `auto`:
/// the model did not fit in GPU memory, or the device failed.
pub fn is_gpu_failure(error: &ModelError) -> bool {
    match error {
        ModelError::InsufficientMemory { .. } => true,
        ModelError::Backend(source) => {
            source
                .downcast_ref::<webslm_gpu::GpuError>()
                .is_some_and(|e| {
                    e.is_out_of_memory()
                        || e.is_device_lost()
                        || matches!(
                            e,
                            webslm_gpu::GpuError::Validation(_) | webslm_gpu::GpuError::Internal(_)
                        )
                })
        }
        _ => false,
    }
}

/// Reads a PEFT LoRA adapter from its directory.
pub fn read_adapter(spec: &AdapterSpec) -> Result<LoraAdapter, LoadError> {
    pollster::block_on(LoraAdapter::load(LocalDirSource::new(&spec.dir))).map_err(|source| {
        LoadError::Adapter {
            id: spec.id.clone(),
            source,
        }
    })
}

/// Loads a checkpoint on the device `request` asks for (see [`Device`]),
/// in the format it asks for (see [`Quant`]), applying the adapter when
/// given and reading or writing the converted-weight cache. `auto` picks
/// from the memory estimate of each option against the machine (see
/// [`crate::fit`]). `report` receives the memory estimate before the
/// weights are read (the command-line tool prints it).
pub fn load(request: &LoadRequest, report: &mut dyn FnMut(&str)) -> Result<Loaded, LoadError> {
    let adapter = match &request.adapter {
        Some(spec) => Some(AdapterOptions::new(read_adapter(spec)?).with_scale(spec.scale)),
        None => None,
    };
    let mut note = None;
    // A pre-quantized checkpoint (a Q8_0 GGUF file, a `webslm export`)
    // runs in its own format under `auto`: its blocks load as they are.
    let prequantized = prequantized_format(&request.dir);
    let requested = match (request.format, prequantized) {
        (Quant::Auto, Some(format)) => Quant::Format(format),
        (quant, _) => quant,
    };
    let device = match request.device {
        Device::Cpu => Device::Cpu,
        _ if request.deterministic => {
            note = Some("deterministic mode runs on the CPU".to_owned());
            Device::Cpu
        }
        other => other,
    };
    let mut gpu = match device {
        Device::Cpu => None,
        Device::Gpu => Some(open_gpu().map_err(LoadError::NoGpu)?),
        Device::Auto => match auto_gpu(checkpoint_parameters(&request.dir)?) {
            Ok(gpu) => Some(gpu),
            Err(reason) => {
                note = Some(reason);
                None
            }
        },
    };
    let plan = load_plan(
        &request.dir,
        requested,
        &LoadOptions {
            context_length: request.context_length,
            kv_cache: request.kv_cache,
            kv_eviction: request.kv_eviction,
            mtp: request.mtp,
            ..LoadOptions::default()
        },
        device,
        gpu.as_ref(),
    );
    let format = match (&plan, requested) {
        (Some(plan), _) => plan.format,
        (None, Quant::Format(format)) => format,
        (None, Quant::Auto) => WeightFormat::Q8_0,
    };
    if let Some(plan) = &plan {
        if plan.target == Target::Cpu && gpu.is_some() {
            // `auto`: the GPU cannot hold the model, the CPU can.
            gpu = None;
        }
        if plan.note.is_some() {
            note = plan.note.clone();
        }
        let transient = largest_tensor_bytes(&request.dir);
        report(&format!(
            "memory (est.): {}; peak RAM about {} with the largest tensor being converted",
            plan.estimate.describe(),
            format_bytes(plan.estimate.total() + transient)
        ));
    }
    // Weights already in the load format are not converted: nothing to
    // cache.
    let cache = request
        .quantized_dir
        .as_ref()
        .filter(|_| prequantized != Some(format))
        .map(|root| root.for_format(format))
        .map(|(dir, key)| Rc::new(QuantizedWeights::open(&dir, &key)));
    let options = LoadOptions {
        weight_format: format,
        activations: request.activations,
        context_length: request.context_length,
        kv_cache: request.kv_cache,
        kv_eviction: request.kv_eviction,
        deterministic: request.deterministic,
        vision: request.vision,
        mtp: request.mtp,
        adapter,
        adapter_mode: request
            .adapter
            .as_ref()
            .map_or(AdapterMode::default(), |spec| spec.mode),
        weight_cache: cache.clone().map(|c| c as Rc<dyn WeightCache>),
        ..LoadOptions::default()
    };
    let source = || open_source(&request.dir).map_err(ModelError::from);
    let load_cpu = || -> Result<Engine, LoadError> {
        Ok(Engine::Cpu(pollster::block_on(LanguageModel::load(
            source()?,
            CpuBackend,
            &options,
        ))?))
    };
    let (engine, label) = match gpu {
        None => (load_cpu()?, cpu_label()),
        Some(gpu) => {
            let label = gpu_label(&gpu);
            match pollster::block_on(LanguageModel::load(source()?, gpu, &options)) {
                Ok(lm) => (Engine::Gpu(lm), label),
                Err(e) if device == Device::Auto && is_gpu_failure(&e) => {
                    note = Some(format!("auto: the GPU could not hold the model ({e})"));
                    (load_cpu()?, cpu_label())
                }
                Err(e) => return Err(e.into()),
            }
        }
    };
    let label = match (&engine, request.activations) {
        (Engine::Cpu(_), Activations::F32) => format!("{label} with f32 activations"),
        _ => label,
    };
    let (quantized, quantized_error) = match &cache {
        Some(cache) => match cache.finish() {
            Ok(outcome) => (Some(outcome), None),
            Err(e) => (None, Some(e.to_string())),
        },
        None => (None, None),
    };
    Ok(Loaded {
        engine,
        device: label,
        note,
        format,
        quantized,
        quantized_error,
    })
}

/// A loaded encoder, on the backend it runs on.
pub enum EncoderEngine {
    Cpu(EncoderModel<CpuBackend>),
    Gpu(EncoderModel<GpuBackend>),
}

/// Runs `$body` with `$encoder` bound to the encoder, whatever its backend.
#[macro_export]
macro_rules! with_encoder {
    ($engine:expr, $encoder:ident => $body:expr) => {
        match $engine {
            $crate::load::EncoderEngine::Cpu($encoder) => $body,
            $crate::load::EncoderEngine::Gpu($encoder) => $body,
        }
    };
}

/// An encoder loaded by [`load_encoder`].
pub struct LoadedEncoder {
    pub engine: EncoderEngine,
    /// The device it runs on (see [`Loaded::device`]).
    pub device: String,
    /// Why `auto` picked another device, if it did.
    pub note: Option<String>,
    /// The weight format it was loaded in.
    pub format: WeightFormat,
}

/// Whether `dir` holds an encoder: its `config.json` names a `model_type`
/// of [`webslm_models::supported_encoder_types`].
pub fn is_encoder(dir: &Path) -> bool {
    let Ok(source) = open_source(dir) else {
        return false;
    };
    let Ok(bytes) = pollster::block_on(source.read("config.json", None)) else {
        return false;
    };
    webslm_core::ModelConfig::from_slice(&bytes)
        .is_ok_and(|config| webslm_models::is_encoder_type(&config.model_type))
}

/// Loads an encoder (BERT, ModernBERT, model2vec) as [`load`] loads a
/// language model, except that `auto` means f32 weights (encoders are
/// small; Q8_0 moves embeddings by about 1e-3), no adapter applies, and
/// there is no context length nor converted-weight cache.
pub fn load_encoder(request: &LoadRequest) -> Result<LoadedEncoder, LoadError> {
    let (engine, device, note, format) = load_auxiliary(
        request,
        "encoders",
        |source, options| {
            Ok(EncoderEngine::Cpu(pollster::block_on(EncoderModel::load(
                source, CpuBackend, options,
            ))?))
        },
        |source, gpu, options| {
            pollster::block_on(EncoderModel::load(source, gpu, options)).map(EncoderEngine::Gpu)
        },
    )?;
    Ok(LoadedEncoder {
        engine,
        device,
        note,
        format,
    })
}

/// Loads a model that is not a language model (an encoder, a speech
/// model) on the device `request` asks for: `auto` weights mean f32, no
/// adapter applies, and there is no context length nor converted-weight
/// cache; under `auto` a GPU failure falls back to the CPU. Returns the
/// model, its device label, the note and the format.
fn load_auxiliary<T>(
    request: &LoadRequest,
    kind: &str,
    load_cpu: impl Fn(crate::source::ModelSource, &LoadOptions) -> Result<T, ModelError>,
    load_gpu: impl FnOnce(crate::source::ModelSource, GpuBackend, &LoadOptions) -> Result<T, ModelError>,
) -> Result<(T, String, Option<String>, WeightFormat), LoadError> {
    if request.adapter.is_some() {
        return Err(LoadError::Settings(format!(
            "LoRA adapters apply to language models, not {kind}"
        )));
    }
    let format = match request.format {
        Quant::Auto => WeightFormat::F32,
        Quant::Format(format) => format,
    };
    let mut note = None;
    let device = match request.device {
        Device::Cpu => Device::Cpu,
        _ if request.deterministic => {
            note = Some("deterministic mode runs on the CPU".to_owned());
            Device::Cpu
        }
        other => other,
    };
    let gpu = match device {
        Device::Cpu => None,
        Device::Gpu => Some(open_gpu().map_err(LoadError::NoGpu)?),
        Device::Auto => match auto_gpu(checkpoint_parameters(&request.dir)?) {
            Ok(gpu) => Some(gpu),
            Err(reason) => {
                note = Some(reason);
                None
            }
        },
    };
    let options = LoadOptions {
        weight_format: format,
        activations: request.activations,
        deterministic: request.deterministic,
        ..LoadOptions::default()
    };
    let source = || open_source(&request.dir).map_err(ModelError::from);
    let (engine, device) = match gpu {
        None => (load_cpu(source()?, &options)?, cpu_label()),
        Some(gpu) => {
            let label = gpu_label(&gpu);
            match load_gpu(source()?, gpu, &options) {
                Ok(model) => (model, label),
                Err(e) if device == Device::Auto && is_gpu_failure(&e) => {
                    note = Some(format!("auto: the GPU could not hold the model ({e})"));
                    (load_cpu(source()?, &options)?, cpu_label())
                }
                Err(e) => return Err(e.into()),
            }
        }
    };
    Ok((engine, device, note, format))
}

/// A loaded speech recognition model, on the backend it runs on.
// One per loaded model, built once and never copied around: the size
// difference between the variants costs nothing.
#[allow(clippy::large_enum_variant)]
pub enum SpeechEngine {
    Cpu(SpeechModel<CpuBackend>),
    Gpu(SpeechModel<GpuBackend>),
}

/// Runs `$body` with `$model` bound to the speech model, whatever its
/// backend.
#[macro_export]
macro_rules! with_speech {
    ($engine:expr, $model:ident => $body:expr) => {
        match $engine {
            $crate::load::SpeechEngine::Cpu($model) => $body,
            $crate::load::SpeechEngine::Gpu($model) => $body,
        }
    };
}

/// A speech model loaded by [`load_speech`].
pub struct LoadedSpeech {
    pub engine: SpeechEngine,
    /// The device it runs on (see [`Loaded::device`]).
    pub device: String,
    /// Why `auto` picked another device, if it did.
    pub note: Option<String>,
    /// The weight format it was loaded in.
    pub format: WeightFormat,
}

/// Whether `dir` holds a speech recognition model: its `config.json` names
/// a `model_type` of [`webslm_models::supported_speech_types`].
pub fn is_speech(dir: &Path) -> bool {
    let Ok(bytes) = std::fs::read(dir.join("config.json")) else {
        return false;
    };
    webslm_core::ModelConfig::from_slice(&bytes)
        .is_ok_and(|config| webslm_models::is_speech_type(&config.model_type))
}

/// Loads a speech recognition model (Whisper) as [`load_encoder`] loads an
/// encoder: `auto` means f32 weights, no adapter applies.
pub fn load_speech(request: &LoadRequest) -> Result<LoadedSpeech, LoadError> {
    let (engine, device, note, format) = load_auxiliary(
        request,
        "speech models",
        |source, options| {
            Ok(SpeechEngine::Cpu(pollster::block_on(SpeechModel::load(
                source, CpuBackend, options,
            ))?))
        },
        |source, gpu, options| {
            pollster::block_on(SpeechModel::load(source, gpu, options)).map(SpeechEngine::Gpu)
        },
    )?;
    Ok(LoadedSpeech {
        engine,
        device,
        note,
        format,
    })
}

/// One line about the converted-weight cache, for stderr.
pub fn describe_quantized(outcome: &QuantizedOutcome) -> Option<String> {
    match outcome {
        QuantizedOutcome::Reused {
            weights, misses, ..
        } if *misses > 0 => Some(format!(
            "{weights} converted weights read from the cache, {misses} converted again (the cache will be rebuilt)"
        )),
        QuantizedOutcome::Reused { .. } => None,
        QuantizedOutcome::Written { bytes, path, .. } => Some(format!(
            "cached the converted weights ({}) in {}",
            format_bytes(*bytes),
            path.display()
        )),
        QuantizedOutcome::Unused => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quant_parses_formats_and_auto() {
        assert_eq!("auto".parse::<Quant>().unwrap(), Quant::Auto);
        assert_eq!("AUTO".parse::<Quant>().unwrap(), Quant::Auto);
        assert_eq!(
            "q8".parse::<Quant>().unwrap(),
            Quant::Format(WeightFormat::Q8_0)
        );
        assert!("q3".parse::<Quant>().unwrap_err().contains("or auto"));
        assert_eq!(Quant::Auto.to_string(), "auto");
    }

    #[test]
    fn quantized_cache_keys_name_the_format() {
        let root = QuantizedRoot {
            dir: PathBuf::from("/cache/org/name/abc/quantized"),
            key: "org/name@abc".to_owned(),
        };
        let (dir, key) = root.for_format(WeightFormat::Q8_0);
        assert_eq!(dir, PathBuf::from("/cache/org/name/abc/quantized/q8_0"));
        assert_eq!(key, "org/name@abc q8_0");
    }

    #[test]
    fn gpu_failures_fall_back_under_auto() {
        let oom = ModelError::InsufficientMemory {
            backend: "webgpu",
            needed: 2,
            available: 1,
            message: "too big".to_owned(),
        };
        assert!(is_gpu_failure(&oom));
        let lost = ModelError::Backend(Box::new(webslm_gpu::GpuError::DeviceLost("x".to_owned())));
        assert!(is_gpu_failure(&lost));
        assert!(!is_gpu_failure(&ModelError::NoChatTemplate));
    }

    #[test]
    fn deterministic_loads_run_on_the_cpu() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/cache/HuggingFaceTB__SmolLM2-135M-Instruct");
        if !dir.join("config.json").is_file() {
            eprintln!("SKIPPED: SmolLM2-135M not in the fixtures cache");
            return;
        }
        let request = LoadRequest {
            dir,
            format: Quant::Format(WeightFormat::Q8_0),
            activations: Activations::Quantized,
            context_length: Some(64),
            kv_cache: KvCacheOptions::default(),
            kv_eviction: None,
            adapter: None,
            device: Device::Gpu,
            quantized_dir: None,
            deterministic: true,
            vision: true,
            mtp: false,
        };
        let mut lines = Vec::new();
        let loaded = load(&request, &mut |line| lines.push(line.to_owned())).unwrap();
        assert!(matches!(loaded.engine, Engine::Cpu(_)));
        assert_eq!(
            loaded.note.as_deref(),
            Some("deterministic mode runs on the CPU")
        );
        assert!(lines.iter().any(|l| l.starts_with("memory (est.)")));
    }
}
