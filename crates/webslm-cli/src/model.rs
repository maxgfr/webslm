//! Finding a model (local directory, cache, or the Hub) and loading it.

use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::time::Duration;

use indicatif::{ProgressBar, ProgressStyle};
use serde_json::{Map, Value};
use webslm_core::checkpoint::Checkpoint;
use webslm_core::hub::{RepoRef, format_bytes, format_count};
use webslm_core::lora::{ADAPTER_CONFIG_FILE, ADAPTER_WEIGHTS_FILE};
use webslm_core::{
    GenerationConfig, LocalDirSource, LoraAdapter, SamplingParams, SamplingSet, SamplingTable,
    WeightCache, WeightFormat,
};
use webslm_cpu::CpuBackend;
use webslm_gpu::{GpuBackend, GpuOptions};
use webslm_hub::{Cache, HubClient, PullEvent, QuantizedOutcome, QuantizedWeights, Snapshot};
use webslm_models::{
    Activations, AdapterMode, AdapterOptions, LanguageModel, LoadOptions, ModelError,
};

use crate::CliResult;
pub use crate::args::{Device, Quant};
use crate::fit::{Target, auto_gpu_refusal, load_plan};

/// Where a model's files are.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Located {
    /// Name shown to the user and used as the API model id: the repository
    /// (`org/name`), or the directory name for local checkpoints.
    pub id: String,
    /// Directory holding `config.json`, the tokenizer and the weights.
    pub dir: PathBuf,
    /// The cache snapshot, for Hub models.
    pub snapshot: Option<Snapshot>,
}

/// Where the converted weights of a Hub snapshot are cached, one
/// directory per format.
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

impl Located {
    /// The converted-weight cache of a Hub snapshot. `None` for local
    /// checkpoints (their directory is left alone) and when
    /// `WEBSLM_QUANT_CACHE=0`.
    pub fn quantized_root(&self) -> Option<QuantizedRoot> {
        let snapshot = self.snapshot.as_ref()?;
        if std::env::var("WEBSLM_QUANT_CACHE").is_ok_and(|v| v.trim() == "0") {
            return None;
        }
        Some(QuantizedRoot {
            dir: snapshot.dir.join("quantized"),
            key: format!("{}@{}", snapshot.manifest.repo, snapshot.manifest.sha),
        })
    }

    /// The converted-weight cache of a Hub snapshot in `format`: its
    /// directory and key (see [`Located::quantized_root`]).
    pub fn quantized_dir(&self, format: WeightFormat) -> Option<(PathBuf, String)> {
        self.quantized_root().map(|root| root.for_format(format))
    }
}

/// Whether `arg` names a local checkpoint directory rather than a Hub
/// repository.
pub fn is_local(arg: &str) -> bool {
    let path = Path::new(arg);
    path.is_dir() && path.join("config.json").is_file()
}

/// Name of a local checkpoint: its directory name.
fn local_id(dir: &Path) -> String {
    dir.canonicalize()
        .ok()
        .and_then(|d| d.file_name().map(|n| n.to_string_lossy().into_owned()))
        .unwrap_or_else(|| dir.display().to_string())
}

/// Resolves a command-line model argument: a local directory is used as
/// is; a repository is taken from the cache when a previous pull recorded
/// it (no network), and pulled otherwise.
pub fn locate(arg: &str) -> CliResult<Located> {
    if is_local(arg) {
        let dir = PathBuf::from(arg);
        return Ok(Located {
            id: local_id(&dir),
            dir,
            snapshot: None,
        });
    }
    locate_repo(arg)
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

/// Whether `arg` names a local PEFT adapter directory.
pub fn is_local_adapter(arg: &str) -> bool {
    let path = Path::new(arg);
    path.is_dir() && path.join(ADAPTER_CONFIG_FILE).is_file()
}

/// Resolves an `--adapter` argument like [`locate`]: a local directory, or
/// a repository from the cache or the Hub (only the adapter files are
/// downloaded).
pub fn locate_adapter(arg: &str, scale: f32, mode: AdapterMode) -> CliResult<AdapterSpec> {
    if !scale.is_finite() {
        return Err(format!("--adapter-scale must be a finite number, got {scale}").into());
    }
    let located = if is_local_adapter(arg) {
        let dir = PathBuf::from(arg);
        Located {
            id: local_id(&dir),
            dir,
            snapshot: None,
        }
    } else {
        locate_repo(arg)?
    };
    if !located.dir.join(ADAPTER_CONFIG_FILE).is_file()
        || !located.dir.join(ADAPTER_WEIGHTS_FILE).is_file()
    {
        return Err(format!(
            "{arg} is not a PEFT LoRA adapter (needs {ADAPTER_CONFIG_FILE} and {ADAPTER_WEIGHTS_FILE})"
        )
        .into());
    }
    Ok(AdapterSpec {
        id: located.id,
        dir: located.dir,
        scale,
        mode,
    })
}

fn locate_repo(arg: &str) -> CliResult<Located> {
    let reference: RepoRef = arg.parse().map_err(|e| {
        if Path::new(arg).exists() {
            format!("{arg} is not a checkpoint directory (no config.json)")
        } else {
            format!("{e}")
        }
    })?;
    let cache = Cache::from_env()?;
    let snapshot = match cache.snapshot(&reference) {
        Some(snapshot) => snapshot,
        None => pull_with_progress(&cache, &reference)?,
    };
    Ok(Located {
        id: reference.repo.clone(),
        dir: snapshot.dir.clone(),
        snapshot: Some(snapshot),
    })
}

fn bar_style() -> ProgressStyle {
    ProgressStyle::with_template(
        "{msg:28!} [{bar:30}] {bytes:>10}/{total_bytes:<10} {bytes_per_sec:>12} {eta:>4}",
    )
    .unwrap_or_else(|_| ProgressStyle::default_bar())
    .progress_chars("=> ")
}

/// Pulls a repository into the cache, with one progress bar per file on
/// stderr.
pub fn pull_with_progress(cache: &Cache, reference: &RepoRef) -> CliResult<Snapshot> {
    let client = HubClient::from_env();
    eprintln!("pulling {reference}");
    let bar: RefCell<Option<ProgressBar>> = RefCell::new(None);
    let snapshot = webslm_hub::pull(&client, cache, reference, &mut |event| match event {
        PullEvent::Resolved { sha, files } => {
            eprintln!(
                "resolved {} to {} ({files} files)",
                reference.revision(),
                &sha[..12]
            );
        }
        PullEvent::Start {
            file,
            size,
            resumed_from,
        } => {
            let pb = ProgressBar::new(size.unwrap_or(0));
            pb.set_style(bar_style());
            pb.set_message(file.to_owned());
            pb.set_position(resumed_from);
            pb.enable_steady_tick(Duration::from_millis(200));
            if resumed_from > 0 {
                pb.println(format!("resuming {file} at {}", format_bytes(resumed_from)));
            }
            *bar.borrow_mut() = Some(pb);
        }
        PullEvent::Progress { bytes, .. } => {
            if let Some(pb) = bar.borrow().as_ref() {
                pb.set_position(bytes);
            }
        }
        PullEvent::Done { .. } => {
            if let Some(pb) = bar.borrow_mut().take() {
                pb.finish();
            }
        }
        PullEvent::Retry { file, error } => {
            let message = format!("{file}: {error}; retrying");
            match bar.borrow().as_ref() {
                Some(pb) => pb.println(message),
                None => eprintln!("{message}"),
            }
        }
    });
    if let Some(pb) = bar.borrow_mut().take() {
        pb.abandon();
    }
    let snapshot = snapshot?;
    eprintln!(
        "{} @ {}: {} in {}",
        snapshot.manifest.repo,
        &snapshot.manifest.sha[..12],
        format_bytes(snapshot.manifest.bytes()),
        snapshot.dir.display()
    );
    Ok(snapshot)
}

/// Models with more parameters than this run on the GPU under
/// `--device auto` (when an adapter exists); smaller ones decode about as
/// fast on the CPU, without the GPU's per-step latency. The same threshold
/// as the browser's `device: "auto"`.
pub const AUTO_GPU_MIN_PARAMETERS: u64 = 100_000_000;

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
            $crate::model::Engine::Cpu($lm) => $body,
            $crate::model::Engine::Gpu($lm) => $body,
        }
    };
}

/// What to load and where.
#[derive(Debug, Clone)]
pub struct LoadRequest {
    /// Checkpoint directory.
    pub dir: PathBuf,
    /// Weight format, or `auto` (Q8_0 unless it does not fit in memory).
    pub format: Quant,
    /// Activations against quantized weights.
    pub activations: Activations,
    /// Context length (`None`: the model's default).
    pub context_length: Option<usize>,
    /// LoRA adapter applied at load.
    pub adapter: Option<AdapterSpec>,
    /// Device to run on.
    pub device: Device,
    /// The converted-weight cache (Hub snapshots only; `None` converts
    /// every time).
    pub quantized_dir: Option<QuantizedRoot>,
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
}

/// GPU settings from the environment: `WEBSLM_GPU_MEMORY_BUDGET` (bytes,
/// `K`/`M`/`G` suffixes) replaces the device's own budget estimate.
pub fn gpu_options() -> CliResult<GpuOptions> {
    let memory_budget = match std::env::var("WEBSLM_GPU_MEMORY_BUDGET") {
        Ok(v) if !v.trim().is_empty() => Some(
            webslm_core::hub::parse_count(&v)
                .map_err(|_| format!("WEBSLM_GPU_MEMORY_BUDGET `{v}` (e.g. 6G or 512M)"))?,
        ),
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
fn gpu_label(gpu: &GpuBackend) -> String {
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

/// Total number of values in the checkpoint's tensors, from their headers.
pub fn checkpoint_parameters(dir: &Path) -> CliResult<u64> {
    let checkpoint = pollster::block_on(Checkpoint::open(LocalDirSource::new(dir)))?;
    Ok(checkpoint
        .shards()
        .iter()
        .flat_map(|s| s.header.tensors.values())
        .map(|t| t.shape.iter().product::<usize>() as u64)
        .sum())
}

/// The largest tensor of the checkpoint in bytes, as stored: what loading
/// holds in memory next to the converted weights.
fn largest_tensor_bytes(dir: &Path) -> u64 {
    pollster::block_on(Checkpoint::open(LocalDirSource::new(dir)))
        .map(|c| {
            c.shards()
                .iter()
                .flat_map(|s| s.header.tensors.values())
                .map(|t| t.data_offsets[1] - t.data_offsets[0])
                .max()
                .unwrap_or(0)
        })
        .unwrap_or(0)
}

/// Where `--device auto` may run a model of `parameters` parameters: `Ok`
/// with the GPU (the memory estimate decides next), or `Err` with the
/// reason for the CPU.
fn auto_gpu(parameters: u64) -> Result<GpuBackend, String> {
    if parameters <= AUTO_GPU_MIN_PARAMETERS {
        return Err(format!(
            "auto: {} parameters, at most {} run on the CPU",
            format_count(parameters),
            format_count(AUTO_GPU_MIN_PARAMETERS)
        ));
    }
    let gpu = open_gpu().map_err(|e| format!("auto: no GPU ({e})"))?;
    match auto_gpu_refusal(parameters, &gpu) {
        Some(reason) => Err(reason),
        None => Ok(gpu),
    }
}

/// Whether a failed GPU load should be retried on the CPU under `auto`.
fn is_gpu_failure(error: &ModelError) -> bool {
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

/// Loads a checkpoint on the device `request` asks for (see
/// [`Device`]), in the format it asks for (see [`Quant`]), merging the
/// adapter when given and reading or writing the converted-weight cache.
/// `auto` picks from the memory estimate of each option against the
/// machine (see [`crate::fit`]). Prints the estimate on stderr first.
pub fn load(request: &LoadRequest) -> CliResult<Loaded> {
    let adapter = match &request.adapter {
        Some(spec) => {
            let lora = pollster::block_on(LoraAdapter::load(LocalDirSource::new(&spec.dir)))
                .map_err(|e| format!("adapter {}: {e}", spec.id))?;
            Some(AdapterOptions::new(lora).with_scale(spec.scale))
        }
        None => None,
    };
    let mut note = None;
    let mut gpu = match request.device {
        Device::Cpu => None,
        Device::Gpu => Some(open_gpu().map_err(|e| format!("--device gpu: {e}"))?),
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
        request.format,
        request.context_length,
        request.device,
        gpu.as_ref(),
    );
    let format = match (&plan, request.format) {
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
        eprintln!(
            "memory (est.): {}; peak RAM about {} with the largest tensor being converted",
            plan.estimate.describe(),
            format_bytes(plan.estimate.total() + transient)
        );
    }
    let cache = request
        .quantized_dir
        .as_ref()
        .map(|root| root.for_format(format))
        .map(|(dir, key)| Rc::new(QuantizedWeights::open(&dir, &key)));
    let options = LoadOptions {
        weight_format: format,
        activations: request.activations,
        context_length: request.context_length,
        adapter,
        adapter_mode: request
            .adapter
            .as_ref()
            .map_or(AdapterMode::default(), |spec| spec.mode),
        weight_cache: cache.clone().map(|c| c as Rc<dyn WeightCache>),
        ..LoadOptions::default()
    };
    let source = || LocalDirSource::new(&request.dir);
    let load_cpu = || -> CliResult<Engine> {
        Ok(Engine::Cpu(pollster::block_on(LanguageModel::load(
            source(),
            CpuBackend,
            &options,
        ))?))
    };
    let (engine, device) = match gpu {
        None => (load_cpu()?, cpu_label()),
        Some(gpu) => {
            let label = gpu_label(&gpu);
            match pollster::block_on(LanguageModel::load(source(), gpu, &options)) {
                Ok(lm) => (Engine::Gpu(lm), label),
                Err(e) if request.device == Device::Auto && is_gpu_failure(&e) => {
                    note = Some(format!("auto: the GPU could not hold the model ({e})"));
                    (load_cpu()?, cpu_label())
                }
                Err(e) => return Err(e.into()),
            }
        }
    };
    let device = match (&engine, request.activations) {
        (Engine::Cpu(_), Activations::F32) => format!("{device} with f32 activations"),
        _ => device,
    };
    let quantized = match &cache {
        Some(cache) => match cache.finish() {
            Ok(outcome) => Some(outcome),
            Err(e) => {
                eprintln!("warning: could not cache the converted weights: {e}");
                None
            }
        },
        None => None,
    };
    Ok(Loaded {
        engine,
        device,
        note,
        format,
        quantized,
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

/// Sampling settings from `generation_config.json`, like `transformers`:
/// greedy unless the checkpoint sets `do_sample`.
pub fn default_sampling(config: &GenerationConfig) -> SamplingParams {
    let mut params = SamplingParams::greedy();
    if config.do_sample == Some(true) {
        params.temperature = config.temperature.unwrap_or(1.0) as f32;
        params.top_k = config.top_k.unwrap_or(0);
        params.top_p = config.top_p.unwrap_or(1.0) as f32;
        params.min_p = config.min_p.unwrap_or(0.0) as f32;
    }
    if let Some(penalty) = config.repetition_penalty {
        params.repetition_penalty = penalty as f32;
    }
    params
}

/// The sampling defaults of a loaded checkpoint: the settings its model
/// card recommends when webslm's table lists it
/// ([`webslm_core::recommended`]), else those of its
/// `generation_config.json` ([`default_sampling`]).
#[derive(Debug, Clone)]
pub struct CheckpointSampling {
    config: SamplingParams,
    recommended: Option<SamplingSet>,
}

impl CheckpointSampling {
    /// `repo` is the Hub repository the checkpoint comes from, if any.
    pub fn new(repo: Option<&str>, model_type: &str, config: &GenerationConfig) -> Self {
        Self {
            config: default_sampling(config),
            recommended: SamplingTable::get()
                .and_then(|table| table.lookup(repo, model_type, config))
                .cloned(),
        }
    }

    /// The defaults of one generation, before the settings it asks for:
    /// `temperature` is the temperature it asks for (`0`, greedy decoding,
    /// leaves the recommendation out) and `kwargs` its template variables
    /// (`enable_thinking` picks the thinking settings).
    pub fn resolve(&self, temperature: Option<f32>, kwargs: &Map<String, Value>) -> SamplingParams {
        match &self.recommended {
            Some(set) if temperature != Some(0.0) => set.for_kwargs(kwargs).params(),
            _ => self.config.clone(),
        }
    }
}

/// The Hub repository a command-line model argument names, `None` for a
/// local checkpoint directory.
pub fn repo_of(arg: &str) -> Option<&str> {
    (!is_local(arg)).then(|| arg.split('@').next().unwrap_or(arg))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recommended_sampling_comes_before_generation_config() {
        let none = GenerationConfig::default();
        let lfm = CheckpointSampling::new(Some("LiquidAI/LFM2.5-350M"), "lfm2", &none);
        let p = lfm.resolve(None, &Map::new());
        assert_eq!(
            (p.temperature, p.top_k, p.repetition_penalty),
            (0.1, 50, 1.05)
        );
        // `--temperature 0` stays greedy, without the recommended penalties.
        let greedy = lfm.resolve(Some(0.0), &Map::new());
        assert!(greedy.is_greedy());
        assert_eq!(greedy.repetition_penalty, 1.0);
        // Other temperatures keep the rest of the recommendation.
        assert_eq!(lfm.resolve(Some(0.5), &Map::new()).top_k, 50);

        // Qwen3: its card's non-thinking settings with `--no-think`.
        let qwen_config = GenerationConfig {
            do_sample: Some(true),
            temperature: Some(0.6),
            top_k: Some(20),
            top_p: Some(0.95),
            ..GenerationConfig::default()
        };
        let qwen = CheckpointSampling::new(Some("Qwen/Qwen3-0.6B@main"), "qwen3", &qwen_config);
        let mut no_think = Map::new();
        no_think.insert("enable_thinking".to_owned(), Value::Bool(false));
        assert_eq!(qwen.resolve(None, &no_think).top_p, 0.8);
        assert_eq!(qwen.resolve(None, &Map::new()).top_p, 0.95);

        // An unlisted checkpoint keeps generation_config.json's settings.
        let other = CheckpointSampling::new(Some("someone/llama"), "llama", &qwen_config);
        assert_eq!(other.resolve(None, &Map::new()).temperature, 0.6);
        let plain = CheckpointSampling::new(None, "llama", &none);
        assert!(plain.resolve(None, &Map::new()).is_greedy());
    }

    #[test]
    fn repositories_of_model_arguments() {
        assert_eq!(
            repo_of("LiquidAI/LFM2.5-350M"),
            Some("LiquidAI/LFM2.5-350M")
        );
        assert_eq!(repo_of("Qwen/Qwen3-0.6B@main"), Some("Qwen/Qwen3-0.6B"));
        // A local checkpoint directory has none.
        let dir = std::env::temp_dir().join(format!("webslm-cli-repo-of-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), "{}").unwrap();
        assert_eq!(repo_of(dir.to_str().unwrap()), None);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn sampling_follows_generation_config() {
        let greedy = default_sampling(&GenerationConfig::default());
        assert!(greedy.is_greedy());
        let qwen = GenerationConfig {
            do_sample: Some(true),
            temperature: Some(0.6),
            top_k: Some(20),
            top_p: Some(0.95),
            ..GenerationConfig::default()
        };
        let params = default_sampling(&qwen);
        assert_eq!(params.temperature, 0.6);
        assert_eq!(params.top_k, 20);
        assert_eq!(params.top_p, 0.95);
        // Sampling values without do_sample are ignored, as in transformers.
        let no_sample = GenerationConfig {
            temperature: Some(0.6),
            ..GenerationConfig::default()
        };
        assert!(default_sampling(&no_sample).is_greedy());
    }

    #[test]
    fn local_adapters_need_their_files() {
        let dir = std::env::temp_dir().join(format!("webslm-cli-adapter-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let arg = dir.to_str().unwrap();
        assert!(!is_local_adapter(arg));
        std::fs::write(dir.join(ADAPTER_CONFIG_FILE), "{}").unwrap();
        assert!(is_local_adapter(arg));
        // The weights are missing.
        assert!(locate_adapter(arg, 1.0, AdapterMode::Unmerged).is_err());
        std::fs::write(dir.join(ADAPTER_WEIGHTS_FILE), "").unwrap();
        let spec = locate_adapter(arg, 0.5, AdapterMode::Unmerged).unwrap();
        assert_eq!(spec.scale, 0.5);
        assert!(spec.id.starts_with("webslm-cli-adapter-"));
        assert!(locate_adapter(arg, f32::NAN, AdapterMode::Unmerged).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn local_directories_need_a_config() {
        let dir = std::env::temp_dir().join(format!("webslm-cli-local-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        assert!(!is_local(dir.to_str().unwrap()));
        std::fs::write(dir.join("config.json"), "{}").unwrap();
        assert!(is_local(dir.to_str().unwrap()));
        let located = locate(dir.to_str().unwrap()).unwrap();
        assert!(located.snapshot.is_none());
        assert!(located.id.starts_with("webslm-cli-local-"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
