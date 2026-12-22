//! Finding a model (local directory, cache, or the Hub) and loading it.

use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::time::Duration;

use indicatif::{ProgressBar, ProgressStyle};
use serde_json::{Map, Value};
use webslm_core::checkpoint::is_gguf_file;
use webslm_core::hub::{RepoRef, format_bytes};
use webslm_core::lora::{ADAPTER_CONFIG_FILE, ADAPTER_WEIGHTS_FILE};
use webslm_core::{GenerationConfig, SamplingParams, SamplingSet, SamplingTable, WeightFormat};
use webslm_hub::{Cache, HubClient, PullEvent, Snapshot};
use webslm_models::AdapterMode;

pub use webslm_models::fit::AUTO_GPU_MIN_PARAMETERS;
pub use webslm_native::load::{
    AdapterSpec, Device, Engine, LoadRequest, Loaded, Quant, QuantizedRoot, cpu_label,
    describe_quantized, gpu_options, open_gpu,
};
pub use webslm_native::source::{ModelSource, gguf_file_name, resolve_local};

use crate::CliResult;

/// Where a model's files are.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Located {
    /// Name shown to the user and used as the API model id: the repository
    /// (`org/name`, with `/file.gguf` when a GGUF file was named), or the
    /// directory or file name for local checkpoints.
    pub id: String,
    /// Directory holding `config.json`, the tokenizer and the weights, or
    /// the path of a GGUF file (whose directory may hold its tokenizer):
    /// what [`open_source`] reads.
    pub dir: PathBuf,
    /// The cache snapshot, for Hub models.
    pub snapshot: Option<Snapshot>,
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
        let key = format!("{}@{}", snapshot.manifest.repo, snapshot.manifest.sha);
        // Each GGUF file of a snapshot is a model of its own.
        Some(match gguf_file_name(&self.dir) {
            Some(file) => QuantizedRoot {
                dir: snapshot.dir.join("quantized").join(&file),
                key: format!("{key}/{file}"),
            },
            None => QuantizedRoot {
                dir: snapshot.dir.join("quantized"),
                key,
            },
        })
    }

    /// The converted-weight cache of a Hub snapshot in `format`: its
    /// directory and key (see [`Located::quantized_root`]).
    pub fn quantized_dir(&self, format: WeightFormat) -> Option<(PathBuf, String)> {
        self.quantized_root().map(|root| root.for_format(format))
    }
}

/// Whether `arg` names a local checkpoint (a directory or a GGUF file)
/// rather than a Hub repository.
pub fn is_local(arg: &str) -> bool {
    resolve_local(Path::new(arg)).is_some()
}

/// Opens a [`Located::dir`]: a checkpoint directory, or a GGUF file (with
/// the files of its directory).
pub fn open_source(path: &Path) -> CliResult<ModelSource> {
    Ok(webslm_native::source::open_source(path)?)
}

/// Name of a local checkpoint: its directory or file name.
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
    locate_file(arg, None)
}

/// Splits `org/name[@revision]/file.gguf` into the repository and the file.
pub fn split_gguf_arg(arg: &str) -> (&str, Option<&str>) {
    if !is_gguf_file(arg) {
        return (arg, None);
    }
    let mut parts = arg.splitn(3, '/');
    match (parts.next(), parts.next(), parts.next()) {
        (Some(org), Some(name), Some(file)) if !org.is_empty() && !name.is_empty() => {
            (&arg[..org.len() + 1 + name.len()], Some(file))
        }
        _ => (arg, None),
    }
}

/// Like [`locate`], with the GGUF file to run: `file` (`--file`), or the
/// one named in `org/name/file.gguf`; a repository holding only GGUF files
/// gets its preferred one.
pub fn locate_file(arg: &str, file: Option<&str>) -> CliResult<Located> {
    let path = Path::new(arg);
    let local = match file {
        Some(file) if path.is_dir() => Some(path.join(file)),
        _ => resolve_local(path),
    };
    if let Some(dir) = local {
        if !dir.exists() {
            return Err(format!("{} does not exist", dir.display()).into());
        }
        return Ok(Located {
            id: local_id(&dir),
            dir,
            snapshot: None,
        });
    }
    let (repo, named) = split_gguf_arg(arg);
    locate_repo(repo, file.or(named))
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
        locate_repo(arg, None)?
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

fn locate_repo(arg: &str, file: Option<&str>) -> CliResult<Located> {
    let reference: RepoRef = arg.parse().map_err(|e| {
        if Path::new(arg).exists() {
            format!("{arg} is not a checkpoint directory (no config.json or GGUF file)")
        } else {
            format!("{e}")
        }
    })?;
    let cache = Cache::from_env()?;
    let snapshot = match find_cached(&cache, &reference, file) {
        Some(snapshot) => snapshot,
        None => {
            // Another file of a commit in the cache: not a newer commit.
            let cached = cache.snapshot(&reference).filter(|_| file.is_none());
            let pinned = RepoRef {
                repo: reference.repo.clone(),
                revision: cached
                    .map(|s| s.manifest.sha)
                    .or_else(|| reference.revision.clone()),
            };
            pull_with_progress(&cache, &pinned, file)?
        }
    };
    let dir = weights_path(&snapshot, file);
    Ok(Located {
        id: match file {
            Some(file) => format!("{}/{file}", reference.repo),
            None => reference.repo.clone(),
        },
        dir,
        snapshot: Some(snapshot),
    })
}

/// [`webslm_hub::find_cached`], with its note on stderr.
pub fn find_cached(cache: &Cache, reference: &RepoRef, file: Option<&str>) -> Option<Snapshot> {
    let found = webslm_hub::find_cached(&HubClient::from_env(), cache, reference, file)?;
    if let Some(note) = &found.note {
        eprintln!("warning: {note}");
    }
    Some(found.snapshot)
}

/// What to load from a snapshot ([`Located::dir`]): `file`, else the GGUF
/// file it runs, else its directory.
pub fn weights_path(snapshot: &Snapshot, file: Option<&str>) -> PathBuf {
    match file.map(str::to_owned).or_else(|| snapshot.manifest.gguf()) {
        Some(file) => snapshot.dir.join(file),
        None => resolve_local(&snapshot.dir).unwrap_or_else(|| snapshot.dir.clone()),
    }
}

fn bar_style() -> ProgressStyle {
    ProgressStyle::with_template(
        "{msg:28!} [{bar:30}] {bytes:>10}/{total_bytes:<10} {bytes_per_sec:>12} {eta:>4}",
    )
    .unwrap_or_else(|_| ProgressStyle::default_bar())
    .progress_chars("=> ")
}

/// Pulls a repository into the cache (with the GGUF file `file` as its
/// weights when given), with one progress bar per file on stderr.
pub fn pull_with_progress(
    cache: &Cache,
    reference: &RepoRef,
    file: Option<&str>,
) -> CliResult<Snapshot> {
    let client = HubClient::from_env();
    eprintln!("pulling {reference}");
    let bar: RefCell<Option<ProgressBar>> = RefCell::new(None);
    let snapshot =
        webslm_hub::pull_file(&client, cache, reference, file, &mut |event| match event {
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

/// The `webslm_native` load (see [`webslm_native::load()`]), printing the
/// memory estimate to stderr before the weights are read and a warning
/// when the converted weights could not be cached.
pub fn load(request: &LoadRequest) -> CliResult<Loaded> {
    let loaded = webslm_native::load(request, &mut |line| eprintln!("{line}"))?;
    if let Some(error) = &loaded.quantized_error {
        eprintln!("warning: could not cache the converted weights: {error}");
    }
    Ok(loaded)
}

/// Total number of values in the checkpoint's tensors, from their headers.
pub fn checkpoint_parameters(dir: &Path) -> CliResult<u64> {
    Ok(webslm_native::load::checkpoint_parameters(dir)?)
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
/// local checkpoint.
pub fn repo_of(arg: &str) -> Option<&str> {
    let (repo, _) = split_gguf_arg(arg);
    (!is_local(arg)).then(|| repo.split('@').next().unwrap_or(repo))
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

    /// A snapshot runs a file its manifest lists, not a download in progress
    /// that the directory also holds.
    #[test]
    fn snapshots_run_the_files_of_their_manifest() {
        let dir = std::env::temp_dir().join(format!("webslm-cli-weights-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        for name in ["m-Q8_0.gguf", "m-Q4_K_M.gguf"] {
            std::fs::write(dir.join(name), b"GGUF").unwrap();
        }
        let file = webslm_core::hub::RepoFile {
            name: "m-Q4_K_M.gguf".to_owned(),
            size: Some(4),
            sha256: None,
            blob_id: None,
        };
        let snapshot = Snapshot {
            dir: dir.clone(),
            manifest: webslm_hub::Manifest {
                repo: "org/m".to_owned(),
                revision: "main".to_owned(),
                sha: "0".repeat(40),
                files: vec![file],
                created_unix: 0,
            },
        };
        assert_eq!(weights_path(&snapshot, None), dir.join("m-Q4_K_M.gguf"));
        assert_eq!(
            weights_path(&snapshot, Some("m-Q8_0.gguf")),
            dir.join("m-Q8_0.gguf")
        );
        let _ = std::fs::remove_dir_all(&dir);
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

    #[test]
    fn gguf_files_and_references() {
        let dir = std::env::temp_dir().join(format!("webslm-cli-gguf-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("m-Q4_K_M.gguf"), b"GGUF").unwrap();
        std::fs::write(dir.join("m-Q8_0.gguf"), b"GGUF").unwrap();
        assert!(is_local(dir.to_str().unwrap()));
        let file = dir.join("m-Q4_K_M.gguf");
        let located = locate_file(dir.to_str().unwrap(), Some("m-Q4_K_M.gguf")).unwrap();
        assert_eq!(
            (located.dir, located.id),
            (file, "m-Q4_K_M.gguf".to_owned())
        );
        assert!(locate_file(dir.to_str().unwrap(), Some("missing.gguf")).is_err());
        let _ = std::fs::remove_dir_all(&dir);

        assert_eq!(
            split_gguf_arg("org/name@main/sub/m.Q8_0.gguf"),
            ("org/name@main", Some("sub/m.Q8_0.gguf"))
        );
        assert_eq!(split_gguf_arg("org/name"), ("org/name", None));
        assert_eq!(split_gguf_arg("m.gguf"), ("m.gguf", None));
        assert_eq!(repo_of("org/name/m.gguf"), Some("org/name"));
    }
}
