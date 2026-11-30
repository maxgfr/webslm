//! Finding a model (local directory, cache, or the Hub) and loading it.

use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::time::Duration;

use indicatif::{ProgressBar, ProgressStyle};
use webslm_core::hub::{RepoRef, format_bytes};
use webslm_core::{GenerationConfig, LocalDirSource, SamplingParams, WeightFormat};
use webslm_cpu::CpuBackend;
use webslm_hub::{Cache, HubClient, PullEvent, Snapshot};
use webslm_models::{LanguageModel, LoadOptions};

use crate::CliResult;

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

/// Loads a checkpoint directory on the CPU backend.
pub fn load(
    dir: &Path,
    format: WeightFormat,
    context_length: Option<usize>,
) -> CliResult<LanguageModel<CpuBackend>> {
    let options = LoadOptions {
        weight_format: format,
        context_length,
        ..LoadOptions::default()
    };
    Ok(pollster::block_on(LanguageModel::load(
        LocalDirSource::new(dir),
        CpuBackend,
        &options,
    ))?)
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

#[cfg(test)]
mod tests {
    use super::*;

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
