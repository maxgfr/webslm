//! Checkpoints on disk: a directory, or one GGUF file seen as a checkpoint.

use std::ops::Range;
use std::path::{Path, PathBuf};

use webslm_core::checkpoint::{Checkpoint, is_gguf_file};
use webslm_core::gguf::GgufSource;
use webslm_core::hub::pick_gguf;
use webslm_core::{LocalDirSource, WeightFormat, WeightSource};

/// The file name of `path` when it is a GGUF file.
pub fn gguf_file_name(path: &Path) -> Option<String> {
    let name = path.file_name()?.to_str()?;
    (is_gguf_file(name) && path.is_file()).then(|| name.to_owned())
}

/// What to load from a local path: a GGUF file as is; a directory with
/// safetensors weights as is; a directory with GGUF files only, its
/// preferred one ([`pick_gguf`]); a directory with a `config.json` (or the
/// `model_index.json` of a text-to-image pipeline), as is.
pub fn resolve_local(path: &Path) -> Option<PathBuf> {
    if gguf_file_name(path).is_some() {
        return Some(path.to_path_buf());
    }
    if !path.is_dir() {
        return None;
    }
    let names: Vec<String> = std::fs::read_dir(path)
        .ok()?
        .flatten()
        .filter(|e| e.file_type().is_ok_and(|t| t.is_file()))
        .filter_map(|e| e.file_name().to_str().map(str::to_owned))
        .collect();
    let safetensors = names.iter().any(|n| n.ends_with(".safetensors"));
    match pick_gguf(&names) {
        Some(file) if !safetensors => Some(path.join(file)),
        _ => (path.join("config.json").is_file()
            || (path.join("encoder/config.json").is_file()
                && webslm_core::decision::DECISION_CONFIGS
                    .iter()
                    .any(|name| path.join(name).is_file()))
            || path
                .join(webslm_core::diffusion::MODEL_INDEX_FILE)
                .is_file())
        .then(|| path.to_path_buf()),
    }
}

/// A checkpoint on disk: a directory, or one GGUF file seen as one (with
/// the tokenizer files of its directory, see [`GgufSource`]).
#[derive(Debug)]
pub enum ModelSource {
    Dir(webslm_core::decision::DecisionSource<LocalDirSource>),
    Gguf(Box<GgufSource<LocalDirSource>>),
}

impl WeightSource for ModelSource {
    async fn read(&self, file: &str, range: Option<Range<u64>>) -> webslm_core::Result<Vec<u8>> {
        match self {
            Self::Dir(dir) => dir.read(file, range).await,
            Self::Gguf(gguf) => gguf.read(file, range).await,
        }
    }

    async fn list(&self) -> webslm_core::Result<Option<Vec<String>>> {
        match self {
            Self::Dir(dir) => dir.list().await,
            Self::Gguf(gguf) => gguf.list().await,
        }
    }
}

/// Opens a checkpoint path: a directory, or a GGUF file.
pub fn open_source(path: &Path) -> webslm_core::Result<ModelSource> {
    match (gguf_file_name(path), path.parent()) {
        (Some(file), Some(parent)) => {
            let source = pollster::block_on(GgufSource::open(LocalDirSource::new(parent), file))?;
            Ok(ModelSource::Gguf(Box::new(source)))
        }
        _ => Ok(ModelSource::Dir(pollster::block_on(
            webslm_core::decision::DecisionSource::open(LocalDirSource::new(path)),
        )?)),
    }
}

/// The format the checkpoint's matrices are stored in, when pre-quantized
/// (a `Q8_0` GGUF file, a `webslm export --quant q8` checkpoint).
pub fn prequantized_format(path: &Path) -> Option<WeightFormat> {
    let source = open_source(path).ok()?;
    pollster::block_on(Checkpoint::open(source))
        .ok()?
        .prequantized_format()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_gguf_files() {
        let dir = std::env::temp_dir().join(format!("webslm-native-gguf-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("m-Q4_K_M.gguf"), b"GGUF").unwrap();
        std::fs::write(dir.join("m-Q8_0.gguf"), b"GGUF").unwrap();
        // A directory of GGUF files runs its preferred one.
        assert_eq!(resolve_local(&dir), Some(dir.join("m-Q8_0.gguf")));
        let file = dir.join("m-Q4_K_M.gguf");
        assert_eq!(resolve_local(&file), Some(file.clone()));
        assert_eq!(gguf_file_name(&file).as_deref(), Some("m-Q4_K_M.gguf"));
        assert_eq!(gguf_file_name(&dir), None);
        // Safetensors weights win in a directory holding both.
        std::fs::write(dir.join("config.json"), "{}").unwrap();
        std::fs::write(dir.join("model.safetensors"), b"").unwrap();
        assert_eq!(resolve_local(&dir), Some(dir.clone()));
        assert!(matches!(open_source(&dir), Ok(ModelSource::Dir(_))));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
