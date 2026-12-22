//! Where checkpoint files come from.
//!
//! [`WeightSource`] abstracts "read this file, or this byte range of it".
//! Natively, [`LocalDirSource`] reads a directory laid out like a Hugging Face
//! repository. In the browser (milestone 7) the same trait will be
//! implemented on top of `fetch` with HTTP `Range` headers, so tensors are
//! downloaded one by one and never all at once.
//!
//! Other sources are plain implementations of the trait: [`FilesSource`]
//! serves bytes already in memory, and a custom `fetch` (OPFS, IndexedDB, a
//! mirror) is one more impl. [`RecordingSource`] wraps any of them and
//! reports the SHA-256 of every file read whole.
//!
//! The trait uses `async fn` without a `Send` bound: browser futures wrap
//! JavaScript promises, which are not `Send`.

use std::cell::RefCell;
use std::collections::HashMap;
use std::fs::File;
use std::io::{ErrorKind, Read, Seek, SeekFrom};
use std::ops::Range;
use std::path::{Component, Path, PathBuf};

use sha2::{Digest, Sha256};

use crate::error::{Error, Result};

/// Read access to the files of a checkpoint.
///
/// File names are relative to the checkpoint root and use `/` separators,
/// e.g. `"config.json"` or `"model-00001-of-00002.safetensors"`.
// Futures are deliberately not `Send` (browser promises are not); callers
// that need `Send` futures can wrap a source of their own.
#[allow(async_fn_in_trait)]
pub trait WeightSource {
    /// Reads a whole file (`range: None`) or the byte range `range` of it.
    ///
    /// A missing file must be reported as [`Error::NotFound`] so callers can
    /// probe optional files. A range that ends past the end of the file is
    /// an error.
    async fn read(&self, file: &str, range: Option<Range<u64>>) -> Result<Vec<u8>>;

    /// Lists the files of the checkpoint, when the source can (a local
    /// directory can, a plain HTTP server cannot). Used as a fallback to find
    /// safetensors files with non-standard names.
    async fn list(&self) -> Result<Option<Vec<String>>> {
        Ok(None)
    }
}

impl<S: WeightSource + ?Sized> WeightSource for &S {
    async fn read(&self, file: &str, range: Option<Range<u64>>) -> Result<Vec<u8>> {
        (**self).read(file, range).await
    }

    async fn list(&self) -> Result<Option<Vec<String>>> {
        (**self).list().await
    }
}

/// Reads a file that may legitimately be absent: `Ok(None)` when the source
/// reports [`Error::NotFound`].
pub async fn read_optional<S: WeightSource + ?Sized>(
    source: &S,
    file: &str,
) -> Result<Option<Vec<u8>>> {
    match source.read(file, None).await {
        Ok(bytes) => Ok(Some(bytes)),
        Err(e) if e.is_not_found() => Ok(None),
        Err(e) => Err(e),
    }
}

/// A checkpoint stored in a local directory (native targets).
#[derive(Debug, Clone)]
pub struct LocalDirSource {
    root: PathBuf,
}

impl LocalDirSource {
    /// Serves the files under `root`.
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    /// The directory this source reads from.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Resolves `file` under the root, refusing absolute paths and `..` so a
    /// crafted shard index cannot read outside the checkpoint.
    fn resolve(&self, file: &str) -> Result<PathBuf> {
        let relative = Path::new(file);
        let safe = relative
            .components()
            .all(|c| matches!(c, Component::Normal(_) | Component::CurDir));
        if !safe || file.is_empty() {
            return Err(Error::Read {
                file: file.to_owned(),
                reason: "file names must be relative paths inside the checkpoint".to_owned(),
            });
        }
        Ok(self.root.join(relative))
    }
}

impl WeightSource for LocalDirSource {
    async fn read(&self, file: &str, range: Option<Range<u64>>) -> Result<Vec<u8>> {
        let path = self.resolve(file)?;
        let io_err = |e: std::io::Error| {
            if e.kind() == ErrorKind::NotFound {
                Error::NotFound {
                    file: file.to_owned(),
                }
            } else {
                Error::Read {
                    file: file.to_owned(),
                    reason: e.to_string(),
                }
            }
        };
        let Some(range) = range else {
            return std::fs::read(&path).map_err(io_err);
        };
        if range.end < range.start {
            return Err(Error::Read {
                file: file.to_owned(),
                reason: format!("reversed range {}..{}", range.start, range.end),
            });
        }
        let past_the_end = || Error::Read {
            file: file.to_owned(),
            reason: format!(
                "range {}..{} ends past the end of the file",
                range.start, range.end
            ),
        };
        let mut handle = File::open(&path).map_err(io_err)?;
        // Checked before allocating: the range may come from a corrupt header.
        if range.end > handle.metadata().map_err(io_err)?.len() {
            return Err(past_the_end());
        }
        let len = usize::try_from(range.end - range.start).map_err(|_| Error::Read {
            file: file.to_owned(),
            reason: "range does not fit in memory".to_owned(),
        })?;
        handle.seek(SeekFrom::Start(range.start)).map_err(io_err)?;
        let mut buf = vec![0; len];
        handle.read_exact(&mut buf).map_err(|e| {
            if e.kind() == ErrorKind::UnexpectedEof {
                past_the_end()
            } else {
                io_err(e)
            }
        })?;
        Ok(buf)
    }

    async fn list(&self) -> Result<Option<Vec<String>>> {
        let entries = std::fs::read_dir(&self.root).map_err(|e| Error::Read {
            file: self.root.display().to_string(),
            reason: e.to_string(),
        })?;
        let mut names = Vec::new();
        for entry in entries.flatten() {
            if entry.file_type().is_ok_and(|t| t.is_file())
                && let Some(name) = entry.file_name().to_str()
            {
                names.push(name.to_owned());
            }
        }
        names.sort();
        Ok(Some(names))
    }
}

/// Files held in memory, keyed by name: bytes a page already has (OPFS,
/// IndexedDB, a user upload, a training job's output) or test fixtures.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FilesSource(pub HashMap<String, Vec<u8>>);

impl FilesSource {
    /// An empty source.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds or replaces a file.
    pub fn insert(&mut self, file: impl Into<String>, bytes: impl Into<Vec<u8>>) {
        self.0.insert(file.into(), bytes.into());
    }
}

impl From<HashMap<String, Vec<u8>>> for FilesSource {
    fn from(files: HashMap<String, Vec<u8>>) -> Self {
        Self(files)
    }
}

impl<K: Into<String>, V: Into<Vec<u8>>> FromIterator<(K, V)> for FilesSource {
    fn from_iter<I: IntoIterator<Item = (K, V)>>(iter: I) -> Self {
        Self(
            iter.into_iter()
                .map(|(k, v)| (k.into(), v.into()))
                .collect(),
        )
    }
}

impl WeightSource for FilesSource {
    async fn read(&self, file: &str, range: Option<Range<u64>>) -> Result<Vec<u8>> {
        let bytes = self.0.get(file).ok_or_else(|| Error::NotFound {
            file: file.to_owned(),
        })?;
        let Some(range) = range else {
            return Ok(bytes.clone());
        };
        let slice = usize::try_from(range.start)
            .ok()
            .zip(usize::try_from(range.end).ok())
            .and_then(|(start, end)| bytes.get(start..end))
            .ok_or_else(|| Error::Read {
                file: file.to_owned(),
                reason: format!(
                    "range {}..{} is outside the {}-byte file",
                    range.start,
                    range.end,
                    bytes.len()
                ),
            })?;
        Ok(slice.to_vec())
    }

    async fn list(&self) -> Result<Option<Vec<String>>> {
        let mut names: Vec<String> = self.0.keys().cloned().collect();
        names.sort();
        Ok(Some(names))
    }
}

/// What was read from one file through a [`RecordingSource`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FileRecord {
    /// File name.
    pub file: String,
    /// Hex SHA-256 of the file, known when it was read whole (configs,
    /// tokenizer, template). Safetensors files are read by ranges and stay
    /// `None` for now; hashing them (or verifying them against the Hub's
    /// LFS hashes) plugs in here.
    pub sha256: Option<String>,
    /// Bytes actually transferred, all reads included.
    pub bytes_read: u64,
    /// Number of read calls.
    pub reads: u64,
}

/// Wraps a source and records every file read through it, with the
/// SHA-256 of whole-file reads, so an application can check which bytes a
/// model was built from.
#[derive(Debug, Default)]
pub struct RecordingSource<S> {
    inner: S,
    records: RefCell<Vec<FileRecord>>,
}

impl<S> RecordingSource<S> {
    /// Starts recording reads of `inner`.
    pub fn new(inner: S) -> Self {
        Self {
            inner,
            records: RefCell::new(Vec::new()),
        }
    }

    /// The files read so far, in first-read order.
    pub fn records(&self) -> Vec<FileRecord> {
        self.records.borrow().clone()
    }

    /// The wrapped source.
    pub fn into_inner(self) -> S {
        self.inner
    }

    fn record(&self, file: &str, bytes: &[u8], whole: bool) {
        let mut records = self.records.borrow_mut();
        let index = match records.iter().position(|r| r.file == file) {
            Some(i) => i,
            None => {
                records.push(FileRecord {
                    file: file.to_owned(),
                    ..FileRecord::default()
                });
                records.len() - 1
            }
        };
        let record = &mut records[index];
        record.bytes_read += bytes.len() as u64;
        record.reads += 1;
        if whole {
            record.sha256 = Some(sha256_hex(bytes));
        }
    }
}

impl<S: WeightSource> WeightSource for RecordingSource<S> {
    async fn read(&self, file: &str, range: Option<Range<u64>>) -> Result<Vec<u8>> {
        let whole = range.is_none();
        let bytes = self.inner.read(file, range).await?;
        self.record(file, &bytes, whole);
        Ok(bytes)
    }

    async fn list(&self) -> Result<Option<Vec<String>>> {
        self.inner.list().await
    }
}

/// Lowercase hex SHA-256 of `bytes`.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use pollster::block_on;

    fn temp_dir(tag: &str) -> PathBuf {
        // `std::env::temp_dir` and `std::process::id` panic on WASI, where
        // `cargo xtask test-wasm` runs these tests too.
        let root = if cfg!(target_os = "wasi") {
            std::env::var_os("TMPDIR").map_or_else(|| "/tmp".into(), PathBuf::from)
        } else {
            std::env::temp_dir()
        };
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap();
        let dir = root.join(format!("webslm-source-{tag}-{}", now.as_nanos()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn local_dir_reads_files_and_ranges() {
        let dir = temp_dir("ranges");
        std::fs::write(dir.join("a.bin"), b"0123456789").unwrap();
        let source = LocalDirSource::new(&dir);

        assert_eq!(block_on(source.read("a.bin", None)).unwrap(), b"0123456789");
        assert_eq!(block_on(source.read("a.bin", Some(2..5))).unwrap(), b"234");
        assert!(block_on(source.read("a.bin", Some(8..12))).is_err());
        // A range from a corrupt header is refused, not allocated.
        for range in [0..1 << 60, 1 << 62..(1 << 62) + 4, 4..u64::MAX] {
            let err = block_on(source.read("a.bin", Some(range))).unwrap_err();
            assert!(err.to_string().contains("ends past the end"), "{err}");
        }
        assert!(
            block_on(source.read("missing.bin", None))
                .unwrap_err()
                .is_not_found()
        );
        assert_eq!(
            block_on(read_optional(&source, "missing.bin")).unwrap(),
            None
        );
        let listed = block_on(source.list()).unwrap().unwrap();
        assert!(listed.contains(&"a.bin".to_owned()));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn local_dir_refuses_escaping_paths() {
        let source = LocalDirSource::new(temp_dir("escape"));
        for name in ["../secret", "/etc/passwd", ""] {
            let err = block_on(source.read(name, None)).unwrap_err();
            assert!(matches!(err, Error::Read { .. }), "{name}: {err}");
        }
    }

    #[test]
    fn files_source_serves_ranges() {
        let mut source = FilesSource::new();
        source.insert("f", b"abcdef".to_vec());
        assert_eq!(block_on(source.read("f", Some(1..3))).unwrap(), b"bc");
        assert!(block_on(source.read("f", Some(4..9))).is_err());
        assert!(block_on(source.read("g", None)).unwrap_err().is_not_found());
        // Works through a reference too.
        let by_ref: &FilesSource = &source;
        assert_eq!(
            block_on(WeightSource::read(&by_ref, "f", None)).unwrap(),
            b"abcdef"
        );
    }

    #[test]
    fn files_source_from_a_map() {
        let source: FilesSource = [("b", b"2".to_vec()), ("a", b"1".to_vec())]
            .into_iter()
            .collect();
        assert_eq!(block_on(source.list()).unwrap().unwrap(), ["a", "b"]);
        let map: HashMap<String, Vec<u8>> = source.0.clone();
        assert_eq!(FilesSource::from(map), source);
    }

    #[test]
    fn recording_source_hashes_whole_reads() {
        let source = RecordingSource::new(FilesSource::from_iter([
            ("a", b"abc".to_vec()),
            ("w", vec![0; 16]),
        ]));
        block_on(source.read("a", None)).unwrap();
        block_on(source.read("w", Some(0..8))).unwrap();
        block_on(source.read("w", Some(8..16))).unwrap();
        assert!(block_on(source.read("missing", None)).is_err());
        let records = source.records();
        assert_eq!(records.len(), 2);
        assert_eq!(
            records[0].sha256.as_deref(),
            Some("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
        );
        assert_eq!(
            (
                records[1].bytes_read,
                records[1].reads,
                records[1].sha256.clone()
            ),
            (16, 2, None)
        );
    }
}
