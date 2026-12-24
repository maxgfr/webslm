//! Converted (quantized) weights cached on disk next to a snapshot, so that
//! loading a model again skips the conversion.
//!
//! ```text
//! <root>/<org>/<name>/<sha>/quantized/<format>/weights.webslmq
//! ```
//!
//! One file per snapshot and load format, written during the first load
//! (each weight as it is converted, then an index) under a temporary name
//! and renamed into place, so a file that exists is complete. Later loads
//! memory-map it (or read it, where mapping fails) and decode each weight
//! from it after checking its CRC-32.
//!
//! The file format is [`webslm_core::weight_file`]'s, shared with the npm
//! package's cache. A file whose versions or key (repository, commit,
//! format) differ, or that fails a check, is ignored and written again.
//! A load that needs weights the file does not hold (a model loaded with
//! its multi-token prediction head after a plain load) converts them and
//! writes a new file holding the old weights (copied, not decoded) and the
//! new ones, renamed over the old one: no load ever deletes a valid file.

use std::cell::RefCell;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use webslm_core::weight_file::{self, Entries, WeightFileWriter};
use webslm_core::{HostWeight, WeightCache, WeightFormat};

use crate::cache::writer_id;
use crate::{Result, io_error};

/// Name of the cache file in its directory.
pub const QUANTIZED_FILE: &str = weight_file::FILE_NAME;

/// Version of the file layout; files of another version are rebuilt.
pub const FORMAT_VERSION: u32 = weight_file::FORMAT_VERSION;

/// The bytes of a cache file.
enum Bytes {
    Mapped(memmap2::Mmap),
    Read(Vec<u8>),
}

impl Bytes {
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Mapped(map) => map,
            Self::Read(bytes) => bytes,
        }
    }
}

enum State {
    /// A valid file: weights are read from it.
    Reading {
        bytes: Bytes,
        entries: Entries,
        hits: usize,
        misses: usize,
        /// Weights found in the file but damaged.
        damaged: usize,
        /// Weights the file does not hold, converted by this load: a new
        /// file with the old weights and these (from the first one put).
        extended: Option<Extension>,
    },
    /// No valid file: converted weights are written to a temporary one.
    Writing {
        out: BufWriter<File>,
        tmp: PathBuf,
        writer: WeightFileWriter,
        error: Option<std::io::Error>,
    },
    /// Nothing to do (the directory is not writable, or finished).
    Off,
}

/// A new file being written with a valid file's weights and more.
struct Extension {
    out: BufWriter<File>,
    tmp: PathBuf,
    writer: WeightFileWriter,
    error: Option<std::io::Error>,
}

/// What [`QuantizedWeights::finish`] did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QuantizedOutcome {
    /// Weights came from the file; `misses` were converted (weights the
    /// file did not hold are added to it; when some were damaged, the file
    /// is removed instead, to be rebuilt by the next load).
    Reused {
        weights: usize,
        bytes: u64,
        misses: usize,
    },
    /// The converted weights were written to the file.
    Written {
        weights: usize,
        bytes: u64,
        path: PathBuf,
    },
    /// Nothing was read or written.
    Unused,
}

/// A [`WeightCache`] backed by one file (see the module docs).
pub struct QuantizedWeights {
    path: PathBuf,
    key: String,
    state: RefCell<State>,
}

impl std::fmt::Debug for QuantizedWeights {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("QuantizedWeights")
            .field("path", &self.path)
            .field("key", &self.key)
            .field("reading", &self.is_hit())
            .finish()
    }
}

impl QuantizedWeights {
    /// Opens the cache in `dir` for `key` (e.g. `"org/name@sha q8_0"`):
    /// reads the file when it is valid for `key`, else prepares to write
    /// it. Never fails: a cache that cannot be used is off.
    pub fn open(dir: &Path, key: &str) -> Self {
        remove_abandoned(dir);
        let path = dir.join(QUANTIZED_FILE);
        let state = match read_file(&path, key) {
            Some((bytes, entries)) => State::Reading {
                bytes,
                entries,
                hits: 0,
                misses: 0,
                damaged: 0,
                extended: None,
            },
            None => start_writing(dir, &path).unwrap_or(State::Off),
        };
        Self {
            path,
            key: key.to_owned(),
            state: RefCell::new(state),
        }
    }

    /// The cache file.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Whether weights are read from an existing file.
    pub fn is_hit(&self) -> bool {
        matches!(*self.state.borrow(), State::Reading { .. })
    }

    /// Ends the load: writes the index and moves the file into place, or
    /// releases the file read. Call it once the model is loaded.
    pub fn finish(&self) -> Result<QuantizedOutcome> {
        match std::mem::replace(&mut *self.state.borrow_mut(), State::Off) {
            State::Reading {
                bytes,
                hits,
                misses,
                damaged,
                extended,
                ..
            } => {
                let size = bytes.as_slice().len() as u64;
                drop(bytes);
                if damaged > 0 {
                    // Stale or damaged: let the next load write it again.
                    if let Some(extension) = extended {
                        let _ = fs::remove_file(&extension.tmp);
                    }
                    let _ = fs::remove_file(&self.path);
                } else if let Some(Extension {
                    out,
                    tmp,
                    writer,
                    error,
                }) = extended
                {
                    // The file with the weights this load added replaces
                    // it; on failure the old file stays.
                    let written = finish_writing(out, &writer, &self.key, error)
                        .and_then(|()| fs::rename(&tmp, &self.path));
                    if written.is_err() {
                        let _ = fs::remove_file(&tmp);
                    }
                }
                Ok(QuantizedOutcome::Reused {
                    weights: hits,
                    bytes: size,
                    misses,
                })
            }
            State::Writing {
                out,
                tmp,
                writer,
                error,
            } => {
                let written = finish_writing(out, &writer, &self.key, error)
                    .and_then(|()| fs::rename(&tmp, &self.path));
                if let Err(e) = written {
                    let _ = fs::remove_file(&tmp);
                    return Err(io_error(&self.path, e));
                }
                if writer.is_empty() {
                    let _ = fs::remove_file(&self.path);
                    return Ok(QuantizedOutcome::Unused);
                }
                Ok(QuantizedOutcome::Written {
                    weights: writer.len(),
                    bytes: fs::metadata(&self.path).map_or(0, |m| m.len()),
                    path: self.path.clone(),
                })
            }
            State::Off => Ok(QuantizedOutcome::Unused),
        }
    }
}

impl Drop for QuantizedWeights {
    fn drop(&mut self) {
        // A load that failed (or was never finished) leaves no temporary
        // file behind.
        match &*self.state.borrow() {
            State::Writing { tmp, .. }
            | State::Reading {
                extended: Some(Extension { tmp, .. }),
                ..
            } => {
                let _ = fs::remove_file(tmp);
            }
            _ => {}
        }
    }
}

impl WeightCache for QuantizedWeights {
    fn get(&self, name: &str, format: WeightFormat) -> Option<HostWeight> {
        let mut state = self.state.borrow_mut();
        let State::Reading {
            bytes,
            entries,
            hits,
            misses,
            damaged,
            ..
        } = &mut *state
        else {
            return None;
        };
        let entry = entries.get(name, format);
        let weight = entry.and_then(|entry| {
            let range = entry.range();
            let data = bytes
                .as_slice()
                .get(range.start as usize..range.end as usize)?;
            entry.decode(data)
        });
        match (&weight, entry) {
            (Some(_), _) => *hits += 1,
            (None, Some(_)) => {
                *misses += 1;
                *damaged += 1;
            }
            (None, None) => *misses += 1,
        }
        weight
    }

    fn put(&self, name: &str, format: WeightFormat, weight: &HostWeight) {
        let mut state = self.state.borrow_mut();
        let (out, writer, error) = match &mut *state {
            State::Writing {
                out, writer, error, ..
            } => (out, writer, error),
            State::Reading {
                bytes,
                entries,
                damaged: 0,
                extended,
                ..
            } => {
                if extended.is_none() {
                    *extended = extend(&self.path, bytes.as_slice(), entries);
                }
                match extended {
                    Some(Extension {
                        out, writer, error, ..
                    }) => (out, writer, error),
                    None => return,
                }
            }
            _ => return,
        };
        if error.is_some() {
            return;
        }
        if let Err(e) = out.write_all(&writer.add(name, format, weight)) {
            *error = Some(e);
        }
    }
}

/// Starts a new file holding every weight of the valid file `bytes`
/// (copied as they are), to which a load adds the weights it lacked.
fn extend(path: &Path, bytes: &[u8], entries: &Entries) -> Option<Extension> {
    let tmp = path.with_extension(format!("{}.tmp", writer_id()));
    let mut out = BufWriter::with_capacity(1 << 20, File::create(&tmp).ok()?);
    let mut writer = WeightFileWriter::new();
    let mut copied = out.write_all(&weight_file::header());
    // In file order, so the copy reads the old file once, front to back.
    let mut old: Vec<_> = entries.iter().collect();
    old.sort_by_key(|entry| entry.range().start);
    for entry in old {
        if copied.is_err() {
            break;
        }
        let range = entry.range();
        let Some(data) = bytes.get(range.start as usize..range.end as usize) else {
            copied = Err(std::io::Error::other("an entry past the end of the file"));
            break;
        };
        copied = out.write_all(&writer.add_copy(entry, data));
    }
    if copied.is_err() {
        drop(out);
        let _ = fs::remove_file(&tmp);
        return None;
    }
    Some(Extension {
        out,
        tmp,
        writer,
        error: None,
    })
}

/// Removes the temporary files (each up to the size of the model) of loads
/// that were killed: not written to for an hour.
fn remove_abandoned(dir: &Path) {
    let Ok(files) = fs::read_dir(dir) else {
        return;
    };
    for file in files.flatten() {
        let name = file.file_name();
        // `weights.<process>.tmp` or `weights.<process>.<number>.tmp`.
        let temporary = name
            .to_str()
            .and_then(|n| n.strip_prefix("weights.")?.strip_suffix(".tmp"))
            .is_some_and(|w| w.bytes().all(|b| b.is_ascii_digit() || b == b'.'));
        let age = || {
            let modified = file.metadata().ok()?.modified().ok()?;
            SystemTime::now().duration_since(modified).ok()
        };
        if temporary && age().is_some_and(|age| age > Duration::from_secs(3600)) {
            let _ = fs::remove_file(file.path());
        }
    }
}

fn start_writing(dir: &Path, path: &Path) -> Option<State> {
    fs::create_dir_all(dir).ok()?;
    let tmp = path.with_extension(format!("{}.tmp", writer_id()));
    let mut out = BufWriter::with_capacity(1 << 20, File::create(&tmp).ok()?);
    if out.write_all(&weight_file::header()).is_err() {
        let _ = fs::remove_file(&tmp);
        return None;
    }
    Some(State::Writing {
        out,
        tmp,
        writer: WeightFileWriter::new(),
        error: None,
    })
}

fn finish_writing(
    mut out: BufWriter<File>,
    writer: &WeightFileWriter,
    key: &str,
    error: Option<std::io::Error>,
) -> std::io::Result<()> {
    if let Some(e) = error {
        return Err(e);
    }
    out.write_all(&writer.finish(key))?;
    let file = out.into_inner().map_err(|e| e.into_error())?;
    file.sync_all()
}

/// Opens and validates a cache file; `None` when it is missing or unusable.
fn read_file(path: &Path, key: &str) -> Option<(Bytes, Entries)> {
    let file = File::open(path).ok()?;
    // SAFETY: cache files are written once under a temporary name and
    // renamed into place, never modified afterwards; the mapping is
    // read-only. (A file truncated by another program while mapped would
    // fault; the same risk every memory-mapped model loader takes.)
    let bytes = match unsafe { memmap2::Mmap::map(&file) } {
        Ok(map) => Bytes::Mapped(map),
        Err(_) => Bytes::Read(fs::read(path).ok()?),
    };
    let entries = weight_file::parse(bytes.as_slice(), key)?;
    Some((bytes, entries))
}

#[cfg(test)]
mod tests {
    use webslm_core::quant::QUANT_VERSION;
    use webslm_core::weight_file::HEADER_LEN;

    use super::*;

    fn temp_dir(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("webslm-quantized-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        dir
    }

    fn weights() -> Vec<(String, WeightFormat, HostWeight)> {
        let values: Vec<f32> = (0..2 * 512)
            .map(|i| ((i * 37) % 101) as f32 / 50.0 - 1.0)
            .collect();
        let mut out = Vec::new();
        for format in WeightFormat::ALL {
            let w = HostWeight::from_f32(2, 512, &values, format).unwrap();
            out.push((format!("w.{format}"), format, w));
        }
        // Rows that are not whole blocks: stored in f32, asked as Q8_0.
        let odd = HostWeight::from_f32(1, 40, &values[..40], WeightFormat::Q8_0).unwrap();
        assert_eq!(odd.format(), WeightFormat::F32);
        out.push(("odd".to_owned(), WeightFormat::Q8_0, odd));
        out
    }

    #[test]
    fn writes_then_reads_every_format() {
        let dir = temp_dir("roundtrip");
        let all = weights();
        let cache = QuantizedWeights::open(&dir, "org/model@abc q8_0");
        assert!(!cache.is_hit());
        for (name, format, w) in &all {
            assert!(cache.get(name, *format).is_none());
            cache.put(name, *format, w);
        }
        let outcome = cache.finish().unwrap();
        assert!(
            matches!(&outcome, QuantizedOutcome::Written { weights, .. } if *weights == all.len()),
            "{outcome:?}"
        );
        drop(cache);
        // No temporary file is left behind.
        let names: Vec<_> = fs::read_dir(&dir)
            .unwrap()
            .flatten()
            .map(|e| e.file_name())
            .collect();
        assert_eq!(names, [QUANTIZED_FILE]);

        let cache = QuantizedWeights::open(&dir, "org/model@abc q8_0");
        assert!(cache.is_hit());
        for (name, format, w) in &all {
            assert_eq!(cache.get(name, *format).as_ref(), Some(w), "{name}");
        }
        // Not in the file (a weight only another load needs, like a
        // multi-token prediction head): a miss, converted and added to the
        // file, which keeps every weight it had.
        let (_, _, extra) = weights().swap_remove(1);
        assert!(cache.get("extra", WeightFormat::Q8_0).is_none());
        cache.put("extra", WeightFormat::Q8_0, &extra);
        let outcome = cache.finish().unwrap();
        assert!(
            matches!(outcome, QuantizedOutcome::Reused { weights, misses: 1, .. } if weights == all.len()),
            "{outcome:?}"
        );
        drop(cache);
        let names: Vec<_> = fs::read_dir(&dir)
            .unwrap()
            .flatten()
            .map(|e| e.file_name())
            .collect();
        assert_eq!(names, [QUANTIZED_FILE]);
        let cache = QuantizedWeights::open(&dir, "org/model@abc q8_0");
        assert!(cache.is_hit());
        for (name, format, w) in &all {
            assert_eq!(cache.get(name, *format).as_ref(), Some(w), "{name}");
        }
        assert_eq!(cache.get("extra", WeightFormat::Q8_0), Some(extra));
        // A plain load again: every weight it asks for is a hit, and the
        // file stays as it is.
        assert!(matches!(
            cache.finish().unwrap(),
            QuantizedOutcome::Reused { misses: 0, .. }
        ));
        assert!(dir.join(QUANTIZED_FILE).exists());

        // A miss that is never converted (a load that failed) leaves the
        // file as it was.
        let cache = QuantizedWeights::open(&dir, "org/model@abc q8_0");
        assert!(cache.get("missing", WeightFormat::Q8_0).is_none());
        drop(cache);
        assert!(QuantizedWeights::open(&dir, "org/model@abc q8_0").is_hit());
        let _ = fs::remove_dir_all(&dir);
    }

    fn write_one(dir: &Path, key: &str) -> HostWeight {
        let (name, format, w) = weights().swap_remove(3);
        let cache = QuantizedWeights::open(dir, key);
        cache.put(&name, format, &w);
        cache.finish().unwrap();
        w
    }

    #[test]
    fn other_keys_and_versions_are_rebuilt() {
        let dir = temp_dir("keys");
        write_one(&dir, "a@1 q8_0");
        assert!(QuantizedWeights::open(&dir, "a@1 q8_0").is_hit());
        // Another commit or format.
        assert!(!QuantizedWeights::open(&dir, "a@2 q8_0").is_hit());
        // Another quantizer version.
        let path = dir.join(QUANTIZED_FILE);
        let mut bytes = fs::read(&path).unwrap();
        bytes[12..16].copy_from_slice(&(QUANT_VERSION + 1).to_le_bytes());
        fs::write(&path, &bytes).unwrap();
        assert!(!QuantizedWeights::open(&dir, "a@1 q8_0").is_hit());
        // A truncated file.
        write_one(&dir, "a@1 q8_0");
        let bytes = fs::read(&path).unwrap();
        fs::write(&path, &bytes[..bytes.len() - 3]).unwrap();
        assert!(!QuantizedWeights::open(&dir, "a@1 q8_0").is_hit());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn damaged_weights_are_not_used() {
        let dir = temp_dir("crc");
        let w = write_one(&dir, "k");
        let path = dir.join(QUANTIZED_FILE);
        let mut bytes = fs::read(&path).unwrap();
        bytes[HEADER_LEN as usize + 5] ^= 0xff;
        fs::write(&path, &bytes).unwrap();
        let cache = QuantizedWeights::open(&dir, "k");
        assert!(cache.is_hit());
        let (name, format, _) = weights().swap_remove(3);
        assert!(cache.get(&name, format).is_none());
        assert!(matches!(
            cache.finish().unwrap(),
            QuantizedOutcome::Reused { misses: 1, .. }
        ));
        assert!(!path.exists());
        let _ = (w, fs::remove_dir_all(&dir));
    }

    #[test]
    fn two_loads_of_one_process_write_their_own_files() {
        let dir = temp_dir("two");
        let all = weights();
        let first = QuantizedWeights::open(&dir, "k");
        let second = QuantizedWeights::open(&dir, "k");
        for (name, format, w) in &all {
            first.put(name, *format, w);
            second.put(name, *format, w);
        }
        for cache in [&first, &second] {
            assert!(matches!(
                cache.finish().unwrap(),
                QuantizedOutcome::Written { .. }
            ));
            let read = QuantizedWeights::open(&dir, "k");
            for (name, format, w) in &all {
                assert_eq!(read.get(name, *format).as_ref(), Some(w), "{name}");
            }
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn files_of_interrupted_loads_are_removed() {
        let dir = temp_dir("interrupted");
        fs::create_dir_all(&dir).unwrap();
        let file = |name: &str, age: u64| {
            let path = dir.join(name);
            let file = File::create(&path).unwrap();
            let modified = SystemTime::now() - Duration::from_secs(age);
            file.set_modified(modified).unwrap();
            path
        };
        let dead = [
            file("weights.123.tmp", 7200),
            file("weights.123.4.tmp", 7200),
        ];
        let kept = [
            // Maybe still being written.
            file("weights.456.0.tmp", 60),
            file("notes.tmp", 7200),
            file("weights.old.tmp", 7200),
        ];
        write_one(&dir, "k");
        for path in dead {
            assert!(!path.exists(), "{}", path.display());
        }
        for path in kept {
            assert!(path.exists(), "{}", path.display());
        }
        assert!(QuantizedWeights::open(&dir, "k").is_hit());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn unfinished_writes_leave_nothing() {
        let dir = temp_dir("abandon");
        let (name, format, w) = weights().swap_remove(0);
        let cache = QuantizedWeights::open(&dir, "k");
        cache.put(&name, format, &w);
        drop(cache);
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 0);
        let _ = fs::remove_dir_all(&dir);
    }
}
