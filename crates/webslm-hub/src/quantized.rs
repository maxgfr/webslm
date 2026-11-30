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
//! # File format (little-endian)
//!
//! ```text
//! 0    "WEBSLMQW"                 magic
//! 8    u32 file format version    FORMAT_VERSION
//! 12   u32 quantizer version      webslm_core::quant::QUANT_VERSION
//! 16   weights, each 8-byte aligned, in the order they were converted
//! ...  index: JSON {"key", "entries": [{name, format, stored, rows, cols,
//!      offset, len, crc32}]}
//! end-24  u64 index offset, u64 index length, "WSQINDEX"
//! ```
//!
//! `format` is the format the loader asked for, `stored` the one the data
//! is in (they differ for rows that are not whole blocks). A weight's
//! bytes are its blocks field by field: Q8_0 is `d` (f16 bits) then 32
//! `i8`, Q4_K `d`, `dmin`, 12 scale bytes and 128 nibble bytes, and so on.
//! A file whose versions or key (repository, commit, format) differ, or
//! that fails a check, is ignored and written again.

use std::cell::RefCell;
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use webslm_core::quant::{
    BlockQ4_0, BlockQ4_0x16, BlockQ4_1, BlockQ4K, BlockQ8_0, K_SCALE_SIZE, QK, QK_K, QK16,
    QUANT_VERSION,
};
use webslm_core::{HostWeight, WeightCache, WeightData, WeightFormat};

use crate::{Result, io_error};

/// Name of the cache file in its directory.
pub const QUANTIZED_FILE: &str = "weights.webslmq";

/// Version of the file layout; files of another version are rebuilt.
pub const FORMAT_VERSION: u32 = 1;

const MAGIC: &[u8; 8] = b"WEBSLMQW";
const INDEX_MAGIC: &[u8; 8] = b"WSQINDEX";
const HEADER_LEN: u64 = 16;
const FOOTER_LEN: u64 = 24;

/// One weight in the file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct Entry {
    name: String,
    /// Format asked for.
    format: String,
    /// Format of the data.
    stored: String,
    rows: usize,
    cols: usize,
    offset: u64,
    len: u64,
    crc32: u32,
}

/// Entries by `(name, format asked for)`.
type Entries = HashMap<(String, String), Entry>;

#[derive(Debug, Serialize, Deserialize)]
struct Index {
    key: String,
    entries: Vec<Entry>,
}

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
    },
    /// No valid file: converted weights are written to a temporary one.
    Writing {
        out: BufWriter<File>,
        tmp: PathBuf,
        offset: u64,
        entries: Vec<Entry>,
        error: Option<std::io::Error>,
    },
    /// Nothing to do (the directory is not writable, or finished).
    Off,
}

/// What [`QuantizedWeights::finish`] did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QuantizedOutcome {
    /// Weights came from the file; `misses` were converted again (the
    /// file was then removed, to be rebuilt by the next load).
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
        let path = dir.join(QUANTIZED_FILE);
        let state = match read_file(&path, key) {
            Some((bytes, entries)) => State::Reading {
                bytes,
                entries,
                hits: 0,
                misses: 0,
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
                ..
            } => {
                let size = bytes.as_slice().len() as u64;
                drop(bytes);
                if misses > 0 {
                    // Stale or damaged: let the next load write it again.
                    let _ = fs::remove_file(&self.path);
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
                offset,
                entries,
                error,
            } => {
                let written = finish_writing(out, offset, &entries, &self.key, error)
                    .and_then(|()| fs::rename(&tmp, &self.path));
                if let Err(e) = written {
                    let _ = fs::remove_file(&tmp);
                    return Err(io_error(&self.path, e));
                }
                if entries.is_empty() {
                    let _ = fs::remove_file(&self.path);
                    return Ok(QuantizedOutcome::Unused);
                }
                Ok(QuantizedOutcome::Written {
                    weights: entries.len(),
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
        if let State::Writing { tmp, .. } = &*self.state.borrow() {
            let _ = fs::remove_file(tmp);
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
        } = &mut *state
        else {
            return None;
        };
        let weight = entries
            .get(&(name.to_owned(), format.as_str().to_owned()))
            .and_then(|entry| {
                let data = bytes
                    .as_slice()
                    .get(entry.offset as usize..(entry.offset + entry.len) as usize)?;
                if crc32fast::hash(data) != entry.crc32 {
                    return None;
                }
                decode(entry, data)
            });
        match weight {
            Some(_) => *hits += 1,
            None => *misses += 1,
        }
        weight
    }

    fn put(&self, name: &str, format: WeightFormat, weight: &HostWeight) {
        let mut state = self.state.borrow_mut();
        let State::Writing {
            out,
            offset,
            entries,
            error,
            ..
        } = &mut *state
        else {
            return;
        };
        if error.is_some() {
            return;
        }
        let data = encode(&weight.data);
        let padding = (data.len() as u64).next_multiple_of(8) - data.len() as u64;
        let result = out
            .write_all(&data)
            .and_then(|()| out.write_all(&vec![0u8; padding as usize]));
        if let Err(e) = result {
            *error = Some(e);
            return;
        }
        entries.push(Entry {
            name: name.to_owned(),
            format: format.as_str().to_owned(),
            stored: weight.format().as_str().to_owned(),
            rows: weight.rows,
            cols: weight.cols,
            offset: *offset,
            len: data.len() as u64,
            crc32: crc32fast::hash(&data),
        });
        *offset += data.len() as u64 + padding;
    }
}

fn start_writing(dir: &Path, path: &Path) -> Option<State> {
    fs::create_dir_all(dir).ok()?;
    let tmp = path.with_extension(format!("{}.tmp", std::process::id()));
    let mut out = BufWriter::with_capacity(1 << 20, File::create(&tmp).ok()?);
    let mut header = Vec::with_capacity(HEADER_LEN as usize);
    header.extend_from_slice(MAGIC);
    header.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
    header.extend_from_slice(&QUANT_VERSION.to_le_bytes());
    if out.write_all(&header).is_err() {
        let _ = fs::remove_file(&tmp);
        return None;
    }
    Some(State::Writing {
        out,
        tmp,
        offset: HEADER_LEN,
        entries: Vec::new(),
        error: None,
    })
}

fn finish_writing(
    mut out: BufWriter<File>,
    offset: u64,
    entries: &[Entry],
    key: &str,
    error: Option<std::io::Error>,
) -> std::io::Result<()> {
    if let Some(e) = error {
        return Err(e);
    }
    let index = serde_json::to_vec(&Index {
        key: key.to_owned(),
        entries: entries.to_vec(),
    })
    .map_err(std::io::Error::other)?;
    out.write_all(&index)?;
    out.write_all(&offset.to_le_bytes())?;
    out.write_all(&(index.len() as u64).to_le_bytes())?;
    out.write_all(INDEX_MAGIC)?;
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
    let entries = parse(bytes.as_slice(), key)?;
    Some((bytes, entries))
}

/// Checks the header, footer and index of a cache file.
fn parse(data: &[u8], key: &str) -> Option<Entries> {
    let len = data.len() as u64;
    if len < HEADER_LEN + FOOTER_LEN
        || &data[..8] != MAGIC
        || &data[data.len() - 8..] != INDEX_MAGIC
    {
        return None;
    }
    let u32_at = |at: usize| u32::from_le_bytes(data[at..at + 4].try_into().unwrap_or([0; 4]));
    let u64_at = |at: usize| u64::from_le_bytes(data[at..at + 8].try_into().unwrap_or([0; 8]));
    if u32_at(8) != FORMAT_VERSION || u32_at(12) != QUANT_VERSION {
        return None;
    }
    let footer = (len - FOOTER_LEN) as usize;
    let (index_offset, index_len) = (u64_at(footer), u64_at(footer + 8));
    if index_offset < HEADER_LEN || index_offset.checked_add(index_len)? != len - FOOTER_LEN {
        return None;
    }
    let index: Index = serde_json::from_slice(
        data.get(index_offset as usize..(index_offset + index_len) as usize)?,
    )
    .ok()?;
    if index.key != key {
        return None;
    }
    let mut entries = HashMap::with_capacity(index.entries.len());
    for entry in index.entries {
        if entry.offset < HEADER_LEN || entry.offset.checked_add(entry.len)? > index_offset {
            return None;
        }
        entries.insert((entry.name.clone(), entry.format.clone()), entry);
    }
    Some(entries)
}

/// The bytes of a weight's data (see the module docs).
fn encode(data: &WeightData) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.byte_len());
    match data {
        WeightData::F32(v) => v
            .iter()
            .for_each(|x| out.extend_from_slice(&x.to_le_bytes())),
        WeightData::F16(v) | WeightData::BF16(v) => {
            v.iter()
                .for_each(|x| out.extend_from_slice(&x.to_le_bytes()));
        }
        WeightData::Q8_0(blocks) => {
            for b in blocks {
                out.extend_from_slice(&b.d.to_le_bytes());
                out.extend(b.qs.iter().map(|&q| q as u8));
            }
        }
        WeightData::Q4_0(blocks) => {
            for b in blocks {
                out.extend_from_slice(&b.d.to_le_bytes());
                out.extend_from_slice(&b.qs);
            }
        }
        WeightData::Q4_1(blocks) => {
            for b in blocks {
                out.extend_from_slice(&b.d.to_le_bytes());
                out.extend_from_slice(&b.m.to_le_bytes());
                out.extend_from_slice(&b.qs);
            }
        }
        WeightData::Q4_K(blocks) => {
            for b in blocks {
                out.extend_from_slice(&b.d.to_le_bytes());
                out.extend_from_slice(&b.dmin.to_le_bytes());
                out.extend_from_slice(&b.scales);
                out.extend_from_slice(&b.qs);
            }
        }
        WeightData::Q4_0_16(blocks) => {
            for b in blocks {
                out.extend_from_slice(&b.d.to_le_bytes());
                out.extend_from_slice(&b.qs);
            }
        }
    }
    out
}

fn u16_at(bytes: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([bytes[at], bytes[at + 1]])
}

/// Decodes `count` fixed-size records of `N` bytes.
fn records<const N: usize, T>(data: &[u8], f: impl Fn(&[u8; N]) -> T) -> Option<Vec<T>> {
    let (chunks, rest) = data.as_chunks::<N>();
    rest.is_empty().then(|| chunks.iter().map(f).collect())
}

/// Rebuilds a weight from its entry and bytes; `None` when they disagree.
fn decode(entry: &Entry, data: &[u8]) -> Option<HostWeight> {
    let stored: WeightFormat = entry.stored.parse().ok()?;
    let values = entry.rows.checked_mul(entry.cols)?;
    let data = match stored {
        WeightFormat::F32 => WeightData::F32(records::<4, f32>(data, |b| f32::from_le_bytes(*b))?),
        WeightFormat::F16 => WeightData::F16(records::<2, u16>(data, |b| u16::from_le_bytes(*b))?),
        WeightFormat::BF16 => {
            WeightData::BF16(records::<2, u16>(data, |b| u16::from_le_bytes(*b))?)
        }
        WeightFormat::Q8_0 => WeightData::Q8_0(records::<{ 2 + QK }, _>(data, |b| BlockQ8_0 {
            d: u16_at(b, 0),
            qs: std::array::from_fn(|i| b[2 + i] as i8),
        })?),
        WeightFormat::Q4_0 => {
            WeightData::Q4_0(records::<{ 2 + QK / 2 }, _>(data, |b| BlockQ4_0 {
                d: u16_at(b, 0),
                qs: std::array::from_fn(|i| b[2 + i]),
            })?)
        }
        WeightFormat::Q4_1 => {
            WeightData::Q4_1(records::<{ 4 + QK / 2 }, _>(data, |b| BlockQ4_1 {
                d: u16_at(b, 0),
                m: u16_at(b, 2),
                qs: std::array::from_fn(|i| b[4 + i]),
            })?)
        }
        WeightFormat::Q4_K => {
            WeightData::Q4_K(records::<{ 4 + K_SCALE_SIZE + QK_K / 2 }, _>(data, |b| {
                BlockQ4K {
                    d: u16_at(b, 0),
                    dmin: u16_at(b, 2),
                    scales: std::array::from_fn(|i| b[4 + i]),
                    qs: std::array::from_fn(|i| b[4 + K_SCALE_SIZE + i]),
                }
            })?)
        }
        WeightFormat::Q4_0_16 => {
            WeightData::Q4_0_16(records::<{ 2 + QK16 / 2 }, _>(data, |b| BlockQ4_0x16 {
                d: u16_at(b, 0),
                qs: std::array::from_fn(|i| b[2 + i]),
            })?)
        }
        _ => return None,
    };
    let block = stored.block_size();
    let count = match &data {
        WeightData::F32(v) => v.len(),
        WeightData::F16(v) | WeightData::BF16(v) => v.len(),
        WeightData::Q8_0(v) => v.len() * block,
        WeightData::Q4_0(v) => v.len() * block,
        WeightData::Q4_1(v) => v.len() * block,
        WeightData::Q4_K(v) => v.len() * block,
        WeightData::Q4_0_16(v) => v.len() * block,
    };
    (count == values).then_some(HostWeight {
        rows: entry.rows,
        cols: entry.cols,
        data,
    })
}

#[cfg(test)]
mod tests {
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
        // Not in the file: a miss, and the file is dropped for a rebuild.
        assert!(cache.get("missing", WeightFormat::Q8_0).is_none());
        let outcome = cache.finish().unwrap();
        assert!(
            matches!(outcome, QuantizedOutcome::Reused { weights, misses: 1, .. } if weights == all.len()),
            "{outcome:?}"
        );
        assert!(!dir.join(QUANTIZED_FILE).exists());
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
