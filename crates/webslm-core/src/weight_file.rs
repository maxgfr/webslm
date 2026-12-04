//! The converted-weight file (`weights.webslmq`): weights already converted
//! to a load format (Q8_0, Q4...), saved so that loading the same checkpoint
//! again skips the conversion. Written and read without I/O here: the
//! command-line tool keeps it on disk (`webslm-hub`), the npm package in the
//! browser's or Node's model cache (`webslm-wasm`).
//!
//! # File format (little-endian)
//!
//! ```text
//! 0    "WEBSLMQW"                 magic
//! 8    u32 file format version    FORMAT_VERSION
//! 12   u32 quantizer version      crate::quant::QUANT_VERSION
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
//! The key names what the weights were converted from (repository, commit,
//! format); a file whose versions or key differ, or that fails a check, is
//! not used.

use std::collections::HashMap;
use std::ops::Range;

use serde::{Deserialize, Serialize};

use crate::quant::{
    BlockQ4_0, BlockQ4_0x16, BlockQ4_1, BlockQ4K, BlockQ8_0, K_SCALE_SIZE, QK, QK_K, QK16,
    QUANT_VERSION,
};
use crate::{HostWeight, WeightData, WeightFormat};

/// Name of the file in its directory.
pub const FILE_NAME: &str = "weights.webslmq";

/// Version of the file layout; files of another version are not used.
pub const FORMAT_VERSION: u32 = 1;

/// Bytes before the first weight.
pub const HEADER_LEN: u64 = 16;

/// Bytes after the index.
pub const FOOTER_LEN: u64 = 24;

const MAGIC: &[u8; 8] = b"WEBSLMQW";
const INDEX_MAGIC: &[u8; 8] = b"WSQINDEX";

/// One weight in the file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Entry {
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

#[derive(Debug, Serialize, Deserialize)]
struct Index {
    key: String,
    entries: Vec<Entry>,
}

/// The weights of a valid file, by name and format asked for.
#[derive(Debug, Default, Clone)]
pub struct Entries(HashMap<(String, String), Entry>);

impl Entries {
    /// The entry of `name` converted to `format`.
    pub fn get(&self, name: &str, format: WeightFormat) -> Option<&Entry> {
        self.0.get(&(name.to_owned(), format.as_str().to_owned()))
    }

    /// Number of weights.
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Whether the file holds no weight.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Every entry, in no particular order.
    pub fn iter(&self) -> impl Iterator<Item = &Entry> {
        self.0.values()
    }
}

impl Entry {
    /// Where the weight's bytes are in the file.
    pub fn range(&self) -> Range<u64> {
        self.offset..self.offset + self.len
    }

    /// Rebuilds the weight from its bytes (read from [`Entry::range`]);
    /// `None` when they fail the CRC or do not match the entry.
    pub fn decode(&self, data: &[u8]) -> Option<HostWeight> {
        if data.len() as u64 != self.len || crc32fast::hash(data) != self.crc32 {
            return None;
        }
        decode(self, data)
    }
}

/// The file header.
pub fn header() -> [u8; HEADER_LEN as usize] {
    let mut out = [0; HEADER_LEN as usize];
    out[..8].copy_from_slice(MAGIC);
    out[8..12].copy_from_slice(&FORMAT_VERSION.to_le_bytes());
    out[12..16].copy_from_slice(&QUANT_VERSION.to_le_bytes());
    out
}

fn u32_at(data: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([data[at], data[at + 1], data[at + 2], data[at + 3]])
}

fn u64_at(data: &[u8], at: usize) -> u64 {
    let mut bytes = [0; 8];
    bytes.copy_from_slice(&data[at..at + 8]);
    u64::from_le_bytes(bytes)
}

/// Whether `header` (the first [`HEADER_LEN`] bytes) starts a file of this
/// layout and quantizer version.
pub fn check_header(header: &[u8]) -> bool {
    header.len() >= HEADER_LEN as usize
        && &header[..8] == MAGIC
        && u32_at(header, 8) == FORMAT_VERSION
        && u32_at(header, 12) == QUANT_VERSION
}

/// The index's offset and length from `footer` (the last [`FOOTER_LEN`]
/// bytes of a file of `file_len` bytes), when they are consistent.
pub fn parse_footer(footer: &[u8], file_len: u64) -> Option<Range<u64>> {
    if footer.len() != FOOTER_LEN as usize
        || file_len < HEADER_LEN + FOOTER_LEN
        || &footer[16..] != INDEX_MAGIC
    {
        return None;
    }
    let (offset, len) = (u64_at(footer, 0), u64_at(footer, 8));
    (offset >= HEADER_LEN && offset.checked_add(len)? == file_len - FOOTER_LEN)
        .then_some(offset..offset + len)
}

/// Parses the index (the bytes [`parse_footer`] locates, at `index_offset`)
/// of a file written for `key`.
pub fn parse_index(index: &[u8], key: &str, index_offset: u64) -> Option<Entries> {
    let index: Index = serde_json::from_slice(index).ok()?;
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
    Some(Entries(entries))
}

/// Checks the header, footer and index of a whole file written for `key`.
pub fn parse(data: &[u8], key: &str) -> Option<Entries> {
    let len = data.len() as u64;
    if len < HEADER_LEN + FOOTER_LEN || !check_header(data) {
        return None;
    }
    let index = parse_footer(&data[(len - FOOTER_LEN) as usize..], len)?;
    parse_index(
        data.get(index.start as usize..index.end as usize)?,
        key,
        index.start,
    )
}

/// Lays out a file being written: [`header`], then the bytes of
/// [`WeightFileWriter::add`] for each weight, then those of
/// [`WeightFileWriter::finish`].
#[derive(Debug)]
pub struct WeightFileWriter {
    offset: u64,
    entries: Vec<Entry>,
}

impl Default for WeightFileWriter {
    fn default() -> Self {
        Self::new()
    }
}

impl WeightFileWriter {
    /// A file with no weight yet (its header comes first).
    pub fn new() -> Self {
        Self {
            offset: HEADER_LEN,
            entries: Vec::new(),
        }
    }

    /// The bytes to append for `weight`, `name` converted to `format`
    /// (its data, then padding to 8 bytes). A weight added twice keeps its
    /// last copy.
    pub fn add(&mut self, name: &str, format: WeightFormat, weight: &HostWeight) -> Vec<u8> {
        let mut data = encode(&weight.data);
        let len = data.len() as u64;
        self.entries.push(Entry {
            name: name.to_owned(),
            format: format.as_str().to_owned(),
            stored: weight.format().as_str().to_owned(),
            rows: weight.rows,
            cols: weight.cols,
            offset: self.offset,
            len,
            crc32: crc32fast::hash(&data),
        });
        let padded = len.next_multiple_of(8);
        data.resize(padded as usize, 0);
        self.offset += padded;
        data
    }

    /// The bytes to append for an entry of another file, `data` being its
    /// bytes there ([`Entry::range`]): copied as they are, CRC included,
    /// without decoding the weight.
    pub fn add_copy(&mut self, entry: &Entry, data: &[u8]) -> Vec<u8> {
        let len = data.len() as u64;
        self.entries.push(Entry {
            offset: self.offset,
            len,
            ..entry.clone()
        });
        let padded = len.next_multiple_of(8);
        let mut out = data.to_vec();
        out.resize(padded as usize, 0);
        self.offset += padded;
        out
    }

    /// Number of distinct weights added.
    pub fn len(&self) -> usize {
        self.deduplicated().len()
    }

    /// Whether no weight was added.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Bytes added so far, header included.
    pub fn offset(&self) -> u64 {
        self.offset
    }

    fn deduplicated(&self) -> Vec<Entry> {
        let mut seen = HashMap::new();
        for (i, e) in self.entries.iter().enumerate() {
            seen.insert((e.name.as_str(), e.format.as_str()), i);
        }
        let mut keep: Vec<usize> = seen.into_values().collect();
        keep.sort_unstable();
        keep.into_iter().map(|i| self.entries[i].clone()).collect()
    }

    /// The bytes that end the file: the index of the weights added, for
    /// `key`, and the footer.
    pub fn finish(&self, key: &str) -> Vec<u8> {
        let index = Index {
            key: key.to_owned(),
            entries: self.deduplicated(),
        };
        // Strings and integers only: serialization cannot fail.
        let mut out = serde_json::to_vec(&index).unwrap_or_default();
        let index_len = out.len() as u64;
        out.extend_from_slice(&self.offset.to_le_bytes());
        out.extend_from_slice(&index_len.to_le_bytes());
        out.extend_from_slice(INDEX_MAGIC);
        out
    }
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

    fn file(key: &str, weights: &[(String, WeightFormat, HostWeight)]) -> Vec<u8> {
        let mut writer = WeightFileWriter::new();
        let mut out = header().to_vec();
        for (name, format, w) in weights {
            out.extend(writer.add(name, *format, w));
            assert_eq!(out.len() as u64, writer.offset());
        }
        out.extend(writer.finish(key));
        out
    }

    #[test]
    fn every_format_round_trips() {
        let all = weights();
        let bytes = file("org/model@abc q8_0", &all);
        let entries = parse(&bytes, "org/model@abc q8_0").unwrap();
        assert_eq!(entries.len(), all.len());
        for (name, format, w) in &all {
            let entry = entries.get(name, *format).unwrap();
            let range = entry.range();
            assert_eq!(range.start % 8, 0);
            let data = &bytes[range.start as usize..range.end as usize];
            assert_eq!(entry.decode(data).as_ref(), Some(w), "{name}");
        }
        assert!(entries.get("missing", WeightFormat::Q8_0).is_none());
        assert!(entries.get("w.q8_0", WeightFormat::Q4_0).is_none());
    }

    #[test]
    fn piecewise_reads_find_the_index() {
        let all = weights();
        let bytes = file("k", &all);
        let len = bytes.len() as u64;
        assert!(check_header(&bytes[..HEADER_LEN as usize]));
        let index = parse_footer(&bytes[(len - FOOTER_LEN) as usize..], len).unwrap();
        let entries = parse_index(
            &bytes[index.start as usize..index.end as usize],
            "k",
            index.start,
        )
        .unwrap();
        assert_eq!(entries.len(), all.len());
        // A truncated file has no footer.
        assert!(
            parse_footer(
                &bytes[(len - FOOTER_LEN - 1) as usize..len as usize - 1],
                len - 1
            )
            .is_none()
        );
    }

    #[test]
    fn other_keys_versions_and_damage_are_refused() {
        let all = weights();
        let mut bytes = file("a@1 q8_0", &all);
        assert!(parse(&bytes, "a@1 q8_0").is_some());
        assert!(parse(&bytes, "a@2 q8_0").is_none());
        assert!(parse(&bytes[..bytes.len() - 3], "a@1 q8_0").is_none());
        // A damaged weight fails its CRC, the others still decode.
        bytes[HEADER_LEN as usize + 5] ^= 0xff;
        let entries = parse(&bytes, "a@1 q8_0").unwrap();
        let (name, format, _) = &all[0];
        let entry = entries.get(name, *format).unwrap();
        let r = entry.range();
        assert!(
            entry
                .decode(&bytes[r.start as usize..r.end as usize])
                .is_none()
        );
        // Another quantizer version.
        bytes[12..16].copy_from_slice(&(QUANT_VERSION + 1).to_le_bytes());
        assert!(!check_header(&bytes));
        assert!(parse(&bytes, "a@1 q8_0").is_none());
    }

    #[test]
    fn a_weight_added_twice_keeps_its_last_copy() {
        let all = weights();
        let (name, format, first) = &all[3];
        let second = &all[4].2;
        let mut writer = WeightFileWriter::new();
        let mut bytes = header().to_vec();
        bytes.extend(writer.add(name, *format, first));
        bytes.extend(writer.add(name, *format, second));
        assert_eq!(writer.len(), 1);
        bytes.extend(writer.finish("k"));
        let entries = parse(&bytes, "k").unwrap();
        let entry = entries.get(name, *format).unwrap();
        let r = entry.range();
        assert_eq!(
            entry
                .decode(&bytes[r.start as usize..r.end as usize])
                .as_ref(),
            Some(second)
        );
    }
}
