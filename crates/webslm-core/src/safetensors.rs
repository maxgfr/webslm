//! Parser for the [safetensors] header.
//!
//! A safetensors file is laid out as:
//!
//! ```text
//! [ u64 little-endian N ][ N bytes of JSON header ][ tensor data ... ]
//! ```
//!
//! The JSON header maps tensor names to `{ "dtype", "shape", "data_offsets" }`
//! where `data_offsets` are `[begin, end)` byte offsets relative to the start
//! of the data section. An optional `__metadata__` entry holds free-form
//! string pairs ([`SafetensorsHeader::metadata`]); webslm's pre-quantized
//! checkpoints name their layout there (see [`crate::prequant`]).
//!
//! Only the header is parsed: in the browser, weights are streamed separately
//! with HTTP Range requests, so the caller first fetches the 8-byte prefix
//! ([`read_header_len`]), then the header itself ([`SafetensorsHeader::parse`]),
//! and finally the byte ranges reported by [`SafetensorsHeader::absolute_range`].
//!
//! [safetensors]: https://github.com/huggingface/safetensors

use std::collections::BTreeMap;
use std::ops::Range;

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};
use crate::size::addressable;

/// Size of the little-endian `u64` header length prefix.
pub const HEADER_LEN_PREFIX: usize = 8;

/// Largest header accepted, mirroring the limit of the reference implementation.
pub const MAX_HEADER_LEN: u64 = 100_000_000;

/// Key of the optional free-form metadata entry in the header.
const METADATA_KEY: &str = "__metadata__";

/// Element type of a tensor, as spelled in the safetensors header.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[non_exhaustive]
pub enum Dtype {
    #[serde(rename = "BOOL")]
    Bool,
    #[serde(rename = "U8")]
    U8,
    #[serde(rename = "I8")]
    I8,
    #[serde(rename = "F8_E5M2")]
    F8E5M2,
    #[serde(rename = "F8_E4M3")]
    F8E4M3,
    #[serde(rename = "I16")]
    I16,
    #[serde(rename = "U16")]
    U16,
    #[serde(rename = "F16")]
    F16,
    #[serde(rename = "BF16")]
    BF16,
    #[serde(rename = "I32")]
    I32,
    #[serde(rename = "U32")]
    U32,
    #[serde(rename = "F32")]
    F32,
    #[serde(rename = "F64")]
    F64,
    #[serde(rename = "I64")]
    I64,
    #[serde(rename = "U64")]
    U64,
    /// ggml `Q8_0` blocks: 32 values, an f16 scale and 32 `i8` (34 bytes).
    /// Block types describe GGUF tensors and the pre-quantized matrices of
    /// a checkpoint; a safetensors header never holds them.
    #[serde(rename = "Q8_0", skip_deserializing)]
    Q8_0,
    /// ggml `Q4_0` blocks: 32 values in 18 bytes.
    #[serde(rename = "Q4_0", skip_deserializing)]
    Q4_0,
    /// ggml `Q4_1` blocks: 32 values in 20 bytes.
    #[serde(rename = "Q4_1", skip_deserializing)]
    Q4_1,
    /// ggml `Q5_0` blocks: 32 values in 22 bytes (read by dequantization).
    #[serde(rename = "Q5_0", skip_deserializing)]
    Q5_0,
    /// ggml `Q5_1` blocks: 32 values in 24 bytes (read by dequantization).
    #[serde(rename = "Q5_1", skip_deserializing)]
    Q5_1,
    /// ggml `Q4_K` super-blocks: 256 values in 144 bytes.
    #[allow(non_camel_case_types)] // ggml's name.
    #[serde(rename = "Q4_K", skip_deserializing)]
    Q4_K,
    /// ggml `Q5_K` super-blocks: 256 values in 176 bytes (read by
    /// dequantization).
    #[allow(non_camel_case_types)]
    #[serde(rename = "Q5_K", skip_deserializing)]
    Q5_K,
    /// ggml `Q6_K` super-blocks: 256 values in 210 bytes (read by
    /// dequantization).
    #[allow(non_camel_case_types)]
    #[serde(rename = "Q6_K", skip_deserializing)]
    Q6_K,
}

impl Dtype {
    /// Size of one element in bytes. For the block types, the size of one
    /// block (see [`Dtype::block`]).
    pub const fn size_in_bytes(self) -> usize {
        self.block().1
    }

    /// `(values, bytes)` of one block: `(1, element size)` for element
    /// types, e.g. `(32, 34)` for [`Dtype::Q8_0`].
    pub const fn block(self) -> (usize, usize) {
        match self {
            Self::Bool | Self::U8 | Self::I8 | Self::F8E5M2 | Self::F8E4M3 => (1, 1),
            Self::I16 | Self::U16 | Self::F16 | Self::BF16 => (1, 2),
            Self::I32 | Self::U32 | Self::F32 => (1, 4),
            Self::F64 | Self::I64 | Self::U64 => (1, 8),
            Self::Q8_0 => (32, 34),
            Self::Q4_0 => (32, 18),
            Self::Q4_1 => (32, 20),
            Self::Q5_0 => (32, 22),
            Self::Q5_1 => (32, 24),
            Self::Q4_K => (256, 144),
            Self::Q5_K => (256, 176),
            Self::Q6_K => (256, 210),
        }
    }

    /// Whether values are stored in blocks sharing scales (the ggml types).
    pub const fn is_block_quantized(self) -> bool {
        self.block().0 > 1
    }

    /// Bytes of `values` values laid out as rows of `row_len` values, or
    /// `None` when a row is not a whole number of blocks.
    pub const fn bytes_for(self, values: usize, row_len: usize) -> Option<usize> {
        let (block, bytes) = self.block();
        if !row_len.is_multiple_of(block) || !values.is_multiple_of(block) {
            return None;
        }
        Some(values / block * bytes)
    }
}

/// Location and layout of one tensor inside a safetensors file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TensorInfo {
    /// Tensor name, e.g. `"model.layers.0.self_attn.q_proj.weight"`.
    pub name: String,
    /// Element type.
    pub dtype: Dtype,
    /// Dimensions, outermost first. Empty for scalars.
    pub shape: Vec<usize>,
    /// `[begin, end)` byte offsets relative to the start of the data section.
    pub data_offsets: [u64; 2],
}

impl TensorInfo {
    /// Number of elements (1 for a scalar).
    pub fn num_elements(&self) -> usize {
        self.shape.iter().product()
    }

    /// Size of the tensor data in bytes.
    pub fn byte_len(&self) -> u64 {
        self.data_offsets[1] - self.data_offsets[0]
    }
}

/// A parsed safetensors header.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SafetensorsHeader {
    /// Length of the JSON header in bytes (the value of the 8-byte prefix).
    pub header_len: u64,
    /// Absolute file offset where the data section starts.
    pub data_start: u64,
    /// Tensors keyed by name, in lexicographic order.
    pub tensors: BTreeMap<String, TensorInfo>,
    /// The free-form string pairs of `__metadata__` (empty when absent).
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub metadata: BTreeMap<String, String>,
}

/// Raw tensor entry as it appears in the JSON header.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawTensor {
    dtype: Dtype,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

/// Reads the JSON header length from the first 8 bytes of a safetensors file.
///
/// `prefix` may be longer than 8 bytes; only the first 8 are read.
pub fn read_header_len(prefix: &[u8]) -> Result<u64> {
    let bytes: [u8; HEADER_LEN_PREFIX] = prefix
        .get(..HEADER_LEN_PREFIX)
        .and_then(|b| b.try_into().ok())
        .ok_or(Error::MissingHeaderLength { len: prefix.len() })?;
    let len = u64::from_le_bytes(bytes);
    if len > MAX_HEADER_LEN {
        return Err(Error::HeaderTooLarge {
            len,
            max: MAX_HEADER_LEN,
        });
    }
    Ok(len)
}

impl SafetensorsHeader {
    /// Parses the header from the beginning of a safetensors file.
    ///
    /// `bytes` must contain at least the 8-byte prefix and the whole JSON
    /// header; any tensor data that follows is ignored.
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        let header_len = read_header_len(bytes)?;
        let available = (bytes.len() - HEADER_LEN_PREFIX) as u64;
        if available < header_len {
            return Err(Error::TruncatedHeader {
                expected: header_len,
                actual: available,
            });
        }
        // `header_len <= MAX_HEADER_LEN` so it fits in `usize` on every target.
        let json = &bytes[HEADER_LEN_PREFIX..HEADER_LEN_PREFIX + header_len as usize];
        Self::from_json(json, header_len)
    }

    /// Parses the JSON header alone, given the length read from the prefix.
    fn from_json(json: &[u8], header_len: u64) -> Result<Self> {
        let entries: BTreeMap<String, serde_json::Value> =
            serde_json::from_slice(json).map_err(Error::InvalidHeader)?;

        let mut tensors = BTreeMap::new();
        let mut metadata = BTreeMap::new();
        for (name, value) in entries {
            if name == METADATA_KEY {
                // Free-form: keep the string pairs, ignore anything else.
                if let serde_json::Value::Object(pairs) = value {
                    for (key, value) in pairs {
                        if let serde_json::Value::String(value) = value {
                            metadata.insert(key, value);
                        }
                    }
                }
                continue;
            }
            let raw: RawTensor = serde_json::from_value(value).map_err(Error::InvalidHeader)?;
            let info = TensorInfo {
                name: name.clone(),
                dtype: raw.dtype,
                shape: raw.shape,
                data_offsets: raw.data_offsets,
            };
            validate_tensor(&info)?;
            tensors.insert(name, info);
        }
        validate_layout(&tensors)?;
        // Every range computed from the header fits: `absolute_range` cannot
        // overflow.
        let data_start = HEADER_LEN_PREFIX as u64 + header_len;
        for info in tensors.values() {
            if data_start.checked_add(info.data_offsets[1]).is_none() {
                return Err(Error::InvalidTensor {
                    name: info.name.clone(),
                    reason: format!(
                        "data_offsets {:?} end past the largest file size",
                        info.data_offsets
                    ),
                });
            }
        }

        Ok(Self {
            header_len,
            data_start,
            tensors,
            metadata,
        })
    }

    /// Looks up a tensor by name.
    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.get(name)
    }

    /// Absolute byte range of a tensor within the file, ready for an HTTP
    /// `Range` request.
    pub fn absolute_range(&self, name: &str) -> Option<Range<u64>> {
        self.tensor(name)
            .map(|t| self.data_start + t.data_offsets[0]..self.data_start + t.data_offsets[1])
    }

    /// Size of the data section in bytes.
    pub fn data_len(&self) -> u64 {
        self.tensors
            .values()
            .map(|t| t.data_offsets[1])
            .max()
            .unwrap_or(0)
    }
}

/// Checks that the offsets of a tensor match its dtype and shape.
fn validate_tensor(info: &TensorInfo) -> Result<()> {
    let invalid = |reason: String| Error::InvalidTensor {
        name: info.name.clone(),
        reason,
    };
    let [begin, end] = info.data_offsets;
    if end < begin {
        return Err(invalid(format!(
            "data_offsets [{begin}, {end}] are reversed"
        )));
    }
    let overflows = || invalid(format!("shape {:?} overflows", info.shape));
    let dims: Vec<u64> = info.shape.iter().map(|&d| d as u64).collect();
    if !addressable(&dims) {
        return Err(overflows());
    }
    let elements: u64 = dims.iter().product();
    let expected = elements
        .checked_mul(info.dtype.size_in_bytes() as u64)
        .ok_or_else(overflows)?;
    if expected != end - begin {
        return Err(invalid(format!(
            "shape {:?} with dtype {:?} needs {expected} bytes but data_offsets span {}",
            info.shape,
            info.dtype,
            end - begin
        )));
    }
    Ok(())
}

/// Checks that tensors tile the data section contiguously from offset 0,
/// without gaps or overlaps, as the reference implementation requires.
fn validate_layout(tensors: &BTreeMap<String, TensorInfo>) -> Result<()> {
    let mut by_offset: Vec<&TensorInfo> = tensors.values().collect();
    by_offset.sort_by_key(|t| t.data_offsets);
    let mut cursor = 0;
    for info in by_offset {
        if info.data_offsets[0] != cursor {
            return Err(Error::InvalidTensor {
                name: info.name.clone(),
                reason: format!(
                    "data starts at {} but the previous tensor ends at {cursor}",
                    info.data_offsets[0]
                ),
            });
        }
        cursor = info.data_offsets[1];
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Builds an in-memory safetensors file from a JSON header, followed by
    /// `data_len` zero bytes.
    fn file(header: &str, data_len: usize) -> Vec<u8> {
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header.as_bytes());
        bytes.resize(bytes.len() + data_len, 0);
        bytes
    }

    const HEADER: &str = r#"{
        "__metadata__": {"format": "pt"},
        "model.embed_tokens.weight": {"dtype": "BF16", "shape": [4, 3], "data_offsets": [0, 24]},
        "model.norm.weight": {"dtype": "F32", "shape": [3], "data_offsets": [24, 36]},
        "lm_head.weight": {"dtype": "F16", "shape": [4, 3], "data_offsets": [36, 60]},
        "position_ids": {"dtype": "I64", "shape": [2], "data_offsets": [60, 76]},
        "scale": {"dtype": "F32", "shape": [], "data_offsets": [76, 80]}
    }"#;

    #[test]
    fn parses_tensors_and_ignores_metadata() {
        let bytes = file(HEADER, 80);
        let header = SafetensorsHeader::parse(&bytes).unwrap();

        assert_eq!(header.header_len, HEADER.len() as u64);
        assert_eq!(header.data_start, 8 + HEADER.len() as u64);
        assert_eq!(header.tensors.len(), 5);
        assert!(header.tensor("__metadata__").is_none());
        assert_eq!(
            header.metadata.get("format").map(String::as_str),
            Some("pt")
        );
        assert_eq!(header.data_len(), 80);

        let embed = header.tensor("model.embed_tokens.weight").unwrap();
        assert_eq!(embed.name, "model.embed_tokens.weight");
        assert_eq!(embed.dtype, Dtype::BF16);
        assert_eq!(embed.shape, [4, 3]);
        assert_eq!(embed.data_offsets, [0, 24]);
        assert_eq!(embed.num_elements(), 12);
        assert_eq!(embed.byte_len(), 24);

        assert_eq!(header.tensor("lm_head.weight").unwrap().dtype, Dtype::F16);
        assert_eq!(header.tensor("position_ids").unwrap().dtype, Dtype::I64);
        assert_eq!(header.tensor("scale").unwrap().num_elements(), 1);
    }

    #[test]
    fn offsets_past_the_largest_file_are_refused() {
        // The offsets fit in 64 bits, their place in the file does not.
        let end = u64::MAX - 31;
        let header = format!(
            r#"{{"a": {{"dtype": "U8", "shape": [{end}], "data_offsets": [0, {end}]}},
                "b": {{"dtype": "U8", "shape": [16], "data_offsets": [{end}, {}]}}}}"#,
            end + 16
        );
        let parsed = SafetensorsHeader::parse(&file(&header, 0));
        // Where `usize` has 32 bits, the shape is refused before.
        assert!(parsed.is_err(), "{parsed:?}");
    }

    #[test]
    fn absolute_range_is_offset_by_data_start() {
        let bytes = file(HEADER, 80);
        let header = SafetensorsHeader::parse(&bytes).unwrap();
        let start = header.data_start;
        assert_eq!(
            header.absolute_range("model.norm.weight"),
            Some(start + 24..start + 36)
        );
        assert_eq!(header.absolute_range("missing"), None);
    }

    #[test]
    fn header_alone_is_enough() {
        // Only the prefix and the JSON header, no tensor data.
        let bytes = file(HEADER, 0);
        assert!(SafetensorsHeader::parse(&bytes).is_ok());
    }

    #[test]
    fn tolerates_trailing_padding() {
        let padded = format!("{HEADER}        ");
        assert!(SafetensorsHeader::parse(&file(&padded, 80)).is_ok());
    }

    #[test]
    fn empty_header_has_no_tensors() {
        let header = SafetensorsHeader::parse(&file("{}", 0)).unwrap();
        assert!(header.tensors.is_empty());
        assert_eq!(header.data_len(), 0);
    }

    #[test]
    fn rejects_short_prefix() {
        let err = SafetensorsHeader::parse(&[1, 2, 3]).unwrap_err();
        assert!(matches!(err, Error::MissingHeaderLength { len: 3 }));
    }

    #[test]
    fn rejects_truncated_header() {
        let mut bytes = file(HEADER, 0);
        bytes.truncate(20);
        let err = SafetensorsHeader::parse(&bytes).unwrap_err();
        assert!(matches!(err, Error::TruncatedHeader { actual: 12, .. }));
    }

    #[test]
    fn rejects_oversized_header() {
        let bytes = (MAX_HEADER_LEN + 1).to_le_bytes();
        let err = read_header_len(&bytes).unwrap_err();
        assert!(matches!(err, Error::HeaderTooLarge { .. }));
    }

    #[test]
    fn rejects_invalid_json() {
        let err = SafetensorsHeader::parse(&file("{not json", 0)).unwrap_err();
        assert!(matches!(err, Error::InvalidHeader(_)));
    }

    #[test]
    fn rejects_unknown_dtype() {
        let header = r#"{"t": {"dtype": "Q4_K", "shape": [2], "data_offsets": [0, 2]}}"#;
        let err = SafetensorsHeader::parse(&file(header, 2)).unwrap_err();
        assert!(matches!(err, Error::InvalidHeader(_)));
    }

    #[test]
    fn rejects_size_mismatch() {
        let header = r#"{"t": {"dtype": "F32", "shape": [2], "data_offsets": [0, 4]}}"#;
        let err = SafetensorsHeader::parse(&file(header, 4)).unwrap_err();
        assert!(matches!(err, Error::InvalidTensor { ref name, .. } if name == "t"));
    }

    #[test]
    fn rejects_dimensions_hidden_by_an_empty_one() {
        // No byte of data, but `4294967296 * 4294967296` columns.
        for shape in ["[0,4294967296,4294967296]", "[4294967296,0,4294967296]"] {
            let json = format!(r#"{{"t":{{"dtype":"F32","shape":{shape},"data_offsets":[0,0]}}}}"#);
            let err = SafetensorsHeader::parse(&file(&json, 0)).unwrap_err();
            // On wasm32, the dimensions alone do not fit in a `usize`.
            assert!(
                matches!(err, Error::InvalidTensor { .. } | Error::InvalidHeader(_)),
                "{shape}: {err}"
            );
        }
        let json = r#"{"t":{"dtype":"F32","shape":[0,4],"data_offsets":[0,0]}}"#;
        assert!(SafetensorsHeader::parse(&file(json, 0)).is_ok());
    }

    #[test]
    fn rejects_reversed_offsets() {
        let header = r#"{"t": {"dtype": "U8", "shape": [0], "data_offsets": [4, 0]}}"#;
        let err = SafetensorsHeader::parse(&file(header, 4)).unwrap_err();
        assert!(matches!(err, Error::InvalidTensor { .. }));
    }

    #[test]
    fn rejects_gaps_and_overlaps() {
        let gap = r#"{
            "a": {"dtype": "U8", "shape": [2], "data_offsets": [0, 2]},
            "b": {"dtype": "U8", "shape": [2], "data_offsets": [3, 5]}
        }"#;
        let overlap = r#"{
            "a": {"dtype": "U8", "shape": [2], "data_offsets": [0, 2]},
            "b": {"dtype": "U8", "shape": [2], "data_offsets": [1, 3]}
        }"#;
        for header in [gap, overlap] {
            let err = SafetensorsHeader::parse(&file(header, 5)).unwrap_err();
            assert!(matches!(err, Error::InvalidTensor { ref name, .. } if name == "b"));
        }
    }

    #[test]
    fn dtype_sizes() {
        assert_eq!(Dtype::Bool.size_in_bytes(), 1);
        assert_eq!(Dtype::F8E4M3.size_in_bytes(), 1);
        assert_eq!(Dtype::BF16.size_in_bytes(), 2);
        assert_eq!(Dtype::F32.size_in_bytes(), 4);
        assert_eq!(Dtype::I64.size_in_bytes(), 8);
        assert_eq!(Dtype::Q8_0.block(), (32, 34));
        assert_eq!(Dtype::Q6_K.bytes_for(512, 256), Some(420));
        assert_eq!(Dtype::Q4_0.bytes_for(48, 48), None);
        assert_eq!(Dtype::F16.bytes_for(3, 3), Some(6));
        assert!(Dtype::Q4_K.is_block_quantized() && !Dtype::BF16.is_block_quantized());
        // Block types describe GGUF tensors, never safetensors entries.
        assert!(serde_json::from_str::<Dtype>("\"Q8_0\"").is_err());
        assert_eq!(serde_json::to_string(&Dtype::Q8_0).unwrap(), "\"Q8_0\"");
    }

    #[test]
    fn serializes_for_javascript() {
        let header = SafetensorsHeader::parse(&file(HEADER, 80)).unwrap();
        let json = serde_json::to_value(&header).unwrap();
        assert_eq!(json["dataStart"], 8 + HEADER.len() as u64);
        let norm = &json["tensors"]["model.norm.weight"];
        assert_eq!(norm["dtype"], "F32");
        assert_eq!(norm["dataOffsets"], serde_json::json!([24, 36]));
    }
}
