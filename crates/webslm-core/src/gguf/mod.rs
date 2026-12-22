//! GGUF files: llama.cpp's single-file checkpoints.
//!
//! A GGUF file is laid out as:
//!
//! ```text
//! "GGUF" | version (u32) | tensor count (u64) | metadata count (u64)
//! metadata:     key (string) | value type (u32) | value
//! tensor infos: name (string) | n_dims (u32) | dims (u64 each, innermost first)
//!               | ggml type (u32) | offset in the data section (u64)
//! padding to `general.alignment` (32 by default)
//! tensor data
//! ```
//!
//! Versions 2 and 3 are read (little-endian). Like safetensors, only the
//! header is parsed here ([`GgufFile`]); tensor data is read on demand by
//! absolute byte range ([`GgufFile::absolute_range`]), so a file on the Hub
//! streams with HTTP Range requests ([`read_header`] fetches the header in
//! growing chunks). [`crate::checkpoint::Checkpoint`] opens GGUF files next
//! to safetensors ones, with the tensor names of known architectures mapped
//! to Hugging Face names ([`model`]); [`GgufSource`] serves the
//! `config.json`, `tokenizer.json` and `tokenizer_config.json` a GGUF file
//! implies, so the rest of webslm loads it like a Hugging Face checkpoint.
//!
//! Tensor types: `F32`, `F16`, `BF16` and `F64`, the block types webslm
//! computes with (`Q8_0`, `Q4_0`, `Q4_1`, `Q4_K`, loaded without
//! requantization when the load format matches), and `Q5_0`, `Q5_1`, `Q5_K`
//! and `Q6_K`, read by dequantization (see [`crate::ggml`]).

// The file format follows ggml's GGUF specification (ggml/docs/gguf.md,
// gguf-py), licensed under MIT. See THIRD_PARTY.md.

pub mod model;
mod source;
pub mod tokenizer;

use std::collections::HashMap;
use std::ops::Range;

use serde_json::Value;

use crate::error::{Error, Result};
use crate::safetensors::Dtype;
use crate::size::addressable;
use crate::source::WeightSource;

pub use source::GgufSource;

/// The four bytes every GGUF file starts with.
pub const MAGIC: &[u8; 4] = b"GGUF";

/// Default alignment of the tensor data.
pub const DEFAULT_ALIGNMENT: u64 = 32;

/// Largest header accepted (metadata and tensor infos), 256 MiB.
pub const MAX_HEADER_LEN: u64 = 256 << 20;

/// Most array elements in the metadata of one file, all arrays together: a
/// byte of the file takes up to 32 in memory. The vocabularies, scores, token
/// types and merges of the largest tokenizers make under 1.5 million.
pub const MAX_ARRAY_ELEMENTS: u64 = 4_000_000;

/// Bytes read first when fetching a header; doubled until it parses.
const FIRST_READ: u64 = 1 << 20;

/// A ggml tensor type, by its GGUF id.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GgmlType(pub u32);

impl GgmlType {
    pub const F32: Self = Self(0);
    pub const F16: Self = Self(1);
    pub const Q4_0: Self = Self(2);
    pub const Q4_1: Self = Self(3);
    pub const Q5_0: Self = Self(6);
    pub const Q5_1: Self = Self(7);
    pub const Q8_0: Self = Self(8);
    pub const Q4_K: Self = Self(12);
    pub const Q5_K: Self = Self(13);
    pub const Q6_K: Self = Self(14);
    pub const I8: Self = Self(24);
    pub const I16: Self = Self(25);
    pub const I32: Self = Self(26);
    pub const I64: Self = Self(27);
    pub const F64: Self = Self(28);
    pub const BF16: Self = Self(30);

    /// The webslm dtype of this type, `None` for types webslm does not read
    /// (`Q2_K`, `Q3_K`, the `IQ` and ternary types...).
    pub const fn dtype(self) -> Option<Dtype> {
        Some(match self.0 {
            0 => Dtype::F32,
            1 => Dtype::F16,
            2 => Dtype::Q4_0,
            3 => Dtype::Q4_1,
            6 => Dtype::Q5_0,
            7 => Dtype::Q5_1,
            8 => Dtype::Q8_0,
            12 => Dtype::Q4_K,
            13 => Dtype::Q5_K,
            14 => Dtype::Q6_K,
            24 => Dtype::I8,
            25 => Dtype::I16,
            26 => Dtype::I32,
            27 => Dtype::I64,
            28 => Dtype::F64,
            30 => Dtype::BF16,
            _ => return None,
        })
    }

    /// ggml's name of the type.
    pub const fn name(self) -> &'static str {
        match self.0 {
            0 => "F32",
            1 => "F16",
            2 => "Q4_0",
            3 => "Q4_1",
            6 => "Q5_0",
            7 => "Q5_1",
            8 => "Q8_0",
            9 => "Q8_1",
            10 => "Q2_K",
            11 => "Q3_K",
            12 => "Q4_K",
            13 => "Q5_K",
            14 => "Q6_K",
            15 => "Q8_K",
            16 => "IQ2_XXS",
            17 => "IQ2_XS",
            18 => "IQ3_XXS",
            19 => "IQ1_S",
            20 => "IQ4_NL",
            21 => "IQ3_S",
            22 => "IQ2_S",
            23 => "IQ4_XS",
            24 => "I8",
            25 => "I16",
            26 => "I32",
            27 => "I64",
            28 => "F64",
            29 => "IQ1_M",
            30 => "BF16",
            34 => "TQ1_0",
            35 => "TQ2_0",
            39 => "MXFP4",
            _ => "unknown",
        }
    }
}

/// A metadata value.
#[derive(Debug, Clone, PartialEq)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(Vec<GgufValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl GgufValue {
    /// The value as an unsigned integer (any non-negative integer type).
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::U8(v) => Some(v.into()),
            Self::U16(v) => Some(v.into()),
            Self::U32(v) => Some(v.into()),
            Self::U64(v) => Some(v),
            Self::I8(v) => u64::try_from(v).ok(),
            Self::I16(v) => u64::try_from(v).ok(),
            Self::I32(v) => u64::try_from(v).ok(),
            Self::I64(v) => u64::try_from(v).ok(),
            _ => None,
        }
    }

    /// The value as a signed integer.
    pub fn as_i64(&self) -> Option<i64> {
        match *self {
            Self::I8(v) => Some(v.into()),
            Self::I16(v) => Some(v.into()),
            Self::I32(v) => Some(v.into()),
            Self::I64(v) => Some(v),
            _ => self.as_u64().and_then(|v| i64::try_from(v).ok()),
        }
    }

    /// The value as a float (any number type).
    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Self::F32(v) => Some(v.into()),
            Self::F64(v) => Some(v),
            _ => self.as_i64().map(|v| v as f64),
        }
    }

    /// The value as a string.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s),
            _ => None,
        }
    }

    /// The value as a boolean.
    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Self::Bool(b) => Some(b),
            _ => None,
        }
    }

    /// The elements of an array.
    pub fn as_array(&self) -> Option<&[GgufValue]> {
        match self {
            Self::Array(items) => Some(items),
            _ => None,
        }
    }

    /// The value as JSON (numbers, strings, booleans and arrays of them).
    pub fn to_json(&self) -> Value {
        match self {
            Self::U8(v) => (*v).into(),
            Self::I8(v) => (*v).into(),
            Self::U16(v) => (*v).into(),
            Self::I16(v) => (*v).into(),
            Self::U32(v) => (*v).into(),
            Self::I32(v) => (*v).into(),
            Self::U64(v) => (*v).into(),
            Self::I64(v) => (*v).into(),
            Self::F32(v) => {
                serde_json::Number::from_f64(f64::from(*v)).map_or(Value::Null, Value::Number)
            }
            Self::F64(v) => serde_json::Number::from_f64(*v).map_or(Value::Null, Value::Number),
            Self::Bool(v) => (*v).into(),
            Self::String(v) => v.clone().into(),
            Self::Array(items) => Value::Array(items.iter().map(Self::to_json).collect()),
        }
    }
}

/// One tensor of a GGUF file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufTensor {
    /// Tensor name, e.g. `blk.0.attn_q.weight`.
    pub name: String,
    /// Dimensions in ggml order: innermost (the row length) first.
    pub dims: Vec<u64>,
    /// Element type.
    pub ggml_type: GgmlType,
    /// Offset in the data section.
    pub offset: u64,
}

impl GgufTensor {
    /// The shape in PyTorch order (outermost first), e.g. `[out, in]` for a
    /// linear layer's weight.
    pub fn shape(&self) -> Vec<usize> {
        self.dims.iter().rev().map(|&d| d as usize).collect()
    }

    /// Number of values.
    pub fn num_elements(&self) -> u64 {
        self.dims.iter().product()
    }

    /// Size of the data in bytes, when the type is known.
    pub fn byte_len(&self) -> Option<u64> {
        self.checked_byte_len().flatten()
    }

    /// [`GgufTensor::byte_len`], `Some(None)` when the size overflows.
    fn checked_byte_len(&self) -> Option<Option<u64>> {
        let dtype = self.ggml_type.dtype()?;
        let row = self.dims.first().copied().unwrap_or(1);
        let (block, bytes) = dtype.block();
        let block = block as u64;
        (row % block == 0).then(|| (self.num_elements() / block).checked_mul(bytes as u64))
    }
}

/// A parsed GGUF header.
#[derive(Debug, Clone, PartialEq)]
pub struct GgufFile {
    /// Format version (2 or 3).
    pub version: u32,
    /// Metadata, in file order.
    pub metadata: Vec<(String, GgufValue)>,
    /// Tensors, in file order.
    pub tensors: Vec<GgufTensor>,
    /// Alignment of the tensor data.
    pub alignment: u64,
    /// Absolute offset of the data section: the header's length.
    pub data_start: u64,
    index: HashMap<String, usize>,
    tensor_index: HashMap<String, usize>,
}

/// The header ended before the parser did.
struct Incomplete;

enum ParseError {
    Incomplete,
    Invalid(Error),
}

impl From<Incomplete> for ParseError {
    fn from(_: Incomplete) -> Self {
        Self::Incomplete
    }
}

impl From<Error> for ParseError {
    fn from(e: Error) -> Self {
        Self::Invalid(e)
    }
}

fn invalid(reason: impl Into<String>) -> Error {
    Error::InvalidFile {
        file: "GGUF header".to_owned(),
        reason: reason.into(),
    }
}

struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
    /// Array elements of the metadata so far.
    elements: u64,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: u64) -> Result<&'a [u8], Incomplete> {
        let n = usize::try_from(n).map_err(|_| Incomplete)?;
        let end = self.pos.checked_add(n).ok_or(Incomplete)?;
        let slice = self.bytes.get(self.pos..end).ok_or(Incomplete)?;
        self.pos = end;
        Ok(slice)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N], Incomplete> {
        let mut out = [0; N];
        out.copy_from_slice(self.take(N as u64)?);
        Ok(out)
    }

    fn u32(&mut self) -> Result<u32, Incomplete> {
        Ok(u32::from_le_bytes(self.array()?))
    }

    fn u64(&mut self) -> Result<u64, Incomplete> {
        Ok(u64::from_le_bytes(self.array()?))
    }

    fn string(&mut self) -> Result<String, ParseError> {
        let len = self.u64()?;
        if len > MAX_HEADER_LEN {
            return Err(invalid(format!("string of {len} bytes")).into());
        }
        Ok(String::from_utf8_lossy(self.take(len)?).into_owned())
    }

    fn value(&mut self, kind: u32, depth: usize) -> Result<GgufValue, ParseError> {
        Ok(match kind {
            0 => GgufValue::U8(self.array::<1>()?[0]),
            1 => GgufValue::I8(self.array::<1>()?[0] as i8),
            2 => GgufValue::U16(u16::from_le_bytes(self.array()?)),
            3 => GgufValue::I16(i16::from_le_bytes(self.array()?)),
            4 => GgufValue::U32(self.u32()?),
            5 => GgufValue::I32(i32::from_le_bytes(self.array()?)),
            6 => GgufValue::F32(f32::from_le_bytes(self.array()?)),
            7 => GgufValue::Bool(self.array::<1>()?[0] != 0),
            8 => GgufValue::String(self.string()?),
            9 => {
                if depth > 4 {
                    return Err(invalid("arrays nested too deeply").into());
                }
                let element = self.u32()?;
                let count = self.u64()?;
                // Checked before the elements are read: a corrupt file, not a
                // short read.
                self.elements = self.elements.saturating_add(count);
                if self.elements > MAX_ARRAY_ELEMENTS {
                    return Err(invalid(format!(
                        "an array of {count} elements (at most {MAX_ARRAY_ELEMENTS} in the metadata)"
                    ))
                    .into());
                }
                let remaining = (self.bytes.len() - self.pos) as u64;
                let mut items = Vec::with_capacity(count.min(remaining) as usize);
                for _ in 0..count {
                    items.push(self.value(element, depth + 1)?);
                }
                GgufValue::Array(items)
            }
            10 => GgufValue::U64(self.u64()?),
            11 => GgufValue::I64(i64::from_le_bytes(self.array()?)),
            12 => GgufValue::F64(f64::from_le_bytes(self.array()?)),
            other => return Err(invalid(format!("unknown metadata value type {other}")).into()),
        })
    }
}

/// Whether `bytes` starts like a GGUF file.
pub fn is_gguf(bytes: &[u8]) -> bool {
    bytes.starts_with(MAGIC)
}

impl GgufFile {
    /// Parses a header; `bytes` must hold all of it (tensor data that
    /// follows is ignored).
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        Self::parse_prefix(bytes)?.ok_or_else(|| invalid("the file ends inside its header"))
    }

    /// Parses a header from the first bytes of a file: `Ok(None)` when
    /// they end before the header does (read more and try again).
    pub fn parse_prefix(bytes: &[u8]) -> Result<Option<Self>> {
        match Self::parse_inner(bytes) {
            Ok(file) => Ok(Some(file)),
            Err(ParseError::Incomplete) => {
                if bytes.len() as u64 > MAX_HEADER_LEN {
                    Err(invalid(format!(
                        "header longer than the {MAX_HEADER_LEN}-byte limit"
                    )))
                } else {
                    Ok(None)
                }
            }
            Err(ParseError::Invalid(e)) => Err(e),
        }
    }

    fn parse_inner(bytes: &[u8]) -> Result<Self, ParseError> {
        let mut c = Cursor {
            bytes,
            pos: 0,
            elements: 0,
        };
        if c.array::<4>()? != *MAGIC {
            return Err(invalid("not a GGUF file (bad magic)").into());
        }
        let version = c.u32()?;
        match version {
            2 | 3 => {}
            1 => return Err(Error::Unsupported("GGUF version 1".to_owned()).into()),
            v if v.swap_bytes() <= 3 => {
                return Err(Error::Unsupported("big-endian GGUF files".to_owned()).into());
            }
            v => return Err(Error::Unsupported(format!("GGUF version {v}")).into()),
        }
        let tensor_count = c.u64()?;
        let kv_count = c.u64()?;
        if tensor_count > MAX_HEADER_LEN || kv_count > MAX_HEADER_LEN {
            return Err(
                invalid(format!("{tensor_count} tensors, {kv_count} metadata keys")).into(),
            );
        }
        let mut metadata = Vec::with_capacity(kv_count.min(4096) as usize);
        let mut index = HashMap::new();
        for _ in 0..kv_count {
            let key = c.string()?;
            let kind = c.u32()?;
            let value = c.value(kind, 0)?;
            index.insert(key.clone(), metadata.len());
            metadata.push((key, value));
        }
        let alignment = match index.get("general.alignment").map(|&i| &metadata[i].1) {
            None => DEFAULT_ALIGNMENT,
            Some(v) => v
                .as_u64()
                .filter(|a| a.is_power_of_two())
                .ok_or_else(|| invalid(format!("general.alignment {v:?}")))?,
        };
        let mut tensors = Vec::with_capacity(tensor_count.min(65536) as usize);
        let mut tensor_index = HashMap::new();
        for _ in 0..tensor_count {
            let name = c.string()?;
            let n_dims = c.u32()?;
            if n_dims > 8 {
                return Err(invalid(format!("tensor `{name}` has {n_dims} dimensions")).into());
            }
            let dims = (0..n_dims)
                .map(|_| c.u64())
                .collect::<Result<Vec<_>, _>>()?;
            let ggml_type = GgmlType(c.u32()?);
            let offset = c.u64()?;
            if !offset.is_multiple_of(alignment) {
                return Err(invalid(format!(
                    "tensor `{name}` starts at {offset}, not a multiple of the {alignment}-byte alignment"
                ))
                .into());
            }
            if !addressable(&dims) {
                return Err(invalid(format!("tensor `{name}`: dims {dims:?} overflow")).into());
            }
            let tensor = GgufTensor {
                name,
                dims,
                ggml_type,
                offset,
            };
            if tensor_index
                .insert(tensor.name.clone(), tensors.len())
                .is_some()
            {
                return Err(invalid(format!("tensor `{}` appears twice", tensor.name)).into());
            }
            tensors.push(tensor);
        }
        let data_start = (c.pos as u64).div_ceil(alignment) * alignment;
        // Every offset computed from the header fits: `byte_len`,
        // `absolute_range` and `data_len` cannot overflow.
        for tensor in &tensors {
            tensor
                .checked_byte_len()
                .unwrap_or(Some(0))
                .and_then(|len| data_start.checked_add(tensor.offset)?.checked_add(len))
                .ok_or_else(|| {
                    invalid(format!(
                        "tensor `{}`: dims {:?} at offset {} end past the largest file size",
                        tensor.name, tensor.dims, tensor.offset
                    ))
                })?;
        }
        Ok(Self {
            version,
            metadata,
            tensors,
            alignment,
            data_start,
            index,
            tensor_index,
        })
    }

    /// A metadata value.
    pub fn get(&self, key: &str) -> Option<&GgufValue> {
        self.index.get(key).map(|&i| &self.metadata[i].1)
    }

    /// A string value.
    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.get(key).and_then(GgufValue::as_str)
    }

    /// An unsigned integer value.
    pub fn get_u64(&self, key: &str) -> Option<u64> {
        self.get(key).and_then(GgufValue::as_u64)
    }

    /// A number.
    pub fn get_f64(&self, key: &str) -> Option<f64> {
        self.get(key).and_then(GgufValue::as_f64)
    }

    /// A boolean.
    pub fn get_bool(&self, key: &str) -> Option<bool> {
        self.get(key).and_then(GgufValue::as_bool)
    }

    /// An array.
    pub fn get_array(&self, key: &str) -> Option<&[GgufValue]> {
        self.get(key).and_then(GgufValue::as_array)
    }

    /// `general.architecture`, e.g. `llama`.
    pub fn architecture(&self) -> Option<&str> {
        self.get_str("general.architecture")
    }

    /// `{architecture}.{key}`, e.g. `arch_key("block_count")`.
    pub fn arch_value(&self, key: &str) -> Option<&GgufValue> {
        self.get(&format!("{}.{key}", self.architecture()?))
    }

    /// A tensor by name.
    pub fn tensor(&self, name: &str) -> Option<&GgufTensor> {
        self.tensor_index.get(name).map(|&i| &self.tensors[i])
    }

    /// Absolute byte range of a tensor's data, `None` for types webslm does
    /// not know the size of.
    pub fn absolute_range(&self, tensor: &GgufTensor) -> Option<Range<u64>> {
        let start = self.data_start + tensor.offset;
        Some(start..start + tensor.byte_len()?)
    }

    /// Size of the tensor data: the end of the last tensor.
    pub fn data_len(&self) -> u64 {
        self.tensors
            .iter()
            .filter_map(|t| Some(t.offset + t.byte_len()?))
            .max()
            .unwrap_or(0)
    }
}

/// Reads and parses the header of the GGUF file `file`: 1 MiB first, then
/// twice as much until the header fits. Returns the header and every byte
/// read (the start of the file: at least [`GgufFile::data_start`] bytes
/// unless the file is shorter, often the first tensors too), so that a
/// caller can serve later reads of that range from memory.
pub async fn read_header<S: WeightSource + ?Sized>(
    source: &S,
    file: &str,
) -> Result<(GgufFile, Vec<u8>)> {
    let mut len = FIRST_READ;
    loop {
        let bytes = match source.read(file, Some(0..len)).await {
            Ok(bytes) => bytes,
            // A file shorter than the range: read it whole.
            Err(e) if !e.is_not_found() => source.read(file, None).await?,
            Err(e) => return Err(e),
        };
        let short = (bytes.len() as u64) < len;
        if let Some(header) = GgufFile::parse_prefix(&bytes).map_err(|e| in_file(e, file))? {
            return Ok((header, bytes));
        }
        if short {
            return Err(Error::InvalidFile {
                file: file.to_owned(),
                reason: "the file ends inside its GGUF header".to_owned(),
            });
        }
        len *= 2;
        if len > MAX_HEADER_LEN * 2 {
            return Err(Error::InvalidFile {
                file: file.to_owned(),
                reason: format!("GGUF header longer than {MAX_HEADER_LEN} bytes"),
            });
        }
    }
}

/// Names `file` in a header error.
fn in_file(error: Error, file: &str) -> Error {
    match error {
        Error::InvalidFile { reason, .. } => Error::InvalidFile {
            file: file.to_owned(),
            reason,
        },
        other => other,
    }
}

/// Builds GGUF files (tests and tools): metadata, then tensors.
#[derive(Debug, Default)]
pub struct GgufWriter {
    metadata: Vec<(String, GgufValue)>,
    tensors: Vec<(String, Vec<u64>, GgmlType, Vec<u8>)>,
}

impl GgufWriter {
    /// An empty file.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a metadata pair.
    pub fn metadata(&mut self, key: impl Into<String>, value: GgufValue) -> &mut Self {
        self.metadata.push((key.into(), value));
        self
    }

    /// Adds a tensor of PyTorch `shape` (outermost first) holding `data`,
    /// already encoded in `ggml_type`.
    pub fn tensor(
        &mut self,
        name: impl Into<String>,
        shape: &[usize],
        ggml_type: GgmlType,
        data: Vec<u8>,
    ) -> &mut Self {
        let dims = shape.iter().rev().map(|&d| d as u64).collect();
        self.tensors.push((name.into(), dims, ggml_type, data));
        self
    }

    /// The file's bytes (version 3, 32-byte alignment).
    pub fn to_bytes(&self) -> Vec<u8> {
        fn string(out: &mut Vec<u8>, s: &str) {
            out.extend((s.len() as u64).to_le_bytes());
            out.extend(s.as_bytes());
        }
        fn kind(v: &GgufValue) -> u32 {
            match v {
                GgufValue::U8(_) => 0,
                GgufValue::I8(_) => 1,
                GgufValue::U16(_) => 2,
                GgufValue::I16(_) => 3,
                GgufValue::U32(_) => 4,
                GgufValue::I32(_) => 5,
                GgufValue::F32(_) => 6,
                GgufValue::Bool(_) => 7,
                GgufValue::String(_) => 8,
                GgufValue::Array(_) => 9,
                GgufValue::U64(_) => 10,
                GgufValue::I64(_) => 11,
                GgufValue::F64(_) => 12,
            }
        }
        fn value(out: &mut Vec<u8>, v: &GgufValue) {
            match v {
                GgufValue::U8(x) => out.push(*x),
                GgufValue::I8(x) => out.push(*x as u8),
                GgufValue::U16(x) => out.extend(x.to_le_bytes()),
                GgufValue::I16(x) => out.extend(x.to_le_bytes()),
                GgufValue::U32(x) => out.extend(x.to_le_bytes()),
                GgufValue::I32(x) => out.extend(x.to_le_bytes()),
                GgufValue::F32(x) => out.extend(x.to_le_bytes()),
                GgufValue::Bool(x) => out.push(u8::from(*x)),
                GgufValue::String(s) => string(out, s),
                GgufValue::Array(items) => {
                    out.extend(items.first().map_or(4, kind).to_le_bytes());
                    out.extend((items.len() as u64).to_le_bytes());
                    items.iter().for_each(|i| value(out, i));
                }
                GgufValue::U64(x) => out.extend(x.to_le_bytes()),
                GgufValue::I64(x) => out.extend(x.to_le_bytes()),
                GgufValue::F64(x) => out.extend(x.to_le_bytes()),
            }
        }
        let align = |n: usize| n.div_ceil(DEFAULT_ALIGNMENT as usize) * DEFAULT_ALIGNMENT as usize;
        let mut out = MAGIC.to_vec();
        out.extend(3u32.to_le_bytes());
        out.extend((self.tensors.len() as u64).to_le_bytes());
        out.extend((self.metadata.len() as u64).to_le_bytes());
        for (key, v) in &self.metadata {
            string(&mut out, key);
            out.extend(kind(v).to_le_bytes());
            value(&mut out, v);
        }
        let mut offset = 0;
        for (name, dims, ggml_type, data) in &self.tensors {
            string(&mut out, name);
            out.extend((dims.len() as u32).to_le_bytes());
            dims.iter().for_each(|d| out.extend(d.to_le_bytes()));
            out.extend(ggml_type.0.to_le_bytes());
            out.extend((offset as u64).to_le_bytes());
            offset = align(offset + data.len());
        }
        out.resize(align(out.len()), 0);
        for (_, _, _, data) in &self.tensors {
            out.extend(data);
            out.resize(align(out.len()), 0);
        }
        out
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::source::FilesSource;
    use pollster::block_on;

    pub(crate) fn f32_bytes(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn sample() -> Vec<u8> {
        let mut w = GgufWriter::new();
        w.metadata("general.architecture", GgufValue::String("llama".into()))
            .metadata("llama.block_count", GgufValue::U32(2))
            .metadata("llama.rope.freq_base", GgufValue::F32(10000.0))
            .metadata(
                "tokenizer.ggml.tokens",
                GgufValue::Array(vec![
                    GgufValue::String("a".into()),
                    GgufValue::String("b".into()),
                ]),
            )
            .metadata(
                "nested",
                GgufValue::Array(vec![GgufValue::Array(vec![GgufValue::I8(-1)])]),
            );
        w.tensor(
            "a",
            &[2, 3],
            GgmlType::F32,
            f32_bytes(&[1., 2., 3., 4., 5., 6.]),
        )
        .tensor("b", &[1, 32], GgmlType::Q8_0, vec![0; 34]);
        w.to_bytes()
    }

    #[test]
    fn parses_metadata_and_tensors() {
        let bytes = sample();
        let file = GgufFile::parse(&bytes).unwrap();
        assert_eq!(file.version, 3);
        assert_eq!(file.architecture(), Some("llama"));
        assert_eq!(
            file.arch_value("block_count").and_then(GgufValue::as_u64),
            Some(2)
        );
        assert_eq!(file.get_f64("llama.rope.freq_base"), Some(10000.0));
        assert_eq!(file.get_array("tokenizer.ggml.tokens").unwrap().len(), 2);
        assert_eq!(
            file.get("nested").unwrap().to_json(),
            serde_json::json!([[-1]])
        );
        let a = file.tensor("a").unwrap();
        assert_eq!((a.shape(), a.dims.clone()), (vec![2, 3], vec![3, 2]));
        assert_eq!(a.byte_len(), Some(24));
        let range = file.absolute_range(a).unwrap();
        assert_eq!(
            &bytes[range.start as usize..range.start as usize + 4],
            &1f32.to_le_bytes()
        );
        let b = file.tensor("b").unwrap();
        assert_eq!(b.ggml_type.dtype(), Some(Dtype::Q8_0));
        assert_eq!(b.offset, 32);
        assert_eq!(file.data_len(), 66);
        assert!(file.data_start.is_multiple_of(32));
    }

    #[test]
    fn short_prefixes_ask_for_more() {
        let bytes = sample();
        let file = GgufFile::parse(&bytes).unwrap();
        assert!(file.data_start > 64);
        for cut in [0, 3, 10, 40, 64] {
            assert_eq!(
                GgufFile::parse_prefix(&bytes[..cut]).unwrap(),
                None,
                "{cut}"
            );
        }
        assert!(GgufFile::parse(&bytes[..20]).is_err());
    }

    #[test]
    fn rejects_bad_files() {
        assert!(GgufFile::parse(b"GGML\x03\0\0\0").is_err());
        let mut v1 = sample();
        v1[4] = 1;
        assert!(matches!(GgufFile::parse(&v1), Err(Error::Unsupported(_))));
        let mut big_endian = sample();
        big_endian[4..8].copy_from_slice(&3u32.to_be_bytes());
        assert!(matches!(
            GgufFile::parse(&big_endian),
            Err(Error::Unsupported(_))
        ));
        let mut bad_kind = MAGIC.to_vec();
        bad_kind.extend(3u32.to_le_bytes());
        bad_kind.extend(0u64.to_le_bytes());
        bad_kind.extend(1u64.to_le_bytes());
        bad_kind.extend(1u64.to_le_bytes());
        bad_kind.push(b'k');
        bad_kind.extend(99u32.to_le_bytes());
        bad_kind.resize(64, 0);
        assert!(matches!(
            GgufFile::parse(&bad_kind),
            Err(Error::InvalidFile { .. })
        ));
    }

    #[test]
    fn metadata_arrays_are_bounded() {
        let header = |arrays: &[u64]| {
            let mut bytes = MAGIC.to_vec();
            bytes.extend(3u32.to_le_bytes());
            bytes.extend(0u64.to_le_bytes());
            bytes.extend((arrays.len() as u64).to_le_bytes());
            for (i, &count) in arrays.iter().enumerate() {
                bytes.extend(1u64.to_le_bytes());
                bytes.push(b'a' + i as u8);
                bytes.extend(9u32.to_le_bytes());
                // Bytes: the elements that grow most in memory.
                bytes.extend(0u32.to_le_bytes());
                bytes.extend(count.to_le_bytes());
                bytes.resize(bytes.len() + count.min(4_200_000) as usize, 0);
            }
            GgufFile::parse(&bytes)
        };
        // The largest tokenizers.
        let file = header(&[262_144, 262_144, 262_144, 514_906]).unwrap();
        assert_eq!(file.get_array("a").unwrap().len(), 262_144);
        // One array too long, several together, a count that would wrap.
        for arrays in [&[1 << 22][..], &[2_000_000, 2_000_001], &[1, u64::MAX]] {
            let parsed = header(arrays);
            assert!(
                matches!(parsed, Err(Error::InvalidFile { .. })),
                "{arrays:?}"
            );
        }
    }

    #[test]
    fn reads_headers_through_a_source() {
        let bytes = sample();
        let source = FilesSource::from_iter([("m.gguf", bytes.clone())]);
        let (_, prefix) = block_on(read_header(&source, "m.gguf")).unwrap();
        // The file is shorter than the first read: all of it.
        assert_eq!(prefix, bytes);
        assert!(
            block_on(read_header(&source, "missing.gguf"))
                .unwrap_err()
                .is_not_found()
        );
        let source = FilesSource::from_iter([("bad.gguf", b"GGUF".to_vec())]);
        assert!(block_on(read_header(&source, "bad.gguf")).is_err());
    }

    /// Overwrites the data offset of the only tensor of `bytes` (the last
    /// field of its header entry), or its dimensions.
    fn patch(bytes: &[u8], from: u64, to: u64) -> Vec<u8> {
        let (from, to) = (from.to_le_bytes(), to.to_le_bytes());
        let at = bytes.windows(8).rposition(|w| w == from).unwrap();
        let mut out = bytes.to_vec();
        out[at..at + 8].copy_from_slice(&to);
        out
    }

    #[test]
    fn rejects_tensors_past_the_addressable_range() {
        // A marker dimension, found again in the header to patch it.
        let marker = 0x1234_5678u64;
        let file = |ggml_type: GgmlType, dims: &[u64], offset: u64| {
            let mut w = GgufWriter::new();
            w.metadata("general.architecture", GgufValue::String("x".into()));
            let shape = vec![marker as usize; dims.len()];
            w.tensor("a", &shape, ggml_type, Vec::new());
            let mut bytes = w.to_bytes();
            // The offset follows the dimensions and the type.
            let last = bytes
                .windows(8)
                .rposition(|v| v == marker.to_le_bytes())
                .unwrap();
            bytes[last + 12..last + 20].copy_from_slice(&offset.to_le_bytes());
            // From the last dimension back, each patch removes a marker.
            for &d in dims.iter().rev() {
                bytes = patch(&bytes, marker, d);
            }
            GgufFile::parse(&bytes)
        };
        let ok = file(GgmlType::F32, &[4, 2], 32).unwrap();
        let tensor = ok.tensor("a").unwrap();
        assert_eq!(tensor.dims, [4, 2]);
        let start = ok.data_start + 32;
        assert_eq!(ok.absolute_range(tensor), Some(start..start + 32));
        assert_eq!(ok.data_len(), 64);
        for (what, result) in [
            // The offset alone wraps past the end of the address space.
            (
                "offset",
                file(GgmlType::F32, &[4], u64::MAX - u64::MAX % 32),
            ),
            // The number of values fits, their size does not.
            ("size", file(GgmlType::F32, &[1 << 62], 0)),
            ("dims", file(GgmlType::F16, &[1 << 32, 1 << 31], 0)),
            // Each fits, their sum does not.
            ("end", file(GgmlType::F16, &[1 << 62], 1 << 63)),
        ] {
            assert!(
                matches!(result, Err(Error::InvalidFile { .. })),
                "{what}: {result:?}"
            );
        }
    }
}
