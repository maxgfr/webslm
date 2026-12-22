//! Pre-quantized safetensors checkpoints: `Q8_0` matrices stored as they
//! are, so a model published in `Q8_0` downloads at `Q8_0` size and loads
//! without requantization.
//!
//! The layout is plain safetensors. A file whose `__metadata__` has
//! `"webslm.quant": "q8_0"` stores each quantized matrix `W` of shape
//! `[rows, cols]` (`cols` a multiple of 32) as two tensors:
//!
//! - `W` (`I8`, `[rows, cols]`): the values `q` of the `Q8_0` blocks;
//! - `W_scale` (`F16`, `[rows, cols / 32]`): the scale `d` of each block,
//!
//! with `W ≈ q · d` blockwise: exactly ggml's `Q8_0` (32 values per block,
//! an f16 scale), split into two arrays. Every other tensor (norms, biases,
//! convolution filters) keeps its dtype. The names are those of the
//! original checkpoint and the weight/scale pair is the naming of
//! symmetric int8 group quantization (group size 32) elsewhere, so the
//! file stays readable by any safetensors reader.
//!
//! [`Checkpoint`](crate::checkpoint::Checkpoint) reads the pair as one
//! [`Dtype::Q8_0`] tensor; loading it as `Q8_0` copies the blocks, any
//! other format dequantizes first. [`Q8Writer`] plans and writes such a
//! file tensor by tensor (`webslm export --quant q8`).

use std::collections::BTreeMap;

use half::f16;

use crate::error::{Error, Result};
use crate::quant::{BlockQ8_0, QK};
use crate::safetensors::{Dtype, SafetensorsHeader};
use crate::size::product;

/// `__metadata__` key naming the layout.
pub const QUANT_KEY: &str = "webslm.quant";

/// Value of [`QUANT_KEY`] for `Q8_0` matrices.
pub const Q8_0: &str = "q8_0";

/// Suffix of the scale tensor of a quantized matrix.
pub const SCALE_SUFFIX: &str = "_scale";

/// The quantized matrices of a header: `(values tensor, scales tensor)`
/// pairs, read as one `Q8_0` matrix named like the values tensor. Empty
/// unless the metadata names the `Q8_0` layout.
pub fn q8_0_pairs(header: &SafetensorsHeader) -> Result<Vec<(String, String)>> {
    match header.metadata.get(QUANT_KEY).map(String::as_str) {
        None => return Ok(Vec::new()),
        Some(Q8_0) => {}
        Some(other) => {
            return Err(Error::Unsupported(format!(
                "pre-quantized layout `{QUANT_KEY}: {other}` (webslm reads `{Q8_0}`)"
            )));
        }
    }
    let mut pairs = Vec::new();
    for (name, info) in &header.tensors {
        if info.dtype != Dtype::I8 {
            continue;
        }
        let scale_name = format!("{name}{SCALE_SUFFIX}");
        let invalid = |reason: String| Error::InvalidTensor {
            name: name.clone(),
            reason,
        };
        let [rows, cols] = info.shape[..] else {
            return Err(invalid(format!(
                "I8 tensor of shape {:?}, expected a matrix",
                info.shape
            )));
        };
        let scale = header
            .tensor(&scale_name)
            .ok_or_else(|| invalid(format!("no `{scale_name}`")))?;
        if scale.dtype != Dtype::F16 || !cols.is_multiple_of(QK) || scale.shape != [rows, cols / QK]
        {
            return Err(invalid(format!(
                "`{scale_name}` is {:?} {:?}, expected F16 [{rows}, {}]",
                scale.dtype,
                scale.shape,
                cols / QK
            )));
        }
        pairs.push((name.clone(), scale_name));
    }
    Ok(pairs)
}

/// ggml `Q8_0` bytes (34 per block) from the values (`i8`) and scales
/// (little-endian f16) of a matrix.
pub fn join_q8_0(values: &[u8], scales: &[u8]) -> Result<Vec<u8>> {
    if values.len() != scales.len() / 2 * QK || !scales.len().is_multiple_of(2) {
        return Err(Error::Quantization {
            name: String::new(),
            reason: format!("{} values for {} scales", values.len(), scales.len() / 2),
        });
    }
    let mut out = Vec::with_capacity(values.len() / QK * (QK + 2));
    for (block, d) in values
        .as_chunks::<QK>()
        .0
        .iter()
        .zip(scales.as_chunks::<2>().0)
    {
        out.extend_from_slice(d);
        out.extend_from_slice(block);
    }
    Ok(out)
}

/// The values (`i8`) and scales (little-endian f16) of `Q8_0` blocks.
pub fn split_q8_0(blocks: &[BlockQ8_0]) -> (Vec<u8>, Vec<u8>) {
    let mut values = Vec::with_capacity(blocks.len() * QK);
    let mut scales = Vec::with_capacity(blocks.len() * 2);
    for block in blocks {
        values.extend(block.qs.iter().map(|&q| q as u8));
        scales.extend(block.d.to_le_bytes());
    }
    (values, scales)
}

/// Whether a matrix of this name and shape is stored quantized by
/// `webslm export`: a 2-D `*weight` that is not a norm, with rows of whole
/// blocks. The loaders read every such tensor as a weight matrix.
pub fn is_quantized_matrix(name: &str, shape: &[usize]) -> bool {
    matches!(shape, [rows, cols] if *rows > 1 && cols.is_multiple_of(QK) && *cols >= QK)
        && name.ends_with("weight")
        && !name.contains("norm")
}

/// One tensor of a file [`Q8Writer`] writes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlannedTensor {
    pub name: String,
    pub dtype: Dtype,
    pub shape: Vec<usize>,
}

impl PlannedTensor {
    fn byte_len(&self) -> u64 {
        product(&self.shape) * self.dtype.size_in_bytes() as u64
    }
}

/// Writes a safetensors file in two steps: the header, from the planned
/// tensors (names, dtypes and shapes), then each tensor's bytes in the
/// planned order. Only one tensor is held in memory at a time.
#[derive(Debug, Clone, Default)]
pub struct Q8Writer {
    planned: Vec<PlannedTensor>,
    metadata: BTreeMap<String, String>,
}

impl Q8Writer {
    /// A file in the `Q8_0` layout ([`QUANT_KEY`] set).
    pub fn new() -> Self {
        let mut metadata = BTreeMap::new();
        metadata.insert("format".to_owned(), "pt".to_owned());
        metadata.insert(QUANT_KEY.to_owned(), Q8_0.to_owned());
        Self {
            planned: Vec::new(),
            metadata,
        }
    }

    /// Plans a tensor kept as stored (`dtype` an element type).
    pub fn plain(&mut self, name: &str, dtype: Dtype, shape: &[usize]) {
        self.planned.push(PlannedTensor {
            name: name.to_owned(),
            dtype,
            shape: shape.to_vec(),
        });
    }

    /// Plans a `Q8_0` matrix: its values, then its scales.
    pub fn q8_0(&mut self, name: &str, rows: usize, cols: usize) {
        self.plain(name, Dtype::I8, &[rows, cols]);
        self.plain(
            &format!("{name}{SCALE_SUFFIX}"),
            Dtype::F16,
            &[rows, cols / QK],
        );
    }

    /// The planned tensors, in write order.
    pub fn planned(&self) -> &[PlannedTensor] {
        &self.planned
    }

    /// The bytes before the tensor data: the length prefix and the JSON
    /// header, padded with spaces to a multiple of 8.
    pub fn header(&self) -> Vec<u8> {
        let mut map = serde_json::Map::new();
        map.insert(
            "__metadata__".to_owned(),
            serde_json::to_value(&self.metadata).unwrap_or_default(),
        );
        let mut offset = 0u64;
        for t in &self.planned {
            let end = offset + t.byte_len();
            map.insert(
                t.name.clone(),
                serde_json::json!({"dtype": t.dtype, "shape": t.shape, "data_offsets": [offset, end]}),
            );
            offset = end;
        }
        let mut json = serde_json::to_vec(&map).unwrap_or_default();
        while !(json.len() + 8).is_multiple_of(8) {
            json.push(b' ');
        }
        let mut out = (json.len() as u64).to_le_bytes().to_vec();
        out.extend(json);
        out
    }

    /// Size of the whole file.
    pub fn file_len(&self) -> u64 {
        self.header().len() as u64
            + self
                .planned
                .iter()
                .map(PlannedTensor::byte_len)
                .sum::<u64>()
    }
}

/// f16 bits of the scale of each block, for tests and tools.
pub fn scales_f32(scales: &[u8]) -> Vec<f32> {
    scales
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| f16::from_bits(u16::from_le_bytes(*b)).to_f32())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::{WeightData, WeightFormat, quantize_from_f32};

    #[test]
    fn split_and_join_are_inverse() {
        let x: Vec<f32> = (0..128).map(|i| (i as f32 - 60.0) / 7.0).collect();
        let WeightData::Q8_0(blocks) = quantize_from_f32(&x, WeightFormat::Q8_0).unwrap() else {
            unreachable!()
        };
        let (values, scales) = split_q8_0(&blocks);
        assert_eq!((values.len(), scales.len()), (128, 8));
        let joined = join_q8_0(&values, &scales).unwrap();
        assert_eq!(joined, crate::ggml::encode_q8_0(&blocks));
        assert_eq!(scales_f32(&scales)[0], f16::from_bits(blocks[0].d).to_f32());
        assert!(join_q8_0(&values[..64], &scales).is_err());
    }

    #[test]
    fn writer_header_parses_and_pairs() {
        let mut writer = Q8Writer::new();
        writer.q8_0("model.layers.0.mlp.up_proj.weight", 4, 64);
        writer.plain("model.norm.weight", Dtype::F32, &[64]);
        let mut file = writer.header();
        assert!(file.len().is_multiple_of(8));
        file.resize(writer.file_len() as usize, 0);
        let header = SafetensorsHeader::parse(&file).unwrap();
        assert_eq!(
            header.metadata.get(QUANT_KEY).map(String::as_str),
            Some(Q8_0)
        );
        assert_eq!(
            q8_0_pairs(&header).unwrap(),
            [(
                "model.layers.0.mlp.up_proj.weight".to_owned(),
                "model.layers.0.mlp.up_proj.weight_scale".to_owned()
            )]
        );
        assert_eq!(header.data_len() as usize, 4 * 64 + 4 * 2 * 2 + 64 * 4);
    }

    #[test]
    fn pairs_need_the_metadata_and_matching_scales() {
        let header = |meta: &str, scale_shape: &str| {
            let json = format!(
                r#"{{"__metadata__": {{{meta}}},
                "w": {{"dtype": "I8", "shape": [2, 32], "data_offsets": [0, 64]}},
                "w_scale": {{"dtype": "F16", "shape": {scale_shape}, "data_offsets": [64, 68]}}}}"#
            );
            let mut bytes = (json.len() as u64).to_le_bytes().to_vec();
            bytes.extend(json.as_bytes());
            SafetensorsHeader::parse(&bytes).unwrap()
        };
        assert!(q8_0_pairs(&header("", "[2, 1]")).unwrap().is_empty());
        assert_eq!(
            q8_0_pairs(&header(r#""webslm.quant": "q8_0""#, "[2, 1]"))
                .unwrap()
                .len(),
            1
        );
        assert!(q8_0_pairs(&header(r#""webslm.quant": "q8_0""#, "[1, 2]")).is_err());
        assert!(q8_0_pairs(&header(r#""webslm.quant": "q4_0""#, "[2, 1]")).is_err());
    }

    #[test]
    fn quantized_matrices() {
        assert!(is_quantized_matrix(
            "model.layers.0.mlp.up_proj.weight",
            &[1536, 576]
        ));
        assert!(is_quantized_matrix(
            "model.embed_tokens.weight",
            &[49152, 576]
        ));
        assert!(!is_quantized_matrix("model.norm.weight", &[576]));
        assert!(!is_quantized_matrix(
            "model.layers.0.self_attn.q_norm.weight",
            &[2, 64]
        ));
        assert!(!is_quantized_matrix(
            "model.layers.0.conv.conv.weight",
            &[1024, 3]
        ));
        assert!(!is_quantized_matrix(
            "model.layers.0.self_attn.q_proj.bias",
            &[2, 64]
        ));
    }
}
