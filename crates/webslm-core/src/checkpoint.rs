//! A checkpoint read through a [`WeightSource`]: safetensors files (one,
//! or the shards of an index), webslm's pre-quantized safetensors
//! ([`crate::prequant`]), or a GGUF file ([`crate::gguf`]).
//!
//! Opening a checkpoint only fetches the headers (two small reads per
//! safetensors shard; the metadata of a GGUF file). Tensor data is read on
//! demand, one tensor at a time, by absolute byte range, so tensors the
//! model never asks for (for example the `mtp.*` multi-token-prediction
//! heads some checkpoints ship) are never downloaded.
//!
//! Every tensor is seen under one name, shape and [`Dtype`]: a `Q8_0`
//! matrix stored as a values/scales pair, or a GGUF tensor renamed to its
//! Hugging Face name, reads like any other ([`Checkpoint::tensor`];
//! [`Checkpoint::read_bytes`] returns the encoding of its dtype).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::ops::Range;

use serde::Deserialize;

use crate::error::{Error, Result};
use crate::gguf::{GgufFile, model::map_tensors, read_header as read_gguf_header};
use crate::prequant;
use crate::quant::{HostWeight, WeightFormat, bytes_to_f32};
use crate::safetensors::{
    Dtype, HEADER_LEN_PREFIX, SafetensorsHeader, TensorInfo, read_header_len,
};
use crate::size::buffer_len;
use crate::source::{WeightSource, read_optional};
use crate::transform::TensorTransform;

/// Name of the single-file checkpoint.
pub const SINGLE_FILE: &str = "model.safetensors";
/// Name of the shard index of a sharded checkpoint.
pub const INDEX_FILE: &str = "model.safetensors.index.json";

/// One safetensors file of a checkpoint.
#[derive(Debug, Clone)]
pub struct Shard {
    /// File name relative to the checkpoint root.
    pub file: String,
    /// Its parsed header.
    pub header: SafetensorsHeader,
}

/// A GGUF file of a checkpoint.
#[derive(Debug, Clone)]
pub struct GgufShard {
    /// File name relative to the checkpoint root.
    pub file: String,
    /// Its parsed header.
    pub header: GgufFile,
}

/// Where the bytes of a tensor are.
#[derive(Debug, Clone)]
enum Location {
    /// One tensor of a safetensors shard.
    Safetensors { shard: usize, range: Range<u64> },
    /// A `Q8_0` matrix stored as values and scales.
    SplitQ8 {
        shard: usize,
        values: Range<u64>,
        scales: Range<u64>,
    },
    /// A tensor of a GGUF file, with its rows reordered when `rows` is set.
    Gguf {
        file: usize,
        range: Range<u64>,
        rows: Option<Vec<usize>>,
    },
}

#[derive(Debug, Clone)]
struct Entry {
    info: TensorInfo,
    location: Location,
}

/// The tensors of a checkpoint and where to read them.
#[derive(Debug)]
pub struct Checkpoint<S> {
    source: S,
    shards: Vec<Shard>,
    gguf: Vec<GgufShard>,
    tensors: HashMap<String, Entry>,
}

#[derive(Deserialize)]
struct ShardIndex {
    weight_map: BTreeMap<String, String>,
}

/// Whether `file` is a GGUF file (by its extension).
pub fn is_gguf_file(file: &str) -> bool {
    file.to_ascii_lowercase().ends_with(".gguf")
}

impl<S: WeightSource> Checkpoint<S> {
    /// Discovers the weight files of `source` and reads their headers.
    ///
    /// Looks for, in order: `model.safetensors.index.json` (the shards it
    /// names, whatever their file names), `model.safetensors`, and finally,
    /// when the source can list its files, every `*.safetensors` file, else
    /// the only `*.gguf` file.
    pub async fn open(source: S) -> Result<Self> {
        let files = discover(&source).await?;
        Self::open_files(source, files).await
    }

    /// Reads the headers of the given weight files (safetensors, or GGUF
    /// for names ending in `.gguf`).
    pub async fn open_files(source: S, files: Vec<String>) -> Result<Self> {
        let mut checkpoint = Self {
            source,
            shards: Vec::new(),
            gguf: Vec::new(),
            tensors: HashMap::new(),
        };
        for file in files {
            if is_gguf_file(&file) {
                let (header, _) = read_gguf_header(&checkpoint.source, &file).await?;
                checkpoint.add_gguf(file, header)?;
            } else {
                let header = read_header(&checkpoint.source, &file).await?;
                checkpoint.add_safetensors(file, header)?;
            }
        }
        Ok(checkpoint)
    }

    fn insert(&mut self, file: &str, info: TensorInfo, location: Location) -> Result<()> {
        let name = info.name.clone();
        if self
            .tensors
            .insert(name.clone(), Entry { info, location })
            .is_some()
        {
            return Err(Error::InvalidTensor {
                name,
                reason: format!("tensor appears in several shards (again in `{file}`)"),
            });
        }
        Ok(())
    }

    fn add_safetensors(&mut self, file: String, header: SafetensorsHeader) -> Result<()> {
        let shard = self.shards.len();
        let pairs = prequant::q8_0_pairs(&header)?;
        let scales: BTreeSet<&str> = pairs.iter().map(|(_, s)| s.as_str()).collect();
        let range = |name: &str| {
            header
                .absolute_range(name)
                .ok_or_else(|| Error::MissingTensor {
                    name: name.to_owned(),
                })
        };
        let mut entries = Vec::with_capacity(header.tensors.len());
        for (name, info) in &header.tensors {
            if scales.contains(name.as_str()) {
                continue;
            }
            match pairs.iter().find(|(values, _)| values == name) {
                Some((values, scales)) => {
                    let blocks = (info.num_elements() / 32) as u64;
                    let info = TensorInfo {
                        dtype: Dtype::Q8_0,
                        data_offsets: [0, blocks * 34],
                        ..info.clone()
                    };
                    let location = Location::SplitQ8 {
                        shard,
                        values: range(values)?,
                        scales: range(scales)?,
                    };
                    entries.push((info, location));
                }
                None => {
                    let location = Location::Safetensors {
                        shard,
                        range: range(name)?,
                    };
                    entries.push((info.clone(), location));
                }
            }
        }
        for (info, location) in entries {
            self.insert(&file, info, location)?;
        }
        self.shards.push(Shard { file, header });
        Ok(())
    }

    fn add_gguf(&mut self, file: String, header: GgufFile) -> Result<()> {
        let index = self.gguf.len();
        for mapped in map_tensors(&header)? {
            let tensor = &header.tensors[mapped.index];
            // `map_tensors` refuses the types webslm cannot read.
            let (Some(dtype), Some(range)) =
                (tensor.ggml_type.dtype(), header.absolute_range(tensor))
            else {
                continue;
            };
            let info = TensorInfo {
                name: mapped.name,
                dtype,
                shape: mapped.shape,
                data_offsets: [tensor.offset, tensor.offset + (range.end - range.start)],
            };
            let location = Location::Gguf {
                file: index,
                range,
                rows: mapped.rows,
            };
            self.insert(&file, info, location)?;
        }
        self.gguf.push(GgufShard { file, header });
        Ok(())
    }

    /// The underlying source.
    pub fn source(&self) -> &S {
        &self.source
    }

    /// The safetensors files, in the order they were opened.
    pub fn shards(&self) -> &[Shard] {
        &self.shards
    }

    /// The GGUF files, in the order they were opened.
    pub fn gguf_files(&self) -> &[GgufShard] {
        &self.gguf
    }

    /// The metadata of the (first) GGUF file, when the checkpoint is one.
    pub fn gguf(&self) -> Option<&GgufFile> {
        self.gguf.first().map(|g| &g.header)
    }

    /// Names of every tensor in the checkpoint.
    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    /// Every tensor, in no particular order.
    pub fn tensors(&self) -> impl Iterator<Item = &TensorInfo> {
        self.tensors.values().map(|e| &e.info)
    }

    /// Total number of values of the checkpoint's tensors.
    pub fn num_parameters(&self) -> u64 {
        self.tensors().map(|t| t.num_elements() as u64).sum()
    }

    /// Size of the checkpoint's tensors as stored, in bytes.
    pub fn stored_bytes(&self) -> u64 {
        self.tensors().map(TensorInfo::byte_len).sum()
    }

    /// The format the checkpoint's matrices are already stored in, when they
    /// are pre-quantized in one webslm computes with (`Q8_0`, `Q4_0`,
    /// `Q4_1`, `Q4_K`) for most of their values. Loading in that format
    /// keeps those blocks as they are.
    pub fn prequantized_format(&self) -> Option<WeightFormat> {
        let mut by_format: BTreeMap<&str, (u64, WeightFormat)> = BTreeMap::new();
        let mut total = 0u64;
        for info in self.tensors() {
            if info.shape.len() != 2 {
                continue;
            }
            let n = info.num_elements() as u64;
            total += n;
            let format = match info.dtype {
                Dtype::Q8_0 => WeightFormat::Q8_0,
                Dtype::Q4_0 => WeightFormat::Q4_0,
                Dtype::Q4_1 => WeightFormat::Q4_1,
                Dtype::Q4_K => WeightFormat::Q4_K,
                _ => continue,
            };
            by_format.entry(format.as_str()).or_insert((0, format)).0 += n;
        }
        by_format
            .into_values()
            .max_by_key(|(n, _)| *n)
            .filter(|(n, _)| *n * 2 > total)
            .map(|(_, format)| format)
    }

    /// Whether the checkpoint has a tensor called `name`.
    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    /// Dtype, shape and offsets of a tensor.
    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.get(name).map(|e| &e.info)
    }

    /// Like [`Checkpoint::tensor`], but a missing tensor is an error.
    pub fn require(&self, name: &str) -> Result<&TensorInfo> {
        self.tensor(name).ok_or_else(|| Error::MissingTensor {
            name: name.to_owned(),
        })
    }

    async fn read_range(&self, file: &str, name: &str, range: Range<u64>) -> Result<Vec<u8>> {
        let expected = range.end - range.start;
        let bytes = self.source.read(file, Some(range)).await?;
        if bytes.len() as u64 != expected {
            return Err(Error::Read {
                file: file.to_owned(),
                reason: format!(
                    "tensor `{name}`: expected {expected} bytes, got {}",
                    bytes.len()
                ),
            });
        }
        Ok(bytes)
    }

    /// Reads the raw little-endian bytes of a tensor, in the encoding of
    /// its dtype (ggml blocks for the block dtypes).
    pub async fn read_bytes(&self, name: &str) -> Result<Vec<u8>> {
        let entry = self.tensors.get(name).ok_or_else(|| Error::MissingTensor {
            name: name.to_owned(),
        })?;
        match &entry.location {
            Location::Safetensors { shard, range } => {
                self.read_range(&self.shards[*shard].file, name, range.clone())
                    .await
            }
            Location::SplitQ8 {
                shard,
                values,
                scales,
            } => {
                let file = &self.shards[*shard].file;
                let values = self.read_range(file, name, values.clone()).await?;
                let scales = self.read_range(file, name, scales.clone()).await?;
                prequant::join_q8_0(&values, &scales).map_err(|e| Error::InvalidTensor {
                    name: name.to_owned(),
                    reason: e.to_string(),
                })
            }
            Location::Gguf { file, range, rows } => {
                let bytes = self
                    .read_range(&self.gguf[*file].file, name, range.clone())
                    .await?;
                match rows {
                    Some(rows) => gather_rows(&entry.info, &bytes, rows),
                    None => Ok(bytes),
                }
            }
        }
    }

    /// Reads a floating-point tensor as f32 (block types are dequantized).
    pub async fn read_f32(&self, name: &str) -> Result<Vec<f32>> {
        let info = self.require(name)?;
        let dtype = info.dtype;
        if buffer_len(&info.shape).is_none() {
            return Err(Error::InvalidTensor {
                name: name.to_owned(),
                reason: format!("{:?} is too large to read as f32", info.shape),
            });
        }
        bytes_to_f32(dtype, &self.read_bytes(name).await?)
    }

    /// Reads a tensor and converts it to `format`, as a `[shape[0], rest]`
    /// matrix. Only this tensor's bytes are held in memory meanwhile.
    pub async fn read_weight(&self, name: &str, format: WeightFormat) -> Result<HostWeight> {
        self.read_weight_with(name, format, None).await
    }

    /// The per-tensor load pipeline: fetch the bytes, expand them to f32
    /// when `transform` claims the tensor and let it edit the values, then
    /// convert to `format`. Unclaimed tensors are converted straight from
    /// their stored dtype (pre-quantized blocks already in `format` are
    /// kept as they are).
    pub async fn read_weight_with(
        &self,
        name: &str,
        format: WeightFormat,
        transform: Option<&dyn TensorTransform>,
    ) -> Result<HostWeight> {
        let info = self.require(name)?.clone();
        let bytes = self.read_bytes(name).await?;
        match transform.filter(|t| t.applies_to(name)) {
            Some(transform) => {
                let (rows, cols) = matrix_dims(&info.shape);
                let mut values = bytes_to_f32(info.dtype, &bytes)?;
                drop(bytes);
                transform.apply(name, rows, cols, &mut values)?;
                HostWeight::from_f32(rows, cols, &values, format).map_err(|e| Error::Quantization {
                    name: name.to_owned(),
                    reason: e.to_string(),
                })
            }
            None => HostWeight::from_raw(name, info.dtype, &info.shape, &bytes, format),
        }
    }
}

/// Reorders the rows of a tensor's bytes: row `r` of the result is row
/// `rows[r]` of `bytes`. A 1-D tensor (a bias) has one value per row.
fn gather_rows(info: &TensorInfo, bytes: &[u8], rows: &[usize]) -> Result<Vec<u8>> {
    let count = rows.len();
    if count == 0 || !bytes.len().is_multiple_of(count) {
        return Err(Error::InvalidTensor {
            name: info.name.clone(),
            reason: format!("{} bytes do not split into {count} rows", bytes.len()),
        });
    }
    let row = bytes.len() / count;
    let mut out = Vec::with_capacity(bytes.len());
    for &r in rows {
        let chunk = bytes
            .get(r * row..(r + 1) * row)
            .ok_or_else(|| Error::InvalidTensor {
                name: info.name.clone(),
                reason: format!("row {r} of {count}"),
            })?;
        out.extend_from_slice(chunk);
    }
    Ok(out)
}

/// `[shape[0], product(rest)]`, the matrix view used for weights.
fn matrix_dims(shape: &[usize]) -> (usize, usize) {
    match shape {
        [] => (1, 1),
        [n] => (1, *n),
        [r, rest @ ..] => (*r, rest.iter().product()),
    }
}

/// Finds the weight files of a checkpoint.
async fn discover<S: WeightSource>(source: &S) -> Result<Vec<String>> {
    if let Some(bytes) = read_optional(source, INDEX_FILE).await? {
        let index: ShardIndex = serde_json::from_slice(&bytes).map_err(|e| Error::InvalidFile {
            file: INDEX_FILE.to_owned(),
            reason: e.to_string(),
        })?;
        let files: BTreeSet<String> = index.weight_map.into_values().collect();
        if files.is_empty() {
            return Err(Error::InvalidFile {
                file: INDEX_FILE.to_owned(),
                reason: "weight_map is empty".to_owned(),
            });
        }
        return Ok(files.into_iter().collect());
    }

    // Probe the single file with a tiny read so a large file is not fetched.
    match source
        .read(SINGLE_FILE, Some(0..HEADER_LEN_PREFIX as u64))
        .await
    {
        Ok(_) => return Ok(vec![SINGLE_FILE.to_owned()]),
        Err(e) if e.is_not_found() => {}
        Err(e) => return Err(e),
    }

    if let Some(listed) = source.list().await? {
        let files: Vec<String> = listed
            .iter()
            .filter(|f| f.ends_with(".safetensors"))
            .cloned()
            .collect();
        if !files.is_empty() {
            return Ok(files);
        }
        let gguf: Vec<String> = listed.into_iter().filter(|f| is_gguf_file(f)).collect();
        match gguf.len() {
            0 => {}
            1 => return Ok(gguf),
            _ => {
                return Err(Error::Unsupported(format!(
                    "several GGUF files ({}): pick one",
                    gguf.join(", ")
                )));
            }
        }
    }
    Err(Error::NoWeights {
        looked_for: format!("{INDEX_FILE}, {SINGLE_FILE}, *.safetensors, *.gguf"),
    })
}

/// Reads and parses the header of one safetensors file with two range reads.
async fn read_header<S: WeightSource>(source: &S, file: &str) -> Result<SafetensorsHeader> {
    let prefix_len = HEADER_LEN_PREFIX as u64;
    let mut bytes = source.read(file, Some(0..prefix_len)).await?;
    let header_len = read_header_len(&bytes)?;
    let json = source
        .read(file, Some(prefix_len..prefix_len + header_len))
        .await?;
    bytes.extend_from_slice(&json);
    SafetensorsHeader::parse(&bytes)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::source::FilesSource;
    use pollster::block_on;

    /// Builds a safetensors file holding the given F32 tensors.
    pub(crate) fn safetensors_file(tensors: &[(&str, &[usize], &[f32])]) -> Vec<u8> {
        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        for (name, shape, values) in tensors {
            let start = data.len();
            data.extend(values.iter().flat_map(|v| v.to_le_bytes()));
            header.insert(
                (*name).to_owned(),
                serde_json::json!({"dtype": "F32", "shape": shape, "data_offsets": [start, data.len()]}),
            );
        }
        let json = serde_json::to_vec(&header).unwrap();
        let mut file = (json.len() as u64).to_le_bytes().to_vec();
        file.extend(json);
        file.extend(data);
        file
    }

    #[test]
    fn opens_single_file() {
        let mut source = FilesSource::new();
        source.insert(
            "model.safetensors",
            safetensors_file(&[("a", &[2], &[1.0, 2.0]), ("b", &[1, 2], &[3.0, 4.0])]),
        );
        let ckpt = block_on(Checkpoint::open(source)).unwrap();
        assert_eq!(ckpt.shards().len(), 1);
        assert!(ckpt.contains("a"));
        assert_eq!(ckpt.tensor("b").unwrap().shape, [1, 2]);
        assert_eq!(block_on(ckpt.read_f32("b")).unwrap(), [3.0, 4.0]);
        let w = block_on(ckpt.read_weight("b", WeightFormat::F32)).unwrap();
        assert_eq!((w.rows, w.cols), (1, 2));
        assert!(matches!(
            block_on(ckpt.read_f32("zzz")),
            Err(Error::MissingTensor { .. })
        ));
        assert_eq!(ckpt.prequantized_format(), None);
        assert_eq!((ckpt.num_parameters(), ckpt.stored_bytes()), (4, 16));
    }

    #[test]
    fn opens_sharded_checkpoint_with_odd_names() {
        let mut source = FilesSource::new();
        source.insert(
            "model.safetensors-00001-of-00002.safetensors",
            safetensors_file(&[("a", &[1], &[1.0])]),
        );
        source.insert(
            "model.safetensors-00002-of-00002.safetensors",
            safetensors_file(&[("b", &[1], &[2.0])]),
        );
        source.insert(
            INDEX_FILE,
            br#"{"metadata": {}, "weight_map": {
                "a": "model.safetensors-00001-of-00002.safetensors",
                "b": "model.safetensors-00002-of-00002.safetensors"}}"#
                .to_vec(),
        );
        let ckpt = block_on(Checkpoint::open(source)).unwrap();
        assert_eq!(ckpt.shards().len(), 2);
        assert_eq!(block_on(ckpt.read_f32("b")).unwrap(), [2.0]);
        let mut names: Vec<_> = ckpt.tensor_names().collect();
        names.sort();
        assert_eq!(names, ["a", "b"]);
    }

    #[test]
    fn falls_back_to_listing() {
        let mut source = FilesSource::new();
        source.insert(
            "weights.safetensors",
            safetensors_file(&[("x", &[1], &[5.0])]),
        );
        source.insert("config.json", b"{}".to_vec());
        let ckpt = block_on(Checkpoint::open(source)).unwrap();
        assert_eq!(ckpt.shards()[0].file, "weights.safetensors");
    }

    #[test]
    fn rejects_duplicates_and_empty_sources() {
        let mut source = FilesSource::new();
        source.insert("a.safetensors", safetensors_file(&[("x", &[1], &[1.0])]));
        source.insert("b.safetensors", safetensors_file(&[("x", &[1], &[1.0])]));
        assert!(matches!(
            block_on(Checkpoint::open(source)),
            Err(Error::InvalidTensor { .. })
        ));
        assert!(matches!(
            block_on(Checkpoint::open(FilesSource::new())),
            Err(Error::NoWeights { .. })
        ));
    }

    #[test]
    fn reads_split_q8_0_matrices_without_requantizing() {
        use crate::prequant::{Q8Writer, split_q8_0};
        use crate::quant::{WeightData, quantize_from_f32};
        let x: Vec<f32> = (0..2 * 64).map(|i| (i as f32 - 50.0) / 9.0).collect();
        let WeightData::Q8_0(blocks) = quantize_from_f32(&x, WeightFormat::Q8_0).unwrap() else {
            unreachable!()
        };
        let (values, scales) = split_q8_0(&blocks);
        let mut writer = Q8Writer::new();
        writer.q8_0("w", 2, 64);
        writer.plain("n", Dtype::F32, &[2]);
        let mut file = writer.header();
        file.extend(&values);
        file.extend(&scales);
        file.extend([1f32, 2.0].iter().flat_map(|v| v.to_le_bytes()));
        assert_eq!(file.len() as u64, writer.file_len());
        let source = FilesSource::from_iter([("model.safetensors", file)]);
        let ckpt = block_on(Checkpoint::open(source)).unwrap();
        let mut names: Vec<_> = ckpt.tensor_names().collect();
        names.sort();
        assert_eq!(names, ["n", "w"]);
        let info = ckpt.tensor("w").unwrap();
        assert_eq!(
            (info.dtype, info.shape.clone(), info.byte_len()),
            (Dtype::Q8_0, vec![2, 64], 136)
        );
        assert_eq!(ckpt.prequantized_format(), Some(WeightFormat::Q8_0));
        let w = block_on(ckpt.read_weight("w", WeightFormat::Q8_0)).unwrap();
        assert_eq!(w.data, WeightData::Q8_0(blocks.clone()));
        // Other formats dequantize first.
        let f = block_on(ckpt.read_weight("w", WeightFormat::F32)).unwrap();
        assert_eq!(
            f.dequantize(),
            crate::quant::dequantize(&WeightData::Q8_0(blocks))
        );
        assert_eq!(block_on(ckpt.read_f32("n")).unwrap(), [1.0, 2.0]);
    }

    #[test]
    fn opens_gguf_files_with_hugging_face_names() {
        use crate::gguf::{GgmlType, GgufValue, GgufWriter};
        use crate::quant::{WeightData, quantize_from_f32};
        // Two query heads of 4 rows, stored in llama.cpp's interleaved order.
        let rows: Vec<f32> = (0..8 * 32).map(|i| (i / 32) as f32).collect();
        let order = crate::gguf::model::unpermute_rows(8, 2).unwrap();
        let mut file_rows = vec![0f32; rows.len()];
        for (hf, &file) in order.iter().enumerate() {
            file_rows[file * 32..file * 32 + 32].copy_from_slice(&rows[hf * 32..hf * 32 + 32]);
        }
        let WeightData::Q8_0(blocks) = quantize_from_f32(&file_rows, WeightFormat::Q8_0).unwrap()
        else {
            unreachable!()
        };
        let norm: Vec<u8> = [1f32, 2.0].iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut w = GgufWriter::new();
        w.metadata("general.architecture", GgufValue::String("llama".into()))
            .metadata("llama.block_count", GgufValue::U32(1))
            .metadata("llama.attention.head_count", GgufValue::U32(2))
            .tensor(
                "blk.0.attn_q.weight",
                &[8, 32],
                GgmlType::Q8_0,
                crate::ggml::encode_q8_0(&blocks),
            )
            .tensor("output_norm.weight", &[2], GgmlType::F32, norm);
        let source = FilesSource::from_iter([("m.gguf", w.to_bytes()), ("README.md", vec![])]);
        let ckpt = block_on(Checkpoint::open(source)).unwrap();
        assert_eq!(ckpt.gguf_files().len(), 1);
        assert_eq!(ckpt.gguf().unwrap().architecture(), Some("llama"));
        let name = "model.layers.0.self_attn.q_proj.weight";
        let q = ckpt.tensor(name).unwrap();
        assert_eq!((q.dtype, q.shape.clone()), (Dtype::Q8_0, vec![8, 32]));
        let weight = block_on(ckpt.read_weight(name, WeightFormat::Q8_0)).unwrap();
        assert_eq!(weight.format(), WeightFormat::Q8_0);
        // Back in the transformers order, values untouched.
        let values = weight.dequantize();
        for r in 0..8 {
            let row = &values[r * 32..r * 32 + 32];
            assert!(row.iter().all(|&v| (v - r as f32).abs() < 0.05), "row {r}");
        }
        assert_eq!(
            block_on(ckpt.read_f32("model.norm.weight")).unwrap(),
            [1.0, 2.0]
        );
        assert_eq!(ckpt.prequantized_format(), Some(WeightFormat::Q8_0));
        assert_eq!(ckpt.num_parameters(), 8 * 32 + 2);

        // Several GGUF files: the caller must pick one.
        let two = FilesSource::from_iter([("a.gguf", w.to_bytes()), ("b.gguf", w.to_bytes())]);
        assert!(matches!(
            block_on(Checkpoint::open(two)),
            Err(Error::Unsupported(_))
        ));
    }
}
