//! A safetensors checkpoint, possibly sharded, read through a
//! [`WeightSource`].
//!
//! Opening a checkpoint only fetches the safetensors headers (two small
//! reads per shard). Tensor data is read on demand, one tensor at a time, by
//! absolute byte range, so tensors the model never asks for (for example the
//! `mtp.*` multi-token-prediction heads some checkpoints ship) are never
//! downloaded.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use serde::Deserialize;

use crate::error::{Error, Result};
use crate::quant::{HostWeight, WeightFormat, bytes_to_f32};
use crate::safetensors::{HEADER_LEN_PREFIX, SafetensorsHeader, TensorInfo, read_header_len};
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

/// The tensors of a checkpoint and where to read them.
#[derive(Debug)]
pub struct Checkpoint<S> {
    source: S,
    shards: Vec<Shard>,
    /// Tensor name to index in `shards`.
    locations: HashMap<String, usize>,
}

#[derive(Deserialize)]
struct ShardIndex {
    weight_map: BTreeMap<String, String>,
}

impl<S: WeightSource> Checkpoint<S> {
    /// Discovers the safetensors files of `source` and reads their headers.
    ///
    /// Looks for, in order: `model.safetensors.index.json` (the shards it
    /// names, whatever their file names), `model.safetensors`, and finally,
    /// when the source can list its files, every `*.safetensors` file.
    pub async fn open(source: S) -> Result<Self> {
        let files = discover(&source).await?;
        Self::open_files(source, files).await
    }

    /// Reads the headers of the given safetensors files.
    pub async fn open_files(source: S, files: Vec<String>) -> Result<Self> {
        let mut shards = Vec::with_capacity(files.len());
        let mut locations = HashMap::new();
        for file in files {
            let header = read_header(&source, &file).await?;
            for name in header.tensors.keys() {
                if locations.insert(name.clone(), shards.len()).is_some() {
                    return Err(Error::InvalidTensor {
                        name: name.clone(),
                        reason: format!("tensor appears in several shards (again in `{file}`)"),
                    });
                }
            }
            shards.push(Shard { file, header });
        }
        Ok(Self {
            source,
            shards,
            locations,
        })
    }

    /// The underlying source.
    pub fn source(&self) -> &S {
        &self.source
    }

    /// The safetensors files, in the order they were opened.
    pub fn shards(&self) -> &[Shard] {
        &self.shards
    }

    /// Names of every tensor in the checkpoint.
    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.locations.keys().map(String::as_str)
    }

    /// Whether the checkpoint has a tensor called `name`.
    pub fn contains(&self, name: &str) -> bool {
        self.locations.contains_key(name)
    }

    /// Dtype, shape and offsets of a tensor.
    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        let shard = &self.shards[*self.locations.get(name)?];
        shard.header.tensor(name)
    }

    /// Like [`Checkpoint::tensor`], but a missing tensor is an error.
    pub fn require(&self, name: &str) -> Result<&TensorInfo> {
        self.tensor(name).ok_or_else(|| Error::MissingTensor {
            name: name.to_owned(),
        })
    }

    /// Reads the raw little-endian bytes of a tensor.
    pub async fn read_bytes(&self, name: &str) -> Result<Vec<u8>> {
        let missing = || Error::MissingTensor {
            name: name.to_owned(),
        };
        let shard = &self.shards[*self.locations.get(name).ok_or_else(missing)?];
        let range = shard.header.absolute_range(name).ok_or_else(missing)?;
        let expected = range.end - range.start;
        let bytes = self.source.read(&shard.file, Some(range)).await?;
        if bytes.len() as u64 != expected {
            return Err(Error::Read {
                file: shard.file.clone(),
                reason: format!(
                    "tensor `{name}`: expected {expected} bytes, got {}",
                    bytes.len()
                ),
            });
        }
        Ok(bytes)
    }

    /// Reads a floating-point tensor as f32.
    pub async fn read_f32(&self, name: &str) -> Result<Vec<f32>> {
        let info = self.require(name)?;
        let dtype = info.dtype;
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
    /// their stored dtype.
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

/// `[shape[0], product(rest)]`, the matrix view used for weights.
fn matrix_dims(shape: &[usize]) -> (usize, usize) {
    match shape {
        [] => (1, 1),
        [n] => (1, *n),
        [r, rest @ ..] => (*r, rest.iter().product()),
    }
}

/// Finds the safetensors files of a checkpoint.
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
            .into_iter()
            .filter(|f| f.ends_with(".safetensors"))
            .collect();
        if !files.is_empty() {
            return Ok(files);
        }
    }
    Err(Error::NoWeights {
        looked_for: format!("{INDEX_FILE}, {SINGLE_FILE}, *.safetensors"),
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
}
