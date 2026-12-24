//! [`GgufSource`]: one GGUF file seen as a Hugging Face checkpoint.

use std::ops::Range;
use std::sync::OnceLock;

use super::model::{
    config_json_with_rope_freqs, decode_rope_freqs, hf_model_type, rope_freqs_tensor,
    tokenizer_config_json,
};
use super::tokenizer::tokenizer_json_bytes;
use super::{GgufFile, read_header};
use crate::checkpoint::{INDEX_FILE, SINGLE_FILE};
use crate::error::{Error, Result};
use crate::source::WeightSource;

/// A source that serves one GGUF file of `inner` as a checkpoint
/// directory: the file itself, plus the `config.json`,
/// `tokenizer_config.json` and (when `inner` has none) `tokenizer.json` its
/// metadata implies. The bytes read at [`GgufSource::open`] (the header,
/// and the first tensors when the header is short) are kept, so opening a
/// [`Checkpoint`](crate::checkpoint::Checkpoint) on this source does not
/// fetch them again.
///
/// `config.json` always comes from the GGUF metadata. A `tokenizer.json`,
/// `tokenizer_config.json`, `generation_config.json` or chat template of
/// `inner` (the repository or directory the file sits in) takes
/// precedence over the metadata. Other weight files of `inner`
/// (safetensors, other GGUF files) are hidden.
#[derive(Debug)]
pub struct GgufSource<S> {
    inner: S,
    file: String,
    gguf: GgufFile,
    /// The first bytes of the file.
    prefix: Vec<u8>,
    config: Vec<u8>,
    tokenizer_config: Vec<u8>,
    /// The tokenizer built from the metadata, or why it cannot be: on first
    /// use, since a source is also opened to look at the tensors only.
    tokenizer: OnceLock<std::result::Result<Vec<u8>, String>>,
}

/// Files a [`GgufSource`] makes up.
const CONFIG: &str = "config.json";
const TOKENIZER: &str = "tokenizer.json";
const TOKENIZER_CONFIG: &str = "tokenizer_config.json";

impl<S: WeightSource> GgufSource<S> {
    /// Reads the header of `file` from `inner`.
    pub async fn open(inner: S, file: impl Into<String>) -> Result<Self> {
        let file = file.into();
        let (gguf, prefix) = read_header(&inner, &file).await?;
        // Llama 3 RoPE frequency factors: a small tensor (one value per
        // rotated frequency) that goes into the `config.json`.
        let rope_freqs = match rope_freqs_tensor(&gguf) {
            Some(tensor) => {
                let range = gguf
                    .absolute_range(tensor)
                    .ok_or_else(|| Error::InvalidTensor {
                        name: tensor.name.clone(),
                        reason: format!("unexpected type {}", tensor.ggml_type.name()),
                    })?;
                let bytes = if range.end <= prefix.len() as u64 {
                    slice(&file, &prefix, Some(range))?
                } else {
                    inner.read(&file, Some(range)).await?
                };
                Some(decode_rope_freqs(tensor, &bytes)?)
            }
            None => None,
        };
        let config =
            serde_json::to_vec(&config_json_with_rope_freqs(&gguf, rope_freqs.as_deref())?)
                .map_err(|e| Error::InvalidFile {
                    file: file.clone(),
                    reason: e.to_string(),
                })?;
        let tokenizer_config =
            serde_json::to_vec(&tokenizer_config_json(&gguf)).map_err(|e| Error::InvalidFile {
                file: file.clone(),
                reason: e.to_string(),
            })?;
        Ok(Self {
            inner,
            file,
            gguf,
            prefix,
            config,
            tokenizer_config,
            tokenizer: OnceLock::new(),
        })
    }

    /// The GGUF file's name in `inner`.
    pub fn file(&self) -> &str {
        &self.file
    }

    /// The parsed header.
    pub fn gguf(&self) -> &GgufFile {
        &self.gguf
    }

    /// Whether webslm maps this file's architecture to a Hugging Face one
    /// (its `config.json` then carries a supported `model_type`).
    pub fn is_mapped(&self) -> bool {
        self.gguf.architecture().and_then(hf_model_type).is_some()
    }

    /// The wrapped source.
    pub fn inner(&self) -> &S {
        &self.inner
    }

    /// The wrapped source, by value.
    pub fn into_inner(self) -> S {
        self.inner
    }

    async fn inner_or(
        &self,
        name: &str,
        range: Option<Range<u64>>,
        made: Result<&[u8]>,
    ) -> Result<Vec<u8>> {
        match self.inner.read(name, range.clone()).await {
            Err(e) if e.is_not_found() => slice(name, made?, range),
            other => other,
        }
    }

    fn hides(&self, name: &str) -> bool {
        name != self.file
            && (name.ends_with(".gguf")
                || name.ends_with(".safetensors")
                || name == INDEX_FILE
                || name == SINGLE_FILE)
    }
}

fn slice(name: &str, bytes: &[u8], range: Option<Range<u64>>) -> Result<Vec<u8>> {
    let Some(range) = range else {
        return Ok(bytes.to_vec());
    };
    usize::try_from(range.start)
        .ok()
        .zip(usize::try_from(range.end).ok())
        .and_then(|(start, end)| bytes.get(start..end))
        .map(<[u8]>::to_vec)
        .ok_or_else(|| Error::Read {
            file: name.to_owned(),
            reason: format!(
                "range {}..{} is outside the {}-byte file",
                range.start,
                range.end,
                bytes.len()
            ),
        })
}

impl<S: WeightSource> WeightSource for GgufSource<S> {
    async fn read(&self, file: &str, range: Option<Range<u64>>) -> Result<Vec<u8>> {
        match file {
            CONFIG => slice(file, &self.config, range),
            TOKENIZER => {
                let made = self
                    .tokenizer
                    .get_or_init(|| tokenizer_json_bytes(&self.gguf).map_err(|e| e.to_string()))
                    .as_deref()
                    .map_err(|e| Error::Tokenizer(e.clone()));
                self.inner_or(file, range, made).await
            }
            TOKENIZER_CONFIG => self.inner_or(file, range, Ok(&self.tokenizer_config)).await,
            name if name == self.file => match range {
                Some(r) if r.end <= self.prefix.len() as u64 => slice(name, &self.prefix, Some(r)),
                range => self.inner.read(name, range).await,
            },
            name if self.hides(name) => Err(Error::NotFound {
                file: name.to_owned(),
            }),
            name => self.inner.read(name, range).await,
        }
    }

    async fn list(&self) -> Result<Option<Vec<String>>> {
        let mut names: Vec<String> = [CONFIG, TOKENIZER, TOKENIZER_CONFIG]
            .iter()
            .map(|n| (*n).to_owned())
            .collect();
        names.push(self.file.clone());
        if let Some(listed) = self.inner.list().await? {
            names.extend(listed.into_iter().filter(|n| !self.hides(n)));
        }
        names.sort();
        names.dedup();
        Ok(Some(names))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{GgmlType, GgufValue, GgufWriter};
    use crate::source::FilesSource;
    use pollster::block_on;

    fn file() -> Vec<u8> {
        let s = |v: &str| GgufValue::String(v.to_owned());
        let mut w = GgufWriter::new();
        w.metadata("general.architecture", s("qwen3"))
            .metadata("qwen3.block_count", GgufValue::U32(1))
            .metadata("tokenizer.ggml.model", s("gpt2"))
            .metadata(
                "tokenizer.ggml.tokens",
                GgufValue::Array(vec![s("a"), s("b")]),
            )
            .metadata("tokenizer.ggml.merges", GgufValue::Array(vec![]))
            .metadata("tokenizer.chat_template", s("T"));
        w.tensor("token_embd.weight", &[2, 4], GgmlType::F32, vec![0; 32]);
        w.to_bytes()
    }

    #[test]
    fn reads_rope_frequency_factors_into_the_config() {
        let s = |v: &str| GgufValue::String(v.to_owned());
        let factors: Vec<u8> = [1.0f32, 8.0].iter().flat_map(|f| f.to_le_bytes()).collect();
        let mut w = GgufWriter::new();
        w.metadata("general.architecture", s("llama"))
            .metadata("llama.block_count", GgufValue::U32(1))
            .metadata("llama.embedding_length", GgufValue::U32(8))
            .metadata("llama.attention.head_count", GgufValue::U32(2))
            .metadata("tokenizer.ggml.model", s("gpt2"))
            .metadata(
                "tokenizer.ggml.tokens",
                GgufValue::Array(vec![s("a"), s("b")]),
            )
            .metadata("tokenizer.ggml.merges", GgufValue::Array(vec![]));
        w.tensor("token_embd.weight", &[2, 8], GgmlType::F32, vec![0; 64])
            .tensor("rope_freqs.weight", &[2], GgmlType::F32, factors);
        let inner = FilesSource::from_iter([("m.gguf", w.to_bytes())]);
        let source = block_on(GgufSource::open(inner, "m.gguf")).unwrap();
        let config: serde_json::Value =
            serde_json::from_slice(&block_on(source.read("config.json", None)).unwrap()).unwrap();
        assert_eq!(
            config["rope_scaling"],
            serde_json::json!({"rope_type": "freq_factors", "freq_factors": [1.0, 8.0]})
        );
    }

    #[test]
    fn serves_made_up_files_and_hides_other_weights() {
        let bytes = file();
        let inner = FilesSource::from_iter([
            ("m.gguf", bytes.clone()),
            ("other.gguf", bytes.clone()),
            ("model.safetensors", vec![0; 8]),
            ("generation_config.json", b"{}".to_vec()),
        ]);
        let source = block_on(GgufSource::open(inner, "m.gguf")).unwrap();
        assert!(source.is_mapped());
        let config: serde_json::Value =
            serde_json::from_slice(&block_on(source.read("config.json", None)).unwrap()).unwrap();
        assert_eq!(config["model_type"], "qwen3");
        let tokenizer_config: serde_json::Value =
            serde_json::from_slice(&block_on(source.read("tokenizer_config.json", None)).unwrap())
                .unwrap();
        assert_eq!(tokenizer_config["chat_template"], "T");
        assert!(block_on(source.read("tokenizer.json", None)).is_ok());
        assert!(
            block_on(source.read("model.safetensors", None))
                .unwrap_err()
                .is_not_found()
        );
        assert!(
            block_on(source.read("other.gguf", None))
                .unwrap_err()
                .is_not_found()
        );
        assert_eq!(
            block_on(source.read("generation_config.json", None)).unwrap(),
            b"{}"
        );
        // The header comes from memory, the data from the file.
        let end = bytes.len() as u64;
        assert_eq!(
            block_on(source.read("m.gguf", Some(0..4))).unwrap(),
            b"GGUF"
        );
        assert_eq!(
            block_on(source.read("m.gguf", Some(end - 32..end))).unwrap(),
            vec![0; 32]
        );
        let listed = block_on(source.list()).unwrap().unwrap();
        assert_eq!(
            listed,
            [
                "config.json",
                "generation_config.json",
                "m.gguf",
                "tokenizer.json",
                "tokenizer_config.json"
            ]
        );
    }

    #[test]
    fn files_next_to_the_gguf_win() {
        let inner = FilesSource::from_iter([
            ("m.gguf", file()),
            ("tokenizer.json", b"own".to_vec()),
            ("config.json", b"{\"model_type\": \"llama\"}".to_vec()),
        ]);
        let source = block_on(GgufSource::open(inner, "m.gguf")).unwrap();
        assert_eq!(
            block_on(source.read("tokenizer.json", None)).unwrap(),
            b"own"
        );
        // config.json always describes the GGUF file.
        let config = block_on(source.read("config.json", None)).unwrap();
        assert!(String::from_utf8(config).unwrap().contains("qwen3"));
    }
}
