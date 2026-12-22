//! Hugging Face Hub logic shared by every host: repository references,
//! search requests and their filtering, compatibility checks, memory
//! estimates and the list of files a model needs.
//!
//! Nothing here performs I/O. The native CLI and the browser build the
//! request paths below, run the HTTP requests themselves, and hand the JSON
//! back to these functions, so both apply exactly the same rules.
//!
//! The list of supported architectures lives in `webslm-models`
//! (`supported_model_types()`); it is passed in by the caller because this
//! crate does not know about architectures.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::checkpoint::{INDEX_FILE, SINGLE_FILE};
use crate::error::{Error, Result};
use crate::quant::WeightFormat;
use crate::safetensors::Dtype;

/// Revision used when a reference names none.
pub const DEFAULT_REVISION: &str = "main";

/// Default largest parameter count kept by a search: 2 billion.
pub const DEFAULT_MAX_PARAMS: u64 = 2_000_000_000;

/// Small files a model may read besides its weights. Missing ones are
/// skipped; `config.json` and `tokenizer.json` are required.
pub const METADATA_FILES: &[&str] = &[
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
    "chat_template.json",
    // Vision-language models: the image and video processors' settings.
    "preprocessor_config.json",
    "processor_config.json",
    "video_preprocessor_config.json",
    // Encoders: the sentence-transformers pipeline (pooling, normalization,
    // sequence length).
    "modules.json",
    "sentence_bert_config.json",
    "config_sentence_transformers.json",
    "1_Pooling/config.json",
];

/// Files a model cannot load without.
pub const REQUIRED_FILES: &[&str] = &["config.json", "tokenizer.json"];

/// A repository on the Hub, optionally pinned to a revision:
/// `org/name`, `org/name@branch`, `org/name@<commit sha>`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct RepoRef {
    /// `org/name`.
    pub repo: String,
    /// Branch, tag or commit; `None` means [`DEFAULT_REVISION`].
    pub revision: Option<String>,
}

impl RepoRef {
    /// The revision to resolve.
    pub fn revision(&self) -> &str {
        self.revision.as_deref().unwrap_or(DEFAULT_REVISION)
    }

    /// The `org` and `name` parts.
    pub fn parts(&self) -> (&str, &str) {
        self.repo.split_once('/').unwrap_or(("", &self.repo))
    }
}

impl fmt::Display for RepoRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.revision {
            Some(revision) => write!(f, "{}@{revision}", self.repo),
            None => f.write_str(&self.repo),
        }
    }
}

/// Characters Hugging Face allows in an organization or repository name.
fn valid_name(part: &str) -> bool {
    !part.is_empty()
        && part.len() <= 96
        && part != "."
        && part != ".."
        && part
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
}

impl FromStr for RepoRef {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self> {
        let invalid = |reason: &str| {
            Error::Unsupported(format!(
                "repository `{s}`: {reason} (expected org/name or org/name@revision)"
            ))
        };
        let (repo, revision) = match s.split_once('@') {
            Some((repo, revision)) => (repo, Some(revision)),
            None => (s, None),
        };
        let Some((org, name)) = repo.split_once('/') else {
            return Err(invalid("missing the organization"));
        };
        if !valid_name(org) || !valid_name(name) {
            return Err(invalid("invalid characters"));
        }
        if let Some(revision) = revision {
            let ok = !revision.is_empty()
                && revision.len() <= 256
                && !revision.split('/').any(|p| p.is_empty() || p == "..")
                && revision
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | '/'));
            if !ok {
                return Err(invalid("invalid revision"));
            }
        }
        Ok(Self {
            repo: repo.to_owned(),
            revision: revision.map(str::to_owned),
        })
    }
}

/// Whether `revision` is a full 40-character commit sha.
pub fn is_commit_sha(revision: &str) -> bool {
    revision.len() == 40 && revision.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Percent-encodes everything except RFC 3986 unreserved characters.
pub fn percent_encode(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for byte in text.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~') {
            out.push(byte as char);
        } else {
            out.push_str(&format!("%{byte:02X}"));
        }
    }
    out
}

/// Path and query of a model search, sorted by downloads, with the fields
/// [`ModelInfo`] reads (`config`, `safetensors`, `gguf`, `gated`...).
pub fn search_path(query: &str, limit: usize) -> String {
    format!(
        "/api/models?search={}&sort=downloads&direction=-1&limit={limit}\
         &expand[]=safetensors&expand[]=gguf&expand[]=config&expand[]=gated\
         &expand[]=downloads&expand[]=pipeline_tag&expand[]=library_name&expand[]=tags",
        percent_encode(query)
    )
}

/// Path of the metadata of one revision, with file sizes and LFS hashes.
pub fn model_info_path(repo: &str, revision: &str) -> String {
    format!(
        "/api/models/{repo}/revision/{}?blobs=true",
        percent_encode(revision)
    )
}

/// Path that downloads `file` at `revision` (a commit sha, ideally).
pub fn resolve_path(repo: &str, revision: &str, file: &str) -> String {
    let file: Vec<String> = file.split('/').map(percent_encode).collect();
    format!(
        "/{repo}/resolve/{}/{}",
        percent_encode(revision),
        file.join("/")
    )
}

/// Whether access to a repository needs approval.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Gated {
    /// Open to everyone.
    #[default]
    No,
    /// Granted automatically once the user accepts the terms (needs a token).
    Auto,
    /// Granted by the authors (needs a token).
    Manual,
}

impl Gated {
    fn from_json(value: Option<&Value>) -> Self {
        match value {
            Some(Value::String(s)) if s == "manual" => Self::Manual,
            Some(Value::String(_)) | Some(Value::Bool(true)) => Self::Auto,
            _ => Self::No,
        }
    }

    /// Whether downloading needs a token.
    pub fn is_gated(self) -> bool {
        self != Self::No
    }
}

/// One file of a repository revision.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RepoFile {
    /// Path relative to the repository root.
    pub name: String,
    /// Size in bytes, when the API reported it.
    pub size: Option<u64>,
    /// SHA-256 of the content, for files stored with Git LFS.
    pub sha256: Option<String>,
    /// Git blob id (SHA-1 of `blob <size>\0<content>`), for regular files.
    pub blob_id: Option<String>,
}

/// What the Hub API says about the GGUF files of a repository (its `gguf`
/// field).
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize)]
pub struct GgufSummary {
    /// `general.architecture`, e.g. `llama`.
    pub architecture: Option<String>,
    /// Parameter count.
    pub parameters: Option<u64>,
    /// Context length.
    pub context_length: Option<u64>,
}

/// What the Hub API says about a model, from a search hit or the metadata
/// of one revision.
#[derive(Debug, Clone, PartialEq, Default, Serialize)]
pub struct ModelInfo {
    /// `org/name`.
    pub id: String,
    /// Resolved commit (revision metadata only).
    pub sha: Option<String>,
    /// `config.json` `model_type`, as indexed by the Hub.
    pub model_type: Option<String>,
    /// `config.json` `architectures`.
    pub architectures: Vec<String>,
    /// Access restrictions.
    pub gated: Gated,
    /// Parameter count of the safetensors weights.
    pub parameters: Option<u64>,
    /// Parameter count per stored dtype (`"BF16"`, `"F32"`...).
    pub parameters_by_dtype: BTreeMap<String, u64>,
    /// Downloads over the last 30 days.
    pub downloads: Option<u64>,
    /// Hub task, e.g. `text-generation`.
    pub pipeline_tag: Option<String>,
    /// Library the repository is for, e.g. `transformers` or
    /// `sentence-transformers`.
    pub library_name: Option<String>,
    /// Hub tags.
    pub tags: Vec<String>,
    /// The repository's GGUF files, when it has some.
    pub gguf: Option<GgufSummary>,
    /// Files of the revision, when listed.
    pub files: Option<Vec<RepoFile>>,
}

impl ModelInfo {
    /// Reads one model object of the Hub API.
    pub fn from_json(value: &Value) -> Result<Self> {
        let object = value.as_object().ok_or_else(|| Error::InvalidFile {
            file: "Hub API response".to_owned(),
            reason: "expected a JSON object".to_owned(),
        })?;
        let str_field = |key: &str| object.get(key).and_then(Value::as_str).map(str::to_owned);
        let id = str_field("id")
            .or_else(|| str_field("modelId"))
            .ok_or_else(|| Error::InvalidFile {
                file: "Hub API response".to_owned(),
                reason: "model without an `id`".to_owned(),
            })?;
        let config = object.get("config").and_then(Value::as_object);
        let model_type = config
            .and_then(|c| c.get("model_type"))
            .and_then(Value::as_str)
            .map(str::to_owned);
        let architectures = config
            .and_then(|c| c.get("architectures"))
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(Value::as_str)
                    .map(str::to_owned)
                    .collect()
            })
            .unwrap_or_default();
        let safetensors = object.get("safetensors").and_then(Value::as_object);
        let parameters_by_dtype: BTreeMap<String, u64> = safetensors
            .and_then(|s| s.get("parameters"))
            .and_then(Value::as_object)
            .map(|p| {
                p.iter()
                    .filter_map(|(k, v)| Some((k.clone(), v.as_u64()?)))
                    .collect()
            })
            .unwrap_or_default();
        let gguf = object
            .get("gguf")
            .and_then(Value::as_object)
            .map(|g| GgufSummary {
                architecture: g
                    .get("architecture")
                    .and_then(Value::as_str)
                    .map(str::to_owned),
                parameters: g.get("total").and_then(Value::as_u64),
                context_length: g.get("context_length").and_then(Value::as_u64),
            });
        let parameters = safetensors
            .and_then(|s| s.get("total"))
            .and_then(Value::as_u64)
            .or_else(|| {
                (!parameters_by_dtype.is_empty()).then(|| total_count(&parameters_by_dtype))
            })
            .or_else(|| gguf.as_ref().and_then(|g| g.parameters));
        let files = object
            .get("siblings")
            .and_then(Value::as_array)
            .map(|siblings| {
                siblings
                    .iter()
                    .filter_map(|s| {
                        let name = s.get("rfilename")?.as_str()?.to_owned();
                        let lfs = s.get("lfs");
                        Some(RepoFile {
                            name,
                            size: s
                                .get("size")
                                .and_then(Value::as_u64)
                                .or_else(|| lfs?.get("size")?.as_u64()),
                            sha256: lfs
                                .and_then(|l| l.get("sha256").or_else(|| l.get("oid")))
                                .and_then(Value::as_str)
                                .map(str::to_owned),
                            blob_id: s.get("blobId").and_then(Value::as_str).map(str::to_owned),
                        })
                    })
                    .collect()
            });
        Ok(Self {
            id,
            sha: str_field("sha"),
            model_type,
            architectures,
            gated: Gated::from_json(object.get("gated")),
            parameters,
            parameters_by_dtype,
            downloads: object.get("downloads").and_then(Value::as_u64),
            pipeline_tag: str_field("pipeline_tag"),
            library_name: str_field("library_name"),
            tags: object
                .get("tags")
                .and_then(Value::as_array)
                .map(|t| {
                    t.iter()
                        .filter_map(Value::as_str)
                        .map(str::to_owned)
                        .collect()
                })
                .unwrap_or_default(),
            gguf,
            files,
        })
    }

    /// Reads a search response (a JSON array of models). Entries without an
    /// id are skipped.
    pub fn list_from_json(bytes: &[u8]) -> Result<Vec<Self>> {
        let value: Value = serde_json::from_slice(bytes).map_err(|e| Error::InvalidFile {
            file: "Hub search response".to_owned(),
            reason: e.to_string(),
        })?;
        let array = value.as_array().ok_or_else(|| Error::InvalidFile {
            file: "Hub search response".to_owned(),
            reason: "expected a JSON array".to_owned(),
        })?;
        Ok(array
            .iter()
            .filter_map(|m| Self::from_json(m).ok())
            .collect())
    }

    /// Size of the safetensors weights as stored, from the per-dtype
    /// parameter counts.
    pub fn weights_bytes(&self) -> Option<u64> {
        if self.parameters_by_dtype.is_empty() {
            return None;
        }
        Some(
            self.parameters_by_dtype
                .iter()
                .map(|(dtype, &n)| n.saturating_mul(dtype_bytes(dtype)))
                .fold(0, u64::saturating_add),
        )
    }

    /// Whether the revision lists a file.
    pub fn has_file(&self, name: &str) -> Option<bool> {
        self.files
            .as_ref()
            .map(|files| files.iter().any(|f| f.name == name))
    }

    /// The `model_type` webslm runs the repository's GGUF files as: the
    /// Hugging Face name of their architecture (`llama`, `qwen3`...), or the
    /// architecture itself (for families registered by name).
    pub fn gguf_model_type(&self) -> Option<&str> {
        let architecture = self.gguf.as_ref()?.architecture.as_deref()?;
        Some(crate::gguf::model::hf_model_type(architecture).unwrap_or(architecture))
    }
}

/// Bytes per value of a safetensors dtype name (unknown names count 2).
/// The parameters of every dtype together. The counts come from the Hub's
/// answer: absurd ones add up to a huge number, not to a small one.
fn total_count(by_dtype: &BTreeMap<String, u64>) -> u64 {
    by_dtype
        .values()
        .fold(0, |n, &count| n.saturating_add(count))
}

fn dtype_bytes(dtype: &str) -> u64 {
    match serde_json::from_value::<Dtype>(Value::String(dtype.to_owned())) {
        Ok(Dtype::Bool | Dtype::U8 | Dtype::I8 | Dtype::F8E5M2 | Dtype::F8E4M3) => 1,
        Ok(Dtype::I16 | Dtype::U16 | Dtype::F16 | Dtype::BF16) => 2,
        Ok(Dtype::I64 | Dtype::U64 | Dtype::F64) => 8,
        Ok(_) => 4,
        Err(_) => 2,
    }
}

/// Estimated resident memory, in bytes, of a model with `parameters`
/// parameters loaded in `format`: the converted weights (with the embedding
/// and output matrices kept in Q8_0 when loading in 4 bits, as the engine
/// does) plus 10% and 64 MiB for activations, tokenizer and runtime. The
/// KV cache comes on top and grows with the context.
pub fn estimate_memory(parameters: u64, format: WeightFormat) -> u64 {
    // Bytes per value times 32: Q8_0 blocks are 34 bytes per 32 values,
    // Q4_0 and Q4_K 18 bytes, Q4_1 and Q4_0_16 20 bytes.
    let per_32 = match format {
        WeightFormat::F32 => 128,
        WeightFormat::F16 | WeightFormat::BF16 => 64,
        WeightFormat::Q8_0 => 34,
        // Embeddings and the head (often a sixth of a small model) stay in
        // Q8_0: count 2 more bytes per 32 values on average.
        WeightFormat::Q4_0 | WeightFormat::Q4_K => 20,
        WeightFormat::Q4_1 | WeightFormat::Q4_0_16 => 22,
    };
    let weights = parameters.saturating_mul(per_32) / 32;
    weights + weights / 10 + (64 << 20)
}

/// Why a model can or cannot run with webslm.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize)]
pub struct Compatibility {
    /// Reasons the model cannot run; empty when it can.
    pub problems: Vec<String>,
    /// Things that do not block running it (e.g. gated access).
    pub notes: Vec<String>,
    /// Whether it is an embedding model (it runs, when supported, with
    /// `embed` rather than for text generation).
    pub embedding: bool,
    /// Whether it is a supported speech recognition model (it runs with
    /// `transcribe`).
    pub speech: bool,
}

impl Compatibility {
    /// Whether nothing blocks the model.
    pub fn is_supported(&self) -> bool {
        self.problems.is_empty()
    }
}

/// The architectures a build runs, as `webslm-models` lists them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Architectures<'a> {
    /// Text generation (`supported_model_types()`).
    pub generative: &'a [&'a str],
    /// Embeddings (`supported_encoder_types()`).
    pub encoders: &'a [&'a str],
    /// Speech recognition (`supported_speech_types()`).
    pub speech: &'a [&'a str],
}

/// Checks the Hub metadata of a model against the architectures this build
/// supports and a parameter limit. Uses only what the API returns: no file
/// is downloaded.
///
/// A supported encoder architecture (BERT, ModernBERT, model2vec) is an
/// embedding model and runs as one ([`Compatibility::embedding`]); any
/// other embedding, reranker or classifier checkpoint is refused, even of a
/// supported decoder architecture ([`EMBEDDING_REASON`]).
pub fn check_compatibility(
    info: &ModelInfo,
    architectures: Architectures<'_>,
    max_params: Option<u64>,
) -> Compatibility {
    let mut out = Compatibility::default();
    let split = info.files.as_ref().is_some_and(|files| {
        let names = files.iter().map(|f| f.name.clone()).collect::<Vec<_>>();
        crate::decision::is_decision_listing(&names)
    });
    let encoder = info
        .model_type
        .as_deref()
        .is_some_and(|t| architectures.encoders.contains(&t))
        || info
            .gguf_model_type()
            .is_some_and(|t| architectures.encoders.contains(&t))
        || (split && architectures.encoders.contains(&"modernbert"));
    let speech = info
        .model_type
        .as_deref()
        .is_some_and(|t| architectures.speech.contains(&t));
    out.speech = speech;
    let embedding = !speech && (encoder || is_embedding_model(info));
    out.embedding = embedding;
    if embedding && !encoder {
        out.problems.push(EMBEDDING_REASON.to_owned());
    }
    let supported_model_types = architectures.generative;
    // GGUF files of a supported architecture run whatever the rest of the
    // repository holds.
    let gguf_files = info.files.as_ref().map(|files| {
        files
            .iter()
            .any(|f| crate::checkpoint::is_gguf_file(&f.name))
    });
    if let Some(model_type) = info.gguf_model_type()
        && (supported_model_types.contains(&model_type)
            || architectures.encoders.contains(&model_type))
        && gguf_files != Some(false)
    {
        out.notes.push(format!("GGUF ({model_type})"));
        common_checks(info, embedding, max_params, &mut out);
        return out;
    }
    match info.model_type.as_deref() {
        None if encoder => {}
        None => out
            .problems
            .push("no config.json model_type (not a transformers checkpoint?)".to_owned()),
        Some(t) if !supported_model_types.contains(&t) && !encoder && !speech => out
            .problems
            .push(format!("model_type `{t}` is not supported yet")),
        Some(_) => {}
    }
    let has_safetensors = !info.parameters_by_dtype.is_empty()
        || (info.gguf.is_none() && info.parameters.is_some())
        || info
            .files
            .as_ref()
            .is_some_and(|f| f.iter().any(|f| f.name.ends_with(".safetensors")));
    if !has_safetensors {
        out.problems.push("no safetensors weights".to_owned());
    }
    // Pre-quantized checkpoints (MLX, GPTQ, AWQ, bitsandbytes, FP8) pack
    // their weights in integer or 8-bit float tensors webslm does not read.
    // A few integer buffers (position ids) are fine, and so are the `I8`
    // values of webslm's own `Q8_0` checkpoints (tagged `webslm`, see
    // `crate::prequant`).
    let total = total_count(&info.parameters_by_dtype);
    let webslm_q8 = info.tags.iter().any(|t| t == PREQUANT_TAG);
    let packed: Vec<&str> = info
        .parameters_by_dtype
        .iter()
        .filter(|(dtype, n)| {
            !matches!(dtype.as_str(), "F32" | "F16" | "BF16" | "F64")
                && !(webslm_q8 && dtype.as_str() == "I8")
                && n.saturating_mul(100) > total
        })
        .map(|(dtype, _)| dtype.as_str())
        .collect();
    if !packed.is_empty() {
        out.problems.push(format!(
            "pre-quantized weights ({}); webslm converts F32, F16 and BF16 checkpoints itself",
            packed.join(", ")
        ));
    }
    if let Some(files) = &info.files
        && !split
    {
        for required in REQUIRED_FILES {
            if !files.iter().any(|f| f.name == *required) {
                out.problems.push(format!("no {required}"));
            }
        }
    }
    common_checks(info, embedding || speech, max_params, &mut out);
    if speech {
        out.notes.push(
            "speech recognition model: load it and call `transcribe` (`webslm transcribe`)"
                .to_owned(),
        );
    }
    if encoder {
        out.notes
            .push("embedding model: load it and call `embed`".to_owned());
        if let Some(tag) = info
            .pipeline_tag
            .as_deref()
            .filter(|t| matches!(*t, "text-classification" | "text-ranking"))
        {
            out.notes.push(format!(
                "pipeline `{tag}`: its classification head is not run, only the pooled embedding"
            ));
        }
    }
    out
}

/// Tag of the checkpoints `webslm export --quant q8` writes.
pub const PREQUANT_TAG: &str = "webslm";

/// The size limit, gating and task checks every repository gets.
fn common_checks(
    info: &ModelInfo,
    // Not a text generation model (embeddings, speech recognition).
    embedding: bool,
    max_params: Option<u64>,
    out: &mut Compatibility,
) {
    if let (Some(n), Some(max)) = (info.parameters, max_params)
        && n > max
    {
        out.problems.push(format!(
            "{} parameters, above the {} limit",
            format_count(n),
            format_count(max)
        ));
    }
    if info.gated.is_gated() {
        out.notes
            .push("gated: accept the terms on huggingface.co and set HF_TOKEN".to_owned());
    }
    if let Some(tag) = &info.pipeline_tag
        && !embedding
        && !GENERATIVE_PIPELINES.contains(&tag.as_str())
    {
        out.notes
            .push(format!("pipeline `{tag}`: not trained for text generation"));
    }
}

/// Why an embedding, reranker or classifier checkpoint of an architecture
/// other than the supported encoders is refused.
pub const EMBEDDING_REASON: &str = "embedding model of an unsupported architecture (webslm embeds with BERT, ModernBERT and model2vec)";

/// Hub tasks of encoders: embeddings, rerankers, classifiers.
const ENCODER_PIPELINES: &[&str] = &[
    "feature-extraction",
    "sentence-similarity",
    "text-ranking",
    "text-classification",
];

/// Whether a repository holds an embedding, reranker or classification
/// model rather than one for text generation, even when its architecture
/// is a supported decoder (`Qwen/Qwen3-Embedding-0.6B` is a `qwen3`): an
/// encoder task, the `sentence-transformers` library or its files
/// (`modules.json`, `config_sentence_transformers.json`), and as a last
/// resort a name with `-Embedding` or `-Reranker` in it.
pub fn is_embedding_model(info: &ModelInfo) -> bool {
    const ST: &str = "sentence-transformers";
    if info
        .pipeline_tag
        .as_deref()
        .is_some_and(|t| ENCODER_PIPELINES.contains(&t))
        || info.library_name.as_deref() == Some(ST)
        || info.tags.iter().any(|t| t == ST)
    {
        return true;
    }
    if info.files.as_ref().is_some_and(|files| {
        files
            .iter()
            .any(|f| f.name == "modules.json" || f.name == "config_sentence_transformers.json")
    }) {
        return true;
    }
    let name = info
        .id
        .rsplit('/')
        .next()
        .unwrap_or_default()
        .to_ascii_lowercase();
    name.contains("-embedding") || name.contains("-reranker")
}

/// Hub tasks of models that generate text.
const GENERATIVE_PIPELINES: &[&str] =
    &["text-generation", "text2text-generation", "conversational"];

/// Options of [`filter_search`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SearchFilter {
    /// Largest parameter count kept (`None`: no limit).
    pub max_params: Option<u64>,
    /// Keep incompatible models too (marked as such).
    pub include_unsupported: bool,
    /// Largest number of results.
    pub limit: usize,
}

impl Default for SearchFilter {
    fn default() -> Self {
        Self {
            max_params: Some(DEFAULT_MAX_PARAMS),
            include_unsupported: false,
            limit: 20,
        }
    }
}

/// One search result with its compatibility verdict and memory estimates.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SearchHit {
    /// Hub metadata.
    pub info: ModelInfo,
    /// Whether it runs, and why not.
    pub compatibility: Compatibility,
    /// Size of the checkpoint's weights as stored.
    pub weights_bytes: Option<u64>,
    /// Estimated memory in Q8_0 ([`estimate_memory`]).
    pub memory_q8: Option<u64>,
    /// Estimated memory in Q4_0.
    pub memory_q4: Option<u64>,
}

/// Turns search results into hits, keeping the order (most downloaded
/// first) and, unless `include_unsupported`, only models webslm can run.
pub fn filter_search(
    models: Vec<ModelInfo>,
    architectures: Architectures<'_>,
    filter: &SearchFilter,
) -> Vec<SearchHit> {
    models
        .into_iter()
        .map(|info| {
            let compatibility = check_compatibility(&info, architectures, filter.max_params);
            SearchHit {
                weights_bytes: info.weights_bytes(),
                memory_q8: info
                    .parameters
                    .map(|n| estimate_memory(n, WeightFormat::Q8_0)),
                memory_q4: info
                    .parameters
                    .map(|n| estimate_memory(n, WeightFormat::Q4_0)),
                compatibility,
                info,
            }
        })
        .filter(|hit| filter.include_unsupported || hit.compatibility.is_supported())
        .take(filter.limit)
        .collect()
}

/// The shard index of a sharded checkpoint.
#[derive(Deserialize)]
struct ShardIndex {
    weight_map: BTreeMap<String, String>,
}

/// Safetensors files named by a `model.safetensors.index.json`.
pub fn shards_from_index(index: &[u8]) -> Result<Vec<String>> {
    let index: ShardIndex = serde_json::from_slice(index).map_err(|e| Error::InvalidFile {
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
    if let Some(bad) = files.iter().find(|f| !is_safe_file_name(f)) {
        return Err(Error::InvalidFile {
            file: INDEX_FILE.to_owned(),
            reason: format!("weight_map names `{bad}`, not a file of the repository"),
        });
    }
    Ok(files.into_iter().collect())
}

/// Whether `name`, a file name chosen by a repository, names a file inside
/// the directory it is joined to, on every platform: a relative path of
/// normal components separated by `/`, without backslashes or colons
/// (Windows separators and drives).
pub fn is_safe_file_name(name: &str) -> bool {
    !name.contains(['\\', ':', '\0'])
        && name
            .split('/')
            .all(|p| !p.is_empty() && p != "." && p != "..")
}

/// What to download from a repository revision.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WeightFiles {
    /// These safetensors files.
    Files(Vec<String>),
    /// Download [`INDEX_FILE`] first and pass it to [`shards_from_index`].
    FromIndex,
}

/// The files a model needs among `available` (the revision's file list):
/// the metadata files that exist and the weights, following the same order
/// the loader uses: the shard index, else `model.safetensors`, else every
/// top-level `*.safetensors` file. Other files (ONNX, GGUF, READMEs,
/// training logs...) are never downloaded.
///
/// A PEFT LoRA adapter repository (`adapter_config.json` and
/// `adapter_model.safetensors`, no `config.json`) needs only those two
/// files. A `diffusers` text-to-image pipeline (`model_index.json`) or a
/// standalone autoencoder needs the files
/// [`crate::diffusion::needed_files`] picks.
pub fn needed_files(available: &[String]) -> Result<(Vec<String>, WeightFiles)> {
    needed_files_for(available, None)
}

/// Like [`needed_files`], for a GGUF file: `gguf` names one, else a
/// repository without safetensors weights runs its preferred GGUF file
/// ([`pick_gguf`]). The weights are then that one file, and the metadata
/// the tokenizer and template files the repository has (none is required:
/// the GGUF metadata holds the configuration, vocabulary and template).
pub fn needed_files_for(
    available: &[String],
    gguf: Option<&str>,
) -> Result<(Vec<String>, WeightFiles)> {
    let has = |name: &str| available.iter().any(|f| f == name);
    let has_safetensors = has(INDEX_FILE)
        || available
            .iter()
            .any(|f| !f.contains('/') && f.ends_with(".safetensors"));
    let gguf = match gguf {
        Some(file) if !has(file) => {
            return Err(Error::NotFound {
                file: file.to_owned(),
            });
        }
        Some(file) => Some(file.to_owned()),
        None if !has_safetensors && !is_adapter_listing(available) => pick_gguf(available),
        None => None,
    };
    let decision = crate::decision::is_decision_listing(available);
    if gguf.is_none()
        && !decision
        && let Some(pipeline) = crate::diffusion::needed_files(available)
    {
        let (metadata, weights) = pipeline?;
        return Ok((metadata, WeightFiles::Files(weights)));
    }
    if let Some(file) = gguf {
        let metadata = METADATA_FILES
            .iter()
            .filter(|f| has(f))
            .map(|f| (*f).to_owned())
            .collect();
        return Ok((metadata, WeightFiles::Files(vec![file])));
    }
    if is_adapter_listing(available) {
        return Ok((
            vec![crate::lora::ADAPTER_CONFIG_FILE.to_owned()],
            WeightFiles::Files(vec![crate::lora::ADAPTER_WEIGHTS_FILE.to_owned()]),
        ));
    }
    for required in if decision { &[][..] } else { REQUIRED_FILES } {
        if !has(required) {
            return Err(Error::NotFound {
                file: (*required).to_owned(),
            });
        }
    }
    let metadata = METADATA_FILES
        .iter()
        .chain(crate::decision::NESTED_FILES.iter().filter(|_| decision))
        .filter(|f| has(f))
        .map(|f| (*f).to_owned())
        .collect();
    let weights = if has(INDEX_FILE) {
        WeightFiles::FromIndex
    } else if has(SINGLE_FILE) {
        WeightFiles::Files(vec![SINGLE_FILE.to_owned()])
    } else {
        let top_level: Vec<String> = available
            .iter()
            .filter(|f| !f.contains('/') && f.ends_with(".safetensors"))
            .cloned()
            .collect();
        if top_level.is_empty() {
            return Err(Error::NoWeights {
                looked_for: format!("{INDEX_FILE}, {SINGLE_FILE}, *.safetensors"),
            });
        }
        WeightFiles::Files(top_level)
    };
    Ok((metadata, weights))
}

/// The GGUF file webslm runs from a repository that holds several (one per
/// quantization, usually), when none is named: `Q8_0`, else `Q4_K_M`,
/// `Q4_0`, `Q4_K_S`, `F16`, `BF16`, else the first by name. Split files
/// (`-00001-of-00002.gguf`) and multimodal projectors (`mmproj`) are left
/// out.
pub fn pick_gguf(available: &[String]) -> Option<String> {
    let mut candidates: Vec<&String> = available
        .iter()
        .filter(|f| {
            let lower = f.to_ascii_lowercase();
            lower.ends_with(".gguf")
                && !f.contains('/')
                && !lower.contains("mmproj")
                && !lower.contains("-of-0")
        })
        .collect();
    candidates.sort();
    for preferred in ["q8_0", "q4_k_m", "q4_0", "q4_k_s", "f16", "bf16"] {
        if let Some(found) = candidates
            .iter()
            .find(|f| f.to_ascii_lowercase().contains(preferred))
        {
            return Some((*found).clone());
        }
    }
    candidates.first().map(|f| (*f).clone())
}

/// Whether a repository file list is a PEFT LoRA adapter rather than a
/// model: it has `adapter_config.json` and `adapter_model.safetensors` but
/// no `config.json`.
pub fn is_adapter_listing(available: &[String]) -> bool {
    let has = |name: &str| available.iter().any(|f| f == name);
    has(crate::lora::ADAPTER_CONFIG_FILE)
        && has(crate::lora::ADAPTER_WEIGHTS_FILE)
        && !has("config.json")
}

/// Parses a parameter count such as `2B`, `500M`, `1.5b`, `360m`, `7e9` or
/// `1000000`.
pub fn parse_count(text: &str) -> Result<u64> {
    let t = text.trim();
    let (number, scale) = match t.chars().last().map(|c| c.to_ascii_lowercase()) {
        Some('k') => (&t[..t.len() - 1], 1e3),
        Some('m') => (&t[..t.len() - 1], 1e6),
        Some('b' | 'g') => (&t[..t.len() - 1], 1e9),
        Some('t') => (&t[..t.len() - 1], 1e12),
        _ => (t, 1.0),
    };
    let value: f64 = number
        .trim()
        .parse()
        .map_err(|_| Error::Unsupported(format!("parameter count `{text}` (e.g. 2B or 500M)")))?;
    if !value.is_finite() || value < 0.0 {
        return Err(Error::Unsupported(format!("parameter count `{text}`")));
    }
    Ok((value * scale).round() as u64)
}

/// Formats a count with a K/M/B suffix: `134.5M`, `1.7B`.
pub fn format_count(n: u64) -> String {
    let n = n as f64;
    if n >= 1e9 {
        format!("{:.1}B", n / 1e9)
    } else if n >= 1e6 {
        format!("{:.1}M", n / 1e6)
    } else if n >= 1e3 {
        format!("{:.1}K", n / 1e3)
    } else {
        format!("{n}")
    }
}

/// Formats a byte size in binary units: `256.6 MiB`, `1.4 GiB`.
pub fn format_bytes(n: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KiB", "MiB", "GiB", "TiB"];
    let mut value = n as f64;
    let mut unit = 0;
    while value >= 1024.0 && unit < UNITS.len() - 1 {
        value /= 1024.0;
        unit += 1;
    }
    if unit == 0 {
        format!("{n} B")
    } else {
        format!("{value:.1} {}", UNITS[unit])
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    const SUPPORTED: Architectures<'static> = Architectures {
        generative: &["llama", "qwen3"],
        encoders: &["bert", "modernbert"],
        speech: &["whisper"],
    };

    #[test]
    fn absurd_parameter_counts_do_not_wrap() {
        let info = ModelInfo::from_json(&json!({
            "id": "a/b",
            "config": {"model_type": "llama"},
            "pipeline_tag": "text-generation",
            "safetensors": {"parameters": {"F32": 1u64 << 62, "F16": u64::MAX}},
        }))
        .unwrap();
        assert_eq!(info.parameters, Some(u64::MAX));
        assert_eq!(info.weights_bytes(), Some(u64::MAX));
        assert!(!check_compatibility(&info, SUPPORTED, Some(1_000_000_000)).is_supported());
    }

    #[test]
    fn embedding_models_are_not_for_generation() {
        let info = |extra: Value| {
            let mut value = json!({
                "id": "Qwen/Qwen3-0.6B",
                "config": {"model_type": "qwen3"},
                "safetensors": {"total": 600_000_000, "parameters": {"BF16": 600_000_000}},
                "pipeline_tag": "text-generation",
            });
            for (k, v) in extra.as_object().unwrap() {
                value[k] = v.clone();
            }
            ModelInfo::from_json(&value).unwrap()
        };
        let chat = info(json!({}));
        assert!(!is_embedding_model(&chat));
        assert!(check_compatibility(&chat, SUPPORTED, None).is_supported());
        for extra in [
            json!({"pipeline_tag": "feature-extraction"}),
            json!({"pipeline_tag": "text-ranking"}),
            json!({"library_name": "sentence-transformers"}),
            json!({"tags": ["sentence-transformers", "qwen3"]}),
            json!({"siblings": [{"rfilename": "config.json"}, {"rfilename": "modules.json"}]}),
            json!({"id": "Qwen/Qwen3-Embedding-0.6B"}),
            json!({"id": "Qwen/Qwen3-Reranker-0.6B"}),
        ] {
            let model = info(extra.clone());
            assert!(is_embedding_model(&model), "{extra}");
            let compatibility = check_compatibility(&model, SUPPORTED, None);
            assert!(
                compatibility
                    .problems
                    .contains(&EMBEDDING_REASON.to_owned()),
                "{extra}"
            );
            assert!(
                !compatibility.notes.iter().any(|n| n.contains("pipeline")),
                "{extra}"
            );
        }
        assert!(search_path("qwen", 5).contains("expand[]=tags"));
    }

    #[test]
    fn whisper_is_a_speech_model() {
        let whisper = ModelInfo::from_json(&json!({
            "id": "openai/whisper-tiny",
            "config": {"model_type": "whisper"},
            "pipeline_tag": "automatic-speech-recognition",
            "safetensors": {"total": 37_760_640, "parameters": {"F32": 37_760_640}},
        }))
        .unwrap();
        let verdict = check_compatibility(&whisper, SUPPORTED, None);
        assert!(verdict.is_supported(), "{verdict:?}");
        assert!(verdict.speech && !verdict.embedding, "{verdict:?}");
        assert!(
            verdict.notes.iter().any(|n| n.contains("transcribe"))
                && !verdict.notes.iter().any(|n| n.contains("pipeline")),
            "{verdict:?}"
        );
        let none = Architectures {
            speech: &[],
            ..SUPPORTED
        };
        assert!(!check_compatibility(&whisper, none, None).is_supported());
    }

    #[test]
    fn supported_encoders_are_embedding_models() {
        let info = |model_type: &str, id: &str, extra: Value| {
            let mut value = json!({
                "id": id,
                "config": {"model_type": model_type},
                "safetensors": {"total": 22_000_000, "parameters": {"F32": 22_000_000}},
            });
            for (k, v) in extra.as_object().unwrap() {
                value[k] = v.clone();
            }
            ModelInfo::from_json(&value).unwrap()
        };
        let minilm = info(
            "bert",
            "sentence-transformers/all-MiniLM-L6-v2",
            json!({"pipeline_tag": "sentence-similarity", "library_name": "sentence-transformers"}),
        );
        let verdict = check_compatibility(&minilm, SUPPORTED, None);
        assert!(verdict.is_supported(), "{verdict:?}");
        assert!(verdict.embedding);
        assert!(verdict.notes[0].contains("embed"), "{verdict:?}");
        // A plain encoder checkpoint (no sentence-transformers files) runs
        // as an embedding model with mean pooling.
        let ettin = info("modernbert", "jhu-clsp/ettin-encoder-17m", json!({}));
        let verdict = check_compatibility(&ettin, SUPPORTED, None);
        assert!(verdict.is_supported() && verdict.embedding, "{verdict:?}");
        let reranker = info(
            "bert",
            "cross-encoder/ms-marco-MiniLM-L6-v2",
            json!({"pipeline_tag": "text-ranking"}),
        );
        let verdict = check_compatibility(&reranker, SUPPORTED, None);
        assert!(verdict.is_supported(), "{verdict:?}");
        assert!(
            verdict.notes.iter().any(|n| n.contains("head")),
            "{verdict:?}"
        );
        // Unsupported encoders stay refused, as embedding models.
        let xlmr = info(
            "xlm-roberta",
            "BAAI/bge-m3",
            json!({"pipeline_tag": "feature-extraction"}),
        );
        let verdict = check_compatibility(&xlmr, SUPPORTED, None);
        assert!(verdict.embedding);
        assert_eq!(verdict.problems[0], EMBEDDING_REASON, "{verdict:?}");
        // Chat models are not embedding models.
        let chat = info("qwen3", "Qwen/Qwen3-0.6B", json!({}));
        assert!(!check_compatibility(&chat, SUPPORTED, None).embedding);
        assert!(METADATA_FILES.contains(&"1_Pooling/config.json"));
    }

    #[test]
    fn parses_repo_references() {
        let r: RepoRef = "Qwen/Qwen3-0.6B".parse().unwrap();
        assert_eq!(r.repo, "Qwen/Qwen3-0.6B");
        assert_eq!(r.revision(), "main");
        assert_eq!(r.parts(), ("Qwen", "Qwen3-0.6B"));
        let r: RepoRef = "HuggingFaceTB/SmolLM2-135M-Instruct@refs/pr/1"
            .parse()
            .unwrap();
        assert_eq!(r.revision(), "refs/pr/1");
        assert_eq!(
            r.to_string(),
            "HuggingFaceTB/SmolLM2-135M-Instruct@refs/pr/1"
        );
        for bad in [
            "noslash", "a/b/c", "../x", "a/..", "a/b@", "a/b@../x", "a b/c", "/x",
        ] {
            assert!(bad.parse::<RepoRef>().is_err(), "{bad}");
        }
        assert!(is_commit_sha("12fd25f77366fa6b3b4b768ec3050bf629380bac"));
        assert!(!is_commit_sha("main"));
    }

    #[test]
    fn builds_request_paths() {
        assert_eq!(percent_encode("qwen 3/é"), "qwen%203%2F%C3%A9");
        let path = search_path("smol lm", 50);
        assert!(path.starts_with("/api/models?search=smol%20lm&sort=downloads"));
        assert!(path.contains("limit=50"));
        assert!(path.contains("expand[]=safetensors"));
        assert!(path.contains("expand[]=gguf"));
        assert_eq!(
            model_info_path("Qwen/Qwen3-0.6B", "refs/pr/1"),
            "/api/models/Qwen/Qwen3-0.6B/revision/refs%2Fpr%2F1?blobs=true"
        );
        assert_eq!(
            resolve_path("a/b", "main", "sub dir/x.json"),
            "/a/b/resolve/main/sub%20dir/x.json"
        );
    }

    fn search_response() -> Vec<u8> {
        json!([
            {"id": "Qwen/Qwen3-0.6B", "gated": false, "downloads": 100,
             "config": {"model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"]},
             "safetensors": {"parameters": {"BF16": 751_632_384u64}, "total": 751_632_384u64}},
            {"id": "Qwen/Qwen3-14B", "gated": false, "pipeline_tag": "text-generation",
             "config": {"model_type": "qwen3"},
             "safetensors": {"parameters": {"BF16": 14_768_307_200u64}, "total": 14_768_307_200u64}},
            {"id": "meta-llama/Llama-3.2-1B", "gated": "manual",
             "config": {"model_type": "llama"},
             "safetensors": {"parameters": {"BF16": 1_235_814_400u64}}},
            {"id": "unsloth/Qwen3-0.6B-GGUF", "config": {"model_type": "qwen3"}},
            {"id": "google/gemma-3-1b-it", "gated": "auto",
             "config": {"model_type": "gemma3_text"},
             "safetensors": {"parameters": {"BF16": 999_885_952u64}}},
            {"no_id": true}
        ])
        .to_string()
        .into_bytes()
    }

    #[test]
    fn filters_search_results() {
        let models = ModelInfo::list_from_json(&search_response()).unwrap();
        assert_eq!(models.len(), 5);
        assert_eq!(models[0].parameters, Some(751_632_384));
        assert_eq!(models[0].weights_bytes(), Some(2 * 751_632_384));
        assert_eq!(models[2].gated, Gated::Manual);
        // `total` missing: summed from the dtype breakdown.
        assert_eq!(models[2].parameters, Some(1_235_814_400));

        let hits = filter_search(models.clone(), SUPPORTED, &SearchFilter::default());
        let ids: Vec<&str> = hits.iter().map(|h| h.info.id.as_str()).collect();
        assert_eq!(ids, ["Qwen/Qwen3-0.6B", "meta-llama/Llama-3.2-1B"]);
        assert!(hits[1].compatibility.is_supported());
        assert_eq!(hits[1].compatibility.notes.len(), 1);
        let q8 = hits[0].memory_q8.unwrap();
        let q4 = hits[0].memory_q4.unwrap();
        assert!(q4 < q8 && q8 < 2 * 751_632_384, "{q4} {q8}");

        let all = filter_search(
            models,
            SUPPORTED,
            &SearchFilter {
                include_unsupported: true,
                limit: 4,
                ..SearchFilter::default()
            },
        );
        assert_eq!(all.len(), 4);
        assert!(all[1].compatibility.problems[0].contains("above the 2.0B limit"));
        assert_eq!(all[3].compatibility.problems, ["no safetensors weights"]);
    }

    #[test]
    fn unknown_model_types_are_explained() {
        let models = ModelInfo::list_from_json(&search_response()).unwrap();
        let mut embedding = models[0].clone();
        embedding.pipeline_tag = Some("feature-extraction".to_owned());
        let verdict = check_compatibility(&embedding, SUPPORTED, None);
        assert_eq!(verdict.problems, [EMBEDDING_REASON], "{verdict:?}");
        let mut summarizer = models[0].clone();
        summarizer.pipeline_tag = Some("summarization".to_owned());
        let verdict = check_compatibility(&summarizer, SUPPORTED, None);
        assert!(verdict.is_supported());
        assert!(verdict.notes[0].contains("summarization"), "{verdict:?}");
        assert!(
            check_compatibility(&models[1], SUPPORTED, None)
                .notes
                .is_empty()
        );
        let gemma = check_compatibility(&models[4], SUPPORTED, None);
        assert_eq!(
            gemma.problems,
            ["model_type `gemma3_text` is not supported yet"]
        );
        let none = check_compatibility(&ModelInfo::default(), SUPPORTED, None);
        assert_eq!(none.problems.len(), 2);

        // MLX 4-bit: weights packed in U32.
        let mut mlx = models[1].clone();
        mlx.parameters_by_dtype = [("BF16".to_owned(), 200), ("U32".to_owned(), 800)].into();
        let verdict = check_compatibility(&mlx, SUPPORTED, None);
        assert!(!verdict.is_supported());
        assert!(verdict.problems[0].contains("U32"), "{verdict:?}");
        // A small integer buffer next to float weights is fine.
        let mut ids = models[1].clone();
        ids.parameters_by_dtype = [("BF16".to_owned(), 100_000), ("I64".to_owned(), 512)].into();
        assert!(check_compatibility(&ids, SUPPORTED, None).is_supported());
    }

    #[test]
    fn reads_revision_metadata() {
        let value = json!({
            "id": "HuggingFaceTB/SmolLM2-135M-Instruct",
            "sha": "12fd25f77366fa6b3b4b768ec3050bf629380bac",
            "config": {"model_type": "llama"},
            "siblings": [
                {"rfilename": "config.json", "blobId": "36293b6099200eb8aeb55ae2c01bca2ba46d80d0", "size": 861},
                {"rfilename": "model.safetensors", "blobId": "2ef7", "size": 269060552,
                 "lfs": {"sha256": "5af571cb", "size": 269060552, "pointerSize": 134}},
                {"rfilename": "tokenizer.json"}
            ]
        });
        let info = ModelInfo::from_json(&value).unwrap();
        assert_eq!(
            info.sha.as_deref(),
            Some("12fd25f77366fa6b3b4b768ec3050bf629380bac")
        );
        let files = info.files.as_ref().unwrap();
        assert_eq!(files[0].size, Some(861));
        assert_eq!(files[0].sha256, None);
        assert_eq!(files[1].sha256.as_deref(), Some("5af571cb"));
        assert_eq!(files[2].size, None);
        assert_eq!(info.has_file("tokenizer.json"), Some(true));
        // File list known: the safetensors file counts as weights.
        assert!(check_compatibility(&info, SUPPORTED, None).is_supported());
    }

    fn names(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn selects_only_needed_files() {
        let available = names(&[
            ".gitattributes",
            "README.md",
            "config.json",
            "generation_config.json",
            "model.safetensors",
            "onnx/model.safetensors",
            "onnx/model.onnx",
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.json",
        ]);
        let (metadata, weights) = needed_files(&available).unwrap();
        assert_eq!(
            metadata,
            names(&[
                "config.json",
                "generation_config.json",
                "tokenizer.json",
                "tokenizer_config.json"
            ])
        );
        assert_eq!(weights, WeightFiles::Files(names(&["model.safetensors"])));

        let sharded = names(&[
            "config.json",
            "tokenizer.json",
            "model.safetensors.index.json",
            "model-00001-of-00002.safetensors",
            "model-00002-of-00002.safetensors",
            "consolidated.safetensors",
        ]);
        assert_eq!(needed_files(&sharded).unwrap().1, WeightFiles::FromIndex);
        let index = json!({"metadata": {}, "weight_map": {
            "a": "model-00002-of-00002.safetensors",
            "b": "model-00001-of-00002.safetensors",
            "c": "model-00001-of-00002.safetensors"}})
        .to_string();
        assert_eq!(
            shards_from_index(index.as_bytes()).unwrap(),
            names(&[
                "model-00001-of-00002.safetensors",
                "model-00002-of-00002.safetensors"
            ])
        );

        let adapter = names(&[
            "README.md",
            "adapter_config.json",
            "adapter_model.safetensors",
            "tokenizer.json",
            "training_args.bin",
        ]);
        assert!(is_adapter_listing(&adapter));
        assert_eq!(
            needed_files(&adapter).unwrap(),
            (
                names(&["adapter_config.json"]),
                WeightFiles::Files(names(&["adapter_model.safetensors"]))
            )
        );
        assert!(!is_adapter_listing(&sharded));

        let odd = names(&["config.json", "tokenizer.json", "weights.safetensors"]);
        assert_eq!(
            needed_files(&odd).unwrap().1,
            WeightFiles::Files(names(&["weights.safetensors"]))
        );
        assert!(needed_files(&names(&["config.json", "tokenizer.json"])).is_err());
        assert!(needed_files(&names(&["config.json", "model.safetensors"])).is_err());
    }

    #[test]
    fn selects_a_diffusion_pipeline() {
        let available = names(&[
            "model_index.json",
            "scheduler/scheduler_config.json",
            "text_encoder/config.json",
            "text_encoder/model.safetensors",
            "tokenizer/vocab.json",
            "tokenizer/merges.txt",
            "unet/config.json",
            "unet/diffusion_pytorch_model.safetensors",
            "unet/diffusion_pytorch_model.fp16.safetensors",
            "vae/config.json",
            "vae/diffusion_pytorch_model.safetensors",
            "README.md",
        ]);
        let (metadata, weights) = needed_files(&available).unwrap();
        assert!(metadata.contains(&"model_index.json".to_owned()));
        assert!(!metadata.contains(&"README.md".to_owned()));
        assert_eq!(
            weights,
            WeightFiles::Files(names(&[
                "text_encoder/model.safetensors",
                "unet/diffusion_pytorch_model.fp16.safetensors",
                "vae/diffusion_pytorch_model.safetensors",
            ]))
        );
    }

    #[test]
    fn selects_split_decision_checkpoint() {
        let files = [
            "config.json",
            "encoder/config.json",
            "rl_agent_config.json",
            "tokenizer/tokenizer.json",
            "tokenizer/tokenizer_config.json",
            "model.safetensors",
        ]
        .map(str::to_owned);
        let (metadata, weights) = needed_files(&files).unwrap();
        assert!(metadata.contains(&"encoder/config.json".to_owned()));
        assert!(metadata.contains(&"tokenizer/tokenizer.json".to_owned()));
        assert!(matches!(weights, WeightFiles::Files(files) if files == ["model.safetensors"]));
    }

    #[test]
    fn selects_gguf_files() {
        let gguf_repo = names(&[
            "README.md",
            "SmolLM2-135M-Instruct-Q4_K_M.gguf",
            "SmolLM2-135M-Instruct-Q8_0.gguf",
            "SmolLM2-135M-Instruct-f16.gguf",
            "mmproj-f16.gguf",
        ]);
        assert_eq!(
            needed_files(&gguf_repo).unwrap(),
            (
                Vec::new(),
                WeightFiles::Files(names(&["SmolLM2-135M-Instruct-Q8_0.gguf"]))
            )
        );
        assert_eq!(
            needed_files_for(&gguf_repo, Some("SmolLM2-135M-Instruct-f16.gguf"))
                .unwrap()
                .1,
            WeightFiles::Files(names(&["SmolLM2-135M-Instruct-f16.gguf"]))
        );
        assert!(needed_files_for(&gguf_repo, Some("missing.gguf")).is_err());
        // A repository with both: safetensors unless a GGUF file is named,
        // with the tokenizer files it has.
        let both = names(&[
            "config.json",
            "tokenizer.json",
            "model.safetensors",
            "m.q8_0.gguf",
        ]);
        assert_eq!(
            needed_files(&both).unwrap().1,
            WeightFiles::Files(names(&["model.safetensors"]))
        );
        assert_eq!(
            needed_files_for(&both, Some("m.q8_0.gguf")).unwrap(),
            (
                names(&["config.json", "tokenizer.json"]),
                WeightFiles::Files(names(&["m.q8_0.gguf"]))
            )
        );
        assert_eq!(
            pick_gguf(&names(&["b.gguf", "a.gguf"])).as_deref(),
            Some("a.gguf")
        );
        assert_eq!(pick_gguf(&names(&["model-00001-of-00002.gguf"])), None);
    }

    #[test]
    fn gguf_repositories_are_supported() {
        let info = ModelInfo::from_json(&json!({
            "id": "bartowski/SmolLM2-135M-Instruct-GGUF",
            "gguf": {"total": 134_515_008u64, "architecture": "llama", "context_length": 8192},
            "siblings": [{"rfilename": "SmolLM2-135M-Instruct-Q8_0.gguf"}, {"rfilename": "README.md"}]
        }))
        .unwrap();
        assert_eq!(info.parameters, Some(134_515_008));
        assert_eq!(info.gguf_model_type(), Some("llama"));
        let verdict = check_compatibility(&info, SUPPORTED, None);
        assert!(verdict.is_supported(), "{verdict:?}");
        assert_eq!(verdict.notes, ["GGUF (llama)"]);
        // Too large, or an architecture webslm does not run.
        assert!(!check_compatibility(&info, SUPPORTED, Some(1000)).is_supported());
        let mut gemma = info.clone();
        gemma.gguf.as_mut().unwrap().architecture = Some("gemma3".to_owned());
        assert!(!check_compatibility(&gemma, SUPPORTED, None).is_supported());
        // Families registered by name (`poucet`) are passed in as is.
        let mut custom = info;
        custom.gguf.as_mut().unwrap().architecture = Some("poucet".to_owned());
        assert!(
            check_compatibility(
                &custom,
                Architectures {
                    generative: &["poucet"],
                    encoders: &[],
                    speech: &[]
                },
                None
            )
            .is_supported()
        );

        // webslm's own Q8_0 checkpoints: I8 values are fine when tagged.
        let q8 = ModelInfo::from_json(&json!({
            "id": "someone/SmolLM2-135M-Instruct-q8",
            "config": {"model_type": "llama"},
            "tags": ["webslm", "q8_0"],
            "safetensors": {"parameters": {"I8": 1_000_000u64, "F16": 31_250u64, "F32": 1000u64}}
        }))
        .unwrap();
        assert!(check_compatibility(&q8, SUPPORTED, None).is_supported());
        let mut untagged = q8;
        untagged.tags.clear();
        assert!(!check_compatibility(&untagged, SUPPORTED, None).is_supported());
    }

    #[test]
    fn parses_and_formats_counts() {
        assert_eq!(parse_count("2B").unwrap(), 2_000_000_000);
        assert_eq!(parse_count("1.5b").unwrap(), 1_500_000_000);
        assert_eq!(parse_count("360M").unwrap(), 360_000_000);
        assert_eq!(parse_count("1000").unwrap(), 1000);
        assert_eq!(parse_count("7e9").unwrap(), 7_000_000_000);
        assert!(parse_count("lots").is_err());
        assert!(parse_count("-1B").is_err());
        assert_eq!(format_count(134_515_008), "134.5M");
        assert_eq!(format_count(1_700_000_000), "1.7B");
        assert_eq!(format_bytes(269_060_552), "256.6 MiB");
        assert_eq!(format_bytes(512), "512 B");
    }

    #[test]
    fn memory_estimates_follow_the_format() {
        let n = 1_000_000_000;
        assert!(estimate_memory(n, WeightFormat::Q4_0) < estimate_memory(n, WeightFormat::Q8_0));
        assert!(estimate_memory(n, WeightFormat::Q8_0) < estimate_memory(n, WeightFormat::BF16));
        assert!(estimate_memory(n, WeightFormat::BF16) < estimate_memory(n, WeightFormat::F32));
        // 1B parameters in Q8_0: 1.0625 GB of weights plus overheads.
        let q8 = estimate_memory(n, WeightFormat::Q8_0);
        assert_eq!(q8, 1_062_500_000 + 106_250_000 + (64 << 20));
    }

    #[test]
    fn shard_names_stay_inside_the_snapshot() {
        let index = |file: &str| {
            serde_json::to_vec(&serde_json::json!({"weight_map": {"a": file}})).unwrap()
        };
        for name in [
            "../../../../evil.safetensors",
            "/etc/evil.safetensors",
            "a/../../evil.safetensors",
            "..\\evil.safetensors",
            "C:\\evil.safetensors",
            "C:evil.safetensors",
            "./a.safetensors",
            "a//b.safetensors",
            "",
        ] {
            assert!(
                matches!(
                    shards_from_index(&index(name)),
                    Err(Error::InvalidFile { .. })
                ),
                "{name}"
            );
        }
        for name in ["model-00001-of-00002.safetensors", "sub/a..b.safetensors"] {
            assert_eq!(shards_from_index(&index(name)).unwrap(), [name]);
        }
    }
}
