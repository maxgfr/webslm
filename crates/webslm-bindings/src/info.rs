//! What the bindings report about a loaded model (`info()`), as plain
//! serializable structs with camelCase keys.

use serde::Serialize;
use webslm_models::{AdapterReport, LanguageModel};
use webslm_ops::{Activations, Backend};

/// Summary returned by `info()`.
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelInfo {
    pub model_type: String,
    pub architecture: String,
    pub backend: &'static str,
    /// CPU kernel set, e.g. `"relaxed-simd"`, or `"webgpu"`.
    pub kernels: &'static str,
    /// Whether the deterministic kernels run.
    pub deterministic: bool,
    /// Precision of the activations against quantized weights: `"quantized"`
    /// or `"f32"` (WebGPU always multiplies f32 activations).
    pub activations: &'static str,
    /// Threads the kernels split work across.
    pub threads: usize,
    pub weight_format: &'static str,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub vocab_size: usize,
    pub context_length: usize,
    pub ties_embeddings: bool,
    pub has_recurrent_state: bool,
    pub has_chat_template: bool,
    pub stop_tokens: Vec<u32>,
    pub tokenizer: TokenizerInfo,
    pub generation_config: GenerationConfigInfo,
    pub files: Vec<FileInfo>,
    /// Why the requested device was not used, when it was not.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub device_note: Option<String>,
    /// The GPU adapter (vendor, architecture, name), on WebGPU.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub adapter: Option<String>,
    /// The LoRA adapter applied to the model.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lora: Option<LoraInfo>,
    /// What the load did with the converted-weight cache.
    pub weight_cache: WeightCacheOutcome,
    /// What a vision-language model takes besides text.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vision: Option<VisionInfo>,
}

/// The image and video side of a vision-language model, in
/// `info().vision`.
#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct VisionInfo {
    /// Whether it takes images (always, for a vision-language model).
    pub images: bool,
    /// Whether it takes videos.
    pub videos: bool,
}

/// A LoRA adapter applied to a model.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LoraInfo {
    /// Modules whose weights changed, e.g. `model.layers.0.self_attn.q_proj`.
    pub modules: Vec<String>,
    pub scale: f32,
    /// Largest rank over the modules.
    pub rank: usize,
    /// `base_model_name_or_path` from `adapter_config.json`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub base_model: Option<String>,
    /// `"unmerged"` or `"merged"`.
    pub mode: &'static str,
}

impl From<AdapterReport> for LoraInfo {
    fn from(report: AdapterReport) -> Self {
        Self {
            modules: report.modules,
            scale: report.scale,
            rank: report.rank,
            base_model: report.base_model,
            mode: report.mode.as_str(),
        }
    }
}

/// Sampling defaults of `generation_config.json` (fields it does not set are
/// left out).
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct GenerationConfigInfo {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub do_sample: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_k: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_p: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub repetition_penalty: Option<f64>,
}

/// Tokenizer part of [`ModelInfo`].
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TokenizerInfo {
    pub vocab_size: usize,
    pub stop_token_strings: Vec<String>,
}

/// One file read while loading.
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct FileInfo {
    pub file: String,
    /// Hex SHA-256 when the file was read whole.
    pub sha256: Option<String>,
    pub bytes_read: u64,
    pub reads: u64,
}

/// What a load did with the converted-weight cache, in `info().weightCache`.
#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct WeightCacheOutcome {
    /// `"hit"`: the weights came from the stored file (`misses` of them
    /// were converted again: the file is stale and should be removed);
    /// `"written"`: they were converted and the new file is complete;
    /// `"failed"`: writing failed (the partial file should be removed);
    /// `"unused"`: nothing was read or written (formats that are not
    /// block-quantized are not cached).
    pub status: &'static str,
    /// Weights read or written.
    pub weights: usize,
    /// Bytes read from the file, or its size once written.
    pub bytes: u64,
    pub misses: usize,
}

impl Default for WeightCacheOutcome {
    fn default() -> Self {
        Self {
            status: "unused",
            weights: 0,
            bytes: 0,
            misses: 0,
        }
    }
}

impl ModelInfo {
    /// The summary of `model`; `(kernels, deterministic, threads)` describe
    /// how its backend runs.
    pub fn new<B: Backend>(
        model: &LanguageModel<B>,
        (kernels, deterministic, threads): (&'static str, bool, usize),
    ) -> Self {
        let net = &model.model;
        Self {
            model_type: model.config.model_type.clone(),
            architecture: format!("{:?}", net.architecture()).to_lowercase(),
            backend: net.backend().name(),
            kernels,
            deterministic,
            activations: Activations::Quantized.as_str(),
            threads,
            weight_format: net.weight_format().as_str(),
            hidden_size: net.hidden_size(),
            num_layers: net.layers().len(),
            vocab_size: net.vocab_size(),
            context_length: net.context_length(),
            ties_embeddings: net.ties_embeddings(),
            has_recurrent_state: net.has_recurrent_state(),
            has_chat_template: model.chat_template.is_some(),
            stop_tokens: model.stop_tokens.clone(),
            tokenizer: TokenizerInfo {
                vocab_size: model.tokenizer.vocab_size(),
                stop_token_strings: model
                    .stop_tokens
                    .iter()
                    .filter_map(|&id| model.tokenizer.id_to_token(id))
                    .collect(),
            },
            generation_config: GenerationConfigInfo {
                do_sample: model.generation_config.do_sample,
                temperature: model.generation_config.temperature,
                top_k: model.generation_config.top_k,
                top_p: model.generation_config.top_p,
                min_p: model.generation_config.min_p,
                repetition_penalty: model.generation_config.repetition_penalty,
            },
            files: model
                .files
                .iter()
                .map(|f| FileInfo {
                    file: f.file.clone(),
                    sha256: f.sha256.clone(),
                    bytes_read: f.bytes_read,
                    reads: f.reads,
                })
                .collect(),
            device_note: None,
            weight_cache: WeightCacheOutcome::default(),
            adapter: None,
            lora: None,
            vision: model.vision.as_ref().map(|v| VisionInfo {
                images: true,
                videos: v.supports_video(),
            }),
        }
    }
}
