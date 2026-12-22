//! What the bindings report about a loaded model (`info()`), as plain
//! serializable structs with camelCase keys.

use serde::Serialize;
use webslm_core::size::product;
use webslm_models::{
    AdapterReport, EncoderModel, KvDtype, LanguageModel, MemoryReport, SpeechModel,
};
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
    /// Memory of the model: weights, KV cache and scratch, against the
    /// device's limits.
    pub memory: MemoryInfo,
    /// The embeddings of an encoder (absent for a language model).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub embedding: Option<EmbeddingInfo>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decision: Option<webslm_models::decision::DecisionInfo>,
    /// What a speech recognition model reads (absent for other models).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub speech: Option<SpeechInfo>,
}

/// The memory of a loaded model, in bytes (estimated before loading, see
/// `webslm_models::MemoryReport`).
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct MemoryInfo {
    /// Weights in their stored formats.
    pub weights: u64,
    /// KV caches and recurrent states of one session at `contextLength`
    /// positions.
    pub kv_cache: u64,
    /// What one more position adds to the KV cache (0 once KV eviction
    /// caps it).
    pub kv_per_token: u64,
    /// How full-attention layers store their KV caches: `"f32"`, `"int8"`
    /// or `"int4"`.
    pub kv_cache_type: &'static str,
    /// Positions an int8 or int4 KV cache keeps in f32.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kv_residual: Option<usize>,
    /// Most positions a full-attention layer keeps (KV eviction).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kv_budget: Option<usize>,
    /// Activations of a prefill batch.
    pub scratch: u64,
    /// Weights, KV cache and scratch together.
    pub total: u64,
    /// Positions `kvCache` is sized for.
    pub context_length: usize,
    /// Bytes the device holds with good performance, when known.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub device_budget: Option<u64>,
    /// Largest single buffer the device allocates, when limited.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_buffer: Option<u64>,
}

impl MemoryInfo {
    pub fn new(report: &MemoryReport) -> Self {
        let e = &report.estimate;
        let quantized = report.kv_cache.dtype.is_quantized();
        Self {
            weights: e.weights,
            kv_cache: e.kv_cache,
            kv_per_token: e.kv_per_token,
            kv_cache_type: report.kv_cache.dtype.as_str(),
            kv_residual: quantized.then(|| report.kv_cache.residual_positions()),
            kv_budget: report.kv_budget,
            scratch: e.activations,
            total: e.total(),
            context_length: e.context_length,
            device_budget: report.limits.budget,
            max_buffer: report.limits.max_buffer,
        }
    }

    /// The memory of an encoder: its weights and the activations of one
    /// text at `max_length` tokens; no KV cache.
    pub fn encoder<B: Backend>(model: &EncoderModel<B>) -> Self {
        let linears = model.linears();
        let matrix_values: u64 = linears
            .iter()
            .map(|l| product(&[l.out_features(), l.in_features()]))
            .sum();
        let weights = linears
            .iter()
            .map(|l| {
                webslm_models::memory::matrix_bytes(
                    l.out_features() as u64,
                    l.in_features() as u64,
                    l.format(),
                )
            })
            .sum::<u64>()
            + model.num_parameters().saturating_sub(matrix_values) * 4;
        let context_length = model.max_length().unwrap_or(0);
        let scratch = product(&[context_length, model.hidden_size(), 4 * 8]);
        Self {
            weights,
            kv_cache: 0,
            kv_per_token: 0,
            kv_cache_type: KvDtype::F32.as_str(),
            kv_residual: None,
            kv_budget: None,
            scratch,
            total: weights.saturating_add(scratch),
            context_length,
            device_budget: None,
            max_buffer: None,
        }
    }
}

impl MemoryInfo {
    /// The memory of a speech model: its weights, the decoder's KV caches
    /// (self-attention over its positions, cross-attention keys and values
    /// over the 1500 encoder states) and the encoder's activations over one
    /// 30 s window.
    pub fn speech<B: Backend>(model: &SpeechModel<B>) -> Self {
        let linears = model.linears();
        let matrix_values: u64 = linears
            .iter()
            .map(|l| product(&[l.out_features(), l.in_features()]))
            .sum();
        let weights = linears
            .iter()
            .map(|l| {
                webslm_models::memory::matrix_bytes(
                    l.out_features() as u64,
                    l.in_features() as u64,
                    l.format(),
                )
            })
            .sum::<u64>()
            + model.num_parameters().saturating_sub(matrix_values) * 4;
        let hidden = model.hidden_size() as u64;
        let decoder = model.decoder();
        let layers = decoder.num_layers() as u64;
        let positions = decoder.max_positions() as u64;
        let states = model.encoder().max_positions() as u64;
        // Keys and values in f32, per layer.
        let kv_per_token = layers * 2 * hidden * 4;
        let kv_cache = kv_per_token * (positions + states);
        // The widest encoder activations: the MLP's 4x expansion and the
        // attention scores of every head, a few times over.
        let scratch = states * hidden * 4 * 8 + 2 * states * hidden * 4;
        Self {
            weights,
            kv_cache,
            kv_per_token,
            kv_cache_type: KvDtype::F32.as_str(),
            kv_residual: None,
            kv_budget: None,
            scratch,
            total: weights + kv_cache + scratch,
            context_length: positions as usize,
            device_budget: None,
            max_buffer: None,
        }
    }
}

/// What `transcribe` reads, in `info().speech`.
#[derive(Debug, Clone, Serialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct SpeechInfo {
    /// Sample rate the model reads (16000); other rates are resampled.
    pub sample_rate: u32,
    /// Mel bins of the features (80, or 128 for large-v3 checkpoints).
    pub mel_bins: usize,
    /// Seconds of audio per window (30): longer audio is transcribed one
    /// window after the other.
    pub window_seconds: f64,
    /// Whether the model knows several languages and translates.
    pub multilingual: bool,
    /// Codes of the languages it has tokens for (empty for English-only
    /// models).
    pub languages: Vec<String>,
}

/// What `embed` returns by default, in `info().embedding`.
#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct EmbeddingInfo {
    /// Length of an embedding.
    pub dimensions: usize,
    /// Pooling modes, concatenated in this order (`"mean"`, `"cls"`...).
    pub pooling: Vec<String>,
    /// Whether vectors are L2-normalized.
    pub normalize: bool,
    /// Largest number of tokens read from a text (longer texts are cut).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_length: Option<usize>,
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
    /// were damaged and converted again: the file should be removed);
    /// `"written"`: they were converted and the new file is complete;
    /// `"failed"`: writing failed (the partial file should be removed);
    /// `"unused"`: nothing was read or written (formats that are not
    /// block-quantized are not cached).
    pub status: &'static str,
    /// Weights read or written.
    pub weights: usize,
    /// Bytes read from the file, or its size once written.
    pub bytes: u64,
    /// `"hit"`: weights the file holds but that could not be read (damaged),
    /// converted again. Weights the file does not hold (a multi-token
    /// prediction head loaded after a plain load) are converted without
    /// counting here, and leave the file in use.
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
            memory: MemoryInfo::new(&net.memory_report()),
            embedding: None,
            decision: Some(webslm_models::decision::DecisionInfo::lm_scoring(
                &model.config,
            )),
            speech: None,
        }
    }

    /// The summary of an encoder: no chat template, sampling defaults or
    /// stop tokens; `contextLength` is the largest number of tokens read
    /// from a text.
    pub fn encoder<B: Backend>(
        model: &EncoderModel<B>,
        (kernels, deterministic, threads): (&'static str, bool, usize),
    ) -> Self {
        let vocab_size = model.tokenizer().vocab_size();
        Self {
            model_type: model.config.model_type.clone(),
            architecture: model.architecture().model_type().to_owned(),
            backend: model.backend().name(),
            kernels,
            deterministic,
            activations: Activations::Quantized.as_str(),
            threads,
            weight_format: model.weight_format().as_str(),
            hidden_size: model.hidden_size(),
            num_layers: model.num_layers(),
            vocab_size,
            context_length: model.max_length().unwrap_or(0),
            ties_embeddings: false,
            has_recurrent_state: false,
            has_chat_template: false,
            stop_tokens: Vec::new(),
            tokenizer: TokenizerInfo {
                vocab_size,
                stop_token_strings: Vec::new(),
            },
            generation_config: GenerationConfigInfo {
                do_sample: None,
                temperature: None,
                top_k: None,
                top_p: None,
                min_p: None,
                repetition_penalty: None,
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
            vision: None,
            memory: MemoryInfo::encoder(model),
            embedding: Some(EmbeddingInfo {
                dimensions: model.dimensions(),
                pooling: model
                    .sentence
                    .pooling
                    .iter()
                    .map(|p| p.as_str().to_owned())
                    .collect(),
                normalize: model.normalizes(),
                max_length: model.max_length(),
            }),
            decision: model.decision_info().cloned(),
            speech: None,
        }
    }

    /// The summary of a speech recognition model: no chat template or
    /// sampling defaults; `contextLength` is the decoder's positions per
    /// window.
    pub fn speech<B: Backend>(
        model: &SpeechModel<B>,
        (kernels, deterministic, threads): (&'static str, bool, usize),
    ) -> Self {
        let vocab_size = model.decoder().vocab_size();
        let mel = model.mel().config();
        Self {
            model_type: model.config.model_type.clone(),
            architecture: model.config.model_type.clone(),
            backend: model.backend().name(),
            kernels,
            deterministic,
            activations: Activations::Quantized.as_str(),
            threads,
            weight_format: model.weight_format().as_str(),
            hidden_size: model.hidden_size(),
            num_layers: model.encoder().num_layers() + model.decoder().num_layers(),
            vocab_size,
            context_length: model.decoder().max_positions(),
            ties_embeddings: true,
            has_recurrent_state: false,
            has_chat_template: false,
            stop_tokens: Vec::new(),
            tokenizer: TokenizerInfo {
                vocab_size: model.tokenizer().vocab_size(),
                stop_token_strings: Vec::new(),
            },
            generation_config: GenerationConfigInfo {
                do_sample: None,
                temperature: None,
                top_k: None,
                top_p: None,
                min_p: None,
                repetition_penalty: None,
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
            vision: None,
            memory: MemoryInfo::speech(model),
            embedding: None,
            decision: None,
            speech: Some(SpeechInfo {
                sample_rate: mel.sample_rate,
                mel_bins: mel.n_mels,
                window_seconds: mel.n_samples as f64 / f64::from(mel.sample_rate),
                multilingual: model.is_multilingual(),
                languages: model.languages().iter().map(|l| (*l).to_owned()).collect(),
            }),
        }
    }
}
