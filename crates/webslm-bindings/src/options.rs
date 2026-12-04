//! Options passed from JavaScript, as JSON documents with camelCase keys.
//!
//! Parsing lives here, away from `wasm-bindgen` and Node-API types, so both
//! bindings share it and it is unit-tested natively.

use serde::Deserialize;
use serde_json::{Map, Value};
use std::sync::Arc;

use webslm_core::{ChatMessage, GenerationConfig, JsonGrammar, SamplingParams, WeightFormat};
use webslm_models::{
    Activations, AdapterMode, ContextShift, EmbedOptions, ForwardOptions, GenerateOptions,
    KvCacheOptions, KvDtype, KvEviction, LoadOptions, Logits, LoopDetection, Pooling, Speculative,
    ThinkingBudget,
};

use crate::error::BindingError;

/// Options of `WasmModel.load` and `NativeModel.load`.
#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct LoadOptionsJs {
    /// `"q8"` (default), `"q4"`, `"q4_0"`, `"f32"`, `"f16"` or `"bf16"`.
    pub format: Option<String>,
    /// `format` is the package's default, not the caller's choice: an
    /// encoder then loads in f32 (see [`Self::to_encoder_load_options`]).
    #[serde(default)]
    pub default_format: bool,
    /// Largest number of positions a session holds.
    pub context_length: Option<usize>,
    /// Kernels whose results are bit-identical natively and in every wasm
    /// build (see `webslm_cpu`).
    #[serde(default)]
    pub deterministic: bool,
    /// Precision of the activations against quantized weights:
    /// `"quantized"` (default) or `"f32"` (see `webslm_models::Activations`).
    pub activations: Option<String>,
    /// `"cpu"` (default), `"webgpu"` (or `"gpu"`) or `"auto"`.
    pub device: Option<String>,
    /// Scale of the LoRA adapter passed to `WasmModel.load` (default 1).
    pub adapter_scale: Option<f32>,
    /// How LoRA adapters run on the model, at load and later: `"unmerged"`
    /// (default) or `"merged"` (see `webslm_models::AdapterMode`).
    pub adapter_mode: Option<String>,
    /// The GGUF file of the source to load (by default, a source listing
    /// GGUF files and no safetensors runs its preferred one).
    pub gguf_file: Option<String>,
    /// `false` loads a vision-language checkpoint without its vision
    /// encoder, as a text-only model (default `true`).
    pub vision: Option<bool>,
    /// KV cache storage of full-attention layers: `"f32"` (default),
    /// `"int8"` or `"int4"` (see `webslm_models::KvDtype`).
    pub kv_cache: Option<String>,
    /// Most recent positions an int8 or int4 KV cache keeps in f32
    /// (default 128).
    pub kv_residual: Option<usize>,
    /// Most positions a full-attention layer keeps before it evicts some
    /// (see `webslm_models::KvEviction`); off when unset.
    pub kv_budget: Option<usize>,
    /// Load the multi-token prediction head of checkpoints that have one
    /// (Qwen3.5), for `speculative: "mtp"` (see `webslm_models::mtp`).
    #[serde(default)]
    pub mtp: bool,
}

/// Where a model runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Device {
    Cpu,
    /// The GPU: WebGPU in browsers, Metal, Vulkan or DX12 natively (through
    /// `wgpu`, which implements WebGPU).
    WebGpu,
    /// WebGPU for models above a size threshold when an adapter exists.
    Auto,
}

impl LoadOptionsJs {
    pub fn parse(json: &str) -> Result<Self, BindingError> {
        parse_json(json, "load options")
    }

    /// The requested device.
    pub fn device(&self) -> Result<Device, BindingError> {
        parse_device(self.device.as_deref())
    }

    /// The adapter scale (1 when unset); must be finite.
    pub fn adapter_scale(&self) -> Result<f32, BindingError> {
        adapter_scale(self.adapter_scale)
    }

    pub fn to_load_options(&self) -> Result<LoadOptions, BindingError> {
        let weight_format = match &self.format {
            Some(format) => format
                .parse::<WeightFormat>()
                .map_err(|e| BindingError::invalid_argument(e.to_string()))?,
            None => WeightFormat::Q8_0,
        };
        if self.context_length == Some(0) {
            return Err(BindingError::invalid_argument(
                "contextLength must be positive",
            ));
        }
        let activations = match &self.activations {
            Some(activations) => activations
                .parse::<Activations>()
                .map_err(BindingError::invalid_argument)?,
            None => Activations::Quantized,
        };
        let adapter_mode = match &self.adapter_mode {
            Some(mode) => mode
                .parse::<AdapterMode>()
                .map_err(BindingError::invalid_argument)?,
            None => AdapterMode::default(),
        };
        let mut kv_cache = KvCacheOptions::default();
        if let Some(dtype) = &self.kv_cache {
            kv_cache.dtype = dtype
                .parse::<KvDtype>()
                .map_err(BindingError::invalid_argument)?;
        }
        if let Some(residual) = self.kv_residual {
            kv_cache.residual = residual;
        }
        let kv_eviction = self.kv_budget.map(KvEviction::new);
        if let Some(policy) = &kv_eviction {
            policy
                .validate()
                .map_err(|e| BindingError::invalid_argument(format!("kvBudget: {e}")))?;
        }
        Ok(LoadOptions {
            weight_format,
            context_length: self.context_length,
            deterministic: self.deterministic,
            activations,
            adapter_mode,
            vision: self.vision.unwrap_or(true),
            kv_cache,
            kv_eviction,
            mtp: self.mtp,
            ..LoadOptions::default()
        })
    }
}

impl LoadOptionsJs {
    /// The load options of an encoder: as [`Self::to_load_options`], but
    /// in f32 unless the caller chose `format` (encoders are small, and
    /// embeddings are compared across texts).
    pub fn to_encoder_load_options(&self) -> Result<LoadOptions, BindingError> {
        let mut options = self.to_load_options()?;
        if self.format.is_none() || self.default_format {
            options.weight_format = WeightFormat::F32;
        }
        Ok(options)
    }
}

/// Options of `embed`.
#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct EmbedOptionsJs {
    /// `"cls"`, `"mean"`, `"max"`, `"mean_sqrt_len_tokens"`,
    /// `"weightedmean"` or `"lasttoken"` (default: the model's).
    pub pooling: Option<String>,
    /// L2-normalize the vectors (default: the model's).
    pub normalize: Option<bool>,
}

impl EmbedOptionsJs {
    pub fn parse(json: &str) -> Result<Self, BindingError> {
        parse_json(json, "embed options")
    }

    pub fn to_embed_options(&self) -> Result<EmbedOptions, BindingError> {
        let pooling = match &self.pooling {
            Some(p) => Some(
                p.parse::<Pooling>()
                    .map_err(BindingError::invalid_argument)?,
            ),
            None => None,
        };
        Ok(EmbedOptions {
            pooling,
            normalize: self.normalize,
        })
    }
}

/// The texts of an `embed` call: a JSON array of strings.
pub fn parse_texts(json: &str) -> Result<Vec<String>, BindingError> {
    parse_json(json, "texts")
}

/// Options of `WasmModel.applyAdapter`.
#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct AdapterOptionsJs {
    /// Multiplies the adapter's delta (default 1).
    pub scale: Option<f32>,
}

impl AdapterOptionsJs {
    pub fn parse(json: &str) -> Result<Self, BindingError> {
        parse_json(json, "adapter options")
    }

    /// The scale (1 when unset); must be finite.
    pub fn scale(&self) -> Result<f32, BindingError> {
        adapter_scale(self.scale)
    }
}

fn adapter_scale(scale: Option<f32>) -> Result<f32, BindingError> {
    match scale {
        None => Ok(1.0),
        Some(s) if s.is_finite() => Ok(s),
        Some(s) => Err(BindingError::invalid_argument(format!(
            "adapter scale must be a finite number, got {s}"
        ))),
    }
}

/// Options of a generation (`chat` and `generate`).
#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct GenerateOptionsJs {
    pub max_tokens: Option<usize>,
    pub temperature: Option<f32>,
    pub top_k: Option<usize>,
    pub top_p: Option<f32>,
    pub min_p: Option<f32>,
    pub repetition_penalty: Option<f32>,
    pub seed: Option<u64>,
    #[serde(default)]
    pub stop: Vec<String>,
    #[serde(default)]
    pub template_kwargs: Map<String, Value>,
    #[serde(default)]
    pub ignore_stop_tokens: bool,
    /// Raw completions only: let the tokenizer add its special tokens
    /// (BOS...). Defaults to `true`.
    pub add_special_tokens: Option<bool>,
    pub presence_penalty: Option<f32>,
    pub frequency_penalty: Option<f32>,
    /// Token ids that end the generation, besides the checkpoint's.
    #[serde(default)]
    pub stop_token_ids: Vec<u32>,
    /// Per-token log-probabilities, with this many alternatives (`0`: the
    /// chosen token only).
    pub logprobs: Option<usize>,
    /// Answer with a JSON object.
    #[serde(default)]
    pub json: bool,
    /// Answer with JSON following this JSON schema (supported subset).
    pub schema: Option<Value>,
    /// Most tokens of a reasoning block (`<think>`) before it is closed.
    pub thinking_budget: Option<usize>,
    /// Stop when the output repeats itself.
    #[serde(default)]
    pub loop_detection: bool,
    /// `true`, or `{ keep: n }`: when the context is full, drop the oldest
    /// tokens (keeping the first `keep`, by default the system prompt).
    pub context_shift: Option<Value>,
    /// How the images and videos of a `chat` call are preprocessed.
    #[serde(default)]
    pub media: crate::media::MediaOptionsJs,
    /// Speculative decoding: `"off"` (the default), `"auto"`, a number of
    /// drafted tokens per pass, `"mtp"` or `"mtp:k"` (drafts of the
    /// multi-token prediction head, loaded with the `mtp` load option), or
    /// a boolean (`true` is `"auto"`).
    pub speculative: Option<Value>,
}

/// Most alternatives per token `logprobs` may ask for.
pub const MAX_TOP_LOGPROBS: usize = 20;

/// Default number of new tokens.
pub const DEFAULT_MAX_TOKENS: usize = 512;

impl GenerateOptionsJs {
    pub fn parse(json: &str) -> Result<Self, BindingError> {
        parse_json(json, "generation options")
    }

    /// Sampling settings: greedy, or the checkpoint's sampling defaults
    /// (`generation_config.json` with `do_sample: true`), overridden by
    /// whatever the caller set.
    pub fn sampling(&self, defaults: &GenerationConfig) -> Result<SamplingParams, BindingError> {
        let mut params = SamplingParams::greedy();
        if defaults.do_sample == Some(true) {
            params.temperature = defaults.temperature.map_or(1.0, |t| t as f32);
            params.top_k = defaults.top_k.unwrap_or(0);
            params.top_p = defaults.top_p.map_or(1.0, |p| p as f32);
            params.min_p = defaults.min_p.map_or(0.0, |p| p as f32);
        }
        if let Some(r) = defaults.repetition_penalty {
            params.repetition_penalty = r as f32;
        }
        if let Some(t) = self.temperature {
            params.temperature = t;
        }
        if let Some(k) = self.top_k {
            params.top_k = k;
        }
        if let Some(p) = self.top_p {
            params.top_p = p;
        }
        if let Some(p) = self.min_p {
            params.min_p = p;
        }
        if let Some(r) = self.repetition_penalty {
            params.repetition_penalty = r;
        }
        if let Some(p) = self.presence_penalty {
            params.presence_penalty = p;
        }
        if let Some(p) = self.frequency_penalty {
            params.frequency_penalty = p;
        }
        if !params.presence_penalty.is_finite() || !params.frequency_penalty.is_finite() {
            return Err(BindingError::invalid_argument(
                "presencePenalty and frequencyPenalty must be finite",
            ));
        }
        params.seed = self.seed;
        let finite = [
            params.temperature,
            params.top_p,
            params.min_p,
            params.repetition_penalty,
        ]
        .iter()
        .all(|v| v.is_finite());
        if !finite || params.temperature < 0.0 {
            return Err(BindingError::invalid_argument(
                "temperature must be >= 0 and sampling settings finite",
            ));
        }
        if !(0.0..=1.0).contains(&params.top_p) || !(0.0..=1.0).contains(&params.min_p) {
            return Err(BindingError::invalid_argument(
                "topP and minP must be between 0 and 1",
            ));
        }
        if params.repetition_penalty <= 0.0 {
            return Err(BindingError::invalid_argument(
                "repetitionPenalty must be positive",
            ));
        }
        Ok(params)
    }

    pub fn to_generate_options(
        &self,
        defaults: &GenerationConfig,
    ) -> Result<GenerateOptions, BindingError> {
        if self.logprobs.is_some_and(|n| n > MAX_TOP_LOGPROBS) {
            return Err(BindingError::invalid_argument(format!(
                "logprobs asks for at most {MAX_TOP_LOGPROBS} alternatives"
            )));
        }
        let json = match (&self.schema, self.json) {
            (Some(schema), _) => {
                Some(Arc::new(JsonGrammar::from_schema(schema).map_err(|e| {
                    BindingError::invalid_argument(e.to_string())
                })?))
            }
            (None, true) => Some(Arc::new(JsonGrammar::any_object())),
            (None, false) => None,
        };
        let context_shift = match &self.context_shift {
            None | Some(Value::Null) | Some(Value::Bool(false)) => None,
            Some(Value::Bool(true)) => Some(ContextShift::default()),
            Some(Value::Object(o)) => match o.get("keep") {
                None | Some(Value::Null) => Some(ContextShift::default()),
                Some(keep) => Some(ContextShift {
                    keep: Some(keep.as_u64().ok_or_else(|| {
                        BindingError::invalid_argument("contextShift.keep must be a count")
                    })? as usize),
                }),
            },
            Some(other) => {
                return Err(BindingError::invalid_argument(format!(
                    "contextShift must be a boolean or {{ keep }}, got {other}"
                )));
            }
        };
        Ok(GenerateOptions {
            max_new_tokens: self.max_tokens.unwrap_or(DEFAULT_MAX_TOKENS),
            sampling: self.sampling(defaults)?,
            stop: self.stop.clone(),
            stop_tokens: self.stop_token_ids.clone(),
            template_kwargs: self.template_kwargs.clone(),
            ignore_stop_tokens: self.ignore_stop_tokens,
            logprobs: self.logprobs,
            json,
            thinking_budget: self.thinking_budget.map(ThinkingBudget::new),
            loop_detection: self.loop_detection.then(LoopDetection::default),
            context_shift,
            speculative: speculative(self.speculative.as_ref())?,
        })
    }
}

/// The `speculative` option: a mode name, a draft length or a boolean.
pub fn speculative(value: Option<&Value>) -> Result<Speculative, BindingError> {
    value.map_or(Ok(Speculative::Off), |v| {
        Speculative::from_json(v).map_err(BindingError::invalid_argument)
    })
}

/// Options of `score` and `step`.
#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ForwardOptionsJs {
    /// `score`: `"all"`, `"last"` or `"none"`; `step`: `true` or `false`.
    pub logits: Option<Value>,
    #[serde(default)]
    pub hidden_states: Vec<usize>,
}

impl ForwardOptionsJs {
    pub fn parse(json: &str) -> Result<Self, BindingError> {
        parse_json(json, "forward options")
    }

    /// `default` applies when `logits` is absent.
    pub fn to_forward_options(
        &self,
        default: Logits,
        num_layers: usize,
    ) -> Result<ForwardOptions, BindingError> {
        let logits = match &self.logits {
            None | Some(Value::Null) => default,
            Some(Value::Bool(true)) => Logits::Last,
            Some(Value::Bool(false)) => Logits::None,
            Some(Value::String(s)) => match s.as_str() {
                "all" => Logits::All,
                "last" => Logits::Last,
                "none" => Logits::None,
                other => {
                    return Err(BindingError::invalid_argument(format!(
                        "logits must be \"all\", \"last\" or \"none\", got \"{other}\""
                    )));
                }
            },
            Some(other) => {
                return Err(BindingError::invalid_argument(format!(
                    "logits must be a string or a boolean, got {other}"
                )));
            }
        };
        if let Some(bad) = self.hidden_states.iter().find(|&&i| i > num_layers) {
            return Err(BindingError::invalid_argument(format!(
                "hidden state index {bad} is out of range (0..={num_layers}: 0 is the embedding output, i the output of layer i)"
            )));
        }
        Ok(ForwardOptions {
            logits,
            hidden_states: self.hidden_states.clone(),
        })
    }
}

/// Parses a JSON array of `{ role, content }` messages.
pub fn parse_messages(json: &str) -> Result<Vec<ChatMessage>, BindingError> {
    let messages: Vec<ChatMessage> = serde_json::from_str(json)
        .map_err(|e| BindingError::invalid_argument(format!("invalid messages: {e}")))?;
    if messages.is_empty() {
        return Err(BindingError::invalid_argument("messages must not be empty"));
    }
    Ok(messages)
}

/// Parses a JSON object of chat template variables.
pub fn parse_kwargs(json: &str) -> Result<Map<String, Value>, BindingError> {
    if json.trim().is_empty() {
        return Ok(Map::new());
    }
    serde_json::from_str(json)
        .map_err(|e| BindingError::invalid_argument(format!("invalid template kwargs: {e}")))
}

/// A `device` option: `"cpu"` (and unset), `"webgpu"` or `"gpu"`, `"auto"`.
pub(crate) fn parse_device(device: Option<&str>) -> Result<Device, BindingError> {
    match device {
        None | Some("cpu") => Ok(Device::Cpu),
        Some("webgpu" | "gpu") => Ok(Device::WebGpu),
        Some("auto") => Ok(Device::Auto),
        Some(other) => Err(BindingError::invalid_argument(format!(
            "device `{other}` (expected cpu, gpu, webgpu or auto)"
        ))),
    }
}

pub(crate) fn parse_json<T: for<'de> Deserialize<'de> + Default>(
    json: &str,
    what: &str,
) -> Result<T, BindingError> {
    if json.trim().is_empty() {
        return Ok(T::default());
    }
    serde_json::from_str(json)
        .map_err(|e| BindingError::invalid_argument(format!("invalid {what}: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encoder_and_embed_options() {
        let format = |json: &str| {
            LoadOptionsJs::parse(json)
                .unwrap()
                .to_encoder_load_options()
                .unwrap()
                .weight_format
        };
        // f32 unless the caller chose a format.
        assert_eq!(format("{}"), WeightFormat::F32);
        assert_eq!(
            format(r#"{"format":"q8","defaultFormat":true}"#),
            WeightFormat::F32
        );
        assert_eq!(format(r#"{"format":"q8"}"#), WeightFormat::Q8_0);
        // Language models keep their default.
        let o = LoadOptionsJs::parse(r#"{"defaultFormat":true}"#)
            .unwrap()
            .to_load_options()
            .unwrap();
        assert_eq!(o.weight_format, WeightFormat::Q8_0);

        let o = EmbedOptionsJs::parse(r#"{"pooling":"cls","normalize":false}"#)
            .unwrap()
            .to_embed_options()
            .unwrap();
        assert_eq!(o.pooling, Some(Pooling::Cls));
        assert_eq!(o.normalize, Some(false));
        assert_eq!(
            EmbedOptionsJs::parse("")
                .unwrap()
                .to_embed_options()
                .unwrap(),
            EmbedOptions::default()
        );
        assert!(
            EmbedOptionsJs::parse(r#"{"pooling":"sum"}"#)
                .unwrap()
                .to_embed_options()
                .is_err()
        );
        assert!(EmbedOptionsJs::parse(r#"{"dims":3}"#).is_err());
        assert_eq!(parse_texts(r#"["a","b"]"#).unwrap(), ["a", "b"]);
        assert!(parse_texts(r#""a""#).is_err());
    }

    #[test]
    fn load_options() {
        let o = LoadOptionsJs::parse("").unwrap().to_load_options().unwrap();
        assert_eq!(o.weight_format, WeightFormat::Q8_0);
        let o = LoadOptionsJs::parse(r#"{"format":"q4","contextLength":512}"#)
            .unwrap()
            .to_load_options()
            .unwrap();
        assert_eq!(o.weight_format, WeightFormat::Q4);
        assert_eq!(o.context_length, Some(512));
        assert!(!o.deterministic);
        let o = LoadOptionsJs::parse(r#"{"deterministic":true}"#)
            .unwrap()
            .to_load_options()
            .unwrap();
        assert!(o.deterministic);
        assert_eq!(o.activations, Activations::Quantized);
        let o = LoadOptionsJs::parse(r#"{"format":"q8","activations":"f32"}"#)
            .unwrap()
            .to_load_options()
            .unwrap();
        assert_eq!(o.activations, Activations::F32);
        assert!(
            LoadOptionsJs::parse(r#"{"activations":"f16"}"#)
                .unwrap()
                .to_load_options()
                .is_err()
        );
        let mode = |json: &str| {
            LoadOptionsJs::parse(json)
                .unwrap()
                .to_load_options()
                .map(|o| o.adapter_mode)
        };
        assert_eq!(mode("{}").unwrap(), AdapterMode::Unmerged);
        assert_eq!(
            mode(r#"{"adapterMode":"merged"}"#).unwrap(),
            AdapterMode::Merged
        );
        assert_eq!(
            mode(r#"{"adapterMode":"unmerged"}"#).unwrap(),
            AdapterMode::Unmerged
        );
        assert!(mode(r#"{"adapterMode":"fused"}"#).is_err());
        let device = |json: &str| LoadOptionsJs::parse(json).unwrap().device();
        assert_eq!(device("{}").unwrap(), Device::Cpu);
        assert_eq!(device(r#"{"device":"webgpu"}"#).unwrap(), Device::WebGpu);
        assert_eq!(device(r#"{"device":"gpu"}"#).unwrap(), Device::WebGpu);
        assert_eq!(device(r#"{"device":"auto"}"#).unwrap(), Device::Auto);
        assert!(device(r#"{"device":"tpu"}"#).is_err());
        assert!(
            LoadOptionsJs::parse(r#"{"format":"q3"}"#)
                .unwrap()
                .to_load_options()
                .is_err()
        );
        assert!(LoadOptionsJs::parse(r#"{"bogus":1}"#).is_err());
        let o = LoadOptionsJs::parse(r#"{"kvCache":"int8","kvResidual":64,"kvBudget":512}"#)
            .unwrap()
            .to_load_options()
            .unwrap();
        assert_eq!(o.kv_cache.dtype, KvDtype::Int8);
        assert_eq!(o.kv_cache.residual, 64);
        assert_eq!(o.kv_eviction, Some(KvEviction::new(512)));
        assert!(!o.mtp);
        let o = LoadOptionsJs::parse(r#"{"mtp":true}"#)
            .unwrap()
            .to_load_options()
            .unwrap();
        assert!(o.mtp);
        let o = LoadOptionsJs::parse(r#"{"kvCache":"int4"}"#)
            .unwrap()
            .to_load_options()
            .unwrap();
        assert_eq!(o.kv_cache, KvCacheOptions::int4());
        for bad in [r#"{"kvCache":"int2"}"#, r#"{"kvBudget":4}"#] {
            assert!(
                LoadOptionsJs::parse(bad)
                    .unwrap()
                    .to_load_options()
                    .is_err()
            );
        }
    }

    #[test]
    fn sampling_defaults_come_from_generation_config() {
        let qwen = GenerationConfig {
            do_sample: Some(true),
            temperature: Some(0.6),
            top_k: Some(20),
            top_p: Some(0.95),
            ..GenerationConfig::default()
        };
        let o = GenerateOptionsJs::parse("{}").unwrap();
        let p = o.sampling(&qwen).unwrap();
        assert_eq!((p.temperature, p.top_k, p.top_p), (0.6, 20, 0.95));
        // Greedy when the checkpoint does not sample.
        assert!(
            o.sampling(&GenerationConfig::default())
                .unwrap()
                .is_greedy()
        );
        // Caller settings win.
        let o = GenerateOptionsJs::parse(r#"{"temperature":0,"seed":7,"maxTokens":3}"#).unwrap();
        let g = o.to_generate_options(&qwen).unwrap();
        assert!(g.sampling.is_greedy());
        assert_eq!(g.sampling.seed, Some(7));
        assert_eq!(g.max_new_tokens, 3);
    }

    #[test]
    fn speculative_option() {
        let defaults = GenerationConfig::default();
        let mode = |json: &str| {
            GenerateOptionsJs::parse(json)
                .and_then(|o| o.to_generate_options(&defaults))
                .map(|o| o.speculative)
        };
        assert_eq!(mode("{}").unwrap(), Speculative::Off);
        assert_eq!(
            mode(r#"{"speculative":"auto"}"#).unwrap(),
            Speculative::Auto
        );
        assert_eq!(mode(r#"{"speculative":true}"#).unwrap(), Speculative::Auto);
        assert_eq!(mode(r#"{"speculative":false}"#).unwrap(), Speculative::Off);
        assert_eq!(mode(r#"{"speculative":"off"}"#).unwrap(), Speculative::Off);
        assert_eq!(mode(r#"{"speculative":0}"#).unwrap(), Speculative::Off);
        assert_eq!(mode(r#"{"speculative":4}"#).unwrap(), Speculative::Draft(4));
        assert_eq!(
            mode(r#"{"speculative":"6"}"#).unwrap(),
            Speculative::Draft(6)
        );
        assert_eq!(mode(r#"{"speculative":"mtp"}"#).unwrap(), Speculative::Mtp);
        assert_eq!(
            mode(r#"{"speculative":"mtp:3"}"#).unwrap(),
            Speculative::MtpDraft(3)
        );
        for bad in [
            r#"{"speculative":99}"#,
            r#"{"speculative":-1}"#,
            r#"{"speculative":"fast"}"#,
            r#"{"speculative":"mtp:0"}"#,
            r#"{"speculative":[1]}"#,
        ] {
            assert!(mode(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn generation_controls() {
        let defaults = GenerationConfig::default();
        let o = GenerateOptionsJs::parse(
            r#"{"presencePenalty":0.5,"frequencyPenalty":0.25,"stopTokenIds":[3],"logprobs":2,
                "json":true,"thinkingBudget":64,"loopDetection":true,"contextShift":{"keep":10}}"#,
        )
        .unwrap()
        .to_generate_options(&defaults)
        .unwrap();
        assert_eq!(o.sampling.presence_penalty, 0.5);
        assert_eq!(o.sampling.frequency_penalty, 0.25);
        assert_eq!(o.stop_tokens, [3]);
        assert_eq!(o.logprobs, Some(2));
        assert_eq!(*o.json.unwrap(), JsonGrammar::any_object());
        assert_eq!(o.thinking_budget.unwrap().max_tokens, 64);
        assert!(o.loop_detection.is_some());
        assert_eq!(o.context_shift, Some(ContextShift { keep: Some(10) }));

        let o = GenerateOptionsJs::parse(
            r#"{"schema":{"type":"object","properties":{"a":{"type":"string"}}},"contextShift":true}"#,
        )
        .unwrap()
        .to_generate_options(&defaults)
        .unwrap();
        assert!(o.json.is_some());
        assert_eq!(o.context_shift, Some(ContextShift { keep: None }));
        let plain = GenerateOptionsJs::parse("{}")
            .unwrap()
            .to_generate_options(&defaults)
            .unwrap();
        assert!(plain.json.is_none() && plain.logprobs.is_none() && plain.context_shift.is_none());

        for bad in [
            r#"{"schema":{"type":"string","format":"email"}}"#,
            r#"{"logprobs":21}"#,
            r#"{"contextShift":"yes"}"#,
        ] {
            let o = GenerateOptionsJs::parse(bad).unwrap();
            assert!(o.to_generate_options(&defaults).is_err(), "{bad}");
        }
    }

    #[test]
    fn rejects_bad_sampling() {
        let defaults = GenerationConfig::default();
        for json in [
            r#"{"temperature":-1}"#,
            r#"{"topP":2}"#,
            r#"{"repetitionPenalty":0}"#,
        ] {
            let o = GenerateOptionsJs::parse(json).unwrap();
            assert!(o.sampling(&defaults).is_err(), "{json}");
        }
        assert!(GenerateOptionsJs::parse(r#"{"maxNewTokens":3}"#).is_err());
    }

    #[test]
    fn forward_options() {
        let o = ForwardOptionsJs::parse(r#"{"logits":"all","hiddenStates":[0,4]}"#)
            .unwrap()
            .to_forward_options(Logits::Last, 30)
            .unwrap();
        assert_eq!(o.logits, Logits::All);
        assert_eq!(o.hidden_states, [0, 4]);
        let o = ForwardOptionsJs::parse(r#"{"logits":false}"#)
            .unwrap()
            .to_forward_options(Logits::Last, 30)
            .unwrap();
        assert_eq!(o.logits, Logits::None);
        let o = ForwardOptionsJs::parse("")
            .unwrap()
            .to_forward_options(Logits::Last, 30)
            .unwrap();
        assert_eq!(o.logits, Logits::Last);
        assert!(
            ForwardOptionsJs::parse(r#"{"logits":"some"}"#)
                .unwrap()
                .to_forward_options(Logits::Last, 30)
                .is_err()
        );
        assert!(
            ForwardOptionsJs::parse(r#"{"hiddenStates":[31]}"#)
                .unwrap()
                .to_forward_options(Logits::Last, 30)
                .is_err()
        );
    }

    #[test]
    fn messages_and_kwargs() {
        let m = parse_messages(r#"[{"role":"user","content":"hi"}]"#).unwrap();
        assert_eq!(m, [ChatMessage::user("hi")]);
        assert!(parse_messages("[]").is_err());
        assert!(parse_messages("{}").is_err());
        assert_eq!(
            parse_kwargs(r#"{"enable_thinking":false}"#).unwrap()["enable_thinking"],
            Value::Bool(false)
        );
        assert!(parse_kwargs("").unwrap().is_empty());
        assert!(parse_kwargs("[1]").is_err());
    }
}
