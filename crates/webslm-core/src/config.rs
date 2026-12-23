//! Model configuration read from a Hugging Face `config.json`.
//!
//! [`ModelConfig`] keeps the whole document; [`ModelConfig::text`] extracts
//! the typed hyperparameters of a text decoder ([`TextConfig`]), tolerating
//! the different spellings used across architectures and `transformers`
//! versions (`rms_norm_eps`/`norm_eps`, `tie_word_embeddings`/`tie_embedding`,
//! `rope_theta`/`rope_parameters`/`rope_scaling`, `conv_L_cache`...).
//!
//! Tensor shapes (FFN width, number of heads...) are not trusted from here:
//! models read them from the safetensors header, because configs are
//! sometimes wrong (LFM2.5-350M declares an FFN width of 6656 for 4608-wide
//! weights).

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::error::{Error, Result};
use crate::size::product;

/// Most layers a model may have: far more than any model has, few
/// enough that a corrupt count cannot exhaust memory.
pub const MAX_LAYERS: usize = 4096;

/// Widest layer a model may have, all heads together. Real models stay far
/// below; under it, sizes derived from the configuration cannot overflow.
const MAX_WIDTH: usize = 1 << 20;

/// The parsed `config.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelConfig {
    /// Architecture identifier, e.g. `"llama"`, `"qwen3"` or `"lfm2"`.
    pub model_type: String,

    /// Transformers class names, e.g. `["Qwen3ForCausalLM"]`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub architectures: Vec<String>,

    /// Every other key, untouched.
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// Kind of a decoder layer, from `layer_types`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum LayerType {
    /// Global causal attention.
    FullAttention,
    /// Causal attention restricted to the last `sliding_window` positions.
    SlidingAttention,
    /// LFM2-style gated short convolution.
    Conv,
    /// Linear attention (Gated DeltaNet...), not implemented yet.
    LinearAttention,
    /// Anything else, kept verbatim for error messages.
    Other(String),
}

impl LayerType {
    fn parse(name: &str) -> Self {
        match name {
            "full_attention" | "attention" => Self::FullAttention,
            "sliding_attention" => Self::SlidingAttention,
            "conv" | "short_conv" => Self::Conv,
            "linear_attention" => Self::LinearAttention,
            other => Self::Other(other.to_owned()),
        }
    }
}

/// Rotary position embedding frequency scaling.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum RopeScaling {
    /// Plain RoPE.
    None,
    /// Positions divided by `factor`.
    Linear { factor: f64 },
    /// Llama 3.x frequency-dependent scaling.
    Llama3 {
        factor: f64,
        low_freq_factor: f64,
        high_freq_factor: f64,
        original_max_position_embeddings: f64,
    },
    /// One divisor per rotated frequency: frequency `i` is divided by
    /// `factors[i]`. This is how GGUF files carry Llama 3 scaling
    /// (llama.cpp's `rope_freqs.weight`, the factors its converter computes
    /// from `rope_scaling`); a [`GgufSource`](crate::gguf::GgufSource)
    /// writes them as `rope_scaling: {"rope_type": "freq_factors",
    /// "freq_factors": [...]}` in the `config.json` it makes up.
    FreqFactors { factors: Vec<f32> },
}

/// Rotary position embedding parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct RopeConfig {
    /// Base of the frequencies.
    pub theta: f64,
    /// Fraction of each head that is rotated (the rest passes through).
    pub partial_rotary_factor: f64,
    /// Frequency scaling.
    pub scaling: RopeScaling,
    /// Multimodal RoPE (`mrope_section`, Qwen2-VL and Qwen3.5): how many
    /// of the `rotary_dim / 2` frequencies follow the temporal, height and
    /// width positions. `None` for plain RoPE.
    pub mrope_section: Option<[usize; 3]>,
    /// `mrope_interleaved` (Qwen3.5): the three axes alternate across the
    /// frequencies (`t h w t h w ...`) instead of taking consecutive
    /// sections.
    pub mrope_interleaved: bool,
}

impl RopeConfig {
    /// The position axis (0 temporal, 1 height, 2 width) of each of the
    /// `rotary_dim / 2` frequencies under multimodal RoPE, or an empty list
    /// for plain RoPE.
    ///
    /// Sectioned layout (Qwen2-VL): the first `mrope_section[0]` frequencies
    /// read the temporal position, the next `mrope_section[1]` the height,
    /// the rest the width. Interleaved layout (Qwen3.5, `transformers`'
    /// `recomposition_frequencies`): frequency `i` reads the height when
    /// `i % 3 == 1` and `i < 3 * mrope_section[1]`, the width when
    /// `i % 3 == 2` and `i < 3 * mrope_section[2]`, the temporal position
    /// otherwise.
    pub fn mrope_axes(&self, head_dim: usize) -> Vec<u8> {
        let Some([t, h, w]) = self.mrope_section else {
            return Vec::new();
        };
        let half = self.rotary_dim(head_dim) / 2;
        (0..half)
            .map(|i| {
                if self.mrope_interleaved {
                    match i % 3 {
                        1 if i < 3 * h => 1,
                        2 if i < 3 * w => 2,
                        _ => 0,
                    }
                } else if i < t {
                    0
                } else if i < t + h {
                    1
                } else {
                    2
                }
            })
            .collect()
    }

    /// Number of rotated dimensions of a head of `head_dim` (always even).
    pub fn rotary_dim(&self, head_dim: usize) -> usize {
        let dim = (head_dim as f64 * self.partial_rotary_factor) as usize;
        dim - dim % 2
    }

    /// LFM3's partial rotary: `head_dim / 2` inverse frequencies following
    /// the progression of the *whole* head, `θ^(-2i/head_dim)`, of which
    /// only the first `rotary_dim / 2` are kept and the rest set to zero
    /// (the tail dimensions then rotate by a zero angle). Applied with
    /// rotate-half over the whole head, this is the layout of LFM3's own
    /// modeling code and of llama.cpp (which divides the tail frequencies by
    /// 1e30), unlike the usual partial rotary that rotates the first
    /// `rotary_dim` dimensions with frequencies spread over `rotary_dim`.
    /// Only plain (unscaled) RoPE is supported.
    pub fn inv_freq_zero_tail(&self, head_dim: usize) -> Vec<f32> {
        let kept = self.rotary_dim(head_dim) / 2;
        let base = self.theta as f32;
        (0..head_dim / 2)
            .map(|i| {
                if i < kept {
                    1.0 / libm::powf(base, (2 * i) as f32 / head_dim as f32)
                } else {
                    0.0
                }
            })
            .collect()
    }

    /// Inverse frequencies `θ^(-2i/d)` for `i < rotary_dim/2`, computed in
    /// f32 like `transformers` does, then scaled.
    pub fn inv_freq(&self, head_dim: usize) -> Vec<f32> {
        let dim = self.rotary_dim(head_dim);
        let base = self.theta as f32;
        let inv: Vec<f32> = (0..dim)
            .step_by(2)
            // `libm` rather than the platform `powf`: same bits everywhere.
            .map(|i| 1.0 / libm::powf(base, i as f32 / dim as f32))
            .collect();
        match self.scaling {
            RopeScaling::None => inv,
            RopeScaling::Linear { factor } => inv.into_iter().map(|f| f / factor as f32).collect(),
            RopeScaling::Llama3 {
                factor,
                low_freq_factor,
                high_freq_factor,
                original_max_position_embeddings,
            } => {
                let low_wavelen = original_max_position_embeddings / low_freq_factor;
                let high_wavelen = original_max_position_embeddings / high_freq_factor;
                inv.into_iter()
                    .map(|f| {
                        let wavelen = 2.0 * std::f64::consts::PI / f64::from(f);
                        let f64v = f64::from(f);
                        let scaled = if wavelen < high_wavelen {
                            f64v
                        } else if wavelen > low_wavelen {
                            f64v / factor
                        } else {
                            let smooth = (original_max_position_embeddings / wavelen
                                - low_freq_factor)
                                / (high_freq_factor - low_freq_factor);
                            (1.0 - smooth) * f64v / factor + smooth * f64v
                        };
                        scaled as f32
                    })
                    .collect()
            }
            RopeScaling::FreqFactors { ref factors } => inv
                .into_iter()
                .enumerate()
                // A missing factor leaves its frequency as is; configs with
                // the wrong count are refused when parsed.
                .map(|(i, f)| f / factors.get(i).copied().unwrap_or(1.0))
                .collect(),
        }
    }
}

/// Typed hyperparameters of a text decoder.
#[derive(Debug, Clone, PartialEq)]
pub struct TextConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    /// Defaults to `num_attention_heads`.
    pub num_key_value_heads: usize,
    /// Explicit `head_dim`, when the config has one.
    pub head_dim: Option<usize>,
    /// Declared FFN width. Informative only: use the weight shapes.
    pub intermediate_size: Option<usize>,
    pub vocab_size: Option<usize>,
    /// RMSNorm epsilon.
    pub norm_eps: f64,
    pub rope: RopeConfig,
    pub max_position_embeddings: Option<usize>,
    /// `tie_word_embeddings` or `tie_embedding`, when present.
    pub tie_word_embeddings: Option<bool>,
    /// One entry per layer; all [`LayerType::FullAttention`] when absent.
    pub layer_types: Vec<LayerType>,
    /// Kernel size of short-convolution layers (`conv_L_cache`).
    pub conv_kernel: Option<usize>,
    pub conv_bias: bool,
    /// Window of [`LayerType::SlidingAttention`] layers.
    pub sliding_window: Option<usize>,
    /// RoPE of [`LayerType::SlidingAttention`] layers when the config gives
    /// one per layer type (LFM3's `rope_parameters.sliding_attention`);
    /// `rope` then holds the `full_attention` entry.
    pub sliding_rope: Option<RopeConfig>,
    /// Whether LFM3-style models scale each attention head by a sigmoid gate
    /// (`use_attention_gate`), when the config says.
    pub attention_gate: Option<bool>,
    /// Size of the key heads of linear-attention layers
    /// (`linear_key_head_dim`, Qwen3.5 Gated DeltaNet).
    pub linear_key_head_dim: Option<usize>,
    /// Number of key heads of linear-attention layers
    /// (`linear_num_key_heads`).
    pub linear_num_key_heads: Option<usize>,
    pub bos_token_id: Option<u32>,
    /// `eos_token_id`, as a list (it may be an integer or a list).
    pub eos_token_ids: Vec<u32>,
    pub pad_token_id: Option<u32>,
}

impl TextConfig {
    /// Size of one attention head.
    pub fn head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads.max(1))
    }
}

impl ModelConfig {
    /// Parses a `config.json` document.
    pub fn from_json(json: &str) -> Result<Self> {
        serde_json::from_str(json).map_err(Error::InvalidConfig)
    }

    /// Parses a `config.json` document from raw bytes.
    pub fn from_slice(bytes: &[u8]) -> Result<Self> {
        serde_json::from_slice(bytes).map_err(Error::InvalidConfig)
    }

    /// Looks up a raw key.
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.extra.get(key).filter(|v| !v.is_null())
    }

    /// Extracts the text decoder hyperparameters.
    ///
    /// Multimodal configs nest them under `text_config`; plain decoders keep
    /// them at the top level.
    pub fn text(&self) -> Result<TextConfig> {
        match self.extra.get("text_config") {
            Some(Value::Object(nested)) => {
                // Token ids often live at the top level of multimodal configs.
                let mut merged = self.extra.clone();
                merged.extend(nested.clone());
                text_config(&merged)
            }
            _ => text_config(&self.extra),
        }
    }
}

fn field_error(field: &str, reason: impl Into<String>) -> Error {
    Error::ConfigField {
        field: field.to_owned(),
        reason: reason.into(),
    }
}

/// First present, non-null value among `keys`.
fn lookup<'a>(map: &'a Map<String, Value>, keys: &[&str]) -> Option<(&'a str, &'a Value)> {
    keys.iter().find_map(|k| {
        map.get_key_value(*k)
            .filter(|(_, v)| !v.is_null())
            .map(|(k, v)| (k.as_str(), v))
    })
}

fn opt_usize(map: &Map<String, Value>, keys: &[&str]) -> Result<Option<usize>> {
    lookup(map, keys)
        .map(|(k, v)| {
            v.as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .ok_or_else(|| field_error(k, format!("expected a non-negative integer, got {v}")))
        })
        .transpose()
}

/// Like [`opt_usize`], for a width, a head count or a kernel size.
fn opt_width(map: &Map<String, Value>, keys: &[&str]) -> Result<Option<usize>> {
    let width = opt_usize(map, keys)?;
    match width {
        Some(n) if n > MAX_WIDTH => Err(field_error(
            keys[0],
            format!("{n} (at most {MAX_WIDTH} is supported)"),
        )),
        _ => Ok(width),
    }
}

fn req_width(map: &Map<String, Value>, keys: &[&str]) -> Result<usize> {
    opt_width(map, keys)?.ok_or_else(|| field_error(keys[0], "missing"))
}

fn req_usize(map: &Map<String, Value>, keys: &[&str]) -> Result<usize> {
    opt_usize(map, keys)?.ok_or_else(|| field_error(keys[0], "missing"))
}

fn opt_f64(map: &Map<String, Value>, keys: &[&str]) -> Result<Option<f64>> {
    lookup(map, keys)
        .map(|(k, v)| {
            v.as_f64()
                .ok_or_else(|| field_error(k, format!("expected a number, got {v}")))
        })
        .transpose()
}

fn opt_bool(map: &Map<String, Value>, keys: &[&str]) -> Result<Option<bool>> {
    lookup(map, keys)
        .map(|(k, v)| {
            v.as_bool()
                .ok_or_else(|| field_error(k, format!("expected a boolean, got {v}")))
        })
        .transpose()
}

fn token_id(v: &Value) -> Option<u32> {
    v.as_u64().and_then(|n| u32::try_from(n).ok())
}

/// Token ids given as an integer or a list of integers.
pub(crate) fn token_ids(value: Option<&Value>) -> Vec<u32> {
    match value {
        Some(Value::Array(items)) => items.iter().filter_map(token_id).collect(),
        Some(v) => token_id(v).into_iter().collect(),
        None => Vec::new(),
    }
}

/// `rope_parameters` given per layer type (LFM3): `{"full_attention":
/// {...}, "sliding_attention": {...}}`.
fn per_layer_type_rope(map: &Map<String, Value>) -> Option<&Map<String, Value>> {
    lookup(map, &["rope_parameters"])
        .and_then(|(_, v)| v.as_object())
        .filter(|params| {
            ["full_attention", "sliding_attention"]
                .iter()
                .any(|k| params.get(*k).is_some_and(Value::is_object))
        })
}

/// The RoPE of the layers of type `layer_type` when the config gives one
/// RoPE per layer type, else the model-wide RoPE.
fn rope_for(map: &Map<String, Value>, layer_type: &str) -> Result<Option<RopeConfig>> {
    match per_layer_type_rope(map) {
        Some(params) => match params.get(layer_type).and_then(Value::as_object) {
            Some(own) => rope_params(&Map::new(), own).map(Some),
            None => Ok(None),
        },
        None => rope_config(map).map(Some),
    }
}

fn rope_config(map: &Map<String, Value>) -> Result<RopeConfig> {
    // transformers >= 5 groups everything under `rope_parameters`; older
    // configs use top-level `rope_theta` plus an optional `rope_scaling`.
    let params = lookup(map, &["rope_parameters", "rope_scaling"])
        .and_then(|(_, v)| v.as_object())
        .cloned()
        .unwrap_or_default();
    rope_params(map, &params)
}

/// RoPE from the top-level keys of `map` and the `params` object.
fn rope_params(map: &Map<String, Value>, params: &Map<String, Value>) -> Result<RopeConfig> {
    let params = params.clone();
    let theta = opt_f64(map, &["rope_theta"])?
        .or(opt_f64(&params, &["rope_theta"])?)
        .unwrap_or(10_000.0);
    let partial_rotary_factor = opt_f64(map, &["partial_rotary_factor"])?
        .or(opt_f64(&params, &["partial_rotary_factor"])?)
        .unwrap_or(1.0);
    if !(partial_rotary_factor > 0.0 && partial_rotary_factor <= 1.0) {
        return Err(field_error(
            "partial_rotary_factor",
            format!("{partial_rotary_factor} is not in (0, 1]"),
        ));
    }

    let rope_type = lookup(&params, &["rope_type", "type"])
        .and_then(|(_, v)| v.as_str())
        .unwrap_or("default");
    let factor = || {
        opt_f64(&params, &["factor"])?.ok_or_else(|| field_error("rope_scaling.factor", "missing"))
    };
    let scaling = match rope_type {
        "default" => RopeScaling::None,
        "linear" => RopeScaling::Linear { factor: factor()? },
        "llama3" => RopeScaling::Llama3 {
            factor: factor()?,
            low_freq_factor: opt_f64(&params, &["low_freq_factor"])?.unwrap_or(1.0),
            high_freq_factor: opt_f64(&params, &["high_freq_factor"])?.unwrap_or(4.0),
            original_max_position_embeddings: opt_f64(
                &params,
                &["original_max_position_embeddings"],
            )?
            .unwrap_or(8192.0),
        },
        "freq_factors" => RopeScaling::FreqFactors {
            factors: match lookup(&params, &["freq_factors"]) {
                Some((_, Value::Array(items))) => items
                    .iter()
                    .map(|v| v.as_f64().map(|f| f as f32).filter(|f| *f > 0.0))
                    .collect::<Option<_>>()
                    .ok_or_else(|| {
                        field_error("rope_scaling.freq_factors", "expected positive numbers")
                    })?,
                _ => return Err(field_error("rope_scaling.freq_factors", "missing")),
            },
        },
        other => {
            return Err(Error::Unsupported(format!("rope_type `{other}`")));
        }
    };
    let mrope_section = match lookup(&params, &["mrope_section"]) {
        Some((_, Value::Array(items))) => {
            let sizes: Vec<usize> = items
                .iter()
                .map(|v| v.as_u64().and_then(|n| usize::try_from(n).ok()))
                .map(|n| n.filter(|n| *n <= MAX_WIDTH))
                .collect::<Option<_>>()
                .ok_or_else(|| field_error("mrope_section", "expected small integers"))?;
            Some(
                <[usize; 3]>::try_from(sizes)
                    .map_err(|_| field_error("mrope_section", "expected three sizes"))?,
            )
        }
        Some((_, other)) => {
            return Err(field_error(
                "mrope_section",
                format!("expected a list, got {other}"),
            ));
        }
        None => None,
    };
    Ok(RopeConfig {
        theta,
        partial_rotary_factor,
        scaling,
        mrope_section,
        mrope_interleaved: opt_bool(&params, &["mrope_interleaved"])?.unwrap_or(false),
    })
}

fn text_config(map: &Map<String, Value>) -> Result<TextConfig> {
    let num_hidden_layers = req_usize(map, &["num_hidden_layers", "n_layer", "num_layers"])?;
    if num_hidden_layers > MAX_LAYERS {
        return Err(field_error(
            "num_hidden_layers",
            format!("{num_hidden_layers} (at most {MAX_LAYERS} layers are supported)"),
        ));
    }
    let num_attention_heads = req_width(map, &["num_attention_heads", "num_heads", "n_head"])?;
    let num_key_value_heads =
        opt_width(map, &["num_key_value_heads", "n_kv_heads"])?.unwrap_or(num_attention_heads);

    let layer_types = match lookup(map, &["layer_types"]) {
        Some((_, Value::Array(items))) => {
            let types: Vec<LayerType> = items
                .iter()
                .map(|v| v.as_str().map(LayerType::parse))
                .collect::<Option<_>>()
                .ok_or_else(|| field_error("layer_types", "expected a list of strings"))?;
            if types.len() != num_hidden_layers {
                return Err(field_error(
                    "layer_types",
                    format!("{} entries for {num_hidden_layers} layers", types.len()),
                ));
            }
            types
        }
        Some((_, other)) => {
            return Err(field_error(
                "layer_types",
                format!("expected a list, got {other}"),
            ));
        }
        None => match lookup(map, &["full_attn_idxs"]) {
            // Early LFM2 configs list attention layers instead.
            Some((_, Value::Array(idxs))) => {
                let idxs: Vec<u64> = idxs.iter().filter_map(Value::as_u64).collect();
                (0..num_hidden_layers)
                    .map(|i| {
                        if idxs.contains(&(i as u64)) {
                            LayerType::FullAttention
                        } else {
                            LayerType::Conv
                        }
                    })
                    .collect()
            }
            _ => vec![LayerType::FullAttention; num_hidden_layers],
        },
    };

    let sliding_window = if opt_bool(map, &["use_sliding_window"])? == Some(false) {
        None
    } else {
        opt_usize(map, &["sliding_window"])?
    };

    let config = TextConfig {
        hidden_size: req_width(map, &["hidden_size", "n_embd", "d_model"])?,
        num_hidden_layers,
        num_attention_heads,
        num_key_value_heads,
        head_dim: opt_width(map, &["head_dim"])?,
        intermediate_size: opt_width(map, &["intermediate_size", "block_ff_dim"])?,
        vocab_size: opt_usize(map, &["vocab_size"])?,
        norm_eps: opt_f64(
            map,
            &[
                "rms_norm_eps",
                "norm_eps",
                "layer_norm_eps",
                "block_norm_eps",
            ],
        )?
        .unwrap_or(1e-6),
        rope: rope_for(map, "full_attention")?.map_or_else(|| rope_config(&Map::new()), Ok)?,
        max_position_embeddings: opt_usize(map, &["max_position_embeddings"])?,
        tie_word_embeddings: opt_bool(map, &["tie_word_embeddings", "tie_embedding"])?,
        layer_types,
        conv_kernel: opt_width(map, &["conv_L_cache", "conv_l_cache", "conv_kernel_size"])?,
        conv_bias: opt_bool(map, &["conv_bias"])?.unwrap_or(false),
        sliding_window,
        sliding_rope: match per_layer_type_rope(map) {
            Some(_) => rope_for(map, "sliding_attention")?,
            None => None,
        },
        attention_gate: opt_bool(map, &["use_attention_gate"])?,
        linear_key_head_dim: opt_width(map, &["linear_key_head_dim"])?,
        linear_num_key_heads: opt_width(map, &["linear_num_key_heads"])?,
        bos_token_id: lookup(map, &["bos_token_id"]).and_then(|(_, v)| token_id(v)),
        eos_token_ids: token_ids(lookup(map, &["eos_token_id"]).map(|(_, v)| v)),
        pad_token_id: lookup(map, &["pad_token_id"]).and_then(|(_, v)| token_id(v)),
    };
    if let Some(vocab) = config.vocab_size
        && u32::try_from(vocab).is_err()
    {
        return Err(field_error(
            "vocab_size",
            format!("{vocab} (token ids are 32-bit)"),
        ));
    }
    let head_dim = config.head_dim();
    let linear_heads = config.linear_num_key_heads.unwrap_or(0);
    let linear_dim = config.linear_key_head_dim.unwrap_or(0);
    for (field, heads, dim) in [
        ("num_attention_heads", num_attention_heads, head_dim),
        ("num_key_value_heads", num_key_value_heads, head_dim),
        ("linear_num_key_heads", linear_heads, linear_dim),
    ] {
        // Not a `usize` product: it wraps to 0 on wasm32.
        let width = product(&[heads, dim]);
        if width > MAX_WIDTH as u64 {
            return Err(field_error(
                field,
                format!("heads of {width} dimensions together (at most {MAX_WIDTH} is supported)"),
            ));
        }
    }
    for rope in std::iter::once(&config.rope).chain(&config.sliding_rope) {
        if let RopeScaling::FreqFactors { factors } = &rope.scaling {
            let half = rope.rotary_dim(head_dim) / 2;
            if factors.len() != half {
                return Err(field_error(
                    "rope_scaling.freq_factors",
                    format!("{} factors for {half} rotated frequencies", factors.len()),
                ));
            }
        }
    }
    Ok(config)
}

/// Sampling defaults and stop tokens from `generation_config.json`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GenerationConfig {
    pub eos_token_ids: Vec<u32>,
    pub do_sample: Option<bool>,
    pub temperature: Option<f64>,
    pub top_k: Option<usize>,
    pub top_p: Option<f64>,
    pub min_p: Option<f64>,
    pub repetition_penalty: Option<f64>,
}

impl GenerationConfig {
    /// Parses a `generation_config.json` document.
    pub fn from_slice(bytes: &[u8]) -> Result<Self> {
        let map: Map<String, Value> =
            serde_json::from_slice(bytes).map_err(|e| Error::InvalidFile {
                file: "generation_config.json".to_owned(),
                reason: e.to_string(),
            })?;
        Ok(Self {
            eos_token_ids: token_ids(lookup(&map, &["eos_token_id"]).map(|(_, v)| v)),
            do_sample: opt_bool(&map, &["do_sample"])?,
            temperature: opt_f64(&map, &["temperature"])?,
            top_k: opt_usize(&map, &["top_k"])?,
            top_p: opt_f64(&map, &["top_p"])?,
            min_p: opt_f64(&map, &["min_p"])?,
            repetition_penalty: opt_f64(&map, &["repetition_penalty"])?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_model_type_and_keeps_other_keys() {
        let config = ModelConfig::from_json(
            r#"{
                "model_type": "qwen3",
                "architectures": ["Qwen3ForCausalLM"],
                "hidden_size": 1024,
                "rope_theta": 1000000.0
            }"#,
        )
        .unwrap();

        assert_eq!(config.model_type, "qwen3");
        assert_eq!(config.architectures, ["Qwen3ForCausalLM"]);
        assert_eq!(config.extra["hidden_size"], 1024);
        assert!(!config.extra.contains_key("model_type"));
    }

    #[test]
    fn architectures_are_optional() {
        let config = ModelConfig::from_slice(br#"{"model_type": "llama"}"#).unwrap();
        assert_eq!(config.model_type, "llama");
        assert!(config.architectures.is_empty());
    }

    #[test]
    fn missing_model_type_is_an_error() {
        let err = ModelConfig::from_json(r#"{"hidden_size": 64}"#).unwrap_err();
        assert!(matches!(err, Error::InvalidConfig(_)));
    }

    #[test]
    fn llama_style_config() {
        let config = ModelConfig::from_json(
            r#"{"model_type": "llama", "hidden_size": 576, "num_hidden_layers": 30,
                "num_attention_heads": 9, "num_key_value_heads": 3, "rms_norm_eps": 1e-05,
                "rope_theta": 100000, "rope_scaling": null, "tie_word_embeddings": true,
                "bos_token_id": 1, "eos_token_id": 2, "intermediate_size": 1536}"#,
        )
        .unwrap();
        let text = config.text().unwrap();
        assert_eq!(text.head_dim(), 64);
        assert_eq!(text.num_key_value_heads, 3);
        assert_eq!(text.norm_eps, 1e-5);
        assert_eq!(text.rope.theta, 100_000.0);
        assert_eq!(text.rope.scaling, RopeScaling::None);
        assert_eq!(text.tie_word_embeddings, Some(true));
        assert_eq!(text.layer_types, vec![LayerType::FullAttention; 30]);
        assert_eq!(text.eos_token_ids, [2]);
        assert_eq!(text.sliding_window, None);
    }

    #[test]
    fn lfm2_style_config() {
        let config = ModelConfig::from_json(
            r#"{"model_type": "lfm2", "hidden_size": 1024, "num_hidden_layers": 3,
                "num_attention_heads": 16, "num_key_value_heads": 8, "norm_eps": 1e-05,
                "conv_L_cache": 3, "conv_bias": false, "tie_embedding": true,
                "layer_types": ["conv", "full_attention", "conv"],
                "rope_parameters": {"rope_theta": 1000000.0, "rope_type": "default"},
                "eos_token_id": [7, 2]}"#,
        )
        .unwrap();
        let text = config.text().unwrap();
        assert_eq!(text.conv_kernel, Some(3));
        assert_eq!(text.tie_word_embeddings, Some(true));
        assert_eq!(text.rope.theta, 1e6);
        assert_eq!(
            text.layer_types,
            [LayerType::Conv, LayerType::FullAttention, LayerType::Conv]
        );
        assert_eq!(text.eos_token_ids, [7, 2]);
    }

    #[test]
    fn full_attn_idxs_fallback_and_errors() {
        let config = ModelConfig::from_json(
            r#"{"model_type": "lfm2", "hidden_size": 8, "num_hidden_layers": 3,
                "num_attention_heads": 2, "full_attn_idxs": [1]}"#,
        )
        .unwrap();
        let text = config.text().unwrap();
        assert_eq!(text.layer_types[1], LayerType::FullAttention);
        assert_eq!(text.layer_types[0], LayerType::Conv);

        let bad = ModelConfig::from_json(
            r#"{"model_type": "x", "hidden_size": 8, "num_hidden_layers": 2,
                "num_attention_heads": 2, "layer_types": ["conv"]}"#,
        )
        .unwrap();
        assert!(matches!(bad.text(), Err(Error::ConfigField { .. })));
        let missing = ModelConfig::from_json(r#"{"model_type": "x"}"#).unwrap();
        assert!(matches!(missing.text(), Err(Error::ConfigField { .. })));
    }

    #[test]
    fn sliding_window_respects_use_flag() {
        let off = ModelConfig::from_json(
            r#"{"model_type": "qwen3", "hidden_size": 8, "num_hidden_layers": 1,
                "num_attention_heads": 2, "sliding_window": 4096, "use_sliding_window": false}"#,
        )
        .unwrap();
        assert_eq!(off.text().unwrap().sliding_window, None);
        let on = ModelConfig::from_json(
            r#"{"model_type": "x", "hidden_size": 8, "num_hidden_layers": 1,
                "num_attention_heads": 2, "sliding_window": 512}"#,
        )
        .unwrap();
        assert_eq!(on.text().unwrap().sliding_window, Some(512));
    }

    #[test]
    fn rope_frequencies() {
        let rope = RopeConfig {
            theta: 10_000.0,
            partial_rotary_factor: 0.5,
            scaling: RopeScaling::None,
            mrope_section: None,
            mrope_interleaved: false,
        };
        assert_eq!(rope.rotary_dim(64), 32);
        let inv = rope.inv_freq(64);
        assert_eq!(inv.len(), 16);
        assert_eq!(inv[0], 1.0);
        assert!((inv[1] - 10_000f32.powf(-2.0 / 32.0)).abs() < 1e-7);

        let linear = RopeConfig {
            scaling: RopeScaling::Linear { factor: 2.0 },
            ..rope.clone()
        };
        assert_eq!(linear.inv_freq(64)[0], 0.5);

        let llama3 = RopeConfig {
            theta: 500_000.0,
            partial_rotary_factor: 1.0,
            scaling: RopeScaling::Llama3 {
                factor: 8.0,
                low_freq_factor: 1.0,
                high_freq_factor: 4.0,
                original_max_position_embeddings: 8192.0,
            },
            mrope_section: None,
            mrope_interleaved: false,
        };
        let inv = llama3.inv_freq(128);
        // High frequencies are untouched, the lowest are divided by 8.
        assert_eq!(inv[0], 1.0);
        let plain = RopeConfig {
            scaling: RopeScaling::None,
            ..llama3.clone()
        }
        .inv_freq(128);
        assert!((inv[63] - plain[63] / 8.0).abs() < 1e-12);
    }

    #[test]
    fn rope_freq_factors() {
        // llama.cpp's converter turns Llama 3 scaling into per-frequency
        // divisors (`rope_freqs`): both give the same frequencies.
        let (factor, low, high, original) = (8.0, 1.0, 4.0, 64.0);
        let llama3 = RopeConfig {
            theta: 10_000.0,
            partial_rotary_factor: 1.0,
            scaling: RopeScaling::Llama3 {
                factor,
                low_freq_factor: low,
                high_freq_factor: high,
                original_max_position_embeddings: original,
            },
            mrope_section: None,
            mrope_interleaved: false,
        };
        let plain = RopeConfig {
            scaling: RopeScaling::None,
            ..llama3.clone()
        }
        .inv_freq(16);
        let factors: Vec<f32> = plain
            .iter()
            .map(|&f| {
                let wavelen = 2.0 * std::f64::consts::PI / f64::from(f);
                if wavelen < original / high {
                    1.0
                } else if wavelen > original / low {
                    factor as f32
                } else {
                    let smooth = (original / wavelen - low) / (high - low);
                    (1.0 / ((1.0 - smooth) / factor + smooth)) as f32
                }
            })
            .collect();
        // High, medium (smoothed) and low frequencies all occur.
        assert_eq!(factors[0], 1.0);
        assert!(factors[1] > 1.0 && factors[1] < 8.0);
        assert_eq!(factors[7], 8.0);

        let json = serde_json::json!({
            "model_type": "llama", "hidden_size": 32, "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "rope_scaling": {"rope_type": "freq_factors", "freq_factors": factors},
        });
        let text = ModelConfig::from_json(&json.to_string())
            .unwrap()
            .text()
            .unwrap();
        assert_eq!(
            text.rope.scaling,
            RopeScaling::FreqFactors {
                factors: factors.clone()
            }
        );
        let ours = text.rope.inv_freq(16);
        for (a, b) in ours.iter().zip(llama3.inv_freq(16)) {
            assert!((a - b).abs() <= 1e-6 * b.abs(), "{a} != {b}");
        }

        // The count must match the rotated frequencies.
        let mut short = json.clone();
        short["rope_scaling"]["freq_factors"] = serde_json::json!([1.0, 2.0]);
        let err = ModelConfig::from_json(&short.to_string())
            .unwrap()
            .text()
            .unwrap_err();
        assert!(err.to_string().contains("freq_factors"), "{err}");
        let mut missing = json;
        missing["rope_scaling"]
            .as_object_mut()
            .unwrap()
            .remove("freq_factors");
        assert!(
            ModelConfig::from_json(&missing.to_string())
                .unwrap()
                .text()
                .is_err()
        );
    }

    #[test]
    fn rope_per_layer_type() {
        // LFM3: one RoPE per attention layer type.
        let config = ModelConfig::from_json(
            r#"{"model_type": "lfm3", "hidden_size": 8, "num_hidden_layers": 3,
                "num_attention_heads": 2, "sliding_window": 256, "use_attention_gate": true,
                "layer_types": ["conv", "full_attention", "sliding_attention"],
                "rope_parameters": {
                    "full_attention": {"partial_rotary_factor": 0.5, "rope_theta": 1000000.0, "rope_type": "default"},
                    "sliding_attention": {"rope_theta": 10000, "rope_type": "default"}}}"#,
        )
        .unwrap();
        let text = config.text().unwrap();
        assert_eq!(text.rope.theta, 1e6);
        assert_eq!(text.rope.partial_rotary_factor, 0.5);
        let sliding = text.sliding_rope.unwrap();
        assert_eq!(sliding.theta, 1e4);
        assert_eq!(sliding.partial_rotary_factor, 1.0);
        assert_eq!(text.attention_gate, Some(true));
        assert_eq!(text.layer_types[2], LayerType::SlidingAttention);
    }

    #[test]
    fn multimodal_rope_layouts() {
        // Qwen3.5: interleaved M-RoPE over a quarter of 256-wide heads.
        let config = ModelConfig::from_json(
            r#"{"model_type": "qwen3_5", "text_config": {"hidden_size": 8, "num_hidden_layers": 1,
                "num_attention_heads": 2, "linear_key_head_dim": 128, "linear_num_key_heads": 16,
                "layer_types": ["linear_attention"],
                "rope_parameters": {"mrope_interleaved": true, "mrope_section": [11, 11, 10],
                    "rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.25}}}"#,
        )
        .unwrap();
        let text = config.text().unwrap();
        assert_eq!(text.layer_types, [LayerType::LinearAttention]);
        assert_eq!(text.linear_key_head_dim, Some(128));
        assert_eq!(text.linear_num_key_heads, Some(16));
        let rope = &text.rope;
        assert_eq!(rope.mrope_section, Some([11, 11, 10]));
        assert!(rope.mrope_interleaved);
        let axes = rope.mrope_axes(256);
        assert_eq!(axes.len(), 32);
        assert_eq!(&axes[..7], [0, 1, 2, 0, 1, 2, 0]);
        // Height covers 1, 4, ..., 31; width 2, 5, ..., 29; time the rest.
        assert_eq!(axes.iter().filter(|&&a| a == 0).count(), 11);
        assert_eq!(axes.iter().filter(|&&a| a == 1).count(), 11);
        assert_eq!(axes.iter().filter(|&&a| a == 2).count(), 10);
        assert_eq!(axes[30], 0);
        assert_eq!(axes[31], 1);

        let sectioned = RopeConfig {
            mrope_interleaved: false,
            mrope_section: Some([2, 1, 1]),
            ..rope.clone()
        };
        assert_eq!(sectioned.mrope_axes(32), [0, 0, 1, 2]);
        let plain = RopeConfig {
            mrope_section: None,
            ..rope.clone()
        };
        assert!(plain.mrope_axes(256).is_empty());
    }

    #[test]
    fn unsupported_rope_type() {
        let config = ModelConfig::from_json(
            r#"{"model_type": "x", "hidden_size": 8, "num_hidden_layers": 1,
                "num_attention_heads": 2, "rope_scaling": {"rope_type": "yarn", "factor": 4}}"#,
        )
        .unwrap();
        assert!(matches!(config.text(), Err(Error::Unsupported(_))));
    }

    #[test]
    fn nested_text_config() {
        let config = ModelConfig::from_json(
            r#"{"model_type": "vlm", "eos_token_id": 9, "text_config": {
                "hidden_size": 8, "num_hidden_layers": 1, "num_attention_heads": 2}}"#,
        )
        .unwrap();
        let text = config.text().unwrap();
        assert_eq!(text.hidden_size, 8);
        assert_eq!(text.eos_token_ids, [9]);
    }

    #[test]
    fn generation_config() {
        let gen_config = GenerationConfig::from_slice(
            br#"{"eos_token_id": [151645, 151643], "do_sample": true, "temperature": 0.6, "top_k": 20}"#,
        )
        .unwrap();
        assert_eq!(gen_config.eos_token_ids, [151645, 151643]);
        assert_eq!(gen_config.temperature, Some(0.6));
        assert_eq!(gen_config.top_k, Some(20));
        assert_eq!(gen_config.top_p, None);
    }

    #[test]
    fn absurd_layer_counts_are_refused() {
        for extra in ["", r#", "full_attn_idxs": [0]"#] {
            let config = ModelConfig::from_json(&format!(
                r#"{{"model_type": "x", "hidden_size": 8, "num_attention_heads": 2,
                    "num_hidden_layers": 1152921504606846976{extra}}}"#
            ))
            .unwrap();
            assert!(
                matches!(config.text(), Err(Error::ConfigField { .. })),
                "{extra}"
            );
        }
    }

    #[test]
    fn absurd_sizes_are_refused() {
        let text = |field: &str, value: u64| {
            let mut config = serde_json::json!({
                "model_type": "x", "hidden_size": 8, "num_attention_heads": 2,
                "num_hidden_layers": 1
            });
            config[field] = value.into();
            ModelConfig::from_json(&config.to_string()).unwrap().text()
        };
        for field in [
            "hidden_size",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "intermediate_size",
            "conv_L_cache",
            "linear_key_head_dim",
            "linear_num_key_heads",
            "vocab_size",
        ] {
            assert!(text(field, 1).is_ok(), "{field}");
            assert!(
                matches!(text(field, 1 << 40), Err(Error::ConfigField { .. })),
                "{field}"
            );
        }
        // Each size is fine alone, not their product (which wraps to 0 in
        // 32 bits: `cargo xtask test-wasm` runs this test on wasm32).
        for (heads, dim) in [
            ("num_attention_heads", "head_dim"),
            ("num_key_value_heads", "head_dim"),
            ("linear_num_key_heads", "linear_key_head_dim"),
        ] {
            for size in [1 << 16, 1 << 20] {
                let mut config = serde_json::json!({
                    "model_type": "x", "hidden_size": 8, "num_attention_heads": 1,
                    "num_hidden_layers": 1
                });
                config[heads] = size.into();
                config[dim] = size.into();
                let config = ModelConfig::from_json(&config.to_string()).unwrap();
                match config.text() {
                    Err(Error::ConfigField { field, .. }) => assert_eq!(field, heads),
                    other => panic!("{heads} of {size}: {other:?}"),
                }
            }
        }
    }

    #[test]
    fn rotary_factors_outside_the_head_are_refused() {
        let text = |factor: &str| {
            ModelConfig::from_json(&format!(
                r#"{{"model_type": "x", "hidden_size": 8, "num_attention_heads": 2,
                    "num_hidden_layers": 1, "partial_rotary_factor": {factor}}}"#
            ))
            .unwrap()
            .text()
        };
        for factor in ["1.5", "1e18", "0", "-0.5"] {
            assert!(
                matches!(text(factor), Err(Error::ConfigField { .. })),
                "{factor}"
            );
        }
        assert_eq!(text("0.5").unwrap().rope.partial_rotary_factor, 0.5);
        assert_eq!(text("1").unwrap().rope.partial_rotary_factor, 1.0);
    }
}
