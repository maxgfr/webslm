//! What a GGUF file of a known architecture means in Hugging Face terms:
//! tensor names ([`map_tensors`]), `config.json` ([`config_json`]) and
//! `tokenizer_config.json` ([`tokenizer_config_json`]).
//!
//! llama.cpp's converter (`convert_hf_to_gguf.py`) renames every tensor
//! (`model.layers.0.self_attn.q_proj.weight` becomes `blk.0.attn_q.weight`)
//! and, for the `llama` architecture only, reorders the rows of the query
//! and key projections from the rotate-half RoPE layout of `transformers`
//! to the interleaved one of its `LLAMA_ROPE_TYPE_NORM` (`LlamaModel.permute`).
//! Both are undone here, so a GGUF file loads through the same code as the
//! safetensors checkpoint it was converted from. The row reorder moves whole
//! rows, so quantized blocks are kept as they are.
//!
//! Architectures: `llama` (also Mistral and SmolLM2 checkpoints), `qwen2`,
//! `qwen3` and `lfm2`. Files of any other architecture keep their own
//! tensor names and their metadata (under `gguf_metadata` in the
//! `config.json`), for a downstream crate to interpret (custom
//! architectures, see `webslm_models::family`).

// Tensor names and metadata keys follow llama.cpp (gguf-py/gguf/constants.py,
// tensor_mapping.py, conversion/llama.py `permute`), licensed under MIT. See
// THIRD_PARTY.md.

use serde_json::{Map, Value, json};

use super::{GgmlType, GgufFile, GgufTensor, GgufValue};
use crate::config::MAX_LAYERS;
use crate::error::{Error, Result};
use crate::quant::{bf16_to_f32, f16_to_f32};
use crate::size::clamped;

/// The `config.json` `model_type` of a GGUF architecture webslm maps to
/// Hugging Face names, `None` for others.
pub fn hf_model_type(architecture: &str) -> Option<&'static str> {
    match architecture {
        "llama" => Some("llama"),
        "qwen2" => Some("qwen2"),
        "qwen3" => Some("qwen3"),
        "lfm2" => Some("lfm2"),
        "modern-bert" => Some("modernbert"),
        _ => None,
    }
}

/// The GGUF architectures webslm maps to Hugging Face checkpoints.
pub const MAPPED_ARCHITECTURES: &[&str] = &["llama", "qwen2", "qwen3", "lfm2", "modern-bert"];

/// One tensor of the GGUF file under the name webslm reads it by.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MappedTensor {
    /// Hugging Face name (or the GGUF name for unmapped architectures).
    pub name: String,
    /// Index in [`GgufFile::tensors`].
    pub index: usize,
    /// Shape in PyTorch order.
    pub shape: Vec<usize>,
    /// The rows of the stored matrix, in the order webslm reads them, when
    /// they are reordered (`llama` query and key projections): row `r` of
    /// the tensor webslm sees is row `rows[r]` of the file.
    pub rows: Option<Vec<usize>>,
}

/// Hugging Face name of a llama-like (`llama`, `qwen2`, `qwen3`) or `lfm2`
/// tensor.
fn hf_name(lfm2: bool, name: &str) -> Option<String> {
    let global = match name {
        "token_embd.weight" => Some("model.embed_tokens.weight"),
        "output_norm.weight" if !lfm2 => Some("model.norm.weight"),
        "token_embd_norm.weight" if lfm2 => Some("model.embedding_norm.weight"),
        "output.weight" => Some("lm_head.weight"),
        _ => None,
    };
    if let Some(global) = global {
        return Some(global.to_owned());
    }
    let rest = name.strip_prefix("blk.")?;
    let (layer, rest) = rest.split_once('.')?;
    let layer: usize = layer.parse().ok()?;
    let (module, suffix) = rest.rsplit_once('.')?;
    let module = match (lfm2, module) {
        (false, "attn_norm") => "input_layernorm",
        (false, "ffn_norm") => "post_attention_layernorm",
        (false, "attn_output") => "self_attn.o_proj",
        (false, "attn_q_norm") => "self_attn.q_norm",
        (false, "attn_k_norm") => "self_attn.k_norm",
        (false, "ffn_gate") => "mlp.gate_proj",
        (false, "ffn_up") => "mlp.up_proj",
        (false, "ffn_down") => "mlp.down_proj",
        (true, "attn_norm") => "operator_norm",
        (true, "ffn_norm") => "ffn_norm",
        (true, "attn_output") => "self_attn.out_proj",
        (true, "attn_q_norm") => "self_attn.q_layernorm",
        (true, "attn_k_norm") => "self_attn.k_layernorm",
        (true, "ffn_gate") => "feed_forward.w1",
        (true, "ffn_up") => "feed_forward.w3",
        (true, "ffn_down") => "feed_forward.w2",
        (true, "shortconv.conv") => "conv.conv",
        (true, "shortconv.in_proj") => "conv.in_proj",
        (true, "shortconv.out_proj") => "conv.out_proj",
        (_, "attn_q") => "self_attn.q_proj",
        (_, "attn_k") => "self_attn.k_proj",
        (_, "attn_v") => "self_attn.v_proj",
        _ => return None,
    };
    Some(format!("model.layers.{layer}.{module}.{suffix}"))
}

/// ModernBERT layers and the appended decision head.
fn modernbert_name(name: &str, encoder_layers: usize) -> Option<String> {
    let global = match name {
        "token_embd.weight" => Some("embeddings.tok_embeddings.weight"),
        "token_embd_norm.weight" => Some("embeddings.norm.weight"),
        "output_norm.weight" => Some("final_norm.weight"),
        "token_types.weight" => Some("type_emb.weight"),
        _ => None,
    };
    if let Some(global) = global {
        return Some(global.to_owned());
    }
    if let Some(rest) = name.strip_prefix("cls.") {
        let (module, suffix) = rest.rsplit_once('.').unwrap_or(("", rest));
        let index = match module {
            "" => 1,
            "norm" => 0,
            "output" => 3,
            _ => return None,
        };
        return Some(format!("scorer.{index}.{suffix}"));
    }
    let (layer, rest) = name.strip_prefix("blk.")?.split_once('.')?;
    let layer: usize = layer.parse().ok()?;
    let (module, suffix) = rest.rsplit_once('.')?;
    if layer >= encoder_layers {
        let module = match module {
            "attn_norm" => "norm1",
            "attn_qkv" => "self_attn.in_proj",
            "attn_output" => "self_attn.out_proj",
            "ffn_norm" => "norm2",
            "ffn_up" => "linear1",
            "ffn_down" => "linear2",
            _ => return None,
        };
        Some(format!(
            "head.layers.{}.{module}.{suffix}",
            layer - encoder_layers
        ))
    } else {
        let module = match module {
            "attn_norm" => "attn_norm",
            "attn_qkv" => "attn.Wqkv",
            "attn_output" => "attn.Wo",
            "ffn_norm" => "mlp_norm",
            "ffn_up" => "mlp.Wi",
            "ffn_down" => "mlp.Wo",
            _ => return None,
        };
        Some(format!("layers.{layer}.{module}.{suffix}"))
    }
}

/// The row order that undoes llama.cpp's `permute(w, n_head, n_head)` of a
/// `[n_head * head_dim, ...]` projection: within each head, the file
/// interleaves the two rotate-half halves (`x0 y0 x1 y1 ...`).
pub fn unpermute_rows(rows: usize, n_head: usize) -> Option<Vec<usize>> {
    if n_head == 0 || !rows.is_multiple_of(n_head) || !(rows / n_head).is_multiple_of(2) {
        return None;
    }
    let head_dim = rows / n_head;
    let half = head_dim / 2;
    Some(
        (0..rows)
            .map(|r| {
                let (head, within) = (r / head_dim, r % head_dim);
                let (side, i) = (within / half, within % half);
                head * head_dim + 2 * i + side
            })
            .collect(),
    )
}

/// Most rows of a query or key projection whose order is computed: far more
/// than any model has, few enough that a corrupt shape cannot exhaust memory.
const MAX_PERMUTED_ROWS: usize = 1 << 24;

/// The `block_count` of the file's architecture, at most [`MAX_LAYERS`].
fn layer_count(file: &GgufFile) -> Result<Option<usize>> {
    let Some(count) = file.arch_value("block_count").and_then(GgufValue::as_u64) else {
        return Ok(None);
    };
    match usize::try_from(count) {
        Ok(n) if n <= MAX_LAYERS => Ok(Some(n)),
        _ => Err(Error::InvalidFile {
            file: "GGUF metadata".to_owned(),
            reason: format!("block_count {count} (at most {MAX_LAYERS} layers are supported)"),
        }),
    }
}

/// Head counts per layer: `{arch}.attention.head_count_kv` may be one
/// number or one per layer (LFM2: 0 for convolution layers).
fn per_layer(file: &GgufFile, key: &str, layers: usize) -> Option<Vec<u64>> {
    match file.arch_value(key)? {
        GgufValue::Array(items) => items.iter().map(GgufValue::as_u64).collect(),
        value => value.as_u64().map(|v| vec![v; layers]),
    }
}

fn layer_of(name: &str) -> Option<usize> {
    name.strip_prefix("blk.")?.split('.').next()?.parse().ok()
}

/// llama.cpp's RoPE frequency factors tensor: Llama 3 `rope_scaling`
/// (`rope_type: llama3`) as one divisor per rotated frequency, which
/// llama.cpp's converter computes from the checkpoint's `factor`,
/// `low_freq_factor`, `high_freq_factor` and
/// `original_max_position_embeddings`.
pub const ROPE_FREQS: &str = "rope_freqs.weight";

/// The [`ROPE_FREQS`] tensor of a file whose architecture webslm maps.
/// Its values belong in the `config.json` ([`config_json_with_rope_freqs`],
/// decoded by [`decode_rope_freqs`]), not among the weights:
/// [`map_tensors`] leaves it out.
pub fn rope_freqs_tensor(file: &GgufFile) -> Option<&GgufTensor> {
    file.architecture()
        .and_then(hf_model_type)
        .and_then(|_| file.tensor(ROPE_FREQS))
}

/// The values of the [`ROPE_FREQS`] tensor from its `bytes` (F32, F16 or
/// BF16, little-endian).
pub fn decode_rope_freqs(tensor: &GgufTensor, bytes: &[u8]) -> Result<Vec<f32>> {
    let invalid = |reason: String| Error::InvalidTensor {
        name: tensor.name.clone(),
        reason,
    };
    let n = usize::try_from(tensor.num_elements()).map_err(|e| invalid(e.to_string()))?;
    if tensor.dims.len() != 1 {
        return Err(invalid(format!(
            "expected one dimension, got {:?}",
            tensor.dims
        )));
    }
    let width = match tensor.ggml_type {
        GgmlType::F32 => 4,
        GgmlType::F16 | GgmlType::BF16 => 2,
        other => {
            return Err(invalid(format!(
                "expected F32, F16 or BF16, got {}",
                other.name()
            )));
        }
    };
    if bytes.len() != n * width {
        return Err(invalid(format!(
            "{} bytes for {n} values of {width} bytes",
            bytes.len()
        )));
    }
    let values: Vec<f32> = match tensor.ggml_type {
        GgmlType::F32 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect(),
        GgmlType::F16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| f16_to_f32(u16::from_le_bytes(*b)))
            .collect(),
        _ => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| bf16_to_f32(u16::from_le_bytes(*b)))
            .collect(),
    };
    if let Some(bad) = values.iter().find(|v| !(v.is_finite() && **v > 0.0)) {
        return Err(invalid(format!("factor {bad} is not a positive number")));
    }
    Ok(values)
}

/// The tensors of `file` under the names webslm reads them by, with the
/// row reorders of `llama` files. Fails on tensor types webslm cannot
/// read. The RoPE frequency factors ([`ROPE_FREQS`]) of mapped
/// architectures are left out: they go into the `config.json`.
pub fn map_tensors(file: &GgufFile) -> Result<Vec<MappedTensor>> {
    let architecture = file.architecture().unwrap_or_default();
    let mapped = hf_model_type(architecture).is_some();
    let lfm2 = architecture == "lfm2";
    let layers = layer_count(file)?.unwrap_or(0);
    let heads = per_layer(file, "attention.head_count", layers);
    let kv_heads = per_layer(file, "attention.head_count_kv", layers).or_else(|| heads.clone());
    let mut out = Vec::with_capacity(file.tensors.len());
    for (index, tensor) in file.tensors.iter().enumerate() {
        check_type(tensor)?;
        if !mapped {
            out.push(MappedTensor {
                name: tensor.name.clone(),
                index,
                shape: tensor.shape(),
                rows: None,
            });
            continue;
        }
        if tensor.name == ROPE_FREQS {
            continue;
        }
        let name = if architecture == "modern-bert" {
            let head = file
                .arch_value("decision.block_count")
                .and_then(GgufValue::as_u64)
                .map_or(0, clamped);
            modernbert_name(&tensor.name, layers.saturating_sub(head))
        } else {
            hf_name(lfm2, &tensor.name)
        }
        .unwrap_or_else(|| tensor.name.clone());
        let mut shape = tensor.shape();
        // GGUF serializes the single-output decision projection as a
        // vector. Its checkpoint counterpart is a 1 x hidden matrix.
        if architecture == "modern-bert" && tensor.name == "cls.output.weight" && shape.len() == 1 {
            shape.insert(0, 1);
        }
        let rows = if architecture == "llama" {
            let layer = layer_of(&tensor.name);
            let n_head = |counts: &Option<Vec<u64>>| {
                layer
                    .and_then(|l| counts.as_ref()?.get(l).copied())
                    .map(clamped)
            };
            let module = tensor.name.rsplit('.').nth(1);
            let n_head = match module {
                Some("attn_q") => n_head(&heads),
                Some("attn_k") => n_head(&kv_heads),
                _ => None,
            };
            match n_head {
                Some(n) => {
                    let count = shape.first().copied().filter(|&r| r <= MAX_PERMUTED_ROWS);
                    Some(count.and_then(|r| unpermute_rows(r, n)).ok_or_else(|| {
                        Error::InvalidTensor {
                            name: tensor.name.clone(),
                            reason: format!("the rows of {shape:?} do not split into {n} heads"),
                        }
                    })?)
                }
                None => None,
            }
        } else {
            None
        };
        out.push(MappedTensor {
            name,
            index,
            shape,
            rows,
        });
    }
    Ok(out)
}

fn check_type(tensor: &GgufTensor) -> Result<()> {
    let Some(dtype) = tensor.ggml_type.dtype() else {
        return Err(Error::Unsupported(format!(
            "tensor `{}` is {}: webslm reads F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q4_K, Q5_K and Q6_K GGUF tensors",
            tensor.name,
            tensor.ggml_type.name()
        )));
    };
    if tensor.byte_len().is_none() {
        return Err(Error::InvalidTensor {
            name: tensor.name.clone(),
            reason: format!(
                "rows of {} values are not whole {dtype:?} blocks",
                tensor.dims.first().copied().unwrap_or(0)
            ),
        });
    }
    Ok(())
}

/// Metadata keys left out of `gguf_metadata` (the vocabulary, kept in the
/// tokenizer files).
fn is_bulky(key: &str) -> bool {
    matches!(
        key,
        "tokenizer.ggml.tokens"
            | "tokenizer.ggml.merges"
            | "tokenizer.ggml.scores"
            | "tokenizer.ggml.token_type"
            | "tokenizer.chat_template"
    )
}

/// The `config.json` a GGUF file implies: Hugging Face keys for the mapped
/// architectures, `model_type` set to `general.architecture` otherwise, and
/// for every file its metadata under `gguf_metadata` (without the
/// vocabulary; arrays of up to 65,536 values).
///
/// Fails on files with RoPE frequency factors ([`rope_freqs_tensor`]),
/// whose values are not in the header: read them and call
/// [`config_json_with_rope_freqs`] instead.
pub fn config_json(file: &GgufFile) -> Result<Map<String, Value>> {
    config_json_with_rope_freqs(file, None)
}

/// [`config_json`] for a file with RoPE frequency factors: `rope_freqs` are
/// the values of its [`ROPE_FREQS`] tensor ([`decode_rope_freqs`]), written
/// as `rope_scaling: {"rope_type": "freq_factors", "freq_factors": [...]}`
/// (see [`RopeScaling::FreqFactors`](crate::RopeScaling::FreqFactors)).
/// They are ignored for a file without the tensor.
pub fn config_json_with_rope_freqs(
    file: &GgufFile,
    rope_freqs: Option<&[f32]>,
) -> Result<Map<String, Value>> {
    let architecture = file.architecture().ok_or_else(|| Error::InvalidFile {
        file: "GGUF metadata".to_owned(),
        reason: "no general.architecture".to_owned(),
    })?;
    let mut config = Map::new();
    let model_type = hf_model_type(architecture).unwrap_or(architecture);
    config.insert("model_type".to_owned(), model_type.into());
    let arch = |key: &str| file.arch_value(key);
    let num = |key: &str| arch(key).and_then(GgufValue::as_u64);
    let float = |key: &str| arch(key).and_then(GgufValue::as_f64);
    let mut set = |key: &str, value: Option<Value>| {
        if let Some(value) = value {
            config.insert(key.to_owned(), value);
        }
    };
    let layers = layer_count(file)?.map(|n| n as u64);
    set("hidden_size", num("embedding_length").map(Into::into));
    set("num_hidden_layers", layers.map(Into::into));
    set(
        "intermediate_size",
        num("feed_forward_length").map(Into::into),
    );
    set(
        "max_position_embeddings",
        num("context_length").map(Into::into),
    );
    set(
        "rms_norm_eps",
        float("attention.layer_norm_rms_epsilon").map(Into::into),
    );
    set("rope_theta", float("rope.freq_base").map(Into::into));
    set("head_dim", num("attention.key_length").map(Into::into));
    if architecture == "modern-bert" {
        let count = layers.unwrap_or(0);
        let head = num("decision.block_count").unwrap_or(0);
        if head > 0 {
            if head >= count {
                return Err(Error::InvalidFile {
                    file: "GGUF metadata".into(),
                    reason: "invalid decision block count".into(),
                });
            }
            let temperatures: Map<String, Value> = file
                .metadata
                .iter()
                .filter_map(|(key, value)| {
                    key.strip_prefix("modern-bert.decision.temperature.")
                        .map(|key| (key.to_owned(), value.to_json()))
                })
                .collect();
            set(
                "decision",
                Some(json!({
                    "block_count": head,
                    "max_head_tokens": num("decision.max_head_tokens"),
                    "temperatures": temperatures,
                })),
            );
            set("num_hidden_layers", Some((count - head).into()));
        }
        set(
            "norm_eps",
            float("attention.layer_norm_epsilon").map(Into::into),
        );
        set("global_rope_theta", float("rope.freq_base").map(Into::into));
        set(
            "local_rope_theta",
            float("rope.freq_base_swa").map(Into::into),
        );
        set(
            "sliding_window",
            num("attention.sliding_window").map(|n| (n / 2).into()),
        );
        set(
            "global_attn_every_n_layers",
            Some(
                if num("attention.sliding_window").unwrap_or(0) == 0 {
                    1
                } else {
                    num("attention.sliding_window_pattern").unwrap_or(3)
                }
                .into(),
            ),
        );
        set(
            "hidden_activation",
            arch("hidden_activation")
                .and_then(GgufValue::as_str)
                .map(Into::into),
        );
    }

    set("conv_L_cache", num("shortconv.l_cache").map(Into::into));
    let layer_count = layers.unwrap_or(0) as usize;
    let heads = per_layer(file, "attention.head_count", layer_count);
    let kv_heads = per_layer(file, "attention.head_count_kv", layer_count);
    let max = |counts: &Option<Vec<u64>>| counts.as_ref().and_then(|c| c.iter().copied().max());
    set("num_attention_heads", max(&heads).map(Into::into));
    set("num_key_value_heads", max(&kv_heads).map(Into::into));
    // Per-layer key/value heads of 0 mark LFM2's convolution layers.
    if architecture == "lfm2"
        && let Some(kv) = &kv_heads
    {
        let types: Vec<Value> = kv
            .iter()
            .map(|&n| if n == 0 { "conv" } else { "full_attention" }.into())
            .collect();
        set("layer_types", Some(types.into()));
    }
    // Partial rotary embeddings: fewer rotated dimensions than the head.
    if let (Some(dims), Some(heads)) = (num("rope.dimension_count"), max(&heads)) {
        let head_dim = num("attention.key_length")
            .or_else(|| Some(num("embedding_length")? / heads.max(1)))
            .unwrap_or(dims);
        if dims != head_dim && head_dim > 0 {
            set(
                "partial_rotary_factor",
                Some((dims as f64 / head_dim as f64).into()),
            );
        }
    }
    // Llama 3 scaling: llama.cpp's converter writes no `rope.scaling.type`
    // but the per-frequency divisors it computes.
    let freq_factors = match (rope_freqs_tensor(file), rope_freqs) {
        (None, _) => None,
        (Some(_), Some(factors)) => {
            Some(json!({"rope_type": "freq_factors", "freq_factors": factors}))
        }
        (Some(_), None) => {
            return Err(Error::Unsupported(format!(
                "the RoPE frequency factors ({ROPE_FREQS}) of this GGUF file are not read: use config_json_with_rope_freqs"
            )));
        }
    };
    match arch("rope.scaling.type").and_then(GgufValue::as_str) {
        None | Some("none") => set("rope_scaling", freq_factors),
        Some(_) if freq_factors.is_some() => {
            return Err(Error::Unsupported(format!(
                "GGUF files with both rope.scaling.type and RoPE frequency factors ({ROPE_FREQS})"
            )));
        }
        Some(kind) => {
            let mut scaling = Map::new();
            scaling.insert("rope_type".to_owned(), kind.into());
            if let Some(factor) = float("rope.scaling.factor") {
                scaling.insert("factor".to_owned(), factor.into());
            }
            if let Some(original) = num("rope.scaling.original_context_length") {
                scaling.insert(
                    "original_max_position_embeddings".to_owned(),
                    original.into(),
                );
            }
            set("rope_scaling", Some(scaling.into()));
        }
    }
    let vocab = num("vocab_size").or_else(|| {
        file.get_array("tokenizer.ggml.tokens")
            .map(|t| t.len() as u64)
    });
    set("vocab_size", vocab.map(Into::into));
    let token = |key: &str| file.get_u64(&format!("tokenizer.ggml.{key}"));
    set("bos_token_id", token("bos_token_id").map(Into::into));
    set("pad_token_id", token("padding_token_id").map(Into::into));
    let mut eos: Vec<u64> = ["eos_token_id", "eot_token_id", "eom_token_id"]
        .iter()
        .filter_map(|k| token(k))
        .collect();
    eos.dedup();
    match eos.len() {
        0 => {}
        1 => set("eos_token_id", Some(eos[0].into())),
        _ => set("eos_token_id", Some(eos.into())),
    }
    if hf_model_type(architecture).is_some() && architecture != "modern-bert" {
        let tied = file.tensor("output.weight").is_none();
        set("tie_word_embeddings", Some(tied.into()));
    }
    let metadata: Map<String, Value> = file
        .metadata
        .iter()
        .filter(|(key, value)| {
            !is_bulky(key) && value.as_array().is_none_or(|items| items.len() <= 65_536)
        })
        .map(|(key, value)| (key.clone(), value.to_json()))
        .collect();
    set("gguf_metadata", Some(metadata.into()));
    Ok(config)
}

/// The `tokenizer_config.json` a GGUF file implies: its chat template and
/// special tokens (by content), for the chat template's `bos_token` and
/// `eos_token`.
pub fn tokenizer_config_json(file: &GgufFile) -> Map<String, Value> {
    let tokens = file.get_array("tokenizer.ggml.tokens");
    let content = |key: &str| {
        let id = file.get_u64(&format!("tokenizer.ggml.{key}"))?;
        tokens?.get(id as usize)?.as_str().map(str::to_owned)
    };
    let mut config = Map::new();
    if let Some(template) = file.get_str("tokenizer.chat_template") {
        config.insert("chat_template".to_owned(), template.into());
    }
    if let Some(template) = file.get_str("tokenizer.chat_template.systemone") {
        config.insert("systemone_template".into(), template.into());
    }
    for (name, key) in [
        ("mask_token", "mask_token_id"),
        ("sep_token", "seperator_token_id"),
        ("bos_token", "bos_token_id"),
        ("eos_token", "eos_token_id"),
        ("unk_token", "unknown_token_id"),
        ("pad_token", "padding_token_id"),
    ] {
        if let Some(token) = content(key) {
            config.insert(name.to_owned(), token.into());
        }
    }
    for key in ["add_bos_token", "add_eos_token"] {
        if let Some(flag) = file.get_bool(&format!("tokenizer.ggml.{key}")) {
            config.insert(key.to_owned(), flag.into());
        }
    }
    config.insert("source".to_owned(), json!("gguf"));
    config
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ModelConfig;
    use crate::gguf::{GgmlType, GgufWriter};

    #[test]
    fn unpermute_inverts_llama_cpp_permute() {
        // llama.cpp: reshape(n_head, 2, hd/2).swapaxes(1, 2): file row
        // (h, i, side) holds HF row (h, side, i).
        let (n_head, head_dim) = (3, 4);
        let rows = n_head * head_dim;
        let mut permuted = vec![0usize; rows];
        for h in 0..n_head {
            for side in 0..2 {
                for i in 0..head_dim / 2 {
                    let hf = h * head_dim + side * head_dim / 2 + i;
                    let file = h * head_dim + 2 * i + side;
                    permuted[file] = hf;
                }
            }
        }
        let order = unpermute_rows(rows, n_head).unwrap();
        let restored: Vec<usize> = order.iter().map(|&r| permuted[r]).collect();
        assert_eq!(restored, (0..rows).collect::<Vec<_>>());
        assert_eq!(unpermute_rows(10, 4), None);
    }

    fn llama_file(architecture: &str) -> GgufFile {
        let mut w = GgufWriter::new();
        let s = |v: &str| GgufValue::String(v.to_owned());
        w.metadata("general.architecture", s(architecture))
            .metadata(format!("{architecture}.block_count"), GgufValue::U32(1))
            .metadata(
                format!("{architecture}.embedding_length"),
                GgufValue::U32(8),
            )
            .metadata(
                format!("{architecture}.feed_forward_length"),
                GgufValue::U32(16),
            )
            .metadata(
                format!("{architecture}.attention.head_count"),
                GgufValue::U32(2),
            )
            .metadata(
                format!("{architecture}.attention.head_count_kv"),
                GgufValue::U32(1),
            )
            .metadata(
                format!("{architecture}.rope.freq_base"),
                GgufValue::F32(10000.0),
            )
            .metadata(
                format!("{architecture}.attention.layer_norm_rms_epsilon"),
                GgufValue::F32(1e-5),
            )
            .metadata(format!("{architecture}.context_length"), GgufValue::U32(64))
            .metadata("tokenizer.ggml.bos_token_id", GgufValue::U32(1))
            .metadata("tokenizer.ggml.eos_token_id", GgufValue::U32(2))
            .metadata(
                "tokenizer.ggml.tokens",
                GgufValue::Array(["<unk>", "<s>", "</s>"].map(s).to_vec()),
            )
            .metadata("tokenizer.chat_template", s("{{ bos_token }}"));
        let zeros = |n: usize| vec![0u8; n * 4];
        w.tensor("token_embd.weight", &[3, 8], GgmlType::F32, zeros(24))
            .tensor("blk.0.attn_q.weight", &[8, 8], GgmlType::F32, zeros(64))
            .tensor("blk.0.attn_k.weight", &[4, 8], GgmlType::F32, zeros(32))
            .tensor("blk.0.ffn_gate.weight", &[16, 8], GgmlType::F32, zeros(128))
            .tensor("output_norm.weight", &[8], GgmlType::F32, zeros(8));
        GgufFile::parse(&w.to_bytes()).unwrap()
    }

    #[test]
    fn maps_llama_names_and_reorders_query_and_key_rows() {
        let file = llama_file("llama");
        let mapped = map_tensors(&file).unwrap();
        let by_name = |n: &str| mapped.iter().find(|t| t.name == n).unwrap();
        assert_eq!(by_name("model.embed_tokens.weight").shape, [3, 8]);
        assert_eq!(by_name("model.norm.weight").shape, [8]);
        assert_eq!(by_name("model.layers.0.mlp.gate_proj.weight").rows, None);
        // Query: two heads of 4; key: one head of 4.
        assert_eq!(
            by_name("model.layers.0.self_attn.q_proj.weight").rows,
            Some(vec![0, 2, 1, 3, 4, 6, 5, 7])
        );
        assert_eq!(
            by_name("model.layers.0.self_attn.k_proj.weight").rows,
            Some(vec![0, 2, 1, 3])
        );
        // Qwen files keep the transformers layout.
        let qwen = map_tensors(&llama_file("qwen3")).unwrap();
        assert!(qwen.iter().all(|t| t.rows.is_none()));
        assert!(
            qwen.iter()
                .any(|t| t.name == "model.layers.0.self_attn.q_proj.weight")
        );
        // Unknown architectures keep their names.
        let other = map_tensors(&llama_file("poucet")).unwrap();
        assert!(other.iter().any(|t| t.name == "blk.0.attn_q.weight"));
    }

    #[test]
    fn lfm2_names() {
        for (gguf, hf) in [
            ("token_embd_norm.weight", "model.embedding_norm.weight"),
            (
                "blk.3.shortconv.in_proj.weight",
                "model.layers.3.conv.in_proj.weight",
            ),
            (
                "blk.3.shortconv.conv.weight",
                "model.layers.3.conv.conv.weight",
            ),
            (
                "blk.2.attn_output.weight",
                "model.layers.2.self_attn.out_proj.weight",
            ),
            (
                "blk.2.attn_q_norm.weight",
                "model.layers.2.self_attn.q_layernorm.weight",
            ),
            (
                "blk.2.attn_norm.weight",
                "model.layers.2.operator_norm.weight",
            ),
            (
                "blk.2.ffn_up.weight",
                "model.layers.2.feed_forward.w3.weight",
            ),
        ] {
            assert_eq!(hf_name(true, gguf).as_deref(), Some(hf), "{gguf}");
        }
        assert_eq!(
            hf_name(false, "blk.0.attn_q.bias").as_deref(),
            Some("model.layers.0.self_attn.q_proj.bias")
        );
        assert_eq!(hf_name(false, "blk.x.attn_q.weight"), None);
    }

    #[test]
    fn config_from_metadata() {
        let file = llama_file("llama");
        let config = config_json(&file).unwrap();
        let parsed = ModelConfig::from_slice(&serde_json::to_vec(&config).unwrap()).unwrap();
        assert_eq!(parsed.model_type, "llama");
        let text = parsed.text().unwrap();
        assert_eq!(
            (
                text.hidden_size,
                text.num_hidden_layers,
                text.num_attention_heads,
                text.num_key_value_heads
            ),
            (8, 1, 2, 1)
        );
        assert_eq!(text.intermediate_size, Some(16));
        assert_eq!(text.rope.theta, 10000.0);
        assert!((text.norm_eps - 1e-5).abs() < 1e-9);
        assert_eq!(text.max_position_embeddings, Some(64));
        assert_eq!(text.tie_word_embeddings, Some(true));
        assert_eq!(
            (text.bos_token_id, text.eos_token_ids.clone()),
            (Some(1), vec![2])
        );
        assert_eq!(text.vocab_size, Some(3));
        assert_eq!(config["gguf_metadata"]["llama.block_count"], 1);
        assert!(
            config["gguf_metadata"]
                .get("tokenizer.ggml.tokens")
                .is_none()
        );

        let tokenizer_config = tokenizer_config_json(&file);
        assert_eq!(tokenizer_config["bos_token"], "<s>");
        assert_eq!(tokenizer_config["eos_token"], "</s>");
        assert_eq!(tokenizer_config["chat_template"], "{{ bos_token }}");

        let custom = config_json(&llama_file("poucet")).unwrap();
        assert_eq!(custom["model_type"], "poucet");
        assert!(custom.get("tie_word_embeddings").is_none());
    }

    #[test]
    fn lfm2_layer_types_come_from_per_layer_heads() {
        let mut w = GgufWriter::new();
        w.metadata("general.architecture", GgufValue::String("lfm2".into()))
            .metadata("lfm2.block_count", GgufValue::U32(3))
            .metadata("lfm2.embedding_length", GgufValue::U32(8))
            .metadata("lfm2.attention.head_count", GgufValue::U32(2))
            .metadata(
                "lfm2.attention.head_count_kv",
                GgufValue::Array(vec![
                    GgufValue::U32(0),
                    GgufValue::U32(1),
                    GgufValue::U32(0),
                ]),
            )
            .metadata("lfm2.shortconv.l_cache", GgufValue::U32(3));
        let file = GgufFile::parse(&w.to_bytes()).unwrap();
        let config = config_json(&file).unwrap();
        assert_eq!(
            config["layer_types"],
            json!(["conv", "full_attention", "conv"])
        );
        assert_eq!(config["num_key_value_heads"], 1);
        assert_eq!(config["conv_L_cache"], 3);
    }

    #[test]
    fn rope_freqs_go_into_the_config() {
        let mut w = GgufWriter::new();
        let base = llama_file("llama");
        for (key, value) in &base.metadata {
            w.metadata(key.clone(), value.clone());
        }
        let factors = [1.0f32, 2.5];
        let bytes: Vec<u8> = factors.iter().flat_map(|f| f.to_le_bytes()).collect();
        w.tensor(ROPE_FREQS, &[2], GgmlType::F32, bytes.clone())
            .tensor("output_norm.weight", &[8], GgmlType::F32, vec![0; 32]);
        let file = GgufFile::parse(&w.to_bytes()).unwrap();

        // Not a weight: left out of the mapping.
        let names: Vec<String> = map_tensors(&file)
            .unwrap()
            .into_iter()
            .map(|t| t.name)
            .collect();
        assert_eq!(names, ["model.norm.weight"]);

        // The factors are needed to describe the model.
        let err = config_json(&file).unwrap_err().to_string();
        assert!(err.contains("rope_freqs"), "{err}");
        let tensor = rope_freqs_tensor(&file).unwrap();
        let decoded = decode_rope_freqs(tensor, &bytes).unwrap();
        assert_eq!(decoded, factors);
        let config = config_json_with_rope_freqs(&file, Some(&decoded)).unwrap();
        assert_eq!(config["rope_scaling"]["rope_type"], "freq_factors");
        let text = ModelConfig::from_slice(&serde_json::to_vec(&config).unwrap())
            .unwrap()
            .text()
            .unwrap();
        assert_eq!(
            text.rope.scaling,
            crate::RopeScaling::FreqFactors {
                factors: factors.to_vec()
            }
        );
        let plain = crate::RopeConfig {
            scaling: crate::RopeScaling::None,
            ..text.rope.clone()
        }
        .inv_freq(4);
        assert_eq!(text.rope.inv_freq(4), [plain[0], plain[1] / 2.5]);

        // Other encodings, and bad values.
        let half: Vec<u8> = [0x3c00u16, 0x4100]
            .iter()
            .flat_map(|h| h.to_le_bytes())
            .collect();
        let f16 = GgufTensor {
            ggml_type: GgmlType::F16,
            ..tensor.clone()
        };
        assert_eq!(decode_rope_freqs(&f16, &half).unwrap(), factors);
        assert!(decode_rope_freqs(tensor, &bytes[..4]).is_err());
        let zero = [0u8; 8];
        assert!(decode_rope_freqs(tensor, &zero).is_err());
        let q8 = GgufTensor {
            ggml_type: GgmlType::Q8_0,
            ..tensor.clone()
        };
        assert!(decode_rope_freqs(&q8, &bytes).is_err());
    }

    #[test]
    fn refuses_unreadable_types() {
        let mut w = GgufWriter::new();
        w.metadata("general.architecture", GgufValue::String("llama".into()))
            .tensor("blk.0.attn_q.weight", &[1, 256], GgmlType(10), vec![0; 84]);
        let file = GgufFile::parse(&w.to_bytes()).unwrap();
        let err = map_tensors(&file).unwrap_err().to_string();
        assert!(err.contains("Q2_K"), "{err}");
    }

    /// A `llama` file with `block_count` layers and one tensor of `shape`.
    fn projection_file(name: &str, shape: &[usize], layers: GgufValue) -> GgufFile {
        let mut w = GgufWriter::new();
        w.metadata(
            "general.architecture",
            GgufValue::String("llama".to_owned()),
        )
        .metadata("llama.block_count", layers)
        .metadata("llama.attention.head_count", GgufValue::U32(2));
        w.tensor(name, shape, GgmlType::F32, Vec::new());
        GgufFile::parse(&w.to_bytes()).unwrap()
    }

    #[test]
    fn hostile_query_projections_are_refused() {
        // 2^59 rows, or 2^27 in 32 bits.
        let rows = usize::MAX / 32 + 1;
        for shape in [&[][..], &[rows, 0], &[rows, 1]] {
            let file = projection_file("blk.0.attn_q.weight", shape, GgufValue::U32(1));
            assert!(
                matches!(map_tensors(&file), Err(Error::InvalidTensor { .. })),
                "{shape:?}"
            );
        }
        let file = projection_file("blk.0.attn_q.weight", &[8, 0], GgufValue::U32(1));
        assert!(map_tensors(&file).is_ok());
    }

    #[test]
    fn absurd_layer_counts_are_refused() {
        let file = projection_file("x", &[1], GgufValue::U64(1 << 60));
        assert!(matches!(map_tensors(&file), Err(Error::InvalidFile { .. })));
        assert!(matches!(config_json(&file), Err(Error::InvalidFile { .. })));
    }
}
