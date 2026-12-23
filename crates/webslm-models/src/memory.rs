//! Memory a model needs, estimated before loading from `config.json` and
//! the safetensors headers (no weights are read).
//!
//! - **Weights**: every tensor the loader keeps, in the format it will be
//!   stored in (matrices in the load format, the embedding and output
//!   projection in the embedding format, norms and filters in f32). The
//!   vision encoder and projector of a vision-language checkpoint count
//!   too when [`LoadOptions::vision`] loads them (matrices in the embedding
//!   format, position tables, norms and biases in f32); they are not read
//!   to decode a token, so [`MemoryEstimate::decode_bytes`] leaves them
//!   out.
//! - **KV cache** of one sequence at the context length: full-attention
//!   layers keep keys and values for every position (f32, or int8 or int4 with
//!   [`LoadOptions::kv_cache`], see [`KvCacheOptions::bytes`]), or at most
//!   the budget of [`LoadOptions::kv_eviction`]; sliding-window layers a
//!   ring of `2 × window - 1` positions (f32); convolution histories and
//!   Gated DeltaNet states a fixed size.
//! - **Multi-token prediction head** ([`LoadOptions::mtp`], Qwen3.5's
//!   `mtp.*` tensors): its weights like the model's, the copy of the
//!   leading rows of the output projection it drafts over (in the
//!   embedding format, see [`crate::mtp::DRAFT_VOCAB`]), and the KV cache
//!   of its one full-attention layer (f32, the context length). Without
//!   the option the head is not loaded and does not count.
//! - **Activations** of a 512-token prefill batch: about
//!   `512 × (6 × hidden + 3 × intermediate)` f32 values, plus one row of
//!   logits.
//! - **Largest buffer**: the widest activation. KV caches are split into
//!   pages that fit the device's buffer limits, so they never need a buffer
//!   larger than that.
//!
//! [`TextModel::load`](crate::TextModel::load) compares the estimate with
//! [`Backend::memory_limits`](webslm_ops::Backend::memory_limits) and fails
//! with [`ModelError::InsufficientMemory`] before uploading anything.

use webslm_core::hub::format_bytes;
use webslm_core::size::product;
use webslm_core::{Checkpoint, LayerType, ModelConfig, TextConfig, WeightFormat, WeightSource};
use webslm_ops::{KvCacheOptions, KvDtype, MemoryLimits};

use crate::error::{ModelError, Result};
use crate::eviction::KvEviction;
use crate::text::{DEFAULT_CONTEXT, LoadOptions};

/// Rows of the prefill batch the activation estimate assumes.
const PREFILL_ROWS: u64 = 512;

/// Memory a model needs, in bytes (see the module docs).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MemoryEstimate {
    /// Weights in their stored formats.
    pub weights: u64,
    /// KV caches and recurrent states of one sequence at `context_length`.
    pub kv_cache: u64,
    /// What one more position adds to the KV cache (0 once KV eviction
    /// caps it below the context length).
    pub kv_per_token: u64,
    /// Activations of a prefill batch.
    pub activations: u64,
    /// The largest single buffer: the widest activation (KV caches are
    /// paged below the device's limit).
    pub largest_buffer: u64,
    /// Positions the estimate assumes.
    pub context_length: usize,
    /// The KV cache by kind of layer ([`MemoryEstimate::kv_cache`] is its
    /// total).
    pub kv: KvBreakdown,
    /// Bytes read from memory to decode one token, on average over a
    /// context filled from empty to `context_length`: every weight except
    /// the rows of an untied input embedding (one row is read per token),
    /// plus the KV cache at half the context. Decoding is bound by memory
    /// bandwidth, so `bandwidth / decode_bytes` is a ceiling on tokens per
    /// second (see [`crate::fit::decode_tokens_per_second`]).
    pub decode_bytes: u64,
}

/// The memory of a loaded model ([`TextModel::memory_report`](crate::TextModel::memory_report)).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryReport {
    /// The estimate checked before loading: weights, the KV cache of one
    /// sequence at the context length, scratch activations.
    pub estimate: MemoryEstimate,
    /// How full-attention layers store their KV caches.
    pub kv_cache: KvCacheOptions,
    /// The KV eviction budget, when eviction is on.
    pub kv_budget: Option<usize>,
    /// The backend's limits (budget, largest buffer).
    pub limits: MemoryLimits,
}

impl MemoryReport {
    /// How full-attention layers keep their positions, e.g. `"f32"`,
    /// `"int8 (128 positions in f32)"` or `"int8 (128 positions in f32),
    /// eviction past 1024 positions"`.
    pub fn describe_kv(&self) -> String {
        let mut text = match self.kv_cache.dtype {
            KvDtype::F32 => "f32".to_owned(),
            dtype @ (KvDtype::Int8 | KvDtype::Int4) => format!(
                "{dtype} ({} positions in f32)",
                self.kv_cache.residual_positions()
            ),
        };
        if let Some(budget) = self.kv_budget {
            text.push_str(&format!(", eviction past {budget} positions"));
        }
        text
    }

    /// One-line summary, e.g. `"weights 130 MB, KV cache 12 MB (int8 (128
    /// positions in f32)) for 4096 tokens, scratch 3 MB; device budget
    /// 10 GB, largest buffer 4 GB"`.
    pub fn describe(&self) -> String {
        let e = &self.estimate;
        let mut text = format!(
            "weights {}, KV cache {} ({}) for {} tokens, scratch {}",
            format_bytes(e.weights),
            format_bytes(e.kv_cache),
            self.describe_kv(),
            e.context_length,
            format_bytes(e.activations),
        );
        let limits: Vec<String> = [
            self.limits
                .budget
                .map(|b| format!("device budget {}", format_bytes(b))),
            self.limits
                .max_buffer
                .map(|b| format!("largest buffer {}", format_bytes(b))),
        ]
        .into_iter()
        .flatten()
        .collect();
        if !limits.is_empty() {
            text.push_str("; ");
            text.push_str(&limits.join(", "));
        }
        text
    }
}

/// Layers of one kind and the cache they hold.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct KvLayers {
    /// Number of layers of this kind.
    pub layers: usize,
    /// Bytes they hold together at the estimate's context length.
    pub bytes: u64,
}

/// The KV cache and recurrent states of one sequence, by kind of layer.
///
/// - full-attention layers keep keys and values for every position;
/// - sliding-window layers a ring of `2 × window - 1` positions;
/// - short-convolution layers (LFM2, LFM3) their last `kernel` inputs;
/// - linear-attention layers (Gated DeltaNet) a fixed-size state.
///
/// Everything is f32 but full-attention caches stored as int8 or int4. Unknown
/// layer types count as full attention.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct KvBreakdown {
    pub full_attention: KvLayers,
    pub sliding_attention: KvLayers,
    pub conv: KvLayers,
    pub linear_attention: KvLayers,
    /// What one more position adds (the full-attention layers).
    pub per_token: u64,
}

impl KvBreakdown {
    /// Bytes of every layer together.
    pub fn total(&self) -> u64 {
        [self.sliding_attention, self.conv, self.linear_attention]
            .iter()
            .fold(self.full_attention.bytes, |n, l| n.saturating_add(l.bytes))
    }
}

/// The KV cache of one sequence of `context` positions (see [`KvBreakdown`]).
pub fn kv_cache(text: &TextConfig, context: u64) -> KvBreakdown {
    kv_cache_with(text, context, &KvCacheOptions::default(), None)
}

/// [`kv_cache`] with full-attention caches stored as `options` says and
/// holding at most the budget of `eviction`.
pub fn kv_cache_with(
    text: &TextConfig,
    context: u64,
    options: &KvCacheOptions,
    eviction: Option<&KvEviction>,
) -> KvBreakdown {
    let (kv_heads, head_dim) = (text.num_key_value_heads, text.head_dim());
    let kv_width = product(&[kv_heads, head_dim]);
    let hidden = text.hidden_size as u64;
    let f32_per_token = 2 * kv_width * 4;
    let held = eviction.map_or(context, |policy| context.min(policy.budget as u64));
    let full_bytes = options.bytes(kv_heads, head_dim, held as usize);
    let full_per_token = match options.dtype {
        _ if held < context => 0,
        KvDtype::F32 => f32_per_token,
        KvDtype::Int8 | KvDtype::Int4 => {
            options.bytes_per_position(kv_heads, head_dim).ceil() as u64
        }
    };
    let mut kv = KvBreakdown::default();
    for layer in &text.layer_types {
        let (slot, bytes) = match layer {
            LayerType::SlidingAttention => {
                let window = text.sliding_window.map_or(context, |w| w as u64);
                (
                    &mut kv.sliding_attention,
                    f32_per_token
                        .saturating_mul(window.saturating_mul(2).saturating_sub(1).min(context)),
                )
            }
            LayerType::Conv => (
                &mut kv.conv,
                hidden * 3 * 4 * text.conv_kernel.unwrap_or(3) as u64,
            ),
            LayerType::LinearAttention => {
                let heads = text.linear_num_key_heads.unwrap_or(16) as u64;
                let dim = text.linear_key_head_dim.unwrap_or(128) as u64;
                // Value heads may be twice the key heads; the conv history
                // is small next to the state.
                (
                    &mut kv.linear_attention,
                    2 * heads * dim * dim * 4 + 4 * hidden * 4 * 4,
                )
            }
            _ => {
                kv.per_token += full_per_token;
                (&mut kv.full_attention, full_bytes)
            }
        };
        slot.layers += 1;
        slot.bytes = slot.bytes.saturating_add(bytes);
    }
    kv
}

impl MemoryEstimate {
    /// Weights, one sequence's caches and activations.
    pub fn total(&self) -> u64 {
        self.weights
            .saturating_add(self.kv_cache)
            .saturating_add(self.activations)
    }

    /// One-line summary, e.g. `"1.2 GB (weights 900 MB, KV cache 112 MB for
    /// 4096 tokens, activations 31 MB)"`.
    pub fn describe(&self) -> String {
        format!(
            "{} (weights {}, KV cache {} for {} tokens, activations {})",
            format_bytes(self.total()),
            format_bytes(self.weights),
            format_bytes(self.kv_cache),
            self.context_length,
            format_bytes(self.activations),
        )
    }

    /// Fails with [`ModelError::InsufficientMemory`] when the estimate
    /// exceeds `limits` (unknown limits pass).
    pub fn check(&self, limits: &MemoryLimits, backend: &'static str) -> Result<()> {
        if let Some(max) = limits.max_buffer
            && self.largest_buffer > max
        {
            return Err(ModelError::InsufficientMemory {
                backend,
                needed: self.largest_buffer,
                available: max,
                message: format!(
                    "{backend}: one buffer of this model takes {} at a context of {} tokens, above the device's {} limit per buffer; lower the context length",
                    format_bytes(self.largest_buffer),
                    self.context_length,
                    format_bytes(max),
                ),
            });
        }
        if let Some(budget) = limits.budget
            && self.total() > budget
        {
            let source = limits
                .budget_source
                .as_deref()
                .map(|s| format!(" ({s})"))
                .unwrap_or_default();
            return Err(ModelError::InsufficientMemory {
                backend,
                needed: self.total(),
                available: budget,
                message: format!(
                    "{backend}: the model needs about {} but the device can hold about {}{source}; try a 4-bit format, a shorter context or the CPU",
                    self.describe(),
                    format_bytes(budget),
                ),
            });
        }
        Ok(())
    }
}

/// Bytes of a `[rows, cols]` matrix stored in `format`.
pub fn matrix_bytes(rows: u64, cols: u64, format: WeightFormat) -> u64 {
    let values = rows * cols;
    match format.for_cols(cols as usize) {
        WeightFormat::F16 | WeightFormat::BF16 => values * 2,
        WeightFormat::Q8_0 => values / 32 * 34,
        WeightFormat::Q4_0 => values / 32 * 18,
        WeightFormat::Q4_1 => values / 32 * 20,
        WeightFormat::Q4_K => values / 256 * 144,
        WeightFormat::Q4_0_16 => values / 16 * 10,
        _ => values * 4,
    }
}

/// The format of the embedding and output projection for `options`.
pub(crate) fn embedding_format(options: &LoadOptions) -> WeightFormat {
    options
        .embedding_format
        .unwrap_or(match options.weight_format {
            other if other.is_4bit() => WeightFormat::Q8_0,
            other => other,
        })
}

/// Whether a tensor belongs to the vision side of a vision-language
/// checkpoint (encoder, projector or connector).
fn is_vision(name: &str) -> bool {
    ["vision", "visual", "multi_modal_projector", "connector."]
        .iter()
        .any(|part| name.contains(part))
}

/// Bytes of a vision tensor as the vision loader stores it: matrices
/// (convolution filters flattened to `[out, in]`) in `format`, position
/// tables, norms and biases in f32.
fn vision_tensor_bytes(name: &str, shape: &[usize], format: WeightFormat) -> u64 {
    let elements = product(shape);
    match shape {
        [rows, rest @ ..]
            if !rest.is_empty() && *rows > 1 && !name.contains("norm") && !name.contains("pos") =>
        {
            let cols = product(rest);
            if cols >= 16 {
                matrix_bytes(*rows as u64, cols, format)
            } else {
                elements * 4
            }
        }
        _ => elements * 4,
    }
}

/// Like [`estimate_memory`], reading `config.json` and the safetensors
/// headers from `source`.
pub async fn estimate_source<S: WeightSource>(
    source: S,
    options: &LoadOptions,
) -> Result<MemoryEstimate> {
    let config = ModelConfig::from_slice(&source.read("config.json", None).await?)?;
    let checkpoint = Checkpoint::open(source).await?;
    estimate_memory(&config, &checkpoint, options)
}

/// Estimates the memory of loading `checkpoint` with `options` (see the
/// module docs).
pub fn estimate_memory<S: WeightSource>(
    config: &ModelConfig,
    checkpoint: &Checkpoint<S>,
    options: &LoadOptions,
) -> Result<MemoryEstimate> {
    estimate_from_shapes(
        config,
        checkpoint
            .tensor_names()
            .filter_map(|name| checkpoint.tensor(name))
            .map(|info| (info.name.as_str(), info.shape.as_slice())),
        options,
    )
}

/// Like [`estimate_memory`], from the tensor names and shapes of the
/// safetensors headers (e.g. read by HTTP range requests, without the
/// weights).
pub fn estimate_from_shapes<'a>(
    config: &ModelConfig,
    tensors: impl IntoIterator<Item = (&'a str, &'a [usize])>,
    options: &LoadOptions,
) -> Result<MemoryEstimate> {
    let text = crate::family::text_config(config)?;
    let embedding = embedding_format(options);
    let vision = options.vision && crate::vision::has_vision(config);
    // Tied checkpoints may still ship `lm_head.weight`; the loader skips it.
    let tied = text.tie_word_embeddings == Some(true);
    let mut weights = 0u64;
    let mut vision_weights = 0u64;
    let mut input_embedding = 0u64;
    let mut widest_matrix = 0u64;
    let mut mtp = false;
    for (name, shape) in tensors {
        if is_vision(name) {
            if vision {
                vision_weights += vision_tensor_bytes(name, shape, embedding);
            }
            continue;
        }
        // The multi-token prediction head loads only when asked.
        if name.contains("mtp.") {
            if !options.mtp {
                continue;
            }
            mtp |= name.ends_with(crate::mtp::MTP_FC);
        }
        if tied && name.starts_with("lm_head") {
            continue;
        }
        let elements = product(shape);
        weights += match *shape {
            [rows, cols] if name.contains("embed_tokens") || name.starts_with("lm_head") => {
                let bytes = matrix_bytes(rows as u64, cols as u64, embedding);
                if !tied && name.contains("embed_tokens") {
                    input_embedding += bytes;
                }
                bytes
            }
            [rows, cols] if rows > 1 && cols >= 16 && !name.contains("norm") => {
                widest_matrix = widest_matrix.max(rows as u64);
                matrix_bytes(rows as u64, cols as u64, options.weight_format)
            }
            _ => elements * 4,
        };
    }

    let context = options.context_length.unwrap_or_else(|| {
        text.max_position_embeddings
            .map_or(DEFAULT_CONTEXT, |max| max.min(DEFAULT_CONTEXT))
    }) as u64;
    let kv = kv_cache_with(
        &text,
        context,
        &options.kv_cache,
        options.kv_eviction.as_ref(),
    );
    // The MTP head drafts over a copy of the leading rows of the output
    // projection, and has a cache: one f32 full-attention layer.
    if mtp
        && let Some(vocab) = text.vocab_size
        && vocab > crate::mtp::DRAFT_VOCAB
    {
        weights += matrix_bytes(
            crate::mtp::DRAFT_VOCAB as u64,
            text.hidden_size as u64,
            embedding,
        );
    }
    let mtp_per_token = if mtp {
        2 * product(&[text.num_key_value_heads, text.head_dim()]) * 4
    } else {
        0
    };
    let hidden = text.hidden_size as u64;
    let intermediate = text.intermediate_size.map_or(4 * hidden, |i| i as u64);
    let vocab = text.vocab_size.map_or(0, |v| v as u64);
    let rows = PREFILL_ROWS.min(context.max(1));
    let activations = rows * (6 * hidden + 3 * intermediate) * 4 + vocab * 4;
    let largest_buffer = (rows * 2 * intermediate * 4).max(rows * widest_matrix.max(hidden) * 4);
    let mtp_kv = mtp_per_token.saturating_mul(context);
    let kv_cache = kv.total().saturating_add(mtp_kv);
    // The full-attention caches at half the context, on average.
    let decode_bytes = (weights - input_embedding)
        .saturating_add(kv_cache - kv.full_attention.bytes / 2 - mtp_kv / 2);
    Ok(MemoryEstimate {
        weights: weights + vision_weights,
        kv_cache,
        kv_per_token: kv.per_token + mtp_per_token,
        activations,
        largest_buffer,
        context_length: context as usize,
        kv,
        decode_bytes,
    })
}

#[cfg(test)]
mod tests {
    use pollster::block_on;

    use super::*;
    use crate::tests::llama_checkpoint;

    /// A context no memory holds is refused, not wrapped to a small size.
    #[test]
    fn a_context_beyond_64_bits_does_not_fit() {
        let config = ModelConfig::from_slice(&llama_checkpoint().0["config.json"]).unwrap();
        for context in [usize::MAX / 2, usize::MAX] {
            let options = LoadOptions {
                context_length: Some(context),
                ..LoadOptions::default()
            };
            let estimate = estimate_from_shapes(&config, [], &options).unwrap();
            assert!(estimate.total() >= 1 << 39, "{context}");
            assert!(estimate.decode_bytes >= 1 << 38, "{context}");
            let limits = MemoryLimits {
                budget: Some(1 << 36),
                ..MemoryLimits::default()
            };
            assert!(estimate.check(&limits, "cpu").is_err(), "{context}");
        }
    }

    #[test]
    fn matrix_sizes_follow_the_format() {
        assert_eq!(matrix_bytes(2, 64, WeightFormat::F32), 512);
        assert_eq!(matrix_bytes(2, 64, WeightFormat::BF16), 256);
        assert_eq!(matrix_bytes(2, 64, WeightFormat::Q8_0), 4 * 34);
        assert_eq!(matrix_bytes(2, 64, WeightFormat::Q4), 8 * 10);
        // Not a whole number of blocks: stored in f32.
        assert_eq!(matrix_bytes(1, 40, WeightFormat::Q8_0), 160);
    }

    #[test]
    fn estimates_and_checks_a_checkpoint() {
        let source = llama_checkpoint();
        let options = LoadOptions {
            context_length: Some(64),
            ..LoadOptions::default()
        };
        let q8 = block_on(estimate_source(&source, &options)).unwrap();
        let f32 = block_on(estimate_source(
            &source,
            &LoadOptions {
                weight_format: WeightFormat::F32,
                ..options.clone()
            },
        ))
        .unwrap();
        assert!(q8.weights > 0 && q8.weights < f32.weights, "{q8:?} {f32:?}");
        assert_eq!(q8.context_length, 64);
        assert_eq!(q8.kv_cache, q8.kv_per_token * 64);
        assert!(q8.total() > q8.weights);
        assert!(q8.describe().contains("64 tokens"));

        assert!(q8.check(&MemoryLimits::default(), "cpu").is_ok());
        let tight = MemoryLimits {
            budget: Some(q8.total() - 1),
            budget_source: Some("a test".to_owned()),
            max_buffer: None,
        };
        match q8.check(&tight, "webgpu") {
            Err(ModelError::InsufficientMemory {
                backend, message, ..
            }) => {
                assert_eq!(backend, "webgpu");
                assert!(message.contains("a test"), "{message}");
            }
            other => panic!("{other:?}"),
        }
        let small_buffers = MemoryLimits {
            max_buffer: Some(q8.largest_buffer - 1),
            ..MemoryLimits::default()
        };
        assert!(q8.check(&small_buffers, "webgpu").is_err());
    }

    #[test]
    fn shapes_give_the_checkpoint_estimate() {
        let source = llama_checkpoint();
        let options = LoadOptions {
            context_length: Some(64),
            ..LoadOptions::default()
        };
        let config =
            ModelConfig::from_slice(&block_on(source.read("config.json", None)).unwrap()).unwrap();
        let checkpoint = block_on(Checkpoint::open(&source)).unwrap();
        let estimate = estimate_memory(&config, &checkpoint, &options).unwrap();
        let shapes: Vec<(String, Vec<usize>)> = checkpoint
            .tensor_names()
            .map(|n| (n.to_owned(), checkpoint.tensor(n).unwrap().shape.clone()))
            .collect();
        let from_shapes = estimate_from_shapes(
            &config,
            shapes.iter().map(|(n, s)| (n.as_str(), s.as_slice())),
            &options,
        )
        .unwrap();
        assert_eq!(estimate, from_shapes);
        // Tied embeddings: the head reads the whole matrix every token.
        assert_eq!(
            estimate.decode_bytes,
            estimate.weights + estimate.kv_cache / 2
        );
        assert_eq!(estimate.kv.full_attention.layers, 2);
        assert_eq!(estimate.kv.total(), estimate.kv_cache);
    }

    #[test]
    fn kv_cache_by_layer_type() {
        let config = ModelConfig::from_json(
            r#"{"model_type": "lfm3", "hidden_size": 64, "num_hidden_layers": 5,
                "num_attention_heads": 4, "num_key_value_heads": 1, "head_dim": 32,
                "layer_types": ["conv", "sliding_attention", "full_attention",
                                "linear_attention", "full_attention"],
                "sliding_window": 16, "conv_L_cache": 7,
                "linear_num_key_heads": 2, "linear_key_head_dim": 8}"#,
        )
        .unwrap();
        let text = config.text().unwrap();
        let kv = kv_cache(&text, 1000);
        // 2 (K and V) x 32 (one KV head of 32) x 4 bytes per position.
        assert_eq!(kv.per_token, 2 * 2 * 32 * 4);
        assert_eq!(kv.full_attention.layers, 2);
        assert_eq!(kv.full_attention.bytes, kv.per_token * 1000);
        // A ring of 2 x 16 - 1 positions.
        assert_eq!(kv.sliding_attention.bytes, 2 * 32 * 4 * 31);
        assert_eq!(kv.conv.bytes, 64 * 3 * 4 * 7);
        assert_eq!(
            kv.linear_attention.bytes,
            2 * 2 * 8 * 8 * 4 + 4 * 64 * 4 * 4
        );
        // Below the window, the ring holds the context.
        assert_eq!(kv_cache(&text, 10).sliding_attention.bytes, 2 * 32 * 4 * 10);

        // Int8: per position 2 x 32 codes, 32 x 8 / 32 bytes of key scales
        // and 8 bytes of value scales; 992 positions quantized, a ring of
        // one group in f32.
        let int8 = KvCacheOptions {
            dtype: KvDtype::Int8,
            residual: 0,
        };
        let kv8 = kv_cache_with(&text, 1000, &int8, None);
        assert_eq!(kv8.per_token, 2 * 80);
        assert_eq!(kv8.full_attention.bytes, 2 * (80 * 992 + 32 * 2 * 32 * 4));
        assert_eq!(kv8.sliding_attention, kv.sliding_attention);
        // Int4: per position 2 x 16 bytes of codes, 32 x 4 / 32 bytes of
        // key scales and a value scale pair (4 bytes).
        let int4 = KvCacheOptions {
            dtype: KvDtype::Int4,
            residual: 0,
        };
        let kv4 = kv_cache_with(&text, 1000, &int4, None);
        assert_eq!(kv4.per_token, 2 * 40);
        assert_eq!(kv4.full_attention.bytes, 2 * (40 * 992 + 32 * 2 * 32 * 4));
        // Eviction caps the full-attention caches at the budget.
        let policy = KvEviction::new(100);
        let capped = kv_cache_with(&text, 1000, &KvCacheOptions::default(), Some(&policy));
        assert_eq!(capped.per_token, 0);
        assert_eq!(capped.full_attention.bytes, 2 * 2 * 32 * 4 * 100);
        let short = kv_cache_with(&text, 50, &KvCacheOptions::default(), Some(&policy));
        assert_eq!(short, kv_cache(&text, 50));
    }

    /// The cases of `fixtures/memory/estimates.json`, which the TypeScript
    /// port checks too (`WEBSLM_UPDATE_FIXTURES=1` rewrites the expected
    /// values).
    #[test]
    fn shared_fixture() {
        const PATH: &str = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../fixtures/memory/estimates.json"
        );
        let mut doc: serde_json::Value =
            serde_json::from_str(include_str!("../../../fixtures/memory/estimates.json")).unwrap();
        let update = std::env::var("WEBSLM_UPDATE_FIXTURES").is_ok_and(|v| v == "1");
        let mut checked = 0;
        for model in doc["models"].as_array_mut().unwrap() {
            let name = model["name"].as_str().unwrap().to_owned();
            let config = ModelConfig::from_json(&model["config"].to_string()).unwrap();
            let shapes: Vec<(String, Vec<usize>)> =
                serde_json::from_value(model["tensors"].clone()).unwrap();
            for case in model["cases"].as_array_mut().unwrap() {
                let options = LoadOptions {
                    weight_format: case["quant"].as_str().unwrap().parse().unwrap(),
                    context_length: case["contextLength"].as_u64().map(|n| n as usize),
                    vision: case["vision"].as_bool().unwrap_or(true),
                    kv_cache: KvCacheOptions {
                        dtype: case["kvCache"].as_str().unwrap_or("f32").parse().unwrap(),
                        ..KvCacheOptions::default()
                    },
                    kv_eviction: case["kvBudget"]
                        .as_u64()
                        .map(|budget| KvEviction::new(budget as usize)),
                    mtp: case["mtp"].as_bool().unwrap_or(false),
                    ..LoadOptions::default()
                };
                let e = estimate_from_shapes(
                    &config,
                    shapes.iter().map(|(n, s)| (n.as_str(), s.as_slice())),
                    &options,
                )
                .unwrap();
                let actual = serde_json::json!({
                    "weights": e.weights,
                    "kvCache": e.kv_cache,
                    "kvPerToken": e.kv_per_token,
                    "activations": e.activations,
                    "largestBuffer": e.largest_buffer,
                    "contextLength": e.context_length,
                    "decodeBytes": e.decode_bytes,
                });
                if update {
                    case["expected"] = actual;
                } else {
                    assert_eq!(case["expected"], actual, "{name} {case}");
                }
                checked += 1;
            }
        }
        if update {
            let text = serde_json::to_string_pretty(&doc).unwrap();
            std::fs::write(PATH, text + "\n").unwrap();
        }
        assert!(checked >= 15);
    }

    /// A GPU with a tiny budget refuses the model before uploading it
    /// (native only: the wasm32 test builds have no GPU backend).
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn gpu_loads_fail_early_with_a_low_budget() {
        use webslm_gpu::{GpuBackend, GpuOptions};
        let gpu = match block_on(GpuBackend::with_options(&GpuOptions {
            memory_budget: Some(4096),
            ..GpuOptions::default()
        })) {
            Ok(gpu) => gpu,
            Err(e) => {
                eprintln!("SKIPPED: no GPU ({e})");
                return;
            }
        };
        let error = block_on(crate::LanguageModel::load(
            &llama_checkpoint(),
            gpu.clone(),
            &LoadOptions::default(),
        ))
        .err()
        .expect("the model does not fit 4 KiB");
        assert!(
            matches!(
                &error,
                ModelError::InsufficientMemory {
                    backend: "webgpu",
                    available: 4096,
                    ..
                }
            ),
            "{error}"
        );
        assert!(error.to_string().contains("configured GPU memory budget"));
        // Nothing was uploaded: the device is still fine.
        assert!(gpu.device_error().is_none());
    }
}
