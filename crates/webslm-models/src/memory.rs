//! Memory a model needs, estimated before loading from `config.json` and
//! the safetensors headers (no weights are read).
//!
//! - **Weights**: every tensor the loader keeps, in the format it will be
//!   stored in (matrices in the load format, the embedding and output
//!   projection in the embedding format, norms and filters in f32).
//! - **KV cache** of one sequence at the context length: full-attention
//!   layers keep keys and values for every position (f32); sliding-window
//!   layers a ring of `2 × window - 1` positions; convolution histories and
//!   Gated DeltaNet states a fixed size.
//! - **Activations** of a 512-token prefill batch: about
//!   `512 × (6 × hidden + 3 × intermediate)` f32 values, plus one row of
//!   logits.
//!
//! [`TextModel::load`](crate::TextModel::load) compares the estimate with
//! [`Backend::memory_limits`](webslm_ops::Backend::memory_limits) and fails
//! with [`ModelError::InsufficientMemory`] before uploading anything.

use webslm_core::hub::format_bytes;
use webslm_core::{Checkpoint, LayerType, ModelConfig, WeightFormat, WeightSource};
use webslm_ops::MemoryLimits;

use crate::error::{ModelError, Result};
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
    /// What one more position adds to the KV cache.
    pub kv_per_token: u64,
    /// Activations of a prefill batch.
    pub activations: u64,
    /// The largest single buffer (a full-attention layer's keys at the
    /// context length, or the widest activation).
    pub largest_buffer: u64,
    /// Positions the estimate assumes.
    pub context_length: usize,
}

impl MemoryEstimate {
    /// Weights, one sequence's caches and activations.
    pub fn total(&self) -> u64 {
        self.weights + self.kv_cache + self.activations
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

/// Whether a tensor belongs to a part of the checkpoint the text model does
/// not load (vision tower, projector).
fn is_skipped(name: &str) -> bool {
    ["vision", "visual", "multi_modal_projector", "mtp."]
        .iter()
        .any(|part| name.contains(part))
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
    let text = config.text()?;
    let embedding = embedding_format(options);
    // Tied checkpoints may still ship `lm_head.weight`; the loader skips it.
    let tied = text.tie_word_embeddings == Some(true);
    let mut weights = 0u64;
    let mut widest_matrix = 0u64;
    for name in checkpoint.tensor_names() {
        let Some(info) = checkpoint.tensor(name) else {
            continue;
        };
        if is_skipped(name) || (tied && name.starts_with("lm_head")) {
            continue;
        }
        let elements = info.num_elements() as u64;
        weights += match info.shape[..] {
            [rows, cols] if name.contains("embed_tokens") || name.starts_with("lm_head") => {
                matrix_bytes(rows as u64, cols as u64, embedding)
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
    let kv_width = (text.num_key_value_heads * text.head_dim()) as u64;
    let hidden = text.hidden_size as u64;
    let mut kv_per_token = 0u64;
    let mut kv_fixed = 0u64;
    for layer in &text.layer_types {
        match layer {
            LayerType::SlidingAttention => {
                let window = text.sliding_window.map_or(context, |w| w as u64);
                kv_fixed += 2 * kv_width * 4 * (2 * window).saturating_sub(1).min(context);
            }
            LayerType::Conv => {
                kv_fixed += hidden * 3 * 4 * text.conv_kernel.unwrap_or(3) as u64;
            }
            LayerType::LinearAttention => {
                let heads = text.linear_num_key_heads.unwrap_or(16) as u64;
                let dim = text.linear_key_head_dim.unwrap_or(128) as u64;
                // Value heads may be twice the key heads; the conv history
                // is small next to the state.
                kv_fixed += 2 * heads * dim * dim * 4 + 4 * hidden * 4 * 4;
            }
            _ => kv_per_token += 2 * kv_width * 4,
        }
    }
    let kv_cache = kv_per_token * context + kv_fixed;
    let intermediate = text.intermediate_size.map_or(4 * hidden, |i| i as u64);
    let vocab = text.vocab_size.map_or(0, |v| v as u64);
    let rows = PREFILL_ROWS.min(context.max(1));
    let activations = rows * (6 * hidden + 3 * intermediate) * 4 + vocab * 4;
    let largest_buffer = (context * kv_width * 4)
        .max(rows * 2 * intermediate * 4)
        .max(rows * widest_matrix.max(hidden) * 4);
    Ok(MemoryEstimate {
        weights,
        kv_cache,
        kv_per_token,
        activations,
        largest_buffer,
        context_length: context as usize,
    })
}

#[cfg(test)]
mod tests {
    use pollster::block_on;

    use super::*;
    use crate::tests::llama_checkpoint;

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
