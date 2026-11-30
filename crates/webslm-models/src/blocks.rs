//! Reusable layers, generic over the backend: linear projections, RMSNorm,
//! attention, LFM2 short convolution, SwiGLU MLP and the pre-norm decoder
//! layer that combines them.
//!
//! Each block is loaded from tensor names and takes every size from the
//! safetensors header, never from `config.json`.

// Adapted from huggingface/candle (candle-transformers/src/models/lfm2.rs,
// qwen3.rs and llama.rs), licensed under MIT OR Apache-2.0. See
// THIRD_PARTY.md.

use webslm_core::checkpoint::Checkpoint;
use webslm_core::{TensorTransform, WeightFormat, WeightSource};
use webslm_ops::{AttentionParams, Backend, Rope};

use crate::error::{ModelError, Result, backend};

/// Reads tensors from a checkpoint and uploads them to a backend.
///
/// Weight matrices go through the per-tensor pipeline of
/// [`Checkpoint::read_weight_with`]: fetch, optional f32 transform (LoRA),
/// conversion to `format`, then upload.
pub(crate) struct Loader<'a, S, B> {
    pub checkpoint: &'a Checkpoint<S>,
    pub backend: &'a B,
    pub format: WeightFormat,
    pub transform: Option<&'a dyn TensorTransform>,
}

impl<S, B> Clone for Loader<'_, S, B> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<S, B> Copy for Loader<'_, S, B> {}

impl<S: WeightSource, B: Backend> Loader<'_, S, B> {
    /// Whether the checkpoint has `name`.
    pub fn has(&self, name: &str) -> bool {
        self.checkpoint.contains(name)
    }

    /// Shape of tensor `name`.
    pub fn shape(&self, name: &str) -> Result<Vec<usize>> {
        Ok(self.checkpoint.require(name)?.shape.clone())
    }

    /// A weight matrix, converted to the load format (F32 when the backend
    /// cannot store that format).
    pub async fn weight(&self, name: &str) -> Result<B::Weight> {
        let format = if self.backend.supports_format(self.format) {
            self.format
        } else {
            WeightFormat::F32
        };
        let host = self
            .checkpoint
            .read_weight_with(name, format, self.transform)
            .await?;
        self.backend.upload_weight(host).map_err(backend)
    }

    /// A small f32 parameter as a `[rows, cols]` tensor; the tensor's total
    /// size must be `rows * cols`.
    pub async fn tensor(&self, name: &str, rows: usize, cols: usize) -> Result<B::Tensor> {
        let values = self.checkpoint.read_f32(name).await?;
        if values.len() != rows * cols {
            return Err(ModelError::Weights(format!(
                "`{name}` has {} values, expected {rows}x{cols}",
                values.len()
            )));
        }
        self.backend.tensor(&values, [rows, cols]).map_err(backend)
    }

    /// A 1-D parameter (norm weight, bias) as a `[1, n]` tensor.
    pub async fn vector(&self, name: &str) -> Result<B::Tensor> {
        let n = self.checkpoint.require(name)?.num_elements();
        self.tensor(name, 1, n).await
    }

    /// Like [`Loader::vector`] when `name` exists.
    pub async fn optional_vector(&self, name: &str) -> Result<Option<B::Tensor>> {
        if self.has(name) {
            Ok(Some(self.vector(name).await?))
        } else {
            Ok(None)
        }
    }
}

/// `y = x·Wᵀ + b`.
pub struct Linear<B: Backend> {
    weight: B::Weight,
    bias: Option<B::Tensor>,
    out_features: usize,
    in_features: usize,
}

impl<B: Backend> Linear<B> {
    /// Loads `{prefix}.weight` and, when present, `{prefix}.bias`.
    pub(crate) async fn load<S: WeightSource>(
        loader: &Loader<'_, S, B>,
        prefix: &str,
    ) -> Result<Self> {
        let name = format!("{prefix}.weight");
        let shape = loader.shape(&name)?;
        let [out_features, in_features] = shape[..] else {
            return Err(ModelError::Weights(format!(
                "`{name}` has shape {shape:?}, expected 2-D"
            )));
        };
        Ok(Self {
            weight: loader.weight(&name).await?,
            bias: loader.optional_vector(&format!("{prefix}.bias")).await?,
            out_features,
            in_features,
        })
    }

    /// Output size.
    pub fn out_features(&self) -> usize {
        self.out_features
    }

    /// Input size.
    pub fn in_features(&self) -> usize {
        self.in_features
    }

    /// The weight handle.
    pub fn weight(&self) -> &B::Weight {
        &self.weight
    }

    pub(crate) fn forward(&self, b: &B, x: &B::Tensor) -> Result<B::Tensor> {
        let y = b.matmul(x, &self.weight).map_err(backend)?;
        match &self.bias {
            Some(bias) => b.add(&y, bias).map_err(backend),
            None => Ok(y),
        }
    }
}

/// RMSNorm over the whole row, or per head when the weight is head-sized.
pub struct RmsNorm<B: Backend> {
    weight: B::Tensor,
    eps: f32,
    unit_offset: bool,
}

impl<B: Backend> RmsNorm<B> {
    pub(crate) async fn load<S: WeightSource>(
        loader: &Loader<'_, S, B>,
        name: &str,
        eps: f64,
    ) -> Result<Self> {
        Ok(Self {
            weight: loader.vector(name).await?,
            eps: eps as f32,
            unit_offset: false,
        })
    }

    pub(crate) fn forward(&self, b: &B, x: &B::Tensor) -> Result<B::Tensor> {
        b.rms_norm(x, &self.weight, self.eps, self.unit_offset)
            .map_err(backend)
    }
}

/// Tensor names of an attention block, relative to the layer prefix.
pub(crate) struct AttentionNames {
    pub q: &'static str,
    pub k: &'static str,
    pub v: &'static str,
    pub o: &'static str,
    pub q_norm: &'static str,
    pub k_norm: &'static str,
}

/// Grouped-query causal self-attention with optional per-head q/k RMSNorm
/// (Qwen3, LFM2), optional projection biases (Qwen2) and an optional sliding
/// window.
pub struct Attention<B: Backend> {
    q_proj: Linear<B>,
    k_proj: Linear<B>,
    v_proj: Linear<B>,
    o_proj: Linear<B>,
    q_norm: Option<RmsNorm<B>>,
    k_norm: Option<RmsNorm<B>>,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    rope: Rope,
    sliding_window: Option<usize>,
}

/// Settings shared by the attention layers of a model.
pub(crate) struct AttentionConfig {
    /// `head_dim` from the config (or `hidden / heads`), used when no q/k
    /// norm weight gives it.
    pub head_dim: usize,
    pub norm_eps: f64,
    pub rope: webslm_core::RopeConfig,
}

impl<B: Backend> Attention<B> {
    pub(crate) async fn load<S: WeightSource>(
        loader: &Loader<'_, S, B>,
        prefix: &str,
        names: &AttentionNames,
        config: &AttentionConfig,
        sliding_window: Option<usize>,
    ) -> Result<Self> {
        let q_proj = Linear::load(loader, &format!("{prefix}.{}", names.q)).await?;
        let k_proj = Linear::load(loader, &format!("{prefix}.{}", names.k)).await?;
        let v_proj = Linear::load(loader, &format!("{prefix}.{}", names.v)).await?;
        let o_proj = Linear::load(loader, &format!("{prefix}.{}", names.o)).await?;
        let q_norm_name = format!("{prefix}.{}.weight", names.q_norm);
        let k_norm_name = format!("{prefix}.{}.weight", names.k_norm);
        let (q_norm, k_norm) = if loader.has(&q_norm_name) && loader.has(&k_norm_name) {
            (
                Some(RmsNorm::load(loader, &q_norm_name, config.norm_eps).await?),
                Some(RmsNorm::load(loader, &k_norm_name, config.norm_eps).await?),
            )
        } else {
            (None, None)
        };

        // The per-head norm weight is the most reliable source of head_dim.
        let head_dim = if loader.has(&q_norm_name) {
            loader.checkpoint.require(&q_norm_name)?.num_elements()
        } else {
            config.head_dim
        };
        let heads = |proj: &Linear<B>, what: &str| {
            if head_dim == 0 || !proj.out_features().is_multiple_of(head_dim) {
                Err(ModelError::Weights(format!(
                    "{prefix}: {what} projection of {} is not a multiple of head_dim {head_dim}",
                    proj.out_features()
                )))
            } else {
                Ok(proj.out_features() / head_dim)
            }
        };
        let num_heads = heads(&q_proj, "query")?;
        let num_kv_heads = heads(&k_proj, "key")?;
        if num_kv_heads == 0
            || !num_heads.is_multiple_of(num_kv_heads)
            || v_proj.out_features() != k_proj.out_features()
        {
            return Err(ModelError::Weights(format!(
                "{prefix}: {num_heads} query heads cannot share {num_kv_heads} key/value heads"
            )));
        }
        if o_proj.in_features() != num_heads * head_dim {
            return Err(ModelError::Weights(format!(
                "{prefix}: output projection expects {} inputs, attention yields {}",
                o_proj.in_features(),
                num_heads * head_dim
            )));
        }
        let rope = Rope {
            head_dim,
            rotary_dim: config.rope.rotary_dim(head_dim),
            inv_freq: config.rope.inv_freq(head_dim),
            attention_scaling: 1.0,
        };
        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
            num_heads,
            num_kv_heads,
            head_dim,
            rope,
            sliding_window,
        })
    }

    /// Number of key/value heads.
    pub fn num_kv_heads(&self) -> usize {
        self.num_kv_heads
    }

    /// Size of one head.
    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    pub(crate) fn forward(
        &self,
        b: &B,
        x: &B::Tensor,
        cache: &mut B::KvCache,
        positions: &[u32],
        start_pos: usize,
    ) -> Result<B::Tensor> {
        let mut q = self.q_proj.forward(b, x)?;
        let mut k = self.k_proj.forward(b, x)?;
        let v = self.v_proj.forward(b, x)?;
        if let (Some(qn), Some(kn)) = (&self.q_norm, &self.k_norm) {
            q = qn.forward(b, &q)?;
            k = kn.forward(b, &k)?;
        }
        let q = b.rope(&q, positions, &self.rope).map_err(backend)?;
        let k = b.rope(&k, positions, &self.rope).map_err(backend)?;
        b.kv_append(cache, &k, &v).map_err(backend)?;
        let params = AttentionParams {
            num_heads: self.num_heads,
            num_kv_heads: self.num_kv_heads,
            head_dim: self.head_dim,
            scale: 1.0 / (self.head_dim as f32).sqrt(),
            start_pos,
            sliding_window: self.sliding_window,
        };
        let y = b.attention(&q, cache, &params).map_err(backend)?;
        self.o_proj.forward(b, &y)
    }
}

/// LFM2 gated short convolution:
/// `out_proj(C ⊙ conv(B ⊙ x))` with `[B, C, x] = in_proj(input)`.
pub struct ShortConv<B: Backend> {
    in_proj: Linear<B>,
    out_proj: Linear<B>,
    /// `[channels, kernel]`.
    conv_weight: B::Tensor,
    conv_bias: Option<B::Tensor>,
    channels: usize,
    kernel: usize,
}

impl<B: Backend> ShortConv<B> {
    pub(crate) async fn load<S: WeightSource>(
        loader: &Loader<'_, S, B>,
        prefix: &str,
    ) -> Result<Self> {
        let in_proj = Linear::load(loader, &format!("{prefix}.in_proj")).await?;
        let out_proj = Linear::load(loader, &format!("{prefix}.out_proj")).await?;
        let conv_name = format!("{prefix}.conv.weight");
        // Stored as Conv1d weights: [channels, 1, kernel].
        let shape = loader.shape(&conv_name)?;
        let (channels, kernel) = match shape[..] {
            [c, 1, k] | [c, k] => (c, k),
            _ => {
                return Err(ModelError::Weights(format!(
                    "`{conv_name}` has shape {shape:?}, expected [channels, 1, kernel]"
                )));
            }
        };
        if in_proj.out_features() != 3 * channels || out_proj.in_features() != channels {
            return Err(ModelError::Weights(format!(
                "{prefix}: in_proj yields {} values and out_proj takes {}, conv has {channels} channels",
                in_proj.out_features(),
                out_proj.in_features()
            )));
        }
        Ok(Self {
            conv_weight: loader.tensor(&conv_name, channels, kernel).await?,
            conv_bias: loader
                .optional_vector(&format!("{prefix}.conv.bias"))
                .await?,
            in_proj,
            out_proj,
            channels,
            kernel,
        })
    }

    /// Number of channels.
    pub fn channels(&self) -> usize {
        self.channels
    }

    /// Kernel size.
    pub fn kernel(&self) -> usize {
        self.kernel
    }

    pub(crate) fn forward(
        &self,
        b: &B,
        x: &B::Tensor,
        state: &mut B::ConvState,
    ) -> Result<B::Tensor> {
        let bcx = self.in_proj.forward(b, x)?;
        let c = self.channels;
        let parts = b.split_cols(&bcx, &[c, c, c]).map_err(backend)?;
        let [gate_b, gate_c, input] = <[_; 3]>::try_from(parts)
            .map_err(|_| ModelError::Weights("split did not yield three parts".to_owned()))?;
        let bx = b.mul(&gate_b, &input).map_err(backend)?;
        let conv = b
            .causal_conv1d(&bx, &self.conv_weight, self.conv_bias.as_ref(), state)
            .map_err(backend)?;
        let y = b.mul(&gate_c, &conv).map_err(backend)?;
        self.out_proj.forward(b, &y)
    }
}

/// SwiGLU feed-forward: `down(silu(gate(x)) ⊙ up(x))`.
pub struct Mlp<B: Backend> {
    gate: Linear<B>,
    up: Linear<B>,
    down: Linear<B>,
}

impl<B: Backend> Mlp<B> {
    pub(crate) async fn load<S: WeightSource>(
        loader: &Loader<'_, S, B>,
        prefix: &str,
        [gate, up, down]: [&str; 3],
    ) -> Result<Self> {
        let gate = Linear::load(loader, &format!("{prefix}.{gate}")).await?;
        let up = Linear::load(loader, &format!("{prefix}.{up}")).await?;
        let down = Linear::load(loader, &format!("{prefix}.{down}")).await?;
        if gate.out_features() != up.out_features() || down.in_features() != gate.out_features() {
            return Err(ModelError::Weights(format!(
                "{prefix}: gate {}, up {} and down {} widths disagree",
                gate.out_features(),
                up.out_features(),
                down.in_features()
            )));
        }
        Ok(Self { gate, up, down })
    }

    /// Hidden width, as found in the weights.
    pub fn intermediate_size(&self) -> usize {
        self.gate.out_features()
    }

    pub(crate) fn forward(&self, b: &B, x: &B::Tensor) -> Result<B::Tensor> {
        let gate = self.gate.forward(b, x)?;
        let up = self.up.forward(b, x)?;
        let h = b.swiglu(&gate, &up).map_err(backend)?;
        self.down.forward(b, &h)
    }
}

/// The token-mixing part of a decoder layer.
pub enum Mixer<B: Backend> {
    Attention(Attention<B>),
    ShortConv(ShortConv<B>),
}

/// Per-layer inference state matching a [`Mixer`].
pub enum LayerState<B: Backend> {
    Attention(B::KvCache),
    Conv(B::ConvState),
}

/// Pre-norm decoder layer:
/// `h = x + mixer(norm(x))`, `out = h + mlp(norm(h))`.
pub struct DecoderLayer<B: Backend> {
    pub(crate) mixer_norm: RmsNorm<B>,
    pub(crate) mixer: Mixer<B>,
    pub(crate) mlp_norm: RmsNorm<B>,
    pub(crate) mlp: Mlp<B>,
}

impl<B: Backend> DecoderLayer<B> {
    /// The token mixer.
    pub fn mixer(&self) -> &Mixer<B> {
        &self.mixer
    }

    /// The feed-forward block.
    pub fn mlp(&self) -> &Mlp<B> {
        &self.mlp
    }

    /// A fresh state for this layer.
    pub(crate) fn new_state(&self, b: &B, capacity: usize) -> Result<LayerState<B>> {
        Ok(match &self.mixer {
            Mixer::Attention(attn) => LayerState::Attention(
                b.kv_cache(attn.num_kv_heads(), attn.head_dim(), capacity)
                    .map_err(backend)?,
            ),
            Mixer::ShortConv(conv) => LayerState::Conv(
                b.conv_state(conv.channels(), conv.kernel())
                    .map_err(backend)?,
            ),
        })
    }

    pub(crate) fn forward(
        &self,
        b: &B,
        x: &B::Tensor,
        state: &mut LayerState<B>,
        positions: &[u32],
        start_pos: usize,
    ) -> Result<B::Tensor> {
        let normed = self.mixer_norm.forward(b, x)?;
        let mixed = match (&self.mixer, state) {
            (Mixer::Attention(attn), LayerState::Attention(cache)) => {
                attn.forward(b, &normed, cache, positions, start_pos)?
            }
            (Mixer::ShortConv(conv), LayerState::Conv(conv_state)) => {
                conv.forward(b, &normed, conv_state)?
            }
            _ => {
                return Err(ModelError::State(
                    "layer state does not match the layer kind".to_owned(),
                ));
            }
        };
        let h = b.add(x, &mixed).map_err(backend)?;
        let normed = self.mlp_norm.forward(b, &h)?;
        let out = self.mlp.forward(b, &normed)?;
        b.add(&h, &out).map_err(backend)
    }
}
