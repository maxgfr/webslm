//! Reusable layers, generic over the backend: linear projections, RMSNorm,
//! attention, LFM2 short convolution, SwiGLU MLP and the pre-norm decoder
//! layer that combines them.
//!
//! Each block is loaded from tensor names and takes every size from the
//! safetensors header, never from `config.json`.
//!
//! Projections that read the same input are stored as one matrix (query,
//! key and value; gate and up), and each block takes the norm that
//! precedes it and returns its residual sum, so backends can fuse the norm
//! into the first projection and the residual add into the last one
//! ([`Backend::rms_norm_matmul`], [`Backend::matmul_add`]). With the
//! default (unfused) implementations the results are the same as separate
//! ops.

// Adapted from huggingface/candle (candle-transformers/src/models/lfm2.rs,
// qwen3.rs and llama.rs), licensed under MIT OR Apache-2.0. See
// THIRD_PARTY.md.

use std::cell::{Ref, RefCell};

use webslm_core::checkpoint::Checkpoint;
use webslm_core::{HostWeight, TensorTransform, WeightFormat, WeightSource};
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
        let host = self.host_weight(name).await?;
        self.backend.upload_weight(host).map_err(backend)
    }

    /// The format weights are stored in: the load format, or F32 when the
    /// backend cannot store it.
    pub fn stored_format(&self) -> WeightFormat {
        if self.backend.supports_format(self.format) {
            self.format
        } else {
            WeightFormat::F32
        }
    }

    /// A weight matrix in host memory, converted like [`Loader::weight`].
    async fn host_weight(&self, name: &str) -> Result<HostWeight> {
        Ok(self
            .checkpoint
            .read_weight_with(name, self.stored_format(), self.transform)
            .await?)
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

/// One checkpoint matrix of a [`Linear`] (several when projections are
/// stacked).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LinearPart {
    /// Module name, e.g. `model.layers.0.self_attn.q_proj` (the weight is
    /// `<name>.weight` in the checkpoint).
    pub name: String,
    /// Rows this part contributes.
    pub out_features: usize,
}

/// `y = x·Wᵀ + b`.
///
/// The weight sits in a `RefCell` so a LoRA adapter can be merged or
/// removed while sessions share the model (see
/// [`TextModel::apply_adapter`](crate::TextModel::apply_adapter)); it is
/// only borrowed for the duration of one op.
pub struct Linear<B: Backend> {
    weight: RefCell<B::Weight>,
    bias: Option<B::Tensor>,
    out_features: usize,
    in_features: usize,
    /// The checkpoint matrices stacked into the weight, in row order.
    parts: Vec<LinearPart>,
    /// Format the weight is stored in.
    format: WeightFormat,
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
            weight: RefCell::new(loader.weight(&name).await?),
            bias: loader.optional_vector(&format!("{prefix}.bias")).await?,
            out_features,
            in_features,
            parts: vec![LinearPart {
                name: prefix.to_owned(),
                out_features,
            }],
            format: loader.stored_format(),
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
    pub fn weight(&self) -> Ref<'_, B::Weight> {
        self.weight.borrow()
    }

    /// The checkpoint matrices stacked into the weight, in row order.
    pub fn parts(&self) -> &[LinearPart] {
        &self.parts
    }

    /// Format the weight is stored in.
    pub fn format(&self) -> WeightFormat {
        self.format
    }

    /// Replaces the weight, returning the previous one.
    pub(crate) fn replace_weight(&self, weight: B::Weight) -> Result<B::Weight> {
        let mut slot = self.weight.try_borrow_mut().map_err(|_| {
            ModelError::State(format!(
                "`{}` is in use and cannot be replaced",
                self.parts[0].name
            ))
        })?;
        Ok(std::mem::replace(&mut *slot, weight))
    }

    /// Loads the matrices `{prefix}.weight` of every prefix, which must
    /// share their input size, stacked into one projection (biases too,
    /// zero where a part has none). Returns it with each part's output
    /// size. Each part goes through the per-tensor pipeline on its own
    /// (transforms see the original names).
    pub(crate) async fn load_stacked<S: WeightSource>(
        loader: &Loader<'_, S, B>,
        prefixes: &[String],
    ) -> Result<(Self, Vec<usize>)> {
        let mut widths = Vec::with_capacity(prefixes.len());
        let mut parts = Vec::with_capacity(prefixes.len());
        let mut biases = Vec::with_capacity(prefixes.len());
        let mut in_features = None;
        for prefix in prefixes {
            let name = format!("{prefix}.weight");
            let shape = loader.shape(&name)?;
            let [out, inp] = shape[..] else {
                return Err(ModelError::Weights(format!(
                    "`{name}` has shape {shape:?}, expected 2-D"
                )));
            };
            if *in_features.get_or_insert(inp) != inp {
                return Err(ModelError::Weights(format!(
                    "`{name}` takes {inp} inputs, unlike {}",
                    prefixes[0]
                )));
            }
            widths.push(out);
            parts.push(loader.host_weight(&name).await?);
            let bias_name = format!("{prefix}.bias");
            biases.push(if loader.has(&bias_name) {
                let values = loader.checkpoint.read_f32(&bias_name).await?;
                if values.len() != out {
                    return Err(ModelError::Weights(format!(
                        "`{bias_name}` has {} values, expected {out}",
                        values.len()
                    )));
                }
                Some(values)
            } else {
                None
            });
        }
        let out_features = widths.iter().sum();
        let bias = if biases.iter().any(Option::is_some) {
            let values: Vec<f32> = biases
                .into_iter()
                .zip(&widths)
                .flat_map(|(b, &w)| b.unwrap_or_else(|| vec![0.0; w]))
                .collect();
            Some(
                loader
                    .backend
                    .tensor(&values, [1, out_features])
                    .map_err(backend)?,
            )
        } else {
            None
        };
        let host = HostWeight::concat_rows(parts)?;
        Ok((
            Self {
                weight: RefCell::new(loader.backend.upload_weight(host).map_err(backend)?),
                bias,
                out_features,
                in_features: in_features.unwrap_or(0),
                parts: prefixes
                    .iter()
                    .zip(&widths)
                    .map(|(name, &out_features)| LinearPart {
                        name: name.clone(),
                        out_features,
                    })
                    .collect(),
                format: loader.stored_format(),
            },
            widths,
        ))
    }

    fn with_bias(&self, b: &B, y: B::Tensor) -> Result<B::Tensor> {
        match &self.bias {
            Some(bias) => b.add(&y, bias).map_err(backend),
            None => Ok(y),
        }
    }

    pub(crate) fn forward(&self, b: &B, x: &B::Tensor) -> Result<B::Tensor> {
        let y = b.matmul(x, &self.weight.borrow()).map_err(backend)?;
        self.with_bias(b, y)
    }

    /// `self(norm(x))`.
    pub(crate) fn forward_normed(
        &self,
        b: &B,
        x: &B::Tensor,
        norm: &RmsNorm<B>,
    ) -> Result<B::Tensor> {
        let y = b
            .rms_norm_matmul(
                x,
                &norm.weight,
                norm.eps,
                norm.unit_offset,
                &self.weight.borrow(),
            )
            .map_err(backend)?;
        self.with_bias(b, y)
    }

    /// `residual + self(x)`.
    pub(crate) fn forward_residual(
        &self,
        b: &B,
        x: &B::Tensor,
        residual: &B::Tensor,
    ) -> Result<B::Tensor> {
        match &self.bias {
            None => b
                .matmul_add(x, &self.weight.borrow(), residual)
                .map_err(backend),
            Some(_) => {
                let y = self.forward(b, x)?;
                b.add(residual, &y).map_err(backend)
            }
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

    /// `norm(x) · Wᵀ` for a bare weight (a tied output projection).
    pub(crate) fn forward_matmul(&self, b: &B, x: &B::Tensor, w: &B::Weight) -> Result<B::Tensor> {
        b.rms_norm_matmul(x, &self.weight, self.eps, self.unit_offset, w)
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
    /// Query, key and value projections stacked.
    qkv: Linear<B>,
    /// Output widths of the query, key and value parts.
    qkv_widths: [usize; 3],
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
        let (qkv, widths) = Linear::load_stacked(
            loader,
            &[names.q, names.k, names.v].map(|n| format!("{prefix}.{n}")),
        )
        .await?;
        let [q_width, k_width, v_width] = widths[..] else {
            return Err(ModelError::Weights(format!(
                "{prefix}: expected three projections"
            )));
        };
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
        let heads = |width: usize, what: &str| {
            if head_dim == 0 || !width.is_multiple_of(head_dim) {
                Err(ModelError::Weights(format!(
                    "{prefix}: {what} projection of {width} is not a multiple of head_dim {head_dim}"
                )))
            } else {
                Ok(width / head_dim)
            }
        };
        let num_heads = heads(q_width, "query")?;
        let num_kv_heads = heads(k_width, "key")?;
        if num_kv_heads == 0 || !num_heads.is_multiple_of(num_kv_heads) || v_width != k_width {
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
            qkv,
            qkv_widths: [q_width, k_width, v_width],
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

    /// The stacked q/k/v projection and the output projection.
    pub fn linears(&self) -> [&Linear<B>; 2] {
        [&self.qkv, &self.o_proj]
    }

    /// Number of key/value heads.
    pub fn num_kv_heads(&self) -> usize {
        self.num_kv_heads
    }

    /// Size of one head.
    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    /// `x + attention(norm(x))`.
    pub(crate) fn forward(
        &self,
        b: &B,
        x: &B::Tensor,
        norm: &RmsNorm<B>,
        cache: &mut B::KvCache,
        positions: &[u32],
        start_pos: usize,
    ) -> Result<B::Tensor> {
        let qkv = self.qkv.forward_normed(b, x, norm)?;
        let [q, k, v] = split3(b, &qkv, &self.qkv_widths)?;
        let q = match (&self.q_norm, &self.k_norm) {
            (Some(qn), Some(kn)) if qn.eps == kn.eps && !qn.unit_offset && !kn.unit_offset => b
                .attention_inputs(
                    &q,
                    &k,
                    &v,
                    Some((&qn.weight, &kn.weight, qn.eps)),
                    positions,
                    &self.rope,
                    cache,
                ),
            (Some(qn), Some(kn)) => {
                let (q, k) = (qn.forward(b, &q)?, kn.forward(b, &k)?);
                b.attention_inputs(&q, &k, &v, None, positions, &self.rope, cache)
            }
            _ => b.attention_inputs(&q, &k, &v, None, positions, &self.rope, cache),
        }
        .map_err(backend)?;
        let params = AttentionParams {
            num_heads: self.num_heads,
            num_kv_heads: self.num_kv_heads,
            head_dim: self.head_dim,
            scale: 1.0 / (self.head_dim as f32).sqrt(),
            start_pos,
            sliding_window: self.sliding_window,
        };
        let y = b.attention(&q, cache, &params).map_err(backend)?;
        self.o_proj.forward_residual(b, &y, x)
    }
}

/// Splits the columns of `x` into three parts.
fn split3<B: Backend>(b: &B, x: &B::Tensor, widths: &[usize; 3]) -> Result<[B::Tensor; 3]> {
    let parts = b.split_cols(x, widths).map_err(backend)?;
    <[_; 3]>::try_from(parts)
        .map_err(|_| ModelError::Weights("split did not yield three parts".to_owned()))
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

    /// The input and output projections.
    pub fn linears(&self) -> [&Linear<B>; 2] {
        [&self.in_proj, &self.out_proj]
    }

    /// Number of channels.
    pub fn channels(&self) -> usize {
        self.channels
    }

    /// Kernel size.
    pub fn kernel(&self) -> usize {
        self.kernel
    }

    /// `x + conv(norm(x))`.
    pub(crate) fn forward(
        &self,
        b: &B,
        x: &B::Tensor,
        norm: &RmsNorm<B>,
        state: &mut B::ConvState,
    ) -> Result<B::Tensor> {
        let bcx = self.in_proj.forward_normed(b, x, norm)?;
        let c = self.channels;
        let [gate_b, gate_c, input] = split3(b, &bcx, &[c, c, c])?;
        let y = b
            .gated_conv1d(
                &gate_b,
                &gate_c,
                &input,
                &self.conv_weight,
                self.conv_bias.as_ref(),
                state,
            )
            .map_err(backend)?;
        self.out_proj.forward_residual(b, &y, x)
    }
}

/// SwiGLU feed-forward: `down(silu(gate(x)) ⊙ up(x))`.
pub struct Mlp<B: Backend> {
    /// Gate and up projections stacked.
    gate_up: Linear<B>,
    hidden: usize,
    down: Linear<B>,
}

impl<B: Backend> Mlp<B> {
    pub(crate) async fn load<S: WeightSource>(
        loader: &Loader<'_, S, B>,
        prefix: &str,
        [gate, up, down]: [&str; 3],
    ) -> Result<Self> {
        let (gate_up, widths) =
            Linear::load_stacked(loader, &[gate, up].map(|n| format!("{prefix}.{n}"))).await?;
        let down = Linear::load(loader, &format!("{prefix}.{down}")).await?;
        let [gate, up] = widths[..] else {
            return Err(ModelError::Weights(format!(
                "{prefix}: expected gate and up"
            )));
        };
        if gate != up || down.in_features() != gate {
            return Err(ModelError::Weights(format!(
                "{prefix}: gate {gate}, up {up} and down {} widths disagree",
                down.in_features()
            )));
        }
        Ok(Self {
            gate_up,
            hidden: gate,
            down,
        })
    }

    /// The stacked gate/up projection and the down projection.
    pub fn linears(&self) -> [&Linear<B>; 2] {
        [&self.gate_up, &self.down]
    }

    /// Hidden width, as found in the weights.
    pub fn intermediate_size(&self) -> usize {
        self.hidden
    }

    /// `x + mlp(norm(x))`.
    pub(crate) fn forward(&self, b: &B, x: &B::Tensor, norm: &RmsNorm<B>) -> Result<B::Tensor> {
        let gate_up = self.gate_up.forward_normed(b, x, norm)?;
        let parts = b
            .split_cols(&gate_up, &[self.hidden, self.hidden])
            .map_err(backend)?;
        let [gate, up] = <[_; 2]>::try_from(parts)
            .map_err(|_| ModelError::Weights("split did not yield two parts".to_owned()))?;
        if self.down.bias.is_none() {
            return b
                .swiglu_matmul_add(&gate, &up, &self.down.weight.borrow(), x)
                .map_err(backend);
        }
        let h = b.swiglu(&gate, &up).map_err(backend)?;
        self.down.forward_residual(b, &h, x)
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

    /// Every linear layer: the mixer's projections, then the MLP's.
    pub fn linears(&self) -> Vec<&Linear<B>> {
        let mut linears: Vec<&Linear<B>> = match &self.mixer {
            Mixer::Attention(attn) => attn.linears().to_vec(),
            Mixer::ShortConv(conv) => conv.linears().to_vec(),
        };
        linears.extend(self.mlp.linears());
        linears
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
        let h = match (&self.mixer, state) {
            (Mixer::Attention(attn), LayerState::Attention(cache)) => {
                attn.forward(b, x, &self.mixer_norm, cache, positions, start_pos)?
            }
            (Mixer::ShortConv(conv), LayerState::Conv(conv_state)) => {
                conv.forward(b, x, &self.mixer_norm, conv_state)?
            }
            _ => {
                return Err(ModelError::State(
                    "layer state does not match the layer kind".to_owned(),
                ));
            }
        };
        self.mlp.forward(b, &h, &self.mlp_norm)
    }
}
