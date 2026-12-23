//! Reusable layers, generic over the backend: linear projections, RMSNorm,
//! attention (with optional output gates and sliding windows), LFM2 short
//! convolution, Qwen3.5 Gated DeltaNet, SwiGLU MLP and the pre-norm decoder
//! layer that combines them (with optional "sandwich" norms after each
//! block).
//!
//! Each block is loaded from tensor names and takes every size from the
//! checkpoint's headers, never from `config.json`.
//!
//! The blocks are public so that downstream crates build architectures
//! webslm does not ship from them: a [`Loader`] reads and uploads weights
//! from a [`Checkpoint`] (safetensors or GGUF) in the load format, each
//! block's `load` takes tensor names, and its `forward` runs on any
//! [`Backend`]. A decoder made only of these blocks needs no code at all:
//! describe it with a [`DecoderLayout`](crate::family::DecoderLayout) (see
//! [`crate::family`]).
//!
//! Projections that read the same input are stored as one matrix (query,
//! key, value and output gate; gate and up), and each block takes the norm
//! that precedes it and returns its residual sum, so backends can fuse the
//! norm into the first projection and the residual add into the last one
//! ([`Backend::rms_norm_matmul`], [`Backend::matmul_add`]). With the
//! default (unfused) implementations the results are the same as separate
//! ops.

// Adapted from huggingface/candle (candle-transformers/src/models/lfm2.rs,
// qwen3.rs and llama.rs), licensed under MIT OR Apache-2.0. See
// THIRD_PARTY.md.

use std::borrow::Cow;
use std::cell::{Ref, RefCell};

use webslm_core::checkpoint::Checkpoint;
use webslm_core::size::product;
use webslm_core::{
    HostWeight, RopeConfig, TensorTransform, WeightCache, WeightFormat, WeightSource,
};
use webslm_ops::{AttentionParams, Backend, DeltaNetParams, KvCacheOptions, Rope};

use crate::error::{ModelError, Result, backend};

/// Reads tensors from a checkpoint and uploads them to a backend.
///
/// Weight matrices go through the per-tensor pipeline of
/// [`Checkpoint::read_weight_with`]: fetch, optional f32 transform (LoRA),
/// conversion to `format`, then upload. Pre-quantized matrices already in
/// `format` (a `Q8_0` GGUF file loaded in `Q8_0`) are uploaded as they are.
pub struct Loader<'a, S, B> {
    /// Where the tensors are.
    pub checkpoint: &'a Checkpoint<S>,
    /// Where they go.
    pub backend: &'a B,
    /// Format of the weight matrices ([`Loader::weight`]).
    pub format: WeightFormat,
    /// Edits weight matrices in f32 before they are converted.
    pub transform: Option<&'a dyn TensorTransform>,
    /// Converted weights from an earlier load.
    pub cache: Option<&'a dyn WeightCache>,
}

impl<S, B> Clone for Loader<'_, S, B> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<S, B> Copy for Loader<'_, S, B> {}

impl<'a, S: WeightSource, B: Backend> Loader<'a, S, B> {
    /// Reads from `checkpoint` into `backend`, converting matrices to
    /// `format` (no transform, no cache).
    pub fn new(checkpoint: &'a Checkpoint<S>, backend: &'a B, format: WeightFormat) -> Self {
        Self {
            checkpoint,
            backend,
            format,
            transform: None,
            cache: None,
        }
    }

    /// The same loader with another format (e.g. for embeddings).
    pub fn with_format(&self, format: WeightFormat) -> Self {
        Self { format, ..*self }
    }

    /// Whether the checkpoint has `name`.
    pub fn has(&self, name: &str) -> bool {
        self.checkpoint.contains(name)
    }

    /// Shape of tensor `name`.
    pub fn shape(&self, name: &str) -> Result<Vec<usize>> {
        Ok(self.checkpoint.require(name)?.shape.clone())
    }

    /// Number of values of tensor `name`.
    pub fn num_elements(&self, name: &str) -> Result<usize> {
        Ok(self.checkpoint.require(name)?.num_elements())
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

    /// A weight matrix in host memory, converted like [`Loader::weight`]:
    /// from the weight cache when it has it, else from the checkpoint
    /// (and offered to the cache). Transformed matrices skip the cache.
    pub async fn host_weight(&self, name: &str) -> Result<HostWeight> {
        let format = self.stored_format();
        let cache = self
            .cache
            .filter(|_| self.transform.is_none_or(|t| !t.applies_to(name)));
        if let Some(cache) = cache
            && let Some(weight) = cache.get_async(name, format).await
        {
            return Ok(weight);
        }
        let weight = self
            .checkpoint
            .read_weight_with(name, format, self.transform)
            .await?;
        if let Some(cache) = cache {
            cache.put_async(name, format, &weight).await;
        }
        Ok(weight)
    }

    /// A small f32 parameter as a `[rows, cols]` tensor; the tensor's total
    /// size must be `rows * cols`. `shift` is added to every value (`1` for
    /// norms stored as `w` but applied as `1 + w`).
    pub async fn tensor_shifted(
        &self,
        name: &str,
        rows: usize,
        cols: usize,
        shift: f32,
    ) -> Result<B::Tensor> {
        let mut values = self.checkpoint.read_f32(name).await?;
        if values.len() as u64 != product(&[rows, cols]) {
            return Err(ModelError::Weights(format!(
                "`{name}` has {} values, expected {rows}x{cols}",
                values.len()
            )));
        }
        if shift != 0.0 {
            values.iter_mut().for_each(|v| *v += shift);
        }
        self.backend.tensor(&values, [rows, cols]).map_err(backend)
    }

    /// A small f32 parameter as a `[rows, cols]` tensor.
    pub async fn tensor(&self, name: &str, rows: usize, cols: usize) -> Result<B::Tensor> {
        self.tensor_shifted(name, rows, cols, 0.0).await
    }

    /// A 1-D parameter (norm weight, bias) as a `[1, n]` tensor.
    pub async fn vector(&self, name: &str) -> Result<B::Tensor> {
        let n = self.num_elements(name)?;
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
    /// Rows of the checkpoint matrix.
    pub out_features: usize,
    /// The rows of the checkpoint matrix this part keeps, in order, when it
    /// does not keep them all: Qwen3.5's `q_proj` interleaves each head's
    /// query and output gate, stored as two parts of the stacked projection.
    pub rows: Option<Vec<usize>>,
}

impl LinearPart {
    /// Rows this part contributes to the stacked weight.
    pub fn len(&self) -> usize {
        self.rows.as_ref().map_or(self.out_features, Vec::len)
    }

    /// Whether the part contributes no row.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// One projection read into host memory, before it is stacked with others
/// ([`Linear::stack`]).
pub(crate) struct Part {
    host: HostWeight,
    bias: Option<Vec<f32>>,
    name: String,
    /// Rows of the checkpoint matrix.
    source_rows: usize,
    /// Rows of the checkpoint matrix kept, when not all.
    rows: Option<Vec<usize>>,
}

impl Part {
    /// Reads `{prefix}.weight` and, when present, `{prefix}.bias`.
    pub(crate) async fn read<S: WeightSource, B: Backend>(
        loader: &Loader<'_, S, B>,
        prefix: &str,
    ) -> Result<Self> {
        let name = format!("{prefix}.weight");
        let shape = loader.shape(&name)?;
        let [out, _] = shape[..] else {
            return Err(ModelError::Weights(format!(
                "`{name}` has shape {shape:?}, expected 2-D"
            )));
        };
        let bias_name = format!("{prefix}.bias");
        let bias = if loader.has(&bias_name) {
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
        };
        Ok(Self {
            host: loader.host_weight(&name).await?,
            bias,
            name: prefix.to_owned(),
            source_rows: out,
            rows: None,
        })
    }

    /// Output size.
    pub(crate) fn rows(&self) -> usize {
        self.host.rows
    }

    /// The rows `rows` of this projection (and of its bias), in that order.
    pub(crate) fn gather(&self, rows: &[usize]) -> Result<Self> {
        Ok(Self {
            host: self.host.gather_rows(rows)?,
            bias: self
                .bias
                .as_ref()
                .map(|b| rows.iter().map(|&r| b[r]).collect()),
            name: self.name.clone(),
            source_rows: self.source_rows,
            rows: Some(rows.to_vec()),
        })
    }
}

/// The low-rank factors of an unmerged LoRA adapter on one [`Linear`]
/// (see [`AdapterMode::Unmerged`](crate::AdapterMode::Unmerged)), as f32
/// weights: the layer computes `y = x·Wᵀ + b + (x·Aᵀ)·Bᵀ`.
pub(crate) struct LoraFactors<B: Backend> {
    /// `lora_A` of every adapted module of the layer, stacked: `[R, in]`,
    /// `R` the sum of their ranks.
    pub a: B::Weight,
    /// `[out, R]`: each output row holds `scale · scaling · lora_B` of its
    /// module in that module's columns, zeros elsewhere (the rows of parts
    /// the adapter leaves alone are all zeros).
    pub b: B::Weight,
}

/// `y = x·Wᵀ + b`, plus the delta of an unmerged LoRA adapter when one is
/// applied.
///
/// The weight and the LoRA factors sit in `RefCell`s so an adapter can be
/// merged, applied or removed while sessions share the model (see
/// [`TextModel::apply_adapter`](crate::TextModel::apply_adapter)); they are
/// only borrowed for the duration of one op.
pub struct Linear<B: Backend> {
    weight: RefCell<B::Weight>,
    lora: RefCell<Option<LoraFactors<B>>>,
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
    pub async fn load<S: WeightSource>(loader: &Loader<'_, S, B>, prefix: &str) -> Result<Self> {
        let name = format!("{prefix}.weight");
        let shape = loader.shape(&name)?;
        let [out_features, in_features] = shape[..] else {
            return Err(ModelError::Weights(format!(
                "`{name}` has shape {shape:?}, expected 2-D"
            )));
        };
        Ok(Self {
            weight: RefCell::new(loader.weight(&name).await?),
            lora: RefCell::new(None),
            bias: loader.optional_vector(&format!("{prefix}.bias")).await?,
            out_features,
            in_features,
            parts: vec![LinearPart {
                name: prefix.to_owned(),
                out_features,
                rows: None,
            }],
            format: loader.stored_format(),
        })
    }

    /// A projection from an uploaded weight (`[out_features, in_features]`,
    /// stored as `format`) and an optional bias (`[1, out_features]`), for
    /// matrices built at load time rather than read as they are (a
    /// grouped convolution expanded to a block-diagonal matrix). `name` is
    /// the module it stands for.
    pub fn from_weight(
        weight: B::Weight,
        bias: Option<B::Tensor>,
        out_features: usize,
        in_features: usize,
        name: &str,
        format: WeightFormat,
    ) -> Self {
        Self {
            weight: RefCell::new(weight),
            lora: RefCell::new(None),
            bias,
            out_features,
            in_features,
            parts: vec![LinearPart {
                name: name.to_owned(),
                out_features,
                rows: None,
            }],
            format,
        }
    }

    /// Like [`Linear::load`] for a weight of more than two dimensions read
    /// as `[shape[0], product(rest)]`: a convolution whose kernel covers
    /// its whole input patch (vision patch embeddings) is this matmul over
    /// patches flattened in the kernel's order.
    pub async fn load_flattened<S: WeightSource>(
        loader: &Loader<'_, S, B>,
        prefix: &str,
    ) -> Result<Self> {
        let name = format!("{prefix}.weight");
        let shape = loader.shape(&name)?;
        let Some((&out_features, rest)) = shape.split_first() else {
            return Err(ModelError::Weights(format!("`{name}` is a scalar")));
        };
        let in_features = rest.iter().product();
        Ok(Self {
            weight: RefCell::new(loader.weight(&name).await?),
            lora: RefCell::new(None),
            bias: loader.optional_vector(&format!("{prefix}.bias")).await?,
            out_features,
            in_features,
            parts: vec![LinearPart {
                name: prefix.to_owned(),
                out_features,
                rows: None,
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
        let mut slot = self.weight.try_borrow_mut().map_err(|_| self.in_use())?;
        Ok(std::mem::replace(&mut *slot, weight))
    }

    /// Whether an unmerged LoRA adapter adds its delta to this layer.
    pub fn has_lora(&self) -> bool {
        self.lora.borrow().is_some()
    }

    /// Replaces the unmerged LoRA factors (`None` drops them), returning
    /// the previous ones.
    pub(crate) fn replace_lora(
        &self,
        lora: Option<LoraFactors<B>>,
    ) -> Result<Option<LoraFactors<B>>> {
        let mut slot = self.lora.try_borrow_mut().map_err(|_| self.in_use())?;
        Ok(std::mem::replace(&mut *slot, lora))
    }

    fn in_use(&self) -> ModelError {
        ModelError::State(format!(
            "`{}` is in use and cannot be replaced",
            self.parts[0].name
        ))
    }

    /// `y + (x·Aᵀ)·Bᵀ` with an unmerged adapter, else `y` unchanged. `u`
    /// computes `x·Aᵀ` from `A`, so that callers fuse the norm preceding
    /// the layer into it as they do into the weight.
    fn with_lora(
        &self,
        b: &B,
        y: B::Tensor,
        u: impl FnOnce(&B::Weight) -> std::result::Result<B::Tensor, B::Error>,
    ) -> Result<B::Tensor> {
        match &*self.lora.borrow() {
            Some(lora) => {
                let u = u(&lora.a).map_err(backend)?;
                b.matmul_add(&u, &lora.b, &y).map_err(backend)
            }
            None => Ok(y),
        }
    }

    /// Loads the matrices `{prefix}.weight` of every prefix, which must
    /// share their input size, stacked into one projection (biases too,
    /// zero where a part has none). Returns it with each part's output
    /// size. Each part goes through the per-tensor pipeline on its own
    /// (transforms see the original names).
    pub async fn load_stacked<S: WeightSource>(
        loader: &Loader<'_, S, B>,
        prefixes: &[String],
    ) -> Result<(Self, Vec<usize>)> {
        let mut parts = Vec::with_capacity(prefixes.len());
        for prefix in prefixes {
            parts.push(Part::read(loader, prefix).await?);
        }
        Self::stack(loader, parts)
    }

    /// Stacks projections read with [`Part::read`] into one, in order.
    pub(crate) fn stack<S: WeightSource>(
        loader: &Loader<'_, S, B>,
        parts: Vec<Part>,
    ) -> Result<(Self, Vec<usize>)> {
        let b = loader.backend;
        let Some(first) = parts.first() else {
            return Err(ModelError::Weights("no projection to stack".to_owned()));
        };
        let in_features = first.host.cols;
        if let Some(p) = parts.iter().find(|p| p.host.cols != in_features) {
            return Err(ModelError::Weights(format!(
                "`{}` takes {} inputs, unlike `{}`",
                p.name, p.host.cols, first.name
            )));
        }
        let widths: Vec<usize> = parts.iter().map(Part::rows).collect();
        let out_features = widths.iter().sum();
        let bias = if parts.iter().any(|p| p.bias.is_some()) {
            let values: Vec<f32> = parts
                .iter()
                .flat_map(|p| p.bias.clone().unwrap_or_else(|| vec![0.0; p.rows()]))
                .collect();
            Some(b.tensor(&values, [1, out_features]).map_err(backend)?)
        } else {
            None
        };
        let linear_parts = parts
            .iter()
            .map(|p| LinearPart {
                name: p.name.clone(),
                out_features: p.source_rows,
                rows: p.rows.clone(),
            })
            .collect();
        let host = HostWeight::concat_rows(parts.into_iter().map(|p| p.host).collect())?;
        Ok((
            Self {
                weight: RefCell::new(b.upload_weight(host).map_err(backend)?),
                lora: RefCell::new(None),
                bias,
                out_features,
                in_features,
                parts: linear_parts,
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

    /// `x·Wᵀ + b`, then `+ (x·Aᵀ)·Bᵀ` with an unmerged adapter (PEFT's
    /// order: the base layer, then the LoRA delta).
    pub fn forward(&self, b: &B, x: &B::Tensor) -> Result<B::Tensor> {
        let y = b.matmul(x, &self.weight.borrow()).map_err(backend)?;
        let y = self.with_bias(b, y)?;
        self.with_lora(b, y, |a| b.matmul(x, a))
    }

    /// `self(norm(x))`, with the norm fused into the projection when the
    /// backend can.
    pub fn forward_normed(&self, b: &B, x: &B::Tensor, norm: &RmsNorm<B>) -> Result<B::Tensor> {
        let normed_matmul =
            |w: &B::Weight| b.rms_norm_matmul(x, &norm.weight, norm.eps, norm.unit_offset, w);
        let y = normed_matmul(&self.weight.borrow()).map_err(backend)?;
        let y = self.with_bias(b, y)?;
        self.with_lora(b, y, normed_matmul)
    }

    /// `residual + self(x)`, or `residual + post_norm(self(x))` with a
    /// sandwich norm (LFM3). Without bias and norm, an unmerged adapter's
    /// delta is added last, `(residual + x·Wᵀ) + (x·Aᵀ)·Bᵀ`, which keeps
    /// the projection fused with its residual add.
    pub fn forward_residual(
        &self,
        b: &B,
        x: &B::Tensor,
        residual: &B::Tensor,
        post_norm: Option<&RmsNorm<B>>,
    ) -> Result<B::Tensor> {
        match (&self.bias, post_norm) {
            (None, None) => {
                let y = b
                    .matmul_add(x, &self.weight.borrow(), residual)
                    .map_err(backend)?;
                self.with_lora(b, y, |a| b.matmul(x, a))
            }
            (_, None) => {
                let y = self.forward(b, x)?;
                b.add(residual, &y).map_err(backend)
            }
            (_, Some(norm)) => norm.forward_add(b, &self.forward(b, x)?, residual),
        }
    }

    /// `residual + self(sigmoid_mul(x, gate))` (or with `post_norm` as in
    /// [`Linear::forward_residual`]): an attention output gate, fused into
    /// the projection without bias or unmerged adapter.
    pub fn forward_gated_residual(
        &self,
        b: &B,
        x: &B::Tensor,
        gate: &B::Tensor,
        residual: &B::Tensor,
        post_norm: Option<&RmsNorm<B>>,
    ) -> Result<B::Tensor> {
        if self.bias.is_some() || self.has_lora() {
            let y = b.sigmoid_mul(x, gate).map_err(backend)?;
            return self.forward_residual(b, &y, residual, post_norm);
        }
        let w = self.weight.borrow();
        match post_norm {
            None => b
                .sigmoid_mul_matmul(x, gate, &w, Some(residual))
                .map_err(backend),
            Some(norm) => {
                let y = b.sigmoid_mul_matmul(x, gate, &w, None).map_err(backend)?;
                norm.forward_add(b, &y, residual)
            }
        }
    }
}

/// LayerNorm over the whole row, with an optional bias (vision encoders
/// and projectors).
pub struct LayerNorm<B: Backend> {
    weight: B::Tensor,
    bias: Option<B::Tensor>,
    eps: f32,
}

impl<B: Backend> LayerNorm<B> {
    /// Loads `{prefix}.weight` and, when present, `{prefix}.bias`.
    pub async fn load<S: WeightSource>(
        loader: &Loader<'_, S, B>,
        prefix: &str,
        eps: f64,
    ) -> Result<Self> {
        Ok(Self {
            weight: loader.vector(&format!("{prefix}.weight")).await?,
            bias: loader.optional_vector(&format!("{prefix}.bias")).await?,
            eps: eps as f32,
        })
    }

    /// `(x - mean) / sqrt(var + eps) · w + b`, per row.
    pub fn forward(&self, b: &B, x: &B::Tensor) -> Result<B::Tensor> {
        b.layer_norm(x, &self.weight, self.bias.as_ref(), self.eps)
            .map_err(backend)
    }
}

/// RMSNorm over the whole row, or per head when the weight is head-sized.
pub struct RmsNorm<B: Backend> {
    weight: B::Tensor,
    eps: f32,
    unit_offset: bool,
}

impl<B: Backend> RmsNorm<B> {
    /// Loads the norm weight `name` (a full tensor name).
    pub async fn load<S: WeightSource>(
        loader: &Loader<'_, S, B>,
        name: &str,
        eps: f64,
    ) -> Result<Self> {
        Self::load_with(loader, name, eps, false).await
    }

    /// Loads a norm, applied as `1 + w` when `unit_offset` (Qwen3.5's
    /// zero-centered norms; the 1 is added once at load time, which gives
    /// the same f32 values as adding it at every call).
    pub async fn load_with<S: WeightSource>(
        loader: &Loader<'_, S, B>,
        name: &str,
        eps: f64,
        unit_offset: bool,
    ) -> Result<Self> {
        let n = loader.num_elements(name)?;
        let shift = if unit_offset { 1.0 } else { 0.0 };
        Ok(Self {
            weight: loader.tensor_shifted(name, 1, n, shift).await?,
            eps: eps as f32,
            unit_offset: false,
        })
    }

    /// `x / rms(x) · w`, per row (or per head when the weight is
    /// head-sized).
    pub fn forward(&self, b: &B, x: &B::Tensor) -> Result<B::Tensor> {
        b.rms_norm(x, &self.weight, self.eps, self.unit_offset)
            .map_err(backend)
    }

    /// `norm(x) · Wᵀ` for a bare weight (a tied output projection).
    pub fn forward_matmul(&self, b: &B, x: &B::Tensor, w: &B::Weight) -> Result<B::Tensor> {
        b.rms_norm_matmul(x, &self.weight, self.eps, self.unit_offset, w)
            .map_err(backend)
    }

    /// `residual + norm(x)` (a sandwich norm and its residual connection),
    /// in one kernel when the backend can.
    pub fn forward_add(&self, b: &B, x: &B::Tensor, residual: &B::Tensor) -> Result<B::Tensor> {
        b.rms_norm_add(x, &self.weight, self.eps, self.unit_offset, residual)
            .map_err(backend)
    }

    /// `silu(gate) ⊙ norm(x)`, in one kernel when the backend can.
    pub fn forward_swiglu(&self, b: &B, x: &B::Tensor, gate: &B::Tensor) -> Result<B::Tensor> {
        b.rms_norm_swiglu(x, &self.weight, self.eps, self.unit_offset, gate)
            .map_err(backend)
    }
}

/// Tensor names of an attention block, relative to the layer prefix
/// (projections are modules: `{q}.weight`, optionally `{q}.bias`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AttentionNames {
    pub q: Cow<'static, str>,
    pub k: Cow<'static, str>,
    pub v: Cow<'static, str>,
    pub o: Cow<'static, str>,
    /// Per-head query norm, used when the checkpoint has it (with `k_norm`).
    pub q_norm: Cow<'static, str>,
    pub k_norm: Cow<'static, str>,
    /// Per-head output gate projection (LFM3's `self_attn.gate_proj`), used
    /// when the checkpoint has it.
    pub gate: Option<Cow<'static, str>>,
}

impl AttentionNames {
    /// `self_attn.q_proj`... with Qwen3's `self_attn.q_norm` and `k_norm`.
    pub fn llama() -> Self {
        Self {
            q: Cow::Borrowed("self_attn.q_proj"),
            k: Cow::Borrowed("self_attn.k_proj"),
            v: Cow::Borrowed("self_attn.v_proj"),
            o: Cow::Borrowed("self_attn.o_proj"),
            q_norm: Cow::Borrowed("self_attn.q_norm"),
            k_norm: Cow::Borrowed("self_attn.k_norm"),
            gate: None,
        }
    }
}

/// How the attention output is gated before the output projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputGate {
    /// No gate.
    None,
    /// One sigmoid gate per head, from its own projection of the layer
    /// input (LFM3).
    PerHead,
    /// One sigmoid gate per value, from the second half of each query
    /// head's projection (Qwen3.5 `attn_output_gate`).
    PerValue,
}

/// Grouped-query causal self-attention with optional per-head q/k RMSNorm
/// (Qwen3, LFM2), optional projection biases (Qwen2), an optional sigmoid
/// output gate (LFM3, Qwen3.5) and an optional sliding window, kept in a
/// ring buffer of `2 * window - 1` positions.
pub struct Attention<B: Backend> {
    /// Query, key, value (and output gate) projections stacked.
    proj: Linear<B>,
    /// Output widths of the stacked parts.
    widths: Vec<usize>,
    gate: OutputGate,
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
#[derive(Debug, Clone, PartialEq)]
pub struct AttentionConfig {
    /// `head_dim` from the config (or `hidden / heads`), used when no q/k
    /// norm weight gives it.
    pub head_dim: usize,
    pub norm_eps: f64,
    /// Keep LFM3's partial-rotary layout ([`RopeConfig::inv_freq_zero_tail`]).
    pub zero_tail_rope: bool,
    /// Query projections may interleave each head's query and output gate
    /// (Qwen3.5 `attn_output_gate`): they do when they are twice as wide as
    /// the attention output.
    pub gated_query: bool,
    /// q/k norms are applied as `1 + w` (Qwen3.5).
    pub unit_offset_norms: bool,
}

impl<B: Backend> Attention<B> {
    /// Loads the projections (and norms, gate) named by `names` under the
    /// layer `prefix`; head counts come from the weight shapes, `rope` and
    /// `sliding_window` from the config.
    pub async fn load<S: WeightSource>(
        loader: &Loader<'_, S, B>,
        prefix: &str,
        names: &AttentionNames,
        config: &AttentionConfig,
        rope: &RopeConfig,
        sliding_window: Option<usize>,
    ) -> Result<Self> {
        let q_norm_name = format!("{prefix}.{}.weight", names.q_norm);
        let k_norm_name = format!("{prefix}.{}.weight", names.k_norm);
        let (q_norm, k_norm) = if loader.has(&q_norm_name) && loader.has(&k_norm_name) {
            let offset = config.unit_offset_norms;
            (
                Some(RmsNorm::load_with(loader, &q_norm_name, config.norm_eps, offset).await?),
                Some(RmsNorm::load_with(loader, &k_norm_name, config.norm_eps, offset).await?),
            )
        } else {
            (None, None)
        };
        // The per-head norm weight is the most reliable source of head_dim.
        let head_dim = if loader.has(&q_norm_name) {
            loader.num_elements(&q_norm_name)?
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

        let q = Part::read(loader, &format!("{prefix}.{}", names.q)).await?;
        let k = Part::read(loader, &format!("{prefix}.{}", names.k)).await?;
        let v = Part::read(loader, &format!("{prefix}.{}", names.v)).await?;
        let o_proj = Linear::load(loader, &format!("{prefix}.{}", names.o)).await?;
        // A query projection twice as wide as the attention output holds a
        // gate per value.
        let (q, gate_part, gate) = if config.gated_query && q.rows() == 2 * o_proj.in_features() {
            // Rows of head h: its query, then its gate.
            let num_heads = heads(q.rows(), "gated query")? / 2;
            let rows = |offset: usize| -> Vec<usize> {
                (0..num_heads)
                    .flat_map(|h| (0..head_dim).map(move |i| 2 * h * head_dim + offset + i))
                    .collect()
            };
            let (query, gate) = (q.gather(&rows(0))?, q.gather(&rows(head_dim))?);
            (query, Some(gate), OutputGate::PerValue)
        } else {
            let gate_prefix = names.gate.as_ref().map(|g| format!("{prefix}.{g}"));
            match gate_prefix.filter(|g| loader.has(&format!("{g}.weight"))) {
                Some(g) => (q, Some(Part::read(loader, &g).await?), OutputGate::PerHead),
                None => (q, None, OutputGate::None),
            }
        };
        let (q_width, k_width, v_width) = (q.rows(), k.rows(), v.rows());
        let gate_width = gate_part.as_ref().map(Part::rows);
        let mut parts = vec![q, k, v];
        parts.extend(gate_part);
        let (proj, widths) = Linear::stack(loader, parts)?;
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
        let expected_gate = match gate {
            OutputGate::None => None,
            OutputGate::PerHead => Some(num_heads),
            OutputGate::PerValue => Some(num_heads * head_dim),
        };
        if gate_width != expected_gate {
            return Err(ModelError::Weights(format!(
                "{prefix}: output gate of {gate_width:?} values for {num_heads} heads"
            )));
        }
        let rope = if config.zero_tail_rope {
            Rope::new(head_dim, rope.inv_freq_zero_tail(head_dim))
        } else {
            Rope {
                head_dim,
                rotary_dim: rope.rotary_dim(head_dim),
                inv_freq: rope.inv_freq(head_dim),
                attention_scaling: 1.0,
                position_axes: rope.mrope_axes(head_dim),
            }
        };
        Ok(Self {
            proj,
            widths,
            gate,
            o_proj,
            q_norm,
            k_norm,
            num_heads,
            num_kv_heads,
            head_dim,
            rope,
            sliding_window: sliding_window.filter(|&w| w > 0),
        })
    }

    /// The stacked projection (queries, keys, values and output gate) and
    /// the output projection.
    pub fn linears(&self) -> [&Linear<B>; 2] {
        [&self.proj, &self.o_proj]
    }

    /// Number of query heads.
    pub fn num_heads(&self) -> usize {
        self.num_heads
    }

    /// Number of key/value heads.
    pub fn num_kv_heads(&self) -> usize {
        self.num_kv_heads
    }

    /// Size of one head.
    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    /// The window of a sliding-window layer.
    pub fn sliding_window(&self) -> Option<usize> {
        self.sliding_window
    }

    /// The output gate.
    pub fn output_gate(&self) -> OutputGate {
        self.gate
    }

    /// The rotary embedding.
    pub fn rope(&self) -> &Rope {
        &self.rope
    }

    /// Positions a sliding-window layer keeps: `2 * window - 1`, so that a
    /// batch of up to `window` new positions can be appended and attended
    /// at once (each of them sees the `window - 1` before it).
    pub fn ring_slots(&self) -> Option<usize> {
        self.sliding_window.map(|w| w.saturating_mul(2) - 1)
    }

    /// A fresh cache for this layer: a ring buffer for sliding-window
    /// layers, a growing cache otherwise.
    pub fn new_cache(&self, b: &B, capacity: usize) -> Result<B::KvCache> {
        self.new_cache_with(b, capacity, &KvCacheOptions::default())
    }

    /// Like [`Attention::new_cache`], storing a full-attention cache as
    /// `options` says (sliding-window rings stay f32).
    pub fn new_cache_with(
        &self,
        b: &B,
        capacity: usize,
        options: &KvCacheOptions,
    ) -> Result<B::KvCache> {
        match self.ring_slots() {
            Some(slots) => b.kv_cache_ring(self.num_kv_heads, self.head_dim, slots, capacity),
            None if *options == KvCacheOptions::default() => {
                b.kv_cache(self.num_kv_heads, self.head_dim, capacity)
            }
            None => b.kv_cache_with(self.num_kv_heads, self.head_dim, capacity, options),
        }
        .map_err(backend)
    }

    /// `x + attention(norm(x))` (or `x + post_norm(attention(norm(x)))`)
    /// for the rows of `x`, the first at `start_pos` of the cache, appending
    /// their keys and values to `cache`. `positions` holds the RoPE
    /// position of each row, or three per row (axis-major, see
    /// [`Rope`]) for multimodal RoPE; text-only rows of an M-RoPE model may
    /// give one (the same on every axis), and a plain RoPE reads the first
    /// axis of three.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        b: &B,
        x: &B::Tensor,
        norm: &RmsNorm<B>,
        cache: &mut B::KvCache,
        positions: &[u32],
        start_pos: usize,
        post_norm: Option<&RmsNorm<B>>,
    ) -> Result<B::Tensor> {
        let proj = self.proj.forward_normed(b, x, norm)?;
        let parts = b.split_cols(&proj, &self.widths).map_err(backend)?;
        let (q, k, v) = (&parts[0], &parts[1], &parts[2]);
        let m = b.shape(x)[0];
        // A plain RoPE given three axes reads the first.
        let positions = if self.rope.axes() == 1 && positions.len() == 3 * m {
            &positions[..m]
        } else {
            positions
        };
        let y = match self.sliding_window {
            // A ring holds `2 * window - 1` positions: attend at most
            // `window` new ones at a time.
            Some(window) if m > window => {
                let mut outputs = Vec::with_capacity(m.div_ceil(window));
                for start in (0..m).step_by(window) {
                    let len = window.min(m - start);
                    let rows = |t: &B::Tensor| b.slice_rows(t, start, len).map_err(backend);
                    // One or three axes of `m` positions each.
                    let piece: Vec<u32> = positions
                        .chunks(m)
                        .flat_map(|axis| axis[start..start + len].iter().copied())
                        .collect();
                    outputs.push(self.attend(
                        b,
                        (&rows(q)?, &rows(k)?, &rows(v)?),
                        cache,
                        &piece,
                        start_pos + start,
                    )?);
                }
                b.concat_rows(&outputs).map_err(backend)?
            }
            _ => self.attend(b, (q, k, v), cache, positions, start_pos)?,
        };
        match parts.get(3) {
            Some(gate) => self
                .o_proj
                .forward_gated_residual(b, &y, gate, x, post_norm),
            None => self.o_proj.forward_residual(b, &y, x, post_norm),
        }
    }

    /// Norms and RoPE of `q` and `k`, append to the cache, attention.
    fn attend(
        &self,
        b: &B,
        (q, k, v): (&B::Tensor, &B::Tensor, &B::Tensor),
        cache: &mut B::KvCache,
        positions: &[u32],
        start_pos: usize,
    ) -> Result<B::Tensor> {
        let rows = b.shape(q)[0];
        let positions: Cow<'_, [u32]> = if self.rope.axes() > 1 && positions.len() == rows {
            Cow::Owned(self.rope.expand_positions(positions))
        } else {
            Cow::Borrowed(positions)
        };
        // The new positions take the rows after the cache's current ones
        // (fewer than their positions after KV eviction).
        let first_row = b.kv_len(cache);
        debug_assert!(first_row <= start_pos);
        let params = AttentionParams {
            num_heads: self.num_heads,
            num_kv_heads: self.num_kv_heads,
            head_dim: self.head_dim,
            scale: 1.0 / (self.head_dim as f32).sqrt(),
            start_pos: first_row,
            sliding_window: self.sliding_window,
        };
        match (&self.q_norm, &self.k_norm) {
            (Some(qn), Some(kn)) if qn.eps == kn.eps && !qn.unit_offset && !kn.unit_offset => b
                .attend(
                    q,
                    k,
                    v,
                    Some((&qn.weight, &kn.weight, qn.eps)),
                    &positions,
                    &self.rope,
                    cache,
                    &params,
                ),
            (Some(qn), Some(kn)) => {
                let (q, k) = (qn.forward(b, q)?, kn.forward(b, k)?);
                b.attend(&q, &k, v, None, &positions, &self.rope, cache, &params)
            }
            _ => b.attend(q, k, v, None, &positions, &self.rope, cache, &params),
        }
        .map_err(backend)
    }
}

/// Splits the columns of `x` into three parts.
fn split3<B: Backend>(b: &B, x: &B::Tensor, widths: &[usize; 3]) -> Result<[B::Tensor; 3]> {
    let parts = b.split_cols(x, widths).map_err(backend)?;
    <[_; 3]>::try_from(parts)
        .map_err(|_| ModelError::Weights("split did not yield three parts".to_owned()))
}

/// Reads a depthwise Conv1d weight `[channels, 1, kernel]` as a
/// `[channels, kernel]` tensor.
async fn conv_weight<S: WeightSource, B: Backend>(
    loader: &Loader<'_, S, B>,
    name: &str,
) -> Result<(B::Tensor, usize, usize)> {
    let shape = loader.shape(name)?;
    let (channels, kernel) = match shape[..] {
        [c, 1, k] | [c, k] => (c, k),
        _ => {
            return Err(ModelError::Weights(format!(
                "`{name}` has shape {shape:?}, expected [channels, 1, kernel]"
            )));
        }
    };
    Ok((
        loader.tensor(name, channels, kernel).await?,
        channels,
        kernel,
    ))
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
    /// Loads `{prefix}.in_proj`, `{prefix}.conv` and `{prefix}.out_proj`.
    pub async fn load<S: WeightSource>(loader: &Loader<'_, S, B>, prefix: &str) -> Result<Self> {
        let in_proj = Linear::load(loader, &format!("{prefix}.in_proj")).await?;
        let out_proj = Linear::load(loader, &format!("{prefix}.out_proj")).await?;
        let (conv_weight, channels, kernel) =
            conv_weight(loader, &format!("{prefix}.conv.weight")).await?;
        if in_proj.out_features() != 3 * channels || out_proj.in_features() != channels {
            return Err(ModelError::Weights(format!(
                "{prefix}: in_proj yields {} values and out_proj takes {}, conv has {channels} channels",
                in_proj.out_features(),
                out_proj.in_features()
            )));
        }
        Ok(Self {
            conv_weight,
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

    /// `x + conv(norm(x))` (or `x + post_norm(conv(norm(x)))`).
    pub fn forward(
        &self,
        b: &B,
        x: &B::Tensor,
        norm: &RmsNorm<B>,
        state: &mut B::ConvState,
        post_norm: Option<&RmsNorm<B>>,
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
        self.out_proj.forward_residual(b, &y, x, post_norm)
    }

    /// Like [`ShortConv::forward`], also returning the input projection,
    /// which [`ShortConv::replay`] runs through the convolution again over
    /// a prefix of the rows.
    pub(crate) fn forward_keeping(
        &self,
        b: &B,
        x: &B::Tensor,
        norm: &RmsNorm<B>,
        state: &mut B::ConvState,
        post_norm: Option<&RmsNorm<B>>,
    ) -> Result<(B::Tensor, B::Tensor)> {
        let bcx = self.in_proj.forward_normed(b, x, norm)?;
        let y = self.gated_conv(b, &bcx, state)?;
        let out = self.out_proj.forward_residual(b, &y, x, post_norm)?;
        Ok((out, bcx))
    }

    /// Updates the history over the first `rows` rows of a projection kept
    /// by [`ShortConv::forward_keeping`], as that pass did.
    pub(crate) fn replay(
        &self,
        b: &B,
        bcx: &B::Tensor,
        rows: usize,
        state: &mut B::ConvState,
    ) -> Result<()> {
        let bcx = b.slice_rows(bcx, 0, rows).map_err(backend)?;
        self.gated_conv(b, &bcx, state).map(|_| ())
    }

    /// `C ⊙ conv(B ⊙ x)` over the input projection `bcx`.
    fn gated_conv(&self, b: &B, bcx: &B::Tensor, state: &mut B::ConvState) -> Result<B::Tensor> {
        let c = self.channels;
        let [gate_b, gate_c, input] = split3(b, bcx, &[c, c, c])?;
        b.gated_conv1d(
            &gate_b,
            &gate_c,
            &input,
            &self.conv_weight,
            self.conv_bias.as_ref(),
            state,
        )
        .map_err(backend)
    }
}

/// A 1-D convolution over time (`nn.Conv1d`, no dilation, one group):
/// `y[t] = bias + Σ_j W[:, :, j] · x[stride · t + j - padding]`, inputs
/// outside the sequence being zeros. Activations are time-major,
/// `[time, in_channels]` in and `[time_out, out_channels]` out (Whisper's
/// audio stem: kernel 3, padding 1, strides 1 then 2).
///
/// It runs as matmuls over shifted views of the zero-padded input, built
/// from row slices and a reshape, so it needs no backend op of its own:
/// the padded input `[rows, in]` seen as `[rows / stride, stride · in]`
/// holds `stride` consecutive time steps per row, and the taps
/// `stride · q .. stride · (q + 1)` read row `t + q` of that view. Each
/// such group of taps is one matmul against its slice of the kernel,
/// stored tap-major (`[out, taps · in]`) at load.
pub struct Conv1d<B: Backend> {
    /// One weight per group of `stride` taps, `[out, taps · in]`.
    groups: Vec<(B::Weight, usize)>,
    bias: Option<B::Tensor>,
    in_channels: usize,
    out_channels: usize,
    kernel: usize,
    stride: usize,
    padding: usize,
}

impl<B: Backend> Conv1d<B> {
    /// Loads `{prefix}.weight` (`[out, in, kernel]`) and, when present,
    /// `{prefix}.bias`. The kernel stays in f32.
    pub async fn load<S: WeightSource>(
        loader: &Loader<'_, S, B>,
        prefix: &str,
        stride: usize,
        padding: usize,
    ) -> Result<Self> {
        let name = format!("{prefix}.weight");
        let shape = loader.shape(&name)?;
        let [out, input, kernel] = shape[..] else {
            return Err(ModelError::Weights(format!(
                "`{name}` has shape {shape:?}, expected [out, in, kernel]"
            )));
        };
        if stride == 0 || kernel == 0 {
            return Err(ModelError::Weights(format!(
                "`{name}`: a kernel of {kernel} with a stride of {stride}"
            )));
        }
        let values = loader.checkpoint.read_f32(&name).await?;
        let bias = loader.optional_vector(&format!("{prefix}.bias")).await?;
        Self::from_values(
            loader.backend,
            &values,
            [out, input, kernel],
            bias,
            stride,
            padding,
        )
    }

    /// A convolution from its kernel values (`[out, in, kernel]`,
    /// row-major, PyTorch's layout) and an optional `[1, out]` bias.
    pub fn from_values(
        b: &B,
        weight: &[f32],
        [out, input, kernel]: [usize; 3],
        bias: Option<B::Tensor>,
        stride: usize,
        padding: usize,
    ) -> Result<Self> {
        if weight.len() as u64 != product(&[out, input, kernel]) || stride == 0 || kernel == 0 {
            return Err(ModelError::Weights(format!(
                "a convolution kernel of {} values for [{out}, {input}, {kernel}], stride {stride}",
                weight.len()
            )));
        }
        let mut groups = Vec::new();
        for first in (0..kernel).step_by(stride) {
            let taps = stride.min(kernel - first);
            let cols = taps * input;
            let mut values = vec![0f32; out * cols];
            for o in 0..out {
                for r in 0..taps {
                    for c in 0..input {
                        values[o * cols + r * input + c] =
                            weight[(o * input + c) * kernel + first + r];
                    }
                }
            }
            let host = HostWeight::from_f32(out, cols, &values, WeightFormat::F32)?;
            groups.push((b.upload_weight(host).map_err(backend)?, taps));
        }
        Ok(Self {
            groups,
            bias,
            in_channels: input,
            out_channels: out,
            kernel,
            stride,
            padding,
        })
    }

    /// Input channels.
    pub fn in_channels(&self) -> usize {
        self.in_channels
    }

    /// Output channels.
    pub fn out_channels(&self) -> usize {
        self.out_channels
    }

    /// Output length for `len` input steps.
    pub fn output_len(&self, len: usize) -> usize {
        (len + 2 * self.padding)
            .checked_sub(self.kernel)
            .map_or(0, |n| n / self.stride + 1)
    }

    /// The convolution of `x` (`[time, in_channels]`).
    pub fn forward(&self, b: &B, x: &B::Tensor) -> Result<B::Tensor> {
        let [len, channels] = b.shape(x);
        if channels != self.in_channels {
            return Err(ModelError::State(format!(
                "a convolution over {} channels fed {channels}",
                self.in_channels
            )));
        }
        let out_len = self.output_len(len);
        if out_len == 0 {
            return Err(ModelError::State(format!(
                "{len} steps are too few for a kernel of {}",
                self.kernel
            )));
        }
        let s = self.stride;
        // Rows of the padded input: enough for every group's view.
        let rows = s * (out_len + self.groups.len() - 1);
        let right = rows - self.padding - len.min(rows - self.padding);
        let mut parts = Vec::with_capacity(3);
        let zeros = |n: usize| b.tensor(&vec![0f32; n * channels], [n, channels]);
        if self.padding > 0 {
            parts.push(zeros(self.padding).map_err(backend)?);
        }
        let kept = len.min(rows - self.padding);
        parts.push(if kept == len {
            x.clone()
        } else {
            b.slice_rows(x, 0, kept).map_err(backend)?
        });
        if right > 0 {
            parts.push(zeros(right).map_err(backend)?);
        }
        let padded = if parts.len() == 1 {
            parts.pop().unwrap_or_else(|| x.clone())
        } else {
            b.concat_rows(&parts).map_err(backend)?
        };
        let view = if s == 1 {
            padded
        } else {
            b.reshape(&padded, [rows / s, s * channels])
                .map_err(backend)?
        };
        let mut y: Option<B::Tensor> = None;
        for (q, (weight, taps)) in self.groups.iter().enumerate() {
            let mut input = b.slice_rows(&view, q, out_len).map_err(backend)?;
            if *taps < s {
                input = b.slice_cols(&input, 0, taps * channels).map_err(backend)?;
            }
            y = Some(match y {
                None => b.matmul(&input, weight).map_err(backend)?,
                Some(acc) => b.matmul_add(&input, weight, &acc).map_err(backend)?,
            });
        }
        let y = y.ok_or_else(|| ModelError::State("a convolution without taps".to_owned()))?;
        match &self.bias {
            Some(bias) => b.add(&y, bias).map_err(backend),
            None => Ok(y),
        }
    }
}

/// Tensor names of a Gated DeltaNet block, relative to its prefix.
pub(crate) const DELTA_NET_NAMES: [&str; 4] =
    ["in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"];

/// Qwen3.5 Gated DeltaNet linear attention:
/// `out_proj(silu(z) ⊙ norm(deltanet(conv(qkv), a, b)))` with
/// `[qkv, z, b, a] = in_proj(input)`, a short causal convolution (SiLU
/// applied inside [`Backend::gated_delta_net`]) and a per-head RMSNorm.
pub struct DeltaNet<B: Backend> {
    /// `in_proj_qkv`, `in_proj_z`, `in_proj_b` and `in_proj_a` stacked.
    in_proj: Linear<B>,
    widths: [usize; 4],
    /// `[conv_dim, kernel]`.
    conv_weight: B::Tensor,
    kernel: usize,
    a_log: B::Tensor,
    dt_bias: B::Tensor,
    /// Per-head RMSNorm of the outputs, before the SiLU gate.
    norm: RmsNorm<B>,
    out_proj: Linear<B>,
    params: DeltaNetParams,
}

impl<B: Backend> DeltaNet<B> {
    /// Loads a block. `k_head_dim` comes from the config
    /// (`linear_key_head_dim`): the weights give the value head size (the
    /// norm), the number of value heads (`in_proj_a`) and the total key
    /// width, but not how that width splits into heads.
    pub async fn load<S: WeightSource>(
        loader: &Loader<'_, S, B>,
        prefix: &str,
        k_head_dim: Option<usize>,
        norm_eps: f64,
    ) -> Result<Self> {
        let names = DELTA_NET_NAMES.map(|n| format!("{prefix}.{n}"));
        let (in_proj, widths) = Linear::load_stacked(loader, &names).await?;
        let [qkv_width, z_width, b_width, a_width] = widths[..] else {
            return Err(ModelError::Weights(format!(
                "{prefix}: expected four input projections"
            )));
        };
        let norm = RmsNorm::load(loader, &format!("{prefix}.norm.weight"), norm_eps).await?;
        let v_head_dim = loader.num_elements(&format!("{prefix}.norm.weight"))?;
        let num_v_heads = a_width;
        let key_width = qkv_width.saturating_sub(z_width) / 2;
        let k_head_dim = k_head_dim.unwrap_or(v_head_dim);
        let params = DeltaNetParams {
            num_k_heads: key_width.checked_div(k_head_dim).unwrap_or(0),
            num_v_heads,
            k_head_dim,
            v_head_dim,
        };
        let (conv_weight, channels, kernel) =
            conv_weight(loader, &format!("{prefix}.conv1d.weight")).await?;
        let out_proj = Linear::load(loader, &format!("{prefix}.out_proj")).await?;
        if !params.is_valid()
            || b_width != num_v_heads
            || z_width != num_v_heads * v_head_dim
            || params.qkv_width() != qkv_width
            || channels != qkv_width
            || out_proj.in_features() != z_width
            || loader.num_elements(&format!("{prefix}.A_log"))? != num_v_heads
            || loader.num_elements(&format!("{prefix}.dt_bias"))? != num_v_heads
        {
            return Err(ModelError::Weights(format!(
                "{prefix}: inconsistent Gated DeltaNet shapes (in_proj widths {widths:?}, conv of {channels} channels, \
                 {num_v_heads} value heads of {v_head_dim}, key heads of {k_head_dim})"
            )));
        }
        Ok(Self {
            in_proj,
            widths: [qkv_width, z_width, b_width, a_width],
            conv_weight,
            kernel,
            a_log: loader.vector(&format!("{prefix}.A_log")).await?,
            dt_bias: loader.vector(&format!("{prefix}.dt_bias")).await?,
            norm,
            out_proj,
            params,
        })
    }

    /// The stacked input projection and the output projection.
    pub fn linears(&self) -> [&Linear<B>; 2] {
        [&self.in_proj, &self.out_proj]
    }

    /// Head counts and sizes.
    pub fn params(&self) -> &DeltaNetParams {
        &self.params
    }

    /// Kernel size of the short convolution.
    pub fn kernel(&self) -> usize {
        self.kernel
    }

    /// A zeroed recurrent state.
    pub(crate) fn zero_state(&self, b: &B) -> Result<B::Tensor> {
        let shape = self.params.state_shape();
        b.tensor(&vec![0.0; shape[0] * shape[1]], shape)
            .map_err(backend)
    }

    /// `x + deltanet(norm(x))` (or `x + post_norm(deltanet(norm(x)))`);
    /// updates the convolution history and the recurrent state.
    pub fn forward(
        &self,
        b: &B,
        x: &B::Tensor,
        norm: &RmsNorm<B>,
        conv: &mut B::ConvState,
        state: &mut Option<B::Tensor>,
        post_norm: Option<&RmsNorm<B>>,
    ) -> Result<B::Tensor> {
        self.forward_keeping(b, x, norm, conv, state, post_norm)
            .map(|(y, _)| y)
    }

    /// Like [`DeltaNet::forward`], also returning the inputs of the state
    /// update (the convolution input and the packed gates), which
    /// [`DeltaNet::replay`] runs again over a prefix of the rows.
    pub(crate) fn forward_keeping(
        &self,
        b: &B,
        x: &B::Tensor,
        norm: &RmsNorm<B>,
        conv: &mut B::ConvState,
        state: &mut Option<B::Tensor>,
        post_norm: Option<&RmsNorm<B>>,
    ) -> Result<(B::Tensor, [B::Tensor; 2])> {
        let proj = self.in_proj.forward_normed(b, x, norm)?;
        let [qkv_width, z_width, b_width, a_width] = self.widths;
        // `b` and `a` stay one tensor: the backend reads both from it
        // (a slice of the few columns of `a` alone may cost a copy).
        let [qkv, z, gates] = split3(b, &proj, &[qkv_width, z_width, b_width + a_width])?;
        let y = self.recur(b, &qkv, &gates, conv, state)?;
        let y = self.norm.forward_swiglu(b, &y, &z)?;
        let out = self.out_proj.forward_residual(b, &y, x, post_norm)?;
        Ok((out, [qkv, gates]))
    }

    /// The convolution and the recurrence over `qkv` (before the
    /// convolution) and `gates`, updating the layer's state.
    fn recur(
        &self,
        b: &B,
        qkv: &B::Tensor,
        gates: &B::Tensor,
        conv: &mut B::ConvState,
        state: &mut Option<B::Tensor>,
    ) -> Result<B::Tensor> {
        let qkv = b
            .causal_conv1d(qkv, &self.conv_weight, None, conv)
            .map_err(backend)?;
        // Taken out of the layer state so the backend may update it in
        // place when nothing else holds it.
        let current = match state.take() {
            Some(s) => s,
            None => self.zero_state(b)?,
        };
        let (y, next) = b
            .gated_delta_net_packed(
                &qkv,
                gates,
                &self.a_log,
                &self.dt_bias,
                current,
                &self.params,
            )
            .map_err(backend)?;
        *state = Some(next);
        Ok(y)
    }

    /// Updates the state over the first `rows` rows of inputs kept by
    /// [`DeltaNet::forward_keeping`], as that pass did: the same history
    /// and state as the pass had after those rows.
    pub(crate) fn replay(
        &self,
        b: &B,
        [qkv, gates]: &[B::Tensor; 2],
        rows: usize,
        conv: &mut B::ConvState,
        state: &mut Option<B::Tensor>,
    ) -> Result<()> {
        let qkv = b.slice_rows(qkv, 0, rows).map_err(backend)?;
        let gates = b.slice_rows(gates, 0, rows).map_err(backend)?;
        self.recur(b, &qkv, &gates, conv, state).map(|_| ())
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
    /// Loads the gate, up and down projections `{prefix}.{name}`.
    pub async fn load<S: WeightSource>(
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

    /// `x + mlp(norm(x))` (or `x + post_norm(mlp(norm(x)))`).
    pub fn forward(
        &self,
        b: &B,
        x: &B::Tensor,
        norm: &RmsNorm<B>,
        post_norm: Option<&RmsNorm<B>>,
    ) -> Result<B::Tensor> {
        let gate_up = self.gate_up.forward_normed(b, x, norm)?;
        let parts = b
            .split_cols(&gate_up, &[self.hidden, self.hidden])
            .map_err(backend)?;
        let [gate, up] = <[_; 2]>::try_from(parts)
            .map_err(|_| ModelError::Weights("split did not yield two parts".to_owned()))?;
        if self.down.bias.is_none() && !self.down.has_lora() {
            let w = self.down.weight.borrow();
            return match post_norm {
                None => b.swiglu_matmul_add(&gate, &up, &w, x).map_err(backend),
                Some(norm) => {
                    let y = b.swiglu_matmul(&gate, &up, &w).map_err(backend)?;
                    norm.forward_add(b, &y, x)
                }
            };
        }
        let h = b.swiglu(&gate, &up).map_err(backend)?;
        self.down.forward_residual(b, &h, x, post_norm)
    }
}

/// The token-mixing part of a decoder layer.
pub enum Mixer<B: Backend> {
    Attention(Attention<B>),
    ShortConv(ShortConv<B>),
    DeltaNet(DeltaNet<B>),
}

impl<B: Backend> Mixer<B> {
    /// Whether the layer carries state that cannot be rewound to an earlier
    /// position: convolution histories, DeltaNet states, and ring buffers
    /// (which drop old positions).
    pub fn is_recurrent(&self) -> bool {
        match self {
            Self::Attention(attn) => attn.sliding_window().is_some(),
            Self::ShortConv(_) | Self::DeltaNet(_) => true,
        }
    }
}

/// Inputs of a recurrent layer's state update kept from a pass
/// ([`DecoderLayer::forward_keeping`]), so that its state can be brought
/// to the end of any prefix of the pass's rows again without running the
/// layer's projections ([`DecoderLayer::replay`]).
pub(crate) enum Replay<B: Backend> {
    /// The short convolution's input projection.
    Conv(B::Tensor),
    /// The Gated DeltaNet convolution input and packed gates.
    DeltaNet([B::Tensor; 2]),
}

/// Per-layer inference state matching a [`Mixer`].
pub enum LayerState<B: Backend> {
    /// Keys and values (a ring buffer for sliding-window layers).
    Attention(B::KvCache),
    /// Short-convolution history.
    Conv(B::ConvState),
    /// Convolution history and recurrent state (`None`: zeros, allocated on
    /// first use).
    DeltaNet {
        conv: B::ConvState,
        state: Option<B::Tensor>,
    },
}

/// Pre-norm decoder layer:
/// `h = x + mixer(norm(x))`, `out = h + mlp(norm(h))`, with optional norms
/// of the mixer and MLP outputs before their residual adds (LFM3's
/// sandwich norms).
pub struct DecoderLayer<B: Backend> {
    pub(crate) mixer_norm: RmsNorm<B>,
    pub(crate) mixer: Mixer<B>,
    pub(crate) post_mixer_norm: Option<RmsNorm<B>>,
    pub(crate) mlp_norm: RmsNorm<B>,
    pub(crate) mlp: Mlp<B>,
    pub(crate) post_mlp_norm: Option<RmsNorm<B>>,
}

impl<B: Backend> DecoderLayer<B> {
    /// A layer from its blocks: `h = x + mixer(mixer_norm(x))`,
    /// `out = h + mlp(mlp_norm(h))`, with the optional post norms applied
    /// to the mixer and MLP outputs before their residual adds.
    pub fn new(
        mixer_norm: RmsNorm<B>,
        mixer: Mixer<B>,
        post_mixer_norm: Option<RmsNorm<B>>,
        mlp_norm: RmsNorm<B>,
        mlp: Mlp<B>,
        post_mlp_norm: Option<RmsNorm<B>>,
    ) -> Self {
        Self {
            mixer_norm,
            mixer,
            post_mixer_norm,
            mlp_norm,
            mlp,
            post_mlp_norm,
        }
    }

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
            Mixer::DeltaNet(net) => net.linears().to_vec(),
        };
        linears.extend(self.mlp.linears());
        linears
    }

    /// Whether the mixer and MLP outputs are normalized before their
    /// residual adds.
    pub fn has_sandwich_norms(&self) -> bool {
        self.post_mixer_norm.is_some()
    }

    /// A fresh state for this layer, holding up to `capacity` positions.
    pub fn new_state(&self, b: &B, capacity: usize) -> Result<LayerState<B>> {
        self.new_state_with(b, capacity, capacity, &KvCacheOptions::default())
    }

    /// Like [`DecoderLayer::new_state`], with a full-attention cache of
    /// `rows` positions stored as `options` says (KV eviction holds fewer
    /// rows than the context's `capacity` positions).
    pub fn new_state_with(
        &self,
        b: &B,
        rows: usize,
        capacity: usize,
        options: &KvCacheOptions,
    ) -> Result<LayerState<B>> {
        Ok(match &self.mixer {
            Mixer::Attention(attn) => LayerState::Attention(match attn.sliding_window() {
                Some(_) => attn.new_cache(b, capacity)?,
                None => attn.new_cache_with(b, rows, options)?,
            }),
            Mixer::ShortConv(conv) => LayerState::Conv(
                b.conv_state(conv.channels(), conv.kernel())
                    .map_err(backend)?,
            ),
            Mixer::DeltaNet(net) => LayerState::DeltaNet {
                conv: b
                    .conv_state(net.params().qkv_width(), net.kernel())
                    .map_err(backend)?,
                state: None,
            },
        })
    }

    /// Runs the rows of `x` (RoPE positions `positions`, one or three per
    /// row as [`Attention::forward`] takes them; the first row at
    /// `start_pos` of the sequence) through the layer, updating its state.
    pub fn forward(
        &self,
        b: &B,
        x: &B::Tensor,
        state: &mut LayerState<B>,
        positions: &[u32],
        start_pos: usize,
    ) -> Result<B::Tensor> {
        let post = self.post_mixer_norm.as_ref();
        let h = match (&self.mixer, state) {
            (Mixer::Attention(attn), LayerState::Attention(cache)) => {
                attn.forward(b, x, &self.mixer_norm, cache, positions, start_pos, post)?
            }
            (Mixer::ShortConv(conv), LayerState::Conv(conv_state)) => {
                conv.forward(b, x, &self.mixer_norm, conv_state, post)?
            }
            (Mixer::DeltaNet(net), LayerState::DeltaNet { conv, state }) => {
                net.forward(b, x, &self.mixer_norm, conv, state, post)?
            }
            _ => {
                return Err(ModelError::State(
                    "layer state does not match the layer kind".to_owned(),
                ));
            }
        };
        self.mlp
            .forward(b, &h, &self.mlp_norm, self.post_mlp_norm.as_ref())
    }

    /// Like [`DecoderLayer::forward`], also returning what
    /// [`DecoderLayer::replay`] needs to bring a convolution or Gated
    /// DeltaNet state to any prefix of these rows again (`None` for
    /// attention layers).
    pub(crate) fn forward_keeping(
        &self,
        b: &B,
        x: &B::Tensor,
        state: &mut LayerState<B>,
        positions: &[u32],
        start_pos: usize,
    ) -> Result<(B::Tensor, Option<Replay<B>>)> {
        let post = self.post_mixer_norm.as_ref();
        let (h, kept) = match (&self.mixer, state) {
            (Mixer::ShortConv(conv), LayerState::Conv(conv_state)) => {
                let (h, bcx) = conv.forward_keeping(b, x, &self.mixer_norm, conv_state, post)?;
                (h, Some(Replay::Conv(bcx)))
            }
            (Mixer::DeltaNet(net), LayerState::DeltaNet { conv, state }) => {
                let (h, kept) = net.forward_keeping(b, x, &self.mixer_norm, conv, state, post)?;
                (h, Some(Replay::DeltaNet(kept)))
            }
            (_, state) => return Ok((self.forward(b, x, state, positions, start_pos)?, None)),
        };
        let out = self
            .mlp
            .forward(b, &h, &self.mlp_norm, self.post_mlp_norm.as_ref())?;
        Ok((out, kept))
    }

    /// Brings the state of a convolution or Gated DeltaNet layer, as it
    /// was before the pass that kept `kept`, to the end of that pass's
    /// first `rows` rows.
    pub(crate) fn replay(
        &self,
        b: &B,
        state: &mut LayerState<B>,
        kept: &Replay<B>,
        rows: usize,
    ) -> Result<()> {
        match (&self.mixer, state, kept) {
            (Mixer::ShortConv(conv), LayerState::Conv(conv_state), Replay::Conv(bcx)) => {
                conv.replay(b, bcx, rows, conv_state)
            }
            (
                Mixer::DeltaNet(net),
                LayerState::DeltaNet { conv, state },
                Replay::DeltaNet(kept),
            ) => net.replay(b, kept, rows, conv, state),
            _ => Err(ModelError::State(
                "kept layer inputs do not match the layer kind".to_owned(),
            )),
        }
    }
}
