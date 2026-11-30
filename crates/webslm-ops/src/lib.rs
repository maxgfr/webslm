//! The compute backend abstraction.
//!
//! Model code in `webslm-models` is written once against [`Backend`] and runs
//! unchanged on the CPU (`webslm-cpu`) or, later, on WebGPU (`webslm-gpu`).
//!
//! # Design
//!
//! - **Backend-owned handles.** Activations ([`Backend::Tensor`]), weights
//!   ([`Backend::Weight`], possibly block-quantized), KV caches and
//!   convolution states are opaque types chosen by each backend. A GPU
//!   backend keeps them in device buffers.
//! - **Deferred execution.** Every op takes `&self` and returns a new
//!   tensor; nothing forces a result back to the host. The only read is
//!   [`Backend::read`], which is `async` because a browser GPU can only map
//!   buffers asynchronously. A GPU backend records ops into a command encoder
//!   and submits on `read`, so a whole forward pass costs one submission and
//!   one readback (the final logits).
//! - **2-D activations.** Tensors are row-major `[rows, cols]` matrices of
//!   f32: one row per token, features along columns. Attention heads are
//!   contiguous column blocks (`[tokens, heads * head_dim]`), the layout
//!   `transformers` uses before its reshape.
//! - **Static dispatch.** The trait has associated types and an `async`
//!   method, so it is not object-safe. Models are generic over
//!   `B: Backend`; choosing a backend at run time (WebGPU when available,
//!   otherwise CPU) is done one level up, with an enum of concrete models.
//!
//! # Op set
//!
//! Embedding gather, matmul against a (quantized) weight, element-wise add
//! and multiply, RMSNorm (whole rows or per head, optional `1 + w` weight),
//! SwiGLU, RoPE (rotate-half layout, partial rotary, per-token positions),
//! softmax, GQA causal attention over a KV cache (optional sliding window),
//! depthwise causal conv1d with a rolling state, and column/row slicing.
//! Later milestones add the Gated DeltaNet step, GELU and LayerNorm, and
//! image patch embedding.

use std::future::Future;

pub mod conformance;
pub mod reference;

pub use webslm_core::{Dtype, HostWeight, WeightData, WeightFormat};

/// Shape of an activation tensor: `[rows, cols]`.
pub type Shape = [usize; 2];

/// Rotary position embedding of one attention layer.
///
/// Uses the "rotate half" layout of Hugging Face Llama, Qwen and LFM: within
/// each head, dimension `i < rotary_dim / 2` is rotated together with
/// dimension `i + rotary_dim / 2` by the angle `position * inv_freq[i]`.
/// Dimensions from `rotary_dim` to `head_dim` pass through unchanged
/// (partial rotary).
#[derive(Debug, Clone, PartialEq)]
pub struct Rope {
    /// Size of one head.
    pub head_dim: usize,
    /// Number of rotated dimensions per head (even, `<= head_dim`).
    pub rotary_dim: usize,
    /// `rotary_dim / 2` inverse frequencies.
    pub inv_freq: Vec<f32>,
    /// Factor applied to cos and sin (1 except for some scaled RoPE types).
    pub attention_scaling: f32,
}

/// Parameters of [`Backend::attention`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AttentionParams {
    /// Number of query heads.
    pub num_heads: usize,
    /// Number of key/value heads; query head `h` reads KV head
    /// `h / (num_heads / num_kv_heads)`.
    pub num_kv_heads: usize,
    /// Size of one head.
    pub head_dim: usize,
    /// Multiplier of the dot products, usually `1 / sqrt(head_dim)`.
    pub scale: f32,
    /// Absolute position of the first query row; query row `i` sits at
    /// `start_pos + i` and sees cache positions `0..=start_pos + i`.
    pub start_pos: usize,
    /// When set, a query at position `p` only sees keys at positions
    /// `j > p - window` (the last `window` positions, itself included), as
    /// in `transformers`' sliding-window attention.
    pub sliding_window: Option<usize>,
}

/// A compute backend able to run model graphs.
///
/// Shape errors (mismatched operands, out-of-range ids...) are reported
/// through [`Backend::Error`]; backends are free to report them lazily (a
/// GPU backend may validate when recording).
pub trait Backend {
    /// Activation tensor handle: f32, `[rows, cols]`. Cloning a handle must
    /// be cheap (a reference count, not a copy): models keep intermediate
    /// results such as hidden states by cloning.
    type Tensor: Clone;
    /// Weight matrix handle, stored in any [`WeightFormat`] the backend
    /// supports.
    type Weight;
    /// Key/value cache of one attention layer.
    type KvCache;
    /// Rolling input history of one causal convolution layer.
    type ConvState;
    /// Error raised by backend operations.
    type Error: std::error::Error + Send + Sync + 'static;

    /// Short, stable identifier for logs and diagnostics, e.g. `"cpu"`.
    fn name(&self) -> &'static str;

    /// Whether weights can be kept in `format` (otherwise the loader picks
    /// another one).
    fn supports_format(&self, format: WeightFormat) -> bool;

    /// Switches to (or away from) kernels whose results are reproducible
    /// bit for bit on every target the backend runs on, at some cost in
    /// speed. Returns `false` when the backend has no such mode, so that
    /// loaders refuse a deterministic request instead of silently running
    /// kernels that are not. The default implementation has none.
    fn set_deterministic(&mut self, deterministic: bool) -> bool {
        !deterministic
    }

    // ---- Memory -------------------------------------------------------

    /// Moves a weight matrix to the backend.
    fn upload_weight(&self, weight: HostWeight) -> Result<Self::Weight, Self::Error>;

    /// `[rows, cols]` of a weight.
    fn weight_shape(&self, weight: &Self::Weight) -> Shape;

    /// Creates an activation tensor from host data (`data.len()` must be
    /// `rows * cols`). Also used for small parameters such as norm weights.
    fn tensor(&self, data: &[f32], shape: Shape) -> Result<Self::Tensor, Self::Error>;

    /// Shape of a tensor.
    fn shape(&self, tensor: &Self::Tensor) -> Shape;

    /// Reads a tensor back to the host. This is the only synchronization
    /// point: GPU backends flush pending work here.
    fn read(&self, tensor: &Self::Tensor) -> impl Future<Output = Result<Vec<f32>, Self::Error>>;

    // ---- Ops ------------------------------------------------------------

    /// Gathers rows `ids` of `table` (`[vocab, dim]`) into `[ids.len(), dim]`.
    fn embedding(&self, table: &Self::Weight, ids: &[u32]) -> Result<Self::Tensor, Self::Error>;

    /// `x · Wᵀ`: `x` is `[m, k]`, `w` is `[n, k]`, the result `[m, n]`.
    /// `m == 1` is the decode path.
    fn matmul(&self, x: &Self::Tensor, w: &Self::Weight) -> Result<Self::Tensor, Self::Error>;

    /// Element-wise `a + b`. `b` may also be a single row (`[1, cols]`),
    /// broadcast over the rows of `a` (bias addition).
    fn add(&self, a: &Self::Tensor, b: &Self::Tensor) -> Result<Self::Tensor, Self::Error>;

    /// Element-wise `a * b`, with the same broadcasting as [`Backend::add`].
    fn mul(&self, a: &Self::Tensor, b: &Self::Tensor) -> Result<Self::Tensor, Self::Error>;

    /// RMSNorm over groups of `d` consecutive columns, where `d` is the
    /// length of `weight` (`[1, d]`): `x / sqrt(mean(x²) + eps) * w`, or
    /// `* (1 + w)` with `unit_offset` (Gemma). With `d == cols` this is the
    /// usual per-token norm; with `d == head_dim` it normalizes each head
    /// separately (Qwen3 and LFM2 q/k norms).
    fn rms_norm(
        &self,
        x: &Self::Tensor,
        weight: &Self::Tensor,
        eps: f32,
        unit_offset: bool,
    ) -> Result<Self::Tensor, Self::Error>;

    /// `silu(gate) * up`, element-wise (SwiGLU).
    fn swiglu(&self, gate: &Self::Tensor, up: &Self::Tensor) -> Result<Self::Tensor, Self::Error>;

    /// Numerically stable softmax along each row.
    fn softmax(&self, x: &Self::Tensor) -> Result<Self::Tensor, Self::Error>;

    /// Applies RoPE to `x` (`[m, heads * head_dim]`); row `i` is rotated for
    /// position `positions[i]`.
    fn rope(
        &self,
        x: &Self::Tensor,
        positions: &[u32],
        rope: &Rope,
    ) -> Result<Self::Tensor, Self::Error>;

    /// An empty KV cache for `num_kv_heads` heads of `head_dim`. `capacity`
    /// is the largest number of positions it will hold (GPU backends
    /// allocate it up front).
    fn kv_cache(
        &self,
        num_kv_heads: usize,
        head_dim: usize,
        capacity: usize,
    ) -> Result<Self::KvCache, Self::Error>;

    /// Number of positions held.
    fn kv_len(&self, cache: &Self::KvCache) -> usize;

    /// Forgets every position from `len` on (no-op if already shorter).
    fn kv_truncate(&self, cache: &mut Self::KvCache, len: usize);

    /// Appends the keys and values (`[m, num_kv_heads * head_dim]`) of `m`
    /// new positions.
    fn kv_append(
        &self,
        cache: &mut Self::KvCache,
        k: &Self::Tensor,
        v: &Self::Tensor,
    ) -> Result<(), Self::Error>;

    /// Causal grouped-query attention of `q` (`[m, num_heads * head_dim]`)
    /// over `cache`, which must already hold the `m` new positions.
    /// Returns `[m, num_heads * head_dim]`.
    fn attention(
        &self,
        q: &Self::Tensor,
        cache: &Self::KvCache,
        params: &AttentionParams,
    ) -> Result<Self::Tensor, Self::Error>;

    /// A zeroed history for a depthwise convolution over `channels`
    /// channels with a `kernel`-tap filter.
    fn conv_state(&self, channels: usize, kernel: usize) -> Result<Self::ConvState, Self::Error>;

    /// Zeroes a convolution history.
    fn conv_reset(&self, state: &mut Self::ConvState);

    /// Depthwise causal conv1d over time. `x` is `[m, channels]`, `weight`
    /// is `[channels, kernel]` and `bias` `[1, channels]`:
    /// `y[t, c] = bias[c] + Σ_j weight[c, j] · x[t + j - (kernel - 1), c]`,
    /// where inputs before `t = 0` come from `state`, which is then updated
    /// with the last `kernel - 1` inputs.
    fn causal_conv1d(
        &self,
        x: &Self::Tensor,
        weight: &Self::Tensor,
        bias: Option<&Self::Tensor>,
        state: &mut Self::ConvState,
    ) -> Result<Self::Tensor, Self::Error>;

    /// Columns `start..start + len` of `x`.
    fn slice_cols(
        &self,
        x: &Self::Tensor,
        start: usize,
        len: usize,
    ) -> Result<Self::Tensor, Self::Error>;

    /// Rows `start..start + len` of `x`.
    fn slice_rows(
        &self,
        x: &Self::Tensor,
        start: usize,
        len: usize,
    ) -> Result<Self::Tensor, Self::Error>;

    /// Splits `x` along columns into consecutive pieces of the given widths
    /// (which must sum to `cols`).
    fn split_cols(
        &self,
        x: &Self::Tensor,
        widths: &[usize],
    ) -> Result<Vec<Self::Tensor>, Self::Error> {
        let mut start = 0;
        let mut parts = Vec::with_capacity(widths.len());
        for &width in widths {
            parts.push(self.slice_cols(x, start, width)?);
            start += width;
        }
        Ok(parts)
    }
}
