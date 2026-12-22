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
//! and multiply, sigmoid gating, RMSNorm (whole rows or per head, optional
//! `1 + w` weight), SwiGLU, RoPE (rotate-half layout, partial rotary,
//! per-token positions, multimodal M-RoPE), softmax, GQA causal attention
//! over a KV cache (optional sliding window, over a ring buffer of the last
//! positions), depthwise causal conv1d with a rolling state, the Gated
//! DeltaNet recurrence (Qwen3.5 linear attention), and column/row slicing
//! and row concatenation. Vision encoders add LayerNorm, GELU (exact and
//! tanh), bidirectional multi-head attention over a block of rows
//! (optionally restricted to a band around the diagonal, for the local
//! layers of text encoders such as ModernBERT), and
//! reshapes (pixel shuffles and patch merges are reshapes of rows put in
//! the right order on the host); patch embedding is a matmul of patches
//! flattened on the host. Image generation (diffusion UNets and their
//! autoencoders) adds 2-D convolutions, group norm, nearest-neighbour
//! upsampling, column concatenation and element-wise SiLU, ReLU and tanh
//! over images stored channels last (`[height * width, channels]`, one row
//! per pixel).

use std::future::Future;

use webslm_core::size::product;

pub mod conformance;
pub mod reference;
pub mod train;

pub use webslm_core::{Dtype, HostWeight, WeightData, WeightFormat};

/// Shape of an activation tensor: `[rows, cols]`.
pub type Shape = [usize; 2];

/// Rotary position embedding of one attention layer.
///
/// Uses the "rotate half" layout of Hugging Face Llama, Qwen and LFM: within
/// each head, dimension `i < rotary_dim / 2` is rotated together with
/// dimension `i + rotary_dim / 2` by the angle `position * inv_freq[i]`
/// (the product rounded to f32, like `transformers`). Dimensions from
/// `rotary_dim` to `head_dim` pass through unchanged (partial rotary).
///
/// **Positions.** Ops taking a `Rope` take `positions` too: one per row for
/// plain RoPE. Multimodal RoPE (M-RoPE, Qwen2-VL and Qwen3.5) gives each
/// row a temporal, a height and a width position, and each frequency reads
/// one of them ([`Rope::position_axes`]); `positions` then holds one block
/// of `rows` positions per axis, `positions[axis * rows + row]` (the layout
/// of `transformers`' `[3, seq]` position ids). Text tokens use the same
/// position on every axis ([`Rope::expand_positions`]).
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
    /// M-RoPE: the position axis (0 temporal, 1 height, 2 width) of each
    /// inverse frequency. Empty for plain RoPE.
    pub position_axes: Vec<u8>,
}

impl Rope {
    /// Plain RoPE with `inv_freq.len() * 2` rotated dimensions.
    pub fn new(head_dim: usize, inv_freq: Vec<f32>) -> Self {
        Self {
            head_dim,
            rotary_dim: inv_freq.len() * 2,
            inv_freq,
            attention_scaling: 1.0,
            position_axes: Vec::new(),
        }
    }

    /// Number of positions given per row: 3 with M-RoPE, else 1.
    pub fn axes(&self) -> usize {
        if self.position_axes.is_empty() { 1 } else { 3 }
    }

    /// Checks that `positions` holds [`Rope::axes`] positions for each of
    /// `rows` rows, and that the frequencies fit the head.
    pub fn check(&self, positions: &[u32], rows: usize) -> bool {
        let half = self.rotary_dim / 2;
        positions.len() == self.axes() * rows
            && self.head_dim > 0
            && self.rotary_dim <= self.head_dim
            && self.inv_freq.len() == half
            && (self.position_axes.is_empty()
                || (self.position_axes.len() == half && self.position_axes.iter().all(|&a| a < 3)))
    }

    /// The position frequency `i` of row `row` rotates by, from `positions`
    /// laid out for `rows` rows (see [`Rope`]).
    pub fn position(&self, positions: &[u32], rows: usize, row: usize, i: usize) -> u32 {
        match self.position_axes.get(i) {
            Some(&axis) => positions[axis as usize * rows + row],
            None => positions[row],
        }
    }

    /// Positions of text tokens: `positions` itself for plain RoPE, repeated
    /// once per axis for M-RoPE.
    pub fn expand_positions(&self, positions: &[u32]) -> Vec<u32> {
        positions.repeat(self.axes())
    }
}

/// Shapes of [`Backend::gated_delta_net`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeltaNetParams {
    /// Number of query/key heads.
    pub num_k_heads: usize,
    /// Number of value heads (a multiple of `num_k_heads`); value head `h`
    /// reads query/key head `h / (num_v_heads / num_k_heads)`.
    pub num_v_heads: usize,
    /// Size of a query/key head.
    pub k_head_dim: usize,
    /// Size of a value head.
    pub v_head_dim: usize,
}

impl DeltaNetParams {
    /// Width of the convolved `[q | k | v]` input.
    pub fn qkv_width(&self) -> usize {
        2 * self.num_k_heads * self.k_head_dim + self.num_v_heads * self.v_head_dim
    }

    /// Shape of the recurrent state: one `k_head_dim x v_head_dim` matrix
    /// per value head, row-major.
    pub fn state_shape(&self) -> Shape {
        [self.num_v_heads, self.k_head_dim * self.v_head_dim]
    }

    /// Whether the head counts are consistent.
    pub fn is_valid(&self) -> bool {
        self.num_k_heads > 0
            && self.k_head_dim > 0
            && self.v_head_dim > 0
            && self.num_v_heads.is_multiple_of(self.num_k_heads)
            && self.num_v_heads > 0
    }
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

/// The GELU variant of [`Backend::gelu`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Gelu {
    /// `x · Φ(x)` with the exact error function (`nn.GELU()`, `"gelu"`).
    Erf,
    /// `0.5 x (1 + tanh(√(2/π) (x + 0.044715 x³)))` (`"gelu_pytorch_tanh"`,
    /// `"gelu_new"`).
    Tanh,
}

impl Gelu {
    /// The variant of a Hugging Face `hidden_act` name, `None` for other
    /// activations.
    pub fn from_hidden_act(name: &str) -> Option<Self> {
        match name {
            "gelu" | "gelu_python" => Some(Self::Erf),
            "gelu_pytorch_tanh" | "gelu_new" | "gelu_fast" => Some(Self::Tanh),
            _ => None,
        }
    }
}

/// Parameters of [`Backend::encoder_attention`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EncoderAttentionParams {
    /// Number of heads (queries, keys and values alike).
    pub num_heads: usize,
    /// Size of one head.
    pub head_dim: usize,
    /// Multiplier of the dot products, usually `1 / sqrt(head_dim)`.
    pub scale: f32,
    /// When set, query row `i` only sees the key rows `j` with
    /// `|i - j| <= window` (a band around the diagonal: ModernBERT's local
    /// attention, whose `local_attention` is `2 * window`). `None`: every
    /// row sees every row.
    pub window: Option<usize>,
}

impl EncoderAttentionParams {
    /// The key rows `lo..hi` query row `row` sees among `keys` rows.
    pub fn key_range(&self, row: usize, keys: usize) -> std::ops::Range<usize> {
        match self.window {
            Some(w) => {
                row.saturating_sub(w).min(keys)..row.saturating_add(w.saturating_add(1)).min(keys)
            }
            None => 0..keys,
        }
    }
}

/// Parameters of [`Backend::sequence_attention`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SequenceAttentionParams {
    /// Number of query heads.
    pub num_heads: usize,
    /// Number of key/value heads; query head `h` reads key/value head
    /// `h / (num_heads / num_kv_heads)`.
    pub num_kv_heads: usize,
    /// Size of one head.
    pub head_dim: usize,
    /// Multiplier of the dot products, usually `1 / sqrt(head_dim)`.
    pub scale: f32,
    /// When set, query row `i` sits at position `keys - queries + i` and
    /// only sees the keys at or before it (a causal text encoder over a
    /// whole prompt). Otherwise every query sees every key.
    pub causal: bool,
    /// When set, the scaled scores become `cap · tanh(score / cap)` before
    /// the softmax (Gemma 2's `attn_logit_softcapping`).
    pub softcap: Option<f32>,
}

impl SequenceAttentionParams {
    /// The key rows `0..end` query row `row` sees among `keys` keys for
    /// `queries` queries.
    pub fn key_end(&self, row: usize, queries: usize, keys: usize) -> usize {
        if self.causal {
            (keys + row + 1).saturating_sub(queries).min(keys)
        } else {
            keys
        }
    }

    /// `cap · tanh(score / cap)` with the soft cap, else `score`.
    pub fn cap(&self, score: f32) -> f32 {
        match self.softcap {
            Some(cap) if cap > 0.0 => cap * (score / cap).tanh(),
            _ => score,
        }
    }
}

/// Parameters of [`Backend::linear_attention`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LinearAttentionParams {
    /// Number of heads (queries, keys and values alike).
    pub num_heads: usize,
    /// Size of one head.
    pub head_dim: usize,
    /// Added to each row's normalizer (Sana and DC-AE use `1e-15`).
    pub eps: f32,
}

/// Geometry of [`Backend::conv2d`]: a square kernel over an image stored
/// channels last, `[height * width, in_channels]` with pixel `(y, x)` in
/// row `y * width + x`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Conv2dParams {
    /// Input height in pixels.
    pub height: usize,
    /// Input width in pixels.
    pub width: usize,
    /// Input channels (the columns of the input).
    pub in_channels: usize,
    /// Kernel size (the kernel is `kernel x kernel`).
    pub kernel: usize,
    /// Step between two output pixels, in input pixels.
    pub stride: usize,
    /// Zero padding added on every side.
    pub padding: usize,
}

impl Conv2dParams {
    /// A stride-1 convolution that keeps the size (`padding = kernel / 2`).
    pub fn same(height: usize, width: usize, in_channels: usize, kernel: usize) -> Self {
        Self {
            height,
            width,
            in_channels,
            kernel,
            stride: 1,
            padding: kernel / 2,
        }
    }

    /// Whether the geometry yields at least one output pixel.
    pub fn is_valid(&self) -> bool {
        self.kernel > 0
            && self.stride > 0
            && self.in_channels > 0
            && self.height + 2 * self.padding >= self.kernel
            && self.width + 2 * self.padding >= self.kernel
    }

    /// Output height (valid geometries only).
    pub fn out_height(&self) -> usize {
        (self.height + 2 * self.padding - self.kernel) / self.stride + 1
    }

    /// Output width (valid geometries only).
    pub fn out_width(&self) -> usize {
        (self.width + 2 * self.padding - self.kernel) / self.stride + 1
    }

    /// Values of one input patch, the columns of the weight:
    /// `kernel * kernel * in_channels`.
    pub fn patch_len(&self) -> usize {
        self.kernel * self.kernel * self.in_channels
    }
}

/// Reorders a PyTorch convolution weight, `[out, in, kernel, kernel]`
/// row-major, into the layout of [`Backend::conv2d`]: `[out, kernel *
/// kernel * in]`, tap `(ky, kx)` of input channel `c` at column
/// `(ky * kernel + kx) * in + c`.
pub fn conv2d_weight_layout(values: &[f32], out: usize, inputs: usize, kernel: usize) -> Vec<f32> {
    let taps = kernel * kernel;
    debug_assert_eq!(values.len(), out * inputs * taps);
    let mut w = vec![0f32; values.len()];
    for o in 0..out {
        for c in 0..inputs {
            for t in 0..taps {
                w[o * taps * inputs + t * inputs + c] = values[(o * inputs + c) * taps + t];
            }
        }
    }
    w
}

/// The element-wise function of [`Backend::unary`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Unary {
    /// `x · sigmoid(x)`.
    Silu,
    /// `max(x, 0)`.
    Relu,
    /// `tanh(x)`.
    Tanh,
}

/// Precision of the activations multiplied against block-quantized weights
/// (`Q8_0` and the 4-bit formats); f32, f16 and bf16 weights always meet
/// f32 activations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Activations {
    /// Whatever the backend runs fastest. The CPU backend quantizes the
    /// activations once per matmul (to 14 bits against `Q8_0`, to 8 bits
    /// against the 4-bit formats) and runs exact integer dot products, like
    /// ggml's `vec_dot_type`; the WebGPU backend keeps them in f32.
    #[default]
    Quantized,
    /// f32 activations: each weight value is dequantized in f32 (`d · q`
    /// for `Q8_0`, exactly the value [`HostWeight::dequantize`] gives) and
    /// multiplied by the f32 activations. On weights that hold exact `Q8_0`
    /// values (a `Q8_0` model dequantized to f32), `Q8_0` then computes what
    /// f32 weights compute, with the memory footprint of `Q8_0`.
    F32,
}

impl Activations {
    /// `"quantized"` or `"f32"`, as [`str::parse`] reads it.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Quantized => "quantized",
            Self::F32 => "f32",
        }
    }
}

impl std::fmt::Display for Activations {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for Activations {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "quantized" => Ok(Self::Quantized),
            "f32" => Ok(Self::F32),
            other => Err(format!("activations `{other}` (expected quantized or f32)")),
        }
    }
}

/// What a backend knows about the memory it can use. Every field is
/// `None` when unknown (the CPU backend leaves memory to the OS).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MemoryLimits {
    /// Bytes the device can hold with good performance: weights, caches
    /// and activations together.
    pub budget: Option<u64>,
    /// Where [`MemoryLimits::budget`] comes from, for error messages, e.g.
    /// `"Metal recommendedMaxWorkingSetSize"`.
    pub budget_source: Option<String>,
    /// Largest single buffer the device can allocate (and bind). KV caches
    /// are split into pages below it, so a long context never needs a
    /// larger buffer.
    pub max_buffer: Option<u64>,
}

/// Positions an int8 KV cache quantizes together: keys get one scale and
/// minimum per channel over a group of this many positions.
pub const KV_GROUP: usize = 32;

/// Most recent positions an int8 KV cache keeps in f32 by default (KIVI's
/// residual length).
pub const DEFAULT_KV_RESIDUAL: usize = 128;

/// Channels of one head that share a minimum and a step in an int4 KV
/// cache ([`KvDtype::Int4`]): the largest power of two dividing `head_dim`,
/// at most 64 (64 for the usual head sizes 64, 128 and 256).
pub fn kv_int4_channel_group(head_dim: usize) -> usize {
    (1usize << head_dim.max(1).trailing_zeros()).min(64)
}

/// Channels one Hadamard rotation of an int4 KV cache ([`KvDtype::Int4`])
/// mixes: the largest power of two dividing `head_dim` (the whole head for
/// the usual sizes), the head being rotated block by block otherwise.
pub fn kv_rotation_block(head_dim: usize) -> usize {
    1usize << head_dim.max(1).trailing_zeros()
}

/// How a KV cache stores keys and values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum KvDtype {
    /// f32, as computed.
    #[default]
    F32,
    /// 8 bits per value in the KIVI layout (arXiv 2402.02750): keys are
    /// quantized per channel (one minimum and scale per channel over each
    /// group of [`KV_GROUP`] positions: keys have outlier channels),
    /// values per position (one minimum and scale per position and head);
    /// the most recent positions stay in f32 (see
    /// [`KvCacheOptions::residual`]). About 3.4 times smaller than f32 at
    /// a head size of 64, 3.6 times at 128.
    ///
    /// Each value is stored as `q = floor((x - min) · 255 / (max - min) +
    /// 0.5)` clamped to `0..=255` and read back as `min + q · (max - min)
    /// / 255`, in f32 ([`reference::KiviCache`] is the ground truth).
    Int8,
    /// 4 bits per value, with the f32 residual and the groups of
    /// [`KV_GROUP`] positions of [`KvDtype::Int8`]. About 6.7 times
    /// smaller than f32 at a head size of 64, twice as small as int8.
    /// Each group of positions is stored per KV head as:
    ///
    /// - keys per channel over the group (KIVI, arXiv 2402.02750): an f16
    ///   minimum and step per channel, so that a channel's offset (what
    ///   smoothing by the mean key removes, arXiv 2410.02367) and an
    ///   outlier channel's range cost no levels to the others;
    /// - values rotated (arXiv 2504.19874), then per position in groups of
    ///   [`kv_int4_channel_group`] channels with an f16 minimum and step:
    ///   the rotation `R = H · S / sqrt(b)` (`S` a diagonal of ±1 signs,
    ///   [`reference::kv_rotation_sign`], `H` the Walsh–Hadamard matrix of
    ///   [`kv_rotation_block`] `b` channels) spreads outlier channels over
    ///   the whole head, so that 16 levels per position cover them.
    ///
    /// A value is stored as `q = floor((x - min) · (1 / step) + 0.5)`
    /// clamped to `0..=15` and read back as `min + q · step`. Attention
    /// never rotates values back one by one: it sums the weighted rotated
    /// values and rotates the sum back once per query and head
    /// (`Σ w v = Rᵀ Σ w Rv`). [`reference::KiviCache`] is the ground
    /// truth. Head sizes must be multiples of 8.
    Int4,
}

impl KvDtype {
    /// `"f32"`, `"int8"` or `"int4"`, as [`str::parse`] reads it.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::Int8 => "int8",
            Self::Int4 => "int4",
        }
    }

    /// Whether positions are quantized (int8 or int4) behind an f32
    /// residual.
    pub fn is_quantized(self) -> bool {
        self != Self::F32
    }
}

impl std::fmt::Display for KvDtype {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for KvDtype {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "f32" => Ok(Self::F32),
            "int8" | "i8" | "q8" => Ok(Self::Int8),
            "int4" | "i4" | "q4" => Ok(Self::Int4),
            other => Err(format!(
                "KV cache type `{other}` (expected f32, int8 or int4)"
            )),
        }
    }
}

/// Storage of a KV cache ([`Backend::kv_cache_with`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct KvCacheOptions {
    /// How keys and values are stored.
    pub dtype: KvDtype,
    /// [`KvDtype::Int8`] and [`KvDtype::Int4`] only: the most recent
    /// positions kept in f32,
    /// rounded up to a multiple of [`KV_GROUP`]. Positions are quantized
    /// a group at a time, once at least `residual` newer positions follow
    /// the group, so between `residual` and `residual + KV_GROUP - 1` of
    /// the latest positions are f32.
    pub residual: usize,
}

impl Default for KvCacheOptions {
    fn default() -> Self {
        Self {
            dtype: KvDtype::F32,
            residual: DEFAULT_KV_RESIDUAL,
        }
    }
}

impl KvCacheOptions {
    /// An int8 cache with the default residual.
    pub fn int8() -> Self {
        Self {
            dtype: KvDtype::Int8,
            ..Self::default()
        }
    }

    /// An int4 cache with the default residual.
    pub fn int4() -> Self {
        Self {
            dtype: KvDtype::Int4,
            ..Self::default()
        }
    }

    /// [`KvCacheOptions::residual`] rounded up to a multiple of
    /// [`KV_GROUP`].
    pub fn residual_positions(&self) -> usize {
        self.residual.next_multiple_of(KV_GROUP)
    }

    /// Positions quantized in an int8 or int4 cache holding `len` positions (all
    /// appended in order): whole groups followed by at least
    /// [`KvCacheOptions::residual_positions`] newer positions. 0 for f32.
    pub fn quantized_len(&self, len: usize) -> usize {
        match self.dtype {
            KvDtype::F32 => 0,
            KvDtype::Int8 | KvDtype::Int4 => {
                len.saturating_sub(self.residual_positions()) / KV_GROUP * KV_GROUP
            }
        }
    }

    /// Bytes of keys and values (with their scales) of one quantized
    /// position, or of one f32 position, for `num_kv_heads` heads of
    /// `head_dim` (a group's key scales spread over its positions).
    pub fn bytes_per_position(&self, num_kv_heads: usize, head_dim: usize) -> f64 {
        let width = product(&[num_kv_heads, head_dim]) as f64;
        match self.dtype {
            KvDtype::F32 => 2.0 * width * 4.0,
            // Two bytes per channel; per channel and group a key minimum
            // and scale; per position and head a value minimum and scale.
            KvDtype::Int8 => {
                2.0 * width + width * 8.0 / KV_GROUP as f64 + num_kv_heads as f64 * 8.0
            }
            // Half a byte per channel; per channel and group of positions
            // a key f16 minimum and step; per position and group of
            // channels a value f16 minimum and step.
            KvDtype::Int4 => {
                let groups = (head_dim / kv_int4_channel_group(head_dim)) as f64;
                width + width * 4.0 / KV_GROUP as f64 + num_kv_heads as f64 * groups * 4.0
            }
        }
    }

    /// Bytes of a cache holding `positions` positions: the quantized ones
    /// and the f32 residual (a ring of `residual + KV_GROUP` positions).
    pub fn bytes(&self, num_kv_heads: usize, head_dim: usize, positions: usize) -> u64 {
        // In 64 bits: the bytes of a long context do not fit in the `usize`
        // of wasm32.
        let f32_bytes =
            |positions: usize| product(&[positions, num_kv_heads, head_dim]).saturating_mul(2 * 4);
        match self.dtype {
            KvDtype::F32 => f32_bytes(positions),
            KvDtype::Int8 | KvDtype::Int4 => {
                let quantized = self.quantized_len(positions);
                let ring = (self.residual_positions() + KV_GROUP).min(positions);
                (self.bytes_per_position(num_kv_heads, head_dim) * quantized as f64).ceil() as u64
                    + f32_bytes(ring)
            }
        }
    }
}

/// A KV cache copied to the host ([`Backend::kv_export`]) in a layout every
/// backend reads back ([`Backend::kv_import`]) bit for bit, so that a cache
/// can be stored outside the backend (on disk, in another process) and
/// resumed later as if it had never left.
///
/// Positions `first..len` are held in f32 in [`KvSnapshot::keys`] and
/// [`KvSnapshot::values`], as stored: for a cache that keeps every
/// position, `first` is 0 (f32) or the positions quantized (int8 or int4,
/// whose codes and scales are in [`KvSnapshot::int8`] or
/// [`KvSnapshot::int4`]); for a ring
/// ([`Backend::kv_cache_ring`]), the last `min(len, slots)` positions,
/// read from their slots.
#[derive(Debug, Clone, PartialEq)]
pub struct KvSnapshot {
    /// KV heads.
    pub num_kv_heads: usize,
    /// Size of one head.
    pub head_dim: usize,
    /// Positions appended ([`Backend::kv_len`]).
    pub len: usize,
    /// Ring size of a sliding-window cache, 0 for a cache that keeps every
    /// position.
    pub slots: usize,
    /// How the cache stores keys and values.
    pub options: KvCacheOptions,
    /// First position of [`KvSnapshot::keys`] and [`KvSnapshot::values`].
    pub first: usize,
    /// Keys of positions `first..len`, `[len - first, num_kv_heads *
    /// head_dim]`, position-major (heads side by side).
    pub keys: Vec<f32>,
    /// Values, laid out like [`KvSnapshot::keys`].
    pub values: Vec<f32>,
    /// The quantized positions `0..first` of an int8 cache.
    pub int8: Option<KvInt8Snapshot>,
    /// The quantized positions `0..first` of an int4 cache (boxed: most
    /// snapshots have none).
    pub int4: Option<Box<KvInt4Snapshot>>,
}

/// The quantized positions of an int8 [`KvSnapshot`] (the KIVI layout of
/// [`KvDtype::Int8`]), one vector per KV head: for `n` positions of
/// `head_dim` channels, key and value codes `[n, head_dim]`; key scales
/// `[n / KV_GROUP, head_dim, 2]` (`min`, `step` per channel and group);
/// value scales `[n, 2]` (`min`, `step` per position).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct KvInt8Snapshot {
    /// Key codes per head.
    pub key_codes: Vec<Vec<u8>>,
    /// Key `(min, step)` pairs per head.
    pub key_scales: Vec<Vec<f32>>,
    /// Value codes per head.
    pub value_codes: Vec<Vec<u8>>,
    /// Value `(min, step)` pairs per head.
    pub value_scales: Vec<Vec<f32>>,
}

/// The quantized positions of an int4 [`KvSnapshot`] (the layout of
/// [`KvDtype::Int4`]), one vector per KV head: for `n` positions of
/// `head_dim` channels, key and value codes `[n, head_dim / 2]` (channel
/// `2i` in the low four bits of byte `i`; values rotated); key scales
/// `[n / KV_GROUP, head_dim, 2]` (f16 bits of the minimum and step per
/// group of positions and channel); value scales `[n, head_dim / g, 2]`
/// (per position and group of `g` channels, [`kv_int4_channel_group`]).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct KvInt4Snapshot {
    /// Key codes per head.
    pub key_codes: Vec<Vec<u8>>,
    /// Key `(min, step)` f16 pairs per head.
    pub key_scales: Vec<Vec<u16>>,
    /// Value codes per head.
    pub value_codes: Vec<Vec<u8>>,
    /// Value `(min, step)` f16 pairs per head.
    pub value_scales: Vec<Vec<u16>>,
}

impl KvSnapshot {
    /// Checks that the sizes agree with each other, so that importing
    /// never reads out of bounds (a snapshot may come from a file).
    pub fn validate(&self) -> Result<(), String> {
        let (kvh, d) = (self.num_kv_heads, self.head_dim);
        let width = kvh.checked_mul(d).ok_or("head sizes overflow")?;
        if width == 0 {
            return Err("a KV snapshot without heads".to_owned());
        }
        if self.first > self.len {
            return Err(format!(
                "first position {} after the length {}",
                self.first, self.len
            ));
        }
        let rows = self.len - self.first;
        let f32s = rows.checked_mul(width).ok_or("KV snapshot too large")?;
        if self.keys.len() != f32s || self.values.len() != f32s {
            return Err(format!(
                "{} key and {} value floats for {rows} positions of {width}",
                self.keys.len(),
                self.values.len()
            ));
        }
        if self.slots > 0 {
            if self.int8.is_some() || self.int4.is_some() || self.options.dtype != KvDtype::F32 {
                return Err("a quantized ring buffer".to_owned());
            }
            if rows != self.len.min(self.slots) {
                return Err(format!(
                    "a ring of {} slots holding {rows} of {} positions",
                    self.slots, self.len
                ));
            }
            return Ok(());
        }
        if self.options.dtype.is_quantized() && !self.first.is_multiple_of(KV_GROUP) {
            // Truncation may leave more positions quantized than appending
            // alone would, never a partial group.
            return Err(format!(
                "{} quantized positions, not whole groups of {KV_GROUP}",
                self.first
            ));
        }
        match (&self.int8, &self.int4, self.options.dtype) {
            (None, None, KvDtype::F32) if self.first == 0 => Ok(()),
            (None, Some(q), KvDtype::Int4) => {
                if !d.is_multiple_of(8) {
                    return Err(format!("an int4 snapshot of heads of {d}"));
                }
                let n = self.first;
                let value_scales = n * d / kv_int4_channel_group(d) * 2;
                let ok = |v: &Vec<Vec<u8>>, each: usize| {
                    v.len() == kvh && v.iter().all(|h| h.len() == each)
                };
                let ok_h = |v: &Vec<Vec<u16>>, each: usize| {
                    v.len() == kvh && v.iter().all(|h| h.len() == each)
                };
                if ok(&q.key_codes, n * d / 2)
                    && ok(&q.value_codes, n * d / 2)
                    && ok_h(&q.key_scales, n / KV_GROUP * d * 2)
                    && ok_h(&q.value_scales, value_scales)
                {
                    Ok(())
                } else {
                    Err(format!(
                        "int4 codes or scales of the wrong size for {n} positions"
                    ))
                }
            }
            (Some(q), None, KvDtype::Int8) => {
                let n = self.first;
                let ok = |v: &Vec<Vec<u8>>, each: usize| {
                    v.len() == kvh && v.iter().all(|h| h.len() == each)
                };
                let ok_f = |v: &Vec<Vec<f32>>, each: usize| {
                    v.len() == kvh && v.iter().all(|h| h.len() == each)
                };
                if ok(&q.key_codes, n * d)
                    && ok(&q.value_codes, n * d)
                    && ok_f(&q.key_scales, n / KV_GROUP * 2 * d)
                    && ok_f(&q.value_scales, 2 * n)
                {
                    Ok(())
                } else {
                    Err(format!(
                        "int8 codes or scales of the wrong size for {n} positions"
                    ))
                }
            }
            _ => Err(format!(
                "a {} snapshot with{} int8 and with{} int4 codes from position {}",
                self.options.dtype,
                if self.int8.is_some() { "" } else { "out" },
                if self.int4.is_some() { "" } else { "out" },
                self.first
            )),
        }
    }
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

    /// Chooses the precision of the activations multiplied against
    /// block-quantized weights (see [`Activations`]). Returns `false` when
    /// the backend cannot run `activations`, so that loaders refuse the
    /// request instead of silently running another precision. The default
    /// implementation only runs [`Activations::Quantized`].
    fn set_activations(&mut self, activations: Activations) -> bool {
        activations == Activations::Quantized
    }

    /// Kernel launches recorded so far, for backends that launch GPU
    /// kernels (diagnostics: at batch 1 their number, more than their
    /// work, sets decode speed). The default, for backends without
    /// kernel launches, is `None`.
    fn dispatches(&self) -> Option<u64> {
        None
    }

    // ---- Memory -------------------------------------------------------

    /// The memory the backend can use, checked by loaders before they
    /// upload anything. The default knows nothing.
    fn memory_limits(&self) -> MemoryLimits {
        MemoryLimits::default()
    }

    /// Waits for the work submitted so far and reports errors the backend
    /// learns about asynchronously: a GPU reports a failed allocation
    /// (out of memory) or a lost device after the call that caused it.
    /// Loaders call it once the weights are uploaded. The default, for
    /// backends that report errors as they happen, succeeds at once.
    fn synchronize(&self) -> impl Future<Output = Result<(), Self::Error>> {
        std::future::ready(Ok(()))
    }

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

    /// `x ⊙ sigmoid(gate)`: an output gate. `gate` is `[rows, cols]` (one
    /// gate per value, Qwen3.5 attention) or `[rows, groups]` with `groups`
    /// dividing `cols` (one gate per group of `cols / groups` consecutive
    /// columns: per-head gates, LFM3 attention).
    fn sigmoid_mul(
        &self,
        x: &Self::Tensor,
        gate: &Self::Tensor,
    ) -> Result<Self::Tensor, Self::Error>;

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

    /// An empty KV cache for a sliding-window layer that only needs the last
    /// `slots` positions: a ring buffer whose memory does not grow with the
    /// sequence (position `p` lives in slot `p % slots`). `capacity` is the
    /// largest number of positions it will see.
    ///
    /// [`kv_len`](Backend::kv_len) still counts every position appended, and
    /// [`attention`](Backend::attention) reads position `p` from its slot,
    /// so callers must not let a query look back further than the ring
    /// holds: with a window `w`, at most `slots - w + 1` positions can be
    /// appended and attended at once. [`kv_truncate`](Backend::kv_truncate)
    /// only rewinds the count; positions overwritten since are not
    /// restored, so a ring can only be truncated to a length whose last
    /// `w - 1` positions are still held (or to 0).
    ///
    /// The default keeps every position, like [`Backend::kv_cache`], which
    /// gives the same results with more memory.
    fn kv_cache_ring(
        &self,
        num_kv_heads: usize,
        head_dim: usize,
        slots: usize,
        capacity: usize,
    ) -> Result<Self::KvCache, Self::Error> {
        let _ = slots;
        self.kv_cache(num_kv_heads, head_dim, capacity)
    }

    /// Whether [`Backend::kv_cache_with`] can store caches as `dtype`
    /// (loaders refuse other requests). The default only stores f32.
    fn supports_kv_dtype(&self, dtype: KvDtype) -> bool {
        dtype == KvDtype::F32
    }

    /// An empty KV cache like [`Backend::kv_cache`], stored as `options`
    /// says (see [`KvDtype`]). Only called with a dtype the backend
    /// supports ([`Backend::supports_kv_dtype`]); the default, for
    /// backends that only store f32, is [`Backend::kv_cache`].
    fn kv_cache_with(
        &self,
        num_kv_heads: usize,
        head_dim: usize,
        capacity: usize,
        options: &KvCacheOptions,
    ) -> Result<Self::KvCache, Self::Error> {
        let _ = options;
        self.kv_cache(num_kv_heads, head_dim, capacity)
    }

    /// Bytes `cache` holds in memory now, for memory reports (a GPU counts
    /// its allocated buffers, which grow ahead of the positions held).
    /// `None` when the backend does not know, the default.
    fn kv_bytes(&self, cache: &Self::KvCache) -> Option<u64> {
        let _ = cache;
        None
    }

    /// KeyDiff scores (arXiv 2504.15364) of every position held: for each
    /// KV head, the cosine similarity between each key and the mean key of
    /// that head over the cache, as a `[num_kv_heads, kv_len]` tensor
    /// ([`reference::key_similarity`]). Keys close to the mean add little
    /// to the attention output; eviction drops them first. `None` when the
    /// backend cannot score caches (the default), or for a ring buffer.
    fn kv_key_similarity(
        &self,
        cache: &Self::KvCache,
    ) -> Option<Result<Self::Tensor, Self::Error>> {
        let _ = cache;
        None
    }

    /// Keeps, for each KV head, the positions listed in `rows` (one run of
    /// `rows.len() / num_kv_heads` strictly increasing indices below
    /// [`kv_len`](Backend::kv_len) per head, head 0 first) and drops the
    /// others: [`kv_len`](Backend::kv_len) becomes the run length, and
    /// attention sees the kept positions in order. Heads may keep different
    /// positions. An int8 cache requantizes what it keeps as if appended
    /// anew (positions read back as stored). `None` when the backend cannot
    /// evict (the default), or for a ring buffer.
    fn kv_retain(
        &self,
        cache: &mut Self::KvCache,
        rows: &[u32],
    ) -> Option<Result<(), Self::Error>> {
        let _ = (cache, rows);
        None
    }

    /// Number of positions held.
    fn kv_len(&self, cache: &Self::KvCache) -> usize;

    /// Forgets every position from `len` on (no-op if already shorter).
    /// An int8 cache keeps the positions it had quantized as stored: those
    /// that move back into its f32 residual hold their quantized values.
    fn kv_truncate(&self, cache: &mut Self::KvCache, len: usize);

    /// An independent copy of `cache` (same positions and capacity), used
    /// to fork a sequence or snapshot it. `None` when the backend cannot
    /// copy caches, which is the default.
    fn kv_copy(&self, cache: &Self::KvCache) -> Option<Result<Self::KvCache, Self::Error>> {
        let _ = cache;
        None
    }

    /// A host copy of `cache` ([`KvSnapshot`]), which
    /// [`kv_import`](Backend::kv_import) loads back bit for bit (persistent
    /// prefix caches). `None` when the backend cannot export this cache,
    /// which is the default.
    fn kv_export(
        &self,
        cache: &Self::KvCache,
    ) -> impl Future<Output = Option<Result<KvSnapshot, Self::Error>>> {
        let _ = cache;
        std::future::ready(None)
    }

    /// Loads `snapshot` into `cache`, an empty cache made like the one
    /// exported (same heads and head size, ring slots and storage, a
    /// capacity of at least `snapshot.len`): afterwards it attends, grows
    /// and exports exactly like the exported cache. An error when they do
    /// not match; `None` when the backend cannot import, the default.
    fn kv_import(
        &self,
        cache: &mut Self::KvCache,
        snapshot: &KvSnapshot,
    ) -> Option<Result<(), Self::Error>> {
        let _ = (cache, snapshot);
        None
    }

    /// The history of a convolution (`[kernel - 1, channels]`, oldest
    /// first), for [`conv_import`](Backend::conv_import). `None` by
    /// default.
    fn conv_export(
        &self,
        state: &Self::ConvState,
    ) -> impl Future<Output = Option<Result<Vec<f32>, Self::Error>>> {
        let _ = state;
        std::future::ready(None)
    }

    /// Replaces the history of `state` with `history` (as
    /// [`conv_export`](Backend::conv_export) returned it; an error when
    /// its size does not match). `None` by default.
    fn conv_import(
        &self,
        state: &mut Self::ConvState,
        history: &[f32],
    ) -> Option<Result<(), Self::Error>> {
        let _ = (state, history);
        None
    }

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

    /// An independent copy of a convolution history (see
    /// [`Backend::kv_copy`]). `None` by default.
    fn conv_copy(&self, state: &Self::ConvState) -> Option<Result<Self::ConvState, Self::Error>> {
        let _ = state;
        None
    }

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

    /// Stacks tensors with the same number of columns, rows of `parts[0]`
    /// first. `parts` must not be empty.
    fn concat_rows(&self, parts: &[Self::Tensor]) -> Result<Self::Tensor, Self::Error>;

    /// The same values, row-major, seen as `shape` (`rows * cols` must not
    /// change): `[n, d]` as `[n / s, s * d]` puts each run of `s`
    /// consecutive rows side by side (pixel shuffles, patch merges).
    fn reshape(&self, x: &Self::Tensor, shape: Shape) -> Result<Self::Tensor, Self::Error>;

    // ---- Vision encoders --------------------------------------------------

    /// LayerNorm of each row: `(x - mean) / sqrt(var + eps) · w + b`, the
    /// biased variance over the row, `weight` and `bias` `[1, cols]`.
    fn layer_norm(
        &self,
        x: &Self::Tensor,
        weight: &Self::Tensor,
        bias: Option<&Self::Tensor>,
        eps: f32,
    ) -> Result<Self::Tensor, Self::Error>;

    /// GELU of every value.
    fn gelu(&self, x: &Self::Tensor, kind: Gelu) -> Result<Self::Tensor, Self::Error>;

    /// Bidirectional multi-head attention of `q` over `k` and `v` (all
    /// `[rows, num_heads * head_dim]`, heads as contiguous column blocks):
    /// every row sees every row (or, with [`EncoderAttentionParams::window`],
    /// the rows of its band), `softmax(q kᵀ · scale) v` per head. Vision
    /// encoders call it once per image (or frame), text encoders once per
    /// sequence.
    fn encoder_attention(
        &self,
        q: &Self::Tensor,
        k: &Self::Tensor,
        v: &Self::Tensor,
        params: &EncoderAttentionParams,
    ) -> Result<Self::Tensor, Self::Error>;

    /// Multi-head attention of `q` (`[queries, num_heads * head_dim]`) over
    /// `k` and `v` (`[keys, num_kv_heads * head_dim]`, heads as contiguous
    /// column blocks): `softmax(cap(q kᵀ · scale)) v` per head, causal or
    /// bidirectional, with optional score soft-capping (see
    /// [`SequenceAttentionParams`]). Text encoders run it over a whole
    /// prompt, without a KV cache.
    fn sequence_attention(
        &self,
        q: &Self::Tensor,
        k: &Self::Tensor,
        v: &Self::Tensor,
        params: &SequenceAttentionParams,
    ) -> Result<Self::Tensor, Self::Error>;

    /// Linear attention (Sana's and EfficientViT's ReLU attention, the
    /// feature map applied by the caller): for each head, `out_i = (Σ_j
    /// (q_i · k_j) v_j) / (Σ_j q_i · k_j + eps)`, computed as `q_i · S /
    /// (q_i · z + eps)` with the head's state `S = Σ_j k_j ⊗ v_j` and `z =
    /// Σ_j k_j`. `q` is `[queries, num_heads * head_dim]`, `k` and `v`
    /// `[keys, num_heads * head_dim]`.
    fn linear_attention(
        &self,
        q: &Self::Tensor,
        k: &Self::Tensor,
        v: &Self::Tensor,
        params: &LinearAttentionParams,
    ) -> Result<Self::Tensor, Self::Error>;

    // ---- Image generation -------------------------------------------------
    //
    // Images are stored channels last: `[height * width, channels]`, pixel
    // `(y, x)` in row `y * width + x`.

    /// 2-D convolution of `x` (`[height * width, in_channels]`, see
    /// [`Conv2dParams`]) with `weight` (`[out_channels, kernel * kernel *
    /// in_channels]`, laid out by [`conv2d_weight_layout`]) plus `bias`
    /// (`[1, out_channels]`): `[out_height * out_width, out_channels]`.
    /// Pixels outside the image read as zero.
    fn conv2d(
        &self,
        x: &Self::Tensor,
        weight: &Self::Weight,
        bias: Option<&Self::Tensor>,
        params: &Conv2dParams,
    ) -> Result<Self::Tensor, Self::Error>;

    /// Depthwise 2-D convolution of an image (`x`: `[height * width,
    /// channels]`, see [`Conv2dParams`], whose `in_channels` is the channel
    /// count): each channel convolved with its own `kernel x kernel` filter,
    /// `weight` `[channels, kernel * kernel]` (tap `(ky, kx)` at column `ky *
    /// kernel + kx`, PyTorch's `[channels, 1, k, k]` flattened), plus
    /// `bias` (`[1, channels]`). Returns `[out_height * out_width,
    /// channels]`; pixels outside the image read as zero.
    fn depthwise_conv2d(
        &self,
        x: &Self::Tensor,
        weight: &Self::Tensor,
        bias: Option<&Self::Tensor>,
        params: &Conv2dParams,
    ) -> Result<Self::Tensor, Self::Error>;

    /// Group normalization of an image (`[pixels, channels]`): the channels
    /// split into `groups` runs of consecutive channels, each normalized
    /// over all its values (every pixel, every channel of the group) with
    /// the biased variance, then scaled by `weight` and shifted by `bias`
    /// (both `[1, channels]`), and followed by a SiLU when `silu` is set.
    fn group_norm(
        &self,
        x: &Self::Tensor,
        weight: &Self::Tensor,
        bias: &Self::Tensor,
        groups: usize,
        eps: f32,
        silu: bool,
    ) -> Result<Self::Tensor, Self::Error>;

    /// Nearest-neighbour upsampling of an image (`[height * width,
    /// channels]`) by an integer `factor` along both axes: output pixel
    /// `(y, x)` is input pixel `(y / factor, x / factor)`.
    fn upsample_nearest(
        &self,
        x: &Self::Tensor,
        height: usize,
        width: usize,
        factor: usize,
    ) -> Result<Self::Tensor, Self::Error>;

    /// Puts tensors with the same number of rows side by side, columns of
    /// `parts[0]` first (channel concatenation of images). `parts` must
    /// not be empty.
    fn concat_cols(&self, parts: &[Self::Tensor]) -> Result<Self::Tensor, Self::Error>;

    /// An element-wise function of every value.
    fn unary(&self, x: &Self::Tensor, op: Unary) -> Result<Self::Tensor, Self::Error>;

    /// The Gated DeltaNet recurrence (Qwen3.5 linear attention) over `m` new
    /// positions.
    ///
    /// - `qkv`: `[m, p.qkv_width()]`, the output of the layer's causal
    ///   convolution *before* its SiLU: queries, keys, then values, each a
    ///   run of heads;
    /// - `a`, `b`: `[m, num_v_heads]`, the decay and update-strength
    ///   projections; `a_log`, `dt_bias`: `[1, num_v_heads]` parameters;
    /// - `state`: `[num_v_heads, k_head_dim * v_head_dim]` (see
    ///   [`DeltaNetParams::state_shape`]), `S[h][i][j]` at column
    ///   `i * v_head_dim + j`; zeros for a new sequence.
    ///
    /// For each position: `q, k, v = silu(qkv)`; `q` and `k` multiplied by
    /// `1 / sqrt(Σ x² + 1e-6)` per head, then `q` by `1 / sqrt(k_head_dim)`;
    /// `β = sigmoid(b)`, `g = -exp(a_log) · softplus(a + dt_bias)`; then for
    /// each value head `S ← exp(g) S`, `S ← S + k ⊗ β (v - Sᵀk)` and the
    /// output is `Sᵀq` (`transformers`' `torch_recurrent_gated_delta_rule`).
    ///
    /// Returns the outputs `[m, num_v_heads * v_head_dim]` and the new
    /// state. The state is taken by value and returned, never modified in
    /// place: a handle cloned before the call (a snapshot) keeps the old
    /// values.
    #[allow(clippy::too_many_arguments)]
    fn gated_delta_net(
        &self,
        qkv: &Self::Tensor,
        a: &Self::Tensor,
        b: &Self::Tensor,
        a_log: &Self::Tensor,
        dt_bias: &Self::Tensor,
        state: Self::Tensor,
        p: &DeltaNetParams,
    ) -> Result<(Self::Tensor, Self::Tensor), Self::Error>;

    // ---- Fusions ---------------------------------------------------------
    //
    // Optional: the defaults compose the ops above, with the same results;
    // a backend overrides them to save kernel launches and memory traffic
    // (the GPU backend fuses them on the decode path).

    /// `rms_norm(x, weight, eps, unit_offset) · Wᵀ`.
    fn rms_norm_matmul(
        &self,
        x: &Self::Tensor,
        weight: &Self::Tensor,
        eps: f32,
        unit_offset: bool,
        w: &Self::Weight,
    ) -> Result<Self::Tensor, Self::Error> {
        let normed = self.rms_norm(x, weight, eps, unit_offset)?;
        self.matmul(&normed, w)
    }

    /// `residual + x · Wᵀ` (a projection followed by its residual
    /// connection).
    fn matmul_add(
        &self,
        x: &Self::Tensor,
        w: &Self::Weight,
        residual: &Self::Tensor,
    ) -> Result<Self::Tensor, Self::Error> {
        let y = self.matmul(x, w)?;
        self.add(residual, &y)
    }

    /// `residual + (silu(gate) ⊙ up) · Wᵀ`: the second half of a SwiGLU
    /// feed-forward block with its residual connection.
    fn swiglu_matmul_add(
        &self,
        gate: &Self::Tensor,
        up: &Self::Tensor,
        w: &Self::Weight,
        residual: &Self::Tensor,
    ) -> Result<Self::Tensor, Self::Error> {
        let h = self.swiglu(gate, up)?;
        self.matmul_add(&h, w, residual)
    }

    /// `(silu(gate) ⊙ up) · Wᵀ`: the second half of a SwiGLU feed-forward
    /// block whose output is normalized before its residual add (LFM3).
    fn swiglu_matmul(
        &self,
        gate: &Self::Tensor,
        up: &Self::Tensor,
        w: &Self::Weight,
    ) -> Result<Self::Tensor, Self::Error> {
        let h = self.swiglu(gate, up)?;
        self.matmul(&h, w)
    }

    /// `sigmoid_mul(x, gate) · Wᵀ`, plus `residual` when given: an
    /// attention output gate (Qwen3.5, LFM3) fused into the output
    /// projection. `gate` broadcasts over groups of columns as in
    /// [`Backend::sigmoid_mul`].
    fn sigmoid_mul_matmul(
        &self,
        x: &Self::Tensor,
        gate: &Self::Tensor,
        w: &Self::Weight,
        residual: Option<&Self::Tensor>,
    ) -> Result<Self::Tensor, Self::Error> {
        let y = self.sigmoid_mul(x, gate)?;
        match residual {
            Some(residual) => self.matmul_add(&y, w, residual),
            None => self.matmul(&y, w),
        }
    }

    /// [`Backend::gated_delta_net`] with its two gate projections packed in
    /// one tensor: `gates` is `[m, 2 * num_v_heads]`, `b` then `a`, as
    /// Qwen3.5's stacked input projection lays them out. A backend reading
    /// both from one tensor saves the copy that splitting it can cost (a
    /// slice of a few columns at an offset a WebGPU binding cannot take).
    #[allow(clippy::too_many_arguments)]
    fn gated_delta_net_packed(
        &self,
        qkv: &Self::Tensor,
        gates: &Self::Tensor,
        a_log: &Self::Tensor,
        dt_bias: &Self::Tensor,
        state: Self::Tensor,
        p: &DeltaNetParams,
    ) -> Result<(Self::Tensor, Self::Tensor), Self::Error> {
        let nv = p.num_v_heads;
        let parts = self.split_cols(gates, &[nv, nv])?;
        self.gated_delta_net(qkv, &parts[1], &parts[0], a_log, dt_bias, state, p)
    }

    /// `residual + rms_norm(x, weight, eps, unit_offset)`: a norm of a
    /// block's output before its residual connection (LFM3's sandwich
    /// norms).
    fn rms_norm_add(
        &self,
        x: &Self::Tensor,
        weight: &Self::Tensor,
        eps: f32,
        unit_offset: bool,
        residual: &Self::Tensor,
    ) -> Result<Self::Tensor, Self::Error> {
        let y = self.rms_norm(x, weight, eps, unit_offset)?;
        self.add(residual, &y)
    }

    /// `swiglu(gate, rms_norm(x, weight, eps, unit_offset))`, that is
    /// `silu(gate) ⊙ norm(x)`: the gated norm of Qwen3.5's DeltaNet
    /// output.
    fn rms_norm_swiglu(
        &self,
        x: &Self::Tensor,
        weight: &Self::Tensor,
        eps: f32,
        unit_offset: bool,
        gate: &Self::Tensor,
    ) -> Result<Self::Tensor, Self::Error> {
        let y = self.rms_norm(x, weight, eps, unit_offset)?;
        self.swiglu(gate, &y)
    }

    /// Prepares the inputs of [`Backend::attention`] for `m` new positions:
    /// RMSNorm of each head of `q` and `k` when `head_norms` is given (the
    /// query and key norm weights, `[1, head_dim]`, and epsilon; Qwen3,
    /// LFM2), RoPE of both at `positions` (laid out as described in
    /// [`Rope`]), then
    /// [`kv_append`](Backend::kv_append) of the keys and `v`. Returns the
    /// rotated queries.
    #[allow(clippy::too_many_arguments)]
    fn attention_inputs(
        &self,
        q: &Self::Tensor,
        k: &Self::Tensor,
        v: &Self::Tensor,
        head_norms: Option<(&Self::Tensor, &Self::Tensor, f32)>,
        positions: &[u32],
        rope: &Rope,
        cache: &mut Self::KvCache,
    ) -> Result<Self::Tensor, Self::Error> {
        let (q, k) = match head_norms {
            Some((qn, kn, eps)) => (
                self.rms_norm(q, qn, eps, false)?,
                self.rms_norm(k, kn, eps, false)?,
            ),
            None => (q.clone(), k.clone()),
        };
        let q = self.rope(&q, positions, rope)?;
        let k = self.rope(&k, positions, rope)?;
        self.kv_append(cache, &k, v)?;
        Ok(q)
    }

    /// [`attention_inputs`](Backend::attention_inputs) of `m` new
    /// positions, then [`attention`](Backend::attention) of the rotated
    /// queries over the cache: the attention of a layer from its
    /// projections. `params.start_pos` is the cache row of the first new
    /// position, [`kv_len`](Backend::kv_len) before the call.
    #[allow(clippy::too_many_arguments)]
    fn attend(
        &self,
        q: &Self::Tensor,
        k: &Self::Tensor,
        v: &Self::Tensor,
        head_norms: Option<(&Self::Tensor, &Self::Tensor, f32)>,
        positions: &[u32],
        rope: &Rope,
        cache: &mut Self::KvCache,
        params: &AttentionParams,
    ) -> Result<Self::Tensor, Self::Error> {
        let q = self.attention_inputs(q, k, v, head_norms, positions, rope, cache)?;
        self.attention(&q, cache, params)
    }

    /// LFM2's gated short convolution: `c ⊙ causal_conv1d(b ⊙ x)`, all
    /// three inputs `[m, channels]`; the history holds past `b ⊙ x` rows.
    fn gated_conv1d(
        &self,
        b: &Self::Tensor,
        c: &Self::Tensor,
        x: &Self::Tensor,
        weight: &Self::Tensor,
        bias: Option<&Self::Tensor>,
        state: &mut Self::ConvState,
    ) -> Result<Self::Tensor, Self::Error> {
        let bx = self.mul(b, x)?;
        let conv = self.causal_conv1d(&bx, weight, bias, state)?;
        self.mul(c, &conv)
    }

    /// The `k` largest values of each row of `x` with their column indices,
    /// sorted by decreasing value, ties broken by the smaller index (like
    /// `torch.argmax` for `k = 1`); NaN is never selected, so a row yields
    /// at most `min(k, cols)` entries.
    ///
    /// Greedy and top-k sampling only need these, and a GPU backend can
    /// compute them without reading a whole vocabulary of logits back. The
    /// default reads `x` and selects on the host
    /// ([`reference::top_k`](crate::reference::top_k)).
    fn top_k(
        &self,
        x: &Self::Tensor,
        k: usize,
    ) -> impl Future<Output = Result<Vec<Vec<(u32, f32)>>, Self::Error>> {
        let cols = self.shape(x)[1];
        let values = self.read(x);
        async move { Ok(reference::top_k(&values.await?, cols, k)) }
    }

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

#[cfg(test)]
mod tests {
    use super::*;

    /// `cargo xtask test-wasm` runs this on wasm32, where these sizes wrap
    /// in `usize`.
    #[test]
    fn cache_sizes_do_not_wrap() {
        let f32 = KvCacheOptions::default();
        assert_eq!(f32.bytes(8, 128, 1 << 20), 1 << 33);
        assert_eq!(f32.bytes(8, 128, 3), 3 * 8 * 128 * 8);
        let int8 = KvCacheOptions {
            dtype: KvDtype::Int8,
            ..KvCacheOptions::default()
        };
        assert!(int8.bytes(8, 128, 1 << 21) > 1 << 32);
    }
}
