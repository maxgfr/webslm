//! WebGPU backend, built on [`wgpu`].
//!
//! In the browser this talks to `navigator.gpu` directly; natively it uses
//! Metal, Vulkan or DX12, so the same kernels are developed and tested
//! outside the browser. [`GpuBackend`] implements [`webslm_ops::Backend`]
//! and passes `webslm_ops::conformance`.
//!
//! # Design
//!
//! - **Lazy execution.** Ops record dispatches into one command encoder;
//!   only [`Backend::read`] and [`Backend::top_k`] submit and wait (see
//!   [`runtime`] for the memory rules that make this safe). Bind groups are
//!   cached, so a decode step creates none once warm.
//! - **Weights** are repacked into 32-bit words per format and split by
//!   rows into chunks that each fit a storage binding ([`weights`]).
//!   Quantized formats are decoded in registers inside the kernels; every
//!   accumulation is f32 (f16 accumulation breaks Qwen models on Apple
//!   GPUs, as llama.cpp's WebGPU work found).
//! - **Views.** A tensor is a range of a pooled buffer: slicing a single
//!   row (the decode case) or whole rows costs nothing when the range is
//!   aligned for binding, so the outputs of a fused QKV or gate/up
//!   projection are split for free.
//! - **Kernels** (WGSL, `src/shaders/`): matrix-vector product for decode
//!   (optionally fused with the preceding RMSNorm and the following
//!   residual add) and register-tiled matrix product for prefill, for every
//!   weight format; embedding gather; add, mul, SwiGLU; RMSNorm (rows or
//!   heads, optional `1 + w`); softmax; RoPE from a host-computed cos/sin
//!   table; split-K flash attention with a reduction pass (GQA, causal,
//!   sliding window); depthwise causal conv1d with its rolling history;
//!   strided copies (slices, KV appends); two-pass top-k, so greedy decoding
//!   reads back one token id instead of the vocabulary's logits; for
//!   vision encoders, LayerNorm, GELU and bidirectional attention (the
//!   flash attention kernel without its causal bound); for image
//!   generation, 2-D convolutions as implicit matrix products (the
//!   register-tiled matmul gathering its input patches on the fly), group
//!   norm in three passes (split statistics, merge, apply with an optional
//!   SiLU), nearest upsampling, column concatenation, SiLU, ReLU and tanh.

use std::future::Future;
use std::rc::Rc;

use webslm_core::size::product;
use webslm_core::{HostWeight, WeightFormat};
use webslm_ops::{
    AttentionParams, Backend, Conv2dParams, DeltaNetParams, EncoderAttentionParams, Gelu,
    KvCacheOptions, KvDtype, KvSnapshot, LinearAttentionParams, Rope, SequenceAttentionParams,
    Shape, Unary,
};

mod kv;
pub mod memory;
pub mod runtime;
mod train;
pub mod weights;

pub use kv::GpuKvCache;
pub use runtime::Counters;
use runtime::{ArenaSlice, Bind, Kind, PooledBuffer, Runtime};
pub use weights::GpuWeight;
pub use wgpu;

/// Formats the kernels decode directly.
pub const SUPPORTED_FORMATS: [WeightFormat; 8] = WeightFormat::ALL;

/// Errors raised by the GPU backend.
#[derive(Debug, thiserror::Error)]
pub enum GpuError {
    /// No adapter matched the request (no WebGPU, blocklisted GPU...).
    #[error("no compatible GPU adapter: {0}")]
    NoAdapter(#[from] wgpu::RequestAdapterError),
    /// The adapter refused to create a device.
    #[error("could not create a GPU device: {0}")]
    RequestDevice(#[from] wgpu::RequestDeviceError),
    /// Operands have incompatible shapes, or an index is out of range.
    #[error("{op}: {detail}")]
    Shape { op: &'static str, detail: String },
    /// A size or format the kernels do not handle.
    #[error("unsupported on the GPU: {0}")]
    Unsupported(String),
    /// Writing to a buffer failed.
    #[error("GPU upload failed: {0}")]
    Upload(String),
    /// Reading a buffer back failed (mapping error).
    #[error("GPU readback failed: {0}")]
    Readback(String),
    /// An allocation did not fit in GPU memory (reported by the device).
    #[error("the GPU ran out of memory: {0}")]
    OutOfMemory(String),
    /// The model does not fit the device's memory, by the estimate made
    /// before loading.
    #[error("{0}")]
    InsufficientMemory(String),
    /// The device was lost (driver reset, GPU removed or destroyed).
    #[error("the GPU device was lost: {0}")]
    DeviceLost(String),
    /// A call broke a WebGPU rule (a buffer above the size limit...).
    #[error("GPU validation error: {0}")]
    Validation(String),
    /// Any other failure of the WebGPU implementation or the driver.
    #[error("internal GPU error: {0}")]
    Internal(String),
}

impl GpuError {
    /// Whether the error means the model does not fit in GPU memory (it
    /// may fit on the CPU).
    pub fn is_out_of_memory(&self) -> bool {
        matches!(self, Self::OutOfMemory(_) | Self::InsufficientMemory(_))
    }

    /// Whether the device is unusable from now on.
    pub fn is_device_lost(&self) -> bool {
        matches!(self, Self::DeviceLost(_))
    }
}

fn shape_error(op: &'static str, detail: impl Into<String>) -> GpuError {
    GpuError::Shape {
        op,
        detail: detail.into(),
    }
}

/// Graphics backends enabled for this target.
///
/// The browser's WebGPU implementation on wasm32, the platform's primary
/// native API (Metal, Vulkan or DX12) elsewhere.
pub fn backends() -> wgpu::Backends {
    if cfg!(target_arch = "wasm32") {
        wgpu::Backends::BROWSER_WEBGPU
    } else {
        // `PRIMARY` without `BROWSER_WEBGPU`, which only exists on the web.
        wgpu::Backends::PRIMARY.difference(wgpu::Backends::BROWSER_WEBGPU)
    }
}

/// Creates a headless `wgpu` instance restricted to [`backends`].
pub fn create_instance() -> wgpu::Instance {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = backends();
    wgpu::Instance::new(desc)
}

/// Requests a high-performance adapter suitable for compute.
pub async fn request_adapter(instance: &wgpu::Instance) -> Result<wgpu::Adapter, GpuError> {
    let options = wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    };
    Ok(instance.request_adapter(&options).await?)
}

/// Settings of [`GpuBackend::with_options`].
#[derive(Debug, Clone, Default)]
pub struct GpuOptions {
    /// Largest weight chunk in bytes. Defaults to (and is capped by) the
    /// device's storage binding and buffer limits; tests lower it to
    /// exercise chunked weights.
    pub max_weight_chunk_bytes: Option<u64>,
    /// Bytes of GPU memory a model may use, replacing the estimate of
    /// [`memory::budget`] (to leave room for other work, or in tests).
    pub memory_budget: Option<u64>,
    /// Largest KV cache page in bytes. Defaults to (and is capped by) the
    /// device's storage binding and buffer limits; tests lower it to
    /// exercise caches of several pages.
    pub max_kv_page_bytes: Option<u64>,
}

/// An activation tensor: row-major f32, a range of a pooled storage buffer.
#[derive(Debug, Clone)]
pub struct GpuTensor {
    shape: Shape,
    buf: Rc<PooledBuffer>,
    /// Byte offset of the first value.
    offset: u64,
    /// A buffer the next step of a recurrent state may write (the state
    /// before this one, see [`Backend::gated_delta_net`]): the two swap
    /// at every step, so its bind groups are cached.
    spare: Option<Rc<PooledBuffer>>,
}

impl GpuTensor {
    fn rows(&self) -> usize {
        self.shape[0]
    }

    fn cols(&self) -> usize {
        self.shape[1]
    }

    fn len(&self) -> usize {
        self.shape[0] * self.shape[1]
    }

    fn buffer(&self) -> &wgpu::Buffer {
        self.buf.buffer()
    }

    /// The tensor's range as a binding.
    fn bind(&self) -> Bind<'_> {
        Bind::Slice(self.buffer(), self.offset, (self.len() as u64 * 4).max(4))
    }
}

/// The last `kernel - 1` inputs of a causal convolution, oldest first.
#[derive(Debug)]
pub struct GpuConvState {
    channels: usize,
    kernel: usize,
    history: PooledBuffer,
    /// Where the next step writes the new history (then the two swap):
    /// the same two buffers every step, so its bind groups are cached.
    spare: PooledBuffer,
}

/// The WebGPU backend. Cloning shares the device.
#[derive(Clone)]
pub struct GpuBackend {
    rt: Rc<Runtime>,
    limits: webslm_ops::MemoryLimits,
    /// Largest KV cache page in bytes.
    kv_page_bytes: u64,
}

impl std::fmt::Debug for GpuBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuBackend").field("rt", &self.rt).finish()
    }
}

const FORMATS_WGSL: &str = include_str!("shaders/formats.wgsl");

fn format_source(format: WeightFormat) -> String {
    format!(
        "{FORMATS_WGSL}\nfn deq8(row: u32, v0: u32) -> array<vec4<f32>, 2> {{\n    return deq8_{}(row, v0);\n}}\n",
        format.as_str()
    )
}

/// GELU with the exact error function, Abramowitz and Stegun 7.1.26
/// (absolute error below 1.5e-7) for `erf`.
const GELU_ERF: &str = "let a = abs(x) * 0.70710678;
    let t = 1.0 / (1.0 + 0.3275911 * a);
    let poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    let e = 1.0 - poly * exp(-a * a);
    return 0.5 * x * (1.0 + sign(x) * e);";

/// GELU's tanh approximation, the tanh written with `exp` of a clamped
/// argument (no overflow for large inputs).
const GELU_TANH: &str = "let u = clamp(0.7978846 * (x + 0.044715 * x * x * x), -15.0, 15.0);
    return 0.5 * x * (2.0 - 2.0 / (exp(2.0 * u) + 1.0));";

/// tanh written with `exp` of a clamped argument (no overflow, and the
/// same values on every WebGPU implementation).
const TANH: &str = "let u = clamp(x, -15.0, 15.0);
    return 1.0 - 2.0 / (exp(2.0 * u) + 1.0);";

/// Rows per workgroup of the matrix-vector kernel.
const MATVEC_ROWS: u32 = 16;

/// Most activation rows the matrix-vector kernels take
/// (`matvec_rows.wgsl` from two): passes over more rows run the
/// register-tiled matrix product. Speculative verification passes
/// ([`Speculative::Auto`](https://docs.rs/webslm-models) drafts at most 7
/// tokens) read each weight once for all their rows.
const MATVEC_MAX_M: usize = 8;

/// Threads per output column of `matvec_rows.wgsl`.
const MATVEC_ROWS_TPR: u32 = 8;

/// Longest cache that decode attention walks in one pass (one workgroup per
/// head); longer ones are split along the keys and merged.
const ONE_PASS_DECODE_KEYS: usize = 512;

use Kind::{ArenaRead, Read, Uniform, Write};

fn u32s(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// Bytes of `dims` f32 values. In 64 bits: a `usize` byte count wraps on
/// wasm32 from 4 GiB on, and the buffer made of it is too small.
fn f32_size(dims: &[usize]) -> u64 {
    product(dims).saturating_mul(4)
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// A sliding window as the shaders read it: 0 for none. One too large for
/// 32 bits is capped above every position, where a cast would shrink it.
fn window_u32(window: Option<usize>) -> u32 {
    window.map_or(0, |w| w.min(1 << 30) as u32)
}

fn to_u32(op: &'static str, v: usize) -> Result<u32, GpuError> {
    u32::try_from(v).map_err(|_| shape_error(op, format!("{v} exceeds the 32-bit range")))
}

/// What follows an RMSNorm in its kernel ([`GpuBackend::norm`]).
#[derive(Clone, Copy)]
enum NormThen {
    /// `other + norm(x)`.
    Add,
    /// `silu(other) * norm(x)`.
    Swiglu,
}

/// Optional parts of a matrix-vector product.
#[derive(Default)]
struct Fused<'a> {
    /// RMSNorm of x first: weight, epsilon, `1 + w`.
    norm: Option<(&'a GpuTensor, f32, bool)>,
    /// SwiGLU input: x is the gate, this the up projection.
    up: Option<&'a GpuTensor>,
    /// Residual added to the output.
    residual: Option<&'a GpuTensor>,
    /// Output gate of the input, `x * sigmoid(g)`: the gate values and the
    /// activations per gate value.
    gate: Option<(&'a GpuTensor, usize)>,
}

impl GpuBackend {
    /// Opens the default high-performance adapter.
    pub async fn new() -> Result<Self, GpuError> {
        Self::with_options(&GpuOptions::default()).await
    }

    /// Opens the default high-performance adapter with `options`.
    pub async fn with_options(options: &GpuOptions) -> Result<Self, GpuError> {
        // Without `navigator.gpu` (Node, older browsers) wgpu's browser
        // backend aborts instead of failing: check first.
        if cfg!(target_arch = "wasm32") && !wgpu::util::is_browser_webgpu_supported().await {
            return Err(GpuError::Unsupported(
                "this JavaScript environment has no WebGPU adapter".to_owned(),
            ));
        }
        let instance = create_instance();
        let adapter = request_adapter(&instance).await?;
        Self::from_adapter(&adapter, options).await
    }

    /// Opens a device on `adapter`.
    pub async fn from_adapter(
        adapter: &wgpu::Adapter,
        options: &GpuOptions,
    ) -> Result<Self, GpuError> {
        let rt = Runtime::new(adapter, options.max_weight_chunk_bytes).await?;
        let limits = memory::limits(adapter, &rt, options.memory_budget);
        let max_buffer = limits.max_buffer.unwrap_or(u64::MAX);
        let kv_page_bytes = options
            .max_kv_page_bytes
            .map_or(max_buffer, |bytes| bytes.min(max_buffer));
        Ok(Self {
            rt: Rc::new(rt),
            limits,
            kv_page_bytes,
        })
    }

    /// Frees the device's memory at once. Every later read fails with
    /// [`GpuError::DeviceLost`] (also how tests simulate a lost device).
    pub fn destroy(&self) {
        self.rt.destroy();
    }

    /// The first error the device reported, if any (sticky: the device
    /// is not used once it failed).
    pub fn device_error(&self) -> Option<GpuError> {
        self.rt.fault().map(GpuError::from)
    }

    /// The adapter in use.
    pub fn adapter_info(&self) -> &wgpu::AdapterInfo {
        &self.rt.info
    }

    /// The device limits (the adapter's own, requested in full).
    pub fn limits(&self) -> &wgpu::Limits {
        &self.rt.limits
    }

    /// Whether `SHADER_F16` was enabled (kernels accumulate in f32 either
    /// way).
    pub fn has_shader_f16(&self) -> bool {
        self.rt.features.contains(wgpu::Features::SHADER_F16)
    }

    /// Dispatches, pipeline and bind-group switches, passes, submissions
    /// and bind groups created so far (for diagnostics: once warm, a
    /// decode step creates no bind group). Subtract two snapshots to
    /// count a step.
    pub fn counters(&self) -> Counters {
        self.rt.counters()
    }

    /// Dispatches recorded so far per kernel name (diagnostics: which
    /// kernels a step launches).
    pub fn kernel_dispatches(&self) -> Vec<(String, u64)> {
        self.rt.kernel_dispatches()
    }

    /// Submits pending work without reading anything back.
    pub fn flush(&self) {
        self.rt.flush();
    }

    fn output(&self, shape: Shape) -> GpuTensor {
        GpuTensor {
            shape,
            buf: Rc::new(self.rt.alloc(f32_size(&shape))),
            offset: 0,
            spare: None,
        }
    }

    /// `attention_wide.wgsl`: attention of `q` over `k`, `v` into `y` for
    /// heads wider than 256 values. `sizes` is `[heads, kv_heads, head_dim,
    /// keys]`; `window` 0 or the band half-width; `causal` 0 or 1 + the
    /// first query's position; `softcap` 0 for none.
    fn wide_attention(
        &self,
        [q, k, v, y]: [&GpuTensor; 4],
        [h, kvh, d, n]: [usize; 4],
        window: u32,
        causal: u32,
        scale: f32,
        softcap: f32,
    ) -> Result<(), GpuError> {
        let kernel = self.kernel(
            "attention_wide",
            include_str!("shaders/attention_wide.wgsl"),
            &[Read, Read, Read, Write, Uniform],
            &[],
        );
        let params = self.params(&[
            h as u32,
            kvh as u32,
            d as u32,
            to_u32("attention", n)?,
            window,
            scale.to_bits(),
            causal,
            softcap.to_bits(),
        ]);
        self.rt.dispatch(
            &kernel,
            &[q.bind(), k.bind(), v.bind(), y.bind(), Bind::Arena(params)],
            [d.div_ceil(256) as u32, h as u32, q.rows() as u32],
        );
        Ok(())
    }

    fn params(&self, words: &[u32]) -> ArenaSlice {
        self.rt.stage(&u32s(words))
    }

    fn kernel(
        &self,
        name: &str,
        source: &'static str,
        kinds: &[Kind],
        subs: &[(&str, String)],
    ) -> Rc<runtime::Kernel> {
        self.rt.kernel(name, kinds, || {
            let mut s = source.to_owned();
            for (key, value) in subs {
                s = s.replace(&format!("{{{{{key}}}}}"), value);
            }
            s
        })
    }

    /// A view of `len` values of `x` from value `start`, if the offset can
    /// be bound directly.
    fn view(&self, x: &GpuTensor, start: usize, shape: Shape) -> Option<GpuTensor> {
        let offset = x.offset + start as u64 * 4;
        let align = u64::from(self.rt.limits.min_storage_buffer_offset_alignment);
        offset.is_multiple_of(align).then(|| GpuTensor {
            shape,
            buf: Rc::clone(&x.buf),
            offset,
            spare: None,
        })
    }

    /// Element-wise `y = op(a, b)` with optional row broadcasting of `b`.
    fn binary(
        &self,
        name: &'static str,
        a: &GpuTensor,
        b: &GpuTensor,
    ) -> Result<GpuTensor, GpuError> {
        let b_cols = if b.shape == a.shape {
            0
        } else if b.shape == [1, a.cols()] && a.cols() > 0 {
            a.cols()
        } else {
            return Err(shape_error(
                name,
                format!("{:?} and {:?} do not broadcast", a.shape, b.shape),
            ));
        };
        let y = self.output(a.shape);
        let n = a.len();
        if n == 0 {
            return Ok(y);
        }
        let op = match name {
            "add" => "return x + z;",
            "mul" => "return x * z;",
            // `b` is `a` itself for the unary GELUs.
            "gelu_erf" => GELU_ERF,
            "gelu_tanh" => GELU_TANH,
            "silu" => "return x / (1.0 + exp(-x));",
            "relu" => "return max(x, 0.0);",
            "tanh" => TANH,
            _ => "return x / (1.0 + exp(-x)) * z;",
        };
        let kernel = self.kernel(
            &format!("elementwise_{name}"),
            include_str!("shaders/elementwise.wgsl"),
            &[Read, Read, Write, Uniform],
            &[("OP", op.to_owned())],
        );
        let p = self.params(&[to_u32(name, n)?, to_u32(name, b_cols)?, 0, 0]);
        self.rt.dispatch(
            &kernel,
            &[a.bind(), b.bind(), y.bind(), Bind::Arena(p)],
            self.rt.grid(n.div_ceil(256) as u64),
        );
        Ok(y)
    }

    /// Strided copy of `rows x cols` floats between two bindings.
    fn copy(
        &self,
        src: Bind<'_>,
        dst: Bind<'_>,
        rows: usize,
        cols: usize,
        (src_stride, src_off): (usize, usize),
        (dst_stride, dst_off): (usize, usize),
    ) -> Result<(), GpuError> {
        if rows * cols == 0 {
            return Ok(());
        }
        let kernel = self.kernel(
            "copy",
            include_str!("shaders/copy.wgsl"),
            &[Read, Write, Uniform],
            &[],
        );
        let p = self.params(&[
            to_u32("copy", rows)?,
            to_u32("copy", cols)?,
            to_u32("copy", src_stride)?,
            to_u32("copy", src_off)?,
            to_u32("copy", dst_stride)?,
            to_u32("copy", dst_off)?,
            0,
            0,
        ]);
        self.rt.dispatch(
            &kernel,
            &[src, dst, Bind::Arena(p)],
            self.rt.grid((rows * cols).div_ceil(256) as u64),
        );
        Ok(())
    }

    /// The cos/sin table of `rope` at `positions` (laid out as described
    /// in [`Rope`]), staged for this batch: per row, `half` cosines then
    /// `half` sines.
    fn rope_table(&self, positions: &[u32], rope: &Rope) -> ArenaSlice {
        let half = rope.rotary_dim / 2;
        let rows = positions.len() / rope.axes();
        let mut table = Vec::with_capacity(rows * 2 * half);
        let mut sin = vec![0f32; half];
        for row in 0..rows {
            for (i, (&f, sin)) in rope.inv_freq.iter().zip(sin.iter_mut()).enumerate() {
                let pos = rope.position(positions, rows, row, i);
                // Same values as the CPU backend: the angle rounded to f32
                // like `transformers`, sin and cos from libm in f64.
                let (s, c) = libm::sincos(f64::from(pos as f32 * f));
                table.push(c as f32 * rope.attention_scaling);
                *sin = s as f32 * rope.attention_scaling;
            }
            table.extend_from_slice(&sin);
        }
        self.rt.stage(&f32_bytes(&table))
    }

    /// Top-k of every row on the GPU: one candidate list per workgroup and
    /// row, then one workgroup per row over its candidates; the rows'
    /// results come back in one read.
    fn top_k_rows(&self, x: &GpuTensor, k: usize) -> Option<runtime::ReadFuture> {
        const PER_WG: usize = 256 * 16;
        // Rows of a speculative verification pass, not a whole batch.
        const MAX_ROWS: usize = 64;
        let (rows, n) = (x.rows(), x.cols());
        if k == 0 || k > 64 || n == 0 || rows == 0 || rows > MAX_ROWS {
            return None;
        }
        // Pass 2 reads every candidate of a row in one workgroup of 4096
        // slots.
        let groups = n.div_ceil(PER_WG).max(1);
        if groups * k > PER_WG {
            return None;
        }
        let chunk = n.div_ceil(groups);
        let source = include_str!("shaders/topk.wgsl");
        let kinds = [Read, Write, Uniform];
        let first = self.kernel("topk_values", source, &kinds, &[("PAIRS", "false".into())]);
        let second = self.kernel("topk_pairs", source, &kinds, &[("PAIRS", "true".into())]);
        // Words per row: candidates (index, value) of every workgroup, and
        // the k winners.
        let (candidate_words, out_words) = (2 * groups * k, 2 * k);
        let candidates = self.rt.alloc(f32_size(&[rows, candidate_words]));
        let p = self.params(&[
            n as u32,
            chunk as u32,
            k as u32,
            n as u32,
            candidate_words as u32,
            0,
            0,
            0,
        ]);
        self.rt.dispatch(
            &first,
            &[x.bind(), Bind::Buffer(candidates.buffer()), Bind::Arena(p)],
            [groups as u32, rows as u32, 1],
        );
        let out = self.rt.alloc(f32_size(&[rows, out_words]));
        let total = groups * k;
        let p = self.params(&[
            total as u32,
            total as u32,
            k as u32,
            candidate_words as u32,
            out_words as u32,
            0,
            0,
            0,
        ]);
        self.rt.dispatch(
            &second,
            &[
                Bind::Buffer(candidates.buffer()),
                Bind::Buffer(out.buffer()),
                Bind::Arena(p),
            ],
            [1, rows as u32, 1],
        );
        Some(
            self.rt
                .read_bytes(out.buffer(), 0, f32_size(&[rows, out_words])),
        )
    }

    /// [`Backend::attention_inputs`] of a few positions into an f32 page
    /// or ring, or the f32 residual ring of an int8 or int4 cache
    /// (`attention_inputs_rows.wgsl`): one dispatch for the query and key
    /// heads and the values, instead of separate norms, RoPE and appends.
    /// `q`, `k` and `v` are pieces of one buffer, in that order (the split
    /// projection). `(row0, slots)` comes from [`GpuBackend::kv_rows_ready`].
    #[allow(clippy::too_many_arguments)]
    fn attention_inputs_rows(
        &self,
        q: &GpuTensor,
        k: &GpuTensor,
        v: &GpuTensor,
        head_norms: Option<(&GpuTensor, &GpuTensor, f32)>,
        positions: &[u32],
        rope: &Rope,
        cache: &mut GpuKvCache,
        (row0, slots): (usize, usize),
    ) -> Result<GpuTensor, GpuError> {
        let (m, d) = (q.rows(), rope.head_dim);
        let Some(page) = cache.rows_target() else {
            return Err(GpuError::Unsupported("unallocated KV cache".to_owned()));
        };
        let q_out = self.output(q.shape);
        let half = rope.rotary_dim / 2;
        let table = if half > 0 {
            self.rope_table(positions, rope)
        } else {
            self.rt.stage(&[0; 4])
        };
        let kernel = self.kernel(
            "attention_inputs_rows",
            include_str!("shaders/attention_inputs_rows.wgsl"),
            &[Read, Read, Read, ArenaRead, Write, Write, Write, Uniform],
            &[],
        );
        let (eps, norms) = match head_norms {
            Some((qn, kn, eps)) => (eps, (qn.bind(), kn.bind())),
            None => (0.0, (q.bind(), q.bind())),
        };
        let (heads, kv_heads) = (q.cols() / d, k.cols() / d);
        let p = self.params(&[
            heads as u32,
            kv_heads as u32,
            d as u32,
            half as u32,
            row0 as u32,
            slots as u32,
            u32::from(head_norms.is_some()),
            eps.to_bits(),
            ((k.offset - q.offset) / 4) as u32,
            ((v.offset - q.offset) / 4) as u32,
            0,
            0,
        ]);
        let total = v.offset + v.len() as u64 * 4 - q.offset;
        self.rt.dispatch(
            &kernel,
            &[
                Bind::Slice(q.buffer(), q.offset, total),
                norms.0,
                norms.1,
                Bind::Arena(table),
                q_out.bind(),
                Bind::Buffer(page.keys.buffer()),
                Bind::Buffer(page.values.buffer()),
                Bind::Arena(p),
            ],
            [(heads + kv_heads) as u32, m as u32, 1],
        );
        cache.len += m;
        Ok(q_out)
    }

    /// [`Backend::attend`] of one decode position in one dispatch
    /// (`attention_decode_fused.wgsl`), when its `q`, `k` and `v` are
    /// consecutive ranges of one buffer (the fused projection) and the
    /// attention runs in one pass over an f32 cache of one page; `None`
    /// otherwise, before touching anything but the cache's capacity.
    #[allow(clippy::too_many_arguments)]
    fn attend_decode(
        &self,
        q: &GpuTensor,
        k: &GpuTensor,
        v: &GpuTensor,
        head_norms: Option<(&GpuTensor, &GpuTensor, f32)>,
        positions: &[u32],
        rope: &Rope,
        cache: &mut GpuKvCache,
        p: &AttentionParams,
    ) -> Result<Option<GpuTensor>, GpuError> {
        let (h, kvh, d) = (p.num_heads, p.num_kv_heads, p.head_dim);
        let pos = cache.len;
        let eligible = q.rows() == 1
            && d == rope.head_dim
            && d > 0
            && 256 % d == 0
            && kvh > 0
            && h.is_multiple_of(kvh)
            && q.cols() == h * d
            && k.shape == [1, kvh * d]
            && v.shape == k.shape
            && k.cols() == cache.width
            && cache.quant.is_none()
            && p.start_pos == pos
            && pos < cache.capacity
            && pos < ONE_PASS_DECODE_KEYS
            && rope.rotary_dim <= d
            && rope.inv_freq.len() == rope.rotary_dim / 2
            && head_norms.is_none_or(|(qn, kn, _)| qn.len() == d && kn.len() == d)
            && Rc::ptr_eq(&q.buf, &k.buf)
            && Rc::ptr_eq(&q.buf, &v.buf)
            && k.offset == q.offset + q.len() as u64 * 4
            && v.offset == k.offset + k.len() as u64 * 4
            && rope.check(positions, 1)
            // With a ring, the window must fit in the slots kept.
            && (cache.slots == 0
                || p.sliding_window
                    .is_some_and(|w| w <= cache.slots && (pos + 1).saturating_sub(w) + cache.slots > pos));
        if !eligible || !self.kv_fused_ready(cache)? {
            return Ok(None);
        }
        let Some(page) = cache.single_page() else {
            return Ok(None);
        };
        let Some((row, _)) = cache.fused_target() else {
            return Ok(None);
        };
        let (keys, values) = (&page.keys, &page.values);
        let y = self.output(q.shape);
        let half = rope.rotary_dim / 2;
        let table = if half > 0 {
            self.rope_table(positions, rope)
        } else {
            self.rt.stage(&[0; 4])
        };
        let kernel = self.kernel(
            "attention_decode_fused",
            include_str!("shaders/attention_decode_fused.wgsl"),
            &[Read, Read, Read, ArenaRead, Write, Write, Write, Uniform],
            &[],
        );
        let (eps, norms) = match head_norms {
            Some((qn, kn, eps)) => (eps, (qn.bind(), kn.bind())),
            None => (0.0, (q.bind(), q.bind())),
        };
        let params = self.params(&[
            h as u32,
            kvh as u32,
            d as u32,
            pos as u32,
            window_u32(p.sliding_window),
            cache.slots as u32,
            p.scale.to_bits(),
            row as u32,
            half as u32,
            u32::from(head_norms.is_some()),
            eps.to_bits(),
            0,
        ]);
        let total = (q.len() + 2 * k.len()) as u64 * 4;
        self.rt.dispatch(
            &kernel,
            &[
                Bind::Slice(q.buffer(), q.offset, total),
                norms.0,
                norms.1,
                Bind::Arena(table),
                Bind::Buffer(keys.buffer()),
                Bind::Buffer(values.buffer()),
                y.bind(),
                Bind::Arena(params),
            ],
            [h as u32, 1, 1],
        );
        cache.len += 1;
        Ok(Some(y))
    }

    /// Decode matrix-vector product of up to [`MATVEC_MAX_M`] activation
    /// rows (`matvec.wgsl` for one, `matvec_rows.wgsl` for more), optionally
    /// fused with an RMSNorm of `x` and a residual add.
    fn matvec(
        &self,
        x: &GpuTensor,
        w: &GpuWeight,
        fused: Fused<'_>,
    ) -> Result<GpuTensor, GpuError> {
        let (m, n) = (x.rows(), w.rows);
        let y = self.output([m, n]);
        if m == 0 {
            return Ok(y);
        }
        // Rows of x the kernel is compiled for (the smallest that fits).
        let mrows = if m == 1 { 1 } else { m.next_power_of_two() };
        let kernel = self.kernel(
            &format!(
                "matvec{}_{}{}{}{}{}",
                if mrows == 1 {
                    String::new()
                } else {
                    format!("_rows{mrows}")
                },
                w.format,
                if fused.norm.is_some() { "_norm" } else { "" },
                if fused.up.is_some() { "_glu" } else { "" },
                if fused.residual.is_some() {
                    "_residual"
                } else {
                    ""
                },
                if fused.gate.is_some() { "_gate" } else { "" },
            ),
            if mrows == 1 {
                include_str!("shaders/matvec.wgsl")
            } else {
                include_str!("shaders/matvec_rows.wgsl")
            },
            &[Read, Read, Write, Read, Read, Uniform],
            &[
                ("NORM", fused.norm.is_some().to_string()),
                ("GLU", fused.up.is_some().to_string()),
                ("RESIDUAL", fused.residual.is_some().to_string()),
                ("GATE", fused.gate.is_some().to_string()),
                ("FORMAT", format_source(w.format)),
                ("MROWS", mrows.to_string()),
                ("TPR", MATVEC_ROWS_TPR.to_string()),
            ],
        );
        let columns_per_group = if mrows == 1 {
            MATVEC_ROWS
        } else {
            256 / MATVEC_ROWS_TPR
        };
        let (eps, offset) = fused.norm.map_or((0.0, 0.0), |(_, eps, unit)| {
            (eps, if unit { 1f32 } else { 0f32 })
        });
        let units = w.padded_cols / 8;
        for chunk in &w.chunks {
            let p = self.params(&[
                chunk.rows as u32,
                w.cols as u32,
                units as u32,
                w.row_words,
                w.blocks,
                chunk.scale_off,
                chunk.row0 as u32,
                m as u32,
                eps.to_bits(),
                offset.to_bits(),
                n as u32,
                fused.gate.map_or(1, |(_, group)| group as u32),
            ]);
            self.rt.dispatch(
                &kernel,
                &[
                    Bind::Buffer(&chunk.buffer),
                    x.bind(),
                    y.bind(),
                    match (fused.norm, fused.up, fused.gate) {
                        (Some((t, _, _)), _, _)
                        | (None, Some(t), _)
                        | (None, None, Some((t, _))) => t.bind(),
                        (None, None, None) => x.bind(),
                    },
                    fused.residual.map_or(x.bind(), GpuTensor::bind),
                    Bind::Arena(p),
                ],
                self.rt
                    .grid(chunk.rows.div_ceil(columns_per_group as usize) as u64),
            );
        }
        Ok(y)
    }

    /// Depthwise causal conv1d, optionally gated (`c ⊙ conv(b ⊙ x)`), and
    /// the update of its history.
    fn conv(
        &self,
        x: &GpuTensor,
        weight: &GpuTensor,
        bias: Option<&GpuTensor>,
        gates: Option<(&GpuTensor, &GpuTensor)>,
        state: &mut GpuConvState,
    ) -> Result<GpuTensor, GpuError> {
        let (c, k) = (state.channels, state.kernel);
        if x.cols() != c || weight.shape != [c, k] || bias.is_some_and(|b| b.shape != [1, c]) {
            return Err(shape_error(
                "causal_conv1d",
                format!(
                    "x {:?}, weight {:?}, state of {c} channels x {k} taps",
                    x.shape, weight.shape
                ),
            ));
        }
        let m = x.rows();
        let y = self.output(x.shape);
        if m == 0 || c == 0 {
            return Ok(y);
        }
        let conv = self.kernel(
            "conv1d",
            include_str!("shaders/conv1d.wgsl"),
            &[Read, Read, Read, Read, Write, Read, Read, Write, Uniform],
            &[],
        );
        let gated = u32::from(gates.is_some());
        // One thread per output value and per value of the new history.
        let rows = m.max(k - 1);
        let p = self.params(&[
            m as u32,
            c as u32,
            k as u32,
            u32::from(bias.is_some()),
            gated,
            rows as u32,
            0,
            0,
        ]);
        let (gate_b, gate_c) = gates.map_or((x.bind(), x.bind()), |(b, c)| (b.bind(), c.bind()));
        self.rt.dispatch(
            &conv,
            &[
                x.bind(),
                Bind::Buffer(state.history.buffer()),
                weight.bind(),
                bias.map_or(weight.bind(), GpuTensor::bind),
                y.bind(),
                gate_b,
                gate_c,
                Bind::Buffer(state.spare.buffer()),
                Bind::Arena(p),
            ],
            self.rt.grid((rows * c).div_ceil(256) as u64),
        );
        if k > 1 {
            std::mem::swap(&mut state.history, &mut state.spare);
        }
        Ok(y)
    }

    /// RMSNorm over groups of `weight.len()` values (`rms_norm.wgsl`),
    /// then optionally the residual add or SwiGLU gate of `then`.
    fn norm(
        &self,
        x: &GpuTensor,
        weight: &GpuTensor,
        eps: f32,
        unit_offset: bool,
        then: Option<(&GpuTensor, NormThen)>,
    ) -> Result<GpuTensor, GpuError> {
        let d = weight.len();
        if d == 0 || !x.cols().is_multiple_of(d) {
            return Err(shape_error(
                "rms_norm",
                format!("{} columns in groups of {d}", x.cols()),
            ));
        }
        let y = self.output(x.shape);
        let groups = x.len() / d;
        if groups == 0 {
            return Ok(y);
        }
        let wg = if d >= 1024 { 256 } else { 64 };
        let (residual, gate) = match then {
            Some((_, NormThen::Add)) => (true, false),
            Some((_, NormThen::Swiglu)) => (false, true),
            None => (false, false),
        };
        let kernel = self.kernel(
            &format!(
                "rms_norm_{wg}{}{}",
                if residual { "_residual" } else { "" },
                if gate { "_swiglu" } else { "" }
            ),
            include_str!("shaders/rms_norm.wgsl"),
            &[Read, Read, Write, Read, Uniform],
            &[
                ("WG", wg.to_string()),
                ("RESIDUAL", residual.to_string()),
                ("GATE", gate.to_string()),
            ],
        );
        let offset = if unit_offset { 1f32 } else { 0f32 };
        let p = self.params(&[
            d as u32,
            to_u32("rms_norm", groups)?,
            eps.to_bits(),
            offset.to_bits(),
        ]);
        self.rt.dispatch(
            &kernel,
            &[
                x.bind(),
                weight.bind(),
                y.bind(),
                then.map_or(x.bind(), |(t, _)| t.bind()),
                Bind::Arena(p),
            ],
            self.rt.grid(groups as u64),
        );
        Ok(y)
    }

    fn check_matmul(x: &GpuTensor, w: &GpuWeight) -> Result<(), GpuError> {
        if x.cols() != w.cols {
            return Err(shape_error(
                "matmul",
                format!(
                    "activations {:?} against weight [{}, {}]",
                    x.shape, w.rows, w.cols
                ),
            ));
        }
        Ok(())
    }
}

impl Backend for GpuBackend {
    type Tensor = GpuTensor;
    type Weight = GpuWeight;
    type KvCache = GpuKvCache;
    type ConvState = GpuConvState;
    type Error = GpuError;

    fn name(&self) -> &'static str {
        "webgpu"
    }

    fn dispatches(&self) -> Option<u64> {
        Some(self.rt.counters().dispatches)
    }

    fn supports_format(&self, format: WeightFormat) -> bool {
        SUPPORTED_FORMATS.contains(&format)
    }

    /// Every kernel decodes weights in registers and multiplies them by f32
    /// activations: both settings run the same kernels.
    fn set_activations(&mut self, _activations: webslm_ops::Activations) -> bool {
        true
    }

    fn memory_limits(&self) -> webslm_ops::MemoryLimits {
        self.limits.clone()
    }

    fn synchronize(&self) -> impl Future<Output = Result<(), GpuError>> {
        let pending = self.rt.synchronize();
        async move { pending.await.map(|_| ()) }
    }

    fn upload_weight(&self, weight: HostWeight) -> Result<GpuWeight, GpuError> {
        weights::upload(&self.rt, &weight)
    }

    fn weight_shape(&self, weight: &GpuWeight) -> Shape {
        [weight.rows, weight.cols]
    }

    fn tensor(&self, data: &[f32], shape: Shape) -> Result<GpuTensor, GpuError> {
        if data.len() as u64 != product(&shape) {
            return Err(shape_error(
                "tensor",
                format!("{} values for shape {shape:?}", data.len()),
            ));
        }
        Ok(GpuTensor {
            shape,
            buf: Rc::new(self.rt.upload_pooled(&f32_bytes(data))?),
            offset: 0,
            spare: None,
        })
    }

    fn shape(&self, tensor: &GpuTensor) -> Shape {
        tensor.shape
    }

    fn read(&self, tensor: &GpuTensor) -> impl Future<Output = Result<Vec<f32>, GpuError>> {
        let len = tensor.len();
        let pending = (len > 0).then(|| {
            self.rt
                .read_bytes(tensor.buffer(), tensor.offset, f32_size(&[len]))
        });
        async move {
            let Some(pending) = pending else {
                return Ok(Vec::new());
            };
            let bytes = pending.await?;
            Ok(bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect())
        }
    }

    fn top_k(
        &self,
        x: &GpuTensor,
        k: usize,
    ) -> impl Future<Output = Result<Vec<Vec<(u32, f32)>>, GpuError>> {
        let rows = x.rows();
        let gpu = self.top_k_rows(x, k);
        // k > 64, huge rows or many rows: read everything back.
        let host = gpu.is_none().then(|| (self.read(x), x.cols()));
        async move {
            if let Some(pending) = gpu {
                let bytes = pending.await?;
                let pairs: Vec<(u32, f32)> = bytes
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|b| {
                        let [i0, i1, i2, i3, v0, v1, v2, v3] = *b;
                        (
                            u32::from_le_bytes([i0, i1, i2, i3]),
                            f32::from_le_bytes([v0, v1, v2, v3]),
                        )
                    })
                    .collect();
                return Ok(pairs
                    .chunks(k)
                    .take(rows)
                    .map(|row| {
                        row.iter()
                            .copied()
                            .filter(|&(i, _)| i != u32::MAX)
                            .collect()
                    })
                    .collect());
            }
            match host {
                Some((values, cols)) => Ok(webslm_ops::reference::top_k(&values.await?, cols, k)),
                None => Ok(Vec::new()),
            }
        }
    }

    fn embedding(&self, table: &GpuWeight, ids: &[u32]) -> Result<GpuTensor, GpuError> {
        if let Some(&id) = ids.iter().find(|&&id| id as usize >= table.rows) {
            return Err(shape_error(
                "embedding",
                format!("id {id} >= vocabulary size {}", table.rows),
            ));
        }
        if ids.len() > self.rt.limits.max_compute_workgroups_per_dimension as usize {
            return Err(GpuError::Unsupported(format!(
                "{} ids in one gather",
                ids.len()
            )));
        }
        let y = self.output([ids.len(), table.cols]);
        if ids.is_empty() || table.cols == 0 {
            return Ok(y);
        }
        let kernel = self.kernel(
            &format!("embedding_{}", table.format),
            include_str!("shaders/embedding.wgsl"),
            &[Read, Write, ArenaRead, Uniform],
            &[("FORMAT", format_source(table.format))],
        );
        let ids_slice = self.rt.stage(&u32s(ids));
        let units = table.padded_cols / 8;
        for chunk in &table.chunks {
            let p = self.params(&[
                chunk.rows as u32,
                table.cols as u32,
                units as u32,
                table.row_words,
                table.blocks,
                chunk.scale_off,
                chunk.row0 as u32,
                ids.len() as u32,
            ]);
            self.rt.dispatch(
                &kernel,
                &[
                    Bind::Buffer(&chunk.buffer),
                    y.bind(),
                    Bind::Arena(ids_slice),
                    Bind::Arena(p),
                ],
                [units.div_ceil(64) as u32, ids.len() as u32, 1],
            );
        }
        Ok(y)
    }

    fn matmul(&self, x: &GpuTensor, w: &GpuWeight) -> Result<GpuTensor, GpuError> {
        Self::check_matmul(x, w)?;
        let (m, n, k) = (x.rows(), w.rows, w.cols);
        if (1..=MATVEC_MAX_M).contains(&m) && n > 0 {
            return self.matvec(x, w, Fused::default());
        }
        let y = self.output([m, n]);
        if m == 0 || n == 0 {
            return Ok(y);
        }
        // 64 x 64 tiles, 4 x 4 outputs per thread. (8 x 8 per thread was
        // measured 4x slower on Apple GPUs: its accumulators spill.)
        let (tm, tk) = (4, 32);
        let tile = 16 * tm;
        let kernel = self.kernel(
            &format!("matmul_{}_{tile}", w.format),
            include_str!("shaders/matmul.wgsl"),
            &[Read, Read, Write, Uniform],
            &[
                ("TM", tm.to_string()),
                ("TK", tk.to_string()),
                ("FORMAT", format_source(w.format)),
            ],
        );
        let m_tiles = m.div_ceil(tile);
        if m_tiles > self.rt.limits.max_compute_workgroups_per_dimension as usize {
            return Err(GpuError::Unsupported(format!("{m} rows in one matmul")));
        }
        for chunk in &w.chunks {
            let p = self.params(&[
                m as u32,
                chunk.rows as u32,
                k as u32,
                w.padded_cols as u32,
                w.row_words,
                w.blocks,
                chunk.scale_off,
                chunk.row0 as u32,
                n as u32,
                0,
                0,
                0,
            ]);
            self.rt.dispatch(
                &kernel,
                &[
                    Bind::Buffer(&chunk.buffer),
                    x.bind(),
                    y.bind(),
                    Bind::Arena(p),
                ],
                [chunk.rows.div_ceil(tile) as u32, m_tiles as u32, 1],
            );
        }
        Ok(y)
    }

    fn rms_norm_matmul(
        &self,
        x: &GpuTensor,
        weight: &GpuTensor,
        eps: f32,
        unit_offset: bool,
        w: &GpuWeight,
    ) -> Result<GpuTensor, GpuError> {
        Self::check_matmul(x, w)?;
        if (1..=MATVEC_MAX_M).contains(&x.rows()) && weight.len() == x.cols() && w.rows > 0 {
            return self.matvec(
                x,
                w,
                Fused {
                    norm: Some((weight, eps, unit_offset)),
                    ..Fused::default()
                },
            );
        }
        let normed = self.rms_norm(x, weight, eps, unit_offset)?;
        self.matmul(&normed, w)
    }

    fn matmul_add(
        &self,
        x: &GpuTensor,
        w: &GpuWeight,
        residual: &GpuTensor,
    ) -> Result<GpuTensor, GpuError> {
        Self::check_matmul(x, w)?;
        if (1..=MATVEC_MAX_M).contains(&x.rows())
            && residual.shape == [x.rows(), w.rows]
            && w.rows > 0
        {
            return self.matvec(
                x,
                w,
                Fused {
                    residual: Some(residual),
                    ..Fused::default()
                },
            );
        }
        let y = self.matmul(x, w)?;
        self.add(residual, &y)
    }

    fn swiglu_matmul_add(
        &self,
        gate: &GpuTensor,
        up: &GpuTensor,
        w: &GpuWeight,
        residual: &GpuTensor,
    ) -> Result<GpuTensor, GpuError> {
        Self::check_matmul(gate, w)?;
        if (1..=MATVEC_MAX_M).contains(&gate.rows())
            && up.shape == gate.shape
            && residual.shape == [gate.rows(), w.rows]
            && w.rows > 0
        {
            return self.matvec(
                gate,
                w,
                Fused {
                    up: Some(up),
                    residual: Some(residual),
                    ..Fused::default()
                },
            );
        }
        let h = self.swiglu(gate, up)?;
        self.matmul_add(&h, w, residual)
    }

    fn swiglu_matmul(
        &self,
        gate: &GpuTensor,
        up: &GpuTensor,
        w: &GpuWeight,
    ) -> Result<GpuTensor, GpuError> {
        Self::check_matmul(gate, w)?;
        if (1..=MATVEC_MAX_M).contains(&gate.rows()) && up.shape == gate.shape && w.rows > 0 {
            return self.matvec(
                gate,
                w,
                Fused {
                    up: Some(up),
                    ..Fused::default()
                },
            );
        }
        let h = self.swiglu(gate, up)?;
        self.matmul(&h, w)
    }

    fn sigmoid_mul_matmul(
        &self,
        x: &GpuTensor,
        gate: &GpuTensor,
        w: &GpuWeight,
        residual: Option<&GpuTensor>,
    ) -> Result<GpuTensor, GpuError> {
        Self::check_matmul(x, w)?;
        let groups = gate.cols();
        if (1..=MATVEC_MAX_M).contains(&x.rows())
            && gate.rows() == x.rows()
            && groups > 0
            && x.cols().is_multiple_of(groups)
            && residual.is_none_or(|r| r.shape == [x.rows(), w.rows])
            && w.rows > 0
        {
            return self.matvec(
                x,
                w,
                Fused {
                    gate: Some((gate, x.cols() / groups)),
                    residual,
                    ..Fused::default()
                },
            );
        }
        let y = self.sigmoid_mul(x, gate)?;
        match residual {
            Some(residual) => self.matmul_add(&y, w, residual),
            None => self.matmul(&y, w),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn attention_inputs(
        &self,
        q: &GpuTensor,
        k: &GpuTensor,
        v: &GpuTensor,
        head_norms: Option<(&GpuTensor, &GpuTensor, f32)>,
        positions: &[u32],
        rope: &Rope,
        cache: &mut GpuKvCache,
    ) -> Result<GpuTensor, GpuError> {
        let d = rope.head_dim;
        // One decode position whose q, k and v are consecutive ranges of
        // one buffer (the fused projection): a single dispatch.
        let fused = q.rows() == 1
            && k.shape == v.shape
            && k.cols() == cache.width
            && d > 0
            && d <= 256
            && q.cols().is_multiple_of(d)
            && k.cols().is_multiple_of(d)
            && rope.rotary_dim <= d
            && rope.inv_freq.len() == rope.rotary_dim / 2
            && head_norms.is_none_or(|(qn, kn, _)| qn.len() == d && kn.len() == d)
            && Rc::ptr_eq(&q.buf, &k.buf)
            && Rc::ptr_eq(&q.buf, &v.buf)
            && k.offset == q.offset + q.len() as u64 * 4
            && v.offset == k.offset + k.len() as u64 * 4
            && cache.len < cache.capacity
            && rope.check(positions, 1)
            && self.kv_fused_ready(cache)?;
        if !fused
            && (2..=MATVEC_MAX_M).contains(&q.rows())
            && k.shape == v.shape
            && k.rows() == q.rows()
            && k.cols() == cache.width
            && d > 0
            && d <= 256
            && q.cols().is_multiple_of(d)
            && k.cols().is_multiple_of(d)
            && rope.rotary_dim <= d
            && rope.inv_freq.len() == rope.rotary_dim / 2
            && head_norms.is_none_or(|(qn, kn, _)| qn.len() == d && kn.len() == d)
            && cache.len + q.rows() <= cache.capacity
            && rope.check(positions, q.rows())
            && Rc::ptr_eq(&q.buf, &k.buf)
            && Rc::ptr_eq(&q.buf, &v.buf)
            && k.offset >= q.offset + q.len() as u64 * 4
            && v.offset >= k.offset + k.len() as u64 * 4
            && let Some(target) = self.kv_rows_ready(cache, q.rows())?
        {
            return self.attention_inputs_rows(q, k, v, head_norms, positions, rope, cache, target);
        }
        if !fused {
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
            return Ok(q);
        }
        let Some((row, page)) = cache.fused_target() else {
            return Err(GpuError::Unsupported("unallocated KV cache".to_owned()));
        };
        let (keys, values) = (&page.keys, &page.values);
        let (heads, kv_heads) = (q.cols() / d, k.cols() / d);
        let q_out = self.output(q.shape);
        let half = rope.rotary_dim / 2;
        let table = if half > 0 {
            self.rope_table(positions, rope)
        } else {
            self.rt.stage(&[0; 4])
        };
        let kernel = self.kernel(
            "attention_inputs",
            include_str!("shaders/attention_inputs.wgsl"),
            &[Read, Read, Read, ArenaRead, Write, Write, Write, Uniform],
            &[],
        );
        let (eps, norms) = match head_norms {
            Some((qn, kn, eps)) => (eps, (qn.bind(), kn.bind())),
            None => (0.0, (q.bind(), q.bind())),
        };
        let total = (q.len() + 2 * k.len()) as u64 * 4;
        let p = self.params(&[
            heads as u32,
            kv_heads as u32,
            d as u32,
            half as u32,
            row as u32,
            u32::from(head_norms.is_some()),
            eps.to_bits(),
            0,
        ]);
        self.rt.dispatch(
            &kernel,
            &[
                Bind::Slice(q.buffer(), q.offset, total),
                norms.0,
                norms.1,
                Bind::Arena(table),
                q_out.bind(),
                Bind::Buffer(keys.buffer()),
                Bind::Buffer(values.buffer()),
                Bind::Arena(p),
            ],
            [(heads + kv_heads) as u32, 1, 1],
        );
        cache.len += 1;
        Ok(q_out)
    }

    #[allow(clippy::too_many_arguments)]
    fn attend(
        &self,
        q: &GpuTensor,
        k: &GpuTensor,
        v: &GpuTensor,
        head_norms: Option<(&GpuTensor, &GpuTensor, f32)>,
        positions: &[u32],
        rope: &Rope,
        cache: &mut GpuKvCache,
        params: &AttentionParams,
    ) -> Result<GpuTensor, GpuError> {
        if let Some(y) = self.attend_decode(q, k, v, head_norms, positions, rope, cache, params)? {
            return Ok(y);
        }
        let q = self.attention_inputs(q, k, v, head_norms, positions, rope, cache)?;
        self.attention(&q, cache, params)
    }

    fn gated_conv1d(
        &self,
        b: &GpuTensor,
        c: &GpuTensor,
        x: &GpuTensor,
        weight: &GpuTensor,
        bias: Option<&GpuTensor>,
        state: &mut GpuConvState,
    ) -> Result<GpuTensor, GpuError> {
        if b.shape != x.shape || c.shape != x.shape {
            return Err(shape_error(
                "gated_conv1d",
                format!("gates {:?} and {:?} for x {:?}", b.shape, c.shape, x.shape),
            ));
        }
        self.conv(x, weight, bias, Some((b, c)), state)
    }

    fn add(&self, a: &GpuTensor, b: &GpuTensor) -> Result<GpuTensor, GpuError> {
        self.binary("add", a, b)
    }

    fn mul(&self, a: &GpuTensor, b: &GpuTensor) -> Result<GpuTensor, GpuError> {
        self.binary("mul", a, b)
    }

    fn sigmoid_mul(&self, x: &GpuTensor, gate: &GpuTensor) -> Result<GpuTensor, GpuError> {
        let groups = gate.cols();
        if gate.rows() != x.rows() || groups == 0 || !x.cols().is_multiple_of(groups) {
            return Err(shape_error(
                "sigmoid_mul",
                format!("{:?} gated by {:?}", x.shape, gate.shape),
            ));
        }
        let y = self.output(x.shape);
        let n = x.len();
        if n == 0 {
            return Ok(y);
        }
        let kernel = self.kernel(
            "gate",
            include_str!("shaders/gate.wgsl"),
            &[Read, Read, Write, Uniform],
            &[],
        );
        let p = self.params(&[
            to_u32("sigmoid_mul", n)?,
            to_u32("sigmoid_mul", x.cols())?,
            to_u32("sigmoid_mul", groups)?,
            0,
        ]);
        self.rt.dispatch(
            &kernel,
            &[x.bind(), gate.bind(), y.bind(), Bind::Arena(p)],
            self.rt.grid(n.div_ceil(256) as u64),
        );
        Ok(y)
    }

    fn rms_norm(
        &self,
        x: &GpuTensor,
        weight: &GpuTensor,
        eps: f32,
        unit_offset: bool,
    ) -> Result<GpuTensor, GpuError> {
        self.norm(x, weight, eps, unit_offset, None)
    }

    fn rms_norm_add(
        &self,
        x: &GpuTensor,
        weight: &GpuTensor,
        eps: f32,
        unit_offset: bool,
        residual: &GpuTensor,
    ) -> Result<GpuTensor, GpuError> {
        if residual.shape != x.shape {
            return Err(shape_error(
                "rms_norm_add",
                format!("residual {:?} for x {:?}", residual.shape, x.shape),
            ));
        }
        self.norm(x, weight, eps, unit_offset, Some((residual, NormThen::Add)))
    }

    fn rms_norm_swiglu(
        &self,
        x: &GpuTensor,
        weight: &GpuTensor,
        eps: f32,
        unit_offset: bool,
        gate: &GpuTensor,
    ) -> Result<GpuTensor, GpuError> {
        if gate.shape != x.shape {
            return Err(shape_error(
                "rms_norm_swiglu",
                format!("gate {:?} for x {:?}", gate.shape, x.shape),
            ));
        }
        self.norm(x, weight, eps, unit_offset, Some((gate, NormThen::Swiglu)))
    }

    fn swiglu(&self, gate: &GpuTensor, up: &GpuTensor) -> Result<GpuTensor, GpuError> {
        if gate.shape != up.shape {
            return Err(shape_error(
                "swiglu",
                format!("{:?} and {:?}", gate.shape, up.shape),
            ));
        }
        self.binary("swiglu", gate, up)
    }

    fn softmax(&self, x: &GpuTensor) -> Result<GpuTensor, GpuError> {
        let y = self.output(x.shape);
        if x.len() == 0 {
            return Ok(y);
        }
        let kernel = self.kernel(
            "softmax",
            include_str!("shaders/softmax.wgsl"),
            &[Read, Write, Uniform],
            &[],
        );
        let p = self.params(&[x.cols() as u32, x.rows() as u32, 0, 0]);
        self.rt.dispatch(
            &kernel,
            &[x.bind(), y.bind(), Bind::Arena(p)],
            self.rt.grid(x.rows() as u64),
        );
        Ok(y)
    }

    fn rope(&self, x: &GpuTensor, positions: &[u32], rope: &Rope) -> Result<GpuTensor, GpuError> {
        let half = rope.rotary_dim / 2;
        if !rope.check(positions, x.rows()) || !x.cols().is_multiple_of(rope.head_dim) {
            return Err(shape_error(
                "rope",
                format!(
                    "{:?} with {} positions, head_dim {}, rotary_dim {}",
                    x.shape,
                    positions.len(),
                    rope.head_dim,
                    rope.rotary_dim
                ),
            ));
        }
        let y = self.output(x.shape);
        if x.len() == 0 {
            return Ok(y);
        }
        if half == 0 {
            let n = x.len();
            self.copy(x.bind(), y.bind(), 1, n, (n, 0), (n, 0))?;
            return Ok(y);
        }
        let table = self.rope_table(positions, rope);
        let kernel = self.kernel(
            "rope",
            include_str!("shaders/rope.wgsl"),
            &[Read, Write, ArenaRead, Uniform],
            &[],
        );
        let p = self.params(&[
            x.rows() as u32,
            x.cols() as u32,
            rope.head_dim as u32,
            half as u32,
        ]);
        self.rt.dispatch(
            &kernel,
            &[x.bind(), y.bind(), Bind::Arena(table), Bind::Arena(p)],
            self.rt.grid(x.len().div_ceil(256) as u64),
        );
        Ok(y)
    }

    fn kv_cache(
        &self,
        num_kv_heads: usize,
        head_dim: usize,
        capacity: usize,
    ) -> Result<GpuKvCache, GpuError> {
        self.new_kv_cache(
            (num_kv_heads, head_dim),
            capacity,
            0,
            &KvCacheOptions::default(),
        )
    }

    fn supports_kv_dtype(&self, dtype: KvDtype) -> bool {
        // Quantized caches are checked per layer (head sizes that are a
        // multiple of 4 for int8, 8 for int4, up to 256) when the cache is
        // made.
        matches!(dtype, KvDtype::F32 | KvDtype::Int8 | KvDtype::Int4)
    }

    fn kv_cache_with(
        &self,
        num_kv_heads: usize,
        head_dim: usize,
        capacity: usize,
        options: &KvCacheOptions,
    ) -> Result<GpuKvCache, GpuError> {
        self.new_kv_cache((num_kv_heads, head_dim), capacity, 0, options)
    }

    fn kv_cache_ring(
        &self,
        num_kv_heads: usize,
        head_dim: usize,
        slots: usize,
        capacity: usize,
    ) -> Result<GpuKvCache, GpuError> {
        if slots == 0 {
            return Err(shape_error("kv_cache_ring", "a ring of 0 slots"));
        }
        // A ring as large as the capacity is a plain cache.
        let slots = if slots < capacity { slots } else { 0 };
        self.new_kv_cache(
            (num_kv_heads, head_dim),
            capacity,
            slots,
            &KvCacheOptions::default(),
        )
    }

    fn kv_len(&self, cache: &GpuKvCache) -> usize {
        cache.len
    }

    fn kv_truncate(&self, cache: &mut GpuKvCache, len: usize) {
        self.kv_truncate_impl(cache, len);
    }

    fn kv_copy(&self, cache: &GpuKvCache) -> Option<Result<GpuKvCache, GpuError>> {
        Some(Ok(self.kv_copy_impl(cache)))
    }

    fn kv_bytes(&self, cache: &GpuKvCache) -> Option<u64> {
        Some(self.kv_bytes_impl(cache))
    }

    fn kv_export(
        &self,
        cache: &GpuKvCache,
    ) -> impl Future<Output = Option<Result<KvSnapshot, GpuError>>> {
        let pending = self.kv_export_impl(cache);
        async move { Some(pending.await) }
    }

    fn kv_import(
        &self,
        cache: &mut GpuKvCache,
        snapshot: &KvSnapshot,
    ) -> Option<Result<(), GpuError>> {
        self.kv_import_impl(cache, snapshot)
    }

    fn kv_key_similarity(&self, cache: &GpuKvCache) -> Option<Result<GpuTensor, GpuError>> {
        Some(self.kv_similarity(cache))
    }

    fn kv_retain(&self, cache: &mut GpuKvCache, rows: &[u32]) -> Option<Result<(), GpuError>> {
        Some(self.kv_retain_impl(cache, rows))
    }

    fn kv_append(
        &self,
        cache: &mut GpuKvCache,
        k: &GpuTensor,
        v: &GpuTensor,
    ) -> Result<(), GpuError> {
        if k.shape != v.shape || k.cols() != cache.width {
            return Err(shape_error(
                "kv_append",
                format!(
                    "keys {:?}, values {:?}, cache width {}",
                    k.shape, v.shape, cache.width
                ),
            ));
        }
        let end = cache.len + k.rows();
        if end > cache.capacity {
            return Err(shape_error(
                "kv_append",
                format!("{end} positions exceed the capacity of {}", cache.capacity),
            ));
        }
        if k.rows() == 0 {
            return Ok(());
        }
        if cache.is_f32() {
            self.kv_append_f32(cache, k, v)
        } else {
            self.kv_append_quantized(cache, k, v)
        }
    }

    fn attention(
        &self,
        q: &GpuTensor,
        cache: &GpuKvCache,
        p: &AttentionParams,
    ) -> Result<GpuTensor, GpuError> {
        let (h, kvh, d) = (p.num_heads, p.num_kv_heads, p.head_dim);
        let m = q.rows();
        if q.cols() != h * d || cache.width != kvh * d || kvh == 0 || !h.is_multiple_of(kvh) {
            return Err(shape_error(
                "attention",
                format!(
                    "q {:?}, cache width {}, {h} heads / {kvh} kv heads of {d}",
                    q.shape, cache.width
                ),
            ));
        }
        if p.start_pos + m != cache.len {
            return Err(shape_error(
                "attention",
                format!(
                    "{m} queries from position {} but the cache holds {}",
                    p.start_pos, cache.len
                ),
            ));
        }
        if d > 256 {
            return Err(GpuError::Unsupported(format!("head_dim {d} > 256")));
        }
        if cache.slots > 0 {
            // The first query must not see positions the ring dropped.
            let lo = p
                .sliding_window
                .map_or(0, |w| (p.start_pos + 1).saturating_sub(w));
            if lo < cache.len.saturating_sub(cache.slots) {
                return Err(shape_error(
                    "attention",
                    format!(
                        "position {lo} is no longer in the ring of {} slots ({m} queries from {}, window {:?})",
                        cache.slots, p.start_pos, p.sliding_window
                    ),
                ));
            }
        }
        if cache.len == 0 {
            return Ok(self.output(q.shape));
        }
        let max_dim = self.rt.limits.max_compute_workgroups_per_dimension as usize;
        if m > max_dim {
            return Err(GpuError::Unsupported(format!(
                "{m} queries in one attention"
            )));
        }
        // Several pages or quantized: attend segment by segment.
        let Some(page) = cache.single_page() else {
            return self.paged_attention(q, cache, p);
        };
        let (keys, values) = (&page.keys, &page.values);
        let y = self.output(q.shape);
        let total = cache.len;
        // Decode over a short cache: one pass, a workgroup of 256 threads
        // per head (`attention_decode.wgsl`).
        if m == 1 && 256 % d == 0 && total <= ONE_PASS_DECODE_KEYS {
            let kernel = self.kernel(
                "attention_decode",
                include_str!("shaders/attention_decode.wgsl"),
                &[Read, Read, Read, Write, Uniform],
                &[],
            );
            let params = self.params(&[
                h as u32,
                kvh as u32,
                d as u32,
                p.start_pos as u32,
                window_u32(p.sliding_window),
                cache.slots as u32,
                p.scale.to_bits(),
                0,
            ]);
            self.rt.dispatch(
                &kernel,
                &[
                    q.bind(),
                    Bind::Buffer(keys.buffer()),
                    Bind::Buffer(values.buffer()),
                    y.bind(),
                    Bind::Arena(params),
                ],
                [h as u32, 1, 1],
            );
            return Ok(y);
        }
        // Decode: split the keys so that about 256 workgroups share the
        // work, past 256 keys (below, one pass is cheaper than a second
        // dispatch); prefill already has one workgroup per query and head.
        let keys_per_split = if m == 1 && total > 64 {
            let target = 256usize.div_ceil(h).max(1);
            total.div_ceil(target).next_multiple_of(64).max(64)
        } else {
            total.max(1)
        };
        let splits = total.div_ceil(keys_per_split).max(1);
        let direct = splits == 1;
        let partial = if direct {
            y.buf.clone()
        } else {
            Rc::new(self.rt.alloc(f32_size(&[m, h, splits, d + 2])))
        };
        let kernel = self.kernel(
            "attention",
            include_str!("shaders/attention.wgsl"),
            &[Read, Read, Read, Write, Uniform],
            &[],
        );
        let params = self.params(&[
            h as u32,
            kvh as u32,
            d as u32,
            p.start_pos as u32,
            window_u32(p.sliding_window),
            splits as u32,
            keys_per_split as u32,
            p.scale.to_bits(),
            u32::from(direct),
            cache.slots as u32,
            0,
            0,
        ]);
        self.rt.dispatch(
            &kernel,
            &[
                q.bind(),
                Bind::Buffer(keys.buffer()),
                Bind::Buffer(values.buffer()),
                Bind::Buffer(partial.buffer()),
                Bind::Arena(params),
            ],
            [splits as u32, h as u32, m as u32],
        );
        if direct {
            return Ok(y);
        }
        let reduce = self.kernel(
            "attention_reduce",
            include_str!("shaders/attention_reduce.wgsl"),
            &[Read, Write, Uniform],
            &[],
        );
        let params = self.params(&[h as u32, d as u32, splits as u32, 0]);
        self.rt.dispatch(
            &reduce,
            &[
                Bind::Buffer(partial.buffer()),
                y.bind(),
                Bind::Arena(params),
            ],
            [h as u32, m as u32, 1],
        );
        Ok(y)
    }

    fn conv_state(&self, channels: usize, kernel: usize) -> Result<GpuConvState, GpuError> {
        if kernel == 0 {
            return Err(shape_error("conv_state", "kernel size 0"));
        }
        let bytes = (kernel - 1) * channels * 4;
        Ok(GpuConvState {
            channels,
            kernel,
            history: self.rt.upload_pooled(&vec![0u8; bytes])?,
            spare: self.rt.alloc(bytes.max(4) as u64),
        })
    }

    fn conv_copy(&self, state: &GpuConvState) -> Option<Result<GpuConvState, GpuError>> {
        let bytes = f32_size(&[state.kernel - 1, state.channels]);
        let history = self.rt.alloc(bytes.max(4));
        self.rt
            .copy_buffer(state.history.buffer(), history.buffer(), bytes);
        Some(Ok(GpuConvState {
            channels: state.channels,
            kernel: state.kernel,
            history,
            spare: self.rt.alloc(bytes.max(4)),
        }))
    }

    fn conv_export(
        &self,
        state: &GpuConvState,
    ) -> impl Future<Output = Option<Result<Vec<f32>, GpuError>>> {
        let n = (state.kernel - 1) * state.channels;
        let pending = self
            .rt
            .read_bytes(state.history.buffer(), 0, f32_size(&[n.max(1)]));
        async move {
            Some(pending.await.map(|bytes| {
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .take(n)
                    .map(|b| f32::from_le_bytes(*b))
                    .collect()
            }))
        }
    }

    fn conv_import(
        &self,
        state: &mut GpuConvState,
        history: &[f32],
    ) -> Option<Result<(), GpuError>> {
        let n = (state.kernel - 1) * state.channels;
        if history.len() != n {
            return Some(Err(shape_error(
                "conv_import",
                format!("{} values for a history of {n}", history.len()),
            )));
        }
        // A fresh buffer, like `conv_reset`: never touched by pending
        // commands.
        Some(
            self.rt
                .upload_pooled(&f32_bytes(history))
                .map(|history| state.history = history),
        )
    }

    fn conv_reset(&self, state: &mut GpuConvState) {
        // A fresh zeroed buffer: never touched by pending commands. On
        // failure (out of memory) keep the old history; the next upload
        // will report the error.
        if let Ok(history) = self
            .rt
            .upload_pooled(&vec![0u8; (state.kernel - 1) * state.channels * 4])
        {
            state.history = history;
        }
    }

    fn causal_conv1d(
        &self,
        x: &GpuTensor,
        weight: &GpuTensor,
        bias: Option<&GpuTensor>,
        state: &mut GpuConvState,
    ) -> Result<GpuTensor, GpuError> {
        self.conv(x, weight, bias, None, state)
    }

    fn split_cols(&self, x: &GpuTensor, widths: &[usize]) -> Result<Vec<GpuTensor>, GpuError> {
        if widths.iter().sum::<usize>() != x.cols() {
            return Err(shape_error(
                "split_cols",
                format!("widths {widths:?} of {:?}", x.shape),
            ));
        }
        // One row: every piece is a view. Several rows: one pass writing
        // every piece at a bindable offset of one buffer (2 to 4 pieces).
        if x.rows() == 1 || !(2..=4).contains(&widths.len()) || x.len() == 0 {
            let mut start = 0;
            let mut parts = Vec::with_capacity(widths.len());
            for &width in widths {
                parts.push(self.slice_cols(x, start, width)?);
                start += width;
            }
            return Ok(parts);
        }
        let rows = x.rows();
        let align = (self.rt.limits.min_storage_buffer_offset_alignment as usize / 4).max(1);
        let (mut starts, mut offsets) = ([0u32; 4], [0u32; 4]);
        let mut sizes = [0u32; 4];
        let (mut col, mut end) = (0, 0);
        for (i, &width) in widths.iter().enumerate() {
            starts[i] = col as u32;
            sizes[i] = width as u32;
            offsets[i] = end as u32;
            col += width;
            end = (end + rows * width).next_multiple_of(align);
        }
        let buf = Rc::new(self.rt.alloc(f32_size(&[end.max(1)])));
        let kernel = self.kernel(
            "split",
            include_str!("shaders/split.wgsl"),
            &[Read, Write, Uniform],
            &[],
        );
        let mut words = vec![rows as u32, x.cols() as u32, widths.len() as u32, 0];
        words.extend_from_slice(&starts);
        words.extend_from_slice(&sizes);
        words.extend_from_slice(&offsets);
        let p = self.params(&words);
        self.rt.dispatch(
            &kernel,
            &[x.bind(), Bind::Buffer(buf.buffer()), Bind::Arena(p)],
            self.rt.grid(x.len().div_ceil(256) as u64),
        );
        Ok(widths
            .iter()
            .enumerate()
            .map(|(i, &width)| GpuTensor {
                shape: [rows, width],
                buf: Rc::clone(&buf),
                offset: u64::from(offsets[i]) * 4,
                spare: None,
            })
            .collect())
    }

    fn slice_cols(&self, x: &GpuTensor, start: usize, len: usize) -> Result<GpuTensor, GpuError> {
        if start + len > x.cols() {
            return Err(shape_error(
                "slice_cols",
                format!("{start}..{} of {:?}", start + len, x.shape),
            ));
        }
        // A slice of one row is contiguous: a view when aligned.
        if x.rows() == 1
            && len > 0
            && let Some(view) = self.view(x, start, [1, len])
        {
            return Ok(view);
        }
        let y = self.output([x.rows(), len]);
        self.copy(
            x.bind(),
            y.bind(),
            x.rows(),
            len,
            (x.cols(), start),
            (len, 0),
        )?;
        Ok(y)
    }

    fn slice_rows(&self, x: &GpuTensor, start: usize, len: usize) -> Result<GpuTensor, GpuError> {
        if start + len > x.rows() {
            return Err(shape_error(
                "slice_rows",
                format!("{start}..{} of {:?}", start + len, x.shape),
            ));
        }
        let n = len * x.cols();
        if n > 0
            && let Some(view) = self.view(x, start * x.cols(), [len, x.cols()])
        {
            return Ok(view);
        }
        let y = self.output([len, x.cols()]);
        self.copy(x.bind(), y.bind(), 1, n, (n, start * x.cols()), (n, 0))?;
        Ok(y)
    }

    fn concat_rows(&self, parts: &[GpuTensor]) -> Result<GpuTensor, GpuError> {
        let Some(first) = parts.first() else {
            return Err(shape_error("concat_rows", "nothing to concatenate"));
        };
        let cols = first.cols();
        if let Some(p) = parts.iter().find(|p| p.cols() != cols) {
            return Err(shape_error(
                "concat_rows",
                format!("{:?} under {cols}-column rows", p.shape),
            ));
        }
        if let [only] = parts {
            return Ok(only.clone());
        }
        let rows = parts.iter().map(GpuTensor::rows).sum();
        let y = self.output([rows, cols]);
        let mut off = 0;
        for p in parts {
            let n = p.len();
            if n > 0 {
                self.copy(p.bind(), y.bind(), 1, n, (n, 0), (n, off))?;
            }
            off += n;
        }
        Ok(y)
    }

    fn reshape(&self, x: &GpuTensor, shape: Shape) -> Result<GpuTensor, GpuError> {
        if product(&shape) != x.len() as u64 {
            return Err(shape_error(
                "reshape",
                format!("{:?} into {shape:?}", x.shape),
            ));
        }
        Ok(GpuTensor {
            shape,
            buf: Rc::clone(&x.buf),
            offset: x.offset,
            spare: None,
        })
    }

    fn layer_norm(
        &self,
        x: &GpuTensor,
        weight: &GpuTensor,
        bias: Option<&GpuTensor>,
        eps: f32,
    ) -> Result<GpuTensor, GpuError> {
        let cols = x.cols();
        if weight.shape != [1, cols] || bias.is_some_and(|b| b.shape != [1, cols]) {
            return Err(shape_error(
                "layer_norm",
                format!(
                    "{:?} with weight {:?} and bias {:?}",
                    x.shape,
                    weight.shape,
                    bias.map(|b| b.shape)
                ),
            ));
        }
        let y = self.output(x.shape);
        if x.len() == 0 {
            return Ok(y);
        }
        let kernel = self.kernel(
            "layer_norm",
            include_str!("shaders/layer_norm.wgsl"),
            &[Read, Read, Read, Write, Uniform],
            &[],
        );
        let p = self.params(&[
            to_u32("layer_norm", cols)?,
            to_u32("layer_norm", x.rows())?,
            eps.to_bits(),
            u32::from(bias.is_some()),
        ]);
        // Without a bias, the weight is bound in its place (never read).
        let b = bias.unwrap_or(weight);
        self.rt.dispatch(
            &kernel,
            &[x.bind(), weight.bind(), b.bind(), y.bind(), Bind::Arena(p)],
            self.rt.grid(x.rows() as u64),
        );
        Ok(y)
    }

    fn gelu(&self, x: &GpuTensor, kind: Gelu) -> Result<GpuTensor, GpuError> {
        let name = match kind {
            Gelu::Erf => "gelu_erf",
            Gelu::Tanh => "gelu_tanh",
        };
        self.binary(name, x, x)
    }

    fn encoder_attention(
        &self,
        q: &GpuTensor,
        k: &GpuTensor,
        v: &GpuTensor,
        p: &EncoderAttentionParams,
    ) -> Result<GpuTensor, GpuError> {
        let (h, d) = (p.num_heads, p.head_dim);
        let width = h * d;
        if width == 0 || q.cols() != width || k.shape != v.shape || k.cols() != width {
            return Err(shape_error(
                "encoder_attention",
                format!(
                    "q {:?}, k {:?}, v {:?}, {h} heads of {d}",
                    q.shape, k.shape, v.shape
                ),
            ));
        }
        let (m, n) = (q.rows(), k.rows());
        if m > self.rt.limits.max_compute_workgroups_per_dimension as usize {
            return Err(GpuError::Unsupported(format!(
                "{m} queries in one attention"
            )));
        }
        let y = self.output(q.shape);
        if m == 0 || n == 0 {
            return Ok(y);
        }
        if d > 256 {
            // Heads wider than the prefill kernel's query buffer (the full
            // VAE's single 512-channel head).
            let window = match p.window {
                Some(w) => to_u32("encoder_attention", w.min(m + n))?,
                None => 0,
            };
            self.wide_attention([q, k, v, &y], [h, h, d, n], window, 0, p.scale, 0.0)?;
            return Ok(y);
        }
        // The prefill attention kernel, one split, every key visible.
        let kernel = self.kernel(
            "attention",
            include_str!("shaders/attention.wgsl"),
            &[Read, Read, Read, Write, Uniform],
            &[],
        );
        // The shader's band is `window - 1` keys on each side (a band wider
        // than both tensors sees every key: capped there, no overflow).
        let window = match p.window {
            Some(w) => to_u32("encoder_attention", w.min(m + n) + 1)?,
            None => 0,
        };
        let params = self.params(&[
            h as u32,
            h as u32,
            d as u32,
            0,
            window,
            1,
            to_u32("encoder_attention", n)?,
            p.scale.to_bits(),
            1,
            0,
            to_u32("encoder_attention", n)?,
            0,
        ]);
        self.rt.dispatch(
            &kernel,
            &[q.bind(), k.bind(), v.bind(), y.bind(), Bind::Arena(params)],
            [1, h as u32, m as u32],
        );
        Ok(y)
    }

    fn sequence_attention(
        &self,
        q: &GpuTensor,
        k: &GpuTensor,
        v: &GpuTensor,
        p: &SequenceAttentionParams,
    ) -> Result<GpuTensor, GpuError> {
        let (h, kvh, d) = (p.num_heads, p.num_kv_heads, p.head_dim);
        if h == 0
            || d == 0
            || kvh == 0
            || !h.is_multiple_of(kvh)
            || q.cols() != h * d
            || k.shape != v.shape
            || k.cols() != kvh * d
        {
            return Err(shape_error(
                "sequence_attention",
                format!(
                    "q {:?}, k {:?}, v {:?}, {h} heads / {kvh} kv heads of {d}",
                    q.shape, k.shape, v.shape
                ),
            ));
        }
        let (m, n) = (q.rows(), k.rows());
        if m > self.rt.limits.max_compute_workgroups_per_dimension as usize {
            return Err(GpuError::Unsupported(format!(
                "{m} queries in one attention"
            )));
        }
        if p.causal && m > n {
            return Err(GpuError::Unsupported(format!(
                "causal attention of {m} queries over {n} keys"
            )));
        }
        let y = self.output(q.shape);
        if m == 0 || n == 0 {
            return Ok(y);
        }
        let softcap = p.softcap.filter(|&c| c > 0.0).unwrap_or(0.0);
        // The first query's position.
        let start = if p.causal { n - m } else { 0 };
        if d > 256 {
            let causal = if p.causal {
                to_u32("sequence_attention", start + 1)?
            } else {
                0
            };
            self.wide_attention([q, k, v, &y], [h, kvh, d, n], 0, causal, p.scale, softcap)?;
            return Ok(y);
        }
        let kernel = self.kernel(
            "attention",
            include_str!("shaders/attention.wgsl"),
            &[Read, Read, Read, Write, Uniform],
            &[],
        );
        let keys = to_u32("sequence_attention", n)?;
        let params = self.params(&[
            h as u32,
            kvh as u32,
            d as u32,
            to_u32("sequence_attention", start)?,
            0,
            1,
            keys,
            p.scale.to_bits(),
            1,
            0,
            if p.causal { 0 } else { keys },
            softcap.to_bits(),
        ]);
        self.rt.dispatch(
            &kernel,
            &[q.bind(), k.bind(), v.bind(), y.bind(), Bind::Arena(params)],
            [1, h as u32, m as u32],
        );
        Ok(y)
    }

    fn linear_attention(
        &self,
        q: &GpuTensor,
        k: &GpuTensor,
        v: &GpuTensor,
        p: &LinearAttentionParams,
    ) -> Result<GpuTensor, GpuError> {
        let (h, d) = (p.num_heads, p.head_dim);
        let width = h * d;
        if width == 0 || q.cols() != width || k.shape != v.shape || k.cols() != width {
            return Err(shape_error(
                "linear_attention",
                format!(
                    "q {:?}, k {:?}, v {:?}, {h} heads of {d}",
                    q.shape, k.shape, v.shape
                ),
            ));
        }
        let (m, n) = (q.rows(), k.rows());
        let y = self.output(q.shape);
        if m == 0 {
            return Ok(y);
        }
        let entries = h * d * (d + 1);
        let state = self.output([1, entries]);
        let kernel = self.kernel(
            "linear_attention_state",
            include_str!("shaders/linear_attention_state.wgsl"),
            &[Read, Read, Write, Uniform],
            &[],
        );
        let params = self.params(&[
            h as u32,
            d as u32,
            to_u32("linear_attention", n)?,
            to_u32("linear_attention", entries)?,
        ]);
        self.rt.dispatch(
            &kernel,
            &[k.bind(), v.bind(), state.bind(), Bind::Arena(params)],
            self.rt.grid(entries.div_ceil(256) as u64),
        );
        let total = m * width;
        let kernel = self.kernel(
            "linear_attention_out",
            include_str!("shaders/linear_attention_out.wgsl"),
            &[Read, Read, Write, Uniform],
            &[],
        );
        let params = self.params(&[
            h as u32,
            d as u32,
            to_u32("linear_attention", total)?,
            p.eps.to_bits(),
        ]);
        self.rt.dispatch(
            &kernel,
            &[q.bind(), state.bind(), y.bind(), Bind::Arena(params)],
            self.rt.grid(total.div_ceil(256) as u64),
        );
        Ok(y)
    }

    fn depthwise_conv2d(
        &self,
        x: &GpuTensor,
        weight: &GpuTensor,
        bias: Option<&GpuTensor>,
        p: &Conv2dParams,
    ) -> Result<GpuTensor, GpuError> {
        let (c, k) = (p.in_channels, p.kernel);
        if !p.is_valid()
            || x.shape != [p.height * p.width, c]
            || weight.shape != [c, k * k]
            || bias.is_some_and(|b| b.shape != [1, c])
        {
            return Err(shape_error(
                "depthwise_conv2d",
                format!(
                    "x {:?}, weight {:?}, bias {:?} for {p:?}",
                    x.shape,
                    weight.shape,
                    bias.map(|b| b.shape)
                ),
            ));
        }
        let (oh, ow) = (p.out_height(), p.out_width());
        let y = self.output([oh * ow, c]);
        let n = y.len();
        if n == 0 {
            return Ok(y);
        }
        let kernel = self.kernel(
            "depthwise_conv2d",
            include_str!("shaders/depthwise_conv2d.wgsl"),
            &[Read, Read, Read, Write, Uniform],
            &[],
        );
        let params = self.params(&[
            to_u32("depthwise_conv2d", n)?,
            c as u32,
            p.height as u32,
            p.width as u32,
            ow as u32,
            k as u32,
            p.stride as u32,
            p.padding as u32,
            u32::from(bias.is_some()),
            0,
            0,
            0,
        ]);
        // Without a bias, the weight is bound in its place (never read).
        let b = bias.unwrap_or(weight);
        self.rt.dispatch(
            &kernel,
            &[
                x.bind(),
                weight.bind(),
                b.bind(),
                y.bind(),
                Bind::Arena(params),
            ],
            self.rt.grid(n.div_ceil(256) as u64),
        );
        Ok(y)
    }

    fn conv2d(
        &self,
        x: &GpuTensor,
        w: &GpuWeight,
        bias: Option<&GpuTensor>,
        p: &Conv2dParams,
    ) -> Result<GpuTensor, GpuError> {
        let cout = w.rows;
        if !p.is_valid()
            || x.shape != [p.height * p.width, p.in_channels]
            || w.cols != p.patch_len()
            || bias.is_some_and(|b| b.shape != [1, cout])
        {
            return Err(shape_error(
                "conv2d",
                format!(
                    "x {:?}, weight [{cout}, {}], bias {:?}, {p:?}",
                    x.shape,
                    w.cols,
                    bias.map(|b| b.shape)
                ),
            ));
        }
        let (oh, ow) = (p.out_height(), p.out_width());
        let m = oh * ow;
        let y = self.output([m, cout]);
        if m == 0 || cout == 0 {
            return Ok(y);
        }
        let (tm, tk) = (4, 32);
        let tile = 16 * tm;
        let kernel = self.kernel(
            &format!("conv2d_{}", w.format),
            include_str!("shaders/conv2d.wgsl"),
            &[Read, Read, Write, Read, Uniform],
            &[
                ("TM", tm.to_string()),
                ("TK", tk.to_string()),
                ("FORMAT", format_source(w.format)),
            ],
        );
        let m_tiles = m.div_ceil(tile);
        if m_tiles > self.rt.limits.max_compute_workgroups_per_dimension as usize {
            return Err(GpuError::Unsupported(format!(
                "{m} output pixels in one convolution"
            )));
        }
        let geometry = [
            to_u32("conv2d", p.height)?,
            to_u32("conv2d", p.width)?,
            to_u32("conv2d", p.in_channels)?,
            to_u32("conv2d", ow)?,
            to_u32("conv2d", p.kernel)?,
            to_u32("conv2d", p.stride)?,
            to_u32("conv2d", p.padding)?,
            u32::from(bias.is_some()),
        ];
        for chunk in &w.chunks {
            let mut words = vec![
                to_u32("conv2d", m)?,
                chunk.rows as u32,
                w.cols as u32,
                w.padded_cols as u32,
                w.row_words,
                w.blocks,
                chunk.scale_off,
                chunk.row0 as u32,
                cout as u32,
            ];
            words.extend(geometry);
            words.extend([0, 0, 0]);
            let params = self.params(&words);
            self.rt.dispatch(
                &kernel,
                &[
                    Bind::Buffer(&chunk.buffer),
                    x.bind(),
                    y.bind(),
                    // Without a bias, x is bound in its place (never read).
                    bias.map_or(x.bind(), GpuTensor::bind),
                    Bind::Arena(params),
                ],
                [chunk.rows.div_ceil(tile) as u32, m_tiles as u32, 1],
            );
        }
        Ok(y)
    }

    fn group_norm(
        &self,
        x: &GpuTensor,
        weight: &GpuTensor,
        bias: &GpuTensor,
        groups: usize,
        eps: f32,
        silu: bool,
    ) -> Result<GpuTensor, GpuError> {
        let c = x.cols();
        if groups == 0
            || !c.is_multiple_of(groups)
            || weight.shape != [1, c]
            || bias.shape != [1, c]
        {
            return Err(shape_error(
                "group_norm",
                format!(
                    "{:?} in {groups} groups, weight {:?}, bias {:?}",
                    x.shape, weight.shape, bias.shape
                ),
            ));
        }
        let y = self.output(x.shape);
        let pixels = x.rows();
        if pixels == 0 || c == 0 {
            return Ok(y);
        }
        let size = c / groups;
        // About 4096 values per split, at most 65535 splits.
        let max_groups = self.rt.limits.max_compute_workgroups_per_dimension as usize;
        let per_split = (4096 / size).max(1).max(pixels.div_ceil(max_groups));
        let splits = pixels.div_ceil(per_split);
        if groups > max_groups {
            return Err(GpuError::Unsupported(format!("{groups} groups")));
        }
        let stats = self.rt.alloc(f32_size(&[groups, splits, 3]));
        let kernel = self.kernel(
            "group_norm_stats",
            include_str!("shaders/group_norm_stats.wgsl"),
            &[Read, Write, Uniform],
            &[],
        );
        let p = self.params(&[
            to_u32("group_norm", pixels)?,
            to_u32("group_norm", c)?,
            to_u32("group_norm", size)?,
            to_u32("group_norm", per_split)?,
            to_u32("group_norm", splits)?,
            0,
            0,
            0,
        ]);
        self.rt.dispatch(
            &kernel,
            &[x.bind(), Bind::Buffer(stats.buffer()), Bind::Arena(p)],
            [splits as u32, groups as u32, 1],
        );
        let norm = self.rt.alloc(f32_size(&[groups, 2]));
        let kernel = self.kernel(
            "group_norm_merge",
            include_str!("shaders/group_norm_merge.wgsl"),
            &[Read, Write, Uniform],
            &[],
        );
        let p = self.params(&[groups as u32, splits as u32, eps.to_bits(), 0]);
        self.rt.dispatch(
            &kernel,
            &[
                Bind::Buffer(stats.buffer()),
                Bind::Buffer(norm.buffer()),
                Bind::Arena(p),
            ],
            [groups.div_ceil(64) as u32, 1, 1],
        );
        let kernel = self.kernel(
            "group_norm",
            include_str!("shaders/group_norm.wgsl"),
            &[Read, Read, Read, Read, Write, Uniform],
            &[],
        );
        let n = x.len();
        let p = self.params(&[
            to_u32("group_norm", n)?,
            c as u32,
            size as u32,
            u32::from(silu),
        ]);
        self.rt.dispatch(
            &kernel,
            &[
                x.bind(),
                Bind::Buffer(norm.buffer()),
                weight.bind(),
                bias.bind(),
                y.bind(),
                Bind::Arena(p),
            ],
            self.rt.grid(n.div_ceil(256) as u64),
        );
        Ok(y)
    }

    fn upsample_nearest(
        &self,
        x: &GpuTensor,
        height: usize,
        width: usize,
        factor: usize,
    ) -> Result<GpuTensor, GpuError> {
        let c = x.cols();
        if factor == 0 || x.rows() != height * width {
            return Err(shape_error(
                "upsample_nearest",
                format!("{:?} as a {height}x{width} image, factor {factor}", x.shape),
            ));
        }
        let y = self.output([height * width * factor * factor, c]);
        let n = y.len();
        if n == 0 {
            return Ok(y);
        }
        let kernel = self.kernel(
            "upsample",
            include_str!("shaders/upsample.wgsl"),
            &[Read, Write, Uniform],
            &[],
        );
        let p = self.params(&[
            to_u32("upsample_nearest", n)?,
            c as u32,
            width as u32,
            factor as u32,
        ]);
        self.rt.dispatch(
            &kernel,
            &[x.bind(), y.bind(), Bind::Arena(p)],
            self.rt.grid(n.div_ceil(256) as u64),
        );
        Ok(y)
    }

    fn concat_cols(&self, parts: &[GpuTensor]) -> Result<GpuTensor, GpuError> {
        let Some(first) = parts.first() else {
            return Err(shape_error("concat_cols", "nothing to concatenate"));
        };
        let rows = first.rows();
        if let Some(p) = parts.iter().find(|p| p.rows() != rows) {
            return Err(shape_error(
                "concat_cols",
                format!("{:?} beside {rows}-row tensors", p.shape),
            ));
        }
        if let [only] = parts {
            return Ok(only.clone());
        }
        let cols: usize = parts.iter().map(GpuTensor::cols).sum();
        let y = self.output([rows, cols]);
        let mut off = 0;
        for p in parts {
            self.copy(
                p.bind(),
                y.bind(),
                rows,
                p.cols(),
                (p.cols(), 0),
                (cols, off),
            )?;
            off += p.cols();
        }
        Ok(y)
    }

    fn unary(&self, x: &GpuTensor, op: Unary) -> Result<GpuTensor, GpuError> {
        let name = match op {
            Unary::Silu => "silu",
            Unary::Relu => "relu",
            Unary::Tanh => "tanh",
        };
        self.binary(name, x, x)
    }

    fn gated_delta_net(
        &self,
        qkv: &GpuTensor,
        a: &GpuTensor,
        b: &GpuTensor,
        a_log: &GpuTensor,
        dt_bias: &GpuTensor,
        state: GpuTensor,
        p: &DeltaNetParams,
    ) -> Result<(GpuTensor, GpuTensor), GpuError> {
        let (m, nv) = (qkv.rows(), p.num_v_heads);
        if a.shape != [m, nv] || b.shape != [m, nv] {
            return Err(shape_error(
                "gated_delta_net",
                format!(
                    "qkv {:?}, a {:?}, b {:?} for {p:?}",
                    qkv.shape, a.shape, b.shape
                ),
            ));
        }
        self.delta_net(qkv, (a, nv, 0), (b, nv, 0), a_log, dt_bias, state, p)
    }

    fn gated_delta_net_packed(
        &self,
        qkv: &GpuTensor,
        gates: &GpuTensor,
        a_log: &GpuTensor,
        dt_bias: &GpuTensor,
        state: GpuTensor,
        p: &DeltaNetParams,
    ) -> Result<(GpuTensor, GpuTensor), GpuError> {
        let (m, nv) = (qkv.rows(), p.num_v_heads);
        if gates.shape != [m, 2 * nv] {
            return Err(shape_error(
                "gated_delta_net_packed",
                format!("qkv {:?}, gates {:?} for {p:?}", qkv.shape, gates.shape),
            ));
        }
        // `b` then `a` in each row of one binding.
        self.delta_net(
            qkv,
            (gates, 2 * nv, nv),
            (gates, 2 * nv, 0),
            a_log,
            dt_bias,
            state,
            p,
        )
    }
}

impl GpuBackend {
    /// The Gated DeltaNet recurrence (`delta_net.wgsl`), the gates `a` and
    /// `b` each read as `(tensor, row stride, first column)`.
    #[allow(clippy::too_many_arguments)]
    fn delta_net(
        &self,
        qkv: &GpuTensor,
        (a, a_stride, a_col): (&GpuTensor, usize, usize),
        (b, b_stride, b_col): (&GpuTensor, usize, usize),
        a_log: &GpuTensor,
        dt_bias: &GpuTensor,
        state: GpuTensor,
        p: &DeltaNetParams,
    ) -> Result<(GpuTensor, GpuTensor), GpuError> {
        let (nv, dk, dv) = (p.num_v_heads, p.k_head_dim, p.v_head_dim);
        let m = qkv.rows();
        if !p.is_valid()
            || qkv.cols() != p.qkv_width()
            || a_log.shape != [1, nv]
            || dt_bias.shape != [1, nv]
            || state.shape != p.state_shape()
        {
            return Err(shape_error(
                "gated_delta_net",
                format!(
                    "qkv {:?}, a {:?}, b {:?}, state {:?} for {p:?}",
                    qkv.shape, a.shape, b.shape, state.shape
                ),
            ));
        }
        if dk > 256 || !dk.is_multiple_of(4) {
            return Err(GpuError::Unsupported(format!(
                "key head_dim {dk} (the kernel takes multiples of 4 up to 256)"
            )));
        }
        let y = self.output([m, nv * dv]);
        // The state before `state` is the output buffer when nothing else
        // holds it (no snapshot): a layer's state alternates between two
        // buffers, and warm steps reuse their bind groups.
        let shape = p.state_shape();
        let bytes = f32_size(&shape);
        let mut new_state = match &state.spare {
            Some(spare) if Rc::strong_count(spare) == 1 && spare.buffer().size() >= bytes => {
                GpuTensor {
                    shape,
                    buf: Rc::clone(spare),
                    offset: 0,
                    spare: None,
                }
            }
            _ => self.output(shape),
        };
        if state.offset == 0 && !Rc::ptr_eq(&state.buf, &new_state.buf) {
            new_state.spare = Some(Rc::clone(&state.buf));
        }
        if m == 0 {
            let n = state.len();
            self.copy(state.bind(), new_state.bind(), 1, n, (n, 0), (n, 0))?;
            return Ok((y, new_state));
        }
        let kernel = self.kernel(
            "delta_net",
            include_str!("shaders/delta_net.wgsl"),
            &[Read, Read, Read, Read, Read, Read, Write, Write, Uniform],
            &[],
        );
        let u = |v: usize| to_u32("gated_delta_net", v);
        let params = self.params(&[
            u(m)?,
            u(p.num_k_heads)?,
            u(nv)?,
            u(dk)?,
            u(dv)?,
            u(qkv.cols())?,
            u(a_stride)?,
            u(a_col)?,
            u(b_stride)?,
            u(b_col)?,
            0,
            0,
        ]);
        self.rt.dispatch(
            &kernel,
            &[
                qkv.bind(),
                a.bind(),
                b.bind(),
                a_log.bind(),
                dt_bias.bind(),
                state.bind(),
                new_state.bind(),
                y.bind(),
                Bind::Arena(params),
            ],
            [nv as u32, dv.div_ceil(32) as u32, 1],
        );
        Ok((y, new_state))
    }
}

#[cfg(test)]
mod tests;
