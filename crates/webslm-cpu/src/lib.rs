//! CPU backend.
//!
//! f32 activations; weights stay in their load format (F32, F16, BF16, Q8_0,
//! Q4_0, or the other 4-bit formats, expanded to f32 rows inside the
//! matmul). Hot ops run through a kernel table chosen once per instruction
//! set ([`Isa`]): portable scalar code, NEON (with `dotprod` and `i8mm`),
//! AVX2 (with AVX-VNNI or AVX-512 VNNI), or WebAssembly SIMD128 and relaxed
//! SIMD. Quantized weights are multiplied against activations quantized once
//! per matmul (14 bits for Q8_0, 8 bits for Q4_0), with exact integer dot
//! products.
//!
//! On native targets, matmul rows and attention heads are split across a
//! rayon pool ([`parallel`]); results are bit-identical for any thread count.
//! In `wasm32`, the `threads` feature does the same on a pool of Web Workers
//! (see [`parallel`]); other wasm builds are single-threaded.
//!
//! # Reproducibility
//!
//! For a given build and kernel set, results never depend on the thread
//! count. With [`CpuOptions::deterministic`] they do not depend on the
//! kernel set either: every instruction set, natively and in wasm32,
//! produces the same bits as the scalar reference, so native and browser
//! runs of the same model give bit-identical logits. Only f32
//! multiply-adds change (an explicit multiply then add instead of a fused
//! multiply-add): F32, F16 and BF16 matmuls and attention run slower on FMA
//! hardware, quantized matmuls (exact integer dot products, the same float
//! combination everywhere) not at all. See [`kernels`] for the evaluation
//! order.

use std::future::{Future, ready};
use std::sync::Arc;

use webslm_core::{HostWeight, WeightFormat};
use webslm_ops::{AttentionParams, Backend, Rope, Shape};

pub mod isa;
pub mod kernels;
pub mod parallel;

pub use isa::Isa;
pub use kernels::Kernels;
pub use parallel::num_threads;
#[cfg(not(target_arch = "wasm32"))]
pub use parallel::set_num_threads;
#[cfg(all(target_arch = "wasm32", feature = "threads"))]
pub use parallel::set_wasm_threads;

/// Whether this build was compiled with wasm SIMD128 enabled.
///
/// The workspace enables `+simd128` for `wasm32-unknown-unknown` in
/// `.cargo/config.toml`; native builds report `false`.
pub const fn simd128_enabled() -> bool {
    cfg!(all(target_arch = "wasm32", target_feature = "simd128"))
}

/// Whether this build was compiled with wasm relaxed SIMD enabled.
pub const fn relaxed_simd_enabled() -> bool {
    cfg!(all(
        target_arch = "wasm32",
        target_feature = "simd128",
        target_feature = "relaxed-simd"
    ))
}

/// Errors raised by the CPU backend.
#[derive(Debug, thiserror::Error)]
pub enum CpuError {
    /// Operands have incompatible shapes, or an index is out of range.
    #[error("{op}: {detail}")]
    Shape { op: &'static str, detail: String },

    /// The thread pool cannot be configured.
    #[error("thread pool: {0}")]
    ThreadPool(String),

    /// The requested kernel set cannot run on this CPU or build.
    #[error("the {0} kernels are not supported by this CPU or build")]
    UnsupportedIsa(Isa),
}

fn shape_error(op: &'static str, detail: impl Into<String>) -> CpuError {
    CpuError::Shape {
        op,
        detail: detail.into(),
    }
}

/// A row-major f32 matrix in host memory.
#[derive(Debug, Clone, PartialEq)]
pub struct CpuTensor {
    shape: Shape,
    /// Shared so that cloning a handle is cheap.
    data: Arc<Vec<f32>>,
}

impl CpuTensor {
    /// The values, row-major.
    pub fn data(&self) -> &[f32] {
        &self.data
    }

    fn new(data: Vec<f32>, shape: Shape) -> Self {
        debug_assert_eq!(data.len(), shape[0] * shape[1]);
        Self {
            shape,
            data: Arc::new(data),
        }
    }

    fn rows(&self) -> usize {
        self.shape[0]
    }

    fn cols(&self) -> usize {
        self.shape[1]
    }
}

/// Keys and values of every cached position, `[len, kv_heads * head_dim]`.
#[derive(Debug, Clone)]
pub struct CpuKvCache {
    width: usize,
    capacity: usize,
    keys: Vec<f32>,
    values: Vec<f32>,
}

impl CpuKvCache {
    fn len(&self) -> usize {
        self.keys.len() / self.width
    }
}

/// The last `kernel - 1` inputs of a causal convolution, oldest first.
#[derive(Debug, Clone)]
pub struct CpuConvState {
    channels: usize,
    kernel: usize,
    history: Vec<f32>,
}

/// Options of [`CpuBackend::new`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CpuOptions {
    /// Kernel set. `None` uses [`Isa::default_for_process`]: the
    /// `WEBSLM_CPU_KERNELS` environment variable when set, otherwise the
    /// fastest set this CPU or build supports.
    pub isa: Option<Isa>,
    /// Use kernels whose results are bit-identical on every instruction set
    /// and target (see the crate documentation).
    pub deterministic: bool,
}

/// The CPU backend.
///
/// The value `CpuBackend` is the default configuration (default kernel
/// set, not deterministic); [`CpuBackend::new`] chooses other options.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct CpuBackend {
    options: CpuOptions,
}

/// The CPU backend with default options, usable as `CpuBackend` like a unit
/// struct.
#[allow(non_upper_case_globals)]
pub const CpuBackend: CpuBackend = CpuBackend {
    options: CpuOptions {
        isa: None,
        deterministic: false,
    },
};

impl CpuBackend {
    /// A backend with explicit options.
    ///
    /// # Errors
    ///
    /// Fails if `options.isa` cannot run on this CPU or build.
    pub fn new(options: CpuOptions) -> Result<Self, CpuError> {
        if let Some(isa) = options.isa
            && !isa.is_supported()
        {
            return Err(CpuError::UnsupportedIsa(isa));
        }
        Ok(Self { options })
    }

    /// The options this backend was created with.
    pub fn options(&self) -> CpuOptions {
        self.options
    }

    /// The kernel set in use.
    pub fn isa(&self) -> Isa {
        self.kernels().isa
    }

    /// Whether the deterministic kernels are in use.
    pub fn is_deterministic(&self) -> bool {
        self.options.deterministic
    }

    /// The kernel table in use.
    pub fn kernels(&self) -> &'static Kernels {
        let isa = self.options.isa.unwrap_or_else(Isa::default_for_process);
        // `new` checked explicit sets and the default is always supported,
        // so the fallback is never taken.
        Kernels::get(isa, self.options.deterministic).unwrap_or(&kernels::scalar::KERNELS)
    }
}

/// Element-wise `f(a, b)` where `b` has `a`'s shape or is one row.
fn binary(
    op: &'static str,
    a: &CpuTensor,
    b: &CpuTensor,
    f: impl Fn(f32, f32) -> f32,
) -> Result<CpuTensor, CpuError> {
    let data = if b.shape == a.shape {
        a.data
            .iter()
            .zip(b.data.iter())
            .map(|(&x, &y)| f(x, y))
            .collect()
    } else if b.shape == [1, a.cols()] && a.cols() > 0 {
        a.data
            .chunks_exact(a.cols())
            .flat_map(|row| row.iter().zip(b.data.iter()).map(|(&x, &y)| f(x, y)))
            .collect()
    } else {
        return Err(shape_error(
            op,
            format!("{:?} and {:?} do not broadcast", a.shape, b.shape),
        ));
    };
    Ok(CpuTensor::new(data, a.shape))
}

impl Backend for CpuBackend {
    type Tensor = CpuTensor;
    type Weight = HostWeight;
    type KvCache = CpuKvCache;
    type ConvState = CpuConvState;
    type Error = CpuError;

    fn name(&self) -> &'static str {
        "cpu"
    }

    fn set_deterministic(&mut self, deterministic: bool) -> bool {
        self.options.deterministic = deterministic;
        true
    }

    fn supports_format(&self, _format: WeightFormat) -> bool {
        true
    }

    fn upload_weight(&self, weight: HostWeight) -> Result<HostWeight, CpuError> {
        Ok(weight)
    }

    fn weight_shape(&self, weight: &HostWeight) -> Shape {
        [weight.rows, weight.cols]
    }

    fn tensor(&self, data: &[f32], shape: Shape) -> Result<CpuTensor, CpuError> {
        if data.len() != shape[0] * shape[1] {
            return Err(shape_error(
                "tensor",
                format!("{} values for shape {shape:?}", data.len()),
            ));
        }
        Ok(CpuTensor::new(data.to_vec(), shape))
    }

    fn shape(&self, tensor: &CpuTensor) -> Shape {
        tensor.shape
    }

    fn read(&self, tensor: &CpuTensor) -> impl Future<Output = Result<Vec<f32>, CpuError>> {
        ready(Ok(tensor.data.to_vec()))
    }

    fn embedding(&self, table: &HostWeight, ids: &[u32]) -> Result<CpuTensor, CpuError> {
        let dim = table.cols;
        let mut out = vec![0f32; ids.len() * dim];
        for (&id, row) in ids.iter().zip(out.chunks_exact_mut(dim)) {
            if id as usize >= table.rows {
                return Err(shape_error(
                    "embedding",
                    format!("id {id} >= vocabulary size {}", table.rows),
                ));
            }
            table.dequantize_row(id as usize, row);
        }
        Ok(CpuTensor::new(out, [ids.len(), dim]))
    }

    fn matmul(&self, x: &CpuTensor, w: &HostWeight) -> Result<CpuTensor, CpuError> {
        if x.cols() != w.cols {
            return Err(shape_error(
                "matmul",
                format!(
                    "activations {:?} against weight [{}, {}]",
                    x.shape, w.rows, w.cols
                ),
            ));
        }
        let y = kernels::matmul(self.kernels(), &x.data, x.rows(), w);
        Ok(CpuTensor::new(y, [x.rows(), w.rows]))
    }

    fn add(&self, a: &CpuTensor, b: &CpuTensor) -> Result<CpuTensor, CpuError> {
        binary("add", a, b, |x, y| x + y)
    }

    fn mul(&self, a: &CpuTensor, b: &CpuTensor) -> Result<CpuTensor, CpuError> {
        binary("mul", a, b, |x, y| x * y)
    }

    fn rms_norm(
        &self,
        x: &CpuTensor,
        weight: &CpuTensor,
        eps: f32,
        unit_offset: bool,
    ) -> Result<CpuTensor, CpuError> {
        let d = weight.data.len();
        if d == 0 || !x.cols().is_multiple_of(d) {
            return Err(shape_error(
                "rms_norm",
                format!("{} columns in groups of {d}", x.cols()),
            ));
        }
        let w: Vec<f32> = if unit_offset {
            weight.data.iter().map(|v| 1.0 + v).collect()
        } else {
            weight.data.to_vec()
        };
        let mut out = x.data.to_vec();
        for group in out.chunks_exact_mut(d) {
            // f64 accumulation: as accurate as PyTorch's cascaded sums.
            let sum_sq = kernels::sum_squares(group);
            let inv = (1.0 / (sum_sq / d as f64 + f64::from(eps)).sqrt()) as f32;
            for (v, &wv) in group.iter_mut().zip(&w) {
                *v = wv * (*v * inv);
            }
        }
        Ok(CpuTensor::new(out, x.shape))
    }

    fn swiglu(&self, gate: &CpuTensor, up: &CpuTensor) -> Result<CpuTensor, CpuError> {
        if gate.shape != up.shape {
            return Err(shape_error(
                "swiglu",
                format!("{:?} and {:?}", gate.shape, up.shape),
            ));
        }
        let data = gate
            .data
            .iter()
            .zip(up.data.iter())
            .map(|(&g, &u)| kernels::silu(g) * u)
            .collect();
        Ok(CpuTensor::new(data, gate.shape))
    }

    fn softmax(&self, x: &CpuTensor) -> Result<CpuTensor, CpuError> {
        let mut out = x.data.to_vec();
        if x.cols() > 0 {
            out.chunks_exact_mut(x.cols())
                .for_each(kernels::softmax_in_place);
        }
        Ok(CpuTensor::new(out, x.shape))
    }

    fn rope(&self, x: &CpuTensor, positions: &[u32], rope: &Rope) -> Result<CpuTensor, CpuError> {
        let half = rope.rotary_dim / 2;
        if positions.len() != x.rows()
            || rope.head_dim == 0
            || !x.cols().is_multiple_of(rope.head_dim)
            || rope.rotary_dim > rope.head_dim
            || rope.inv_freq.len() != half
        {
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
        let mut out = x.data.to_vec();
        let mut cos = vec![0f32; half];
        let mut sin = vec![0f32; half];
        for (row, &pos) in out.chunks_exact_mut(x.cols()).zip(positions) {
            for i in 0..half {
                // The angle is rounded to f32 like `transformers` computes it.
                let angle = f64::from(pos as f32 * rope.inv_freq[i]);
                let (s, c) = libm::sincos(angle);
                cos[i] = c as f32 * rope.attention_scaling;
                sin[i] = s as f32 * rope.attention_scaling;
            }
            for head in row.chunks_exact_mut(rope.head_dim) {
                let (first, second) = head[..rope.rotary_dim].split_at_mut(half);
                for i in 0..half {
                    let (a, b) = (first[i], second[i]);
                    first[i] = a * cos[i] - b * sin[i];
                    second[i] = b * cos[i] + a * sin[i];
                }
            }
        }
        Ok(CpuTensor::new(out, x.shape))
    }

    fn kv_cache(
        &self,
        num_kv_heads: usize,
        head_dim: usize,
        capacity: usize,
    ) -> Result<CpuKvCache, CpuError> {
        let width = num_kv_heads * head_dim;
        if width == 0 {
            return Err(shape_error("kv_cache", "zero-sized heads"));
        }
        Ok(CpuKvCache {
            width,
            capacity,
            keys: Vec::new(),
            values: Vec::new(),
        })
    }

    fn kv_len(&self, cache: &CpuKvCache) -> usize {
        cache.len()
    }

    fn kv_copy(&self, cache: &CpuKvCache) -> Option<Result<CpuKvCache, CpuError>> {
        Some(Ok(cache.clone()))
    }

    fn conv_copy(&self, state: &CpuConvState) -> Option<Result<CpuConvState, CpuError>> {
        Some(Ok(state.clone()))
    }

    fn kv_truncate(&self, cache: &mut CpuKvCache, len: usize) {
        let keep = len.min(cache.len()) * cache.width;
        cache.keys.truncate(keep);
        cache.values.truncate(keep);
    }

    fn kv_append(
        &self,
        cache: &mut CpuKvCache,
        k: &CpuTensor,
        v: &CpuTensor,
    ) -> Result<(), CpuError> {
        if k.shape != v.shape || k.cols() != cache.width {
            return Err(shape_error(
                "kv_append",
                format!(
                    "keys {:?}, values {:?}, cache width {}",
                    k.shape, v.shape, cache.width
                ),
            ));
        }
        if cache.len() + k.rows() > cache.capacity {
            return Err(shape_error(
                "kv_append",
                format!(
                    "{} positions exceed the capacity of {}",
                    cache.len() + k.rows(),
                    cache.capacity
                ),
            ));
        }
        cache.keys.extend_from_slice(&k.data);
        cache.values.extend_from_slice(&v.data);
        Ok(())
    }

    fn attention(
        &self,
        q: &CpuTensor,
        cache: &CpuKvCache,
        p: &AttentionParams,
    ) -> Result<CpuTensor, CpuError> {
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
        if p.start_pos + m != cache.len() {
            return Err(shape_error(
                "attention",
                format!(
                    "{m} queries from position {} but the cache holds {}",
                    p.start_pos,
                    cache.len()
                ),
            ));
        }
        let group = h / kvh;
        let width = cache.width;
        let kern = self.kernels();
        // Heads are independent: each one is computed whole by one thread
        // into its own `[m, d]` block, then interleaved into `[m, h * d]`.
        let mut by_head = vec![0f32; h * m * d];
        let work_per_head = m * cache.len() * d * 2;
        parallel::for_each_chunk(&mut by_head, m * d, work_per_head, |first, chunk| {
            let mut scores = Vec::with_capacity(cache.len());
            for (head, block) in (first..).zip(chunk.chunks_exact_mut(m * d)) {
                let kv = head / group;
                for (i, orow) in block.chunks_exact_mut(d).enumerate() {
                    let pos = p.start_pos + i;
                    let lo = p.sliding_window.map_or(0, |w| (pos + 1).saturating_sub(w));
                    let qrow = &q.data[i * h * d + head * d..][..d];
                    scores.clear();
                    scores.extend((lo..=pos).map(|j| {
                        (kern.dot)(qrow, &cache.keys[j * width + kv * d..][..d]) * p.scale
                    }));
                    kernels::softmax_in_place(&mut scores);
                    for (j, &weight) in (lo..=pos).zip(&scores) {
                        (kern.axpy)(weight, &cache.values[j * width + kv * d..][..d], orow);
                    }
                }
            }
        });
        let mut out = vec![0f32; m * h * d];
        for (head, block) in by_head.chunks_exact(m * d).enumerate() {
            for (i, row) in block.chunks_exact(d).enumerate() {
                out[i * h * d + head * d..][..d].copy_from_slice(row);
            }
        }
        Ok(CpuTensor::new(out, [m, h * d]))
    }

    fn conv_state(&self, channels: usize, kernel: usize) -> Result<CpuConvState, CpuError> {
        if kernel == 0 {
            return Err(shape_error("conv_state", "kernel size 0"));
        }
        Ok(CpuConvState {
            channels,
            kernel,
            history: vec![0.0; (kernel - 1) * channels],
        })
    }

    fn conv_reset(&self, state: &mut CpuConvState) {
        state.history.fill(0.0);
    }

    fn causal_conv1d(
        &self,
        x: &CpuTensor,
        weight: &CpuTensor,
        bias: Option<&CpuTensor>,
        state: &mut CpuConvState,
    ) -> Result<CpuTensor, CpuError> {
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
        let past = k - 1;
        // Input at time t + j - (k - 1), reading the history for t + j < k - 1.
        let input = |t: usize, j: usize, ch: usize| {
            let idx = t + j;
            if idx < past {
                state.history[idx * c + ch]
            } else {
                x.data[(idx - past) * c + ch]
            }
        };
        let mut out = vec![0f32; m * c];
        for t in 0..m {
            for ch in 0..c {
                let taps = &weight.data[ch * k..][..k];
                let mut acc = bias.map_or(0.0, |b| b.data[ch]);
                for (j, &w) in taps.iter().enumerate() {
                    acc += w * input(t, j, ch);
                }
                out[t * c + ch] = acc;
            }
        }
        // New history: the last k - 1 rows of [history; x].
        let mut ext = std::mem::take(&mut state.history);
        ext.extend_from_slice(&x.data);
        state.history = ext[ext.len() - past * c..].to_vec();
        Ok(CpuTensor::new(out, [m, c]))
    }

    fn slice_cols(&self, x: &CpuTensor, start: usize, len: usize) -> Result<CpuTensor, CpuError> {
        if start + len > x.cols() {
            return Err(shape_error(
                "slice_cols",
                format!("{start}..{} of {:?}", start + len, x.shape),
            ));
        }
        let mut out = Vec::with_capacity(x.rows() * len);
        if x.cols() > 0 {
            for row in x.data.chunks_exact(x.cols()) {
                out.extend_from_slice(&row[start..start + len]);
            }
        }
        Ok(CpuTensor::new(out, [x.rows(), len]))
    }

    fn slice_rows(&self, x: &CpuTensor, start: usize, len: usize) -> Result<CpuTensor, CpuError> {
        if start + len > x.rows() {
            return Err(shape_error(
                "slice_rows",
                format!("{start}..{} of {:?}", start + len, x.shape),
            ));
        }
        let data = x.data[start * x.cols()..(start + len) * x.cols()].to_vec();
        Ok(CpuTensor::new(data, [len, x.cols()]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn passes_the_conformance_suite() {
        pollster::block_on(webslm_ops::conformance::run(&CpuBackend)).unwrap();
    }

    #[test]
    fn every_kernel_set_passes_the_conformance_suite() {
        for isa in Isa::available() {
            for deterministic in [false, true] {
                let backend = CpuBackend::new(CpuOptions {
                    isa: Some(isa),
                    deterministic,
                })
                .unwrap();
                assert_eq!(backend.isa(), isa);
                pollster::block_on(webslm_ops::conformance::run(&backend))
                    .unwrap_or_else(|e| panic!("{isa} deterministic={deterministic}: {e}"));
            }
        }
    }

    #[test]
    fn options_select_kernels() {
        let mut backend = CpuBackend;
        assert!(!backend.is_deterministic());
        assert_eq!(backend, CpuBackend::default());
        assert!(backend.set_deterministic(true));
        assert!(backend.is_deterministic());
        assert!(!backend.kernels().fused);
        if let Some(isa) = Isa::ALL.into_iter().find(|i| !i.is_supported()) {
            let options = CpuOptions {
                isa: Some(isa),
                deterministic: false,
            };
            assert!(CpuBackend::new(options).is_err());
        }
    }

    /// Attention with every kernel set: bit-identical to the scalar set when
    /// deterministic.
    #[test]
    fn deterministic_attention_matches_scalar() {
        use webslm_ops::conformance::random;
        let (h, kvh, d, len, m) = (4, 2, 64, 37, 3);
        let run = |isa: Isa| {
            let b = CpuBackend::new(CpuOptions {
                isa: Some(isa),
                deterministic: true,
            })
            .unwrap();
            let mut cache = b.kv_cache(kvh, d, 64).unwrap();
            let k = b
                .tensor(&random(len * kvh * d, 3, 1.0), [len, kvh * d])
                .unwrap();
            let v = b
                .tensor(&random(len * kvh * d, 4, 1.0), [len, kvh * d])
                .unwrap();
            b.kv_append(&mut cache, &k, &v).unwrap();
            let q = b.tensor(&random(m * h * d, 5, 1.0), [m, h * d]).unwrap();
            let params = AttentionParams {
                num_heads: h,
                num_kv_heads: kvh,
                head_dim: d,
                scale: 0.125,
                start_pos: len - m,
                sliding_window: None,
            };
            let out = b.attention(&q, &cache, &params).unwrap();
            out.data().iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        };
        let reference = run(Isa::Scalar);
        for isa in Isa::available() {
            assert_eq!(run(isa), reference, "{isa}");
        }
    }

    #[test]
    fn reports_name_and_formats() {
        assert_eq!(CpuBackend.name(), "cpu");
        assert!(
            WeightFormat::ALL
                .iter()
                .all(|&f| CpuBackend.supports_format(f))
        );
    }

    #[test]
    fn attention_checks_cache_length() {
        let b = CpuBackend;
        let mut cache = b.kv_cache(1, 2, 4).unwrap();
        let k = b.tensor(&[1.0, 0.0], [1, 2]).unwrap();
        b.kv_append(&mut cache, &k, &k).unwrap();
        let params = AttentionParams {
            num_heads: 1,
            num_kv_heads: 1,
            head_dim: 2,
            scale: 1.0,
            start_pos: 3,
            sliding_window: None,
        };
        assert!(b.attention(&k, &cache, &params).is_err());
        // Capacity is enforced.
        let four = b.tensor(&[0.0; 8], [4, 2]).unwrap();
        assert!(b.kv_append(&mut cache, &four, &four).is_err());
    }

    #[test]
    fn simd128_matches_target() {
        assert_eq!(
            simd128_enabled(),
            cfg!(all(target_arch = "wasm32", target_feature = "simd128"))
        );
        assert!(!relaxed_simd_enabled() || simd128_enabled());
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn attention_is_bit_identical_for_any_thread_count() {
        use webslm_ops::conformance::random;
        let b = CpuBackend;
        let (h, kvh, d, len) = (12, 4, 64, 300);
        let mut cache = b.kv_cache(kvh, d, 512).unwrap();
        let k = b
            .tensor(&random(len * kvh * d, 3, 1.0), [len, kvh * d])
            .unwrap();
        let v = b
            .tensor(&random(len * kvh * d, 4, 1.0), [len, kvh * d])
            .unwrap();
        b.kv_append(&mut cache, &k, &v).unwrap();
        for (m, window) in [(1, None), (5, None), (5, Some(64))] {
            let q = b.tensor(&random(m * h * d, 5, 1.0), [m, h * d]).unwrap();
            let params = AttentionParams {
                num_heads: h,
                num_kv_heads: kvh,
                head_dim: d,
                scale: 0.125,
                start_pos: len - m,
                sliding_window: window,
            };
            let run = |threads: usize| {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap();
                let out = pool.install(|| b.attention(&q, &cache, &params).unwrap());
                out.data().iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            };
            let single = run(1);
            for threads in [2, 3, 4, 8] {
                assert_eq!(run(threads), single, "m = {m}, {threads} threads");
            }
        }
    }
}
