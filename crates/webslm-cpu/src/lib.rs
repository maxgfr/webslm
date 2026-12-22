//! CPU backend.
//!
//! f32 activations; weights stay in their load format (F32, F16, BF16, Q8_0
//! or one of the 4-bit formats Q4_0, Q4_1, Q4_K and Q4_0_16), except that
//! Q8_0, Q4_0 and Q4_0_16 weights are repacked at upload into panels of
//! interleaved rows when the kernel set has kernels for them, and F32
//! weights into the lane layout of the f32 GEMM ([`CpuWeight`],
//! [`kernels::packed`], [`kernels::gemm`]; same results, faster matmuls),
//! both in place: a weight is never held twice. Hot ops run
//! through a kernel table chosen once per instruction
//! set ([`Isa`]): portable scalar code, NEON (with `dotprod` and `i8mm`),
//! AVX2 (with AVX-VNNI or AVX-512 VNNI), or WebAssembly SIMD128 and relaxed
//! SIMD. Quantized weights are multiplied against activations quantized once
//! per matmul (14 bits for Q8_0, 8 bits for the 4-bit formats), with exact
//! integer dot products; with [`CpuOptions::activations`] set to
//! [`Activations::F32`], against the f32 activations instead (the weights
//! dequantized in f32, then the f32 kernels).
//!
//! On native targets, matmul rows and attention heads are split across a
//! thread pool ([`parallel`]); results are bit-identical for any thread
//! count.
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
//! combination everywhere) not at all, except with f32 activations, which
//! run the f32 kernels. See [`kernels`] for the evaluation order.

use std::future::{Future, ready};
use std::mem::MaybeUninit;
use std::sync::Arc;

use webslm_core::size::product;
use webslm_core::{HostWeight, WeightFormat};
pub use webslm_ops::Activations;
use webslm_ops::{
    AttentionParams, Backend, Conv2dParams, DeltaNetParams, EncoderAttentionParams, Gelu, KV_GROUP,
    KvCacheOptions, KvDtype, KvInt4Snapshot, KvInt8Snapshot, KvSnapshot, LinearAttentionParams,
    Rope, SequenceAttentionParams, Shape, Unary, reference,
};

pub mod isa;
pub mod kernels;
pub mod parallel;
mod train;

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

/// Keys and values of every cached position, one `[len, head_dim]` buffer
/// per kv head (so attention reads a head's keys contiguously), or of the
/// last `slots` positions in a ring buffer (position `p` in row `p %
/// slots`, see [`Backend::kv_cache_ring`]). An int8 cache
/// ([`KvDtype::Int8`]) keeps its quantized positions in [`CpuInt8Kv`], an
/// int4 cache ([`KvDtype::Int4`]) in [`CpuInt4Kv`], and the f32 residual
/// in these buffers (position `p` in row `p - quantized`).
#[derive(Debug, Clone)]
pub struct CpuKvCache {
    width: usize,
    head_dim: usize,
    capacity: usize,
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
    /// Ring size, 0 for a cache that keeps every position.
    slots: usize,
    /// Positions appended to a ring (unused otherwise).
    ring_len: usize,
    /// The quantized positions of an int8 cache.
    int8: Option<Box<CpuInt8Kv>>,
    /// The quantized positions of an int4 cache.
    int4: Option<Box<CpuInt4Kv>>,
}

/// The quantized positions of an int8 KV cache (KIVI layout, see
/// [`KvDtype::Int8`]), per kv head: 8-bit codes `[quantized, head_dim]` of
/// keys and values, a `(min, step)` pair per channel and group of
/// [`KV_GROUP`] positions for the keys, per position for the values.
#[derive(Debug, Clone)]
struct CpuInt8Kv {
    /// f32 positions kept behind the quantized ones (a multiple of
    /// [`KV_GROUP`]).
    residual: usize,
    /// Positions quantized (a multiple of [`KV_GROUP`]).
    len: usize,
    key_codes: Vec<Vec<u8>>,
    key_scales: Vec<Vec<f32>>,
    value_codes: Vec<Vec<u8>>,
    value_scales: Vec<Vec<f32>>,
}

impl CpuInt8Kv {
    /// Key `pos` (quantized) of head `kv`, dequantized into `out`.
    fn key(&self, kv: usize, pos: usize, out: &mut [f32]) {
        let d = out.len();
        let codes = &self.key_codes[kv][pos * d..][..d];
        let scales = &self.key_scales[kv][pos / KV_GROUP * 2 * d..][..2 * d];
        let (pairs, _) = scales.as_chunks::<2>();
        for ((o, &q), &[min, step]) in out.iter_mut().zip(codes).zip(pairs) {
            *o = min + f32::from(q) * step;
        }
    }

    /// Value `pos` (quantized) of head `kv`, dequantized into `out`.
    fn value(&self, kv: usize, pos: usize, out: &mut [f32]) {
        let d = out.len();
        let codes = &self.value_codes[kv][pos * d..][..d];
        let (min, step) = (
            self.value_scales[kv][2 * pos],
            self.value_scales[kv][2 * pos + 1],
        );
        for (o, &q) in out.iter_mut().zip(codes) {
            *o = min + f32::from(q) * step;
        }
    }

    /// Quantizes one group of positions of head `kv` (`keys` and `values`
    /// `[KV_GROUP, d]`) and appends it.
    fn push_group(&mut self, kv: usize, keys: &[f32], values: &[f32], d: usize) {
        let first = self.key_codes[kv].len();
        self.key_codes[kv].resize(first + KV_GROUP * d, 0);
        let codes = &mut self.key_codes[kv][first..];
        for c in 0..d {
            let column = (0..KV_GROUP).map(|r| keys[r * d + c]);
            let (min, range) = reference::u8_range(column);
            for r in 0..KV_GROUP {
                codes[r * d + c] = reference::u8_code(keys[r * d + c], min, range);
            }
            self.key_scales[kv].extend([min, range / 255.0]);
        }
        for row in values.chunks_exact(d) {
            let (min, range) = reference::u8_range(row.iter().copied());
            self.value_codes[kv].extend(row.iter().map(|&x| reference::u8_code(x, min, range)));
            self.value_scales[kv].extend([min, range / 255.0]);
        }
    }

    /// Forgets the quantized positions from `len` on (a multiple of
    /// [`KV_GROUP`]).
    fn truncate(&mut self, len: usize, d: usize) {
        self.len = len;
        for kv in 0..self.key_codes.len() {
            self.key_codes[kv].truncate(len * d);
            self.value_codes[kv].truncate(len * d);
            self.key_scales[kv].truncate(len / KV_GROUP * 2 * d);
            self.value_scales[kv].truncate(2 * len);
        }
    }

    fn bytes(&self) -> usize {
        let codes = self.key_codes.iter().chain(&self.value_codes);
        let scales = self.key_scales.iter().chain(&self.value_scales);
        codes.map(Vec::len).sum::<usize>() + 4 * scales.map(Vec::len).sum::<usize>()
    }
}

/// The quantized positions of an int4 KV cache ([`KvDtype::Int4`], the
/// layout of [`KvInt4Snapshot`]), per kv head: keys per channel, values
/// rotated.
#[derive(Debug, Clone)]
struct CpuInt4Kv {
    /// f32 positions kept behind the quantized ones (a multiple of
    /// [`KV_GROUP`]).
    residual: usize,
    /// Positions quantized (a multiple of [`KV_GROUP`]).
    len: usize,
    key_codes: Vec<Vec<u8>>,
    key_scales: Vec<Vec<u16>>,
    value_codes: Vec<Vec<u8>>,
    value_scales: Vec<Vec<u16>>,
}

impl CpuInt4Kv {
    fn new(residual: usize, kv_heads: usize) -> Self {
        Self {
            residual,
            len: 0,
            key_codes: vec![Vec::new(); kv_heads],
            key_scales: vec![Vec::new(); kv_heads],
            value_codes: vec![Vec::new(); kv_heads],
            value_scales: vec![Vec::new(); kv_heads],
        }
    }

    /// Keys of head `kv` at positions `from..from + n` of one group into
    /// `out` (`[n, d]`): the arithmetic of [`reference::u4_key`], each f16
    /// decoded once.
    fn keys(&self, kv: usize, from: usize, d: usize, out: &mut [f32]) {
        let scales = &self.key_scales[kv][from / KV_GROUP * 2 * d..][..2 * d];
        let codes = &self.key_codes[kv][from * d / 2..];
        let (mut min, mut step) = ([0f32; 64], [0f32; 64]);
        for at in (0..d).step_by(64) {
            let n = 64.min(d - at);
            for (i, &[m, s]) in scales[2 * at..2 * (at + n)]
                .as_chunks::<2>()
                .0
                .iter()
                .enumerate()
            {
                (min[i], step[i]) = (reference::f16_value(m), reference::f16_value(s));
            }
            for (row, codes) in out.chunks_exact_mut(d).zip(codes.chunks_exact(d / 2)) {
                let pairs = row[at..at + n].as_chunks_mut::<2>().0;
                for (i, (o, &b)) in pairs.iter_mut().zip(&codes[at / 2..]).enumerate() {
                    o[0] = min[2 * i] + f32::from(b & 0xf) * step[2 * i];
                    o[1] = min[2 * i + 1] + f32::from(b >> 4) * step[2 * i + 1];
                }
            }
        }
    }

    /// Values of head `kv` at positions `from..from + n`, still rotated,
    /// into `out` (`[n, d]`): the arithmetic of
    /// [`reference::u4_rotated_value`], each f16 decoded once.
    fn rotated_values(&self, kv: usize, from: usize, d: usize, out: &mut [f32]) {
        let g = webslm_ops::kv_int4_channel_group(d);
        let (codes, scales) = (&self.value_codes[kv], &self.value_scales[kv]);
        for (i, row) in out.chunks_exact_mut(d).enumerate() {
            let pos = from + i;
            let codes = &codes[pos * d / 2..][..d / 2];
            let scales = &scales[pos * 2 * (d / g)..][..2 * (d / g)];
            for ((&[min, step], bytes), out) in scales
                .as_chunks::<2>()
                .0
                .iter()
                .zip(codes.chunks_exact(g / 2))
                .zip(row.chunks_exact_mut(g))
            {
                let (min, step) = (reference::f16_value(min), reference::f16_value(step));
                for (&b, o) in bytes.iter().zip(out.as_chunks_mut::<2>().0) {
                    o[0] = min + f32::from(b & 0xf) * step;
                    o[1] = min + f32::from(b >> 4) * step;
                }
            }
        }
    }

    /// Quantizes one group of positions of head `kv` (`keys` and `values`
    /// `[KV_GROUP, d]`) and appends it.
    fn push_group(&mut self, kv: usize, keys: &[f32], values: &[f32], d: usize) {
        let q = reference::u4_quantize_group(keys, values, d);
        self.key_codes[kv].extend(q.key_codes);
        self.key_scales[kv].extend(q.key_scales);
        self.value_codes[kv].extend(q.value_codes);
        self.value_scales[kv].extend(q.value_scales);
    }

    /// Forgets the quantized positions from `len` on (a multiple of
    /// [`KV_GROUP`]).
    fn truncate(&mut self, len: usize, d: usize) {
        self.len = len;
        let value_scales = 2 * len * d / webslm_ops::kv_int4_channel_group(d);
        for kv in 0..self.key_codes.len() {
            self.key_codes[kv].truncate(len * d / 2);
            self.value_codes[kv].truncate(len * d / 2);
            self.key_scales[kv].truncate(len / KV_GROUP * 2 * d);
            self.value_scales[kv].truncate(value_scales);
        }
    }

    fn bytes(&self) -> usize {
        let codes = self.key_codes.iter().chain(&self.value_codes);
        let halves = self.key_scales.iter().chain(&self.value_scales);
        codes.map(Vec::len).sum::<usize>() + 2 * halves.map(Vec::len).sum::<usize>()
    }
}

impl CpuKvCache {
    fn len(&self) -> usize {
        if self.slots > 0 {
            self.ring_len
        } else {
            self.quantized() + self.keys[0].len() / self.head_dim
        }
    }

    /// Positions held quantized (the first ones), 0 for f32 caches.
    fn quantized(&self) -> usize {
        match (&self.int8, &self.int4) {
            (Some(q), _) => q.len,
            (_, Some(q)) => q.len,
            _ => 0,
        }
    }

    /// The rows holding positions `lo..=hi`, as at most two runs of
    /// consecutive rows `(first row, count)` (a ring wraps once). For an
    /// int8 cache, only positions from [`CpuKvCache::quantized`] on.
    fn runs(&self, lo: usize, hi: usize) -> [(usize, usize); 2] {
        let count = hi + 1 - lo;
        if self.slots == 0 {
            return [(lo - self.quantized(), count), (0, 0)];
        }
        let first = lo % self.slots;
        let head = count.min(self.slots - first);
        [(first, head), (0, count - head)]
    }

    /// The row holding position `pos`.
    fn row(&self, pos: usize) -> usize {
        if self.slots > 0 {
            pos % self.slots
        } else {
            pos
        }
    }

    /// The oldest position still held.
    fn first_held(&self) -> usize {
        if self.slots > 0 {
            self.ring_len.saturating_sub(self.slots)
        } else {
            0
        }
    }

    /// Key (`values == false`) or value of head `kv` at position `pos`
    /// (not in a ring), as attention sees it.
    fn read(&self, kv: usize, pos: usize, values: bool, out: &mut [f32]) {
        let d = self.head_dim;
        if let Some(q) = &self.int4
            && pos < q.len
        {
            if values {
                q.rotated_values(kv, pos, d, out);
                reference::kv_unrotate(out);
            } else {
                q.keys(kv, pos, d, out);
            }
            return;
        }
        match &self.int8 {
            Some(q) if pos < q.len => {
                if values {
                    q.value(kv, pos, out);
                } else {
                    q.key(kv, pos, out);
                }
            }
            _ => {
                let buffer = if values { &self.values } else { &self.keys };
                out.copy_from_slice(&buffer[kv][(pos - self.quantized()) * d..][..d]);
            }
        }
    }

    /// A host copy in the backend-independent layout (see [`KvSnapshot`]).
    fn export(&self) -> KvSnapshot {
        let (d, w, len) = (self.head_dim, self.width, self.len());
        let first = if self.slots > 0 {
            len - len.min(self.slots)
        } else {
            self.quantized()
        };
        let rows = len - first;
        let mut keys = vec![0f32; rows * w];
        let mut values = vec![0f32; rows * w];
        for i in 0..rows {
            let row = if self.slots > 0 {
                (first + i) % self.slots
            } else {
                i
            };
            for kv in 0..self.keys.len() {
                keys[i * w + kv * d..][..d].copy_from_slice(&self.keys[kv][row * d..][..d]);
                values[i * w + kv * d..][..d].copy_from_slice(&self.values[kv][row * d..][..d]);
            }
        }
        let (options, int8) = match &self.int8 {
            Some(q) => (
                KvCacheOptions {
                    dtype: KvDtype::Int8,
                    residual: q.residual,
                },
                Some(KvInt8Snapshot {
                    key_codes: q.key_codes.clone(),
                    key_scales: q.key_scales.clone(),
                    value_codes: q.value_codes.clone(),
                    value_scales: q.value_scales.clone(),
                }),
            ),
            None => (KvCacheOptions::default(), None),
        };
        let (options, int4) = match &self.int4 {
            Some(q) => (
                KvCacheOptions {
                    dtype: KvDtype::Int4,
                    residual: q.residual,
                },
                Some(Box::new(KvInt4Snapshot {
                    key_codes: q.key_codes.clone(),
                    key_scales: q.key_scales.clone(),
                    value_codes: q.value_codes.clone(),
                    value_scales: q.value_scales.clone(),
                })),
            ),
            None => (options, None),
        };
        KvSnapshot {
            num_kv_heads: self.keys.len(),
            head_dim: d,
            len,
            slots: self.slots,
            options,
            first,
            keys,
            values,
            int8,
            int4,
        }
    }

    /// Loads a [`KvSnapshot`] into this empty cache.
    fn import(&mut self, s: &KvSnapshot) -> Result<(), CpuError> {
        s.validate().map_err(|e| shape_error("kv_import", e))?;
        let (d, w) = (self.head_dim, self.width);
        let same_storage = match (&self.int8, &s.int8, &self.int4, &s.int4) {
            (None, None, None, None) => true,
            (Some(q), Some(_), None, None) => q.residual == s.options.residual_positions(),
            (None, None, Some(q), Some(_)) => q.residual == s.options.residual_positions(),
            _ => false,
        };
        if s.num_kv_heads != self.keys.len()
            || s.head_dim != d
            || s.slots != self.slots
            || !same_storage
            || s.len > self.capacity
            || self.len() != 0
        {
            return Err(shape_error(
                "kv_import",
                format!(
                    "a snapshot of {} positions ({} heads of {}, {} slots, {}) into an empty cache of {} ({} heads of {d}, {} slots, {}), holding {}",
                    s.len,
                    s.num_kv_heads,
                    s.head_dim,
                    s.slots,
                    s.options.dtype,
                    self.capacity,
                    self.keys.len(),
                    self.slots,
                    self.dtype(),
                    self.len()
                ),
            ));
        }
        let rows = s.len - s.first;
        for kv in 0..self.keys.len() {
            if self.slots == 0 {
                self.keys[kv] = vec![0f32; rows * d];
                self.values[kv] = vec![0f32; rows * d];
            }
            for i in 0..rows {
                let row = if self.slots > 0 {
                    (s.first + i) % self.slots
                } else {
                    i
                };
                self.keys[kv][row * d..][..d].copy_from_slice(&s.keys[i * w + kv * d..][..d]);
                self.values[kv][row * d..][..d].copy_from_slice(&s.values[i * w + kv * d..][..d]);
            }
        }
        if self.slots > 0 {
            self.ring_len = s.len;
        }
        if let (Some(q), Some(src)) = (self.int8.as_mut(), &s.int8) {
            q.len = s.first;
            q.key_codes.clone_from(&src.key_codes);
            q.key_scales.clone_from(&src.key_scales);
            q.value_codes.clone_from(&src.value_codes);
            q.value_scales.clone_from(&src.value_scales);
        }
        if let (Some(q), Some(src)) = (self.int4.as_mut(), &s.int4) {
            q.len = s.first;
            q.key_codes.clone_from(&src.key_codes);
            q.key_scales.clone_from(&src.key_scales);
            q.value_codes.clone_from(&src.value_codes);
            q.value_scales.clone_from(&src.value_scales);
        }
        Ok(())
    }

    fn dtype(&self) -> KvDtype {
        match (&self.int8, &self.int4) {
            (Some(_), _) => KvDtype::Int8,
            (_, Some(_)) => KvDtype::Int4,
            _ => KvDtype::F32,
        }
    }

    /// Quantizes the oldest residual groups of an int8 or int4 cache while
    /// more than `residual` f32 positions follow them.
    fn quantize_residual(&mut self) {
        let d = self.head_dim;
        if let Some(q) = self.int4.as_mut() {
            let group = KV_GROUP * d;
            while self.keys[0].len() >= (q.residual + KV_GROUP) * d {
                for (kv, (keys, values)) in self.keys.iter_mut().zip(&mut self.values).enumerate() {
                    q.push_group(kv, &keys[..group], &values[..group], d);
                    keys.drain(..group);
                    values.drain(..group);
                }
                q.len += KV_GROUP;
            }
            return;
        }
        let Some(q) = self.int8.as_mut() else {
            return;
        };
        let group = KV_GROUP * d;
        while self.keys[0].len() >= (q.residual + KV_GROUP) * d {
            for (kv, (keys, values)) in self.keys.iter_mut().zip(&mut self.values).enumerate() {
                q.push_group(kv, &keys[..group], &values[..group], d);
                keys.drain(..group);
                values.drain(..group);
            }
            q.len += KV_GROUP;
        }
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
    /// Precision of the activations multiplied against block-quantized
    /// weights: quantized (the default, exact integer dot products) or f32
    /// (the weights dequantized, then the f32 kernels; slower, but on
    /// weights holding exact `Q8_0` values `Q8_0` gives what f32 weights
    /// give).
    pub activations: Activations,
}

/// A weight of the CPU backend: as loaded, or repacked for the kernel set
/// of the backend that uploaded it (any kernel set multiplies either).
#[derive(Debug, Clone, PartialEq)]
pub enum CpuWeight {
    /// The load layout.
    Plain(HostWeight),
    /// Panels of interleaved rows (`Q4_0`, `Q4_0_16` and `Q8_0`).
    Packed(kernels::PackedWeight),
    /// F32 rows in the lane layout of the f32 GEMM.
    Lanes(kernels::LaneWeight),
}

impl CpuWeight {
    /// Output dimension.
    pub fn rows(&self) -> usize {
        match self {
            Self::Plain(w) => w.rows,
            Self::Packed(w) => w.rows,
            Self::Lanes(w) => w.rows,
        }
    }

    /// Input dimension.
    pub fn cols(&self) -> usize {
        match self {
            Self::Plain(w) => w.cols,
            Self::Packed(w) => w.cols,
            Self::Lanes(w) => w.cols,
        }
    }

    /// The storage format.
    pub fn format(&self) -> WeightFormat {
        match self {
            Self::Plain(w) => w.format(),
            Self::Packed(w) => w.format(),
            Self::Lanes(_) => WeightFormat::F32,
        }
    }

    /// Writes row `row` as f32 into `out`.
    ///
    /// # Panics
    ///
    /// If the row is out of range or `out.len() != cols`.
    pub fn dequantize_row(&self, row: usize, out: &mut [f32]) {
        match self {
            Self::Plain(w) => w.dequantize_row(row, out),
            Self::Packed(w) => w.dequantize_row(row, out),
            Self::Lanes(w) => w.dequantize_row(row, out),
        }
    }

    /// The weight in its load layout.
    pub fn to_host(&self) -> HostWeight {
        match self {
            Self::Plain(w) => w.clone(),
            Self::Packed(w) => w.unpack(),
            Self::Lanes(w) => w.unpack(),
        }
    }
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
        activations: Activations::Quantized,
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

    /// The precision of the activations against block-quantized weights.
    pub fn activations(&self) -> Activations {
        self.options.activations
    }

    /// The kernel table in use.
    pub fn kernels(&self) -> &'static Kernels {
        let isa = self.options.isa.unwrap_or_else(Isa::default_for_process);
        // `new` checked explicit sets and the default is always supported,
        // so the fallback is never taken.
        Kernels::get(isa, self.options.deterministic).unwrap_or(&kernels::scalar::KERNELS)
    }
}

/// Values of the input patches a convolution gathers at once (16 MiB of
/// f32): large images are convolved a band of output pixels at a time.
const CONV_PATCH_VALUES: usize = 4 << 20;

impl CpuBackend {
    /// `x · Wᵀ` for `m` rows of `x` given as a slice.
    fn matmul_rows(&self, x: &[f32], m: usize, w: &CpuWeight) -> Vec<f32> {
        let (kernels, activations) = (self.kernels(), self.options.activations);
        match w {
            CpuWeight::Plain(w) => kernels::matmul_with(kernels, activations, x, m, w),
            CpuWeight::Packed(w) => kernels::matmul_packed(kernels, activations, x, m, w),
            CpuWeight::Lanes(w) => kernels::matmul_lanes(kernels, x, m, w),
        }
    }
}

/// Calls `f(first_row, rows)` on chunks of the rows of `out` (`cols`
/// values each, `cost` operations per value), on several threads when the
/// op is large enough. Row-wise ops give the same results either way.
fn par_rows(
    out: &mut [f32],
    cols: usize,
    cost: usize,
    f: impl Fn(usize, &mut [f32]) + Sync + Send,
) {
    if cols > 0 {
        parallel::for_each_chunk(out, cols, cols * cost, f);
    }
}

/// A new tensor's values from `x`'s, row by row: `f(first_row, rows,
/// out)` must write every value of `out`, the outputs of `rows` (`cols`
/// values each, `cost` operations per value). The values are written once,
/// not copied then rewritten in place.
fn map_rows(
    x: &[f32],
    cols: usize,
    cost: usize,
    f: impl Fn(usize, &[f32], &mut [MaybeUninit<f32>]) + Sync + Send,
) -> Vec<f32> {
    let mut out = Vec::with_capacity(x.len());
    if cols > 0 {
        parallel::for_each_chunk(
            &mut out.spare_capacity_mut()[..x.len()],
            cols,
            cols * cost,
            |first, rows| f(first, &x[first * cols..][..rows.len()], rows),
        );
        // SAFETY: the chunks cover the `x.len()` values and `f` wrote each.
        unsafe { out.set_len(x.len()) };
    }
    out
}

/// Element-wise `f(a, b)` where `b` has `a`'s shape or is one row.
fn binary(
    op: &'static str,
    a: &CpuTensor,
    b: &CpuTensor,
    f: impl Fn(f32, f32) -> f32 + Sync + Send,
) -> Result<CpuTensor, CpuError> {
    let cols = a.cols();
    let same = b.shape == a.shape;
    if !same && !(b.shape == [1, cols] && cols > 0) {
        return Err(shape_error(
            op,
            format!("{:?} and {:?} do not broadcast", a.shape, b.shape),
        ));
    }
    let data = map_rows(&a.data, cols, 1, |first, rows, out| {
        let rows = rows.chunks_exact(cols).zip(out.chunks_exact_mut(cols));
        for (r, (row, out)) in rows.enumerate() {
            let other = if same {
                &b.data[(first + r) * cols..][..cols]
            } else {
                &b.data[..cols]
            };
            for ((o, &x), &y) in out.iter_mut().zip(row).zip(other) {
                o.write(f(x, y));
            }
        }
    });
    Ok(CpuTensor::new(data, a.shape))
}

impl Backend for CpuBackend {
    type Tensor = CpuTensor;
    type Weight = CpuWeight;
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

    fn set_activations(&mut self, activations: Activations) -> bool {
        self.options.activations = activations;
        true
    }

    fn supports_format(&self, _format: WeightFormat) -> bool {
        true
    }

    fn upload_weight(&self, weight: HostWeight) -> Result<CpuWeight, CpuError> {
        // Both rearrangements reuse the weight's own buffer.
        let weight = match kernels::LaneWeight::from_host(weight) {
            Ok(lanes) => return Ok(CpuWeight::Lanes(lanes)),
            Err(weight) => weight,
        };
        Ok(match self.kernels().packing {
            Some(packing) => match kernels::PackedWeight::pack_owned(weight, packing) {
                Ok(packed) => CpuWeight::Packed(packed),
                Err(weight) => CpuWeight::Plain(weight),
            },
            None => CpuWeight::Plain(weight),
        })
    }

    fn weight_shape(&self, weight: &CpuWeight) -> Shape {
        [weight.rows(), weight.cols()]
    }

    fn tensor(&self, data: &[f32], shape: Shape) -> Result<CpuTensor, CpuError> {
        if data.len() as u64 != product(&shape) {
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

    fn embedding(&self, table: &CpuWeight, ids: &[u32]) -> Result<CpuTensor, CpuError> {
        let dim = table.cols();
        let mut out = vec![0f32; ids.len() * dim];
        for (&id, row) in ids.iter().zip(out.chunks_exact_mut(dim.max(1))) {
            if id as usize >= table.rows() {
                return Err(shape_error(
                    "embedding",
                    format!("id {id} >= vocabulary size {}", table.rows()),
                ));
            }
            table.dequantize_row(id as usize, row);
        }
        Ok(CpuTensor::new(out, [ids.len(), dim]))
    }

    fn matmul(&self, x: &CpuTensor, w: &CpuWeight) -> Result<CpuTensor, CpuError> {
        if x.cols() != w.cols() {
            return Err(shape_error(
                "matmul",
                format!(
                    "activations {:?} against weight [{}, {}]",
                    x.shape,
                    w.rows(),
                    w.cols()
                ),
            ));
        }
        let y = self.matmul_rows(&x.data, x.rows(), w);
        Ok(CpuTensor::new(y, [x.rows(), w.rows()]))
    }

    fn matmul_add(
        &self,
        x: &CpuTensor,
        w: &CpuWeight,
        residual: &CpuTensor,
    ) -> Result<CpuTensor, CpuError> {
        let y = self.matmul(x, w)?;
        if residual.shape != y.shape {
            return self.add(residual, &y);
        }
        // `residual + y` in the product's own buffer: the bits of `add`
        // without a copy (operands in `add`'s order, which picks the NaN
        // that propagates).
        let mut data = Arc::try_unwrap(y.data).unwrap_or_else(|data| data.to_vec());
        par_rows(&mut data, y.shape[1], 1, |first, rows| {
            let start = first * y.shape[1];
            for (v, &r) in rows.iter_mut().zip(&residual.data[start..]) {
                #[allow(clippy::assign_op_pattern)]
                {
                    *v = r + *v;
                }
            }
        });
        Ok(CpuTensor::new(data, y.shape))
    }

    fn add(&self, a: &CpuTensor, b: &CpuTensor) -> Result<CpuTensor, CpuError> {
        binary("add", a, b, |x, y| x + y)
    }

    fn mul(&self, a: &CpuTensor, b: &CpuTensor) -> Result<CpuTensor, CpuError> {
        binary("mul", a, b, |x, y| x * y)
    }

    fn sigmoid_mul(&self, x: &CpuTensor, gate: &CpuTensor) -> Result<CpuTensor, CpuError> {
        let groups = gate.cols();
        if gate.rows() != x.rows() || groups == 0 || !x.cols().is_multiple_of(groups) {
            return Err(shape_error(
                "sigmoid_mul",
                format!("{:?} gated by {:?}", x.shape, gate.shape),
            ));
        }
        let mut out = x.data.to_vec();
        let cols = x.cols();
        if cols > 0 {
            let group = cols / groups;
            par_rows(&mut out, cols, 1, |first, rows| {
                for (row, gates) in rows
                    .chunks_exact_mut(cols)
                    .zip(gate.data[first * groups..].chunks_exact(groups))
                {
                    for (values, &g) in row.chunks_exact_mut(group).zip(gates) {
                        let s = 1.0 / (1.0 + kernels::exp(-g));
                        values.iter_mut().for_each(|v| *v *= s);
                    }
                }
            });
        }
        Ok(CpuTensor::new(out, x.shape))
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
        par_rows(&mut out, x.cols(), 4, |_, rows| {
            for group in rows.chunks_exact_mut(d) {
                // f64 accumulation: as accurate as PyTorch's cascaded sums.
                let sum_sq = kernels::sum_squares(group);
                let inv = (1.0 / (sum_sq / d as f64 + f64::from(eps)).sqrt()) as f32;
                for (v, &wv) in group.iter_mut().zip(&w) {
                    *v = wv * (*v * inv);
                }
            }
        });
        Ok(CpuTensor::new(out, x.shape))
    }

    fn swiglu(&self, gate: &CpuTensor, up: &CpuTensor) -> Result<CpuTensor, CpuError> {
        if gate.shape != up.shape {
            return Err(shape_error(
                "swiglu",
                format!("{:?} and {:?}", gate.shape, up.shape),
            ));
        }
        let mut data = gate.data.to_vec();
        let cols = gate.cols();
        par_rows(&mut data, cols, 16, |first, rows| {
            for (g, &u) in rows.iter_mut().zip(&up.data[first * cols..]) {
                *g = kernels::silu(*g) * u;
            }
        });
        Ok(CpuTensor::new(data, gate.shape))
    }

    fn softmax(&self, x: &CpuTensor) -> Result<CpuTensor, CpuError> {
        let mut out = x.data.to_vec();
        let cols = x.cols();
        par_rows(&mut out, cols, 16, |_, rows| {
            rows.chunks_exact_mut(cols)
                .for_each(kernels::softmax_in_place);
        });
        Ok(CpuTensor::new(out, x.shape))
    }

    fn rope(&self, x: &CpuTensor, positions: &[u32], rope: &Rope) -> Result<CpuTensor, CpuError> {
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
        let (rows, cols) = (x.rows(), x.cols());
        if half == 0 {
            return Ok(CpuTensor::new(x.data.to_vec(), x.shape));
        }
        let table = rope_table(rope, positions, rows);
        let out = map_rows(&x.data, cols, 4, |first, rows, out| {
            let rows = rows.chunks_exact(cols).zip(out.chunks_exact_mut(cols));
            for (r, (row, out)) in (first..).zip(rows) {
                let (cos, sin) = table[r * 2 * half..(r + 1) * 2 * half].split_at(half);
                let heads = row.chunks_exact(rope.head_dim);
                for (head, out) in heads.zip(out.chunks_exact_mut(rope.head_dim)) {
                    let (rotated, rest) = head.split_at(rope.rotary_dim);
                    let (first, second) = rotated.split_at(half);
                    let (out_first, out) = out.split_at_mut(half);
                    let (out_second, out_rest) = out.split_at_mut(half);
                    for i in 0..half {
                        let (a, b) = (first[i], second[i]);
                        out_first[i].write(a * cos[i] - b * sin[i]);
                        out_second[i].write(b * cos[i] + a * sin[i]);
                    }
                    for (o, &v) in out_rest.iter_mut().zip(rest) {
                        o.write(v);
                    }
                }
            }
        });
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
            head_dim,
            capacity,
            keys: vec![Vec::new(); num_kv_heads],
            values: vec![Vec::new(); num_kv_heads],
            slots: 0,
            ring_len: 0,
            int8: None,
            int4: None,
        })
    }

    fn supports_kv_dtype(&self, _dtype: KvDtype) -> bool {
        true
    }

    fn kv_cache_with(
        &self,
        num_kv_heads: usize,
        head_dim: usize,
        capacity: usize,
        options: &KvCacheOptions,
    ) -> Result<CpuKvCache, CpuError> {
        let mut cache = self.kv_cache(num_kv_heads, head_dim, capacity)?;
        if options.dtype == KvDtype::Int8 {
            cache.int8 = Some(Box::new(CpuInt8Kv {
                residual: options.residual_positions(),
                len: 0,
                key_codes: vec![Vec::new(); num_kv_heads],
                key_scales: vec![Vec::new(); num_kv_heads],
                value_codes: vec![Vec::new(); num_kv_heads],
                value_scales: vec![Vec::new(); num_kv_heads],
            }));
        }
        if options.dtype == KvDtype::Int4 {
            if !head_dim.is_multiple_of(8) {
                return Err(shape_error(
                    "kv_cache_with",
                    format!(
                        "int4 KV caches need a head size that is a multiple of 8, not {head_dim}"
                    ),
                ));
            }
            cache.int4 = Some(Box::new(CpuInt4Kv::new(
                options.residual_positions(),
                num_kv_heads,
            )));
        }
        Ok(cache)
    }

    fn kv_cache_ring(
        &self,
        num_kv_heads: usize,
        head_dim: usize,
        slots: usize,
        capacity: usize,
    ) -> Result<CpuKvCache, CpuError> {
        let mut cache = self.kv_cache(num_kv_heads, head_dim, capacity)?;
        if slots == 0 {
            return Err(shape_error("kv_cache_ring", "a ring of 0 slots"));
        }
        // A ring as large as the capacity is a plain cache.
        if slots < capacity {
            cache.slots = slots;
            let buffer = vec![0.0; slots * head_dim];
            cache.keys = vec![buffer.clone(); num_kv_heads];
            cache.values = vec![buffer; num_kv_heads];
        }
        Ok(cache)
    }

    fn kv_len(&self, cache: &CpuKvCache) -> usize {
        cache.len()
    }

    fn kv_bytes(&self, cache: &CpuKvCache) -> Option<u64> {
        let f32s: usize = cache.keys.iter().chain(&cache.values).map(Vec::len).sum();
        let quantized = cache.int8.as_ref().map_or(0, |q| q.bytes())
            + cache.int4.as_ref().map_or(0, |q| q.bytes());
        Some((4 * f32s + quantized) as u64)
    }

    fn kv_copy(&self, cache: &CpuKvCache) -> Option<Result<CpuKvCache, CpuError>> {
        Some(Ok(cache.clone()))
    }

    fn conv_copy(&self, state: &CpuConvState) -> Option<Result<CpuConvState, CpuError>> {
        Some(Ok(state.clone()))
    }

    fn kv_export(
        &self,
        cache: &CpuKvCache,
    ) -> impl Future<Output = Option<Result<KvSnapshot, CpuError>>> {
        std::future::ready(Some(Ok(cache.export())))
    }

    fn kv_import(
        &self,
        cache: &mut CpuKvCache,
        snapshot: &KvSnapshot,
    ) -> Option<Result<(), CpuError>> {
        Some(cache.import(snapshot))
    }

    fn conv_export(
        &self,
        state: &CpuConvState,
    ) -> impl Future<Output = Option<Result<Vec<f32>, CpuError>>> {
        std::future::ready(Some(Ok(state.history.clone())))
    }

    fn conv_import(
        &self,
        state: &mut CpuConvState,
        history: &[f32],
    ) -> Option<Result<(), CpuError>> {
        if history.len() != state.history.len() {
            return Some(Err(shape_error(
                "conv_import",
                format!(
                    "{} values for a history of {}",
                    history.len(),
                    state.history.len()
                ),
            )));
        }
        state.history.copy_from_slice(history);
        Some(Ok(()))
    }

    fn kv_truncate(&self, cache: &mut CpuKvCache, len: usize) {
        if cache.slots > 0 {
            cache.ring_len = cache.ring_len.min(len);
            return;
        }
        let d = cache.head_dim;
        let quantized = cache.quantized();
        if len < quantized {
            // Positions back from the quantized part keep their stored
            // values, as f32 (see `KvDtype::Int8`; int4 values rotated
            // back).
            let first = len / KV_GROUP * KV_GROUP;
            let mut row = vec![0f32; d];
            for kv in 0..cache.keys.len() {
                let (mut keys, mut values) = (Vec::new(), Vec::new());
                for pos in first..len {
                    cache.read(kv, pos, false, &mut row);
                    keys.extend_from_slice(&row);
                    cache.read(kv, pos, true, &mut row);
                    values.extend_from_slice(&row);
                }
                cache.keys[kv] = keys;
                cache.values[kv] = values;
            }
            if let Some(q) = cache.int8.as_mut() {
                q.truncate(first, d);
            }
            if let Some(q) = cache.int4.as_mut() {
                q.truncate(first, d);
            }
            return;
        }
        let keep = (len.min(cache.len()) - quantized) * d;
        for buffer in cache.keys.iter_mut().chain(&mut cache.values) {
            buffer.truncate(keep);
        }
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
        let (w, d) = (cache.width, cache.head_dim);
        if cache.slots > 0 {
            // Only the last `slots` rows can survive the append.
            let skip = k.rows().saturating_sub(cache.slots);
            for i in skip..k.rows() {
                let row = cache.row(cache.ring_len + i);
                for (head, (keys, values)) in
                    cache.keys.iter_mut().zip(&mut cache.values).enumerate()
                {
                    keys[row * d..][..d].copy_from_slice(&k.data[i * w + head * d..][..d]);
                    values[row * d..][..d].copy_from_slice(&v.data[i * w + head * d..][..d]);
                }
            }
            cache.ring_len += k.rows();
            return Ok(());
        }
        for (head, (keys, values)) in cache.keys.iter_mut().zip(&mut cache.values).enumerate() {
            for (krow, vrow) in k.data.chunks_exact(w).zip(v.data.chunks_exact(w)) {
                keys.extend_from_slice(&krow[head * d..][..d]);
                values.extend_from_slice(&vrow[head * d..][..d]);
            }
        }
        cache.quantize_residual();
        Ok(())
    }

    fn kv_key_similarity(&self, cache: &CpuKvCache) -> Option<Result<CpuTensor, CpuError>> {
        if cache.slots > 0 {
            return None;
        }
        let (kvh, d, len) = (cache.keys.len(), cache.head_dim, cache.len());
        let mut out = vec![0f32; kvh * len];
        let mut keys = vec![0f32; len * d];
        for (kv, scores) in out.chunks_exact_mut(len.max(1)).enumerate().take(kvh) {
            for (pos, row) in keys.chunks_exact_mut(d).enumerate() {
                cache.read(kv, pos, false, row);
            }
            scores.copy_from_slice(&reference::key_similarity(&keys, 1, d));
        }
        Some(Ok(CpuTensor::new(out, [kvh, len])))
    }

    fn kv_retain(&self, cache: &mut CpuKvCache, rows: &[u32]) -> Option<Result<(), CpuError>> {
        if cache.slots > 0 {
            return None;
        }
        let (kvh, d, w, len) = (cache.keys.len(), cache.head_dim, cache.width, cache.len());
        let keep = rows.len() / kvh;
        let valid = rows.len() == keep * kvh
            && rows.chunks(keep.max(1)).all(|run| {
                run.windows(2).all(|p| p[0] < p[1])
                    && run.last().is_none_or(|&r| (r as usize) < len)
            });
        if !valid {
            return Some(Err(shape_error(
                "kv_retain",
                format!(
                    "{} rows for {kvh} heads: each head needs increasing rows below {len}",
                    rows.len()
                ),
            )));
        }
        let mut k = vec![0f32; keep * w];
        let mut v = vec![0f32; keep * w];
        for (kv, run) in rows.chunks(keep.max(1)).enumerate().take(kvh) {
            for (i, &pos) in run.iter().enumerate() {
                let at = i * w + kv * d;
                cache.read(kv, pos as usize, false, &mut k[at..at + d]);
                cache.read(kv, pos as usize, true, &mut v[at..at + d]);
            }
        }
        // Start over and append what is kept (a quantized cache
        // requantizes).
        for buffer in cache.keys.iter_mut().chain(&mut cache.values) {
            buffer.clear();
        }
        if let Some(q) = cache.int8.as_mut() {
            q.truncate(0, d);
        }
        if let Some(q) = cache.int4.as_mut() {
            q.truncate(0, d);
        }
        Some(self.kv_append(
            cache,
            &CpuTensor::new(k, [keep, w]),
            &CpuTensor::new(v, [keep, w]),
        ))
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
        if cache.slots > 0 {
            // The first query must not see positions the ring dropped.
            let lo = p
                .sliding_window
                .map_or(0, |w| (p.start_pos + 1).saturating_sub(w));
            if lo < cache.first_held() {
                return Err(shape_error(
                    "attention",
                    format!(
                        "position {lo} is no longer in the ring of {} slots ({m} queries from {}, window {:?})",
                        cache.slots, p.start_pos, p.sliding_window
                    ),
                ));
            }
        }
        let group = h / kvh;
        let kern = self.kernels();
        let quantized = cache.quantized();
        // One output row per (query row, head), in the layout of the result
        // `[m, h * d]`; each is computed whole by one thread. A head's keys
        // and values are contiguous runs of rows, so the scores of a query
        // are one f32 panel per run (the reference dot product per key).
        // The quantized positions of an int8 cache are dequantized a group
        // at a time first (the same panel and axpy kernels after that).
        // The values of an int4 cache are read still rotated: they are
        // summed rotated and rotated back once (see `KvDtype::Int4`).
        let int4 = cache.int4.as_deref();
        let mut out = vec![0f32; m * h * d];
        let work_per_row = 2 * cache.len() * d;
        parallel::for_each_chunk(&mut out, d, work_per_row, |first, chunk| {
            let mut scores = Vec::with_capacity(cache.len());
            let mut block = vec![0f32; if quantized > 0 { KV_GROUP * d } else { 0 }];
            let mut acc = vec![
                0f32;
                if int4.is_some() && quantized > 0 {
                    d
                } else {
                    0
                }
            ];
            for (t, orow) in (first..).zip(chunk.chunks_exact_mut(d)) {
                let (i, head) = (t / h, t % h);
                let kv = head / group;
                let pos = p.start_pos + i;
                let lo = p.sliding_window.map_or(0, |w| (pos + 1).saturating_sub(w));
                let qrow = &q.data[i * h * d + head * d..][..d];
                scores.clear();
                scores.resize(pos + 1 - lo, 0.0);
                // Quantized positions `lo..qhi`, group by group.
                let qhi = quantized.min(pos + 1).max(lo);
                let mut from = lo;
                while from < qhi {
                    let end = ((from / KV_GROUP + 1) * KV_GROUP).min(qhi);
                    let rows = &mut block[..(end - from) * d];
                    match int4 {
                        Some(q4) => q4.keys(kv, from, d, rows),
                        None => {
                            for (j, row) in (from..end).zip(rows.chunks_exact_mut(d)) {
                                cache.read(kv, j, false, row);
                            }
                        }
                    }
                    (kern.f32_panel)(rows, qrow, d, &mut scores[from - lo..end - lo]);
                    from = end;
                }
                let flo = qhi;
                let runs = if flo <= pos {
                    cache.runs(flo, pos)
                } else {
                    [(0, 0), (0, 0)]
                };
                let (keys, values) = (&cache.keys[kv], &cache.values[kv]);
                let mut at = flo - lo;
                for &(row, count) in &runs {
                    let part = &mut scores[at..at + count];
                    (kern.f32_panel)(&keys[row * d..(row + count) * d], qrow, d, part);
                    at += count;
                }
                for s in &mut scores {
                    *s *= p.scale;
                }
                kernels::softmax_in_place(&mut scores);
                match int4 {
                    Some(q4) if qhi > lo => {
                        acc.fill(0.0);
                        let mut from = lo;
                        while from < qhi {
                            let end = ((from / KV_GROUP + 1) * KV_GROUP).min(qhi);
                            let rows = &mut block[..(end - from) * d];
                            q4.rotated_values(kv, from, d, rows);
                            for (row, &weight) in rows.chunks_exact(d).zip(&scores[from - lo..]) {
                                (kern.axpy)(weight, row, &mut acc);
                            }
                            from = end;
                        }
                        reference::kv_unrotate(&mut acc);
                        orow.copy_from_slice(&acc);
                    }
                    _ => {
                        let row = &mut block[..if qhi > lo { d } else { 0 }];
                        for (j, &weight) in (lo..qhi).zip(&scores) {
                            cache.read(kv, j, true, row);
                            (kern.axpy)(weight, row, orow);
                        }
                    }
                }
                let mut at = flo - lo;
                for &(row, count) in &runs {
                    for (j, &weight) in scores[at..at + count].iter().enumerate() {
                        (kern.axpy)(weight, &values[(row + j) * d..][..d], orow);
                    }
                    at += count;
                }
            }
        });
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

    fn concat_rows(&self, parts: &[CpuTensor]) -> Result<CpuTensor, CpuError> {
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
        let rows = parts.iter().map(CpuTensor::rows).sum();
        let mut data = Vec::with_capacity(rows * cols);
        for p in parts {
            data.extend_from_slice(&p.data);
        }
        Ok(CpuTensor::new(data, [rows, cols]))
    }

    fn reshape(&self, x: &CpuTensor, shape: Shape) -> Result<CpuTensor, CpuError> {
        if product(&shape) != x.data.len() as u64 {
            return Err(shape_error(
                "reshape",
                format!("{:?} into {shape:?}", x.shape),
            ));
        }
        Ok(CpuTensor {
            shape,
            data: Arc::clone(&x.data),
        })
    }

    fn layer_norm(
        &self,
        x: &CpuTensor,
        weight: &CpuTensor,
        bias: Option<&CpuTensor>,
        eps: f32,
    ) -> Result<CpuTensor, CpuError> {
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
        let out = map_rows(&x.data, cols, 6, |_, rows, out| {
            for (row, out) in rows.chunks_exact(cols).zip(out.chunks_exact_mut(cols)) {
                // Two passes in f64: the mean, then the biased variance.
                let mean = kernels::sum_f64(row) / cols as f64;
                let var = kernels::sum_squares_from(row, mean) / cols as f64;
                let inv = (1.0 / (var + f64::from(eps)).sqrt()) as f32;
                let mean = mean as f32;
                match bias {
                    Some(b) => {
                        for (((o, &v), &w), &b) in out
                            .iter_mut()
                            .zip(row)
                            .zip(&weight.data[..])
                            .zip(&b.data[..])
                        {
                            o.write((v - mean) * inv * w + b);
                        }
                    }
                    None => {
                        // `+ 0.0` as with a zero bias (`-0` becomes `+0`).
                        for ((o, &v), &w) in out.iter_mut().zip(row).zip(&weight.data[..]) {
                            o.write((v - mean) * inv * w + 0.0);
                        }
                    }
                }
            }
        });
        Ok(CpuTensor::new(out, x.shape))
    }

    fn gelu(&self, x: &CpuTensor, kind: Gelu) -> Result<CpuTensor, CpuError> {
        let out = map_rows(&x.data, x.cols(), 8, |_, values, out| {
            kernels::gelu_to(values, out, kind);
        });
        Ok(CpuTensor::new(out, x.shape))
    }

    fn encoder_attention(
        &self,
        q: &CpuTensor,
        k: &CpuTensor,
        v: &CpuTensor,
        p: &EncoderAttentionParams,
    ) -> Result<CpuTensor, CpuError> {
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
        let kern = self.kernels();
        let mut out = vec![0f32; m * width];
        if n == 0 {
            return Ok(CpuTensor::new(out, [m, width]));
        }
        if p.window.is_none() {
            full_attention(kern, q, k, v, p, &mut out);
            return Ok(CpuTensor::new(out, [m, width]));
        }
        // Each head's keys and values as contiguous `[n, d]` panels, like
        // the KV cache.
        let per_head = |t: &CpuTensor| -> Vec<Vec<f32>> {
            (0..h)
                .map(|head| {
                    t.data
                        .chunks_exact(width)
                        .flat_map(|row| row[head * d..][..d].iter().copied())
                        .collect()
                })
                .collect()
        };
        let (keys, values) = (per_head(k), per_head(v));
        let seen = p
            .window
            .map_or(n, |w| n.min(w.saturating_mul(2).saturating_add(1)));
        parallel::for_each_chunk(&mut out, d, 2 * seen * d, |first, chunk| {
            let mut scores = vec![0f32; n];
            for (t, orow) in (first..).zip(chunk.chunks_exact_mut(d)) {
                let (i, head) = (t / h, t % h);
                let qrow = &q.data[i * width + head * d..][..d];
                // The keys this row sees.
                let range = p.key_range(i, n);
                if range.is_empty() {
                    continue;
                }
                let scores = &mut scores[..range.len()];
                (kern.f32_panel)(&keys[head][range.start * d..range.end * d], qrow, d, scores);
                for s in scores.iter_mut() {
                    *s *= p.scale;
                }
                kernels::softmax_in_place(scores);
                for (j, &weight) in (range.start..).zip(scores.iter()) {
                    (kern.axpy)(weight, &values[head][j * d..][..d], orow);
                }
            }
        });
        Ok(CpuTensor::new(out, [m, width]))
    }

    fn sequence_attention(
        &self,
        q: &CpuTensor,
        k: &CpuTensor,
        v: &CpuTensor,
        p: &SequenceAttentionParams,
    ) -> Result<CpuTensor, CpuError> {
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
        let mut out = vec![0f32; m * h * d];
        if n > 0 && m > 0 {
            sequence_attention(self.kernels(), q, k, v, p, &mut out);
        }
        Ok(CpuTensor::new(out, [m, h * d]))
    }

    fn linear_attention(
        &self,
        q: &CpuTensor,
        k: &CpuTensor,
        v: &CpuTensor,
        p: &LinearAttentionParams,
    ) -> Result<CpuTensor, CpuError> {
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
        let kern = self.kernels();
        // Per head, `S` (`[d, d]`, row a: Σ_j k[j][a] v[j]) then `z` (`[d]`),
        // each head computed whole by one thread, the keys in order.
        let stride = d * d + d;
        let mut states = vec![0f32; h * stride];
        parallel::for_each_chunk(&mut states, stride, 2 * n * d * d, |first, chunk| {
            for (head, state) in (first..).zip(chunk.chunks_exact_mut(stride)) {
                let (s, z) = state.split_at_mut(d * d);
                for j in 0..n {
                    let krow = &k.data[j * width + head * d..][..d];
                    let vrow = &v.data[j * width + head * d..][..d];
                    for (a, &ka) in krow.iter().enumerate() {
                        (kern.axpy)(ka, vrow, &mut s[a * d..][..d]);
                    }
                    (kern.axpy)(1.0, krow, z);
                }
            }
        });
        let mut out = vec![0f32; m * width];
        parallel::for_each_chunk(&mut out, d, 2 * d * d, |first, chunk| {
            for (t, orow) in (first..).zip(chunk.chunks_exact_mut(d)) {
                let (i, head) = (t / h, t % h);
                let qrow = &q.data[i * width + head * d..][..d];
                let state = &states[head * stride..][..stride];
                let (s, z) = state.split_at(d * d);
                let mut den = 0f32;
                for (a, &qa) in qrow.iter().enumerate() {
                    (kern.axpy)(qa, &s[a * d..][..d], orow);
                    den += qa * z[a];
                }
                let inv = 1.0 / (den + p.eps);
                for o in orow.iter_mut() {
                    *o *= inv;
                }
            }
        });
        Ok(CpuTensor::new(out, [m, width]))
    }

    fn depthwise_conv2d(
        &self,
        x: &CpuTensor,
        weight: &CpuTensor,
        bias: Option<&CpuTensor>,
        p: &Conv2dParams,
    ) -> Result<CpuTensor, CpuError> {
        let c = p.in_channels;
        let k = p.kernel;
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
        // Taps major (`[k * k, c]`): each tap scales a contiguous run of
        // channels.
        let mut taps = vec![0f32; k * k * c];
        for ch in 0..c {
            for t in 0..k * k {
                taps[t * c + ch] = weight.data[ch * k * k + t];
            }
        }
        let mut out = vec![0f32; oh * ow * c];
        par_rows(&mut out, c, k * k, |first, rows| {
            for (r, row) in rows.chunks_exact_mut(c).enumerate() {
                let pixel = first + r;
                let (oy, ox) = (pixel / ow, pixel % ow);
                if let Some(b) = bias {
                    row.copy_from_slice(&b.data);
                }
                for ky in 0..k {
                    let iy = (oy * p.stride + ky) as isize - p.padding as isize;
                    if iy < 0 || iy >= p.height as isize {
                        continue;
                    }
                    for kx in 0..k {
                        let ix = (ox * p.stride + kx) as isize - p.padding as isize;
                        if ix < 0 || ix >= p.width as isize {
                            continue;
                        }
                        let src = &x.data[(iy as usize * p.width + ix as usize) * c..][..c];
                        let tap = &taps[(ky * k + kx) * c..][..c];
                        for ((o, &xv), &w) in row.iter_mut().zip(src).zip(tap) {
                            *o += xv * w;
                        }
                    }
                }
            }
        });
        Ok(CpuTensor::new(out, [oh * ow, c]))
    }

    fn conv2d(
        &self,
        x: &CpuTensor,
        weight: &CpuWeight,
        bias: Option<&CpuTensor>,
        p: &Conv2dParams,
    ) -> Result<CpuTensor, CpuError> {
        let cout = weight.rows();
        if !p.is_valid()
            || x.shape != [p.height * p.width, p.in_channels]
            || weight.cols() != p.patch_len()
            || bias.is_some_and(|b| b.shape != [1, cout])
        {
            return Err(shape_error(
                "conv2d",
                format!(
                    "x {:?}, weight [{cout}, {}], bias {:?}, {p:?}",
                    x.shape,
                    weight.cols(),
                    bias.map(|b| b.shape)
                ),
            ));
        }
        let (oh, ow) = (p.out_height(), p.out_width());
        let (pixels, k, cin) = (oh * ow, p.patch_len(), p.in_channels);
        let mut out = if p.kernel == 1 && p.stride == 1 && p.padding == 0 {
            self.matmul_rows(&x.data, pixels, weight)
        } else {
            let band = (CONV_PATCH_VALUES / k).max(1);
            let mut out = Vec::with_capacity(pixels * cout);
            let mut patches = Vec::new();
            for start in (0..pixels).step_by(band) {
                let rows = band.min(pixels - start);
                patches.clear();
                patches.resize(rows * k, 0f32);
                // im2col: each row the kernel's taps in (ky, kx, channel)
                // order, zeros outside the image.
                par_rows(&mut patches, k, 1, |first, chunk| {
                    for (r, row) in chunk.chunks_exact_mut(k).enumerate() {
                        let pixel = start + first + r;
                        let (oy, ox) = (pixel / ow, pixel % ow);
                        for ky in 0..p.kernel {
                            let Some(iy) = (oy * p.stride + ky).checked_sub(p.padding) else {
                                continue;
                            };
                            if iy >= p.height {
                                continue;
                            }
                            for kx in 0..p.kernel {
                                let Some(ix) = (ox * p.stride + kx).checked_sub(p.padding) else {
                                    continue;
                                };
                                if ix >= p.width {
                                    continue;
                                }
                                let src = (iy * p.width + ix) * cin;
                                let dst = (ky * p.kernel + kx) * cin;
                                row[dst..dst + cin].copy_from_slice(&x.data[src..src + cin]);
                            }
                        }
                    }
                });
                out.extend(self.matmul_rows(&patches, rows, weight));
            }
            out
        };
        if let Some(b) = bias {
            par_rows(&mut out, cout, 1, |_, rows| {
                for row in rows.chunks_exact_mut(cout) {
                    for (v, &bv) in row.iter_mut().zip(b.data.iter()) {
                        *v += bv;
                    }
                }
            });
        }
        Ok(CpuTensor::new(out, [pixels, cout]))
    }

    fn group_norm(
        &self,
        x: &CpuTensor,
        weight: &CpuTensor,
        bias: &CpuTensor,
        groups: usize,
        eps: f32,
        silu: bool,
    ) -> Result<CpuTensor, CpuError> {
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
        let size = c / groups;
        let n = (x.rows() * size) as f64;
        // Two passes in f64 per group: the mean, then the biased variance.
        let mut sums = vec![0f64; groups];
        for row in x.data.chunks_exact(c) {
            for (g, chunk) in row.chunks_exact(size).enumerate() {
                sums[g] += chunk.iter().map(|&v| f64::from(v)).sum::<f64>();
            }
        }
        let means: Vec<f64> = sums.iter().map(|s| s / n).collect();
        let mut squares = vec![0f64; groups];
        for row in x.data.chunks_exact(c) {
            for (g, chunk) in row.chunks_exact(size).enumerate() {
                squares[g] += chunk
                    .iter()
                    .map(|&v| (f64::from(v) - means[g]).powi(2))
                    .sum::<f64>();
            }
        }
        // Per channel: y = x · scale + shift.
        let mut scale = vec![0f32; c];
        let mut shift = vec![0f32; c];
        for ch in 0..c {
            let g = ch / size;
            let inv = 1.0 / (squares[g] / n + f64::from(eps)).sqrt();
            let s = inv * f64::from(weight.data[ch]);
            scale[ch] = s as f32;
            shift[ch] = (f64::from(bias.data[ch]) - means[g] * s) as f32;
        }
        let mut out = x.data.to_vec();
        par_rows(&mut out, c, 4, |_, rows| {
            for row in rows.chunks_exact_mut(c) {
                for ((v, &s), &t) in row.iter_mut().zip(&scale).zip(&shift) {
                    let y = *v * s + t;
                    *v = if silu { kernels::silu(y) } else { y };
                }
            }
        });
        Ok(CpuTensor::new(out, x.shape))
    }

    fn upsample_nearest(
        &self,
        x: &CpuTensor,
        height: usize,
        width: usize,
        factor: usize,
    ) -> Result<CpuTensor, CpuError> {
        let c = x.cols();
        if factor == 0 || x.rows() != height * width {
            return Err(shape_error(
                "upsample_nearest",
                format!("{:?} as a {height}x{width} image, factor {factor}", x.shape),
            ));
        }
        let ow = width * factor;
        let mut out = vec![0f32; height * factor * ow * c];
        par_rows(&mut out, c, 1, |first, rows| {
            for (r, row) in rows.chunks_exact_mut(c).enumerate() {
                let pixel = first + r;
                let (oy, ox) = (pixel / ow, pixel % ow);
                let src = ((oy / factor) * width + ox / factor) * c;
                row.copy_from_slice(&x.data[src..src + c]);
            }
        });
        Ok(CpuTensor::new(out, [height * factor * ow, c]))
    }

    fn concat_cols(&self, parts: &[CpuTensor]) -> Result<CpuTensor, CpuError> {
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
        let cols: usize = parts.iter().map(CpuTensor::cols).sum();
        let mut data = Vec::with_capacity(rows * cols);
        for r in 0..rows {
            for p in parts {
                data.extend_from_slice(&p.data[r * p.cols()..(r + 1) * p.cols()]);
            }
        }
        Ok(CpuTensor::new(data, [rows, cols]))
    }

    fn unary(&self, x: &CpuTensor, op: Unary) -> Result<CpuTensor, CpuError> {
        let mut out = x.data.to_vec();
        par_rows(&mut out, x.cols(), 8, |_, values| {
            for v in values {
                *v = match op {
                    Unary::Silu => kernels::silu(*v),
                    Unary::Relu => v.max(0.0),
                    Unary::Tanh => libm::tanhf(*v),
                };
            }
        });
        Ok(CpuTensor::new(out, x.shape))
    }

    fn gated_delta_net(
        &self,
        qkv: &CpuTensor,
        a: &CpuTensor,
        b: &CpuTensor,
        a_log: &CpuTensor,
        dt_bias: &CpuTensor,
        state: CpuTensor,
        p: &DeltaNetParams,
    ) -> Result<(CpuTensor, CpuTensor), CpuError> {
        let (nv, dk, dv) = (p.num_v_heads, p.k_head_dim, p.v_head_dim);
        let m = qkv.rows();
        if !p.is_valid()
            || qkv.cols() != p.qkv_width()
            || a.shape != [m, nv]
            || b.shape != [m, nv]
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
        // Value heads are independent: each one is computed whole by one
        // thread, its state and outputs in one block `[state | m x dv]`.
        let block = dk * dv + m * dv;
        let mut blocks = vec![0f32; nv * block];
        for (h, chunk) in blocks.chunks_exact_mut(block).enumerate() {
            chunk[..dk * dv].copy_from_slice(&state.data[h * dk * dv..][..dk * dv]);
        }
        parallel::for_each_chunk(&mut blocks, block, m * dk * dv * 4, |first, chunk| {
            for (h, head) in (first..).zip(chunk.chunks_exact_mut(block)) {
                let (s, out) = head.split_at_mut(dk * dv);
                delta_net_head(qkv, a, b, a_log, dt_bias, p, h, s, out);
            }
        });
        let mut out = vec![0f32; m * nv * dv];
        let mut new_state = match std::sync::Arc::try_unwrap(state.data) {
            // The caller held the only handle: reuse its memory.
            Ok(mut data) => {
                data.clear();
                data
            }
            Err(_) => Vec::with_capacity(nv * dk * dv),
        };
        for (h, head) in blocks.chunks_exact(block).enumerate() {
            new_state.extend_from_slice(&head[..dk * dv]);
            for (t, row) in head[dk * dv..].chunks_exact(dv).enumerate() {
                out[t * nv * dv + h * dv..][..dv].copy_from_slice(row);
            }
        }
        Ok((
            CpuTensor::new(out, [m, nv * dv]),
            CpuTensor::new(new_state, p.state_shape()),
        ))
    }
}

/// The inputs of a RoPE table (see [`rope_table`]).
#[derive(PartialEq)]
struct RopeKey {
    inv_freq: Vec<f32>,
    attention_scaling: u32,
    position_axes: Vec<u8>,
    positions: Vec<u32>,
    rows: usize,
}

/// Largest RoPE table kept between calls, in values.
const ROPE_TABLE_CACHED: usize = 1 << 17;

std::thread_local! {
    /// The last RoPE table computed on this thread: the layers of a model
    /// rotate the same positions with the same frequencies, so all but the
    /// first call of a forward pass (and of the next one, for an encoder)
    /// find it here.
    static ROPE_TABLE: std::cell::RefCell<Option<(RopeKey, Arc<Vec<f32>>)>> =
        const { std::cell::RefCell::new(None) };
}

/// The cosines and sines of every row: `half` cosines then `half` sines per
/// row, times `attention_scaling`, the angle rounded to f32 like
/// `transformers` computes it, then `sin` and `cos` in f64 (`libm`, the
/// same bits on every target). Cached per thread (see [`ROPE_TABLE`]).
fn rope_table(rope: &Rope, positions: &[u32], rows: usize) -> Arc<Vec<f32>> {
    let half = rope.rotary_dim / 2;
    let key = RopeKey {
        inv_freq: rope.inv_freq.clone(),
        attention_scaling: rope.attention_scaling.to_bits(),
        position_axes: rope.position_axes.clone(),
        positions: positions.to_vec(),
        rows,
    };
    let cached = ROPE_TABLE.with_borrow(|cache| {
        cache
            .as_ref()
            .filter(|(k, _)| *k == key)
            .map(|(_, table)| Arc::clone(table))
    });
    if let Some(table) = cached {
        return table;
    }
    let mut table = vec![0f32; rows * 2 * half];
    par_rows(&mut table, 2 * half, 32, |first, chunk| {
        for (r, row) in (first..).zip(chunk.chunks_exact_mut(2 * half)) {
            let (cos, sin) = row.split_at_mut(half);
            for i in 0..half {
                let pos = rope.position(positions, rows, r, i);
                let angle = f64::from(pos as f32 * rope.inv_freq[i]);
                let (s, c) = libm::sincos(angle);
                cos[i] = c as f32 * rope.attention_scaling;
                sin[i] = s as f32 * rope.attention_scaling;
            }
        }
    });
    let table = Arc::new(table);
    if table.len() <= ROPE_TABLE_CACHED {
        ROPE_TABLE.set(Some((key, Arc::clone(&table))));
    }
    table
}

/// Each of `heads` heads' rows of `d` values of `x` (rows of `width`
/// values, head `h` at `h · d`), as weight rows of the GEMM: `[rows, d]` in
/// the lane layout.
fn lane_rows(x: &[f32], width: usize, heads: usize, d: usize) -> Vec<Vec<f32>> {
    (0..heads)
        .map(|head| {
            let mut t = vec![0f32; x.len() / width * d];
            for (src, dst) in x.chunks_exact(width).zip(t.chunks_exact_mut(d)) {
                kernels::copy_interleaved(&src[head * d..][..d], dst);
            }
            t
        })
        .collect()
}

/// Each of `heads` heads' columns of `x` (as [`lane_rows`]) transposed, as
/// weight rows of the GEMM: `[d, rows]` in the lane layout.
fn transposed_lane_rows(x: &[f32], width: usize, heads: usize, d: usize) -> Vec<Vec<f32>> {
    let n = x.len() / width;
    (0..heads)
        .map(|head| {
            let mut t = vec![0f32; d * n];
            for (j, row) in x.chunks_exact(width).enumerate() {
                for (o, &v) in row[head * d..][..d].iter().enumerate() {
                    t[o * n + kernels::lane_slot(j, n)] = v;
                }
            }
            t
        })
        .collect()
}

/// Query rows per task of [`full_attention`]: the scores of a task (`rows ·
/// keys`) stay small for long sequences.
const ATTENTION_ROWS: usize = 128;

/// [`Backend::encoder_attention`] without a window, `out` zeroed: per head
/// and block of query rows, the scores `q kᵀ` and the outputs `softmax(q
/// kᵀ · scale) v` on the f32 GEMM (each score and each output in the
/// 16-lane order of the f32 dot products, the outputs over the keys).
fn full_attention(
    kern: &Kernels,
    q: &CpuTensor,
    k: &CpuTensor,
    v: &CpuTensor,
    p: &EncoderAttentionParams,
    out: &mut [f32],
) {
    let (h, d) = (p.num_heads, p.head_dim);
    let width = h * d;
    let (m, n) = (q.rows(), k.rows());
    // The weight rows of both products, in the lane layout of the GEMM:
    // each head's keys `[n, d]` and values transposed `[d, n]`.
    let keys = lane_rows(&k.data, width, h, d);
    let values = transposed_lane_rows(&v.data, width, h, d);
    let blocks = m.div_ceil(ATTENTION_ROWS);
    let ptr = parallel::SendPtr::new(out.as_mut_ptr());
    parallel::for_each_range(h * blocks, 2 * ATTENTION_ROWS * n * d, |tasks| {
        for task in tasks {
            let (head, block) = (task / blocks, task % blocks);
            let i0 = block * ATTENTION_ROWS;
            let rows = ATTENTION_ROWS.min(m - i0);
            let queries =
                kernels::GemmRows::pack_strided(&q.data[i0 * width + head * d..], rows, d, width);
            let mut scores = vec![0f32; rows * n];
            // SAFETY: `scores` holds `rows · n` values, used only here.
            let to_scores = unsafe { kernels::PackedOut::new(scores.as_mut_ptr(), n, rows, 0, n) };
            (kern.f32_gemm)(&keys[head], d, &queries, to_scores);
            for row in scores.chunks_exact_mut(n) {
                for s in row.iter_mut() {
                    *s *= p.scale;
                }
                kernels::softmax_in_place(row);
            }
            let weights = kernels::GemmRows::pack(&scores, rows, n);
            // SAFETY: `out` holds `m · width` values and outlives the loop;
            // this task owns rows `i0..i0 + rows` of head `head`'s columns.
            let to_out = unsafe {
                kernels::PackedOut::new(ptr.get().add(i0 * width), width, rows, head * d, d)
            };
            (kern.f32_gemm)(&values[head], n, &weights, to_out);
        }
    });
}

/// [`Backend::sequence_attention`], `out` zeroed: per head and block of
/// query rows, the scores on the f32 GEMM like [`full_attention`], then
/// scaled, soft-capped and normalized over the keys each row sees (the
/// others weigh zero), and the outputs on the GEMM.
fn sequence_attention(
    kern: &Kernels,
    q: &CpuTensor,
    k: &CpuTensor,
    v: &CpuTensor,
    p: &SequenceAttentionParams,
    out: &mut [f32],
) {
    let (h, kvh, d) = (p.num_heads, p.num_kv_heads, p.head_dim);
    let (width, kv_width) = (h * d, kvh * d);
    let (m, n) = (q.rows(), k.rows());
    let group = h / kvh;
    let keys = lane_rows(&k.data, kv_width, kvh, d);
    let values = transposed_lane_rows(&v.data, kv_width, kvh, d);
    let blocks = m.div_ceil(ATTENTION_ROWS);
    let ptr = parallel::SendPtr::new(out.as_mut_ptr());
    parallel::for_each_range(h * blocks, 2 * ATTENTION_ROWS * n * d, |tasks| {
        for task in tasks {
            let (head, block) = (task / blocks, task % blocks);
            let kv = head / group;
            let i0 = block * ATTENTION_ROWS;
            let rows = ATTENTION_ROWS.min(m - i0);
            let queries =
                kernels::GemmRows::pack_strided(&q.data[i0 * width + head * d..], rows, d, width);
            let mut scores = vec![0f32; rows * n];
            // SAFETY: `scores` holds `rows · n` values, used only here.
            let to_scores = unsafe { kernels::PackedOut::new(scores.as_mut_ptr(), n, rows, 0, n) };
            (kern.f32_gemm)(&keys[kv], d, &queries, to_scores);
            for (r, row) in scores.chunks_exact_mut(n).enumerate() {
                let end = p.key_end(i0 + r, m, n);
                for s in row[..end].iter_mut() {
                    *s *= p.scale;
                    // `libm` gives the same bits on every target.
                    if let Some(cap) = p.softcap.filter(|&c| c > 0.0) {
                        *s = cap * libm::tanhf(*s / cap);
                    }
                }
                if end > 0 {
                    kernels::softmax_in_place(&mut row[..end]);
                }
                row[end..].fill(0.0);
            }
            let weights = kernels::GemmRows::pack(&scores, rows, n);
            // SAFETY: `out` holds `m · width` values and outlives the loop;
            // this task owns rows `i0..i0 + rows` of head `head`'s columns.
            let to_out = unsafe {
                kernels::PackedOut::new(ptr.get().add(i0 * width), width, rows, head * d, d)
            };
            (kern.f32_gemm)(&values[kv], n, &weights, to_out);
        }
    });
}

/// The Gated DeltaNet recurrence of value head `h` over every row of
/// `qkv`: updates its state `s` (`[k_head_dim, v_head_dim]`) and writes its
/// outputs (`[m, v_head_dim]`) to `out`. Plain scalar code in a fixed order
/// (vectorized across the value dimension, never reassociated), so results
/// do not depend on the instruction set or thread count.
#[allow(clippy::too_many_arguments)]
fn delta_net_head(
    qkv: &CpuTensor,
    a: &CpuTensor,
    b: &CpuTensor,
    a_log: &CpuTensor,
    dt_bias: &CpuTensor,
    p: &DeltaNetParams,
    h: usize,
    s: &mut [f32],
    out: &mut [f32],
) {
    let (nk, nv, dk, dv) = (p.num_k_heads, p.num_v_heads, p.k_head_dim, p.v_head_dim);
    let kh = h / (nv / nk);
    let width = qkv.cols();
    let q_scale = 1.0 / (dk as f32).sqrt();
    let neg_a = -libm::expf(a_log.data[h]);
    let (mut q, mut k, mut kv) = (vec![0f32; dk], vec![0f32; dk], vec![0f32; dv]);
    let mut v = vec![0f32; dv];
    // `x / sqrt(Σ x² + 1e-6)` in place, the sum in f64.
    let l2norm = |x: &mut [f32], scale: f32| {
        let inv = (1.0 / (kernels::sum_squares(x) + 1e-6).sqrt()) as f32;
        x.iter_mut().for_each(|v| *v = *v * inv * scale);
    };
    for (t, o) in out.chunks_exact_mut(dv).enumerate() {
        let row = &qkv.data[t * width..][..width];
        for (dst, &x) in q.iter_mut().zip(&row[kh * dk..][..dk]) {
            *dst = kernels::silu(x);
        }
        for (dst, &x) in k.iter_mut().zip(&row[nk * dk + kh * dk..][..dk]) {
            *dst = kernels::silu(x);
        }
        for (dst, &x) in v.iter_mut().zip(&row[2 * nk * dk + h * dv..][..dv]) {
            *dst = kernels::silu(x);
        }
        l2norm(&mut q, q_scale);
        l2norm(&mut k, 1.0);
        let beta = 1.0 / (1.0 + libm::expf(-b.data[t * nv + h]));
        let x = a.data[t * nv + h] + dt_bias.data[h];
        let softplus = if x > 20.0 {
            x
        } else {
            libm::log1pf(libm::expf(x))
        };
        let decay = libm::expf(neg_a * softplus);
        // Decay the state and read it with the key: kv = (decay S)ᵀ k.
        kv.fill(0.0);
        for (srow, &ki) in s.chunks_exact_mut(dv).zip(&k) {
            for (sv, acc) in srow.iter_mut().zip(kv.iter_mut()) {
                *sv *= decay;
                *acc += *sv * ki;
            }
        }
        // delta = β (v - kv), stored in `kv`.
        for (d, &vj) in kv.iter_mut().zip(&v) {
            *d = (vj - *d) * beta;
        }
        // S += k ⊗ delta, and read it with the query: o = Sᵀ q.
        o.fill(0.0);
        for ((srow, &ki), &qi) in s.chunks_exact_mut(dv).zip(&k).zip(&q) {
            for ((sv, &d), acc) in srow.iter_mut().zip(&kv).zip(o.iter_mut()) {
                *sv += ki * d;
                *acc += *sv * qi;
            }
        }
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
    fn an_embedding_without_columns_gives_empty_rows() {
        let host = HostWeight::from_f32(4, 0, &[], WeightFormat::F32).unwrap();
        let table = CpuBackend.upload_weight(host).unwrap();
        let y = CpuBackend.embedding(&table, &[1, 2]).unwrap();
        assert_eq!((y.shape, y.data.len()), ([2, 0], 0));
    }

    #[test]
    fn exports_and_imports_caches_bit_for_bit() {
        pollster::block_on(webslm_ops::conformance::check_kv_export(&CpuBackend)).unwrap();
    }

    #[test]
    fn every_kernel_set_passes_the_conformance_suite() {
        for isa in Isa::available() {
            for deterministic in [false, true] {
                let backend = CpuBackend::new(CpuOptions {
                    isa: Some(isa),
                    deterministic,
                    ..CpuOptions::default()
                })
                .unwrap();
                assert_eq!(backend.isa(), isa);
                pollster::block_on(webslm_ops::conformance::run(&backend))
                    .unwrap_or_else(|e| panic!("{isa} deterministic={deterministic}: {e}"));
            }
        }
    }

    #[test]
    fn every_kernel_set_passes_the_f32_activation_checks() {
        for isa in Isa::available() {
            for deterministic in [false, true] {
                let mut backend = CpuBackend::new(CpuOptions {
                    isa: Some(isa),
                    deterministic,
                    ..CpuOptions::default()
                })
                .unwrap();
                assert!(backend.set_activations(Activations::F32));
                assert_eq!(backend.activations(), Activations::F32);
                pollster::block_on(webslm_ops::conformance::check_f32_activations(&backend))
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
                ..CpuOptions::default()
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
                ..CpuOptions::default()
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

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn delta_net_is_bit_identical_for_any_thread_count() {
        use webslm_ops::conformance::random;
        let b = CpuBackend;
        let p = DeltaNetParams {
            num_k_heads: 4,
            num_v_heads: 8,
            k_head_dim: 32,
            v_head_dim: 16,
        };
        let (m, nv, width) = (6, p.num_v_heads, p.qkv_width());
        let t = |x: &[f32], shape: Shape| b.tensor(x, shape).unwrap();
        let qkv = t(&random(m * width, 1, 2.0), [m, width]);
        let (a, gb) = (
            t(&random(m * nv, 2, 2.0), [m, nv]),
            t(&random(m * nv, 3, 2.0), [m, nv]),
        );
        let (a_log, dt) = (
            t(&random(nv, 4, 1.0), [1, nv]),
            t(&random(nv, 5, 1.0), [1, nv]),
        );
        let [sr, sc] = p.state_shape();
        let state = t(&random(sr * sc, 6, 0.5), [sr, sc]);
        let run = |threads: usize| {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let (y, s) = pool.install(|| {
                b.gated_delta_net(&qkv, &a, &gb, &a_log, &dt, state.clone(), &p)
                    .unwrap()
            });
            let bits = |x: &CpuTensor| x.data().iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            (bits(&y), bits(&s))
        };
        let single = run(1);
        for threads in [2, 3, 8] {
            assert_eq!(run(threads), single, "{threads} threads");
        }
    }

    #[test]
    fn ring_attention_refuses_dropped_positions() {
        let b = CpuBackend;
        let mut cache = b.kv_cache_ring(1, 2, 4, 64).unwrap();
        let rows = b.tensor(&[0.5; 12], [6, 2]).unwrap();
        b.kv_append(&mut cache, &rows, &rows).unwrap();
        assert_eq!(b.kv_len(&cache), 6);
        let q = b.tensor(&[1.0; 12], [6, 2]).unwrap();
        let params = AttentionParams {
            num_heads: 1,
            num_kv_heads: 1,
            head_dim: 2,
            scale: 1.0,
            start_pos: 0,
            sliding_window: Some(2),
        };
        // Position 0 was overwritten: six queries cannot run at once.
        assert!(b.attention(&q, &cache, &params).is_err());
        let last = b.slice_rows(&q, 5, 1).unwrap();
        let params = AttentionParams {
            start_pos: 5,
            ..params
        };
        let y = b.attention(&last, &cache, &params).unwrap();
        assert_eq!(y.data(), [0.5, 0.5]);
    }
}
