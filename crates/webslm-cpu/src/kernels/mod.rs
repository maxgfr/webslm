//! CPU kernels: a portable scalar reference and SIMD versions per
//! instruction set, gathered in one [`Kernels`] table per [`Isa`].
//!
//! # Dispatch
//!
//! [`Kernels::get`] returns the table of an instruction set, or `None` when
//! the CPU (natively: runtime detection) or the build (wasm32: compile-time
//! target features) does not support it. A table holds one function per
//! hot op: f32 dot product and `y += a·x` (attention), activation
//! quantization, and one matmul "panel" per weight format. Adding a weight
//! format means adding a panel field, its scalar reference in
//! [`scalar`], SIMD versions where they pay off, and one match arm in
//! [`matmul`].
//!
//! # Numerics and determinism
//!
//! Every kernel follows a fixed evaluation order that depends only on the
//! operand lengths, never on the thread count or on how a panel tiles its
//! work, so results are bit-identical for any number of threads.
//!
//! - **f32 dot products** (f32 weights, F16/BF16 weights converted to f32,
//!   attention scores) accumulate 16 lanes: lane `l` sums the products of
//!   indices `≡ l (mod 16)` in index order, the lanes are combined as
//!   `v8[i] = l[i] + l[i+8]`, `v4[i] = v8[i] + v8[i+4]`,
//!   `(v4[0] + v4[2]) + (v4[1] + v4[3])`, and the `len % 16` trailing
//!   products are summed in order and added last.
//! - **`y += a·x`** (attention values) updates each element independently.
//! - **Quantized weights**: activations are quantized once per matmul, in
//!   blocks of 32 with an f32 scale and rounding to nearest even, like
//!   ggml's `vec_dot_type`: to 14 bits for Q8_0 weights ([`BlockQ14x`]),
//!   to 8 bits for the 4-bit formats ([`BlockQ8x`], reordered as
//!   [`BlockQ8x16`] for `Q4_0_16`). Each weight block's integer dot product
//!   `isum` with the activations it covers is exact (no instruction set
//!   rounds or saturates in range), and an output is a sum over the
//!   activation blocks of a row, in order from `0.0`, of one term per
//!   activation block:
//!   - Q8_0 and Q4_0 (32 values): `(d_w · d_x) · f32(isum)`;
//!   - Q4_0_16, two 16-value blocks per activation block: `(d_0 · d_x) ·
//!     f32(isum_0) + (d_1 · d_x) · f32(isum_1)`;
//!   - Q4_1 (`x ≈ n · d + m`) and each 32-value sub-block of Q4_K (`x ≈ n
//!     · s + o` with `s = d · sc`, `o = -(dmin · mn)`, both exact):
//!     `(s · d_x) · f32(isum) + (o · d_x) · f32(Σ q_x)`, `isum` being over
//!     the unsigned nibbles `n`.
//!
//!   The two products of a term are added together before the running
//!   sum, which halves its chain of dependent additions.
//! - **Quantized weights, f32 activations** ([`Activations::F32`], see
//!   [`matmul_with`]): the f32 dot product above on the dequantized values.
//!   For decode, `Q8_0` blocks are dequantized in registers inside the f32
//!   tiles (`f32(q) · d`, exact); otherwise weight rows are dequantized
//!   to f32 a few at a time (pure element-wise Rust, no contraction: the
//!   same values on every target) and go through the f32 panel.
//!
//! In **deterministic** tables the f32 multiply-adds are an explicit
//! multiply then add (two roundings) on every instruction set, so every
//! table reproduces the scalar reference bit for bit, natively and in
//! wasm32. The **fast** tables use fused multiply-adds where the hardware
//! has them (NEON, AVX2 with FMA, relaxed SIMD), which changes the last bits
//! of f32 dot products; quantized panels and activation quantization are
//! bit-identical to the reference in both modes.
//!
//! Elementwise ops, norms, RoPE and softmax are scalar code without
//! contraction (Rust never fuses `a * b + c`), with `exp`, `sin` and `cos`
//! from the pure-Rust `libm` crate, so they match across targets too.

use webslm_core::quant::{BlockQ4_0, BlockQ4_0x16, BlockQ4_1, BlockQ4K, BlockQ8_0, QK, QK_K};
use webslm_core::{HostWeight, WeightData};
use webslm_ops::Activations;

use crate::isa::Isa;

pub(crate) mod act;
pub mod scalar;

#[cfg(target_arch = "aarch64")]
mod neon;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm;
#[cfg(target_arch = "x86_64")]
mod x86;

#[cfg(test)]
mod tests;

pub use act::{BlockQ8x, BlockQ8x16, BlockQ14x};

/// `out[r * m + i] = x_i · w_r` for every weight row `r` of `w` (`k` values
/// each) and activation row `i` of `x` (`m = x.len() / k` rows).
pub type F32Panel = fn(w: &[f32], x: &[f32], k: usize, out: &mut [f32]);

/// `out[r * m + i] = x_i · w_r` for every weight row `r` of `w` (blocks of
/// type `B`, `k` values per row) and f32 activation row `i` of `x`, the
/// weights dequantized in registers.
pub type DequantPanel<B> = fn(w: &[B], x: &[f32], k: usize, out: &mut [f32]);

/// `out[r * m + i] = x_i · w_r` for every weight row `r` of `w` and
/// quantized activation row `i` of `x` (`m = x.len() / nb` rows of `nb`
/// blocks of type `A`). Weight rows hold as many blocks of type `B` as
/// cover `nb` activation blocks: `nb` for 32-value blocks, `2 · nb` for
/// `Q4_0_16`, `nb / 8` for `Q4_K`.
pub type QuantPanel<B, A> = fn(w: &[B], x: &[A], nb: usize, out: &mut [f32]);

/// Quantizes rows of f32 activations (length a multiple of [`QK`]) into
/// blocks of type `A`.
pub type Quantize<A> = fn(x: &[f32], out: &mut [A]);

/// The kernels of one instruction set.
#[derive(Debug, Clone, Copy)]
pub struct Kernels {
    /// The instruction set these kernels use.
    pub isa: Isa,
    /// Whether f32 multiply-adds are fused (fast tables on FMA hardware).
    pub fused: bool,
    /// f32 dot product of two equally long slices.
    pub dot: fn(&[f32], &[f32]) -> f32,
    /// `y[i] += a * x[i]`.
    pub axpy: fn(a: f32, x: &[f32], y: &mut [f32]),
    /// 8-bit activation quantization.
    pub quantize8: Quantize<BlockQ8x>,
    /// 14-bit activation quantization.
    pub quantize14: Quantize<BlockQ14x>,
    /// Matmul against f32 weight rows.
    pub f32_panel: F32Panel,
    /// Matmul against Q8_0 weight rows (14-bit activations).
    pub q8_0: QuantPanel<BlockQ8_0, BlockQ14x>,
    /// Matmul against Q8_0 weight rows with f32 activations: the f32
    /// panel on the dequantized weights, bit for bit.
    pub q8_0_f32: DequantPanel<BlockQ8_0>,
    /// Matmul against Q4_0 weight rows (8-bit activations).
    pub q4_0: QuantPanel<BlockQ4_0, BlockQ8x>,
    /// Matmul against Q4_1 weight rows (8-bit activations).
    pub q4_1: QuantPanel<BlockQ4_1, BlockQ8x>,
    /// Matmul against Q4_K weight rows (8-bit activations).
    pub q4_k: QuantPanel<BlockQ4K, BlockQ8x>,
    /// Matmul against Q4_0_16 weight rows (8-bit activations, reordered).
    pub q4_0_16: QuantPanel<BlockQ4_0x16, BlockQ8x16>,
}

impl Kernels {
    /// The kernels of `isa`, deterministic or fast, or `None` when this CPU
    /// or build cannot run them.
    pub fn get(isa: Isa, deterministic: bool) -> Option<&'static Self> {
        if !isa.is_supported() {
            return None;
        }
        let table: Option<&'static Self> = match isa {
            Isa::Scalar => Some(&scalar::KERNELS),
            #[cfg(target_arch = "aarch64")]
            Isa::Neon | Isa::NeonDotprod | Isa::NeonI8mm => Some(neon::table(isa, deterministic)),
            #[cfg(target_arch = "x86_64")]
            Isa::Avx2 | Isa::AvxVnni | Isa::Avx512Vnni => Some(x86::table(isa, deterministic)),
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            Isa::Simd128 | Isa::RelaxedSimd => Some(wasm::table(isa, deterministic)),
            #[allow(unreachable_patterns)]
            _ => None,
        };
        debug_assert!(table.is_none_or(|t| t.isa == isa));
        table
    }
}

/// Dot product in the reference order (see the module documentation),
/// without fused multiply-adds.
#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    scalar::dot(a, b)
}

/// `y = x · Wᵀ`, `x: [m, k]`, `w: [n, k]`, `y: [m, n]`.
///
/// Weight rows are split across threads on native targets (see
/// [`crate::parallel`]); each output is computed whole by one thread, with
/// the same instructions whatever the split, so the result does not depend
/// on the thread count. For quantized weights the activations are quantized
/// once, before the split.
pub fn matmul(kernels: &Kernels, x: &[f32], m: usize, w: &HostWeight) -> Vec<f32> {
    matmul_with(kernels, Activations::Quantized, x, m, w)
}

/// [`matmul`] with the activation precision for block-quantized weights.
///
/// With [`Activations::F32`], `Q8_0` weights are dequantized in registers
/// for one or two activation rows ([`Kernels::q8_0_f32`]); otherwise weight
/// rows of every format are converted to f32 a few at a time (`d · q` for `Q8_0`, each value exactly as
/// [`HostWeight::dequantize_row`] gives it, the same on every target) and
/// multiplied with the f32 panel, in the f32 evaluation order: the result
/// is bit for bit the one f32 weights holding the dequantized values give,
/// with the same kernel table (so deterministic tables agree across
/// instruction sets here too).
pub fn matmul_with(
    kernels: &Kernels,
    activations: Activations,
    x: &[f32],
    m: usize,
    w: &HostWeight,
) -> Vec<f32> {
    let (n, k) = (w.rows, w.cols);
    debug_assert_eq!(x.len(), m * k);
    if m == 0 || n == 0 {
        return vec![0f32; m * n];
    }
    // Transposed result `[n, m]`: one weight row's outputs are contiguous,
    // so threads own disjoint ranges of weight rows.
    let mut yt = vec![0f32; n * m];
    match &w.data {
        WeightData::F32(values) => {
            crate::parallel::for_each_chunk(&mut yt, m, m * k, |first, out| {
                let rows = out.len() / m;
                (kernels.f32_panel)(&values[first * k..(first + rows) * k], x, k, out);
            });
        }
        WeightData::F16(_) | WeightData::BF16(_) => dequantized(kernels, w, x, m, &mut yt),
        // Decode: dequantized in registers. Prefill reuses each weight row
        // across many activation rows, so converting it once pays more.
        WeightData::Q8_0(blocks)
            if activations == Activations::F32 && m <= IN_REGISTERS_MAX_ROWS =>
        {
            let nb = k / QK;
            crate::parallel::for_each_chunk(&mut yt, m, m * k, |first, out| {
                let rows = out.len() / m;
                (kernels.q8_0_f32)(&blocks[first * nb..(first + rows) * nb], x, k, out);
            });
        }
        _ if activations == Activations::F32 => dequantized(kernels, w, x, m, &mut yt),
        WeightData::Q8_0(blocks) => {
            let xq = quantize(kernels.quantize14, BlockQ14x::ZERO, x, m, k);
            quantized(kernels.q8_0, blocks, &xq, 1, 1, m, k, &mut yt);
        }
        WeightData::Q4_0(blocks) => {
            let xq = quantize(kernels.quantize8, BlockQ8x::ZERO, x, m, k);
            quantized(kernels.q4_0, blocks, &xq, 1, 1, m, k, &mut yt);
        }
        WeightData::Q4_1(blocks) => {
            let xq = quantize(kernels.quantize8, BlockQ8x::ZERO, x, m, k);
            quantized(kernels.q4_1, blocks, &xq, 1, 1, m, k, &mut yt);
        }
        WeightData::Q4_K(blocks) => {
            let xq = quantize(kernels.quantize8, BlockQ8x::ZERO, x, m, k);
            quantized(kernels.q4_k, blocks, &xq, 1, QK_K / QK, m, k, &mut yt);
        }
        WeightData::Q4_0_16(blocks) => {
            let xq: Vec<BlockQ8x16> = quantize(kernels.quantize8, BlockQ8x::ZERO, x, m, k)
                .iter()
                .map(BlockQ8x16::from_q8x)
                .collect();
            quantized(kernels.q4_0_16, blocks, &xq, 2, 1, m, k, &mut yt);
        }
    }
    if m == 1 {
        return yt;
    }
    let mut y = vec![0f32; m * n];
    for (j, col) in yt.chunks_exact(m).enumerate() {
        for (i, &v) in col.iter().enumerate() {
            y[i * n + j] = v;
        }
    }
    y
}

/// Largest number of activation rows for which `Q8_0` weights meet f32
/// activations in registers ([`Kernels::q8_0_f32`]); larger matmuls
/// dequantize weight rows once into a scratch buffer. Both give the same
/// bits.
const IN_REGISTERS_MAX_ROWS: usize = 2;

/// The f32 panel over weight rows converted to f32 (exactly, by
/// [`HostWeight::dequantize_row`]) a bounded number at a time, into a
/// scratch buffer, per thread chunk of rows.
fn dequantized(kernels: &Kernels, w: &HostWeight, x: &[f32], m: usize, yt: &mut [f32]) {
    const ROWS: usize = 16;
    let k = w.cols;
    crate::parallel::for_each_chunk(yt, m, m * k, |first, out| {
        let mut scratch = vec![0f32; ROWS.min(out.len() / m) * k];
        for (c, part) in out.chunks_mut(ROWS * m).enumerate() {
            let rows = part.len() / m;
            let row0 = first + c * ROWS;
            for (r, dst) in scratch.chunks_exact_mut(k).take(rows).enumerate() {
                w.dequantize_row(row0 + r, dst);
            }
            (kernels.f32_panel)(&scratch[..rows * k], x, k, part);
        }
    });
}

/// A weight row of the f32 tiles: f32 values, or `Q8_0` blocks that the
/// tiles dequantize in registers, 16 values at a time (`f32(q) · d`, exact:
/// an f16 scale times an 8-bit integer fits in an f32 significand, so the
/// values are those of [`HostWeight::dequantize`]).
pub(crate) trait TileRow<'a>: Copy {
    /// Number of values.
    fn values(self) -> usize;
    /// The values from `from` on, as f32 (only f32 rows have any: the
    /// `len % 16` products the tiles add after their 16 lanes).
    fn tail(self, from: usize) -> &'a [f32];
}

impl<'a> TileRow<'a> for &'a [f32] {
    #[inline(always)]
    fn values(self) -> usize {
        self.len()
    }

    #[inline(always)]
    fn tail(self, from: usize) -> &'a [f32] {
        &self[from..]
    }
}

impl<'a> TileRow<'a> for &'a [BlockQ8_0] {
    #[inline(always)]
    fn values(self) -> usize {
        self.len() * QK
    }

    #[inline(always)]
    fn tail(self, _from: usize) -> &'a [f32] {
        &[]
    }
}

/// Register tiles of f32 dot products, implemented per instruction set,
/// for f32 weight rows and for `Q8_0` rows dequantized in registers (the
/// same instructions on the same values, so the same bits).
pub(crate) trait F32Tile<W> {
    /// `out[r][c] = w[r] · x[c]`, each in the reference order (see the
    /// module documentation).
    ///
    /// # Safety
    ///
    /// The CPU must support the implementation's instruction set, and every
    /// row must hold as many values as every slice of `x`.
    unsafe fn tile<const R: usize, const C: usize>(w: [W; R], x: [&[f32]; C]) -> [[f32; C]; R];
}

/// An f32 panel in tiles (see [`panel_tiled`]).
///
/// # Safety
///
/// The CPU must support the instruction set of `T`.
#[inline(always)]
pub(crate) unsafe fn f32_panel_tiled<T: for<'a> F32Tile<&'a [f32]>>(
    w: &[f32],
    x: &[f32],
    k: usize,
    out: &mut [f32],
) {
    // SAFETY: rows of `k` values; the caller guarantees the instruction set.
    unsafe { panel_tiled::<_, T>(w.len() / k, |r| &w[r * k..(r + 1) * k], x, k, out) }
}

/// A `Q8_0` panel against f32 activations, in tiles that dequantize the
/// weights in registers (see [`panel_tiled`]): the f32 panel of the same
/// table on the dequantized weights, bit for bit.
///
/// # Safety
///
/// The CPU must support the instruction set of `T`.
#[inline(always)]
pub(crate) unsafe fn q8_0_f32_panel_tiled<T: for<'a> F32Tile<&'a [BlockQ8_0]>>(
    w: &[BlockQ8_0],
    x: &[f32],
    k: usize,
    out: &mut [f32],
) {
    let nb = k / QK;
    // SAFETY: rows of `nb` blocks, `k` values; the caller guarantees the
    // instruction set.
    unsafe { panel_tiled::<_, T>(w.len() / nb, |r| &w[r * nb..(r + 1) * nb], x, k, out) }
}

/// A panel in 2×2 tiles, with 2×1, 1×2 and 1×1 tiles for odd rows, so
/// decode (`m = 1`) shares each activation load between two weight rows
/// and nothing is computed twice. `wr(r)` is weight row `r` of `rows`.
///
/// # Safety
///
/// As [`F32Tile::tile`]: every row from `wr` holds `k` values.
#[inline(always)]
unsafe fn panel_tiled<W, T: F32Tile<W>>(
    rows: usize,
    wr: impl Fn(usize) -> W,
    x: &[f32],
    k: usize,
    out: &mut [f32],
) {
    let m = x.len() / k;
    let xr = |i: usize| &x[i * k..(i + 1) * k];
    let mut r = 0;
    // SAFETY: every row slice holds `k` values; the caller guarantees the
    // instruction set.
    unsafe {
        while r + 2 <= rows {
            let mut i = 0;
            while i + 2 <= m {
                let y = T::tile([wr(r), wr(r + 1)], [xr(i), xr(i + 1)]);
                out[r * m + i] = y[0][0];
                out[r * m + i + 1] = y[0][1];
                out[(r + 1) * m + i] = y[1][0];
                out[(r + 1) * m + i + 1] = y[1][1];
                i += 2;
            }
            if i < m {
                let y = T::tile([wr(r), wr(r + 1)], [xr(i)]);
                out[r * m + i] = y[0][0];
                out[(r + 1) * m + i] = y[1][0];
            }
            r += 2;
        }
        if r < rows {
            let mut i = 0;
            while i + 2 <= m {
                let y = T::tile([wr(r)], [xr(i), xr(i + 1)]);
                out[r * m + i] = y[0][0];
                out[r * m + i + 1] = y[0][1];
                i += 2;
            }
            if i < m {
                out[r * m + i] = T::tile([wr(r)], [xr(i)])[0][0];
            }
        }
    }
}

/// Quantizes `m` rows of `k` activations once per matmul.
fn quantize<A: Copy>(quantize: Quantize<A>, zero: A, x: &[f32], m: usize, k: usize) -> Vec<A> {
    let mut xq = vec![zero; m * (k / QK)];
    quantize(x, &mut xq);
    xq
}

/// Runs `panel` over thread chunks of weight rows, against activations
/// quantized once. A weight row holds `k / QK * per / over` blocks (`per`
/// weight blocks per activation block, or one per `over` activation
/// blocks).
#[allow(clippy::too_many_arguments)]
fn quantized<B: Sync, A: Sync>(
    panel: QuantPanel<B, A>,
    blocks: &[B],
    xq: &[A],
    per: usize,
    over: usize,
    m: usize,
    k: usize,
    yt: &mut [f32],
) {
    let nb = k / QK;
    let row = nb * per / over;
    crate::parallel::for_each_chunk(yt, m, m * k, |first, out| {
        let rows = out.len() / m;
        panel(&blocks[first * row..(first + rows) * row], xq, nb, out);
    });
}

/// `x * sigmoid(x)`.
#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + libm::expf(-x))
}

/// In-place softmax of one row.
pub fn softmax_in_place(row: &mut [f32]) {
    let max = row.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
    let mut total = 0f32;
    for v in row.iter_mut() {
        *v = libm::expf(*v - max);
        total += *v;
    }
    let inv = 1.0 / total;
    for v in row.iter_mut() {
        *v *= inv;
    }
}

/// Sum of squares in f64, in a fixed order: eight lanes (lane `l` sums
/// indices `≡ l (mod 8)`), combined pairwise, then the trailing values in
/// order. Each square of an f32 is exact in f64, so only the additions
/// round; LLVM vectorizes the lanes on every target without changing
/// their order.
pub fn sum_squares(x: &[f32]) -> f64 {
    let mut acc = [0f64; 8];
    let (chunks, tail) = x.as_chunks::<8>();
    for c in chunks {
        for (a, &v) in acc.iter_mut().zip(c) {
            let v = f64::from(v);
            *a += v * v;
        }
    }
    let mut total =
        ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]));
    for &v in tail {
        let v = f64::from(v);
        total += v * v;
    }
    total
}
