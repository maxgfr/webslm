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
//!   `v8[i] = l[i] + l[i+8]`, `v4[i] = v8[i] + v8[i+4]`, `(v4[0] + v4[2]) +
//!   (v4[1] + v4[3])`, and the `len % 16` trailing products are summed in
//!   order and added last.
//! - **f32 matmuls of [`GEMM_MIN_ROWS`] activation rows or more** (prefill,
//!   encoders, and the scores and outputs of encoder attention without a
//!   window) run on the register tiles of [`gemm`], in that same order: an
//!   output has the same bits whatever the number of activation rows (a
//!   prefill and the same positions decoded one at a time agree), the
//!   tiles or the thread count. Their weight rows are in the lane layout
//!   ([`interleave_lanes`], how f32 weights are stored at upload:
//!   [`LaneWeight`]); the decode tiles read that layout too, against
//!   activations rearranged the same way, and combine the lanes in the same
//!   tree.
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
//!
//!   Weights repacked into panels of interleaved rows ([`packed`]: `Q8_0`,
//!   `Q4_0` and `Q4_0_16` on NEON `dotprod`/`i8mm` and x86) give the same
//!   terms in the same order, so the same bits.
//! - **Quantized weights, f32 activations** ([`Activations::F32`], see
//!   [`matmul_with`]): the f32 dot product above on the dequantized values.
//!   For decode, `Q8_0` blocks are dequantized in registers inside the f32
//!   tiles (`f32(q) · d`, exact); otherwise weight rows are dequantized
//!   to f32 a few at a time (pure element-wise Rust, no contraction: the
//!   same values on every target) and go through the f32 panel, or the
//!   f32 GEMM from [`GEMM_MIN_ROWS`] rows.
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
//! contraction (Rust never fuses `a * b + c`), with `sin`, `cos` and the
//! remaining `exp` calls from the pure-Rust `libm` crate, and SiLU,
//! softmax and both GELUs on [`exp`]'s polynomial (plain IEEE arithmetic
//! without branches, which vectorizes), so they match across targets too.

use webslm_core::quant::{BlockQ4_0, BlockQ4_0x16, BlockQ4_1, BlockQ4K, BlockQ8_0, QK, QK_K};
use webslm_core::{HostWeight, WeightData};
use webslm_ops::Activations;

use crate::isa::Isa;

pub(crate) mod act;
pub mod gemm;
pub mod packed;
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
pub use gemm::{
    F32Gemm, GEMM_MIN_ROWS, GEMM_PANEL, GemmRows, LaneWeight, copy_interleaved, gemm_slot,
    interleave_lanes, lane_slot,
};
pub use packed::{
    BlockQ4_0_16x4, BlockQ4_0_16x8, BlockQ4_0x4, BlockQ4_0x8, BlockQ8_0x4, BlockQ8_0x8, BlockQ8h,
    BlockQ14s, PackedData, PackedOut, PackedPanel, PackedWeight, Packing, Pair8, Pair14,
};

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
    /// Matmul against f32 weight rows (decode: fewer than
    /// [`GEMM_MIN_ROWS`] activation rows; attention scores).
    pub f32_panel: F32Panel,
    /// [`Kernels::f32_panel`] with the weight rows and the activation rows
    /// in the lane layout ([`interleave_lanes`]): the same results, bit for
    /// bit, as the plain rows give.
    pub f32_lanes: F32Panel,
    /// Matmul against f32 weight rows in the lane layout, [`GEMM_MIN_ROWS`]
    /// activation rows or more (see [`gemm`]).
    pub f32_gemm: F32Gemm,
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
    /// The layout this table wants `Q4_0` and `Q8_0` weights repacked into
    /// when they are uploaded ([`PackedWeight`]), if any.
    pub packing: Option<Packing>,
    /// Matmul against packed `Q4_0` panels of four rows.
    pub q4_0x4: PackedPanel<BlockQ4_0x4, Pair8>,
    /// Matmul against packed `Q8_0` panels of four rows.
    pub q8_0x4: PackedPanel<BlockQ8_0x4, Pair14>,
    /// Matmul against packed `Q4_0` panels of eight rows.
    pub q4_0x8: PackedPanel<BlockQ4_0x8, BlockQ8x>,
    /// Matmul against packed `Q8_0` panels of eight rows.
    pub q8_0x8: PackedPanel<BlockQ8_0x8, BlockQ14s>,
    /// Matmul against packed `Q4_0_16` panels of four rows.
    pub q4_0_16x4: PackedPanel<BlockQ4_0_16x4, Pair8>,
    /// Matmul against packed `Q4_0_16` panels of eight rows.
    pub q4_0_16x8: PackedPanel<BlockQ4_0_16x8, BlockQ8h>,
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
    let mut y = vec![0f32; m * n];
    if m == 0 || n == 0 {
        return y;
    }
    match &w.data {
        // The GEMM reads the lane layout: rows rearranged a few at a time.
        WeightData::F32(values) if m >= GEMM_MIN_ROWS => {
            let row = |r: usize, dst: &mut [f32]| dst.copy_from_slice(&values[r * k..(r + 1) * k]);
            dequantized(kernels, k, &row, x, m, &mut y);
        }
        WeightData::F32(values) => {
            rows_by_chunk(&mut y, m, n, m * k, |first, rows, out| {
                (kernels.f32_panel)(&values[first * k..(first + rows) * k], x, k, out);
            });
        }
        WeightData::F16(_) | WeightData::BF16(_) => {
            dequantized(kernels, k, &|r, dst| w.dequantize_row(r, dst), x, m, &mut y);
        }
        // Decode: dequantized in registers. Prefill reuses each weight row
        // across many activation rows, so converting it once pays more.
        WeightData::Q8_0(blocks)
            if activations == Activations::F32 && m <= IN_REGISTERS_MAX_ROWS =>
        {
            let nb = k / QK;
            rows_by_chunk(&mut y, m, n, m * k, |first, rows, out| {
                (kernels.q8_0_f32)(&blocks[first * nb..(first + rows) * nb], x, k, out);
            });
        }
        _ if activations == Activations::F32 => {
            dequantized(kernels, k, &|r, dst| w.dequantize_row(r, dst), x, m, &mut y);
        }
        WeightData::Q8_0(blocks) => {
            let xq = quantize(kernels.quantize14, BlockQ14x::ZERO, x, m, k);
            quantized(kernels.q8_0, blocks, &xq, 1, 1, m, k, &mut y);
        }
        WeightData::Q4_0(blocks) => {
            let xq = quantize(kernels.quantize8, BlockQ8x::ZERO, x, m, k);
            quantized(kernels.q4_0, blocks, &xq, 1, 1, m, k, &mut y);
        }
        WeightData::Q4_1(blocks) => {
            let xq = quantize(kernels.quantize8, BlockQ8x::ZERO, x, m, k);
            quantized(kernels.q4_1, blocks, &xq, 1, 1, m, k, &mut y);
        }
        WeightData::Q4_K(blocks) => {
            let xq = quantize(kernels.quantize8, BlockQ8x::ZERO, x, m, k);
            quantized(kernels.q4_k, blocks, &xq, 1, QK_K / QK, m, k, &mut y);
        }
        WeightData::Q4_0_16(blocks) => {
            let xq: Vec<BlockQ8x16> = quantize(kernels.quantize8, BlockQ8x::ZERO, x, m, k)
                .iter()
                .map(BlockQ8x16::from_q8x)
                .collect();
            quantized(kernels.q4_0_16, blocks, &xq, 2, 1, m, k, &mut y);
        }
    }
    y
}

/// `y = x · Wᵀ` against an f32 weight in the lane layout ([`LaneWeight`]):
/// the same results as [`matmul_with`] on the weight before it was
/// rearranged, bit for bit, with the same table.
pub fn matmul_lanes(kernels: &Kernels, x: &[f32], m: usize, w: &LaneWeight) -> Vec<f32> {
    let (n, k) = (w.rows, w.cols);
    debug_assert_eq!(x.len(), m * k);
    let mut y = vec![0f32; m * n];
    if m == 0 || n == 0 {
        return y;
    }
    let values = w.data();
    if m >= GEMM_MIN_ROWS {
        let xp = GemmRows::pack(x, m, k);
        run_gemm(n, m * k, &mut y, |first, rows, out| {
            (kernels.f32_gemm)(&values[first * k..(first + rows) * k], k, &xp, out);
        });
    } else {
        let mut xl = vec![0f32; m * k];
        if k > 0 {
            for (src, dst) in x.chunks_exact(k).zip(xl.chunks_exact_mut(k)) {
                copy_interleaved(src, dst);
            }
        }
        rows_by_chunk(&mut y, m, n, m * k, |first, rows, out| {
            (kernels.f32_lanes)(&values[first * k..(first + rows) * k], &xl, k, out);
        });
    }
    y
}

/// `y = x · Wᵀ` against a packed weight ([`PackedWeight`]): the same
/// results as [`matmul_with`] on the weight before packing, bit for bit,
/// with the panels of `kernels` (every table has all of them).
pub fn matmul_packed(
    kernels: &Kernels,
    activations: Activations,
    x: &[f32],
    m: usize,
    w: &PackedWeight,
) -> Vec<f32> {
    let (n, k) = (w.rows, w.cols);
    debug_assert_eq!(x.len(), m * k);
    let mut y = vec![0f32; m * n];
    if m == 0 || n == 0 {
        return y;
    }
    if activations == Activations::F32 {
        dequantized(kernels, k, &|r, dst| w.dequantize_row(r, dst), x, m, &mut y);
        return y;
    }
    let nb = k / QK;
    match &w.data {
        PackedData::Q4_0x4(blocks) => {
            let xq = quantize(kernels.quantize8, BlockQ8x::ZERO, x, m, k);
            let xp = packed::pairs8(&xq, nb);
            run_packed(kernels.q4_0x4, blocks, &xp, nb, 4, m, n, &mut y);
        }
        PackedData::Q8_0x4(blocks) => {
            let xq = quantize(kernels.quantize14, BlockQ14x::ZERO, x, m, k);
            let xp = packed::pairs14(&xq, nb);
            run_packed(kernels.q8_0x4, blocks, &xp, nb, 4, m, n, &mut y);
        }
        PackedData::Q4_0x8(blocks) => {
            let xq = quantize(kernels.quantize8, BlockQ8x::ZERO, x, m, k);
            run_packed(kernels.q4_0x8, blocks, &xq, nb, 8, m, n, &mut y);
        }
        PackedData::Q8_0x8(blocks) => {
            let xq = quantize(kernels.quantize14, BlockQ14x::ZERO, x, m, k);
            let xs = packed::q14s(&xq);
            run_packed(kernels.q8_0x8, blocks, &xs, nb, 8, m, n, &mut y);
        }
        PackedData::Q4_0_16x4(blocks) => {
            let xq = quantize(kernels.quantize8, BlockQ8x::ZERO, x, m, k);
            let xp = packed::pairs8(&xq, nb);
            run_packed(kernels.q4_0_16x4, blocks, &xp, nb, 4, m, n, &mut y);
        }
        PackedData::Q4_0_16x8(blocks) => {
            let xq = quantize(kernels.quantize8, BlockQ8x::ZERO, x, m, k);
            let xh = packed::q8h(&xq);
            run_packed(kernels.q4_0_16x8, blocks, &xh, nb, 8, m, n, &mut y);
        }
    }
    y
}

/// Runs `panel` over thread chunks of panels (`rows` weight rows each),
/// writing `y: [m, n]` in place.
#[allow(clippy::too_many_arguments)]
fn run_packed<W: Sync, A: Sync>(
    panel: PackedPanel<W, A>,
    w: &[W],
    x: &[A],
    nb: usize,
    rows: usize,
    m: usize,
    n: usize,
    y: &mut [f32],
) {
    debug_assert_eq!(y.len(), m * n);
    let panels = w.len() / nb;
    let ptr = crate::parallel::SendPtr::new(y.as_mut_ptr());
    crate::parallel::for_each_range(panels, rows * m * nb * QK, |range| {
        let row0 = range.start * rows;
        let end = (range.end * rows).min(n);
        // SAFETY: `y` holds `m · n` values and outlives the parallel loop;
        // chunks own disjoint ranges of panels, so of weight rows.
        let out = unsafe { PackedOut::new(ptr.get(), n, m, row0, end - row0) };
        panel(&w[range.start * nb..range.end * nb], x, nb, out);
    });
}

/// Calls `f(first, rows, out)` on thread chunks of weight rows, `out`
/// writing their outputs straight into `y: [m, n]`.
fn run_gemm(
    n: usize,
    work_per_row: usize,
    y: &mut [f32],
    f: impl Fn(usize, usize, PackedOut<'_>) + Sync + Send,
) {
    let m = y.len() / n;
    let ptr = crate::parallel::SendPtr::new(y.as_mut_ptr());
    crate::parallel::for_each_range(n, work_per_row, |range| {
        // SAFETY: `y` holds `m · n` values and outlives the parallel loop;
        // chunks own disjoint ranges of weight rows.
        let out = unsafe { PackedOut::new(ptr.get(), n, m, range.start, range.len()) };
        f(range.start, range.len(), out);
    });
}

/// Calls `f(first, rows, out)` on thread chunks of weight rows, `out` being
/// the chunk's outputs `[rows, m]` (one weight row's outputs contiguous),
/// and stores them into `y: [m, n]`.
fn rows_by_chunk(
    y: &mut [f32],
    m: usize,
    n: usize,
    work_per_row: usize,
    f: impl Fn(usize, usize, &mut [f32]) + Sync + Send,
) {
    if m == 1 {
        crate::parallel::for_each_chunk(y, 1, work_per_row, |first, out| {
            f(first, out.len(), out);
        });
        return;
    }
    let ptr = crate::parallel::SendPtr::new(y.as_mut_ptr());
    crate::parallel::for_each_range(n, work_per_row, |range| {
        let rows = range.len();
        let mut out = vec![0f32; rows * m];
        f(range.start, rows, &mut out);
        for (r, col) in out.chunks_exact(m).enumerate() {
            for (i, &v) in col.iter().enumerate() {
                // SAFETY: `y` holds `m · n` values and outlives the loop;
                // this chunk owns weight rows `range`.
                unsafe { *ptr.get().add(i * n + range.start + r) = v };
            }
        }
    });
}

/// Largest number of activation rows for which `Q8_0` weights meet f32
/// activations in registers ([`Kernels::q8_0_f32`]); larger matmuls
/// dequantize weight rows once into a scratch buffer. Both give the same
/// bits.
const IN_REGISTERS_MAX_ROWS: usize = 2;

/// The f32 panel over weight rows converted to f32 (exactly, by `row`:
/// [`HostWeight::dequantize_row`] or [`PackedWeight::dequantize_row`]) a
/// bounded number at a time, into a scratch buffer, per thread chunk of
/// rows (rearranged into the lane layout for the GEMM).
fn dequantized(
    kernels: &Kernels,
    k: usize,
    row: &(dyn Fn(usize, &mut [f32]) + Sync),
    x: &[f32],
    m: usize,
    y: &mut [f32],
) {
    const ROWS: usize = 16;
    let n = y.len() / m;
    if m >= GEMM_MIN_ROWS {
        let xp = GemmRows::pack(x, m, k);
        run_gemm(n, m * k, y, |first, rows, mut out| {
            let mut scratch = vec![0f32; ROWS.min(rows) * k];
            for row0 in (0..rows).step_by(ROWS) {
                let count = (rows - row0).min(ROWS);
                for (r, dst) in scratch.chunks_exact_mut(k).take(count).enumerate() {
                    row(first + row0 + r, dst);
                    interleave_lanes(dst);
                }
                (kernels.f32_gemm)(&scratch[..count * k], k, &xp, out.offset(row0, count));
            }
        });
        return;
    }
    rows_by_chunk(y, m, n, m * k, |first, rows, out| {
        let mut scratch = vec![0f32; ROWS.min(rows) * k];
        for (c, part) in out.chunks_mut(ROWS * m).enumerate() {
            let count = part.len() / m;
            let row0 = first + c * ROWS;
            for (r, dst) in scratch.chunks_exact_mut(k).take(count).enumerate() {
                row(row0 + r, dst);
            }
            (kernels.f32_panel)(&scratch[..count * k], x, k, part);
        }
    });
}

/// A weight row of the f32 tiles: f32 values, or `Q8_0` blocks that the
/// tiles dequantize in registers, 16 values at a time (`f32(q) · d`, exact:
/// an f16 scale times an 8-bit integer fits in an f32 significand, so the
/// values are those of [`HostWeight::dequantize`]).
pub(crate) trait TileRow<'a>: Copy {
    /// Whether the row (and the activation rows it meets) are in the lane
    /// layout ([`interleave_lanes`]): the tiles then sum each 16-value
    /// chunk's values in the lanes of that layout, and combine them as the
    /// lanes they hold ([`scalar::reduce16_lanes`]).
    const LANES: bool = false;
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

/// An f32 weight row in the lane layout ([`interleave_lanes`]).
#[derive(Debug, Clone, Copy)]
pub(crate) struct LaneRow<'a>(pub &'a [f32]);

impl<'a> TileRow<'a> for LaneRow<'a> {
    const LANES: bool = true;

    #[inline(always)]
    fn values(self) -> usize {
        self.0.len()
    }

    #[inline(always)]
    fn tail(self, from: usize) -> &'a [f32] {
        &self.0[from..]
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

/// An f32 panel in tiles on weight and activation rows in the lane layout
/// (see [`panel_tiled`]).
///
/// # Safety
///
/// The CPU must support the instruction set of `T`.
#[inline(always)]
pub(crate) unsafe fn f32_lanes_tiled<T: for<'a> F32Tile<LaneRow<'a>>>(
    w: &[f32],
    x: &[f32],
    k: usize,
    out: &mut [f32],
) {
    // SAFETY: rows of `k` values; the caller guarantees the instruction set.
    unsafe { panel_tiled::<_, T>(w.len() / k, |r| LaneRow(&w[r * k..(r + 1) * k]), x, k, out) }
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

/// Quantizes `m` rows of `k` activations once per matmul (rows split across
/// threads when there are many).
fn quantize<A: Copy + Send>(
    quantize: Quantize<A>,
    zero: A,
    x: &[f32],
    m: usize,
    k: usize,
) -> Vec<A> {
    let nb = k / QK;
    let mut xq = vec![zero; m * nb];
    crate::parallel::for_each_chunk(&mut xq, nb, 4 * k, |first, out| {
        let rows = out.len() / nb;
        quantize(&x[first * k..(first + rows) * k], out);
    });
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
    y: &mut [f32],
) {
    let nb = k / QK;
    let row = nb * per / over;
    let n = y.len() / m;
    rows_by_chunk(y, m, n, m * k, |first, rows, out| {
        panel(&blocks[first * row..(first + rows) * row], xq, nb, out);
    });
}

/// `e^x` in plain f32 arithmetic: Cephes' `expf` (range reduction by
/// `ln 2` in two parts, a degree-5 polynomial, then the power of two in the
/// exponent bits), within about 1 ulp of the exact value. Every operation
/// is a correctly rounded IEEE one (no fused multiply-add, no libm call,
/// the rounding to an integer done by adding `1.5 · 2^23`), so every target
/// gives the same bits, and loops over it vectorize. `0` below `-87.33`
/// (where `e^x` leaves the normal range), `+∞` above `88.37`.
#[inline(always)]
pub fn exp(x: f32) -> f32 {
    const LO: f32 = -87.336_55;
    const HI: f32 = 88.376_26;
    let e = exp_in_range(x.clamp(LO, HI));
    if (LO..=HI).contains(&x) {
        e
    } else if x < LO {
        0.0
    } else if x > HI {
        f32::INFINITY
    } else {
        x // NaN
    }
}

/// [`exp`] without its handling of the ends of the range: `x` must be a
/// number within `[-87.33, 88.37]`.
#[inline(always)]
fn exp_in_range(x: f32) -> f32 {
    const LOG2E: f32 = std::f32::consts::LOG2_E;
    const ROUND: f32 = 12_582_912.0;
    const LN2_HI: f32 = 0.693_359_4;
    const LN2_LO: f32 = -2.121_944_4e-4;
    let n = (x * LOG2E + ROUND) - ROUND;
    let r = (x - n * LN2_HI) - n * LN2_LO;
    let z = r * r;
    let mut p = 1.987_569_1e-4_f32;
    p = p * r + 1.398_199_9e-3;
    p = p * r + 8.333_452e-3;
    p = p * r + 4.166_579_6e-2;
    p = p * r + 1.666_666_5e-1;
    p = p * r + 0.5;
    let y = (p * z + r) + 1.0;
    // `n` is an integer in [-126, 127]: 2^n is exact.
    let scale = f32::from_bits(((n as i32 + 127) as u32) << 23);
    y * scale
}

/// The exact GELU, `x Φ(x)` (`Φ` the normal distribution function, `0.5
/// (1 + erf(x / √2))`), in plain f32 arithmetic. With `z = |x| / √2`, the
/// tail `Φ(-|x|) = erfc(z) / 2` is `e^(-z²) P(z) / Q(z) / 2` (on [`exp`]'s
/// polynomial; `P` and `Q` of degree 3 fitted, minimax, to `erfc(z)
/// e^(z²)` on `[0, 3.925]`: within 2e-8 of `erfc` in exact arithmetic),
/// `0` from `z = 3.925` on, and `Φ(x)` is the tail for negative `x`, `1 −`
/// the tail otherwise: no cancellation on either side. Within 1e-7 · (1 +
/// |x|) of the exact value (`gelu_stays_within_its_bounds`), the same bits
/// on every target: every operation is a correctly rounded IEEE one and
/// both sides are computed then selected, without a branch, so loops over
/// it vectorize.
#[inline(always)]
pub fn gelu_erf(x: f32) -> f32 {
    const LIMIT: f32 = 3.925;
    let z = x * std::f32::consts::FRAC_1_SQRT_2;
    // Comparisons rather than `abs`/`min`: NaN passes through every select,
    // and the selects vectorize on every target.
    let az = if z < 0.0 { -z } else { z };
    let zc = if az > LIMIT { LIMIT } else { az };
    let mut p = -8.321_454e-4_f32;
    p = p * zc + 1.389_912_8e-1;
    p = p * zc + 5.219_419e-1;
    p = p * zc + 1.0;
    let mut q = 2.310_557_4e-1_f32;
    q = q * zc + 1.001_139_6;
    q = q * zc + 1.650_323_4;
    q = q * zc + 1.0;
    let tail = 0.5 * (exp_in_range(-(zc * zc)) * (p / q));
    let tail = if az >= LIMIT { 0.0 } else { tail };
    x * if z < 0.0 { tail } else { 1.0 - tail }
}

/// The tanh GELU, `0.5 x (1 + tanh(u))` with `u = √(2/π) (x + 0.044715
/// x³)`, computed as `x / (1 + e^(-2u))` (the same function: `(1 +
/// tanh(u)) / 2 = σ(2u)`) on [`exp`]: within 1e-7 · (1 + |x|) of the exact
/// value, and 1e-6 relative to it for `x ≥ -3` (where `libm`'s `1 +
/// tanhf(u)` cancels, this form does not); the same bits on every target.
#[inline(always)]
pub fn gelu_tanh(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    let inner = SQRT_2_OVER_PI * (x + 0.044_715 * x * x * x);
    x / (1.0 + exp(-2.0 * inner))
}

/// GELU of one value, [`gelu_erf`] or [`gelu_tanh`].
#[inline]
pub fn gelu(x: f32, kind: webslm_ops::Gelu) -> f32 {
    match kind {
        webslm_ops::Gelu::Erf => gelu_erf(x),
        webslm_ops::Gelu::Tanh => gelu_tanh(x),
    }
}

/// [`gelu`] of every value of `values` into `out` (its length; one loop
/// per kind, so it vectorizes).
pub(crate) fn gelu_to(
    values: &[f32],
    out: &mut [std::mem::MaybeUninit<f32>],
    kind: webslm_ops::Gelu,
) {
    let pairs = out.iter_mut().zip(values);
    match kind {
        webslm_ops::Gelu::Erf => pairs.for_each(|(o, &v)| {
            o.write(gelu_erf(v));
        }),
        webslm_ops::Gelu::Tanh => pairs.for_each(|(o, &v)| {
            o.write(gelu_tanh(v));
        }),
    }
}

/// [`gelu`] of every value in place (one loop per kind, so it vectorizes).
pub fn gelu_in_place(values: &mut [f32], kind: webslm_ops::Gelu) {
    match kind {
        webslm_ops::Gelu::Erf => values.iter_mut().for_each(|v| *v = gelu_erf(*v)),
        webslm_ops::Gelu::Tanh => values.iter_mut().for_each(|v| *v = gelu_tanh(*v)),
    }
}

/// `x * sigmoid(x)`.
#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + exp(-x))
}

/// In-place softmax of one row.
pub fn softmax_in_place(row: &mut [f32]) {
    let max = row.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
    for v in row.iter_mut() {
        *v = exp(*v - max);
    }
    let mut total = 0f32;
    for &v in row.iter() {
        total += v;
    }
    let inv = 1.0 / total;
    for v in row.iter_mut() {
        *v *= inv;
    }
}

/// Sum in f64, in a fixed order: eight lanes (lane `l` sums indices `≡ l
/// (mod 8)`), combined pairwise, then the trailing values in order. Every
/// f32 is exact in f64, so only the additions round; LLVM vectorizes the
/// lanes on every target without changing their order.
pub fn sum_f64(x: &[f32]) -> f64 {
    let mut acc = [0f64; 8];
    let (chunks, tail) = x.as_chunks::<8>();
    for c in chunks {
        for (a, &v) in acc.iter_mut().zip(c) {
            *a += f64::from(v);
        }
    }
    let mut total =
        ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]));
    for &v in tail {
        total += f64::from(v);
    }
    total
}

/// `Σ (x - mean)²` in f64, in the order of [`sum_f64`].
pub fn sum_squares_from(x: &[f32], mean: f64) -> f64 {
    let mut acc = [0f64; 8];
    let (chunks, tail) = x.as_chunks::<8>();
    for c in chunks {
        for (a, &v) in acc.iter_mut().zip(c) {
            let d = f64::from(v) - mean;
            *a += d * d;
        }
    }
    let mut total =
        ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]));
    for &v in tail {
        let d = f64::from(v) - mean;
        total += d * d;
    }
    total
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
