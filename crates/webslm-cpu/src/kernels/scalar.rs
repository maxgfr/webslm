//! Portable reference kernels.
//!
//! These define the results: every SIMD kernel reproduces them bit for bit
//! (quantized panels and activation quantization always, f32 kernels in
//! deterministic tables). They are plain loops over lane arrays, which LLVM
//! vectorizes without reordering anything.

use webslm_core::quant::{BlockQ4_0, BlockQ8_0, QK};

use super::Kernels;
use super::act::{BlockQ8x, BlockQ14x, Q14_MAX, f16_to_f32, q14_digits};
use crate::isa::Isa;

/// The scalar table (fast and deterministic are the same: no FMA).
pub(crate) static KERNELS: Kernels = Kernels {
    isa: Isa::Scalar,
    fused: false,
    dot,
    axpy,
    quantize8,
    quantize14,
    f32_panel,
    q8_0: q8_0_panel,
    q4_0: q4_0_panel,
};

/// Lanes of f32 dot products.
pub const LANES: usize = 16;

/// Combines the 16 lanes of a dot product in the reference order.
#[inline(always)]
pub fn reduce16(l: &[f32; LANES]) -> f32 {
    let mut v8 = [0f32; 8];
    for i in 0..8 {
        v8[i] = l[i] + l[i + 8];
    }
    let v4 = [v8[0] + v8[4], v8[1] + v8[5], v8[2] + v8[6], v8[3] + v8[7]];
    (v4[0] + v4[2]) + (v4[1] + v4[3])
}

/// The `len % 16` trailing products, summed in order.
#[inline(always)]
pub fn tail_dot(a: &[f32], b: &[f32]) -> f32 {
    let mut t = 0f32;
    for (x, y) in a.iter().zip(b) {
        t += x * y;
    }
    t
}

/// f32 dot product in the reference order (unfused).
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = [0f32; LANES];
    let (ac, ar) = a.as_chunks::<LANES>();
    let (bc, br) = b.as_chunks::<LANES>();
    for (x, y) in ac.iter().zip(bc) {
        for i in 0..LANES {
            acc[i] += x[i] * y[i];
        }
    }
    reduce16(&acc) + tail_dot(ar, br)
}

/// `y[i] += a * x[i]` (unfused).
pub fn axpy(a: f32, x: &[f32], y: &mut [f32]) {
    for (o, &v) in y.iter_mut().zip(x) {
        *o += a * v;
    }
}

/// f32 matmul panel: one reference dot product per output.
pub fn f32_panel(w: &[f32], x: &[f32], k: usize, out: &mut [f32]) {
    let m = x.len() / k;
    for (wrow, o) in w.chunks_exact(k).zip(out.chunks_exact_mut(m)) {
        for (xrow, y) in x.chunks_exact(k).zip(o) {
            *y = dot(xrow, wrow);
        }
    }
}

/// Quantizes one block of 32 activations to 8 bits.
#[inline]
pub fn quantize8_block(xs: &[f32; QK]) -> BlockQ8x {
    let amax = xs.iter().fold(0f32, |m, v| m.max(v.abs()));
    let d = amax / 127.0;
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
    let mut block = BlockQ8x {
        d,
        sum: 0,
        qs: [0; QK],
    };
    for (q, &v) in block.qs.iter_mut().zip(xs) {
        // |v * id| <= 127 (up to rounding), so the cast never saturates.
        *q = (v * id).round_ties_even() as i8;
        block.sum += i32::from(*q);
    }
    block
}

/// Quantizes rows of activations to 8 bits (`x.len()` a multiple of
/// [`QK`]).
pub fn quantize8(x: &[f32], out: &mut [BlockQ8x]) {
    for (xs, block) in x.as_chunks::<QK>().0.iter().zip(out) {
        *block = quantize8_block(xs);
    }
}

/// Quantizes one block of 32 activations to 14 bits and their digits.
#[inline]
pub fn quantize14_block(xs: &[f32; QK]) -> BlockQ14x {
    let amax = xs.iter().fold(0f32, |m, v| m.max(v.abs()));
    let d = amax / Q14_MAX;
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
    let mut block = BlockQ14x {
        d,
        ..BlockQ14x::ZERO
    };
    for (j, &x) in xs.iter().enumerate() {
        // |x * id| <= 8191 (up to rounding), so the cast is exact.
        let v = (x * id).round_ties_even() as i32;
        let (hi, lo, uhi, ulo) = q14_digits(v);
        block.v[j] = v as i16;
        (block.hi[j], block.lo[j], block.uhi[j], block.ulo[j]) = (hi, lo, uhi, ulo);
    }
    block
}

/// Quantizes rows of activations to 14 bits (`x.len()` a multiple of
/// [`QK`]).
pub fn quantize14(x: &[f32], out: &mut [BlockQ14x]) {
    for (xs, block) in x.as_chunks::<QK>().0.iter().zip(out) {
        *block = quantize14_block(xs);
    }
}

/// Exact integer dot product of one Q8_0 block with 14-bit activations.
#[inline(always)]
pub fn isum_q8_0(w: &BlockQ8_0, x: &BlockQ14x) -> i32 {
    w.qs.iter()
        .zip(&x.v)
        .map(|(&a, &b)| i32::from(a) * i32::from(b))
        .sum()
}

/// Exact integer dot product of one Q4_0 block with 8-bit activations.
#[inline(always)]
pub fn isum_q4_0(w: &BlockQ4_0, x: &BlockQ8x) -> i32 {
    let (lo_x, hi_x) = x.qs.split_at(QK / 2);
    let mut sum = 0i32;
    for (j, &q) in w.qs.iter().enumerate() {
        sum += (i32::from(q & 0x0f) - 8) * i32::from(lo_x[j])
            + (i32::from(q >> 4) - 8) * i32::from(hi_x[j]);
    }
    sum
}

/// The reference quantized dot product of one weight row with one
/// activation row: `Σ_b (d_w · d_x) · isum`, in block order from 0.
#[inline(always)]
fn quant_dot<B, A>(
    w: &[B],
    x: &[A],
    scales: impl Fn(&B, &A) -> (u16, f32),
    isum: impl Fn(&B, &A) -> i32,
) -> f32 {
    let mut acc = 0f32;
    for (wb, xb) in w.iter().zip(x) {
        let (dw, dx) = scales(wb, xb);
        acc += (f16_to_f32(dw) * dx) * isum(wb, xb) as f32;
    }
    acc
}

/// Q8_0 matmul panel (14-bit activations).
pub fn q8_0_panel(w: &[BlockQ8_0], x: &[BlockQ14x], nb: usize, out: &mut [f32]) {
    let m = x.len() / nb;
    for (wrow, o) in w.chunks_exact(nb).zip(out.chunks_exact_mut(m)) {
        for (xrow, y) in x.chunks_exact(nb).zip(o) {
            *y = quant_dot(wrow, xrow, |w, x| (w.d, x.d), isum_q8_0);
        }
    }
}

/// Q4_0 matmul panel (8-bit activations).
pub fn q4_0_panel(w: &[BlockQ4_0], x: &[BlockQ8x], nb: usize, out: &mut [f32]) {
    let m = x.len() / nb;
    for (wrow, o) in w.chunks_exact(nb).zip(out.chunks_exact_mut(m)) {
        for (xrow, y) in x.chunks_exact(nb).zip(o) {
            *y = quant_dot(wrow, xrow, |w, x| (w.d, x.d), isum_q4_0);
        }
    }
}
