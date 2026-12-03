//! Portable reference kernels.
//!
//! These define the results: every SIMD kernel reproduces them bit for bit
//! (quantized panels and activation quantization always, f32 kernels in
//! deterministic tables). They are plain loops over lane arrays, which LLVM
//! vectorizes without reordering anything.

use webslm_core::quant::{
    BlockQ4_0, BlockQ4_0x16, BlockQ4_1, BlockQ4K, BlockQ8_0, QK, QK_K, q4k_scale_min,
};

use super::Kernels;
use super::act::{BlockQ8x, BlockQ8x16, BlockQ14x, Q14_MAX, f16_to_f32, q14_digits};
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
    f32_lanes: f32_lanes_panel,
    f32_gemm: super::gemm::f32_gemm,
    q8_0: q8_0_panel,
    q8_0_f32: q8_0_f32_panel,
    q4_0: q4_0_panel,
    q4_1: q4_1_panel,
    q4_k: q4_k_panel,
    q4_0_16: q4_0_16_panel,
    packing: None,
    q4_0x4: super::packed::q4_0x4_panel,
    q8_0x4: super::packed::q8_0x4_panel,
    q4_0x8: super::packed::q4_0x8_panel,
    q8_0x8: super::packed::q8_0x8_panel,
    q4_0_16x4: super::packed::q4_0_16x4_panel,
    q4_0_16x8: super::packed::q4_0_16x8_panel,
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

/// [`reduce16`] of the 16 sums of a dot product taken in the lane layout
/// (see `super::interleave_lanes`): `p[4q + t]` holds lane `4t + q`.
#[inline(always)]
pub fn reduce16_lanes(p: &[f32; LANES]) -> f32 {
    reduce16(&std::array::from_fn(|l| p[l % 4 * 4 + l / 4]))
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

/// [`f32_panel`] on weight and activation rows in the lane layout (see
/// `super::interleave_lanes`): the same results, bit for bit.
pub fn f32_lanes_panel(w: &[f32], x: &[f32], k: usize, out: &mut [f32]) {
    let m = x.len() / k;
    for (wrow, o) in w.chunks_exact(k).zip(out.chunks_exact_mut(m)) {
        for (xrow, y) in x.chunks_exact(k).zip(o) {
            let mut acc = [0f32; LANES];
            let (wc, wr) = wrow.as_chunks::<LANES>();
            let (xc, xr) = xrow.as_chunks::<LANES>();
            for (a, b) in xc.iter().zip(wc) {
                for i in 0..LANES {
                    acc[i] += a[i] * b[i];
                }
            }
            *y = reduce16_lanes(&acc) + tail_dot(xr, wr);
        }
    }
}

/// `Q8_0` matmul panel against f32 activations: the reference [`dot`] of
/// each activation row with the dequantized weight row (`f32(q) · d`,
/// exact), 16 values at a time.
pub fn q8_0_f32_panel(w: &[BlockQ8_0], x: &[f32], k: usize, out: &mut [f32]) {
    let m = x.len() / k;
    let nb = k / QK;
    for (wrow, o) in w.chunks_exact(nb).zip(out.chunks_exact_mut(m)) {
        for (xrow, y) in x.chunks_exact(k).zip(o) {
            let mut acc = [0f32; LANES];
            for (b, xs) in wrow.iter().zip(xrow.as_chunks::<QK>().0) {
                let d = f16_to_f32(b.d);
                for (qs, xs) in
                    b.qs.as_chunks::<LANES>()
                        .0
                        .iter()
                        .zip(xs.as_chunks::<LANES>().0)
                {
                    for l in 0..LANES {
                        acc[l] += xs[l] * (f32::from(qs[l]) * d);
                    }
                }
            }
            // The (empty) tail, as [`dot`] adds it.
            *y = reduce16(&acc) + tail_dot(&[], &[]);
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

/// Exact integer dot product of `Q4_0_16` block `h` (0 or 1) of the pair
/// covering an activation block with its 16 activations (see
/// [`BlockQ8x16`] for their order).
#[inline(always)]
pub fn isum_q4_0_16(w: &BlockQ4_0x16, x: &BlockQ8x16, h: usize) -> i32 {
    let lo = &x.qs[8 * h..8 * h + 8];
    let hi = &x.qs[16 + 8 * h..24 + 8 * h];
    let mut sum = 0i32;
    for (j, &q) in w.qs.iter().enumerate() {
        sum += (i32::from(q & 0x0f) - 8) * i32::from(lo[j])
            + (i32::from(q >> 4) - 8) * i32::from(hi[j]);
    }
    sum
}

/// Q4_0_16 matmul panel (8-bit activations, reordered): weight rows hold
/// `2 · nb` blocks; blocks `2b` and `2b + 1` against activation block `b`
/// add `(d_0 · d_x) · isum_0 + (d_1 · d_x) · isum_1` to the running sum
/// (the two products added together first).
pub fn q4_0_16_panel(w: &[BlockQ4_0x16], x: &[BlockQ8x16], nb: usize, out: &mut [f32]) {
    let m = x.len() / nb;
    for (wrow, o) in w.chunks_exact(2 * nb).zip(out.chunks_exact_mut(m)) {
        for (xrow, y) in x.chunks_exact(nb).zip(o) {
            let mut acc = 0f32;
            for ([w0, w1], xb) in wrow.as_chunks::<2>().0.iter().zip(xrow) {
                let t0 = (f16_to_f32(w0.d) * xb.d) * isum_q4_0_16(w0, xb, 0) as f32;
                let t1 = (f16_to_f32(w1.d) * xb.d) * isum_q4_0_16(w1, xb, 1) as f32;
                acc += t0 + t1;
            }
            *y = acc;
        }
    }
}

/// Exact integer dot product of 32 unsigned nibbles (the low or high
/// nibbles of `qs`, as `shift` selects) with 8-bit activations.
#[inline(always)]
pub fn isum_nibbles(qs: &[u8; QK], shift: u32, x: &BlockQ8x) -> i32 {
    qs.iter()
        .zip(&x.qs)
        .map(|(&q, &v)| i32::from((q >> shift) & 0x0f) * i32::from(v))
        .sum()
}

/// Exact integer dot product of the unsigned nibbles of one Q4_1 block
/// with 8-bit activations.
#[inline(always)]
pub fn isum_q4_1(w: &BlockQ4_1, x: &BlockQ8x) -> i32 {
    let (lo_x, hi_x) = x.qs.split_at(QK / 2);
    let mut sum = 0i32;
    for (j, &q) in w.qs.iter().enumerate() {
        sum += i32::from(q & 0x0f) * i32::from(lo_x[j]) + i32::from(q >> 4) * i32::from(hi_x[j]);
    }
    sum
}

/// One block of an affine 4-bit format (`x ≈ n · s + o`, unsigned nibbles
/// `n`) against 8-bit activations, added to `acc` in the reference order:
/// `acc + ((s · d_x) · isum + (o · d_x) · Σ q_x)`.
#[inline(always)]
pub fn affine_term(acc: f32, s: f32, o: f32, x: &BlockQ8x, isum: i32) -> f32 {
    acc + ((s * x.d) * isum as f32 + (o * x.d) * x.sum as f32)
}

/// Q4_1 matmul panel (8-bit activations): `s = d`, `o = m`.
pub fn q4_1_panel(w: &[BlockQ4_1], x: &[BlockQ8x], nb: usize, out: &mut [f32]) {
    let m = x.len() / nb;
    for (wrow, o) in w.chunks_exact(nb).zip(out.chunks_exact_mut(m)) {
        for (xrow, y) in x.chunks_exact(nb).zip(o) {
            let mut acc = 0f32;
            for (wb, xb) in wrow.iter().zip(xrow) {
                acc = affine_term(
                    acc,
                    f16_to_f32(wb.d),
                    f16_to_f32(wb.m),
                    xb,
                    isum_q4_1(wb, xb),
                );
            }
            *y = acc;
        }
    }
}

/// Sub-blocks of 32 values in a Q4_K super-block.
pub const Q4K_SUBS: usize = QK_K / QK;

/// The scales `s = d · sc` and offsets `o = -(dmin · mn)` of the eight
/// sub-blocks of a Q4_K super-block. Both products are exact (an f16 times
/// a 6-bit integer), so every kernel set computes the same values however
/// it multiplies them.
#[inline(always)]
pub fn q4_k_scales(b: &BlockQ4K) -> ([f32; Q4K_SUBS], [f32; Q4K_SUBS]) {
    let d = f16_to_f32(b.d);
    let dmin = f16_to_f32(b.dmin);
    let mut s = [0f32; Q4K_SUBS];
    let mut o = [0f32; Q4K_SUBS];
    for j in 0..Q4K_SUBS {
        let (sc, mn) = q4k_scale_min(j, &b.scales);
        s[j] = d * f32::from(sc);
        o[j] = -(dmin * f32::from(mn));
    }
    (s, o)
}

/// Q4_K matmul panel (8-bit activations): weight rows hold `nb / 8`
/// super-blocks; sub-block `j` of super-block `t` (the low nibbles of bytes
/// `32·(j/2)..` for even `j`, the high ones for odd `j`) is one affine
/// term against activation block `8t + j`.
pub fn q4_k_panel(w: &[BlockQ4K], x: &[BlockQ8x], nb: usize, out: &mut [f32]) {
    let m = x.len() / nb;
    for (wrow, o) in w.chunks_exact(nb / Q4K_SUBS).zip(out.chunks_exact_mut(m)) {
        for (xrow, y) in x.chunks_exact(nb).zip(o) {
            let mut acc = 0f32;
            for (wb, xs) in wrow.iter().zip(xrow.as_chunks::<Q4K_SUBS>().0) {
                let (s, off) = q4_k_scales(wb);
                let groups = wb.qs.as_chunks::<QK>().0;
                for (j, xb) in xs.iter().enumerate() {
                    let isum = isum_nibbles(&groups[j / 2], 4 * (j as u32 % 2), xb);
                    acc = affine_term(acc, s[j], off[j], xb, isum);
                }
            }
            *y = acc;
        }
    }
}
