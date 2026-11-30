//! WebAssembly SIMD128 kernels, and the relaxed SIMD variants
//! (`i32x4_relaxed_dot_i8x16_i7x16_add`, `f32x4_relaxed_madd`) compiled in
//! when the build enables the `relaxed-simd` target feature.
//!
//! The quantized dot products build on candle's SIMD128 kernels
//! (`candle-core/src/quantized/simd128.rs`, MIT OR Apache-2.0) and ggml's
//! (MIT), with one difference: block results are reduced exactly in
//! integers before the float combination of the scalar reference (see
//! `super`), so these kernels reproduce it bit for bit.
//!
//! Relaxed SIMD results may differ between engines and CPUs only where the
//! proposal allows it: `relaxed_madd` may or may not fuse (fast tables
//! only), and `relaxed_dot` is exact here because its second operand always
//! stays within `0..=127` and its 16-bit pair sums within range.

// Adapted in part from huggingface/candle
// (candle-core/src/quantized/simd128.rs), licensed under MIT OR Apache-2.0,
// and from ggml (ggml/src/ggml-cpu/arch/wasm/quants.c), licensed under MIT.
// See THIRD_PARTY.md.

use core::arch::wasm32::*;

use webslm_core::quant::{BlockQ4_0, BlockQ8_0};

use super::act::{BlockQ8x, BlockQ14x, F16_RESCALE, Q14_MAX, Q14_OFFSET};
use super::{F32Tile, Kernels, f32_panel_tiled, scalar};
use crate::isa::Isa;

pub(super) fn table(isa: Isa, deterministic: bool) -> &'static Kernels {
    match (isa, deterministic) {
        #[cfg(target_feature = "relaxed-simd")]
        (Isa::RelaxedSimd, false) => &relaxed::FAST,
        #[cfg(target_feature = "relaxed-simd")]
        (Isa::RelaxedSimd, true) => &relaxed::DET,
        _ => &SIMD128,
    }
}

/// SIMD128 has no fused multiply-add: one table serves both modes.
static SIMD128: Kernels = Kernels {
    isa: Isa::Simd128,
    fused: false,
    dot: dot::<false>,
    axpy: axpy::<false>,
    quantize8,
    quantize14,
    f32_panel: f32_panel::<false>,
    q8_0,
    q4_0: q4_0_simd128,
};

// ---- f32 -------------------------------------------------------------

/// `acc + a * b`: relaxed (maybe fused) or a multiply then an add.
#[inline(always)]
fn madd<const RELAXED: bool>(acc: v128, a: v128, b: v128) -> v128 {
    #[cfg(target_feature = "relaxed-simd")]
    if RELAXED {
        return f32x4_relaxed_madd(a, b, acc);
    }
    f32x4_add(acc, f32x4_mul(a, b))
}

/// The reference 16-lane combination of `[l0..l3]` .. `[l12..l15]`.
#[inline(always)]
fn reduce16(a: [v128; 4]) -> f32 {
    let v4 = f32x4_add(f32x4_add(a[0], a[2]), f32x4_add(a[1], a[3]));
    // [v4[0] + v4[2], v4[1] + v4[3], ..]
    let v2 = f32x4_add(v4, i32x4_shuffle::<2, 3, 0, 1>(v4, v4));
    f32x4_extract_lane::<0>(v2) + f32x4_extract_lane::<1>(v2)
}

/// Loads 16 floats.
///
/// # Safety
///
/// `p` must be valid for reading 16 floats.
#[inline(always)]
unsafe fn load16(p: *const f32) -> [v128; 4] {
    // SAFETY: the caller guarantees 16 readable floats.
    unsafe {
        [
            v128_load(p.cast()),
            v128_load(p.add(4).cast()),
            v128_load(p.add(8).cast()),
            v128_load(p.add(12).cast()),
        ]
    }
}

fn dot<const RELAXED: bool>(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let full = n - n % 16;
    let mut acc = [f32x4_splat(0.0); 4];
    let mut i = 0;
    while i < full {
        // SAFETY: i + 16 <= full <= len of both slices.
        let (x, y) = unsafe { (load16(a.as_ptr().add(i)), load16(b.as_ptr().add(i))) };
        for l in 0..4 {
            acc[l] = madd::<RELAXED>(acc[l], x[l], y[l]);
        }
        i += 16;
    }
    reduce16(acc) + scalar::tail_dot(&a[full..n], &b[full..n])
}

fn axpy<const RELAXED: bool>(a: f32, x: &[f32], y: &mut [f32]) {
    let n = x.len().min(y.len());
    let full = n - n % 4;
    let va = f32x4_splat(a);
    let mut i = 0;
    while i < full {
        // SAFETY: i + 4 <= full <= len of both slices.
        unsafe {
            let py = y.as_mut_ptr().add(i).cast::<v128>();
            let v = madd::<RELAXED>(v128_load(py), va, v128_load(x.as_ptr().add(i).cast()));
            v128_store(py, v);
        }
        i += 4;
    }
    for (o, &v) in y[full..n].iter_mut().zip(&x[full..n]) {
        *o += a * v;
    }
}

/// SIMD128 f32 tiles, with relaxed (maybe fused) multiply-adds or not.
struct WasmTile<const RELAXED: bool>;

impl<const RELAXED: bool> F32Tile for WasmTile<RELAXED> {
    #[inline(always)]
    unsafe fn tile<const R: usize, const C: usize>(
        w: [&[f32]; R],
        x: [&[f32]; C],
    ) -> [[f32; C]; R] {
        let n = w[0].len();
        let full = n - n % 16;
        let mut acc = [[[f32x4_splat(0.0); 4]; C]; R];
        let mut i = 0;
        while i < full {
            // SAFETY: every slice holds `n` floats (caller contract); loads
            // stay below `full`.
            let (wv, xv): ([[v128; 4]; R], [[v128; 4]; C]) = unsafe {
                (
                    core::array::from_fn(|r| load16(w[r].as_ptr().add(i))),
                    core::array::from_fn(|c| load16(x[c].as_ptr().add(i))),
                )
            };
            for r in 0..R {
                for c in 0..C {
                    for l in 0..4 {
                        acc[r][c][l] = madd::<RELAXED>(acc[r][c][l], xv[c][l], wv[r][l]);
                    }
                }
            }
            i += 16;
        }
        core::array::from_fn(|r| {
            core::array::from_fn(|c| {
                reduce16(acc[r][c]) + scalar::tail_dot(&x[c][full..n], &w[r][full..n])
            })
        })
    }
}

fn f32_panel<const RELAXED: bool>(w: &[f32], x: &[f32], k: usize, out: &mut [f32]) {
    // SAFETY: SIMD128 is enabled for the whole build.
    unsafe { f32_panel_tiled::<WasmTile<RELAXED>>(w, x, k, out) }
}

// ---- Activation quantization -----------------------------------------

/// Loads 32 floats and returns them with `max |x|`.
#[inline(always)]
fn load32_amax(xs: &[f32; 32]) -> ([v128; 8], f32) {
    // SAFETY: `xs` holds 32 floats.
    let v: [v128; 8] =
        core::array::from_fn(|j| unsafe { v128_load(xs.as_ptr().add(4 * j).cast()) });
    let mut amax = f32x4_abs(v[0]);
    for vj in &v[1..] {
        amax = f32x4_max(amax, f32x4_abs(*vj));
    }
    let m2 = f32x4_max(amax, i32x4_shuffle::<2, 3, 0, 1>(amax, amax));
    let m1 = f32x4_max(m2, i32x4_shuffle::<1, 0, 3, 2>(m2, m2));
    (v, f32x4_extract_lane::<0>(m1))
}

/// Narrows eight vectors of integers in `[-127, 127]` to 32 bytes.
#[inline(always)]
fn narrow_i8(q: &[v128; 8]) -> (v128, v128) {
    let h = [
        i16x8_narrow_i32x4(q[0], q[1]),
        i16x8_narrow_i32x4(q[2], q[3]),
        i16x8_narrow_i32x4(q[4], q[5]),
        i16x8_narrow_i32x4(q[6], q[7]),
    ];
    (
        i8x16_narrow_i16x8(h[0], h[1]),
        i8x16_narrow_i16x8(h[2], h[3]),
    )
}

fn quantize8(x: &[f32], out: &mut [BlockQ8x]) {
    for (xs, block) in x.as_chunks::<32>().0.iter().zip(out) {
        let (v, amax) = load32_amax(xs);
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let vid = f32x4_splat(id);
        // Round to nearest, ties to even, then convert (exact: integral).
        let q = v.map(|vj| i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_mul(vj, vid))));
        let mut sum = i32x4_add(q[0], q[1]);
        for qj in &q[2..] {
            sum = i32x4_add(sum, *qj);
        }
        let (b0, b1) = narrow_i8(&q);
        // SAFETY: `block.qs` holds 32 bytes.
        unsafe {
            v128_store(block.qs.as_mut_ptr().cast(), b0);
            v128_store(block.qs.as_mut_ptr().add(16).cast(), b1);
        }
        block.d = d;
        block.sum = i32x4_extract_lane::<0>(sum)
            + i32x4_extract_lane::<1>(sum)
            + i32x4_extract_lane::<2>(sum)
            + i32x4_extract_lane::<3>(sum);
    }
}

fn quantize14(x: &[f32], out: &mut [BlockQ14x]) {
    for (xs, block) in x.as_chunks::<32>().0.iter().zip(out) {
        let (v, amax) = load32_amax(xs);
        let d = amax / Q14_MAX;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let vid = f32x4_splat(id);
        let (c64, offset, mask) = (i32x4_splat(64), i32x4_splat(Q14_OFFSET), i32x4_splat(127));
        let mut vs = [i32x4_splat(0); 8];
        let mut digits = [[i32x4_splat(0); 8]; 4];
        for j in 0..8 {
            // Round to nearest, ties to even, like the reference (the
            // conversion of an integral float is exact); then the integer
            // digit arithmetic of `q14_digits`.
            let q = i32x4_trunc_sat_f32x4(f32x4_nearest(f32x4_mul(v[j], vid)));
            let hi = i32x4_shr(i32x4_add(q, c64), 7);
            let u = i32x4_add(q, offset);
            vs[j] = q;
            digits[0][j] = hi;
            digits[1][j] = i32x4_sub(q, i32x4_shl(hi, 7));
            digits[2][j] = i32x4_shr(u, 7);
            digits[3][j] = v128_and(u, mask);
        }
        // SAFETY: the block arrays hold 32 values each.
        unsafe {
            for j in 0..4 {
                let v16 = i16x8_narrow_i32x4(vs[2 * j], vs[2 * j + 1]);
                v128_store(block.v.as_mut_ptr().add(8 * j).cast(), v16);
            }
            for (dst, src) in [
                (&mut block.hi, &digits[0]),
                (&mut block.lo, &digits[1]),
                (&mut block.uhi, &digits[2]),
                (&mut block.ulo, &digits[3]),
            ] {
                let (b0, b1) = narrow_i8(src);
                v128_store(dst.as_mut_ptr().cast(), b0);
                v128_store(dst.as_mut_ptr().add(16).cast(), b1);
            }
        }
        block.d = d;
    }
}

// ---- Quantized panels -------------------------------------------------

/// f16 scales of four blocks to f32 (exact; see `act::f16_to_f32`),
/// gathered with lane loads.
#[inline(always)]
fn scales4(h: [&u16; 4]) -> v128 {
    // SAFETY: each reference points to a readable `u16`.
    let h = unsafe {
        let v = v128_load16_lane::<0>(u16x8_splat(0), h[0]);
        let v = v128_load16_lane::<1>(v, h[1]);
        let v = v128_load16_lane::<2>(v, h[2]);
        v128_load16_lane::<3>(v, h[3])
    };
    let h = u32x4_extend_low_u16x8(h);
    let magnitude = i32x4_shl(v128_and(h, u32x4_splat(0x7fff)), 13);
    let scaled = f32x4_mul(magnitude, f32x4_splat(F16_RESCALE));
    let sign = i32x4_shl(v128_and(h, u32x4_splat(0x8000)), 16);
    v128_or(scaled, sign)
}

/// `[Σp0, Σp1, Σp2, Σp3]` (exact).
#[inline(always)]
fn hsum4(p: [v128; 4]) -> v128 {
    let ab = i32x4_add(
        i32x4_shuffle::<0, 4, 2, 6>(p[0], p[1]),
        i32x4_shuffle::<1, 5, 3, 7>(p[0], p[1]),
    );
    let cd = i32x4_add(
        i32x4_shuffle::<0, 4, 2, 6>(p[2], p[3]),
        i32x4_shuffle::<1, 5, 3, 7>(p[2], p[3]),
    );
    i32x4_add(
        i32x4_shuffle::<0, 1, 4, 5>(ab, cd),
        i32x4_shuffle::<2, 3, 6, 7>(ab, cd),
    )
}

/// Loads 16 bytes.
#[inline(always)]
fn load16_bytes<T>(p: &[T], offset: usize) -> v128 {
    debug_assert!(size_of_val(p) >= offset * size_of::<T>() + 16);
    // SAFETY: callers pass arrays holding 16 bytes from `offset`.
    unsafe { v128_load(p.as_ptr().add(offset).cast()) }
}

/// A weight format with its activation blocks: how to unpack each once
/// per block, and the exact integer dot product of the unpacked forms.
trait Format {
    type Block;
    type Act;
    /// Unpacked weights.
    type W: Copy;
    /// Unpacked activations.
    type X: Copy;
    fn w(b: &Self::Block) -> Self::W;
    fn x(a: &Self::Act) -> Self::X;
    /// `Σ w · x` as four partial sums.
    fn isum(w: &Self::W, x: &Self::X) -> v128;
    fn dw(b: &Self::Block) -> &u16;
    fn dx(a: &Self::Act) -> f32;
}

/// Q8_0 weights widened to 16 bits against 14-bit activations,
/// `i32x4.dot_i16x8_s` (pair sums stay below 2 · 127 · 8191).
struct Q8;

impl Format for Q8 {
    type Block = BlockQ8_0;
    type Act = BlockQ14x;
    type W = [v128; 4];
    type X = [v128; 4];

    #[inline(always)]
    fn w(b: &BlockQ8_0) -> [v128; 4] {
        let (w0, w1) = (load16_bytes(&b.qs, 0), load16_bytes(&b.qs, 16));
        [
            i16x8_extend_low_i8x16(w0),
            i16x8_extend_high_i8x16(w0),
            i16x8_extend_low_i8x16(w1),
            i16x8_extend_high_i8x16(w1),
        ]
    }

    #[inline(always)]
    fn x(a: &BlockQ14x) -> [v128; 4] {
        core::array::from_fn(|j| load16_bytes(&a.v, 8 * j))
    }

    #[inline(always)]
    fn isum(w: &[v128; 4], x: &[v128; 4]) -> v128 {
        i32x4_add(
            i32x4_add(i32x4_dot_i16x8(w[0], x[0]), i32x4_dot_i16x8(w[1], x[1])),
            i32x4_add(i32x4_dot_i16x8(w[2], x[2]), i32x4_dot_i16x8(w[3], x[3])),
        )
    }

    #[inline(always)]
    fn dw(b: &BlockQ8_0) -> &u16 {
        &b.d
    }

    #[inline(always)]
    fn dx(a: &BlockQ14x) -> f32 {
        a.d
    }
}

/// Integer dot product of 16 signed bytes as four partial sums (products
/// fit in 16 bits: |a|, |b| <= 127).
#[inline(always)]
fn idot16(a: v128, b: v128) -> v128 {
    i32x4_add(
        i32x4_extadd_pairwise_i16x8(i16x8_extmul_low_i8x16(a, b)),
        i32x4_extadd_pairwise_i16x8(i16x8_extmul_high_i8x16(a, b)),
    )
}

/// The nibbles of a Q4_0 block: values `0..16` and `16..32`, in `0..=15`.
#[inline(always)]
fn nibbles(w: &BlockQ4_0) -> (v128, v128) {
    let q = load16_bytes(&w.qs, 0);
    (v128_and(q, u8x16_splat(0x0f)), u8x16_shr(q, 4))
}

/// Q4_0 weights as signed bytes against 8-bit activations (SIMD128).
struct Q4;

impl Format for Q4 {
    type Block = BlockQ4_0;
    type Act = BlockQ8x;
    type W = (v128, v128);
    type X = (v128, v128);

    #[inline(always)]
    fn w(b: &BlockQ4_0) -> (v128, v128) {
        let (lo, hi) = nibbles(b);
        let eight = i8x16_splat(8);
        (i8x16_sub(lo, eight), i8x16_sub(hi, eight))
    }

    #[inline(always)]
    fn x(a: &BlockQ8x) -> (v128, v128) {
        (load16_bytes(&a.qs, 0), load16_bytes(&a.qs, 16))
    }

    #[inline(always)]
    fn isum(w: &(v128, v128), x: &(v128, v128)) -> v128 {
        i32x4_add(idot16(w.0, x.0), idot16(w.1, x.1))
    }

    #[inline(always)]
    fn dw(b: &BlockQ4_0) -> &u16 {
        &b.d
    }

    #[inline(always)]
    fn dx(a: &BlockQ8x) -> f32 {
        a.d
    }
}

/// Four weight rows against `C` activation rows: lane `j` of output `c`
/// is `w_j · x_c`, each `Σ_b (d_w · d_x) · isum` in block order. Each
/// weight block is unpacked once for all `C` rows.
#[inline(always)]
fn tile<F: Format, const C: usize>(w: [&[F::Block]; 4], x: [&[F::Act]; C]) -> [v128; C] {
    let nb = x[0].len();
    assert!(w.iter().all(|r| r.len() == nb) && x.iter().all(|r| r.len() == nb));
    let mut acc = [f32x4_splat(0.0); C];
    for b in 0..nb {
        // SAFETY: every row holds `nb` blocks (checked above).
        let (blocks, acts) =
            unsafe { (w.map(|r| r.get_unchecked(b)), x.map(|r| r.get_unchecked(b))) };
        let wv = blocks.map(|blk| F::w(blk));
        let dw = scales4(blocks.map(|blk| F::dw(blk)));
        for c in 0..C {
            let xv = F::x(acts[c]);
            let p = [
                F::isum(&wv[0], &xv),
                F::isum(&wv[1], &xv),
                F::isum(&wv[2], &xv),
                F::isum(&wv[3], &xv),
            ];
            let isum = f32x4_convert_i32x4(hsum4(p));
            let d = f32x4_mul(dw, f32x4_splat(F::dx(acts[c])));
            acc[c] = f32x4_add(acc[c], f32x4_mul(d, isum));
        }
    }
    acc
}

/// Groups of four weight rows (the last one padded by repeating its last
/// row) against pairs of activation rows, then the odd one.
#[inline(always)]
fn panel<F: Format>(w: &[F::Block], x: &[F::Act], nb: usize, out: &mut [f32]) {
    let m = x.len() / nb;
    let rows = w.len() / nb;
    let row = |r: usize| &w[r * nb..(r + 1) * nb];
    let xr = |i: usize| &x[i * nb..(i + 1) * nb];
    let mut store = |r: usize, i: usize, y: v128| {
        let lanes = [
            f32x4_extract_lane::<0>(y),
            f32x4_extract_lane::<1>(y),
            f32x4_extract_lane::<2>(y),
            f32x4_extract_lane::<3>(y),
        ];
        for (j, &v) in lanes.iter().enumerate().take(rows - r) {
            out[(r + j) * m + i] = v;
        }
    };
    let mut r = 0;
    while r < rows {
        let last = rows - 1;
        let group = [
            row(r),
            row((r + 1).min(last)),
            row((r + 2).min(last)),
            row((r + 3).min(last)),
        ];
        let mut i = 0;
        while i + 2 <= m {
            let y = tile::<F, 2>(group, [xr(i), xr(i + 1)]);
            store(r, i, y[0]);
            store(r, i + 1, y[1]);
            i += 2;
        }
        if i < m {
            store(r, i, tile::<F, 1>(group, [xr(i)])[0]);
        }
        r += 4;
    }
}

fn q8_0(w: &[BlockQ8_0], x: &[BlockQ14x], nb: usize, out: &mut [f32]) {
    panel::<Q8>(w, x, nb, out);
}

fn q4_0_simd128(w: &[BlockQ4_0], x: &[BlockQ8x], nb: usize, out: &mut [f32]) {
    panel::<Q4>(w, x, nb, out);
}

#[cfg(target_feature = "relaxed-simd")]
mod relaxed {
    use super::*;

    pub(super) static FAST: Kernels = Kernels {
        isa: Isa::RelaxedSimd,
        fused: true,
        dot: dot::<true>,
        axpy: axpy::<true>,
        quantize8,
        quantize14,
        f32_panel: f32_panel::<true>,
        q8_0: q8_0_relaxed,
        q4_0,
    };

    /// Relaxed integer dot products are exact here, so only the f32
    /// kernels change in deterministic mode.
    pub(super) static DET: Kernels = Kernels {
        isa: Isa::RelaxedSimd,
        fused: false,
        dot: dot::<false>,
        axpy: axpy::<false>,
        quantize8,
        quantize14,
        f32_panel: f32_panel::<false>,
        q8_0: q8_0_relaxed,
        q4_0,
    };

    /// Q4_0 with `relaxed_dot`: `Σ (n - 8) · q = Σ n · q - 8 · Σ q`, the
    /// unsigned nibbles `n` being the `0..=127` operand. The correction
    /// starts lane 0 of the accumulator.
    struct Q4Relaxed;

    impl Format for Q4Relaxed {
        type Block = BlockQ4_0;
        type Act = BlockQ8x;
        type W = (v128, v128);
        type X = (v128, v128, v128);

        #[inline(always)]
        fn w(b: &BlockQ4_0) -> (v128, v128) {
            nibbles(b)
        }

        #[inline(always)]
        fn x(a: &BlockQ8x) -> (v128, v128, v128) {
            let correction = i32x4_replace_lane::<0>(i32x4_splat(0), -8 * a.sum);
            (load16_bytes(&a.qs, 0), load16_bytes(&a.qs, 16), correction)
        }

        #[inline(always)]
        fn isum(w: &(v128, v128), x: &(v128, v128, v128)) -> v128 {
            let acc = i32x4_relaxed_dot_i8x16_i7x16_add(x.0, w.0, x.2);
            i32x4_relaxed_dot_i8x16_i7x16_add(x.1, w.1, acc)
        }

        #[inline(always)]
        fn dw(b: &BlockQ4_0) -> &u16 {
            &b.d
        }

        #[inline(always)]
        fn dx(a: &BlockQ8x) -> f32 {
            a.d
        }
    }

    fn q4_0(w: &[BlockQ4_0], x: &[BlockQ8x], nb: usize, out: &mut [f32]) {
        panel::<Q4Relaxed>(w, x, nb, out);
    }

    /// Q8_0 with `relaxed_dot` on the unsigned digits of the activations:
    /// `Σ w · v = 128 · Σ w · uhi + Σ w · ulo - 8192 · Σ w`, every digit (and
    /// the ones giving `Σ w`) being the `0..=127` operand. Each lane is the
    /// same linear combination of exact partial sums, so the reduced total
    /// is exact. `8192 · Σ w` is computed once per weight block.
    struct Q8Relaxed;

    impl Format for Q8Relaxed {
        type Block = BlockQ8_0;
        type Act = BlockQ14x;
        type W = (v128, v128, v128);
        type X = [v128; 4];

        #[inline(always)]
        fn w(b: &BlockQ8_0) -> (v128, v128, v128) {
            let (w0, w1) = (load16_bytes(&b.qs, 0), load16_bytes(&b.qs, 16));
            let ones = i8x16_splat(1);
            let sum = i32x4_relaxed_dot_i8x16_i7x16_add(w0, ones, i32x4_splat(0));
            let sum = i32x4_relaxed_dot_i8x16_i7x16_add(w1, ones, sum);
            (w0, w1, i32x4_shl(sum, 13))
        }

        #[inline(always)]
        fn x(a: &BlockQ14x) -> [v128; 4] {
            [
                load16_bytes(&a.uhi, 0),
                load16_bytes(&a.uhi, 16),
                load16_bytes(&a.ulo, 0),
                load16_bytes(&a.ulo, 16),
            ]
        }

        #[inline(always)]
        fn isum(w: &(v128, v128, v128), x: &[v128; 4]) -> v128 {
            let zero = i32x4_splat(0);
            let hi = i32x4_relaxed_dot_i8x16_i7x16_add(w.0, x[0], zero);
            let hi = i32x4_relaxed_dot_i8x16_i7x16_add(w.1, x[1], hi);
            let lo = i32x4_relaxed_dot_i8x16_i7x16_add(w.0, x[2], zero);
            let lo = i32x4_relaxed_dot_i8x16_i7x16_add(w.1, x[3], lo);
            i32x4_sub(i32x4_add(i32x4_shl(hi, 7), lo), w.2)
        }

        #[inline(always)]
        fn dw(b: &BlockQ8_0) -> &u16 {
            &b.d
        }

        #[inline(always)]
        fn dx(a: &BlockQ14x) -> f32 {
            a.d
        }
    }

    fn q8_0_relaxed(w: &[BlockQ8_0], x: &[BlockQ14x], nb: usize, out: &mut [f32]) {
        panel::<Q8Relaxed>(w, x, nb, out);
    }
}
