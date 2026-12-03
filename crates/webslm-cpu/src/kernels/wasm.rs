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

use webslm_core::quant::{BlockQ4_0, BlockQ4_0x16, BlockQ4_1, BlockQ4K, BlockQ8_0, QK};

use super::act::{BlockQ8x, BlockQ8x16, BlockQ14x, F16_RESCALE, Q14_MAX, Q14_OFFSET, f16_to_f32};
use super::gemm::{self, GEMM_PANEL, GemmRows, GemmTile};
use super::packed::{
    BlockQ4_0_16x8, BlockQ4_0x8, BlockQ8_0x8, BlockQ8h, BlockQ14s, PackedOut, Packing,
};
use super::{
    F32Tile, Kernels, LaneRow, TileRow, f32_lanes_tiled, f32_panel_tiled, q8_0_f32_panel_tiled,
    scalar,
};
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
    f32_lanes: f32_lanes::<false>,
    f32_gemm: f32_gemm::<false>,
    q8_0_f32: q8_0_f32_panel::<false>,
    q8_0,
    q4_0: q4_0_simd128,
    q4_1: q4_1_simd128,
    q4_k: q4_k_simd128,
    q4_0_16: q4_0_16_simd128,
    packing: Some(Packing::Rows8),
    q4_0x4: super::packed::q4_0x4_panel,
    q8_0x4: super::packed::q8_0x4_panel,
    q4_0x8: q4_0x8_simd128,
    q8_0x8: q8_0x8_simd128,
    q4_0_16x4: super::packed::q4_0_16x4_panel,
    q4_0_16x8: q4_0_16x8_simd128,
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

/// Weight rows SIMD128 tiles read 16 values at a time.
trait WasmRow<'a>: TileRow<'a> {
    /// Values `i..i + 16`.
    ///
    /// # Safety
    ///
    /// `i + 16` values must exist.
    unsafe fn load16(self, i: usize) -> [v128; 4];
}

impl<'a> WasmRow<'a> for &'a [f32] {
    #[inline(always)]
    unsafe fn load16(self, i: usize) -> [v128; 4] {
        // SAFETY: the caller guarantees 16 values from `i`.
        unsafe { load16(self.as_ptr().add(i)) }
    }
}

impl<'a> WasmRow<'a> for LaneRow<'a> {
    #[inline(always)]
    unsafe fn load16(self, i: usize) -> [v128; 4] {
        // SAFETY: the caller guarantees 16 values from `i`.
        unsafe { load16(self.0.as_ptr().add(i)) }
    }
}

impl<'a> WasmRow<'a> for &'a [BlockQ8_0] {
    /// Dequantized in registers: `f32(q) · d` (exact).
    #[inline(always)]
    unsafe fn load16(self, i: usize) -> [v128; 4] {
        // SAFETY: the caller guarantees 16 values from `i` (a multiple of
        // 16, so within one block).
        let (b, q) = unsafe {
            let b = self.get_unchecked(i / QK);
            (b, v128_load(b.qs.as_ptr().add(i % QK).cast()))
        };
        let d = f32x4_splat(f16_to_f32(b.d));
        let lo = i16x8_extend_low_i8x16(q);
        let hi = i16x8_extend_high_i8x16(q);
        let f = |v: v128| f32x4_mul(f32x4_convert_i32x4(v), d);
        [
            f(i32x4_extend_low_i16x8(lo)),
            f(i32x4_extend_high_i16x8(lo)),
            f(i32x4_extend_low_i16x8(hi)),
            f(i32x4_extend_high_i16x8(hi)),
        ]
    }
}

impl<'a, W: WasmRow<'a>, const RELAXED: bool> F32Tile<W> for WasmTile<RELAXED> {
    #[inline(always)]
    unsafe fn tile<const R: usize, const C: usize>(w: [W; R], x: [&[f32]; C]) -> [[f32; C]; R] {
        let n = w[0].values();
        let full = n - n % 16;
        let mut acc = [[[f32x4_splat(0.0); 4]; C]; R];
        let mut i = 0;
        while i < full {
            // SAFETY: every row holds `n` values (caller contract); loads
            // stay below `full`.
            let (wv, xv): ([[v128; 4]; R], [[v128; 4]; C]) = unsafe {
                (
                    core::array::from_fn(|r| w[r].load16(i)),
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
                // In the lane layout, vector `q` holds lanes `q + 4t`:
                // transposed, the vectors hold the lanes in order.
                let head = if W::LANES {
                    reduce16(transpose4(acc[r][c]))
                } else {
                    reduce16(acc[r][c])
                };
                head + scalar::tail_dot(&x[c][full..n], w[r].tail(full))
            })
        })
    }
}

fn f32_panel<const RELAXED: bool>(w: &[f32], x: &[f32], k: usize, out: &mut [f32]) {
    // SAFETY: SIMD128 is enabled for the whole build.
    unsafe { f32_panel_tiled::<WasmTile<RELAXED>>(w, x, k, out) }
}

fn f32_lanes<const RELAXED: bool>(w: &[f32], x: &[f32], k: usize, out: &mut [f32]) {
    // SAFETY: SIMD128 is enabled for the whole build.
    unsafe { f32_lanes_tiled::<WasmTile<RELAXED>>(w, x, k, out) }
}

fn q8_0_f32_panel<const RELAXED: bool>(w: &[BlockQ8_0], x: &[f32], k: usize, out: &mut [f32]) {
    // SAFETY: SIMD128 is enabled for the whole build.
    unsafe { q8_0_f32_panel_tiled::<WasmTile<RELAXED>>(w, x, k, out) }
}

// ---- f32 GEMM --------------------------------------------------------

/// SIMD128 tiles of the f32 GEMM (see `super::gemm`), with relaxed (maybe
/// fused) multiply-adds or not: four activation rows per vector, each step
/// multiplying them by one value of every weight row of the tile.
///
/// Four values of each weight row are loaded at once and broadcast by a
/// lane shuffle: engines fold it into a multiply by element (`fmul v.4s,
/// v.4s, v.s[l]` on arm64) when the multiply and the add are separate; a
/// relaxed multiply-add cannot take a lane, so there the shuffle is an
/// instruction of its own (`dup`), still faster than a splat load per
/// value.
struct WasmGemm<const RELAXED: bool>;

/// `[a, b, c, d]` transposed: lane `j` of vector `q` becomes lane `q` of
/// vector `j`.
#[inline(always)]
fn transpose4([a, b, c, d]: [v128; 4]) -> [v128; 4] {
    let ab_lo = i32x4_shuffle::<0, 4, 1, 5>(a, b);
    let ab_hi = i32x4_shuffle::<2, 6, 3, 7>(a, b);
    let cd_lo = i32x4_shuffle::<0, 4, 1, 5>(c, d);
    let cd_hi = i32x4_shuffle::<2, 6, 3, 7>(c, d);
    [
        i64x2_shuffle::<0, 2>(ab_lo, cd_lo),
        i64x2_shuffle::<1, 3>(ab_lo, cd_lo),
        i64x2_shuffle::<0, 2>(ab_hi, cd_hi),
        i64x2_shuffle::<1, 3>(ab_hi, cd_hi),
    ]
}

/// Stores a tile's outputs: `y[r][v]` holds outputs `(i0 + 4v + j, r0 +
/// r)` in lane `j`. Up to four weight rows at a time are transposed in
/// registers and stored as one vector (or its first lanes) per activation
/// row.
#[inline(always)]
fn store_tile<const R: usize, const V: usize>(
    out: &mut PackedOut<'_>,
    y: &[[v128; V]; R],
    r0: usize,
    i0: usize,
) {
    for v in 0..V {
        for r in (0..R).step_by(4) {
            let n = (R - r).min(4);
            let at = |q: usize| if q < n { y[r + q][v] } else { f32x4_splat(0.0) };
            let t = transpose4([at(0), at(1), at(2), at(3)]);
            for (j, t) in t.into_iter().enumerate() {
                let i = i0 + 4 * v + j;
                // SAFETY: each pointer of `rows_ptr::<N>` points to `N`
                // writable values, the stores write the first `N` lanes.
                let stored = unsafe {
                    match n {
                        4 => out
                            .rows_ptr::<4>(r0 + r, i)
                            .map(|p| v128_store(p.cast(), t)),
                        3 => out.rows_ptr::<3>(r0 + r, i).map(|p| {
                            v128_store64_lane::<0>(t, p.cast());
                            v128_store32_lane::<2>(t, p.add(2).cast());
                        }),
                        2 => out
                            .rows_ptr::<2>(r0 + r, i)
                            .map(|p| v128_store64_lane::<0>(t, p.cast())),
                        _ => None,
                    }
                };
                if stored.is_none() {
                    for (q, y) in lanes4(t).into_iter().enumerate().take(n) {
                        out.set(r0 + r + q, i, y);
                    }
                }
            }
        }
    }
}

/// The four lanes of `v`.
#[inline(always)]
fn lanes4(v: v128) -> [f32; 4] {
    let mut y = [0f32; 4];
    // SAFETY: four floats into a four-float array.
    unsafe { v128_store(y.as_mut_ptr().cast(), v) };
    y
}

/// Pass `G` of a SIMD128 GEMM tile over the first `full` values (a
/// multiple of 16), weight rows in the lane layout: `acc[t][r][v]` holds
/// lane `G + 4t`'s sums of weight row `r` for the four activation rows of
/// vector `v`, and the pass returns `v4[G] = (acc[0] + acc[2]) + (acc[1] +
/// acc[3])` (see `super::gemm`).
///
/// # Safety
///
/// As [`GemmTile::tile`], with `full <= k`.
#[inline(always)]
unsafe fn gemm_pass<const RELAXED: bool, const R: usize, const V: usize, const G: usize>(
    w: [*const f32; R],
    x: [*const f32; V],
    full: usize,
) -> [[v128; V]; R] {
    let mut acc = [[[f32x4_splat(0.0); V]; R]; 4];
    // Position `j` of the weight rows (lanes `G + 4t` of a chunk), slot `s`
    // of the packed activations (`gemm_slot`, the pass's values in order).
    let (mut j, mut s) = (4 * G, G * full / 4);
    while s < (G + 1) * full / 4 {
        // Four values of each weight row for the lane shuffles (see
        // `WasmGemm`).
        // SAFETY: `j + 4 <= full <= k` values per weight row.
        let w4: [v128; R] = core::array::from_fn(|r| unsafe { v128_load(w[r].add(j).cast()) });
        macro_rules! step {
            ($q:literal) => {{
                // SAFETY: `s + q < full` packed activation values.
                let xv: [v128; V] = core::array::from_fn(|v| unsafe {
                    v128_load(x[v].add((s + $q) * GEMM_PANEL).cast())
                });
                for r in 0..R {
                    let b = i32x4_shuffle::<$q, $q, $q, $q>(w4[r], w4[r]);
                    for v in 0..V {
                        acc[$q][r][v] = madd::<RELAXED>(acc[$q][r][v], xv[v], b);
                    }
                }
            }};
        }
        step!(0);
        step!(1);
        step!(2);
        step!(3);
        j += 16;
        s += 4;
    }
    core::array::from_fn(|r| {
        core::array::from_fn(|v| {
            f32x4_add(
                f32x4_add(acc[0][r][v], acc[2][r][v]),
                f32x4_add(acc[1][r][v], acc[3][r][v]),
            )
        })
    })
}

impl<const RELAXED: bool> GemmTile for WasmGemm<RELAXED> {
    const WIDTH: usize = 4;
    // Three vectors share each broadcast of a relaxed tile (a lane
    // shuffle is an instruction of its own there, see `WasmGemm`); two
    // measured faster for separate multiplies and adds.
    const VECS: usize = if RELAXED { 3 } else { 2 };
    const REST: usize = 3;
    type Rows = WasmTile<RELAXED>;

    fn rows(v: usize) -> usize {
        // The 4 · R · V accumulators of a pass, the weight values and the
        // activation vectors within the engine's registers.
        [4, 2, 2][v.clamp(1, 3) - 1]
    }

    #[inline(always)]
    unsafe fn tile<const R: usize, const V: usize>(
        w: [*const f32; R],
        x: [*const f32; V],
        k: usize,
        out: &mut PackedOut<'_>,
        r0: usize,
        i0: usize,
    ) {
        let full = k - k % 16;
        // SAFETY: the caller's contract.
        let y: [[v128; V]; R] = unsafe {
            // `(v4[0] + v4[2]) + (v4[1] + v4[3])`: passes 0 and 2, then 1
            // and 3. The sums kept across a pass go through memory
            // (`black_box`): kept in registers, they would push the pass's
            // accumulators out of them.
            let keep = core::hint::black_box::<[[v128; V]; R]>;
            let v0 = keep(gemm_pass::<RELAXED, R, V, 0>(w, x, full));
            let v2 = gemm_pass::<RELAXED, R, V, 2>(w, x, full);
            let even: [[v128; V]; R] = keep(core::array::from_fn(|r| {
                core::array::from_fn(|v| f32x4_add(v0[r][v], v2[r][v]))
            }));
            let v1 = keep(gemm_pass::<RELAXED, R, V, 1>(w, x, full));
            let v3 = gemm_pass::<RELAXED, R, V, 3>(w, x, full);
            core::array::from_fn(|r| {
                core::array::from_fn(|v| {
                    let head = f32x4_add(even[r][v], f32x4_add(v1[r][v], v3[r][v]));
                    // The trailing products, in order, one activation row
                    // per lane.
                    let mut tail = f32x4_splat(0.0);
                    for j in full..k {
                        let xv = v128_load(x[v].add(j * GEMM_PANEL).cast());
                        let wv = v128_load32_splat(w[r].add(j).cast());
                        tail = f32x4_add(tail, f32x4_mul(xv, wv));
                    }
                    f32x4_add(head, tail)
                })
            })
        };
        store_tile(out, &y, r0, i0);
    }
}

fn f32_gemm<const RELAXED: bool>(w: &[f32], ldw: usize, x: &GemmRows, out: PackedOut<'_>) {
    // SAFETY: SIMD128 is enabled for the whole build.
    unsafe { gemm::gemm::<WasmGemm<RELAXED>>(w, ldw, x, out) }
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
    f16_lanes(u32x4_extend_low_u16x8(h))
}

/// f16 bits, zero-extended to 32-bit lanes, to f32 (exact; see
/// `act::f16_to_f32`).
#[inline(always)]
fn f16_lanes(h: v128) -> v128 {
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

/// A tile of four weight rows against `C` activation rows: lane `j` of
/// output `c` is `w_j · x_c`.
trait Tile {
    type B;
    type A;
    fn tile<const C: usize>(w: [&[Self::B]; 4], x: [&[Self::A]; C]) -> [v128; C];
}

/// [`tile`] of a [`Format`].
struct FormatTile<F>(core::marker::PhantomData<F>);

impl<F: Format> Tile for FormatTile<F> {
    type B = F::Block;
    type A = F::Act;

    #[inline(always)]
    fn tile<const C: usize>(w: [&[F::Block]; 4], x: [&[F::Act]; C]) -> [v128; C] {
        tile::<F, C>(w, x)
    }
}

#[inline(always)]
fn panel<F: Format>(w: &[F::Block], x: &[F::Act], nb: usize, out: &mut [f32]) {
    panel_tiled::<FormatTile<F>>(w, nb, x, nb, out);
}

/// Groups of four weight rows of `wn` blocks (the last group padded by
/// repeating its last row) against pairs of activation rows of `nb`
/// blocks, then the odd one.
#[inline(always)]
fn panel_tiled<T: Tile>(w: &[T::B], wn: usize, x: &[T::A], nb: usize, out: &mut [f32]) {
    let m = x.len() / nb;
    let rows = w.len() / wn;
    let row = |r: usize| &w[r * wn..(r + 1) * wn];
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
            let y = T::tile::<2>(group, [xr(i), xr(i + 1)]);
            store(r, i, y[0]);
            store(r, i + 1, y[1]);
            i += 2;
        }
        if i < m {
            store(r, i, T::tile::<1>(group, [xr(i)])[0]);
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

// ---- 4-bit formats with unsigned nibbles (Q4_0_16, Q4_1, Q4_K) --------

/// The nibbles of 16 bytes as unsigned values: `(low, high)`.
#[inline(always)]
fn split_nibbles(q: v128) -> (v128, v128) {
    (v128_and(q, u8x16_splat(0x0f)), u8x16_shr(q, 4))
}

/// A pair of `Q4_0_16` blocks `2b`, `2b + 1` of a row (20 bytes: `d_2b`,
/// `qs_2b`, `d_2b+1`, `qs_2b+1`): its first 16 bytes, which hold both
/// scales (see [`pair_scales`]), and its nibbles loaded as one vector
/// `[qs_2b, qs_2b+1]`, unsigned, in the order of [`BlockQ8x16::qs`] (low
/// nibbles against its first 16 values, high nibbles against the last
/// 16).
#[inline(always)]
fn q4_16_pair(pair: &[BlockQ4_0x16; 2]) -> (v128, (v128, v128)) {
    let p = pair.as_ptr().cast::<u8>();
    // SAFETY: bytes `0..16`, `2..10` and `12..20` of the 20-byte pair
    // (these loads have no alignment requirement).
    let (head, qs) = unsafe {
        let qs = v128_load64_zero(p.add(2).cast());
        (
            v128_load(p.cast()),
            v128_load64_lane::<1>(qs, p.add(12).cast()),
        )
    };
    (head, split_nibbles(qs))
}

/// The scales of two rows' pairs from their first 16 bytes (see
/// [`q4_16_pair`]): `[d_2b, d_2b+1]` of row `a`, then of row `b`.
///
/// As 32-bit lanes, a head holds `d_2b` in the low half of lane 0 and
/// `d_2b+1` in the high half of lane 2: lanes 0 and 2 of both heads, the
/// first ones shifted up, put every scale in the high half of a lane for
/// [`f16_high_lanes`]. Whole-lane shuffles, shifts and selects compile to
/// single instructions, unlike byte shuffles or lane loads.
#[inline(always)]
fn pair_scales(a: v128, b: v128) -> v128 {
    f16_high_lanes(i8x16_shuffle::<
        0,
        1,
        0,
        1,
        10,
        11,
        10,
        11,
        16,
        17,
        16,
        17,
        26,
        27,
        26,
        27,
    >(a, b))
}

/// f16 bits in the high half of each 32-bit lane (the low half is
/// ignored) to f32, with the same results as `act::f16_to_f32` for every
/// input: an arithmetic shift by 3 puts the exponent and mantissa in
/// place below the sign, the mask clears the copies of the sign and the
/// ignored bits, and `2^112` rescales the exponent (exactly, normal and
/// subnormal halves alike).
#[inline(always)]
fn f16_high_lanes(h: v128) -> v128 {
    let bits = v128_and(i32x4_shr(h, 3), u32x4_splat(0x8fff_e000));
    f32x4_mul(bits, f32x4_splat(F16_RESCALE))
}

/// `[a0 + a1, a2 + a3, b0 + b1, b2 + b3]` (exact): two rows' `[2b, 2b,
/// 2b+1, 2b+1]` partial sums to `[a 2b, a 2b+1, b 2b, b 2b+1]`.
#[inline(always)]
fn row_pairs(a: v128, b: v128) -> v128 {
    i32x4_add(
        i32x4_shuffle::<0, 2, 4, 6>(a, b),
        i32x4_shuffle::<1, 3, 5, 7>(a, b),
    )
}

/// How a kernel set multiplies two rows' `Q4_0_16` block pairs with an
/// activation block.
trait Q4x16 {
    /// Unpacked activations.
    type X: Copy;
    fn x(a: &BlockQ8x16) -> Self::X;
    /// `Σ q · x` of blocks `2b` and `2b + 1` of rows `a` and `b` (offsets
    /// included): `[a 2b, a 2b+1, b 2b, b 2b+1]`.
    fn isum2(a: &(v128, v128), b: &(v128, v128), x: &Self::X) -> v128;
}

/// SIMD128: widening multiplies of the signed values `n - 8` (no offsets;
/// on unsigned nibbles LLVM proves them non-negative and replaces the
/// widening multiplies with extensions and 16-bit multiplies, which run
/// far slower), the low 8 bytes of each nibble vector being block `2b` and
/// the high 8 bytes block `2b + 1`. A product fits in 16 bits, and so does
/// the sum of two.
struct Q4x16Simd;

impl Q4x16 for Q4x16Simd {
    type X = (v128, v128);

    #[inline(always)]
    fn x(a: &BlockQ8x16) -> Self::X {
        (load16_bytes(&a.qs, 0), load16_bytes(&a.qs, 16))
    }

    #[inline(always)]
    fn isum2(a: &(v128, v128), b: &(v128, v128), x: &Self::X) -> v128 {
        let eight = i8x16_splat(8);
        let row = |w: &(v128, v128)| {
            let (lo, hi) = (i8x16_sub(w.0, eight), i8x16_sub(w.1, eight));
            let even = i16x8_add(
                i16x8_extmul_low_i8x16(lo, x.0),
                i16x8_extmul_low_i8x16(hi, x.1),
            );
            let odd = i16x8_add(
                i16x8_extmul_high_i8x16(lo, x.0),
                i16x8_extmul_high_i8x16(hi, x.1),
            );
            (
                i32x4_extadd_pairwise_i16x8(even),
                i32x4_extadd_pairwise_i16x8(odd),
            )
        };
        let (a, b) = (row(a), row(b));
        hsum4([a.0, a.1, b.0, b.1])
    }
}

/// Four `Q4_0_16` weight rows (as pairs of blocks) against `C` activation
/// rows: lane `j` of output `c` is `w_j · x_c`, in the reference order
/// (see `super`).
#[inline(always)]
fn tile_q4_16<F: Q4x16, const C: usize>(
    w: [&[[BlockQ4_0x16; 2]]; 4],
    x: [&[BlockQ8x16]; C],
) -> [v128; C] {
    let nb = x[0].len();
    assert!(w.iter().all(|r| r.len() == nb) && x.iter().all(|r| r.len() == nb));
    let mut acc = [f32x4_splat(0.0); C];
    for b in 0..nb {
        // SAFETY: every row holds `nb` pairs or blocks (checked above).
        let (pairs, acts) =
            unsafe { (w.map(|r| r.get_unchecked(b)), x.map(|r| r.get_unchecked(b))) };
        let loaded = pairs.map(q4_16_pair);
        let wv = loaded.map(|(_, w)| w);
        let dw = [
            pair_scales(loaded[0].0, loaded[1].0),
            pair_scales(loaded[2].0, loaded[3].0),
        ];
        for c in 0..C {
            let xv = F::x(acts[c]);
            let s = [F::isum2(&wv[0], &wv[1], &xv), F::isum2(&wv[2], &wv[3], &xv)];
            let dx = f32x4_splat(acts[c].d);
            let t0 = f32x4_mul(f32x4_mul(dw[0], dx), f32x4_convert_i32x4(s[0]));
            let t1 = f32x4_mul(f32x4_mul(dw[1], dx), f32x4_convert_i32x4(s[1]));
            // Each row's two terms are adjacent; add them, then the
            // running sum.
            let terms = f32x4_add(
                i32x4_shuffle::<0, 2, 4, 6>(t0, t1),
                i32x4_shuffle::<1, 3, 5, 7>(t0, t1),
            );
            acc[c] = f32x4_add(acc[c], terms);
        }
    }
    acc
}

/// `acc + ((s · d_x) · isum + (o · d_x) · Σ q_x)`, the reference term of an
/// affine 4-bit block (see `super`).
#[inline(always)]
fn affine(acc: v128, s: v128, o: v128, x: &BlockQ8x, isum: v128) -> v128 {
    let dx = f32x4_splat(x.d);
    let t = f32x4_mul(f32x4_mul(s, dx), f32x4_convert_i32x4(isum));
    let u = f32x4_mul(f32x4_mul(o, dx), f32x4_splat(x.sum as f32));
    f32x4_add(acc, f32x4_add(t, u))
}

/// How a kernel set multiplies 32 unsigned nibbles with 8-bit activations.
trait Nibbles {
    /// Unpacked activations.
    type X: Copy;
    fn x(a: &BlockQ8x) -> Self::X;
    /// `Σ n · x` as four partial sums; `w` holds values `0..16` and
    /// `16..32`.
    fn isum(w: &(v128, v128), x: &Self::X) -> v128;
}

/// SIMD128: `Σ n · x = Σ (n - 8) · x + 8 · Σ x`, the correction starting
/// lane 0. Signed values keep the widening multiplies (see [`Q4x16Simd`]).
struct NibblesSimd;

impl Nibbles for NibblesSimd {
    type X = (v128, v128, v128);

    #[inline(always)]
    fn x(a: &BlockQ8x) -> Self::X {
        let correction = i32x4_replace_lane::<0>(i32x4_splat(0), 8 * a.sum);
        (load16_bytes(&a.qs, 0), load16_bytes(&a.qs, 16), correction)
    }

    #[inline(always)]
    fn isum(w: &(v128, v128), x: &Self::X) -> v128 {
        let eight = i8x16_splat(8);
        let (lo, hi) = (i8x16_sub(w.0, eight), i8x16_sub(w.1, eight));
        i32x4_add(i32x4_add(idot16(lo, x.0), idot16(hi, x.1)), x.2)
    }
}

/// Four Q4_1 weight rows against `C` activation rows.
#[inline(always)]
fn tile_q4_1<N: Nibbles, const C: usize>(w: [&[BlockQ4_1]; 4], x: [&[BlockQ8x]; C]) -> [v128; C] {
    let nb = x[0].len();
    assert!(w.iter().all(|r| r.len() == nb) && x.iter().all(|r| r.len() == nb));
    let mut acc = [f32x4_splat(0.0); C];
    for b in 0..nb {
        // SAFETY: every row holds `nb` blocks (checked above).
        let (blocks, acts) =
            unsafe { (w.map(|r| r.get_unchecked(b)), x.map(|r| r.get_unchecked(b))) };
        let wv = blocks.map(|blk| split_nibbles(load16_bytes(&blk.qs, 0)));
        let s = scales4(blocks.map(|blk| &blk.d));
        let o = scales4(blocks.map(|blk| &blk.m));
        for c in 0..C {
            let xv = N::x(acts[c]);
            let p = [
                N::isum(&wv[0], &xv),
                N::isum(&wv[1], &xv),
                N::isum(&wv[2], &xv),
                N::isum(&wv[3], &xv),
            ];
            acc[c] = affine(acc[c], s, o, acts[c], hsum4(p));
        }
    }
    acc
}

/// Four Q4_K weight rows against `C` activation rows. The sub-block scales
/// and offsets are unpacked once per super-block with the scalar code
/// (exact products, see `scalar::q4_k_scales`).
#[inline(always)]
fn tile_q4_k<N: Nibbles, const C: usize>(w: [&[BlockQ4K]; 4], x: [&[BlockQ8x]; C]) -> [v128; C] {
    const SUBS: usize = scalar::Q4K_SUBS;
    let nt = w[0].len();
    assert!(w.iter().all(|r| r.len() == nt) && x.iter().all(|r| r.len() == nt * SUBS));
    let mut acc = [f32x4_splat(0.0); C];
    for t in 0..nt {
        // SAFETY: every row holds `nt` super-blocks (checked above).
        let blocks = unsafe { w.map(|r| r.get_unchecked(t)) };
        let mut s = [[0f32; 4]; SUBS];
        let mut o = [[0f32; 4]; SUBS];
        for (r, blk) in blocks.iter().enumerate() {
            let (sr, or) = scalar::q4_k_scales(blk);
            for j in 0..SUBS {
                s[j][r] = sr[j];
                o[j][r] = or[j];
            }
        }
        for g in 0..SUBS / 2 {
            let q = blocks.map(|blk| {
                let (a, b) = (
                    split_nibbles(load16_bytes(&blk.qs, QK * g)),
                    split_nibbles(load16_bytes(&blk.qs, QK * g + 16)),
                );
                ((a.0, b.0), (a.1, b.1))
            });
            for h in 0..2 {
                let j = 2 * g + h;
                // SAFETY: `s[j]` and `o[j]` hold four floats.
                let (sj, oj) = unsafe {
                    (
                        v128_load(s[j].as_ptr().cast()),
                        v128_load(o[j].as_ptr().cast()),
                    )
                };
                for c in 0..C {
                    let a = &x[c][t * SUBS + j];
                    let xv = N::x(a);
                    let p = q.map(|(lo, hi)| N::isum(if h == 0 { &lo } else { &hi }, &xv));
                    acc[c] = affine(acc[c], sj, oj, a, hsum4(p));
                }
            }
        }
    }
    acc
}

/// [`Tile`] of the 4-bit formats with unsigned nibbles, for the integer
/// dot products `F` (Q4_0_16) and `N` (Q4_1, Q4_K).
struct Q4_16Tile<F>(core::marker::PhantomData<F>);
struct Q4_1Tile<N>(core::marker::PhantomData<N>);
struct Q4KTile<N>(core::marker::PhantomData<N>);

impl<F: Q4x16> Tile for Q4_16Tile<F> {
    type B = [BlockQ4_0x16; 2];
    type A = BlockQ8x16;

    #[inline(always)]
    fn tile<const C: usize>(w: [&[Self::B]; 4], x: [&[Self::A]; C]) -> [v128; C] {
        tile_q4_16::<F, C>(w, x)
    }
}

impl<N: Nibbles> Tile for Q4_1Tile<N> {
    type B = BlockQ4_1;
    type A = BlockQ8x;

    #[inline(always)]
    fn tile<const C: usize>(w: [&[Self::B]; 4], x: [&[Self::A]; C]) -> [v128; C] {
        tile_q4_1::<N, C>(w, x)
    }
}

impl<N: Nibbles> Tile for Q4KTile<N> {
    type B = BlockQ4K;
    type A = BlockQ8x;

    #[inline(always)]
    fn tile<const C: usize>(w: [&[Self::B]; 4], x: [&[Self::A]; C]) -> [v128; C] {
        tile_q4_k::<N, C>(w, x)
    }
}

fn q4_0_16_simd128(w: &[BlockQ4_0x16], x: &[BlockQ8x16], nb: usize, out: &mut [f32]) {
    panel_tiled::<Q4_16Tile<Q4x16Simd>>(w.as_chunks::<2>().0, nb, x, nb, out);
}

fn q4_1_simd128(w: &[BlockQ4_1], x: &[BlockQ8x], nb: usize, out: &mut [f32]) {
    panel_tiled::<Q4_1Tile<NibblesSimd>>(w, nb, x, nb, out);
}

fn q4_k_simd128(w: &[BlockQ4K], x: &[BlockQ8x], nb: usize, out: &mut [f32]) {
    panel_tiled::<Q4KTile<NibblesSimd>>(w, nb / scalar::Q4K_SUBS, x, nb, out);
}

// ---- Packed panels (eight interleaved rows) --------------------------
//
// `Packing::Rows8` panels: a weight block holds eight rows interleaved in
// 4-byte groups, so the 16 bytes of a vector are four bytes of each of
// four rows and every 32-bit lane of a sum belongs to one row: rows `0..4`
// and `4..8` of a panel end in the lanes of two vectors, without the
// horizontal sums of the plain panels.

/// Bytes `4g..4g + 4` of `qs` in every 32-bit lane.
#[inline(always)]
fn splat4<T>(qs: &[T; QK], g: usize) -> v128 {
    debug_assert!(size_of::<T>() == 1 && g < 8);
    // SAFETY: `g < 8`, so the four bytes are in `qs`.
    unsafe { v128_load32_splat(qs.as_ptr().add(4 * g).cast()) }
}

/// The f16 scales of eight rows as f32 (exact): rows `0..4`, rows `4..8`.
#[inline(always)]
fn scales8(d: &[u16]) -> [v128; 2] {
    debug_assert!(d.len() >= 8);
    // SAFETY: 16 readable bytes (checked above in debug builds; every
    // caller passes eight scales).
    let h = unsafe { v128_load(d.as_ptr().cast()) };
    [
        f16_lanes(u32x4_extend_low_u16x8(h)),
        f16_lanes(u32x4_extend_high_u16x8(h)),
    ]
}

/// A `Rows8` packed format: the exact integer sums of a block of eight rows
/// against `C` activation blocks (rows `0..4` and `4..8` in the lanes of two
/// vectors), per part (`H = 2`: values `0..16` and `16..32`, each with its
/// scale).
trait Packed8<const H: usize> {
    type W;
    type A;
    fn scales(w: &Self::W) -> [[v128; 2]; H];
    fn d(a: &Self::A) -> f32;
    fn isum<const C: usize>(w: &Self::W, x: [&Self::A; C]) -> [[[v128; 2]; H]; C];
}

/// One panel (`nb` blocks of eight rows) against activation rows `x`:
/// lane `r` of output `j` is the reference sum of row `r`'s terms in block
/// order (`(d_w · d_x) · isum`, or for two parts `(d_0 · d_x) · isum_0 +
/// (d_1 · d_x) · isum_1`).
#[inline(always)]
fn tile8<F: Packed8<H>, const H: usize, const C: usize>(
    panel: &[F::W],
    x: [&[F::A]; C],
) -> [[v128; 2]; C] {
    let nb = panel.len();
    assert!(x.iter().all(|r| r.len() == nb));
    let mut acc = [[f32x4_splat(0.0); 2]; C];
    for b in 0..nb {
        // SAFETY: the panel and every activation row hold `nb` blocks.
        let (wb, xs) = unsafe { (panel.get_unchecked(b), x.map(|r| r.get_unchecked(b))) };
        let sums = F::isum::<C>(wb, xs);
        let dw = F::scales(wb);
        for j in 0..C {
            let dx = f32x4_splat(F::d(xs[j]));
            for h in 0..2 {
                let t = |k: usize| {
                    f32x4_mul(f32x4_mul(dw[k][h], dx), f32x4_convert_i32x4(sums[j][k][h]))
                };
                let term = if H == 1 {
                    t(0)
                } else {
                    f32x4_add(t(0), t(H - 1))
                };
                acc[j][h] = f32x4_add(acc[j][h], term);
            }
        }
    }
    acc
}

/// Every panel of `w` against tiles of `C` activation rows, then the
/// remaining rows one by one.
#[inline(always)]
fn panel8<F: Packed8<H>, const H: usize, const C: usize>(
    w: &[F::W],
    x: &[F::A],
    nb: usize,
    mut out: PackedOut<'_>,
) {
    let m = out.m();
    let row = |i: usize| &x[i * nb..(i + 1) * nb];
    let mut store = |p: usize, i: usize, y: &[v128; 2]| {
        let mut v = [0f32; 8];
        // SAFETY: `v` holds eight floats.
        unsafe {
            v128_store(v.as_mut_ptr().cast(), y[0]);
            v128_store(v.as_mut_ptr().add(4).cast(), y[1]);
        }
        out.set_rows::<8>(8 * p, i, &v);
    };
    for (p, panel) in w.chunks_exact(nb).enumerate() {
        let mut i = 0;
        while i + C <= m {
            let ys = tile8::<F, H, C>(panel, core::array::from_fn(|j| row(i + j)));
            for (j, y) in ys.iter().enumerate() {
                store(p, i + j, y);
            }
            i += C;
        }
        while i < m {
            let [y] = tile8::<F, H, 1>(panel, [row(i)]);
            store(p, i, &y);
            i += 1;
        }
    }
}

/// How a kernel set gets the integer sums of 128 bytes of packed nibbles
/// (`Q4_0x8`, `Q4_0_16x8`) against `C` activation blocks, each given with
/// `8 · Σ x` per part: lane `r` is `Σ (n_r - 8) · x` over the block (`H =
/// 1`) or over values `0..16` and `16..32` (`H = 2`).
trait Nib8 {
    fn isum<const C: usize, const H: usize>(
        qs: &[u8; 128],
        x: [(&[i8; QK], [i32; H]); C],
    ) -> [[[v128; 2]; H]; C];
}

/// The low and high nibbles of chunk `c` (32 bytes: rows `0..4`, rows
/// `4..8`), in `0..=15`.
#[inline(always)]
fn nibbles8(qs: &[u8; 128], c: usize) -> ([v128; 2], [v128; 2]) {
    let v = [load16_bytes(qs, 32 * c), load16_bytes(qs, 32 * c + 16)];
    let mask = u8x16_splat(0x0f);
    (v.map(|v| v128_and(v, mask)), v.map(|v| u8x16_shr(v, 4)))
}

/// SIMD128 nibble sums: widening multiplies of the signed values `n - 8`
/// (on the unsigned nibbles, LLVM proves them non-negative and replaces
/// the widening multiplies with far slower extensions and 16-bit
/// multiplies, see [`Q4x16Simd`]), summed over the whole block in 16 bits
/// (at most 4 · 2 · 8 · 128 per lane), widened once per block, then the
/// two lane pairs of each row added. The offsets `8 · Σ x` go unused.
struct Nib8Simd;

impl Nib8 for Nib8Simd {
    #[inline(always)]
    fn isum<const C: usize, const H: usize>(
        qs: &[u8; 128],
        x: [(&[i8; QK], [i32; H]); C],
    ) -> [[[v128; 2]; H]; C] {
        // `acc[j][k][q]`: part `k`, rows `2q` and `2q + 1`, four 16-bit
        // lanes each.
        let mut acc = [[[i16x8_splat(0); 4]; H]; C];
        let eight = i8x16_splat(8);
        for c in 0..4 {
            let (nl, nh) = nibbles8(qs, c);
            let (nl, nh) = (
                nl.map(|n| i8x16_sub(n, eight)),
                nh.map(|n| i8x16_sub(n, eight)),
            );
            for j in 0..C {
                let (xl, xh) = (splat4(x[j].0, c), splat4(x[j].0, c + 4));
                for h in 0..2 {
                    let l = [
                        i16x8_extmul_low_i8x16(nl[h], xl),
                        i16x8_extmul_high_i8x16(nl[h], xl),
                    ];
                    let u = [
                        i16x8_extmul_low_i8x16(nh[h], xh),
                        i16x8_extmul_high_i8x16(nh[h], xh),
                    ];
                    for e in 0..2 {
                        let q = 2 * h + e;
                        if H == 1 {
                            acc[j][0][q] = i16x8_add(acc[j][0][q], i16x8_add(l[e], u[e]));
                        } else {
                            acc[j][0][q] = i16x8_add(acc[j][0][q], l[e]);
                            acc[j][H - 1][q] = i16x8_add(acc[j][H - 1][q], u[e]);
                        }
                    }
                }
            }
        }
        core::array::from_fn(|j| {
            core::array::from_fn(|k| {
                let w = acc[j][k].map(|v| i32x4_extadd_pairwise_i16x8(v));
                [row_pairs(w[0], w[1]), row_pairs(w[2], w[3])]
            })
        })
    }
}

/// `Q4_0x8` against 8-bit activations.
struct Q4x8<N>(core::marker::PhantomData<N>);

impl<N: Nib8> Packed8<1> for Q4x8<N> {
    type W = BlockQ4_0x8;
    type A = BlockQ8x;

    #[inline(always)]
    fn scales(w: &BlockQ4_0x8) -> [[v128; 2]; 1] {
        [scales8(&w.d)]
    }

    #[inline(always)]
    fn d(a: &BlockQ8x) -> f32 {
        a.d
    }

    #[inline(always)]
    fn isum<const C: usize>(w: &BlockQ4_0x8, x: [&BlockQ8x; C]) -> [[[v128; 2]; 1]; C] {
        N::isum::<C, 1>(&w.qs, x.map(|a| (&a.qs, [8 * a.sum])))
    }
}

/// `Q4_0_16x8` against 8-bit activations with the sums of both halves.
struct Q4_16x8<N>(core::marker::PhantomData<N>);

impl<N: Nib8> Packed8<2> for Q4_16x8<N> {
    type W = BlockQ4_0_16x8;
    type A = BlockQ8h;

    #[inline(always)]
    fn scales(w: &BlockQ4_0_16x8) -> [[v128; 2]; 2] {
        [scales8(&w.d[..8]), scales8(&w.d[8..])]
    }

    #[inline(always)]
    fn d(a: &BlockQ8h) -> f32 {
        a.d
    }

    #[inline(always)]
    fn isum<const C: usize>(w: &BlockQ4_0_16x8, x: [&BlockQ8h; C]) -> [[[v128; 2]; 2]; C] {
        N::isum::<C, 2>(&w.qs, x.map(|a| (&a.qs, [8 * a.sum[0], 8 * a.sum[1]])))
    }
}

/// 14-bit activation values back from their signed digits, for SIMD128
/// `Q8_0x8` panels.
#[derive(Clone, Copy)]
#[repr(C, align(16))]
struct Q14v {
    v: [i16; QK],
    d: f32,
}

/// `v = 128 · hi + lo` of every activation block.
fn q14v(x: &[BlockQ14s]) -> Vec<Q14v> {
    x.iter()
        .map(|a| Q14v {
            v: core::array::from_fn(|i| 128 * i16::from(a.hi[i]) + i16::from(a.lo[i])),
            d: a.d,
        })
        .collect()
}

/// SIMD128 `Q8_0x8`: the weights (stored plus 128) back to signed bytes,
/// widened to 16 bits, against the 14-bit values (`i32x4.dot_i16x8_s`: pair
/// sums below 2 · 128 · 8192), then the two lane pairs of each row added.
struct Q8x8Simd;

impl Packed8<1> for Q8x8Simd {
    type W = BlockQ8_0x8;
    type A = Q14v;

    #[inline(always)]
    fn scales(w: &BlockQ8_0x8) -> [[v128; 2]; 1] {
        [scales8(&w.d)]
    }

    #[inline(always)]
    fn d(a: &Q14v) -> f32 {
        a.d
    }

    #[inline(always)]
    fn isum<const C: usize>(w: &BlockQ8_0x8, x: [&Q14v; C]) -> [[[v128; 2]; 1]; C] {
        let flip = u8x16_splat(0x80);
        // `acc[j][q]`: rows `2q` and `2q + 1`, two 32-bit lanes each.
        let mut acc = [[i32x4_splat(0); 4]; C];
        for g in 0..8 {
            let a = v128_xor(load16_bytes(&w.qs, 32 * g), flip);
            let b = v128_xor(load16_bytes(&w.qs, 32 * g + 16), flip);
            let wq = [
                i16x8_extend_low_i8x16(a),
                i16x8_extend_high_i8x16(a),
                i16x8_extend_low_i8x16(b),
                i16x8_extend_high_i8x16(b),
            ];
            for j in 0..C {
                // SAFETY: `g < 8`, so the four values are in the block.
                let xv = unsafe { v128_load64_splat(x[j].v.as_ptr().add(4 * g).cast()) };
                for q in 0..4 {
                    acc[j][q] = i32x4_add(acc[j][q], i32x4_dot_i16x8(wq[q], xv));
                }
            }
        }
        core::array::from_fn(|j| {
            [[
                row_pairs(acc[j][0], acc[j][1]),
                row_pairs(acc[j][2], acc[j][3]),
            ]]
        })
    }
}

fn q4_0x8_simd128(w: &[BlockQ4_0x8], x: &[BlockQ8x], nb: usize, out: PackedOut<'_>) {
    panel8::<Q4x8<Nib8Simd>, 1, 2>(w, x, nb, out);
}

fn q4_0_16x8_simd128(w: &[BlockQ4_0_16x8], x: &[BlockQ8h], nb: usize, out: PackedOut<'_>) {
    panel8::<Q4_16x8<Nib8Simd>, 2, 2>(w, x, nb, out);
}

fn q8_0x8_simd128(w: &[BlockQ8_0x8], x: &[BlockQ14s], nb: usize, out: PackedOut<'_>) {
    panel8::<Q8x8Simd, 1, 2>(w, &q14v(x), nb, out);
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
        f32_lanes: f32_lanes::<true>,
        f32_gemm: f32_gemm::<true>,
        q8_0_f32: q8_0_f32_panel::<true>,
        q8_0: q8_0_relaxed,
        q4_0,
        q4_1,
        q4_k,
        q4_0_16,
        packing: Some(Packing::Rows8),
        q4_0x4: crate::kernels::packed::q4_0x4_panel,
        q8_0x4: crate::kernels::packed::q8_0x4_panel,
        q4_0x8: q4_0x8_relaxed,
        q8_0x8: q8_0x8_relaxed,
        q4_0_16x4: crate::kernels::packed::q4_0_16x4_panel,
        q4_0_16x8: q4_0_16x8_relaxed,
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
        f32_lanes: f32_lanes::<false>,
        f32_gemm: f32_gemm::<false>,
        q8_0_f32: q8_0_f32_panel::<false>,
        q8_0: q8_0_relaxed,
        q4_0,
        q4_1,
        q4_k,
        q4_0_16,
        packing: Some(Packing::Rows8),
        q4_0x4: crate::kernels::packed::q4_0x4_panel,
        q8_0x4: crate::kernels::packed::q8_0x4_panel,
        q4_0x8: q4_0x8_relaxed,
        q8_0x8: q8_0x8_relaxed,
        q4_0_16x4: crate::kernels::packed::q4_0_16x4_panel,
        q4_0_16x8: q4_0_16x8_relaxed,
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

    /// Q4_0_16 with `relaxed_dot`, the unsigned nibbles being the `0..=127`
    /// operand: lanes 0 and 1 gather block `2b`, lanes 2 and 3 block `2b +
    /// 1`, starting from the offsets `[off[0], 0, off[1], 0]`.
    struct Q4x16Relaxed;

    impl Q4x16 for Q4x16Relaxed {
        type X = (v128, v128, v128);

        #[inline(always)]
        fn x(a: &BlockQ8x16) -> Self::X {
            // SAFETY: `off` holds two i32; zero-extending each to 64 bits
            // puts it in lanes 0 and 2.
            let off = u64x2_extend_low_u32x4(unsafe { v128_load64_zero(a.off.as_ptr().cast()) });
            (load16_bytes(&a.qs, 0), load16_bytes(&a.qs, 16), off)
        }

        #[inline(always)]
        fn isum2(a: &(v128, v128), b: &(v128, v128), x: &Self::X) -> v128 {
            let row = |w: &(v128, v128)| {
                let acc = i32x4_relaxed_dot_i8x16_i7x16_add(x.0, w.0, x.2);
                i32x4_relaxed_dot_i8x16_i7x16_add(x.1, w.1, acc)
            };
            row_pairs(row(a), row(b))
        }
    }

    /// Unsigned nibbles with `relaxed_dot`, the nibbles being the `0..=127`
    /// operand.
    struct NibblesRelaxed;

    impl Nibbles for NibblesRelaxed {
        type X = (v128, v128);

        #[inline(always)]
        fn x(a: &BlockQ8x) -> (v128, v128) {
            (load16_bytes(&a.qs, 0), load16_bytes(&a.qs, 16))
        }

        #[inline(always)]
        fn isum(w: &(v128, v128), x: &(v128, v128)) -> v128 {
            let acc = i32x4_relaxed_dot_i8x16_i7x16_add(x.0, w.0, i32x4_splat(0));
            i32x4_relaxed_dot_i8x16_i7x16_add(x.1, w.1, acc)
        }
    }

    fn q4_0_16(w: &[BlockQ4_0x16], x: &[BlockQ8x16], nb: usize, out: &mut [f32]) {
        panel_tiled::<Q4_16Tile<Q4x16Relaxed>>(w.as_chunks::<2>().0, nb, x, nb, out);
    }

    fn q4_1(w: &[BlockQ4_1], x: &[BlockQ8x], nb: usize, out: &mut [f32]) {
        panel_tiled::<Q4_1Tile<NibblesRelaxed>>(w, nb, x, nb, out);
    }

    fn q4_k(w: &[BlockQ4K], x: &[BlockQ8x], nb: usize, out: &mut [f32]) {
        panel_tiled::<Q4KTile<NibblesRelaxed>>(w, nb / scalar::Q4K_SUBS, x, nb, out);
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

    /// Nibble sums with `relaxed_dot`, the nibbles being the `0..=127`
    /// operand: each 32-bit lane is one row's four products, the sums start
    /// at `-8 · Σ x`.
    struct Nib8Relaxed;

    impl Nib8 for Nib8Relaxed {
        #[inline(always)]
        fn isum<const C: usize, const H: usize>(
            qs: &[u8; 128],
            x: [(&[i8; QK], [i32; H]); C],
        ) -> [[[v128; 2]; H]; C] {
            let mut acc: [[[v128; 2]; H]; C] =
                core::array::from_fn(|j| core::array::from_fn(|k| [i32x4_splat(-x[j].1[k]); 2]));
            for c in 0..4 {
                let (nl, nh) = nibbles8(qs, c);
                for j in 0..C {
                    let (xl, xh) = (splat4(x[j].0, c), splat4(x[j].0, c + 4));
                    for h in 0..2 {
                        acc[j][0][h] = i32x4_relaxed_dot_i8x16_i7x16_add(xl, nl[h], acc[j][0][h]);
                        acc[j][H - 1][h] =
                            i32x4_relaxed_dot_i8x16_i7x16_add(xh, nh[h], acc[j][H - 1][h]);
                    }
                }
            }
            acc
        }
    }

    /// The unsigned digits of 14-bit activations, for relaxed `Q8_0x8`
    /// panels: `v + 8192 = 128 · uhi + ulo`, both in `0..=127`.
    #[derive(Clone, Copy)]
    #[repr(C, align(16))]
    struct Q14u {
        uhi: [i8; QK],
        ulo: [i8; QK],
        d: f32,
    }

    /// The unsigned digits of every activation block, from the signed ones
    /// (`v = 128 · hi + lo`, `lo` in `-64..=63`): `ulo = lo mod 128`, `uhi =
    /// hi + 64`, less one when `lo` is negative (`hi` reaches 64 only with
    /// a negative `lo`, so no step overflows).
    fn q14u(x: &[BlockQ14s]) -> Vec<Q14u> {
        x.iter()
            .map(|a| Q14u {
                uhi: core::array::from_fn(|i| (a.hi[i] + (a.lo[i] >> 7)) + 64),
                ulo: core::array::from_fn(|i| a.lo[i] & 0x7f),
                d: a.d,
            })
            .collect()
    }

    /// `Q8_0x8` with `relaxed_dot`: the weights (stored plus 128) back to
    /// signed bytes against the unsigned digits, `Σ w · v = 128 · Σ w · uhi +
    /// Σ w · ulo - 8192 · Σ w`, `Σ w` taken once per block against ones.
    struct Q8x8Relaxed;

    impl Packed8<1> for Q8x8Relaxed {
        type W = BlockQ8_0x8;
        type A = Q14u;

        #[inline(always)]
        fn scales(w: &BlockQ8_0x8) -> [[v128; 2]; 1] {
            [scales8(&w.d)]
        }

        #[inline(always)]
        fn d(a: &Q14u) -> f32 {
            a.d
        }

        #[inline(always)]
        fn isum<const C: usize>(w: &BlockQ8_0x8, x: [&Q14u; C]) -> [[[v128; 2]; 1]; C] {
            let (flip, ones, zero) = (u8x16_splat(0x80), i8x16_splat(1), i32x4_splat(0));
            let mut wsum = [zero; 2];
            let mut hi = [[zero; 2]; C];
            let mut lo = [[zero; 2]; C];
            for g in 0..8 {
                let wv = [
                    v128_xor(load16_bytes(&w.qs, 32 * g), flip),
                    v128_xor(load16_bytes(&w.qs, 32 * g + 16), flip),
                ];
                for h in 0..2 {
                    wsum[h] = i32x4_relaxed_dot_i8x16_i7x16_add(wv[h], ones, wsum[h]);
                }
                for j in 0..C {
                    let (uh, ul) = (splat4(&x[j].uhi, g), splat4(&x[j].ulo, g));
                    for h in 0..2 {
                        hi[j][h] = i32x4_relaxed_dot_i8x16_i7x16_add(wv[h], uh, hi[j][h]);
                        lo[j][h] = i32x4_relaxed_dot_i8x16_i7x16_add(wv[h], ul, lo[j][h]);
                    }
                }
            }
            let off = wsum.map(|s| i32x4_shl(s, 13));
            core::array::from_fn(|j| {
                [core::array::from_fn(|h| {
                    i32x4_sub(i32x4_add(i32x4_shl(hi[j][h], 7), lo[j][h]), off[h])
                })]
            })
        }
    }

    fn q4_0x8_relaxed(w: &[BlockQ4_0x8], x: &[BlockQ8x], nb: usize, out: PackedOut<'_>) {
        panel8::<Q4x8<Nib8Relaxed>, 1, 4>(w, x, nb, out);
    }

    fn q4_0_16x8_relaxed(w: &[BlockQ4_0_16x8], x: &[BlockQ8h], nb: usize, out: PackedOut<'_>) {
        panel8::<Q4_16x8<Nib8Relaxed>, 2, 2>(w, x, nb, out);
    }

    fn q8_0x8_relaxed(w: &[BlockQ8_0x8], x: &[BlockQ14s], nb: usize, out: PackedOut<'_>) {
        panel8::<Q8x8Relaxed, 1, 2>(w, &q14u(x), nb, out);
    }
}
