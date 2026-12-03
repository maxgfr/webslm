//! aarch64 NEON kernels: baseline Advanced SIMD, `dotprod` (`sdot`) and
//! `i8mm` (`smmla`, prefill).
//!
//! Quantized dot products follow ggml's NEON kernels (ggml-cpu quants,
//! MIT): Q4_0 nibbles are unpacked to signed bytes and multiplied against
//! the 8-bit activations. The float combination of block results follows
//! the scalar reference (see `super`), so every table here reproduces it
//! bit for bit (f32 kernels: deterministic tables only).
//!
//! Helpers are `unsafe fn`s: NEON is part of the aarch64 baseline, so their
//! only requirements are the pointer contracts they document and, for
//! `dotprod` and `i8mm` helpers, the features their tables are gated on.

// Adapted in part from ggml (ggml/src/ggml-cpu/arch/arm/quants.c and
// arch/arm/repack.cpp), licensed under MIT. See THIRD_PARTY.md.

use core::arch::aarch64::*;
use core::arch::asm;

use webslm_core::quant::{BlockQ4_0, BlockQ4_0x16, BlockQ4_1, BlockQ4K, BlockQ8_0, QK};

use super::act::{BlockQ8x, BlockQ8x16, BlockQ14x, Q14_MAX, Q14_OFFSET, f16_to_f32};
use super::gemm::{self, GEMM_PANEL, GemmRows, GemmTile};
use super::packed::{
    self, BlockQ4_0_16x4, BlockQ4_0x4, BlockQ8_0x4, PackedOut, Packing, Pair8 as PackedPair8,
    Pair14 as PackedPair14,
};
use super::{
    F32Tile, Kernels, LaneRow, TileRow, f32_lanes_tiled, f32_panel_tiled, q8_0_f32_panel_tiled,
    scalar,
};
use crate::isa::Isa;

pub(super) fn table(isa: Isa, deterministic: bool) -> &'static Kernels {
    match (isa, deterministic) {
        (Isa::Neon, false) => &NEON_FAST,
        (Isa::Neon, true) => &NEON_DET,
        (Isa::NeonDotprod, false) => &DOTPROD_FAST,
        (Isa::NeonDotprod, true) => &DOTPROD_DET,
        (Isa::NeonI8mm, false) => &I8MM_FAST,
        _ => &I8MM_DET,
    }
}

macro_rules! tables {
    (
        $fast:ident, $det:ident, $isa:expr, $q8:path, $q4:path, $q41:path, $q4k:path, $q416:path,
        $packing:expr, $q4x4:path, $q8x4:path, $q416x4:path
    ) => {
        static $fast: Kernels = Kernels {
            isa: $isa,
            fused: true,
            dot: dot::<true>,
            axpy: axpy::<true>,
            quantize8,
            quantize14,
            f32_panel: f32_panel::<true>,
            f32_lanes: f32_lanes::<true>,
            f32_gemm: f32_gemm::<true>,
            q8_0_f32: q8_0_f32_panel::<true>,
            q8_0: $q8,
            q4_0: $q4,
            q4_1: $q41,
            q4_k: $q4k,
            q4_0_16: $q416,
            packing: $packing,
            q4_0x4: $q4x4,
            q8_0x4: $q8x4,
            q4_0x8: packed::q4_0x8_panel,
            q8_0x8: packed::q8_0x8_panel,
            q4_0_16x4: $q416x4,
            q4_0_16x8: packed::q4_0_16x8_panel,
        };
        static $det: Kernels = Kernels {
            isa: $isa,
            fused: false,
            dot: dot::<false>,
            axpy: axpy::<false>,
            quantize8,
            quantize14,
            f32_panel: f32_panel::<false>,
            f32_lanes: f32_lanes::<false>,
            f32_gemm: f32_gemm::<false>,
            q8_0_f32: q8_0_f32_panel::<false>,
            q8_0: $q8,
            q4_0: $q4,
            q4_1: $q41,
            q4_k: $q4k,
            q4_0_16: $q416,
            packing: $packing,
            q4_0x4: $q4x4,
            q8_0x4: $q8x4,
            q4_0x8: packed::q4_0x8_panel,
            q8_0x8: packed::q8_0x8_panel,
            q4_0_16x4: $q416x4,
            q4_0_16x8: packed::q4_0_16x8_panel,
        };
    };
}

tables!(
    NEON_FAST,
    NEON_DET,
    Isa::Neon,
    q8_0_neon,
    q4_0_neon,
    q4_1_neon,
    q4_k_neon,
    q4_0_16_neon,
    None,
    packed::q4_0x4_panel,
    packed::q8_0x4_panel,
    packed::q4_0_16x4_panel
);
tables!(
    DOTPROD_FAST,
    DOTPROD_DET,
    Isa::NeonDotprod,
    q8_0_dotprod,
    q4_0_dotprod,
    q4_1_dotprod,
    q4_k_dotprod,
    q4_0_16_dotprod,
    Some(Packing::Rows4),
    q4_0x4_dotprod,
    q8_0x4_dotprod,
    q4_0_16x4_dotprod
);
tables!(
    I8MM_FAST,
    I8MM_DET,
    Isa::NeonI8mm,
    q8_0_i8mm,
    q4_0_i8mm,
    q4_1_dotprod,
    q4_k_dotprod,
    q4_0_16_i8mm,
    Some(Packing::Rows4),
    q4_0x4_i8mm,
    q8_0x4_i8mm,
    q4_0_16x4_i8mm
);

// ---- f32 -------------------------------------------------------------

/// `acc + a * b`, fused or as a multiply then an add.
#[inline(always)]
unsafe fn madd<const FMA: bool>(acc: float32x4_t, a: float32x4_t, b: float32x4_t) -> float32x4_t {
    // SAFETY: NEON is part of the aarch64 baseline.
    unsafe {
        if FMA {
            vfmaq_f32(acc, a, b)
        } else {
            vaddq_f32(acc, vmulq_f32(a, b))
        }
    }
}

/// The reference 16-lane combination of `[l0..l3]`, `[l4..l7]`,
/// `[l8..l11]`, `[l12..l15]`.
#[inline(always)]
unsafe fn reduce16(a: [float32x4_t; 4]) -> f32 {
    // SAFETY: NEON is part of the aarch64 baseline.
    unsafe {
        let v4 = vaddq_f32(vaddq_f32(a[0], a[2]), vaddq_f32(a[1], a[3]));
        let v2 = vadd_f32(vget_low_f32(v4), vget_high_f32(v4));
        vget_lane_f32::<0>(v2) + vget_lane_f32::<1>(v2)
    }
}

/// Loads 16 floats.
///
/// # Safety
///
/// `p` must be valid for reading 16 floats.
#[inline(always)]
unsafe fn load16(p: *const f32) -> [float32x4_t; 4] {
    // SAFETY: the caller guarantees 16 readable floats.
    unsafe {
        [
            vld1q_f32(p),
            vld1q_f32(p.add(4)),
            vld1q_f32(p.add(8)),
            vld1q_f32(p.add(12)),
        ]
    }
}

fn dot<const FMA: bool>(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let full = n - n % 16;
    // SAFETY: loads stay below `full <= n`; NEON is baseline.
    let head = unsafe {
        let mut acc = [vdupq_n_f32(0.0); 4];
        let mut i = 0;
        while i < full {
            let (x, y) = (load16(a.as_ptr().add(i)), load16(b.as_ptr().add(i)));
            for l in 0..4 {
                acc[l] = madd::<FMA>(acc[l], x[l], y[l]);
            }
            i += 16;
        }
        reduce16(acc)
    };
    head + scalar::tail_dot(&a[full..n], &b[full..n])
}

fn axpy<const FMA: bool>(a: f32, x: &[f32], y: &mut [f32]) {
    let n = x.len().min(y.len());
    let full = n - n % 4;
    // SAFETY: accesses stay below `full <= n`; NEON is baseline.
    unsafe {
        let va = vdupq_n_f32(a);
        let mut i = 0;
        while i < full {
            let py = y.as_mut_ptr().add(i);
            vst1q_f32(
                py,
                madd::<FMA>(vld1q_f32(py), va, vld1q_f32(x.as_ptr().add(i))),
            );
            i += 4;
        }
    }
    for (o, &v) in y[full..n].iter_mut().zip(&x[full..n]) {
        *o += a * v;
    }
}

/// NEON f32 tiles, fused (`FMA`) or not.
struct NeonTile<const FMA: bool>;

/// Weight rows NEON tiles read 16 values at a time.
trait NeonRow<'a>: TileRow<'a> {
    /// Values `i..i + 16`.
    ///
    /// # Safety
    ///
    /// `i + 16` values must exist.
    unsafe fn load16(self, i: usize) -> [float32x4_t; 4];
}

impl<'a> NeonRow<'a> for &'a [f32] {
    #[inline(always)]
    unsafe fn load16(self, i: usize) -> [float32x4_t; 4] {
        // SAFETY: the caller guarantees 16 values from `i`.
        unsafe { load16(self.as_ptr().add(i)) }
    }
}

impl<'a> NeonRow<'a> for LaneRow<'a> {
    #[inline(always)]
    unsafe fn load16(self, i: usize) -> [float32x4_t; 4] {
        // SAFETY: the caller guarantees 16 values from `i`.
        unsafe { load16(self.0.as_ptr().add(i)) }
    }
}

impl<'a> NeonRow<'a> for &'a [BlockQ8_0] {
    /// Dequantized in registers: `f32(q) · d` (exact).
    #[inline(always)]
    unsafe fn load16(self, i: usize) -> [float32x4_t; 4] {
        // SAFETY: the caller guarantees 16 values from `i` (a multiple of
        // 16, so within one block); NEON is baseline.
        unsafe {
            let b = self.get_unchecked(i / QK);
            let d = vdupq_n_f32(f16_to_f32(b.d));
            let q = vld1q_s8(b.qs.as_ptr().add(i % QK));
            let lo = vmovl_s8(vget_low_s8(q));
            let hi = vmovl_high_s8(q);
            let f = |v: int32x4_t| vmulq_f32(vcvtq_f32_s32(v), d);
            [
                f(vmovl_s16(vget_low_s16(lo))),
                f(vmovl_high_s16(lo)),
                f(vmovl_s16(vget_low_s16(hi))),
                f(vmovl_high_s16(hi)),
            ]
        }
    }
}

impl<'a, W: NeonRow<'a>, const FMA: bool> F32Tile<W> for NeonTile<FMA> {
    #[inline(always)]
    unsafe fn tile<const R: usize, const C: usize>(w: [W; R], x: [&[f32]; C]) -> [[f32; C]; R] {
        let n = w[0].values();
        let full = n - n % 16;
        // SAFETY: every row holds `n` values (caller contract); loads stay
        // below `full`. NEON is baseline.
        let heads = unsafe {
            let mut acc = [[[vdupq_n_f32(0.0); 4]; C]; R];
            let mut i = 0;
            while i < full {
                let wv: [[float32x4_t; 4]; R] = core::array::from_fn(|r| w[r].load16(i));
                let xv: [[float32x4_t; 4]; C] =
                    core::array::from_fn(|c| load16(x[c].as_ptr().add(i)));
                for r in 0..R {
                    for c in 0..C {
                        for l in 0..4 {
                            acc[r][c][l] = madd::<FMA>(acc[r][c][l], xv[c][l], wv[r][l]);
                        }
                    }
                }
                i += 16;
            }
            // In the lane layout, vector `q` holds lanes `q + 4t`: transposed,
            // the vectors hold the lanes in order.
            acc.map(|row| {
                row.map(|a| {
                    if W::LANES {
                        reduce16(transpose4(a))
                    } else {
                        reduce16(a)
                    }
                })
            })
        };
        core::array::from_fn(|r| {
            core::array::from_fn(|c| {
                heads[r][c] + scalar::tail_dot(&x[c][full..n], w[r].tail(full))
            })
        })
    }
}

fn f32_panel<const FMA: bool>(w: &[f32], x: &[f32], k: usize, out: &mut [f32]) {
    // SAFETY: NEON is baseline.
    unsafe { f32_panel_tiled::<NeonTile<FMA>>(w, x, k, out) }
}

fn f32_lanes<const FMA: bool>(w: &[f32], x: &[f32], k: usize, out: &mut [f32]) {
    // SAFETY: NEON is baseline.
    unsafe { f32_lanes_tiled::<NeonTile<FMA>>(w, x, k, out) }
}

fn q8_0_f32_panel<const FMA: bool>(w: &[BlockQ8_0], x: &[f32], k: usize, out: &mut [f32]) {
    // SAFETY: NEON is baseline.
    unsafe { q8_0_f32_panel_tiled::<NeonTile<FMA>>(w, x, k, out) }
}

// ---- f32 GEMM --------------------------------------------------------

/// NEON tiles of the f32 GEMM (see `super::gemm`), fused (`FMA`) or not:
/// four activation rows per vector, each step multiplying them by one
/// value of a weight row taken from a lane (`fmla v.4s, v.4s, v.s[l]`),
/// four values of a weight row (one per lane sum of the pass) loaded at a
/// time.
struct NeonGemm<const FMA: bool>;

/// `acc + x · w[L]`, fused or as a multiply then an add.
#[inline(always)]
unsafe fn madd_lane<const FMA: bool, const L: i32>(
    acc: float32x4_t,
    x: float32x4_t,
    w: float32x4_t,
) -> float32x4_t {
    // SAFETY: NEON is part of the aarch64 baseline.
    unsafe {
        if FMA {
            vfmaq_laneq_f32::<L>(acc, x, w)
        } else {
            vaddq_f32(acc, vmulq_laneq_f32::<L>(x, w))
        }
    }
}

/// Pass `G` of a NEON GEMM tile over the first `full` values (a multiple
/// of 16), weight rows in the lane layout: `acc[t][r][v]` holds lane `G +
/// 4t`'s sums of weight row `r` for the four activation rows of vector
/// `v`; the caller combines them (see `super::gemm`).
///
/// # Safety
///
/// As [`GemmTile::tile`], with `full <= k`.
#[inline(always)]
unsafe fn gemm_pass<const FMA: bool, const R: usize, const V: usize, const G: usize>(
    w: [*const f32; R],
    x: [*const f32; V],
    full: usize,
) -> [[[float32x4_t; V]; R]; 4] {
    // SAFETY: the caller guarantees `full <= k` values per weight row and
    // the packed activation values; NEON is baseline.
    unsafe {
        let mut acc = [[[vdupq_n_f32(0.0); V]; R]; 4];
        // Position `j` of the weight rows (lanes `G + 4t` of a chunk), slot
        // `s` of the packed activations (`gemm_slot`, the pass's values in
        // order). The bound on `s` rather than `j` gives LLVM a loop that
        // runs about 20% faster.
        let (mut j, mut s) = (4 * G, G * full / 4);
        while s < (G + 1) * full / 4 {
            let wv: [float32x4_t; R] = core::array::from_fn(|r| vld1q_f32(w[r].add(j)));
            macro_rules! step {
                ($q:literal) => {{
                    let xv: [float32x4_t; V] =
                        core::array::from_fn(|v| vld1q_f32(x[v].add((s + $q) * GEMM_PANEL)));
                    for r in 0..R {
                        for v in 0..V {
                            acc[$q][r][v] = madd_lane::<FMA, $q>(acc[$q][r][v], xv[v], wv[r]);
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
        acc
    }
}

/// `[a, b, c, d]` transposed: lane `j` of vector `q` becomes lane `q` of
/// vector `j`.
///
/// # Safety
///
/// None beyond NEON, which aarch64 always has.
#[inline(always)]
unsafe fn transpose4([a, b, c, d]: [float32x4_t; 4]) -> [float32x4_t; 4] {
    // SAFETY: NEON is baseline.
    unsafe {
        let pairs = |x: float32x4_t| vreinterpretq_f64_f32(x);
        let (ab_lo, ab_hi) = (pairs(vzip1q_f32(a, b)), pairs(vzip2q_f32(a, b)));
        let (cd_lo, cd_hi) = (pairs(vzip1q_f32(c, d)), pairs(vzip2q_f32(c, d)));
        [
            vreinterpretq_f32_f64(vzip1q_f64(ab_lo, cd_lo)),
            vreinterpretq_f32_f64(vzip2q_f64(ab_lo, cd_lo)),
            vreinterpretq_f32_f64(vzip1q_f64(ab_hi, cd_hi)),
            vreinterpretq_f32_f64(vzip2q_f64(ab_hi, cd_hi)),
        ]
    }
}

/// Stores a tile's outputs: `y[r][v]` holds outputs `(i0 + 4v + j, r0 +
/// r)` in lane `j`. Up to four weight rows at a time are transposed in
/// registers and stored as one vector (or its first lanes) per activation
/// row.
#[inline(always)]
fn store_tile<const R: usize, const V: usize>(
    out: &mut PackedOut<'_>,
    y: &[[float32x4_t; V]; R],
    r0: usize,
    i0: usize,
) {
    for v in 0..V {
        for r in (0..R).step_by(4) {
            let n = (R - r).min(4);
            // SAFETY: NEON is baseline.
            let zero = unsafe { vdupq_n_f32(0.0) };
            let at = |q: usize| if q < n { y[r + q][v] } else { zero };
            // SAFETY: NEON is baseline.
            let t = unsafe { transpose4([at(0), at(1), at(2), at(3)]) };
            for (j, t) in t.into_iter().enumerate() {
                let i = i0 + 4 * v + j;
                // SAFETY: each pointer of `rows_ptr::<N>` points to `N`
                // writable values, the stores write the first `N` lanes;
                // NEON is baseline.
                let stored = unsafe {
                    match n {
                        4 => out.rows_ptr::<4>(r0 + r, i).map(|p| vst1q_f32(p, t)),
                        3 => out.rows_ptr::<3>(r0 + r, i).map(|p| {
                            vst1_f32(p, vget_low_f32(t));
                            vst1q_lane_f32::<2>(p.add(2), t);
                        }),
                        2 => out
                            .rows_ptr::<2>(r0 + r, i)
                            .map(|p| vst1_f32(p, vget_low_f32(t))),
                        _ => None,
                    }
                };
                if stored.is_none() {
                    // SAFETY: NEON is baseline.
                    for (q, y) in unsafe { lanes(t) }.into_iter().enumerate().take(n) {
                        out.set(r0 + r + q, i, y);
                    }
                }
            }
        }
    }
}

impl<const FMA: bool> GemmTile for NeonGemm<FMA> {
    const WIDTH: usize = 4;
    const VECS: usize = 2;
    const REST: usize = 3;
    type Rows = NeonTile<FMA>;

    fn rows(v: usize) -> usize {
        // Accumulators + weight vectors + activation vectors of a pass
        // within the 32 registers: 20 + 5 + 1, 24 + 3 + 2, 24 + 2 + 3.
        [5, 3, 2][v.clamp(1, 3) - 1]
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
        // SAFETY: the caller's contract; NEON is baseline.
        let y: [[float32x4_t; V]; R] = unsafe {
            // Each pass's four lane sums, combined once all four passes
            // have run into `(v4[0] + v4[2]) + (v4[1] + v4[3])`, `v4[G]`
            // being `(acc[0] + acc[2]) + (acc[1] + acc[3])` of pass `G`.
            // The sums go through memory (`black_box`): kept in registers,
            // they would push the next pass's accumulators out of them.
            // Combining each pass's sums as it ends rather than after the
            // last one measured 5-9% slower.
            let keep = core::hint::black_box::<[[[float32x4_t; V]; R]; 4]>;
            let p0 = keep(gemm_pass::<FMA, R, V, 0>(w, x, full));
            let p2 = keep(gemm_pass::<FMA, R, V, 2>(w, x, full));
            let p1 = keep(gemm_pass::<FMA, R, V, 1>(w, x, full));
            let p3 = gemm_pass::<FMA, R, V, 3>(w, x, full);
            let v4 = |p: &[[[float32x4_t; V]; R]; 4], r: usize, v: usize| {
                vaddq_f32(
                    vaddq_f32(p[0][r][v], p[2][r][v]),
                    vaddq_f32(p[1][r][v], p[3][r][v]),
                )
            };
            core::array::from_fn(|r| {
                core::array::from_fn(|v| {
                    let head = vaddq_f32(
                        vaddq_f32(v4(&p0, r, v), v4(&p2, r, v)),
                        vaddq_f32(v4(&p1, r, v), v4(&p3, r, v)),
                    );
                    // The trailing products, in order, one activation row
                    // per lane.
                    let mut tail = vdupq_n_f32(0.0);
                    for j in full..k {
                        let xv = vld1q_f32(x[v].add(j * GEMM_PANEL));
                        tail = vaddq_f32(tail, vmulq_f32(xv, vdupq_n_f32(*w[r].add(j))));
                    }
                    vaddq_f32(head, tail)
                })
            })
        };
        store_tile(out, &y, r0, i0);
    }
}

fn f32_gemm<const FMA: bool>(w: &[f32], ldw: usize, x: &GemmRows, out: PackedOut<'_>) {
    // SAFETY: NEON is baseline.
    unsafe { gemm::gemm::<NeonGemm<FMA>>(w, ldw, x, out) }
}

// ---- Activation quantization -----------------------------------------

/// `max |x|` over 32 floats.
///
/// # Safety
///
/// None beyond NEON, which aarch64 always has.
#[inline(always)]
unsafe fn amax32(v: &[float32x4_t; 8]) -> f32 {
    // SAFETY: NEON is baseline.
    unsafe {
        let mut amax = vabsq_f32(v[0]);
        for vj in &v[1..] {
            amax = vmaxq_f32(amax, vabsq_f32(*vj));
        }
        vmaxvq_f32(amax)
    }
}

/// Loads 32 floats.
///
/// # Safety
///
/// None: the array reference guarantees 32 readable floats.
#[inline(always)]
unsafe fn load32(xs: &[f32; 32]) -> [float32x4_t; 8] {
    // SAFETY: `xs` holds 32 floats.
    unsafe { core::array::from_fn(|j| vld1q_f32(xs.as_ptr().add(4 * j))) }
}

fn quantize8(x: &[f32], out: &mut [BlockQ8x]) {
    for (xs, block) in x.as_chunks::<32>().0.iter().zip(out) {
        // SAFETY: `block.qs` holds 32 bytes; NEON is baseline.
        unsafe {
            let v = load32(xs);
            let d = amax32(&v) / 127.0;
            let id = if d != 0.0 { 1.0 / d } else { 0.0 };
            let vid = vdupq_n_f32(id);
            // Round to nearest, ties to even, like `round_ties_even`.
            let q: [int32x4_t; 8] = core::array::from_fn(|j| vcvtnq_s32_f32(vmulq_f32(v[j], vid)));
            let mut sum = vaddq_s32(q[0], q[1]);
            for qj in &q[2..] {
                sum = vaddq_s32(sum, *qj);
            }
            let h: [int16x8_t; 4] = core::array::from_fn(|j| {
                vcombine_s16(vqmovn_s32(q[2 * j]), vqmovn_s32(q[2 * j + 1]))
            });
            vst1q_s8(
                block.qs.as_mut_ptr(),
                vcombine_s8(vqmovn_s16(h[0]), vqmovn_s16(h[1])),
            );
            vst1q_s8(
                block.qs.as_mut_ptr().add(16),
                vcombine_s8(vqmovn_s16(h[2]), vqmovn_s16(h[3])),
            );
            block.d = d;
            block.sum = vaddvq_s32(sum);
        }
    }
}

fn quantize14(x: &[f32], out: &mut [BlockQ14x]) {
    for (xs, block) in x.as_chunks::<32>().0.iter().zip(out) {
        // SAFETY: the block arrays hold 32 values each; NEON is baseline.
        unsafe {
            let v = load32(xs);
            let d = amax32(&v) / Q14_MAX;
            let id = if d != 0.0 { 1.0 / d } else { 0.0 };
            let vid = vdupq_n_f32(id);
            let (c64, offset, mask) = (vdupq_n_s32(64), vdupq_n_s32(Q14_OFFSET), vdupq_n_s32(127));
            let mut digits = [[vdupq_n_s32(0); 8]; 4];
            let mut vs = [vdupq_n_s32(0); 8];
            for j in 0..8 {
                // Round to nearest, ties to even, like the reference; then
                // the integer digit arithmetic of `q14_digits`.
                let q = vcvtnq_s32_f32(vmulq_f32(v[j], vid));
                let hi = vshrq_n_s32::<7>(vaddq_s32(q, c64));
                let u = vaddq_s32(q, offset);
                vs[j] = q;
                digits[0][j] = hi;
                digits[1][j] = vsubq_s32(q, vshlq_n_s32::<7>(hi));
                digits[2][j] = vshrq_n_s32::<7>(u);
                digits[3][j] = vandq_s32(u, mask);
            }
            for j in 0..4 {
                let v16 = vcombine_s16(vmovn_s32(vs[2 * j]), vmovn_s32(vs[2 * j + 1]));
                vst1q_s16(block.v.as_mut_ptr().add(8 * j), v16);
            }
            let narrow8 = |a: &[int32x4_t; 8], half: usize| {
                let lo = vcombine_s16(vmovn_s32(a[4 * half]), vmovn_s32(a[4 * half + 1]));
                let hi = vcombine_s16(vmovn_s32(a[4 * half + 2]), vmovn_s32(a[4 * half + 3]));
                vcombine_s8(vmovn_s16(lo), vmovn_s16(hi))
            };
            for (dst, src) in [
                (&mut block.hi, &digits[0]),
                (&mut block.lo, &digits[1]),
                (&mut block.uhi, &digits[2]),
                (&mut block.ulo, &digits[3]),
            ] {
                vst1q_s8(dst.as_mut_ptr(), narrow8(src, 0));
                vst1q_s8(dst.as_mut_ptr().add(16), narrow8(src, 1));
            }
            block.d = d;
        }
    }
}

// ---- Quantized panels -------------------------------------------------

/// f16 scales of four blocks to f32 with `fcvtl` (base Advanced SIMD):
/// a widening conversion, exact for every finite value like
/// `act::f16_to_f32` (Rust never sets the flush-to-zero bits).
#[inline(always)]
unsafe fn scales4(h: [u16; 4]) -> float32x4_t {
    // SAFETY: reads the four values of a local array; NEON is baseline.
    unsafe { vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(h.as_ptr()))) }
}

/// f16 scales of eight blocks to f32, as lanes `0..4` and `4..8` (see
/// [`scales4`]).
#[inline(always)]
unsafe fn scales8(h: [u16; 8]) -> (float32x4_t, float32x4_t) {
    // SAFETY: reads the eight values of a local array; NEON is baseline.
    unsafe {
        let h = vld1q_u16(h.as_ptr());
        (
            vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(h))),
            vcvt_high_f32_f16(vreinterpretq_f16_u16(h)),
        )
    }
}

/// Sums each of four vectors: `[Σp0, Σp1, Σp2, Σp3]` (exact).
#[inline(always)]
unsafe fn hsum4(p: [int32x4_t; 4]) -> int32x4_t {
    // SAFETY: NEON is baseline.
    unsafe { vpaddq_s32(vpaddq_s32(p[0], p[1]), vpaddq_s32(p[2], p[3])) }
}

/// Loads 32 signed bytes as two vectors.
#[inline(always)]
unsafe fn load_i8x32(p: &[i8; 32]) -> (int8x16_t, int8x16_t) {
    // SAFETY: 32 readable bytes.
    unsafe { (vld1q_s8(p.as_ptr()), vld1q_s8(p.as_ptr().add(16))) }
}

/// The 32 signed values of a Q8_0 block.
#[inline(always)]
unsafe fn q8_values(b: &BlockQ8_0) -> (int8x16_t, int8x16_t) {
    // SAFETY: NEON is baseline.
    unsafe { load_i8x32(&b.qs) }
}

/// The 32 values of a Q4_0 block, unpacked to signed bytes.
#[inline(always)]
unsafe fn q4_values(b: &BlockQ4_0) -> (int8x16_t, int8x16_t) {
    // SAFETY: `qs` holds 16 bytes; NEON is baseline.
    unsafe {
        let q = vld1q_u8(b.qs.as_ptr());
        let eight = vdupq_n_s8(8);
        let lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q, vdupq_n_u8(0x0f))), eight);
        let hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(q)), eight);
        (lo, hi)
    }
}

/// Integer dot product of 32 signed bytes, as four partial sums, without
/// `dotprod`: widening multiplies, pairwise accumulation.
#[inline(always)]
unsafe fn idot_neon(w: (int8x16_t, int8x16_t), x: (int8x16_t, int8x16_t)) -> int32x4_t {
    // SAFETY: NEON is baseline.
    unsafe {
        let acc = vpaddlq_s16(vmull_s8(vget_low_s8(w.0), vget_low_s8(x.0)));
        let acc = vpadalq_s16(acc, vmull_high_s8(w.0, x.0));
        let acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(w.1), vget_low_s8(x.1)));
        vpadalq_s16(acc, vmull_high_s8(w.1, x.1))
    }
}

/// Integer dot product of 32 signed bytes with `sdot`.
///
/// # Safety
///
/// The CPU must support `dotprod`.
#[inline]
#[target_feature(enable = "dotprod")]
unsafe fn idot_dotprod(w: (int8x16_t, int8x16_t), x: (int8x16_t, int8x16_t)) -> int32x4_t {
    vdotq_s32(vdotq_s32(vdupq_n_s32(0), w.0, x.0), w.1, x.1)
}

/// Four weight rows against one activation row, one output per lane:
/// `Σ_b (d_w · d_x) · isum` in block order. `$values` unpacks a weight
/// block, `$isum` turns it and an activation block into four partial sums.
macro_rules! rows4 {
    ($name:ident, [$($feature:literal)?], $block:ty, $act:ty, $values:ident, $isum:expr) => {
        /// # Safety
        ///
        /// Every row must hold `x.len()` blocks, and the CPU must support
        /// the features this function is compiled with.
        $(#[target_feature(enable = $feature)])?
        #[inline]
        unsafe fn $name(w: [&[$block]; 4], x: &[$act]) -> float32x4_t {
            // SAFETY: guaranteed by the caller.
            unsafe {
                let mut acc = vdupq_n_f32(0.0);
                for (b, xb) in x.iter().enumerate() {
                    debug_assert!(w.iter().all(|r| r.len() == x.len()));
            let (b0, b1, b2, b3) = (
                w[0].get_unchecked(b),
                w[1].get_unchecked(b),
                w[2].get_unchecked(b),
                w[3].get_unchecked(b),
            );
                    let p = [
                        $isum($values(b0), xb),
                        $isum($values(b1), xb),
                        $isum($values(b2), xb),
                        $isum($values(b3), xb),
                    ];
                    let isum = vcvtq_f32_s32(hsum4(p));
                    let dw = scales4([b0.d, b1.d, b2.d, b3.d]);
                    let d = vmulq_f32(dw, vdupq_n_f32(xb.d));
                    acc = vaddq_f32(acc, vmulq_f32(d, isum));
                }
                acc
            }
        }
    };
}

/// `Σ w · v` of 14-bit activations from their signed digits: `128 · Σ w ·
/// hi + Σ w · lo`, with `$idot` for the 8-bit dot products.
macro_rules! isum14 {
    ($idot:ident) => {
        |w: (int8x16_t, int8x16_t), x: &BlockQ14x| {
            let hi = $idot(w, load_i8x32(&x.hi));
            let lo = $idot(w, load_i8x32(&x.lo));
            vaddq_s32(lo, vshlq_n_s32::<7>(hi))
        }
    };
}

/// `Σ w · q` of 8-bit activations.
macro_rules! isum8 {
    ($idot:ident) => {
        |w: (int8x16_t, int8x16_t), x: &BlockQ8x| $idot(w, load_i8x32(&x.qs))
    };
}

rows4!(
    rows4_q8_neon,
    [],
    BlockQ8_0,
    BlockQ14x,
    q8_values,
    isum14!(idot_neon)
);
rows4!(
    rows4_q4_neon,
    [],
    BlockQ4_0,
    BlockQ8x,
    q4_values,
    isum8!(idot_neon)
);
rows4!(
    rows4_q8_dotprod,
    ["dotprod"],
    BlockQ8_0,
    BlockQ14x,
    q8_values,
    isum14!(idot_dotprod)
);
rows4!(
    rows4_q4_dotprod,
    ["dotprod"],
    BlockQ4_0,
    BlockQ8x,
    q4_values,
    isum8!(idot_dotprod)
);

/// Stores the four lanes of `v`.
#[inline(always)]
unsafe fn lanes(v: float32x4_t) -> [f32; 4] {
    let mut out = [0f32; 4];
    // SAFETY: four floats into a four-float array.
    unsafe { vst1q_f32(out.as_mut_ptr(), v) };
    out
}

/// Runs `rows4` over groups of four weight rows of `wn` blocks (the last
/// group padded by repeating its last row) and every activation row of
/// `nb` blocks, and stores the lanes of real rows.
macro_rules! panel_rows4 {
    ($rows4:ident, $w:expr, $wn:expr, $x:expr, $nb:expr, $out:expr) => {{
        let (w, wn, x, nb, out) = ($w, $wn, $x, $nb, $out);
        let m = x.len() / nb;
        let rows = w.len() / wn;
        let row = |r: usize| &w[r * wn..(r + 1) * wn];
        let mut r = 0;
        while r < rows {
            let last = rows - 1;
            let group = [
                row(r),
                row((r + 1).min(last)),
                row((r + 2).min(last)),
                row((r + 3).min(last)),
            ];
            for i in 0..m {
                // SAFETY: every row holds the blocks covering `nb`
                // activation blocks; the enclosing function has the
                // features `$rows4` needs.
                let y = unsafe { lanes($rows4(group, &x[i * nb..(i + 1) * nb])) };
                for (j, &v) in y.iter().enumerate().take(rows - r) {
                    out[(r + j) * m + i] = v;
                }
            }
            r += 4;
        }
    }};
}

fn q8_0_neon(w: &[BlockQ8_0], x: &[BlockQ14x], nb: usize, out: &mut [f32]) {
    panel_rows4!(rows4_q8_neon, w, nb, x, nb, out);
}

fn q4_0_neon(w: &[BlockQ4_0], x: &[BlockQ8x], nb: usize, out: &mut [f32]) {
    panel_rows4!(rows4_q4_neon, w, nb, x, nb, out);
}

/// # Safety
///
/// The CPU must support `dotprod`.
#[target_feature(enable = "dotprod")]
unsafe fn q8_0_panel_dotprod(w: &[BlockQ8_0], x: &[BlockQ14x], nb: usize, out: &mut [f32]) {
    panel_rows4!(rows4_q8_dotprod, w, nb, x, nb, out);
}

/// # Safety
///
/// The CPU must support `dotprod`.
#[target_feature(enable = "dotprod")]
unsafe fn q4_0_panel_dotprod(w: &[BlockQ4_0], x: &[BlockQ8x], nb: usize, out: &mut [f32]) {
    panel_rows4!(rows4_q4_dotprod, w, nb, x, nb, out);
}

fn q8_0_dotprod(w: &[BlockQ8_0], x: &[BlockQ14x], nb: usize, out: &mut [f32]) {
    // SAFETY: the dotprod tables are only handed out when the CPU has it.
    unsafe { q8_0_panel_dotprod(w, x, nb, out) }
}

fn q4_0_dotprod(w: &[BlockQ4_0], x: &[BlockQ8x], nb: usize, out: &mut [f32]) {
    // SAFETY: the dotprod tables are only handed out when the CPU has it.
    unsafe { q4_0_panel_dotprod(w, x, nb, out) }
}

// ---- i8mm ---------------------------------------------------------------

/// `acc + smmla(a, b)`: `a` and `b` hold two rows of 8 bytes each; lane
/// `2i + j` of the result gains `a_i · b_j`. (`vmmlaq_s32` is not stable
/// yet, hence the inline assembly.)
///
/// # Safety
///
/// The CPU must support `i8mm`.
#[inline(always)]
unsafe fn smmla(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    let mut acc = acc;
    // SAFETY: the caller guarantees `i8mm`; the instruction only reads and
    // writes registers.
    unsafe {
        asm!(
            "smmla {acc:v}.4s, {a:v}.16b, {b:v}.16b",
            acc = inout(vreg) acc,
            a = in(vreg) a,
            b = in(vreg) b,
            options(pure, nomem, nostack),
        );
    }
    acc
}

/// Interleaves the 8-byte halves of two rows `a = [a0 a1]`, `b = [b0 b1]`
/// into `([a0 b0], [a1 b1])`.
#[inline(always)]
unsafe fn zip_rows(a: int8x16_t, b: int8x16_t) -> (int8x16_t, int8x16_t) {
    // SAFETY: NEON is baseline.
    unsafe {
        let (a, b) = (vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b));
        (
            vreinterpretq_s8_s64(vzip1q_s64(a, b)),
            vreinterpretq_s8_s64(vzip2q_s64(a, b)),
        )
    }
}

/// Two activation rows of one block, interleaved for `smmla`: chunk `c`
/// (16 bytes) holds values `8c..8c + 8` of the first row then of the
/// second; `d` holds `[d0, d1, d0, d1]`.
#[derive(Clone, Copy)]
#[repr(C, align(16))]
struct Pair8 {
    qs: [i8; 64],
    d: [f32; 4],
}

/// Two 14-bit activation rows of one block, interleaved like [`Pair8`],
/// both digits.
#[derive(Clone, Copy)]
#[repr(C, align(16))]
struct Pair14 {
    hi: [i8; 64],
    lo: [i8; 64],
    d: [f32; 4],
}

/// Interleaves two rows of 32 bytes.
fn interleave(a: &[i8; 32], b: &[i8; 32]) -> [i8; 64] {
    let mut out = [0i8; 64];
    for c in 0..4 {
        out[16 * c..16 * c + 8].copy_from_slice(&a[8 * c..8 * c + 8]);
        out[16 * c + 8..16 * c + 16].copy_from_slice(&b[8 * c..8 * c + 8]);
    }
    out
}

/// Activation rows in pairs (the last one repeated when `m` is odd), each
/// pair `nb` blocks long.
fn pairs<A, P>(x: &[A], nb: usize, pair: impl Fn(&A, &A) -> P) -> Vec<P> {
    let m = x.len() / nb;
    let mut out = Vec::with_capacity(m.div_ceil(2) * nb);
    for i in (0..m).step_by(2) {
        let i1 = (i + 1).min(m - 1);
        for b in 0..nb {
            out.push(pair(&x[i * nb + b], &x[i1 * nb + b]));
        }
    }
    out
}

/// Loads the four 16-byte chunks of an interleaved pair.
#[inline(always)]
unsafe fn load_pair(qs: &[i8; 64]) -> [int8x16_t; 4] {
    // SAFETY: 64 readable bytes.
    unsafe { core::array::from_fn(|c| vld1q_s8(qs.as_ptr().add(16 * c))) }
}

/// `[w0·x0, w0·x1, w1·x0, w1·x1]` of 32 values, from zipped weight chunks
/// and an interleaved activation pair.
#[inline(always)]
unsafe fn mmla_block(wz: &[int8x16_t; 4], xz: [int8x16_t; 4]) -> int32x4_t {
    // SAFETY: the caller guarantees `i8mm`.
    unsafe {
        let acc = smmla(vdupq_n_s32(0), wz[0], xz[0]);
        let acc = smmla(acc, wz[1], xz[1]);
        let acc = smmla(acc, wz[2], xz[2]);
        smmla(acc, wz[3], xz[3])
    }
}

/// Two weight rows against `P` activation pairs with `smmla`: lane `2i +
/// j` of output `p` is `w_i · x_{2p + j}`, each `Σ_b (d_w · d_x) · isum`.
macro_rules! tile_i8mm {
    ($name:ident, $block:ty, $pair:ty, $values:ident, $isum:expr) => {
        /// # Safety
        ///
        /// The CPU must support `i8mm`; every row and pair list holds the
        /// same number of blocks.
        #[target_feature(enable = "i8mm")]
        #[inline]
        unsafe fn $name<const P: usize>(w: [&[$block]; 2], x: [&[$pair]; P]) -> [float32x4_t; P] {
            // SAFETY: guaranteed by the caller.
            unsafe {
                let mut acc = [vdupq_n_f32(0.0); P];
                for b in 0..w[0].len() {
                    let (w0, w1) = (&w[0][b], &w[1][b]);
                    let (a, c) = ($values(w0), $values(w1));
                    let (z0, z1) = zip_rows(a.0, c.0);
                    let (z2, z3) = zip_rows(a.1, c.1);
                    let wz = [z0, z1, z2, z3];
                    let dw = scales4([w0.d, w0.d, w1.d, w1.d]);
                    for p in 0..P {
                        let xb = &x[p][b];
                        let isum = $isum(&wz, xb);
                        let d = vmulq_f32(dw, vld1q_f32(xb.d.as_ptr()));
                        acc[p] = vaddq_f32(acc[p], vmulq_f32(d, vcvtq_f32_s32(isum)));
                    }
                }
                acc
            }
        }
    };
}

tile_i8mm!(
    tile_q8_i8mm,
    BlockQ8_0,
    Pair14,
    q8_values,
    |wz, xb: &Pair14| {
        let hi = mmla_block(wz, load_pair(&xb.hi));
        let lo = mmla_block(wz, load_pair(&xb.lo));
        vaddq_s32(lo, vshlq_n_s32::<7>(hi))
    }
);
tile_i8mm!(
    tile_q4_i8mm,
    BlockQ4_0,
    Pair8,
    q4_values,
    |wz, xb: &Pair8| { mmla_block(wz, load_pair(&xb.qs)) }
);

/// Prefill panel: pairs of weight rows (the last one repeated when odd)
/// against two activation pairs at a time, then one.
macro_rules! panel_i8mm {
    ($tile:ident, $w:expr, $pairs:expr, $m:expr, $nb:expr, $out:expr) => {{
        let (w, pairs, m, nb, out) = ($w, $pairs, $m, $nb, $out);
        let rows = w.len() / nb;
        let npairs = pairs.len() / nb;
        let wr = |r: usize| &w[r * nb..(r + 1) * nb];
        let pr = |p: usize| &pairs[p * nb..(p + 1) * nb];
        // Lane `2i + j` of pair `p` is weight row `r + i`, activation row
        // `2p + j`; rows past the end are padding.
        let mut store = |r: usize, p: usize, v: float32x4_t| {
            // SAFETY: NEON is baseline.
            let y = unsafe { lanes(v) };
            for i in 0..2 {
                for j in 0..2 {
                    let (row, col) = (r + i, 2 * p + j);
                    if row < rows && col < m {
                        out[row * m + col] = y[2 * i + j];
                    }
                }
            }
        };
        let mut r = 0;
        while r < rows {
            let ws = [wr(r), wr((r + 1).min(rows - 1))];
            let mut p = 0;
            while p + 2 <= npairs {
                // SAFETY: the enclosing function has `i8mm`; all rows and
                // pairs hold `nb` blocks.
                let y = unsafe { $tile(ws, [pr(p), pr(p + 1)]) };
                store(r, p, y[0]);
                store(r, p + 1, y[1]);
                p += 2;
            }
            if p < npairs {
                // SAFETY: as above.
                let y = unsafe { $tile(ws, [pr(p)]) };
                store(r, p, y[0]);
            }
            r += 2;
        }
    }};
}

/// # Safety
///
/// The CPU must support `dotprod` and `i8mm`.
#[target_feature(enable = "dotprod,i8mm")]
unsafe fn q8_0_panel_i8mm(w: &[BlockQ8_0], x: &[BlockQ14x], nb: usize, out: &mut [f32]) {
    let m = x.len() / nb;
    if m == 1 {
        // Decode: one activation row, `sdot` is the better fit.
        panel_rows4!(rows4_q8_dotprod, w, nb, x, nb, out);
        return;
    }
    let pairs = pairs(x, nb, |a, b| Pair14 {
        hi: interleave(&a.hi, &b.hi),
        lo: interleave(&a.lo, &b.lo),
        d: [a.d, b.d, a.d, b.d],
    });
    panel_i8mm!(tile_q8_i8mm, w, &pairs, m, nb, out);
}

/// # Safety
///
/// The CPU must support `dotprod` and `i8mm`.
#[target_feature(enable = "dotprod,i8mm")]
unsafe fn q4_0_panel_i8mm(w: &[BlockQ4_0], x: &[BlockQ8x], nb: usize, out: &mut [f32]) {
    let m = x.len() / nb;
    if m == 1 {
        panel_rows4!(rows4_q4_dotprod, w, nb, x, nb, out);
        return;
    }
    let pairs = pairs(x, nb, |a, b| Pair8 {
        qs: interleave(&a.qs, &b.qs),
        d: [a.d, b.d, a.d, b.d],
    });
    panel_i8mm!(tile_q4_i8mm, w, &pairs, m, nb, out);
}

fn q8_0_i8mm(w: &[BlockQ8_0], x: &[BlockQ14x], nb: usize, out: &mut [f32]) {
    // SAFETY: the i8mm tables are only handed out when the CPU has
    // `dotprod` and `i8mm`.
    unsafe { q8_0_panel_i8mm(w, x, nb, out) }
}

fn q4_0_i8mm(w: &[BlockQ4_0], x: &[BlockQ8x], nb: usize, out: &mut [f32]) {
    // SAFETY: the i8mm tables are only handed out when the CPU has
    // `dotprod` and `i8mm`.
    unsafe { q4_0_panel_i8mm(w, x, nb, out) }
}

// ---- 4-bit formats with unsigned nibbles (Q4_0_16, Q4_1, Q4_K) --------

/// The nibbles of 16 bytes as unsigned values: `(low, high)`.
#[inline(always)]
unsafe fn nibbles(q: uint8x16_t) -> (int8x16_t, int8x16_t) {
    // SAFETY: NEON is baseline.
    unsafe {
        (
            vreinterpretq_s8_u8(vandq_u8(q, vdupq_n_u8(0x0f))),
            vreinterpretq_s8_u8(vshrq_n_u8::<4>(q)),
        )
    }
}

/// A pair of `Q4_0_16` blocks `2b`, `2b + 1` of a row (20 bytes: `d_2b`,
/// `qs_2b`, `d_2b+1`, `qs_2b+1`): its first 16 bytes, which hold both
/// scales (see [`pair_scales`]), and its nibbles loaded as one vector
/// `[qs_2b, qs_2b+1]`, unsigned, in the order of [`BlockQ8x16::qs`] (low
/// nibbles against its first 16 values, high nibbles against the last 16).
#[inline(always)]
unsafe fn q4_16_pair(pair: &[BlockQ4_0x16; 2]) -> (uint8x16_t, (int8x16_t, int8x16_t)) {
    // SAFETY: the pair holds 20 bytes; byte loads have no alignment
    // requirement. NEON is baseline.
    unsafe {
        let p = pair.as_ptr().cast::<u8>();
        let qs = vcombine_u8(vld1_u8(p.add(2)), vld1_u8(p.add(12)));
        (vld1q_u8(p), nibbles(qs))
    }
}

/// The scales of two rows' pairs from their first 16 bytes (see
/// [`q4_16_pair`]): `[d_2b, d_2b+1]` of row `a`, then of row `b` (exact,
/// see [`scales4`]).
#[inline(always)]
unsafe fn pair_scales(a: uint8x16_t, b: uint8x16_t) -> float32x4_t {
    // Bytes of `d_2b` (0, 1) and `d_2b+1` (10, 11) in `a`, then in `b`.
    const SCALE_BYTES: [u8; 8] = [0, 1, 10, 11, 16, 17, 26, 27];
    // SAFETY: reads a local array; NEON is baseline.
    unsafe {
        let h = vqtbl2_u8(uint8x16x2_t(a, b), vld1_u8(SCALE_BYTES.as_ptr()));
        vcvt_f32_f16(vreinterpret_f16_u8(h))
    }
}

/// `[off[0], 0, off[1], 0]`: the nibble offsets of the two weight blocks,
/// in the lanes their partial sums land in.
#[inline(always)]
unsafe fn q4_16_offsets(x: &BlockQ8x16) -> int32x4_t {
    // SAFETY: `off` holds two i32; zero-extending each to 64 bits puts it
    // in lanes 0 and 2. NEON is baseline.
    unsafe { vreinterpretq_s32_u64(vmovl_u32(vld1_u32(x.off.as_ptr().cast()))) }
}

/// `Σ q · x` of the two `Q4_0_16` blocks of an activation block, offsets
/// included, as `[a, b, c, d]` with `a + b` for block `2b` and `c + d` for
/// block `2b + 1`; without `dotprod`. Products of a nibble and an 8-bit
/// activation are at most `15 · 127`, so 16-bit sums of four stay exact.
#[inline(always)]
unsafe fn isum16_neon(
    w: (int8x16_t, int8x16_t),
    x: (int8x16_t, int8x16_t),
    off: int32x4_t,
) -> int32x4_t {
    // SAFETY: NEON is baseline.
    unsafe {
        let even = vaddq_s16(
            vmull_s8(vget_low_s8(w.0), vget_low_s8(x.0)),
            vmull_s8(vget_low_s8(w.1), vget_low_s8(x.1)),
        );
        let odd = vaddq_s16(vmull_high_s8(w.0, x.0), vmull_high_s8(w.1, x.1));
        vpadalq_s16(off, vpaddq_s16(even, odd))
    }
}

/// As [`isum16_neon`], with `sdot`: lanes 0 and 1 sum bytes `0..8` (block
/// `2b`), lanes 2 and 3 bytes `8..16` (block `2b + 1`).
///
/// # Safety
///
/// The CPU must support `dotprod`.
#[inline]
#[target_feature(enable = "dotprod")]
unsafe fn isum16_dotprod(
    w: (int8x16_t, int8x16_t),
    x: (int8x16_t, int8x16_t),
    off: int32x4_t,
) -> int32x4_t {
    vdotq_s32(vdotq_s32(off, w.0, x.0), w.1, x.1)
}

/// Four `Q4_0_16` weight rows (as pairs of blocks) against one activation
/// row, one output per lane, in the reference order (see `super`).
macro_rules! rows4_q4_16 {
    ($name:ident, [$($feature:literal)?], $isum:ident) => {
        /// # Safety
        ///
        /// Every row must hold `x.len()` pairs, and the CPU must support
        /// the features this function is compiled with.
        $(#[target_feature(enable = $feature)])?
        #[inline]
        unsafe fn $name(w: [&[[BlockQ4_0x16; 2]]; 4], x: &[BlockQ8x16]) -> float32x4_t {
            // SAFETY: guaranteed by the caller.
            unsafe {
                debug_assert!(w.iter().all(|r| r.len() == x.len()));
                let mut acc = vdupq_n_f32(0.0);
                // One pointer per row, advanced a pair per activation block.
                let mut rows = w.map(|r| r.as_ptr());
                for xb in x {
                    let p = rows.map(|r| &*r);
                    rows = rows.map(|r| r.add(1));
                    let xv = load_i8x32(&xb.qs);
                    let off = q4_16_offsets(xb);
                    let loaded = p.map(|pair| q4_16_pair(pair));
                    let s = loaded.map(|(_, w)| $isum(w, xv, off));
                    // Rows 0 and 1, then 2 and 3, each as `[block 2b,
                    // block 2b + 1]`: the two terms of a row are adjacent,
                    // and `faddp` adds them before the running sum.
                    let dx = vdupq_n_f32(xb.d);
                    let t = [(0, 1), (2, 3)].map(|(a, b)| {
                        let dw = pair_scales(loaded[a].0, loaded[b].0);
                        vmulq_f32(vmulq_f32(dw, dx), vcvtq_f32_s32(vpaddq_s32(s[a], s[b])))
                    });
                    acc = vaddq_f32(acc, vpaddq_f32(t[0], t[1]));
                }
                acc
            }
        }
    };
}

rows4_q4_16!(rows4_q4_16_neon, [], isum16_neon);
rows4_q4_16!(rows4_q4_16_dotprod, ["dotprod"], isum16_dotprod);

/// `acc + ((s · d_x) · isum + (o · d_x) · Σ q_x)`, the reference term of an
/// affine 4-bit block (see `super`).
#[inline(always)]
unsafe fn affine(
    acc: float32x4_t,
    s: float32x4_t,
    o: float32x4_t,
    x: &BlockQ8x,
    isum: int32x4_t,
) -> float32x4_t {
    // SAFETY: NEON is baseline.
    unsafe {
        let dx = vdupq_n_f32(x.d);
        let t = vmulq_f32(vmulq_f32(s, dx), vcvtq_f32_s32(isum));
        let u = vmulq_f32(vmulq_f32(o, dx), vdupq_n_f32(x.sum as f32));
        vaddq_f32(acc, vaddq_f32(t, u))
    }
}

/// Four Q4_1 weight rows against one activation row, one output per lane.
macro_rules! rows4_q4_1 {
    ($name:ident, [$($feature:literal)?], $idot:ident) => {
        /// # Safety
        ///
        /// Every row must hold `x.len()` blocks, and the CPU must support
        /// the features this function is compiled with.
        $(#[target_feature(enable = $feature)])?
        #[inline]
        unsafe fn $name(w: [&[BlockQ4_1]; 4], x: &[BlockQ8x]) -> float32x4_t {
            // SAFETY: guaranteed by the caller.
            unsafe {
                let mut acc = vdupq_n_f32(0.0);
                for (b, xb) in x.iter().enumerate() {
                    debug_assert!(w.iter().all(|r| r.len() == x.len()));
                    let blocks = w.map(|r| r.get_unchecked(b));
                    let xv = load_i8x32(&xb.qs);
                    let p = blocks.map(|blk| $idot(nibbles(vld1q_u8(blk.qs.as_ptr())), xv));
                    let (s, o) = scales8([
                        blocks[0].d, blocks[1].d, blocks[2].d, blocks[3].d, blocks[0].m,
                        blocks[1].m, blocks[2].m, blocks[3].m,
                    ]);
                    acc = affine(acc, s, o, xb, hsum4(p));
                }
                acc
            }
        }
    };
}

rows4_q4_1!(rows4_q4_1_neon, [], idot_neon);
rows4_q4_1!(rows4_q4_1_dotprod, ["dotprod"], idot_dotprod);

/// Four Q4_K weight rows against one activation row, one output per lane.
/// The sub-block scales and offsets are unpacked once per super-block with
/// the scalar code (exact products, see `scalar::q4_k_scales`).
macro_rules! rows4_q4_k {
    ($name:ident, [$($feature:literal)?], $idot:ident) => {
        /// # Safety
        ///
        /// Every row must hold `x.len() / 8` super-blocks, and the CPU must
        /// support the features this function is compiled with.
        $(#[target_feature(enable = $feature)])?
        #[inline]
        unsafe fn $name(w: [&[BlockQ4K]; 4], x: &[BlockQ8x]) -> float32x4_t {
            // SAFETY: guaranteed by the caller.
            unsafe {
                let mut acc = vdupq_n_f32(0.0);
                for (t, xs) in x.as_chunks::<{ scalar::Q4K_SUBS }>().0.iter().enumerate() {
                    debug_assert!(w.iter().all(|r| r.len() * scalar::Q4K_SUBS == x.len()));
                    let blocks = w.map(|r| r.get_unchecked(t));
                    let mut s = [[0f32; 4]; scalar::Q4K_SUBS];
                    let mut o = [[0f32; 4]; scalar::Q4K_SUBS];
                    for (r, blk) in blocks.iter().enumerate() {
                        let (sr, or) = scalar::q4_k_scales(blk);
                        for j in 0..scalar::Q4K_SUBS {
                            s[j][r] = sr[j];
                            o[j][r] = or[j];
                        }
                    }
                    for g in 0..scalar::Q4K_SUBS / 2 {
                        let q = blocks.map(|blk| {
                            let p = blk.qs.as_ptr().add(QK * g);
                            let (a, b) = (nibbles(vld1q_u8(p)), nibbles(vld1q_u8(p.add(16))));
                            ((a.0, b.0), (a.1, b.1))
                        });
                        for (h, xb) in xs[2 * g..2 * g + 2].iter().enumerate() {
                            let xv = load_i8x32(&xb.qs);
                            let p = q.map(|(lo, hi)| $idot(if h == 0 { lo } else { hi }, xv));
                            let j = 2 * g + h;
                            acc = affine(
                                acc,
                                vld1q_f32(s[j].as_ptr()),
                                vld1q_f32(o[j].as_ptr()),
                                xb,
                                hsum4(p),
                            );
                        }
                    }
                }
                acc
            }
        }
    };
}

rows4_q4_k!(rows4_q4_k_neon, [], idot_neon);
rows4_q4_k!(rows4_q4_k_dotprod, ["dotprod"], idot_dotprod);

fn q4_0_16_neon(w: &[BlockQ4_0x16], x: &[BlockQ8x16], nb: usize, out: &mut [f32]) {
    panel_rows4!(rows4_q4_16_neon, w.as_chunks::<2>().0, nb, x, nb, out);
}

fn q4_1_neon(w: &[BlockQ4_1], x: &[BlockQ8x], nb: usize, out: &mut [f32]) {
    panel_rows4!(rows4_q4_1_neon, w, nb, x, nb, out);
}

fn q4_k_neon(w: &[BlockQ4K], x: &[BlockQ8x], nb: usize, out: &mut [f32]) {
    panel_rows4!(rows4_q4_k_neon, w, nb / scalar::Q4K_SUBS, x, nb, out);
}

/// # Safety
///
/// The CPU must support `dotprod`.
#[target_feature(enable = "dotprod")]
unsafe fn q4_0_16_panel_dotprod(w: &[BlockQ4_0x16], x: &[BlockQ8x16], nb: usize, out: &mut [f32]) {
    panel_rows4!(rows4_q4_16_dotprod, w.as_chunks::<2>().0, nb, x, nb, out);
}

/// # Safety
///
/// The CPU must support `dotprod`.
#[target_feature(enable = "dotprod")]
unsafe fn q4_1_panel_dotprod(w: &[BlockQ4_1], x: &[BlockQ8x], nb: usize, out: &mut [f32]) {
    panel_rows4!(rows4_q4_1_dotprod, w, nb, x, nb, out);
}

/// # Safety
///
/// The CPU must support `dotprod`.
#[target_feature(enable = "dotprod")]
unsafe fn q4_k_panel_dotprod(w: &[BlockQ4K], x: &[BlockQ8x], nb: usize, out: &mut [f32]) {
    panel_rows4!(rows4_q4_k_dotprod, w, nb / scalar::Q4K_SUBS, x, nb, out);
}

fn q4_0_16_dotprod(w: &[BlockQ4_0x16], x: &[BlockQ8x16], nb: usize, out: &mut [f32]) {
    // SAFETY: the dotprod and i8mm tables are only handed out when the CPU
    // has `dotprod`.
    unsafe { q4_0_16_panel_dotprod(w, x, nb, out) }
}

fn q4_1_dotprod(w: &[BlockQ4_1], x: &[BlockQ8x], nb: usize, out: &mut [f32]) {
    // SAFETY: the dotprod and i8mm tables are only handed out when the CPU
    // has `dotprod`.
    unsafe { q4_1_panel_dotprod(w, x, nb, out) }
}

fn q4_k_dotprod(w: &[BlockQ4K], x: &[BlockQ8x], nb: usize, out: &mut [f32]) {
    // SAFETY: the dotprod and i8mm tables are only handed out when the CPU
    // has `dotprod`.
    unsafe { q4_k_panel_dotprod(w, x, nb, out) }
}

/// Two 8-bit activation rows of one block for `Q4_0_16` weights,
/// interleaved like [`Pair8`] (chunks `h` and `2 + h` hold the values of
/// weight block `h`, see [`BlockQ8x16`]), with the nibble offsets of each
/// weight block in the lanes of `smmla`'s result: `off[h] = [o0, o1, o0,
/// o1]`.
#[derive(Clone, Copy)]
#[repr(C, align(16))]
struct Pair16 {
    qs: [i8; 64],
    d: [f32; 4],
    off: [[i32; 4]; 2],
}

/// Two `Q4_0_16` weight rows (as pairs of blocks) against `P` activation
/// pairs with `smmla`, like `tile_q4_i8mm`: per weight block, the two rows'
/// 8 nibble bytes are one 16-byte vector whose low nibbles are the `smmla`
/// operand for values `0..8` and high nibbles for values `8..16` (chunks
/// `h` and `2 + h` of the interleaved pair), multiplied unsigned from the
/// pair's offsets.
///
/// # Safety
///
/// The CPU must support `i8mm`; every row and pair list holds the same
/// number of blocks.
#[target_feature(enable = "i8mm")]
#[inline]
unsafe fn tile_q4_16_i8mm<const P: usize>(
    w: [&[[BlockQ4_0x16; 2]]; 2],
    x: [&[Pair16]; P],
) -> [float32x4_t; P] {
    // Scale bytes of block 0 (0, 1) and block 1 (10, 11) of the first row,
    // then of the second (16 + ...), as `[d_r0, d_r0, d_r1, d_r1]` per
    // block.
    const SCALE_BYTES: [u8; 16] = [0, 1, 0, 1, 16, 17, 16, 17, 10, 11, 10, 11, 26, 27, 26, 27];
    // SAFETY: guaranteed by the caller; each pair holds 20 bytes, read with
    // byte loads (no alignment requirement).
    unsafe {
        let mut acc = [vdupq_n_f32(0.0); P];
        let scale_bytes = vld1q_u8(SCALE_BYTES.as_ptr());
        for (b, (r0, r1)) in w[0].iter().zip(w[1]).enumerate() {
            let (p0, p1) = (
                (r0 as *const [BlockQ4_0x16; 2]).cast::<u8>(),
                (r1 as *const [BlockQ4_0x16; 2]).cast::<u8>(),
            );
            let heads = uint8x16x2_t(vld1q_u8(p0), vld1q_u8(p1));
            let h = vreinterpretq_f16_u8(vqtbl2q_u8(heads, scale_bytes));
            let dw = [vcvt_f32_f16(vget_low_f16(h)), vcvt_high_f32_f16(h)];
            let xz: [[int8x16_t; 4]; P] = core::array::from_fn(|p| load_pair(&x[p][b].qs));
            let dx: [float32x4_t; P] = core::array::from_fn(|p| vld1q_f32(x[p][b].d.as_ptr()));
            let mut t = [[vdupq_n_f32(0.0); 2]; P];
            for h in 0..2 {
                let at = 2 + 10 * h;
                let (lo, hi) = nibbles(vcombine_u8(vld1_u8(p0.add(at)), vld1_u8(p1.add(at))));
                for p in 0..P {
                    let off = vld1q_s32(x[p][b].off[h].as_ptr());
                    let isum = smmla(smmla(off, lo, xz[p][h]), hi, xz[p][2 + h]);
                    t[p][h] = vmulq_f32(vmulq_f32(dw[h], dx[p]), vcvtq_f32_s32(isum));
                }
            }
            for p in 0..P {
                acc[p] = vaddq_f32(acc[p], vaddq_f32(t[p][0], t[p][1]));
            }
        }
        acc
    }
}

/// # Safety
///
/// The CPU must support `dotprod` and `i8mm`.
#[target_feature(enable = "dotprod,i8mm")]
unsafe fn q4_0_16_panel_i8mm(w: &[BlockQ4_0x16], x: &[BlockQ8x16], nb: usize, out: &mut [f32]) {
    let m = x.len() / nb;
    let w = w.as_chunks::<2>().0;
    if m == 1 {
        panel_rows4!(rows4_q4_16_dotprod, w, nb, x, nb, out);
        return;
    }
    let pairs = pairs(x, nb, |a, b| Pair16 {
        qs: interleave(&a.qs, &b.qs),
        d: [a.d, b.d, a.d, b.d],
        off: [0, 1].map(|h| [a.off[h], b.off[h], a.off[h], b.off[h]]),
    });
    panel_i8mm!(tile_q4_16_i8mm, w, &pairs, m, nb, out);
}

fn q4_0_16_i8mm(w: &[BlockQ4_0x16], x: &[BlockQ8x16], nb: usize, out: &mut [f32]) {
    // SAFETY: the i8mm tables are only handed out when the CPU has
    // `dotprod` and `i8mm`.
    unsafe { q4_0_16_panel_i8mm(w, x, nb, out) }
}

// ---- Packed panels (four interleaved rows) ---------------------------------

/// The weight vectors of a packed 4-bit block (`Q4_0x4`, `Q4_0_16x4`),
/// signed values times 16 (the bytes were stored XOR `0x88`, see
/// `packed`): `w[j] = (rows 0-1, rows 2-3)` of values `8j..8j + 8`, 8 bytes
/// per row. `j < 2` holds values `0..16`, `j >= 2` values `16..32`.
#[inline(always)]
unsafe fn nib4_weights(qs: &[u8; 64]) -> [(int8x16_t, int8x16_t); 4] {
    // SAFETY: `qs` holds 64 bytes; NEON is baseline.
    unsafe {
        let p = qs.as_ptr();
        let v = [
            vld1q_u8(p),
            vld1q_u8(p.add(16)),
            vld1q_u8(p.add(32)),
            vld1q_u8(p.add(48)),
        ];
        let lo = |v: uint8x16_t| vreinterpretq_s8_u8(vshlq_n_u8::<4>(v));
        let hi = |v: uint8x16_t| vreinterpretq_s8_u8(vandq_u8(v, vdupq_n_u8(0xf0)));
        [
            (lo(v[0]), lo(v[1])),
            (lo(v[2]), lo(v[3])),
            (hi(v[0]), hi(v[1])),
            (hi(v[2]), hi(v[3])),
        ]
    }
}

/// The weight vectors of a `Q8_0x4` block, laid out like [`nib4_weights`]
/// (values as stored).
#[inline(always)]
unsafe fn q8x4_weights(b: &BlockQ8_0x4) -> [(int8x16_t, int8x16_t); 4] {
    // SAFETY: `qs` holds 128 bytes; NEON is baseline.
    unsafe {
        let p = b.qs.as_ptr();
        core::array::from_fn(|j| (vld1q_s8(p.add(32 * j)), vld1q_s8(p.add(32 * j + 16))))
    }
}

/// Packed block types of four rows: weight vectors and `H` scale vectors
/// (one per part of the block with its own scale).
trait Packed4<const H: usize> {
    /// Whether the integer sums come out times 16 (4-bit weights).
    const SCALED: bool;
    /// The weight vectors (see [`nib4_weights`]).
    ///
    /// # Safety
    /// None beyond NEON.
    unsafe fn weights(&self) -> [(int8x16_t, int8x16_t); 4];
    /// The scales of the four rows, per part.
    ///
    /// # Safety
    /// None beyond NEON.
    unsafe fn scales(&self) -> [float32x4_t; H];
}

impl Packed4<1> for BlockQ4_0x4 {
    const SCALED: bool = true;
    #[inline(always)]
    unsafe fn weights(&self) -> [(int8x16_t, int8x16_t); 4] {
        // SAFETY: NEON is baseline.
        unsafe { nib4_weights(&self.qs) }
    }
    #[inline(always)]
    unsafe fn scales(&self) -> [float32x4_t; 1] {
        // SAFETY: NEON is baseline.
        unsafe { [scales4(self.d)] }
    }
}

impl Packed4<2> for BlockQ4_0_16x4 {
    const SCALED: bool = true;
    #[inline(always)]
    unsafe fn weights(&self) -> [(int8x16_t, int8x16_t); 4] {
        // SAFETY: NEON is baseline.
        unsafe { nib4_weights(&self.qs) }
    }
    #[inline(always)]
    unsafe fn scales(&self) -> [float32x4_t; 2] {
        let d = self.d;
        // SAFETY: NEON is baseline.
        unsafe {
            [
                scales4([d[0], d[1], d[2], d[3]]),
                scales4([d[4], d[5], d[6], d[7]]),
            ]
        }
    }
}

impl Packed4<1> for BlockQ8_0x4 {
    const SCALED: bool = false;
    #[inline(always)]
    unsafe fn weights(&self) -> [(int8x16_t, int8x16_t); 4] {
        // SAFETY: NEON is baseline.
        unsafe { q8x4_weights(self) }
    }
    #[inline(always)]
    unsafe fn scales(&self) -> [float32x4_t; 1] {
        // SAFETY: NEON is baseline.
        unsafe { [scales4(self.d)] }
    }
}

/// The reference term of one block: `(d_w · d_x) · isum` (one part), or
/// `(d_0 · d_x) · isum_0 + (d_1 · d_x) · isum_1` (`Q4_0_16`). With
/// `scaled`, the integer sums are `16 · isum` (packed 4-bit weights), and the
/// fixed-point conversion divides by 16 exactly.
#[inline(always)]
unsafe fn term<const H: usize>(
    dw: &[float32x4_t; H],
    dx: float32x4_t,
    isum: &[int32x4_t; H],
    scaled: bool,
) -> float32x4_t {
    // SAFETY: NEON is baseline.
    unsafe {
        let cvt = |v: int32x4_t| {
            if scaled {
                vcvtq_n_f32_s32::<4>(v)
            } else {
                vcvtq_f32_s32(v)
            }
        };
        let t = |h: usize| vmulq_f32(vmulq_f32(dw[h], dx), cvt(isum[h]));
        if H == 1 { t(0) } else { vaddq_f32(t(0), t(1)) }
    }
}

/// Row `r` (0 or 1) of an interleaved pair chunk in both halves (`ROWS =
/// 1`: a single row paired with itself, used as is).
#[inline(always)]
unsafe fn pick_row<const ROWS: usize>(xv: int8x16_t, r: usize) -> int8x16_t {
    // SAFETY: NEON is baseline.
    unsafe {
        if ROWS == 1 {
            return xv;
        }
        let v = vreinterpretq_s64_s8(xv);
        vreinterpretq_s8_s64(if r == 0 {
            vdupq_laneq_s64::<0>(v)
        } else {
            vdupq_laneq_s64::<1>(v)
        })
    }
}

/// Integer sums of a packed 4-bit block against row `a` and row `b` of a
/// [`PackedPair8`] with `sdot`: per row and part, `[w_0·x, w_1·x, w_2·x,
/// w_3·x]` (`H = 2`: values `0..16` and `16..32` apart).
///
/// # Safety
///
/// The CPU must support `dotprod`.
#[target_feature(enable = "dotprod")]
#[inline]
unsafe fn isum_nib4_sdot<const ROWS: usize, const H: usize>(
    w: &[(int8x16_t, int8x16_t); 4],
    x: &PackedPair8,
) -> [[int32x4_t; H]; ROWS] {
    // SAFETY: `x.qs` holds 64 bytes.
    unsafe {
        let mut acc = [[[vdupq_n_s32(0); 2]; H]; ROWS];
        for (j, (w01, w23)) in w.iter().enumerate() {
            let xv = vld1q_s8(x.qs.as_ptr().add(16 * j));
            let h = if H == 2 { j / 2 } else { 0 };
            for (r, a) in acc.iter_mut().enumerate() {
                let xr = pick_row::<ROWS>(xv, r);
                a[h][0] = vdotq_s32(a[h][0], *w01, xr);
                a[h][1] = vdotq_s32(a[h][1], *w23, xr);
            }
        }
        // Lanes `2i, 2i + 1` of `a[h][k]` sum the two halves of row `2k +
        // i`; the values are scaled by 16 (see `term`).
        acc.map(|a| a.map(|p| vpaddq_s32(p[0], p[1])))
    }
}

/// As [`isum_nib4_sdot`] for a `Q8_0x4` block against a [`PackedPair14`]:
/// `128 · Σ w · hi + Σ w · lo`.
///
/// # Safety
///
/// The CPU must support `dotprod`.
#[target_feature(enable = "dotprod")]
#[inline]
unsafe fn isum_q8x4_sdot<const ROWS: usize, const H: usize>(
    w: &[(int8x16_t, int8x16_t); 4],
    x: &PackedPair14,
) -> [[int32x4_t; H]; ROWS] {
    // SAFETY: the digit arrays hold 64 bytes each.
    unsafe {
        let mut hi = [[vdupq_n_s32(0); 2]; ROWS];
        let mut lo = [[vdupq_n_s32(0); 2]; ROWS];
        for (j, (w01, w23)) in w.iter().enumerate() {
            let xh = vld1q_s8(x.hi.as_ptr().add(16 * j));
            let xl = vld1q_s8(x.lo.as_ptr().add(16 * j));
            for r in 0..ROWS {
                let (xh, xl) = (pick_row::<ROWS>(xh, r), pick_row::<ROWS>(xl, r));
                hi[r][0] = vdotq_s32(hi[r][0], *w01, xh);
                hi[r][1] = vdotq_s32(hi[r][1], *w23, xh);
                lo[r][0] = vdotq_s32(lo[r][0], *w01, xl);
                lo[r][1] = vdotq_s32(lo[r][1], *w23, xl);
            }
        }
        core::array::from_fn(|r| {
            [vaddq_s32(
                vshlq_n_s32::<7>(vpaddq_s32(hi[r][0], hi[r][1])),
                vpaddq_s32(lo[r][0], lo[r][1]),
            ); H]
        })
    }
}

/// Packed panels with `sdot`, one activation row of a pair at a time
/// (decode: `m = 1`, the pair holds the row twice and is read once). Each
/// output lane is row `r` of the panel: the reference terms in block order.
macro_rules! packed_sdot {
    ($name:ident, $block:ty, $act:ty, $h:literal, $isum:ident) => {
        /// # Safety
        ///
        /// The CPU must support `dotprod`.
        #[target_feature(enable = "dotprod")]
        unsafe fn $name(w: &[$block], x: &[$act], nb: usize, mut out: PackedOut<'_>) {
            let m = out.m();
            // SAFETY: the caller guarantees `dotprod`; every panel and pair
            // row holds `nb` blocks.
            unsafe {
                for (p, panel) in w.chunks_exact(nb).enumerate() {
                    if m == 1 {
                        let mut acc = vdupq_n_f32(0.0);
                        for (wb, xb) in panel.iter().zip(&x[..nb]) {
                            let [isum] = $isum::<1, $h>(&Packed4::<$h>::weights(wb), xb);
                            let dw = Packed4::<$h>::scales(wb);
                            let scaled = <$block as Packed4<$h>>::SCALED;
                            acc = vaddq_f32(acc, term(&dw, vdupq_n_f32(xb.d[0]), &isum, scaled));
                        }
                        out.set_rows(4 * p, 0, &lanes(acc));
                        continue;
                    }
                    for (i, xs) in x.chunks_exact(nb).enumerate() {
                        let mut acc = [vdupq_n_f32(0.0); 2];
                        for (wb, xb) in panel.iter().zip(xs) {
                            let isum = $isum::<2, $h>(&Packed4::<$h>::weights(wb), xb);
                            let dw = Packed4::<$h>::scales(wb);
                            for r in 0..2 {
                                let scaled = <$block as Packed4<$h>>::SCALED;
                                let t = term(&dw, vdupq_n_f32(xb.d[r]), &isum[r], scaled);
                                acc[r] = vaddq_f32(acc[r], t);
                            }
                        }
                        for (r, a) in acc.iter().enumerate() {
                            out.set_rows(4 * p, 2 * i + r, &lanes(*a));
                        }
                    }
                }
            }
        }
    };
}

packed_sdot!(q4_0x4_sdot, BlockQ4_0x4, PackedPair8, 1, isum_nib4_sdot);
packed_sdot!(
    q4_0_16x4_sdot,
    BlockQ4_0_16x4,
    PackedPair8,
    2,
    isum_nib4_sdot
);
packed_sdot!(q8_0x4_sdot, BlockQ8_0x4, PackedPair14, 1, isum_q8x4_sdot);

/// Activation pairs per `smmla` tile.
const MMLA_PAIRS: usize = 4;

/// Packed panels with `smmla` for prefill: `P` activation pairs at a time
/// (each tile kept while every panel of the chunk passes, so weights stream
/// from cache and the tile stays in L1), all `nb` blocks per tile. For
/// weight rows `2k, 2k + 1` and pair `(a, b)`, `smmla` gives `[w_2k·a,
/// w_2k·b, w_2k+1·a, w_2k+1·b]`. Decode (`m = 1`) uses `$sdot`.
macro_rules! packed_mmla {
    ($name:ident, $sdot:ident, $block:ty, $act:ty, $h:literal, $isum:ident) => {
        /// # Safety
        ///
        /// The CPU must support `dotprod` and `i8mm`.
        #[target_feature(enable = "dotprod,i8mm")]
        unsafe fn $name(w: &[$block], x: &[$act], nb: usize, mut out: PackedOut<'_>) {
            let m = out.m();
            // SAFETY: the caller guarantees both features.
            if m == 1 {
                return unsafe { $sdot(w, x, nb, out) };
            }
            let npairs = x.len() / nb;
            // Groups of panels that stay in L2 while every tile passes, and
            // chunks of blocks of a tile that stay in L1.
            let group = packed::group_panels::<$block>(nb, m);
            let kc = packed::k_chunk::<$act>(MMLA_PAIRS);
            for (g, w) in w.chunks(group * nb).enumerate() {
                let q0 = g * group;
                let mut p0 = 0;
                while p0 < npairs {
                    let tile = (npairs - p0).min(MMLA_PAIRS);
                    let x = &x[p0 * nb..];
                    // SAFETY: the caller guarantees both features; every
                    // panel and pair row holds `nb` blocks.
                    unsafe {
                        match tile {
                            4 => tile_mmla::<4>(w, x, nb, kc, p0, q0, &mut out),
                            3 => tile_mmla::<3>(w, x, nb, kc, p0, q0, &mut out),
                            2 => tile_mmla::<2>(w, x, nb, kc, p0, q0, &mut out),
                            _ => tile_mmla::<1>(w, x, nb, kc, p0, q0, &mut out),
                        }
                    }
                    p0 += tile;
                }
            }

            /// Every panel of `w` (panels `q0..` of the chunk) against
            /// pairs `p0..p0 + P`, `kc` blocks at a time (every panel, then
            /// the next blocks: the running sums wait in `state`).
            ///
            /// # Safety
            ///
            /// As the enclosing function; `x` holds at least `P · nb`
            /// pairs.
            #[target_feature(enable = "dotprod,i8mm")]
            #[inline]
            unsafe fn tile_mmla<const P: usize>(
                w: &[$block],
                x: &[$act],
                nb: usize,
                kc: usize,
                p0: usize,
                q0: usize,
                out: &mut PackedOut<'_>,
            ) {
                // SAFETY: as documented above.
                unsafe {
                    let mut state = vec![[[vdupq_n_f32(0.0); 2]; P]; w.len() / nb];
                    let mut b0 = 0;
                    while b0 < nb {
                        let b1 = (b0 + kc).min(nb);
                        for (panel, acc) in w.chunks_exact(nb).zip(state.iter_mut()) {
                            for (b, wb) in (b0..).zip(&panel[b0..b1]) {
                                let wv = Packed4::<$h>::weights(wb);
                                let dw = Packed4::<$h>::scales(wb);
                                // Per row pair `k`: `[d_2k, d_2k, d_2k+1, d_2k+1]`.
                                let dws: [[float32x4_t; $h]; 2] =
                                    [dw.map(|d| vzip1q_f32(d, d)), dw.map(|d| vzip2q_f32(d, d))];
                                for (q, acc) in acc.iter_mut().enumerate() {
                                    let xb = &x[q * nb + b];
                                    let isum: [[int32x4_t; $h]; 2] = $isum(&wv, xb);
                                    let dx = vld1q_f32(xb.d.as_ptr());
                                    for k in 0..2 {
                                        let scaled = <$block as Packed4<$h>>::SCALED;
                                        let t = term(&dws[k], dx, &isum[k], scaled);
                                        acc[k] = vaddq_f32(acc[k], t);
                                    }
                                }
                            }
                        }
                        b0 = b1;
                    }
                    for (p, acc) in (q0..).zip(&state) {
                        for (q, acc) in acc.iter().enumerate() {
                            let i = 2 * (p0 + q);
                            for (k, a) in acc.iter().enumerate() {
                                let y = lanes(*a);
                                out.set(4 * p + 2 * k, i, y[0]);
                                out.set(4 * p + 2 * k, i + 1, y[1]);
                                out.set(4 * p + 2 * k + 1, i, y[2]);
                                out.set(4 * p + 2 * k + 1, i + 1, y[3]);
                            }
                        }
                    }
                }
            }
        }
    };
}

/// `smmla` sums of a packed 4-bit block's two row pairs against a
/// [`PackedPair8`] (values times 16, see `term`), per row pair and part.
#[inline(always)]
unsafe fn isum_nib4_mmla<const H: usize>(
    w: &[(int8x16_t, int8x16_t); 4],
    x: &PackedPair8,
) -> [[int32x4_t; H]; 2] {
    // SAFETY: `x.qs` holds 64 bytes; callers have `i8mm`.
    unsafe {
        let mut acc = [[vdupq_n_s32(0); H]; 2];
        for (j, (w01, w23)) in w.iter().enumerate() {
            let xv = vld1q_s8(x.qs.as_ptr().add(16 * j));
            let h = if H == 2 { j / 2 } else { 0 };
            acc[0][h] = smmla(acc[0][h], *w01, xv);
            acc[1][h] = smmla(acc[1][h], *w23, xv);
        }
        acc
    }
}

/// `smmla` sums of a `Q8_0x4` block's two row pairs against a
/// [`PackedPair14`]: `128 · Σ w · hi + Σ w · lo`.
#[inline(always)]
unsafe fn isum_q8x4_mmla(w: &[(int8x16_t, int8x16_t); 4], x: &PackedPair14) -> [[int32x4_t; 1]; 2] {
    // SAFETY: the digit arrays hold 64 bytes each; callers have `i8mm`.
    unsafe {
        let mut hi = [vdupq_n_s32(0); 2];
        let mut lo = [vdupq_n_s32(0); 2];
        for (j, (w01, w23)) in w.iter().enumerate() {
            let xh = vld1q_s8(x.hi.as_ptr().add(16 * j));
            let xl = vld1q_s8(x.lo.as_ptr().add(16 * j));
            hi[0] = smmla(hi[0], *w01, xh);
            hi[1] = smmla(hi[1], *w23, xh);
            lo[0] = smmla(lo[0], *w01, xl);
            lo[1] = smmla(lo[1], *w23, xl);
        }
        [0, 1].map(|k| [vmlaq_n_s32(lo[k], hi[k], 128)])
    }
}

packed_mmla!(
    q4_0x4_mmla,
    q4_0x4_sdot,
    BlockQ4_0x4,
    PackedPair8,
    1,
    isum_nib4_mmla
);
packed_mmla!(
    q4_0_16x4_mmla,
    q4_0_16x4_sdot,
    BlockQ4_0_16x4,
    PackedPair8,
    2,
    isum_nib4_mmla
);
/// `Q8_0x4` decode (`m = 1`) with `smmla`: the high and low digits of the
/// activations are the two rows of `smmla`'s second operand, so one
/// instruction gives `[w_2k·hi, w_2k·lo, w_2k+1·hi, w_2k+1·lo]` (twice the
/// products of two `sdot`s).
///
/// # Safety
///
/// The CPU must support `i8mm`; `x` holds the pairs of one activation row.
#[target_feature(enable = "dotprod,i8mm")]
unsafe fn q8_0x4_gemv_mmla(
    w: &[BlockQ8_0x4],
    x: &[PackedPair14],
    nb: usize,
    mut out: PackedOut<'_>,
) {
    // SAFETY: the caller guarantees `i8mm`; the digit arrays hold 64 bytes.
    unsafe {
        // Per block and chunk `j`: `[hi of values 8j.., lo of values 8j..]`
        // (a single row's pair holds it twice: take the first halves).
        let hl: Vec<[int8x16_t; 4]> = x[..nb]
            .iter()
            .map(|xb| {
                core::array::from_fn(|j| {
                    let h = vreinterpretq_s64_s8(vld1q_s8(xb.hi.as_ptr().add(16 * j)));
                    let l = vreinterpretq_s64_s8(vld1q_s8(xb.lo.as_ptr().add(16 * j)));
                    vreinterpretq_s8_s64(vzip1q_s64(h, l))
                })
            })
            .collect();
        for (p, panel) in w.chunks_exact(nb).enumerate() {
            let mut acc = vdupq_n_f32(0.0);
            for ((wb, xv), xb) in panel.iter().zip(&hl).zip(x) {
                let wv = q8x4_weights(wb);
                let mut a = [vdupq_n_s32(0); 2];
                for (j, (w01, w23)) in wv.iter().enumerate() {
                    a[0] = smmla(a[0], *w01, xv[j]);
                    a[1] = smmla(a[1], *w23, xv[j]);
                }
                // Even lanes: high digits of rows 0-3; odd lanes: low.
                let hi = vuzp1q_s32(a[0], a[1]);
                let lo = vuzp2q_s32(a[0], a[1]);
                let isum = vaddq_s32(vshlq_n_s32::<7>(hi), lo);
                acc = vaddq_f32(
                    acc,
                    term(&[scales4(wb.d)], vdupq_n_f32(xb.d[0]), &[isum], false),
                );
            }
            out.set_rows(4 * p, 0, &lanes(acc));
        }
    }
}

packed_mmla!(
    q8_0x4_mmla,
    q8_0x4_gemv_mmla,
    BlockQ8_0x4,
    PackedPair14,
    1,
    isum_q8x4_mmla
);

macro_rules! packed4_entries {
    ($($name:ident => $inner:ident, $block:ty, $act:ty;)*) => {
        $(
            fn $name(w: &[$block], x: &[$act], nb: usize, out: PackedOut<'_>) {
                // SAFETY: the table holding this entry is only handed out
                // when the CPU has the features `$inner` is compiled with.
                unsafe { $inner(w, x, nb, out) }
            }
        )*
    };
}

packed4_entries! {
    q4_0x4_dotprod => q4_0x4_sdot, BlockQ4_0x4, PackedPair8;
    q8_0x4_dotprod => q8_0x4_sdot, BlockQ8_0x4, PackedPair14;
    q4_0_16x4_dotprod => q4_0_16x4_sdot, BlockQ4_0_16x4, PackedPair8;
    q4_0x4_i8mm => q4_0x4_mmla, BlockQ4_0x4, PackedPair8;
    q8_0x4_i8mm => q8_0x4_mmla, BlockQ8_0x4, PackedPair14;
    q4_0_16x4_i8mm => q4_0_16x4_mmla, BlockQ4_0_16x4, PackedPair8;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scale_conversion_is_exact_for_finite_values() {
        for h in (0..=u16::MAX).step_by(8) {
            let bits: [u16; 8] = core::array::from_fn(|i| h + i as u16);
            // SAFETY: NEON is baseline; the arrays hold the lanes read.
            let all = unsafe {
                let (a, b) = scales8(bits);
                let four = scales4([bits[0], bits[1], bits[2], bits[3]]);
                [lanes(a), lanes(b), lanes(four)]
            };
            for (i, v) in all.iter().flatten().enumerate() {
                let h = bits[i % 8];
                if h & 0x7c00 == 0x7c00 {
                    continue; // infinity or NaN
                }
                let expected = super::super::act::f16_to_f32(h);
                assert_eq!(v.to_bits(), expected.to_bits(), "{h:#06x}");
            }
        }
    }
}
