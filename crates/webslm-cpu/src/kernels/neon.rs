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

// Adapted in part from ggml (ggml/src/ggml-cpu/arch/arm/quants.c), licensed
// under MIT. See THIRD_PARTY.md.

use core::arch::aarch64::*;
use core::arch::asm;

use webslm_core::quant::{BlockQ4_0, BlockQ8_0};

use super::act::{BlockQ8x, BlockQ14x, F16_RESCALE, Q14_MAX, Q14_OFFSET};
use super::{F32Tile, Kernels, f32_panel_tiled, scalar};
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
    ($fast:ident, $det:ident, $isa:expr, $q8:path, $q4:path) => {
        static $fast: Kernels = Kernels {
            isa: $isa,
            fused: true,
            dot: dot::<true>,
            axpy: axpy::<true>,
            quantize8,
            quantize14,
            f32_panel: f32_panel::<true>,
            q8_0: $q8,
            q4_0: $q4,
        };
        static $det: Kernels = Kernels {
            isa: $isa,
            fused: false,
            dot: dot::<false>,
            axpy: axpy::<false>,
            quantize8,
            quantize14,
            f32_panel: f32_panel::<false>,
            q8_0: $q8,
            q4_0: $q4,
        };
    };
}

tables!(NEON_FAST, NEON_DET, Isa::Neon, q8_0_neon, q4_0_neon);
tables!(
    DOTPROD_FAST,
    DOTPROD_DET,
    Isa::NeonDotprod,
    q8_0_dotprod,
    q4_0_dotprod
);
tables!(I8MM_FAST, I8MM_DET, Isa::NeonI8mm, q8_0_i8mm, q4_0_i8mm);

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

impl<const FMA: bool> F32Tile for NeonTile<FMA> {
    #[inline(always)]
    unsafe fn tile<const R: usize, const C: usize>(
        w: [&[f32]; R],
        x: [&[f32]; C],
    ) -> [[f32; C]; R] {
        let n = w[0].len();
        let full = n - n % 16;
        // SAFETY: every slice holds `n` floats (caller contract); loads
        // stay below `full`. NEON is baseline.
        let heads = unsafe {
            let mut acc = [[[vdupq_n_f32(0.0); 4]; C]; R];
            let mut i = 0;
            while i < full {
                let wv: [[float32x4_t; 4]; R] =
                    core::array::from_fn(|r| load16(w[r].as_ptr().add(i)));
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
            acc.map(|row| row.map(|a| reduce16(a)))
        };
        core::array::from_fn(|r| {
            core::array::from_fn(|c| heads[r][c] + scalar::tail_dot(&x[c][full..n], &w[r][full..n]))
        })
    }
}

fn f32_panel<const FMA: bool>(w: &[f32], x: &[f32], k: usize, out: &mut [f32]) {
    // SAFETY: NEON is baseline.
    unsafe { f32_panel_tiled::<NeonTile<FMA>>(w, x, k, out) }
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

/// f16 scales of four blocks to f32 (exact; see `act::f16_to_f32`).
#[inline(always)]
unsafe fn scales4(h: [u16; 4]) -> float32x4_t {
    // SAFETY: reads the four values of a local array; NEON is baseline.
    unsafe {
        let h = vmovl_u16(vld1_u16(h.as_ptr()));
        let magnitude = vshlq_n_u32::<13>(vandq_u32(h, vdupq_n_u32(0x7fff)));
        let scaled = vmulq_f32(vreinterpretq_f32_u32(magnitude), vdupq_n_f32(F16_RESCALE));
        let sign = vshlq_n_u32::<16>(vandq_u32(h, vdupq_n_u32(0x8000)));
        vreinterpretq_f32_u32(vorrq_u32(vreinterpretq_u32_f32(scaled), sign))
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

/// Runs `rows4` over groups of four weight rows (the last group padded by
/// repeating its last row) and every activation row, and stores the lanes
/// of real rows.
macro_rules! panel_rows4 {
    ($rows4:ident, $w:expr, $x:expr, $nb:expr, $out:expr) => {{
        let (w, x, nb, out) = ($w, $x, $nb, $out);
        let m = x.len() / nb;
        let rows = w.len() / nb;
        let row = |r: usize| &w[r * nb..(r + 1) * nb];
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
                // SAFETY: every row holds `nb` blocks, like each activation
                // row; the enclosing function has the features `$rows4`
                // needs.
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
    panel_rows4!(rows4_q8_neon, w, x, nb, out);
}

fn q4_0_neon(w: &[BlockQ4_0], x: &[BlockQ8x], nb: usize, out: &mut [f32]) {
    panel_rows4!(rows4_q4_neon, w, x, nb, out);
}

/// # Safety
///
/// The CPU must support `dotprod`.
#[target_feature(enable = "dotprod")]
unsafe fn q8_0_panel_dotprod(w: &[BlockQ8_0], x: &[BlockQ14x], nb: usize, out: &mut [f32]) {
    panel_rows4!(rows4_q8_dotprod, w, x, nb, out);
}

/// # Safety
///
/// The CPU must support `dotprod`.
#[target_feature(enable = "dotprod")]
unsafe fn q4_0_panel_dotprod(w: &[BlockQ4_0], x: &[BlockQ8x], nb: usize, out: &mut [f32]) {
    panel_rows4!(rows4_q4_dotprod, w, x, nb, out);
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
        panel_rows4!(rows4_q8_dotprod, w, x, nb, out);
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
        panel_rows4!(rows4_q4_dotprod, w, x, nb, out);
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
