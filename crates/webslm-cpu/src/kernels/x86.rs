//! x86_64 kernels: AVX2 with FMA, and the AVX-VNNI / AVX-512 VNNI variants
//! whose `vpdpbusd` replaces the `vpmaddubsw` + `vpmaddwd` pair.
//!
//! Quantized dot products follow ggml's AVX2 kernels (ggml-cpu quants,
//! MIT): signed bytes are multiplied as `|w| · (x · sign(w))` so the
//! unsigned-by-signed instructions apply, Q4_0 nibbles are unpacked to
//! signed bytes, and activations are quantized with `vcvtps2dq` (round to
//! nearest even) and packed like `quantize_row_q8_0`. The float combination
//! of block results follows the scalar reference (see `super`).

// Adapted in part from ggml (ggml/src/ggml-cpu/arch/x86/quants.c), licensed
// under MIT. See THIRD_PARTY.md.

use core::arch::x86_64::*;

use webslm_core::quant::{BlockQ4_0, BlockQ8_0};

use super::act::{BlockQ8x, BlockQ14x, F16_RESCALE, Q14_MAX, Q14_OFFSET};
use super::{F32Tile, Kernels, f32_panel_tiled, scalar};
use crate::isa::Isa;

pub(super) fn table(isa: Isa, deterministic: bool) -> &'static Kernels {
    match (isa, deterministic) {
        (Isa::Avx2, false) => &AVX2_FAST,
        (Isa::Avx2, true) => &AVX2_DET,
        (Isa::AvxVnni, false) => &AVXVNNI_FAST,
        (Isa::AvxVnni, true) => &AVXVNNI_DET,
        (Isa::Avx512Vnni, false) => &AVX512VNNI_FAST,
        _ => &AVX512VNNI_DET,
    }
}

macro_rules! tables {
    ($fast:ident, $det:ident, $isa:expr, $q8:path, $q4:path) => {
        static $fast: Kernels = Kernels {
            isa: $isa,
            fused: true,
            dot: dot_fma,
            axpy: axpy_fma,
            quantize8,
            quantize14,
            f32_panel: f32_panel_fma,
            q8_0: $q8,
            q4_0: $q4,
        };
        static $det: Kernels = Kernels {
            isa: $isa,
            fused: false,
            dot: dot_det,
            axpy: axpy_det,
            quantize8,
            quantize14,
            f32_panel: f32_panel_det,
            q8_0: $q8,
            q4_0: $q4,
        };
    };
}

tables!(AVX2_FAST, AVX2_DET, Isa::Avx2, q8_0_avx2, q4_0_avx2);
tables!(
    AVXVNNI_FAST,
    AVXVNNI_DET,
    Isa::AvxVnni,
    q8_0_avx2,
    q4_0_avxvnni
);
tables!(
    AVX512VNNI_FAST,
    AVX512VNNI_DET,
    Isa::Avx512Vnni,
    q8_0_avx2,
    q4_0_avx512vnni
);

// Every function below that uses AVX2 instructions is compiled with
// `avx2,fma` and is only reachable through the tables above, which
// `Kernels::get` hands out only after `Isa::is_supported` detected the
// features. The safe wrappers at the bottom state this once each.

// ---- f32 -------------------------------------------------------------

#[inline(always)]
unsafe fn madd<const FMA: bool>(acc: __m256, a: __m256, b: __m256) -> __m256 {
    // SAFETY: callers are compiled with `avx2,fma`.
    unsafe {
        if FMA {
            _mm256_fmadd_ps(a, b, acc)
        } else {
            _mm256_add_ps(acc, _mm256_mul_ps(a, b))
        }
    }
}

/// The reference 16-lane combination of `[l0..l7]`, `[l8..l15]`.
#[inline(always)]
unsafe fn reduce16(a: [__m256; 2]) -> f32 {
    // SAFETY: callers are compiled with `avx2,fma`.
    unsafe {
        let v8 = _mm256_add_ps(a[0], a[1]);
        let v4 = _mm_add_ps(_mm256_castps256_ps128(v8), _mm256_extractf128_ps::<1>(v8));
        // [v4[0] + v4[2], v4[1] + v4[3], ..]
        let v2 = _mm_add_ps(v4, _mm_movehl_ps(v4, v4));
        let v1 = _mm_add_ss(v2, _mm_shuffle_ps::<0b01>(v2, v2));
        _mm_cvtss_f32(v1)
    }
}

#[inline(always)]
unsafe fn load16(p: *const f32) -> [__m256; 2] {
    // SAFETY: the caller guarantees 16 readable floats and AVX.
    unsafe { [_mm256_loadu_ps(p), _mm256_loadu_ps(p.add(8))] }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_avx<const FMA: bool>(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let full = n - n % 16;
    // SAFETY: loads stay below `full`; AVX2 and FMA are enabled.
    unsafe {
        let mut acc = [_mm256_setzero_ps(); 2];
        let mut i = 0;
        while i < full {
            let (x, y) = (load16(a.as_ptr().add(i)), load16(b.as_ptr().add(i)));
            acc[0] = madd::<FMA>(acc[0], x[0], y[0]);
            acc[1] = madd::<FMA>(acc[1], x[1], y[1]);
            i += 16;
        }
        reduce16(acc) + scalar::tail_dot(&a[full..n], &b[full..n])
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_avx<const FMA: bool>(a: f32, x: &[f32], y: &mut [f32]) {
    let n = x.len().min(y.len());
    let full = n - n % 8;
    // SAFETY: accesses stay below `full`; AVX2 and FMA are enabled.
    unsafe {
        let va = _mm256_set1_ps(a);
        let mut i = 0;
        while i < full {
            let py = y.as_mut_ptr().add(i);
            let v = madd::<FMA>(_mm256_loadu_ps(py), va, _mm256_loadu_ps(x.as_ptr().add(i)));
            _mm256_storeu_ps(py, v);
            i += 8;
        }
    }
    for (o, &v) in y[full..n].iter_mut().zip(&x[full..n]) {
        *o += a * v;
    }
}

/// AVX2 f32 tiles, fused (`FMA`) or not.
struct AvxTile<const FMA: bool>;

impl<const FMA: bool> F32Tile for AvxTile<FMA> {
    #[inline(always)]
    unsafe fn tile<const R: usize, const C: usize>(
        w: [&[f32]; R],
        x: [&[f32]; C],
    ) -> [[f32; C]; R] {
        let n = w[0].len();
        let full = n - n % 16;
        // SAFETY: every slice holds `n` floats (caller contract); loads
        // stay below `full`; the caller guarantees AVX2 and FMA.
        let heads = unsafe {
            let mut acc = [[[_mm256_setzero_ps(); 2]; C]; R];
            let mut i = 0;
            while i < full {
                let wv: [[__m256; 2]; R] = core::array::from_fn(|r| load16(w[r].as_ptr().add(i)));
                let xv: [[__m256; 2]; C] = core::array::from_fn(|c| load16(x[c].as_ptr().add(i)));
                for r in 0..R {
                    for c in 0..C {
                        for l in 0..2 {
                            acc[r][c][l] = madd::<FMA>(acc[r][c][l], xv[c][l], wv[r][l]);
                        }
                    }
                }
                i += 16;
            }
            let mut heads = [[0f32; C]; R];
            for r in 0..R {
                for c in 0..C {
                    heads[r][c] = reduce16(acc[r][c]);
                }
            }
            heads
        };
        core::array::from_fn(|r| {
            core::array::from_fn(|c| heads[r][c] + scalar::tail_dot(&x[c][full..n], &w[r][full..n]))
        })
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn f32_panel_avx<const FMA: bool>(w: &[f32], x: &[f32], k: usize, out: &mut [f32]) {
    // SAFETY: AVX2 and FMA are enabled in this function.
    unsafe { f32_panel_tiled::<AvxTile<FMA>>(w, x, k, out) }
}

// ---- Activation quantization -----------------------------------------

/// Loads 32 floats and returns them with `max |x|`.
///
/// # Safety
///
/// The CPU must support AVX2.
#[inline(always)]
unsafe fn load32_amax(xs: &[f32; 32]) -> ([__m256; 4], f32) {
    // SAFETY: `xs` holds 32 floats; the caller guarantees AVX2.
    unsafe {
        let p = xs.as_ptr();
        let v = [
            _mm256_loadu_ps(p),
            _mm256_loadu_ps(p.add(8)),
            _mm256_loadu_ps(p.add(16)),
            _mm256_loadu_ps(p.add(24)),
        ];
        let sign = _mm256_set1_ps(-0.0);
        let mut amax = _mm256_andnot_ps(sign, v[0]);
        for vj in &v[1..] {
            amax = _mm256_max_ps(amax, _mm256_andnot_ps(sign, *vj));
        }
        let m4 = _mm_max_ps(
            _mm256_castps256_ps128(amax),
            _mm256_extractf128_ps::<1>(amax),
        );
        let m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        let m1 = _mm_max_ss(m2, _mm_movehdup_ps(m2));
        (v, _mm_cvtss_f32(m1))
    }
}

/// Packs 32 integers in `[-127, 127]` into bytes, in order.
///
/// # Safety
///
/// The CPU must support AVX2.
#[inline(always)]
unsafe fn pack_i8(q: [__m256i; 4]) -> __m256i {
    // SAFETY: the caller guarantees AVX2.
    unsafe {
        let i01 = _mm256_packs_epi32(q[0], q[1]);
        let i23 = _mm256_packs_epi32(q[2], q[3]);
        let packed = _mm256_packs_epi16(i01, i23);
        _mm256_permutevar8x32_epi32(packed, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7))
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn quantize8_avx2(x: &[f32], out: &mut [BlockQ8x]) {
    for (xs, block) in x.as_chunks::<32>().0.iter().zip(out) {
        // SAFETY: `block.qs` holds 32 bytes; AVX2 is enabled.
        unsafe {
            let (v, amax) = load32_amax(xs);
            let d = amax / 127.0;
            let id = if d != 0.0 { 1.0 / d } else { 0.0 };
            let vid = _mm256_set1_ps(id);
            // Round to nearest even (the default MXCSR mode).
            let q = [
                _mm256_cvtps_epi32(_mm256_mul_ps(v[0], vid)),
                _mm256_cvtps_epi32(_mm256_mul_ps(v[1], vid)),
                _mm256_cvtps_epi32(_mm256_mul_ps(v[2], vid)),
                _mm256_cvtps_epi32(_mm256_mul_ps(v[3], vid)),
            ];
            let sum = _mm256_add_epi32(_mm256_add_epi32(q[0], q[1]), _mm256_add_epi32(q[2], q[3]));
            let s4 = _mm_add_epi32(
                _mm256_castsi256_si128(sum),
                _mm256_extracti128_si256::<1>(sum),
            );
            let s2 = _mm_add_epi32(s4, _mm_unpackhi_epi64(s4, s4));
            let s1 = _mm_add_epi32(s2, _mm_shuffle_epi32::<0b01>(s2));
            _mm256_storeu_si256(block.qs.as_mut_ptr().cast(), pack_i8(q));
            block.d = d;
            block.sum = _mm_cvtsi128_si32(s1);
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn quantize14_avx2(x: &[f32], out: &mut [BlockQ14x]) {
    for (xs, block) in x.as_chunks::<32>().0.iter().zip(out) {
        // SAFETY: the block arrays hold 32 values each; AVX2 is enabled.
        unsafe {
            let (v, amax) = load32_amax(xs);
            let d = amax / Q14_MAX;
            let id = if d != 0.0 { 1.0 / d } else { 0.0 };
            let vid = _mm256_set1_ps(id);
            let (c64, offset, mask) = (
                _mm256_set1_epi32(64),
                _mm256_set1_epi32(Q14_OFFSET),
                _mm256_set1_epi32(127),
            );
            let mut vs = [_mm256_setzero_si256(); 4];
            let mut digits = [[_mm256_setzero_si256(); 4]; 4];
            for j in 0..4 {
                // Round to nearest even (the default MXCSR mode), then the
                // integer digit arithmetic of `q14_digits`.
                let q = _mm256_cvtps_epi32(_mm256_mul_ps(v[j], vid));
                let hi = _mm256_srai_epi32::<7>(_mm256_add_epi32(q, c64));
                let u = _mm256_add_epi32(q, offset);
                vs[j] = q;
                digits[0][j] = hi;
                digits[1][j] = _mm256_sub_epi32(q, _mm256_slli_epi32::<7>(hi));
                digits[2][j] = _mm256_srai_epi32::<7>(u);
                digits[3][j] = _mm256_and_si256(u, mask);
            }
            for j in 0..2 {
                let packed = _mm256_packs_epi32(vs[2 * j], vs[2 * j + 1]);
                let ordered = _mm256_permute4x64_epi64::<0b11_01_10_00>(packed);
                _mm256_storeu_si256(block.v.as_mut_ptr().add(16 * j).cast(), ordered);
            }
            _mm256_storeu_si256(block.hi.as_mut_ptr().cast(), pack_i8(digits[0]));
            _mm256_storeu_si256(block.lo.as_mut_ptr().cast(), pack_i8(digits[1]));
            _mm256_storeu_si256(block.uhi.as_mut_ptr().cast(), pack_i8(digits[2]));
            _mm256_storeu_si256(block.ulo.as_mut_ptr().cast(), pack_i8(digits[3]));
            block.d = d;
        }
    }
}

// ---- Quantized panels -------------------------------------------------

/// f16 scales of four blocks to f32 (exact; see `act::f16_to_f32`).
#[inline(always)]
unsafe fn scales4(h: [u16; 4]) -> __m128 {
    // SAFETY: SSE2 is part of x86_64.
    unsafe {
        let h = _mm_setr_epi32(
            i32::from(h[0]),
            i32::from(h[1]),
            i32::from(h[2]),
            i32::from(h[3]),
        );
        let magnitude = _mm_slli_epi32::<13>(_mm_and_si128(h, _mm_set1_epi32(0x7fff)));
        let scaled = _mm_mul_ps(_mm_castsi128_ps(magnitude), _mm_set1_ps(F16_RESCALE));
        let sign = _mm_slli_epi32::<16>(_mm_and_si128(h, _mm_set1_epi32(0x8000)));
        _mm_or_ps(scaled, _mm_castsi128_ps(sign))
    }
}

/// `[Σp0, Σp1, Σp2, Σp3]` (exact).
#[inline(always)]
unsafe fn hsum4(p: [__m256i; 4]) -> __m128i {
    // SAFETY: callers are compiled with AVX2.
    unsafe {
        let h = _mm256_hadd_epi32(_mm256_hadd_epi32(p[0], p[1]), _mm256_hadd_epi32(p[2], p[3]));
        _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256::<1>(h))
    }
}

/// `Σ w · v` of a Q8_0 block and 14-bit activations, as eight partial
/// sums: weights widened to 16 bits, `vpmaddwd` (pair sums stay below
/// 2 · 127 · 8191).
///
/// # Safety
///
/// The CPU must support AVX2.
#[inline(always)]
unsafe fn isum_q8(w: &BlockQ8_0, x: &BlockQ14x) -> __m256i {
    // SAFETY: the arrays hold 32 values each; the caller guarantees AVX2.
    unsafe {
        let w0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(w.qs.as_ptr().cast()));
        let w1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(w.qs.as_ptr().add(16).cast()));
        let v0 = _mm256_loadu_si256(x.v.as_ptr().cast());
        let v1 = _mm256_loadu_si256(x.v.as_ptr().add(16).cast());
        _mm256_add_epi32(_mm256_madd_epi16(w0, v0), _mm256_madd_epi16(w1, v1))
    }
}

/// The 32 values of a Q4_0 block, unpacked to signed bytes.
///
/// # Safety
///
/// The CPU must support AVX2.
#[inline(always)]
unsafe fn q4_values(b: &BlockQ4_0) -> __m256i {
    // SAFETY: `qs` holds 16 bytes; the caller guarantees AVX2.
    unsafe {
        let q = _mm_loadu_si128(b.qs.as_ptr().cast());
        let mask = _mm_set1_epi8(0x0f);
        let lo = _mm_and_si128(q, mask);
        let hi = _mm_and_si128(_mm_srli_epi16::<4>(q), mask);
        _mm256_sub_epi8(_mm256_set_m128i(hi, lo), _mm256_set1_epi8(8))
    }
}

/// Integer dot products of 32 signed bytes, as eight partial sums.
trait IntDot {
    /// # Safety
    /// Requires the instruction set of the implementation.
    unsafe fn idot(w: __m256i, x: __m256i) -> __m256i;
}

/// `vpmaddubsw` then `vpmaddwd` (AVX2).
struct Avx2Dot;
/// `vpdpbusd` (AVX-VNNI).
struct AvxVnniDot;
/// `vpdpbusd` (AVX-512 VNNI with VL).
struct Avx512VnniDot;

impl IntDot for Avx2Dot {
    #[inline(always)]
    unsafe fn idot(w: __m256i, x: __m256i) -> __m256i {
        // SAFETY: the caller guarantees AVX2. |w| <= 127 and |x| <= 127,
        // so the 16-bit pair sums (<= 2·127²) never saturate.
        unsafe {
            let aw = _mm256_sign_epi8(w, w);
            let sx = _mm256_sign_epi8(x, w);
            _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), _mm256_set1_epi16(1))
        }
    }
}

impl IntDot for AvxVnniDot {
    #[inline(always)]
    unsafe fn idot(w: __m256i, x: __m256i) -> __m256i {
        // SAFETY: the caller guarantees AVX2 and AVX-VNNI.
        unsafe {
            let aw = _mm256_sign_epi8(w, w);
            let sx = _mm256_sign_epi8(x, w);
            _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), aw, sx)
        }
    }
}

impl IntDot for Avx512VnniDot {
    #[inline(always)]
    unsafe fn idot(w: __m256i, x: __m256i) -> __m256i {
        // SAFETY: the caller guarantees AVX2, AVX-512 VNNI and VL.
        unsafe {
            let aw = _mm256_sign_epi8(w, w);
            let sx = _mm256_sign_epi8(x, w);
            _mm256_dpbusd_epi32(_mm256_setzero_si256(), aw, sx)
        }
    }
}

/// Four weight rows against one activation row, one output per lane:
/// `Σ_b (d_w · d_x) · isum` in block order.
///
/// # Safety
///
/// The CPU must support AVX2 and whatever `isum` uses; every row holds
/// `x.len()` blocks.
#[inline(always)]
unsafe fn rows4<B, A>(
    w: [&[B]; 4],
    x: &[A],
    scales: impl Fn(&B, &A) -> (u16, f32),
    isum: impl Fn(&B, &A) -> __m256i,
) -> __m128 {
    // SAFETY: guaranteed by the caller.
    unsafe {
        let mut acc = _mm_setzero_ps();
        for (b, xb) in x.iter().enumerate() {
            debug_assert!(w.iter().all(|r| r.len() == x.len()));
            let (b0, b1, b2, b3) = (
                w[0].get_unchecked(b),
                w[1].get_unchecked(b),
                w[2].get_unchecked(b),
                w[3].get_unchecked(b),
            );
            let p = [isum(b0, xb), isum(b1, xb), isum(b2, xb), isum(b3, xb)];
            let isum = _mm_cvtepi32_ps(hsum4(p));
            let dx = scales(b0, xb).1;
            let dw = scales4([
                scales(b0, xb).0,
                scales(b1, xb).0,
                scales(b2, xb).0,
                scales(b3, xb).0,
            ]);
            let d = _mm_mul_ps(dw, _mm_set1_ps(dx));
            acc = _mm_add_ps(acc, _mm_mul_ps(d, isum));
        }
        acc
    }
}

/// Groups of four weight rows (the last one padded by repeating its last
/// row) against every activation row.
///
/// # Safety
///
/// As [`rows4`].
#[inline(always)]
unsafe fn panel<B, A>(
    w: &[B],
    x: &[A],
    nb: usize,
    out: &mut [f32],
    scales: impl Fn(&B, &A) -> (u16, f32) + Copy,
    isum: impl Fn(&B, &A) -> __m256i + Copy,
) {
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
            let mut lanes = [0f32; 4];
            // SAFETY: guaranteed by the caller; rows hold `nb` blocks.
            unsafe {
                let y = rows4(group, &x[i * nb..(i + 1) * nb], scales, isum);
                _mm_storeu_ps(lanes.as_mut_ptr(), y);
            }
            for (j, &v) in lanes.iter().enumerate().take(rows - r) {
                out[(r + j) * m + i] = v;
            }
        }
        r += 4;
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn q8_0_panel_avx2(w: &[BlockQ8_0], x: &[BlockQ14x], nb: usize, out: &mut [f32]) {
    // SAFETY: AVX2 is enabled in this function.
    unsafe {
        panel(w, x, nb, out, |w, x| (w.d, x.d), |w, x| isum_q8(w, x));
    }
}

/// Q4_0 panel with the integer dot product `D`.
///
/// # Safety
///
/// The CPU must support AVX2 and the instruction set of `D`.
#[inline(always)]
unsafe fn q4_0_panel<D: IntDot>(w: &[BlockQ4_0], x: &[BlockQ8x], nb: usize, out: &mut [f32]) {
    // SAFETY: guaranteed by the caller.
    unsafe {
        panel(
            w,
            x,
            nb,
            out,
            |w, x| (w.d, x.d),
            |w, x| D::idot(q4_values(w), _mm256_loadu_si256(x.qs.as_ptr().cast())),
        );
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn q4_0_panel_avx2(w: &[BlockQ4_0], x: &[BlockQ8x], nb: usize, out: &mut [f32]) {
    // SAFETY: AVX2 is enabled in this function.
    unsafe { q4_0_panel::<Avx2Dot>(w, x, nb, out) }
}

#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn q4_0_panel_avxvnni(w: &[BlockQ4_0], x: &[BlockQ8x], nb: usize, out: &mut [f32]) {
    // SAFETY: AVX2 and AVX-VNNI are enabled in this function.
    unsafe { q4_0_panel::<AvxVnniDot>(w, x, nb, out) }
}

#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn q4_0_panel_avx512vnni(w: &[BlockQ4_0], x: &[BlockQ8x], nb: usize, out: &mut [f32]) {
    // SAFETY: AVX2 and AVX-512 VNNI with VL are enabled in this function.
    unsafe { q4_0_panel::<Avx512VnniDot>(w, x, nb, out) }
}

// ---- Safe entry points ---------------------------------------------------
//
// SAFETY (all of them): reachable only through tables that `Kernels::get`
// returns after `Isa::is_supported` detected every feature the callee is
// compiled with.

fn dot_fma(a: &[f32], b: &[f32]) -> f32 {
    // SAFETY: see above.
    unsafe { dot_avx::<true>(a, b) }
}

fn dot_det(a: &[f32], b: &[f32]) -> f32 {
    // SAFETY: see above.
    unsafe { dot_avx::<false>(a, b) }
}

fn axpy_fma(a: f32, x: &[f32], y: &mut [f32]) {
    // SAFETY: see above.
    unsafe { axpy_avx::<true>(a, x, y) }
}

fn axpy_det(a: f32, x: &[f32], y: &mut [f32]) {
    // SAFETY: see above.
    unsafe { axpy_avx::<false>(a, x, y) }
}

fn f32_panel_fma(w: &[f32], x: &[f32], k: usize, out: &mut [f32]) {
    // SAFETY: see above.
    unsafe { f32_panel_avx::<true>(w, x, k, out) }
}

fn f32_panel_det(w: &[f32], x: &[f32], k: usize, out: &mut [f32]) {
    // SAFETY: see above.
    unsafe { f32_panel_avx::<false>(w, x, k, out) }
}

fn quantize8(x: &[f32], out: &mut [BlockQ8x]) {
    // SAFETY: see above.
    unsafe { quantize8_avx2(x, out) }
}

fn quantize14(x: &[f32], out: &mut [BlockQ14x]) {
    // SAFETY: see above.
    unsafe { quantize14_avx2(x, out) }
}

fn q8_0_avx2(w: &[BlockQ8_0], x: &[BlockQ14x], nb: usize, out: &mut [f32]) {
    // SAFETY: see above.
    unsafe { q8_0_panel_avx2(w, x, nb, out) }
}

fn q4_0_avx2(w: &[BlockQ4_0], x: &[BlockQ8x], nb: usize, out: &mut [f32]) {
    // SAFETY: see above.
    unsafe { q4_0_panel_avx2(w, x, nb, out) }
}

fn q4_0_avxvnni(w: &[BlockQ4_0], x: &[BlockQ8x], nb: usize, out: &mut [f32]) {
    // SAFETY: see above.
    unsafe { q4_0_panel_avxvnni(w, x, nb, out) }
}

fn q4_0_avx512vnni(w: &[BlockQ4_0], x: &[BlockQ8x], nb: usize, out: &mut [f32]) {
    // SAFETY: see above.
    unsafe { q4_0_panel_avx512vnni(w, x, nb, out) }
}
