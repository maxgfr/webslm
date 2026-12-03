//! x86_64 kernels: AVX2 with FMA, and the AVX-VNNI / AVX-512 VNNI variants
//! whose `vpdpbusd` replaces the `vpmaddubsw` + `vpmaddwd` pair.
//!
//! Quantized dot products follow ggml's AVX2 kernels (ggml-cpu quants,
//! MIT): signed bytes are multiplied as `|w| · (x · sign(w))` so the
//! unsigned-by-signed instructions apply, Q4_0 nibbles are unpacked to
//! signed bytes, and activations are quantized with `vcvtps2dq` (round to
//! nearest even) and packed like `quantize_row_q8_0`. The float combination
//! of block results follows the scalar reference (see `super`).

// Adapted in part from ggml (ggml/src/ggml-cpu/arch/x86/quants.c and
// arch/x86/repack.cpp), licensed under MIT. See THIRD_PARTY.md.

use core::arch::x86_64::*;

use webslm_core::quant::{BlockQ4_0, BlockQ4_0x16, BlockQ4_1, BlockQ4K, BlockQ8_0, QK};

use super::act::{BlockQ8x, BlockQ8x16, BlockQ14x, F16_RESCALE, Q14_MAX, Q14_OFFSET, f16_to_f32};
use super::gemm::{self, GEMM_PANEL, GemmRows, GemmTile};
use super::packed::{
    self, BlockQ4_0_16x8, BlockQ4_0x8, BlockQ8_0x8, BlockQ8h, BlockQ14s, PackedOut, Packing,
};
use super::{
    F32Tile, Kernels, LaneRow, TileRow, f32_lanes_tiled, f32_panel_tiled, q8_0_f32_panel_tiled,
    scalar,
};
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
    (
        $fast:ident, $det:ident, $isa:expr, $q4:path, $q41:path, $q4k:path, $q416:path,
        $q4x8:path, $q8x8:path, $q416x8:path
    ) => {
        static $fast: Kernels = Kernels {
            isa: $isa,
            fused: true,
            dot: dot_fma,
            axpy: axpy_fma,
            quantize8,
            quantize14,
            f32_panel: f32_panel_fma,
            f32_lanes: f32_lanes_fma,
            f32_gemm: f32_gemm_fma,
            q8_0_f32: q8_0_f32_panel_fma,
            q8_0: q8_0_avx2,
            q4_0: $q4,
            q4_1: $q41,
            q4_k: $q4k,
            q4_0_16: $q416,
            packing: Some(Packing::Rows8),
            q4_0x4: packed::q4_0x4_panel,
            q8_0x4: packed::q8_0x4_panel,
            q4_0x8: $q4x8,
            q8_0x8: $q8x8,
            q4_0_16x4: packed::q4_0_16x4_panel,
            q4_0_16x8: $q416x8,
        };
        static $det: Kernels = Kernels {
            isa: $isa,
            fused: false,
            dot: dot_det,
            axpy: axpy_det,
            quantize8,
            quantize14,
            f32_panel: f32_panel_det,
            f32_lanes: f32_lanes_det,
            f32_gemm: f32_gemm_det,
            q8_0_f32: q8_0_f32_panel_det,
            q8_0: q8_0_avx2,
            q4_0: $q4,
            q4_1: $q41,
            q4_k: $q4k,
            q4_0_16: $q416,
            packing: Some(Packing::Rows8),
            q4_0x4: packed::q4_0x4_panel,
            q8_0x4: packed::q8_0x4_panel,
            q4_0x8: $q4x8,
            q8_0x8: $q8x8,
            q4_0_16x4: packed::q4_0_16x4_panel,
            q4_0_16x8: $q416x8,
        };
    };
}

tables!(
    AVX2_FAST,
    AVX2_DET,
    Isa::Avx2,
    q4_0_avx2,
    q4_1_avx2,
    q4_k_avx2,
    q4_0_16_avx2,
    q4_0x8_avx2,
    q8_0x8_avx2,
    q4_0_16x8_avx2
);
tables!(
    AVXVNNI_FAST,
    AVXVNNI_DET,
    Isa::AvxVnni,
    q4_0_avxvnni,
    q4_1_avxvnni,
    q4_k_avxvnni,
    q4_0_16_avxvnni,
    q4_0x8_avxvnni,
    q8_0x8_avxvnni,
    q4_0_16x8_avxvnni
);
tables!(
    AVX512VNNI_FAST,
    AVX512VNNI_DET,
    Isa::Avx512Vnni,
    q4_0_avx512vnni,
    q4_1_avx512vnni,
    q4_k_avx512vnni,
    q4_0_16_avx512vnni,
    q4_0x8_avx512vnni,
    q8_0x8_avx512vnni,
    q4_0_16x8_avx512vnni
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

/// [`reduce16`] of sums taken in the lane layout: `a[0]` holds lanes `q +
/// 4t` at `4q + t` for `q` 0 and 1, `a[1]` for `q` 2 and 3, so each 128-bit
/// half `h` of lane group `q` gives `v4[q] = (h[0] + h[2]) + (h[1] +
/// h[3])`.
#[inline(always)]
unsafe fn reduce16_lanes(a: [__m256; 2]) -> f32 {
    // SAFETY: callers are compiled with `avx2,fma`.
    unsafe {
        let v4 = a.map(|v| {
            // [h0 + h2, h1 + h3, ..] then [(h0 + h2) + (h1 + h3), ..] per half.
            let u = _mm256_add_ps(v, _mm256_permute_ps::<0b01_00_11_10>(v));
            _mm256_add_ps(u, _mm256_permute_ps::<0b10_11_00_01>(u))
        });
        // Lane 0 of each half: `v4[0] + v4[2]`, then `v4[1] + v4[3]`.
        let s = _mm256_add_ps(v4[0], v4[1]);
        let v1 = _mm_add_ss(_mm256_castps256_ps128(s), _mm256_extractf128_ps::<1>(s));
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

/// Weight rows AVX2 tiles read 16 values at a time.
trait AvxRow<'a>: TileRow<'a> {
    /// Values `i..i + 16`.
    ///
    /// # Safety
    ///
    /// `i + 16` values must exist, and the CPU must support AVX2.
    unsafe fn load16(self, i: usize) -> [__m256; 2];
}

impl<'a> AvxRow<'a> for &'a [f32] {
    #[inline(always)]
    unsafe fn load16(self, i: usize) -> [__m256; 2] {
        // SAFETY: the caller guarantees 16 values from `i` and AVX.
        unsafe { load16(self.as_ptr().add(i)) }
    }
}

impl<'a> AvxRow<'a> for LaneRow<'a> {
    #[inline(always)]
    unsafe fn load16(self, i: usize) -> [__m256; 2] {
        // SAFETY: the caller guarantees 16 values from `i` and AVX.
        unsafe { load16(self.0.as_ptr().add(i)) }
    }
}

impl<'a> AvxRow<'a> for &'a [BlockQ8_0] {
    /// Dequantized in registers: `f32(q) · d` (exact).
    #[inline(always)]
    unsafe fn load16(self, i: usize) -> [__m256; 2] {
        // SAFETY: the caller guarantees 16 values from `i` (a multiple of
        // 16, so within one block) and AVX2.
        unsafe {
            let b = self.get_unchecked(i / QK);
            let d = _mm256_set1_ps(f16_to_f32(b.d));
            let q = _mm_loadu_si128(b.qs.as_ptr().add(i % QK).cast());
            let lo = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q));
            let hi = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(q)));
            [_mm256_mul_ps(lo, d), _mm256_mul_ps(hi, d)]
        }
    }
}

impl<'a, W: AvxRow<'a>, const FMA: bool> F32Tile<W> for AvxTile<FMA> {
    #[inline(always)]
    unsafe fn tile<const R: usize, const C: usize>(w: [W; R], x: [&[f32]; C]) -> [[f32; C]; R] {
        let n = w[0].values();
        let full = n - n % 16;
        // SAFETY: every row holds `n` values (caller contract); loads stay
        // below `full`; the caller guarantees AVX2 and FMA.
        let heads = unsafe {
            let mut acc = [[[_mm256_setzero_ps(); 2]; C]; R];
            let mut i = 0;
            while i < full {
                let wv: [[__m256; 2]; R] = core::array::from_fn(|r| w[r].load16(i));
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
                    heads[r][c] = if W::LANES {
                        reduce16_lanes(acc[r][c])
                    } else {
                        reduce16(acc[r][c])
                    };
                }
            }
            heads
        };
        core::array::from_fn(|r| {
            core::array::from_fn(|c| {
                heads[r][c] + scalar::tail_dot(&x[c][full..n], w[r].tail(full))
            })
        })
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn f32_panel_avx<const FMA: bool>(w: &[f32], x: &[f32], k: usize, out: &mut [f32]) {
    // SAFETY: AVX2 and FMA are enabled in this function.
    unsafe { f32_panel_tiled::<AvxTile<FMA>>(w, x, k, out) }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn f32_lanes_avx<const FMA: bool>(w: &[f32], x: &[f32], k: usize, out: &mut [f32]) {
    // SAFETY: AVX2 and FMA are enabled in this function.
    unsafe { f32_lanes_tiled::<AvxTile<FMA>>(w, x, k, out) }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn q8_0_f32_panel_avx<const FMA: bool>(
    w: &[BlockQ8_0],
    x: &[f32],
    k: usize,
    out: &mut [f32],
) {
    // SAFETY: AVX2 and FMA are enabled in this function.
    unsafe { q8_0_f32_panel_tiled::<AvxTile<FMA>>(w, x, k, out) }
}

// ---- f32 GEMM --------------------------------------------------------

/// AVX2 tiles of the f32 GEMM (see `super::gemm`), fused (`FMA`) or not:
/// a panel of eight activation rows per vector, each step multiplying it by
/// one value of a weight row (`vbroadcastss`).
struct AvxGemm<const FMA: bool>;

/// Pass `G` of an AVX2 GEMM tile over the first `full` values (a multiple
/// of 16), weight rows in the lane layout: `acc[t][r][v]` holds lane `G +
/// 4t`'s sums of weight row `r` for the eight activation rows of vector
/// `v`, and the pass returns `v4[G] = (acc[0] + acc[2]) + (acc[1] +
/// acc[3])` (see `super::gemm`).
///
/// # Safety
///
/// As [`GemmTile::tile`], with `full <= k`, and the CPU must support AVX2
/// and FMA.
#[inline(always)]
unsafe fn gemm_pass<const FMA: bool, const R: usize, const V: usize, const G: usize>(
    w: [*const f32; R],
    x: [*const f32; V],
    full: usize,
) -> [[__m256; V]; R] {
    // SAFETY: the caller guarantees `full <= k` values per weight row, the
    // packed activation values, AVX2 and FMA.
    unsafe {
        let mut acc = [[[_mm256_setzero_ps(); V]; R]; 4];
        // Position `j` of the weight rows (lanes `G + 4t` of a chunk), slot
        // `s` of the packed activations (`gemm_slot`, the pass's values in
        // order).
        let (mut j, mut s) = (4 * G, G * full / 4);
        while s < (G + 1) * full / 4 {
            for (q, acc) in acc.iter_mut().enumerate() {
                let xv: [__m256; V] =
                    core::array::from_fn(|v| _mm256_loadu_ps(x[v].add((s + q) * GEMM_PANEL)));
                for (r, acc) in acc.iter_mut().enumerate() {
                    let wv = _mm256_broadcast_ss(&*w[r].add(j + q));
                    for (a, &xv) in acc.iter_mut().zip(&xv) {
                        *a = madd::<FMA>(*a, xv, wv);
                    }
                }
            }
            j += 16;
            s += 4;
        }
        core::array::from_fn(|r| {
            core::array::from_fn(|v| {
                _mm256_add_ps(
                    _mm256_add_ps(acc[0][r][v], acc[2][r][v]),
                    _mm256_add_ps(acc[1][r][v], acc[3][r][v]),
                )
            })
        })
    }
}

impl<const FMA: bool> GemmTile for AvxGemm<FMA> {
    const WIDTH: usize = 8;
    const VECS: usize = 2;
    const REST: usize = 3;
    type Rows = AvxTile<FMA>;

    fn rows(v: usize) -> usize {
        // The 4 · R · V accumulators of a pass, the activation vectors and
        // one broadcast within the 16 registers: 12 + 1 + 1, 8 + 2 + 1.
        [3, 1][v.clamp(1, 2) - 1]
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
        // SAFETY: the caller's contract (AVX2 and FMA included).
        let head: [[__m256; V]; R] = unsafe {
            // `(v4[0] + v4[2]) + (v4[1] + v4[3])`: passes 0 and 2, then 1
            // and 3. The sums kept across a pass go through memory
            // (`black_box`): kept in registers, they would push the pass's
            // accumulators out of them.
            let keep = core::hint::black_box::<[[__m256; V]; R]>;
            let v0 = keep(gemm_pass::<FMA, R, V, 0>(w, x, full));
            let v2 = gemm_pass::<FMA, R, V, 2>(w, x, full);
            let even: [[__m256; V]; R] = keep(core::array::from_fn(|r| {
                core::array::from_fn(|v| _mm256_add_ps(v0[r][v], v2[r][v]))
            }));
            let v1 = keep(gemm_pass::<FMA, R, V, 1>(w, x, full));
            let v3 = gemm_pass::<FMA, R, V, 3>(w, x, full);
            core::array::from_fn(|r| {
                core::array::from_fn(|v| {
                    _mm256_add_ps(even[r][v], _mm256_add_ps(v1[r][v], v3[r][v]))
                })
            })
        };
        // Plain floats taken by value (a reference to the vectors would keep
        // them in memory).
        let y: [[[f32; 8]; V]; R] = core::array::from_fn(|r| {
            core::array::from_fn(|v| {
                // SAFETY: the caller guarantees `k` values per weight row,
                // the packed activation values and AVX2; eight floats into
                // an eight-float array.
                unsafe {
                    // The trailing products, in order, one activation row
                    // per lane.
                    let mut tail = _mm256_setzero_ps();
                    for j in full..k {
                        let xv = _mm256_loadu_ps(x[v].add(j * GEMM_PANEL));
                        tail = _mm256_add_ps(tail, _mm256_mul_ps(xv, _mm256_set1_ps(*w[r].add(j))));
                    }
                    let mut y = [0f32; 8];
                    _mm256_storeu_ps(y.as_mut_ptr(), _mm256_add_ps(head[r][v], tail));
                    y
                }
            })
        });
        // Indices across three dimensions of `y`, not one slice.
        #[allow(clippy::needless_range_loop)]
        for v in 0..V {
            for j in 0..8 {
                for r in 0..R {
                    out.set(r0 + r, i0 + 8 * v + j, y[r][v][j]);
                }
            }
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn f32_gemm_avx<const FMA: bool>(w: &[f32], ldw: usize, x: &GemmRows, out: PackedOut<'_>) {
    // SAFETY: AVX2 and FMA are enabled in this function.
    unsafe { gemm::gemm::<AvxGemm<FMA>>(w, ldw, x, out) }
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

    /// The same for unsigned `u <= 15` (nibbles) and signed `x`.
    ///
    /// # Safety
    /// Requires the instruction set of the implementation.
    unsafe fn udot(u: __m256i, x: __m256i) -> __m256i;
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

    #[inline(always)]
    unsafe fn udot(u: __m256i, x: __m256i) -> __m256i {
        // SAFETY: the caller guarantees AVX2. Pair sums are at most
        // 2·15·127: no saturation.
        unsafe { _mm256_madd_epi16(_mm256_maddubs_epi16(u, x), _mm256_set1_epi16(1)) }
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

    #[inline(always)]
    unsafe fn udot(u: __m256i, x: __m256i) -> __m256i {
        // SAFETY: the caller guarantees AVX2 and AVX-VNNI.
        unsafe { _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), u, x) }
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

    #[inline(always)]
    unsafe fn udot(u: __m256i, x: __m256i) -> __m256i {
        // SAFETY: the caller guarantees AVX2, AVX-512 VNNI and VL.
        unsafe { _mm256_dpbusd_epi32(_mm256_setzero_si256(), u, x) }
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
    // SAFETY: guaranteed by the caller.
    unsafe { panel4(w, nb, x, nb, out, |g, xr| rows4(g, xr, scales, isum)) }
}

/// Groups of four weight rows of `wn` blocks (the last group padded by
/// repeating its last row) against every activation row of `nb` blocks,
/// one output per lane of `rows4`.
///
/// # Safety
///
/// The CPU must support what `rows4` uses; `rows4` must accept rows of
/// `wn` blocks against `nb` activation blocks.
#[inline(always)]
unsafe fn panel4<B, A>(
    w: &[B],
    wn: usize,
    x: &[A],
    nb: usize,
    out: &mut [f32],
    rows4: impl Fn([&[B]; 4], &[A]) -> __m128,
) {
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
            let mut lanes = [0f32; 4];
            // SAFETY: guaranteed by the caller.
            unsafe {
                let y = rows4(group, &x[i * nb..(i + 1) * nb]);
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

// ---- 4-bit formats with unsigned nibbles (Q4_0_16, Q4_1, Q4_K) --------

/// f16 scales of eight blocks to f32 (exact; see `act::f16_to_f32`), as
/// lanes `0..4` and `4..8`.
///
/// # Safety
///
/// The CPU must support AVX2.
#[inline(always)]
unsafe fn scales8(h: [u16; 8]) -> (__m128, __m128) {
    // SAFETY: the caller guarantees AVX2.
    unsafe {
        let h = _mm256_cvtepu16_epi32(_mm_loadu_si128(h.as_ptr().cast()));
        let magnitude = _mm256_slli_epi32::<13>(_mm256_and_si256(h, _mm256_set1_epi32(0x7fff)));
        let scaled = _mm256_mul_ps(_mm256_castsi256_ps(magnitude), _mm256_set1_ps(F16_RESCALE));
        let sign = _mm256_slli_epi32::<16>(_mm256_and_si256(h, _mm256_set1_epi32(0x8000)));
        let f = _mm256_or_ps(scaled, _mm256_castsi256_ps(sign));
        (_mm256_castps256_ps128(f), _mm256_extractf128_ps::<1>(f))
    }
}

/// The nibbles of 16 bytes as 32 unsigned bytes: low nibbles, then high.
///
/// # Safety
///
/// The CPU must support AVX2.
#[inline(always)]
unsafe fn nibbles(q: __m128i) -> __m256i {
    // SAFETY: the caller guarantees AVX2.
    unsafe {
        let mask = _mm_set1_epi8(0x0f);
        _mm256_set_m128i(
            _mm_and_si128(_mm_srli_epi16::<4>(q), mask),
            _mm_and_si128(q, mask),
        )
    }
}

/// The nibbles of the `Q4_0_16` blocks `2b` and `2b + 1` of a row, loaded
/// as one vector `[qs_2b, qs_2b+1]`: unsigned, in the order of
/// [`BlockQ8x16::qs`].
///
/// # Safety
///
/// The CPU must support AVX2.
#[inline(always)]
unsafe fn q4_16_nibbles(pair: &[BlockQ4_0x16; 2]) -> __m256i {
    // SAFETY: each block holds 8 nibble bytes; the caller guarantees AVX2.
    unsafe {
        nibbles(_mm_unpacklo_epi64(
            _mm_loadl_epi64(pair[0].qs.as_ptr().cast()),
            _mm_loadl_epi64(pair[1].qs.as_ptr().cast()),
        ))
    }
}

/// Four rows' eight partial sums of [`q4_16_nibbles`] products (lanes `0,
/// 1, 4, 5` belong to block `2b`, lanes `2, 3, 6, 7` to block `2b + 1`) to
/// the totals of each block, offsets added (exact): `[r0 2b, r0 2b+1, r1
/// 2b, r1 2b+1]` and the same for rows 2 and 3.
///
/// # Safety
///
/// The CPU must support AVX2.
#[inline(always)]
unsafe fn row_pairs(p: [__m256i; 4], x: &BlockQ8x16) -> [__m128i; 2] {
    // SAFETY: `off` holds two i32; the caller guarantees AVX2.
    unsafe {
        let off = _mm_loadl_epi64(x.off.as_ptr().cast());
        let off = _mm_unpacklo_epi64(off, off);
        let half = |h: __m256i| {
            _mm_add_epi32(
                _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256::<1>(h)),
                off,
            )
        };
        [
            half(_mm256_hadd_epi32(p[0], p[1])),
            half(_mm256_hadd_epi32(p[2], p[3])),
        ]
    }
}

/// Four `Q4_0_16` weight rows (as pairs of blocks) against one activation
/// row, one output per lane, in the reference order (see `super`).
///
/// # Safety
///
/// The CPU must support AVX2 and the instruction set of `D`; every row
/// holds `x.len()` pairs.
#[inline(always)]
unsafe fn rows4_q4_16<D: IntDot>(w: [&[[BlockQ4_0x16; 2]]; 4], x: &[BlockQ8x16]) -> __m128 {
    // SAFETY: guaranteed by the caller.
    unsafe {
        let mut acc = _mm_setzero_ps();
        for (b, xb) in x.iter().enumerate() {
            debug_assert!(w.iter().all(|r| r.len() == x.len()));
            let p = w.map(|r| r.get_unchecked(b));
            let xv = _mm256_loadu_si256(xb.qs.as_ptr().cast());
            let s = row_pairs(p.map(|pair| D::udot(q4_16_nibbles(pair), xv)), xb);
            let dw = scales8([
                p[0][0].d, p[0][1].d, p[1][0].d, p[1][1].d, p[2][0].d, p[2][1].d, p[3][0].d,
                p[3][1].d,
            ]);
            // Each row's two terms are adjacent: `hadd` adds them before
            // the running sum.
            let dx = _mm_set1_ps(xb.d);
            let t0 = _mm_mul_ps(_mm_mul_ps(dw.0, dx), _mm_cvtepi32_ps(s[0]));
            let t1 = _mm_mul_ps(_mm_mul_ps(dw.1, dx), _mm_cvtepi32_ps(s[1]));
            acc = _mm_add_ps(acc, _mm_hadd_ps(t0, t1));
        }
        acc
    }
}

/// `acc + ((s · d_x) · isum + (o · d_x) · Σ q_x)`, the reference term of an
/// affine 4-bit block (see `super`).
///
/// # Safety
///
/// None beyond SSE2, which x86_64 always has.
#[inline(always)]
unsafe fn affine(acc: __m128, s: __m128, o: __m128, x: &BlockQ8x, isum: __m128i) -> __m128 {
    // SAFETY: SSE2 is part of x86_64.
    unsafe {
        let dx = _mm_set1_ps(x.d);
        let t = _mm_mul_ps(_mm_mul_ps(s, dx), _mm_cvtepi32_ps(isum));
        let u = _mm_mul_ps(_mm_mul_ps(o, dx), _mm_set1_ps(x.sum as f32));
        _mm_add_ps(acc, _mm_add_ps(t, u))
    }
}

/// Four Q4_1 weight rows against one activation row, one output per lane.
///
/// # Safety
///
/// The CPU must support AVX2 and the instruction set of `D`; every row
/// holds `x.len()` blocks.
#[inline(always)]
unsafe fn rows4_q4_1<D: IntDot>(w: [&[BlockQ4_1]; 4], x: &[BlockQ8x]) -> __m128 {
    // SAFETY: guaranteed by the caller.
    unsafe {
        let mut acc = _mm_setzero_ps();
        for (b, xb) in x.iter().enumerate() {
            debug_assert!(w.iter().all(|r| r.len() == x.len()));
            let blocks = w.map(|r| r.get_unchecked(b));
            let xv = _mm256_loadu_si256(xb.qs.as_ptr().cast());
            let p = blocks.map(|blk| D::udot(nibbles(_mm_loadu_si128(blk.qs.as_ptr().cast())), xv));
            let (s, o) = scales8([
                blocks[0].d,
                blocks[1].d,
                blocks[2].d,
                blocks[3].d,
                blocks[0].m,
                blocks[1].m,
                blocks[2].m,
                blocks[3].m,
            ]);
            acc = affine(acc, s, o, xb, hsum4(p));
        }
        acc
    }
}

/// Four Q4_K weight rows against one activation row, one output per lane.
/// The sub-block scales and offsets are unpacked once per super-block with
/// the scalar code (exact products, see `scalar::q4_k_scales`).
///
/// # Safety
///
/// The CPU must support AVX2 and the instruction set of `D`; every row
/// holds `x.len() / 8` super-blocks.
#[inline(always)]
unsafe fn rows4_q4_k<D: IntDot>(w: [&[BlockQ4K]; 4], x: &[BlockQ8x]) -> __m128 {
    // SAFETY: guaranteed by the caller.
    unsafe {
        let mut acc = _mm_setzero_ps();
        let mask = _mm256_set1_epi8(0x0f);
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
                    let q = _mm256_loadu_si256(blk.qs.as_ptr().add(QK * g).cast());
                    (
                        _mm256_and_si256(q, mask),
                        _mm256_and_si256(_mm256_srli_epi16::<4>(q), mask),
                    )
                });
                for (h, xb) in xs[2 * g..2 * g + 2].iter().enumerate() {
                    let xv = _mm256_loadu_si256(xb.qs.as_ptr().cast());
                    let p = q.map(|(lo, hi)| D::udot(if h == 0 { lo } else { hi }, xv));
                    let j = 2 * g + h;
                    acc = affine(
                        acc,
                        _mm_loadu_ps(s[j].as_ptr()),
                        _mm_loadu_ps(o[j].as_ptr()),
                        xb,
                        hsum4(p),
                    );
                }
            }
        }
        acc
    }
}

/// The three 4-bit panels with the integer dot product `D`, compiled with
/// the features `$features`.
macro_rules! nibble_panels {
    ($features:literal, $dot:ty, $q41:ident, $q4k:ident, $q416:ident) => {
        #[target_feature(enable = $features)]
        unsafe fn $q41(w: &[BlockQ4_1], x: &[BlockQ8x], nb: usize, out: &mut [f32]) {
            // SAFETY: the features are enabled in this function.
            unsafe { panel4(w, nb, x, nb, out, |g, xr| rows4_q4_1::<$dot>(g, xr)) }
        }

        #[target_feature(enable = $features)]
        unsafe fn $q4k(w: &[BlockQ4K], x: &[BlockQ8x], nb: usize, out: &mut [f32]) {
            // SAFETY: the features are enabled in this function.
            unsafe {
                panel4(w, nb / scalar::Q4K_SUBS, x, nb, out, |g, xr| {
                    rows4_q4_k::<$dot>(g, xr)
                })
            }
        }

        #[target_feature(enable = $features)]
        unsafe fn $q416(w: &[BlockQ4_0x16], x: &[BlockQ8x16], nb: usize, out: &mut [f32]) {
            // SAFETY: the features are enabled in this function.
            unsafe {
                panel4(w.as_chunks::<2>().0, nb, x, nb, out, |g, xr| {
                    rows4_q4_16::<$dot>(g, xr)
                })
            }
        }
    };
}

nibble_panels!(
    "avx2,fma",
    Avx2Dot,
    q4_1_panel_avx2,
    q4_k_panel_avx2,
    q4_0_16_panel_avx2
);
nibble_panels!(
    "avx2,fma,avxvnni",
    AvxVnniDot,
    q4_1_panel_avxvnni,
    q4_k_panel_avxvnni,
    q4_0_16_panel_avxvnni
);
nibble_panels!(
    "avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni",
    Avx512VnniDot,
    q4_1_panel_avx512vnni,
    q4_k_panel_avx512vnni,
    q4_0_16_panel_avx512vnni
);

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

fn f32_gemm_fma(w: &[f32], ldw: usize, x: &GemmRows, out: PackedOut<'_>) {
    // SAFETY: see above.
    unsafe { f32_gemm_avx::<true>(w, ldw, x, out) }
}

fn f32_gemm_det(w: &[f32], ldw: usize, x: &GemmRows, out: PackedOut<'_>) {
    // SAFETY: see above.
    unsafe { f32_gemm_avx::<false>(w, ldw, x, out) }
}

fn f32_lanes_fma(w: &[f32], x: &[f32], k: usize, out: &mut [f32]) {
    // SAFETY: see the table above.
    unsafe { f32_lanes_avx::<true>(w, x, k, out) }
}

fn f32_lanes_det(w: &[f32], x: &[f32], k: usize, out: &mut [f32]) {
    // SAFETY: see the table above.
    unsafe { f32_lanes_avx::<false>(w, x, k, out) }
}

fn q8_0_f32_panel_fma(w: &[BlockQ8_0], x: &[f32], k: usize, out: &mut [f32]) {
    // SAFETY: see above.
    unsafe { q8_0_f32_panel_avx::<true>(w, x, k, out) }
}

fn q8_0_f32_panel_det(w: &[BlockQ8_0], x: &[f32], k: usize, out: &mut [f32]) {
    // SAFETY: see above.
    unsafe { q8_0_f32_panel_avx::<false>(w, x, k, out) }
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

/// Safe entry points of the 4-bit panels (see above).
macro_rules! nibble_entries {
    ($($name:ident => $inner:ident: $block:ty, $act:ty;)*) => {
        $(
            fn $name(w: &[$block], x: &[$act], nb: usize, out: &mut [f32]) {
                // SAFETY: see above.
                unsafe { $inner(w, x, nb, out) }
            }
        )*
    };
}

nibble_entries! {
    q4_1_avx2 => q4_1_panel_avx2: BlockQ4_1, BlockQ8x;
    q4_k_avx2 => q4_k_panel_avx2: BlockQ4K, BlockQ8x;
    q4_0_16_avx2 => q4_0_16_panel_avx2: BlockQ4_0x16, BlockQ8x16;
    q4_1_avxvnni => q4_1_panel_avxvnni: BlockQ4_1, BlockQ8x;
    q4_k_avxvnni => q4_k_panel_avxvnni: BlockQ4K, BlockQ8x;
    q4_0_16_avxvnni => q4_0_16_panel_avxvnni: BlockQ4_0x16, BlockQ8x16;
    q4_1_avx512vnni => q4_1_panel_avx512vnni: BlockQ4_1, BlockQ8x;
    q4_k_avx512vnni => q4_k_panel_avx512vnni: BlockQ4K, BlockQ8x;
    q4_0_16_avx512vnni => q4_0_16_panel_avx512vnni: BlockQ4_0x16, BlockQ8x16;
}

// ---- Packed panels (eight interleaved rows) --------------------------------

/// Unsigned-by-signed byte dot products into 32-bit lanes, one lane per
/// weight row: `acc + Σ_{4 bytes} u · x`.
trait PackedDot {
    /// Whether 16-bit sums of `vpmaddubsw` results of nibbles are
    /// accumulated before widening (AVX2: one `vpmaddwd` per part instead
    /// of one per group).
    const WIDEN_ONCE: bool;

    /// `acc + Σ u · x` per 32-bit lane (`u` unsigned, `x` signed; every
    /// pair sum of `u · x` below `2^15` in magnitude).
    ///
    /// # Safety
    /// Requires the instruction set of the implementation.
    unsafe fn dp(acc: __m256i, u: __m256i, x: __m256i) -> __m256i;
}

impl PackedDot for Avx2Dot {
    const WIDEN_ONCE: bool = true;

    #[inline(always)]
    unsafe fn dp(acc: __m256i, u: __m256i, x: __m256i) -> __m256i {
        // SAFETY: the caller guarantees AVX2 and the pair-sum bound.
        unsafe {
            _mm256_add_epi32(
                acc,
                _mm256_madd_epi16(_mm256_maddubs_epi16(u, x), _mm256_set1_epi16(1)),
            )
        }
    }
}

impl PackedDot for AvxVnniDot {
    const WIDEN_ONCE: bool = false;

    #[inline(always)]
    unsafe fn dp(acc: __m256i, u: __m256i, x: __m256i) -> __m256i {
        // SAFETY: the caller guarantees AVX2 and AVX-VNNI.
        unsafe { _mm256_dpbusd_avx_epi32(acc, u, x) }
    }
}

impl PackedDot for Avx512VnniDot {
    const WIDEN_ONCE: bool = false;

    #[inline(always)]
    unsafe fn dp(acc: __m256i, u: __m256i, x: __m256i) -> __m256i {
        // SAFETY: the caller guarantees AVX2, AVX-512 VNNI and VL.
        unsafe { _mm256_dpbusd_epi32(acc, u, x) }
    }
}

/// Bytes `4g..4g + 4` of `qs` in every 32-bit lane.
#[inline(always)]
unsafe fn bcast4(qs: &[i8; QK], g: usize) -> __m256i {
    // SAFETY: `g < 8`, so the four bytes are in `qs`; AVX2 (callers).
    unsafe { _mm256_set1_epi32(qs.as_ptr().add(4 * g).cast::<i32>().read_unaligned()) }
}

/// The scales of eight rows (f16 bits) as f32, with F16C (exact for every
/// finite value).
#[inline(always)]
unsafe fn scales8x(d: &[u16]) -> __m256 {
    debug_assert!(d.len() >= 8);
    // SAFETY: 16 readable bytes; callers are compiled with `f16c`.
    unsafe { _mm256_cvtph_ps(_mm_loadu_si128(d.as_ptr().cast())) }
}

/// Integer sums of a packed 4-bit block of eight rows (`Q4_0x8`,
/// `Q4_0_16x8`: 128 bytes of nibbles) against `C` activation blocks, each
/// given with `8 · Σ x` per part: lane `r` is `Σ (n_r - 8) · x` over the
/// block (`H = 1`) or over values `0..16` and `16..32` (`H = 2`).
///
/// # Safety
///
/// The CPU must support AVX2 and the instruction set of `D`.
#[inline(always)]
unsafe fn isum_nib8<D: PackedDot, const C: usize, const H: usize>(
    qs: &[u8; 128],
    x: [(&[i8; QK], [i32; H]); C],
) -> [[__m256i; H]; C] {
    // SAFETY: guaranteed by the caller; `qs` holds 128 bytes.
    unsafe {
        let mask = _mm256_set1_epi8(0x0f);
        let mut lo = [_mm256_setzero_si256(); C];
        let mut hi = [_mm256_setzero_si256(); C];
        for c in 0..4 {
            let v = _mm256_loadu_si256(qs.as_ptr().add(32 * c).cast());
            // Lane `r`: row `r`'s values `4c..4c + 4` (low nibbles) and
            // `16 + 4c..` (high nibbles).
            let nl = _mm256_and_si256(v, mask);
            let nh = _mm256_and_si256(_mm256_srli_epi16::<4>(v), mask);
            for j in 0..C {
                let (xl, xh) = (bcast4(x[j].0, c), bcast4(x[j].0, c + 4));
                if D::WIDEN_ONCE {
                    // 16-bit pair sums of nibble products: at most
                    // 4 · 2 · 15 · 127 per part, exact.
                    lo[j] = _mm256_add_epi16(lo[j], _mm256_maddubs_epi16(nl, xl));
                    hi[j] = _mm256_add_epi16(hi[j], _mm256_maddubs_epi16(nh, xh));
                } else {
                    lo[j] = D::dp(lo[j], nl, xl);
                    hi[j] = D::dp(hi[j], nh, xh);
                }
            }
        }
        core::array::from_fn(|j| {
            let (l, h) = if D::WIDEN_ONCE {
                let ones = _mm256_set1_epi16(1);
                (
                    _mm256_madd_epi16(lo[j], ones),
                    _mm256_madd_epi16(hi[j], ones),
                )
            } else {
                (lo[j], hi[j])
            };
            let off = x[j].1;
            if H == 1 {
                [_mm256_sub_epi32(_mm256_add_epi32(l, h), _mm256_set1_epi32(off[0])); H]
            } else {
                core::array::from_fn(|k| {
                    let part = if k == 0 { l } else { h };
                    _mm256_sub_epi32(part, _mm256_set1_epi32(off[k]))
                })
            }
        })
    }
}

/// Integer sums of a `Q8_0x8` block against `C` activation blocks: lane `r`
/// is `Σ w_r · v = 128 · Σ (w_r + 128) · hi + Σ (w_r + 128) · lo - 128 · Σ
/// v`.
///
/// # Safety
///
/// The CPU must support AVX2 and the instruction set of `D`.
#[inline(always)]
unsafe fn isum_q8x8<D: PackedDot, const C: usize>(
    w: &BlockQ8_0x8,
    x: [&BlockQ14s; C],
) -> [[__m256i; 1]; C] {
    // SAFETY: guaranteed by the caller; `qs` holds 256 bytes. Pair sums of
    // `(w + 128) · digit` are at most 2 · 255 · 64.
    unsafe {
        let mut hi = [_mm256_setzero_si256(); C];
        let mut lo = [_mm256_setzero_si256(); C];
        for g in 0..8 {
            let u = _mm256_loadu_si256(w.qs.as_ptr().add(32 * g).cast());
            for j in 0..C {
                hi[j] = D::dp(hi[j], u, bcast4(&x[j].hi, g));
                lo[j] = D::dp(lo[j], u, bcast4(&x[j].lo, g));
            }
        }
        core::array::from_fn(|j| {
            let sum = _mm256_add_epi32(_mm256_slli_epi32::<7>(hi[j]), lo[j]);
            [_mm256_sub_epi32(sum, _mm256_set1_epi32(128 * x[j].sum))]
        })
    }
}

/// Activations of the `Rows8` panels.
trait Act8: Sync {
    fn d(&self) -> f32;
}

impl Act8 for BlockQ8x {
    #[inline(always)]
    fn d(&self) -> f32 {
        self.d
    }
}

impl Act8 for BlockQ14s {
    #[inline(always)]
    fn d(&self) -> f32 {
        self.d
    }
}

impl Act8 for BlockQ8h {
    #[inline(always)]
    fn d(&self) -> f32 {
        self.d
    }
}

/// Every panel of `w` against activation rows `i0..i0 + C`: lane `r` of the
/// result is the reference sum of row `r`'s terms in block order (`(d_w ·
/// d_x) · isum`, or for two parts `(d_0 · d_x) · isum_0 + (d_1 · d_x) ·
/// isum_1`).
///
/// # Safety
///
/// The CPU must support AVX2, F16C and what `isum` uses; every panel and
/// activation row holds `nb` blocks.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn tile8<W, A: Act8, const C: usize, const H: usize>(
    w: &[W],
    x: &[A],
    nb: usize,
    i0: usize,
    panel0: usize,
    kc: usize,
    out: &mut PackedOut<'_>,
    scales: impl Fn(&W) -> [__m256; H],
    isum: impl Fn(&W, [&A; C]) -> [[__m256i; H]; C],
) {
    // SAFETY: guaranteed by the caller.
    unsafe {
        // `kc` blocks at a time: every panel, then the next blocks (the
        // running sums wait in `state`).
        let mut state = vec![[_mm256_setzero_ps(); C]; w.len() / nb];
        let mut b0 = 0;
        while b0 < nb {
            let b1 = (b0 + kc).min(nb);
            for (panel, acc) in w.chunks_exact(nb).zip(state.iter_mut()) {
                for (b, wb) in (b0..).zip(&panel[b0..b1]) {
                    let xs: [&A; C] = core::array::from_fn(|j| x.get_unchecked((i0 + j) * nb + b));
                    let sums = isum(wb, xs);
                    let dw = scales(wb);
                    for j in 0..C {
                        let dx = _mm256_set1_ps(xs[j].d());
                        let t = |k: usize| {
                            _mm256_mul_ps(_mm256_mul_ps(dw[k], dx), _mm256_cvtepi32_ps(sums[j][k]))
                        };
                        let term = if H == 1 {
                            t(0)
                        } else {
                            _mm256_add_ps(t(0), t(1))
                        };
                        acc[j] = _mm256_add_ps(acc[j], term);
                    }
                }
            }
            b0 = b1;
        }
        for (p, acc) in state.iter().enumerate() {
            for (j, a) in acc.iter().enumerate() {
                let mut y = [0f32; 8];
                _mm256_storeu_ps(y.as_mut_ptr(), *a);
                out.set_rows(8 * (panel0 + p), i0 + j, &y);
            }
        }
    }
}

/// Packed panels in groups that fit in L2 ([`super::packed::group_panels`]),
/// each group against tiles of `C` activation rows (a tile kept while the
/// group's panels pass), then against the remaining rows one by one.
///
/// # Safety
///
/// As [`tile8`].
#[inline(always)]
unsafe fn panel8<W, A: Act8, const C: usize, const H: usize>(
    w: &[W],
    x: &[A],
    nb: usize,
    mut out: PackedOut<'_>,
    scales: impl Fn(&W) -> [__m256; H] + Copy,
    isum: impl Fn(&W, [&A; C]) -> [[__m256i; H]; C] + Copy,
    isum1: impl Fn(&W, [&A; 1]) -> [[__m256i; H]; 1] + Copy,
) {
    let m = out.m();
    let group = packed::group_panels::<W>(nb, m);
    let kc = packed::k_chunk::<A>(C);
    for (g, panels) in w.chunks(group * nb).enumerate() {
        let panel0 = g * group;
        let mut i = 0;
        // SAFETY: guaranteed by the caller.
        unsafe {
            while i + C <= m {
                tile8::<W, A, C, H>(panels, x, nb, i, panel0, kc, &mut out, scales, isum);
                i += C;
            }
            while i < m {
                tile8::<W, A, 1, H>(panels, x, nb, i, panel0, nb, &mut out, scales, isum1);
                i += 1;
            }
        }
    }
}

/// An 8-bit activation block and `8 · Σ x`.
#[inline(always)]
fn act8(a: &BlockQ8x) -> (&[i8; QK], [i32; 1]) {
    (&a.qs, [8 * a.sum])
}

/// An 8-bit activation block and `8 · Σ x` per half.
#[inline(always)]
fn act8h(a: &BlockQ8h) -> (&[i8; QK], [i32; 2]) {
    (&a.qs, [8 * a.sum[0], 8 * a.sum[1]])
}

/// The packed panels of one instruction set, `$c4` and `$c8` activation
/// rows per tile for the 4-bit and 8-bit formats (AVX-512 has 32 vector
/// registers, AVX2 16).
macro_rules! packed8_panels {
    ($q4:ident, $q8:ident, $q416:ident, $dot:ty, $features:literal, $c4:literal, $c8:literal) => {
        #[target_feature(enable = $features)]
        unsafe fn $q4(w: &[BlockQ4_0x8], x: &[BlockQ8x], nb: usize, out: PackedOut<'_>) {
            // SAFETY: the features are enabled in this function.
            unsafe {
                panel8::<_, _, $c4, 1>(
                    w,
                    x,
                    nb,
                    out,
                    |b| [scales8x(&b.d)],
                    |b, xs| isum_nib8::<$dot, $c4, 1>(&b.qs, xs.map(act8)),
                    |b, xs| isum_nib8::<$dot, 1, 1>(&b.qs, xs.map(act8)),
                );
            }
        }

        #[target_feature(enable = $features)]
        unsafe fn $q416(w: &[BlockQ4_0_16x8], x: &[BlockQ8h], nb: usize, out: PackedOut<'_>) {
            // SAFETY: the features are enabled in this function.
            unsafe {
                panel8::<_, _, $c4, 2>(
                    w,
                    x,
                    nb,
                    out,
                    |b| [scales8x(&b.d[..8]), scales8x(&b.d[8..])],
                    |b, xs| isum_nib8::<$dot, $c4, 2>(&b.qs, xs.map(act8h)),
                    |b, xs| isum_nib8::<$dot, 1, 2>(&b.qs, xs.map(act8h)),
                );
            }
        }

        #[target_feature(enable = $features)]
        unsafe fn $q8(w: &[BlockQ8_0x8], x: &[BlockQ14s], nb: usize, out: PackedOut<'_>) {
            // SAFETY: the features are enabled in this function.
            unsafe {
                panel8::<_, _, $c8, 1>(
                    w,
                    x,
                    nb,
                    out,
                    |b| [scales8x(&b.d)],
                    |b, xs| isum_q8x8::<$dot, $c8>(b, xs),
                    |b, xs| isum_q8x8::<$dot, 1>(b, xs),
                );
            }
        }
    };
}

packed8_panels!(
    q4_0x8_panel_avx2,
    q8_0x8_panel_avx2,
    q4_0_16x8_panel_avx2,
    Avx2Dot,
    "avx2,fma,f16c",
    4,
    2
);
packed8_panels!(
    q4_0x8_panel_avxvnni,
    q8_0x8_panel_avxvnni,
    q4_0_16x8_panel_avxvnni,
    AvxVnniDot,
    "avx2,fma,f16c,avxvnni",
    4,
    2
);
packed8_panels!(
    q4_0x8_panel_avx512vnni,
    q8_0x8_panel_avx512vnni,
    q4_0_16x8_panel_avx512vnni,
    Avx512VnniDot,
    "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni",
    4,
    4
);

macro_rules! packed8_entries {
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

packed8_entries! {
    q4_0x8_avx2 => q4_0x8_panel_avx2, BlockQ4_0x8, BlockQ8x;
    q8_0x8_avx2 => q8_0x8_panel_avx2, BlockQ8_0x8, BlockQ14s;
    q4_0_16x8_avx2 => q4_0_16x8_panel_avx2, BlockQ4_0_16x8, BlockQ8h;
    q4_0x8_avxvnni => q4_0x8_panel_avxvnni, BlockQ4_0x8, BlockQ8x;
    q8_0x8_avxvnni => q8_0x8_panel_avxvnni, BlockQ8_0x8, BlockQ14s;
    q4_0_16x8_avxvnni => q4_0_16x8_panel_avxvnni, BlockQ4_0_16x8, BlockQ8h;
    q4_0x8_avx512vnni => q4_0x8_panel_avx512vnni, BlockQ4_0x8, BlockQ8x;
    q8_0x8_avx512vnni => q8_0x8_panel_avx512vnni, BlockQ8_0x8, BlockQ14s;
    q4_0_16x8_avx512vnni => q4_0_16x8_panel_avx512vnni, BlockQ4_0_16x8, BlockQ8h;
}
