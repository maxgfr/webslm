//! f32 matmuls of several activation rows (prefill, encoders, image
//! models): register tiles of outer products, in the order of the decode
//! tiles.
//!
//! The decode tiles of `super` take dot products, 16 lanes per output, so a
//! tile holds four vectors per output and reloads every activation row for
//! every pair of weight rows. Here the activation rows are packed once per
//! matmul into panels of [`GEMM_PANEL`] rows, value-major ([`GemmRows`]),
//! and a tile of `R` weight rows × `V` vectors of activation rows multiplies
//! the vectors of one value of `V · width` activation rows by that value of
//! each weight row (broadcast): one load feeds `R` (or `V`) multiply-adds.
//! Tiles walk groups of activation rows that stay in L1 against blocks of
//! weight rows that stay in L1 too.
//!
//! # Numerics
//!
//! Every output is the reference f32 dot product of `super`: lane `l` (of
//! 16) sums the products of the values `j ≡ l (mod 16)` in index order, the
//! lanes are combined in the fixed tree of `scalar::reduce16`, and the `k %
//! 16` trailing products are summed in order (unfused) and added last.
//!
//! That tree first adds lanes `q`, `q + 4`, `q + 8` and `q + 12` into
//! `v4[q] = (l[q] + l[q + 8]) + (l[q + 4] + l[q + 12])`, then combines
//! `(v4[0] + v4[2]) + (v4[1] + v4[3])`. A tile runs four passes over the
//! values, pass `q` keeping one accumulator per lane `q + 4t` (`t < 4`),
//! weight row and vector (`4 · R · V` of them) and ending with `v4[q]`: no
//! lane sum outlives its pass, only the `v4` of each output (one vector per
//! weight row and vector of activation rows). NEON tiles instead keep each
//! pass's four lane sums (in memory) and form every `v4` after the last
//! pass, the same additions in the same order: on Apple cores, combining at
//! the end of each pass measured 5-9% slower. A pass reads its four values
//! of each 16-value chunk together, from weight rows in the lane layout
//! ([`interleave_lanes`]: f32 weights are stored that way at upload,
//! [`LaneWeight`]) and from activations packed by pass ([`gemm_slot`]).
//!
//! The products are an explicit multiply then add in deterministic tables
//! (and the scalar reference), a fused multiply-add in fast tables on FMA
//! hardware, as in the decode tiles: so a matmul gives the same bits
//! whatever its number of activation rows (a prefill and the same positions
//! decoded one at a time agree), its tile shapes, thread chunks or padding,
//! and deterministic tables reproduce the scalar reference bit for bit.

use webslm_core::{HostWeight, WeightData};

use super::packed::PackedOut;
use super::scalar::{LANES, reduce16};
use super::{F32Tile, LaneRow};

/// Activation rows from which f32 matmuls run on [`F32Gemm`] tiles (the
/// same results as the decode tiles, faster from this many rows).
pub const GEMM_MIN_ROWS: usize = 3;

/// Activation rows per panel of [`GemmRows`].
pub const GEMM_PANEL: usize = 8;

/// Where value `j` of `k` sits in a packed row of [`GemmRows`]: the values
/// of whole 16-value chunks grouped by pass (value `16c + 4t + q`, lane `4t
/// + q`, at `(q · chunks + c) · 4 + t`), so that pass `q` of a tile reads
/// its values (lanes `q`, `q + 4`, `q + 8`, `q + 12` of every chunk) in
/// order, then the `k % 16` trailing values in place.
#[inline(always)]
pub const fn gemm_slot(j: usize, k: usize) -> usize {
    let full = k - k % LANES;
    if j >= full {
        return j;
    }
    let (c, l) = (j / LANES, j % LANES);
    (l % 4 * (full / LANES) + c) * 4 + l / 4
}

/// Where value `j` of a row of `k` values sits in the lane layout
/// ([`interleave_lanes`]): value `16c + 4t + q` (lane `4t + q` of chunk
/// `c`) at `16c + 4q + t`, the `k % 16` trailing values in place.
#[inline(always)]
pub const fn lane_slot(j: usize, k: usize) -> usize {
    if j >= k - k % LANES {
        return j;
    }
    let l = j % LANES;
    j - l + l % 4 * 4 + l / 4
}

/// Rearranges a row into the lane layout, in place: each whole 16-value
/// chunk transposed as a 4 × 4 matrix (value `16c + 4t + q` to `16c + 4q +
/// t`), so that the four values of a GEMM pass (lanes `q`, `q + 4`, `q +
/// 8`, `q + 12`) are adjacent; the `len % 16` trailing values stay. Its own
/// inverse.
pub fn interleave_lanes(row: &mut [f32]) {
    for chunk in row.as_chunks_mut::<LANES>().0 {
        let c = *chunk;
        for q in 0..4 {
            for t in 0..4 {
                chunk[4 * q + t] = c[4 * t + q];
            }
        }
    }
}

/// `dst` = `src` in the lane layout ([`interleave_lanes`]).
///
/// # Panics
///
/// If the lengths differ.
pub fn copy_interleaved(src: &[f32], dst: &mut [f32]) {
    assert_eq!(src.len(), dst.len(), "row lengths");
    let (chunks, tail) = src.as_chunks::<LANES>();
    let (out, out_tail) = dst.as_chunks_mut::<LANES>();
    for (c, o) in chunks.iter().zip(out) {
        for q in 0..4 {
            for t in 0..4 {
                o[4 * q + t] = c[4 * t + q];
            }
        }
    }
    out_tail.copy_from_slice(tail);
}

/// An f32 weight stored in the lane layout of the GEMM: each row
/// rearranged by [`interleave_lanes`], in place at upload (the same size as
/// the plain rows, no second copy). The GEMM and the decode tiles read it
/// directly ([`super::matmul_lanes`]).
#[derive(Debug, Clone, PartialEq)]
pub struct LaneWeight {
    /// Output dimension.
    pub rows: usize,
    /// Input dimension.
    pub cols: usize,
    data: Vec<f32>,
}

impl LaneWeight {
    /// Rearranges an f32 weight in place, or gives the weight back when it
    /// is not f32.
    pub fn from_host(w: HostWeight) -> Result<Self, HostWeight> {
        let HostWeight { rows, cols, data } = w;
        match data {
            WeightData::F32(mut values) => {
                if cols > 0 {
                    values.chunks_exact_mut(cols).for_each(interleave_lanes);
                }
                Ok(Self {
                    rows,
                    cols,
                    data: values,
                })
            }
            data => Err(HostWeight { rows, cols, data }),
        }
    }

    /// The rows, in the lane layout.
    pub fn data(&self) -> &[f32] {
        &self.data
    }

    /// Bytes of the values.
    pub fn size_in_bytes(&self) -> usize {
        std::mem::size_of_val(self.data.as_slice())
    }

    /// Writes row `row` in its plain order into `out`.
    ///
    /// # Panics
    ///
    /// If the row is out of range or `out.len() != cols`.
    pub fn dequantize_row(&self, row: usize, out: &mut [f32]) {
        assert!(row < self.rows, "row {row} out of range");
        copy_interleaved(&self.data[row * self.cols..][..self.cols], out);
    }

    /// The weight back in its plain layout.
    pub fn unpack(&self) -> HostWeight {
        let mut values = self.data.clone();
        if self.cols > 0 {
            values
                .chunks_exact_mut(self.cols)
                .for_each(interleave_lanes);
        }
        HostWeight {
            rows: self.rows,
            cols: self.cols,
            data: WeightData::F32(values),
        }
    }
}

/// Activation rows packed for [`F32Gemm`]: panels of [`GEMM_PANEL`] rows,
/// value-major (value `j` of row `8p + i` at `(p · k + gemm_slot(j, k)) ·
/// 8 + i`), the rows past `m` of the last panel zero. The rows of the last
/// panel, when it is not whole, are also kept in the lane layout
/// ([`interleave_lanes`]): tiles may give them to the one-row kernels (see
/// [`GemmTile::REST`]).
#[derive(Debug, Clone, PartialEq)]
pub struct GemmRows {
    data: Vec<f32>,
    /// The last `m % GEMM_PANEL` rows, row-major, each in the lane layout.
    rest: Vec<f32>,
    m: usize,
    k: usize,
}

impl GemmRows {
    /// Packs `m` rows of `k` values (`x.len() == m · k`).
    pub fn pack(x: &[f32], m: usize, k: usize) -> Self {
        assert_eq!(x.len(), m * k, "activation rows");
        Self::pack_strided(x, m, k, k)
    }

    /// Packs `m` rows of `k` values, row `i` being `x[i · ld..i · ld + k]`.
    pub fn pack_strided(x: &[f32], m: usize, k: usize, ld: usize) -> Self {
        assert!(
            m == 0 || (ld >= k && x.len() >= (m - 1) * ld + k),
            "activation rows"
        );
        let panels = m.div_ceil(GEMM_PANEL);
        let len = panels * k * GEMM_PANEL;
        let row = |i: usize| &x[i * ld..i * ld + k];
        let mut rest: Vec<f32> = (m - m % GEMM_PANEL..m).flat_map(row).copied().collect();
        if k > 0 {
            rest.chunks_exact_mut(k).for_each(interleave_lanes);
        }
        // The rows past `m` of the last panel read zeros.
        let zeros = vec![0f32; if m.is_multiple_of(GEMM_PANEL) { 0 } else { k }];
        let full = k - k % LANES;
        let chunks = full / LANES;
        // Written once, without zeroing first: every value of every panel
        // is stored below.
        let mut data: Vec<f32> = Vec::with_capacity(len);
        let base = data.spare_capacity_mut().as_mut_ptr().cast::<f32>();
        for p in 0..panels {
            let first = p * GEMM_PANEL;
            let src: [*const f32; GEMM_PANEL] = std::array::from_fn(|i| {
                if first + i < m {
                    row(first + i).as_ptr()
                } else {
                    zeros.as_ptr()
                }
            });
            // SAFETY: panel `p` is `k · GEMM_PANEL` floats of the capacity
            // from `p · k · GEMM_PANEL`; every source holds `k` floats.
            unsafe {
                let dst = base.add(p * k * GEMM_PANEL);
                // Four values of each of the eight rows at a time (a block
                // read as vectors and transposed): lanes `4t..4t + 4` of
                // chunk `c`, value `4t + q` into slot `t` of pass `q`'s
                // group for the chunk (see `gemm_slot`).
                let pass = chunks * 4 * GEMM_PANEL;
                for c in 0..chunks {
                    for t in 0..LANES / 4 {
                        let j = c * LANES + 4 * t;
                        let at = c * 4 + t;
                        transpose_block(src.map(|r| r.add(j)), dst.add(at * GEMM_PANEL), pass);
                    }
                }
                for j in full..k {
                    for (i, r) in src.iter().enumerate() {
                        dst.add(j * GEMM_PANEL + i).write(*r.add(j));
                    }
                }
            }
        }
        // SAFETY: every panel was written whole above.
        unsafe { data.set_len(len) };
        Self { data, rest, m, k }
    }

    /// Activation rows.
    pub fn m(&self) -> usize {
        self.m
    }

    /// Values per row.
    pub fn k(&self) -> usize {
        self.k
    }

    /// The packed values.
    pub fn data(&self) -> &[f32] {
        &self.data
    }

    /// Activation row `i`, one of the last `m % GEMM_PANEL`, in the lane
    /// layout.
    #[inline(always)]
    pub(crate) fn rest_row(&self, i: usize) -> &[f32] {
        let at = (i - (self.m - self.m % GEMM_PANEL)) * self.k;
        &self.rest[at..at + self.k]
    }

    /// Pointer to the first packed value of the `width` activation rows
    /// from row `i` (a multiple of `width`, which divides [`GEMM_PANEL`]);
    /// value `j` of the same rows is `gemm_slot(j, k) · GEMM_PANEL` floats
    /// further.
    #[inline(always)]
    pub(crate) fn rows_ptr(&self, i: usize) -> *const f32 {
        let (p, j) = (i / GEMM_PANEL, i % GEMM_PANEL);
        debug_assert!(p * self.k * GEMM_PANEL < self.data.len().max(1));
        self.data[p * self.k * GEMM_PANEL..]
            .as_ptr()
            .wrapping_add(j)
    }
}

/// `to[q · stride + i] = block[i][q]`: four values of eight rows into four
/// slots of a panel, `stride` floats apart, on the SIMD shuffles of the
/// target (plain copies elsewhere).
///
/// # Safety
///
/// Every pointer of `block` must be valid for 4 reads, `to` for
/// `GEMM_PANEL` writes at `q · stride` for `q < 4`.
#[inline(always)]
unsafe fn transpose_block(block: [*const f32; GEMM_PANEL], to: *mut f32, stride: usize) {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is part of the aarch64 baseline; every pointer is to
    // four readable or writable floats.
    unsafe {
        use core::arch::aarch64::*;
        for half in 0..2 {
            let [a, b, c, d] = [0, 1, 2, 3].map(|i| vld1q_f32(block[4 * half + i]));
            let pairs = |x: float32x4_t| vreinterpretq_f64_f32(x);
            let (ab_lo, ab_hi) = (pairs(vzip1q_f32(a, b)), pairs(vzip2q_f32(a, b)));
            let (cd_lo, cd_hi) = (pairs(vzip1q_f32(c, d)), pairs(vzip2q_f32(c, d)));
            let t = [
                vzip1q_f64(ab_lo, cd_lo),
                vzip2q_f64(ab_lo, cd_lo),
                vzip1q_f64(ab_hi, cd_hi),
                vzip2q_f64(ab_hi, cd_hi),
            ];
            for (q, t) in t.into_iter().enumerate() {
                vst1q_f32(to.add(q * stride + 4 * half), vreinterpretq_f32_f64(t));
            }
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    // SAFETY: every pointer is to four readable or writable floats.
    unsafe {
        use core::arch::wasm32::*;
        for half in 0..2 {
            let [a, b, c, d] = [0, 1, 2, 3].map(|i| v128_load(block[4 * half + i].cast()));
            let ab_lo = i32x4_shuffle::<0, 4, 1, 5>(a, b);
            let ab_hi = i32x4_shuffle::<2, 6, 3, 7>(a, b);
            let cd_lo = i32x4_shuffle::<0, 4, 1, 5>(c, d);
            let cd_hi = i32x4_shuffle::<2, 6, 3, 7>(c, d);
            let t = [
                i64x2_shuffle::<0, 2>(ab_lo, cd_lo),
                i64x2_shuffle::<1, 3>(ab_lo, cd_lo),
                i64x2_shuffle::<0, 2>(ab_hi, cd_hi),
                i64x2_shuffle::<1, 3>(ab_hi, cd_hi),
            ];
            for (q, t) in t.into_iter().enumerate() {
                v128_store(to.add(q * stride + 4 * half).cast(), t);
            }
        }
    }
    #[cfg(target_arch = "x86_64")]
    // SAFETY: SSE is part of the x86_64 baseline; every pointer is to four
    // readable or writable floats.
    unsafe {
        use core::arch::x86_64::*;
        for half in 0..2 {
            let [a, b, c, d] = [0, 1, 2, 3].map(|i| _mm_loadu_ps(block[4 * half + i]));
            let ab_lo = _mm_unpacklo_ps(a, b);
            let ab_hi = _mm_unpackhi_ps(a, b);
            let cd_lo = _mm_unpacklo_ps(c, d);
            let cd_hi = _mm_unpackhi_ps(c, d);
            let t = [
                _mm_movelh_ps(ab_lo, cd_lo),
                _mm_movehl_ps(cd_lo, ab_lo),
                _mm_movelh_ps(ab_hi, cd_hi),
                _mm_movehl_ps(cd_hi, ab_hi),
            ];
            for (q, t) in t.into_iter().enumerate() {
                _mm_storeu_ps(to.add(q * stride + 4 * half), t);
            }
        }
    }
    #[cfg(not(any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    for q in 0..4 {
        for (i, r) in block.iter().enumerate() {
            // SAFETY: the caller's contract.
            unsafe { to.add(q * stride + i).write(*r.add(q)) };
        }
    }
}

/// `out(i, r) = x_i · w_r` for every weight row `r` of `out` (counted from
/// its first), row `r` being `w[r · ldw..r · ldw + k]` in the lane layout
/// ([`interleave_lanes`]), and every activation row `i` of `x`, in the
/// 16-lane order of the module documentation.
pub type F32Gemm = fn(w: &[f32], ldw: usize, x: &GemmRows, out: PackedOut<'_>);

/// The register tiles of one instruction set.
pub(crate) trait GemmTile {
    /// Activation rows per vector (divides [`GEMM_PANEL`]).
    const WIDTH: usize;
    /// Most vectors of activation rows per tile (at most 3).
    const VECS: usize;
    /// Most activation rows past the last whole vector (`m % WIDTH`, at
    /// most 7) given to the one-row tiles [`GemmTile::Rows`] rather than
    /// computed in a vector padded with zero rows.
    const REST: usize;

    /// The one-row (decode) tiles of the same table, on rows in the lane
    /// layout: the same bits as the GEMM tiles, by the order of the module
    /// documentation.
    type Rows: for<'a> F32Tile<LaneRow<'a>>;

    /// Weight rows per tile against `v` vectors of activation rows (at
    /// most 5): the `4 · R · V` accumulators of a pass, the weight values
    /// and the activation vectors fit the registers.
    fn rows(v: usize) -> usize;

    /// Weight rows `w` (`k` values each, in the lane layout) against the
    /// `V` vectors of activation rows at `x` (see [`GemmRows::rows_ptr`]),
    /// in the order of the module documentation: stores output `(i0 + WIDTH
    /// · v + j, r0 + r)` for every real activation row.
    ///
    /// # Safety
    ///
    /// The CPU must support the instruction set; every pointer of `w` must
    /// be valid for `k` reads and every pointer of `x` for reads at `j ·
    /// GEMM_PANEL + 0..WIDTH`, `j < k`.
    unsafe fn tile<const R: usize, const V: usize>(
        w: [*const f32; R],
        x: [*const f32; V],
        k: usize,
        out: &mut PackedOut<'_>,
        r0: usize,
        i0: usize,
    );
}

/// Bytes of packed activation rows per group of tiles: the group stays in
/// L1 while every weight row of the chunk passes.
const GROUP_BYTES: usize = 64 << 10;

/// Bytes of weight rows per block: a block stays in L1 while every tile of
/// a group passes, so each weight row comes from L2 once per group.
const BLOCK_BYTES: usize = 32 << 10;

/// `n` items in `parts` balanced parts (the first `n % parts` one larger).
#[inline(always)]
fn part(n: usize, parts: usize, index: usize) -> usize {
    n / parts + usize::from(index < n % parts)
}

/// The f32 GEMM on the tiles of `T` (see the module documentation).
///
/// Activation rows are cut into groups that fit L1, each group into tiles
/// of balanced vector counts (13 vectors: 3, 3, 3, 2, 2, never 3, 3, 3, 3,
/// 1), and each tile walks every weight row in tiles of [`GemmTile::rows`].
/// The last `m % WIDTH` rows go to the one-row tiles when there are at most
/// [`GemmTile::REST`] of them.
///
/// # Safety
///
/// The CPU must support the instruction set of `T`; `w` must hold
/// `(rows - 1) · ldw + k` values for the `rows` weight rows of `out`, in
/// the lane layout.
#[inline(always)]
pub(crate) unsafe fn gemm<T: GemmTile>(
    w: &[f32],
    ldw: usize,
    x: &GemmRows,
    mut out: PackedOut<'_>,
) {
    let (m, k) = (x.m(), x.k());
    let rows = out.rows();
    if m == 0 || k == 0 || rows == 0 {
        return;
    }
    assert!(ldw >= k && w.len() >= (rows - 1) * ldw + k, "weight rows");
    // The rows past the last whole vector: in a padded vector, or on the
    // one-row tiles when they are few (a padded vector would compute
    // `WIDTH` rows for them).
    let (vecs, rest) = match m % T::WIDTH {
        rest if rest <= T::REST => (m / T::WIDTH, rest),
        _ => (m.div_ceil(T::WIDTH), 0),
    };
    if vecs > 0 {
        let group_vecs = (GROUP_BYTES / (4 * k * T::WIDTH)).max(T::VECS);
        let groups = vecs.div_ceil(group_vecs);
        // A multiple of every tile's row count.
        let block = (BLOCK_BYTES / (4 * k)).div_ceil(60).max(1) * 60;
        let mut g0 = 0;
        for g in 0..groups {
            let gv = part(vecs, groups, g);
            let tiles = gv.div_ceil(T::VECS);
            for b0 in (0..rows).step_by(block) {
                let b1 = (b0 + block).min(rows);
                let mut v0 = g0;
                for t in 0..tiles {
                    let nv = part(gv, tiles, t);
                    let tile_rows = T::rows(nv);
                    let mut r0 = b0;
                    while r0 < b1 {
                        let nr = (b1 - r0).min(tile_rows);
                        // SAFETY: rows `r0..r0 + nr` hold `k` values from
                        // `(r0 + r) · ldw` (asserted above); the packed
                        // panels hold every vector up to `m` rounded up to
                        // a panel; the caller guarantees the instruction
                        // set.
                        unsafe { dispatch::<T>(w, ldw, x, nr, nv, &mut out, r0, v0 * T::WIDTH) };
                        r0 += nr;
                    }
                    v0 += nv;
                }
            }
            g0 += gv;
        }
    }
    if rest > 0 {
        // SAFETY: as above; the caller guarantees the instruction set.
        unsafe { rest_rows::<T::Rows>(w, ldw, x, m - rest, &mut out) };
    }
}

/// Activation rows `i0..m` (among the last `m % GEMM_PANEL`) against every
/// weight row of `out`, on the one-row tiles `U` (rows in the lane layout
/// on both sides): 2×2 tiles, then 2×1, 1×2 and 1×1 for odd counts.
///
/// # Safety
///
/// The CPU must support the instruction set of `U`; `w` must hold `(rows -
/// 1) · ldw + k` values for the `rows` weight rows of `out`.
#[inline(always)]
pub(crate) unsafe fn rest_rows<U: for<'a> F32Tile<LaneRow<'a>>>(
    w: &[f32],
    ldw: usize,
    x: &GemmRows,
    i0: usize,
    out: &mut PackedOut<'_>,
) {
    let (m, k, rows) = (x.m(), x.k(), out.rows());
    let wr = |r: usize| LaneRow(&w[r * ldw..r * ldw + k]);
    let xr = |i: usize| x.rest_row(i);
    // SAFETY: every row holds `k` values; the caller guarantees the
    // instruction set.
    unsafe {
        let mut r = 0;
        while r + 2 <= rows {
            let mut i = i0;
            while i + 2 <= m {
                let y = U::tile([wr(r), wr(r + 1)], [xr(i), xr(i + 1)]);
                out.set(r, i, y[0][0]);
                out.set(r, i + 1, y[0][1]);
                out.set(r + 1, i, y[1][0]);
                out.set(r + 1, i + 1, y[1][1]);
                i += 2;
            }
            if i < m {
                let y = U::tile([wr(r), wr(r + 1)], [xr(i)]);
                out.set(r, i, y[0][0]);
                out.set(r + 1, i, y[1][0]);
            }
            r += 2;
        }
        if r < rows {
            let mut i = i0;
            while i + 2 <= m {
                let y = U::tile([wr(r)], [xr(i), xr(i + 1)]);
                out.set(r, i, y[0][0]);
                out.set(r, i + 1, y[0][1]);
                i += 2;
            }
            if i < m {
                out.set(r, i, U::tile([wr(r)], [xr(i)])[0][0]);
            }
        }
    }
}

/// One tile of `nr` weight rows from `r0` and `nv` vectors from activation
/// row `i0`, with the matching const generics.
///
/// # Safety
///
/// As [`GemmTile::tile`], for the pointers built here.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn dispatch<T: GemmTile>(
    w: &[f32],
    ldw: usize,
    x: &GemmRows,
    nr: usize,
    nv: usize,
    out: &mut PackedOut<'_>,
    r0: usize,
    i0: usize,
) {
    let k = x.k();
    macro_rules! go {
        ($v:literal; $($r:literal)*) => {{
            let xp: [*const f32; $v] = std::array::from_fn(|v| x.rows_ptr(i0 + v * T::WIDTH));
            match nr {
                $($r => {
                    let wp: [*const f32; $r] =
                        std::array::from_fn(|r| w[(r0 + r) * ldw..].as_ptr());
                    // SAFETY: the caller's contract.
                    unsafe { T::tile::<$r, $v>(wp, xp, k, out, r0, i0) }
                })*
                _ => unreachable!("{nr} weight rows against {} vectors", $v),
            }
        }};
    }
    match nv {
        3 if T::VECS >= 3 => go!(3; 1 2),
        2 => go!(2; 1 2 3),
        _ => go!(1; 1 2 3 4 5),
    }
}

/// The scalar reference: for each weight row (in the lane layout) and panel
/// of eight activation rows, the 16 lane sums of every row (a loop over the
/// rows, which LLVM vectorizes without reordering anything), combined by
/// [`reduce16`], plus the trailing products summed in order.
pub fn f32_gemm(w: &[f32], ldw: usize, x: &GemmRows, mut out: PackedOut<'_>) {
    let (m, k) = (x.m(), x.k());
    if m == 0 || k == 0 {
        return;
    }
    let full = k - k % LANES;
    for r in 0..out.rows() {
        let row = &w[r * ldw..r * ldw + k];
        for (p, panel) in x.data().chunks_exact(k * GEMM_PANEL).enumerate() {
            let steps = panel.as_chunks::<GEMM_PANEL>().0;
            let mut acc = [[0f32; GEMM_PANEL]; LANES];
            for j in 0..full {
                let wv = row[lane_slot(j, k)];
                for (a, &v) in acc[j % LANES].iter_mut().zip(&steps[gemm_slot(j, k)]) {
                    *a += v * wv;
                }
            }
            let mut tail = [0f32; GEMM_PANEL];
            for (&wv, xv) in row[full..].iter().zip(&steps[full..]) {
                for (t, &v) in tail.iter_mut().zip(xv) {
                    *t += v * wv;
                }
            }
            for (i, &t) in tail.iter().enumerate() {
                let lanes: [f32; LANES] = std::array::from_fn(|l| acc[l][i]);
                out.set(r, p * GEMM_PANEL + i, reduce16(&lanes) + t);
            }
        }
    }
}
