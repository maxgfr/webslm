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
//! 16` trailing products are summed in order (unfused) and added last. A
//! tile runs four passes over the values, pass `g` keeping one accumulator
//! per lane `4g..4g + 4`, weight row and vector (`4 · R · V` of them), then
//! combines the 16 lane sums of each output; [`GemmRows`] stores the values
//! of each pass together ([`gemm_slot`]), so a pass reads its activations
//! in order. The products are an explicit
//! multiply then add in deterministic tables (and the scalar reference), a
//! fused multiply-add in fast tables on FMA hardware, as in the decode
//! tiles: so a matmul gives the same bits whatever its number of activation
//! rows (a prefill and the same positions decoded one at a time agree), its
//! tile shapes, thread chunks or padding, and deterministic tables reproduce
//! the scalar reference bit for bit.

use super::packed::PackedOut;
use super::scalar::{LANES, reduce16};

/// Activation rows from which f32 matmuls run on [`F32Gemm`] tiles (the
/// same results as the decode tiles, faster from this many rows).
pub const GEMM_MIN_ROWS: usize = 3;

/// Activation rows per panel of [`GemmRows`].
pub const GEMM_PANEL: usize = 8;

/// Where value `j` of `k` sits in a packed row of [`GemmRows`]: the values
/// of whole 16-value chunks grouped by pass (value `16c + 4g + q` at `(g ·
/// chunks + c) · 4 + q`), so that each pass of a tile reads its values in
/// order, then the `k % 16` trailing values in place.
#[inline(always)]
pub const fn gemm_slot(j: usize, k: usize) -> usize {
    let full = k - k % LANES;
    if j >= full {
        return j;
    }
    let (c, l) = (j / LANES, j % LANES);
    (l / 4 * (full / LANES) + c) * 4 + l % 4
}

/// Activation rows packed for [`F32Gemm`]: panels of [`GEMM_PANEL`] rows,
/// value-major (value `j` of row `8p + i` at `(p · k + gemm_slot(j, k)) ·
/// 8 + i`), the rows past `m` of the last panel zero.
#[derive(Debug, Clone, PartialEq)]
pub struct GemmRows {
    data: Vec<f32>,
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
        let mut data = vec![0f32; panels * k * GEMM_PANEL];
        let row = |i: usize| &x[i * ld..i * ld + k];
        for (p, dst) in data.chunks_exact_mut(k * GEMM_PANEL).enumerate() {
            let first = p * GEMM_PANEL;
            if first + GEMM_PANEL <= m {
                // Whole panel: one output step per value, eight rows read
                // in parallel.
                let src: [&[f32]; GEMM_PANEL] = std::array::from_fn(|i| row(first + i));
                let chunks: [&[[f32; LANES]]; GEMM_PANEL] =
                    std::array::from_fn(|i| src[i].as_chunks::<LANES>().0);
                let full = k - k % LANES;
                let (head, tail) = dst.split_at_mut(full * GEMM_PANEL);
                // The slots of `gemm_slot` in order: pass by pass, chunk by
                // chunk, four values each.
                let mut slots = head.as_chunks_mut::<GEMM_PANEL>().0.iter_mut();
                for g in 0..LANES / 4 {
                    // Chunk `c` of eight rows at once, not of one slice.
                    #[allow(clippy::needless_range_loop)]
                    for c in 0..full / LANES {
                        let values: [&[f32; LANES]; GEMM_PANEL] =
                            std::array::from_fn(|i| &chunks[i][c]);
                        for (q, slot) in (&mut slots).take(4).enumerate() {
                            *slot = std::array::from_fn(|i| values[i][4 * g + q]);
                        }
                    }
                }
                for (j, slot) in (full..k).zip(tail.as_chunks_mut::<GEMM_PANEL>().0) {
                    *slot = std::array::from_fn(|i| src[i][j]);
                }
            } else {
                for i in 0..m - first {
                    for (j, &v) in row(first + i).iter().enumerate() {
                        dst[gemm_slot(j, k) * GEMM_PANEL + i] = v;
                    }
                }
            }
        }
        Self { data, m, k }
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

/// `out(i, r) = x_i · w_r` for every weight row `r` of `out` (counted from
/// its first), row `r` being `w[r · ldw..r · ldw + k]`, and every activation
/// row `i` of `x`, in the 16-lane order of the module documentation.
pub type F32Gemm = fn(w: &[f32], ldw: usize, x: &GemmRows, out: PackedOut<'_>);

/// The register tiles of one instruction set.
pub(crate) trait GemmTile {
    /// Activation rows per vector (divides [`GEMM_PANEL`]).
    const WIDTH: usize;
    /// Most vectors of activation rows per tile (at most 3).
    const VECS: usize;

    /// Weight rows per tile against `v` vectors of activation rows (at
    /// most 5): the `4 · R · V` accumulators of a pass, the weight values
    /// and the activation vectors fit the registers.
    fn rows(v: usize) -> usize;

    /// Weight rows `w` (`k` values each) against the `V` vectors of
    /// activation rows at `x` (see [`GemmRows::rows_ptr`]), in the order of
    /// the module documentation: stores output `(i0 + WIDTH · v + j, r0 +
    /// r)` for every real activation row.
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
///
/// # Safety
///
/// The CPU must support the instruction set of `T`; `w` must hold `(rows -
/// 1) · ldw + k` values for the `rows` weight rows of `out`.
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
    let vecs = m.div_ceil(T::WIDTH);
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
                    // `(r0 + r) · ldw` (asserted above); the packed panels
                    // hold every vector up to `m` rounded up to a panel; the
                    // caller guarantees the instruction set.
                    unsafe { dispatch::<T>(w, ldw, x, nr, nv, &mut out, r0, v0 * T::WIDTH) };
                    r0 += nr;
                }
                v0 += nv;
            }
        }
        g0 += gv;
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

/// The scalar reference: for each weight row and panel of eight
/// activation rows, the 16 lane sums of every row (a loop over the rows,
/// which LLVM vectorizes without reordering anything), combined by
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
            for (j, &wv) in row[..full].iter().enumerate() {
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
