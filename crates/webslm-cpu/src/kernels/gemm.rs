//! f32 matmuls of several activation rows (prefill, encoders, image
//! models): register tiles of outer products.
//!
//! The decode tiles of `super` take dot products, 16 lanes per output, so a
//! tile holds four vectors per output and reloads every activation row for
//! every pair of weight rows. Here the activation rows are packed once per
//! matmul into panels of [`GEMM_PANEL`] rows, value-major ([`GemmRows`]),
//! and a tile of `R` weight rows × `V` vectors of activation rows keeps one
//! accumulator vector per weight row and vector: every step multiplies the
//! vectors of the next value of `V · width` activation rows by that value
//! of each weight row (broadcast), so one load feeds `R` (or `V`)
//! multiply-adds and the multiply-add pipes see 12 to 16 independent
//! chains. Tiles walk groups of activation rows that stay in L1 against
//! every weight row of a thread's chunk.
//!
//! # Numerics
//!
//! Every output is summed in index order from `0.0`, one multiply-add per
//! product: `((0 + x_0 w_0) + x_1 w_1) + …`, an explicit multiply then add
//! in deterministic tables (and the scalar reference), a fused
//! multiply-add in fast tables on FMA hardware. Tile shapes, thread chunks
//! and the padding of the last panel change nothing, so the results are
//! the same for any thread count, and deterministic tables reproduce the
//! scalar reference bit for bit.
//!
//! This order is not the 16-lane order of the decode tiles: an f32 matmul
//! of fewer than [`GEMM_MIN_ROWS`] activation rows uses those (so do the
//! `Q8_0` tiles that dequantize in registers for one or two rows), and one
//! of [`GEMM_MIN_ROWS`] rows or more uses these, whatever the weight format
//! (f32 weights, or rows dequantized to f32).

use super::packed::PackedOut;

/// Activation rows from which f32 matmuls run on [`F32Gemm`] tiles.
pub const GEMM_MIN_ROWS: usize = 3;

/// Activation rows per panel of [`GemmRows`].
pub const GEMM_PANEL: usize = 8;

/// Activation rows packed for [`F32Gemm`]: panels of [`GEMM_PANEL`] rows,
/// value-major (value `j` of row `8p + i` at `(p · k + j) · 8 + i`), the
/// rows past `m` of the last panel zero.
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
                for (j, step) in dst.as_chunks_mut::<GEMM_PANEL>().0.iter_mut().enumerate() {
                    *step = std::array::from_fn(|i| src[i][j]);
                }
            } else {
                for i in 0..m - first {
                    for (j, &v) in row(first + i).iter().enumerate() {
                        dst[j * GEMM_PANEL + i] = v;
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

    /// Pointer to value 0 of the `width` activation rows from row `i` (a
    /// multiple of `width`, which divides [`GEMM_PANEL`]); the next value of
    /// the same rows is [`GEMM_PANEL`] floats further.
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
/// row `i` of `x`, in the order of the module documentation.
pub type F32Gemm = fn(w: &[f32], ldw: usize, x: &GemmRows, out: PackedOut<'_>);

/// The register tiles of one instruction set.
pub(crate) trait GemmTile {
    /// Activation rows per vector (divides [`GEMM_PANEL`]).
    const WIDTH: usize;
    /// Most vectors of activation rows per tile (at most 6).
    const VECS: usize;

    /// Weight rows per tile against `v` vectors of activation rows (at
    /// most 12), so that every tile keeps enough independent accumulators
    /// for the multiply-add pipes whatever the remainder of the rows.
    fn rows(v: usize) -> usize;

    /// Weight rows `w` (`k` values each) against the `V` vectors of
    /// activation rows at `x` (see [`GemmRows::rows_ptr`]): stores output
    /// `(i0 + WIDTH · v + j, r0 + r)` for every real activation row.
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
/// of balanced vector counts (13 vectors: 4, 3, 3, 3, never 4, 4, 4, 1),
/// and each tile walks every weight row in tiles of [`GemmTile::rows`].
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
    let block = (BLOCK_BYTES / (4 * k)).div_ceil(24).max(1) * 24;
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
        6 if T::VECS >= 6 => go!(6; 1 2 3 4),
        5 if T::VECS >= 5 => go!(5; 1 2 3 4),
        4 => go!(4; 1 2 3 4),
        3 => go!(3; 1 2 3 4 5 6),
        2 => go!(2; 1 2 3 4 5 6 7 8),
        _ => go!(1; 1 2 3 4 5 6 7 8 9 10 11 12),
    }
}

/// The scalar reference: each output summed in index order from `0.0`, a
/// multiply then an add per product, eight activation rows at a time (a
/// loop over lanes, which LLVM vectorizes without reordering anything).
pub fn f32_gemm(w: &[f32], ldw: usize, x: &GemmRows, mut out: PackedOut<'_>) {
    let (m, k) = (x.m(), x.k());
    if m == 0 || k == 0 {
        return;
    }
    for r in 0..out.rows() {
        let row = &w[r * ldw..r * ldw + k];
        for (p, panel) in x.data().chunks_exact(k * GEMM_PANEL).enumerate() {
            let mut acc = [0f32; GEMM_PANEL];
            for (&wv, xs) in row.iter().zip(panel.as_chunks::<GEMM_PANEL>().0) {
                for (a, &xv) in acc.iter_mut().zip(xs) {
                    *a += xv * wv;
                }
            }
            for (j, &a) in acc.iter().enumerate() {
                out.set(r, p * GEMM_PANEL + j, a);
            }
        }
    }
}
