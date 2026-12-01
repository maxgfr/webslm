//! Weights repacked at load time into panels of interleaved rows.
//!
//! Matmuls against plain `Q4_0` / `Q8_0` rows spend much of their time
//! outside the integer dot products: unpacking each weight block again for
//! every activation row, and summing the lanes of every block's dot product
//! horizontally. Packed weights interleave a few rows block by block, so
//! that one vector holds the same few values of several rows: an integer
//! dot product instruction then leaves each row's block sum in its own lane
//! (no horizontal sum), and a matmul tile unpacks a weight block once for
//! several activation rows. These are the layouts of ggml's repacked CPU
//! formats (`block_q4_0x4`, `block_q4_0x8`, `block_q8_0x4`; ggml-cpu
//! `repack.cpp`, MIT):
//!
//! - [`Packing::Rows4`] (aarch64 `dotprod` and `i8mm`): four rows, 8-byte
//!   groups, the shape `smmla` multiplies (two rows of 8 bytes) and that
//!   `sdot` reduces to one lane per row with one pairwise add. `Q4_0`
//!   bytes are stored XOR `0x88`, so `v << 4` and `v & 0xf0` are the signed
//!   values times 16 (exact; kernels shift the integer sums back).
//! - [`Packing::Rows8`] (x86_64): eight rows, 4-byte groups, one row per
//!   32-bit lane of a 256-bit vector, the shape that `vpdpbusd` (or
//!   `vpmaddubsw` then `vpmaddwd`) reduces to one lane per row. `Q4_0` nibbles stay unsigned
//!   (the kernels subtract `8 · Σ x`) and `Q8_0` bytes are stored XOR
//!   `0x80` (`w + 128`, unsigned; the kernels subtract `128 · Σ v`).
//!
//! The results are the reference ones bit for bit (see `super`): every
//! output is `Σ_b (d_w · d_x) · f32(isum)` in block order, the integer sums
//! being exact in any order. A packed weight row past the last real row
//! (padding of the last panel) holds zero blocks and its outputs are never
//! stored.
//!
//! The scalar panels here are the reference for packed weights and the
//! fallback of kernel tables that do not pack (a weight packed for one
//! table can still meet another).

// Layouts adapted from ggml (ggml/src/ggml-cpu/repack.cpp), licensed under
// MIT. See THIRD_PARTY.md.

use std::marker::PhantomData;

use webslm_core::quant::{BlockQ4_0, BlockQ8_0, QK};
use webslm_core::{HostWeight, WeightData, WeightFormat};

use super::act::{BlockQ8x, BlockQ14x, f16_to_f32};
use super::scalar::{isum_q4_0, isum_q8_0};

/// How a kernel table wants block-quantized weights laid out.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Packing {
    /// Four rows interleaved in 8-byte groups ([`BlockQ4_0x4`],
    /// [`BlockQ8_0x4`]).
    Rows4,
    /// Eight rows interleaved in 4-byte groups ([`BlockQ4_0x8`],
    /// [`BlockQ8_0x8`]).
    Rows8,
}

impl Packing {
    /// Rows per panel.
    pub const fn rows(self) -> usize {
        match self {
            Self::Rows4 => 4,
            Self::Rows8 => 8,
        }
    }
}

/// Block `b` of four `Q4_0` rows: `qs[(4h + r) · 8 + i] = row_r.qs[8h + i]
/// ^ 0x88` for `h ∈ {0, 1}`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C)]
pub struct BlockQ4_0x4 {
    /// Scales (f16 bits), one per row.
    pub d: [u16; 4],
    /// Interleaved nibbles.
    pub qs: [u8; 64],
}

/// Block `b` of four `Q8_0` rows: `qs[(4j + r) · 8 + i] = row_r.qs[8j + i]`
/// for `j ∈ 0..4`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C)]
pub struct BlockQ8_0x4 {
    /// Scales (f16 bits), one per row.
    pub d: [u16; 4],
    /// Interleaved values.
    pub qs: [i8; 128],
}

/// Block `b` of eight `Q4_0` rows: `qs[(8c + r) · 4 + i] = row_r.qs[4c +
/// i]` for `c ∈ 0..4`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C)]
pub struct BlockQ4_0x8 {
    /// Scales (f16 bits), one per row.
    pub d: [u16; 8],
    /// Interleaved nibbles.
    pub qs: [u8; 128],
}

/// Block `b` of eight `Q8_0` rows: `qs[(8g + r) · 4 + i] = (row_r.qs[4g +
/// i] as u8) ^ 0x80` for `g ∈ 0..8`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C)]
pub struct BlockQ8_0x8 {
    /// Scales (f16 bits), one per row.
    pub d: [u16; 8],
    /// Interleaved values plus 128.
    pub qs: [u8; 256],
}

/// A block of `ROWS` interleaved rows of plain blocks `Host`.
pub(crate) trait Interleaved: Copy + Send + Sync {
    /// The plain block.
    type Host: Copy;
    /// Rows per panel.
    const ROWS: usize;
    /// Interleaves block `b` of `ROWS` rows (`None`: padding row).
    fn pack(rows: &[Option<&Self::Host>]) -> Self;
    /// Block `b` of row `r`, as it was before packing.
    fn unpack(&self, r: usize) -> Self::Host;
}

const ZERO_Q4_0: BlockQ4_0 = BlockQ4_0 {
    d: 0,
    qs: [0x88; QK / 2],
};
const ZERO_Q8_0: BlockQ8_0 = BlockQ8_0 { d: 0, qs: [0; QK] };

impl Interleaved for BlockQ4_0x4 {
    type Host = BlockQ4_0;
    const ROWS: usize = 4;

    fn pack(rows: &[Option<&BlockQ4_0>]) -> Self {
        let mut out = Self {
            d: [0; 4],
            qs: [0; 64],
        };
        for (r, row) in rows.iter().enumerate() {
            let b = row.unwrap_or(&ZERO_Q4_0);
            out.d[r] = b.d;
            for h in 0..2 {
                for i in 0..8 {
                    out.qs[(4 * h + r) * 8 + i] = b.qs[8 * h + i] ^ 0x88;
                }
            }
        }
        out
    }

    fn unpack(&self, r: usize) -> BlockQ4_0 {
        let mut b = BlockQ4_0 {
            d: self.d[r],
            qs: [0; QK / 2],
        };
        for h in 0..2 {
            for i in 0..8 {
                b.qs[8 * h + i] = self.qs[(4 * h + r) * 8 + i] ^ 0x88;
            }
        }
        b
    }
}

impl Interleaved for BlockQ8_0x4 {
    type Host = BlockQ8_0;
    const ROWS: usize = 4;

    fn pack(rows: &[Option<&BlockQ8_0>]) -> Self {
        let mut out = Self {
            d: [0; 4],
            qs: [0; 128],
        };
        for (r, row) in rows.iter().enumerate() {
            let b = row.unwrap_or(&ZERO_Q8_0);
            out.d[r] = b.d;
            for j in 0..4 {
                out.qs[(4 * j + r) * 8..][..8].copy_from_slice(&b.qs[8 * j..8 * j + 8]);
            }
        }
        out
    }

    fn unpack(&self, r: usize) -> BlockQ8_0 {
        let mut b = BlockQ8_0 {
            d: self.d[r],
            qs: [0; QK],
        };
        for j in 0..4 {
            b.qs[8 * j..8 * j + 8].copy_from_slice(&self.qs[(4 * j + r) * 8..][..8]);
        }
        b
    }
}

impl Interleaved for BlockQ4_0x8 {
    type Host = BlockQ4_0;
    const ROWS: usize = 8;

    fn pack(rows: &[Option<&BlockQ4_0>]) -> Self {
        let mut out = Self {
            d: [0; 8],
            qs: [0; 128],
        };
        for (r, row) in rows.iter().enumerate() {
            let b = row.unwrap_or(&ZERO_Q4_0);
            out.d[r] = b.d;
            for c in 0..4 {
                out.qs[(8 * c + r) * 4..][..4].copy_from_slice(&b.qs[4 * c..4 * c + 4]);
            }
        }
        out
    }

    fn unpack(&self, r: usize) -> BlockQ4_0 {
        let mut b = BlockQ4_0 {
            d: self.d[r],
            qs: [0; QK / 2],
        };
        for c in 0..4 {
            b.qs[4 * c..4 * c + 4].copy_from_slice(&self.qs[(8 * c + r) * 4..][..4]);
        }
        b
    }
}

impl Interleaved for BlockQ8_0x8 {
    type Host = BlockQ8_0;
    const ROWS: usize = 8;

    fn pack(rows: &[Option<&BlockQ8_0>]) -> Self {
        let mut out = Self {
            d: [0; 8],
            qs: [0; 256],
        };
        for (r, row) in rows.iter().enumerate() {
            let b = row.unwrap_or(&ZERO_Q8_0);
            out.d[r] = b.d;
            for g in 0..8 {
                for i in 0..4 {
                    out.qs[(8 * g + r) * 4 + i] = (b.qs[4 * g + i] as u8) ^ 0x80;
                }
            }
        }
        out
    }

    fn unpack(&self, r: usize) -> BlockQ8_0 {
        let mut b = BlockQ8_0 {
            d: self.d[r],
            qs: [0; QK],
        };
        for g in 0..8 {
            for i in 0..4 {
                b.qs[4 * g + i] = (self.qs[(8 * g + r) * 4 + i] ^ 0x80) as i8;
            }
        }
        b
    }
}

/// Packs `rows` rows of `nb` blocks into panels: panel `p` holds blocks
/// `p · nb .. (p + 1) · nb`.
fn pack_rows<P: Interleaved>(blocks: &[P::Host], rows: usize, nb: usize) -> Vec<P> {
    let panels = rows.div_ceil(P::ROWS);
    let mut out = Vec::with_capacity(panels * nb);
    let mut group: Vec<Option<&P::Host>> = vec![None; P::ROWS];
    for p in 0..panels {
        for b in 0..nb {
            for (r, slot) in group.iter_mut().enumerate() {
                let row = p * P::ROWS + r;
                *slot = (row < rows).then(|| &blocks[row * nb + b]);
            }
            out.push(P::pack(&group));
        }
    }
    out
}

/// The blocks of a packed weight.
#[derive(Debug, Clone, PartialEq)]
pub enum PackedData {
    /// `Q4_0`, [`Packing::Rows4`].
    Q4_0x4(Vec<BlockQ4_0x4>),
    /// `Q8_0`, [`Packing::Rows4`].
    Q8_0x4(Vec<BlockQ8_0x4>),
    /// `Q4_0`, [`Packing::Rows8`].
    Q4_0x8(Vec<BlockQ4_0x8>),
    /// `Q8_0`, [`Packing::Rows8`].
    Q8_0x8(Vec<BlockQ8_0x8>),
}

/// A block-quantized weight repacked into panels of interleaved rows.
#[derive(Debug, Clone, PartialEq)]
pub struct PackedWeight {
    /// Output dimension (real rows; the last panel may hold padding).
    pub rows: usize,
    /// Input dimension.
    pub cols: usize,
    /// The panels.
    pub data: PackedData,
}

impl PackedWeight {
    /// Packs `w` for `packing`, or returns `None` when its format has no
    /// packed layout (only `Q4_0` and `Q8_0` do).
    pub fn pack(w: &HostWeight, packing: Packing) -> Option<Self> {
        let nb = w.cols / QK;
        if nb == 0 || w.rows == 0 {
            return None;
        }
        let data = match (&w.data, packing) {
            (WeightData::Q4_0(b), Packing::Rows4) => PackedData::Q4_0x4(pack_rows(b, w.rows, nb)),
            (WeightData::Q8_0(b), Packing::Rows4) => PackedData::Q8_0x4(pack_rows(b, w.rows, nb)),
            (WeightData::Q4_0(b), Packing::Rows8) => PackedData::Q4_0x8(pack_rows(b, w.rows, nb)),
            (WeightData::Q8_0(b), Packing::Rows8) => PackedData::Q8_0x8(pack_rows(b, w.rows, nb)),
            _ => return None,
        };
        Some(Self {
            rows: w.rows,
            cols: w.cols,
            data,
        })
    }

    /// The storage format.
    pub fn format(&self) -> WeightFormat {
        match self.data {
            PackedData::Q4_0x4(_) | PackedData::Q4_0x8(_) => WeightFormat::Q4_0,
            PackedData::Q8_0x4(_) | PackedData::Q8_0x8(_) => WeightFormat::Q8_0,
        }
    }

    /// The layout.
    pub fn packing(&self) -> Packing {
        match self.data {
            PackedData::Q4_0x4(_) | PackedData::Q8_0x4(_) => Packing::Rows4,
            PackedData::Q4_0x8(_) | PackedData::Q8_0x8(_) => Packing::Rows8,
        }
    }

    /// Bytes of the packed blocks.
    pub fn size_in_bytes(&self) -> usize {
        match &self.data {
            PackedData::Q4_0x4(b) => std::mem::size_of_val(b.as_slice()),
            PackedData::Q8_0x4(b) => std::mem::size_of_val(b.as_slice()),
            PackedData::Q4_0x8(b) => std::mem::size_of_val(b.as_slice()),
            PackedData::Q8_0x8(b) => std::mem::size_of_val(b.as_slice()),
        }
    }

    /// Writes row `row` as f32 into `out` (the values
    /// [`HostWeight::dequantize_row`] gave before packing).
    ///
    /// # Panics
    ///
    /// If the row is out of range or `out.len() != cols`.
    pub fn dequantize_row(&self, row: usize, out: &mut [f32]) {
        assert!(row < self.rows, "row {row} out of range");
        assert_eq!(out.len(), self.cols, "output row has the wrong length");
        fn unpack<P: Interleaved>(
            blocks: &[P],
            nb: usize,
            row: usize,
            out: &mut [f32],
            dequantize: impl Fn(&P::Host, &mut [f32; QK]),
        ) {
            let panel = &blocks[(row / P::ROWS) * nb..][..nb];
            for (b, dst) in panel.iter().zip(out.as_chunks_mut::<QK>().0) {
                dequantize(&b.unpack(row % P::ROWS), dst);
            }
        }
        let nb = self.cols / QK;
        match &self.data {
            PackedData::Q4_0x4(b) => unpack(b, nb, row, out, BlockQ4_0::dequantize),
            PackedData::Q8_0x4(b) => unpack(b, nb, row, out, BlockQ8_0::dequantize),
            PackedData::Q4_0x8(b) => unpack(b, nb, row, out, BlockQ4_0::dequantize),
            PackedData::Q8_0x8(b) => unpack(b, nb, row, out, BlockQ8_0::dequantize),
        }
    }

    /// The weight back in its plain layout.
    pub fn unpack(&self) -> HostWeight {
        fn rows<P: Interleaved>(blocks: &[P], rows: usize, nb: usize) -> Vec<P::Host> {
            let mut out = Vec::with_capacity(rows * nb);
            for row in 0..rows {
                let panel = &blocks[(row / P::ROWS) * nb..][..nb];
                out.extend(panel.iter().map(|b| b.unpack(row % P::ROWS)));
            }
            out
        }
        let nb = self.cols / QK;
        let data = match &self.data {
            PackedData::Q4_0x4(b) => WeightData::Q4_0(rows(b, self.rows, nb)),
            PackedData::Q8_0x4(b) => WeightData::Q8_0(rows(b, self.rows, nb)),
            PackedData::Q4_0x8(b) => WeightData::Q4_0(rows(b, self.rows, nb)),
            PackedData::Q8_0x8(b) => WeightData::Q8_0(rows(b, self.rows, nb)),
        };
        HostWeight {
            rows: self.rows,
            cols: self.cols,
            data,
        }
    }
}

// ---- Activations ----------------------------------------------------------

/// Two 8-bit activation rows of one block, interleaved for [`Packing::Rows4`]
/// kernels: chunk `c` (16 bytes) holds values `8c..8c + 8` of row `a`, then
/// of row `b`; `d` holds `[d_a, d_b, d_a, d_b]`. A single row is paired with
/// itself.
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C, align(16))]
pub struct Pair8 {
    /// Interleaved values.
    pub qs: [i8; 64],
    /// Scales.
    pub d: [f32; 4],
}

/// Two 14-bit activation rows of one block, interleaved like [`Pair8`],
/// both signed digits (see [`BlockQ14x`]).
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C, align(16))]
pub struct Pair14 {
    /// Interleaved high digits.
    pub hi: [i8; 64],
    /// Interleaved low digits.
    pub lo: [i8; 64],
    /// Scales.
    pub d: [f32; 4],
}

/// The signed digits of a [`BlockQ14x`] and the sum of its values, for
/// [`Packing::Rows8`] kernels.
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C, align(16))]
pub struct BlockQ14s {
    /// High digits.
    pub hi: [i8; QK],
    /// Low digits.
    pub lo: [i8; QK],
    /// Scale.
    pub d: f32,
    /// `Σ v`.
    pub sum: i32,
}

/// Interleaves two rows of 32 bytes.
fn interleave(a: &[i8; QK], b: &[i8; QK]) -> [i8; 64] {
    let mut out = [0i8; 64];
    for c in 0..4 {
        out[16 * c..16 * c + 8].copy_from_slice(&a[8 * c..8 * c + 8]);
        out[16 * c + 8..16 * c + 16].copy_from_slice(&b[8 * c..8 * c + 8]);
    }
    out
}

/// Activation rows (`m` rows of `nb` blocks) in pairs, the last row paired
/// with itself when `m` is odd: `m.div_ceil(2) · nb` pairs.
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

/// 8-bit activations as [`Pair8`]s.
pub fn pairs8(x: &[BlockQ8x], nb: usize) -> Vec<Pair8> {
    pairs(x, nb, |a, b| Pair8 {
        qs: interleave(&a.qs, &b.qs),
        d: [a.d, b.d, a.d, b.d],
    })
}

/// 14-bit activations as [`Pair14`]s.
pub fn pairs14(x: &[BlockQ14x], nb: usize) -> Vec<Pair14> {
    pairs(x, nb, |a, b| Pair14 {
        hi: interleave(&a.hi, &b.hi),
        lo: interleave(&a.lo, &b.lo),
        d: [a.d, b.d, a.d, b.d],
    })
}

/// 14-bit activations as [`BlockQ14s`].
pub fn q14s(x: &[BlockQ14x]) -> Vec<BlockQ14s> {
    x.iter()
        .map(|b| BlockQ14s {
            hi: b.hi,
            lo: b.lo,
            d: b.d,
            sum: b.v.iter().map(|&v| i32::from(v)).sum(),
        })
        .collect()
}

// ---- Output ---------------------------------------------------------------

/// Where a packed panel writes its outputs: weight rows `row0..row0 +
/// rows` of a row-major `[m, n]` result. Chunks of panels run on different
/// threads and own disjoint ranges of weight rows (columns of the result).
pub struct PackedOut<'a> {
    ptr: *mut f32,
    n: usize,
    row0: usize,
    rows: usize,
    m: usize,
    _out: PhantomData<&'a mut [f32]>,
}

impl PackedOut<'_> {
    /// # Safety
    ///
    /// `ptr` must point to `m · n` writable values that stay valid for the
    /// lifetime of the result, and no other thread may access weight rows
    /// `row0..row0 + rows` of them meanwhile.
    pub(crate) unsafe fn new(ptr: *mut f32, n: usize, m: usize, row0: usize, rows: usize) -> Self {
        debug_assert!(row0 + rows <= n);
        Self {
            ptr,
            n,
            row0,
            rows,
            m,
            _out: PhantomData,
        }
    }

    /// Activation rows.
    #[inline(always)]
    pub fn m(&self) -> usize {
        self.m
    }

    /// Stores output `(activation row i, weight row r)`, `r` counted from
    /// the first row of the panels; padding rows (`r` past the real rows)
    /// and activation rows past `m` are dropped.
    #[inline(always)]
    pub fn set(&mut self, r: usize, i: usize, v: f32) {
        if r < self.rows && i < self.m {
            // SAFETY: in bounds (checked above, `new`'s contract), and this
            // chunk owns weight row `row0 + r`.
            unsafe { *self.ptr.add(i * self.n + self.row0 + r) = v };
        }
    }

    /// Stores `R` consecutive weight rows of activation row `i` from `v`.
    #[inline(always)]
    pub fn set_rows<const R: usize>(&mut self, r0: usize, i: usize, v: &[f32; R]) {
        if r0 + R <= self.rows && i < self.m {
            // SAFETY: as in `set`, for the whole range.
            unsafe {
                let dst = self.ptr.add(i * self.n + self.row0 + r0);
                std::ptr::copy_nonoverlapping(v.as_ptr(), dst, R);
            }
        } else {
            for (j, &x) in v.iter().enumerate() {
                self.set(r0 + j, i, x);
            }
        }
    }
}

/// A matmul panel against packed weights: every panel of `w` (`nb` blocks
/// each) against every activation row of `x` (in the layout of the packed
/// format: [`Pair8`], [`Pair14`], [`BlockQ8x`] or [`BlockQ14s`]).
pub type PackedPanel<W, A> = fn(w: &[W], x: &[A], nb: usize, out: PackedOut<'_>);

// ---- Scalar reference -----------------------------------------------------

/// `Σ_b (d_w · d_x) · f32(isum)` in block order, from `0.0`.
#[inline(always)]
fn reference_dot(terms: impl Iterator<Item = (u16, f32, i32)>) -> f32 {
    let mut acc = 0f32;
    for (dw, dx, isum) in terms {
        acc += (f16_to_f32(dw) * dx) * isum as f32;
    }
    acc
}

/// Row `j` (0 or 1) of a pair of interleaved rows.
fn pair_row(qs: &[i8; 64], j: usize) -> [i8; QK] {
    let mut out = [0i8; QK];
    for c in 0..4 {
        out[8 * c..8 * c + 8].copy_from_slice(&qs[16 * c + 8 * j..][..8]);
    }
    out
}

/// The reference panel over any packed layout: `act(i, b)` gives the scale
/// and the integer dot product with plain block `w` of activation row `i`,
/// block `b`.
fn reference_panel<P: Interleaved>(
    w: &[P],
    nb: usize,
    mut out: PackedOut<'_>,
    isum: impl Fn(&P::Host, usize, usize) -> (u16, f32, i32),
) {
    let m = out.m();
    for (p, panel) in w.chunks_exact(nb).enumerate() {
        for r in 0..P::ROWS {
            for i in 0..m {
                let y = reference_dot(
                    panel
                        .iter()
                        .enumerate()
                        .map(|(b, blk)| isum(&blk.unpack(r), i, b)),
                );
                out.set(p * P::ROWS + r, i, y);
            }
        }
    }
}

/// Reference `Q4_0x4` panel.
pub fn q4_0x4_panel(w: &[BlockQ4_0x4], x: &[Pair8], nb: usize, out: PackedOut<'_>) {
    reference_panel(w, nb, out, |wb, i, b| {
        let pair = &x[(i / 2) * nb + b];
        let xb = BlockQ8x {
            d: pair.d[i % 2],
            sum: 0,
            qs: pair_row(&pair.qs, i % 2),
        };
        (wb.d, xb.d, isum_q4_0(wb, &xb))
    });
}

/// Reference `Q8_0x4` panel.
pub fn q8_0x4_panel(w: &[BlockQ8_0x4], x: &[Pair14], nb: usize, out: PackedOut<'_>) {
    reference_panel(w, nb, out, |wb, i, b| {
        let pair = &x[(i / 2) * nb + b];
        let (hi, lo) = (pair_row(&pair.hi, i % 2), pair_row(&pair.lo, i % 2));
        let mut xb = BlockQ14x::ZERO;
        for j in 0..QK {
            xb.v[j] = 128 * i16::from(hi[j]) + i16::from(lo[j]);
        }
        (wb.d, pair.d[i % 2], isum_q8_0(wb, &xb))
    });
}

/// Reference `Q4_0x8` panel.
pub fn q4_0x8_panel(w: &[BlockQ4_0x8], x: &[BlockQ8x], nb: usize, out: PackedOut<'_>) {
    reference_panel(w, nb, out, |wb, i, b| {
        let xb = &x[i * nb + b];
        (wb.d, xb.d, isum_q4_0(wb, xb))
    });
}

/// Reference `Q8_0x8` panel.
pub fn q8_0x8_panel(w: &[BlockQ8_0x8], x: &[BlockQ14s], nb: usize, out: PackedOut<'_>) {
    reference_panel(w, nb, out, |wb, i, b| {
        let a = &x[i * nb + b];
        let mut xb = BlockQ14x::ZERO;
        for j in 0..QK {
            xb.v[j] = 128 * i16::from(a.hi[j]) + i16::from(a.lo[j]);
        }
        (wb.d, a.d, isum_q8_0(wb, &xb))
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use webslm_ops::conformance::random;

    #[test]
    fn packing_round_trips() {
        for format in [WeightFormat::Q4_0, WeightFormat::Q8_0] {
            for rows in [1, 3, 4, 5, 8, 9, 17] {
                for packing in [Packing::Rows4, Packing::Rows8] {
                    let cols = 96;
                    let host = HostWeight::from_f32(
                        rows,
                        cols,
                        &random(rows * cols, rows as u64, 1.0),
                        format,
                    )
                    .unwrap();
                    let packed = PackedWeight::pack(&host, packing).unwrap();
                    assert_eq!(packed.format(), format);
                    assert_eq!(packed.packing(), packing);
                    assert_eq!(packed.unpack(), host, "{format} {packing:?} rows={rows}");
                    let mut a = vec![0f32; cols];
                    let mut b = vec![0f32; cols];
                    for r in 0..rows {
                        packed.dequantize_row(r, &mut a);
                        host.dequantize_row(r, &mut b);
                        assert_eq!(a, b);
                    }
                }
            }
        }
        let f32_weight = HostWeight::from_f32(2, 32, &[0.5; 64], WeightFormat::F32).unwrap();
        assert!(PackedWeight::pack(&f32_weight, Packing::Rows4).is_none());
    }
}
