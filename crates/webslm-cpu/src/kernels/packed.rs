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
//! `Q4_0_16` (two 16-value blocks per 32 values) uses the `Q4_0` layouts
//! with both blocks' nibbles in the order of one 32-value block (low
//! nibbles: values `0..16`, high nibbles: `16..32`) and one scale per
//! half, so the kernels keep the two halves' integer sums apart.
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

use webslm_core::quant::{BlockQ4_0, BlockQ4_0x16, BlockQ8_0, QK, QK16};
use webslm_core::{HostWeight, WeightData, WeightFormat};

use super::act::{BlockQ8x, BlockQ8x16, BlockQ14x, f16_to_f32};
use super::scalar::{isum_q4_0, isum_q4_0_16, isum_q8_0};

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

/// Block `b` (32 values) of four `Q4_0_16` rows, laid out like
/// [`BlockQ4_0x4`]: `d[r]` scales values `0..16` of row `r`, `d[4 + r]`
/// values `16..32`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C)]
pub struct BlockQ4_0_16x4 {
    /// Scales (f16 bits), first halves then second halves.
    pub d: [u16; 8],
    /// Interleaved nibbles.
    pub qs: [u8; 64],
}

/// Block `b` (32 values) of eight `Q4_0_16` rows, laid out like
/// [`BlockQ4_0x8`]: `d[r]` scales values `0..16` of row `r`, `d[8 + r]`
/// values `16..32`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C)]
pub struct BlockQ4_0_16x8 {
    /// Scales (f16 bits), first halves then second halves.
    pub d: [u16; 16],
    /// Interleaved nibbles.
    pub qs: [u8; 128],
}

/// The two `Q4_0_16` blocks covering 32 values as one `Q4_0` nibble layout
/// (byte `i`: value `i` low, value `i + 16` high; scale left at zero) and
/// their scales.
fn join16(pair: &[BlockQ4_0x16; 2]) -> (BlockQ4_0, [u16; 2]) {
    // Value `j` of a 16-value block: byte `j % 8`, high nibble for `j >= 8`.
    let value = |b: &BlockQ4_0x16, j: usize| (b.qs[j % 8] >> (4 * (j / 8))) & 0x0f;
    let mut out = BlockQ4_0 {
        d: 0,
        qs: [0; QK / 2],
    };
    for (i, q) in out.qs.iter_mut().enumerate() {
        *q = value(&pair[0], i) | (value(&pair[1], i) << 4);
    }
    (out, [pair[0].d, pair[1].d])
}

/// The inverse of [`join16`].
fn split16(b: &BlockQ4_0, d: [u16; 2]) -> [BlockQ4_0x16; 2] {
    let value = |v: usize| (b.qs[v % 16] >> (4 * (v / 16))) & 0x0f;
    [0, 1].map(|h| BlockQ4_0x16 {
        d: d[h],
        qs: std::array::from_fn(|j| value(16 * h + j) | (value(16 * h + j + 8) << 4)),
    })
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

impl Interleaved for BlockQ4_0_16x4 {
    type Host = [BlockQ4_0x16; 2];
    const ROWS: usize = 4;

    fn pack(rows: &[Option<&[BlockQ4_0x16; 2]>]) -> Self {
        let joined: Vec<Option<(BlockQ4_0, [u16; 2])>> =
            rows.iter().map(|r| r.map(join16)).collect();
        let plain: Vec<Option<&BlockQ4_0>> =
            joined.iter().map(|j| j.as_ref().map(|(b, _)| b)).collect();
        let packed = BlockQ4_0x4::pack(&plain);
        let mut d = [0u16; 8];
        for (r, j) in joined.iter().enumerate() {
            if let Some((_, scales)) = j {
                (d[r], d[4 + r]) = (scales[0], scales[1]);
            }
        }
        Self { d, qs: packed.qs }
    }

    fn unpack(&self, r: usize) -> [BlockQ4_0x16; 2] {
        let plain = BlockQ4_0x4 {
            d: [0; 4],
            qs: self.qs,
        }
        .unpack(r);
        split16(&plain, [self.d[r], self.d[4 + r]])
    }
}

impl Interleaved for BlockQ4_0_16x8 {
    type Host = [BlockQ4_0x16; 2];
    const ROWS: usize = 8;

    fn pack(rows: &[Option<&[BlockQ4_0x16; 2]>]) -> Self {
        let joined: Vec<Option<(BlockQ4_0, [u16; 2])>> =
            rows.iter().map(|r| r.map(join16)).collect();
        let plain: Vec<Option<&BlockQ4_0>> =
            joined.iter().map(|j| j.as_ref().map(|(b, _)| b)).collect();
        let packed = BlockQ4_0x8::pack(&plain);
        let mut d = [0u16; 16];
        for (r, j) in joined.iter().enumerate() {
            if let Some((_, scales)) = j {
                (d[r], d[8 + r]) = (scales[0], scales[1]);
            }
        }
        Self { d, qs: packed.qs }
    }

    fn unpack(&self, r: usize) -> [BlockQ4_0x16; 2] {
        let plain = BlockQ4_0x8 {
            d: [0; 8],
            qs: self.qs,
        }
        .unpack(r);
        split16(&plain, [self.d[r], self.d[8 + r]])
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

/// `v` as a vector of `H` over the same buffer, or `v` back when its
/// length and capacity are not whole numbers of `H` or the alignments
/// differ.
fn cast_vec<E, H>(v: Vec<E>) -> Result<Vec<H>, Vec<E>> {
    let (se, sh) = (size_of::<E>(), size_of::<H>());
    if se == 0
        || sh == 0
        || align_of::<E>() != align_of::<H>()
        || !(v.len() * se).is_multiple_of(sh)
        || !(v.capacity() * se).is_multiple_of(sh)
    {
        return Err(v);
    }
    let mut v = std::mem::ManuallyDrop::new(v);
    let (ptr, len, cap) = (v.as_mut_ptr(), v.len(), v.capacity());
    // SAFETY: the allocation of `cap · se` bytes, aligned for `E`, is the
    // same allocation (same size and alignment) for `cap · se / sh` values
    // of `H`; its first `len · se` bytes are initialized, and every caller
    // only casts between plain blocks of bytes and integers (`Copy`, any
    // bit pattern valid).
    Ok(unsafe { Vec::from_raw_parts(ptr.cast::<H>(), len * se / sh, cap * se / sh) })
}

/// Packs `rows` rows of `nb` blocks in their own buffer: a panel of `ROWS`
/// rows takes exactly the bytes of the plain blocks it holds, so each
/// panel's blocks are copied out (one panel at a time) and written back
/// packed. Gives the blocks back unchanged when the last panel would need
/// padding or the buffer does not hold whole packed blocks.
fn pack_in_place<P: Interleaved>(
    blocks: Vec<P::Host>,
    rows: usize,
    nb: usize,
) -> Result<Vec<P>, Vec<P::Host>> {
    if size_of::<P>() != P::ROWS * size_of::<P::Host>()
        || !rows.is_multiple_of(P::ROWS)
        || blocks.len() != rows * nb
    {
        return Err(blocks);
    }
    let mut packed: Vec<P> = cast_vec(blocks)?;
    let base = packed.as_mut_ptr();
    let mut panel: Vec<P::Host> = Vec::with_capacity(P::ROWS * nb);
    for p in 0..rows / P::ROWS {
        // SAFETY: panel `p`'s `nb` packed blocks are the bytes of the
        // `ROWS · nb` plain blocks of its rows (the sizes match, checked
        // above), all initialized; they are copied out before any is
        // overwritten, and nothing else refers to the buffer meanwhile.
        unsafe {
            let dst = base.add(p * nb);
            let src = std::slice::from_raw_parts(dst.cast::<P::Host>(), P::ROWS * nb);
            panel.clear();
            panel.extend_from_slice(src);
            for b in 0..nb {
                let group: Vec<Option<&P::Host>> =
                    (0..P::ROWS).map(|r| Some(&panel[r * nb + b])).collect();
                dst.add(b).write(P::pack(&group));
            }
        }
    }
    Ok(packed)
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
    /// `Q4_0_16`, [`Packing::Rows4`].
    Q4_0_16x4(Vec<BlockQ4_0_16x4>),
    /// `Q4_0_16`, [`Packing::Rows8`].
    Q4_0_16x8(Vec<BlockQ4_0_16x8>),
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
    /// packed layout (only `Q4_0`, `Q4_0_16` and `Q8_0` do).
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
            (WeightData::Q4_0_16(b), Packing::Rows4) => {
                PackedData::Q4_0_16x4(pack_rows(b.as_chunks::<2>().0, w.rows, nb))
            }
            (WeightData::Q4_0_16(b), Packing::Rows8) => {
                PackedData::Q4_0_16x8(pack_rows(b.as_chunks::<2>().0, w.rows, nb))
            }
            _ => return None,
        };
        Some(Self {
            rows: w.rows,
            cols: w.cols,
            data,
        })
    }

    /// [`PackedWeight::pack`] that consumes the weight: in its own buffer
    /// when every panel is whole (each panel takes the bytes of the plain
    /// rows it holds, so the weight is never held twice), otherwise into a
    /// new buffer, the plain one freed right after. Gives the weight back
    /// when its format has no packed layout.
    pub fn pack_owned(w: HostWeight, packing: Packing) -> Result<Self, HostWeight> {
        let nb = w.cols / QK;
        let (rows, cols) = (w.rows, w.cols);
        if nb == 0 || rows == 0 {
            return Err(w);
        }
        let done = |data| Ok(Self { rows, cols, data });
        let host = |data| HostWeight { rows, cols, data };
        let data = match (w.data, packing) {
            (WeightData::Q4_0(b), Packing::Rows4) => match pack_in_place(b, rows, nb) {
                Ok(p) => return done(PackedData::Q4_0x4(p)),
                Err(b) => WeightData::Q4_0(b),
            },
            (WeightData::Q8_0(b), Packing::Rows4) => match pack_in_place(b, rows, nb) {
                Ok(p) => return done(PackedData::Q8_0x4(p)),
                Err(b) => WeightData::Q8_0(b),
            },
            (WeightData::Q4_0(b), Packing::Rows8) => match pack_in_place(b, rows, nb) {
                Ok(p) => return done(PackedData::Q4_0x8(p)),
                Err(b) => WeightData::Q4_0(b),
            },
            (WeightData::Q8_0(b), Packing::Rows8) => match pack_in_place(b, rows, nb) {
                Ok(p) => return done(PackedData::Q8_0x8(p)),
                Err(b) => WeightData::Q8_0(b),
            },
            (WeightData::Q4_0_16(b), packing) => match cast_vec::<_, [BlockQ4_0x16; 2]>(b) {
                Ok(pairs) => match packing {
                    Packing::Rows4 => match pack_in_place(pairs, rows, nb) {
                        Ok(p) => return done(PackedData::Q4_0_16x4(p)),
                        Err(pairs) => WeightData::Q4_0_16(unpair(pairs)),
                    },
                    Packing::Rows8 => match pack_in_place(pairs, rows, nb) {
                        Ok(p) => return done(PackedData::Q4_0_16x8(p)),
                        Err(pairs) => WeightData::Q4_0_16(unpair(pairs)),
                    },
                },
                Err(b) => WeightData::Q4_0_16(b),
            },
            (data, _) => return Err(host(data)),
        };
        let w = host(data);
        Self::pack(&w, packing).ok_or(w)
    }

    /// The storage format.
    pub fn format(&self) -> WeightFormat {
        match self.data {
            PackedData::Q4_0x4(_) | PackedData::Q4_0x8(_) => WeightFormat::Q4_0,
            PackedData::Q8_0x4(_) | PackedData::Q8_0x8(_) => WeightFormat::Q8_0,
            PackedData::Q4_0_16x4(_) | PackedData::Q4_0_16x8(_) => WeightFormat::Q4_0_16,
        }
    }

    /// The layout.
    pub fn packing(&self) -> Packing {
        match self.data {
            PackedData::Q4_0x4(_) | PackedData::Q8_0x4(_) | PackedData::Q4_0_16x4(_) => {
                Packing::Rows4
            }
            PackedData::Q4_0x8(_) | PackedData::Q8_0x8(_) | PackedData::Q4_0_16x8(_) => {
                Packing::Rows8
            }
        }
    }

    /// Bytes of the packed blocks.
    pub fn size_in_bytes(&self) -> usize {
        match &self.data {
            PackedData::Q4_0x4(b) => std::mem::size_of_val(b.as_slice()),
            PackedData::Q8_0x4(b) => std::mem::size_of_val(b.as_slice()),
            PackedData::Q4_0x8(b) => std::mem::size_of_val(b.as_slice()),
            PackedData::Q8_0x8(b) => std::mem::size_of_val(b.as_slice()),
            PackedData::Q4_0_16x4(b) => std::mem::size_of_val(b.as_slice()),
            PackedData::Q4_0_16x8(b) => std::mem::size_of_val(b.as_slice()),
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
            PackedData::Q4_0_16x4(b) => unpack(b, nb, row, out, dequantize16),
            PackedData::Q4_0_16x8(b) => unpack(b, nb, row, out, dequantize16),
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
            PackedData::Q4_0_16x4(b) => {
                WeightData::Q4_0_16(rows(b, self.rows, nb).into_iter().flatten().collect())
            }
            PackedData::Q4_0_16x8(b) => {
                WeightData::Q4_0_16(rows(b, self.rows, nb).into_iter().flatten().collect())
            }
        };
        HostWeight {
            rows: self.rows,
            cols: self.cols,
            data,
        }
    }
}

/// Pairs of `Q4_0_16` blocks back as single blocks (the same buffer).
fn unpair(pairs: Vec<[BlockQ4_0x16; 2]>) -> Vec<BlockQ4_0x16> {
    match cast_vec(pairs) {
        Ok(blocks) => blocks,
        // A pair is two blocks: the cast always succeeds.
        Err(pairs) => pairs.into_iter().flatten().collect(),
    }
}

/// Dequantizes the two `Q4_0_16` blocks of 32 values.
fn dequantize16(pair: &[BlockQ4_0x16; 2], out: &mut [f32; QK]) {
    for (b, half) in pair.iter().zip(out.as_chunks_mut::<QK16>().0) {
        b.dequantize(half);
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

/// 8-bit activations with the sums of both halves of the block, for
/// [`Packing::Rows8`] `Q4_0_16` kernels (which subtract `8 · Σ` per half).
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C, align(16))]
pub struct BlockQ8h {
    /// Quantized values.
    pub qs: [i8; QK],
    /// Scale.
    pub d: f32,
    /// `Σ qs[0..16]` and `Σ qs[16..32]`.
    pub sum: [i32; 2],
}

/// 8-bit activations as [`BlockQ8h`].
pub fn q8h(x: &[BlockQ8x]) -> Vec<BlockQ8h> {
    x.iter()
        .map(|b| {
            let first: i32 = b.qs[..QK16].iter().map(|&q| i32::from(q)).sum();
            BlockQ8h {
                qs: b.qs,
                d: b.d,
                sum: [first, b.sum - first],
            }
        })
        .collect()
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

    /// Weight rows (columns of the result) this output holds.
    #[inline(always)]
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// The outputs of weight rows `from..from + rows` (counted from this
    /// one's first), as an output of their own.
    ///
    /// # Panics
    ///
    /// If the range is not within this output's rows.
    pub fn offset(&mut self, from: usize, rows: usize) -> PackedOut<'_> {
        assert!(from + rows <= self.rows, "rows out of range");
        PackedOut {
            ptr: self.ptr,
            n: self.n,
            row0: self.row0 + from,
            rows,
            m: self.m,
            _out: PhantomData,
        }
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

    /// Where weight rows `r0..r0 + R` of activation row `i` go, when all of
    /// them are real outputs (`R` consecutive writable values).
    #[cfg(any(target_arch = "aarch64", target_arch = "wasm32"))]
    #[inline(always)]
    pub(crate) fn rows_ptr<const R: usize>(&mut self, r0: usize, i: usize) -> Option<*mut f32> {
        // SAFETY: in bounds (checked here, `new`'s contract), and this
        // chunk owns weight rows `row0 + r0..row0 + r0 + R`.
        (r0 + R <= self.rows && i < self.m)
            .then(|| unsafe { self.ptr.add(i * self.n + self.row0 + r0) })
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

/// Bytes of packed weights a prefill tile keeps in cache: kernels walk the
/// panels of a thread's chunk in groups this large, each group against every
/// activation tile, so the group is read from L2 rather than memory.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
const GROUP_BYTES: usize = 192 << 10;

/// Panels per cache group (see [`GROUP_BYTES`]) for blocks of type `W`,
/// `nb` per panel, against `m` activation rows (decode: no grouping).
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
pub(crate) fn group_panels<W>(nb: usize, m: usize) -> usize {
    if m <= 2 {
        return usize::MAX / nb.max(1);
    }
    (GROUP_BYTES / (nb * std::mem::size_of::<W>()).max(1)).max(1)
}

/// Bytes of activations a prefill tile keeps in L1: long rows are walked
/// in chunks of blocks this large (all panels of a cache group per chunk,
/// the running sums carried over), so a tile of rows of 8192 values does
/// not spill to L2 for every panel. The blocks of an output are still added
/// in order, so the results do not change.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
const TILE_BYTES: usize = 24 << 10;

/// Activation blocks per chunk of a tile of `rows` rows (or pairs) of
/// blocks of type `A` (see [`TILE_BYTES`]).
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
pub(crate) fn k_chunk<A>(rows: usize) -> usize {
    (TILE_BYTES / (rows * std::mem::size_of::<A>()).max(1)).max(4)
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

/// The reference `Q4_0_16` panel over either layout: per activation block,
/// `(d_0 · d_x) · isum_0 + (d_1 · d_x) · isum_1` added to the running sum.
fn reference_panel16<P: Interleaved<Host = [BlockQ4_0x16; 2]>>(
    w: &[P],
    nb: usize,
    mut out: PackedOut<'_>,
    act: impl Fn(usize, usize) -> BlockQ8x,
) {
    let m = out.m();
    for (p, panel) in w.chunks_exact(nb).enumerate() {
        for r in 0..P::ROWS {
            for i in 0..m {
                let mut acc = 0f32;
                for (b, blk) in panel.iter().enumerate() {
                    let pair = blk.unpack(r);
                    let xb = act(i, b);
                    let x16 = BlockQ8x16::from_q8x(&xb);
                    let t0 =
                        (f16_to_f32(pair[0].d) * xb.d) * isum_q4_0_16(&pair[0], &x16, 0) as f32;
                    let t1 =
                        (f16_to_f32(pair[1].d) * xb.d) * isum_q4_0_16(&pair[1], &x16, 1) as f32;
                    acc += t0 + t1;
                }
                out.set(p * P::ROWS + r, i, acc);
            }
        }
    }
}

/// Reference `Q4_0_16x4` panel.
pub fn q4_0_16x4_panel(w: &[BlockQ4_0_16x4], x: &[Pair8], nb: usize, out: PackedOut<'_>) {
    reference_panel16(w, nb, out, |i, b| {
        let pair = &x[(i / 2) * nb + b];
        let qs = pair_row(&pair.qs, i % 2);
        BlockQ8x {
            d: pair.d[i % 2],
            sum: qs.iter().map(|&q| i32::from(q)).sum(),
            qs,
        }
    });
}

/// Reference `Q4_0_16x8` panel.
pub fn q4_0_16x8_panel(w: &[BlockQ4_0_16x8], x: &[BlockQ8h], nb: usize, out: PackedOut<'_>) {
    reference_panel16(w, nb, out, |i, b| {
        let a = &x[i * nb + b];
        BlockQ8x {
            d: a.d,
            sum: a.sum[0] + a.sum[1],
            qs: a.qs,
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use webslm_ops::conformance::random;

    #[test]
    fn packing_round_trips() {
        for format in [
            WeightFormat::Q4_0,
            WeightFormat::Q8_0,
            WeightFormat::Q4_0_16,
        ] {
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
