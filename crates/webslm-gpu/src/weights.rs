//! Weight matrices on the GPU.
//!
//! A [`HostWeight`] is repacked into 32-bit words (the WGSL decoders in
//! `shaders/formats.wgsl` read `array<u32>`) and split by rows into chunks
//! that each fit one storage binding, so a 151936 x 1024 embedding works
//! on devices that cannot bind it whole. Each chunk is one buffer: the
//! values of its rows (`row_words` words per row), then the per-block
//! scales. Repacking walks the host data chunk by chunk; only one chunk's
//! bytes exist twice at a time.

use webslm_core::quant::{QK, QK_K, QK16};
use webslm_core::{HostWeight, WeightData, WeightFormat};

use std::rc::Rc;

use crate::GpuError;
use crate::runtime::Runtime;

/// Rows `row0..row0 + rows` of a weight, in one buffer.
#[derive(Debug)]
pub struct WeightChunk {
    pub buffer: wgpu::Buffer,
    pub row0: usize,
    pub rows: usize,
    /// Word offset of the scales region.
    pub scale_off: u32,
}

/// A weight matrix stored on the GPU.
#[derive(Debug)]
pub struct GpuWeight {
    pub rows: usize,
    pub cols: usize,
    pub format: WeightFormat,
    /// Values stored per row (`cols` rounded up to 8 for float formats).
    pub padded_cols: usize,
    /// Words of values per row.
    pub row_words: u32,
    /// Blocks (or super-blocks) per row; 0 for float formats.
    pub blocks: u32,
    pub chunks: Vec<WeightChunk>,
    rt: Rc<Runtime>,
}

impl Drop for GpuWeight {
    fn drop(&mut self) {
        // Cached bind groups would keep the buffers alive.
        let buffers: Vec<wgpu::Buffer> = self.chunks.iter().map(|c| c.buffer.clone()).collect();
        self.rt.forget(&buffers);
    }
}

/// Words of values and of scales per row, and blocks per row.
fn row_layout(format: WeightFormat, cols: usize) -> (usize, usize, f64) {
    let padded = cols.next_multiple_of(8);
    match format {
        WeightFormat::F32 => (padded, padded, 0.0),
        WeightFormat::F16 | WeightFormat::BF16 => (padded, padded / 2, 0.0),
        WeightFormat::Q8_0 => (cols, cols / QK * 8, (cols / QK) as f64 / 2.0),
        WeightFormat::Q4_0 => (cols, cols / QK * 4, (cols / QK) as f64 / 2.0),
        WeightFormat::Q4_1 => (cols, cols / QK * 4, (cols / QK) as f64),
        WeightFormat::Q4_K => (cols, cols / QK_K * 32, (cols / QK_K * 4) as f64),
        WeightFormat::Q4_0_16 => (cols, cols / QK16 * 2, (cols / QK16) as f64 / 2.0),
        // `WeightFormat` is non-exhaustive; `upload` rejects other formats.
        _ => (padded, padded, 0.0),
    }
}

fn push_f16_pairs(out: &mut Vec<u32>, values: impl Iterator<Item = u16>) {
    let mut pending: Option<u16> = None;
    for v in values {
        match pending.take() {
            None => pending = Some(v),
            Some(lo) => out.push(u32::from(lo) | (u32::from(v) << 16)),
        }
    }
    if let Some(lo) = pending {
        out.push(u32::from(lo));
    }
}

fn words_le(bytes: &[u8]) -> impl Iterator<Item = u32> + '_ {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b))
}

/// Repacks rows `row0..row0 + rows` into `(words, scale_off)`.
fn pack_rows(w: &HostWeight, row0: usize, rows: usize, padded: usize) -> (Vec<u32>, u32) {
    let cols = w.cols;
    let mut out = Vec::new();
    match &w.data {
        WeightData::F32(v) => {
            for r in row0..row0 + rows {
                out.extend(v[r * cols..(r + 1) * cols].iter().map(|x| x.to_bits()));
                out.extend(std::iter::repeat_n(0, padded - cols));
            }
        }
        WeightData::F16(v) | WeightData::BF16(v) => {
            for r in row0..row0 + rows {
                let row = &v[r * cols..(r + 1) * cols];
                let padded_row = row
                    .iter()
                    .copied()
                    .chain(std::iter::repeat_n(0, padded - cols));
                push_f16_pairs(&mut out, padded_row);
            }
        }
        WeightData::Q8_0(blocks) => {
            let per_row = cols / QK;
            let blocks = &blocks[row0 * per_row..(row0 + rows) * per_row];
            for b in blocks {
                let bytes: [u8; QK] = b.qs.map(|q| q as u8);
                out.extend(words_le(&bytes));
            }
            let off = out.len() as u32;
            push_f16_pairs(&mut out, blocks.iter().map(|b| b.d));
            return (out, off);
        }
        WeightData::Q4_0(blocks) => {
            let per_row = cols / QK;
            let blocks = &blocks[row0 * per_row..(row0 + rows) * per_row];
            for b in blocks {
                out.extend(words_le(&b.qs));
            }
            let off = out.len() as u32;
            push_f16_pairs(&mut out, blocks.iter().map(|b| b.d));
            return (out, off);
        }
        WeightData::Q4_0_16(blocks) => {
            let per_row = cols / QK16;
            let blocks = &blocks[row0 * per_row..(row0 + rows) * per_row];
            for b in blocks {
                out.extend(words_le(&b.qs));
            }
            let off = out.len() as u32;
            push_f16_pairs(&mut out, blocks.iter().map(|b| b.d));
            return (out, off);
        }
        WeightData::Q4_1(blocks) => {
            let per_row = cols / QK;
            let blocks = &blocks[row0 * per_row..(row0 + rows) * per_row];
            for b in blocks {
                out.extend(words_le(&b.qs));
            }
            let off = out.len() as u32;
            out.extend(
                blocks
                    .iter()
                    .map(|b| u32::from(b.d) | (u32::from(b.m) << 16)),
            );
            return (out, off);
        }
        WeightData::Q4_K(blocks) => {
            let per_row = cols / QK_K;
            let blocks = &blocks[row0 * per_row..(row0 + rows) * per_row];
            for b in blocks {
                out.extend(words_le(&b.qs));
            }
            let off = out.len() as u32;
            for b in blocks {
                out.push(u32::from(b.d) | (u32::from(b.dmin) << 16));
                out.extend(words_le(&b.scales));
            }
            return (out, off);
        }
    }
    let off = out.len() as u32;
    (out, off)
}

/// Uploads `w`, split into chunks of at most `runtime.max_chunk_bytes`.
pub fn upload(runtime: &Rc<Runtime>, w: &HostWeight) -> Result<GpuWeight, GpuError> {
    let format = w.format();
    if !crate::SUPPORTED_FORMATS.contains(&format) {
        return Err(GpuError::Unsupported(format!("weight format {format}")));
    }
    let (padded, row_words, scale_words) = row_layout(format, w.cols);
    let blocks = match format {
        WeightFormat::Q8_0 | WeightFormat::Q4_0 | WeightFormat::Q4_1 => w.cols / QK,
        WeightFormat::Q4_K => w.cols / QK_K,
        WeightFormat::Q4_0_16 => w.cols / QK16,
        _ => 0,
    };
    // Upper bound of the bytes of one row, scales included.
    let row_bytes = 4 * (row_words as u64 + scale_words.ceil() as u64 + 1);
    let max_rows = (runtime.max_chunk_bytes / row_bytes.max(1)).max(1) as usize;
    if row_bytes > runtime.max_chunk_bytes {
        return Err(GpuError::Unsupported(format!(
            "a row of {} values does not fit one storage binding",
            w.cols
        )));
    }
    if u32::try_from(
        w.rows.min(max_rows) * row_words + w.rows.min(max_rows) * (scale_words.ceil() as usize + 1),
    )
    .is_err()
    {
        return Err(GpuError::Unsupported(
            "weight chunk exceeds 2^32 words".to_owned(),
        ));
    }
    let mut chunks = Vec::new();
    let mut row0 = 0;
    while row0 < w.rows || (w.rows == 0 && chunks.is_empty()) {
        let rows = max_rows.min(w.rows - row0);
        let (words, scale_off) = pack_rows(w, row0, rows, padded);
        let buffer = runtime.upload("webslm weight", words_as_bytes(&words))?;
        chunks.push(WeightChunk {
            buffer,
            row0,
            rows,
            scale_off,
        });
        row0 += rows;
        if rows == 0 {
            break;
        }
    }
    Ok(GpuWeight {
        rows: w.rows,
        cols: w.cols,
        format,
        padded_cols: padded,
        row_words: row_words as u32,
        blocks: blocks as u32,
        chunks,
        rt: Rc::clone(runtime),
    })
}

/// The little-endian bytes of `words`, without a copy.
pub fn words_as_bytes(words: &[u32]) -> &[u8] {
    // SAFETY: `u8` has no alignment or validity requirements and the
    // length covers exactly the `words` allocation; every target webslm
    // builds for (wasm32, x86_64, aarch64) is little-endian, which the
    // compile-time check below enforces, so the bytes are the LE encoding.
    unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), std::mem::size_of_val(words)) }
}

#[cfg(target_endian = "big")]
compile_error!("webslm-gpu assumes a little-endian target");
