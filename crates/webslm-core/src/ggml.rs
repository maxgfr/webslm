//! ggml's block encodings, as stored in GGUF files and in webslm's
//! pre-quantized checkpoints.
//!
//! The block types webslm computes with ([`Dtype::Q8_0`], [`Dtype::Q4_0`],
//! [`Dtype::Q4_1`], [`Dtype::Q4_K`]) have exactly ggml's byte layout, so
//! their bytes decode into webslm's blocks ([`decode`]) without any
//! arithmetic: a GGUF `Q8_0` matrix loads as the same `Q8_0` matrix. The
//! other types ggml quantizers emit next to them ([`Dtype::Q5_0`],
//! [`Dtype::Q5_1`], [`Dtype::Q5_K`], [`Dtype::Q6_K`]) are read by
//! dequantization ([`dequantize`]).

// Block layouts and dequantization follow ggml (ggml/src/ggml-common.h and
// ggml/src/ggml-quants.c: `dequantize_row_q5_0`, `dequantize_row_q5_1`,
// `dequantize_row_q5_K`, `dequantize_row_q6_K`), licensed under MIT. See
// THIRD_PARTY.md.

use half::f16;

use crate::error::{Error, Result};
use crate::quant::{
    BlockQ4_0, BlockQ4_1, BlockQ4K, BlockQ8_0, K_SCALE_SIZE, QK, QK_K, WeightData, q4k_scale_min,
};
use crate::safetensors::Dtype;

fn f16_at(bytes: &[u8], at: usize) -> f32 {
    f16::from_bits(u16::from_le_bytes([bytes[at], bytes[at + 1]])).to_f32()
}

fn u16_at(bytes: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([bytes[at], bytes[at + 1]])
}

fn whole_blocks(dtype: Dtype, bytes: &[u8]) -> Result<usize> {
    let (_, size) = dtype.block();
    if !bytes.len().is_multiple_of(size) {
        return Err(Error::Quantization {
            name: String::new(),
            reason: format!(
                "{} bytes is not a whole number of {size}-byte {dtype:?} blocks",
                bytes.len()
            ),
        });
    }
    Ok(bytes.len() / size)
}

/// Decodes the bytes of a block type webslm computes with into its blocks,
/// unchanged: `Q8_0`, `Q4_0`, `Q4_1` and `Q4_K`. `None` for other types.
pub fn decode(dtype: Dtype, bytes: &[u8]) -> Result<Option<WeightData>> {
    let n = whole_blocks(dtype, bytes)?;
    let (_, size) = dtype.block();
    let chunks = (0..n).map(|i| &bytes[i * size..(i + 1) * size]);
    Ok(Some(match dtype {
        Dtype::Q8_0 => WeightData::Q8_0(
            chunks
                .map(|b| BlockQ8_0 {
                    d: u16_at(b, 0),
                    qs: std::array::from_fn(|j| b[2 + j] as i8),
                })
                .collect(),
        ),
        Dtype::Q4_0 => WeightData::Q4_0(
            chunks
                .map(|b| BlockQ4_0 {
                    d: u16_at(b, 0),
                    qs: std::array::from_fn(|j| b[2 + j]),
                })
                .collect(),
        ),
        Dtype::Q4_1 => WeightData::Q4_1(
            chunks
                .map(|b| BlockQ4_1 {
                    d: u16_at(b, 0),
                    m: u16_at(b, 2),
                    qs: std::array::from_fn(|j| b[4 + j]),
                })
                .collect(),
        ),
        Dtype::Q4_K => WeightData::Q4_K(
            chunks
                .map(|b| BlockQ4K {
                    d: u16_at(b, 0),
                    dmin: u16_at(b, 2),
                    scales: std::array::from_fn(|j| b[4 + j]),
                    qs: std::array::from_fn(|j| b[4 + K_SCALE_SIZE + j]),
                })
                .collect(),
        ),
        _ => return Ok(None),
    }))
}

/// The ggml bytes of `Q8_0` blocks (the inverse of [`decode`]).
pub fn encode_q8_0(blocks: &[BlockQ8_0]) -> Vec<u8> {
    let mut out = Vec::with_capacity(blocks.len() * (2 + QK));
    for block in blocks {
        out.extend_from_slice(&block.d.to_le_bytes());
        out.extend(block.qs.iter().map(|&q| q as u8));
    }
    out
}

/// Expands block-quantized bytes of `dtype` to f32, as ggml's
/// `dequantize_row_*` do.
pub fn dequantize(dtype: Dtype, bytes: &[u8]) -> Result<Vec<f32>> {
    if let Some(data) = decode(dtype, bytes)? {
        return Ok(crate::quant::dequantize(&data));
    }
    let n = whole_blocks(dtype, bytes)?;
    let (values, size) = dtype.block();
    let mut out = vec![0f32; n * values];
    for (block, y) in bytes.chunks_exact(size).zip(out.chunks_exact_mut(values)) {
        match dtype {
            Dtype::Q5_0 => q5_0(block, y),
            Dtype::Q5_1 => q5_1(block, y),
            Dtype::Q5_K => q5_k(block, y),
            Dtype::Q6_K => q6_k(block, y),
            other => {
                return Err(Error::Unsupported(format!(
                    "{other:?} tensors cannot be dequantized"
                )));
            }
        }
    }
    Ok(out)
}

/// `dequantize_row_q5_0`: `{ d, qh[4], qs[16] }`.
fn q5_0(b: &[u8], y: &mut [f32]) {
    let d = f16_at(b, 0);
    let qh = u32::from_le_bytes([b[2], b[3], b[4], b[5]]);
    let qs = &b[6..22];
    for j in 0..QK / 2 {
        let xh_0 = (((qh >> j) << 4) & 0x10) as u8;
        let xh_1 = ((qh >> (j + 12)) & 0x10) as u8;
        let x0 = i32::from((qs[j] & 0x0f) | xh_0) - 16;
        let x1 = i32::from((qs[j] >> 4) | xh_1) - 16;
        y[j] = x0 as f32 * d;
        y[j + QK / 2] = x1 as f32 * d;
    }
}

/// `dequantize_row_q5_1`: `{ d, m, qh[4], qs[16] }`.
fn q5_1(b: &[u8], y: &mut [f32]) {
    let d = f16_at(b, 0);
    let m = f16_at(b, 2);
    let qh = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
    let qs = &b[8..24];
    for j in 0..QK / 2 {
        let xh_0 = (((qh >> j) << 4) & 0x10) as u8;
        let xh_1 = ((qh >> (j + 12)) & 0x10) as u8;
        let x0 = (qs[j] & 0x0f) | xh_0;
        let x1 = (qs[j] >> 4) | xh_1;
        y[j] = f32::from(x0) * d + m;
        y[j + QK / 2] = f32::from(x1) * d + m;
    }
}

/// `dequantize_row_q5_K`: `{ d, dmin, scales[12], qh[32], qs[128] }`.
fn q5_k(b: &[u8], y: &mut [f32]) {
    let d = f16_at(b, 0);
    let min = f16_at(b, 2);
    let scales: &[u8; K_SCALE_SIZE] = b[4..4 + K_SCALE_SIZE].try_into().unwrap_or(&[0; 12]);
    let qh = &b[16..48];
    let mut ql = &b[48..176];
    let (mut u1, mut u2) = (1u8, 2u8);
    let mut out = 0;
    for is in (0..QK_K / 32).step_by(2) {
        let (sc, m) = q4k_scale_min(is, scales);
        let (d1, m1) = (d * f32::from(sc), min * f32::from(m));
        let (sc, m) = q4k_scale_min(is + 1, scales);
        let (d2, m2) = (d * f32::from(sc), min * f32::from(m));
        for l in 0..32 {
            let high = if qh[l] & u1 != 0 { 16 } else { 0 };
            y[out] = d1 * f32::from((ql[l] & 0x0f) + high) - m1;
            out += 1;
        }
        for l in 0..32 {
            let high = if qh[l] & u2 != 0 { 16 } else { 0 };
            y[out] = d2 * f32::from((ql[l] >> 4) + high) - m2;
            out += 1;
        }
        ql = &ql[32..];
        u1 <<= 2;
        u2 <<= 2;
    }
}

/// `dequantize_row_q6_K`: `{ ql[128], qh[64], scales[16] (i8), d }`.
fn q6_k(b: &[u8], y: &mut [f32]) {
    let d = f16_at(b, 208);
    for half in 0..2 {
        let ql = &b[half * 64..half * 64 + 64];
        let qh = &b[128 + half * 32..128 + half * 32 + 32];
        let sc = &b[192 + half * 8..192 + half * 8 + 8];
        let y = &mut y[half * 128..half * 128 + 128];
        for l in 0..32 {
            let is = l / 16;
            let q1 = ((ql[l] & 0x0f) | ((qh[l] & 3) << 4)) as i8 - 32;
            let q2 = ((ql[l + 32] & 0x0f) | (((qh[l] >> 2) & 3) << 4)) as i8 - 32;
            let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i8 - 32;
            let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i8 - 32;
            let scale = |i: usize| d * f32::from(sc[is + i] as i8);
            y[l] = scale(0) * f32::from(q1);
            y[l + 32] = scale(2) * f32::from(q2);
            y[l + 64] = scale(4) * f32::from(q3);
            y[l + 96] = scale(6) * f32::from(q4);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::{WeightFormat, quantize_from_f32};

    fn ramp(n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 17.0)
            .collect()
    }

    #[test]
    fn native_blocks_round_trip_through_bytes() {
        let x = ramp(512);
        for (format, dtype) in [
            (WeightFormat::Q8_0, Dtype::Q8_0),
            (WeightFormat::Q4_0, Dtype::Q4_0),
            (WeightFormat::Q4_1, Dtype::Q4_1),
            (WeightFormat::Q4_K, Dtype::Q4_K),
        ] {
            let data = quantize_from_f32(&x, format).unwrap();
            // Serialize the blocks field by field as ggml lays them out.
            let mut bytes = Vec::new();
            match &data {
                WeightData::Q8_0(b) => bytes = encode_q8_0(b),
                WeightData::Q4_0(b) => b.iter().for_each(|b| {
                    bytes.extend(b.d.to_le_bytes());
                    bytes.extend(b.qs);
                }),
                WeightData::Q4_1(b) => b.iter().for_each(|b| {
                    bytes.extend(b.d.to_le_bytes());
                    bytes.extend(b.m.to_le_bytes());
                    bytes.extend(b.qs);
                }),
                WeightData::Q4_K(b) => b.iter().for_each(|b| {
                    bytes.extend(b.d.to_le_bytes());
                    bytes.extend(b.dmin.to_le_bytes());
                    bytes.extend(b.scales);
                    bytes.extend(b.qs);
                }),
                _ => unreachable!(),
            }
            assert_eq!(dtype.bytes_for(512, 512), Some(bytes.len()), "{dtype:?}");
            assert_eq!(
                decode(dtype, &bytes).unwrap(),
                Some(data.clone()),
                "{dtype:?}"
            );
            assert_eq!(
                dequantize(dtype, &bytes).unwrap(),
                crate::quant::dequantize(&data)
            );
        }
        assert!(decode(Dtype::Q8_0, &[0; 33]).is_err());
        assert_eq!(decode(Dtype::Q6_K, &[0; 210]).unwrap(), None);
    }

    #[test]
    fn q5_0_and_q5_1_follow_ggml() {
        // d = 0.5, qh: bit j set for value j (low half) and bit j + 16 for
        // value j + 16; nibbles 0x21 (low 1, high 2).
        let mut b = vec![0u8; 22];
        b[..2].copy_from_slice(&f16::from_f32(0.5).to_bits().to_le_bytes());
        let qh: u32 = 0b1 | (1 << 16);
        b[2..6].copy_from_slice(&qh.to_le_bytes());
        b[6..22].fill(0x21);
        let y = dequantize(Dtype::Q5_0, &b).unwrap();
        // Value 0: (1 | 16) - 16 = 1; value 16: (2 | 16) - 16 = 2.
        assert_eq!(y[0], 0.5);
        assert_eq!(y[16], 1.0);
        // Value 1: (1 | 0) - 16 = -15; value 17: (2 | 0) - 16 = -14.
        assert_eq!(y[1], -7.5);
        assert_eq!(y[17], -7.0);

        let mut b = vec![0u8; 24];
        b[..2].copy_from_slice(&f16::from_f32(0.25).to_bits().to_le_bytes());
        b[2..4].copy_from_slice(&f16::from_f32(-1.0).to_bits().to_le_bytes());
        b[4..8].copy_from_slice(&qh.to_le_bytes());
        b[8..24].fill(0x21);
        let y = dequantize(Dtype::Q5_1, &b).unwrap();
        assert_eq!(y[0], 17.0 * 0.25 - 1.0);
        assert_eq!(y[16], 18.0 * 0.25 - 1.0);
        assert_eq!(y[1], 0.25 - 1.0);
    }

    #[test]
    fn q6_k_follows_ggml() {
        let mut b = vec![0u8; 210];
        // ql: value l (l < 32) low nibble 5; qh bits 0..1 = 1 -> q = 5 | 16 = 21 - 32 = -11.
        b[..32].fill(0x05);
        b[128..160].fill(0x01);
        // Scales: sub-block 0 is 2, sub-block 1 is -3.
        b[192] = 2;
        b[193] = (-3i8) as u8;
        b[208..210].copy_from_slice(&f16::from_f32(0.5).to_bits().to_le_bytes());
        let y = dequantize(Dtype::Q6_K, &b).unwrap();
        assert_eq!(y.len(), 256);
        assert_eq!(y[0], 0.5 * 2.0 * -11.0);
        assert_eq!(y[16], 0.5 * -3.0 * -11.0);
        // Values without low bits set and qh 0 read -32.
        assert_eq!(y[32], 0.5 * 0.0 * -32.0);
    }

    #[test]
    fn q5_k_follows_ggml() {
        let mut b = vec![0u8; 176];
        b[..2].copy_from_slice(&f16::from_f32(1.0).to_bits().to_le_bytes());
        b[2..4].copy_from_slice(&f16::from_f32(0.5).to_bits().to_le_bytes());
        // Sub-block 0: scale 3, min 2 (j < 4 layout).
        b[4] = 3;
        b[8] = 2;
        b[16] = 1; // qh[0] bit 0: high bit of value 0.
        b[48] = 0x07; // ql[0] low nibble: value 0.
        let y = dequantize(Dtype::Q5_K, &b).unwrap();
        assert_eq!(y[0], 3.0 * (7.0 + 16.0) - 1.0);
        assert_eq!(y[1], -1.0);
    }
}
