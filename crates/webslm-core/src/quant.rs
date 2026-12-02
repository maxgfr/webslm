//! Weight storage formats and load-time quantization.
//!
//! Checkpoints store weights as BF16 (sometimes F16 or F32). At load time
//! every matrix is converted, one tensor at a time, into the format chosen in
//! the load options:
//!
//! - [`WeightFormat::F32`], [`WeightFormat::F16`], [`WeightFormat::BF16`]:
//!   plain floating point, row-major.
//! - [`WeightFormat::Q8_0`]: blocks of [`QK`] = 32 consecutive values of a row
//!   sharing one f16 scale `d`; each value is an `i8` `q` with `x ≈ q·d`.
//! - [`WeightFormat::Q4_0`]: same blocks, values are 4-bit `q ∈ [-8, 7]`
//!   stored as unsigned nibbles `q + 8`, two per byte. Byte `j` holds value
//!   `j` in its low nibble and value `j + 16` in its high nibble, exactly as
//!   ggml's `Q4_0`.
//! - [`WeightFormat::Q4_1`]: asymmetric 4-bit blocks of 32 values: an f16
//!   scale `d` and an f16 minimum `m`, `x ≈ q·d + m` with `q ∈ [0, 15]`,
//!   nibbles laid out like `Q4_0` (ggml's `Q4_1`, 20 bytes per 32 values).
//! - [`WeightFormat::Q4_K`]: ggml's `Q4_K` super-blocks of [`QK_K`] = 256
//!   values: eight 32-value sub-blocks with 6-bit scales and 6-bit minimums,
//!   themselves scaled by two f16 super-block factors (144 bytes per 256
//!   values, 4.5 bits per weight). Rows whose length is not a multiple of
//!   256 are stored as `Q4_1` instead (see [`WeightFormat::for_cols`]).
//!
//! - [`WeightFormat::Q4_0_16`]: `Q4_0` with blocks of [`QK16`] = 16
//!   values (one f16 scale per 16 values, 10 bytes, 5 bits per weight); byte
//!   `j` holds value `j` in its low nibble and value `j + 8` in its high
//!   nibble. Not a ggml format: it measured the lowest divergence from f32
//!   of the 4-bit formats per bit on the models tested, and is what `q4`
//!   selects (see `crates/webslm-models/examples/quant_study.rs`).
//!
//! The quantization rules follow ggml's reference (`quantize_row_q8_0_ref`,
//! `quantize_row_q4_0_ref`, `quantize_row_q4_1_ref` and
//! `quantize_row_q4_K_ref`) so results are comparable with llama.cpp.

// Block layouts and quantization rules follow ggml (ggml/src/ggml-quants.c),
// licensed under MIT. See THIRD_PARTY.md.

use std::fmt;
use std::str::FromStr;

use half::{bf16, f16};

use crate::error::{Error, Result};
use crate::safetensors::Dtype;

/// Number of values per quantization block.
pub const QK: usize = 32;

/// Number of values per `Q4_0_16` block.
pub const QK16: usize = 16;

/// Number of values per `Q4_K` super-block.
pub const QK_K: usize = 256;

/// Bytes of packed 6-bit scales and minimums in a `Q4_K` super-block.
pub const K_SCALE_SIZE: usize = 12;

/// How a weight matrix is stored once loaded.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum WeightFormat {
    /// 32-bit floats: exact, 4 bytes per value.
    F32,
    /// IEEE half precision, 2 bytes per value.
    F16,
    /// bfloat16, 2 bytes per value (lossless for BF16 checkpoints).
    BF16,
    /// 8-bit blocks, 34 bytes per 32 values.
    #[default]
    Q8_0,
    /// 4-bit blocks, 18 bytes per 32 values.
    Q4_0,
    /// Asymmetric 4-bit blocks (scale and minimum), 20 bytes per 32 values.
    Q4_1,
    /// 4-bit super-blocks of 256 values with 6-bit sub-block scales and
    /// minimums, 144 bytes per 256 values.
    #[allow(non_camel_case_types)] // ggml's name.
    Q4_K,
    /// 4-bit blocks of 16 values with an f16 scale, 10 bytes per 16 values.
    Q4_0_16,
}

impl WeightFormat {
    /// Every format, in declaration order.
    pub const ALL: [Self; 8] = [
        Self::F32,
        Self::F16,
        Self::BF16,
        Self::Q8_0,
        Self::Q4_0,
        Self::Q4_1,
        Self::Q4_K,
        Self::Q4_0_16,
    ];

    /// The recommended 4-bit format, what `"q4"` selects: [`Self::Q4_0_16`].
    pub const Q4: Self = Self::Q4_0_16;

    /// Whether values are grouped in blocks along each row.
    pub const fn is_block_quantized(self) -> bool {
        matches!(
            self,
            Self::Q8_0 | Self::Q4_0 | Self::Q4_1 | Self::Q4_K | Self::Q4_0_16
        )
    }

    /// Whether this is one of the 4-bit formats.
    pub const fn is_4bit(self) -> bool {
        matches!(self, Self::Q4_0 | Self::Q4_1 | Self::Q4_K | Self::Q4_0_16)
    }

    /// Number of values per block along a row (1 for float formats).
    pub const fn block_size(self) -> usize {
        match self {
            Self::Q8_0 | Self::Q4_0 | Self::Q4_1 => QK,
            Self::Q4_K => QK_K,
            Self::Q4_0_16 => QK16,
            Self::F32 | Self::F16 | Self::BF16 => 1,
        }
    }

    /// The format a row of `cols` values is actually stored in when `self`
    /// is requested: block formats need whole blocks per row. `Q4_K` falls
    /// back to `Q4_1` (same family, 32-value blocks) when `cols` is not a
    /// multiple of 256, and every block format falls back to `F32` when
    /// `cols` is not a whole number of its blocks.
    pub const fn for_cols(self, cols: usize) -> Self {
        if cols.is_multiple_of(self.block_size()) {
            self
        } else if matches!(self, Self::Q4_K) && cols.is_multiple_of(QK) {
            Self::Q4_1
        } else {
            Self::F32
        }
    }

    /// Short lowercase name, as accepted by [`FromStr`].
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::BF16 => "bf16",
            Self::Q8_0 => "q8_0",
            Self::Q4_0 => "q4_0",
            Self::Q4_1 => "q4_1",
            Self::Q4_K => "q4_k",
            Self::Q4_0_16 => "q4_0_16",
        }
    }
}

impl fmt::Display for WeightFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for WeightFormat {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "f32" => Ok(Self::F32),
            "f16" => Ok(Self::F16),
            "bf16" => Ok(Self::BF16),
            "q8" | "q8_0" => Ok(Self::Q8_0),
            "q4" => Ok(Self::Q4),
            "q4_0" => Ok(Self::Q4_0),
            "q4_1" => Ok(Self::Q4_1),
            "q4_k" | "q4k" => Ok(Self::Q4_K),
            "q4_0_16" => Ok(Self::Q4_0_16),
            other => Err(Error::Unsupported(format!(
                "weight format `{other}` (expected f32, f16, bf16, q8, q4, q4_0, q4_1, q4_k or q4_0_16)"
            ))),
        }
    }
}

/// Version of the quantizers' output. Caches of converted weights
/// (`WeightCache`) record it and are rebuilt when it changes: bump it with
/// any change to how a format is computed from the checkpoint's values.
pub const QUANT_VERSION: u32 = 1;

/// One block of 32 values quantized to 8 bits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct BlockQ8_0 {
    /// Scale, as f16 bits.
    pub d: u16,
    /// Quantized values.
    pub qs: [i8; QK],
}

/// One block of 32 values quantized to 4 bits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct BlockQ4_0 {
    /// Scale, as f16 bits.
    pub d: u16,
    /// Nibbles: low nibble of byte `j` is value `j`, high nibble is `j + 16`.
    pub qs: [u8; QK / 2],
}

/// One block of 32 values quantized to 4 bits with a scale and a minimum.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct BlockQ4_1 {
    /// Scale, as f16 bits.
    pub d: u16,
    /// Minimum (value of `q = 0`), as f16 bits.
    pub m: u16,
    /// Nibbles: low nibble of byte `j` is value `j`, high nibble is `j + 16`.
    pub qs: [u8; QK / 2],
}

/// One super-block of 256 values in ggml's `Q4_K` layout.
///
/// Sub-block `j` (32 values) has a 6-bit scale `sc[j]` and a 6-bit minimum
/// `mn[j]`, packed in `scales` as read by [`q4k_scale_min`]; its values are
/// `x ≈ d·sc[j]·q − dmin·mn[j]` with `q ∈ [0, 15]`. In `qs`, the 32 bytes
/// `32i..32i + 32` hold sub-block `2i` in their low nibbles and sub-block
/// `2i + 1` in their high nibbles.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct BlockQ4K {
    /// Super-block scale of the sub-block scales, as f16 bits.
    pub d: u16,
    /// Super-block scale of the sub-block minimums, as f16 bits.
    pub dmin: u16,
    /// Packed 6-bit scales and minimums.
    pub scales: [u8; K_SCALE_SIZE],
    /// Nibbles.
    pub qs: [u8; QK_K / 2],
}

/// One block of 16 values quantized to 4 bits (`Q4_0` rule, 16 values).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct BlockQ4_0x16 {
    /// Scale, as f16 bits.
    pub d: u16,
    /// Nibbles: low nibble of byte `j` is value `j`, high nibble is `j + 8`.
    pub qs: [u8; QK16 / 2],
}

impl BlockQ4_0x16 {
    /// Quantizes 16 values with the `Q4_0` rule: the value of largest
    /// magnitude maps to -8.
    pub fn quantize(x: &[f32; QK16]) -> Self {
        let mut amax = 0f32;
        let mut max = 0f32;
        for &v in x {
            if amax < v.abs() {
                amax = v.abs();
                max = v;
            }
        }
        let d = max / -8.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let mut qs = [0u8; QK16 / 2];
        for (j, q) in qs.iter_mut().enumerate() {
            let lo = (x[j] * id + 8.5).clamp(0.0, 15.0) as u8;
            let hi = (x[j + QK16 / 2] * id + 8.5).clamp(0.0, 15.0) as u8;
            *q = lo | (hi << 4);
        }
        Self {
            d: f16::from_f32(d).to_bits(),
            qs,
        }
    }

    /// Dequantizes the block into `out`.
    pub fn dequantize(&self, out: &mut [f32; QK16]) {
        let d = f16::from_bits(self.d).to_f32();
        for (j, &q) in self.qs.iter().enumerate() {
            out[j] = f32::from(i16::from(q & 0x0f) - 8) * d;
            out[j + QK16 / 2] = f32::from(i16::from(q >> 4) - 8) * d;
        }
    }
}

impl BlockQ8_0 {
    /// Quantizes 32 values.
    pub fn quantize(x: &[f32; QK]) -> Self {
        let amax = x.iter().fold(0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let mut qs = [0i8; QK];
        for (q, v) in qs.iter_mut().zip(x) {
            // `round` is half away from zero, like C's `roundf`.
            *q = (v * id).round() as i8;
        }
        Self {
            d: f16::from_f32(d).to_bits(),
            qs,
        }
    }

    /// Dequantizes the block into `out`.
    pub fn dequantize(&self, out: &mut [f32; QK]) {
        let d = f16::from_bits(self.d).to_f32();
        for (o, &q) in out.iter_mut().zip(&self.qs) {
            *o = f32::from(q) * d;
        }
    }
}

impl BlockQ4_0 {
    /// Quantizes 32 values.
    pub fn quantize(x: &[f32; QK]) -> Self {
        // The value with the largest magnitude, sign included, maps to -8.
        let mut amax = 0f32;
        let mut max = 0f32;
        for &v in x {
            if amax < v.abs() {
                amax = v.abs();
                max = v;
            }
        }
        let d = max / -8.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let mut qs = [0u8; QK / 2];
        for (j, q) in qs.iter_mut().enumerate() {
            let lo = (x[j] * id + 8.5).clamp(0.0, 15.0) as u8;
            let hi = (x[j + QK / 2] * id + 8.5).clamp(0.0, 15.0) as u8;
            *q = lo | (hi << 4);
        }
        Self {
            d: f16::from_f32(d).to_bits(),
            qs,
        }
    }

    /// Dequantizes the block into `out`.
    pub fn dequantize(&self, out: &mut [f32; QK]) {
        let d = f16::from_bits(self.d).to_f32();
        for (j, &q) in self.qs.iter().enumerate() {
            out[j] = f32::from(i16::from(q & 0x0f) - 8) * d;
            out[j + QK / 2] = f32::from(i16::from(q >> 4) - 8) * d;
        }
    }
}

impl BlockQ4_1 {
    /// Quantizes 32 values.
    pub fn quantize(x: &[f32; QK]) -> Self {
        let mut min = f32::MAX;
        let mut max = -f32::MAX;
        for &v in x {
            min = min.min(v);
            max = max.max(v);
        }
        let d = (max - min) / 15.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let mut qs = [0u8; QK / 2];
        for (j, q) in qs.iter_mut().enumerate() {
            // ggml truncates `x + 0.5` (never negative here) and caps at 15.
            let lo = (((x[j] - min) * id + 0.5) as u8).min(15);
            let hi = (((x[j + QK / 2] - min) * id + 0.5) as u8).min(15);
            *q = lo | (hi << 4);
        }
        Self {
            d: f16::from_f32(d).to_bits(),
            m: f16::from_f32(min).to_bits(),
            qs,
        }
    }

    /// Dequantizes the block into `out`.
    pub fn dequantize(&self, out: &mut [f32; QK]) {
        let d = f16::from_bits(self.d).to_f32();
        let m = f16::from_bits(self.m).to_f32();
        for (j, &q) in self.qs.iter().enumerate() {
            out[j] = f32::from(q & 0x0f) * d + m;
            out[j + QK / 2] = f32::from(q >> 4) * d + m;
        }
    }
}

/// Rounds to the nearest integer, ties to even, exactly like ggml's
/// `nearest_int` (valid for `|x| <= 4194303`).
#[inline]
fn nearest_int(x: f32) -> i32 {
    let bits = (x + 12_582_912.0).to_bits() as i32;
    (bits & 0x007f_ffff) - 0x0040_0000
}

/// ggml's `make_qkx2_quants` with squared errors: fits
/// `x ≈ scale·L − the_min` with `L ∈ [0, nmax]` by a weighted least-squares
/// search over `nstep + 1` candidate scales. Returns `(scale, the_min)` and
/// writes the levels to `l`.
fn make_qkx2_quants(
    x: &[f32; QK],
    weights: &[f32; QK],
    nmax: i32,
    l: &mut [u8; QK],
    (rmin, rdelta, nstep): (f32, f32, i32),
) -> (f32, f32) {
    let mut min = x[0];
    let mut max = x[0];
    let mut sum_w = weights[0];
    let mut sum_x = sum_w * x[0];
    for i in 1..QK {
        min = min.min(x[i]);
        max = max.max(x[i]);
        let w = weights[i];
        sum_w += w;
        sum_x += w * x[i];
    }
    if min > 0.0 {
        min = 0.0;
    }
    if max == min {
        l.fill(0);
        return (0.0, -min);
    }
    let mut iscale = nmax as f32 / (max - min);
    let mut scale = 1.0 / iscale;
    let mut best_error = 0f32;
    for i in 0..QK {
        let q = nearest_int(iscale * (x[i] - min)).clamp(0, nmax);
        l[i] = q as u8;
        let diff = scale * q as f32 + min - x[i];
        best_error += weights[i] * (diff * diff);
    }
    let mut laux = [0u8; QK];
    for is in 0..=nstep {
        iscale = (rmin + rdelta * is as f32 + nmax as f32) / (max - min);
        let (mut sum_l, mut sum_l2, mut sum_xl) = (0f32, 0f32, 0f32);
        for i in 0..QK {
            let q = nearest_int(iscale * (x[i] - min)).clamp(0, nmax);
            laux[i] = q as u8;
            let w = weights[i];
            let q = q as f32;
            sum_l += w * q;
            sum_l2 += w * q * q;
            sum_xl += w * q * x[i];
        }
        let det = sum_w * sum_l2 - sum_l * sum_l;
        if det > 0.0 {
            let mut this_scale = (sum_w * sum_xl - sum_x * sum_l) / det;
            let mut this_min = (sum_l2 * sum_x - sum_l * sum_xl) / det;
            if this_min > 0.0 {
                this_min = 0.0;
                this_scale = sum_xl / sum_l2;
            }
            let mut cur_error = 0f32;
            for i in 0..QK {
                let diff = this_scale * f32::from(laux[i]) + this_min - x[i];
                cur_error += weights[i] * (diff * diff);
            }
            if cur_error < best_error {
                *l = laux;
                best_error = cur_error;
                scale = this_scale;
                min = this_min;
            }
        }
    }
    (scale, -min)
}

/// Unpacks the 6-bit scale and minimum of sub-block `j` of a `Q4_K`
/// super-block (ggml's `get_scale_min_k4`).
#[inline]
pub fn q4k_scale_min(j: usize, q: &[u8; K_SCALE_SIZE]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

impl BlockQ4K {
    /// Quantizes 256 values (ggml's `quantize_row_q4_K_ref`).
    pub fn quantize(x: &[f32; QK_K]) -> Self {
        let mut levels = [[0u8; QK]; QK_K / QK];
        let mut scales = [0f32; QK_K / QK];
        let mut mins = [0f32; QK_K / QK];
        let mut max_scale = 0f32;
        let mut max_min = 0f32;
        for (j, sub) in x.as_chunks::<QK>().0.iter().enumerate() {
            let sum_x2: f32 = sub.iter().map(|v| v * v).sum();
            let av_x = (sum_x2 / QK as f32).sqrt();
            let weights = sub.map(|v| av_x + v.abs());
            let (scale, min) = make_qkx2_quants(sub, &weights, 15, &mut levels[j], (-1.0, 0.1, 20));
            scales[j] = scale;
            mins[j] = min;
            max_scale = max_scale.max(scale);
            max_min = max_min.max(min);
        }
        let inv_scale = if max_scale > 0.0 {
            63.0 / max_scale
        } else {
            0.0
        };
        let inv_min = if max_min > 0.0 { 63.0 / max_min } else { 0.0 };
        let mut packed = [0u8; K_SCALE_SIZE];
        for j in 0..QK_K / QK {
            let ls = nearest_int(inv_scale * scales[j]).clamp(0, 63) as u8;
            let lm = nearest_int(inv_min * mins[j]).clamp(0, 63) as u8;
            if j < 4 {
                packed[j] = ls;
                packed[j + 4] = lm;
            } else {
                packed[j + 4] = (ls & 0x0f) | ((lm & 0x0f) << 4);
                packed[j - 4] |= (ls >> 4) << 6;
                packed[j] |= (lm >> 4) << 6;
            }
        }
        let d = f16::from_f32(max_scale / 63.0);
        let dmin = f16::from_f32(max_min / 63.0);
        for (j, sub) in x.as_chunks::<QK>().0.iter().enumerate() {
            let (sc, m) = q4k_scale_min(j, &packed);
            let dj = d.to_f32() * f32::from(sc);
            if dj == 0.0 {
                continue;
            }
            let dm = dmin.to_f32() * f32::from(m);
            for (level, &v) in levels[j].iter_mut().zip(sub) {
                *level = nearest_int((v + dm) / dj).clamp(0, 15) as u8;
            }
        }
        let mut qs = [0u8; QK_K / 2];
        for (group, out) in qs.as_chunks_mut::<QK>().0.iter_mut().enumerate() {
            let (lo, hi) = (&levels[2 * group], &levels[2 * group + 1]);
            for l in 0..QK {
                out[l] = lo[l] | (hi[l] << 4);
            }
        }
        Self {
            d: d.to_bits(),
            dmin: dmin.to_bits(),
            scales: packed,
            qs,
        }
    }

    /// Dequantizes the super-block into `out` (ggml's `dequantize_row_q4_K`).
    pub fn dequantize(&self, out: &mut [f32; QK_K]) {
        let d = f16::from_bits(self.d).to_f32();
        let dmin = f16::from_bits(self.dmin).to_f32();
        for (group, (q, y)) in self
            .qs
            .as_chunks::<QK>()
            .0
            .iter()
            .zip(out.as_chunks_mut::<64>().0)
            .enumerate()
        {
            let (sc1, m1) = q4k_scale_min(2 * group, &self.scales);
            let (sc2, m2) = q4k_scale_min(2 * group + 1, &self.scales);
            let (d1, m1) = (d * f32::from(sc1), dmin * f32::from(m1));
            let (d2, m2) = (d * f32::from(sc2), dmin * f32::from(m2));
            for l in 0..QK {
                y[l] = d1 * f32::from(q[l] & 0x0f) - m1;
                y[l + QK] = d2 * f32::from(q[l] >> 4) - m2;
            }
        }
    }
}

/// Converts bfloat16 bits to f32 (exact).
#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// Converts f16 bits to f32 (exact).
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    f16::from_bits(bits).to_f32()
}

/// Stored weight values, in one of the [`WeightFormat`]s.
#[derive(Debug, Clone, PartialEq)]
pub enum WeightData {
    F32(Vec<f32>),
    /// f16 bits.
    F16(Vec<u16>),
    /// bfloat16 bits.
    BF16(Vec<u16>),
    Q8_0(Vec<BlockQ8_0>),
    Q4_0(Vec<BlockQ4_0>),
    Q4_1(Vec<BlockQ4_1>),
    #[allow(non_camel_case_types)]
    Q4_K(Vec<BlockQ4K>),
    Q4_0_16(Vec<BlockQ4_0x16>),
}

impl WeightData {
    /// The format of these values.
    pub fn format(&self) -> WeightFormat {
        match self {
            Self::F32(_) => WeightFormat::F32,
            Self::F16(_) => WeightFormat::F16,
            Self::BF16(_) => WeightFormat::BF16,
            Self::Q8_0(_) => WeightFormat::Q8_0,
            Self::Q4_0(_) => WeightFormat::Q4_0,
            Self::Q4_1(_) => WeightFormat::Q4_1,
            Self::Q4_K(_) => WeightFormat::Q4_K,
            Self::Q4_0_16(_) => WeightFormat::Q4_0_16,
        }
    }

    /// Size of the stored values in bytes.
    pub fn byte_len(&self) -> usize {
        match self {
            Self::F32(v) => v.len() * 4,
            Self::F16(v) | Self::BF16(v) => v.len() * 2,
            Self::Q8_0(v) => v.len() * (2 + QK),
            Self::Q4_0(v) => v.len() * (2 + QK / 2),
            Self::Q4_1(v) => v.len() * (4 + QK / 2),
            Self::Q4_K(v) => v.len() * (4 + K_SCALE_SIZE + QK_K / 2),
            Self::Q4_0_16(v) => v.len() * (2 + QK16 / 2),
        }
    }
}

/// Feeds `values` to `quantize` block by block, converting each block to f32
/// with `to_f32`. Only one block of `N` values is ever expanded at a time.
fn quantize_blocks<T: Copy, B, const N: usize>(
    values: &[T],
    to_f32: impl Fn(T) -> f32,
    quantize: impl Fn(&[f32; N]) -> B,
) -> Vec<B> {
    let mut buf = [0f32; N];
    values
        .as_chunks::<N>()
        .0
        .iter()
        .map(|chunk| {
            for (b, &v) in buf.iter_mut().zip(chunk) {
                *b = to_f32(v);
            }
            quantize(&buf)
        })
        .collect()
}

/// Converts values given as f32 into `format`.
///
/// Block formats need a length multiple of [`QK`]; [`HostWeight`] checks
/// that each row is.
fn convert<T: Copy>(
    values: &[T],
    to_f32: impl Fn(T) -> f32 + Copy,
    format: WeightFormat,
) -> WeightData {
    match format {
        WeightFormat::F32 => WeightData::F32(values.iter().map(|&v| to_f32(v)).collect()),
        WeightFormat::F16 => WeightData::F16(
            values
                .iter()
                .map(|&v| f16::from_f32(to_f32(v)).to_bits())
                .collect(),
        ),
        WeightFormat::BF16 => WeightData::BF16(
            values
                .iter()
                .map(|&v| bf16::from_f32(to_f32(v)).to_bits())
                .collect(),
        ),
        WeightFormat::Q8_0 => {
            WeightData::Q8_0(quantize_blocks(values, to_f32, BlockQ8_0::quantize))
        }
        WeightFormat::Q4_0 => {
            WeightData::Q4_0(quantize_blocks(values, to_f32, BlockQ4_0::quantize))
        }
        WeightFormat::Q4_1 => {
            WeightData::Q4_1(quantize_blocks(values, to_f32, BlockQ4_1::quantize))
        }
        WeightFormat::Q4_K => WeightData::Q4_K(quantize_blocks(values, to_f32, BlockQ4K::quantize)),
        WeightFormat::Q4_0_16 => {
            WeightData::Q4_0_16(quantize_blocks(values, to_f32, BlockQ4_0x16::quantize))
        }
    }
}

/// Converts f32 values to `format`. Block formats need `values.len()` to be a
/// multiple of their [`WeightFormat::block_size`].
pub fn quantize_from_f32(values: &[f32], format: WeightFormat) -> Result<WeightData> {
    check_blocks(values.len(), format)?;
    Ok(convert(values, |v| v, format))
}

/// Converts bfloat16 values (raw bits) to `format`.
pub fn quantize_from_bf16(bits: &[u16], format: WeightFormat) -> Result<WeightData> {
    check_blocks(bits.len(), format)?;
    if format == WeightFormat::BF16 {
        return Ok(WeightData::BF16(bits.to_vec()));
    }
    Ok(convert(bits, bf16_to_f32, format))
}

/// Converts f16 values (raw bits) to `format`.
pub fn quantize_from_f16(bits: &[u16], format: WeightFormat) -> Result<WeightData> {
    check_blocks(bits.len(), format)?;
    if format == WeightFormat::F16 {
        return Ok(WeightData::F16(bits.to_vec()));
    }
    Ok(convert(bits, f16_to_f32, format))
}

fn check_blocks(len: usize, format: WeightFormat) -> Result<()> {
    let block = format.block_size();
    if !len.is_multiple_of(block) {
        return Err(Error::Quantization {
            name: String::new(),
            reason: format!("{len} values is not a multiple of the {block}-value block size"),
        });
    }
    Ok(())
}

/// Expands stored values back to f32.
pub fn dequantize(data: &WeightData) -> Vec<f32> {
    match data {
        WeightData::F32(v) => v.clone(),
        WeightData::F16(v) => v.iter().map(|&b| f16_to_f32(b)).collect(),
        WeightData::BF16(v) => v.iter().map(|&b| bf16_to_f32(b)).collect(),
        WeightData::Q8_0(blocks) => dequantize_blocks(blocks, BlockQ8_0::dequantize),
        WeightData::Q4_0(blocks) => dequantize_blocks(blocks, BlockQ4_0::dequantize),
        WeightData::Q4_1(blocks) => dequantize_blocks(blocks, BlockQ4_1::dequantize),
        WeightData::Q4_K(blocks) => dequantize_blocks(blocks, BlockQ4K::dequantize),
        WeightData::Q4_0_16(blocks) => dequantize_blocks(blocks, BlockQ4_0x16::dequantize),
    }
}

fn dequantize_blocks<B, const N: usize>(blocks: &[B], f: impl Fn(&B, &mut [f32; N])) -> Vec<f32> {
    let mut out = vec![0f32; blocks.len() * N];
    for (block, chunk) in blocks.iter().zip(out.as_chunks_mut::<N>().0) {
        f(block, chunk);
    }
    out
}

/// Decodes little-endian raw tensor bytes of `dtype` into f32.
pub fn bytes_to_f32(dtype: Dtype, bytes: &[u8]) -> Result<Vec<f32>> {
    Ok(match dtype {
        Dtype::F32 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect(),
        Dtype::BF16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| bf16_to_f32(u16::from_le_bytes(*b)))
            .collect(),
        Dtype::F16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| f16_to_f32(u16::from_le_bytes(*b)))
            .collect(),
        Dtype::F64 => bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| f64::from_le_bytes(*b) as f32)
            .collect(),
        block if block.is_block_quantized() => crate::ggml::dequantize(block, bytes)?,
        other => {
            return Err(Error::Unsupported(format!(
                "tensor dtype {other:?} cannot be read as floats"
            )));
        }
    })
}

fn bytes_to_u16(bytes: &[u8]) -> Vec<u16> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| u16::from_le_bytes(*b))
        .collect()
}

/// A weight matrix in host memory, ready to be handed to a backend.
///
/// Matrices are row-major `[rows, cols]`; for a linear layer `y = x·Wᵀ`,
/// `rows` is the output size and `cols` the input size, as stored by
/// PyTorch. Quantization blocks run along rows, so block formats need
/// `cols` to be a whole number of blocks (see [`WeightFormat::for_cols`]
/// for the fallbacks).
#[derive(Debug, Clone, PartialEq)]
pub struct HostWeight {
    /// Output dimension.
    pub rows: usize,
    /// Input dimension.
    pub cols: usize,
    /// The values.
    pub data: WeightData,
}

impl HostWeight {
    /// Converts a raw tensor (safetensors values, or ggml blocks for the
    /// block dtypes) to `format`. Blocks already in `format` (a `Q8_0`
    /// tensor loaded as `Q8_0`) are kept bit for bit.
    ///
    /// `shape` is collapsed to `[shape[0], product(rest)]` (a 1-D tensor
    /// becomes a single row). When `format` is block-quantized but `cols` is
    /// not a whole number of blocks, the weight falls back to another format
    /// ([`WeightFormat::for_cols`]) rather than failing; see
    /// [`HostWeight::format`] for what was actually stored.
    pub fn from_raw(
        name: &str,
        dtype: Dtype,
        shape: &[usize],
        bytes: &[u8],
        format: WeightFormat,
    ) -> Result<Self> {
        let (rows, cols) = match shape {
            [] => (1, 1),
            [n] => (1, *n),
            [r, rest @ ..] => (*r, rest.iter().product()),
        };
        let format = format.for_cols(cols);
        let expected = dtype.bytes_for(rows * cols, cols);
        if expected != Some(bytes.len()) {
            return Err(Error::Quantization {
                name: name.to_owned(),
                reason: match expected {
                    Some(expected) => format!(
                        "expected {expected} bytes for shape {shape:?}, got {}",
                        bytes.len()
                    ),
                    None => format!("rows of {cols} values are not whole {dtype:?} blocks"),
                },
            });
        }
        let data = match dtype {
            Dtype::BF16 => quantize_from_bf16(&bytes_to_u16(bytes), format),
            Dtype::F16 => quantize_from_f16(&bytes_to_u16(bytes), format),
            // Pre-quantized blocks in the requested format load as they
            // are; other formats go through f32.
            block if block.is_block_quantized() => {
                match crate::ggml::decode(block, bytes)?.filter(|d| d.format() == format) {
                    Some(data) => Ok(data),
                    None => quantize_from_f32(&bytes_to_f32(dtype, bytes)?, format),
                }
            }
            _ => quantize_from_f32(&bytes_to_f32(dtype, bytes)?, format),
        }
        .map_err(|e| Error::Quantization {
            name: name.to_owned(),
            reason: e.to_string(),
        })?;
        Ok(Self { rows, cols, data })
    }

    /// Builds a weight from f32 values.
    pub fn from_f32(
        rows: usize,
        cols: usize,
        values: &[f32],
        format: WeightFormat,
    ) -> Result<Self> {
        if values.len() != rows * cols {
            return Err(Error::Quantization {
                name: String::new(),
                reason: format!("{} values do not fill a {rows}x{cols} matrix", values.len()),
            });
        }
        let format = format.for_cols(cols);
        Ok(Self {
            rows,
            cols,
            data: quantize_from_f32(values, format)?,
        })
    }

    /// Stacks matrices with the same columns and format into one, rows of
    /// `parts[0]` first (e.g. query, key and value projections fused into a
    /// single matrix). Values are moved, not converted.
    pub fn concat_rows(parts: Vec<HostWeight>) -> Result<Self> {
        let mismatch = |reason: String| Error::Quantization {
            name: String::new(),
            reason,
        };
        let Some(first) = parts.first() else {
            return Err(mismatch("no matrix to concatenate".to_owned()));
        };
        let (cols, format) = (first.cols, first.format());
        if let Some(p) = parts
            .iter()
            .find(|p| p.cols != cols || p.format() != format)
        {
            return Err(mismatch(format!(
                "cannot stack a {}x{} {} matrix under {cols}-column {format} rows",
                p.rows,
                p.cols,
                p.format()
            )));
        }
        let rows = parts.iter().map(|p| p.rows).sum();
        let mut parts = parts.into_iter().map(|p| p.data);
        let Some(mut data) = parts.next() else {
            return Err(mismatch("no matrix to concatenate".to_owned()));
        };
        for part in parts {
            match (&mut data, part) {
                (WeightData::F32(a), WeightData::F32(b)) => a.extend(b),
                (WeightData::F16(a), WeightData::F16(b))
                | (WeightData::BF16(a), WeightData::BF16(b)) => a.extend(b),
                (WeightData::Q8_0(a), WeightData::Q8_0(b)) => a.extend(b),
                (WeightData::Q4_0(a), WeightData::Q4_0(b)) => a.extend(b),
                (WeightData::Q4_1(a), WeightData::Q4_1(b)) => a.extend(b),
                (WeightData::Q4_K(a), WeightData::Q4_K(b)) => a.extend(b),
                (WeightData::Q4_0_16(a), WeightData::Q4_0_16(b)) => a.extend(b),
                _ => unreachable!("formats checked above"),
            }
        }
        Ok(Self { rows, cols, data })
    }

    /// A matrix made of rows `rows` of this one, in that order (e.g. to
    /// de-interleave a projection whose output rows alternate between two
    /// roles). Values are copied, not converted.
    pub fn gather_rows(&self, rows: &[usize]) -> Result<Self> {
        if let Some(&bad) = rows.iter().find(|&&r| r >= self.rows) {
            return Err(Error::Quantization {
                name: String::new(),
                reason: format!("row {bad} of a {}-row matrix", self.rows),
            });
        }
        fn pick<T: Copy>(values: &[T], total: usize, rows: &[usize]) -> Vec<T> {
            let per_row = values.len() / total.max(1);
            rows.iter()
                .flat_map(|&r| values[r * per_row..(r + 1) * per_row].iter().copied())
                .collect()
        }
        let n = self.rows;
        let data = match &self.data {
            WeightData::F32(v) => WeightData::F32(pick(v, n, rows)),
            WeightData::F16(v) => WeightData::F16(pick(v, n, rows)),
            WeightData::BF16(v) => WeightData::BF16(pick(v, n, rows)),
            WeightData::Q8_0(v) => WeightData::Q8_0(pick(v, n, rows)),
            WeightData::Q4_0(v) => WeightData::Q4_0(pick(v, n, rows)),
            WeightData::Q4_1(v) => WeightData::Q4_1(pick(v, n, rows)),
            WeightData::Q4_K(v) => WeightData::Q4_K(pick(v, n, rows)),
            WeightData::Q4_0_16(v) => WeightData::Q4_0_16(pick(v, n, rows)),
        };
        Ok(Self {
            rows: rows.len(),
            cols: self.cols,
            data,
        })
    }

    /// The storage format.
    pub fn format(&self) -> WeightFormat {
        self.data.format()
    }

    /// All values as f32.
    pub fn dequantize(&self) -> Vec<f32> {
        dequantize(&self.data)
    }

    /// Writes row `row` as f32 into `out` (`out.len() == cols`).
    ///
    /// # Panics
    ///
    /// If `row >= rows` or `out` has the wrong length.
    pub fn dequantize_row(&self, row: usize, out: &mut [f32]) {
        dequantize_row(&self.data, self.cols, row, out);
    }
}

/// Writes row `row` of a `[_, cols]` matrix as f32 into `out`.
///
/// # Panics
///
/// If the row is out of range or `out.len() != cols`.
pub fn dequantize_row(data: &WeightData, cols: usize, row: usize, out: &mut [f32]) {
    assert_eq!(out.len(), cols, "output row has the wrong length");
    let start = row * cols;
    match data {
        WeightData::F32(v) => out.copy_from_slice(&v[start..start + cols]),
        WeightData::F16(v) => {
            for (o, &b) in out.iter_mut().zip(&v[start..start + cols]) {
                *o = f16_to_f32(b);
            }
        }
        WeightData::BF16(v) => {
            for (o, &b) in out.iter_mut().zip(&v[start..start + cols]) {
                *o = bf16_to_f32(b);
            }
        }
        WeightData::Q8_0(blocks) => {
            dequantize_row_blocks(blocks, cols, row, out, BlockQ8_0::dequantize);
        }
        WeightData::Q4_0(blocks) => {
            dequantize_row_blocks(blocks, cols, row, out, BlockQ4_0::dequantize);
        }
        WeightData::Q4_1(blocks) => {
            dequantize_row_blocks(blocks, cols, row, out, BlockQ4_1::dequantize);
        }
        WeightData::Q4_K(blocks) => {
            dequantize_row_blocks(blocks, cols, row, out, BlockQ4K::dequantize);
        }
        WeightData::Q4_0_16(blocks) => {
            dequantize_row_blocks(blocks, cols, row, out, BlockQ4_0x16::dequantize);
        }
    }
}

fn dequantize_row_blocks<B, const N: usize>(
    blocks: &[B],
    cols: usize,
    row: usize,
    out: &mut [f32],
    f: impl Fn(&B, &mut [f32; N]),
) {
    let per_row = cols / N;
    for (block, chunk) in blocks[row * per_row..(row + 1) * per_row]
        .iter()
        .zip(out.as_chunks_mut::<N>().0)
    {
        f(block, chunk);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic pseudo-random values in [-scale, scale].
    fn values(n: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut state = seed;
        (0..n)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let unit = (state >> 40) as f32 / (1u64 << 24) as f32;
                (unit * 2.0 - 1.0) * scale
            })
            .collect()
    }

    fn block_amax(x: &[f32]) -> f32 {
        x.iter().fold(0f32, |m, v| m.max(v.abs()))
    }

    #[test]
    fn q8_round_trip_error_is_bounded() {
        let x = values(QK * 64, 1, 3.0);
        let data = quantize_from_f32(&x, WeightFormat::Q8_0).unwrap();
        let y = dequantize(&data);
        for (bx, by) in x.chunks(QK).zip(y.chunks(QK)) {
            let amax = block_amax(bx);
            // Half a step, plus the f16 rounding of the scale (|q| <= 127).
            let bound = amax / 127.0 * 0.5 + amax * 2f32.powi(-10);
            for (a, b) in bx.iter().zip(by) {
                assert!((a - b).abs() <= bound, "{a} vs {b} (bound {bound})");
            }
        }
    }

    #[test]
    fn q4_round_trip_error_is_bounded() {
        let x = values(QK * 64, 2, 0.5);
        let data = quantize_from_f32(&x, WeightFormat::Q4_0).unwrap();
        let y = dequantize(&data);
        for (bx, by) in x.chunks(QK).zip(y.chunks(QK)) {
            let step = block_amax(bx) / 8.0;
            // Rounding costs half a step; the side opposite to the extreme
            // value saturates at 7 steps instead of 8, costing at most one;
            // the f16 scale adds up to 8 * 2^-11 relative.
            let bound = step * (1.0 + 2f32.powi(-7));
            for (a, b) in bx.iter().zip(by) {
                assert!((a - b).abs() <= bound, "{a} vs {b} (bound {bound})");
            }
        }
    }

    #[test]
    fn q4_extreme_value_is_exact_up_to_scale_rounding() {
        let mut x = [0.1f32; QK];
        x[5] = -2.0;
        let block = BlockQ4_0::quantize(&x);
        let mut y = [0f32; QK];
        block.dequantize(&mut y);
        assert!((y[5] + 2.0).abs() < 2e-3);
        // Nibble layout: value 5 lives in the low nibble of byte 5.
        assert_eq!(block.qs[5] & 0x0f, 0);
    }

    #[test]
    fn zero_blocks_stay_zero() {
        for format in [
            WeightFormat::Q8_0,
            WeightFormat::Q4_0,
            WeightFormat::Q4_1,
            WeightFormat::Q4_K,
            WeightFormat::Q4_0_16,
        ] {
            let data = quantize_from_f32(&[0.0; QK_K], format).unwrap();
            assert!(dequantize(&data).iter().all(|&v| v == 0.0), "{format}");
        }
    }

    #[test]
    fn q4_1_round_trip_error_is_bounded() {
        // Offset values: the asymmetric range matters.
        let x: Vec<f32> = values(QK * 64, 7, 0.5).iter().map(|v| v + 0.3).collect();
        let y = dequantize(&quantize_from_f32(&x, WeightFormat::Q4_1).unwrap());
        for (bx, by) in x.chunks(QK).zip(y.chunks(QK)) {
            let (lo, hi) = bx
                .iter()
                .fold((f32::MAX, f32::MIN), |(a, b), &v| (a.min(v), b.max(v)));
            // Half a step, plus the f16 rounding of the scale and minimum.
            let step = (hi - lo) / 15.0;
            let bound = step * (0.5 + 15.0 * 2f32.powi(-11)) + lo.abs() * 2f32.powi(-11);
            for (a, b) in bx.iter().zip(by) {
                assert!((a - b).abs() <= bound * 1.01, "{a} vs {b} (bound {bound})");
            }
        }
    }

    #[test]
    fn q4_k_round_trip_beats_q4_0() {
        // Sub-blocks of very different magnitudes: per-sub-block scales and
        // minimums must adapt to each.
        let mut x = values(QK_K * 16, 8, 1.0);
        for (i, v) in x.iter_mut().enumerate() {
            *v *= 1.0 + (i / QK % 8) as f32 + 0.25 * ((i / QK_K) as f32);
            *v += 0.1;
        }
        let rms = |format| {
            let y = dequantize(&quantize_from_f32(&x, format).unwrap());
            let se: f32 = x.iter().zip(&y).map(|(a, b)| (a - b) * (a - b)).sum();
            (se / x.len() as f32).sqrt()
        };
        let (q4_0, q4_1, q4_k, q4_0_16) = (
            rms(WeightFormat::Q4_0),
            rms(WeightFormat::Q4_1),
            rms(WeightFormat::Q4_K),
            rms(WeightFormat::Q4_0_16),
        );
        assert!(
            q4_k < q4_0 && q4_1 < q4_0 && q4_0_16 < q4_0,
            "q4_0 {q4_0}, q4_1 {q4_1}, q4_k {q4_k}, q4_0_16 {q4_0_16}"
        );
        // Every value is within a fraction of its sub-block's range.
        let y = dequantize(&quantize_from_f32(&x, WeightFormat::Q4_K).unwrap());
        for (bx, by) in x.chunks(QK).zip(y.chunks(QK)) {
            let range = bx.iter().fold(0f32, |m, v| m.max(v.abs())) * 2.0;
            for (a, b) in bx.iter().zip(by) {
                assert!((a - b).abs() <= range / 15.0, "{a} vs {b}");
            }
        }
    }

    #[test]
    fn q4_k_layout_matches_ggml() {
        // Sub-block j holds the constant j - 3.5 (scales and minimums both
        // non-trivial): after dequantization every value is exact up to the
        // 6-bit scale grid, and the nibble layout puts sub-block 1 in the
        // high nibbles of bytes 0..32.
        let x: [f32; QK_K] = std::array::from_fn(|i| (i / QK) as f32 - 3.5 + (i % 2) as f32);
        let block = BlockQ4K::quantize(&x);
        let mut y = [0f32; QK_K];
        block.dequantize(&mut y);
        for (a, b) in x.iter().zip(&y) {
            assert!((a - b).abs() < 0.2, "{a} vs {b}");
        }
        let lo = |i: usize| block.qs[i] & 0x0f;
        let hi = |i: usize| block.qs[i] >> 4;
        // Within sub-block 0 (low nibbles of bytes 0..32), odd positions are
        // larger; same for sub-block 1 (high nibbles).
        assert!(lo(1) > lo(0) && hi(1) > hi(0));
        // ggml's rounding helper rounds ties to even.
        assert_eq!(
            [
                nearest_int(0.5),
                nearest_int(1.5),
                nearest_int(-0.5),
                nearest_int(2.4)
            ],
            [0, 2, 0, 2]
        );
    }

    #[test]
    fn q4_k_falls_back_by_row_width() {
        assert_eq!(WeightFormat::Q4_K.for_cols(512), WeightFormat::Q4_K);
        assert_eq!(WeightFormat::Q4_K.for_cols(576), WeightFormat::Q4_1);
        assert_eq!(WeightFormat::Q4_K.for_cols(40), WeightFormat::F32);
        assert_eq!(WeightFormat::Q8_0.for_cols(576), WeightFormat::Q8_0);
        let x = values(2 * 576, 9, 1.0);
        let w = HostWeight::from_f32(2, 576, &x, WeightFormat::Q4_K).unwrap();
        assert_eq!(w.format(), WeightFormat::Q4_1);
        let x = values(3 * 512, 10, 1.0);
        let w = HostWeight::from_f32(3, 512, &x, WeightFormat::Q4_K).unwrap();
        assert_eq!(w.format(), WeightFormat::Q4_K);
        let mut row = vec![0f32; 512];
        w.dequantize_row(2, &mut row);
        assert_eq!(row, w.dequantize()[1024..]);
    }

    #[test]
    fn float_formats_round_trip() {
        let x = values(256, 3, 10.0);
        let f32_data = quantize_from_f32(&x, WeightFormat::F32).unwrap();
        assert_eq!(dequantize(&f32_data), x);
        for format in [WeightFormat::F16, WeightFormat::BF16] {
            let y = dequantize(&quantize_from_f32(&x, format).unwrap());
            let rel = if format == WeightFormat::F16 {
                2f32.powi(-11)
            } else {
                2f32.powi(-8)
            };
            for (a, b) in x.iter().zip(&y) {
                assert!(
                    (a - b).abs() <= a.abs() * rel + 1e-7,
                    "{format}: {a} vs {b}"
                );
            }
        }
    }

    #[test]
    fn bf16_source_matches_f32_source() {
        let x: Vec<f32> = values(QK * 8, 4, 1.0)
            .into_iter()
            .map(|v| bf16::from_f32(v).to_f32())
            .collect();
        let bits: Vec<u16> = x.iter().map(|&v| bf16::from_f32(v).to_bits()).collect();
        for format in WeightFormat::ALL {
            assert_eq!(
                quantize_from_bf16(&bits, format).unwrap(),
                quantize_from_f32(&x, format).unwrap(),
                "{format}"
            );
        }
        // BF16 to BF16 is a plain copy.
        assert_eq!(
            quantize_from_bf16(&bits, WeightFormat::BF16).unwrap(),
            WeightData::BF16(bits)
        );
    }

    #[test]
    fn f16_source_converts() {
        let x = values(QK, 5, 1.0);
        let bits: Vec<u16> = x.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
        let back = dequantize(&quantize_from_f16(&bits, WeightFormat::F32).unwrap());
        for (a, b) in x.iter().zip(&back) {
            assert!((a - b).abs() < 1e-3);
        }
    }

    #[test]
    fn block_formats_need_whole_blocks() {
        assert!(quantize_from_f32(&[1.0; 33], WeightFormat::Q8_0).is_err());
        assert!(quantize_from_f32(&[1.0; 33], WeightFormat::F16).is_ok());
    }

    #[test]
    fn host_weight_rows_and_fallback() {
        let x = values(4 * 64, 6, 1.0);
        let w = HostWeight::from_f32(4, 64, &x, WeightFormat::Q8_0).unwrap();
        assert_eq!(w.format(), WeightFormat::Q8_0);
        let full = w.dequantize();
        let mut row = vec![0f32; 64];
        w.dequantize_row(2, &mut row);
        assert_eq!(row, full[128..192]);

        // 48 columns is not a whole number of blocks: stored as F32.
        let odd = HostWeight::from_f32(2, 48, &x[..96], WeightFormat::Q4_0).unwrap();
        assert_eq!(odd.format(), WeightFormat::F32);
    }

    #[test]
    fn concatenated_rows_dequantize_like_the_parts() {
        let a = HostWeight::from_f32(2, 64, &values(128, 11, 1.0), WeightFormat::Q8_0).unwrap();
        let b = HostWeight::from_f32(3, 64, &values(192, 12, 1.0), WeightFormat::Q8_0).unwrap();
        let mut expected = a.dequantize();
        expected.extend(b.dequantize());
        let ab = HostWeight::concat_rows(vec![a.clone(), b]).unwrap();
        assert_eq!((ab.rows, ab.cols), (5, 64));
        assert_eq!(ab.dequantize(), expected);
        let other = HostWeight::from_f32(1, 64, &values(64, 13, 1.0), WeightFormat::F32).unwrap();
        assert!(HostWeight::concat_rows(vec![a, other]).is_err());
        assert!(HostWeight::concat_rows(Vec::new()).is_err());
    }

    #[test]
    fn gathered_rows_dequantize_like_the_originals() {
        for format in [
            WeightFormat::F32,
            WeightFormat::BF16,
            WeightFormat::Q8_0,
            WeightFormat::Q4_K,
        ] {
            let w = HostWeight::from_f32(4, 256, &values(1024, 21, 1.0), format).unwrap();
            let full = w.dequantize();
            let picked = w.gather_rows(&[3, 0, 3]).unwrap();
            assert_eq!((picked.rows, picked.cols), (3, 256));
            assert_eq!(picked.format(), w.format());
            let mut expected = full[768..].to_vec();
            expected.extend_from_slice(&full[..256]);
            expected.extend_from_slice(&full[768..]);
            assert_eq!(picked.dequantize(), expected, "{format}");
        }
        let w = HostWeight::from_f32(2, 32, &values(64, 22, 1.0), WeightFormat::F32).unwrap();
        assert!(w.gather_rows(&[2]).is_err());
    }

    #[test]
    fn host_weight_from_raw_bf16() {
        let x = [1.0f32, -2.0, 0.5, 4.0];
        let bytes: Vec<u8> = x
            .iter()
            .flat_map(|&v| bf16::from_f32(v).to_bits().to_le_bytes())
            .collect();
        let w =
            HostWeight::from_raw("t", Dtype::BF16, &[2, 1, 2], &bytes, WeightFormat::F32).unwrap();
        assert_eq!((w.rows, w.cols), (2, 2));
        assert_eq!(w.dequantize(), x);
        assert!(HostWeight::from_raw("t", Dtype::BF16, &[3], &bytes, WeightFormat::F32).is_err());
    }

    #[test]
    fn parses_format_names() {
        assert_eq!("q8".parse::<WeightFormat>().unwrap(), WeightFormat::Q8_0);
        assert_eq!("Q4_0".parse::<WeightFormat>().unwrap(), WeightFormat::Q4_0);
        assert_eq!(WeightFormat::Q4_0_16.for_cols(48), WeightFormat::Q4_0_16);
        assert_eq!(WeightFormat::Q4_0_16.for_cols(40), WeightFormat::F32);
        assert_eq!("bf16".parse::<WeightFormat>().unwrap(), WeightFormat::BF16);
        assert_eq!("q4_k".parse::<WeightFormat>().unwrap(), WeightFormat::Q4_K);
        assert_eq!("q4_1".parse::<WeightFormat>().unwrap(), WeightFormat::Q4_1);
        assert_eq!("q4".parse::<WeightFormat>().unwrap(), WeightFormat::Q4_0_16);
        assert_eq!("q4_0".parse::<WeightFormat>().unwrap(), WeightFormat::Q4_0);
        for format in WeightFormat::ALL {
            assert_eq!(format.as_str().parse::<WeightFormat>().unwrap(), format);
        }
        assert!("int3".parse::<WeightFormat>().is_err());
        assert_eq!(WeightFormat::Q8_0.to_string(), "q8_0");
    }

    #[test]
    fn decodes_raw_bytes() {
        let bytes: Vec<u8> = [1.5f32, -3.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        assert_eq!(bytes_to_f32(Dtype::F32, &bytes).unwrap(), [1.5, -3.0]);
        assert!(bytes_to_f32(Dtype::I64, &bytes).is_err());
    }
}
