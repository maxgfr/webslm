//! Quantized activations and scale conversion shared by every kernel set.

use webslm_core::quant::QK;

/// 32 activations quantized to 8 bits, the right-hand side of 4-bit
/// matmuls (ggml's `vec_dot_type` for Q4_0; `Q4_0_16` reads them reordered
/// as [`BlockQ8x16`]).
///
/// `x ≈ qs · d` with `d = max|x| / 127` and `qs = round(x / d)` (to nearest,
/// ties to even), so `qs ∈ [-127, 127]`. Unlike ggml's `block_q8_0`, the
/// scale stays in f32, and the block carries the sum of its `qs` (kernels
/// that multiply unsigned nibbles use it to remove the offset, and Q4_1 and
/// Q4_K kernels to apply the block minimum).
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C)]
pub struct BlockQ8x {
    /// Scale.
    pub d: f32,
    /// `Σ qs`.
    pub sum: i32,
    /// Quantized values.
    pub qs: [i8; QK],
}

impl BlockQ8x {
    /// An all-zero block.
    pub const ZERO: Self = Self {
        d: 0.0,
        sum: 0,
        qs: [0; QK],
    };
}

/// The 32 activations of a [`BlockQ8x`], laid out for `Q4_0_16` weights.
///
/// Two consecutive `Q4_0_16` blocks of a weight row (16 values each) cover
/// one activation block. Their 8 + 8 nibble bytes, loaded as one 16-byte
/// vector, hold the weights of values `[0..8, 16..24]` in their low nibbles
/// and of values `[8..16, 24..32]` in their high nibbles, so `qs` stores the
/// values in that order: every kernel set then multiplies the masked or
/// shifted nibbles in place, with no shuffle. Kernels multiply the unsigned
/// nibbles `n = q + 8` and add `off[h] = -8 · Σ` of the values of weight
/// block `h` (values `16h..16h + 16`): `Σ q · x = Σ n · x + off[h]`.
///
/// The values are those of the 8-bit block, so `Q4_0_16` matmuls use the
/// same activation quantization as `Q4_0` ones; only the order changes.
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C)]
pub struct BlockQ8x16 {
    /// Scale.
    pub d: f32,
    /// `-8 ·` the sum of values `0..16` and of values `16..32`.
    pub off: [i32; 2],
    /// Quantized values, in the order `[0..8, 16..24, 8..16, 24..32]`.
    pub qs: [i8; QK],
}

impl BlockQ8x16 {
    /// An all-zero block.
    pub const ZERO: Self = Self {
        d: 0.0,
        off: [0; 2],
        qs: [0; QK],
    };

    /// Reorders an 8-bit block (exact: the values are only moved).
    #[inline]
    pub fn from_q8x(b: &BlockQ8x) -> Self {
        let mut qs = [0i8; QK];
        for (dst, src) in [(0, 0), (8, 16), (16, 8), (24, 24)] {
            qs[dst..dst + 8].copy_from_slice(&b.qs[src..src + 8]);
        }
        let first: i32 = b.qs[..QK / 2].iter().map(|&q| i32::from(q)).sum();
        Self {
            d: b.d,
            off: [-8 * first, -8 * (b.sum - first)],
            qs,
        }
    }
}

/// 32 activations quantized to 14 bits, the right-hand side of Q8_0
/// matmuls.
///
/// `x ≈ v · d` with `d = max|x| / 8191` and `v = round(x / d)` (to nearest,
/// ties to even), so `|v| <= 8191`. Kernels read whichever form suits
/// their instructions; all of them give the same exact `Σ w · v`:
///
/// - `v` as 16-bit integers (`i16` multiply-adds);
/// - signed 8-bit digits `v = 128 · hi + lo`, `hi ∈ [-64, 64]`, `lo ∈
///   [-64, 63]` (`sdot`, `smmla`, `vpmaddubsw`);
/// - unsigned 7-bit digits `v + 8192 = 128 · uhi + ulo`, both in
///   `[0, 127]`, for instructions that need one operand in that range
///   (wasm `relaxed_dot`), with `Σ w · v = 128 · Σ w · uhi + Σ w · ulo -
///   8192 · Σ w`.
///
/// Why more than 8 bits for Q8_0: hidden states entering the attention and
/// MLP projections have outlier channels, and an 8-bit block that contains
/// one rounds its other values coarsely. With Q8_0 weights 8-bit
/// activations double the logit error of the model (measured on SmolLM2
/// and Qwen3 against `transformers`), 14 bits leave it unchanged; with Q4_0
/// weights the weight error dominates and 8-bit activations ([`BlockQ8x`])
/// cost nothing measurable.
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C)]
pub struct BlockQ14x {
    /// Scale.
    pub d: f32,
    /// Quantized values.
    pub v: [i16; QK],
    /// Signed high digits: `floor((v + 64) / 128)`.
    pub hi: [i8; QK],
    /// Signed low digits: `v - 128 · hi`.
    pub lo: [i8; QK],
    /// Unsigned high digits: `(v + 8192) / 128`.
    pub uhi: [i8; QK],
    /// Unsigned low digits: `(v + 8192) % 128`.
    pub ulo: [i8; QK],
}

impl BlockQ14x {
    /// An all-zero block.
    pub const ZERO: Self = Self {
        d: 0.0,
        v: [0; QK],
        hi: [0; QK],
        lo: [0; QK],
        uhi: [64; QK],
        ulo: [0; QK],
    };
}

/// Largest `|v|` of a [`BlockQ14x`].
pub const Q14_MAX: f32 = 8191.0;

/// Offset of the unsigned digits of a [`BlockQ14x`].
pub const Q14_OFFSET: i32 = 8192;

/// The digits of a 14-bit value: `(hi, lo, uhi, ulo)` (see [`BlockQ14x`]).
#[inline(always)]
pub fn q14_digits(v: i32) -> (i8, i8, i8, i8) {
    let hi = (v + 64) >> 7;
    let u = v + Q14_OFFSET;
    (
        hi as i8,
        (v - 128 * hi) as i8,
        (u >> 7) as i8,
        (u & 127) as i8,
    )
}

/// f16 bits to f32, without branches: exact for every finite value
/// (normal, subnormal, zero), like `half`, and written so that SIMD kernels
/// can do the same lane by lane (shift the exponent and mantissa into
/// place, rescale by 2^112, restore the sign). Infinities and NaNs, which
/// quantization never stores as a scale, map to large finite values.
#[inline(always)]
pub fn f16_to_f32(h: u16) -> f32 {
    let h = u32::from(h);
    let magnitude = f32::from_bits((h & 0x7fff) << 13) * F16_RESCALE;
    f32::from_bits(magnitude.to_bits() | ((h & 0x8000) << 16))
}

/// `2^112`: moves an f16 exponent (bias 15) to f32's bias (127).
pub const F16_RESCALE: f32 = f32::from_bits((127 + 112) << 23);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_conversion_is_exact_for_finite_values() {
        for h in 0..=u16::MAX {
            if h & 0x7c00 == 0x7c00 {
                continue; // infinity or NaN
            }
            assert_eq!(
                f16_to_f32(h).to_bits(),
                webslm_core::quant::f16_to_f32(h).to_bits(),
                "{h:#06x}"
            );
        }
    }
}
