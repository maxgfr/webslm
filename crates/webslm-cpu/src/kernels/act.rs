//! Quantized activations and scale conversion shared by every kernel set.

use webslm_core::quant::QK;

/// 32 activations quantized to 8 bits, the right-hand side of quantized
/// matmuls (ggml's `vec_dot_type` for Q8_0 and Q4_0).
///
/// `x ≈ qs · d` with `d = max|x| / 127` and `qs = round(x / d)` (to nearest,
/// ties to even), so `qs ∈ [-127, 127]`. Unlike ggml's `block_q8_0`, the
/// scale stays in f32, and the block carries the sum of its `qs` (Q4_0
/// kernels that multiply unsigned nibbles use it to remove the offset).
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
