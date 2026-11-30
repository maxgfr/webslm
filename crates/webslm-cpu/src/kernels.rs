//! Scalar f32 kernels.
//!
//! Written as plain loops with eight independent accumulators, which keeps
//! them portable (native and wasm32) while letting LLVM vectorize. Explicit
//! SIMD128 kernels come in a later milestone.
//!
//! # Determinism
//!
//! Every reduction has a fixed order that depends only on the operand
//! lengths: dot products accumulate lane `i % 8` in index order and combine
//! the lanes pairwise (`((0+4)+(1+5))+((2+6)+(3+7))`) before adding the tail;
//! quantized dots do the same per 32-value block, then add the blocks in
//! order; norms and softmax sum sequentially. Rust never contracts `a*b+c`
//! into an FMA, vectorization keeps per-lane order, and `exp`, `sin` and
//! `cos` come from the pure-Rust `libm` crate, so native and wasm32 builds
//! produce the same bits. Nothing here depends on thread count: threads
//! split outputs, never reductions.

use webslm_core::quant::{BlockQ4_0, BlockQ8_0, QK, bf16_to_f32, f16_to_f32};
use webslm_core::{HostWeight, WeightData};

const LANES: usize = 8;

/// Dot product of two equally long slices.
#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = [0f32; LANES];
    let (ac, ar) = a.as_chunks::<LANES>();
    let (bc, br) = b.as_chunks::<LANES>();
    for (x, y) in ac.iter().zip(bc) {
        for i in 0..LANES {
            acc[i] += x[i] * y[i];
        }
    }
    let mut tail = 0f32;
    for (x, y) in ar.iter().zip(br) {
        tail += x * y;
    }
    reduce(acc) + tail
}

/// Pairwise sum of the lanes.
#[inline]
fn reduce(acc: [f32; LANES]) -> f32 {
    ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]))
}

/// Dot product of a Q8_0 row with f32 activations, dequantizing block by
/// block.
#[inline]
fn dot_q8_0(blocks: &[BlockQ8_0], x: &[f32]) -> f32 {
    let mut total = 0f32;
    for (block, xs) in blocks.iter().zip(x.as_chunks::<QK>().0) {
        let mut acc = [0f32; LANES];
        for (q, v) in block
            .qs
            .as_chunks::<LANES>()
            .0
            .iter()
            .zip(xs.as_chunks::<LANES>().0)
        {
            for i in 0..LANES {
                acc[i] += f32::from(q[i]) * v[i];
            }
        }
        total += reduce(acc) * f16_to_f32(block.d);
    }
    total
}

/// Dot product of a Q4_0 row with f32 activations, dequantizing block by
/// block.
#[inline]
fn dot_q4_0(blocks: &[BlockQ4_0], x: &[f32]) -> f32 {
    let mut total = 0f32;
    for (block, xs) in blocks.iter().zip(x.as_chunks::<QK>().0) {
        let (lo_x, hi_x) = xs.split_at(QK / 2);
        let mut acc = [0f32; LANES];
        for (j, &q) in block.qs.iter().enumerate() {
            let lo = f32::from(i16::from(q & 0x0f) - 8);
            let hi = f32::from(i16::from(q >> 4) - 8);
            acc[j % LANES] += lo * lo_x[j] + hi * hi_x[j];
        }
        total += reduce(acc) * f16_to_f32(block.d);
    }
    total
}

/// Writes row `row` of `w` as f32 into `out`.
fn row_to_f32(w: &HostWeight, row: usize, out: &mut [f32]) {
    w.dequantize_row(row, out);
}

/// `y = x · Wᵀ`, `x: [m, k]`, `w: [n, k]`, `y: [m, n]`.
///
/// The decode case (`m == 1`) dots every weight row directly against `x`,
/// dequantizing quantized blocks on the fly. For prefill, each weight row is
/// expanded once into a `k`-float scratch buffer and reused for all `m`
/// activation rows; the full f32 matrix is never materialized.
///
/// Weight rows are split across threads on native targets (see
/// [`crate::parallel`]); every output is the same single dot product
/// whatever the thread count, so the result does not depend on it.
pub fn matmul(x: &[f32], m: usize, w: &HostWeight) -> Vec<f32> {
    let (n, k) = (w.rows, w.cols);
    if m == 1 {
        let mut y = vec![0f32; n];
        crate::parallel::for_each_chunk(&mut y, 1, k, |first, out| {
            weight_rows_times_x(x, 1, w, first, out);
        });
        return y;
    }
    // Transposed result `[n, m]`: one weight row's outputs are contiguous,
    // so threads own disjoint ranges of weight rows.
    let mut yt = vec![0f32; n * m];
    crate::parallel::for_each_chunk(&mut yt, m, m * k, |first, out| {
        weight_rows_times_x(x, m, w, first, out);
    });
    let mut y = vec![0f32; m * n];
    for (j, col) in yt.chunks_exact(m).enumerate() {
        for (i, &v) in col.iter().enumerate() {
            y[i * n + j] = v;
        }
    }
    y
}

/// Computes weight rows `first..first + out.len() / m` against the `m`
/// activation rows of `x`, writing `out[(j - first) * m + i] = x_i · w_j`.
fn weight_rows_times_x(x: &[f32], m: usize, w: &HostWeight, first: usize, out: &mut [f32]) {
    let k = w.cols;
    let rows = out.len() / m;
    let range = first..first + rows;
    let x_rows: Vec<&[f32]> = x.chunks_exact(k).collect();
    match &w.data {
        WeightData::F32(values) => {
            for (wrow, o) in values[range.start * k..range.end * k]
                .chunks_exact(k)
                .zip(out.chunks_exact_mut(m))
            {
                for (xrow, y) in x_rows.iter().zip(o) {
                    *y = dot(xrow, wrow);
                }
            }
        }
        WeightData::Q8_0(blocks) if m == 1 => {
            let per_row = k / QK;
            for (wrow, y) in blocks[range.start * per_row..range.end * per_row]
                .chunks_exact(per_row)
                .zip(out.iter_mut())
            {
                *y = dot_q8_0(wrow, x);
            }
        }
        WeightData::Q4_0(blocks) if m == 1 => {
            let per_row = k / QK;
            for (wrow, y) in blocks[range.start * per_row..range.end * per_row]
                .chunks_exact(per_row)
                .zip(out.iter_mut())
            {
                *y = dot_q4_0(wrow, x);
            }
        }
        WeightData::F16(bits) | WeightData::BF16(bits) if m == 1 => {
            let to_f32 = if matches!(w.data, WeightData::F16(_)) {
                f16_to_f32
            } else {
                bf16_to_f32
            };
            let mut scratch = vec![0f32; k];
            for (wrow, y) in bits[range.start * k..range.end * k]
                .chunks_exact(k)
                .zip(out.iter_mut())
            {
                for (s, &b) in scratch.iter_mut().zip(wrow) {
                    *s = to_f32(b);
                }
                *y = dot(&scratch, x);
            }
        }
        _ => {
            let mut scratch = vec![0f32; k];
            for (j, o) in range.zip(out.chunks_exact_mut(m)) {
                row_to_f32(w, j, &mut scratch);
                for (xrow, y) in x_rows.iter().zip(o) {
                    *y = dot(xrow, &scratch);
                }
            }
        }
    }
}

/// `x * sigmoid(x)`.
#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + libm::expf(-x))
}

/// In-place softmax of one row.
pub fn softmax_in_place(row: &mut [f32]) {
    let max = row.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
    let mut total = 0f32;
    for v in row.iter_mut() {
        *v = libm::expf(*v - max);
        total += *v;
    }
    let inv = 1.0 / total;
    for v in row.iter_mut() {
        *v *= inv;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use webslm_core::WeightFormat;

    #[test]
    fn dot_matches_naive_sum() {
        let a: Vec<f32> = (0..37).map(|i| i as f32 * 0.5).collect();
        let b: Vec<f32> = (0..37).map(|i| 1.0 - i as f32 * 0.25).collect();
        let naive: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
        assert!((dot(&a, &b) - naive).abs() < 1e-3);
    }

    #[test]
    fn fused_quantized_dot_matches_dequantized_row() {
        let k = 128;
        let w: Vec<f32> = (0..2 * k)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0)
            .collect();
        let x: Vec<f32> = (0..k)
            .map(|i| ((i * 13 % 29) as f32 - 14.0) / 7.0)
            .collect();
        for format in [
            WeightFormat::Q8_0,
            WeightFormat::Q4_0,
            WeightFormat::BF16,
            WeightFormat::F16,
        ] {
            let host = HostWeight::from_f32(2, k, &w, format).unwrap();
            let deq = host.dequantize();
            let fused = matmul(&x, 1, &host);
            for j in 0..2 {
                let expected = dot(&x, &deq[j * k..(j + 1) * k]);
                assert!(
                    (fused[j] - expected).abs() < 1e-4,
                    "{format}: {} vs {expected}",
                    fused[j]
                );
            }
        }
    }

    /// The single-threaded algorithm, element by element: what every thread
    /// count must reproduce bit for bit.
    fn serial_reference(x: &[f32], m: usize, w: &HostWeight) -> Vec<f32> {
        let (n, k) = (w.rows, w.cols);
        let mut y = vec![0f32; m * n];
        let mut scratch = vec![0f32; k];
        for j in 0..n {
            for i in 0..m {
                let xrow = &x[i * k..(i + 1) * k];
                y[i * n + j] = match (&w.data, m) {
                    (WeightData::F32(values), _) => dot(xrow, &values[j * k..(j + 1) * k]),
                    (WeightData::Q8_0(blocks), 1) => {
                        dot_q8_0(&blocks[j * k / QK..(j + 1) * k / QK], xrow)
                    }
                    (WeightData::Q4_0(blocks), 1) => {
                        dot_q4_0(&blocks[j * k / QK..(j + 1) * k / QK], xrow)
                    }
                    _ => {
                        row_to_f32(w, j, &mut scratch);
                        dot(xrow, &scratch)
                    }
                };
            }
        }
        y
    }

    fn bits(values: &[f32]) -> Vec<u32> {
        values.iter().map(|v| v.to_bits()).collect()
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn matmul_is_bit_identical_for_any_thread_count() {
        use webslm_ops::conformance::random;
        // Enough rows that the split really happens (several chunks per
        // thread), an odd row count, and both decode and prefill.
        let (n, k) = (1037, 256);
        let w = random(n * k, 7, 0.5);
        for format in WeightFormat::ALL {
            let host = HostWeight::from_f32(n, k, &w, format).unwrap();
            for m in [1, 2, 7] {
                let x = random(m * k, 11 + m as u64, 1.0);
                let expected = bits(&serial_reference(&x, m, &host));
                for threads in [1, 2, 3, 4, 8] {
                    let pool = rayon::ThreadPoolBuilder::new()
                        .num_threads(threads)
                        .build()
                        .unwrap();
                    let got = pool.install(|| matmul(&x, m, &host));
                    assert_eq!(bits(&got), expected, "{format}, m = {m}, {threads} threads");
                }
            }
        }
    }
}
