//! Naive scalar reference implementations of the [`Backend`](crate::Backend)
//! ops, on row-major `f32` slices.
//!
//! They favour obviousness over speed (f64 accumulation, no tiling) and are
//! the ground truth [`conformance`](crate::conformance) checks every backend
//! against.

use crate::{AttentionParams, Rope};

/// `x · Wᵀ` with `x: [m, k]` and `w: [n, k]`.
pub fn matmul(x: &[f32], w: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut y = vec![0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let s: f64 = (0..k)
                .map(|t| f64::from(x[i * k + t]) * f64::from(w[j * k + t]))
                .sum();
            y[i * n + j] = s as f32;
        }
    }
    y
}

/// RMSNorm over groups of `weight.len()` columns.
pub fn rms_norm(x: &[f32], weight: &[f32], eps: f32, unit_offset: bool) -> Vec<f32> {
    let d = weight.len();
    let mut y = vec![0f32; x.len()];
    for (xs, ys) in x.chunks(d).zip(y.chunks_mut(d)) {
        let mean = xs.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / d as f64;
        let inv = 1.0 / (mean + f64::from(eps)).sqrt();
        for ((yv, &xv), &w) in ys.iter_mut().zip(xs).zip(weight) {
            let w = if unit_offset {
                1.0 + f64::from(w)
            } else {
                f64::from(w)
            };
            *yv = (f64::from(xv) * inv * w) as f32;
        }
    }
    y
}

/// `silu(gate) * up`.
pub fn swiglu(gate: &[f32], up: &[f32]) -> Vec<f32> {
    gate.iter()
        .zip(up)
        .map(|(&g, &u)| {
            let g = f64::from(g);
            (g / (1.0 + (-g).exp()) * f64::from(u)) as f32
        })
        .collect()
}

/// Softmax of each row of width `cols`.
pub fn softmax(x: &[f32], cols: usize) -> Vec<f32> {
    let mut y = Vec::with_capacity(x.len());
    for row in x.chunks(cols) {
        let max = row
            .iter()
            .fold(f64::NEG_INFINITY, |m, &v| m.max(f64::from(v)));
        let exps: Vec<f64> = row.iter().map(|&v| (f64::from(v) - max).exp()).collect();
        let total: f64 = exps.iter().sum();
        y.extend(exps.iter().map(|e| (e / total) as f32));
    }
    y
}

/// RoPE on `[positions.len(), cols]`, heads of `rope.head_dim`.
pub fn rope(x: &[f32], cols: usize, positions: &[u32], rope: &Rope) -> Vec<f32> {
    let half = rope.rotary_dim / 2;
    let mut y = x.to_vec();
    for (row, &pos) in positions.iter().enumerate() {
        for head in 0..cols / rope.head_dim {
            let base = row * cols + head * rope.head_dim;
            for i in 0..half {
                let angle = f64::from(pos as f32 * rope.inv_freq[i]);
                let (sin, cos) = angle.sin_cos();
                let (cos, sin) = (
                    cos * f64::from(rope.attention_scaling),
                    sin * f64::from(rope.attention_scaling),
                );
                let a = f64::from(x[base + i]);
                let b = f64::from(x[base + i + half]);
                y[base + i] = (a * cos - b * sin) as f32;
                y[base + i + half] = (b * cos + a * sin) as f32;
            }
        }
    }
    y
}

/// Causal GQA attention of `q` (`[m, heads * head_dim]`) over all cached
/// keys and values (`[len, kv_heads * head_dim]`).
pub fn attention(q: &[f32], k: &[f32], v: &[f32], p: &AttentionParams) -> Vec<f32> {
    let (h, kvh, d) = (p.num_heads, p.num_kv_heads, p.head_dim);
    let m = q.len() / (h * d);
    let mut out = vec![0f32; q.len()];
    for i in 0..m {
        let pos = p.start_pos + i;
        let lo = p.sliding_window.map_or(0, |w| (pos + 1).saturating_sub(w));
        for head in 0..h {
            let kv = head / (h / kvh);
            let qrow = &q[i * h * d + head * d..][..d];
            let scores: Vec<f64> = (lo..=pos)
                .map(|j| {
                    let krow = &k[j * kvh * d + kv * d..][..d];
                    qrow.iter()
                        .zip(krow)
                        .map(|(&a, &b)| f64::from(a) * f64::from(b))
                        .sum::<f64>()
                        * f64::from(p.scale)
                })
                .collect();
            let max = scores.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));
            let exps: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
            let total: f64 = exps.iter().sum();
            for t in 0..d {
                let acc: f64 = (lo..=pos)
                    .zip(&exps)
                    .map(|(j, e)| e * f64::from(v[j * kvh * d + kv * d + t]))
                    .sum();
                out[i * h * d + head * d + t] = (acc / total) as f32;
            }
        }
    }
    out
}

/// Depthwise causal conv1d of `x` (`[m, channels]`) with `weight`
/// (`[channels, kernel]`), given the previous `kernel - 1` inputs
/// (`history`, oldest first). Returns the output and the new history.
pub fn causal_conv1d(
    x: &[f32],
    channels: usize,
    weight: &[f32],
    kernel: usize,
    bias: Option<&[f32]>,
    history: &[f32],
) -> (Vec<f32>, Vec<f32>) {
    let mut ext = history.to_vec();
    ext.extend_from_slice(x);
    let m = x.len() / channels;
    let mut y = vec![0f32; x.len()];
    for t in 0..m {
        for c in 0..channels {
            let mut acc = bias.map_or(0.0, |b| f64::from(b[c]));
            for j in 0..kernel {
                acc += f64::from(weight[c * kernel + j]) * f64::from(ext[(t + j) * channels + c]);
            }
            y[t * channels + c] = acc as f32;
        }
    }
    let keep = (kernel - 1) * channels;
    let new_history = ext[ext.len() - keep..].to_vec();
    (y, new_history)
}

/// The `k` largest values of each row of width `cols`, with their column
/// indices, sorted by decreasing value then increasing index; NaN values
/// are skipped.
pub fn top_k(x: &[f32], cols: usize, k: usize) -> Vec<Vec<(u32, f32)>> {
    if cols == 0 {
        return Vec::new();
    }
    let order = |a: &(u32, f32), b: &(u32, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
    x.chunks(cols)
        .map(|row| {
            let mut entries: Vec<(u32, f32)> = row
                .iter()
                .enumerate()
                .filter(|(_, v)| !v.is_nan())
                .map(|(i, &v)| (i as u32, v))
                .collect();
            if k == 0 {
                return Vec::new();
            }
            if k < entries.len() {
                entries.select_nth_unstable_by(k - 1, order);
                entries.truncate(k);
            }
            entries.sort_by(order);
            entries
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn top_k_orders_by_value_then_index() {
        let x = [1.0, 3.0, f32::NAN, 3.0, -1.0, 0.0];
        assert_eq!(top_k(&x, 6, 3), [vec![(1, 3.0), (3, 3.0), (0, 1.0)]]);
        assert_eq!(top_k(&x, 3, 1), [vec![(1, 3.0)], vec![(0, 3.0)]]);
        // Fewer candidates than k: every non-NaN value.
        assert_eq!(top_k(&[f32::NAN, 2.0], 2, 5), [vec![(1, 2.0)]]);
    }

    #[test]
    fn small_hand_computed_cases() {
        // [1, 2] x [[1, 0], [0, 1], [1, 1]]^T
        assert_eq!(
            matmul(&[1.0, 2.0], &[1.0, 0.0, 0.0, 1.0, 1.0, 1.0], 1, 2, 3),
            [1.0, 2.0, 3.0]
        );
        let s = softmax(&[0.0, 0.0, 1000.0, 1000.0], 2);
        assert_eq!(s, [0.5, 0.5, 0.5, 0.5]);
        let n = rms_norm(&[3.0, 4.0], &[1.0, 2.0], 0.0, false);
        let inv = 1.0 / 12.5f32.sqrt();
        assert!((n[0] - 3.0 * inv).abs() < 1e-6 && (n[1] - 8.0 * inv).abs() < 1e-6);
        assert!((swiglu(&[0.0], &[5.0])[0]).abs() < 1e-7);
    }

    #[test]
    fn rope_rotates_pairs() {
        let r = Rope {
            head_dim: 2,
            rotary_dim: 2,
            inv_freq: vec![1.0],
            attention_scaling: 1.0,
        };
        let y = rope(&[1.0, 0.0], 2, &[1], &r);
        assert!((y[0] - 1f32.cos()).abs() < 1e-6 && (y[1] - 1f32.sin()).abs() < 1e-6);
    }

    #[test]
    fn conv_uses_history() {
        // One channel, kernel [1, 10, 100]: y[t] = x[t-2] + 10 x[t-1] + 100 x[t].
        let (y, h) = causal_conv1d(&[1.0, 2.0], 1, &[1.0, 10.0, 100.0], 3, None, &[3.0, 4.0]);
        assert_eq!(y, [3.0 + 40.0 + 100.0, 4.0 + 10.0 + 200.0]);
        assert_eq!(h, [1.0, 2.0]);
    }

    #[test]
    fn attention_with_one_key_returns_its_value() {
        let p = AttentionParams {
            num_heads: 2,
            num_kv_heads: 1,
            head_dim: 2,
            scale: 1.0,
            start_pos: 0,
            sliding_window: None,
        };
        let y = attention(&[1.0, 2.0, 3.0, 4.0], &[0.5, 0.5], &[7.0, 8.0], &p);
        assert_eq!(y, [7.0, 8.0, 7.0, 8.0]);
    }
}
