//! Naive scalar reference implementations of the [`Backend`](crate::Backend)
//! ops, on row-major `f32` slices.
//!
//! They favour obviousness over speed (f64 accumulation, no tiling) and are
//! the ground truth [`conformance`](crate::conformance) checks every backend
//! against.

use crate::{
    AttentionParams, Conv2dParams, DeltaNetParams, EncoderAttentionParams, Gelu,
    LinearAttentionParams, Rope, SequenceAttentionParams, Unary,
};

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

/// RoPE on `[rows, cols]`, heads of `rope.head_dim`, with
/// `positions` laid out as described in [`Rope`] (`rows` per axis).
pub fn rope(x: &[f32], cols: usize, positions: &[u32], rope: &Rope) -> Vec<f32> {
    let half = rope.rotary_dim / 2;
    let rows = positions.len() / rope.axes();
    let mut y = x.to_vec();
    for row in 0..rows {
        for head in 0..cols / rope.head_dim {
            let base = row * cols + head * rope.head_dim;
            for i in 0..half {
                let pos = rope.position(positions, rows, row, i);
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

/// Minimum, maximum and `255 / (max - min)` (0 when all values are equal)
/// of the values of an int8 KV group (see
/// [`KvDtype::Int8`](crate::KvDtype::Int8)).
pub fn u8_range(values: impl Iterator<Item = f32>) -> (f32, f32) {
    let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
    for v in values {
        lo = lo.min(v);
        hi = hi.max(v);
    }
    if lo > hi {
        return (0.0, 0.0);
    }
    (lo, hi - lo)
}

/// The 8-bit code of `x` in a group of minimum `min` and range `range`
/// (`max - min`), as every backend computes it in f32.
pub fn u8_code(x: f32, min: f32, range: f32) -> u8 {
    if range > 0.0 {
        let inv = 255.0 / range;
        ((x - min) * inv + 0.5).floor().clamp(0.0, 255.0) as u8
    } else {
        0
    }
}

/// The value an 8-bit code stands for: `min + q · range / 255`.
pub fn u8_value(q: u8, min: f32, range: f32) -> f32 {
    min + f32::from(q) * (range / 255.0)
}

/// The ±1 sign channel `c` of a head is multiplied by before the
/// Hadamard transform of an int4 KV cache
/// ([`KvDtype::Int4`](crate::KvDtype::Int4)): bit 31 of a 32-bit hash of
/// `c`, so that every backend (WGSL has no 64-bit integers) computes it.
pub fn kv_rotation_sign(c: usize) -> f32 {
    let mut h = (c as u32).wrapping_add(1).wrapping_mul(0x9e37_79b1);
    h ^= h >> 15;
    h = h.wrapping_mul(0x85eb_ca77);
    h ^= h >> 13;
    if h & 0x8000_0000 != 0 { -1.0 } else { 1.0 }
}

/// `1 / sqrt(b)` for a rotation block of `b` channels, in f32.
pub fn kv_rotation_scale(head_dim: usize) -> f32 {
    1.0 / (crate::kv_rotation_block(head_dim) as f32).sqrt()
}

/// The unnormalized Walsh–Hadamard transform of each block of `x`, in
/// place, in the butterfly order every backend follows: stages of
/// distance 1, 2, 4..., each pair `(a, b)` becoming `(a + b, a - b)`.
fn hadamard_blocks(x: &mut [f32], block: usize) {
    for chunk in x.chunks_exact_mut(block) {
        let mut len = 1;
        while len < block {
            for i in (0..block).step_by(2 * len) {
                for j in i..i + len {
                    let (a, b) = (chunk[j], chunk[j + len]);
                    chunk[j] = a + b;
                    chunk[j + len] = a - b;
                }
            }
            len *= 2;
        }
    }
}

/// Rotates one head of an int4 KV cache (`x.len()` = `head_dim`) in
/// place: signs, Hadamard blocks, then the scale `1 / sqrt(b)`.
pub fn kv_rotate(x: &mut [f32]) {
    let d = x.len();
    for (c, v) in x.iter_mut().enumerate() {
        *v *= kv_rotation_sign(c);
    }
    hadamard_blocks(x, crate::kv_rotation_block(d));
    let scale = kv_rotation_scale(d);
    for v in x.iter_mut() {
        *v *= scale;
    }
}

/// The inverse of [`kv_rotate`]: Hadamard blocks, the scale, then the
/// signs.
pub fn kv_unrotate(x: &mut [f32]) {
    let d = x.len();
    hadamard_blocks(x, crate::kv_rotation_block(d));
    let scale = kv_rotation_scale(d);
    for (c, v) in x.iter_mut().enumerate() {
        *v = *v * scale * kv_rotation_sign(c);
    }
}

/// The f16 bits nearest `x` (round to nearest, ties to even).
pub fn f16_bits(x: f32) -> u16 {
    half::f16::from_f32(x).to_bits()
}

/// The f32 value of f16 bits.
pub fn f16_value(bits: u16) -> f32 {
    half::f16::from_bits(bits).to_f32()
}

/// Quantizes `x` (one position's channels, rotated) to 4-bit codes in
/// groups of `group` channels: appends the codes (two per byte, the even
/// channel in the low bits) and the f16 `(min, step)` pair of each group
/// (see [`KvDtype::Int4`](crate::KvDtype::Int4)).
pub fn u4_quantize_row(x: &[f32], group: usize, codes: &mut Vec<u8>, scales: &mut Vec<u16>) {
    let start = codes.len();
    codes.resize(start + x.len() / 2, 0);
    for (g, chunk) in x.chunks_exact(group).enumerate() {
        let (lo, range) = u8_range(chunk.iter().copied());
        // `range · (1 / 15)` rather than `range / 15`: a GPU multiplies
        // exactly but may divide inexactly.
        let (min, step) = (f16_bits(lo), f16_bits(range * (1.0 / 15.0)));
        scales.extend([min, step]);
        let (min, step) = (f16_value(min), f16_value(step));
        let inv = if step > 0.0 { 1.0 / step } else { 0.0 };
        for (i, &v) in chunk.iter().enumerate() {
            let q = ((v - min) * inv + 0.5).floor().clamp(0.0, 15.0) as u8;
            let c = g * group + i;
            codes[start + c / 2] |= q << (4 * (c % 2));
        }
    }
}

/// Reads back one position quantized by [`u4_quantize_row`] (`codes` and
/// `scales` of that position) into `out`, still rotated.
pub fn u4_dequantize_row(codes: &[u8], scales: &[u16], group: usize, out: &mut [f32]) {
    for (c, o) in out.iter_mut().enumerate() {
        let q = (codes[c / 2] >> (4 * (c % 2))) & 0xf;
        let (min, step) = (
            f16_value(scales[2 * (c / group)]),
            f16_value(scales[2 * (c / group) + 1]),
        );
        *o = min + f32::from(q) * step;
    }
}

/// One group of [`KV_GROUP`](crate::KV_GROUP) positions of one head of an
/// int4 KV cache, in the layout of
/// [`KvInt4Snapshot`](crate::KvInt4Snapshot).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct U4Group {
    /// Key codes, `[KV_GROUP, head_dim / 2]`.
    pub key_codes: Vec<u8>,
    /// Key `(min, step)` f16 pairs, `[KV_GROUP, head_dim / g, 2]`.
    pub key_scales: Vec<u16>,
    /// The rotated mean key, f16, `[head_dim]`.
    pub key_means: Vec<u16>,
    /// Value codes.
    pub value_codes: Vec<u8>,
    /// Value `(min, step)` f16 pairs.
    pub value_scales: Vec<u16>,
}

/// Quantizes one group of positions of one head (`keys` and `values`
/// `[KV_GROUP, d]`, as computed) into the int4 layout: the keys' mean per
/// channel (summed in position order, times `1 / KV_GROUP`), rotated and
/// rounded to f16; each key rotated minus that mean, each value rotated,
/// quantized per position ([`u4_quantize_row`]). Every backend quantizes
/// in this order.
pub fn u4_quantize_group(keys: &[f32], values: &[f32], d: usize) -> U4Group {
    let group = crate::kv_int4_channel_group(d);
    let n = keys.len() / d;
    let mut out = U4Group::default();
    let mut mean = vec![0f32; d];
    for row in keys.chunks_exact(d) {
        for (m, &x) in mean.iter_mut().zip(row) {
            *m += x;
        }
    }
    let inv = 1.0 / n as f32;
    for m in &mut mean {
        *m *= inv;
    }
    kv_rotate(&mut mean);
    out.key_means = mean.iter().map(|&m| f16_bits(m)).collect();
    let mean: Vec<f32> = out.key_means.iter().map(|&b| f16_value(b)).collect();
    let mut row = vec![0f32; d];
    for k in keys.chunks_exact(d) {
        row.copy_from_slice(k);
        kv_rotate(&mut row);
        for (x, m) in row.iter_mut().zip(&mean) {
            *x -= m;
        }
        u4_quantize_row(&row, group, &mut out.key_codes, &mut out.key_scales);
    }
    for v in values.chunks_exact(d) {
        row.copy_from_slice(v);
        kv_rotate(&mut row);
        u4_quantize_row(&row, group, &mut out.value_codes, &mut out.value_scales);
    }
    out
}

/// Key `r` of a group quantized by [`u4_quantize_group`], rotated (as
/// attention reads it with a rotated query): codes and scales of that
/// position, then the group's mean.
pub fn u4_key(codes: &[u8], scales: &[u16], means: &[u16], out: &mut [f32]) {
    let d = out.len();
    u4_dequantize_row(codes, scales, crate::kv_int4_channel_group(d), out);
    for (o, &m) in out.iter_mut().zip(means) {
        *o += f16_value(m);
    }
}

/// Value `r` of a group quantized by [`u4_quantize_group`], rotated.
pub fn u4_value(codes: &[u8], scales: &[u16], out: &mut [f32]) {
    let d = out.len();
    u4_dequantize_row(codes, scales, crate::kv_int4_channel_group(d), out);
}

/// Ground truth of an int8 or int4 KV cache
/// ([`KvDtype::Int8`](crate::KvDtype::Int8),
/// [`KvDtype::Int4`](crate::KvDtype::Int4)): the keys and values attention
/// sees, `[len, num_kv_heads * head_dim]`, quantized positions holding the
/// values their codes stand for (rotated back, for int4).
#[derive(Debug, Clone)]
pub struct KiviCache {
    num_kv_heads: usize,
    head_dim: usize,
    residual: usize,
    keys: Vec<f32>,
    values: Vec<f32>,
    quantized: usize,
    int4: bool,
}

impl KiviCache {
    /// An empty int8 cache; `residual` is rounded up to a multiple of
    /// [`KV_GROUP`](crate::KV_GROUP).
    pub fn new(num_kv_heads: usize, head_dim: usize, residual: usize) -> Self {
        Self {
            num_kv_heads,
            head_dim,
            residual: residual.next_multiple_of(crate::KV_GROUP),
            keys: Vec::new(),
            values: Vec::new(),
            quantized: 0,
            int4: false,
        }
    }

    /// An empty int4 cache ([`KvDtype::Int4`](crate::KvDtype::Int4)).
    pub fn int4(num_kv_heads: usize, head_dim: usize, residual: usize) -> Self {
        Self {
            int4: true,
            ..Self::new(num_kv_heads, head_dim, residual)
        }
    }

    fn width(&self) -> usize {
        self.num_kv_heads * self.head_dim
    }

    /// Positions held.
    pub fn len(&self) -> usize {
        self.keys.len() / self.width()
    }

    /// Whether no position is held.
    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    /// Positions held quantized (the first ones).
    pub fn quantized(&self) -> usize {
        self.quantized
    }

    /// The keys attention sees.
    pub fn keys(&self) -> &[f32] {
        &self.keys
    }

    /// The values attention sees.
    pub fn values(&self) -> &[f32] {
        &self.values
    }

    /// Appends positions, then quantizes every group followed by at least
    /// `residual` newer positions.
    pub fn append(&mut self, k: &[f32], v: &[f32]) {
        self.keys.extend_from_slice(k);
        self.values.extend_from_slice(v);
        let group = crate::KV_GROUP;
        while self.len() >= self.quantized + self.residual + group {
            self.quantize_group(self.quantized);
            self.quantized += group;
        }
    }

    /// Int8: keys per channel over the group, values per position and
    /// head. Int4: see [`u4_quantize_group`].
    fn quantize_group(&mut self, first: usize) {
        let (w, d, group) = (self.width(), self.head_dim, crate::KV_GROUP);
        if self.int4 {
            for head in 0..self.num_kv_heads {
                let gather = |x: &[f32]| -> Vec<f32> {
                    (first..first + group)
                        .flat_map(|r| x[r * w + head * d..][..d].iter().copied())
                        .collect()
                };
                let q = u4_quantize_group(&gather(&self.keys), &gather(&self.values), d);
                let (h, s) = (d / 2, 2 * d / crate::kv_int4_channel_group(d));
                let mut row = vec![0f32; d];
                for i in 0..group {
                    let at = (first + i) * w + head * d;
                    u4_key(
                        &q.key_codes[i * h..][..h],
                        &q.key_scales[i * s..][..s],
                        &q.key_means,
                        &mut row,
                    );
                    kv_unrotate(&mut row);
                    self.keys[at..at + d].copy_from_slice(&row);
                    u4_value(
                        &q.value_codes[i * h..][..h],
                        &q.value_scales[i * s..][..s],
                        &mut row,
                    );
                    kv_unrotate(&mut row);
                    self.values[at..at + d].copy_from_slice(&row);
                }
            }
            return;
        }
        for c in 0..w {
            let rows = first..first + group;
            let (min, range) = u8_range(rows.clone().map(|r| self.keys[r * w + c]));
            for r in rows {
                let x = &mut self.keys[r * w + c];
                *x = u8_value(u8_code(*x, min, range), min, range);
            }
        }
        for r in first..first + group {
            for head in self.values[r * w..][..w].chunks_exact_mut(d) {
                let (min, range) = u8_range(head.iter().copied());
                for x in head {
                    *x = u8_value(u8_code(*x, min, range), min, range);
                }
            }
        }
    }

    /// Forgets the positions from `len` on; quantized positions moving back
    /// into the residual keep their quantized values.
    pub fn truncate(&mut self, len: usize) {
        let len = len.min(self.len());
        self.keys.truncate(len * self.width());
        self.values.truncate(len * self.width());
        if len < self.quantized {
            self.quantized = len / crate::KV_GROUP * crate::KV_GROUP;
        }
    }

    /// [`Backend::kv_retain`](crate::Backend::kv_retain): gathers the rows
    /// each head keeps, then appends them to an empty cache.
    pub fn retain(&mut self, rows: &[u32]) {
        let (keys, values) = retain_rows(
            &self.keys,
            &self.values,
            self.num_kv_heads,
            self.head_dim,
            rows,
        );
        self.keys.clear();
        self.values.clear();
        self.quantized = 0;
        self.append(&keys, &values);
    }
}

/// The keys and values (`[len, num_kv_heads * head_dim]`) that
/// [`Backend::kv_retain`](crate::Backend::kv_retain) keeps: for each head,
/// its run of `rows.len() / num_kv_heads` row indices.
pub fn retain_rows(
    keys: &[f32],
    values: &[f32],
    num_kv_heads: usize,
    head_dim: usize,
    rows: &[u32],
) -> (Vec<f32>, Vec<f32>) {
    let (w, d) = (num_kv_heads * head_dim, head_dim);
    let keep = rows.len() / num_kv_heads;
    let mut k = vec![0f32; keep * w];
    let mut v = vec![0f32; keep * w];
    for (head, run) in rows
        .chunks_exact(keep.max(1))
        .enumerate()
        .take(num_kv_heads)
    {
        for (i, &row) in run.iter().enumerate() {
            let (src, dst) = (row as usize * w + head * d, i * w + head * d);
            k[dst..dst + d].copy_from_slice(&keys[src..src + d]);
            v[dst..dst + d].copy_from_slice(&values[src..src + d]);
        }
    }
    (k, v)
}

/// KeyDiff scores ([`Backend::kv_key_similarity`](crate::Backend::kv_key_similarity))
/// of `keys` (`[len, num_kv_heads * head_dim]`): `[num_kv_heads, len]`,
/// the cosine similarity of each key with its head's mean key (0 when
/// either is zero), in f64.
pub fn key_similarity(keys: &[f32], num_kv_heads: usize, head_dim: usize) -> Vec<f32> {
    let (w, d) = (num_kv_heads * head_dim, head_dim);
    let len = keys.len() / w;
    let mut out = vec![0f32; num_kv_heads * len];
    for head in 0..num_kv_heads {
        let row = |j: usize| &keys[j * w + head * d..][..d];
        let mut mean = vec![0f64; d];
        for j in 0..len {
            for (m, &x) in mean.iter_mut().zip(row(j)) {
                *m += f64::from(x);
            }
        }
        let mean_norm = mean.iter().map(|m| m * m).sum::<f64>().sqrt();
        for j in 0..len {
            let (mut dot, mut norm) = (0f64, 0f64);
            for (m, &x) in mean.iter().zip(row(j)) {
                dot += m * f64::from(x);
                norm += f64::from(x) * f64::from(x);
            }
            let denom = norm.sqrt() * mean_norm;
            out[head * len + j] = if denom > 0.0 {
                (dot / denom) as f32
            } else {
                0.0
            };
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

/// `x ⊙ sigmoid(gate)` for `x` with rows of `cols` values and `gate` with
/// rows of `gate_cols` values, each covering `cols / gate_cols` columns.
pub fn sigmoid_mul(x: &[f32], cols: usize, gate: &[f32], gate_cols: usize) -> Vec<f32> {
    let group = cols / gate_cols;
    x.iter()
        .enumerate()
        .map(|(i, &v)| {
            let g = f64::from(gate[(i / cols) * gate_cols + (i % cols) / group]);
            (f64::from(v) / (1.0 + (-g).exp())) as f32
        })
        .collect()
}

/// The Gated DeltaNet recurrence of
/// [`Backend::gated_delta_net`](crate::Backend::gated_delta_net), in f64:
/// returns the outputs (`[m, num_v_heads * v_head_dim]`) and the new state.
#[allow(clippy::too_many_arguments)]
pub fn gated_delta_net(
    qkv: &[f32],
    a: &[f32],
    b: &[f32],
    a_log: &[f32],
    dt_bias: &[f32],
    state: &[f32],
    p: &DeltaNetParams,
) -> (Vec<f32>, Vec<f32>) {
    let (nk, nv, dk, dv) = (p.num_k_heads, p.num_v_heads, p.k_head_dim, p.v_head_dim);
    let width = p.qkv_width();
    let m = qkv.len() / width;
    let silu = |x: f64| x / (1.0 + (-x).exp());
    let mut s: Vec<f64> = state.iter().map(|&v| f64::from(v)).collect();
    let mut out = vec![0f32; m * nv * dv];
    for t in 0..m {
        let row: Vec<f64> = qkv[t * width..][..width]
            .iter()
            .map(|&v| silu(f64::from(v)))
            .collect();
        let normalized = |base: usize, scale: f64| -> Vec<f64> {
            let x = &row[base..base + dk];
            let inv = 1.0 / (x.iter().map(|v| v * v).sum::<f64>() + 1e-6).sqrt();
            x.iter().map(|v| v * inv * scale).collect()
        };
        for h in 0..nv {
            let kh = h / (nv / nk);
            let q = normalized(kh * dk, 1.0 / (dk as f64).sqrt());
            let k = normalized(nk * dk + kh * dk, 1.0);
            let v = &row[2 * nk * dk + h * dv..][..dv];
            let beta = 1.0 / (1.0 + (-f64::from(b[t * nv + h])).exp());
            let x = f64::from(a[t * nv + h]) + f64::from(dt_bias[h]);
            let softplus = if x > 20.0 { x } else { x.exp().ln_1p() };
            let g = -f64::from(a_log[h]).exp() * softplus;
            let decay = g.exp();
            let sh = &mut s[h * dk * dv..][..dk * dv];
            sh.iter_mut().for_each(|v| *v *= decay);
            for j in 0..dv {
                let kv: f64 = (0..dk).map(|i| sh[i * dv + j] * k[i]).sum();
                let delta = (v[j] - kv) * beta;
                for i in 0..dk {
                    sh[i * dv + j] += k[i] * delta;
                }
                let o: f64 = (0..dk).map(|i| sh[i * dv + j] * q[i]).sum();
                out[t * nv * dv + h * dv + j] = o as f32;
            }
        }
    }
    (out, s.into_iter().map(|v| v as f32).collect())
}

/// LayerNorm of each row of width `weight.len()`, in f64.
pub fn layer_norm(x: &[f32], weight: &[f32], bias: Option<&[f32]>, eps: f32) -> Vec<f32> {
    let d = weight.len();
    let mut y = vec![0f32; x.len()];
    for (xs, ys) in x.chunks(d).zip(y.chunks_mut(d)) {
        let mean = xs.iter().map(|&v| f64::from(v)).sum::<f64>() / d as f64;
        let var = xs
            .iter()
            .map(|&v| (f64::from(v) - mean).powi(2))
            .sum::<f64>()
            / d as f64;
        let inv = 1.0 / (var + f64::from(eps)).sqrt();
        for (i, (yv, &xv)) in ys.iter_mut().zip(xs).enumerate() {
            let b = bias.map_or(0.0, |b| f64::from(b[i]));
            *yv = ((f64::from(xv) - mean) * inv * f64::from(weight[i]) + b) as f32;
        }
    }
    y
}

/// The error function in f64: its Taylor series below 2.5, the continued
/// fraction of its complement above (both far below f32 precision).
fn erf(x: f64) -> f64 {
    let a = x.abs();
    let r = if a < 2.5 {
        // erf(x) = 2/√π Σ (-1)^n x^(2n+1) / (n! (2n+1))
        let mut term = a;
        let mut sum = a;
        let x2 = a * a;
        let mut n = 0.0;
        while term.abs() > 1e-17 * sum.abs() {
            n += 1.0;
            term *= -x2 / n;
            sum += term / (2.0 * n + 1.0);
        }
        sum * 2.0 / std::f64::consts::PI.sqrt()
    } else {
        // erfc(x) = exp(-x²)/√π · 1/(x + 1/2/(x + 1/(x + 3/2/(x + ...))))
        let mut f = a;
        for k in (1..60).rev() {
            f = a + f64::from(k) / 2.0 / f;
        }
        1.0 - (-a * a).exp() / std::f64::consts::PI.sqrt() / f
    };
    if x < 0.0 { -r } else { r }
}

/// GELU of every value, in f64.
pub fn gelu(x: &[f32], kind: Gelu) -> Vec<f32> {
    x.iter()
        .map(|&v| {
            let v = f64::from(v);
            let y = match kind {
                Gelu::Erf => 0.5 * v * (1.0 + erf(v / std::f64::consts::SQRT_2)),
                Gelu::Tanh => {
                    let inner = (2.0 / std::f64::consts::PI).sqrt() * (v + 0.044715 * v * v * v);
                    0.5 * v * (1.0 + inner.tanh())
                }
            };
            y as f32
        })
        .collect()
}

/// Bidirectional multi-head attention of `q` over `k` and `v`, all
/// `[rows, heads * head_dim]` (query row `i` sees the key rows of
/// [`EncoderAttentionParams::key_range`]).
pub fn encoder_attention(q: &[f32], k: &[f32], v: &[f32], p: &EncoderAttentionParams) -> Vec<f32> {
    let (h, d) = (p.num_heads, p.head_dim);
    let width = h * d;
    let m = q.len() / width;
    let n = k.len() / width;
    let mut out = vec![0f32; q.len()];
    for i in 0..m {
        let keys = p.key_range(i, n);
        for head in 0..h {
            let qrow = &q[i * width + head * d..][..d];
            let scores: Vec<f64> = keys
                .clone()
                .map(|j| {
                    let krow = &k[j * width + head * d..][..d];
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
                let acc: f64 = exps
                    .iter()
                    .zip(keys.clone())
                    .map(|(e, j)| e * f64::from(v[j * width + head * d + t]))
                    .sum();
                out[i * width + head * d + t] = (acc / total) as f32;
            }
        }
    }
    out
}

/// Attention over a whole sequence (see
/// [`Backend::sequence_attention`](crate::Backend::sequence_attention)), in
/// f64 (the soft cap in f32, as backends apply it).
pub fn sequence_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    p: &SequenceAttentionParams,
) -> Vec<f32> {
    let (h, kvh, d) = (p.num_heads, p.num_kv_heads, p.head_dim);
    let (width, kv_width) = (h * d, kvh * d);
    let (m, n) = (q.len() / width, k.len() / kv_width);
    let group = h / kvh;
    let mut out = vec![0f32; q.len()];
    for i in 0..m {
        let end = p.key_end(i, m, n);
        for head in 0..h {
            let kv = head / group;
            let qrow = &q[i * width + head * d..][..d];
            let scores: Vec<f64> = (0..end)
                .map(|j| {
                    let krow = &k[j * kv_width + kv * d..][..d];
                    let dot = qrow
                        .iter()
                        .zip(krow)
                        .map(|(&a, &b)| f64::from(a) * f64::from(b))
                        .sum::<f64>()
                        * f64::from(p.scale);
                    f64::from(p.cap(dot as f32))
                })
                .collect();
            if scores.is_empty() {
                continue;
            }
            let max = scores.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));
            let exps: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
            let total: f64 = exps.iter().sum();
            for t in 0..d {
                let acc: f64 = exps
                    .iter()
                    .enumerate()
                    .map(|(j, e)| e * f64::from(v[j * kv_width + kv * d + t]))
                    .sum();
                out[i * width + head * d + t] = (acc / total) as f32;
            }
        }
    }
    out
}

/// Linear attention (see
/// [`Backend::linear_attention`](crate::Backend::linear_attention)), in
/// f64.
pub fn linear_attention(q: &[f32], k: &[f32], v: &[f32], p: &LinearAttentionParams) -> Vec<f32> {
    let (h, d) = (p.num_heads, p.head_dim);
    let width = h * d;
    let (m, n) = (q.len() / width, k.len() / width);
    let mut out = vec![0f32; q.len()];
    for head in 0..h {
        // State `S[a][b] = Σ_j k[j][a] v[j][b]` and `z[a] = Σ_j k[j][a]`.
        let mut state = vec![0f64; d * d];
        let mut z = vec![0f64; d];
        for j in 0..n {
            let krow = &k[j * width + head * d..][..d];
            let vrow = &v[j * width + head * d..][..d];
            for a in 0..d {
                let ka = f64::from(krow[a]);
                z[a] += ka;
                for b in 0..d {
                    state[a * d + b] += ka * f64::from(vrow[b]);
                }
            }
        }
        for i in 0..m {
            let qrow = &q[i * width + head * d..][..d];
            let den: f64 = qrow.iter().zip(&z).map(|(&a, b)| f64::from(a) * b).sum();
            let den = den + f64::from(p.eps);
            for b in 0..d {
                let num: f64 = (0..d).map(|a| f64::from(qrow[a]) * state[a * d + b]).sum();
                out[i * width + head * d + b] = (num / den) as f32;
            }
        }
    }
    out
}

/// Depthwise 2-D convolution of a channels-last image (see
/// [`Backend::depthwise_conv2d`](crate::Backend::depthwise_conv2d)), in
/// f64.
pub fn depthwise_conv2d(
    x: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    p: &Conv2dParams,
) -> Vec<f32> {
    let (oh, ow, c, k) = (p.out_height(), p.out_width(), p.in_channels, p.kernel);
    let mut y = vec![0f32; oh * ow * c];
    for oy in 0..oh {
        for ox in 0..ow {
            for ch in 0..c {
                let mut acc = bias.map_or(0.0, |b| f64::from(b[ch]));
                for ky in 0..k {
                    for kx in 0..k {
                        let iy = (oy * p.stride + ky) as isize - p.padding as isize;
                        let ix = (ox * p.stride + kx) as isize - p.padding as isize;
                        if iy < 0 || ix < 0 || iy >= p.height as isize || ix >= p.width as isize {
                            continue;
                        }
                        let px = (iy as usize * p.width + ix as usize) * c;
                        acc += f64::from(x[px + ch]) * f64::from(weight[ch * k * k + ky * k + kx]);
                    }
                }
                y[(oy * ow + ox) * c + ch] = acc as f32;
            }
        }
    }
    y
}

/// 2-D convolution of a channels-last image (see
/// [`Backend::conv2d`](crate::Backend::conv2d)), `weight` `[out, patch_len]`,
/// in f64.
pub fn conv2d(x: &[f32], weight: &[f32], bias: Option<&[f32]>, p: &Conv2dParams) -> Vec<f32> {
    let (oh, ow, cin, k) = (p.out_height(), p.out_width(), p.in_channels, p.kernel);
    let out = weight.len() / p.patch_len();
    let mut y = vec![0f32; oh * ow * out];
    for oy in 0..oh {
        for ox in 0..ow {
            for o in 0..out {
                let mut acc = bias.map_or(0.0, |b| f64::from(b[o]));
                for ky in 0..k {
                    for kx in 0..k {
                        let iy = (oy * p.stride + ky) as isize - p.padding as isize;
                        let ix = (ox * p.stride + kx) as isize - p.padding as isize;
                        if iy < 0 || ix < 0 || iy >= p.height as isize || ix >= p.width as isize {
                            continue;
                        }
                        let px = (iy as usize * p.width + ix as usize) * cin;
                        let wb = o * p.patch_len() + (ky * k + kx) * cin;
                        for c in 0..cin {
                            acc += f64::from(x[px + c]) * f64::from(weight[wb + c]);
                        }
                    }
                }
                y[(oy * ow + ox) * out + o] = acc as f32;
            }
        }
    }
    y
}

/// Group norm of a channels-last image with `weight.len()` channels, in
/// f64.
pub fn group_norm(
    x: &[f32],
    weight: &[f32],
    bias: &[f32],
    groups: usize,
    eps: f32,
    silu: bool,
) -> Vec<f32> {
    let c = weight.len();
    let size = c / groups;
    let pixels = x.len() / c;
    let mut y = vec![0f32; x.len()];
    for g in 0..groups {
        let values = || (0..pixels).flat_map(move |p| (0..size).map(move |i| p * c + g * size + i));
        let n = (pixels * size) as f64;
        let mean = values().map(|i| f64::from(x[i])).sum::<f64>() / n;
        let var = values()
            .map(|i| (f64::from(x[i]) - mean).powi(2))
            .sum::<f64>()
            / n;
        let inv = 1.0 / (var + f64::from(eps)).sqrt();
        for i in values() {
            let ch = i % c;
            let v = (f64::from(x[i]) - mean) * inv * f64::from(weight[ch]) + f64::from(bias[ch]);
            y[i] = if silu { v / (1.0 + (-v).exp()) } else { v } as f32;
        }
    }
    y
}

/// Nearest-neighbour upsampling of a channels-last image by `factor`.
pub fn upsample_nearest(x: &[f32], height: usize, width: usize, factor: usize) -> Vec<f32> {
    let c = x.len() / (height * width);
    let (oh, ow) = (height * factor, width * factor);
    let mut y = Vec::with_capacity(oh * ow * c);
    for oy in 0..oh {
        for ox in 0..ow {
            let src = ((oy / factor) * width + ox / factor) * c;
            y.extend_from_slice(&x[src..src + c]);
        }
    }
    y
}

/// Columns of `parts` (each `(values, cols)`, the same number of rows)
/// side by side.
pub fn concat_cols(parts: &[(&[f32], usize)]) -> Vec<f32> {
    let rows = parts.first().map_or(0, |(v, c)| v.len() / (*c).max(1));
    let mut y = Vec::new();
    for r in 0..rows {
        for (v, c) in parts {
            y.extend_from_slice(&v[r * c..(r + 1) * c]);
        }
    }
    y
}

/// An element-wise function, in f64.
pub fn unary(x: &[f32], op: Unary) -> Vec<f32> {
    x.iter()
        .map(|&v| {
            let v = f64::from(v);
            (match op {
                Unary::Silu => v / (1.0 + (-v).exp()),
                Unary::Relu => v.max(0.0),
                Unary::Tanh => v.tanh(),
            }) as f32
        })
        .collect()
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
    fn kivi_cache_quantizes_whole_groups_behind_the_residual() {
        let (kvh, d, g) = (2, 4, crate::KV_GROUP);
        let w = kvh * d;
        let k: Vec<f32> = (0..100 * w)
            .map(|i| ((i * 37) % 101) as f32 / 50.0 - 1.0)
            .collect();
        let v: Vec<f32> = k.iter().map(|x| -x).collect();
        let mut cache = KiviCache::new(kvh, d, 1);
        // The residual rounds up to one group.
        cache.append(&k[..2 * g * w], &v[..2 * g * w]);
        assert_eq!(cache.quantized(), g);
        cache.append(&k[2 * g * w..], &v[2 * g * w..]);
        assert_eq!((cache.len(), cache.quantized()), (100, 64));
        // Quantized values are within half a step of the originals, f32
        // positions exact.
        for (i, (&a, &b)) in cache.keys().iter().zip(&k).enumerate() {
            let tolerance = if i < 64 * w {
                2.0 / 255.0 / 2.0 + 1e-6
            } else {
                0.0
            };
            assert!((a - b).abs() <= tolerance, "key {i}: {a} vs {b}");
        }
        assert!(cache.keys()[..64 * w] != k[..64 * w]);
        assert_eq!(cache.values()[64 * w..], v[64 * w..]);
        // Truncating into the quantized positions keeps them as stored.
        let stored = cache.keys()[..40 * w].to_vec();
        cache.truncate(40);
        assert_eq!((cache.len(), cache.quantized()), (40, g));
        assert_eq!(cache.keys(), stored);
        assert_eq!(u8_code(0.5, 0.0, 0.0), 0);
        assert_eq!(u8_code(1.0, -1.0, 2.0), 255);
        assert!((u8_value(255, -1.0, 2.0) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn kv_rotation_is_orthogonal_and_inverts() {
        for d in [8, 16, 64, 80, 128, 256] {
            let x: Vec<f32> = (0..d).map(|i| ((i * 37 % 11) as f32 - 5.0) * 0.3).collect();
            let mut y = x.clone();
            kv_rotate(&mut y);
            let norm = |v: &[f32]| v.iter().map(|a| a * a).sum::<f32>();
            assert!((norm(&x) - norm(&y)).abs() < 1e-4 * norm(&x), "d={d}");
            // Dot products are kept: q · k = Rq · Rk.
            let mut q: Vec<f32> = (0..d).map(|i| (i as f32 * 0.7).sin()).collect();
            let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f32>();
            let before = dot(&q, &x);
            kv_rotate(&mut q);
            assert!((dot(&q, &y) - before).abs() < 1e-4, "d={d}");
            kv_unrotate(&mut y);
            for (a, b) in x.iter().zip(&y) {
                assert!((a - b).abs() < 1e-5, "d={d}");
            }
        }
        // The signs are not all equal.
        let negative = (0..64).filter(|&c| kv_rotation_sign(c) < 0.0).count();
        assert!((16..48).contains(&negative), "{negative}");
    }

    #[test]
    fn int4_groups_spread_outliers_and_smooth_keys() {
        let (kvh, d, g) = (2, 64, crate::KV_GROUP);
        let w = kvh * d;
        // Keys with a large offset and an outlier channel, as in real
        // models; values plain.
        let k: Vec<f32> = (0..3 * g * w)
            .map(|i| {
                let c = i % d;
                let x = ((i * 7919 % 1000) as f32 / 500.0) - 1.0;
                x + if c == 3 { 20.0 } else { 0.0 } + if c % 2 == 0 { 4.0 } else { 0.0 }
            })
            .collect();
        let v: Vec<f32> = (0..3 * g * w)
            .map(|i| ((i * 104_729 % 1000) as f32 / 500.0) - 1.0)
            .collect();
        let mut cache = KiviCache::int4(kvh, d, 32);
        cache.append(&k, &v);
        assert_eq!(cache.quantized(), 2 * g);
        let rms = |a: &[f32], b: &[f32]| {
            (a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum::<f32>() / a.len() as f32).sqrt()
        };
        let n = 2 * g * w;
        // Without rotation and smoothing, the outlier channel would set a
        // step above 20 / 15 for every position.
        let key_error = rms(&cache.keys()[..n], &k[..n]);
        let value_error = rms(&cache.values()[..n], &v[..n]);
        assert!(key_error < 0.1, "{key_error}");
        assert!(value_error < 0.1, "{value_error}");
        assert_eq!(cache.keys()[n..], k[n..]);
        // A quantized row reads back as stored.
        let mut row = k[..d].to_vec();
        kv_rotate(&mut row);
        let (mut codes, mut scales) = (Vec::new(), Vec::new());
        u4_quantize_row(&row, 64, &mut codes, &mut scales);
        assert_eq!((codes.len(), scales.len()), (32, 2));
        let mut back = vec![0f32; d];
        u4_value(&codes, &scales, &mut back);
        let step = f16_value(scales[1]);
        for (a, b) in row.iter().zip(&back) {
            assert!((a - b).abs() <= step * 0.5 + 1e-3, "{a} vs {b}");
        }
        assert_eq!(f16_value(f16_bits(1.5)), 1.5);
    }

    #[test]
    fn key_similarity_and_retain() {
        // Head 0: keys along x, one along y; head 1 all zero.
        let keys = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        let s = key_similarity(&keys, 2, 2);
        assert!((s[0] - s[1]).abs() < 1e-6 && s[2] < s[0]);
        assert_eq!(s[3..], [0.0; 3]);
        let values: Vec<f32> = (0..12).map(|i| i as f32).collect();
        let (k, v) = retain_rows(&keys, &values, 2, 2, &[0, 2, 1, 2]);
        assert_eq!(k, [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
        assert_eq!(v, [0.0, 1.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0]);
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
        let r = Rope::new(2, vec![1.0]);
        let y = rope(&[1.0, 0.0], 2, &[1], &r);
        assert!((y[0] - 1f32.cos()).abs() < 1e-6 && (y[1] - 1f32.sin()).abs() < 1e-6);
        // M-RoPE: the second frequency reads the height position (row 1 of
        // the axis-major positions).
        let r = Rope {
            position_axes: vec![0, 1],
            ..Rope::new(4, vec![1.0, 1.0])
        };
        let y = rope(&[1.0, 1.0, 0.0, 0.0], 4, &[1, 2, 3], &r);
        assert!((y[0] - 1f32.cos()).abs() < 1e-6 && (y[2] - 1f32.sin()).abs() < 1e-6);
        assert!((y[1] - 2f32.cos()).abs() < 1e-6 && (y[3] - 2f32.sin()).abs() < 1e-6);
    }

    #[test]
    fn sigmoid_gates_per_value_and_per_group() {
        let y = sigmoid_mul(&[2.0, 2.0, 2.0, 2.0], 4, &[0.0, 100.0], 2);
        assert_eq!(y, [1.0, 1.0, 2.0, 2.0]);
        let y = sigmoid_mul(&[2.0, 2.0], 2, &[0.0, -100.0], 2);
        assert_eq!(y[0], 1.0);
        assert!(y[1].abs() < 1e-30);
    }

    #[test]
    fn delta_rule_writes_and_reads_one_association() {
        // One head of 2: a value written under a unit key is read back by
        // the same query, scaled by β and by the query normalization.
        let p = DeltaNetParams {
            num_k_heads: 1,
            num_v_heads: 1,
            k_head_dim: 2,
            v_head_dim: 1,
        };
        let big = 50.0f32; // silu(50) = 50
        let qkv = [big, 0.0, big, 0.0, big];
        // a = -1e4: no decay (softplus ~ 0); b = 1e4: β = 1.
        let (out, state) = gated_delta_net(&qkv, &[-1e4], &[1e4], &[0.0], &[0.0], &[0.0, 0.0], &p);
        assert!((state[0] - big).abs() < 1e-3 && state[1].abs() < 1e-6);
        assert!((out[0] - big / 2f32.sqrt()).abs() < 1e-3);
    }

    #[test]
    fn layer_norm_and_gelu_match_hand_values() {
        let y = layer_norm(&[1.0, 3.0], &[1.0, 2.0], Some(&[0.5, 0.0]), 0.0);
        assert!((y[0] + 0.5).abs() < 1e-6 && (y[1] - 2.0).abs() < 1e-6);
        // Known values: erf(1) and GELU(1) for both variants.
        assert!((erf(1.0) - 0.842_700_792_949_714_9).abs() < 1e-15);
        assert!((erf(3.0) - 0.999_977_909_503_001_4).abs() < 1e-15);
        assert!((erf(-0.5) + 0.520_499_877_813_046_5).abs() < 1e-15);
        let g = gelu(&[1.0, -1.0], Gelu::Erf);
        assert!((g[0] - 0.841_344_8).abs() < 1e-7 && (g[1] + 0.158_655_25).abs() < 1e-7);
        let t = gelu(&[1.0], Gelu::Tanh);
        assert!((t[0] - 0.841_192).abs() < 1e-6);
    }

    #[test]
    fn encoder_attention_sees_every_row() {
        let p = EncoderAttentionParams {
            num_heads: 1,
            head_dim: 1,
            scale: 1.0,
            window: None,
        };
        // Equal scores: each output is the mean of the values.
        let y = encoder_attention(&[0.0, 0.0], &[1.0, 1.0], &[2.0, 4.0], &p);
        assert_eq!(y, [3.0, 3.0]);
        // A band of one row on each side: the first row sees rows 0 and 1,
        // the last rows 2 and 3.
        let banded = EncoderAttentionParams {
            window: Some(1),
            ..p
        };
        let y = encoder_attention(&[0.0; 4], &[1.0; 4], &[2.0, 4.0, 8.0, 16.0], &banded);
        assert_eq!(y, [3.0, 14.0 / 3.0, 28.0 / 3.0, 12.0]);
        assert_eq!(banded.key_range(0, 4), 0..2);
        assert_eq!(banded.key_range(3, 4), 2..4);
        assert_eq!(banded.key_range(9, 4), 4..4);
    }

    #[test]
    fn image_ops_match_hand_values() {
        // One channel, 2x2 image, 3x3 kernel of ones with padding 1: each
        // output sums its neighbourhood (here the whole image).
        let p = Conv2dParams::same(2, 2, 1, 3);
        let y = conv2d(&[1.0, 2.0, 3.0, 4.0], &[1.0; 9], Some(&[0.5]), &p);
        assert_eq!(y, [10.5; 4]);
        // Stride 2 picks one pixel of four.
        let p = Conv2dParams {
            stride: 2,
            padding: 0,
            ..Conv2dParams::same(2, 2, 1, 1)
        };
        assert_eq!((p.out_height(), p.out_width()), (1, 1));
        assert_eq!(conv2d(&[1.0, 2.0, 3.0, 4.0], &[2.0], None, &p), [2.0]);
        // The PyTorch layout [out, in, ky, kx] becomes [out, ky, kx, in].
        let w = crate::conv2d_weight_layout(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], 1, 2, 2);
        assert_eq!(w, [1.0, 5.0, 2.0, 6.0, 3.0, 7.0, 4.0, 8.0]);
        // Two groups of one channel over two pixels.
        let y = group_norm(
            &[1.0, 10.0, 3.0, 30.0],
            &[1.0, 1.0],
            &[0.0, 1.0],
            2,
            0.0,
            false,
        );
        assert_eq!(y, [-1.0, 0.0, 1.0, 2.0]);
        // A 1x2 image doubled: 2x4.
        assert_eq!(
            upsample_nearest(&[1.0, 2.0], 1, 2, 2),
            [1.0, 1.0, 2.0, 2.0, 1.0, 1.0, 2.0, 2.0]
        );
        assert_eq!(
            concat_cols(&[(&[1.0, 2.0], 1), (&[3.0, 4.0, 5.0, 6.0], 2)]),
            [1.0, 3.0, 4.0, 2.0, 5.0, 6.0]
        );
        assert_eq!(unary(&[-1.0, 2.0], Unary::Relu), [0.0, 2.0]);
        assert!((unary(&[1.0], Unary::Silu)[0] - 0.731_058_6).abs() < 1e-6);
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
